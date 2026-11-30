"""v1.2 规则前沿：所有 H3/H4 规则在全 FP 池成本口径下重算。

成本口径（与预注册一致）：negatives = 全 FP 池（189,577），不是 pred_bg 条件子集。
条件子集只用于 AUROC 的选择校正对照。

输出 data/v12_frontier.json
"""
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent / "data"
d = np.load(D / "per_proposal.npz")
mis, fp, predbg, ni = d["mis"], d["fp"], d["fp_predbg"], d["novel_idx"]
mis_aux, fp_aux = d["mis_aux"], d["fp_aux"]          # (n,2) = clip_margin, rmag
FP_BUDGET = 2454


def nm(x):        # novel logit margin
    return x[:, ni + 1].max(1) - x[:, 0]


def afm(x):       # all-foreground logit margin
    return x[:, 1:].max(1) - x[:, 0]


def frontier(s_pos, s_neg, budgets):
    o = np.sort(s_neg)[::-1]
    out = []
    for b in budgets:
        thr = o[b - 1] if b <= len(o) else -np.inf
        out.append({"budget": int(b), "thr": round(float(thr), 4),
                    "rescue": int((s_pos > thr).sum())})
    return out


BUD = [250, 426, 500, 1000, 1593, 2000, 2454, 4000, 6000, 7602, 10000, 20000, 38770]
res = {"cost_basis": "full FP pool (n=%d)" % len(fp), "budget": FP_BUDGET}

for name, f in [("logit_margin_novel", nm), ("logit_margin_all_fg", afm)]:
    res[name] = frontier(f(mis), f(fp), BUD)

# 全局 logit 调整（variant A: 背景 logit 减 tau 后重新 argmax）
novel_mat = np.zeros(20, bool); novel_mat[ni] = True
fg_m, bg_m = mis[:, 1:], mis[:, 0]
fg_f, bg_f = fp[:, 1:], fp[:, 0]
glob = []
for tau in [1, 2, 4, 8, 16, 32]:
    arg = fg_m.argmax(1)
    r = int(((fg_m.max(1) - (bg_m - tau) > 0) & novel_mat[arg]).sum())
    hit = int((fg_f.max(1) - (bg_f - tau) > 0).sum())
    glob.append({"tau": tau, "rescue": r, "fp_hit": hit,
                 "fp_rate": round(hit / len(fp), 4)})
res["global_adjustment"] = glob

# H3：语义 margin（clip_margin）与 rmag 的规则网格
sm, rm = mis_aux[:, 0], mis_aux[:, 1]
sf, rf = fp_aux[:, 0], fp_aux[:, 1]
res["semantic_margin"] = {"mean": round(float(sm.mean()), 4),
                          "median": round(float(np.median(sm)), 4),
                          "rmag_mean": round(float(rm.mean()), 3)}
grid = []
for m0 in [0.0, 0.05, 0.10, 0.15, 0.20]:
    for r0 in [0.8, 1.0, 1.2, 1.5, 2.0]:
        s_p = np.where(sm > m0, 1.0, 0.0) * np.where(rm < r0, 1.0, 0.0)
        s_n = np.where(sf > m0, 1.0, 0.0) * np.where(rf < r0, 1.0, 0.0)
        # 该规则没有连续分数：成本=满足条件的 FP 数，救回=满足条件的正样本数
        hit = int(s_n.sum()); r = int(s_p.sum())
        grid.append({"m0": m0, "r0": r0, "rescue": r, "fp_hit": hit})
res["semantic_rule_grid"] = grid
feasible = [g for g in grid if g["fp_hit"] < FP_BUDGET]
res["semantic_best_feasible"] = max(feasible, key=lambda g: g["rescue"]) if feasible else None

# H4 第(4)条：三信号联合（logit margin ∧ semantic margin ∧ rmag）
lm, lf = nm(mis), nm(fp)
joint = []
for m0 in [0.0, 0.05]:
    for l0 in [-6, -5, -4, -3, -2]:
        for r0 in [1.2, 1.5]:
            p = (lm > l0) & (sm > m0) & (rm < r0)
            n = (lf > l0) & (sf > m0) & (rf < r0)
            joint.append({"logit0": l0, "sem0": m0, "rmag0": r0,
                          "rescue": int(p.sum()), "fp_hit": int(n.sum())})
res["joint_rules"] = joint
res["joint_best_feasible"] = max([g for g in joint if g["fp_hit"] < FP_BUDGET],
                                 key=lambda g: g["rescue"]) if any(
    g["fp_hit"] < FP_BUDGET for g in joint) else None

(D / "v12_frontier.json").write_text(json.dumps(res, indent=1, ensure_ascii=False),
                                     encoding="utf-8")
print(json.dumps({k: res[k] for k in
                  ["logit_margin_novel", "logit_margin_all_fg", "global_adjustment",
                   "semantic_margin", "semantic_best_feasible", "joint_best_feasible"]},
                 indent=1, ensure_ascii=False))
