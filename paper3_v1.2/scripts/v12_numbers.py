"""v1.2 数字单一源：从重建产物重算正文/图所需的每个数并落盘。

只读 data/ 下的产物，不改任何实验口径。输出 data/v12_numbers.json。
"""
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent / "data"
OUT = D / "v12_numbers.json"

d = np.load(D / "per_proposal.npz")
mis, fp, predbg, ni = d["mis"], d["fp"], d["fp_predbg"], d["novel_idx"]

FP_BUDGET = 2454


def novel_margin(x):
    # novel_idx 是 0-based 类索引（15..19），logits 列 = 类索引 + 1（第 0 列是背景）。
    # 直接索引 21 维向量会整体错一位，曾把 margin 均值算成 −11.29（真值 −10.1）。
    return x[:, ni + 1].max(1) - x[:, 0]


def all_fg_margin(x):
    return x[:, 1:].max(1) - x[:, 0]


def entropy(x):
    z = x - x.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    return -(p * np.log(p + 1e-12)).sum(1)


def energy_all(x):
    return np.log(np.exp(x - x.max(1, keepdims=True)).sum(1)) + x.max(1)


def energy_fg(x):
    fg = x[:, 1:]
    return np.log(np.exp(fg - fg.max(1, keepdims=True)).sum(1)) + fg.max(1)


def max_fg_logit(x):
    return x[:, 1:].max(1)


def max_fg_prob(x):
    z = x - x.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    return p[:, 1:].max(1)


STATS = {
    "logit_margin_novel": novel_margin,   # 越大越像前景
    "logit_margin_all_fg": all_fg_margin,
    "entropy": lambda x: -entropy(x),     # 取负使"越大越像前景"
    "energy_all": energy_all,
    "energy_fg": energy_fg,
    "max_fg_logit": max_fg_logit,
    "max_fg_prob": max_fg_prob,
}

res = {"counts": {"n_mis": int(len(mis)), "n_fp_pool": int(len(fp)),
                  "n_fp_predbg": int(len(fp[predbg])),
                  "n_imgs": 4952}}

# ---- margin 分布 ----
m = novel_margin(mis)
res["margin"] = {"mean": float(m.mean()), "median": float(np.median(m)),
                 "min": float(m.min()), "max": float(m.max()),
                 "q": np.percentile(m, [10, 25, 50, 75, 90]).round(2).tolist(),
                 "n_pos": int((m > 0).sum()), "n_gt_005": int((m > 0.05).sum())}

# ---- AUROC：全池 vs 条件池（负样本=FP池中 pred_bg 子集） ----
from sklearn.metrics import roc_auc_score

fp_cond = fp[predbg]
res["auroc"] = {}
for name, f in STATS.items():
    pm, pf, pfc = f(mis), f(fp), f(fp_cond)
    # 方向统一：若统计量与"前景性"负相关则翻转，记录翻转标记
    flip = roc_auc_score(np.r_[np.ones(len(mis)), np.zeros(len(fp))], np.r_[pm, pf]) < 0.5
    if flip:
        pm, pf, pfc = -pm, -pf, -pfc
    res["auroc"][name] = {
        "full_pool": round(float(roc_auc_score(
            np.r_[np.ones(len(mis)), np.zeros(len(fp))], np.r_[pm, pf])), 4),
        "conditional": round(float(roc_auc_score(
            np.r_[np.ones(len(mis)), np.zeros(len(fp_cond))], np.r_[pm, pfc])), 4),
        "flipped": bool(flip),
    }

# ---- 单变量前沿：预算 → 阈值 → 救回 ----
cur = []
for name, f in STATS.items():
    pm = f(mis)
    pf = f(fp_cond)
    if res["auroc"][name]["flipped"]:
        pm, pf = -pm, -pf
    order = np.sort(pf)[::-1]           # 降序：第 b 个即预算 b 的阈值
    for b in [100, 250, 426, 500, 1000, 1593, 2000, 2454, 3000, 4000, 4102, 8000, 16000]:
        if b <= len(order):
            thr = order[b - 1]
            r = int((pm >= thr).sum())
            cur.append({"stat": name, "budget": b, "thr": round(float(thr), 3),
                        "rescue": r})
res["univariate_frontier"] = cur

# ---- 达到每个救回数的最小预算（用于 Fig.3b 取点） ----
best = {}
for row in cur:
    s = row["stat"]
    if s not in best or row["rescue"] > best[s]["rescue"] or (
            row["rescue"] == best[s]["rescue"] and row["budget"] < best[s]["budget"]):
        best[s] = row
res["cheapest_per_stat"] = best

# 关键点：救回 >=5 的最小预算、最大救回
mv = [r for r in cur if r["stat"] == "logit_margin_novel"]
r5 = min([r for r in mv if r["rescue"] >= 5], key=lambda r: r["budget"])
res["key_points"] = {
    "margin_rescue5_budget": r5,
    "margin_max_rescue_at_4102": next(r for r in mv if r["budget"] == 4102),
    "margin_at_2454": next(r for r in mv if r["budget"] == 2454),
    "margin_at_426": next(r for r in mv if r["budget"] == 426),
}

# ---- 重采样复验：命运分解 ----
pr = json.loads((D / "probe_scale_resample_rerun.json").read_text(encoding="utf-8"))
pi = pr["per_instance"]


def fate(rec):
    if rec["status"] != "matched":
        return "lost"
    if rec["pred"] == 0:
        return "bg_good" if rec["iou"] >= 0.5 else "bg_bad"
    return "fg"


base1 = [k for k, v in pi.items() if fate(v["1.0"]) == "bg_good"]
rs = {"n_base_1x": len(base1), "fates": {}}
for s in ["1.0", "2.0", "4.0"]:
    from collections import Counter
    c = Counter(fate(pi[k][s]) for k in base1)
    rs["fates"][s] = dict(c)
    rs["fates"][s]["_matched"] = sum(1 for k in base1
                                     if pi[k][s]["status"] == "matched")
    rs["fates"][s]["_rate_among_matched"] = round(
        c.get("bg_good", 0) / max(rs["fates"][s]["_matched"], 1), 4)
res["resample"] = rs

# 跨尺度被救回（2x 或 4x 转前景）
rescued = sum(1 for k in base1 if fate(pi[k]["2.0"]) == "fg" or fate(pi[k]["4.0"]) == "fg")
res["resample"]["rescued_any_scale"] = rescued
res["resample"]["still_unresolved_4x"] = sum(
    1 for k in base1 if fate(pi[k]["4.0"]) != "fg")

OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(res, indent=1, ensure_ascii=False))
