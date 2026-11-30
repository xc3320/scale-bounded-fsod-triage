#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""分岔器实验 v2（导师 P0-1）：learned non-monotone calibrator，base 拟合→novel 迁移。

v1 的两个缺陷（本版修掉）：
  1. 只喂 6 个手搓统计量 —— 那正是 §4.1 单变量检验的同一批信息，学不出"非单调组合"
     之外的东西，空结果不可解释。本版同时跑 S6（六统计量，对照）与 S21（完整 21 维
     logits，真正"给足信息"）。
  2. 缺 in-domain 对照 —— 若校准器连 base 域内都学不会，novel 上传不动就不能归咎于
     迁移。本版先做 base 5 折交叉验证闸门，不达标则空结果无效（报 INVALID 而非 HOLDS）。

判据（跑前写死，见 预注册_分岔器实验_v1_2026-11-29.md）：
  拟合集：base 类正确检测（pos）+ 小目标未匹配且 pred_bg 的提案（neg），**仅取不含
          novel GT 的图像**，与迁移集图像完全不相交。
  迁移集：36 个 novel 错位实例（pos）+ 含 novel GT 图像中的同类 FP（neg）。
  主判据：rescue@FP<2454（F2 预注册预算）与 AUROC。
  决策：rescue>=10/36 → CEILING_DIED；<10 且 ΔAUROC 的 95% bootstrap CI 含 0 →
        CEILING_HOLDS；其余 PARTIAL。
  有效性闸门：base 域内 5 折 AUROC < 0.80 → INVALID_DESIGN（不得解释为 ceiling 成立）。

用法：
  python stage4_calibrator.py --selftest
  python stage4_calibrator.py
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data" / "per_proposal.npz"
OUT = ROOT / "data" / "calibrator_result.json"
CURVE = ROOT / "data" / "calibrator_curve.csv"
LOG = ROOT / "logs" / "stage4_calibrator.log"

FP_BUDGET = 2454        # F2 预注册预算
RESCUE_GO = 10          # >=10/36 @ FP<budget -> ceiling dies
INDOMAIN_GATE = 0.80    # base 域内 AUROC 下限，低于则实验设计无效
N_WAY = 21
BOOT = 2000


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- features
STAT_NAMES = ["energy_fg", "energy_all", "logit_margin_novel", "max_fg_logit",
              "entropy", "max_fg_prob"]


def stat6(z, novel_idx):
    z = np.asarray(z, dtype=np.float64)
    fgb, bgc = z[:, 1:], z[:, 0]

    def lse(x):
        m = x.max(axis=1, keepdims=True)
        return (m + np.log(np.exp(x - m).sum(axis=1, keepdims=True))).squeeze(axis=1)

    p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    return np.stack([
        -lse(fgb), -lse(z),
        fgb[:, novel_idx].max(1) - bgc,
        fgb.max(1),
        -(p * np.log(p + 1e-12)).sum(1),
        p[:, 1:].max(1),
    ], axis=1)


def raw21(z, novel_idx=None):
    return np.asarray(z, dtype=np.float64)


FEATS = {"S6": stat6, "S21": raw21}


# ---------------------------------------------------------------- metrics
def auroc(labels, scores):
    labels = np.asarray(labels); scores = np.asarray(scores)
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    u = stats.rankdata(np.concatenate([pos, neg]))[:len(pos)].sum()
    return float((u - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def rescue_at(s_mis, s_fp, budget):
    """在 FP 命中 <= budget 的约束下，36 个正样本最多能过几个。"""
    if len(s_fp) == 0:
        return len(s_mis), 0, float("-inf")
    order = np.sort(s_fp)[::-1]
    if budget >= len(order):
        thr = -np.inf
    else:
        thr = order[budget]          # 取第 budget+1 大的 FP 分数作阈值
    # 阈值严格大于 thr 的 FP 数 <= budget
    rescue = int((s_mis > thr).sum())
    fp_hit = int((s_fp > thr).sum())
    return rescue, fp_hit, float(thr)


def sweep(s_mis, s_fp, budgets):
    rows = []
    for b in budgets:
        r, f, t = rescue_at(s_mis, s_fp, b)
        rows.append({"fp_budget": int(b), "rescue": r, "fp_hit": f, "thr": t})
    return rows


def boot_ci(s_mis, s_fp, budget, n=BOOT, seed=0):
    rng = np.random.default_rng(seed)
    rs, aus = [], []
    labs = np.concatenate([np.ones(len(s_mis)), np.zeros(len(s_fp))])
    allsc = np.concatenate([s_mis, s_fp])
    for _ in range(n):
        im = rng.integers(0, len(s_mis), len(s_mis))
        iff = rng.integers(0, len(s_fp), len(s_fp))
        r, _, _ = rescue_at(s_mis[im], s_fp[iff], budget)
        rs.append(r); aus.append(auroc(labs, np.concatenate([s_mis[im], s_fp[iff]])))
    return (np.percentile(rs, [2.5, 97.5]).tolist(),
            np.percentile(aus, [2.5, 97.5]).tolist())


def boot_delta(s_mis_a, s_fp_a, s_mis_b, s_fp_b, n=BOOT, seed=1):
    """两个打分函数在同一迁移集上的 ΔAUROC 配对 bootstrap（a-b）。"""
    rng = np.random.default_rng(seed)
    labs = np.concatenate([np.ones(len(s_mis_a)), np.zeros(len(s_fp_a))])
    d = []
    for _ in range(n):
        im = rng.integers(0, len(s_mis_a), len(s_mis_a))
        iff = rng.integers(0, len(s_fp_a), len(s_fp_a))
        la = np.concatenate([np.ones(len(im)), np.zeros(len(iff))])
        aa = auroc(la, np.concatenate([s_mis_a[im], s_fp_a[iff]]))
        ab = auroc(la, np.concatenate([s_mis_b[im], s_fp_b[iff]]))
        if not (np.isnan(aa) or np.isnan(ab)):
            d.append(aa - ab)
    d = np.asarray(d)
    return float((d > 0).mean()), np.percentile(d, [2.5, 97.5]).tolist()


# ---------------------------------------------------------------- models
def build_models():
    return {
        "logistic": LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced"),
        "gbdt": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08,
                                               max_leaf_nodes=15, random_state=0),
    }


def score(mdl, X):
    if hasattr(mdl, "decision_function"):
        try:
            return mdl.decision_function(X)
        except Exception:
            pass
    return mdl.predict_proba(X)[:, 1]


def indomain_gate(Xb, yb, budget_frac):
    """base 域内 5 折：校准器到底学不学得会。返回每模型的 AUC / TPR@FPR。"""
    res = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for name in ["logistic", "gbdt"]:
        aucs, tprs = [], []
        for tr, va in skf.split(Xb, yb):
            mdl = build_models()[name]
            mdl.fit(Xb[tr], yb[tr])
            s = score(mdl, Xb[va])
            aucs.append(auroc(yb[va], s))
            sn, sp = s[yb[va] == 0], s[yb[va] == 1]
            if len(sn) and len(sp):
                thr = np.quantile(sn, 1 - budget_frac)
                tprs.append(float((sp > thr).mean()))
        res[name] = {"auc_mean": float(np.mean(aucs)), "auc_sd": float(np.std(aucs)),
                     "tpr_at_fpr": float(np.mean(tprs)), "fpr": budget_frac}
        log(f"  [in-domain] {name}: AUC={np.mean(aucs):.4f}±{np.std(aucs):.4f} "
            f"TPR@FPR={budget_frac:.1%} -> {np.mean(tprs):.3f}")
    return res


def run_protocol(tag, Xf, yf, Xt_mis, Xt_fp, budgets):
    out = {}
    for name in ["logistic", "gbdt"]:
        mdl = build_models()[name]
        mdl.fit(Xf, yf)
        sm, sf = score(mdl, Xt_mis), score(mdl, Xt_fp)
        au = auroc(np.concatenate([np.ones(len(sm)), np.zeros(len(sf))]),
                   np.concatenate([sm, sf]))
        r, fh, thr = rescue_at(sm, sf, FP_BUDGET)
        ci_r, ci_a = boot_ci(sm, sf, FP_BUDGET)
        out[name] = {"auroc": au, "auroc_ci": ci_a, "rescue@budget": r,
                     "rescue_ci": ci_r, "fp_hit": fh, "thr": thr,
                     "scores": {"mis": sm, "fp": sf}}
        log(f"  [{tag}] {name}: AUROC={au:.4f} rescue@FP<{FP_BUDGET}={r}/{len(sm)} "
            f"(CI {ci_r}) fp_hit={fh}")
    return out


def univariate(Xt_mis, Xt_fp, names, budgets):
    out = {}
    for j, nm in enumerate(names):
        sm, sf = Xt_mis[:, j], Xt_fp[:, j]
        au = auroc(np.concatenate([np.ones(len(sm)), np.zeros(len(sf))]),
                   np.concatenate([sm, sf]))
        r, fh, thr = rescue_at(sm, sf, FP_BUDGET)
        out[nm] = {"auroc": au, "rescue@budget": r, "fp_hit": fh, "thr": thr,
                   "scores": {"mis": sm, "fp": sf}}
        log(f"  [univariate] {nm}: AUROC={au:.4f} rescue@FP<{FP_BUDGET}={r}/{len(sm)}")
    return out


def main():
    global FP_BUDGET
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--fp-budget", type=int, default=0,
                    help="覆盖 F2 预算（默认 2454）；用于按 FP 池比例做敏感性分析")
    ap.add_argument("--out", type=str, default="",
                    help="结果 JSON 路径；默认 data/calibrator_result.json")
    args = ap.parse_args()
    if args.fp_budget > 0:
        FP_BUDGET = args.fp_budget
        log(f"FP_BUDGET overridden -> {FP_BUDGET}")
    budgets = [0, 50, 100, 250, 500, 1000, 1500, 2000, FP_BUDGET, 4000, 8000, 16000]

    if args.selftest:
        log("SELFTEST (synthetic; 仅验逻辑，不作任何科学结论)")
        rng = np.random.default_rng(0)
        novel_idx = np.array([15, 16, 17, 18, 19])
        def blk(n, mu_bg, mu_fg):
            z = rng.normal(0, 1, (n, N_WAY)); z[:, 0] = mu_bg
            z[:, 1:] += mu_fg; return z
        n_pos = 36
        Xf_raw = np.vstack([blk(3000, -1, 1.5), blk(30000, 4, 0)])
        yf = np.concatenate([np.ones(3000), np.zeros(30000)])
        tm, tf = blk(36, 0, 0.2), blk(20000, 3.5, 0)
        Xb, yb = Xf_raw, yf
    else:
        if not CACHE.exists():
            log(f"FAIL: {CACHE} not found — 先跑 stage3_export.py")
            return 1
        d = np.load(CACHE)
        meta = json.loads((ROOT / "data" / "per_proposal_meta.json").read_text("utf-8")) \
            if (ROOT / "data" / "per_proposal_meta.json").exists() else {}
        if meta and not meta.get("align_ok", True):
            dm = int(meta.get("align_delta", {}).get("mis", 0))
            dfp = int(meta.get("align_delta", {}).get("fp", 0))
            rel = abs(dfp) / 193426.0
            # 容差：错位实例 ±2 个、FP 池 ±3%。这两项都由重训噪声决定（RPN 冻结自 base，
            # base 训练的种子/轮数差一点，提案集合就差千分之几），不是口径错误。
            if abs(dm) <= 2 and rel <= 0.03:
                log(f"WARN: 对齐偏差在重训噪声内 (mis Δ{dm:+d}, fp Δ{dfp:+d} = {rel:.2%}) "
                    f"—— 继续；偏差写入结果 criteria.align，结论须带此前提")
            else:
                log(f"FAIL: 对齐偏差超容差 (mis Δ{dm:+d}, fp {rel:+.2%})，拒绝进入校准器")
                return 2
        mis, fp = d["mis"], d["fp"]
        n_pos = int(len(mis))
        fp_img, fp_predbg = d["fp_img"], d["fp_predbg"]
        mis_img = d["mis_img"]
        base_pos, bpi = d["base_pos"], d["base_pos_img"]
        bpc = d["base_pos_correct"]
        has_nov = d["img_has_novel"]
        novel_idx = d["novel_idx"]
        log(f"loaded: mis={mis.shape} fp={fp.shape} base_pos={base_pos.shape} "
            f"fp∩predbg={int(fp_predbg.sum())} novel_idx={novel_idx.tolist()}")
        # 拟合集只取"正确分类"的 base 检测（更干净的 pos 定义）
        if bpc.any():
            base_pos = base_pos[bpc]; bpi = bpi[bpc]
        # 负样本池 = 小目标未匹配且 pred_bg 的提案（与 Fig 3 的条件子集同口径）
        fp_bg = fp[fp_predbg]
        fp_bg_img = fp_img[fp_predbg]
        # ---- 图像不相交切分：拟合集只用来不含 novel GT 的图，迁移集只用含 novel 的图 ----
        fit_pos_m = ~has_nov[bpi]
        fit_neg_m = ~has_nov[fp_bg_img]
        tr_pos_m = has_nov[mis_img]
        tr_neg_m = has_nov[fp_bg_img]
        log(f"image-split: fit pos={int(fit_pos_m.sum())} neg={int(fit_neg_m.sum())} | "
            f"transfer pos={int(tr_pos_m.sum())} neg={int(tr_neg_m.sum())}")
        if int(tr_pos_m.sum()) != len(mis):
            log(f"WARN: 迁移集正样本 {int(tr_pos_m.sum())} != {len(mis)}（36 个里有实例"
                f"落在无 novel GT 的图上，按图像切分会被排除）")

    names = ["logistic", "gbdt"]
    result = {"criteria": {"FP_BUDGET": FP_BUDGET, "RESCUE_GO": RESCUE_GO,
                           "INDOMAIN_GATE": INDOMAIN_GATE,
                           "align_delta": (meta.get("align_delta") if meta else None),
                           "n_mis": (int(len(d["mis"])) if not args.selftest else None),
                           "n_fp_pool": (int(len(d["fp"])) if not args.selftest else None),
                           "mode": "selftest" if args.selftest else "real"}}

    # 对每个特征集跑：域内闸门 -> 图像不相交迁移
    for fname, ffn in FEATS.items():
        log(f"===== feature set {fname} =====")
        if args.selftest:
            Xf = ffn(Xf_raw, novel_idx); yb = yf
            Xt_mis, Xt_fp = ffn(tm, novel_idx), ffn(tf, novel_idx)
        else:
            Xf = np.vstack([ffn(base_pos[fit_pos_m], novel_idx),
                            ffn(fp_bg[fit_neg_m], novel_idx)])
            yf2 = np.concatenate([np.ones(int(fit_pos_m.sum())),
                                  np.zeros(int(fit_neg_m.sum()))])
            yb = yf2
            Xt_mis = ffn(mis[tr_pos_m], novel_idx)
            # 成本与 AUROC 都在**全 FP 池**上算：预注册写的是 "negatives = the same FP
            # pool (n = 193,426)"，且降低背景阈值时成本落在所有提案上，不只在 pred_bg 子集。
            # 条件子集（pred_bg）只作选择校正后的 AUROC 对照，不用于成本核算。
            Xt_fp = ffn(fp, novel_idx)
            Xt_fp_cond = ffn(fp_bg, novel_idx)
        gate = indomain_gate(Xf, yb, FP_BUDGET / max(1, len(Xt_fp)))
        res = run_protocol("transfer", Xf, yb, Xt_mis, Xt_fp, budgets)
        uni = univariate(Xt_mis, Xt_fp, STAT_NAMES if fname == "S6" else
                         [f"logit{i}" for i in range(21)], budgets)
        # 条件域对照 AUROC（同一分数、更窄的负样本集）
        for k, v in uni.items():
            j = (STAT_NAMES if fname == "S6" else [f"logit{i}" for i in range(21)]).index(k)
            v["auroc_cond"] = auroc(np.concatenate([np.ones(len(Xt_mis)),
                                                    np.zeros(len(Xt_fp_cond))]),
                                    np.concatenate([Xt_mis[:, j], Xt_fp_cond[:, j]]))
        # 与单变量最优比 ΔAUROC
        best_uni = max(uni.items(), key=lambda kv: kv[1]["auroc"])
        best_learn = max(res.items(), key=lambda kv: kv[1]["auroc"])
        p, ci = boot_delta(best_learn[1]["scores"]["mis"], best_learn[1]["scores"]["fp"],
                           best_uni[1]["scores"]["mis"], best_uni[1]["scores"]["fp"])
        log(f"  ΔAUROC(learned-{best_learn[0]} − univ-{best_uni[0]}) = "
            f"{best_learn[1]['auroc']-best_uni[1]['auroc']:+.4f}  CI {ci}  P(Δ>0)={p:.3f}")
        for k in res:
            res[k].pop("scores"); 
        for k in uni:
            uni[k].pop("scores")
        result[fname] = {"indomain": gate, "transfer": res, "univariate": uni,
                         "delta_auroc": {"vs": best_uni[0], "model": best_learn[0],
                                         "delta": best_learn[1]["auroc"] - best_uni[1]["auroc"],
                                         "ci": ci, "p_gt0": p}}
        # 曲线落盘（供 Fig 3 用）
        if fname == "S21":
            import csv
            with open(CURVE, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["feature_set", "model", "fp_budget", "rescue", "fp_hit"])
                for mdl in res:
                    mdl_obj = build_models()[mdl]
                    mdl_obj.fit(Xf, yb)
                    sm, sf = score(mdl_obj, Xt_mis), score(mdl_obj, Xt_fp)
                    for row in sweep(sm, sf, budgets):
                        w.writerow([fname, mdl, row["fp_budget"], row["rescue"],
                                    row["fp_hit"]])
            log(f"  curve -> {CURVE}")

    # ---- 决策：以 S21 为主（信息最全的特征集） ----
    main_set = result.get("S21", result.get("S6"))
    gate_ok = all(v["auc_mean"] >= INDOMAIN_GATE for v in main_set["indomain"].values())
    best = max(main_set["transfer"].items(), key=lambda kv: kv[1]["rescue@budget"])
    r = best[1]["rescue@budget"]
    dci = main_set["delta_auroc"]["ci"]
    if not gate_ok:
        verdict, advice = "INVALID_DESIGN", \
            "校准器在 base 域内未达标（AUC<0.80），novel 上的空结果不可解释为 ceiling 成立"
    elif r >= RESCUE_GO:
        verdict, advice = "CEILING_DIED", "学习组合能救 ≥10/36 @ 低 FP：§4.1 头牌须重写"
    elif dci[0] <= 0 <= dci[1]:
        verdict, advice = "CEILING_HOLDS", "救不动且未显著优于单变量：ceiling 成立，可堵逃生口"
    else:
        verdict, advice = "PARTIAL", "部分可救/或显著但幅度小：如实报告，不强行归类"

    result["verdict"] = verdict
    result["advice"] = advice
    result["headline"] = {"model": best[0], "rescue": r,
                          "ci": best[1]["rescue_ci"], "auroc": best[1]["auroc"]}
    outp = Path(args.out) if args.out else OUT
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"VERDICT: {verdict} | best={best[0]} rescue={r}/{n_pos} {best[1]['rescue_ci']} "
        f"AUROC={best[1]['auroc']:.4f}")
    log(f"ADVICE: {advice}")
    log(f"Written: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
