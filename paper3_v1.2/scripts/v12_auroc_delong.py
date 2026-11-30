"""AUROC plus 95% DeLong interval for the eight statistics (conditional-domain pool).

Bootstrap over 183k negatives is needlessly slow; DeLong's variance is the standard
analytic alternative for a single AUC and is exact to O(n log n).

输出 data/v12_auroc_ci.json
"""
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent / "data"
d = np.load(D / "per_proposal.npz")
mis, fp, predbg, ni = d["mis"], d["fp"], d["fp_predbg"], d["novel_idx"]
mis_aux, fp_aux = d["mis_aux"], d["fp_aux"]
fp_c = fp[predbg]
fp_aux_c = fp_aux[predbg]


def lse(x):
    m = x.max(1, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(1, keepdims=True))).squeeze(1)


def stats(z, aux):
    fgb, bg = z[:, 1:], z[:, 0]
    p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    return {
        "logit_margin_novel": fgb[:, ni].max(1) - bg,
        "logit_margin_all_fg": fgb.max(1) - bg,
        "entropy": -(p * np.log(p + 1e-12)).sum(1),
        "max_fg_prob": p[:, 1:].max(1),
        "energy_all": -lse(z),
        "energy_fg": -lse(fgb),
        "max_fg_logit": fgb.max(1),
        "semantic_margin": aux[:, 0],
        "rmag": -aux[:, 1],
    }


def delong(pos, neg):
    """AUC and DeLong SE."""
    pos = np.sort(pos); neg = np.sort(neg)
    n, m = len(pos), len(neg)
    # V10 for each positive: fraction of negatives below it (ties half)
    lo = np.searchsorted(neg, pos, side="left")
    hi = np.searchsorted(neg, pos, side="right")
    v10 = (lo + 0.5 * (hi - lo)) / m
    # V01 for each negative: fraction of positives above it (ties half)
    lo2 = np.searchsorted(pos, neg, side="left")
    hi2 = np.searchsorted(pos, neg, side="right")
    v01 = (n - hi2 + 0.5 * (hi2 - lo2)) / n
    auc = v10.mean()
    s10 = v10.var(ddof=1) if n > 1 else 0.0
    s01 = v01.var(ddof=1) if m > 1 else 0.0
    se = np.sqrt(s10 / n + s01 / m)
    return auc, se


sm, sn = stats(mis, mis_aux), stats(fp_c, fp_aux_c)
out = {}
for k in sm:
    a, se = delong(sn[k], sm[k]) if False else (None, None)  # placeholder
    auc, se = delong(sm[k], sn[k])       # pos = mis, neg = pool
    lo, hi = max(0.0, auc - 1.96 * se), min(1.0, auc + 1.96 * se)
    out[k] = {"auroc": round(float(auc), 4), "ci": [round(float(lo), 4), round(float(hi), 4)],
              "se_delong": round(float(se), 4), "n_pos": int(len(sm[k])),
              "n_neg": int(len(sn[k]))}
    print(f"{k:22s} {auc:.4f}  ±{1.96*se:.4f}  [{lo:.4f}, {hi:.4f}]")

(D / "v12_auroc_ci.json").write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                      encoding="utf-8")
