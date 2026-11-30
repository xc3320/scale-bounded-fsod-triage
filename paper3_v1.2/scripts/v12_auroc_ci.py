"""Fig.2(a) 所需的 AUROC 95% bootstrap 区间（条件域对照口径，2000 次）。

输出 data/v12_auroc_ci.json
"""
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent / "data"
d = np.load(D / "per_proposal.npz")
mis, fp, predbg, ni = d["mis"], d["fp"], d["fp_predbg"], d["novel_idx"]
fp_c = fp[predbg]


def lse(x):
    m = x.max(1, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(1, keepdims=True))).squeeze(1)


def stats(z):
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
    }


def auroc(pos, neg):
    s = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(s)) + 1.0
    rp = r[:len(pos)].sum()
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


sm, sn = stats(mis), stats(fp_c)
rng = np.random.default_rng(0)
B = 2000
out = {}
for k in sm:
    pos, neg = sm[k], sn[k]
    flip = auroc(pos, neg) < 0.5
    if flip:
        pos, neg = -pos, -neg
    a0 = auroc(pos, neg)
    bs = np.empty(B)
    for b in range(B):
        pi = rng.integers(0, len(pos), len(pos))
        ni_ = rng.integers(0, len(neg), len(neg))
        bs[b] = auroc(pos[pi], neg[ni_])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    out[k] = {"auroc": round(float(a0), 4), "ci": [round(float(lo), 4), round(float(hi), 4)],
              "flipped": bool(flip), "n_pos": len(pos), "n_neg": len(neg)}
    print(f"{k:22s} {a0:.4f}  [{lo:.4f}, {hi:.4f}]")

(D / "v12_auroc_ci.json").write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                      encoding="utf-8")
