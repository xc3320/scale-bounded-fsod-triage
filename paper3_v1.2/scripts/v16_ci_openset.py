# -*- coding: utf-8 -*-
"""v1.6 patch-window computation: DeLong CIs + open-set naive baselines.

Inputs : paper3_v1.2/results/per_proposal.npz (released replication run)
Outputs: v1.6_补丁窗/data/v16_ci_openset.json

Zero new models, zero new forward passes: score-level only, on the released cache.
A1: DeLong 95% CI for novel-logit-margin AUROC, conditional-background domain
    vs full FP pool, to test the "conditional-domain is better" wording.
A5/Tier C: MSP / energy / max-logit on the same cache, AUROC against the FP pool.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(r"E:\WorkBuddy\spaces\2026_11_18_08-47-15")
NPZ = ROOT / "repo_scale-bounded-fsod-triage" / "paper3_v1.2" / "results" / "per_proposal.npz"
OUT = ROOT / "导师送审_论文3_语义定位错位现象分析_PR一区主攻" / "v1.2_送审" / "v1.6_补丁窗" / "data" / "v16_ci_openset.json"

d = np.load(NPZ)
mis, fp, predbg, ni = d["mis"], d["fp"], d["fp_predbg"], d["novel_idx"]
fp_c = fp[predbg]


def softmax(z):
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def lse(z):
    m = z.max(1, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(1, keepdims=True))).squeeze(1)


def stats(z):
    fg = z[:, 1:]
    p = softmax(z)
    return {
        "novel_logit_margin": fg[:, ni].max(1) - z[:, 0],
        "MSP": p.max(1),                 # max softmax probability over 21 classes
        "energy": lse(z),                # log-sum-exp of all 21 logits
        "max_logit": z.max(1),           # maximum of all 21 logits
        "max_fg_prob": p[:, 1:].max(1),
        "entropy": -(p * np.log(p + 1e-12)).sum(1),
    }


def auc_delong(pos, neg):
    """AUROC and DeLong analytic SE (two-sample, tie-corrected)."""
    pos = np.sort(np.asarray(pos, float))
    neg = np.sort(np.asarray(neg, float))
    n, m = len(pos), len(neg)
    lo = np.searchsorted(neg, pos, side="left")
    hi = np.searchsorted(neg, pos, side="right")
    v10 = (lo + 0.5 * (hi - lo)) / m
    lo2 = np.searchsorted(pos, neg, side="left")
    hi2 = np.searchsorted(pos, neg, side="right")
    v01 = (n - hi2 + 0.5 * (hi2 - lo2)) / n
    auc = float(v10.mean())
    se = float(np.sqrt(v10.var(ddof=1) / n + v01.var(ddof=1) / m))
    return auc, se


sm, sn, snc = stats(mis), stats(fp), stats(fp_c)
out = {"source": str(NPZ), "n_pos": int(len(mis)), "n_neg_full": int(len(fp)),
       "n_neg_conditional": int(len(fp_c)), "auroc": {}, "openset_baselines": {}}

for k in sm:
    a_f, se_f = auc_delong(sm[k], sn[k])
    a_c, se_c = auc_delong(sm[k], snc[k])
    out["auroc"][k] = {
        "full_pool": {"auc": round(a_f, 4), "ci95": [round(max(0, a_f - 1.96 * se_f), 4), round(min(1, a_f + 1.96 * se_f), 4)]},
        "conditional": {"auc": round(a_c, 4), "ci95": [round(max(0, a_c - 1.96 * se_c), 4), round(min(1, a_c + 1.96 * se_c), 4)]},
    }

# Tier C baselines: report both directions (raw AUC and flipped 1-AUC), flag which
# orientation the statistic uses as an open-set/object-confidence score.
for k in ("MSP", "energy", "max_logit"):
    a, se = auc_delong(sm[k], snc[k])
    out["openset_baselines"][k] = {
        "conditional_pool": {
            "auc_raw": round(a, 4),
            "ci95_raw": [round(max(0, a - 1.96 * se), 4), round(min(1, a + 1.96 * se), 4)],
            "auc_object_high": round(max(a, 1 - a), 4),
            "orientation": "higher = more object-like" if a > 0.5 else "lower = more object-like",
        }
    }
    a2, se2 = auc_delong(sm[k], sn[k])
    out["openset_baselines"][k]["full_pool"] = {
        "auc_raw": round(a2, 4),
        "ci95_raw": [round(max(0, a2 - 1.96 * se2), 4), round(min(1, a2 + 1.96 * se2), 4)],
        "auc_object_high": round(max(a2, 1 - a2), 4),
    }

# overlap test for the A1 wording
c = out["auroc"]["novel_logit_margin"]["conditional"]["ci95"]
f = out["auroc"]["novel_logit_margin"]["full_pool"]["ci95"]
out["A1_overlap_conditional_vs_full"] = bool(not (c[0] > f[1] or f[0] > c[1]))

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=2, ensure_ascii=False))
