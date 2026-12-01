"""Reproduce the Proposition 2 correlation premise (Main Text Section 5).

corr(S, rmag) over (a) the full proposal bank and (b) the small-area
subpopulation, where
    S    = max_novel CLIP similarity - max_base CLIP similarity
    rmag = mean L2 norm of the foreground regression displacements

Replaces the development-run values (n = 209,421; -0.036 / +0.115) that
could not be reproduced from any released artifact.  All inputs are the
replication-run cache shipped with release tag paper3-v1.2.

Run from rebuild_2026_11_29/:
    python v12_prop2_corr.py
Writes data/v12_prop2_corr.json
"""
import json
from pathlib import Path

import numpy as np
import torch

from fsod import engine

D = Path(__file__).resolve().parent / "data"
d = np.load(D / "per_proposal.npz")
novel_idx = d["novel_idx"].tolist()
base_idx = [i for i in range(20) if i not in set(novel_idx)]

blob = torch.load(D / "clip_fusion_cache_full.pt", map_location="cpu", weights_only=False)
caches, sims = blob["caches"], blob["sims"]

n_full = n_small = 0
S_all, R_all, S_small, R_small = [], [], [], []
for ci, cache in enumerate(caches):
    for bi, props in enumerate(cache["proposals"]):
        p = props.float()
        s = sims[ci][bi].float()
        oh, ow = cache["orig_sizes"][bi]
        rh, rw = cache["image_sizes"][bi]
        po = p * torch.tensor([oh / rh, ow / rw, oh / rh, ow / rw])
        pw = (po[:, 2] - po[:, 0]).clamp(min=0)
        ph = (po[:, 3] - po[:, 1]).clamp(min=0)
        small = ((pw * ph) < engine.AREA_BINS["small"][1]).numpy()
        reg = cache["reg"][bi * 300:(bi + 1) * 300].float()
        rmag = reg.reshape(-1, 21, 4)[:, 1:, :].norm(dim=-1).mean(1).numpy()
        cm = (s[:, novel_idx].max(1).values - s[:, base_idx].max(1).values).numpy()
        n_full += len(cm)
        n_small += int(small.sum())
        S_all.append(cm); R_all.append(rmag)
        S_small.append(cm[small]); R_small.append(rmag[small])

out = {}
for name, (S, R, n) in {
    "full_bank": (np.concatenate(S_all), np.concatenate(R_all), n_full),
    "small_subpopulation": (np.concatenate(S_small), np.concatenate(R_small), n_small),
}.items():
    out[name] = {"n": n, "corr_S_rmag": round(float(np.corrcoef(S, R)[0, 1]), 4)}
    print(name, "n=%d corr=%.4f" % (n, out[name]["corr_S_rmag"]))

(D / "v12_prop2_corr.json").write_text(
    json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print("[saved]", D / "v12_prop2_corr.json")
