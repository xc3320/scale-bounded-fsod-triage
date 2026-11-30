"""重算 corr(nsim−bsim, IoU) 按尺寸：与 §3.2 Table 1 同口径，但在重建缓存上。

输出 data/v12_corr.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO))
from fsod import voc, engine  # noqa: E402

D = ROOT / "data"
d = np.load(D / "per_proposal.npz")
novel_idx = d["novel_idx"]
blob = torch.load(D / "clip_fusion_cache_full.pt", map_location="cpu", weights_only=False)
caches, sims, gts = blob["caches"], blob["sims"], blob["gts"]

vr = str(REPO / "datasets" / "VOCdevkit" / "VOC2007")
v12 = str(REPO / "datasets" / "VOCdevkit" / "VOC2012")
ann, tr, te = voc.prepare_0712(vr, v12, str(D))
sp = voc.build_split(ann, tr, te, 1)
ft_map = sp["ft_map"]
novel_labs = {ft_map[c] for c in sp["novel"]}
base_labs = {ft_map[c] for c in sp["base"]}
edges = [("small", 0, engine.AREA_BINS["small"][1]),
         ("medium", engine.AREA_BINS["small"][1], engine.AREA_BINS["medium"][1])]
base_idx = [i for i in range(20) if i not in set(novel_idx.tolist())]

acc = {s: {nm: {"x": [], "y": []} for nm, _, _ in edges} for s in ("novel", "base")}
gi = 0
for ci, cache in enumerate(caches):
    props_b = cache["proposals"]; s_b = sims[ci]
    for bi in range(len(props_b)):
        props = props_b[bi].float()
        s = s_b[bi].float()
        oh, ow = cache["orig_sizes"][bi]; rh, rw = cache["image_sizes"][bi]
        sx, sy = ow / rw, oh / rh
        po = props * torch.tensor([sx, sy, sx, sy])
        gt = gts[gi]; gi += 1
        gb = np.asarray(gt["boxes"], dtype=np.float32).reshape(-1, 4)
        gl = np.asarray(gt["labels"], dtype=np.int64)
        gd = np.asarray(gt["difficult"], dtype=np.int64) if "difficult" in gt else np.zeros(len(gl))
        keep = gd == 0
        gb2, gl2 = gb[keep], gl[keep]
        if len(gb2) == 0:
            continue
        area_a = (po[:, 2] - po[:, 0]).clamp(min=0) * (po[:, 3] - po[:, 1]).clamp(min=0)
        area_b = torch.tensor((gb2[:, 2] - gb2[:, 0]) * (gb2[:, 3] - gb2[:, 1]))
        inter = (torch.min(po[:, None, 2], torch.tensor(gb2)[None, :, 2]) -
                 torch.max(po[:, None, 0], torch.tensor(gb2)[None, :, 0])).clamp(min=0) * \
                (torch.min(po[:, None, 3], torch.tensor(gb2)[None, :, 3]) -
                 torch.max(po[:, None, 1], torch.tensor(gb2)[None, :, 1])).clamp(min=0)
        ious = inter / (area_a[:, None] + area_b[None, :] - inter + 1e-6)
        nsim = s[:, novel_idx].max(1).values
        bsim = s[:, base_idx].max(1).values
        cm = (nsim - bsim).numpy()
        for j in range(len(gb2)):
            col = ious[:, j]
            if float(col.max()) < 0.3:
                continue
            pi = int(col.argmax().item())
            lab = int(gl2[j])
            area = float(area_b[j])
            side = "novel" if lab in novel_labs else ("base" if lab in base_labs else None)
            if side is None:
                continue
            nm = next((n for n, lo, hi in edges if lo <= area < hi), None)
            if nm is None:
                continue
            acc[side][nm]["x"].append(float(cm[pi]))
            acc[side][nm]["y"].append(float(col[pi]))

out = {}
for side in acc:
    out[side] = {}
    for nm in acc[side]:
        x = np.asarray(acc[side][nm]["x"]); y = np.asarray(acc[side][nm]["y"])
        r = float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else None
        out[side][nm] = {"n": int(len(x)), "corr": round(r, 4) if r is not None else None}
        print(side, nm, "n=%d corr=%.4f" % (len(x), r if r else float("nan")))

(D / "v12_corr.json").write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                 encoding="utf-8")
