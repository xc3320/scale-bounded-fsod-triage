"""Export the nine panels for Fig. 1 from the rebuilt cache.

For every image: find novel small GTs whose best proposal has IoU > 0.5 and whose head
argmax is background; record the GT box, the proposal box, the IoU and the maximum
foreground probability (softmax over the 20 foreground classes). Choose nine instances
spread over the four novel classes present, highest IoU first.

输出 data/fig1_items.json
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
vr = str(REPO / "datasets" / "VOCdevkit" / "VOC2007")
v12 = str(REPO / "datasets" / "VOCdevkit" / "VOC2012")
ann, tr, te = voc.prepare_0712(vr, v12, str(D))
sp = voc.build_split(ann, tr, te, 1)
ft_map = sp["ft_map"]
novel = {ft_map[c]: c for c in sp["novel"]}

blob = torch.load(D / "clip_fusion_cache_full.pt", map_location="cpu", weights_only=False)
caches, gts = blob["caches"], blob["gts"]

items = []
gi = 0
for cache in caches:
    props_b, logits = cache["proposals"], cache["logits"]
    sizes = [p.shape[0] for p in props_b]
    lg_chunks, off = [], 0
    for ns in sizes:
        lg_chunks.append(logits[off:off + ns]); off += ns
    for bi in range(len(props_b)):
        props, lg = props_b[bi].float(), lg_chunks[bi]
        oh, ow = cache["orig_sizes"][bi]; rh, rw = cache["image_sizes"][bi]
        sx, sy = ow / rw, oh / rh
        po = props * torch.tensor([sx, sy, sx, sy])
        gt = gts[gi]; gimg = gi; gi += 1
        gb = np.asarray(gt["boxes"], dtype=np.float32).reshape(-1, 4)
        gl = np.asarray(gt["labels"], dtype=np.int64)
        gd = np.asarray(gt["difficult"], dtype=np.int64) if "difficult" in gt else np.zeros(len(gl))
        keep = gd == 0
        gb2, gl2 = gb[keep], gl[keep]
        if len(gb2) == 0:
            continue
        area_a = (po[:, 2] - po[:, 0]).clamp(min=0) * (po[:, 3] - po[:, 1]).clamp(min=0)
        gbt = torch.from_numpy(gb2)
        inter = (torch.min(po[:, None, 2], gbt[None, :, 2]) - torch.max(po[:, None, 0], gbt[None, :, 0])).clamp(min=0) * \
                (torch.min(po[:, None, 3], gbt[None, :, 3]) - torch.max(po[:, None, 1], gbt[None, :, 1])).clamp(min=0)
        area_b = (gbt[:, 2] - gbt[:, 0]).clamp(min=0) * (gbt[:, 3] - gbt[:, 1]).clamp(min=0)
        ious = inter / (area_a[:, None] + area_b[None, :] - inter + 1e-6)
        for j in range(len(gb2)):
            lab = int(gl2[j])
            if lab not in novel:
                continue
            ar = float(area_b[j])
            if ar >= engine.AREA_BINS["small"][1]:
                continue
            col = ious[:, j]
            if float(col.max()) < 0.5:
                continue
            pi = int(col.argmax().item())
            if int(lg[pi].argmax().item()) != 0:
                continue
            # 贴边的框在裁剪图里会被切断，观感上像是画错了；直接跳过
            if gb2[j, 0] < 6 or gb2[j, 1] < 6 or gb2[j, 2] > ow - 6 or gb2[j, 3] > oh - 6:
                continue
            p = torch.softmax(lg[pi].double(), 0)
            items.append({
                "img_index": gimg,
                "img_id": sp["test_ids"][gimg],
                "cls": novel[lab],
                "gt": [round(float(v), 1) for v in gb2[j]],
                "prop": [round(float(v), 1) for v in po[pi].tolist()],
                "iou": round(float(col[pi]), 3),
                "max_fg_prob": round(float(p[1:].max()), 4),
                "img_wh": [int(ow), int(oh)],
            })

print("candidates", len(items))

# 选 9 个：按类别轮转，取 IoU 最高的
by = {}
for it in items:
    by.setdefault(it["cls"], []).append(it)
for k in by:
    by[k].sort(key=lambda d: -d["iou"])
order = sorted(by, key=lambda k: -len(by[k]))
picked = []
while len(picked) < 9:
    added = False
    for k in order:
        if by[k] and len(picked) < 9:
            picked.append(by[k].pop(0)); added = True
    if not added:
        break

(D / "fig1_items.json").write_text(json.dumps(picked, indent=1, ensure_ascii=False),
                                   encoding="utf-8")
for it in picked:
    print(f"{it['img_id']} {it['cls']:12s} iou={it['iou']:.2f} maxfg={it['max_fg_prob']:.4f}")
