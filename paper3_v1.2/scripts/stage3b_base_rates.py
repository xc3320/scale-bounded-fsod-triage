"""base 侧尺寸别错位率：与 stage3 完全同一缓存、同一匹配口径。

动机：§3.2 的对照数（small base 33.0%，143/433）来自原始跑的探针，而 novel 侧
已换成重建跑（51/44/37）。半新半旧不可接受，故用同一缓存重算 base 侧。

用法：python stage3b_base_rates.py --cache data/clip_fusion_cache_full.pt --split 1
输出：data/base_rates.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO))

from fsod import voc, engine  # noqa: E402
from fsod.voc import NOVEL_SPLITS, VOC_CLASSES  # noqa: E402

D = Path(__file__).resolve().parent / "data"
LOG = Path(__file__).resolve().parent / "logs" / "stage3b_base_rates.log"


def log(msg):
    print(msg, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")


def iou_xyxy(a, b):
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    inter = (torch.min(a[:, None, 2], b[None, :, 2]) - torch.max(a[:, None, 0], b[None, :, 0])).clamp(min=0) * \
            (torch.min(a[:, None, 3], b[None, :, 3]) - torch.max(a[:, None, 1], b[None, :, 1])).clamp(min=0)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split", type=int, default=1)
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--devkit", default=str(ROOT.parent / "datasets" / "VOCdevkit"))
    args = ap.parse_args()

    vr = str(Path(args.devkit) / "VOC2007")
    v12 = str(Path(args.devkit) / "VOC2012")
    ann, tr, te = voc.prepare_0712(vr, v12, str(ROOT / "data"))

    sp = voc.build_split(ann, tr, te, args.split)
    ft_map = sp["ft_map"]
    novel_labs = {ft_map[c] for c in sp["novel"]}
    base_labs = {ft_map[c] for c in sp["base"]}
    bins = engine.AREA_BINS
    edges = [("small", 0, bins["small"][1]), ("medium", bins["small"][1], bins["medium"][1]),
             ("large", bins["medium"][1], float("inf"))]

    blob = torch.load(args.cache, map_location="cpu", weights_only=False)
    caches, gts = blob["caches"], blob["gts"]

    stat = {side: {nm: {"matched": 0, "bg": 0, "bg_good": 0}
                   for nm, _, _ in edges} for side in ("base", "novel")}
    gi = 0
    for cache in caches:
        props_b = cache["proposals"]
        logits = cache["logits"]
        sizes = [p.shape[0] for p in props_b]
        lg_chunks, off = [], 0
        for ns in sizes:
            lg_chunks.append(logits[off:off + ns]); off += ns

        for bi in range(len(props_b)):
            props = props_b[bi].float(); lg = lg_chunks[bi]
            oh, ow = cache["orig_sizes"][bi]; rh, rw = cache["image_sizes"][bi]
            sx, sy = ow / rw, oh / rh
            props_orig = props * torch.tensor([sx, sy, sx, sy])
            gt = gts[gi]; gi += 1
            gb = np.asarray(gt["boxes"], dtype=np.float32).reshape(-1, 4)
            gl = np.asarray(gt["labels"], dtype=np.int64)
            gd = np.asarray(gt["difficult"], dtype=np.int64) if "difficult" in gt else np.zeros(len(gl))
            keep = gd == 0
            gb2, gl2 = gb[keep], gl[keep]
            if len(gb2) == 0 or props_orig.shape[0] == 0:
                continue
            ious = iou_xyxy(props_orig, torch.from_numpy(gb2))
            for j in range(len(gb2)):
                col = ious[:, j]
                if float(col.max()) < args.iou:
                    continue
                pi = int(col.argmax().item())
                lab = int(gl2[j])
                area = max(0.0, float(gb2[j, 2] - gb2[j, 0])) * \
                       max(0.0, float(gb2[j, 3] - gb2[j, 1]))
                side = "novel" if lab in novel_labs else ("base" if lab in base_labs else None)
                if side is None:
                    continue
                nm = next((n for n, lo, hi in edges if lo <= area < hi), None)
                if nm is None:
                    continue
                pred = int(lg[pi].argmax().item())
                s = stat[side][nm]
                s["matched"] += 1
                if pred == 0:
                    s["bg"] += 1
                    if float(col[pi]) > 0.5:
                        s["bg_good"] += 1

    out = {}
    for side in ("novel", "base"):
        out[side] = {}
        for nm, _, _ in edges:
            s = stat[side][nm]
            s["bg_rate"] = round(s["bg"] / s["matched"], 4) if s["matched"] else None
            s["misalign_rate"] = round(s["bg_good"] / s["matched"], 4) if s["matched"] else None
            out[side][nm] = s
            log(f"{side:5s} {nm:6s} matched={s['matched']:5d} bg={s['bg']:4d} "
                f"bg_good={s['bg_good']:4d} bg_rate={s['bg_rate']} mis={s['misalign_rate']}")

    (D / "base_rates.json").write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                       encoding="utf-8")
    log("saved data/base_rates.json")


if __name__ == "__main__":
    main()
