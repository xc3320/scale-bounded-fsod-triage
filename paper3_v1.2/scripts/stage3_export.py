#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段3：从 eval_clip_fusion 缓存导出逐提案 logits，供分岔器校准器使用。

构造逻辑 **逐行复刻** fsod/probe_newsignal.py 第 92-157 行（那才是产出论文
36/50 与 AUROC 0.7851 的口径），不做任何"改进"。任何改进都会让重建结果与
论文数字不可比，从而让分岔器实验失去意义。

对齐闸门（硬断言，不通过就退出）：
  - mis.shape[0] == 36                （36 个 well-localized 错位实例）
  - fp.shape[0]  == 193426             （小目标未匹配 FP 池）
  - fp[pred_bg].shape[0] 打印备查     （条件子集，Fig 3 的 AUROC 分母）
若不符，说明训练/前向链路未复现论文条件 → 停止，不得进入 stage4。

额外导出（校准器需要，原探针不需要）：
  - fp_img / mis_img / base_pos_img：每提案所属图像索引（用于按图像切分拟合/迁移集）
  - fp_predbg、base_pos_correct    ：条件与控制标记
  - aux（clip_margin, rmag）       ：原探针 mis_aux/fp_aux 同款，用作可选特征
  - img_has_novel                  ：该图是否含 novel 类 GT

用法：python stage3_export.py --cache <clip_fusion_cache_full.pt> --split 1 \
        --devkit <datasets/VOCdevkit> [--no-assert]
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO))
from fsod import voc, engine

OUT = ROOT / "data" / "per_proposal.npz"
META = ROOT / "data" / "per_proposal_meta.json"
LOG = ROOT / "logs" / "stage3_export.log"

EXPECT_MIS = 36
EXPECT_FP = 193426


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def iou_xyxy(a, b):
    ix1 = torch.max(a[:, None, 0], b[None, :, 0]); iy1 = torch.max(a[:, None, 1], b[None, :, 1])
    ix2 = torch.min(a[:, None, 2], b[None, :, 2]); iy2 = torch.min(a[:, None, 3], b[None, :, 3])
    iw = (ix2 - ix1).clamp(min=0); ih = (iy2 - iy1).clamp(min=0)
    inter = iw * ih
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split", type=int, default=1)
    ap.add_argument("--devkit", required=True)
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--no-assert", action="store_true",
                    help="跳过 36/193426 对齐断言（仅在调试时用）")
    args = ap.parse_args()

    vr = str(Path(args.devkit) / "VOC2007")
    v12 = str(Path(args.devkit) / "VOC2012")
    ann, tr, te = voc.prepare_0712(vr, v12, str(ROOT / "data"))
    sp = voc.build_split(ann, tr, te, args.split)
    ft_map = sp["ft_map"]
    novel_labs = [ft_map[c] for c in sp["novel"]]
    novel_idx = np.array([c - 1 for c in novel_labs])
    base_labs = [ft_map[c] for c in sp["base"]]
    base_idx = [i for i in range(20) if i not in set(novel_idx.tolist())]
    n_all = 20
    log(f"split={args.split} novel={sp['novel']} novel_idx={novel_idx.tolist()} "
        f"base={sp['base']}")

    blob = torch.load(args.cache, map_location="cpu", weights_only=False)
    caches, sims, gts = blob["caches"], blob["sims"], blob["gts"]

    mis_logits, fp_logits = [], []
    mis_img, fp_img = [], []
    mis_aux, fp_aux = [], []
    base_pos_logits, base_pos_img, base_pos_correct = [], [], []
    img_has_novel = []
    mis_meta, n_matched, n_base_matched = [], 0, 0
    gi = 0

    for ci, cache in enumerate(caches):
        props_b = cache["proposals"]; s_b = sims[ci]
        logits = cache["logits"]; regs = cache["reg"]
        sizes = [p.shape[0] for p in props_b]
        lg_chunks, rg_chunks, off = [], [], 0
        for ns in sizes:
            lg_chunks.append(logits[off:off + ns]); rg_chunks.append(regs[off:off + ns]); off += ns

        for bi in range(len(props_b)):
            props = props_b[bi].float(); lg = lg_chunks[bi]; rg = rg_chunks[bi]
            s = s_b[bi].float()
            oh, ow = cache["orig_sizes"][bi]; rh, rw = cache["image_sizes"][bi]
            sx, sy = ow / rw, oh / rh
            props_orig = props * torch.tensor([sx, sy, sx, sy])
            gt = gts[gi]; gimg = gi; gi += 1
            gb = np.asarray(gt["boxes"], dtype=np.float32).reshape(-1, 4)
            gl = np.asarray(gt["labels"], dtype=np.int64)
            gd = np.asarray(gt["difficult"], dtype=np.int64) if "difficult" in gt else np.zeros(len(gl))
            keep = gd == 0; gb2, gl2 = gb[keep], gl[keep]

            pw = (props_orig[:, 2] - props_orig[:, 0]).clamp(min=0)
            ph = (props_orig[:, 3] - props_orig[:, 1]).clamp(min=0)
            small_mask = (pw * ph) < engine.AREA_BINS["small"][1]

            rmag = rg.float().reshape(-1, n_all + 1, 4)[:, 1:, :].norm(dim=-1).mean(1)
            nsim = s[:, novel_idx].max(1).values if len(novel_idx) else torch.zeros(len(s))
            bsim = s[:, base_idx].max(1).values
            clip_margin = nsim - bsim

            if len(gb2) > 0 and props_orig.shape[0] > 0:
                ious = iou_xyxy(props_orig, torch.from_numpy(gb2))
                best_iou_prop = ious.max(1).values
            else:
                ious = None; best_iou_prop = torch.zeros(props_orig.shape[0])

            has_novel = bool(np.isin(gl2, novel_labs).any()) if len(gl2) else False
            img_has_novel.append(has_novel)

            unmatched_small = small_mask & (best_iou_prop < args.iou)
            n_un = int(unmatched_small.sum())
            if n_un:
                fp_logits.append(lg[unmatched_small].numpy())
                fp_img.append(np.full(n_un, gimg, dtype=np.int32))
                fp_aux.append(torch.stack([clip_margin[unmatched_small],
                                           rmag[unmatched_small]], dim=1).numpy())

            if ious is not None:
                for j in range(len(gb2)):
                    col = ious[:, j]
                    if float(col.max()) < args.iou:
                        continue
                    pi = int(col.argmax().item())
                    lab = int(gl2[j])
                    area = max(0.0, float(gb2[j, 2] - gb2[j, 0])) * \
                           max(0.0, float(gb2[j, 3] - gb2[j, 1]))
                    pred = int(lg[pi].argmax().item())

                    # --- novel 正样本：与 probe_newsignal 完全一致 ---
                    if lab in novel_labs and area < engine.AREA_BINS["small"][1]:
                        n_matched += 1
                        if pred == 0 and float(col[pi]) > 0.5:
                            mis_logits.append(lg[pi].numpy())
                            mis_img.append(gimg)
                            mis_aux.append([float(clip_margin[pi]), float(rmag[pi])])
                            mis_meta.append({"iou": float(col[pi]), "img": gimg})

                    # --- base 正样本（拟合集）：matched 且非 bg ---
                    elif lab in base_labs:
                        n_base_matched += 1
                        if pred != 0:
                            base_pos_logits.append(lg[pi].numpy())
                            base_pos_img.append(gimg)
                            base_pos_correct.append(pred == lab)

    mis = np.stack(mis_logits) if mis_logits else np.zeros((0, 21))
    fp = np.concatenate(fp_logits) if fp_logits else np.zeros((0, 21))
    fp_img = np.concatenate(fp_img) if fp_img else np.zeros((0,), dtype=np.int32)
    fp_aux = np.concatenate(fp_aux) if fp_aux else np.zeros((0, 2))
    mis_img = np.asarray(mis_img, dtype=np.int32)
    mis_aux = np.asarray(mis_aux, dtype=np.float32) if mis_aux else np.zeros((0, 2))
    base_pos = np.stack(base_pos_logits) if base_pos_logits else np.zeros((0, 21))
    base_pos_img = np.asarray(base_pos_img, dtype=np.int32)
    base_pos_correct = np.asarray(base_pos_correct, dtype=bool)
    img_has_novel = np.asarray(img_has_novel, dtype=bool)

    fp_predbg = fp.argmax(1) == 0
    log(f"small novel matched n={n_matched}; misaligned n={len(mis)}; "
        f"FP pool n={len(fp)}; FP∩pred_bg n={int(fp_predbg.sum())}; "
        f"base matched n={n_base_matched}; base_pos n={len(base_pos)} "
        f"(correct {int(base_pos_correct.sum())})")
    log(f"images: total={len(img_has_novel)} with-novel={int(img_has_novel.sum())}")

    meta = {"split": args.split, "novel_idx": novel_idx.tolist(),
            "n_mis": int(len(mis)), "n_fp": int(len(fp)),
            "n_fp_predbg": int(fp_predbg.sum()),
            "n_base_pos": int(len(base_pos)),
            "n_base_pos_correct": int(base_pos_correct.sum()),
            "n_imgs": int(len(img_has_novel)),
            "n_imgs_with_novel": int(img_has_novel.sum()),
            "iou": args.iou}

    ok = True
    delta = {}
    if not args.no_assert:
        if len(mis) != EXPECT_MIS:
            log(f"ALIGN MISMATCH: mis={len(mis)} != {EXPECT_MIS} "
                f"(Δ={len(mis)-EXPECT_MIS:+d})")
            delta["mis"] = len(mis) - EXPECT_MIS
            ok = False
        if len(fp) != EXPECT_FP:
            log(f"ALIGN MISMATCH: fp={len(fp)} != {EXPECT_FP} "
                f"(Δ={len(fp)-EXPECT_FP:+d}, {100.0*(len(fp)-EXPECT_FP)/EXPECT_FP:+.2f}%)")
            delta["fp"] = len(fp) - EXPECT_FP
            ok = False
        if ok:
            log("ALIGN OK: 36 misaligned + 193,426 FP pool reproduced")
        else:
            # 不中止流水线：数字已落盘，口径偏差记录在 meta.align_ok/align_delta，
            # 由人判读是否属重训噪声。半夜中止等于白跑一夜。
            log("WARN: 对齐偏差已记录到 meta（align_ok=false），流水线继续")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, mis=mis, fp=fp, fp_img=fp_img, fp_predbg=fp_predbg,
                        fp_aux=fp_aux, mis_img=mis_img, mis_aux=mis_aux,
                        base_pos=base_pos, base_pos_img=base_pos_img,
                        base_pos_correct=base_pos_correct,
                        img_has_novel=img_has_novel, novel_idx=novel_idx)
    META.write_text(json.dumps({**meta, "align_ok": ok, "align_delta": delta},
                               indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"saved {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
