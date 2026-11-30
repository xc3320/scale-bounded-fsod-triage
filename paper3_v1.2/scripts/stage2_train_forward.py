#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段2：训练base检测器 -> 5shot微调 -> 前向生成CLIP缓存（split 1）。
分岔器实验只需一个 split（导师核心问题：base拟合->novel迁移能否救回）。
幂等：每步输出存在则跳过。日志落盘。不碰任何论文稿件。

用法：python stage2_train_forward.py
"""
from __future__ import annotations
import os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent          # rebuild_2026_11_29
REPO = ROOT.parent                              # repo root
LOG = ROOT / "logs" / "stage2_train_forward.log"
SPLIT = 1
SHOT = 5


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd, cwd, marker=None):
    log(f"RUN {' '.join(cmd)}  (cwd={cwd})")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    # 流式落盘：训练动辄 7 小时，PIPE 攒到最后一旦中断就全丢
    with open(LOG, "a", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, cwd=str(cwd), env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace",
                             bufsize=1)
        tail = []
        for line in p.stdout:
            lf.write(line); lf.flush()
            sys.stdout.write(line); sys.stdout.flush()
            tail.append(line)
            if len(tail) > 40:
                tail.pop(0)
        rc = p.wait()
    if rc != 0:
        log(f"FAIL rc={rc} (tail): {''.join(tail)[-800:]}")
        return False
    log("OK")
    return True


def main():
    R = REPO
    base_out = ROOT / "runs" / f"base_s{SPLIT}"
    ft_out = ROOT / "runs" / f"ft_s{SPLIT}_ctrl_base"
    cache = ROOT / "data" / "clip_fusion_cache_full.pt"
    clip_w = ROOT / "weights" / "ViT-B-32.pt"

    # step 1: base training
    if (base_out / "last.pth").exists():
        log(f"SKIP base training ({base_out}/last.pth exists)")
    else:
        base_out.mkdir(parents=True, exist_ok=True)
        if not run([sys.executable, "-m", "fsod.train_base", "--data", "0712",
                    "--split", str(SPLIT), "--epochs", "12", "--bs", "4",
                    "--lr", "0.02", "--resume", "1",
                    "--out", str(base_out)], ROOT):
            return 1

    # step 2: 5-shot finetune (ctrl_base = standard TFA head, no margin)
    if (ft_out / "ft.pth").exists():
        log(f"SKIP finetune ({ft_out}/ft.pth exists)")
    else:
        ft_out.mkdir(parents=True, exist_ok=True)
        if not run([sys.executable, "-m", "fsod.finetune", "--data", "0712",
                    "--split", str(SPLIT), "--shot", str(SHOT),
                    "--ckpt", str(base_out / "last.pth"),
                    "--out", str(ft_out), "--iters", "2000", "--bs", "4",
                    "--lr", "0.02", "--tag", "ctrl_base"], ROOT):
            return 1

    # step 3: forward + CLIP cache (full 4952 imgs)
    if cache.exists() and cache.stat().st_size > 1_000_000:
        log(f"SKIP forward cache ({cache} exists {cache.stat().st_size/1e6:.0f}MB)")
    else:
        if not clip_w.exists():
            log(f"FAIL: CLIP weight {clip_w} missing")
            return 1
        if not run([sys.executable, "-m", "fsod.eval_clip_fusion",
                    "--ckpt", str(ft_out / "ft.pth"), "--data", "0712",
                    "--split", str(SPLIT), "--shot", str(SHOT),
                    "--max-imgs", "4952", "--topk", "300",
                    "--clip-path", str(clip_w),
                    "--save-cache", str(cache),
                    "--out", str(ROOT / "data" / "clip_fusion_eval.json")], ROOT):
            return 1
    log("STAGE2 RESULT: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
