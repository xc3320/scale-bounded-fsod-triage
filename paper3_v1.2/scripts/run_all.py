#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""总编排：按顺序跑 stage1(下载) -> stage2(训练+前向) -> stage3(导出) -> stage4(校准器)。
每阶段幂等；中断后重跑本脚本会跳过已完成阶段。全程落盘日志。

2026-11-29 修订：子进程输出改流式（边跑边写 logs/run_all.log + 各自 stage 日志），
不再 PIPE 攒到最后才落盘 —— 训练 7 小时时崩溃/中断也不会丢进度。

用法：python run_all.py
"""
from __future__ import annotations
import os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "logs" / "run_all.log"


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_stage(script, extra=None):
    cmd = [sys.executable, str(ROOT / script)] + (extra or [])
    log(f"=== STAGE {script} ===")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    with open(LOG, "a", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, cwd=str(ROOT), env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace",
                             bufsize=1)
        for line in p.stdout:
            lf.write(line)
            lf.flush()
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = p.wait()
    if rc != 0:
        log(f"STAGE {script} FAILED rc={rc}")
        return False
    log(f"STAGE {script} DONE")
    return True


def main():
    devkit = ROOT / "datasets" / "VOCdevkit"
    cache = ROOT / "data" / "clip_fusion_cache_full.pt"
    if not run_stage("stage1_fetch.py"):
        return 1
    if not run_stage("stage2_train_forward.py"):
        return 1
    # 2b：真实尺度重采样复验（重跑 §4.3 漏斗，定案 6/34 与 10/36 的矛盾）
    if not run_stage("stage2b_resample.py"):
        return 1
    if not run_stage("stage3_export.py", ["--cache", str(cache), "--split", "1",
                                          "--devkit", str(devkit)]):
        return 1
    if not run_stage("stage4_calibrator.py"):
        return 1
    log("ALL STAGES DONE — 读 data/calibrator_result.json 看分岔器判定")
    return 0


if __name__ == "__main__":
    sys.exit(main())
