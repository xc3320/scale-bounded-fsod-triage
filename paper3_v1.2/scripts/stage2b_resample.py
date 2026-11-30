#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段2b：真实尺度重采样复验（2×/4×），重跑论文3 §4.3 的漏斗数字。

为什么要重跑：原重采样输出已删，稿中同时存在 "10/36 仍判背景且定位良好" 与
"17.6% (6/34)" 两个口径，二者不能同时为真；Fig.4(b) 的 14/10/12 命运分解
必须由落盘结果支撑，不能凭记忆填。

输入：runs/ft_s{SPLIT}_ctrl_base/ft.pth（stage2 产出）
输出：data/probe_scale_resample_rerun.json
幂等：输出存在即跳过。
"""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
LOG = ROOT / "logs" / "stage2b_resample.log"
SPLIT = 1


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    ckpt = ROOT / "runs" / f"ft_s{SPLIT}_ctrl_base" / "ft.pth"
    out = ROOT / "data" / "probe_scale_resample_rerun.json"
    if out.exists() and out.stat().st_size > 100:
        log(f"SKIP resample rerun ({out.name} exists)")
        return 0
    if not ckpt.exists():
        log(f"FAIL: ckpt missing {ckpt}")
        return 1
    cmd = [sys.executable, "-u", "-m", "fsod.probe_scale_resample",
           "--ckpt", str(ckpt), "--split", str(SPLIT),
           "--scales", "1,2,4", "--out", str(out)]
    log("RUN " + " ".join(cmd))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    with open(LOG, "a", encoding="utf-8") as lf:
        # cwd 必须是 rebuild 目录：probe_scale_resample 里写死了相对路径
        # "data/clip_fusion_cache_full.pt"，从 repo 根跑会 FileNotFound
        p = subprocess.Popen(cmd, cwd=str(ROOT), env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace",
                             bufsize=1)
        for line in p.stdout:
            lf.write(line); lf.flush()
            sys.stdout.write(line); sys.stdout.flush()
        rc = p.wait()
    if rc != 0:
        log(f"FAIL resample rc={rc}")
        return 1
    if out.exists():
        d = json.loads(out.read_text(encoding="utf-8"))
        log("RESULT scales: " + json.dumps({k: v.get("rate") if isinstance(v, dict) else v
                                            for k, v in d.get("scales", {}).items()},
                                           ensure_ascii=False))
    log("STAGE2B RESULT: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
