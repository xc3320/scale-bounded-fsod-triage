#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段1：下载并解包 VOC2007/2012 + 下载 OpenAI CLIP ViT-B-32 权重。
幂等：已完成的文件/解包目录直接跳过；用 .done 标记。可中断续跑。
只下载，不改任何论文稿件/实验脚本。

用法：python stage1_fetch.py
"""
from __future__ import annotations
import os, queue, shutil, subprocess, sys, tarfile, threading, urllib.request, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DS = ROOT / "datasets"
W = ROOT / "weights"
LOG = ROOT / "logs" / "stage1_fetch.log"

VOC_BASE = "https://thor.robots.ox.ac.uk/pascal/VOC"
# 每个文件给一组候选源（按速度优先排列）。实测 thor 单连接 ~21-35KB/s，
# pjreddie 镜像 ~69KB/s；换源前必须 Content-Length 完全一致，否则拒绝混拼。
MIRROR_PJ = "https://pjreddie.com/media/files"
TARS = [
    ("VOCtrainval_06-Nov-2007.tar",
     [f"{VOC_BASE}/voc2007/VOCtrainval_06-Nov-2007.tar"]),
    ("VOCtest_06-Nov-2007.tar",
     [f"{VOC_BASE}/voc2007/VOCtest_06-Nov-2007.tar"]),
    ("VOCtrainval_11-May-2012.tar",
     [f"{MIRROR_PJ}/VOCtrainval_11-May-2012.tar",
      f"{VOC_BASE}/voc2012/VOCtrainval_11-May-2012.tar"]),
]
CLIP_URL = "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt"
CLIP_PATH = W / "ViT-B-32.pt"


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


CHUNK = 32 << 20
NTHREAD = 20


def _content_length(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"},
                                 method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers.get("Content-Length", 0))


def _fetch_chunk(url, a, b, path):
    """下载闭区间 [a, b] 到 path；已存在部分是同一区间的前缀，按字节续传。"""
    want = b - a + 1
    for attempt in range(1, 31):
        have = path.stat().st_size if path.exists() else 0
        if have >= want:
            return True
        if have > want:
            try:
                path.unlink()
            except Exception:
                pass
            have = 0
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0",
                              "Range": f"bytes={a + have}-{b}"})
            with urllib.request.urlopen(req, timeout=60) as r, open(path, "ab") as f:
                while True:
                    c = r.read(1 << 16)
                    if not c:
                        break
                    f.write(c)
                    if path.stat().st_size >= want:
                        break
        except Exception:
            time.sleep(2 + attempt)
    return path.exists() and path.stat().st_size >= want


def _chunk_path(dst, i):
    return dst.with_suffix(dst.suffix + f".c{i:04d}")


def _seed_chunks(seed, dst, spans):
    """把已下载的单流 .part 前缀切进分块文件 —— 不浪费一个字节。
    注意：沙箱禁止 unlink（删除需过回收站），所以用标记文件代替删除。"""
    marker = dst.with_suffix(dst.suffix + ".seeded")
    if marker.exists() or not seed.exists():
        return
    size = seed.stat().st_size
    if size <= 0:
        return
    log(f"SEED 复用已有 {seed.name} ({size/1e6:.0f}MB)")
    with open(seed, "rb") as f:
        for i, (a, b) in enumerate(spans):
            if a >= size:
                break
            p = _chunk_path(dst, i)
            if p.exists():
                continue
            f.seek(a)
            p.write_bytes(f.read(min(b - a + 1, size - a)))
    # 不删旧 .part：删除预算有限，超了会直接杀进程
    log("  (旧 .part 保留，已打 .seeded 标记跳过，拼接时会覆盖)")
    marker.write_text("ok", encoding="utf-8")


def _download_single(url, dst, tmp, done):
    for attempt in range(1, 21):
        have = tmp.stat().st_size if tmp.exists() else 0
        headers = {"User-Agent": "Mozilla/5.0"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r:
                status = getattr(r, "status", 200)
                mode = "ab" if have and status == 206 else "wb"
                if mode == "wb":
                    have = 0
                with open(tmp, mode) as f:
                    while True:
                        c = r.read(1 << 20)
                        if not c:
                            break
                        f.write(c)
            tmp.replace(dst); done.write_text("ok", encoding="utf-8")
            log(f"  OK {dst.name} {dst.stat().st_size/1e6:.0f}MB (single stream)")
            return True
        except Exception as e:
            log(f"  single attempt {attempt}: {type(e).__name__} {e}")
            time.sleep(3)
    return False


def download(url, dst):
    """分块并行下载：服务器是逐连接限速（实测 35KB/s/连接，6 连接≈141KB/s），
    所以按 32MB 切块、20 线程并发；每块独立续传，中断只损失正在写的那一块。
    url 可以是候选源列表：取第一个 Content-Length 可读的源，绝不在同一文件内混源。"""
    done = dst.with_suffix(dst.suffix + ".done")
    if done.exists() and dst.exists() and dst.stat().st_size > 0:
        log(f"SKIP download (done): {dst.name} {dst.stat().st_size/1e6:.0f}MB")
        return True
    tmp = dst.with_suffix(dst.suffix + ".part")
    cands = [url] if isinstance(url, str) else list(url)
    total, url, last_err = 0, cands[0], None
    for u in cands:
        try:
            n = _content_length(u)
        except Exception as e:
            last_err = f"{type(e).__name__} {e}"
            log(f"  源不可达 {u} ({last_err})")
            continue
        if n <= 0:
            continue
        total, url = n, u
        log(f"选定源 {u} ({n/1e6:.0f}MB)")
        break
    if not total:
        log(f"HEAD 全部失败，退回单流: {last_err}")
        return _download_single(cands[0], dst, tmp, done)

    # 完整长度的 .part 直接采用：分块可能已在沙箱删除预算耗尽时被清掉，
    # 但拼接后的整体是完整且已校验长度的，不该再去重下 2GB。
    if tmp.exists() and tmp.stat().st_size == total:
        log(f"REUSE 完整 .part ({total/1e6:.0f}MB)，跳过下载")
        shutil.copyfile(tmp, dst)
        if dst.stat().st_size != total:
            log(f"FAIL {dst.name}: 落盘 {dst.stat().st_size} != {total}")
            return False
        done.write_text("ok", encoding="utf-8")
        log(f"  OK {dst.name} {dst.stat().st_size/1e6:.0f}MB (from .part)")
        return True

    spans = [(s, min(s + CHUNK - 1, total - 1)) for s in range(0, total, CHUNK)]
    _seed_chunks(tmp, dst, spans)

    def complete(i):
        p = _chunk_path(dst, i)
        return p.exists() and p.stat().st_size >= spans[i][1] - spans[i][0] + 1

    pending = [i for i in range(len(spans)) if not complete(i)]
    have_bytes = sum(spans[i][1] - spans[i][0] + 1 for i in range(len(spans))
                     if complete(i))
    log(f"PARALLEL {dst.name}: {total/1e6:.0f}MB, {len(spans)} chunks, "
        f"{len(pending)} TODO, 已有 {have_bytes/1e6:.0f}MB, {NTHREAD} 线程")

    q = queue.Queue()
    for i in pending:
        q.put(i)
    t0, cur = time.time(), [have_bytes]

    def worker():
        while True:
            try:
                i = q.get_nowait()
            except queue.Empty:
                return
            a, b = spans[i]
            if not _fetch_chunk(url, a, b, _chunk_path(dst, i)):
                log(f"  chunk {i} FAILED"); continue
            cur[0] += b - a + 1
            sp = cur[0] / max(1e-6, time.time() - t0)
            log(f"  {dst.name}: {cur[0]/1e6:.0f}/{total/1e6:.0f}MB "
                f"({cur[0]/total:.0%}) {sp/1024:.0f}KB/s")

    ths = [threading.Thread(target=worker, daemon=True) for _ in range(NTHREAD)]
    for t in ths: t.start()
    for t in ths: t.join()

    bad = [i for i in range(len(spans)) if not complete(i)]
    if bad:
        log(f"FAIL {dst.name}: 未完成块 {bad}")
        return False
    log(f"CONCAT {dst.name} ({len(spans)} chunks)")
    # 已拼好的 .part 直接复用：2GB 重拼一次要好几分钟，且中断会留下半截
    if tmp.exists() and tmp.stat().st_size == total:
        log(f"  REUSE 已拼好的 {tmp.name} ({total/1e6:.0f}MB)")
    else:
        with open(tmp, "wb") as out:
            for i in range(len(spans)):
                with open(_chunk_path(dst, i), "rb") as f:
                    shutil.copyfileobj(f, out)
    if tmp.stat().st_size != total:
        log(f"FAIL {dst.name}: 拼接后 {tmp.stat().st_size} != {total}")
        return False
    # 分块清理一律不做：沙箱的安全删除有"每轮 50 次"预算，超预算时直接终止进程
    # （不是抛异常，except 拦不住）。3GB 临时文件换一夜不白跑，值得。
    log(f"COPY -> {dst.name}")
    shutil.copyfile(tmp, dst)
    dsize = dst.stat().st_size if dst.exists() else 0
    if dsize != total:
        log(f"FAIL {dst.name}: 落盘 {dsize} != {total}")
        return False
    done.write_text("ok", encoding="utf-8")
    log(f"  OK {dst.name} {dst.stat().st_size/1e6:.0f}MB in {time.time()-t0:.0f}s")
    return True


def untar(tar_path, marker):
    m = DS / marker
    if m.exists():
        log(f"SKIP untar (marker): {tar_path.name}")
        return True
    log(f"UNTAR {tar_path.name}")
    try:
        with tarfile.open(tar_path, "r:") as t:
            t.extractall(DS)
        m.write_text("ok", encoding="utf-8")
        log(f"  OK untar {tar_path.name}")
        return True
    except Exception as e:
        log(f"  untar failed: {type(e).__name__} {e}")
        return False


def main():
    DS.mkdir(parents=True, exist_ok=True); W.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, urls in TARS:
        dst = DS / name
        if not download(urls, dst): ok = False; break
    if ok:
        for name, _ in TARS:
            if not untar(DS / name, f".{name}.unpacked"): ok = False; break
    if ok:
        if not download(CLIP_URL, CLIP_PATH): ok = False
    # 解包后结构断言：图片数不对说明源文件不完整/被重打包，立即停，不要进训练
    if ok:
        exp = {"VOC2007/JPEGImages": 5011 + 4952, "VOC2012/JPEGImages": 17125,
               "VOC2007/Annotations": 5011 + 4952, "VOC2012/Annotations": 17125}
        devkit = DS / "VOCdevkit"
        for rel, n in exp.items():
            d = devkit / rel
            pat = "*.jpg" if rel.endswith("JPEGImages") else "*.xml"
            got = len(list(d.glob(pat))) if d.exists() else 0
            status = "OK" if got == n else "MISMATCH"
            log(f"COUNT {rel}: {got} (expect {n}) {status}")
            if got != n:
                ok = False
    # 确认 VOCdevkit 结构
    if ok:
        devkit = DS / "VOCdevkit"
        found = sorted([p.name for p in devkit.iterdir()]) if devkit.exists() else []
        log(f"VOCdevkit subdirs: {found}")
        need = {"VOC2007", "VOC2012"}
        if not need.issubset(set(found)):
            log(f"WARN: VOCdevkit missing {need - set(found)}")
            ok = False
    log("STAGE1 RESULT: " + ("OK" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
