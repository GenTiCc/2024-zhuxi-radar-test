#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从上游开源仓库下载三阶段预训练权重，并用 SHA256 校验完整性。

背景：weights/stage_*.pt 合计约 70MB，本仓库不直接分发二进制权重，而是提供可校验的下载脚本，
      权重来源为上游 HUSTLYRM/Hust-Radar-2024（MIT/自定义以源仓库为准）。

用法（在项目根目录）：
    python scripts/download_weights.py             # 下载缺失的权重到 ./weights
    python scripts/download_weights.py --check     # 只校验本地已有文件，不下载
    python scripts/download_weights.py --force     # 强制重新下载
    python scripts/download_weights.py --dir /path/to/weights
如果网络需要代理，先设置环境变量 HTTPS_PROXY=http://127.0.0.1:7897
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM_RAW = "https://raw.githubusercontent.com/HUSTLYRM/Hust-Radar-2024/main/weights/{name}"

# 上游基线提交 8e6a832 对应权重的 SHA256
WEIGHTS = {
    "stage_one.pt": ("cd6d7acf21594a0553fbde0bf1348b682948e2f253fd198be504bf345156b556", 23.5),
    "stage_two.pt": ("45c45c25885ceec375ceebeac04c52e08372e145e2015dde7b5373570ce393ed", 23.3),
    "stage_three.pt": ("c608568a02d20fb2b7fd3d8e7516ef15a84966a2916fe866a552a1d9f954be50", 23.4),
}


def sha256_of(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dst: str, timeout: float = 60.0) -> None:
    tmp = dst + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "zhuxi-radar-weight-fetcher/0.2"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0) or 0)
        done = 0
        while True:
            block = resp.read(1 << 16)
            if not block:
                break
            f.write(block)
            done += len(block)
            if total:
                pct = done * 100.0 / total
                sys.stdout.write(f"\r  {os.path.basename(dst)} {done / 1e6:5.1f}/{total / 1e6:.1f} MB ({pct:5.1f}%)")
                sys.stdout.flush()
    sys.stdout.write(f"\r  {os.path.basename(dst)} {done / 1e6:.1f} MB done in {time.time() - t0:.1f}s          \n")
    os.replace(tmp, dst)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Download and verify Hust radar weights")
    parser.add_argument("--dir", default=os.path.join(ROOT, "weights"), help="weights output directory")
    parser.add_argument("--check", action="store_true", help="only verify local files")
    parser.add_argument("--force", action="store_true", help="re-download even if file exists")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--mirror", default=None, help="custom base URL (default: upstream GitHub raw)")
    args = parser.parse_args(argv)

    os.makedirs(args.dir, exist_ok=True)
    base = (args.mirror or UPSTREAM_RAW)
    failed = 0
    for name, (expected, size_mb) in WEIGHTS.items():
        dst = os.path.join(args.dir, name)
        ok_local = os.path.exists(dst) and sha256_of(dst) == expected
        if args.check:
            print(f"[{'OK' if ok_local else 'MISSING/INVALID'}] {name}  (~{size_mb} MB)")
            failed += 0 if ok_local else 1
            continue
        if ok_local and not args.force:
            print(f"[OK] {name} already exists and sha256 matches")
            continue
        url = base.format(name=name) if "{name}" in base else base.rstrip("/") + "/" + name
        print(f"[GET] {name} <- {url}")
        try:
            download(url, dst, timeout=args.timeout)
        except Exception as e:
            print(f"[FAIL] download {name}: {e}")
            if os.path.exists(dst + ".part"):
                os.remove(dst + ".part")
            failed += 1
            continue
        actual = sha256_of(dst)
        if actual != expected:
            print(f"[FAIL] sha256 mismatch for {name}\n  expected {expected}\n  actual   {actual}")
            failed += 1
        else:
            print(f"[PASS] {name} sha256 verified")
    if failed:
        print(f"{failed} weight(s) not ready. Check network/proxy or pass --mirror.")
        return 1
    print("All weights ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())