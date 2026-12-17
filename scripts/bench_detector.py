#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""三阶段检测/ROI 分类微基准（测显卡端时延，可选）。

用法（项目根目录，先运行 scripts/download_weights.py）：
    python scripts/bench_detector.py                    # 默认 device=0，rois=6，imgsz 640/320，half 开/关
    python scripts/bench_detector.py --device cpu --rois 4 --repeats 5
"""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="0")
    parser.add_argument("--rois", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args(argv)

    import numpy as np
    import torch
    from ultralytics import YOLO

    dev = args.device
    if dev.isdigit() and not torch.cuda.is_available():
        print("[WARN] CUDA unavailable, fallback to CPU")
        dev = "cpu"
    print(f"torch {torch.__version__} | device={dev} | cuda={torch.cuda.is_available()}",
          f"| {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "")
    w = os.path.join(ROOT, "weights")
    m1 = YOLO(os.path.join(w, "stage_one.pt"), task="detect")
    m2 = YOLO(os.path.join(w, "stage_two.pt"))
    m3 = YOLO(os.path.join(w, "stage_three.pt"))

    img = np.zeros((3036, 4024, 3), dtype=np.uint8)
    half_opts = [True, False] if dev != "cpu" else [False]
    print("\n[stage1] track 4024x3036 -> imgsz 640")
    for half in half_opts:
        for _ in range(args.warmup):
            m1.track(img, persist=True, tracker=os.path.join(ROOT, "configs", "bytetrack.yaml"),
                     verbose=False, device=dev, half=half, imgsz=640)
        ts = []
        for _ in range(args.repeats):
            t = time.perf_counter()
            m1.track(img, persist=True, tracker=os.path.join(ROOT, "configs", "bytetrack.yaml"),
                     verbose=False, device=dev, half=half, imgsz=640)
            ts.append((time.perf_counter() - t) * 1000)
        med = float(np.median(ts))
        print(f"  half={str(half):<5} median {med:7.1f} ms  ({1000 / med:5.1f} fps)")

    rois = [np.random.default_rng(i).integers(0, 255, (180, 220, 3), dtype=np.uint8) for i in range(args.rois)]
    print(f"\n[stage2+stage3] {args.rois} ROIs per call")
    for imgsz in (640, 320):
        for half in half_opts:
            for _ in range(args.warmup):
                m2.predict(rois, conf=0.6, device=dev, half=half, imgsz=imgsz, verbose=False)
                m3.predict(rois, conf=0.5, device=dev, half=half, imgsz=imgsz, verbose=False)
            ts = []
            for _ in range(args.repeats):
                t = time.perf_counter()
                m2.predict(rois, conf=0.6, device=dev, half=half, imgsz=imgsz, verbose=False)
                m3.predict(rois, conf=0.5, device=dev, half=half, imgsz=imgsz, verbose=False)
                ts.append((time.perf_counter() - t) * 1000)
            med = float(np.median(ts))
            print(f"  imgsz={imgsz:<4} half={str(half):<5} median {med:7.1f} ms")

    if torch.cuda.is_available():
        print(f"\nGPU mem: allocated {torch.cuda.memory_allocated() / 1e6:.1f} MB / reserved "
              f"{torch.cuda.memory_reserved() / 1e6:.1f} MB / total {torch.cuda.get_device_properties(0).total_memory / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())