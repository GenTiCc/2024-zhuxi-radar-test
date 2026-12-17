#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""端到端冒烟测试：生成合成视频 -> 以无硬件模式启动 main.py -> 校验正常退出与关键日志。

无需相机 / 激光雷达 / 串口 / GPU（有 GPU 会走 GPU）；需要 weights/ 下三个权重文件。
用法：
    python scripts/run_smoke_test.py                 # 自动生成 12 帧合成视频（需 opencv）
    python scripts/run_smoke_test.py --video xxx.avi # 使用自己的视频
    python scripts/run_smoke_test.py --frames 8 --timeout 120
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_demo_video(path: str, frames: int = 12, size=(1280, 720), fps: int = 10) -> None:
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"cannot open VideoWriter for {path}")
    for i in range(frames):
        img = np.full((size[1], size[0], 3), 40, dtype=np.uint8)
        x = 560 + i * 4
        cv2.rectangle(img, (x, 320), (x + 90, 400), (200, 200, 200), -1)
        cv2.circle(img, (x + 45, 300), 18, (180, 180, 180), -1)
        writer.write(img)
    writer.release()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=None, help="use existing video instead of generated demo")
    parser.add_argument("--frames", type=int, default=8, help="max main-loop frames")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--keep-logs", action="store_true", help="print full main.py output")
    args = parser.parse_args(argv)

    weights = [os.path.join(ROOT, "weights", n) for n in ("stage_one.pt", "stage_two.pt", "stage_three.pt")]
    missing = [os.path.basename(w) for w in weights if not os.path.exists(w)]
    if missing:
        print(f"[SKIP] missing weights: {missing}. Run: python scripts/download_weights.py")
        return 2

    tmp_dir = tempfile.mkdtemp(prefix="zhuxi_radar_smoke_")
    video = args.video
    if video is None:
        video = os.path.join(tmp_dir, "demo.avi")
        make_demo_video(video)

    env = dict(os.environ)
    env["RADAR_LOG_DIR"] = os.path.join(tmp_dir, "logs")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    cmd = [sys.executable, os.path.join(ROOT, "main.py"), "--mode", "video", "--video", video,
           "--comm-off", "--lidar", "none", "--headless", "--no-debug", "--max-frames", str(args.frames)]
    print("RUN:", " ".join(cmd))
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              timeout=args.timeout, text=True, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired as e:
        print(f"[FAIL] timeout after {args.timeout}s")
        print((e.stdout or "")[-2000:])
        return 1
    out = proc.stdout or ""
    if args.keep_logs:
        print(out)

    checks = {
        "exit_code==0": proc.returncode == 0,
        "models started warming up/loaded": ("models warmed up" in out) or ("Loading stage-one model" in out),
        "serial degraded to DryRun": "DryRunTransport" in out,
        "enter main loop": "enter main loop" in out,
        "graceful shutdown": ("bye" in out) or ("shutting down" in out),
    }
    ok = all(checks.values())
    print(f"\nSmoke result: {'PASS' if ok else 'FAIL'}  (elapsed {time.time() - t0:.1f}s)")
    for k, v in checks.items():
        print(f"  [{'x' if v else ' '}] {k}")
    if not ok and not args.keep_logs:
        print("---- last 25 lines of main.py output ----")
        print("\n".join(out.splitlines()[-25:]))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())