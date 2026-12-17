#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 ROS1 rosbag 中的 PointCloud2 话题导出为 .npy 序列，供 `lidar.source: replay` 离线回放。

依赖：ROS1 环境（rospy / rosbag / sensor_msgs）。在已 source /opt/ros/noetic/setup.bash 的终端运行：
    python scripts/rosbag_to_npy.py --bag demo.bag --topic /livox/lidar --out data/lidar_frames \
        --max-frames 300 --step 1
导出的每个文件为 (N,3) float32、LiDAR 坐标系、单位米，文件按帧序号排序。
之后可运行：
    python main.py --mode video --video data/video.avi --lidar replay --lidar-path data/lidar_frames --comm-off
"""
from __future__ import annotations

import argparse
import os
import struct
import sys

import numpy as np


def parse_pointcloud2(msg) -> np.ndarray:
    """按 point_step 结构化解析 x/y/z（FLOAT32）字段，跳过 NaN/Inf。"""
    fields = {f.name: f for f in msg.fields}
    names, formats, offsets = [], [], []
    for name in ("x", "y", "z"):
        f = fields.get(name)
        if f is None or f.datatype != 7:  # sensor_msgs/PointField.FLOAT32 == 7
            raise ValueError(f"unsupported PointCloud2 field {name} (only FLOAT32 x/y/z supported)")
        names.append(name)
        formats.append("<f4")
        offsets.append(f.offset)
    dtype = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": msg.point_step})
    arr = np.frombuffer(msg.data, dtype=dtype, count=msg.width * msg.height)
    pts = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float32)
    return pts[np.isfinite(pts).all(axis=1)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Export PointCloud2 frames from a ROS1 bag to .npy")
    parser.add_argument("--bag", required=True)
    parser.add_argument("--topic", default="/livox/lidar")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means all frames")
    parser.add_argument("--step", type=int, default=1, help="keep every N-th frame")
    args = parser.parse_args(argv)

    try:
        import rosbag  # noqa: F401
    except Exception as e:
        print(f"[FAIL] rosbag not importable ({e}). Source your ROS1 setup.bash first.")
        return 2

    os.makedirs(args.out, exist_ok=True)
    saved, seen, total_pts = 0, 0, 0
    with rosbag.Bag(args.bag) as bag:
        for _, msg, t in bag.read_messages(topics=[args.topic]):
            if seen % max(args.step, 1) == 0:
                pts = parse_pointcloud2(msg)
                np.save(os.path.join(args.out, f"frame_{saved:06d}.npy"), pts)
                total_pts += len(pts)
                saved += 1
                if saved % 20 == 0:
                    print(f"  saved {saved} frames, last frame {len(pts)} pts @ {float(t.to_sec()):.3f}")
            seen += 1
            if args.max_frames and saved >= args.max_frames:
                break
    print(f"Done: {saved} frames -> {args.out}  (avg {total_pts / max(saved, 1):.0f} pts/frame)")
    return 0


if __name__ == "__main__":
    sys.exit(main())