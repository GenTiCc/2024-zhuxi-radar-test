# -*- coding: utf-8 -*-
"""激光雷达数据源（战队优化版）。

改动点：
1. rospy / sensor_msgs 改为按需导入：没有 ROS 的环境（Windows、纯检测调试）也能 import；
2. 新增 `lidar.source` 配置：`ros`（默认，订阅 Livox 话题）/ `replay`（回放 .npy 点云序列，
   用于无硬件离线验证/单元测试）/ `none`（不启动点云源）；
3. ROS 回调里用 np.frombuffer 按 point_step 直接解析 PointCloud2，替代逐点 Python 循环
   read_points_list，帧率上限明显提高；
4. 过滤距离时只算一次 norm，避免上游的重复计算。
"""
from __future__ import annotations

import glob
import logging
import os
import threading
import time

import numpy as np

from .PointCloud import PcdQueue

logger = logging.getLogger("radar.lidar")


class Lidar:
    def __init__(self, cfg):
        self.init_flag = False
        self.working_flag = False
        self.threading = None
        self.stop_event = threading.Event()
        self.lock = threading.Lock()

        lidar_cfg = cfg["lidar"]
        self.source = lidar_cfg.get("source", "ros")
        self.height_threshold = float(lidar_cfg.get("height_threshold", 5.5))
        self.min_distance = float(lidar_cfg.get("min_distance", 1.0))
        self.max_distance = float(lidar_cfg.get("max_distance", 40.0))
        self.lidar_topic_name = lidar_cfg.get("lidar_topic_name", "/livox/lidar")
        self.queue_size = int(lidar_cfg.get("queue_size", 10))
        self.pcdQueue = PcdQueue(max_size=self.queue_size)

        self._replay_frames = []
        self._replay_fps = float(lidar_cfg.get("replay_fps", 10.0))
        self._load_replay(lidar_cfg.get("replay_path", ""))

        if self.source == "ros":
            self._init_ros()

    # ---------------------------------------------------------------- init
    def _load_replay(self, path: str):
        if self.source != "replay":
            return
        if os.path.isdir(path):
            files = sorted(glob.glob(os.path.join(path, "*.npy")))
        else:
            files = [path] if path else []
        for f in files:
            arr = np.load(f).astype(np.float32).reshape(-1, 3)
            self._replay_frames.append(arr)
        if not self._replay_frames:
            logger.warning("lidar.source=replay but no .npy frames found at %s", path)

    def _init_ros(self):
        try:
            import rospy
            from sensor_msgs.msg import PointCloud2
        except Exception as e:  # 没有 ROS 环境
            logger.warning("rospy unavailable (%s); lidar disabled. Set lidar.source=replay for offline runs.", e)
            self.source = "none"
            return
        rospy.init_node("laser_listener", anonymous=True, disable_signals=True)
        rospy.Subscriber(self.lidar_topic_name, PointCloud2, self.callback, queue_size=4)
        self.init_flag = True
        self.threading = threading.Thread(target=rospy.spin, daemon=True, name="lidar-ros")

    # ------------------------------------------------------------ control
    def start(self):
        if self.working_flag:
            return
        self.working_flag = True
        if self.source == "ros" and self.threading is not None:
            self.threading.start()
        elif self.source == "replay" and self.threading is None:
            self.threading = threading.Thread(target=self._replay_loop, daemon=True, name="lidar-replay")
            self.threading.start()

    def stop(self):
        if not self.working_flag:
            return
        self.stop_event.set()
        self.working_flag = False
        if self.source == "ros":
            try:
                import rospy
                rospy.signal_shutdown("Stop requested")
            except Exception:
                pass
        elif self.threading is not None:
            self.threading.join(timeout=1.0)
        logger.info("lidar stopped")

    def _replay_loop(self):
        interval = 1.0 / max(self._replay_fps, 1e-3)
        idx = 0
        while self.working_flag and not self.stop_event.is_set() and self._replay_frames:
            fc = self._replay_frames[idx % len(self._replay_frames)]
            idx += 1
            self._push(fc)
            time.sleep(interval)

    # ----------------------------------------------------------- parsing
    def _filter(self, pc: np.ndarray) -> np.ndarray:
        if pc.size == 0:
            return pc.reshape(-1, 3)
        dist = np.linalg.norm(pc, axis=1)
        return pc[(dist > self.min_distance) & (dist < self.max_distance)]

    def _push(self, pc: np.ndarray):
        pc = self._filter(np.asarray(pc, dtype=np.float32).reshape(-1, 3))
        with self.lock:
            self.pcdQueue.add(pc)

    @staticmethod
    def _parse_pointcloud2(msg) -> np.ndarray:
        """把 sensor_msgs/PointCloud2 直接按内存布局解析为 (N,3) float32。"""
        # x/y/z 三个字段通常是 FLOAT32，按 point_step 构造结构化 dtype
        fields = {f.name: f for f in msg.fields}
        names, formats, offsets = [], [], []
        for name in ("x", "y", "z"):
            f = fields.get(name)
            if f is None or f.datatype != 7:  # 7 == FLOAT32
                raise ValueError(f"unsupported PointCloud2 field {name}")
            names.append(name)
            formats.append("<f4")
            offsets.append(f.offset)
        dtype = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": msg.point_step})
        arr = np.frombuffer(msg.data, dtype=dtype, count=msg.width * msg.height)
        pts = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float32)
        pts = pts[np.isfinite(pts).all(axis=1)]
        return pts

    def callback(self, data):
        if self.stop_event.is_set() or not self.working_flag:
            return
        try:
            pc = self._parse_pointcloud2(data)
        except Exception:
            # 回退到 sensor_msgs.point_cloud2 的通用实现
            from sensor_msgs import point_cloud2
            pc = np.array(list(point_cloud2.read_points(data, field_names=("x", "y", "z"), skip_nans=True)),
                          dtype=np.float32).reshape(-1, 3)
        self._push(pc)

    def get_all_pc(self) -> np.ndarray:
        with self.lock:
            return self.pcdQueue.get_all_pc()

    def __del__(self):
        try:
            self.stop()
        except Exception:
            pass