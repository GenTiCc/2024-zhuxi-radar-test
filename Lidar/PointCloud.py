# -*- coding: utf-8 -*-
"""点云队列（战队优化版）。

上游在 import 时就 import rospy/sensor_msgs/open3d，导致无 ROS 环境连检测模块
都无法导入；这里只依赖 NumPy。原来每次 add() 都 vstack 全部帧做一次合并拷贝，
现在改为惰性合并（dirty 标记），只有读取时才拼接。
"""
from __future__ import annotations

from collections import deque
from typing import List, Optional

import numpy as np


class Pcd:
    """薄封装：保留旧名字，实际只持有一个 (N,3) float32 数组。"""

    def __init__(self, pcd_name: str = ""):
        self.points = np.empty((0, 3), dtype=np.float32)
        self.pcd_name = pcd_name

    def set_points(self, pc: np.ndarray):
        self.points = np.asarray(pc, dtype=np.float32).reshape(-1, 3)


class PcdQueue:
    def __init__(self, max_size: int = 10, voxel_size: float = 0.05):
        self.max_size = int(max_size)
        self.voxel_size = voxel_size
        self.queue: deque = deque(maxlen=self.max_size)
        self._pc_all: Optional[np.ndarray] = None  # 惰性缓存
        self.record_times = 0
        self.point_num = 0

    def add(self, pc: np.ndarray):
        pc = np.asarray(pc, dtype=np.float32).reshape(-1, 3)
        self.queue.append(pc)
        if self.record_times < self.max_size:
            self.record_times += 1
        self._pc_all = None  # 只置脏，不立即合并
        self.point_num = sum(len(q) for q in self.queue)

    def get_all_pc(self) -> np.ndarray:
        if self._pc_all is None:
            if not self.queue:
                self._pc_all = np.empty((0, 3), dtype=np.float32)
            else:
                self._pc_all = np.vstack(self.queue)
        return self._pc_all

    def is_full(self) -> bool:
        return self.record_times == self.max_size

    def cal_point_num(self) -> int:
        return sum(len(q) for q in self.queue)

    def clear(self):
        self.queue.clear()
        self._pc_all = None
        self.point_num = 0
        self.record_times = 0

    # ---- 以下为兼容上游的调试接口 ----
    @staticmethod
    def get_median_point(pc: np.ndarray) -> np.ndarray:
        pts = np.asarray(pc, dtype=np.float32)
        if len(pts) == 0:
            return np.empty((0, 3), dtype=np.float32)
        dist = np.linalg.norm(pts, axis=1)
        idx = int(np.argmin(np.abs(dist - np.median(dist))))
        return pts[idx:idx + 1]

    def cluster(self, pc: np.ndarray, eps: float = 0.40, min_points: int = 10):
        from Lidar import geometry as geo
        cluster, centroid = geo.largest_cluster(np.asarray(pc, dtype=np.float32), eps, min_points)
        if centroid is None:
            return np.array([]), np.array([0, 0, 0])
        return cluster, centroid