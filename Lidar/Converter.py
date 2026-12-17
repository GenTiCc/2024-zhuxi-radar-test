# -*- coding: utf-8 -*-
"""Lidar -> Camera -> Field 坐标变换与目标定位（战队优化版）。

相比上游 Hust-Radar-2024 的改动：
1. 去掉对 CuPy / Open3D 的硬依赖，整条主链路线只用 NumPy（CuPy 仅在显式开启时可选）；
2. 每帧只做一次全量点云投影（project_all），检测框关联用 O(1) 布尔掩码切片；
3. 体素降采样、DBSCAN、中值回退全部向量化，封装在 Lidar.geometry 中，可单元测试；
4. 场地标定（四点 PnP 结果）支持落盘 / 读取，重启后不必每次手点四点。
"""
from __future__ import annotations

import os
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import yaml

from Lidar import geometry as geo


class Converter:
    def __init__(self, my_color: str, data_loader_path: str = "configs/converter_config.yaml"):
        with open(data_loader_path, "r", encoding="utf-8") as file:
            data_loader = yaml.safe_load(file)
        self.my_color = my_color
        self.data_loader_path = data_loader_path
        self.left_up = data_loader["field"][my_color]["left_up"]
        self.left_down = data_loader["field"][my_color]["left_down"]
        self.right_down = data_loader["field"][my_color]["right_down"]
        self.right_up = data_loader["field"][my_color]["right_up"]
        # LiDAR -> Camera 外参
        self.R = np.array(data_loader["calib"]["extrinsic"]["R"]["data"], dtype=np.float64).reshape(
            (data_loader["calib"]["extrinsic"]["R"]["rows"], data_loader["calib"]["extrinsic"]["R"]["cols"]))
        self.T = np.array(data_loader["calib"]["extrinsic"]["T"]["data"], dtype=np.float64).reshape(
            (data_loader["calib"]["extrinsic"]["T"]["rows"], data_loader["calib"]["extrinsic"]["T"]["cols"]))
        # 相机内参
        self.cx = float(data_loader["calib"]["intrinsic"]["cx"])
        self.cy = float(data_loader["calib"]["intrinsic"]["cy"])
        self.fx = float(data_loader["calib"]["intrinsic"]["fx"])
        self.fy = float(data_loader["calib"]["intrinsic"]["fy"])
        self.max_depth = float(data_loader["params"]["max_depth"])
        self.width = int(data_loader["params"]["width"])
        self.height = int(data_loader["params"]["height"])
        # 聚类 / 滤波参数
        self.eps = float(data_loader["cluster"]["eps"])
        self.min_points = int(data_loader["cluster"]["min_points"])
        self.print_cluster_progress = bool(data_loader["cluster"].get("print_progress", False))
        self.nb_neighbors = int(data_loader["filter"]["nb_neighbors"])
        self.std_ratio = float(data_loader["filter"]["std_ratio"])
        self.voxel_size = float(data_loader["filter"]["voxel_size"])
        self.distortion_matrix = np.array(data_loader["calib"]["distortion"]["data"], dtype=np.float64)

        # 4x4 外参矩阵（LiDAR -> Camera）
        self.extrinsic_matrix = np.eye(4, dtype=np.float64)
        self.extrinsic_matrix[:3, :3] = self.R
        self.extrinsic_matrix[:3, 3:4] = self.T
        self.extrinsic_matrix_inv = np.linalg.inv(self.extrinsic_matrix)
        # Camera -> Field 标定结果（camera_to_field_init 中初始化）
        self.camera_to_field_matrix: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ 标定
    def camera_to_field_init(self, capture=None, calib_path: Optional[str] = None, interactive: bool = True):
        """初始化 Camera->Field 变换。

        优先从 calib_path（yaml）读取已保存的矩阵；没有则通过手选四点 + solvePnP 求解，
        求解成功后回写 calib_path，便于无头（headless）重启直接复用。
        """
        if calib_path and os.path.exists(calib_path):
            try:
                with open(calib_path, "r", encoding="utf-8") as f:
                    saved = yaml.safe_load(f) or {}
                if saved.get("color", self.my_color) == self.my_color and "camera_to_field_matrix" in saved:
                    m = np.array(saved["camera_to_field_matrix"], dtype=np.float64).reshape(4, 4)
                    self.camera_to_field_matrix = m
                    print(f"[Converter] loaded saved field calibration from {calib_path}")
                    return
            except Exception as e:  # 标定文件损坏时回退到手选
                print(f"[Converter] failed to load calibration {calib_path}: {e}")

        if not interactive or capture is None:
            raise RuntimeError("no saved field calibration and interactive picking disabled")

        from camera_locator.anchor import Anchor
        from camera_locator.point_picker import PointsPicker

        anchor = Anchor()
        pp = PointsPicker()
        while True:
            image = capture.get_frame()
            if image is None:
                continue
            show_image = cv2.resize(image, (1920, 1080))
            cv2.imshow("clear press y else n", show_image)
            key = cv2.waitKey(0)
            if key != ord("y"):
                continue
            pp.caller(image, anchor)
            true_points = np.array([self.left_up, self.left_down, self.right_down, self.right_up], dtype=np.float32)
            pixel_points = np.array(anchor.vertexes, dtype=np.float32)
            _, rotation_vector, translation_vector = cv2.solvePnP(
                true_points, pixel_points, self._intrinsic_matrix(), self.distortion_matrix)
            rotation_matrix = cv2.Rodrigues(rotation_vector)[0]  # Field -> Camera
            transformation_matrix = np.eye(4, dtype=np.float64)
            transformation_matrix[:3, :3] = rotation_matrix
            transformation_matrix[:3, 3] = translation_vector.reshape(-1)
            camera_to_field = np.linalg.inv(transformation_matrix)
            # 标定点单位是 mm，平移部分转为 m
            camera_to_field[:3, 3] /= 1000.0
            self.camera_to_field_matrix = camera_to_field
            print("camera_to_field_matrix\n", camera_to_field)
            if calib_path:
                self.save_field_calibration(calib_path)
            break

    def save_field_calibration(self, calib_path: str):
        os.makedirs(os.path.dirname(os.path.abspath(calib_path)), exist_ok=True)
        payload = {
            "color": self.my_color,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "field_points_mm": {"left_up": self.left_up, "left_down": self.left_down,
                                "right_down": self.right_down, "right_up": self.right_up},
            "camera_to_field_matrix": self.camera_to_field_matrix.reshape(-1).tolist(),
        }
        with open(calib_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(payload, f, allow_unicode=True)

    def _intrinsic_matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=np.float64)

    # ------------------------------------------------------- 坐标变换（NumPy）
    def lidar_to_camera_np(self, pc_lidar: np.ndarray) -> np.ndarray:
        """LiDAR 坐标点 (N,3) -> 相机坐标点 (N,3)。"""
        pc = np.asarray(pc_lidar, dtype=np.float64)
        if pc.size == 0:
            return np.empty((0, 3), dtype=np.float32)
        return (pc @ self.R.T + self.T.reshape(1, 3)).astype(np.float32)

    def camera_to_lidar_np(self, pc_cam: np.ndarray) -> np.ndarray:
        pc = np.asarray(pc_cam, dtype=np.float64)
        if pc.size == 0:
            return np.empty((0, 3), dtype=np.float32)
        return (pc @ self.extrinsic_matrix_inv[:3, :3].T + self.extrinsic_matrix_inv[:3, 3]).astype(np.float32)

    def project_all(self, pc_cam: np.ndarray) -> np.ndarray:
        """整帧点云一次性投影到图像平面，返回 (N,3) 的 (u, v, z)。"""
        return geo.project_points(pc_cam, self.fx, self.fy, self.cx, self.cy)

    def locate_target(self, pc_cam: np.ndarray, uvz: np.ndarray, xywh_box, shrink: float = 1.01) -> geo.LocateResult:
        """在已投影点云中定位一个检测框（xywh 中心格式）对应的三维目标中心。"""
        cx, cy, w, h = xywh_box
        nw, nh = w / shrink, h / shrink
        box = (cx - nw / 2.0, cy - nh / 2.0, cx + nw / 2.0, cy + nh / 2.0)
        return geo.locate_in_box(pc_cam, uvz, box, self.max_depth, self.voxel_size, self.eps, self.min_points)

    def camera_to_image(self, pc_cam: np.ndarray) -> np.ndarray:
        """兼容旧接口：相机坐标点云 -> (u, v, z)。"""
        return self.project_all(pc_cam)

    def camera_to_field(self, point) -> np.ndarray:
        if self.camera_to_field_matrix is None:
            raise RuntimeError("camera_to_field_matrix is not initialized")
        p = np.hstack((np.asarray(point, dtype=np.float64), 1.0))
        return (self.camera_to_field_matrix @ p)[:3]

    def get_distance(self, point) -> float:
        point = np.array(point, dtype=np.float64)
        return float(np.sqrt(np.sum(point ** 2)))

    @staticmethod
    def get_distance_between_2points(p1, p2) -> float:
        return float(np.linalg.norm(np.asarray(p1) - np.asarray(p2)))

    @staticmethod
    def angle_to_quadrant(angle: float) -> int:
        """方位角转 8 象限：-22.5~22.5 为 0，顺时针递增。"""
        a = (angle + 22.5) % 360.0  # 映射到 [0,360)
        return int(a // 45.0) % 8

    # ---------------------------------------------------- 兼容旧接口（NumPy）
    def get_points_in_box(self, pc_cam: np.ndarray, box) -> np.ndarray:
        uvz = self.project_all(pc_cam)
        mask = geo.points_in_box_mask(uvz, box, self.max_depth)
        return np.asarray(pc_cam)[mask]

    def get_center_mid_distance(self, pc) -> np.ndarray:
        """传入 (N,3) 点数组（也兼容 Open3D PointCloud），返回距离中值点。"""
        pts = np.asarray(pc.points) if hasattr(pc, "points") else np.asarray(pc)
        return geo.mid_distance_point(pts)

    def voxel_down_sample(self, points: np.ndarray) -> np.ndarray:
        return geo.voxel_downsample(points, self.voxel_size)

    def cluster_np(self, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """NumPy 版 DBSCAN，返回 (最大簇点集, 质心)，无簇时质心为 [0,0,0]。"""
        cluster, centroid = geo.largest_cluster(np.asarray(points, dtype=np.float32), self.eps, self.min_points)
        if centroid is None:
            return np.array([]), np.array([0, 0, 0])
        return cluster, centroid

    # ------------------------------------------- 兼容旧接口（Open3D，可选）
    def lidar_to_camera(self, pcd):
        """对 Open3D PointCloud 原地做 LiDAR->Camera 变换（保留给旧脚本使用）。"""
        import open3d as o3d
        pc = self.lidar_to_camera_np(np.asarray(pcd.points))
        pcd.points = o3d.utility.Vector3dVector(pc)

    def cluster(self, pcd):
        """兼容旧接口：接受 Open3D PointCloud，返回 (最大簇点集, 质心)。"""
        cluster, centroid = geo.largest_cluster(np.asarray(pcd.points, dtype=np.float32), self.eps, self.min_points)
        if centroid is None:
            return np.array([]), np.array([0, 0, 0])
        return cluster, centroid

    def generate_depth_map(self, pc_cam: np.ndarray) -> np.ndarray:
        """生成可视化深度图（调试用）。"""
        uvz = self.project_all(pc_cam)
        u = uvz[:, 0].astype(int)
        v = uvz[:, 1].astype(int)
        z = uvz[:, 2]
        valid = (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height) & (z > 0)
        img_z = np.full((self.height, self.width), np.inf, dtype=np.float32)
        np.minimum.at(img_z, (v[valid], u[valid]), z[valid])
        img_z[img_z > self.max_depth] = self.max_depth
        img_z[~np.isfinite(img_z)] = 0
        img_z = cv2.normalize(img_z, None, 0, 200, cv2.NORM_MINMAX, cv2.CV_8U)
        return cv2.applyColorMap(img_z, cv2.COLORMAP_JET)


class ROISelector:
    """手动在图像上框选英雄高地区/哨兵巡逻区（调试用，逻辑与上游一致）。"""

    def __init__(self, capture):
        self.capture = capture
        self.hero_highland_points = []
        self.sentinel_patrol_roi = []
        self.select_hero_highland_points()
        self.select_sentinel_patrol_points()

    def _pick(self, title):
        from camera_locator.anchor import Anchor
        from camera_locator.point_picker import PointsPicker
        anchor = Anchor()
        pp = PointsPicker()
        while True:
            image = self.capture.get_frame()
            show_image = cv2.resize(image, (1920, 1080))
            cv2.imshow(title, show_image)
            key = cv2.waitKey(0)
            if key == ord("y"):
                pp.caller(image, anchor)
                return np.array(anchor.vertexes, dtype=np.float32)

    def select_hero_highland_points(self):
        self.hero_highland_points = self._pick("hero highland clear press y else n")

    def select_sentinel_patrol_points(self):
        self.sentinel_patrol_roi = self._pick("sentinel patrol clear press y else n")

    def is_point_in_hero_highland(self, point):
        return cv2.pointPolygonTest(self.hero_highland_points, point, False) >= 0

    def is_point_in_sentinel_patrol(self, point):
        return cv2.pointPolygonTest(self.sentinel_patrol_roi, point, False) >= 0

    def get_sentinel_patrol_area_field_xyz(self, my_color):
        if my_color == "Red":
            return np.array([22.63, 9.42, 0.5])
        return np.array([5.68, 6.54, 0.5])

    def get_hero_highland_area_field_xyz(self, my_color):
        if my_color == "Red":
            return np.array([23.10, 2.76, 1])
        return np.array([5.22, 13.20, 1])