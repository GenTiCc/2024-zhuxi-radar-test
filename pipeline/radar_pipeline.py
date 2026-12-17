# -*- coding: utf-8 -*-
"""雷达站每帧处理流水线（从 main.py 主循环抽离，便于单元测试与复用）。

数据流：
    检测结果(box/xywh/track_id/label)
        -> 每帧一次 LiDAR->Camera 变换 + 投影
        -> 逐框向量化检索点云并定位（Lidar.geometry）
        -> 相机/赛场坐标变换
        -> CarList 状态更新（生命周期 + 可选 alpha-beta 滤波）
        -> 哨兵最近敌人预警角计算
        -> Messager 发送小地图/决策
"""
from __future__ import annotations

import queue
import threading
import time

import cv2
import numpy as np

from Lidar.geometry import LocateResult


class _AsyncVideoWriter:
    """把 cv2.VideoWriter 放到后台线程，主循环只入队，避免 mp4 编码拖慢节拍。"""

    def __init__(self, path, fps, size):
        self.out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        self.q = queue.Queue(maxsize=60)
        self.running = True
        self.t = threading.Thread(target=self._run, daemon=True, name="video-writer")
        self.t.start()

    def _run(self):
        while self.running or not self.q.empty():
            try:
                frame = self.q.get(timeout=0.05)
                self.out.write(frame)
            except queue.Empty:
                continue

    def write(self, frame):
        if self.q.full():
            try:
                self.q.get_nowait()  # 丢最旧帧，保证实时性
            except queue.Empty:
                pass
        self.q.put(frame)

    def close(self):
        self.running = False
        self.t.join(timeout=3.0)
        self.out.release()


class RadarPipeline:
    def __init__(self, main_cfg, converter, car_list, messager, is_debug=None):
        self.cfg = main_cfg
        self.my_color = main_cfg["global"]["my_color"]
        self.is_debug = main_cfg["global"].get("is_debug", True) if is_debug is None else is_debug
        self.converter = converter
        self.carList = car_list
        self.messager = messager
        self.sentinel_id = car_list.sentinel_id
        self.writer = None
        # 轻量性能统计（指数滑动平均）
        self.stats = {"locate_ms": 0.0, "frames": 0, "boxes": 0}

    # ------------------------------------------------------------ 录制
    def enable_recording(self, path, fps=24, size=(1920, 1080)):
        self.writer = _AsyncVideoWriter(path, fps, size)

    def close(self):
        if self.writer is not None:
            self.writer.close()

    # ------------------------------------------------------------ 主逻辑
    def process_frame(self, result_img, results, pc_cam=None, uvz=None, timestamp=None, draw=True):
        """处理一帧。pc_cam/uvz 由调用方用 Converter 对整帧点云投影一次后传入。"""
        carList_results = []
        t0 = time.perf_counter() if results else 0.0

        if results is not None and pc_cam is not None and uvz is not None and len(pc_cam) > 0:
            for result in results:
                xyxy_box, xywh_box, track_id, label = result
                if label == "NULL":
                    continue
                car_id = self.carList.get_car_id(label)
                # 只保留敌方车辆 + 己方哨兵（哨兵用于计算预警角）
                if self.my_color == "Red" and car_id < 100 and car_id != 7:
                    continue
                if self.my_color == "Blue" and car_id > 100 and car_id != 107:
                    continue

                loc: LocateResult = self.converter.locate_target(pc_cam, uvz, xywh_box)
                if loc.n_box_points == 0:
                    continue
                center = loc.center
                distance = self.converter.get_distance(center)
                if distance == 0:
                    continue
                field_xyz = self.converter.camera_to_field(center)
                if draw and result_img is not None and self.is_debug:
                    field_distance = self.converter.get_distance(field_xyz)
                    cv2.putText(result_img, "distance: {:.2f}".format(field_distance), (int(xyxy_box[0]), int(xyxy_box[1])),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 122), 2)
                    cv2.putText(result_img, "x: {:.2f}".format(field_xyz[0]) + "y:{:.2f}".format(field_xyz[1]) +
                                "z:{:.2f}".format(field_xyz[2]), (int(xyxy_box[2]), int(xyxy_box[3] + 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 122), 2)
                carList_results.append([track_id, car_id, xywh_box, 1, center, field_xyz])

        if results:
            self.stats["locate_ms"] = 0.9 * self.stats["locate_ms"] + 0.1 * (time.perf_counter() - t0) * 1000.0
            self.stats["boxes"] = len(carList_results)

        # 更新车辆状态（即便本帧无结果也要调用，让生命周期正常衰减）
        self.carList.update_car_info(carList_results, timestamp=timestamp)
        all_infos = self.carList.get_all_info()

        enemy_car_infos = []
        sentinel_info = None
        for info in all_infos:
            track_id, car_id, center_xy, camera_xyz, field_xyz, color, is_valid = info
            if color != self.my_color:
                enemy_car_infos.append(info)
            elif car_id == self.sentinel_id and is_valid:
                sentinel_info = info

        # 通信：敌方位置
        self.messager.update_enemy_car_infos(enemy_car_infos)

        # 哨兵预警角：在可信敌方目标里找与己方哨兵最近且在 [min,max] 距离内的一个
        if sentinel_info is not None:
            my_track_id, my_car_id, my_center_xy, my_camera_xyz, my_field_xyz, _, _ = sentinel_info
            min_distance, min_car_id, min_angle = 1000.0, -1, -1.0
            for enemy in enemy_car_infos:
                e_track, e_id, e_center, e_cam, e_field, _, e_valid = enemy
                if not e_valid or e_track == -1:
                    continue
                distance = float(np.linalg.norm(np.asarray(my_field_xyz) - np.asarray(e_field)))
                if distance < self.carList.sentinel_min_alert_distance or distance > self.carList.sentinel_max_alert_distance:
                    continue
                if distance < min_distance:
                    min_distance = distance
                    min_car_id = e_id
                    min_angle = float(np.arctan2(e_field[1] - my_field_xyz[1], e_field[0] - my_field_xyz[0]) * 180.0 / np.pi)
            if min_car_id != -1:
                quadrant = self.converter.angle_to_quadrant(min_angle)
                self.messager.update_sentinel_alert_info([min_car_id, min_distance, quadrant])

        self.stats["frames"] += 1
        if result_img is not None and self.writer is not None:
            self.writer.write(result_img)
        return result_img