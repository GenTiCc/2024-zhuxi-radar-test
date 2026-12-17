# -*- coding: utf-8 -*-
"""车辆状态管理（战队优化版）。

改动点：
1. refresh() 时清空 field_xyz / camera_xyz / track_id，上游只把 trust 置 False 而保留旧坐标，
   下游（小地图/预警）容易把过期坐标当成当前位置；
2. 新增可选 alpha-beta 滤波（car.smooth.enabled）：对赛场坐标 x/y 做匀速模型平滑，
   抑制激光点云质心抖动；z 与原始观测仍保留在 raw_field_xyz 中便于对比；
3. 修复 update_car_info 中生命周期结算的写法，逻辑更直观（刷新者重置、未刷新者衰减）。
"""
import threading
from ruamel.yaml import YAML


class Car:
    def __init__(self, car_id, life_span_init=20):
        self.car_id = car_id
        self.color = "Red" if car_id < 100 else "Blue"
        self.track_id = -1
        self.conf = 0
        self.image_xywh = []
        self.image_xyxy = []
        self.center_xy = []
        self.camera_xyz = []
        self.field_xyz = []
        self.field_xy = []
        self.raw_field_xyz = []  # 滤波前的原始观测
        self.life_span_max = life_span_init
        self.life_span = 0
        self.trust = False

    def set_track_info(self, track_id, conf, xywh):
        self.track_id = track_id
        self.conf = conf
        self.image_xywh = xywh
        self.center_xy = [xywh[0], xywh[1]]
        self.image_xyxy = [xywh[0] - xywh[2] / 2, xywh[1] - xywh[3] / 2, xywh[0] + xywh[2] / 2, xywh[1] + xywh[3] / 2]
        self.life_span = self.life_span_max
        self.trust = True

    def set_camera_xyz(self, xyz):
        self.camera_xyz = xyz

    def set_field_xyz(self, xyz):
        self.field_xyz = xyz
        self.field_xy = [xyz[0], xyz[1]]
        self.raw_field_xyz = xyz

    def refresh(self):
        """超过生命周期未刷新：整条状态失效并清空旧坐标，避免把陈旧位置继续发出去。"""
        self.trust = False
        self.track_id = -1
        self.camera_xyz = []
        self.field_xyz = []
        self.field_xy = []

    def life_down(self):
        if not self.trust:
            return
        self.life_span -= 1
        if self.life_span < 0:
            self.refresh()

    def get_center(self):
        return self.center_xy

    def get_field_xy(self):
        return self.field_xy

    def get_conf(self):
        return self.conf

    def is_enemy(self, my_color):
        return self.color != my_color


class _AlphaBeta:
    """二维匀速模型 alpha-beta 滤波器（带跳变门控）。"""

    def __init__(self, alpha=0.65, beta=0.25):
        self.alpha = alpha
        self.beta = beta
        self.x = None   # [x, y]
        self.v = None   # [vx, vy]
        self.t = None
        self.jump_resets = 0  # 跳变门控触发次数（用于诊断 track_id 切换/误匹配）

    def reset(self):
        self.x = self.v = self.t = None

    def update(self, z, t, max_dt=0.5, max_jump_m=None):
        z = [float(z[0]), float(z[1])]
        if self.x is None or self.t is None:
            self.x = z
            self.v = [0.0, 0.0]
            self.t = t
            return self.x
        dt = max(t - self.t, 1e-3)
        if dt > max_dt:  # 间隔太久（丢帧后重新出现），直接重置
            self.x, self.v, self.t = z, [0.0, 0.0], t
            return self.x
        # 跳变门控：一帧内位置突跳超过 max_jump_m，视为误匹配/编号跳变而非真实运动 -> 用新观测重置
        if max_jump_m is not None:
            jump = ((z[0] - self.x[0]) ** 2 + (z[1] - self.x[1]) ** 2) ** 0.5
            if jump > max_jump_m:
                self.jump_resets += 1
                self.x, self.v, self.t = z, [0.0, 0.0], t
                return self.x
        px = [self.x[0] + self.v[0] * dt, self.x[1] + self.v[1] * dt]
        rx = [z[0] - px[0], z[1] - px[1]]
        self.x = [px[0] + self.alpha * rx[0], px[1] + self.alpha * rx[1]]
        self.v = [self.v[0] + self.beta * rx[0] / dt, self.v[1] + self.beta * rx[1] / dt]
        self.t = t
        return self.x

    def velocity(self):
        return list(self.v) if self.v is not None else None


class CarList:
    def __init__(self, cfg):
        self.my_color = cfg["global"]["my_color"]
        if self.my_color == "Red":
            self.sentinel_id = 7
            self.enemy_ids = [101, 102, 103, 104, 105, 107]
        else:
            self.sentinel_id = 107
            self.enemy_ids = [1, 2, 3, 4, 5, 7]
        self.sentinel_min_alert_distance = 0.1
        self.sentinel_max_alert_distance = 8.0
        self.life_span = cfg["car"].get("life_span", 20)
        smooth_cfg = cfg["car"].get("smooth", {}) or {}
        self.smooth_enabled = bool(smooth_cfg.get("enabled", False))
        self.smooth_max_dt = float(smooth_cfg.get("max_dt", 0.5))
        self.smooth_max_jump = float(smooth_cfg.get("max_jump_m", 3.0))
        self._filters = {cid: _AlphaBeta(float(smooth_cfg.get("alpha", 0.65)), float(smooth_cfg.get("beta", 0.25)))
                         for cid in [1, 2, 3, 4, 5, 7, 101, 102, 103, 104, 105, 107]}
        self.RedCarsID = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 7: 7}
        self.BlueCarsID = {1: 101, 2: 102, 3: 103, 4: 104, 5: 105, 7: 107}
        self.label2ID = {"R1": 1, "R2": 2, "R3": 3, "R4": 4, "R5": 5, "R7": 7,
                         "B1": 101, "B2": 102, "B3": 103, "B4": 104, "B5": 105, "B7": 107}
        self.cars = {cid: Car(cid, self.life_span) for cid in list(self.RedCarsID.values()) + list(self.BlueCarsID.values())}
        self.lock = threading.Lock()

    def update_car_info(self, results, timestamp=None):
        """results: [[track_id, car_id, xywh, conf, camera_xyz, field_xyz], ...]"""
        import time as _time
        timestamp = _time.time() if timestamp is None else timestamp
        with self.lock:
            refreshed = set()
            for track_id, car_id, xywh, conf, camera_xyz, field_xyz in results:
                car = self.cars.get(car_id)
                if car is None:
                    continue
                car.set_track_info(track_id, conf, xywh)
                car.set_camera_xyz(camera_xyz)
                car.set_field_xyz(field_xyz)
                if self.smooth_enabled:
                    f = self._filters[car_id]
                    sx = f.update(field_xyz[:2], timestamp, self.smooth_max_dt, self.smooth_max_jump)
                    car.field_xyz = [sx[0], sx[1], field_xyz[2]]
                    car.field_xy = [sx[0], sx[1]]
                refreshed.add(car_id)
            for cid, car in self.cars.items():
                if cid not in refreshed:
                    car.life_down()
                elif not self.smooth_enabled:
                    pass
            # 未刷新的车辆：若已 refresh（trust=False），重置滤波器
            for cid, car in self.cars.items():
                if not car.trust:
                    self._filters[cid].reset()

    def get_car_by_id(self, car_id):
        return self.cars.get(car_id, None)

    def get_map_info(self):
        results = []
        with self.lock:
            for car in self.cars.values():
                if car.field_xyz != [] and car.trust:
                    results.append([car.car_id, car.field_xyz])
        return results

    def get_all_info(self):
        results = []
        with self.lock:
            for car in self.cars.values():
                results.append([car.track_id, car.car_id, car.center_xy, car.camera_xyz, car.field_xyz,
                                car.color, car.trust])
        return results

    def get_center_info(self):
        with self.lock:
            sentinel = self.get_car_by_id(self.sentinel_id)
            sentinel_xy = sentinel.get_center()
            enemy_infos = [[eid, self.get_car_by_id(eid).get_center()] for eid in self.enemy_ids]
        return [sentinel_xy, enemy_infos]

    def get_velocity(self, car_id):
        """返回该车 α-β 估计的赛场速度 [vx, vy] (m/s)；未启用平滑或尚无估计时返回 None。"""
        f = self._filters.get(car_id)
        return f.velocity() if f is not None else None

    def get_jump_resets(self, car_id):
        """跳变门控触发次数（异常定位/track_id 切换诊断）。"""
        f = self._filters.get(car_id)
        return int(f.jump_resets) if f is not None else 0

    def get_car_id(self, label):
        return self.label2ID[label]