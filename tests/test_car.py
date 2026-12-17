# -*- coding: utf-8 -*-
"""车辆状态管理测试：生命周期、过期清空、alpha-beta 平滑、自身/敌方过滤辅助。"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from Car.Car import CarList  # noqa: E402


def make_cfg(color="Blue", life=3, smooth=False):
    return {
        "global": {"my_color": color},
        "car": {"life_span": life, "smooth": {"enabled": smooth, "alpha": 0.65, "beta": 0.25, "max_dt": 0.5}},
    }


def result(track_id, car_id, field_xyz, t_center=(100, 100)):
    xywh = [t_center[0], t_center[1], 40, 30]
    return [track_id, car_id, xywh, 1, [0.0, 0.0, 5.0], field_xyz]


class TestCarList(unittest.TestCase):
    def test_blue_side_ids(self):
        cl = CarList(make_cfg("Blue"))
        self.assertEqual(cl.sentinel_id, 107)
        self.assertEqual(cl.enemy_ids, [1, 2, 3, 4, 5, 7])
        self.assertEqual(cl.get_car_id("R3"), 3)
        self.assertEqual(cl.get_car_id("B7"), 107)

    def test_refresh_after_life_span(self):
        cl = CarList(make_cfg("Blue", life=2))
        cl.update_car_info([result(1, 3, [5.0, 5.0, 0.0])], timestamp=1.0)
        car = cl.get_car_by_id(3)
        self.assertTrue(car.trust)
        self.assertEqual(car.field_xy, [5.0, 5.0])
        cl.update_car_info([], timestamp=2.0)   # life 2 -> 1
        self.assertTrue(car.trust)
        cl.update_car_info([], timestamp=3.0)   # life 1 -> 0
        self.assertTrue(car.trust)
        cl.update_car_info([], timestamp=4.0)   # life 0 -> -1 -> refresh
        self.assertFalse(car.trust)
        self.assertEqual(car.field_xy, [])      # 过期后清空旧坐标（上游保留）
        self.assertEqual(car.track_id, -1)
        self.assertNotIn(3, [cid for cid, _ in cl.get_map_info()])

    def test_map_info_only_trusted(self):
        cl = CarList(make_cfg("Blue", life=5))
        cl.update_car_info([result(1, 1, [3.0, 4.0, 0.0]), result(2, 101, [6.0, 7.0, 0.0])], timestamp=1.0)
        info = cl.get_map_info()
        self.assertEqual(sorted(c for c, _ in info), [1, 101])

    def test_smoothing_reduces_jitter(self):
        cl = CarList(make_cfg("Blue", smooth=True))
        obs = [[5.0, 5.0, 0.0], [5.2, 4.8, 0.0], [5.0, 5.0, 0.0], [5.2, 4.8, 0.0]]
        filtered = []
        for i, o in enumerate(obs):
            cl.update_car_info([result(1, 2, o)], timestamp=0.1 * i)
            filtered.append(cl.get_car_by_id(2).field_xyz[0])
        raw = [o[0] for o in obs]
        var_raw = sum((x - sum(raw) / 4) ** 2 for x in raw)
        var_f = sum((x - sum(filtered) / 4) ** 2 for x in filtered)
        self.assertLess(var_f, var_raw)
        # 原始观测保留在 raw_field_xyz
        self.assertAlmostEqual(cl.get_car_by_id(2).raw_field_xyz[0], obs[-1][0])

    def test_smoothing_disabled_passthrough(self):
        cl = CarList(make_cfg("Blue", smooth=False))
        cl.update_car_info([result(1, 2, [5.5, 6.5, 0.1])], timestamp=1.0)
        self.assertEqual(cl.get_car_by_id(2).field_xyz, [5.5, 6.5, 0.1])

    def test_velocity_estimate(self):
        cl = CarList(make_cfg("Blue", smooth=True))
        # 以 1.0 m/s 沿 +x 匀速运动，每 0.1s 观测一次
        for i in range(11):
            cl.update_car_info([result(1, 2, [2.0 + 0.1 * i, 3.0, 0.0])], timestamp=1.0 + 0.1 * i)
        vx, vy = cl.get_velocity(2)
        self.assertAlmostEqual(vx, 1.0, delta=0.15)
        self.assertAlmostEqual(vy, 0.0, delta=0.15)
        self.assertIsNone(cl.get_velocity(4))  # 未启用/无数据的车辆

    def test_jump_gate_resets_filter(self):
        cl = CarList(make_cfg("Blue", smooth=True))
        cl.update_car_info([result(1, 2, [5.0, 5.0, 0.0])], timestamp=1.0)
        cl.update_car_info([result(1, 2, [5.05, 5.0, 0.0])], timestamp=1.1)
        self.assertEqual(cl.get_jump_resets(2), 0)
        # 突跳到 15m 外（误匹配/track_id 切换）：应触发门控并直接采用新观测
        cl.update_car_info([result(1, 2, [15.0, 5.0, 0.0])], timestamp=1.2)
        self.assertEqual(cl.get_jump_resets(2), 1)
        self.assertEqual(cl.get_car_by_id(2).field_xy, [15.0, 5.0])
        self.assertAlmostEqual(cl.get_velocity(2)[0], 0.0)


if __name__ == "__main__":
    unittest.main()