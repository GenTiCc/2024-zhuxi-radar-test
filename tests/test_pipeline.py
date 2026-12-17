# -*- coding: utf-8 -*-
"""流水线集成测试（不依赖相机/激光雷达/串口/GPU）：合成点云 + 假检测结果 -> 定位 -> CarList -> 预警。"""
import os
import sys
import unittest

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from Lidar.Converter import Converter  # noqa: E402
from Lidar.Lidar import Lidar  # noqa: E402
from Car.Car import CarList  # noqa: E402
from detect.fusion import CategoryFusion  # noqa: E402
from pipeline.radar_pipeline import RadarPipeline  # noqa: E402


class FakeMessager:
    def __init__(self):
        self.enemy_updates = []
        self.alert_updates = []

    def update_enemy_car_infos(self, infos):
        self.enemy_updates.append(infos)

    def update_sentinel_alert_info(self, info):
        self.alert_updates.append(info)


def load_cfg():
    with open(os.path.join(ROOT, "configs", "main_config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["global"]["my_color"] = "Blue"
    cfg["global"]["is_debug"] = False
    cfg["car"]["smooth"]["enabled"] = False
    return cfg


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.cfg = load_cfg()
        self.conv = Converter("Blue", os.path.join(ROOT, "configs", "converter_config.yaml"))
        self.conv.camera_to_field_matrix = np.eye(4)
        self.conv.camera_to_field_matrix[:3, 3] = [14.0, 7.5, 0.0]  # 简单平移当作场地坐标
        self.carList = CarList(self.cfg)
        self.messager = FakeMessager()
        self.pipe = RadarPipeline(self.cfg, self.conv, self.carList, self.messager, is_debug=False)

    def _cluster(self, center, n=150, sigma=0.03, seed=0):
        rng = np.random.default_rng(seed)
        return rng.normal(center, sigma, size=(n, 3)).astype(np.float32)

    def _uv(self, pc):
        fx, fy, cx, cy = self.conv.fx, self.conv.fy, self.conv.cx, self.conv.cy
        return pc[:, 0] * fx / pc[:, 2] + cx, pc[:, 1] * fy / pc[:, 2] + cy

    def test_end_to_end_locate_and_alert(self):
        # 敌方 R3 位于相机坐标 (0.8, 0.0, 6.0)；己方哨兵 B7 位于 (-0.5, 0.0, 6.0)
        enemy_cam = self._cluster([0.8, 0.0, 6.0], seed=1)
        sentinel_cam = self._cluster([-0.5, 0.0, 6.0], seed=2)
        pc_cam = np.vstack([enemy_cam, sentinel_cam])
        uvz = self.conv.project_all(pc_cam)
        eu, ev = self._uv(enemy_cam)
        su, sv = self._uv(sentinel_cam)
        results = [
            [[0, 0, 0, 0], [float(eu.mean()), float(ev.mean()), 220.0, 160.0], 11, "R3"],
            [[0, 0, 0, 0], [float(su.mean()), float(sv.mean()), 220.0, 160.0], 12, "B7"],
            [[0, 0, 0, 0], [10, 10, 20, 20], 13, "NULL"],   # 未分类目标应被跳过
        ]
        img = np.zeros((3036, 4024, 3), dtype=np.uint8)
        self.pipe.process_frame(img, results, pc_cam, uvz, timestamp=1.0)

        enemy_info = self.messager.enemy_updates[-1]
        trusted = [i for i in enemy_info if i[6]]
        self.assertEqual(len(trusted), 1)  # 未刷新过的其余 5 辆敌方车以 trust=False 占位（与上游一致）
        tid, cid, center_xy, cam_xyz, field_xyz, color, trust = trusted[0]
        self.assertEqual(cid, 3)
        self.assertTrue(trust)
        # 定位精度：还原的相机坐标应接近真实中心 (0.8, 0, 6)
        np.testing.assert_allclose(field_xyz, [14.8, 7.5, 6.0], atol=0.08)
        # 哨兵预警：发现 1 个敌方目标，距离 = |(0.8,0,6) - (-0.5,0,6)| = 1.3m，象限 0
        self.assertTrue(len(self.messager.alert_updates) >= 1)
        alert = self.messager.alert_updates[-1]
        self.assertEqual(alert[0], 3)
        self.assertAlmostEqual(alert[1], 1.3, delta=0.15)
        self.assertEqual(alert[2], 0)

    def test_no_results_decays_life_and_updates_empty_enemy(self):
        res = self.pipe.process_frame(None, None, None, None, timestamp=1.0)
        self.assertIsNone(res)
        self.assertEqual([i for i in self.messager.enemy_updates[-1] if i[6]], [])

    def test_own_color_filtering_by_pipeline(self):
        # 己方普通车辆 B3 (103) 不应进入定位/敌方列表
        cam3 = self._cluster([0.0, 0.0, 6.0], seed=3)
        uvz = self.conv.project_all(cam3)
        u, v = self._uv(cam3)
        results = [[[0, 0, 0, 0], [float(u.mean()), float(v.mean()), 220.0, 160.0], 5, "B3"]]
        self.pipe.process_frame(None, results, cam3, uvz, timestamp=1.0)
        self.assertEqual([i for i in self.messager.enemy_updates[-1] if i[6]], [])
        self.assertFalse(self.carList.get_car_by_id(103).trust)


class TestConfigs(unittest.TestCase):
    def test_yaml_configs_load(self):
        for name in ["main_config.yaml", "detector_config.yaml", "converter_config.yaml", "bin_cam_config.yaml"]:
            with open(os.path.join(ROOT, "configs", name), encoding="utf-8") as f:
                data = yaml.safe_load(f)
            self.assertIsInstance(data, dict)

    def test_fusion_labels_match_config(self):
        with open(os.path.join(ROOT, "configs", "detector_config.yaml"), encoding="utf-8") as f:
            d = yaml.safe_load(f)
        fz = CategoryFusion(d["params"]["labels"])
        self.assertEqual(fz.class_num, 12)
        # 灰色映射应覆盖全部 6 个灰色类别且指向合法颜色类别
        for k in range(12, 18):
            self.assertIn(fz.Gray2Blue[k], range(6))
            self.assertIn(fz.Gray2Red[k], range(6, 12))

    def test_lidar_replay_source_offline(self):
        cfg = load_cfg()
        cfg["lidar"]["source"] = "none"
        lidar = Lidar(cfg)
        self.assertEqual(lidar.get_all_pc().shape, (0, 3))
        lidar.start()
        lidar.stop()


if __name__ == "__main__":
    unittest.main()