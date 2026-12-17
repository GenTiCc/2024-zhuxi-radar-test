# -*- coding: utf-8 -*-
"""点云几何模块单元测试：投影、检索、体素降采样、DBSCAN、框内定位。"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from Lidar import geometry as geo  # noqa: E402


class TestGeometry(unittest.TestCase):
    def test_project_points(self):
        pc = np.array([[0, 0, 2.0], [1.0, 0.5, 4.0], [0, 0, 0.0]], dtype=np.float32)
        uvz = geo.project_points(pc, fx=1000, fy=1000, cx=2000, cy=1500)
        np.testing.assert_allclose(uvz[0], [2000, 1500, 2.0])
        np.testing.assert_allclose(uvz[1], [2250, 1625, 4.0])
        self.assertLess(uvz[2, 0], 0)  # z=0 被置为无效

    def test_points_in_box_mask(self):
        uvz = np.array([[10, 10, 5], [50, 50, 5], [10, 10, 30], [10, 10, 0]], dtype=np.float32)
        mask = geo.points_in_box_mask(uvz, (0, 0, 20, 20), max_depth=20)
        self.assertEqual(mask.tolist(), [True, False, False, False])

    def test_voxel_downsample(self):
        rng = np.random.default_rng(0)
        pts = rng.uniform(0, 0.045, size=(200, 3)).astype(np.float32)  # 全部落在同一个 0.05 体素内
        down = geo.voxel_downsample(pts, voxel_size=0.05)
        self.assertEqual(down.shape[0], 1)
        np.testing.assert_allclose(down[0], pts.mean(axis=0), atol=1e-5)
        # 体素边界：0.0 与 0.06 分属两个体素
        two = np.array([[0.0, 0, 0], [0.06, 0, 0]], dtype=np.float32)
        self.assertEqual(geo.voxel_downsample(two, 0.05).shape[0], 2)

    def test_dbscan_two_clusters_takes_largest(self):
        rng = np.random.default_rng(1)
        dense = rng.normal(0, 0.05, size=(60, 3))
        sparse = rng.normal([5, 0, 0], 0.05, size=(15, 3))
        labels = geo.dbscan(dense, eps=0.4, min_points=10)
        self.assertEqual(len(set(labels.tolist()) - {-1}), 1)
        cluster, centroid = geo.largest_cluster(np.vstack([dense, sparse]).astype(np.float32), eps=0.4, min_points=10)
        np.testing.assert_allclose(centroid[:2], dense.mean(axis=0)[:2], atol=0.05)
        self.assertEqual(len(cluster), 60)

    def test_dbscan_noise_only(self):
        pts = np.array([[0, 0, 0], [10, 0, 0], [20, 0, 0]], dtype=np.float32)
        cluster, centroid = geo.largest_cluster(pts, eps=0.4, min_points=10)
        self.assertEqual(len(cluster), 0)
        self.assertIsNone(centroid)

    def test_grid_dbscan_fallback_matches(self):
        rng = np.random.default_rng(2)
        pts = rng.normal(0, 0.05, size=(40, 3))
        l1 = geo._kdtree_dbscan(pts, 0.4, 10) if True else None
        l2 = geo._grid_dbscan(pts, 0.4, 10)
        # 两种实现簇数量一致
        self.assertEqual(len(set(l1.tolist()) - {-1}), len(set(l2.tolist()) - {-1}))

    def test_locate_in_box_end_to_end(self):
        # 构造相机的目标：位于相机前方 6m、偏右 0.5m 的一团点
        rng = np.random.default_rng(3)
        target = rng.normal([0.5, 0.0, 6.0], 0.03, size=(120, 3)).astype(np.float32)
        noise = rng.normal([-3.0, 1.0, 12.0], 0.05, size=(80, 3)).astype(np.float32)
        pc = np.vstack([target, noise])
        fx = fy = 4000.0
        cx, cy = 2000.0, 1500.0
        uvz = geo.project_points(pc, fx, fy, cx, cy)
        u = target[:, 0] * fx / target[:, 2] + cx
        v = target[:, 1] * fy / target[:, 2] + cy
        box = (u.min() - 5, v.min() - 5, u.max() + 5, v.max() + 5)
        res = geo.locate_in_box(pc, uvz, box, max_depth=20, voxel_size=0.035, eps=0.4, min_points=10)
        self.assertEqual(res.method, "dbscan")
        self.assertEqual(res.n_box_points, 120)
        np.testing.assert_allclose(res.center, target.mean(axis=0), atol=0.05)

    def test_locate_in_box_fallback_mid_distance(self):
        # 点太稀疏无法成簇 -> 回退到中值距离点
        pc = np.array([[0, 0, 5.0], [0, 0, 7.0], [0, 0, 9.0]], dtype=np.float32)
        uvz = geo.project_points(pc, 1000, 1000, 1000, 1000)
        res = geo.locate_in_box(pc, uvz, (900, 900, 1100, 1100), max_depth=20, voxel_size=0.001, eps=0.4, min_points=10)
        self.assertEqual(res.method, "mid_distance")
        np.testing.assert_allclose(res.center, [0, 0, 7.0])

    def test_locate_empty_box(self):
        pc = np.array([[0, 0, 5.0]], dtype=np.float32)
        uvz = geo.project_points(pc, 1000, 1000, 1000, 1000)
        res = geo.locate_in_box(pc, uvz, (0, 0, 10, 10), 20, 0.035, 0.4, 10)
        self.assertEqual(res.method, "none")
        self.assertEqual(res.n_box_points, 0)


if __name__ == "__main__":
    unittest.main()