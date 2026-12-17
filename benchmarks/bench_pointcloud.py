# -*- coding: utf-8 -*-
"""点云定位热点路径基准测试：上游「每框重复投影 + Open3D」 vs 重构「整帧投影一次 + NumPy」。

说明：本机无 CuPy，上游路径里的 CuPy 矩阵乘法用 NumPy 等价替代（只统计算法复杂度差异：
每框对全部 N 点重新投影/掩码 + Open3D 对象构造 + DBSCAN）。运行：python benchmarks/bench_pointcloud.py
"""
import contextlib
import io
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from Lidar.Converter import Converter  # noqa: E402
from Lidar import geometry as geo  # noqa: E402


def make_scene(n_points=30000, n_boxes=6, seed=0):
    """构造场景（相机坐标系）：K 个机器人目标（各 150 点高斯簇）+ 背景点。

    真实雷达的箱内点以目标为主；为公平比较定位算法，背景点只投在检测框之外（模拟框外环境点）。
    """
    rng = np.random.default_rng(seed)
    fx, fy, cx, cy = 4479.13, 4462.03, 1973.93, 1641.08
    targets, boxes, centers = [], [], []
    for k in range(n_boxes):
        c = np.array([rng.uniform(-2, 2), rng.uniform(-1, 1), rng.uniform(4, 18)], dtype=np.float32)
        targets.append(rng.normal(c, 0.02, size=(150, 3)).astype(np.float32))
        u = c[0] * fx / c[2] + cx
        v = c[1] * fy / c[2] + cy
        w = 2500.0 / c[2]
        h = 0.8 * w
        boxes.append([float(u), float(v), float(w), float(h)])
        centers.append(c)
    pc_target = np.vstack(targets)
    # 背景点：从大范围内采样，丢弃落在任一检测框（含 20px 外扩）内的点
    n_bg = max(n_points - len(pc_target), 1000)
    cand = rng.uniform([-16, -6, 2], [16, 6, 30], size=(n_bg * 4, 3)).astype(np.float32)
    u = cand[:, 0] * fx / cand[:, 2] + cx
    v = cand[:, 1] * fy / cand[:, 2] + cy
    keep = np.ones(len(cand), dtype=bool)
    for bx, by, bw, bh in boxes:
        keep &= ~((np.abs(u - bx) < bw / 2 + 20) & (np.abs(v - by) < bh / 2 + 20))
    bg = cand[keep][:n_bg]
    pc = np.vstack([pc_target, bg])
    return pc, boxes, centers


def upstream_path(pc_lidar, boxes, conv: Converter):
    """复刻上游 main.py + Converter 的单帧流程（Open3D 版）。"""
    import open3d as o3d
    # 1) 整帧 LiDAR->Camera（上游用 cupy，此处等价 numpy）
    pc = pc_lidar @ conv.R.T + conv.T.reshape(1, 3)
    out = []
    for box in boxes:
        cx, cy, w, h = box
        nw, nh = w / 1.01, h / 1.01
        b = (cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2)
        # 2) 每框：重新投影全部点
        uvz = cnv_project(pc, conv)
        u, v, z = uvz[:, 0], uvz[:, 1], uvz[:, 2]
        mask = (u >= b[0]) & (u <= b[2]) & (v >= b[1]) & (v <= b[3]) & (z <= conv.max_depth)
        box_pc = pc[mask]
        if len(box_pc) == 0:
            out.append(None)
            continue
        # 3) 重建 Open3D 点云 + 体素降采样
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(box_pc.astype(np.float64))
        pcd = pcd.voxel_down_sample(voxel_size=conv.voxel_size)
        # 4) DBSCAN（上游开着 Debug 级别 VerbosityContextManager，会向 stdout 刷大量日志）
        labels = np.array(pcd.cluster_dbscan(eps=conv.eps, min_points=conv.min_points, print_progress=False))
        if len(labels) == 0 or np.all(labels == -1):
            out.append(None)
            continue
        pts = np.asarray(pcd.points)
        max_label = labels.max()
        sizes = [np.sum(labels == i) for i in range(max_label + 1)]
        best = int(np.argmax(sizes))
        out.append(pts[labels == best].mean(axis=0))
    return out


def cnv_project(pc, conv):
    z = pc[:, 2]
    u = pc[:, 0] * conv.fx / z + conv.cx
    v = pc[:, 1] * conv.fy / z + conv.cy
    return np.stack([u, v, z], axis=1)


def new_path(pc_lidar, boxes, conv: Converter):
    pc_cam = conv.lidar_to_camera_np(pc_lidar)
    uvz = conv.project_all(pc_cam)
    out = []
    for box in boxes:
        res = conv.locate_target(pc_cam, uvz, box)
        out.append(res.center if res.method != "none" else None)
    return out


def bench(fn, *args, warmup=3, iters=15):
    for _ in range(warmup):
        fn(*args)
    ts = []
    for _ in range(iters):
        t = time.perf_counter()
        fn(*args)
        ts.append((time.perf_counter() - t) * 1000.0)
    return float(np.median(ts)), float(np.percentile(ts, 95))


def main():
    try:
        import open3d as o3d
        o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)  # 静默上游路径的 Debug 打印
    except Exception as e:
        print(f"[SKIP] baseline requires open3d (pip install open3d): {e}")
        return
    conv = Converter("Blue", os.path.join(ROOT, "configs", "converter_config.yaml"))
    print(f"{'scene':<28}{'upstream_ms':>14}{'refactor_ms':>14}{'speedup':>10}")
    for n_points, n_boxes in [(15000, 4), (30000, 6), (50000, 8), (80000, 8), (120000, 10)]:
        pc, boxes, centers = make_scene(n_points, n_boxes)
        pc = conv.camera_to_lidar_np(pc)  # 场景点在相机系构造，转到 LiDAR 系作为输入
        old_med, old_p95 = bench(upstream_path, pc, boxes, conv)
        new_med, new_p95 = bench(new_path, pc, boxes, conv)
        # 校验两条路径定位结果一致（取有效结果数 + 最大偏差）
        o = upstream_path(pc, boxes, conv)
        n = new_path(pc, boxes, conv)
        valid = [(a, b) for a, b in zip(o, n) if a is not None and b is not None]
        max_err = max((float(np.linalg.norm(a - b)) for a, b in valid), default=float("nan"))
        print(f"N={n_points:<7} K={n_boxes:<16}{old_med:>14.2f}{new_med:>14.2f}{old_med / new_med:>9.1f}x"
              f"   | valid {len(valid)}/{n_boxes} max|Δ|={max_err * 100:.2f}cm")
        print(f"  p95: upstream {old_p95:.2f} ms | refactor {new_p95:.2f} ms")


if __name__ == "__main__":
    main()