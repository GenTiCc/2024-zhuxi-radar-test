"""纯 NumPy 点云几何工具（重构自 HUSTLYRM/Hust-Radar-2024 的 Converter 热点路径）。

原实现每个检测框都会：numpy -> cupy -> 投影全部点 -> cupy mask -> 拷回 numpy，
再交给 Open3D 做体素降采样 + DBSCAN。K 个框就要把 N 个点投影 K 次并做 2K 次
主机/设备拷贝。这里拆成「每帧只投影一次 + 每框只做内存掩码」的纯 NumPy 实现，
并保留 DBSCAN 的语义：邻域半径 eps、最小点数 min_points、取最大簇的质心。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class LocateResult:
    """单个检测框的定位结果。"""
    center: np.ndarray          # (3,) 相机坐标系下的目标中心（米）
    n_box_points: int           # 落在框内且深度合法的点数
    n_voxel_points: int         # 体素降采样后的点数
    method: str                 # "dbscan" | "mid_distance" | "none"


def project_points(pc_cam: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """把相机坐标系下的点 (N,3) 投影到图像平面，返回 (N,3) 的 (u, v, z)。"""
    pc = np.asarray(pc_cam, dtype=np.float32)
    if pc.size == 0:
        return np.empty((0, 3), dtype=np.float32)
    z = pc[:, 2]
    # 避免除零：z<=0 的点的 u,v 置为 -1，后续 mask 会过滤掉
    safe_z = np.where(np.abs(z) < 1e-6, np.nan, z)
    u = pc[:, 0] * fx / safe_z + cx
    v = pc[:, 1] * fy / safe_z + cy
    uvz = np.stack([u, v, z], axis=1).astype(np.float32)
    uvz[~np.isfinite(uvz)] = -1e4
    return uvz


def points_in_box_mask(uvz: np.ndarray, box: Tuple[float, float, float, float], max_depth: float) -> np.ndarray:
    """返回落在矩形框 (min_u, min_v, max_u, max_v) 内且 0 < z <= max_depth 的布尔掩码。"""
    if uvz.size == 0:
        return np.zeros((0,), dtype=bool)
    min_u, min_v, max_u, max_v = box
    u, v, z = uvz[:, 0], uvz[:, 1], uvz[:, 2]
    return (u >= min_u) & (u <= max_u) & (v >= min_v) & (v <= max_v) & (z > 0) & (z <= max_depth)


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """体素降采样：每个体素用其内部点均值代表（等价于 Open3D voxel_down_sample 的质心语义）。"""
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] == 0 or voxel_size <= 0:
        return pts.astype(np.float32)
    keys = np.floor(pts / voxel_size).astype(np.int64)
    # 以三个整数坐标组合为唯一键
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    out = np.zeros((counts.shape[0], pts.shape[1]), dtype=np.float64)
    np.add.at(out, inverse, pts)
    out /= counts[:, None]
    return out.astype(np.float32)


def _kdtree_dbscan(points: np.ndarray, eps: float, min_points: int):
    from scipy.spatial import cKDTree  # 可选依赖：装了 scipy 时走这里（O(N log N)）

    tree = cKDTree(points)
    neighbors = tree.query_ball_point(points, r=eps)
    n = len(points)
    labels = np.full(n, -1, dtype=np.int32)
    core = np.array([len(nb) >= min_points for nb in neighbors], dtype=bool)
    visited = np.zeros(n, dtype=bool)

    def expand(seed_idx: int, label: int):
        stack = [seed_idx]
        visited[seed_idx] = True
        labels[seed_idx] = label
        while stack:
            cur = stack.pop()
            for nb in neighbors[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    if core[nb]:
                        stack.append(nb)
                        labels[nb] = label
                    elif labels[nb] == -1:
                        labels[nb] = label  # 边界点归入当前簇

    label = 0
    for i in range(n):
        if core[i] and labels[i] == -1:
            expand(i, label)
            label += 1
    # 边界点可能被多次赋值，最终只保留 >=0 的簇标签
    return labels


def _grid_dbscan(points: np.ndarray, eps: float, min_points: int):
    """无 scipy 时的回退实现：网格哈希 + 局部邻域查询（半径 eps）。"""
    n = len(points)
    cell = eps
    keys = np.floor(points / cell).astype(np.int64)
    buckets = {}
    for idx, k in enumerate(map(tuple, keys)):
        buckets.setdefault(k, []).append(idx)
    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    eps2 = eps * eps

    def region(idx: int):
        kx, ky, kz = keys[idx]
        cand = []
        for dx, dy, dz in offsets:
            cand.extend(buckets.get((kx + dx, ky + dy, kz + dz), ()))
        d = points[cand] - points[idx]
        return [c for c, dd in zip(cand, (d * d).sum(axis=1)) if dd <= eps2]

    labels = np.full(n, -1, dtype=np.int32)
    visited = np.zeros(n, dtype=bool)
    label = 0
    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        nb = region(i)
        if len(nb) < min_points:
            continue  # 噪声点，留待后面作为边界点处理
        labels[i] = label
        stack = list(nb)
        while stack:
            cur = stack.pop()
            if not visited[cur]:
                visited[cur] = True
                cnb = region(cur)
                if len(cnb) >= min_points:
                    stack.extend(cnb)
            if labels[cur] == -1:
                labels[cur] = label
        label += 1
    return labels


def _sklearn_dbscan(points: np.ndarray, eps: float, min_points: int):
    """sklearn 的 Cython DBSCAN（最快，首选）。min_samples 语义与 Open3D 一致：邻域含自身。"""
    from sklearn.cluster import DBSCAN

    return DBSCAN(eps=eps, min_samples=min_points, algorithm="auto").fit_predict(points).astype(np.int32)


def dbscan(points: np.ndarray, eps: float, min_points: int) -> np.ndarray:
    """DBSCAN，返回每个点的簇标签，-1 为噪声/边界点。

    按速度优先依次回退：sklearn(Cython) -> scipy(KDTree) -> 纯 NumPy 网格哈希。
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] == 0:
        return np.empty((0,), dtype=np.int32)
    # 小规模点云（框内降采样后通常只有 20~80 个点）：cKDTree + Python 扩张最快，
    # sklearn 的单次调用固定开销（~1.1ms）反而比计算本身还大；大规模点云才走 sklearn。
    if pts.shape[0] <= 256:
        try:
            return _kdtree_dbscan(pts, eps, min_points)
        except Exception:
            pass
    try:
        return _sklearn_dbscan(pts, eps, min_points)
    except Exception:
        pass
    try:
        return _kdtree_dbscan(pts, eps, min_points)
    except Exception:
        return _grid_dbscan(pts, eps, min_points)


def largest_cluster(points: np.ndarray, eps: float, min_points: int) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """返回点数最多簇的点集与质心；没有任何簇时返回 (空数组, None)。"""
    labels = dbscan(points, eps, min_points)
    valid = labels[labels >= 0]
    if valid.size == 0:
        return np.empty((0, points.shape[1]), dtype=np.float32), None
    counts = np.bincount(valid)
    best = int(np.argmax(counts))
    cluster = points[labels == best]
    return cluster, cluster.mean(axis=0)


def mid_distance_point(points: np.ndarray) -> np.ndarray:
    """按到相机原点距离排序后取中值点（原 get_center_mid_distance 的语义）。"""
    pts = np.asarray(points)
    if pts.shape[0] == 0:
        return np.zeros(3, dtype=np.float32)
    dist = np.linalg.norm(pts, axis=1)
    order = np.argsort(dist)
    return pts[order[len(dist) // 2]]


def locate_in_box(
    pc_cam: np.ndarray,
    uvz: np.ndarray,
    box: Tuple[float, float, float, float],
    max_depth: float,
    voxel_size: float,
    eps: float,
    min_points: int,
) -> LocateResult:
    """从已投影好的 uvz 中取出框内点云并定位目标中心（原 main.py 单框流程的向量化版本）。"""
    mask = points_in_box_mask(uvz, box, max_depth)
    box_pc = pc_cam[mask]
    n_box = int(box_pc.shape[0])
    if n_box == 0:
        return LocateResult(np.zeros(3, dtype=np.float32), 0, 0, "none")

    down = voxel_downsample(box_pc, voxel_size)
    _, centroid = largest_cluster(down, eps, min_points)
    if centroid is not None:
        return LocateResult(centroid.astype(np.float32), n_box, int(down.shape[0]), "dbscan")

    center = mid_distance_point(down)
    return LocateResult(center.astype(np.float32), n_box, int(down.shape[0]), "mid_distance")