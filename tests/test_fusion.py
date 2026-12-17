# -*- coding: utf-8 -*-
"""时序投票 / 冲突消解单元测试（覆盖上游 bug 修复点）。"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from detect.fusion import CategoryFusion  # noqa: E402

LABELS = ["B1", "B2", "B3", "B4", "B5", "B7", "R1", "R2", "R3", "R4", "R5", "R7"]


class TestFusion(unittest.TestCase):
    def test_unknown_initially_null(self):
        f = CategoryFusion(LABELS)
        out = f.update([(1, -1, 0.0)])
        self.assertEqual(out[0][1], "NULL")

    def test_vote_converges(self):
        f = CategoryFusion(LABELS)
        for _ in range(3):
            out = f.update([(7, 2, 0.9)])  # B3
        self.assertEqual(out[0][1], "B3")

    def test_decay_once_per_frame_not_per_box(self):
        f = CategoryFusion(LABELS, life_time=3)
        f.scores[1] = f._tv(1)
        f.scores[1][2] = 20.0  # 模拟长期投票累积
        f.loop_times = 1       # 进入衰减帧（loop_times % life_time == 1）
        # 本帧有 5 个框：衰减只应发生一次（20 -> 2），而不是 5 次（20 -> 0）
        f.update([(1, -1, 0.0), (2, -1, 0.0), (3, -1, 0.0), (4, -1, 0.0), (5, -1, 0.0)])
        self.assertAlmostEqual(float(f.scores[1][2]), 2.0, places=5)
        # 非衰减帧不改变分数
        f.loop_times = 2
        f.update([(1, -1, 0.0)])
        self.assertAlmostEqual(float(f.scores[1][2]), 2.0, places=5)
        out = f.update([(1, -1, 0.0)])
        self.assertEqual(out[0][1], "B3")  # 分数未被清零，类别仍可判断

    def test_conflict_keeps_higher_score(self):
        f = CategoryFusion(LABELS)
        # track 1 连续 3 帧识别为 B3，分数更高；track 2 只出现 1 帧也识别为 B3
        for _ in range(3):
            f.update([(1, 2, 1.0)])
        out = f.update([(1, 2, 1.0), (2, 2, 1.0)])
        res = {tid: lab for tid, lab, _ in out}
        self.assertEqual(res[1], "B3")
        self.assertEqual(res[2], "NULL")

    def test_conflict_loser_is_new_track_does_not_crash(self):
        # 上游用 id_candidate[old_id] 回写下标，当 old track 不在本帧会错写/越界
        f = CategoryFusion(LABELS)
        for _ in range(2):
            f.update([(10, 2, 1.0)])
        out = f.update([(10, 2, 1.0), (20, 2, 1.0), (30, 2, 1.0)])
        labels = {tid: lab for tid, lab, _ in out}
        self.assertEqual(labels[10], "B3")
        self.assertEqual(labels[20], "NULL")
        self.assertEqual(labels[30], "NULL")

    def test_tie_score_yields_null(self):
        f = CategoryFusion(LABELS)
        out = f.update([(1, 2, 0.0), (2, 3, 0.0)])  # 分数相同，但不同 label 无冲突
        res = {tid: lab for tid, lab, _ in out}
        self.assertEqual(res[1], "B3")
        self.assertEqual(res[2], "B4")
        # 同 label 平分 -> 后出现者分数不高于先出现者，后者置 NULL
        f.scores[1][2] = 0.5
        f.scores[2][3] = 0.5
        f.loop_times = 10  # 避开衰减帧
        out = f.update([(1, 2, 0.0), (2, 2, 0.0)])  # track1: B3=1.0；track2: B4=0.5, B3=0.5 -> argmax B3
        res = {tid: lab for tid, lab, _ in out}
        self.assertEqual(res[1], "B3")
        self.assertEqual(res[2], "NULL")

    def test_gray_mapping(self):
        f = CategoryFusion(LABELS)
        # 先建立蓝色 B5（索引 4）的认知
        for _ in range(2):
            f.update([(1, 4, 1.0)])
        self.assertEqual(int(np.argmax(f.scores[1])), 4)
        # 灰色类 12 -> Gray2Blue[12] == 5 (B7)，与历史 B5 不符 -> 不加分
        before = f.scores[1].copy()
        f.update([(1, 12, 0.8)])
        np.testing.assert_allclose(f.scores[1], before)
        # 灰色类 16 -> Gray2Blue[16] == 2? 映射: 16->2；换一个匹配的：Blue2Gray[4]==17
        f.update([(1, 17, 0.8)])
        self.assertGreater(f.scores[1][4], before[4])

    def test_gray_consistent_with_history(self):
        f = CategoryFusion(LABELS)
        for _ in range(2):
            f.update([(1, 7, 1.0)])  # R2
        before = f.scores[1][7]
        f.update([(1, 13, 1.0)])  # Gray2Red[13] == 7
        self.assertGreater(f.scores[1][7], before)

    def test_large_track_id_supported(self):
        f = CategoryFusion(LABELS)
        out = f.update([(123456, 0, 1.0)])  # 上游 10000 长度数组会越界
        self.assertEqual(out[0][1], "B1")


if __name__ == "__main__":
    unittest.main()