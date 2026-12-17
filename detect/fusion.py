# -*- coding: utf-8 -*-
"""一/二/三阶段结果的时序融合与冲突消解（从 Detector.infer 中抽离出的纯逻辑）。

上游实现存在的问题（本模块均已修复，并保留原算法语义）：
1. 得分衰减写在「每个检测框的循环体内」——一帧有 K 个框，衰减就执行 K 次；
   这里改为每帧开头只衰减一次。
2. 判重时用 `draw_candidate[old_id_index]` 回写上一帧的下标，当 old_id 在本帧
   不存在时会 IndexError 或写错元素；这里用 track_id -> 下标 的字典定位。
3. 得分全为 0 的 track 也会占用 exist_armor，导致后续真正有分类结果的 track
   被判为冲突；这里只在得到有效类别后才登记占用。
4. 类别分数用 10000×12 的 Python 列表预分配，track_id 超过 9999 直接越界；
   这里改为按需创建的 dict，并定期清理长期未出现的 track。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


class CategoryFusion:
    def __init__(self, labels: Sequence[str], life_time: int = 90, gray_thresh: int = 15):
        self.labels = list(labels)
        self.class_num = len(self.labels)
        self.life_time = int(life_time)
        self.loop_times = 0
        self.gray_thresh = gray_thresh
        # 第三阶段 6 个灰色类别 -> 红/蓝类别索引
        self.Gray2Blue = {12: 5, 13: 1, 14: 0, 15: 3, 16: 2, 17: 4}
        self.Gray2Red = {12: 11, 13: 7, 14: 6, 15: 9, 16: 8, 17: 10}
        self.gray2gray = {0: 14, 1: 13, 2: 16, 3: 15, 4: 17, 5: 12}
        self.Blue2Gray = {v: k for k, v in self.Gray2Blue.items()}
        self.Red2Gray = {v: k for k, v in self.Gray2Red.items()}
        self.scores: Dict[int, np.ndarray] = {}
        self.status: Dict[int, int] = {}
        self.last_seen: Dict[int, int] = {}
        self._frame = 0

    # ---------------------------------------------------------------- utils
    def _tv(self, track_id: int) -> np.ndarray:
        tv = self.scores.get(track_id)
        if tv is None:
            tv = np.zeros(self.class_num, dtype=np.float32)
            self.scores[track_id] = tv
        return tv

    def begin_frame(self):
        """每帧推理开始调用一次：按 life_time 周期对全部分数做自然衰减。"""
        self._frame += 1
        if self.loop_times % self.life_time == 1:
            for tv in self.scores.values():
                tv[:] = np.floor(tv / 10.0)

    def _prune(self, max_age: int = 600, max_entries: int = 2048):
        if len(self.scores) <= max_entries:
            return
        stale = [tid for tid, seen in self.last_seen.items() if self._frame - seen > max_age]
        for tid in stale:
            self.scores.pop(tid, None)
            self.status.pop(tid, None)
            self.last_seen.pop(tid, None)

    # --------------------------------------------------------------- update
    def update(self, records: Sequence[Tuple[int, int, float]]) -> List[Tuple[int, str, float]]:
        """records: [(track_id, classify_label, conf)]，classify_label ∈ [-1, 0..17]。"""
        self.begin_frame()

        parsed = []  # (track_id, label_str_or_None, conf, tv)
        for track_id, classify_label, conf in records:
            track_id = int(track_id)
            conf = float(conf)
            tv = self._tv(track_id)
            st = self.status.get(track_id, 0)
            self.last_seen[track_id] = self._frame

            if classify_label != -1:
                best_before = int(np.argmax(tv))
                if classify_label > 11:  # 灰色（战亡）类别
                    st = min(st + 1, 6)
                    w = 0.5 + conf * 0.5
                    if best_before < 6 and self.Gray2Blue.get(classify_label) == best_before:
                        tv[best_before] += w
                    elif best_before > 5 and self.Gray2Red.get(classify_label) == best_before:
                        tv[best_before] += w
                    # 否则该灰色结果与历史颜色不符，丢弃
                else:
                    if st > 0:
                        st -= 1
                        if st < 4:
                            st = 0
                    tv[int(classify_label)] += 0.5 + conf * 0.5
            self.status[track_id] = st

            label_idx = int(np.argmax(tv))
            # 所有类别得分完全一致 -> 无法判断，输出 NULL
            if bool(np.all(tv == tv[0])):
                parsed.append((track_id, None, conf, tv))
            else:
                parsed.append((track_id, label_idx, conf, tv))

        # 冲突消解：同一车辆编号只能归属一个 track，保留累计分数更高者
        owner: Dict[int, int] = {}  # label_idx -> parsed 下标
        for idx, (track_id, label_idx, conf, tv) in enumerate(parsed):
            if label_idx is None:
                continue
            if label_idx in owner:
                old_idx = owner[label_idx]
                old_tid, _, _, old_tv = parsed[old_idx]
                if tv[label_idx] < old_tv[label_idx]:
                    tv[label_idx] = 0.0
                    parsed[idx] = (track_id, None, conf, tv)
                else:
                    old_tv[label_idx] = 0.0
                    parsed[old_idx] = (old_tid, None, parsed[old_idx][2], old_tv)
                    owner[label_idx] = idx
            else:
                owner[label_idx] = idx

        results = []
        for track_id, label_idx, conf, tv in parsed:
            if label_idx is None or bool(np.all(tv == tv[0])):
                results.append((track_id, "NULL", conf))
            else:
                results.append((track_id, str(self.labels[label_idx]), conf))

        self.loop_times += 1
        self._prune()
        return results