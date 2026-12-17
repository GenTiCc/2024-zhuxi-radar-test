# -*- coding: utf-8 -*-
"""目标检测 + 追踪 + ROI 分类（战队优化版）。

相对上游 Hust-Radar-2024 的改动：
- 一阶段 track 推理显式传入 conf（上游配置了 stage_one_conf 却未传给模型，实际用的是默认 0.25）；
- device / half / imgsz 全部走配置，CPU 或低显存显卡也能跑；
- 时序投票与冲突消解抽到 detect.fusion.CategoryFusion（纯逻辑、可单测、修复若干边界 bug）；
- 去掉热路径里的 print，改用 logging；停止时 join 线程带超时，避免退出卡死；
- ROI 裁剪做边界合法性检查，空 ROI 不会让 stage2/stage3 白跑一遍预处理。
"""
from __future__ import annotations

import logging
import os
import queue
import threading
import time

import cv2
import numpy as np
from ruamel.yaml import YAML
from ultralytics import YOLO

from detect.fusion import CategoryFusion

logger = logging.getLogger("radar.detector")


class Detector:
    def __init__(self, detector_config_path: str):
        self.cfg = YAML().load(open(detector_config_path, encoding="Utf-8", mode="r"))
        p = self.cfg["params"]

        # 推理后端参数（新增，均有默认值，旧配置可直接使用）
        self.device = str(p.get("device", "0"))
        import torch
        if self.device.isdigit() and not torch.cuda.is_available():
            logger.warning("CUDA unavailable, fallback to CPU")
            self.device = "cpu"
        self.half = bool(p.get("half", self.device != "cpu"))
        if self.device == "cpu":
            self.half = False
        self.imgsz_stage_one = int(p.get("imgsz_stage_one", 640))
        self.imgsz_roi = int(p.get("imgsz_roi", 640))
        self.enable_gray = bool(p.get("enable_gray", True))

        self.stage_one_conf = float(p["stage_one_conf"])
        self.stage_two_conf = float(p["stage_two_conf"])
        self.stage_three_conf = float(p.get("stage_three_conf", 0.5))
        self.life_time = int(p["life_time"])
        self.labels = list(p["labels"])
        self.tracker_path = self.cfg["path"]["tracker_path"]

        # 视频录制（默认关闭；录制目录相对项目根）
        self.is_record = bool(self.cfg.get("is_record", False))
        self.record_fps = int(self.cfg.get("record_fps", 19))
        if self.is_record:
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            base = self.cfg.get("record_dir", "data/train_record")
            today_dir = os.path.join(root, base, time.strftime("%Y%m%d", time.localtime()))
            os.makedirs(today_dir, exist_ok=True)
            video_save_path = os.path.join(today_dir, time.strftime("%H%M%S", time.localtime()) + ".avi")
            self.out = cv2.VideoWriter(video_save_path, cv2.VideoWriter_fourcc(*"MJPG"), self.record_fps, (4024, 3036))
            self.frame_queue = queue.Queue(maxsize=self.record_fps * 2)
            self.save_thread = threading.Thread(target=self.save_video, args=(self.out, self.frame_queue), daemon=True)
            self.get_first_frame_flag = False

        logger.info("Loading stage-one model: %s", self.cfg["path"]["stage_one_path"])
        self.model_car = YOLO(self.cfg["path"]["stage_one_path"], task="detect")
        self.model_car2 = YOLO(self.cfg["path"]["stage_two_path"])
        self.model_car3 = YOLO(self.cfg["path"]["stage_three_path"])
        # 预热：避免第一帧才做 CUDA kernel/cuDNN 初始化造成掉帧
        self._warmup()

        self.fusion = CategoryFusion(self.labels, life_time=self.life_time)

        self.save_video_working_flag = False
        self.threading = None
        self.working_flag = False
        self.init_flag = False
        self._result_lock = threading.Lock()
        self._results = [None, None]

    def _warmup(self):
        if bool(self.cfg.get("params", {}).get("warmup", True)):
            try:
                dummy = np.zeros((self.imgsz_stage_one, self.imgsz_stage_one, 3), dtype=np.uint8)
                self.model_car.predict(dummy, device=self.device, half=self.half, imgsz=self.imgsz_stage_one, verbose=False)
                dummy_roi = np.zeros((self.imgsz_roi // 2, self.imgsz_roi // 2, 3), dtype=np.uint8)
                self.model_car2.predict([dummy_roi], conf=self.stage_two_conf, device=self.device, half=self.half,
                                        imgsz=self.imgsz_roi, verbose=False)
                logger.info("models warmed up on %s", self.device)
            except Exception as e:  # 预热失败不影响主流程
                logger.warning("warmup failed: %s", e)

    # ------------------------------------------------------------ 线程控制
    def create(self, capture):
        if not self.init_flag:
            self.threading = threading.Thread(target=self.detect_thread, args=(capture,), daemon=True, name="detect")
            self.init_flag = True

    def start(self):
        if self.init_flag:
            self.working_flag = True
            self.threading.start()

    def stop(self, timeout: float = 2.0):
        if self.init_flag and self.threading is not None and self.threading.is_alive():
            self.working_flag = False
            self.threading.join(timeout=timeout)

    def release(self):
        for name in ("model_car", "model_car2", "model_car3"):
            setattr(self, name, None)
        if getattr(self, "is_record", False) and getattr(self, "out", None) is not None:
            self.out.release()

    # ------------------------------------------------------------ 分类阶段
    def classify_infer(self, roi_list):
        """对一组 ROI 做二阶段（车辆编号）与三阶段（灰色/战亡）分类。"""
        valid_idx, valid_rois = [], []
        for i, roi in enumerate(roi_list):
            if roi is not None and roi.size > 0 and roi.shape[0] >= 2 and roi.shape[1] >= 2:
                valid_idx.append(i)
                valid_rois.append(roi)
        label_list = [-1] * len(roi_list)
        conf_list = [0.0] * len(roi_list)
        if not valid_rois:
            return label_list, conf_list

        results = self.model_car2.predict(valid_rois, conf=self.stage_two_conf, device=self.device,
                                          half=self.half, imgsz=self.imgsz_roi, verbose=False)
        gray_results = (self.model_car3.predict(valid_rois, conf=self.stage_three_conf, device=self.device,
                                                half=self.half, imgsz=self.imgsz_roi, verbose=False)
                        if self.enable_gray else [None] * len(valid_rois))

        for j, (result, gray_result, roi) in enumerate(zip(results, gray_results, valid_rois)):
            out_i = valid_idx[j]
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            data = result.boxes.data
            maxConf, label, tmp = 0.0, -1, None
            for row in data:
                if float(row[4]) > maxConf:
                    maxConf = float(row[4])
                    label = int(row[5])
                    tmp = row

            if tmp is not None:
                x1, y1, x2, y2 = [int(v) for v in tmp[:4]]
                patch = gray_roi[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                if patch.size > 0:
                    mean_val = float(cv2.mean(patch)[0])
                    if label < 6 and mean_val < 35 and label in self.fusion.Blue2Gray:
                        label = self.fusion.Blue2Gray[label]
                    elif label > 5 and mean_val < 15 and label in self.fusion.Red2Gray:
                        label = self.fusion.Red2Gray[label]
            elif gray_result is not None and len(gray_result.boxes.data) > 0:
                gray_data = gray_result.boxes.data
                best = gray_data[int(np.argmax(gray_data[:, 4].cpu().numpy()))]
                x1, y1, x2, y2 = [int(v) for v in best[:4]]
                patch = gray_roi[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                if patch.size > 0 and float(cv2.mean(patch)[0]) < 30:
                    label = self.fusion.gray2gray.get(int(best[5]), -1)

            label_list[out_i] = int(label)
            conf_list[out_i] = float(maxConf)
        return label_list, conf_list

    # ------------------------------------------------------------ 一阶段
    def track_infer(self, frame):
        return self.model_car.track(
            frame, persist=True, tracker=self.tracker_path, verbose=False,
            conf=self.stage_one_conf, imgsz=self.imgsz_stage_one, device=self.device, half=self.half,
        )

    @staticmethod
    def is_results_empty(results) -> bool:
        return results is None or results[0].boxes is None or results[0].boxes.id is None

    @staticmethod
    def parse_results(results):
        confidences = results[0].boxes.conf.cpu().numpy()
        boxes = results[0].boxes.xywh.cpu().numpy()
        track_ids = results[0].boxes.id.int().cpu().tolist()
        return confidences, boxes, track_ids

    def infer(self, frame):
        if frame is None:
            return None, None
        results = self.track_infer(frame)
        if self.is_results_empty(results):
            return frame, None

        confidences, boxes, track_ids = self.parse_results(results)
        h_img, w_img = frame.shape[:2]
        roi_list, records = [], []
        for box, track_id, conf in zip(boxes, track_ids, confidences):
            x, y, w, h = box
            x_left = max(0, int(x - w / 2))
            y_left = max(0, int(y - h / 2))
            x_right = min(w_img, int(x + w / 2))
            y_right = min(h_img, int(y + h / 2))
            roi_list.append(frame[y_left:y_right, x_left:x_right])
            records.append((int(track_id), 0, float(conf)))  # 占位，label 稍后回填

        label_list, conf_list = self.classify_infer(roi_list)
        fusion_in = [(int(track_id), label_list[i], conf_list[i]) for i, track_id in enumerate(track_ids)]
        fused = self.fusion.update(fusion_in)
        # fused 顺序与输入一致
        zip_results = []
        for i, (track_id, label, conf) in enumerate(fused):
            x, y, w, h = boxes[i]
            x_left, y_left = int(x - w / 2), int(y - h / 2)
            x_right, y_right = int(x + w / 2), int(y + h / 2)
            xywh_box = [float(x), float(y), float(w), float(h)]
            xyxy_box = [x_left, y_left, x_right, y_right]
            zip_results.append([xyxy_box, xywh_box, int(track_id), label])
            cv2.rectangle(frame, (x_left, y_left), (x_right, y_right), (255, 128, 0), 3, 8)
            cv2.putText(frame, label, (int(x_left - 10), int(y_right + 5)), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 122), 2)
            cv2.putText(frame, str(track_id), (int(x_right + 5), int(y_right + 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 122), 2)
        return frame, zip_results

    # ------------------------------------------------------------ 录制
    def start_save_video(self):
        if self.is_record:
            self.save_video_working_flag = True
            self.save_thread.start()

    def stop_save_video(self):
        if self.is_record:
            self.save_video_working_flag = False
            if self.out is not None:
                self.out.release()

    def save_video(self, out, frame_queue):
        interval = 1.0 / self.record_fps
        while self.save_video_working_flag:
            if not self.get_first_frame_flag:
                time.sleep(0.05)
                continue
            try:
                frame = frame_queue.get(timeout=interval)
            except queue.Empty:
                continue
            if frame is not None:
                out.write(frame)

    def detect_thread(self, capture):
        start_time = time.time()
        if self.is_record:
            self.start_save_video()
        while self.working_flag:
            frame = capture.get_frame()
            if frame is None:
                time.sleep(0.002)
                continue
            if self.is_record and not self.frame_queue.full():
                self.frame_queue.put(np.copy(frame))
                self.get_first_frame_flag = True
            infer_result = self.infer(frame)
            if infer_result is not None:
                with self._result_lock:
                    self._results = infer_result
        if self.is_record:
            self.stop_save_video()

    def get_results(self):
        return self._results