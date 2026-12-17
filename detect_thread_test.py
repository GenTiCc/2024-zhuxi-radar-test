# -*- coding: utf-8 -*-
"""仅运行检测线程的调试脚本（战队优化：路径改为相对项目根 + argparse）。"""
import argparse
import os
import sys
import time
from collections import deque

import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["video", "camera"], default="video")
    parser.add_argument("--video", default="./data/video.avi")
    parser.add_argument("--config-dir", default=os.path.join(ROOT, "configs"))
    args = parser.parse_args()
    os.chdir(ROOT)

    from detect.Detector import Detector
    from detect.Video import Video
    from detect.Capture import Capture

    detector = Detector(os.path.join(args.config_dir, "detector_config.yaml"))
    if args.mode == "video":
        capture = Video(args.video)
    else:
        capture = Capture(os.path.join(args.config_dir, "bin_cam_config.yaml"), "new_cam")

    fps_queue = deque(maxlen=10)
    start_time = time.time()
    detector.create(capture)
    detector.start()  # 修复：直接调 detect_thread 时 working_flag=False 会立刻退出

    try:
        while True:
            now = time.time()
            fps_queue.append(1.0 / max(now - start_time, 1e-6))
            start_time = now
            infer_result = detector.get_results()
            if infer_result is not None and len(infer_result) == 2:
                result_img, _ = infer_result
                if result_img is not None:
                    cv2.imshow("result", cv2.resize(result_img, (1920, 1080)))
            print("out:", sum(fps_queue) / len(fps_queue))
            if cv2.waitKey(1) == ord("q"):
                break
    finally:
        detector.stop()
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()