# -*- coding: utf-8 -*-
"""雷达站主程序（2024 战队优化版）。

用法示例（在项目根目录执行）：
    python main.py                              # 使用 configs/main_config.yaml 的 runtime 配置
    python main.py --mode video --video data/video.avi --no-save-video
    python main.py --mode camera --headless     # 无显示器部署
    python main.py --lidar replay --lidar-path data/lidar_frames
    python main.py --color Red --comm-off       # 切换己方颜色 / 关闭串口（DryRun）
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from collections import deque

import cv2
from ruamel.yaml import YAML

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Car.Car import CarList  # noqa: E402
from Lidar.Converter import Converter  # noqa: E402
from Lidar.Lidar import Lidar  # noqa: E402
from communication.Messager import Messager  # noqa: E402
from detect.Detector import Detector  # noqa: E402
from pipeline.radar_pipeline import RadarPipeline  # noqa: E402


def _resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(PROJECT_ROOT, path))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="RoboMaster radar station perception pipeline (2024 team build, based on HUSTLYRM/Hust-Radar-2024)")
    p.add_argument("--mode", choices=["video", "camera"], default=None, help="输入源模式，覆盖配置 runtime.mode")
    p.add_argument("--video", default=None, help="video 模式输入视频路径")
    p.add_argument("--config-dir", default=os.path.join(PROJECT_ROOT, "configs"))
    p.add_argument("--color", choices=["Red", "Blue"], default=None, help="覆盖 global.my_color")
    p.add_argument("--lidar", choices=["ros", "replay", "none"], default=None, help="覆盖 lidar.source")
    p.add_argument("--lidar-path", default=None, help="replay 模式的 .npy 文件/目录")
    p.add_argument("--comm-off", action="store_true", help="关闭串口（DryRunTransport）")
    p.add_argument("--save-video", dest="save_video", action="store_true", default=None)
    p.add_argument("--no-save-video", dest="save_video", action="store_false")
    p.add_argument("--headless", action="store_true", help="不显示窗口")
    p.add_argument("--debug", dest="debug", action="store_true", default=None)
    p.add_argument("--no-debug", dest="debug", action="store_false")
    p.add_argument("--max-frames", type=int, default=0, help="处理 N 帧后退出（0 表示不限制，调试用）")
    return p.parse_args(argv)


def build_components(args, cfg_dir=PROJECT_ROOT + "/configs"):
    cfg_dir = cfg_dir if os.path.isabs(cfg_dir) else _resolve(cfg_dir)
    main_cfg = YAML().load(open(os.path.join(cfg_dir, "main_config.yaml"), encoding="utf-8"))
    runtime = main_cfg.setdefault("runtime", {})

    # 命令行覆盖
    if args.mode:
        runtime["mode"] = args.mode
    if args.video:
        runtime["video_path"] = args.video
    if args.color:
        main_cfg["global"]["my_color"] = args.color
    if args.lidar:
        main_cfg["lidar"]["source"] = args.lidar
    if args.lidar_path:
        main_cfg["lidar"]["replay_path"] = args.lidar_path
    if args.comm_off:
        main_cfg["communication"]["enabled"] = False
    if args.save_video is not None:
        runtime["save_video"] = args.save_video
    if args.headless:
        runtime["show_window"] = False
    if args.debug is not None:
        main_cfg["global"]["is_debug"] = args.debug

    logging.basicConfig(level=getattr(logging, str(runtime.get("log_level", "INFO")).upper(), logging.INFO),
                        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    logger = logging.getLogger("radar.main")

    return main_cfg, cfg_dir, logger


def create_capture(mode, runtime, cfg_dir):
    if mode == "video":
        from detect.Video import Video
        return Video(_resolve(runtime.get("video_path", "./data/video.avi")))
    if mode == "camera":
        from detect.Capture import Capture
        return Capture(os.path.join(cfg_dir, "bin_cam_config.yaml"), "new_cam")
    raise ValueError(f"unknown mode {mode}")


def main(argv=None):
    args = parse_args(argv)
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    os.chdir(PROJECT_ROOT)  # 配置里的相对路径统一相对项目根目录

    main_cfg, cfg_dir, logger = build_components(args)
    runtime = main_cfg["runtime"]
    mode = runtime.get("mode", "video")
    my_color = main_cfg["global"]["my_color"]
    is_debug = bool(main_cfg["global"].get("is_debug", True))
    save_video = bool(runtime.get("save_video", False))

    paths_cfg = main_cfg.get("paths", {})
    os.environ.setdefault("RADAR_LOG_DIR", _resolve(paths_cfg.get("log_dir", "./logfile")))

    logger.info("mode=%s color=%s debug=%s", mode, my_color, is_debug)

    detector = Detector(os.path.join(cfg_dir, "detector_config.yaml"))
    lidar = Lidar(main_cfg)
    converter = Converter(my_color, os.path.join(cfg_dir, "converter_config.yaml"))
    carList = CarList(main_cfg)
    draw_queue = deque(maxlen=10)
    messager = Messager(main_cfg, draw_queue)
    capture = create_capture(mode, runtime, cfg_dir)

    # 场地解算：优先读取已保存标定，否则交互手选四点。
    # 纯检测调试（lidar.source=none）时允许没有场地标定——此时只做检测/追踪，不做点云定位。
    calib_path = _resolve(paths_cfg.get("field_calib", "./configs/field_calib.yaml"))
    try:
        converter.camera_to_field_init(capture, calib_path=calib_path,
                                       interactive=bool(main_cfg.get("calibration", {}).get("interactive_on_miss", True))
                                       and bool(runtime.get("show_window", True)))
    except RuntimeError as e:
        if str(main_cfg.get("lidar", {}).get("source", "ros")) == "none":
            logger.warning("no field calibration (%s); running detection-only, localization disabled", e)
        else:
            raise

    pipeline = RadarPipeline(main_cfg, converter, carList, messager, is_debug=is_debug)

    out_writer = None
    if save_video:
        save_dir = _resolve(runtime.get("save_dir", "./data/train_record"))
        day_dir = os.path.join(save_dir, time.strftime("%Y%m%d", time.localtime()))
        os.makedirs(day_dir, exist_ok=True)
        video_save_path = os.path.join(day_dir, time.strftime("%H%M%S", time.localtime()) + ".mp4")
        pipeline.enable_recording(video_save_path, fps=int(runtime.get("save_video_fps", 24)))

    detector.create(capture)
    detector.start()
    lidar.start()
    messager.start()

    fps_queue = deque(maxlen=30)
    last_time = time.time()
    frame_id = 0
    logger.info("enter main loop")
    try:
        while True:
            now = time.time()
            fps_queue.append(1.0 / max(now - last_time, 1e-6))
            last_time = now
            avg_fps = sum(fps_queue) / len(fps_queue)

            infer_result = detector.get_results()
            result_img, results = (infer_result if infer_result is not None else (None, None))

            # 点云：整帧只做一次 LiDAR->Camera 变换与投影
            pc_cam = uvz = None
            pc_lidar = lidar.get_all_pc()
            if pc_lidar is not None and len(pc_lidar) > 0:
                pc_cam = converter.lidar_to_camera_np(pc_lidar)
                uvz = converter.project_all(pc_cam)

            if result_img is not None or results is not None:
                result_img = pipeline.process_frame(result_img, results, pc_cam, uvz)

            frame_id += 1
            if frame_id % 30 == 0:
                logger.info("fps %.1f | boxes %d | locate %.2f ms | points %d",
                            avg_fps, pipeline.stats["boxes"], pipeline.stats["locate_ms"],
                            0 if pc_lidar is None else len(pc_lidar))

            if result_img is not None and is_debug:
                cv2.putText(result_img, "fps: {:.2f}".format(avg_fps), (10, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 122), 2)
                if runtime.get("show_window", True):
                    cv2.imshow("frame", result_img)
                    if cv2.waitKey(1) == ord("q"):
                        break
            if args.max_frames and frame_id >= args.max_frames:
                break
    except KeyboardInterrupt:
        logger.info("interrupted by user")
    finally:
        logger.info("shutting down")
        try:
            pipeline.close()
        except Exception as e:
            logger.warning("close pipeline error: %s", e)
        if is_debug and runtime.get("show_window", True):
            cv2.destroyAllWindows()
        detector.stop_save_video()
        detector.stop()
        capture.release()
        try:
            messager.receiver.stop()
        except Exception as e:
            logger.warning("receiver stop error: %s", e)
        messager.stop()
        lidar.stop()
        logger.info("bye")


if __name__ == "__main__":
    main()