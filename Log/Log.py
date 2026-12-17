# -*- coding: utf-8 -*-
"""轻量文件日志（战队优化版）。

上游把日志目录写死为 /home/nvidia/...，在别的机器上直接 PermissionError。
现在默认写到 <项目根>/logfile，可用环境变量 RADAR_LOG_DIR 覆盖。
"""
import os
import threading
import time

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class RadarLog:
    def __init__(self, logger_name, log_dir=None):
        self.logger_name = logger_name
        self.timestamp = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
        self.log_dir = log_dir or os.environ.get("RADAR_LOG_DIR") or os.path.join(_PROJECT_ROOT, "logfile")
        self.log_path = os.path.join(self.log_dir, f"{self.logger_name}_{self.timestamp}.log")
        self._lock = threading.Lock()
        os.makedirs(self.log_dir, exist_ok=True)

    def log(self, message):
        try:
            with self._lock:
                with open(self.log_path, "a", encoding="utf-8") as log_file:
                    timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                    log_file.write(f"[{timestamp}] {message}\n")
        except Exception as e:
            print(f"Error: {e}")