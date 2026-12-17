# -*- coding: utf-8 -*-
"""串口传输层（战队优化新增）。

上游 Sender 和 Receiver 各自 `serial.Serial(port_list[1].device)`：
- 写死取系统里第二个串口，完全忽略配置里的 communication.port；
- 同一个串口被打开两次（Linux 下靠 tty 复用侥幸能用，Windows 直接拒绝访问）；
- 没有 USB-TTL 时直接 exit()，整个程序无法做无硬件回归测试。
这里统一成进程内单例 Transport：按配置打开；找不到设备或 enabled=false 时退化为
DryRunTransport（记录发送的帧、读取恒为空），业务代码无感知。
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque

logger = logging.getLogger("radar.transport")

_SINGLETON = {}
_SINGLETON_LOCK = threading.Lock()


class DryRunTransport:
    """无硬件演示/测试用：write 缓存最近若干帧，read 永远返回 b''。"""
    is_dry_run = True

    def __init__(self, port="dry-run", bps=115200, timeout=0.01, maxlen=200):
        self.port = port
        self.bps = bps
        self.timeout = timeout
        self.in_waiting = 0
        self.written = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def write(self, data: bytes):
        with self._lock:
            self.written.append(bytes(data))
        return len(data)

    def read(self, size: int = 1) -> bytes:
        time.sleep(min(self.timeout, 0.005))
        return b""

    def close(self):
        pass


class SerialTransport:
    """对 pyserial.Serial 的薄封装，线程安全写。"""
    is_dry_run = False

    def __init__(self, port: str, bps: int, timeout: float):
        import serial  # 延迟导入：dry-run 时无需安装 pyserial
        self.ser = serial.Serial(port, bps, timeout=timeout)
        self.port = port
        self.bps = bps
        self.timeout = timeout
        self._write_lock = threading.Lock()

    @property
    def in_waiting(self):
        return self.ser.in_waiting

    def write(self, data: bytes):
        with self._write_lock:
            return self.ser.write(data)

    def read(self, size: int = 1) -> bytes:
        return self.ser.read(size)

    def close(self):
        try:
            self.ser.close()
        except Exception:
            pass


def _auto_pick_port(cfg_port):
    """port=auto 时：优先选配置里候选串口，否则选第一个可用串口。"""
    import serial.tools.list_ports
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        return None
    if isinstance(cfg_port, str) and cfg_port.startswith("auto"):
        return ports[0].device
    return None


def create_transport(cfg) -> object:
    comm = cfg.get("communication", {})
    enabled = bool(comm.get("enabled", True))
    port = comm.get("port", "auto")
    bps = int(comm.get("bps", 115200))
    timeout = float(comm.get("timex", 0.01))
    if not enabled:
        logger.info("communication disabled by config -> DryRunTransport")
        return DryRunTransport(port, bps, timeout)
    candidate = _auto_pick_port(port) if str(port).startswith("auto") else port
    if candidate is None or str(candidate).startswith("auto"):
        logger.warning("no serial port available -> DryRunTransport")
        return DryRunTransport(port, bps, timeout)
    try:
        t = SerialTransport(candidate, bps, timeout)
        logger.info("serial opened: %s @ %d", candidate, bps)
        return t
    except Exception as e:
        logger.warning("open serial %s failed (%s) -> DryRunTransport", candidate, e)
        return DryRunTransport(port, bps, timeout)


def get_transport(cfg):
    """按 (enabled, port, bps) 缓存单例，Sender/Receiver 共享同一端口句柄。"""
    comm = cfg.get("communication", {})
    key = (bool(comm.get("enabled", True)), str(comm.get("port", "auto")), int(comm.get("bps", 115200)),
           float(comm.get("timex", 0.01)))
    with _SINGLETON_LOCK:
        if key not in _SINGLETON:
            _SINGLETON[key] = create_transport(cfg)
        return _SINGLETON[key]


def reset_transport_cache():
    """测试用：清空单例缓存并关闭已打开串口。"""
    with _SINGLETON_LOCK:
        for t in _SINGLETON.values():
            try:
                t.close()
            except Exception:
                pass
        _SINGLETON.clear()