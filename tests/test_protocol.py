# -*- coding: utf-8 -*-
"""裁判系统通信协议测试：组帧 -> 缓冲解析 回环、CRC 丢帧、血量偏移修复、双倍易伤位解析。"""
import multiprocessing as mp
import os
import struct
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["RADAR_LOG_DIR"] = tempfile.mkdtemp(prefix="radar_test_log_")

from communication.Sender import Sender  # noqa: E402
from communication.Receiver import Receiver  # noqa: E402
from communication.transport import DryRunTransport, reset_transport_cache  # noqa: E402


def make_cfg(color="Blue"):
    return {
        "global": {"my_color": color},
        "communication": {"enabled": False, "port": "auto", "bps": 115200, "timex": 0.01, "verbose_rx": False},
    }


def make_receiver(color="Blue"):
    return Receiver(
        make_cfg(color),
        mp.Value("b", False),
        mp.Array("i", [100] * 6),
        mp.Array("i", [0] * 7),
        mp.Value("i", 0),
        mp.Value("i", -1),
        mp.Value("i", 0),
        transport=DryRunTransport(),
    )


class CaptureReceiver(Receiver):
    def __init__(self, color="Blue"):
        super().__init__(
            make_cfg(color), mp.Value("b", False), mp.Array("i", [100] * 6), mp.Array("i", [0] * 7),
            mp.Value("i", 0), mp.Value("i", -1), mp.Value("i", 0), transport=DryRunTransport())
        self.captured = []

    def switch_method(self, cmd_id, data):
        self.captured.append((struct.unpack("<H", cmd_id)[0], bytes(data)))


class TestProtocol(unittest.TestCase):
    def setUp(self):
        reset_transport_cache()

    def test_sender_dry_run_records_frames(self):
        s = Sender(make_cfg("Blue"))
        self.assertTrue(s.transport.is_dry_run)
        s.send_enemy_location([[1.0, 2.0]] * 6)
        self.assertEqual(len(s.transport.written), 1)
        frame = s.transport.written[0]
        self.assertEqual(frame[0], 0xA5)
        # frame_header(5) + cmd_id(2) + data(12*2) + crc16(2)
        self.assertEqual(len(frame), 5 + 2 + 24 + 2)

    def test_roundtrip_frames(self):
        s = Sender(make_cfg("Blue"))
        rx = CaptureReceiver("Blue")
        frames = [
            s.generate_enemy_location_info([[i, i + 1] for i in range(6)]),
            s.generate_sentinel_alert_info(3, 4.25, 2),
            s.generate_sentinel_field_info([[True, [1.5, 2.5]]] + [[False, [0, 0]]] * 6),
            s.generate_hero_alert_info(True),
            s.generate_radar_double_effect_info(1),
            s.generate_double_effect_times_to_car(105, 2),  # 发给 B5（sentinel_id-2）
        ]
        buf = b"".join(frames)
        # 分片喂入，模拟串口半包
        out_buf = b""
        for i in range(0, len(buf), 7):
            out_buf = rx._process_buffer(out_buf + buf[i:i + 7])
        self.assertEqual(out_buf, b"")
        ids = [c[0] for c in rx.captured]
        self.assertEqual(ids, [0x0305, 0x0301, 0x0301, 0x0301, 0x0301, 0x0301])
        # 校验地图包内容: x=0..5 米 -> cm
        data = rx.captured[0][1]
        xs = [struct.unpack("<H", data[4 * k:4 * k + 2])[0] for k in range(6)]
        self.assertEqual(xs, [0, 100, 200, 300, 400, 500])
        # 哨兵预警角数据段: data_cmd_id(0x0201) sender receiver carID distance quadrant
        d = rx.captured[1][1]
        self.assertEqual(struct.unpack("<HHHH", d[:8]), (0x0201, 109, 107, 3))
        self.assertAlmostEqual(struct.unpack("<f", d[8:12])[0], 4.25, places=4)
        self.assertEqual(struct.unpack("<H", d[12:14])[0], 2)
        # 英雄预警 0xff
        self.assertEqual(rx.captured[3][1][6], 0xFF)
        # 双倍易伤次数请求: data_cmd_id=0x0121, sender=109, receiver=0x8080, times=1
        d = rx.captured[4][1]
        self.assertEqual(struct.unpack("<HHHH", d[:8]), (0x0121, 109, 0x8080, 1))
        # 转发给步兵：receiver_id=105 / 104, 内容 2
        d = rx.captured[5][1]
        self.assertEqual(struct.unpack("<H", d[4:6])[0], 105)
        self.assertEqual(d[6], 2)

    def test_garbage_before_sof_and_bad_crc(self):
        s = Sender(make_cfg("Blue"))
        rx = CaptureReceiver("Blue")
        good = s.generate_radar_double_effect_info(2)
        bad = bytearray(good)
        bad[-1] ^= 0xFF  # 破坏 CRC16
        buf = b"\x00\x01\x02garbage" + bytes(bad) + good
        rx._process_buffer(buf)
        self.assertEqual(len(rx.captured), 1)
        self.assertEqual(rx.captured[0][0], 0x0301)
        self.assertEqual(rx.captured[0][1][6], 2)

    def test_enemy_hp_offsets(self):
        # 0x0003 数据段：红1..7, 红前哨, 红基地, 蓝1..7, 蓝前哨, 蓝基地 (16 x uint16)
        red = [100, 200, 300, 400, 500, 600, 700, 800]
        blue = [1, 2, 3, 4, 5, 6, 7, 8]
        data = struct.pack("<16H", *(red + blue))
        # 我方蓝 -> 敌方红
        rx_b = make_receiver("Blue")
        hp = rx_b.parse_robot_status(data)
        self.assertEqual(hp, red[:6])
        # 我方红 -> 敌方蓝（上游偏移 +8 会错读到红5/红7 等，已修为 +16）
        rx_r = make_receiver("Red")
        hp = rx_r.parse_robot_status(data)
        self.assertEqual(hp, blue[:6])

    def test_double_effect_bits(self):
        rx = make_receiver("Blue")
        # bit0-1 = 次数 2, bit2 = 激活 1 -> 0b110 = 6
        rx.parse_double_effect(bytes([6]))
        self.assertEqual(rx.shared_have_double_effect_times.value, 2)
        self.assertEqual(rx.shared_is_activating_double_effect.value, 1)

    def test_mark_process_and_dart(self):
        rx = make_receiver("Blue")
        rx.parse_mark_process(bytes([0, 50, 100, 100, 0, 10]))
        self.assertEqual(list(rx.shared_enemy_marked_process_list)[:6], [0, 50, 100, 100, 0, 10])
        # 飞镖：bit5-6=2 -> 0b0100_0000 = 0x40 放在 data[1:3]
        rx.parse_dart_target(bytes([0, 0x40, 0]))
        self.assertEqual(rx.shared_dart_target.value, 2)

    def test_messager_decision_logic_partial(self):
        # 仅验证 Messager 初始化与不依赖图形界面的映射逻辑（shapely 多边形判定）
        from communication.Messager import Messager
        import yaml
        cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "main_config.yaml"), encoding="utf-8"))
        cfg["communication"]["enabled"] = False
        cfg["global"]["is_debug"] = False
        m = Messager(cfg, mp.Queue())
        self.assertTrue(m.sender.transport.is_dry_run)
        self.assertTrue(m.is_in_areas(14.0, 14.0))   # Blue 方的 area0/1 附近
        self.assertFalse(m.is_in_areas(-1, -1))
        # 不启动线程，仅验证状态更新
        m.update_shared_info()
        self.assertEqual(len(m.enemy_health_info), 6)
        m.receiver.close() if hasattr(m.receiver, "close") else None


if __name__ == "__main__":
    unittest.main()