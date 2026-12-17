# CHANGELOG —— 相对上游 Hust-Radar-2024 (8e6a832) 的改动清单

> 每条改动都标注了上游位置、问题本质与验证方式。标记说明：🐞 缺陷修复 ｜ ⚡ 性能 ｜ 🧩 架构/可维护性 ｜ ✨ 新增能力

## 一、缺陷修复

| # | 位置（上游） | 问题 | 修复 |
|---|---|---|---|
| 🐞1 | `communication/Receiver.py::parse_robot_status` | 我方为 Red 时敌方（蓝方）血量偏移写成 `data[2*i+8]`，实际读到红方自己/前哨数据；正确偏移应为 +16（struct: 红6车12B+前哨2B+基地2B=16B） | 改为 `data[2*i+16]`；`tests/test_protocol.py::test_enemy_hp_offsets` 覆盖红蓝双方 |
| 🐞2 | `communication/Receiver.py::parse_cmd_id_batch` | CRC16 校验失败只打日志不丢帧，脏 data 继续进入 `switch_method` | 校验失败整帧丢弃（`_process_buffer`） |
| 🐞3 | 同上 | `while True` 无退出条件 + 每次循环都 `logger.log` 写文件；空读时 `read(in_waiting or 1)` 每 10ms 超时忙等，日志量爆表 | 线程由 `working_flag` 控制；每帧仅一条记录；逐包日志改为 `communication.verbose_rx` 开关（默认关） |
| 🐞4 | `Sender.__init__` / `Receiver.__init__` | 硬编码 `port_list[1].device`，无视配置 `communication.port`；同一串口被两个对象各打开一次，Windows 直接拒绝访问 | 新增 `communication/transport.py`，进程内单例共享串口；`port: auto/COMx//dev/ttyUSBx` 可配；无设备自动退化为 DryRunTransport |
| 🐞5 | `Receiver` | 用 `multiprocessing.Process` 跑接收循环，依赖 Linux fork，Windows 不可用 | 改为 `threading.Thread`，跨平台；API（start/stop）不变 |
| 🐞6 | `detect/Detector.py::infer` | 得分衰减 `if loop_times % life_time == 1` 写在 `for track in track_ids` 循环体内：一帧 K 个目标就衰减 K 次 | 抽到 `detect/fusion.py::begin_frame`，每帧只衰减一次 |
| 🐞7 | 同上 | 冲突消解用 `draw_candidate[old_id_index]` 回写上一帧下标：old track 不在本帧时下标失效/越界，可能清错 track 的分数 | 改为 `track_id -> 当前帧下标` 字典定位 |
| 🐞8 | 同上 | 得分全 0 的 track 也会登记 `exist_armor[label]`，抢占类别导致真正识别出编号的 track 被误判冲突 | 只在得到非 NULL 类别后登记占用 |
| 🐞9 | 同上 | `Track_value = [[0]*12]*10000`：track_id 单调递增，超过 9999 直接 `IndexError`；且 10000 个 Python 列表常驻 | 改为按需创建的 dict + 长期未出现 track 定期清理 |
| 🐞10 | 同上 | 配置里的 `stage_one_conf` 从未传给 `model_car.track()`，实际用 ultralytics 默认 conf=0.25；`stage_three_conf` 也未传（默认 0.25） | `track_infer` 显式传 `conf=stage_one_conf`、`imgsz/device/half`；stage3 传 `stage_three_conf` |
| 🐞11 | `communication/Messager.py::main_loop` | `Tools.frame_control_sleep(self.last_main_loop_time, 10)` 参数写反（函数签名是 `(fps, last_time)`），`1/时间戳≈0` 使 sleep 恒为负 → 通信线程无节流忙等，抢占 GIL 并让「连续 N 帧」类计数与帧率耦合 | 修正为 `frame_control_sleep(10, last_main_loop_time)`（10Hz 定频） |
| 🐞12 | 同上 | `hero_alert()` / 主循环直接读 `self.enemy_car_infos`，与主线程 `update_enemy_car_infos` 存在读写竞争 | 加 `self.map_lock` 取快照 |
| 🐞13 | 同上 | `update_shared_dart_target` 中 `dart_target_times[index]` 在飞镖目标位=3（预留值）时 `IndexError` | 越界值直接忽略 |
| 🐞14 | `communication/Messager.py` | 地图底图写死 `/home/nvidia/RadarWorkspace/.../map.jpg` | 改为配置 `paths.map_image`（相对项目根），缺失时回退空白图 |
| 🐞15 | `Car/Car.py::refresh` | 生命周期到期只置 `trust=False`，旧的 `field_xyz / track_id` 原样保留，下游易把陈旧坐标当当前位置 | refresh 同时清空坐标与 track_id |
| 🐞16 | `detect/Detector.py` | 无可信目标时 `detect_thread` 里 `results is not None` 分支打印日志刷屏；`save_video` 线程退出 `print("queue empty")` 死循环忙等 | 统一 logging 限流；录制改为带超时阻塞队列 |
| 🐞17 | `detect/Capture.py` | `ret_q = POINTER(c_bool)(); ret_q.contents = False` 对空指针写入（未定义行为）；每帧 SDK `GetFloatValue('Brightness')` + `print` | 删除该指针与每帧亮度查询 |
| 🐞18 | `detect_thread_test.py` | 直接调 `detect_thread` 时 `working_flag=False`，循环立即退出 | 改为 `detector.create(capture); detector.start()`，并接入 argparse |
| 🐞19 | `Lidar/Lidar.py::callback` | 逐点 Python 循环 + 两次 `np.linalg.norm` 重复计算 | `np.frombuffer` 按 point_step 结构化解析；范数只算一次；异常时回退通用接口 |
| 🐞20 | `camera_locator/coord_solver.py` | 死代码：`from global_variables import *` 模块根本不存在，导入即崩 | 删除该文件 |

## 二、性能优化

| # | 位置 | 优化 | 实测/预期 |
|---|---|---|---|
| ⚡1 | `Lidar/Converter.py` + 新增 `Lidar/geometry.py` + `pipeline/radar_pipeline.py` | 上游 main 循环每个框调用两次 `camera_to_image`（每次整帧 numpy→cupy→投影→cp.asnumpy），K 个框投影整帧 K 次并做 2K 次设备拷贝；重构为**每帧只投影一次** `project_all()`，逐框纯 NumPy 布尔掩码 `locate_target()` | CPU 同条件复现：1.2万~12万点、4~10 框，1.2×~2.4×（见 `benchmarks/bench_pointcloud.py` 实测表）；GPU 上还额外省掉 CuPy 往返拷贝 |
| ⚡2 | 同上 | 去掉主链路对 CuPy/Open3D 的强制依赖：体素降采样用 `np.unique(axis=0)+np.add.at` 向量化；DBSCAN 按规模自适应（≤256 点用 cKDTree，较大用 sklearn Cython，无依赖时回退纯 NumPy 网格哈希）；质心用 `cluster.mean` 替代 `cp.sum` Python 循环 | 与 Open3D 定位结果最大偏差 0.91cm（体素质心与边界点语义差异）；热路径不再产生每次调用数百 KB 的打印 |
| ⚡3 | `Lidar/PointCloud.py` | `PcdQueue.add` 不再每次 `np.vstack` 全量合并（10 帧 10 万点级每帧一次大拷贝），改为 dirty 标记 + 读取时合并一次 | 每次 add 省 O(N·帧数) 拷贝；连续多帧未被主循环消费时不重复合并 |
| ⚡4 | `detect/Detector.py` | 启动时预热三个模型；一/二/三阶段统一走配置 `device/half/imgsz`；空/退化 ROI 不送入模型；去掉热路径 `print`、`deepcopy` 等 | 避免首帧 8s+ 卡顿；CPU/低显存卡可跑 |
| ⚡5 | `main.py` + `pipeline` | 录制视频改为后台线程有界队列 + 丢旧帧保实时；默认关闭录制（上游默认开 4024×3036 mp4v，阻塞主循环） | 主循环节拍不被编码器拖慢 |
| ⚡6 | `Communication/Receiver` | 逐包写盘改为可选开关；接收线程空读 `sleep(0.002)` 释放 GIL | 降低 GIL 争抢与磁盘 I/O |

## 三、架构与工程化

| # | 内容 |
|---|---|
| 🧩1 | `main.py` 重写为 argparse 入口：`--mode --video --color --lidar --lidar-path --comm-off --save-video/--no-save-video --headless --max-frames`，配置集中在 `configs/*.yaml`，路径统一相对项目根，移除全部 `/home/nvidia/...` 硬编码（`main.py / Log / Messager / Capture / detect_thread_test`） |
| 🧩2 | 主循环逻辑抽离为 `pipeline/radar_pipeline.py::RadarPipeline.process_frame()`：可注入假检测器/假消息器做离线集成测试；内置轻量耗时统计（`stats`） |
| 🧩3 | 投票与冲突消解抽成 `detect/fusion.py::CategoryFusion` 纯逻辑类，零依赖、可单测 |
| 🧩4 | `Lidar/Lidar.py` 支持 `source: ros | replay | none`：无 ROS/无雷达时可回放 `.npy` 点云序列离线验证 |
| ✨5 | 场地标定结果落盘/读取：`configs/field_calib.yaml`（`Converter.save_field_calibration` / `camera_to_field_init`），之后无头启动不用每次弹窗点四点；`calibration.interactive_on_miss` 可关闭交互 |
| ✨6 | `Car/Car.py` 新增 alpha-beta 滤波器（`car.smooth`），抑制点云质心抖动；`raw_field_xyz` 保留原始观测；支持关闭（默认配置开启了平滑） |
| ✨7 | `communication/transport.py` DryRun 模式：无 USB-TTL 时记录发出帧、读取恒空，业务代码无感知 |
| ✨8 | 三阶段灰度/颜色映射逻辑集中到 `CategoryFusion`，颜色不符的灰色观测不再计入（上游靠 `label` 变量恰好一致才累加，可读性差） |
| 🧩9 | 新增 `tests/` 36 个 unittest 用例（点云几何、融合投票、协议回环与偏移、车辆生命周期/滤波、流水线集成、配置一致性）；新增 `benchmarks/bench_pointcloud.py` |
| 🧩10 | 新增 `requirements.txt`、`.gitignore`、`README.md`（战队优化版）、`NOTICE.md`、`docs/CHANGELOG.md`、`docs/项目剖析与落地方案.md`；上游 README 存档为 `docs/UPSTREAM_README.md` |

## 四、行为差异提醒（需要在真机上回归确认的点）

1. `stage_one_conf` 现在真正生效（0.1），而上游实际用 0.25 → 召回更高、误检可能变多，需在实录视频上对比 mAP/FPS。
2. `stage_three_conf=0.5` 现在真正生效（上游默认 0.25）→ 灰色识别更保守，可按实测调回 0.25。
3. 衰减改为真正的「每帧一次」后，第 2 帧不再发生整表清零（上游 `loop_times=1` 时把所有得分 `floor(/10)` 归零），投票启动更稳。
4. `car.smooth.enabled=true` 默认开启，输出坐标是滤波后的值，与上游原始坐标有亚分米级差异；对精度敏感可置 `false`。
5. `refresh()` 后坐标清空：未探测到的车辆不会再以陈旧坐标出现在 `get_map_info()`（上游会带旧坐标）。
6. 二/三阶段 ROI 输入尺寸 `imgsz_roi` 默认保持 640（与上游一致）；低算力显卡可改 320（本机 MX350 实测 179ms→58ms，但编号识别精度需重新评估）。

---

## 五、第二轮修改（v0.2.0，上传 GitHub 版本）

| # | 类型 | 改动 | 验证 |
|---|---|---|---|
| 1 | 打包 | **移除内置 `ultralytics/` 魔改 fork（271 文件/6.7MB，含 wheel/png 二进制）**，改为 PyPI 官方 `ultralytics==8.1.9`（`requirements.txt`、`pyproject.toml`）；三份权重加载与推理改由官方包完成 | 官方包加载三个模型成功（任务/类别名一致）；38 测试通过；`scripts/run_smoke_test.py` PASS；`scripts/bench_detector.py` 在 MX350 正常出数 |
| 2 | 打包 | 不再分发上游 `asset/` 演示媒体（84MB）与 `camera_locator/0.jpg` 示例图；不再分发 `weights/*.pt`（70MB）二进制，改为新增 **`scripts/download_weights.py`**：从上游 raw 地址下载 + SHA256 校验 + 进度条 + 镜像/代理支持 + `--check/--force` | 实测在临时目录从上游完整下载 3 个权重，SHA256 全部 `[PASS]`；本地 `--check` 三个 `[OK]` |
| 3 | 功能 | 新增 **`scripts/run_smoke_test.py`** 端到端冒烟（合成视频 → 无硬件启动 main.py → 校验退出码/模型预热/DryRun/主循环/优雅退出） | `Smoke result: PASS (elapsed 17.6s)`，5 项检查全过 |
| 4 | 功能 | 新增 **`scripts/bench_detector.py`**（三阶段微基准，device/rois/imgsz/half 可配）；新增 **`scripts/rosbag_to_npy.py`**（ROS1 bag 的 PointCloud2 → `.npy`，配合 `lidar.source=replay` 离线回放） | bench 脚本在 MX350 出数（见测试报告）；rosbag 脚本 `py_compile` 通过（需真 ROS 环境运行） |
| 5 | 算法健壮性 | `Car._AlphaBeta` 新增**跳变门控**（`car.smooth.max_jump_m=3.0`：相邻帧位置突跳超阈值则判定误匹配/track_id 切换并重置滤波器，计数 `jump_resets`）；新增**速度估计输出** `CarList.get_velocity(car_id)` / `get_jump_resets(car_id)` | 新增 `tests/test_car.py::test_velocity_estimate`（1m/s 匀速估计误差 <0.15m/s）与 `test_jump_gate_resets_filter`，共 38 用例全过 |
| 6 | 打包 | 新增 `pyproject.toml`（`pip install -e .` 可安装、`zhuxi-radar` 控制台入口、dev/train 可选依赖）、`LICENSE`（AGPL-3.0 全文）、`.github/workflows/ci.yml`（Ubuntu + Python 3.10/3.11：compileall + unittest，无需 GPU/torch） | 本地 `.venv` 执行 `pip install -e . --no-deps --no-build-isolation` 成功，版本 `zhuxi-radar 0.2.0`；`compileall` 退出码 0 |
| 7 | 文档 | 新增 `docs/测试报告.md`（环境、单测/冒烟/权重/点云/检测基准实测输出、CI 说明、已知限制）；重写 `README.md`、`NOTICE.md`；`benchmarks/bench_pointcloud.py` 静默上游 Open3D Debug 刷屏 | — |
| 8 | 仓库 | 重新建立干净 git 历史（仅文本文件，约 625KB/84 文件），仓库命名 `2024-zhuxi-radar-test`（GitHub：`GenTiCc/2024-zhuxi-radar-test`），README/NOTICE 显著位置标注来源于 `HUSTLYRM/Hust-Radar-2024` | 见 GitHub 仓库 |

---

## 六、第三轮修订（v0.2.1，项目定位校正与复现闭环）

| # | 类型 | 改动 | 验证 |
|---|---|---|---|
| 1 | 文档定位 | 全仓库（README/NOTICE/文档/注释/`pyproject.toml`）把项目定位从"个人重构版"统一更正为：**2024 赛季 RoboMaster 战队雷达站项目（实际应用于战队 2024 赛季雷达工程）的可复现与优化版本**；修改引用来源统一标注为原开源项目 `HUSTLYRM/Hust-Radar-2024` | `grep` 核查无残留"个人学习/求职/非官方"等表述 |
| 2 | 复现保障 | 新增 **`docs/复现指南.md`**：干净环境从零复现步骤、每一步预期输出、权重 SHA256 核对、38 项单测/冒烟/编译/可安装性验收清单、常见问题排查（代理、CUDA、权重、无硬件、回放）、真机部署检查项；README 顶部加"快速复现"入口 | 指南中所有命令在本地 `.venv` 实测通过 |
| 3 | 版本 | `pyproject.toml` 版本升至 `0.2.1`，`main.py --help` 描述与 `configs/main_config.yaml` 注释同步为战队优化版 | `pip install -e . --no-deps --no-build-isolation` 后 `pip show` 为 0.2.1；`compileall` 退出码 0 |
| 4 | 回归 | 文案与版本变更后重跑 38 项单测与无硬件冒烟，确认功能无回归，随后提交并推送 GitHub | `Ran 38 tests OK`；`Smoke result: PASS`；GitHub Actions 通过 |