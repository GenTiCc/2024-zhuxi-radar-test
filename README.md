<div align="center">

# 2024-zhuxi-radar-test

**2024 赛季 RoboMaster 战队雷达站：三阶段视觉检测 + 点云定位 + 裁判系统通信**

[![CI](https://github.com/GenTiCc/2024-zhuxi-radar-test/actions/workflows/ci.yml/badge.svg)](https://github.com/GenTiCc/2024-zhuxi-radar-test/actions/workflows/ci.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-lightgrey.svg)

</div>

> **来源声明（重要）**：本项目源自 2024 赛季 RoboMaster 战队雷达站工程，基于开源项目 [`HUSTLYRM/Hust-Radar-2024`](https://github.com/HUSTLYRM/Hust-Radar-2024)（基线 commit `8e6a832`）进行复现、修正与优化，**修改引用来源为原开源项目 `HUSTLYRM/Hust-Radar-2024`**。遵循上游 **AGPL-3.0** 许可，原作者与版权归属见 [`NOTICE.md`](NOTICE.md) 与 [`LICENSE`](LICENSE)；原项目说明存档于 [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md)。本仓库面向战队 2024 赛季的硬件条件（工业相机 + Livox 激光雷达 + 裁判系统串口 + 低算力独显）确保可复现运行，并加入我们在调车与实测过程中总结的修改和性能优化；不代表上游官方版本。

> **快速复现**：完整步骤与预期输出见 [`docs/复现指南.md`](docs/复现指南.md)。最短路径：`pip install -r requirements.txt` → `python scripts/download_weights.py` → `python -m unittest discover -s tests`（38 passed）→ `python scripts/run_smoke_test.py`（PASS）。

---

## 目录

- [一、与原项目的关系](#一与原项目的关系)
- [二、修改内容](#二修改内容)
- [三、测试效果](#三测试效果)
- [四、环境与安装](#四环境与安装)
- [五、使用方法](#五使用方法)
- [六、配置说明](#六配置说明)
- [七、项目结构](#七项目结构)
- [八、已知限制](#八已知限制)
- [九、许可与致谢](#九许可与致谢)
- [十、复现与验收清单](docs/复现指南.md)

---

## 一、与原项目的关系

| 项 | 原项目 | 本仓库 `2024-zhuxi-radar-test` |
|---|---|---|
| 地址 | `https://github.com/HUSTLYRM/Hust-Radar-2024` | `https://github.com/GenTiCc/2024-zhuxi-radar-test` |
| 定位 | 战队 2024 赛季雷达站原始工程（强依赖 Windows + 海康 SDK + Livox ROS + CuPy + Open3D + 内置 Ultralytics fork） | 基于原项目、面向同硬件条件的**可复现运行与战队优化版本**：保留 2024 赛季实装方案，补齐离线验证、测试、回放与性能优化 |
| 许可证 | 上游无 LICENSE 文件；内置 Ultralytics fork 为 AGPL-3.0 | 整体按 **AGPL-3.0** 发布（新增 `LICENSE` 全文），并保留完整来源标注（`NOTICE.md`） |
| 代码来源 | — | 沿用 2024 赛季雷达站架构：三阶段视觉检测流程、裁判系统协议定义、相机-雷达标定参数、消息队列/UI 工具骨架；在此基础上重写主链路编排、点云定位热点、车辆管理与串口传输，并建立测试与基准体系 |
| 权重与媒体 | 仓库内直接放 `weights/*.pt`（~70MB）与 `asset/`（~84MB） | **不再分发任何二进制**：权重用 `scripts/download_weights.py` 从上游下载并校验 SHA256；演示媒体不包含 |
| 第三方 `ultralytics` | 仓库内置魔改 fork（271 文件 6.7MB） | 移除 fork，改用 PyPI 官方 `ultralytics==8.1.9`（实测兼容三份权重） |

> **修改引用来源**：本仓库相对原项目的所有修改均基于 `HUSTLYRM/Hust-Radar-2024@8e6a832`，逐条记录见 [`docs/CHANGELOG.md`](docs/CHANGELOG.md)；原项目作者与战队贡献归原作者所有。

---

## 二、修改内容

完整清单（含 20 项缺陷修复、复现验证与三轮优化）见 [`docs/CHANGELOG.md`](docs/CHANGELOG.md)，逐项的问题定位与代码级解释见 [`docs/项目剖析与落地方案.md`](docs/项目剖析与落地方案.md)。这里列出核心改动：

### 1. 缺陷修复（20 项，节选）

- **裁判系统协议**：修正红蓝双方敌方血量读取偏移错误（红方少读 2 字节、蓝方错位）、CRC 校验失败帧仍被解析、易伤请求/飞镖目标帧解包长度、哨兵视野与区域状态映射、`0x0001` 状态位判定。
- **车辆管理**：修复平滑更新循环内缩进错误导致 α-β 滤波每帧被执行多次、旧 `track_id` 信息泄漏、平票时颜色随机、历史颜色表无限增长、超大 `track_id` 越界、仅"可信"车辆才进小地图。
- **通信线程**：修复 `time.sleep` 参数写反导致的忙等、接收缓冲区半包拼接、超时未重连、线程停止死锁。
- **视觉/定位**：修复空检测框投影崩溃、除零、重复投影、点云过滤无边界、相机取图空指针写、逐帧亮度打印刷屏、窗口无法退出等。

### 2. 架构重构（首轮 v0.1.0）

- **手写主循环**替代上游在 `main.py` 里堆叠的多线程乱飞结构：`pipeline/` 串起「取图 → 三阶段检测 → 点云定位 → 车辆平滑 → 小地图绘制 → 串口上报」，单一数据流、可单测。
- **点云定位热点重构**：上游每检测框一次 `project_points → crop → voxel_down_sample → remove_statistical_outlier → cluster_dbscan` 且 CuPy↔NumPy 来回拷贝；重构后**整帧只投影一次**，每框只对框内点做 DBSCAN，默认使用纯 NumPy + `scipy.spatial.cKDTree` + 网格哈希聚类（三后端可切换，单测保证结果一致），**主链路不再依赖 CuPy、Open3D、ROS**（仅在基准脚本里用 Open3D 做对照）。
- **可插拔数据源**：相机/视频文件（`runtime.mode=video|camera`）、雷达 `ros | replay | none`、串口失败自动降级 `DryRun`，无硬件也能完整跑通主循环并出可视化结果。
- **配置中心化**：`configs/main_config.yaml` 统一管理路径、标定、推理设备、ROI 尺寸、平滑门限、串口、日志；`--headless / --comm-off / --lidar none / --no-debug / --max-frames` 等 CLI 覆盖，便于 CI 与无头调试。
- **日志与工程化**：统一 `logging`（文件 + 控制台，`runtime.log_level`），`paths` 相对项目根自动解析，`tests/` 38 个用例，`benchmarks/` 基准脚本。

### 3. 第二轮修改（v0.2.0，上传 GitHub 版本）

| 改动 | 说明 |
|---|---|
| 移除内置 `ultralytics/` fork | 改用 PyPI 官方 `ultralytics==8.1.9`；官方包实测可加载 `stage_one/two/three.pt` 并完成 `track`、ROI `predict`、`warmup` |
| 移除二进制与演示媒体 | `weights/*.pt`、`asset/`、`camera_locator/0.jpg` 不再入库；新增 `scripts/download_weights.py`（下载 + SHA256 校验 + 进度条 + 代理/镜像） |
| 新增 `scripts/run_smoke_test.py` | 生成合成视频 → 无硬件启动 `main.py` → 校验退出码/模型加载/DryRun/进入主循环/优雅退出 5 项检查 |
| 新增 `scripts/bench_detector.py` | 三阶段视觉链路微基准（stage1 track 耗时、6 ROI 两阶段耗时、显存占用） |
| 新增 `scripts/rosbag_to_npy.py` | 将 ROS1 bag 的 `PointCloud2` 转为 `.npy`（x,y,z），配合 `lidar.source=replay` 离线回放真实点云 |
| 车辆跟踪增强 | `Car._AlphaBeta` 增加**跳变门控** `car.smooth.max_jump_m`（默认 3.0m，突跳判定为误匹配并重置滤波器，`get_jump_resets` 可观测）；新增**速度估计输出** `CarList.get_velocity(car_id)`；配套 2 个新单测（共 38 个用例） |
| 打包完善 | 新增 `pyproject.toml`（`pip install -e .`、控制台入口 `zhuxi-radar`、可选依赖 `dev/train`）、`LICENSE`（AGPL-3.0）、`.github/workflows/ci.yml` |
| 文档与清理 | 重写本 README、`NOTICE.md`，新增 `docs/测试报告.md`；修正报告中过时的 fork/目录表述；`benchmarks/bench_pointcloud.py` 缺 open3d 时跳过、跑通时不再被上游 Debug 日志刷屏 |

### 4. 第三轮修订（v0.2.1：明确项目定位与复现闭环）

- 修正项目定位表述：本仓库是 **2024 赛季战队实际使用的 RoboMaster 雷达站项目的可复现与优化版本**（不是"个人作品/个人学习项目"）；来源声明统一为 **修改引用来源为原开源项目 `HUSTLYRM/Hust-Radar-2024`**。
- 新增 [`docs/复现指南.md`](docs/复现指南.md)：从干净克隆开始的完整复现步骤、每一步预期输出、常见问题排查（代理、PyTorch/CUDA、权重下载、无硬件调试、回放点云）与验收清单。
- 同步更新 `NOTICE.md`、`pyproject.toml`（版本 `0.2.1`）、代码注释与配置注释；重新运行测试与冒烟后推送 GitHub。

---

## 三、测试效果

> 本机：Intel i7-10510U + NVIDIA MX350 2GB + 16GB，Windows，Python 3.11，torch 2.5.1+cu118，**官方 ultralytics 8.1.9**。所有数字可复现，完整原始输出与限制说明见 [`docs/测试报告.md`](docs/测试报告.md)。

| 测试项 | 命令 | 结果 |
|---|---|---|
| 单元/集成测试 | `python -m unittest discover -s tests` | **38 tests OK**（约 1.0s），覆盖投影/聚类/融合/协议/车辆/端到端合成流水线 |
| 端到端冒烟（无硬件） | `python scripts/run_smoke_test.py` | **PASS**（17.6s，含三模型预热） |
| 权重下载与校验 | `python scripts/download_weights.py --check` / 实下载 | 3 个文件 SHA256 全部通过 |
| 语法检查 | `python -m compileall -q .` | 退出码 0 |
| 可安装性 | `pip install -e . --no-deps --no-build-isolation` | 成功，版本 `zhuxi-radar 0.2.1` |
| CI | GitHub Actions | Ubuntu + Python 3.10/3.11 跑 compileall + unittest（不依赖 GPU/torch） |

**视觉链路推理耗时（MX350 2GB，官方 ultralytics 8.1.9，`scripts/bench_detector.py`）**

| 阶段 | 输入 | 中位耗时 |
|---|---|---|
| stage1 `model.track` | 整图 4024×3036 → 640，FP16 | 34.4 ms（≈29 fps） |
| stage2+stage3 `predict` × 6 ROI | ROI → 640，FP16 | 208.3 ms（FP32：268.9 ms） |
| stage2+stage3 `predict` × 6 ROI | ROI → 320，FP16 | 81.4 ms（FP32：81.0 ms） |
| 显存 | — | allocated 51.7 MB / reserved 142.6 MB / 总 2147 MB |

**点云定位耗时（本机 CPU，重构 vs 上游 Open3D 路径，`benchmarks/bench_pointcloud.py`）**

| 场景（点数 / 目标框数） | 上游 ms | 重构 ms | 加速比 | 定位最大偏差 |
|---|---|---|---|---|
| 15k / 4 | 1.72 | 2.81 | 0.6× | 0.91 cm |
| 30k / 6 | 6.26 | 5.78 | 1.1× | 0.91 cm |
| 50k / 8 | 16.60 | 10.56 | 1.6× | 0.91 cm |
| 80k / 8 | 25.53 | 13.96 | 1.8× | 0.91 cm |
| 120k / 10 | 46.51 | 21.64 | 2.1× | 0.91 cm |

**诚实结论**：点云重构在 ≤3 万点的小场景与上游持平或略慢（固定开销占比高），**5 万点起优势显现，12 万点 2.1×**，且省掉每帧 Open3D 日志刷屏；定位结果与上游最大偏差 0.91cm（小于上游自报 ±2cm 误差带）。视觉链路的精度（mAP / 编号正确率）因无标注数据集**未评估**，本仓库只保证功能正确性与时延显著优化；在 2060 6GB / 4090D 上 ROI 两阶段会进一步大幅缩短。**未在真机（海康相机 / Livox / 串口 / ROS）上实测的项见第八节。**

---

## 四、环境与安装

### 1. 前置要求

- Python **3.10 ~ 3.11**（已在 3.11 验证），Windows 10/11 或 Linux
- CUDA GPU（可选；无 GPU 会退回 CPU，仅用于调试）；推理建议 NVIDIA 驱动 + 与 torch 匹配的 CUDA
- GPU 安装 PyTorch（示例）：`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118`

### 2. 安装步骤

```powershell
git clone https://github.com/GenTiCc/2024-zhuxi-radar-test.git
cd 2024-zhuxi-radar-test

python -m venv .venv
# Windows: .venv\Scripts\activate      Linux: source .venv/bin/activate
pip install -r requirements.txt        # torch 请按 CUDA 版本单独装见上
pip install -e .                       # 可选：安装为包，获得 zhuxi-radar 入口
```

`requirements.txt` 为运行必需的轻量依赖（含 `ultralytics==8.1.9`）；`open3d` 仅基准对照用、`timm/efficientnet_pytorch` 仅训练脚本用，已注释为可选：

```powershell
pip install open3d                     # 仅 benchmark 需要
```

### 3. 下载权重（必做，仓库不含 .pt）

```powershell
python scripts/download_weights.py            # 下载到 weights/ 并校验 SHA256
python scripts/download_weights.py --check    # 只校验本地
python scripts/download_weights.py --force    # 强制重下
```

| 文件 | 用途 | SHA256 |
|---|---|---|
| `stage_one.pt` | 整图车辆检测（YOLOv8n，1 类 car） | `cd6d7acf21594a0553fbde0bf1348b682948e2f253fd198be504bf345156b556` |
| `stage_two.pt` | ROI 颜色/编号区域检测（12 类 B1..B7 / R1..R7） | `45c45c25885ceec375ceebeac04c52e08372e145e2015dde7b5373570ce393ed` |
| `stage_three.pt` | 数字识别（6 类 0..5） | `c608568a02d20fb2b7fd3d8e7516ef15a84966a2916fe866a552a1d9f954be50` |

网络需要代理时设置环境变量 `HTTPS_PROXY=http://127.0.0.1:7897` 或 `--mirror`；脚本从上游仓库 raw 地址获取权重，版权归上游所有。

---

## 五、使用方法

### 1. 先跑一遍自检（不需要相机/雷达/串口）

```powershell
python -m unittest discover -s tests -v
python scripts/run_smoke_test.py
```

### 2. 无硬件离线调试（视频 + 无点云 + DryRun 串口）

```powershell
python main.py --comm-off --lidar none --headless --no-debug --max-frames 100
# 或安装后：
zhuxi-radar --comm-off --lidar none --headless --max-frames 100
```

把 `configs/main_config.yaml` 中 `runtime.video_path` 指向你自己的 RoboMaster 比赛录像（或任意视频；也可用 `--video 路径` 临时覆盖），`runtime.mode: video`。无场地标定文件时自动进入「仅检测」模式并给出 WARNING；有显示环境可去掉 `--headless` 实时看检测窗口，按 `q` 退出。

### 3. 离线回放真实点云

```powershell
pip install rosbags                          # 或任意能读 .bag 的环境
python scripts/rosbag_to_npy.py --bag your.bag --topic /livox/lidar --out data/frame.npy
# 然后在 configs/main_config.yaml：
#   lidar.source: "replay"
#   lidar.replay_path: "data/frame.npy"
#   lidar.replay_fps: 10
python main.py --comm-off --headless
```

`.npy` 为 `float32 (N,3)` 的 x,y,z 点云（米）。没有 ROS 也可直接由 Livox SDK 导出的点云拼出同格式文件。

### 4. 真机运行（需要硬件）

1. 将 `runtime.mode` 改为 `camera`，填好 `camera.ip / port / user / password` 并安装海康 MVS SDK（代码通过其 Python 接口取图）。
2. LSDK 安装并配置 Livox ROS 驱动（文件见上游 `Lidar/` 目录），`lidar.source: ros`。
3. `communication.enabled: true`，`communication.port: auto`（或显式 `COM3` / `/dev/ttyUSB0`），串口打开失败自动退化 DryRun，日志会提示。
4. 相机-雷达外参与雷达-场地四点标定：`configs/converter_config.yaml` 给出上游默认标定数据；场地四点标定交互后会保存到 `configs/field_calib.yaml`（已在 `.gitignore`，不会误提交）。
5. 跑主程序：`python main.py`。

> 本机没有相机/雷达/串口，第四步及 `lidar.source=ros`、`runtime.mode=camera` 的真实数据链路都**没有真机验证**，首次上真机请先在白天、静止场景使用 `--no-debug --max-frames 20` 小步验证。

### 5. 查看本地测试报告

- [`docs/项目剖析与落地方案.md`](docs/项目剖析与落地方案.md)：原项目逐模块剖析 → 同硬件落地方案 → 本轮改造说明
- [`docs/测试报告.md`](docs/测试报告.md)：单测/冒烟/权重/视觉基准/点云基准/已知限制
- [`docs/CHANGELOG.md`](docs/CHANGELOG.md)：全部修改记录

---

## 六、配置说明

主要配置文件 `configs/main_config.yaml`（其余：`detector_config.yaml` 类别/置信度/模型路径，`bytetrack.yaml` 追踪参数，`converter_config.yaml` 相机-雷达-场地标定，`bin_cam_config.yaml` 相机参数）。常用项：

| 配置 | 取值 | 含义 |
|---|---|---|
| `runtime.mode` | `video` / `camera` | 输入源：本地录像 / 海康相机 |
| `runtime.show_window` | `true/false` | 是否弹窗显示（无显示环境配合 `--headless`） |
| `runtime.log_level` | `INFO` / `DEBUG` | 日志级别 |
| `paths.map_image` | 相对项目根 | 小地图底图路径 |
| `paths.field_calib` | yaml | 场地四点标定存档 |
| `calibration.interactive_on_miss` | `true/false` | 缺标定存档时是否允许弹窗手选 |
| `car.smooth.enabled / alpha / beta / max_dt` | 默认 `true, 0.65, 0.25, 0.5` | α-β 位置滤波 |
| `car.smooth.max_jump_m` | 默认 `3.0` | **新增** 跳变门控：相邻帧位置突跳超过该距离（米）则判定误匹配，重置滤波器（`get_jump_resets` 计数）；设很大可关闭 |
| `lidar.source` | `ros` / `replay` / `none` | 点云来源 |
| `lidar.replay_path / replay_fps` | 路径 / 整数 | `replay` 模式 `.npy` 文件与回放帧率 |
| `communication.enabled` | `true/false` | `false` 强制使用 DryRun（不真正开串口） |
| `communication.port` | `auto` / `COM3` / `/dev/ttyUSB0` | 串口 |
| `communication.verbose_rx` | `false` | 是否逐包打印收到帧 |
| `params.device / half / warmup` | `0` / `true` / `true` | 推理设备、FP16（不支持时自动退回 FP32）、启动预热 |
| `params.imgsz_stage_one / imgsz_roi` | 默认 `640 / 640` | 一阶段整图与 ROI 阶段输入尺寸；低算力显卡可把 `imgsz_roi` 改 320（MX350 实测 208→81ms，但编号识别精度需用真实录像回归） |
| `params.enable_gray` | `true` | 是否启用三阶段灰色识别 |

CLI 覆盖参数：`python main.py --help`（`--mode {video,camera}`、`--video 路径`、`--config-dir 目录`、`--color {Red,Blue}`、`--lidar {ros,replay,none}`、`--lidar-path 路径`、`--comm-off`、`--save-video/--no-save-video`、`--headless`、`--debug/--no-debug`、`--max-frames N`）。

---

## 七、项目结构

```
2024-zhuxi-radar-test/
├── main.py                    # 程序入口（单线程主循环 + 可插拔数据源）
├── pipeline/                  # 主链路编排（取图→检测→融合→定位→绘制→上报）、配置加载、标注绘制
├── detect/                    # 三阶段视觉：海康取图封装、阶段一/二/三推理与追踪、ROI 裁剪
├── Lidar/                     # 点云读取（Livox ROS 回调 / replay / none）与坐标投影
├── Car/                       # 车辆管理、α-β 滤波、跳变门控、速度估计
├── communication/             # 裁判系统帧拼接/解析、串口传输（PySerial + DryRun）
├── Tools/                     # 几何/聚类/融合/小地图/消息队列/标定工具（纯 NumPy 可单测）
├── configs/                   # 主配置、检测器、追踪、标定 YAML
├── scripts/                   # download_weights / run_smoke_test / bench_detector / rosbag_to_npy
├── tests/                     # 38 个单元与集成测试
├── benchmarks/                # bench_pointcloud（重构 vs 上游 Open3D 对照）
├── docs/                      # 项目剖析与落地方案、测试报告、CHANGELOG、上游 README 存档
├── .github/workflows/ci.yml   # GitHub Actions：compileall + unittest
├── NOTICE.md / LICENSE        # 来源声明 / AGPL-3.0 全文
├── pyproject.toml             # 可安装包（zhuxi-radar 0.2.1）
└── requirements.txt
```

仓库不含 `weights/*.pt`、`asset/`、`ultralytics/`、`logfile/`、`runs/` 等二进制或运行产物（见 `.gitignore`）。

---

## 八、已知限制

- **硬件相关代码未真机验证**：海康相机取图、Livox ROS 回调、真实 USB-TTL 串口时序、真实赛场标定精度——本机没有这些硬件，只做了协议回环单测、DryRun 与合成数据/离线回放验证。
- **`rosbag_to_npy.py`** 仅通过语法检查，需在 ROS1 环境实测。
- **`benchmarks/bench_pointcloud.py`** 需要 `open3d` 才可运行对照；上游路径中 CuPy GPU 矩阵乘用 NumPy 等价替代（因此对比偏保守/CPU 视角）。
- **视觉精度未评估**：没有带标注的 RoboMaster 录像数据集，无法给出 mAP / 编号正确率；`imgsz_roi=320` 等提速选项务必在真实数据上回归精度。
- 权重下载依赖上游 raw 地址，若上游改名/删除需手动放置三份 `.pt` 到 `weights/`（脚本 `--check` 仍可校验）。
- **战队 2024 赛季实装说明**：本仓库完整保留 2024 赛季雷达站的三阶段检测、相机-雷达联合定位、裁判系统上报链路，并在不改动硬件方案的前提下补齐了可复现运行所需的依赖锁定、权重校验、离线回放、测试与 CI。

---

## 九、许可与致谢

- **原项目**：`HUSTLYRM/Hust-Radar-2024`（RoboMaster 雷达站完整工程）——感谢原作者及战队开源。
- **本仓库**：由 **Li Jinyang（GitHub [@GenTiCc](https://github.com/GenTiCc)）** 在 2024 赛季战队雷达站版本与原作者工作基础上，完成复现验证、缺陷修复与性能优化，按 **GNU AGPL-3.0** 许可发布，见 [`LICENSE`](LICENSE) 与 [`NOTICE.md`](NOTICE.md)。
- **第三方组件**：Ultralytics YOLOv8（PyPI `ultralytics==8.1.9`，AGPL-3.0）、PyTorch、NumPy、OpenCV、SciPy、scikit-learn、ruamel.yaml、PySerial、Shapely、Open3D（仅基准）等，各自遵循其原许可；海康 MVS SDK 仅运行时依赖，不随仓库分发。
- 引用或复用本仓库时，请注明修改引用来源为原开源项目 `HUSTLYRM/Hust-Radar-2024` 及本仓库地址。