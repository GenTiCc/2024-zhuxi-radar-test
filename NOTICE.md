# NOTICE —— 来源、修改声明与许可

## 本仓库

- 仓库名：`2024-zhuxi-radar-test`
- 地址：<https://github.com/GenTiCc/2024-zhuxi-radar-test>
- 定位：2024 赛季 RoboMaster 战队雷达站项目（实际应用于战队 2024 赛季雷达工程）的**可复现与优化版本**。在不改变原硬件方案的前提下，由战队成员补齐依赖、修正缺陷、补充测试与基准，并加入基于我们实车/调车理解所做的修改与优化。

## 修改引用来源（原开源项目）

本项目的算法方案、协议定义、配置结构、预训练权重与原始代码来自以下开源项目，**特此声明并致谢**：

- **原项目名称**：Hust-Radar-2024（华中科技大学 HUSTLYRM 战队）
- **原仓库地址**：<https://github.com/HUSTLYRM/Hust-Radar-2024>
- **引用基线提交**：`8e6a832`（`update readme`，2026-11-27）
- **沿用内容**：三阶段视觉检测与投票思路、LiDAR→相机→赛场坐标变换与四点标定方案、点云体素/DBSCAN 定位流程、车辆状态与预警决策逻辑、裁判系统自定义控制器收发协议（含 CRC 查表）、`configs/` 参数与 `weights/stage_*.pt` 权重来源、海康相机 SDK 封装（`camera/`、`stereo_camera/`）。
- **上游原始 README** 存档：[`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md)（其中的图片来自上游 `asset/`，本仓库不再分发）。

## 相对原项目的修改

逐条修改记录见 [`docs/CHANGELOG.md`](docs/CHANGELOG.md)，系统性分析与复现步骤见 [`docs/项目剖析与落地方案.md`](docs/项目剖析与落地方案.md)、[`docs/复现指南.md`](docs/复现指南.md)、[`docs/测试报告.md`](docs/测试报告.md)。概要：

1. **复现保障**：锁定依赖（含官方 `ultralytics==8.1.9`）、权重下载与 SHA256 校验脚本、无硬件合成视频冒烟脚本、38 项单元/集成测试、GitHub Actions CI、Windows/Linux 离线回放与 DryRun 串口。
2. **缺陷修复（20 项）**：裁判系统红蓝方血量偏移错误、CRC 校验失败帧未丢弃、投票衰减每帧多次执行、旧 track 信息泄漏、配置置信度未生效、通信线程 `sleep` 参数写反忙等、串口硬编码等。
3. **基于战队理解的优化**：点云定位热点路径重构（整帧一次投影 + 纯 NumPy 体素/DBSCAN，不再强依赖 CuPy/Open3D/ROS，12 万点/10 框实测提速 2.1×，定位偏差 ≤1cm）；车辆 α-β 平滑增加跳变门控与速度估计；场地四点标定落盘；主链路改为单线程可测流水线。
4. **打包整理**：移除内置 Ultralytics fork 与二进制媒体/权重，补齐 `pyproject.toml`、`LICENSE`（AGPL-3.0）、`scripts/`、`benchmarks/`、`.github/workflows/ci.yml` 与完整中文文档。

## 第三方组件与许可

- 本仓库**不再内置**上游拷贝的 `ultralytics/` 魔改目录，改为通过 `requirements.txt` / `pyproject.toml` 安装官方 **Ultralytics 8.1.9**（PyPI）。Ultralytics 采用 **AGPL-3.0** 许可，使用、修改、分发时须遵守其条款；本仓库整体以 **AGPL-3.0** 发布，见 [`LICENSE`](LICENSE)。
- 预训练权重 `weights/stage_*.pt` 来自上游仓库，本仓库**不直接分发二进制权重**，而是通过 `scripts/download_weights.py` 从上游原始地址下载并做 SHA256 校验；权重版权/使用条件以上游仓库为准。
- 海康 MVS SDK 的 Python 示例与 `MvImport` 封装（`camera/`、`stereo_camera/`）版权归杭州海康机器人股份有限公司所有，仅作接口适配保留。
- 上游仓库根目录未附带 LICENSE 文件；本项目对上游代码的复用与再分发以注明来源、保留声明为前提，如用于商业用途请自行联系上游作者确认授权。

## 维护者

2024 赛季战队雷达项目成员：Li Jinyang（GitHub: [@GenTiCc](https://github.com/GenTiCc)）