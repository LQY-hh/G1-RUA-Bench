# G1-RUA-Bench

**Unitree G1 · MuJoCo · SONIC · 端侧 RUA 与 Harness 评测**

在 MuJoCo 里让宇树 G1 从两团纸中选出目标，夹起后移到桶口释放。可以拖走纸团、模拟闭爪丢指令和提起滑落，观察模型如何重新选物，也可以逐周期查看驱动给定、实际出力与关节运动方向。

[实验结论](reports/README.md) · [完整数据表](reports/tables.md) · [评测协议](docs/protocol.md) · [安装与迁移](docs/setup.md) · [窗口操作](docs/studio.md) · [本地接口](docs/rua.md)

![MuJoCo 实验台，Qwen3-VL 决定桌面移位，右侧显示左臂驱动](docs/studio.png)

## 本轮结果

400 个配对回合中，主实验每组有 16 次操作和 4 次停手。Qwen3-VL 完成 14/16，误投 2 次。规则策略完成 12/16，误投 0 次。两组在明确颜色的抓偏与滑落测试里都恢复了 8/8。完整数据、分母与不确定性见[实验报告](reports/README.md)。

## 快速开始

Linux x86-64，建议 Ubuntu 22.04、CPython 3.10 和可用的 EGL。首次安装需联网下载公开依赖和权重，运行时完全离线。已有本地环境可直接启动。

```bash
./scripts/setup.sh base
./run check
./start.sh rgb --seed 403
```

按 **Enter** 开始。**T** 选择入桶、提起保持、提起放回或桌面移位，**M** 切换本地策略。空格暂停，句点单步，左键拖动纸团，**F12** 停手，**R** 复位。按 **J** 切换关节箭头，点击下方面板查看各部位的执行器。

```bash
./scripts/setup.sh qwen
./start.sh qwen --disturbance slip
./start.sh qwen --task shift --color white
```

模型可选 `qwen`、`internvl`、`smolvlm`，辅助策略有 `qwen-rgb`、`internvl-rgb` 和 `hybrid`，无模型对照使用 `rgb` 或 `rules`。不带参数的 `./start.sh` 默认启动 Qwen、skill 粒度、401 号布局。实时窗口按目标颜色使用 RGB，旧离屏 `rua --policy rgb` 保留固定选白基线。

## 复现实验

```bash
./scripts/setup.sh all
./run python -m unittest discover -s tests -v
./run python src/ablation.py --workers 4
./run python scripts/report.py --out tmp/ablation/report
```

完整设计共 400 回合。工作进程数可设 1 至 4，默认 2。中断后保留已完成回合，使用相同参数继续。只核对随附数据时，基础环境即可运行 `./run python scripts/report.py --input reports --out tmp/recheck`。详细条件与指标见[评测协议](docs/protocol.md)。

## 系统边界

头部相机提供 RGB，模型返回候选编号、工具动作或停手。Harness 维护目标和重试预算，规划器生成左夹爪轨迹。SONIC 以 50 Hz 运行，MuJoCo 以 500 Hz 积分。站立时 29 个本体关节跟踪 SONIC，操作时左臂 7 关节切换到 IK/PD，其他 22 关节跟踪 SONIC，另有 4 个夹爪执行器。模型直接驱动的关节数为零。

任务限于站立可达的高台和简化夹爪。纸团是带不规则外观的刚体，入桶采用移至桶口再松爪。仅供仿真研究。实时窗口在模型推理时推进物理，离屏实验冻结物理，因此两种模式的成绩不能直接混用。

## 目录

| 位置 | 用途 |
| --- | --- |
| `src/scene.py`、`control.py`、`sonic.py` | URDF 转换、接触、控制和动力学 |
| `src/rua_policy.py`、`harness.py`、`recovery.py` | 模型、指令、动作与失败恢复 |
| `src/live_rua.py`、`studio_ui.py`、`drive_monitor.py` | 实时窗口、交互与遥测 |
| `src/ablation.py`、`scripts/`、`tests/` | 实验矩阵、安装、报告、打包及回归测试 |
| `assets/` | G1 描述、网格、许可、校验清单及按需下载的权重 |
| `docs/`、`reports/` | 使用文档、实验报告及可复算数据 |
| `.runtime/`、`.deps/`、`tmp/`、`dist/` | 本地运行环境、生成物、历史试验与发布包，均不纳入源码 |

在项目根目录用 `./run python scripts/package.py` 生成本地发布包。组件许可与项目授权状态见 [NOTICE](NOTICE.md)。

## 许可

本项目自编代码、文档与实验报告采用 [MIT License](LICENSE)（Copyright (c) 2026 LQY-hh）。第三方组件及其资产遵循各自上游条款，详见 [NOTICE](NOTICE.md)。
