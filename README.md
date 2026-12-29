# SpecFerry

[RK1828 实验导航](docs/rk1828/README.md) · [日常命令](docs/cli/workflows.md) · [命令参考](docs/cli/reference.md) · [待办](TODO.md)

## 项目概览

SpecFerry 研究资源受限设备上的大模型推理，现支持单模型自回归。推测执行还需要草稿模型提出候选、大模型验证并处理拒绝。

| 平台 | 已验证范围 | 运行方式 |
|---|---|---|
| [NP101](docs/np101-status.md) | OPT-350M、Qwen3.5-0.8B 的指定配置 | 板载 NPU 和可运行 Linux 的 RISC-V CPU。EP 由 x86 Linux 主机经 PCIe 控制，SoC 在板上独立执行 |
| [RK3588 与 RK1828](docs/rk1828/models/model-portfolio.md#coverage) | 单卡和四卡，稠密及混合专家文本模型 | RK3588 主机调度预编译的 RKNN3 图，独立原厂 Session 作外部对照 |

NP101 用 Python 备权重、分词、部署和检查 CPU 参考。设备通过厂商 OpenVX/ovxlib 创建图和张量，也执行预编译图。EP 与 SoC 共用模型及算子，构建时选择执行代码。衡量优化须对照同条件纯 SpecFerry，混合路径只供诊断。参见[请求选择](docs/rk1828/performance/benchmark-turnaround.md#choose-a-test-tier)与[实测结果](docs/rk1828/performance/context-scaling.md#measurements)。

### 快速开始

离线查询需要 Rust ≥1.85。从仓库根目录构建并查看命令。

```sh
cargo build --locked --release -p specferry
./build/intermediate/cargo/release/specferry manage workspace --publish-cli
./build/specferry help commands
```

CLI、本地执行器、监护程序和日常测试默认 Release。需要调试时使用
`specferry compile program --name cli --target native --debug` 或
`specferry manage workspace --test --debug`。首次构建和[旧入口迁移](docs/workspace.md#构建目录)前先确认相关任务已结束或已固定所需版本。

VS Code 可用 `SpecFerry: first build`，新终端自动加载项目 PATH。Codex [按需配置](docs/specferry.md#终端编辑器与-codex)。此后可直接用 `specferry`。非标准工具链或 SDK 见[配置样例](.specferry/local.example.toml)。NP101 先看[EP 与 SoC 构建、部署及监护](docs/getting-started.md)。

<a id="repository-layout"></a>

## 仓库布局

| 目录 | 职责 |
|---|---|
| `cli/` | 查询、调度、部署与张量校验 |
| `framework/` | `cli/` 执行入口及长度报告，`inference/` 共享请求、生成循环与报告，`supervision/` 独立监护与超时终止，`io/` 二进制输出，`models/` 模型组装与检查点策略 |
| `framework/devices/np101/api/` | 图、张量与 SDK，`ep/` 和 `soc/` 分管主机与板端执行策略 |
| `framework/devices/rk1828/` | RKNN3 图和旧 C++ 桥接。`runtime/` 模型包和共享推理导出，`graph/` 直连 SDK 及桥接，`session/` 生命周期与回调，`probes/` 可选图与层诊断 |
| `tools/` | `deploy/` 导出、打包、执行，`reference/` 独立 CPU 参考，`validate/` 数值及执行检查，`benchmark/` 性能测量，`format/` 格式化 |
| `cmake/`、`tests/`、`docs/` | 构建与交叉编译、单元/集成/显式上板测试、使用设计与验证记录（含 `rk1828/` 和 `archive/`） |

[产物与实验记录目录](docs/workspace.md)。厂商 SDK、驱动、权重与编译包需另备。

## 上板准备

### RK1828

先读[设备要求](docs/rk1828/deployment/inference-roadmap.md#before-any-future-board-work)和[构建说明](docs/rk1828/deployment/qwen4.md#board-build)。Qwen4 执行器用编译包和 token ID，无需 Python。

### NP101

需要 Conda、CMake、Ninja、C++17 和匹配的 SDK。SoC 另需厂商 RISC-V 交叉编译器及板端库。

```sh
conda env create -f environment.yml
conda activate SpecFerry
```

按[构建与运行](docs/getting-started.md)准备 EP 或 SoC 模型、部署和执行。下载配置仅启用 OPT，Qwen 使用已有检查点。

## 延伸阅读

[CLI 用法](docs/specferry.md) · [开发](docs/development.md) · [测试](tests/README.md) · [NP101 恢复](docs/np101-recovery.md) · [历史研究](docs/archive/README.md)
