# SpecFerry

[中文](#中文概览) · [English](#overview) · [RK1828实验导航](docs/rk1828/README.md)

## 中文概览

SpecFerry研究资源受限设备上的大模型推理，为后续推测执行提供草稿模型。
当前实现支持单模型生成，尚未接入大模型验证与拒绝处理。

| 平台 | 支持范围 | 文档 |
|---|---|---|
| NP101 | EP主机控制、SoC板端独立执行 | [构建](docs/getting-started.md) · [已验证配置](docs/np101-status.md) |
| RK3588与RK1828 | 单卡和四卡推理、原厂Session对照 | [部署](docs/rk1828/deployment/inference-roadmap.md) · [模型覆盖](docs/rk1828/models/model-portfolio.md) |

### 快速开始

1. 先按平台确认SDK、模型包和设备状态。仓库不包含厂商SDK和模型权重。
2. Python工具使用下方[环境命令](#np101)。RK1828板端运行器可独立执行，按[板端构建说明](docs/rk1828/deployment/qwen4.md#board-build)准备。
3. 源码位于`framework/`，导出、验证和计时工具位于`tools/`。构建产物放在`build/`。实验原始数据和本地工作记录分开保存在`.cache/`下。
4. 从[性能对照](docs/rk1828/performance/context-scaling.md)查看各输入长度的首词延迟和解码速度。按相同输入、实际输出和采样策略比较。
5. 使用[specferry命令行工具](docs/specferry.md)离线查询历史性能、队列事件和错误日志，无需设备或厂商SDK。

## Overview

SpecFerry runs small language models on an accelerator board. It is being developed for
**speculative inference**: a small draft model proposes tokens (units of text), and a larger
model checks them. This repository currently implements the draft-model inference path;
coordination with the larger model and rejection handling are not implemented yet.

The original hardware target is **NP101**, an accelerator board with a neural processing unit
(**NPU**) and a RISC-V CPU capable of running Linux. SpecFerry supports two execution modes:

- **EP** (PCIe endpoint): an x86 Linux host controls the accelerator through PCIe.
- **SoC** (system on chip): the control program runs directly on the board's Linux system.

OPT-350m and the Qwen3.5-0.8B text model are supported in the
[validated configurations](docs/np101-status.md). Model computation runs on NP101; Python tools
prepare weights, tokenize text, deploy packages and check results against a CPU reference.
Device execution combines graphs built through the vendor's OpenVX/ovxlib API with graphs
compiled ahead of time by the vendor tools. OpenVX/ovxlib provides the graph and tensor interfaces.

See the [RK1828 documentation index](docs/rk1828/README.md) for results and deployment.
The **RK1828** backend runs precompiled RKNN3 graphs on cards attached to an RK3588 host.
The [Qwen4 guide](docs/rk1828/deployment/qwen4.md) covers the four-card runner and optional probes.
The [inference roadmap](docs/rk1828/deployment/inference-roadmap.md) links measurements, open questions and safety limits.
The [context study](docs/rk1828/performance/context-scaling.md) covers shared runners, C512 packages,
natural stopping, matched inputs and the limits of the cross-model comparison.

## Repository layout

Use the [experiment CLI](docs/specferry.md) to inspect local records on either platform.

```text
cli/                   Experiment queries and supervised benchmark scheduling
framework/
  cli/                 C++ command-line entry points
  inference/           Shared requests, generation loop and reports
  supervision/         Independent process deadlines and termination
  io/                  Binary file output
  models/              Model composition and checkpoint policy
  devices/np101/api/   NP101 graphs, tensors and SDK integration
    ep/                Host execution policy
    soc/               Board execution policy
  devices/rk1828/      RKNN3 graph execution and C++ bridge
    rust/              Rust crate with explicit Cargo paths
      cli/             Runner entry points and length reports
      models/          Text, Gemma4 and Qwen4 adapters
      runtime/         Requests, generation, state and scheduling
      probes/          Optional graph and layer diagnostics
tools/
  deploy/              Export → package → execute
  reference/           Independent CPU model implementations
  validate/            Numerical and execution checks
  benchmark/           Performance measurement
  format/              Code formatting
cmake/                 Build targets and cross-compilation settings
tests/                 Unit, integration and explicit device tests
docs/                  Usage, design and validation records
  rk1828/              Deployment, models, performance and experiments
  archive/             Superseded protocols and retired workloads
```

EP and SoC share model and operator code; the build selects their execution-specific code.
Generated builds go in `build/`, and local model packages and measurements go in ignored `.cache/`.

## Getting started

### RK1828

Follow the [board build instructions](docs/rk1828/deployment/qwen4.md#board-build).
The Qwen4 runner takes a compiled package and input token IDs. It runs without Python.

### NP101

You need Conda, CMake, Ninja, a C++17 compiler and the matching vendor SDK (software development
kit). Vendor libraries, drivers, model weights and compiled model packages are not included.
SoC builds additionally require the vendor RISC-V cross compiler and board libraries.

```sh
conda env create -f environment.yml
conda activate SpecFerry
```

Then follow [Build and run](docs/getting-started.md) for EP or SoC. It covers compilation,
model preparation, deployment and execution. Only OPT download is enabled; Qwen requires an
existing checkpoint, the original model weights and configuration.

## Further reading

- [RK1828 OPT comparison](docs/archive/rk1828-opt-comparison.md) (archived).
- [Qwen3.5 performance](docs/rk1828/performance/qwen35-performance.md) compares Prefill, Decode and Session.
- [RK1828 Qwen3.5](docs/rk1828/performance/qwen.md) covers single-card, dual-card and vendor Session runs.
- [Development guide](docs/development.md): code boundaries and contribution workflow.
- [Tests and exporters](tests/README.md): local checks and model-package generation.
- [Status and performance](docs/np101-status.md): validated configurations and measurement scope.
- [Device recovery](docs/np101-recovery.md): required checks before board execution.
- [TODO](TODO.md): remaining work and dependencies.
