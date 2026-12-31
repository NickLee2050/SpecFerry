# SpecFerry

SpecFerry研究如何在内存和计算资源有限的设备上运行大语言模型。支持单请求逐词生成、
分块处理输入、复用对话历史和离线检查。端边联合的推测生成仍在研究中。

| 平台 | 执行方式 | 已有实验 |
|---|---|---|
| NP101 | 神经网络加速器（NPU）配有RISC-V处理器。EP模式由主机经PCIe控制，SoC模式在板上运行Linux | [OPT-350M和Qwen3.5-0.8B](docs/np101-status.md) |
| RK3588与RK1828 | RK3588主机调用预编译的RKNN3图，调度一张或四张加速卡 | [稠密与混合专家模型](docs/rk1828/README.md) |

链接中的板测记录仅适用于当时的设备、程序和模型配置。Rust迁移后的离线验证范围见[迁移记录](docs/persistent-mode-migration.md)。

## 快速开始

在Linux主机安装Rust和Cargo（建议1.91或更高）、Clang、CMake（至少3.21）、Ninja和Bash。
首次构建需要取得锁定的依赖。命令行程序（CLI）本身不需要设备或厂商开发包（SDK）。

```sh
cmake --preset cli
cmake --build --preset cli
./build/specferry help commands
```

更新CLI只需第二条命令。构建默认用Release，调试用`cli-debug`，测试用`test-cli`。
在VS Code中可选`SpecFerry: build CLI`。[环境配置](docs/specferry.md#构建与试用)和
[目录说明](docs/workspace.md)介绍构建、发布、缓存与交叉编译。

## 仓库布局

| 目录 | 职责 |
|---|---|
| `cli/` | 构建、导出、部署、调度、参考计算与分析 |
| `framework/inference/`、`framework/cli/` | 共享的推理流程、计时和各个可执行程序入口 |
| `framework/models/`、`framework/devices/` | 模型组装、设备图、张量与SDK绑定 |
| `framework/supervision/` | 进程监护、时限、故障处置与资源检查 |
| `tools/`、`tests/` | 构建工具、外部模型库适配、离线测试和显式设备检查 |

上板另需SDK、权重和匹配的设备图。先看[NP101操作指南](docs/getting-started.md)和
[恢复要求](docs/np101-recovery.md)，或[RK1828设备要求](docs/rk1828/deployment/inference-roadmap.md#before-any-future-board-work)。
安装和离线测试均不会自动上板。

[工作流](docs/cli/workflows.md) · [命令参考](docs/cli/reference.md) · [开发指南](docs/development.md) · [测试](tests/README.md) · [待办](TODO.md) · [历史记录](docs/archive/README.md)
