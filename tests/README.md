# 测试与导出器

本指南涵盖两平台的离线测试与 NP101 工具。代码分工见[架构](../docs/development.md)，
SDK 要求见 [NP101 准备](../docs/getting-started.md)。按
[RK1828 测试选择](../docs/rk1828/performance/benchmark-turnaround.md#choose-a-test-tier)
选最小有效硬件测试。

## 目录

按范围与职责组织测试。`unit/` 检查本地约定，`integration/` 测命令和模拟部署流程，
`device/np101/` 放显式板测，`support/` 放测试专用辅助工具，`fixtures/` 存小型输入。

## CPU 检查

首次使用先在仓库根目录配置 CLI，随后按改动选择测试。CLI 测试用 CMake 预设，
推理和监护测试用 `manage workspace --test`。两者默认离线运行 Rust Release 测试。
排错可用 `--debug` 切换执行器测试。坏输入须在 Release 下拒绝，不能依赖调试断言。

```sh
cmake --preset cli
cmake --build --preset cli
FILTER=deploy::np101::qwen cmake --build --preset test-cli
specferry manage workspace --test --dry-run
specferry manage workspace --test
specferry manage workspace --test --target np101-ep
specferry manage workspace --test --target np101-soc
specferry manage workspace --check-format
```

CLI 测试可用 `FILTER` 按名称筛选，覆盖打包、来源和端口、CPU 参考、数值判定、
计时汇总、部署及恢复规则。省略 `FILTER` 运行全套 CLI 测试。
默认工作区测试覆盖公共推理库和监护程序，包括生成与请求解析、SDK 计时、
就绪信号、独立时限、启动失败、暂停和遗留进程。可加 `--filter 名称子串`。
NP101 目标另需匹配的 SDK。EP 在主机测试模型与数据约定，SoC 只交叉编译测试。
这些命令均不打开 NP101。

检查可选探针时也要编译测试目标，避免条件编译隐藏设备程序共用的函数。
在 NP101 开发主机上分别检查 EP 和 SoC，以下命令只做静态检查，不启动探针。

```sh
specferry manage env --target np101-ep --exec -- cargo check -p specferry-np101 \
  --release --locked --all-targets --features device-checks
specferry manage env --target np101-soc --exec -- cargo check -p specferry-np101 \
  --release --locked --all-targets --features device-checks --target riscv64gc-unknown-linux-gnu
```

### 独立的分块递归检查

在含ONNX和NumPy的参考环境中运行`python -I -B tests/integration/onnx_reference.py`。
测试通过当前CLI导图，使用ONNX参考执行器对照逐词FP64计算，检查连续两块的输出和块末状态。
仅修改Rust导出或相关算子时运行，不加载设备SDK。

### 离线复核 NP101 Qwen 快照

对已封存的完整生成记录，用 `--np101-qwen` 比较隐藏值、递归状态和键值缓存（KV）。
`FIXTURE` 是含 `request.json`、`reference.json` 和 `expected.*.bin` 的参考目录，
`DEVICE` 是已取回的 `measured.0.*.bin` 等各轮输出所在目录。

```sh
specferry analyze output --np101-qwen --reference FIXTURE --actual DEVICE --json
```

命令先检查重复次数、容量、已消费位置、类型、形状和全部文件的字节数，再按参考文件的
张量顺序及重复编号输出结果。逐头读取 KV 的有效部分，无须另存清单和可见 KV 副本。
递归状态使用[原容差](../tools/validate/qwen3_5/tolerances.json)中的
`fp32_state_from_fp16_pipeline`，其余使用 `fp16_pipeline`。超差即返回非零状态。
可用 `--threads` 指定最大线程数，或用 `--kernel` 选择比较内核。
此命令仅读取本地记录并复核独立张量。
复核完整生成结果及释放记录时，使用与请求匹配的目标，例如
`specferry manage artifacts evaluate --target soc --request FIXTURE --actual DEVICE`。
离线复核不能代替当时的监护、内核和独占检查。

## 显式设备检查

先离线构建检查程序。EP 的检查程序和监护程序在
`build/runtime/np101-ep/default/release/`。交叉构建成功只说明程序能链接，
`bench np101 check` 目前仅接 EP。禁止绕过监护直接运行设备程序。

```sh
specferry compile program --name device-checks --target np101-ep
specferry compile program --name device-checks --target np101-soc
specferry bench np101 check --help
```

每次部署或执行前遵守[恢复指南](../docs/np101-recovery.md)，检查故障台账和当前硬件。
下表省略统一前缀 `specferry bench np101`。EP 的 `ep` 和 `check` 均须指定
`--output`，可用 `--prepare-only` 离线预览。实际运行须用新目录。

| 命令 | 维护范围 |
|---|---|
| `ep --deployment WEIGHTS --request REQUEST --package MODEL --output RUN` | Qwen 完整请求和参考验收 |
| `check compiled-graph --fixture FIXTURE` | 1–3 输入的小型编译图（NBG）对照，可加 `--repeat` |
| `check` 的 `lookup`、`projection`、`sampling`、`kv`、`cache-append`、`fp16-preservation` | 单项算子检查，参数见各自的 `--help` |
| `check memory` | 常量与非常量各分配 1、4、16 MiB 并检查内容保留，不运行图，不能证明整池完整 |
| `deploy BUNDLE`、`run BUNDLE --output RUN`、`collect BUNDLE --output RUN` | SoC 部署、限时运行和中断后继续取证 |

## 模型验收

- 核对二进制、SDK、模型来源、包端口、请求、精度及内存布局。
- 输入和约定未变时复用 CPU 参考。查实际 token、隐藏及递归状态、有效 KV、掩码槽和释放。
  逻辑重置后，写过的掩码槽对比上次快照，未写过的对比零。
- 分块 Prefill 须测不满块和重置，仅测整除提示无法验收尾块。FFN 填充行不得推进 DeltaNet 或 KV。
- 保留原容差，严格单层差异另记。禁悄悄丢弃失败数组或用参考文本替代实际输出。
- 分报生成输出数 / 生成墙钟时间及首 token 后 Decode。Setup/Verify、初始化、参考求值及诊断快照不计推理性能。
- 新计时工具用同负载按关、开、关检查。公开 `--sdk-summary` 在内存汇总，
  `--sdk-timing` 逐次记录调用，不宜用于常规吞吐结论。
- 超时、状态未定、释放失败或新增内核故障不得判数值通过。信号恢复或文本正确不能清除恢复标记。

## 导出器

在主机运行 `specferry manage artifacts qwen --help` 查导出选项。
离线 NBG 编译须使用厂商提供的编译器根文件系统，无需连接设备。
运行包只含 NBG 与来源、SDK、端口、预算清单，编译用 ONNX、生成的 C 文件及日志留在包外。

用 `export-weights` 导出权重和索引，`verify-weights` 验证，
`export-graphs` 生成 ONNX 或编译图，`package` 打包，`verify-package` 复核。

Qwen 用 `qwen export-graphs` 配
`--part mixer --outer-product multiply --fuse-input-norm --joint-state-reads --all-layers`
导出带归一化、联合读取 FP32 状态的 DeltaNet。保留 M1 包，另加 `--batch-tokens 8`
生成独立的 18 层完整 M8 Prefill 包。24 个 FFN 用 `--part feed-forward --all-layers`，
通过 `qwen package --mixers M1 --feed-forward FFN` 和对应请求组合。
分块预填充另给 `--prefill PREFILL`。M4 FFN 仅支持独立导出。
见[支持组合](../docs/getting-started.md#用-json-保存准备参数)。

## 已停用诊断

基于私有偏移的 EP Verify 拦截和独立 `shared-residual` 布局已停用。
采用该布局的固定包须配原运行器及二进制。完整 M8 仍在内部共享残差缓冲，仅发布必要输出。
见 [NP101 结论](../docs/np101-status.md#retired-paths-and-interface-limits)。
