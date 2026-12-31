# 开发指南

先看[仓库布局](../README.md#仓库布局)、[命令工作流](cli/workflows.md)和
[目录规范](workspace.md)。本文说明源码职责和修改流程。实测结果归对应平台的研究记录，
未决问题放 [TODO](../TODO.md)。

## 职责

| 路径 | 职责 |
|---|---|
| [CMake 预设](../CMakePresets.json)、[tools/build](../tools/build/) | 构建、测试和发布主机 CLI，不依赖已安装的 CLI |
| [cli](../cli/) | 统一命令、目标配置、构建计划、任务调度、运行管理和离线分析 |
| [cli/deploy](../cli/deploy/) | 生成或导入模型、权重及图，准备请求、参考结果和部署清单 |
| [framework/cli](../framework/cli/) | 各执行器的参数解析、模型调用和退出状态 |
| [framework/inference](../framework/inference/) | 请求、生成、停止条件、指标、张量、产物格式和 SDK 计时 |
| [framework/models](../framework/models/) | 按系列和平台组织检查点映射、层序、图装配、精度与状态更新 |
| [framework/devices](../framework/devices/) | 厂商 SDK、设备图、张量绑定、内存记账与资源生命周期 |
| [framework/supervision](../framework/supervision/) | Linux 进程组、就绪、超时、终止，另含 NP101 板端策略 |
| [tests](../tests/README.md) | 离线约定检查、流程测试、显式设备探针及小型输入 |

[Rust 工作区](../Cargo.toml)按使用方划分依赖。离线解析请求和清单无需链接设备库。
[文本模型参数](../framework/inference/text.rs)由主机和设备共用。
[NP101](../framework/inference/text/np101/mod.rs)定义Qwen请求选项与端口，
[RK1828](../framework/inference/text/rk1828.rs)核对稠密模型包头、容量及精度。
通用算子显式接收维度、张量约定和精度，不依赖检查点名称。只有语义、所有权和错误处理均一致
才共用实现。例如注意力键值缓存（KV）和 DeltaNet 递归状态共用请求调度，分别决定如何提交更新。

## RK1828 源码与输出

[执行器指南](../framework/devices/rk1828/README.md)说明 Rust 接口、模型包与图约定。
加载和执行放 `framework/models/<family>/rk1828/`。
[主机模块](../cli/deploy/rk1828/)负责图导出、拓扑和参考检查，
[Python 工作进程](../tools/deploy/export/rk1828/worker.py)通过独立通道调用所需模型库和厂商工具。
使用 fpga03 时先核对[编译条件](rk1828/deployment/inference-roadmap.md#offline-compilation-on-fpga03)。

按[测量约定](rk1828/deployment/inference-roadmap.md#measurement-contract)区分
纯 SpecFerry、纯 RKNN3 LLM Session 和混合路径。混合编译或执行的整条请求只作诊断，
不得计算性能收益或计入任一后端的完整覆盖。保留原始输出及状态，分开记录回放和真实生成。

## NP101 执行

主机端和板端都使用 Rust。EP 由主机直接监护本地模型进程，SoC 由板端工作进程独立监护。
两者共用模型及算子。构建时 [build.rs](../framework/devices/np101/build.rs)
用 bindgen 和目标 SDK 公开头生成绑定，[runtime_profile](../framework/devices/np101/api/runtime_profile.rs)
按目标架构选取平台差异。具体命令见[构建与运行](getting-started.md)。

以 SoC 的 Qwen 请求为例，调用顺序如下。

```text
specferry manage artifacts qwen  → cli/deploy/np101/qwen/       权重、请求、参考和编译图
specferry manage artifacts bundle → cli/deploy/np101/bundle.rs  核验并发布部署包
specferry bench np101 deploy/run → cli/np101/soc.rs             主机锁、传输、提交
  → framework/supervision/np101/board.rs                        板端锁及独立工作进程
  → framework/supervision/np101/policy.rs                       内核、内存和释放检查
  → framework/supervision/supervise.rs                          独立时限和进程组
  → framework/cli/qwen_generate.rs                              请求及错误处理
  → framework/models/qwen3_5/np101/                             模型组装、生成和状态
  → framework/devices/np101/api/                                SDK 图、张量和绑定
```

`run` 正常完成时一并取回证据。连接中断后用 `collect` 继续同一次取证。
主机对照独立参考检查数值、状态与释放，再向板端确认该次结果。
`bench np101 ep` 和 `bench np101 check` 由 [EP 监护入口](../cli/np101/ep.rs)
执行相应检查。两种模式都不能用设备程序的退出码替代完整验收。

### 配置与部署包

- 检查点决定维度、层类型、词表和生成设置。缺失项按固定参考实现解析。
  记录实际使用的生成策略，不支持的设置必须拒绝。
  Qwen使用[Options](../framework/inference/text/np101/mod.rs)。
  请求写入 `run-options.json`，打包时按[准备参数](getting-started.md#用-json-保存准备参数)复核。
- 主机验证来源权重、编译图（NBG）的公开端口顺序、精度、版本、容量、SDK 和常量预算。
  设备端先读请求与权重索引，检查图清单和来源，再建 SDK 上下文（Context）。
  图由 SDK 公开接口加载。若改用其他中间表示，须独立验证接口与精度。
- 遵守[项目规则](../AGENTS.md#no-sha256)。`pack_id`、`model_id`、`bundle_id`
  分别标识权重、模型和部署发布。SoC 部署时核对文件集合、字节数、执行权限、格式及 SDK，
  启动时检查部署记录和元数据。编号和元数据不能证明内容逐字节相同。
  程序或包变更后新建发布和部署记录，保留原始证据。

### 生成、状态与释放

[session.rs](../framework/inference/session.rs) 的 `ExecutionPaths` 指定部署、
请求及输出目录，Qwen 另收图包路径。模型会话持有图及历史，公共生成逻辑通过
`Executor` 调用重置、预填充、消费和预测。最终返回的预测尚未写入 KV。
无历史复用时，长度为 P 的输入生成 N 个 token（N > 0），共消费 P + N − 1 个位置。

- 所有图和张量在对应 Context 之前释放。先释放使用方，再释放存储所有者。
  共享 `WeightBank` 的同一底层存储只记一次，区分常量、非常量和临时峰值。
  SDK 工作区与 Linux 可用量另查。应用记账不能替代驱动池检查。
- `vsi_nn_AddNode` 后逐字段填写公开参数，禁止清空参数联合体或处理 SDK 自有的
  `pool.local`。固定张量绑定。映射追加 KV 只写当前槽，包含映射、同步和解除映射。
- 仅真实输入推进位置、KV 和递归状态。为复用权重而填充的 FFN 行不得进入历史。
  Qwen 混合层先生成待提交状态，复制成功后才可继续。FFN 合并提交仍须保持原 NBG
  端口不变，外加复制端口曾[破坏输出](np101-status.md#maintained-soc-model-paths)。
- 完整 M8 复用上层输出作为残差输入，仅发布所需结果。不可读取未发布或过期的快照。
  前缀修正遵循[状态与重算约定](endpoint-correction.md)。
- SDK 失败即停，不得从部分更新的状态继续。显式关闭时报告释放失败，析构负责清理。
  记录完成请求数及常量、非常量峰值与剩余字节，SDK 计时输出也须检查写入结果。

生成记录包含 `generated_tokens`、`decode_intervals`、`output_tokens_per_second`
和 `decode_tokens_per_second`。后两项按总历时及首 token 后的历时分别计算，
未定义速率写为 JSON `null`。主机独立复核[汇总指标](np101-status.md#measurement-definitions)。
诊断时才启用逐次 SDK 调用跟踪，按同负载关、开、关检查开销。
见[离线准备与计时](cli/reports.md#np101-离线准备与计时)。

### 独立监护

`specferry_supervise` 与执行器同目录，不链接设备 SDK。SoC 包登记
`rust-process-v2`。设备策略在监护进程外检查内核、持有者和内存，
经私有管道通知停止原因。即使采样或发布记录阻塞，独立进程仍执行
[固定时限](np101-recovery.md#deadlines)。SoC 就绪信号只能切换一次时限，
所有请求共用第二段时间。EP 使用单一总时限。

模型在独立进程组运行。控制通道关闭或达到时限时，监护程序唤醒暂停的进程，
向进程组发终止信号，宽限到期后升级为 `SIGKILL` 并报告遗留进程。
控制方据启动消息保存 `child-start.json`，监护程序写最终 `child.json`。
板端工作进程独立于 SSH 连接。监护不能修复不可中断的驱动操作。
若证据缺失、进程未退出、资源未释放或有新增内核故障，立即停板留证，
按[恢复规则](np101-recovery.md)处理。

## 修改流程

1. 按职责找模块及使用方。同步更新导入、构建目标、测试和文档。
   命令或参数变化时同步维护[中文手册](../cli/discovery/manual/zh.rs)，
   用新程序执行 `specferry help --format markdown > docs/cli/reference.md`。
2. 选择能验证改动的[最小离线检查](../tests/README.md#cpu-检查)。
   CLI 改动可用 `FILTER=名称子串 cmake --build --preset test-cli`。
   公共推理和监护改动用 `specferry manage workspace --test --filter 名称子串`。
   先看 `--dry-run`，确认目标与预期一致。格式和源码宽度用
   `specferry manage workspace --check-format` 检查。
3. 修改 NP101 共享执行路径后，分别验证 EP 和 SoC 构建。
   `manage workspace --test --target np101-ep` 运行主机离线测试，
   `--target np101-soc` 只交叉编译测试。运行程序及显式探针分别用
   `compile program --name runtime` 和 `--name device-checks`，只编译受影响目标。
   编译、链接和离线数值复核均不能证明硬件行为。
4. 仅在获得上板授权且通过设备检查后，选一条足以判断差异的请求，
   复用条件匹配的参考，检查实际输出、状态更新、计时范围和延迟释放。
   分列已验证、复用和未验证的结果。按[目录规范](workspace.md)保存复现条件、
   有效实验结果、受限范围与故障证据。
