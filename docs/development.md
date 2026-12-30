# 开发指南

先看[项目结构](../README.md#仓库布局)、[CLI 工作流](cli/workflows.md)、[目录规范](workspace.md)。架构决策写在这里，实测写对应研究，未决问题放 [TODO](../TODO.md)。

## 职责

| 路径 | 职责 |
|---|---|
| `cli/` | 统一命令、目标、计划、任务状态、调度、离线分析。加脚本前查[已有命令](cli/reference.md) |
| `framework/cli/` | 解析执行器参数、调用模型、报错 |
| `framework/inference/` | 请求与生成约定、EOS 和容量检查、token 调度、SDK 计时与指标 |
| `framework/models/` | 模型维度、检查点名称、层序、权重加载、精度与状态转移 |
| `framework/devices/` | SDK 资源、图、张量约定与绑定、设备内存统计 |
| `framework/io/` | 二进制输出，部署验证由使用方负责 |
| `framework/supervision/` | 进程组、就绪、时限与终止，设备策略另判能否安全执行 |
| `tools/deploy/{export,pack,execute}/` | 转换检查点，绑定输入与 SDK，组装部署包，按平台执行 |
| `tools/{reference,validate,benchmark}/` | 独立 CPU 参考、数值检查、性能测量 |

通用算子不依赖检查点名或模型选择。只有语义、所有权和错误处理一致才共用实现。例如 Attention KV 与 DeltaNet 递归状态可共用调度，更新规则仍独立。

命令层按目标选择适配器。分析结果的目标由记录读取器提供，无法辨认时保留未知。C++ 生成与 NP101 共用 `inference/sdk_timing.hpp`，原 NP101 头保留兼容名称。Rust 请求协议负责顺序、上限与历史复用条件，状态如何保存、如何确认设备释放由执行器负责。当前 NP101 的 C++ 运行器使用自己的请求通道。

## 代码分工与迁移取舍

本轮按工作树中 Git 跟踪及未忽略的源码统计物理行（含注释、空行，排除已删文件），
不计构建树和临时脚本。Python 21,951 → 21,509，Rust 75,147 → 76,349，
C/C++ 含头文件 20,462 → 20,456。行数衡量维护范围，不能直接说明推理性能。

| 模块 | 依赖与重复点 | 决定、平台与后续成本 |
|---|---|---|
| `cli/`、`tools/build` | Rust 命令、构建、队列、验证和历史记录 | 两平台共用。沿用[实验报告](cli/reports.md)，旧表按列和运行声明读取，独立策略不另建解析器 |
| `tools/deploy/export/rk1828` | PyTorch、ONNX、厂商编译器 | Rust 编排请求，Python 调用模型库和 SDK。保留独立数值参考 |
| `framework/inference`、`framework/cli`、`framework/io` | 请求、生成、历史、计时、二进制输入输出 | 两平台共用 Rust 指标；C++ 原生生成与状态执行已有调用者，跨语言逐 token 回调收益未经证实 |
| `framework/models`、`framework/devices` | RK1828 原生 Rust，NP101 原生 C++ | RK 共享请求准备、完成记录和计时检查，SDK 原始绑定限库内。NP101 图参数联合体、生命周期和回调保留 C++ |
| `tests/` | Python 5,970 行、C/C++ 4,229 行、Rust 3,473 行 | 保留交叉验证。涉及转换的路径需独立核对权重 |

**引入或删除绑定的条件。** RK1828 从安装头生成显式列举的函数，添加调用时同步检查
参数、返回码、张量长度、内存归属和析构顺序。旧版程序只用于对应的历史部署。
NP101 若后续直接绑定，先用实际 SDK 验证类型大小、偏移、回调、链接及故障释放，
再决定是否替换原有实现。仅通过主机编译不足以移除兼容层。

## RK1828 源码与输出

Rust 模块与图约定见[执行器指南](../framework/devices/rk1828/README.md)。模型加载和执行放 `framework/models/<family>/rk1828/`，Python 导出器放 `tools/deploy/export/rk1828/`。见 [fpga03 编译条件](rk1828/deployment/inference-roadmap.md#在-fpga03-离线编译)及[测量约定](rk1828/deployment/inference-roadmap.md#测量规则)。SpecFerry 与 Session 混合路径只用于诊断。

## NP101 执行

CLI 负责编译和读取数据。上板用[受监护的 Python 入口](getting-started.md#准备与运行)。以 SoC 的 Qwen 请求为例。

```text
tools/deploy/execute/np101/soc/cli.py
  prepare → tools/deploy/pack/np101/                验证与打包
  deploy, run, collect → .../soc/remote.py          传输、核对身份、取回记录
    → .../soc/board_runner.py                       设备与恢复策略
      → framework/cli/supervise.cpp                 独立监护
        → framework/cli/qwen_generate.cpp           参数及错误
          → framework/models/qwen3_5/execution.cpp  加载、生成、报告、关闭
            → framework/models/qwen3_5/             层序和状态
            → framework/devices/np101/api/           SDK 图和张量
```

EP/SoC 共用模型与算子，CMake 在 `framework/devices/np101/api/{ep,soc}/` 中选实现。参见[公共目标](../cmake/common.cmake)、[依赖](../cmake/targets.cmake)及[构建步骤](getting-started.md#构建)。NBG 通过 SDK API 执行，后续若引入厂商 IR 须独立验证接口约定。

### 配置与部署包

- 检查点和模型配置决定维度、层类型、词表和生成默认值。执行选项归 OPT `GraphOptions` 或 Qwen `ModelOptions`，Python `QwenExecutionOptions` 校验[准备参数](getting-started.md#用-json-保存准备参数)。
- 导出器把 NBG 与权重身份、公开端口排列、精度、SDK、常量上限绑定。OPT `CompiledArtifacts` 和 Qwen 块映射引用产物。`request.cpp` 建 Context 前检查原生请求，加载器独立核对来源、端口和预算。
- SoC 部署时验载荷，每次启动核对包、回执、文件元数据和 SDK 身份。EP 保留启动哈希。程序或包变化需重建部署记录，旧证据保留原执行器。

### 生成、状态与释放

`inference::ExecutionPaths` 指定部署、请求及输出，Qwen 另收编译包路径。OPT `partitioned_graph_build.cpp`、Qwen `model_build.cpp` 验证并建图。公开头暴露操作，私有 `*_internal.hpp` 存实现数据。

- Context 晚于图和张量释放，先关使用方再关存储所有者。共享 `WeightBank` 只计一次，SDK 工作区另测。
- `vsi_nn_AddNode` 按公开字段赋值，不清空参数联合体、不释放 SDK 的局部资源。固定张量绑定，映射追加 KV 时只写当前槽，包含映射、缓存同步及解除映射。
- Qwen 的 `inference::generate_tokens` 统一调度。混合层仅处理有效 token。Decode 可填充独立 FFN 批次以共用权重，填充不得推进 KV 或递归状态。
- 混合层先写待提交状态，复制到正式存储后才推进。FFN 集成提交须保持 NBG 导入端口不变，外加复制端口曾[破坏输出](np101-status.md#维护中的soc模型路径)。
- 完整 M8 复用上层输出作残差输入，只发布最后需要的结果。拒读未发布或过期诊断。前缀修正另见[状态与重算约定](endpoint-correction.md)。
- SDK 失败即停，不能从部分更新状态继续。显式 `close()` 报释放错误，析构尽力释放且不掩盖异常。

生成后 `framework/inference/report.cpp` 写 `generated_tokens`、`decode_intervals`、`output_tokens_per_second`、`decode_tokens_per_second`。未定义速率为 JSON `null`，主机 Rust 工具从原始记录复核[汇总指标](np101-status.md#计量定义)。逐调用跟踪只供诊断，同负载关/开/关检查开销。

### 独立监护

`specferry_supervise` 不依赖 SDK，模型独立进程组，标准输入接 `/dev/null`。默认 C++，主机可选 `SPECFERRY_RUST_SUPERVISOR`。SoC 交叉包必须用已登记的 `cpp-process-v1`。标准构建将监护和运行程序放在[同一个目录](workspace.md#构建目录)。独立构建的 EP 测试还支持从构建树的 `bin/` 查找监护。

监护独立执行[固定时限](np101-recovery.md#时限)，不受 Python 采样和存储延迟影响。SoC 只接收一次就绪时间戳。Python 检查 SDK 身份、内存余量、完整内核、观察及释放，通过私有通道发送停止原因。通道关闭或适配器退出即停子进程。监护唤醒暂停的子进程后向进程组发终止信号，宽限到期升级为 SIGKILL 并报告残留。

适配器据启动消息写 `child-start.json`，仅监护程序写最终 `child.json`。发布、退出或释放不完整则留证停板。监护无法恢复不可中断的驱动操作，按[恢复规则](np101-recovery.md)处理。

## 修改流程

1. 找到负责模块，保留调用方所需名称、格式及证据。迁移代码同步改导入、目标、测试和文档。
2. 做[必要离线测试](../tests/README.md#cpu-检查)。EP/SoC 共享原生代码变化后两端都构建。
3. 获准上板后复用匹配请求与参考，分列准备和推理，检查 token、状态、内存及释放。只报告实际验证范围。
4. 临时探针放源码外，按[目录规范](workspace.md)分别保留可复现结果、未决限制及故障证据。
