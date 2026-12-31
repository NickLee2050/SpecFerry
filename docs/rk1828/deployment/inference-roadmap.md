<a id="inference-on-rk1828"></a>

# RK1828 推理

先读[上板限制](#before-any-future-board-work)。单次运行结束不能解除设备停机。
[Qwen3.5 待办](../../../TODO.md#rk1828-qwen35-08b-decode-gap)与
[Qwen4 待办](../../../TODO.md#rk1828-four-card-qwen4)分别记录优先级。
[长度研究](../performance/context-scaling.md)说明如何匹配提示和处理序列结束标记（EOS）。
每次修改先选[测试层级](../performance/benchmark-turnaround.md#choose-a-test-tier)，
按[模型覆盖情况](../models/model-portfolio.md#coverage)选对照，发布时按
[负载矩阵](../models/whole-model-coverage.md#workload-matrix)核对。

| 负载 | 可复用的证据 | 待查问题 |
| --- | --- | --- |
| [单卡 Qwen3.5-0.8B](../performance/qwen35-performance.md) | 先用 [C512 打包图与 Session 对照](../performance/context-scaling.md#measurements)。更快的 C128 混合宽度预填充（Prefill）仅供诊断。 | 第 21 层状态能否复现，打包解码图的主要开销在哪里？ |
| [四卡 Qwen4-9B-A3B](qwen4.md) | W8 对照保留 [C512 合并 M1 图](../experiments/qwen4-phase-handoff.md#four-card-generation-with-one-resident-bank)。首次精度比较用[条件匹配的 C128 包](../experiments/qwen4-decode-results.md#w4a16-qualification-and-fixed-histories)。 | [对比 W4、W8 调度](../../../TODO.md#rk1828-four-card-qwen4)，测量移除一张常驻图对相邻工作进程的影响。 |
| 历史基线 | [Qwen3.5 包、精度和 Session](../performance/qwen.md)、[Qwen4 容量](../experiments/qwen4-capacity.md)、[OPT](../../archive/rk1828-opt-comparison.md) | 只复用模型、形状、历史和计时范围均匹配的对照。OPT 已归档。 |

<a id="offline-compilation-on-fpga03"></a>

## 在 fpga03 离线编译

已验证检查点和完整部署包保存在 `~/models/SpecFerry/`。每个 RKNN3 进程在
独立的 NVMe 临时目录构建。一层编译完成并关闭后，将产物、放置报告和元数据
写入家目录文件系统的新暂存目录，最后重命名发布。持久副本写完前可用 NVMe
副本做计时外传输。打开部署前验证完整包，向板卡传输期间不得计时。

2026-12-18 的 RKNN3 1.2.0 转换仅在构建进程中使用已有的 GCC Toolset 13，
因 SDK 拒绝 RHEL 8 默认的 GCC 8.5。执行跟踪显示，生成的 makefile 已并行启动
16 个任务，使用随附的 Clang 23.1 为 `riscv32-rknrv-unknown-elf` 生成代码。
主机编译器版本检查和设备代码生成相互独立。更换主机编译器不会改变 NPU 后端。

随附的 Clang 和 LLVM 库要求 GLIBC_2.29，系统版本为 2.28。隔离环境包含
SDK 工具链的私有副本、从 fpga02 取得的配套加载器和库（glibc 2.31），
并为副本中的可执行文件和 LLVM 库设置独立解释器和库搜索路径。
保留系统加载器和厂商原件。用 fpga03 工作目录 `width-reuse-mzFvK5x2`
里的 `control/env`，在子 Shell 中配合全新临时目录使用。私有工具链的家目录
与检查点绝对路径分开。

每个大模型先用 4 个独立转换进程。Gemma4-12B W8 用 8 个进程转换时第 10 层
收到 SIGSEGV，改用 4 个进程续编时第 45 层也收到该信号。两次均发生在 SDK
优化内存期间，尚未生成目标代码。两层单独编译都成功，ECC 计数一直为零，
现有证据无法确定是否与并行或硬件有关。保留失败记录，验证已完成的层，在新目录
只重试缺失层。先后复用 17 层和 47 层的结果后取得完整 W8 包。E4B 两种精度的
M128 图组各用 4 个进程，均完成全部 42 个解码层和逐层嵌入图。

<a id="measurement-contract"></a>

## 测量约定

一次测一个模型的一个自回归请求。首个 token 等待时间（TTFT）包含首次预测。
实际生成 N 个 token 时，记录生成历时、总吞吐 N / 历时和首个 token 后的解码
（Decode）吞吐 (N − 1) / (历时 − TTFT)，单位 tok/s。N ≤ 1 时无 Decode 吞吐。
准备和重置分列，请求计时涵盖所有必要状态变化、等待与输入输出。首次预测后切换
阶段时，分别报告一次性开销和稳态 Decode。提示处理单列。回放速度不能当作生成速度。

新增跟踪前后均做无跟踪热对照，重复采集。有希望的修改须交换测试顺序。记录输入、
实际长度、量化、编译器和运行时版本、放置、内存峰值、原始样本、中位数和范围。
相同历史下比较状态。执行约定不变时逐位一致，改变算术时记录相对 L2、最大误差、
首个分歧 token 和回答文本。未达到模型验收条件前只作诊断。小于对照波动的改善不计收益。

<a id="qwen35-comparisons"></a>

## Qwen3.5 对比

<a id="resolve-repeatability-before-widening-prefill"></a>

### 扩大 Prefill 前先验证可重复性

[等条件长度对照](../performance/context-scaling.md#workload)使用固定 C512 注意力
和独立提示。96 输入、16 输出另与 C128 比较。512/1 满容量边界无法测 Decode。
测 512/16 时 SpecFerry 调度器至少消费 527 个位置，每个输出预留一个槽的运行时
需要 528 个槽。

1. 隔离[第 21 层差异](../performance/qwen35-performance.md#repeatability)。
   保存确切输入、有效卷积历史及填充。先复现原图，再增加输出。检查重置、保留历史、
   第一次续接和最终状态。
2. 通过后比较打包 M1、串行 M16、第 8 层回退的并行 M16、均衡 M64、候选 M128 和
   Session。M 表示一次处理的行数。固定精度、有效输入 ID、输出上限与容量，记录
   核分配、重置成本、TTFT、总吞吐、Decode、传输、内存峰值和填充行数。
3. 验证不足一块和多块输入保留状态的情况。96 行提示放入 128 行块，25% 的行闲置。
   长输入可摊薄填充成本，也会增加注意力和状态开销。

<a id="separate-the-three-prefill-decisions"></a>

### 分别考察 Prefill 的三个变量

| 变量 | 首轮比较 | 固定条件 |
| --- | --- | --- |
| token 块长 B | 16、32、64、128 | 求解器、核数、有效总行数、初态与传递状态 |
| 求逆基础块长 b | B=64 时比较 1、4、8、16 | 精度与代数等价，先直接求解小对角块，再合并 |
| 核数和头分配 | 选定宽度下比较 1、2、4、8 核 | 图边界、输入、精度和输出约定 |

先逐项筛选，再交叉比较胜出的设置。当前求解器从标量块开始逐次加倍。增大基础块
需实现小块求解，跳过求逆层级会改变数学含义。比较掩码全矩阵乘法和紧凑块乘法，
计入实际编译形状、额外切片、工作区和调用次数。ONNX 掩码中的零值不能证明跳过了计算。
先以串行 FP64 检查各块末端，再验证完整轨迹。

分别测现有混合图的注意力、嵌入、投影、前馈网络（FFN）、递归和切换开销。
96 个 token 下，TTFT 加速 10 倍的目标约为 115 ms，仅 6 层注意力就耗时 133 ms。
其他开销不变时，单独加速递归达不到目标。多核 Prefill 需独立复测，不能从单行结果外推。

<a id="explain-the-decode-gap"></a>

### 排查 Decode 差距

- **状态处理**。扩展[三层消融实验](../performance/qwen35-performance.md#recurrent-state-ablation)，
  比较只读、透传、布局变化和图内消费的状态更新。检查编译节点有无消除工作。
  FP16 存储配 FP32 运算只作诊断，须验证长期反馈。
- **稠密计算**。固定权重字节数、运算量和放置。比较一个大矩阵向量乘法、
  多个小乘法，再逐步加入归一化和状态操作。测每次调用和每字节开销。
  文件大小除以时间不能代表实测 DRAM 带宽。
- **按头并行**。每个 DeltaNet 头的投影、历史和状态留在所属核，直到输出投影。
  统计初始分发、最终归约和整层耗时，与单核合并图比较。保持累加次序，
  或报告数值漂移。完整请求有收益后再移植到 Qwen4。

仅供规划，混合请求约 2.435 s，历史 Session 约 0.197 s，差约 2.238 s，
其中 TTFT 相差约 1.082 s，其余出现在首次预测之后。长回答可摊薄一次性交接成本，
每步 Decode 仍重复执行。尚无长上下文加速证据。

<a id="four-card-controls"></a>

## 四卡对照

[性能记录](../performance/qwen4-history.md)汇总可比的生成结果和有价值的层测试。
[构建与打包指南](qwen4.md)说明执行程序，[证据索引](../experiments/qwen4-phase-scaling.md)
说明 C512，最初的[配对比较](../experiments/qwen4-decode-investigation-results.md#reproduction)
使用 C128。[流水线](../experiments/qwen4-pipeline-results.md)、
[精度和放置](../experiments/qwen4-decode-results.md)、
[重叠研究](../experiments/qwen4-decode-followup-results.md)与
[关键路径](../performance/qwen4-decode-gap.md)各有不同目标。
[双卡筛选](../performance/qwen4-decode-gap.md#two-card-screen)限定下一个混合方案的范围。
流水线放置用于容纳更大模型。独立请求、已知未来位置和推测解码是不同负载。

<a id="before-any-future-board-work"></a>

## 后续上板前

先读 [AGENTS.md](../../../AGENTS.md)、[存储规则](storage.md)、本机事故台账和相关标记。
保持出厂 CMA 与主 RK3588 设备路径，禁止重启归档队列。使用新的受监护方案，明确唯一板卡
使用者，预先确定预算，验证部署及各核余量，监控内核并检查延迟释放。核对启动记录、
代理身份和映射、占用者、温度、DDR、内核时间线、PCIe 与存储。重启或更换代理后遵循
[冷启代理和热测规则](../../../AGENTS.md#rk3588-and-rk1828)。
新故障、进程卡住或释放失败时立即停机。应用退出不能证明设备已恢复。

保留全部停机限制，包括直接融合、合并单核头图、失败的宽 Prefill 和重复两层的
Qwen4 Session。[W8 联合检查](../performance/context-scaling.md#qualification)
仅覆盖当次启动、图集合和放置。单卡分别通过不能证明联合生成合格。默认设置保持不变。
