<a id="remaining-work"></a>

# 待办事项

[OPT-350M已全平台退役](#np101-model-scope)。在用的六个型号及各自平台见[目录](config/catalog.toml)。
NP101 验证结果见[状态说明](docs/np101-status.md)，执行规则见[恢复指南](docs/np101-recovery.md)，逐次故障记录保存在本机诊断归档中。
本文记录交付内容、依赖和验收范围。任务编号只用于计划引用，不用于命名代码或产物。

✅ 指定范围内已完成 · 🟡 部分完成 · 🔜 可开始 · 🧩 有依赖 · 🌐 需外部条件 · ⏸ 暂缓

## 公共基础设施

CLI 用法见[工作流](docs/cli/workflows.md)，测试与设备限制按[测试说明](tests/README.md)和各平台恢复规则执行。

- [ ] 跨模型或跨部署复用请求时，按现行格式核实模型、分词器、部署身份和历史语义。
  遇到确需使用的旧 TSV 再单独转换，证据不全时不得视为已验证。

<a id="runtime-validation"></a>

### Rust执行器的后续验证

已验证范围见[运行时说明](docs/inference-runtime-plan.md)。优先复用与当前配置一致的模型包和参考结果。

- [ ] NP101 SoC按[短请求结果](docs/np101-status.md#rust-soc)补测Qwen的多词解码、非整块输入和两轮续写对照。
  保留16 / 8的准备阶段内存限制，暂缓处理。EP硬件验证暂缓。
- [ ] 按[UINT8离线检查](docs/np101-status.md#rust-uint8)复查内存计划和设备恢复状态。
  先验证M16，再用同一条96输入、16输出请求比较混合宽度原图和18层OpenCL图。
  分别记录预填充、首词、吞吐、状态偏移及内存峰值，保留严格数值检查结果。
- [ ] RK1828按[模型比较顺序](#rk1828-model-comparison)检查受影响的纯SpecFerry路径，
  覆盖Qwen的递归状态与专家路由，以及Gemma4的跨层读取和输出分片。复用同精度、同请求的验收记录。
- [ ] 发布性能比较前核实硬件、精度、请求和执行程序版本，分别测量准备、预填充和解码。

<a id="fpga02-memory-and-np101-ep-follow-up"></a>

## fpga02 内存检查及 NP101 EP 后续工作

- ✅ 经操作人员批准，fpga02 已于 12 月 18 日恢复正常调度。CPU2 限制仅适用于此前的通宵任务。
  重启后（启动 ID `71b1bcbc`），四个 EDAC 控制器的计数初值均为零。保留此前 CPU1 B1 的记录，供可纠正错误再现时比较。
  2026-12-17，在绑定节点 1 复制检查点期间，已纠正读错误计数由 188982 增至 189181，停止后继续增至 189959。未纠正错误计数始终为零。
  固件未给出 P2-B1 容量，需单独检查。
  保留 `~/models/SpecFerry/work/overnight-2318/evidence` 和同级 `sources` 下复制失败的文件及日志。
- 在 fpga02 从 9 月 7 日至 12 月 17 日的系统日志中，有一次内存与 NP101 端点（EP）异常的报告时间很接近。
  9 月 30 日 12:18:03 CST，启动 ID 为 `126a6572`，P2-B1 在单调时钟 85240.8427 s 处报告 235 个已纠正读错误。
  内核在 85240.8653 s 无法处理页 `0x7f7f471`，附近第一条 EDMA 超时记录出现在 85240.9955 s。
  这些是报告时间，操作开始时间未知，未确认 DMA 页匹配。38 次出现加速器相关错误记录的启动中，仅三次同时记录到内存异常。
  15 次含 Oops 或页故障特征的启动中均未匹配到内存异常。当前 P1-B1 错误发生时未进行 EP 测试。
  检查时 `af:00.0` 未绑定驱动，也未启用总线主控，上游插槽报告不支持热插拔。断电维护时检查两条 B1 路径。EP 继续停用，保留 SoC 标记。

<a id="retired-rk1828-models"></a>

## RK1828 已淘汰模型

保留[OPT-350M实测](docs/archive/rk1828-opt-comparison.md)、[其他淘汰模型的证据](docs/rk1828/models/model-portfolio.md#retired-models)和全部故障标记。NP101的处理见[模型范围](#np101-model-scope)。

<a id="rk1828-model-comparison"></a>

## RK1828 模型对照

[基线版本](docs/rk1828/models/whole-model-coverage.md#push-1-release-checklist)已合并。范围内的请求都有释放记录，保留所有停用限制和历史证据，暂不扩大覆盖。

1. **检查 CLI 与原生执行器。** 保留[选定请求](docs/rk1828/performance/context-scaling.md#release-coverage)、
   [功能对照](docs/rk1828/models/model-portfolio.md#feature-transfer-review)、[质量警告](docs/rk1828/models/model-portfolio.md#decoder-quality-screen)和[容量排除项](docs/rk1828/models/whole-model-coverage.md#push-1-release-checklist)。
   保留 12 月 20 日的 ACK 停用限制、数值诊断和事故记录。
   - [x] 构建 RK1828 两个 Release 程序，核对 CLI 输出与历史实测。
   - [x] 在 fpga03 编译小型投影，验证发布包，在隔离的检出目录恢复中断传输。
   - [x] Gemma4-12B 的[受监护实机对照](docs/specferry.md#后端实现对照)中，两个适配器多次输出的 ID 和停止条件一致，
     延迟释放检查通过。复用 Qwen4 既有对照。队列重排和跳过原生执行的行为由模拟监护程序测试。
   - [x] 用默认设置和纳入版本管理的模板检查 CLI。发布时排除私有路径和板端监护程序。
2. **缩短测量周期。** 依照[实施与验收方案](docs/rk1828/performance/benchmark-turnaround.md#five-changes-after-push-1)。
   - [x] 对照 12B Session 和 Qwen4 的[限量合组](docs/rk1828/performance/benchmark-turnaround.md#first-implementation-after-baseline-publication)与单独请求，保留单独运行的对照。
   - 在各适用适配器上对照单独运行，验证合组、逐请求上限及完全重复请求的筛查。
   - 串行对照通过后，再评估单卡隔离并发和 Decode 状态恢复。正式生成仍须独占设备。
3. **两项完成后**，确认测量周期改动有效，再开展[执行效率研究](#rk1828-execution-efficiency)。
   既有基线和安全检查独立保留。
4. **跨容量复用。** 按[复用顺序](docs/rk1828/models/whole-model-coverage.md#reuse-across-context-lengths)实施。
   对 [Gemma4-12B](docs/rk1828/models/whole-model-coverage.md#gemma4-12b-node-headroom)，保留 W6 C2048 和 W8 C1024 对照。
   解决[每核与单卡限制](docs/rk1828/models/whole-model-coverage.md#gemma4-12b-w8-c2048-pilots)后再测 W8 C2048。
   - 局部 KV 仅保留滑动窗口加必要的分块重叠区。全局注意力保留完整容量。
     跨窗口时检查位置、掩码和状态。
   - SDK 允许时，在顺序层间复用生存期不重叠的 IO 缓冲与工作区，确认底层存储共用后才计一次。
   - 如仍有必要，把注意力和 FFN 分开放置，计入交接和同步开销。
   - 最后才考虑动态加载层。重载时间计入请求总时长。
   - 采用前逐项与对应的同一精度对照比较。检查原生 Session 的 KV 设置，
     解释 [E4B 端口膨胀](docs/rk1828/performance/context-scaling.md#e4b-cache-and-graph-memory)，依次限制局部历史、试验权重共享和全局 KV 分块。
     对 [E4B 精度排序反转与首次 M1](docs/rk1828/performance/context-scaling.md#e4b-precision-reversal-and-first-m1-step)，在同条件下比较 W6/W8 层图，
     检验首次 M1 能否复用有效 KV 行。无论在哪个阶段刷新，都要计时。
5. **多宽度后续工作。** [双宽度容量试验](docs/rk1828/models/whole-model-coverage.md#weight-sharing-and-common-subgraphs)列入基线系列。
   当前运行时不支持[调用方提供绑定](docs/rk1828/models/model-portfolio.md#one-weight-allocation-for-two-widths)。前两项完成后再单测二进制分解的尾块。

<a id="parallel-session-investigation"></a>

### 并行开展的 Session 调查

分别记录包是否可用、本地转换、内存准入、受监护加载、完整生成和输出质量。
原生配置与同条件对照分列，不借用其他模型的比值。

- **Gemma4-12B。** [本地 C1024 和 C2048 Session](docs/rk1828/models/model-portfolio.md#gemma4-12b-local-session)已完成双卡对照。
  Firefly C40960 仍停用。同条件对照须匹配卡数、KV 精度与输出头。
- **Gemma4-14B-A4B。** [转换器检查](docs/rk1828/models/whole-model-coverage.md#gemma4-14b-a4b-first-screen)发现适配器不匹配。
  完整转换前须验证两种注意力的层输出及路由。
- **Qwen4-9B-A3B。** 已完成[归档形状对照](docs/rk1828/models/whole-model-coverage.md#qwen4-9b-a3b-session)。
  保留[双层设备路径的停用限制](docs/rk1828/experiments/qwen4-decode-investigation-results.md#official-llm-session)，不得重试。
- **其他对照。** 复用 0.8B 本地转换结果、已验证的 E4B 和 Qwen3.5-9B 厂商包。
  单独检查本地 W6 转换。

<a id="gemma-resident-prefill-and-short-tails"></a>

### Gemma 常驻预填充与短尾块

- 以[尾块实测](docs/rk1828/performance/context-scaling.md#resident-prefill-and-short-tails)为基线，分别测首词元等待时间（TTFT）和完整请求时间。
  改交接方式后，复查受影响的行与自由生成。
- 排查 Decode 变慢时，先固定输出头布局，对照仅含 M1 的放置。
  分开测量首次历史刷新、M128 图同时常驻的稳态开销，以及输出头从 4 片增至 8 片的影响。
- 即使权重不能共享，也保留[尾块二进制分解试验](docs/rk1828/models/whole-model-coverage.md#multiple-graph-widths-and-binary-tails)。重复使用 M128，
  按余数的非零位选 M64/M32/M16/M8/M4/M2/M1。与补齐、M1 短尾、少量固定宽度及
  支持动态倍数的基础块对照。计入图常驻、状态传输和稳态 Decode。
  分清设备权重共享、[跨块共用图](#llmnpu-methods-to-revisit)及临时存储复用。

<a id="rk1828-shared-runners-and-length-regression"></a>

## RK1828 共用执行器与长度检查

改模型适配器前先查 [C512 对照与构建说明](docs/rk1828/performance/context-scaling.md)。报告保留 C128 原始快照、固定请求 ID、
贪心终止条件和输入容量。保留历史队列及[特定负载的停用限制](docs/rk1828/deployment/inference-roadmap.md#before-any-future-board-work)。

1. C512 下检查保留和回放的历史，覆盖不满一块及非零 KV 偏移。独立请求间重置不能覆盖此情形。
2. 保留 C1024 离线检查。编译更大图前重估每核工作区、更新绑定上限，
   验证覆盖全长且有足够续写的请求。只测最后一个位置仅验证一次预测。
3. 新检查点先由适配器定义几何尺寸、EOS 策略、状态精度及布局。各精度、放置独立验收，
   共用注册、IO 和报告代码。

<a id="rk1828-qwen35-08b-decode-gap"></a>

## RK1828 Qwen3.5-0.8B 的 Decode 差距

对照条件见[推理路线图](docs/rk1828/deployment/inference-roadmap.md)，基线见[测量记录](docs/rk1828/performance/qwen35-performance.md)。

1. 结合[行交换证据](docs/rk1828/performance/qwen35-performance.md#repeatability)，离线检查第 21 层前段的编译分行、填充和临时张量生存期。
   保留数值异常的停用限制和事故原始记录。扩大应用前要求 FP32 状态、重置与首次 Decode 可重复。
2. 通过后再测混合宽度预填充。固定 C512 注意力容量及 EOS 策略，
   分别比较每块有效词元数、三角求解粒度和核放置。
3. 固定历史，分测递归状态与稠密投影。评估输出头放置时接上完整下游层。
   在未参与调优的提示和保留历史上都要有端到端收益。

<a id="rk1828-qwen-recurrent-precision"></a>

## RK1828 Qwen 递归精度

实现连续两个完整预填充块及随后单词元步骤都保留 FP32 DeltaNet 状态的设备路径。
修正后复核归档的双块续写及 C128 完整生成，再验证 C512 生成和重置。
同一晚餐请求的 C128 M1 完整生成已有诊断时间，贪心输出匹配。
递归状态和 logits 异常值见 [RK1828 Qwen 对照](docs/rk1828/performance/qwen.md)。

校准 W8A8 用于整个解码器前，须恢复留出样本的贪心输出，减小早期实测的递归与隐藏状态误差。
专用 LLM 路径还需要转换器支持可用的校准流程。见[固定输入和生成对照](docs/rk1828/performance/qwen.md#where-static-w8a8-preserved-the-answer)。

<a id="rk1828-rust-and-c-host-comparison"></a>

## RK1828 Rust 与 C++ 主机端对照

将[已完成的投影对照](docs/rk1828/deployment/qwen4.md#rust-projection-runner)扩至四卡调度。固定请求、SDK、放置、图绑定、同步和 Release 构建。
核对输出 ID、预热后调用耗时、TTFT、输出速率及首词元后的 Decode。
统计行数时分列共用 C++ 代码、手写绑定和功能等价的驱动代码。

<a id="rk1828-four-card-qwen4"></a>

## RK1828 四卡 Qwen4

参照[性能记录](docs/rk1828/performance/qwen4-history.md)及[上板规则](docs/rk1828/deployment/inference-roadmap.md#before-any-future-board-work)。保留已验证的 W8A16 路径。
W4A16 作为独立候选，使用自己的参考。[晚餐回答存档](docs/rk1828/experiments/qwen4-decode-results.md#w4a16-qualification-and-fixed-histories)说明，仅与 BF16 前缀匹配不足以判断质量。

<a id="next-runs"></a>

### 后续实验

用同一 M1 执行器回答两个问题。优化调度对 W4 与 W8 的收益是否相近，少驻留一些图能否加快
其余工作线程？可并行准备 W4 和 W8 L7 回放。单个控制器独占板卡，串行测量。
固定 W6A16 词表头、主机 FP32 递归、CPU 亲和性 4–7 及提示 ID。结果须经复核才能采用。

| 顺序 | 工作 | 判断依据 |
| --- | --- | --- |
| 1. W4 C128 | 复用两个各含 94 张图的包。先验证 W4 优化版 M1 调度，再与 W8 比较。 | 分离精度和调度影响，无需编译模型。 |
| 2. 减少上下文 | 从 C512 的 W8 L7 精确合图开始，再加回一个闲置上下文。 | 看未改线程是否受益。正确且有希望的合图再测生成。 |
| 3. W4 C512 | 分别验证紧凑 KV 与 DeltaNet 合图。对应产物可用后以 W4 重做 L7 对照。 | 既比较同条件配置，也比较各精度下已验证的最佳部署。 |

**1. 调度与精度。** 保留 W4 命令行对未验组合的限制。复用 W8 布局前用隔离执行器检查
W4 实际核掩码、绑定长度、步幅、预留输出空间、每核工作区和 DDR。
遵守第 9 层既有放置限制。W8 已通过释放检查，四卡 W4 仍须独立验证。

- 每种精度都从[已验证的四工作线程对照](docs/rk1828/experiments/qwen4-decode-results.md#w4a16-qualification-and-fixed-histories)开始，再试[19 对相邻层调度](docs/rk1828/experiments/qwen4-decode-investigation-results.md#four-card-acceptance)。
  后者每卡 5 个工作线程，按范围写 KV 和隐藏状态，提前送入位置信息，
  让 KV 提交和逐层嵌入与其他计算重叠，在设备端交换逐层嵌入历史缓冲区，Decode 用 4 个 CPU 线程。
  两种精度若表现不同，用中间的五线程路径区分调度与直接复用行的影响。
- **各精度内**先比较基线和优化延迟，再比较两个加速比。用同样的 15 个强制续写词元控制生成差异，
  单报 96/16 自由生成。采用前检查 107/16 和保留历史，遵循[计时与采用标准](docs/rk1828/experiments/qwen4-decode-results.md#evidence-and-promotion)。
- 加速差别可重复时，在核数、形状、分组大小与 IO 相同的条件下，用 W4/W6/W8 回放同一投影及
  路由后段输入。检查生成的权重类型、编译日志、图时间、完整时间和输出偏移。
  若支持 W6，须单独生成本地图。不能仅凭耗时接近判断内核。
  [三种 Session 对照](docs/rk1828/performance/qwen.md#fp16-decoder-and-vocabulary-controls)原测的是 Qwen3.5，此处用的是 Qwen4。

**2. 减少一个上下文。** 固定[紧凑 KV 的 M1 合图](docs/rk1828/experiments/qwen4-phase-handoff.md#four-card-generation-with-one-resident-bank)、39 个在途位置和深度 1。
先验证 L7 替换保留紧凑 KV、从 L6 借用的行和 W16 输入混合器。
[L6–7 回放](docs/rk1828/experiments/qwen4-graph-design.md#consecutive-l6-and-l7-decode)只证明了原约定下的等价性。

- A 使用原 L7。B 将注意力核心与后段合为一图。C 在 B 的同卡上多放一张闲置图，
  放置允许时优先选移除的紧凑核心。重置及任何命令均不得触碰闲置图。使用前按各放置核算预算。
- B 与 A 比净收益，B 与 C 比闲置代价。加载活跃图组后交替测 B/C。跟踪 L2–3 和其他未改线程，
  记录图调用、读写、首次放行、发送阻塞和排空。C 与 A 的绑定大小和代码仍不同。
  不能用[闲置对照](docs/rk1828/experiments/qwen4-contention.md#passive-residency)按图数比例推算移除收益。
- 使用 96/16 与 384/16。若删一张图的效果小于波动，只有相邻线程受影响的现象可重复才改试一小组匹配图。
  扩大放置前需计入重置和摊销的准备开销，确认端到端收益超出波动。暂不推广至 10 层。

**3. 容量与图变体。** 复用已验 W4 嵌入、层图和 W6 输出头。
按精度导出 10 个 C512 注意力核心和配套旋转位置表，和同容量未改的 W4 路径比较。
先各试一张紧凑注意力图和一对 DeltaNet 合图，再考虑全部 10 张和 9 对。
扩展原限 W8 的成对编译器，核对替换图精度和来源。缺少 W4 层时禁止默用 W8 图。
复用 [W8 消融结果](docs/rk1828/experiments/qwen4-phase-handoff.md#four-card-generation-with-one-resident-bank)。

<a id="correctness-and-answer-quality"></a>

### 正确性与回答质量

- 算术未变时，在 39/2 下与**同精度**对照逐位核对隐藏行、logits、有效 KV、掩码、
  嵌入历史、卷积及递归状态。检查重置与续写。只比生成 ID 不足以验收调度改动。
- 跨精度保留首个分歧 ID、相对误差、回答原文和路由证据，区分估算的专家集合与实际 ID。
  同义改写不能仅因偏离 BF16 就判错。固定模板、停止规则和输出预算，按任务与参考比较各自完整的贪心回答。
- C512 使用[九个固定提示](docs/rk1828/performance/context-scaling.md#workload)，输入 64/192/384，遇 EOS 或预测到 128 个词元即停。
  分别评估会议与包裹事实、邮件要求、矛盾、重复、早停和截断。逐提示报告失败，
  采用前复核遗漏事实、数字变化和未遵守指令。与定长测速分开。C128 晚餐请求只生成 16 个词元，仅查措辞。

<a id="deferred-work-and-reopening-conditions"></a>

### 暂缓事项与重启条件

| 事项 | 条件与方法 |
| --- | --- |
| 运行时与放置 | 若闲置代价重现，在支持时固定绑定、单改闲置上下文数。镜像目标卡的负载，用[匹配负载探针](docs/rk1828/experiments/qwen4-contention.md#follow-up-probes-pending)分别测图与端口。先查代理与主机代价再判断原因。 |
| 共用关键阶段 | 每次修改后重排 L18–19、L38–39、L10–11 的优先级，带载目标为 19 ms/行。前段拆分成为瓶颈时再查。测 L39 打包输出，保留 38→39 设备行。按当前单步及端点耗时重算[四层预算](docs/rk1828/experiments/qwen4-phase-results.md#four-card-decode-budget)。 |
| 宽预填充与共享图 | 只有提前放行或减少争用足以抵消等待 8 行的代价，才重开 4 个 M8 阶段。[十阶段筛查](docs/rk1828/experiments/qwen4-phase-scaling.md#pipeline-screen)仅作预测。放行变化后分别复测窗口、深度，遵守[放置限制](docs/rk1828/experiments/qwen4-phase-handoff.md#selective-placement-estimate)。 |
| 精度与路由 | 保留第 36、78 行的 [W8 偏移](docs/rk1828/experiments/qwen4-graph-design.md#w8-mixer-drift-across-l37)、L7 排名 8/9 的分差和[位置 108 平分](docs/rk1828/experiments/qwen4-decode-investigation-results.md#where-a-numerical-difference-became-a-routing-decision)。复核留出历史，能读取时核对真实 ID。缩短历史前用另一提示复核 [L3 位置 97 的差异](docs/rk1828/experiments/qwen4-graph-design.md#shared-chunks-and-capacity-crossing)。 |
| 交接与递归 | 固定图和队列比较借行方式。M1 已借行，[M4 选择器](docs/rk1828/experiments/qwen4-graph-design.md#device-input-reuse-on-l47)仅有局部验证。保留 M1 注入缩放。M8 直接门控、分组门控与动态后段仍未验收。完整正确的设备路径胜出前保留 [CPU 更新](docs/rk1828/performance/context-scaling.md#projected-m8-deltanet)。 |
| 多核与混合放置 | 双核 MoE 与借行方案相比，交接须更便宜且精度相当。L30–31 保持本地。收益可覆盖重分配代价后才重开[混合放置](docs/rk1828/performance/qwen4-decode-gap.md#two-card-screen)，保持累加顺序。 |
| Session 与调度 | 完整转换 Session 前先解决单行派发与流式片段精度。暂缓自动调度、状态提交融合和跨平台分组。 |

[共用长度检查](#rk1828-shared-runners-and-length-regression)、[Qwen3.5 工作](#rk1828-qwen35-08b-decode-gap)、[递归精度](#rk1828-qwen-recurrent-precision)
及 [Rust/C++ 对照](#rk1828-rust-and-c-host-comparison)各自独立推进。

<a id="rk1828-execution-efficiency"></a>

## RK1828 执行效率

**待 Push 1 发布且[五项测量周期改动](docs/rk1828/performance/benchmark-turnaround.md#five-changes-after-push-1)评估完再开始。**
先记录采纳的改进和否决其他方案的证据。对照已发布基线和同条件下最快的正确实现。
目标是在某个实测阶段提速 10 倍。先判断关键路径上哪些工作可能让该阶段耗时减半。
预填充和 Decode 分测。Session 差距可启发假设，不能据此认定具体内核或可实现的加速比。

用 [Gemma 对照](docs/rk1828/performance/context-scaling.md#gemma-width-capacity-and-placement)分离容量、宽度和放置的影响。改变常驻图组时固定 M1 图和输出头放置。
同一输入分别设置长短输出上限，单计准备耗时。预填充先分别改变历史复用和
[llm.npu 形状选择](#llmnpu-methods-to-revisit)，再组合试验。根据[已测阶段限制](docs/rk1828/performance/context-scaling.md#e4b-phase-limits)，Decode 优先检查图调用与完成等待。

<a id="four-black-box-experiments"></a>

### 四项黑盒实验

选真实投影和下游计算，测 M1 和一种多行宽度。复用已有探针。先单改一项，再测交互作用。

| 优先级 | 假设 | 同条件对照 |
| --- | --- | --- |
| 1. 算子映射 | 等价表达可能触发不同的编译路径。 | 在 RK1828 上比较支持的线性层、矩阵乘法和等价 1×1 表达。固定权重、缩放、布局、行数、核数和放置。W4、W6、W8 分测。 |
| 2. 形状敏感性 | 分块或对齐边界可能使延迟突变。 | 测可疑边界两侧相邻维度。固定有效工作量，比较等价变形和填充布局。计入转换、填充和下游计算，先试 [llm.npu §4](#llmnpu-methods-to-revisit)。 |
| 3. 融合与设备数据流 | 去掉图边界可能省去中间结果写回或同步。 | 核配置相同时比较分图、设备常驻交接及合图。分别测端口分组、紧凑 KV 输出和合图的收益。判断是否源自融合前先查编译报告。 |
| 4. 多核扩展 | 切分和同步开销可能抵消计算收益。 | 固定图边界，比较原生 1/2/4/8 核与显式切分。计入派发、传输、等待、负载不均和归约。把最佳放置与融合对照交叉测试。 |

执行[分级验证](docs/rk1828/performance/benchmark-turnaround.md#choose-a-test-tier)。采用前核查输出、活跃状态、布局及内存。图执行与完整上下游路径分开计时。
保留全部图停用限制。记录负结果、盈亏平衡尺寸和重启条件。
根据可见的图、形状、精度及放置特征拟合小型延迟模型。自动选择前，
在未见形状和第二个模型上用实测候选结果检验其选择。

<a id="where-to-apply-the-results"></a>

### 结果用途

- **有效计算。** 优先测 Qwen 多行因果预填充。跨连续递归层和注意力层比较 M64 与 M128。
  分测 CPU 转换和状态更新，再对照[单层结果](docs/rk1828/performance/context-scaling.md#qwen35-9b-first-recurrent-layer)评估分块 DeltaNet 与设备递归。
  Decode 分开测首次 M1 历史刷新和稳态 M1。
- **未用容量。** 独立改变编译容量 C、实际历史 H 与查询宽度 M，交叉比较。
  KV 分块或调整局部窗口前先做[同条件注意力对照](docs/rk1828/performance/context-scaling.md#attention-capacity-and-layout)。区分掩码覆盖的运算与图内 IO。
  扩大测试前估算整个请求的收益。
- **历史复用与调度。** 对聊天、改写和文档追问分别改变保留历史、新输入及输出。
  对照从头计算前缀与复用现有 KV、递归状态。图常驻、填充、宽度切换和状态刷新
  在实际发生处各计一次。比较单宽度、M1 短尾、少量宽度（含 2 的幂）及[跨块共用图](#llmnpu-methods-to-revisit)。

<a id="llmnpu-methods-to-revisit"></a>

## 待复核的 llm.npu 方法

每组实验结束后按[工程与研究约定](AGENTS.md#rk1828-engineering-and-research)复核。依据观测到的限制，从 Xu 等的
*Fast On-device LLM Inference with NPUs*（ASPLOS 2025）中选择一项匹配的方法。
每个里程碑都复查以下选项，新实验留到[执行效率研究](#rk1828-execution-efficiency)。

| 观测到的限制 | RK1828 上优先尝试的方法 |
| --- | --- |
| E4B 窗口有界，端口仍随容量增长 | 完成[端口与窗口检查](docs/rk1828/models/whole-model-coverage.md#reuse-across-context-lengths)后，比较 §3.2 的查询块共用图与独立 KV 分块。分计填充、活跃内存、归约及逐块调用。 |
| 不同长度需要填充或重复权重 | 试 §3.2 的跨块共用图。各块共用固定宽度的线性层和归一化图，注意力按历史长度定制。计入填充、图常驻及状态迁移。 |
| 有就绪任务时 NPU 仍闲置 | 试 §3.4 的乱序调度。按依赖选择就绪子图，与相同图顺序执行对照。保持因果 KV 关系和 DeltaNet 递归顺序。 |
| 运算量相同的线性内核较慢 | 试 §4 的等价张量形状。核查输出，计入布局转换和完整下游计算。 |
| 值得继续的 W8A8 路径受精度限制 | 待量化列入范围后，试 §3.3 的异常值旁路计算（Shadow outlier execution）。 |

以当时已验证的最佳 SpecFerry 路径为对照。除待测变量外，匹配模型、精度、请求及放置。
分列冷启动准备、TTFT、Decode、端到端延迟、内存与质量。部分复现注明改编范围。
论文的主要实验用 Qualcomm NPU 预填充、CPU 解码。

<a id="code-organization"></a>

## 代码组织

[开发指南](docs/development.md)说明公共推理逻辑、设备适配和主机工具之间的关系。
NP101的EP与SoC设备接口仍在`framework/devices/np101/api/`。得到厂商中间表示（IR）的
实际接口后再决定哪些功能可以复用。

公开发布前仍需确认许可证和第三方材料的再分发权。

<a id="np101-model-scope"></a>

## NP101模型范围

OPT-350M已全平台退役。NP101继续使用Qwen3.5-0.8B。Gemma4-E2B的纯文本常驻方案
超出当前设备池预算，重新评估的条件见[模型评估](docs/np101-model-scope.md)。

<a id="recommended-execution-order"></a>

## 建议执行顺序

RK1828 遵循[模型比较顺序](#rk1828-model-comparison)。
NP101 优先[改善 Qwen SoC 性能并缩短实验周期](#qwen-soc-performance-plan)。暂缓目标模型调用、RPC、协同推理、树形候选和更长上下文。
使用外部给定的纠正决策无法测量目标模型接受率。

已有[长请求及会话记录](docs/np101-status.md#complete-block-conversation-and-bounded-repetition)和
[本地纠正记录](docs/np101-status.md#local-endpoint-correction)。新执行器的补测范围见[后续验证](#runtime-validation)。

正式路径继续停用 DeltaNet 拆分投影和共享投影。独立状态、映射交接、单独提交和仅用 M1 做递归都未消除卡死。
保留证据及原模型，只有在提出能区分可能原因的假设或获得新 SDK/IR 支持后再研究。

SoC短请求验证后，性能对照优先复用Qwen输入96个、输出16个token的请求。
每个优化步骤至多尝试三种有证据支持的候选，均无收益时停止。暂停小规模输出头分组、CPU状态复制和固定行复制实验。先保证完整执行，再考虑性能。

<a id="qwen-soc-performance-plan"></a>

### Qwen SoC 性能计划

仅使用[常驻 UINT8 模型](docs/np101-status.md#uint8-projection-and-ffn-baseline)作为性能基线及回退目标。
FP16 只作数值参考。固定 C128、96 个输入、16 个输出，使用相同的量化标定。
目标为整模预填充中位数低于 **5.00 s**，争取达到 3.50 s，SYSTEM 采样峰值不超过 1450 MiB。
同时保持解码速度和回答质量。分开记录设备对照、CPU 数值验收和实际回答的结果。

已完成主机快照比较、整块归一化、非零历史下的状态与递归开销测量，以及
[M32 DeltaNet 与 M16 注意力的整模对照](docs/np101-status.md#qwen-u8-mixed-results)。
保留[现有量化方式](docs/np101-status.md#why-the-projection-path-changes)及 M16 回退。
首层或五层测试只作筛选。未启用计时探针的整模测试每种配置至少三次。

| 顺序 | 预填充工作 | 判断依据 |
|---|---|---|
| 1 | 仅在单层卡死复发时定位调用。 | 复位后带打点的两版均完成，原对照第 4 轮卡死未复现。保留调用记录，复发时核对未返回的入口与内核时间线。 |
| 2 | 核对混合宽度下的回答质量。 | 四项乘加、末层省算和二维 K 已测，96 行达到时间与内存目标。首块前补零的 49 行回答漏了一项要求，保留 M16。 |
| 3 | 评估非整块及解码的额外成本。 | 96 行投影的单层设备占用较高，未见速度优势。注意力输出合批送 FFN 仅在整块更快，暂不扩大。 |
| 4 | 暂缓将跨图缓冲复用扩至整模。 | [首层对照](docs/np101-status.md#qwen-u8-delta-profile)中每 96 行交接省约 6 ms，两版均有状态舍入差异。保留真实状态，暂缓动态交换。 |
| 5 | 测同一进程内多个线程和独立上下文（Context）的协作。 | 先完成同一上下文两图排队的对照，再按下述步骤比较固定工作量下的总耗时和通信开销。 |

#### 驱动调度与同步（待测）

- [ ] 优先拆分 WaitSignal。按同一事件的提交、硬件中断、驱动通知、信号唤醒和用户线程返回
  分段计时。先验证事件标识和复用规则，再抽样写入内存，做关、开、关对照。
  中断前的时间包含排队及执行，不能全部算作可消除的同步开销。
- [ ] 结合下方多线程实验，分别验证命令提交与设备执行重叠、独立图异步流水及多核调度，
  以设备执行重叠证据和端到端收益为准。
- [ ] 检查驱动资源管理，记录未完成事件峰值、槽位复用和释放边界。只有积压与故障有关时，
  再试自适应背压。分开比较无检查、只检查、检查并限流，记录触发率、等待、吞吐、
  尾延迟及连续运行失败率。不得在持有完成路径所需的锁时等待。

#### 多线程预填充实验（待测）

参考[常驻多图并发与投影拆分实测](docs/np101-status.md#sustained-soc-fp16-and-device-copy-measurements)。
大卷积图并发曾提高总吞吐，单次投影切成多张小图却变慢。优先并行已有的独立计算。

1. 单进程内先串行准备两张独立小图，每个工作线程独占一个上下文和一套缓冲区。
   比较两图串行、同一上下文排队、双上下文同步调用。固定总工作量，交换顺序，
   从同时放行计到两图都完成。检查结果、资源释放、内核及内存峰值。
2. 若有稳定收益，用 CPU 双缓冲传递数据，记录生产、搬运、等待和消费时间。
   消费完成前不得覆盖缓冲区。只有 SDK 明确支持跨上下文共享与同步时才测设备端共享。
3. 以 18 层合并矩阵乘版为对照，先在首层连续处理三个 32 行块。核实输入就绪、
   卷积历史及递归依赖，再尝试下一块投影与当前块递归并行。上一块 FFN 参与并行前，
   先拆开并计入状态提交。核对块末状态和接回 M1 的输出，再考虑多层和整模。
   按上下文分别计入权重、工作区和通信缓冲。总耗时无明确改善就停止扩大。

不并行验图，不跨进程，不让多个线程同时修改同一图。多线程实验也由单个受监督负载完成。

按[恢复指南](docs/np101-recovery.md)串行上板。离线排除超预算配置。保留已有数值失败记录，区分新旧错误。等待瑞芯微结果，暂缓解码优化。
仅当联合内存方案满足预算时再评估[分组解码](docs/np101-status.md#four-layer-qwen-decode-graphs)。

**中长期工作（优先级 7 起）。** 暂缓更大规模的回答质量测试、更长上下文和耐久性测试、内存映射调整、更底层的 IR、独立故障研究、EP 探索、交互服务、目标模型集成和发布工作。
继续执行必要的正确性和恢复检查。近期重点是量化、预填充和缩短实验周期。

<a id="shorten-the-experimental-cycle"></a>

#### 缩短实验周期

- 条件一致时复用不可变输入、历史、对照和参考结果。用源权重、布局、精度、校准、编译器和 SDK 标识编译产物。只重建变更的层。并行处理 CPU 工作和编译，设备每次只运行一个负载。
- 分别记录构建、传输、部署验证、初始化、推理和释放。复用已验证且未变更的部署包，完整验证变更后的部署。保留每次运行的健康、超时、释放和观察检查。
- 在一个准备就绪的模型上分组执行兼容请求，并显式重置。不得重新计算时限。分别测量重置和清理耗时。保留冷启动对照。
- 初筛只运行一次即可淘汰明显退化的方案。仅对最终候选重复做无跟踪测量，条件允许时交替执行。至少进行三次条件可比的运行，报告中位数和范围。环境一致时复用已有对照。报告中保留诊断失败记录。

<a id="evaluate-answers-separately-from-arithmetic"></a>

#### 分别评估回答与数值运算

参考修订版 `6ada157` 中 `docs/rk1828-whole-model-coverage.md` 和 `docs/rk1828-model-portfolio.md` 的瑞芯微评审方法。
分别记录执行完整性、任务质量和速度。

- 保留现有同精度回归检查，以及状态连续性、重置、有限值、有效长度和停止原因检查。发现状态过期或损坏时立即排查。不得为实验放宽默认验证要求。
- 改变精度时，记录首个不同 token、文本、截断和固定历史误差。若生成的输入已不同，不应按历史相同的条件比较后续状态。仅出现同义改写或有限数值超出容差时，不一定要中断性能初筛。
  区分诊断结果与正式数值验收。
- 复用 20 项短任务，其中五项留作独立评估。使用相同模板和贪心策略，与任务目标和 UINT8 基线比较。保留 FP16、BF16 参考用于数值检查。
  分别统计事实遗漏、数字错误、指令执行失败、重复、格式问题和与基线共有的错误。检索及写作任务应检查直到自然终止或达到相同上限的完整回答。16 个 token 的片段只能检查措辞。
  校准数据与评估提示词分开。
- 建议采用以下初筛规则。若出现新的关键错误，或 20 项任务中额外失败超过一项，须在采用前复核。不能以小样本声称统计等效。
  等速度快的候选确实出现明显质量损失后，再考虑异常值平滑、分通道调优和逐层敏感性测试。

<a id="s6-qwen-deployment-sessions-and-capacity"></a>

## S6 Qwen 部署、会话和容量

| 编号 | 状态 | 后续工作与验收 |
|---|---|---|
| S6.4.1 | 🟡 已有文本比较 | 统一草稿模型和目标模型的分词器、模板、序列结束（EOS）行为及实际生效的生成策略。四个独立回答的相似度不能代表推测解码接受率。 |
| S6.4.2 | ⏸ 备选模型 | 仅在容量或性能不达要求时，根据精度、算子和分词器兼容性重新评估。不自动下载。 |
| S6.1–2 | ⏸ 长上下文与稳定性 | 原执行器已测512个位置和有限次数重置。按需再测1024个位置与数小时常驻，核对递归状态、KV、内存峰值及释放。 |
| S6.3 | ⏸ 常驻服务 | 有集成需求时再提供轻量命令行服务。跨请求批处理和并发暂缓。 |
| S6.5 | 🟡 对话续接 | [已有两轮对照](docs/np101-status.md#complete-block-conversation-and-bounded-repetition)仅覆盖原执行器。保留模板和准确前缀，按[后续验证](#runtime-validation)补测。 |

<a id="s7-correction-collaboration-and-tree-candidates"></a>

## S7 纠正、协同与树形候选

| 编号 | 状态 | 后续工作与验收 |
|---|---|---|
| S7.1–2 | 🟡 本地纠正 | [Rust接口](docs/endpoint-correction.md)已实现。恢复此方向时，先复测零接受、部分及全部接受，核对重放后的递归状态和KV。检查点与局部重算暂缓。 |
| S7.3.1 | ⏸ 目标模型基线 | 核实模型、量化方式、执行后端、并发度、输入输出长度和吞吐。量化改变后重新测量接受率，不能沿用 BF16 假设。 |
| S7.3.2 / S7.3.2.1 | 🧩 先完成纠正循环 | 从四个草稿候选开始，有收益时再增至八个。测量平均接受长度、零接受率，以及草稿、验证、通信和回退开销。根据匹配的 NP101 模型推导收支平衡点和加速阈值。 |
| S7.3.3 | 🌐 待目标模型验证就绪 | 使用相同请求和策略，比较仅运行目标模型和协同执行的 TTFT、解码及端到端时间。加入 DGX 本地运行草稿模型的基线。 |
| S7.4.1 | ⏸ 树结构设计 | 为单模型树定义 token、父节点、深度、分数和节点数上限，检查贪心输出头以外的 top-k 能力及成本。 |
| S7.4.2 | 🧩 先实现状态回退 | 共用一套权重，逐路径复用前缀。核算递归状态、卷积历史和 KV 快照及临时内存峰值。不能预设支持存储别名或并行。 |
| S7.4.3–4 | 🌐 待目标模型树验证就绪 | 定义树形掩码、位置、接受路径和混合递归状态。固定候选预算，比较链和小树。逐路径顺序验证不能算作并行树验证。 |

<a id="s3s4-memory-and-lower-level-interfaces"></a>

## S3–S4 内存与底层接口

| 编号 | 状态 | 重启或继续条件 |
|---|---|---|
| S3.1 | 🟡 已可统计用量，SDK 内部存储不透明 | 对每个新候选记录应用权重、副本、状态和 SYSTEM 实际峰值。仅凭文件大小不足以判断内存占用。 |
| S3.2.1–3 | 已停止外置OPT前馈层权重实验 | 公开的滤波器端口未保留动态权重语义。改用MatMul结果正确但速度慢。 |
| S3.3 | ✅ OPT 共享输出及 FP16 已验证 | Qwen 递归状态需单独处理，不得直接降为 FP16。 |
| S3.4 | 🟡 按需扩展Qwen上下文 | 先测算状态预算和负载价值，不预设KV占用最大。OPT C1024未测，已取消。 |
| S4.1–2 | 🌐 需要有效的观测接口 | 区分提交、执行、完成等待和内部搬运。明确计数器单位、时钟、覆盖范围和测量扰动。旧 SoC VPD 性能分析严重干扰执行，CPU perf 无法展示 NPU 流水线。 |
| S4.3 | 持续进行 | 每次卡死、直接内存访问超时和存储故障均独立记录。没有新假设时不重复卡死实验，不能仅凭静态 Delay 分支断定根本原因。 |
| S4.4 / S4.4.1 | 🌐 厂商 IR | 明确 IR 层级及导入导出、编译执行、内存和可观测性约定。先对一个未修改的层做往返转换，再试一次局部修改。了解实际接口后再选基础设施。 |

<a id="s8-environment-and-recovery"></a>

## S8 环境与恢复

| 编号 | 状态 | 适用范围与限制 |
|---|---|---|
| S8.1 | ✅ 11-10 断电重启后对照通过 | 六张量 IO 和三输入解码器对照通过数值、释放、完整内核及 10 s 观察检查。保留旧事故记录，存储故障的根本原因仍未查明。 |
| S8.2.1–6 | 🟡 已比较布局，长请求故障未解决 | Linux 使用 512 MiB 时，2304 和 1792 MiB 内存池均出现长请求失败。优先在 768 MiB / 2048 MiB 下运行 Qwen。不重复无法区分不同假设的比较。 |
| S8.3–4 | ⏸ | 全池和 DLA 覆盖、v106 内部审查均需有新需求或匹配 SDK 的证据。 |
| S8.5.1 | 🔜 离线确认 | 确认第二段 DDR 的所有权、CPU/NPU 可访问性及普通张量分配约定。排除内存映射 IO、固件和保留区间。 |
| S8.5.2–4 | 🧩 已识别区域且主池稳定后进行 | 保持主池不变。先测 4 MiB 分配、读写和释放，再测小规模跨池计算，最后测 16/64 MiB 真实权重。不得填满主池来强制分配、跨越保留空洞或绕过预算。 |
| S8.5.5 | 🌐 需要更多 DDR 或新配置 | 在可见的 3 GiB 窗口内，即使 Linux 只用 512 MiB 且尾部未知的 248 MiB 空间全部可用，也仅约 2.49 GiB。要达到 2.7 GiB 还需更多证据。首版禁止单张量跨越不连续区域。 |

按[恢复指南](docs/np101-recovery.md)复用已有对照，不恢复已删除的卷积检查。
SoC卡死后先暂停队列，安全复位并验证恢复后续测。复发时先排查，保留可独立执行的实验。
TF卡单独超时先等待复查。准备和推理分别计时，运行中不延期。

<a id="closed-or-deferred-investigations"></a>

## 已结束或暂缓的研究

| 编号或方向 | 决定 |
|---|---|
| S1.1–3 | 批量卷积选词有收益。FFN Verify 缓存已停用。不再扩大卷积覆盖。 |
| S1.4 | 融合图初始化失败，等待新 SDK/IR。 |
| S2.1–4 | KV 输出已优化。注意力布局和选择性转置–GEMM–转置（TTGT）未取得稳定收益。不主动调查历史性能漂移。 |
| S5.1–2 | 已采用嵌入和读取组织方案、部署校验和及启动时元数据检查。预取与 CPU 工作重叠未带来稳定收益。 |
| S5.3 | 并行 Verify 尚未验证线程安全和共享预算，不作为默认方案。 |
| 多请求批处理、训练 | 暂缓。每次仅使用一个端点并执行一个请求。 |
