<a id="np101-sdk-and-driver-findings"></a>

# NP101 SDK 与驱动调查结果

本文记录未满足的要求、结论适用范围和证据。已验收模型和性能见[状态说明](np101-status.md)，执行前提见[恢复指南](np101-recovery.md)，
现行命令见[测试说明](../tests/README.md)。这些历史观察不应直接用作自动复现清单。模型通过验收也不能说明驱动问题已解决。

`v105/v106` 分别指配套的 1.0.5/1.0.6 驱动和 SDK，不能按模块打印出的版本字符串识别。
历史库位于 `/usr/lib/ljmicro`，galcore 源码版本为 `F53A3E6EFBB7D0FD7D4617C` / `8D46803809F15FA0FD98A92`。
证据中记录了启动实例、命令、二进制文件和库的哈希值及内核日志的时间范围。下文保留了已停用的卷积和带偏置 FCL 对照的历史参数，不得据此重建这些对照。

FCL 指全连接层，NBG 指离线编译的网络二进制图（Network Binary Graph），EDMA 指日志中的直接内存访问路径，SG 指分散/聚集，RSS 指主机常驻内存。
应用层逻辑偏移不能视为设备物理地址。

<a id="construction-verification-and-numerical-failures"></a>

## 构图、验证与数值异常

| 操作 | 预期 | 实际观察 | 证据别名或历史用例 |
|---|---|---|---|
| 卷积 → ReLU → MaxPool 的 Verify | 厂商用例单次误差 ≤0.1，重写的对照另有两次运行证据 | v106 在执行卷积前，`libNNArchPerf.so::NNTransposeCycleCount_V9` 的整数除法触发 SIGFPE。v105 的厂商版和仓库版都曾通过。仓库版 Verify 耗时 42.478 ms（冷启动 349.972 ms），最大误差 0.003234/0.003114。 | 验证比较和 v105 回归测试见 `convolution-control/`，v105 冷启动见 `control-conv/`。 |
| 带偏置 FCL 的 Verify | 输入 `[8,1]`，单位矩阵 `[8,8]`，偏置 0.25 → 1.25/−0.25 | 两个版本均触发 SIGSEGV。等价的 MatMul+Add 两次结果均完全正确。v105 读取空指针偏移 `0xb0` 处，v106 调用栈含 `vxoGraphOptimization_getKernelType`。尚不能判定偏置是唯一原因，也不能断言 FCL 一律失败。 | 验证比较和 v105 回归测试见 `fcl-verification/`、`fcl-symbolication.txt`。 |
| 单个 SELECT 的 Verify / 历史选词 GATHER | Verify 成功且不卡死，保留 FP16 位模式 | 同一 SELECT 二进制在 v106 冷启动后 Verify 耗时 28.982 s，NP 卡死并恢复后输出 16 个正确值。v105 耗时 9.228 ms，未卡死。单用 SELECT 即可复现问题，故仅凭 GATHER 索引写入时机无法解释。 | v105/v106 冷启动见 `fp16-selection/`，历史命令为 `fp16-preservation --operator select`（30 s）。 |
| 三维 TENSORSTACKCONCAT，axis=1 | 将 `[8,1,2]` 追加到预分配的 `[8,8,2]` | v105 单节点的 Setup 报 `Cannot calculate the reshape tensor 16 to 32`，随后触发 SIGSEGV，应用未添加 RESHAPE。三维追加配合注意力在两个版本上均崩溃，二维通过。v106 单节点未测。 | 报告复核见 `cache-append-{2d,3d}/`（30 s）。三维支持情况待厂商确认。 |
| 分块写入后逐字节扫描 | 所有保留张量的每个字节均匹配 | v106 探针上限 4096 MiB，保留并扫描 2840 MiB，F16/F32 × 常量/非常量四种组合均在第 109 块的三段区域损坏共 24 B。v105 目标 1024 MiB，保留并扫描 1016 MiB，四种组合及损坏位置相同。分配未超过 1 GiB 时也会发生。 | v105/v106 内存扫描见 `summary.json`、`readback-blocks.jsonl`，探针已停用。 |
| RANDOM_MULTINOMIAL FP16 | 八类索引为 0–7，频率和种子行为符合要求 | 两个版本在全部七组各 4096 个样本中均返回 8，包括 logit 全零的情况。F32 和 F16→F32 通过。进程正常退出不足以证明数值正确。 | 验证比较、v105 回归测试、报告复核中的 F16/F32/F16_TO_F32 历史采样用例。 |
| FP16 ADD 的次正规数 | 加零保留输入位模式 | 两个版本均将十个正负次正规数全部变为 `0x0000`，其余六个值正确。SELECT 保留了 16 个值，但 v106 在 Verify 时卡死。输入字节和 CPU 参考正确，置零规则待确认。 | v105 冷启动和 v106 内存扫描见 `fp16-add/`（30 s）。 |
| SDK 内存计数器 | 解释分配与释放的计量方式 | 一个 8 MiB 张量使 `gpu_memory.currentSize` 增加 `2×8,388,608+4,672` B，读数依次为 524,288→17,306,176→524,288，回读正确。据此无法证明物理分配翻倍、泄漏或溢出。 | v105 回归测试见 `memory-accounting/`，另见内存计量。 |
| 固定绑定和重新绑定时复制图的 RSS | 解释固定绑定、重新绑定的成本和释放情况 | 两个版本各迭代 128 次。以第 127 次减第 0 次，固定绑定的 RSS 增量为零，重新绑定到相同或后续位置时约为 16 MiB。回读和释放均通过。主机 RSS 无法证明设备分配量、流量或泄漏。 | v105 回归测试和重新绑定内存记录，固定/相同/递进绑定实验已停用。 |

覆盖完整窗口的 1×1 卷积 FFN 候选在首次 Verify 时也崩溃。
故障位于指定 OpenVX ELF 的 `0x2db0c2`（`vxoGraphOptimization_getKernelType+0x5d2`），与历史 FCL 故障为同一条指令。
FULLY_CONNECTED_RELU 分支缺少必需的标量参数 `enable_relu`（parameter[7]），偏置并未缺失。原因未知，入口已停用。
证据见 `ffn-convolution-and-parallelism-20261004/ffn-linear-conv1x1/`。采用卷积形式本身无法保证神经网络执行路径安全或快速。

完整性探针每块 8 MiB。在下一次分配被拒绝后，先扫描所有保留块，遇到不匹配仍继续扫描，最后释放。
第 109 块中三处偏移分别为 1,340,216 / 1,340,280 / 1,340,344，每处八字节。历史 v106 记录的位置相差 65,536 B。
累计逻辑偏移约为 873.278/873.216 MiB，不能据此推断物理地址。
v106 的 FP32 非常量在两次 1024 MiB 测试中通过，在 2840 MiB 时失败，可见该格式也有风险。历史复现先做了 64 MiB 对照。
常规及模型分配仍以每段 1 GiB 为上限。单独获准的 v106 4096 MiB 合成探针已停用，未覆盖 SDK 隐式占用或未分配内存。

<a id="nbg-public-and-internal-port-ordering"></a>

## NBG 公开端口与内部端口的顺序

10-15 的 Qwen 部分输出头故障已定位到项目导出器，没有证据表明 SDK 运算或硬件出错。生成的 `vnn_network.c` 有两个分支。
原内核分支中的 16 个输出顺序颠倒，`inference_with_nbg` 分支及公开图顺序正常。保存的 `network_binary.nb` 使用后者，导出器却读取了前者。
参考 token 31759（第 7 块，偏移 3087）变为 35855（第 8 块，偏移 3087），符合 `15−7=8`，随后反馈路径出现分歧。

修复时沿用 `compiled_ports(..., saved_public_graph=True)`，重新打包端口元数据。
NBG 的 SHA256 `f7b15450bc2c0a4f17425b0e1a1a92d8ec3ff2b99eb51cfbf1d22ccea4ed249b` 及原生二进制均未变。
前后均测了基线对照，16 个输出及粗略状态检查与 CPU 比较通过。其他已验收产物未统一切换解析模式。回归测试覆盖生成的两个 C 分支和语义排列检查。
初次运行的释放、预算、内核和 45 s 观察检查均正常。按明确批准的数值修复例外，保留标记直到修正后完整验收通过。该例外不豁免内核故障、执行不完整、资源未释放、超预算或编译审查失败。
证据见 `qwen-head-prefix-20261015/port-order-diagnosis.json` 及原始和修复后的运行记录。输出错误的计时不计入有效性能。

同日，共享权重的完整 FCL 输出头通过 C64/v105 模型比较。嵌入和输出头引用同一个普通词表张量，应用约定只读，常量分类保持不变。
独立仿真检查覆盖 4096 行的块和 2560 行的尾块。未融合偏置或激活，其他 FCL 调用仍要求常量权重。
将权重暴露为 NBG 输入的 ONNX 候选生成了 MatMul，不能用于判断 FCL 速度。见 `qwen-shared-head-20261015/summary.json`。

<a id="missing-compiler-entries-and-shared-slots"></a>

## 编译条目缺失与共享槽位

按头拆分 KV 以及区分常量与可变张量的变体共产生 1143 个扩展。前 1024 个操作存在，后 119 个缺失。
之后执行表变空，跳过分块和命令生成，Verify 仍成功，解码器 23/24 输出全零。反汇编发现用户着色器封装路径有 1024 个槽，耗尽时返回 NULL，上层忽略了失败码。
未捕获运行中首次表满或返回 NULL 的现场，无法证明存在越界写入。这个限额由封装层共享，不能理解为每图 1024 个节点或通用算子上限，也无法解释所有 EDMA 事件或分块数据损坏。

对于 SHA256 为 `2f7223e504b15886c1562889668a80af48b19d605461beac175d336d396ff108` 的指定 OpenVX，
`vxCreateContext@0x50795` 获取进程级 vxGlobalData，`0x507a5` 写入 Context+0xa8，
`vxnneGetUserShaderExecutable@0x114410` 通过它访问槽表。观察到的路径中，释放图未归还槽位，释放最后一个 Context 才清空槽表。
同时存活的 Context 共用此表。Verify 中可见 graph+0x20 处的锁，在槽位处理函数内未发现锁。外层加锁情况和厂商的并发约定仍不明确。
尚无证据证明存在竞态，并行 Verify 和跨进程传递图或资源均未验证。

合并 KV 后只需 423 个扩展，两套图共 846 个。在同一 Context 内重建时达到 `846+178=1024`，仍缺 668 个条目，编译检查拒绝执行。
重建前先释放最后一个旧 Context，两次运行均获得完整的 846 个条目且输出一致。现已采用这一生命周期，普通请求复用模型。
详细地址和待查问题见 `decode-static-audit-20261009/verify-and-incidents.md`。

<a id="edma-and-interpretation-limits"></a>

## EDMA 及其日志的解释范围

10-14 静态审查发现，v105 的分散/聚集 EDMA 分支在提交 SG 表时，会有意将打印超时信息所用的目标地址字段全部置一。
因此，仅有 `dst=0xffffffffffffffff` 无法证明非法访问或 DMA 映射失败。
HZ=250 时内部等待有 4 ms / 30 s 等分支，与历史应用的 900 s 时限不同。实际所走分支和根本原因仍未知。
四字节 EDMA 的精确时间线和反汇编应保存在台账中，不能据此在故障设备上运行。仅有 `Waiting for HDMA Transfer...` 无法判断等待时长。

<a id="evidence-index"></a>

## 证据索引

路径均相对 `.cache/runs/`，历史别名见 `evidence-directory-aliases.json`。
应结合结果、SDK 日志、执行身份、退出情况及对应时段的内核记录判断。原始证据保持不变。

| 别名 | 目录或文件 |
|---|---|
| 验证比较 | `operator-verification-20260925/`、`demo-verify-20260925.log`、`driver-1.0.6-legacy-recheck-20260925/` |
| v105 回归测试 | `driver-1.0.5-20260925/` 中的 `summary.json`、`environment.json`、`kernel-review.json` |
| v105 冷启动 | `v105-coldboot-20260928/` 中的摘要及内核复核记录。23 项选词检查通过，未卡死。 |
| v106 冷启动 | `v106-coldboot-20260928/` 中的 SELECT 计时、`kernel-test-window.log` 和 `completion.json`。首次卡死后停止。 |
| 报告复核 | `report-review-20260928/` 中的 `review.json` 及独立追加、采样和重新绑定检查。 |
| v106 内存扫描 | `v106-memory-integrity-20260928/` 中的四种组合、ADD 和内核检查。无新卡死。 |
| v105 内存扫描 | `v105-memory-integrity-20260928/`。更早的大载荷证据见 `capacity-map-20260923/`。 |
| 内存计量 | `memory-integrated-accounting/` |
| 重新绑定内存 | `memory-integrated-{fixed,same,advance}/` |
| 编译表完整性 | `incremental-model-checks-20260924/`、`incremental-model-warmboot-20260925/`、`incremental-cache-checks-v105-20260928/`、`weight-storage-and-cache-reshape-preparation-20260929/shader-limit/` |

v106 的独立三维追加及原始 v106 冷启动选词用例仍未测试。不得自动安排高风险复现。已停用结构必须使用各自的原始归档，不得给当前图更换标签充当历史版本。
即使恢复对照通过，EDMA、对照卡死和关机时的页故障仍待解决。已停用源码的身份记录见 `.cache/runs/repository-compaction-20261016/`。
历史参数和容量仅作证据，不可作为当前命令或重试授权。
