# RK1828 Rust 运行器

本文规定适配器如何使用运行器。实验从 [CLI 工作流](../../../docs/cli/workflows.md#编译与设备执行的条件)
开始。以下参数属于运行器进程。所有设备操作都须在可信监督器内执行，遵守[监督规则][board]。

[board]: ../../../docs/rk1828/deployment/inference-roadmap.md#再次上板前

## 组件复用与模型职责

库在 `lib.rs` 声明，入口在 `../../cli/`。`text` 支持稠密和专家解码器，
为既有调用方保留 `dense` 导入名和可执行文件名。

板端运行器及离线探测共用[运行时](runtime/mod.rs)，它重新导出[共享推理库](../../inference/lib.rs)
并提供 RKNN3 包加载器。模型适配器管理权重名称、维度、量化和设备放置。

| 模块 | 约定 |
| --- | --- |
| `generation` | 词表、终止条件、容量、返回最后预测的行回调 |
| `kv` | 单 token FP16 注意力、稠密输出和分块键值（KV）历史 |
| `package` | 相对路径、数值元数据、显式端口数和核放置 |
| `prefill` | 有效宽块与 M1 尾行，填充不入历史 |
| `requests` | 提示索引、各请求上限、重复项处理及受监督的逐轮请求协议 |
| `tensor` | 小端 FP32 和 16 位 IO、BF16 查表、排他创建文件 |

稠密运行器读 `placement.tsv` 旁可选的 `layout`。仅 C512 的 Qwen3.5-9B 与
Gemma4-14B-A4B 在 M1 注意力接受 `grouped-c512`，用两输入（打包数据和历史）及一合并输出，
无此标记则要求六入三出。暂存须保留标记。这是**端口布局**，与同进程请求分组无关。
Gemma4-14B-A4B W6 C512 宽图分别用 `--routed-prefill`、`--routed-generate` 或
`--resident-diagnostic`，须各自检查。保留 [Session 停用限制][moe-hold]。

[moe-hold]: ../../../docs/rk1828/models/whole-model-coverage.md#分组-moe-session-停用

新系列在 `../../models/qwen4/rk1828/` 旁建立同级目录。
沿用 `package`（拓扑和策略）、`assets`（表）、`layers`（图绑定）、
`requests`（生成模式）、`serial` 或 `pipeline`（执行）的分工。
新精度或参数规模先核验端口、维度及合格放置，约定一致才复用适配器。

## 独立提示

稠密和 Gemma 运行器用 `--requests`，Qwen4 用 `--independent-prompts`。
每非空行给一个提示的 token ID。末尾加 `--request-caps 128,16,16` 指定三个输出上限，
须为正且不超位置参数给出的生成上限，省略时全部沿用位置参数。
每进程加载一次，独立提示间重置历史，重置单独计时。
见[有界调度](../../../docs/specferry.md#调度有限的-rk1828-请求组)。

仅独立贪心筛选可追加 `--skip-duplicates`。相同 ID、不同上限算不同请求。
规划器在 `skipped_request` 和 `duplicate_of` 中报告从 1 起的原请求号。
计时重复和重置检查不去重。见[测试规则](../../../docs/rk1828/performance/benchmark-turnaround.md#选择测试层级)。

## Qwen4-9B-A3B 输入

TSV v1 表头为 `specferry-qwen4-c128-v1<TAB>W8A16`，
v2 为 `specferry-qwen4-v2<TAB>W8A16<TAB>512`。两者均支持 W4A16、W6A16、W8A16。
用实际制表符，保留 40 条层记录、逐层嵌入（PLE）记录及输出记录。
v1 容量固定 128，v2 支持 128、512、1024、2048。
10 张注意力图和两张旋转位置嵌入（RoPE）表须匹配容量。
清单支持与[已验证放置](../../../docs/rk1828/models/whole-model-coverage.md#c512-至-c2048)须分查。

单提示重复 3 次，用 `--trace-request 2 DIR` 采集中间一次。
重叠调度的 `helper_wait_ns` 计该阶段阻塞等待 PLE 投影的时间。
工作线程计数器不含辅助线程的并发图调用，避免重复计入。比较 3 次输出和墙钟时间。

RK1828 已配置且 `SPECFERRY_BUILD_RK1828_RUST=ON` 时，用
`cmake --build "$build" --target specferry_rk1828_qwen4_generate`。
下例检查 W8A16 包，不开图、不加载大型嵌入表。

```sh
"$build/bin/specferry_rk1828_qwen4_generate" "$package/package.tsv" requests.ids 256 \
    --attention-kv ranged --prefill-pipeline 1 --workers-per-card 5 \
    --device-rows --paired-rows --independent-prompts --check-inputs
```

一个提示跨多行时去掉 `--independent-prompts`。
早期 W4A16 范围 KV 对照每卡 4 线程，不用 `--paired-rows`。
新版 W4/W6 按实包及容量选[布局和选项][layouts]。
仅在板端安全检查后受监督运行时才能去掉 `--check-inputs`。
离线检查请求边界、元数据及表大小。图绑定检查实际端口名、FP16 布局、维度和步幅。

提示长 `P`、图容量 `C` 时，最后预测在送回模型前已返回，故至多输出 `C - P + 1`。
序列终止（EOS）ID 248046 或 248044 对应停止原因 `eos`，
因图容量缩减上限为 `capacity`，其余为 `max_new_tokens`。
同时满足多项时 EOS 优先，计入输出长度。仅 248044 分隔 n-gram 历史。
CLI 请求表采用更严格的 `P + cap <= C`，即使运行器能多返回一次预测也不例外。
逐轮请求由[共享协议](../../inference/requests/channel.rs)核对编号、词表、上限、前缀和续写顺序。
RK1828 的[运行时](runtime/mod.rs)从监督器继承通信连接和时限。SpecFerry 和 Session
各自决定能否保存状态、跟踪执行或保留历史，不能用协议通过代替设备状态验证。
强制 Decode 回放独立重置，逐个消费全部给定参考 ID，不计吞吐样本。

[layouts]: ../../../docs/rk1828/deployment/qwen4.md#原生-c128-生成入口

## 独立请求对比

`specferry_rk1828_length_report --pool-by-length first.log second.log > lengths.tsv`
接受两类运行器的独立请求记录。未显式合并时只给一份日志，每输入长度一个请求。
每次调用固定模型、策略、调度和有序提示集。按输入长度合并各日志计数与时长，
报告 TTFT 和重置中位数。速率用 `sum(N) / sum(wall)` 和
`sum(N - 1) / sum(wall - TTFT)`。组内无 Decode 步时记 `NA`。

同一长度和请求号以首次输出 ID 序列为准。不符时打印文件、行、首个不同 token，
写表后返回失败。`--allow-id-mismatch` 保留警告，允许探索性对比。单样本无重复可查。
合并时同长不同提示须用不同请求号，只分开核对 ID，计时仍按长度合并。
逐请求比较前须按提示 ID、上限、容量及执行策略拆日志。
[发布台账](../../../docs/rk1828/performance/context-scaling.md#发布覆盖范围)
分开这些案例，取逐请求速率中位数。

## 主机离线工具

在仓库根目录运行以下命令，输出在 `build/intermediate/cargo/release/`。
这些工具均不需要 RKNN3 或设备。

```sh
specferry manage env --target native --exec -- \
  cargo build --locked --offline --release -p specferry-inference --bins
```

- `specferry_rk1828_dense_reference ROWS LAYER...` 由[主机参考](../../../tools/reference/rk1828_dense.py)
  一次启动，按层读小端 FP32 张量，支持 1 至 512 行。校验 PLE、KV、隐藏值和 DeltaNet 状态。
  相对 L2 与最大绝对误差用 FP64 累加，两者分别超过 1e-4 和 1e-5 时判失败，非有限值直接失败。
- `specferry_rk1828_length_report` 汇总上述独立请求。它仍可用 `rustc` 单独编译。
- `specferry_rk1828_qwen4_state REF_DIR REF_CAP TEST_DIR TEST_CAP INPUTS OUTPUTS`
  对比两套配对放置快照，支持容量 1 至 512。稠密 KV 只比较有效历史与各头末行，
  掩码按各自容量完整检查。逐位一致返回 0，有差异返回 1，缺件、尺寸错误或非有限值返回 2。
- `specferry_rk1828_qwen4_kv_handoff DIR` 检查
  [M4 或 M8 到 M1 的交接](../../../docs/rk1828/experiments/qwen4-phase-handoff.md#离线验证)。
  只读有通过与释放记录且没有停机标记的回放目录。

## 注意力检查及内存估算

FP16 键和值输入均为 NC1HWC2 `[1,1,C-1,256,16]`，掩码 `[1,1,1,C,16]`。
各稠密 NCHW 输出为 `[1,2,C,256]`。范围 KV 从两输出各头读末 512 字节。
位置 `i < C-1` 时，在各输入字节偏移 `8192*i` 写 8192 字节。
位置 `C-1` 无后继，不再写。

| 容量 | 每输出临时偏移（字节） | 主机 10 层 MiB | 卡上 3 层 MiB |
| ---: | ---: | ---: | ---: |
| 128 | 65024, 130560 | 22.38 | 6.71 |
| 512 | 261632, 523776 | 90.00 | 27.00 |
| 1024 （仅估计） | 523776, 1048064 | 180.16 | 54.05 |

各层输入、输出及掩码需 `18464*C - 16384` 字节。RoPE 一次加 `256*C` 字节。
加嵌入 1259.5 MiB 及 DeltaNet 状态 63.75 MiB，主机缓冲 C128 共 1345.66 MiB，
C512 共 1413.38 MiB。在[历史每卡单线程 M1 峰值](../../../docs/rk1828/experiments/qwen4-pipeline-results.md)
1370.4 MiB 上加 67.71 MiB，同调度约 1438 MiB。
按实际线程数测进程 RSS 峰值。端口大小不足以确定卡 DDR 峰值、SDK 工作区或分配器需求。

独立 `specferry_rk1828_attention` 可在末尾加 `--capacity 512`，默认 128。
新导出须在连续位置、最后可写条带、末行和重置时比较全量及范围输出、两份 KV 历史和掩码。
生成先用共同短请求比 ID，再计时长提示。随吞吐记录实际数量、终止原因及 ID 差异。

## Session 嵌入输入

RKNN3 1.2.0 的 Qwen4 诊断即使用 `RKNN3_LLM_INPUT_EMBED` 也拒绝缺失 `embed_callback`。
每段均须注册。token 查表用 `Embedding::open`。
外部预备的 FP16 行用 `Embedding::default()`，同步调用全程保持行缓冲有效，
只设嵌入指针和行数。意外查表一律判请求失败，即使 SDK 忽略回调返回码。

同步调用返回 0 仍须查结果回调。区分 STOP、ERROR 和仅输出隐藏值的分段返回 token。
Qwen4 L0 探测中空 EOS 列表在任何张量到达前触发 ERROR。
仅对禁采样且无 EOS ID 的中间段补一个占位 ID（0），保留已配置 ID 及最终生成停止策略。
见[回调结果][callbacks]。

[callbacks]: ../../../docs/rk1828/models/whole-model-coverage.md#qwen4-session-回调

`raw-4` 诊断支持 M4、M128，对 96 个提示行及 15 个强制续写行提取 PLE 前 L0 输出。
图还运行 L1–3，计时不得用于纯 L0 或端到端生成。
四卡混合路径由 SpecFerry 直接算 L0 和 PLE，再传给 Session L1–39，不消费诊断输出。
依[测量规则][measure]将整次标为**混合执行，仅供诊断**。

[measure]: ../../../docs/rk1828/deployment/inference-roadmap.md#测量规则

## 共享专家回放

[Qwen4 导出器](../../../tools/deploy/export/rk1828/qwen4/shared_expert.py)
用 L0 共享门/上投影、SiLU 和下投影，排除标量混合门及路由专家。
FP32 参考用原 BF16 权重，和 W8A16 回放共用 16 个真实 FP16 输入。

板端监督下用投影探测器的 `--shared-expert DEVICE CASE_DIR SAMPLES OUTPUT_DIR`。
案例目录格式为 `PART-BATCH-ROWS-CORES`。

- `joined-1-128-1`、`joined-4-32-1` 用相同连续行。
  在 1、2、4、8 原生核上比较两者。比较 127 个有效行和填至 128 行，含额外主机复制和填充。
- `expand-1-128-1` 加载同级 `down-1-128-1`。交替主机传输和设备复用，要求输出相同。
  再测单行。与合并图的差异也可能来自编译变化或 FP16 舍入。
- `joined-1-64-1`、`joined-1-32-1`、`joined-1-16-1` 分别由 2、4、8 个线程分摊回放 128 行。
  各线程独占单核图。设备计时含派发和等待，另一次调用测含传输的墙钟时间。行不重叠，无需归约。

各案例预热后采样 16 次。准备另计，计时外验结果。
重复 16 个采样行可测不同形状，无法衡量自回归推理或 TTFT。
