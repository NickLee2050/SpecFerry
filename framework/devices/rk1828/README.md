<a id="rk1828-rust-runners"></a>

# RK1828 Rust 执行器

<a id="reuse-and-model-ownership"></a>

## 公共模块与模型适配器

[设备库](lib.rs)提供 RKNN3 图和 Session 接口，程序入口在
[framework/cli](../../cli/)。`text` 模块支持稠密和混合专家（MoE）解码器。
板端执行器与离线探针通过 [runtime](runtime/mod.rs) 使用
[公共推理库](../../inference/lib.rs)和 RKNN3 包加载器。
模型适配器管理检查点名称、维度、量化和设备放置。

| 模块 | 调用约定 |
| --- | --- |
| `generation` | 传入词表大小、停止 ID 和编译容量。回调从指定位置消费输入行，返回最后一行的预测。重置在计时外完成。 |
| `kv` | 单 token FP16 注意力的输出为连续行，历史键值（KV）按块存储。显式传入头数、头宽、每组通道数和容量。 |
| `package` | 解析包内相对路径和数值元数据，按指定端口数和核放置打开图。 |
| `prefill` | 选择可用的宽图处理整块，单行图（M1）处理尾部。填充行不进入历史。 |
| `requests` | 保留原始提示编号，检查和执行时使用相同的逐请求上限和去重结果。 |
| `tensor` | 读取小端 FP32 和原始 16 位字，按行提取 BF16 嵌入，创建诊断文件时不覆盖已有结果。 |

通用文本执行器 `specferry_rk1828_dense_generate` 在 `placement.tsv` 同目录读取可选的
`layout`。只有 C512 的 Qwen3.5-9B 和 Gemma4-14B-A4B 支持 M1 注意力的 `grouped-c512`。
此布局有两个输入（合并数据和历史）及一个合并输出。省略标记时要求六个输入、三个输出。
暂存分组部署时保留该文件。MoE 宽图仍暂停使用。

新增系列时，参考 [Qwen4 适配器](../../models/qwen4/rk1828/)在对应模型目录下组织代码。
`package` 管理拓扑和生成规则，`assets` 读取表，`layers` 绑定图，`requests` 区分生成模式，
`serial` 和 `pipeline` 分别负责串行与流水线执行。新增精度或参数规模时，
先核实端口、维度和已验收的放置方案，约定一致时才复用适配器。

<a id="independent-prompts"></a>

## 独立请求

通用文本执行器用 `--requests`，Gemma 用 `--requests IDS`，Qwen4 用
`--independent-prompts`。输入文件中每个非空行是一条完整提示，用空白分隔 token ID。
在命令末尾追加 `--request-caps 128,16,16` 可依次指定三条请求的输出上限。
每个上限须为正整数，且不得超过位置参数指定的全局上限。省略该选项时所有请求用全局上限。

`--skip-duplicates` 只用于同一批独立贪心请求的初筛。ID 相同、上限不同的请求分别执行。
`skipped_request` 和 `duplicate_of` 分别记录跳过的请求和首次出现的请求，按原顺序从 1 编号。
计时复测和重置检查保留全部重复项，参见
[测试分级](../../../docs/rk1828/performance/benchmark-turnaround.md)。

<a id="qwen4-9b-a3b-inputs"></a>

## Qwen4-9B-A3B 输入与生成

清单只使用 v2。首行如 `specferry-qwen4-v2<TAB>W8A16<TAB>512`，
用实际制表符分隔格式、解码器精度和上下文容量。支持 W4A16、W6A16 和 W8A16，
容量可选 128、512、1024 或 2048 个 token。C128 基础包也须显式写入容量 128。
随后依次列出 40 条解码层记录、逐层嵌入（PLE）记录及输出记录，
详见[包格式](../../../docs/rk1828/deployment/qwen4.md#native-c128-generation-entry-point)。

十张注意力图与两张旋转位置嵌入（RoPE）表须匹配该容量。清单可解析后，
还要单独确认[已验收的放置方案](../../../docs/rk1828/models/whole-model-coverage.md#c512-to-c2048)。

用 `specferry compile program --name runtime --target rk1828` 构建
[发布清单](../../../tools/build/rk1828/runners.txt)中的执行器。
在能运行目标程序的环境中，以下 W8A16 示例只检查请求边界、元数据和表大小，
不打开设备图或加载嵌入表。

```sh
build/runtime/rk1828/rust/release/specferry_rk1828_qwen4_generate \
    "$package/package.tsv" requests.ids 256 \
    --attention-kv ranged --prefill-pipeline 1 --workers-per-card 5 \
    --device-rows --paired-rows --independent-prompts --check-inputs
```

多条独立请求复用常驻模型，每条开始前重置全部历史。单条提示分多行时省略
`--independent-prompts`。W4A16 和 W6A16 的常规分段 KV（`ranged`）路径每卡用
4 个工作线程，省略 `--paired-rows`。只有完成
[上板检查](../../../docs/rk1828/deployment/inference-roadmap.md#before-any-future-board-work)
并接受监护的运行才能去掉 `--check-inputs`。实际端口名、FP16 布局、维度和步幅在图绑定时检查。

输入长度为 `P`、编译容量为 `C` 时，最多返回 `C - P + 1` 个 token，最后一次预测无须再输入模型。
遇到任一结束符（EOS，ID 为 248046 或 248044）记 `eos`，该 token 计入输出。
EOS 与其他停止条件同时满足时优先。容量缩短了请求上限时记 `capacity`，
其余情况记 `max_new_tokens`。连续词组（n-gram）的历史分隔符只用 248044。

实际输出 `N` 个 token 时，总吞吐为 `N / wall`，首个 token 等待时间记为 TTFT。
当 `N > 1` 时，首个 token 后的解码吞吐为 `(N - 1) / (wall - TTFT)`。
强制解码回放先单独重置，再依次消费全部指定的参考 ID，结果不计入生成吞吐。

对同一提示重复 3 次时，`--trace-request 2 DIR` 只跟踪中间一次。
重叠执行时，`helper_wait_ns` 记录流水线阶段等待 PLE 投影完成的阻塞时间。
工作线程的计数不含辅助线程并发执行的图调用。汇总时避免重复计入并发耗时，
同时比较三次的输出和总历时。

<a id="compare-independent-requests"></a>

## 比较独立请求

[长度报告工具](../../cli/rk1828_length_report.rs)属于[公共推理包](../../inference/Cargo.toml)
的离线程序，不在板端发布清单内。工具本身只依赖 Rust 标准库。
在无设备 SDK 的主机上，可从仓库根目录构建到已有的临时构建目录
`$build`。以下示例将两份独立请求日志按输入长度合并，写入新的 `lengths.tsv`。

```sh
rustc --edition 2021 framework/cli/rk1828_length_report.rs \
    -o "$build/specferry_rk1828_length_report"
"$build/specferry_rk1828_length_report" --pool-by-length first.log second.log > lengths.tsv
```

每次只比较同一模型、生成规则、调度方案和顺序相同的一组提示。日志含多种调度时用
`--arm NAME` 选一种。省略 `--pool-by-length` 时只传一份日志，每个长度只对应一条请求。
合并时按长度累计样本数和时间，报告 TTFT 与重置时间的中位数。两项吞吐分别用
`sum(N) / sum(wall)` 和 `sum(N - 1) / sum(wall - TTFT)`，没有解码步时后者记 `NA`。

同一输入长度和请求编号以首次输出的 ID 序列为对照。若不一致，工具会指出文件、
行号及第一个差异位置，写完表格后返回失败。仅在探索时可用 `--allow-id-mismatch`
保留警告并允许差异。单个样本无法检查复现性。长度相同而内容不同的提示应使用不同请求编号，
编号只区分 ID 比较，计时仍按长度汇总。若需逐请求比较，先按提示 ID、输出上限、
容量和执行策略拆分日志。[发布台账](../../../docs/rk1828/performance/context-scaling.md#release-coverage)
分别记录这些情况，使用逐请求吞吐的中位数。

<a id="attention-checks-and-memory-estimate"></a>

## 注意力检查与内存估算

FP16 键、值输入均采用 NC1HWC2 布局，形状为 `[1,1,C-1,256,16]`，
掩码形状为 `[1,1,1,C,16]`。两个连续的 NCHW 输出形状均为 `[1,2,C,256]`。
分段 KV 从每个输出读取每个头的最后 512 字节。输入位置 `i < C-1` 时，
在每个输入的字节偏移 `8192*i` 处写入一条 8192 字节的数据。最后一行 `C-1` 不再写回。

| 容量 | 每个输出的暂存偏移（字节） | 10 层主机镜像（MiB） | 一卡上 3 层注意力的对应端口（MiB） |
| ---: | ---: | ---: | ---: |
| 128 | 65024、130560 | 22.38 | 6.71 |
| 512 | 261632、523776 | 90.00 | 27.00 |
| 1024（仅估算） | 523776、1048064 | 180.16 | 54.05 |

每层的输入、输出和掩码共 `18464*C - 16384` 字节，另计一份 `256*C` 字节的 RoPE 表。
加上嵌入的 1259.5 MiB 和 DeltaNet 状态的 63.75 MiB，主机缓冲区在 C128 时合计
1345.66 MiB，C512 时合计 1413.38 MiB。将 67.71 MiB 的增量加到
[每卡单工作线程的历史 M1 峰值](../../../docs/rk1828/experiments/qwen4-pipeline-results.md)
1370.4 MiB 上，同样调度下估计约为 1438 MiB。须按选定线程数测量进程常驻内存（RSS）峰值。
端口大小不足以确定卡上 DDR 峰值、SDK 工作区或分配器需求。

[独立探针](probes/attention.rs) `specferry_rk1828_attention` 默认容量为 128，
可在末尾指定 `--capacity 512`。新导出后，比较全量与分段两种模式在连续位置的输出、
键值历史和掩码，覆盖最后可写位置、末行及重置。测量长提示前，先用同一条短请求
核对生成 ID。报告吞吐时一并记录实际输入输出数、停止原因和 ID 差异。
