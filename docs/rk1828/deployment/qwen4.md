<a id="qwen4-9b-a3b-on-four-rk1828-cards"></a>

# 四卡 RK1828 上的 Qwen4-9B-A3B

SpecFerry 用社区混合专家（MoE）衍生模型
[Theunixroot/Qwen4-9B-A3B](https://huggingface.co/Theunixroot/Qwen4-9B-A3B)
做单请求文本生成。首次整模部署在 RK3588 连接的四张 RK1828 卡上，每卡常驻连续
10 层解码器和对应权重，末卡另负责最终流混合与词表头。参考负载的上下文容量
为 128 个 token（C128），输入 96、生成 16。

- [性能记录](../performance/qwen4-history.md)说明从串行生成到四卡调度的演变与备选设计。
  先看[构建](#board-build)和[包格式](#native-c128-generation-entry-point)，
  每次运行前查[设备限制](inference-roadmap.md#before-any-future-board-work)。
- 在已测完整 W8A16 解码（Decode）中，[设备行配对](../experiments/qwen4-decode-investigation-results.md#reproduction)
  最快。[原始流水线](../experiments/qwen4-pipeline-results.md#reproduction)保留作对照。
- C512 诊断见[四层分阶段研究](../experiments/qwen4-phase-results.md)。实际生成见
  [紧凑 KV 和合并配对](../experiments/qwen4-phase-handoff.md#four-card-generation-with-one-resident-bank)
  与[选择性预填充](../experiments/qwen4-phase-handoff.md#live-selective-prefill)。
  包、独立提示、停止规则和计时见[上下文研究](../performance/context-scaling.md)与
  [执行器约定](../../../framework/devices/rk1828/README.md)。
  [容量估算](../experiments/qwen4-capacity.md)涵盖其他模型规模和精度组合。

<a id="board-build"></a>

## 板端程序构建

使用 Cargo、Rust ≥1.85、Clang 工具链、bindgen、libclang、RKNN3 头文件和运行库。
板端读 token ID，转换、分词和 CPU 参考在板外进行。先预览构建和离线测试。

```sh
specferry compile program --name runtime --target rk1828 --dry-run
specferry manage workspace --test --target rk1828 --dry-run
```

去掉 `--dry-run` 执行。默认 Release，程序位于 `build/runtime/rk1828/rust/release/`。
[运行器清单](../../../tools/build/rk1828/runners.txt)列出发布目标。
`specferry_rk1828_qwen_generate` 支持 Qwen3.5-0.8B 六组或打包解码器，
`specferry_rk1828_qwen_mixed` 只供已有诊断。设备限制不变。
[诊断程序](../../../framework/devices/rk1828/probes)的构建目标见
[Cargo 配置](../../../framework/devices/rk1828/Cargo.toml)。
bindgen 和 libclang 从 RKNN3 头文件生成图与 Session 绑定，写入 Cargo 构建目录。

<a id="reference-and-component-checks"></a>

## 参考与组件检查

新转换使用 [fpga03](inference-roadmap.md#offline-compilation-on-fpga03)。
最初的 x86 RKNN3 1.2.0 转换在 fpga02 上完成。Qwen4 检查点固定为
`bc7fad8d9ce46b2229d8031506c2d3c3950fb810`，5 个 BF16 分片共
17,999,905,896 字节。配置为 40 个解码层，每个 token 从 48 个专家中选 8 个。
用 Transformers 源码版本 `568f1f41a11f65e65b4e5894297812c98e263ed6`
和独立依赖目录读取配置。fpga02 的 `~/.cache/specferry/qwen4-rk1828/`
持久保存检查点、参考队列和逐层转换队列。板端缓存
`.cache/rk1828/qwen4-9b-reference-20261210-UrfECI/` 保存配置、原始下载记录、
分词样例和精度探针，下文所称“参考缓存”均指此处。

官方 CPU BF16 即时执行参考完整载入 975 个张量，无加载差异。各样例贪心生成 16 个 ID。
晚餐邀请原文用模型分词器得到 107 个 token，性能样例缩为 96 个并关闭思考。
两版提示的前 15 个输出 ID 相同。城市样例输出的中文有重复，仅用于数值核对。

| BF16 CPU 样例 | 输入 token | 输出 token | 首次前向 | 后 15 次前向 |
| --- | ---: | ---: | ---: | ---: |
| 城市 | 34 | 16 | 3.627 s | 5.244 s |
| 晚餐邀请短版 | 96 | 16 | 5.701 s | 5.388 s |
| 晚餐邀请原文 | 107 | 16 | 6.201 s | 5.665 s |

计时含前向钩子，排除跟踪数据序列化。参考缓存 `full-bf16-reference-evidence/`
保存 ID、文本、加载报告和日志。词表分数（logits）、路由与状态的逐元素轨迹
位于 fpga02 的 `reference/reference-full-20261210-185733/`。

**MoE 与首层状态。** RKNN3 1.2.0 将合成的 `exUnifiedMoE` 块编译为 W8A16、
W4A16。48 个路由专家选 8，转换日志可见 top-k、gather、前馈网络（FFN）和结果合并节点。
缩小维度的探针只验证通用图转换，未上板，未验证 Qwen4 数值。
参考缓存 `moe-compiler-probe/` 保留源码、编译日志和产物。

真实第 0 层 MoE 含共享专家，用 16 个固定的单 token 输入在 RK1828 运行。
与 FP32 CPU 参考相比，W8 输出相对 L2 为 2.53%，W4 为 11.84%。结果仅覆盖该层 MLP，
所用张量来自当时已下完的字节区间，整个分片仍在下载。
见参考缓存 `real-layer0-moe/comparison.json`。

完整首层在固定非零状态下的隐藏输出相对 L2 为 W8 5.92%、W4 6.23%，
递归状态均为 23.93%。SDK 报告状态端口 FP32，但每份递归输出的 524,288 个元素
均可由 FP16 精确表示。独立未量化 DeltaNet 对照也有这一现象，递归状态误差 26.74%。
因此改测主机 FP32 路径。见 `layer0-state-probe/`。

通用图路径按 FP32 递归边界拆解各 DeltaNet 层。RK1828 执行投影图和残差/MoE 图，
主机保留并更新卷积和递归状态。真实首层固定非零状态下隐藏输出相对 L2 降至
W8A16 0.119%、W4A16 1.869%。另一层 W8A16 连续两步非零状态测试通过，
相对 L2 为 0.330% 和 0.488%。见 `delta-two-graph/comparison.json`、
`delta-two-graph/layer-02/comparison.json`。

**注意力与逐层嵌入。** 从 0 起算的第 3 层在 RK1828 上由 Rust 串接流混合、
C128 注意力和 MoE 后段。两种精度下，连续 8 步经 3 次重置均逐位复现。
相对使用检查点权重的 FP32 即时执行参考，W8A16、W4A16 相对 L2 分别为
0.410%、5.660%，每步整层耗时中位数分别为 23.80、21.94 ms。
见 `attention-composition/board-0003-composition-WuPfMi/results.json`。
全部 10 个完整注意力层均有 FP16 混合图和两种量化核心图、后段图。
历史审查曾在 fpga02 上对照完整分片检查 240 个源张量。

真实逐层嵌入（PLE）由 RK1828 做 FP16 投影和显式抽头卷积，主机做 FP32
归一化与门控。单图尝试在设备执行时失败，拆分后固定输入对照相对 L2 为 0.0581%。
集成后的 Rust 路径恢复同一状态两次，8,192 个隐藏值均与记录的注入值逐位一致。
见 `real-layer1-ple-host-fallback/`、
`.cache/rk1828/qwen4-rust-ple-20261210-3L2KnT/`。

**输出与 Session。** 首次导出的最终流混合器在设备上输出错误。
改为显式静态形状后，4 个固定输入行上的相对 L2 为 0.090–0.167%。
沿用 W6A16 词表投影，4 个贪心 ID 均与 CPU 相同，248,320 个 logits
的相对 L2 为 2.035–2.250%。两版结果见 `.cache/rk1828/qwen4-output-diagnosis-YJ4jaX5S/`。

厂商转换器与运行时通过带 Qwen4 元数据的合成因果注意力 Session。
显式设置 logits 端口名和特殊 token 字段后，W8、W4 各生成 2 个贪心 ID。
`vendor-session/` 保存成功日志和早期初始化故障。真实 Session 仍需组合 Qwen4 解码器。
缩小形状的四卡 Session 已传入 PLE 回调输入，真实 PLE 特征切片与全零对照
在两种精度下均生成不同 ID。见 `.cache/rk1828/vendor-residual-session-20261210-lLxhjv/`。

真实首个完整注意力解码器使用 4,096 个 logits 的词表切片，
从空状态做 4 行预填充（Prefill）时相对 L2 为 5.416%，保留状态的单行调用出现偏离。
初次 Session 和流式卷积失败见 `.cache/rk1828/qwen4-output-diagnosis-YJ4jaX5S/vendor-real-layer/`。
[后续试验](../experiments/qwen4-decode-investigation-results.md#official-llm-session)
折叠初始卷积状态，同时保留流式状态控制，在实际 Session Decode 下联合运行第 2、3 层。
结果依赖编译形状。即便回调值有限，也须与对应前缀参考核对。

Rust 的 n-gram 索引计算按检查点顺序给出 16 个头索引，遇 EOS 即重置历史。
包含连续 EOS 的 10 个 token 共 160 个索引，与固定版本 Transformers 一致，
重置后可复现。标准索引、检查点缓冲及预期 BF16 嵌入向量在 `reference-fixtures/`。

<a id="runtime-and-package-scope"></a>

## 运行时与包的适用范围

Rust 生成器管理放置、请求状态、嵌入查找和 n-gram 历史。
[Rust 图接口](../../../framework/devices/rk1828/graph/native.rs)直接绑定 SDK。
主机以 FP32 更新卷积及 DeltaNet 状态。导出、打包和参考校验见
[离线工具](../../specferry.md#rk1828-离线导出与参考)。

| 后端 | 解码器精度 | 词表头 | 已验证范围 |
| --- | --- | --- | --- |
| SpecFerry 通用图 | W8A16 | W6A16 | 四卡 C128 和 C512 生成、增量 KV、重叠 M1 Prefill。C128 验证了历史复用。 |
| SpecFerry 通用图 | W4A16 | W6A16 | 四卡 C128 串行生成及经检查的四进程布局，第 11 个输出存在已知分歧。 |
| Rockchip LLM Session | 真实 W8A16 片段与合成 W8A16/W4A16 对照 | 真实层使用 4,096 个 logits 的切片 | 指定历史回放，尚无完整 Qwen4 Session 生成速率。 |

W8A16 和 W4A16 表示量化权重与激活边界，内部累加精度另需证据。
图执行器每个权重文件上限 1 GiB。单卡可常驻多张图，状态、工作区和临时分配应独立预算。
转换细节见 [RKNN3 MoE 转换指南](https://github.com/airockchip/rknn3-toolkit/blob/v1.2.0/doc/EN/08_RKNN3_MoE_ONNX_Export_And_Conversion_Guide_V1.2.0.pdf)
和[厂商多卡示例](https://github.com/airockchip/rknn3-model-zoo#52-multi-card-inference)。
[Qwen3.5 测量](../performance/qwen.md#fp16-decoder-and-vocabulary-controls)
记录厂商示例和计时方式。扩展范围前核对[剩余验证工作](../../../TODO.md#rk1828-four-card-qwen4)。

<a id="four-card-pipeline-replay"></a>

## 四卡流水线回放

`specferry_rk1828_pipeline` 用于诊断单图之间的交接。重叠处理提示用
`specferry_rk1828_qwen4_generate --prefill-pipeline`，见
[生成参数](../experiments/qwen4-pipeline-results.md#reproduction)。

回放程序按 `STAGES.tsv INPUT_ROWS.bin OUTPUT_ROWS.bin` 接收参数，
在指定的四张卡上加载连续图段，绑定一次端口，全程常驻。TSV 每行一个阶段，
依次写设备 ID、模型目录、首核、FP16 输入名和输出名。模型路径相对 TSV。
可追加多对输入、输出名，表示初值为零、每步反馈的状态。一个设备可占连续多行。
回放分别报告图、交接和状态复制时间，便于在整模包就绪前检查主机调度。

- 四卡均通过归档的 FP16 投影，输出逐位一致，包括此前受限的 `0000:01:00.0`。
  证据仅覆盖该图。另一次常驻试验每卡一张不同的 FP16 仿射图，8 行输入经四卡后
  与 CPU 公式逐位相同。见 `.cache/rk1828/four-card-projection-preflight-20261210-9yBujY/`、
  `.cache/rk1828/four-card-handoff-20261210-YfJrRg/`。
- 四卡状态对照从重置开始两次通过 8 行输入。FP16 状态每行 256 字节，
  实际分配 512 字节，桥接代码检查张量约定后只复制逻辑行。
  真实首层的递归输出为紧凑 FP32 NCHW，输入为 FP32 NC1HWC2，
  需先核对形状与步幅，再分组打包通道并同步输入。
- 真实首层图的 4 个副本串接常驻。两种精度各跑两个连续输入，重置后两遍逐字节相同，
  输出均有限。覆盖宽度 8192 的交接、卷积状态和分块递归反馈，不能证明整模精度。
  见 `.cache/rk1828/four-card-layer0-replay-20261210-KfskDw/`。
- 后续将互不相同的前 4 层分别放在四张卡上，用检查点嵌入、PLE、FP32 DeltaNet
  状态和 C128 注意力处理 9 个真实提示 ID。两种精度下，4 层输出均在两次重置后逐位复现。
  第 4 层隐藏输出相对 BF16 CPU 参考的相对 L2 为 W8A16 4.37%、W4A16 12.39%。
  排除加载和文件输出后，9 个 token 的流水线分别耗时 636–666 ms、606–644 ms。
  见 `.cache/rk1828/qwen4-four-card-prefix-20261210-qWObXW/`。

<a id="native-c128-generation-entry-point"></a>

## 原生 C128 生成入口

`specferry_rk1828_qwen4_generate` 接受固定输入 ID 和完整包清单，
输出生成 ID 与请求计时。重复请求之间可重置状态而保留常驻图。
初始路径的 Prefill 和 Decode 每步均处理一个 token。历史样例参数为
`PACKAGE.tsv INPUT_IDS.txt 16 2`。当前清单首行依次写 `specferry-qwen4-v2`、
解码器精度（`W4A16`、`W6A16` 或 `W8A16`）和容量 `128`，用制表符分隔。
扩容补丁沿用此格式，将容量改成与图和输入资源匹配的 `512`、`1024` 或 `2048`。
随后按检查点顺序列出 40 行解码器，恰好分成四个连续设备区间。

| 行标记 | 标记后的制表符分隔字段 |
| --- | --- |
| `delta` | 设备 ID、前段图目录、后段图目录、主机 FP32 状态权重 |
| `attention` | 设备 ID、前段图目录、注意力核心图目录、后段图目录 |
| `ple` | 投影目录、卷积尾段目录、打包的键、查询和卷积缩放因子 |
| `output` | 最终流混合器目录、W6 词表图目录 |

最后两项写在解码器各行之后。资源路径均相对清单。
`input-assets/` 包含检查点原始 BF16 嵌入、n-gram 元数据和固定 FP16 旋转位置表。
在 fpga03 用 `specferry manage artifacts pack-qwen4-inputs` 准备输入，
转换完成后用 `specferry manage artifacts pack-qwen4` 组包，参数见
[命令参考](../../cli/reference.md)。

执行器把单核解码图分散到每卡 8 个核，同一层的图留在同一个核。
最初 W4A16 包全部固定在核 0，前 11 张图常驻后 `MODEL_SETUP` 失败，
被拒图单独运行通过。同一包改用 8 核分配后，首卡全部 22 张解码图加载、释放成功。
见 `.cache/rk1828/qwen4-9b-four-card-packages-20261210-LghCU8/`。

双核最终混合器和八核词表投影均从核 0 开始。W8A16 第 9 层若与 PLE 同卡，
从核 4 开始。先前放在核 1 并常驻 PLE 和另一解码层时，其残差/MoE 后段图
在首个 token 失败。改到核 4 后，同一十层前缀完成，迁移层的输入行逐位一致。
对照表明结果依赖放置，SDK 内部限制仍未明确。

增量 KV 的 W8A16 可选 `--prefill-pipeline ROWS`，沿用 M1 图在四卡重叠处理连续
提示组。主机亲和性、时间线和诊断参数见
[实现与对照测量](../experiments/qwen4-pipeline-results.md)。

实验选项 `--device-rows` 要求 M1 图与分区同步（`ranged`）KV。
W4A16 的 `ranged` 限单提示，必须同时用 `--prefill-pipeline 1`、
`--workers-per-card 4`、`--device-rows` 和每卡 4 个核组。
其他 W4A16 配置沿用串行整张量 KV 路径。精度比较、强制历史和四层诊断见
[Decode 测量](../experiments/qwen4-decode-results.md)。

每层的投影图读取残差图已上传的隐藏输入，残差图直接读投影图的注入缩放因子。
注意力核心图也消费投影输出，在更新任何 KV 输入前把结果直接交给残差图。
这些连接复用同卡同核的 FP16 行。层间交接、主机递归和 KV 打包仍分开执行。

每次调用 `rknn3_run` 传入消费图输入描述符的临时副本，分配仍归生产图所有。
桥接代码检查单核放置、形状、步幅和分配容量。复用方向很重要。第 0 层隐藏行
逻辑长度与投影输入均为 16 KiB，残差输入分配 256 KiB，仅后者能同时满足两种约定。
RKNN3 1.2.0 头文件未保证跨上下文复用。默认关闭此项，SDK、模型或放置变化后重新验证。

[Decode 后续试验](../experiments/qwen4-decode-followup-results.md)使用 W8A16、
`--attention-kv ranged --prefill-pipeline 1 --device-rows`，
每卡 4 或 5 个工作线程，核组数与线程数匹配。以下开关须显式设置。

| 选项 | 阶段 | 行为 |
| --- | --- | --- |
| `--ranged-hidden` | 两阶段 | 向已有的 256 KiB DeltaNet 残差分配写入当前 16 KiB 行。 |
| `--prepare-attention` | Decode | 隐藏行到达前上传当前旋转位置行和掩码。 |
| `--overlap-kv` | Decode | 先向下游传隐藏行，再提交 KV，末阶段等待所有先前提交。 |
| `--overlap-ple` | 两阶段 | 当前 n-gram 投影与第 0 层并行，门控前汇合。 |
| `--device-ple-history` | 两阶段 | 下一位置前交换 PLE 尾段两个专用 FP16 历史缓冲。 |
| `--adjacent-rows` | 两阶段 | 符合同核配对条件时，两张注意力消费图直接借用 DeltaNet 输出。 |
| `--paired-rows` | 两阶段 | 每卡 5 个工作线程，输入阶段后的每对层放同核，直接传行给下一个 DeltaNet 或注意力层。 |
| `--delta-threads 2` 或 `4` | Decode | 调用线程和休眠待命的辅助线程分别负责互不相交的头，默认单线程。 |

`--trace-request` 下的 `decode_prepare` 和 `decode_commit` 记录主要行区间之外的工作，
调用次数按 3 个阶段合计。并发区间可以重叠。启用 PLE 重叠时，
`helper_wait_ns` 是调用阶段等待辅助线程的时间，辅助线程的并发工作不计入该阶段
的图和输入输出计数。两个 PLE 开关仍排除四层诊断与 `--compare-pipeline`。
常规四层回放布局无可用相邻配对。

[配对放置](../experiments/qwen4-decode-investigation-results.md#borrowing-rows-across-layers)
用 `--paired-rows` 取代 `--adjacent-rows`，设备内连接由 4 条增至 19 条。
9 个 DeltaNet 生产图各预留 256 KiB 残差绑定空间，行形状仍为 16 KiB。
首个工作线程仍在其两层之间处理 PLE 门控。

完整 W8A16 流水线配置 `--prefill-pipeline 1` 时，`--workers-per-card` 可把
每卡连续层组分给不同工作线程。2 线程各 5 层、4 核。4 线程分别处理 2、3、3、2 层，
各 2 核。5 线程各 2 层。PLE 留在核 1，第 9 层留在核 4。最后一行到达末线程后运行输出头。
三种划分保持层与卡的对应关系、图集和精度。

[放置模块](../../../framework/models/qwen4/rk1828/placement.rs)分配各层的核并划分卡内阶段。
核组数默认随线程数变化。放置对照可选单线程配 `--core-groups 2`，
或双线程配 `--core-groups 4`。常规布局保持各核解码层总数，
其中仅双核组划分还保持各核不同层型的数量。可选配对布局会改变各核层数。

每个工作线程始终持有其图句柄与状态。每卡的锁允许多行并发，禁止在其他线程执行一行时
释放图。流水线交接在锁外。提前执行的 PLE 线程独占图，不取该锁。
第一次让核集合重叠的尝试在执行图时失败。目前互斥放置仅适用于这套每卡 10 层的 40 层包。

当时部署的 W4A16 和 W8A16 包均完成板端核对。四卡权重文件合计依次为
W4A16 1.30、1.26、1.26、1.70 GB，W8A16 2.33、2.28、2.29、2.72 GB。
以上是编译后的文件大小，设备分配峰值需另测。

<a id="four-card-dinner-request"></a>

## 四卡晚餐邀请请求

两个包使用相同提示和 W6A16 词表头，Prefill 与 Decode 均为单 token，
主机 FP32 更新 DeltaNet。每包生成 16 个 ID，重置后再测得到相同结果。
W8A16 全部匹配 BF16，W4A16 前 10 个相同，第 11 个输出 1049，BF16 为 26760。
加载与重置不计入请求时间。

| 精度 | 输入 / 输出 | 准备 | TTFT | 总吞吐 | 首个 token 后 Decode | 匹配 BF16 的前缀 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 96 / 16 | 186.89 s | 72.12–73.21 s | 0.189–0.190 tok/s | 1.26–1.32 tok/s | 16 / 16 |
| W4A16 | 96 / 16 | 148.47 s | 68.68–69.61 s | 0.199–0.201 tok/s | 1.37–1.40 tok/s | 10 / 16 |

证据位于 `.cache/rk1828/qwen4-9b-four-card-packages-20261210-LghCU8/` 下的
`w8a16-dinner96-layer9-relocated.log`、`w4a16-dinner96-final-placement.log`
和 `dinner96-comparison.json`。

<a id="w8a16-stage-profile"></a>

### W8A16 分阶段计时

同一常驻四卡包按关、开、关顺序跟踪 96/16 请求，3 次均匹配参考 ID。
开启跟踪后请求历时比两次对照均值高 0.39%。
同步应用阶段计时在内存累计，排除初始化和日志。

| 阶段 | 首个 token 前 | 此后每个 token 平均耗时 |
| --- | ---: | ---: |
| 显式张量复制和 SDK 同步 | 36.61 s | 396.4 ms |
| 同步图调用和等待完成 | 22.30 s | 237.7 ms |
| 主机 FP32 DeltaNet 更新与精度转换 | 12.88 s | 151.4 ms |
| 其他主机工作 | 0.21 s | 6.9 ms |

首次预测后，每个 token 调用图 94 次。40 个解码残差/MoE 图耗时 122.9 ms，
词表矩阵投影 2.4 ms，logits 读回和贪心选择另计。每步 Decode 显式统计的
27.2 MB 逻辑张量中，23.4 MB 为 10 层注意力的固定 C128 历史与当前 KV。
逻辑字节不含 PLE 状态反馈或设备内部流量。同步 SDK 调用含派发与等待，
无法据此判定设备内部各算子的耗时。

归档的 Qwen3.5-0.8B 96/16 对照中，SpecFerry 6 张解码图为 10.10 tok/s，
专用 W8A16 LLM Session 为 114.48 tok/s。此处 Qwen4 对照为 1.29–1.31 tok/s。
模型规模、状态位置、图粒度和运行时均会影响比较。
见 `.cache/rk1828/qwen4-profile-20261210-UyVjIB/summary.json`
与 [Qwen3.5 对照](../performance/qwen.md#eight-core-llm-session-comparison)。

<a id="incremental-w8a16-attention-kv-synchronization"></a>

### W8A16 注意力 KV 增量同步

`ranged` 在原 C128 图上用 RKNN3 区间同步。各层的历史 K/V 输入缓冲一次上传初始化。
普通步骤从每个当前输出读出本 token 的两个 FP16 头，分别打包历史条带，再更新卡上
两个区间。最后一个位置只输出注意力结果，不追加条带。`full` 对照仍传整张量。

稠密 NCHW 的每张输出中，临时槽 127 的两行各 512 字节，字节偏移 65,024、
130,560。下一步 NC1HWC2 输入需要在 `occupied * 8192` 写一个 8,192 字节条带，
每组 16 个通道只填前 2 个。主机仅重排新行，历史留在卡上。先读完全部输出再更新输入。
若只完成部分更新，须在后续执行前重置。

第 3 层在 `0003:31:00.0` 上运行，3 张图均从核 0 开始。W8 对照与区间模式在
96 位置前缀后的连续两步逐位相同，包括稠密当前 K/V、下步打包历史 K/V 和掩码。
C128 最后合法位置和重置为空缓存后也一致。每种模式各做 5 遍空缓存热回放，
每遍全部 8 个层输出均匹配归档 W8 结果。

| 每层每步 | `full` | `ranged` |
| --- | ---: | ---: |
| 无跟踪整层耗时中位数，各 5 遍、每遍 8 步 | 24.37–25.20 ms | 12.43–14.28 ms |
| K、V 读调用 / 请求字节 | 2 / 262,144 | 4 / 2,048 |
| K、V 写调用 / 请求字节 | 2 / 2,080,768 | 2 / 16,384 |
| KV 读平均耗时 | 2.75 ms | 1.92 ms |
| KV 写平均耗时 | 9.06 ms | 0.81 ms |
| 每遍重置和初始化中位数，层计时外 | 0.28 ms | 9.50–9.51 ms |

传输统计排除掩码、初始化、快照与设备内部流量。开启跟踪的中位数相对前后无跟踪
中位数的均值，`full` 高 0.3%，`ranged` 高 11.1%。层速度比较以无跟踪组为准。
原始数据、输出和构建身份见 `.cache/rk1828/qwen4-kv-oKo04H84/`。

四卡用同一 W8A16 包和 96/16 晚餐邀请，按 `full → ranged → full` 顺序，
每组重置后各测两次。`ranged` 覆盖全部 10 层完整注意力。
6 个请求均生成固定 BF16 参考的 16 个 ID。

| 请求指标 | `full`，4 次 | `ranged`，2 次 |
| --- | ---: | ---: |
| TTFT | 70.98–71.65 s | 62.95–64.37 s |
| 生成历时 | 82.33–83.01 s | 72.85–74.77 s |
| 实际总吞吐 | 0.193–0.194 tok/s | 0.214–0.220 tok/s |
| 首个 token 后 Decode | 1.26–1.33 tok/s | 1.44–1.52 tok/s |
| 含 KV 初始化的重置 | 12.7–13.3 ms | 92.4–104.3 ms |

Decode 速率中位数提高 12.5%，含重置的生成历时中位数减少 10.9%。
三组准备耗时 184.9–185.6 s，均在请求计时外。W8 可用 `--attention-kv ranged`
选择已验证路径，默认 `full`。验收仅覆盖该提示和上述层回放。
逐项结果见 `.cache/rk1828/qwen4-kv-oKo04H84/summary.json`。

<a id="replay-layer-3"></a>

#### 回放第 3 层

[构建板端程序](#board-build)后，使用独立诊断目标 `specferry_rk1828_attention`。
下表给出历史复现参数。每次对照用新目录 `OUT`，在同一目录下分存
`full` 与 `ranged` 的输出。两种调用分开受监护执行，每次检查退出和释放。
第一组参数恢复 96 位置前缀，第二组从空缓存运行整层。

| 参数 | 取值 |
| --- | --- |
| `CARD` | `0003:31:00.0` |
| `LAYER` | `.cache/rk1828/qwen4-9b-four-card-packages-20261210-LghCU8/w8a16/layer-03` |
| `PREFIX` | `.cache/rk1828/qwen4-rust-attention-20261210-uQnDWA/fixture` |
| `FIXTURE` | 参考缓存 `attention-composition/board-inputs/chain-fixture` |
| 前缀 | `CARD LAYER/core PREFIX 96 OUT/prefix-MODE --attention-kv MODE` |
| 整层 | `chain CARD LAYER/pre LAYER/core LAYER/post FIXTURE OUT/chain-MODE --attention-kv MODE` |

分别用 `diff -qr "$out/prefix-full" "$out/prefix-ranged"` 和
`cmp "$out/chain-full/output.f16" "$out/chain-ranged/output.f16"` 逐位核对。
整层调用报告整层耗时。仅独立诊断时在 `--attention-kv` 前插入 `--profile-kv`。

<a id="eight-row-deltanet-prefill-on-w8a16"></a>

### W8A16 的八行 DeltaNet 预填充

第 0 层回放取固定 96 token 晚餐提示的前 17 个 token 嵌入。每遍计时覆盖前 16 行
的整层图执行、FP32 递归、复制和同步。额外 1 行 M1 检查向单 token 执行的交接。
PCIe 设备 `0003:31:00.0`，核 0，预热 1 遍、测量 8 遍。
M1 对照与原 Rust 执行器逐字节相同。

| 方案 | 每 16 位置耗时中位数 | 16 行隐藏输出最大相对 L2 |
| --- | ---: | ---: |
| 前后两组 M1 对照 | 258.46–263.60 ms | 0 |
| M8 投影和 M8 后段 | 68.39 ms | 5.408% |
| M8 投影和 M1 后段 | 186.87 ms | 5.408% |
| M8 投影、独立 M1 注入门和 M8 后段 | 116.51 ms | 0.073% |
| M8 投影、独立 M1 注入门和 M1 后段 | 203.97 ms | 0 |

初版 M8 投影的递归投影字节和 FP32 状态与 M1 相同，4 个残差注入缩放因子有差异。
部分门值在 M1 饱和到零，在 M8 返回约 0.0001068。把记录的 M1 缩放因子交给
M8 后段后，最差隐藏行误差从 5.408% 降到 0.073%。独立 M1 门图在板端复现了这些值。
配原 M1 后段后，全部隐藏行、第 8 和 16 位置的卷积与递归状态，以及紧随其后的
M1 行均逐位相同。剩余 M8 后段差异位于 FP32 递归之外。

只加投影的图组选表中最后一行，M8 投影与 M1 门图在四卡上依次增加约
261/228/261/228 MB 编译权重文件。生成器按层调度每个块。PLE、10 个完整注意力层
和 FP32 DeltaNet 更新仍按因果次序访问各位置。绝对旋转位置和增量注意力 KV 与 M1
共享。末尾不足整块的部分和全部 Decode 沿用单 token 路径。

在 fpga03 用各 DeltaNet 层固定的 M1 `pre.onnx` 编译。

```sh
specferry manage artifacts rk1828 --json <<'JSON'
{"task":"qwen","request":{"action":"delta-prefill","source":"SOURCE/pre.onnx","output":"BANK/layer-00"}}
JSON
```

各层目录保存 `pre/model.rknn`、`pre/model.weight`、`gate/model.rknn`、
`gate/model.weight` 和来源、产物元数据。复制时核对文件集合、长度和部署约定，
两组对照保留原包。执行器参数顺序为
`PACKAGE.tsv INPUT_IDS.txt 16 2 --prefill-m8 BANK --attention-kv ranged`。
板测证据和转换清单位于 `.cache/rk1828/qwen4-prefill-N5xJ0rig/`。

增量 KV 相同时，仅加 M8 投影的图组在四卡整模上变慢，尽管单层更快。
96/16 的两次对照见下表，四次请求均匹配 16 个 BF16 ID。
107/16 请求处理 13 个完整块和 3 个尾部 token。候选与新测 M1 对照的 16 个 ID
相同，均在最后一个位置输出 3172，BF16 为 2688。

独立后段图组用同一 `delta-prefill` 操作，源改为 `SOURCE/post.onnx`，
设置 `"post":true`。运行时在投影图组选项后加 `--prefill-post-m8 BANK`。
全部加载时，在投影和门图之上，四卡后段权重依次增加 1.58/1.38/1.58/1.38 GB。
将全部 30 个后段放回原核，首卡第 0 层投影在 `MODEL_SETUP` 收到 `ACK_FAIL`。
主机内核无对应设备或存储故障。SDK 错误无法确定具体资源上限。

改放置后每卡加载 6 个 M8 后段，共 24 个。保持原 M1 放置，按编译权重大小分配新增图。
先在每卡负载最轻的 6 个核上放 M8 后段，再放投影和门图。可选 `placement.tsv`
每行依次写层号、投影和门图核号、后段核号，用制表符分隔。
后段核号填 `-` 表示该层沿用 M1 后段。此版每卡多驻留约 1.41–1.44 GB 编译权重。
Prefill 仍运行 M1 注入图。Decode 和尾部短块走原 M1 路径。

| 四卡 96/16 | M1 Prefill | M8 投影、M1 后段 | M8 投影、24 个 M8 后段 |
| --- | ---: | ---: | ---: |
| TTFT | 62.80–63.16 s | 72.62–72.84 s | 59.93–60.21 s |
| 生成历时 | 72.99–73.20 s | 83.86–83.93 s | 71.41–71.73 s |
| 总吞吐 | 0.219 tok/s | 0.191 tok/s | 0.223–0.224 tok/s |
| 首个 token 后 Decode | 1.47–1.49 tok/s | 1.33–1.35 tok/s | 1.30–1.31 tok/s |
| 常驻包准备 | 185.87 s | 258.81 s | 311.08 s |
| 每组两次请求匹配的 BF16 贪心 ID | 16/16 | 16/16 | 16/16 |

24 后段方案使 TTFT 中位数下降 4.6%、生成历时下降 2.1%，但 Decode 中位速率
下降 12.0%，准备增加 125 s。保留 M1 默认，分块路径供复现比较。
数据无法单独判定 Decode 变慢的原因。

两次 96/16 后，在同一常驻 24 后段进程中重置并测 107/16，处理 13 个整块和 3 个尾 token。
TTFT 为 66.93 s，M1 为 71.42 s。生成历时 78.30 s，M1 为 81.58 s。
首个 token 后 1.32 tok/s，M1 为 1.48 tok/s。16 个 ID 与 M1 相同，
两组均与 BF16 匹配前 15 个，末项偏差如上。
见 `.cache/rk1828/qwen4-prefill-N5xJ0rig/summary.json`。

<a id="resident-control-and-shared-shape-prefill-probes"></a>

### 常驻图对照与共享形状预填充探针

M1 → M8 → M1 在同一进程中常驻全部原图、30 个 M8 投影、30 个 M1 门图与
24 个 M8 后段。各请求只切换是否分块预填充。96/16 请求使用增量 KV，均匹配
同一组 16 个贪心 ID。

| 常驻图相同的 Prefill 调度 | TTFT | 生成历时 | 首个 token 后 Decode |
| --- | ---: | ---: | ---: |
| 前置 M1 | 75.51 s | 87.39 s | 1.263 tok/s |
| M8 | 62.46 s | 74.50 s | 1.246 tok/s |
| 后置 M1 | 75.06 s | 86.93 s | 1.264 tok/s |

这套常驻配置中，M8 的 TTFT 缩短约 17%。与较早的纯 M1 包相比，常驻 M1 对照
已出现 Decode 变慢。试验分离了阶段切换影响，跨进程常驻包差异的原因仍不明。
准备耗时 325.53 s。

第 0 层 M1/M8 动态形状后段编译成单个 196,905,472 字节权重文件，接近静态 M1
后段大小。RK1828 公开接口可选择两种形状。每次重新上传输入时，M8 相对静态 M8
的相对 L2 为 0.0159%，M1 每次均出现非有限值。颠倒编译器声明形状的顺序，
产物逐字节相同。新建上下文只执行 M1，5 次均有 545/8,192 个非有限值。
静态 M1 对照输出有限。共享形状后段只供诊断。

把 M8 投影门的 sigmoid 改写为按符号分支的指数运算后，第 0 层样例的注入缩放差异
不超过 FP16 在 1 附近的一个单位（最大绝对差 0.00097656）。投影字节、FP32 递归
与卷积状态仍匹配 M1。残差/MoE 的隐藏输出异常仍在，相对 L2 为 5.415%。
仅验证一层、两个块和一次 M1 续接。

另一次四卡诊断保持同样的 30 个投影、30 个 M1 门图与 24 个 M8 后段常驻。
两次重复均直接用原 M8 投影的 8 行门值，跳过逐 token 的 M1 门调用。
96/16 请求 TTFT 为 48.24–48.68 s，前一次常驻试验保留门调用时为 62.46 s。
两次诊断的输出 ID 相同，但只与验收路径匹配前 9 个。第 10 个 ID 为 0，
验收路径为 13。已检查的分块路径仍保留逐 token 门图。候选程序及逐请求数据在
`.cache/rk1828/qwen4-prefill-history-0eqPRB5c/`。

<a id="retained-history-on-four-card-w8a16"></a>

### 四卡 W8A16 保留历史

原生生成器可在同一进程中处理已分词的多轮会话。输入每行给出接在上一轮生成 ID
之后的新 ID，调用者提供模板分隔符。`--conversation retain` 复用精确前缀，
`replay` 清空状态并重算全部提示，`compare` 在相同常驻图上跑两组并拒绝不同的生成 ID。
每组开始时重置。超容量请求直接拒绝。历史参数为
`PACKAGE.tsv CONVERSATION.ids 8 --conversation compare --attention-kv ranged`。

已提交位置保留注意力 KV、FP32 DeltaNet 状态、卷积历史、PLE 状态和输入 n-gram 历史。
上一轮末次预测仍在原绝对位置消费。执行失败后不能续用该前缀。

M1 Prefill 和增量 KV 下，两组每轮均生成相同的 8 个 ID。首轮提示 39 个 token，
第二轮共 69 个，已提交 46 个。复用时处理 23 个位置，含上一轮末次预测。
第二轮 TTFT 从 46.09 s 降至 15.64 s，生成历时从 50.96 s 降至 20.25 s。
样本为同一进程中回放和复用各一组。截到上限的输出用于精确 ID 检查。
原始输入和日志见 `.cache/rk1828/qwen4-prefill-history-0eqPRB5c/`。

<a id="rust-projection-runner"></a>

## Rust 投影诊断程序

[板端构建](#board-build)之外的可选目标 `specferry_rk1828_projection`
接收 `DEVICE MODEL_DIR SAMPLES.bin OUTPUTS.bin`。`MODEL_DIR` 包含归档 FP16
门投影的 `model.rknn` 和 `model.weight`。输入为 16 行宽度 1024 的紧凑 FP16。
程序预绑定 `hidden` 输入和 `gate` 输出，预热时采集 16 行输出，随后报告 8 轮计时。
计时包括同步图执行，排除主机缓冲复制和显式同步。RKNN3 图接口提供单次同步运行调用。

编译图、权重和输入样例曾在 fpga02 重建并与归档核对。
RK1828 `0001:11:00.0` 上各用 3 个 Rust、3 个 C++ 进程，
每个进程的 16 行输出均与归档硬件输出逐位相同。每进程计时 128 次调用。
各取 24 轮平均值，Rust 中位数 725.7 µs/次，范围 683.4–909.9 µs/次。
C++ 中位数 721.6 µs/次，范围 674.2–790.3 µs/次。
同步测量无法单独确定外部函数接口开销。历史对比使用归档 C++ 程序与 Rust Release
程序。证据见 `.cache/rk1828/rust-projection-20261210-1iIiIn/`，
原始对照见 `.cache/rk1828/qwen3.5-0.8b/linear-bitwidth-z4XxDXDV/`。
