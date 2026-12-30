# 四卡 RK1828 部署 Qwen4-9B-A3B

[Qwen4-9B-A3B](https://huggingface.co/Theunixroot/Qwen4-9B-A3B) 是社区混合专家（MoE）
衍生模型。首版在 RK3588 上用 4 张 RK1828，每卡连续 10 个解码层，第 4 卡另放最终混合器和词表头。
原 C128 请求占 128 个输入位置中的 96 个，生成 16 个 token。

| 用途 | 资料 |
| --- | --- |
| 包与请求格式 | [C128 来源](#原生-c128-生成入口)、[运行器约定](../../../framework/devices/rk1828/README.md#qwen4-9b-a3b-输入) |
| 实现对比 | [SpecFerry 历史](../performance/qwen4-history.md)、[后续结果](../performance/context-scaling.md#跨模型-prefill)、[Session 诊断](../models/whole-model-coverage.md#qwen4-9b-a3b-session) |
| 部署决策 | [权重估算](../experiments/qwen4-capacity.md)、[已验证放置](../models/whole-model-coverage.md#c512-至-c2048)、[设备停机限制](inference-roadmap.md#再次上板前) |
| 新实验 | [当前计划](../../../TODO.md#rk1828当前计划)、[测试选择](../performance/benchmark-turnaround.md#选择测试层级) |

下列参数用于历史测试，执行前查[当前 CLI 支持](../../cli/workflows.md)和上板条件。

## 板端构建

需 CMake、Ninja、Cargo、Rust ≥1.85、bindgen、libclang 及配套 RKNN3 头文件与运行库。
SDK 链接检查及跨平台 CPU 测试还需 C++17 编译器。
板端读 token ID，转换、分词和 CPU 参考另行运行。

```sh
specferry compile program --name runtime --target rk1828 --dry-run
specferry manage workspace --test --target rk1828 --dry-run
```

去掉 `--dry-run` 执行。默认 Release，程序位于 `build/runtime/rk1828/rust/release/`。
一次 Cargo 调用构建[七个运行器](../../../cmake/devices/rk1828/runners.txt)，含稠密生成、Qwen4 生成、
Qwen3.5 固定与混合宽度生成、Gemma Session 和两个 Qwen Session。RK 执行器只用 Rust。
Qwen3.5-0.8B 的 `specferry_rk1828_qwen_generate` 支持六组或打包解码器，
`specferry_rk1828_qwen_mixed` 只供既有诊断，原设备限制不变。
额外的[诊断目标](../../../framework/devices/rk1828/probes)用
`cmake --build "$build_dir" --target NAME` 指向已配置的 RK1828 构建目录。

### 原生 Rust 对照

bindgen 和 libclang 从 RKNN3 头文件生成图与 Session 绑定，写入 Cargo 构建目录。
找不到工具时配置 `BINDGEN`、`LIBCLANG_PATH`。离线测试用独立 Rust 参考核对两种门函数的
FP32 输出、卷积历史与递归状态。历史 C++ 结果留作[乘加收缩差异记录](../performance/context-scaling.md#c2048-下-qwen4-的紧凑-kv-与相邻层合图)。

Qwen3.5-9B 和 Gemma 的[稠密参考工具](../../../tools/reference/rk1828_dense.py)复用单个
[主机离线程序](../../../framework/devices/rk1828/README.md#主机离线工具)
`specferry_rk1828_dense_reference`，默认读取本机 Cargo Release 产物，可用 `--runner` 指定。
Transformers 独立执行参考计算，Rust 按层检查张量和输出，Qwen 递推复用部署代码。
离线检查不链接 RKNN3，无法验证调度、回调顺序或设备速度。

| 目标 | 用途 |
| --- | --- |
| `specferry_rk1828_qwen4_generate` | 生成、历史复用、Prefill 调度和跟踪 |
| `specferry_rk1828_projection` | [FP16 投影基准](#rust-投影运行器)和[独立 MoE](../experiments/qwen4-decode-results.md#第-0-层真实混合专家) |
| `specferry_rk1828_pipeline` | 显式状态和外部输入的[图间交接回放](#四卡流水线回放) |
| `specferry_rk1828_attention` | [注意力核心与整层回放](#w8a16-注意力-kv-增量同步) |
| `specferry_rk1828_delta` | 回放 DeltaNet 层，可固定卷积及递归状态 |
| `specferry_rk1828_output` | 固定隐藏行比较混合器 logits 和选中 ID |

设备对比固定发布配置、各阶段放置、包和 token ID。保留二进制与 SDK 标识、原始计时。
全部运行器（含诊断）须遵守[上板监督规则](inference-roadmap.md#再次上板前)。

## 参考与组件检查

新转换[只用 fpga03](inference-roadmap.md#在-fpga03-离线编译)。
最初 x86 RKNN3 1.2.0 转换在 fpga02，权重和队列原存 `~/.cache/specferry/qwen4-rk1828/`，仅供追溯。
Qwen4 固定版本 `bc7fad8d9ce46b2229d8031506c2d3c3950fb810`，5 个 BF16 分片共
17,999,905,896 字节，均通过指定 SHA-256 校验。配置确认 40 个解码层，每 token 从 48 个专家选 8 个。
用 Transformers 源码 `568f1f41a11f65e65b4e5894297812c98e263ed6` 和隔离依赖加载配置。
板端缓存 `.cache/rk1828/qwen4-9b-reference-20261210-UrfECI/` 保存固定配置、下载校验值、
分词样例和精度探测。

原生分词器将原晚餐邀请编码为 107 个 token，性能样例固定为精简版 96 个并关闭思考。
官方 eager CPU BF16 参考无差异加载 975 个张量，各样例贪心生成 16 个 ID。
两种邀请前 15 个 ID 一致。城市样例中文输出重复，仅用于核对数值。

| BF16 CPU 样例 | 输入 token | 输出 token | 首次前向 | 后 15 次前向 |
| --- | ---: | ---: | ---: | ---: |
| 城市 | 34 | 16 | 3.627 s | 5.244 s |
| 精简晚餐邀请 | 96 | 16 | 5.701 s | 5.388 s |
| 原晚餐邀请 | 107 | 16 | 6.201 s | 5.665 s |

计时含前向钩子，不含跟踪序列化。板端 `full-bf16-reference-evidence/` 存 ID、文本、加载报告、
日志和文件摘要。fpga02 原跟踪（logits、路由和状态）在 `reference/reference-full-20261210-185733/`。

- **合成 MoE。** RKNN3 1.2.0 将 `exUnifiedMoE`（48 选 8）编成 W8A16 和 W4A16，
  日志含 top-k、gather、FFN 和合并节点。只验证缩小张量的通用图转换，未上板或核对 Qwen4。
  源码、编译日志和产物见板端 `moe-compiler-probe/`。
- **真实首层 MLP。** 分片仍在下载时读取完整字节区间内的 MoE 权重（含共享专家），
  在 RK1828 用 16 个固定单 token 向量运行。相对 CPU FP32 输出的 L2 误差，
  W8A16 为 2.53%，W4A16 为 11.84%。参考、误差和摘要见 `real-layer0-moe/comparison.json`。
- **完整首层。** 固定非零状态时，W8A16/W4A16 隐藏输出相对 L2 为 5.92%/6.23%，
  递归状态均为 23.93%。SDK 报 FP32 状态端口，但各输出全部 524,288 个元素均能用 FP16 精确表示。
  独立未量化 DeltaNet 对照也如此，状态误差 26.74%，故改用主机 FP32。见 `layer0-state-probe/`。
- **两图 DeltaNet。** 以 FP32 递推为界，RK1828 执行投影及残差/MoE 图，
  主机保存和更新卷积、递归状态。真实首层固定非零状态的隐藏输出相对 L2 降至
  W8A16 0.119%、W4A16 1.869%。另一个 W8A16 层连续两步非零状态通过，误差 0.330%、0.488%。
  见 `delta-two-graph/comparison.json` 和 `delta-two-graph/layer-02/comparison.json`。
- **注意力层。** Rust 在 RK1828 执行零起算第 3 层的流混合、C128 注意力及 MoE 后段。
  两种精度连续 8 步在 3 次重置间逐位复现。对照原权重 FP32 eager，
  W8A16/W4A16 相对 L2 为 0.410%/5.660%，整层每步中位 23.80/21.94 ms。
  见 `attention-composition/board-0003-composition-WuPfMi/results.json`。
  10 个全注意力层均有 FP16 混合图和两种量化核心/后段组合。
  对照 fpga02 完整权重分片核查了 240 个源张量摘要。
- **逐层嵌入（PLE）。** 整图设备执行失败后，改由 RK1828 执行 FP16 投影和显式抽头卷积，
  主机做 FP32 归一化和门控。固定输入相对 L2 为 0.0581%。
  集成 Rust 路径两次恢复相同状态，8,192 个隐藏值均与记录的注入结果逐位一致。
  见 `real-layer1-ple-host-fallback/` 和 `.cache/rk1828/qwen4-rust-ple-20261210-3L2KnT/`。
- **输出。** 最终流混合器初导出在板上出错。显式静态形状将 4 个固定行的混合误差降至
  0.090–0.167%。保留 W6A16 词表投影，4 个贪心 ID 均与 CPU 一致，
  248,320 个 logits 相对 L2 为 2.035–2.250%。修复前后见
  `.cache/rk1828/qwen4-output-diagnosis-YJ4jaX5S/`。
- **合成 Session。** 厂商转换器和运行库通过含 Qwen4 元数据的因果注意力测试。
  显式给出 logits 端口名和特殊 token 字段，W8、W4 各生成 2 个贪心 ID。
  成功日志和早期初始化故障见 `vendor-session/`。缩小形状的四卡 Session 传入 PLE 回调输入，
  两种精度下真实 PLE 特征切片与全零对照均生成不同 ID。
  见 `.cache/rk1828/vendor-residual-session-20261210-lLxhjv/`。
- **真实 Session。** 首个全注意力解码层配 4,096 项词表切片，新建 4 行 Prefill 相对 L2 为 5.416%，
  保留状态的单行调用发生分歧。原 Session 与流式卷积失败见
  `.cache/rk1828/qwen4-output-diagnosis-YJ4jaX5S/vendor-real-layer/`。
  [后续实验](../experiments/qwen4-decode-investigation-results.md#官方-llm-session)
  折叠初始卷积状态但保留流式控制，在真实 Session Decode 联合运行第 2、3 层。
  结果取决于编译形状。回调值即使有限也须对照该前缀的参考。
- **n-gram。** Rust 哈希按权重顺序输出 16 个头索引，EOS 后重置历史。
  含连续 EOS 的 10 个 token 共 160 项均与固定 Transformers 一致，重置后复现。
  标准索引、权重缓冲和预期 BF16 嵌入见板端 `reference-fixtures/`。

## 运行时与模型包范围

Rust 生成器管理放置、请求状态、嵌入查表、n-gram 历史、采样和交接，直接调用 RKNN3。
主机用 FP32 更新敏感的卷积及 DeltaNet 状态。

下表仅列早期实验。W6 与 C2048 见[后续覆盖](../models/whole-model-coverage.md#c512-至-c2048)。
依[测量规则](inference-roadmap.md#测量规则)，SpecFerry 与 Session 混合路径
（含计时外部分）仅供诊断，不得据此声称收益或计入任一后端覆盖。

| 后端 | 解码精度 | 词表头 | 已验证范围 |
| --- | --- | --- | --- |
| SpecFerry 通用图 | W8A16 | W6A16 | 四卡 C128/C512 生成、增量 KV、重叠 M1 Prefill。C128 验证历史复用 |
| SpecFerry 通用图 | W4A16 | W6A16 | 四卡 C128 串行及每卡四工作线程，第 11 个输出分歧 |
| Rockchip LLM Session | 真实 W8A16 片段、合成 W8A16/W4A16 对照 | 真实层 4,096 项切片 | 指定历史回放，未测得完整 Qwen4 Session 生成速度 |

W8A16/W4A16 指量化权重和激活边界，内部累加精度需另证。图执行器限制单权重文件 ≤1 GiB。
每卡可常驻多图，状态、工作区和临时分配须另行预算。

详见 [RKNN3 MoE 转换指南](https://github.com/airockchip/rknn3-toolkit/blob/v1.2.0/doc/EN/08_RKNN3_MoE_ONNX_Export_And_Conversion_Guide_V1.2.0.pdf)
及[厂商多卡示例](https://github.com/airockchip/rknn3-model-zoo#52-multi-card-inference)。
[Qwen3.5 实测](../performance/qwen.md#fp16-解码器和词表对照)记录了厂商示例及测量口径。

## 四卡流水线回放

`specferry_rk1828_pipeline` 用于诊断单图交接。提示重叠执行用
`specferry_rk1828_qwen4_generate --prefill-pipeline`，参见
[生成参数](../experiments/qwen4-pipeline-results.md#复现)。

回放参数依次为 `STAGES.tsv INPUT_ROWS.bin OUTPUT_ROWS.bin`。显式指定 4 卡各自连续图段，
一次绑定端口，回放期间图常驻。TSV 每行一个阶段，依次写设备 ID、相对 TSV 的模型目录、
起始核、FP16 输入名和输出名。附加输入/输出名对指定零初始状态，每步反馈。
同一设备可占连续多行。分别报告图、交接和状态复制时间，可在整包就绪前测试主机调度。

- 四卡（含此前停用的 `0000:01:00.0`）均逐位通过存档 FP16 投影，仅证明该图。
  另一次常驻测试每卡用不同 FP16 仿射图，8 行输入经四卡后与 CPU 公式逐位一致。见
  `.cache/rk1828/four-card-projection-preflight-20261210-9yBujY/`、
  `.cache/rk1828/four-card-handoff-20261210-YfJrRg/`。
- 四卡状态对照重置后两次通过 8 行输入。FP16 状态行逻辑 256 字节，分配 512 字节，
  桥核对约定后只复制逻辑行。真实 Qwen4 首层递归输出为紧凑 FP32 NCHW，
  输入为 FP32 NC1HWC2，桥核查双方形状和步幅后按通道组打包并同步输入。
- 四份真实首层图常驻串接，两种精度各跑 2 个连续输入，重置后各两次结果字节一致且全有限。
  只验证宽 8192 的交接、卷积状态和分块递归反馈，未验证整模精度。
  见 `.cache/rk1828/four-card-layer0-replay-20261210-KfskDw/`。
- 后续四卡各放一个不同的前四层，用原始嵌入、PLE、FP32 DeltaNet 状态和 C128 注意力
  处理 9 个真实提示 ID。W8A16/W4A16 在两次重置间逐位复现四层输出，
  第四层隐藏值相对 BF16 CPU 的 L2 为 4.37%/12.39%。9 个 token 的流水耗时
  636–666/606–644 ms，不含加载和文件输出。见 `.cache/rk1828/qwen4-four-card-prefix-20261210-qWObXW/`。

## 原生 C128 生成入口

参数 `PACKAGE.tsv INPUT_IDS.txt LIMIT [REPEATS]`（默认 1 次），保持图常驻，重置请求状态。
原对照两阶段每次调用均处理 1 个 token。
[解析器](../../../framework/models/qwen4/rk1828/package.rs)接受两种制表符分隔的表头，
`specferry-qwen4-c128-v1 PRECISION` 固定 C128，
`specferry-qwen4-v2 PRECISION CAPACITY` 支持 128、512、1024、2048。
精度可选 W4A16、W6A16、W8A16。均须按权重顺序给出 40 个解码行，恰分 4 个连续设备段。
10 张注意力图和两张旋转位置表均须匹配容量。

| 行标记 | 标记后的制表符分隔字段 |
| --- | --- |
| `delta` | 设备 ID、前图目录、后图目录、主机 FP32 状态权重 |
| `attention` | 设备 ID、前图目录、注意力核心目录、后图目录 |
| `ple` | 投影目录、卷积尾图目录、打包的键/查询/卷积缩放系数 |
| `output` | 最终流混合器目录、W6 词表图目录 |

末两项接在解码行后，路径相对清单解析。在 fpga03 固定参考环境用
`tools/deploy/export/rk1828/qwen4_inputs.py` 核验两个源分片，
向 `input-assets/` 导出原 BF16 嵌入、n-gram 元数据及固定 FP16 旋转位置表并记录摘要。
`specferry manage artifacts pack-qwen4 --converted DIR --output NEW --precision w8a16`
在同一主机产物文件系统用硬链接按清单组装
已验证的转换结果，记录每卡权重大小和文件摘要。

运行器把单核解码图分布到卡上 8 核，同层图同核。首版 W4A16 全放核 0，
常驻 11 图后 `MODEL_SETUP` 失败，被拒图单独通过。相同包分至 8 核，
首卡 22 张解码图均成功加载和释放。见 `.cache/rk1828/qwen4-9b-four-card-packages-20261210-LghCU8/`。
双核最终混合器和八核词表投影均从核 0 开始。W8A16/W6A16 的第 9 层与 PLE 同卡时从核 4 开始。
在核 1 与 PLE、另一解码层共驻时 W8A16 后段首 token 即失败。换至核 4 后，
移层输入行逐位相同，前 10 层完成。可确认放置影响结果，SDK 内部限制仍未知。

W8A16 增量 KV 可用 `--prefill-pipeline ROWS` 让四卡以相同 M1 图重叠处理相继提示组。
主机亲和性、时间线和诊断命令见[实现及对照](../experiments/qwen4-pipeline-results.md)。
[早期 W4/W6 对比](../experiments/qwen4-decode-results.md)使用
`--attention-kv ranged --prefill-pipeline 1 --device-rows`，每卡 4 个工作线程和 4 个核组。
[运行器](../../../framework/models/qwen4/rk1828/options.rs)也支持每卡
[5 线程配对调度](../experiments/qwen4-decode-investigation-results.md#复现)。

| 解码精度及容量 | 配对调度附加条件 |
| --- | --- |
| W4 C128 | `--experimental-w4-pairs`、完整调度、4 个 Decode 线程，禁多轮和换图 |
| W4/W6 C512 及以上 | `--quantized-pairs`、完整调度、4 个 Decode 线程，禁多轮 |
| W6/W8 C2048 | 完整 ranged 调度、提前准备注意力、重叠 KV 与 PLE、设备 PLE 历史及[修订放置](../performance/context-pilots.md#qwen4-在-c2048-的新部署) |

适用条件累加。仅 C512 或 C2048 可换图，须匹配 `replacement.tsv`（旧 W8 C512 可省）。
选配置前核实实际部署，解析器不能判断资源够用。

每层投影读残差图已上传的隐藏输入，残差图直读投影注入系数。
注意力核心取投影输出，在更新任何 KV 输入前把结果直接给残差图。
这些连接在同卡同核复用 FP16 行。层间交接、主机递推和 KV 打包仍独立。

每次 `rknn3_run` 传入消费方输入描述符临时副本，生产方保留内存所有权。
桥核对单核放置、形状、步幅与分配容量，复用有方向。
第 0 层逻辑隐藏行与投影输入均为 16 KiB，只有 256 KiB 残差输入分配能满足双方约定。
RKNN3 1.2.0 头文件不保证跨上下文复用，SDK、模型或放置变化后须重新验证具体绑定。

[Decode 后续测试](../experiments/qwen4-decode-followup-results.md)用 W8A16、
`--attention-kv ranged --prefill-pipeline 1 --device-rows` 及每卡 4 或 5 个线程和配套核组。
下列开关须显式启用，“两阶段”指 Prefill 和 Decode。

| 选项 | 阶段 | 行为 |
| --- | --- | --- |
| `--ranged-hidden` | 两阶段 | 把当前 16 KiB 行写入已有 256 KiB DeltaNet 残差区 |
| `--prepare-attention` | Decode | 隐藏行到达前上传当前旋转位置行和掩码 |
| `--overlap-kv` | Decode | 先下传隐藏行再提交 KV，末段等此前全部提交完成 |
| `--overlap-ple` | 两阶段 | 当前 n-gram 投影与第 0 层并发，在门控前汇合 |
| `--device-ple-history` | 两阶段 | 下一位置前交换 PLE 尾图两个专用 FP16 历史缓冲区 |
| `--adjacent-rows` | 两阶段 | 合格同核层对的两个注意力输入直接借用 DeltaNet 输出 |
| `--paired-rows` | 两阶段 | 每卡 5 线程，输入阶段后每对层同核，一行直传下一 DeltaNet 或注意力层 |
| `--delta-threads 2` 或 `4` | Decode | 调用 CPU 线程与平时休眠的辅助线程分头计算，默认 1 线程 |

`--trace-request` 中 `decode_prepare`、`decode_commit` 记录主要行区间外的工作。
三阶段调用数相加，时间可能重叠。重叠 PLE 时 `helper_wait_ns` 是调用阶段等辅助线程的时间，
其并发工作不计入本阶段图与 IO 计数。两项 PLE 开关均拒绝四层诊断和 `--compare-pipeline`。
四层回放常规布局无合格相邻层对。PLE 交换、CPU 线程组和输出预留须用配套桥构建生成器。

[配对放置](../experiments/qwen4-decode-investigation-results.md#跨层借用行)
把 `--adjacent-rows` 换为 `--paired-rows`，设备直连从 4 条增至 19 条。
9 个 DeltaNet 生产方各预留 256 KiB 残差绑定空间，行形状仍为 16 KiB。
首线程仍在所管两层间执行 PLE 门控。

完整 W8A16 流水线用 `--prefill-pipeline 1` 时，可用 `--workers-per-card` 按卡切分连续层。
2 线程各 5 层 4 核，4 线程分别 2、3、3、2 层各 2 核，5 线程各 2 层。
PLE 固定核 1，第 9 层固定核 4，最后提示行到达末线程后运行输出头。
三种划分的层到卡映射、图集与精度相同。

[放置模块](../../../framework/models/qwen4/rk1828/placement.rs)按线程数分核组，映射层到核，
把卡上层段切为阶段。放置对照可用单线程 `--core-groups 2` 或双线程 `--core-groups 4`。
普通划分保持每核解码层数，只有双组还保持每核各类层数量。配对布局会改变每核层数。

线程全程拥有图句柄和状态。每卡锁允许多行并发，阻止其他线程处理行时释放图。
流水交接在锁外，提前执行 PLE 的线程独占图且不取锁。首次核集重叠时图执行失败。
互斥放置仅适用于本 40 层、每卡 10 层的包。

板端两包通过 SHA-256 部署校验，各卡连续 10 层。W4A16 四卡编译权重文件合计分别为
1.30、1.26、1.26、1.70 GB，W8A16 为 2.33、2.28、2.29、2.72 GB。设备分配峰值须另测。

## 四卡晚餐邀请请求

两包共用晚餐提示和 W6A16 词表头。Prefill、Decode 均逐 token，主机 FP32 更新 DeltaNet，
加载和状态重置不计入请求。各两次重置后生成的 16 个 ID 相同。W8A16 全匹配 BF16，
W4A16 前 10 个匹配，第 11 个为 1049，参考为 26760。

| 精度 | 输入/输出 | 准备 | TTFT | 输出速度 | 首 token 后 Decode | 匹配 BF16 前缀 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 96 / 16 | 186.89 s | 72.12–73.21 s | 0.189–0.190 tok/s | 1.26–1.32 tok/s | 16 / 16 |
| W4A16 | 96 / 16 | 148.47 s | 68.68–69.61 s | 0.199–0.201 tok/s | 1.37–1.40 tok/s | 10 / 16 |

见 `.cache/rk1828/qwen4-9b-four-card-packages-20261210-LghCU8/` 下的
`w8a16-dinner96-layer9-relocated.log`、`w4a16-dinner96-final-placement.log`
和 `dinner96-comparison.json`。

### W8A16 分阶段测量

同一四卡常驻包按关、开、关剖析运行 96/16 请求，3 次 ID 均匹配参考。
开启后请求墙钟时间比两次对照均值高 0.39%。在内存累加应用同步阶段计时，排除初始化和日志。

| 阶段 | 首 token 前 | 其后每 token 均值 |
| --- | ---: | ---: |
| 显式张量复制与 SDK 同步 | 36.61 s | 396.4 ms |
| 同步图调用及等待完成 | 22.30 s | 237.7 ms |
| 主机 FP32 DeltaNet 更新及精度转换 | 12.88 s | 151.4 ms |
| 其他主机工作 | 0.21 s | 6.9 ms |

后续每 token 调图 94 次，其中 40 个解码残差/MoE 图共 122.9 ms，
词表矩阵投影 2.4 ms，logits 回读及贪心选择另计。
每步显式逻辑张量 27.2 MB 中，10 个注意力层固定 C128 历史与当前 KV 占 23.4 MB。
不含 PLE 状态反馈和设备内部流量。同步 SDK 调用含派发和等待，无法拆出单个设备算子。

见 `.cache/rk1828/qwen4-profile-20261210-UyVjIB/summary.json`。
[Qwen3.5-0.8B 对照](../performance/qwen.md#八核-llm-session-对照)
的模型、放置及分图不同，不能证明 Qwen4 Session 有优势。

### W8A16 注意力 KV 增量同步

`ranged` 在原 C128 图上用 RKNN3 范围同步。每层一次上传初始化历史 K/V 输入。
普通步骤从当前 K、V 各读该 token 的两个 FP16 头，每张量打包一条历史数据并更新卡上两个范围。
最后位置只产出注意力结果，不再追加历史。`full` 对照仍传整张量。

每份稠密 NCHW 输出的临时槽 127 含两个 512 字节行，字节偏移 65,024 和 130,560。
下次 NC1HWC2 输入在 `occupied * 8192` 处需 8,192 字节，每组 16 通道只填前两个。
主机重排新行，历史留卡。读完全部输出再更新任何输入，更新不完整时须重置后才能继续。

第 3 层放在 `0003:31:00.0`，3 张图均从核 0 开始。W8 对照和范围模式在
96 位置前缀后连续两步逐位一致，含稠密当前 K/V、打包后下一步历史 K/V 和掩码。
C128 最后合法位置和清空缓存后也一致。各从空缓存热回放 5 次，每次 8 个层输出均匹配存档 W8。

| 每层每步 | 全量（full） | 增量（ranged） |
| --- | ---: | ---: |
| 整层未剖析中位数（各 5 轮，每轮 8 步） | 24.37–25.20 ms | 12.43–14.28 ms |
| K、V 读调用次数与请求字节 | 2 / 262,144 | 4 / 2,048 |
| K、V 写调用次数与请求字节 | 2 / 2,080,768 | 2 / 16,384 |
| KV 平均读耗时 | 2.75 ms | 1.92 ms |
| KV 平均写耗时 | 9.06 ms | 0.81 ms |
| 每轮重置和初始化中位数（层计时外） | 0.28 ms | 9.50–9.51 ms |

传输不含掩码、初始化、快照或设备内流量。剖析中位数较前后未剖析中位数的均值分别为
full +0.3%、ranged +11.1%，层速度只比较未剖析结果。
原始轮次、输出和构建标识在 `.cache/rk1828/qwen4-kv-oKo04H84/`。

同一 W8A16 四卡包及 96/16 晚餐请求按 full → ranged → full，每组重置后跑 2 次。
ranged 覆盖全部 10 个全注意力层。6 次请求的 16 个 ID 均匹配固定 BF16。

| 请求指标 | 全量（4 次） | 增量（2 次） |
| --- | ---: | ---: |
| TTFT | 70.98–71.65 s | 62.95–64.37 s |
| 生成墙钟时间 | 82.33–83.01 s | 72.85–74.77 s |
| 实际输出速度 | 0.193–0.194 tok/s | 0.214–0.220 tok/s |
| 首 token 后 Decode | 1.26–1.33 tok/s | 1.44–1.52 tok/s |
| 重置（含 KV 初始化） | 12.7–13.3 ms | 92.4–104.3 ms |

生成器对比 `--attention-kv ranged` 和 `full`，首 token 后速度中位数增 12.5%，
含重置的生成墙钟时间中位数降 10.9%。三组准备 184.9–185.6 s，不计入请求。
仅适用于固定晚餐请求和上述分层回放。逐次见 `.cache/rk1828/qwen4-kv-oKo04H84/summary.json`。

#### 回放第 3 层

`specferry_rk1828_attention` 在 `0003:31:00.0` 分别用 `--attention-kv full` 和
`--attention-kv ranged`，各用独立输出目录。`--profile-kv` 仅作独立诊断。

| 输入（相对 `.cache/rk1828/`） | 用途 |
| --- | --- |
| `qwen4-9b-four-card-packages-20261210-LghCU8/w8a16/layer-03` | `pre`、`core`、`post` 图 |
| `qwen4-rust-attention-20261210-uQnDWA/fixture` | `core` 配 96 位置前缀，逐字节对照全部输出 |
| `qwen4-9b-reference-20261210-UrfECI/attention-composition/board-inputs/chain-fixture` | `chain` 从空 KV 运行 3 图，对照 `output.f16` 和整层耗时 |

### W8A16 的八行 DeltaNet Prefill

第 0 层回放取固定 96 token 晚餐提示的前 17 个嵌入。每轮计时含前 16 行整层执行、
FP32 递推、复制和同步。另用 1 行 M1 验证切回单 token。
PCIe `0003:31:00.0` 核 0 预热 1 轮，实测 8 轮，M1 对照与原 Rust 运行器逐字节一致。

| 变体 | 16 个输入位置耗时中位数 | 16 个隐藏行中最大相对 L2 |
| --- | ---: | ---: |
| 前后 M1 对照 | 258.46–263.60 ms | 0 |
| M8 投影与 M8 后段 | 68.39 ms | 5.408% |
| M8 投影与 M1 后段 | 186.87 ms | 5.408% |
| M8 投影、独立 M1 注入门和 M8 后段 | 116.51 ms | 0.073% |
| M8 投影、独立 M1 注入门和 M1 后段 | 203.97 ms | 0 |

原 M8 与 M1 的递归投影字节和 FP32 状态相同，4 个残差注入系数有异。
若干在 M1 饱和至 0 的门值在 M8 约为 0.0001068。
将记录的 M1 系数传给 M8 后段，最大隐藏行误差由 5.408% 降至 0.073%。
板上独立 M1 门复现了这些系数。配原 M1 后段时，各隐藏行、第 8、16 位置卷积和递归状态
及后续 M1 行均逐位一致。M8 后段残差位于 FP32 递推之外。

仅扩展投影的图组采用末行组合。M8 投影和 M1 门给四卡增加约 261/228/261/228 MB 编译权重。
每块按层调度，PLE、10 个全注意力层和 FP32 DeltaNet 更新仍按因果顺序处理位置。
与 M1 共用绝对旋转位置和增量注意力 KV，末尾不足一块及全部 Decode 走原单 token 路径。

fpga03 上 `tools/deploy/export/rk1828/qwen4_delta_prefill.py` 逐层用固定 M1
`pre.onnx` 导出至独立 `BANK/layer-NN`。各层 `pre` 和 `gate` 目录含 `model.rknn`、
`model.weight` 及源文件和产物摘要。原生成器用 `--prefill-m8 BANK --attention-kv ranged`，
两组使用相同已核验基础包。板端证据与转换清单见 `.cache/rk1828/qwen4-prefill-N5xJ0rig/`。

两组均启用增量 KV 时，仅扩展投影虽在单层更快，四卡 96/16 的 TTFT 及 Decode 均变慢（见下表）。
4 次均匹配 16 个 BF16 ID。107/16 请求含 13 个整块和 3 个尾 token。
候选与新 M1 对照的 16 个 ID 全相同，末位均为 3172，BF16 为 2688。

单独后段图组用 `qwen4_delta_prefill.py SOURCE/post.onnx BANK/layer-00 --post` 构建，
在投影选项后加 `--prefill-post-m8 BANK` 选用。全加载时四卡在投影和门之外再增
1.58/1.38/1.58/1.38 GB 后段权重。30 个后段都放原核时，
首卡第 0 层投影在 `MODEL_SETUP` 返回 `ACK_FAIL`。
主机内核未报对应设备或存储故障，SDK 报错未指明具体资源限制。

调整放置后加载 24 个 M8 后段，每卡 6 个。保留 M1 放置，按编译权重大小先将后段放各卡最轻 6 核，
再放投影和门。后段图组可选 `placement.tsv`，每行以制表符分隔层号、投影/门核和后段核，
短横线表示该层用 M1 后段。每卡新增编译权重约 1.41–1.44 GB。
Prefill 仍运行 M1 注入图，Decode 和末尾短块走原 M1。

| 四卡 96/16 | M1 Prefill | M8 投影与 M1 后段 | M8 投影与 24 个 M8 后段 |
| --- | ---: | ---: | ---: |
| TTFT | 62.80–63.16 s | 72.62–72.84 s | 59.93–60.21 s |
| 生成墙钟时间 | 72.99–73.20 s | 83.86–83.93 s | 71.41–71.73 s |
| 实际输出速度 | 0.219 tok/s | 0.191 tok/s | 0.223–0.224 tok/s |
| 首 token 后 Decode | 1.47–1.49 tok/s | 1.33–1.35 tok/s | 1.30–1.31 tok/s |
| 常驻包准备 | 185.87 s | 258.81 s | 311.08 s |
| 两次请求各匹配 BF16 贪心 ID | 16/16 | 16/16 | 16/16 |

24 后段方案 TTFT 中位数降 4.6%，生成墙钟时间降 2.1%，首 token 后 Decode 速度中位数也降 12.0%，
准备多 125 s。尚未定位 Decode 变慢的原因，默认保留 M1，分块路径用于复现对比。

两次 96/16 后，同一常驻进程重置并运行 107/16（13 整块加 3 个尾 token）。
24 后段与 M1 对照的 TTFT 分别为 66.93/71.42 s，生成墙钟时间 78.30/81.58 s，
首 token 后 1.32/1.48 tok/s。16 个 ID 相同，前 15 个匹配 BF16，末位偏差同上。
各请求见 `.cache/rk1828/qwen4-prefill-N5xJ0rig/summary.json`。

### 常驻对照与共享形状 Prefill 探测

M1 → M8 → M1 对照在同一进程常驻原图、30 张 M8 投影、30 张 M1 门和 24 张 M8 后段图。
各次 96/16 请求只切换分块 Prefill，均用增量 KV，16 个贪心 ID 全匹配。

| 同组常驻图的 Prefill 调度 | TTFT | 生成墙钟时间 | 首 token 后 Decode |
| --- | ---: | ---: | ---: |
| M1（前） | 75.51 s | 87.39 s | 1.263 tok/s |
| M8 | 62.46 s | 74.50 s | 1.246 tok/s |
| M1（后） | 75.06 s | 86.93 s | 1.264 tok/s |

该配置准备 325.53 s，M8 缩短 TTFT 约 17%。常驻 M1 对照的 Decode 已比旧纯 M1 包慢。
对照可分离阶段切换影响，跨进程常驻包差异的原因仍未知。

第 0 层 M1/M8 动态形状后段共用一份 196,905,472 字节权重，接近静态 M1。
RK1828 公开接口能选择两种形状。重新上传输入时 M8 相对静态 M8 的 L2 为 0.0159%，
M1 每轮均含非有限值。对调编译形状声明顺序，模型文件逐字节相同。
新上下文只跑 M1，5 次均有 545/8,192 个非有限值，静态 M1 对照全有限。共享形状后段仅供诊断。

将 M8 投影门 sigmoid 按符号分支改写为指数运算后，第 0 层样例的注入系数差异
不超过 1 处的一个 FP16 间隔（最大绝对差 0.00097656）。投影字节及 FP32 递归和卷积状态仍匹配 M1，
残差/MoE 隐藏异常仍达相对 L2 5.415%。仅验证单层两块和一次 M1 续算。

另一次四卡诊断仍常驻 30 个投影、30 个 M1 门和 24 个 M8 后段，两次均直接取原 M8 投影的
8 行门值，跳过逐 token M1 门。96/16 的 TTFT 为 48.24–48.68 s，前述原门常驻实验为 62.46 s。
两次 ID 相同，但仅前 9 个匹配已验路径，第 10 个为 0，原为 13。已验分块路径保留逐 token 门。
候选程序与逐请求数据见 `.cache/rk1828/qwen4-prefill-history-0eqPRB5c/`。

### 四卡 W8A16 历史复用

原生生成器支持单进程多轮输入。每行提供接在上轮生成 ID 后的原始 token ID，
调用方按模板提供对话分隔符。`--conversation retain` 精确复用前缀，`replay` 清空后重算全部提示，
`compare` 在同一常驻图上各跑一次，两序列生成 ID 不同时拒绝。
每个序列先重置，超容量请求拒绝。

已提交位置保留注意力 KV、FP32 DeltaNet 状态、卷积历史、PLE 状态及输入 n-gram 历史。
仍须在原绝对位置消费上轮最后一次预测。执行失败后无可续用前缀。

同一进程用 M1 Prefill 和增量 KV，重放与复用各跑一个序列，每轮生成相同的 8 个 ID。
首轮 39 个 token，次轮 69 个，其中 46 个已提交，复用只处理 23 个位置（含上轮最后预测）。
次轮 TTFT 由 46.09 降至 15.64 s，生成墙钟时间由 50.96 降至 20.25 s。
限长输出用于逐 token 核验历史路径。原始输入和日志见 `.cache/rk1828/qwen4-prefill-history-0eqPRB5c/`。

## Rust 投影运行器

可选[投影目标](#板端构建)参数为 `DEVICE MODEL_DIR SAMPLES.bin OUTPUTS.bin`。
模型目录含存档 FP16 门投影的 `model.rknn` 和 `model.weight`。
输入为 16 行紧凑 FP16，宽 1024。预绑 `hidden` 输入与 `gate` 输出，预热收集全部 16 行，
再计时收集 8 轮。只计同步图执行，排除主机缓冲复制和显式同步。RKNN3 图接口只提供单次同步运行调用。

fpga02 重建图、权重和输入样例，哈希与原存档一致。RK1828 `0001:11:00.0` 上用
Rust 发布版和存档 C++ 各跑 3 个进程，每个进程的 16 行输出均逐位匹配存档硬件结果。
每进程计时 128 次调用，各 24 轮调用均值的中位数为 Rust 725.7、C++ 721.6 µs/次，
范围分别为 683.4–909.9 和 674.2–790.3 µs/次。同步测量无法单独得出 FFI 开销。
见 `.cache/rk1828/rust-projection-20261210-1iIiIn/`，
原对照见 `.cache/rk1828/qwen3.5-0.8b/linear-bitwidth-z4XxDXDV/`。
