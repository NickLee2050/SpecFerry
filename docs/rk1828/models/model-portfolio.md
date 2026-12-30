# 六个模型的 SpecFerry 与 RKNN3 Session 对比

六个文本模型均有纯 SpecFerry 生成记录，四个有三种精度的纯 Session 对照。
Gemma4-14B-A4B 四卡 W6 通过七条输入及一次重置重答，最长 1025。Qwen4 尚无纯 Session 整模结果。
分开统计执行、任务正确率和内部状态一致性。

先查[当前部署](#各模型的优化进展)与[待查问题](#跨模型生成进展)。
计时见[同输入对比](../performance/context-scaling.md#跨模型-prefill)，
复现见[权重来源](#权重与来源)、[部署历史](deployment-history.md)和
[发布基线](#12-月-21-日发布版)。

## 覆盖情况

### 各模型的优化进展

**12 月 27 日，RKNN3 1.2.0。** W4/W6/W8 指解码权重位宽，激活均为 A16，C 是编译容量。
生成包含输出头与 Decode。诊断部署可能跑完全部请求仍未通过张量或回答检查。
见[计时与限制](../performance/context-scaling.md#跨模型-prefill)。

| 模型 | SpecFerry 生成 | 本地 Session 生成 | 主要限制 |
| --- | --- | --- | --- |
| Qwen3.5-0.8B | C2048 M64，L8 串行，W4/W6/W8 | C2048 W4/W6/W8 | [重写注意力后 W6](whole-model-coverage.md#一次执行内把当前行与历史分开)两条状态检查通过，三条生成仅一条答对 |
| Qwen3.5-9B | C2048 M128 W4/W6/W8 和 M32 W6 | C2048 W4/W6/W8，双卡 | M128 W4、合并门后的 W6 有[四卡流水](../performance/context-scaling.md#四卡连续层流水)实测。W8 仍为旧部署 |
| Qwen4-9B-A3B | [C2048 M1、紧凑 KV 与成对合并](../performance/context-scaling.md#c2048-下-qwen4-的紧凑-kv-与相邻层合图)，W4/W6/W8 | 无完整纯 Session | 三精度均有短状态对照。用 SpecFerry 跑 L0 和 PLE 属[混合路径，已停用](whole-model-coverage.md#qwen4-混合-session-卸载故障与停用限制) |
| Gemma4-E4B | C2048 M128，写层与独立读层，W4/W6/W8 | C2048 W4/W6 单卡，W8 双卡 | [新 W6](whole-model-coverage.md#gemma4-e4b-的归一化和注意力)与配套 M1 逐位一致，旧 M1 不同，W4/W8 未重验 |
| Gemma4-12B | 共享 M128/M1，C2048 W4/W6、C1024 W8 | C2048 W4/W6/W8，三卡 | 旧 W6 双卡放置仍超内存 |
| Gemma4-14B-A4B | C512 W6，CPU 路由、4D Softmax、常驻 M128/M1 | C2048 W6，四段，M128/M1 | [路由修正与验证](whole-model-coverage.md#gemma4-14b-a4b-数值边界) |

Qwen3.5 逐行运行器在首请求前打开两组图。0.8B 的 6 个、9B 的 8 个注意力层在两种宽度下
均将历史与输入端口分组。注意力调用次数 = 层数 ×（宽块数 + M1 提示行数 + Decode 行数）。
两种图实际都执行才算切宽。两图常驻不能证明权重共享。Gemma4-12B 另用多形状模型，
权重仅分配一次。见[精度及长输出对比](../performance/context-scaling.md#权重精度与生成前缀)。

### 跨模型生成进展

**12 月 27 日。** [七种历史请求](whole-model-coverage.md#负载矩阵)按模型、后端、
解码精度各计一次。每个请求取一个真实部署，用指定上限，允许提前 EOS。
下表冻结在本次修复前，含诊断，排除混合 Session 回放。列出当时的待查问题，不能代表
修复后的验证数。新部署按[状态、ID 与回答](whole-model-coverage.md#验收记录)单列，
不把不同负载补入旧表。见[实现和例外](#各模型的优化进展)。

| 模型 | SpecFerry W4 / W6 / W8 | 纯 Session W4 / W6 / W8 | 待查问题 |
| --- | --- | --- | --- |
| Qwen3.5-0.8B | 7 / 7 / 7 | 7 / 7 / 7 | M64 的卷积和 KV 差异 |
| Qwen3.5-9B | 7 / 7 / 7 | 7 / 7 / 7 | M32 W6 短测未覆盖完整上限 |
| Qwen4-9B-A3B | 7 / 7 / 7 | 0 / 0 / 0 | 首段精度，另有混合路径卸载停机限制 |
| Gemma4-E4B | 7 / 7 / 7 | 7 / 7 / 7 | 多行路径 KV 差异 |
| Gemma4-12B | 7 / 7 / 5 | 7 / 7 / 7 | SpecFerry W8 缺 1,025 和 1,920 输入 |
| Gemma4-14B-A4B | 7 / 7 / 5 | 0 / 1 / 0 | W8 同样受容量限制。旧 W6 Session 输出重复，新包另列 |

W4/W6 的 168 项从 112 增至 141，新增 29 项（SpecFerry 1，纯 Session 28）。
已执行的 141 项中，17 项仅诊断、10 项缺参考检查，余下 114 项有既往验收或 ID 一致且无已知数值警告，
其中仅 89 项还通过确定性任务检查。长回答另评分。W8 执行 66/84。
即使新部署状态不一致，旧版已验路径仍可计入历史覆盖。

历史共**执行 207/252 项**（含诊断）。45 个缺项中，Qwen4 Session 占 21，
Gemma4-14B-A4B Session 占 20，两个较大 Gemma 的 SpecFerry W8 容量限制占 4。
重复已有请求无法补齐。

本地研究用 1,010 个新请求和 265 个历史请求。一个请求可覆盖多个功能。
功能、部署类别、负载的 2,536 种实测组合中，1,470 种在输入台账无先例。
见 `.cache/reports/portfolio-1226-2335/` 下 `coverage-detail.csv`、`primary.csv`、
`measurements.csv` 及[上下文计时对比](../performance/context-scaling.md#跨模型-prefill)。

## 研究问题与范围

RK3588 主机配至多四张 RK1828，测单个自回归文本请求。统一排除可选预测头，注明常驻多模态组件。
原生部署与资源匹配对比分报。SpecFerry 增益须比较同精度 SpecFerry 对照。
依[测量规则](../deployment/inference-roadmap.md#测量规则)，
混合后端请求不得计入覆盖、估速或排名。

## 权重与来源

| 权重 | 特征 | 原生来源或证据 |
| --- | --- | --- |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | 单卡递推对照 | [本地转换](../performance/qwen.md#单卡-rk1828-每组-32-个整数权重) |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | 更大规模的稠密递推 | [RKNNAI](https://huggingface.co/RKNNAI/RK1828-VLM-Qwen3.5-9B), [Firefly 页面](https://huggingface.co/t-firefly/qwen3.5-9b-rknn3-rk1828) |
| [Qwen4-9B-A3B](https://huggingface.co/Theunixroot/Qwen4-9B-A3B) | 四路残差、逐层嵌入（PLE）与路由专家 | [片段及停用记录](../experiments/qwen4-decode-investigation-results.md#官方-llm-session) |
| [Gemma4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | PLE 与跨层 KV 读取 | [Firefly](https://huggingface.co/t-firefly/gemma4-e4b-rknn3-rk1828/tree/main), [Rockchip 示例](https://github.com/airockchip/rknn3-model-zoo/tree/main/examples/gemma4) |
| [Gemma4-12B-it](https://huggingface.co/google/gemma-4-12B-it) | 48 个独立持有 KV 的稠密层 | [Firefly](https://huggingface.co/t-firefly/gemma4-12b-rknn3-rk1828) |
| [Gemma4-14B-A4B](https://huggingface.co/blascotobasco/Gemma-4-14B-A4B-Heretic-v2/tree/main/final) | 社区 26B 衍生版，64 专家选 8 | 未核实到匹配包 |

跨权重差异不能隔离递推或混合专家（MoE）的影响，因果判断须在模型内做对照。

### 已停用模型

2026-12-18 停用 RK1828 [OPT-350M](../../archive/rk1828-opt-comparison.md) 路径、
Gemma4-8B-A4B 和 [Qwen4-5B-Dense](https://huggingface.co/North-ML1/Qwen4-5B-Dense)。
后两者即使 BF16 也未通过质量检查。板测用 W4A16，Qwen4 配 W6 头，均无完整 W6A16/W8A16 板测。
保留 [Qwen](deployment-history.md#四卡生成对照) 和
[Gemma](deployment-history.md#gemma4-文本生成) 历史测量。
来源与部署元数据见 `.cache/rk1828/retired-records-20261218/{q5,h4}`，
原始运行见 `portfolio-IXnbnS6P/{bringup,gemma-text}/results`。

同日停用 [Qwen3.5-9B-A2.6B](https://huggingface.co/Takenoko12345678/Sharpen-Qwen-3.5-9B-A2.6B-Preview)。
[四卡 W4A16](deployment-history.md#四卡生成对照) 验证了可变专家宽度和路由器尺寸。
未测 W6、W8、多行 Prefill 和 Session。来源、折叠检查、部署清单及放置见
`.cache/rk1828/retired-records-20261218/sh`。原输入 ID、输出、释放记录和计时见
`portfolio-IXnbnS6P/bringup/{scratch/sh*.ids,results/sh-*}`。

据模型卡，Qwen4-5B-Dense 将 Qwen4-35B-A3B 每层路由专家从 256 剪至 16，
缩小 n-gram 表并做 29 步修复微调。16 个专家与共享分支全激活，集合虽固定，
门仍按 softmax 加权输出。报告吞吐时须标出
[BF16 质量失败](deployment-history.md#四卡生成对照)，保留原回答供诊断。

### 其他对比限制

Gemma4-E4B 含嵌入共 8B、有效参数 4.5B，不能按路由专家数解释，须报告实际常驻字节。
C512 未触及 Qwen4 的 2048 token 选择预算，也无法展示 Gemma 512 token 局部窗口的稳定淘汰。

## 两类对比

**原生部署。** 按现有包预期的运行库、卡数、上下文、量化和缓存先测，运行前确认安装版支持。
RKNNAI Qwen3.5-9B 页面标 v1.1.0、双卡、W4A16、INT4 KV、57,344 位置。
Firefly 提供打包部署。仅有包说明或服务响应不能证明直接测得 Session。
须测 `rknn3_session_run` 请求和首 token 回调，或核验等效 SDK 计时。服务端结果另标。
包不支持所需输入或策略时尝试受支持的本地转换。不得为基准测试更换驱动、固件或已装运行库。

**同条件对比。** 固定权重版本、文本模板、ID、生成策略、上下文、卡数、解码及头精度、
组大小和 KV 类型。按问题选[精度及请求长度](../performance/benchmark-turnaround.md#选择测试层级)。
仅比较解码器须固定头精度并核验实际导出类型。尽量记录核掩码、主机工作和图数。
头、上下文、KV、放置有异或量化未知时标为配置对比。
不得用无关原生计时相除声称框架加速。可另比各后端最佳独立部署，禁止以闲置图凑齐图数。

## 稠密文本适配器

[层导出器](../../../tools/deploy/export/rk1828/dense.py)与
[输入输出导出器](../../../tools/deploy/export/rk1828/dense_io.py)用静态单 token 图作 M1 对照。
[Rust 模型](../../../framework/models/text/rk1828/model.rs)用预放置图及调用方贪心策略，
按需读 BF16 嵌入行。放置和设备访问由板端控制器管理。

- **Qwen3.5-9B** 共 32 层，每 3 个递推层接 1 个全注意力层。
  16 个键头、32 个值头、4 个卷积抽头可复用 Qwen4 主机内核。
  Qwen3.5 输出门用 SiLU，Qwen4 保留默认 sigmoid。
  FP32 更新前为投影图，后为残差加前馈图。
- **Gemma4-E4B** 共 42 层。将 token 专属的逐层嵌入与缩放文本嵌入的归一化投影相合。
  前 24 层持有 KV，后 18 层按局部/全局注意力读第 22/23 层当前前缀，不得推进写层。
  C128 未测到 512 token 局部窗口淘汰。

[离线回放](../../../tools/reference/rk1828_dense.py)在同一选层上对比逐次 M1 和
Transformers 因果全前缀调用，按适用性检查卷积、递归状态、KV 和隐藏输出。
初始样例取公开权重字节区间与算术提示，仅供诊断，部署前须从完整已核验权重重建。
首批 W4A16 编译用组长 32、单核 C128。数值对比用**量化前 FP32 ONNX 图**和 C++ 递推。

| 选层（从 0 起） | 输入行数 | 最后选层隐藏值相对 L2 |
| --- | ---: | ---: |
| Qwen3.5-9B 0–3 | 26 | 4.27e-7 |
| Gemma4-E4B 0, 5, 22, 23, 24, 29 | 23 | 3.10e-6 |

各编译 11 张图。Qwen 有 6 张递推前后图、1 张注意力图和 4 个词表切片。
Gemma 有 6 张注意力图、1 张逐层输入图和 4 个词表切片，跳层验证两对读写层。
词表均按连续范围四分，各片含原最终归一化，Gemma 另含 logits 软上限。
各用一个固定合成输入，Qwen 248320 和 Gemma 262144 个 logits 合并后的贪心 ID
均复现未切分结果。未证明 W4 输出质量、完整生成或设备计时。

## 共享优化设计

适配器约定相同就共用实现，仅容量、精度或放置不同无需复制运行器。
[文本配置](../../../framework/models/text/rk1828/profile.rs)校验 Gemma 和 Qwen3.5-9B
的模型、容量、精度及调度。[提示规划器](../../../framework/inference/prefill.rs)记录首次真实
M1 位置，即使在 Decode 前切换也只刷新一次历史。
[放置工具](../../../cli/workflow/placement.rs)按实际卡和核计入编译器所报内存。
用 `specferry analyze compilation --location DIR --fields job,graph_budget_bytes`
查看单图预算。工具读取指定目录或各直接子目录的 `model_report.html`（也可在
`tmp/` 下）与 `model.weight`。普通静态单核图按权重、工作区、两份逐端口按
4096 字节向上取整的 IO 和 256 KiB 额外开销估计。固定 KV 复用由打包时单独核验，
该估计不能替代板端可用内存检查。

| 共用机制 | 适配器提供 | 验证重点 |
| --- | --- | --- |
| [导出工具](../../../tools/deploy/export/rk1828/common)和图预算 | 解码/头精度、量化组、张量形状、有效宽度和核约束 | 加载前对照编译计划与声明布局 |
| [运行时](../../../framework/devices/rk1828/runtime)和[图绑定](../../../framework/devices/rk1828/graph.rs) | 端口名、KV 读写映射、位置规则、递归状态和门 | 每次切图初始化一次，仅更新有效位置，检查重置 |
| [逐行执行](../../../framework/models/text/rk1828/model/gemma.rs)和调度 | 可用行数、因果掩码、填充规则和阶段依赖 | 对比填充与短尾、实时状态、首次 Decode 和请求墙钟时间 |
| 生成、评分及报告 | 嵌入、PLE、路由、输出变换、原生模板和终止 ID | 固定历史贪心 ID、自由回答、EOS 或上限、内存和两种速率 |

运行时可跟踪哪张图持有当前历史。E4B 读层消费当前行而不推进写层，12B 各层追加自身行，
DeltaNet 还须仅为有效行提交卷积和递归状态。调度器无法从张量大小推知这些约定。

每次部署记录模型版本、精度组合、容量、图宽和层、端口布局、KV 策略、放置、调度和运行器版本。
报告请求及实际启用的选项，说明不支持的组合及原因。区分实现、编译、回放、整模生成、质量检查
和独立实测增益。每精度保留简单参考，在相同 ID 上逐项改动，再测影响常驻或交接的组合。
保留数值异常导致的停用限制及原始失败证据。

## 精度选择

### 短答对照

12 月 21 日板端复核前已于 20 日用[样例](../../../tests/fixtures/rk1828/precision-screen.json)
生成 CPU BF16 参考。事实、算术、格式、不可回答问题、逻辑各 3 个筛选题和 1 个留出题。
5 个留出题禁用于调优。各用模型自带文本分词器、单轮用户输入、显式贪心、原生终止和 16 token 上限。
仅 EOS 结束且去首尾空白后文本完全一致才得分。Gemma 仅当前 4 个 ID 恰为
`100 45518 107 101` 时去掉空通道前缀，否则隐藏特殊 token 解码会在正确回答前残留 `thought`。
比较 token 时保留前缀。

| BF16 模型 | 严格正确 / 20 | 留出正确 / 5 | 触及上限 |
|---|---:|---:|---:|
| Qwen3.5-0.8B | 12 | 3 | 1 |
| Qwen3.5-9B | 19 | 4 | 0 |
| Qwen4-9B-A3B | 8 | 3 | 4 |
| Gemma4-E4B | 19 | 4 | 0 |
| Gemma4-12B | 20 | 5 | 0 |
| Gemma4-14B-A4B | 5 | 1 | 7 |

格式、长度和内容错误须分看。Qwen4 给逗号分隔数对多加空格，午间温度题开始长篇解释，
票数题把 37 答成 31。评 W6/W8 时应区分。样例只测简答指令遵从，
不能据此排名通用能力或判断量化损失。
ID、原回答和终止原因见 `.cache/rk1828/baseline-1220-1012/evidence/ref`。
Qwen4 在 fpga02 用原分词器，其余参考在 fpga03。

**Qwen3.5-0.8B，C2048 双核打包解码器，主机交接。**
W6、W8 均答对 12/20（含留出 3/5），各截断 1 次，与 BF16 逐 token 一致分别为 18、20 题。
严格失败的 8 题相同，答案却有区别。W8 与 BF16 把 `3,8,12` 写成 `3, 8, 12`，
W6 给 `1, 3, 8`，丢失 12。票数题 W6 答 35，W8、BF16 答 11，均未答对 37。
保留 W8 对照，完全匹配 BF16 仍可能答错。见 `evidence/ref/summary` 和
[长生成筛选](../performance/context-pilots.md#打包解码器验证与容量)。

### 解码质量筛选

12 月 21 日复核板端 360 份回答，表内顺序 W4 / W6 / W8。
按 CPU [同一规则](#短答对照)评严格正确（指定文本及 EOS）。
BF16 一致须全部生成 ID（含模板 token）相同。

| 模型 | C | 严格正确 / 20 | 留出正确 / 5 | BF16 ID 一致 / 20 | 触及上限 / 20 |
|---|---:|---|---|---|---|
| Qwen3.5-0.8B | 2048 | 9 / 12 / 12 | 3 / 3 / 3 | 11 / 18 / 20 | 3 / 1 / 1 |
| Qwen3.5-9B | 2048 | 19 / 19 / 19 | 4 / 4 / 4 | 19 / 20 / 20 | 0 / 0 / 0 |
| Qwen4-9B-A3B | 512 | 5 / 8 / 6 | 1 / 2 / 3 | 9 / 15 / 15 | 5 / 4 / 5 |
| Gemma4-E4B | 2048 | 19 / 19 / 19 | 4 / 4 / 4 | 20 / 20 / 20 | 0 / 0 / 0 |
| Gemma4-12B | 512 | 20 / 20 / 20 | 5 / 5 / 5 | 20 / 20 / 20 | 0 / 0 / 0 |
| Gemma4-14B-A4B | 512 | 2 / 5 / 5 | 0 / 2 / 1 | 1 / 3 / 4 | 11 / 8 / 6 |

稠密 9B、E4B、12B 的 W6 与 W8 文本一致，0.8B、Qwen4、14B 分别有 2/20、8/20、14/20 题不同。
保留 W8 对照。Qwen4 W6 总分较高，却在所有者题答 UNKNOWN 后继续，W8 正确停止。
14B W6 给 LAB-4B 套 JSON，W8 按要求只给文本。0.8B W4 房间题含 A312 但附加说明与标记。
14B 的 BF16 也只对 5/20。共性失败、格式和截断须与精度特有错误分开。

证据均在 `.cache/rk1828/` 下。`feature-1414/dispatch/evidence/replies.jsonl` 含 300 份解码回答，
该实验的 `answers.tsv` 有 20 条 W4 0.8B 记录，另 40 条 W6/W8 0.8B 在
`baseline-1220-1012/evidence/ref/q08-w{6,8}.jsonl`。
缺失的 W4 文本在 fpga03 用原分词器解码。按组别与样例离线合并至
`release-review-BGvIiw/quality.jsonl`，未重跑质量题。

### 采用标准

常规试验优先用已验证的 W6。决定部署时在相同提示、模板、贪心策略和原生终止条件下，
将 W6、W8 全部 20 题与 BF16 对照。报告胜、平、负、共同失败和留出得分，
检查循环、截断、格式和关键指令错误。W6 候选最多错失 1 道 W8 答对的题，
不得错失关键题或引入不稳定，须实测省内存且 W8 无可重复的延迟优势。
保留 W8 对照。短答不能验证长文生成。

W4 独立决策。记录实际解码、头和 KV 精度。区分内核变快与权重变小带来的常驻方式变化。

## 负载和证据

[九个 C512 提示](../performance/context-pilots.md#负载)改变三项任务长度，
[七种发布输入](whole-model-coverage.md#负载矩阵)测覆盖，均不能替代上述 20 题。
[新测试](../performance/benchmark-turnaround.md#选择测试层级)同权重固定 ID，
跨系列按原生模板渲染。报告实际 EOS 或上限、首个不同 ID、答文、任务得分和状态检查。
续写误差另用固定历史回放。保留失败及停用部署。

## 安全与证据保留

按[存储规则](../deployment/storage.md)及[上板恢复](../deployment/inference-roadmap.md#再次上板前)执行。
保留 [Qwen4 停机限制](whole-model-coverage.md#qwen4-9b-a3b-session)和全部失败部署记录。
新离线任务用 fpga03。

## 历史基线

### 12 月 21 日发布版

**2026-12-21，RKNN3 1.2.0。** 长度、上限和重复次数见
[请求台账](../performance/context-scaling.md#发布覆盖范围)。
各精度列表示整模跑通且首 token 后至少又生成 1 个，不保证答题质量、配置相同或最新运行器支持。
W 为适用解码权重位宽，激活 A16，C 为编译容量，M 为每次调用行数。横线表示无完整记录。

| 模型 | SpecFerry W4 | W6 | W8 | 直接 Session 生成 | 条件与限制 |
| --- | --- | --- | --- | --- | --- |
| [Qwen3.5-0.8B](../performance/context-pilots.md#打包解码器验证与容量) | C128、C512、C2048 | C128、C512、C2048 | C128、C512、C2048 | 本地 W4/6/8 C512、W6 C2048 筛选 | W4 改写仅诊断，W8 C512 常规运行器已验证，C2048 仅筛选 |
| [Qwen3.5-9B](deployment-history.md#qwen35-9b-文本生成) | C128、C512、C2048 | C512、C2048 | C512、C2048 | RKNNAI W4 双卡 C57344 | C512 分组 M1，三精度 C2048 流水线均测至 1920 输入 |
| [Qwen4-9B-A3B](../performance/context-pilots.md#qwen4-原图上的层配对调度) | C128、C512、C2048 | C128、C512、C1024、C2048 | C128、C512、C2048 | — | [W6/W8 新放置](../performance/context-pilots.md#qwen4-在-c2048-的新部署)测至 1920。紧凑 KV 及层合并仅 C512。[Session 停用](whole-model-coverage.md#qwen4-9b-a3b-session) |
| [Gemma4-E4B](deployment-history.md#gemma4-文本生成) | C128、C512、C1024、C2048 | C512、C1024、C2048 | C512、C1024、C2048 | Firefly W4 单卡 C16384 | 三精度均有 [M128 至 C1024](../performance/context-scaling.md#gemma-的宽度容量和部署) 和 [C2048 M1](../performance/context-pilots.md#e4b-近容量检索) |
| [Gemma4-12B](deployment-history.md#gemma4-12b-常驻生成) | C512、C2048 | C512、C1024、C2048 | C512、C1024 | [本地 W4 双卡 C1024、C2048](deployment-history.md#gemma4-12b-本地-session) | 三精度均有[双宽度](deployment-history.md#双宽度共用一次权重分配)，仍排除 Firefly C40960 |
| [Gemma4-14B-A4B](deployment-history.md#更大的-gemma-模型) | C512、C1024、C2048 仅诊断 | C512、C1024、C2048 | C512、C1024 | — | C512 分组 M1。W6/W8 检索恢复正确，算术均失败 |
| **已测模型数** | **6** | **6** | **6** | **W4 4，W6 1，W8 1** | |

Qwen4 三精度解码均配 W6 输出头，本地 0.8B 和 12B Session 也用 W6 头。
头精度不计为 W6 解码。14B 在 W6/W8 更换头放置。厂商包本地运行不能证明本地转换。

### 较高精度的 M1 对照

四卡 C512 贪心会议检索，输入 384，上限 16，两模型均实际输出 12 个 token（含 EOS）。
每行一次请求。用 `specferry_rk1828_dense_generate PACKAGE IDS 16 1 --greedy`，
打包 E4B 加 `--ranged-kv --requests`，Qwen3.5-9B 加 `--pipeline-delta --requests`，
后者提示分 4 阶段，递推用 4 个 CPU 线程。

| 模型 | 解码与头 | 准备 s | 重置 ms | TTFT s | 墙钟 s | 输出 tok/s | Decode tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| Gemma4-E4B | W6 | 71.45 | 9.8 | 111.462 | 114.901 | 0.104 | 3.198 |
| Gemma4-E4B | W8 | 79.47 | 30.5 | 113.967 | 117.460 | 0.102 | 3.149 |
| Qwen3.5-9B | W6 | 102.29 | 18.0 | 33.060 | 36.932 | 0.325 | 2.841 |
| Qwen3.5-9B | W8 | 113.65 | 17.6 | 34.064 | 38.125 | 0.315 | 2.709 |

各模型内两精度返回同一组 ID。Qwen 标点与 [W4](../performance/context-pilots.md#c512-执行器回归测试)
不同。单次 W6/W8 对照不能证明质量相同或计时差可复现。
另见 [12B 同条件对照](deployment-history.md#双宽度共用一次权重分配)。

### E4B 较高精度 Prefill

同上四卡 C512 的 384 token 会议请求。3 次 M128 调用覆盖 42 层，24 个 KV 写层用打包端口，
18 个读层用独立端口。Decode 用集成打包 M1 包。每行 3 次热请求的中位数，上限 16，
实际输出 12（含 EOS）。以单次 M1 对照算加速比，排除准备及重置。头放置也有变化。

| 解码与头 | 准备 s | 重置 ms | TTFT s | 墙钟 s | 输出 tok/s | Decode tok/s | 首次 Decode s | TTFT / 墙钟加速比 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| W6 | 137.24 | 32.3 | 8.862 | 13.473 | 0.891 | 2.390 | 1.307 | 12.58× / 8.53× |
| W8 | 154.92 | 34.2 | 8.436 | 13.168 | 0.911 | 2.327 | 1.324 | 13.51× / 8.92× |

6 个回答均与 M1 逐 token 相同。两宽度在 23 token 算术题均答 42。
强制续写 1 个 token 后，最终隐藏状态 / 有效 KV 相对 M1 的 L2 为
W6 0.539% / 0.424%、W8 0.474% / 0.423%。首次 Decode 比后续单步多约 1 s，
此对比未区分原因。短尾另测。

### 优化覆盖

以下为 12 月 21 日发布版，后续 C2048 等移植和数值例外见[最新复核](#各模型的优化进展)。
同一行汇总多种配置，功能可能分开运行。**试测**指实验运行器实测，**部分**指组件、诊断或请求未完成，
**待验证**指无已验证的端到端使用。状态专用方法仅适用于有该状态的模型。

| 模型 | KV 或状态传递 | 注意力 IO 分组 | 多行 Prefill 与 M1 Decode | 提示流水线 | 词表头 |
| --- | --- | --- | --- | --- | --- |
| [Qwen3.5-0.8B](../performance/qwen35-performance.md) | 设备状态缓冲交换 | 布局不同，单解码图 | 部分。C128 混用 M16/64/128 因可重复性停用 | 无跨卡阶段 | 八核直传输入，W8 C512 经主机 |
| [Qwen3.5-9B](../performance/context-pilots.md#c512-执行器回归测试) | 增量 KV、多线程 FP32 递推 | C512 全部 8 个 M1 注意力层 | 部分。M64/128 样本 | C512、C2048 四阶段 | 四片 |
| [Qwen4-9B-A3B](../experiments/qwen4-phase-handoff.md) | 增量与紧凑 KV、行直传、成对合并 | 仅紧凑输出 | 部分。择层加宽未见可重复的请求收益 | 配对阶段 | 末卡单头 |
| [Gemma4-E4B](../performance/context-pilots.md#常驻-prefill-和短尾段) | 增量 KV，24 写层 18 读层 | M1 全部，M128 仅写层 | 42 层全加宽，C512 和部分 C1024 用 M1 收尾 | 串行逐层 | 四片 |
| [Gemma4-12B](deployment-history.md#双宽度共用一次权重分配) | 增量 KV，48 写层 | W4/W6/W8 两种宽度 | 48 层双宽度，[三精度均测 M1 收尾](../performance/context-pilots.md#精度与尾段覆盖范围) | 串行逐层 | 四片，早期 W4 八片 |
| [Gemma4-14B-A4B](deployment-history.md#更大的-gemma-模型) | 增量 KV，30 写层 | C512 M1，W4 仅诊断 | W6 C512 M128 全 30 层，仅确认 Prefill。NPU 索引路径停用 | 串行 M1 | 四片 |

单解码图不能证明 IO 分组，头切片不能证明并行。Gemma 无 DeltaNet 更新，稠密层无路由。
打包专家计算未必跳过未激活专家。E4B 因精度停用的是宽读层端口分组，
[独立读端口路径](../experiments/gemma-prefill.md)仍可用。

### 发布版功能统计

12 月 21 日按功能统计**整模执行**。C 为实测最大容量，短对照覆盖的功能未必适用于长请求。
完整验收仍须[逐项检查](whole-model-coverage.md#验收记录)。

| 路径 | W4 | W6 | W8 |
|---|---|---|---|
| 0.8B 打包 M1 | C2048 诊断 | C2048 | C2048 |
| 0.8B 多宽度 Prefill | 无合格路径 | 因可重复性停用 | 无合格路径 |
| 9B 分组 M1 配流水线 | C512 | C512 | C512 |
| 9B 宽递推和注意力 | 样本 | 样本 | 样本 |
| Qwen4 线程配对 | C2048 | C2048 | C2048 |
| Qwen4 紧凑 KV 加相邻层合并 | C512 | C512 | C512 |
| Qwen4 持续宽 Prefill | 未证实收益 | 未证实收益 | 未证实收益 |
| E4B M128 配 M1 收尾 | C1024 | C1024 | C1024 |
| 12B 共享 M128/M1 含收尾 | C2048 | C2048 | C1024 |
| 14B 分组 M1 | C512 诊断 | C512 | C512 |
| 14B 宽专家路径 | 暂缓 | 设备停用 | 暂缓 |

每精度 11 项目标中，W4 有 5 项、W6 和 W8 各 7 项有非诊断整模执行记录（含短测），
W4 另有 2 项诊断。多行可复用同次运行，不能当正式验收率。

**端口分组。** 9B C512 流水线各精度 64 输入 ID 与原版一致，
384 输入 ID 也与相应 C2048 对照相同，后者改变了容量。
三精度的 C512 64 → 12 对照和候选均跑 3 次。按 W4/W6/W8，
TTFT 中位数由 5.04/5.93/6.15 降至 4.28/5.44/5.56 s，
Decode 由 3.43/2.84/2.71 升至 3.81/3.03/2.92 tok/s。
见[归档台账](../performance/context-scaling.md#发布覆盖范围)的 `K/n*-64` 和 `V/a*-window`。
三精度 11/15/15 个合成图样本未验证宽流水线。
14B 分组 64/384 各完成一次。64 输入 W6、W8 与原版回答一致，
[W4 在第 7 个输出分歧](deployment-history.md#更大的-gemma-模型)。
384 输入原 W6/W8 对照上限更高。

**Qwen4 C512。** 紧凑 KV、层合并、两者组合在 39/2 均与对应配对对照匹配
1,024 个快照及 2 个输出 ID。64/6 各重复 3 次均匹配 6 token 前缀。
先列短测中位数（TTFT 与 Decode 附范围），再列完整回答对照。
原始对照、范围和准备见 `feature-1414/validation/{evidence,results}/q{4,6}-*`。

| 解码与路径 | TTFT s | 墙钟 s | 输出 tok/s | Decode tok/s |
|---|---:|---:|---:|---:|
| W4 紧凑 KV | 3.155 [3.107–3.162] | 4.835 | 1.241 | 2.961 [2.934–2.975] |
| W4 层合并 | 3.185 [3.141–3.231] | 4.895 | 1.226 | 2.892 [2.877–2.923] |
| W4 组合 | 2.877 [2.865–2.913] | 4.533 | 1.324 | 3.020 [3.008–3.081] |
| W6 紧凑 KV | 3.134 [3.122–3.163] | 4.962 | 1.209 | 2.759 [2.736–2.761] |
| W6 层合并 | 3.187 [3.186–3.197] | 5.057 | 1.186 | 2.684 [2.671–2.688] |
| W6 组合 | 2.910 [2.896–2.921] | 4.668 | 1.285 | 2.822 [2.799–2.856] |

**C512 回答复核。** W4、W6 在配对线程上加入紧凑 KV 及相邻 DeltaNet 合并，
两提示均匹配配对对照。每输入 3 次贪心，均在第 13 个 token 以 EOS 结束，上限 16。
每请求重置 0.330–0.372 s，不计入生成。表中位数来自独立运行，反映两项改动的合计影响。

| 解码 | 输入 | TTFT s，配对 → 组合 | 降幅 | Decode tok/s，配对 → 组合 | 增幅 |
|---|---:|---:|---:|---:|---:|
| W4 | 64 | 3.386 → 2.886 | 14.8% | 2.799 → 3.063 | 9.4% |
| W4 | 384 | 17.625 → 14.763 | 16.2% | 2.797 → 3.036 | 8.5% |
| W6 | 64 | 3.436 → 2.898 | 15.6% | 2.598 → 2.844 | 9.5% |
| W6 | 384 | 17.808 → 14.983 | 15.9% | 2.597 → 2.821 | 8.6% |

见[归档索引](../performance/context-scaling.md#发布覆盖范围)的
`B/q{4,6}-short` 和 `J/q{4,6}-combined`。193 输入改写及更大容量另行调度。
此对照未证明实测 EOS 后仍等价。
