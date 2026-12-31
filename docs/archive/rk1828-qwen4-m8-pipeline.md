<a id="qwen4-c128-pipeline-comparison-protocol"></a>

# Qwen4在C128下的流水线对照方案

三轮实验已结束。[实测最快的配置](../rk1828/experiments/qwen4-pipeline-results.md#main-result)在设备上逐行计算，使用互不重叠的核心组。
后续见[C512对照](../rk1828/experiments/qwen4-phase-handoff.md#live-selective-prefill)和[待办](../../TODO.md#rk1828-four-card-qwen4)。
原先串行的M8图组、这里的C128流水方案和后来的C512选择性加宽实验，图和状态接口各不相同。

<a id="fixed-controls"></a>

## 固定条件

历史对照见[原调度](../rk1828/experiments/qwen4-pipeline-results.md#original-scheduling-comparison)及[串行M8结果](../rk1828/deployment/qwen4.md#eight-row-deltanet-prefill-on-w8a16)。
统一使用W8A16解码器、W6词表头、贪心生成、96个输入、16个输出、CPU核心4–7，以及相同的图放置、KV同步和流水重叠方式。

| 两组配置 | 只改变 | 要回答的问题 |
|---|---|---|
| 单行交接和八行交接，均用M1 | 消息大小 | 流水线填充和排空耗时多少 |
| 相同交接，M1对照额外加载但不执行的图 | 常驻图集合 | 空闲图是否影响运行 |
| 同一进程，额外的图先闲置再启用 | 预填充调度 | 多行计算能否抵消调度成本 |
| 单行M1与实际启用额外图 | 完整调度 | 用户等待时间是否变短 |

<a id="historical-candidates"></a>

## 历史候选

- 原C128串行图组有30个投影、30个单行门控、24个静态后段。计划在加载时省去6条只做投影的路径。
  运行失败后临时跳图会破坏对照。[C512试验](../rk1828/experiments/qwen4-phase-handoff.md#live-selective-prefill)只加宽第7层或第6–7层，不能推断全图组的速度。
- 主机转换方案拟在相同M1图上对比标量和向量实现。每行转换12,352个投影值和4,096个混合器值。
  保持舍入、有符号零、非正规数、NaN和FP32递归的语义。递归和转换若合计计时，无法单独计算转换收益。

<a id="acceptance-and-evidence"></a>

## 验收和证据

遵守[停机条件](../rk1828/deployment/inference-roadmap.md#before-any-future-board-work)及[测量约定](../rk1828/deployment/inference-roadmap.md#measurement-contract)。
保留单行注入检查、绝对位置和按序更新。动态后段和已失败的宽图仍停用。
预填充末尾和首次解码后，分别用相同算术的串行对照核对隐藏行、逐层嵌入（PLE）、卷积、递归状态和有效KV。
覆盖尾块、非空历史、重置，另报相对M1的数值偏移。填充行不得推进状态。

历史晚餐请求输入107个词元，尾块3行。第16个预测在板上为3172，BF16参考为2688。
对话第二轮复用46个位置，消费23个词元，含上一轮末次预测。重放和保留历史两种方式均与各自M1对照比较。
这些结果与输入96个词元的晚餐请求、C512独立提示分别记录。
