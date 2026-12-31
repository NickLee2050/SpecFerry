# RK1828 · 实验与部署导航

上板前先读[板端操作约束](deployment/inference-roadmap.md#before-any-future-board-work)。
C 表示编译时设定的上下文容量，M 表示一次执行的输入行数。TTFT 是等到首个输出所用的时间，Decode 速率只计算此后的 token。

| 想了解的问题 | 从这里开始 |
|---|---|
| 六个模型分别跑通了什么 | [模型和精度](models/model-portfolio.md) · [容量与验收](models/whole-model-coverage.md) |
| 相比原厂Session差多少 | [同负载对照](performance/context-scaling.md#matched-session-screens) · [逐请求数据](performance/generation-coverage.tsv) |
| 为什么增大M有时会拖慢Decode | [Gemma4宽度对照](performance/context-scaling.md#gemma-width-capacity-and-placement) · [Qwen4资源争用](experiments/qwen4-contention.md) |
| 如何找到下一步优化方向 | [Prefill与Decode耗时](performance/context-scaling.md#e4b-phase-limits) · [Qwen4性能演进](performance/qwen4-history.md) |
| 如何复现实验 | [构建与部署](deployment/qwen4.md) · [存储](deployment/storage.md) · [分级测试](performance/benchmark-turnaround.md) |

<a id="reading-the-evidence"></a>

## 如何查证结果

[模型清单](models/model-portfolio.md)列出支持的配置，
[逐请求记录](performance/generation-coverage.tsv)保留部分实测数据。
比较结果遵循[测量约定](deployment/inference-roadmap.md#measurement-contract)。
尚待核查的内容见[待办](../../TODO.md#rk1828-model-comparison)，
已停用的实验方案见[归档](../archive/README.md)。
