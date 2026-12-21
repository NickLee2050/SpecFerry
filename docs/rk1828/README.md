# RK1828 · 实验与部署导航

入门先读[板端操作约束](deployment/inference-roadmap.md#before-any-future-board-work)。
查看性能时，C表示编译上下文容量，M表示一次执行的输入行数。
TTFT包括首个输出，Decode速率只计算首个输出之后的时间。

| 想了解的问题 | 从这里开始 |
|---|---|
| 六个模型分别跑通了什么 | [模型和精度](models/model-portfolio.md) · [容量与验收](models/whole-model-coverage.md) |
| 相比原厂Session差多少 | [同负载对照](performance/context-scaling.md#matched-session-screens) · [逐请求数据](performance/generation-coverage.tsv) |
| 为什么增大M有时会拖慢Decode | [Gemma4宽度对照](performance/context-scaling.md#gemma-width-capacity-and-placement) · [Qwen4资源争用](experiments/qwen4-contention.md) |
| 如何找到下一步优化方向 | [Prefill与Decode耗时](performance/context-scaling.md#e4b-phase-limits) · [Qwen4性能演进](performance/qwen4-history.md) |
| 如何复现实验 | [构建与部署](deployment/qwen4.md) · [存储](deployment/storage.md) · [分级测试](performance/benchmark-turnaround.md) |

## Reading the evidence

Use the [portfolio](models/model-portfolio.md) for supported configurations
and the [request ledger](performance/generation-coverage.tsv) for selected
observations. Follow the [measurement contract](deployment/inference-roadmap.md#measurement-contract)
when comparing results. See [open work](../../TODO.md#rk1828-model-comparison)
for pending checks and [the archive](../archive/README.md) for retired protocols.
