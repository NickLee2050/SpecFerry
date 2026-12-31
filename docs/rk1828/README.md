# RK1828 · 实验与部署导航

先查[设备停机与恢复要求](deployment/inference-roadmap.md#再次上板前)。
有故障标记时，不能凭旧的成功记录上板。研究顺序和未解决的问题见[TODO](../../TODO.md#rk1828当前计划)。

| 要回答的问题 | 先读这里 |
|---|---|
| 六个模型分别能跑哪些精度，哪些结果仍有误差 | [模型与精度](models/model-portfolio.md#跨模型生成进展) · [状态误差与容量](models/whole-model-coverage.md) |
| 同一请求比旧版快多少，和纯Session还差多少 | [最新整模对照](../../TODO.md#目前的整模依据) · [12月27日对照](performance/context-scaling.md#跨模型-prefill) · [12月21日发布数据](performance/generation-coverage.tsv) |
| 如何缩短首个 token 等待，第二个 token 为什么慢 | [四卡流水](performance/context-scaling.md#四卡连续层流水) · [首次追加和后续步](performance/decode-cost.md) |
| llm.npu 的哪些方法已经验证 | [原平台复现与 RK 方法对照](performance/llm-npu-reproduction.md) · [对应任务](../../TODO.md#llmnpu可借鉴的方法) |
| 四卡何时争用 RK3588，怎样判断分块和计算放置是否值得一起优化 | [共享主机的预实验、文献与研究计划](performance/shared-host-prefill.md) |
| 这次该测什么，如何减少重复加载 | [选取请求](performance/benchmark-turnaround.md#选择测试层级) · [命令行](../specferry.md) · [长输出预算](models/whole-model-coverage.md#decode-准入) |
| 怎样解释首个token快了、第二个却慢了 | [阶段切换](performance/context-scaling.md#跨模型-prefill) · [Gemma4放置](performance/context-scaling.md#gemma-的宽度容量和部署) · [Qwen4性能演进](performance/qwen4-history.md) |
| 如何编译和部署 | [离线工具链](deployment/inference-roadmap.md#在-fpga03-离线编译) · [四卡运行](deployment/qwen4.md) · [存储](deployment/storage.md) |

C是编译时预留的上下文容量，M是一次图调用处理的行数。输入长度指实际送入的token数。
TTFT计到首个token。Decode速率从第二个token起算，包含切换开销。性能表同时看实际输出数、
整条请求耗时和状态检查。输出相同仍可能有KV或递归状态误差。

## 如何比较

按[测量约定](deployment/inference-roadmap.md#测量规则)用同条件纯 SpecFerry 对照评估优化，纯 Session 仅作外部参照，混合执行仅供诊断。发布请求和[归档方案](../archive/README.md)只保留当时定义，不限定新实验。
