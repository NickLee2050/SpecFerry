<a id="qwen4-9b-a3b-on-rk1828-performance-history"></a>

# Qwen4-9B-A3B 在 RK1828 上的性能变化

> **摘要**　M1 只表示一次调用一张图处理一行。早期和后来的 M1 实现在三方面不同，包括多少层能并行处理不同的提示行、每层用多少张图，以及哪些张量返回主机。

除特别说明外，测试都在 RK3588 上用四张 RK1828 卡，单请求贪心生成，解码器为 W8A16，
词表头为 W6A16。C 表示编译上下文容量，日期均为 2026 年 12 月板端当地时间。
原实验链接列出了重置、准备、测量范围、图放置和各项检查。

首词元等待时间（TTFT）含首次选词。总耗时计到第 16 次预测完成，两者均不计加载和重置。
总吞吐与 Decode 分别按 16 / 总耗时、15 /（总耗时 − TTFT）计算，先逐请求算再汇总。
下表保留原报告的范围、中位数或试测均值。判断某项改动的效果时，只比较同一实验的对照组。

<a id="the-first-96-inputs-and-16-predictions-at-c128"></a>

## C128 首轮测试，输入 96 个词元、预测 16 个词元

| 日期 | 改动或对照方案 | TTFT（s） | 总耗时（s） | 总吞吐（tok/s） | Decode（tok/s） |
| --- | --- | ---: | ---: | ---: | ---: |
| 10 日 | [串行，完整复制 KV](../deployment/qwen4.md#four-card-dinner-request) | 72.12–73.21 | 84.03–84.59 | 0.189–0.190 | 1.26–1.32 |
| 11 日 | [仅同步新增 KV](../deployment/qwen4.md#incremental-w8a16-attention-kv-synchronization) | 62.95–64.37 | 72.85–74.77 | 0.214–0.220 | 1.44–1.52 |
| 11 日 | [M8 投影，M1 后段](../deployment/qwen4.md#eight-row-deltanet-prefill-on-w8a16) | 72.62–72.84 | 83.86–83.93 | 0.191 | 1.33–1.35 |
| 11 日 | M8 投影和 24 个 M8 后段 | 59.93–60.21 | 71.41–71.73 | 0.223–0.224 | 1.30–1.31 |
| 12 日 | [串行 M1，RK3588 CPU 4–7](../experiments/qwen4-pipeline-results.md#original-scheduling-comparison) | 49.57 | 57.41 | 0.279 | 1.905 |
| 12 日 | 四级，每次交接八行 M1 | 16.35 | 24.32 | 0.658 | 1.898 |
| 12 日 | 四级，每次交接一行 | 13.59 | 21.64 | 0.739 | 1.865 |
| 12 日 | [四级，兼容行留在设备](../experiments/qwen4-pipeline-results.md#main-result) | 11.69 | 18.47 | 0.866 | 2.216 |
| 12 日 | 八级 | 7.97 | 14.94 | 1.071 | 2.158 |
| 12 日 | 十六级 | 6.09 | 13.05 | 1.226 | 2.161 |
| 12 日 | 二十级，每卡五级 | 5.74 | 12.68 | 1.262 | 2.163 |
| 12–13 日 | [W4A16 分支，十六级](../experiments/qwen4-decode-results.md#decision) | 5.946 | 12.239 | 1.307 | 2.377 |
| 13 日 | [二十级，RK1828 提前计算逐层嵌入](../experiments/qwen4-decode-followup-results.md#moving-the-per-layer-embedding-projection) | 5.609 | 12.410 | 1.289 | 2.214 |
| 13 日 | 同一投影放到 RK3588 NPU | 5.480 | 12.264 | 1.305 | 2.205 |
| 13 日 | [按范围写隐藏状态、提前送入注意力、延后 KV，RK1828 提前算嵌入](../experiments/qwen4-decode-followup-results.md#repeated-transfers-and-computation) | 5.314 | 11.288 | 1.417 | 2.511 |
| 13 日 | 交换嵌入历史缓冲区，借用四个相邻行 | 5.172 | 11.038 | 1.449 | 2.557 |
| 13 日 | 四个 CPU 线程更新 FP32 递归状态，作为下一行的对照 | 5.166 | 10.738 | 1.490 | 2.692 |
| 13 日 | [19 对相邻层同卡放置并直接转交](../experiments/qwen4-decode-investigation-results.md#four-card-acceptance) | 4.725 | 10.037 | 1.594 | 2.828 |

11 日的 M8 使用独立静态图组。加载这组图后，[前后两次 M1](../deployment/qwen4.md#resident-control-and-shared-shape-prefill-probes) 的 TTFT 为
75.51 和 75.06 s，M8 为 62.46 s。移除图组后单独运行 M1 约需 63 s。
最早含 24 个后段图的实验中，准备时间从 186 增至 311 s。
M8 和表中的 W4 都是探索性方案，W4 在第 11 次预测时首次偏离 BF16。

Prefill 最大的改善来自并行处理**已知的提示位置**。固定 CPU 亲和性后，
四级流水把 TTFT 从 49.57 s 降至 13.59 s，Decode 基本不变。
设备流水从四级增至二十级后，TTFT 又缩短约一半。Decode 必须等待每个新词元。
将借用的行数从四行增至 19 行后，每步隐藏状态读写从 51.38 ms 降至 32.09 ms，
SDK 图耗时仍接近 229 ms。

<a id="extending-to-c512"></a>

## 扩展到 C512

[生成至 EOS 的长度测试](context-scaling.md#measurements) 使用其他提示和答案长度，单独列出。这里改用 C512 配对对照，
各行依次给出 **96 / 384 个输入词元**的结果，均生成 16 个词元。96 词元的晚餐提示与
C128 相同。容量变化本身会影响性能，不能据此判断软件变慢，也不能把不同批次当成交错对照。

| 日期 | 配置 | TTFT（s） | 总耗时（s） | 总吞吐（tok/s） | Decode（tok/s） |
| --- | --- | --- | --- | --- | --- |
| 15 日 | [M1 相邻层配对，原始 C512](../experiments/qwen4-phase-handoff.md#four-card-generation-with-one-resident-bank) | 4.907 / 17.896 | 10.840 / 23.850 | 1.476 / 0.671 | 2.523 / 2.509 |
| 15 日 | 十个注意力层都只输出新增 KV | 4.552 / 16.347 | 10.170 / 21.952 | 1.573 / 0.729 | 2.660 / 2.676 |
| 15 日 | 另合并九对 DeltaNet 后段与下一层投影 | 4.206 / 15.080 | 9.744 / 20.591 | 1.642 / 0.777 | 2.725 / 2.722 |
| 15 日 | [仅 L7 使用 M4](../experiments/qwen4-phase-handoff.md#live-selective-prefill) | 4.204 / 15.170 | 9.741 / 20.676 | 1.643 / 0.774 | 2.709 / 2.724 |
| 15 日 | 仅 L6 用 M8、L7 用 M4 | 4.432 / 15.353 | 10.004 / 20.917 | 1.599 / 0.765 | 2.692 / 2.696 |
| 15 日 | [每卡一个 M4，L7/19/27/35](../experiments/qwen4-phase-scaling.md#four-card-measured-screen) | 4.447 / 14.920 | 9.954 / 20.433 | 1.607 / 0.783 | 2.724 / 2.721 |
| 15 日 | 独立的 M1 前段工作进程 | 4.216 / 15.499 | 9.707 / 21.010 | 1.648 / 0.762 | 2.732 / 2.722 |
| 16 日 | [复测紧凑 KV 和合并后的 M1](../experiments/qwen4-graph-design.md#targeting-the-slowest-attention-stages) | 4.136 / 15.003 | 9.637 / 20.503 | 1.660 / 0.780 | 2.727 / 2.727 |
| 16 日 | 新增 L3/7 M4，均重置但不执行 | 4.352 / 15.929 | 9.888 / 21.481 | 1.618 / 0.745 | 2.709 / 2.702 |
| 16 日 | 只启用 L3 | 4.354 / 15.486 | 9.910 / 21.010 | 1.615 / 0.762 | 2.700 / 2.716 |
| 16 日 | 两者都启用 | 4.282 / 15.035 | 9.814 / 20.581 | 1.630 / 0.777 | 2.712 / 2.705 |

四卡 M4 试测中，匹配对照的 384 输入总耗时从 20.674 降至 20.433 s，96 输入却多用
0.227 s，尚无稳定的整体收益。另一次 L3/7 实验同时改了队列容量、初始化和图数，
判断内存影响前应先看[图驻留但不执行的实验](../experiments/qwen4-contention.md#passive-residency)。

<a id="what-the-smaller-experiments-explain"></a>

## 局部实验能解释什么

- [L4 Decode 状态](../experiments/qwen4-decode-investigation-results.md#correct-transfer-and-changed-arithmetic)交换设备缓冲区后，每行完整状态往返从 27.683 降至
  9.272 ms。已选的 CPU 路径原本就把状态留在主机内存，整层只需 6.602 ms。
- [L4 多核](../experiments/qwen4-decode-investigation-results.md#why-the-multicore-gain-shrinks)从一核增至八核，固定输入的后段图从 2.601 降至 1.628 ms。
  主机传输相同时整层从 7.411 降至 6.641 ms。单核直接交接已达 6.763 ms。
  八核合并传输后为 5.700 ms，但计算结果有变化。
- [Session 与通用图](../experiments/qwen4-decode-investigation-results.md#official-llm-session)在 Qwen4 上只有局部对照。Qwen4 整模 Session
  吞吐尚未验证，Qwen3.5 的负载也不同。
- [双卡拆分](qwen4-decode-gap.md#two-card-screen)时，L4 投影跨卡为 1.212 ms，单卡为 1.211 ms。L0 固定专家
  分别为 1.702 和 1.686 ms，部分输出位也有变化。额外交接抵消了计算节省。
- [L4–7 两个工作进程](../experiments/qwen4-phase-results.md#reverse-order-qualification)处理 384 行，M1 / M4 / M8 分别用时 9.464 / 4.012 / 3.303 s，
  其中 M8 的注意力采用 M4。各自与串行状态一致，但图变宽可能改变算术结果。
  局部 2.87 倍提速未计其余 18 个工作进程。
- [实际运行 L3 和 L7](../experiments/qwen4-graph-design.md#targeting-the-slowest-attention-stages)后，两组相邻层都从约 38 降至 22–23 ms/行。
  L18–19、L38–39、L10–11 仍需 37.48、37.21、36.95 ms/行，
  L6–7 首次交付时间从 101 延至 243 ms。
- [L7 Decode](../experiments/qwen4-graph-design.md#l7-precision-and-graph-boundaries)在 384 输入后续写 15 次。保留 W16 混合器且合并两图后
  用时 281.96 ms，对照为 280.32 ms。整层 W8 为 266.72 ms，输出相对误差
  0.235%，只供诊断。[路由估算](../experiments/qwen4-graph-design.md#w8-mixer-drift-across-l37)表明，2,400 个层与行的组合中有 20 个
  改变了入选的前八名专家集合。
- [M4 输入复用](../experiments/qwen4-graph-design.md#device-input-reuse-on-l47)把 L4–7 的 96 行回放从 1,716 降至 1,590 ms。
  M1 已借用输入行，不能把这部分节省加到当前整模结果上。
- [分块递归](../experiments/qwen4-graph-design.md#deltanet-and-combination)处理 L4–7 的 16 行时，三角方程求解用时 285.31 ms，
  CPU 按头循环为 270.37 ms。许多 CPU 工作本就与门控调用重叠。
- [长短注意力图](../experiments/qwen4-graph-design.md#shared-chunks-and-capacity-crossing)处理跨过位置 128 的 32 行时，切换容量使 L3 M1 从
  483.71 降至 447.62 ms，L7 M4 仅从 160.80 降至 157.28 ms。
  每次迁移 KV 约需 10 ms，两种方案在位置 128 以前均有小幅差异。
