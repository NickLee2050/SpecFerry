<a id="qwen4-weight-capacity-on-four-rk1828-cards"></a>

# Qwen4 在四张 RK1828 卡上的权重容量

> 表中给出四卡权重的单卡平均值。上板前还须逐卡、逐核核算 KV、递归状态和工作区。

2026-12-10 估计，RK3588 主机带四张各标称 5 GB 的 RK1828 卡，一次处理一条文本生成请求。主机保存输入嵌入和 n-gram 查找表（PLE），
不计视觉和多 token 预测（MTP）。35B-A3B 来自 Qwen，其余均为社区衍生版。
参见[板卡规格](https://community.t-firefly.com/docs/products/computers/AIBOX-QUA/product-introduction/started)和[Qwen4 官方版本](https://huggingface.co/collections/Qwen/qwen4)。

<a id="estimated-device-weight-memory"></a>

## 设备权重估算

单位为十进制 GB，取四卡平均。已发布格式指可下载的检查点，数值列估算相应精度下的 RK 权重存储，未计 KV 缓存、递归状态、激活缓冲区、工作区和卡间分布不均。
估算时表中配置均未在该板编译或测量。

- **△** 表示单卡平均 4.50–5.00 GB，其他分配最多剩 0.50 GB。
- **—** 表示仅权重已超过单卡 5.00 GB，括号列出接近上限的部分估值。
- W4A16、W6A16、W8A16 表示不同解码器权重位宽搭配 FP16 激活。BPW 为已发布混合精度文件中每个权重的平均位数。

| 候选模型 | 每层路由专家数 | 已发布格式与来源 | W4A16 | W6A16 | W8A16 | FP16 |
|---|---:|---|---:|---:|---:|---:|
| 9B-A3B (Theunixroot) | 48 | BF16 和 Q4_K_M GGUF，剪枝后做恢复训练。 [模型卡](https://huggingface.co/Theunixroot/Qwen4-9B-A3B) | 1.39 | 1.88 | 2.37 | 4.17 |
| 11.11B (anik-jha) | 66 | UD-Q4_K_XL GGUF，必需的恢复适配器另占约 0.6 GiB。 [模型卡](https://huggingface.co/anik-jha/Qwen4-35B-A3B-10GB-GGUF) | 1.76 | 2.39 | 3.03 | — |
| 14.89B (HOPE P62.5) | 96 | BF16、3/3.5/4 BPW 混合 GGUF 和 GSQ-RCO。 [清单](https://huggingface.co/aadeshdev/Qwen4-35B-A3B-HOPE#v1-and-bf16-inventory) | 2.38 | 3.25 | 4.12 | — |
| 16B Compact (Tenet) | 112 | IQ3_M 和 Q4_K_M GGUF，作者统计主干为 17.38B。 [模型卡](https://huggingface.co/tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF) | 2.71 | 3.71 | 4.70△ | — |
| 18.92B (HOPE P50) | 128 | BF16、3/3.5/4 BPW 混合 GGUF 和 GSQ-RCO。 [清单](https://huggingface.co/aadeshdev/Qwen4-35B-A3B-HOPE#v1-and-bf16-inventory) | 3.04 | 4.16 | — | — |
| 22.95B (HOPE P37.5) | 160 | BF16、3/3.5/4 BPW 混合 GGUF 和 GSQ-RCO。 [清单](https://huggingface.co/aadeshdev/Qwen4-35B-A3B-HOPE#v1-and-bf16-inventory) | 3.71 | — (5.08) | — | — |
| 25B (webmp3) | 176 | Q4_K_XL 和 GSQ-IQ2_S GGUF。 [模型卡](https://huggingface.co/webmp3/Unofficial-Qwen4-25B-A3B-GGUF) | 4.04 | — | — | — |
| 27B-A3B (Nitral) | 192 | BF16，另做过行为微调。 [模型卡](https://huggingface.co/Nitral-AI/Qwen4-27B-A3B-Uncensored) | 4.37 | — | — | — |
| 29B-A3B (barozp) | 205 | IQ1_M GGUF。 [模型卡](https://huggingface.co/barozp/Qwen4-29B-A3B-Pruned-GGUF) | 4.64△ | — | — | — |
| 31B-A3B (barozp) | 218 | IQ2_XXS 和 IQ2_XS GGUF，未验证 W4 主干。 [模型卡](https://huggingface.co/barozp/Qwen4-31B-A3B-Pruned-GGUF) | 4.90△ | — | — | — |
| 33B-A3B (barozp) | 230 | IQ1_M 和 IQ2 系列 GGUF。 [模型卡](https://huggingface.co/barozp/Qwen4-33B-A3B-Pruned-GGUF) | — (5.15) | — | — | — |
| 35B-A3B (Qwen) | 256 | 官方 BF16 和 FP8，社区另有 GPTQ INT4 和 Q4_K_M GGUF。 [官方版本](https://huggingface.co/collections/Qwen/qwen4) · [GPTQ](https://huggingface.co/asf0/Qwen4-35B-A3B-GPTQ-Int4) · [GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) | — (5.69) | — | — | — |

<a id="reproducing-the-estimates"></a>

## 估算方法

40 层混合专家（MoE）模型使用统一的文本主干定义。完整主干有 35,037,607,040 个参数，含各有 508,559,360 个参数的普通输入嵌入和独立输出头。
每层去掉一个路由专家，按三个投影和对应路由行减去 40 × (3 × 2048 × 512 + 2048) 个参数。稠密对照按作者给出的 4.82B 计算，另计紧凑查找表。
见[逐张量统计](https://huggingface.co/aadeshdev/Qwen4-35B-A3B-HOPE/blob/main/evaluation/size-bpw.json)。

卡端不计输入嵌入。量化列的解码器字节数≈参数量 ×（权重位数 / 8 + 每组元数据字节 / 32）。依照 RKNN3 的 Qwen3.5 规划器，
MoE 和稠密块分别按每组 5 和 3 字节，W6、W8 沿用这个开销。输出头单独按 W6、每组 3 字节计。FP16 列含输出头，每参数 2 字节。
总字节数除以 4 和 10⁹ 即表中数值。具体精度搭配、对齐和编译打包都会影响结果。仅发布 GGUF 的版本还须验证转为 RKNN3 的方法。
见[RKNN3 规划器](https://github.com/airockchip/rknn3-model-zoo/blob/main/examples/multicard/python/qwen3_5/export_llm_segment.py#L730-L743)、
[打包公式](https://github.com/airockchip/rknn3-model-zoo/blob/main/py_utils/export_llm_helper.py#L382-L404)和[早期精度实测](../performance/qwen.md#eight-core-llm-session-comparison)。

**单卡峰值**取决于分段位置与逐层大小。按平均层大小，每卡 10 层，输出头放在末卡，18.92B W4 四卡分别约 2.94、2.94、2.94、3.37 GB。
按相同方式划分 31B 时末卡约 5.23 GB。

**主机内存**也有限制。9B 的紧凑 n-gram 表约 0.15B 个参数，BF16 约 0.3 GB。三个 HOPE 版本保留 20.5B 参数的原表，
发布的 Q8 文件达 20.27 GiB，超过主机 15.57 GiB 内存。整模部署须按需查表或改用兼容的更小格式。
见[9B 配置](https://huggingface.co/Theunixroot/Qwen4-9B-A3B/blob/main/config.json)和[HOPE 文件大小](https://huggingface.co/aadeshdev/Qwen4-35B-A3B-HOPE)。
