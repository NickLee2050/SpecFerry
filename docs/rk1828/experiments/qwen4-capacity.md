# 四张 RK1828 卡能容纳多少 Qwen4 权重

> **摘要**　表中为四卡平均值。部署前须逐卡、逐核核算 KV、递归状态和工作区，不能只看平均值或 5 GB 标称容量。

2026-12-10 估算单个文本生成请求，RK3588 主机存输入词嵌入和 n-gram 查找表（PLE），
4 张 RK1828 卡各标称 5 GB。不计视觉和多 token 预测（MTP）。35B-A3B 由 Qwen 发布，
较小版本均为社区衍生模型。见[板卡规格](https://community.t-firefly.com/docs/products/computers/AIBOX-QUA/product-introduction/started)、[Qwen4 官方版本](https://huggingface.co/collections/Qwen/qwen4)。

## 卡上权重占用估算

下表列出可下载的检查点，右四列为按相应精度估算的 RK 权重占用（**四卡平均，每卡十进制 GB**），
不计 KV 缓存、递归状态、激活缓冲区、运行时工作区和分布不均。
另见后续 [Qwen4-9B-A3B 部署](../deployment/qwen4.md#原生-c128-生成入口)的逐卡 W4、W8 文件大小和[实测覆盖范围与放置方案](../models/whole-model-coverage.md#c512-至-c2048)。

- **△** 表示每卡平均 4.50–5.00 GB，均分时其他分配最多可用 0.50 GB。
- **—** 表示仅权重就超过每卡 5.00 GB，括号列出部分临界估值。
- W4A16、W6A16、W8A16 表示解码器用相应位宽权重和 FP16 激活。BPW 为混合精度文件每个权重的平均位数。

| 候选版本 | 每层路由专家数 | 发布格式与来源 | W4A16 | W6A16 | W8A16 | FP16 |
|---|---:|---|---:|---:|---:|---:|
| 9B-A3B (Theunixroot) | 48 | BF16、Q4_K_M GGUF，剪枝后做恢复训练。 [模型卡](https://huggingface.co/Theunixroot/Qwen4-9B-A3B) | 1.39 | 1.88 | 2.37 | 4.17 |
| 11.11B (anik-jha) | 66 | UD-Q4_K_XL GGUF，另需约 0.6 GiB 的恢复适配器（未计入）。 [模型卡](https://huggingface.co/anik-jha/Qwen4-35B-A3B-10GB-GGUF) | 1.76 | 2.39 | 3.03 | — |
| 14.89B (HOPE P62.5) | 96 | BF16、3/3.5/4 BPW 混合 GGUF、GSQ-RCO。 [文件清单](https://huggingface.co/aadeshdev/Qwen4-35B-A3B-HOPE#v1-and-bf16-inventory) | 2.38 | 3.25 | 4.12 | — |
| 16B Compact (Tenet) | 112 | IQ3_M、Q4_K_M GGUF，作者统计主干为 17.38B 参数。 [模型卡](https://huggingface.co/tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF) | 2.71 | 3.71 | 4.70△ | — |
| 18.92B (HOPE P50) | 128 | BF16、3/3.5/4 BPW 混合 GGUF、GSQ-RCO。 [文件清单](https://huggingface.co/aadeshdev/Qwen4-35B-A3B-HOPE#v1-and-bf16-inventory) | 3.04 | 4.16 | — | — |
| 22.95B (HOPE P37.5) | 160 | BF16、3/3.5/4 BPW 混合 GGUF、GSQ-RCO。 [文件清单](https://huggingface.co/aadeshdev/Qwen4-35B-A3B-HOPE#v1-and-bf16-inventory) | 3.71 | — (5.08) | — | — |
| 25B (webmp3) | 176 | Q4_K_XL、GSQ-IQ2_S GGUF。 [模型卡](https://huggingface.co/webmp3/Unofficial-Qwen4-25B-A3B-GGUF) | 4.04 | — | — | — |
| 27B-A3B (Nitral) | 192 | BF16，另做过行为微调。 [模型卡](https://huggingface.co/Nitral-AI/Qwen4-27B-A3B-Uncensored) | 4.37 | — | — | — |
| 29B-A3B (barozp) | 205 | IQ1_M GGUF。 [模型卡](https://huggingface.co/barozp/Qwen4-29B-A3B-Pruned-GGUF) | 4.64△ | — | — | — |
| 31B-A3B (barozp) | 218 | IQ2_XXS、IQ2_XS GGUF，此版本 W4 主干未验证。 [模型卡](https://huggingface.co/barozp/Qwen4-31B-A3B-Pruned-GGUF) | 4.90△ | — | — | — |
| 33B-A3B (barozp) | 230 | IQ1_M、IQ2 系列 GGUF。 [模型卡](https://huggingface.co/barozp/Qwen4-33B-A3B-Pruned-GGUF) | — (5.15) | — | — | — |
| 35B-A3B (Qwen) | 256 | 官方 BF16、FP8，社区另有 GPTQ INT4、Q4_K_M GGUF。 [Qwen 版本](https://huggingface.co/collections/Qwen/qwen4) · [GPTQ](https://huggingface.co/asf0/Qwen4-35B-A3B-GPTQ-Int4) · [GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) | — (5.69) | — | — | — |

## 复现估算

各行统一采用 40 层混合专家（MoE）文本主干。完整主干含 35,037,607,040 个参数，
其中普通输入嵌入和独立输出头各 508,559,360 个。若所有层各去掉一个路由专家，
扣除三次投影和对应路由行，共 40 × (3 × 2048 × 512 + 2048) 个参数。见[逐张量计数](https://huggingface.co/aadeshdev/Qwen4-35B-A3B-HOPE/blob/main/evaluation/size-bpw.json)。

卡上不计输入嵌入。量化解码器占用约为 `参数量 × (权重位数 / 8 + 每组元数据字节数 / 32)` 字节。
沿用 Qwen3.5 的 RKNN3 规划器开销，MoE 块每组 5 字节，稠密块 3 字节，W6、W8 亦照此推算。
输出头单算 W6，每组 3 字节元数据。FP16 列含输出头，每个卡上参数 2 字节。
总字节数除以 4 再除以 10⁹ 得表值。具体混合精度张量、对齐及编译打包会影响结果。
仅有 GGUF 的版本还需验证 RKNN3 转换路径。见 [RKNN3 规划器](https://github.com/airockchip/rknn3-model-zoo/blob/main/examples/multicard/python/qwen3_5/export_llm_segment.py#L730-L743)、[打包公式](https://github.com/airockchip/rknn3-model-zoo/blob/main/py_utils/export_llm_helper.py#L382-L404)和[早期 RK1828 精度实测](../performance/qwen.md#八核-llm-session-对照)。

**单卡峰值**取决于分段和各层实际大小。按平均层大小，每卡 10 层，输出头在末卡，
18.92B W4 各卡约占 2.94、2.94、2.94 和 3.37 GB，同样放置时 31B 末卡约占 5.23 GB。

**主机内存**方面，9B 的紧凑 n-gram 表约 0.15B 参数（BF16 约 0.3 GB），
三个 HOPE 版本保留原表的 20.5B 参数，已发布的 Q8 表占 20.27 GiB，超过主机的 15.57 GiB RAM。
HOPE 端到端部署需按需查表或采用兼容的小型表示。见 [9B 配置](https://huggingface.co/Theunixroot/Qwen4-9B-A3B/blob/main/config.json)和 [HOPE 文件大小](https://huggingface.co/aadeshdev/Qwen4-35B-A3B-HOPE)。
