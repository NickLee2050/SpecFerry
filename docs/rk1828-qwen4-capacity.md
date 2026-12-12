# Qwen4 weight capacity on four RK1828 cards

Estimates as of 2026-12-10 for one text-generation request on the RK3588 host and four
RK1828 cards, each with 5 GB of nominal device memory. The host holds the input token
embeddings and the n-gram lookup table (PLE). Vision and multi-token prediction (MTP)
are outside this estimate. The 35B-A3B release comes from Qwen. The smaller entries
are community derivatives. [Board specification](https://community.t-firefly.com/docs/products/computers/AIBOX-QUA/product-introduction/started) · [Official Qwen4 releases](https://huggingface.co/collections/Qwen/qwen4)

## Estimated device weight memory

Figures are **decimal GB per card, averaged over four cards**. The published formats
column identifies downloadable checkpoints. The four numeric columns estimate RK weight
storage at the indicated precisions. They exclude the KV cache, recurrent state,
activation buffers, runtime workspace and uneven distribution between cards.
No Qwen4 configuration in the table has been compiled or measured on this board.

- **△** marks an estimated average of 4.50–5.00 GB per card, leaving at most 0.50 GB
  for other allocations before accounting for uneven placement.
- **—** means estimated weights alone exceed 5.00 GB per card. Selected near-limit
  estimates appear in parentheses.
- W4A16, W6A16 and W8A16 refer to the decoder weight bit width with FP16 activations.
  BPW means average bits per weight in a published mixed-precision file.

| Candidate | Routed experts per layer | Published formats and source | W4A16 | W6A16 | W8A16 | FP16 |
|---|---:|---|---:|---:|---:|---:|
| 5.07B Dense (dense control) | No dynamic routing | BF16. The author reports errors on simple questions. [Model card](https://huggingface.co/North-ML1/Qwen4-5B-Dense) | 0.67 | 0.91 | 1.15 | 2.16 |
| 9B-A3B (Theunixroot) | 48 | BF16 and Q4_K_M GGUF, with recovery training after pruning. [Model card](https://huggingface.co/Theunixroot/Qwen4-9B-A3B) | 1.39 | 1.88 | 2.37 | 4.17 |
| 11.11B (anik-jha) | 66 | UD-Q4_K_XL GGUF. The required recovery adapter adds about 0.6 GiB outside these estimates. [Model card](https://huggingface.co/anik-jha/Qwen4-35B-A3B-10GB-GGUF) | 1.76 | 2.39 | 3.03 | — |
| 14.89B (HOPE P62.5) | 96 | BF16, mixed GGUF at 3/3.5/4 BPW, and GSQ-RCO. [Inventory](https://huggingface.co/aadeshdev/Qwen4-35B-A3B-HOPE#v1-and-bf16-inventory) | 2.38 | 3.25 | 4.12 | — |
| 16B Compact (Tenet) | 112 | IQ3_M and Q4_K_M GGUF. The author counts 17.38B backbone parameters. [Model card](https://huggingface.co/tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF) | 2.71 | 3.71 | 4.70△ | — |
| 18.92B (HOPE P50) | 128 | BF16, mixed GGUF at 3/3.5/4 BPW, and GSQ-RCO. [Inventory](https://huggingface.co/aadeshdev/Qwen4-35B-A3B-HOPE#v1-and-bf16-inventory) | 3.04 | 4.16 | — | — |
| 22.95B (HOPE P37.5) | 160 | BF16, mixed GGUF at 3/3.5/4 BPW, and GSQ-RCO. [Inventory](https://huggingface.co/aadeshdev/Qwen4-35B-A3B-HOPE#v1-and-bf16-inventory) | 3.71 | — (5.08) | — | — |
| 25B (webmp3) | 176 | Q4_K_XL and GSQ-IQ2_S GGUF. [Model card](https://huggingface.co/webmp3/Unofficial-Qwen4-25B-A3B-GGUF) | 4.04 | — | — | — |
| 27B-A3B (Nitral) | 192 | BF16. This derivative also underwent behavioral fine-tuning. [Model card](https://huggingface.co/Nitral-AI/Qwen4-27B-A3B-Uncensored) | 4.37 | — | — | — |
| 29B-A3B (barozp) | 205 | IQ1_M GGUF. [Model card](https://huggingface.co/barozp/Qwen4-29B-A3B-Pruned-GGUF) | 4.64△ | — | — | — |
| 31B-A3B (barozp) | 218 | IQ2_XXS and IQ2_XS GGUF. A W4 backbone for this release has not been verified. [Model card](https://huggingface.co/barozp/Qwen4-31B-A3B-Pruned-GGUF) | 4.90△ | — | — | — |
| 33B-A3B (barozp) | 230 | IQ1_M and IQ2-family GGUF. [Model card](https://huggingface.co/barozp/Qwen4-33B-A3B-Pruned-GGUF) | — (5.15) | — | — | — |
| 35B-A3B (Qwen) | 256 | Official BF16 and FP8. Community formats include GPTQ INT4 and Q4_K_M GGUF. [Qwen releases](https://huggingface.co/collections/Qwen/qwen4) · [GPTQ](https://huggingface.co/asf0/Qwen4-35B-A3B-GPTQ-Int4) · [GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) | — (5.69) | — | — | — |

## Reproducing the estimates

For the 40-layer mixture-of-experts (MoE) models, use the same text backbone definition
for every row. The full backbone has 35,037,607,040 parameters including the ordinary
input embedding and untied output head, each with 508,559,360 parameters. For each
routed expert removed from every layer, subtract 40 × (3 × 2048 × 512 + 2048)
parameters for the three projections and the corresponding router row. The dense
control uses the author's 4.82B parameters outside its compact lookup table.
[Per-tensor accounting](https://huggingface.co/aadeshdev/Qwen4-35B-A3B-HOPE/blob/main/evaluation/size-bpw.json) · [Dense control](https://huggingface.co/North-ML1/Qwen4-5B-Dense)

Exclude the input embedding from card memory. For the quantized columns, approximate
decoder storage as `parameter count × (weight bits / 8 + group metadata bytes / 32)`.
The RKNN3 planner for Qwen3.5 uses 5 metadata bytes per group for MoE blocks and 3 for
dense blocks. The W6 and W8 decoder columns extrapolate the same overhead. Estimate
the output head separately at W6 with 3 metadata bytes per group. The FP16 column
uses 2 bytes per device parameter, including the head. Divide total bytes by four
and by 10⁹ for the table. Specific mixed-precision tensors, alignment and compiler
packing can change the result. A GGUF-only release still needs a verified conversion
path to RKNN3. [RKNN3 planner](https://github.com/airockchip/rknn3-model-zoo/blob/main/examples/multicard/python/qwen3_5/export_llm_segment.py#L730-L743) · [Packing formula](https://github.com/airockchip/rknn3-model-zoo/blob/main/py_utils/export_llm_helper.py#L382-L404) · [Earlier RK1828 precision measurements](rk1828-qwen.md#eight-core-llm-session-comparison)

**Per-card peak.** With 10 layers per card and the output head on the last card,
the 18.92B W4 estimate becomes 2.94, 2.94, 2.94 and 3.37 GB respectively when using
the average layer size. The same split puts about 5.23 GB on the last card for the
31B candidate. Actual stage boundaries and individual layer sizes determine the peak.

**Host memory.** The 9B model's compact n-gram table has roughly 0.15B parameters
(about 0.3 GB at BF16). The three HOPE releases retain the original 20.5B-parameter
table. Their published Q8 lookup file occupies 20.27 GiB, exceeding the board's
15.57 GiB of host RAM. An end-to-end HOPE deployment therefore needs an on-demand
lookup path or a compatible, smaller table representation. [9B configuration](https://huggingface.co/Theunixroot/Qwen4-9B-A3B/blob/main/config.json) · [HOPE file sizes](https://huggingface.co/aadeshdev/Qwen4-35B-A3B-HOPE)
