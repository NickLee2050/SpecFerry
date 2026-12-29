# Comparing SpecFerry and RKNN3 Session on six models

> **摘要**　六个模型覆盖稠密与专家两类结构。先看各精度能运行的完整路径，再看回答质量。Qwen3.5-0.8B与Gemma4-14B-A4B的W4结果仅供诊断，不能据此推荐部署。

Start with [precision and feature coverage](#coverage), then see the
[workloads](#workloads-and-evidence) and [next experiments](../../../TODO.md#rk1828-model-comparison).
The detailed records below retain earlier results even when a faster path
exists. Measurements cover the RK3588 host and RK1828 cards.

## Questions and scope

1. Which checkpoints can generate a complete text answer through each backend?
2. With matched resources, where is the remaining gap in time to first token
   (TTFT), post-first Decode, request time and memory?
3. Within each model, how much do the validated SpecFerry optimizations save?
   Which gains survive at both W4A16 and W6A16? Does W8A16 improve answers?

Use one independent, autoregressive text request at a time on the RK3588
and up to four RK1828 cards. No speculative tokens, concurrent requests,
image or audio processing. Use the text decoder from each checkpoint.
Exclude optional prediction heads consistently and disclose any resident
multimodal components. Report native deployments and matched comparisons
separately. The two backends can have different working configurations.

## Checkpoints and sources

| Checkpoint | Distinguishing feature | Native source or evidence |
| --- | --- | --- |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | Single-card recurrent control | [Local conversion](../performance/qwen.md#group-32-integer-weights-on-one-rk1828) |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | Dense recurrence at larger scale | [RKNNAI](https://huggingface.co/RKNNAI/RK1828-VLM-Qwen3.5-9B), [Firefly listing](https://huggingface.co/t-firefly/qwen3.5-9b-rknn3-rk1828) |
| [Qwen4-9B-A3B](https://huggingface.co/Theunixroot/Qwen4-9B-A3B) | Four residual streams, per-layer embeddings (PLE) and routed experts | [Fragment and hold](../experiments/qwen4-decode-investigation-results.md#official-llm-session) |
| [Gemma4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | PLE and cross-layer KV readers | [Firefly](https://huggingface.co/t-firefly/gemma4-e4b-rknn3-rk1828/tree/main), [Rockchip example](https://github.com/airockchip/rknn3-model-zoo/tree/main/examples/gemma4) |
| [Gemma4-12B-it](https://huggingface.co/google/gemma-4-12B-it) | 48 dense layers with independent KV | [Firefly](https://huggingface.co/t-firefly/gemma4-12b-rknn3-rk1828) |
| [Gemma4-14B-A4B](https://huggingface.co/blascotobasco/Gemma-4-14B-A4B-Heretic-v2/tree/main/final) | Community 26B derivative, 64 experts with top-eight routing | No matching package verified |

A cross-checkpoint difference cannot isolate the effects of recurrence or
a mixture of experts (MoE). Use within-model controls for causal claims.

### Retired models

On 2026-12-18 the RK1828 [OPT-350M](../../archive/rk1828-opt-comparison.md) path,
Gemma4-8B-A4B and [Qwen4-5B-Dense](https://huggingface.co/North-ML1/Qwen4-5B-Dense)
were retired. The latter two failed quality checks even on BF16. Their
board runs used W4A16, with a W6 head on Qwen4. Neither had a complete
W6A16 or W8A16 board run. Retain the historical [Qwen](#four-card-portfolio-generation)
and [Gemma](#gemma4-text-generation) measurements. Source identities and
deployment metadata remain under `.cache/rk1828/retired-records-20261218/{q5,h4}`.
The raw runs remain in `portfolio-IXnbnS6P/{bringup,gemma-text}/results`.

[Qwen3.5-9B-A2.6B](https://huggingface.co/Takenoko12345678/Sharpen-Qwen-3.5-9B-A2.6B-Preview)
was also retired on 2026-12-18. Its [W4A16 run](#four-card-portfolio-generation)
demonstrated variable expert widths and changing router sizes on four cards.
W6, W8, multi-row Prefill and Session were untested. Source metadata, the
fold check, deployment manifest and placement remain in
`.cache/rk1828/retired-records-20261218/sh`. The original input IDs,
outputs, release records and timings remain under
`portfolio-IXnbnS6P/bringup/{scratch/sh*.ids,results/sh-*}`.

The Qwen4-5B-Dense model card describes
pruning Qwen4-35B-A3B from 256 to 16 routed experts per layer, activating
all 16 with softmax weights alongside the shared branch, shrinking the
n-gram table and running a 29-step repair fine-tune. The gate still
weights the experts' outputs even though the active set is fixed.
Flag the [BF16 quality failures](#four-card-portfolio-generation) alongside
throughput. Retain the existing answers as diagnostic evidence.

### Other comparison limits

Gemma4-E4B's 8B
including embeddings and 4.5B effective parameters differ from a routed
expert count. Report actual resident bytes. At C512, Qwen4 does not
exercise its 2048-token selection budget. A 512-token Gemma local window
also will not demonstrate steady eviction on this sweep.

## Two separate comparisons

**Native path.** First try an existing model with the package's expected
runtime, number of cards, context, quantization and cache. Confirm what the
installed version accepts before running. The RKNNAI Qwen3.5-9B listing
specifies v1.1.0, two cards, W4A16, INT4 KV and 57,344 positions. Firefly
advertises packaged deployment. Neither a package listing nor a successful
server response establishes a direct Session measurement. Require a measured
`rknn3_session_run` request and first-token callback or equivalent verified
SDK timing. Label a server-only result separately. If a package cannot expose
the required inputs or policy, attempt a supported local conversion. Do not
change drivers, firmware or the installed runtime to make a benchmark pass.

**Matched path.** Pin checkpoint revision, text template, IDs, generation
policy, context, cards, decoder and head precision, group size and KV type.
Use W4A16 and W6A16 for complete generation. Compare W8A16 as a quality
control where feasible. Hold head precision fixed for a decoder-only
comparison and verify emitted types. Record core masks, host work and
graph counts when visible. A different head, context, KV, placement or
unknown quantization requires a clearly labelled configuration comparison.
Do not divide unrelated native timings to claim a framework speedup.
Compare the best independent implementation of each backend as an additional
deployment result. Do not pad with idle graphs to equalize the graph counts.

## Coverage

**2026-12-21, RKNN3 1.2.0.** See the [request ledger](../performance/context-scaling.md#release-coverage)
for exact lengths, caps and repeat counts. A precision cell records complete model
execution with at least one post-first token. It does not certify answer
quality, identical settings, or support by the latest runner. W denotes
eligible decoder weight bits with A16. C is compiled capacity and M is
rows per call. A dash means no recorded complete run.

| Model | SpecFerry W4 | W6 | W8 | Direct Session generation | Next distinction |
| --- | --- | --- | --- | --- | --- |
| [Qwen3.5-0.8B](../performance/context-scaling.md#packed-decoder-qualification-and-capacity) | C128, C512, C2048 | C128, C512, C2048 | C128, C512, C2048 | Local W4/6/8 C512 and W6 C2048 screen | W4 rewrite diagnostic. W8 C512 regular runner verified. C2048 screens only |
| [Qwen3.5-9B](#qwen35-9b-text-generation) | C128, C512, C2048 | C512, C2048 | C512, C2048 | RKNNAI W4, two cards, C57344 | Grouped M1 at C512. C2048 pipeline through 1920 inputs at all three precisions |
| [Qwen4-9B-A3B](../performance/context-scaling.md#qwen4-paired-workers-on-the-original-graphs) | C128, C512, C2048 | C128, C512, C1024, C2048 | C128, C512, C2048 | — | [Revised W6/W8 placement](../performance/context-scaling.md#revised-qwen4-placement-at-c2048) through 1920. Compact KV and joins at C512 only. [Session hold](whole-model-coverage.md#qwen4-9b-a3b-session) |
| [Gemma4-E4B](#gemma4-text-generation) | C128, C512, C1024, C2048 | C512, C1024, C2048 | C512, C1024, C2048 | Firefly W4, one card, C16384 | [M128 through C1024](../performance/context-scaling.md#gemma-width-capacity-and-placement) and [C2048 M1](../performance/context-scaling.md#e4b-near-capacity-retrieval) at all three |
| [Gemma4-12B](#resident-gemma4-12b-generation) | C512, C2048 | C512, C1024, C2048 | C512, C1024 | [Local W4, two cards, C1024 and C2048](#gemma4-12b-local-session) | [Paired widths](#one-weight-allocation-for-two-widths) at all three. Firefly C40960 still excluded |
| [Gemma4-14B-A4B](#larger-gemma-checkpoints) | C512, C1024, C2048 diagnostic | C512, C1024, C2048 | C512, C1024 | — | Grouped M1 at C512. W6/W8 recovered retrieval, both failed arithmetic |
| **Models measured** | **6** | **6** | **6** | **W4 4, W6 1, W8 1** | |

Qwen4 used a W6 output head at all three decoder precisions. The local 0.8B
Session sweep and the 12B Session also used W6 heads. Head precision
does not count as a W6 decoder. The 14B sweep changed head placement at W6/W8. A
manufacturer package running locally does not establish local conversion.

### Higher precision M1 controls

Four cards, C512, greedy meeting retrieval, 384 input tokens, output
limit 16, 12 actual tokens including EOS for both models. One request
per row. Use `specferry_rk1828_dense_generate PACKAGE IDS 16 1 --greedy`
with `--ranged-kv --requests` for packed E4B or
`--pipeline-delta --requests` for Qwen3.5-9B. The latter uses four prompt
stages and four CPU workers for the recurrent calculation.

| Model | Decoder and head | Setup s | Reset ms | TTFT s | Wall s | Output tok/s | Decode tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| Gemma4-E4B | W6 | 71.45 | 9.8 | 111.462 | 114.901 | 0.104 | 3.198 |
| Gemma4-E4B | W8 | 79.47 | 30.5 | 113.967 | 117.460 | 0.102 | 3.149 |
| Qwen3.5-9B | W6 | 102.29 | 18.0 | 33.060 | 36.932 | 0.325 | 2.841 |
| Qwen3.5-9B | W8 | 113.65 | 17.6 | 34.064 | 38.125 | 0.315 | 2.709 |

The two precisions returned identical IDs within each model. Qwen's
punctuation differed from the [W4 run](../performance/context-scaling.md#c512-runner-regression).
The W6/W8 times are single-run controls. They cannot establish quality
parity or a repeatable timing difference. See also the
[12B matched controls](#one-weight-allocation-for-two-widths).

### E4B higher precision Prefill

Four cards at C512, same 384-token meeting request as the M1 controls above.
Three M128 calls cover all 42 layers. The 24 KV owners use packed ports and
the 18 readers use separate ports. Decode uses the integrated packed M1
package. Each row reports medians over three warm requests, 12 outputs
including EOS at a limit of 16. Speedups use the single M1 controls and
exclude setup and reset. Head placement also changed.

| Decoder and head | Setup s | Reset ms | TTFT s | Wall s | Output tok/s | Decode tok/s | First Decode step s | TTFT / wall speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| W6 | 137.24 | 32.3 | 8.862 | 13.473 | 0.891 | 2.390 | 1.307 | 12.58× / 8.53× |
| W8 | 154.92 | 34.2 | 8.436 | 13.168 | 0.911 | 2.327 | 1.324 | 13.51× / 8.92× |

All six answers matched M1 token for token. Both widths answered 42 on
the 23-token arithmetic check. With one forced continuation token, relative
L2 errors against M1 for final hidden state / live KV were 0.539% / 0.424%
at W6 and 0.474% / 0.423% at W8. The first Decode step accounts for about
one second more than a subsequent step. This comparison does not isolate
the cause. Keep short-tail checks separate.

### Optimization coverage

Read each row as evidence across configurations. Features on the same row
may have run separately. **Pilot** means measured with an experimental
runner. **Partial** means a component, diagnostic or incomplete request.
**Open** means no validated end-to-end use. State-specific methods apply
only to models with the corresponding state.

| Model | KV or state transfer | Grouped attention IO | Multi-row Prefill and M1 Decode | Prompt pipeline | Vocabulary head |
| --- | --- | --- | --- | --- | --- |
| [Qwen3.5-0.8B](../performance/qwen35-performance.md) | Device state buffer swap | Different layout, one decoder graph | Partial, mixed M16/64/128 at C128 on repeatability hold | No cross-card stages | Eight cores, direct input except W8 C512 host handoff |
| [Qwen3.5-9B](../performance/context-scaling.md#c512-runner-regression) | Incremental KV, threaded FP32 recurrence | All eight M1 attention layers at C512 | Partial, M64/128 samples | Four stages, C512 and C2048 | Four slices |
| [Qwen4-9B-A3B](../experiments/qwen4-phase-handoff.md) | Incremental and compact KV, direct row handoff, joined pairs | Compact outputs only | Partial, selective wide trial without a repeatable request win | Paired stages | One head on last card |
| [Gemma4-E4B](../performance/context-scaling.md#resident-prefill-and-short-tails) | Incremental KV, 24 owners and 18 readers | M1 all, M128 owners only | All 42 layers wide, C512 and selected C1024 with M1 tails | Serial layers | Four slices |
| [Gemma4-12B](#one-weight-allocation-for-two-widths) | Incremental KV, 48 owners | Both widths at W4/W6/W8 | All 48 layers at both widths. [M1 tails tested at all three precisions](../performance/context-scaling.md#precision-and-tail-coverage) | Serial layers | Four slices, eight on earlier W4 |
| [Gemma4-14B-A4B](#larger-gemma-checkpoints) | Incremental KV, 30 owners | C512 M1, W4 diagnostic | W6 C512 M128 all 30 layers, Prefill only confirmed. NPU index path held | Serial M1 | Four slices |

A single decoder graph does not imply grouped IO. Head slices do not
prove parallel execution. Gemma has no DeltaNet update. Dense layers have
no routing work. Packed expert computation need not skip inactive experts.
The E4B reader accuracy hold applies to grouping the wide reader ports,
not to the [working separate-reader path](../experiments/gemma-prefill.md).

#### Feature transfer review

December 21. The following table counts **whole-model executions** by
feature. A numeric C is the largest exercised context. A feature used in a
short control does not automatically transfer to the long request. Full
qualification still requires the [acceptance checks](whole-model-coverage.md#acceptance-record).

| Path | W4 | W6 | W8 |
|---|---|---|---|
| 0.8B packed M1 | C2048 diagnostic | C2048 | C2048 |
| 0.8B mixed-width Prefill | No qualified path | Repeatability hold | No qualified path |
| 9B grouped M1 with pipeline | C512 | C512 | C512 |
| 9B wide recurrent and attention | Sample | Sample | Sample |
| Qwen4 paired workers | C2048 | C2048 | C2048 |
| Qwen4 compact KV plus adjacent joins | C512 | C512 | C512 |
| Qwen4 sustained wide Prefill | No qualified win | No qualified win | No qualified win |
| E4B M128 with M1 tails | C1024 | C1024 | C1024 |
| 12B shared M128/M1 with tails | C2048 | C2048 | C1024 |
| 14B grouped M1 | C512 diagnostic | C512 | C512 |
| 14B wide expert path | Deferred | Device hold | Deferred |

Of these eleven feature targets per precision, five W4 and seven each at W6 and W8
have non-diagnostic whole-model execution evidence including short runs.
W4 has two further diagnostic executions. Multiple rows may share a run.
Do not use these engineering counts as a formal acceptance rate.

**Grouped ports.** The 9B C512 pipeline returned the same 64-input IDs
as the original at each precision. Its 384-input IDs also matched the
corresponding C2048 controls. The latter comparison changes capacity.
All three C512 64 → 12 controls and candidates ran three times. Median
TTFT fell from 5.04 to 4.28 s (W4), 5.93 to 5.44 s (W6) and 6.15 to
5.56 s (W8). Decode rose from 3.43 to 3.81, 2.84 to 3.03 and 2.71 to
2.92 tok/s. See `K/n*-64` and `V/a*-window` in the
[ledger archive](../performance/context-scaling.md#release-coverage). The 11/15/15
synthetic graph samples at W4/W6/W8 do not validate a wide pipeline.
For 14B the grouped 64/384 runs completed once. W6 and W8 agreed with
the original 64-input answer, while [W4 diverged at output seven](#larger-gemma-checkpoints).
The original 384-input W6/W8 controls had a higher cap.

**Qwen4 C512.** Compact KV, joins and their combination each matched
1,024 snapshot files and both output IDs at 39/2 against the corresponding
paired control. At 64/6 all three repeats matched the six-token prefix.
The later full-answer comparison follows the short screen. Entries give
medians with ranges for TTFT and Decode. Raw controls, ranges and setup
are under `feature-1414/validation/{evidence,results}/q{4,6}-*`.

| Decoder and path | TTFT s | Wall s | Output tok/s | Decode tok/s |
|---|---:|---:|---:|---:|
| W4 compact | 3.155 [3.107–3.162] | 4.835 | 1.241 | 2.961 [2.934–2.975] |
| W4 joins | 3.185 [3.141–3.231] | 4.895 | 1.226 | 2.892 [2.877–2.923] |
| W4 both | 2.877 [2.865–2.913] | 4.533 | 1.324 | 3.020 [3.008–3.081] |
| W6 compact | 3.134 [3.122–3.163] | 4.962 | 1.209 | 2.759 [2.736–2.761] |
| W6 joins | 3.187 [3.186–3.197] | 5.057 | 1.186 | 2.684 [2.671–2.688] |
| W6 both | 2.910 [2.896–2.921] | 4.668 | 1.285 | 2.822 [2.799–2.856] |

**C512 answer confirmation.** Paired workers with compact KV and adjacent
DeltaNet joins matched the paired control on both prompts for W4 and W6.
Each of three greedy runs per input ended at EOS after 13 tokens with a
cap of 16. Every request recorded a reset (0.330–0.372 s), excluded from
generation. The control and combined columns are medians from separate
runs. The comparison measures both changes together.

| Decoder | Input | TTFT s, paired → combined | Reduction | Decode tok/s, paired → combined | Gain |
|---|---:|---:|---:|---:|---:|
| W4 | 64 | 3.386 → 2.886 | 14.8% | 2.799 → 3.063 | 9.4% |
| W4 | 384 | 17.625 → 14.763 | 16.2% | 2.797 → 3.036 | 8.5% |
| W6 | 64 | 3.436 → 2.898 | 15.6% | 2.598 → 2.844 | 9.5% |
| W6 | 384 | 17.808 → 14.983 | 15.9% | 2.597 → 2.821 | 8.6% |

See `B/q{4,6}-short` and `J/q{4,6}-combined` in the
[archive key](../performance/context-scaling.md#release-coverage). Keep the 193-input
rewrite and larger capacities on their own schedules. The joined control
does not establish equivalence beyond the observed EOS.

### Checkpoint and fixture evidence

The [host reference](../../../tools/reference/rk1828_portfolio.py) supports
`--check-shapes` on local safetensors header sidecars (one JSON map per
shard, without metadata) and `--greedy-ids FILE` on complete verified
checkpoints. Use one space-separated ID sequence per line. The initial revisions were Qwen3.5-9B `c2022362`, Gemma4-E4B `4ecc2ba6`,
Qwen4-5B-Dense `a24cf04e`, Gemma4-8B-A4B `178c7be6` and
Qwen3.5-9B-A2.6B `7f356b74`. The latter's config describes placeholder experts.
Actual layers have 101–128 router rows, 28,160 neurons per layer and
eight selected experts per token. Widths range from 1 to 512. Padding
to each layer's largest expert would store 2.055 times as many routed
neurons. The original reference kept the individual widths. All five loader and cache
interfaces passed a two-step shape fixture using sparse, zero-filled
parameter files and the original structural metadata. Do not score the
fixture as a prediction.

For Huihui, a preliminary FP32 host replay using actual layer 0 and
embedding rows compared 27 tokens against 26 plus a cached continuation.
The final hidden row differed by at most 2.01e-5 and the final top-eight
expert IDs matched. Of 32 experts, 29 participated. Selected weights
summed to 0.992–1.008 after applying the learned per-expert multipliers.
Preserve those multipliers and both branch normalizations when exporting.
The two Huihui compiler checks used actual weight ranges, tanh-approximated
GELU and one input row. The Qwen3.5-9B-A2.6B shared path used the verified first
layer and SiLU. None covers complete routing or RK1828 execution.

Qwen4-5B layer 0 initially used preliminary checkpoint ranges. Both exports
specify 16 routed experts, 16 active, softmax and a separate shared
branch. Reconstructing those operations from each ONNX initializer set
on four deterministic FP32 rows gave maximum absolute error 2.33e-6
against the Transformers block. This checks the layout before quantization.
It does not check compiled arithmetic, the final head or the next token.
The 24 layer tensors in each export and the mixer matched the verified
first shard byte for byte. The [input exporter](../../../tools/deploy/export/rk1828/qwen4_inputs.py)
produced a 1,921,536 × 128 table with exact boundary rows across four
shards, plus exact token-table boundary rows. Layer 1 used that verified
file directly. Existing PLE projections and convolution, the two-core
residual mixer and eight-core W6 full vocabulary head also compiled.
The latter belongs to the general graph path. It is distinct from the
small Session diagnostic head. The full SpecFerry run below supersedes
the initial conversion checks.

### Four-card portfolio generation

Use explicit greedy selection, one request at a time, and C128. The timed
invitation has a 64-token output limit. Report medians of three requests,
including the first after loading. Setup and reset are excluded from wall
time. Qwen3.5-9B-A2.6B reset was not timed individually. Record
arithmetic as a separate diagnostic. These runs use general RKNN3 graphs.

| Decoder | Input/output | TTFT (s) | Wall (s) | Output (tok/s) | Decode (tok/s) | Setup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-5B-Dense (all-expert control, BF16 quality failures), W4A16, W6 head | 62/46 | 4.187 | 24.467 | 1.880 | 2.219 | 118.23 |
| Qwen3.5-9B-A2.6B W4A16 | 51/27 | 18.756 | 28.811 | 0.937 | 2.586 | 148.61 |

The retired Qwen4-5B package kept all 16 routed experts and the shared branch. The 94-graph deployment
reuses the four workers per card, device rows, ranged KV and single-row
Prefill pipeline. All three invitation outputs matched to EOS, including
the requested time. Reset took about 0.109 s. On a separate 37-token
arithmetic request, BF16 answered 16 and the board answered 15 for 6 × 7.
Two rephrasings produced 10 on BF16. The model card describes arithmetic
errors after pruning. Keep these quality failures separate from timing and
do not treat matching format as token parity.

**Qwen4-5B-Dense everyday questions, 2026-12-17.** A host BF16 diagnostic
used eight paired Chinese and English prompts, independent greedy requests,
reasoning off and a 64-token limit. Manual review counted 7/16 semantically
correct answers. Both languages passed whale classification, meeting location
extraction and identifying missing information. Only English preserved all
requested details in a meeting message. Both languages failed the capital
of Japan, condensation, blind carbon copy and translation tasks. The English
whale answer used a sentence despite the category-only instruction. Four
responses hit the token limit. This small sample measures neither a general
benchmark score nor the effect of RK1828 quantization.

The retired Qwen3.5-9B-A2.6B exporter aligned each layer's largest expert
width to 32 channels. It zero-padded gate and up independently, then padded
the corresponding rows of the transposed down projection. It kept
the actual router count and normalized the eight selected probabilities.
The first two-dimensional input was rejected by the toolkit. The packed
operator takes a three-dimensional batch, sequence and hidden tensor.
On 26 prompt tokens, switching from uneven experts to this representation
with the C++ recurrent update gave hidden relative L2 errors of 5.07e-7
after layer 3 and 7.85e-7 after layer 39 before quantization. The
package contained 74 graphs,
including one vocabulary slice per card, with 10.46 GB of compiled weights.
The largest planned core allocation including reserves was 473.5 MiB.
The original runner used
serial single-row calls and host state. Arithmetic matched all three
BF16 output IDs for 42 and EOS. All three invitations matched to EOS
and gave the requested time. The two models use different prompt templates,
output lengths and scheduling. The timing difference does not isolate MoE cost.

### Qwen3.5-9B text generation

Export all 32 layers from verified weights using the [dense adapter](#dense-text-adapters).
Use C128, W4A16, one core per graph, four vocabulary slices and the BF16
embedding table. Use the [Qwen3.5 packager](../../../tools/deploy/export/rk1828/qwen35_dense_package.py).
Each RK1828 owns eight consecutive layers and a quarter of the vocabulary.
The 60 graphs comprise 24 projection and residual pairs, eight attention
graphs and four head graphs. Compiled weights total 4.59 GB. The largest
planned core uses 186 MiB. Each card budgets 1,888 MiB including reserves.
The RK3588 reads embedding rows, updates FP32 recurrent states, packs KV
and selects the highest score over the four vocabulary slices.

Use `specferry_rk1828_dense_generate PACKAGE IDS 72 3 --greedy --compare-pipeline`
for the invitation comparison. The [runner](../../../framework/models/text/rk1828/runner.rs)
uses the decoder and chat stop IDs 248044 and 248046. A single deployment
keeps placement, graph widths and worker count constant. After a full-write
warm-up, reverse the five schedules on the second of three passes. Each
request resets the convolution, recurrent state and KV history. Check final
host state and output IDs against the warm-up outside request timing.

- Full blocks until each input row has traversed all four cards. Ranged
  keeps this order and sends only one new KV stripe after initialization.
- Threaded adds the existing four-thread DeltaNet routine to Ranged for
  both phases. The SiLU output gate stays specific to Qwen3.5.
- The [pipeline](../../../framework/models/text/rk1828/model/pipeline.rs)
  overlaps consecutive prompt rows across four ordered workers, one per
  card. Each owns its own graphs and history. PipelineDelta additionally
  shares one four-thread team during Decode. All schedules wait for the
  current prediction before starting another Decode step.

**2026-12-17, RKNN3 1.2.0, W4A16, greedy invitation to EOS.** Three warm
requests per schedule. Parentheses give the observed range around the
median. Use `--pipeline-delta` for the lowest median request time or
`--parallel-delta` for serial execution with four CPU threads. The direct
serial runner is independent of the four-worker comparison harness.

| Schedule | In/out | TTFT (s) | Wall (s) | Output (tok/s) | Decode (tok/s) | Reset and validation (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 51/36 | 15.956 (15.917–15.981) | 27.774 | 1.296 | 2.962 (2.959–2.984) | 9.40 |
| Ranged | 51/36 | 12.641 (12.634–12.696) | 22.054 | 1.632 | 3.718 (3.696–3.728) | 8.47 |
| Threaded | 51/36 | 12.348 (12.305–12.367) | 21.520 | 1.673 | 3.818 (3.798–3.822) | 10.65 |
| Pipeline | 51/36 | 3.580 (3.521–3.604) | 13.121 | 2.744 | 3.661 (3.646–3.732) | 10.69 |
| PipelineDelta | 51/36 | 3.564 (3.499–3.671) | 12.903 | 2.790 | 3.789 (3.737–3.791) | 4.23 |
| [Native Session](#native-session-deployment) | 51/39 | 0.264 (0.264–0.267) | 1.632 | 23.899 | 27.777 (27.771–27.841) | 0.90 |

The four-card C128 setup took 94.22 s. The stored two-card C57344 Session
result used INT4 KV and 29.66 s setup. Input IDs matched exactly. The
answers diverged at generated token four, after the greeting. Both invited
the neighbor to dinner tomorrow at 7 pm and mentioned lasagna. The separate
26-token arithmetic prompt returned 42 and EOS on both backends and BF16.
Every SpecFerry schedule matched all 36 invitation IDs, the final host KV
and mask buffers, convolution taps and recurrent states bit for bit. This
check excludes private Session state and intermediate device buffers.

Ranged writes increased Decode by 25.6% over Full. Four CPU threads added
2.7% over Ranged. Overlapping prompt rows cut TTFT by 3.53× relative to
Ranged. PipelineDelta reduced wall time by 2.15× over Full. Its TTFT was
13.51× the native TTFT and native Decode was 7.33× faster. Card counts,
KV precision, context capacity and generated sequences differ. Use the
ratios as deployment comparisons. Isolating the remaining cost requires
matched history and independent layer timings.

### Gemma4 text generation

The E4B results below describe the original single-row implementation.
See [causal Prefill and grouped ports](../experiments/gemma-prefill.md) for the
four-card M16 and M48 comparisons, including the shared-reader accuracy check.

Use the verified E4B checkpoint with the
[layer exporter](../../../tools/deploy/export/rk1828/dense.py) and
[endpoints](../../../tools/deploy/export/rk1828/dense_io.py). Export one row at C128
and W4A16, one core per graph. The [packager](../../../tools/deploy/export/rk1828/gemma4/package.py)
places consecutive layers and one vocabulary slice per card. E4B has 47 graphs including the per-layer projection. The 8B-A4B
checkpoint has 34 graphs and no per-layer embeddings. Both run sequentially
across four cards. Embedding row reads, model execution, KV updates, host
transfers and greedy selection are timed. The full embedding files stay on disk.

The [runner](../../../framework/models/text/rk1828/runner.rs) accepts
`PACKAGE IDS 72 3 --greedy` for three independent invitations. Add
`--ranged-kv` to initialize every graph's full history at position zero
and update a single row thereafter. At position p, a producing layer needs
row p−1 because its graph appends p internally. E4B's shared readers need
row p from their producer. With `--compare-kv`, one full-write request
precedes the three ranged requests and their output IDs must match.

The retired [Gemma4-8B-A4B](https://huggingface.co/huihui-ai/Huihui4-8B-A4B)
is a 32-expert derivative of Gemma4-26B-A4B-it. Its [expert adapter](../../../tools/deploy/export/rk1828/gemma4/moe.py)
evaluates all 32 projections and combines only the selected eight, retaining
the learned scales, GELU and separate dense branch. This measures a dense
implementation of sparse routing. RKNN3 rejected broadcast Equal during
offline code generation. For integer expert IDs 0 through 31, the mask
`max(0, 1 − abs(i − j))` gives exactly the same indicator. Before quantization,
four embedding rows per layer gave a maximum relative L2 error of 4.01e-7
against the reference expert block over all 30 layers. The [FP32 replay](../../../tools/reference/rk1828_dense.py)
of the actual 27-token arithmetic prompt checked all 30 layers against
full-prefix Transformers. Final hidden relative L2 was 1.42e-6 and final
key and value relative L2 were both 1.67e-6.

**RK1828, 2026-12-17, W4A16 text generation.** Medians are per metric.
Setup and reset are separate. E4B used a fresh process for each mode.
8B-A4B ran one full control then three ranged requests under one setup.
The Session row reuses the warm [native measurement](#native-session-deployment).

| Model and KV policy | Cards | Context | Runs | In/out | TTFT (s) | Wall (s) | Output (tok/s) | Decode (tok/s) | Setup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E4B full | 4 | 128 | 3 | 48/57 | 40.027 | 87.775 | 0.649 | 1.172 | 68.38 |
| E4B ranged | 4 | 128 | 3 | 48/57 | 13.952 | 30.613 | 1.862 | 3.356 | 68.54 |
| E4B Session | 1 | 16384 | 3 | 48/57 | 0.173 | 1.291 | 44.16 | 50.15 | 16.30 |
| 8B-A4B full | 4 | 128 | 1 | 52/32 | 28.049 | 45.463 | 0.704 | 1.780 | 69.00 |
| 8B-A4B ranged | 4 | 128 | 3 | 52/32 | 13.483 | 22.034 | 1.452 | 3.625 | shared |

All six E4B invitations matched the native Session prompt and all 57 generated
IDs through EOS. Arithmetic returned 42 and EOS (23/3). Ranged KV cut TTFT
by 65% and increased Decode by 2.86×. Reset and validation took 8.96 ms
with ranged KV. The initial full-write build did not separate reset from
validation or log their duration. Session still had 80.5× lower TTFT and
14.9× higher Decode. Different card counts, graph widths and context
capacities preclude attributing that residual gap to one mechanism.

8B-A4B generated identical IDs through EOS on all four requests. Ranged
KV reduced TTFT by 52% and increased Decode by 2.04× against the single
control. Reset and validation took 9.35 ms for the control and 12.01 ms
for the ranged median. Agreement across KV modes only checks the transfer
change. The invitation said tonight instead of tomorrow and mixed Korean
and English. Arithmetic returned 134 (27/4), versus 36 on BF16 for 6 × 7.
The source checkpoint already made errors. The additional differences on
the board remain unexplained. Use these numbers for timing diagnostics only.

### Larger Gemma checkpoints

2026-12-17. Gemma4-12B-it joins the dense comparison. Gemma4-14B-A4B replaces
8B-A4B. Keep earlier measurements as history only. The [14B author](https://huggingface.co/blascotobasco/Gemma-4-14B-A4B-Heretic-v2)
reports residual arithmetic problems after fine-tuning. Include arithmetic,
the invitation and meeting retrieval on BF16 before judging board accuracy.

The header checks used Transformers on the meta device, including the tied
head. Layer construction and C512 rotary shapes passed at layers 0, 5 and
the last layer. No numerical equivalence or throughput follows from this.
The M1 paths support W4A16 at C128 or C512 and W6A16/W8A16 at C512.
Use the existing `dense` and `dense_io` exporters, then `gemma_package`
with `--variant 12b` or `--variant 14b-a4b` and the same `--capacity`.
The 12B global layers have one 512-wide KV head, the 14B global layers
have two. Both use eight 256-wide local KV heads, own their history and
have no per-layer embedding. Packed MoE computes all 64 expert projections
and accumulates only eight. Wide Prefill remains unqualified for 14B.

**14B diagnostic, 2026-12-18.** Four-card W4A16 C512 M1 with 30 decoder
graphs and four head shards. Planned peaks including the card reserve were
3132 MiB per card and 380 MiB per core. Greedy decoding used the same
prompt IDs and stop IDs as BF16. Rates exclude setup and reset.

| Prompt and KV sync | Input / output | TTFT s | Wall s | Output tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arithmetic, full | 23 / 32 | 35.913 | 85.140 | 0.376 | 0.630 |
| Arithmetic, ranged | 23 / 32 | 10.944 | 24.648 | 1.298 | 2.262 |
| Invitation, ranged, two identical sequences | 48 / 25 | 21.422–21.510 | 32.113–32.150 | 0.778 | 2.245–2.256 |
| Meeting, ranged | 384 / 64 | 164.175 | 192.119 | 0.333 | 2.254 |

Full then ranged sync produced identical arithmetic IDs in one process.
The observed 3.59× Decode ratio includes possible order effects. Both
repeated the correct equation up to the limit. The invitation reached EOS
but omitted the greeting. For retrieval the output copied all 18 question
tokens, repeated `<thought>` seven times and exhausted the limit. BF16
reached EOS in 21, 48 and 16 tokens respectively, including extra commentary
on the first two and the correct Friday, 3 PM, Room 204 on the third.
All three board responses diverged from BF16 at the first token. Only
arithmetic has a full-sync control. Keep retrieval out of speed rankings.

Setup took 80.54, 90.76 and 90.33 s respectively. Reset and validation
took 11–41 ms. Four cards passed delayed release. The board root below
contains `cpu2-0732/evidence/{quality.json,reference14.json,halt}` and
`cpu2-0732/results/m14-*`. The quality hold stopped the series before
12B M128 expansion. Real 12B W4A16 packed layers 0 and 5 compiled on
fpga02 under `~/models/SpecFerry/work/cpu2-0732/g12`.

**14B first-token diagnosis.** On the same 384-token prompt, full and
ranged KV both predicted `user` (2364). Hidden outputs matched bitwise
at positions 0, 1, 15, 127, 255, 359, 382 and 383 in all 30 layers.
The instrumented full/ranged TTFTs were 599.836/163.589 s in that order,
one prediction each, with 88.69 s shared setup and 11/37 ms resets.
These samples cover the prefix only. The diagnostic does not measure Decode.

For the last prompt position, W4A16 versus BF16 hidden cosine was 0.999
after layer 0, 0.985 after 11, 0.944 after 17, 0.821 after 23 and 0.858
after 29 (zero-based). Applying the original BF16 norm and head to the
board state still selected 2364. The BF16 reference selected 100 and
ranked 2364 thirteenth. On the host, FP32 with the exporter's packed
expert computation selected 100 with final cosine 0.988. Investigate
decoder quantization and compiled operators before changing KV or the
head. The host control changes precision as well as expert execution
and cannot identify the responsible operator. See `resume-gemma-01`
under the board root, especially `results/m14-prefix` and
`evidence/{analysis14,packed-comparison}.json`.

The December 19 W6 capture used the same 384 inputs and selected 100.
At the final prompt position, layer 29 hidden cosine against BF16 rose
from 0.858 to 0.959 and relative L2 fell from 52.8% to 29.2%.
This checks one prefix, without establishing general answer quality.
See `.cache/rk1828/c512-1019/evidence/prefix.json`.

**14B precision comparison, 2026-12-18.** Same C512 prompt IDs, M1,
ranged KV and greedy stop policy as W4. Compile every decoder and head
at the selected precision. Use `gemma_package` with `--variant 14b-a4b`,
`--capacity 512` and `--precision w6a16` or `--precision w8a16`.
The 8/7/8/7 decoder split leaves one core each on cards 1 and 3
(zero-based). Each holds two head shards. W4 used one head per card,
so W4 comparisons also change placement.

| Precision | Prompt | In/out | Setup s | TTFT s | Wall s | Output tok/s | Decode tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W6A16 | Arithmetic | 23/32 | 101.63 | 13.550 | 31.104 | 1.029 | 1.766 |
| W8A16 | Arithmetic | 23/12 | 122.71 | 14.152 | 20.673 | 0.580 | 1.687 |
| W6A16 | Invitation | 48/36 | 116.65 | 27.011–27.204 | 46.908–46.916 | 0.767 | 1.759–1.776 |
| W8A16 | Invitation | 48/60 | 142.86 | 28.182–28.259 | 63.004–63.095 | 0.951–0.952 | 1.694 |
| W6A16 | Meeting | 384/16 | 117.24 | 207.977 | 216.423 | 0.074 | 1.776 |
| W8A16 | Meeting | 384/16 | 143.76 | 217.213 | 226.026 | 0.071 | 1.702 |

Invitation IDs repeated twice at each precision. Both included tomorrow
at 7 pm. W6 emitted a stray channel delimiter and W8 added a preamble.
Each other case ran once. Reset and validation took 11–43 ms. Both
retrievals matched BF16 through EOS. W6 rephrased the arithmetic as
addition and hit the limit. W8 stopped without answering. Prefer W6 for
follow-up on this checkpoint. One correct lookup does not qualify broader
quality. The comparison cannot isolate router, quantizer or compiler effects.

**Gemma4-14B-A4B W4 meeting retrieval, December 20.** The original C512
M1 runner already failed the 64-token meeting lookup before port grouping.
The prompt requested only Friday, 3 PM and Room 204. All three baseline
repeats produced the same incomplete answer, “user replied with the same
information as the prompt. The user is not able”. The grouped run instead
produced “user replied with the same information. The lab meeting is Friday
at 3”. Both hit the 16-token cap. The first differing ID was output 7
(618 versus 236761). The grouped six-token prefix check missed that change.
At 384 inputs the two W4 paths agreed but both echoed the question.
W6 and W8 returned the requested facts in the 64-token comparison and
in the grouped 384-token runs.
Keep W4 timing as diagnostic evidence. This comparison cannot establish
the cause of the divergence. Reassess W4 suitability separately from
baseline performance. Evidence under `.cache/rk1828/` includes
`coverage-2304/results/m4-64` and `feature-1414/validation/results/b4-window`.

**Admission for this placement only.** The two packages contain 11.01
and 14.23 GiB of compiled weights. W6 peak core/card plans were 438.4
and 3941.8 MiB. W8 exceeded the defaults. All 32 initialized nodes had
at least 614.5 MiB free. Require at least 64 MiB above each planned core
and check the 5083.70 MiB warm DDR baseline per card. The W8 plan used
545.1 MiB at most per core and 4771.6 MiB per card including 768 MiB
reserve. Its offline 550/4800 MiB ceilings do not authorize loading on
their own. Other plans retain the original 512/4083 limits.

Embedding rows are read on demand. W6's arithmetic run had a sampled
process high-water mark of 293.5 MiB and a host available-memory drop
of 602.3 MiB. W8 required that control, at least 12 GiB host availability
before loading and a 4 GiB stop threshold during execution. Measured W8
minimum availability exceeded 13.9 GiB. All runs passed delayed release.
The board root's `gemma14-precision-1216` holds the budget, node query,
answers and raw samples. fpga02 retains both packages under
`~/models/SpecFerry/work/gemma14-precision-1216`.

**12B text reference.** Google BF16 on fpga02 answered all three greedy
prompts and stopped at EOS. The 23-token arithmetic prompt produced 42
in seven tokens. The 48-token invitation produced 56 tokens with a greeting,
the time and a reason. The 384-token lookup returned Friday, 3 PM, Room 204
in 16 tokens. Counts include control tokens. The board inputs match these
prompt IDs exactly. The reference and conversion used a verified checkpoint
copy on NUMA node 1 after a corrected ECC event on the build host.
The board retained the reference IDs and the deployed M1 package across
the build host reboot.

**12B board generation.** Four RK1828 cards each held 12 layers and a quarter
of the output vocabulary. The C512 W4A16 package peaked at an estimated
320.3 MiB per core. Both phases use one row per graph call. The runner
initializes all KV inputs on the first token, then writes either all 511
slots or just the newly appended row. Across 40 local and eight global
layers this changes the logical KV input payload from 447.125 to 0.875 MiB
per subsequent step, excluding new KV outputs and other traffic. These are
tensor sizes, not PCIe counter readings.

The arithmetic runs shared one 94.02 s setup. Full sync ran first and
ranged sync second. Both matched all seven BF16 IDs. The observed 3.65×
request speedup includes possible run-order effects. The check does not
establish bitwise KV equality.

| Prompt and KV sync | Input / output | TTFT s | Wall s | Output tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arithmetic, full | 23 / 7 | 56.005 | 70.817 | 0.099 | 0.405 |
| Arithmetic, ranged | 23 / 7 | 15.643 | 19.393 | 0.361 | 1.600 |
| Invitation, ranged, median of three | 48 / 58 | 30.719 | 66.411 | 0.873 | 1.595 |
| Meeting, ranged, once | 384 / 16 | 233.279 | 242.789 | 0.066 | 1.577 |

All three invitation runs returned identical IDs through EOS. The 36-word
invitation met the requested greeting, time and reason. The lookup answered
“Friday at 3 PM in Room 204.” It hit the 16-token cap before EOS. Both
answers differed in wording from BF16. These are prompt checks only.
Invitation and retrieval setup took 101.94 and 103.89 s respectively.
Reset and validation took 24–69 ms per request, outside generation timing.
The board root below contains `run-2008/evidence/quality.json` and
`run-2008/results/{check,invite,meeting}`. All four devices passed release.
TTFT consumed 96.1% of the retrieval wall time.

**12B fixed-row Prefill.** The C512 path
packs the causal mask and rotary inputs with each row, with no per-layer
embedding. K and V together use all 16 lanes for local attention and two
lanes for global attention. Only valid outputs enter history. A layer
staying on M1 processes the live rows in order. A layer switching to M1
refreshes its full history once, then resumes incremental synchronization.

The 385-input plus one forced Decode check used randomly initialized
Transformers layers with reduced hidden and FFN widths, retaining the real
KV geometry. Four M128 calls versus M1 gave a maximum FP32 absolute
error of 3.51e-5 or less for hidden outputs and 2.39e-6 or less for KV.
Separate full-size, random-weight RKNN3 W4A16 builds of layers 0 and 5
confirmed the packed M128 port layouts. The compiler plans imply the
following estimates with the measured M1 package and 768 MiB per-card
reserve. The estimates do not qualify any device run.

| C512 placement | MiB per card | Peak MiB per core | Capability |
| --- | ---: | ---: | --- |
| 12 M128 layers per card, no M1 | 2817 | 315 | TTFT only, including final selection |
| M1 plus 2 M128 layers per card | 3246 | 346 | First mixed generation check |
| M1 plus 6 M128 layers per card | 3876 | 478 | Candidate after state validation |
| M1 plus 7 M128 layers per card | 4033 | 478 | Only 50 MiB to the planning threshold |
| M1 plus all 12 M128 layers per card, four head slices | 4831 | 617 | Rejected with this placement |

**12B measured results, 2026-12-18.** Four cards, W4A16 C512, greedy.
The mixed placements add M128 graphs at layers 0 and 5 or 0 through 5
within each 12-layer card partition. All 48 M1 graphs stay resident.
The original full M128 placement omitted M1. See the later
[resident results](#resident-gemma4-12b-generation) for complete answers.
Figures below count loading separately.

| M128 layers | Input / output | Setup s | TTFT s | Wall s | Output tok/s | Decode tok/s | First Decode s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0, earlier ranged M1 | 384 / 16 | 103.89 | 233.279 | 242.789 | 0.066 | 1.577 | — |
| 8 | 384 / 16 | 120.36 | 199.660 | 209.640 | 0.076 | 1.503 | 1.037 |
| 24 | 384 / 16 | 150.84 | 130.377 | 141.183 | 0.113 | 1.388 | 1.590 |
| 24 | 385 / 16 | 152.05 | 131.719 | 142.440 | 0.112 | 1.399 | 1.577 |
| 48 | 384 / 1 | 98.59 | 10.893–10.929 | 10.893–10.929 | 0.092 | — | — |
| 48 | 385 / 1 | 104.30 | 14.259–14.287 | 14.259–14.287 | 0.070 | — | — |

The 384/16 runs matched all generated IDs and reached the output limit.
The 24-layer placement reduced generation time by 1.72×. Its remaining
14 Decode steps after the first averaged 1.519 tok/s. The first step
includes history refresh. The 48-layer runs repeated twice per length
and predicted the same channel marker (100). The 21.38× TTFT ratio at
384 does not establish answer quality or generation throughput. The
385th input required a fourth block, increasing median TTFT by 30.8%.
The mixed 385/16 run matched the 384/16 IDs. Each mixed length ran once.
Reset took 18–67 ms across these new runs. Including setup, the 384/16
M1 and 24-layer paths took approximately 347 and 292 s respectively.

On a 23-token prompt followed by forced ID 100, the mixed and M1 paths
predicted 100 then 45518. For the 8/24-layer placements, relative L2
errors versus the co-resident M1 path were 0.508/0.328% for last-layer
hidden rows and 0.847/0.537% for live KV. Both generated the same seven
arithmetic IDs as the original M1 through EOS. These checks cover short
history only. No claim of state equality follows from matching IDs.
See the board root's `resume-gemma-01/results/{mixed-*,half-*,wide-*}`
and `evidence/snapshot*/errors.json`. The new fpga02 layers are under
`~/models/SpecFerry/work/resume-gemma-01/g12`, including links to the
two original verified pilot layers.

Export from the verified 12B checkpoint using
`python -m tools.deploy.export.rk1828.gemma_rows CHECKPOINT INDEX OUT/layer-NN --rows 128 --packed --precision w4a16`.
Keep the layer JSON, both graph files and `attention/tmp/model_report.html`.
On the same filesystem as the verified M1 deployment, stage the first
mixed candidate with
`python -m tools.deploy.export.rk1828.gemma_unified_bank BASE OUT NEW --rows 128 --packed --layers 0 5 12 17 24 29 36 41`.
For a full wide first-token test replace the layer list and its flag with
`--prefill-only` after all 48 layers compile. M64 is an unmeasured fallback.
Check the actual combined plan, deployment integrity and host budget.
Under board supervision use
`specferry_rk1828_gemma_generate --unified NEW IDS LIMIT REPEATS --greedy`.
Prefill-only requires limit 1 and yields no Decode rate. For mixed runs,
`--audit FORCED_ID OUTPUT` records per-layer hidden states and live KV for
M1 and mixed execution before timing. Compare them separately. The audit
does not certify equality. Preserve the original M1 control because
joint placement can move graphs between cores.

Offline reports, placement fixtures and test logs are under
`m128/evidence` in the board root below. The build host keeps the isolated
code snapshot under `work/gemma12-rows/code`. Synthetic graphs are never
deployment inputs.

#### Resident Gemma4-12B generation

2026-12-18. Four RK1828 cards, W4A16 C512, greedy. Each card holds
12 consecutive M1 layers. Adding 11 packed M128 graphs leaves one
serial layer per card (11, 23, 35 and 47). Adding all 12 requires a
different head layout. Split the vocabulary into eight contiguous
32,768-token projections, two per card. The 48 M1 and 48 M128 graphs
then fit together. There is no assumed sharing of weights or workspace.

| M128 layers / head slices | Plan MiB/card including 768 reserve | Peak MiB/core | Setup s | TTFT s | Wall s | Output tok/s | Decode tok/s | First Decode s | Subsequent tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 44 / 4 | 4663.35 | 520.77 | 172.57 | 36.980 | 48.768 | 0.328 | 1.272 | 2.273 | 1.470 |
| 48 / 8 | 4831.59 | 547.83 | 200.66 | 10.922 | 23.149 | 0.691 | 1.227 | 2.526 | 1.444 |

Each row reports medians of three requests with 384 inputs and 16
generated tokens, capped before EOS. Each sequence matched the original
M1 answer. Reset took 45–68 ms outside generation. Relative to the
earlier M1 measurement, full residency reduced TTFT by 21.36× and
request time by 10.49×. Loading once for one request reduces that
advantage to 1.55×. The first Decode step includes KV refresh. Even
the remaining 14 steps were slower than the original M1 Decode average.
Both the head layout and the graph population changed between rows.

On the 23-token arithmetic prompt both schedules reproduced the seven
reference IDs through EOS three times. With forced ID 100 both predicted
100 then 45518. Relative L2 errors against co-resident M1 for 44/48
wide layers were 0.486/0.509% for final hidden rows and 0.794/0.895%
for live KV. Identical output IDs do not establish bitwise state equality.

For the 44-layer case use `gemma_unified_bank` as above with
`--resident --packed --rows 128 --layers` and the 44 indices. For 48
layers export head0 through head7 with `dense_io --head-slices 8` and
replace the layer list and its flag with `--split-heads HEADS`.
Validate memory using the actual node counts and free bytes, including
at least 64 MiB per-core headroom, before opening any graphs. Check host
headroom separately. Run the same unified entry point with
`--audit 100 NEW_DIRECTORY --requests PROMPTS` for separate audit and
timing inputs. Evidence under the board root is in
`resident-1435/results/{compact,full}` and `resident-1435/evidence/*-audit`.

**Higher-precision staging.** On fpga02 the C512 M1 packages under
`~/models/SpecFerry/work/resident-1435/deploy-{w6a16,w8a16}` each contain
48 decoders and four vocabulary projections at the selected precision.
Both reuse the embedding and rotary tables. Use `gemma_package` with
`--variant 12b --capacity 512 --precision w6a16` or `w8a16`.
Including the 768 MiB reserve, W6 plans up to 3675.20 MiB per card
and 433.89 MiB per core. W8 plans 4384.88 and 540.77 MiB. These are
compiler budgets. Both passed the [four-card M1 controls](#one-weight-allocation-for-two-widths).

**Native 12B admission.** The Firefly package has two distinct host rotary
tables per frequency group and stage. Use `rk1828_session.sh gemma4-12b`
and the two-device form of `specferry_rk1828_gemma_session`. A host-only check exercised all four external rotary inputs for each
stage at position 256 and rejected an out-of-bounds request. The SDK path
rejects results containing either suppressed multimodal ID. Both stage
descriptors use 128-row Prefill. The compiled plans occupy 4814.68 and
4828.49 MiB before extra IO or staging. On both cards the initialized
SDK memory query returned only 614.50 MiB free on node 5. Its compiled
loads are 601.69 and 603.46 MiB respectively, leaving 12.81 and 11.04 MiB.
Both fall short of the prior 16 MiB allowance even before extra IO.
The enumeration-only query returned zero nodes. No model was loaded.
Resolve actual buffer lifetimes or qualify a smaller compiled context
before launch. A shorter request alone does not shrink a compiled plan.

#### One weight allocation for two widths

RKNN3 1.2.0 on RK1828 exposes two different mechanisms. The public header
limits caller-supplied weights to RK3572. On a single Qwen3.5-9B W4 layer-0
projection, the default path returned 12,352 outputs. With
`user_mem_weight=1`, initialization and the per-core query succeeded
(29,258,240 bytes, matching the file). Binding a synchronized SDK allocation
on that core with `rknn3_set_weight_mem` returned −1, “currently not supported”.
The probe closed without running the rejected binding. Revisit only after
an SDK change. Do not alias allocations across contexts.

Gemma4-12B W4 C512 can instead compile two configurations into one graph.
Export symbolic query **and** history axes together. Relabeling just the
static graph's input left a fixed internal concatenation. Compile M1 with
511 history slots and M128 with 384. The report orders M128 first. The
loader queries both descriptors, reserves the maximum of each port and
switches descriptors with `rknn3_set_shape`. The KV contents still belong
to the request and need a refresh when the history layout changes.

Single-card core 4, MiB. Each test started with 650,009,824 bytes free.
The measured columns show the decrease in free per-core memory. The two-copy
column is a calculated comparison using the compiled weight size twice.

| W4 graph | One weight file | Two copies alone | Loaded | With IO |
|---|---:|---:|---:|---:|
| Local layer 0 | 123.61 | 247.21 | 144.82 | 151.95 |
| Global layer 5 | 133.36 | 266.72 | 158.94 | 169.43 |
| Layer 0 residual and feed-forward block alone | 97.57 | 195.15 | 108.35 | 110.23 |

Even with IO each graph used less than two full weight copies. This bounds
duplication within a context. It cannot establish the address of any tensor
or the incremental cost relative to a matched static build. For each graph
M128 → M1 → M128 → M1 returned finite, nonzero, bitwise-repeatable outputs
at each width on fixed synthetic inputs. The isolated feed-forward block
is a fallback if a larger graph fails conversion. These probes alone do
not test live KV or establish a speedup from splitting layers.

To build the two-width deployment use `gemma_rows` with
`--rows 128 --capacity 512 --shape-pair --precision w6a16` for each layer,
then `gemma_unified_bank` with the matching M1 package and
`--rows 128 --packed --resident --pair-precision w6a16`. The opt-in
`pair4` placement expects 48 decoder graphs and four vocabulary slices.
Keep the static controls independently runnable.

**Complete generation.** Four cards, C512, greedy, 384 inputs and 16
outputs (W4 hit the cap, W6 and W8 reached EOS). Decoder and head use the indicated precision. The
M1 controls are single requests. Two-width results are medians of three
requests after an independent fixed-history comparison. Setup is once
per load and reset is outside generation (53–77 ms for the active-range
deployments). The W4 static result comes from the earlier ranged M1 run.

| Path | Planned MiB/card including reserve | Peak MiB/core | Setup s | TTFT s | Wall s | Output tok/s | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| W4 static M1 | — | — | 103.89 | 233.279 | 242.789 | 0.066 | 1.577 |
| W6 static M1 | 3675.20 | 433.89 | 118.06 | 269.298 | 280.212 | 0.057 | 1.374 |
| W8 static M1 | 4384.88 | 540.77 | 134.28 | 276.745 | 287.972 | 0.056 | 1.336 |
| W6 M128/M1, full buffer sync | 3613.24 | 431.86 | 121.65 | 17.352 | 35.544 | 0.450 | 0.824 |
| W4 M128/M1, active range | 2859.20 | 318.30 | 94.32 | 11.044 | 19.339 | 0.827 | 1.807 |
| W6 M128/M1, active range | 3613.24 | 431.86 | 124.16 | 17.189 | 26.933 | 0.594 | 1.534 |
| W8 M128/M1, active range | 4322.93 | 538.73 | 135.07 | 16.068 | 26.159 | 0.612 | 1.490 |

W6 full-buffer TTFT improved 15.52× and generation 7.88× relative to
static W6. The first Decode step took 2.378 s and Decode throughput
fell 40%. This combines width, packing, placement and synchronization
changes. The saving in constants enabled the wider graph. It does not
explain the speedup in isolation. The 23/7 and 48/16 controls took
14.226 and 24.443 s versus 22.377 and 46.324 s at static W6.
All three prompts produced identical IDs across W6 and W8 and their
schedules. The narrow and wide paths within the same W6 package predicted
100 then 45518 on 23 inputs with forced token 100. Relative L2 differences
were 0.240% for the last hidden layer, 0.447% at worst (layer 41) and
0.407% for live KV. Matching IDs do not establish broad quality parity.

**Synchronize only the active shape.** Keeping M128 allocations for
M1 made the SDK synchronize unused rows of the packed input and result.
Their combined logical payload across 48 layers is 145 MiB at M128 and
1.13 MiB at M1, excluding KV, alignment and the head. These are calculated
sizes, not observed bus traffic. Changing only the bridge to synchronize
the active aligned range kept the same allocation, model and requests.
Decode rose 1.86× and generation time fell 24.2%. First Decode still
took 1.810 s including the history refresh. The 23/7 and 48/16 requests
took 10.636 and 15.762 s. All nine output sequences and the independent
23+1 audit's 48 layer snapshots and live KV at each width matched the
full-buffer run bitwise. This comparison isolates the transfer change,
not the numerical effect of changing Prefill width.

Against static W6, active-range TTFT improved 15.67×, generation 10.40×
and Decode 11.6%. Including setup for just one request reduces the
generation gain to 2.64×. The [two-card W4 Session](#gemma4-12b-local-session)
still finished the 384/16 task in 1.490 s, 18.08× faster. Its decoder
precision, context capacity and card count differ. Evidence in the
board run `width-reuse-mzFvK5x2` includes the API and shape probes,
static controls, full-buffer and active-range runs and both audit trees.

**Across precisions.** W4 and W8 sped up generation by 12.55× and
11.01× relative to their respective static M1 paths. W4 matched the
original W4 IDs through the tested lengths. The invitation comparison
uses the first 16 of 58 original IDs. W4 differed from W6/W8 on the
invitation and meeting. On the same 23+1 audit, final hidden and live KV
relative L2 differences across widths were 0.407% and 0.685% for W4,
0.295% and 0.472% for W8. The worst layer reached 1.086% at W4.

Against the previous **two-bank W4** deployment, time to first token
increased from 10.922 to 11.044 s, Decode improved 47.3%, and generation
time fell 16.5%. Planned memory per card fell 40.8%. This comparison also
changes the head from eight to four slices. The W4 Session still finishes
the request 12.98× faster and decodes 17.62× faster. W8 finished slightly
ahead of W6 on this request despite lower Decode throughput. Keep both
controls until a broader matched quality and latency comparison.

#### Gemma4-12B local Session

December 21 update. The local W4 C2048 export ran on two cards. It
completed all seven input lengths, including 896 → 1024 and 1920 → 8.
See the [same-capacity 896 → 16 comparison](../performance/context-scaling.md#matched-session-screens)
and C1024 boundary check. Keep the following C1024 build as its own control.

2026-12-18. A fresh conversion using Rockchip's model zoo at
`7f8c7d848448fa14cf16ba359ca98405c8bb94b5` and Toolkit 1.2.0
reduced compiled capacity to 1024. The two eight-core stages contain
layers 0–26 and 27–47. They use M128 and M1, W4A16 group-32 decoders,
a W6A16 head, FP16 local KV and INT4 global KV with 64 residual positions.
The runner passes FP16 hidden rows between stages and times both Session
calls. No overlap across requests or generated tokens is assumed.

The maximum per-core costs were 458.39/460.00 MiB. Taking the larger
allocation of each core across shapes, doubling aligned IO and reserving
512 MiB per card gave 4160.81/4174.45 MiB. The tightest cores retained
155.03/154.09 MiB after IO. The original C40960 package remains on hold.

One untimed 23-token arithmetic warm-up followed by three passes in one
process. Arithmetic matched the seven BF16 IDs through EOS. Each timed
request hit the 16-token limit. All nine matched the four-card
[SpecFerry generation](../performance/context-scaling.md#resident-prefill-and-short-tails)
token for token. Both used the same meeting IDs and greedy policy.
Medians exclude 40.92 s setup and 0.82–0.96 ms median resets by length.

| Input | Session TTFT s | Wall s | Output tok/s | Decode tok/s | SpecFerry / Session TTFT | Wall ratio | Session / SpecFerry Decode |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 384 | 1.018 | 1.490 | 10.739 | 31.829 | 10.72× | 15.54× | 25.96× |
| 385 | 1.049 | 1.524 | 10.498 | 31.545 | 12.80× | 15.62× | 21.84× |
| 386 | 1.337 | 1.809 | 8.845 | 31.779 | 10.56× | 13.55× | 22.02× |

These are deployment ratios. SpecFerry uses four cards, C512, FP16 KV
and a W4 head. Session uses two cards and the configuration above. Neither
the TTFT step between 385 and 386 nor the Decode gap establishes the
internal scheduling policy or kernel speed. Even excluding the first
SpecFerry Decode step at 384, the remaining 1.44 tok/s leaves a large
steady-state gap. Removing that one transition alone cannot close it.

The fpga02 build at `~/models/SpecFerry/work/resident-1435/session`
contains the isolated environment instructions and converter entry points
in `README.md`. ONNX export took 1445.6 s, then the two parallel builds
took 1485.8 and 1330.6 s. From `c1024-first`, stage with
the SpecFerry CLI:

```sh
specferry manage artifacts pack-gemma --embedding onnx/gemma-4-12b-it.embed.bin \
    --front stage0/gemma-4-12b-it_seg0.rknn --tail stage1/gemma-4-12b-it_seg1.rknn --output NEW
```

Verify `SHA256SUMS` at destination, record sizes and mtimes of the
manifest, embedding and both stage directories in `.deployment` and
compare metadata before launch. Under supervision run
`specferry_rk1828_gemma_session --local-12b FIRST SECOND NEW PROMPTS 16`.
The original logs under `resident-1435/results/session-{test,report}`
show an unused zero for `session_reported`. Each stage invocation covers
at most one prediction. Count the 16 tail callbacks per request and
actual IDs. The CLI now omits that unavailable aggregate for segmented
runs. See `resident-1435/evidence/session{0,1}.json` for the admission plans.

**Resume.** The board root is
`.cache/rk1828/portfolio-IXnbnS6P/gemma12-context-1812`. The persistent
fpga02 root is `~/models/SpecFerry`. The 2026-12-17 reboot cleared the old
temporary workspace. Keep downloads, their progress and weights in home.
The board stages the vendor files under `sources/fire12`. The host stages
Google revision `43c9d014b231474fa7212dbb48a762566c2b255d` under
`sources/g12` and the 14B repository's `final/` at
`9ff556ddfd69f24c4bb743e8477c76e687bbd6bf` under `sources/g14`.
The Google weights on ModelScope match the pinned SHA-256. The pinned 14B
derivative uses HF Mirror. Check `g12.background.log`, `g14.background.log`
and the corresponding `g12.complete` or `g14.complete` marker before use.
The downloaders publish the weights only after a digest match. They never start
compilation or inference. If interrupted, run `bash control/start g12` or
`bash control/start g14` from the persistent root. Each job locks its own
download and reuses completed ranges. Start a fresh supervised plan for board work.

### Native Session deployment

For locally compiled C2048 M128 E4B and Qwen3.5-9B exports, use
[`specferry manage artifacts pack-session`](../../specferry.md) and select the local package
explicitly. Both use external rotary input. Qwen has one cosine/sine pair per
segment, while E4B has two pairs and per-layer embeddings. Supplying rotary
tables does not select the tokenizer or BOS policy. Verify context, shape
count and host rotary storage before generation.

The two-card Gemma4-12B W6 C2048 M128 plan fails offline admission.
Taking each core's larger allocation across shapes gives 5224.55 MiB on
the first card before extra IO, above the measured 5083.70 MiB free.
Including two IO copies leaves minimum per-core margins of −42.78 and
−1.15 MiB on the respective cards. No device timing exists for this plan.

For the original vendor packages, use the flat layout below.

Build `specferry_rk1828_gemma_session` or
`specferry_rk1828_qwen_segmented_session`. Use the
[package tool](../../../tools/deploy/pack/rk1828_session.sh) with
`gemma4-e4b` or `qwen35-9b`, the flat source directory and a new staging
directory. Retain the original files. The tool checks the pinned files,
splits each weight stream into ordered 512 MiB parts and stages the
external tables. Before a supervised launch, compare the staged file
metadata with `.deployment` and budget both memory pools. The SDK uploads
8 MiB at a time. Use the exact port name even with a single output.
The RKCP 1.2.0 host constructor reads the name unconditionally despite
the nullable header comment. The original null-name build crashed at
startup and remains stopped. The corrected path passed an independent
host check and a fresh supervised run.

Greedy text only, native chat templates with thinking disabled. The
arithmetic smoke asks for 6 times 7. The dinner prompt asks for a short
invitation for tomorrow at 7 pm, a greeting and a reason to visit, up to
40 English words. Each speed case uses one warm-up and three independent
warm repeats with reset. Medians include the observed EOS and exclude
setup and reset. Tokenization and text rendering are outside the timer.

| Native package | Cards | In/out | TTFT (s) | Wall (s) | Output (tok/s) | Decode (tok/s) | Setup (s) | Reset (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Firefly E4B W4A16 | 1 | 48/57 | 0.17328 | 1.29067 | 44.16 | 50.15 | 16.23 + 0.067 host | 0.47 |
| RKNNAI 9B W4A16, INT4 KV | 2 | 51/39 | 0.26385 | 1.63188 | 23.90 | 27.78 | 28.76 | 0.90 |

E4B used the second card, eight cores. All four invitations matched by
ID, with warm TTFT 172.97–174.12 ms and Decode 50.03–50.31 tok/s.
The invitation gave the correct time but used placeholders for the name
and food within the length limit. Arithmetic before and after
the series returned 42 and EOS (23/3). Per-layer embedding reads and
rotary inputs are included. The largest compiled memory plan is 3478 MiB,
excluding extra I/O and reserves. Clean delayed release restored 5083.70 MB
free per card. Opaque Session state was not compared internally.

Qwen3.5-9B used the first two cards, eight cores each. The front
Session processes token IDs without sampling and the second consumes
its FP16 rows as embeddings. Both retain history until reset. Timing
includes the host copy, both calls per step and final synchronization.
The compiled plans are 3395 and 3472 MiB. All four invitations matched by
ID and included the requested time and a reason to visit, within 40 words.
Warm TTFT was 263.50–266.90 ms and Decode 27.77–27.84 tok/s. Arithmetic
returned 42 and EOS (26/3) before and after the invitation sequence.
Both stages logged plain-text rotary position fallback on each call.
Timing includes these SDK warnings. Do not extend this result to images.
These two native results do not measure a SpecFerry speedup.

### Why single-row Prefill falls behind

**2026-12-17, RKNN3 1.2.0, W4A16.** Keep the generation baselines above.
These short diagnostics vary prompt length, submission size or transfer
count independently. They do not change a deployment default.

**Native Session.** One warm-up, three passes with reversed and rotated
order, clearing history between requests. The original arithmetic and
invitation IDs bracket synthetic lengths obtained by extending the user
message with repeated tokens. Four outputs per request or three at arithmetic
EOS. All three passes agreed on output IDs per length. Median TTFT in ms:

| Native package | Short | Invitation | 127 | 128 | 129 | 130 | 256 | 257 | 258 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E4B, 1 card, C16384 | 171.7 (23) | 173.5 (48) | 179.0 | 179.6 | 199.9 | 351.2 | 360.3 | 378.4 | 529.4 |
| 9B, 2 cards, C57344 | 260.9 (26) | 263.7 (51) | 273.3 | 274.3 | 309.8 | 523.1 | 539.3 | 574.5 | 789.9 |

Both packages describe 128-row and single-row buckets. One extra token
after 128 or 256 costs about one Decode step. Two cost almost a full block.
The 9B host explicitly segments at 128. E4B receives the entire prompt in
one Session call. These measurements cannot identify the internal kernels.

**Changing only the submission size.** With the same resident two-stage
Qwen3.5-9B Session, send the same 51 real invitation IDs in smaller groups.
The last group may be shorter. Keep the original 128-row descriptor, sampling
only after all rows. Clear both stages between requests. One warm-up, three
passes, same six-token limit. Width here is a host submission cap and does
not denote a separately compiled graph.

| Rows per submission | Calls per stage | TTFT ms | Wall ms | Output tok/s | Decode tok/s | First difference vs one submission |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 51 | 1790.6 | 1965 | 3.05 | 28.55 | 4 |
| 4 | 13 | 3249.7 | 3426 | 1.75 | 28.35 | 4 |
| 8 | 7 | 1758.5 | 1935 | 3.10 | 28.26 | 4 |
| 16 | 4 | 1010.3 | 1186 | 5.06 | 28.42 | None through 6 |
| 32 | 2 | 514.9 | 694 | 8.65 | 27.95 | None through 6 |
| 51 | 1 | 263.1 | 440 | 13.64 | 28.29 | Control |

Setup 31.02 s and median reset 0.80 ms are separate. For groups of 4
through 51 the price per pair of Session calls stays around 250–263 ms.
Splitting into fours loses to a single row at a time. With a complete
128-row prefix, a two-row tail took 523.1 ms total TTFT in a single tail
call versus 343.9 ms when submitted one row at a time. Six extra rows still
favored single rows (487.2 vs 527.7 ms). At seven the ranges overlapped
and token four changed. At eight the block won (523.1 vs 553.5 ms).
Each submission mode repeated its own six IDs. This crossing applies to
this package and synthetic prefix family only.

**Confirmation to EOS.** Same invitation, greedy, one warm-up, three
requests per arm with reversed and rotated order. Both Session stages
were reset each time. Setup 30.93 s, median resets 0.89–1.09 ms. The
SpecFerry reference is the earlier three-run PipelineDelta measurement.

| Path and submitted rows | In/out | TTFT ms (range) | Wall ms | Output tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Session, 51 | 51/39 | 264.4 (263.6–264.5) | 1623 | 24.03 | 27.96 |
| Session, 50 + 1 | 51/39 | 299.3 (299.0–299.7) | 1664 | 23.44 | 27.86 |
| Session, 48 + 3 | 51/39 | 513.5 (513.3–514.1) | 1879 | 20.76 | 27.84 |
| Session, 51 single rows | 51/34 | 1810.9 (1807.7–1812.6) | 2995 | 11.35 | 27.81 |
| SpecFerry, four overlapped stages | 51/36 | 3564 (3499–3671) | 12903 | 2.79 | 3.79 |

With unchanged Session package and devices, submitting the prompt together
reduced TTFT by 6.85×. Against single-row Session the pipelined SpecFerry
TTFT ratio is 1.97×. These multiply to the 13.48× deployment ratio. The
second comparison still mixes core count, overlap, KV format and runtimes.
No individual kernel speedup follows from it.

The first three Session schedules produced the same 39 IDs. Single-row
submission differed at output four from those schedules and at output 18
from SpecFerry. All three trials per schedule repeated through EOS. The
single-row Session suggested homemade pasta. Both other answers suggested
lasagna. All gave the requested time. This establishes sensitivity to
submission size without changing the checkpoint. The private state and
the arithmetic responsible for divergence remain unknown.

**SpecFerry.** Reuse the C128 deployments above, four cards, ranged KV,
E4B serial and 9B PipelineDelta. Time the invitation through six outputs
with collection off/on/on/off. All output IDs matched the respective
SpecFerry baseline. Aggregate synchronous SDK calls on each host thread.
Graph time includes completion. IO includes port copies and synchronization.
The steady row excludes position zero and the vocabulary head.

| Model | Rows | TTFT off / on (s) | Graphs / port calls per row | Graph ms | Write ms | Read ms | CPU recurrence ms | Total ms |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma4-E4B | 48 | 13.711, 13.895 / 13.861, 13.803 | 43 / 387 | 132.1 | 88.9 | 52.5 | — | 276.2 |
| Qwen3.5-9B | 51 | 3.686, 3.611 / 3.354, 3.502 | 56 / 192 | 121.4 | 43.2 | 49.6 | 28.4 | 244.6 |

E4B spent 7.34 s in ports (3.28 s for KV) and 6.34 s in graph calls
across the prompt, plus about 19 ms for the head. Initializing KV alone
cost 584 ms on the first row. Later rows took almost the same time as
Decode before selection (278 ms). Even eliminating all port costs leaves
the graph calls alone at 36.5 times the native TTFT under this schedule.

On 9B these are **summed worker times**. The four stages spent 89–93% of
the prompt span inside layer work, including waits. This does not measure
NPU occupancy. The two traced requests ran 6% faster on average than the
controls. Treat small differences as unresolved. Even with perfect balance
across these four workers and no other costs, the measured 6.19 worker-seconds
of graph calls require about 1.55 s at unchanged service times. The CPU
recurrence includes conversion. The surrounding 24 projection and 24 output
graphs alone cost 28.4 and 57.4 ms per steady row. The eight full attention
graphs took 35.6 ms. Decode before selection cost 237 ms, plus a 22 ms head.

**Same payload, different call counts.** Replay E4B layer 0, position eight
on card one, after eight actual invitation rows. Split a contiguous key
write or hidden read into 1/2/4/8 ranges. Clear the tested key prefix before
each timed restore. One warm round then twelve alternating rounds gave
identical hidden and new KV on all 117 executions including warm-up.

| Median µs | 1 call | 2 | 4 | 8 |
| --- | ---: | ---: | ---: | ---: |
| Write 8 KiB | 322 | 637 | 1208 | 2232 |
| Write 64 KiB | 559 | 876 | 1406 | 2546 |
| Read 5 KiB | 431 | 739 | 1479 | 2825 |

One extra call cost roughly 0.28 ms per write and 0.34 ms per read
from the endpoint slopes. Applied to 296 writes and 91 reads, that gives
an estimated 115 ms of the observed 141 ms IO per row. This extrapolation
does not isolate driver, PCIe or firmware time. Test multi-row computation
and fewer graph ports together. Narrowing payloads alone leaves both call
count and repeated graph execution unchanged.

The [single-card length study](../performance/context-scaling.md#measurements)
shows a related pattern on Qwen3.5-0.8B. From 64 to 384 inputs the
packed path took 5.99× longer and Session took 2.92× longer. The
[wide recurrent experiment](../performance/qwen35-performance.md#prefill)
also shows why wider graphs need independent state validation.

Local evidence under `.cache/rk1828/portfolio-IXnbnS6P/`:

- `prefill-attribution-1615` has native length sweeps and the probe source.
  Preserve the loader failure. The accepted host uses the matching bridge.
- `row-service-1618` has both accepted timing traces, input schedules and
  experiment-only sources. All host events were retained in memory until
  request completion. The separate transfer replay uses the untraced graph API.
- `prefill-counterfactual-1623` has the fixed-payload replay and six-ID
  Session controls. `session-rows-eos-1626` has the complete invitations.
  Raw timings, IDs, decoded answers and delayed release checks stay local.

## Dense text adapters

The [layer exporter](../../../tools/deploy/export/rk1828/dense.py) and
[input and output exporter](../../../tools/deploy/export/rk1828/dense_io.py)
use static single-token graphs for both prompt and generation. The
[Rust model](../../../framework/models/text/rk1828/model.rs) consumes
preplaced graphs and a caller-supplied greedy policy. It reads BF16 embedding
rows on demand. Keep graph placement and device access under the board controller.

- **Qwen3.5-9B** has 32 layers. Three recurrent layers precede each full
  attention layer. The Qwen4 host kernel can reuse its 16 key heads, 32 value
  heads and four convolution taps. Qwen3.5 requires a SiLU output gate.
  Keep Qwen4's sigmoid default. The projection and residual plus feed-forward
  graphs surround the FP32 update.
- **Gemma4-E4B** has 42 layers. Combine the token-specific per-layer
  embedding with the normalized projection of the scaled text embedding.
  The first 24 layers own KV. The remaining 18 read the current prefix
  of layer 22 for local attention or layer 23 for global attention. These
  reads must never advance the producer. The C128 tests do not exercise
  eviction at the 512-token local window.

The [offline replay](../../../tools/reference/rk1828_dense.py) compares successive
M1 calls with a causal, full-prefix Transformers call on the same layer
selection. It checks convolution, recurrent state, KV and hidden outputs
where applicable. The initial fixtures use public checkpoint byte ranges
and the arithmetic prompt. They are diagnostic only. Before deployment,
regenerate from verified complete weights. The initial W4A16 compilation
uses group size 32, one core and C128. Numerical comparisons use the **FP32
ONNX graphs before quantization** and the C++ recurrence.

| Selected layers, zero-based | Input rows | Last selected layer hidden relative L2 error |
| --- | ---: | ---: |
| Qwen3.5-9B 0–3 | 26 | 4.27e-7 |
| Gemma4-E4B 0, 5, 22, 23, 24, 29 | 23 | 3.10e-6 |

Each model compiled eleven graphs. Qwen uses six recurrent pre/post graphs,
one attention graph and four vocabulary slices. Gemma uses six attention
graphs, one per-layer input graph and four vocabulary slices.
The Gemma subset skips layers and checks the two producer/consumer pairs.
Both vocabulary projections split into four consecutive ranges, each with
the checkpoint's final normalization and Gemma's logit soft cap where
applicable. One fixed synthetic input per model reproduced the unsplit
greedy ID across all 248320 Qwen and 262144 Gemma logits. These checks
do not establish W4 output quality, complete generation or device timing.

## Shared optimization design

Keep one implementation of each mechanism where two adapters have the
same contract. Avoid copying a runner when a new package changes only
capacity, precision or placement. The [text profile](../../../framework/models/text/rk1828/profile.rs)
validates the model, capacity, precision and supported schedules for the
Gemma and Qwen3.5-9B runners. The [prompt planner](../../../framework/inference/prefill.rs)
tracks the first real M1 position so history is refreshed once even if
the switch occurs before Decode. The [placement helpers](../../../tools/deploy/export/rk1828/common/placement.py)
charge compiler-reported memory to the actual card and core.

| Shared mechanism | Adapter supplies | Regression check |
| --- | --- | --- |
| [Export helpers](../../../tools/deploy/export/rk1828/common) and graph budgeting | Decoder/head precision, quantization group, tensor shapes, valid widths and core constraints | Compare actual compiler plans and declared layouts before loading |
| [Runtime](../../../framework/devices/rk1828/runtime) and [graph bindings](../../../framework/devices/rk1828/graph.rs) | Named ports, KV owner and reader map, position rules, recurrent state and gate | Initialize once per graph switch, update only valid positions, test reset |
| [Row execution](../../../framework/models/text/rk1828/model/gemma.rs) and scheduling | Admissible row counts, causal mask, padding rules, stage dependencies | Compare padded and short tails, live state, first Decode and request wall time |
| Generation, scoring and reporting | Embedding, PLE, routing, output transforms, native template and stop IDs | Greedy IDs on fixed history, free answers, EOS or cap, memory and both rates |

For example, the runtime can track which graph has current history.
E4B readers consume the producer's current row without advancing it.
12B layers append their own row. DeltaNet additionally commits convolution
and recurrent state only for valid rows. A shared scheduler cannot infer
these three contracts from tensor sizes.

For each deployment record model revision, precision pair, capacity, graph
widths and layers, port layout, KV policy, placement, scheduling and runner
revision. Report requested and active options and a reason for every
unsupported combination. Distinguish implementation, compilation, replay,
full generation, quality checks and an independently measured speedup.
Keep one simple reference per precision. Change one feature at a time on
matching IDs, then test combinations that change residency or handoff.
Keep numerical holds and original failure evidence.

## Precision decisions

### Short-answer controls

December 20 BF16 CPU references for the [precision screen](../../../tests/fixtures/rk1828/precision-screen.json).
Each model used its text tokenizer, one user turn, greedy override, native
termination and a 16-token limit. Count an exact answer only at EOS after
trimming outer whitespace. For Gemma, discard the empty channel prefix
only when the first four IDs are exactly `100 45518 107 101`. Decoding
with special tokens hidden otherwise leaves the word `thought` in front
of correct answers. Retain the prefix in token comparisons.

| BF16 model | Exact / 20 | Exact on held-out subset / 5 | Hit cap |
|---|---:|---:|---:|
| Qwen3.5-0.8B | 12 | 3 | 1 |
| Qwen3.5-9B | 19 | 4 | 0 |
| Qwen4-9B-A3B | 8 | 3 | 4 |
| Gemma4-E4B | 19 | 4 | 0 |
| Gemma4-12B | 20 | 5 | 0 |
| Gemma4-14B-A4B | 5 | 1 | 7 |

Format and length matter. For example, Qwen4 added a space to a
comma-separated pair, started a long explanation on the noon-temperature
task and returned 31 instead of 37 on the ticket task. Distinguish these
three failures when reviewing W6 and W8. The fixture tests terse instruction
following. It cannot rank general capability or establish quantization loss
by itself. Raw IDs, outputs and stop reasons are under
`.cache/rk1828/baseline-1220-1012/evidence/ref`. Qwen4 used the original
tokenizer on fpga02. The other references ran on fpga03.

**Qwen3.5-0.8B C2048, two-core packed decoder, host handoff.** W6 and
W8 each matched 12/20 targets including 3/5 held-out tasks, with one
truncation each. They matched BF16 token for token on 18 and 20 tasks,
respectively. The eight strict failures were shared. Inspecting their
answers changes the interpretation. W8 and BF16 returned `3, 8, 12`
instead of `3,8,12`, while W6 returned `1, 3, 8` and lost the value 12.
On the ticket task W6 gave 35 and W8 and BF16 gave 11. Both missed 37.
Retain W8 as a control. Exact BF16 agreement is insufficient for correctness.
See `evidence/ref/summary` and the [long generation screens](../performance/context-scaling.md#packed-decoder-qualification-and-capacity).

### Decoder quality screen

December 21 review of 360 board answers. Each cell lists W4 / W6 / W8.
Strict matches require the requested text and EOS. BF16 agreement compares
all generated IDs, including template tokens. The last column counts
answers that reached the cap. Use the same [scoring rules](#short-answer-controls)
as the CPU references.

| Model | C | Exact / 20 | Held-out exact / 5 | BF16 IDs / 20 | Hit cap / 20 |
|---|---:|---|---|---|---|
| Qwen3.5-0.8B | 2048 | 9 / 12 / 12 | 3 / 3 / 3 | 11 / 18 / 20 | 3 / 1 / 1 |
| Qwen3.5-9B | 2048 | 19 / 19 / 19 | 4 / 4 / 4 | 19 / 20 / 20 | 0 / 0 / 0 |
| Qwen4-9B-A3B | 512 | 5 / 8 / 6 | 1 / 2 / 3 | 9 / 15 / 15 | 5 / 4 / 5 |
| Gemma4-E4B | 2048 | 19 / 19 / 19 | 4 / 4 / 4 | 20 / 20 / 20 | 0 / 0 / 0 |
| Gemma4-12B | 512 | 20 / 20 / 20 | 5 / 5 / 5 | 20 / 20 / 20 | 0 / 0 / 0 |
| Gemma4-14B-A4B | 512 | 2 / 5 / 5 | 0 / 2 / 1 | 1 / 3 / 4 | 11 / 8 / 6 |

W6 and W8 returned identical text on the 9B dense model, E4B and 12B.
They differed on 2/20 prompts for 0.8B, 8/20 for Qwen4 and 14/20 for
14B. Keep W8 controls. Qwen4 W6 scored higher overall, yet continued
after UNKNOWN on the owner question where W8 stopped correctly.
14B W6 wrapped LAB-4B in JSON while W8 returned the required bare text.
At 0.8B W4 the room answer contained A312 with extra prose and markup.
The 14B BF16 reference itself passed only 5/20. Separate shared failures,
formatting and truncation from precision-specific errors.

Evidence under `.cache/rk1828/` includes 300 decoded replies from
`feature-1414/dispatch/evidence/replies.jsonl`, 20 W4 0.8B rows from its
`answers.tsv` and 40 W6/W8 0.8B outputs from
`baseline-1220-1012/evidence/ref/q08-w{6,8}.jsonl`. The original tokenizer
decoded the missing W4 text on fpga03. The offline join by arm and fixture
is in `release-review-BGvIiw/quality.jsonl`. No quality prompt was rerun.

### Promotion criteria

- First measure complete M1 generation for W4 and W6 where supported.
  Measure W8 on the same path as an upper-precision control. A W6 head
  on a W4 decoder does not fill the W6 cell. Record conversion, placement
  and correctness failures separately. Recompute graph budgets for each
  precision before adding a second bank.
- For quality, compare the same prompts, greedy policy, stopping rules and
  BF16 reference. Score required facts, arithmetic, format, unsupported
  additions, loops and truncation. Also retain exact token agreement.
  Equal quality can include paraphrases. Two incorrect answers do not
  support promotion.
- Proposed screening rule per model: use 20 distinct tasks with varied
  lengths and at least one held-out prompt per task type. Report wins,
  ties, losses and shared failures against W8. Prefer W6 for regular
  testing if it loses at most one case, loses no critical fact or
  instruction that W8 gets right, introduces no new instability and saves
  measured memory. Check for a repeatable W8 latency advantage before
  dropping it from routine runs. Keep W8 artifacts and evidence. This
  screen selects a precision for further testing. Score absolute quality
  separately and inspect BF16 for shared failures.
- Compare the same schedule at W4 and W6 first. If only W4 fits both
  resident banks, separately report the best safe deployment for each
  precision. Distinguish a memory-enabled gain from a faster kernel.

## Workloads and evidence

Use one request at a time. Match token IDs within a checkpoint and render
native templates across families. Reuse the [nine archived requests](../../../tests/fixtures/rk1828/lengths.json)
as a regression set. They represent **three** task templates at three
lengths. Do not count a padded variant as an independent quality task.
The following additions are planned, not measurements. Run the boundary
screen on the two Gemma dense models first. Avoid a full Cartesian sweep.

| Question | Actual input tokens | Output cap | Controls |
| --- | --- | ---: | --- |
| Does the old baseline still work? | 64, 192, 384 at C512 | 16 | Same IDs and stop policy, include Qwen 96/16 where applicable |
| When should M1 replace padding? | 383, 384, 385, 386, 417, 496 at C512 | 16 | First measure 384–386. Compare three M128 calls with one or two extra rows against a fourth padded call |
| What happens when the answer is longer? | 64, 193, 377 at C512 | 128 | Short lookup, multi-field extraction, constrained rewrite and longer summary. Keep actual EOS and cap counts |
| Does history remain correct across blocks? | 511, 512, 513, 768, 897, 991 at C1024 | 32 | Crossing the local window, six full blocks, seven plus one, seven plus 95. Compare retained and replayed prefixes |
| What is the cost of eight full blocks? | 1024 at C1152 or larger | 16 | Use C1024 with 1024 input only for a first prediction where supported. Reserve output space for generation |

Start long tests with E4B. Verify window eviction, absolute rotary positions,
shared-reader offsets, nonempty history, final valid state, memory and reset.
Compare a 384-token overlap case at both capacities to isolate capacity cost.
Time one long pilot before expanding to 12B. Skip unsupported lengths explicitly.
No linear extrapolation from a short prompt counts as an actual request.

Build the 20-task screen from the three archived tasks and 17 new cases,
including Chinese and English, conflicting distractors, missing facts,
arithmetic, structured extraction, multi-turn corrections and summaries.
Vary evidence position and desired answer length independently. Keep the
same content and output budget across precisions. For long answers allow
up to 256 predictions when capacity permits and report truncation. Preserve
unmodified text, first differing ID, reference answer and task score.
Measure fixed-history continuation separately when answer lengths diverge.
A schedule-only change must preserve same-precision state. For changed
arithmetic, quantify state drift before promotion. Report unavailable
Session internals and test observable reset and continuation behavior.

- **Timing.** Follow the [measurement contract](../deployment/inference-roadmap.md#measurement-contract).
  Use at least three warm, untraced requests per fixed case and reverse
  order for a candidate improvement. Compare separate loads with no unused
  benchmark graphs from another arm. Include embeddings, transfers, state
  updates, selection and final synchronization. Time from prepared input IDs
  to first selected ID and through completion. If a callback buffers text
  or hides IDs, label the actual boundary. Report setup, reset, TTFT, wall,
  output rate N/wall and Decode (N−1)/(wall−TTFT) for N>1. Use medians
  and ranges. Trace off/on/off only to explain material gaps.
- **Report.** For each model and path publish status (generation, fragment,
  blocked or untried), ID of the configuration, cards, capacity, actual
  input/output counts, TTFT, wall, both rates in tok/s, reset, setup,
  memory, quality and the next missing requirement. Keep published vendor
  figures, estimates and measurements in separate columns. Compare original
  and optimized SpecFerry within each precision before comparing backends.

## Safety and evidence retention

Use [storage rules](../deployment/storage.md) and the [board procedure](../deployment/inference-roadmap.md#before-any-future-board-work).
Use fpga03 for independent exports and BF16 references, with isolated
scratch and resource budgets. Serialize supervised board tests under one
owner. Keep the 4 GiB reserve, stock CMA and all holds. Never retry the
[repeated Qwen4 two-layer Session](../experiments/qwen4-decode-investigation-results.md#decision-and-outstanding-checks).
First resolve the single-row error offline and establish a distinct safe
path before considering a larger Qwen4 Session. Do not transfer this
clearance to related checkpoints. Preserve failures and delayed release
records. A device fault stops board work. Continue independent offline work.
