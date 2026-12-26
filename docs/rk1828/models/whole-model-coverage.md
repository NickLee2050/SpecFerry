# RK1828 whole-model coverage and deployment limits

> **摘要**　同一模型能跑通某种精度，并不保证所有上下文容量都能放下。12B和14B的W8各排除两个C2048请求。这里记录容量依据、长输出准入规则和重新尝试的条件。

Use the [release checklist](#push-1-release-checklist) for eligibility,
the [model portfolio](model-portfolio.md#coverage) for supported paths and
the [backlog](../../../TODO.md#rk1828-model-comparison) for future work.

## What counts as progress

1. Turn an optimization into a working **complete request** for each applicable
   decoder precision. Prioritize this over new kernels and long benchmark sweeps.
2. Establish where wider Prefill, history reuse and the first Decode transition
   still help at C1024 and C2048. Compare SpecFerry with RKNN3 LLM Session
   wherever each can generate the same request.
3. Expand output lengths automatically as measured Decode improves. Use the
   [60-second rule](#decode-admission) for every longer output, including Session.

C is context capacity, M is rows per graph call, W4/W6/W8 mean W4A16/W6A16/W8A16
decoder weights and activations. Record vocabulary head and key/value (KV) cache
precision separately. Use one autoregressive request. Do not use speculative
tokens, batching or overlap between independent requests.

### Acceptance record

Track one row per checkpoint revision, backend, decoder/head/KV precision,
capacity, card placement and schedule. For each feature record **untried,
compiled, replayed, full, held, blocked** or **inapplicable**, its evidence and
the next condition for progress. A mixed deployment lists active layer indices
and the fallback. Keep quality and speedup in separate fields.

- **Full** requires the regular runner to execute the whole model, reach the
  intended path, update live state, select the first token, complete subsequent
  Decode and pass continuation, reset and release checks. Record actual graph
  counts, widths, valid rows, transfers and fallback reasons outside timed runs.
  Never merge features measured in different deployments into a single result.
- **Faster** requires a repeatable improvement against the same-precision control.
  Retain a correct slower result in the comparison. Keep the fastest correct
  implementation available. A shorter time to first token (TTFT) alone cannot
  establish faster generation.
- **Blocked** names the failing stage and a reopening test. An unbuilt variant
  remains untried. Use inapplicable only when the model lacks the operation.
  Publish counts of full versus applicable cells by precision, plus the best
  combined deployment for each precision. Keep blocked cells in the denominator.

## Push 1 release checklist

Freeze the six models, existing schedules and single-precision decoder
profiles. The December 20 queue retained 26 earlier jobs and completed 55
of 59 new ones. The [three E4B follow-ups](../performance/context-scaling.md#e4b-near-capacity-retrieval)
finished on December 21. The remaining exception is the [14B W4 grouped
retrieval comparison](model-portfolio.md#larger-gemma-checkpoints).
Keep its timings diagnostic. Job counts include probes and grouped requests,
so derive coverage from individual requests.

**A. Evidence reviewed December 21.**

- [x] Reconcile the [seven requests](../performance/context-scaling.md#release-coverage)
  and [matched Session screens](../performance/context-scaling.md#matched-session-screens).
  All selected executions have pass and release evidence. Preserve separate
  statuses for single observations, repeated runs, diagnostics and unavailable capacities.
- [x] Reconcile [features](model-portfolio.md#feature-transfer-review)
  and [360 short answers](model-portfolio.md#decoder-quality-screen).
  Preserve both ACK failures and the 14B wide holds. Never restart an old controller.

**B. Source evidence.** The original offline checks predate the directory
and policy changes. They cover three host C++ checks, 33 Rust tests and
47 Python checks. The later ledger-tool checks and Gemma placement run
also belong to the earlier tree. Recheck the changed targets and source
lists before publication. See the [current checklist](../../../TODO.md#rk1828-model-comparison).

**C. Targeted validation.**

| Check | Evidence and disposition |
|---|---|
| 12B Session W4 | Closed. C1024 ran 896/16 and 896/128. C2048 reproduced their answers and also completed 896/1024. Use the [matched comparison](../performance/context-scaling.md#matched-session-screens). |
| Qwen4 C512 W4/W6 | Closed at 64/16 and 384/16. [Combined graphs](model-portfolio.md#feature-transfer-review) reproduced all IDs through EOS on three repeats per input. Preserve paired controls. |
| Shared request planner | G ran Qwen3.5-9B W4 and 14B W6 through one dense adapter. Mixed 64/16, 384/16, 64/6 batches matched prior answers or the six-ID prefix. A standalone 64/16 matched each batch. These are two families, not two independent adapters. Verify a second adapter before claiming transfer of mixed caps. |
| 14B W4 | All six G diagnostic jobs released. Retain the retrieval divergence and the wide-graph holds. |
| E4B W8 | E released all four C1024 M128/M1 jobs after the placement change below. Keep the original G staging failure and the C512 M128 and C2048 M1 controls. |
| 14B W6/W8 | F released both seeds, the five-request W6 C2048 group and the three-request W8 C1024 group. W8 filled 513 and 896. Forecasts of 104.80 and 75.06 s deferred 896/128 at W6 and W8 respectively. |
| Capacity exclusions | Exclude 1025/16 and 1920/16 on W8 for [12B](#gemma4-12b-w8-c2048-pilots) and [14B](#gemma4-14b-a4b-fixed-kv-budgets) from Push 1. Preserve all four zero-run records. |

**E4B W8 C1024 placement review.** G stopped staging this group before
device access. The M1 and M128 banks together require 567 and 561 MiB on
core 0 of zero-based cards 2 and 3. The peak card estimate including reserve
is 4411 MiB against 4800 MiB. Replaying the compiled costs with only M128
layers 21 and 32 moved from core 0 to core 4 on their respective cards
projects maxima of 527.65 and 523.49 MiB there. This is an offline estimate.
The packager and Rust runner now agree on these W8 C1024 overrides. M1
and W4/W6 are unchanged. Use `--ple-bank` with the verified W8 C512 M128
producer bank to reuse its per-layer embedding projection. The offline plan
checks all 90 bindings and leaves at least 96.40 MiB per core against the
previous free-memory snapshot. After F released, E checked the 90 bindings
against live free memory. Minimum projected margins per card were
164.94, 128.65, 111.85 and 96.40 MiB across their cores. These are
pre-launch margins. E passed the 64/6 seed, the 384/513/896 window
and 896/64 and 896/128. The two schedules matched output IDs in each
pair. Only 513 actually changed the tail schedule. Both queues drained
and exited with status zero. See the [deployment comparison](../performance/context-scaling.md#gemma-width-capacity-and-placement).

**Before publication.** The [ledger](../performance/context-scaling.md#release-coverage)
includes both terminal groups. No eligible request remains pending. Verify
the final source and binary boundaries against the evidence and review the
ordered series. Keep single observations
separate from repeated timings. Do not repeat the
[over-budget observations](../performance/context-scaling.md#matched-session-screens)
or restore the deferred repeat sweep to close a coverage count. Per-adapter
batching qualification belongs to the [turnaround study](../performance/benchmark-turnaround.md).
If a material code change affects an accepted inference path, use a fresh
supervised controller for the smallest required regression after the current
queues release. No unqualified optimization becomes the default.

**After publication.** Start with [benchmark turnaround](../performance/benchmark-turnaround.md#five-changes-after-push-1).
Leave graph-width selection, new sharing strategies, kernel experiments and
new checkpoints outside this series.

## Whole-model rollout

The [portfolio](model-portfolio.md#feature-transfer-review) records
what each family actually ran. The [ledger](../performance/generation-coverage.tsv)
keeps the selected observations. Follow the [benchmark tiers](../performance/benchmark-turnaround.md#choose-a-test-tier)
for new comparisons. Keep preparation outside formal timings and use one
supervised owner for board execution.

### Feature checks before expansion

- **Gemma.** Use 384, 385 and 386 inputs first. The
  [existing M1 tails](../performance/context-scaling.md#resident-prefill-and-short-tails)
  saved 7.7–11.0% of wall time. They moved the history refresh before TTFT.
  Reuse the earlier 385/386 evidence. For a changed handoff, verify one short
  tail and one aligned prefix. Charge one refresh at the first actual M1
  position. Separate first Decode from later steps. Keep head layout fixed
  when enabling grouped ports. Defer idle-bank and head-only ablations until
  needed to explain a regression.
- **Qwen3.5-9B.** [Layer 0](../performance/context-scaling.md#qwen35-9b-first-recurrent-layer)
  took 2647.0/520.9/500.1 ms at M1/M64/M128 for 384 rows. Both wide paths
  matched all valid rows and state bitwise. Test three consecutive recurrent
  layers and one attention layer with a nonempty prefix, two full blocks,
  a short tail and the first Decode. Commit convolution and recurrence only
  for valid rows. Compare serial and pipelined execution including stage fill
  and drain. Favor M64 if M128 loses that advantage or prevents residency.
- **Qwen4.** Start with the [two 94-graph controls](../../../TODO.md#next-runs).
  Compare four-worker and 19-pair schedules within each precision. At C512
  enable compact KV alone, then joined pairs. Check fixed inputs and actual
  generated routes. Use the same W6 head where qualified. Keep the strongest
  M1 path if wider Prefill loses on the complete request.
- **E4B reader ports.** [Layer 24 at M48](../experiments/gemma-prefill.md#accuracy-and-shared-reader-isolation)
  was bitwise exact with K/V alone grouped. Grouping other inputs changed
  relative L2 by 3.43%. First retain separate wide readers. Test K/V grouping
  at the target width and precision on local and global readers before extending
  it. A correct alternative already exists.

## Two outstanding Qwen failures

For Push 1, retain the stable packed 0.8B path and the working Qwen4
SpecFerry path. The replacement experiments below are follow-ups. Preserve
all holds regardless of the publication milestone.

### Qwen3.5-0.8B mixed-width repeatability

**A replacement is plausible. The original graph stays on hold.**
In the [row-swap control](../performance/qwen35-performance.md#repeatability),
31 of 33 comparisons changed Q/K/V, starting at zero-based row 77 regardless
of which text occupied it. Restoring the input produced a peak error of
0.07422 above the 0.05 diagnostic guard. The layer-21 front alone can drift
before the recurrent solve or asynchronous copy. Exposing intermediate outputs
changed layout and memory and gave two stable 32-pass runs with identical
weights. This narrows the search to the compiled front and buffer use. It
does not identify a bad kernel or explain the earlier 36.6% state deviation.

1. Compare archived layouts, memory lifetimes, padding and convolution inputs.
   Use the stable instrumented graph as a diagnostic control only.
2. Try a new M64 layer-21 front and matching downstream width, carrying the
   convolution history and recurrent state across blocks. If it drifts, use
   serial M1 for that layer. Keep layer 8 serial independently due to its
   [12.202% parallel state error](../performance/qwen35-performance.md#repeatability).
3. Require two fresh 32-pass fixed-input sequences with bitwise repeatability,
   shifted content, reset and nonzero history. Compare layers 17–21 against
   the serial reference, then the entire request and first Decode. Any repeat
   drift blocks that build. A changed arithmetic order needs its own error report.

### Qwen4-9B-A3B Session

**A shape workaround exists for one fragment. Safe repeated execution remains open.**
The [C128 W8 layer-3 Session](../experiments/qwen4-decode-investigation-results.md#official-llm-session)
with compiled widths [1,128] chose 3763 instead of 290 for one row. The first
Decode after three rows produced nonfinite logits. Removing the experts did
not resolve the one-row failure. M128 alone and [8,128] handled the logical
single row. On the real 96+15 replay the latter matched 14/16 FP32 slice IDs.
On a separate four-position control the M8 and [8,128] builds agreed bitwise
on all 16,384 FP16 logits. In the archived 96+15 replay, [8,128] matched
M128 bitwise on the first row and M8 on the following 15. All 16 slice
IDs agreed across these three builds. Internal dispatch remains unobserved.
The four-layer [8,128] fragment took about 61.8 ms per incremental row against
31.1 ms for SpecFerry. Neither path included the full vocabulary projection.

Separately, the [repeated two-layer M8 Session](../experiments/qwen4-decode-investigation-results.md#decision-and-outstanding-checks)
timed out during shutdown and device memory did not return, even though
all 65,536 final FP16 logits matched the successful run. See the offline
comparison in `.cache/rk1828/queue-1220-1255/evidence/session-feasibility.md`.
A fresh post-reboot
single-layer M128 pass reproduced 4096 logits and released memory. It did not
test the failed lifecycle. **Do not retry the held workload.** Compare archived
shape dispatch, masks, state ports and destruction sequences offline. Require
a separately cleared lifecycle and a distinct supervised candidate before
device work. Require finite outputs, retained history, reset, shutdown and
delayed release before any larger conversion. Keep Qwen4 SpecFerry independent.

## Gemma memory and MoE feasibility

The following estimates use actual M1 weight file sizes, with decoder sum D
and head sum H in MiB. Assume a second decoder bank of equal size, one head
and perfect four-card balance. The estimate excludes workspace, KV, IO,
staging and SDK copies. The 768 MiB column adds the existing planning reserve
once per card. Compare against the previous **5083.70 MiB** warm free DDR per
card. Recheck actual per-core and per-card plans before any load.

| Model | Decoder | D | H | (2D+H)/4 | With reserve |
|---|---|---:|---:|---:|---:|
| Gemma4-12B | W4 | 6011.14 | 555.03 | 3144.33 | 3912.33 |
| Gemma4-12B | W6 | 8772.35 | 810.03 | 4588.69 | 5356.69 |
| Gemma4-12B | W8 | 11371.10 | 1050.03 | 5948.06 | 6716.06 |
| Gemma4-14B-A4B | W4 | 7254.98 | 407.03 | 3729.25 | 4497.25 |
| Gemma4-14B-A4B | W6 | 10683.13 | 594.03 | 5490.07 | 6258.07 |
| Gemma4-14B-A4B | W8 | 13799.23 | 770.03 | 7092.12 | 7860.12 |

These are estimates for duplication. The actual [12B W4 plan](model-portfolio.md#resident-gemma4-12b-generation)
already used **4831.59 MiB/card** with reserve and eight head slices. W6/W8
M1 plans are 3675.20/4384.88 MiB. Before Push 1 qualify M1 and any wide path
that already fits. Retain M1 alone if the second bank fails admission.
The 12B W4 run with four serial layers took 36.98 s TTFT versus 10.92 s
with all layers wide and a different head layout. Partial coverage can be costly.

### Weight sharing and common subgraphs

**Why first.** The estimated duplicated 12B W6 bank exceeds historical free
DDR by 273 MiB/card including reserve, even before adding the missing runtime
costs. The equivalent gaps are 1632 MiB for 12B W8 and 1174 MiB for 14B W6.
These are average deficits under perfect balance. The actual fit depends on
the tightest card and core. Enabling a full wide path is a useful outcome even
if the isolated kernel takes the same time.

1. **Prepare during P0.** Record compiler constants, workspace, live DDR and
   head placement for the existing loads. Identify which layers have identical
   precision, packing, scales and layout across widths. Check the public
   runtime's allocation ownership and lifetime rules. Use the small W4 probes first.
2. **Bound device duplication.** On 12B W4, use one local and one
   global layer. Compare M1 alone, M128 alone, both independently loaded, and
   both with a supported shared allocation or a single multi-shape graph.
   Match cores and head layout. Subtract a warmed empty baseline, separate IO
   and workspace, and measure the incremental cost of adding the second width.
   A common file, equal values, fewer host mappings or shared scratch cannot
   establish shared device weights.
3. **Check correctness and cost.** Keep mutable state separate. Alternate
   widths with nonempty history, reset and release in supported orders.
   Verify valid rows, KV, first Decode and subsequent IDs against the same
   precision. Measure setup, switch latency, steady Decode and request wall.
   Stop if ownership is ambiguous, savings vanish or the deployment cannot
   fit. Do not alias undocumented device buffers.
4. **Expand only where justified.** Target all 48 layers of 12B W6 first.
   Compare against the matching W6 M1 control. Then evaluate W8 and the
   14B W6 MoE route if its representative layers passed. Extend to other
   applicable precisions on demonstrated capacity or latency benefit.
   If direct reuse is unavailable, try one shared fixed-width linear and
   normalization path with history-specific attention as an
   [llm.npu adaptation](../../../TODO.md#llmnpu-methods-to-revisit). Include all
   added graph calls, layout conversions and transfers in the comparison.

### Multiple graph widths and binary tails

**Keep this experiment even if direct weight sharing fails.** First estimate
the benefit from real tail frequencies and existing timings. Then start on
E4B W4, where M128 and M1 already coexist. Use 12B only after budgeting
resident memory. Evaluate the graph formats and the dispatch policy separately.

- **Static widths.** Repeat M128 for full blocks. For the remainder
  `r = input_tokens % 128`, consider M64, M32, M16, M8, M4, M2 and M1.
  Execute the widths corresponding to set bits in descending order, advancing
  the absolute position by the valid rows each time. For 493 tokens this is
  `3 × 128 + 64 + 32 + 8 + 4 + 1`. An aligned prefix needs no tail graph.
- **Dynamic shapes.** If supported, compare a single compiled graph accepting
  a declared set of widths or integer multiples of a base chunk with repeated
  calls to one static chunk. Check compiled constants and actual peak DDR
  independently. A dynamic interface alone proves neither sharing nor speed.
- **Dispatch policy.** Compare padded M128, the current M1 crossover, one
  intermediate width and exact binary decomposition. Estimate total cost
  using graph time, dispatch, history refresh, KV repacking and the effect
  of extra resident graphs on Decode. Exact coverage may lose to padding.

Use a CPU planner to check all 128 remainders and shortlist useful widths
before compilation. Start with remainders 0, 1, 3, 64, 65 and 127. The last
case needs seven exact calls but only one pad row. Preserve position, causality,
reader ownership, recurrence and first Decode. Compare full requests on real
inputs, including a held-out tail. Add a width only when its measured benefit
covers the extra memory and switching cost. Keep M1/M128 as the fallback.

### Gemma4-14B-A4B first screen

**December 20 hold.** Card 0 returned `ACK_FAIL` while fetching the W6
C512 local M16 output. A separate previously passing W8 control then failed
at the same API. Memory release and health reports alone cannot qualify the
card. Retain both failures in `.cache/recovery/incidents.md`. Keep the original
M8 and M16 graphs out of all queues. M8 was never executed.

After the December 20 reboot, four cold and four warm W8 controls matched
bitwise. Three joint Qwen4-9B-A3B W8 requests (96 inputs, 16 outputs each)
matched the reference IDs. The four cards released with 5083.70 MB free each
and zero PCIe errors. This qualified the fresh controller for unrelated work.
The Gemma holds remain in force. Evidence is under
`.cache/rk1828/feature-1414/dispatch/qualify/results/`.

| Layer 0 export | Command bytes | Execution evidence |
|---|---:|---|
| Packed M1 | 289,280 | 13.18 ms median over five synthetic graph runs |
| Packed M8 | 25,355,264 | Held |
| Packed M16 | 53,084,672 | Output retrieval failed |
| M16 with expert contributions zeroed | 202,240 | Compiler isolation only |
| M16 with eight groups of eight experts | 262,144 | Offline candidate only |

The original M16 allocation estimate was 456.15 MiB including the probe's
buffers and reserve. Removing the expert calculation isolated the command
growth. The [grouped implementation](../../../tools/deploy/export/rk1828/gemma4/moe.py)
keeps all experts and the same top-eight routes, reducing each projection
from 45,056 to 5,632 columns. Accumulating eight partial sums changes
rounding. With 16 checkpoint embedding rows and 31 distinct selected experts,
the FP32 expert output had relative L2 error 6.35e−7 against the reference.
This does not establish the device failure mechanism or W6 equivalence.

After fresh qualification, keep any [isolated trial](../../../framework/devices/rk1828/probes/row_probe.rs)
separate from the baseline queue. Check layout, command size, per-core
workspace and release before interpreting timing. Follow with a warm W8
control before further work. The probe's 1 MiB file limit applies only to
these specific diagnostic graphs. The runtime has no established threshold
from this experiment.

**New CPU-only check.** On fpga02, compare [PackedExperts](../../../tools/deploy/export/rk1828/gemma4/moe.py)
against a direct sum over eight selected experts per row. FP32, one thread,
seed 1828, 64 experts, hidden/intermediate sizes 32/16, Gaussian inputs and
router logits, softmax over the selected eight, expert scales 0.7–1.3 and GELU.
M8 and M128 relative L2 were **1.72e−7 and 1.80e−7**. The rows touched 40
and 64 distinct experts respectively. This tests multi-row algebra only.
It uses synthetic weights and says nothing about RKNN conversion or speed.

The current graph evaluates packed projections across all experts. A single
128 × 64 × 704 FP16 intermediate costs 11 MiB. The dense Gemma exporter
also restricts supported layouts. Proceed in this order.

1. Verify the real W6 reference for a local layer (0) and a global layer (5).
   Preserve the dense branch, selected IDs, normalized/scaled weights, rotary
   positions, valid KV and residual output. Check M8 or M16, then one larger
   width only if both layer types pass. Validate unpadded and partial blocks.
2. Inspect compiler memory and complete layer time. Advance to 30 layers
   only with a safe placement and a credible request gain. Prefer W6, keep
   W8 as a control and time W4 separately with the retrieval failure disclosed.
3. The installed 12B Session exporter assumes 48 unified-text layers of
   width 3840 and W4. The 14B checkpoint has 30 text layers of width 2816,
   a dense branch and top-eight routing over 64 experts. The adapter blocks
   conversion before toolkit support can be tested. Reopen with local and
   global W6 layer checks using the checkpoint evidence in
   `.cache/rk1828/queue-1220-1255/evidence/session-feasibility.md`.
   A missing adapter is a porting task. Record any actual unsupported operation
   before ruling out conversion. Stop at the first reproducible incompatibility.

#### Grouped MoE Session hold

The adapter exported local L0 and global L5 with eight groups of eight experts.
Before quantization, routing IDs, scaled weights, dense output and KV matched
the CPU reference. Both W6 Session graphs compiled. The local graph reports
a 1024-token window with 2048 rotary positions. Keep these lengths separate.

| Layer | Command bytes | Estimated MiB including duplicate IO | Device result |
|---|---:|---:|---|
| L0 | 4,607,488 | 392.21 | First 128 rows failed before valid output |
| L5 | 4,992,512 | 416.27 | Withheld |

On December 23 the same card passed the W8 control immediately before L0
and returned ACK_FAIL on that control afterwards. This occurred on a different
card from the December 20 incident. The cause remains unknown.
Hold both original TopK probes and their full conversion. The four-stage
8/8/8/6 split and hidden-state forwarding are unverified on hardware. See the local incident ledger
and `.cache/rk1828/moe-session-Dw2Fawo4/` for the separate controllers.

The replacement counts higher scores and breaks ties by ascending ID, avoiding
dynamic index consumers. W6 C2048 L0/L5 probes ran 128 rows in 37.118/38.899 ms
with no new hardware fault. Cosine against FP32 was 0.983152/0.993679, but
L0's worst row was 0.714830 and the split comparison reached only 0.989252.
This permits diagnostic offline compilation only. The cause of ACK_FAIL remains
unconfirmed. Preserve `.cache/rk1828/gemma-session-diagnostic-1854/`.

#### Gemma4-14B-A4B host-selected experts

At M16, returning TopK values and indices worked on one and eight cores.
Masks and weighted expansion from supplied indices matched exactly. A single-core
graph consuming fresh TopK indices (cast, broadcast subtraction and packed output)
returned ACK_FAIL without explicit Gather. Keep it on hold. This does not identify
the failing instruction or prove that the Session failure has the same cause.

The W6 C512 M16 split in `gemma4/routed_layer.py` passed the floating-point
layer and KV checks for L0 and L5. Both pairs compiled. The single-core producer
returns KV and probabilities and keeps the residual for the eight-core FFN.
Only routing probabilities and scales cross the host boundary for selection
(4 KiB per chunk). The probe also transfers layer inputs, KV and final outputs.
The two residual ports agree on core 0, FP16 shape and 90,112 bytes.
Both M16 probes borrowed the residual directly. Median first-block time including
history initialization was 28.13 ms (L0) and 45.74 ms (L5). Output relative L2
was 1.80% and 1.31%, KV 1.35% and 2.27%. Each selected 127/128 reference experts.
In the subsequent multi-chunk replay, incremental KV writes reduced M128 total
time from 127.23 to 118.60 ms (L0) and 159.80 to 145.16 ms (L5). These are
isolated layers. With SpecFerry M128 scores, ranks eight and nine tied in 5/128
rows at L5 and none at L0. A threshold alone cannot guarantee exactly eight
experts. This does not establish how Session selects experts or why it failed.

Four cards held all 30 W6 C512 layers with CPU expert selection. Median Prefill
times over three runs were 2.154, 4.251, 6.362 and 8.483 s at 128, 256, 384 and
512 inputs. Last hidden rows were bitwise stable. First IDs matched grouped M1
except at 128 (100 vs 236909). These timings exclude wide-bank release and
head loading. For generation, `--routed-generate BANK M1_BASE IDS MAX_NEW --greedy`
keeps compact updates in host history, releases the wide bank, then loads the
head. The first Decode step opens M1 and uploads full history. Subsequent steps
write one row. At capacity only the first prediction is possible.

The held L0 Session ONNX routes TopK indices to Unsqueeze and Cast. The public
RKNN3 1.2.0 header exposes no per-router callback. Check the actual compiled
consumers before assuming a common failure. A Session graph with fixed routing
can isolate the dependency but cannot validate input-dependent generation.

## Context and long outputs

### C512 to C2048

**December 20 placement screen.** These are predicted peaks from RKNN3
allocation reports and the proposed mapping, in MiB. The card column
includes a 768 MiB reserve. A pass still needs live device headroom,
verified deployment, boundary validation and actual generation.

| Model and schedule | Capacity | Decoder bits in order | Peak core | Peak card | Disposition |
|---|---:|---|---|---|---|
| Qwen3.5-0.8B packed | 2048 | 4 / 6 / 8 | 524 / 453 / 520 | One card | W4 diagnostic, [W6/W8 measured](../performance/context-scaling.md#packed-decoder-qualification-and-capacity) |
| Qwen3.5-9B M1 pipeline | 2048 | 4 / 6 / 8 | 260 / 314 / 364 | 2158 / 2661 / 3134 | All three pass static checks |
| Qwen4 paired workers | 2048 | 4 / 6 / 8 | 521 / 590 / 681 | 3079 / 3494 / 3955 | W4 screened through 1920 inputs, W6/W8 above 550 MiB per core |
| Qwen4 revised core placement | 2048 | 6 / 8 | 533 / 495 | 3494 / 3955 | [State controls passed, generated through 1920 inputs](../performance/context-scaling.md#revised-qwen4-placement-at-c2048) |
| Qwen4 paired workers | 1024 | 6 / 8 | 498 / 589 | — | W6 fits, W8 remains above the guard |
| Gemma4-E4B M1 | 2048 | 4 / 6 / 8 | 272 / 319 / 363 | 2465 / 2777 / 3071 | M1 passes static checks |
| Gemma4-14B-A4B M1 | 1024 | 6 | 510 | 4266 | [Extended card check](../performance/context-scaling.md#gemma4-longer-contexts), unchanged 512 MiB per core |
| Gemma4-12B paired M128/M1 | 2048 / 1024 | 4 / 6 | 477 / 485 | 3900 / 3960 | [Both screened](../performance/context-scaling.md#gemma4-longer-contexts) |

Four Qwen4 workers instead of five still need 585/676 MiB on the
busiest core at C2048 W6/W8. Use the revised five-worker mapping for
these cases. Do not budget from aggregate DDR alone.
On 12B the pilot projections for W6 C2048 and W8 C1024 were already
about 590 and 592 MiB per core. These are estimates from representative
layers. Two isolated compiler failures during memory optimization
(W4 layer 44 and W6 layer 43) succeeded in separate work directories.

The revised Qwen4 placement uses five workers per card. Four placement
tests and eight input checks passed without opening device graphs. See
`.cache/rk1828/queue-1220-1255/evidence/paired{6,8}.audit`. The original
over-budget placements stay excluded.

E4B needed a separate wide layout. For example, the original C1024 mapping put
two local readers and a global reader on the same core (layers 33, 37,
41), about 620 MiB before any other graph. The revised C1024 M128 layout
passed W4 and W6 with maximum projected node costs of 466.50 and 474.78 MiB
and generated through 896 inputs. Retain the W8 C512 M128 and C2048 M1
controls until the C1024 evaluation finishes. See the
[C2048 reader breakdown](../performance/context-scaling.md#e4b-cache-and-graph-memory).

### Gemma4-14B-A4B fixed KV budgets

On 14B, separate compiler allocations from the two IO allowances and the
0.25 MiB allowance in `graph_cost`. For global layer 5, W4 C2048 needs
408.83 MiB in the compiler report and 537.20 MiB in the placement budget.
The respective figures are 526.14 and 654.51 MiB for W6 C2048, and 552.83
and 617.14 MiB for W8 C1024. The largest free core had 639.50 MiB.
Moving an intact graph to an empty core cannot cover W6. W8 would leave
22.36 MiB, below even the 47 MiB used for the qualified 12B placement.
The second allowance is conservative. The static M1 path in
[`Graph::bind`](../../../framework/devices/rk1828/graph/graph.cpp) allocates one device buffer
per port and reuses it for synchronization and execution. The Rust history
is on the host. Three archived 12B probes measured free node memory after
model initialization and again after binding. The decrease was the summed
aligned buffer sizes plus 4144 bytes per port. The model itself consumed
160512 bytes more than the largest reported allocation. These measurements
support a placement estimate, but do not establish A4B execution peaks.
See `.cache/rk1828/a4b-io-1221/evidence/allocation.tsv`.

Use `gemma_package --fixed-kv-budget` only for the two M1 configurations
below. Count the padded, page-rounded K and V inputs once. Preserve all
compiler allocations, both allowances for the other ports and the 256 KiB
graph reserve. No buffers are shared between graphs. Keep the 8/7/8/7
layer distribution. Put the largest graphs on cores 0 and 1 and the four
vocabulary slices in pairs on cards 1 and 3.

| Compiled plan (MiB) | Local | Global | Minimum core margin | Peak card with 768 MiB reserve |
|---|---:|---:|---:|---:|
| W6 C2048 | 466.96 | 590.54 | 48.95 | 4627.29 |
| W8 C1024 | 514.14 | 585.17 | 54.33 | 4952.14 |

The 30-layer reports and matched heads for both profiles are available on
fpga03 under `~/models/SpecFerry/work/a4b-io-1221-r2/evidence/`.
These are placement calculations from the compiled artifacts. Recheck live free
memory. Require less than 5000 MiB per card including reserve, less than
592 MiB on cores 0 and 1 and less than 550 MiB elsewhere. Preserve 64 MiB
free per core except for global graphs on cores 0 and 1, which require at
least 47 MiB. Check host headroom independently, especially the W8 weight
payload of about 14.23 GiB. Confirm the node delta after binding and first
use on a supervised single global layer before accepting a full deployment.
The changed estimate does not imply a runtime speedup.

**14B W8 C2048 exclusion.** The two M1 pilot compiles on fpga03
(`~/models/SpecFerry/work/a4b-w8-c2048-1221/evidence/forecast.json`)
gave 570.26 MiB for local layer 0 and 697.28 MiB for global layer 5
under the fixed KV budget. The global layer alone exceeds the largest
recorded free core of 639.50 MiB. Adding the measured local and global
deltas to the C1024 plan with unchanged heads projects 5457, 5274, 5457
and 5401 MiB per card including reserves. These are offline estimates.
Exclude 1025/16 and 1920/16 from Push 1. Retain W8 C1024. Reopen only
with evidence addressing both per-core allocations and the card budget.

### Gemma4-12B W8 C2048 pilots

**Push 1 exclusion.** Omit 1025/16 and 1920/16 for 12B W8 from the
required count. Both exceed C1024. Reopen only with credible evidence
for a placement that meets the per-core and per-card budgets. The 14B W8 exclusion has separate evidence above.

For 12B W8 C2048, separate M1 pilots on December 21 cost 378.55 MiB
(local layer 0) and 540.97 MiB (global layer 5) under the same rule.
Ten local layers, two global layers, a 263.43 MiB head and the 768 MiB
reserve project 5899 MiB per card versus 5084 MiB free. Even two local
layers on one core would need 757 MiB. The paired M128/M1 local pilot
also projects 697 MiB for two layers on one core. These are estimates
from compiler reports, not board failures. Keep C1024 as the W8 control.
The M1 pilot evidence is in `~/models/SpecFerry/work/baseline-repeat-ngdrhd`
on fpga03.
See `.cache/rk1828/baseline-1220-1012/evidence` for allocation tables
and `~/models/SpecFerry/work/baseline-1220/capacity` on fpga03 for
the dense exports. Qwen4 attention reports came from fpga02.

Keep 384/16 at C512 as the common control. Repeat it on the larger graph
once per changed layout to isolate capacity cost. Begin with E4B, then 12B
and Qwen as each placement qualifies. Use C1024 as an intermediate check
where available. A safe C2048 graph can serve shorter requests. Expand
the short-output screen to **every applicable precision**, including slow
models. Only the output length is subject to the Decode time rule.

- The [Gemma exporter](../../../tools/deploy/export/rk1828/gemma4/rows.py) and
  runner now use absolute positions and full backing storage. A prefix mask
  alone would retain expired keys. For absolute query p and local window W, expose
  keys from max(0, p−W+1) through p, including the current key. Global layers
  retain the entire causal prefix. Verify the checkpoint convention.
- **CPU index check.** With W previous rows and 128 new ones, a full-prefix
  mask exposes 1+…+128 = **8256** expired query/key pairs per head. The block
  needs W+127 distinct positions across queries, 639 at E4B's W512 and 1151
  at W1024 on 12B/14B. A ring holding only the last W keys after the entire
  append can lose early rows' history. Start with a full backing store and
  explicit absolute positions if it fits. Otherwise preserve the old prefix
  until all affected consumers finish. Check shared readers before eviction.
- Test positions W−1, W and W+1, rollover during Decode, retained versus
  replayed history, absolute rotary positions, padding, reset and the last
  legal output. Check 511/512/513 and 1023/1024/1025 in CPU fixtures.
  Keep 513 and 1025 for timed generation. Use a targeted device replay for
  each changed window implementation. Check global KV and recurrent state
  separately. Reject a one-token overflow before loading or altering state.
- Budget longer histories separately for each graph. Reuse capacity-independent
  weights only with matching contracts. Respect actual Session limits. E4B
  C16384 and Qwen3.5-9B C57344 already cover the proposed lengths. Local 12B
  C1024 and 0.8B C512 require larger packages for longer cells. The excluded
  12B Firefly C40960 package stays excluded.

### Gemma4-12B node headroom

The 512 MiB default in `common/placement.py` is an admission policy. The
December 20 node query reported 614.50, 619.90 and 639.50 MiB free on 4,
8 and 20 nodes respectively. Even the largest leaves only 575.50 MiB after
the 64 MiB safety margin. Do not infer a guaranteed contiguous allocation.

For paired M64/M1, representative local/global graph budgets were
290.18/362.27 MiB (W6 C2048) and 291.15/337.58 MiB (W8 C1024). With 40 local
layers on 32 nodes, some node must take at least two local layers under
whole-layer placement. Estimated local pairs alone need 580.36/582.30 MiB.
These estimates use layers 0 and 5, including IO, and are not allocation
tests. Neither relaxing the default to 550 MiB nor reordering alone is a
credible fix with the original margin. The resident 12B packer and Rust
runner already use 550 MiB, overriding the 512 MiB generic default.

For a 12B-only feasibility check, put two local layers on each of cores
0, 1, 3, 6 and 7 per card. Use cores 2 and 4 for one global layer each and
core 5 for that card's vocabulary slice. With actual head sizes, rounded-up
sample costs and the 768 MiB card reserve, M128 projects to 4653.77/4669.77
MiB per card (W6 C2048/W8 C1024). Minimum free node margins are 49.10/47.92
MiB. M64 projects to 59.12/57.18 MiB. A 47 MiB margin fits the forecast only.
Reducing the margin alone cannot override the resident cap. Require full
layer reports, a matching runner plan, fresh node checks and supervised
correctness and release evidence before accepting an exception. No global
limit changed. See `feature-1414/evidence/headroom` for the offline sweep.
Evidence under `.cache/rk1828/` in `queue-1220-1255/results/nodes/stdout.log`
and `feature-1414/evidence/node-budget.txt`.

**December 20 deployment.** The 48-layer reports and live node queries
gave maximum planned card/core costs of 4653.64/590.38 MiB at W6 C2048
and 4669.65/591.56 MiB at W8 C1024. The minimum planned slack was
49.12/47.94 MiB. These are admission estimates, not sampled high-water
marks. Both placements completed generation and released. W6 returned
identical 64-token answers at 896 inputs on C1024 and C2048. TTFT rose
from 41.88 to 48.25 s and wall time from 92.51 to 127.08 s. W8 C1024
took 39.49 and 91.50 s. See `feature-1414/validation/evidence/u{6,8}-window.admit`
and the corresponding `results/u{6,8}-maximum` logs.

### Reuse across context lengths

Keep the compiled ceiling C, valid history L and query width M independent
where the backend permits it. Increasing L within a supported capacity
does not require recompilation. Masking alone need not reduce allocated
bytes or execution time. Keep a small set of execution shapes and count
all resident weights, workspace, KV, padding and transitions. Avoid assuming
each (C, M) pair needs a separate resident model.

Industry examples address different costs. [Qualcomm AI Hub](https://github.com/qualcomm/ai-hub-models/blob/main/tutorials/llm/onboarding.md)
links two widths with shared weights. [Core ML](https://developer.apple.com/videos/play/wwdc2024/10159/)
combines flexible input lengths with in-place model state.
[TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/1.3.0/features/attention.html)
supports paged KV storage, sliding windows and chunked Prefill. Paging
controls allocation. Full attention still reads the valid prefix.

**After Push 1**, test the following in order. Reuse the same precision and
request IDs. Compare complete TTFT, first and later Decode steps, live
memory per core and card, reset and state against the full-history control.

1. Inspect existing Session packages at a supervised untimed load.
   [RKNN3 1.2.0](https://github.com/airockchip/rknn3-toolkit/blob/main/rknn3-runtime/rknn3-api/include/rknn3_api.h)
   exposes `RKNN3_QUERY_LLM_CONFIG` then `RKNN3_QUERY_ATTENTION_CONFIG`.
   Record KV type, windows, length groups and tokens per page. Query
   `RKNN3_QUERY_KVCACHE_PAGE_INFO` per core and
   `RKNN3_QUERY_KVCACHE_LEN_GROUP_INFO` for the supported layouts.
   Page binding and length groups are mutually exclusive. Binding pages
   does not raise the compiled ceiling. A non-paged model can return zero
   cache types. Ordinary graphs with explicit KV tensors cannot assume
   either mechanism. No Session paging claim follows from the API alone.
2. Compare separate and KV-only grouped ports at E4B layers 24 and 29.
   Trace logical bytes, padding, port plans, internal memory and actual
   live allocations separately. Check whether sequential graphs can reuse
   workspace safely. Include any repacking and synchronization in timings.
3. Bound the 35 local layers by W512 using the rollover checks above.
   Preserve the full 639-position union for M128 until all readers finish.
   Keep absolute rotary positions. Leave the seven global layers unchanged.
4. Test the [12B shared-weight shape pair](model-portfolio.md#one-weight-allocation-for-two-widths)
   on E4B. `rknn3_set_shape` selects only precompiled variants. Include
   history refresh and switch costs. Compare with the existing two banks.
5. For global attention, try fixed KV tiles with [online softmax](https://developer.nvidia.com/blog/tuning-flash-attention-for-peak-performance-in-nvidia-cuda-tile/).
   Merge running maxima, denominators and weighted outputs across tiles.
   Check numerical drift and cost per tile, including dispatch and reductions.
   Compare with query-side chunk sharing independently before combining them.
   Consider 16K or 32K only after memory and execution costs are validated.

### Decode admission

For target output cap N, take the **maximum** post-first-token Decode rate
over any shorter, complete, untraced generation with actual output 2 ≤ n < N.
Pool input lengths within the same model, precision, backend and execution
configuration. Include early end-of-sequence (EOS) results. Keep all observed
quality failures visible. Exclude invalid hardware runs, forced continuations,
replays, setup, warmups, callback-only rates and rates omitting the transition.
Use historical configurations for planning. Seed a newly deployed configuration
with a 2–8-token generation when no shorter sample exists. Never borrow a
faster backend's or a different precision's rate.

```text
r_max(N) = max((n - 1) / (generation_wall_s - TTFT_s))   over qualifying n < N
estimate_s(N) = (N - 1) / (1.25 * r_max(N))
✅ test       if estimate_s(N) <= 60
⏸ defer      otherwise, or pending a shorter measurement
```

N includes the first token. Apply 1.25 exactly once, before rounding.
For a budget B in seconds the cap bound is floor(1.25 × B × rate) + 1.
At **B = 60** this is floor(75 × rate) + 1. The minimum rates for 16, 64,
128, 256, 512 and 1024 outputs are 0.200, 0.840, 1.6933, 3.400, 6.8133 and
13.640 tok/s respectively, rounded for display. Recompute from full-precision
measurements after a shorter result, optimization or approved budget change.
Log the source request, actual counts, raw times, estimate and decision.
Never feed an estimated rate back into the next estimate.

This is a scheduling limit for **post-first Decode**. It excludes setup,
Prefill, TTFT and reset. Keep the fixed supervision deadlines independent.
If actual Decode exceeds the estimate, report it. If it exceeds 60 seconds,
pause further repeats of that case for review. Check N=256 at 3.400 tok/s
(exactly 60 seconds), just below that rate (defer), n=N (exclude), n=1
(undefined), and an early EOS at n=12 (eligible for later caps above 12).

**Planning estimates from short historical runs.** For the retained long
answer task choose the largest eligible cap from 16, 64, 128, 256, 512 and
1024. Only that cap enters the workload matrix. Intermediate caps are no
longer separate tests. The times below assume the output reaches its cap.
Capacity and device admission remain separate requirements.

| Backend and model | Decoder / historical C | Peak tok/s | ✅ Long cap | Estimated Decode s | ⏸ Next cap |
|---|---|---:|---:|---:|---:|
| SpecFerry Qwen3.5-0.8B | W4 / 128 | 10.520 | 512 | 38.86 | 1024 |
| SpecFerry Qwen3.5-0.8B | W6 / 512 | 14.930 | 1024 | 54.81 | — |
| SpecFerry Qwen3.5-0.8B | W8 / 128 | 10.235 | 512 | 39.94 | 1024 |
| SpecFerry Qwen3.5-9B | W4 / 512 | 3.585 | 256 | 56.90 | 512 |
| SpecFerry Qwen4-9B-A3B | W4 / 128 | 2.383 | 128 | 42.63 | 256 |
| SpecFerry Qwen4-9B-A3B | W8 / 512 combined | 2.733 | 128 | 37.17 | 256 |
| SpecFerry Gemma4-E4B | W4 / 512 with M1 tails | 3.412 | 256 | 59.78 | 512 |
| SpecFerry Gemma4-12B | W4 / 512 wide | 1.445 | 64 | 34.87 | 128 |
| SpecFerry Gemma4-14B-A4B | W4 / 512 diagnostic | 2.262 | 128 | 44.91 | 256 |
| SpecFerry Gemma4-14B-A4B | W6 / 512 | 1.776 | 128 | 57.21 | 256 |
| SpecFerry Gemma4-14B-A4B | W8 / 512 | 1.702 | 128 | 59.70 | 256 |
| Session Qwen3.5-0.8B | W4, W6, W8 / 512 | all above 110 | 1024 | <7.45 | — |
| Session Qwen3.5-9B | W4 / 57344 | 28.073 | 1024 | 29.15 | — |
| Session Gemma4-E4B | W4 / 16384 | 49.748 | 1024 | 16.45 | — |
| Session Gemma4-12B | W4 / 1024 | 32.259 | 1024 | 25.37 | — |

Use the original times for borderline decisions. E4B needs the observed
386/12 result to reach 256. The 14B W8 estimate relies on a single 384/16
measurement. Other configurations need their own short result. Re-evaluate
the cap at the target deployment before running the long answer.

### Workload matrix

Keep **seven requests per selected path**. This selection supersedes the
proposed timing sweeps in the [portfolio](model-portfolio.md#workloads-and-evidence).
Use actual rendered IDs including special tokens. Require
input + cap ≤ C and check the backend's terminal position convention. The
minimum C column assumes available capacities of 512, 1024 and 2048.

| Input | Output cap | Minimum C | Purpose |
|---:|---:|---:|---|
| 64 | 16 | 512 | Short request, cold state and reset check |
| 193 | 64 | 512 | Irregular 65-row tail and constrained rewrite |
| 384 | 16 | 512 | Three full M128 blocks, common historical control |
| 513 | 16 | 1024 | One-row tail and first E4B local-window crossing |
| 896 | Largest admitted cap | 1024 through 128 outputs, otherwise 2048 | Seven full blocks followed by sustained Decode |
| 1025 | 16 | 2048 | Eight blocks plus one row and W1024 rollover |
| 1920 | 16 | 2048 | Fifteen blocks, near-capacity retrieval at both ends |

- Apply the time rule to each retained cell. Test every eligible one and
  report deferred or blocked cases explicitly. Missing capacity is distinct
  from slow Decode. For example, 896/1024 passes the time screen for 12B
  Session but exceeds its current C1024. Preserve this gap. A matched
  896/64 request fits that package. Never mark a shortened test as complete.
- Run the seven cases on the selected whole-model path per applicable
  precision. Use only the common control and the affected boundary for
  individual feature comparisons. Reuse matching evidence. Keep a matched
  Session comparison at the common feasible cap if the two maxima differ.
  Measure an independent longer Session case only once per distinct package
  and workload, without repeating it for each SpecFerry comparison.
- Remove the separate 192/384 output tiers, 1536 input sweep, redundant
  aligned and adjacent lengths, and full grids for every feature toggle.
  Keep last-position, overflow, causality and reset checks in focused tests.
  Keep the [quality screen](#quality-and-performance) separate. Do not time
  every quality prompt three times unless it is also a performance case.
- Choose natural tasks likely to reach the requested length. Keep native EOS,
  record actual length and stop reason, and report an early stop as a short
  answer. If necessary use a different long-answer prompt. Label any forced
  fixed-history replay separately.

**Planning cost.** Using one SpecFerry path per model (0.8B W6, Qwen3.5-9B
W4, Qwen4 W8, E4B W4, 12B W4 and 14B W6), the previous sweep had 258 eligible
cases. The revised sweep has **42** if C2048 fits and all short controls qualify.
At the historical rates with the 1.25 allowance, post-first Decode to the cap
takes about **9 min 10 s** for one pass or **27 min 31 s** for three, down
from about 10 h 26 min for the earlier three-pass estimate. This excludes
Prefill, loading, reset, supervision, other precisions, Session, extra controls
and quality screening. Actual wall time can be much longer. For instance,
14B W6 at 384 inputs already took about 208 s to first token. Check the
whole-request budget before admitting a longer input and report any block.

## Quality and performance

1. For scheduling or layout changes require bitwise same-precision valid rows,
   live KV, recurrent and convolution state, selected IDs and reset on fixed
   histories. For changed arithmetic, record first divergence, maximum absolute
   and relative L2 errors, route changes and answer differences. Enforce existing
   model-specific guards. Retain diagnostic results separately. Session state
   can only be checked through exposed outputs, reset and continuation.
2. Run the [20-task quality screen](model-portfolio.md#precision-decisions)
   with the same templates, stop policy and BF16 reference. Prefer W6 over W8
   only with at most one loss, no new critical failure or instability, measured
   memory savings and no repeatable W8 latency advantage. Record shared failures.
   The [short-answer fixture](../../../tests/fixtures/rk1828/precision-screen.json)
   has four prompts per category, with one held out in each. Use the model's
   non-thinking chat template, greedy override, native stop IDs and cap 16.
   Record exact ID agreement with BF16 separately from trimmed answer matches.
   Inspect format violations, truncation and shared failures before judging
   quality. These short checks alone cannot establish long-answer quality.
   Preserve W8 controls. Keep W4 as an independent quality and performance line.
3. Follow the [measurement contract](../deployment/inference-roadmap.md#measurement-contract).
   Use three or more warm untraced repeats for reported timings, reverse candidate
   order, and report median and range. Keep setup and reset separate. Include
   all required work in TTFT and generation wall. Report N/wall and post-first
   Decode in tok/s, first transition and later steps separately. Time estimates
   use the observed maximum only for scheduling. Profile off/on/off for attribution.
4. Publish within-precision gains first. Compare Session and SpecFerry on matched
   requests, disclose package, head, KV, capacity and card differences, and
   separate native from resource-matched comparisons. Report TTFT and wall
   ratios as SpecFerry/Session and Decode as Session/SpecFerry. Compare unequal
   EOS lengths separately. No fragment-to-model ratios.

### Safety, evidence and review

Before each execution round follow [storage](../deployment/storage.md) and
[supervision and recovery](../deployment/inference-roadmap.md#before-any-future-board-work).
Check output filesystems and peak writes, keep 4 GiB free on the board, stage
one model at a time and preserve deployment records, logs, references and all
holds. Keep stock CMA and the 1 GiB weight-file cap. Check host headroom, DDR,
per-core workspace, fixed IO, copies and temporary peaks. No allocation probes
to failure. Predeclare budgets, stop on new faults and verify delayed release.
No NP101 work. Keep raw run data under ignored evidence paths.

The initial estimates use the [context pilot](../performance/context-scaling.md#pilot-evidence-and-next-comparison),
[Qwen4 C512](../experiments/qwen4-phase-handoff.md#four-card-generation-with-one-resident-bank),
[Qwen4 W4](../experiments/qwen4-decode-results.md#w4a16-qualification-and-fixed-histories)
and [Gemma precision records](model-portfolio.md#larger-gemma-checkpoints).
For individual maxima use the archived request logs under the portfolio's
`context-reference-1738`, `context-pilot-1725`, `gemma12-context-1812/resident-1435`,
`cpu2-0732` and `gemma14-precision-1216` runs, plus the 0.8B weight-bit and
C512 packed runs. Report the winning request with each refreshed matrix.

At review deliver the per-precision feature table, time and capacity decisions,
quality results, end-to-end comparisons, blockers and reopening tests.

**llm.npu decision.** A full decoder layer can already share one set of
constants between two widths in [complete generation](model-portfolio.md#one-weight-allocation-for-two-widths).
Reserve a separate shared linear block for graphs that cannot retain both
widths. Charge the extra calls and transfers before promoting that split.
