# Remaining work

NP101 plan updated 2026-12-21. RK1828 OPT archived 2026-12-07. Validated NP101 results belong in
[status](docs/np101-status.md); execution rules belong in the
[recovery guide](docs/np101-recovery.md). Per-run incidents remain in the local diagnostic archive.
This file records deliverables, dependencies and acceptance boundaries. Task IDs are planning
references, not code or artifact names.

✅ Complete within stated scope · 🟡 Partial · 🔜 Ready · 🧩 Dependency · 🌐 External · ⏸ Deferred

## 公共基础设施

CLI 用法见[工作流](docs/cli/workflows.md)，测试与设备限制按[测试说明](tests/README.md)和各平台恢复规则执行。

- [ ] 再次跨模型或跨部署复用 TSV，或预览通过却无法核实分词器及历史语义时，提醒用户评估可选的模型、分词器和部署身份声明。兼容旧 TSV，未声明时不得视为已验证。

## fpga02 memory and NP101 EP follow-up

- ✅ Normal fpga02 scheduling resumed on December 18 with operator approval.
  The CPU2 restriction applied to the overnight job only. After restart
  (boot `71b1bcbc`) all four EDAC controllers started at zero. Retain
  the earlier CPU1 B1 evidence for comparison if corrected errors recur.
  On 2026-12-17 the corrected read counter rose from 188982 to 189181
  during a node-1-bound checkpoint copy, then to 189959 after the stop.
  The uncorrected count stayed zero. Inspect P2-B1 separately because its
  firmware capacity was unknown. Preserve the failed copy and logs under
  `~/models/SpecFerry/work/overnight-2318/evidence` and its sibling `sources`.
- The fpga02 journal from September 7 through December 17 showed one close
  NP101 endpoint (EP) coincidence. On September 30 at 12:18:03 CST, boot
  `126a6572`, P2-B1 reported 235 corrected reads at monotonic 85240.8427 s.
  The kernel could not handle page `0x7f7f471` at 85240.8653 s. The first
  nearby EDMA timeout logged at 85240.9955 s. The times are reports, not
  operation start times. No matching DMA page was established. Only three
  of 38 boots with accelerator-related error matches also had memory
  matches. None of the 15 boots with Oops or page-fault signatures had
  such matches. The current P1-B1 errors occurred without EP testing.
  At inspection `af:00.0` had no bound driver or bus mastering and the
  upstream slot reported no hot-plug support. Check both B1 paths during
  powered-off maintenance. Keep EP closed and preserve the SoC marker.

## Retired RK1828 models

Keep the [OPT-350M measurements](docs/archive/rk1828-opt-comparison.md) and
[retired portfolio evidence](docs/rk1828/models/model-portfolio.md#retired-models).
Preserve all fault markers and the independent NP101 implementation.

## RK1828 model comparison

The [baseline release](docs/rk1828/models/whole-model-coverage.md#push-1-release-checklist)
is merged. All in-scope requests have released records. Keep every hold and
all prior evidence. No further coverage sweep is scheduled.

1. **Review the CLI and native runners.** Preserve the [selected requests](docs/rk1828/performance/context-scaling.md#release-coverage),
   [feature matrix](docs/rk1828/models/model-portfolio.md#feature-transfer-review),
   [quality warnings](docs/rk1828/models/model-portfolio.md#decoder-quality-screen)
   and [capacity exclusions](docs/rk1828/models/whole-model-coverage.md#push-1-release-checklist).
   Keep the December 20 ACK holds, numeric diagnostics and incident records.
   - [x] Build the RK1828 Release pair and check CLI output against retained measurements.
   - [x] Compile a small projection on fpga03, verify the published package and
     recover an interrupted transfer in an isolated checkout.
   - [x] Verify the [supervised comparison](docs/specferry.md#后端实现对照)
     on Gemma4-12B hardware. Both adapters matched on repeated IDs and stop conditions
     and passed delayed release. Reuse the earlier Qwen4 comparison. Queue reordering
     and native skipping were tested with simulated supervisors.
   - [x] Check the CLI with default settings and the tracked template. Keep private
     paths and board supervisors out of the published changes.
2. **Faster benchmark turnaround.** Follow the
   [implementation and acceptance plan](docs/rk1828/performance/benchmark-turnaround.md#five-changes-after-push-1).
   - [x] Compare [bounded groups](docs/rk1828/performance/benchmark-turnaround.md#first-implementation-after-baseline-publication)
     with standalone requests for 12B Session and Qwen4. Preserve standalone controls.
   - Qualify grouped requests, per-request caps and exact duplicate screening
     against standalone runs on each applicable adapter.
   - Evaluate isolated single-card concurrency and Decode state restoration
     after the serial controls pass. Keep formal generation exclusive.
3. **After both milestones.** Start the [execution efficiency study](#rk1828-execution-efficiency)
   after validating benchmark turnaround. Keep the
   existing baseline runs and safety checks independent of this research.
4. **Context reuse.** Follow the [context reuse sequence](docs/rk1828/models/whole-model-coverage.md#reuse-across-context-lengths).
   For [Gemma4-12B capacity](docs/rk1828/models/whole-model-coverage.md#gemma4-12b-node-headroom),
   retain W6 C2048 and W8 C1024 as controls. Revisit W8 C2048 only with a
   solution to the [per-core and card limits](docs/rk1828/models/whole-model-coverage.md#gemma4-12b-w8-c2048-pilots).
   - Bound local KV history by the sliding window plus the necessary chunk overlap.
     Keep global attention at full capacity. Check positions, masks and state across rollover.
   - Reuse non-overlapping IO buffers and workspace across sequential layers where the
     SDK permits it. Count shared backing only after verification.
   - Split attention and FFN placement if still necessary. Include handoff and synchronization.
   - Consider dynamic layer loading only as a last resort. Include reloads in request timing.
   Compare each candidate with the matching single-precision control before promotion.

   Inspect native Session KV settings, explain the [E4B port inflation](docs/rk1828/performance/context-scaling.md#e4b-cache-and-graph-memory),
   bound local history, test shared weights and then tile global KV.
   For the [E4B reversal and first M1 step](docs/rk1828/performance/context-scaling.md#e4b-precision-reversal-and-first-m1-step),
   compare matched W6/W8 layer graphs and test whether the first M1 call
   can reuse valid KV rows. Include the refresh wherever it occurs.
5. **Multiple widths later.** Keep the [two-width capacity work](docs/rk1828/models/whole-model-coverage.md#weight-sharing-and-common-subgraphs)
   in the baseline series. The [caller-provided binding](docs/rk1828/models/model-portfolio.md#one-weight-allocation-for-two-widths)
   is unsupported on this runtime. Test binary tails separately after both milestones.

### Parallel Session investigation

Record package availability, local conversion, memory admission, supervised
load, complete generation and output quality separately. Keep native and
matched comparisons distinct. Never substitute another model's ratio.

- ✅ **12B.** [Local C1024 and C2048 Sessions](docs/rk1828/models/model-portfolio.md#gemma4-12b-local-session)
  completed the two-card comparison. Keep the Firefly C40960 exclusion.
  For matched tests control card count, KV precision and output head.
- **Gemma4-14B-A4B.** The [converter check](docs/rk1828/models/whole-model-coverage.md#gemma4-14b-a4b-first-screen)
  found an adapter mismatch. Require verified layer outputs and routing
  on both attention types before a full conversion.
- **Qwen4-9B-A3B.** The [archived shape comparison](docs/rk1828/models/whole-model-coverage.md#qwen4-9b-a3b-session)
  is complete. Preserve the [two-layer device hold](docs/rk1828/experiments/qwen4-decode-investigation-results.md#official-llm-session).
  No retry of that path.
- **Other controls.** Reuse the 0.8B local conversions and working E4B and
  Qwen3.5-9B vendor packages. Check local W6 conversion separately.

### Gemma resident Prefill and short tails

- **Baseline.** Keep the [measured tails](docs/rk1828/performance/context-scaling.md#resident-prefill-and-short-tails)
  as controls. Measure TTFT and full request time separately. Recheck
  affected rows and free generation after changing a handoff.
- **Decode regression follow-up.** Separate the first history refresh from the steady cost of
  co-resident M128 graphs and the change from four to eight head slices.
  Compare M1-only placements with the same head layout first.
- **Multiple graph widths.** Preserve the [binary tail experiment](docs/rk1828/models/whole-model-coverage.md#multiple-graph-widths-and-binary-tails)
  even if weight sharing fails. Repeat M128, then use the set bits of the
  remainder to select M64/M32/M16/M8/M4/M2/M1. Compare padding, short M1
  tails, a smaller set of fixed widths and supported dynamic multiples of
  a base chunk. Charge graph residency, state transfer and steady Decode.
  Distinguish shared device weights from [chunk sharing](#llmnpu-methods-to-revisit)
  and temporary storage reuse.

## RK1828 shared runners and length regression

Use the [C512 controls and build guide](docs/rk1828/performance/context-scaling.md)
before changing a model adapter. Keep the original C128 snapshots, fixed
request IDs, greedy termination and the input capacity visible in reports.
Preserve historical queues and [workload-specific holds](docs/rk1828/deployment/inference-roadmap.md#before-any-future-board-work).

1. Check retained and replayed histories with partial blocks and nonzero KV
   offsets at C512. Independent request resets alone do not cover that case.
2. Retain the offline C1024 checks. Before compiling larger graphs, re-estimate
   per-core workspace, update the binding limits and require a full-length
   request with nontrivial continuation. A final position test covers only
   one prediction.
3. Before supporting another checkpoint, define its geometry, EOS policy,
   state precision and layout in a model adapter. Qualify each precision and
   placement independently. Reuse the registration, IO and reporting code.

## RK1828 Qwen3.5-0.8B Decode gap

Use the [inference roadmap](docs/rk1828/deployment/inference-roadmap.md) for controls and the
[measurement record](docs/rk1828/performance/qwen35-performance.md) for baselines.

1. With the [row swap evidence](docs/rk1828/performance/qwen35-performance.md#repeatability),
   inspect the layer 21 front's compiled row partitions, padding and temporary
   lifetimes offline. Keep the numerical hold and the original incident.
   Require repeatable FP32 state, reset and first Decode before wider use.
2. Revisit mixed-width Prefill only after that gate. Compare valid tokens
   per chunk, triangular solve granularity and core placement independently
   with the same C512 attention capacity and EOS policy.
3. Separate recurrent state cost from dense projections on fixed histories.
   Evaluate head placement with a full-layer consumer. Require an end-to-end
   win on unseen prompts and retained histories.

## RK1828 Qwen recurrent precision

Establish a device implementation that retains FP32 DeltaNet state across both complete prefill
blocks and the following single-token step. Recheck the archived two-block continuation and
full C128 generation with the corrected path, then validate C512 generation and resets.
Complete C128 M1 generation has diagnostic timings and matching greedy output on the
matched dinner request, with recurrent and logit outliers retained in the
[RK1828 Qwen comparison](docs/rk1828/performance/qwen.md).

For calibrated W8A8, full-decoder adoption depends on recovering the held-out
greedy outputs and reducing the measured early recurrent and hidden-state errors.
The dedicated LLM route also requires a working calibration path in the converter.
See the [fixed-input and generation comparisons](docs/rk1828/performance/qwen.md#where-static-w8a8-preserved-the-answer).

## RK1828 Rust and C++ host comparison

Extend the [completed projection comparison](docs/rk1828/deployment/qwen4.md#rust-projection-runner)
to four-card scheduling. Match the request, SDK, placement, graph bindings, synchronization
and release builds. Check output IDs, warmed call times, TTFT, output rate and post-first
Decode. Separate shared C++ code, handwritten bindings and equivalent driver code in line counts.

## RK1828 four-card Qwen4

Use the [performance history](docs/rk1828/performance/qwen4-history.md) and the
[board rules](docs/rk1828/deployment/inference-roadmap.md#before-any-future-board-work).
Keep the validated W8A16 path available. Treat W4A16 as a separate candidate
with its own reference. The [archived dinner answers](docs/rk1828/experiments/qwen4-decode-results.md#w4a16-qualification-and-fixed-histories)
show why matching a BF16 prefix is insufficient for judging quality.

### Next runs

Two questions share the same M1 runner. Does the optimized schedule benefit
W4 as much as W8? Does reducing resident graph count speed up unchanged
workers? Prepare W4 and the W8 L7 replay in parallel. One controller owns
the board. Run measurements serially. Keep the W6A16 vocabulary head, FP32
host recurrence, CPU affinity 4–7 and fixed prompt IDs. No automatic promotion.

| Order | Work | Decision |
| --- | --- | --- |
| 1. W4 C128 | Reuse both 94-graph packages. Qualify the optimized M1 schedule at W4 before comparing it with W8. | Separate the precision effect from the schedule effect. No model compilation required for this comparison. |
| 2. Fewer contexts | Start with the exact W8 L7 join at C512. Test the effect of adding one inactive context back. | Determine whether unchanged workers benefit. Advance a correct, promising join to generation. |
| 3. W4 C512 | Qualify compact KV and DeltaNet joins separately. Repeat the L7 contrast at W4 once the corresponding artifacts work. | Compare the best validated deployment for each precision as well as matched configurations. |

**1. Schedule and precision.** Keep the current W4 CLI guard for unqualified
combinations. In an isolated runner, check the actual W4 core masks, binding
sizes, strides, output reservations, per-core workspace and DDR before
reusing a W8 layout. Respect the original layer 9 placement history.
Do not infer four-card W4 clearance from a W8 release.

- Start with the [qualified four-worker control](docs/rk1828/experiments/qwen4-decode-results.md#w4a16-qualification-and-fixed-histories)
  at each precision. Test the [19-pair schedule](docs/rk1828/experiments/qwen4-decode-investigation-results.md#four-card-acceptance)
  at both precisions. It includes five workers per card, ranged KV and
  hidden writes, early position inputs, overlapped KV commits and per-layer
  embedding, device history exchange and four CPU threads for Decode.
  If the outcome changes by precision, isolate scheduling versus direct
  row reuse with the intermediate five-worker path.
- Compare baseline and optimized latency **within each precision**, then
  compare the two speedups. Use the same 15 forced continuations to control
  for different generated tokens. Report free 96/16 generation separately.
  Check 107/16 and retained history before adoption. Follow the
  [timing and promotion criteria](docs/rk1828/experiments/qwen4-decode-results.md#evidence-and-promotion).
- If the speedups differ reproducibly, replay the same projection and
  routed suffix inputs in W4/W6/W8 with matched core count, shapes, group
  size and IO. Check emitted weight types, compiler logs, graph time,
  complete time and output drift. W6 requires a local graph if supported.
  Similar timings alone cannot identify a kernel. The [three-way Session
  comparison](docs/rk1828/performance/qwen.md#fp16-decoder-and-vocabulary-controls)
  was on Qwen3.5, not this Qwen4 model.

**2. Remove one context.** Keep [joined M1 with compact KV](docs/rk1828/experiments/qwen4-phase-handoff.md#four-card-generation-with-one-resident-bank),
39 positions in flight and depth one. First verify the L7 replacement
preserves compact KV, the L6 borrowed row and the W16 input mixer.
The [L6–7 replay](docs/rk1828/experiments/qwen4-graph-design.md#consecutive-l6-and-l7-decode)
only established equivalence for its own contract.

- A uses the original L7. B replaces the attention core and suffix with
  one graph. C runs B with one extra passive graph on the same card,
  preferably the removed compact core if placement permits. No reset or
  command may touch that extra graph. Budget every placement before use.
- Compare B with A for net gain and B with C for the passive penalty.
  Alternate B/C after loading the active set. Track L2–3 and other
  unchanged workers, graph calls, reads, writes, first release, blocked
  sends and drain. C versus A still changes binding sizes and code.
  The [passive controls](docs/rk1828/experiments/qwen4-contention.md#passive-residency)
  cannot predict a proportional saving when removing a graph.
- Use 96/16 and 384/16. If one deletion is below noise, test a matched
  small group only if the neighbor effect repeats. Require an end-to-end
  improvement beyond variation including reset and amortized setup before
  adopting a wider placement. Defer a ten-layer rollout.

**3. Capacity and graph variants.** Reuse the verified W4 embeddings,
layer graphs and W6 head. Stage the ten C512 attention cores with matching
rotary tables using the precision-aware context exporter. Compare against
the same-capacity unmodified W4 path. Pilot one compact attention graph
and one joined DeltaNet pair before building all ten and nine. Generalize
the W8-only pair compiler and validate override precision and provenance.
Do not silently use W8 graphs for missing W4 layers. Reuse the existing
[W8 ablations](docs/rk1828/experiments/qwen4-phase-handoff.md#four-card-generation-with-one-resident-bank).

### Correctness and answer quality

- For unchanged arithmetic require bitwise agreement against **the same
  precision** at 39/2 for hidden rows, logits, valid KV, masks, embedding
  history, convolution and recurrent state. Check reset and continuation.
  Identical generated IDs alone cannot qualify a changed schedule.
- Across precisions retain the first differing ID, relative errors, original
  answer text and any route evidence. Distinguish estimated expert sets
  from observed IDs. Do not reject a paraphrase solely for diverging from
  BF16. Compare complete independent greedy answers against the task and
  reference, with the same template, stopping policy and output budget.
- At C512 use the [nine fixed prompts](docs/rk1828/performance/context-scaling.md#workload)
  at 64/192/384 inputs up to EOS or 128 predictions. Score meeting and
  parcel facts, email requirements, contradictions, repetition, early
  stops and truncation separately. Flag lost facts, changed numbers or
  failed instructions for review before adoption. Report failures per
  prompt. Keep these results separate from fixed-length speed tests.
  A C128 dinner ending after 16 tokens is only a wording check.

### Deferred work and reopening conditions

| Open work | Resume when |
| --- | --- |
| Runtime and placement | If the passive penalty repeats, vary idle context count independently of bindings where supported. Mirror the target card and separate graph-only from port-only work with the [matched-load probes](docs/rk1828/experiments/qwen4-contention.md#follow-up-probes-pending). Check proxy and host cost before attributing a cause. |
| Common critical stages | After each change re-rank L18–19, L38–39 and L10–11. Target 19 ms/row under load. Revisit the split front when exposed. Measure L39 packed outputs without losing the 38→39 device row. Recompute the [four-layer budget](docs/rk1828/experiments/qwen4-phase-results.md#four-card-decode-budget) with the current step and endpoint times. |
| Wider Prefill and shared graphs | Reopen four M8 stages only if earlier release or lower contention covers the eight-row wait. Keep the [ten-stage screen](docs/rk1828/experiments/qwen4-phase-scaling.md#pipeline-screen) as a forecast. Retest window and depth separately on release changes. Respect [placement limits](docs/rk1828/experiments/qwen4-phase-handoff.md#selective-placement-estimate). |
| Precision and routing | Preserve [W8 drift](docs/rk1828/experiments/qwen4-graph-design.md#w8-mixer-drift-across-l37) at rows 36 and 78, the L7 rank 8/9 margin and [position 108 tie](docs/rk1828/experiments/qwen4-decode-investigation-results.md#where-a-numerical-difference-became-a-routing-decision). Recheck held-out histories and actual IDs if exposed. Check the [L3 position 97 difference](docs/rk1828/experiments/qwen4-graph-design.md#shared-chunks-and-capacity-crossing) on another prompt before shortening history. |
| Handoffs and recurrence | Compare borrowing with identical graphs and queues. M1 already borrows rows. The [M4 selectors](docs/rk1828/experiments/qwen4-graph-design.md#device-input-reuse-on-l47) are local only. Preserve M1 injection scales. Keep direct M8 gates, grouped gates and dynamic suffix unqualified. Retain the [CPU update](docs/rk1828/performance/context-scaling.md#projected-m8-deltanet) until a complete correct device path wins. |
| Multicore and hybrid placement | Require cheaper handoff and matched accuracy against the borrowed row for two-core MoE. Keep L30–31 local. Reopen [hybrid placement](docs/rk1828/performance/qwen4-decode-gap.md#two-card-screen) only when redistribution pays for itself. Preserve accumulation order. |
| Session and scheduling | Resolve single-row dispatch and streaming fragment accuracy before full Session conversion. Defer automatic scheduling, state-commit fusion and cross-platform grouping. |

Keep the separate [shared length checks](#rk1828-shared-runners-and-length-regression),
[Qwen3.5 work](#rk1828-qwen35-08b-decode-gap), [recurrent precision](#rk1828-qwen-recurrent-precision)
and [Rust/C++ comparison](#rk1828-rust-and-c-host-comparison) on their own tracks.

## RK1828 execution efficiency

⏸ **Deferred until Push 1 is published and the [five turnaround changes](docs/rk1828/performance/benchmark-turnaround.md#five-changes-after-push-1)
have been evaluated.** Record accepted improvements and evidence for rejected
ones before starting. Use the published baseline and the fastest correct
matched control. The goal is a 10× improvement in a measured phase. First
check which work could plausibly halve that phase on the critical path.
Measure Prefill and Decode separately. A Session gap motivates a hypothesis
but does not identify a kernel or establish an attainable speedup.

Use the [Gemma comparisons](docs/rk1828/performance/context-scaling.md#gemma-width-capacity-and-placement)
to separate capacity, width and placement. Hold the M1 graph and head placement
fixed while changing the resident bank. Compare the same input at short and
long output caps, charging setup separately. For Prefill vary history reuse
and [llm.npu shape selection](#llmnpu-methods-to-revisit) independently before
combining them. For Decode prioritize graph calls and completion waits given
the [observed phase limits](docs/rk1828/performance/context-scaling.md#e4b-phase-limits).

### Four black-box experiments

Start with a real projection and its consumer at M1 and one multi-row width.
Reuse prior probes. Change one factor at a time before testing interactions.

| Priority | Hypothesis | Matched comparison |
|---|---|---|
| 1. Operator mapping | Equivalent expressions select different compiler paths. | Compare supported linear, matrix multiplication and equivalent 1×1 formulations on RK1828. Fix weights, scales, layout, rows, cores and placement. Compare W4, W6 and W8 as separate experiments. |
| 2. Shape sensitivity | Tile or alignment boundaries cause abrupt latency changes. | Test adjacent dimensions around a suspected boundary. Compare equivalent reshapes and padded layouts at fixed useful work. Charge conversion, padding and the consumer. Start with [llm.npu §4](#llmnpu-methods-to-revisit). |
| 3. Fusion and device dataflow | Removing graph boundaries avoids materialization or synchronization. | Compare separate graphs, device-resident handoff and a joined graph with identical cores. Separate port grouping and compact KV outputs from graph joining. Check compiler reports before attributing gains to fusion. |
| 4. Multicore scaling | Partitioning and synchronization hide useful compute. | Fix graph boundaries and compare native 1/2/4/8-core execution with explicit splits. Include dispatch, transfers, waits, imbalance and reduction. Cross the best placement with the fusion control. |

Use [tiered checks](docs/rk1828/performance/benchmark-turnaround.md#choose-a-test-tier).
Check outputs, live state, layout and memory before promotion. Time graph
execution and the complete producer-to-consumer path separately. Preserve
all graph holds. Record negative results, break-even sizes and reopening
conditions. Fit a small latency model from visible graph, shape, precision
and placement features. Test its choices against measured alternatives on
unseen shapes and a second model before automating selection.

### Where to apply the results

- **Useful compute.** Prioritize Qwen multi-row causal Prefill. Compare M64
  and M128 across consecutive recurrent and attention layers. Isolate CPU
  conversion and state updates, then compare chunkwise DeltaNet and device
  recurrence against the [single-layer control](docs/rk1828/performance/context-scaling.md#qwen35-9b-first-recurrent-layer).
  For Decode, separate the first M1 history refresh from steady M1 execution.
- **Unused capacity.** Cross compiled capacity C, live history H and query
  width M independently. Compare [matched attention controls](docs/rk1828/performance/context-scaling.md#attention-capacity-and-layout)
  before tiling KV or changing the local window. Distinguish masked arithmetic
  from graph-internal IO. Estimate whole-request savings before scaling up.
- **History reuse and scheduling.** Vary retained history, new input and
  output independently for chat, rewriting and document follow-ups. Compare
  a fresh prefix with live KV and recurrent state. Price graph residency,
  padding, width switches and state refresh once, wherever they occur.
  Compare a single width, short M1 tails and a small set of widths including
  powers of two against [chunk sharing](#llmnpu-methods-to-revisit).

## llm.npu methods to revisit

Apply the [engineering review rule](AGENTS.md#rk1828-engineering-and-research)
after each series. Select one method from Xu et al., *Fast On-device LLM
Inference with NPUs* (ASPLOS 2025) according to the observed limitation.
Review these options at each milestone. Defer new experiments to the
[execution efficiency study](#rk1828-execution-efficiency).

| Observed limitation | First adaptation on RK1828 |
| --- | --- |
| E4B ports scale with capacity even for bounded windows | After the [port and window checks](docs/rk1828/models/whole-model-coverage.md#reuse-across-context-lengths), compare §3.2 query chunk sharing with independent KV tiling. Separate padding, live memory, reductions and per-block calls. |
| Padding or duplicated weights across lengths | Chunk-sharing graphs (§3.2). Share fixed-width linear and normalization graphs across chunks. Specialize attention by history length. Charge padding, graph residency and state migration. |
| Idle NPU time while ready work exists | Out-of-order scheduling (§3.4). Compare dependency-aware ready-subgraph selection with the same graphs in order. Preserve causal KV and DeltaNet recurrence. |
| Slow linear kernels at a fixed arithmetic workload | Equivalent tensor shapes (§4). Check outputs and time the complete consumer path including any layout conversion. |
| Accuracy limits a worthwhile W8A8 path | Shadow outlier execution (§3.3), deferred until quantization is in scope. |

Use the strongest validated SpecFerry path at that time. Match model,
precision, requests and placement except for the variable under test.
Separate cold setup, TTFT, Decode, end-to-end latency, memory and quality.
Label partial reproductions as adaptations. The paper used a Qualcomm NPU
for Prefill and a CPU Decode backend in its main evaluation.

## Code organization

The [runtime plan](docs/inference-runtime-plan.md) records the C++ configuration,
loading, inference and supervision work. Directory migration and C++ loading/runtime extraction
are accepted for the scoped SoC regressions. Native process supervision is accepted for the same requests; the Python
adapter retains deployment and recovery policy. EP and SoC remain under
`framework/devices/np101/api/`; future vendor intermediate
representation (IR) support starts independently, without a speculative common platform layer.

| Order | Status | Deliverable and acceptance |
|---|---|---|
| Directory migration | ✅ | Sources, tools, tests, imports, build and documentation paths migrated. Both targets compile; 142 Python tests, four C++ CPU tests, 18 command entries and one SoC full-model request per model passed. |
| EP hardware regression | ⏸ | The user accepted compilation-only for the 2026-11-11 migration. Reuse accepted OPT/Qwen requests when hardware becomes available; do not reopen performance exploration. |
| 1. Configuration and contracts | ✅ Offline scope | OPT named execution/artifact objects, shared Qwen preparation validation, optional JSON inputs and documented ownership/default/override rules. Native formats, artifact checks and execution policy unchanged; standalone IO extraction stays with loader/supervisor work. |
| 2. C++ loading and thin entry points | ✅ | Shared native request/report modules and typed model request loaders; thin commands retain existing arguments. Five CPU tests, 48 Python tests and both builds pass. |
| 3. Shared inference runtime | ✅ Scoped SoC acceptance | Shared scheduling/reporting and model execution sessions; graph construction separated from state/runtime. OPT 17→16 and Qwen 96→16 passed with unchanged token/state outputs and NPU pool peaks. |
| 4. Independent supervisor | ✅ Scoped SoC acceptance | Native process groups/readiness/deadlines/termination and verified companion deployment; 54 Python tests, five C++ tests and both builds pass. OPT/Qwen tokens/state and pool peaks match the prior run. Deployment, health sampling and recovery policy remain Python. |

PR review: tracked-source-only EP/SoC builds (including explicit device-check binaries), 154 Python
tests, five C++ CPU tests and 18 command help entries passed. Fixed malformed final-token parsing
and buffered output-close error reporting; no model/operator changes or new hardware runs.
Before public release, the owner must choose a repository license and confirm third-party material
redistribution rights. EP hardware regression remains deferred as above. Do not treat a targeted
credential scan as a complete security or licensing audit.

Review follow-up: EP now uses the independent native guard, and SoC launch binds the
selected deployment identity before execution. Local offline regression and both device builds
are covered. Newly packaged OPT 17→16 and Qwen 96→16 passed SoC revalidation on 11-12, including
numerics, release and kernel checks. EP hardware revalidation remains deferred.

## Recommended execution order

For RK1828, follow the [model comparison sequence](#rk1828-model-comparison).
For NP101, prioritize [Qwen SoC performance and experiment turnaround](#qwen-soc-performance-plan).
Keep target-model calls, RPC, collaborative inference, tree candidates and wider contexts
deferred. A supplied correction decision does not measure target-model acceptance.

| Order | Work | Acceptance and boundary |
|---|---|---|
| Complete ✅ | Complete-block sessions and bounded repetition | All-18 M8 passed the C512 two-turn retained/replay comparison and a resident 241/96/241-input collection, each with 16 outputs. Reuse these results; longer sessions, C1024 and hours of stability require a concrete need. |
| 1 ✅ | Endpoint correction protocol | C++ revision-bound decisions, accepted versus consumed history, EOS/capacity and fail-closed execution are implemented and CPU-tested. See [contract](docs/endpoint-correction.md). |
| 2 ✅ Scoped Qwen acceptance | All-18 M8 passed one zero/partial/full-acceptance sequence and fresh replay, with CPU token/state acceptance, released resources and clean kernel. EOS/capacity and invalid/stale decisions are CPU-tested. No target model or transport. |
| Deferred ⏸ | Target-model integration and tree candidates | Wait for an explicit new scope. Do not prebuild a universal compiler framework or tree-serving system. |

Keep split/shared DeltaNet projections retired from the formal path: independent state, mapped
handoffs, separate commits and M1-only recurrence did not eliminate hangs. Preserve evidence and
the original model; reopening requires a discriminating hypothesis or new SDK/IR support.

The migrated SoC binaries passed Qwen 96-input/16-output and OPT 17-input/16-output requests,
including numerics, release and kernel checks. This does not validate other configurations.
Try at most three evidence-based candidates per optimization step; stop if none is useful.
Pause small head-grouping, CPU state-copy and fixed-row-copy experiments. Complete execution
comes before performance.

### Qwen SoC performance plan

**Goal.** Seek 10× actual output throughput on the same C128, 96-input, 16-output
request. Keep the all-18 M8 model as the fallback. At 55.74 s generation wall,
the target is about 5.57 s or 2.87 output tokens/s. The 15 steps after the
first token alone took 16.45 s. Even zero TTFT would cap speedup at 3.39×
with unchanged decode. Track both phases and the time from editing a candidate
to receiving a usable result. These are separate objectives.

**Findings to preserve.** [DeltaNet and attention](docs/np101-status.md#batched-attention-prefill-on-soc)
accounted for 34.45 of 39.16 s of profiled prefill. The [format check](docs/np101-status.md#why-the-projection-path-changes)
rejects FP16 activations with UINT8 weights for the NN path. Quantizing both
operands at the projection boundary restored NN records. Fully connected layers
(FCL) with shared activation conversion used fewer tensor processor (TP) records
than explicit width-16 convolution and produced identical simulator outputs.
Keep the width layout as a control. Avoid batch-16 convolution, which expanded
five DeltaNet projections to 80 NN records. None of these counts proves speed.

**Current priority: prefill.** Keep decode unchanged and measure it as a regression
control. Start decode optimization together with Rockchip when that effort enters
the decode phase. The 15 decode steps took 63% of resident M16 generation time.

Next, evaluate quantized prefill projections against the resident FP16 baseline.
Prioritize DeltaNet (4.60 s) and FFN (3.29 s) out of 9.39 s of prefill.
Compare one M16 FFN with two M8 calls including state updates and peak memory.
Review Rockchip prefill results before selecting further experiments.

| Order | Work | Acceptance and decision |
|---|---|---|
| 1 · Test workflow | Reuse matching model files from verified sibling deployments, or verify an unchanged deployment in place. | Fully verify the new inventory and SDK. Record transfer, verification and initialization separately. |
| 2 · FP16 prefill ✅ C128 comparison | [Streamed and resident M16](docs/np101-status.md#streamed-and-resident-fp16-prefill-on-soc) passed 96→16. Three resident resets reproduced the streamed snapshots. | Keep the M8 fallback. This does not establish performance at other lengths. |
| 3 · M16 integration ✅ 96→16 | [Resident C128](docs/np101-status.md#resident-m16-integration) passed on retry. | Keep the M8 fallback. Partial blocks and retained history still need comparison with fresh replay on the resident path. |
| 4 · On-demand attention retired | Saving 82 MiB cost 24% more prefill time on average. | Revisit only if a concrete deployment needs that margin. |
| 5 · Quantized projections | Resolve simulator re-import for an FP16 control and a UINT8 pair before testing shared activation conversion at M16 FCL projections. | Keep FP16 outputs and FP32 recurrence. Audit actual dispatch, footprint and answer quality. Estimated 1098 MiB still exceeds the standard limit. |
| 6 · Decode ⏸ Await Rockchip decode work | [Grouped decode](docs/np101-status.md#four-layer-qwen-decode-graphs) reduced 15 steps to 13.45 s but used 951.1 MiB of constants. | Find a joint memory plan before combining the graphs. Use measured phase costs to prioritize single-request speed. |

**Medium and long term (priority 7 onward).** Defer the larger answer-quality
suite, longer contexts and endurance tests, memory-map changes, lower-level IR,
independent fault research, EP exploration, interactive serving, target-model
integration and release work. Keep mandatory correctness and recovery checks
active. Near-term work focuses on prefill and experiment turnaround.

#### Shorten the experimental cycle

- Reuse immutable inputs, histories, controls and reference results when their
  contracts match. Key compiled artifacts by source weights, layout, precision,
  calibration, compiler and SDK. Rebuild only changed layers. Perform CPU work
  and compilation concurrently, with one device workload at a time.
- Record build, transfer, deployment verification, initialization, inference and
  release separately. Reuse unchanged verified bundles. Fully verify changed
  deployments. Preserve per-run health, timeout, release and observation checks.
- Group compatible requests under one prepared model with explicit resets.
  Never restart a deadline. The M8 timing control already ran three requests
  in one process with 168.67 s of preparation. Reuse it instead of repeating
  that comparison. Measure reset and teardown separately. Keep a cold-start control.
- Use a single screening run to reject clear losses. Only finalists need
  repeated untraced measurements, alternating order where feasible. Report the
  median and range of at least three comparable runs. Reuse existing controls
  when the environment matches. Keep diagnostic failures visible.

#### Evaluate answers separately from arithmetic

Adapt the Rockchip review at revision `6ada157` in `docs/rk1828-whole-model-coverage.md`
and `docs/rk1828-model-portfolio.md`. Keep execution integrity, task quality and
speed in separate fields.

- Preserve existing same-precision regression checks, state continuity, reset,
  finite values, valid lengths and stop reasons. Investigate stale or corrupt
  state immediately. Do not weaken default validators for an experiment.
- For changed precision, record first differing token, text, truncation and
  fixed-history errors. Do not compare states after different generated inputs
  as if their histories matched. A paraphrase or finite tolerance miss alone
  need not stop performance screening. Keep diagnostic results distinct from
  formal numerical acceptance.
- Reuse the 20 short tasks with five held out, identical templates and greedy
  policy. Compare to task targets, the original FP16 path and BF16 references.
  Count lost facts, wrong numbers, instruction failures, repetition, formatting
  and shared baseline errors separately. Inspect complete answers for retrieval
  and writing through natural termination or a matched cap. A 16-token fragment
  only checks wording. Keep calibration data separate from evaluation prompts.
- As a proposed screening rule, review any new critical error or more than one
  additional task failure in 20 before adoption. Do not claim statistical
  equivalence from a small sample. Defer outlier smoothing, per-channel tuning
  and layer sensitivity sweeps until a fast candidate shows material quality loss.

## S6: Qwen deployment, sessions and capacity

| ID | Status | Next step and acceptance |
|---|---|---|
| S6.4.1 | 🟡 Text comparisons available | Align draft/target tokenizers, templates, end-of-sequence (EOS) behavior and effective generation policy. Similarity of four independent answers is not speculative acceptance rate. |
| S6.4.2 | ✅ Current model fits | Bounded M1 and batched-FFN runs passed with 768 MiB Linux / 2048 MiB NPU. Account separately for weights, derived copies, attention key/value (KV) cache, recurrent state and actual SDK peaks; KV is not currently dominant. |
| ↳ S6.4.2.1–2 | ✅ Weight reuse | Do not load raw weights already embedded in compiled graphs. Embedding and output head share one vocabulary matrix. Keep each application const/nonconst segment within 1 GiB; do not change `is_const` to bypass limits. |
| ↳ S6.4.2.3 | ⏸ Alternatives if needed | If deployment or performance remains inadequate, evaluate other small models, mixture-of-experts models or existing quantized checkpoints against weights, operators, precision and target-model/tokenizer compatibility. No automatic downloads or general quantization research. |
| S6.4.3–4 | ✅ Bounded model acceptance | Shared fully connected layers (FCL), mapped KV, joint DeltaNet state reads, M8/M16 feed-forward networks (FFN), normalization fusion and FFN state commit have evidence. Do not repeat local acceptance without a new gap. |
| ↳ Batched DeltaNet capacity | ✅ Bounded complete-block coverage | All 18 layers pass C128/C512, long/full/reset requests with explicit 1408 MiB const and VIRTUAL spill. Long-term stability remains unmeasured; split projections remain rejected. |
| ↳ Whole-model attribution | ✅ Main costs identified | Preserve low-overhead off/on/off evidence. FFN wrapper time includes state commit; completion waits do not establish an IO bottleneck. |
| ↳ Natural conversation | ✅ Two-turn replay/retained comparison | All-18 M8 passed 28→20, retained 72→36 and reset/replayed 72→36, both turns ending at EOS. Turn 2 reused 47 committed positions and processed 25 new tokens. Tokens matched exactly; snapshots passed unchanged tolerances but were not bitwise identical. Mean TTFT was 11.955 s retained versus 21.312 s replay. Preserve the exact template/token prefix; broader quality remains unmeasured. |
| S6.1 | 🟡 Context coverage differs by model | OPT original-layout C128/C256 boundaries, full-capacity rejection and reset passed; bounded C512 short/long passed, four-turn replay did not. Qwen C128 and C512 96→16 / 241→16 passed. On 11-12, two C512 241→16 requests reproduced tokens/reset snapshots bitwise; 512 inputs filled all KV positions and stopped correctly at capacity. C1024 remains untested. |
| S6.2 | 🟡 Bounded repetition passed | All-18 M8 passed resident C512 241→16 / reset 96→16 / reset 241→16. Repeated long tokens and checked snapshots matched bitwise; TTFT changed by +0.41%. Numerics, release and kernel checks passed. More repetitions and hours of stability remain deferred; this is bounded acceptance. |
| S6.3 | ⏸ | Lightweight command-line service only when integration or user access needs it. |
| S6.5 | 🟡 C++ continuation accepted for two turns | Model-owned history and fail-closed exact-prefix checks are integrated and accepted on all-18 M8; default generation still resets. Preserve attention KV plus recurrent/convolution state. The local correction/replay baseline is accepted below. A persistent CLI/network protocol, longer conversations and faster rollback remain separate work; cross-request batching and concurrency stay deferred. |

## S7: Correction, collaboration and tree candidates

| ID | Status | Next step and acceptance |
|---|---|---|
| S7.1 / S7.1.1 | ✅ Local C++ contract | Session-local revisions, pending/accepted/consumed distinction, replacement/bonus tokens, EOS/capacity/reset and failure semantics are implemented. No network protocol or target inference. |
| S7.2 | ✅ Local loop; bounded Qwen acceptance | One C512 all-18 M8 process passed draft, zero acceptance, partial acceptance, full acceptance and fresh replay (12 generated tokens). CPU tests cover EOS/capacity, stale decisions and failure invalidation. No measured speculative acceptance rate. |
| ↳ S7.2.1 | ⏸ Separate OPT hardware coverage | Shared CPU contract covers fixed short traces and unconsumed final tokens. OPT device-specific correction remains unvalidated; mapped-slot continuation stays disabled. |
| ↳ S7.2.2 | ✅ Bounded reset/replay baseline | Existing reset reconstructs state from the corrected prefix without device snapshots or extra graphs. Checked hidden/recurrent/KV snapshots pass unchanged tolerances; retained versus fresh replay tokens match but state is not bitwise identical. Checkpoint/partial-recompute alternatives remain deferred. |
| S7.3.1 | ⏸ Target-model baseline | Verify model, quantization, execution backend, concurrency, input/output lengths and throughput. Remeasure acceptance after quantization changes rather than carrying over BF16 assumptions. |
| S7.3.2 / S7.3.2.1 | 🧩 Correction loop first | Begin with four draft candidates, then eight only if useful. Measure average accepted length, zero-acceptance rate and draft/verification/communication/rollback costs; derive break-even and speedup thresholds from the matching NP101 model. |
| S7.3.3 | 🌐 Target verification ready | Compare target-only and collaborative execution under the same request/policy, including TTFT, decode and end-to-end time; include a DGX-local draft baseline. |
| S7.4.1 | ⏸ Tree design | Define token/parent/depth/score and bounded node budgets for a single-model tree; check top-k capability/cost beyond the greedy head. |
| S7.4.2 | 🧩 State rollback first | Share one set of weights and reuse prefixes path by path; budget recurrent/convolution/KV snapshots and temporary peaks. Do not assume aliasing or parallelism is supported. |
| S7.4.3–4 | 🌐 Target tree verification ready | Define tree masks, positions, accepted paths and mixed recurrent state. Compare chains and small trees at a fixed candidate budget; sequential path verification is not parallel tree verification. |

## S3–S4: Memory and lower-level interfaces

| ID | Status | Reopening or progression condition |
|---|---|---|
| S3.1 | 🟡 Accounting available; SDK storage opaque | Record application weights/copies/state and actual SYSTEM peaks for each new candidate; file size alone is insufficient. |
| S3.2.1–3 | ⏸ External OPT FFN weights | Public filter ports did not preserve dynamic-weight semantics; the MatMul workaround was correct but slow. Reopen only with a new sharing contract, IR or different-model evidence. |
| S3.3 | ✅ OPT shared output / FP16 validated | Qwen recurrent state needs separate treatment; do not simply reduce it to FP16. |
| S3.4 | 🟡 Extend context on demand | OPT C1024 remains untested. Measure state budgets and workload value first; do not assume KV dominates. |
| S4.1–2 | 🌐 Useful observation interfaces | Separate submission, execution, completion wait and internal movement. Establish counter units, clocks, coverage and perturbation. Old SoC VPD profiling heavily distorts execution; CPU perf is not an NPU pipeline view. |
| S4.3 | Ongoing | Record each hang, direct-memory-access timeout and storage fault independently. Do not repeat lockup experiments without a new hypothesis or infer root cause from a static Delay branch. |
| S4.4 / S4.4.1 | 🌐 Vendor IR | Establish IR level, import/export, compilation/execution, memory and observability contracts. First round-trip one unchanged layer, then one local edit; choose infrastructure after seeing the interface. |

## S8: Environment and recovery

| ID | Status | Boundary |
|---|---|---|
| S8.1 | ✅ Controls passed after 11-10 power cycle | Six-tensor IO and three-input decoder controls passed numerics, release, full kernel and 10 s observation. Keep old incidents; storage root cause is unresolved. |
| S8.2.1–6 | 🟡 Layout comparison complete; long-request fault unresolved | With 512 MiB Linux, long requests failed using both 2304 and 1792 MiB pools. Prioritize Qwen on 768 MiB / 2048 MiB; do not repeat comparisons that cannot distinguish hypotheses. |
| S8.3–4 | ⏸ | Full-pool/DLA coverage and internal v106 audit require a new need or matching-SDK evidence. |
| S8.5.1 | 🔜 Offline confirmation | Establish ownership, CPU/NPU reachability and ordinary-tensor allocation contracts for a second DDR region. Exclude memory-mapped IO, firmware and reserved ranges. |
| S8.5.2–4 | 🧩 Region identified and main pool stable | Leave the main pool unchanged. Test 4 MiB allocation/read/write/release, then small cross-pool computation, then 16/64 MiB real weights. Do not force allocation by filling the main pool, cross reserved holes or bypass budgets. |
| S8.5.5 | 🌐 More DDR or a new configuration | Within the visible 3 GiB window, even 512 MiB Linux plus all unknown 248 MiB tail space gives only about 2.49 GiB. Reaching 2.7 GiB requires additional evidence. No tensor spanning discontiguous regions in the first implementation. |

Reuse agreed recovery controls; never restore deleted convolution checks. Follow the ledger's
bounded isolated-SoC-hang retry rule, stopping after three consecutive failures of the same
experiment. SDHCI/EXT4/Oops or unreleased resources stop board work. Preparation and inference
budgets are separate and cannot be extended while running.

## Closed or deferred investigations

| IDs / direction | Decision |
|---|---|
| S1.1–3 | Batched convolution selection helped; FFN Verify caching is retired. Do not keep increasing convolution coverage. |
| S1.4 | Fused-graph initialization failed; wait for a new SDK/IR. |
| S2.1–4 | KV output optimized. Attention layout and selective transpose–GEMM–transpose (TTGT) gave no robust gain; do not proactively investigate historical performance drift. |
| S5.1–2 | Embedding/read organization, deployment checksums and startup metadata checks are in use. Prefetch/CPU overlap gave no robust gain. |
| S5.3 | Parallel Verify lacks thread-safety and shared-budget validation; it is not a default solution. |
| Multi-request batching, general quantization, training | Deferred. The scoped Qwen M16 projection experiment follows FP16 prefill. Keep one endpoint and one request at a time. |
