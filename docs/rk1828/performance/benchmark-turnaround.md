# RK1828 benchmark turnaround

> **摘要**　Gemma4-12B的11次Session请求中，初始化耗时约474s，占总用时的61%。另一次三请求实测中，复用加载后Gemma4-12B总用时从202.81s降至65.91s，Qwen4从529.42s降至196.08s。两组结果都包含加载与释放时间。

The goal is to decide quickly whether a change is worth pursuing while keeping
the [whole-model acceptance matrix](../models/whole-model-coverage.md#workload-matrix)
reproducible. Push 1 includes this policy, existing request controls, their tests
and the baseline evidence. The five improvements below are follow-up work.
Do not replace binaries or reinterpret measurements from a running queue.

## Choose a test tier

Start at the smallest tier that answers the question. Escalate when the change
affects more paths, when results disagree or when preparing a performance claim.
The time targets are engineering goals on a ready board. Record any wait for
the board, compilation and deployment separately. They never override a
supervisor deadline or authorize a shorter safety check.

| Tier | Question and target | Minimum useful evidence | Decision |
|---|---|---|---|
| 0 · Local check, 1–3 min | Does the mechanism work? | Host test or one layer with real inputs. Check output and state across steps. Time the changed operation with required synchronization. | Reject an incorrect path or one whose upper bound cannot cover its cost. Label replay results explicitly. |
| 1 · One model, 5–10 min | Does a request benefit? | Affected model and precision, matched control and candidate, 64 inputs and up to 16 outputs. Substitute the smallest case that exercises the change. | Check token IDs, reset, TTFT, Decode and total latency. If a change only moves cost between phases, report both. |
| 2 · Transfer, 15–30 min | Does the result generalize? | For shared changes, one dense and one mixture-of-experts (MoE) model with the relevant path. Test an irregular tail or a second full chunk as needed. | Require matching semantics, budgets and repeated evidence before widening coverage. For adapter-only changes cover the affected variants instead. |
| 3 · Full regression, overnight | Can we publish the baseline? | Account for every required model, precision, feature, input and Session comparison. Include matched controls, quality checks and blocked or deferred cases. | Reconcile results before release. A finished process alone cannot establish coverage. |

For example, 64 inputs cannot validate consecutive M128 blocks. Use 384/16
for three complete blocks or 193/64 for the irregular tail. Use the actual
affected boundary for a rollover bug. For a general change, Gemma4-E4B and
Qwen4-9B-A3B are starting points only if both execute the changed path.
Do not turn a held graph into a control. Use the existing
[60-second Decode admission rule](../models/whole-model-coverage.md#decode-admission)
for longer generation and distinguish time deferral from capacity or quality failure.

Keep one board owner. Follow the [supervision rules](../deployment/inference-roadmap.md#before-any-future-board-work)
at every tier. Formal measurements run alone and follow the
[measurement contract](../deployment/inference-roadmap.md#measurement-contract).
Repeat new formal cases at least three times warm and report median and range.
Preserve diagnostics separately, including output differences and failed runs.

## Measure where the time goes

Measure time from submission to the first actionable result and to final
release. Break down queue delay, compilation, staging, verification, process
startup, model load, reset, Prefill, Decode, reporting and delayed release.
Use elapsed wall time for overlapping work. Keep setup and reset outside
generation and report both. Count loads, executed prompts, reused results,
deferred cases and fresh controls. Preserve the requested and actual lengths.

Use two comparisons. First run the same requests and repeats to measure
execution savings. Then compare the time to reach the same coverage decision
with incremental selection. Report skipped work separately. A useful bound
for a group of K compatible runs is (K − 1) times measured setup and release
cost, less extra reset and isolation checks. A long Decode does not disappear
when a model stays resident.

For two W8 C2048 requests with 384 and 513 inputs, setup accounted for
**68%** of setup plus generation on [Qwen4-9B-A3B](context-scaling.md#revised-qwen4-placement-at-c2048)
and **13%** on [Gemma4-E4B](context-scaling.md#long-m1-controls-and-native-session).
These runs already shared one load per pair. The percentages exclude reset
and release and do not predict speedup. Use Qwen4 for Rust isolation tests.
For E4B, first eliminate unchanged long M1 cases from the development loop.

## Five changes after Push 1

Start the first two independently. Test batching on the existing runners while
developing the resident runner. Keep parallel trials and replay optional until
the serial controls are repeatable.

### 1. Resident benchmark runner

Load one verified deployment and placement per bounded process. Reuse graph
bindings and fixed buffers. Reset key/value (KV) history, recurrent and
convolution state, positions, sampling state, timers and counters between
requests. Preserve capacity and workspace checks. Set a deadline for the
whole process before launch. A new request cannot extend it.

Compare independent A/B/A requests against fresh processes, using different
lengths and stop reasons. Disable deduplication. Require identical IDs, stop
reasons and state after reset, stable host and device memory across repeats
and complete delayed release. Record cold starts separately. Fall back to
fresh processes on an isolation discrepancy. Device faults stop the queue.

#### First implementation after baseline publication

Use [the bounded scheduler](../../specferry.md#schedule-bounded-rk1828-benchmarks) for the two validated profiles. Single A/B/A screens measured 202.81 to 65.91 seconds for Gemma4-12B W4A16 C2048 and 529.42 to 196.08 seconds for Qwen4-9B-A3B W6A16 C512. Both preserved output IDs and stop reasons after reset. These are turnaround measurements for the runner paths, including release. They do not establish internal state equality or a generation speedup.

The native scheduler also accepts Qwen3.5-9B W4 and Gemma4-14B-A4B W6 at C512,
and Gemma4-E4B W4 at C1024 with packed M128. On December 22 the supervised
64/16, 384/6, 64/16 comparison after an isolated 64/6 seed retained all repeats.
Both arms produced 12, 6 and 12 tokens with identical IDs and stopping reasons
on each measured model. Excluding the seed, total time including release fell
from 387.53 to 158.32 s for Qwen3.5-9B (2.45×) and from 619.51 to 234.00 s
for E4B (2.65×). Setup alone fell from 281.79 to 93.99 s and from 388.77
to 129.28 s respectively. The 14B profile was skipped before device access.

Start with a finite list known before launch. The queue controller owns the
card lease, budgets, independent fault monitor and result directory. A child
owns one deployment and its buffers until its last scheduled request. Use
the existing file interfaces before adding any persistent process protocol.
This reuses loaded weights across requests. Sharing weights between M128
and M1 graphs inside one deployment is a separate optimization.

| Adapter | Existing entry point | First experiment |
|---|---|---|
| Gemma4-12B W4 Session | [Gemma CLI](../../../framework/cli/rk1828_gemma_session.cpp) accepts one prompt per line with a common cap. [Two-stage execution](../../../framework/devices/rk1828/session/session.cpp) initializes both stages once and clears both KV caches before each subsequent request. | Compare fresh and grouped 64/16, 513/16, 64/16 at C2048. Confirm callback counters, prompt lengths, suppression policy and both resets. |
| Qwen4 Rust | [Independent prompts](../../../framework/models/qwen4/rk1828/requests.rs) and per-request caps. | Keep the C512 combined placement fixed. Run 64/16, 384/6, 64/16. Verify EOS, cap termination and the final EOS. Check the short answer against a fresh run with the same cap. |
| Dense Rust | `--requests` and [shared planner](../../../framework/inference/requests.rs). The two families tested in G use this same adapter. | Keep the grouped C512 layout. Retain G as a cap-selection screen. Its final 64/6 prefix cannot replace a second 64/16 isolation check. |
| Qwen3.5-0.8B Session | [Single-line selection](../../../framework/cli/rk1828_qwen_session.cpp) even with an input file containing many prompts. | Add an explicit independent mode only after the first Session control passes. Keep legacy line selection intact and measure setup separately. |

Group on the verified package, runner and libraries, card/core map, capacity,
precision, execution and timing flags, effective generation policy and
reset contract. Add the cap to the key if the adapter takes one maximum.
Keep the original request ID, prompt IDs, requested cap, repeat index and
control reference with each entry. Never pack a request before its shorter
admission sample exists. Split before launch when the sum of the setup,
reset, generation and release budgets would exceed the fixed deadline.
Keep quality checks and measurements independent.

```text
admit list -> load once -> [reset -> run -> capture result] x N -> close -> delayed release
                              |                |
                        isolate state     keep original index
```

Validate the whole list before opening devices. Preallocate request records.
Keep tracing and file writes outside generation. Record setup once, then
reset, TTFT, generation wall, output IDs, stop and memory per request.
For device-backed states use existing audit hooks outside timing. Do not
claim state equality for opaque Session internals. Keep measurements
provisional until the whole group releases. An error stops the child and
preserves partial evidence. Mark unstarted entries pending. Do not let
a retry bypass a hold, a deadline or the delayed release check.

#### Measured cost and saving estimate

The December 20 queue (`queue-1220-1255`, 46 released jobs, 233 requests)
spanned 11,171 s from the first selected start through the last release.
Model setup consumed 4,235 s, time to first token 5,137 s, post-first Decode
476 s, resets 41 s and exit-to-release checks 736 s. The remaining 547 s
include process overhead and gaps. These are rounded observations.
TTFT includes first-token work. Session and SpecFerry ran different mixes.

The December 21 G controller ran eleven 12B W4 C2048 Session requests in
781 s from the first launch through the final recorded result, excluding
staging. Generation took 67.09 s and Session setup 473.56 s. The remaining
240.35 s include supervision, release and host work. Preserve the six-token
seed. Group the six cap-16 requests, then the two cap-64 requests. Keep the
128 and 1024 caps separate. Respect the admission dependencies in this order.

If the first setup cost at each cap stays unchanged, five loads replace
eleven and remove **258.71 s** of measured setup. With all other costs held
fixed the estimate is **522 s instead of 781 s (1.50×)**. Additional resets
consume part of this saving. Avoiding six releases may save more. Measure
both effects on the same eleven requests after the isolation test, and
report changes in NPU generation latency separately. Do not remove release
checks from any process that still opens devices.

An offline replay with the Rust request planner reserved each original
job's full time limit within a group. A 900 s group ceiling required six
loads (565.52 s estimated, 1.38×). At 1800 s it recovered the five-load
plan (522.29 s, 1.50×). Both preserved admission order and request indices.
These simulated ceilings change no device deadline or release requirement.

### 2. Incremental regression

The December 21 offline prototype selected seven cases for an E4B W8
deployment change, 21 for the Qwen4 adapter and 150 for an unknown change.
The selection covered the earlier tree. Rebuild the dependency map after
source moves. These counts grant no permission to skip device qualification.

Map changed components to affected cases before scheduling. A model adapter
change covers that family and its affected precisions. A shared graph binding
or generation change covers every caller. A reporting-only edit can reprocess
archived raw data. Missing dependencies require a fresh control.

Reuse evidence only when the verified deployment, relevant runner and library
versions, device configuration, placement, schedule, input IDs, effective cap,
policy, timing mode and repeat requirements match. Use existing deployment
records and record the source result and reason for reuse. Never reuse a boot
qualification, failed run, diagnostic replay or a different precision as a pass.
Validate the selection against a known full run and inject one change to each
key. Every affected case must be selected, including indirect shared callers.

### 3. Group compatible requests and remove exact duplicates

The Rust [request planner](../../../framework/inference/requests.rs)
already supports per-request limits and opt-in duplicate screening. Qualify
each adapter against separate processes before expanding use. Group only
independent requests with the same deployment, execution mode and policy.
Keep one autoregressive request active at a time.

For 896, 1025 and 1920 inputs at C2048, use a positional limit of 128 and
trailing `--request-caps 128,16,16` when admitted. Split the group if its
combined budget is unsafe. Compare IDs, stop reasons and original indices
against standalone runs. In the scheduler use `screen` for optional rows only.
In standalone native runners use `--skip-duplicates` only for identical ID and cap
pairs in a screening batch. Preserve required repeats, A/B/A, retained history
and order-sensitive controls. A skipped row references its first occurrence
and contributes no new timing sample.

### 4. Parallel single-card screening

Only consider independent jobs that fit on disjoint cards. One controller
owns all leases, host memory and deadlines. Complete cold initialization
serially. Compare isolated A, concurrent A+B and isolated A again, checking B
against its own isolated run. Check output, host pressure, transfer contention,
thermal drift and delayed release. Stop both on a device fault. If interference
exceeds the measured variation of the controls, return to serial screening.

The projection probe's `--moe-pair` mode checks two distinct, warmed cards
against the same 16 W8A16 reference rows. Each of eight rounds measures A,
B, A+B, A, B with both graphs resident. Compare each card's change against
its isolated variation. Overlap measures synchronous host call intervals,
not internal kernel concurrency. A result applies only to this graph and pair.

December 22, Qwen4-9B-A3B layer 0 MoE, W8A16, cards 0 and 1. Each batch of
16 rows matched its reference bitwise. Median isolated and simultaneous
batch times were 42.41 and 42.86 ms on card 0, 43.46 and 42.75 ms on card 1.
Taking the median of the eight within-round changes gave +2.06% and −1.52%.
Both were smaller than the respective median absolute changes between the
two isolated controls (4.51% and 5.17%). Delayed release passed. This does not
establish equivalence or justify concurrent whole-model measurements.

Keep formal runs exclusive. Four-card generation occupies the entire board.
Overlap remote compilation and offline analysis where safe. Keep package
transfers and competing host work outside timed runs.

### 5. Restore state for Decode diagnostics

Start with the [existing Qwen4 replay](../../../framework/models/qwen4/rk1828/mod.rs).
Capture a single verified Prefill boundary, including positions, valid KV,
recurrent and convolution state and the first prediction. Record layout,
precision, placement, prompt IDs and which token is consumed next. Reject
incompatible snapshots. Never restore device pointers from another process.

Compare restoration with a fresh Prefill at the boundary and over several
identical continuation steps. Require matching state and predictions. Measure
capture, storage, restore and synchronization costs. For K trials proceed only
if capture plus K restorations costs less than the Prefills saved. Invalidate
on a change to the producer or state layout. Keep a fresh end-to-end control.
Replay cannot establish TTFT, natural generation speed or answer quality.

The Qwen4 diagnostic uses `--replay-decode IDS --verify-restore` with a single
serial M1 W8A16 C128 request and two to four forced inputs. The boundary
cannot leave the process or change models. Compare two fresh Prefills and
check predictions, PLE, recurrent, convolution and valid KV bits at every
continuation length. PLE output is readable only after a step. Budget three
copies of the state in host memory. Keep this diagnostic outside normal timing.

On December 22 the 96-token test matched predictions and state bits through
one and two forced steps. A fresh Prefill took 50.101 s, capture of 69,595,136
bytes took 59.7 ms and the two restores took 184.1 and 183.6 ms. These costs
apply to a repeated prefix inside one process.

## Review

Keep only changes that reduce measured turnaround without losing required
coverage or isolation. Use the validated wide Prefill path where applicable,
retaining matched M1 controls. Publish the before/after workload, elapsed time,
load count, reuse count, memory peaks, correctness and remaining bottleneck.
Revisit llm.npu graph selection when matched runs show graph execution or
residency dominates after accounting for repeated setup and redundant cases.
