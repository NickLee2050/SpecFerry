# Qwen4 Prefill to Decode on RK1828

> **摘要**　比较Prefill与Decode共用单行图和额外常驻宽图的代价。需要把首次状态刷新计入实际发生的阶段，再看整次请求是否获益。

**Use the compact, joined M1 path for C512 comparisons.** The
[live pilot](#live-selective-prefill) reduced local Prefill time without
a repeatable request win. The [resident replay](#resident-four-layer-measurements)
measures four layers with forced continuations. Its speedups describe
a different workload. See the [schedule estimates](qwen4-phase-scaling.md#pipeline-screen)
for wider placement and [TODO](../../../TODO.md#rk1828-four-card-qwen4) for open work.

Before board access follow the [RK1828 rules](../../../AGENTS.md#rk3588-and-rk1828).
For the four-layer replay keep M1 on cores 3 and 7 and the wider graphs on
2 and 6. Never retry the rejected same-core placement, including its L4–5
subset. Only core 6 hosted extra graphs during live four-card generation.

## Four-card generation with one resident bank

Measured on four cards with the same two prompts alternating three times
per configuration. All 18 requests generated 16 tokens and hit the limit.
These are untraced medians excluding cold loading and reset. Output rate
counts all 16 over wall time. Decode counts the 15 after the first.

| Input | W8A16 C512 | TTFT, s | Decode, tok/s | Wall, s | Output, tok/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 96 | Paired baseline | 4.907 | 2.523 | 10.840 | 1.476 |
| 96 | Compact KV | 4.552 | 2.660 | 10.170 | 1.573 |
| 96 | Compact KV + joined pairs | 4.206 | 2.725 | 9.744 | 1.642 |
| 384 | Paired baseline | 17.896 | 2.509 | 23.850 | 0.671 |
| 384 | Compact KV | 16.347 | 2.676 | 21.952 | 0.729 |
| 384 | Compact KV + joined pairs | 15.080 | 2.722 | 20.591 | 0.777 |

The compact output alone saved 20.4 and 24.9 ms per Decode step.
Joining the nine pairs on top saved another 8.9 and 6.4 ms. These are
conditional differences between separate loads. The combined step ranges
were 366.0–370.1 and 365.9–370.0 ms, versus 395.5–397.8 and 396.9–399.1 ms
for the original. All IDs matched. A separate 39/2 combined check matched
the archived C512 worker hidden rows, logits, FP32 recurrent and convolution
states, embedding history, valid KV and masks bitwise. Snapshot present KV
uses the consumed history plus the actual current row. No wider Prefill
bank was used. The [four-layer 2.03×](#resident-four-layer-measurements)
is a different measurement.

Evidence is in `.cache/rk1828/full-decode-N3eNaAT3`. Use the local README
and `node recipe/report.cjs`. The first startup stopped on an incompatible
legacy host bridge. Use the matching C++ bridge with three-output residual
reservations. Retain the original stop record.

The opt-in C512 W8A16 path uses the existing 20-worker paired placement.
Append `--compact-kv-graphs DIR` and optionally `--delta-pair-graphs DIR`
to the [paired command](../performance/context-scaling.md#run-on-the-board).
Keep the ranged attention and hidden transfers, early attention preparation,
overlapped commits, device rows and four Decode threads. Each directory has
`layer-NN/model.rknn` and `layer-NN/model.weight`. The ten attention
indices are 3, 7, …, 39. The nine joined graph indices are 4, 8, …, 36.
A joined graph replaces the first layer's output block and the next layer's
projection. It exposes both the intermediate residual and projection to the
existing paired worker. Each worker opens and closes its own graphs.

At C512, the old attention graph exposes K and V for 512 positions each.
The ranged reader already fetched only the two newest heads. The new graph
exposes just those heads, so the same 2,048 bytes take two reads instead
of four. The previous K and V remain inputs to attention. The host mirror
and device history still receive every append. This does not compress history.
The output contract cuts redundant graph work and host calls.

| Card | Consecutive layer pairs in order | NPU core per pair (zero-based) |
| --- | --- | --- |
| 1 | 0–1, 2–3, 4–5, 6–7, 8–9 | 2 then 1, 0, 3, 7, 4 |
| 2 | 10–11 through 18–19 | 4, 2, 5, 0, 3 |
| 3 | 20–21 through 28–29 | 6, 4, 7, 2, 5 |
| 4 | 30–31 through 38–39 | 3, 6, 1, 4, 7 |

The front worker overlaps per-layer embedding on core 1 with layer 0
on core 2. The last card also holds the vocabulary head. Pairing keeps
intermediate rows on the same core. A single autoregressive Decode row
still traverses all 20 workers sequentially. Prefill can pipeline known
rows. The [optimized trace](#optimized-worker-profile) identifies the
slowest workers after both substitutions.

[Rockchip's multi-card example](https://github.com/airockchip/rknn3-model-zoo/blob/main/examples/multicard/README.md)
accounts for the final norm and vocabulary head in its contiguous weight
split. [llama.cpp layer mode](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md)
places KV with the owning layers. Preserve those properties and price
the cost of breaking an existing pair. In a hypothetical full M8 + M1
deployment, shifting one two-layer pair from card 4 to card 2 would
raise estimated card 2 files to 5,230 MiB, exceeding available DDR even
before workspace. Five pairs per card also require ten cores if every
pair gets two disjoint cores. Only eight exist. Keep the 1-row path
for short inputs and tails.

## Optimized worker profile

On the joined, compact W8A16 C512 model above, each prompt ran three
times with tracing off, on and off. Each answer hit the 16-token limit
and reproduced all IDs. This table averages the two untraced requests
per length. Clocked Decode includes the 15 autoregressive steps.

| Input | TTFT, s | Wall, s | Output, tok/s | Decode, tok/s | Traced TTFT, s | Traced Decode, tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | 4.146 | 9.636 | 1.660 | 2.732 | 4.196 | 2.732 |
| 384 | 14.954 | 20.446 | 0.783 | 2.731 | 14.965 | 2.733 |

Stage indices start at zero. Each interval covers one worker's service,
including synchronous waits. Prefill stages overlap. Queue delay includes
time spent waiting for a busy consumer. It overlaps the sender's blocking
time and cannot be added to the critical path.

| Input | Front, ms/row | Interior DeltaNet pairs | Pairs with attention | First traverse | Completion interval | Drain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | 34.72 | 19.47–25.95 | 30.27–37.33 | 485.73 | 39.06 | 666.48 |
| 384 | 34.37 | 18.91–25.68 | 29.75–37.29 | 520.21 | 37.72 | 700.40 |

The last three columns are milliseconds. Drain starts at the last row's
departure from front computation. It overlaps the completion intervals.
At 384 inputs, stages 1 and 3 took 37.21 and 37.29 ms. Stage 2 spent
25.28 ms computing and 10.35 ms blocked sending to stage 3. The front
spent 2.77 ms sending. Even if every attention pair became instantaneous,
the unchanged front alone would bound steady throughput improvement at
about 37.72 / 34.37 = 1.10×, assuming unchanged contention. A 2× target
needs the front and all other busy stages below about 19 ms per row.

| Input | Decode worker sum, ms/step | Synchronous graphs | Ports | CPU recurrence | Incoming delay | Send |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | 365.06 | 248.03 | 81.04 | 32.49 | 0.86 | 0.39 |
| 384 | 364.97 | 247.63 | 80.41 | 33.22 | 0.79 | 0.40 |

Graph and port intervals include outstanding device work. The two
rightmost columns are outside worker service. Separate attention preparation
and KV commit intervals overlap the chain. At 384 inputs their sums were
28.65 and 28.20 ms per step. The graph calls in the ten attention pairs
accounted for 157.22 ms, including their DeltaNet and expert work. A
366 ms step still requires about 65 ms less graph time for 2× even if
all other work disappears.

## Live selective Prefill

Keep the joined, compact M1 configuration for generation. Both candidates
computed their own Prefill, handed off state and decoded autoregressively
on all four cards. The changes are confined to stage 3 on card 1.
The candidates retain the M1 pair on core 7 for Decode.

- **L7** runs L6 immediately per row, then sends four results after one
  causal M4 L7 call.
- **L6–7** collects eight rows for the L6 projection and suffix. It
  preserves the original single-row gates and ordered CPU recurrence.
  It releases the first four results as soon as the first L7 call finishes.
- Both use a queue of eight single-row messages after this worker.
  Other internal queues hold one, and at most 39 rows circulate. After
  sending the last group the worker restores L7 KV and any wide L6 state
  while the suffix is still computing. The worker accepts Decode only
  after restore completes.

### Request timings

Each pair of prompts ran without tracing, with tracing, then without
tracing. Means below use only the two untraced samples per length.
Wall includes all 16 generated tokens, Decode covers the last 15.
Cold loading and reset are separate. The short and long inputs are
different prompts.

| Input | Extra graphs | TTFT, s | Wall, s | Output, tok/s | Decode, tok/s | Traced TTFT, s | Idle extras TTFT, s | Idle Decode, tok/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | None | 4.172 | 9.681 | 1.653 | 2.723 | 4.195 | — | — |
| 96 | L7 | 4.204 | 9.741 | 1.643 | 2.709 | 4.171 | 4.203 | 2.736 |
| 96 | L6–7 | 4.432 | 10.004 | 1.599 | 2.692 | 4.529 | 4.454 | 2.708 |
| 384 | None | 15.139 | 20.659 | 0.774 | 2.717 | 16.230 | — | — |
| 384 | L7 | 15.170 | 20.676 | 0.774 | 2.724 | 15.375 | 15.487 | 2.721 |
| 384 | L6–7 | 15.353 | 20.917 | 0.765 | 2.696 | 15.556 | 16.404 | 2.696 |

The last two columns average M1 requests immediately before and after
the active series, with the same graphs, queue capacity and reset policy.
At 384 inputs the four-graph path saves 1.051 s against leaving those
graphs idle. It still costs 0.214 s against the ordinary M1 control.
The one-graph path is within run variation of the ordinary control.
Untraced TTFT ranges were 15.065–15.214, 15.061–15.279 and 15.244–15.462 s.
Load order was fixed. Comparing idle to ordinary M1 also changes the
queue and process, so the gap cannot be assigned to graph count alone.
No repeatable Decode win emerged. Setup took 154.09, 156.47 and 161.13 s
respectively. Reset averaged 0.36–0.40 s. Extra ready DDR use was 238.37
and 465.00 MiB on card 1.

All 30 requests hit the 16-token limit with the original IDs. This
includes the two extra audit requests per candidate. On both lengths,
every live L7 Prefill row and the restored L6 convolution and recurrent
state and L7 KV matched that candidate's [captured-input replay](#selective-residency-on-captured-w8-inputs)
bitwise. The candidates still differ numerically from M1 internally.
No held-out quality claim follows from these two prompts.

### Pipeline timing

Worker service excludes input waiting and blocked sends. First release
is measured from the first front start to the end of the first L6–7
result group. First traverse ends at the last worker's first completion.
Drain starts when the front finishes its last row, overlapping the
completion intervals. Columns are milliseconds, from a single trace
per cell.

| Input | Extra graphs | L6–7 per row | L4–5 blocked send per row | First release | First traverse | Completion interval | Drain | Restore |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | None | 37.68 | 8.69 | 105 | 474 | 39.16 | 664 | — |
| 96 | L7 | 19.74 | 0.02 | 214 | 608 | 37.51 | 768 | 36.61 |
| 96 | L6–7 | 13.99 | 3.84 | 384 | 790 | 39.36 | 928 | 36.26 |
| 384 | None | 40.36 | 7.06 | 107 | 493 | 41.09 | 795 | — |
| 384 | L7 | 20.76 | 0.02 | 209 | 586 | 38.61 | 1,139 | 40.42 |
| 384 | L6–7 | 14.10 | 4.01 | 370 | 750 | 38.66 | 870 | 40.50 |

The long M1 trace was 7.2% slower than the clean mean. The
[earlier trace](#optimized-worker-profile) measured 37.29 ms for this
pair and 37.72 ms between completions. Both traces support a large
local reduction, but the apparent interval improvement depends on the
control. The four-graph worker emitted successive four-row groups about
28 ms apart within an eight-row block, then waited about 279 ms between
groups across blocks. Stage 1 (L2–3) now took 38.32 ms per row. In the
one-graph case stages 19 and 17 took about 38 ms each. Restore completed
at least 618 ms before the last Prefill output in every candidate trace.

### Front under load

With all graphs resident, replay the identical 384 tokens on the input
worker alone, including per-layer embeddings (PLE). Each of three runs
per placement matched all live hidden rows byte for byte. The two clean
means were 22.67 and 22.88 ms per row. Traced service was 22.58 and
22.56 ms alone versus 34.93 and 35.88 ms in the pipeline. Synchronous
port calls rose from 7.43–7.57 to 16.17–16.86 ms and graph calls from
11.01–11.26 to 15.07–15.50 ms. These host durations include waits.
Neither PCIe saturation nor the source of contention is established.

The loaded front spent 15.69–15.74 ms in L0 overlapping PLE projection,
6.09–6.82 ms in the PLE tail and 13.10–13.27 ms in L1. Isolating the
front still misses the 19 ms target. Splitting after L0 puts 19.19–20.09 ms
on the second worker even before new transfers and possible core contention.
The [measured split](qwen4-phase-scaling.md#front-and-contention) reduced front service but left downstream workers limiting throughput.

### Fixed-service replay

A counterfactual replay of the two M1 traces per length preserves each
worker's measured row service and the original one-slot queues. A worker
starts after input arrival and its previous send completes. If a queue
is full, the send waits for the next worker to consume the previous row.
The coordinator recycles 39 messages. This reproduces the four traced
Prefill spans within 0.2%, a consistency check using the same measurements.

At 384 inputs, setting L6–7 service to zero gives only 1.007–1.011×.
Halving all ten mixed workers gives 1.08–1.10×. Also halving the front
gives 1.44–1.45×. These are conditional calculations with fixed service
elsewhere, unchanged message sizes and no new setup cost. Changing the
number of simultaneous graph calls can change other workers' service.
The estimates do not predict a deployment speedup.

Local evidence and probe sources are indexed in
`.cache/rk1828/live-prefill-FEeXLKmP/README.md`. Preserve the diagnostic
query rejection in `results/control/halt` and all prior placement holds.

## Resident four-layer measurements

All 18 graphs initialized individually. With M1 resident, adding the M4
projection and gate on core 3 then initializing layer 4's M4 residual/MoE
returned `MODEL_SETUP ACK_FAIL` and `-3`. The process exited and the card
released its memory. Moving the wide bank to separate cores succeeded on
the same device. The rejection is placement dependent. The SDK did not
report a precise memory limit.

The runner checked weights, graph files, two sets of host parameters
and a 1 MiB allowance before loading. The M1 + M4 constant estimate was
1,745.23 MiB. SDK internal memory plus conservative bindings, host state
and scratch allowances came to 401.17 MiB. A single-core query is made
per graph. Sizes below are sums in MiB with separate internal workspaces.

| Core | Bank, layers | Files | SDK internal | Port allowance |
| --- | --- | ---: | ---: | ---: |
| 3 | M1, 4–5 | 437.94 | 1.70 | 3.25 |
| 7 | M1, 6–7 | 435.14 | 22.28 | 13.23 |
| 2 | M4, 4–5 | 438.74 | 5.22 | 4.50 |
| 6 | M4, 6–7 | 431.67 | 19.05 | 11.94 |
| 2 | M8, 4–5 | 438.74 | 5.35 | 4.50 |
| 6 | M8, 6–7 | 431.67 | 19.12 | 11.94 |

M4 and M8 are alternatives. Both use four-row causal attention. Free DDR
went from 5,083.70 to 4,167.52 MiB with M1. Adding M4 left 3,250.10 MiB
and adding M8 instead left 3,249.25 MiB. Neither changed after warm replay.
These are resident snapshots.
The allocation plan reserved another 768 MiB for staging and SDK overhead
above the 1,824.65 MiB sum. The brief setup peak was not sampled.

Each serial window includes reset, all prompt rows, the host state snapshot
and restore if switching, the M1 remainder and 15 forced continuations.
The first continuation counts once. Initialization, inspection and shutdown
are outside the window. The dinner test used five clean windows per order,
with the reverse test releasing the wide graphs before measuring M1 alone.
Both orders checked all hidden rows, KV, convolution and recurrent state
against the matching archived width at the switch, first continuation and
end. Wide arithmetic still differs from M1. These are four-layer timings.

| 96 input + 15 forced, ms | M1 alone | M1, wide idle | Wide then M1 |
| --- | ---: | ---: | ---: |
| M4 comparison, total | 3,849 | 4,237 | 2,521 |
| M4 comparison, Decode per step | 33.52 | 36.83 | 37.07 |
| M8 comparison, total | 3,873 | 4,265 | 2,193 |
| M8 comparison, Decode per step | 33.96 | 37.58 | 37.14 |

With M8 the wide prefix took 1,557 ms, capture and restore 41.55 ms and
the first continuation 36.98 ms. The warm window improved **1.77×**.
Adding M8 at startup cost about 16.97 s in addition to M1 setup. It takes
about 11 such requests to recover that one-time cost at the observed
1.68 s saving per request, assuming the banks stay resident.

| Input + 15 forced | M1 alone, s | M4 → M1, s | M8 → M1, s | M8 speedup |
| --- | ---: | ---: | ---: | ---: |
| 93 | 3.777 | 2.498 | 2.214 | 1.71× |
| 384 | 13.769 | 8.338 | 6.783 | 2.03× |

The 93 and 384 tests used prefixes from a common BF16 layer-3 capture.
M1 and M8 have ten clean windows each, including five M1 controls in an
earlier process before the M8 runs and five after unloading M8. M4 has
five. At 93, M8 finished 88 rows and M1 processed the five-row remainder
in 187.57 ms. At 384, M8 took 6,158 ms for the prefix, 43.67 ms to hand
off and 36.82 ms per continuation. The two median ratios were 2.04× and
2.03×. Individual windows span 13.168–13.898 s for M1 and 6.723–6.904 s
for M8. The median clears 2× narrowly. The roughly 6.99 s saved would
recover the additional initialization cost in three warm requests.

The idle M8 penalty was present in both orders. In separate traced samples
between untraced ones, synchronous graph time rose from 21.83 to 23.57 ms
per step and port time from 7.58 to 9.41 ms. These are means over the two
orders. The calls include waits. The samples do not isolate firmware
scheduling, clock policy or memory contention. Shortening the switch
alone cannot remove this recurring penalty.

Across the complete 111-row hidden stream, relative L2 vs M1 was 0.195%
for M4 and 0.570% for M8. The largest M8 row differed by 3.82% at index
18. On 384 + 15, both had about 0.452% relative L2 with the worst row
at index 365 (5.46%). The values are for the layer-7 output, not logits
or a free-running answer. Preserve W8 M1 as the exact reference.

The local evidence directory is
`.cache/rk1828/resident-window-5g0AZx7V`. Its README indexes the isolated
Rust runners, SDK inventory and supervised releases. Run
`node recipe/summarize.cjs` there to aggregate passed measurements only.

### Idle graph controls

Restore the same 96-row M1 state before every timed collection of 15
steps. The idle graphs never run. Each comparison has two independent
loads in opposite orders, five clean measurements per order and a
separate trace between clean samples. The no-extra control pools the
three reference points in each order. Hidden rows, live KV and recurrent
state matched the M1 reference. Timings are median ms per four-layer step.

| Control | Extra card MiB | Forward | Reverse | Pooled |
| --- | ---: | ---: | ---: | ---: |
| First series, no extra | 0 | 34.22 | 34.29 | 34.27 |
| Touch 192 MiB of host RAM | 0 | 33.69 | 34.38 | 33.88 |
| Three idle CPU recurrence helpers | 0 | 34.18 | 33.99 | 34.05 |
| One gate on core 2 | 1.59 | 34.17 | 35.07 | 34.86 |
| Same gate on core 6 | 1.59 | 34.63 | 34.42 | 34.51 |
| Same gate with extra output backing | 9.59 | 34.44 | 33.76 | 34.00 |
| Three gates | 4.77 | 33.94 | 33.61 | 33.86 |
| M4 L7 only | 238.38 | 34.86 | 33.26 | 33.46 |
| M8 L6 only, three graphs | 226.64 | 35.32 | 34.39 | 35.05 |
| M8 L6 and M4 L7, four graphs | 465.01 | 35.48 | 35.31 | 35.39 |
| Second series, no extra | 0 | 34.62 | 34.69 | 34.63 |
| L6 suffix and M4 L7, two graphs | 429.51 | 34.82 | 35.41 | 34.99 |
| M8 L6 and M4 L7, four graphs | 465.01 | 35.42 | 35.08 | 35.35 |
| M8 L4–5, six graphs | 453.27 | 36.56 | 35.91 | 36.15 |
| M8 L4–6 and M4 L7, ten graphs | 918.27 | 37.03 | 37.89 | 37.73 |

The ten-graph penalty recurs without running Prefill or starting its
helpers. Traced synchronous graph calls rose from 21.83 to 23.75 ms,
port calls from 7.72 to 9.93 ms and CPU recurrence fell from 4.10 to
3.53 ms. These are trace means. Use the clean measurements for speed.
Two and four graphs changed order between loads. Six exceeded both
despite consuming less DDR than four. One M4 layer had no consistent
penalty. No simple byte-only or count-only rule explains every point.
Each extra graph also added one process thread. The SDK context, thread,
graph mix, internal allocation and core effects remain partly coupled.
The 8 MiB backing control does not isolate hundreds of MiB of device DDR.

### Selective residency on captured W8 inputs

Capture the actual W8 inputs and intermediate rows on both prompts.
The former email replay used a BF16 layer-3 source. Do not mix its times
with this comparison. Keep L4–5 on the joined M1 path. The one extra
graph runs the complete L7 including its projections and experts in four
rows. Four extras also widen L6 projection and suffix to eight rows,
retaining a single-row gate. All extras use core 6 on card 1. The M1
workers keep cores 3 and 7. Decode always uses M1.

Each row reports ten clean serial four-layer windows, five per order.
Total includes reset, Prefill, any switch and 15 forced continuations.
Component medians need not add. The first continuation is included once.
For end-to-end performance see [live selective Prefill](#live-selective-prefill).

| Input | Extra graphs | L4–5 Prefill, s | L6–7 Prefill, s | Switch, ms | First step, ms | Decode, ms/step | Total, s (range) | Speedup |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | None | 1.369 | 1.960 | 0 | 33.88 | 34.09 | 3.875 (3.749–3.924) | 1.00× |
| 96 | L7 | 1.385 | 1.151 | 35.39 | 34.56 | 34.43 | 3.114 (3.060–3.157) | 1.24× |
| 96 | L6–7 | 1.425 | 0.747 | 36.99 | 36.80 | 35.47 | 2.774 (2.749–2.818) | 1.40× |
| 384 | None | 5.463 | 7.778 | 0 | 34.01 | 33.70 | 13.786 (13.513–13.963) | 1.00× |
| 384 | L7 | 5.479 | 4.561 | 37.60 | 35.34 | 34.58 | 10.627 (10.539–10.748) | 1.30× |
| 384 | L6–7 | 5.706 | 2.975 | 40.61 | 36.08 | 35.23 | 9.300 (9.169–9.387) | 1.48× |

At 384 rows one graph retains 70% of the four-graph time saving at
51% of its extra device memory. Average extra setup is 2.57 s versus
7.25 s. The local 6–7 pair runs 2.61× faster with four graphs but
L4–5 then dominates the serial replay. Neither candidate gives a free
Decode improvement. In particular, four extra graphs cost about 1.5 ms
per step on the long trajectory. No candidate has demonstrated the
original twofold four-layer gain with unchanged Decode latency.

The M1 replay matches all captured hidden outputs exactly. Each candidate
reproduced its own hidden stream and state at the switch, first continuation
and last step across both orders. Relative L2 over the complete L7 stream
against M1 was 0.113% / 0.115% for one / four extras on Dinner, and
0.235% / 0.247% on email. Both peak near 1.63% at Dinner row 36 and
2.59% at email row 78. These are changed arithmetic paths.

For a separate answer check, keep the qualified four-card M1 placement.
Check each L3, L5 and L7 Prefill control row against the capture before
substitution. Supply only the measured candidate L7 Prefill outputs,
restore the corresponding L7 KV and, for the four-graph case, L6
recurrent and convolution state. Check the restored histories before
Decode. All downstream layers, the vocabulary head and autoregressive
continuations run live. Both candidates matched all 16 M1 output IDs on
each prompt (64/64 across four comparisons). No generated ID or Decode
hidden row was supplied. This checks two limited answers, leaves broader
quality open and gives no timing for a live multi-card wide deployment.

The local archive `.cache/rk1828/residency-study-1Eyaq3LK` indexes the
captures, private Rust probes, delayed releases, controls and summaries.
Keep the initial host rejection in `results/native-attention/halt`.
That check expected a prompt-only L5 stream. The new capture also contains
15 Decode rows. The corrected length check and prefix comparison preserve
the exact M1 reference.

### Locating wide-path errors

The original four-layer M8 path uses M8 DeltaNet followed by M4 causal
attention. Replay the M1 version of each suspect layer from an empty
history over the **same entire sequence** of wide inputs. This keeps
the preceding layer fixed and advances each implementation's own state.
Compare that replay to the wide layer for the local discrepancy and to
the original M1 chain for the effect of earlier changes. These norms do
not add. Use the original Dinner and BF16-derived email trajectories
here, separate from the new W8 generation control.

| Zero-based row | L6 local | L6 with changed input vs M1 | L7 local | L7 with changed input vs M1 | First large change |
| ---: | ---: | ---: | ---: | ---: | --- |
| 18 | 0.011% | 0.041% | 3.821% | 0.052% | L7 arithmetic on wide input |
| 63 | 0.007% | 1.515% | 0.067% | 1.538% | L6 response to L5 trajectory |
| 77 | 0.007% | 0.025% | 0.051% | 1.141% | L7 response to L6 trajectory |
| 82 | 0.007% | 0.035% | 1.413% | 0.079% | L7 arithmetic on wide input |
| 365 | 0.000% | 4.036% | 0.064% | 5.458% | L6 response to L5 trajectory |

At 365, the M8 L5 row differs by only 0.029%. Feeding the full changed
L5 history through ordinary M1 L6 reproduces the 4.036% jump. The L6
row is identical between widths on that input. Final L6 FP32 convolution
and recurrent states also match bitwise for both M4 and M8 at both
lengths. At 18 and 82 the L7 change is specific to the wide execution
on its own input. Retaining M1 L4–5 suppresses all five outliers on the
original trajectories, though different rows can still diverge. The
[expert substitutions](qwen4-phase-results.md#accuracy-and-routing)
remain indirect fits. Neither the router IDs nor the contribution of
individual fused operations is observable in these captures.

## Decode screens

All numbers below are milliseconds per complete layer and position.
Each configuration has 12 clean collections of 15 ordered rows, six in
each order. Each order included a separate traced collection between
untraced ones. Only use traced times for attribution. Workloads are
single-request replays with fixed incoming hidden rows, not token rates.

### Attention capacity, output contract and parallelism

On the fourth card, layer 3 used the same W8 mixers and residual/MoE.
Run the true BF16 layer-2 hidden rows through the W8 layer, build 96 live
positions and restore that same history outside timing. Time positions
96–110 with all exchanges, mask updates, graph waits and KV appends.
Each subsequent call reads the updated cache. Each output row and the
final KV matched bitwise across all six single-core cases after removing
unused padding. C256 was compiled and measured separately against the
same input. Its control also matched the C128 outputs and history.

| Capacity | Full KV output | Current KV only | Time saved | Attention graph alone, traced |
| --- | ---: | ---: | ---: | ---: |
| C128 | 10.331 | 9.230 | 10.7% | 2.723 → 2.420 |
| C256 | 11.765 | 10.357 | 12.0% | 4.137 → 3.513 |
| C512 | 14.692 | 12.948 | 11.9% | 6.936 → 5.735 |

The full-output control already uses ranged reads. Compact output also
reduces measured port calls from 11 to 9. A C512 layer saves 1.744 ms.
Ten similar layers would save about 17.4 ms, or 4.4% of the historical
397.67 ms step. This extrapolation overlaps the earlier layer-7 change.
It cannot be added again to a baseline that already uses compact KV.

The additional compiler partition trial fixed C512 and current KV,
using identical host transfers for both widths. One core took 15.227 ms,
two took 15.140 ms. The traced attention graph took 5.704 versus 5.734 ms.
The two-core graph retained one attention operation and added 11 barriers,
six broadcasts, three reductions, two scatters and two gathers in the
compiler dump. No individual communication time is established. Output
relative L2 was 0.0287% against one core and KV changed. Retain the
one-core device path at 12.948 ms.

### Layer 4 residual and mixture of experts

On the first card, use the recorded W8 state after position 95, 15 real
layer-3 inputs and four CPU threads. Keep the router active. With host
transfers, upload the same 16 KiB residual and copy scales on both core
counts. The device path borrows existing buffers. W4 changes both projection
and suffix weights and starts from the same W8 history. This controls the
input, but does not measure a native W4 prefix or answer quality.

| Variant | Layer | Projection / suffix graph, traced | Traced port time | Output relative L2 vs W8 single |
| --- | ---: | ---: | ---: | ---: |
| W8, one core, host | 8.006 | 1.401 / 2.606 | 2.975 | exact |
| W8, two-core suffix, host | 7.475 | 1.370 / 2.013 | 2.915 | 0.529% |
| W8, one core, borrowed | 7.150 | 1.369 / 2.676 | 1.914 | exact |
| W4, one core, borrowed | 5.701 | 1.055 / 1.940 | 1.722 | 2.968% |

The two-core suffix saved about 0.59 ms of traced graph time. The complete
layer saved 6.6% with matched host transfers. Against the borrowed W8 row,
two cores won narrowly in the first order and lost in reverse. The dual
output had its largest row difference at position 108 (2.40% relative L2).
The borrowed W4 path saved 20.3% of the borrowed W8 layer time. All four
paths reproduced their own outputs in both orders. Preserve the original
precision and single-core row reuse for the exact path.

## Limits on wider four-card placement

See [AGENTS.md](../../../AGENTS.md#rk3588-and-rk1828) for the per-file limit
and the separate L4–7 replay allowances. Check workspace per core, DDR
per card and host memory separately. The [four-layer inventory](#resident-four-layer-measurements)
cannot qualify a new full-model placement.

### Selective placement estimate

The [paired map](#four-card-generation-with-one-resident-bank) leaves
2, 3, 3 and 2 cores outside the decoder and embedding graphs. On card 4
the output mixer requests mask `0x03` and the vocabulary head requests
`0xff`. Core 0 is their base. **Cores 2 and 5 also participate in the head.**
Only seven local mixed stages on cards 1–3 have candidate cores outside
those masks. An eighth on card 3 would require moving L30–31 across the
card boundary and paying for hidden rows and KV handoff.

The live M1 control queried workspace using one SDK record per compiled
core. All sizes below are MiB. Bindings count the buffers allocated at
setup, including reserved output capacity. Ready DDR is measured after
binding. It excludes transient setup peaks.

| Card | Graphs | Files | Internal | Bindings | Free DDR at ready |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 22 | 2,224.57 | 51.33 | 18.96 | 2,761.00 |
| 2 | 21 | 2,181.28 | 70.23 | 26.36 | 2,779.21 |
| 3 | 19 | 2,184.08 | 49.65 | 18.59 | 2,807.30 |
| 4 | 23 | 2,599.82 | 71.92 | 26.86 | 2,355.89 |

**Capacity screen only.** The single-pair pilot consumed an extra
238.37 MiB for M4 attention or 465.00 MiB for M8 DeltaNet plus M4
attention at ready. The next table subtracts 465 MiB per candidate
from the measured free DDR above. The last column also deducts 256 MiB
for staging and 512 MiB for runtime overhead. These planning allowances
do not measure the setup peak. Layer and core indices start at zero.

| Card | Candidate cores | One pair per card | Free with one, MiB | All ten, by final layer | Free with all, MiB | After allowances, MiB |
| --- | --- | --- | ---: | --- | ---: | ---: |
| 1 | 5, 6 | L6–7 | 2,296 | 3, 7 | 1,831 | 1,063 |
| 2 | 1, 6, 7 | L18–19 | 2,314 | 11, 15, 19 | 1,384 | 616 |
| 3 | 0, 1, 3 | L26–27 | 2,342 | 23, 27, (31) | 1,412 | 644 |
| 4 | 2, 5 (shared) | L34–35 | 1,891 | 35, 39 | 1,426 | 658 |

Ten complete pairs would add about 4.54 GiB, versus 2.33 GiB for
attention alone. Positive margins cannot establish per-core fit or safe
coexistence with the head. The [four-stage test](qwen4-phase-scaling.md#four-card-measured-screen)
subsequently verified M4 attention alone on L7/19/27/35, including
card 4 core 2. It leaves M8 on those four stages, core 5 on card 4 and
the ten-stage placement unqualified.

For card 1 core 6, the preflight file, internal and binding estimate was
462.72 MiB for four graphs. The observed 465.00 MiB ready DDR change
includes costs outside that sum. For the M4 attention graph, the compiler
reported 239,842,304 total bytes including 222,297,600 weight bytes.
Count the 17,238,016 internal bytes separately from graph and weight
files to avoid counting the weights twice.

## What the previous switch measured

The [four-layer replay](qwen4-phase-results.md#carrying-wider-history-into-the-faster-m1-pair)
started its switch clock **before** closing the wide graphs and stopped
at entry to M1 evaluation. State capture and restore were timed separately.

| Prefix → joined M1 | Close | Remaining setup | Total cold switch |
| --- | ---: | ---: | ---: |
| M4 | 515 ms | 14.526 s | 15.041 s |
| M8 | 513 ms | 14.655 s | 15.169 s |

The remaining time includes graph creation, file loading, model setup,
port allocation and binding. The trace does not isolate PCIe transfer.
The SDK 1.2 header documents user weight memory only on RK3572.
Streaming still requires initialization and uploading weights. Neither
provides a documented way to alias two compiled RK1828 graphs. Keep the
[nonfinite dynamic suffix](../deployment/qwen4.md#resident-control-and-shared-shape-prefill-probes)
on hold. Do not infer sharing from identical paths or similar file sizes.

The [resident comparison](#resident-four-layer-measurements) supersedes
the earlier file-only estimates for paired placement. The
[24-suffix C128 deployment](../deployment/qwen4.md#eight-row-deltanet-prefill-on-w8a16) used a
different layout.

## Offline validation

From the repository root, with the Rust toolchain on PATH, use a fresh
scratch directory. No SDK, compiler host or device access is required.

```bash
study=.cache/rk1828/phase-scaling-G99uYSNj
scratch=$(mktemp -d)
rustc --edition 2021 -O tools/validate/rk1828/qwen4_kv_handoff.rs -o "$scratch/check"
for width in 4 8; do
    "$scratch/check" "$study/results/combo-m$width"
done
```

All ten cases passed. Both projection widths use four-row attention.
The source has 508 past positions and the destination 511. Both use
256 columns and 16 lanes with two active heads. The live stripes agree
bitwise with the M1 host cache after zeroing the unused destination.
The verifier checks mask visibility and appends recorded M1 rows through
the first continuation. At 93 inputs it consumes one or five tail rows.
This does not verify SDK strides, physical aliasing, new predictions or
equivalence of wider arithmetic to M1.

For an isolated fallback, use the same layer-5 inputs on both paths.
The archived 93-input wide boundary ends after 92 M4 or 88 M8 rows.
Regenerate the tail from the candidate's own history. Copying only valid
stripes at 96 rows would request 1.50 MiB instead of 7.98 MiB for K and V.
This estimate assumes a clean destination. Include zeroing, synchronization
and reset before comparing it with full restore. Do not alias SDK buffers.
