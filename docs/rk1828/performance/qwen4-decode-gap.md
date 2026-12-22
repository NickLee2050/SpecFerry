# Why the four-card Decode rate is still low

> **摘要**　在这次四卡回放对应的时间预算中，串行图调用耗时228.76ms，图外工作另占145.30ms。若目标为10tok/s，每步只有100ms，单独消除任一类开销仍达不到目标。

**The measured step has two independent budget problems.** The serial graph
calls alone take 228.76 ms. Work outside these calls takes another 145.30 ms.
Even 10 tok/s allows only 100 ms for the entire step. Eliminating either
category in isolation would miss that target if the other costs stayed fixed.

## Which gap is measurable?

The [four-card experiment](../experiments/qwen4-decode-followup-results.md) uses the
pruned Qwen4-9B-A3B checkpoint, 40 hybrid decoder layers, W8A16 with a W6A16
head, C128 and one 96/16 request at a time. The numbers in this analysis
refer to the original five-worker placement. The [later Decode investigation](../experiments/qwen4-decode-investigation-results.md)
compiled streaming DeltaNet with attention and exercised real Session Decode
callbacks using prescribed input rows. These fragments have a sliced head.
A generation rate for an equivalent 40-layer vendor Session remains unknown.

Two comparisons answer different questions.

* On the **same checkpoint and same card**, the older Qwen3.5-0.8B W6A16
  [general graphs](qwen.md#group-32-integer-weights-on-one-rk1828)
  and [dedicated Session](qwen.md#fp16-decoder-and-vocabulary-controls)
  both used a W6A16 head. They produced the same 16 IDs for the same 96-ID
  input. Pooling the post-first intervals as 15 / (mean wall − mean TTFT)
  gives 10.16 and 113.90 tok/s, an 11.21× gap. The older 114.38 figure uses
  the first and last callbacks. The generic path used six two-core decoder
  groups, host state handling and C128. The dedicated path used eight cores,
  a 128-row Prefill shape and C512. This establishes a real difference between
  deployed stacks. It cannot isolate one API cost. With FP16 weights and
  FP16 heads in both paths, the corresponding rates are 8.71 and 69.25 tok/s.
* For a **target budget**, [Firefly reports Rockchip's multi-card results](https://community.t-firefly.com/eco-software/rk1828-27b?readme_locale=zh-cn)
  on an RK3588 host with PCIe RK1828 SO-DIMM cards. Qwen3.5-9B W4A16 on two
  cards reached 33.19 tok/s with a 4K input and 128 outputs. That translates
  to 30.13 ms per step. The model architecture, precision, runtime, number of
  cards, board format and workload differ. It is useful as a latency target
  only. On Qwen4 itself, [the earlier W4 trial](../experiments/qwen4-decode-results.md#w4a16-qualification-and-fixed-histories)
  moved Decode from 2.168 to 2.377 tok/s on the old four-worker schedule and
  diverged at prediction 11. Its forced-history result was also far from 30 ms.

## Why four cards do not quarter the time

Each card owns ten consecutive layers. Different Prefill rows can use different
cards concurrently. For a single autoregressive Decode row, the next card needs
the preceding card's hidden output. The 20 main row intervals are ordered.
The independent PLE projection, position inputs and KV commits can overlap
useful work, but they do not decouple consecutive decoder layers.

Each of 30 DeltaNet layers runs a projection graph and a residual/mixture-of-experts
(MoE) graph. Each of ten attention layers runs three graphs. That is 90 synchronous
decoder calls, plus two for PLE and two for the output. The device-row bridge
requires the linked decoder graphs to use the same single-core mask. The 90
calls therefore have single-core placement, even with all four cards resident.
This describes the binding contract. Utilization inside a graph is unobserved.

The software timestamps include SDK dispatch, device execution, waiting and
any work hidden by the runtime. They cannot assign all synchronous graph time
to launch, arithmetic or memory. The [single-layer top-k experiment](../experiments/qwen4-decode-results.md#does-active-expert-count-change-cost)
holds the weight file fixed and varies the number of selected experts. The
isolated W8 layer-0 MoE graph takes 0.804, 1.972 and 3.401 ms for 1, 8 and 16
experts. This disproves a purely fixed per-call explanation for that graph.
Its numbers cannot be multiplied by 40 to obtain a measured whole-model cost.

## Direct measurement of the selected schedule

A separate diagnostic built from the final Rust source used the same Release
C++ bridge, package, placement and all seven selected options. It added graph
and port names to the existing timers. The PLE worker returned its own timings
alongside its result, so the caller counted only its wait on the serial path.
The worker-local buffers were written to disk after generation. This probe
matched 800 hidden rows and the two 39/2 state checkpoints. All three 96/16
requests matched the 16 expected IDs. The traced middle request took 374.06 ms
per Decode step, 0.62% above its untraced neighbors' mean of 371.76 ms.
Generation wall changed by +1.04%. The separate performance result uses the
unmodified Release measurement path and a median of 372.72 ms.

The following mean times cover the 15 post-first positions in the traced
request. Each row follows the hidden vector from card to card. The four cards'
ordered worker spans averaged 93.85, 88.12, 86.50 and 104.75 ms per step.

| On the serial path | ms/step | Share |
| --- | ---: | ---: |
| 93 synchronous graph calls | 228.76 | 61.2% |
| 145 explicit reads and writes | 106.77 | 28.5% |
| 30 host FP32 DeltaNet updates and conversions | 33.54 | 9.0% |
| Other host work, gaps, selection and waits | 4.99 | 1.3% |
| Whole step | 374.06 | 100% |

The 94th graph is the concurrent PLE projection. It took 4.03 ms plus
transfers, with an average join wait of 0.004 ms. Its three transfers,
30 position-input writes and 54 deferred KV calls account for the remaining
87 of 232 explicit synchronizations. They overlap the row processing. Adding
their durations to the table would double-count time.

| Synchronous graph role on the serial path | Calls/step | ms/step |
| --- | ---: | ---: |
| DeltaNet residual and MoE | 30 | 89.10 |
| Attention residual and MoE | 10 | 29.29 |
| DeltaNet projection | 30 | 55.61 |
| Attention projection | 10 | 14.78 |
| Attention core | 10 | 35.17 |
| PLE tail | 1 | 1.38 |
| Final mixer | 1 | 1.20 |
| Vocabulary projection | 1 | 2.25 |

The 40 residual/MoE graphs consume **118.38 ms** together. The timestamps
do not isolate MoE from the rest of each suffix. The entire vocabulary
projection and logits readback take just 2.25 + 3.28 ms. On the IO side,
72 hidden-row accesses take 51.38 ms. The 30 reads of DeltaNet projections
and 30 writes of their mixer results take 45.08 ms. These two boundaries
account for **90.3% of the serialized IO**. Even removing both and all CPU
DeltaNet work at zero replacement cost would leave 244.06 ms, about 4.10 tok/s.

## How expensive is switching graphs?

One narrow diagnostic kept the actual W8 layer-4 projection and suffix on the
same core, both with their own inputs. It restored the 95th zero-based position's
state, advanced the layer on positions 96–110, then replayed the frozen inputs
at each position. For each pair A and B, compare 12 consecutive A calls followed
by 12 B calls against 12 repetitions of A then B. Reverse A and B and alternate
measurement order across positions. Each collection begins with an untimed call
of its first graph. IO and validation stay outside timing. Projection results,
scales and suffix outputs matched bitwise, as did the first and final states.

Two independent processes each timed 1,440 calls. In the second process the
first collection of each pair ran last. The first two timing columns are
medians per call. For each pair, divide the interleaved time minus the grouped
time by 22 extra switches before taking the median in the fourth column.

| Order | Grouped (ms) | Interleaved (ms) | Difference per switch (µs, range) | Interleaved slower |
| --- | ---: | ---: | ---: | ---: |
| Forward | 2.020 | 2.051 | +15.8 (−57.1 to +223.9) | 24/30 |
| Reverse | 2.041 | 2.026 | −18.0 (−107.5 to +56.4) | 11/30 |

**The effect reversed with order.** Neither run establishes a repeatable cost
for switching these two graphs. Replaying frozen inputs may reuse cached data.
Both orders make the same number of calls, so the experiment cannot measure
their common launch cost or predict the gain from combining graphs.

There is also a conditional bound. If every synchronous RKNN3 launch had
the same nonnegative fixed cost, independent of graph and residency, that
cost could not exceed the 398 µs mean for a 16-row single-core 2048 × 512
[projection collection](../experiments/qwen4-decode-results.md#projection-topology-and-two-card-measurements)
using this SDK. Even 94 such fees would total at most 37.4 ms. The assumption
does not constrain graph-specific setup or completion waits.

## Latency budgets

With the observed serial graph times held fixed and everything else free,
the rate would be 4.37 tok/s. Making those calls free and holding the rest
fixed gives 6.88 tok/s. These are counterfactuals on the measured schedule.
Changing placement, fusion or concurrency can change both costs.

| Target | Whole-step budget | Reduction from 372.72 ms | Budget per four-layer window if PLE and output were free |
| --- | ---: | ---: | ---: |
| 5 tok/s | 200.00 ms | 46.3% | 20.00 ms |
| 10 tok/s | 100.00 ms | 73.2% | 10.00 ms |
| 20 tok/s | 50.00 ms | 86.6% | 5.00 ms |
| 33.19 tok/s | 30.13 ms | 91.9% | 3.01 ms |

The 90 decoder calls alone average 22.39 ms per four layers, before adding
IO or CPU state work. A tenfold improvement over the current measured rate
would allow 37.27 ms per step and 3.73 ms per window before PLE and output.

### A concrete test at layers 4–7

These are the same four layers as the [existing replay](../experiments/qwen4-decode-results.md#four-layer-replay).
Use the interval from worker 2 starting its row through worker 3 producing
its row in the real five-worker-per-card pipeline. Each column is the mean
of 15 positions from one calibrated host trace. Each interval includes the
handoff between the two workers. A position upload before the row or a KV
commit after it falls outside this interval. A standalone replay must count
that work when the overlap is unavailable.

| In-pipeline window | Span (ms) | Nine graph calls (ms) | Ordered IO (ms) | CPU update (ms) |
| --- | ---: | ---: | ---: | ---: |
| Original | 44.47 | 22.06 | 17.25 | 5.08 |
| Three transfer changes | 37.21 | 22.45 | 10.14 | 4.53 |
| Selected schedule | 35.84 | 22.49 | 9.94 | 3.31 |

The four residual/MoE graphs alone take 11.84 ms in the last row. The
other five graphs take 10.65 ms. Both exceed the entire 10 ms allowance
for an average window at 10 tok/s. This is why removing host transfers
alone cannot close the gap. The window is representative of the layer mix,
but the 10 ms figure is a target average across ten windows, not a latency
restriction on every individual group.

## Combining attention and the residual graph

The first candidate retained the FP16 input projection at layer 7 and joined
its W8A16 attention core with its W8A16 residual/MoE graph. The projection and
the combined graph ran on core 7 of the first card. The latter borrowed the
projection's two output rows. This removed one graph invocation and kept
the attention result inside the new graph. The original graph pair already
passed that activation through device memory.

The second candidate also concatenated the 8,192-element hidden row and the
two new 512-element K and V rows into a single FP16 output. One 18 KiB read
replaced a 16 KiB read and four 512-byte reads. **Both transfer exactly
18 KiB of logical output.** The host still scatters K and V into the two
history stripes and writes both to the card. The compiler also changed the
residual input allocation from 256 KiB to 16 KiB. Both paths upload 16 KiB
and verify the actual allocation before using it.

Each process restored the same 96-token prefix and advanced positions 96–110
at layers 4–7 using the recorded layer-3 outputs. It ran one correctness pass,
five uninstrumented 15-step collections and a traced collection between the
second and third uninstrumented collections. The single-owner replay includes
position uploads, all four layers, FP32 updates and KV commits. All 15 hidden
outputs and the first and final states matched bitwise for both candidates.

| Paired change | Control ms/step | Candidate ms/step | Reduction | Layer-7 graph ms | Layer-7 explicit IO ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Join, control first | 33.733 | 32.969 | 2.3% | 6.839 → 6.241 | 4.604 → 4.601 |
| Join, candidate first | 34.028 | 32.891 | 3.3% | 6.832 → 6.131 | 4.746 → 4.197 |
| Pack on top of join, control first | 34.019 | 31.445 | 7.6% | 6.177 → 6.253 | 4.565 → 2.682 |
| Pack on top of join, candidate first | 33.035 | 31.531 | 4.6% | 6.141 → 6.229 | 4.514 → 2.494 |

The first two timing columns use uninstrumented medians. The last two use
the traced pass to explain the direction. Its time differed by −2.3% to
+4.9% from its immediate neighbors. The ranges overlapped in both join pairs
and in the reverse packing pair. The paired reductions cannot be added.
The single-owner replay also pays for KV operations that can overlap the
next stage in a real pipeline.

Moving the projection handoff back through host memory on the same core
preserved the bits and took 34.238 ms per four-layer step in one process.
With the same host handoff, the native two-core graph on cores 2–3 failed
at position 96. It changed 4,285 of 8,192 hidden elements, with a relative
L2 error of 0.0373%. The largest per-row relative L2 error was 1.0302% at
position 105, with a maximum absolute error of 0.0023384. Both K and V
also differed at the first checkpoint. The two-core candidate stopped
before timing. This test cannot attribute the drift to a specific operation
inside the recompiled graph.

### What survived in the four-card pipeline?

Only layer 7 used the joined graph and combined output. Its prefill consumed
KV inline. Decode forwarded the hidden row before unpacking the combined
output and committing the new KV. The other 39 layers, worker placement,
FP32 update and output head were unchanged. The 39/2 run reproduced all
800 hidden rows, logits, PLE, convolution, recurrence and valid KV state at
both checkpoints bitwise. The snapshot path also checked both packed scratch
rows against the graph's dense present outputs.

| Five workers per card, 96/16 | TTFT (s) | Wall (s) | Output (tok/s) | Decode (tok/s) | Step (ms, range) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Selected schedule, fresh control | 5.160 | 10.733 | 1.491 | 2.692 | 371.48 (369.94–371.61) |
| Replace layer 7 only | 5.056 | 10.606 | 1.509 | 2.703 | 369.89 (368.16–370.93) |

Both rows use medians of three untraced requests. The pilot used the
diagnostic build and added a fourth request, tracing request 2 between two
clean requests. All four pilot generations matched the 16 BF16 IDs. The
traced step differed by +0.14% from the mean of its neighbors and generation
wall by +1.16%. The observed step reduction was **0.43%**. The ranges
overlap, the executables differ and the result falls below the 3% threshold.
No independent reverse full-model run was warranted. Retain the original
five-worker schedule. This pilot cannot certify a ten-layer change.

The following two host traces use the same activity timers and the same
15 Decode positions. The original is the calibrated diagnostic from the
[selected schedule](#direct-measurement-of-the-selected-schedule).

| Per Decode step | Original | Layer-7 pilot |
| --- | ---: | ---: |
| Total graph calls / serial graph calls | 94 / 93 | 93 / 92 |
| Total explicit synchronizations / serial synchronizations | 232 / 145 | 228 / 145 |
| Layer 7 from hidden input write through output read (ms) | 9.180 | 8.356 |
| Layer 7 graph calls alone (ms) | 7.891 | 7.071 |
| Layer 7 KV commit after handoff (ms) | 5.412 | 0.963 |
| Commit overlapping downstream stages (ms) | 5.400 | 0.945 |
| Layers 4–7 through handoff (ms) | 35.845 | 34.871 |
| Whole serial graph time (ms) | 228.76 | 226.65 |

On every position in both traces, the KV commit finished before the next
worker completed layers 8–9. In the original trace, 99.8% of the commit
interval overlapped downstream processing. Removing four reads mainly
shortened that background interval. The measured serial IO count stayed
at 145. The smaller layer-7 graph time is visible before handoff. Neither
trace measures device-internal execution or rules out contention during
overlap. Adding the commit savings to the serial savings would overstate
the effect on Decode.

### Could this change close the gap at all ten attention layers?

Hold all other intervals in the original trace fixed. Grant zero cost to
all ten attention cores (35.17 ms), all ten attention residual/MoE graphs
(29.29 ms) and the four remaining serial current-KV reads (3.01 ms).
Even this optimistic calculation leaves **306.60 ms per step, or 3.26 tok/s**.
It keeps the input projections because the proposed graph boundary keeps
them. This is a sensitivity calculation on the measured schedule, not a
device limit or a prediction of a ten-layer deployment.

The 30 DeltaNet layers alone spend 55.61 ms in projections, 89.10 ms in
residual/MoE graphs, 45.08 ms reading projections and writing mixer results,
and 33.54 ms in CPU updates and conversions. Using unrounded times gives
**223.32 ms** before counting hidden-row handoffs. A 10 tok/s design must
cut these components by at least 55.2% even if everything else were free.
The two graph roles alone exceed the 100 ms target. A faster recurrent
update needs a complementary reduction in graph execution time.

## Distinguish host buffer capacity from Decode latency

The stock default contiguous memory allocator (CMA) pool is 8 MiB.
Four transfer proxies map 14 × 256 KiB each, or 14 MiB total. Even an
empty default pool could serve at most 32 of 56 blocks. The separate
32 MiB reservation did not prevent failures in the default pool.
On two fresh proxies, the failure counter increased by 14 each, both
completed all mappings, and all ten addresses printed per proxy were
outside both reserved regions. All four individual W8 checks passed
with stable warm counters. A four-card generation check was stopped
during setup at the owner's request. No inference result came from it.

| Card | In default pool among 10 logged blocks | Warm complete MoE ms/row | Graph ms/row |
| --- | ---: | ---: | ---: |
| 1 | 8 | 2.590 | 1.934 |
| 2 | 0 | 2.803 | 2.029 |
| 3 | 10 | 2.740 | 2.014 |
| 4 | 0 | 2.760 | 2.001 |

Each mean covers eight collections of 16 layer-0 rows. Graph time came
from separate collections. Device, test order and allocation differ.
The 4.4% difference between the two groups of two cards cannot be
attributed to allocation. Neither this control nor a successful vendor
Session measures the benefit of pool expansion. Two earlier two-core
Session replays and the accepted W8 four-card generator ran with an
unchanged failure counter of 33. Keep boot settings unchanged.

## Estimate the benefit of multiple known positions

Start with an offline estimate. The paired Decode trace contains 15
positions on 20 ordered stages. Their mean durations sum to 354.88 ms.
The slowest stage averages 30.98 ms. With independent resources and no
additional contention, K consecutive known inputs would take approximately
354.88 + (K − 1) × 30.98 ms. This estimates a pipeline, not a parallel
matrix kernel. The observed first four and eight Prefill rows actually
finished at 708 and 905 ms. They follow a different path and skip most
vocabulary projections, so neither timing predicts verification latency.

Only after resuming experiments, measure K = 1, 2, 4, 8 with known
continuation rows, full logits at every position, nonzero history and all
state costs. Test the exact single-token path first. Require matching
outputs and state after each possible accepted prefix. Separate useful
output count from evaluated positions. For at least twice the current
Decode rate, total round time including proposal and state repair must
be below 176.8 ms times the mean number of committed tokens. For 10 tok/s
the limit is 100 ms times that number. Reject the approach early if even
perfect proposals miss the target. The local analysis and cold/warm
records are in `.cache/rk1828/qwen4-decode-recovery-02a6Ooaa/fallback/`.

## What would change the design

1. Use a supported model as a paired control. Keep checkpoint, decoder and
   vocabulary precision, input IDs, greedy history and CPU affinity matched.
   Compare a short single-core and multi-core graph with the corresponding
   Session segment. Report graph calls, synchronization, active cores, logits
   and complete wall separately. If the same-state Session is unavailable,
   label the result as a partial comparison.
2. For packed KV, test layer 39 separately. Its four current-row reads took
   3.01 ms per step **on the serial path** in the original trace. The other
   nine attention layers commit after handoff. Layer 39 already borrows the
   layer-38 output. Keep both consumers on that device row and verify the new
   graph's residual allocation before allowing the handoff. Even eliminating
   all four reads for free would save less than 1% of a step.
3. For larger gains, use the four-layer replay to evaluate a coarser block
   with device-resident recurrence and a faster residual/MoE path. Preserve
   FP32 state and include all handoffs. Count the extra IO when a wider suffix
   invalidates single-core row sharing. The
   [previous layer-4 trial](../experiments/qwen4-decode-results.md#complete-layer-4)
   changed output bits with both wider suffixes.
4. For any target rate, compute the budget for the repeated unit first.
   Ten such four-layer windows must share the entire step with PLE and the
   output head. Even granting free PLE and output, 10 tok/s allows 10 ms per
   window and 33.19 tok/s allows 3.01 ms. Reject designs that only reduce
   payload sizes while leaving their measured serial component above budget.

The local [follow-up evidence](../experiments/qwen4-decode-followup-results.md#reproduction)
includes `gap-detail/critical-detail.json`, `gap-detail/trace/overlap.spans.tsv`,
`gap-probe/README.md`, `gap-probe/window.json`, `gap-probe/switch.json` and
`gap-audit/README.md`. Open `decode-budget.html` for the interactive budget
and position-by-position trace of the selected schedule.
The original projection sample is in the preceding campaign's
`proj-reverse-left-00.txt`, pass 1. The on-chip and tracing adapters remain
isolated from the main generator.

The worker recheck, reverse switch test and graph experiments are under
`.cache/rk1828/qwen4-decode-recheck-xQMeg5Kd/`. Its `README.md` indexes the
model builds, isolated Rust binaries, per-step data and supervision records.
See `switch.json` for the order test, `two-a/differences.json` for the
two-core numerical errors, `rollup.json` for untraced medians and
`critical.json` for the paired stage and port intervals.

## Two-card screen

Eight untraced collections used 15 projection rows or 16 fixed-expert rows.
The table gives complete ms per row. Splitting a projection tests tensor
parallelism (TP). Distributing experts tests expert parallelism (EP).

| Fixture | Local | Split on one card | Two cards | Numerical check |
| --- | ---: | ---: | ---: | --- |
| Layer 4 TP | 1.211 | 1.451 | 1.212 | 30,720 elements exact |
| Layer 0 EP | 1.686 | 1.984 | 1.702 | 4,139 of 32,768 changed, max absolute 0.00012207 |

The TP ranking reversed with execution order. EP saved 0.212 ms in graph
time but added 0.228 ms outside the graph. Neither split earned promotion.

Adding these **different fixtures** gives a hybrid estimate of 2.914 ms
versus 2.897 ms local. A 5% win requires a further net saving of 0.162 ms,
including the switch between layouts. Test shared assembly and normalization
on one real continuation before extrapolating to the model.

Head parallelism remains an estimate from historical traces. With CPU work
fixed, ideal savings are 0.938 ms/layer on two cards or 1.406 on four.
For a 5% step gain, extra distribution, reduction and synchronization must
fit within 0.348 or 0.817 ms/layer respectively. No such run was measured.
