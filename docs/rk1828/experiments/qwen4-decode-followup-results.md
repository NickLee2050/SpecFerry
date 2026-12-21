# Four-card Qwen4-9B-A3B Decode follow-up

> **摘要**　96输入、16输出时，缩小状态写回范围并提前执行部分投影等组合改动，将每步中位耗时从457.45ms降至372.72ms，Decode提升22.7%。

The [next experiment](qwen4-decode-investigation-results.md) uses
this five-worker schedule as its control and tests device handoffs across
19 adjacent layer pairs. The measurements below retain the original placement.

## Result

With five workers per card and one request at a time, median post-first
latency fell from **457.45 to 372.72 ms** (−18.5%) for 96 inputs and 16 outputs.
Decode improved from **2.186 to 2.683 tok/s** (+22.7%). Time to first
token fell 9.5% and generation wall fell 14.5%. The new schedule combines
smaller DeltaNet writes, early attention inputs, KV commits after handoff,
early RK1828 PLE, on-device PLE history, adjacent rows and four CPU threads
for independent DeltaNet heads. It is opt-in. The default path is unchanged.
See [reproduction](#reproduction) and [the remaining throughput gap](../performance/qwen4-decode-gap.md).

Each row below is a fresh process with the same Release executable and
five workers per card. The second pair reverses the order. No profiling or
other workload ran during these requests.

| Run order | Setup (s) | TTFT (s) | Wall (s) | Output (tok/s) | Decode (tok/s) | Step (ms, range) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Original | 178.46 | 5.716 | 12.494 | 1.281 | 2.206 | 453.4 (450.5–453.5) |
| 2. Selected | 179.27 | 5.179 | 10.789 | 1.483 | 2.672 | 374.2 (371.1–374.4) |
| 3. Selected | 179.32 | 5.140 | 10.736 | 1.490 | 2.685 | 372.4 (370.5–373.1) |
| 4. Original | 179.48 | 5.770 | 12.691 | 1.261 | 2.165 | 461.9 (461.4–462.8) |

The pooled medians across six requests per setting are 5.724 → 5.177 s TTFT,
12.584 → 10.760 s generation, 1.2715 → 1.4871 tok/s output and 107.7 → 107.5 ms
reset. The forward and reverse step reductions are 17.5% and 19.4%. Neither
step nor generation ranges overlap. Decode also exceeds the previous
[one-worker result](qwen4-pipeline-results.md#main-result) of 2.216 tok/s.
The matched five-worker control is the basis for the improvement percentages.

All twelve generations matched the 16 BF16 IDs. On 39 input IDs and two
predictions, all 800 stage-boundary rows matched their finite 20-stage W8
references bitwise. Positions 38 and 39 matched for the logits, PLE history,
30 convolution and FP32 recurrent states, and ten attention layers' valid
KV values in dense and packed layouts and causal masks. The arithmetic
comparison is against the original W8 generator.

The separate 107/16 run gave 5.719 s TTFT, 11.303 s generation,
1.416 tok/s output and 2.686 tok/s Decode. Its first 15 IDs match BF16.
The last ID remains 3172 on the board and 2688 in BF16. Both eight-output
turns of the conversation produced identical IDs under replay and retention.
The second turn reused 46 of 69 input positions and computed 23. Its TTFT
fell from 3.903 to 1.688 s and generation from 6.506 to 4.295 s. This is one
functional check of each path. C128 cannot accommodate 496/16 or 1008/16.
There was no qualified larger-context package for the optional trial.

### Rechecking worker count

The same Release executable ran all seven options in both layouts. Each row
is the median of three untraced 96/16 requests in a fresh process. All six
outputs matched the BF16 IDs. The four-worker layout also passed the 39/2
comparison against the original 16-stage schedule, including 640 hidden rows
and both state checkpoints. These two layouts differ in placement and the
number of adjacent pairs eligible for device rows.

| Workers per card | TTFT (s) | Wall (s) | Output (tok/s) | Decode (tok/s) | Step (ms, range) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 5.160 | 10.733 | 1.491 | 2.692 | 371.48 (369.94–371.61) |
| 4 | 5.593 | 11.218 | 1.426 | 2.667 | 375.02 (373.52–375.09) |

The five-worker layout saved 0.432 s before the first token. Its 0.95%
Decode step advantage is below the 3% threshold. Keep the established
five-worker schedule. The [layer-7 pilot](../performance/qwen4-decode-gap.md#what-survived-in-the-four-card-pipeline)
combined attention with its residual/MoE graph and returned new KV with the
hidden output. Its 2.703 tok/s Decode result overlapped the fresh control.
The four removed reads were already concurrent with downstream computation.

All four cards returned to their initial 5083.70 MB free memory with healthy
status. The delayed check found only the expected transfer services and no
new kernel or storage faults.

## Workload and acceptance

The RK3588 host used CPUs 4–7 and four RK1828 cards. The
[existing package](../deployment/qwen4.md#four-card-dinner-request) uses W8A16 decoders,
a W6A16 vocabulary head, 128 context positions, single-row (M1) graphs, incremental
key/value (KV) updates and device rows. All scheduling comparisons reuse the
original graphs and hold placement fixed within each worker count. The
[previous Decode study](qwen4-decode-results.md)
found that W4A16 changed prediction 11 on this prompt.

Each untraced generation starts from reset, consumes 96 input IDs and emits 16 greedy
IDs. Time to first token (TTFT) includes the first prediction. Compute output rate as
16 / generation wall and Decode rate as 15 / (wall − TTFT) for each request. The tables
give medians of three requests per process and setting. Loading and reset are separate.
The [promotion criteria](qwen4-decode-results.md#evidence-and-promotion)
require a repeatable 3% reduction in median Decode step time, at most 3% TTFT
regression, lower wall time and matching state.

## Moving the per-layer embedding projection

The per-layer embedding (PLE) key and value use the current n-gram embedding.
One worker can project it while layer 0 executes on another core. The main worker
joins before the FP32 gate, convolution and history update preceding layer 1.
The optional RK3588 test moved just this 2048 × 10240 FP16 projection to RKNN2
MatMul with resident weights. It used the supported primary DRM node and the
normal vendor library. Never redirect discovery to a render node.

The front-stage replay includes encoding through the input to layer 1, transfers,
thread wake-up and waiting. Each cell is the median time per row from five collections
of positions 95–110. A separate traced collection was excluded. Projection results,
the next layer's inputs and continuation state matched bitwise.

| PLE projection | Forward order (ms) | Reversed order (ms) |
| --- | ---: | ---: |
| RK1828 inline | 17.132 | 16.888 |
| RK1828 early | 13.704 | 13.752 |
| RK3588 inline | 15.973 | 17.159 |
| RK3588 early | 12.901 | 12.952 |

| Workers/card | Projection | TTFT (s) | Wall (s) | Output (tok/s) | Decode (tok/s) | Step (ms, range) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4 | RK1828 inline | 6.109 | 12.982 | 1.232 | 2.178 | 459.1 (456.4–462.6) |
| 4 | RK1828 early | 6.074 | 12.832 | 1.247 | 2.220 | 450.5 (449.5–453.8) |
| 5 | RK1828 inline | 5.716 | 12.603 | 1.270 | 2.185 | 457.7 (456.0–461.4) |
| 5 | RK1828 early | 5.609 | 12.410 | 1.289 | 2.214 | 451.7 (449.6–456.2) |
| 5 | RK3588 early | 5.480 | 12.264 | 1.305 | 2.205 | 453.6 (450.3–454.8) |

The four-worker and five-worker comparisons each used one binary. Setup took
176.5–178.5 s and median resets took 0.105–0.108 s. All 16 IDs matched BF16.
Early RK1828 projection reduced median step time by 1.86% and 1.31% respectively.
With five workers, switching the early projection to RK3588 lowered median TTFT by
2.3% in this comparison. The Decode ranges overlapped. The on-chip interrupt delta
was 40 for the state test and 333 for three generations, as expected. The other
two five-worker processes recorded zero. Keep the RKNN2 implementation as a
separate experiment. The normal build has no RKNN2 dependency.

## Repeated transfers and computation

**DeltaNet residual input.** Each of the 30 layers uploads a 16 KiB FP16 row to a
256 KiB allocation shared by two consumers. `--ranged-hidden` preserves that
allocation and synchronizes just the live row. The range bridge checks the layout
and bounds. This removes 7,372,800 requested bytes per position. With the original
PLE history and row handoffs, the estimated explicit sync lengths fall from
10,799,616 to 3,426,816 bytes per nonterminal Decode step (−68.3%). This measures
requested lengths. Physical bus traffic and SDK-internal copies remain unknown.

The [four-layer replay](qwen4-decode-results.md#four-layer-replay) at
layers 4–7 uses three DeltaNet layers and one attention layer. The median per
position fell from 37.916 to 34.646 ms and from 37.203 to 33.839 ms in reverse
order. Each median covers five collections of 15 steps. Outputs, first continuation
and final state matched bitwise. The control trace in the second pair differed by
5.4% from its neighbors, so only untraced collections count toward the speedup.

**Attention scheduling.** The current position is known before the hidden row
arrives. `--prepare-attention` relays that position down the worker chain. Each
owner writes its rotary cosine, sine and causal mask before consuming the matching
Decode row. `--overlap-kv` sends a completed hidden row downstream before the
owner reads and packs the new KV stripe. The prefix is unchanged. An ordered
acknowledgement follows the row only after the local and previous commits finish.
The last worker waits for those acknowledgements and commits its own KV inline.
No prediction, next request or retained state can pass an unfinished commit.
Both changes leave Prefill scheduling intact. Four-layer replay measures serial
cost and state correctness. Only the real pipeline can demonstrate overlap.

Two independent five-worker processes each interleaved four settings, reversing
the request order in the second process. Each setting ran three untraced 96/16
requests per process. The table holds the smaller residual upload and inline
RK1828 PLE fixed. All 24 requests matched the BF16 IDs. Values show forward
and reverse medians separately.

| Decode scheduling | TTFT (s) | Wall (s) | Output (tok/s) | Decode (tok/s) | Step (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 5.393 / 5.365 | 11.895 / 11.795 | 1.345 / 1.357 | 2.296 / 2.330 | 435.6 / 429.3 |
| Prepare position inputs | 5.401 / 5.378 | 11.712 / 11.720 | 1.366 / 1.365 | 2.373 / 2.364 | 421.3 / 423.0 |
| Defer KV after handoff | 5.344 / 5.396 | 11.432 / 11.510 | 1.400 / 1.390 | 2.466 / 2.453 | 405.5 / 407.6 |
| Both | 5.373 / 5.360 | 11.326 / 11.344 | 1.413 / 1.410 | 2.520 / 2.509 | 396.9 / 398.6 |

The two scheduling changes together reduced step latency by 8.9% and 7.2%.
Across six requests per setting, the median fell from 432.8 to 398.3 ms.
Deferring KV alone gave most of the gain. Adding early position writes on top
of it gave a smaller difference with overlapping step ranges in the second
process. Treat the pair as one scheduling choice.

### What overlapped

One diagnostic process per setting ran with tracing off, on and off. Only this
comparison uses traces. The control uses the original upload and schedule. The
second setting combines the smaller upload with both attention changes. Both
keep PLE inline and the normal CPU loop. The table shows mean host times over
15 Decode positions of the middle request. The step-time difference from the
mean of the neighboring requests was −0.29% and −1.16% respectively.

| Host observation per Decode position | Control | Three transfer changes |
| --- | ---: | ---: |
| Traced step (ms) | 463.25 | 395.81 |
| Graph calls, including SDK waits (ms) | 226.48 | 230.37 |
| Explicit IO in the ordered row operations (ms) | 181.71 | 115.25 |
| Host DeltaNet and conversions (ms) | 50.11 | 45.63 |
| Graph calls | 94 | 94 |
| Explicit synchronizations in ordered row operations | 242 | 158 |
| Explicit synchronizations outside row operations | 0 | 84 |

All ten attention layers prepare three inputs. Nine stages defer four KV reads
and two writes each. That moves 30 + 54 synchronizations out of the ordered row
operations. The traced intervals for preparation and deferred commits totaled
72.92 worker-ms. Their union occupied 51.10 ms on the wall clock, of which
50.89 ms overlapped another worker's row. These intervals include waits for
the SDK. The overlap is neither a kernel timeline nor a direct estimate of
time saved. In fact, summed explicit IO across all workers rose to 187.97 ms.
The requests above measure the net benefit, including contention and handoff.

### Additional candidates

**PLE history.** A separate test exchanged two dedicated 144 KiB FP16 buffers in
the same graph at the next position. This removes one read and one write per
position. With early projection, front-stage latency changed from 14.081 to
11.626 ms and from 13.869 to 11.689 ms in reverse order. All 16 intermediate
histories, hidden rows and the reset after a pending exchange matched.

**Host arithmetic.** Nine alternative FP32 loops preserved the checked states.
Splitting the 128-column scan into tiles regressed on distinct states. The best
convolution and gate variant improved that microbenchmark by 5% but regressed
on continuous state. A separate NEON conversion test reduced conversion time
from 51.60 to 3.86 µs per layer. With the smaller residual upload, four-layer
latency changed from 34.498 to 33.856 ms but reversed from 34.354 to 34.757 ms
in the second pair. Retain the original conversions and FP32 accumulation order.

**Independent DeltaNet heads.** Each query/key head owns two value heads. Splitting
the convolution, recurrent planes and outputs on these boundaries avoids any
cross-thread reduction. The caller participates in the update. One or three
helpers wait between calls, with no RKNN handles. Prefill already has multiple
rows in flight and keeps its per-layer CPU code serial. In a CPU-only check
using 17 actual projected rows, two threads reduced the median distinct-state
update from 544 to 399 µs, versus 421 µs with four threads. Every output and
state matched. The four-layer replay exposed a different trade-off.

| Total CPU threads in each Decode update | Forward ms/step | Reverse ms/step |
| ---: | ---: | ---: |
| 1 | 35.204 (34.091–35.921) | 34.674 (34.581–36.556) |
| 2 | 35.322 (34.096–36.378) | 34.844 (33.610–35.723) |
| 4 | 32.372 (31.900–35.446) | 34.051 (32.214–35.285) |

The two-thread variant consistently lost its advantage once graphs, transfers
and wake-ups were included. Four threads warranted a full-model comparison,
although replay ranges overlapped.

**Adjacent rows.** An eligible worker owns two successive layers on the same
card and core. Both attention consumers borrow the preceding DeltaNet output
until the suffix completes. This saves a 16 KiB read and a 16 KiB write per
pair. Five workers per card permit 2→3, 18→19, 22→23 and 38→39. Four workers
permit only 18→19 and 38→39. A 16 KiB output cannot back a 256 KiB DeltaNet
residual input, even after the transfer size is reduced.

### Combining the candidates

Starting with the three transfer changes and early RK1828 PLE, enable each
following change on top of the preceding row. Two independent processes
interleaved the same four settings in opposite orders. Each process reused
the graph handles on their original threads. Each request got fresh host
bindings and a reset. A barrier between requests completed the previous
commits and the next binding before timing. Each setting matched 800 hidden
rows and both 39/2 state checkpoints before measurement. All 24 generations
matched the BF16 reference IDs.

| Cumulative five-worker setting | TTFT (s) | Wall (s) | Output (tok/s) | Decode (tok/s) | Step (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Transfer changes and early PLE | 5.314 / 5.297 | 11.288 / 11.225 | 1.417 / 1.425 | 2.511 / 2.530 | 398.3 / 395.2 |
| Add PLE history exchange | 5.247 / 5.246 | 11.129 / 11.182 | 1.438 / 1.431 | 2.550 / 2.527 | 392.2 / 395.7 |
| Add four adjacent pairs | 5.172 / 5.163 | 11.038 / 11.014 | 1.449 / 1.453 | 2.557 / 2.553 | 391.1 / 391.7 |
| Add four CPU threads per update | 5.157 / 5.181 | 10.776 / 10.752 | 1.485 / 1.488 | 2.669 / 2.682 | 374.7 / 372.8 |

PLE history exchange and adjacent rows helped TTFT. Their individual Decode
differences were small or changed direction. The four-thread update reduced
median step time by 4.2% and 4.8% in the two orders. The pooled medians went
from 391.35 to 373.16 ms, with no overlap between the six-request ranges.
These are selection measurements. The independent comparison uses the normal
generator without the multi-setting harness.

## Reproduction

Use the [board build and pipeline variables](qwen4-pipeline-results.md#reproduction)
with the matching C++ bridge. All switches are opt-in. Check the current boot,
incident ledger, owners, deployment, memory and temperature first. Run one
command at a time under exclusive, bounded board supervision. Check the exit
status, release and kernel between invocations. Preserve all failed runs.
Use a fresh output directory. The original deadline and boot-specific controller
are historical evidence and do not authorize a new run.

```bash
common=(--attention-kv ranged --prefill-pipeline 1 --device-rows --workers-per-card 5)
transfers=(--ranged-hidden --prepare-attention --overlap-kv)
fast=("${transfers[@]}" --overlap-ple --device-ple-history --adjacent-rows --delta-threads 4)
head -n 1 "$conversation" > "$out/first-turn.ids"
taskset -c 4-7 "$runner" "$package" "$out/first-turn.ids" 2 \
  "${common[@]}" "${fast[@]}" --snapshot "$out/state"
```

Use the exact 39-ID prefix and a matched original snapshot. Validate the
boundary rows, logits, PLE history, convolution and recurrent states, valid
dense and packed KV, and mask before measuring. For each setting below, the
repetition count is three. Repeat the two invocations in the opposite order
in fresh processes. The last two requests test the longer prompt and history.

```bash
taskset -c 4-7 "${dinner[@]}" 16 3 "${common[@]}"
taskset -c 4-7 "${dinner[@]}" 16 3 "${common[@]}" "${fast[@]}"
taskset -c 4-7 "$runner" "$package" "$fixtures/dinner.ids" 16 "${common[@]}" "${fast[@]}"
taskset -c 4-7 "$runner" "$package" "$conversation" 8 --conversation compare \
  "${common[@]}" "${fast[@]}"
```

Use `"${transfers[@]}"` in place of `"${fast[@]}"` for the transfer-only
diagnostic. Append `--trace-request 2 "$out/trace"` to that three-request
invocation and repeat with the control and a different trace directory.
Do not mix traced rows with the untraced comparison.

Local evidence is in `.cache/rk1828/qwen4-decode-resume-vUaZ2gIz/`.
The index is `final-index.md`. Use `request-table.md` for individual runs,
`decode-budget.html` for the final schedule, and `critical.json` and
`decode-timeline.html` for the transfer-only comparison. The isolated
on-chip backend, including source and build instructions, is in `soc-ple/`.
The directories `hidden-link/`, `delta-cpu/`, `delta-heads/`, `ple-history/`,
`adjacent/`, `attention-mock/` and `case-screen/` preserve variant sources,
checks and rejected alternatives.
The additional four- and five-worker runs and layer-7 experiments are indexed
in `.cache/rk1828/qwen4-decode-recheck-xQMeg5Kd/README.md`.
