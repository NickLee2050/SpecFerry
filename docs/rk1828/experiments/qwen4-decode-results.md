# Qwen4 single-request Decode on RK1828

> **摘要**　按投影、专家计算和逐层嵌入拆解Decode。局部回放使用固定历史，只有完整生成才能验证优化后状态是否能延续到后续位置。

## Decision

Keep W8A16 as the validated control. W4A16 was faster on this prompt
and changed the wording. See the [matched schedule and quality plan](../../../TODO.md#rk1828-four-card-qwen4).
This first campaign stopped at a host kernel
fault before four-card validation of early PLE. The [follow-up after recovery](qwen4-decode-followup-results.md)
covers four-card generation, on-chip offload and repeated transfers.

| Four-card 96/16, three requests per arm | TTFT (s) | Wall (s) | Output (tok/s) | Decode (tok/s) | BF16 matching prefix |
| --- | ---: | ---: | ---: | ---: | ---: |
| W8A16, W6 head | 6.073 | 13.009 | 1.230 | 2.168 | 16/16 |
| W6A16, W6 head | 5.988 | 12.686 | 1.261 | 2.238 | 9/16 |
| W4A16, W6 head | 5.946 | 12.239 | 1.307 | 2.377 | 10/16 |

### W6 decoder coverage

The W6 run reused the C128 schedule below, with three warm requests on
2026-12-18. W4 and W8 are historical controls. Median reset was 107 ms
and setup was 152.09 s. All three generations reached the cap with identical
IDs. Only token 10 differed from BF16 and W8 (exclamation mark instead of
period). Nine is the matching prefix length, 15 is the total matching count.

Recompile both DeltaNet graphs for 30 layers and the attention core and
suffix for ten layers with W6A16, group32, one core. Keep the ten FP16
attention input graphs, per-layer embedding graphs and output pair.
Assemble using `qwen4_package.py CONVERTED PACKAGE W6A16`. Transfer real files
for host DeltaNet coefficients, including when the source uses symlinks.
For the serial placement, use core 4 for layer 9 as in W8.

Before timing, compare full KV serial generation and four-worker ranged
KV with device rows on the first 39 dinner IDs and two predictions.
All 384 common snapshots matched bitwise, including stage boundaries,
logits, attention caches, masks and recurrent state. The pipeline also
recorded 480 internal worker boundaries without serial counterparts.

## Control and measurement boundary

The control uses the [four-card W8A16 package](../deployment/qwen4.md) with a W6
vocabulary head, 128-position context, one input row per graph, incremental
KV (key/value cache) synchronization and four workers per card. RK3588 CPUs
4–7 run the host code. Each request starts from reset. The first prediction
is part of time to first token (TTFT). For N outputs the two rates are N / wall
and (N − 1) / (wall − TTFT), computed per request before taking medians.
Setup and reset are separate. See the [acceptance rules](#evidence-and-promotion)
for placement, state checks and decision criteria.

Three untraced 96-input/16-output requests in the control process matched
all 16 BF16 reference IDs. Setup took 177.24 s and median reset took 0.107 s.
Median TTFT was 6.073 s (6.037–6.136), generation took 13.009 s (12.953–13.056),
output reached 1.230 tok/s and post-first Decode reached 2.168 tok/s
(2.163–2.169). The [previous pipeline comparison](qwen4-pipeline-results.md#main-result)
uses the same workload.

## Four-layer replay

Use the [board build](../deployment/qwen4.md#board-build) and the variables in
[pipeline reproduction](qwen4-pipeline-results.md#reproduction).
Run each command under exclusive board supervision with release and kernel
checks between commands. Use a new directory for capture.

```bash
schedule=(--attention-kv ranged --prefill-pipeline 1 --device-rows --workers-per-card 4)
taskset -c 4-7 "${dinner[@]}" 16 3 "${schedule[@]}"
taskset -c 4-7 "${dinner[@]}" 16 "${schedule[@]}" --capture-block "$out/block"
taskset -c 4-7 "${dinner[@]}" 16 "${schedule[@]}" --replay-block "$out/block"
```

Capture the rows after zero-based layers 3 and 7 at positions 96–110. The
model consumes the first 15 generated IDs during these steps. Capture also
saves the three DeltaNet layers' convolution and FP32 recurrent states and
the valid attention KV before the first step, after it and at the end.
Exclude the entire capture request from timing.

Replay on the first card restores the 96-position history before each pass.
It feeds the original layer-3 output for each position and advances the
four layers' state in causal order. Check every layer-7 output and the
final states bitwise after each pass. Warmup also checks the first continuation.
Only the four layers are resident. The block spans a worker boundary in the
full model but uses one host thread here. Results describe forced-input block
latency and cannot establish free-generation speed or error propagation.

The replay-only build reads the rotary tables without loading the two embedding
tables. Process peak RSS fell from 1,332,756 to 42,972 KiB. Both builds matched
the captured state. The lighter build took 38.17 ms per position (37.40–39.46,
five collections of 15). A separate traced collection differed by −0.51% from
the mean of its two neighbors. It recorded 19.41 ms in nine synchronous graphs,
13.47 ms in IO and 4.67 ms in host DeltaNet and conversions per position.
The earlier 44.21 ms in the full 20-stage trace used a different placement
and residency. The two timings do not measure a speedup.

## Real layer-0 mixture of experts

The layer selects eight of 48 experts and also executes its shared expert.
This diagnostic ends at the MLP output, before the residual merge. Use the
[projection runner](../../../framework/devices/rk1828/rust/probes/projection.rs) with
16 contiguous FP16 rows of 2,048 elements each and a new output file.

```bash
cmake --build "$build_dir" --target specferry_rk1828_projection
taskset -c 4-7 "$build_dir/bin/specferry_rk1828_projection" --moe \
  0000:01:00.0 "$model" "$samples/inputs.f16" "$out/output.f16"
```

Use the same layer-0 ONNX export and RKNN3 1.2.0, changing only `core_num`
within each precision (group32, normal quantization, `enable_moe_tc=False`).
The two original one-core packages reproduced the archived Gaussian test
outputs bitwise. For the measurements below we captured the **actual** inputs to
the BF16 layer-0 MLP at positions 95–110 of the dinner request. All 16 predicted
IDs and BF16 routes matched the frozen reference. The FP32 calculation uses the
same FP16 input rows as the board. Rounding 24 subnormal values changed no FP32
expert sets. At position 108, BF16 and FP32 reference routes differ by one
expert. The board exposes the combined output, not the selected expert IDs.

Each row pools two independent processes in opposite test orders. After warmup
each process timed eight 16-row collections with IO, alternating with eight
collections that timed only synchronous graph calls. Full collection timing has
no inner clock reads. Output checks and logging are outside timing. Both processes
gave bitwise-identical outputs for the same artifact. Values are medians (range)
in ms per row. The last two columns compare against the FP32 evaluation and
the single-core artifact of the same precision using relative L2 error.

| Weights | Cores | Graph ms | Complete ms | Complete speedup | vs FP32 | vs one core |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8 | 1 | 1.964 (1.902–2.059) | 2.714 (2.582–3.009) | 1.00× | 1.159% | 0 |
| W8 | 2 | 1.428 (1.353–1.680) | 2.161 (1.867–2.397) | 1.26× | 1.159% | 0.035% |
| W8 | 4 | 1.177 (1.122–1.245) | 1.859 (1.691–2.154) | 1.46× | 1.159% | 0.038% |
| W8 | 8 | 1.072 (1.044–1.153) | 1.753 (1.634–1.916) | 1.55× | 1.159% | 0.040% |
| W4 | 1 | 1.441 (1.403–1.464) | 2.114 (2.050–2.162) | 1.00× | 6.107% | 0 |
| W4 | 2 | 1.115 (1.060–1.189) | 1.854 (1.667–2.019) | 1.14× | 6.149% | 0.730% |
| W4 | 4 | 1.148 (1.106–1.293) | 1.854 (1.689–2.204) | 1.14× | 6.147% | 0.736% |
| W4 | 8 | 0.939 (0.894–0.951) | 1.648 (1.481–1.825) | 1.28× | 6.147% | 0.733% |

The compiler assigned tasks and weights to all requested cores, and the SDK
queried widths of 1, 2, 4 and 8. The expert-owner and token-shard passes skipped
the M1 shape even with eight cores. Other multi-core transformations eliminated
a grouped hidden tensor but retained barriers. Only W4 on two and eight cores
logged active routing with direct publication. These observations cannot isolate
which pass improved latency. Compiled weight files were 182.98–182.99 MB for
W8 and 101.15–101.16 MB for W4. W4 reduced median complete latency versus W8
by 22% at one core and 6% at eight cores, with overlapping eight-core ranges.
The one-to-eight-core reduction held in both orders. All wider artifacts changed
output bits, so none qualifies as a drop-in arithmetic-preserving replacement.

The largest one-to-eight-core change on W4 occurred at position 108. Relative
L2 was 4.576% there and below 0.16% on the other 15 rows. To test a possible
route change, keep seven selected experts and evaluate the last slot with
expert 12 and then 45, renormalizing the original router scores each time.
The cosine between the observed change (eight minus one core) and the reference
change (12 minus 45) was 0.98994 on W4 and −0.01233 on W8. The unscaled W4
residual was 14.87% of the observed change. This is evidence consistent with a
route change on W4. It cannot establish the device's actual expert IDs.
This isolated position occurs after the known first full-model divergence
and does not explain that earlier prediction.

## W4A16 qualification and fixed histories

On the fourth card, W4 layer 3 matched full KV bitwise with incremental
updates over two steps after a 96-position prefix. Attention output, present
KV, next packed KV and mask matched. All eight layer outputs also matched
from reset on five warmed passes. Median full-layer time per eight rows fell
from 165.14 to 91.45 ms. Median initialization outside the loop rose from
0.27 to 8.88 ms. A separate full four-card 39/2 snapshot compared serial W4
using full KV and host rows to pipelined W4 using incremental KV and device
rows. At positions 38 and 39 the hidden output, logits, per-layer embedding
(PLE), all 30 convolution and recurrent states and all ten valid dense and
packed attention caches and masks matched bitwise. Both predicted 18103, 11.

For a diagnostic with a known history, put the first 15 BF16 generated IDs
in a whitespace-separated file. The generator resets after each free request
and feeds exactly these 15 IDs after the same prompt. It still computes the
greedy predictions. The separate `forced_repeat` records measure ms per step.
The forced sequence is never counted as generated output.

```bash
w4="$cache/qwen4-9b-four-card-packages-20261210-LghCU8/w4a16/package.tsv"
awk '$1 >= 96 {print $2}' "$out/block/positions.tsv" > "$out/decode.ids"
taskset -c 4-7 "$runner" "$w4" "$fixtures/dinner-96.ids" 16 3 \
  "${schedule[@]}" --replay-decode "$out/decode.ids"
```

Three free W4 requests with the qualified four-worker schedule took 5.946 s
to first token (5.916–5.963), 12.239 s wall (12.225–12.314), 1.307 tok/s
overall and 2.377 tok/s after the first prediction (2.362–2.383). Setup was
146.39 s and median reset 0.109 s. All three repeated the archived W4 IDs,
including 1049 instead of 26760 at prediction 11. Feeding the same BF16
history as W8 took 423.30 ms per post-first step (419.25–423.61) versus
461.35 ms for W8 free generation, which exactly follows that history.
At identical prefixes only prediction 11 disagreed. All remaining predictions
matched when the reference token was supplied.

Decoding the archived free-running IDs with the checkpoint's canonical
vocabulary gives the following complete **16-token prefixes**.

| Path | Text through the output limit |
| --- | --- |
| W8 and BF16 | Hey, neighbor! Let's grab dinner tomorrow. Starting at seven, I'll |
| W4 | Hey, neighbor! Let's grab dinner tomorrow. It starts at seven, and |

Both preserve the invitation and time. Neither prefix establishes whether
the complete response meets the request. Test the optimized W4 implementation
against its own reference and evaluate cross-precision quality separately.

The original C128 package manifests report 5.153 GiB of W4 versus 8.959 GiB
of W8 device weight files across four cards, including the common W6 head.
These file totals exclude runtime memory. Both packages contain 94 graphs.
The historical comparison used four workers per card. It does not measure
the W4 gain with five workers, paired rows, compact KV or joined DeltaNet.

## Does active expert count change cost?

On one RK1828 core, only the number of selected experts changed. All three
models used the same W8 weight file, 48 routed experts, the shared branch and
the same 16 measured inputs. Recompute top-k normalization and the FP32 output
separately for each count. The two independent orders each had eight warmed
collections. Matching artifacts reproduced their own outputs exactly.

| Active | Graph ms/row | Complete ms/row | Relative L2 vs corresponding FP32 |
| ---: | ---: | ---: | ---: |
| 1 | 0.804 (0.732–0.894) | 1.478 (1.248–1.777) | 0.461% |
| 8 | 1.972 (1.923–2.069) | 2.642 (2.521–2.876) | 1.159% |
| 16 | 3.401 (3.358–3.626) | 4.201 (4.046–4.468) | 1.260% |

Execution cost depends strongly on active count. These timings cannot show
the number of weight bytes read or prove that inactive experts are never
touched. At top-8 the inputs collectively used 39 different experts. A 24-expert
control could not preserve those routes. The altered top-k models are probes only.

## Complete layer 4

Replay 15 consecutive actual inputs with nonzero history. Hold the projection,
host FP32 recurrence and weights fixed. Recompile only the W8 residual/MoE
suffix with two or eight cores. Use normal host bindings for wide suffixes
because device rows require identical single-core placement. Measure a one-core
host-row control as well. Two processes per arm ran in reversed order with
six untraced passes each. The separate traced pass differed from adjacent
controls by 0.71% to 8.78% in magnitude across configurations. No traced
pass contributes to the following medians.

| Suffix cores | Row path | Complete ms/position | First / reverse median | Relative L2 vs one core | Max absolute error |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Device | 8.288 (7.845–8.888) | 8.446 / 8.080 | 0 | 0 |
| 1 | Host | 9.426 (8.784–9.632) | 9.237 / 9.519 | 0 | 0 |
| 2 | Host | 7.599 (7.093–8.601) | 7.603 / 7.490 | 0.5291% | 0.006531 |
| 8 | Host | 7.614 (7.221–8.452) | 7.742 / 7.610 | 0.0408% | 0.000488 |

The final FP32 recurrent and convolution states matched the original capture
in all cases. Those updates precede the changed suffix. The first output row
already differed with either wider suffix. The layer-level median reduction
against device rows was only about 8%, the ranges overlap, and the changed
row would feed layer 5. Neither variant passed the unchanged-state and output
gate. No wider suffix was enabled in generation.

An independent eager FP32 execution on fpga02 used the original BF16 weights,
the same captured inputs and the same initial history. Relative L2 over all
15 layer outputs was 0.347%, 0.628% and 0.340% for one, two and eight cores.
The corresponding maximum absolute errors were 0.002708, 0.006612 and 0.002656.
At the first and last continuation, the one-core convolution state differed
from FP32 by 0.197% and 0.391%, and the recurrent state by 0.378% and 0.426%.

The two-core outlier at position 108 had 2.416% relative L2. In this layer
the FP32 router's eighth and ninth experts (46 and 34) were separated by
0.002252 logit, the smallest gap among these 15 rows. Substituting expert 34
for 46, keeping the other seven and renormalizing, produced a reference
change with cosine 0.99977 to the observed two-core minus single-core
change. The unscaled residual was 2.34% of the observed difference.
The eight-core cosine was −0.104. This is a second instance where a change
in expert selection explains the shape of the error. It is an inference
from outputs, not a direct observation of hardware routing. Preserve the
router and check the top-k boundary separately in future multicore tests.

## Projection topology and two-card measurements

Use the actual 2,048 × 1,024 FP16 gate/up matrices of experts 28 and 44,
with the same 16 inputs as above. A and B denote the two whole projections.
A split divides A into two 512-column pieces. Keep the control input on the
host and the completed result in host row order. Graph timing excludes explicit
IO and includes completion and any necessary dispatch rendezvous. Wall includes
input fan-out, synchronization, output reads and joining. Two independent orders
each have eight untraced collections per arm. The additional timing of each
worker ran once between untraced passes in each order. Timings below are medians
and ranges of complete collections divided by 16, in ms per input.

| Work | Mapping | Graph ms | Complete ms | Jobs/s for two independent results | Bitwise vs single-core reference |
| --- | --- | ---: | ---: | ---: | --- |
| A | Single core | 0.546 | 1.171 (0.998–1.425) | — | Yes |
| A | Two concurrent shards on one card | 0.685 | 1.393 (1.333–1.676) | — | Yes |
| A | Two concurrent shards on two cards | 0.508 | 1.137 (0.941–1.283) | — | Yes |
| A | Native two cores | 0.496 | 1.141 (0.987–1.180) | — | No |
| A | Native eight cores | 0.474 | 1.075 (0.906–1.251) | — | No |
| A, B | Serial on one card | 1.114 | 2.359 (2.083–2.489) | 848 | Yes |
| A, B | Concurrent on one card | 0.750 | 1.435 (1.366–1.720) | 1,394 | Yes |
| A, B | Two branches in one two-core graph | 0.594 | 1.570 (1.290–1.806) | 1,274 | No |
| A, B | Concurrent on two cards | 0.648 | 1.291 (1.105–1.410) | 1,550 | Yes |
| Half of A then down | Host handoff on one card | 1.034 | 2.407 (1.879–2.689) | — | Yes |
| Half of A then down | Same handoff across cards | 0.887 | 2.100 (1.909–2.257) | — | Yes |

The last pair models a data dependency using expert 28's down projection
without activation or gating. It is a boundary probe. The graph spans in this
pair sum two sequential calls. The two-card roles were reversed for the second
process. Both card-alone checks preceded joint execution. The independently
scheduled A and B jobs took 1.05× and 0.96× their own solo times in the first
traced pair and 1.15× and 1.27× after swapping cards. Per-worker instrumentation
perturbed that second sample by 19%, so these ratios are diagnostic. Use the
untraced makespans above for decisions. The pair was one supervised workload.
All unrelated timing jobs were serialized.

The two-card split uploaded 8,192 logical bytes and downloaded 2,048 per input,
compared with 4,096 and 2,048 for a whole projection. The observed advantage
over the single-core result was below 3% with overlapping ranges. Do not use
two cards for that isolated projection. Concurrent whole projections produced
more independent results per second. That finding does not imply lower latency
for a single dependent prediction. All outputs repeated across process orders.
FP32 relative L2 was 0.0206% for A and explicit sharding, 0.0298% for native
two-core A and the merged pair, and 0.0411% for native eight-core A.

## Per-layer embedding (PLE) overlap

The PLE key and value projections depend on the encoded n-gram row, while the
gate needs layer 0's output. Start the projections on RK1828 core 1 as soon
as the encoder finishes, execute layer 0 on core 2 and join before the gate.
Use the same card, placement, FP32 gate, convolution, history and residual
addition as the sequential control. Restore the real 95-position history,
then process positions 95–110, including the final prompt row and 15 Decode
inputs. Each order ran five warmed untraced passes and a trace bracketed by
untraced passes. The separate trace perturbation ranged from −1.12% to +2.28%.

| From encoding to layer-1 input | Forward ms/row | Reverse ms/row |
| --- | ---: | ---: |
| RK1828 after layer 0 | 17.558 (16.997–17.947) | 17.345 (16.956–17.692) |
| RK1828 concurrent with layer 0 | 13.762 (12.809–14.270) | 13.885 (13.401–14.371) |

Keys, values, outgoing rows, PLE history, FP32 recurrent and convolution state
matched the original implementation bitwise. Measured join waits averaged
about 2 µs. This saves 3.46–3.80 ms once per position. Even if fully preserved
in the 461 ms Decode step it would recover less than 1% of its latency.
Prefill has a different opportunity because this is the first pipeline stage.

### Offline integration and sensitivity

The offline integration gives one additional worker ownership of the existing
RK1828 PLE projection graph. It sends one reusable row after encoding, waits
for its tagged reply even if layer 0 fails, and keeps the gate and PLE tail on
the original stage. The projection and layer 0 require disjoint single-core
placements. The candidate leaves the serial and original pipelined paths
available. The [subsequent board comparison](qwen4-decode-followup-results.md#moving-the-per-layer-embedding-projection)
tests this path at four and five workers per card.

A CPU simulation replaced native graphs and DeltaNet arithmetic with stateful
test doubles. With four workers per card, the original, inline and overlapping
variants agreed on 39/2 snapshots, repeated 96/16 outputs, 107/16 and two-turn
replay/retention. There were 582 verified concurrent rendezvous and six injected
failure cases. A projection error was incorrectly reported twice as both a
request and a release error. The corrected handler reported the two errors
separately when both were injected. With five workers per card the additional
96/16 test had 222 rendezvous and identical predictions across a reset.
These checks establish scheduling properties only.

To prioritize a future comparison, replay the existing 16- and 20-stage host
timelines with the measured durations held fixed except for a hypothetical
3.46–3.80 ms reduction per position at stage zero. Enforce causal delivery,
stage serialization, a single waiting slot per hop, bounded input messages
and serial predictions after the prompt. Preserve measured scheduling gaps
or remove them in a sensitivity check. Both cases give nearly the same
direction. In the 16-stage trace, stage 1 took 5.47 worker-seconds during
Prefill versus stage 0's 4.86. The model saves only 3–4 ms before the first
token. In the 20-stage trace, stage 0 took 5.06 worker-seconds, more than any
other stage. The hypothetical TTFT reduction is 316–346 ms. Bus contention,
core scheduling and actual service times can change. These estimates do not
count as board measurements. Retain the 16-stage control and test the 20-stage
case separately if hardware work resumes.

## Remaining work

Use the vendor-supported primary DRM node for RK3588. Redirecting discovery
to a render node previously triggered a kernel Oops. Never repeat that path.
After reboot and primary-node permission repair, the unmodified RKNN2
MatMul API passed the standalone FP16 PLE fixture on core 0. With resident
weights and one repeated row, the median of eight 16-call means was 3.861 ms
including input and output copies. Eight additional 16-call collections
measured MatMul separately. The 256 timed calls produced 256 core-0 interrupts.
Key and value relative L2 errors against the FP32 fixture were 0.0215% and
0.0203%. This excludes cross-device coordination and generation.

Individual warm W8 MoE controls on all four cards matched the archived
16-row result bitwise. First-use contiguous memory allocation warnings
did not recur during warm replay. Inspect new warnings and the local
incident ledger before further runs. Evidence is under
`.cache/rk1828/transfer-recheck-54IAcCvT/`.
The [follow-up](qwen4-decode-followup-results.md) resumes from these
controls and applies the [same acceptance criteria](#evidence-and-promotion).
C128 cannot run the planned 496/16 or 1,008/16 workloads. Both need a matching
attention package and runtime.

Local evidence is under `.cache/rk1828/qwen4-decode-parallelism-6sOad1Ke/`.
Use `README.md` for the index, `moe-pool.json` and `rows/route-fit.json` for
numerics, `operator-stats.json`, `projection/pooled.json` and
`ple-front/summary.json` for the isolated tests, and
`overlap/early-ple.patch` and `mock/README.md` for the offline work.
The layer-4 FP32 and routing comparisons are in `suffix/reference/report.json`
and `suffix/check/fit.json`.

## Evidence and promotion

Use the [shared measurement contract](../deployment/inference-roadmap.md#measurement-contract).
Warm short probes, then collect at least five sets of 16 real rows or 15
stateful steps. Separate graph time from complete latency. Repeat in reverse
order before promoting a candidate.

For W8A16 run three untraced 96/16 requests per arm. Require all 16 IDs and
bitwise checks of hidden states, logits, per-layer embeddings, convolution,
FP32 recurrence and valid KV at 39/2. Verify retained history and 107/16,
preserving the known last-ID difference (board 3172, BF16 2688). Keep
changed arithmetic diagnostic until it meets the applicable accuracy gates.

Require at least 3% lower median post-first latency, at most 3% TTFT regression
and a lower request wall time. Treat overlapping ranges as inconclusive.
