# OPT-350M on one RK1828 and NP101

Archived on 2026-12-18. The RK1828 adapter and executable packages were retired.
The results below use `facebook/opt-350m` revision `08ab08cc4b72ff5593870b5d527cf4230323703c`
and RKNN3 Toolkit 1.2.0. Git revision `6ada157` retains the historical RK1828 implementation.
The RK3588 host ran one RK1828 at `0001:11:00.0` with all eight cores. Each reported
request uses the original NP101 input IDs, checkpoint and greedy policy. NP101 EP and
SoC timings come from historical device runs. The SoC long-request results cover the
documented historical board layout. RK1828 retained FP16 weights and KV throughout the
selected configurations. Internal arithmetic in the two compilers can differ.

## Matched generation workloads

C is the compiled context capacity, M the rows per graph call. Pointwise denotes the
two feed-forward projections expressed as 1×1 convolutions across all 24 layers. Times
and rates below read **NP101 → RK1828**. Each request actually produced 16 tokens.
First-token time includes prompt processing. Actual throughput divides all generated tokens
by the sum of generation wall times. Decode throughput divides the 15 post-first-token
intervals per request by their total duration. Both omit initial setup, separate reset
and final snapshots. The C512 long decode interval includes the prefill-to-decode model
reload and transfer of the live KV cache. RK repeats count individual requests. The
C256 113-token case ran twice within one process. Independent processes were used
for the other selected configurations.

| NP101 and capacity | Input → output | RK1828 configuration | RK requests | First token (s) | Actual (tok/s) | Decode (tok/s) | Actual speedup |
|---|---:|---|---:|---:|---:|---:|---:|
| EP C64 | 17 → 16 | M8 pointwise | 9 | 1.782 → 0.059 | 1.96 → 44.21 | 2.35 → 49.58 | 22.57× |
| SoC C128 | 17 → 16 | M16 pointwise | 3 | 1.152 → 0.047 | 2.95 → 39.18 | 3.50 → 41.56 | 13.30× |
| SoC C128 | 97 → 16 | M16 pointwise | 3 | 5.488 → 0.165 | 1.64 → 30.36 | 3.50 → 41.48 | 18.55× |
| SoC C256 | 17 → 16 | M16 pointwise | 3 | 1.665 → 0.067 | 3.00 → 28.33 | 4.09 → 30.12 | 9.44× |
| SoC C256 | 113 → 16 | M16 pointwise | 2 | 6.374 → 0.260 | 1.52 → 20.97 | 3.62 → 29.83 | 13.78× |
| SoC C256 | 241 → 16 | M16 pointwise | 6 | 21.461 → 0.524 | 0.64 → 15.69 | 4.09 → 30.25 | 24.65× |
| SoC C512 | 17 → 16 | M16 pointwise (short only) | 3 | 1.842 → 0.102 | 2.45 → 18.27 | 3.21 → 19.40 | 7.45× |
| SoC C512 | 497 → 16 | M8 prefill / M1 decode | 3 | 47.108 → 3.636 | 0.31 → 1.07 | 3.24 → 1.33 | 3.47× |

The original C256 241-token control reached 1.88 tok/s at M1. Fixed M4, M8 and M16
Gemm reached about 5.84, 9.54 and 15.2. Switching both FFN projections in all 24 layers
to pointwise gave 15.69 across six requests. The surrounding M16 Gemm controls remained
near 15.2. On C512 the short graph passes the 17-token prompt but fails the 497-token
final-logit check. For the matched short-then-long sequence, M8 followed by M1 passed
both turns in three production processes. The long row reports those production runs.
With M1 alone the long request delivered about 0.58 tok/s.

The C256 production export reproduced the SHA-256
digests for the measured candidate's ONNX, RKNN and external weights.

## C512 direct-graph performance

Each eight-core model ran 17 → 16 followed by 497 → 16 in a new process, first in
ascending and then descending variant order. Each request used reset mode. Throughput
includes every completed request regardless of final tensor tolerance. All 320 generated
IDs matched the references. Times exclude model initialization, explicit reset and
diagnostic snapshots. Each rate pools both runs.

| Direct graph | 17 → 16 actual tok/s | 497 → 16 first token (s) | Generation (s) | Actual tok/s | Post-first decode tok/s |
|---|---:|---:|---:|---:|---:|
| M1 Gemm | 9.21 | 26.787 | 27.605 | 0.58 | 18.32 |
| M4 pointwise | 14.12 | 6.997 | 7.841 | 2.04 | 17.78 |
| M8 pointwise | 15.50 | 3.586 | 4.447 | 3.60 | 17.41 |
| M16 Gemm | 17.88 | 1.663 | 2.451 | 6.53 | 19.05 |
| M16 pointwise | 18.21 | 1.627 | 2.397 | 6.67 | 19.46 |

On the long request both M16 pointwise runs had two out-of-tolerance final logits and
one out-of-tolerance last-layer value-cache element. M16 Gemm passed all numerical
checks on the first run. The second had one outlying final logit, five key-cache elements
and three value-cache elements. These observations span the
two measured launches only. Raw checks and both timing collections are indexed by
`.cache/rk1828/opt-parity/c512-direct-performance/performance.json`.

## Optimization coverage and acceptance

| Experiment from the OPT investigations | RK1828 result and retained scope |
|---|---|
| Block prefill, vocabulary head, context capacity | Compared M1/M4/M8/M16 across C64–512 and fixed final-row versus every-row projection at C256. Static final-row selection passed. C64 M16 failed one cold process's first request, including token IDs. M8 pointwise passed nine requests across three processes. |
| Feed-forward network and projection layout | Compared Gemm, MatMul, packed QKV, split FFN, split vocabulary projection, transposed layouts and pointwise FFN in 4, 6, 8 or 24 layers. The 24-layer form improved accepted C256 throughput. Splitting the C512 M8 head still left final-logit outliers. |
| KV layout, precision and movement | Compared resident buffer swaps, full host KV round trips, additive positional updates, mapped current-slot writes, transposed keys, merged key/value and FP32 cache ports. Full host copies reduced C64 M1 actual throughput from roughly 28 to 4 tok/s. Left-aligned writes and transposed K reached about 2.0 tok/s on C256 M1, below the selected block graph. |
| Readback, host placement and profiling | Compared selected-ID and full-logit readback, host CPU affinity with controls before/after, and aggregated SDK tracing off/on/off. The traced C256 run recorded 45 decode executions for the three-request collection. The main rates use ordinary untraced processes. |
| Partitioning, weights and decoder handoff | Tested two groups of 12 decoders on separate cores, two/four/eight-core C512 builds, external FFN inputs, direct block decode and M4/M8/M16-to-M1 handoff. The external-weight experiment failed during SDK memory creation and the process exited abnormally. A memory query and a separate known-good C256 run on the second card succeeded afterward. |
| Embedding and selection | The 4,096- and 8,192-row embedding partitions failed numerical checks. Greedy selection runs on device. A seeded multinomial control compiled to an RKNN custom operator requiring a runtime implementation. Hardware sampling throughput is unavailable. |
| Functional cost attribution | Replayed all 21 original subgraphs at decoder layers 1, 12 and 24 using archived states at positions 17, 24 and 31. All output elements passed. Each mean spans 18 timed executions with input preparation, explicit transfers and logging excluded. Per-segment timings for both devices are in the evidence index. |
| NP101-specific interfaces | NBG binaries, FCL calls, Verify cache and private driver tracing belong to the NP101 SDK. Corresponding RK experiments used ahead-of-time RKNN packages, standard graph and layout variants, and public SDK timing. Direct equivalence for those private interfaces remains unavailable. |

A successful full request requires exact selected IDs and consumed length, every final
logit and live final-layer K/V element within `abs(error) <= 0.08 + 0.02 * abs(reference)`,
and zero unused KV slots. The C256 EP 241/3/241 boundary prompts use different IDs from
the accepted SoC long/short/long suite. EP long prompts exceeded the final-logit tolerance.
In the EP three-turn 36/78/121-token replay all 48 output IDs matched for both reset and
prefix reuse, but final tensors exceeded tolerance. On the C512 21/109/193/274-token replay,
M1 returned all 256 expected output IDs with matching last-layer KV and final-logit
outliers on each of the four turns. These workloads have no accepted speedup here.
C256 also passed the original single-request capacity boundary (256 → 1, then stop).
Historical C128/113 NP101 kernel-health acceptance was withdrawn. The reported 113-token
row uses the separately accepted C256 baseline with identical input IDs.

The dynamic M16 selection experiment on `0000:01:00.0` returned an output acknowledgement
failure. A subsequent original-model information query timed out. The failed process
exited and that card was left in its existing state. The reported runs use the independent
second card specified above.

## Original C256 M1 board configuration

On 2026-11-25, RKNN3 1.2.0 ran the original NP101 C256 request on a single RK1828
using its eight cores. The device exposes FP16 KV and logits, an FP32 attention-mask port
and INT32 token IDs. The single-core full model failed during initialization. The eight-core
build distributes the weights across the card. Keep the unused Gemm beta coefficient at one
when exporting two-input projections. Toolkit 1.2.0 folds a following bias into Gemm;
the zero-coefficient export reproduced the bias-free first-layer K and V on hardware.

For 17 prompt tokens and 16 generated tokens, three independent runs matched all 16 reference
IDs. The final 50,272 logits and both last-layer KV tensors (32,768 consumed elements each)
passed the original device tolerances. Unused KV slots read back as zero. The three final
snapshots were byte-identical. The post-prefill snapshot also passed. Median first-token time
was 0.571 s, generation time 1.084 s, actual output 14.77 tok/s and post-first-token
decode 29.13 tok/s over 15 intervals. Model initialization is outside these timings.

A separate C256 run with 128 input tokens generated all 64 expected tokens and passed
the final logit and KV checks. This single request recorded a first-token time of 4.236 s,
generation time of 6.341 s, 10.09 tok/s actual output and 29.93 tok/s over 63 subsequent
intervals. The original prompt, reference, generation record and validation are in
`.cache/rk1828/opt-c256/long-128-64-dsfdNf1w/`.

An additional teacher-forced comparison inspected the complete vocabulary at all 16 prediction
steps. Eleven of 804,352 scores exceeded `atol=0.08, rtol=0.02` against the pinned CPU
full-prefix reference, at steps 2, 3 and 13. The first and final steps passed. Expanding softmax
in the source graph still produced fused attention in the compiler. A left-aligned additive
KV update reproduced the same outlier counts. Running two groups of 12 layers on separate
single cores increased the count to 36. The eight-core graph is the verified deployment for
the original acceptance scope. Per-step logit equivalence and the internal precision of all
fused arithmetic remain open.

## Evidence

Under `.cache/rk1828/`, `opt-parity/comparison.json` lists eight matched
workloads and 96 trials including failures. The trial directories retain
the input fixtures, measurements, validation outputs and device history.
The C256 M1 median and per-step checks are in `opt-c256/acceptance.json`.
Compiler logs and manifests are in
`retired-records-20261218/opt-compiler-evidence.tar.gz`. The old payload
and runner digests identify historical runs only. The dynamic selection
failure and the later failed original-model retry remain on record.
