# Qwen3.5-0.8B on one RK1828

> **摘要**　混合宽度图在九条输入上生成的99个token均与对照一致，但重复Prefill时内部状态仍可能不同。正式对照沿用单行图，混合宽度结果仅供定位问题。

**Use the mixed-width run as a latency reference only.** It matched 99/99 greedy
IDs across nine prompts, but repeated Prefill can produce different states.
The mixed graph and its six handoff variants are available for controlled
diagnostics only. The [C512 length study](context-scaling.md) uses
the packed single-row decoder with streamed embedding and direct head input.

See the [package and precision guide](qwen.md), the
[measurement contract](../deployment/inference-roadmap.md#measurement-contract) and
the [next experiments](../../../TODO.md#rk1828-qwen35-08b-decode-gap).
All layer numbers start at zero. Each of six groups consists of three gated
DeltaNet layers and one full attention layer. All 24 contain a feed-forward
network (FFN). M denotes rows processed together, C denotes context capacity.

## End-to-end comparisons

RKNN3 1.2.0, W6A16 with groups of 32 weights, one dinner invitation, 96 input
and 16 greedy output tokens. TTFT includes the first prediction. Decode
includes any switch after that prediction. The later three SpecFerry rows
below use medians of three warm runs. Exclude preparation and reset.

| Path | TTFT ms | Wall ms | Output tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| Initial six groups, two cores each | 8999.77 | ~10479 | 1.527 | 10.14 |
| Packed M1, paired control | 5961 | 6988 | 2.29 | 14.69 |
| Parallel M16 with serial layer 8 | 1820 | 3108 | 5.15 | 11.65 |
| Balanced mixed widths | 1149 | 2435 | 6.57 | 11.67 |
| Historical vendor LLM Session | 66.75 | ~197 | 81.06 | 114.82 |

Initial and Session rates pool three fresh runs. Approximate wall times
use 16 / output rate. The Session used eight cores and C512 with M128/M1
graphs. SpecFerry used C128. Session matched the 16 IDs but exposed no
equivalent internal snapshots. Its internal execution schedule is unknown.
The mixed path cut TTFT by 81% and wall time by 65% against its M1 control.
For the chronology and local evidence see [artifacts](#artifact-index).

## Prefill

The mixed path pads on the left to 128 rows. Only real rows commit KV and
their positions start at zero. Zero padded rows again after attention.
Use the last valid row for the first prediction.

```text
Embedding M128
  -> 6 groups of [DeltaNet x 3, causal attention M128]
  -> output head -> first ID
  -> state handoff -> packed M1 decoder + separate vocabulary head
```

Of the 18 recurrent layers, five use two M64 passes to fit the core budget.
Twelve combine two M64 solves with M128 projections and FFN. Layer 8 uses
serial M16. The 46 resident graphs have 1,060,668,928 weight bytes. Peak
compiler cost on a Prefill-only core was 186,386,944 bytes.

### What reduced TTFT

These are paired observations from different builds. Do not add the savings.

| Change | Before → after | Interpretation |
| --- | --- | --- |
| Serial M16, layer 0 only | 385 → 167 ms | Matched device M1. Faster local work alone did not justify the modular graph boundaries. |
| Batched causal attention, six layers | 3620 → 287 ms | TTFT fell from 6638 to 3302 ms with M16 DeltaNet. |
| Batched embedding | 464 → 35 ms | TTFT fell from 3312 to 2892 ms. CPU lookup was a diagnostic. |
| Parallel M16 recurrence | 2892 → 1762 ms TTFT | Only 6/9 prompts matched. A serial fallback at layer 8 recovered all nine at 1820 ms. |
| Balanced mixed widths | 1820 → 1149 ms TTFT | Attention fell from 290 to 133 ms and lookup from 32 to 18 ms. The remaining ~500 ms saved includes projections, recurrence, FFNs and handoffs. |

### Choosing a chunk length

Layer-zero module sweep on 128 rows (96 real rows and 32 repeated prefix
rows). Entries give graph / replay wall in ms. The width sweep predates
the balanced solver. The rejected M128 result does not test balanced M128.

| Module | M16 | M32 | M64 | M128 |
|---|---:|---:|---:|---:|
| Gate projection | 5.66 / 18.52 | 3.20 / 12.31 | 2.76 / 9.91 | 2.20 / 8.26 |
| FFN | 8.14 / 18.71 | 5.97 / 14.03 | 5.26 / 11.23 | 4.62 / 10.08 |
| Lookup | 4.86 / 30.11 | 2.97 / 13.75 | 1.61 / 7.59 | 1.06 / 5.09 |
| Attention layer | 20.17 / 42.51 | 15.24 / 28.50 | 13.47 / 23.42 | 12.59 / 19.39 |
| Recurrence | 23.44 / 61.49 | 14.45 / 43.10 | 10.30 / 33.39 | 11.19 / 31.59 rejected |

### Stable block recurrence

[Chunkwise Gated DeltaNet](https://arxiv.org/abs/2412.06464) replaces serial
updates within a block by a triangular solve. Blocks still carry state in
order. Build pairwise decay products without dividing by cumulative decay.
Use the key Gram matrix, decay and beta to form a strictly lower correction
matrix L. Solve (I − L)U = R for all corrections, then compute the output
rows and one final state. FP32 graph ports do not specify internal precision.

Repeated squaring was unstable even in unquantized CPU ONNX. Error against
the M16 trajectory grew from 0.05% at layer 4 to 13.10% at layer 5 and
30.13% at layer 23. One board run stopped with nonfinite values. The first
failing operator was not captured.

The balanced solver doubles the diagonal block size from 1 to 64. Given
inverse diagonal blocks U and V and lower coupling C in I − L, the inverse
off-diagonal block is −VCU. Compare the same front outputs over 17 layers
and two consecutive M64 blocks per layer with serial FP64.

| Scope | Balanced result |
| --- | --- |
| CPU ONNX core | Worst relative L2 below 2.71e-7 on rows and state |
| CPU ONNX, 24 layers | Final hidden relative L2 vs M16 fell from 30.13% to 0.091% |
| Board, isolated solve | Worst row and state errors 0.205% and 0.239%, both layer 4. Four repeats agreed bitwise. |
| Board, two blocks | Median 10.48 ms graph, 34.58 ms with staging. Layer 0 took 10.45 ms vs 10.30 ms previously. |

To reconstruct the isolated ONNX core, run
`python -m tools.deploy.export.rk1828.qwen_delta_chunk --width 64 chunk.onnx`
in the reference environment. Widths 32 and 64 use the same balanced solve.
The [CPU test](../../../tests/unit/tools/test_qwen_delta_chunk.py) checks two
consecutive chunks against serial FP64, including zero decay. Inputs come
from the front projection and convolution. The core has no weights and
does not include those operations, the FFN or the layer 8 fallback.

### Repeatability

Keep the two known problems separate.

- **Layer 8.** At fixed front outputs and incoming state, the M16 parallel
  state differed from FP64 by 12.202% versus 0.145% for serial. Layers 9
  and 10 stayed below 0.1% in the same comparison. Keep the fallback.
- **Layers 17–21.** Two identically inspected serial passes first differed
  in layer 17 state. At layer 21 the value peak changed from 6.02 to 14.79
  and recurrent relative L2 reached 36.6%. All 48 copies matched their own
  sources. This occurred before concurrent transfer.

Use the 96-token dinner input with 32 leading zero rows and hidden inputs
from the balanced CPU ONNX trajectory. These are independent fixtures,
not captures of the failed run. Reset history and recurrence before each
of eight passes per layer. Use borrowed bindings on six passes and host
copies on two. All inspected outputs at layers 16, 17 and 20 matched
bitwise. At layer 21 the first three passes matched. The remaining five
differed from the first, including both binding modes. The largest
relative L2 was 0.00205% for recurrence and 0.0105% for next hidden.
The earlier 36.6% deviation has not been reproduced.

The original layer 21 front alone on core 6 changed on the second pass
with constant hidden input and zero convolution history. Relative to the
first pass, all 31 later passes first differed at zero-based row 77
(prompt offset 45), affecting 34 key, 74 query and 40 value elements.
Maximum absolute value difference was 0.000244141. This precedes the
recurrent solve and does not require a tail or asynchronous transfer.
An extra-output build exposing normalization, QKV and convolution sum
was stable across two runs of 32 passes. Its weights match the original
bitwise. The compiled operator counts differ by three extra reshapes, and
reported memory rose from 39,680,000 to 43,090,432 bytes. Check temporary
buffer lifetimes and layout before changing the weight precision. These
differences do not identify the failing operation.

**Position control.** Move rows 74–77 as a unit to preserve the four-tap
convolution window, swapping with windows ending at 96 and 50. Use a
fresh context for each arrangement and compare against that arrangement's
first output. In three 12-pass sequences the differences in Q, K and V
always began at row 77 when present and ended at 80. They did not move
with the text. On restoring the original input, the fourth pass reached
rows 77–84 and 3,443 value differences. The peak of 0.07422 tripped the
0.05 diagnostic guard. Preserve the numerical hold. See the local
`.cache/rk1828/triage-8XYSJHcu/results/shift/` records.

For a separate CPU ONNX control, perturb hidden inputs with six seeded
noise samples per scale and region, over all live rows, rows 74–77 or
the last four rows. At nominal relative L2 of 0.1114% in the affected
region the largest recurrent discrepancy was 0.1234%. Even 1% noise
gave at most 0.987%. The 54 synthetic tests did not reproduce the previous
36.6% drift. The failed run's actual hidden perturbation is unknown.
The compiled task exposes a 128-position QKV projection followed by the
convolution path. The available shapes do not locate a split at row 77.
Check the projection and convolution separately before attributing this
to weights or numerical amplification. See `scratch/archive/injection.json`
in the [layer diagnostics](context-scaling.md#evidence).

## State handoff and Decode

The separate Prefill and Decode graphs use different cores. No direct
binding passed the compatibility checks for these 48 states. This transfer
occurs once, after the first token. Subsequent M1 steps reuse on-card state.

| State | MiB | Device read | Host copy | Device write |
| --- | ---: | ---: | ---: | ---: |
| Recurrent | 18 | 101.19 | 7.57 | 76.77 |
| Convolution history | 0.844 | 29.03 | 0.20 | 12.48 |
| Attention KV | 1.5 | 24.31 | 0.49 | 11.51 |

Transfer times are in ms. The replay table reports independent medians,
so component times need not add to the combined median.
A separate replay froze a single completed Prefill per process. For
embedding, set a fixed selector and update only one 2048-byte row instead
of all 128. Bind the decoder result directly to the head. For overlap,
one worker reads from completed producer contexts while the main thread
writes to the decoder. Join before running Decode. Each row below uses
three timed repeats after a separate audited pass. Medians are independent.

| Mode | Handoff ms | 15 steps ms | Combined ms | Post-first tok/s |
| --- | ---: | ---: | ---: | ---: |
| Serial baseline | 270.5 | 1018.1 | 1294.2 | 11.59 |
| Single embedding row | 270.5 | 990.4 | 1265.0 | 11.86 |
| Direct head binding | 270.0 | 999.3 | 1267.7 | 11.83 |
| Both Decode changes | 266.8 | 970.4 | 1237.3 | 12.12 |
| Both plus group overlap | 220.7 | 968.1 | 1188.4 | 12.62 |
| Both plus tensor overlap | 205.8 | 973.3 | 1179.1 | 12.72 |

All 24 continuations matched greedy IDs. All six audited modes agreed
bitwise on all 48 states at transfer and after 15 steps. Overlap ranges
intersect. No measured end-to-end result combines these changes with
repeated wide Prefill. Steady Decode in the last row was 15.41 tok/s.

## Graph placement and core count

### What the original gap measured

The first six-group trace took 98.07 ms per step, within 0.12% of its
adjacent controls. Decoder calls occupied 73.24 ms. The 41 synchronizations
took 19.69 ms **within** the measured regions. Eliminating synchronization
alone would yield at most 1.25×. A free decoder would still leave about
24.84 ms against the Session's 8.71 ms total.

For a roofline estimate, 497.6M dense coefficients imply 0.995 GFLOP per
step, excluding state and attention arithmetic. One ideal W6 read needs
373.2 MB (2.67 FLOP/B). Using 421 MB of packaged weights gives 2.36 FLOP/B
and 5.75 GB/s equivalent versus 57.41 GB/s for the eight-core head.
These file ratios do not measure DRAM traffic or a hardware limit.

### What changed with graph placement

The earlier placement sweep used a different build from the mixed
comparison above. The two-core combined graph ran the vocabulary head on
each prompt row. Other layouts used a separate head only for predictions.

| Decoder placement | Head | TTFT (s) | Wall (s) | Output tok/s | Decode tok/s | ms/step |
|---|---|---:|---:|---:|---:|---:|
| Six groups, 2 cores each | Separate, 8 cores | 8.985 | 10.479 | 1.527 | 10.04 | 99.63 |
| Six groups, 1 core each | Separate, 8 cores | 7.387 | 8.633 | 1.853 | 12.04 | 83.09 |
| One graph including embedding and head, 2 cores | In graph, 2 cores | 7.135 | 8.256 | 1.938 | 13.38 | 74.74 |
| One 24-layer decoder, 1 core | Separate, 8 cores | 5.596 | 6.544 | 2.445 | **15.82** | **63.21** |

Host timing with tracing off/on/off, ms per Decode step. The rate column
uses untraced runs. Component times include completion waits.

| Decoder | Off / on / off | Untraced tok/s | Decoder calls | Position | Hidden IO | Embedding | Head incl. IO | Other |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 6 groups, 2 cores | 100.15 / 103.13 / 98.64 | 10.06 | 73.60 | 11.30 | 8.51 | 4.21 | 5.46 | 0.05 |
| 6 groups, 1 core | 82.42 / 81.88 / 80.45 | 12.28 | 56.67 | 9.23 | 7.23 | 3.83 | 4.87 | 0.05 |
| 1 group, 1 core | 62.61 / 63.65 / 63.19 | 15.90 | 52.18 | 1.61 | 1.15 | 3.66 | 5.03 | 0.02 |

Merging single-core groups removed five calls and 30 synchronizations.
The logical payload fell only from 295,684 to 271,364 bytes. Position
and hidden movement fell by 13.71 ms. The packed decoder still occupied
52.18 of 63.65 ms. Eliminating all 6.47 ms of explicit synchronization
would yield only about 17.5 tok/s at otherwise fixed costs.

### Why isolated speedups disappeared

| Component | 1 core | 2 cores | 4 cores | 8 cores |
|---|---:|---:|---:|---:|
| Layer 0 gate projection | 0.651 | 0.451 | 0.592 | 0.563 |
| Layer 0 FFN, matched second pass | 0.685 | 0.619 | 0.654 | 0.551 |
| Layer 0 DeltaNet | 2.917 | 3.758 | 3.651 | 3.552 |
| Layer 3 attention | 1.465 | 1.289 | — | — |

All entries are graph ms. A four-layer replay took 9.03, 12.12, 10.81 and
10.95 ms on 1, 2, 4 and 8 cores. Splitting layer 0 into mixer and FFN
raised complete latency from 4.066 ms to 5.684 ms on 1+1 cores or 5.886 ms
on 1+8. Dispatch, new graph boundaries and handoffs outweighed the FFN gain.

For the projection sweep, use layer 0 W6A16 weights with six normalized
rows from the layer 21 fixture. This tests shape and execution cost,
not model accuracy. Median graph time in ms of five sets of 64 calls
after one warm set. Transfers and downstream unpacking excluded.

| Cores | Four Gemms | One packed Gemm | Max relative L2 vs same-core control |
| ---: | ---: | ---: | ---: |
| 1 | 0.633 | 0.595 | bitwise equal |
| 2 | 0.592 | 0.539 | bitwise equal |
| 4 | 0.551 | 0.508 | bitwise equal |
| 8 | 0.588 | 0.515 | 0.0924% |

Joining QKV and Z or all four projections followed by Split compiled
back into four exMatMul operations per core. Keeping one 8224-element
output retained a single exMatMul per core. Only A and B differed at
eight cores. Do not apply the standalone timing directly to the model.
Four- and eight-core ranges overlap.
### Decode projection through the complete first layer

Replay W6A16 layer 0 on 96 archived prompt embeddings at M1 with
convolution and recurrence feedback. Compare all hidden rows and final
states. Time graph execution and state binding swaps separately from
explicit IO. Each measurement covers 48 successive steps. The initial
screen used five sets. The paired repeat used seven sets and the same
four-tap convolution in every variant. No generation rate was measured.

| Paired repeat | Matmuls on core 0 | 1 core ms | 4 cores ms | Hidden relative L2, 1 / 4 cores |
| --- | ---: | ---: | ---: | ---: |
| Separate control | 11 | 3.083 | 3.818 | reference |
| QKV and Z with joint output retained | 10 | 3.145 | 3.761 | 0.064% / exact |
| QKV and Z with immediate Split | 11 | 3.151 | 3.676 | exact / exact |
| All four with immediate Split | 11 | 3.119 | 3.730 | 2.298% / 2.301% |

Only retaining the 8192-wide joint output preserved the QKV and Z
merge. It cost 2.0% on one core and saved 1.5% on four. The first
screen gave 3.161 vs 3.166 ms and 3.778 vs 3.773 ms respectively.
Timing ranges overlapped. Keep the original layer. Four-way Split
also changed the final recurrent state by about 1.9%. Matched controls
rule out the convolution rewrite as the sole explanation.

The compiler decomposed direct Slice and Gather as well. Reshaped
extraction timed out at 210–240 s. Exposing all four joined projections
or separating the consumer graph triggered unsupported MatMul lowering
for the original convolution. Four-tap alternatives and padded small
projections reached code generation but exceeded 120–160 s limits.
No completed full-layer measurement retained all four in one MatMul.

## Recurrent state ablation

On one core, run layers 0–2 together. Pass 32 real dinner prompt
embeddings through the intact graph with feedback, then freeze each
layer's history and state at that boundary for every variant. Replay
two alternating sets of 32 later prompt rows. Each number is the median
of five batch means after one warm set, excluding explicit IO. These
are counterfactual graph times, not valid generation rates.

| Variant | ms per three layers |
| --- | ---: |
| Intact before / after | 8.109 / 8.133 |
| Keep state reads and prediction, omit update and state output | 5.823 |
| Replace recurrence with a pointwise surrogate | 3.687 |
| Remove FFNs only | 7.446 |
| Remove FFNs and replace recurrence | 3.013 |

The surrogate keeps Q, K, V, beta and decay live. Packaged weights
change by 1536 bytes out of 54,662,144. Relative to the mean of the two
intact medians, state removal saves 4.434 ms with FFNs and 4.433 ms
without. Omitting update and state output saves 2.298 ms with unchanged
weight size. Removing FFNs reduced the file by 27.88 MB but saved only 0.675 ms.
The state terms include changed compiler decisions and IO. If the
three-layer marginal cost scaled to all 18 recurrent layers, it would
account for about 26.6 ms of the 64.9 ms fixed-state step. Even saving
that entire estimate leaves about 38 ms versus 8.71 ms for Session.
This is a planning estimate, not a hardware ceiling or a valid model.

### Recurrent state layout

Layer 0 ran 96 M1 positions with FP32 state. Complete time uses three warm
passes. Graph time uses a separate collection. Each layout repeated bitwise
internally. Neither exact alternative reduced complete time.

| Shape | Complete ms/row | Graph ms/row | Matches original |
| --- | ---: | ---: | --- |
| 16 × 128 × 128 | 3.775 | 3.078 | Yes |
| 2048 × 128 | 3.913 | 2.988 | Yes |
| 16 × 16384 | 3.881 | 3.013 | Yes |
| 1 × 16 × 128 × 128 | 3.495 | 2.662 | No |

## Profiling and safety limits

The operator profiler repeatedly ranked the mixer high but distorted time
unevenly. On four layers and two cores, collection took 5267 ms versus
12.29 ms per ordinary call. Core sums were 145% and 51% of ordinary wall.
It predicted a 0.0495 ms split penalty versus 0.650 ms without collection.
Use rankings to select ablations. Never add per-core sums as wall time.

The vendor exporter supplies an explicit linear attention operator.
In four layers, direct substitution reduced compiler barrier count from
90 to 39 per core. Session had 24. Direct substitution failed state checks
and a diagnostic process later received SIGSEGV. There is no valid fused
timing. A single-core graph including the head also failed allocation
before generation. Both paths and the failed M32 and wide runs remain
on hold. Consult the [board rules](../deployment/inference-roadmap.md#before-any-future-board-work).

## Artifact index

These local directories under `.cache/rk1828/` hold recipes, raw outputs and
failed runs. They are outside Git. Remote scratch directories are temporary.
Do not relaunch recorded supervisors.

| Comparison | Local directory suffixes after `qwen35-` |
| --- | --- |
| Session and M1 | `gap-tRjgXo75`, `scaling-204558`, `decode-attribution-2122` |
| Profiling and fusion | `profile-194554`, `profcheck-1214-0924`, `fusion-int32-1959`, `diagnostic-201803` |
| Early widths and state continuation | `batch-1214-0934`, `continuation-1214-0957`, `width-1214-1003`, `recurrence-1214-split`, `paired-G0f4`, `bind-Uvjg`, `layers-0S6c` |
| Modular Prefill | `quality-AN1J`, `generation-u5Yo`, `prefill-breakdown-QBJ8`, `causal-HKiv`, `lookup-Jvjh` |
| Chunking and drift | `chunk-GaWW`, `chunk-full-59Yp`, `chunk-selective-gb6K`, `drift-jSSk`, `single-fallback-w7ym`, `layout-WW0P`, `wide-JySp` |
| Mixed widths | `hybrid-3Yyi`, `balanced-ZdcR`, `balanced-full-C77P` |
| Handoff | `handoff-djFR`, `serial-audit-djFR`, `pipeline-audit-djFR`, `schedule-U536`, `frozen-U536`, `stream-U536` |
| Layer and state controls | `repeat-lk39`, `projections-U536`, `packed-U536`, `consume-9svV`, `consume-paired-9svV`, `marginal-HHhP` |
