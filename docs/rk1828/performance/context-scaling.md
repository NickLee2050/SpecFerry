# RK1828 context length and generation

> **摘要**　已执行122项SpecFerry请求和28项原厂Session对照，其中14项SpecFerry结果仅供诊断。Gemma4-E4B W8在896输入、64输出下，改用C1024、M128及新放置后，TTFT从593.96s降到22.35s。两端各测一次，不能把26.57倍收益全部归因于M。

For the four native Session controls see the [release comparisons](#matched-session-screens).
The [earlier pilot](#three-model-prefill-pilot) covered three models. The original Qwen4 sweep used
paired M1 before compact KV and joined DeltaNet. For 96/16 and 384/16
with the later graphs see the [four-card comparison](../experiments/qwen4-phase-handoff.md#four-card-generation-with-one-resident-bank).
Keep fixed-output timings separate from the EOS runs below.

## Release coverage

December 21 offline review. The [request ledger](generation-coverage.tsv)
selects one deployment per model, backend, decoder precision and input length.
It covers 18 SpecFerry profiles and four native Session controls. The
[seven requests](../models/whole-model-coverage.md#workload-matrix) use actual
rendered IDs. The 896-input task varies the cap. An early EOS counts at
its actual output length. The quality screen, short admission seeds and
forced replays are separate.

| Model | SpecFerry W4 / W6 / W8 executed (seven unless noted) | Largest tested C by precision | SpecFerry caps at 896 | Session executed (seven unless noted) |
|---|---|---|---|---|
| Qwen3.5-0.8B | 7 diagnostic / 7 / 7 | 2048 / 2048 / 2048 | 512 / 512 / 512 | 7, W6 through C2048 |
| Qwen3.5-9B | 7 / 7 / 7 | 2048 / 2048 / 2048 | 128 / 128 / 128 | 7, W4 C57344 |
| Qwen4-9B-A3B | 7 / 7 / 7 | 2048 / 2048 / 2048 | 128 / 128 / 128 | Two-layer hold |
| Gemma4-E4B | 7 / 7 / 7 | 2048 / 2048 / 2048 | 128 / 128 / 128 | 7, W4 C16384 |
| Gemma4-12B | 7 / 7 / 5 of 5 | 2048 / 2048 / 1024 | 16 / 64 / 64 | 7, W4 through C2048 |
| Gemma4-14B-A4B | 7 diagnostic / 7 / 5 of 5 | 2048 / 2048 / 1024 | 128 / 64 / 64 | No matching adapter |

**SpecFerry** executed 122/122 in-scope cells, comprising 42 repeated,
66 single and 14 diagnostic cells. **Session** executed 28/28 cells,
three repeated and 25 single, across the four supported models.

The ledger preserves all 126 planned SpecFerry cells. W8 requests at 1025
and 1920 inputs on [12B](../models/whole-model-coverage.md#gemma4-12b-w8-c2048-pilots)
and [14B](../models/whole-model-coverage.md#gemma4-14b-a4b-fixed-kv-budgets)
are marked `excluded-capacity`. They count as neither passes nor outstanding
requests for Push 1. Keep the W8 cases that fit. No timing was removed.

F closed the final two cells at 14B W8 C1024 (513/7 and 896/64).
The 14B W6 C2048 requests at 1025 and 1920 each reached EOS after seven
tokens. Their W4 diagnostics produced six and eight tokens. E replaced
three existing E4B W8 selections at 384, 513 and 896 after the
[placement check](../models/whole-model-coverage.md#push-1-release-checklist).
Keep the [original comparisons](#gemma-width-capacity-and-placement) at equal
output caps. The 896/128 selection must not be compared directly with 896/64.

**Reading the ledger.** The overview gives the largest exercised context
even if a smaller package supplied the selected row. Select the largest measured eligible cap at 896.
Elsewhere prefer a fitting smaller context, the verified C512 Qwen4 combination,
grouped Qwen3.5-9B M1 and a one-row Gemma tail where available. Keep
unmatched or unstable controls visible in the [portfolio](../models/model-portfolio.md#optimization-coverage).
The W4 0.8B C2048 rewrite is diagnostic even though it finished once.
For each selected request require released execution, an exact input ID
match to the family fixture, consistent stops and the actual number of IDs.
Repeated rows give per-metric medians and min..max for the same schedule
and answers. Single and diagnostic rows do not establish a speedup.
TTFT and generation wall exclude setup and reset. Blank timing fields are
unavailable. Setup is per process and can appear on several rows.
Output is N/wall, Decode is (N−1)/(wall−TTFT), both in tok/s.

Source aliases refer to `.cache/rk1828/` and the run under `results/`.
`C`, `K` and `B` denote `c512-1019`, `coverage-2304` and
`baseline-1220-1012`. Under `feature-1414`, `D`, `V` and `X` denote
`dispatch`, `validation` and `e4b-1920-1221`. For historical `H` Session
rows use `queue-1220-1255/evidence/session-reuse.tsv`. Historical E4B
and 12B use `portfolio-IXnbnS6P/gemma12-context-1812/resident-1435/results/`
under `g4` and `tails` respectively. The local audit in
`release-review-BGvIiw/` preserves the selections and alternate runs.

**Offline refresh.** The reviewed TSV is the starting point. `J` denotes
the completed controls before the earlier process stopped, `G` the fresh
controller, `F` the fixed-budget 14B follow-up and `E` the E4B W8 placement
check after F released. Run from the repository root
in the SpecFerry environment. The [merger](../../../tools/benchmark/rk1828_coverage.py)
reads only finished groups with pass, release and zero exit status. It checks
the actual fixture IDs, stops, rates and repeated answers. A live group,
admission skip or failed comparison cannot replace a control. For the dense
adapter retain package layout metadata alongside the original command.
The feature view lists each selected input as `input@capacity:scope`.
It covers the selected paths only. See the [portfolio](../models/model-portfolio.md#feature-transfer-review)
for separate probes and holds.

```sh
cache=.cache/rk1828
python -m tools.benchmark.rk1828_coverage \
  --queue J "$cache/baseline-repeat-NGdrHD" \
  --queue G "$cache/grouped-recovery-1221" \
  --queue F "$cache/a4b-coverage-1221" \
  --queue E "$cache/e4b-w8-placement-1221" \
  --fixtures "$cache/coverage-2304/control" \
    "$cache/portfolio-IXnbnS6P/context-pilot-1725/control" \
    "$cache/baseline-1220-1012/control" \
  --output "$cache/offline-review-1221/evidence/coverage"
```

Review `ledger.tsv` and `features.tsv` there before updating the published
ledger and counts. A selected cap of 1024 does not supersede a matched
16-output control for a timing comparison.

The [workload contract](../../../tools/benchmark/rk1828_workload.py) defines fixed and variable caps. The merger writes `exceptions.tsv` alongside the ledger and feature table.
Task exceptions include historical decisions such as a skipped repeat.
Count pending workload cells from the ledger only. A diagnostic result
cannot replace an accepted control. For a reproducible matched report
also pass `--screens FILE`, a JSON array of reviewed pairs. Each entry
has `spec` and `session` arms with `source` (alias/tag), `cards`, `policy`
(`greedy`) and `samples` (the released controller rows for one schedule).
Verify release, policy and card count against the original run before
exporting each arm. The merger checks fixture IDs, model, cap, actual
output, stop and timing consistency. It writes `matched.tsv` separately
from the native selection. A repeated prompt in a reviewed batch uses
the request index and repeat number together. Ordinary groups still
require unique repeat numbers.

### Matched Session screens

Greedy, equal prompt IDs, equal caps and equal actual output counts in
each pair. Values are SpecFerry / Session. Ratios are SpecFerry time
divided by Session time and Session Decode divided by SpecFerry Decode.
These are descriptive system comparisons. At least one side ran once.
The first four answers reached the cap and differed in content. The 12B
W4 pair matched all 16 IDs. The last two rows matched IDs through EOS and
have only two Decode intervals.

| Model, decoder pair | Input → output | TTFT s | Wall s | Decode tok/s | TTFT / wall / Decode gap |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B W6 / W6 | 193 → 64 | 12.266 / 0.150 | 16.512 / 0.698 | 14.84 / 114.94 | 81.86× / 23.66× / 7.75× |
| Qwen3.5-9B W4 / W4 | 896 → 128 | 87.315 / 1.922 | 137.103 / 6.521 | 2.55 / 27.61 | 45.43× / 21.02× / 10.83× |
| Gemma4-E4B W4 / W4 | 896 → 128 | 19.452 / 1.369 | 73.865 / 4.118 | 2.33 / 46.20 | 14.21× / 17.94× / 19.79× |
| Gemma4-12B W6 / W4 | 896 → 64 | 41.882 / 2.442 | 92.511 / 4.539 | 1.24 / 30.05 | 17.15× / 20.38× / 24.15× |
| Gemma4-12B W4 / W4 | 896 → 16 | 34.064 / 2.445 | 54.675 / 2.945 | 0.728 / 30.00 | 13.93× / 18.57× / 41.22× |
| Qwen3.5-9B W4 / W4 | 1920 → 3 | 186.297 / 4.060 | 187.086 / 4.133 | 2.53 / 27.32 | 45.89× / 45.27× / 10.79× |
| Gemma4-E4B W4 / W4 | 1920 → 3 | 1192.796 / 2.906 | 1194.068 / 2.949 | 1.57 / 46.58 | 410.41× / 404.87× / 29.61× |

0.8B used one card on each side. Other SpecFerry paths used four cards,
against one for E4B and two for 9B and 12B. See the [package and head
differences](../models/model-portfolio.md#coverage). Session KV internals are
opaque. For 9B and E4B use `D/sess-n4-matched` and `D/sess-e4-matched`
at 896/128. The ledger separately retains their 1024-output runs. E4B
uses C1024 M128 at 896 and C2048 M1 at 1920. Its jump in TTFT gap cannot
be attributed to input length alone.

**12B W6 at C1024.** The table pairs `D/u6-report` with the released
`G/sess-u4-expanded-896-64-r1` W4 Session run at C2048. For both G
comparisons use the deployed Session manifest. The legacy screen export
assumed C1024 for local 12B packages. The earlier Session
observation (2.435 s TTFT, 4.551 s total, 29.78 tok/s) remains historical.
Do not pool the two runs.

**12B W4 at C2048.** `D/u4-report` and `G/sess-u4-expanded-896-16-r1`
used the same prompt, cap, stop and output IDs. The 41.22× gap uses all
15 post-first intervals. The first of these alone took 5.495 s on
SpecFerry. Even dropping it hypothetically leaves 14 intervals in
15.115 s (0.926 tok/s). The transition cannot explain the full gap.
The comparison includes different card counts and backend-specific
precision policies. It does not isolate a single kernel.

**Session length screens.** At 896 input and 1024 actual output, W6 0.8B
took 0.448 s TTFT and 9.807 s wall (109.30 tok/s Decode). W4 12B took
2.436 s and 37.074 s (29.53 tok/s). Both reached the cap. For 0.8B
C2048 denotes the runner's exercised limit on the existing package.
The 12B deployment has a C2048 manifest. The earlier 12B C1024 controls
`J/sess-u4-boundary-896-{16,128}` also reached both caps (2.472/2.436 s
TTFT, 29.49/29.84 tok/s). Each answer matched its C2048 counterpart.
In particular 896 + 128 used the entire admitted C1024 capacity.

At 896, six earlier runs exceeded **actual** 60 s post-first time after passing
the admission estimate. Qwen3.5-9B W8 took 60.19 s, Qwen4 C2048 W4/W6/W8
66.95/71.48/74.21 s, 14B W4 75.05 s and 12B W6 C2048 78.83 s.
E later admitted E4B W8 at 896/128 on a 46.72 s forecast. The two schedules
took 60.36 and 60.30 s after the first token. Both completed within their
process budgets. Keep those observations and pause repeats. The ledger selects the faster
fitting C1024 runs for Qwen4 W6 and 12B W6.

## Workload

The [nine prompts](../../../tests/fixtures/rk1828/lengths.json) and their
[exact IDs](../../../tests/fixtures/rk1828/lengths.ids) cover two factual lookups
(meeting and parcel) and a short email. For each input length, use the rows
in that order. Preserve the fact and question, extend the intervening passage
with more real text and disable thinking in the shared template. These are
controlled workloads for measuring length effects. They do not measure
general model quality.

C512 means 512 input positions in the compiled attention graphs. Use 64,
192 and 384 input tokens, greedy generation and a limit of 128 predictions.
Each run starts without conversation history. Count the first end-of-sequence
(EOS) ID, either 248046 or 248044, then stop. The last prediction occupies
no input slot until it is fed back. A full 512-token prompt can therefore
produce one prediction in SpecFerry. Keep that boundary check and a subsequent
short reset probe outside the main table.

The fixed IDs decode to the same prompt in both tokenizers. Qwen4's native
segmentation and template give different lengths. Compare each board with
its own BF16 reference on the **same IDs**. Do not treat native template
throughput or the two models' answer lengths as interchangeable. The Qwen4
checkpoint is the community-pruned 9B-A3B [revision](../../../tools/deploy/export/rk1828/qwen4/layout.py).

## Measurements

Time to first token (TTFT) includes the first selection. Use the median TTFT
and pool counts and durations within each row. For N returned IDs the output
rate uses N / wall, and Decode uses (N − 1) / (wall − TTFT). Both rates are
in tok/s. Wall is the sum of generation times in seconds. Exclude model setup,
per-request resets, snapshots and profiling runs. Do not compare output rate
without the answer lengths.

| Model and runtime | Input | Requests | Output IDs | EOS | TTFT s | Wall s | Output | Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5 W6A16 packed | 64 | 6 | 198 | 6 | 4.071 | 37.379 | 5.30 | 14.85 |
| Qwen3.5 W6A16 packed | 192 | 6 | 118 | 6 | 12.192 | 80.727 | 1.46 | 14.87 |
| Qwen3.5 W6A16 packed | 384 | 6 | 116 | 6 | 24.387 | 153.722 | 0.75 | 14.84 |
| Qwen3.5 W6A16 Session | 64 | 3 | 96 | 3 | 0.0663 | 1.000 | 96.00 | 116.12 |
| Qwen3.5 W6A16 Session | 192 | 3 | 69 | 3 | 0.1290 | 0.959 | 71.93 | 115.36 |
| Qwen3.5 W6A16 Session | 384 | 3 | 58 | 3 | 0.1935 | 1.060 | 54.70 | 114.91 |
| Qwen4 W8A16 paired | 64 | 3 | 76 | 3 | 3.445 | 39.575 | 1.92 | 2.50 |
| Qwen4 W8A16 paired | 192 | 3 | 85 | 3 | 9.146 | 60.073 | 1.41 | 2.51 |
| Qwen4 W8A16 paired | 384 | 3 | 86 | 3 | 17.789 | 86.529 | 0.99 | 2.51 |

Each input length has three distinct tasks. The packed rows pool two passes.
The four-card sweep has one observation per task. Reset medians were
0.113–0.115 s on one card and 0.361–0.369 s on four. A fresh four-card
process needed 160.4 s of preparation for this sweep. Long-lived callers
must still pay the reset cost between independent requests.

**Matched single-card comparison.** Both Qwen3.5 paths use group-32 W6A16
and the same embedding table. The packed path runs the 24-layer decoder on
one core and the vocabulary head on eight. The vendor Session uses eight
cores with M128/M1 graphs. Its TTFT was shorter by factors of 61.4, 94.5
and 126.0 at the three lengths. The medians closely follow one, two and
three 128-token blocks. This pattern is consistent with chunked Prefill,
though the internal schedule is opaque. Decode was 7.74–7.82× faster.
Neither comparison isolates fusion, core count or quantization.

**Interpretation.** At fixed C512, increasing the input from 64 to 384 added
20.32 s to packed TTFT and 14.34 s to paired TTFT. Decode remained within
0.05 tok/s per model. Qwen4 pipelines successive input positions across
20 stages, while Qwen3.5 runs a serial M1 graph. This comparison confounds
architecture, precision, graph layout and card count. The historical 1.149 s
Qwen3.5 result used [mixed widths at C128](qwen35-performance.md).
It cannot stand in for a measured mixed-width C512 result.

**Output checks.** Against the corresponding BF16 run, Qwen3.5 matched
5/9 complete responses on each path and Qwen4 matched 6/9. The Session
and packed path agreed on 7/9, with differences in the 64- and 192-token
email tasks. Both models returned the requested
meeting information and blue locker in all six lookup trials. In two longer
parcel answers the smaller model attached unrelated location details from
the background. BF16 also mixed in location details. Some emails exceeded
the two-sentence instruction. Natural stopping alone does not establish
answer quality or numerical equivalence.

## Three-model Prefill pilot

**2026-12-17, RKNN3 1.2.0.** Test the [Gemma4-E4B schedule](../experiments/gemma-prefill.md)
with an actual nonempty prefix. Context capacity C counts available positions.
Graph width M counts query rows processed by a call. Increasing C can raise
workspace and history transfer costs even when M stays fixed.

Use the meeting lookup above with real intervening text, the fact at the
start and the question at the end. Use the same token IDs within each
model. Both Qwen checkpoints share IDs. Gemma uses its own template and
tokenizer. Each length is an independent greedy request, with at most
16 predictions. The background is adjusted to reach the exact length.
The answer should contain Friday, 3 PM and room 204. The prompt lengths
128, 256 and 384 fill one, two and three M128 blocks. Test 385, 386 and
496 as partial fourth blocks. At 496/16 the Session still has space to
reserve every prediction. This is a single-task timing probe.

- **Gemma4-E4B, W4A16.** Four RK1828 cards. Keep the previous layer and
  core assignment. Use a packed M1 bank and selective M128 at C512, with
  separate reader ports from layer 24. Packager validation must account
  for both port layouts within one bank. The 90 resident graphs budget
  at most 2859 MiB per card including reserve and 395 MiB per core. The
  corresponding C128 M48 selective budgets were 2216 and 220 MiB. Both C
  and M changed. The planned increase cannot be attributed to C alone.
  Use the existing single-card W4A16 C16384 native Session.
- **Qwen3.5-9B, W4A16.** Four cards. Rebuild only the eight attention
  graphs and rotary table at C512. Retain the other 52 graphs, including
  24 pairs around FP32 host recurrence. Use the four-stage M1 Prefill
  pipeline with a four-thread Decode update. Budget 1942 MiB per card
  including reserve. Use the existing two-stage W4A16 C57344 Session.
- **Qwen3.5-0.8B, W6A16.** One card, C512 on both paths. Use the packed
  M1 control and existing Session. The [mixed-width C128 result](qwen35-performance.md#repeatability)
  still needs a layer 21 repeatability check and a nonzero-prefix path.
  None of the Session packages were recompiled.

### Full generation at C512 on SpecFerry

TTFT in seconds, **SpecFerry / Session**. Session capacities are listed
above. Use the same input and output limit per pair. Card counts, conversion
and execution paths differ. Treat this as a system comparison.

| Model | 128 | 256 | 384 | 385 | 386 | 496 |
|---|---:|---:|---:|---:|---:|---:|
| Gemma4-E4B | 3.317 / 0.181 | 5.309 / 0.364 | 7.275 / 0.549 | 9.051 / 0.568 | 9.094 / 0.715 | 9.242 / 0.729 |
| Qwen3.5-9B | 9.532 / 0.275 | 18.740 / 0.541 | 27.849 / 0.806 | 27.632 / 0.843 | 27.548 / 1.056 | 35.781 / 1.072 |
| Qwen3.5-0.8B | 8.148 / 0.068 | 16.301 / 0.130 | 24.379 / 0.193 | 24.404 / 0.203 | 24.483 / 0.254 | 31.504 / 0.257 |

At 384 input tokens, the table reports each metric in the same order.
Output is N / wall. Decode is (N − 1) / (wall − TTFT). Both use tok/s.

| Model | Output count | TTFT gap | Generation wall (s) | Output | Decode |
|---|---:|---:|---:|---:|---:|
| Gemma4-E4B | 12 | 13.25× | 11.474 / 0.777 | 1.046 / 15.450 | 2.620 / 48.280 |
| Qwen3.5-9B | 12 | 34.56× | 31.004 / 1.199 | 0.387 / 10.007 | 3.485 / 27.970 |
| Qwen3.5-0.8B | 13 | 126.08× | 25.183 / 0.298 | 0.516 / 43.654 | 14.930 / 114.908 |

All three models returned the correct day, time and room. Gemma and
0.8B matched the corresponding Session IDs through EOS at all six
lengths. At 256, 384 and 496 the 9B pipeline answered “Friday at 3 PM
in Room 204” and Session answered “Friday, 3 PM, Room 204”. The first
difference was token two. The other three lengths matched exactly.
Gemma uses two passes in opposite orders. The 9B pipeline repeats
384 twice and runs other lengths once. The larger native packages use
three passes after a separate warm-up. The 0.8B control uses a single
SpecFerry pass and one native process per length. Use the independent
Session confirmation after deployment traffic stopped. The initial
sweep had outliers during host staging. All timings exclude loading and
reset. The native 9B runner logged its existing plain-text rotary fallback.

Gemma and 9B SpecFerry setup took 123.79 and 95.02 s, with median
resets of 34.24 and 21.70 ms. Native setup took 21.56 and 31.75 s,
with median resets of 0.51 and 0.91 ms. The 0.8B runner reported a
114.46 ms SpecFerry reset and no separate native reset in a fresh process.
The 0.8B binaries do not expose a comparable setup split.

At 385 tokens both large native packages added about one Decode step
to the 384-token latency. At 386 both approached four full blocks.
This is consistent with a single-row path for the last token. The trace
does not identify internal kernels.

### Gemma block cost and state checks

A fixed-history diagnostic replay of 384 real IDs and one prescribed
continuation (45262) gave 105.84 s for M1 and 7.48 s for M128 through
the first prediction. This comparison includes in-memory state capture
and does not measure free generation. Both schedules predicted the
same two IDs. Uninstrumented M128 runs at 384 inputs took 7.269 and
7.280 s to first token.

- A fourth M128 block for just one additional token raised TTFT from
  7.275 to 9.051 s. Going from 385 to 496 added only 0.191 s. Extra
  valid rows have a lower marginal cost once a block has started.
- At 384 inputs, the first Decode step took 1.268 s, including history
  initialization. The next ten averaged 0.293 s each. A rough TTFT
  estimate for switching to M1 at a short tail is 1.268 s plus 0.293 s
  for each additional row. Against a 1.777 s block, try one, two and
  three rows first. For a complete answer the history transfer would
  occur anyway. If only steady steps are additional, six cost about
  1.76 s. These are screening estimates. Head selection, transfer
  and the unusual first step need a timed control.
- Summing FP16 spans in the [history writer](../../../framework/devices/rk1828/rust/models/text/rows.rs)
  gives 252 MiB for the first block, 70 MiB per additional full block
  and 195.78 MiB to initialize M1. Each steady M1 update writes 0.383 MiB.
  The earlier C128 M48 selective run needed 59.5 and 48.78 MiB for the
  two initializations. These are host write sizes, not measured PCIe
  traffic or a breakdown of elapsed time. Fixed capacity can inflate
  the cost of a short prompt.
- Relative to M1 at 384, the last Prefill hidden tensor had relative L2
  error 0.752% (peak absolute error 5.0), all live KV 0.900% (peak 1.233)
  and the first Decode hidden row 0.341% (peak 0.03125). The three
  last-layer block errors were 0.439%, 1.168% and 0.468%. For this input
  the largest deviation occurred inside the middle block. Position 186
  (zero-based, “the”) had 10.75% relative error at layer 41 and accounted
  for 57.8% of total squared error. It reached 19.43% at layer 22.
  Removing only this row from the statistic would give 0.489% at layer
  41. All reported results retain it. The sampled boundary positions
  127, 128, 255 and 256 stayed below 1.15% at layer 41. More inputs are
  needed to separate content, absolute position and kernel effects.

### Qwen3.5-9B first recurrent layer

Replay 384 meeting embeddings on card one with the actual layer 0 W4A16
projection on core 4 and output graph on core 3. The same single CPU
thread advances FP32 convolution and recurrent state in order in each
case. Do not reset between chunks. Include conversion, port IO, graph
completion and state updates. Exclude setup, embedding lookup, request
reset and snapshots. After one warm pass, rotate the order of three
passes. Each column reports its own median in milliseconds.

| Rows | Projection | CPU update and conversion | Output and FFN | Full layer (range) |
|---:|---:|---:|---:|---:|
| 1 | 769.7 | 571.3 | 1318.4 | 2647.0 (2631–2699) |
| 64 | 100.3 | 276.0 | 144.6 | 520.9 (508–534) |
| 128 | 104.0 | 259.3 | 136.5 | 500.1 (496–513) |

All hidden rows and both final states matched M1 bitwise, including
repeats. M64 and M128 gave 5.08× and 5.29× layer speedups. Their timing
ranges overlap. The CPU section now takes about 52% of M128. It executes
the same sequence of updates. The timing includes host conversion and does
not isolate why the update time changed. The probe uses one layer with no
pipeline contention. It does not establish a model-wide speedup.

### Offline checks

For Gemma4-E4B, M64 and M128 causal execution on the 384-token input
matched complete-prefix FP32 hidden states within 6.55e-7 relative L2 at
layers 0, 1, 5, 22, 23, 24, 29 and 41. Packing preserved the FP32
result bitwise. Representative C512 W4A16 builds succeeded at M256,
including the two reader types. For layer 29, the separate-port budget
grew from 165.15 MiB at M64 to 170.18 at M128 and 180.25 at M256.
Compilation does not predict the best width.

For Qwen3.5-9B, layer 3 C512 M128 compiled with nine ports and with
three grouped ports. Grouping cut planned IO from 10.53 to 5.66 MiB
and total graph budget from 164.46 to 146.82 MiB. FP32 outputs matched.
The same check passed at M64. This is a compiler result, not a timing.
For 384 positions, a balanced four-stage pipeline transferring whole
chunks would have ideal utilization of 3 / (3 + 3) = 50% at M128,
or 6 / (6 + 3) = 67% at M64. This estimate assumes identical stages
and no transfer cost. Measure both widths before choosing a pipeline.

For Qwen3.5-0.8B, replay the first-layer four-tap convolution history at
15 positions with real nonempty prefixes. The ordinary update matched the
recorded windows exactly. Inserting one zero projection before the next
real row moved the window by one position, with 78.3% median relative L2
error in the window itself. This is a counterfactual, not a measured
model error. Masking attention alone cannot prevent padded rows from
changing recurrent history. Skip the padded updates or retain the last
valid state. Removing the entire explicit decoder upload interval from
the existing C512 packed traces would give at most 1.028× speedup if
graph cost stayed constant.

### Reading the native compiler evidence

This pilot reuses the existing packages. The most direct route to a
new **local** Session control is a different bucket policy on
[Qwen3.5-0.8B](qwen.md). Local W4, W6 and W8 builds already
exist. The vendor packages on the two larger models demonstrate runtime
support but do not establish a reproducing local converter.

Among the remaining conversion candidates and optional controls, separate
converter feasibility from suitability for answer comparisons.

| Candidate | What the evidence supports | First unresolved question |
|---|---|---|
| [Gemma4-14B-A4B](../models/model-portfolio.md#larger-gemma-checkpoints) | W4 failed with both KV policies. W6 and W8 matched BF16 retrieval. No verified Session. | Which compiled decoder operations cause drift on identical layer inputs? |
| [Qwen4-9B-A3B](../experiments/qwen4-decode-investigation-results.md#official-llm-session) | A real four-layer feature fragment compiled. The model has unresolved single-row failures and a separate repeated two-layer device hold. | Resolve offline discrepancies and preserve the hold. A successful fragment does not qualify full generation. |

The Firefly 12B C40960 package has a per-core admission issue. The
[local C1024 Session](../models/model-portfolio.md#gemma4-12b-local-session)
passed on two cards. Qwen3.5-27B remains outside the study.

### Independent six-length repeat

2026-12-17. Reused the pilot IDs, graph packages, placement, precision,
output cap and repetition counts above. Transfers were running on the
host, so retain the original quiet control. All twelve supervised workloads
passed and released their devices. TTFT in seconds, SpecFerry / Session.

| Model | 128 | 256 | 384 | 385 | 386 | 496 |
|---|---:|---:|---:|---:|---:|---:|
| Gemma4-E4B | 3.343 / 0.180 | 5.347 / 0.362 | 7.315 / 0.545 | 9.086 / 0.567 | 9.082 / 0.717 | 9.295 / 0.729 |
| Qwen3.5-9B | 9.397 / 0.274 | 18.464 / 0.543 | 27.790 / 0.807 | 27.268 / 0.843 | 27.702 / 1.056 | 36.099 / 1.075 |
| Qwen3.5-0.8B | 8.038 / 0.067 | 16.098 / 0.130 | 24.158 / 0.194 | 24.222 / 0.202 | 24.389 / 0.254 | 31.223 / 0.257 |

384 inputs, medians per metric. Output and post-first Decode in tok/s.

| Model | Outputs | Wall (s) | Output | Decode | Reset (ms) |
|---|---:|---:|---:|---:|---:|
| Gemma4-E4B | 12 | 11.564 / 0.772 | 1.038 / 15.545 | 2.589 / 48.726 | 34.35 / 0.37 |
| Qwen3.5-9B | 12 | 30.927 / 1.199 | 0.388 / 10.007 | 3.507 / 28.077 | 22.49 / 0.78 |
| Qwen3.5-0.8B | 13 | 24.958 / 0.297 | 0.521 / 43.784 | 15.011 / 116.400 | 112.02 / new process |

Gemma and 9B setup took 127.60 / 19.69 and 92.01 / 28.77 s.
All answer facts and the same three wording differences reproduced. E4B
forced-history final hidden and KV relative L2 were 0.00752 and 0.00900.
The isolated Qwen3.5-9B first layer took 2399.34, 493.95 and 477.87 ms
at M1, M64 and M128 respectively with bitwise equal outputs and states.
See `gemma12-context-1812/evidence/metrics.json`, `evidence/recheck`
and `results/` in the archive below.

### Resident Prefill and short tails

2026-12-18. Both dense Gemma models used four cards with all layers
resident at M128 and M1. The W4A16 C512 runners used identical meeting
IDs, greedy decoding and a 16-token cap. Run the full 128-row blocks
once each. For the final one or two input tokens, either pad a fourth
block or switch to M1 immediately. Both schedules refresh M1 history
exactly once. This cost occurs on the first Decode step for padding
and during Prefill for an M1 tail.

| Model | In/out | Tail | TTFT s | Wall s | Output tok/s | Decode tok/s | First Decode s | Remaining tok/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12B | 384/16 | None | 10.915 | 23.151 | 0.691 | 1.226 | 2.530 | 1.442 |
| 12B | 385/16 | Padded | 14.332 | 26.554 | 0.603 | 1.227 | 2.536 | 1.447 |
| 12B | 385/16 | M1 | 13.421 | 23.807 | 0.672 | 1.444 | 0.690 | 1.444 |
| 12B | 386/16 | Padded | 14.336 | 26.563 | 0.602 | 1.228 | 2.535 | 1.446 |
| 12B | 386/16 | M1 | 14.117 | 24.510 | 0.653 | 1.443 | 0.694 | 1.442 |
| E4B | 384/12 | None | 7.267 | 11.522 | 1.042 | 2.604 | 1.297 | 3.416 |
| E4B | 385/12 | Padded | 9.024 | 13.251 | 0.906 | 2.602 | 1.297 | 3.420 |
| E4B | 385/12 | M1 | 8.537 | 11.800 | 1.017 | 3.402 | 0.296 | 3.401 |
| E4B | 386/12 | Padded | 9.056 | 13.306 | 0.902 | 2.588 | 1.301 | 3.392 |
| E4B | 386/12 | M1 | 8.809 | 12.033 | 0.997 | 3.411 | 0.296 | 3.411 |

Medians per metric over three repetitions with alternating schedule order.
E4B also ran the M1-tail setting on the aligned 384-token prompt. It chose
the same work and measured 7.268/11.504 s TTFT/wall. Setup took 201.13 s
for 12B and 130.38 s for E4B. Reset took 41–70 and 17–39 ms respectively.
The 12B placement used [eight vocabulary slices](../models/model-portfolio.md#resident-gemma4-12b-generation).
E4B used the original 90 graph bindings, with 394.23 MiB peak core cost.

The M1 tail reduced wall time by 10.3% and 7.7% on 12B and by 11.0%
and 9.6% on E4B. The first Decode step became shorter, but the remaining
Decode rate barely changed. At 386 inputs, TTFT improved just 0.22–0.25 s.
For E4B the earlier one-card C16384 Session took 0.795 and 0.942 s for
the complete 385/386 requests. The M1-tail paths still took 14.8× and
12.8× as long. These are deployment comparisons.

12B matched all 16 capped M1 IDs, and E4B matched all 12 Session IDs
through EOS. On a fixed 385-token prompt plus forced ID 100 (12B) or
45262 (E4B), the padded and M1 tails also agreed on both predictions.
Compare **only the changed rows** to avoid averaging over the common
384-token prefix. Relative L2 errors against padding were as follows.

| Model | Last input, final hidden / KV | Forced step, final hidden / KV |
| --- | ---: | ---: |
| 12B | 0.223% / 0.289% | 0.343% / 0.504% |
| E4B | 0.397% / 0.225% | 0.294% / 0.290% |

The [common planner](../../../framework/devices/rk1828/rust/runtime/prefill.rs)
uses the absolute position of the first M1 row. The `--m1-tail 2` option
to `specferry_rk1828_gemma_generate` runs the paired comparison. Supply
one space-separated prompt per line via `--requests FILE`. In the length
reporter select `--arm wide:0` or `--arm tail:2`. The reporter pools times
and counts. The table uses per-request medians from the raw logs.

For E4B C512, use `gemma_rows` and `gemma_bank` with `--capacity 512` and
`--rows 1 --packed` or `--rows 128 --packed-producers`. Supply
`--base C128 --rotary TABLES` to the M1 packager, then `--paired-m1 M1`
to the M128 packager. The resulting M1 directory serves as both base
and narrow bank. Only the legacy pilot needs `--shared-readers READERS`
because its descriptor labels the entire wide bank packed. Evidence
is under `gemma12-context-1812/resident-1435/results/{tails,g4}` and
`evidence/{tail,e4b}-audit/{errors,last-two-rows}.json` in the archive below.

### Precision and tail coverage

December 18–19, 2026. Four RK1828 cards, C512, three warm requests per
schedule. E4B uses separate M128 and M1 graphs. The 12B comparison uses
the shared graph with two shapes and active-range synchronization. For
385 and 386 inputs, the last one or two rows replace a padded fourth M128
call. Each cell shows median seconds for padding → M1. The output cap
was 16. E4B generated 12 tokens and 12B generated 16.

| Model | 385 wall | 386 wall | 385 first Decode step | 386 first Decode step |
|---|---:|---:|---:|---:|
| Gemma4-E4B W6 | 16.033 → 13.807 | 16.036 → 14.143 | 1.316 → 0.334 | 1.319 → 0.333 |
| Gemma4-E4B W8 | 15.537 → 13.458 | 15.584 → 13.777 | 1.319 → 0.340 | 1.322 → 0.338 |
| Gemma4-12B W4 | 22.680 → 19.774 | 22.731 → 20.268 | 1.727 → 0.476 | 1.714 → 0.473 |
| Gemma4-12B W6 | 32.397 → 27.475 | 32.373 → 28.029 | 1.814 → 0.577 | 1.802 → 0.573 |
| Gemma4-12B W8 | 31.302 → 26.736 | 31.309 → 27.308 | 1.830 → 0.597 | 1.816 → 0.585 |

All output IDs matched between schedules and repeats. On 385 input tokens
plus a forced continuation, the 12B final hidden state and live KV had
zero relative L2 difference at both changed positions. For E4B, the
largest final hidden / KV differences over those positions were
0.194% / 0.299% at W6 and 0.286% / 0.316% at W8. Use the earlier W4
E4B result above. Keep the tail threshold at two for these paths.
The paired experiment measures the combined effect of avoiding padding
and moving the width transition into Prefill.

### E4B precision reversal and first M1 step

December 19, 2026. Four cards, C512, 385 inputs, 12 outputs to EOS
(cap 16). Both schedules ran with timing off, on, on, off. Within each
precision all eight sequences matched. Tracing changed median request
wall time by less than 0.4% in each arm. The table sums host intervals
over 42 layers per call and reports medians in ms. Graph calls include
completion waits. History writes include host packing and synchronization.

| Decoder | Subsequent M128 graph calls | Warm M1 graph calls | First M1 history write | Warm M1 history write | First M1 total | Warm M1 total |
|---|---:|---:|---:|---:|---:|---:|
| W6A16 | 1598.2 | 233.8 | 1000.3 | 17.8 | 1287.3 | 300.0 |
| W8A16 | 1458.7 | 240.9 | 996.6 | 17.9 | 1290.4 | 306.9 |

W8 graph time fell 8.7% at M128 but grew 3.1% at M1 relative to W6.
The M128 reports show 30% more weight bytes at W8, identical aggregate
internal storage and one task per layer. These observations cannot identify
the kernel or arithmetic precision. The first M1 history refresh explains
over 99% of the extra layer time at both precisions. It occurs during
Prefill with an M1 tail and during Decode with padding. The tail also
avoids one padded M128 call. Keep the one-second refresh in either budget.

See `.cache/rk1828/c512-check-1251/evidence/{report.txt,stats6.json,stats8.json}`
and `.cache/rk1828/c512-1019/evidence/compiler.json`. The earlier five-repeat
command failed argument validation before loading graphs. Its hold remains.

### Short retrieval and irregular rewrite

The 64-token meeting request capped output at 16. The 193-token email
rewrite capped output at 64. Use the rendered family IDs in the evidence
directory. Qwen4 uses the fixed Qwen3.5 IDs for comparison. The E4B and
12B runners pad the incomplete M128 block at these lengths. The 0.8B
runner uses one card. Other models use four cards. All rows use C512.
Qwen4 W4/W6 used four workers per card and ranged KV. W8 used the
combined schedule, so precision alone cannot explain the difference.

Each group gives actual output tokens, median TTFT and generation wall
time in seconds, then median output and post-first Decode rates in tok/s.
Three warm requests per cell. Generation excludes setup and reset.
Results are timing observations,
including the unreliable 14B W4 path with repeated text.

| Model | 64 N | TTFT | Wall | Output | Decode | 193 N | TTFT | Wall | Output | Decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B W4 | 12 | 3.812 | 4.512 | 2.660 | 15.782 | 64 | 11.498 | 15.480 | 4.134 | 15.823 |
| Qwen3.5-0.8B W6 | 12 | 4.067 | 4.814 | 2.493 | 14.735 | 64 | 12.266 | 16.512 | 3.876 | 14.838 |
| Qwen3.5-0.8B W8 | 12 | 4.884 | 5.766 | 2.081 | 12.414 | 64 | 14.710 | 19.791 | 3.234 | 12.378 |
| Qwen3.5-9B W4 | 12 | 5.041 | 8.208 | 1.462 | 3.431 | 64 | 14.120 | 32.375 | 1.977 | 3.451 |
| Qwen3.5-9B W6 | 12 | 5.935 | 9.832 | 1.220 | 2.841 | 64 | 16.808 | 39.185 | 1.633 | 2.816 |
| Qwen3.5-9B W8 | 12 | 6.154 | 10.227 | 1.173 | 2.711 | 64 | 17.462 | 40.720 | 1.572 | 2.709 |
| Qwen4-9B-A3B W4 | 13 | 4.241 | 9.800 | 1.327 | 2.176 | 64 | 11.715 | 41.090 | 1.558 | 2.140 |
| Qwen4-9B-A3B W6 | 13 | 4.359 | 10.262 | 1.267 | 2.033 | 64 | 11.887 | 42.815 | 1.495 | 2.034 |
| Qwen4-9B-A3B W8 | 13 | 2.927 | 7.356 | 1.767 | 2.724 | 64 | 7.918 | 31.109 | 2.057 | 2.717 |
| Gemma4-E4B W4 | 12 | 3.299 | 7.495 | 1.601 | 2.614 | 54 | 5.224 | 21.827 | 2.474 | 3.192 |
| Gemma4-E4B W6 | 12 | 3.405 | 8.048 | 1.491 | 2.378 | 60 | 6.045 | 26.647 | 2.252 | 2.864 |
| Gemma4-E4B W8 | 12 | 3.284 | 7.995 | 1.501 | 2.334 | 57 | 5.766 | 25.777 | 2.211 | 2.800 |
| Gemma4-12B W4 | 16 | 3.987 | 12.263 | 1.305 | 1.810 | 64 | 7.473 | 38.521 | 1.661 | 2.028 |
| Gemma4-12B W6 | 16 | 6.024 | 15.819 | 1.011 | 1.531 | 62 | 11.560 | 47.482 | 1.306 | 1.697 |
| Gemma4-12B W8 | 16 | 5.685 | 15.778 | 1.014 | 1.487 | 62 | 10.853 | 48.062 | 1.290 | 1.639 |
| Gemma4-14B-A4B W4 | 16 | 28.462 | 35.066 | 0.456 | 2.246 | 64 | 83.246 | 111.291 | 0.575 | 2.252 |
| Gemma4-14B-A4B W6 | 16 | 35.706 | 44.136 | 0.362 | 1.776 | 53 | 105.422 | 134.863 | 0.393 | 1.766 |
| Gemma4-14B-A4B W8 | 16 | 37.271 | 46.172 | 0.346 | 1.688 | 58 | 109.911 | 143.556 | 0.404 | 1.694 |

Additional 384-input controls at cap 16 used the same units.

| Model | N | TTFT | Wall | Output | Decode |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B W4 | 12 | 22.850 | 23.547 | 0.510 | 15.799 |
| Qwen3.5-0.8B W6 | 13 | 24.438 | 25.250 | 0.515 | 14.777 |
| Qwen3.5-0.8B W8 | 13 | 29.295 | 30.264 | 0.430 | 12.387 |
| Qwen4-9B-A3B W4 | 13 | 22.644 | 28.179 | 0.461 | 2.154 |
| Qwen4-9B-A3B W6 | 13 | 23.047 | 28.922 | 0.450 | 2.046 |
| Qwen4-9B-A3B W8 | 13 | 15.323 | 19.739 | 0.659 | 2.729 |
| Gemma4-14B-A4B W4 | 16 | 164.174 | 170.824 | 0.094 | 2.249 |

The December 19 C512 additions use `.cache/rk1828/c512-1019/results`
and `c512-check-1251/evidence/medians.tsv` under the same cache root.
For 0.8B use f4/f8 with matching recurrent layouts. Exclude s4, whose
18 recurrent pairs had different input and output layouts. At 193 inputs
f4 diverged at generated token 5 in one of three repeats. Its timing
is diagnostic. Retain W6 as the control. W8 used a separate two-core
decoder runner with host handoff to the head. The single-core plan
required 683 MiB against 639.5 MiB available and was never launched.

In the original 162 timed requests, Decode finished within 37.23 s and
all repeats matched within each configuration. The 60 s rule applies
only to Decode. Original Qwen4 W4/W6 short controls used C128.
See `.cache/rk1828/coverage-2304/` for rendered prompts, deployment
checks, commands, per-run logs and release evidence. The files
`evidence/medians.tsv` and `evidence/raw.json` include separate setup
and reset fields. Zero denotes an unreported phase where the runner
does not expose it. See `evidence/*-audit/last-two-rows.json` for state
errors. The matrix reuses matching historical 384-input controls.

### Packed decoder qualification and capacity

On December 20 the regular Qwen3.5-0.8B W8 runner reproduced the C512
two-core probe on all nine requests. The packed decoder hands the last
hidden row to the eight-core head through the host. IDs, last hidden row,
layer 23 KV, layer 22 recurrent state and logits matched bitwise across
the probe, the regular runner and resets. C512 values are medians of
three untraced generations. Brackets give the observed range. The C2048
entries are **single-run screens** with the same two-core layout.

| W / C | Input → actual output (cap) | TTFT s | Output tok/s | Decode tok/s |
|---|---|---:|---:|---:|
| W8 / 512 | 64 → 12 (16) | 4.871 [4.854–4.875] | 2.085 | 12.460 [12.422–12.462] |
| W8 / 512 | 193 → 64 (64) | 14.688 [14.677–14.705] | 3.239 | 12.421 [12.412–12.427] |
| W8 / 512 | 384 → 13 (16) | 29.194 [29.193–29.240] | 0.431 | 12.450 [12.436–12.495] |
| W6 / 2048 | 384 → 13 (16) | 40.089 | 0.314 | 9.125 |
| W8 / 2048 | 384 → 13 (16) | 40.274 | 0.313 | 9.187 |
| W6 / 2048 | 513 → 4 (16) | 53.593 | 0.074 | 9.128 |
| W8 / 2048 | 513 → 4 (16) | 53.769 | 0.074 | 9.149 |
| W6 / 2048 | 896 → 512 (512) | 93.705 | 3.428 | 9.181 |
| W8 / 2048 | 896 → 512 (512) | 94.024 | 3.428 | 9.238 |
| W6 / 2048 | 1025 → 4 (16) | 107.194 | 0.037 | 9.209 |
| W8 / 2048 | 1025 → 4 (16) | 107.567 | 0.037 | 9.033 |
| W6 / 2048 | 1920 → 4 (16) | 200.891 | 0.020 | 9.188 |
| W8 / 2048 | 1920 → 4 (16) | 201.663 | 0.020 | 9.125 |

At 384 inputs both precisions reproduced the short-context response.
W8 took 38% longer to first token and lost 26% of Decode throughput at
C2048. The historical W6 C512 control also changes core count and head
handoff. At 513, 1025 and 1920 inputs both returned BLUE and GREEN in
order and stopped at EOS. Keep the smaller capacity for fitting requests.

Both 896-input handover reports hit the 512-token cap. W6/W8 generation
wall was 149.36/149.34 s. Post-first Decode took 55.66/55.31 s against
43.98/44.34 s estimated by the 1.25× scheduling rule. Both stayed within
60 s. Neither reached EOS. At 1920 inputs, time to first token dominates
even with nearly constant Decode speed. These screens establish execution,
not long-answer quality or a repeatable speed difference.

**W4 C512 remains diagnostic at 193 inputs.** Force the first four
outputs (12675, 2015, 11, 353) and predict token five. Fresh logits for
31877 and 2688 were 17.203125 and 17.171875. After reset they were
17.203125 and 17.218750 twice. The winning margin flipped from +0.03125
to −0.015625. Natural generation with a five-token cap reproduced the
flip. At the fixed prefix the largest absolute differences were 0.0078125
in layer 22 state, 0.0581055/0.078125 in layer 23 K/V, 0.0115967 in
hidden output and 0.078125 in logits. The discrepancy already exists
upstream of selection. A single warmup token did not stabilize it.
This does not establish a stale-cache cause. Keep W6 and reopen W4
with a layer comparison on the same forced prefix.

Evidence under `.cache/rk1828/baseline-1220-1012` includes
`evidence/comparison.txt`, `results/f4-197`, `results/f4-5`,
`results/f4-prefix`, `results/s{6,8}-{crossing,far,report}`,
`evidence/limits.jsonl` and the input texts and
IDs in `evidence/long.jsonl`.

### Qwen4 paired workers on the original graphs

Qwen4-9B-A3B, C512, four cards, W6 head. Compare each December 19
four-worker control with five workers per card on the same decoder
graphs. The new schedule assigns two layers per worker, pairs device
row transfers, synchronizes only the active hidden range, prepares
attention inputs early, overlaps KV and per-layer embedding work, keeps
embedding history on device and uses four host recurrence threads.
This measures the bundle. It does not isolate worker count. Neither
compact KV outputs nor the nine W8 graph joins are present.

Three untraced generations per request. Times in seconds and rates in
tok/s are medians. Brackets show candidate ranges. The two retrieval
requests reached EOS at 13 of 16 and the rewrite reached its cap of 64.

| Bits | Input → output | TTFT old → paired | Wall old → paired | Paired output | Decode old → paired |
|---|---|---|---|---:|---|
| W4 | 64 → 13 | 4.241 → 3.386 [3.369–3.414] | 9.800 → 7.666 | 1.696 | 2.176 → 2.799 [2.795–2.804] |
| W4 | 384 → 13 | 22.644 → 17.625 [17.559–17.631] | 28.179 → 21.913 | 0.593 | 2.154 → 2.797 [2.797–2.803] |
| W4 | 193 → 64 | 11.715 → 9.151 [9.069–9.167] | 41.090 → 31.731 | 2.017 | 2.140 → 2.791 [2.790–2.808] |
| W6 | 64 → 13 | 4.359 → 3.436 [3.421–3.463] | 10.262 → 8.067 | 1.612 | 2.033 → 2.598 [2.591–2.599] |
| W6 | 384 → 13 | 23.047 → 17.809 [17.668–17.906] | 28.922 → 22.453 | 0.579 | 2.046 → 2.598 [2.584–2.601] |
| W6 | 193 → 64 | 11.887 → 9.248 [9.207–9.262] | 42.815 → 33.518 | 1.909 | 2.035 → 2.591 [2.590–2.600] |

At 384 inputs the schedule reduced TTFT by 22.2% / 22.7% and improved
Decode by 29.8% / 26.9% for W4 / W6. All 18 output sequences matched
the respective controls. A separate 39-input, two-output snapshot check
matched 704 common tensors bitwise per precision. Worker-specific hidden
boundaries differ and were excluded. Router IDs were not captured.
Evidence under `.cache/rk1828/baseline-1220-1012/evidence` includes
`qsummary.txt` (including wall and output ranges), `q4.exact` and
`q6.exact`. Retain four workers as a reproducible control.

**C2048 screen, W4.** Same five-worker schedule, larger attention caches
and rotary tables, one generation per prompt. Setup was 137.28 s, resets
1.36–1.38 s. All reached EOS within the 16-token cap. The meeting matched
the C512 IDs, and all three longer responses returned both codes in order.

| Input → output | TTFT s | Wall s | Output tok/s | Decode tok/s |
|---|---:|---:|---:|---:|
| 384 → 13 | 23.215 | 29.547 | 0.440 | 1.895 |
| 513 → 5 | 30.683 | 32.804 | 0.152 | 1.887 |
| 1025 → 4 | 60.570 | 62.163 | 0.064 | 1.883 |
| 1920 → 4 | 113.597 | 115.196 | 0.035 | 1.876 |

At 384 inputs the larger capacity added 31.7% TTFT and reduced Decode
by 32.2% relative to paired C512, erasing the schedule gain. By contrast,
within C2048 Decode fell only 1% between 384 and 1920 inputs. Compare
capacity-dependent attention work and buffer handling before attributing
the penalty to the live history length. Evidence in `results/q4l-window`.

**C1024 screen, W6.** Four cards with the original paired schedule, one
untraced run per input, cap 16. The 384 → 13 and 513 → 4 requests reached
EOS with TTFT 19.288 / 25.719 s, wall 24.602 / 27.050 s, output 0.528 /
0.148 tok/s and Decode 2.258 / 2.254 tok/s. Setup was 151.404 s and
resets 0.628 / 0.707 s. See `.cache/rk1828/queue-1220-1255/results/q4w-window`.

### Revised Qwen4 placement at C2048

On December 20 the four-card paired runner with five workers per card
matched all 1,024 snapshots and both selected IDs against its same-precision
control at each precision. Each process then served two independent greedy
requests with cap 16. Both reached EOS. These are single observations.

| Precision | Input → output | TTFT s | Wall s | Output tok/s | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| W6 | 384 → 13 | 29.384 | 36.123 | 0.360 | 1.781 |
| W6 | 513 → 4 | 38.906 | 40.617 | 0.098 | 1.753 |
| W8 | 384 → 13 | 29.365 | 36.355 | 0.358 | 1.717 |
| W8 | 513 → 5 | 39.115 | 41.458 | 0.121 | 1.707 |

Setup took 152.049 s at W6 and 164.877 s at W8. Resets took 1.34–1.39 s
each. Evidence in `.cache/rk1828/queue-1220-1255/` includes
`evidence/remap{6,8}.exact` and `results/remap{6,8}-window/`.
The subsequent independent batches used caps 128, 16 and 16 in one
process per precision. The two long retrievals reached EOS and the
896-input answer hit its cap. These C2048 runs each passed release.

| Precision | Input → output | TTFT s | Wall s | Output tok/s | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| W6 | 896 → 128 | 68.517 | 139.995 | 0.914 | 1.777 |
| W6 | 1025 → 4 | 77.870 | 79.559 | 0.050 | 1.776 |
| W6 | 1920 → 4 | 145.372 | 147.067 | 0.027 | 1.770 |
| W8 | 896 → 128 | 67.484 | 141.690 | 0.903 | 1.711 |
| W8 | 1025 → 4 | 78.130 | 79.879 | 0.050 | 1.715 |
| W8 | 1920 → 4 | 146.032 | 147.788 | 0.027 | 1.709 |

See `V/l6-merged` and `V/l8-merged`. At W6 the 896/128 IDs matched
C1024 (47.58 s TTFT, 104.69 s wall). Placement also changed.

### Long M1 controls and native Session

December 20. One untraced generation per deployment, identical 513 input
IDs within each family, cap 16, greedy, EOS after three tokens. The output
IDs matched within each family. Decode spans only **two** intervals. Use
these results to screen capacity and first-token cost. A steady-state
throughput claim needs longer output and repeated runs.

| Model | Path | Cards | C | TTFT s | Wall s | Output tok/s | Decode tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| Gemma4-E4B | W4 M1 | 4 | 2048 | 321.582 | 322.858 | 0.0093 | 1.567 |
| Gemma4-E4B | W6 M1 | 4 | 2048 | 337.977 | 339.326 | 0.0088 | 1.482 |
| Gemma4-E4B | W8 M1 | 4 | 2048 | 341.094 | 342.455 | 0.0088 | 1.470 |
| Gemma4-E4B | W4 Session | 1 | 16384 | 0.781 | 0.824 | 3.640 | 46.470 |
| Qwen3.5-9B | W4 M1 pipeline | 4 | 2048 | 51.052 | 51.850 | 0.058 | 2.506 |
| Qwen3.5-9B | W6 M1 pipeline | 4 | 2048 | 59.506 | 60.446 | 0.050 | 2.126 |
| Qwen3.5-9B | W8 M1 pipeline | 4 | 2048 | 60.451 | 61.398 | 0.049 | 2.111 |
| Qwen3.5-9B | W4 Session | 2 | 57344 | 1.137 | 1.215 | 2.469 | 25.719 |

Qwen3.5-9B W8 C2048 also passed a 64 → 6 seed (TTFT 8.871 s, wall
11.238 s, output 0.534 tok/s, Decode 2.113 tok/s). The seed checks
generation before crossing the old capacity boundary.

The E4B M1 run checks long-context execution. Keep the faster C512 M128
path for requests that fit. With 384 inputs and 12 outputs, W4 TTFT was
241.690 s on C2048 M1, 7.275 s on C512 M128 and 0.549 s on native Session.
The first comparison changes both capacity and width. The second still
shows a 13.25× system gap. See the [earlier matched pilot](#three-model-prefill-pilot).
Setup, resets, exact IDs and raw results are under
`.cache/rk1828/queue-1220-1255/evidence/summary.tsv` and its sibling
`../results/` directory. For W8 use `results/e8-window` and `results/n8-window`.
The W8 E4B process spent 86.707 s on setup and 263.792 s generating its first
384 → 12 response before the 513 → 3 request above.

### E4B near-capacity retrieval

December 21. Gemma4-E4B, four cards, C2048 M1, ranged KV, greedy,
1920 input IDs and a cap of 16. Each precision ran once, returned
`51481 64910 106` and stopped at EOS after three tokens. All three passed
the delayed release check. The requests supersede the time deferrals in
the original queue. The checkpoint tokenizer decoded all three as
“BLUE GREEN”, the two requested codes in order.

| Decoder | TTFT s | Wall s | Output tok/s | Decode tok/s |
|---|---:|---:|---:|---:|
| W4A16 | 1192.796 | 1194.068 | 0.002512 | 1.573 |
| W6A16 | 1255.176 | 1256.520 | 0.002388 | 1.489 |
| W8A16 | 1268.754 | 1270.131 | 0.002362 | 1.452 |

Only two Decode intervals followed the first token. These observations
establish execution at the capacity boundary. They do not establish a
steady-state rate or a precision ranking. Logs, metrics and release evidence
are under `.cache/rk1828/feature-1414/e4b-1920-1221/`.

### E4B cache and graph memory

Separate the compiled context ceiling C, live history length L and number
of new queries M. The [current exporter](../../../tools/deploy/export/rk1828/gemma4/rows.py)
uses C history slots for a shared reader and C − M for a producer. Masking
expired keys preserves semantics but leaves the ports sized for C.

**W4 M128 compiler reports, MiB.** Layers 24 and 29 read shared KV.
The first three numeric columns are alternative views of the same K and V.
The mask is separate. The last column applies the [deployment budget](../../../tools/deploy/export/rk1828/common/placement.py)
to the compiled graph. These are static figures, not measured peak allocations.

| Layer | C | Logical KV | Padded KV | KV port plan | Mask plan | Weights | Internal | Graph budget |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 local | 1024 | 2 | 16 | 32 | 4 | 49.89 | 44.81 | 170.03 |
| 24 local | 2048 | 4 | 32 | 64 | 8 | 49.89 | 88.81 | 286.03 |
| 29 global | 1024 | 4 | 32 | 64 | 4 | 55.67 | 84.94 | 280.19 |
| 29 global | 2048 | 8 | 64 | 128 | 8 | 55.67 | 168.94 | 500.20 |

At C2048 each layer-24 FP16 K or V changes from `[1,2,2048,256]` (2 MiB)
to NC1HWC2 `[1,1,2048,256,16]` (16 MiB). Channel padding explains 8×.
The reported `plan_size` is 32 MiB **per port**, another 2× whose cause
is unresolved. Independently, the admission rule charges the core total
(weights, internal storage and commands), twice all page-rounded port
plans, and 0.25 MiB. K and V therefore contribute 128 MiB of the 286 MiB
budget. Do not infer this many bytes transferred per call.

Under the current four-card split, layers 32–41 need eight local and two
global readers. Applying the two representative C2048 costs gives about
3289 MiB for M128 alone. Add 1425 MiB for the existing M1 placement and
768 MiB reserve to get **5482 MiB** on the final card. Even two local
readers on one core would need 572 MiB. This rules out simply adding the
second bank to that placement. A different layout or shared allocation
needs its own budget.

**Logical cache estimate.** The 42 layers have 20 local and four global
KV producers. The other 18 reuse their state. With two FP16 KV heads,
local and global producers need 2 and 4 KiB per position respectively.
For L live positions, retaining only the W512 local window costs
`40 × min(L, 512) + 16 × L` KiB across the model. At 2K, 16K and 32K this
is 52, 276 and 532 MiB versus 112, 896 and 1792 MiB with full local history.
This excludes in-flight rows, physical alignment, weights and workspace.
The 16K and 32K values are forecasts only.

Sources on fpga03 under `~/models/SpecFerry/work/baseline-1220/capacity/graph/`
are `g4-4-c{1024,2048}-m128-{24,29}/attention/tmp/model_report.html`.
The board retains `.cache/rk1828/baseline-1220-1012/evidence/costs-final`
and `.cache/rk1828/queue-1220-1255/scratch/long/e4/plan.json`.

### Gemma4 longer contexts

December 20, four cards, greedy, one untraced generation per row,
16-token cap. The 384-input control uses the archived meeting prompt.
Longer retrieval asks for BLUE and GREEN at opposite ends of a log.
Times are seconds, rates are tok/s. These are initial screens, pending
repeatability and fixed-history state checks.

| Model and capacity | Input → output | Tail | TTFT | Wall | Output | Decode | First Decode |
|---|---|---|---:|---:|---:|---:|---:|
| 12B W4 C2048 | 384 → 16 | Aligned | 16.451 | 37.108 | 0.431 | 0.726 | 5.530 |
| 12B W4 C2048 | 513 → 8 | Padded | 25.303 | 37.345 | 0.214 | 0.581 | 5.550 |
| 12B W4 C2048 | 513 → 8 | M1 | 26.498 | 34.041 | 0.235 | 0.928 | 1.083 |
| 12B W4 C2048 | 1025 → 8 | Padded | 43.010 | 54.986 | 0.145 | 0.585 | 5.509 |
| 12B W4 C2048 | 1025 → 8 | M1 | 44.133 | 51.714 | 0.155 | 0.923 | 1.089 |
| 12B W4 C2048 | 1920 → 8 | Aligned | 69.719 | 81.781 | 0.098 | 0.580 | 5.582 |
| 12B W6 C1024 | 384 → 16 | Aligned | 18.743 | 32.612 | 0.491 | 1.082 | 3.124 |
| 12B W6 C1024 | 513 → 8 | Padded | 30.275 | 38.009 | 0.210 | 0.905 | 3.099 |
| 12B W6 C1024 | 513 → 8 | M1 | 27.629 | 33.030 | 0.242 | 1.296 | 0.776 |
| 14B-A4B W6 C1024 | 384 → 16 | M1 | 269.389 | 280.159 | 0.057 | 1.393 | — |
| 14B-A4B W6 C1024 | 513 → 7 | M1 | 359.025 | 363.351 | 0.019 | 1.387 | — |

**12B W4.** All 48 paired M128/M1 layers and four head slices stayed resident.
Setup took 105.53 s, resets 0.07–0.26 s. The meeting output matched the
[C512 paired control](../models/model-portfolio.md#one-weight-allocation-for-two-widths)
through the cap. Increasing capacity raised TTFT from 11.044 to 16.451 s
and reduced Decode from 1.807 to 0.726 tok/s. The
[two-card W4 Session](../models/model-portfolio.md#gemma4-12b-local-session)
at C1024 reached 1.018 s and 31.829 tok/s on the same request. Those
are different capacities and placements. Use C512 for fitting requests.

All five longer runs returned the same eight IDs through EOS, including
both sides of the W1024 rollover. At 1025 inputs the M1 tail moved the
history refresh into Prefill. TTFT increased by 1.12 s while the first
Decode step fell by 4.42 s and the request finished 3.27 s earlier.
Do not extrapolate the post-first rate gain to steady-state Decode.
Evidence under `.cache/rk1828/baseline-1220-1012/results/u4-window`.

**12B W6.** Same resident layout at C1024. Setup took 127.15 s,
resets 0.035–0.129 s. All three generations reached EOS. The meeting
matched all 16 C512 IDs. At 513 inputs both paths returned the same
eight IDs including BLUE and GREEN. The M1 tail reduced wall time by
4.98 s (13.1%) in this screen. The C1024 boundary precludes testing the
W1024 rollover on this package. See `results/u6-window`.

**14B-A4B.** Only W6 C1024 adopts the 4800 MiB card ceiling previously
used at W8. Keep 512 MiB per core, 64 MiB of verified node headroom and
the full 768 MiB card reserve. All 30 M1 layers and four head slices
fit at 4266.19 MiB on the busiest card including reserve, 510.41 MiB
on the busiest core. The 64-input seed matched six control IDs. The
timed pair used 120.69 s setup. Both requests stopped at EOS. The meeting
matched all 16 IDs from [C512](../models/model-portfolio.md#larger-gemma-checkpoints).
TTFT rose from 207.977 s by 29.5% and Decode fell from 1.776 tok/s by
21.6%. The 513-input answer returned BLUE followed by GREEN. The longer
placement extends coverage, with a cost even on short requests. See
`results/m6-window` and `evidence/m6-window.admission` under the same run.

### C512 runner regression

2026-12-18. The regular four-card entry points now read the archived
C512 W4A16 packages as well as C128. On E4B the 384-token padded control
above reproduced the pilot (7.267 vs 7.275 s TTFT). For Qwen3.5-9B,
`specferry_rk1828_dense_generate PACKAGE FILE 16 1 --greedy --pipeline-delta --requests`
ran the existing four-stage M1 pipeline with four host recurrence workers.
All 12 output IDs including EOS matched the pilot at each length. The
384-token case retained its punctuation difference from Session.

| Qwen3.5-9B input | TTFT s | Wall s | Output tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 384 | 26.276 | 29.353 | 0.409 | 3.575 |
| 385 | 26.497 | 29.613 | 0.405 | 3.529 |
| 386 | 26.265 | 29.334 | 0.409 | 3.585 |

One pass per length, setup 93.39 s and reset 18–20 ms. Use this as a
regression check. The single pass cannot establish a speedup over the
pilot. The two-card C57344 Session took 1.199 s for 384/12 in the
quiet control. See `gemma12-context-1812/resident-1435/results/q9`.

To stage another C512 W4A16 deployment of this revision use
`qwen35_dense_package CONVERTED NEW --capacity 512 --base C128`.
Supply the eight new full-attention layers and C512 rotary table.
Preserve the verified C128 static graphs and original placement. Check
the combined plan, deployment and buffers before loading. The regressions
used the **original** pilot packages. Freshly assembled packages still
require validation.

### Pilot evidence and next comparison

The local root is `.cache/rk1828/portfolio-IXnbnS6P/`. Preserve the original
pilot binaries and separate the C512 deployments from the C128 packages.

- `context-pilot-1725` retains the inputs, per-run supervision,
  original Session sweep, C512 runners and deployments, full responses,
  forced states and per-position comparisons. The first packager check
  rejected the separate readers in a mixed bank. Validate layer by layer
  before staging. The same graphs passed the corrected metadata check.
- `context-reference-1738` retains the independent native confirmation
  and the width sweep on layer 0 with outputs and states. The vendor
  multi-card example is in `vendor/multi-README.md`. The 0.8B state test
  is under `.cache/rk1828/q35-rows-preflight-cm18K8M7/evidence/`.

The fixed-width reuse idea from llm.npu worked with a nonempty Gemma
prefix. The measured M1 tails cover only one and two extra tokens.
For recurrent layers, compare M64 and M128 including state
and pipeline drain. Treat the native step at the second extra input as an
observation, not a portable threshold.

## Bottleneck attribution

### Gemma width, capacity and placement

December 21, four cards, greedy generation. C is compiled context capacity
and M is the number of input rows per graph call. All three E4B W8 pairs
used identical prompt IDs, caps and output IDs on both deployments. Each
entry is one observation per schedule. D used C2048 M1. E used C1024 M128
with an M1 tail at 513. The runner and placement also changed.

| Actual input / output | D TTFT s | E TTFT s | TTFT ratio | Decode tok/s, D → E |
|---|---:|---:|---:|---:|
| 384 / 12 | 256.252 | 10.631 | 24.10× | 1.459 → 1.573 |
| 513 / 3 | 341.094 | 15.950 | 21.39× | 1.470 → 2.175 |
| 896 / 64 | 593.962 | 22.353 | 26.57× | 1.461 → 2.042 |

For 896/64, `D/e8-report` and `E/e8-bank-medium-r1` took 637.09 and
53.20 s from generation start to finish (11.98×). TTFT accounted for
97.9% of the 583.89 s saved. Adding one measured setup per request lowers
the estimated ratio to 3.38×. The 513 case has only two Decode intervals.
At 896/128 the new path reproduced the 64-ID prefix and took 22.26 s to
first token and 82.62 s total (2.10 tok/s Decode). No matched old 128-output
measurement is implied.

Two comparisons help separate these effects.

- At [fixed C512](../models/model-portfolio.md#e4b-higher-precision-prefill),
  E4B 384/12 TTFT improved 12.58× at W6 and 13.51× at W8. Decode dropped
  from 3.20 to 2.39 and 3.15 to 2.33 tok/s, respectively. Width and head
  placement changed together. These data cannot isolate the cost of idle
  resident graphs. A longer output can favor a different deployment.
- At fixed M1, 14B W6 TTFT rose 44.3–44.5% from C1024 to C2048 on
  384/16, 513/7 and 896/64 (`B/m6-window` versus `F/m6-window`). Each
  answer matched across capacities. At C1024, W8 took about 3% longer
  than W6 and the 896/64 answers differed. Capacity can affect the cost
  per call and the widths that fit. These observations cannot identify
  wasted attention work or the compiler's arithmetic path.

### E4B phase limits

Reaggregate the [C512 traces](#e4b-precision-reversal-and-first-m1-step)
for W8, 385/12 with an M1 tail. Sum intervals within each traced request
before taking medians. Use untraced phase medians as denominators.
Absolute phase perturbation stayed below 1% in the W6 and W8 controls.
Graph calls include waits. Handoff includes history, other inputs and
outputs. These host intervals do not resolve individual kernels.

| Phase | Graph | Handoff | Other | If graph time halves | If handoff disappears |
|---|---:|---:|---:|---:|---:|
| TTFT, 9.749 s | 47.4% | 49.7% | 2.9% | 1.31× | 1.99× |
| Post-first Decode, 3.754 s | 70.6% | 19.6% | 9.8% | 1.55× | 1.24× |

History alone contributed 28.0% of TTFT, including 0.995 s on the first
M1 step. With all other intervals fixed, even free graph calls would give
only 1.90× TTFT or 3.41× Decode speedup. These are phase-specific bounds
on this trace. They do not describe the 896/64 deployment. A further
twofold TTFT gain needs improvements to both execution and handoff.

### Which phase limits a complete answer?

Divide the sum of TTFTs by the sum of generation times for each row. The
last two columns are **estimates** for 384 inputs. Halve one measured phase,
keep the other fixed and return the same answers. These ratios exclude reset
and setup, as in the measurements above.

| Path | TTFT share at 64 | At 192 | At 384 | Halve TTFT | Halve post-first time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5 packed | 65.4% | 90.7% | 95.2% | 1.91× | 1.025× |
| Qwen3.5 Session | 19.9% | 40.4% | 54.9% | 1.38× | 1.29× |
| Qwen4 paired | 26.3% | 45.7% | 61.8% | 1.45× | 1.24× |

For this mix of short answers, prioritize Prefill on the packed path.
Qwen4 changes from Decode dominated at 64 inputs to TTFT dominated at 384.
Longer generated answers would move that crossover. The three tasks at
each length cannot establish a general threshold.

### Single-card packed decoder

Qwen3.5 ran identical nine-request series with timing off, on and off.
Generation totals were 135.842, 135.920 and 135.987 s. The middle series
differed from the average of the controls by +0.005%. All 216 IDs per
series and the five retained tensors for every request matched bitwise.
These counters time exclusive synchronous host regions, including SDK waits.

| Per position in ms | Positions | Embedding | Upload | Decoder call | Handoff | Head | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill including first selection | 1,920 | 1.708 | 1.687 | 60.108 | 0.001 | 0.019 | 63.527 |
| Decode | 207 | 1.570 | 1.640 | 60.094 | 0.002 | 4.070 | 67.383 |

The packed decoder occupied 94.62% of Prefill and 89.18% of Decode.
**Bound:** removing everything outside the synchronous decoder call would
leave about 60.1 ms per position, or at most 16.64 tok/s Decode with that
call cost unchanged. These measurements cannot separate DeltaNet, dense
projections and attention within the compiled graph. Compare fixed-history
component replays before targeting one operator. No further tuning was
applied on the basis of this profile.

### Four-card capacity cost

With the 96/16 dinner prompt and all 16 IDs held fixed, C512 took 396.83
and 398.51 ms per Decode step without tracing. The traced middle run took
398.33 ms (+0.165% relative to the controls), TTFT rose 1.79% and wall time
rose 0.895%. Compare with the archived C128 trace on the same schedule.
Both use host intervals, and the tracing builds differ. The uninstrumented
C128 [regression](#qualification) independently confirms the change in step time.

| Graph calls on the Decode path, ms/step | Archived C128 | C512 | Change |
| --- | ---: | ---: | ---: |
| Ten two-layer stages with full attention | 129.183 | 172.195 | +43.012 |
| Ten stages without full attention | 100.246 | 100.357 | +0.111 |
| Total | 229.429 | 272.552 | +43.123 |

The stage and position pairs had identical graph call counts. Over positions
96–110 the ten attention stages together added 41.19–48.13 ms on every step.
Each stage added 4.09–4.60 ms on average. The other ten stages changed by
−0.083 to +0.126 ms each. The effect spans all ten attention stages.

Qwen4 keeps C512 attention graphs fixed across the sweep. Capacity affects
Decode even at the **same occupied length**. The stage difference points to
full attention and its graph layout. It does not distinguish padded arithmetic
from graph-internal IO, workspace or compiler decisions. The
[layer 3 replay](#attention-capacity-and-layout) isolates that graph.

Of the traced 398.33 ms, 93 synchronous main-path graph calls took
272.55 ms (68.4%), visible read/write calls 87.32 ms (21.9%) and FP32
host DeltaNet updates 33.58 ms (8.4%). The rest includes dispatch and
scheduling. The caller waited only 0.003 ms at the PLE projection join.
Do not add the parallel prepare and commit spans to these totals. The
sum of main-stage intervals divided by their time union was 13.19 during
Prefill and 1.00 during Decode. The median stage time per input position in
Prefill was 42.03 ms for the ten stages with full attention and 26.47 ms for
the others. The five slowest stages all included attention. These host
intervals include synchronization. They overlap during Prefill and cannot
be added to predict TTFT or device utilization.

### Attention capacity and layout

Replay the layer 3 W8A16 attention core on card 3, core 0. Hold hidden
input and rotary position 96 fixed. Keep the first 32 or 96 real KV rows,
mask the rest and place the new row last. The shorter prefix is a masking
control. Each trial ran in forward and reverse order with a 96/32/96
sequence. Report median synchronous graph ms per step over groups of eight
calls, excluding setup, explicit IO and inspection. Each variant has 224
calls at 96 and 112 at 32. The attention output and new K and V matched
bitwise at each prefix across all 60 observations. Full outputs also
preserved all occupied history.

| Trial | Capacity and binding | 32 live | 96 live |
| --- | --- | ---: | ---: |
| Capacity | C128 | 2.740 | 2.745 |
| Capacity | C256 | 4.145 | 4.240 |
| Capacity | C512 | 7.008 | 7.039 |
| Capacity | C512 with 16 tightly packed channels | 11.549 | 11.514 |
| Dense input | C512 original / flat 2D | 7.006 / 11.414 | 7.014 / 11.380 |
| Output | C128 full / current row | 2.763 / 2.451 | 2.790 / 2.463 |
| Output | C512 full / current row | 7.009 / 5.635 | 7.018 / 5.643 |

The 4.29 ms difference at 96 live rows predicts 42.9 ms over ten similar
layers, close to the observed 43.0 ms stage difference. Changing live
length at fixed capacity had little effect. Both compact representations
reduced the pair of K/V input buffers from 8,372,224 to 1,046,528 bytes.
Both added reshapes and ran slower. The converter emitted `exSDPAttention`
in all inspected variants. The source mask alone cannot establish how much
arithmetic or memory traffic the device skips.

Returning only the new K/V row saves 1.375 ms per C512 graph, leaving
3.18 ms of the C512 versus C128 difference. The existing ranged transfer
already reads only the new row. This test changes the graph outputs
themselves. Ten equal savings would remove about 13.75 ms from a 398 ms
Decode step before changes to host binding or synchronization. This is a
projection, pending a real continuation with the new output bindings.

## Qualification

RKNN3 1.2.0, RK3588 CPU affinity 4–7, stock 8 MiB CMA, one supervised
board process at a time. After the storage migration and reboot, all four
cards passed separate cold and warm W8 replay and delayed release. The
previous four-card control then passed three 96/16 requests. This covers the
paired W8 schedule on the qualified boot. The original incident records and
[device holds](../deployment/inference-roadmap.md#before-any-future-board-work)
remain in force, including the two-layer Qwen4 Session and repeated wide
Qwen3.5 Prefill. Do not reuse an archived supervisor on another boot.

| Control | Observation |
| --- | --- |
| Qwen3.5 W6A16 C128, 96/16 | Original packed M1 and single-row embedding plus direct head both reproduced all 16 IDs, final hidden, logits, L22 recurrent state and L23 KV bitwise against the archive. |
| Qwen4 W8A16 C128, 96/16 | Three old and three refactored runs produced the same IDs. Median TTFT 4.802 → 4.720 s, Decode 2.818 → 2.823 tok/s. The ranges overlap. |
| Qwen4 W8A16, 39/2 | The C128 refactor matched all 1,024 snapshot files. C512 matched all observed worker hidden rows, convolution and recurrent states, PLE history, valid KV and logits bitwise. Unused mask positions were checked at their own capacities. |
| Qwen4 W8A16 C512, 512/1 | 23.779 s to first token, stopped at capacity. The repeated 64-token meeting request then returned exactly the original 13 IDs. |

On the 96/16 control Qwen3.5 also matched across C128 and C512 on the
observed logits, hidden state, L22 recurrence and all 111 active L23 KV rows.
Single-run TTFT / Decode were 5.467 s / 16.30 tok/s for packed C128,
5.306 s / 16.88 tok/s after single-row embedding and direct head input,
and 6.068 s / 14.91 tok/s for that same schedule at C512. These are
regression samples, insufficient to promote a speedup.

### Boundary and reset checks

In a separate process for each model, run the [five meeting requests](../../../tests/fixtures/rk1828/boundaries.ids)
in the order shown, with C512, independent resets and a 16-prediction limit.
Each cell shows **TTFT in seconds / returned IDs** for one observation.

| Path | 128 | 256 | 496 | 512 | 64 after reset |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5 packed | 8.120 / 12 | 16.272 / 12 | 31.488 / 13 | 32.524 / 1 | 4.071 / 12 |
| Qwen4 paired | 6.359 / 13 | 12.052 / 13 | 22.701 / 13 | 23.665 / 1 | 3.478 / 13 |

Both models reached EOS except at 512. There the only prediction was
`Friday` and the stop reason was capacity. No Decode rate exists for that
request. After reset each model reproduced its initial 64-token prediction
sequence, and all five retained Qwen3.5 tensors matched. Each model matched
four of its five BF16 sequences, counting the single prediction. Qwen3.5
omitted a period at 256. Qwen4 used different separators at 64. All complete
answers retained the correct day, time and room.

The checkpoint comparison and the same-precision regression answer different
questions. A refactor can preserve every quantized output while the quantized
model differs from BF16.

## Reuse across models

| Location | Responsibility |
| --- | --- |
| [Shared C++](../../../framework/devices/rk1828) | Graph ownership, synchronous borrowed ports, typed tensor IO, numerical error, ordered transfers, stage timing, request records and one-shot vendor Session execution. |
| [Shared Rust](../../../framework/devices/rk1828/rust/README.md) | Package and tensor readers, history retention, blocked KV, generation limits and reporting. The Qwen4 adapter owns model stages, placement and dependencies. |
| [Qwen3.5](../../../framework/models/qwen3_5/rk1828) | Checkpoint dimensions and stop IDs, streamed or fixed embeddings, packed or grouped M1 and the separately gated mixed-width diagnostic. |
| [Shared export](../../../tools/deploy/export/rk1828/common) | Typed ONNX ports, RKNN3 conversion, model files and the balanced triangular solve. Python stays on the development host. |
| [Qwen3.5 export](../../../tools/deploy/export/rk1828/qwen35) and [Qwen4 export](../../../tools/deploy/export/rk1828/qwen4) | Attention port identities, head geometry, checkpoint loading, graph composition and package construction. Old entry points delegate to shared operations. |

For a new size, define a checkpoint contract and validate tensor shapes
before loading. Supply vocabulary, EOS policy, layer order, head dimensions
and state precision there. Keep capacity, quantization, graph paths and
placement with the compiled package. A different family can reuse the
generation and reporting contracts without adopting either Qwen state layout.
Support for a precision in the converter does not qualify a device schedule.

The mixed-width C128 runner supports offline `--plan` and `--check`. Its
one-shot inspection and frozen-state replay are diagnostics. The latter
reuses one Prefill across serial, single-row, direct-head, combined, grouped
and per-tensor handoff variants. It cannot test the repeatability of two
independent Prefills. Preserve the [layer 21 hold](qwen35-performance.md#repeatability).

## Offline checks and limits

- Qwen3.5 compiled the expanded W6A16 M1 decoder for one core. C1024 passed
  ONNX shape validation and a CPU replay with 96 positions of nonzero history.
  The maximum final hidden deviation from C128 was 0.001953125. This fixture
  has different inputs and arithmetic from the board regression.
- Qwen4 has C512 W8A16 and W4A16 package upgrades. Only W8A16 with the W6
  vocabulary head ran on four cards here. For C1024, layer 3 was evaluated
  on the CPU at 96 and 1,023 cached positions. ONNX Runtime attention output
  differed from the PyTorch graph by at most 2.54 × 10⁻⁷. This leaves device
  compilation, per-core headroom and full-model continuation unverified.
- The shared balanced DeltaNet solver was checked against sequential C++ on
  real Qwen4 layer-0 projected inputs at chunk lengths 8, 16, 32 and 64.
  Convolution history was bitwise identical. Maximum relative L2 was
  3.61 × 10⁻⁷ on output and 5.06 × 10⁻⁷ on recurrent state. The M8 trial
  reached its original 90 s limit during RKNN3 code generation. See the
  [completed M8 comparison](#projected-m8-deltanet) below.

### Projected M8 DeltaNet

This test starts after the layer 0 projection and ends before the residual.
It differs from the older [M8 projection and suffix](../deployment/qwen4.md#eight-row-deltanet-prefill-on-w8a16).
Use eight successive chunks of eight real projection rows. Carry both
states across chunks. Time the ordinary graph and the existing CPU update
on the same inputs. No full-model deployment was changed.

| Implementation | Compile s per build | Execution ms per eight rows |
| --- | --- | ---: |
| RK1828 Q/K normalization on [128, 128] | 134, 113, 114 | 13.19 |
| RK1828 Q/K normalization on [8, 16, 128] | 35, 32, 32 | 7.26 |
| RK1828 only Q on [8, 16, 128] | 33 | 7.30 |
| RK1828 only K on [8, 16, 128] | 30 | 7.12 |
| RK3588 serial CPU | — | 3.97 |
| RK3588 four CPU threads | — | 1.17 |

The 3D variant keeps token and head separate and reduces over the last
axis. The 2D variant combines both into rows. Both variants and a split
after convolution agreed exactly on the host. Whole-graph compilation on
fpga02 completed with a longer budget. The front alone took 130 s, the
recurrent core 27 s and the final state update alone 14 s. Independent
builds ran concurrently, so timings include resource contention.

Changing either branch alone also reduced compilation and execution time.
Both single-branch controls reproduced all eight chunks exactly on the
host. The compiled K-only variant still contained the `n55_2conv` node
seen in the slow original. The Q-only variant used a gather there. That
node alone does not explain the gap. The evidence localizes a sensitivity
to the joint normalization layout, without identifying the compiler pass.

The two main board medians use 32 warm graph calls per variant in opposite
orders. Each single-branch check uses 16 warm calls in one process.
The CPU medians use eight warm 64-position passes divided by eight.
The four-thread range was 1.07–3.50 ms. A separate traced pass with host
feedback added 23.32 ms per 3D chunk for input copies, synchronization
and output materialization. Graph means before, during and after tracing
were 7.24, 7.20 and 7.32 ms. Even without feedback the isolated graph
lost to the CPU. These numbers do not predict an integrated layer time.

On device, maximum relative L2 across chunks against the FP32 reference
was 0.180% for output and 0.262% for recurrent state (rounded up).
Convolution history matched exactly. Both main variants reproduced their
own outputs and states across reversed runs. Keep the CPU default.

## Reproduction

### Compile on the development host

Use the existing SpecFerry environment with its pinned SDK and checkpoints.
Use fresh output directories. For Qwen3.5, widen the archived packed C128
decoder. The 26 sequence axes are the mask, slot and input/output KV pairs
of six attention layers. Keep FP32 recurrent ports, the original embedding
graph, embedding table and eight-core W6 head. Use the following in a fresh
working directory with the checkout on `PYTHONPATH`.

```bash
exporter=tools.deploy.export.rk1828
python -m "$exporter.qwen35.context" "$decoder128" decoder512.onnx --capacity 512
python -m "$exporter.common.graph" decoder512.onnx decoder --cores 1 --precision w6a16
```

For Qwen4, replace only the ten attention cores and the rotary position
embedding (RoPE) tables. Reuse the existing input assets. Use the actual
checkpoint and verified C128 package on the same filesystem as the new
package, since unchanged files are hardlinked. Never edit those files in place.

```bash
for layer in 3 7 11 15 19 23 27 31 35 39; do
    python -m "$exporter.qwen4.attention" "$checkpoint" attention-512 \
        --layer "$layer" --capacity 512 --compile W8A16 W4A16
done
python -m "$exporter.qwen4_inputs" "$checkpoint" inputs-512 --capacity 512 \
    --reuse-assets "$base/input-assets/assets.json"
python -m "$exporter.qwen4.context" "$base" attention-512 inputs-512 package-512
```

Use the [Qwen4 reference](../../../tools/deploy/export/rk1828/qwen4/reference.py)
with the pinned Transformers overlay, the fixture JSON and IDs, `--greedy`,
`--capacity 512` and `--max-new-tokens 128`. The Qwen3.5 reference used
the local BF16 checkpoint, eager attention, a KV cache and one greedy beam.
All nine references for each model reached EOS within 128 tokens.

### Run on the board

Follow the [build instructions](../deployment/qwen4.md#board-build). Also build
`specferry_rk1828_length_report`. Keep deployment validation and hardware
supervision outside the benchmark. These are workload arguments for a
qualified queue. They do not implement the safety checks. Use separate fresh
paths for all evidence. Run one command at a time.

```bash
ids=tests/fixtures/rk1828/lengths.ids
"$bin/specferry_rk1828_qwen_generate" "$card" "$root" "$card" "$root/head" \
    "$ids" 128 "$out" --packed --capacity 512 --chat --independent-prompts \
    --single-row --direct-head
"$bin/specferry_rk1828_qwen_session" "$card" "$model" "$weights" \
    "$root/embedding.bin" "$ids" 128 "$index"
```

The packed root holds `embed/`, `decoder/`, `head/` and `embedding.bin`.
Each graph subdirectory contains `model.rknn` and `model.weight`. Repeat the
first command with `--profile` between two runs without profiling,
using a fresh output directory each time. The Session command selects one
line by its one-based index. Run one fresh process per prompt, without
repeated cache clears. It checks SDK counts and callback IDs. Session setup
is excluded. A zero reset field means there is no separate reset in this
one-request interface.

```bash
schedule=(--attention-kv ranged --prefill-pipeline 1 --device-rows --workers-per-card 5
          --ranged-hidden --prepare-attention --overlap-kv --overlap-ple
          --device-ple-history --paired-rows --delta-threads 4)
"$bin/specferry_rk1828_qwen4_generate" "$manifest" "$ids" 128 1 \
    --independent-prompts "${schedule[@]}"
"$bin/specferry_rk1828_qwen4_generate" "$manifest" "$dinner" 16 3 \
    --trace-request 2 "$trace" "${schedule[@]}"
"$bin/specferry_rk1828_qwen4_state" "$state128" 128 "$state512" 512 39 2
```

Use the same 39/2 input with `--snapshot` for both state directories.
Run `specferry_rk1828_length_report --pool-by-length first.log second.log` on uninstrumented
independent requests with the same ordering. Use separate invocations for
different models or workloads. Compare only the first nine samples of the
board log if the two boundary/reset probes were appended.

## Evidence

The board archive is `.cache/rk1828/length-study-7PqvwCJQ/`. Use its README
and the qualified boot entry in the local incident ledger. Retain the source
logs, per-prompt JSON and the compact `results/q35.tsv`, `results/session.tsv`
and `results/q4.tsv` tables. The rate tables exclude the boundary checks.
See `results/first-token-share.tsv`, `results/capacity-delta.txt` and
`results/boundaries.txt` for the phase estimates, per-stage comparison
and boundary controls. The device-free
mixed graph tests and layer 21 comparisons are in
`.cache/rk1828/q35-mixed-check-OYflNOW2/evidence/`. The simulated 46-graph
control passed with the undefined behavior sanitizer. The address sanitizer
could not start under the available virtual memory layout. These checks
exercise host contracts only.

The independent layer checks are in `.cache/rk1828/attention-sizing-9RbvheEM/`.
See `recipe/`, `results/{times,return-times,dense-times,final}.txt`,
the per-run release records and `scratch/archive/` for the fpga02 scripts
and conversion logs. Keep the C256 and compact graphs in the associated
`.cache/rk1828/triage-8XYSJHcu/scratch/` directory.
