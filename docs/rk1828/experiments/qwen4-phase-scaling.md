# Qwen4 Prefill and Decode experiments on RK1828

> **摘要**　先看四卡实测，再用队列和流水估算解释局部收益为何未能转化为整模收益。比较时保持有效行数、历史状态和输出口径一致。

Use the [current work list](../../../TODO.md#rk1828-four-card-qwen4) for priorities
and the [board rules](../deployment/inference-roadmap.md#before-any-future-board-work)
before hardware access. This page distinguishes the scope of the experiments.
The original timed campaign ended. Its commands and deadlines do not apply.

| Question | Evidence | Limit |
| --- | --- | --- |
| Does a particular graph help? | [Four-layer measurements](qwen4-phase-results.md#measurement-boundary) | Real W8 dinner input, BF16-derived email input, forced continuation |
| Can both widths stay loaded? | [Resident replay](qwen4-phase-handoff.md#resident-four-layer-measurements) | Disjoint cores on one card, layers 4–7 only |
| Does the wider path preserve state on W8 inputs? | [Matched replay](qwen4-phase-handoff.md#selective-residency-on-captured-w8-inputs) | Compare with the same arithmetic, then report drift from M1 |
| Does it reduce real request time? | [Live selective Prefill](qwen4-phase-handoff.md#live-selective-prefill) | Four cards, one wider stage, two prompts, 16 predictions |
| Does one wider stage per card help? | [Four-card measurements](#four-card-measured-screen) | M4 on L7/19/27/35, separate window and split controls |
| What if both slowest workers are widened? | [L3 and L7 on card 1](qwen4-graph-design.md#targeting-the-slowest-attention-stages) | Matched binary with plain M1, idle graphs, L3 alone and both active |
| Would ten stages help? | [Pipeline screen](#pipeline-screen) | Conditional schedule estimates |

M1, M4 and M8 mean one, four and eight rows per graph call. An eight-row
handoff can still contain eight M1 calls. Always specify the graph width,
rows released together, maximum rows in flight and queue capacity separately.
Keep one autoregressive request, greedy generation, W8A16 decoder, W6A16
vocabulary and C512 capacity for the current comparison.

## Four-card measured screen

Use the C512 configuration above on CPUs 4–7. Times are means of two
untraced independent requests per length. Tracing ran between them.
Idle controls bracket the active series. Every request below generated
16 tokens. Wall excludes setup and reset. Rates are output and post-first
Decode in tok/s. Each length has one prompt, so treat small gains as provisional.

| Configuration | TTFT 96 / 384 (s) | Wall 96 / 384 (s) | Output 96 / 384 | Decode 96 / 384 | Setup / reset (s) |
| --- | --- | --- | --- | --- | --- |
| Joined M1 | 4.211 / 15.174 | 9.727 / 20.674 | 1.645 / 0.774 | 2.720 / 2.727 | 153.9 / 0.36 |
| M1 with idle M4 | 4.319 / 15.605 | 9.834 / 21.118 | 1.627 / 0.758 | 2.720 / 2.721 | 164.1 / 0.49 |
| Four active M4 | 4.447 / 14.920 | 9.954 / 20.433 | 1.607 / 0.783 | 2.724 / 2.721 | 164.1 / 0.49 |
| Split M1 front | 4.216 / 15.499 | 9.707 / 21.010 | 1.648 / 0.762 | 2.732 / 2.722 | 154.3 / 0.36 |

### Width and queues

- In the single L6–7 M8/M4 pilot, keep its outgoing depth at eight.
  For 39/96/192 admitted rows, ordinary depth eight gave 384-input TTFT
  of 15.52/15.55/15.40 s and depth one gave 15.91/16.10/15.44 s.
  Host builds overlapped some depth-one samples. Ranges overlap and the
  earlier 39-row run reached 15.35 s. Trace drain rose from 0.87–0.91 s
  to 1.11–1.17 s with deeper queues. All arms preallocated 192 hidden
  rows (3 MiB, up from 0.61 MiB). All 40 requests matched M1 IDs.
  The separate 192-row audits matched the same-width hidden, KV and
  DeltaNet state references at both lengths and depths.
- In the four-stage pilot use 39 rows and ordinary depth one, eight
  after widened workers. Keep DeltaNet at M1. L7/19/27/35 use their own
  M4 graphs on cores 6/7/1/2 of cards 1–4 respectively. Each costs
  238.37 MiB at ready. Card 4 retained 2,117.52 MiB. Before joint use,
  alternating L35 and the original output head preserved the recorded
  logits at positions 38–39. This qualifies only this placement.
- All 14 requests matched M1 IDs. After reset, repeated audits matched
  every widened output row, restored KV and preceding DeltaNet states.
  L6–7 also matched its separate wide replay. This does not establish
  bitwise equivalence to M1 or held-out quality.
- At 384 inputs, the four mixed workers took 19.69/19.60/17.14/19.57
  ms/row, but L2–3 still took 36.31. First group releases occurred at
  206/460/645/845 ms. The long request saved 241 ms over ordinary M1,
  about 110 ms after reset. The short request regressed. Keep M1.
- **Estimate.** Replaying this trace gives 14.90 s versus 14.91 s observed
  under tracing. Keeping other service fixed and substituting L6's M8 cost
  at all four locations gives 19.22 s with 39 credits or 15.66 s with 96.
  Even free DeltaNet computation with an eight-row wait gives 15.41 s
  at 96 credits. Defer four simultaneous M8 stages unless rows can be
  released earlier or measured contention changes that tradeoff.

### Front and contention

Replay identical first-stage inputs with all M1 graphs resident. Run the
first 48 rows alone or alongside 96 rows from L2–3 on card 1 or L10–11
on card 2. Every worker reproduced its recorded hidden rows. Untraced
front time was 22.04, 26.70 and 22.55 ms/row respectively. The same-card
trace added 1.92 ms in graph calls and 2.37 ms in port calls. Untraced
front-thread scheduling delay rose by only 0.19 ms. Worker shapes match,
but weights and routes differ. These measurements motivate isolating
shared card resources. They do not identify a bandwidth ceiling.

Splitting L0 plus early projection from the stateful embedding tail and
L1 changed 34.99 ms/row into two overlapping workers at 17.84 and
25.01 ms/row on the long trace. They blocked sending for another 20.18
and 13.18 ms/row. L2–3 and L6–7 took 38.27 and 38.31 ms/row.
All six generation requests matched M1 IDs. A separate 39/2 request
matched all 40 L1 hidden rows, both layers' convolution and recurrent
states and embedding history at positions 38 and 39, plus both IDs.
The split does not improve long-request latency. Its combination with
four M4 graphs remains untested.

Local evidence, private runners, exact checks, window simulation and
deployment manifests live in `.cache/rk1828/prefill-window-lcd4Acvp/`.

## Pipeline screen

The [original forecast](qwen4-phase-results.md#four-card-prefill-forecast)
scaled **both** kinds of interior workers on an older schedule. The
[fixed-service replay](qwen4-phase-handoff.md#fixed-service-replay)
instead varies service time on the optimized M1 traces and preserves
single-row delivery. Neither calculation prices the actual release pattern
of a wider worker. The following screen adds that constraint.

### How the estimates were made

The decoder has 20 consecutive two-layer stages. The ten odd-numbered
stages each combine DeltaNet and full attention. The four-stage scenario
uses stages 3, 9, 13 and 17, one per card. For each selected stage, replay
the measured stage-3 service from the live pilot at the same position.

- **Attention only** runs the first layer row by row, then releases four
  rows together after causal attention.
- **Both layers** waits for eight inputs, runs the wider DeltaNet path and
  releases two groups of four after their respective attention calls.
- A worker waits for the upstream row and completion of its own previous
  send. A full queue stalls the sender. Count the final state restore once
  per changed stage and allow it to overlap the suffix. Retain the same M1
  schedule for all unchanged stages.

### Estimated Prefill speed relative to M1

Each range uses the two optimized M1 traces at that length. A ratio below
1 means slower. The first two columns of ratios use 39 rows in flight,
one waiting row per internal link except eight after a changed worker.
The last two allow up to 192 rows in flight and eight per internal link.
These are simulated limits, not recommended device settings.

| Input | Stages changed | Attention only, 39 | Both layers, 39 | Attention only, 192 | Both layers, 192 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | 4 | 0.92× | 0.70× | 0.92× | 0.79× |
| 96 | 10 | 0.92× | 0.47–0.48× | 0.93× | 0.72–0.73× |
| 384 | 4 | 0.98× | 0.77–0.78× | 0.98–0.99× | 0.93–0.94× |
| 384 | 10 | 1.00–1.01× | 0.48× | 1.02–1.04× | 0.94–0.96× |

At 384 inputs, raising only the admission window to 96 brings the
ten-stage M8/M4 estimate to 0.85×. At 192 rows with depth one the
estimate stays at 0.85×. Increasing depth to eight at 96 or 192 rows
gives 0.94–0.96×. This interaction is simulated only. With the wider
queues, ten M4 attention stages and a hypothetical 45% reduction in front
service, the estimate reaches 1.33–1.35×. The front reduction is unproven.

The baseline mixed stages ranged from 29.7 to 37.3 ms/row on the earlier
384-row trace. L6–7 was at the slow end. Reusing it everywhere ignores
different expert routes, contention and placement. In particular, the
last stage also predicts the first token. Replacing its timing with an
interior stage omits that head cost. The screen also omits cross-card
migration, cold setup, idle graph overhead and Decode. Reconstructing a
measured trace with its own service times checks the accounting only.
See [placement limits](qwen4-phase-handoff.md#selective-placement-estimate)
before considering a live test.

The local script and output are in
`.cache/rk1828/phase-docs-mzqhlW5v/forecast/`.
The directory README identifies the two trace sources and column order.

## Matched replay contract

Use the [exact block control](qwen4-phase-results.md#reproduce-the-exact-block-control)
for the archived experiment. For new tests, use true W8 inputs from the
matching deployment. Check all Prefill rows and valid KV, convolution
and recurrent state at the switch, first continuation, final step and reset.
Include partial chunks and nonzero history before generalizing. Never splice
a control tail onto a changed prefix or reinterpret C128 storage as C512.
Record the first divergence and output quality separately from same-width
repeatability. Stop on nonfinite, unstable, skipped or invalid work.

### Local evidence shortcuts

All paths below are relative to `.cache/rk1828/`. Inspect the named files
before transferring anything. Reuse recorded verification on unchanged
deployments and verify newly staged artifacts once.

| Location | Use |
| --- | --- |
| `qwen4-decode-investigation-7NvibO6B/block-hidden.f16` | 111 × 8,192 FP16 input values, ordered by position. |
| `qwen4-decode-investigation-7NvibO6B/session/layer7-w8.f16` | 16 layer-7 output rows at 95–110. No Session call required. |
| `qwen4-decode-parallelism-6sOad1Ke/fixture/` | Real state checkpoints and 15 paired input/output rows. All 15 overlaps in each file above matched bitwise during planning. |
| `qwen4-9b-four-card-packages-20261210-LghCU8/w8a16/` | Original C128 graphs and source weights for the M8 patches. |
| `length-study-7PqvwCJQ/scratch/q4-512/` | Qualified C512 graph package. Use the matching assets and runner. |
| `qwen4-prefill-N5xJ0rig/` | The projection and static suffix weights are zstd patches. Read `README-storage.md` and `restore-m8.sh`. Reconstruct only layers 04–06 into fresh scratch with the matching W8 base and original digests. Leave the archives intact. |
| `qwen4-decode-investigation-7NvibO6B/{cores,delta,pairs}/` | Packed ports, placement, route checks and row borrowing prototypes. |
| `attention-sizing-9RbvheEM/` | Layer 3 capacity, current-row output and M8 layout controls. Layer 7 requires its own weights. |
