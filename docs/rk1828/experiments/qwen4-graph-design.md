# Qwen4 graph design on RK1828

> **摘要**　四层M4回放中，复用设备输入节省7.4%且结果逐位一致。整模中只扩宽最慢的两段会把瓶颈转移到其他工作线程，未缩短整次请求。

**Keep the [four-card C512 control](qwen4-phase-handoff.md#four-card-generation-with-one-resident-bank).**
The [device input replay](#device-input-reuse-on-l47) saved 7.4% over
four M4 layers without changing bits. In [four-card generation](#targeting-the-slowest-attention-stages),
widening the slowest two attention stages moved the bottleneck to other
workers. The full request did not improve. The two experiments have
different DeltaNet paths.

Qwen4-9B-A3B, W8A16, unchanged experts, zero-based layers. M denotes rows
per graph call and C context capacity. Unless noted, these are replays on the first
RK1828 with host CPUs 4–7, using real W8 hidden rows. Timings are medians
in ms including required host work, synchronization and state updates.
Setup and reset are separate. Graph time includes waits. Measurements use
untraced samples around an instrumented pass unless noted. Replays do not
generate tokens. The earlier four-card 384/16 control with a W6A16 head
measured 15.080 s TTFT and 2.722 tok/s after the first token.

## Equivalent shapes and fusion

For L7's 2048 × 8192 Q projection, reshaping independent rows preserved
every bit. Both layouts compiled to the same sequence of reshape, transpose,
matrix multiply, transpose and reshape. The two-batch form doubled aligned
input bytes per call to 128 KiB and slowed graph execution too. The
[llm.npu §4](../../../TODO.md#llmnpu-methods-to-revisit) adaptation stops here.
There was no isolated win to take to a fused consumer or M1.

| 16 rows, 14 clean sets each | Original → reshaped wall | Traced graph | Synchronized KiB |
| --- | ---: | ---: | ---: |
| M4, 1×4 → 2×2 | 7.84 → 10.67 | 2.93 → 4.73 | 512 → 768 |
| M8, 1×8 → 2×4 | 4.89 → 6.95 | 1.59 → 2.76 | 384 → 512 |

Complete L7 includes the input mixer, attention, KV append and residual
with routed experts. Restore the matching 96-row history for 15 Decode
steps. Use the first 16 prompt rows for M4 with corrected rotary encoding.
Each arm has 12 clean sets across forward and reverse orders except the
wide split control, which has six. Setup took 2.35–4.67 s in the forward
order and C512 reset or restore about 32 ms.

| L7 arm | Calls | Wall | Traced graph / read / write |
| --- | ---: | ---: | ---: |
| M1 separate | 45 | 228.72 | 143.02 / 36.09 / 47.71 |
| M1 joined diagnostic | 15 | 171.44 | 120.15 / 19.14 / 29.32 |
| M4 attention with M1 mixers | 36 | 138.69 | 81.00 / 24.37 / 30.55 |
| M4 all three graphs | 12 | 78.07 | 45.41 / 11.75 / 20.49 |
| M4 joined, attention exposed and read | 4 | 63.05 | 42.25 / 9.54 / 12.55 |
| M4 joined, exposed and unread | 4 | 60.36 | 42.19 / 7.91 / 13.55 |
| M4 joined, internal | 4 | 61.16 | 40.30 / 6.79 / 14.72 |

Widening the mixers accounted for about 61 ms of the 78 ms difference
between the endpoints. Joining at fixed width saved another 17 ms. Explicit
readback cost about 2.7 ms. Removing the exposed port did not reliably help.
The compiler changed port padding and outputs, so this does not isolate an
internal kernel fusion. The deployed M1 control already reuses device rows.
This C++ split probe uses explicit host exchanges and cannot predict that
control's gain.

Against separate M1, joined M1 changed output/K/V relative L2 by
0.0549%/0.0846%/0.0700% over the returned buffers. Joined M4 versus M1
mixers changed them by 0.0622%/0.274%/0.231%. With both mixers already
wide the output difference was 0.00487% and KV was exact. Keep these
differences distinct from end-to-end drift and historical 96-row checks.

## Shared chunks and capacity crossing

Use one set of mixers per width. Keep the long core on NPU core 7 and
the short one on 6. The extra short core duplicates 28.44 MiB of weight
files, or 32.97 MiB with the input mixer joined. Sharing here means one
live graph instance per shared component. No cross-graph weight aliasing
is assumed. M1 tail graphs use core 3 only in the L7 tail test.

The matched comparison starts at position 112, runs to 127, transfers
128 valid KV rows per head into precleared C512 buffers, then runs through
143. Six clean interleaved sets per arm. The controls have both cores
resident. Break-even excludes setup and reset.

| Layer | Before crossing, fixed → short | KV transfer | First C512 call, fixed → switched | Full 32 rows, fixed → switched | Break-even |
| --- | ---: | ---: | ---: | ---: | ---: |
| L3 M1 | 239.98 → 193.17 | 10.22 | 15.01 → 15.14 | 483.71 → 447.62 | 4 calls |
| L7 M4 | 80.86 → 66.94 | 10.17 | 20.07 → 20.16 | 160.80 → 157.28 | 3 calls |

Reset increased from about 32 to 41 ms. With only C512 resident the same
32 rows took 485.54 and 157.92 ms respectively. The M1 single-bank number
comes from the completed fixed arm before a numerical stop. In the fresh
crossing runs, all KV and outputs from position 128 onward matched exactly.
Over 144 rows, first output differences occurred at positions 97 and 111,
relative L2 0.00193% and 0.000808%, max absolute 0.000244 each. A fixed
input replay cannot establish downstream equivalence.

The following L7 replays include M1 handoff and one continuation at 96
and 107. At 107 the final three prompt rows also use M1. At 384 only the
prompt was measured. The short path switches when the next M4 call starts
at 128. Four clean repeats at 96 and 107, three at 384 without tracing.

| M4 arrangement | 96 + 1 | 107 + 1 | 384 | Setup, s |
| --- | ---: | ---: | ---: | ---: |
| Three graphs, fixed → switch | 507 → 425 | 593 → 505 | 1963 → 1874 | 10.60 |
| Input mixer joined to attention, fixed → switch | 471 → 397 | 563 → 466 | 1816 → 1699 | 9.56 |
| Fully joined C512 | 399 | 470 | 1489 | 7.22 |

Reset took 64 ms fixed and 72–73 ms switched. Short partial fusion tied
the complete join within variation on short inputs, then lost 210 ms at
384. KV matched across arrangements. The partial short path changed 36,
38 and 146 output rows respectively versus fully joined. No promotion.

## DeltaNet and combination

Replay 32 recorded M1 projections each at L2 and L6. The serial C++
reference reproduced both FP16 mixer streams exactly. Keep FP32 carry,
the original convolution, two value heads per key head, decay and gates.
For each chunk, solve the unit lower triangular system recursively by
solving the first half, applying its corrections to the second and solving
the remainder. This uses the [balanced decomposition](../performance/qwen35-performance.md#stable-block-recurrence)
without explicitly materializing an inverse.

| One CPU core, ms/row, seven sets | L2 | L6 |
| --- | ---: | ---: |
| Serial M1 | 0.521 | 0.504 |
| Solve M4 / M8 / M16 | 0.559 / 0.550 / 0.581 | 0.554 / 0.549 / 0.581 |
| Group by head, same arithmetic M4 / M8 / M16 | 0.483 / 0.472 / 0.459 | 0.478 / 0.472 / 0.460 |

M8 solve leaves of 1, 2, 4 and 8 rows gave 0.549–0.551 ms/row. M4 and
M8 validation included nonzero history, consecutive chunks, partial tail
and M1 continuation. The additional M16 stress case repeated a block.
Small FP32 differences grew through the actual graph. In the 16-row
four-layer replay the solve changed L4 recurrent state by 1.54e-7 relative
L2 and L6 by 5.28e-4. Final output changed by 0.0614%.

L4–7 ran on cores 3 and 7 with only M4 banks. A persistent CPU worker
overlapped recurrence with the original M1 injection gates. Times include
projection, gate calls, suffix, L7 and KV append. Six clean sets.

| L4–7, 16 rows | Serial | Grouped by head | Triangular solve |
| --- | ---: | ---: | ---: |
| Joined L7 C512 | 277.51 | 270.37 | 285.31 |
| Partial join L7 C128 | 281.72 | 278.23 | 285.25 |

At 96 rows with joined L7, grouping by head cut CPU work from 434.56 to
402.87 ms, but most overlapped the gates. Exposed CPU wait fell from
8.07 to 2.60 ms. Four-layer latency went from 1697.12 (1672–1739) to
1677.19 (1643–1746). Output, valid KV, convolution and recurrent state
matched the prior M4 record bitwise. This does not establish M1 parity.
The serial traced pass spent 952 ms in graphs and 761 ms on port reads
and writes across 456 calls. These are local replay costs.

## Cache pressure and arithmetic

A follow-up on 16 December reused the captured W8 projections on Cortex-A76
CPU 6. Its L1 data cache is 64 KiB, L2 is 512 KiB and shared L3 is 3 MiB.
Each DeltaNet layer holds 2 MiB recurrent and 128 KiB convolution state.
M1, grouping by head and the solve all retain this state. The solve adds
temporary matrices. Both M4 variants synchronized 6.31 MiB in the same
16-row L4–7 probe. That is a host/device byte count, not DRAM traffic.

These task-local hardware counts are medians per row, five sets each on
L2 and L6 projections. The stress case alternates three independent states
every chunk to exceed L3. It tests cache pressure, not three actual model
layers. In both cases one thread executes the complete FP32 update. The
solve changes arithmetic while grouping preserves the serial order within
each head.

| Update | One state, ms | Instructions, millions | L1 / L2 refills | Three states, ms | Three-state L3 refills |
| --- | ---: | ---: | ---: | ---: | ---: |
| Serial | 0.486 | 3.20 | 7991 / 2032 | 0.512 | 26332 |
| M4 grouped | 0.467 | 3.32 | 6426 / 1179 | 0.499 | 8694 |
| M4 solve | 0.543 | 3.84 | 7111 / 1144 | 0.564 | 8828 |
| M8 grouped | 0.465 | 3.32 | 5884 / 1027 | 0.492 | 4931 |
| M8 solve | 0.549 | 3.82 | 4927 / 960 | 0.563 | 4806 |
| M16 grouped | 0.461 | 3.32 | 5498 / 972 | 0.468 | 2755 |
| M16 solve | 0.584 | 3.94 | 3508 / 972 | 0.586 | 2840 |

At M4 the solve reduced L2 refills by 44% and increased retired
instructions by 20%. The latter is consistent with a compute penalty.
Under pressure even simple grouping captured most of the L3 benefit.
Single-state M1 and M4 solve L3 refills were 2368 and 2267. Refill counts
do not measure bytes reaching the memory controller. The Rockchip DDR
counter failed a known-size streaming check and sometimes decreased during
idle intervals. Discard its readings and the always-zero load/store events.
For comparison, the [Qwen3.5 module sweep](../performance/qwen35-performance.md#choosing-a-chunk-length)
measured lower device replay time for wider recurrence graphs. That result
uses different hardware paths and does not establish a CPU crossover.

## L7 precision and graph boundaries

The [packager](../../../tools/deploy/export/rk1828/qwen4_package.py) selects
W16A16 for the input mixer even in a W8A16 package. The
[whole-layer export](../../../tools/deploy/export/rk1828/qwen4/causal_attention.py)
quantizes the joined graph as W8A16. The currently deployed
[joined M1 pairs](qwen4-phase-handoff.md#four-card-generation-with-one-resident-bank)
join adjacent DeltaNet operations at nine other boundaries. L7 still
uses three graphs with device-resident intermediate rows.

Same L7 fixtures, forward and reverse placement order, 12 untraced sets
per arm. In each comparison below the final two arms have identical
synchronized bytes. Transfers, full computation, mask and KV commit are
timed. The M4 comparison uses wide mixers throughout.

| Layer replay | Host exchanges | Borrow device inputs | Whole L7 join | Bytes per set for last two |
| --- | ---: | ---: | ---: | ---: |
| M1, 15 continuations | 225.49 | 191.69 | 171.07 | 1,017,600 |
| M4, 16 prompt rows | 78.08 | 64.27 | 58.24 | 1,085,440 |

The M4 device and joined arms also transfer only the logical hidden range.
With full padded writes they took 66.97 and 60.63 ms. At M1 most of the
apparent wall saving against the host path disappears with device handoff.
The remaining M1 difference combines the change of precision and boundary.

Vary only the M1 mixer and keep all L6 rows fixed. Separate W8 graphs
reproduced the complete W8 join bitwise on every tested prompt row, all
15 continuations and KV. Compared to the original W16 mixer, the relative
output L2 difference was 0.0549% with forced original history and 0.1737%
with the graph's own history. Prompt row 36 reached 1.63%. Joining only the
attention core and routed residual while keeping the W16 mixer preserved
the original result bitwise. At M4 the W16 mixer restored exact KV relative
to serial mixers for the first 16 rows, but hidden L2 still differed by
0.0265%. Do not generalize the M1 equivalence to other widths or layers.

### Consecutive L6 and L7 Decode

Replay recorded L5 output on card 1, core 7, C512. L6 computes its own
DeltaNet state and reserves a 256 KiB output so L7 can borrow the row.
Each path builds its own history before 15 timed M1 continuations. All
synchronize 1,516,800 bytes over those steps. Medians cover 12 untraced
sets across both placement orders, except six in one order for the
384-row whole join. Calls count both layers. Errors compare all L7 output
rows including the prompt and the final KV against the original.

| L7 variant | Calls | 96 + 15, ms | 384 + 15, ms | Output relative L2, 96 / 384 | K / V relative L2 at 384 + 15 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three graphs, W16 mixer | 75 | 287.76 | 280.32 | Reference | Reference |
| W16 mixer, joined core and suffix | 60 | 276.73 | 281.96 | Exact / exact | Exact / exact |
| Whole W8 layer | 45 | 265.96 | 266.72 | 0.125% / 0.235% | 0.235% / 0.195% |

The W16 variant saved 3.8% on the short fixture and lost 0.6% on the
long one. Ranges overlap. Its graph time fell by about 10–11 ms per set
but total latency did not consistently follow. The W16 variant matched the control in both orders
bitwise, including KV after 399 rows. The archived L6 state for the long
fixture covers the prompt only. Whole W8 saved 7.6% and 4.8%. Applying
the same absolute savings to all ten attention layers would save about
14.5 and 9.1 ms per Decode step, respectively, out of roughly 367 ms.
This estimate assumes unchanged contention and routing. No generated
tokens or downstream quality were checked for that substitution.

### Extending M4 Prefill

The [four-card generation pilot](qwen4-phase-scaling.md#four-card-measured-screen)
already widened L7/19/27/35. Relative to the same-series M1 control,
96-input TTFT rose from 4.211 to 4.447 s and 384-input TTFT fell from
15.174 to 14.920 s. All 16 generated IDs matched at each length. The
widened stages averaged 17–20 ms/row while L2–3 still needed 36 ms/row.
Releasing four rows together delayed the first useful work downstream.

For a ten-layer forecast, assign each remaining attention stage the
measured service of its own card's pilot. Keep the other stages from
either the M1 or four-stage trace and use 39 admitted rows. The simulator
reproduced the traced pilot at 4.439 / 14.899 s. It projects ten stages
at 4.409–4.455 / 14.174–14.727 s against simulated M1 at 4.124 / 15.166 s.
This sensitivity range excludes new contention and placement costs.
The ten banks would add about 2.33 GiB across cards. Card 4 would need
three placements with only two unused cores. Sharing with the head
or other stages requires a new placement test. Do not add this forecast
to the M1 Decode estimate or treat either as new generation data.

## Earlier pipeline forecast

Replaying the [20-stage traces](qwen4-phase-scaling.md#pipeline-screen)
with immediate dispatch gives the following estimates in seconds. Subtract
2.93 ms from each affected row through position 127 for the capacity
scenario. This assumes the L3 saving transfers to other layers and ignores
migration and new contention. Removing recorded CPU time is a separate
optimistic scenario. Neither changes the measured generation baseline.

| Rows | Control | Short L3 | All ten short | Remove recorded DeltaNet CPU time |
| --- | ---: | ---: | ---: | ---: |
| 96 | 4.124 | 4.102 | 3.826 | 3.960 |
| 384 | 15.166 | 15.158 | 14.819 | 14.484 |

The two slowest stages at 384 average 37.63 and 37.58 ms/row. A single
capacity change barely alters the critical path. The following experiments test
repeated gate and residual transfers and measure actual placement changes. The independent shape and chunk-sharing adaptations of llm.npu
showed no clear win over the best correct control. Revisit ready-work
scheduling only with evidence of idle time.

## Device input reuse on L4–7

Keep the same M4 projections and suffixes, 96 captured dinner rows, one
FP32 recurrence worker grouped by head, four original M1 injection calls
per DeltaNet layer and the whole M4 L7 graph. Start with logical hidden
writes everywhere, including L7. The earlier 37.89 MiB control still
wrote the full padded L7 input. Times are medians of six rotated untraced
passes per arm. Each pass executes 456 graphs. The two pair times are
separately measured medians, so need not sum to the total.

| Placement with original gates | Sync MiB | L4–5 ms | L6–7 ms | Total ms | Range ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Separate inputs | 33.39 | 905.25 | 811.23 | 1716.30 | 1678–1760 |
| Reuse projection input for residual | 28.89 | 886.81 | 799.27 | 1681.75 | 1657–1720 |
| Also reuse adjacent device outputs | 24.39 | 860.57 | 729.14 | 1589.62 | 1518–1628 |

The complete change cut synchronized bytes by 27.0% and time by 7.4%.
Reserve 256 KiB at L4 and L6 outputs for the larger aligned consumer
descriptors. L5 borrows L4 output for both projection and residual.
The original L5 gate still needs the host row. L7 can borrow L6 output
without any host round trip. L5 and L6 are on different cores and keep
the original handoff. Compare every injection value, recurrent and
convolution state, final output and KV bitwise to the original M4 replay.
The four-card M1 control already shares inputs and does not inherit
this speedup.

### Reading four gate rows

Four separate outputs of one compiled graph reproduced the CPU reference
on synthetic data. On RK1828 the first layer changed 291/384 scales. L7
output differed by 0.708% relative L2. Stop that variant. Instead bind
the same four-row source to four individual graphs. Each selects a fixed
row before the original gate. These outputs matched every gate bit.
L5 can now also skip the host read of L4. This introduces extra graphs.

With all twelve selectors and the three original gates resident, the
reference took 1937.18 ms. Reuse with original gates took 1818.36 ms,
and selectors with reuse took 1699.92 ms with 18.39 MiB synchronized.
The apparent 12.2% gain over the inflated reference did not beat the
1589.62 ms leaner placement above. Only compare deployments after
removing unused graphs.

Reloading only the graphs each variant uses gives the comparison below.
Keep both adjacent handoffs. Test L5 selectors first, then all three,
then restore original gates. All match the earlier gate values, state,
KV and outputs bitwise. Six untraced passes per load.

| Selectors | Setup s | Sync MiB | Median ms | Range ms | Traced graph / read / write ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| L5 only | 20.15 | 21.39 | 1635.35 | 1568–1664 | 1032 / 333 / 278 |
| L4–6 | 26.20 | 18.39 | 1661.07 | 1654–1713 | 1124 / 379 / 147 |
| None | 16.72 | 24.39 | 1633.18 | 1595–1735 | 951 / 347 / 321 |

Relative to original gates in this reload, the all-selector trace saved
175 ms of writes and added 172 ms of graph time plus 32 ms of reads.
The untraced ranges overlap. Retain the original gates with device
handoffs. The larger resident set slows the control, but this comparison
does not identify an SDK-internal cause.

## W8 mixer drift across L3–7

Capture the original L2 outputs of the independent 96 and 384 prompts.
Replay L3 through L7, maintaining each arm's own recurrent state and KV.
The original path matched archived outputs at L3, L5 and L7. Change only
L3 and L7 to whole-layer W8A16 graphs. Keep M1 DeltaNet between them.
The M1 control uses W16 input mixers at both attention layers. A split
W8 version reproduced both whole M1 attention layers' output and KV
bitwise, so its intermediate activations can be used for a router estimate.

| Layer | M1 W8 output error, 96 / 384 | M4 W8 output error, 96 / 384 | Estimated changed M1 top-eight sets, 96 / 384 |
| --- | ---: | ---: | ---: |
| 3 | 0.210% / 0.119% | 0.435% / 0.086% | 0 / 2 |
| 4 | 0.332% / 0.211% | 0.570% / 0.177% | 0 / 1 |
| 5 | 0.387% / 0.468% | 0.648% / 0.475% | 1 / 3 |
| 6 | 0.396% / 0.520% | 0.688% / 0.519% | 0 / 2 |
| 7 | 0.705% / 0.594% | 0.915% / 0.573% | 2 / 9 |

Errors are measured relative L2 norms over all hidden rows versus the
original M1 path. At L7 the largest M1 row errors were 6.48% at 89 and
4.09% at 15, respectively. The corresponding L7 K/V errors over all rows
were 0.659%/0.718% and 0.642%/0.764%. Outputs drift even on rows where
the estimated expert set stays unchanged.

The fused MoE does not expose expert IDs. Recompute scores in FP32 from
measured hidden, attention or DeltaNet mixer outputs and injection scales
using the original projection, residual, normalization, lane weighting
and router weights. Against one seeded synthetic ONNX Runtime sample per
layer the maximum score difference was 1.38e-6 or less. This checks the
implementation, not the precision inside the device operator. The estimated
top-eight set changed by one expert on 20/2400 layer–row pairs. The median
original gap between ranks eight and nine was 0.00081 on changed pairs
versus 0.03577 overall. Rounding only the final scores to FP16 with ties
broken by expert index changes the count to 40. Treat both counts as
sensitivity estimates. The model did not return routing decisions.

At long-prompt row 78 in L7 the estimated original gap was about
0.000007. This is a useful stress input for comparing actual router
implementations. It does not establish a device-side switch at row 78.
Keep the whole W8 M1 replacement diagnostic.

## Targeting the slowest attention stages

New four-card generation, W8A16 decoder and W6A16 vocabulary, C512,
greedy, one request at a time, 16 outputs. Widen only L3 and/or L7
attention to M4 during Prefill. DeltaNet and all Decode layers use the
original M1 path. The two additional graphs use cores 5 and 6 of the
first card. Keep 39 rows in flight, depth eight after both candidate
workers while the extra graphs are loaded and depth one at ordinary
boundaries. The plain M1 control uses depth one throughout. Idle
versus plain therefore includes both placement and queue effects.
The later [passive residency controls](qwen4-contention.md#passive-residency)
vary these independently and remove the extra resets.

| Resident / active M4 layers | TTFT s, 96 / 384 | Wall s, 96 / 384 | Output tok/s | Post-first tok/s | Reset s |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 4.136 / 15.003 | 9.637 / 20.503 | 1.660 / 0.780 | 2.727 / 2.727 | 0.354 / 0.365 |
| L3 + L7 / idle | 4.352 / 15.929 | 9.888 / 21.481 | 1.618 / 0.745 | 2.709 / 2.702 | 0.429 / 0.424 |
| L3 + L7 / L3 | 4.354 / 15.486 | 9.910 / 21.010 | 1.615 / 0.762 | 2.700 / 2.716 | 0.425 / 0.431 |
| L3 + L7 / both | 4.282 / 15.035 | 9.814 / 20.581 | 1.630 / 0.777 | 2.712 / 2.705 | 0.428 / 0.428 |

Means use four clean runs per length for ordinary M1 and two for each
other arm. Trace and audit passes are excluded. Setup rose from 154.00
to 159.77 s. Free memory at ready fell from 2761.00 to 2284.26 MiB on
card 1. All 34 requests matched the control IDs for the respective prompt.
The repeated wide prefix rows and restored KV matched the independent
M4 replay. Convolution and recurrent state were repeatable across resets.
This does not establish bitwise M1 equivalence or held-out accuracy.

The 384-row trace shows why targeting L3 alone did little. L6–7 remained
at 38.95 ms/row. With both workers widened, L2–3 and L6–7 went from
37.94 / 38.01 to 22.43 / 22.87 ms/row. L18–19 then took 37.48, L38–39
37.21 and L10–11 36.95. First release at L6–7 moved from 101 to 243 ms.
Restoring state at the two wide workers took 46 and 44 ms, overlapping
the drain. Neither local saving transfers directly to TTFT.

Activating both resident graphs improved long TTFT by 5.6% against
idle. Against ordinary M1 the long TTFT ranges overlap (14.900–15.223
versus 15.021–15.049 s) and short TTFT rose 3.5%. Including reset, the
mean request cost increased by 0.250 and 0.141 s before amortizing setup.
Retain ordinary M1. The [earlier four-worker screen](qwen4-phase-scaling.md#four-card-measured-screen)
was a separate series with a different baseline.

## Evidence and safety

The initial series took about 24 minutes through release. Local evidence under
`.cache/rk1828/` is indexed by `ordering-check-4EBuYUx6/README.md`.
See `graph-design-etqmwPCs` for projection, boundary, matched captures
and crossing measurements. The first long partial-join comparison
dereferenced a missing host reference after writing its results. Preserve
both halt markers and never resume that queue. See the local incident
ledger. A fresh locked audit preceded the corrected control-first runner.
Only completed runs appear in the tail table. See `ordering-check-4EBuYUx6`
for the corrected contracts, numeric, delta and joint measurements.
All four cards released, PCIe counters 0/112 and CMA failures unchanged at
33. Follow the [board rules](../deployment/inference-roadmap.md#before-any-future-board-work)
before any future access.

The follow-up is indexed by `chunk-audit-Cpmz2FC7/README.md` under
the same cache root. A device input descriptor check rejected a small
buffer before use. The fresh replay reserved the required space. Both
orders released all four cards with clean PCIe counters and unchanged
CMA failures. That comparison covered only local replays.

The later reuse, routing and selective placement study is indexed by
`reuse-routing-CyXQPE45/README.md` in the same cache. Preserve the
four-output gate mismatch, both compiled controls, the per-layer state
and score comparisons, and the two generation runs. The selector graphs
are separate row-specific variants. The last delayed release returned
5083.70 MiB on each healthy card, with zero PCIe errors and no increase
from 33 CMA failures. Use fresh supervision for any replay.
