# Faster four-card Qwen4 Decode with paired device rows

> **摘要**　19对相邻层直接交接后，四卡Decode从2.692提升到2.828tok/s。该结果来自特定放置，原厂Session的故障路径仍暂停。

The [subsequent four-card qualification](../performance/context-scaling.md#qualification)
covers supervised paired W8 generation after reboot. The separate two-layer
Session is still on hold. Read the [release status](#decision-and-outstanding-checks)
and the local recovery ledger before using the board.

## Result

On the pruned Qwen4-9B-A3B model, directly forwarding **19 adjacent layer
pairs** reduced median single-request Decode latency from **371.445 to
353.564 ms** (−4.81%). Decode rose from **2.692 to 2.828 tok/s** (+5.06%).
Time to first token dropped 8.55% and generation wall dropped 6.53%.
The change reuses the W8A16 model and W6A16 vocabulary head on four RK1828
cards. It is opt-in. The default and the previous four-link schedule remain
available. The gap to 10 tok/s is still large. That target requires a further
71.7% reduction from the new step time.

## Four-card acceptance

Use one request at a time, 96 input and 16 output tokens, C128, one valid
row at a time (M1), five workers per card and RK3588 CPUs 4–7. The same
Release binary ran four fresh processes in the order shown, each with three
untraced requests after setup. Stopwatches for setup and reset are separate.
TTFT means time to first token. Output rate is 16 / generation wall. Decode
rate is 15 / (generation wall − TTFT). Aggregate each metric independently.

| Process | Requests | Setup s | Reset s | TTFT s | Wall s | Output tok/s | Decode tok/s | Decode step ms (range) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control A | 3 | 177.837 | 0.106 | 5.175 | 10.755 | 1.488 | 2.688 | 371.963 (370.237–373.812) |
| Paired A | 3 | 177.299 | 0.108 | 4.720 | 10.016 | 1.597 | 2.841 | 352.005 (350.929–355.458) |
| Paired B | 3 | 176.981 | 0.107 | 4.729 | 10.058 | 1.591 | 2.823 | 354.274 (352.854–356.420) |
| Control B | 3 | 177.434 | 0.105 | 5.164 | 10.737 | 1.490 | 2.694 | 371.175 (370.380–371.715) |
| Control, pooled | 6 | 177.635 | 0.105 | 5.166 | 10.738 | 1.490 | 2.692 | 371.445 (370.237–373.812) |
| Paired, pooled | 6 | 177.140 | 0.108 | 4.725 | 10.037 | 1.594 | 2.828 | 353.564 (350.929–356.420) |

Step latency improved by 5.37% in the first comparison and 4.55% in reverse
order. Even the slowest paired request beat the fastest control. The previous
[accepted schedule](qwen4-decode-followup-results.md) measured 2.683 tok/s
in an earlier campaign. The new comparison uses fresh controls. See
`full-requests.tsv` for every request and `full-requests.json` for the gates.

Both schedules used the same model files. The 39/2
diagnostic compared all 800 stage-end hidden rows and the state after
positions 38 and 39 against the archived five-worker reference. The logits,
per-layer embedding (PLE) history, convolution, FP32 recurrence, masks and
valid packed and dense KV were finite and bitwise identical. The 16 generated
IDs of each of the 12 performance requests matched the BF16 reference.

On 107/16 the new path took 5.166 s TTFT and 10.440 s in total
(1.533 tok/s output, 2.844 tok/s Decode). The first 15 IDs agree with
BF16. The last ID remains 3172 on the board and 2688 in BF16. The original
and paired implementations agree on that discrepancy.

In a separate two-turn test, replay and retain produced the same eight IDs
per turn. The second turn reused 46 out of 69 input positions and ran 23
new positions. Its TTFT was 1.567 s with reuse and 3.609 s with replay.
Generation wall was 4.047 and 6.091 s respectively. This is a history
check with one request per policy, separate from the placement comparison.

## Borrowing rows across layers

The original five-worker configuration has ten layers per card. Each worker
processes two layers. Only 2→3, 18→19, 22→23 and 38→39 can forward a hidden
row directly. The row has 8,192 FP16 values (16 KiB). A second DeltaNet
layer requires an allocation of 256 KiB for its residual input even though
it reads one logical row.

The paired placement keeps layer 0 on a separate core from the concurrent
per-layer embedding (PLE) projection. The other 19 workers each own a core for
both of their layers. The first DeltaNet in each of nine DeltaNet pairs now
reserves enough space for its consumer's residual. This adds 2.11 MiB of
requested output capacity across the four cards. The SDK tensor descriptors
and logical row sizes stay unchanged. Both consumers borrow the output in
synchronous calls before its owner can overwrite it. The original same-card,
same-single-core, layout and capacity checks still apply. The ten attention
pairs use the existing link.

The 15 additional links remove 15 host reads and 15 uploads per step. The
two-layer workers still exchange rows through the host. The host also still
performs the FP32 DeltaNet update. This change affects communication and
placement, with no graph recompilation or change to expert arithmetic.

### Four-layer prerequisite

The stock replay of layers 4–7 started at 33.497 ms per step. An isolated
replay executable then compared three modes using the same software and
fixture. Each process warmed up and ran five clean collections of positions
96–110, plus a separate instrumented collection bracketed by clean ones.
The second series reversed the order. All returned hidden rows and the
checked recurrent, convolution and valid KV snapshots matched bit for bit.

| Placement and handoff | Forward median (ms) | Reverse median (ms) | Pooled median (range, ms) |
| --- | ---: | ---: | ---: |
| Original four-worker replay | 33.384 | 32.977 | 33.189 (32.428–33.927) |
| Co-locate each pair, keep host transfer | 33.669 | 32.304 | 32.770 (32.021–34.337) |
| Co-locate and borrow both rows | 31.942 | 31.800 | 31.850 (30.912–32.805) |

The 4.0% lower median with device links in this replay warranted checking the
whole model. Ranges overlap. Placement alone moved in opposite directions
between the two orders. The full request below is the acceptance test.

### Where the time was saved

A separate instrumented build passed the 800-row and state checks and
returned all expected 96/16 IDs. It buffered per-worker timings in memory.
The middle traced request averaged 355.768 ms per Decode step, 0.082% above
its two clean neighbors (355.476 ms). Generation wall changed by +0.302%.
The comparison uses the same trace method as the [previous five-worker
trace](../performance/qwen4-decode-gap.md#direct-measurement-of-the-selected-schedule).
These are separate traces. The performance decision uses the clean processes.

| Serial work per post-first step | Earlier control | Paired |
| --- | ---: | ---: |
| Synchronous SDK graph calls | 93 / 228.76 ms | 93 / 229.43 ms |
| Explicit IO | 145 / 106.77 ms | 115 / 87.67 ms |
| Of which, decoder hidden rows | 72 / 51.38 ms | 42 / 32.09 ms |
| Of which, DeltaNet projection and mixer exchange | 60 / 45.08 ms | 60 / 45.32 ms |
| FP32 DeltaNet update and conversions | 33.54 ms | 33.64 ms |
| Other work, gaps and waits | 4.99 ms | 5.03 ms |
| Total, excluding overlapping work | 374.06 ms | 355.77 ms |

The two “Of which” rows are included in explicit IO. The concurrent PLE
projection and the other 87 transfers can overlap the serial path. Synchronous
graph timers include dispatch and completion waits. The hidden-row time saved
is consistent with the 30 eliminated calls. No graph-speed improvement is
evident. The 40 residual and MoE graphs still total 118.38 ms. DeltaNet
projections, suffixes, host updates and their two dedicated transfers total
224.46 ms before hidden-row handoffs. Eliminating every nongraph cost at
the observed graph durations would still leave 229.43 ms, about 4.36 tok/s.

## Official LLM Session

The real layer-3 Session uses C128, W8A16 and a 4,096-logit vocabulary slice.
Its four test embeddings are inputs to a diagnostic network. The SDK receives
a length and an embedding callback. To exercise actual Decode the sampling
callback records logits and selects the next prescribed input row. The SDK
counters must show one Prefill position and three Decode positions or the
corresponding 2+2 or 3+1 split. Greedy IDs are measured before overriding
the input. These checks do not measure generated answers.

The original compiled shapes [1, 128] behave differently for one input row.
A fresh Session on 2, 3 or 4 rows returned 3156, 3437 or 801 as expected.
A fresh one-row request chose 3763 instead of 290. A new Session, explicit
embeddings, a single core, cache clearing and the alternative sampling callback
did not fix the one-row case. The first Decode after a valid three-row prefix
also produced nonfinite logits. A successful SDK call alone misses this failure.

Dropping the mixture-of-experts (MoE) block left a finite one-row failure.
The four retained greedy IDs were 3468, 1387, 509 and 252, the same IDs as
a CPU control passing each original row directly to the mixer and head.
Moving the final row selection or using the SDK's output gathering did not
repair it. These observations do not identify an internal kernel.

Using only the 128-row **compiled** shape with the same logical lengths
changed the result. The real layer including MoE returned 290, 3156, 3437
and 801 in both four successive retained Prefills and a single request with
one Prefill and three Decode rows. The last sliced-logit relative L2 error
was 8.06% against its FP32 reference. All four rows supplied at once still
returned 801 at 5.42%. These are different numerical paths. A [1, 2] control
worked after removing MoE but failed with MoE, and a single compiled size of
two gave all zeros on the latter. Small shapes need independent validation.

The streaming-convolution export now folds the constant initial convolution
state before the vendor pattern matcher runs. The two-layer graph retains
the runtime's control variables and the convolution and linear-attention state
ports. On the original two-shape graph the compiler emitted exConvStreaming,
exLinearAttention and exPagedAttention on real layers 2 and 3. The four-row
Prefill and two retained two-row calls both chose 774. Their last logits differed
by 0.149% relative L2. This is evidence for the combined path only. Resetting
one type of history in the CPU control did not always change the greedy ID.

### Real 96 + 15 input rows

The independent BF16 run reproduced the original 16-token answer. Capture
the inputs of the decoder segment, convert each row to FP16 and compute a
separate FP32 reference for the same segment and vocabulary slice. Each
run supplies the same 96 prefix rows and 15 further rows. The callback's
next ID indexes the fixture. It does not feed the network's greedy prediction
back into the model. The SDK also fetches one more embedding after the final
sample. The first checker rejected this event. The corrected checker
requires that exact terminal ID and verifies 111 consumed positions, 96
Prefill positions, 15 Decode positions and 16 sampled logits rows.

All 16 rows of 4,096 logits must be finite and match the corresponding
first execution bit for bit after each reset. Each timed process contains a
warmup, five clean collections and one instrumented collection between clean
neighbors. Prefix time ends at the first sampling callback. Decode is the
duration from the first callback to the last divided by 15. Host callbacks
and the sliced head are included. FP32 agreement is evaluated independently.

| Layers | Compiled rows | Slice ID matches | Relative L2 | Prefix ms | Per Decode row, ms (range) |
| --- | --- | ---: | ---: | ---: | ---: |
| 3 | 128 | 14/16 | 8.690% | 200.81 | 193.221 (193.189–193.324) |
| 3 | 8 | 14/16 | 8.690% | 403.04 | 33.742 (33.633–33.931) |
| 3 | 8, 128 | 14/16 | 8.690% | 200.90 | 33.830 (33.720–34.070) |
| 2–3 | 128 | 15/16 | 8.419% | 379.30 | 371.345 (371.253–371.360) |
| 2–3 | 8 | 15/16 | 8.405% | 577.54 | 48.343 (48.280–48.381) |

For both successful single-shape versions, layer 3 disagreed with FP32 at
positions 98 and 109. The layer 2–3 pair disagreed at 109. All 16 greedy
IDs were identical across the 8-row and 128-row versions of each fragment.
Forcing a 128-row graph on short input made one incremental call almost as
expensive as the first 96 positions together.

A dual-shape [8, 128] build recovered both the faster layer-3 Prefill and
the shorter Decode interval. Position 95 matches the 128-row graph bitwise.
All 15 subsequent rows match the 8-row graph bitwise. At positions 100, 101
and 108 those two static graphs disagree. The SDK reported the 128-row shape
both before and after the synchronous call. The endpoint queries cannot
show which shape ran at each intermediate position. A [2, 128] build returned
zero logits on its fresh single-row test and failed qualification.

The table uses the first complete five-collection series per configuration.
A second complete process reproduced the layer-3 M8 and [8, 128] results
at 33.776 and 33.883 ms per step. The M8 two-layer reverse series timed
out during shutdown. Its timings are excluded and the two remaining M128
repeats were canceled. The M8 two-layer number is a single successful
diagnostic series. The independent direct four-layer comparison below
completed both orders before the timeout.

### Four consecutive layers with the same input and output

The full-model control saved the W8 hidden rows entering layer 4. Position
96, shared with the existing replay, matched exactly. Using the BF16
upstream rows instead would have changed the FP32 readout ID at three of
16 positions. Both paths below therefore use the **same 111 rows**. The
SpecFerry replay restores the state after position 95 and runs positions
96–110. Its reference states came from that W8 prefix. The Session consumes
all 96 prefix rows before the same 15 incremental positions.

The Session fragment contains three DeltaNet layers and one attention
layer with the actual 48-expert routers, top eight and shared expert.
The sampling callback exposes the last valid 8,192-element FP16 hidden row
as features. No vocabulary head or final mixer is present on either path.
The Session uses the [8, 128] shapes. It starts on a different RK1828 card
and uses its own cache format. The SpecFerry arm uses the paired layout,
M1, four CPU threads for the recurrent updates and explicit KV maintenance.
These are measured software paths with different arithmetic and callback
costs. They do not establish a comparison of individual kernels or complete
models.

| Ordered run | Median ms per incremental position | Range ms |
| --- | ---: | ---: |
| SpecFerry first | 31.108 | 30.768–31.451 |
| Two-core Session first | 61.849 | 61.764–62.100 |
| Two-core Session second | 61.839 | 61.758–61.982 |
| SpecFerry second | 31.186 | 30.887–31.699 |

The independent 96-row Prefill matched the first callback exactly. Both
Session processes reproduced all 16 hidden rows on every reset. The final
row of a joined 111-position Prefill differed from the retained path by
1.467% relative L2. Over the 15 continuations the Session was closer to a
full-history CPU reference (3.79%) than to the same computation dropping
the convolution history (6.35%), recurrent matrices (9.85%), attention KV
(13.39%) or all prior state (18.68%). These distances use the normal CPU
result as the common denominator. This is output-level evidence of history
use. It cannot prove each internal state update.

| 16 output positions vs the same FP32 segment | Hidden relative L2 | Maximum absolute error | Same FP32 readout, relative L2 | Sliced ID matches |
| --- | ---: | ---: | ---: | ---: |
| SpecFerry W8 | 0.734% | 0.00693 | 1.736% | 15/16 |
| Two-core Session W8 | 3.780% | 0.03516 | 7.053% | 15/16 |

Apply the same mixer and 4,096-row projection to both captures outside
timing. At position 96 the reference selected 3727, SpecFerry 3271 and the
Session 3792. Reading the same captures through an independent W8 graph
reproduced each path's FP32 readout IDs at all 16 positions. The W8 mixer
and head alone cost 19.57 ms per 8-row graph call in isolation. Their
partitioning changes when attached to the decoder, so the isolated timing
cannot be subtracted from the earlier Session results.

To remove the card assignment as a variable, both paths were repeated on
0000:01:00.0 in SpecFerry–Session–Session–SpecFerry order. The Session
reproduced all 16 rows from the earlier card bit for bit. The pooled
ten-collection medians on this **same card** were 31.804 ms for SpecFerry
(range 30.183–32.765) and 62.184 ms for the two-core Session (62.129–62.558).
These values refer to the four-layer replay only.

## DeltaNet state residency

### Localizing the accuracy loss

The unquantized layer-0 graph on a fixed nonzero state had 26.7449% relative
L2 error on its updated recurrent state. Rounding just the reference output
to FP16 gave 0.02075%. Isolated replication of 16 query/key heads into 32
value heads produced the exact requested pairs with Tile, explicit Gather
and packed inputs. The zero-state outer product pointed to the key rather
than the value. Exposing intermediate tensors changed the result, so the
final comparison used the normal graph outputs only.

Replacing the sum of squared key components with a dot product against a
vector of ones reduced state error to 0.1075% and output error from 28.97%
to 0.3721%. The result is sensitive to how the key normalization is expressed.
It does not identify a unique faulty compiler pass or establish a general
head-permutation bug.

### Correct transfer and changed arithmetic

The corrected W8 graph exposes matching contiguous recurrent state ports
shaped [1, 32, 16384] and convolution ports shaped [1, 8192, 4]. Restore the
same nonzero history, run 15 steps with explicit host feedback, restore again
and swap the two compatible state allocations on the device. Check a second
device pass without per-step state readback. Each input uses the same
recorded layer-4 hidden row at positions 96 through 110. Device and host
feedback on the same graph matched at every inspected position and after
reset. The hidden row, required synchronization and final state commit are
included in the complete time.

| Layer 4, 15 real positions per collection | Median ms | Range ms |
| --- | ---: | ---: |
| Two graphs and four-thread FP32 host update, bracketing control | 6.602 | 6.112–7.083 |
| One corrected graph, read and upload both states each step | 27.683 | 27.430–28.813 |
| Same graph, exchange device buffers | 9.272 | 9.103–9.645 |
| Exchange FP16 state buffers | 8.241 | 8.136–8.616 |
| Normalize the 16 distinct keys before replicating them | 7.856 | 7.700–8.133 |
| Additional batched matrix multiplies for two state reductions | 8.613 | 8.481–8.831 |
| Two cores, original corrected graph with FP32 ports | 8.117 | 8.012–8.351 |

There are ten clean collections per single-graph variant, five per order.
The two bracketing controls contain 12. The measured state exchange itself
took less than a microsecond in the single-core trace. An explicit round trip
took about 18.4 ms. The selected implementation already avoids these large
transfers by keeping state on the CPU. Against that implementation the early
layout change left a 19.0% penalty. See the layout measurements below.

Even with FP32 ports, every observed recurrent value was exactly representable
as FP16. The smaller ports and moving normalization before replication both
preserved the corrected graph's observed values. The latter also removed a
16 MiB conversion weight. Neither matches the original host path bit for bit.
The first hidden-row difference is element 1 at position 96, with a maximum
absolute error of 0.0004883 over the replay and a relative L2 of 0.04658%.
Against the same Transformers reference the corrected and original paths
have 0.3429% and 0.3465% hidden error respectively. The corrected recurrent
state has 0.4080% error at the first position and 0.4588% at the last.
Keep the existing FP32 host update for whole-model results.

### What the operator profiler showed

On the graph with the key normalization moved before replication, the SDK
reported 6.395 and 6.383 ms for 103 nodes at positions 96 and 108. Four state
layout operations took about 1.76 ms, including a 0.618 ms reshape, a 0.635 ms
transpose and a 0.425–0.429 ms output conversion. The routed MoE feed-forward
operation alone took 1.26 ms. The profiling call itself took 74.1 ms compared
with about 7.0 ms in ordinary execution immediately before and after it.
Use the operator table to guide changes and ordinary replay to measure them.

A 4D activation layout with channels blocked in groups of 16 (NC1HWC2)
allowed both recurrent ports to use the same shape, strides and size.
This removed three operations. The profiled table fell to 100 nodes and
5.253 ms at both positions. The remaining read transpose still cost
0.635–0.636 ms. The original key correction's values were preserved after
unpacking all 15 state updates. Ordinary replay reached 6.773 ms
(6.535–7.156). Storing the value dimension first removed both large
transposes but changed the recurrent arithmetic. It measured 6.692 ms
(6.573–7.031). Both distributions overlap the CPU control.

### Layout controls with the same bridge

Each arm restores the same nonzero state and passes its own host-versus-device
checks. All measurements include the two logical 16 KiB hidden transfers per
step. Reversing the order gives ten timed collections per row.

| Single graph, cumulative changes | Median ms (range) | Reproduces corrected single graph |
| --- | ---: | --- |
| Block recurrent input and output by 16 channels | 6.693 (6.596–6.944) | Yes |
| Also block convolution history and shift via Slice + Concat | 6.349 (6.189–6.427) | Yes |
| Also change the RMS normalization view and retain the old averaging axis | 6.241 (6.073–6.535) | Yes |
| Also move the four-way average to the batch dimension | 7.744 (7.509–8.095) | No |

The last change affects both speed and results. At position 101 the inputs,
history, normalization, gate values and 8,192 gated products were identical.
Only channel 1,731 differed at the first divergent four-way average. The two
FP16 values were −0.23291015625 and −0.2330322265625. This one-step rounding
difference affected 724 hidden components even with the same selected experts.
The state first differed at 102. Each layer input here is fixed externally,
so a changed hidden row at 101 is not fed back as input at 102.

A separate four-channel layout failed to reproduce its own first output at
position 96 after restoring the same history. This happened before the first
buffer exchange. It was excluded from timing. The checker did not retain the
mismatching vector, so its error magnitude is unknown.

The two average operations on the original axes took 31–33 µs together
in the device profile. After the change they took about 1,970 µs. Both
remained on the NPU. Removing six transposes in this variant did not offset
the slower reductions.

### Two adjacent DeltaNet layers

Replay layers 4→5 at the same 15 positions on core 0 with both handoffs.
The original FP32 control captures a fresh intermediate row while checking
all 15 layer-7 outputs and the original first and last states. Each
single-graph variant checks its state and output against its own reference.

| Update and layer link | Complete median ms | Range ms |
| --- | ---: | ---: |
| FP32 host update, hidden row via host | 15.604 | 14.816–15.848 |
| FP32 host update, borrowed row | 13.015 | 12.304–13.650 |
| Blocked on-device state, hidden row via host | 13.465 | 13.268–13.673 |
| Blocked on-device state, borrowed row | 12.848 | 12.554–13.290 |

The hybrid host control reads the first output through a 256 KiB allocation,
then uploads the 16 KiB live row. The resident control synchronizes only
16 KiB in each direction. The gains cannot be compared as identical IO.
The two borrowed-row distributions overlap. The resident two-layer result
differs from the hybrid one by 0.07012% relative L2, first differing
element 2, maximum absolute error 0.000977. It remains diagnostic.

## Why the multicore gain shrinks

### Match the handoff before comparing core counts

For layer 4 keep the nonzero history, positions 96–110, single-core projection
and four-thread FP32 host update fixed. Measure complete collections twice
in opposite order. Each width uses its own validated graph outputs. Replaying
a frozen suffix measures just that graph. Complete times also contain the
projection, host update, transfers, packing and waits.

| W8 suffix placement | Complete median (range), ms | Error vs original one-core row |
| --- | ---: | ---: |
| 1 core, reuse device rows | 6.763 (6.169–7.235) | Bitwise |
| 1 core, transfer scales through host | 7.247 (6.783–8.386) | Bitwise |
| 1 core, host rows, original padded residual upload | 8.803 (8.494–8.973) | Bitwise |
| 1 core, host rows, matched 16 KiB residual upload | 7.411 (7.123–8.762) | Bitwise |
| 2 cores, matched host rows | 6.979 (6.054–7.835) | 0.5291% |
| 8 cores, matched host rows | 6.641 (5.692–7.557) | 0.0408% |
| 1 core, packed host rows | 6.773 (6.137–7.360) | Bitwise |
| 2 cores, packed host rows | 6.126 (5.645–6.403) | 0.5291% |
| 8 cores, packed host rows | 5.700 (5.180–6.320) | 0.0408% |

The frozen suffix took 2.601, 2.050 and 1.628 ms on 1, 2 and 8 cores.
With matched host IO, using eight cores saved 0.770 ms in the complete
layer. Giving up one-core buffer reuse cost 0.649 ms. The latter is about
84% of the former. This ratio of differences of medians is specific to
this control. It does not measure time inside any device barrier.

A new projection returns the scales and projection in a single row. The
host builds one 24,608-byte suffix input containing mixer, residual and
scales. The packed path needs four explicit transfers instead of seven.
It preserves the original outputs at **the same width** and both state
checkpoints. It saves 14.2% on eight cores relative to the unpacked host
path. Compared with the one-core device path the 15.7% lower median comes
with changed arithmetic. It is ineligible for the unchanged-output pipeline.

### Where a numerical difference became a routing decision

The independent single-graph DeltaNet control exposes the router on the
device. At position 108 its one- and two-core feature dumps show the same
first seven expert IDs (25, 33, 38, 3, 2, 8, 39). The last selected expert
changes. Ordinary execution before and after each dump and the dump itself
reproduced the corresponding qualified graph output and state exactly.

| Expert | Single-core score | Sum of two captured partial scores | Two-core stored score | Selected |
| --- | ---: | ---: | ---: | --- |
| 46 | −4.953125 | −4.951171875 | −4.953125 | Single core |
| 34 | −4.95703125 | −4.955078125 | −4.953125 | Two cores |

Rounding the sums to nearest-even FP16 reproduces all 48 observed scores.
These two sums land exactly at opposite midpoints around the same stored
value. The dump confirms the tie and the changed selection. It does not
locate the rounding instruction within the collective or its writeback.
For the separate two-graph path, substituting 34 for 46 in an offline
control gives cosine 0.99978 with the measured change. Direct routing
observations apply to the single-graph experiment. The two-graph path's
aggregate relative L2 drops from 0.5291% to 0.03465% when excluding just
position 108 for diagnosis. The acceptance comparison includes every row.

The router weights are FLOAT16 in this W8A16 model. The input to the
two-core router differs from the single-core input by 0.06466% relative L2.
An offline check crossed both recorded inputs with both reduction orders.
For each input, computing a full 2,048-element dot product and casting once
to FP16 selected 46. Splitting into 1,024-element halves, rounding each half
and then rounding the sum produced the tie for both inputs. Using the actual
input for each graph reproduced all 48 single-core scores, both sets of 48
partial scores and all 48 final two-core scores. Intermediate rounding alone
therefore suffices to explain the change in this example.

### Routing and execution controls

Use the layer-0 router with the same 16 real W8 input rows. A constrained
48-expert router holds eight active IDs fixed by adjusting columns. An
explicit static graph contains eight routed branches plus the shared expert.
It uses the CPU route fixture, including its coefficients, for every row.
Only one original dynamic row has the same complete route. The compiler
folds coefficients into down-projection weights. These static shapes are
cost diagnostics with their own references.

| MoE graph, ms per row | 1 core | 2 cores | 8 cores |
| --- | ---: | ---: | ---: |
| Original dynamic router | 1.949 | 1.405 | 1.058 |
| Constrained router, same 48-expert topology | 1.931 | — | 1.057 |
| Explicit fixed branches | 1.015 | 0.915 | 0.819 |
| Packed into 14 matrix multiplies | 1.016 | — | 0.944 |
| Packed into 7 matrix multiplies | 1.027 | — | 0.758 |

Holding the routes fixed while retaining the dynamic graph barely changes
its graph latency. The compact graph saves 0.061 ms over the explicit version
on eight cores, but complete medians are 1.438 and 1.447 ms with overlapping
ranges. The eight-core suffix has 24 barrier nodes per core and the two-core
suffix has 27. Counts alone cannot explain either difference.

### How the eight cores divide work

For the native layer-0 MoE control, profile six real positions independently.
Use a fresh context for ordinary, profiled and ordinary execution at each
position, plus ordinary 16-row controls on both sides. Each path matches
its own golden outputs. The profiler multiplied call wall by 6.3 on one
core and 278 on eight. The entries below are means of device-reported
operator durations. They do not measure application latency.

| SDK operator time on core 0, µs per row | One core | Eight cores |
| --- | ---: | ---: |
| Routed expert feed-forward computation | 1,243.8 | 240.7 |
| Top-k and expert gather | 159.8 | 146.8 |
| Inter-core communication | 0 | 233.3 |
| All listed operators on core 0 | 1,556.3 | 741.7 |

The expert computation sped up 5.17× on core 0. Reported expert weight
reads went from 24 MiB on one core to 3 MiB on each of eight. Core 0 still
runs top-k and gathers expert inputs. Its 233 µs of communication includes
75 µs broadcast, 71 µs gather, 56 µs reduction and 31 µs scatter. The
other cores reported 346–385 µs each. The core streams can overlap. The
SDK provides no duration for the retained barriers. The clean graph
measurement improved only 1.84× and the complete MoE call 1.55×.

At positions 96 and 108 the layer-0 graphs agree on all 48 router scores,
the selected experts and their coefficients. The routed expert terms
already differ after reduction. Combining adjacent partial sums in a
three-level tree with FP16 rounding at every level reproduced all 229,376
captured intermediate and final values. Accumulating the same partials
in FP32 reduced differences with one core from 8,972 to 6,537 values on
position 96 and from 9,082 to 6,642 on position 108. Moving only the last
reduction to FP32 cannot undo earlier rounding.

Splitting whole experts across two independent contexts also changed
4,139 of 32,768 values, despite keeping the routed and shared branches
and checked weight encodings. No speed claim follows. Finally, an offline
unit-cost simulation on 600 held-out city decisions gave 3.23× for
contiguous assignment, 3.38× for round-robin and 3.25× for a placement
tuned on the dinner conversation. A replica per worker raised that estimate
to 3.65×. These figures omit dispatch, bandwidth and reduction costs.

### Splitting an actual output projection

A 4,096 by 2,048 projection is the first operation in the layer-4 suffix.
Two or eight cores split the input dimension (K), produce partial sums
and reduce them. Splitting the exported weights into two column blocks and
joining their outputs in a two-core graph still led to a K split. This
explicit graph reproduced the native two-core rounding. Both native widths
already diverge from one core at the projection. Relative L2 errors were
0.03488% and 0.04406% on 15 actual rows.

Two separate single-core contexts assigned to disjoint 1,024-column blocks
avoided the reduction. All 30,720 outputs matched the original bits. Parallel
graph wall increased from 0.549 to 0.686 ms and complete latency from 1.171
to 1.424 ms. Duplicating the input transfer and collecting two outputs did
not pay for this batch-one shape.

### A failure specific to compiler-managed column splitting

With `best_perf`, an isolated projection used broadcast, column splits and
gather. Only the first 1,024 of 2,048 values were correct on two cores, or
the first 256 on eight cores. The rest were constant over 15 different inputs.
Full-buffer and range reads matched. Two different finite sentinel patterns
in the output did not survive execution. On the W8 model each core received
a correct input copy. The first observable discrepancy was the product on
nonzero cores. The gathered output reproduced the partial tensors exactly.

On the two-core graph the second half remained constant for x, zero, −x
and x again with both W8 and FP16 weights. All 1,024 values were nonzero
for zero input despite the absence of bias. The profiler listed matrix
multiplication and the expected weight byte counts on both cores. Those
counts cannot verify the addresses or values used inside a kernel. The
independent single-core split passed on the same physical cores 0 and 1.
This narrows the failure to a specific execution path. No latency result
from this failing path qualifies as a speedup.

### Per-core workspace and placement

After reboot, the W8 column-split projection on card 0, cores 0 and 1,
still failed with FP32 output or automatic FP16 workspace allocation.
Setting `user_mem_internal` and binding the two reported workspaces
(20,480 and 15,360 bytes) with `rknn3_set_internal_mem` restored all
30,720 FP16 values, including a reverse-order repeat. The single-core
and two-core explicit-workspace medians were 1.120 and 1.080 ms per row
including transfers. The ranges overlap.

Moving the same two-core graph to cores 4 and 5 left all 15,360 values
in the second half incorrect with either allocation policy. Returning to
cores 0 and 1 with explicit workspaces restored exact output. With eight
cores, explicit buffers recovered only five of eight partitions. Keep
single-core execution as the reference. Treat the working two-core
configuration as a placement-specific diagnostic. These buffers are
device allocations, separate from the host CMA pool. See `memory-*`,
`precise/`, `columns-*`, `remap-*` and `restore-pair/` in the local
`.cache/rk1828/qwen4-decode-recovery-02a6Ooaa/` directory.

## Decision and outstanding checks

Retain the paired-row option for the verified four-card deployment. The
existing defaults, host FP32 state and single-core decoder graphs stay in
place. A faster graph needs to preserve routing and avoid expensive layout
conversions. Treat the independent-expert and state-resident variants as
experiments until they meet the generation and state checks.

The repeated two-layer M8 Session returned all requested outputs but did
not finish closing before its fixed 120 s limit. The process exited with
status 124. One accelerator did not recover its original free memory and
a later readout was unavailable. After reboot a single fresh layer-3 M128
Session reproduced all 4,096 archived logits bitwise. Session destruction
took 2.34 ms. Memory was back at the initialized baseline after 15 seconds.
This test did not exercise repeated cache clears or the two-layer workload.
See the local incident ledger before using the hardware. There is no
confirmed root cause. The four-card generator and the earlier matched
four-layer comparisons had exited and released their resources normally.

The eight-core four-layer Session and layer-3 [4, 128] artifacts compiled
on the development host and were never deployed. A different four-way
reduction layout and the revised layer-5 graph remain unmeasured. No score or
speedup is assigned to these cases.

## Reproduction

Use the [build and fixture variables](qwen4-pipeline-results.md#reproduction)
and a fresh [supervised queue](../deployment/inference-roadmap.md#before-any-future-board-work).
Build the Rust generator with its matching C++ bridge. The following are
workload arguments inside that queue. Supply a fresh output directory.
The original control and the candidate use the same executable.

```bash
common=(--attention-kv ranged --prefill-pipeline 1 --device-rows --workers-per-card 5
        --ranged-hidden --prepare-attention --overlap-kv --overlap-ple
        --device-ple-history --delta-threads 4)
head -n 1 "$conversation" > "$out/first-turn.ids"
for policy in --adjacent-rows --paired-rows
do
    taskset -c 4-7 "$runner" "$package" "$out/first-turn.ids" 2 \
        "${common[@]}" "$policy" --snapshot "$out/state-$policy"
done
```

Stop for state and release checks before the timing series. Each iteration
below is a separate process. The warm model handles three requests after
loading. The final two invocations check the longer prompt and history.

```bash
for policy in --adjacent-rows --paired-rows --paired-rows --adjacent-rows
do
    taskset -c 4-7 "${dinner[@]}" 16 3 "${common[@]}" "$policy"
done
taskset -c 4-7 "$runner" "$package" "$fixtures/dinner.ids" 16 "${common[@]}" --paired-rows
taskset -c 4-7 "$runner" "$package" "$conversation" 8 --conversation compare \
    "${common[@]}" --paired-rows
```

A compiled shape, port layout, core map or SDK change requires requalification.
The optimized options are specific to this W8 package. The previous W4
result and its known disagreement at prediction 11 remain separate.

## Evidence

The raw data are in `.cache/rk1828/qwen4-decode-investigation-7NvibO6B/`.
Its README identifies the fixtures and controls. Each board job has a command, clocks,
status, owner checks, memory, temperatures and kernel records. Compiler inputs,
selected model artifacts, host oracles and isolated experiments are under
`session/`, `delta/`, `states/`, `cores/` and `pairs/`. The supervisor is
bound to this boot and deadline. The Rust generator and C++ bridge in the
project implement the paired setting. Other graph variants remain diagnostics.
