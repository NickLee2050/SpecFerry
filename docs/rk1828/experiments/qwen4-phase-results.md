# Qwen4 phase scaling on RK1828

> **摘要**　第4至7层的固定历史回放用于拆分因果Prefill、状态交接和Decode用时。四卡部分包含预测值，不能当作完整生成的实测结果。

These are the original four-layer experiments. For subsequent work see
the [evidence map](qwen4-phase-scaling.md) and [live four-card
comparison](qwen4-phase-handoff.md#live-selective-prefill).
The two phases have different constraints. Prefill can use the known prompt
to amortize projections and attention. Decode must finish a single position
through all layers before it knows the next input.

## Measurement boundary

- Model and placement were Qwen4-9B-A3B W8A16, C512, layers 4–7 on the first
  RK1828. The two workers used NPU cores 3 and 7, CPU affinity 4–7 and a
  one-slot queue. In the serial control both stages ran in order. Decode
  used the original four-thread host team. Each Prefill worker had at most
  one simultaneous FP32 recurrence. RKNN3 graph durations include SDK waits.
- The 96-row dinner prompt used the actual W8 output of layer 3. Rebuild
  history at positions 0–95, then consume 15 recorded inputs at 96–110.
  The other inputs are prefixes of one 384-row email trajectory with layer-3
  rows computed by the BF16 reference. They test length, tail behavior and
  continuation with fixed inputs. They are not separate generated answers.
- Check the complete layer-7 output against the serial counterpart after
  every collection. Compare the three convolution and recurrent states and
  the occupied KV, including the first continuation and the final position.
  Repack the two heads of the original C128 archive separately when moving
  them to C512. The unused entries must be zero.
- Report warm medians. Screening used three uninstrumented collections.
  Host instrumentation ran between clean collections. Model preparation,
  reset, tensor audits and file IO were outside timing. The window includes
  the necessary port transfers, CPU work, graph calls and handoffs.
  The two-worker timestamps describe host-visible arrivals and completions.
  They cannot establish device-internal overlap.

## Prefill dataflow

```text
L3 rows --> [ L4 + L5 on core 3 ] --> queue --> [ L6 + L7 on core 7 ] --> L7 rows
                DeltaNet x 2                       DeltaNet, attention
DeltaNet       M4/M8 projection --> ordered FP32 update --+
                                --> 4/8 original M1 gates +--> M4/M8 residual and MoE
Attention      four causal queries --> read both new K and V --> append --> next group
```

M is the number of rows in a graph. B is the number released in one
handoff. With M8, layer 7 processes two M4 groups and the second sees all
the first group's KV. The CPU helper owns its state, receives a projection
buffer and returns the mixer output. The graph owner can evaluate the
independent injection gates during that computation. No device handle
crosses a thread boundary. All three DeltaNet layers retain the original
M1 gate arithmetic. The old direct M8 injection and dynamic suffix remain
excluded.

### Why the first M4 result was discarded

The first attention core produced a 25.0% relative key error against FP32.
All 5,719 changed elements against the M1 control were in rotary channels.
Values were bitwise equal. Reconstructing the rotation was consistent
with a cosine close to one, while the sine followed the expected angle.
Explicitly multiplying each rotary half removed the compiled `exRoPE`
operation and preserved `exSDPAttention`. Key error fell to 0.50%.
This intervention isolates a problematic lowering without establishing
its precise cause inside the SDK.

A device check replaced position 5, 6 or 7 with another real input after
four rows of history. Each modified row changed its own output. All earlier
outputs and KV stayed byte-identical. The host mask test also checked all
509 legal block starts. Reading both K and V before either write is
required by the bridge.

## Accuracy and routing

Relative L2 divides the norm of the error by the norm of the reference.
The 904 tested rows include overlapping prefixes. Every wide result is
diagnostic. Matching its own serial execution verifies the schedule,
while agreement with the original M1 path is a separate question.

| Dinner, 96+15 rows | M1 | M4 | M8 with causal M4 |
| --- | ---: | ---: | ---: |
| All 111 rows vs FP32 from the same L3 inputs | 1.067% | 1.053% | 1.163% |
| First 96 rows vs W8 M1 | — | 0.197% | 0.601% |
| Last 16 rows vs W8 M1 | — | 0.180% | 0.181% |
| Largest single-row error vs W8 M1 | — | 1.539% at 63 | 3.820% at 18 |

For both widths the first DeltaNet layer retained bitwise convolution
and recurrent states. Differences appeared after the wide suffix.
At position 63, replacing the eighth expert by the ninth in the FP32
layer-6 control closely fit the observed difference. At layer 7 the
difference between widths was concentrated at positions 18, 77 and 82
(98.84% of squared error). These are indirect fits. Native routing IDs
were unavailable. The earlier layer-4 tie at 108 did not explain this run.

The largest M1-relative row error on the long trajectory was 5.46% at
365, despite an aggregate 0.45% over 399 rows. The 93-row tail required
one M1 row after M4 or five after M8. The M8 continuation changed most
at 100. The M4-to-M8 error there grew from 0.028% at layer 5 to 2.986%
at layer 6 and 4.363% at layer 7. This cannot be attributed solely to KV
history. Replaying dinner's 15 continuations in FP32 with only the wider
model's KV substituted changed outputs by 0.060–0.065%. Substituting only
the recurrent and convolution states changed them by 0.005–0.006%.

The 4,096-way readout probe agreed with M1 on 79/80 and 80/80 checked
positions for M4 and M8 respectively. It is a restricted proxy. Neither
the final vocabulary nor layer-39 states were available in this replay.

## What produced the Prefill speedup

The first comparison is **serial** through the two workers' operations.
It separates graph width from overlapping different rows between workers.
The 96-row input and subsequent 15 rows are the same in every comparison.

| Serial operations on 96 rows | L4–5 ms | L6–7 ms | Wall ms | Capture + restore ms |
| --- | ---: | ---: | ---: | ---: |
| M1, paired | 1,403 | 2,141 | 3,553 | 0 |
| M4 throughout | 1,092 | 915 | 2,015 | 44 |
| M4, CPU update behind gate calls | 900 | 805 | 1,706 | 42 |
| M8 and M4 attention | 884 | 805 | 1,688 | 44 |
| M8, CPU update behind gate calls | 666 | 704 | 1,370 | 42 |
| As above with grouped gate outputs | 628 | 680 | 1,309 | 41 |

Columns are independently calculated medians. Neither switching column
includes a cold graph reload. The total includes all four layers' work.
The 93-row control takes an M1 tail after 92 or 88 rows. With overlapping
CPU work, the tail costs about 36 or 188 ms respectively.

- Changing only the three projections was insufficient. With equal eight-row
  messages and the same extra resident graphs, the original stages took
  about 3.96 s. M8 projections with original gates and M1 suffixes took
  about 4.31 s. Borrowing the gate output reduced this to about 4.06 s.
  All three retained the same outputs and state. A layout that still pays
  the per-row suffix calls forfeits much of the opportunity.
- Executing the independent CPU update during gate calls preserved all
  captured tensors of the corresponding width on the five trajectories.
  With M8 this reduced the measured 96-row time by 19%. The remaining
  host submit and join times were below 1% of the serial total for the
  four aligned inputs. The computation still occurs. For comparison,
  the same native CPU object on 64 consecutive layer-0 rows required
  4.03 ms per eight updates, or 4.48 ms including FP16 conversions.
  The four-layer M8 run with intervening gate operations spent 11.3 ms
  per eight updates per layer. The continuous arithmetic microbenchmark
  cannot substitute for the latency on this path.
- Grouping the gates reduced graph calls per 96 rows from 384 to 132.
  Exposed CPU waits grew as the independent NPU portion shortened.
  Last-16 error against M1 grew from 0.181% to 0.377%. A prior gate audit
  found 643/1,152 different scales with all 62 saturated zeros preserved.
  The extra 4% time reduction does not justify prioritizing this version.

### Switching banks

See the [resident comparison](qwen4-phase-handoff.md#resident-four-layer-measurements)
for the subsequent same-card test with disjoint core sets, and the separate
teardown cost and offline KV layout check.

A wide-only bank is about 872 MiB and M1 about 875 MiB when counting graph
and weight files with a small host allowance. The original diagnostic
used a 1 GiB constant budget and closed every wide graph before
loading its M1 counterpart. In the measured four-layer diagnostic this
added **16.13–16.21 s** once per change, separate from the roughly 40–48 ms
to capture and restore the state. None of the tested inputs amortizes
this reload. The resident replay removed it for layers 4–7. The later live pilot also avoided reloading L6–7. Per-core
placement, card DDR and the factory CMA pool remain separate constraints.

A smaller co-resident alternative fits by keeping the original M1 residual
and MoE graphs. With the unused wider projections present, its control took
3.84 s. Corrected core-only M4 attention took about 3.27 s plus 35 ms to
switch. Combining the wider projections and borrowed M1 gates took about
3.23 s plus 35 ms. The original checkpoints, KV and last 16 outputs matched
exactly, but 7 of the first 96 rows differed. Full-trajectory relative L2
was 0.00245%. The first difference at position 23 would escape a test of
the continuation alone. Compare also to the lighter 3.55 s M1 control.

The M1 and M8 suffix files for layers 4–6 differ in length and contents.
See [weight memory limits](qwen4-phase-handoff.md#what-the-previous-switch-measured)
before assuming any aliasing. The earlier [shared-shape suffix](../deployment/qwen4.md#eight-row-deltanet-prefill-on-w8a16)
returned nonfinite M1 values and remains on hold.

## Two actual Prefill workers

One worker processes layers 4 and 5. The other processes 6 and 7.
Both own their graphs. Each receives a host buffer and returns its
ownership only when its work finishes. Below, **wall** ends when the second
worker completes the final group. The first release shown is the first
group at the output of the second worker. Both measures exclude bank changes.
A speedup against the serial sum would double-count the effect of pipelining.

| 96 inputs, three clean trials | First release ms | Wall ms, median (range) | Relative to M1 B1 |
| --- | ---: | ---: | ---: |
| M1 B1 | 37.5 | 2,370 (2,344–2,423) | 1.00× |
| M1 B4 | 161.8 | 2,335 (2,335–2,347) | 1.01× |
| M1 B8 | 317.2 | 2,375 (2,345–2,399) | 1.00× |
| M4 B4, concurrent state update | 78.9 | 1,011 (1,003–1,037) | 2.34× |
| M8 B8, concurrent state update | 131.3 | 847 (840–859) | 2.80× |

Increasing B alone is ineffective. M1 B1 held the right worker busy for
about 2,355 ms and blocked the producer for about 800 ms in the median
collection. M4 reduced the right worker's time to 911 ms, moving the
limiting work to the left at 978 ms. M8 brought them closer at 731 and
794 ms. Traced wall times differed by −1.55% to +1.53% from the means
of the neighboring untraced 96-row runs. These are host timers, not an
unperturbed device trace.

| Prompt rows | M1 B1 ms | M4 B4 ms | M8 B8 ms | M8 speedup |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 1,601 | 686 | 575 | 2.78× |
| 96 | 2,370 | 1,011 | 847 | 2.80× |
| 192 | 4,722 | 2,016 | 1,675 | 2.82× |
| 384 | 9,350 | 3,957 | 3,268 | 2.86× |

The 64, 192 and 384 branches shared a byte-identical prefix for a given
width. The two-worker output and final state matched the corresponding
serial executions. This measurement covers one queue, one card and two
active workers. The 20-stage pipeline has substantially more contention
and a longer delay before it can deliver the first result.

### Reverse-order qualification

The decision uses **ten untraced samples per cell**. Run M1, M4, M8,
then M8, M4, M1, with five clean trials and one trace per load and input.
Use the median of all ten measurements of a width. In every pass the
complete output, KV and DeltaNet state matched the corresponding serial
prefix of that width.

| Inputs | M1 ms (range) | M4 ms (range) | M8 ms (range) | M4 / M8 speedup |
| ---: | ---: | ---: | ---: | ---: |
| 96 | 2,422 (2,336–2,458) | 1,040 (987–1,071) | 859 (829–881) | 2.33× / 2.82× |
| 384 | 9,464 (9,348–9,614) | 4,012 (3,968–4,154) | 3,303 (3,244–3,337) | 2.36× / 2.87× |

The exact M1 graph substitutions below also passed the two-worker check
on all four aligned lengths. In a separate three-clean-trial screen the
96-row median was 2,135 ms (2,104–2,193), and 384 took 8,543 ms. Relative
to the pooled M1 controls above these are 1.13× and 1.11×. The graph
substitution is the fastest **bitwise-matching** two-worker path here.

For 96 rows, sum service across both workers, then divide by 96. The two
trace means in ms per input position explain the change in work. Their
sum includes time that overlaps on different workers. The attention column
includes both mixers and the last MoE on M4 and M8. On M1 these remain in
the pre and suffix columns. Each DeltaNet M1 gate runs within its projection.

| Width | Pre | Extra gates | Suffix | Attention | All graphs | IO | Exposed CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 | 6.16 | — | 10.91 | 7.26 | 24.33 | 11.44 | 5.51 |
| M4 | 1.57 | 2.42 | 3.87 | 2.62 | 10.48 | 10.15 | 0.14 |
| M8 | 0.84 | 2.24 | 2.36 | 2.62 | 8.05 | 7.80 | 0.06 |

Tracing shifted the observed wall time by −5.30% to +3.96% at 96 rows
and −1.26% to +1.61% at 384. On M8, 288 of 384 graph calls and 576 of
1,008 port calls belong to the original injection gates. Each DeltaNet
layer supplies the hidden input again to the gate and residual. This
duplicates 96 KiB of logical uploads per row across three layers. Measure
whether the producer can supply both consumers directly without exposing
the CPU update. Call counts alone cannot specify time saved.

## Four-card Prefill forecast

**Historical estimate.** This model accelerated both DeltaNet-only
and mixed workers. The [later screen](qwen4-phase-scaling.md#pipeline-screen)
changes only the mixed workers on the joined M1 control and prices their
actual release pattern. The 2× case below requires a different design.

The original 20-stage replay used the original handoff gaps, one-slot
links, 39 admission credits and separate busy-time ratios for the two
worker types. The baseline reproduces
the original 96-row trace. For 384, cycle the ordinary rows and keep the
final prediction once. The measured 384-input baseline on separate prompts
was 17.789 s. The table is a **schedule estimate in seconds**, excluding
any switch. Each pair of values is M4 / M8.

| Inputs | M1 replay | Both ends unchanged | Only final head row protected, front intact | Same, front evenly split |
| ---: | ---: | ---: | ---: | ---: |
| 96 | 4.952 | 5.266 / 6.130 | 4.734 / 5.451 | 3.204 / 3.968 |
| 384 | 17.634 | 17.218 / 18.141 | 15.387 / 16.192 | 8.645 / 9.385 |

M8 completes its first group after 130 ms in the real two-worker test,
versus 79 ms for M4 and 42 ms for M1. Each following worker also needs
a full group. Under the screening ratios, alternating M8 DeltaNet workers
with M4 attention workers cost 5.565 s at 96 inputs versus 4.709 s for
uniform M4. Sending half of each block earlier is ineffective while the
consumer still needs the other half. A smaller graph must be able to begin
work on the earlier rows.

Only the optimistic M4 case at 384 crosses 2×. It requires both halves
of the input stage to sustain about 19 ms per row, the last worker to
speed up on all ordinary rows, and the measured ratios to survive under
load. The two test orders project 8.641 and 8.686 s. The pooled case
leaves **172 ms** of the 8.817 s half-time budget. One warm transfer
interval adds about 48 ms. Ten serialized transfers would add about 475 ms
if charged on the same critical path. The cold load fails by seconds.
Even if the input stage were free, the screening replay at 96 still took
about 2.98 s at M4. The two-worker speedup is insufficient on its own.

## Decode with the original arithmetic

The first layer in an adjacent DeltaNet pair already lent its output to
the next layer. A host round trip was therefore absent in the reference.
The new graph combines the layer-4 residual and mixture of experts (MoE)
with the layer-5 projection. It returns the residual, projection and four
injection scales. Only the residual needs 256 KiB of backing for the
existing device binding. There are still two ordered FP32 host updates.

The compiler's exported graph has 56 tasks instead of 60. Transposes fell
from six to three. The 13 matrix products, normalizations, top-eight router,
selected experts, shared path and reduction remain. Changing just the
residual shape left its task count unchanged. Adding this shape change to
the combined graph produced identical compiled files, so there was no
independent combined layout to benchmark.

At layer 7 the original graph returned C512 key and value tensors but the
ranged reader already fetched just two heads of each. The new core returns
only the current K and V. Useful host data stay at 2,048 bytes, obtained
in two calls instead of four. Each call covers both heads of one tensor.
The packed input still needs 16 KiB of stripe updates for the two tensors.
This counts the explicit write ranges. The SDK can move aligned storage,
and the graph still computes full attention with the original history.

### Complete four-layer timing

Run control, candidate, candidate, control with a fresh load each time.
The candidate combines the layer-4/5 graph and the current-row layer-7
core. Each load had one warmup, five untraced collections and one traced
collection between clean runs. Build 96 rows and use the resulting state
for the following 15. No graph switch or history reload is needed.

| C512, ms | Original M1 | Combined M1 |
| --- | ---: | ---: |
| Decode step, forward order | 36.31 (35.24–37.98) | 33.26 (32.90–33.72) |
| Decode step, reverse order | 36.51 (34.66–37.74) | 33.45 (32.56–35.42) |
| Decode step, pooled clean collections | 36.41 | **33.34** |
| First step after Prefill, pooled | 36.57 | 33.36 |
| Serial Prefill, pooled | 3,582 | 3,292 |
| Graph calls per step | 9 | 8 |
| Synchronous graphs, mean of two traces per arm | 23.88 | 21.95 |
| Explicit IO, same traces | 8.71 | 7.83 |
| FP32 update and conversion, same traces | 4.08 | 3.60 |

The pooled value is the median of ten **means over 15 steps** per arm.
The 3.06 ms saving is an 8.4% latency reduction or **1.092×** speedup.
The two orders agree in direction. Single collection ranges overlap in
the reverse order. Trace perturbation was −3.72% to +0.19% for Decode.
Separate tracing includes extra synchronization in the fixture checks.
Do not sum trace differences to reproduce the untraced saving. The FP32
update implementation did not change.

Across five prefix lengths the combined M1 path matched the
original in all 140 saved tensors, including all 904 forced output rows,
convolution and FP32 recurrence, both KV heads and continuation checkpoints.
The 96-row test additionally checked the original W8 fixture on every pass.
On the other four prefixes the 15-step medians changed from 35.74–37.29
to 33.35–34.04 ms. Only layer 3 inputs were forced. Changes to layer 7
would affect the next layer in generation.

### Which operations changed

For the ordered graph timers, take each graph's median over five traced
continuations at 64, 93, 96, 192 and 384 inputs. The two middle graphs
took 2.747 + 1.495 ms separately and 3.754 ms after joining. The layer-7
core fell from 7.104 to 5.860 ms. The other three residual/MoE graphs
still occupied about 8.18 ms, and the other pre graphs about 4.12 ms.
These are whole calls, including SDK waits. They do not time individual
expert matrix multiplications.

The initial single-change controls used the same 96+15 trajectory.
Starting from a matched **frozen** prefix, the original control took
36.80 ms/step, the joined pair 35.08, current KV 34.58 and both 33.88.
With native history, these screening medians were 36.23, 33.67, 34.24
and 33.93 ms. The studies used three to five clean repetitions and
different loads. The combined result above has stronger order controls.
There is no evidence for adding the two isolated savings.

Joining both layer-7 mixers and MoE to attention as well reduced the
screening median to **31.34 ms/step**, with a 0.172% difference over the
last 16 hidden rows. The original and optimized schedules must agree
on more than timings. This faster version stays diagnostic.

## Carrying wider history into the faster M1 pair

Apply both exact M1 changes after the M4 or M8 run. Compare each case
against the original M1 consumer of **the same wider prefix and state**.
For each width, 159 saved tensors across the five inputs matched bitwise.
This includes the M1 remainder at 93 rows. The comparison isolates what
the Decode changes add. It does not remove the earlier wide arithmetic
differences.

| Rows | Serial prefix | Capture + restore ms | M1 remainder ms | First Decode ms | Mean step median ms | Window excluding reload s | With one measured reload s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 93 | M1 | 0 | 0 | 34.27 | 33.35 | 3.676 | 3.676 |
| 93 | M4 | 40.27 | 35.93 | 34.29 | 32.97 | 2.248 | 17.289 |
| 93 | M8 | 40.40 | 178.11 | 34.48 | 33.61 | 1.980 | 17.149 |
| 96 | M1 | 0 | 0 | 31.73 | 33.99 | 3.800 | 3.800 |
| 96 | M4 | 41.69 | 0 | 35.00 | 33.61 | 2.286 | 17.326 |
| 96 | M8 | 40.76 | 0 | 33.56 | 33.22 | 1.939 | 17.108 |
| 384 | M1 | 0 | 0 | 36.60 | 33.82 | 13.669 | 13.669 |
| 384 | M4 | 42.24 | 0 | 34.90 | 33.48 | 7.517 | 22.557 |
| 384 | M8 | 42.42 | 0 | 32.39 | 33.85 | 6.112 | 21.281 |

The last two columns are **estimates from measured segments**. For the
measured cost of an idle second bank, use the [resident results](qwen4-phase-handoff.md#resident-four-layer-measurements).
The estimates combine serial Prefill, state transfer, any real tail and all 15 ordered
Decode steps, with the first step counted once. Each process built all
prefixes before switching, then used each saved history for its own
continuation. Match samples by pass index before taking the median.
Only the last column charges a full bank change to each independent
request. The faster M1 bank loaded in 15.04–15.17 s after releasing the
wide graphs. This still exceeds the entire saving. For example, the
384-row M8 window can afford at most 7.56 s of extra loading to break
even. With complete groups the switch may follow the first prediction.
For a 93-row prefix it must occur before the final prompt row.

The co-resident control with joined M1 and only a wider attention core
used 946,964,880 bytes of constants including the conservative allowance.
In five clean trials its matched M1 control took 3.305 s for 96 rows and
33.50 ms per Decode step. M4 attention took 2.992 s plus 35 ms to switch
and 34.54 ms per step. It reproduced the seven differing rows at
23, 33, 39, 62, 63, 83 and 91. Keeping the smaller attention graph ready
eliminated the cold load, but the remaining benefit and accuracy did not
qualify this path for generation.

## Four-card Decode budget

These thresholds use the original paired C512 trace. The [joined and
compact profile](qwen4-phase-handoff.md#optimized-worker-profile)
has a different step cost and endpoint budget.

The [complete C512 baseline](../performance/context-scaling.md#four-card-capacity-cost)
was 4.865 s TTFT and 397.67 ms per step (2.515 tok/s) on 96/16.
Those historical untraced controls bracketed a 398.33 ms step trace.
Extrapolating the 1.92 ms graph-only saving to nine eligible interior
groups gives 380.35 ms, or **2.63 tok/s**. Repeating the entire 3.06 ms
saving gives 370.10 ms, or **2.70 tok/s**. These are sensitivity cases,
not confidence limits or measured full-model rates.

The first and last two-layer stages plus non-stage time account for
59.59 ms in the trace. The remaining nine four-layer equivalents
have 15.47 ms each for 2×, or just 4.49 ms for 10 tok/s. For 10×, the
endpoints alone already exceed the 39.77 ms step budget. Making all
visible IO free would leave 311.01 ms, at most 1.28× under unchanged
execution. Holding endpoints and other work fixed, the original interior
graph and IO time must fall from 308.10 to 108.61 ms for 2×. Even the
new block takes 33.34 ms versus its 15.47 ms allowance.

The next Decode comparison should time the same attention core and
residual/MoE calls with fewer host round trips and more useful work per
call. Preserve the linked residual and expert accumulation order. Judge
the complete four-layer step and then the endpoints. Eliminating just the
three remaining standalone residual/MoE calls would save only about
8.18 ms in this block, short of the 17.87 ms required.

## Reproduce the exact block control

Use the existing [build and deployment checks](../deployment/qwen4.md#board-build)
and [device gates](../deployment/inference-roadmap.md#before-any-future-board-work).
The following are argument templates for a **fresh supervised run**.
Do not restart past queues. The archived compiled files are sufficient
to repeat the measurements.

On the x86 host with the SpecFerry environment and matching compiler, the
optional export commands take a verified two-graph DeltaNet tree, a
checkpoint and separate fresh output directories.

```bash
mod=tools.deploy.export.rk1828.qwen4
python -m "$mod.delta_pair" "$delta_source" "$out/pair" --layer 4 --compile
python -m "$mod.causal_attention" "$checkpoint" "$out/core" --layer 7 --rows 1 --compile
```

After verification, use the respective `w8a16/` outputs as the
`post4-pre5/` and `current-kv/` subdirectories of the replacement
directory, each with `model.rknn` and `model.weight`. The row directory
holds `layer-03.f16` and `layer-07.f16`, each 111 × 8,192 FP16 values
ordered by position. Preserve the original 15-row fixture and dinner IDs.

```bash
control=("$package512/package.tsv" "$dinner_ids" 16 --replay-block "$fixture"
         --attention-kv ranged --prefill-pipeline 1 --device-rows --workers-per-card 4
         --ranged-hidden --prepare-attention --overlap-kv --delta-threads 4
         --replay-window "$rows")
candidate=("${control[@]}" --joined-graphs "$replacement")
```

Run the release generator with one argument array at a time. The four-worker
option selects the existing block diagnostic entry. Inside this replay the
two adjacent pairs use their placement from the 20-stage plan. The exact
window runs the pairs serially. It deliberately excludes wider graphs
and normal generation. The new flags do not select a different model by
default.

Local evidence is indexed in `.cache/rk1828/phase-scaling-G99uYSNj/README.md`.
It includes the exploratory Rust runner, graph exports, fpga02 preparation,
the clock and deployment checks, all timing logs and state comparisons.
One early attention run was rejected by the host readiness check. A later
host script edit interrupted a delayed check after an M1 process exited.
A separate locked observation verified release. A new frozen controller
repeated that control and all qualified runs completed their delayed
checks. Keep the original stop markers. Neither incident is a timing sample.
