# Adaptive Qwen4-9B-A3B optimization on four RK1828 cards

This is the original experiment protocol. The [completed comparison](rk1828-qwen4-pipeline-results.md#main-result)
used M1 device rows and disjoint core groups. The M8 and conversion designs
below remain proposals. Use the measured settings for new comparisons.

## Goal and preparation

Improve single-request Prefill and generation wall time while preserving correctness.
Complete three valid optimization rounds. Choose each method from current evidence.
The candidate designs below are optional and may be reordered, replaced or abandoned
when a new bottleneck appears. Never require M8 for an unrelated experiment.

Before round 1, prepare only the common code needed to run the control and
candidates, capture timing, compare outputs and release resources. Reuse the
current generator and evidence. Build and establish a contemporary A control.
Do not pre-implement a candidate during preparation. Exclude this phase from T.

Keep a single implementation of each shared operation. Prefer existing C++ kernels
and bridge contracts, Rust graph ownership, scheduling and reusable buffers.
Keep model policy separate from device code. Avoid duplicating a full runner per
variant or adding a language boundary inside a hot loop. Parallelize independent
work with a clear benefit. Preserve dependency order, bounded queues, error
propagation and release. Measure contention and wall time before retaining
additional threads. Keep the same CPU policy for matched comparisons.

Use subagents as needed for independent code, review, offline preparation or
analysis. Assign distinct files and one board owner. Use fpga02 when it materially
helps, for example for x86 graph compilation. Use isolated temporary directories,
preserve existing environments, repositories and evidence, and keep the original
package intact. Validate changed artifacts at deployment. Never replace a live
binary or library. Run one board workload at a time. Avoid competing host work
during timed samples. Use separate builds during loading if useful.

## Round accounting and deadline

1. At each round start, name the bottleneck, proposed change, matched control
   and observable success criterion. Start the clock before candidate-specific
   design or coding. Implement, test, measure, analyze and record a decision.
   Prefer a single causal change per comparison. Report the result and choose
   the next method based on measured costs. A pivot within a round keeps its
   elapsed time. A baseline, profiling alone or a bug fix is not a round.
2. Record start and end times in Asia/Shanghai and elapsed seconds from a
   monotonic clock. Effective time includes implementation, builds, required
   transfers, setup, testing, analysis and the round decision. Count overlapping
   work once. Exclude documented external interruptions with no useful progress
   and discarded attempts. Do not subtract normal SDK waits or slow runs.
   Keep candidate development in its own round so parallel work cannot skew T.
3. A completed evaluation counts even if slower, neutral or rejected by a
   reproducible correctness or resource limit. Stop at the first decisive
   rejection and report it. Never time unsafe code to satisfy a quota.
4. After the first two valid rounds, compute T = (t1 + t2) / 2 in seconds.
   Announce t1, t2, T, the third start S and both deadlines in Beijing time.
   Choose a third method that fits the remaining budget. Include final
   confirmation and device release in the experiment budget. Reserve the last
   15 minutes **inside** the total limit.

   | Event | Deadline |
   | --- | --- |
   | Experiments finished and resources released | S + T + 15 min |
   | Code cleanup, evidence, documentation and final report finished | S + T + 30 min |

   For example, 80 and 100 minutes give T = 90 minutes. Starting at 19:00
   means finishing experiments by 20:45 and reporting by 21:00. There is no
   fixed 22:30 cutoff. Plan backward from release. Allow about 3–5 minutes
   for previous setups and about 22 seconds per baseline request, plus margin.
   Never start a run that cannot finish safely. Preserve all existing process
   timeouts. If time runs out, report partial work without claiming completion.

## Interruptions and recovery

- An unexpected interruption before a meaningful decision invalidates that
  attempt only. Preserve the cause, logs and elapsed time outside the valid
  averages. After confirmed safe release and recovery, change the method,
  implement it and retry the same round number. A replacement third round
  gets its own S with the original T. Never reset the clock for poor performance,
  a predictable failure or an ordinary debugging iteration.
- An application timeout with a clean exit is distinct from a device fault.
  Follow AGENTS.md and the safety rules below. Never assume recovery. Do not
  rerun an unchanged failing setup. If the same blocker recurs without a
  credible new remedy, stop and report it instead of cycling indefinitely.
- If any participating machine is confirmed fully hung, terminate the campaign
  early. Stop reachable jobs safely and report the last known state, inaccessible
  resources and evidence. A dropped SSH connection alone does not prove a hang.
  If control is lost, do not launch duplicate jobs. Report at the first opportunity
  if the controlling host itself is unavailable. Never reboot or reset devices.

## Fixed controls

Read [original pipeline measurements](rk1828-qwen4-pipeline-results.md#original-scheduling-comparison) and
[serial M8 results](rk1828-qwen4.md#eight-row-deltanet-prefill-on-w8a16).
Use the same frozen C128 package, W8A16 decoders, W6 head, greedy generation,
ranged key/value (KV) synchronization, layer placement and RK3588 CPUs 4–7.
M1 and M8 mean one or eight rows per graph. A handoff of eight positions can
still use eight separate M1 calls. Keep these two choices distinct.

| Control | Rows per handoff | Extra graphs | TTFT (s) | Wall (s) | Output (tok/s) | Decode (tok/s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| A, original one-position M1 | 1 | None | 13.59 | 21.64 | 0.739 | 1.865 |
| B, matched M1 | 8 | None | 16.35 | 24.32 | 0.658 | 1.898 |

These are historical medians for 96 inputs and 16 outputs. Reuse the existing
[board build](rk1828-qwen4.md#board-build) and [shell variables](rk1828-qwen4-pipeline-results.md#reproduction).
Keep a separate build for the control or use the previously validated generator
and matching bridge from the pipeline evidence directory. Use a fresh ignored
output directory. Prefer the local banks. Keep precision, workload and placement
fixed except for the specific change under test.

```bash
bank="$cache/qwen4-prefill-N5xJ0rig"
m8=(--prefill-m8 "$bank/deployment" --prefill-post-m8 "$bank/deployment-suffix")
common=(--attention-kv ranged)
taskset -c 4-7 "${dinner[@]}" 16 3 "${common[@]}" --prefill-pipeline 1
```

For an eight-row comparison only, run B once as a process with the same repeats and handoff 8. Use the same
generator path for matched comparisons or reset the Bash array after changing
builds. The following candidate command becomes valid after implementing candidate 1.

```bash
taskset -c 4-7 "${dinner[@]}" 16 3 "${common[@]}" --prefill-pipeline 8 "${m8[@]}"
```

## Candidate 1. Reduce the number of projection and suffix calls

The previous fastest trace spent 25.06 worker-seconds on ports and 21.25 on
graph calls. Its longest stage took 13.16 s out of 13.57 s elapsed. Reducing
stage work has more potential than trimming queue delays alone. Test whether
batching compensates for the longer pipeline fill and drain.

1. In `src/devices/rk1828/rust/src/qwen4_generate/options.rs`, allow the new
   combination only for the four-stage W8A16 pipeline with eight-row messages
   and ranged KV. Preserve the serial M8 CLI, M1 options and old defaults.
   Reject unsupported combinations explicitly. Update help and option tests.
2. In `qwen4_generate/resident.rs`, reuse the existing placement reader and
   PrefillGraphs loader in `qwen4_generate.rs`. Load, bind and close each bank
   on its owning worker. Keep all original M1 graphs and layer 9 on core 4.
   Use the existing 30 projections, 30 single-row gates and 24 static suffixes.
   Keep placement.tsv unchanged. No dynamic suffix or eight-row gate.
3. Share the logic of Request::consume_block with the worker stage. Iterate
   layers over a complete block, carry eight hidden rows across each boundary
   and reuse buffers. Only stage 0 encodes inputs and updates the stateful PLE
   module before global layer 1. Maintain absolute positions. For attention,
   publish each row's KV before consuming the next. For DeltaNet, preserve the
   per-position injection gate and FP32 recurrence order. Run the vocabulary
   head only on the final valid prompt row. Never pad stateful operations.
4. Run short tails and Decode entirely through the original M1 row path on
   the same live state. Preserve reset, retained history, bounded channels,
   cancellation and explicit worker release. Test a full block followed by
   a tail and a Decode step, including a nonzero start position.
5. Compare C, M1 execution with all extra graphs loaded but idle, to D, active
   M8 in the same process. Add an opt-in resident mode for C/D/C with reset
   between requests. Keep overlap enabled throughout. The existing pipeline
   comparison changes overlap and cannot serve as C/D/C. Measure B versus C
   for residency, C versus D for execution, and A versus D for user benefit.
   Use two controls on each side and three active requests if practical.

## Candidate 2. Eliminate extra graphs where only the projection is batched

The old projection-only path was slower than M1. Six DeltaNet layers have no
M8 suffix. They still load a projection and separate gate, run the gate eight
times and use M1 suffixes. Test an explicit policy that skips those extra
graphs **at load time** and uses each such layer's original M1 path for all
eight real rows. Leave the other 24 layers in full-bank mode. Derive selection
from placement.tsv. Keep identical core assignments and message sizes.

- Implement selection separately from full-bank mode. Never silently skip a
  required graph after an error. Reuse the row path with ordered state updates.
  Test the selection count and the mixed dispatch. An inactive layer must
  allocate no M8 buffers or handles.
- Compare E, selective M8, with D and A. Record graph counts, loaded compiled
  weight bytes if available from existing records, setup, stage times if needed,
  and Decode. File sizes and host RSS cannot establish device memory peaks.
  For 96 positions expect 576 fewer separate gate calls (6 × 96). Count the
  additional M1 projection calls too. Do not equate fewer gates with a speedup.
- If D fails due to footprint, try E only after clean release and no device
  fault. If the pipeline integration is blocked, test selection in the existing
  serial block runner with a matched serial control. Label its scope clearly.
  Never treat serial measurements as a pipeline result.

## Candidate 3. Reduce host FP16 conversion overhead

This optimization is independent of M8. Start from A, even if both M8 variants
lose. The previous trace combined FP32 recurrence and casts in 3.82 worker-seconds
of Prefill and 0.71 s of Decode. Only a fraction can be saved by conversion.

1. Inspect `fp16.rs` and `qwen4_delta_layer.rs`. Replace per-element conversions
   of 12,352 projection values and 4,096 mixer values per row with slice routines.
   Use an AArch64 vectorized implementation or compiler-vectorizable integer
   operations. Keep scalar reference and fallback. Use supported CPU features,
   unaligned-safe loads, bounded tails and explicit byte order. Preserve the
   existing rounding, signed zero, subnormal and NaN behavior. Do not change
   recurrent arithmetic, floating-point flags or graph precision.
2. Reuse the existing half-pattern test for the new path. Add targeted reverse
   rounding and odd-length cases. Measure repeated full rows with reused buffers
   and consumed results. If slower, correct the main identified overhead once
   within the same round. Keep exact semantics even if that rules out hardware casts.
3. Compare F, A plus conversion only, to A on the board. Keep the old path
   available through the control build. If M8 wins and conversion helps, apply
   the same routines to the winning M8 layout and confirm the combination once.
   This is a confirmation of the three changes, not a fourth search.

## Acceptance and evidence

Apply only checks relevant to the selected method. For a new design outside
this menu, identify its matched reference, affected state and minimum decisive
tests before coding. Keep the same final workload and promotion criteria.

- Compare like-for-like state first. For D compare with serial M8 using the
  same banks. For E use the same selective policy in serial or one in-flight
  block. For F compare with original M1. At the end of Prefill and after the
  first Decode step compare final hidden output, PLE, recurrent and convolution
  states and valid KV contents bitwise against the matched arithmetic path.
  Use one small diagnostic request spanning a full block and tail, for example
  the first 11 dinner IDs followed by two predictions. Reuse existing snapshots
  or compare live buffers directly. Skip padding and uninitialized storage.
  A mismatch blocks promotion. Localize the first differing stage only on failure.
- M8 suffix arithmetic can differ from M1. Record relative L2 and maximum
  absolute error for a representative changed boundary against M1, with
  position and layer. Do not demand identical M1 and M8 intermediate bits.
  Reject nonfinite outputs, changed greedy IDs or history inconsistencies.
- For each viable candidate run dinner-96.ids → 16 and compare all IDs to
  A and the frozen BF16 reference. For a proposed winner also run dinner.ids
  (107 → 16, three-row tail) and conversation.ids with eight outputs per turn
  in replay and retain modes. Expect board ID 3172 versus BF16 2688 at output
  16 on the 107 case. Turn two reuses 46 positions and consumes 23, including
  the prior final prediction. Compare both turns with the M1 fixture. Check
  that a reset restores the first request. Do not generalize beyond these inputs.
- Use untraced repeated requests, preferably three per candidate. Report median
  and range, setup and reset separately, time to first token (TTFT), generation
  wall, actual output count N, N/wall and (N−1)/(wall−TTFT) in tok/s, computing
  rates per request. Exclude snapshots, logging and diagnostics. Use existing
  trace spans only for a decision-changing question. Bracket new tracing
  off/on/off. Worker durations overlap and include SDK waits.
- Rank correct candidates by generation wall versus contemporary A. Recommend
  a new fastest setting only with lower TTFT, at least 3% lower median wall,
  at most 3% Decode loss and a consistent independent repeat against A.
  These are engineering decision thresholds, not statistical significance.
  If ranges overlap materially or results reverse, keep A and report uncertainty.
  Retain the serial default. Report any Prefill-only win and its Decode/setup cost.
- Use minimal checks per AGENTS.md. No repeated model hashes, archive inventories
  or file-by-file audit. Before a run check ownership and device readiness.
  Between processes check exit, release and new kernel errors. Stop board work
  on a new device/storage fault, unreleased resources or stuck process. Preserve
  evidence and continue safe offline work. No resets, driver changes or sudo
  beyond existing read-only journal authorization.
- Keep source changes RK-specific. Run affected Rust tests and the relevant
  CTest cases for changed native code. Preserve accepted controls and important
  losing results. Keep raw commands, IDs, samples, errors and experimental diffs
  under a new ignored cache directory. Keep unhelpful experimental complexity
  out of the normal runner. Update the pipeline results and TODO with conclusions,
  commands, remaining risks and the next bottleneck. Do not commit or push
  without a new instruction.

## Persistent mode prompt

This prompt records the original scope and timing policy.

```text
Work autonomously in persistent mode in the SpecFerry checkout on RK3588.
Read AGENTS.md and docs/rk1828-qwen4-m8-pipeline.md. Implement and measure three
valid Qwen4-9B-A3B optimizations. Prepare shared code and the matched M1 control
first, outside the timed rounds. Choose methods adaptively from measured costs.
The three designs are suggestions. Reuse common C++ and Rust code. Parallelize
independent work where useful, including subagents and fpga02 as needed. Keep
one board owner, one workload at a time and no competing jobs during timing.

Start each clock before method-specific work. Include implementation, loading,
validation, measurements and analysis. Count concurrent elapsed time once.
Report the decision and effective time after each round. Slower results and
decisive technical rejections count. After two valid rounds compute T=(t1+t2)/2.
At third-round start S announce both Beijing deadlines. Finish experiments and
release by S+T+15 minutes. Finish cleanup and reporting by S+T+30 minutes.
The final 15 minutes are included. Do not use a fixed evening deadline.

Exclude a genuinely interrupted attempt from the count and average, preserve
its evidence and change the approach before replacing it after safe recovery.
For a replacement third attempt restart S only. Follow the plan's stop rules.
Stop early and explain a confirmed machine hang or an unresolved safety blocker.
Never reset hardware, extend a running timeout or retry unchanged failures.

Use the W8A16 C128 four-card workload, ranged KV and CPUs 4–7. Keep NP101
untouched. Minimize hashing, file inventories and redundant checks. Preserve
correctness, deployment and safety gates. Keep the best verified option and
important negative results. Preserve defaults. Do not commit or push.
Update results and TODO. Report in Chinese with methods, valid and excluded
times, T, correctness, setup, TTFT, generation wall, actual output tok/s,
post-first Decode tok/s, best command, evidence path, risks and next steps.
```
