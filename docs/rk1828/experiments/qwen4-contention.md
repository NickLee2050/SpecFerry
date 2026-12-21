# Qwen4 shared-resource diagnostics

> **摘要**　区分后台计算争用和闲置图常驻的影响。384输入下，两张大图分开放置时，整次请求从20.51s增至21.29s。现有对照不足以确定具体共享资源。

Scope: Qwen4-9B-A3B, C512 W8A16. Compare [active background work](#card-location-with-identical-work)
in replay and [passive residency](#passive-residency) during generation. Keep the
[ordinary M1 deployment](qwen4-phase-scaling.md#four-card-measured-screen)
unchanged. No scheduling changes, graph rewrites or new model compilation.

## Card location with identical work

The [earlier test](qwen4-phase-scaling.md#front-and-contention) used
different layers for local and remote load. Here both background workers
use the **same L6–7 files and inputs**, on core 7 on cards 1 and 2. Both
remain resident. Run one or neither. The two targets on card 1 run separately.

| Target | Placement | Input |
| --- | --- | --- |
| L0–1 with per-layer embedding | Cores 2 and 1 | First 20 prompt IDs |
| L2–3 | Core 0 | First 20 L1 hidden rows |
| Background L6–7 | Core 7 on the selected card | First 36 L5 hidden rows |

Use the saved 39/2 trajectory, reset each arm, warm once, then vary order
over two clean passes, one traced pass and two more clean passes. Park idle
workers. Compare every output row byte for byte. Require background wall
intervals to cover at least 95% of each target interval. Report mean
untraced service in ms/row. Setup, reset, input staging, comparison and
logging are outside service. These durations cannot predict generation rates.

### Measured results

| Target | Idle | Same card | Other card | Same minus other |
| --- | ---: | ---: | ---: | ---: |
| L0–1 | 20.58 | 23.36 (+13.5%) | 21.01 (+2.1%) | 2.35 |
| L2–3 | 22.10 | 25.33 (+14.6%) | 22.51 (+1.9%) | 2.82 |

Both same-card ranges were above all their remote samples. All hidden
rows matched. Overlap exceeded 99.9%. Setup took 35.09 s. Only the
listed workers were resident, so compare within this experiment.

The single traced pass suggests where to look next. On L2–3, local
versus remote background increased reads by 1.02 ms/row, writes by
1.32 and graph calls by 0.78. The traced wall gap was 3.59 ms versus
2.82 untraced. Treat attribution as directional. Untraced target-thread
runnable delay increased by 0.14 ms. This excludes neither helper
scheduling nor proxy costs. L0–1 showed a similar pattern with 1.43 ms
extra in combined reads and writes and 0.90 ms in graph calls.
Neither the absolute times nor the percentage penalty generalize to a
fully resident pipeline without further evidence.

See `.cache/rk1828/matched-load-YtOHyZJY/` for the source, deployment
checks, supervision, raw samples and analysis.

## Passive residency

The [L3 and L7 pilot](qwen4-graph-design.md#targeting-the-slowest-attention-stages)
loaded extra graphs while starting pipeline workers, reset them on each
request and increased two queue depths. Its idle control measured all
three changes together. Here the extra graphs belong to the coordinator.
Only the 85 compact, joined M1 graphs can run. The inactive graphs have
normal weights, internal storage and IO bindings. They receive **no**
reset, upload, invocation, KV access or result read. No worker can see
them. Opening, closing and measuring free DDR happen between requests.
The order and addresses of the already loaded M1 allocations are left
alone within a process. The active paths in the Rust worker and C++ Graph
wrapper do not walk a list of inactive models.

Four cards, W6A16 vocabulary head, 20 stages, 39 positions in flight,
RK3588 CPUs 4–7. Change queue depth only immediately after L3 and L7.
All other intermediate queues hold one waiting row each. Use one fresh
process per depth. Test the same two prompts as the pilot, 96 or 384
inputs and 16 greedy predictions. Each process starts and ends without
extra graphs. Repeat the secondary placements in reverse order and
swap their initial order in the second process. Trace two 384-input
requests in the middle, first split, then empty. Exclude traces from
means. Compare residency **within** each process. Depth comparisons
also include process and time variation.

Card numbers start at one, core indices at zero. One graph means L3 M4
on card 1 core 5. Two large graphs add L7. Packed uses core 5 twice,
split uses cores 5 and 6. Relocation uses free cores 1 and 7 on card 2,
which still runs its own five M1 workers. Two small graphs use the same
per-layer embedding tail on card 1 cores 5 and 6. This last control
changes the model and binding count as well as footprint. One cannot
infer a cost per byte from it.

### Generation results

Every one of 44 requests matched all 16 reference IDs for its prompt.
The 40 untraced requests below include three per depth and length for
empty and split, two per depth for the secondary layouts. TTFT columns
separate depths. Other columns average the two depths with equal weight.
Output and post-first Decode are in tok/s. Setup took 153.45 and 153.65 s
before adding graphs. Loading two large graphs took about 5.2 s.
Mean reset took 0.359–0.363 s across layouts. Exclude both from wall.

| Input | Passive graphs | Extra DDR MiB | TTFT depth 1 / 8, s | Mean wall s | Output | Decode |
| ---: | --- | ---: | --- | ---: | ---: | ---: |
| 96 | None | 0 | 4.147 / 4.161 | 9.664 | 1.656 | 2.723 |
| 96 | One | 238.37 | 4.228 / 4.250 | 9.769 | 1.638 | 2.712 |
| 96 | Two packed | 476.74 | 4.255 / 4.316 | 9.816 | 1.630 | 2.712 |
| 96 | Two on card 2 | 476.75 | 4.252 / 4.254 | 9.796 | 1.633 | 2.706 |
| 96 | Two small, split | 5.85 | 4.297 / 4.341 | 9.861 | 1.623 | 2.707 |
| 96 | Two large, split | 476.74 | 4.379 / 4.315 | 9.871 | 1.621 | 2.715 |
| 384 | None | 0 | 15.045 / 14.972 | 20.514 | 0.780 | 2.725 |
| 384 | Two large, split | 476.74 | 15.830 / 15.701 | 21.292 | 0.751 | 2.714 |

At 384 inputs the empty controls span 14.812–15.230 s and the passive
split requests 15.552–15.934 s. The passive penalty is 5.2% and 4.9%
at depths 1 and 8. The depth contrast within each layout is below 1%.
Post-first step time increased only 0.38% on average. The long Prefill
effect reproduces without extra resets, an active wider graph or any
queue change. The gap with the historical idle control cannot all be
assigned to this cause.

At 96 inputs the mean penalties were 2.05% for one large graph, 4.65%
for two split and 3.98% for two small. Capacity pressure alone is a poor
explanation. Packing helped at depth 1 but tied at depth 8. Moving both
graphs to card 2 reduced the mean penalty to 2.38% while changing which
stages shared a card with them. This is a passive placement screen only.
It does not pay for sending inputs or returning outputs on an active path.

### Which calls changed

The 384-input traces show **21 graph calls and 45 explicit port operations**
per prompt row across the five workers on card 1, with or without the two
M4 graphs. Host measurements include SDK completion waits. Summing service
over overlapping workers describes work, not elapsed request time. Read
the following as directions only. Tracing reduced the apparent TTFT penalty
to 0.172 and 0.279 s.

| Metric in ms per prompt row, empty → split | Depth 1 | Depth 8 |
| --- | ---: | ---: |
| Card 1 summed graph and port time | 150.37 → 155.33 | 149.44 → 155.87 |
| Of the increase, graph / read / write | +1.95 / +1.73 / +1.28 | +2.45 / +2.59 / +1.39 |
| L2–3 service | 37.98 → 38.83 | 37.83 → 38.98 |
| L6–7 service | 37.95 → 38.73 | 38.23 → 38.99 |
| Blocked send time summed over those two stages | 0.093 → 0.019 | 0.019 → 0.014 |
| Mean gap between jobs after send, cards 2–4, rows 48–335 | 8.50 → 11.08 | 9.39 → 11.08 |

The two producers seldom waited to enqueue a row. Consumers farther down
the pipeline spent more time between jobs. Neither interval measures device
occupancy. Earlier [alternation tests](../performance/qwen4-decode-gap.md#how-expensive-is-switching-graphs)
found no reproducible graph-switch penalty. Here the workers never switch
to the extra graphs at all.

### One active gate, two loading orders

Run a single L4 M1 injection gate on card 1 core 3. Feed 96 real L3
rows in sequence. Each call writes 16,384 bytes, runs one graph and
reads 512 bytes. Keep two copies of the gate, alternating which one
runs first. One was loaded before the passive group and stays throughout.
Reopen the other after loading each group. Only one copy runs at a time.
The small contexts here are the existing four-row selectors for L4–6.
Two selectors are a subset of the twelve. The large pair is the same
L3/7 bank as above. No passive graph is used for computation.

Reverse the layout order around an empty control. Each layout includes
a warm set and two clean sets on either side of one traced set per
gate. Medians below are in microseconds per row over eight clean sets
per nonempty placement, twelve for the empty control. Check all 384
gate output words per set bitwise. All passed. Timers for individual
operations use only the separate traces and include completion waits.

| Passive group | Process threads | Loaded before | Loaded after | Before, traced graph / read / write |
| --- | ---: | ---: | ---: | ---: |
| None | 3 | 1137.7 | 1152.9 | 437.7 / 333.8 / 344.2 |
| Two small, cores 5 and 6 | 5 | 1194.5 | 1188.2 | 467.8 / 364.2 / 358.5 |
| Two large, cores 5 and 6 | 5 | 1205.1 | 1196.7 | 506.9 / 374.9 / 374.4 |
| Twelve small, same core 3 | 15 | 1581.5 | 1557.0 | 633.3 / 521.1 / 380.8 |
| Twelve small, other core 5 | 15 | 1684.4 | 1647.4 | 700.0 / 585.9 / 448.7 |
| Same twelve on card 2 core 1 | 15 | 1114.2 | 1078.6 | 437.8 / 346.1 / 350.4 |

The fixed gate's 12-context same-card ranges were 1507–1648 and
1554–1984 µs, clear of the empty 1084–1344 µs and remote 1031–1195 µs.
Do not rank the two local core choices or infer a speedup from relocation
versus empty. Two-context ranges overlap empty in this isolated test.
With twelve local contexts the slowdown survives reversed load order.
The same process with the same total thread count and contexts on the
other card did not reproduce it. The most useful predictor is how many
contexts the **target card** hosts. The experiment cannot separate SDK
context bookkeeping, per-card transfer proxy, driver, device firmware
or resource allocation effects. No internal queue or lock was observed.
A 39–48% isolated penalty with twelve extras cannot predict a generation
speedup from removing two. Test the reverse change directly.

Evidence and scripts are in `.cache/rk1828/idle-cost-LiIet7e3/`. See
the local README for plans, raw timing, trace definitions and safety checks.

## Follow-up probes, pending

Run one small test at a time. Use the same inputs, four clean repetitions,
tracing bracket and output checks. Preserve CPU affinity and residency.
Each proposed probe targets tens of seconds of replay after setup. Use a
fresh supervised controller, one board owner, a fixed timeout, per-core
preflight and [all device gates](../deployment/inference-roadmap.md#before-any-future-board-work).

| Question | Smallest useful contrast | Decision |
| --- | --- | --- |
| Does location or a particular card matter? | Reverse the target card after checking the mirrored footprint. Keep the same background, core indices and rows. | If the slowdown follows co-location in both directions, examine shared resources. If it follows one card, check that card and its proxy first. |
| Which calls stretch? | Trace the target and background to memory. Split reads, writes, transfers and graph waits. Compare each call at the same position with its idle duration. | Rank excess ms by call type. Host overlap alone cannot establish hardware overlap. If tracing materially shifts the contrast, retain only the untraced result. |
| Which background activity causes the slowdown? | On a disposable replay binding, compare a repeated fixed-input graph with port-only repetition of the same recorded buffers. Match offered work to the original timeline and measure coverage. | Reproduce the target penalty with one component before proposing any mitigation. Reject changed bindings, stale outputs or unmatched exposure. |
| Does the result matter to the pipeline? | Use existing M1 and M4 traces to remove only the reproducible excess from affected stages. Preserve release groups, queues, head and reset cost. | Compare the optimistic saving with repeat variation. Stop if another worker immediately absorbs it. Require a live control before any performance claim. |

A gap in completion waits does not identify DDR saturation, DMA serialization
or a driver lock. Revisit llm.npu §3.4 only if ready work waits while a
resource is idle. Keep any implementation proposal separate from this study.
