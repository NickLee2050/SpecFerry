# Qwen4 C128 pipeline comparison protocol

The original three-round campaign is complete. Its [measured winner](../rk1828/experiments/qwen4-pipeline-results.md#main-result)
used M1 device rows and disjoint core groups. See the [current C512 comparison](../rk1828/experiments/qwen4-phase-handoff.md#live-selective-prefill)
and [open work](../../TODO.md#rk1828-four-card-qwen4) for follow-up.
The archived serial M8 bank, the proposed C128 pipeline and the later
selective C512 experiment have different graph and state contracts.

## Fixed controls

Use the [original schedule](../rk1828/experiments/qwen4-pipeline-results.md#original-scheduling-comparison)
and [serial M8 results](../rk1828/deployment/qwen4.md#eight-row-deltanet-prefill-on-w8a16)
for historical comparisons. Match W8A16 decoders, W6 vocabulary head,
greedy generation, 96 inputs, 16 outputs, CPU affinity 4–7, placement,
KV synchronization and pipeline overlap.

| Comparison | Change only | Question |
| --- | --- | --- |
| One-row M1 vs eight-row handoff with M1 | Message size | How much do fill and drain cost? |
| Same handoff, M1 vs M1 with idle extras | Resident graph set | Does unused residency affect execution? |
| Idle vs active extras in the same process | Prefill dispatch | Does wider arithmetic recover its overhead? |
| One-row M1 vs active extras | Complete schedule | Does the user see a faster request? |

## Historical candidates

- The original C128 serial bank had 30 projections, 30 single-row gates
  and 24 static suffixes. A proposed selective bank would omit six
  projection-only paths at load time. Skipping a graph after failure
  invalidates the comparison. The [live C512 pilot](../rk1828/experiments/qwen4-phase-handoff.md#live-selective-prefill)
  widened only L7 or L6–7. Its timings cannot establish a full-bank result.
- A host conversion experiment would compare the same M1 graphs with
  scalar and vectorized casts of 12,352 projection and 4,096 mixer
  values per row. Preserve rounding, signed zero, subnormals, NaNs and
  FP32 recurrence. A combined recurrence and conversion timer cannot
  isolate conversion savings.

## Acceptance and evidence

Follow the [board holds](../rk1828/deployment/inference-roadmap.md#before-any-future-board-work)
and [measurement contract](../rk1828/deployment/inference-roadmap.md#measurement-contract).
Preserve the single-row injection gates, absolute positions and ordered
updates. Keep the dynamic suffix and failed wider paths on hold.
Use a matching serial arithmetic control for hidden rows, PLE, convolution,
recurrent state and valid KV at Prefill completion and after the first
Decode step. Check a partial block, nonzero history and reset. Record
numerical drift from M1 separately. Never advance state through padding.

The historical 107-input dinner control ends with a three-row tail.
Its sixteenth prediction was 3172 on the board and 2688 in BF16. For
the conversation fixture, turn two reuses 46 positions and consumes 23
including the previous final prediction. Verify both replay and retain
against the matching M1 fixture. Keep these cases separate from the
96-input dinner control and the C512 independent prompts.
