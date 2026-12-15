# Inference on RK1828

Use this page to choose an experiment. [TODO](../TODO.md#rk1828-qwen35-08b-decode-gap)
tracks deliverables. Results are historical. A completed run does not clear a hardware hold.

| Workload | Best evidence to start from | Open question |
| --- | --- | --- |
| [Qwen3.5-0.8B, one card](rk1828-qwen35-performance.md) | Mixed-width Prefill reached 1.149 s to first token. A separate fixed-state replay reached 12.72 tok/s including handoff. | Can the state representation and the parallel layout scale together? |
| [Qwen4-9B-A3B, four cards](rk1828-qwen4.md) | [Paired rows](rk1828-qwen4-decode-investigation-results.md) reached 2.828 tok/s Decode with 19 direct device links. | Can a split preserve intermediate data placement and the router's reduction order? |
| Historical baselines | [Qwen3.5 packages, precision and Session](rk1828-qwen.md), [Qwen4 capacity](rk1828-qwen4-capacity.md), [OPT](rk1828-opt-comparison.md) | Reuse controls only when model, shape, history and timing scope match. OPT is archived. |

## Measurement contract

One model, one autoregressive request. Count the first prediction in time to first
token (TTFT). For N actual outputs, report generation wall time, N / wall and
(N − 1) / (wall − TTFT) in tok/s. Keep setup and reset separate. Include all
state changes, waits and necessary IO in request latency. For a phase switch
after the first prediction, report both the one-time cost and steady Decode.
Report prompt processing separately. Never turn replay rates into generation claims.

Use a warm, uninstrumented control before and after new tracing. Compare repeated
collections and reverse the order for promising changes. Record inputs, actual
lengths, quantization, compiler/runtime versions, placement, memory peaks, raw
samples, medians and ranges. Compare states on identical histories. Require
bitwise equality for unchanged execution contracts. For changed arithmetic record
relative L2, peak error, first divergent token and answer text. Keep candidates
diagnostic until they meet the model's acceptance criteria. Reject improvements
smaller than control variability.

## Next work in order

### Resolve repeatability and establish a length sweep

1. Isolate the [layer 21 discrepancy](rk1828-qwen35-performance.md#repeatability)
   before promoting the wide model. Capture the exact failing layer input, live
   convolution history and padding. Replay the unchanged graph before adding
   outputs. Check reset, retained history, first continuation and end state.
2. Retain the original C128 dinner control. C is context capacity. Prepare C512
   attention graphs, cache bindings, masks and position handling. Hold capacity
   fixed across variants for each comparison. Check memory and valid KV rows.
3. Use nested prefixes of the **same tokenized text**, plus a second held-out
   passage. Preserve the original 96-token fixture separately. Avoid repeating
   a short sequence to manufacture context. Keep greedy policy and EOS handling
   identical. Run partial chunks and one longer continuation as correctness checks.

| Test | Valid input lengths | Output | Capacity and interpretation |
| --- | --- | --- | --- |
| End to end | 96, 128, 256, 496 | Up to 16 | C512, including the 496/16 boundary |
| Prompt scaling | 96, 128, 256, 512 | First prediction only | C512 if the runtime permits the boundary. Record rejected lengths. |
| Extended request | 512 | Up to 16 | Use a shared capacity of at least 528, for example C1024. Do not substitute 496 and label it 512. |

Compare the official Session, packed M1, serial M16, parallel M16 with layer 8
fallback, balanced M64 and a **candidate** balanced M128. M counts rows processed
together. Match model, prompt, W6A16 group size 32 and output policy. Report core
counts and graph differences. Restore a previous variant only if it passes the
current safety and numerical checks. Plot TTFT, valid prompt rows/s, time per
valid row, phase breakdown and peak memory against length. Record padded rows.
A 96-row prompt in a 128-row block leaves 25% of its slots unused. Longer
prompts may improve utilization while increasing attention and history costs.

### Separate the three Prefill decisions

| Variable | First comparison | What to hold fixed |
| --- | --- | --- |
| Token chunk length B | 16, 32, 64, 128 | Solver, core count, total valid rows, initial and carried state |
| Inverse base block b | 1, 4, 8, 16 at B=64 | Same precision and algebra. Solve the small diagonal blocks directly before merging. |
| Core count and head placement | 1, 2, 4, 8 on selected widths | Same graph boundary, input, precision and output contract |

Screen one variable at a time, then cross only the winners. The current solver
doubles from scalar blocks. A larger base block needs a real small-block solve.
Skipping inverse levels changes the mathematics. Compare masked full products
against compact block products, counting actual compiled shapes, extra slices,
workspace and calls. Zero entries in an ONNX mask do not prove skipped work.
Validate block ends against serial FP64, then validate the full trajectory.

Measure attention, embedding, projections, FFN, recurrence and transitions in
the current mixed graph. At 96 tokens, a 10× TTFT target is about 115 ms.
The six attention layers alone took 133 ms. Accelerating recurrence alone
cannot reach that target with all other costs unchanged. Retest multicore
Prefill independently of the single-row results.

### Explain the Decode gap

- **State handling.** Extend the [three-layer ablation](rk1828-qwen35-performance.md#recurrent-state-ablation).
  Compare read-only, pass-through, layout changes and updates consumed inside
  the graph. Check compiled nodes for eliminated work. FP16 storage with FP32
  arithmetic is a diagnostic requiring long feedback validation.
- **Dense execution.** Hold weight bytes and operations fixed. Compare a large
  matrix-vector product, several smaller products, then add normalization and
  state operations. Measure the cost per call and per byte, with the same
  placements. File bytes divided by time are not measured DRAM bandwidth.
- **Head parallelism.** Keep each DeltaNet head's projections, history and
  state on its assigned core through the output projection. Count the initial
  distribution, final reduction and full layer time. Compare with the joined
  single-core graph. Preserve accumulation order or report numerical drift.
  Require a full request win before transferring this design to Qwen4.

For planning only, the mixed request took about 2.435 s versus about 0.197 s
for the historical Session. TTFT accounts for about 1.082 s of that 2.238 s
gap. The rest occurs after the first prediction. With longer answers the
one-time handoff amortizes, while each Decode step repeats. No long-context
speedup has been established.

## Four-card controls

Start with the [build and package guide](rk1828-qwen4.md), then use the
[paired comparison](rk1828-qwen4-decode-investigation-results.md#reproduction).
The [pipeline](rk1828-qwen4-pipeline-results.md), [precision and placement
tests](rk1828-qwen4-decode-results.md), [overlap study](rk1828-qwen4-decode-followup-results.md)
and [critical path](rk1828-qwen4-decode-gap.md) answer different questions.
The [two-card screen](rk1828-qwen4-decode-gap.md#two-card-screen) bounds the
next hybrid experiment. Pipeline placement supplies capacity. Independent
requests, known future positions and speculative decoding are separate workloads.

## Before any future board work

Read [AGENTS.md](../AGENTS.md), [storage rules](rk1828-storage.md), the local
incident ledger and all relevant markers. Keep factory CMA and the primary
RK3588 device path. Never restart archived queues. Use a fresh supervised
plan with one board owner, predeclared budgets, verified deployment and
per-core headroom, kernel monitoring and delayed release. Stop on new faults.

Preserve all holds, including direct fusion, the combined single-core head
graph, failed wide Prefill runs and the repeated two-layer Qwen4 Session.
Individual card checks do not qualify joint generation. Keep defaults unchanged.
