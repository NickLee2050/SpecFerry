# Qwen4-9B-A3B on RK1828, performance history

> **摘要**　同样写作M1的实现也可能使用不同的流水、层间交接和图划分。这里按时间顺序比较端到端结果，区分每次图调用的行数与不同层之间的并行度。

**M1 describes the number of rows processed by one graph call.** It says
nothing about how many layers run concurrently on different prompt rows,
how many graphs implement a layer, or which tensors go back to the host.
The first and current M1 systems have different answers to all three questions.

Four RK1828 cards on RK3588, single greedy request, W8A16 decoder, W6A16
vocabulary head unless marked. C is the compiled context capacity. All
dated entries are December 2026, board local time. Follow the linked studies
for reset, preparation, ranges, graph placement and checks. Time to first
token (TTFT) includes the first selection. Wall covers the request through
prediction 16. Both exclude loading and reset. Rates in tok/s are 16 / wall
and 15 / (wall − TTFT), measured per request before aggregation. The table
preserves the source summaries, including ranges, medians and pilot means.
Compare variants within their own study for causal claims.

## The first 96 inputs and 16 predictions at C128

| Date | Change or competing design | TTFT s | Wall s | Output | Decode |
| --- | --- | ---: | ---: | ---: | ---: |
| Dec 10 | [Serial, full KV copies](../deployment/qwen4.md#four-card-dinner-request) | 72.12–73.21 | 84.03–84.59 | 0.189–0.190 | 1.26–1.32 |
| Dec 11 | [Synchronize only new KV](../deployment/qwen4.md#incremental-w8a16-attention-kv-synchronization) | 62.95–64.37 | 72.85–74.77 | 0.214–0.220 | 1.44–1.52 |
| Dec 11 | [M8 projection, M1 suffix](../deployment/qwen4.md#eight-row-deltanet-prefill-on-w8a16) | 72.62–72.84 | 83.86–83.93 | 0.191 | 1.33–1.35 |
| Dec 11 | M8 projection and 24 M8 suffixes | 59.93–60.21 | 71.41–71.73 | 0.223–0.224 | 1.30–1.31 |
| Dec 12 | [Serial M1, RK3588 CPUs 4–7](../experiments/qwen4-pipeline-results.md#original-scheduling-comparison) | 49.57 | 57.41 | 0.279 | 1.905 |
| Dec 12 | Four stages, eight M1 rows per handoff | 16.35 | 24.32 | 0.658 | 1.898 |
| Dec 12 | Four stages, one row per handoff | 13.59 | 21.64 | 0.739 | 1.865 |
| Dec 12 | [Keep compatible rows on device, four stages](../experiments/qwen4-pipeline-results.md#main-result) | 11.69 | 18.47 | 0.866 | 2.216 |
| Dec 12 | Eight stages | 7.97 | 14.94 | 1.071 | 2.158 |
| Dec 12 | Sixteen stages | 6.09 | 13.05 | 1.226 | 2.161 |
| Dec 12 | Twenty stages, five per card | 5.74 | 12.68 | 1.262 | 2.163 |
| Dec 12–13 | [W4A16 branch, sixteen stages](../experiments/qwen4-decode-results.md#decision) | 5.946 | 12.239 | 1.307 | 2.377 |
| Dec 13 | [Twenty stages, early per-layer embedding on RK1828](../experiments/qwen4-decode-followup-results.md#moving-the-per-layer-embedding-projection) | 5.609 | 12.410 | 1.289 | 2.214 |
| Dec 13 | Same projection on RK3588 NPU | 5.480 | 12.264 | 1.305 | 2.205 |
| Dec 13 | [Ranged hidden writes, early attention inputs, deferred KV, early embedding on RK1828](../experiments/qwen4-decode-followup-results.md#repeated-transfers-and-computation) | 5.314 | 11.288 | 1.417 | 2.511 |
| Dec 13 | Exchange embedding history buffers and borrow four adjacent rows | 5.172 | 11.038 | 1.449 | 2.557 |
| Dec 13 | Four CPU threads for the FP32 recurrent update, matched control for next row | 5.166 | 10.738 | 1.490 | 2.692 |
| Dec 13 | [Co-locate and forward 19 adjacent pairs](../experiments/qwen4-decode-investigation-results.md#four-card-acceptance) | 4.725 | 10.037 | 1.594 | 2.828 |

The Dec 11 M8 attempts used a separate static graph bank. With that bank
already loaded, [M1 before and after](../deployment/qwen4.md#resident-control-and-shared-shape-prefill-probes)
took 75.51 and 75.06 s to first token versus 62.46 s for M8. Removing the
bank gave approximately 63 s with M1 alone. Setup grew from 186 to 311 s
in the original 24-suffix experiment. Both M8 and the W4 branch above
were side experiments. W4 first diverged from BF16 at prediction 11.

The strongest Prefill change was overlapping **known prompt positions**.
With CPU affinity fixed the four-stage pipeline reduced 49.57 to 13.59 s
while Decode was nearly flat. Going from four to twenty device stages
then halved TTFT. Decode must wait for each new token. There, borrowing
19 rows instead of four cut the measured hidden-row IO from 51.38 to
32.09 ms per step while SDK graph time stayed near 229 ms.

## Extending to C512

[Length tests to EOS](context-scaling.md#measurements) used other
prompts and answer lengths, so they are separate. The paired control now
uses C512. Every row below shows **96 / 384 input tokens**, each generating
16 tokens. The 96-token dinner input is shared with C128. Do not interpret
the capacity change as a software regression or compare unmatched arms as
if they were interleaved.

| Date | Configuration | TTFT s | Wall s | Output | Decode |
| --- | --- | --- | --- | --- | --- |
| Dec 15 | [Paired M1, original C512](../experiments/qwen4-phase-handoff.md#four-card-generation-with-one-resident-bank) | 4.907 / 17.896 | 10.840 / 23.850 | 1.476 / 0.671 | 2.523 / 2.509 |
| Dec 15 | Expose only new KV on all ten attention layers | 4.552 / 16.347 | 10.170 / 21.952 | 1.573 / 0.729 | 2.660 / 2.676 |
| Dec 15 | Also join nine DeltaNet suffix and next-projection pairs | 4.206 / 15.080 | 9.744 / 20.591 | 1.642 / 0.777 | 2.725 / 2.722 |
| Dec 15 | [Selective L7 M4](../experiments/qwen4-phase-handoff.md#live-selective-prefill) | 4.204 / 15.170 | 9.741 / 20.676 | 1.643 / 0.774 | 2.709 / 2.724 |
| Dec 15 | Selective L6 M8 and L7 M4 | 4.432 / 15.353 | 10.004 / 20.917 | 1.599 / 0.765 | 2.692 / 2.696 |
| Dec 15 | [One M4 per card, L7/19/27/35](../experiments/qwen4-phase-scaling.md#four-card-measured-screen) | 4.447 / 14.920 | 9.954 / 20.433 | 1.607 / 0.783 | 2.724 / 2.721 |
| Dec 15 | Separate M1 front workers | 4.216 / 15.499 | 9.707 / 21.010 | 1.648 / 0.762 | 2.732 / 2.722 |
| Dec 16 | [Compact, joined M1 recheck](../experiments/qwen4-graph-design.md#targeting-the-slowest-attention-stages) | 4.136 / 15.003 | 9.637 / 20.503 | 1.660 / 0.780 | 2.727 / 2.727 |
| Dec 16 | Add L3/7 M4, reset both but execute neither | 4.352 / 15.929 | 9.888 / 21.481 | 1.618 / 0.745 | 2.709 / 2.702 |
| Dec 16 | Activate L3 alone | 4.354 / 15.486 | 9.910 / 21.010 | 1.615 / 0.762 | 2.700 / 2.716 |
| Dec 16 | Activate both | 4.282 / 15.035 | 9.814 / 20.581 | 1.630 / 0.777 | 2.712 / 2.705 |

The four-card M4 pilot trimmed 384-input wall from 20.674 to 20.433 s
in its own comparison, but cost 0.227 s at 96. No reliable overall win.
The separate L3/7 trial changed queue capacity and initialization as well
as graph count. See the [passive residency study](../experiments/qwen4-contention.md#passive-residency)
before attributing the difference to memory.

## What the smaller experiments explain

- [L4 Decode state](../experiments/qwen4-decode-investigation-results.md#correct-transfer-and-changed-arithmetic).
  Device buffer exchange reduced a full state round trip from 27.683 to
  9.272 ms per row. The selected CPU path already kept those states in
  host memory and needed just 6.602 ms for the layer.
- [L4 multicore](../experiments/qwen4-decode-investigation-results.md#why-the-multicore-gain-shrinks).
  One to eight cores cut a frozen suffix from 2.601 to 1.628 ms.
  With matched host transfers the complete layer fell from 7.411 to
  6.641 ms. The one-core direct handoff already took 6.763 ms.
  Packing eight-core transfers reached 5.700 ms with changed arithmetic.
- [Session and general graphs](../experiments/qwen4-decode-investigation-results.md#official-llm-session)
  have only fragment comparisons on Qwen4. There is no validated
  whole-model Qwen4 Session rate. Qwen3.5 is a different workload.
- [Two-card splits](qwen4-decode-gap.md#two-card-screen). Splitting
  L4 projection across two cards took 1.212 versus 1.211 ms locally.
  Splitting fixed L0 experts took 1.702 versus 1.686 ms and changed
  some output bits. The extra handoff used up the computation saving.
- [L4–7, two workers](../experiments/qwen4-phase-results.md#reverse-order-qualification).
  At 384 rows M1 / M4 / M8 took 9.464 / 4.012 / 3.303 s. M8 uses M4
  attention. All matched their own serial state. A wider graph can change
  arithmetic. The 2.87× local gain does not include the other 18 workers.
- [L3 and L7 live](../experiments/qwen4-graph-design.md#targeting-the-slowest-attention-stages).
  Both affected pairs fell from about 38 to 22–23 ms/row. L18–19,
  L38–39 and L10–11 still took 37.48, 37.21 and 36.95 ms/row.
  First release at L6–7 moved from 101 to 243 ms.
- [L7 Decode](../experiments/qwen4-graph-design.md#l7-precision-and-graph-boundaries).
  Over 15 continuations after 384 inputs, preserving the W16 mixer and
  joining two graphs yielded 281.96 versus 280.32 ms. Whole-layer W8
  achieved 266.72 ms with 0.235% relative output error. This remains a
  diagnostic. The [routing estimate](../experiments/qwen4-graph-design.md#w8-mixer-drift-across-l37)
  found 20 changed top-eight sets among 2,400 layer and row combinations.
- [M4 input reuse](../experiments/qwen4-graph-design.md#device-input-reuse-on-l47)
  cut 96-row L4–7 replay from 1,716 to 1,590 ms. M1 already borrows rows.
  This saving cannot be added to the current full-model result.
- [Chunkwise recurrence](../experiments/qwen4-graph-design.md#deltanet-and-combination).
  The triangular solve took 285.31 ms for 16 rows of L4–7, versus 270.37
  ms for the CPU loop grouped by head. Much of the CPU work already
  overlaps the gate calls.
- [Short and long attention graphs](../experiments/qwen4-graph-design.md#shared-chunks-and-capacity-crossing).
  For 32 rows spanning position 128, switching capacity cut L3 M1 from
  483.71 to 447.62 ms but L7 M4 only from 160.80 to 157.28 ms. Each KV
  migration took about 10 ms. Both had small differences before position 128.
