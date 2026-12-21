# Gemma4-E4B causal Prefill and grouped tensor ports

> **摘要**　Gemma4-E4B的48行输入从逐行执行改为M48后，首个输出前的图调用从2068次降至47次，TTFT缩短到原来的约1/12。首步Decode还要初始化历史状态。

Use the [four-card text adapter](../models/model-portfolio.md#gemma4-text-generation)
and the [original port timing](../models/model-portfolio.md#why-single-row-prefill-falls-behind)
as starting points. This is an opt-in text experiment on RKNN3 1.2.0.

## Method

Cross the number of query rows per graph with the grouping of graph inputs
and outputs. Each schedule runs the entire 42-layer W4A16 C128 model.
Cards own consecutive layer ranges 0–10, 11–20, 21–31 and 32–41. Execution
is sequential across cards, one core per graph. The four vocabulary slices
run only on rows that need a prediction. Measure the same greedy dinner
invitation as the native Session. Each schedule also answers a 23-token
arithmetic question with right padding when applicable.

- **Row count.** Use M1 throughout, three M16 chunks, or one M48 chunk
  for the 48-token prompt. This adapts the fixed-width reuse idea from
  Xu et al., *Fast On-device LLM Inference with NPUs*, §3.2. Reuse the same
  compiled chunk at each position. Keep the history capacity fixed and
  mask future keys. No graph construction occurs inside TTFT. The wide
  per-layer embedding projection runs once per chunk.
- **Port grouping.** Keep hidden, rotary cosine/sine, per-layer inputs and
  the mask in one tensor. Key and value heads share another tensor's first
  four lanes. Return hidden and the two new KV rows together for producers.
  Each of the 42 layers now has two writes and one read. Including the
  embedding projection, explicit reads and writes fall from 387 to 129
  per chunk. Packing also reduces physical padding. Include packing,
  graph-side slicing and unpacking in the comparison. The selective
  variant groups only the 24 KV producers in the wide bank. Layers
  24–41 retain separate ports. All 42 M1 layers use grouped ports.
- **Causality and handoff.** Each producing graph places current rows after
  the fixed prefix. Shared readers access the newly committed rows from
  producers 22 and 23 at their absolute positions. Only real rows enter
  history. The first Decode step initializes every M1 graph from the
  completed history. All later steps write only new stripes. Charge that
  first step to generation wall and post-first Decode.
- **Controls.** Keep both banks resident during the M1 and wide tests.
  Use cores 0–3 for M1 and 4–7 for the wider bank. Interleave three
  independent generations per schedule, reversing the middle pass.
  Before timing, capture a separate 48-token prompt plus one forced
  continuation (ID 10979). Compare every layer's live FP16 hidden
  rows and all 24 producers' live KV. A matching generated sequence
  alone does not establish equivalent internal state.

## Results

Full-generation medians over three warm requests, 48 input tokens and 57
output tokens including the end of sequence (EOS). TTFT is time to first
token. Output rate is 57 divided by wall time. Decode is calculated as
56 / (wall time − TTFT) per request. The first three rows and
the two M48 combinations form the main comparison. Use the same core
allocation and dual residency for this comparison. Changing row count
also changes which bank executes Prefill.

| Prefill and port policy | TTFT (s) | Wall (s) | Output (tok/s) | Decode (tok/s) | First Decode step (s) |
|---|---:|---:|---:|---:|---:|
| M1 separate, M48 resident | 15.733 | 34.615 | 1.647 | 2.967 | 0.329 |
| M48 separate | 1.282 | 20.662 | 2.759 | 2.890 | 0.899 |
| M1 grouped, M48 resident | 8.920 | 20.209 | 2.821 | 4.961 | 0.197 |
| **M48 selective, grouped M1** | **1.055** | **12.751** | **4.470** | **4.788** | **0.433** |
| M48 grouped, diagnostic | 0.782 | 12.413 | 4.592 | 4.816 | 0.438 |
| M16 separate | 1.966 | 21.429 | 2.660 | 2.878 | 0.902 |
| M16 grouped, diagnostic | 1.107 | 12.644 | 4.508 | 4.854 | 0.435 |
| Previous M1 ranged, one bank | 13.952 | 30.613 | 1.862 | 3.356 | — |
| Previous native Session, one card, C16384 | 0.173 | 1.291 | 44.16 | 50.15 | — |

Compare with the [original single-bank run and native package](../models/model-portfolio.md#gemma4-text-generation)
separately. Both used the same IDs. The native checkpoint conversion,
capacity and card count differ. The original M1 placement also differs
from the paired tests. Their timing difference cannot isolate the cost
of a second resident bank.

The five two-bank loads took 124.46–130.26 s (median 129.27 s), including
129.27 s for selective M48. Reset medians were 8–10 ms. Both costs are
outside the table. Card budgets including reserve peaked at 2330 MiB,
per-core budgets at 232 MiB. These are admission estimates. The previous
single-bank setup took 68.54 s. Dual residency favors repeated requests.

### What changed

- Separate M48 cut TTFT by a factor of 12.27 relative to paired M1. For
  48 rows, graph calls through the first prediction fall from 2068 to 47
  including the head. Decode still runs M1. With separate ports the first
  Decode step costs 0.899 s to run the step and initialize history, then
  throughput settles at 2.976 tok/s.
- Grouped M1 alone cut TTFT by a factor of 1.76 and raised Decode by
  67%. M48 plus selective grouping reduces the scheduled port calls
  through the first prediction from 18584 to 227 including the head.
  The fully grouped count is 137. These are derived API counts, not
  hardware transactions. Layout and compiled graph costs also change.
- Selective M48 took 1.053–1.058 s to first token and 12.749–12.767 s
  to EOS. Its paired grouped M1 repeat took 9.016 and 20.362 s at the
  median. Relative to the previous best single-bank M1, selective M48
  improved TTFT 13.22×, wall time 2.40× and Decode 1.43×. Session still
  leads by 6.09×, 9.88× and 10.47× respectively.
- After the first token, generation accounts for 91.7% of the selective
  request. Eliminating TTFT entirely would improve wall time by at most
  1.09× for this workload. The 48-token prompt fills M48 exactly. On the
  23-token arithmetic check (3 outputs), one padded, fully grouped M48
  took 0.776 s to first token versus 0.800 s for two grouped M16 chunks.
  These are single observations on diagnostic paths. No short-tail
  crossover has been established. Padded prompt length must fit C128,
  limiting this M48 schedule to 96 real prompt tokens.

### Accuracy and shared-reader isolation

All schedules reproduced all 57 native invitation IDs including EOS in
each repeat and answered 42 on the arithmetic check. This is limited
prompt coverage. The fixed-history comparison below measures relative
L2 error against separate M1. Hidden error covers all real Prefill rows
at layer 41. KV error includes the forced continuation at all 24 producers.

| Schedule | Last hidden | Live KV | First Decode hidden |
|---|---:|---:|---:|
| Grouped M1 | bitwise exact | bitwise exact | bitwise exact |
| Separate M16 | 0.488% | 0.461% | 0.319% |
| Separate or selective M48 | 0.475% | 0.454% | 0.328% |
| Fully grouped M48 | 5.732% | 0.454% | 0.328% |

Grouping M1 preserved every audited layer. Selective M48 matched
separate M48 bitwise across all hidden rows, the forced step and KV.
Use selective M48 for this workload when the measured width-dependent
drift is acceptable. Retain grouped M1 for exact replay against M1.

For both M16 and M48, grouping every wide layer introduced a difference
at layer 24, row index 1, after 24 identical producers. Only the last
18 layers differed. Layer 24 reads local KV from layer 22. Replay its
real M48 inputs on the same core, preserving the layer 23 hidden rows,
rotary tables and per-layer inputs. Convert the snapshot's interleaved
heads to dense head-major order before appending each row. Both original
layouts reproduced the full-model layer exactly. Three repeats for each
layout agreed bitwise.

| Layer 24 M48 inputs | Result vs original separate ports |
|---|---|
| Separate, or only K and V grouped | Bitwise exact |
| Only non-KV inputs grouped, or both groups | Same changed result, 3.43% relative L2 |

Zeroing all KV rows starting at index 1, 16, 24 or 47 left every earlier
output bitwise unchanged and changed later outputs in all 16 cases.
There was no observed future leakage at these boundaries. This isolates
the change to grouping hidden, rotary, per-layer and mask inputs as a
unit. It does not isolate one field or a specific compiler transformation.

The fixed-width adaptation from llm.npu proved useful. Preserve it while
investigating Decode. Defer adaptive tail dispatch until short partial
chunks dominate a measured workload. No dynamic attention specialization
or out-of-order scheduling was tested.

## Reproduction

Start with the [verified C128 deployment](../models/model-portfolio.md#gemma4-text-generation).
Use the same verified checkpoint and SDK. Run these modules under the
SpecFerry environment on the development machine. Use separate output
directories and one process per graph. Keep the original M1 head and tables.

```sh
# Repeat for 42 layer indices. Use --packed consistently for a grouped bank.
python -m tools.deploy.export.rk1828.gemma_rows CHECKPOINT 0 WORK/bank/layer-00 --rows 48 --packed --precision w4a16
python -m tools.deploy.export.rk1828.dense_io CHECKPOINT ple WORK/ple48 --rows 48 --precision w4a16
python -m tools.deploy.export.rk1828.gemma_bank WORK/bank DEPLOY --rows 48 --packed
```

For separate ports omit both `--packed` options. For M16 replace 48 by 16.
The grouped M1 decoder uses `--rows 1 --packed` and reuses the original
M1 per-layer projection. Stage just one copy of each additional bank.
Verify its SHA256SUMS at deployment and compare deployed file metadata before use.
Build the `specferry_rk1828_gemma_generate` CMake target. Follow the
[board safeguards](../deployment/inference-roadmap.md#before-any-future-board-work)
before running any command that opens a graph.

The [runner](../../../framework/devices/rk1828/rust/models/gemma4/mod.rs) takes
`BASE PACKED_M1_OR_DASH WIDE_OR_DASH PROMPT_IDS CHECK_IDS FORCED_ID LIMIT REPEATS OUTPUT --greedy`.
Use a new output directory, token limit 72 and three repeats. A dash for
the M1 argument selects the original ungrouped deployment. Use matching
wide and single-row port policies. For selective grouping, supply the
grouped M1 and M48 banks and append `--shared-readers SEPARATE_WIDE` with
the ungrouped M48 bank path. Only one wide graph per layer is loaded.
Budget exactly the placement used by
this runner, including both banks. The original placement file identifies
the package, but the two-bank experiment assigns layer i to core i modulo
four plus the bank offset. Vocabulary slices use cores 3, 1, 0 and 2
respectively. The two per-layer projections use cores 2 and 6 on card one.
Use the original plan costs for unchanged graphs and each bank's costs.json
for replacements. Count 90 graphs in a paired test. Keep the per-core
peak below 512 MiB and per-card total plus 768 MiB reserve below 4083 MiB.
Allow all weights plus 3 GiB on the host.

Local evidence lives under `.cache/rk1828/portfolio-IXnbnS6P/`.
`gemma-prefill-1638` retains the deployment and initial projection guard.
`gemma-prefill-1648` holds the matched runs, audits and analysis scripts.
`gemma-readers-1700` contains the selective run. Preserve the initial
replay layout failure in `gemma-port-check-1701`. Use
`gemma-reader-isolation-1712` and `gemma-reader-causality-1717` for the
corrected controls and suffix perturbations. Delayed release passed on
all four cards with no new allocation, PCIe, kernel or storage warnings.
