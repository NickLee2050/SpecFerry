# Qwen four-layer decoder graphs on NP101 SoC

## Question

On NP101 SoC, does compiling four consecutive **complete decoder layers** into one
device graph improve single-request Qwen3.5-0.8B inference over SpecFerry's accepted
layer-internal graphs? Measure single-token decode first. Report prompt processing
separately. The experiment runs on NP101 SoC using fpga02 as the development host.

```text
Existing NP101, first four layers, one decode step
  L0 DeltaNet -> FFN -> L1 DeltaNet -> FFN -> L2 DeltaNet -> FFN
  -> L3 attention projections -> KV update -> attention read/output -> FFN

Candidate, same layers and state transitions
  [ L0 complete | L1 complete | L2 complete | L3 complete ]   one graph submission
  Repeat for L4–7, L8–11, L12–15, L16–19, L20–23.
```

Keep embedding and the final normalization, vocabulary head and greedy selection on
the same paths in both arms. Preserve residuals, layer order, FP32 recurrent-state
contract and valid KV contents. The RK implementation supplies the grouping design.
Use NP101 weights, arithmetic and buffer bindings; copying RK's host round trips or
its reduced-precision state arithmetic would change the comparison. Four layers is a
depth boundary. M1 and M8 refer to the number of token positions processed per call.

## Inputs on fpga02

Start in `/home/lishuhan/code/SpecFerry`. These paths were checked on 2026-11-26.

| Item | Location |
| --- | --- |
| Accepted NP101 complete-block replay, bundle, numerical comparison and timings | `.cache/runs/qwen-full-block-replay-20261113/` |
| Complete-block exporter and per-layer artifacts | `.cache/runs/qwen-full-block-coverage-20261113/` |
| Longer-run and reset evidence | `.cache/runs/qwen-complete-block-sessions-20261114/` |
| Existing layer loop, state commit and attention boundaries | `framework/models/qwen3_5/model.cpp`, `decoder.cpp` and `attention.cpp` in the same directory |
| RK grouping reference and 96-token dinner request | `/tmp/specferry-rk1828-qwen-generation-TMw6tuAk/export.py`, `stage0/model.onnx` through `stage5/model.onnx`, and `dinner.ids` under that temporary directory |

Use the exact token IDs and greedy policy from the accepted NP101 request. Cross-check
them with the RK dinner fixture if available. The accepted C128, 96-input, 16-output
control recorded 39.610 s to first token, 56.326 s generation wall time, 0.2841
actual output tokens/s and 0.8973 post-first tokens/s. Use those figures to identify
the workload and use a fresh control to judge speed. See the
[accepted profiles](np101-status.md#complete-block-qwen-prefill).

## Execution

1. **Establish feasibility offline.** Keep the accepted runner and deployments intact.
   Start with layers 0–3 (three DeltaNet layers and one full-attention layer). Compile
   one M1 graph. Inventory its actual inputs, outputs, embedded weights, device
   operations and peak const/nonconst payload. Check whether six such groups plus the
   unchanged embedding/head and state can fit. Record any compiler rejection with the
   operator, shape, SDK version and diagnostic.
2. **Replay the first group on the SoC.** Feed the grouped and existing paths identical
   real hidden vectors, positions, masks and nonzero history from the held-out dinner
   request. Compare the outgoing hidden vector, all three recurrent and convolution
   histories, and the attention layer's valid KV and write position against the
   existing path and locked reference tolerances. Check unwritten KV where applicable.
   Time repeated collections of the same positions. Include required state and hidden
   handoffs in the group-boundary wall time; record synchronous graph time separately.
   Count actual SDK graph submissions and verify hardware execution. A wrapper that
   still submits the original subgraphs is a distinct diagnostic.
3. **Measure the six-group decoder.** Once the first group passes and the full profile
   fits, build the six groups and run the same C128 96→16 request. Prefer identical
   accepted M8 prefill in both arms and change only M1 decode when feasible within
   budget. If both M1/M8 weight sets cannot coexist, use the same M1 prompt handling
   in both arms, or replay identical reference prefill state for a decode-only
   comparison. Label replay timing separately. If comparing an all-M1 candidate to the
   accepted M8-prefill path, identify the different prefill policies in the results.
4. **Check repeatability and attribution.** Compare fresh control, candidate and control
   again under the same SDK, clocks, request, reset policy and timing boundaries when
   board health permits. Retain per-run timings, actual IDs, first divergent position,
   final hidden/logit/state/KV checks and release evidence. If outputs diverge, record
   the numerical error and compare identical forced token histories for timing.
   Qualify any advantage by run-to-run variation and any change in arithmetic or
   operator selection. A first-group result alone supports only a first-group conclusion.

Follow the applicable project instructions, [SoC recovery guide](np101-recovery.md)
and current local `.cache/recovery/incidents.md` including its relevant archive before
board execution. Use the supervised entry and applicable deadlines. Apply the ordinary
1 GiB const and 1 GiB nonconst limits to the new profile; the documented 1408 MiB const
exception belongs to the explicitly selected accepted complete-M8 profile. Preserve
failed compilations, timed-out trials and device markers. A compile, memory or device
blocker is a feasibility result; it provides no throughput measurement.

## Result to return

| NP101 configuration and prefill policy | Actual input/output | First token (s) | Generation wall (s) | Output tokens/s | Post-first tokens/s | Decoder submissions per M1 step | Peak const/nonconst | Numerical and release checks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Current layer-internal graphs | | | | | | | | |
| Six four-layer graphs | | | | | | | | |

Compute output rate from actual generated tokens divided by generation wall time
after preparation. For 16 outputs the post-first rate covers 15 intervals. Report
one-time preparation separately. For a partial run, give matched group time in
ms per position, scope, and the exact obstacle to full generation. Conclude whether
the grouping improves decode, prefill or the complete request on this SoC.
