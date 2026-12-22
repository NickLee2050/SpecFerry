# RK1828 Rust runners

## Reuse and model ownership

The crate declares its library in `lib.rs` and its entry points in `../../cli/`.
The `text` module supports dense and expert decoders. The `dense` import and
executable name remain available for existing callers.

Use `runtime/` from board runners and offline probes. It re-exports the
[shared inference crate](../../inference/lib.rs) and adds the RKNN3 package loader. Keep checkpoint names,
dimensions, quantization and device placement in a model adapter.

| Module | Contract |
| --- | --- |
| `generation` | A policy takes the vocabulary size, stop IDs and compiled context. Supply a callback that consumes rows at a specified position and returns the last prediction. Reset state outside the timer. |
| `kv` | One-token FP16 attention with dense output rows and blocked key/value (KV) history. Pass heads, head width, lane count and capacity explicitly. The original `qwen4_attention` import still works. |
| `package` | Resolve relative package paths, parse numeric metadata and open graphs with explicit port counts and core placement. |
| `prefill` | Choose valid wide chunks and M1 tails without adding padding to history. |
| `requests` | Preserve original prompt indices and apply the same per-request caps and duplicate decisions during validation and execution. |
| `tensor` | Read little-endian FP32 and raw 16-bit words, gather BF16 table rows and create diagnostic files without overwriting earlier results. |

The dense runner reads the optional `layout` file alongside `placement.tsv`.
Only C512 Qwen3.5-9B and Gemma4-14B-A4B accept `grouped-c512` for M1 attention.
It selects two inputs (bundle and history) and one joined output. Without
the marker those models require six inputs and three outputs. Preserve the
marker when staging a grouped deployment. Wide MoE graphs remain on hold.

For another family, add a sibling of `../../models/qwen4/rk1828/`. Follow the split
between `package` (topology and policy), `assets` (tables), `layers` (graph
binding), `requests` (generation modes), and `serial` or `pipeline` (execution).
For a new precision or parameter count, first verify its ports, dimensions and
qualified placement. Reuse the same adapter only where these contracts agree.

## Independent prompts

Use `--requests` for the dense and Gemma runners or `--independent-prompts`
for Qwen4. For each nonempty input line, supply token IDs for one prompt.
The trailing option `--request-caps 128,16,16` selects three output limits.
Each limit must be positive and at most the positional generation limit.
Without the option every request uses the positional limit.

Append `--skip-duplicates` only for independent greedy screening. Identical
IDs with different caps are distinct. The planner reports the original
one-based request numbers in `skipped_request` and `duplicate_of`. Do not
deduplicate timing repeats or reset checks. See the
[benchmark policy](../../../docs/rk1828/performance/benchmark-turnaround.md).

## Qwen4-9B-A3B inputs

The v1 TSV header is `specferry-qwen4-c128-v1<TAB>W8A16`. The v2 header is
`specferry-qwen4-v2<TAB>W8A16<TAB>512`. Both accept W4A16, W6A16 and W8A16.
Use literal tabs and keep the 40 layer records, per-layer embedding (PLE)
record and output record. V1 fixes capacity at 128. V2 accepts 128, 512,
1024 or 2048. All ten attention graphs and both rotary position embedding
(RoPE) tables must match that capacity. Check the
[qualified placements](../../../docs/rk1828/models/whole-model-coverage.md#c512-to-c2048)
separately from manifest support.

For a repeated single prompt, `--trace-request 2 DIR` samples the middle
request of three. On the overlapped schedule `helper_wait_ns` measures
the stage's blocking wait for the per-layer embedding projection. Worker
counters exclude the helper's concurrent graph calls. Do not add those
calls a second time. Compare the outputs and wall times of all three runs.

With a configured RK1828 build and `SPECFERRY_BUILD_RK1828_RUST=ON`, use
`cmake --build "$build" --target specferry_rk1828_qwen4_generate`. Check a W8A16
package without opening any graphs or loading the large embedding tables.

```sh
"$build/bin/specferry_rk1828_qwen4_generate" "$package/package.tsv" requests.ids 256 \
    --attention-kv ranged --prefill-pipeline 1 --workers-per-card 5 \
    --device-rows --paired-rows --independent-prompts --check-inputs
```

Each nonempty line in `requests.ids` is a complete whitespace-separated prompt.
Independent requests reuse the resident model and reset all history between
lines. For a single prompt spread over multiple lines omit `--independent-prompts`.
For W4A16 ranged KV use four workers per card and omit `--paired-rows`.
Only remove `--check-inputs` for a supervised run after the board safety checks.
The offline check validates request bounds, metadata and table sizes. Graph
binding checks actual port names, FP16 layout, dimensions and strides.

For a prompt of length `P` on a graph of capacity `C`, at most `C - P + 1`
outputs fit. The last prediction is returned before it becomes a model input.
The stop reason is `eos` for either end-of-sequence (EOS) token 248046 or 248044,
`capacity` if the graph shortened the requested limit, or `max_new_tokens`
otherwise. EOS wins ties and counts toward output length. Only 248044 separates
n-gram history. For `N`
actual outputs and time to first token (TTFT), report `N / wall` and, when
`N > 1`, `(N - 1) / (wall - TTFT)`.
Forced Decode replay consumes every supplied reference ID in a separate reset
run and contributes no throughput samples.

## Compare independent requests

`specferry_rk1828_length_report --pool-by-length first.log second.log > lengths.tsv` accepts
the independent request records from either runner. Without explicit pooling,
supply one log with a unique request per input length. Use one model, policy,
schedule and ordered prompt set per invocation. The tool groups by input
length, pools counts and durations across logs, and reports median TTFT and
reset time. Its rates use `sum(N) / sum(wall)` and
`sum(N - 1) / sum(wall - TTFT)`. A group with no Decode steps reports `NA`.

For each length and request number the first output ID sequence is the
reference. A mismatch prints its file, line and first differing token,
writes the table and returns failure. `--allow-id-mismatch` keeps the warnings
and permits exploratory comparisons. A lone sample has no repeat to check.
When pooling, use different request numbers for distinct prompts of equal length.
These numbers separate ID checks only. Timing statistics still pool samples
of equal input length. For a per-request comparison, separate logs by prompt
IDs, cap, capacity and execution policy before invoking the report. The
[release ledger](../../../docs/rk1828/performance/context-scaling.md#release-coverage)
keeps those cases separate and uses medians of per-request rates.

The report uses the standard library alone. On a host without the board SDK,
build it directly from this directory with
`rustc --edition 2021 ../../cli/rk1828_length_report.rs -o "$build/specferry_rk1828_length_report"`.

## Attention checks and memory estimate

Each FP16 key or value input has shape `[1,1,C-1,256,16]` in NC1HWC2. The mask
uses `[1,1,1,C,16]`. Each dense NCHW output uses `[1,2,C,256]`. Ranged KV reads
the last 512 bytes of each head from both outputs. For input position `i < C-1`
it writes one 8192-byte stripe per input at byte offset `8192*i`. Position
`C-1` has no successor and performs no stripe write.

| Capacity | Scratch offsets per output (bytes) | Host mirrors for ten layers (MiB) | Corresponding ports on a three-attention card (MiB) |
| ---: | ---: | ---: | ---: |
| 128 | 65024, 130560 | 22.38 | 6.71 |
| 512 | 261632, 523776 | 90.00 | 27.00 |
| 1024 (estimate only) | 523776, 1048064 | 180.16 | 54.05 |

Inputs, outputs and mask together require `18464*C - 16384` bytes per layer.
RoPE adds `256*C` bytes once. With 1259.5 MiB for embeddings and 63.75 MiB for
DeltaNet state, these host buffers total 1345.66 MiB at C128 and 1413.38 MiB
at C512. Applying the 67.71 MiB increase to the [historical one-worker-per-card
M1 peak](../../../docs/rk1828/experiments/qwen4-pipeline-results.md) of 1370.4 MiB gives
roughly 1438 MiB under that same schedule. Measure process peak RSS for the
selected worker count. Port sizes alone cannot establish card DDR peak, SDK
workspace or allocator requirements.

The standalone `specferry_rk1828_attention` probe accepts a trailing
`--capacity 512` and defaults to 128. For a fresh export, compare full and
ranged outputs, both KV histories and masks over consecutive positions, the
last writable stripe, the final row and reset. For generation, compare IDs on
a shared short request before timing longer prompts. Record actual counts,
stop reasons and any ID differences alongside throughput.
