# Query and schedule experiments with specferry

> 在仓库根目录构建后，用 `specferry results` 查询记录，`compare` 做同条件对照，
> `status` 查看最后一次任务事件，`logs` 提取日志。显式指定位置用 `--location`。
> 历史记录不能证明设备当前健康，缺少对照依据时不计算倍率。

Queries and schedule previews read local files only. They never start a worker, contact a board, change a recovery
marker or execute an archived script. Only an explicit schedule with a supervisor and a new output directory runs benchmarks.

## Build and try

From the repository root with Rust 1.85 or newer, run the following commands.
The initial build needs registry access unless the locked dependencies are cached.

```sh
cargo build --locked --manifest-path cli/Cargo.toml
export PATH="$PWD/build/cargo/debug:$PATH"
specferry --help
specferry results --model Qwen3.5-0.8B --precision w6 --compact
specferry compare --model Qwen3.5-0.8B --backend specferry,session --precision w6 --input 64
specferry compare --model Qwen3.5-9B --precision w4,w6 --compact
specferry results --platform np101 --location tests/fixtures/specferry/soc --json
specferry results --platform np101 --location tests/fixtures/specferry/ep --json
cargo test --locked --manifest-path cli/Cargo.toml
```

The independent crate in [cli/](../cli/) builds a single executable. The existing
[framework entry points](../framework/cli/) still run inference.

## Locations and output

- Without `--location`, discovery walks up to a checkout containing CMakeLists.txt and
  tools/benchmark. Results default to the published RK1828 ledger. Supply a run path
  for NP101 measurements. For status and logs, discovery checks immediate RK1828
  queue directories and the NP101 recovery marker in .cache/runs. Multiple sources
  require a choice. It never selects the newest directory by timestamp.
- `--location` selects a repository, supported run directory or file. A missing explicit
  path is an error. `--platform rk1828` or `--platform np101` narrows discovery.
- Use one of `--compact` (tab-separated, ten rows by default), `--verbose` (all fields)
  or `--json` (one document). `--limit N` sets a positive row limit after aggregation.
  In JSON, `total` counts filtered rows before truncation, `omitted` counts hidden rows,
  and `incomplete` flags parse errors. Missing values appear as a dash or JSON null.
- Exit 0 means the query completed, even for an empty selection or a recorded fault.
  Exit 1 indicates an input or output error. Valid rows survive row-level failures.
  Exit 2 indicates incorrect usage. Read warnings and diagnostics on stderr.

## Generation results

The RK1828 reader accepts the [published TSV](rk1828/performance/generation-coverage.tsv)
or a file with the same named columns. It preserves schedules, sample counts, ranges,
setup, reset, and the source alias. Use `--model`, `--backend`, `--precision` or
`--input` to filter. W4, W6 and W8 abbreviate W4A16, W6A16 and W8A16.
Published medians are read directly. Diagnostic and capacity-excluded rows stay visible.

For NP101, point to one measured JSON file, or a run with measured.N.json files directly
in it or under board/native (SoC), native (SoC) or device (EP). Select one directory
if multiple groups exist. The reader uses platform.json and initialization.json where
available. A result.json with adjacent measurements resolves to those records. A
performance-only result.json with request counts is a summary. Health-only reports
belong to `status`. Missing metadata stays unknown, including model, precision or input
length. Consumed positions can include prior state.

For raw requests, output throughput is N / total_seconds and post-first-token Decode is
(N − 1) / (total_seconds − first_token_seconds) for N > 1. Rates are in tok/s.
The retained [EP and SoC timing fixtures](../tests/fixtures/specferry/) come from
OPT generation and Qwen3.5-0.8B generation respectively. They retain timing fields
and token counts without token IDs or machine identifiers. Earlier NP101 reports used
the sum of token intervals for Decode, so the last decimals can differ.

## Comparisons

Supply one axis in baseline,candidate order. A fixed filter on the other axis is allowed.
To compare two explicit files, use `specferry compare --location FILE --candidate OTHER`.
For cross-platform comparisons both records need compatible model, request_id, input length,
context capacity, output limit, decoder precision, timing scope, output count and stop reason.
NP101 JSON uses input_tokens, max_new_tokens and stop_reason for those request fields.
A raw generation with unknown metadata can be shown without a ratio.

Only the repository ledger uses the [reviewed family fixture contract](rk1828/performance/context-scaling.md#release-coverage)
for request identity. That contract requires exact prompt IDs before publication.
External TSVs must add a request_id column identifying the exact request. Do not use
input length alone as an ID. Missing, ambiguous and incompatible pairs show a reason.
Only single and repeated generation rows qualify. A single observation is descriptive.
Check placement, head and KV precision separately before interpreting a backend gap.

- ttft_x divides baseline time to first token by candidate time.
- decode_x and output_x divide candidate rates by baseline rates.
- A ratio above one favors the candidate. JSON includes both source rows.

## Recorded status and logs

These examples need a local queue archive. Substitute the path to your run.

```sh
queue=.cache/rk1828/queue-1220-1255
specferry status --location "$queue" --compact --limit 1
specferry logs --location "$queue" --errors --limit 5
specferry logs --location "$queue" --job n4-seed --tail 5
```

RK1828 queues use control/jobs and evidence/tasks.tsv. The last complete event per
job wins. An unfinished final line generates a warning. Controller holds take precedence.
Job completion does not establish that every subcase passed. The optional estimate
is remaining seconds at the last event, assuming serial work of one kind, at least three
completed durations and a full remaining duration for a running job. Unknown estimates
are null. Recorded running events do not confirm a live process.

NP101 status reads preflight.json, health.json, result.json, board/result.json,
incident.json and np101-recovery-required.json at the selected location. Select the
directory containing the marker to inspect it. A positive run cannot clear it. Missing
markers leave recovery unknown. The CLI cannot authorize a device run.

Logs accept a .log file, RK1828 queue, or NP101 run with native, supervisor, monitor,
postflight or kernel stream logs. Queue queries read archived `evidence/<job>.log` files
and scheduler logs under `results/<job>/`, including failure and deferral diagnostics.
They include the controller log when present
and up to 64 files in total. Use --job to narrow the search. Each file contributes at
most 64 KiB of complete-line starts and 100 trailing lines by default. JSON ranges give
byte offsets. --errors uses keyword matching after tail selection, groups identical
messages per file, and retains first and last offsets and timestamps. A timestamp can
come from a preceding event. Read the original log for exact attribution. Empty output
does not rule out faults outside the selected range.

## Find evidence and identify gaps

```sh
specferry context --compact
specferry experiments list --compact
specferry experiments search q6-combined --compact
specferry experiments show rk1828:.cache/rk1828/grouped-recovery-1221 --compact
specferry coverage --features --compact
specferry coverage --platform np101 --location "$np101_run" --json
```

Use the same location for discovery and lookup. IDs refer to the selected tree.
The example archive needs local data. The context view reports recorded events and
holds, without querying live processes. Search keeps repetitions and schedules.
Symbolic aliases do not add observations. A coverage count includes diagnostic
executions and separates capacity exclusions. The feature view describes selected
paths only. NP101 observations have no assumed matrix size. Neither view certifies
output quality or clears a recovery hold.

## Estimate benchmark work

```sh
specferry bench impact --change framework/devices/rk1828/graph.cpp --compact
specferry bench plan --location .cache/rk1828/grouped-recovery-1221 \
  --prefix sess-u4-expanded- --max-group 3 --budget 900 --compact
```

Impact suggests regression scope from the RK1828 coverage table. Unrecognized
execution changes trigger broad review. The table alone cannot authorize reuse.
Plan simulates independent, released Gemma two-stage Session launches with the
same output cap per group. The budget is in seconds. The estimate removes repeated
setup only. Reset, release, correctness and net savings require a supervised run.

The separate Gemma Session executable accepts a trailing `--progress FILE` for
a new, exclusive file. A flushed block ends with `provisional_request=N`.
Keep partial output on failure. Publish a group only after checking every request
against its independent control, normal exit, kernel health and delayed release.

## Schedule bounded RK1828 benchmarks

Use a fresh tab-separated request table with this header. Each ID field holds one
full prompt as space-separated unsigned token IDs. The short IDs below only
illustrate the format. Use real prompts for a supervised run.

```tsv
tag	kind	cap	seconds	ids
short	seed	6	282	1 2
a1	request	16	282	1 2
b	request	6	282	3 4 5
a2	request	16	282	1 2
```

```sh
specferry bench schedule --location requests.tsv --profile qwen4-w6 --compact
specferry bench schedule --location requests.tsv --profile qwen4-w6 --mode compare \
  --supervisor "$fresh_supervisor" --output "$new_run"
specferry status --location "$new_run"
```

- Default `grouped` preserves order and duplicates, up to three requests and
  900 reserved seconds per process. Set `--max-group` and `--budget` to change
  those limits. Reserve the entire launch including observation and release.
  The sum of reservations is fixed before launch.
- `independent` starts a process per row. `compare` runs independent controls
  first and checks each grouped output against its unique tag. Include the
  same prompt under distinct tags for A/B/A. Seeds run once in isolation.
- Use one verified deployment per queue. `gemma12-w4` covers Gemma4-12B
  W4A16 C2048 two-stage Session and splits on cap changes. `qwen4-w6` covers
  Qwen4-9B-A3B W6A16 C512 with the combined layout and independent prompts.
  Both require input length plus cap within capacity.
- For caps above eight, put a two-to-eight-token seed before the first group.
  Only shorter completed outputs from earlier released jobs in this run count
  toward [Decode admission](rk1828/models/whole-model-coverage.md#decode-admission).
  One missing control or inadmissible row defers the whole group. A drained queue
  may contain deferrals. No ratio is reported for incomplete comparisons.

### Board supervisor interface

Supply a trusted, synchronous local executable from the fresh board controller.
The scheduler passes the job directory, total seconds, profile and runner arguments
as separate arguments without a shell. No supervisor means preview only.
Keep the controller and monitoring independent of the terminal for long runs.

| Profile | Arguments following the profile |
|---|---|
| gemma12-w4 | `PROMPTS CAP --progress FILE` |
| qwen4-w6 | `PROMPTS MAX_CAP 1 --independent-prompts` followed for grouped jobs by `--request-caps CAP,...` |

The supervisor binds the allowlisted runner, package, libraries, placement and
policy. Insert Qwen layout flags **before** the trailing request caps. Validate
the inputs, enforce the fixed deadline and [board safeguards](rk1828/deployment/inference-roadmap.md#before-any-future-board-work),
and wait for delayed release. The CLI checks elapsed time on return and cannot
terminate a stalled board worker. The supervisor must enforce that limit.

Write runner output to `stdout.log`, exit code to `status`, and a stable,
nonempty deployment identity to `deployment` in the job directory. Record
`pass` and `released` only after successful supervision. Any hold, supervisor
error, malformed generation, identity change or comparison mismatch stops
the queue. Preserve partial logs. Only `accepted.json` paired with a final
`done` event qualifies a group. See `evidence/summary.json` for supervisor
wall times by arm and the independent/grouped ratio excluding seeds.
