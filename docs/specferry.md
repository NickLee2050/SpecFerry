# Compile, benchmark and analyze with specferry

> 在仓库根目录构建后，用 `specferry help examples` 查看示例，`manage jobs` 查看任务，
> `analyze performance` 查询性能。读取指定目录用 `--location`。用`manage workspace --test`运行离线测试。
> 历史记录不能证明设备当前健康，缺少对照依据时不计算倍率。

Start with the [workflow guide](cli/workflows.md) and the
[generated command reference](cli/reference.md). Use `compile` and `bench` with
`--dry-run` for an offline preview. Submitting without a preview can execute work.
Queries are offline unless you explicitly request a live or remote check.
Each hardware benchmark needs a registered supervisor or an existing supervised workflow.
Select a run directory to read existing records without resubmitting work.

## Build and try

From the repository root, build the CLI first with Rust 1.85 or newer.
Only the initial build needs registry access if the locked dependencies are missing.
Local settings, device SDKs and model files are optional for offline queries.

```sh
cargo build --locked -p specferry
```

If your distribution provides a versioned Cargo command, use it for this first build.
Cargo reads the target directory from `.cargo/config.toml`. If you override it, pass
`--target-dir build/cargo` so the CLI lands in the directory on the project PATH.
For an existing checkout with a custom `[host].cargo_home`, use that cache as
`CARGO_HOME` for the first build too. Subsequent builds use the
[project settings](#build-environments-and-offline-tests) offline.

### Shells, editors and Codex

Use these settings only in a trusted checkout. They put the debug binary directory
and project root on PATH. No shell startup files or global configuration are needed.

- **VS Code on Linux**. Open a new integrated terminal in the workspace.
  The checked-in settings and tasks use the same PATH. The **first build** task
  accepts a Cargo executable. Subsequent tasks invoke `specferry` by name.
  **Build CLI** submits a local compile job. Check `specferry manage queues`
  first. Dispatch may also start pending work in other unpaused queues.
  For an isolated CLI rebuild use **first build**.
- **Bash or Zsh**. For an ordinary terminal outside VS Code, run
  `source <(build/cargo/debug/specferry manage env --shell)` once per shell.
- **Codex**. [AGENTS.md](../AGENTS.md) requests setup on demand. In a trusted
  checkout, the first development task that needs a missing or misdirected CLI
  can prepare the local PATH. No per-session check or marker file is needed.

#### Codex setup on demand

1. Work from the checkout root. If `build/cargo/debug/specferry` is missing, build it
   as described above. If it already works, skip compilation.
2. Inspect the checkout's ignored `.codex/config.toml`. If access is restricted,
   do not assume the file is missing. Never follow a configuration link outside
   the checkout or replace unrelated settings.
3. Set only `PATH` under `[shell_environment_policy.set]` when missing or stale.
   Use a TOML string with literal absolute paths, starting with this checkout's
   `build/cargo/debug` and root. Preserve the remaining absolute directories in
   order, dropping duplicates and temporary `codex-path` and `codex-arg0*` entries.
   Codex does not expand `$PATH` or workspace variables here. Keep custom settings
   intact if a safe merge is unclear.
4. Check the actual command environment in a fresh Codex session. Run
   `command -v specferry` and `specferry --version` as two independent commands.
   The first must resolve to this checkout's debug binary. A successful build,
   a VS Code terminal or an isolated app-server check cannot verify an existing
   conversation. If it retained the old environment, reopen the trusted project
   in a fresh app-server session. Avoid repeated exports and interactive shells
   kept open to hold PATH. Refresh stale paths after moving the checkout.

#### Try the CLI

After activation, try the following commands.

```sh
specferry help commands
specferry manage env --check --compact
specferry manage workspace --test
specferry analyze performance --model qwen3.5-0.8b --precision w6 --compact
specferry analyze performance --view compare --model qwen3.5-0.8b \
  --backend specferry,llm-session --precision w6 --input 64
specferry analyze performance --view compare --model qwen3.5-9b --precision w4,w6 --compact
specferry analyze performance --target np101-soc --location tests/fixtures/specferry/soc --json
specferry analyze performance --target np101-ep --location tests/fixtures/specferry/ep --json
```

The workspace member in [cli/](../cli/) builds a single executable. The existing
[framework entry points](../framework/cli/) still run inference.

Use `specferry manage workspace` to inspect the [output directories](workspace.md)
without SDK discovery or cleanup. Review the reported paths before moving files.

## Discover commands

Run `specferry` without arguments for a short offline guide, including outside a checkout.
Browse `specferry help commands --compact` and `specferry help bench`.
Inspect options with `specferry help bench model`. Use `help targets`,
`help profiles --target rk1828` and `help experiments` for built-in choices.
Use `manage env --check` for local prerequisites and `analyze runs` for historical evidence.
Scripts can request `--json`.

The [command reference](cli/reference.md) and Linux manual use the same command tree.
After building the current CLI, update the reference and install the local manual with

```sh
specferry help --format markdown > docs/cli/reference.md
mkdir -p build/man "$HOME/.local/share/man/man1"
specferry help --format man > build/man/specferry.1
install -m 644 build/man/specferry.1 "$HOME/.local/share/man/man1/"
man specferry
```

## Offline workflow

The root Cargo workspace shares one lockfile. `cargo test --locked` runs the CLI,
shared inference and Linux process guard tests without a vendor SDK. See the
[RKNN3 build](rk1828/deployment/qwen4.md#board-build) for the optional device crate.

```sh
specferry analyze measurements --location measured.0.json --json
specferry analyze budget --location observations.json --deployment exact-key --cap 64
specferry analyze output --reference ref.f16 --actual result.f16 --dtype f16 --elements 4096 --atol 0.001
specferry manage artifacts --verify package
specferry manage artifacts --stage package --output new-copy
```

- `analyze measurements` accepts measured JSON or a directory of `measured.*.json` records.
  Use `post_first_tokens_per_second` for Decode across requests. The legacy
  interval rate excludes gaps between recorded steps.
- `analyze budget` takes an array of reviewed, untraced observations with `deployment`,
  `source`, `generated`, `first_seconds` and `total_seconds`. It estimates
  (cap − 1) / (1.25 × fastest shorter Decode rate) for the exact deployment.
  The default 60 s screen cannot authorize a run. Use `analyze ledger` for
  [released queues](rk1828/performance/context-scaling.md).
- `analyze output` compares flat little-endian tensors in bounded blocks. Use
  `--bitwise` for exact encodings or set tolerances relative to the first file.
  With no tolerance use `--check` to require equal values. Size errors and nonfinite data always fail.
  The caller must supply the correct layout.
- `manage artifacts pack-session --tables TABLES --model MODEL --output OUTPUT [--tail SECOND_MODEL]` stages local
  C2048 M128 Session exports. Use the embedding directory and the E4B model
  or both Qwen3.5-9B segments in order. Keep each model beside its matching
  `.weight` and `.safetensors`. The command splits weights, extracts the
  blocked rotary tables and writes a manifest. Check the compiler reports
  for width, precision and memory before use. Keep deployment records and
  use the supervised runners with `--local-e4b` or `--local-9b`.
- `manage artifacts pack-gemma --embedding EMBEDDING --front FRONT --tail TAIL --output OUTPUT [--capacity 2048]` builds a local
  Gemma4-12B package (default C1024). For ranked Gemma4-14B W6 use
  `manage artifacts pack-gemma --embedding EMBEDDING --front SEG0 --tail SEG3 --output OUTPUT --middle SEG1 SEG2 --capacity 2048`.
  Use ordered `*_segN.rknn` files with matching weight and rotary files.
  Packaging does not authorize device execution. `--stage` copies a complete directory to
  a new location, verifies the copy and publishes it without replacement.
  Both require free space for a full copy. Use a trusted, immutable source tree
  and a private destination parent. `--verify` checks file inventory and hashes
  against SHA256SUMS or an NP101 SoC bundle.json using Linux sha256sum.
  This checks package contents only. SDK identity, deployment records, executable
  policy, memory admission and board recovery remain the platform adapter's job.
  Run before adding deployment metadata. Explicit file operands use the working directory.

## Linux process supervision

Build with `-DSPECFERRY_RUST_SUPERVISOR=ON` to select the Rust process guard
for a native host build. It retains the readiness pipe, independent deadlines,
stop channel, process group cleanup and child evidence. The platform policy owner
must supply those channels and check release. Keep the C++ guard for SoC bundles.
The RK1828 `bench requests --supervisor` argument still requires the complete
board policy adapter. Never pass this lower-level process guard there.

## Locations and output

- Without `--location`, discovery walks up to a checkout containing CMakeLists.txt and
  tools/benchmark. Results default to the published RK1828 ledger. Supply a run path
  for NP101 measurements. For status and logs, discovery checks immediate RK1828
  queue directories and the NP101 recovery marker in .cache/runs. Multiple sources
  require a choice. It never selects the newest directory by timestamp.
- `--location` selects a repository, supported run directory or file. A missing explicit
  path is an error. Use `--target` with `analyze performance` to filter by execution target.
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
belong to `manage jobs --status`. Missing metadata stays unknown, including model, precision or input
length. Consumed positions can include prior state.

For raw requests, output throughput is N / total_seconds and post-first-token Decode is
(N − 1) / (total_seconds − first_token_seconds) for N > 1. Rates are in tok/s.
The retained [EP and SoC timing fixtures](../tests/fixtures/specferry/) come from
OPT generation and Qwen3.5-0.8B generation respectively. They retain timing fields
and token counts without token IDs or machine identifiers. Earlier NP101 reports used
the sum of token intervals for Decode, so the last decimals can differ.

## Comparisons

Supply one axis in baseline,candidate order. A fixed filter on the other axis is allowed.
To compare two explicit files, use `specferry analyze performance --view compare --location FILE --candidate OTHER`.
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
specferry manage jobs --status --location "$queue" --compact --limit 1
specferry manage jobs --log --location "$queue" --errors --limit 5
specferry manage jobs --log --location "$queue" --name n4-seed --tail 5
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
and up to 64 files in total. Use --name to narrow the search. Each file contributes at
most 64 KiB of complete-line starts and 100 trailing lines by default. JSON ranges give
byte offsets. --errors uses keyword matching after tail selection, groups identical
messages per file, and retains first and last offsets and timestamps. A timestamp can
come from a preceding event. Read the original log for exact attribution. Empty output
does not rule out faults outside the selected range.

## Find evidence and identify gaps

```sh
specferry analyze context --compact
specferry analyze runs --compact
specferry analyze runs --search q6-combined --compact
specferry analyze runs --name rk1828:.cache/rk1828/grouped-recovery-1221 --compact
specferry analyze coverage --features --compact
specferry analyze coverage --location "$np101_run" --json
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
specferry analyze impact --change framework/devices/rk1828/graph/graph.cpp --compact
specferry analyze grouping --location .cache/rk1828/grouped-recovery-1221 \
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

For a supervised device query, the native Rust Gemma, Qwen and segmented Qwen
Session runners accept `--inspect-config` in place of the prompt file, token
limit and optional request index. Omit `--progress`. For example, the supervisor
can pass `specferry_rk1828_gemma_session DEVICE E4B_DIRECTORY --inspect-config`.
This loads one stage at a time, queries its compiled attention settings, KV length
groups and page types per core, and closes it without generation. Keep the usual
deployment, memory and delayed release checks. Numeric enum values follow
the installed RKNN3 header. The queries do not show active kernels or execution
times. An empty page list does not imply the absence of KV storage.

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
specferry bench requests --location requests.tsv --profile qwen4-w6 --compact
specferry bench requests --location requests.tsv --profile qwen4-w6 --mode compare \
  --supervisor "$fresh_supervisor" --output "$new_run"
specferry manage jobs --status --location "$new_run"
```

- Default `grouped` preserves order and duplicates, up to three requests and
  900 reserved seconds per process. Set `--max-group` and `--budget` to change
  those limits. Reserve the entire launch including observation and release.
  The sum of reservations is fixed before launch.
- `independent` starts a process per row. `compare` runs independent controls
  first and checks each grouped output against its unique tag. Include the
  same prompt under distinct tags for A/B/A. Seeds run once in isolation.
- Use `screen` instead of `request` only for disposable screening rows.
  In grouped mode, within a contiguous run of screens, the first matching
  token sequence and cap wins. A seed or ordinary request breaks the run.
  Preview reports aliases under `skipped`. The queue saves them in
  `control/skipped.json` without inventing new timings. Independent and
  comparison modes keep every row.
- Use one verified deployment per queue. `gemma12-w4` covers Gemma4-12B
  W4A16 C2048 two-stage Session and splits on cap changes. `qwen4-w6` covers
  Qwen4-9B-A3B W6A16 C512 with the combined layout and independent prompts.
  Additional native profiles awaiting hardware comparison are listed below.
  All require input length plus cap within capacity.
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
| qwen35-9b-w4 | `PROMPTS MAX_CAP 1 --greedy --pipeline-delta --requests` for Qwen3.5-9B grouped C512 |
| gemma4-14b-w6 | `PROMPTS MAX_CAP 1 --greedy --ranged-kv --requests` for Gemma4-14B-A4B grouped C512 |
| gemma4-e4b-w4 | `PROMPTS MAX_CAP 1 --greedy --requests` for Gemma4-E4B packed C1024 M128 |

For the three additional profiles, grouped jobs append `--request-caps CAP,...`.
Pass the two C512 argument lists to the dense runner after the package.
For E4B, bind both banks, check IDs and forced ID in the supervisor, followed by
`MAX_CAP 1 AUDIT_DIR --greedy --requests PROMPTS` and optional caps. Keep the
arithmetic and forced audits out of measured trials. Do not mix M1 tails into
this wide-only comparison.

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

## Build environments and offline tests

Run `specferry manage env --target rk1828 --check` to check local paths and architecture, then
`specferry manage env --target rk1828 --paths` to see the child settings. Neither probes hardware.
`specferry manage env --exec -- cargo --version` runs a trusted local utility in the
checkout with these settings. Device commands still require supervision.

For nonstandard installations, copy the tracked
[example](../.specferry/local.example.toml) once and uncomment the paths you need.
Git ignores the private copy and all other files in that directory.

```sh
test -e .specferry/local.toml || cp .specferry/local.example.toml .specferry/local.toml
```

Relative paths resolve from the checkout. Only `cargo_home` and `rust_bin` inherit from host.
Use `--set key=path` with `manage env --paths`, `--exec` or `--shell` to override one setting. Omit optional paths
to use tool discovery or system defaults. If you change Cargo's cache directory,
run `specferry manage env --exec -- cargo fetch --locked` once before
offline builds. Check each target separately with `specferry manage env --target TARGET --check`.

For host and RK1828 commands, an explicit `rust_bin` pins a directory containing
both Cargo and rustc. Without a pin the CLI checks paired tools on PATH in order,
then checks `/usr/lib/rust-*/bin` from the highest numeric version down. Both
tools must report at least the CLI's minimum Rust version for automatic selection.
To see which compiler a build will use, run `specferry manage env --exec -- rustc --version`.
The CLI refreshes cached CMake tool paths when configuring host and RK1828 builds.

`specferry compile program --name runtime --target rk1828 --implementation all` isolates the two validated Release targets
in `build/rk1828/{cpp,rust}/release`. The default selects Rust. A C++ control
keeps the Rust Qwen4 generator linked to the old bridge. Build records use checkout-relative paths.
CMake reads the selected SDK paths from the child environment.
Preview both NP101 builds with
`specferry compile program --name runtime --target np101-ep,np101-soc --dry-run`.
Use `specferry manage workspace --test` for host tests or add `--target TARGET`.
Cross-built SoC tests require a supervised device. Only preview them on the host.

## Remote model packages

`specferry manage env --compile-host fpga03 --check` inspects storage and transport tools.
Use the [compiler workflow](cli/workflows.md#compiler-and-device-boundaries)
with an authorized exporter and explicit peak budgets. Long jobs support
`--background`. The exporter must write a complete manifest in the package,
keeping SDK reports and temporary files in a sibling directory. Publication
rejects unlisted files and links. Inspect logs under `~/models/SpecFerry/jobs`
on failure. Retrieve a completed package from `~/models/SpecFerry/packages` with
`specferry manage artifacts --fetch PACKAGE --output NEW_DIR`. Repeat a failed fetch
to reuse `.cache/transfers/<name>`. Reserve capacity for this cache and a verified
final copy. Fetch does not authorize device use.

## Change a running queue

Use the printed run directory and an exact job ID from `specferry manage jobs --status --location RUN`.
Only controllers started with support for queue edits accept these commands.

```sh
specferry manage jobs --status --location "$run"
specferry manage queues --location "$run" --next grouped-0004
specferry manage queues --location "$parity_run" --stop-after gemma-rk
```

`--next` selects the next pending job. Later requests replace that choice
until the controller takes the job. All other jobs keep their order. A
scheduled group stays intact. Jobs cannot cross a seed or move between
independent and grouped phases. For `rust-parity`, use the parent directory
and profile job IDs such as `qwen-control`. Each C++ arm precedes its Rust arm.
The supervisor still enforces the original budgets and release requirements.

`--stop-after gemma-rk` currently retains both Gemma arms and skips both Qwen arms. Both Qwen
jobs must still be pending with no priority request for either. It leaves
the original plan and all files intact. An accepted edit is a request.
Check `manage jobs --status` for execution and `analyze parity` for results. A trimmed report
compares only the retained pair. The original pause-based controller recorded
an operator stop as a hold. Its raw reason remains visible in `original_stop`.

## Backend parity workflow

`specferry bench parity --name rust-parity` previews four serial arms. Use `--dry-run` to
make preview explicit. A blank missing column means local supervisor and input
files exist. It cannot establish device health. Build the release pair first
with `specferry compile program --name runtime --target rk1828 --implementation all`. The default RK build selects Rust
for these entries. Gemma compares two Session adapters. Qwen compares the
C++ bridge and Rust SDK calls in the same Rust generator.

Configure the `[benchmark]` section from the [example](../.specferry/local.example.toml)
in a trusted checkout's private `.specferry/local.toml`. Device supervisors and
recovery policies are machine-specific and excluded from version control.

Supply one 64-ID line per profile in `gemma12-w4.ids` and `qwen4-w6.ids`.
Each adapter implements the [board supervisor interface](#board-supervisor-interface).
The parent owns the board lock across all jobs. Adapters must honor that lock,
verify the actual runner and deployment, enforce the job deadline, and retain
the node check and measured release logs in `monitor/results/{nodes,measured}`
under each job. See [release checks](../cli/platform/rk1828/release.rs).
A missing record, a changed deployment within an arm or a mismatch stops the run.

After admission, `specferry bench parity --name rust-parity --background` submits an independent
user systemd unit. New runs live under `.cache/rk1828/parity-<id>/`.
Use the printed directory with `manage jobs --status`, `manage jobs --log` and
`analyze parity` via `--location`. The total reservation is a ceiling, not an ETA.
Each arm measures a six-token seed in isolation before grouping two 16-token
caps with a reset. Seed costs remain in the child queue evidence. The report
covers only the repeated requests. It compares IDs and stop conditions and
reports sampled host RSS separately from device release. A successful service
launch or missing terminal event cannot certify completion. Preserve partial
runs for investigation. Never restart a prior controller.
