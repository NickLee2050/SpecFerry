# SpecFerry workflows

Use `specferry help commands` to browse the workflow in order. Use
`specferry help bench model` for a command's parameters, `specferry help profiles`
for registered RK1828 interfaces and `specferry help examples` for short examples.
The [reference](reference.md) is generated from the same command definitions.

| Command | Object or operation |
| --- | --- |
| `compile` | Model, operator or program build |
| `bench` | Model, operator or program execution |
| `analyze` | Definition, compilation, performance, output or coverage |
| `manage` | Environment, models, artifacts, workloads, queues, jobs or workspace |

Use `manage jobs` for workflow submissions. Inspect a recorded controller
with `manage jobs --status --location RUN` and its logs with
`manage jobs --log --location RUN`. Keep a single controller per queue.
See the [operator guide](../specferry.md) for setup and supervision.

## Inspect and plan offline

```sh
specferry manage env --target rk1828,np101-ep --show
specferry manage env --compile-host fpga03 --init --dry-run
specferry manage models --name qwen4-9b-a3b
specferry manage artifacts --model qwen4-9b-a3b
specferry manage workloads --name dinner-96
specferry compile program --name runtime --target rk1828,np101-soc --dry-run
specferry compile model --name qwen4-9b-a3b --layers 0-3 --cores 1,2 \
  --shape-mode dynamic --tokens-per-pass 4,128 --target rk1828 --dry-run
specferry bench model --name qwen4-9b-a3b --workload dinner-96 --target rk1828 --dry-run
```

A preview lists candidates, eligibility and exclusion reasons. It cannot prove
hardware readiness. Use `--json` to see effective values, sources, reservations
and dependencies. Use `--compact` for a short table.

- `--name` selects the primary object. For `bench` it can be inferred from one
  artifact or producer. `--job-name` names an invocation. Repeat `--tag` to classify
  it. A tag creates no dependency.
- `--compile-host` selects the compiler. `--target` selects execution environments.
  Comma-separated and repeated targets are deduplicated in first-seen order.
  `native` refers to local host tools. `--device` selects a particular runtime
  device or an ordered set for one job. `--backend` selects `specferry` or
  `llm-session`. `--implementation` selects the runtime language on local builds.
- A layer range is inclusive. Omitting the layer and component selects the model
  scope declared by the artifact. Static `--tokens-per-pass 4,128` expands to two
  builds. Dynamic mode requests both shapes in one build. `--cores 1,2` doubles
  either plan. It does not control compiler parallelism.
- `--plan FILE` reads a TOML settings table. CLI options override plan settings,
  followed by local defaults, object defaults and target defaults. Arrays replace
  earlier arrays. Device selections for different targets belong in separate
  target sections. Immutable deployment attributes must match.

```toml
targets = ["rk1828", "np101-soc"]
[target-options.rk1828]
backend = "llm-session"
[target-options.np101-soc]
backend = "specferry"
```

## Define objects and prepare a machine

[config/catalog.toml](../../config/catalog.toml) holds portable definitions.
Local additions and overrides go in `.specferry/catalog.toml`. Give a new model a
unique key, family, variant, layer count, components and its actual checkpoint revision.
A target may reuse an existing adapter. New device protocols require an adapter
and a supervisor. Adding a catalog entry alone cannot enable a new executor.

Use `manage models --name NAME --target TARGET --retire` for one combination.
Omit `--target` to retire a model everywhere. Use `manage env --target TARGET
--retire` to disable a target. Preview with `--dry-run`. Use `--restore` at the same
scope to remove a local restriction. These commands update `.specferry/retired.toml`.
They leave files, running supervisors, past attempts and project exclusions intact.
The scheduler checks availability again before starting or retrying a job.

See [local.example.toml](../../.specferry/local.example.toml) for manual settings.
`manage env --show` reads observations offline. `--check` runs a live tool check
without writing. `--init` fills missing observations. `--refresh` updates verified
ones and marks previous records stale on error. Local and remote observations
are stored separately under `.specferry/`. They never authorize device access.
`--compile-host fpga03 --check` inspects transport tools and host resources.
Use `manage env --target np101-soc --location RUN --show` for recorded NP101
recovery evidence. Live NP101 execution remains outside this scheduler.

## Submit, inspect and control work

Try the following CPU-only tasks in an idle checkout. A dispatcher considers
**all eligible work in unpaused workflow queues**, including previously queued jobs.
Choose fresh job names on subsequent runs.

```sh
specferry manage queues
specferry compile program --name cli --target native --job-name cli-build --enqueue
specferry bench program --from-job cli-build --tag startup --job-name start-cli
specferry analyze performance --job start-cli
specferry bench operator --name gemm --target native --tag control --background
specferry manage jobs --tag control
specferry analyze performance --tag control --operator gemm --format markdown
```

`--enqueue` submits without starting a controller. An active controller can pick
it up. `--background` starts a user systemd service which exits after dispatch.
Otherwise the caller waits. If service startup fails, check the saved queue
before resubmitting. `--request-id` detects repeated submissions. A CLI build
pins its binary per attempt for `bench program --from-job`. Native GEMM is a
small CPU control. Neither measures NPU speed.

```sh
specferry manage queues --type bench
specferry manage queues --name bench --pause
specferry manage jobs --queue bench
specferry manage jobs --name JOB --move-to 1
specferry manage jobs --name JOB --move-after ANCHOR
specferry manage jobs --name JOB --cancel
specferry manage queues --name bench --resume
specferry manage queues --run --background
specferry manage jobs --failed
specferry manage jobs --name JOB --log
specferry manage jobs --name JOB --retry
specferry manage workspace --job JOB
```

- Each queue has one type. `--position` and `--move-to` count from one in the
  pending list, including blocked jobs. Pausing leaves an active job alone.
  Resuming restores eligibility. Retry appends a pending attempt. Use `--run`
  when no dispatcher is active. Use `--if-version` to reject stale edits.
- `--depends-on` requires success. `--from-job` additionally binds a producer's
  package. `--build-tag` selects an existing set of registered artifacts.
  Failed dependencies skip their consumers. Independent work can continue.
- The scheduler owns a fixed lock, atomically records event revisions before
  snapshots and retains attempt evidence. Unresolved running owners require
  inspection. Never start a second copy or clear a fault marker on that basis.
  See [workspace layout](../workspace.md) for locations.

## Compiler and device boundaries

Local `compile program` builds the CLI or runtime with the existing build logic.
Use `compile program --name compiler-smoke --target native --compile-host fpga03`
for a remote C compilation without the model SDK. A trusted RK1828 model or
operator exporter needs `--script FILE --memory-mib N --scratch-mib N --package-mib N`
and the local `[export]` configuration. The worker checks its private RISC-V
toolchain, exports `SPECFERRY_REQUEST` as JSON and runs the script in fresh scratch.
The script reads persistent inputs from `SPECFERRY_MODELS` and produces
`package/SHA256SUMS` and the listed files. Never embed credentials in scripts.
See [remote packages](../specferry.md#remote-model-packages) for the protocol.

`[scheduler].compile_slots` limits concurrent compiles. The default is one.
Remote workers reserve memory and disk before compiling. The CPU check counts
workers, so account for each compiler's internal threads when choosing slots.
Resource deferrals stay blocked until another dispatch. Use `manage jobs --name
JOB --check-remote` for an explicit SSH lookup of the current attempt's evidence.
A missing exit record is inconclusive. Publication verifies the full manifest
before reclaiming that attempt's disposable scratch. Failures retain evidence.
Use `manage artifacts --fetch PACKAGE --output NEW_DIR` for a verified copy.

A deployed model needs an exact registered profile and a trusted synchronous
[supervisor](../specferry.md#board-supervisor-interface). Example local catalog
structure for an existing, independently verified deployment follows.

```toml
[artifacts.qwen4-9b-a3b-w6]
name = "qwen4-9b-a3b"
target = "rk1828"
profile = "qwen4-w6"
deployment = "replace-with-verified-deployment-id"
files = [".cache/deploy/example/package.tsv", ".cache/deploy/example/positions.tsv"]
[artifacts.qwen4-9b-a3b-w6.settings]
backend = "specferry"
precision = "w6a16"
context-capacity = 512
devices = ["card0", "card1", "card2", "card3"]
[workloads.dinner-96]
requests = ".cache/requests/dinner-96.tsv"
```

Register the supervisor under the same artifact key in `[supervisors]` in local.toml.
Include **every** required input in `files`. For `--from-job` use the producer's
job name as the artifact key, set `package` to a fresh directory under
`.cache/deploy/` and include files from that directory. Transfer and verification
precede the device lock. Missing input fails before device use.
An unregistered operator, partial model or profiling adapter cannot run on hardware.

The supervisor owns readiness, deadlines, budget checks, recovery rules and
delayed release. The controller checks deployment identity and monitor records.
After successful release, an explicit `numerical-invalid` file containing
`all-zero` or `tolerance-exceeded` excludes that group. Missing safety evidence or
unknown device failures stop board work. Queue resume cannot remove the stop.

## Read previous measurements

```sh
specferry manage jobs --location RUN
specferry analyze compilation --location RUN
specferry analyze performance --location RUN --view breakdown
specferry analyze output --location RUN
specferry analyze output --reference ref.f16 --actual result.f16 --dtype f16 --check
specferry analyze performance --location tests/fixtures/specferry/soc --target np101-soc
```

Replay times remain separate from generation. A ready file only records build
progress. A recorded release marker alone cannot establish current device health.
Use `--check`, explicit tolerances or `--bitwise` for tensor acceptance. A raw
comparison without a check reports numerical differences for diagnosis.
Zero norms have no defined relative error or cosine where the denominator is zero.
