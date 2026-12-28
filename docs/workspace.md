# Build outputs and local records

Run `specferry manage workspace` from a checkout to identify loose files or
unexpected entries in `build/`, `.cache/` and `.cache/work/`. The command is
read-only. It skips missing directories and does not walk builds, packages
or experiment trees. A reported path needs review, never automatic removal.

## Build

Keep generated programs, libraries, bindings, object files and build metadata
under the repository's `build/`. Never create a `bin/` under source or tests.

| Path under `build/` | Owner and purpose |
| --- | --- |
| `cargo/` | Cargo workspace targets, including `debug/specferry` |
| `workflow/<job>-<attempt>/` | CLI binaries pinned for dependent benchmarks |
| `<target>/<backend>/<mode>/` | CLI-managed CMake tree with its own `bin/`, Cargo output and `build.json` |
| `checks/<purpose>-<id>/` | Isolated compiler checks and temporary executables |
| `man/` | Generated manual pages |
| `compile_commands.json` | Editor selection, which may link to a build tree |

The CLI uses `host`, `rk1828`, `np101-ep` and `np101-soc`. RK1828 uses
`cpp` or `rust`. Other targets use `default`. Modes are `debug` and `release`.
Direct CMake builds can use a dedicated directory such as `build/ep` or
`build/soc`. Never configure a new CMake tree in a parent of other builds.
Preserve older absolute paths referenced by CMake, SDK settings or evidence.
For a different layout, configure a fresh tree and verify it before retiring
the original. Check the selected toolchain before moving any build directory.

## Cache

The ignored `.cache/` tree contains protected local data. Put each job in a
fresh directory. Keep source weights and retained packages on persistent
storage. Check the [storage rules](rk1828/deployment/storage.md) before staging.

| Path under `.cache/` | Contents |
| --- | --- |
| `rk1828/<run>/` | Board runs, including `parity-<id>/`. The shared lock stays at `rk1828/board.lock` |
| `runs/`, `np101/` | NP101 run records, recovery marker and local platform files |
| `recovery/` | Incident ledger, recovery evidence and holds |
| `models/`, `deploy/`, `requests/` | Local model assets, verified deployments and inputs |
| `transfers/<package>/` | Resumable copy from the compiler host, separate from the final destination |
| `reports/<purpose>-<id>/` | Offline checks, reports and logs, including failed attempts |
| `specferry/`, `ruff/` | Tool dependencies and caches |
| `specferry/scheduler/` | Durable job state, immutable event revisions and ownership locks. Preserve across restarts |
| `work/plans/`, `work/handoffs/`, `work/archive/` | Current plans, handoffs and superseded material |

Separate `scratch/` from `evidence/` at creation. Board runs also use
`control/` for plans and stop markers and `results/` for job outputs.
Older runs may depend on files in `scratch/`. Preserve those paths and
never follow links during cleanup. Keep failures, logs and recovery records.
Move only authorized inactive files and record old and new paths when
organizing existing evidence. Neither root is safe to delete wholesale.

Keep host-specific paths and supervisors in ignored `.specferry/`. Publish
reusable instructions in `docs/`. When introducing an output convention,
update this page and the [layout check](../cli/config/layout.rs) together.
