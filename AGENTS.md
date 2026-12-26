# SpecFerry project constraints

Read `.agents/AGENTS.local.md` when present for local machine selection and operator permissions. Without local instructions assume no standing privilege grant.

## CLI-first workflow

### During development

- Use only `compile`, `bench`, `analyze`, `manage` and `help` for supported
  [workflows](docs/cli/workflows.md). Preview new combinations with `--dry-run`.
  Use `manage workspace --test` for offline tests and `help profiles` for board profiles.
  Do not introduce aliases or command strings for the removed syntax.
  Use `manage queues` and `manage jobs` for workflow submissions. Keep earlier
  queues with their original controllers. Never infer device admission from
  a ready artifact, an offline preview or a historical release marker.

- **Highest implementation priority after safety and explicit user constraints:** use
  the repository's `specferry` CLI for every supported project operation, including
  deployment, queue management, testing and result analysis. Before writing or
  reusing a script, check the relevant command and its supported profiles with
  `specferry help commands --compact` or `--help` if coverage is uncertain. Use the CLI for
  supported steps even when another step needs a custom probe. A familiar script
  or a shorter command is not a reason to bypass the CLI.
- For missing functionality follow the extension rule below. When a fallback is
  necessary, state which CLI capability is missing and what ran instead. Distinguish
  CLI checks from CLI execution. See [workflows](docs/specferry.md) and the
  [command reference](docs/cli/reference.md).
- Start commands with the program name. Never prepend routine PATH assignments or export blocks to each command. Use `specferry manage env --target TARGET --exec -- ...` for target settings. Avoid persistent interactive shells for local setup. If a session has stale PATH, use the checkout binary directly until the next session. Leave ordinary shell commands alone.
- Run `specferry` by name. Skip startup checks. If the CLI is missing or resolves to another checkout during authorized development, follow the [environment guide](docs/specferry.md#shells-editors-and-codex). Build with Cargo only if needed. In Codex, configure PATH on demand in this checkout's ignored `.codex/config.toml`. Preserve existing settings. Never change user or system settings or initialize files for read-only work.
- When a task needs a missing SpecFerry operation and code changes are in scope, implement the smallest usable version in the CLI first, even on first use. Prefer extending an existing command. Check the affected path and immediately use the updated binary for the task. Limit features, never error handling, correctness, permissions, device admission, supervision or recovery checks.
- Use ordinary tools directly for basic shell operations, one-off inspection, CLI bootstrap or repair, and urgent recovery. If a safe implementation would materially delay or expand the task, use a safe fallback and briefly explain the gap. Respect read-only and analysis-only requests.
- At task completion, report each CLI addition, an example invocation, what actually ran and known limits. Record these and any cleanup needed in `.cache/work/handoffs/cli-additions.md`. On reuse, update the entry briefly. Count retries and repeated queries within one task once.
- After changing the command tree, regenerate the reference with `specferry help --format markdown > docs/cli/reference.md` using the updated binary.

### Before opening a PR

- Review each pending addition and decide whether to keep, refine, merge or remove it. Use the handoff and current context only. Do not collect telemetry or scan chat history.
- Apply these criteria only when preparing the PR. Favor retention if three independent tasks use the feature, two platforms or modules share complex logic, the same mistake has caused rework twice, or the feature avoids substantial recurring cost or safety or correctness risk. These are guidelines. Low use alone does not justify removal.
- Record the decision and reason in the handoff. Document retained commands in the public guide and keep the generated reference current.

## Implementation

- Keep inference code under `framework/` and reserve top-level `cli/` for the unified `specferry` command. Never put a bin directory or generated outputs under source, test or tool directories. Use out-of-tree builds and direct caches outside code.
- Follow the [workspace layout](docs/workspace.md) for every new output. Keep builds under `build/`, offline logs under `.cache/reports/<purpose>-<id>/`, RK1828 runs under `.cache/rk1828/` and NP101 runs under `.cache/runs/`. Keep local plans, handoffs and superseded instructions in `.cache/work/{plans,handoffs,archive}/`.
- After changing output paths or organizing local files, and before a PR, run `specferry manage workspace`. Investigate reported entries without deleting them automatically. Preserve active paths, CMake trees, recovery markers and existing evidence. Update the layout guide and checker together when changing conventions.
- Check new or renamed modules and import-path changes for name collisions with the standard library, dependencies and vendor SDKs. Include temporary helpers, remote build scripts and child processes. Keep helper directories off inherited search paths. Before a batch run, use the worker's actual interpreter, working directory and environment to verify that affected imports resolve to their intended locations.
- Use Ninja's default build parallelism. Do not pass `--parallel`/`-j` or set a parallelism override by default; apply an explicit limit only for a concrete resource constraint.
- Use descriptive names, focused functions, explicit ownership/errors and comments for non-obvious decisions. Separate logical blocks; never trade readability for fewer lines.
- Use the minimum verification needed for the decision. Reuse validated code, deployment records and existing evidence. Avoid repeated hashing, recursive file inventories, duplicate comparisons and broad test matrices. Prefer a targeted check of the changed inputs or outputs. Expand checks only for a concrete discrepancy, material uncertainty or explicit acceptance requirement. Preserve mandatory deployment integrity, correctness, device safety and recovery checks.
- Limit source lines to 100 characters. Use the repository formatters first. Check remaining long lines with `bash tools/format/check-width.sh`, including strings, macros and build scripts.
- C++ uses the repository LLVM clang-format style with two spaces and braces on all control statements. Rust uses the root `rustfmt.toml` with two spaces. Run `cargo fmt --all` at the workspace root and `rustfmt --edition 2021` for standalone Rust tools.
- Python uses Conda `SpecFerry` (3.12) and Ruff with four-space indentation. Run `tools/format/python.py` for safe fixes/imports and `--check` before delivery. Declare dependencies in `environment.yml` and requirements files. Do not use venvs.
- Headers own declaration/definition dependencies. `.cpp` includes its matching header and implementation dependencies, without repeating that header's direct includes. SDK callers include SDK headers unless their matching header does. Remove unused includes; sort quoted project/SDK/third-party/platform headers case-sensitively before a separate standard-header group, without prioritizing the matching header.

## RK3588 disk space

- Use the configured offline compilation host. Keep compiler scratch separate from persistent packages. Require a complete persistent package and verified board copy before deployment. Keep transfers outside formal timing.
- On fpga03, run the [RKNN3 toolchain check](docs/rk1828/deployment/inference-roadmap.md#offline-compilation-on-fpga03) in each worker after its final HOME and library paths are set, before importing RKNN3. Repeat after changing the environment. A fresh HOME can silently unpack an incompatible Clang. Require a successful RISC-V compile and link. Preserve existing extractions and do not modify system libraries.
- Keep checkpoints, partial downloads, resumable metadata and retained deployments on persistent storage.
- Make cleanup part of each compiler job, including background jobs. Use a private
  scratch directory and track disposable files at creation. After a successful
  export, verify the persistent package, retain the inputs and reproduction
  records, and wait for transfers and other consumers to finish. Automatically
  remove only that job's unused, reproducible intermediates and redundant staging
  copies. Never follow symlinks or prune by age or size. Keep logs, reports,
  failure evidence and any uncertain files. Preserve failed and incomplete runs
  for diagnosis. Record reclaimed space, skipped items and cleanup errors in the
  job log. Apply the same rule to NVMe, shared memory and home scratch.
- At the start of each coding or experiment round, check free space on the actual output filesystems with `df`. Budget peak additional writes including staging, extraction and copies before large transfers or builds. Keep the existing 4 GiB board-test reserve. Count shared filesystems once. Check sizes of specific candidates only when needed.
- Prefer staging one model at a time and keeping large intermediates off the board. In a fresh per-run directory, separate disposable scratch from evidence at creation. Reclaim only this task's explicitly disposable, unused intermediates or staging copies after verifying their source is retained. Never follow links outside scratch. Preserve outputs needed to reproduce results, including failed runs.
- Treat pre-existing files, ignored caches, untracked code, model packages, deployment records, reference tensors, logs and recovery markers as protected by default. Age, size, a cache name or the ability to rebuild is insufficient permission to delete. If more space is needed, report specific candidates, expected savings and recovery sources for approval before moving or removing protected data. Continue work that fits.

## Measurement

- Design queues so an isolated, understood failure (e.g. a confirmed all-zero
  model output) fails that case only. Preserve the evidence, exclude invalid
  results from comparisons, skip only jobs that require the failed result,
  and continue independent jobs, including in downstream queues. Report each
  failure and skipped dependency separately. Do not require a whole batch
  to pass when only individual results are needed.
- After device use, continue only after successful teardown, delayed release,
  health and kernel checks, and any required known-good control. An exit code
  alone cannot establish safety. Stop affected device work on hardware, driver,
  storage or supervision faults, hangs, unexpected crashes, failed controls,
  incomplete release, unknown failures or missing safety evidence. Preserve
  all holds and apply platform-specific recovery rules.

- When a large test or queue is likely to outlast a reasonable interactive wait, plan and run it in the background. Use judgment based on total expected duration and workload. No fixed time threshold applies. Keep supervision, safety limits, automatic fault stops, resource release and durable status, results and error logs independent of the chat. Once startup is confirmed, report the scope, estimated completion time and where to check progress, then end the turn. Leave follow-up to the user. Do not wait, poll, schedule check-ins or start further work unless explicitly requested.
- Time representative repeated work. Keep setup, explicit IO and logging outside individual graph timings. Include all required computation, transfers, synchronization and state changes in request latency. Report setup and reset separately.
- State model, precision, context capacity, actual input/output counts and scope. For N generated tokens report N / generation wall time and, for N > 1, post-first-token Decode (N − 1) / (wall time − TTFT) in tok/s. TTFT is time to first token. Separate replays and forecasts from generation measurements.
- Treat IO and hidden-state movement as hypotheses. Completion waits include execution. Bracket new tracing with the same workload off/on/off and prefer in-memory aggregation over per-call logs or syscall tracing.
- Use the [RK1828 measurement contract](docs/rk1828/deployment/inference-roadmap.md#measurement-contract) or [NP101 baselines](docs/np101-status.md) for platform-specific comparisons.

## RK1828 engineering and research

- Follow the [benchmark tiers](docs/rk1828/performance/benchmark-turnaround.md#choose-a-test-tier). Start with the smallest relevant check, then test one model and a representative transfer case. Reserve the full matrix for release review or changes with broad impact. Record what ran and what was reused. Iteration targets never waive correctness, formal timing, device supervision or release requirements.
- Prioritize independent SpecFerry engineering. Before each RK1828 optimization response, consider the [llm.npu methods](TODO.md#llmnpu-methods-to-revisit) from Xu et al. End each series or next-step recommendation with a brief verdict and supporting observation. Skip unchanged verdicts in progress updates.
- While a new bottleneck, reproducible phenomenon or promising idea remains, investigate it first. When a completed series yields none, prioritize one matching adaptation, then reassess. A failed setup or blocked device alone does not establish a plateau. Respect analysis-only and other scope limits.

## SDK, device and memory

### Shared safeguards

- Use only operator-authorized privileges. Local access rules never override supervision or recovery requirements.
- SDHCI hardware-interrupt timeouts, EXT4 errors and block IO errors also stop board work, even without a literal `I/O error` message. They are outside the isolated SoC NP-hang retry exception; preserve incomplete deployments and resolve storage integrity before resuming.
- Prefer fixed tensor bindings and buffer reuse. Resolve semantics from `demo/ref_op_api_guide.md`, `demo/main.c` and installed headers; an operator listing does not specify parameters or prove hardware execution. Undocumented interfaces require missing necessary semantics or substantial predictable documented-interface cost, with explanation and validation before adoption; diagnostic success alone does not justify a default.

### RK3588 and RK1828

- Set RK1828 resource budgets per workload before launch. Enforce hardware, driver,
  SDK and loader limits, explicit operator restrictions and fault holds. Distinguish
  these from measured safety margins and historical screening values. Adjust project
  defaults autonomously for the specific run when evidence supports it. No additional
  approval is needed solely to exceed an empirical default. Never change a live budget.
- Use actual free memory per core, card and host. Account for the compiled capacity,
  live history, graph widths, precision, KV layout, placement, concurrent residents,
  loading peaks and uncertainty in SDK copies. A short request can still allocate full
  context buffers. Recalculate for long contexts even on small models. Record the
  limiting resource, assumptions, margin and decision alongside results. Check unknown
  costs with a bounded smaller case before scaling up.
- Treat historical thresholds such as 512 MiB per core and 6 MiB of aggregate commands
  for a single-layer probe as review triggers. Compare per-task and aggregate command
  sizes separately. Keep independent card reserves separate from per-core budgets.
  Preserve supervision, release checks and stop rules regardless of experiment scope.
- Before board work follow the [supervision and recovery requirements](docs/rk1828/deployment/inference-roadmap.md#before-any-future-board-work). Use a fresh controller, one board owner and fixed budgets. Preserve all existing holds.
- RK3588 with RK1828 cards (user instruction, 2026-12-13): keep the factory 8 MiB default contiguous memory allocator (CMA) pool. Reuse warmed devices and fixed buffers. Do not count the separate 32 MiB pool or aggregate `CmaFree` toward that pool. Card DDR and per-core RKNN3 workspace have separate budgets. Defer tuning until a required workload demonstrably cannot run with stock settings and verified fallback. Obtain explicit approval for boot changes.
- Permit automatic DMA fallback only during supervised, untimed first use of one RK1828 transfer proxy at a time. For the known 64-page CMA allocation failures, preserve the kernel timeline and counter delta. Require all fourteen 256 KiB mappings, proxy evidence of pool-external buffers, bitwise W8 replay, expected owners, healthy cards, clean PCIe and storage, delayed memory release and a separate warm replay with no new warnings. Stop on any other fault or incomplete evidence. Recheck after reboot or proxy restart. During warm runs and formal tests stop immediately on any new allocation warning or `cma_alloc_fail` increase.
- **RK1828.** Retain the graph loader's 1 GiB limit per weight file. Budget simultaneous allocations per card and workspace per core for the chosen placement. Include resident graphs, weights, KV, IO, SDK copies and temporary peaks, counting shared backing once only when verified. Check host memory separately. Use available DDR and verified headroom before launch. Do not probe by allocating until failure.
- **RK1828 Qwen4 layers 4–7 resident replay only.** Allow up to 2 GiB of application constants across M1 and one wide bank (M4 or M8) together. Keep the 1 GiB nonconstant limit for this replay. Enforce both limits before opening graphs in a fresh supervised runner. This allowance does not qualify full-model placement or supersede any device hold.

### NP101 SoC and EP

- **NP101 only.** Cap application const/nonconst tensor payload separately at 1 GiB, counting shared backing once and temporary peaks. The explicitly selected SoC Qwen complete-M8 prefill profile may use 1408 MiB const. Its nonconst limit remains 1 GiB and all other NP101 model defaults remain unchanged (user authorization, 2026-11-13). Never change `is_const` to bypass limits. Preserve larger-allocation evidence. Do not run above-limit models or ordinary probes. Only authorized v106 synthetic capacity/integrity probes may use `--probe-limit` up to 4096 MiB. After rejection retain and scan all written blocks. SDK workspace/copies and physical addresses are unknown. Logical offsets do not establish physical addresses.
- SoC model payload checksums run at deployment, not every experiment startup (user instruction). Runtime requires a matching deployment record and unchanged file metadata; preserve structural/port/source/budget checks, and SDK identity. Archived FFN Verify-cache bundles require their original runner and executable. Changed deployments need full verification again. This trades per-launch detection of silent, metadata-preserving payload corruption for lower startup cost; EP retains startup hashes.
- Preserve `vsi_nn_AddNode` initialization: set public fields individually; never zero/replace `nn_param` or overwrite/free `pool.local`.
- Pinned v105 Contexts share the process shader-slot table. Release the last old Context before rebuilding; another live Context does not isolate this budget. Parallel Verify remains unvalidated.
- SoC OPT formal runs have separate fixed budgets: model preparation (loading/Setup/Verify/warmup) ≤240 seconds, then ≤300 seconds for the complete post-ready workload. A private readiness pipe starts the second budget once; requests cannot restart it. Legacy/unphased diagnostics and EP keep the ≤300-second total-child limit. Never extend a running deadline. On expiry, terminate and retain evidence/gates. Post-exit observation is 10 seconds for SoC and 45 seconds for EP (user instruction); release checks remain mandatory. SoC observation can miss the historically recorded ~33-second delayed recovery Oops, so re-read the complete kernel before the next run.
- Qwen SoC runs may explicitly select up to 600 seconds for the complete post-ready workload (user authorization, 2026-11-06/07). The default remains 300 seconds; preparation remains ≤240 seconds, observation remains 10 seconds, and OPT/unphased/EP limits are unchanged. Select the budget before launch; preserve timed-out evidence when retrying.
- Before every NP101 run, read and follow `docs/np101-recovery.md` and the local incident ledger at `.cache/recovery/incidents.md` (including its linked archive for the relevant device state). If local records are unavailable, do not infer recovery; establish the current state from markers, full kernel/resource checks and operator confirmation. Record each device fault independently with boot IDs, exact SDK/kernel timeline, evidence, established cause versus hypotheses and next-run avoidance. Terminate the faulted run and preserve the recovery marker; follow the ledger for incomplete runs. Correct output or automatic recovery does not clear the gate.
- SoC has standing authorization to retry an isolated NP hang without another user confirmation or power cycle once the failed process exits, owners/pools are released and the delayed check has no further fault. Preserve exact historical fault occurrences and all incident markers. Stop and investigate after three consecutive hang failures of the same experiment (count the initial failure; renaming or shortening repeats does not reset the count). Successful complete acceptance resets the streak, not the incident history. A stuck process, unreleased resources or other new kernel faults stops board work immediately. EP recovery rules remain unchanged.
- The former repository convolution implementation, cached copies and conv/recovery entry points were deleted by user instruction. Do not restore or rebuild them; historical successes do not revoke this prohibition. Incident evidence remains. Replacement controls require agreement; do not silently substitute vendor convolution. Preserve the recovery marker until agreed checks pass. Clearing a recovery gate requires a user-confirmed NP101 board power cycle, agreed controls, numerical/execution/release/kernel checks and delayed checks (SoC ≥10 seconds, EP ≥45 seconds); bounded SoC retries above do not require another power cycle and do not clear the gate. Passing controls covers only the checked workload scope. Frozen old OPT and vendor convolution have also failed on confirmed cold boots; follow the latest ledger state before any retry.
- Host cold restart and a changed host boot ID are not required (user instruction, 2026-10-15). Preserve full kernel logs; acknowledge only exact previously recorded fault occurrences after confirmed recovery or under the SoC retry rule, and reject all new faults in the running child. Before intentional selection-hang reproduction, remind the user to power-cycle NP101; a host warm restart alone did not establish recovery. Other explicitly authorized diagnostics may proceed.
- The EP exploration phase is closed for the documented accepted OPT and Qwen configurations. Preserve those baselines; reopen optional investigations only for a concrete requirement or new evidence.

## Model scope

- In user-facing reports, use the family and tested size, e.g. Qwen3.5-9B, Gemma4-14B-A4B and Qwen4-9B-A3B. Keep community names, base models and exact checkpoint IDs in reproducibility records. Explain lineage when relevant to the question.
- OPT-350M on RK1828, Gemma4-8B-A4B, Qwen4-5B-Dense and Qwen3.5-9B-A2.6B are retired. Keep their [historical evidence](docs/rk1828/models/model-portfolio.md#retired-models) and fault markers. Exclude them from new RK1828 builds and tests.
- The original draft language model (DLM) download configuration enables only `facebook/opt-350m`. Keep other downloads commented until their phase. OPT is archived on RK1828. Use the [RK1828 roadmap](docs/rk1828/deployment/inference-roadmap.md) for ongoing Qwen work with existing artifacts. Preserve the Qwen3.5 implementation, cached checkpoint and regression evidence.
- Exclude all Llama generations and known derivatives from recommendations, downloads and experiments unless explicitly reversed. The unrelated `llama.cpp` software is allowed.
- Household endpoints primarily serve one request. Prioritize single-request decode, internal movement and utilization; do not add token guessing inside this initial speculative-inference draft model. Cross-endpoint batching is deferred to the household edge server.
- Separate reusable operators/storage from model composition. Adapters own names, checkpoint paths and ordering; shared NP101 code takes explicit dimensions, tensor contracts and precision policies. Do not claim unvalidated configurations.
- Follow checkpoint generation policy; resolve omitted fields with the pinned reference library. Sampling requires explicit overrides, recorded effective policy and rejection of unsupported settings without silent substitution.

### Original DLM milestone

- The first milestone requires hardware evidence for complete DLM prompt processing, embedding, all decoders, state/KV updates, final normalization, LM head and greedy selection. CPU reference/partial offload are debugging stages; tokenization, dispatch, initialization and text display may stay on host. SDK success/software-model execution is insufficient.
- Exclude quantization research, training, MLIR, custom ISA and low-level mapping optimization from this milestone. Preserve reference precision in sensitive state operations and verify device support.

## Records and commits

- Use plain, specific language in replies, plans and reports. Say what changed, what was checked, what happened and what remains uncertain. Avoid workplace jargon and vague shorthand such as “回归” or “归因”. Name the behavior retested or the evidence for a cause. Keep precise technical terms when they convey necessary meaning.
- Keep technical documentation, code comments, CLI help and errors in English. Provide Chinese research summaries, a bilingual README and Chinese local handoffs. Explain unfamiliar terms at first use or link to a glossary. Preserve vendor originals and immutable historical evidence in their original language; provide an English summary/index instead of editing evidence. Do not maintain duplicate full-language editions without an explicit need.
- Use functional names in code, fixtures, outputs and published documents. Avoid conversational task codes. Update imports, tests and docs together when renaming.
- Keep reusable findings in [NP101 status](docs/np101-status.md) or the relevant [RK1828 study](docs/rk1828/deployment/inference-roadmap.md). Keep open work, dependencies and acceptance in [TODO](TODO.md). Link to results instead of copying tables or run diaries. Keep model selection in conversation and describe expected and actual behavior neutrally.
- Preserve original logs, timelines and immutable evidence under ignored cache paths. Use descriptive aliases in published documents. Record device incidents in `.cache/recovery/incidents.md` and publish reusable recovery rules.
- Commit messages use a single subject starting with square-bracket tags, matching repository history: `[NP101] Optimize OPT inference`, `[Docs] Consolidate validation conclusions`. Use an imperative English summary; do not substitute `type(scope): ...`. Reserve `[WIP][Area] ...` for unfinished work.
