# Inference on RK1828

> **摘要**　先核对设备停机标记和测量口径，再选择对应的模型、精度与对照。历史成功记录不能解除当前设备限制。

Use this page to find controls, evidence and [board holds](#before-any-future-board-work).
[Qwen3.5 tasks](../../../TODO.md#rk1828-qwen35-08b-decode-gap) and
[Qwen4 tasks](../../../TODO.md#rk1828-four-card-qwen4) track priorities separately.
The [length study](../performance/context-scaling.md) covers matched prompts and EOS.
Choose a [test tier](../performance/benchmark-turnaround.md#choose-a-test-tier) for each
change. Use the [portfolio](../models/model-portfolio.md#coverage) to select controls
and the [release matrix](../models/whole-model-coverage.md#workload-matrix) for publication.
A completed run does not clear a hardware hold.

| Workload | Best evidence to start from | Open question |
| --- | --- | --- |
| [Qwen3.5-0.8B, one card](../performance/qwen35-performance.md) | Start with the [C512 packed and Session controls](../performance/context-scaling.md#measurements). The faster C128 mixed-width Prefill remains a diagnostic. | Can layer 21 reproduce its state before widening Prefill? What drives the packed decoder cost? |
| [Qwen4-9B-A3B, four cards](qwen4.md) | Keep [C512 joined M1](../experiments/qwen4-phase-handoff.md#four-card-generation-with-one-resident-bank) as the W8 control. Use [matched C128 packages](../experiments/qwen4-decode-results.md#w4a16-qualification-and-fixed-histories) for the first precision comparison. | [Compare W4 and W8 schedules](../../../TODO.md#rk1828-four-card-qwen4) and measure whether removing a resident graph helps neighboring workers. |
| Historical baselines | [Qwen3.5 packages, precision and Session](../performance/qwen.md), [Qwen4 capacity](../experiments/qwen4-capacity.md), [OPT](../../archive/rk1828-opt-comparison.md) | Reuse controls only when model, shape, history and timing scope match. OPT is archived. |

## Offline compilation on fpga03

Keep the verified checkpoint and completed deployments under
`~/models/SpecFerry/`. Use private NVMe scratch for per-process RKNN3
build directories. Once a layer is closed, publish its compiled files,
placement report and metadata to a fresh staging directory on the home
filesystem, then rename that directory into place. The NVMe copy can
supply an untimed transfer while the persistent copy finishes. Validate
the complete deployment before opening it. Never time a request during
a transfer to the board.

The 2026-12-18 RKNN3 1.2.0 conversion used the existing GCC Toolset 13
in the build process only. The SDK rejects the RHEL 8 default GCC 8.5.
An execution trace showed that its generated makefile already invokes
16 parallel jobs and targets `riscv32-rknrv-unknown-elf` using the bundled
Clang 23.1. The host compiler version check and device code generation
are separate. Changing the host compiler does not select a new NPU backend.

The bundled Clang and LLVM library require GLIBC_2.29. The system has
2.28. The isolated build uses a private copy of the SDK toolchain, a
matching user-space loader and libraries from fpga02 (glibc 2.31), and
local interpreter and library search paths for the copied executables
and LLVM library. Keep the system loader and the vendor originals unchanged.
Use `control/env` from the fpga03 work directory `width-reuse-mzFvK5x2`
in a subshell with a fresh scratch directory. Keep the private toolchain
home distinct from the absolute checkpoint path.

RKNN3 resolves its RISC-V binaries under the **worker's final** `$HOME/.local`.
On December 22, four Session conversions reached code generation and failed
with exit code 2. Each isolated home had unpacked a stock toolchain. Both
Clang and its LLVM library required `GLIBC_2.29`. The previously patched
toolchain still worked in its own home. Checking the login shell, GCC or
Python imports alone cannot detect this error.

After sourcing the verified environment, save its private home. If a worker
needs another HOME, set it before the check. Run this in the worker's
subshell before starting Python, including on retries. Stage the helper
with the worker scripts when the host has no checkout.

```bash
verified_home=$HOME
export HOME="$worker_dir/home" TMPDIR="$worker_dir/tmp"
mkdir -p "$HOME" "$TMPDIR"
bash "$repo/tools/deploy/export/rk1828/check_toolchain.sh" "$toolkit" "$verified_home" || exit 1
```

Here `toolkit` contains `rknn/3rdparty`. The helper selects the exact archive
version, links the verified directory only into an empty private slot, then
compiles and links a RISC-V object through the worker's path. It rejects
conflicting installations. Preserve failed workspaces and reuse closed ONNX
files in a fresh run. A running worker can adopt the link only before SDK
extraction. Check the path recorded in `tmp/model_build/compiler_config.json`
if code generation fails.

Start with four independent converter processes per large model. On
Gemma4-12B W8 an eight-worker conversion hit SIGSEGV at layer 10 and
a four-worker continuation hit it at layer 45. Both stopped during SDK
memory optimization, before target code generation. Each affected layer
compiled successfully alone. The ECC counters remained zero. This does
not identify parallelism or hardware as the cause. Preserve failed attempts,
validate finished layers and retry missing ones in a new output tree.
Reusing the 17 and then 47 completed layers produced a full W8 package.
Both E4B M128 banks completed with four workers each, including all
42 decoder layers and the per-layer embedding graph at each precision.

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

## Qwen3.5 comparisons

### Resolve repeatability before widening Prefill

The [matched length controls](../performance/context-scaling.md#workload) use fixed
C512 attention and independent prompts. Keep 96/16 as a separate comparison
with C128. The full-capacity 512/1 boundary cannot measure Decode. Running
512/16 requires at least 527 consumed positions in the SpecFerry scheduler,
and 528 slots under a runtime that reserves one per output.

1. Isolate the [layer 21 discrepancy](../performance/qwen35-performance.md#repeatability).
   Capture the exact input, live convolution history and padding. Reproduce
   the original graph before exposing extra outputs. Check reset, retained
   history, the first continuation and final state.
2. After qualification, compare packed M1, serial M16, parallel M16 with
   layer 8 fallback, balanced M64 and candidate M128 against the Session.
   M denotes rows processed together. Keep precision, valid prompt IDs,
   output limit and capacity fixed. Report core placement, reset costs,
   TTFT, output rate, Decode, transfer, peak memory and padded rows.
3. Check partial chunks and multiple chunks with retained state. A 96-row
   prompt in a 128-row block leaves 25% unused. Longer inputs can amortize
   padding while increasing attention and state costs.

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

- **State handling.** Extend the [three-layer ablation](../performance/qwen35-performance.md#recurrent-state-ablation).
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

See the [performance history](../performance/qwen4-history.md) for comparable
generation results and the most informative layer tests.
Use the [build and package guide](qwen4.md) for the runner and
the [evidence map](../experiments/qwen4-phase-scaling.md) for C512. The original
[paired comparison](../experiments/qwen4-decode-investigation-results.md#reproduction)
used C128.
The [pipeline](../experiments/qwen4-pipeline-results.md), [precision and placement
tests](../experiments/qwen4-decode-results.md), [overlap study](../experiments/qwen4-decode-followup-results.md)
and [critical path](../performance/qwen4-decode-gap.md) answer different questions.
The [two-card screen](../performance/qwen4-decode-gap.md#two-card-screen) bounds the
next hybrid experiment. Pipeline placement supplies capacity. Independent
requests, known future positions and speculative decoding are separate workloads.

## Before any future board work

Read [AGENTS.md](../../../AGENTS.md), [storage rules](storage.md), the local
incident ledger and all relevant markers. Keep factory CMA and the primary
RK3588 device path. Never restart archived queues. Use a fresh supervised
plan with one board owner, predeclared budgets, verified deployment and
per-core headroom, kernel monitoring and delayed release. Verify the boot,
proxy identities and mappings, owners, thermals, DDR, kernel timeline, PCIe
and storage. Follow [cold proxy and warm-run rules](../../../AGENTS.md#rk3588-and-rk1828)
after reboot or proxy changes. Stop on new faults, stuck processes or
failed release. Do not infer recovery from an application exit.

Preserve all holds, including direct fusion, the combined single-core head
graph, failed wide Prefill runs and the repeated two-layer Qwen4 Session.
The [December 23 MoE Session failure](../models/whole-model-coverage.md#grouped-moe-session-hold)
also affected a previously passing W8 control. Stop board work on the affected
boot and require fresh cold, warm and joint qualification after restart.
The [joint W8 check](../performance/context-scaling.md#qualification) is specific to
its boot, graph set and placement. Individual card checks alone do not qualify
joint generation. Keep defaults unchanged.
