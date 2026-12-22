# NP101 implementation and validation status

Updated: 2026-11-15. This page contains execution contracts, representative measurements and
conclusions that affect engineering decisions. See [Build and run](getting-started.md),
[code boundaries](development.md), [remaining work](../TODO.md) and the mandatory
[recovery guide](np101-recovery.md).

Evidence paths below are relative to ignored `.cache/runs/`. Logs, weights and binaries are not
distributed with the source; a local path alone does not make an experiment reproducible elsewhere.
Earlier technical detail is preserved in commit `23b7530b0c66b95203feb97424cf4930aa14a71b` and local
`.cache/maintenance/pr-cleanup-20261110/`. The original incident timeline is archived without edits.

## Measurement definitions

- Actual output throughput = generated token count / generation wall time, including prompt
  processing and required token IO. A token is one unit of model text input/output.
- Time to first token (TTFT) runs from request start to first output. Post-first-token decode rate
  uses the remaining output count and its corresponding elapsed time.
- Preparation, SDK Setup/Verify, reset, coarse diagnostic snapshots and logging are reported
  separately; they are not operator execution or generation improvements.
- `M` is the number of token rows processed by one matrix operation; `C` is context capacity.
  M16 processes 16 known inputs, not 16 simultaneously generated unknown tokens.
- Completion waits include outstanding computation. A high ioctl share does not establish an IO
  bottleneck. Measure tracing perturbation with the same workload off/on/off. Identify historical,
  different-request and different-boot comparisons explicitly.

Terms: NBG means Network Binary Graph, compiled offline by vendor tools; FCL means fully connected
layer; FFN means feed-forward network; KV is the attention key/value cache; QKV are query/key/value
projections; LN is layer normalization. EP runs host control through PCIe; SoC runs control on the
board CPU. SDK refers to the vendor software development kit.

## Offline integration checks

The PR follow-up shares the existing native process guard with EP and verifies the selected SoC
manifest and runner files before launch. Blocking health sampling cannot extend the EP child
execution deadline. New SoC packages include the shared supervisor adapter in their deployment
inventory and require repackaging/redeployment; frozen packages remain unchanged. Offline validation passed:
160 Python tests (159 in the full suite plus the added standalone import check), three SDK-free
C++ tests, five EP CPU tests, EP/SoC compilation and formatting checks. The 11-12 SoC deployment
acceptance below covers the new adapter/identity contract; EP remains compile-only.

All EP entry points now share preflight, runtime kernel monitoring, numerical/release checks
and the 45-second delayed gate under one device lock. Offline tests cover recovered kernel faults,
retained owners and interrupted observation; this wrapper change has not been retested on EP.

Qwen decoder diagnostics reject unpublished outputs and scalar mixer/normalization fields
skipped by block prefill. Validity follows the last successful execution, including M1 tails
and decode; committed recurrent/convolution state remains available. This adds no graph,
buffer or tensor transfer. Offline contract checks cover publication and M1/M8 transitions;
the normal formal-entry path passed the 11-15 hardware regression below. Rejected stale reads
remain covered offline, without intentional device-fault injection.

The SDK-free `host` build and local checks are described in the [test guide](../tests/README.md).

## Current delivery acceptance

The final planned core review added fail-closed partial release to the component OPT model and
Qwen decoder. Seven CPU tests, 35 targeted Python tests and EP/SoC builds passed. The latest
working-tree SoC entries passed OPT C256 17→16 and complete-M8 Qwen C512 241→16 twice with reset,
using unchanged NBGs, weights and references. Checked snapshots matched prior accepted runs
bitwise; owners/pools/GFP released and complete kernel/10 s checks found no new fault.
OPT TTFT/actual output/decode were 1.747 s / 2.939 token/s / 4.058 token/s; Qwen averages were
98.450 s / 0.138836 token/s / 0.893179 token/s. Preparation was 148.330/164.425 s, separately
from inference. These are regression samples, not speedup claims or release-failure injection.
EP hardware remains deferred. Evidence: `final-core-review-20261115/acceptance.json`.

The 11-12 freshly packaged OPT/Qwen entries passed one SoC whole-model request per model, reusing
the original NBGs, requests and CPU references. Both passed original numerical/state checks,
resource release, complete kernel checks and 10 s observation with no new fault. Historical markers
remain retained. This extends the earlier C++ runtime/supervision acceptance to the updated
deployment identity and standalone supervisor adapter.

| Configuration, input→output tokens | Preparation | TTFT | Actual output | Post-first-token decode | Sampled SYSTEM peak |
|---|---:|---:|---:|---:|---:|
| Qwen C128, M8 FFN + attention normalization fusion + FFN state commit, 96→16 | 147.327 s | 69.813 s | 0.185003 token/s | 0.899712 token/s | 1604.836 MiB |
| OPT C256, four uncached convolution layers in M16 prefill, 17→16 | 148.895 s | 1.720 s | 2.954269 token/s | 4.058464 token/s | 1447.515 MiB |

Relative to the preceding accepted supervisor run, actual output changed +0.36%/−0.35%; sampled
SYSTEM peaks were identical. Minimum available Linux memory was 291.797/445.574 MiB. These are
single regression samples, not speedup claims. Native rates agree with independent Python
aggregation. Evidence: `qwen-release-acceptance-20261112/acceptance.json`.

The independent C++ guard owns process groups, readiness, fixed deadlines and termination. The
Python policy adapter still owns deployment/SDK identity, health sampling and recovery/release
acceptance. Tests cover blocked policy sampling/publication, deadline phases, failed exec, stopped
children, descendants and lost control channels; no new tracing was inserted into model execution.
Evidence: `native-supervisor-20261111/acceptance.json`; prior comparison and runtime extraction:
`runtime-contracts-20261111/acceptance.json`. Offline evidence lives under
`.cache/maintenance/native-supervisor-20261111/` and `runtime-extraction-20261111/`.

The subsequent PR review fixed rejection of an overflowing final prompt token and propagation of
buffered binary-output close failures. Valid model requests, operators and tensor/state layouts are
unchanged; error-path fixes do not imply an inference speedup. Clean
tracked-source EP/SoC builds, 154 Python tests, five native CPU tests and 18 command help entries
passed; evidence is in `.cache/maintenance/pr-readiness-20261111/`. The checks use the installed
Conda environment and explicitly supplied SDK/toolchain, not a newly provisioned machine.

The earlier directory migration passed 142 Python tests, four C++ CPU tests, 18 tool entries and
both builds including explicit device-check binaries. The subsequent clean Ninja rebuild retained
compiler/SDK/flags and produced byte-identical tested SoC binaries; see
`ninja-switch-20261111/acceptance.json`. Cache-hit build times do not establish clean-build speedup.
EP acceptance remains compilation-only by user instruction; hardware regression is pending.

## Closed EP exploration

Accepted EP configurations remain frozen. Optional exploration reopens only for a new requirement
or evidence; historical implementations are regression/diagnostic references, not automatic retries.

| Model/path | Configuration | Accepted scope and performance |
|---|---|---|
| OPT-350m recommended NBG combination | NBG QKV/output projections, fused M1 FFN/final LN and one head; optional M16 prefill; hand-written attention; mapped token readback | C64 and bounded C256. C64 17→16: M1/M16 actual 1.21641/1.95893 token/s, decode 2.35418/2.34884 token/s. |
| OPT historical fastest combination | FCL attention projections, fused NBG FFN/final LN and NBG head; direct FCL validation subsequently stopped | Historical C64/C128 scope. C64 maximum actual 1.96582 token/s and decode 3.63403 token/s; do not combine with current-period results. |
| Cached Qwen3.5-0.8B text model | GATHER_ND, zero-based layer 9 MatMul FFN, 18 DeltaNet + 23 FFN NBGs, mapped readback; fastest explicit combination adds full shared FCL head, broadcast outer product, fused input RMSNorm and joint state commit | C64, two 23→16 requests: actual 0.287186 token/s, decode 0.610743 token/s. Conservative defaults remain available. |

Different models, lengths and request counts are not cross-model speed comparisons. Preparation,
reset and coarse snapshots are excluded from generation time. Packages bind graphs, source weights,
ports and five library identities; keep original contents and do not silently re-export them.

| Accepted local package | manifest.json SHA256 |
|---|---|
| `opt-entry-integration-20261014/ffn-head-package` | `ec99e136f8458c301ed4165a582ade84751c468b596fcd3ef5431d0d96cf64fd` |
| `opt-fast-prefill-20261016/nbg-projections-prefill-package` | `910f4918102fc6569280e126aac3dc4d93d7f14320fb9fc409dade8e5438c450` |
| `opt-qwen-integration-20261014/qwen-compiled-blocks-package` | `9ccdf15e4c8e783b5e875af8ae03960a918563326a9529c2a57e2cd0d2e7f0be` |

These packages bind v105 `srcversion=F53A3E6EFBB7D0FD7D4617C`. Checkpoints, NBGs and fixed accepted
binaries remain ignored; reject manifest/source mismatches. Qwen's conservative Python/C++ defaults
remain; shared FCL head and recurrent optimizations are explicit. OPT retains its component fallback.
Packages with complete QKV/output artifacts default to NBG; old head-only packages retain FCL.
CPU contracts cover this default selection; hardware evidence used the same explicit NBG settings.
The fastest EP Qwen also uses `qwen-deltanet-optimization-20261015/outer-normalized-package`, manifest
`4c9d1100efd57e751318f0e74a5dee53bd01fca6f678db058ec6b21abc6bbd35`.

## SoC deployment and memory

The standard Qwen package targets 768 MiB for Linux and 2048 MiB for SYSTEM. Linux System RAM is
`0x40200000–0x6fffffff`; driver `contiguousBase=0x70000000`, `contiguousSize=0x80000000`, ending at
`0xefffffff`. Actual Linux MemTotal is about 672.4 MiB, not the full configured window.
`/np101_driver/go.sh` is loaded explicitly, not automatically; reboot does not imply it ran.

The scaled DeltaNet experiment uses 640 MiB for Linux (546.15 MiB MemTotal). System RAM ends at
`0x67ffffff`; the loaded driver reports a 2176 MiB SYSTEM pool at `0x68000000–0xefffffff`.
Both layouts include the device tree's 256 MiB `dla_dma` reservation at `0xd0000000–0xdfffffff`
inside the driver range. Concurrent use with another DLA consumer has not been validated.

| Pool/limit | Meaning |
|---|---|
| SYSTEM | Reserved contiguous NPU pool containing application tensors and SDK allocations. |
| VIRTUAL | Linux-backed memory; do not add it again to reserved SYSTEM capacity. |
| EXTERNAL / EXCLUSIVE | No validated configuration for the current model; names do not imply const/nonconst. |
| Application const/nonconst | Default cap of 1 GiB each, counting shared backing once. Only explicit Qwen M8/M16 prefill profiles raise the const cap. Both consume physical pools; they are not separate physical regions. |
| Reserved/unregistered addresses | Require ownership evidence before allocation. Logical corruption offsets are not physical addresses. |

Qwen bundles pin 768 MiB Linux except for resident M16 prefill (640 MiB). OPT packaging still pins the historical 512 MiB Linux /
2304 MiB pool by default and cannot be deployed unchanged onto the Qwen layout. Keep accepted
bundles immutable; do not edit a manifest to pretend compatibility. C512 long requests failed with
512 MiB Linux and both 2304/1792 MiB pools; neither Linux capacity nor address layout is proven causal.

Payload hashes are checked at deployment. Launch checks receipt, metadata, ports, sources, budgets
and SDK identity. Preparation ≤240 s; OPT inference ≤300 s; Qwen defaults to 300 s and can explicitly
select 600 s before launch. Never extend a live deadline. SoC exit observation is 10 s; reread the
complete kernel before the next run. Successful output does not replace release/health checks.
Only isolated SoC NP hangs qualify for bounded retries, stopping after three consecutive failures
of the same experiment. Storage faults and Oops do not qualify.

## Maintained SoC model paths

| Path | Implementation and boundary |
|---|---|
| Conservative OPT | FP16 KV, no Verify cache; first four M16-prefill FFNs use locally compiled convolution, the rest shared FCL/compiled decoders. C256 long/short/long and original-layout bounded C512 passed historically, not current-layout long-request or persistent stability. |
| Qwen M1 | 18 DeltaNet NBGs, six hand-written attention layers, fixed-weight FFNs; shared FCL QKV/output and layer 10 FFN, full shared vocabulary head; MatMul fallback retained. |
| Batched Qwen FFN | One M8 or M16 NBG per each of 24 layers, zero-padded reuse during decode; optional mapped KV append, attention input-normalization fusion and FFN state commit; no extra M1 weight copy. |
| Two-layer M8 DeltaNet candidate | Shares M1 next-state output buffers; one request validated, not formal-entry or two-turn/reset acceptance. |

For Qwen C128 96→16, the earlier shared-FCL path had TTFT 100.293 s and actual 0.1328 token/s.
The matched mapped-KV comparison improved TTFT 100.201→90.281 s and actual 0.132680→0.146514 token/s,
with zero runtime KV reverifications.

| Qwen configuration | Request | TTFT | Actual output | Comparison scope |
|---|---|---:|---:|---|
| Joint DeltaNet state reads, M1 FFN | 96→16 | 82.749 s | 0.159380 token/s | Historical mapped-KV baseline, not same-boot A/B. |
| M8 FFN | 96→16 | 77.413 s | 0.168200 token/s | One weight set; decode essentially unchanged. |
| M16 FFN | 96→16 | 76.565 s | 0.169778 token/s | About 0.9% over M8, not a robust advantage. |
| M8 + attention normalization fusion | 96→16 | 71.993 s | 0.180081 token/s | Same-boot baseline 77.557 s / 0.167861 token/s. |
| Add FFN state commit | 96→16 | 70.069 s | 0.184747 token/s | Same-boot prior commit 73.081 s / 0.177784 token/s. |
| Above M8 combination, two clear-and-replay turns | 28→20, 66→49 | Mean 34.661 s | Aggregate 0.480163 token/s | 69 outputs / 143.701 s; both EOS; tails/reset covered. |
| Add two M8 DeltaNet layers, experimental | 96→16 | 66.340 s | 0.192707 token/s | Decode 0.898862 token/s; model multi-turn untested. |

C512 reuses all 24 M8 FFNs, attention normalization fusion and FFN state commit, without recompiling
NBGs or duplicating weights. Both same-boot bounded requests passed original tolerances, unwritten-KV
zero checks, release, full kernel and 10 s observation:

| Capacity, input→output | Preparation | TTFT | Actual output | Decode | SYSTEM peak |
|---|---:|---:|---:|---:|---:|
| C512, 96→16 | 148.127 s | 70.261 s | 0.184288 token/s | 0.905794 token/s | 1612.617 MiB |
| C512, 241→16 | 146.059 s | 175.641 s | 0.083262 token/s | 0.907773 token/s | 1612.617 MiB |

Compared with the 11-10 C128 96→16 result (69.745 s / 0.185252 token/s), TTFT increased about 0.74%
and actual output fell about 0.52%; a single sample does not establish regression. SYSTEM peak rose
7.781 MiB; KV itself grew from 1.5 to 6 MiB. Long-request minimum Linux availability was 282.012 MiB.
Increasing input from 96 to 241 tokens made TTFT about 2.50× longer, with nearly unchanged decode.
Token-by-token prefill dominates long requests. The 241→16 run consumes 256 positions, not full C512
capacity. Evidence: `qwen-context-512-20261110/comparison.json`; the long CPU reference ran alongside
the short board test.

On 11-12 the updated deployment passed two 241→16 requests in one process at C512. Mean TTFT
was 176.494 s; 32 outputs over 386.315 s gave 0.082834 token/s, with 0.900147 token/s post-first-token
decode. Both generations and all collected reset snapshots matched bitwise. A separate 512-input
request filled every KV position, returned the matching first token and stopped with `capacity`
before another consume; TTFT was 373.757 s. Hidden/recurrent state and full written KV matched
the existing CPU tolerances. This boundary probe is not an ordinary output-throughput benchmark.
Preparation took 145.653/146.470 s, sampled SYSTEM peaks were 1612.620/1612.617 MiB, and Linux
availability stayed above 291 MiB. Both released pools/owners/GFP and passed complete kernel and
10 s checks. This is bounded repetition and full-capacity coverage, not hours of stability testing.
Evidence: `qwen-release-acceptance-20261112/acceptance.json`.

In the earlier 11-09 two-turn test, output matched CPU but the second answer omitted the rice
question: numerical acceptance is not answer quality or speculative acceptance. Original pipeline
tolerances remain; strict FP32
state differences in M4/M8 DeltaNet are recorded separately. M8 model SYSTEM peak is about
1604.836 MiB; the two-layer DeltaNet candidate adds about 55.8 MiB during execution. Expanding to all
18 layers was initially estimated at 1347.632 MiB const and about 2043 MiB physical runtime use.
The later authorized full-coverage trial below passed with a temporary const-policy exception,
but only 6.265 MiB physical pool headroom. Shared state output is not shared weights.

**Graph-boundary lesson:** adding state-copy source/destination as external ports of the FFN wrapper
produced Inf hidden values and zero token selection. Keeping the original two inputs/one output with
fixed internal copy bindings passed. Ordering, lifetimes and port permutations are execution contracts,
not cleanup details. Evidence: `qwen-ffn-state-diagnosis-20261110/`,
`qwen-block-progress-20261110/`, `qwen-shared-state-output-20261110/`.

### Retained conversation state

The 11-12 C512 diagnostic used the formal M8 FFN combination and one model instance for
reset/replay turn 1, reset/replay turn 2, reset turn 1, then retained turn 2. Both turns matched the
CPU tokens and ended at EOS: 28→20 and 72→36. Each two-turn sequence generated 56 tokens.

| Mode | Mean TTFT | Total generation time | Actual output | Decode |
|---|---:|---:|---:|---:|
| Clear and replay | 36.320 s | 132.501 s | 0.422639 token/s | 0.902105 token/s |
| Retain exact history | 19.640 s | 98.943 s | 0.565982 token/s | 0.905067 token/s |

Second-turn TTFT fell 52.021→18.495 s (64.45%); aggregate output throughput improved 33.92%.
The gain avoids repeated prompt processing, not faster decode kernels. Preparation was 146.116 s,
SYSTEM peak 1612.617 MiB, minimum Linux availability 291.387 MiB, application const/nonconst peaks
930.435/623.907 MiB. No runtime KV Verify occurred. Collected layer-23 hidden/KV and layer-22
recurrent snapshots matched CPU tolerances; retained versus replay snapshots matched bitwise.
Release, full kernel and 10 s checks passed. This validates two turns, not arbitrary conversations
or speculative rollback. No new hang or storage fault occurred.

`Model::generate(..., HistoryMode::Retain)` reuses model-owned KV, recurrent and convolution state
and requires the unchanged full token prefix. The next prompt includes the previous final output,
which has not yet been consumed. Here 47 positions were committed after turn 1, so turn 2 processed
25 additional tokens rather than replaying all 72. Preserve raw generated/template tokens; rendering
the text history again can omit the empty non-thinking template prefix and invalidate reuse.
Default generation still resets; the persistent CLI/protocol remains deferred.

Attention reset is a **logical length reset**, not physical zeroing. The initial diagnostic oracle
incorrectly required a zero stale suffix after the long→short reset. Saved evidence instead proves
the written 47-position prefix matches the first turn, positions 47–106 retain exactly the previous
request's masked bytes, and the never-written suffix is zero. No tolerance or model code was changed
to resolve this oracle mismatch, and no board rerun was needed. The earlier missing-oracle-file
packaging failure and initial comparison are preserved in local incident records and evidence.
Evidence: `qwen-release-acceptance-20261112/{acceptance.json,conversation-complete-test/}`; the
diagnostic entry changes request sequencing only and is retained under ignored evidence paths.

## Current bottlenecks and candidate results

On 11-10, the two-layer M8 DeltaNet + all-layer M8 FFN candidate was profiled on 96→16 using
in-memory timing off/on/off, excluding preparation/snapshots/logging. Off runs took 83.028/83.262 s;
on took 83.309 s, +0.198% over their mean, below the off-run span of 0.282%. Tokens and four snapshots
matched bitwise; execution/release/kernel/10 s checks passed. This measures SDK calls and explicit IO,
not device pipeline counters; RunGraph time cannot be assigned wholly to movement or waiting.

| Segment | Before first token: 66.465 s | Following 15 steps: 16.844 s |
|---|---:|---:|
| Remaining 16 token-by-token DeltaNet layers | 33.434 s (50.30%, 1536 calls) | All 18 layers: 6.023 s (35.76%, 270 calls) |
| Independent state copy | 14.873 s (22.38%, 1344 calls) | Included in FFN wrapper |
| Two M8 DeltaNet layers | 2.630 s (3.96%, 24 calls) | Not used |
| Attention input projections / rotary positions | 5.478 s (8.24%) | 0.910 s (5.40%) |
| Attention reads / output projection | 5.461 s (8.22%) | 0.837 s (4.97%) |
| FFN wrapper including state commit | 2.795 s (4.21%) | 3.760 s (22.32%) |
| Language-model output head | 0.320 s (0.48%) | 4.811 s (28.56%) |
| Explicit decoder IO + mapped KV | 0.370 s (0.56%) | 0.163 s (0.97%) |

The remainder includes embedding/final normalization; uncovered time is 0.155/0.037 s. FFN wrapper
time is not pure matrix multiplication. Each independent commit copies a logical 1.047 MiB in an
average 11.07 ms, about 1407 MiB cumulatively; actual internal traffic is unknown. Token-by-token
DeltaNet and independent commits account for 72.68% before the first token. Eliminating only commits
has a mathematical TTFT ceiling of 22.38%, not a several-fold end-to-end gain.

### Memory attribution

Initialization ownership snapshots show 976.283 MiB application const + 611.059 MiB nonconst =
1587.342 MiB resident. Weight/NBG accounting is about 1545.288 MiB:

| Component | Accounted size |
|---|---:|
| Shared embedding/head | 485 MiB |
| Original attention weights | 84.006 MiB |
| 18 M1 DeltaNet NBGs | 362.921 MiB |
| 24 M8 FFN NBGs | 566.753 MiB |
| Two extra M8 DeltaNet NBGs | 46.419 MiB |
| Other constants | 0.191 MiB |
| Double-buffered recurrent state | 36 MiB |
| Double-buffered convolution history | 1.688 MiB |
| C128 attention KV | 1.5 MiB |
| Other ordinary tensors | 2.865 MiB |

NBG accounting conservatively covers files/source weights, not bytewise internal allocations. SYSTEM
sampling constrains extra SDK workspace/copies. Duplicate DeltaNet weights, not KV, currently limit
batch coverage. Shared head does not allocate another 485 MiB vocabulary matrix.

### Shared projections and decode candidates

These serial tests followed recovery controls. Final accepted runs released resources and passed
full kernel/10 s checks. Keep the initial two Verify rejections and trailing head-control preparation
timeout as failures, even though revisions later passed. Formal defaults are unchanged.

| Single-layer candidate | Prefill collection | M1 continuation collection | SYSTEM resident | Decision |
|---|---:|---:|---:|---|
| Shared input/output projections; separate M1/M8 recurrence | 1.497→1.662 s | 0.524→0.712 s | 51.701→34.273 MiB | Saves memory, slower. |
| Also fuse output projection and state commit | 1.496→1.579 s | 0.523→0.594 s | 51.701→34.277 MiB | Recovers some submission cost; not integrated. |
| CPU mapped state copy | 3.136→4.399 s | 0.531→0.754 s | Both 51.576 MiB | Rejected. |

Collections use 96 prefill rows followed by 16 M1 steps. Projection baselines use M8 prefill; the
CPU-copy baseline uses M1. Do not mix baselines or call these output throughput. All passed original
pipeline tolerance; shared projections had two strict-state outliers after M1, maximum 0.0004578,
without relaxed thresholds. CPU copy also passed strict tolerance. Shared constants fell
43.355→23.392 MiB per layer; all-18-layer const of 987.993 MiB is an untested extrapolation.
Projection/commit fusion keeps original NBG ports and internal DATACONVERT bindings. Its M1 is
about 16.5% faster than separate submission, but 13.7% slower than original M1; this does not prove
hardware parallelism.

An isolated layer-zero DeltaNet test used identical projected inputs and a nonzero initial state,
two eight-row blocks, then one unchanged FP32-recurrence M1 step. Over 12 timed M8 calls per
configuration, FP32 controls averaged 105.81/104.90 ms and agreed bitwise. Lowering the recurrence
math to FP16 with FP32 state ports took 29.29 ms. The compiler also changed the GEMM implementation.
State passed the pipeline tolerance but pre-projection gated activations failed (maximum absolute
difference 0.3035 from the device control). Broad FP16 compilation took 28.90 ms and produced
nonfinite activations. Both candidates remain diagnostic. Times cover only recurrence RunGraph;
host transfers, projections, and full-model inference are outside the measurement.

Lowering only the joint recurrent-state read MatMul to FP16 kept the state update and gate
calculation in FP32. It averaged 69.74 ms per eight rows (1.51× the FP32 rate). Against the same
device control, both block-end states and the M1 continuation passed pipeline tolerances, but
8 and 15 of 16,384 gated values in the two blocks exceeded tolerance. This variant remains
diagnostic.

Intermediate outputs reproduced both blocks' original gated activations, recurrent state and
convolution history bitwise. At all 23 gated outliers, the FP16 joint MatMul already returned
signed zero on the query read. Across 32,768 query reads the FP32 control had 14,008 nonzero
values below the FP16 normal threshold (2⁻¹⁴); the candidate had no nonzero values below it.
RMS normalization amplified the pre-normalization differences at the outliers by 729–998×,
with identical gate factors. This is consistent with subnormal flushing on the compiled read
path; the measurement does not distinguish accumulation, conversion, or result storage.

Scaling the joint query/key operand by 256 before the FP16 MatMul and multiplying the widened
result by 1/256 cleared all 23 gated outliers on those two blocks. No new pipeline outliers
appeared; both block-end states and the subsequent original M1 step passed pipeline tolerance.
Strict fixed-input checks still had isolated differences. Without intermediate taps, the scaled
graph averaged 70.22 ms over 12 eight-row calls versus 69.74 ms unscaled and 105.36 ms for FP32.
This covers only the first layer and the two tested blocks.

With input normalization and both projection stages restored to the first-layer M8 graph, the
same two blocks took 109.45 ms per block with FP32 reads and 73.06 ms with scaled FP16 reads
(12 timed calls each). Both block outputs, recurrent states and the continuation through the
original complete M1 passed pipeline tolerances against the CPU and device controls. Maximum
hidden-output differences from the device control were 0.00178, 0.00253 and 0.00049 at steps
8, 16 and 17.

On the 96-input/16-output C128 request, replacing only the first complete M8 DeltaNet reduced
prefill from 38.74 to 38.34 s and TTFT from 39.08 to 38.67 s. Twelve blocks predict a saving of
0.44 s from the layer timings, close to the observed 0.40 s. Actual output rates were 0.2874 and
0.2888 token/s. Both runs matched all 16 reference tokens and passed hidden, recurrent and KV
checks. The sampled SYSTEM pool peak increased from 2041.16 to 2041.98 MiB out of 2048 MiB.
These are single-request observations per variant. The original deployment remains the fallback.

With 640 MiB Linux and a 2176 MiB SYSTEM pool, the same 96/16 request passed all original CPU
checks with zero, two and four scaled M8 layers. Four reduced TTFT from 39.31 to 37.80 s and
increased actual output from 0.2856 to 0.2941 token/s. With eight, TTFT reached 36.05 s and all
16 tokens still matched, but one of 56,832 visible keys and one of 56,832 visible values in the
last attention layer exceeded tolerance. Its driver-recorded SYSTEM peak was 2052.48 MiB.

Scaling all 18 DeltaNet prefill layers on this request reduced TTFT from 39.31 to 31.84 s and
generation time from 56.02 to 48.51 s (0.2856 to 0.3298 output token/s). M1 decode remained
near 0.90 token/s. The SYSTEM high-water mark rose from 2045.98 to 2060.61 MiB. All 16 greedy
tokens matched the CPU reference. Against the original tolerances, 3 of 262,144 recurrent-state
elements and 8 of 56,832 visible keys failed, reaching 1.38 and 1.29 times their elementwise
limits. Final hidden and visible values passed. This single-request diagnostic does not establish
long-context or multi-turn accuracy.

At capacity 512 with a 64-token output cap, the original and all-18 scaled variants produced
identical dinner invitations for a 96-token prompt. With 250 input tokens, outputs first differed
at token 37 ("the perfect way" versus "a great way") and matched again from token 39 through 64.
All four runs reached the cap. TTFT fell from 39.01 to 32.13 s and from 102.13 to 82.73 s,
respectively. Actual output rates rose from 0.590 to 0.628 and from 0.373 to 0.420 token/s.
Both variants missed the exact dinner start time in both prompts. Scaled state snapshots exceeded
the original numerical tolerances in both runs.

Retain both deployments. Use the original FP32 state reads as the numerical baseline and fallback.
Use the 18-layer scaled FP16 state reads for lower prefill latency. Both use the same M1 decode
path. The observed rounding and wording differences are an accepted trade-off for the scaled
deployment; keep reporting them against the original tolerances.

### Complete-block Qwen prefill

The standard JSON/C++ entry offers complete eight-token (M8) DeltaNet graphs for all 18
linear-attention layers; original M1 graphs remain resident for decode/tails and as the default
fallback. All 24 FFNs use M8. Shared FCL projections/head, mapped KV, fused normalization,
shared residual blocks and FFN state commits remain enabled; unnecessary intermediate outputs
are not republished. M1/M8 sequentially write shared next-state tensors, distinct from their
current-state inputs. FFN commits once per block; this is not in-place or parallel recurrence.

The complete graphs embed projection weights again. Their explicit SoC profile permits
1408 MiB const / 1024 MiB nonconst. The C128 M16 profile has a separate budget.
Neither const flags nor driver pools change. The original tokenwise model remains available.

EP/SoC builds and offline contracts pass. The 11-14 formal process passed two C512 241→16
requests: CPU acceptance, bitwise diagnostic/state and reset comparisons, release and complete
kernel/10 s observation. No runtime KV revalidation occurred. Historical fault markers remain
under an explicitly authorized soft-restart diagnostic exception; this does not establish
general storage recovery or waive new-fault checks.

| Accepted complete-block workload | Preparation | Prefill | TTFT | Generation wall time | Actual output | Post-first-token decode |
|---|---:|---:|---:|---:|---:|---:|
| C128, 96→16 | 163.504 s | 39.274 s | 39.610 s | 56.326 s | 0.284059 token/s | 0.897342 token/s |
| C512, 96→16 | 164.716 s | 39.022 s | 39.355 s | 56.134 s | 0.285030 token/s | 0.893927 token/s |
| C512, 241→16 | 163.931 s | 98.611 s | 98.948 s | 115.656 s | 0.138342 token/s | 0.897772 token/s |
| Formal C512, 2 × 241→16, mean | 165.098 s, once | 98.468 s | 98.800 s | 115.530 s | 0.138492 token/s | 0.896593 token/s |
| C512, 496→16 | 164.296 s, shared process | 202.654 s | 202.982 s | 219.906 s | 0.072758 token/s | 0.886317 token/s |
| ↳ reset, 512→1 capacity stop | same process | 209.008 s | 209.328 s | 209.328 s | 0.004777 token/s | Not applicable |
| ↳ reset, 96→16 | same process | 39.294 s | 39.626 s | 56.454 s | 0.283417 token/s | 0.891378 token/s |

Each workload was accepted once. The formal row aggregates 32 outputs over two generations;
preparation/snapshots are excluded. The full post-ready phase including release was 248.549 s
within 300 s. Application const/nonconst peaks were 1348.403/623.548 MiB. Sampled SYSTEM/VIRTUAL
peaks were 2026.689/23.008 MiB (combined 2049.697 MiB); driver SYSTEM high-water was 2030.756 MiB.
Linux availability stayed above 251.547 MiB. Aggregate timing reproduced the diagnostic within 0.2%.

The last three rows form a separate resident boundary/reset collection: 503.561 s post-ready
within an explicitly selected 600 s limit. Earlier tokenwise DeltaNet 241→16 measured TTFT
176.494 s, output 0.082834 token/s and decode 0.900147 token/s. Complete-block prefill reduced
TTFT by about 44%, increased actual output by 67%, and left decode essentially unchanged.
This is a historical comparison, not an interleaved trial or long-duration reliability claim.

**Reset contract:** reset changes visible length, not physical KV contents. Compare the new
valid prefix to the CPU reference, preserved masked slots to their previous snapshot and
never-written slots to zero. The original boundary oracle wrongly required physical clearing;
corrected acceptance of saved evidence required no rerun or tolerance change. Retained-history
acceptance is recorded below; C1024 remains unvalidated.

Evidence under `.cache/runs/`: `qwen-full-block-coverage-20261113/const-trial/`,
`qwen-full-block-context-512-20261113/`, `qwen-full-block-long-20261113/`,
`qwen-full-block-boundary-20261113/` (including `reset-review.json`),
`qwen-release-acceptance-20261112/context-repeat-test/`, `qwen-block-prefill-formal-20261113/`
and `qwen-block-prefill-soft-restart-20261114/` (`comparison.json`, `native-run/`).

### Four-layer Qwen decode graphs

On the SoC, six compiled graphs of four complete decoder layers reduced decoder submissions
from 54 to 6 per generated token. Starting from the same real 96-token M8 prompt state,
the next 15 decode steps took 13.45 s with device-side state copies in the final normalization
graph, versus 16.76 s and 16.54 s in the two surrounding layer-internal controls. Copying states through the board CPU
instead took 20.89 s. All 16 greedy IDs matched, and the final hidden vector, sampled
recurrent state, KV and logits passed the frozen pipeline tolerances.

The ordinary 1024 MiB const budget cannot accommodate both the six decode graphs
(951.1 MiB charged) and the existing M8 prefill artifacts. Starting the six graphs from an
empty state with tokenwise prefill took 56.63 s to first token and 70.05 s for 16 outputs,
versus 39.35 s and 56.11 s for the original batched path. The decode result supports
keeping state on the device; the batched path remains the faster complete request at 96→16.

### Balanced DeltaNet prefill on SoC

On Qwen layer 0, replacing eight serial recurrent updates with a balanced triangular
solve reduced complete M8 mixer graph time from 109.43 to 29.11 ms (12 calls each).
Both graphs include normalization, projections, causal convolution and gating. The
exporter needed distinct operands for the transport matrix square, supplied by
multiplying one operand by an all-ones matrix elementwise. State ports remain FP32.
With the fixture uploading and reading back the full state each time, elapsed time
fell from 134.31 to 54.18 ms. Production handoffs differ.

Two consecutive blocks from nonzero state and one unchanged M1 continuation passed
CPU pipeline tolerances and strict comparisons against the serial device control.
Maximum state difference from that control was 0.0000461. Logical payload including
M1 was 45.30 vs 45.29 MiB. In the same session, separate attention replay including
KV writes took 157.46 ms for eight M1 steps vs 11.13 ms for M8. These tests do not
establish full-model timing or accuracy.

### Batched attention prefill on SoC

For Qwen C128 with 96 inputs and 16 outputs, the 18-layer M8 DeltaNet path spent
23.72 s in DeltaNet, 10.73 s in tokenwise attention (including 0.060 s in KV writes),
3.82 s in feed-forward blocks and 0.88 s in embedding. Prefill took 38.96/39.16/39.20 s
with timing disabled/enabled/disabled. All three runs generated identical IDs.

Replaying the first attention layer on the same 96 reference hidden rows reduced time per
eight rows from 154.78 ms (16 graph calls) to 12.19 ms (one compiled graph), including
input, output and KV writes. Each mean covers 36 blocks after one validation pass.
Both matched M1 history and independently accumulated history passed the fixed FP16
tolerances for output, keys and values. Sampled SYSTEM pool peaks were 21.18 and
17.01 MiB in separate processes. Keeping M1 for decode adds 15.69 MiB of constant
payload per new M8 graph. Only three fit the remaining 60.17 MiB constant budget
without further changes. The full-model comparison below tests two M16 loading policies.

### Qwen prefill width comparison

First DeltaNet and first attention mixers in separate contexts, same 96 prompt rows,
three timed passes per width. Times are per 96 rows in ms, graph / including host
transfers. DeltaNet diagnostics transfer the full state per call. Attention includes KV writes.

| Mixer | M8 | M16 | M32 |
|---|---:|---:|---:|
| Balanced DeltaNet | 337.53 / 636.00 | 252.64 / 406.47 | 243.97 / 322.28 |
| Attention | 134.78 / 143.75 | 68.46 / 77.51 | 45.12 / 52.39 rejected |

DeltaNet passed CPU pipeline checks through one M1 continuation. Beyond M16, most
of the measured wall saving came from fewer host transfers. Attention must reshape
head-major results as [8, rows, 256] before transposing. With that correction M16
passed, but M32 still failed on 583 of 98,304 output elements despite exact K/V
agreement with M8 and passing CPU ONNX replay.

### Streamed and resident FP16 prefill on SoC

For Qwen C128, each 96→16 request ran six 16-row blocks per layer across 18 DeltaNet
and six attention layers. Both M16 variants used the same binaries, two M8 FFN calls
per block, FP32 recurrent state and M1 decode on the same boot. Streaming loaded
one graph at a time during the request. The resident experiment prepared all 24
before readiness under a 1472 MiB constant cap. The M8 control uses two
uninstrumented requests from a different boot with the same SDK, driver settings,
input and CPU reference. Times use the board clock.

| Metric | M8 DeltaNet, tokenwise attention | Streamed M16 | Resident M16 |
|---|---:|---:|---:|
| Timed requests | 2 | 1 | 3 |
| Preparation to ready | 168.67 s | 148.56 s | 166.99 s |
| Mean prefill including any on-demand preparation | 39.08 s | 30.35 s | 9.39 s |
| Mean TTFT | 39.40 s | 30.68 s | 9.71 s |
| Mean generation wall | 55.95 s | 47.29 s | 26.29 s |
| Output / post-first decode (token/s) | 0.286 / 0.906 | 0.338 / 0.903 | 0.609 / 0.905 |
| Logical const / nonconst peak (MiB) | 1347.83 / 618.62 | 953.70 / 618.98 | 1453.16 / 618.98 |
| Sampled SYSTEM / VIRTUAL peak (MiB) | 2041.91 / 0 | 1604.84 / 0 | 2131.12 / 0 |
| Minimum sampled Linux available (MiB) | 149.03 | 158.36 | 152.72 |

Each M16 request ran 144 blocks and matched all 16 reference IDs. Across three
requests with history reset, hidden output, layer 22 (zero-based) recurrent state
and final keys/values matched the streamed snapshots byte for byte. Maximum
absolute CPU errors were 0.00391, 0.00248, 0.03369 and 0.03125 respectively.
All checks passed, including unwritten KV slots and resource release. The driver
recorded 44.33 MiB minimum free in the 2176 MiB SYSTEM pool.

Loading, Setup and Verify cost 21.02 s per streamed request or 21.20 s once
during resident preparation. The two runs took 195.85 and 193.21 s respectively
from process start through the first generation, excluding teardown. Subsequent
resident requests reused the graphs. Median resident TTFT was 9.72 s (9.65–9.78)
and median output rate was 0.609 token/s (0.607–0.610). Mean resident prefill
included 4.60 s DeltaNet, 0.55 s attention with KV, 3.29 s FFN and 0.95 s other
work. The comparison covers one prompt and does not separate file access from
SDK preparation or establish long-session stability.

In-place verification avoided retransmitting 552,207,202 bytes. Host elapsed
time between deployment checks fell from 146.17 s to 57.19 s. The earlier
transfer encountered a storage timeout, so the difference is not a controlled
speedup. Host elapsed intervals were about 1.23 times board monotonic intervals
on both boots. Keep workflow and model timings in their respective clock domains.

### Resident M16 integration

The integrated C128 profile keeps all 24 prefill graphs resident. It passed a
96→16 request on retry with 9.38 s prefill, 9.71 s TTFT, 0.606 output tokens/s
and 0.898 post-first tokens/s. SYSTEM peaked at 2131.12 MiB of 2176 MiB.
This covers one fixed request, not retained history or sustained reliability.

Loading only the six attention graphs on demand saved about 82 MiB but increased
prefill to 12.91 and 10.35 s in two untraced requests (0.561 output tokens/s
combined). A traced request between them spent 1.00 s preparing those graphs,
4.57 s in DeltaNet, 3.27 s in FFNs, 0.89 s in embedding and 0.56 s in attention.
All three matched the resident tokens and sampled states byte for byte. Subsequent
continuation failed, so the session did not pass acceptance. The on-demand path
was retired. The failure does not establish a causal link to graph loading.

### Qwen M16 weight precision (offline)

The 24 FP16 M16 mixer binaries total 523.29 MiB (428.90 DeltaNet, 94.40 attention).
They replace the 417.97 MiB M8 DeltaNet set. The standard constant limit remains
1024 MiB. Resident M16 prefill explicitly permits 1472 MiB of constants.

Keeping the floating-point graph and replacing only projection weights with
asymmetric UINT8 preserved all port descriptors. Simulator execution emitted
11.52 MiB for the first DeltaNet and 7.23 MiB for the first attention layer.
Extrapolating those sizes gives about 1181 MiB of logical constants, still above
the standard limit. Both original and modified binaries failed the standalone
simulator import check. Device import, numerical results and speed remain open.
The DeltaNet binary lost all five NN operation records, so compression could
change the execution path.

For the 96-input, 16-output request, CPU replay dequantized the M16 projection
weights to FP16 and resumed the original M1 decoder. Per-tensor UINT8 matched
all 16 tokens but exceeded the pipeline tolerances in 689 recurrent, 13047 key
and 7294 value elements in the final snapshots. Signed dynamic fixed point
first diverged at token 12. Neither candidate qualifies as a drop-in replacement.

#### Why the projection path changes

In the SDK simulator, `vxoGraphOptimization_getKernelType` calls
`vxnneIsNNSupportFormat` before batched fully connected layers can become
convolutions. With FP16 outputs, FP16/FP16 and UINT8/UINT8 activation/weight
pairs passed. FP16/UINT8 failed and retained shader (SH) projections. Explicit
1×1 convolution rejected the same mixed pair during Setup. The simulator and
the pinned SoC library have identical convolution type tables.

Both quantized inputs restored neural network (NN) commands. Counts below
cover the first DeltaNet and first attention mixer including non-projection
operations. They measure static records, not device latency or graph submissions.

| M16 projection layout | DeltaNet NN / TP | Attention NN / TP |
|---|---:|---:|
| FP16 fully connected | 5 / 400 | 10 / 87 |
| UINT8 weights only | 0 / 390 | 6 / 79 |
| UINT8 pair, convolution batch of 16 | 80 / 398 | 70 / 87 |
| UINT8 pair, convolution width of 16 | 5 / 420 | 10 / 103 |
| UINT8 pair, fully connected with shared input conversion | 5 / 408 | 10 / 95 |

The last three variants returned byte-identical mixer outputs and states in
separate simulator executions on rows 81–96 with reference history. Their
calibration used the first 80 rows. Quantizing only output projections left
the same-layer states unchanged, but altered downstream layers. On this one
96-to-16 CPU replay the fully quantized mixer projections matched the first
10 tokens and output-only quantization matched the first 11. Both kept the
original M1 decoder. Independent calibration, NBG import, physical memory
and board speed remain unverified.

### Complete-block conversation and bounded repetition

On 11-14, the same C512 all-18 M8 configuration passed two sequential processes using existing
requests and CPU references. A cached diagnostic entry changed request sequencing only, reusing
the committed model libraries. No operator, weight, default configuration or tolerance changed.

| Request | Input → output tokens | Prefill | TTFT | Generation wall time | Actual output | Post-first-token decode |
|---|---:|---:|---:|---:|---:|---:|
| Conversation turn 1, reset | 28→20 | 12.734 s | 13.066 s | 34.198 s | 0.584835 token/s | 0.899109 token/s |
| Turn 2, retained history | 72→36, 25 new input | 10.513 s | 10.845 s | 49.933 s | 0.720967 token/s | 0.895415 token/s |
| Turn 2, reset/replay | 72→36 | 29.230 s | 29.558 s | 68.550 s | 0.525164 token/s | 0.897616 token/s |
| Long, reset | 241→16 | 97.964 s | 98.288 s | 114.840 s | 0.139324 token/s | 0.906238 token/s |
| Short, reset | 96→16 | 38.904 s | 39.240 s | 55.872 s | 0.286367 token/s | 0.901879 token/s |
| Long, reset again | 241→16 | 98.375 s | 98.695 s | 115.387 s | 0.138664 token/s | 0.898639 token/s |

Conversation turns ended at EOS. Turn 2 reused 47 committed positions, correctly including the
previous final unconsumed token in the remaining 25-token input. Retained/replay outputs were
identical. Checked hidden/recurrent/KV snapshots passed the original CPU and comparison tolerances,
but were not bitwise identical: maximum retained/replay absolute differences were
0.007813/0.001802/0.026367/0.023438 for hidden/recurrent/K/V. No runtime KV revalidation occurred.

The first turn was executed once and reused in both logical two-turn summaries. Each mode generated
56 tokens: retained history took 84.131 s (0.665631 token/s), replay 102.748 s
(0.545024 token/s). Mean TTFT was 11.955 versus 21.312 s; second-turn TTFT fell 63.3%.
There were three physical generations, totaling 92 output tokens, not two independent pairs.
The long/short/long process generated 48 tokens. Both long outputs and checked snapshots matched
bitwise, reset prefix/stale-suffix checks passed, and long TTFT changed by only +0.41%.
The 16-token long/short outputs were length-limited, not complete answers.

Both processes peaked at application const/nonconst 1348.403/623.548 MiB and sampled
SYSTEM/VIRTUAL 2026.689/23.008 MiB (simultaneous combined 2049.697 MiB).
Minimum Linux availability was 251.516 MiB for conversation and 247.563 MiB for repetition.
Preparation was 164.336/164.047 s; post-ready phases including release were 170.257/303.630 s,
within separately preselected 300/360 s limits. Preparation, coarse snapshots and release are
excluded from generation throughput. Both exited normally, released owners/pools and passed
complete-kernel plus 10 s observation without new faults. Historical markers remain; this bounded
acceptance does not establish hours of stability or recovery from future faults.

Evidence: `.cache/runs/qwen-complete-block-sessions-20261114/`, with
`conversation/comparison.json` and `stress/comparison.json` containing actual text, numerical
checks, timings and memory; each `native-run/` preserves execution and full kernel evidence.

### Local endpoint correction

The [C++ correction interface](endpoint-correction.md) separates accepted logical history from
consumed device state. A revision-bound decision retains an accepted prefix and optionally inserts
a replacement/bonus token. Full-history continuation retains state; changed history resets and
replays the corrected prefix. No model graph, default generation behavior, SDK binding, weight
copy or device snapshot was added. No target model or communication service participates.

On 11-14, one C512 all-18 M8 model instance passed the following serial collection using the
existing 28-token rice-and-eggs prompt and new CPU references for the corrected prefixes:

| Step | Input → generated tokens | New text | Prefill | TTFT | Generation | Response including reset | Actual output |
|---|---:|---|---:|---:|---:|---:|---:|
| Initial proposal | 28→4 | `Combine the rice and` | 12.607 s | 12.939 s | 16.311 s | 16.311 s | 0.245230 token/s |
| Reject all; insert `Try` | 29→2 | ` making a` | 13.524 s | 13.853 s | 14.985 s | 15.124 s | 0.133470 token/s |
| Accept ` making`; replace ` a` with ` rice` | 31→2 | ` and eggs` | 14.862 s | 15.190 s | 16.318 s | 16.459 s | 0.122561 token/s |
| Accept both; retain 32 consumed positions | 33→2 | ` together in` | 0.776 s | 1.117 s | 2.213 s | 2.213 s | 0.903931 token/s |
| Fresh reset/replay of the same prefix | 33→2 | ` together in` | 13.859 s | 14.195 s | 15.292 s | 15.422 s | 0.130791 token/s |

There were 12 physical output tokens; inserted correction tokens are not generated output.
Generation throughput excludes reset, preparation and coarse snapshots; the response column
includes reset. The final fresh-replay response is the sum of reset and generation timers.
Post-first-token decode was 0.912407/0.912331 token/s for the matched final pair, but each has only
one decode interval: these short correctness fixtures do not establish a new throughput baseline.
The main measured difference is avoided prefix replay, not a faster decode kernel.

All tokens match the CPU reference. Checked hidden/recurrent/visible-KV snapshots pass original
tolerances; retained versus fresh-replay maximum absolute differences are
0.002075/0.001293/0.013672/0.015625 for hidden/recurrent/K/V, not bitwise equality. Masked stale
KV slots and never-written regions obey the existing reset contract. No runtime KV revalidation
occurred. CPU tests additionally cover EOS, capacity, replacements/bonus tokens, stale/invalid
requests, poisoned sessions after callback failure, and recurrence-aware replay equivalence.

Preparation was 163.754 s and the complete post-ready phase 83.046 s, within 240/300 s budgets.
Application const/nonconst peaks stayed 1348.403/623.548 MiB; sampled SYSTEM/VIRTUAL peaks stayed
2026.689/23.008 MiB. Linux availability stayed above 244.020 MiB. Exit 0, released owners/pools
and complete kernel/10.032 s observation passed without faults. No automatic retry was used.
Host CPU tests and EP/SoC builds pass; OPT device correction and long correction sessions remain
unvalidated. Evidence: `.cache/runs/qwen-local-correction-20261114/trial/comparison.json`,
`native-run/`, CPU fixtures, deployment audit and final health record in the parent directory.

### Split-projection findings and limits

Sharing projection graphs between M1/M8 recurrence saves duplicated embedded weights but did not
provide a reliable whole-model path. The single-layer 96-row + 16-step collection improved
3.644→2.453 s (32.7%); prefill improved 46.0% while continuation regressed 46.4%. Existing pipeline
tolerances passed with recorded stricter-state outliers. Two/four/eight-layer model trials passed
once, but the identical eight-layer package subsequently failed; coverage is not a safe threshold.
All 18 layers initialized at 988.490 MiB const / 646.960 MiB nonconst and 1811.321 MiB SYSTEM,
then failed inference. Do not report failed elapsed time as throughput.

Private state/device copies, mapped handoffs, separate FFN commits and M1-only recurrence with
or without resident M8 all still hung. The last failed after accepted cold-boot recovery, while
complete-M8 graphs passed on the same boot. This rejects split projections as a reliable path,
without proving an internal SDK cause. RunGraph is blocking and static audit found no established
early free or missing wait. Some recurrence calls returned after about 24 s before a later hang;
logging changes did not consistently repair it. Do not add arbitrary sleeps/fences or restore
these variants without a discriminating hypothesis or new SDK/IR support.

Local incident records retain each fault, exact SDK/kernel timeline, identities, evidence paths
and retry boundaries. Apply the [recovery guide](np101-recovery.md) before another experiment.

### FFN marginal cost and head grouping

The same collection was repeated 32 times, with uploads/readback/logging outside graph timing.
Hidden output and final committed states matched bitwise. FFN-only omits state update and is diagnostic.

| Path | 384 prefill calls | 512 decode calls | SYSTEM resident |
|---|---:|---:|---:|
| FFN with internal commit, surrounding-control mean | 3.747 s | 5.068 s | 28.514 MiB |
| FFN only | 3.721 s | 4.924 s | 26.418 MiB |
| FFN + independent commit | 7.590 s | 10.603 s | 26.418 MiB |

Removing internal commit changed decode 2.85%, below the 4.26% control span. An isolated copy's
roughly 10 ms cannot simply be added to fused execution. Focus on still-independent prefill commits.

Grouping eight→16 vocabulary blocks per head graph, without weight copies, reduced a 16-selection
collection 5.103→4.787 s with bitwise logits. The following same-boot 96→16 model pair passed original
numerical/state/KV checks:

| Metric | Eight blocks/graph | 16 blocks/graph |
|---|---:|---:|
| TTFT / generation | 66.948 / 83.768 s | 66.582 / 82.882 s |
| Actual output / decode | 0.1910 / 0.8918 token/s | 0.1930 / 0.9202 token/s |
| Preparation | 149.744 s | 213.177 s |
| Whole-run / ready-state SYSTEM peak | 1604.836 / 1596.727 MiB | 1652.623 / 1596.719 MiB |

One pair gives about 1.07% actual-output improvement, not a robust gain, at about 63 s extra preparation
and 48 MiB extra initialization peak; not adopted. Evidence:
`qwen-shared-projection-resume-20261110/{comparison,ffn-cost-comparison,head-model-comparison}.json`
and archived `diagnostic-sources.tar.gz`; attribution/initial offline artifacts:
`qwen-performance-capacity-20261110/`. Temporary tools are retired, their measurement sources retained.

### Sustained SoC FP16 and device-copy measurements

Alternating two independent source/destination pairs in serial device copy graphs sustained
0.79, 3.36 and 4.13 GB/s of logical read-plus-write traffic at 4, 16 and 64 MiB per copy.
On a subsequent boot, 64, 128 and 256 MiB copies took 32.46, 60.49 and 120.47 ms
(median of five collections of eight synchronous copies). Logical read-plus-write rates were
4.135, 4.437 and 4.456 GB/s; payload rates were 2.067, 2.219 and 2.228 GB/s. Doubling the
block beyond 128 MiB improved bandwidth by only 0.43%. At 256 MiB the two buffer pairs used
1 GiB of mutable tensor storage. Initialization discarded private zero-filled host pages before
tensor upload; timing excluded initialization and validation. Full destination contents matched
after changing the source, and allocations were released. These SDK copy rates describe one
outstanding copy. The physical memory bandwidth and concurrent copy rate remain unmeasured.

The four SoC Linux CPUs streamed a fixed 128 MiB array at 0.145, 0.289 and 0.568 GB/s
with one, two and four pinned threads reading disjoint ranges. Each collection checked the
sum of three passes using unrolled scalar 64-bit loads. These rates measure application reads.

Splitting the real layer-10 Qwen gate projection (1024 inputs, 3584 outputs, 7 MiB of FP16
weights total) across one, two, four and eight concurrent FCL graphs increased M1 latency
from 10.31 to 18.87, 39.64 and 77.53 ms. The corresponding M8 times were 10.58, 19.58,
39.23 and 76.22 ms. Every projection waited for all shards. Input upload, output readback
and joining were outside these timings; a separate eight-shard measurement timed readback
and joining at 0.24 ms for M1 and 1.16 ms for M8. All outputs matched the unsharded run
bitwise and passed the CPU tolerance. All eight IRQ lines advanced in the eight-shard case.
This establishes completion routing; hardware overlap and physical memory traffic remain unknown.
Keep the unsharded FCL for these shapes. Evidence: `soc-read-and-shard-20261121/`.

With Setup, Verify, warmup and explicit host transfers outside timing, a graph containing eight
independent fixed-weight FP16 GEMMs sustained 125.26 GFLOP/s at M/K/N = 64/1024/4096 and
15.97 GFLOP/s at 1024/1024/1024 (median of five timed collections). A separately compiled single GEMM
at the former shape reached 51.22 GFLOP/s; two and four independently pinned workers reached
52.08 and 53.70 GFLOP/s in aggregate. All sampled rows matched FP32 references within tolerance.
The standalone Qwen layer-10 gate/up FCL projections (1024 to 3584), alternating two fixed
weights, delivered 0.68, 5.60 and 12.15 GFLOP/s at one, eight and sixteen rows respectively;
one submission took about 10 ms in each case. All projection outputs passed their original tolerance.
These rates describe the tested graphs and public SDK. They do not measure physical engine
occupancy or establish model decode throughput. Local timings and contracts: `soc-sustained-limits-20261120/`.

A broader SoC sweep found a higher sustained FP16 rate with spatial reuse: a single submission
of 1, 4, 8 and 16 dependent 56×56, 256-channel 3×3 convolutions with ReLU reached 318, 653,
734 and 784 GFLOP/s. These figures count two FLOPs per in-bounds multiply-add, excluding ReLU
and zero padding. The 16-layer graph took 73.74 ms (five collections, 761–794 GFLOP/s).
On identical 64×1024 by 1024×4096 inputs and weights, single-graph ordinary GEMM, transposed
GEMM and equivalent 1×1 convolution reached 18.61, 48.22 and 45.65 GFLOP/s. Supplying the
convolution with prepacked input and consuming packed output gave 45.76 GFLOP/s.

With independent contexts and one graph per thread, increasing workers from one to twelve
reduced aggregate throughput from 54.57 to 37.82 GFLOP/s for 64×4096 by 4096×1024 GEMM and
from 169.34 to 133.43 GFLOP/s for a 28×28, 256-to-512-channel 3×3 convolution. The heavier
16-layer convolution graph scaled from 0.806 to 1.524 and 2.640 TFLOP/s at 1/2/4 workers.
Across five four-worker collections only galcore IRQ lines 0–3 advanced: 28/25/27/35 for the
heavy graph and 30/37/31/42 for GEMM. IRQ distribution shows completion traffic; it cannot
give per-engine busy cycles. OpenVX
reported one logical device and graph device index zero. A separate four-process GEMM run
encountered a driver hang and contributed no accepted multi-process rate. Per-worker output
samples were checked against CPU references. Shape definitions, per-collection timings and
diagnostic source are archived under `soc-fp16-saturation-20261120/`.

Keeping eight 16-layer convolution graphs, weights and IO buffers resident throughout, each
collection executed all eight graphs three times. Median aggregate FP16 throughput was
0.838, 2.820 and 4.563 TFLOP/s with 1, 4 and 8 simultaneous submissions (five collections per
level). Each engine's IRQ count increased by 15 at every level. All 257 sampled outputs per
graph matched the reference tolerance at each level; the observed SYSTEM pool peak was
196.6 MiB, and the pool and GFP allocations returned to baseline. The harness enabled SDK
multithreading once and reused a thread per graph. This run establishes scaling at fixed
residency; it does not isolate the cause of earlier network losses.

## Retired paths and interface limits

| Path | Conclusion / reopening condition |
|---|---|
| SoC Qwen single-token INT8 MatMul | The three layer-10 FFN projections took 12.70 ms in FP16, 76.71 ms with prequantized INT8 inputs and FP16 outputs, and 76.74 ms with explicit input conversion. The INT8 outputs matched each other bitwise. In the tested SDK, the VX GEMM-to-convolution path admits UINT8 or FP16 as its first input and rejects signed INT8 during Setup. The next eligible EVIS kernel is `gemm_I8I8toF16`; the SoC run did not capture its selected kernel. Re-encoding both operands as asymmetric UINT8 with zero point 128 preserves the quantized values. Its device dispatch and speed remain unverified. |
| FFN Verify cache | Saves preparation only; alternating long/short requests and historical-success reruns were unstable. Retired; old bundles require original runner/binary. |
| Shared residual blocks / omitted intermediate publication | About 0.17% model change, no useful gain; SDHCI during release prevented health acceptance. Removed from source/CLI. |
| Transpose–GEMM–transpose (TTGT) | In the native Qwen M1 FFN, ordinary MatMul took 488.27 ms, TTGT took 248.16 ms and shared FCL took 10.41 ms. Each row used one synchronous RunGraph with explicit IO outside timing. For the separately compiled FFN, the compiler emitted identical commands and execution payloads for both layouts. See the [RK1828 comparison](rk1828/performance/qwen.md#calibrated-activations-and-ttgt-on-rk1828). |
| Dynamic external FFN weights | Public Conv/FCL filter ports do not establish dynamic-weight semantics. NaN occurred; MatMul workaround correct but slow. Wait for a new contract/IR. |
| CPU copy, fixed-row copy, more small graphs | No useful gain; some numerical differences. Evidence retained, no formal experimental modes. |
| Parallel Verify | Thread safety unvalidated; v105 Contexts share a process shader-slot table, so separate Contexts do not isolate its 1024-slot budget. |
| Private Verify instrumentation | Tied to x86 library offsets; retired. Public-API timing and numerical/release acceptance remain; the dependent `--lifecycle-check` option is explicitly unavailable. |
| Vendor profiler / VPD output | Collection works on SoC, but old full-model overhead was approximately 127–148×. Pipeline timing and counter units/meaning remain untrustworthy. |

Public/internal NBG port permutations must agree; ONNX order alone is insufficient. MatMul and FCL
may select different hardware paths; mathematical equivalence does not imply equal speed or precision,
and EP/SoC optimal combinations differ. Flush/completion waits include execution; static disassembly
shows boundaries, not root causes. Preserve FP32 recurrent state. FP16 ADD flushes subnormal values,
so arithmetic is not a bit-copy substitute. Vendor IR is not ready; no preemptive MLIR, custom
instruction set or kernel framework.

## Evidence index and remaining boundaries

| Topic | Evidence directory |
|---|---|
| EP completion and throughput definitions | `ep-baseline-finalization-20261015/`, `output-throughput-review-20261009/` |
| OPT NBG/M16 | `opt-fast-prefill-20261016/`, `opt-entry-integration-20261014/` |
| Qwen joint state reads and conversation | `qwen-delta-joint-model-20261109/`, `qwen-prefill-resume-20261109/` |
| All-layer batched FFN | `qwen-ffn-block-model-20261109/` |
| Graph boundaries and state commit | `qwen-ffn-state-commit-20261110/`, `qwen-ffn-state-diagnosis-20261110/` |
| Batched state sharing | `qwen-block-progress-20261110/`, `qwen-shared-state-output-20261110/` |
| Dominant costs and memory | `qwen-performance-capacity-20261110/` |
| Projection/copy/head/FFN comparisons | `qwen-shared-projection-resume-20261110/` |

Remaining work includes longer conversations, faster state rollback, real draft–target acceptance
rates and long-term reliability. Local correction/reset-replay has bounded Qwen acceptance. The complete-block two-turn retained/replay comparison passed. Bounded C512
full-capacity/reset acceptance is recorded above; it does not establish sustained reliability.
EP's accepted exploration remains closed; [TODO](../TODO.md) owns the implementation order.
