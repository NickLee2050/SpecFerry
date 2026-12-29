# Qwen4-9B-A3B on four RK1828 cards

> **摘要**　四张卡各负责连续的十层。本文给出模型包、输入、运行器和回放工具的使用方法。设备实验前仍须检查当前限制。

SpecFerry runs single-request text generation with
[Theunixroot/Qwen4-9B-A3B](https://huggingface.co/Theunixroot/Qwen4-9B-A3B),
a community mixture-of-experts (MoE) derivative. The first full-model deployment uses
four RK1828 cards attached to the RK3588. Each card keeps a consecutive range of decoder
layers and their weights resident. The last card owns the final stream mixer and vocabulary
head. The reference workload has a context capacity of 128 tokens (C128), 96 input
tokens and 16 generated tokens.

See the [performance history](../performance/qwen4-history.md) for the path from serial
generation to the current four-card schedule and the competing designs.
Start with the [board build](#board-build) and [package format](#native-c128-generation-entry-point).
The fastest measured full W8A16 Decode schedule uses [paired device rows](../experiments/qwen4-decode-investigation-results.md#reproduction).
For the C512 diagnostic runner, see the [four-layer phase study](../experiments/qwen4-phase-results.md).
For live C512 generation see [compact KV and joined pairs](../experiments/qwen4-phase-handoff.md#four-card-generation-with-one-resident-bank)
and the [selective Prefill experiment](../experiments/qwen4-phase-handoff.md#live-selective-prefill).
Keep the [original pipeline](../experiments/qwen4-pipeline-results.md#reproduction) as a control.
Check [device holds](inference-roadmap.md#before-any-future-board-work) before any run.
For C512 packages, independent prompts, stopping and timing, use the
[context study](../performance/context-scaling.md) and [runner contracts](../../../framework/devices/rk1828/README.md).
The [capacity estimates](../experiments/qwen4-capacity.md) cover other model sizes and precision choices.

## Board build

Use CMake, Ninja, a C++17 compiler, Cargo, Rust 1.85 or later and the matching RKNN3
runtime and headers. The board binary reads token IDs. Model conversion, tokenization
and CPU reference generation happen separately. Run `cargo fetch --locked` once before offline builds.
For Qwen4 and Gemma Session comparisons, use [the CLI build](../../specferry.md#backend-parity-workflow)
with `specferry compile program --name runtime --target rk1828 --implementation all`. The manual C++ bridge example below
assumes the locally archived RKNN3 1.2.0 headers and a system RKNN3 library.
If Cargo is outside `PATH`, add its toolchain directory first.

```bash
build_dir="$PWD/build/checks/rk1828-bridge"
cmake -S . -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSPECFERRY_TARGET=rk1828 -DSPECFERRY_BUILD_RK1828_RUST=ON \
  -DRKNN3_INCLUDE_DIR="$PWD/.cache/rk1828/sdk-1.2.0/include"
cmake --build "$build_dir"
ctest --test-dir "$build_dir" --output-on-failure
SPECFERRY_RK1828_BRIDGE_DIR="$build_dir/bin" \
  LD_LIBRARY_PATH="$build_dir/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  cargo test --offline --locked --release --lib --bin specferry_rk1828_qwen4_generate \
  --manifest-path framework/devices/rk1828/Cargo.toml --target-dir "$build_dir/cargo"
```

For the C++ backend keep `libspecferry_rk1828_bridge.so` next to each executable. The normal Rust
build produces the generator. The [diagnostics](../../../framework/devices/rk1828/probes)
have separate targets. Build one with `cmake --build "$build_dir" --target NAME`,
or request `specferry_rk1828_rust` to build the generator, five probes and the offline length report.
Each executable supports `--help` without opening a card.

### Native Rust comparison

Configure a separate build directory with `-DSPECFERRY_NATIVE_RKNN3=ON`.
This enables Rust runners, direct RKNN3 graph and Session calls, and Rust
DeltaNet. Install the bindgen CLI and libclang on the build host. Set
`-DSPECFERRY_BINDGEN=/path/to/bindgen` and `LIBCLANG_PATH` if needed.
Bindings are generated in Cargo's build directory from the selected headers.
The generator and all three Session targets keep their executable names.
The CLI defaults to Rust for the qualified Gemma4-12B W4 Session and Qwen4-9B-A3B
W6 profiles. Keep explicit C++ controls for comparison. Raw CMake preserves
its compatible defaults for other users.

For an offline comparison, point `SPECFERRY_RK1828_BRIDGE_DIR` and
`LD_LIBRARY_PATH` at the control build's library directory. Export
`RKNN3_INCLUDE_DIR` and, if needed, `BINDGEN`. Run

```sh
cargo test --offline --locked --release --workspace --features native-sdk,delta-reference-test
```

The reference feature links the old bridge for a three-step comparison of
DeltaNet outputs and recurrent state. Use `native-sdk,native-delta` instead
to build without that bridge. Host tests do not validate on-device scheduling,
callback ordering or throughput. Compare both builds with the same deployment,
token IDs, precision and supervision before extending native defaults.

| Target | Purpose |
| --- | --- |
| `specferry_rk1828_qwen4_generate` | Complete C128 generation, history reuse, prefill scheduling and tracing |
| `specferry_rk1828_projection` | [FP16 projection benchmark](#rust-projection-runner) and [isolated MoE](../experiments/qwen4-decode-results.md#real-layer-0-mixture-of-experts) |
| `specferry_rk1828_pipeline` | [Graph handoff replay](#four-card-pipeline-replay) with explicit state and external inputs |
| `specferry_rk1828_attention` | [Attention core and complete layer replay](#incremental-w8a16-attention-kv-synchronization) |
| `specferry_rk1828_delta` | Replay a DeltaNet layer with optional frozen convolution and recurrent states |
| `specferry_rk1828_output` | Compare mixer logits and selected IDs for fixed hidden rows |

For device comparisons use the same release build, stage placement, package
and frozen token IDs. Record source changes, binary and SDK identities and
raw timings in a new ignored directory. Check device availability before
starting. Run one board process at a time, verify release and inspect kernel
logs before continuing. Stop on a timeout, failed release or new kernel or
storage fault. Preserve the evidence.

## Reference and component checks

Use [fpga03 for new conversions](inference-roadmap.md#offline-compilation-on-fpga03).
The original x86 RKNN3 1.2.0 conversion ran on fpga02. The Qwen4
checkpoint is pinned to `bc7fad8d9ce46b2229d8031506c2d3c3950fb810` with five BF16 weight
shards. Its config confirms 40 decoder layers and eight selected experts out of 48 for
each token. The model config loads with Transformers source revision
`568f1f41a11f65e65b4e5894297812c98e263ed6` and an isolated dependency overlay.
The fpga02 work directory is `~/.cache/specferry/qwen4-rk1828/`. The checkpoint,
reference queue, and per-layer converter queues survive a reboot in this directory.
The pinned configs, download checksums, tokenizer fixtures and precision probes are
in the board cache at `.cache/rk1828/qwen4-9b-reference-20261210-UrfECI/`.
The original dinner prompt encodes to 107 input tokens with the native tokenizer.
The frozen performance fixture uses a shortened 96-token dinner prompt, with
thinking disabled. All five shards total 17,999,905,896 bytes and passed their pinned
SHA-256 checks. The official eager CPU BF16 reference loaded all 975 checkpoint
tensors and produced 16 greedy output IDs per fixture, with no loading discrepancies.
The first 15 output IDs agree between the two dinner prompts. The city fixture has
repetitive Chinese output and serves as a numerical alignment case.

| BF16 CPU fixture | Input tokens | Output tokens | First forward | Next 15 forwards |
| --- | ---: | ---: | ---: | ---: |
| City | 34 | 16 | 3.627 s | 5.244 s |
| Shortened dinner invitation | 96 | 16 | 5.701 s | 5.388 s |
| Original dinner invitation | 107 | 16 | 6.201 s | 5.665 s |

These timings include forward hooks and exclude trace serialization. The board
cache's `full-bf16-reference-evidence/` directory contains the token IDs, texts,
loading report, logs and file digests. The elementwise traces of logits, routers
and states remain in `reference/reference-full-20261210-185733/` on fpga02.

RKNN3 1.2.0 compiled a synthetic `exUnifiedMoE` block with 48 routed experts and eight
selected experts in both W8A16 and W4A16. The converter log shows top-k, gather, FFN,
and result-combination nodes. This checks general-graph conversion at reduced tensor
dimensions. The probe has no board execution or Qwen4 parity result. The source,
compiler logs, and artifacts are in the board cache's `moe-compiler-probe/` directory.

The next probe used the real layer-0 MoE weights, including the shared expert. Both
W8A16 and W4A16 ran on RK1828 with 16 fixed one-token input vectors. Output relative
L2 error against the FP32 CPU reference was 2.53% for W8 and 11.84% for W4. This is
one layer's MLP only. The tensors were read from fully downloaded byte ranges while
the enclosing shard was still downloading. See `real-layer0-moe/comparison.json`
in the board cache for the reference, errors and file digests.

The full first decoder layer also ran in W8A16 and W4A16. In the fixed nonzero-state
probe, hidden output relative L2 was 5.92% for W8 and 6.23% for W4. Recurrent-state
relative L2 was 23.93% for both. The SDK reported FP32 state ports, while all 524,288
elements of each recurrent output were exactly representable as FP16. A separate
unquantized DeltaNet-only control showed the same FP16 representability and 26.74%
recurrent-state error. The resulting loss of precision motivated the host FP32
path below. Evidence is under `layer0-state-probe/` in the board cache.

The general-graph path splits each DeltaNet layer around its FP32 recurrence. RK1828
executes the projection and the residual/MoE graphs, and the host retains and updates
the convolution and recurrent state. With the real first layer, fixed nonzero-state
hidden-output relative L2 was 0.119% in W8A16 and 1.869% in W4A16. A different W8A16
layer passed two successive nonzero-state steps with 0.330% and 0.488% relative L2.
See `delta-two-graph/comparison.json` and `delta-two-graph/layer-02/comparison.json`.

The real layer at zero-based index 3 ran its stream mixing, C128 attention, and MoE
suffix in Rust on RK1828. Eight successive steps repeated bitwise over three resets
at both precisions. Against the FP32 eager reference using the checkpoint weights,
relative L2 was 0.410% in W8A16 and 5.660% in W4A16. Median complete-layer time was
23.80 ms and 21.94 ms per step respectively. See
`attention-composition/board-0003-composition-WuPfMi/results.json` in the board cache.
All ten full-attention layers have their FP16 mixing graphs and both quantized
core/suffix pairs. The audit compared 240 source tensor digests with the complete
checkpoint shards on fpga02.

The genuine per-layer embedding (PLE) uses RK1828 FP16 projections, host FP32
normalization and gating, and an RK1828 convolution with explicit taps. A full-graph
attempt failed in device execution. The split produced 0.0581% relative L2 in a fixed
input control. The integrated Rust path also matched the recorded injection bitwise
on all 8,192 hidden values after restoring the same state twice. Evidence is in
`real-layer1-ple-host-fallback/` and `.cache/rk1828/qwen4-rust-ple-20261210-3L2KnT/`.

The first final-stream mixer export produced incorrect output on RK1828. An explicit
static-shape export reduced mixer relative L2 to 0.090–0.167% across four fixed rows.
With the repaired mixer and unchanged W6A16 vocabulary projection, all four greedy
IDs matched the CPU, with 2.035–2.250% relative L2 over 248,320 logits. The original
and repaired results are in `.cache/rk1828/qwen4-output-diagnosis-YJ4jaX5S/`.

The vendor converter and runtime passed a synthetic causal-attention Session with
Qwen4 metadata. W8 and W4 packages each generated two greedy IDs using an explicit
logits port name and special-token fields. The successful logs and the earlier
session-init faults are retained in `vendor-session/`. The real Session still needs
the Qwen4 decoder composition. A reduced-shape four-card Session carried the PLE
callback input and generated different IDs with the real PLE feature slice and its
zero control at both precisions. See `.cache/rk1828/vendor-residual-session-20261210-lLxhjv/`.

The first real full-attention decoder with a 4,096-logit vocabulary slice
matched a fresh four-row Prefill at 5.416% relative L2. Retained single-row
calls diverged. See `.cache/rk1828/qwen4-output-diagnosis-YJ4jaX5S/vendor-real-layer/`
for the original Session and streaming-convolution failures. The
[follow-up](../experiments/qwen4-decode-investigation-results.md#official-llm-session)
preserved streaming state controls while folding the initial convolution
state. It exercised layers 2 and 3 jointly under actual Session Decode.
The result depends on the compiled shapes. Even a finite callback needs
checking against the reference for that prefix.

The Rust n-gram hash produces the checkpoint's 16 head indices in order and resets
its history after EOS. Its 10-token sequence, including consecutive EOS tokens,
matched the pinned Transformers output for all 160 indices and repeated after reset.
The canonical indices, checkpoint buffers and expected BF16 embedding vectors are in
`reference-fixtures/` in the board cache.

## Runtime and package scope

The Rust generator owns placement, request state, embedding lookup, n-gram history,
sampling and handoffs. The [C++ bridge](../../../framework/devices/rk1828/graph/graph_c_api.h) exposes
bound ports and synchronous graph operations. The host updates sensitive convolution
and DeltaNet states in FP32. Python on the development host handles checkpoint
export, the vendor compiler, package assembly and the independent CPU reference.

| Backend | Decoder precision | Vocabulary head | Verified scope |
| --- | --- | --- | --- |
| SpecFerry general graphs | W8A16 | W6A16 | Four-card C128 and C512 generation, incremental KV and overlapped M1 Prefill. Retained history validated at C128. |
| SpecFerry general graphs | W4A16 | W6A16 | Four-card C128 serial generation and a checked four-worker layout, with a known divergence at output 11 |
| Rockchip LLM Session | Real W8A16 fragments and synthetic W8A16/W4A16 controls | 4,096-logit slice for real layers | Prescribed-history replay. No full Qwen4 Session generation rate established. |

The W8A16 and W4A16 labels describe the quantized weights and activation boundary.
Internal accumulator precision requires separate evidence. The graph executor caps
each weight file at 1 GiB. A card can hold multiple resident graphs. Budget state,
workspace and transient allocations independently of weight files.

For converter details see the [RKNN3 MoE conversion guide](https://github.com/airockchip/rknn3-toolkit/blob/v1.2.0/doc/EN/08_RKNN3_MoE_ONNX_Export_And_Conversion_Guide_V1.2.0.pdf)
and [vendor multi-card examples](https://github.com/airockchip/rknn3-model-zoo#52-multi-card-inference).
The [Qwen3.5 measurements](../performance/qwen.md#fp16-decoder-and-vocabulary-controls)
document the vendor example and its measurement conventions. See the
[remaining validation work](../../../TODO.md#rk1828-four-card-qwen4) before extending the scope.

## Four-card pipeline replay

`specferry_rk1828_pipeline` is a diagnostic for individual graph handoffs.
For overlapped prompt execution use `specferry_rk1828_qwen4_generate --prefill-pipeline`
with the [generation arguments](../experiments/qwen4-pipeline-results.md#reproduction).
The replay loads consecutive graph ranges on four explicit cards.
It binds ports once and keeps each graph resident for the replay. The TSV lists one
stage per line with device ID, model directory, first core, FP16 input name and FP16
output name. Model paths resolve relative to the TSV. Additional input/output name
pairs declare zero-initialized state fed back after each step. A device can have more
than one consecutive row. The replay reports graph, handoff and state-copy times
separately. It exercises the host schedule before a complete model package is available.

```sh
cmake --build build/rk1828-rust --target specferry_rk1828_pipeline
build/rk1828-rust/bin/specferry_rk1828_pipeline STAGES.tsv INPUT_ROWS.bin OUTPUT_ROWS.bin
```

All four cards passed the archived FP16 projection with bitwise output, including the
previously gated `0000:01:00.0`. This is bounded evidence for that graph. In a separate
resident run, eight input rows passed through four distinct FP16 affine graphs, one per
card. The final rows matched the CPU formula bitwise. Evidence is in
`.cache/rk1828/four-card-projection-preflight-20261210-9yBujY/` and
`.cache/rk1828/four-card-handoff-20261210-YfJrRg/`.

The four-card state control passed twice from reset with eight input rows. Its
FP16 state output allocated 512 bytes for a 256-byte row, so the bridge copies
the logical row after checking its tensor contract. The real Qwen4 first layer
has an additional layout change. Its recurrent output uses compact FP32 NCHW
and the input uses FP32 NC1HWC2. The bridge checks both shapes and strides before
packing the channel groups and synchronizing the input.

A resident chain of four copies of the real first-layer graph ran two successive
inputs at each precision. Both runs per precision reproduced the same bytes after
reset and all output values were finite. This exercises the 8192-wide handoff,
convolution state and blocked recurrent feedback. It does not establish full-model
accuracy. Evidence is in `.cache/rk1828/four-card-layer0-replay-20261210-KfskDw/`.

A later run placed the four distinct first decoder layers on the four cards. It
processed nine real prompt IDs using the checkpoint embedding, PLE, FP32 DeltaNet
state, and C128 attention. Both W8A16 and W4A16 reproduced all four layer outputs
bitwise across two resets. At the fourth layer, hidden relative L2 against the BF16
CPU reference was 4.37% for W8A16 and 12.39% for W4A16. The nine-token pipeline
took 636–666 ms and 606–644 ms respectively, excluding load and file output.
Evidence is in `.cache/rk1828/qwen4-four-card-prefix-20261210-qWObXW/`.

## Native C128 generation entry point

`specferry_rk1828_qwen4_generate` accepts frozen input IDs and a complete package
manifest, and prints generated IDs and request timings. It can reset request state
between repeats while keeping the graphs resident. The initial path runs one token
per graph step in both prefill and decode. The manifest starts with
`specferry-qwen4-c128-v1` and `W8A16` or `W4A16`, separated by a tab. It then lists
40 decoder rows in checkpoint order, with exactly four consecutive device ranges.

| Row tag | Tab-separated fields after the tag |
| --- | --- |
| `delta` | Device ID, pre-graph directory, post-graph directory, host FP32 state weights |
| `attention` | Device ID, pre-graph directory, attention core directory, post-graph directory |
| `ple` | Projection directory, convolution tail directory, packed key/query/convolution scales |
| `output` | Final stream mixer directory, W6 vocabulary graph directory |

The last two stanzas follow the decoder rows. Asset paths resolve relative to the
manifest. `input-assets/` contains raw checkpoint BF16 embeddings, n-gram metadata,
and frozen FP16 rotary tables. Build these on fpga03 with
`tools/deploy/export/rk1828/qwen4_inputs.py` using the pinned reference environment.
The script verifies the two source shards and records the export digests.
`tools/deploy/export/rk1828/qwen4_package.py` assembles the verified converter
output into the manifest layout on fpga03 and records per-card weight sizes and
file digests. It uses hardlinks within the conversion host's artifact filesystem.

The runner spreads single-core decoder graphs across the card's eight cores and
keeps every graph of a decoder layer on one core. With all graphs pinned to core 0,
the first W4A16 package failed `MODEL_SETUP` after the first 11 resident graphs.
The rejected graph passed on its own. With the same package spread over the eight
cores, all 22 decoder graphs assigned to the first card loaded and released
successfully. The logs are in
`.cache/rk1828/qwen4-9b-four-card-packages-20261210-LghCU8/`.
The two-core final mixer and eight-core vocabulary projection use a start core
of zero. The W8A16 graph for decoder index 9 starts on core 4 when assigned to
the same card as PLE. On core 1 its residual/MoE suffix failed on the first token
with PLE and another decoder layer resident. On core 4 the same ten-layer prefix
completed with a bitwise-identical input row to the moved layer. The controlled
test establishes a placement dependency and leaves the internal SDK limit open.

```sh
cmake --build build/rk1828-rust --target specferry_rk1828_qwen4_generate
build/rk1828-rust/bin/specferry_rk1828_qwen4_generate PACKAGE.tsv INPUT_IDS.txt 16 2
```

For W8A16 with incremental KV, the optional `--prefill-pipeline ROWS` switch
overlaps successive prompt groups on the four cards using these same M1 graphs.
See the [implementation and controlled measurements](../experiments/qwen4-pipeline-results.md)
for host affinity, timeline interpretation and diagnostic commands.

The experimental `--device-rows` option requires M1 graphs and ranged KV.
On W4A16, ranged KV requires a single prompt with `--prefill-pipeline 1`,
`--workers-per-card 4`, `--device-rows` and four core groups per card. Keep other
W4A16 configurations on the original serial full-KV path. See the
[Decode measurements](../experiments/qwen4-decode-results.md) for the precision
comparison, forced histories and four-layer diagnostics.
Within each decoder layer the projection reads the residual graph's uploaded
hidden input. The residual graph reads the projection's injection scales directly.
The attention core also consumes the projection output and passes its result
directly to the residual graph before any KV input updates. These connections
reuse FP16 rows within a card and core. Inter-layer handoffs, host recurrence
and KV packing remain separate.

Each invocation passes a temporary copy of the consumer input descriptors to
`rknn3_run`. The producer retains ownership of its allocation. The bridge checks
matching single-core placement, shape, strides and allocation capacity.
Direction matters. Layer 0 has a 16 KiB logical hidden row, a 16 KiB projection input
and a 256 KiB residual input allocation. Only the latter fits both contracts.
The RKNN3 1.2.0 header does not guarantee cross-context reuse. Keep this option
off by default and validate it again after SDK, model or placement changes.

The [Decode follow-up](../experiments/qwen4-decode-followup-results.md) uses W8A16,
`--attention-kv ranged --prefill-pipeline 1 --device-rows` and four or five
workers per card with the matching core groups. Its switches are opt-in.

| Option | Scope | Behavior |
| --- | --- | --- |
| `--ranged-hidden` | Prefill and Decode | Write the live 16 KiB row to the existing 256 KiB DeltaNet residual allocation. |
| `--prepare-attention` | Decode | Upload the current rotary rows and mask before the hidden row arrives. |
| `--overlap-kv` | Decode | Pass the hidden row downstream before committing KV. The last stage waits for all previous commits. |
| `--overlap-ple` | Prefill and Decode | Project the current n-gram concurrently with layer 0. Join before the gate. |
| `--device-ple-history` | Prefill and Decode | Exchange the PLE tail's two dedicated FP16 history buffers before the next position. |
| `--adjacent-rows` | Prefill and Decode | Borrow a DeltaNet output directly for both attention consumers on eligible same-core pairs. |
| `--paired-rows` | Prefill and Decode | Use five workers per card. Place each pair after the input stage on one core, passing one row directly into the next DeltaNet or attention layer. |
| `--delta-threads 2` or `4` | Decode | Split disjoint heads across the calling CPU thread and sleeping helpers. The default is one thread. |

For `--trace-request`, the `decode_prepare` and `decode_commit` spans capture
work outside the main row intervals. Sum the call counts across all three
phases. Concurrent spans can overlap. With overlapped PLE, `helper_wait_ns`
is the calling stage's wait for the auxiliary worker. Its concurrent work is
excluded from the stage's graph and IO counters. Both PLE switches still
reject four-layer diagnostics and `--compare-pipeline`. The four-layer replay has
no eligible adjacent pair in its normal layout. Build the generator with
its matching bridge for PLE exchange, CPU teams and output reservation.

The [paired placement](../experiments/qwen4-decode-investigation-results.md#borrowing-rows-across-layers)
uses `--paired-rows` in place of `--adjacent-rows`. It enables 19 device
links instead of four. Each of nine DeltaNet producers reserves space for a
256 KiB residual binding while preserving the 16 KiB row shape. The first
worker continues to process the PLE gate between its two layers.

For the full W8A16 pipeline with `--prefill-pipeline 1`, the optional
`--workers-per-card` switch assigns consecutive groups of decoder layers
to separate workers on each card. Two workers get five layers and four
cores each. Four workers get 2, 3, 3 and 2 layers respectively, with two
cores each. Five workers get two layers each. PLE stays on core 1 and
layer 9 stays on core 4. The output head runs after the last prompt row
has reached the final worker. All three splits keep the same layer-to-card
assignment, graph set and precision.

The [placement module](../../../framework/models/qwen4/rk1828/placement.rs)
maps each decoder layer to a core and splits the card's range into stages.
The core grouping follows the worker count. For placement controls, use
`--core-groups 2` with one worker, or `--core-groups 4` with two workers.
The ordinary split layouts preserve the number of decoder layers per core.
Only the two-group split also preserves the per-core count of each layer
type. The optional paired layout changes layer counts per core.

Each worker owns its graph handles and state for their full lifetime. A
per-card lock permits concurrent rows and prevents graph release during a
sibling's row. Pipeline handoffs are outside the lock. The early PLE worker
uses its own graph and never takes that lock. The first attempt
with overlapping core sets failed during graph execution. The disjoint
placement is specific to this 40-layer package with ten layers per card.

The prepared W4A16 and W8A16 packages passed deployment SHA-256 verification on the
board. Each assigns ten consecutive layers to a card. The W4A16 per-card weight
files total 1.30, 1.26, 1.26 and 1.70 GB. The W8A16 totals are 2.33, 2.28, 2.29 and
2.72 GB. These are compiled weight file sizes. Peak device allocation remains to
be measured separately.

## Four-card dinner request

Both four-card graph packages used the same dinner prompt and W6A16 vocabulary
head. Each package generated 16 IDs twice with identical results after reset.
W8A16 matched all 16 BF16 IDs. W4A16 matched the first 10 and diverged at the
eleventh output ID, producing 1049 where the BF16 reference produced 26760.
Both packages used single-token prefill and decode with FP32 DeltaNet updates
on the host. Load and state reset are outside request timings.

| Precision | Input / output | Setup | TTFT | Output rate | Decode after first token | BF16 matching prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 96 / 16 | 186.89 s | 72.12–73.21 s | 0.189–0.190 tok/s | 1.26–1.32 tok/s | 16 / 16 |
| W4A16 | 96 / 16 | 148.47 s | 68.68–69.61 s | 0.199–0.201 tok/s | 1.37–1.40 tok/s | 10 / 16 |

See `w8a16-dinner96-layer9-relocated.log`, `w4a16-dinner96-final-placement.log`
and `dinner96-comparison.json` in
`.cache/rk1828/qwen4-9b-four-card-packages-20261210-LghCU8/`.

### W8A16 stage profile

The same resident four-card package ran the 96-input, 16-output request with
instrumentation off, on, and off. All three runs matched the reference IDs.
Instrumented request wall time was 0.39% above the mean of the two controls.
The breakdown accumulates synchronous application-stage timings in memory and
excludes initialization and logging.

| Stage | Time to first token | Mean time per post-first token |
| --- | ---: | ---: |
| Explicit tensor copies and SDK synchronization | 36.61 s | 396.4 ms |
| Synchronous graph calls and completion | 22.30 s | 237.7 ms |
| Host FP32 DeltaNet update and precision conversions | 12.88 s | 151.4 ms |
| Remaining host work | 0.21 s | 6.9 ms |

Each post-first token uses 94 graph calls. The 40 decoder residual/MoE graphs
take 122.9 ms of the graph time. The vocabulary matrix projection takes 2.4 ms,
with logit readback and greedy selection timed separately. Of the 27.2 MB of
explicitly counted logical tensor payload per decode step, 23.4 MB is the fixed
C128 past/present KV transferred by the ten attention layers. The logical byte
count excludes PLE state feedback and device-side traffic. Synchronous SDK call
time includes dispatch and waiting, so it cannot identify individual device operators.

The archived 96-input, 16-output Qwen3.5-0.8B controls decoded at 10.10 tok/s
with six SpecFerry decoder graphs and 114.48 tok/s with the dedicated W8A16
LLM Session. The profiling controls for Qwen4 decoded at 1.29–1.31 tok/s.
Model size, state placement, graph granularity, and runtime all affect this comparison.
See `.cache/rk1828/qwen4-profile-20261210-UyVjIB/summary.json` and the
[Qwen3.5 controls](../performance/qwen.md#eight-core-llm-session-comparison).

### Incremental W8A16 attention KV synchronization

The `ranged` mode uses RKNN3 range synchronization with the original C128
graphs. A one-time upload initializes each layer's historical K/V input buffers.
Each ordinary step reads the two FP16 heads for the current token from each
present tensor, packs one history stripe per tensor, and updates those two
ranges on the card. At the last position the step produces its attention output
without appending a history stripe. The `full` control retains its original
whole-tensor transfers.

The layouts differ. Each dense NCHW output holds two 512-byte rows in scratch
slot 127 at byte offsets 65,024 and 130,560. The next NC1HWC2 input needs an
8,192-byte stripe at `occupied * 8192`, with only the first two lanes of each
16-lane group populated. The host repacks the new rows while history stays
on the card. Complete all output reads before updating any input. A partial
update requires reset before further execution.

Layer 3 ran on `0003:31:00.0`, starting all three graphs on core 0. The W8
control and range mode matched bitwise on the two consecutive steps after a
96-position prefix, including dense present K/V, packed next past K/V and mask.
They also matched on the final legal C128 position and after resetting to an
empty cache. All eight layer outputs matched the archived W8 result on each of
five warmed replays per arm from an empty cache.

| Per layer step | Full | Ranged |
| --- | ---: | ---: |
| Complete layer, uninstrumented median across five eight-step passes per arm | 24.37–25.20 ms | 12.43–14.28 ms |
| K and V read calls / requested bytes | 2 / 262,144 | 4 / 2,048 |
| K and V write calls / requested bytes | 2 / 2,080,768 | 2 / 16,384 |
| Mean measured KV read time | 2.75 ms | 1.92 ms |
| Mean measured KV write time | 9.06 ms | 0.81 ms |
| Median reset and initialization per pass, outside layer timing | 0.28 ms | 9.50–9.51 ms |

The transfer counts exclude the mask, initialization, snapshots and traffic
inside the device. The instrumented medians differed from the mean of the two
uninstrumented medians by +0.3% for full and +11.1% for ranged in this bracket.
Use the uninstrumented runs for the layer speed comparison. The raw passes,
output dumps and build identity are under `.cache/rk1828/qwen4-kv-oKo04H84/`.

The four-card comparison used the same W8A16 package and 96-input, 16-output
dinner request, with two reset requests per arm in full → ranged → full order.
The ranged arm selected the new path for all ten full-attention layers. All
six requests generated the same 16 IDs as the frozen BF16 reference.

| Request metric | Full (four requests) | Ranged (two requests) |
| --- | ---: | ---: |
| TTFT | 70.98–71.65 s | 62.95–64.37 s |
| Generation wall time | 82.33–83.01 s | 72.85–74.77 s |
| Actual output rate | 0.193–0.194 tok/s | 0.214–0.220 tok/s |
| Decode after the first token | 1.26–1.33 tok/s | 1.44–1.52 tok/s |
| Reset including KV initialization | 12.7–13.3 ms | 92.4–104.3 ms |

The median post-first-token rate increased by 12.5%, and median generation wall
time including reset decreased by 10.9%. Setup took 184.9–185.6 s across the
three arms and is outside the request timings. Select the validated W8 path
with `--attention-kv ranged`; the CLI defaults to `full`. This acceptance
covers the frozen dinner request and the layer replay cases above.
See `.cache/rk1828/qwen4-kv-oKo04H84/summary.json` for individual results.

#### Replay layer 3

After the [board build](#board-build), use a fresh directory for each replay.
The first command restores a 96-position prefix. The chain command runs the
full layer from an empty cache. Run the device commands separately and check
each exit and release. Repeat with `mode=ranged` and the same `out`.

```bash
cmake --build "$build_dir" --target specferry_rk1828_attention
cache="$PWD/.cache/rk1828"
layer="$cache/qwen4-9b-four-card-packages-20261210-LghCU8/w8a16/layer-03"
prefix="$cache/qwen4-rust-attention-20261210-uQnDWA/fixture"
ref="$cache/qwen4-9b-reference-20261210-UrfECI"
fixture="$ref/attention-composition/board-inputs/chain-fixture"
out=$(mktemp -d "$cache/qwen4-attention-replay-XXXXXXXX")
probe="$build_dir/bin/specferry_rk1828_attention"
card=0003:31:00.0
mode=full
"$probe" "$card" "$layer/core" "$prefix" 96 "$out/prefix-$mode" --attention-kv "$mode"
"$probe" chain "$card" "$layer/pre" "$layer/core" "$layer/post" "$fixture" \
  "$out/chain-$mode" --attention-kv "$mode"
```

Use `diff -qr "$out/prefix-full" "$out/prefix-ranged"` and
`cmp "$out/chain-full/output.f16" "$out/chain-ranged/output.f16"` for bitwise
checks. The chain reports full-layer timings. Insert `--profile-kv` before
`--attention-kv` only for a separate diagnostic run.

### Eight-row DeltaNet prefill on W8A16

The layer-0 replay used the first 17 token embeddings from the frozen 96-token
dinner prompt. Each timed pass processed the first 16 rows through the complete
layer, including graph execution, FP32 recurrence, copies and synchronization.
One additional M1 row checked the handoff to single-token execution. The run
used PCIe device `0003:31:00.0`, core 0, one warmup and eight measured passes.
The M1 control agreed byte-for-byte with the original Rust runner.

| Variant | Median per 16 input positions | Worst relative L2 across the 16 hidden rows |
| --- | ---: | ---: |
| M1 control before and after | 258.46–263.60 ms | 0 |
| M8 projection and M8 suffix | 68.39 ms | 5.408% |
| M8 projection and M1 suffix | 186.87 ms | 5.408% |
| M8 projection, separate M1 injection gate and M8 suffix | 116.51 ms | 0.073% |
| M8 projection, separate M1 injection gate and M1 suffix | 203.97 ms | 0 |

The original M8 projection returned the same recurrent projection bytes and
FP32 states as M1, but its four residual injection scales differed. In
particular it returned approximately 0.0001068 for several gates that saturated
to zero in M1. Supplying the recorded M1 scales to the M8 suffix reduced the worst
hidden-row error from 5.408% to 0.073%. A standalone M1 gate reproduced those scales
on the board. With the original M1 suffix, the layer matched all hidden rows,
convolution and recurrent states at positions 8 and 16, and the following M1 row
bitwise. The remaining M8 suffix difference is outside the FP32 recurrence.

The projection-only bank uses the last row of the table. Its M8 projections
and M1 gates add approximately 261/228/261/228 MB of compiled weight files on
the four cards.
The generator schedules each block by layer. PLE, the ten full-attention layers
and the FP32 DeltaNet update still visit positions in causal order. Absolute rotary
positions and incremental attention KV are shared with M1. The final partial
block and all decode steps enter the existing single-token path.

Compile each DeltaNet layer on fpga03 from its pinned M1 `pre.onnx`:

```sh
python tools/deploy/export/rk1828/qwen4_delta_prefill.py SOURCE/pre.onnx BANK/layer-00
```

The bank stores `pre/model.rknn`, `pre/model.weight`, `gate/model.rknn`,
`gate/model.weight` and source/artifact SHA-256 digests under each DeltaNet layer
directory. Verify deployment digests at copy time and keep the original package
for both comparison arms. Pass the bank before the attention option:

```sh
specferry_rk1828_qwen4_generate PACKAGE.tsv INPUT_IDS.txt 16 2 \
  --prefill-m8 BANK --attention-kv ranged
```

The board evidence and converter manifests are in
`.cache/rk1828/qwen4-prefill-N5xJ0rig/`.

With incremental KV enabled for both arms, the four-card projection-only bank
regressed despite its isolated layer win. Two 96/16 runs took 72.62–72.84 s
to first token compared to 62.80–63.16 s for M1. Post-first decode ran at
1.33–1.35 tok/s compared to 1.47–1.49 tok/s for M1. All four requests matched
the 16 BF16 IDs. The 107/16 request processed 13 complete blocks and three tail
tokens. The candidate and fresh M1 control produced identical 16 IDs. Both
produced ID 3172 at the last position, where the BF16 reference produced 2688.

The separate suffix bank is built with `qwen4_delta_prefill.py SOURCE/post.onnx
BANK/layer-00 --post` and selected with `--prefill-post-m8 BANK` after the
projection bank option. It adds 1.58/1.38/1.58/1.38 GB of suffix weights per card
on top of the projection and gate files if all suffixes are loaded. Loading all
30 suffixes on their original cores returned `ACK_FAIL` at `MODEL_SETUP` for
the layer-0 projection on the first card. The host kernel log contained no
corresponding device or storage fault. The SDK error does not identify the
precise resource limit.

A placement retry loaded 24 M8 suffixes, six on each card. The original M1
graphs retained their placement. The additional graphs were distributed using
compiled weight sizes, with the M8 suffixes assigned to the six lightest cores
on each card before placing the projections and gates. The suffix bank's
optional `placement.tsv` contains layer index, projection/gate core and suffix
core in each tab-separated row. A dash selects the M1 suffix for that layer.
This version holds approximately 1.41–1.44 GB of additional compiled weights
per card. The M1 injection graph still runs during prefill. Decode and the final
short block use the original M1 execution path.

| Four-card 96-input, 16-output workload | M1 prefill | M8 projection and M1 suffix | M8 projection and 24 M8 suffixes |
| --- | ---: | ---: | ---: |
| TTFT | 62.80–63.16 s | 72.62–72.84 s | 59.93–60.21 s |
| Generation wall | 72.99–73.20 s | 83.86–83.93 s | 71.41–71.73 s |
| Actual output rate | 0.219 tok/s | 0.191 tok/s | 0.223–0.224 tok/s |
| Post-first decode rate | 1.47–1.49 tok/s | 1.33–1.35 tok/s | 1.30–1.31 tok/s |
| Resident package setup | 185.87 s | 258.81 s | 311.08 s |
| BF16 greedy IDs, each of two requests | 16/16 | 16/16 | 16/16 |

The 24-suffix experiment reduced median TTFT by 4.6% and generation wall time
by 2.1%. It also reduced median post-first decode rate by 12.0% and added 125 s
of setup. The experiment retains the M1 default and exposes the blocked paths
for reproducible comparisons. These data do not isolate the cause of the decode
regression.

After the two 96/16 requests, the same resident 24-suffix process reset and
ran the 107/16 request. It processed 13 complete blocks and a three-token tail.
TTFT was 66.93 s versus 71.42 s for the 107/16 M1 control. Generation wall was
78.30 s versus 81.58 s, with 1.32 versus 1.48 tok/s after the first token.
All 16 IDs matched the M1 control. Both 107/16 paths produced the same
15-token BF16 prefix and the same final deviation described above.
See `.cache/rk1828/qwen4-prefill-N5xJ0rig/summary.json` for all requests.

### Resident control and shared-shape prefill probes

The M1 → M8 → M1 comparison held all existing model graphs and the 30 M8
projections, 30 M1 gates and 24 M8 suffixes resident in one process. The only
per-request switch was whether to run block prefill. The 96/16 requests used
incremental KV and all matched the same 16 greedy IDs.

| Prefill schedule, same resident graphs | TTFT | Generation wall | Post-first decode |
| --- | ---: | ---: | ---: |
| M1 before | 75.51 s | 87.39 s | 1.263 tok/s |
| M8 | 62.46 s | 74.50 s | 1.246 tok/s |
| M1 after | 75.06 s | 86.93 s | 1.264 tok/s |

M8 shortened TTFT by about 17% within this resident configuration. The slower
decode was already present in the resident M1 controls relative to the older
M1-only package. This isolates the phase switch but leaves the cause of the
cross-process resident-package difference open. Setup took 325.53 s.

The layer-0 M1/M8 dynamic-shape suffix compiled to one 196,905,472-byte weight
file, nearly the size of the static M1 suffix alone. On RK1828 both shapes
could be selected with the public shape API. With fresh input uploads, the
M8 result differed from the static M8 by 0.0159% relative L2, while the M1
result contained nonfinite values on every checked iteration. Reversing the
compiler's declared shape order produced byte-identical model files. A fresh
context executing only M1 still returned 545 nonfinite elements out of 8,192
on all five calls. The static M1 control returned finite values. The
shared-shape suffix remains diagnostic.

Replacing the M8 projection gate sigmoid with a sign-aware exponential
lowering brought injection scale differences within one FP16 unit at a value
of one on the layer-0 fixture (maximum absolute difference 0.00097656).
Projection bytes and FP32 recurrent and convolution state still matched the
M1 control. The larger residual/MoE hidden outlier persisted at 5.415%
relative L2. This checks the two blocks and one M1 continuation on one layer.

In a separate four-card diagnostic, both repetitions consumed the original
M8 projection's eight gate rows directly, bypassing the per-token M1 gate
calls. The same 30 projections, 30 M1 gates and 24 M8 suffixes remained resident.
The 96/16 request reached its first token in 48.24–48.68 s, compared to 62.46 s
with the original gate calls in the preceding resident experiment. All output
IDs repeated between the two diagnostic requests, but only the first nine
matched the accepted path. The tenth ID was 0 instead of 13. Keep the
per-token gate in the checked block path. The candidate runner and per-request
data are archived in `.cache/rk1828/qwen4-prefill-history-0eqPRB5c/`.

### Retained history on four-card W8A16

The native generator can run a sequence of tokenized turns in one process.
Each input line supplies the raw token IDs to append after the previous
generated IDs. The caller supplies the chat delimiters for its template. Use
`--conversation retain` to reuse the exact prefix, `replay` to clear the model
and process the entire prompt again, or `compare` to run both sequences with
the same resident graphs and reject different generated token IDs. Each
sequence starts with a reset. An over-capacity request is rejected.

```sh
specferry_rk1828_qwen4_generate PACKAGE.tsv CONVERSATION.ids 8 \
  --conversation compare --attention-kv ranged
```

The runner retains attention KV, FP32 DeltaNet state, convolution history,
PLE state and the input n-gram history for committed token positions.
It still consumes the previous turn's final prediction at its original
absolute position. An unsuccessful execution leaves no resumable prefix.

With the M1 prefill baseline and incremental KV, both arms generated the same
eight IDs in each turn. The first prompt contained 39 tokens. The second
contained 69, of which 46 were already committed. Reuse processed 23 positions,
including the prior final prediction. Second-turn TTFT fell from 46.09 to
15.64 s and generation wall time from 50.96 to 20.25 s. These are one replay
and one reuse sequence in one process. The capped outputs serve as an exact
token check for the history path. Raw input and logs are under
`.cache/rk1828/qwen4-prefill-history-0eqPRB5c/`.

## Rust projection runner

After the [board build](#board-build), build the optional projection target.

```sh
cmake --build build/rk1828-rust --target specferry_rk1828_projection
build/rk1828-rust/bin/specferry_rk1828_projection DEVICE MODEL_DIR SAMPLES.bin OUTPUTS.bin
```

For the C++ backend keep `libspecferry_rk1828_bridge.so` beside the executable. `MODEL_DIR` contains the
archived FP16 gate projection's `model.rknn` and `model.weight`. The input fixture contains
16 packed FP16 rows of width 1024. The runner prebinds the `hidden` input and `gate` output,
warms up while collecting all 16 output rows, and then reports eight timed collections.
Each timing includes synchronous graph execution and excludes host buffer copies and
explicit synchronization. The RKNN3 graph API exposes a single synchronous run call.

The compiled graph, weights and input fixture were rebuilt on fpga02 with hashes matching
the original archive. On RK1828 `0001:11:00.0`, three Rust and three C++ processes each
produced all 16 output rows bitwise identical to the archived hardware output. Each process
timed 128 calls. The medians across 24 collection averages were 725.7 µs/call for Rust and
721.6 µs/call for C++, with ranges of 683.4–909.9 and 674.2–790.3 µs/call respectively.
These synchronous measurements do not isolate FFI overhead. The comparison used the
archived C++ runner and the new Rust release binary. Evidence is in
`.cache/rk1828/rust-projection-20261210-1iIiIn/`, with the original control under
`.cache/rk1828/qwen3.5-0.8b/linear-bitwidth-z4XxDXDV/`.
