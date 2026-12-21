# Build and run

Start with the [project overview](../README.md) for the hardware and execution modes.
Run the commands below from the repository root.

Terms used in this guide:

- **SDK** (software development kit): the vendor headers and libraries used to build and run
  device code. **Rootfs** is a copy of the board filesystem used to locate compatible libraries
  during cross-compilation (building board executables on the host).
- **Checkpoint**: the original model weights and configuration. Export converts these into the
  weights and metadata consumed by SpecFerry.
- **NBG** (Network Binary Graph): a device graph compiled offline by the vendor tools. A model
  package combines these graphs with metadata describing their inputs, outputs and source weights.
- **KV cache**: stored attention keys and values reused when generating subsequent tokens.
  **Prefill** processes the input prompt; **decode** generates subsequent tokens one at a time.
- **FFN** (feed-forward network): the per-token projection block within a decoder layer.
  **FCL** (fully connected layer): an SDK operation used for linear projections.
- **C128** means a capacity of 128 tokens; **M8** means a graph processes eight token rows at once.
  These names describe dimensions, not different models.

## Requirements

Use Conda, Python 3.12, CMake 3.18+, Ninja, a C++17 compiler and OpenSSL development files.
Vendor SDKs, drivers, compiler rootfs, model checkpoints and NBG packages are **not included**.
The pinned SDK and model identities must match the package manifests; an arbitrary SDK version
is not a supported replacement. See [SDK limitations](np101-sdk-driver-validation-report.md).

```sh
conda env create -f environment.yml
conda activate SpecFerry
```

Only OPT is enabled in the download script. Qwen commands require an existing checkpoint.
Generated packages and measurements belong under ignored `.cache/`, not in the source tree.
Offline NBG compilation additionally requires `bwrap` (Bubblewrap), enabled unprivileged user
namespaces and the vendor compiler rootfs. It does not expose the board device to the compiler.

## Build

Use Ninja and select one target per build directory. EP and SoC share model/operator code and link
different platform implementations; no platform-selection macros are needed. When migrating an
existing Make build, remove its build directory before configuring Ninja. Generated build files
are disposable; model packages and accepted evidence belong under `.cache/`.

For C++ completion in VS Code, install the recommended **clangd** extension and open the
repository root. Configuring `build/host`, `build/ep` or `build/soc` generates a compilation
database and selects it via `build/compile_commands.json`. To switch editor targets, rerun
`cmake -S . -B build/<target>` for an already configured target. For a custom build directory,
point clangd's `--compile-commands-dir` option at that directory.

### EP

```sh
cmake -G Ninja -S . -B build/ep -DSPECFERRY_TARGET=ep -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build/ep
```

SDK defaults are `/usr/inc` and `/usr/lib/ljmicro`. Override `LJMICRO_SDK_INCLUDE_DIR` and
`LJMICRO_SDK_LIBRARY_DIR` for a matching installation. Execution requires `/dev/galcore` access.

### SoC

Use the vendor RISC-V GCC V2.6.1 toolchain and a snapshot of the board SDK, compatible OpenSSL
headers and RISC-V `libcrypto.so.1.1`. Do not substitute x86 libraries. The board needs no internet
access. Replace these paths with your local toolchain and rootfs snapshot:

```sh
soc_toolchain=/absolute/path/to/NP101-riscv-gcc-linux-5.10.4-glibc-x86_64-V2.6.1
soc_root=/absolute/path/to/board-root
cmake -G Ninja -S . -B build/soc -DSPECFERRY_TARGET=soc \
  -DCMAKE_TOOLCHAIN_FILE="$PWD/cmake/toolchains/np101-riscv64.cmake" \
  -DNP101_TOOLCHAIN_ROOT="$soc_toolchain" -DCMAKE_FIND_ROOT_PATH="$soc_root" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DLJMICRO_SDK_INCLUDE_DIR="$soc_root/np101_driver/build/sdk/include" \
  -DLJMICRO_SDK_LIBRARY_DIR="$soc_root/np101_driver/build/sdk/drivers" \
  -DOPENSSL_INCLUDE_DIR="$soc_root/usr/include" \
  -DOPENSSL_CRYPTO_LIBRARY="$soc_root/usr/lib/libcrypto.so.1.1"
cmake --build build/soc
```

Both builds produce `specferry_opt_generate`, `specferry_opt_graph_generate` and
`specferry_qwen_generate`, plus the independent `specferry_supervise` companion, under
`build/<target>/bin`. Keep the supervisor beside the model executable when packaging for SoC.
CPU tests are enabled by `BUILD_TESTING`;
device checks additionally require `SPECFERRY_BUILD_DEVICE_TESTS=ON` and never run through CTest.
If ccache is installed, add `-DCMAKE_CXX_COMPILER_LAUNCHER=ccache` to either configure command.
Leave build parallelism to Ninja by default; do not add `--parallel` or `-j` unless an explicit
resource limit is needed.

## Prepare and run

Use new output directories. A weight deployment contains `weights.bin`, `weights.index` and its
manifest; an NBG package contains graphs and source/port/SDK contracts. They are different inputs.
See [exporters](../tests/README.md#exporters) to create them with the vendor converter.

Prepare a Qwen prompt and CPU reference without opening the NPU:

```sh
python tools/deploy/execute/np101/ep/qwen.py --model /absolute/path/to/qwen-weights \
  --checkpoint /absolute/path/to/qwen-checkpoint \
  --compiled-mixers /absolute/path/to/qwen-package --capacity 128 \
  --prompt 'Write a short invitation to dinner tomorrow.' --max-new-tokens 16 --repeats 1 \
  --output .cache/requests/qwen-dinner --prepare-only
```

The generated native request/reference directory is `.cache/requests/qwen-dinner/request`.
For SoC, package the cross-built binary with the weights, NBGs and request:

```sh
python tools/deploy/execute/np101/soc/cli.py prepare --model qwen \
  --deployment /absolute/path/to/qwen-weights --package /absolute/path/to/qwen-package \
  --request .cache/requests/qwen-dinner/request --sdk /absolute/path/to/board-sdk \
  --qwen-projections shared-fcl --qwen-kv-write-mode mapped \
  --output .cache/deploy/qwen
python tools/deploy/execute/np101/soc/cli.py deploy .cache/deploy/qwen --host np101
python tools/deploy/execute/np101/soc/cli.py run .cache/deploy/qwen --host np101 \
  --output .cache/runs/qwen-dinner --prepare-timeout 240 --timeout 300
```

For an unchanged deployment, repeat only `run` with a fresh output directory.
For up to three identical Qwen measurements, set `--repeats` when preparing the
request. Each generation resets its history and shares one model initialization
and one inference deadline. Use a single request for an initial performance check.

If a transfer may already be complete, `deploy --verify-only` checks the existing
board directory against the local manifest and rechecks all payloads and the SDK.
It refreshes the board receipt only on success, without uploading or launching a model.
Use the original `--remote` path if one was supplied. Preserve failed deployments
and use a fresh destination for changed bundles. Verification never clears a recovery gate.

`np101` is an SSH alias configured by the operator. The current SoC runner requires a root account
on the board: it uses `/root/specferry-soc`, `/dev/kmsg` and the driver's debugfs memory counters.
The host account also needs permission to run noninteractive, read-only `sudo -n journalctl`
for kernel checks; the runner does not grant permissions or configure sudo. Read the
[recovery guide](np101-recovery.md) and ensure the board's loaded driver, memory layout
and SDK match the bundle before running. The board still requires Python 3.9 standard-library
support for deployment and recovery policy; deadlines and child-process control run in C++. Commands do not
load/reset drivers or change board networking. Preparation and deployment do not open the NPU.
If SSH disconnects, collect the **same run** instead of starting another inference:

```sh
python tools/deploy/execute/np101/soc/cli.py collect .cache/deploy/qwen --output .cache/runs/qwen-dinner
```

### Save preparation inputs as JSON

To avoid repeating paths and Qwen options, `prepare` accepts an optional JSON file. It uses the
existing `model_family` and `request_options` vocabulary; it is an input recipe, not a replacement
for the generated, integrity-checked `bundle.json`. For example, save this as `prepare.json`:

```json
{
  "schema_version": 1,
  "model_family": "qwen3_5",
  "deployment": "qwen-weights",
  "package": "qwen-m8-package",
  "request": "qwen-request",
  "sdk": "board-sdk",
  "request_options": {
    "projections": "shared-fcl",
    "kv_write_mode": "mapped",
    "ffn_batch_tokens": 8,
    "decoder_layout": "fused-attention-norm",
    "state_commit": "ffn"
  }
}
```

```sh
python tools/deploy/execute/np101/soc/cli.py prepare \
  --config prepare.json --output .cache/deploy/qwen
```

Replace the paths with existing validated inputs. JSON paths are relative to the JSON file;
explicit CLI paths remain relative to the working directory. CLI values override file values;
omitted values keep the existing defaults. Both the file and resolved combination must be valid.
Unknown/duplicate keys, invalid types, unsupported combinations and a conflicting `--model` fail
before packaging. Keep `--output` explicit so each deployment uses a new directory.

For all 18 DeltaNet layers to prefill eight tokens at a time (M8), add
`"prefill_package": "qwen-delta-m8-package"` alongside the paths and
`"delta_batch_tokens": 8` inside the options above. The separate package must contain all 18
source-bound complete-M8 NBGs. Export them with the existing block tool using `--part mixer
--batch-tokens 8 --outer-product multiply --fuse-input-norm --joint-state-reads --all-layers`;
keep the original M1 mixer package for decode and tails. This explicitly selects the validated
SoC 1408 MiB const / 1024 MiB nonconst profile, with 768 MiB Linux and a 2048 MiB SYSTEM pool.
C128/C512 are supported; C512 also uses some VIRTUAL memory. It is not an EP profile or a general
memory-limit override. See [measured scope](np101-status.md#complete-block-qwen-prefill).

For resident M16 prefill, use a C128 request, the same fused M8 FFN options and
`"delta_batch_tokens": 16`. Point `prefill_package` at all 18 DeltaNet and six
attention graphs. To import an existing export containing `stream.json` and
`0.nb` through `23.nb`, run
`python -m tools.deploy.pack.qwen3_5.resident SOURCE M1_PACKAGE DEPLOYMENT OUTPUT`.
This profile requires 640 MiB Linux and a 2176 MiB SYSTEM pool, with limits of
1472 MiB const and 1024 MiB nonconst. See [validation scope](np101-status.md#resident-m16-integration).

To retain the original tokenwise DeltaNet fallback, omit `prefill_package` and leave
`delta_batch_tokens` absent or set it to `1`. Keep its existing M8 FFN package and options;
this restores the original graph composition and separate 1024 MiB budgets. Retain the old
bundle instead of overwriting it. No extra runtime CLI arguments are required.

OPT accepts `model_family: "opt"` with the same paths and optional `prefill_package`; its execution
options remain owned by the existing validated request, so `request_options` must be absent or empty.
`binary` is optional for both models. Config files cannot override SDK hashes, artifact dimensions,
driver parameters, deadlines or recovery gates. Existing commands and native request contracts
remain supported; no YAML dependency or native JSON parser was added.

SoC Qwen supports C64/C128; C512 has also passed bounded requests with the M8 FFN combination.
With a complete M8 or M16 FFN package and a C128/C512 request, preparation
may select `--qwen-ffn-batch 8 --qwen-decoder-layout fused-attention-norm
--qwen-state-commit ffn`. These options require shared FCL projections and mapped KV. The M1
fallback remains available; retired split/shared-projection Delta graphs are not formal options.

The Qwen request field `handwritten_ffn_layer` selects the layer built through SDK operators,
independently of its MatMul or fully connected implementation. It is `9` (zero-based) in the M1
fallback and `-1` when all FFNs use compiled batch graphs. New requests write
`handwritten-ffn-layer.txt`; the old `matmul-feed-forward-layer.txt`, metadata field
`matmul_feed_forward_layer`, and EP CLI flag `--matmul-feed-forward-layer` remain accepted.
Conflicting request files or metadata aliases are rejected.

OPT uses the same SoC workflow with `--model opt`, a compiled model package and an OPT request;
`--prefill-package` adds a source-bound M16 prefill package. Current OPT packaging pins a legacy
512 MiB Linux/2304 MiB NPU layout; Qwen defaults to 768 MiB Linux/2048 MiB NPU except for M16 prefill. **Do not deploy a bundle
onto a different layout.** Existing accepted bundles retain their original parameters.

For local EP generation, use `tools/deploy/execute/np101/ep/opt.py` or
`tools/deploy/execute/np101/ep/qwen.py` with their accepted package;
`--prepare-only` leaves execution disabled. EP baselines are frozen and documented in status.

