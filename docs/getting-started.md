# NP101 构建与运行

EP 由 x86 主机经 PCIe 控制，SoC 在 RISC-V 板上执行。从仓库根目录开始，先备好 [CLI](specferry.md#构建与试用) 和 [Python 环境](../README.md#np101)。RK1828 另见[板端构建](rk1828/deployment/qwen4.md#board-build)和[离线编译](rk1828/deployment/inference-roadmap.md#offline-compilation-on-fpga03)。

## 依赖与术语

需要 Python 3.12、CMake 3.18+、Ninja、C++17 和 OpenSSL 开发文件。厂商 SDK、驱动、编译器根文件系统（rootfs）、权重和编译图另备，身份须匹配清单。详见 [SDK 限制](np101-sdk-driver-validation-report.md)。

| 术语 | 含义 |
|---|---|
| 检查点 | 原始权重与配置，导出部署含 `weights.bin`、`weights.index` 及清单 |
| NBG | 离线编译的网络二进制图，单独打包，绑定来源权重、公开端口及 SDK 身份 |
| Prefill / Decode | 处理已知输入 / 逐个生成后续 token，Attention 复用键值缓存（KV） |
| FFN / FCL | 解码层的前馈网络 / SDK 中用于投影的全连接层 |
| C128 / M8 | 容量 128 个位置 / 每次调图 8 行，均可与实际输入长度不同 |

原下载脚本只启用 OPT，Qwen 需已有检查点。离线 NBG 转换用 Bubblewrap（`bwrap`）、普通用户命名空间及厂商编译器 rootfs，不访问板卡设备。见[导出器](../tests/README.md#导出器)。

## 构建

核对[目标配置](specferry.md#构建环境及离线测试)并预览，未满足的依赖会列出，不打开设备。

```sh
specferry compile program --name runtime --target np101-ep,np101-soc --dry-run
```

VS Code 的 clangd 通过 `.clangd` 读取 `build/intermediate/compile_commands.json`，重新配置相应的 Release 目录可切换编译数据库。Debug 或自选目录可用 `--compile-commands-dir` 指定。

CLI 默认将程序写入 `build/runtime/<target>/default/release/`。`--debug` 写入相邻的 `debug/`，打包工具仍默认取 Release。提交前用 `specferry manage queues` 查排队任务。以下示例说明如何直接配置相同的[构建目录](workspace.md#构建目录)。

### EP

EP 的模型执行器和监护程序共用 `build/runtime/np101-ep/default/release/`。
准备离线对照时，若要固定程序版本，须一同保存 `specferry_supervise`。设备检查需[显式启用](../tests/README.md#显式设备检查)。

```sh
cmake -G Ninja -S . -B build/intermediate/cmake/np101-ep/default/release -DSPECFERRY_TARGET=ep -DCMAKE_BUILD_TYPE=Release
cmake --build build/intermediate/cmake/np101-ep/default/release
```

SDK 默认 `/usr/inc` 和 `/usr/lib/ljmicro`，用 `LJMICRO_SDK_INCLUDE_DIR`、`LJMICRO_SDK_LIBRARY_DIR` 指向匹配安装。执行需访问 `/dev/galcore`。

### SoC

检查部署参数可直接用 `python3 tools/deploy/execute/np101/soc/cli.py deploy --help`。
部署命令不加载模型参考库。正式准备和数值验证仍使用项目环境，Qwen 不依赖 OPT 的参考实现。

使用厂商 RISC-V GCC V2.6.1、板端 SDK 快照、兼容的 OpenSSL 头和 RISC-V `libcrypto.so.1.1`。若 OpenSSL 在编译器 sysroot 外，须显式指定目标文件。替换下列两条路径。

```sh
soc_toolchain=/absolute/path/to/NP101-riscv-gcc-linux-5.10.4-glibc-x86_64-V2.6.1
soc_root=/absolute/path/to/board-root
cmake -G Ninja -S . -B build/intermediate/cmake/np101-soc/default/release -DSPECFERRY_TARGET=soc \
  -DCMAKE_TOOLCHAIN_FILE="$PWD/cmake/toolchains/np101-riscv64.cmake" \
  -DNP101_TOOLCHAIN_ROOT="$soc_toolchain" -DCMAKE_FIND_ROOT_PATH="$soc_root" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DLJMICRO_SDK_INCLUDE_DIR="$soc_root/np101_driver/build/sdk/include" \
  -DLJMICRO_SDK_LIBRARY_DIR="$soc_root/np101_driver/build/sdk/drivers" \
  -DOPENSSL_INCLUDE_DIR="$soc_root/usr/include" \
  -DOPENSSL_CRYPTO_LIBRARY="$soc_root/usr/lib/libcrypto.so.1.1"
cmake --build build/intermediate/cmake/np101-soc/default/release
```

两种构建均产出 `specferry_opt_generate`、`specferry_opt_graph_generate`、`specferry_qwen_generate`、`specferry_supervise`。监护与模型程序放在一起。SoC 默认从 `build/runtime/np101-soc/default/release/` 打包。另见[测试构建选项](../tests/README.md)。

## 准备与运行

CLI 可查 NP101 记录，未接入实时板测。以下受监护的 Python 命令须使用新输出目录。先离线准备 Qwen 输入与 CPU 参考。显式选 `combined`，EP 默认 `per-layer` 无法通过 SoC 请求校验。

```sh
python tools/deploy/execute/np101/ep/qwen.py --model /absolute/path/to/qwen-weights \
  --checkpoint /absolute/path/to/qwen-checkpoint \
  --compiled-mixers /absolute/path/to/qwen-package --capacity 128 --state-commit combined \
  --prompt 'Write a short invitation to dinner tomorrow.' --max-new-tokens 16 --repeats 1 \
  --output .cache/requests/qwen-dinner --prepare-only
```

SoC 打包交叉编译程序、权重、M1 NBG 及请求。

```sh
python tools/deploy/execute/np101/soc/cli.py prepare --model qwen \
  --deployment /absolute/path/to/qwen-weights --package /absolute/path/to/qwen-package \
  --request .cache/requests/qwen-dinner/request --sdk /absolute/path/to/board-sdk \
  --qwen-projections shared-fcl --qwen-kv-write-mode mapped \
  --output .cache/deploy/qwen
```

部署前先读[恢复指南](np101-recovery.md)，核对停机标记、已加载驱动、SDK 和[内存布局](np101-status.md#soc-deployment-and-memory)。部署及安全检查通过后才能运行。

```sh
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

分查性能和健康。仅含 `measured.*.json` 的目录缺少第二条所需 `board/result.json` 等健康记录。查询不能作为再次启动的授权。

```sh
specferry analyze performance --target np101-soc --location .cache/runs/qwen-dinner
specferry manage env --target np101-soc --location .cache/runs/qwen-dinner --show
```

### 用 JSON 保存准备参数

以下用 24 个 M8 FFN 和 M1 DeltaNet。调整路径并保存为 `prepare.json`，生成的 `bundle.json` 不可修改。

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
  --config prepare.json --output .cache/deploy/qwen-ffn-m8
```

文件路径相对 JSON，显式参数相对工作目录，优先级为命令行、文件、默认值。文件和合并结果都须通过校验。未知或重复键、错类型及模型名冲突均在打包前拒绝。`binary` 可选程序，不能覆盖 SDK 检查、图维度、驱动参数、时限或恢复要求。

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

