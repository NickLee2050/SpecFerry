# Single-card OPT-350M on RK1828

The RK3588 host runs the C++ generation loop. One RK1828 executes a fixed-capacity graph
with token and learned position embeddings, 24 decoder layers, the tied vocabulary projection
and greedy selection. The exporter supports fixed context capacities of 64, 128, 256 and 512 tokens. A graph
processes one, four, eight or sixteen rows per invocation. It uses the locked OPT checkpoint, FP16 weights and FP16 KV buffers.
LayerNorm and attention softmax follow the explicit cast boundaries in the source ONNX graph.
The RKNN compiler can fuse these operations. Public tensor types alone do not establish the
internal accumulator precision of a fused kernel.

The RK1828 OPT measurements are archived. The [performance comparison](rk1828-opt-comparison.md)
records the accepted NP101/RK1828 pairs and the separate C512 speed-only runs. To reproduce a
selected result, rebuild its model package from the pinned source and use the original prompt
IDs. The experiment directories on the board hold the measurement evidence.

## Prepare on x86_64

Use the SpecFerry Python 3.12 reference environment. The source is `facebook/opt-350m` at
revision `08ab08cc4b72ff5593870b5d527cf4230323703c`; the exporter checks the download
manifest and the SHA-256 of `pytorch_model.bin`. The [pinned downloader](../tools/deploy/export/download.py)
can restore the checkpoint and manifest together. Keep the
[RKNN3 Toolkit 1.2.0](https://github.com/airockchip/rknn3-toolkit/tree/v1.2.0)
wheel pinned in [the converter requirements](../requirements-rk1828-converter.txt) and its vendor
dependencies in a separate installation for conversion. The exporter needs
both the reference packages and the converter on its import path. Run from a new directory
as RKNN writes intermediate graphs and its compiler report in the working directory.

```sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
checkpoint="$PWD/.cache/models/facebook/opt-350m"
mkdir -p .cache/rk1828/rebuild
mkdir .cache/rk1828/rebuild/c256
(cd .cache/rk1828/rebuild/c256 && python -m tools.deploy.export.rk1828.opt "$checkpoint" \
  --capacity 256 --rows 16 --ffn conv1x1)
```

These are the selected full-model exporter arguments and request fixtures. Each export needs
its own empty directory. Fixture paths are relative to `.cache/rk1828/opt-parity/fixtures/`.

| Rebuild directory | `--capacity` | `--rows` | `--ffn` | Archived request file |
|---|---:|---:|---|---|
| `c64` | 64 | 8 | `conv1x1` | `ep64/requests.txt` |
| `c128` | 128 | 16 | `conv1x1` | `soc97/requests.txt` |
| `c256` | 256 | 16 | `conv1x1` | `soc256/requests.txt`; `soc128/requests.txt` for the 113-token prompts |
| `c512-short` | 512 | 16 | `conv1x1` | `short512/requests.txt` |
| `c512-long-prefill` | 512 | 8 | `gemm` | `soc512/requests.txt`, both requests in their recorded order |
| `c512-long-decode` | 512 | 1 | `gemm` | Second graph used by the same `soc512` run |

The model directory contains `model.rknn`, `model.weight` and a manifest with SHA-256
digests. Copy these three files into the corresponding rebuild directory on the board and
verify both payload digests at deployment. The archived `opt-parity/production-c256-manifest.json`
contains the historical C256 package identity.
Use one line of space-separated checkpoint token IDs per request. The example below uses
`requests.txt` copied from the board's `.cache/rk1828/opt-c256/reference/requests.txt`;
it contains the original 17-token NP101 C256 input. Copy the same file to the board runner's
working directory. Prepare an independent CPU reference in the SpecFerry environment:

```sh
python -m tools.validate.rk1828.opt prepare "$checkpoint" requests.txt 16 .cache/rk1828/reference
```

## Build and run on RK3588

Set `RKNN3_INCLUDE_DIR` to the SDK directory containing `rknn3_api.h` and `float16.h`.
CMake locates the installed ARM64 `librknn3_api.so`. Select the card by its PCIe address.
Supply a new output directory and keep its parent directory present.

```sh
cmake -G Ninja -S . -B build/rk1828 -DSPECFERRY_TARGET=rk1828 \
  -DRKNN3_INCLUDE_DIR="$RKNN3_INCLUDE_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build build/rk1828 --target specferry_rk1828_opt_generate
build/rk1828/bin/specferry_rk1828_opt_generate 0001:11:00.0 \
  .cache/rk1828/rebuild/c256 requests.txt 16 .cache/rk1828/result
```

Copy the result directory back to the reference environment and compare the generated IDs,
final logits, last-layer KV and unused cache slots. Compare timings only for validated
outputs. Generation time includes prompt processing and token readback. The decode rate
uses the intervals after the first token. Initialization and final snapshots are separate.

```sh
python -m tools.validate.rk1828.opt compare .cache/rk1828/reference .cache/rk1828/result
```

## Selecting a graph and running multiple requests

The capacity includes consumed prompt and decode tokens. With a full prompt the graph can
still predict one output. The C256 board acceptance covers 256 inputs producing one output
and rejection of 257 inputs. Pass the same `--capacity` to reference preparation and
comparison when using a capacity other than 256.

M denotes the number of rows processed by one graph invocation. For M greater than one,
the runtime buffers a partial input block and replays it as tokens arrive. The attention
mask excludes unused rows. A validity mask zeros their KV entries. Complete blocks swap
device buffers. Choosing the last valid query through padding allows the model to compute
a single vocabulary projection. The pointwise FFN option expresses the two feed-forward
projections as standard ONNX 1×1 convolutions with the same checkpoint weights.

Append `reset` to process independent lines in a single process or `reuse` to reuse a
matching prefix. Each line gets a numbered output directory. Without either argument,
the original single-line interface writes the result directly into the output directory.
The three-turn prefix-reuse replay has a final numerical discrepancy.

For the validated C512 long request, export a C512 M8 Gemm graph and a C512 M1 Gemm graph
from the same pinned checkpoint. In reset mode the final argument selects the M1 decode
graph. After the first prediction the runner copies the live prefix of all 48 KV tensors
to host memory, releases the prefill model, loads the decode model and restores the cache.
The first decode interval includes both the transfer and the model reload. Returning to the
prefill model for a new request is reported in that request's state-preparation time.

```sh
build/rk1828/bin/specferry_rk1828_opt_generate 0001:11:00.0 \
  .cache/rk1828/rebuild/c512-long-prefill .cache/rk1828/opt-parity/fixtures/soc512/requests.txt \
  16 .cache/rk1828/long-result reset .cache/rk1828/rebuild/c512-long-decode
```

The [OPT comparison](rk1828-opt-comparison.md) lists the selected graphs and validated
request scopes. To rebuild the original control, use `--capacity 256 --rows 1 --ffn gemm`
and the single line in `.cache/rk1828/opt-c256/reference/requests.txt`.

## Original C256 M1 board configuration

On 2026-11-25, RKNN3 1.2.0 ran the original NP101 C256 request on a single RK1828
using its eight cores. The device exposes FP16 KV and logits, an FP32 attention-mask port
and INT32 token IDs. The single-core full model failed during initialization. The eight-core
build distributes the weights across the card. Keep the unused Gemm beta coefficient at one
when exporting two-input projections. Toolkit 1.2.0 folds a following bias into Gemm;
the zero-coefficient export reproduced the bias-free first-layer K and V on hardware.

For 17 prompt tokens and 16 generated tokens, three independent runs matched all 16 reference
IDs. The final 50,272 logits and both last-layer KV tensors (32,768 consumed elements each)
passed the original device tolerances. Unused KV slots read back as zero. The three final
snapshots were byte-identical. The post-prefill snapshot also passed. Median first-token time
was 0.571 s, generation time 1.084 s, actual output 14.77 tok/s and post-first-token
decode 29.13 tok/s over 15 intervals. Model initialization is outside these timings.

A separate C256 run with 128 input tokens generated all 64 expected tokens and passed
the final logit and KV checks. This single request recorded a first-token time of 4.236 s,
generation time of 6.341 s, 10.09 tok/s actual output and 29.93 tok/s over 63 subsequent
intervals. The original prompt, reference, generation record and validation are in
`.cache/rk1828/opt-c256/long-128-64-dsfdNf1w/`.

An additional teacher-forced comparison inspected the complete vocabulary at all 16 prediction
steps. Eleven of 804,352 scores exceeded `atol=0.08, rtol=0.02` against the pinned CPU
full-prefix reference, at steps 2, 3 and 13. The first and final steps passed. Expanding softmax
in the source graph still produced fused attention in the compiler. A left-aligned additive
KV update reproduced the same outlier counts. Running two groups of 12 layers on separate
single cores increased the count to 36. The eight-core graph is the verified deployment for
the original acceptance scope. Per-step logit equivalence and the internal precision of all
fused arithmetic remain open.
