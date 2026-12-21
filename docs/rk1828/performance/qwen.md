# Qwen3.5-0.8B on RK1828

> **摘要**　复现Qwen3.5-0.8B时，先确定使用分段图还是原厂Session，再匹配权重精度、缓存和上下文容量。旧实验中的临时路径用于追溯原件。

For the latest W6A16 comparisons see [Prefill and Decode measurements](qwen35-performance.md).
The [rebuild guide](#rebuilding-the-board-models) identifies the x86 inputs and
board evidence for the benchmarks below.

The first-layer DeltaNet mixer runs on one RK1828 core with RKNN3 1.2.0. The source
checkpoint revision is `2fc06364715b967f1860aea9cf38778875588b17`. The comparison uses
the exact M1 and M8 ONNX sources behind the archived NP101 SoC first-layer test.
The [adapter](../../../tools/deploy/export/rk1828/qwen_delta.py) replaces the convolution
history slice with an equivalent one-hot column selection. RKNN3 repeatedly rewrote the
original slice into a gather and back. The adapted history shift retains all three live columns.

| First-layer workload | Calls per device | NP101 SoC mean (ms) | RK1828 mean (ms) | RK recurrent state vs fixed-input CPU reference |
|---|---:|---:|---:|---|
| M1 continuation after two M8 blocks | 6 | 21.35 | 4.13 | 115,381 of 262,144 elements outside fixed-input tolerance |
| M8 original, two distinct blocks | 12 | 109.45 | 10.39 | 761 and 1,550 elements outside fixed-input tolerance |
| M8 with NP101 scaled FP16 joint read | 12 | 73.06 | 10.44 | 761 and 1,550 elements outside fixed-input tolerance |

The intervals include NPU graph execution. Both devices exclude explicit input/output transfers
and setup. RK used the archived hidden inputs and the NP101 control's preceding state, so both
devices received the same data for each block and the following token. These are mixer timings.
Full-model generation also needs the other 23 layers, feed-forward networks, embeddings,
final normalization, head and token selection.

The original and scaled M8 runs passed the looser pipeline state tolerance on the two fixed
inputs. The M1 continuation exceeded even that tolerance on 1,252 elements, with a maximum
absolute difference of 0.558. The SDK exposed FP32 recurrent ports, while its model report
assigned `float16` to the incoming state's `qtype`. Every finite observed recurrent output
on the matched cases was exactly representable in FP16. Those findings establish precision
loss on this path. Its contribution to the larger M1 discrepancies remains unresolved.
RKNN3 rejected `float_dtype='float32'` during configuration and the RK1828 backend rejected
`tfloat32` during model build. Full-generation throughput under the NP101 FP32 recurrence
contract remains unmeasured.

Board evidence is under `.cache/rk1828/qwen3.5-0.8b/board-trial-vkBtNur1/`. The entry
`comparison.json` references the three matched runs. The original NP101 timings and numerical
checks are in `np101-layer.json`. RK compiler types, raw input/output tensors and per-collection
times are retained. The second card passed the original OPT 17-to-16 control before the Qwen
runs. The first card's authorized OPT control reached its 50 s deadline without producing a
generation record. No new kernel entry was observed during that check.

## Full generation with FP16 recurrent arithmetic

The second RK1828 completed unquantized greedy generation at context capacity 128. The
runtime processes one input token at a time. Six serial groups of four layers cover all
24 decoders, including attention, recurrent updates and feed-forward networks. Embedding,
final normalization, the full output projection and greedy selection also run on the NPU.
The head streams all 248,320 FP16 weight rows in 32 tiles per prediction (485 MiB).
This keeps the diagnostic's constant payload bound at 1,028,608,512 bytes. The RKNN3
input/output bindings occupy another 59,365,120 bytes.

| Device and request | Input / actual output tokens | Runs | Mean prefill (s) | Mean first token (s) | Mean generation (s) | Output tokens/s | Post-first tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| RK1828, dinner invitation | 96 / 16 | 2 | 10.50 | 14.08 | 69.31 | 0.231 | 0.272 |
| NP101 SoC, archived complete-M8 control, same dinner request | 96 / 16 | 1 | 38.74 | 39.08 | 55.68 | 0.287 | 0.904 |
| RK1828, capital of China | 23 / 4 | 2 | 2.52 | 6.10 | 17.14 | 0.233 | 0.272 |
| RK1828, direct dinner text to Sam | 40 / 42 | 1 | 4.36 | 7.94 | 158.68 | 0.265 | 0.272 |

Generation timing starts after model loading and state reset. It includes prompt processing,
full-vocabulary scoring, transfers and selection. Rates pool the measured runs. Post-first
rates use 15 intervals for the capped dinner invitation, three for the capital and 41 for
the direct text to Sam. The 16-token dinner control stopped mid-sentence. The other requests
reached the configured EOS. Each repeated request produced identical tokens and byte-identical
final snapshots. All 16 dinner control tokens matched the NP101 run. All three requests
matched independent sequential deployment-FP16 CPU greedy generation through the last emitted
token. The complete text to Sam included the time, homemade pasta and dietary question. Both
RK and CPU produced 32 whitespace-separated words against a requested maximum of 25.

The following comparisons use the final processed prefix and the repository's frozen
pipeline tolerances. All four CPU dinner state snapshots were byte-identical to the archived
NP101 reference inputs for numerical validation. Only the valid cache positions were compared.

| Request and tensor | Elements outside tolerance / checked | Maximum absolute error | RK value | CPU value | Allowed error at that element |
|---|---:|---:|---:|---:|---:|
| Dinner, final recurrent layer (22) | 4 / 262,144 | 0.021037 | 2.125000 | 2.103963 | 0.010104 |
| Dinner, full vocabulary logits | 1 / 248,320 | 0.093750 | −0.764160 | −0.670410 | 0.093408 |
| Capital, final recurrent layer (22) | 2 / 262,144 | 0.011933 | 1.245117 | 1.233185 | 0.009233 |
| Capital, full vocabulary logits | 2,134 / 248,320 | 0.197266 | 2.699219 | 2.896484 | 0.137930 |
| Text to Sam, final recurrent layer (22) | 5 / 262,144 | 0.024411 | 2.349609 | 2.325198 | 0.010325 |
| Text to Sam, full vocabulary logits | 1,228 / 248,320 | 0.195312 | −1.320312 | −1.515625 | 0.110313 |

The final decoder hidden state and its valid attention keys and values passed on all three
requests. For the capital request, the winning EOS score exceeded the runner-up by 9.40625
on RK and 9.375 on CPU. Matching greedy tokens on these examples leaves the recurrent
precision and logit failures open. The earlier fixed-input M1 mixer test exercised a
different prefix and layer. Its largest absolute state error was 0.557907 at flat index
154,594 (RK −0.219360, CPU −0.777268, pipeline allowance 0.008777).

The raw evidence directory is
`.cache/rk1828/qwen3.5-0.8b/generation-y4Mct79R/`. Its `comparison.json` contains
the verbatim prompts and answers, individual board timings, greedy token IDs, worst-error
coordinates and bounds. The same directory holds the model exporter, board runner,
graph digests, board snapshots and independent CPU references.

## Where generation time goes

The C128 dinner request has the same 96 input IDs and 16 greedy output IDs on RK1828 and
NP101 SoC. The RK1828 ran it three times with resident graphs and a state reset between
requests. In-memory timers were off/on/off. Generation took 69.256, 69.317 and 69.231 s.
The instrumented run was 0.106% above the off-run mean. All five final RK snapshots matched
the earlier uninstrumented generation byte for byte. The NP101 breakdown below comes from
the archived [two-layer M8 attribution](../../np101-status.md#current-bottlenecks-and-candidate-results).
The later complete-M8 control measured 39.076 s to the first token and 0.904 token/s after
the first token. Its component timings are not used here.

| Normal generation, SDK and explicit IO included | RK1828 M1 | NP101 two-layer M8 |
|---|---:|---:|
| Time to first token | 14.075 s | 66.465 s |
| All decoder groups through the first token | 10.123 s | 65.189 s |
| Mean subsequent token interval (15 intervals) | 3.683 s | 1.123 s |
| Decoder groups per subsequent token, including their IO | 0.107 s | 0.782 s |
| Output head per subsequent token | 3.515 s | 0.321 s |

RK head time includes the tiled full-vocabulary projection, final normalization and explicit
IO. RK greedy selection adds 0.056 s. NP101 used its shared resident head and separately
accounted for final normalization (0.010 s). Within the NP101 decode interval, DeltaNet took
35.76%, the head 28.56%, and the FFN plus state commit 22.32%.

| RK decode component | Mean per subsequent token | Share of interval |
|---|---:|---:|
| Read 32 weight tiles into host-side SDK input memory | 0.518 s | 14.1% |
| Synchronize those tiles to the device | 1.792 s | 48.7% |
| Run the 32 output graphs | 1.174 s | 31.9% |
| Read back logits | 0.031 s | 0.8% |
| Select and read the token | 0.056 s | 1.5% |
| Embedding and all 24 decoders with their IO | 0.111 s | 3.0% |

The host read and to-device sync jointly consumed 62.7% of decode. The 485 MiB payload
divided by the public sync-call time gives 270.6 MiB/s on the second card (negotiated PCIe
5.0 GT/s ×1). This is effective SDK payload throughput. It includes sync overhead. The host
read measures copying file contents into the mapped buffer and includes page-cache effects.

### RKNN3 operator profile

RKNN3 1.2.0 `rknn3_profile_ops` at log level 2 replayed all 32 distinct weight tiles with
the actual hidden vector from the final prediction. The profiling and ordinary compiles
have identical ONNX source hashes. The following figures sum the single output core's
operator times over one full vocabulary pass. Ordinary generation measures the 32 graph
calls at 1.174 s per decode step, including SDK overhead.

| Output operation | Time over 32 tiles | Share of profiled device time |
|---|---:|---:|
| Weight transpose (`weight_tp`) | 739.607 ms | 64.71% |
| Weight reshape (`weight_rs`) | 328.648 ms | 28.76% |
| Vocabulary matrix multiplication (`exMatMul`) | 73.919 ms | 6.47% |
| Normalization, IO operators and other reshapes | 0.728 ms | 0.06% |
| Total | 1,142.902 ms | 100% |

Reusing the profiling context across changing weight tiles left 13,337 logits different
from ordinary generation in the first diagnostic. Each differing value matched the previous
tile at the same offset. An explicit host copy after synchronization also showed stale
values. Ordinary `rknn3_run` on the profiling artifact reproduced every logit. Creating a
fresh profiling context per tile reproduced all 248,320 logits byte for byte. The table
uses this verified replay and excludes context creation. A second diagnostic replayed the
first four decoders on their final-step inputs twice, reproducing all nine outputs byte
for byte. Its two cores have separate operator clocks.

The first output-head optimization to test is avoiding repeated weight upload and device
layout conversion while retaining the 1 GiB constant cap. A prepacked weight layout needs
an operator-profile check to confirm the compiler actually removes both transformations.
The full 96-to-16 request supplies the throughput and numerical checks for a changed graph.
Raw timings, control runs, profiler tables and output checks are in
`.cache/rk1828/qwen3.5-0.8b/profile-oGErDRXg/` (`comparison.json` and
`operator-summary.json`).

## Dual-card FP16 vocabulary

The decoder card holds the original six four-layer C128 graphs and embedding graph. The
second card holds the fixed tied vocabulary matrix, final normalization, full-vocabulary
projection and greedy selection in one eight-core graph. At each prediction the decoder
host buffer supplies 1,024 FP16 values (2 KiB) to the head, which returns a 32-bit ID.
The runner retrieves full logits once for the final snapshot after generation. The baseline
embedding still reads 128 rows from the tied table per consumed input token.

To rebuild the head on the x86 converter, use the original streamed head ONNX and the
matching deployment's FP16 embedding table. The converter preserves the source final
normalization and emits the RKNN model, weights and SHA-256 digests in a new directory.

```sh
python -m tools.deploy.export.rk1828.qwen_head HEAD_ONNX EMBEDDING_BIN NEW_HEAD_DIR
```

On the RK3588 host, configure the RKNN3 build with `-DSPECFERRY_TARGET=rk1828`.
The following example uses the board-tested decoder, vocabulary and original dinner prompt.
Run from the repository root with a fresh result directory.

```sh
cmake --build build/rk1828 --target specferry_rk1828_qwen_generate
decoder=.cache/rk1828/qwen3.5-0.8b/generation-y4Mct79R
experiment=.cache/rk1828/qwen3.5-0.8b/dual-head-A1pHa9Wv
build/rk1828/bin/specferry_rk1828_qwen_generate \
  0001:11:00.0 "$decoder" 0002:21:00.0 "$experiment/fixed-full" \
  "$decoder/dinner.ids" 16 "$experiment/dinner-replay"
```

The two-card configuration has an explicit aggregate 2 GiB constant limit and a separate
1 GiB mutable limit. Hardware and SDK internal workspaces are outside the application
payload accounting. The hot-path comparison uses two off runs around one instrumented run.
The three dynamic configurations use eight head contexts that each cover four vocabulary
tiles. Each context receives the hidden vector once per prediction. The fixed graph uses
one context and returns the selected ID directly. The timed boundary includes the last
decoder group's host read and the upload(s) to the head card at each prediction.

The isolated head test replayed 16 consecutive hidden vectors from the same dinner
generation on card 2. Each ordinary execution produced the same 7,760 FP16 scores per
step as the original streamed tile (124,160 scores per variant).

| One tile, complete SDK operation | Mean time per hidden vector | Timed weight uploads |
|---|---:|---:|
| Original layout, streamed | 113.53 ms | 16 |
| Original layout, resident | 37.72 ms | 0 |
| Offline transpose, streamed | 102.87 ms | 16 |
| Offline transpose, resident | 25.59 ms | 0 |
| Compiled fixed projection | 2.76 ms | 0 |

The single-core profiler showed that transposing the weight offline removed `weight_tp`.
The remaining `weight_rs` took 21.42 ms on the verified first invocation. The fixed tile
eliminated both operations. These comparisons use the fresh-context profiler invocation
that reproduced the numerical control. The second profiler invocation with a different
hidden vector showed stale values in all three layouts. Ordinary execution passed for every
hidden vector.

| Two-card C128 dinner, 96 in / 16 out | Head weights uploaded per prediction | TTFT (s) | Generation (s) | Post-first interval (s) | Actual output tokens/s | Post-first tokens/s | Decoder-to-head boundary (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Streamed tiles, original layout | 485 MiB | 13.951 | 68.718 | 3.651 | 0.233 | 0.274 | 4.40 |
| Resident tiles, original layout | 0 | 11.666 | 32.129 | 1.364 | 0.498 | 0.733 | 4.85 |
| Resident tiles, offline transpose | 0 | 11.226 | 25.902 | 0.978 | 0.618 | 1.022 | 4.07 |
| Fixed vocabulary and greedy selection on eight cores | 0 | 10.381 | 12.092 | 0.114 | 1.323 | 8.768 | 1.12 |

Keeping the original layout and skipping repeated weight upload saved 2.287 s per
post-first interval. Pretransposing the resident dynamic tiles saved another 0.386 s.
The fixed projection plus in-graph selection saved a further 0.864 s. The last comparison
also changes the number of graph dispatches, use of the eight cores and logit readback.
The boundary column is from the traced run. It includes SDK synchronization and excludes
token readback. Across the four configurations, traced wall time differed from the off-run
mean by −0.195%, +0.029%, +0.056% and +0.561%, respectively.

All twelve full generations matched the original dinner output IDs and four final state
snapshots. The resident dynamic configurations reproduced all 3,973,120 streamed logits
byte for byte. For the fixed graph, replay of the actual 16 hidden vectors changed
1,602,079 scores, with a maximum absolute difference of 0.015625 and zero differences
outside the frozen FP16 pipeline tolerance relative to the streamed head. Every greedy
ID matched. The earlier recurrent-state precision issue is still open. The largest
estimated application constant payload was 1,920.662 MiB for resident dynamic tiles;
the selected fixed graph required 1,436.208 MiB. Full graph initialization and first
weight upload are outside all generation rates.

A fresh-context profile of the final eight-core graph returned all final logits byte for
byte. It showed eight output matrix multiplications (2.484–2.487 ms per core), collective
communication, normalization and greedy selection. The streamed weight transpose and
reshape were absent. The release CLI reproduced the dinner IDs and decoded at 8.787
tokens/s; the capital question returned Beijing and EOS, with 2.531 s to the first token
and 2.878 s total. Against the independent CPU reference, the final dinner logits had one
outlier (maximum absolute error 0.09375); the capital request had 2,125 (maximum 0.197266). The output-head change does not establish FP32 state equivalence.
The public exporter reproduced both compiled payload digests. The evidence directory
`.cache/rk1828/qwen3.5-0.8b/dual-head-A1pHa9Wv/` contains the per-step reference scores,
per-configuration runs and profiler logs indexed by `comparison.json`.

## Single-card full placement

One RK1828 at `0001:11:00.0` held all six decoder groups, the full eight-core output head
and the entire FP16 input embedding simultaneously at C128. Their compiled weight files
occupy 950.14, 485.57 and 485.00 MiB respectively (1.876 GiB total). This counts the two
compiled layouts of the tied vocabulary matrix and excludes SDK workspaces. The resident
embedding is eight fixed Gather graphs, one per core and per contiguous 31,040-row shard.
For each consumed token the host selects the shard, sends its local row index and reads
the 2 KiB embedding. All model weights load during preparation. Hidden vectors still pass
through the host between the decoder groups and the head, including on a single card.

Convert the embedding on x86 using the same table as the head. On the board, supply the same
PCIe device for both endpoints. The optional final argument selects the directory of the
resident embedding graphs. Omitting it uses the existing 128-row streamed embedding.
The 2 GiB application constant budget applies to this fixed-head experiment on one or two
cards. The other model configurations retain their existing budgets.

```sh
python -m tools.deploy.export.rk1828.qwen_embedding EMBEDDING_BIN NEW_EMBEDDING_DIR
```

```sh
decoder=.cache/rk1828/qwen3.5-0.8b/generation-y4Mct79R
head=.cache/rk1828/qwen3.5-0.8b/dual-head-A1pHa9Wv/fixed-full
embedding=.cache/rk1828/qwen3.5-0.8b/single-resident-aU5RwWAf
build/rk1828/bin/specferry_rk1828_qwen_generate \
  0001:11:00.0 "$decoder" 0001:11:00.0 "$head" "$decoder/dinner.ids" 16 \
  "$embedding/dinner-replay" "$embedding"
```

The dinner request consumed 96 prompt tokens and generated 16 greedy tokens at C128.
Times are means across runs and exclude preparation. Output rates use all 16 tokens
per run. Decode rates use the 15 intervals after the first token, pooled across runs.

| Cards | Input embedding | Runs | First token (s) | Total (s) | Output (tokens/s) | Decode (tokens/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| One | Fully resident | 3 | 11.451 | 13.338 | 1.200 | 7.950 |
| Two | Fully resident | 3 | 11.369 | 13.247 | 1.208 | 7.985 |
| One | Streamed 128-row tiles | 2 | 10.407 | 12.119 | 1.320 | 8.763 |
| Two | Streamed 128-row tiles, previous controls | 2 | 10.381 | 12.092 | 1.323 | 8.768 |

The six fully resident runs interleaved one- and two-card placements. Their individual
decode rates overlapped. Every run reproduced the 16 output IDs and all five final
snapshots of the fixed-head control byte for byte. On one card the resident input table
reduced decode throughput by 9.3% relative to the streamed input table. A separate replay
of the 111 consumed IDs measured 10.94 ms per complete lookup with resident Gather shards
and 3.56 ms with streamed tiles over two passes each. These timings include host dispatch,
synchronization and readback. The evidence is in
`.cache/rk1828/qwen3.5-0.8b/single-resident-aU5RwWAf/comparison.json`.

## Community dynamic FP8 checkpoint

The RKNN3 1.2.0 converter for RK1828 could not compile the dynamic FP8 projection in
`axteam/Qwen3.5-0.8B-FP8-dynamic` (revision `978139a28336f0b3240e15a38b37bb43dc311954`).
The test used the actual layer 10 MLP gate weights (3,584 by 1,024, E4M3 with one
BF16 scale per output channel) and a single token with a runtime activation scale.
Before conversion, ONNX Runtime executed the quantize/dequantize graph with a maximum
absolute difference of 0.00000763 against an independent NumPy calculation on one seeded
input. RKNN3 required a constant activation scale. Moving the dynamic scale outside the
quantizer produced a UINT8/FP8 type conflict in the converter. The explicit FP8 Cast
graph failed during constant folding. Declaring the quantizer output type explicitly
requires ONNX opset 21, above this importer's limit of 19.

The same projection compiled after expanding the weights to FP16. The tool also rejected
FP8 as a global quantization or floating-point dtype for this target. These results apply
to the tested conversion paths. No native FP8 model was available for board timing.
The manifest, CPU check and compiler diagnostics are in
`.cache/rk1828/qwen3.5-0.8b/community-fp8-BoZbrcPb/`.

## Community MXFP8 group-32 text model

The checkpoint `nightmedia/Qwen3.5-0.8B-mxfp8-mlx` at revision
`a414d6e177da759f4aadd3e153c6615f2ffc57bc` contains 187 packed text weight matrices,
including the tied token embedding and vocabulary projection. Each group of 32 E4M3
values shares an E8M0 scale. The activation path can keep its existing precision.
The RKNN3 1.2.0 importer rejected E4M3 DequantizeLinear with a constant scale and an
explicit FP8 zero point for the layer 10 MLP gate projection. Expressing the operation
as a Cast and multiplication also failed in constant folding.

The alternative deployment expands the downloaded weights offline and compiles the
existing C128 floating-point text graphs. It uses all 320 language tensors, reverses
the MLX depthwise convolution layout and adapts the stored effective normalization
scales to the graph's weight-plus-one convention. The input vocabulary and both
benchmark prompt ID sequences match the original checkpoint. The CPU reference uses
the same reconstructed weights in the Transformers text model. This deployment covers
text generation and excludes the vision encoder.

An independent E4M3 and E8M0 decoder compared each restored matrix element to the
FP16 deployment bank. Of 751,894,528 quantized weights, 427 acquired additional rounding
error during expansion, with maximum absolute error 2.98023224e-8. This check measures
expansion of the published weights and excludes the original quantization error.
The fully resident deployment occupies 1.876 GiB of compiled weight payload, including
the two layouts of the tied vocabulary matrix. The following command runs the capital
question on one card and writes the result to a new directory.

```sh
model=.cache/rk1828/qwen3.5-0.8b/community-mxfp8-tmJFJYCg
card=0001:11:00.0
build/rk1828/bin/specferry_rk1828_qwen_generate \
  "$card" "$model" "$card" "$model/fixed-full" "$model/city.ids" 32 \
  "$model/city-replay" "$model/resident"
```

The single-card dinner request used 96 input tokens and generated 16 tokens at C128.
Each configuration ran twice. Mean times exclude loading and reset. Rates pool all 16
outputs or the 15 intervals following the first token across both repetitions.

| Source and embedding placement | First token (s) | Total (s) | Output (tokens/s) | Decode (tokens/s) |
| --- | ---: | ---: | ---: | ---: |
| Original FP16, fully resident | 11.448 | 13.345 | 1.199 | 7.906 |
| Expanded community weights, fully resident | 11.407 | 13.309 | 1.202 | 7.886 |
| Original FP16, streamed embedding | 10.513 | 12.263 | 1.305 | 8.570 |
| Expanded community weights, streamed embedding | 10.541 | 12.272 | 1.304 | 8.666 |

Both community-model placements and repetitions reproduced identical dinner tokens and
final snapshots. The board matched the CPU reference for all 16 dinner tokens and all
four capital tokens including EOS. The dinner output diverged from the original model
on token 11. Final hidden and valid KV tensors passed the existing pipeline tolerances.
The dinner and capital logits had 10 and 1,763 outliers (maximum absolute errors
0.1015625 and 0.193359375). Recurrent state had four and one, respectively
(maximum absolute errors 0.0275874 and 0.0141819). These measurements cover
FP16 deployment of the expanded weights. The per-run evidence, source manifest,
verified deployment hashes and summaries are in the experiment directory above.

## Group-32 integer weights on one RK1828

RKNN3 1.2.0 compiled the same SpecFerry C128 text graphs with normal asymmetric
weight quantization at 4, 6 and 8 bits per weight. Each group of 32 weights along the
input dimension has its own quantization parameters. The six two-core decoder groups
and the eight-core vocabulary projection use the selected weight format for eligible
operators. Each run uses the original FP16 input embedding table and the same state
bindings and greedy selector as the FP16 control. All 21 new model and weight pairs
passed SHA-256 checks on deployment to the board.

On card `0001:11:00.0`, each format processed the same 96-token dinner prompt and
generated 16 tokens twice. Wall time starts after loading and state reset. Output rate
pools 32 generated tokens across two runs. Decode rate pools 30 post-first intervals.
The payload column sums the six decoder weight files and the vocabulary projection
weight file. The streamed 485 MiB FP16 embedding table on the host is common to all rows.

| Weight / activation | Compiled payload (MiB) | First token (s) | Generation (s) | Output (tokens/s) | Decode (tokens/s) | Initial tokens matching CPU FP16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | 1435.7 | 10.453 | 12.175 | 1.314 | 8.709 | 16/16 |
| W4A16 | 416.5 | 8.817 | 10.250 | 1.561 | 10.464 | 1/16 |
| W6A16 | 606.6 | 9.027 | 10.503 | 1.523 | 10.160 | 16/16 |
| W8A16 | 785.9 | 9.099 | 10.585 | 1.512 | 10.098 | 16/16 |

The 16-token cap truncates all four dinner answers. W4 generated “Hey, hope you're
having a great week! I'd love to grab a”. FP16, W6 and W8 generated “Hey there!
Hope you're having a great week and I'm looking forward to”. Both repetitions of
each format emitted the same IDs.

An isolated layer-10 MLP gate projection used 16 captured M1 activations and eight
repetitions (128 synchronous calls per format). FP16, W4, W6 and W8 averaged 710,
548, 499 and 601 microseconds per call. Against board FP16, the quantized outputs had
relative L2 errors of 5.595%, 1.319% and 0.333%, respectively. The timing ranges
overlapped. Full generation includes all layers, recurrent state updates, vocabulary
projection and dispatch. The per-run records, fixed-input snapshots and converter
logs are under `.cache/rk1828/qwen3.5-0.8b/weightbits-0LkoysFN/`; the isolated
projection results are under `linear-bitwidth-z4XxDXDV/` in the same cache.

A separate one-output run captured all 248,320 logits after the same 96 input tokens.
The reference is the sequential CPU deployment-FP16 model. All four board runs
selected token 18103 (“Hey”). The outlier threshold is an absolute error greater than
`0.08 + 0.02 * abs(reference)`. This comparison precedes any divergence in generation.

| Format | Maximum absolute error | RMS error | Logits outside tolerance |
| --- | ---: | ---: | ---: |
| FP16 | 0.11377 | 0.02202 | 11 |
| W4A16 | 3.89453 | 0.89186 | 220,445 |
| W6A16 | 0.77051 | 0.16617 | 104,666 |
| W8A16 | 0.24316 | 0.04895 | 5,469 |

For the separate 23-token capital question, all four SpecFerry configurations emitted
the same four IDs as CPU FP16 and answered “北京” (Beijing). The accuracy comparison covers these two prompts.

## Eight-core LLM session comparison

The RKNN3 model zoo exporter built a second series from the original checkpoint on
fpga02. These models use the dedicated LLM graph, 128-token prefill shape, one-token
decode shape and a 512-token runtime session. The three local builds use normal
group-32 quantization for eligible decoder projections and the SDK default W6A16
vocabulary projection. The C API receives the original prompt IDs and obtains FP16
embeddings through a host callback. Each variant ran on the same card with all eight
cores. The public W4A16 GRQ package from release v1.1.0 used the same runner and
embedding bytes. Its compiler, quantization recipe and compiled context capacity
differ from the three local builds.

Each dinner entry pools three fresh sessions with 96 input IDs and exactly 16 emitted
IDs per session. Wall time covers the synchronous generation call after session setup.
The first-token measurement ends at the first nonempty token callback. Decode rate
pools the 45 intervals between the first and last delivered tokens across the three
runs. The SDK output count agreed with the callback count in every run.

| Decoder format | Weight file (MiB) | First token (ms) | Generation (ms) | Output (tokens/s) | Decode (tokens/s) | Initial tokens matching CPU FP16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W4A16, local SDK 1.2.0 | 498.0 | 57.3 | 181.0 | 88.38 | 122.07 | 1/16 |
| W6A16, local SDK 1.2.0 | 627.3 | 66.9 | 197.3 | 81.10 | 115.59 | 16/16 |
| W8A16, local SDK 1.2.0 | 751.4 | 66.8 | 201.7 | 79.34 | 111.63 | 16/16 |
| W4A16, public GRQ | 498.0 | 58.9 | 226.9 | 70.51 | 89.54 | 1/16 |

All four LLM sessions answered the capital question with Beijing followed by the
chat end marker. The LLM runner stops at either chat end or end-of-text, while the
SpecFerry regression uses end-of-text. The dinner runs reached the output cap on both
paths. At W6 the dedicated LLM session decoded 11.4 times as fast as the SpecFerry
graph sequence on this request. Several execution choices change together, including
prefill shape, partitioning, and embedding placement. This benchmark measures their
combined effect. Actual IDs, decoded answers, runner and timings are in
`.cache/rk1828/qwen3.5-0.8b/vendor-quant-KY4u4zwt/`.

### FP16 decoder and vocabulary controls

The same Qwen3.5-0.8B LLM session ran the 96-input, 16-output dinner request on one
eight-core RK1828 (`0001:11:00.0`). Each configuration ran in two blocks of four fresh
sessions, with the configuration order reversed in the second block. Generation timing
excludes model loading and session creation. Output rate pools 128 emitted tokens per
configuration. Decode rate pools the 120 intervals after the first tokens.

| Decoder | Vocabulary head | Weight file (MiB) | Mean TTFT (ms) | Output (tok/s) | Decode (tok/s) | CPU FP16 matching prefix |
|---|---|---:|---:|---:|---:|---:|
| W16A16 | W16A16 | 1473.9 | 69.1 | 56.01 | 69.46 | 16/16 |
| W16A16 | W6A16 | 1193.5 | 66.6 | 62.78 | 79.97 | 16/16 |
| W8A16 | W6A16 | 751.4 | 66.9 | 80.57 | 114.48 | 16/16 |
| W6A16 | W6A16 | 627.3 | 66.9 | 80.58 | 114.38 | 16/16 |
| W4A16 | W6A16 | 498.0 | 64.5 | 85.08 | 122.04 | 1/16 |

At a fixed W6A16 head, switching the decoder from W16A16 to W8A16 increased decode
throughput by 43.1%, with TTFT within 0.3 ms. W6A16 and W8A16 exchanged order between
blocks and differed by 0.08% overall. W4A16 decoded 6.6% faster than W8A16, but its
generated history diverged at the second token. All eight sessions of each configuration
reproduced the same IDs. The W4 mean TTFT includes a 113.6 ms first trial.

The unquantized build emitted FP16 head weights even when its configuration requested
W6A16. The controlled build retained the quantization pass and selected FP16 for the
decoder linear projections individually. Its eight head shards matched the W8 decoder
control byte for byte in weights, scales and zero points. In the core-zero single-token
task graph, all five configurations expose the same operator counts. The corresponding
gate is labelled `exMatMul` throughout, with INT4, INT6, INT8 or FP16 weights and FP16
activation input and output. These annotations establish the boundary types. Internal
weight conversion, multiplication and accumulation precision remain unresolved.
The board logs, per-session results, task annotations and head-shard hashes are in
`.cache/rk1828/qwen3.5-0.8b/session-precision-kQIgna1Q/`.
This series includes FP16 decoder and head measurements. BF16 session performance
remains unmeasured.

### Lower-precision activations

RKNN3 1.2.0 documents asymmetric integer W8A8 in the general model converter. Its
manual also lists W8A8 for the LLM output projection, but the installed compiler
rejects that option for the RK1828 LLM session. The board experiments below use the
general converter for calibrated W8A8. The dedicated LLM weight quantizer lists
W4A16, W6A16 and W8A16. The published Qwen3.5-0.8B RK1828 packages both use W4A16.
One stores KV cache in INT4 and converts it to FP16 for use. The community
`vadery/Qwen3.5-0.8B-W8A8` model uses dynamic per-token INT8 activations for selected
linear layers and retains higher precision for DeltaNet and the vocabulary head.
Its published benchmark used an H200. Native RK1828 generation with this community
checkpoint and A4 activation arithmetic remain unverified.
[SDK reference](https://github.com/airockchip/rknn3-toolkit/blob/main/doc/EN/03_RKNN3_Toolkit_Python_API_Reference_V1.2.0.pdf),
[RK1828 model card](https://huggingface.co/RKNNAI/RK182X-LLM-Qwen3.5-0.8B),
[community W8A8 model card](https://huggingface.co/vadery/Qwen3.5-0.8B-W8A8).

## Calibrated activations and TTGT on RK1828

The tests used Qwen3.5-0.8B, SDK 1.2.0 and card `0001:11:00.0`. The general
converter used normal per-channel weight quantization and static activation ranges for
W8A8. An independent SMS request provided 21 real input snapshots for each four-layer
decoder group and 42 hidden vectors for the output projection. Activation capture ran
outside timing. The dinner and capital prompts were held out. The group-32 W6A16 and
W8A16 controls used their original compiled models and the same greedy policy.
The W8A8 conversion changes weight scaling granularity as well as activation precision.

On this SDK the calibrated head accepts a dense FP16 hidden vector with per-layer
asymmetric quantization metadata. It returns dense FP16 logits and an INT32 index.
The diagnostic runner accepts per-layer symmetric or asymmetric metadata on FP16
ports while keeping the type, element count, stride and allocation checks. The
compiler task graph for the calibrated gate contains an exMatMul with INT8 weights
and activation scale and zero point. The captured state ports retain the published
FP16/FP32 types. The board's normal generation binary retains its original contract.

For the dedicated LLM session, the compiler's RK1828 output-head validator accepts
W16A16, W4A16, W6A16 and W8A16. It rejected W8A8 at configuration. A separate
W8A8-body attempt retained the accepted W6A16 head and passed configuration. During
calibration with the source ONNX inputs, the LLM converter raised an IndexError in
the layer-range calculation. No deployable W8A8 session resulted from that attempt.

TTGT expresses a product as `A B = (Bᵀ Aᵀ)ᵀ`. The general-converter tests applied
it to the M1 gate projection, DeltaNet joint state reads, attention score and value
products, and the full vocabulary projection. For both W6 and W8, **all six decoder
model files and their six weight files were byte-identical to their respective
controls** after rewriting the state and attention products. The isolated gate lowered
to the same three operations with identical normalized compiler input graphs, weight
payloads and outputs. The vocabulary graph gained one Reshape per core and changed
its compiled weights. For the dedicated eight-core LLM path a separate rewrite
transposed all 24 MLP down projections with prefill and decode shapes 128 and 1.

The dedicated-session table uses eight fresh sessions per cell, split into two blocks
in opposite variant order. All consume the same 96 dinner-prompt IDs. Output rate uses
the actual emitted count divided by the synchronous generation call wall time after
session creation. Decode counts the intervals between the first and last callbacks.
Each TTGT run emitted the same IDs as the same-precision control through the full cap.
Both LLM precisions use the same W6A16 output head.

| Decoder weights | Actual outputs per session | Output tokens/s, ordinary → TTGT | Decode tokens/s, ordinary → TTGT | Decode change |
| --- | ---: | ---: | ---: | ---: |
| W6A16 | 16 | 81.08 → 81.47 | 115.39 → 116.21 | +0.72% |
| W6A16 | 64 | 104.34 → 104.79 | 115.38 → 115.96 | +0.50% |
| W8A16 | 16 | 81.11 → 81.16 | 115.33 → 115.37 | +0.03% |
| W8A16 | 64 | 103.61 → 103.82 | 114.50 → 114.77 | +0.24% |

W6 gained a fraction of a percent in both blocks at both lengths. The sign changed
between blocks at W8. First-token latency remained about 67 ms throughout. Both
controls and rewrites were compiled locally with the same toolkit. The difference
between this session path and the general graph sequence includes model partitioning,
prefill shape, and runtime scheduling, which these tests do not isolate.

For the general graph sequence the 96-to-16 W6A16 and W8A16 decode rates fell from
10.07 to 7.08 and from 9.92 to 7.01 tokens/s after TTGT. Both preserved all 16 IDs.
The six decoder stages were identical, so the slower vocabulary projection accounts
for the change. On 16 fixed real hidden vectors, each graph replayed four collections
twice in opposite variant order. With explicit transfers outside timing the ordinary
W6/W8 heads took 3.54/3.60 ms per execution, the TTGT heads 46.02/45.92 ms, and the
calibrated W8A8 head 3.68 ms. All five selected the CPU top token at all 16 positions.

For the isolated M1 gate projection, eight held-out inputs gave W8A8 RMSE 0.01364
and relative L2 error 2.600% against the FP16 reference, compared with 0.00166 and
0.317% at W8A16. The RK1828 profiler attributed 75–76 µs to the W8A8 NPU exMatMul and
75–78 µs to W8A16 across four captured inputs. Both read 3,670,016 weight bytes.
The corresponding unprofiled synchronous calls averaged 0.572 and 0.563 ms over
two blocks. The two timers cover different scopes. The difference includes submission
and completion work, and cannot by itself quantify pure API overhead.

In a 64-token CPU FP16 continuation both dedicated-session controls and both TTGT
variants matched the first 22 tokens. The next word in the CPU continuation starts
“Would love”, while both dedicated controls start “I'd love”. Layout equivalence
therefore holds for longer than equivalence to the reference on this particular prompt.
Each of the four dedicated-session configurations also matched the CPU answer and
first end-of-message marker for the three additional held-out questions (Mars, 苹果, 45).

### Where static W8A8 preserved the answer

Replacing just the output projection preserved the complete CPU token sequence on
five held-out prompts. The 16-token invitation began “Hey there! Hope you're having
a great week and I'm looking forward to”. The four short answers were “北京”,
“Mars”, “苹果”, and “45”, with the same termination IDs as the general-graph CPU
reference. The head weight file shrank from 265.80 to 244.73 MiB. First-token logits
for the invitation had 3.55% relative L2 error against CPU FP16 even though the greedy
answer matched. The sample count supports regression comparisons, not a general
model-quality estimate.

With all six decoder stages quantized by the general W8A8 converter, the first
generated token already differed on both dinner and capital. Restoring the W8A16
head did not recover either answer. Quantizing only the first four decoder layers
or only the last four sufficed to break both prompts, with the other 20 layers and
head at W8A16. For the invitation the first-four variant emitted line breaks and
the last-four variant emitted spaces. With all stages and the head converted, the
output began “inée問inée flip”. The first-step full-logit relative L2 errors were
106.14% (all stages and head) and 137.57% (all stages only). These figures compare
the same prompt prefix before the first generated token can change the history.

The SDK exposes a hybrid-quantization configuration method, but calling
`hybrid_quantization_step1` on the four-layer decoder returned “Current API not
support yet!” in the installed build. General-graph mixed-precision tests here
assemble separately compiled components.

Increasing the calibration set to 72 snapshots per stage (four trajectories covering
SMS, an English explanation, a Chinese explanation, and arithmetic) still missed the
first token on both held-out prompts. The table pools two fresh 96-to-16 dinner runs
per configuration. The weight footprint sums the six stage weight files and the head
weight file; it excludes embeddings, graph metadata, workspace, and runtime state.

| General graph configuration | Output tokens/s | Decode tokens/s | CPU prefix | First-step logit relative L2 |
| --- | ---: | ---: | ---: | ---: |
| W8A16 control | 1.49 | 9.92 | 16/16 | 1.43% |
| W8A16 decoder, W8A8 head | 1.52 | 10.09 | 16/16 | 3.55% |
| W8A8 decoder, W8A16 head | 1.59 | 10.33 | 0/16 | 137.57% |
| W8A8 decoder and head | 1.58 | 10.49 | 0/16 | 106.14% |
| W8A8 decoder (72 snapshots), W8A16 head | 1.53 | 9.99 | 0/16 | 110.35% |

The weight footprint went from 785.89 MiB for the control to 724.46 MiB with the
decoder and head both quantized. Replaying the **same** saved inputs for layers 0–3
located large error before any inter-stage feedback. The FP16 control reproduced all
nine archived output tensors byte for byte. The output hidden vector's relative L2
errors against that control were 1.46% (W8A16), 383.44% (W8A8, 21 snapshots), and
477.12% (W8A8, 72 snapshots). At layer 0 the recurrent-state output already differed
by 0.03%, 40.38%, and 62.31% respectively. These measurements localize the problem
to computation inside the stage, without isolating a single defective operator.

A separate one-core layer-9 SwiGLU graph covered gate, up, sigmoid, elementwise
products and down projection together. The graph excludes residual addition and
normalization. Eight of the 16 real M1 rows set the W8A8 calibration range, the
other eight measured error. The W8A16 and W8A8 outputs had relative L2 errors of
0.83% and 8.18% against the FP16-rounded reference. The corresponding mean
synchronous execution times were 0.684 and 0.716 ms per row over two sets of
8 × 16 runs per variant. Transposing all three W8A16 products produced identical
RKNN and weight files. Layout timing variation for this byte-identical graph
cannot establish a different kernel speed.

The experiment files, SDK rejection logs, model hashes, fixed-input and generation
results are under `.cache/rk1828/qwen3.5-0.8b/activation-layout-7hBtJoVw/`.
`results.json` contains per-configuration counts, token IDs, decoded text, timing,
fixed-prefix and matched-stage errors. `np101/` contains the source records for
the [NP101 native and compiled comparisons](../../np101-status.md).

The archived native NP101 M1 comparison submitted one synchronous graph per row
in all three arms. Ordinary MatMul, TTGT and the optimized fully connected path
(FCL) took 488.27, 248.16 and 10.41 ms per row. Under an additive model with a
common fixed API cost per submission, that cost is bounded by the entire 10.41 ms
FCL call. This gives upper bounds of 2.2% of ordinary MatMul time and 4.2% of TTGT
time in that experiment. It does not measure graph-specific driver work or isolate
time spent waiting for computation. On the separate compiled comparison the two
layouts produced identical executable commands and payloads.

## Rebuilding the board models

The eMMC evidence root is `.cache/rk1828/qwen3.5-0.8b/`. It holds per-run logs,
exact prompt and output IDs, timing summaries, numerical comparisons, captured tensors
and build recipes. Compiled graphs, weight packs, exported embedding tables and
downloaded community weight shards were retired. Original paths, sizes and SHA-256
digests are in `.cache/rk1828/retired-payloads.tsv`. The local
`.cache/rk1828/rebuild-sources/source-index.tsv` maps the archived fpga02 recipe paths
to their board copies and SHA-256 digests. The board commands above assume a rebuilt
deployment. Copy the relevant recipe into a fresh directory on fpga03 and update any
historical `/tmp` paths to the new working paths.

| Workload | Inputs and build procedure |
|---|---|
| SpecFerry C128 | Use RKNN3 1.2.0 on fpga03 with a copy of the archived deployment manifest and weight bank (original fpga02 path `.cache/runs/qwen-soc-initial-generation-20261106/bundle/weights/`). The archived `generation-y4Mct79R/prepare.py` extracts the tied FP16 table. In the same recipe, run `export.py TARGET` once for each of `stage0` through `stage5`, `embed`, `head`, and `select`. The generated stage ONNX files also feed the group-32 and calibrated variants. The fixed-head command above accepts the retained `dual-head-A1pHa9Wv/streamed-head.onnx`. |
| Eight-core LLM session | Use the pinned checkpoint from the introduction and the `export_llm.py` script in the `examples/Qwen3_5` model zoo example, revision `7f8c7d848448fa14cf16ba359ca98405c8bb94b5`. The exact ONNX export settings and public GRQ revision are in `vendor-quant-KY4u4zwt/evidence/conversion-provenance.json`. Run the appropriate archived `w4-compile.py`, `w6-compile.py`, `w8-compile.py` or W16 variant's `compile.py` with `--platform rk1828`, the exported ONNX and config, and a fresh output path. For the W16 decoder with W6 head, run from the directory containing its `decoder-precision.json`. Use `vendor-quant-KY4u4zwt/session.cpp` and its original IDs for the C512 board session. |
| Community FP8 and MXFP8 | Each experiment's `manifest.json` pins the source revision, file sizes and upstream hashes. Its `download.py` reconstructs that snapshot. The native FP8 failures and the MXFP8 weights expanded to FP16 have separate compiler and numerical records. |

For a rerun, compare the payload digests, prompt IDs and actual emitted IDs against
the selected experiment. Preserve the original core mask, prefill shape, runtime
capacity, run order and stopping policy when comparing rates. Report a changed
payload hash or token sequence alongside the new measurements.
