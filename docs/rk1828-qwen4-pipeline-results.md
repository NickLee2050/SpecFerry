# Qwen4-9B-A3B single-request prefill on RK1828

The [four-card generator](rk1828-qwen4.md#native-c128-generation-entry-point) can
overlap different positions of one prompt across cards. The CLI keeps the original
serial execution as its default. All pipeline runs use the frozen C128 package with
W8A16 decoders, W6 vocabulary head, M1 graphs and incremental key/value (KV) updates.
The 40 layers occupy four consecutive ten-layer ranges. Layer 9 remains on core 4.
The board ran RKNN3 1.2.0 with package version 1.2.0a1.

**Fastest measured 96-input, 16-output setting.** Launch the generator on RK3588
CPUs 4–7 with `--attention-kv ranged --prefill-pipeline 1`. Each card hands off a
position as soon as its ten layers finish. This gives the lowest time to first token
(TTFT) and generation wall time, with a 2.1% post-first Decode cost against the
original on the same CPUs. For a closer match to original Decode performance, use
`--prefill-pipeline 8`. Both settings are opt-in. CPU affinity is local to the
process and its threads. See [reproduction](#reproduction) for the commands.

## Main result

Each request consumed 96 input positions and generated 16 tokens. These are
untraced medians with identical output IDs. Setup is the median across processes,
reset and generation metrics are medians across requests, and peak resident set
size (RSS) is the maximum for the host process. The two large-core pipeline
settings each include two requests from the controlled bracket and three from
an independent process. The one-position setting took 13.38–13.79 s to first
token and 21.52–21.83 s for generation.

| Schedule | RK3588 CPUs | Requests | Setup (s) | Reset (s) | TTFT (s) | Wall (s) | Output (tok/s) | Decode (tok/s) | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original serial | Default | 4 | 185.38 | 0.108 | 63.23 | 73.18 | 0.219 | 1.506 | 1370.0 |
| Pipeline, 8 positions | Default | 2 | 186.20 | 0.105 | 23.06 | 33.40 | 0.479 | 1.451 | 1370.6 |
| Original serial | 4–7 | 4 | 179.49 | 0.105 | 49.57 | 57.41 | 0.279 | 1.905 | 1370.1 |
| Pipeline, 8 positions | 4–7 | 5 | 179.72 | 0.107 | 16.35 | 24.32 | 0.658 | 1.898 | 1371.0 |
| Pipeline, 1 position | 4–7 | 5 | 179.54 | 0.106 | 13.59 | 21.64 | 0.739 | 1.865 | 1370.4 |

Relative to the original with default CPU scheduling, the fastest setting sped
up TTFT by 4.65× and generation by 3.38×. Part of the gain came from directing
the process to CPUs 4–7. Holding that CPU choice fixed, the one-position pipeline
sped up TTFT by **3.65×** and generation by **2.65×**.

The generation interval starts after setup and reset. TTFT includes the first
prediction. Output rate is `16 / wall`. Decode is `15 / (wall − TTFT)`.
Compute each rate per request before taking the median. Loading graphs for each
request would add about three minutes before generation. Use a resident process
to realize the measured response times.

## What changes

Each worker opens its own graphs, binds ports, executes in absolute position order and
closes those graphs on the same thread. Startup is serialized. Stage 0 prepares input
embeddings and updates the stateful PLE module before decoder layer 1. Each worker
keeps its layers' KV and FP32 recurrent state. Messages hand off ownership of reusable
hidden rows (16 KiB each) through channels with one waiting slot per hop. Each group
contains only valid positions. The output head runs once after the last prompt position.
Subsequent Decode steps still depend on their immediate predecessor.

The comparison uses the same resident workers and buffers throughout. One message in
flight forces each group through all stages before dispatching the next. Overlap allows
up to one active group per card plus one waiting at each internal hop. The original
serial runner additionally supplies an independent end-to-end baseline. The scheduling
group size does not change graph shape, graph count or precision.

The [generator](../src/devices/rk1828/rust/src/qwen4_generate.rs) shares its
[single-position execution](../src/devices/rk1828/rust/src/qwen4_generate/stage.rs)
between serial and worker paths. The [scheduler](../src/devices/rk1828/rust/src/qwen4_generate/pipeline.rs)
uses three recyclable messages for two stages and seven for four. Each stage verifies
the expected next position. Errors stop the request, close the channels and join the
workers. A fresh request resets all stages in order. The C++ bridge adds a read-only
copy of the convolution and recurrent states for diagnostics. Normal generation never
requests those copies.

The release build passed six CTest cases. Twelve Rust library and seven generator
tests passed, including missing and repeated positions, the partial final group,
retained history, reset, a failed startup and a downstream failure with a full queue.

## P0. Serial control

The initial unmodified build took 63.368 and 62.925 s to first token and
73.338 and 72.876 s for the full request. A later rerun on the same default
CPU policy took 63.093 and 65.274 s to first token and 73.028 and 75.598 s
for the full request. The main table pools all four. All returned the frozen
16 BF16 greedy IDs. The serial instrumentation build gave the following
off/on/off sequence with the same IDs.

| Trace | TTFT (s) | Generation (s) | Post-first Decode (tok/s) |
| --- | ---: | ---: | ---: |
| Off | 63.584 | 73.595 | 1.498 |
| On | 64.172 | 74.249 | 1.489 |
| Off | 63.997 | 74.406 | 1.441 |

The traced sample was 0.60% above the mean of the controls for TTFT and
0.34% above for generation wall time. This difference includes run variation.

| Serial host spans (s) | Calls | Graphs | Port operations | FP32 DeltaNet and casts | Elapsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prompt and first token | 8,834 | 22.286 | 28.650 | 13.044 | 64.172 |
| Following 15 steps | 1,410 | 3.519 | 4.527 | 1.944 | 10.077 |

The four ranges accounted for 16.88, 15.97, 15.31 and 16.01 s respectively
through the first prediction. All were scheduled sequentially. Graph durations
include completion waits. Port times include synchronization and host copies.

The final release binary also repeated the serial path with the pipeline off.
Its two untraced TTFTs were 64.078 and 63.581 s, with 74.061 and 73.615 s
generation wall, inside the original observed ranges. The intervening traced
request took 63.990 and 74.496 s, respectively (+0.25% and +0.89% against
the adjacent mean). Its Decode rate was 4.74% below that mean. This is another
reason to restrict throughput comparisons to untraced requests.

## P1. Two-card prefix acceptance

The prefix replay consumes all 96 input IDs on layers 0–19. All 248 files
(48,451,584 bytes) matched the serial reference byte-for-byte. These include
192 hidden rows and the states after position 95. Every valid dense device K/V
element, including the scratch row, also matched its packed host counterpart.

| In-flight policy | Untraced seconds | Median (s) | Traced (s) |
| --- | --- | ---: | ---: |
| One message, before | 37.154, 36.957 | 37.056 | 37.713 |
| Overlap, eight positions per message | 21.019, 21.147 | 21.083 | 21.435 |
| One message, after | 37.509, 37.368 | 37.439 | 37.885 |

Pooling the four untraced controls gives 37.261 s. Overlap reduced the same
prefix by 43.4% (1.77×). Both host stages were active together for 17.29 s
of the traced 21.43 s. This control uses separate worker threads, so compare
the complete model independently to the original single-threaded runner.

## P2. Four-card acceptance

The 96-input diagnostic compares all four stage outputs for each input and the
next consumed position. At positions 95 and 96 it also checks all 30 convolution
and recurrent states, ten attention states with masks, PLE history and logits.
All three configurations matched the serial M1 diagnostic byte-for-byte across
612 files and 188,278,784 bytes each. The dense K/V values in valid device output
slots also matched the repacked next inputs. All 27 requests in the three timing
brackets matched all 16 archived BF16 greedy IDs. These checks cover different
properties. The state comparison uses identical quantized graphs on both sides.
The BF16 comparison checks the generated IDs only. Across all builds and CPU
policies, all 47 complete 96-to-16 requests matched the reference, including
36 untraced and 11 traced requests.

### Three scheduling experiments

Each row below is one process with all four workers and the same graphs resident.
Each arm used tracing off/on/off and reset state at each repeat. The table reports
the medians of the two untraced repeats per arm. Only the middle arm allowed overlap.
These numbers isolate the schedule within a single process. The main table above
also includes the independent runs on the performance cores.

| CPU set | Rows per handoff | TTFT before / overlap / after (s) | Overlap wall (s) | Output (tok/s) | Decode (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default | 8 | 72.75 / 23.06 / 72.76 | 33.40 | 0.479 | 1.451 |
| 4–7 | 8 | 51.41 / 16.41 / 51.35 | 24.28 | 0.659 | 1.907 |
| 4–7 | 1 | 49.81 / 13.62 / 49.66 | 21.62 | 0.740 | 1.875 |

With eight positions per message and unrestricted CPU scheduling, the untraced
TTFT medians in order were 72.75, 23.06 and 72.76 s. Compared with the unmodified
runner's initial 63.15 s, this reduced TTFT by 63.5%. Generation wall fell from
73.11 to 33.40 s. Post-first Decode dropped from 1.506 to 1.451 tok/s.

The first traced worker control spent 18.10 s on host DeltaNet and casts through the first
token, versus 13.04 s in the original serial schedule. Cumulative queue sends took
1.27 ms. The traced overlapped request averaged 3.10 active host stages and spent
11.48 s with all four active. Stage 3 started 4.41 s after stage 0, and the final
prediction arrived 4.36 s after stage 0 finished. These observations motivate two
separate changes, first process CPU affinity, then earlier transfers between stages.

Restricting the process to the four performance cores reduced the first single-flight
control's cumulative DeltaNet and cast time from 18.10 to 4.88 s. Port operations
also fell from 31.15 to 24.91 s. The CPU policy affects SDK threads as well as Rust
workers. Credit the scheduling benefit separately using the same affinity on both sides.

Switching from eight positions to one cut a further 17.0% off median TTFT. The fourth
stage started after 0.38 s instead of 3.15 s. From the end of stage 0 to the first
prediction the remaining time fell from 3.13 to 0.41 s. These intervals describe
opposite ends of a pipeline and cannot be added to estimate savings. Mean active
host stages rose from 3.11 to 3.70. All four were active together for 10.34 s of
the 13.57 s traced prefill. All variants still made 8,834 graph calls.

With one position per message, pooling the four untraced single-flight controls
gives 49.79 s TTFT and 57.69 s generation wall. Overlap reduced these to 13.62 s
and 21.62 s, respectively (3.66× and 2.67×). The traced overlap sample differed
from the two untraced samples' mean by −0.34% for TTFT and −0.11% for wall.
The host timeline is from that traced sample. Latency and throughput comparisons
use the untraced requests.

### Independent checks on the performance cores

The original executable ran two requests before and two after a fresh process
with three one-position pipeline requests. Original TTFT medians were 49.38 s
before and 49.64 s after. Original Decode medians were 1.9051 and 1.9047 tok/s.
The three additional pipeline requests took 13.38, 13.79 and 13.57 s to first
token. Combining them with the two untraced pipeline samples in the bracket
gives 13.59 s TTFT and 21.64 s generation wall, versus the original's 49.57 s
and 57.41 s on the same cores. That is a 3.65× TTFT and 2.65× generation speedup.

The one-position pipeline has a small, repeatable Decode cost on these cores.
All five Decode rates (1.844–1.876 tok/s) were below the four original rates
(1.888–1.921 tok/s). The median fell from 1.905 to 1.865 tok/s, a 2.1% drop.
Generating the final 15 tokens cost 8.045 s instead of 7.874 s, a difference of
0.171 s. Within the resident bracket, Decode was 1.875 tok/s with overlap versus
1.903 tok/s with one message in flight during prefill. The Decode schedule itself
is identical in these two arms. The traced overlap repeat spent 124 ms more in
active Decode spans than the mean of its two traced controls. Of that difference,
89 ms was in the FP32 recurrence and casts, 16 ms in ports and 5 ms in graph
calls. This identifies a location for follow-up. The cause of the extra CPU time
remains open.

A second process also repeated the eight-position option three times. Its five
untraced requests including the bracket gave 16.35 s TTFT, 24.32 s wall and
1.898 tok/s Decode. The Decode range of 1.876–1.911 tok/s overlaps the original
range and the median difference is −0.4%. These samples give no evidence of a
large Decode loss. They do not establish strict equivalence. One-position handoff
still finished the entire 96-to-16 request 2.68 s earlier. Both settings use the
same single-row graphs for every position.

### A short last group

With 107 input positions the eight-position pipeline sent thirteen full groups
and one group of three. Every setting generated the same 16 IDs on CPUs 4–7.
The first 15 matched BF16. The final ID was 3172 on all three board paths and
2688 in BF16, the same difference as the previous serial deployment. Each row
is one correctness and latency check.

| 107 inputs, 16 outputs | TTFT (s) | Wall (s) | Output (tok/s) | Decode (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Original serial | 55.01 | 62.86 | 0.255 | 1.911 |
| Eight positions | 18.10 | 25.99 | 0.616 | 1.903 |
| One position | 15.26 | 23.30 | 0.687 | 1.867 |

### Retained history

The same two turns ran once with full replay and once with exact-prefix reuse
per configuration. Each turn generated eight IDs. All matched the earlier
serial fixture and the original runner on CPUs 4–7. The second input includes
39 prompt positions, eight prior outputs and 22 appended positions. The last
prediction has yet to enter the model. Reuse therefore skips 46 positions and
consumes 23, including that prediction. The eight-position schedule handles
the final seven valid positions without padding.

| CPUs 4–7, turn two | Full replay TTFT (s) | Reuse TTFT (s) | Full replay wall (s) | Reuse wall (s) |
| --- | ---: | ---: | ---: | ---: |
| Original serial | 35.55 | 11.85 | 39.21 | 15.51 |
| Eight positions | 12.73 | 6.26 | 16.42 | 9.97 |
| One position | 9.95 | 3.57 | 13.70 | 7.41 |

These single samples check that both optimizations work together. In the
one-position pipeline, the second turn with reuse generated 8 outputs in
7.41 s (1.079 tok/s overall and 1.822 tok/s after the first prediction).

### Remaining costs

| Traced phase | Graph calls | Graphs (s) | Ports (s) | FP32 DeltaNet and casts (s) | Sum of worker spans (s) | Elapsed (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prompt and first prediction | 8,834 | 21.250 | 25.060 | 3.822 | 50.226 | 13.574 |
| Remaining 15 predictions | 1,410 | 3.363 | 3.883 | 0.713 | 8.019 | 8.022 |

During prefill, explicit port operations and graph calls occupied 49.9% and 42.3%
of summed active worker time. Port operations comprise 10.820 s of reads, 9.959 s
of writes and 4.281 s of paired transfers, including synchronization. SDK waits
can include work already submitted. These measurements do not establish a PCIe
bandwidth limit. Outgoing channel sends took 2.98 ms across the four stages.

Individual stage spans totaled 13.16, 12.52, 11.89 and 12.66 s. With those costs
fixed, the longest stage leaves about 0.41 s of exposed wall time for further
schedule-only improvement. Stage 0 alone spent 6.60 s on ports and 5.45 s on
graphs. A useful next experiment would reduce per-stage work and compare the
eight-row (M8) graph bank against **both** eight-position and one-position M1
handoffs. M8 has to recover the longer fill and drain and preserve Decode speed.
Keep the per-position injection gate and measure unused resident graph costs
separately. M8 and single-request pipeline mode remain mutually exclusive here.

Decode still makes 94 graph calls per output and waits for the previous prediction.
Mean active worker count was 1.00. Reducing these calls and their associated
transfers is a separate optimization. The host trace gives no device-kernel
timestamps or reliable device memory high-water mark.

## Reproduction

Follow the [board build instructions](rk1828-qwen4.md#board-build) from the checkout
root. Keep the same shell and `build_dir`. The paths below use the existing board cache.

```bash
cache="$PWD/.cache/rk1828"
package="$cache/qwen4-9b-four-card-packages-20261210-LghCU8/w8a16/package.tsv"
fixtures="$cache/qwen4-9b-reference-20261210-UrfECI/reference-fixtures"
conversation="$cache/qwen4-prefill-history-0eqPRB5c/conversation.ids"
runner="$build_dir/bin/specferry_rk1828_qwen4_generate"
out=$(mktemp -d "$cache/qwen4-pipeline-replay-XXXXXXXX")
dinner=("$runner" "$package" "$fixtures/dinner-96.ids")
```

The following command runs two requests with the best measured setting.

```bash
taskset --cpu-list 4-7 "${dinner[@]}" 16 2 --attention-kv ranged --prefill-pipeline 1
```

This selects logical CPUs 4–7 on the tested RK3588. Check the CPU topology first
on other hosts. The generator applies no affinity on its own. Without the
`--prefill-pipeline` option the single-threaded serial schedule remains available.

Run commands separately. Check the exit status, device release and kernel logs between
arms. Preserve the first failure and stop on a new device or storage fault. Each diagnostic
directory must be new. The two-output diagnostic covers the prompt and the first Decode
step. All file writes and additional reads in this mode disqualify it from performance
comparisons.

```bash
"${dinner[@]}" 16 3 --attention-kv ranged --trace-request 2 "$out/serial-trace"
"${dinner[@]}" 2 --attention-kv ranged --snapshot "$out/serial"
"${dinner[@]}" 0 --attention-kv ranged --prefill-pipeline 8 --prefix-only \
  --snapshot "$out/first-two"
```

For the two-card check, compare each file in `first-two` to the same name under
`serial`. Expect both stage boundaries at all 96 positions, the PLE state, the
convolution and recurrent states of 15 DeltaNet layers, and the attention state
of five layers at position 95. For each attention layer, compare dense K/V on the
device's present outputs, the packed K/V sent to the next input and the mask.
The newest dense position uses slot 127. After checking these tensors, run the
timing bracket. A zero output count is valid only for this prefix replay.

```bash
(
  set -e
  test "$(find "$out/first-two" -type f | wc -l)" = 248
  for file in "$out/first-two/"*; do
    cmp "$file" "$out/serial/${file##*/}"
  done
)
```

Proceed only after all comparisons return success.

```bash
"${dinner[@]}" 0 3 --attention-kv ranged --prefill-pipeline 8 --prefix-only \
  --compare-pipeline --trace-request 2 "$out/first-two-trace"
```

Each timing bracket performs three groups of reset requests. The order is one message
in flight, overlap, then one message in flight. Only repeat 2 of each group records a
trace. Compute latency and rate medians from untraced repeats 1 and 3. Do not treat
the two-stage prefix timing as output throughput.

For four stages, use a new output directory per configuration. Run the first
comparison with `cpus=()` and `rows=8`. Repeat with `cpus=(taskset --cpu-list 4-7)`
and `rows=8`, then the same CPU set and `rows=1`. Compare the complete tree with
the serial diagnostic before timing. Include the three-position tail at group size
eight and check the second conversation turn both with and without retained history.

```bash
cpus=(taskset --cpu-list 4-7)
rows=1
arm=$(mktemp -d "$out/four-$rows-XXXXXXXX")
"${cpus[@]}" "${dinner[@]}" 2 --attention-kv ranged --prefill-pipeline "$rows" \
  --snapshot "$arm/state"
diff -qr "$out/serial" "$arm/state"
"${cpus[@]}" "${dinner[@]}" 16 3 --attention-kv ranged --prefill-pipeline "$rows" \
  --compare-pipeline --trace-request 2 "$arm/trace"
"${cpus[@]}" "$runner" "$package" "$fixtures/dinner.ids" 16 --attention-kv ranged \
  --prefill-pipeline "$rows"
"${cpus[@]}" "$runner" "$package" "$conversation" 8 --conversation compare --attention-kv ranged \
  --prefill-pipeline "$rows"
```

The comparison flag rejects different generated IDs across its timing arms.
Independently check the 96-input outputs against the archived reference. The 107-input
serial control has a known difference at output 16 (3172 on the board, 2688 in BF16).
Report actual output rate as generated count divided by generation wall time.
Post-first Decode uses the remaining count divided by generation wall minus TTFT.

## Reading the trace

The CSV uses a per-request monotonic time origin. Each row names the host stage, phase,
absolute position and valid row count. Stage spans include synchronous graph calls,
port reads and writes including sync, paired transfers, input preparation, the FP32
DeltaNet update with format conversion and other host work. `incoming_ns` covers the
elapsed time from posting a message to the receiver starting it. `send_ns` includes
blocking on a full downstream queue. These intervals can overlap. The sum of active
stage durations divided by the observed elapsed time measures mean host concurrency.
For stage 0 the incoming delay includes the coordinator waiting for the bounded
input channel. It can overlap active work on that same stage. To estimate gaps
between stage calls, use the end of the prior call and start of the next one.
The SDK does not expose individual NPU kernel intervals here.

## Evidence

The local evidence directory is `.cache/rk1828/qwen4-pipeline-hSY19qEU/`. It includes
source archives of the initial and measured builds, package and binary identities,
commands, raw samples, process and kernel checks, state snapshots and CSV traces.
These ignored artifacts are specific to the board checkout. Start with `paired.md`
for medians and ranges and `index.md` for all runs. `measurements.csv` records
every timing sample, including the trace flag. `commands.md` gives the exact
executable, bridge, CPU set and arguments for each process. The original names
of trace and snapshot directories are reserved. Choose new ones for repeats.
Open `timeline.html` offline to compare Prefill and Decode at the same scale.
Its selector also shows each resident scheduling bracket and the two-stage
prefix with no output head. `workloads.md` lists the 107-position case and
both conversation turns. The raw commands use the libraries beside each binary.
The per-run `verified.json` and `snapshots.sha256` files describe state comparisons.

All 23 board processes exited successfully. No generator remained at the end,
all four PCIe endpoints were still enumerated, and the test interval contained
no new kernel device or storage fault. The local `qwen4-prefill-results.tgz`
bundle contains the results, fixture IDs, model manifest, tested executables,
source difference against the initial working tree and offline analysis tools.
Full snapshots and system logs stay in the board's evidence directory.
