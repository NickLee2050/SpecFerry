#[path = "qwen4_generate/block.rs"]
mod block;
#[path = "qwen4_generate/diagnostics.rs"]
mod diagnostics;
#[path = "qwen4_generate/early.rs"]
mod early;
#[path = "qwen4_generate/options.rs"]
mod options;
#[path = "qwen4_generate/pipeline.rs"]
mod pipeline;
#[path = "qwen4_generate/placement.rs"]
mod placement;
#[path = "qwen4_generate/resident.rs"]
mod resident;
#[path = "qwen4_generate/stage.rs"]
mod stage;

use diagnostics::Event;
use options::Options;
use resident::{FrontGraphs, HeadGraphs};
use specferry_rk1828::graph::Graph;
use specferry_rk1828::qwen4_attention_graph::{AttentionLayer, KvMode, CAPACITY, ROTARY_BYTES};
use specferry_rk1828::qwen4_delta_layer::{DeltaLayer, PREFILL_ROWS};
use specferry_rk1828::qwen4_inputs::{InputEncoder, HIDDEN_BYTES, PLE_BYTES};
use specferry_rk1828::qwen4_ngram::{Bf16Table, NgramHistory};
use specferry_rk1828::qwen4_output::{OutputHead, LOGIT_BYTES};
use specferry_rk1828::qwen4_ple_graph::PleLayer;
use stage::{reset_layers, Front, Head, Stage};
use std::collections::HashSet;
use std::env;
use std::error::Error;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::ops::Range;
use std::path::{Component, Path};
use std::process::ExitCode;
use std::str::FromStr;
use std::time::{Duration, Instant};

const USAGE: &str = "Usage: specferry_rk1828_qwen4_generate PACKAGE.tsv INPUT_IDS.txt MAX_NEW_TOKENS [REPEATS] [--conversation replay|retain|compare] [--prefill-m8 DIRECTORY [--prefill-post-m8 DIRECTORY]] [--attention-kv full|ranged]
  [--prefill-pipeline ROWS [--workers-per-card 1|2|4|5] [--core-groups 1|2|4|5] [--compare-pipeline] [--prefix-only]] [--device-rows] [--adjacent-rows | --paired-rows]
  [--trace-request REPEAT NEW_DIR | --snapshot NEW_DIR | --capture-block NEW_DIR | --replay-block DIR | --replay-decode IDS]
  [--overlap-ple] [--device-ple-history] [--ranged-hidden] [--prepare-attention] [--overlap-kv] [--delta-threads 1|2|4]
The following options require W8A16, ranged KV, M1 device rows and four or five workers
per card with matching core groups.
--ranged-hidden uploads only the live DeltaNet residual row.
--prepare-attention uploads rotary rows and masks before the current Decode row arrives.
--overlap-kv hands off a Decode row before its KV update. The last stage waits for all commits.
--overlap-ple projects the current n-gram while layer 0 executes.
--device-ple-history exchanges the two PLE state buffers on the same card.
PLE options exclude tracing, block diagnostics and pipeline comparison.
--adjacent-rows passes compatible DeltaNet outputs directly to attention in the same worker.
--paired-rows places both layers on one core for each of the 19 workers after the input stage.
It requires five workers per card and W8A16 M1 device rows, and also links two DeltaNet layers.
--delta-threads splits DeltaNet heads during Decode. The count includes the caller (default 1).
Pipeline uses M1 graphs and ranged KV. ROWS is the number of ordered positions per message.
Device rows borrow same-core decoder inputs and outputs. W4A16 ranged KV requires a single
prompt, one row per message, device rows and four workers per card on four core groups.
Multiple workers split each ten-layer range onto disjoint cores with one-position handoffs.
Core groups default to the worker count. Use more groups for a matched placement with fewer workers.
Compare runs one message in flight, overlapped, then one in flight with the same resident workers.
Prefix replay uses the first two stages and requires MAX_NEW_TOKENS=0.
Tracing records one repeat per arm. Snapshots require a single diagnostic request.
Block diagnostics capture or replay layers 4–7 of one 96/16 request with four workers per card,
one row per message, ranged KV and device rows. Replay checks 15 forced inputs against capture.
--replay-decode adds a separate reset replay after each request, consuming MAX_NEW_TOKENS-1
fixed IDs. Replay timings and predictions are diagnostics, excluded from output throughput.
In conversation mode each nonempty input line provides the token IDs to append for one turn.";
const LAYERS: usize = 40;
const CARDS: usize = 4;
const CORES_PER_CARD: usize = 8;
const PLE_BEFORE_LAYER: usize = 1;
const W8_RELOCATED_LAYER: usize = 9;
const W8_RELOCATED_CORE: u32 = 4;
const NGRAM_TABLE_ALIGNMENT: usize = 512;
const HISTORY_EOS: u32 = 248044;
const STOP_IDS: [u32; 2] = [248046, 248044];
const VOCAB: u32 = (LOGIT_BYTES / 2) as u32;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

enum LayerSpec<'manifest> {
    Delta {
        card: &'manifest str,
        pre: &'manifest str,
        post: &'manifest str,
        host: &'manifest str,
    },
    Attention {
        card: &'manifest str,
        pre: &'manifest str,
        core: &'manifest str,
        post: &'manifest str,
    },
}

impl<'manifest> LayerSpec<'manifest> {
    fn card(&self) -> &'manifest str {
        match *self {
            Self::Delta { card, .. } | Self::Attention { card, .. } => card,
        }
    }
}

struct Package<'manifest> {
    precision: &'manifest str,
    layers: Vec<LayerSpec<'manifest>>,
    ple: [&'manifest str; 3],
    output: [&'manifest str; 2],
}

impl<'manifest> Package<'manifest> {
    fn ranges(&self) -> Vec<Range<usize>> {
        let mut ranges = Vec::with_capacity(CARDS);
        let mut first = 0;
        for index in 1..self.layers.len() {
            if self.layers[index].card() != self.layers[first].card() {
                ranges.push(first..index);
                first = index;
            }
        }
        ranges.push(first..self.layers.len());
        ranges
    }

    fn core_for_layer(&self, index: usize) -> u32 {
        // The W8 MoE suffix at layer 9 fails when sharing core 1 with PLE on
        // the first stage. Core 4 passed with identical weights and input.
        if self.precision == "W8A16"
            && index == W8_RELOCATED_LAYER
            && self.layers[index].card() == self.layers[PLE_BEFORE_LAYER].card()
        {
            return W8_RELOCATED_CORE;
        }
        decoder_core(index)
    }

    fn parse(manifest: &'manifest str) -> Result<Self> {
        let mut lines = manifest
            .lines()
            .map(|line| line.split('\t').collect::<Vec<_>>());
        let header = lines.next().ok_or("Empty Qwen4 package manifest")?;
        let ["specferry-qwen4-c128-v1", precision @ ("W8A16" | "W4A16")] = header.as_slice() else {
            return Err("Expected the Qwen4 C128 manifest and its decoder precision".into());
        };
        let mut layers = Vec::with_capacity(LAYERS);
        let mut cards = HashSet::new();
        let mut previous_card = None;
        for index in 0..LAYERS {
            let fields = lines.next().ok_or("Missing decoder layer")?;
            let spec = match fields.as_slice() {
                ["delta", card, pre, post, host] if index % 4 != 3 => LayerSpec::Delta {
                    card,
                    pre,
                    post,
                    host,
                },
                ["attention", card, pre, core, post] if index % 4 == 3 => LayerSpec::Attention {
                    card,
                    pre,
                    core,
                    post,
                },
                _ => return Err(format!("Unexpected decoder stanza at layer {index}").into()),
            };
            let card = spec.card();
            if card.is_empty() || (previous_card != Some(card) && !cards.insert(card)) {
                return Err(format!("Invalid card placement at layer {index}").into());
            }
            previous_card = Some(card);
            layers.push(spec);
        }
        if cards.len() != CARDS {
            return Err("Qwen4 requires four distinct consecutive card ranges".into());
        }
        let ple = lines.next().ok_or("Missing Qwen4 PLE graphs")?;
        let ["ple", projections, tail, scales] = ple.as_slice() else {
            return Err("Invalid Qwen4 PLE stanza".into());
        };
        let output = lines.next().ok_or("Missing Qwen4 output graphs")?;
        let ["output", mixer, head] = output.as_slice() else {
            return Err("Invalid Qwen4 output stanza".into());
        };
        if lines.next().is_some() {
            return Err("Unexpected content after the Qwen4 output stanza".into());
        }
        Ok(Self {
            precision,
            layers,
            ple: [projections, tail, scales],
            output: [mixer, head],
        })
    }
}

fn asset(root: &Path, name: &str) -> Result<std::path::PathBuf> {
    let path = Path::new(name);
    if name.is_empty()
        || !path
            .components()
            .all(|item| matches!(item, Component::Normal(_)))
    {
        return Err(format!("Expected a package-relative asset path, got {name:?}").into());
    }
    Ok(root.join(path))
}

fn open(
    root: &Path,
    file: &str,
    card: &str,
    inputs: u32,
    outputs: u32,
    core: u32,
) -> Result<Graph> {
    open_with_capacity(root, file, card, inputs, outputs, core, 0)
}

fn open_with_capacity(
    root: &Path,
    file: &str,
    card: &str,
    inputs: u32,
    outputs: u32,
    core: u32,
    output_capacity: usize,
) -> Result<Graph> {
    let directory = asset(root, file)?;
    Graph::open_with_output_capacity(
        OsStr::new(card),
        &directory,
        inputs,
        outputs,
        core,
        output_capacity,
    )
    .map_err(|error| format!("{card} core {core} {}: {error}", directory.display()).into())
}

fn decoder_core(index: usize) -> u32 {
    // These graphs are compiled for one core. Spreading resident layers avoids
    // the SDK setup failure observed when one core held the entire card range.
    (index % CORES_PER_CARD) as u32
}

fn floats(path: &Path) -> Result<Vec<f32>> {
    let raw = fs::read(path)?;
    if raw.len() % 4 != 0 {
        return Err(format!("Expected little-endian FP32 values in {}", path.display()).into());
    }
    Ok(raw
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect())
}

fn numbers<T: FromStr>(input: &str) -> Result<Vec<T>> {
    input
        .split_ascii_whitespace()
        .map(|word| {
            word.parse()
                .map_err(|_| format!("Invalid number {word:?}").into())
        })
        .collect()
}

enum LayerGraphs {
    Delta {
        pre: Graph,
        post: Graph,
        weights: Vec<f32>,
    },
    Attention {
        pre: Graph,
        core: Graph,
        post: Graph,
    },
}

enum Decoder<'graph> {
    Delta(DeltaLayer<'graph>),
    Attention(AttentionLayer<'graph>),
}

struct PrefillGraphs {
    projection: Graph,
    gate: Graph,
    suffix: Option<Graph>,
}

#[derive(Clone, Copy)]
struct PrefillPlacement {
    projection_core: u32,
    suffix_core: Option<u32>,
}

fn read_prefill_placement(directory: &Path) -> Result<Option<[Option<PrefillPlacement>; LAYERS]>> {
    let file = directory.join("placement.tsv");
    let source = match fs::read_to_string(&file) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        result => result?,
    };
    let mut placement = [None; LAYERS];
    for line in source.lines() {
        let fields: Vec<_> = line.split('\t').collect();
        let [layer, projection, suffix] = fields.as_slice() else {
            return Err(format!("Malformed prefill placement in {}", file.display()).into());
        };
        let layer: usize = layer.parse()?;
        let projection_core: u32 = projection.parse()?;
        let suffix_core = if *suffix == "-" {
            None
        } else {
            Some(suffix.parse::<u32>()?)
        };
        if layer >= LAYERS
            || layer % 4 == 3
            || placement[layer].is_some()
            || projection_core >= CORES_PER_CARD as u32
            || suffix_core.is_some_and(|core| core >= CORES_PER_CARD as u32)
        {
            return Err(format!("Invalid prefill placement for layer {layer}").into());
        }
        placement[layer] = Some(PrefillPlacement {
            projection_core,
            suffix_core,
        });
    }
    if placement.iter().flatten().count() != LAYERS * 3 / 4 {
        return Err("Prefill placement must list every DeltaNet layer".into());
    }
    Ok(Some(placement))
}

impl PrefillGraphs {
    fn load(
        root: &Path,
        suffix_root: Option<&Path>,
        layer: &LayerSpec<'_>,
        index: usize,
        placement: PrefillPlacement,
    ) -> Result<Option<Self>> {
        let LayerSpec::Delta { card, .. } = *layer else {
            return Ok(None);
        };
        let layer_dir = format!("layer-{index:02}");
        let directory = root.join(&layer_dir);
        let suffix = suffix_root
            .zip(placement.suffix_core)
            .map(|(root, core)| open(&root.join(&layer_dir), "post", card, 3, 1, core))
            .transpose()?;
        Ok(Some(Self {
            projection: open(&directory, "pre", card, 1, 2, placement.projection_core)?,
            gate: open(&directory, "gate", card, 1, 1, placement.projection_core)?,
            suffix,
        }))
    }

    fn close(self) -> Result<()> {
        self.gate.close()?;
        self.projection.close()?;
        if let Some(suffix) = self.suffix {
            suffix.close()?;
        }
        Ok(())
    }
}

impl LayerGraphs {
    fn load(spec: &LayerSpec<'_>, root: &Path, core_index: u32) -> Result<Self> {
        Self::load_with_capacity(spec, root, core_index, 0)
    }

    fn load_with_capacity(
        spec: &LayerSpec<'_>,
        root: &Path,
        core_index: u32,
        output_capacity: usize,
    ) -> Result<Self> {
        match *spec {
            LayerSpec::Delta {
                card,
                pre,
                post,
                host,
            } => Ok(Self::Delta {
                pre: open(root, pre, card, 1, 2, core_index)?,
                post: open_with_capacity(root, post, card, 3, 1, core_index, output_capacity)?,
                weights: floats(&asset(root, host)?)?,
            }),
            LayerSpec::Attention {
                card,
                pre,
                core,
                post,
            } => Ok(Self::Attention {
                pre: open(root, pre, card, 1, 2, core_index)?,
                core: open(root, core, card, 6, 3, core_index)?,
                post: open(root, post, card, 3, 1, core_index)?,
            }),
        }
    }

    fn bind<'graph>(
        &'graph self,
        kv_mode: KvMode,
        prefill: Option<&'graph PrefillGraphs>,
        options: &Options<'_>,
    ) -> Result<Decoder<'graph>> {
        let device_rows = options.device_rows;
        match self {
            Self::Delta { pre, post, weights } => {
                let mut layer = DeltaLayer::new(pre, post, weights)?.with_device_rows(device_rows);
                if options.ranged_hidden {
                    layer.enable_ranged_hidden()?;
                }
                let layer = match prefill {
                    Some(graphs) => layer.with_prefill(
                        &graphs.projection,
                        &graphs.gate,
                        graphs.suffix.as_ref(),
                    )?,
                    None => layer,
                };
                Ok(Decoder::Delta(layer))
            }
            Self::Attention { pre, core, post } => Ok(Decoder::Attention(
                AttentionLayer::with_mode(pre, core, post, kv_mode)?.with_device_rows(device_rows),
            )),
        }
    }

    fn close(self) -> Result<()> {
        match self {
            Self::Delta { pre, post, .. } => {
                post.close()?;
                pre.close()?;
            }
            Self::Attention { pre, core, post } => {
                post.close()?;
                core.close()?;
                pre.close()?;
            }
        }
        Ok(())
    }
}

struct InputAssets {
    tokens: Vec<u8>,
    ngram: Vec<u8>,
    multipliers: Vec<i64>,
    sizes: Vec<i64>,
    offsets: Vec<u64>,
    rotary: RotaryTables,
}

// A forced-input replay starts after embedding and does not need the two
// large embedding tables or the n-gram configuration.
struct RotaryTables {
    cos: Vec<u8>,
    sin: Vec<u8>,
}

impl RotaryTables {
    fn read(directory: &Path) -> Result<Self> {
        let cos = fs::read(directory.join("rotary-cos.f16"))?;
        let sin = fs::read(directory.join("rotary-sin.f16"))?;
        if cos.len() != CAPACITY as usize * ROTARY_BYTES || sin.len() != cos.len() {
            return Err("Unexpected Qwen4 rotary table size".into());
        }
        Ok(Self { cos, sin })
    }

    fn row(&self, position: usize) -> (&[u8], &[u8]) {
        let start = position * ROTARY_BYTES;
        let end = start + ROTARY_BYTES;
        (&self.cos[start..end], &self.sin[start..end])
    }
}

impl InputAssets {
    fn read(root: &Path) -> Result<Self> {
        let directory = root.join("input-assets");
        let tokens = fs::read(directory.join("token-embedding.bf16"))?;
        let ngram = fs::read(directory.join("ngram-embedding.bf16"))?;
        let multipliers = numbers(&fs::read_to_string(
            directory.join("ngram-multipliers.txt"),
        )?)?;
        let sizes = numbers(&fs::read_to_string(directory.join("ngram-sizes.txt"))?)?;
        let offsets = numbers(&fs::read_to_string(directory.join("ngram-offsets.txt"))?)?;
        let rotary = RotaryTables::read(&directory)?;
        let ngram_rows = sizes.iter().try_fold(0usize, |rows, &size| {
            rows.checked_add(usize::try_from(size).ok()?)
        });
        // The checkpoint pads its physical table beyond the last logical head.
        let ngram_bytes = ngram_rows
            .and_then(|rows| rows.checked_next_multiple_of(NGRAM_TABLE_ALIGNMENT))
            .and_then(|rows| rows.checked_mul(128 * 2));
        if tokens.len() != VOCAB as usize * 2048 * 2 || ngram_bytes != Some(ngram.len()) {
            return Err("Unexpected Qwen4 input asset size".into());
        }
        Ok(Self {
            tokens,
            ngram,
            multipliers,
            sizes,
            offsets,
            rotary,
        })
    }

    fn encoder(&self) -> Result<InputEncoder<'_>> {
        let history = NgramHistory::new(
            HISTORY_EOS,
            self.multipliers.clone(),
            8,
            &self.sizes,
            &self.offsets,
        )?;
        if self.multipliers.len() != 3 {
            return Err("Expected Qwen4 bigram and trigram multipliers".into());
        }
        Ok(InputEncoder::new(
            Bf16Table::new(&self.tokens, 2048)?,
            Bf16Table::new(&self.ngram, 128)?,
            history,
        )?)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    Prefill,
    Decode,
}

#[derive(Clone, Copy, Debug)]
struct Batch {
    position: usize,
    rows: usize,
    phase: Phase,
    last: bool,
    trace: bool,
    queued: Option<Instant>,
}

trait Engine {
    fn reset(&mut self) -> Result<()>;
    fn forward(&mut self, tokens: &[u32], batch: Batch) -> Result<Option<u32>>;
    fn take_events(&mut self) -> Result<Vec<Event>>;
}

struct Request<'weights, 'graph> {
    assets: &'weights InputAssets,
    front: Front<'weights, 'graph>,
    layers: Vec<Decoder<'graph>>,
    ranges: Vec<Range<usize>>,
    head: Head<'graph>,
    hidden: Vec<u8>,
    next: Vec<u8>,
    prefill: Option<PrefillBlock>,
    snapshots: Option<&'weights Path>,
    events: Vec<Event>,
}

struct Generation {
    ids: Vec<u32>,
    ttft: Duration,
    wall: Duration,
    reused: usize,
}

fn retained_positions(history: Option<&[u32]>, prompt: &[u32]) -> Result<usize> {
    let history = history.ok_or("No completed generation to retain")?;
    if history.is_empty() || !prompt.starts_with(history) {
        return Err("Prompt must include the exact previous input and generated tokens".into());
    }
    // The last prediction has been returned to the caller and has yet to enter model state.
    Ok(history.len() - 1)
}

fn validate_request(prompt: &[u32], count: usize) -> Result<()> {
    if prompt.is_empty()
        || count == 0
        || prompt
            .len()
            .checked_add(count - 1)
            .map_or(true, |total| total > CAPACITY as usize)
        || prompt.iter().any(|&id| id >= VOCAB)
    {
        return Err("Token IDs and requested output must fit the C128 request".into());
    }
    Ok(())
}

struct PrefillBlock {
    hidden: Vec<u8>,
    next: Vec<u8>,
    ngram: Vec<u8>,
}

impl PrefillBlock {
    fn new() -> Self {
        Self {
            hidden: vec![0; PREFILL_ROWS * HIDDEN_BYTES],
            next: vec![0; PREFILL_ROWS * HIDDEN_BYTES],
            ngram: vec![0; PREFILL_ROWS * PLE_BYTES],
        }
    }
}

impl Request<'_, '_> {
    fn consume(&mut self, token: u32, batch: Batch) -> Result<Option<u32>> {
        let mut prediction = None;
        for (index, range) in self.ranges.iter().enumerate() {
            let mut stage = Stage {
                rotary: &self.assets.rotary,
                delta_team: None,
                first: range.start,
                layers: &mut self.layers[range.clone()],
                front: Some(&mut self.front),
                head: (range.end == LAYERS).then_some(&mut self.head),
                next: &mut self.next,
                snapshots: self.snapshots,
                capture: None,
                adjacent_rows: false,
                card: None,
            };
            let (result, event) = Event::measure(index, batch, || {
                stage.run_row(
                    Some(token),
                    batch.position,
                    &mut self.hidden,
                    batch.last,
                    stage::KvCommit::Inline,
                    batch.phase,
                )
            });
            prediction = result?;
            self.events.extend(event);
        }
        Ok(prediction)
    }

    fn consume_block(&mut self, tokens: &[u32], position: usize) -> Result<()> {
        let block = self
            .prefill
            .as_mut()
            .ok_or("Missing prefill block storage")?;
        for ((&token, hidden), ngram) in tokens
            .iter()
            .zip(block.hidden.chunks_exact_mut(HIDDEN_BYTES))
            .zip(block.ngram.chunks_exact_mut(PLE_BYTES))
        {
            self.front.encoder.write(token, hidden, ngram)?;
        }
        for (index, layer) in self.layers.iter_mut().enumerate() {
            if index == PLE_BEFORE_LAYER {
                // PLE carries temporal state and must consume the block in token order.
                for (hidden, ngram) in block
                    .hidden
                    .chunks_exact_mut(HIDDEN_BYTES)
                    .zip(block.ngram.chunks_exact(PLE_BYTES))
                {
                    self.front.ple.apply(hidden, ngram)?;
                }
            }
            match layer {
                Decoder::Delta(layer) => {
                    layer
                        .run_block(&block.hidden, &mut block.next)
                        .map_err(|error| {
                            format!("Prefill layer {index}, position {position}: {error}")
                        })?
                }
                Decoder::Attention(layer) => {
                    // Each attention row publishes its cache update before the next row.
                    for (offset, (hidden, next)) in block
                        .hidden
                        .chunks_exact(HIDDEN_BYTES)
                        .zip(block.next.chunks_exact_mut(HIDDEN_BYTES))
                        .enumerate()
                    {
                        let step = position + offset;
                        let (cos, sin) = self.assets.rotary.row(step);
                        layer.run(hidden, cos, sin, next).map_err(|error| {
                            format!("Prefill attention layer {index}, position {step}: {error}")
                        })?;
                    }
                }
            }
            std::mem::swap(&mut block.hidden, &mut block.next);
        }
        self.hidden
            .copy_from_slice(&block.hidden[(PREFILL_ROWS - 1) * HIDDEN_BYTES..]);
        Ok(())
    }
}
impl Engine for Request<'_, '_> {
    fn reset(&mut self) -> Result<()> {
        self.front.encoder.reset();
        self.front.ple.reset()?;
        reset_layers(0, &mut self.layers)
    }

    fn forward(&mut self, tokens: &[u32], batch: Batch) -> Result<Option<u32>> {
        let mut position = batch.position;
        let mut tail = tokens;
        if self.prefill.is_some() {
            let mut blocks = tokens.chunks_exact(PREFILL_ROWS);
            for block in blocks.by_ref() {
                self.consume_block(block, position)?;
                position += PREFILL_ROWS;
            }
            tail = blocks.remainder();
            if tail.is_empty() {
                return self.head.predict(&self.hidden, None).map(Some);
            }
        }
        let mut prediction = None;
        for (index, &token) in tail.iter().enumerate() {
            let row = Batch {
                position: position + index,
                rows: 1,
                last: index + 1 == tail.len(),
                ..batch
            };
            prediction = self.consume(token, row)?;
        }
        Ok(prediction)
    }

    fn take_events(&mut self) -> Result<Vec<Event>> {
        Ok(std::mem::take(&mut self.events))
    }
}

fn generate(
    engine: &mut impl Engine,
    prompt: &[u32],
    count: usize,
    reused: usize,
    trace_file: Option<&Path>,
    decode_inputs: Option<&[u32]>,
) -> Result<Generation> {
    validate_request(prompt, count.max(1))?;
    let last = prompt.len() - 1;
    let mut ids = Vec::with_capacity(count);
    let batch = Batch {
        position: reused,
        rows: prompt.len() - reused,
        phase: Phase::Prefill,
        last: true,
        trace: trace_file.is_some(),
        queued: None,
    };
    let start = Instant::now();
    let predicted = engine.forward(&prompt[reused..], batch)?;
    let ttft = start.elapsed();
    if count > 0 {
        let mut token = predicted.ok_or("Missing first token")?;
        ids.push(token);
        for index in 1..count {
            // A forced replay consumes a validated reference history even if the
            // greedy prediction diverges. Never feed it back as a generated response.
            if let Some(inputs) = decode_inputs {
                token = inputs[index - 1];
            } else if STOP_IDS.contains(&token) {
                break;
            }
            let next = Batch {
                position: last + index,
                rows: 1,
                phase: Phase::Decode,
                ..batch
            };
            token = engine
                .forward(&[token], next)?
                .ok_or("Missing Decode output")?;
            ids.push(token);
        }
    } else if predicted.is_some() {
        return Err("Unexpected sampling in prefix replay".into());
    }
    let wall = if ids.len() < 2 { ttft } else { start.elapsed() };
    if let Some(path) = trace_file {
        Event::write(path, start, &mut engine.take_events()?)?;
    }
    Ok(Generation {
        ids,
        ttft,
        wall,
        reused,
    })
}

fn print_generation(repeat: usize, generation: &Generation, reset: Duration) {
    let Generation {
        ids, ttft, wall, ..
    } = generation;
    if ids.is_empty() {
        println!(
            "repeat={repeat} prefix_wall_s={:.6} reset_s={:.6}",
            wall.as_secs_f64(),
            reset.as_secs_f64()
        );
        return;
    }
    println!(
        "repeat={repeat} output_tokens={} ttft_s={:.6} wall_s={:.6} output_tok_s={:.6}",
        ids.len(),
        ttft.as_secs_f64(),
        wall.as_secs_f64(),
        ids.len() as f64 / wall.as_secs_f64()
    );
    if ids.len() > 1 {
        let rate = (ids.len() - 1) as f64 / (*wall - *ttft).as_secs_f64();
        println!("post_first_tok_s={rate:.6}");
    }
    println!("reset_s={:.6}", reset.as_secs_f64());
    print!("ids");
    for id in ids {
        print!(" {id}");
    }
    println!();
}

fn run_conversation(
    request: &mut impl Engine,
    turns: &[Vec<u32>],
    count: usize,
    repeat: usize,
    retain: bool,
) -> Result<Vec<Vec<u32>>> {
    let mut prompt = Vec::new();
    let mut history = None;
    let mut outputs = Vec::with_capacity(turns.len());
    let mode = if retain { "retain" } else { "replay" };
    for (index, appended) in turns.iter().enumerate() {
        prompt.extend_from_slice(appended);
        validate_request(&prompt, count)?;
        let use_history = retain && index != 0;
        let start = Instant::now();
        if !use_history {
            request.reset()?;
        }
        let reset = start.elapsed();
        let reused = if use_history {
            retained_positions(history.as_deref(), &prompt)?
        } else {
            0
        };
        let generation = generate(request, &prompt, count, reused, None, None)?;
        println!(
            "conversation={mode} turn={} input_tokens={} reused_tokens={} new_prefill_tokens={}",
            index + 1,
            prompt.len(),
            generation.reused,
            prompt.len() - generation.reused,
        );
        print_generation(repeat, &generation, reset);
        prompt.extend_from_slice(&generation.ids);
        history = Some(prompt.clone());
        outputs.push(generation.ids);
    }
    Ok(outputs)
}

fn run_requests(
    request: &mut impl Engine,
    options: &Options<'_>,
    arm: &str,
    reference: &mut Option<Vec<u32>>,
) -> Result<()> {
    let turns = &options.turns;
    let count = options.count;
    for repeat in 1..=options.repeats {
        if let Some(mode) = options.conversation {
            if mode == "compare" {
                let replay = run_conversation(request, turns, count, repeat, false)?;
                let retained = run_conversation(request, turns, count, repeat, true)?;
                if replay != retained {
                    return Err(
                        "Retained and replay conversation generated different token IDs".into(),
                    );
                }
            } else {
                run_conversation(request, turns, count, repeat, mode == "retain")?;
            }
            continue;
        }
        let reset = Instant::now();
        request.reset()?;
        let reset = reset.elapsed();
        let trace = options.diagnostics.trace_file(repeat, arm);
        let generation = generate(request, &turns[0], count, 0, trace.as_deref(), None)?;
        print_generation(repeat, &generation, reset);
        if let Some(inputs) = &options.decode_inputs {
            request.reset()?;
            let forced = generate(request, &turns[0], count, 0, None, Some(inputs))?;
            println!(
                "forced_repeat={repeat} steps={} ttft_s={:.6} decode_ms_per_step={:.6} predictions={:?}",
                inputs.len(),
                forced.ttft.as_secs_f64(),
                (forced.wall - forced.ttft).as_secs_f64() * 1000.0 / inputs.len() as f64,
                forced.ids,
            );
        }
        if let Some(directory) = options.capture {
            block::write_tokens(directory, &turns[0], &generation.ids)?;
        }
        if options.compare && !options.prefix {
            if let Some(ids) = reference.as_ref() {
                if *ids != generation.ids {
                    return Err(format!("Generated IDs differ in {arm}, repeat {repeat}").into());
                }
            } else {
                *reference = Some(generation.ids);
            }
        }
    }
    Ok(())
}

fn run_pipeline(
    package: &Package<'_>,
    root: &Path,
    assets: &InputAssets,
    options: &Options<'_>,
    rows: usize,
    prepare: Instant,
) -> Result<()> {
    let mut stages = if options.paired_rows {
        placement::paired_plan(package)?
    } else {
        placement::plan(package, options.workers_per_card, options.core_groups())?
    };
    if options.prefix {
        stages.truncate(2);
    }
    if !stages[0].range.contains(&PLE_BEFORE_LAYER) {
        return Err("The input stage must contain the PLE layer".into());
    }
    if options.adjacent_rows {
        let pairs = stages
            .iter()
            .filter(|plan| plan.adjacent_rows())
            .map(|plan| {
                let first = plan.range.start;
                format!("{first}-{}", first + 1)
            })
            .collect::<Vec<_>>();
        if pairs.is_empty() {
            return Err("No compatible adjacent layers share a core".into());
        }
        println!("adjacent_rows={}", pairs.join(","));
    }
    pipeline::with_workers(
        stages.len(),
        rows,
        |index, worker| {
            resident::run_worker(package, root, &stages[index], assets, options, worker)
        },
        |pipeline| {
            pipeline.prepare_attention = options.prepare_attention;
            pipeline.overlap_kv = options.overlap_kv;
            println!(
                "precision={} input_tokens={} prepare_s={:.6}",
                package.precision,
                options.turns[0].len(),
                prepare.elapsed().as_secs_f64()
            );
            let attention = package.layers[..stages.last().unwrap().range.end]
                .iter()
                .filter(|spec| matches!(spec, LayerSpec::Attention { .. }))
                .count();
            println!("attention_kv={:?} attention_layers={attention}", options.kv);
            println!("pipeline_stages={} message_rows={rows}", stages.len());
            if options.core_groups() > 1 {
                println!(
                    "core_groups={} workers_per_card={}",
                    options.core_groups(),
                    options.workers_per_card
                );
            }
            let mut reference = None;
            let mut run = |arm: &str, serial: bool| {
                pipeline.set_serial(serial);
                println!("arm={arm}");
                run_requests(pipeline, options, arm, &mut reference)
            };
            if options.compare {
                run("before", true)?;
            }
            run("overlap", false)?;
            if options.compare {
                run("after", true)?;
            }
            Ok(())
        },
    )
}

fn run(arguments: &[OsString]) -> Result<()> {
    let options = Options::parse(arguments)?;
    let kv_mode = options.kv;
    let prefill = options.prefill;
    let prefill_suffix = options.suffix;
    let prompt = &options.turns[0];
    let prepare = Instant::now();
    let path = options.manifest;
    let root = path.parent().ok_or("Missing package directory")?;
    let manifest = fs::read_to_string(path)?;
    let package = Package::parse(&manifest)?;
    options.validate_precision(package.precision)?;
    if options.device_rows {
        println!("decoder_rows=device");
    }
    if options.device_ple_history {
        println!("ple_history=device");
    }
    if let Some(team) = &options.delta_team {
        println!("delta_decode_threads={}", team.threads());
    }
    if options.ranged_hidden {
        println!("delta_hidden_sync=ranged");
    }
    if options.prepare_attention {
        println!("attention_inputs=early");
    }
    if options.overlap_kv {
        println!("attention_commit=after_handoff");
    }
    options
        .diagnostics
        .prepare(options.repeats, options.conversation.is_some())?;
    if options.diagnostics.snapshot.is_some() {
        println!("diagnostic=snapshot timing_excluded=true");
    }
    if let Some(directory) = options.capture {
        fs::create_dir(directory)?;
        println!("diagnostic=block_capture timing_excluded=true");
    }
    if let Some((repeat, _)) = &options.diagnostics.trace {
        println!("trace_repeat={repeat}");
    }
    if let Some(directory) = options.replay {
        return block::replay(directory, &package, root, &options);
    }
    let assets = InputAssets::read(root)?;
    if let Some(rows) = options.pipeline {
        return run_pipeline(&package, root, &assets, &options, rows, prepare);
    }
    let layer_graphs = package
        .layers
        .iter()
        .enumerate()
        .map(|(index, layer)| LayerGraphs::load(layer, root, package.core_for_layer(index)))
        .collect::<Result<Vec<_>>>()?;
    let front = FrontGraphs::load(&package, root, false)?;
    let head = HeadGraphs::load(&package, root)?;
    let prefill_placement = prefill_suffix
        .map(read_prefill_placement)
        .transpose()?
        .flatten();
    let prefill_graphs = prefill
        .map(|directory| {
            package
                .layers
                .iter()
                .enumerate()
                .map(|(index, layer)| {
                    let core = package.core_for_layer(index);
                    let placement = prefill_placement
                        .as_ref()
                        .and_then(|layers| layers[index])
                        .unwrap_or(PrefillPlacement {
                            projection_core: core,
                            suffix_core: Some(core),
                        });
                    PrefillGraphs::load(directory, prefill_suffix, layer, index, placement)
                })
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?;
    let mut request = Request {
        assets: &assets,
        ranges: package.ranges(),
        front: front.bind(&assets, options.device_ple_history)?,
        layers: layer_graphs
            .iter()
            .enumerate()
            .map(|(index, graphs)| {
                let prefill = prefill_graphs
                    .as_ref()
                    .and_then(|bank| bank[index].as_ref());
                graphs
                    .bind(kv_mode, prefill, &options)
                    .map_err(|error| format!("Bind decoder layer {index}: {error}").into())
            })
            .collect::<Result<_>>()?,
        head: head.bind()?,
        hidden: vec![0; HIDDEN_BYTES],
        next: vec![0; HIDDEN_BYTES],
        events: Vec::new(),
        prefill: prefill.map(|_| PrefillBlock::new()),
        snapshots: options.diagnostics.snapshot.as_deref(),
    };
    let prepare_s = prepare.elapsed().as_secs_f64();
    println!(
        "precision={} input_tokens={} prepare_s={prepare_s:.6}",
        package.precision,
        prompt.len()
    );
    let attention_layers = request
        .layers
        .iter()
        .filter(|layer| matches!(layer, Decoder::Attention(_)))
        .count();
    println!("attention_kv={kv_mode:?} attention_layers={attention_layers}");
    if let Some(graphs) = &prefill_graphs {
        println!(
            "prefill_rows={PREFILL_ROWS} delta_layers={} suffix_layers={} full_blocks={} tail_tokens={}",
            graphs.iter().flatten().count(),
            graphs.iter().flatten().filter(|layer| layer.suffix.is_some()).count(),
            prompt.len() / PREFILL_ROWS,
            prompt.len() % PREFILL_ROWS,
        );
    }
    let result = run_requests(&mut request, &options, "serial", &mut None);
    drop(request);
    if let Some(graphs) = prefill_graphs {
        for block in graphs.into_iter().rev().flatten() {
            block.close()?;
        }
    }
    head.close()?;
    front.close()?;
    for layer in layer_graphs.into_iter().rev() {
        layer.close()?;
    }
    result
}

fn main() -> ExitCode {
    let arguments: Vec<_> = env::args_os().skip(1).collect();
    if arguments.len() == 1 && arguments[0] == "--help" {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{generate, retained_positions, Batch, Engine, Event, Package, Result, STOP_IDS};

    #[test]
    fn replay_consumes_reference_inputs_even_when_predictions_diverge() {
        #[derive(Default)]
        struct Stub(Vec<u32>);
        impl Engine for Stub {
            fn reset(&mut self) -> Result<()> {
                self.0.clear();
                Ok(())
            }
            fn forward(&mut self, tokens: &[u32], batch: Batch) -> Result<Option<u32>> {
                assert_eq!(batch.position, self.0.len());
                self.0.extend_from_slice(tokens);
                Ok(Some(STOP_IDS[0]))
            }
            fn take_events(&mut self) -> Result<Vec<Event>> {
                unreachable!()
            }
        }
        let mut engine = Stub::default();
        let prompt = [10, 20];
        let greedy = generate(&mut engine, &prompt, 3, 0, None, None).unwrap();
        assert_eq!(greedy.ids, [STOP_IDS[0]]);
        assert_eq!(engine.0, prompt);
        engine.reset().unwrap();
        let replay = generate(&mut engine, &prompt, 3, 0, None, Some(&[30, 40])).unwrap();
        assert_eq!(replay.ids, [STOP_IDS[0]; 3]);
        assert_eq!(engine.0, [10, 20, 30, 40]);
    }

    #[test]
    fn retained_history_requires_exact_ids_and_reconsumes_the_final_prediction() {
        let history = [8, 9, 10, 11];
        assert_eq!(
            retained_positions(Some(&history), &[8, 9, 10, 11, 12]).unwrap(),
            3
        );
        assert!(retained_positions(Some(&history), &[8, 9, 10, 12, 11]).is_err());
        assert!(retained_positions(Some(&history), &[8, 9, 10]).is_err());
        assert!(retained_positions(None, &[8]).is_err());
    }

    pub(super) fn test_manifest() -> String {
        let mut manifest = String::from("specferry-qwen4-c128-v1\tW8A16\n");
        for index in 0..40 {
            let layer = if index % 4 == 3 { "attention" } else { "delta" };
            manifest.push_str(&format!(
                "{layer}\tcard{}\tpre\tintermediate\tpost\n",
                index / 10
            ));
        }
        manifest.push_str("ple\tprojection\ttail\tscales\noutput\tmixer\thead\n");
        manifest
    }

    #[test]
    fn requires_all_layers_and_four_contiguous_card_ranges() {
        let manifest = test_manifest();
        let w8 = Package::parse(&manifest).unwrap();
        assert_eq!(w8.layers.len(), 40);
        assert_eq!(w8.core_for_layer(9), 4);
        let w4_manifest = manifest.replacen("W8A16", "W4A16", 1);
        assert_eq!(Package::parse(&w4_manifest).unwrap().core_for_layer(9), 1);
        assert!(Package::parse(&manifest.replacen("card1", "card0", 1)).is_ok());
        assert!(Package::parse(&manifest.replacen("card2", "card0", 1)).is_err());
        assert!(Package::parse(&manifest.replacen("attention", "delta", 1)).is_err());
    }
}
