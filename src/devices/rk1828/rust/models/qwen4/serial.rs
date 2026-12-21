//! Serial reference runner including the optional M8 Prefill bank.
use super::assets::InputAssets;
use super::diagnostics::Event;
use super::layers::{
    read_prefill_placement, Decoder, LayerGraphs, PrefillGraphs, PrefillPlacement,
};
use super::package::{Package, LAYERS, PLE_BEFORE_LAYER};
use super::requests::{run_requests, Batch, Engine};
use super::resident::{FrontGraphs, HeadGraphs};
use super::stage::{reset_layers, Front, Head, KvCommit, Stage};
use super::{Options, Result};
use specferry_rk1828::qwen4_delta_layer::PREFILL_ROWS;
use specferry_rk1828::qwen4_inputs::{HIDDEN_BYTES, PLE_BYTES};
use std::ops::Range;
use std::path::Path;
use std::time::Instant;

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
                    KvCommit::Inline,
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

pub(super) fn run(
    package: &Package<'_>,
    root: &Path,
    assets: &InputAssets,
    options: &Options<'_>,
    prepare: Instant,
) -> Result<()> {
    let kv_mode = options.kv;
    let prefill = options.prefill;
    let prefill_suffix = options.suffix;
    let prompt = &options.turns[0];
    let layer_graphs = package
        .layers
        .iter()
        .enumerate()
        .map(|(index, layer)| LayerGraphs::load(layer, root, package.core_for_layer(index)))
        .collect::<Result<Vec<_>>>()?;
    let front = FrontGraphs::load(package, root, false)?;
    let head = HeadGraphs::load(package, root)?;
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
        assets,
        ranges: package.ranges(),
        front: front.bind(assets, options.device_ple_history)?,
        layers: layer_graphs
            .iter()
            .enumerate()
            .map(|(index, graphs)| {
                let prefill = prefill_graphs
                    .as_ref()
                    .and_then(|bank| bank[index].as_ref());
                graphs
                    .bind(package.policy.capacity(), prefill, options)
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
    let result = run_requests(&mut request, package.policy, options, "serial", &mut None);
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
