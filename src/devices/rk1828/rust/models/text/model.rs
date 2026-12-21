//! Compose resident graphs after the caller has qualified their placement.
//! Embedding tables stay on disk. Only the requested BF16 rows enter the host hot path.

pub mod gemma;
mod pipeline;
pub use pipeline::{QwenPipeline, Schedule};

use super::{
    gemma_inputs, greedy, qwen_delta_with_team, Attention, AttentionToken, History, GEMMA_LAYERS,
    GEMMA_WIDTH, MOE_WIDTH, PLE_WIDTH, QWEN_WIDTH, UNIFIED_WIDTH,
};
use crate::fp16::from_float;
use crate::graph::Graph;
use crate::qwen4_delta::{DeltaM1, DeltaTeam};
use crate::runtime::generation::{Generation, GenerationPolicy, Mode};
use crate::runtime::tensor::{read_f32, read_words};
use crate::runtime::Result;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TextModel {
    Qwen35,
    Gemma4,
    Gemma4Moe,
    Gemma4Unified,
}

impl TextModel {
    fn dimensions(self) -> (usize, usize) {
        match self {
            Self::Qwen35 => (32, QWEN_WIDTH),
            Self::Gemma4 => (GEMMA_LAYERS, GEMMA_WIDTH),
            Self::Gemma4Moe => (30, MOE_WIDTH),
            Self::Gemma4Unified => (48, UNIFIED_WIDTH),
        }
    }

    pub fn layer_count(self) -> usize {
        self.dimensions().0
    }

    pub fn stop_ids(self) -> &'static [u32] {
        match self {
            Self::Qwen35 => &[248046, 248044],
            Self::Gemma4 | Self::Gemma4Moe | Self::Gemma4Unified => &[1, 106, 50],
        }
    }

    pub fn generation_policy(self, capacity: usize) -> Result<GenerationPolicy<'static>> {
        GenerationPolicy::new(self.vocabulary(), self.stop_ids(), capacity)
    }

    pub const fn vocabulary(self) -> u32 {
        match self {
            Self::Qwen35 => 248320,
            Self::Gemma4 | Self::Gemma4Moe | Self::Gemma4Unified => 262144,
        }
    }

    pub(super) fn head_width(self, hidden: usize, slices: usize) -> Result<u32> {
        let (_, expected) = self.dimensions();
        let valid_split = slices == 4 || (self == Self::Gemma4Unified && slices == 8);
        if hidden != expected || !valid_split {
            return Err("Unexpected final hidden width or vocabulary split".into());
        }
        Ok(self.vocabulary() / slices as u32)
    }

    pub fn suppressed_tokens(self) -> &'static [u32] {
        match self {
            Self::Gemma4Unified => &[258882, 258883],
            Self::Gemma4 | Self::Gemma4Moe | Self::Qwen35 => &[],
        }
    }
}

struct Table {
    data: File,
    width: usize,
    scale: f32,
}

impl Table {
    fn open(path: &Path, width: usize, vocabulary: u32, scale: f32) -> Result<Self> {
        let data = File::open(path)?;
        if data.metadata()?.len() != 2 * width as u64 * vocabulary as u64 {
            return Err(format!("Invalid BF16 table size in {}", path.display()).into());
        }
        Ok(Self { data, width, scale })
    }

    fn lookup(&self, id: u32) -> Result<Vec<u16>> {
        let mut row = vec![0u8; self.width * 2];
        let offset = id as u64 * row.len() as u64;
        self.data.read_exact_at(&mut row, offset)?;
        Ok(row
            .chunks_exact(2)
            .map(|pair| {
                let bits = u16::from_le_bytes([pair[0], pair[1]]);
                from_float(f32::from_bits(u32::from(bits) << 16) * self.scale)
            })
            .collect())
    }
}

struct Rotary {
    width: usize,
    values: Vec<u16>,
}

impl Rotary {
    fn open(path: &Path, width: usize, capacity: usize) -> Result<Self> {
        let values = read_words(path)?;
        if values.len() != width * capacity * 2 {
            return Err(format!("Unexpected positions in {}", path.display()).into());
        }
        Ok(Self { width, values })
    }

    fn position(&self, position: usize) -> (&[u16], &[u16]) {
        let start = 2 * self.width * position;
        self.values[start..start + 2 * self.width].split_at(self.width)
    }
}

enum Layer<'a> {
    Attention {
        graph: &'a Graph,
        owner: usize,
        kind: Attention,
    },
    Delta {
        projection: &'a Graph,
        output: &'a Graph,
        state: DeltaM1,
    },
}

/// Borrows an already supervised set of graphs. No device discovery or graph loading here.
pub struct TextDecoder<'a> {
    family: TextModel,
    decoder: Decoder<'a>,
    embeddings: Table,
    ple: Option<(Table, &'a Graph)>,
    heads: Vec<&'a Graph>,
    capacity: usize,
    vocabulary: u32,
}

impl<'a> TextDecoder<'a> {
    /// Keys match the export directories, e.g. layer-03/attention and head0.
    pub fn from_graphs(
        root: &Path,
        model: TextModel,
        capacity: usize,
        graph: impl FnMut(&str) -> Result<&'a Graph>,
    ) -> Result<Self> {
        Self::from_graphs_with_heads(root, model, capacity, 4, graph)
    }

    fn from_graphs_with_heads(
        root: &Path,
        model: TextModel,
        capacity: usize,
        head_count: usize,
        mut graph: impl FnMut(&str) -> Result<&'a Graph>,
    ) -> Result<Self> {
        if !matches!(capacity, 128 | 512 | 1024 | 2048) {
            return Err("Expected C128, C512, C1024 or C2048".into());
        }
        let (count, width) = model.dimensions();
        let vocabulary = model.vocabulary();
        let scale = match model {
            TextModel::Qwen35 => 1.,
            _ => (width as f32).sqrt(),
        };
        let tables = root.join("tables");
        let embeddings = Table::open(&tables.join("embed_tokens.bf16"), width, vocabulary, scale)?;
        let ple = if model == TextModel::Gemma4 {
            Some((
                Table::open(
                    &tables.join("embed_tokens_per_layer.bf16"),
                    PLE_WIDTH * count,
                    vocabulary,
                    1.,
                )?,
                graph("ple")?,
            ))
        } else {
            None
        };
        let decoder = Decoder::load(root, model, capacity, 0..count, &mut graph)?;
        model.head_width(width, head_count)?;
        let heads = (0..head_count)
            .map(|index| graph(&format!("head{index}")))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            family: model,
            decoder,
            embeddings,
            ple,
            heads,
            capacity,
            vocabulary,
        })
    }

    pub fn reset(&mut self) {
        self.decoder.reset();
    }

    fn step(
        &mut self,
        id: u32,
        position: usize,
        ranged: bool,
        team: Option<&DeltaTeam>,
    ) -> Result<Vec<u16>> {
        let hidden = self.embeddings.lookup(id)?;
        let inputs = if let Some((table, graph)) = &self.ple {
            Some(gemma_inputs(graph, &hidden, &table.lookup(id)?)?)
        } else {
            None
        };
        self.decoder
            .run(hidden, position, ranged, team, inputs.as_deref())
    }

    /// Explicit greedy policy. Supply the checkpoint stop IDs. Reset is outside request timing.
    pub fn generate_greedy(
        &mut self,
        prompt: &[u32],
        stop_ids: &[u32],
        limit: usize,
    ) -> Result<Generation> {
        self.generate_with_kv_sync(prompt, stop_ids, limit, false)
    }

    /// Ranged writes require exclusive graph ownership across consecutive token steps.
    pub fn generate_with_kv_sync(
        &mut self,
        prompt: &[u32],
        stop_ids: &[u32],
        limit: usize,
        ranged: bool,
    ) -> Result<Generation> {
        self.generate_with_team(prompt, stop_ids, limit, ranged, None)
    }

    /// Reuse one CPU team for all recurrent layers in both Prefill and Decode.
    pub fn generate_with_team(
        &mut self,
        prompt: &[u32],
        stop_ids: &[u32],
        limit: usize,
        ranged: bool,
        team: Option<&DeltaTeam>,
    ) -> Result<Generation> {
        let policy = GenerationPolicy::new(self.vocabulary, stop_ids, self.capacity)?;
        policy.validate(prompt, Mode::Generate(limit))?;
        self.reset();
        policy.run(prompt, Mode::Generate(limit), 0, |ids, start, _| {
            let mut hidden = Vec::new();
            for (offset, &id) in ids.iter().enumerate() {
                hidden = self.step(id, start + offset, ranged, team)?;
            }
            Ok(Some(greedy(self.family, &self.heads, &hidden)?))
        })
    }
}

struct Decoder<'a> {
    start: usize,
    layers: Vec<Layer<'a>>,
    history: Vec<Option<History>>,
    local: Option<Rotary>,
    global: Rotary,
}

impl<'a> Decoder<'a> {
    fn load(
        root: &Path,
        model: TextModel,
        capacity: usize,
        range: std::ops::Range<usize>,
        mut graph: impl FnMut(&str) -> Result<&'a Graph>,
    ) -> Result<Self> {
        let start = range.start;
        let tables = root.join("tables");
        let gemma = matches!(
            model,
            TextModel::Gemma4 | TextModel::Gemma4Moe | TextModel::Gemma4Unified
        );
        let rotary_width = if gemma { 512 } else { 64 };
        let global = Rotary::open(&tables.join("full_attention.f16"), rotary_width, capacity)?;
        let local = if gemma {
            Some(Rotary::open(
                &tables.join("sliding_attention.f16"),
                256,
                capacity,
            )?)
        } else {
            None
        };
        let mut layers = Vec::with_capacity(range.len());
        let mut history = Vec::with_capacity(range.len());
        for i in range {
            let path = format!("layer-{i:02}");
            if !gemma && i % 4 != 3 {
                let weights = read_f32(&root.join(&path).join("delta.f32"))?;
                layers.push(Layer::Delta {
                    projection: graph(&format!("{path}/projection"))?,
                    output: graph(&format!("{path}/output"))?,
                    state: DeltaM1::qwen35_9b(&weights)?,
                });
                history.push(None);
            } else {
                let (kind, owner) = match model {
                    TextModel::Gemma4Moe => (Attention::moe(i)?, i),
                    TextModel::Gemma4Unified => (Attention::unified(i)?, i),
                    TextModel::Gemma4 => Attention::gemma(i)?,
                    TextModel::Qwen35 => (Attention::Qwen, i),
                };
                if owner < start {
                    return Err("A shared history producer must belong to the same stage".into());
                }
                history.push(if owner == i {
                    Some(History::new(kind, i, capacity)?)
                } else {
                    None
                });
                layers.push(Layer::Attention {
                    graph: graph(&format!("{path}/attention"))?,
                    owner,
                    kind,
                });
            }
        }
        Ok(Self {
            start,
            layers,
            history,
            local,
            global,
        })
    }

    fn reset(&mut self) {
        for layer in &mut self.layers {
            if let Layer::Delta { state, .. } = layer {
                state.reset();
            }
        }
        for bank in self.history.iter_mut().flatten() {
            bank.reset();
        }
    }

    fn run(
        &mut self,
        mut hidden: Vec<u16>,
        position: usize,
        ranged: bool,
        team: Option<&DeltaTeam>,
        inputs: Option<&[u16]>,
    ) -> Result<Vec<u16>> {
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let i = i + self.start;
            hidden = match layer {
                Layer::Delta {
                    projection,
                    output,
                    state,
                } => qwen_delta_with_team(projection, output, state, &hidden, team)?,
                Layer::Attention { graph, owner, kind } => {
                    let rotary = match *kind {
                        Attention::GemmaLocal | Attention::MoeLocal | Attention::UnifiedLocal => {
                            self.local.as_ref().ok_or("Missing local rotary table")?
                        }
                        _ => &self.global,
                    };
                    let (cos, sin) = rotary.position(position);
                    let ple = inputs
                        .as_ref()
                        .map(|rows| &rows[i * PLE_WIDTH..(i + 1) * PLE_WIDTH]);
                    let token = AttentionToken {
                        layer: i,
                        position,
                        hidden: &hidden,
                        cos,
                        sin,
                        ple,
                    };
                    let history = self.history[*owner - self.start]
                        .as_mut()
                        .ok_or("Missing KV producer")?;
                    if graph.port_counts() == (2, 1) {
                        super::rows::step_with_sync(history, graph, token, 1, 1, true, ranged)?
                    } else {
                        history.step_with_sync(graph, token, ranged)?
                    }
                }
            };
        }
        Ok(hidden)
    }
}
