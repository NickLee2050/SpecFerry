//! Compose resident graphs after the caller has qualified their placement.
//! Embedding tables stay on disk. Only the requested BF16 rows enter the host hot path.

pub mod gemma;
mod pipeline;
pub mod prefill;
pub mod qwen;
pub mod resident;
pub use pipeline::{QwenPipeline, Schedule};

use super::{
  gemma_inputs, greedy, qwen_delta, AttentionToken, History, TextModel, MOE_WIDTH, PLE_WIDTH,
};
use crate::fp16::from_float;
use crate::graph::Graph;
use crate::qwen4_delta::{DeltaM1, DeltaTeam};
use crate::runtime::generation::{Generation, Mode};
use crate::runtime::tensor::{read_f32, read_words};
use crate::runtime::Result;
use specferry_inference::text::{
  rk1828::{supported_capacity, M1_HEADS},
  GEMMA4_FULL_WIDTH, GEMMA4_SLIDING_WIDTH, QWEN35_ROTARY_WIDTH,
};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

struct Table {
  data: File,
  width: usize,
  scale: f32,
}

impl Table {
  fn embeddings(root: &Path, model: TextModel) -> Result<Self> {
    let family = model.family();
    let dims = family.dimensions();
    let scale = if family.qwen() {
      1.
    } else {
      (dims.hidden as f32).sqrt()
    };
    Self::open(
      &root.join("tables/embed_tokens.bf16"),
      dims.hidden,
      dims.vocabulary,
      scale,
    )
  }

  fn open(path: &Path, width: usize, vocabulary: u32, scale: f32) -> Result<Self> {
    let data = File::open(path)?;
    if data.metadata()?.len() != 2 * width as u64 * vocabulary as u64 {
      return Err(format!("Invalid BF16 table size in {}", path.display()).into());
    }
    Ok(Self { data, width, scale })
  }

  fn lookup(&self, id: u32) -> Result<Vec<u16>> {
    self.rows(&[id], 1)
  }

  // Decode only real rows. Static graph padding stays zero unless the caller replaces it.
  fn rows(&self, ids: &[u32], rows: usize) -> Result<Vec<u16>> {
    if ids.len() > rows {
      return Err("Embedding input exceeds graph rows".into());
    }
    let mut values = Vec::with_capacity(rows * self.width);
    let mut row = vec![0u8; self.width * 2];
    for &id in ids {
      let offset = id as u64 * row.len() as u64;
      self.data.read_exact_at(&mut row, offset)?;
      values.extend(row.chunks_exact(2).map(|pair| {
        let bits = u16::from_le_bytes([pair[0], pair[1]]);
        from_float(f32::from_bits(u32::from(bits) << 16) * self.scale)
      }));
    }
    values.resize(rows * self.width, 0);
    Ok(values)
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
    sliding: bool,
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
}

impl<'a> TextDecoder<'a> {
  /// Keys match the export directories, e.g. layer-03/attention and head0.
  pub fn from_graphs(
    root: &Path,
    model: TextModel,
    capacity: usize,
    graph: impl FnMut(&str) -> Result<&'a Graph>,
  ) -> Result<Self> {
    Self::from_graphs_with_heads(root, model, capacity, M1_HEADS, graph)
  }

  fn from_graphs_with_heads(
    root: &Path,
    model: TextModel,
    capacity: usize,
    head_count: usize,
    mut graph: impl FnMut(&str) -> Result<&'a Graph>,
  ) -> Result<Self> {
    if !supported_capacity(capacity) {
      return Err("Expected C128, C512, C1024 or C2048".into());
    }
    let dims = model.family().dimensions();
    let (count, width, vocabulary) = (dims.layers, dims.hidden, dims.vocabulary);
    let tables = root.join("tables");
    let embeddings = Table::embeddings(root, model)?;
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
    self
      .decoder
      .run(hidden, position, ranged, team, inputs.as_deref())
  }

  /// Explicit greedy policy. Reset is outside request timing. Ranged writes require
  /// exclusive graph ownership across consecutive token steps.
  /// Reuse one CPU team for all recurrent layers in both Prefill and Decode.
  pub fn generate_with_team(
    &mut self,
    prompt: &[u32],
    limit: usize,
    ranged: bool,
    team: Option<&DeltaTeam>,
  ) -> Result<Generation> {
    let policy = self.family.generation_policy(self.capacity)?;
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
    let family = model.family();
    let gemma = !family.qwen();
    let rotary_width = if gemma {
      GEMMA4_FULL_WIDTH
    } else {
      QWEN35_ROTARY_WIDTH
    };
    let global = Rotary::open(&tables.join("full_attention.f16"), rotary_width, capacity)?;
    let local = if gemma {
      Some(Rotary::open(
        &tables.join("sliding_attention.f16"),
        GEMMA4_SLIDING_WIDTH,
        capacity,
      )?)
    } else {
      None
    };
    let mut layers = Vec::with_capacity(range.len());
    let mut history = Vec::with_capacity(range.len());
    for i in range {
      let path = format!("layer-{i:02}");
      let spec = family.layer(i)?;
      if spec.heads == 0 {
        let weights = read_f32(&root.join(&path).join("delta.f32"))?;
        layers.push(Layer::Delta {
          projection: graph(&format!("{path}/projection"))?,
          output: graph(&format!("{path}/output"))?,
          state: if model == TextModel::Qwen35Small {
            DeltaM1::qwen35_08b(&weights)?
          } else {
            DeltaM1::qwen35_9b(&weights)?
          },
        });
        history.push(None);
      } else {
        let owner = spec.owner;
        if owner < start {
          return Err("A shared history producer must belong to the same stage".into());
        }
        history.push(if owner == i {
          Some(History::new(model, i, capacity)?)
        } else {
          None
        });
        layers.push(Layer::Attention {
          graph: graph(&format!("{path}/attention"))?,
          owner,
          sliding: spec.kind == "sliding_attention",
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
        } => qwen_delta(projection, output, state, &hidden, team)?,
        Layer::Attention {
          graph,
          owner,
          sliding,
        } => {
          let rotary = if *sliding {
            self.local.as_ref().ok_or("Missing local rotary table")?
          } else {
            &self.global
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
