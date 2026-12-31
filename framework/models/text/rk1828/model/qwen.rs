//! Qwen3.5 row replay and generation with shared recurrent state.
//! Wide projections and FFNs can share a multi-shape graph. The CPU advances the
//! original M1 recurrence on valid rows only, including a partially full tail.

mod capacity;
mod history;
mod history_buffer;
pub mod stages;
mod trace;
pub use capacity::HistoryShapes;
pub use history::HistoryMode;

use super::{Decoder, Layer, Table, TextModel};
use crate::graph::Graph;
use crate::qwen4_delta::DeltaTeam;
use crate::runtime::generation::{Generation, Mode, Phase};
use crate::runtime::prefill::PromptPlan;
use crate::runtime::tensor::{read_words, write_words};
use crate::runtime::Result;
use crate::text::{greedy, qwen_delta_rows, rows, AttentionToken};
use history::{History, Plan};
use history_buffer::HistoryBuffer;
use specferry_inference::text::{
  qwen_delta_layer,
  rk1828::{LONG_CAPACITIES, M1_HEADS},
};
use std::collections::BTreeMap;
use std::os::unix::fs::DirBuilderExt;
use std::path::Path;
use std::time::{Duration, Instant};
use trace::{measured, PhaseTimes, Timings};

pub struct QwenRows<'a> {
  model: TextModel,
  handoff: Handoff,
  // Graph inputs outlive logical request resets. Width zero keys a shared
  // allocation across all wide shapes. M1 never borrows these tensors.
  refresh_kv: bool,
  trim_rows: bool,
  transfer: crate::text::DeltaTransfer,
  short_history: bool,
  physical: HistoryShapes,
  written_prefix: BTreeMap<(usize, usize), HistoryBuffer>,
  captured: Option<Vec<u16>>,
  decoder: Decoder<'a>,
  embeddings: Table,
  graphs: &'a BTreeMap<String, Graph>,
  heads: Vec<&'a Graph>,
  team: Option<DeltaTeam>,
  capacity: usize,
  history: Option<History>,
  attention: AttentionMode,
  save_prefix: bool,
  prefix: Option<Checkpoint>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Handoff {
  Separate,
  Residual,
  Pairs,
  Adjacent,
  Adjacent64,
  AdjacentShort,
}

impl Handoff {
  /// Validate placement independently at each width that can borrow.
  pub fn shared_widths(self) -> &'static [usize] {
    match self {
      Self::Separate => &[],
      Self::Residual | Self::Pairs | Self::Adjacent => &[128],
      Self::Adjacent64 => &[64],
      Self::AdjacentShort => &[8, 16, 32, 64, 128],
    }
  }

  /// Placement and execution must agree on every edge between DeltaNet layers.
  pub fn borrows_previous(self, layer: usize) -> bool {
    match self {
      Self::Separate | Self::Residual => false,
      Self::Pairs => layer % 4 == 1,
      Self::Adjacent | Self::Adjacent64 | Self::AdjacentShort => matches!(layer % 4, 1 | 2),
    }
  }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum AttentionMode {
  Wide,
  Serial,
  RetainedSerial,
  SeparateCurrent,
  RepeatCurrentKv,
}

impl AttentionMode {
  fn incremental(
    self,
    position: usize,
    width: usize,
    valid: usize,
    capacity: usize,
    ranged: bool,
  ) -> usize {
    match self {
      Self::Serial => usize::from(ranged) + valid - 1,
      Self::RetainedSerial => usize::from(position > 0) + valid - 1,
      Self::SeparateCurrent | Self::RepeatCurrentKv
        if width > 1 && position > capacity - 2 * width =>
      {
        valid - 1
      }
      Self::SeparateCurrent if width > 1 => usize::from(ranged) + 1,
      _ => usize::from(ranged),
    }
  }
}

/// The first stage embeds the tokens. Later stages own the actual hidden
/// rows, including padding, and regenerate only the small rotary inputs.
struct PromptChunk<'a> {
  position: usize,
  ids: &'a [u32],
  count: usize,
  ranged: bool,
  input: Option<Vec<u16>>,
  // In the first two-stage test only L0's projection may run ahead.
  before_recurrence: Option<std::sync::mpsc::Receiver<()>>,
}

struct Checkpoint {
  rows: usize,
  states: Vec<(Vec<f32>, Vec<f32>)>,
}

impl Checkpoint {
  fn take(decoder: &Decoder<'_>, rows: usize) -> Result<Self> {
    let mut states = Vec::new();
    for layer in &decoder.layers {
      if let Layer::Delta { state, .. } = layer {
        states.push(state.snapshot()?);
      }
    }
    Ok(Self { rows, states })
  }

  fn restore(&self, decoder: &mut Decoder<'_>) -> Result<()> {
    let mut states = self.states.iter();
    for layer in &mut decoder.layers {
      if let Layer::Delta { state, .. } = layer {
        let (conv, recur) = states.next().ok_or("Missing checkpoint layer")?;
        state.restore(conv, recur)?;
      }
    }
    if states.next().is_some() {
      return Err("Extra checkpoint layer".into());
    }
    for h in decoder.history.iter_mut().flatten() {
      h.cache.truncate(self.rows)?;
    }
    Ok(())
  }
}

#[derive(Default)]
pub struct Usage {
  pub wide_blocks: usize,
  // The request planner can split a nominal M128 block into one or two M64 calls.
  pub m64_blocks: usize,
  pub m128_blocks: usize,
  pub wide_rows: usize,
  pub single_rows: usize,
  pub decode_rows: usize,
  pub incremental_updates: usize,
  pub second_wait: Option<Duration>,
  pub history_status: &'static str,
  pub reused: usize,
  pub computed_rows: usize,
  pub committed_rows: usize,
  pub padded_rows: usize,
  pub fixed_history: bool,
  saved: Duration,
  restored: Duration,
  checkpoint_rows: usize,
  timings: Option<Timings>,
}

/// One owner of a conversation, including the last prediction not yet in KV.
/// Both runners use the same M128 prompt planner and two-row M1 tail.
pub trait DialogueModel {
  fn turn(
    &mut self,
    prompt: &[u32],
    mode: Mode<'_>,
    history: HistoryMode,
    trace: bool,
  ) -> Result<(Generation, Usage)>;
  fn save_state(&self, dir: &Path) -> Result<()>;
}

impl DialogueModel for QwenRows<'_> {
  fn turn(
    &mut self,
    prompt: &[u32],
    mode: Mode<'_>,
    history: HistoryMode,
    trace: bool,
  ) -> Result<(Generation, Usage)> {
    self.run(prompt, mode, (128, 2), Some(history), trace)
  }

  fn save_state(&self, dir: &Path) -> Result<()> {
    self.write_history_snapshot(dir)
  }
}

impl Usage {
  fn record(&mut self, phase: Phase, width: usize, valid: usize, updates: usize) {
    self.incremental_updates += updates;
    self.padded_rows += width - valid;
    if width > 1 {
      self.wide_blocks += 1;
      self.m64_blocks += usize::from(width == 64);
      self.m128_blocks += usize::from(width == 128);
      self.wide_rows += valid;
    } else if phase == Phase::Decode {
      self.decode_rows += 1;
    } else {
      self.single_rows += 1;
    }
  }
}

impl<'a> QwenRows<'a> {
  pub fn new(
    root: &Path,
    model: TextModel,
    capacity: usize,
    range: std::ops::Range<usize>,
    graphs: &'a BTreeMap<String, Graph>,
  ) -> Result<Self> {
    if !model.family().qwen()
      || range.is_empty()
      || range.end > model.family().dimensions().layers
      || !LONG_CAPACITIES.contains(&capacity)
    {
      return Err("Invalid Qwen3.5 row plan".into());
    }
    let full = range == (0..model.family().dimensions().layers);
    let get = |name: &str| -> Result<&Graph> {
      graphs
        .get(&format!("m1/{name}"))
        .ok_or_else(|| format!("Missing {name}").into())
    };
    let decoder = Decoder::load(root, model, capacity, range, get)?;
    let embeddings = Table::embeddings(root, model)?;
    let heads = if full {
      (0..M1_HEADS)
        .map(|i| get(&format!("head{i}")))
        .collect::<Result<Vec<_>>>()?
    } else {
      Vec::new()
    };
    Ok(Self {
      model,
      captured: None,
      handoff: Handoff::Separate,
      refresh_kv: false,
      trim_rows: false,
      transfer: Default::default(),
      short_history: false,
      physical: HistoryShapes::default(),
      written_prefix: BTreeMap::new(),
      decoder,
      embeddings,
      graphs,
      heads,
      capacity,
      history: None,
      attention: AttentionMode::Wide,
      save_prefix: false,
      prefix: None,
      team: DeltaTeam::for_decode(4)?,
    })
  }

  /// Set once before executing any chunks. Rebinding a live cache is unsafe.
  pub fn with_attention(mut self, mode: AttentionMode) -> Self {
    self.attention = mode;
    self
  }

  pub fn trim_rows(&mut self, enabled: bool) -> Result<()> {
    if enabled
      && (self.model != TextModel::Qwen35
        || self.capacity != 2048
        || self.attention != AttentionMode::RepeatCurrentKv)
    {
      return Err("Tail reads require the Qwen3.5-9B C2048 repeated KV bank".into());
    }
    self.trim_rows = enabled;
    Ok(())
  }

  pub fn use_block_delta(&mut self) -> Result<()> {
    self
      .team
      .as_mut()
      .ok_or("Missing DeltaNet workers")?
      .block_prefill = true;
    Ok(())
  }

  pub fn set_prefill_kernel(&mut self, kernel: stages::BlockKernel) -> Result<()> {
    self.use_block_delta()?;
    self
      .team
      .as_mut()
      .ok_or("Missing DeltaNet workers")?
      .set_block_kernel(kernel)?;
    Ok(())
  }

  /// Keep one complete prompt block boundary across turns. The already
  /// appended KV prefix is immutable, so only recurrent state needs copying.
  pub fn enable_prefix_checkpoint(&mut self) {
    self.save_prefix = true;
  }

  /// Use captured FP16 inputs for a contiguous decoder interval. The caller
  /// supplies row indices to replay instead of vocabulary IDs.
  pub fn captured_rows(&mut self, path: &Path) -> Result<usize> {
    if !self.heads.is_empty() {
      return Err("Captured rows are for replay only".into());
    }
    let rows = read_words(path)?;
    let width = self.embeddings.width;
    let count = rows.len() / width;
    if count < 2
      || count > self.capacity
      || rows.len() != count * width
      || rows.iter().any(|v| *v & 0x7c00 == 0x7c00)
    {
      return Err("Invalid capture size or non-finite hidden row".into());
    }
    self.captured = Some(rows);
    Ok(count)
  }

  fn chunk(
    &mut self,
    position: usize,
    ids: &[u32],
    count: usize,
    ranged: bool,
    audit: Option<&Path>,
    timing: Option<&mut PhaseTimes>,
  ) -> Result<Vec<u16>> {
    let frame = PromptChunk {
      position,
      ids,
      count,
      ranged,
      input: None,
      before_recurrence: None,
    };
    let hidden = self.run_chunk(frame, audit, timing)?;
    let width = self.embeddings.width;
    Ok(hidden[(ids.len() - 1) * width..ids.len() * width].to_vec())
  }

  fn run_chunk(
    &mut self,
    block: PromptChunk<'_>,
    audit: Option<&Path>,
    mut timing: Option<&mut PhaseTimes>,
  ) -> Result<Vec<u16>> {
    let PromptChunk {
      position,
      ids,
      count,
      ranged,
      input,
      mut before_recurrence,
    } = block;
    let begin = timing.is_some().then(Instant::now);
    let width = self.embeddings.width;
    let valid = ids.len();
    if valid == 0 || valid > count || count > self.capacity.saturating_sub(position) {
      return Err("Prompt chunk exceeds available rows".into());
    }
    let mut hidden = match (input, &self.captured) {
      (Some(input), _) if input.len() == count * width => input,
      (Some(_), _) => return Err("Incompatible Qwen stage width".into()),
      (None, None) => self.embeddings.rows(ids, count)?,
      (None, Some(capture)) => {
        let mut hidden = vec![0; count * width];
        for (&id, dst) in ids.iter().zip(hidden.chunks_exact_mut(width)) {
          let start = id as usize * width;
          dst.copy_from_slice(
            capture
              .get(start..start + width)
              .ok_or("Missing captured row")?,
          );
        }
        hidden
      }
    };
    let rotary = self.decoder.global.width;
    let mut cos = vec![0; rotary * count];
    let mut sin = vec![0; rotary * count];
    for i in 0..valid {
      let (c, s) = self.decoder.global.position(position + i);
      cos[i * rotary..(i + 1) * rotary].copy_from_slice(c);
      sin[i * rotary..(i + 1) * rotary].copy_from_slice(s);
    }
    if let (Some(start), Some(times)) = (begin, timing.as_deref_mut()) {
      times.inputs += start.elapsed();
    }
    // An output may be borrowed only until the next layer on this same stage.
    // Always read and validate all live rows, including those borrowed on device.
    let mut previous_output = None;
    for (index, layer) in self.decoder.layers.iter_mut().enumerate() {
      let i = self.decoder.start + index;
      let source = previous_output.take();
      let capacity = if self.short_history && matches!(layer, Layer::Attention { .. }) {
        self.physical.choose(i, count, position, self.capacity)
      } else {
        self.capacity
      };
      let part = |key: &str| -> Result<&Graph> {
        if count > 1 {
          if let Some(graph) = self.graphs.get(&format!("multi/layer-{i:02}/{key}")) {
            use crate::graph::TensorLayout;
            let (name, cols) = if key == "attention" {
              ("bundle", width + rotary * 2 + capacity)
            } else {
              ("hidden", width)
            };
            let id = graph.find_shape(
              name,
              false,
              TensorLayout::Undefined,
              &[1, count as u32, cols as u32],
            )?;
            let start = audit.map(|_| Instant::now());
            graph.select_shape(id)?;
            if let Some(start) = start {
              println!(
                "shape_layer={i} part={key} position={position} width={count} select_us={}",
                start.elapsed().as_micros()
              );
            }
            return Ok(graph);
          }
        }
        self
          .graphs
          .get(&format!("m{count}/layer-{i:02}/{key}"))
          .ok_or_else(|| format!("Missing M{count} L{i} {key}").into())
      };
      let module = timing.as_deref_mut().map(|times| match layer {
        Layer::Attention { .. } => &mut times.attention,
        Layer::Delta { .. } => &mut times.delta,
      });
      hidden = measured(module, || -> Result<_> {
        Ok(match layer {
          // Layer 8 in the small model is serial. It must update the same state
          // as the next wide layer without advancing over padding.
          Layer::Delta {
            projection,
            output,
            state,
          } if self.model == TextModel::Qwen35Small && i == 8 => {
            let mut result = vec![0; hidden.len()];
            for (input, dst) in hidden
              .chunks_exact(width)
              .zip(result.chunks_exact_mut(width))
              .take(valid)
            {
              dst.copy_from_slice(&qwen_delta_rows(
                projection,
                output,
                state,
                input,
                (1, 1),
                self.team.as_ref(),
                None,
              )?);
            }
            result
          }
          Layer::Delta { state, .. } => {
            use crate::text::DeltaInput;
            let output = part("output")?;
            let input = if !self.handoff.shared_widths().contains(&count) {
              DeltaInput::Separate
            } else {
              if valid == count && self.handoff.borrows_previous(i + 1) {
                previous_output = Some(output);
              }
              source.map_or(DeltaInput::Shared(output), DeltaInput::Previous)
            };
            let block = crate::text::project_delta(
              part("projection")?,
              &hidden,
              count,
              valid,
              input,
              self.trim_rows,
              self.transfer,
            )?;
            if let Some(done) = before_recurrence.take() {
              done
                .recv()
                .map_err(|_| "Previous prompt block did not finish")?;
            }
            crate::text::finish_delta_rows(
              block,
              output,
              state,
              &hidden,
              self.team.as_ref(),
              audit.filter(|_| i == 0).map(|dir| (dir, position)),
            )?
          }
          Layer::Attention { graph, .. } => {
            let h = self.decoder.history[index]
              .as_mut()
              .ok_or("Missing Qwen KV state")?;
            let isolated = matches!(
              self.attention,
              AttentionMode::SeparateCurrent | AttentionMode::RepeatCurrentKv
            );
            let mut step = |first: usize, rows: usize, live: usize, graph: &Graph| {
              let end = first + rows;
              rows::step_with_sync(
                h,
                graph,
                AttentionToken {
                  layer: i,
                  position: position + first,
                  hidden: &hidden[first * width..end * width],
                  cos: &cos[first * rotary..end * rotary],
                  sin: &sin[first * rotary..end * rotary],
                  ple: None,
                },
                rows,
                live,
                true,
                first > 0
                  || (ranged && !(isolated && count > 1))
                  || (self.attention == AttentionMode::RetainedSerial && position > 0),
              )
            };
            if isolated && count > 1 && position <= self.capacity - 2 * count {
              let graph = part("attention")?;
              let token = AttentionToken {
                layer: i,
                position,
                hidden: &hidden,
                cos: &cos,
                sin: &sin,
                ple: None,
              };
              if self.attention == AttentionMode::RepeatCurrentKv {
                let key = (i, if graph.shape_count() > 1 { 0 } else { count });
                let slots = capacity - 2 * count;
                // Forget the bound on error. The suffix remains zero because
                // only rows preceding this block are ever copied to this port.
                let buffer = self.written_prefix.remove(&key).unwrap_or_default();
                // A larger input may expose an older, longer suffix. Replace it
                // together with the last block, preserving all common live rows.
                let dirty = buffer.required(slots, ranged, self.refresh_kv);
                let output = rows::repeat_with_prefix(
                  h,
                  graph,
                  token,
                  count,
                  valid,
                  rows::RepeatSync {
                    capacity,
                    ranged,
                    dirty,
                    audit: audit.is_some(),
                    trim: self.trim_rows,
                  },
                )?;
                self
                  .written_prefix
                  .insert(key, buffer.written(slots, position));
                output
              } else {
                rows::separate_current(h, graph, token, count, valid, ranged)?
              }
            } else if self.attention != AttentionMode::Wide && count > 1 {
              // At capacity the separate-current layout has no spare input
              // slots. Switch to the M1 graph with a fresh copy of the prefix.
              let mut result = vec![0; hidden.len()];
              for (j, dst) in result.chunks_exact_mut(width).take(valid).enumerate() {
                dst.copy_from_slice(&step(j, 1, 1, graph)?);
              }
              result
            } else {
              step(0, count, valid, part("attention")?)?
            }
          }
        })
      })?;
      if let Some(dir) = audit {
        // Keep tracing outside timed runs. Save only committed rows.
        crate::text::write_audit(
          &dir.join(format!("l{i}-p{position}.f16")),
          &hidden[..valid * width],
        )?;
        if hidden[valid * width..].iter().any(|&x| x != 0) {
          return Err("Invalid rows survived a block".into());
        }
      }
    }
    Ok(hidden)
  }

  fn snapshot(&self, dir: &Path, expected: usize) -> Result<()> {
    for (index, layer) in self.decoder.layers.iter().enumerate() {
      let i = self.decoder.start + index;
      match layer {
        Layer::Delta { state, .. } => {
          let (conv, recur) = state.snapshot()?;
          for (kind, data) in [("conv", conv), ("recur", recur)] {
            if !data.iter().all(|v| v.is_finite()) {
              return Err("Non-finite DeltaNet state".into());
            }
            write_words(
              &dir.join(format!("l{i}-{kind}.f32")),
              &data,
              f32::to_le_bytes,
            )?;
          }
        }
        Layer::Attention { .. } => {
          let h = self.decoder.history[index]
            .as_ref()
            .ok_or("Missing Qwen history")?;
          let kv = h.snapshot_kv(expected)?;
          write_words(&dir.join(format!("l{i}-kv.f16")), &kv, u16::to_le_bytes)?;
        }
      }
    }
    Ok(())
  }

  /// Evaluate an identical prompt and forced first append, without a vocabulary head.
  pub fn replay(
    &mut self,
    prompt: &[u32],
    next: u32,
    count: usize,
    audit: Option<&Path>,
  ) -> Result<(Duration, Duration, Vec<u16>)> {
    self.history = None;
    self.prefix = None;
    self
      .model
      .generation_policy(self.capacity)?
      .validate(prompt, Mode::Forced(&[next]))?;
    let plan = PromptPlan::new(prompt.len(), count, 0, self.capacity)?;
    self.decoder.reset();
    let start = Instant::now();
    for (position, ids, _) in plan.chunks(0, prompt) {
      self.chunk(
        position,
        ids,
        count,
        plan.incremental(position, count > 1),
        audit,
        None,
      )?;
    }
    let elapsed = start.elapsed();
    if let Some(dir) = audit {
      self.snapshot(dir, prompt.len())?;
    }
    let append = Instant::now();
    let output = self.chunk(
      prompt.len(),
      &[next],
      1,
      plan.incremental(prompt.len(), count > 1),
      audit,
      None,
    )?;
    let duration = append.elapsed();
    if let Some(dir) = audit {
      let dir = dir.join("append");
      std::fs::create_dir(&dir)?;
      self.snapshot(&dir, prompt.len() + 1)?;
    }
    Ok((elapsed, duration, output))
  }

  pub fn generate(
    &mut self,
    prompt: &[u32],
    limit: usize,
    count: usize,
    tail: usize,
  ) -> Result<(Generation, Usage)> {
    self.run(prompt, Mode::Generate(limit), (count, tail), None, false)
  }

  /// A Reset starts each conversation. Later calls take the full new template
  /// including the actual earlier answer. Only the same decoder may continue.
  pub fn generate_with_history(
    &mut self,
    prompt: &[u32],
    limit: usize,
    count: usize,
    tail: usize,
    mode: HistoryMode,
    trace: bool,
  ) -> Result<(Generation, Usage)> {
    self.run(
      prompt,
      Mode::Generate(limit),
      (count, tail),
      Some(mode),
      trace,
    )
  }

  /// Untimed fixed-history preparation. Do not sample a token at this boundary.
  pub fn prime_history(&mut self, ids: &[u32], count: usize, tail: usize) -> Result<()> {
    self.run(
      ids,
      Mode::Prefix,
      (count, tail),
      Some(HistoryMode::Reset),
      false,
    )?;
    Ok(())
  }

  /// Export one completed state outside request timing. Never overwrite an older snapshot.
  pub fn write_history_snapshot(&self, dir: &Path) -> Result<()> {
    let history = self.history.as_ref().ok_or("No completed Qwen history")?;
    self.check_position(history.committed())?;
    std::fs::DirBuilder::new().mode(0o700).create(dir)?;
    self.snapshot(dir, history.committed())?;
    history.save(dir)
  }

  fn check_position(&self, position: usize) -> Result<()> {
    if self.decoder.start != 0
      || self.decoder.layers.len() != self.model.family().dimensions().layers
    {
      return Err("Incomplete Qwen decoder state".into());
    }
    self.check_local_position(position)
  }

  fn check_local_position(&self, position: usize) -> Result<()> {
    if self.decoder.history.len() != self.decoder.layers.len() {
      return Err("Incomplete Qwen layer history".into());
    }
    for (index, layer) in self.decoder.layers.iter().enumerate() {
      let i = self.decoder.start + index;
      match (layer, &self.decoder.history[index]) {
        (Layer::Delta { .. }, None) if qwen_delta_layer(i) => {}
        (
          Layer::Attention {
            owner,
            sliding: false,
            ..
          },
          Some(bank),
        ) if !qwen_delta_layer(i)
          && *owner == i
          && bank.model == self.model
          && bank.layer == self.model.family().layer(i)?
          && bank.capacity == self.capacity
          && bank.cache.occupied() == position => {}
        _ => return Err(format!("Qwen L{i} history does not match position {position}").into()),
      }
    }
    Ok(())
  }

  fn run(
    &mut self,
    prompt: &[u32],
    mode: Mode<'_>,
    (count, tail): (usize, usize),
    history_mode: Option<HistoryMode>,
    trace: bool,
  ) -> Result<(Generation, Usage)> {
    // Discard the right to continue before any fallible operation. A failed
    // chunk may have changed some layers even if its outputs were not returned.
    let previous = self.history.take();
    let mut saved = self.prefix.take();
    if self.heads.len() != M1_HEADS {
      return Err("Generation requires all layers and head slices".into());
    }
    let policy = self.model.generation_policy(self.capacity)?;
    policy.validate(prompt, mode)?;
    if history_mode.is_some() {
      if self.model != TextModel::Qwen35 || self.capacity != 2048 || count != 128 {
        return Err("Qwen history requires the 9B C2048 M128 row deployment".into());
      }
      if matches!(mode, Mode::Generate(limit) if limit > self.capacity - prompt.len()) {
        return Err("Qwen conversation exceeds the context".into());
      }
    }
    let (mut plan, restore) = Plan::with_checkpoint(
      previous,
      saved.as_ref().map(|point| point.rows),
      history_mode.unwrap_or(HistoryMode::Reset),
      prompt,
      count,
      tail,
      self.capacity,
    )?;
    if plan.reused == 0 {
      self.decoder.reset();
      saved = None;
    }
    if history_mode.is_some() && !restore {
      self.check_position(plan.reused)?;
    }
    let checkpoint_rows = if self.save_prefix && history_mode.is_some() {
      Plan::checkpoint_rows(prompt, count)
    } else {
      0
    };
    let mut timings = trace.then(Timings::default);
    let mut usage = Usage {
      history_status: plan.status,
      reused: plan.reused,
      fixed_history: plan.fixed,
      ..Usage::default()
    };
    let attention_layers = self.decoder.history.iter().flatten().count();
    let mut second_ready = None;
    let result = policy.run(prompt, mode, plan.reused, |input, start, phase| {
      if restore && phase == Phase::Prefill {
        let begin = Instant::now();
        let point = saved.as_ref().ok_or("No matching saved state")?;
        point.restore(&mut self.decoder)?;
        self.check_position(start)?;
        usage.restored = begin.elapsed();
        usage.history_status = "checkpoint";
      }
      let mut timing = timings.as_mut().map(|trace| match phase {
        Phase::Prefill => &mut trace.prefill,
        Phase::Decode => &mut trace.decode,
      });
      let last = plan.consume(input, start, phase, |position, ids, width, ranged| {
        let hidden = self.chunk(position, ids, width, ranged, None, timing.as_deref_mut())?;
        if phase == Phase::Prefill && position + ids.len() == checkpoint_rows {
          let begin = Instant::now();
          self.check_position(checkpoint_rows)?;
          drop(saved.take());
          saved = Some(Checkpoint::take(&self.decoder, checkpoint_rows)?);
          usage.saved = begin.elapsed();
        }
        let n = self
          .attention
          .incremental(position, width, ids.len(), self.capacity, ranged);
        usage.record(phase, width, ids.len(), n * attention_layers);
        Ok(hidden)
      })?;
      if mode == Mode::Prefix {
        return Ok(None);
      }
      let id = measured(timing.map(|times| &mut times.head), || {
        greedy(self.model, &self.heads, &last)
      })?;
      if phase == Phase::Decode && second_ready.is_none() {
        second_ready = Some(Instant::now());
        if let Some(trace) = &mut timings {
          trace.first_decode = trace.decode.clone();
        }
      }
      Ok(Some(id))
    })?;
    usage.timings = timings;
    usage.second_wait = second_ready.map(|at| at.duration_since(result.started_at) - result.ttft);
    usage.committed_rows = plan.committed;
    usage.computed_rows = usage.wide_rows + usage.single_rows;
    if history_mode.is_some() {
      self.check_position(usage.committed_rows)?;
      self.history = Some(History::completed(
        prompt,
        &result.ids,
        plan.blocks,
        result.stop_reason,
        plan.fixed,
      )?);
      usage.checkpoint_rows = saved.as_ref().map_or(0, |point| point.rows);
      self.prefix = saved;
    }
    Ok((result, usage))
  }
}
