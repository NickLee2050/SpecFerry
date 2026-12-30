//! Causal Gemma4 and Qwen3.5 chunks. Producers append the block inside the
//! graph. Shared readers see the same block in its final host cache positions.

use super::{
  read, Attention, AttentionToken, History, GEMMA_WIDTH, LANES, PLE_WIDTH, UNIFIED_WIDTH,
};
use crate::fp16::from_float;
use crate::graph::{Graph, TensorLayout};
use crate::runtime::Result;
use std::ops::Range;

/// E4B C128 accepts the original pilot widths. The longer contexts use a
/// packed one-row bank and a separate M128 bank with unpacked shared readers.
pub fn e4b_rows(capacity: usize, rows: usize) -> bool {
  matches!(
    (capacity, rows),
    (128, 1 | 16 | 48 | 64) | (512 | 1024 | 2048, 1 | 128)
  )
}

/// Only the bank marker can distinguish the two equal-sized output layouts.
pub fn repeat_layout(root: &std::path::Path) -> Result<bool> {
  let file = root.join("attention.tsv");
  if !file.try_exists()? {
    return Ok(false);
  }
  if std::fs::read_to_string(file)?.trim() != "repeat-current-kv-v1" {
    return Err("Unknown attention layout".into());
  }
  Ok(true)
}

struct Chunk {
  window: usize,
  position: usize,
  rows: usize,
  valid: usize,
  width: usize,
  shared: bool,
  capacity: usize,
  heads: usize,
  hidden: usize,
}

impl Chunk {
  fn new(history: &History, token: &AttentionToken<'_>, rows: usize, valid: usize) -> Result<Self> {
    Self::with_query_shape(history, token, rows, valid, false)
  }

  fn with_query_shape(
    history: &History,
    token: &AttentionToken<'_>,
    rows: usize,
    valid: usize,
    joint: bool,
  ) -> Result<Self> {
    let position = token.position;
    let shared = token.layer != history.owner;
    let (heads, width) = history.kind.dimensions();
    let capacity = history.capacity;
    // The Qwen rotary table covers only 64 of 256 channels.
    let shape = match history.kind {
      Attention::QwenSmall if token.layer < 24 && token.layer % 4 == 3 => {
        Some((super::SMALL_WIDTH, 64))
      }
      Attention::Qwen if token.layer < 32 && token.layer % 4 == 3 => Some((super::QWEN_WIDTH, 64)),
      Attention::MoeLocal | Attention::MoeGlobal
        if Attention::moe(token.layer)? == history.kind =>
      {
        Some((super::MOE_WIDTH, width))
      }
      _ => None,
    };
    if let Some((hidden, rotary)) = shape {
      let supported = match history.kind {
        Attention::Qwen | Attention::QwenSmall => {
          (matches!(rows, 1 | 32 | 64 | 128) && matches!(capacity, 512 | 1024 | 2048))
            || (matches!(rows, 8 | 16)
              && matches!(history.kind, Attention::Qwen)
              && capacity == 2048)
        }
        _ => rows == 1 && capacity == 512,
      };
      if shared
        || !supported
        || !(1..=rows).contains(&valid)
        || position > capacity - rows
        || position % rows != 0
        || history.cache.occupied() != position
        || token.hidden.len() != hidden * rows
        || token.sin.len() != rotary * rows
        || token.cos.len() != rotary * rows
        || token.ple.is_some()
      {
        return Err("Invalid grouped attention history or rows".into());
      }
      return Ok(Self {
        window: history.kind.window(capacity),
        position,
        rows,
        valid,
        width,
        shared,
        capacity,
        heads,
        hidden,
      });
    }
    let unified = matches!(
      history.kind,
      Attention::UnifiedLocal | Attention::UnifiedGlobal
    );
    let (kind, owner) = if unified {
      (Attention::unified(token.layer)?, token.layer)
    } else {
      Attention::gemma(token.layer)?
    };
    let hidden = if unified { UNIFIED_WIDTH } else { GEMMA_WIDTH };
    let valid_shape = if unified {
      capacity >= 512 && matches!(rows, 1 | 64 | 128)
    } else {
      e4b_rows(capacity, rows) || (joint && capacity == 2048 && matches!(rows, 32 | 64))
    };
    if (kind, owner) != (history.kind, history.owner)
      || !valid_shape
      || !(1..=rows).contains(&valid)
      || position > capacity - rows
      || position % rows != 0
      || history.cache.occupied() != position + if shared { valid } else { 0 }
    {
      return Err("Incompatible Gemma chunk or out-of-order KV history".into());
    }
    if token.hidden.len() != rows * hidden
      || token.sin.len() != rows * width
      || token.cos.len() != rows * width
      || token.ple.map(<[u16]>::len) != (!unified).then_some(rows * PLE_WIDTH)
    {
      return Err("Unexpected Gemma chunk inputs".into());
    }
    Ok(Self {
      window: kind.window(capacity),
      position,
      rows,
      valid,
      width,
      shared,
      capacity,
      heads,
      hidden,
    })
  }

  fn slots(&self) -> usize {
    if self.shared {
      self.capacity
    } else {
      self.capacity - self.rows
    }
  }

  fn shorten(&mut self, kind: Attention, capacity: usize) -> Result<()> {
    if kind != Attention::Qwen
      || !matches!(capacity, 512 | 1024 | 2048)
      || capacity > self.capacity
      || !matches!(self.rows, 32 | 64 | 128)
      || self.position > capacity - 2 * self.rows
    {
      return Err("Incompatible Qwen attention profile".into());
    }
    // Do not shorten the logical KV cache, absolute positions or causal window.
    self.capacity = capacity;
    Ok(())
  }

  fn sync_words(&self, ranged: bool) -> Range<usize> {
    let stripe = self.width * LANES;
    let rows = if !ranged || self.position == 0 {
      0..self.slots()
    } else if self.shared {
      self.position..self.position + self.valid
    } else {
      self.position - self.rows..self.position
    };
    rows.start * stripe..rows.end * stripe
  }

  /// A known-zero suffix belongs to one physical graph input. Even when
  /// starting over, only the old or new nonzero prefix can need replacement.
  /// None means that the device buffer has not been fully initialized yet.
  fn refresh_words(&self, slots: usize, ranged: bool, dirty: Option<usize>) -> Range<usize> {
    if ranged && self.position != 0 {
      let mut range = self.sync_words(true);
      if let Some(end) = dirty {
        range.end = range.end.max(end.min(slots) * self.width * LANES);
      }
      return range;
    }
    // A shared reader consumes the producer's current block in its history port.
    let live = self.position + if self.shared { self.valid } else { 0 };
    let end = dirty.unwrap_or(slots).max(live).min(slots);
    0..end * self.width * LANES
  }

  fn mask(&self) -> Vec<u16> {
    let _mask_encoding = crate::timing::Activity::Encoder.start();
    let mut mask = vec![from_float(-10_000.); self.rows * self.capacity];
    let current = if self.shared {
      self.position
    } else {
      self.slots()
    };
    for (index, row) in mask.chunks_exact_mut(self.capacity).enumerate() {
      // Padded queries still need a nonempty softmax. They never write history.
      let visible = (index + 1).min(self.valid);
      // The producer appends at a fixed offset. Window expiry depends
      // on the logical query, never the physical position of that append.
      let first = (self.position + visible).saturating_sub(self.window);
      row[first..self.position].fill(0);
      row[current..current + visible].fill(0);
    }
    mask
  }

  fn write_history(
    &self,
    history: &History,
    graph: &Graph,
    packed: bool,
    ranged: bool,
  ) -> Result<()> {
    self.write_slots(history, graph, packed, ranged, self.slots(), None)
  }

  fn write_slots(
    &self,
    history: &History,
    graph: &Graph,
    packed: bool,
    ranged: bool,
    slots: usize,
    dirty: Option<usize>,
  ) -> Result<()> {
    let range = self.refresh_words(slots, ranged, dirty);
    self.write_history_range(history, graph, packed, ranged, slots, range)
  }

  fn write_history_range(
    &self,
    history: &History,
    graph: &Graph,
    packed: bool,
    ranged: bool,
    slots: usize,
    range: Range<usize>,
  ) -> Result<()> {
    let (keys, values, _) = history.cache.inputs()?;
    let partial = range.len() < slots * self.width * LANES;
    let byte_offset = range.start * 2;
    let shape = [1, 1, slots as u32, self.width as u32, LANES as u32];
    let send = |name: &str, data: &[u16]| -> Result<()> {
      let port = graph.bind_fp16_tensor(name, false, TensorLayout::Nc1hwc2, &shape)?;
      if data.is_empty() {
        return Ok(());
      }
      if partial || (ranged && self.position != 0) {
        port.write_range(byte_offset, data)?;
      } else {
        port.write(data)?;
      }
      Ok(())
    };
    if packed && history.cache.occupied() == 0 {
      // Both reset banks contain only zeros. Either one already has the
      // exact blocked size of the combined input.
      send("history", &keys[range])?;
    } else if packed {
      send(
        "history",
        &pack_history(&keys[range.clone()], &values[range], self.heads),
      )?;
    } else {
      send("key", &keys[range.clone()])?;
      send("value", &values[range])?;
    }
    Ok(())
  }

  fn isolated_mask(&self, block_start: usize) -> Vec<u16> {
    let _mask_encoding = crate::timing::Activity::Encoder.start();
    let mut mask = vec![from_float(-10_000.); self.rows * self.capacity];
    for (i, row) in mask.chunks_exact_mut(self.capacity).enumerate() {
      // The graph exposes the same new K/V twice. Earlier queries from this
      // block use the first copy and the current query only the second.
      let q = i.min(self.valid - 1);
      let first = (self.position + q + 1).saturating_sub(self.window);
      row[first..self.position].fill(0);
      row[block_start..block_start + q].fill(0);
      row[self.slots() + q] = 0;
    }
    mask
  }

  fn write_inputs(
    &self,
    token: &AttentionToken<'_>,
    graph: &Graph,
    packed: bool,
    mask: Vec<u16>,
  ) -> Result<()> {
    let mut inputs = vec![
      ("hidden", token.hidden),
      ("cos", token.cos),
      ("sin", token.sin),
    ];
    if let Some(ple) = token.ple {
      inputs.push(("ple", ple));
    }
    if packed {
      let width = self.hidden
        + 2 * token.cos.len() / self.rows
        + if token.ple.is_some() { PLE_WIDTH } else { 0 }
        + self.capacity;
      let mut bundle = Vec::with_capacity(self.rows * width);
      for (i, row) in mask.chunks_exact(self.capacity).enumerate() {
        for &(_, data) in &inputs {
          let columns = data.len() / self.rows;
          bundle.extend_from_slice(&data[i * columns..(i + 1) * columns]);
        }
        bundle.extend_from_slice(row);
      }
      write_rows(graph, "bundle", self.rows, &bundle)?;
    } else {
      let mut blocked = vec![0; mask.len() * LANES];
      for (word, value) in blocked.iter_mut().step_by(LANES).zip(mask) {
        *word = value;
      }
      graph
        .bind_fp16_tensor(
          "mask",
          false,
          TensorLayout::Nc1hwc2,
          &[1, 1, self.rows as u32, self.capacity as u32, LANES as u32],
        )?
        .write(&blocked)?;
      for (name, data) in inputs {
        write_rows(graph, name, self.rows, data)?;
      }
    }
    Ok(())
  }

  fn read_outputs(
    &self,
    history: &mut History,
    graph: &Graph,
    packed: bool,
    trim_rows: bool,
  ) -> Result<Vec<u16>> {
    let columns = if packed && !self.shared {
      self.hidden + 2 * self.heads * self.width
    } else {
      self.hidden
    };
    let mut hidden = read_rows(graph, "result", self.rows, columns, self.valid, trim_rows)?;
    if !self.shared {
      if packed {
        self.unpack_result(history, &mut hidden)?;
      } else {
        let shape = [1, self.heads as u32, self.rows as u32, self.width as u32];
        let keys = read(graph, "new_key", TensorLayout::Nchw, &shape)?;
        let values = read(graph, "new_value", TensorLayout::Nchw, &shape)?;
        self.append_heads(history, &keys, &values)?;
      }
    }
    hidden[self.valid * self.hidden..].fill(0);
    Ok(hidden)
  }

  fn unpack_result(&self, history: &mut History, output: &mut Vec<u16>) -> Result<()> {
    let columns = self.hidden + 2 * self.heads * self.width;
    for i in 0..self.valid {
      let start = i * columns;
      let data = &output[start + self.hidden..start + columns];
      let (keys, values) = data.split_at(self.heads * self.width);
      history.cache.append_row(keys, values)?;
      output.copy_within(start..start + self.hidden, i * self.hidden);
    }
    output.truncate(self.rows * self.hidden);
    Ok(())
  }

  fn append_heads(&self, history: &mut History, keys: &[u16], values: &[u16]) -> Result<()> {
    // Each separate output is [1, heads, rows, width]. The cache takes one
    // token at a time with the heads next to each other.
    let mut key = vec![0; self.heads * self.width];
    let mut value = vec![0; self.heads * self.width];
    for row in 0..self.valid {
      for head in 0..self.heads {
        let start = (head * self.rows + row) * self.width;
        let source = start..start + self.width;
        let dest = head * self.width..(head + 1) * self.width;
        key[dest.clone()].copy_from_slice(&keys[source.clone()]);
        value[dest].copy_from_slice(&values[source]);
      }
      history.cache.append_row(&key, &value)?;
    }
    Ok(())
  }
}

/// Bind the original compact [1, rows, columns] tensor. The graph still consumes
/// a fully initialized batch. Only the host copy may omit discarded outputs.
pub(super) fn read_rows(
  graph: &Graph,
  name: &str,
  rows: usize,
  columns: usize,
  valid: usize,
  trim_rows: bool,
) -> Result<Vec<u16>> {
  let shape = &[1, rows as u32, columns as u32];
  if !trim_rows || valid == rows {
    return read(graph, name, TensorLayout::Undefined, shape);
  }
  let port = graph.bind_fp16_tensor(name, true, TensorLayout::Undefined, shape)?;
  read_prefix(name, rows, columns, valid, |dst| port.read_range(0, dst))
}

fn read_prefix(
  name: &str,
  rows: usize,
  columns: usize,
  valid: usize,
  download: impl FnOnce(&mut [u16]) -> std::result::Result<(), String>,
) -> Result<Vec<u16>> {
  if columns == 0 || !(1..rows).contains(&valid) {
    return Err("Expected a partial FP16 tensor".into());
  }
  let mut values = vec![0; rows * columns];
  let live = &mut values[..valid * columns];
  download(live)?;
  if live.iter().any(|v| v & 0x7c00 == 0x7c00) {
    return Err(format!("Non-finite output in {name}").into());
  }
  Ok(values)
}

pub(super) fn write_rows(graph: &Graph, name: &str, rows: usize, values: &[u16]) -> Result<()> {
  if values.iter().any(|v| v & 0x7c00 == 0x7c00) {
    return Err(format!("Non-finite input in {name}").into());
  }
  graph
    .bind_fp16_tensor(
      name,
      false,
      TensorLayout::Undefined,
      &[1, rows as u32, (values.len() / rows) as u32],
    )?
    .write(values)?;
  Ok(())
}

pub(super) fn pack_history(keys: &[u16], values: &[u16], heads: usize) -> Vec<u16> {
  // Local 12B layers use all 16 lanes. Other shapes leave zero padding.
  let mut packed = keys.to_vec();
  for (dst, src) in packed
    .chunks_exact_mut(LANES)
    .zip(values.chunks_exact(LANES))
  {
    dst[heads..2 * heads].copy_from_slice(&src[..heads]);
  }
  packed
}

/// Use one graph per layer and visit consecutive chunks starting at position
/// zero. Only the final chunk may have fewer valid tokens than compiled rows.
pub fn step(
  history: &mut History,
  graph: &Graph,
  token: AttentionToken<'_>,
  rows: usize,
  valid: usize,
  packed: bool,
) -> Result<Vec<u16>> {
  step_with_sync(history, graph, token, rows, valid, packed, true)
}

/// Pass `ranged=false` to initialize a different graph at a phase boundary.
pub fn step_with_sync(
  history: &mut History,
  graph: &Graph,
  token: AttentionToken<'_>,
  rows: usize,
  valid: usize,
  packed: bool,
  ranged: bool,
) -> Result<Vec<u16>> {
  let chunk = Chunk::new(history, &token, rows, valid)?;
  if rows == 1 && !packed {
    return history.step_with_sync(graph, token, ranged);
  }
  chunk.write_history(history, graph, packed, ranged)?;
  chunk.write_inputs(&token, graph, packed, chunk.mask())?;
  graph.run()?;
  chunk.read_outputs(history, graph, packed, false)
}

/// The second copy of K/V is internal to this graph. Cache only one copy.
pub(super) fn repeat_current(
  history: &mut History,
  graph: &Graph,
  token: AttentionToken<'_>,
  rows: usize,
  valid: usize,
  ranged: bool,
) -> Result<Vec<u16>> {
  let chunk = Chunk::new(history, &token, rows, valid)?;
  repeat_chunk(history, graph, token, chunk, ranged, None, false, false)
}

/// All query widths and history capacities of a layer share the same physical inputs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum E4bHistory {
  Fixed,
  Refresh,
  Reuse,
  WidthOnly,
  Joint,
  JointFull,
  JointClean,
  JointSplit,
}

impl E4bHistory {
  pub const CAPACITIES: [usize; 3] = [512, 1024, 2048];
  pub const WIDTHS: [usize; 3] = [32, 64, 128];
  pub const JOINT_SHAPES: usize = Self::WIDTHS.len() * Self::CAPACITIES.len();

  fn variable_width(self) -> bool {
    !matches!(self, Self::Fixed | Self::Refresh | Self::Reuse)
  }

  /// A 65-row tail at a capacity boundary can keep its first 64 queries
  /// in the current bucket and send only the final token to the M1 bank.
  pub fn split_tail(self, count: usize) -> bool {
    if self != Self::JointSplit || count % 128 != 65 {
      return false;
    }
    let start = count - 65;
    matches!((self.select(start, 64), self.select(start, 65)),
      (Ok((_, small)), Ok((_, large))) if small < large)
  }

  pub fn index(self, position: usize) -> Result<usize> {
    Ok(self.select(position, 128)?.1)
  }

  /// A full block needs one launch. Shrink its last partial block before selecting
  /// the history capacity, so e.g. 384 + 64 valid tokens can still use C512.
  pub fn select(self, position: usize, valid: usize) -> Result<(usize, usize)> {
    if !(1..=128).contains(&valid) {
      return Err("Invalid number of E4B prompt rows".into());
    }
    let rows = if self.variable_width() {
      Self::WIDTHS[Self::WIDTHS.partition_point(|&m| m < valid)]
    } else {
      128
    };
    // Producers reserve two blocks. Readers follow the same schedule.
    let reserve = if self == Self::WidthOnly { 128 } else { rows };
    let needed = position
      .checked_add(2 * reserve)
      .ok_or("Invalid E4B position")?;
    let index = Self::CAPACITIES
      .iter()
      .position(|&c| needed <= c)
      .ok_or("E4B history is full")?;
    Ok((
      rows,
      if self == Self::Fixed {
        Self::CAPACITIES.len() - 1
      } else {
        index
      },
    ))
  }
}

#[derive(Default, Clone, Copy)]
pub struct E4bPrefix {
  live: Option<usize>,
  // The interval [live, initialized) is known zero on this physical port.
  initialized: usize,
  slots: usize,
  next: usize,
}

impl E4bPrefix {
  fn written(self, live: usize, slots: usize, next: usize) -> Self {
    // Shrinking below a dirty row leaves an unknown suffix. Never reuse it.
    let initialized = if self.live.is_some_and(|old| old <= slots) {
      slots.max(self.initialized)
    } else {
      slots
    };
    Self {
      live: Some(live),
      initialized,
      slots,
      next,
    }
  }

  fn range(self, chunk: &Chunk, slots: usize, sync: &E4bSync<'_>) -> Result<Range<usize>> {
    let live = chunk.position + if chunk.shared { chunk.valid } else { 0 };
    if live > slots || (sync.ranged && (self.slots > slots || self.next != chunk.position)) {
      return Err("Nonconsecutive or oversized E4B graph history".into());
    }
    let (incremental, dirty) = self.transfer(slots, sync);
    // A producer input excludes its most recent output. When M128 is followed by
    // M32 the pending update still has 128 rows. Readers already have these rows.
    let start = if incremental {
      self.live.ok_or("Missing E4B prefix")?
    } else {
      0
    };
    if start > chunk.position || (incremental && chunk.shared && start != chunk.position) {
      return Err("Invalid E4B history start".into());
    }
    let end = live.max(dirty.unwrap_or(if incremental { live } else { slots }));
    let stripe = chunk.width * LANES;
    Ok(start * stripe..end * stripe)
  }

  // On growth, initialize the newly exposed suffix even after a longer prior request.
  // The unmodified prefix survives only on the same physical input and stride.
  fn transfer(self, slots: usize, sync: &E4bSync<'_>) -> (bool, Option<usize>) {
    if sync.policy == Some(E4bHistory::JointFull) {
      return (false, None);
    }
    let growing = self.slots != 0 && slots > self.slots;
    let clean = matches!(sync.policy, Some(E4bHistory::JointClean)) && slots <= self.initialized;
    let ranged = sync.ranged && !(growing && sync.policy == Some(E4bHistory::Refresh));
    let dirty = if sync.active {
      self.live.map(|n| {
        if growing && !clean {
          slots
        } else {
          n.min(slots)
        }
      })
    } else {
      None
    };
    (ranged, dirty)
  }
}

pub struct E4bSync<'a> {
  pub audit_layer: Option<usize>,
  pub capacity: usize,
  pub policy: Option<E4bHistory>,
  pub ranged: bool,
  pub active: bool,
  // Per physical input, including each independent reader of layers 22 and 23.
  pub previous: &'a mut E4bPrefix,
}

pub fn paired_e4b(
  history: &mut History,
  graph: &Graph,
  token: AttentionToken<'_>,
  rows: usize,
  valid: usize,
  sync: E4bSync<'_>,
) -> Result<(Vec<u16>, usize)> {
  let joint = sync.policy.is_some_and(E4bHistory::variable_width);
  let mut chunk = Chunk::with_query_shape(history, &token, rows, valid, joint)?;
  if let Some(policy) = sync.policy {
    let (selected, index) = policy.select(chunk.position, valid)?;
    let shapes = graph.shape_count();
    if chunk.capacity != 2048
      || rows != selected
      || sync.capacity != E4bHistory::CAPACITIES[index]
      || !(shapes == E4bHistory::JOINT_SHAPES || (!joint && shapes == E4bHistory::CAPACITIES.len()))
    {
      return Err("Unexpected E4B query or capacity shape".into());
    }
  }
  if sync.capacity != chunk.capacity {
    if chunk.capacity != 2048
      || !E4bHistory::WIDTHS.contains(&rows)
      || !matches!(sync.capacity, 512 | 1024)
      || chunk.position + 2 * rows > sync.capacity
    {
      return Err("Invalid E4B short attention block".into());
    }
    // Keep logical positions, window and cache intact for the C2048 M1 bank.
    chunk.capacity = sync.capacity;
  }
  let repeated = rows > 1 && !chunk.shared;
  let packed = repeated || rows == 1;
  let slots = if repeated {
    chunk
      .slots()
      .checked_sub(rows)
      .ok_or("E4B query exceeds KV capacity")?
  } else {
    chunk.slots()
  };
  let live = history.cache.occupied();
  if sync.policy.is_some() {
    // The shared reader's key length alone cannot distinguish query widths.
    let (port, shape) = if packed {
      (
        "bundle",
        vec![
          1,
          rows as u32,
          (GEMMA_WIDTH + PLE_WIDTH + 2 * chunk.width + chunk.capacity) as u32,
        ],
      )
    } else {
      (
        "mask",
        vec![1, 1, rows as u32, chunk.capacity as u32, LANES as u32],
      )
    };
    let layout = if packed {
      TensorLayout::Undefined
    } else {
      TensorLayout::Nc1hwc2
    };
    let id = graph.find_shape(port, false, layout, &shape)?;
    graph.select_shape(id)?;
  }
  // An interrupted transfer must invalidate the known-zero suffix.
  let previous = std::mem::take(sync.previous);
  let range = previous.range(&chunk, slots, &sync)?;
  let words = range.len();
  let start = range.start / (chunk.width * LANES);
  let end = range.end / (chunk.width * LANES);
  let timer = sync.audit_layer.map(|_| std::time::Instant::now());
  chunk.write_history_range(history, graph, packed, sync.ranged, slots, range)?;
  if let (Some(layer), Some(timer)) = (sync.audit_layer, timer) {
    let us = timer.elapsed().as_micros();
    let old = previous.slots;
    let known = previous.initialized;
    let pos = chunk.position;
    let c = sync.capacity;
    println!(
      "kv_layer={layer} pos={pos} m={rows} c={c} old={old} initialized={known} \
       slots={slots} start={start} end={end} write_us={us}"
    );
  }
  let hidden = if repeated {
    run_repeated(history, graph, token, chunk, slots, false, false)?
  } else {
    chunk.write_inputs(&token, graph, packed, chunk.mask())?;
    graph.run()?;
    chunk.read_outputs(history, graph, packed, false)?
  };
  *sync.previous = previous.written(live, slots, history.cache.occupied());
  Ok((hidden, words * if packed { 2 } else { 4 }))
}

pub(super) struct RepeatSync {
  pub capacity: usize,
  pub ranged: bool,
  pub dirty: Option<usize>,
  pub audit: bool,
  pub trim: bool,
}

pub(super) fn repeat_with_prefix(
  history: &mut History,
  graph: &Graph,
  token: AttentionToken<'_>,
  rows: usize,
  valid: usize,
  sync: RepeatSync,
) -> Result<Vec<u16>> {
  let mut chunk = Chunk::new(history, &token, rows, valid)?;
  if sync.capacity != chunk.capacity {
    chunk.shorten(history.kind, sync.capacity)?;
  }
  repeat_chunk(
    history,
    graph,
    token,
    chunk,
    sync.ranged,
    sync.dirty,
    sync.audit,
    sync.trim,
  )
}

/// Run a physically smaller Qwen graph without truncating the logical KV cache.
/// A changed graph or a fresh request requires a full prefix upload.
pub fn repeat_qwen_at_capacity(
  history: &mut History,
  graph: &Graph,
  token: AttentionToken<'_>,
  rows: usize,
  valid: usize,
  capacity: usize,
  ranged: bool,
) -> Result<Vec<u16>> {
  let mut chunk = Chunk::new(history, &token, rows, valid)?;
  chunk.shorten(history.kind, capacity)?;
  repeat_chunk(history, graph, token, chunk, ranged, None, false, false)
}

fn repeat_chunk(
  history: &mut History,
  graph: &Graph,
  token: AttentionToken<'_>,
  chunk: Chunk,
  ranged: bool,
  dirty: Option<usize>,
  audit: bool,
  trim_rows: bool,
) -> Result<Vec<u16>> {
  let rows = chunk.rows;
  let slots = chunk
    .slots()
    .checked_sub(rows)
    .ok_or("Invalid repeated KV width")?;
  if !matches!(
    history.kind,
    Attention::Qwen | Attention::QwenSmall | Attention::GemmaLocal | Attention::GemmaGlobal
  ) || chunk.shared
    || rows <= 1
    || rows > chunk.window
    || chunk.position > slots
  {
    return Err("Not enough history slots in the repeated KV graph".into());
  }
  if dirty.is_some_and(|n| n > slots) {
    return Err("Repeated KV prefix exceeds graph storage".into());
  }
  let start = audit.then(std::time::Instant::now);
  chunk.write_slots(history, graph, true, ranged, slots, dirty)?;
  if let Some(start) = start {
    let us = start.elapsed().as_micros();
    let bytes = chunk.refresh_words(slots, ranged, dirty).len() * 2;
    println!(
      concat!(
        "layer={} position={} width={} history_bytes={} history_us={} ",
        "physical_capacity={}"
      ),
      token.layer, chunk.position, rows, bytes, us, chunk.capacity
    );
  }
  run_repeated(history, graph, token, chunk, slots, audit, trim_rows)
}

fn run_repeated(
  history: &mut History,
  graph: &Graph,
  token: AttentionToken<'_>,
  chunk: Chunk,
  slots: usize,
  audit: bool,
  trim_rows: bool,
) -> Result<Vec<u16>> {
  let rows = chunk.rows;
  chunk.write_inputs(&token, graph, true, chunk.isolated_mask(slots))?;
  let run_start = audit.then(std::time::Instant::now);
  graph.run()?;
  if let Some(start) = run_start {
    println!(
      "layer={} position={} width={rows} graph_us={}",
      token.layer,
      chunk.position,
      start.elapsed().as_micros()
    );
  }
  chunk.read_outputs(history, graph, true, trim_rows)
}

/// Diagnostic two-pass Qwen attention. The graph computes K/V before the
/// masked reduction. Reuse these exact rows at their logical positions on
/// the second pass and commit only once. No reference K/V is supplied.
pub(super) fn separate_current(
  history: &mut History,
  graph: &Graph,
  token: AttentionToken<'_>,
  rows: usize,
  valid: usize,
  ranged: bool,
) -> Result<Vec<u16>> {
  let chunk = Chunk::new(history, &token, rows, valid)?;
  if !matches!(history.kind, Attention::Qwen | Attention::QwenSmall)
    || chunk.shared
    || chunk.position + valid > chunk.slots()
  {
    return Err("No room for the contiguous Qwen history".into());
  }
  chunk.write_history(history, graph, true, ranged)?;
  chunk.write_inputs(&token, graph, true, chunk.mask())?;
  graph.run()?;
  let columns = chunk.hidden + 2 * chunk.heads * chunk.width;
  let result = || {
    read(
      graph,
      "result",
      TensorLayout::Undefined,
      &[1, rows as u32, columns as u32],
    )
  };
  let first = result()?;
  // The cache is still at the previous block boundary. Only the new rows
  // have to be synchronized, even when the first pass needed a full refresh.
  let stripe = chunk.width * LANES;
  let mut packed = vec![0; valid * stripe];
  for (row, dst) in first
    .chunks_exact(columns)
    .zip(packed.chunks_exact_mut(stripe))
  {
    for (head, lanes) in row[chunk.hidden..].chunks_exact(chunk.width).enumerate() {
      for (column, &word) in lanes.iter().enumerate() {
        dst[column * LANES + head] = word;
      }
    }
  }
  graph
    .bind_fp16_tensor(
      "history",
      false,
      TensorLayout::Nc1hwc2,
      &[1, 1, chunk.slots() as u32, chunk.width as u32, LANES as u32],
    )?
    .write_range(2 * chunk.position * stripe, &packed)?;
  chunk.write_inputs(&token, graph, true, chunk.isolated_mask(chunk.position))?;
  graph.run()?;
  let mut second = result()?;
  for (before, after) in first
    .chunks_exact(columns)
    .zip(second.chunks_exact(columns))
    .take(valid)
  {
    if before[chunk.hidden..] != after[chunk.hidden..] {
      return Err("Attention mask changed the per-token KV projection".into());
    }
  }
  chunk.unpack_result(history, &mut second)?;
  second[valid * chunk.hidden..].fill(0);
  Ok(second)
}

#[cfg(test)]
mod tests {
  use super::*;
  const CAPACITY: usize = 128;
  const HEADS: usize = 2;

  #[test]
  fn tail_copies_only_live_fp16_rows_and_validates_the_entire_prefix() {
    for (rows, valid) in [(64, 17), (32, 1), (128, 127)] {
      for columns in [12352, 4096, 6144] {
        let words = valid * columns;
        let output = read_prefix("row", rows, columns, valid, |dst| {
          assert_eq!(dst.len(), words);
          dst.fill(0x3c00);
          Ok(())
        })
        .unwrap();
        assert_eq!(output.len(), rows * columns);
        assert!(output[..words].iter().all(|&x| x == 0x3c00));
        assert!(output[words..].iter().all(|&x| x == 0));
      }
    }
    assert!(read_prefix("row", 32, 2, 0, |_| unreachable!()).is_err());
    assert!(read_prefix("row", 32, 2, 33, |_| unreachable!()).is_err());
    assert!(read_prefix("row", 32, 2, 1, |_| Err("sync failed".into())).is_err());
    assert!(read_prefix("row", 32, 2, 17, |dst| {
      *dst.last_mut().unwrap() = 0x7e00;
      Ok(())
    })
    .is_err());
  }

  #[test]
  fn trimmed_attention_keeps_the_packed_kv_stride_and_next_position() {
    let mut history = History::new(Attention::Qwen, 3, 512).unwrap();
    let (heads, width) = Attention::Qwen.dimensions();
    let mut row = vec![1; heads * width];
    for _ in 0..64 {
      history.cache.append_row(&row, &row).unwrap();
    }
    let chunk = Chunk {
      window: 512,
      capacity: 512,
      position: 64,
      rows: 64,
      valid: 17,
      width,
      heads,
      hidden: 4096,
      shared: false,
    };
    let mut out = read_prefix("result", 64, 6144, 17, |dst| {
      for (i, token) in dst.chunks_exact_mut(6144).enumerate() {
        token[..4096].fill(10 + i as u16);
        token[4096..5120].fill(30 + i as u16);
        token[5120..].fill(50 + i as u16);
      }
      Ok(())
    })
    .unwrap();
    chunk.unpack_result(&mut history, &mut out).unwrap();
    assert_eq!(history.cache.occupied(), 81);
    assert_eq!(out.len(), 64 * 4096);
    assert!(out[16 * 4096..17 * 4096].iter().all(|&x| x == 26));
    row.fill(99);
    history.cache.append_row(&row, &row).unwrap();
    let (k, v, _) = history.cache.inputs().unwrap();
    for (at, key, value) in [(63, 1, 1), (64, 30, 50), (80, 46, 66), (81, 99, 99)] {
      let start = at * width * LANES;
      assert_eq!(k[start..start + heads], vec![key; heads]);
      assert_eq!(v[start..start + heads], vec![value; heads]);
    }
  }

  #[test]
  fn refresh_only_skips_rows_known_to_be_zero() {
    let mut chunk = Chunk {
      window: 2048,
      capacity: 2048,
      position: 0,
      rows: 128,
      valid: 128,
      width: 256,
      heads: 8,
      hidden: 4096,
      shared: false,
    };
    let unit = LANES * chunk.width;
    let slots = 1792;
    assert_eq!(chunk.refresh_words(slots, false, None), 0..slots * unit);
    assert_eq!(chunk.refresh_words(slots, false, Some(0)), 0..0);
    assert_eq!(
      chunk.refresh_words(slots, false, Some(1792)),
      0..slots * unit
    );
    chunk.position = 256;
    assert_eq!(chunk.refresh_words(slots, false, Some(128)), 0..256 * unit);
    assert_eq!(chunk.refresh_words(slots, false, Some(512)), 0..512 * unit);
    assert_eq!(
      chunk.refresh_words(slots, true, Some(128)),
      128 * unit..256 * unit
    );
    assert_eq!(
      chunk.refresh_words(slots, true, Some(640)),
      128 * unit..640 * unit
    );
    assert_eq!(
      chunk.refresh_words(slots, true, Some(slots)),
      128 * unit..slots * unit
    );
    chunk.shorten(Attention::Qwen, 512).unwrap();
    assert_eq!(
      (chunk.window, chunk.capacity, chunk.slots()),
      (2048, 512, 384)
    );
    chunk.position += 1;
    assert!(chunk.shorten(Attention::Qwen, 512).is_err());
  }

  #[test]
  fn e4b_reader_and_producer_refresh_match_full_images_across_bank_changes() {
    for policy in [
      None,
      Some(E4bHistory::Fixed),
      Some(E4bHistory::Refresh),
      Some(E4bHistory::Reuse),
      Some(E4bHistory::Joint),
      Some(E4bHistory::WidthOnly),
      Some(E4bHistory::JointFull),
      Some(E4bHistory::JointClean),
      Some(E4bHistory::JointSplit),
    ] {
      check_e4b_prefix(policy);
    }
    let schedule = (0..15)
      .map(|i| E4bHistory::Reuse.index(128 * i).unwrap())
      .collect::<Vec<_>>();
    assert_eq!(schedule, [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2]);
    assert!(E4bHistory::Fixed.index(1920).is_err());
    assert_eq!(E4bHistory::Joint.select(384, 32).unwrap(), (32, 0));
    assert_eq!(E4bHistory::Joint.select(384, 33).unwrap(), (64, 0));
    assert_eq!(E4bHistory::Joint.select(384, 65).unwrap(), (128, 1));
    assert_eq!(E4bHistory::Joint.select(896, 64).unwrap(), (64, 1));
    assert_eq!(E4bHistory::Joint.select(896, 65).unwrap(), (128, 2));
    assert!(E4bHistory::Joint.select(1920, 65).is_err());
    assert_eq!(E4bHistory::WidthOnly.select(384, 27).unwrap(), (32, 1));
    assert!(E4bHistory::JointSplit.split_tail(449));
    assert!(E4bHistory::JointSplit.split_tail(961));
    assert!(!E4bHistory::JointSplit.split_tail(577));
  }

  fn check_e4b_prefix(policy: Option<E4bHistory>) {
    use crate::runtime::prefill::PromptPlan;

    for shared in [false, true] {
      let mut previous = [E4bPrefix::default(); 2];
      // One representative word per row, with independent physical graph inputs.
      let mut images = [[u16::MAX; 2048]; 2];
      for (request, (count, tail)) in [
        (64, 0),
        (513, 1),
        (1, 1),
        (1025, 0),
        (384, 0),
        (411, 0),
        (411, 0),
        (449, 0),
        (961, 0),
        (448, 0),
        (521, 0),
        (921, 0),
        (947, 0),
        (1026, 0),
        (1920, 0),
        (64, 0),
      ]
      .into_iter()
      .enumerate()
      {
        let plan = PromptPlan::new(count, 128, tail, 2048).unwrap();
        let prompt = vec![0; count];
        for (position, ids, wide) in plan.chunks(0, &prompt).chain(plan.chunks(count, &[1, 2])) {
          let bank = usize::from(wide);
          let policy = policy.filter(|_| wide);
          let (rows, capacity) = policy.map_or((if wide { 128 } else { 1 }, 2048), |p| {
            let (m, c) = p.select(position, ids.len()).unwrap();
            (m, E4bHistory::CAPACITIES[c])
          });
          let chunk = Chunk {
            capacity,
            window: 512,
            width: 1,
            hidden: GEMMA_WIDTH,
            heads: 2,
            position,
            rows,
            valid: ids.len(),
            shared,
          };
          let slots = chunk.slots() - if wide && !shared { rows } else { 0 };
          let live = position + if shared { ids.len() } else { 0 };
          let mut full = vec![0; slots];
          full[..live].fill(1 + request as u16);
          let old = previous[bank];
          let sync = E4bSync {
            audit_layer: None,
            capacity,
            policy,
            ranged: plan.incremental(position, true),
            active: true,
            previous: &mut previous[bank],
          };
          let range = old.range(&chunk, slots, &sync).unwrap();
          if sync.ranged && slots > old.slots {
            assert_eq!(
              range.start > 0,
              policy.is_some_and(|p| !matches!(p, E4bHistory::Refresh | E4bHistory::JointFull))
                && old.live.unwrap() > 0
            );
          }
          let rows = range.start / LANES..range.end / LANES;
          images[bank][rows.clone()].copy_from_slice(&full[rows]);
          assert_eq!(images[bank][..slots], full);
          previous[bank] = old.written(live, slots, position + ids.len());
        }
      }
    }
  }

  #[test]
  fn repeated_kv_reads_each_prior_row_and_self_once() {
    let chunk = Chunk {
      window: 512,
      capacity: 512,
      position: 128,
      rows: 128,
      valid: 73,
      width: 256,
      heads: 8,
      hidden: 4096,
      shared: false,
    };
    for start in [128, 256] {
      for (i, mask) in chunk.isolated_mask(start).chunks_exact(512).enumerate() {
        let q = i.min(72);
        let actual = mask
          .iter()
          .enumerate()
          .filter_map(|(i, &v)| (v == 0).then_some(i));
        let want = (0..128).chain(start..start + q).chain([384 + q]);
        assert!(actual.eq(want));
      }
    }
    let local = Chunk {
      capacity: 2048,
      position: 1792,
      ..chunk
    };
    for (i, mask) in local.isolated_mask(1792).chunks_exact(2048).enumerate() {
      let q = i.min(local.valid - 1);
      let actual = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (v == 0).then_some(i));
      assert!(actual.eq((1792 + q + 1 - 512..1792 + q).chain([1920 + q])));
    }
  }

  #[test]
  fn e4b_c512_owner_and_reader_agree_on_a_partial_fourth_chunk() {
    for layer in [22, 23, 24, 29] {
      let (kind, owner) = Attention::gemma(layer).unwrap();
      let (heads, width) = kind.dimensions();
      let mut history = History::new(kind, owner, 512).unwrap();
      let shared = layer != owner;
      let row = vec![1; heads * width];
      for _ in 0..384 + usize::from(shared) {
        history.cache.append_row(&row, &row).unwrap();
      }
      let ple = vec![0; 128 * PLE_WIDTH];
      let token = AttentionToken {
        layer,
        position: 384,
        hidden: &vec![0; 128 * GEMMA_WIDTH],
        cos: &vec![0; 128 * width],
        sin: &vec![0; 128 * width],
        ple: Some(&ple),
      };
      let chunk = Chunk::new(&history, &token, 128, 1).unwrap();
      let stripe = width * LANES;
      let expected = if shared { 384..385 } else { 256..384 };
      assert_eq!(
        chunk.sync_words(true),
        expected.start * stripe..expected.end * stripe
      );
      for mask in chunk.mask().chunks_exact(512) {
        assert!(mask[..385].iter().all(|&value| value == 0));
        assert!(mask[385..].iter().all(|&value| value != 0));
      }
      assert_eq!(history.cache.occupied(), 384 + usize::from(shared));
    }
    assert!(!e4b_rows(128, 128));
    assert!(e4b_rows(1024, 128));
    assert!(!e4b_rows(1024, 64));
  }

  #[test]
  fn unified_tail_keeps_only_real_rows_and_all_live_lanes() {
    for layer in [0, 5] {
      let kind = Attention::unified(layer).unwrap();
      let (heads, width) = kind.dimensions();
      let mut history = History::new(kind, layer, 512).unwrap();
      let hidden = vec![0; 128 * UNIFIED_WIDTH];
      let angles = vec![0; 128 * width];
      let row = vec![7; heads * width];
      for _ in 0..384 {
        history.cache.append_row(&row, &row).unwrap();
      }
      let token = AttentionToken {
        layer,
        position: 384,
        hidden: &hidden,
        cos: &angles,
        sin: &angles,
        ple: None,
      };
      let chunk = Chunk::new(&history, &token, 128, 1).unwrap();
      assert_eq!(
        chunk.sync_words(true),
        256 * width * LANES..384 * width * LANES
      );
      for mask in chunk.mask().chunks_exact(512) {
        assert!(mask[..385].iter().all(|&v| v == 0));
        assert!(mask[385..].iter().all(|&v| v != 0));
      }
      let mut output = vec![0; 128 * (UNIFIED_WIDTH + 2 * heads * width)];
      let tail = &mut output[UNIFIED_WIDTH..];
      tail[..heads * width].fill(11);
      tail[heads * width..2 * heads * width].fill(19);
      chunk.unpack_result(&mut history, &mut output).unwrap();
      assert_eq!(history.cache.occupied(), 385);
      let (keys, values, _) = history.cache.inputs().unwrap();
      let start = 384 * width * LANES;
      let packed = pack_history(
        &keys[start..start + LANES],
        &values[start..start + LANES],
        heads,
      );
      assert_eq!(packed[..heads], vec![11; heads]);
      assert_eq!(packed[heads..2 * heads], vec![19; heads]);
      assert!(packed[2 * heads..].iter().all(|&v| v == 0));
      assert!(Chunk::new(&history, &token, 128, 1).is_err());
    }
  }

  #[test]
  fn local_and_global_windows_use_absolute_query_positions() {
    for kind in [
      Attention::GemmaLocal,
      Attention::MoeLocal,
      Attention::UnifiedLocal,
      Attention::GemmaGlobal,
      Attention::Qwen,
    ] {
      let window = kind.window(2048);
      for position in [384, 512, 896, 1024, 1920] {
        for shared in [false, true] {
          let mut chunk = Chunk {
            window,
            capacity: 2048,
            rows: 128,
            valid: 128,
            position,
            shared,
            width: 256,
            heads: 2,
            hidden: GEMMA_WIDTH,
          };
          for valid in [1, 127, 128] {
            chunk.valid = valid;
            for (q, row) in chunk.mask().chunks_exact(2048).enumerate() {
              let last = position + q.min(valid - 1);
              let start = if shared { position } else { 1920 };
              let actual: Vec<_> = row
                .iter()
                .enumerate()
                .filter(|(_, x)| **x == 0)
                .map(|(slot, _)| {
                  if slot < position {
                    slot
                  } else {
                    position + slot.checked_sub(start).unwrap()
                  }
                })
                .collect();
              assert_eq!(
                actual,
                ((last + 1).saturating_sub(window)..=last).collect::<Vec<_>>()
              );
            }
          }
        }
      }
    }
  }

  #[test]
  fn producer_and_shared_masks_exclude_future_rows_and_tail_padding() {
    for shared in [false, true] {
      let chunk = Chunk {
        window: CAPACITY,
        heads: HEADS,
        hidden: GEMMA_WIDTH,
        capacity: CAPACITY,
        position: 16,
        rows: 16,
        valid: 7,
        width: 256,
        shared,
      };
      let current = if shared { 16 } else { 112 };
      for (query, row) in chunk.mask().chunks_exact(CAPACITY).enumerate() {
        for (key, &value) in row.iter().enumerate() {
          let visible = key < 16 || (current..=current + query.min(6)).contains(&key);
          assert_eq!(value, if visible { 0 } else { 0xf0e2 });
        }
      }
    }
  }

  #[test]
  fn first_chunk_and_phase_change_refresh_every_slot() {
    let stripe = 512 * LANES;
    let mut chunk = Chunk {
      window: CAPACITY,
      heads: HEADS,
      hidden: GEMMA_WIDTH,
      capacity: CAPACITY,
      position: 0,
      rows: 16,
      valid: 16,
      width: 512,
      shared: false,
    };
    assert_eq!(chunk.sync_words(true), 0..112 * stripe);
    chunk.position = 32;
    chunk.valid = 11;
    assert_eq!(chunk.sync_words(true), 16 * stripe..32 * stripe);
    chunk.shared = true;
    assert_eq!(chunk.sync_words(true), 32 * stripe..43 * stripe);
    chunk.rows = 1;
    chunk.valid = 1;
    chunk.position = 43;
    assert_eq!(chunk.sync_words(false), 0..128 * stripe);
    assert_eq!(chunk.sync_words(true), 43 * stripe..44 * stripe);
    chunk.shared = false;
    assert_eq!(chunk.sync_words(false), 0..127 * stripe);
    assert_eq!(chunk.sync_words(true), 42 * stripe..43 * stripe);
  }

  #[test]
  fn packed_and_separate_outputs_commit_identical_live_heads() {
    let mut packed = History::new(Attention::GemmaLocal, 22, CAPACITY).unwrap();
    let mut split = History::new(Attention::GemmaLocal, 22, CAPACITY).unwrap();
    let chunk = Chunk {
      window: CAPACITY,
      heads: HEADS,
      hidden: GEMMA_WIDTH,
      capacity: CAPACITY,
      position: 0,
      rows: 16,
      valid: 7,
      width: 256,
      shared: false,
    };
    let plane = chunk.rows * chunk.width;
    let keys: Vec<_> = (0..HEADS * plane).map(|i| i as u16).collect();
    let values: Vec<_> = keys.iter().map(|v| v + 8192).collect();
    let mut result = Vec::new();
    for row in 0..chunk.rows {
      result.extend_from_slice(&[row as u16; GEMMA_WIDTH]);
      for data in [&keys, &values] {
        for head in 0..HEADS {
          let start = head * plane + row * chunk.width;
          result.extend_from_slice(&data[start..start + chunk.width]);
        }
      }
    }
    chunk.unpack_result(&mut packed, &mut result).unwrap();
    chunk.append_heads(&mut split, &keys, &values).unwrap();
    assert_eq!(packed.cache.occupied(), chunk.valid);
    assert_eq!(
      packed.cache.inputs().unwrap(),
      split.cache.inputs().unwrap()
    );
    for row in 0..chunk.valid {
      assert_eq!(
        &result[row * GEMMA_WIDTH..(row + 1) * GEMMA_WIDTH],
        &[row as u16; GEMMA_WIDTH]
      );
    }
    let (k, v, _) = packed.cache.inputs().unwrap();
    let joined = pack_history(k, v, HEADS);
    assert_eq!(&joined[LANES..LANES + 4], &[1, 4097, 8193, 12289]);
    assert!(joined[chunk.valid * chunk.width * LANES..]
      .iter()
      .all(|&v| v == 0));
  }
}
