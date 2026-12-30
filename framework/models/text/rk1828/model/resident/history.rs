//! Keep capacity and query width independent. A wide graph can optionally serve
//! short requests of 64 rows, but its full history belongs to 128-row requests.
use super::stages::{Deployment, Owner};
use super::window::LONG;
use super::{
  open, read_f32, read_words, BlockTrace, Capture, Graph, Layer, Pair, Result, Table, Undefined,
  View, FAMILY, FOUR_CARD_ORDER, H, M,
};
use crate::graph::{Fp16Tensor, TensorLayout::Nc1hwc2};
use crate::text::routing::pack_updates;
use std::{fs, path::Path};

pub(super) const SHORT: usize = 384;
const ROWS: usize = 4 * M + 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HistoryWindow {
  Long,
  Short,
}

impl HistoryWindow {
  pub(super) fn name(self) -> &'static str {
    match self {
      Self::Long => "long",
      Self::Short => "short",
    }
  }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompactHistory {
  Wide,
  Both,
}

impl CompactHistory {
  pub(super) fn name(self) -> &'static str {
    match self {
      Self::Wide => "wide",
      Self::Both => "both",
    }
  }
}

#[derive(Clone, Copy)]
pub(super) struct Shapes {
  pub(super) long: u32,
  short: u32,
  pub(super) early: Option<u32>,
  enabled: bool,
  compact: Option<CompactHistory>,
}

impl Shapes {
  pub(super) fn choose(self, pos: usize, view: &mut View) -> Result<u32> {
    if !matches!(view.rows, 64 | M) || pos % view.rows != 0 || view.capacity <= SHORT {
      return Err("Invalid wide Gemma history switch".into());
    }
    // Keep the logical mask window. Until pos=384, absolute KV offsets fit
    // the short backing. The next pending write must use the long shape.
    if view.rows == 64 {
      if let Some(id) = self.early {
        if !self.enabled || pos + view.rows > SHORT {
          return Err("M64 is limited to the short history in this package".into());
        }
        view.capacity = SHORT;
        return Ok(id);
      }
    }
    if self.enabled && pos < SHORT {
      view.capacity = SHORT;
      Ok(self.short)
    } else {
      Ok(self.long)
    }
  }
}

/// A compact input uses the same row order as the attention graph's KV output.
/// Only the global family has 12 unused lanes in each physical group of 16.
#[derive(Clone, Copy)]
pub(super) struct Port {
  flat: bool,
  allocation_rows: usize,
  dim: usize,
  past: usize,
}

impl Port {
  pub(super) fn new(shapes: Option<Shapes>, dim: usize, view: View) -> Self {
    let flat = match shapes.and_then(|s| s.compact) {
      None => false,
      Some(CompactHistory::Wide) => view.rows > 1,
      Some(CompactHistory::Both) => true,
    };
    Self {
      flat,
      // The same storage backs both widths. Its largest view is M128 with 1920 slots.
      allocation_rows: match view.rows {
        1 => LONG,
        _ if shapes.is_some_and(|s| s.early.is_some()) => LONG - M,
        rows => LONG - rows,
      },
      dim,
      past: view.past(),
    }
  }

  pub(super) fn stride(self) -> usize {
    if self.flat {
      2048
    } else {
      self.dim * 16
    }
  }

  pub(super) fn bind(self, graph: &Graph, id: Option<u32>) -> Result<Fp16Tensor<'_>> {
    if self.flat && self.dim != 512 {
      return Err("Compact MoE history requires global attention".into());
    }
    let past = self.past as u32;
    let packed = [1, 1, past, self.dim as u32, 16];
    let plain = [1, past, 2048];
    let shape = if self.flat { &plain[..] } else { &packed[..] };
    let layout = || if self.flat { Undefined } else { Nc1hwc2 };
    if let Some(id) = id {
      if graph.find_shape("history", false, layout(), shape)? != id {
        return Err("Unexpected dynamic history shape ID".into());
      }
      graph.select_shape(id)?;
    }
    let port = graph.bind_fp16_tensor("history", false, layout(), shape)?;
    if self.flat {
      // M1 has 2047 addressable rows and a final 4096-byte allocation pad.
      if port.allocation_bytes() != self.allocation_rows * 4096 {
        return Err("Unexpected compact history allocation".into());
      }
    }
    Ok(port)
  }
}

#[derive(Default)]
pub(super) struct Updates {
  packed: Vec<u16>,
  raw: Vec<u16>,
}

impl Updates {
  pub(super) fn clear(&mut self) {
    self.packed.clear();
    self.raw.clear();
  }

  pub(super) fn get(&self, port: Port) -> &[u16] {
    if port.flat {
      &self.raw
    } else {
      &self.packed
    }
  }

  pub(super) fn store(
    &mut self,
    shapes: Option<Shapes>,
    kv: Vec<u16>,
    heads: usize,
    dim: usize,
    measure: bool,
  ) -> u128 {
    let compact = shapes.and_then(|s| s.compact);
    if compact != Some(CompactHistory::Both) {
      self.packed.resize(kv.len() / (2 * heads) * 16, 0);
    }
    let mut mark = measure.then(std::time::Instant::now);
    if compact != Some(CompactHistory::Both) {
      pack_updates(&mut self.packed, &kv, heads, dim);
    }
    if compact.is_some() {
      self.raw = kv;
    }
    super::timing::lap(&mut mark)
  }
}

struct Budget {
  dynamic: bool,
  compact: Option<CompactHistory>,
  minimum: Option<[u64; 8]>,
}

impl Budget {
  fn read(
    plan: &Path,
    index: usize,
    owner: &mut Owner,
    directory: &Path,
    bank: &Path,
  ) -> Result<Self> {
    let text = fs::read_to_string(plan)?;
    let mut fields = text.split_whitespace();
    let (dynamic, compact) = match fields.next() {
      Some("shared") if index == 0 => {
        owner.shared_widths = true;
        (true, None)
      }
      Some("shared-compact") if index == 5 => {
        owner.shared_widths = true;
        (true, Some(CompactHistory::Both))
      }
      Some("dynamic") => (true, None),
      Some("baseline") => (false, None),
      Some("compact-wide") if index == 5 => (true, Some(CompactHistory::Wide)),
      Some("compact-both") if index == 5 => (true, Some(CompactHistory::Both)),
      _ => return Err("Unknown or incompatible MoE history plan".into()),
    };
    let values = fields
      .map(str::parse::<u64>)
      .collect::<std::result::Result<Vec<_>, _>>()?;
    if values.len() != 14
      || values[..3] != [index as u64, owner.core(1) as u64, owner.core(M) as u64]
      || owner.card != 0
      || owner.context != LONG
      || values[6..].iter().any(|&n| n < 64 << 20)
    {
      return Err("Unexpected MoE probe placement or memory floor".into());
    }
    let graphs = [
      directory.join("m1"),
      directory.join("m128"),
      bank.join(format!("f{index}")),
    ];
    for (path, &bytes) in graphs.iter().zip(&values[3..6]) {
      if !(1..1 << 30).contains(&bytes) || fs::metadata(path.join("model.weight"))?.len() != bytes {
        return Err(format!("Unexpected weight size at {}", path.display()).into());
      }
    }
    Ok(Self {
      dynamic,
      compact,
      minimum: Some(values[6..].try_into()?),
    })
  }

  fn inspect(&self, graph: &Graph, name: &str, mask: u32) -> Result<()> {
    if graph.core_mask() != mask {
      return Err("Unexpected core mask for MoE history graph".into());
    }
    if let Some(minimum) = self.minimum {
      let free = graph.free_bytes()?;
      println!("snapshot={name} free_bytes={free:?}");
      if free.iter().zip(minimum).any(|(&n, min)| n < min) {
        return Err("Insufficient memory after opening MoE history graph".into());
      }
    }
    Ok(())
  }
}

fn attention_ports(
  graph: &Graph,
  dim: usize,
  view: View,
  shapes: Option<Shapes>,
  id: Option<u32>,
) -> Result<()> {
  let m = view.rows as u32;
  let bundle = &[1, m, (H + dim * 2 + view.capacity) as u32];
  if let Some(id) = id {
    if graph.find_shape("bundle", false, Undefined, bundle)? != id {
      return Err("Unexpected dynamic bundle shape ID".into());
    }
  }
  Port::new(shapes, dim, view).bind(graph, id)?;
  graph.bind_fp16_tensor("bundle", false, Undefined, bundle)?;
  graph.bind_fp16_tensor("residual", true, Undefined, &[m, H as u32])?;
  graph.bind_fp16_tensor("scores", true, Undefined, &[m, 64])?;
  let span = if dim == 256 { 4096 } else { 2048 };
  graph.bind_fp16_tensor("kv", true, Undefined, &[1, m, span])?;
  Ok(())
}

fn load(
  dir: &Path,
  bank: &Path,
  index: usize,
  dim: usize,
  owner: Owner,
  budget: &Budget,
) -> Result<Layer> {
  let device = FOUR_CARD_ORDER[owner.card];
  let width = owner.tokens_per_pass;
  let label = format!("m{width}");
  let mut shapes = budget.dynamic.then_some(Shapes {
    long: 0,
    short: 1,
    early: None,
    enabled: owner.history_window == Some(HistoryWindow::Short),
    compact: budget.compact,
  });
  let narrow = open(dir, "m1", device, 2, 3, owner.core(1))?;
  attention_ports(&narrow, dim, View::new(LONG, dim, 1), shapes, None)?;
  budget.inspect(&narrow, "m1", 1 << owner.core(1))?;
  let long = View::new(LONG, dim, width);
  let wide = if budget.dynamic {
    let count = if owner.shared_widths { 3 } else { 2 };
    let graph = Graph::open_multi(
      device.as_ref(),
      &dir.join(&label),
      2,
      3,
      owner.core(width),
      count,
    )?;
    let mut short = long;
    short.capacity = SHORT;
    let mut ids = shapes.ok_or("Missing history sizes")?;
    if owner.shared_widths {
      let lookup = |v: View| {
        graph.find_shape(
          "bundle",
          false,
          Undefined,
          &[1, v.rows as u32, (H + dim * 2 + v.capacity) as u32],
        )
      };
      let mut early = View::new(LONG, dim, 64);
      early.capacity = SHORT;
      ids.long = lookup(long)?;
      ids.short = lookup(short)?;
      ids.early = Some(lookup(early)?);
      shapes = Some(ids);
      attention_ports(&graph, dim, early, shapes, ids.early)?;
    }
    attention_ports(&graph, dim, short, shapes, Some(ids.short))?;
    attention_ports(&graph, dim, long, shapes, Some(ids.long))?;
    graph
  } else {
    let graph = open(dir, &label, device, 2, 3, owner.core(width))?;
    attention_ports(&graph, dim, long, None, None)?;
    graph
  };
  budget.inspect(&wide, &label, 1 << owner.core(width))?;
  let attention = Pair {
    graph: narrow,
    width,
    wide: None,
    fixed: Some(wide),
  };
  let layer = Layer::with_attention(
    attention,
    bank,
    index,
    dim,
    LONG,
    (false, owner.card),
    shapes,
  )?;
  if read_f32(&dir.join("scale.f32"))? != layer.scale {
    return Err("Mismatched expert scales for history probe".into());
  }
  for rows in [1, width]
    .into_iter()
    .chain(owner.shared_widths.then_some(64))
  {
    let ffn = layer.ffn.select(rows)?;
    let hidden = &[rows as u32, H as u32];
    ffn.bind_fp16_tensor("residual", false, Undefined, hidden)?;
    ffn.bind_fp16_tensor("scales", false, Undefined, &[rows as u32, 64])?;
    ffn.bind_fp16_tensor("result", true, Undefined, hidden)?;
  }
  budget.inspect(&layer.ffn.graph, "loaded", 255)?;
  Ok(layer)
}

pub(super) fn staged(
  deployment: &Deployment<'_>,
  index: usize,
  dim: usize,
  owner: Owner,
) -> Result<Layer> {
  if owner.context != LONG || owner.history_window.is_none() {
    return Err("Expected a C2048 two-shape history package".into());
  }
  // The controller budgets all resident graphs together. Single-layer free-memory
  // snapshots cannot be used as a per-layer floor while other owners are loading.
  let budget = Budget {
    dynamic: true,
    compact: owner.compact_history,
    minimum: None,
  };
  let dir = deployment.fixed.join(format!("layer-{index:02}"));
  load(&dir, deployment.bank, index, dim, owner, &budget)
}

fn features(base: &Path, index: usize, input: &Path) -> Result<Vec<u16>> {
  if index == 5 {
    return read_words(input);
  }
  let table = Table::open(
    &base.join("tables/embed_tokens.bf16"),
    H,
    FAMILY.vocabulary(),
    (H as f32).sqrt(),
  )?;
  let mut words = Vec::with_capacity(ROWS * H);
  for id in fs::read_to_string(input)?.split_whitespace().take(ROWS) {
    words.extend(table.lookup(id.parse()?)?);
  }
  Ok(words)
}

pub fn audit(
  deployment: &Deployment<'_>,
  index: usize,
  input: &Path,
  plan: &Path,
  output: &Path,
) -> Result<()> {
  if !matches!(index, 0 | 5) {
    return Err("Expected L0 or L5".into());
  }
  let (mut owner, rope) = deployment.inputs(index)?;
  let dir = deployment.fixed.join(format!("layer-{index:02}"));
  let budget = Budget::read(plan, index, &mut owner, &dir, deployment.bank)?;
  let single = read_words(&dir.join("features.f16"))?;
  let real = features(deployment.base, index, input)?;
  for (data, rows) in [(&single, M + 1), (&real, ROWS)] {
    if data.len() != rows * H || data.iter().any(|v| v & 0x7c00 == 0x7c00) {
      return Err("Unexpected history probe input shape or nonfinite value".into());
    }
  }
  fs::create_dir(output)?;
  let mut layer = load(&dir, deployment.bank, index, rope.width, owner, &budget)?;
  let mut times = Vec::new();
  for (case, pass) in [
    ("single", "first"),
    ("early", "first"),
    ("single", "reset"),
    ("long", "first"),
    ("switch", "first"),
    ("early", "reset"),
    ("switch", "reset"),
    ("long", "reset"),
  ] {
    let early = case == "early";
    if (case == "switch" && !budget.dynamic) || (early && !owner.shared_widths) {
      continue;
    }
    if let Some(shapes) = &mut layer.history_shapes {
      shapes.enabled = case != "long";
    }
    let directory = output.join(case).join(pass);
    fs::create_dir_all(&directory)?;
    layer.reset(rope.width)?;
    let mut hidden = if early || case == "single" {
      &single
    } else {
      &real
    }
    .clone();
    let count = hidden.len() / H;
    let width = if early { 64 } else { M };
    for pos in (0..count).step_by(width) {
      let rows = (count - pos).min(width);
      let trace = BlockTrace {
        directory: &directory,
        layer: index,
      };
      layer.borrow = owner.core(rows) == 0;
      layer.step(
        &mut hidden[pos * H..(pos + rows) * H],
        &rope,
        pos,
        rows,
        Some(Capture::Audit(trace, None)),
        None,
      )?;
      let mut view = View::new(LONG, rope.width, rows);
      if let (64 | M, Some(shapes)) = (rows, layer.history_shapes) {
        shapes.choose(pos, &mut view)?;
      }
      times.push((case, pass, pos, view, layer.irregular_rows, layer.timings));
    }
    budget.inspect(&layer.ffn.graph, &format!("{case}-{pass}"), 255)?;
  }
  layer.ffn.close()?;
  layer.attention.close()?;
  for (case, pass, pos, view, irregular, times) in times {
    let [select, input, attention, route, relay, ffn, output] = times;
    println!(
      "history_case={case} pass={pass} layer={index} position={pos} rows={} capacity={} \
       irregular_rows={irregular} select_us={select} input_us={input} \
       attention_us={attention} route_us={route} relay_us={relay} ffn_us={ffn} \
       audit_output_us={output}",
      view.rows, view.capacity
    );
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn compact_updates_keep_logical_rows_and_separate_m1_storage() -> Result<()> {
    for mode in [None, Some(CompactHistory::Wide), Some(CompactHistory::Both)] {
      let shapes = Some(Shapes {
        long: 0,
        short: 1,
        early: None,
        enabled: true,
        compact: mode,
      });
      let mut updates = Updates::default();
      let kv = (1..=4096).collect::<Vec<u16>>();
      assert_eq!(updates.store(shapes, kv.clone(), 2, 512, false), 0);
      for rows in [1, 64, M] {
        let view = View::new(LONG, 512, rows);
        let port = Port::new(shapes, 512, view);
        let stride = port.stride();
        let data = updates.get(port);
        assert_eq!(data.len(), 2 * stride);
        if mode == Some(CompactHistory::Both) || (mode.is_some() && rows > 1) {
          assert_eq!(stride, 2048);
          assert_eq!(data, &kv[..]);
        } else {
          assert_eq!(stride, 8192);
          for (row, source) in data.chunks_exact(stride).zip(kv.chunks_exact(2048)) {
            for (i, lanes) in row.chunks_exact(16).enumerate() {
              for h in 0..4 {
                assert_eq!(lanes[h], source[h * 512 + i]);
              }
              assert_eq!(&lanes[4..], &[0; 12]);
            }
          }
        }
        let mut writes = Vec::new();
        view.commit(SHORT, data, stride, |offset, slice| {
          writes.push((offset, slice.len()));
          Ok(())
        })?;
        assert_eq!(writes, [(2 * (SHORT - 2) * stride, 2 * stride)]);
      }
      if mode == Some(CompactHistory::Both) {
        assert!(updates.packed.is_empty());
      }
      updates.clear();
      assert!(updates.raw.is_empty() && updates.packed.is_empty());
    }
    Ok(())
  }

  #[test]
  fn shared_query_widths_use_the_same_large_buffer_and_reject_m64_after_the_switch() -> Result<()> {
    let ids = Shapes {
      long: 2,
      short: 0,
      early: Some(1),
      enabled: true,
      compact: Some(CompactHistory::Both),
    };
    for (width, pos, id, past) in [(64, 320, 1, 320), (M, 256, 0, 256), (M, 384, 2, 1920)] {
      let mut view = View::new(LONG, 512, width);
      assert_eq!(ids.choose(pos, &mut view)?, id);
      let port = Port::new(Some(ids), 512, view);
      assert_eq!((port.past, port.allocation_rows), (past, LONG - M));
    }
    assert!(ids.choose(384, &mut View::new(LONG, 512, 64)).is_err());
    Ok(())
  }

  #[test]
  fn switch_preserves_prefix_and_extends_before_commit() -> Result<()> {
    let shapes = Shapes {
      long: 0,
      short: 1,
      early: None,
      enabled: true,
      compact: None,
    };
    let cases = [
      (256, M, 1152),
      (512, M, LONG),
      (256, 64, 1088),
      (512, 64, LONG),
    ];
    for (dim, width, capacity) in cases {
      let long = View::new(LONG, dim, width);
      assert_eq!(long.capacity, capacity);
      let mut slots = vec![0; long.past()];
      for pos in (0..=SHORT).step_by(width) {
        let mut view = long;
        assert_eq!(shapes.choose(pos, &mut view)?, u32::from(pos < SHORT));
        if pos > 0 {
          view.commit(pos, &vec![pos as u16; width], 1, |offset, data| {
            slots[offset / 2..offset / 2 + data.len()].copy_from_slice(data);
            Ok(())
          })?;
        }
        for j in [0, width - 1] {
          let mut mask = vec![0; view.capacity];
          view.mask(&mut mask, pos, j);
          assert_eq!(mask.iter().filter(|&&v| v == 0).count(), pos + j + 1);
        }
      }
      for (i, &v) in slots[..SHORT].iter().enumerate() {
        assert_eq!(v as usize, (i / width + 1) * width);
      }
      assert!(shapes.choose(1, &mut long.clone()).is_err());
    }
    Ok(())
  }
}
