//! Experimental Gemma4 W6 generation. Call only after placement admission.
//! One request owns the history. Retain both shape descriptors on each graph.
pub mod history;
pub mod stages;
mod timing;
mod window;
pub use window::audit as audit_window;
use window::View;

use super::prefill::{bundle_features, placement, BlockTrace, C, FAMILY, M};
use super::{greedy, Rotary, Table, MOE_WIDTH as H};
use crate::graph::{Graph, TensorLayout::Undefined};
use crate::runtime::{
  generation::{Generation, Mode, Phase},
  package::{open, FOUR_CARD_ORDER},
  tensor::{read_f32, read_words, write_words},
  Result,
};
use crate::text::routing::{route, RoutedLayer};
use std::{
  path::Path,
  time::{Duration, Instant},
};

struct ShapeIds {
  single: u32,
  full: u32,
  early: Option<u32>,
}

struct Pair {
  graph: Graph,
  // Physical query rows of the wide graph, shared by attention and FFN.
  width: usize,
  wide: Option<ShapeIds>,
  // Some deployments use separate narrow and wide attention graphs.
  fixed: Option<Graph>,
}

impl Pair {
  fn close(self) -> Result<()> {
    if let Some(extra) = self.fixed {
      extra.close()?;
    }
    self.graph.close()?;
    Ok(())
  }

  fn load(graph: Graph, input: &str, cols: usize, bundled: bool, width: usize) -> Result<Self> {
    let mut full = None;
    let mut single = None;
    let mut early = None;
    let triple = graph.shape_count() == 3 && width == M && !bundled;
    for id in 0..(if triple { 3 } else { 2 }) {
      graph.select_shape(id)?;
      let matches = |rows| {
        let shape = [1, rows, cols as u32];
        let dims = if bundled { &shape[..] } else { &shape[1..] };
        graph
          .bind_fp16_tensor(input, false, Undefined, dims)
          .is_ok()
      };
      let slot = if matches(width as u32) {
        &mut full
      } else if matches(1) {
        &mut single
      } else if triple && matches(64) {
        &mut early
      } else {
        return Err("Unexpected routed graph shape".into());
      };
      if slot.replace(id).is_some() {
        return Err("Duplicate routed graph shape".into());
      }
    }
    Ok(Self {
      graph,
      width,
      wide: Some(ShapeIds {
        single: single.ok_or("Missing one-row Gemma shape")?,
        full: full.ok_or("Missing wide Gemma shape")?,
        early,
      }),
      fixed: None,
    })
  }

  fn select(&self, rows: usize) -> Result<&Graph> {
    if let Some(ids) = &self.wide {
      let id = if rows == 1 {
        ids.single
      } else if rows == self.width {
        ids.full
      } else if rows == 64 {
        ids.early.ok_or("Missing short Gemma FFN shape")?
      } else {
        return Err("Unexpected Gemma block width".into());
      };
      self.graph.select_shape(id)?;
    } else if rows != 1 {
      if rows != self.width {
        return Err("Expected one row or one full Gemma block".into());
      }
      return self
        .fixed
        .as_ref()
        .ok_or_else(|| "Missing fixed wide Gemma graph".into());
    }
    Ok(&self.graph)
  }

  fn consumer(
    &self,
    shapes: Option<history::Shapes>,
    pos: usize,
    view: &mut View,
  ) -> Result<&Graph> {
    let graph = self.select(view.rows)?;
    if let Some(shapes) = shapes.filter(|_| view.rows == self.width) {
      graph.select_shape(shapes.choose(pos, view)?)?;
    }
    Ok(graph)
  }
}

#[derive(Clone, Copy, Default)]
struct LayerTime {
  calls: usize,
  sum: [Duration; 9],
}

struct Layer {
  attention: Pair,
  history_shapes: Option<history::Shapes>,
  context: usize,
  ffn: Pair,
  scale: [f32; 64],
  borrow: bool,
  pending: history::Updates,
  position: usize,
  irregular_rows: usize,
  timings: [u128; 7],
  detail: Option<timing::Detail>,
  narrow_end: usize,
  prepared: bool,
}

enum Hidden<'a> {
  Inline(&'a mut [u16]),
  Forward {
    data: &'a mut Vec<u16>,
    sender: &'a std::sync::mpsc::Sender<Vec<u16>>,
    sent: &'a mut Option<Instant>,
  },
}

impl Hidden<'_> {
  fn values(&mut self) -> &mut [u16] {
    match self {
      Self::Inline(data) => data,
      Self::Forward { data, .. } => data,
    }
  }

  fn forward(&mut self, capture: bool) -> Result<bool> {
    let Self::Forward { data, sender, sent } = self else {
      return Ok(false);
    };
    if data.iter().any(|v| v & 0x7c00 == 0x7c00) {
      return Err("Nonfinite resident output before handoff".into());
    }
    // Only audit needs a private snapshot after the next owner takes the allocation.
    let rows = if capture {
      data.to_vec()
    } else {
      std::mem::take(*data)
    };
    **sent = Some(Instant::now());
    sender.send(rows).map_err(|_| "MoE handoff cancelled")?;
    Ok(true)
  }
}

enum Capture<'a> {
  Stages(BlockTrace<'a>),
  Audit(BlockTrace<'a>, Option<&'a [u16]>),
}

impl Capture<'_> {
  fn save(
    self,
    pos: usize,
    pair: &RoutedLayer<'_>,
    kv: &[u16],
    hidden: &[u16],
    attention: &Graph,
    ffn: &Graph,
  ) -> Result<()> {
    let (trace, fixed) = match self {
      Self::Stages(trace) => return trace.save(pos, pair, kv, hidden),
      Self::Audit(trace, fixed) => (trace, fixed),
    };
    trace.save(pos, pair, kv, hidden)?;
    let save = |name, values: &[u16]| {
      let file = format!("l{}-p{pos}-{name}.f16", trace.layer);
      write_words(&trace.directory.join(file), values, u16::to_le_bytes)
    };
    let rows = (hidden.len() / H) as u32;
    let shape = &[rows, H as u32];
    let mut scores = vec![0; pair.scores.len()];
    // Re-read the completed graph output. The CPU may have rescaled its own copy.
    attention
      .bind_fp16_tensor("scores", true, Undefined, &[rows, 64])?
      .read(&mut scores)?;
    save("raw", &scores)?;
    let residual = attention.bind_fp16_tensor("residual", true, Undefined, shape)?;
    let mut values = vec![0; hidden.len()];
    residual.read(&mut values)?;
    save("residual", &values)?;
    if let Some(weights) = fixed {
      // Only L0 borrows the same residual twice. Keep the natural output for L1.
      if trace.layer != 0 || rows != M as u32 || weights.len() != pair.weights.len() {
        return Err("Expected fixed routes for a complete L0 block".into());
      }
      save("fixed-routes", weights)?;
      ffn
        .bind_fp16_tensor("scales", false, Undefined, &[rows, 64])?
        .write(weights)?;
      let input = ffn.bind_fp16_tensor("residual", false, Undefined, shape)?;
      ffn.run_with_tensor(&residual, &input)?;
      ffn
        .bind_fp16_tensor("result", true, Undefined, shape)?
        .read(&mut values)?;
      save("fixed-hidden", &values)?;
      if values.iter().any(|v| v & 0x7c00 == 0x7c00) {
        return Err("Nonfinite fixed-route FFN output".into());
      }
    }
    Ok(())
  }
}

impl Layer {
  fn load(root: &Path, i: usize, dim: usize) -> Result<Self> {
    Self::placed(root, i, dim, placement(i))
  }

  fn placed(root: &Path, i: usize, dim: usize, location: (usize, u32, usize)) -> Result<Self> {
    let (card, core, expert) = location;
    let a = root.join(format!("a{i}"));
    let attention = Pair::load(
      Graph::open_pair(FOUR_CARD_ORDER[card].as_ref(), &a, 2, 3, core)?,
      "bundle",
      H + 2 * dim + C,
      true,
      M,
    )?;
    Self::with_attention(
      attention,
      root,
      i,
      dim,
      C,
      (card == expert && core == 0, expert),
      None,
    )
  }

  fn with_attention(
    attention: Pair,
    root: &Path,
    i: usize,
    dim: usize,
    context: usize,
    (borrow, expert): (bool, usize),
    history_shapes: Option<history::Shapes>,
  ) -> Result<Self> {
    let f = root.join(format!("f{i}"));
    let count = if history_shapes.is_some_and(|s| s.early.is_some()) {
      3
    } else {
      2
    };
    let ffn = Pair::load(
      Graph::open_multi(FOUR_CARD_ORDER[expert].as_ref(), &f, 2, 1, 0, count)?,
      "residual",
      H,
      false,
      attention.width,
    )?;
    let scale = read_f32(&f.join("scale.f32"))?
      .try_into()
      .map_err(|_| "Bad scales")?;
    let mut layer = Self {
      attention,
      history_shapes,
      ffn,
      scale,
      borrow,
      context,
      pending: history::Updates::default(),
      position: 0,
      irregular_rows: 0,
      timings: [0; 7],
      detail: None,
      narrow_end: 0,
      prepared: false,
    };
    layer.reset(dim)?;
    Ok(layer)
  }

  fn history_port(&self, dim: usize, rows: usize) -> history::Port {
    history::Port::new(self.history_shapes, dim, View::new(self.context, dim, rows))
  }

  fn reset(&mut self, dim: usize) -> Result<()> {
    // Clear the largest physical view before choosing the next request's width.
    self.attention.width = self.ffn.width;
    if let Some(fixed) = &self.attention.fixed {
      if let Some(shapes) = self.history_shapes {
        fixed.select_shape(shapes.long)?;
      }
      self
        .history_port(dim, self.attention.width)
        .bind(fixed, None)?
        .zero()?;
    }
    // Include rows invisible in the wide graph and discard the last uncommitted block.
    self
      .history_port(dim, 1)
      .bind(self.attention.select(1)?, None)?
      .zero()?;
    self.pending.clear();
    self.position = 0;
    self.irregular_rows = 0;
    self.narrow_end = 0;
    self.prepared = false;
    Ok(())
  }

  fn commit_pending(
    &self,
    view: View,
    attention: &Graph,
    dim: usize,
    detail: &mut timing::Detail,
    mark: &mut Option<Instant>,
  ) -> Result<()> {
    let commit = |target: View, graph: &Graph, trim: bool| -> Result<usize> {
      let port = history::Port::new(self.history_shapes, dim, target);
      let stride = port.stride();
      let mut data = self.pending.get(port);
      if data.is_empty() {
        return Err("Missing MoE history update".into());
      }
      if trim {
        data = target.retained(self.position, self.narrow_end, data, stride);
        if data.is_empty() {
          return Ok(0);
        }
      }
      let tensor = port.bind(graph, None)?;
      target.commit(self.position, data, stride, |offset, values| {
        Ok(tensor.write_range(offset, values)?)
      })?;
      Ok(std::mem::size_of_val(data))
    };
    let bytes = commit(view, attention, false)?;
    if view.rows == self.attention.width {
      detail.wide_bytes = bytes;
      if self.history_shapes.is_some() && self.detail.is_some() {
        detail.history.commit(view, self.position);
      }
      detail.io[0] = timing::lap(mark);
    } else {
      detail.narrow_bytes = bytes;
      detail.io[1] = timing::lap(mark);
    }
    if view.rows == self.attention.width && self.attention.fixed.is_some() {
      let narrow = View::new(self.context, dim, 1);
      detail.narrow_bytes = commit(narrow, self.attention.select(1)?, true)?;
      detail.io[1] = timing::lap(mark);
    }
    Ok(())
  }

  // Only precommit when the next consumer is known to be another full block.
  fn prepare_wide(&mut self, dim: usize) -> Result<()> {
    let width = self.attention.width;
    let port = self.history_port(dim, width);
    if self.prepared
      || self.pending.get(port).len() != width * port.stride()
      || self.position + width > self.context
      || self.attention.fixed.is_none()
    {
      return Err("Invalid early MoE history write".into());
    }
    let start = Instant::now();
    let mut mark = self.detail.map(|_| start);
    let mut update = timing::Detail::default();
    // The next block may be the first long one. Select it before writing its prefix.
    let mut view = View::new(self.context, dim, width);
    let attention = self
      .attention
      .consumer(self.history_shapes, self.position, &mut view)?;
    self.commit_pending(view, attention, dim, &mut update, &mut mark)?;
    self.prepared = true;
    self.timings[1] += start.elapsed().as_micros();
    if let Some(detail) = &mut self.detail {
      detail.parts = self.timings;
      detail.io[0] += update.io[0];
      detail.io[1] += update.io[1];
      detail.wide_bytes += update.wide_bytes;
      detail.narrow_bytes += update.narrow_bytes;
      detail.history.add(update.history);
    }
    Ok(())
  }

  fn step(
    &mut self,
    hidden: &mut [u16],
    rope: &Rotary,
    pos: usize,
    valid: usize,
    trace: Option<Capture<'_>>,
    timing: Option<&mut LayerTime>,
  ) -> Result<()> {
    self.execute(Hidden::Inline(hidden), rope, pos, valid, trace, timing)
  }

  fn execute(
    &mut self,
    mut buffer: Hidden<'_>,
    rope: &Rotary,
    pos: usize,
    valid: usize,
    trace: Option<Capture<'_>>,
    timing: Option<&mut LayerTime>,
  ) -> Result<()> {
    let hidden = buffer.values();
    let rows = hidden.len() / H;
    if pos == 0 && rows == 64 && self.history_shapes.is_some_and(|s| s.early.is_some()) {
      // Only the first block may change the query width. Later blocks share its KV layout.
      self.attention.width = rows;
    }
    let width = self.attention.width;
    if (rows != 1 && rows != width)
      || (width == 64 && rows == width && valid != width)
      || !(1..=rows).contains(&valid)
      || pos != self.position
      || pos + rows > self.context
      || (self.prepared && rows != width)
      || hidden.len() != rows * H
    {
      return Err("Invalid resident decode position or shape".into());
    }
    let dim = rope.width;
    let port = self.history_port(dim, rows);
    if rows == width && pos != 0 && self.pending.get(port).len() != width * port.stride() {
      return Err("Invalid MoE block history size".into());
    }
    let heads = if dim == 256 { 8 } else { 2 };
    let mut view = View::new(self.context, dim, rows);
    let start = Instant::now();
    let attention = self
      .attention
      .consumer(self.history_shapes, pos, &mut view)?;
    let cols = H + dim * 2 + view.capacity;
    let ffn = self.ffn.select(rows)?;
    let selected = start.elapsed();
    let mut mark = self.detail.as_ref().map(|_| Instant::now());
    let mut detail = timing::Detail::default();
    // Commit the last block after selecting the consumer shape. Its destination
    // may extend past the old history allocation. All earlier rows stay on the card.
    if !std::mem::take(&mut self.prepared) && pos > 0 {
      self.commit_pending(view, attention, dim, &mut detail, &mut mark)?;
    }
    let bind = |name, out, shape: &[u32]| attention.bind_fp16_tensor(name, out, Undefined, shape);
    let mut bundle = vec![0; rows * cols];
    for (j, (row, x)) in bundle
      .chunks_exact_mut(cols)
      .zip(hidden.chunks_exact(H))
      .enumerate()
    {
      let (cos, sin) = rope.position(pos + j);
      let mask = bundle_features(row, x, cos, sin);
      view.mask(mask, pos, j);
    }
    detail.io[2] = timing::lap(&mut mark);
    bind("bundle", false, &[1, rows as u32, cols as u32])?.write_range(0, &bundle)?;
    detail.io[3] = timing::lap(&mut mark);
    let mut relay = (!self.borrow).then(|| vec![0; hidden.len()]);
    let mut pair = RoutedLayer::new(attention, ffn, rows, self.scale)?;
    let prepared = start.elapsed();
    let [att, read, route, write, tail] =
      pair.execute_checked(relay.as_deref_mut(), Some(&mut self.irregular_rows))?;
    let output_start = Instant::now();
    mark = mark.map(|_| output_start);
    ffn
      .bind_fp16_tensor("result", true, Undefined, &[rows as u32, H as u32])?
      .read_range(0, hidden)?;
    detail.io[4] = timing::lap(&mut mark);
    let sent = buffer.forward(trace.is_some())?;
    let hidden = buffer.values();
    if sent {
      detail.io[6] = timing::lap(&mut mark);
    }
    let span = 2 * heads * dim;
    let mut kv = vec![0; rows * span];
    bind("kv", true, &[1, rows as u32, span as u32])?.read_range(0, &mut kv)?;
    detail.io[5] = timing::lap(&mut mark);
    if (!sent && hidden.iter().any(|x| x & 0x7c00 == 0x7c00))
      || kv.iter().any(|x| x & 0x7c00 == 0x7c00)
    {
      return Err("Nonfinite resident output".into());
    }
    detail.io[6] += timing::lap(&mut mark);
    kv.truncate(valid * span);
    if let Some(capture) = trace {
      pair.scores.truncate(valid * 64);
      pair.weights.truncate(valid * 64);
      capture.save(pos, &pair, &kv, &hidden[..valid * H], attention, ffn)?;
    }
    detail.io[7] = self
      .pending
      .store(self.history_shapes, kv, heads, dim, self.detail.is_some());
    let output = output_start.elapsed();
    let input = prepared - selected;
    let relay = pair.relay_time;
    let ffn = tail - relay;
    self.timings = [
      selected,
      input,
      att,
      read + route + write,
      relay,
      ffn,
      output,
    ]
    .map(|t| t.as_micros());
    if self.detail.is_some() {
      if self.history_shapes.is_some() {
        detail.history.execute(view, pos);
      }
      detail.parts = self.timings;
      self.detail = Some(detail);
    }
    if let Some(timing) = timing {
      timing.calls += 1;
      let parts = [selected, input, att, read, route, write, relay, ffn, output];
      for (sum, time) in timing.sum.iter_mut().zip(parts) {
        *sum += time;
      }
    }
    self.position += valid;
    Ok(())
  }
}

fn fixed_routes(directory: &Path, rows: usize, scale: &[f32]) -> Result<Vec<Vec<u16>>> {
  (0..rows)
    .step_by(M)
    .map(|pos| {
      let load = |field| read_words(&directory.join(format!("l0-p{pos}-{field}.f16")));
      let scores = load("scores")?;
      let weights = load("routes")?;
      let mut actual = vec![0; M * 64];
      route(&scores, scale, &mut actual)?;
      if weights != actual {
        return Err("Reference routes disagree with the L0 scores and expert scales".into());
      }
      Ok(weights)
    })
    .collect()
}

/// Registered fixed graphs used only in the M128 part of a controlled replay.
pub struct FixedGraphs<'a> {
  pub root: &'a Path,
  pub attention: bool,
  pub ffn: bool,
}

impl FixedGraphs<'_> {
  fn install(&self, layer: &mut Layer, index: usize, dim: usize) -> Result<()> {
    self.install_at(layer, index, dim, placement(index))
  }

  fn install_at(
    &self,
    layer: &mut Layer,
    index: usize,
    dim: usize,
    location: (usize, u32, usize),
  ) -> Result<()> {
    let (card, core, expert) = location;
    let dir = self.root.join(index.to_string());
    if std::fs::read_to_string(dir.join("shape"))?.trim() != format!("{index} {M}")
      || read_f32(&dir.join("scale.f32"))? != layer.scale
    {
      return Err("Incompatible fixed graph metadata".into());
    }
    if self.attention {
      layer.attention.fixed = Some(open(&dir, "attention", FOUR_CARD_ORDER[card], 2, 3, core)?);
    }
    if self.ffn {
      layer.ffn.fixed = Some(open(&dir, "ffn", FOUR_CARD_ORDER[expert], 2, 1, 0)?);
    }
    layer.reset(dim)
  }
}

/// Diagnostic only. The last supplied ID is consumed by M1 without loading a head.
pub fn audit(
  root: &Path,
  base: &Path,
  ids: &[u32],
  depth: usize,
  output: &Path,
  reference: Option<&Path>,
  graphs: Option<FixedGraphs<'_>>,
) -> Result<()> {
  let rows = ids.len().checked_sub(1).ok_or("Missing M1 append")?;
  if !matches!(depth, 1 | 6)
    || !(M..C).contains(&rows)
    || rows % M != 0
    || ids.iter().any(|&id| id >= FAMILY.vocabulary())
  {
    return Err("Expected 1 or 6 layers and full M128 blocks with one valid append".into());
  }
  let fixed = match reference {
    Some(dir) => fixed_routes(dir, rows, &read_f32(&root.join("f0/scale.f32"))?)?,
    None => Vec::new(),
  };
  if graphs.as_ref().is_some_and(|g| g.ffn && depth != 1) {
    return Err("Co-resident fixed and paired FFN is budgeted only for L0".into());
  }
  let tables = base.join("tables");
  let words = Table::open(
    &tables.join("embed_tokens.bf16"),
    H,
    FAMILY.vocabulary(),
    (H as f32).sqrt(),
  )?;
  let local = Rotary::open(&tables.join("sliding_attention.f16"), 256, C)?;
  let global = Rotary::open(&tables.join("full_attention.f16"), 512, C)?;
  let rope = |i: usize| if i == 5 { &global } else { &local };
  let mut initial = Vec::with_capacity(ids.len() * H);
  for &id in ids {
    initial.extend(words.lookup(id)?);
  }
  std::fs::create_dir(output)?;
  write_words(&output.join("input.u32"), ids, u32::to_le_bytes)?;
  let mut layers = (0..depth)
    .map(|i| {
      let dim = rope(i).width;
      let mut layer = Layer::load(root, i, dim)?;
      if let Some(graphs) = &graphs {
        graphs.install(&mut layer, i, dim)?;
      }
      Ok(layer)
    })
    .collect::<Result<Vec<_>>>()?;
  let reset = output.join("reset");
  for pass in 0..if depth == 6 { 2 } else { 1 } {
    let directory = if pass == 0 {
      output
    } else {
      std::fs::create_dir(&reset)?;
      for (i, layer) in layers.iter_mut().enumerate() {
        layer.reset(rope(i).width)?;
      }
      reset.as_path()
    };
    let mut hidden = initial.clone();
    let (prefill, append) = hidden.split_at_mut(rows * H);
    for (offset, data, width) in [(0, prefill, M), (rows, append, 1)] {
      for (i, layer) in layers.iter_mut().enumerate() {
        for (j, block) in data.chunks_exact_mut(width * H).enumerate() {
          let pos = offset + j * width;
          let routes = if i == 0 && width == M {
            fixed.get(j).map(Vec::as_slice)
          } else {
            None
          };
          let trace = BlockTrace {
            directory,
            layer: i,
          };
          let before = layer.irregular_rows;
          layer.step(
            block,
            rope(i),
            pos,
            width,
            Some(Capture::Audit(trace, routes)),
            None,
          )?;
          println!(
            "audit_pass={pass} layer={i} position={pos} rows={width} irregular_rows={}",
            layer.irregular_rows - before
          );
        }
      }
    }
  }
  for layer in layers {
    layer.ffn.close()?;
    layer.attention.close()?;
  }
  Ok(())
}

/// Require matching reports for all 30 FFNs, attention pairs and four head slices.
pub fn generate(
  root: &Path,
  base: &Path,
  prompt: &[u32],
  limit: usize,
  head_cores: [u32; 4],
  trace: Option<&Path>,
  phase_times: bool,
) -> Result<Generation> {
  if let Some(dir) = trace {
    if !(M..C).contains(&prompt.len()) || prompt.len() % M != 0 || limit != 1 {
      return Err("Boundary tracing requires full M128 blocks and one output".into());
    }
    std::fs::create_dir(dir)?;
  }
  let policy = FAMILY.generation_policy(C)?;
  let mode = Mode::Generate(limit);
  policy.validate(prompt, mode)?;
  if prompt.len() % M != 0 || head_cores.iter().any(|&k| k >= 8) {
    return Err("Expected full M128 blocks and valid head placement".into());
  }
  let start = Instant::now();
  let tables = base.join("tables");
  let words = Table::open(
    &tables.join("embed_tokens.bf16"),
    H,
    FAMILY.vocabulary(),
    (H as f32).sqrt(),
  )?;
  let local = Rotary::open(&tables.join("sliding_attention.f16"), 256, C)?;
  let global = Rotary::open(&tables.join("full_attention.f16"), 512, C)?;
  let rope = |i: usize| if i % 6 == 5 { &global } else { &local };
  let mut layers = (0..FAMILY.layer_count())
    .map(|i| Layer::load(root, i, rope(i).width))
    .collect::<Result<Vec<_>>>()?;
  let heads = (0..4)
    .map(|i| {
      open(
        base,
        &format!("head{i}"),
        FOUR_CARD_ORDER[i],
        1,
        1,
        head_cores[i],
      )
    })
    .collect::<Result<Vec<_>>>()?;
  println!("resident_setup_s={:.6}", start.elapsed().as_secs_f64());
  let refs = heads.iter().collect::<Vec<_>>();
  let phase_times = phase_times && trace.is_none();
  let mut detail = phase_times.then(|| vec![[LayerTime::default(); 3]; layers.len()]);
  let mut totals = [(0usize, Duration::ZERO, Duration::ZERO); 3];
  let mut second = None;
  let result = policy.run(prompt, mode, 0, |ids, pos, phase| {
    let start = Instant::now();
    let slot = match phase {
      Phase::Prefill => 0,
      Phase::Decode if pos == prompt.len() => 1,
      Phase::Decode => 2,
    };
    let rows = if phase == Phase::Prefill { M } else { 1 };
    let mut hidden = Vec::with_capacity(ids.len() * H);
    for &id in ids {
      hidden.extend(words.lookup(id)?);
    }
    for (i, layer) in layers.iter_mut().enumerate() {
      for (j, x) in hidden.chunks_exact_mut(rows * H).enumerate() {
        layer.step(
          x,
          rope(i),
          pos + j * rows,
          rows,
          trace.map(|directory| {
            Capture::Stages(BlockTrace {
              directory,
              layer: i,
            })
          }),
          detail.as_mut().map(|d| &mut d[i][slot]),
        )?;
      }
      if let Some(dir) = trace.filter(|_| matches!(i, 7 | 15 | 23)) {
        use std::io::Write;
        let bytes: Vec<_> = hidden.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::File::create_new(dir.join(format!("seg{}.f16", i / 8)))?.write_all(&bytes)?;
      }
    }
    let pick = phase_times.then(Instant::now);
    let token = greedy(FAMILY, &refs, &hidden[hidden.len() - H..])?;
    if phase_times || slot == 1 {
      let end = Instant::now();
      if slot == 1 {
        second = Some(end - start);
      }
      if let Some(pick) = pick {
        let (steps, greedy, wall) = &mut totals[slot];
        *steps += 1;
        *greedy += end - pick;
        *wall += end - start;
      }
    }
    Ok(Some(token))
  })?;
  if let Some(wait) = second {
    println!("second_token_s={:.6}", wait.as_secs_f64());
  }
  if let Some(detail) = detail {
    let names = ["prefill", "first_decode", "remaining_decode"];
    for (slot, phase) in names.iter().enumerate() {
      let (steps, greedy, wall) = totals[slot];
      if steps == 0 {
        continue;
      }
      println!(
        "resident_phase={phase} steps={steps} layers={} input_tokens={} greedy_us={} step_us={}",
        detail.len(),
        prompt.len(),
        greedy.as_micros(),
        wall.as_micros()
      );
      for (layer, times) in detail.iter().enumerate() {
        let LayerTime { calls, sum } = times[slot];
        let [sel, inp, att, read, cpu, write, relay, ffn, out] = sum.map(|t| t.as_micros());
        println!(
          "resident_phase={phase} layer={layer} calls={calls} select_us={sel} input_us={inp} \
           attention_us={att} route_read_us={read} route_cpu_us={cpu} route_write_us={write} \
           relay_us={relay} ffn_us={ffn} output_us={out}"
        );
      }
    }
  }
  for (index, layer) in layers.into_iter().enumerate() {
    if trace.is_some() {
      println!(
        "layer={index} select_input_att_route_relay_ffn_output_us={:?}",
        layer.timings
      );
    }
    println!(
      "diagnostic_layer={index} irregular_rows={}",
      layer.irregular_rows
    );
    layer.ffn.close()?;
    layer.attention.close()?;
  }
  for head in heads {
    head.close()?;
  }
  Ok(result)
}
