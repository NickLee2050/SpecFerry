//! Experimental Gemma4 W6 C512 generation. Call only after placement admission.
//! One request owns the history. Retain both shape descriptors on each graph.
use super::prefill::{bundle_row_for, placement, C, FAMILY, M};
use super::{greedy, Rotary, Table, MOE_WIDTH as H};
use crate::graph::{
  Graph,
  TensorLayout::{Nc1hwc2, Undefined},
};
use crate::runtime::{
  generation::{Generation, Mode, Phase},
  package::{open, FOUR_CARD_ORDER},
  tensor::read_f32,
  Result,
};
use crate::text::routing::{pack_updates, RoutedLayer};
use std::{path::Path, time::Instant};

struct Pair {
  graph: Graph,
  wide: u32,
}

impl Pair {
  fn load(graph: Graph, input: &str, cols: usize, bundled: bool) -> Result<Self> {
    let mut wide = None;
    for id in 0..2 {
      graph.select_shape(id)?;
      let matches = |rows| {
        let shape = [1, rows, cols as u32];
        let dims = if bundled { &shape[..] } else { &shape[1..] };
        graph
          .bind_fp16_tensor(input, false, Undefined, dims)
          .is_ok()
      };
      if matches(M as u32) {
        if wide.replace(id).is_some() {
          return Err("Duplicate wide shape".into());
        }
      } else if !matches(1) {
        return Err("Unexpected routed graph shape".into());
      }
    }
    Ok(Self {
      graph,
      wide: wide.ok_or("Missing M128 shape")?,
    })
  }

  fn select(&self, rows: usize) -> Result<&Graph> {
    self
      .graph
      .select_shape(if rows == M { self.wide } else { 1 - self.wide })?;
    Ok(&self.graph)
  }
}

struct Layer {
  attention: Pair,
  ffn: Pair,
  scale: [f32; 64],
  borrow: bool,
  pending: Vec<u16>,
  position: usize,
  irregular_rows: usize,
  timings: [u128; 7],
}

impl Layer {
  fn load(root: &Path, i: usize, dim: usize) -> Result<Self> {
    let (card, core, expert) = placement(i);
    let a = root.join(format!("a{i}"));
    let f = root.join(format!("f{i}"));
    let attention = Pair::load(
      Graph::open_pair(FOUR_CARD_ORDER[card].as_ref(), &a, 2, 3, core)?,
      "bundle",
      H + 2 * dim + C,
      true,
    )?;
    let ffn = Pair::load(
      Graph::open_pair(FOUR_CARD_ORDER[expert].as_ref(), &f, 2, 1, 0)?,
      "residual",
      H,
      false,
    )?;
    let scale = read_f32(&f.join("scale.f32"))?
      .try_into()
      .map_err(|_| "Bad scales")?;
    // Initialize the larger history once, including rows invisible in M128.
    attention
      .select(1)?
      .bind_fp16_tensor(
        "history",
        false,
        Nc1hwc2,
        &[1, 1, (C - 1) as u32, dim as u32, 16],
      )?
      .zero()?;
    Ok(Self {
      attention,
      ffn,
      scale,
      borrow: card == expert && core == 0,
      pending: Vec::new(),
      position: 0,
      irregular_rows: 0,
      timings: [0; 7],
    })
  }

  fn step(&mut self, hidden: &mut [u16], rope: &Rotary, pos: usize, rows: usize) -> Result<()> {
    if !matches!(rows, 1 | M) || pos != self.position || pos + rows > C || hidden.len() != rows * H
    {
      return Err("Invalid resident decode position or shape".into());
    }
    let dim = rope.width;
    let heads = if dim == 256 { 8 } else { 2 };
    let cols = H + dim * 2 + C;
    let start = Instant::now();
    let attention = self.attention.select(rows)?;
    let ffn = self.ffn.select(rows)?;
    let selected = start.elapsed();
    let history = attention.bind_fp16_tensor(
      "history",
      false,
      Nc1hwc2,
      &[1, 1, (C - rows) as u32, dim as u32, 16],
    )?;
    // Commit the last block after selecting the consumer shape. Its destination
    // may extend past the old M128 history. All earlier rows stay on the card.
    if !self.pending.is_empty() {
      let end = pos * dim * 16;
      history.write_range((end - self.pending.len()) * 2, &self.pending)?;
    }
    let bind = |name, out, shape: &[u32]| attention.bind_fp16_tensor(name, out, Undefined, shape);
    let mut bundle = vec![0; rows * cols];
    for (j, (row, x)) in bundle
      .chunks_exact_mut(cols)
      .zip(hidden.chunks_exact(H))
      .enumerate()
    {
      let (cos, sin) = rope.position(pos + j);
      bundle_row_for(row, x, cos, sin, pos, j, rows);
    }
    bind("bundle", false, &[1, rows as u32, cols as u32])?.write_range(0, &bundle)?;
    let mut relay = (!self.borrow).then(|| vec![0; hidden.len()]);
    let mut pair = RoutedLayer::new(attention, ffn, rows, self.scale)?;
    let prepared = start.elapsed();
    let [att, read, route, write, tail] =
      pair.execute_checked(relay.as_deref_mut(), Some(&mut self.irregular_rows))?;
    let output_start = Instant::now();
    ffn
      .bind_fp16_tensor("result", true, Undefined, &[rows as u32, H as u32])?
      .read_range(0, hidden)?;
    let span = 2 * heads * dim;
    let mut kv = vec![0; rows * span];
    bind("kv", true, &[1, rows as u32, span as u32])?.read_range(0, &mut kv)?;
    if hidden.iter().chain(&kv).any(|x| x & 0x7c00 == 0x7c00) {
      return Err("Nonfinite resident output".into());
    }
    self.pending.resize(rows * dim * 16, 0);
    pack_updates(&mut self.pending, &kv, heads, dim);
    self.timings = [
      selected,
      prepared - selected,
      att,
      read + route + write,
      pair.relay_time,
      tail - pair.relay_time,
      output_start.elapsed(),
    ]
    .map(|t| t.as_micros());
    self.position += rows;
    Ok(())
  }
}

/// Require matching reports for all 30 FFNs, attention pairs and four head slices.
pub fn generate(
  root: &Path,
  base: &Path,
  prompt: &[u32],
  limit: usize,
  head_cores: [u32; 4],
  trace: Option<&Path>,
) -> Result<Generation> {
  if let Some(dir) = trace {
    if prompt.len() != M || limit != 1 {
      return Err("Boundary tracing requires one M128 prompt and one output".into());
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
  let result = policy.run(prompt, mode, 0, |ids, pos, phase| {
    let start = Instant::now();
    let rows = if phase == Phase::Prefill { M } else { 1 };
    let mut hidden = Vec::with_capacity(ids.len() * H);
    for &id in ids {
      hidden.extend(words.lookup(id)?);
    }
    for (i, layer) in layers.iter_mut().enumerate() {
      for (j, x) in hidden.chunks_exact_mut(rows * H).enumerate() {
        layer.step(x, rope(i), pos + j * rows, rows)?;
      }
      if let Some(dir) = trace.filter(|_| matches!(i, 7 | 15 | 23)) {
        use std::io::Write;
        let bytes: Vec<_> = hidden.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::File::create_new(dir.join(format!("seg{}.f16", i / 8)))?.write_all(&bytes)?;
      }
    }
    let token = greedy(FAMILY, &refs, &hidden[hidden.len() - H..])?;
    if pos == prompt.len() {
      println!("second_token_s={:.6}", start.elapsed().as_secs_f64());
    }
    Ok(Some(token))
  })?;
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
    layer.ffn.graph.close()?;
    layer.attention.graph.close()?;
  }
  for head in heads {
    head.close()?;
  }
  Ok(result)
}
