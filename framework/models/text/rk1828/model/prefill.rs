//! Fixed W6 C512 Gemma4 MoE Prefill. The supervisor admits the whole placement
//! before launch. Head replay after decoder release is not request TTFT.
use super::{greedy, History, Rotary, Table, TextDecoder, TextModel, MOE_WIDTH as H};
use crate::fp16::from_float;
use crate::graph::{
  Graph,
  TensorLayout::{Nc1hwc2, Undefined},
};
use crate::runtime::{
  generation::{Generation, Mode, Phase},
  package::{open, FOUR_CARD_ORDER},
  tensor::{read_f32, write_words},
  Result,
};
use crate::text::routing::{pack_updates, RoutedLayer};
use std::{
  cell::OnceCell,
  collections::BTreeMap,
  fs,
  path::Path,
  time::{Duration, Instant},
};

pub(super) const M: usize = 128;
pub(super) const C: usize = 512;
pub(super) const MODEL: TextModel = TextModel::Gemma4Moe;

pub(super) struct MoeRotary {
  local: Rotary,
  global: Rotary,
}

impl MoeRotary {
  pub(super) fn open(base: &Path, extended: Option<&Path>, capacity: usize) -> Result<Self> {
    Ok(Self {
      local: Self::load(base, extended, capacity, 0)?,
      global: Self::load(base, extended, capacity, 5)?,
    })
  }

  pub(super) fn load(
    base: &Path,
    extended: Option<&Path>,
    capacity: usize,
    index: usize,
  ) -> Result<Rotary> {
    let spec = MODEL.family().layer(index)?;
    let (name, layer) = if specferry_inference::text::gemma_global_layer(index) {
      ("full_attention.f16", "layer-05")
    } else {
      ("sliding_attention.f16", "layer-00")
    };
    let dir = match extended {
      Some(root) if capacity != C => root.join(layer),
      _ => base.join("tables"),
    };
    Rotary::open(&dir.join(name), spec.width, capacity)
  }

  pub(super) fn layer(&self, index: usize) -> &Rotary {
    if specferry_inference::text::gemma_global_layer(index) {
      &self.global
    } else {
      &self.local
    }
  }
}

pub(super) fn placement(i: usize) -> (usize, u32, usize) {
  let card = usize::from(i >= 7) + usize::from(i >= 15) + usize::from(i >= 22);
  let core = (i - [0, 7, 15, 22][card]) as u32;
  let ffn = usize::from(i >= 8) + usize::from(i >= 15) + usize::from(i >= 23);
  (card, core, ffn)
}

fn bundle_row(row: &mut [u16], hidden: &[u16], cos: &[u16], sin: &[u16], pos: usize, j: usize) {
  bundle_row_for(row, hidden, cos, sin, pos, j, M)
}

pub(super) fn bundle_row_for(
  row: &mut [u16],
  hidden: &[u16],
  cos: &[u16],
  sin: &[u16],
  pos: usize,
  j: usize,
  rows: usize,
) {
  let mask = bundle_features(row, hidden, cos, sin);
  mask.fill(from_float(-10000.));
  mask[..pos].fill(0);
  mask[C - rows..=C - rows + j].fill(0);
}

pub(super) fn bundle_features<'a>(
  row: &'a mut [u16],
  hidden: &[u16],
  cos: &[u16],
  sin: &[u16],
) -> &'a mut [u16] {
  let (features, mask) = row.split_at_mut(H + cos.len() + sin.len());
  features[..H].copy_from_slice(hidden);
  features[H..H + cos.len()].copy_from_slice(cos);
  features[H + cos.len()..].copy_from_slice(sin);
  mask
}

/// Only diagnostic replays write these files. Each block uses the same input positions
/// in both implementations, independently of the attention history layout.
pub(super) struct BlockTrace<'a> {
  pub directory: &'a Path,
  pub layer: usize,
}

impl BlockTrace<'_> {
  pub fn save(
    &self,
    position: usize,
    pair: &RoutedLayer<'_>,
    kv: &[u16],
    hidden: &[u16],
  ) -> Result<()> {
    for (name, words) in [
      ("kv", kv),
      ("scores", pair.scores.as_slice()),
      ("routes", pair.weights.as_slice()),
      ("hidden", hidden),
    ] {
      let path = self
        .directory
        .join(format!("l{}-p{position}-{name}.f16", self.layer));
      write_words(&path, words, u16::to_le_bytes)?;
    }
    Ok(())
  }
}

fn save_chunk(bank: &mut History, data: &[u16]) -> Result<()> {
  let (heads, dim) = (bank.layer.heads, bank.layer.width);
  let span = 2 * heads * dim;
  if data.len() != M * span {
    return Err("Wrong KV block size".into());
  }
  for row in data.chunks_exact(span) {
    let (keys, values) = row.split_at(span / 2);
    bank.cache.append_row(keys, values)?;
  }
  Ok(())
}

struct Layer {
  attention: Graph,
  ffn: Graph,
  scale: [f32; 64],
  borrow: bool,
}

impl Layer {
  fn load(root: &Path, i: usize) -> Result<Self> {
    let (card, core, expert) = placement(i);
    let dir = root.join(i.to_string());
    if fs::read_to_string(dir.join("shape"))?.trim() != format!("{i} {M}") {
      return Err("Unexpected routed layer".into());
    }
    let scale = read_f32(&dir.join("scale.f32"))?
      .try_into()
      .map_err(|_| "Bad scale vector")?;
    let attention = open(&dir, "attention", FOUR_CARD_ORDER[card], 2, 3, core)?;
    let ffn = open(&dir, "ffn", FOUR_CARD_ORDER[expert], 2, 1, 0)?;
    Ok(Self {
      attention,
      ffn,
      scale,
      borrow: card == expert && core == 0,
    })
  }

  fn forward(
    &self,
    hidden: &mut [u16],
    rope: &Rotary,
    stats: &mut [Duration; 8],
    mut saved: Option<&mut History>,
    trace: Option<BlockTrace<'_>>,
  ) -> Result<()> {
    let dim = rope.width;
    let heads = if dim == 256 { 8 } else { 2 };
    let cols = H + 2 * dim + C;
    let span = heads * dim * 2;
    let bind =
      |name, out, shape: &[u32]| self.attention.bind_fp16_tensor(name, out, Undefined, shape);
    let input = bind("bundle", false, &[1, M as u32, cols as u32])?;
    let update = bind("kv", true, &[1, M as u32, span as u32])?;
    let history = self.attention.bind_fp16_tensor(
      "history",
      false,
      Nc1hwc2,
      &[1, 1, (C - M) as u32, dim as u32, 16],
    )?;
    let output = self
      .ffn
      .bind_fp16_tensor("result", true, Undefined, &[M as u32, H as u32])?;
    let mut pair = RoutedLayer::new(&self.attention, &self.ffn, M, self.scale)?;
    let mut bundle = vec![0; M * cols];
    let mut kv = vec![0; M * span];
    let mut packed = vec![0; M * dim * 16];
    let mut relay = (!self.borrow).then(|| vec![0; M * H]);
    let blocks = hidden.len() / (M * H);
    for (k, x) in hidden.chunks_exact_mut(M * H).enumerate() {
      let start = Instant::now();
      if k == 0 {
        history.zero()?;
      } else {
        history.write_range((k - 1) * packed.len() * 2, &packed)?;
      }
      stats[0] += start.elapsed();
      for (j, (row, h)) in bundle
        .chunks_exact_mut(cols)
        .zip(x.chunks_exact(H))
        .enumerate()
      {
        let (cos, sin) = rope.position(k * M + j);
        bundle_row(row, h, cos, sin, k * M, j);
      }
      input.write(&bundle)?;
      let times = pair.execute_with_relay(relay.as_deref_mut())?;
      for (dst, t) in stats[1..6].iter_mut().zip(times) {
        *dst += t;
      }
      let read = Instant::now();
      output.read(x)?;
      if x.iter().any(|v| v & 0x7c00 == 0x7c00) {
        return Err("Nonfinite hidden state".into());
      }
      stats[6] += read.elapsed();
      if k + 1 < blocks || saved.is_some() || trace.is_some() {
        let start = Instant::now();
        update.read(&mut kv)?;
        if kv.iter().any(|v| v & 0x7c00 == 0x7c00) {
          return Err("Nonfinite KV".into());
        }
        if let Some(ref capture) = trace {
          capture.save(k * M, &pair, &kv, x)?;
        }
        if let Some(h) = saved.as_deref_mut() {
          save_chunk(h, &kv)?;
        }
        if k + 1 < blocks {
          pack_updates(&mut packed, &kv, heads, dim);
        }
        stats[7] += start.elapsed();
      }
    }
    Ok(())
  }
}

/// A single request. Release the wide bank before opening the head, and
/// charge M1 loading and the first full KV upload to the first Decode step.
pub fn generate(
  root: &Path,
  base: &Path,
  prompt: &[u32],
  limit: usize,
  load: impl Fn(bool) -> Result<BTreeMap<String, Graph>>,
) -> Result<Generation> {
  let policy = MODEL.generation_policy(C)?;
  let mode = Mode::Generate(limit);
  policy.validate(prompt, mode)?;
  if prompt.len() % M != 0 {
    return Err("Expected complete M128 blocks".into());
  }
  let setup = Instant::now();
  let words = Table::embeddings(base, MODEL)?;
  let rotary = MoeRotary::open(base, None, C)?;
  let mut wide = (0..MODEL.family().dimensions().layers)
    .map(|i| Layer::load(root, i))
    .collect::<Result<Vec<_>>>()?;
  let prepared = setup.elapsed();
  let mut saved = Vec::new();
  let heads = OnceCell::new();
  let layers = OnceCell::new();
  let mut decoder = None;
  let mut times = [Duration::ZERO; 6];
  let result = policy.run(prompt, mode, 0, |ids, pos, phase| {
    let start = Instant::now();
    if phase == Phase::Prefill {
      let mut hidden = words.rows(ids, ids.len())?;
      for (i, layer) in wide.iter().enumerate() {
        let rope = rotary.layer(i);
        let mut bank = History::new(MODEL, i, C)?;
        layer.forward(
          &mut hidden,
          rope,
          &mut [Duration::ZERO; 8],
          Some(&mut bank),
          None,
        )?;
        if bank.cache.occupied() != ids.len() {
          return Err("Incomplete KV handoff".into());
        }
        saved.push(Some(bank));
      }
      times[0] = start.elapsed();
      for layer in wide.drain(..) {
        layer.ffn.close()?;
        layer.attention.close()?;
      }
      times[1] = start.elapsed() - times[0];
      let head_start = Instant::now();
      heads.set(load(true)?).map_err(|_| "Duplicate head")?;
      times[2] = head_start.elapsed();
      let refs = heads.get().unwrap().values().collect::<Vec<_>>();
      return Ok(Some(greedy(MODEL, &refs, &hidden[hidden.len() - H..])?));
    }
    let first = decoder.is_none();
    if first {
      layers.set(load(false)?).map_err(|_| "Duplicate decoder")?;
      times[3] = start.elapsed();
      let mut model = TextDecoder::from_graphs(base, MODEL, C, |name| {
        layers
          .get()
          .unwrap()
          .get(name)
          .or_else(|| heads.get().unwrap().get(name))
          .ok_or_else(|| format!("Missing {name}").into())
      })?;
      model.decoder.history = std::mem::take(&mut saved);
      decoder = Some(model);
      times[4] = start.elapsed();
    }
    let model = decoder.as_mut().unwrap();
    // A newly opened M1 graph has no history. Subsequent steps need just one row.
    let hidden = model.step(ids[0], pos, !first, None)?;
    let id = greedy(MODEL, &model.heads, &hidden)?;
    if first {
      times[5] = start.elapsed();
    }
    Ok(Some(id))
  })?;
  println!(
    "prepare_s={:.6} prefill_s={:.6} release_s={:.6} head_load_s={:.6}",
    prepared.as_secs_f64(),
    times[0].as_secs_f64(),
    times[1].as_secs_f64(),
    times[2].as_secs_f64()
  );
  println!(
    "m1_load_s={:.6} m1_ready_s={:.6} second_token_s={:.6}",
    times[3].as_secs_f64(),
    times[4].as_secs_f64(),
    times[5].as_secs_f64()
  );
  drop(decoder);
  for graph in layers
    .into_inner()
    .into_iter()
    .chain(heads.into_inner())
    .flat_map(|m| m.into_values())
  {
    graph.close()?;
  }
  Ok(result)
}

pub fn run(
  root: &Path,
  base: &Path,
  prompts: Vec<Vec<u32>>,
  out: &Path,
  trace: Option<&Path>,
) -> Result<()> {
  if prompts.is_empty()
    || prompts.len() > 12
    || prompts.iter().any(|p| {
      p.is_empty()
        || p.len() > C
        || p.len() % M != 0
        || p
          .iter()
          .any(|&t| t >= MODEL.family().dimensions().vocabulary)
    })
  {
    return Err("Expected complete M128 blocks up to C512".into());
  }
  if let Some(dir) = trace {
    if prompts.len() != 1 {
      return Err("Tracing needs one prompt".into());
    }
    fs::create_dir(dir)?;
  }
  let start = Instant::now();
  let words = Table::embeddings(base, MODEL)?;
  let rotary = MoeRotary::open(base, None, C)?;
  let layers = (0..MODEL.family().dimensions().layers)
    .map(|i| Layer::load(root, i))
    .collect::<Result<Vec<_>>>()?;
  println!(
    "decoder_load_s={} borrowed={}",
    start.elapsed().as_secs_f64(),
    layers.iter().filter(|l| l.borrow).count()
  );
  let mut last = Vec::new();
  for (r, prompt) in prompts.iter().enumerate() {
    let start = Instant::now();
    let mut hidden = words.rows(prompt, prompt.len())?;
    let mut stats = [Duration::ZERO; 8];
    for (i, layer) in layers.iter().enumerate() {
      let rope = rotary.layer(i);
      layer
        .forward(
          &mut hidden,
          rope,
          &mut stats,
          None,
          trace.map(|directory| BlockTrace {
            directory,
            layer: i,
          }),
        )
        .map_err(|e| format!("Layer {i}: {e}"))?;
    }
    let seconds = start.elapsed().as_secs_f64();
    println!(
      "prefill request={r} tokens={} seconds={seconds:.6} tok_s={:.3} phases_us={:?}",
      prompt.len(),
      prompt.len() as f64 / seconds,
      stats.map(|d| d.as_micros())
    );
    let row = hidden.split_off(hidden.len() - H);
    write_words(&out.join(format!("last-{r}.f16")), &row, u16::to_le_bytes)?;
    last.push(row);
  }
  for layer in layers {
    layer.ffn.close()?;
    layer.attention.close()?;
  }
  let start = Instant::now();
  let heads = (0..4)
    .map(|i| {
      open(
        base,
        &format!("head{i}"),
        FOUR_CARD_ORDER[1 + 2 * (i / 2)],
        1,
        1,
        7,
      )
    })
    .collect::<Result<Vec<_>>>()?;
  println!("head_load_s={}", start.elapsed().as_secs_f64());
  let refs = heads.iter().collect::<Vec<_>>();
  for (r, row) in last.iter().enumerate() {
    let start = Instant::now();
    let token = greedy(MODEL, &refs, row)?;
    println!(
      "head request={r} id={token} seconds={:.6}",
      start.elapsed().as_secs_f64()
    );
  }
  for head in heads {
    head.close()?;
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;
  #[test]
  fn handoff_matches_wide_history_on_both_layer_types() {
    for i in [0, 5] {
      let spec = MODEL.family().layer(i).unwrap();
      let (heads, dim) = (spec.heads, spec.width);
      let mut bank = History::new(MODEL, i, C).unwrap();
      let mut expected = vec![0; M * 2 * dim * 16];
      for (index, chunk) in expected.chunks_exact_mut(M * dim * 16).enumerate() {
        let data = (0..M * 2 * heads * dim)
          .map(|j| (j + index * 37) as u16)
          .collect::<Vec<_>>();
        save_chunk(&mut bank, &data).unwrap();
        pack_updates(chunk, &data, heads, dim);
      }
      let (k, v, _) = bank.cache.inputs().unwrap();
      let n = expected.len();
      assert!(crate::text::rows::pack_history(&k[..n], &v[..n], heads) == expected);
    }
  }
  #[test]
  fn chunks_hide_future_and_padding() {
    let mut row = vec![0; H + 2 + C];
    for pos in [0, 128, 256, 384] {
      for j in [0, 127] {
        bundle_row(&mut row, &[1; H], &[2], &[3], pos, j);
        for (s, v) in row[H + 2..].iter().enumerate() {
          assert_eq!(*v == 0, s < pos || (C - M..=C - M + j).contains(&s));
        }
      }
    }
  }
}
