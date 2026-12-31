//! Gemma4 MoE. A producer probe uses eight-expert groups to bound command-buffer size.
use super::{
  checkpoint::Architecture,
  network::{Network, Parameters},
};
use crate::deploy::{
  onnx::{int, F32},
  reference::{project, project_rows},
};
use rayon::prelude::*;
use specferry_inference::Result;

pub(super) const EXPERTS: usize = 64;
const TOP: usize = 8;
const INNER: usize = 704;

/// Static first-block probes have an empty KV prefix. The projected current
/// keys occupy the last `rows` slots, with the future part masked on each row.
pub(super) fn probe_input(
  c: &Architecture,
  index: usize,
  rows: usize,
  capacity: usize,
  hidden: &[f32],
) -> Result<Vec<u16>> {
  if rows == 0 || rows > capacity || hidden.len() != rows * c.width {
    return Err("Invalid probe input dimensions".into());
  }
  let rope = c.rotary(&c.family.layer(index)?)?;
  let mut bundle = Vec::with_capacity(rows * (c.width + 2 * rope.width() + capacity));
  for (position, row) in hidden.chunks_exact(c.width).enumerate() {
    for value in row.iter().copied().chain(rope.row(position)) {
      let half = half::f16::from_f32(value);
      if !half.is_finite() {
        return Err("Nonfinite FP16 probe input".into());
      }
      bundle.push(half.to_bits());
    }
    let mask = bundle.len();
    bundle.resize(mask + capacity, half::f16::from_f32(-10000.).to_bits());
    let start = mask + capacity - rows;
    bundle[start..=start + position].fill(0);
  }
  Ok(bundle)
}

pub(super) fn gelu(x: f32) -> f32 {
  0.5 * x * (1. + ((2. / std::f32::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
}

pub(super) fn norm(x: &mut [f32], weight: Option<&[f32]>, eps: f32, qwen: bool) {
  let variance = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
  let scale = (variance + eps).sqrt().recip();
  for (index, item) in x.iter_mut().enumerate() {
    *item *= scale;
    if let Some(w) = weight {
      *item *= if qwen { 1. + w[index] } else { w[index] };
    }
  }
}

pub(super) fn softmax(x: &mut [f32]) {
  let peak = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
  for item in x.iter_mut() {
    *item = (*item - peak).exp();
  }
  let total = x.iter().sum::<f32>();
  for v in x {
    *v /= total;
  }
}

struct Routing {
  inputs: Vec<f32>,
  weights: Vec<Vec<(usize, f32)>>,
}

fn route(weights: &Parameters, h: usize, eps: f32, residual: &[f32]) -> Result<Routing> {
  let mut inputs = residual.to_vec();
  let mut selected = Vec::new();
  for row in inputs.chunks_exact_mut(h) {
    let mut x = row.to_vec();
    norm(&mut x, None, eps, false);
    for (v, s) in x.iter_mut().zip(&weights["router.scale"]) {
      *v = *v * s * (h as f32).sqrt().recip();
    }
    let mut scores = project(&x, &weights["router.proj.weight"])?;
    softmax(&mut scores);
    let mut indices = (0..EXPERTS).collect::<Vec<_>>();
    indices.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    indices.truncate(TOP);
    let total = indices.iter().map(|&i| scores[i]).sum::<f32>();
    let scale = &weights["router.per_expert_scale"];
    selected.push(
      indices
        .into_iter()
        .map(|i| (i, scores[i] / total * scale[i]))
        .collect(),
    );
    norm(
      row,
      Some(&weights["pre_feedforward_layernorm_2.weight"]),
      eps,
      false,
    );
  }
  Ok(Routing {
    inputs,
    weights: selected,
  })
}

// The comparison path only reads selected expert matrices in the original checkpoint order.
pub(super) fn sparse(w: &Parameters, h: usize, eps: f32, residual: &[f32]) -> Result<Vec<f32>> {
  let plan = route(w, h, eps, residual)?;
  let mut out = vec![0.; residual.len()];
  let block = h * INNER;
  for ((x, choices), y) in plan
    .inputs
    .chunks_exact(h)
    .zip(plan.weights)
    .zip(out.chunks_exact_mut(h))
  {
    for (i, scale) in choices {
      let data = &w["experts.gate_up_proj"][2 * i * block..][..2 * block];
      let mut pair = project(x, data)?;
      let (gate, up) = pair.split_at_mut(INNER);
      for (g, u) in gate.iter_mut().zip(up) {
        *g = gelu(*g) * *u;
      }
      let down = project(gate, &w["experts.down_proj"][i * block..][..block])?;
      for (v, d) in y.iter_mut().zip(down) {
        *v += d * scale;
      }
    }
  }
  Ok(out)
}

struct Group {
  gate: Vec<f32>,
  up: Vec<f32>,
  down: Vec<f32>,
}

fn group(w: &Parameters, h: usize, start: usize, count: usize) -> Group {
  let width = count * INNER;
  let block = h * INNER;
  let pair = &w["experts.gate_up_proj"][2 * start * block..][..2 * count * block];
  let mut gate = Vec::with_capacity(count * block);
  let mut up = Vec::with_capacity(count * block);
  for chunk in pair.chunks_exact(2 * block) {
    gate.extend_from_slice(&chunk[..block]);
    up.extend_from_slice(&chunk[block..]);
  }
  let mut down = vec![0.; h * width];
  let data = &w["experts.down_proj"][start * block..][..count * block];
  down
    .par_chunks_exact_mut(width)
    .enumerate()
    .for_each(|(j, row)| {
      for (target, src) in row.chunks_exact_mut(INNER).zip(data.chunks_exact(block)) {
        target.copy_from_slice(&src[j * INNER..][..INNER]);
      }
    });
  Group { gate, up, down }
}

/// Compare the packed route against sparse execution before publishing a graph.
pub(super) fn check(
  w: &Parameters,
  h: usize,
  eps: f32,
  sample: &[f32],
  count: usize,
) -> Result<f64> {
  let reference = sparse(w, h, eps, sample)?;
  let plan = route(w, h, eps, sample)?;
  let rows = sample.len() / h;
  let mut actual = vec![0.; sample.len()];
  for start in (0..EXPERTS).step_by(count) {
    let block = group(w, h, start, count);
    let mut gate = project_rows(&plan.inputs, rows, &block.gate)?;
    let up = project_rows(&plan.inputs, rows, &block.up)?;
    for (i, (x, y)) in gate.iter_mut().zip(up).enumerate() {
      let row = i / (count * INNER);
      let expert = start + i / INNER % count;
      let scale = plan.weights[row]
        .iter()
        .find(|&&(e, _)| e == expert)
        .map_or(0., |t| t.1);
      *x = gelu(*x) * y * scale;
    }
    let branch = project_rows(&gate, rows, &block.down)?;
    for (x, y) in actual.iter_mut().zip(branch) {
      *x += y;
    }
  }
  let mut err = 0.;
  let mut norm = 0.;
  for (a, b) in actual.into_iter().zip(reference) {
    err += f64::from(a - b).powi(2);
    norm += f64::from(b).powi(2);
  }
  let ratio = (err / norm).sqrt();
  if !ratio.is_finite() || ratio >= 1e-5 {
    return Err(format!("Packed expert relative L2 {ratio}").into());
  }
  Ok(ratio)
}

impl Network<'_> {
  fn sum(&mut self, x: &str, axis: i64, keep: i64, name: &str) -> String {
    let axes = self.g.integers(&format!("{name}_axes"), &[axis]);
    self
      .g
      .node("ReduceSum", &[x, &axes], name, &[int("keepdims", keep)])
  }
  pub(super) fn router_scores(&mut self, x: &str, channel_softmax: bool) -> String {
    let (h, m) = (self.c.width, self.rows);
    let normalized = self.rms(x, None, "router_norm");
    let scale = self.tensor("router_scale", &[h], &self.weights["router.scale"]);
    let scaled = self
      .g
      .node("Mul", &[&normalized, &scale], "router_scaled", &[]);
    let scaled = self.scale(&scaled, (h as f32).sqrt().recip(), "router_prepared");
    let scores = self.linear(&scaled, h, "router.proj", "router_scores");
    if !channel_softmax {
      return self
        .g
        .node("Softmax", &[&scores], "router_probs", &[int("axis", -1)]);
    }
    // The two compiled widths must normalize per row over the explicit expert axis.
    let channels = self
      .g
      .reshape(&scores, "router_channels", &[m, EXPERTS, 1, 1]);
    let p = self
      .g
      .node("Softmax", &[&channels], "router_softmax", &[int("axis", 1)]);
    self.g.reshape(&p, "router_probs", &[m, EXPERTS])
  }

  pub(super) fn experts(&mut self, residual: &str) -> Result<String> {
    let (h, m) = (self.c.width, self.rows);
    let x = self.g.reshape(residual, "router_input", &[m, h]);
    let p = self.router_scores(&x, false);
    let count = self.g.integers("expert_count", &[TOP as i64]);
    self.g.branch(
      "TopK",
      &[&p, &count],
      &["chosen", "selected"],
      "routing",
      &[int("axis", -1), int("largest", 1), int("sorted", 1)],
    );
    let total = self.sum("chosen", 1, 1, "router_total");
    let normalized = self
      .g
      .node("Div", &["chosen", &total], "router_weights", &[]);
    let learned = self.tensor(
      "expert_gain",
      &[EXPERTS],
      &self.weights["router.per_expert_scale"],
    );
    let selected = self.g.node(
      "Gather",
      &[&learned, "selected"],
      "router_gain",
      &[int("axis", 0)],
    );
    let gains = self.g.node("Mul", &[&selected, &normalized], "gains", &[]);
    let weights = self.g.reshape(&gains, "gains_by_row", &[m, TOP, 1]);
    let ids = self.g.cast("selected", "float_ids", F32);
    let ids = self.g.reshape(&ids, "ids_by_row", &[m, TOP, 1]);
    // This RKNN3 converter rejects broadcast Equal. All IDs are exactly representable.
    let indices = (0..EXPERTS).map(|i| i as f32).collect::<Vec<_>>();
    let indices = self.tensor("expert_ids", &[EXPERTS], &indices);
    let diff = self.g.node("Sub", &[&ids, &indices], "differences", &[]);
    let dist = self.g.node("Abs", &[&diff], "distances", &[]);
    let one = self.g.scalar("one", F32, 1.);
    let selected = self.g.node("Sub", &[&one, &dist], "matches", &[]);
    let mask = self.g.node("Relu", &[&selected], "expert_mask", &[]);
    let scaled = self.g.node("Mul", &[&mask, &weights], "masked_gains", &[]);
    let scales = self.sum(&scaled, 1, 0, "routed_scales");
    let mixture = self.weighted_experts(&x, &scales)?;
    Ok(self.g.reshape(&mixture, "mixture_rows", &[1, m, h]))
  }

  pub(super) fn weighted_experts(&mut self, x: &str, scales: &str) -> Result<String> {
    let (h, m) = (self.c.width, self.rows);
    let input = self.rms(x, Some("pre_feedforward_layernorm_2"), "expert_norm");
    let size = if m == 1 { EXPERTS } else { 8 };
    let mut y = None::<String>;
    for start in (0..EXPERTS).step_by(size) {
      let key = |n: &str| format!("experts_{start}_{n}");
      let data = group(self.weights, h, start, size);
      let gate = self.matmul(&input, h, &data.gate, &key("gate"));
      let up = self.matmul(&input, h, &data.up, &key("up"));
      let act = self.activate(&gate, &key("activated"));
      let product = self.g.node("Mul", &[&act, &up], &key("product"), &[]);
      let rows = self.g.reshape(&product, &key("rows"), &[m, size, INNER]);
      let group = self.slice(scales, 1, start, size, &key("scale"));
      let gains = self.g.reshape(&group, &key("scale_rows"), &[m, size, 1]);
      let weighted = self.g.node("Mul", &[&rows, &gains], &key("weighted"), &[]);
      let features = self
        .g
        .reshape(&weighted, &key("features"), &[m, size * INNER]);
      let projected = self.matmul(&features, size * INNER, &data.down, &key("down"));
      y = Some(match y {
        None => projected,
        Some(prev) => self.g.node("Add", &[&prev, &projected], &key("sum"), &[]),
      });
    }
    y.ok_or_else(|| "Missing experts".into())
  }
}

#[test]
fn routed_pairs_keep_token_axes_and_cpu_selection() -> Result<()> {
  use super::Family;
  use crate::deploy::rk1828::packed;
  use serde_json::json;
  // Real KV and expert geometry, reduced projections to avoid loading a checkpoint.
  let c = Architecture {
    family: Family::Moe,
    width: 4,
    mlp: 8,
    queries: 8,
    eps: 1e-6,
    vocabulary: 32,
    config: json!({"attention_k_eq_v":true}),
    profile: json!({}),
  };
  for (index, channel) in [(0, false), (5, true)] {
    let spec = c.family.layer(index)?;
    let input = probe_input(&c, index, 16, 512, &[0.5; 64])?;
    for (row, data) in input
      .chunks_exact(c.width + 2 * spec.width + 512)
      .enumerate()
    {
      let mask = &data[data.len() - 512..];
      assert!(mask
        .iter()
        .enumerate()
        .all(|(i, &v)| (v == 0) == (496..=496 + row).contains(&i)));
    }
    let w = c
      .layer_shapes(index)?
      .into_iter()
      .map(|(name, dims)| (name, vec![0.5; dims.iter().product()]))
      .collect();
    let mut a = Network::new(&c, &w, 128).routed_attention(index, 512, channel)?;
    assert!(a
      .graph
      .output
      .iter()
      .map(|p| p.name.as_str())
      .eq(["residual", "scores", "kv"]));
    let router = a
      .graph
      .node
      .iter()
      .rfind(|n| n.op_type == "Softmax")
      .unwrap();
    assert_eq!(router.attribute[0].i, if channel { 1 } else { -1 });
    let profiles = [1, 128].map(|rows| {
      json!([
        [1, rows, c.width + 2 * spec.width + 512],
        [1, 2 * spec.heads, 512 - rows, spec.width],
      ])
    });
    packed::history(&mut a, &json!(profiles))?;
    for (p, axis) in a.graph.output.iter().zip([0, 0, 1]) {
      assert_eq!(p.type_.tensor_type().shape.dim[axis].dim_param(), "rows");
    }
    assert!(!a.graph.node.iter().any(|n| n.op_type == "TopK"));
    if index == 0 {
      let mut f = Network::new(&c, &w, 128).routed_ffn()?;
      assert!(f
        .graph
        .input
        .iter()
        .map(|p| p.name.as_str())
        .eq(["residual", "scales"]));
      assert!(!f
        .graph
        .node
        .iter()
        .any(|n| matches!(n.op_type.as_str(), "TopK" | "Gather")));
      packed::history(&mut f, &json!([[[1, 4], [1, 64]], [[128, 4], [128, 64]]]))?;
      assert_eq!(
        f.graph.output[0].type_.tensor_type().shape.dim[0].dim_param(),
        "rows"
      );
    }
  }
  Ok(())
}
