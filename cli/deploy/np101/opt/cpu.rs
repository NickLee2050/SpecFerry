//! Independent OPT-350M CPU arithmetic. Matrix products accumulate in FP32.
//! Round at each checkpoint activation boundary. This path never calls the SDK.
use crate::deploy::{np101::reference::read_tensor, reference::project_rows};
use half::f16;
use rayon::prelude::*;
use serde_json::Value;
use specferry_inference::{
  generation::{GenerationPolicy, Mode},
  opt_plan::ModelConfig,
  Result,
};
use std::{collections::BTreeMap, path::Path};

const HIDDEN: usize = 1024;
const WIDTH: usize = 64;
const HEADS: usize = 16;
const EMBEDDING: usize = 512;
const TABLE: &str = "decoder.embed_tokens.weight";

pub(super) fn half(x: f32) -> f32 {
  f16::from_f32(x).to_f32()
}

pub(super) fn bytes(values: &[f32]) -> Result<Vec<u8>> {
  let mut out = Vec::with_capacity(2 * values.len());
  for x in values {
    let value = f16::from_f32(*x);
    if !value.is_finite() {
      return Err("Nonfinite OPT CPU tensor".into());
    }
    out.extend_from_slice(&value.to_le_bytes());
  }
  Ok(out)
}

pub(super) fn linear(
  x: &[f32],
  columns: usize,
  w: &[f32],
  bias: Option<&[f32]>,
) -> Result<Vec<f32>> {
  if x.is_empty()
    || x.len() % columns != 0
    || w.len() % columns != 0
    || bias.is_some_and(|b| b.len() != w.len() / columns)
  {
    return Err("Incompatible OPT projection".into());
  }
  let (rows, n) = (x.len() / columns, w.len() / columns);
  let mut y = project_rows(x, rows, w)?;
  for row in y.chunks_exact_mut(n) {
    for (i, v) in row.iter_mut().enumerate() {
      *v = half(*v + bias.map_or(0.0, |b| b[i]));
    }
  }
  if y.iter().any(|v| !v.is_finite()) {
    return Err("OPT projection overflowed FP16".into());
  }
  Ok(y)
}

pub(super) fn norm(x: &[f32], weight: &[f32], bias: &[f32]) -> Vec<f32> {
  let mut values = x.to_vec();
  for row in values.chunks_exact_mut(weight.len()) {
    let mean = row.iter().sum::<f32>() / row.len() as f32;
    let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / row.len() as f32;
    let inverse = (variance + 1e-5).sqrt().recip();
    for (i, v) in row.iter_mut().enumerate() {
      *v = half((*v - mean) * inverse * weight[i] + bias[i]);
    }
  }
  values
}

fn residual(x: &[f32], y: &[f32]) -> Vec<f32> {
  x.iter().zip(y).map(|(a, b)| half(a + b)).collect()
}

#[derive(Default)]
struct Layer {
  keys: Vec<f32>,
  values: Vec<f32>,
}

impl Layer {
  fn probabilities(&self, q: &[f32], start: usize, position: usize) -> Vec<f32> {
    let mut scores = Vec::with_capacity(position + 1);
    for row in self.keys.chunks_exact(HIDDEN).take(position + 1) {
      let k = &row[start..start + WIDTH];
      let score = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>();
      scores.push(half(score));
    }
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut denominator = 0.;
    for score in &mut scores {
      *score = (*score - max).exp();
      denominator += *score;
    }
    for score in &mut scores {
      *score = half(*score / denominator);
    }
    scores
  }

  // Keep rows in token-major order internally and export head-major arrays.
  fn attention(&mut self, query: &[f32], keys: &[f32], values: &[f32]) -> Vec<f32> {
    let previous = self.keys.len() / HIDDEN;
    self.keys.extend_from_slice(keys);
    self.values.extend_from_slice(values);
    let mut output = vec![0.; query.len()];
    let head = |(index, dst): (usize, &mut [f32])| {
      let position = previous + index / HEADS;
      let start = index % HEADS * WIDTH;
      let q = &query[index * WIDTH..(index + 1) * WIDTH];
      let scores = self.probabilities(q, start, position);
      for (v, p) in self.values.chunks_exact(HIDDEN).zip(scores) {
        for (sum, &x) in dst.iter_mut().zip(&v[start..start + WIDTH]) {
          *sum += p * x;
        }
      }
      for x in dst {
        *x = half(*x);
      }
    };
    if query.len() > HIDDEN || previous >= 128 {
      output
        .par_chunks_exact_mut(WIDTH)
        .enumerate()
        .for_each(head);
    } else {
      output.chunks_exact_mut(WIDTH).enumerate().for_each(head);
    }
    output
  }
}

pub(super) struct Session {
  layers: Vec<Layer>,
  pub consumed: usize,
  pub logits: Vec<f32>,
}

impl Session {
  pub fn cache(&self, index: usize, value: bool) -> Vec<f32> {
    let layer = &self.layers[index];
    let source = if value { &layer.values } else { &layer.keys };
    let mut out = Vec::with_capacity(source.len());
    for i in 0..HEADS {
      for row in source.chunks_exact(HIDDEN) {
        out.extend_from_slice(&row[i * WIDTH..(i + 1) * WIDTH]);
      }
    }
    out
  }
}

pub(super) struct Cpu {
  model: ModelConfig,
  data: BTreeMap<String, Vec<f32>>,
}

pub(super) type Trace = BTreeMap<String, Vec<f32>>;

impl Cpu {
  pub fn open(deployment: &Path, manifest: &Value, model: ModelConfig) -> Result<Self> {
    Self::load(deployment, manifest, model, super::weights::shapes(model)?)
  }

  pub fn slice(
    deployment: &Path,
    manifest: &Value,
    model: ModelConfig,
    layers: &[usize],
  ) -> Result<Self> {
    model.decoder.check_selection(layers)?;
    let mut expected = std::collections::BTreeMap::new();
    for &i in layers {
      expected.extend(model.decoder.layer_shapes(i)?);
    }
    Self::load(deployment, manifest, model, expected)
  }

  fn load<T>(
    deployment: &Path,
    manifest: &Value,
    model: ModelConfig,
    expected: BTreeMap<String, T>,
  ) -> Result<Self>
  where
    T: Sync,
  {
    let records = manifest["tensors"]
      .as_array()
      .ok_or("Missing OPT records")?;
    let data = records
      .par_iter()
      .filter_map(|record| {
        let name = record["name"].as_str()?;
        if !expected.contains_key(name) {
          return None;
        }
        Some(
          read_tensor(deployment, record)
            .map(|v| (name.to_owned(), v))
            .map_err(|e| format!("{name}: {e}")),
        )
      })
      .collect::<std::result::Result<BTreeMap<_, _>, String>>()?;
    if data.len() != expected.len() {
      return Err("Incomplete OPT CPU weights".into());
    }
    Ok(Self { model, data })
  }

  pub fn session(&self) -> Session {
    Session {
      layers: (0..self.model.decoder.layers)
        .map(|_| Layer::default())
        .collect(),
      consumed: 0,
      logits: Vec::new(),
    }
  }

  pub fn trace_slice(&self, state: &mut Session, input: &[f32], layers: &[usize]) -> Result<Trace> {
    let mut x = input.to_vec();
    let mut trace = Trace::new();
    for &i in layers {
      let layer = &mut state.layers[i];
      x = self.layer(layer, i, &x, Some(&mut trace))?;
      let mut probs = Vec::new();
      for (head, q) in trace[&format!("layer.{i}.scaled_query")]
        .chunks_exact(WIDTH)
        .enumerate()
      {
        probs.extend(layer.probabilities(q, head * WIDTH, state.consumed));
      }
      trace.insert(format!("layer.{i}.probabilities"), probs);
    }
    state.consumed += 1;
    Ok(trace)
  }

  fn layer(
    &self,
    layer: &mut Layer,
    index: usize,
    input: &[f32],
    mut trace: Option<&mut Trace>,
  ) -> Result<Vec<f32>> {
    let prefix = format!("decoder.layers.{index}.");
    let get = |name: &str| self.data[&format!("{prefix}{name}")].as_slice();
    let project = |x: &[f32], k: usize, name: &str| {
      linear(
        x,
        k,
        get(&format!("{name}.weight")),
        Some(get(&format!("{name}.bias"))),
      )
    };
    let normalize = |x: &[f32], name: &str| {
      norm(
        x,
        get(&format!("{name}.weight")),
        get(&format!("{name}.bias")),
      )
    };
    let mut save = |name: &str, x: &[f32]| {
      if let Some(target) = trace.as_deref_mut() {
        target.insert(format!("layer.{index}.{name}"), x.to_vec());
      }
    };
    save("input", input);
    let mut q = project(input, HIDDEN, "self_attn.q_proj")?;
    let k = project(input, HIDDEN, "self_attn.k_proj")?;
    let v = project(input, HIDDEN, "self_attn.v_proj")?;
    save("q", &q);
    save("k", &k);
    save("v", &v);
    for x in &mut q {
      *x = half(*x * 0.125);
    }
    save("scaled_query", &q);
    let attended = layer.attention(&q, &k, &v);
    save("attended", &attended);
    let mixer = project(&attended, HIDDEN, "self_attn.out_proj")?;
    save("mixer", &mixer);
    let x = residual(input, &mixer);
    save("attention_residual", &x);
    let x = normalize(&x, "self_attn_layer_norm");
    save("attention_norm", &x);
    let mut activation = project(&x, HIDDEN, "fc1")?;
    save("fc1", &activation);
    for v in &mut activation {
      *v = v.max(0.);
    }
    save("activation", &activation);
    let mlp = project(&activation, 4096, "fc2")?;
    save("mlp", &mlp);
    let x = residual(&x, &mlp);
    save("ffn_residual", &x);
    let x = normalize(&x, "final_layer_norm");
    save("output", &x);
    Ok(x)
  }

  pub fn embedding(&self, tokens: &[u32], position: usize) -> Result<Vec<f32>> {
    if tokens.is_empty()
      || position > self.model.decoder.capacity
      || tokens.len() > self.model.decoder.capacity - position
    {
      return Err("OPT reference exceeds context capacity".into());
    }
    let mut embeddings = Vec::with_capacity(tokens.len() * EMBEDDING);
    for &token in tokens {
      self.model.validate_token(token)?;
      let i = token as usize * EMBEDDING;
      embeddings.extend_from_slice(&self.data[TABLE][i..i + EMBEDDING]);
    }
    let projected = linear(
      &embeddings,
      EMBEDDING,
      &self.data["decoder.project_in.weight"],
      None,
    )?;
    let first = (position + self.model.position_offset) * HIDDEN;
    let positions = &self.data["decoder.embed_positions.weight"][first..first + projected.len()];
    Ok(residual(&projected, positions))
  }

  pub fn head(&self, hidden: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
    let projected = linear(
      hidden,
      HIDDEN,
      &self.data["decoder.project_out.weight"],
      None,
    )?;
    let logits = linear(&projected, EMBEDDING, &self.data[TABLE], None)?;
    Ok((projected, logits))
  }

  pub fn forward(
    &self,
    state: &mut Session,
    tokens: &[u32],
    all_logits: bool,
    mut trace: Option<&mut Trace>,
  ) -> Result<()> {
    let mut x = self.embedding(tokens, state.consumed)?;
    for (index, layer) in state.layers.iter_mut().enumerate() {
      let capture = if matches!(index, 0..=3 | 23) {
        trace.as_deref_mut()
      } else {
        None
      };
      x = self.layer(layer, index, &x, capture)?;
    }
    let hidden = if all_logits {
      x.as_slice()
    } else {
      &x[x.len() - HIDDEN..]
    };
    state.logits = self.head(hidden)?.1;
    state.consumed += tokens.len();
    Ok(())
  }

  pub fn generate(&self, prompt: &[u32], maximum: usize) -> Result<(Session, Vec<u32>)> {
    let stop = [self.model.eos];
    let policy = GenerationPolicy::new(
      self.model.vocabulary as u32,
      &stop,
      self.model.decoder.capacity,
    )?;
    let mut state = self.session();
    let output = policy.run(prompt, Mode::Generate(maximum), 0, |tokens, _, _| {
      self.forward(&mut state, tokens, false, None)?;
      let mut best = 0;
      for i in 1..state.logits.len() {
        if state.logits[i] > state.logits[best] {
          best = i;
        }
      }
      Ok(Some(best as u32))
    })?;
    Ok((state, output.ids))
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn cache_is_causal_and_head_major() {
    let mut s = Session {
      layers: vec![Layer::default()],
      consumed: 0,
      logits: vec![],
    };
    let query = vec![0.; 2 * HIDDEN];
    let values: Vec<_> = (0..HEADS * 2)
      .flat_map(|n| std::iter::repeat_n(n as f32, WIDTH))
      .collect();
    let out = s.layers[0].attention(&query, &query, &values);
    assert_eq!(out[WIDTH], 1.);
    assert_eq!(out[HIDDEN + WIDTH], 9.);
    let cache = s.cache(0, true);
    assert_eq!(cache[WIDTH], 16.);
    assert_eq!(cache[2 * WIDTH], 1.);
    let next = s.layers[0].attention(&query[..HIDDEN], &query[..HIDDEN], &values[..HIDDEN]);
    assert_eq!(next[WIDTH], half(19. * half(1. / 3.)));
  }

  #[test]
  fn full_and_incremental_projections_agree() -> Result<()> {
    let weight = [1., 2., 3., 4., 5., 6.];
    let bias = [1., -1.];
    let x = [0., 2., 3., -1., 0., 2.];
    let y = linear(&x, 3, &weight, Some(&bias))?;
    assert_eq!(y, vec![14., 27., 6., 7.]);
    assert_eq!(&y[..2], linear(&x[..3], 3, &weight, Some(&bias))?);
    Ok(())
  }
}
