//! Independent, sequential CPU reference. Use packed weight values but no device graphs,
//! fused state reads, padding or shared state with the runner.
#[path = "alignment.rs"]
pub(super) mod alignment;
use crate::deploy::{np101::reference::read_tensor, reference::project_rows};
use half::f16;
use rayon::prelude::*;
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::{read_json, write_json},
  generation::{GenerationPolicy, Mode},
  text::np101::{Components, Mixer, Request, VOCABULARY},
  Result,
};
use std::{
  collections::BTreeMap,
  fs::{self, File},
  io::Write,
  path::Path,
};

pub(super) fn origin() -> Value {
  json!({"engine":"specferry-qwen-cpu","version":1,"precision":"deployment-fp16",
    "policy":"sequential","transformers_reference":"5.16.1"})
}

type Weights = BTreeMap<String, Vec<f32>>;

fn half(x: f32) -> f32 {
  f16::from_f32(x).to_f32()
}
fn sigmoid(x: f32) -> f32 {
  1. / (1. + (-x).exp())
}
fn silu(x: f32) -> f32 {
  x * sigmoid(x)
}
fn square_sum(x: &[f32]) -> f32 {
  x.iter().map(|v| v * v).sum()
}

fn rms(x: &mut [f32], scale: &[f32], epsilon: f32) {
  let inv = (square_sum(x) / x.len() as f32 + epsilon).sqrt().recip();
  for (v, &w) in x.iter_mut().zip(scale) {
    *v = half(*v * inv * (1. + w));
  }
}

fn l2(x: &mut [f32]) {
  let inv = (square_sum(x) + 1e-6).sqrt().recip();
  for v in x {
    *v = half(*v * inv);
  }
}

fn project_half(x: &[f32], weight: &[f32]) -> Result<Vec<f32>> {
  block_half(x, 1, weight)
}

fn block_half(x: &[f32], rows: usize, weight: &[f32]) -> Result<Vec<f32>> {
  let mut y = project_rows(x, rows, weight)?;
  for v in &mut y {
    *v = half(*v);
    if !v.is_finite() {
      return Err("Nonfinite Qwen CPU projection".into());
    }
  }
  Ok(y)
}

struct Delta {
  convolution: Vec<f32>,
  recurrent: Vec<f32>,
}

impl Delta {
  fn new(c: &Components) -> Self {
    Self {
      convolution: vec![0.; c.delta_heads * (2 * c.key_dim + c.value_dim) * c.convolution_width],
      recurrent: vec![0.; c.delta_heads * c.key_dim * c.value_dim],
    }
  }

  fn convolve(&mut self, c: &Components, w: &Weights, packed: &[f32]) -> Vec<f32> {
    let (n, k) = (c.delta_heads, c.key_dim);
    let kernel = &w["linear_attn.conv1d.weight"];
    let mut qkv = vec![0.; packed.len()];
    for (i, history) in self
      .convolution
      .chunks_exact_mut(c.convolution_width)
      .enumerate()
    {
      history.copy_within(1.., 0);
      history[c.convolution_width - 1] = packed[i];
      let offset = i * c.convolution_width;
      let dot = history
        .iter()
        .zip(&kernel[offset..])
        .map(|(x, y)| x * y)
        .sum();
      qkv[i] = half(silu(half(dot)));
    }
    let (q, kv) = qkv.split_at_mut(n * k);
    let (keys, _) = kv.split_at_mut(n * k);
    for row in q.chunks_exact_mut(k).chain(keys.chunks_exact_mut(k)) {
      l2(row);
    }
    let scale = (k as f64).sqrt().recip() as f32;
    for x in q.iter_mut() {
      *x *= scale;
    }
    qkv
  }

  fn step(&mut self, c: &Components, w: &Weights, x: &[f32], position: usize) -> Result<Vec<f32>> {
    if x.len() != c.hidden {
      if position != 0 {
        return Err("CPU chunk alignment requires an empty DeltaNet state".into());
      }
      return alignment::chunk(self, c, w, x);
    }
    let project = |name: &str| project_half(x, &w[&format!("linear_attn.in_proj_{name}.weight")]);
    let packed = project("qkv")?;
    let gate = project("z")?;
    let a = project("a")?;
    let b = project("b")?;
    let (n, k, v) = (c.delta_heads, c.key_dim, c.value_dim);
    let qkv = self.convolve(c, w, &packed);
    let (q, kv) = qkv.split_at(n * k);
    let (keys, values) = kv.split_at(n * k);
    let mut out = vec![0.; n * v];
    let epsilon = c.epsilon;
    let norm = &w["linear_attn.norm.weight"];
    let bias = &w["linear_attn.dt_bias"];
    let log = &w["linear_attn.A_log"];
    self
      .recurrent
      .par_chunks_exact_mut(k * v)
      .zip(out.par_chunks_exact_mut(v))
      .enumerate()
      .for_each(|(h, (state, y))| {
        let query = &q[h * k..(h + 1) * k];
        let key = &keys[h * k..(h + 1) * k];
        let value = &values[h * v..(h + 1) * v];
        let time = a[h] + bias[h];
        let softplus = if time > 20. { time } else { time.exp().ln_1p() };
        let decay = (-log[h].exp() * softplus).exp();
        let beta = half(sigmoid(b[h]));
        let mut correction = vec![0.; v];
        // Decay, predict, correct and then read the updated state in distinct FP32 steps.
        for (row, &weight) in state.chunks_exact_mut(v).zip(key) {
          for (prediction, s) in correction.iter_mut().zip(row) {
            *s *= decay;
            *prediction += *s * weight;
          }
        }
        for (d, &target) in correction.iter_mut().zip(value) {
          *d = (target - *d) * beta;
        }
        for (i, row) in state.chunks_exact_mut(v).enumerate() {
          for j in 0..v {
            row[j] += key[i] * correction[j];
            y[j] += query[i] * row[j];
          }
        }
        if position == 0 {
          // The first row uses the reference chunk formula (q k^T) v_beta.
          let dot: f32 = query.iter().zip(key).map(|(a, b)| a * b).sum();
          for j in 0..v {
            y[j] = dot * correction[j];
          }
        }
        for x in y.iter_mut() {
          *x = half(*x);
        }
        let inv = (square_sum(y) / v as f32 + epsilon).sqrt().recip();
        for j in 0..v {
          y[j] = half(half(y[j] * inv) * norm[j] * silu(gate[h * v + j]));
        }
      });
    project_half(&out, &w["linear_attn.out_proj.weight"])
  }
}

struct Attention {
  keys: Vec<Vec<f32>>,
  values: Vec<Vec<f32>>,
}

fn rotate(c: &Components, x: &mut [f32], position: usize) {
  let width = c.rotary_dim;
  for i in 0..width / 2 {
    let inv = c.rope_theta.powf((2 * i) as f32 / width as f32).recip();
    let (sin, cos) = (position as f32 * inv).sin_cos();
    let (sin, cos) = (half(sin), half(cos));
    let (a, b) = (x[i], x[i + width / 2]);
    x[i] = half(half(a * cos) - half(b * sin));
    x[i + width / 2] = half(half(b * cos) + half(a * sin));
  }
}

impl Attention {
  fn new(c: &Components) -> Self {
    let buffers = || {
      (0..c.kv_heads)
        .map(|_| Vec::with_capacity(c.capacity * c.head_dim))
        .collect()
    };
    Self {
      keys: buffers(),
      values: buffers(),
    }
  }

  fn step(&mut self, c: &Components, w: &Weights, x: &[f32], position: usize) -> Result<Vec<f32>> {
    let d = c.head_dim;
    let rows = x.len() / c.hidden;
    let packed = block_half(x, rows, &w["self_attn.q_proj.weight"])?;
    let mut key = block_half(x, rows, &w["self_attn.k_proj.weight"])?;
    let value = block_half(x, rows, &w["self_attn.v_proj.weight"])?;
    for (i, row) in key.chunks_exact_mut(d).enumerate() {
      let h = i % c.kv_heads;
      rms(row, &w["self_attn.k_norm.weight"], c.epsilon);
      rotate(c, row, position + i / c.kv_heads);
      self.keys[h].extend_from_slice(row);
      self.values[h].extend_from_slice(&value[i * d..(i + 1) * d]);
    }
    let mut output = vec![0.; rows * c.query_heads * d];
    let scale = (d as f32).sqrt().recip();
    output
      .par_chunks_exact_mut(d)
      .enumerate()
      .for_each(|(h, y)| {
        let head = h % c.query_heads / (c.query_heads / c.kv_heads);
        let position = position + h / c.query_heads;
        let (query, gate) = packed[h * 2 * d..(h + 1) * 2 * d].split_at(d);
        let mut query = query.to_vec();
        rms(&mut query, &w["self_attn.q_norm.weight"], c.epsilon);
        rotate(c, &mut query, position);
        let mut scores: Vec<_> = self.keys[head]
          .chunks_exact(d)
          .take(position + 1)
          .map(|row| {
            let dot: f32 = row.iter().zip(&query).map(|(a, b)| a * b).sum();
            half(half(dot) * scale)
          })
          .collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.;
        for score in &mut scores {
          *score = (*score - max).exp();
          total += *score;
        }
        for (s, row) in scores.iter().zip(self.values[head].chunks_exact(d)) {
          let p = half(s / total);
          for (acc, &v) in y.iter_mut().zip(row) {
            *acc += p * v;
          }
        }
        for (v, &gate) in y.iter_mut().zip(gate) {
          *v = half(half(*v) * half(sigmoid(gate)));
        }
      });
    block_half(&output, rows, &w["self_attn.o_proj.weight"])
  }
}

enum State {
  Delta(Delta),
  Attention(Attention),
}

struct Layer {
  weights: Weights,
  state: State,
}

impl Layer {
  fn step(&mut self, c: &Components, x: &mut [f32], position: usize) -> Result<()> {
    self.forward(c, x, position, |_, _| Ok(()))
  }

  fn forward(
    &mut self,
    c: &Components,
    x: &mut [f32],
    position: usize,
    mut trace: impl FnMut(&str, &[f32]) -> Result<()>,
  ) -> Result<()> {
    let w = &self.weights;
    let rows = x.len() / c.hidden;
    trace("input", x)?;
    let mut normalized = x.to_vec();
    for row in normalized.chunks_exact_mut(c.hidden) {
      rms(row, &w["input_layernorm.weight"], c.epsilon);
    }
    trace("normalized", &normalized)?;
    let mixed = match &mut self.state {
      State::Delta(delta) => delta.step(c, w, &normalized, position)?,
      State::Attention(attention) => attention.step(c, w, &normalized, position)?,
    };
    trace("mixer", &mixed)?;
    for (v, y) in x.iter_mut().zip(mixed) {
      *v = half(*v + y);
    }
    normalized.copy_from_slice(x);
    trace("residual", x)?;
    for row in normalized.chunks_exact_mut(c.hidden) {
      rms(row, &w["post_attention_layernorm.weight"], c.epsilon);
    }
    trace("post_norm", &normalized)?;
    let gate = block_half(&normalized, rows, &w["mlp.gate_proj.weight"])?;
    let mut up = block_half(&normalized, rows, &w["mlp.up_proj.weight"])?;
    for (v, g) in up.iter_mut().zip(gate) {
      *v = half(*v * half(silu(g)));
    }
    let down = block_half(&up, rows, &w["mlp.down_proj.weight"])?;
    trace("mlp", &down)?;
    for (v, y) in x.iter_mut().zip(down) {
      *v = half(*v + y);
    }
    trace("output", x)
  }
}

struct Model {
  embedding: Vec<f32>,
  norm: Vec<f32>,
  hidden: Vec<f32>,
  layers: Vec<Layer>,
  position: usize,
}

impl Model {
  fn load(root: &Path, m: &Value, c: &Components) -> Result<Self> {
    let mut layers: Vec<_> = c
      .layer_types
      .iter()
      .map(|mixer| Layer {
        weights: Weights::new(),
        state: match mixer {
          Mixer::Delta => State::Delta(Delta::new(c)),
          Mixer::Attention => State::Attention(Attention::new(c)),
        },
      })
      .collect();
    let mut embedding = vec![];
    let mut norm = vec![];
    for row in m["tensors"]
      .as_array()
      .ok_or("Missing Qwen tensor metadata")?
    {
      let name = row["name"].as_str().ok_or("Missing Qwen weight name")?;
      let data = read_tensor(root, row)?;
      match name {
        "model.embed_tokens.weight" => embedding = data,
        "model.norm.weight" => norm = data,
        _ => {
          let (index, suffix) = name
            .strip_prefix("model.layers.")
            .and_then(|s| s.split_once('.'))
            .ok_or("Unexpected Qwen layer name")?;
          let layer = layers
            .get_mut(index.parse::<usize>()?)
            .ok_or("Unexpected Qwen layer")?;
          layer.weights.insert(suffix.to_owned(), data);
        }
      }
    }
    Ok(Self {
      embedding,
      norm,
      hidden: vec![0.; c.hidden],
      layers,
      position: 0,
    })
  }

  fn forward(&mut self, c: &Components, rows: &[u32], position: usize) -> Result<Option<u32>> {
    if position != self.position || rows.is_empty() || rows.len() > c.capacity - position {
      return Err("Invalid reference history boundary".into());
    }
    for &id in rows {
      let offset = id as usize * c.hidden;
      self
        .hidden
        .copy_from_slice(&self.embedding[offset..offset + c.hidden]);
      for layer in &mut self.layers {
        layer.step(c, &mut self.hidden, self.position)?;
      }
      self.position += 1;
    }
    let mut x = self.hidden.clone();
    rms(&mut x, &self.norm, c.epsilon);
    let logits = project_half(&x, &self.embedding)?;
    let mut winner = 0;
    for i in 1..logits.len() {
      if logits[i] > logits[winner] {
        winner = i;
      }
    }
    Ok(Some(winner.try_into()?))
  }
}

fn contract(consumed: usize) -> Value {
  json!({
    "hidden":{"shape":[1,1,1024],"dtype":"<f2"},
    "recurrent":{"shape":[1,16,128,128],"dtype":"<f4"},
    "keys":{"shape":[1,2,consumed,256],"dtype":"<f2"},
    "values":{"shape":[1,2,consumed,256],"dtype":"<f2"}
  })
}

fn save(dir: &Path, name: &str, data: &[f32]) -> Result<()> {
  let mut bytes = Vec::with_capacity(data.len() * 4);
  for &x in data {
    if !x.is_finite() {
      return Err(format!("Nonfinite reference snapshot {name}").into());
    }
    if name == "recurrent" {
      bytes.extend(x.to_le_bytes());
    } else {
      bytes.extend(f16::from_f32(x).to_le_bytes());
    }
  }
  let mut file = File::create_new(dir.join(format!("expected.{name}.bin")))?;
  file.write_all(&bytes)?;
  Ok(())
}

fn policy(r: &Request) -> Result<GenerationPolicy<'_>> {
  GenerationPolicy::new(VOCABULARY, std::slice::from_ref(&r.eos), r.config.capacity)
}

pub(super) fn generate(root: &Path, dir: &Path, m: &Value, r: &Request) -> Result<Value> {
  let c = &r.config;
  let mut model = Model::load(root, m, c)?;
  let generation = policy(r)?.run(&r.prompt, Mode::Generate(r.maximum), 0, |ids, p, _| {
    model.forward(c, ids, p)
  })?;
  let State::Delta(delta) = &model.layers[22].state else {
    return Err("Expected DeltaNet".into());
  };
  let State::Attention(attention) = &model.layers[23].state else {
    return Err("Expected attention".into());
  };
  save(dir, "hidden", &model.hidden)?;
  save(dir, "recurrent", &delta.recurrent)?;
  save(dir, "keys", &attention.keys.concat())?;
  save(dir, "values", &attention.values.concat())?;
  let record = json!({"schema_version":2,"pack_id":r.pack_id,"tokens":generation.ids,
    "prompt_tokens":r.prompt,"prompt_length":r.prompt.len(),
    "consumed":model.position,"stop_reason":generation.stop_reason.label(),
    "snapshots":contract(model.position),"reference":origin()});
  write_json(&dir.join("reference.json"), &record)?;
  validate(dir, r)?;
  Ok(record)
}

pub fn validate(dir: &Path, r: &Request) -> Result<()> {
  let record = read_json(&dir.join("reference.json"))?;
  let ids: Vec<u32> = serde_json::from_value(record["tokens"].clone())?;
  let last = *ids.last().ok_or("Empty Qwen reference")?;
  let consumed = r.prompt.len() + ids.len() - 1;
  let stop = policy(r)?
    .budget(&r.prompt, Mode::Generate(r.maximum))?
    .stop_reason(last, ids.len())
    .ok_or("Incomplete Qwen CPU reference")?;
  if record["schema_version"] != 2
    || record["pack_id"] != r.pack_id
    || record["reference"] != origin()
    || record["prompt_tokens"] != json!(r.prompt)
    || record["prompt_length"] != r.prompt.len()
    || record["consumed"] != consumed
    || ids.len() > r.maximum
    || ids.iter().any(|&x| x >= VOCABULARY)
    || ids[..ids.len() - 1].contains(&r.eos)
    || consumed > r.config.capacity
    || record["stop_reason"] != stop.label()
    || record["snapshots"] != contract(consumed)
  {
    return Err("Invalid Qwen CPU reference contract".into());
  }
  for (name, bytes) in [
    ("hidden", 2048),
    ("recurrent", 16 * 128 * 128 * 4),
    ("keys", 2 * consumed * 256 * 2),
    ("values", 2 * consumed * 256 * 2),
  ] {
    let meta = fs::symlink_metadata(dir.join(format!("expected.{name}.bin")))?;
    if !meta.is_file() || meta.len() != bytes as u64 {
      return Err(format!("Invalid Qwen reference file {name}").into());
    }
  }
  Ok(())
}

#[test]
fn reference_snapshots_require_correct_precision_length_and_stop_position() -> Result<()> {
  let tmp = tempfile::tempdir()?;
  let dir = tmp.path();
  let r = Request {
    pack_id: "3ce0b5378b9445599272c95cdf32b402".into(),
    config: super::weights::components(&super::tests::config(), 128)?,
    options: Default::default(),
    prompt: vec![1, 2],
    bos: 0,
    eos: 248044,
    maximum: 2,
    repeats: 1,
  };
  let record = json!({"schema_version":2,"pack_id":r.pack_id,"tokens":[17,18],"consumed":3,
    "prompt_tokens":[1,2],
    "stop_reason":"max_new_tokens","prompt_length":2,"reference":origin(),"snapshots":contract(3)});
  for (name, bytes) in [
    ("hidden", 2048),
    ("keys", 3072),
    ("values", 3072),
    ("recurrent", 1 << 20),
  ] {
    File::create_new(dir.join(format!("expected.{name}.bin")))?.set_len(bytes)?;
  }
  let check = |record: &Value| -> Result<()> {
    write_json(&dir.join("reference.json"), record)?;
    validate(dir, &r)
  };
  check(&record)?;
  let mut changed = record.clone();
  changed["prompt_tokens"] = json!([1, 3]);
  assert!(check(&changed).is_err());
  changed.as_object_mut().unwrap().remove("prompt_tokens");
  assert!(check(&changed).is_err());
  changed = record.clone();
  changed["snapshots"]["recurrent"]["dtype"] = json!("<f2");
  assert!(check(&changed).is_err());
  changed = record.clone();
  changed["tokens"] = json!([248044, 0]);
  assert!(check(&changed).is_err());
  changed["tokens"] = json!([17, r.eos]);
  assert!(check(&changed).is_err());
  changed["stop_reason"] = json!("eos");
  check(&changed)?;
  changed = record.clone();
  changed["stop_reason"] = json!("capacity");
  assert!(check(&changed).is_err());
  fs::write(dir.join("expected.keys.bin"), [0])?;
  assert!(check(&record).is_err());
  Ok(())
}
