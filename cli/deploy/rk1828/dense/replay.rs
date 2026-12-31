//! Candidate execution of the exported dense layer boundaries. Expected values always come
//! from a separate Transformers forward pass, including when reusing a frozen fixture.
use super::{
  checkpoint::{Architecture, Checkpoint},
  experts::{gelu, norm, softmax, sparse},
  network::{parameters, Parameters, FILTER},
  Family, Layer,
};
use crate::deploy::{
  reference::project_rows,
  rk1828::{reference, Worker},
};
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::{read_json, write_json},
  Result,
};
use std::{
  collections::BTreeMap,
  fs::{self, File},
  io::Read,
  path::{absolute, Path, PathBuf},
};

// Compare the same FP32 M1 host state transition used by the Qwen3.5-9B decoder.
#[path = "../../../../framework/models/qwen4/rk1828/ops/delta/native.rs"]
#[allow(dead_code)]
mod native;

struct Expected<'a> {
  root: &'a Path,
  shapes: Value,
}

impl Expected<'_> {
  fn check(&self, name: &str, shape: &[usize], actual: &[f32]) -> Result<Value> {
    let path = self.root.join(format!("{name}.f32"));
    if self.shapes[name] != json!(shape)
      || actual.len() != shape.iter().product::<usize>()
      || !path.symlink_metadata()?.is_file()
    {
      return Err(format!("Missing or inconsistent FP32 reference {name}").into());
    }
    let mut file = File::open(path)?;
    if file.metadata()?.len() != 4 * actual.len() as u64 {
      return Err(format!("Incorrect reference tensor length for {name}").into());
    }
    let mut buffer = [0; 65536];
    let (mut err, mut norm, mut peak) = (0., 0., 0f64);
    for chunk in actual.chunks(buffer.len() / 4) {
      file.read_exact(&mut buffer[..4 * chunk.len()])?;
      for (&a, bytes) in chunk.iter().zip(buffer.chunks_exact(4)) {
        let b = f32::from_le_bytes(bytes.try_into()?);
        if !a.is_finite() || !b.is_finite() {
          return Err(format!("Nonfinite {name}").into());
        }
        let diff = f64::from(a) - f64::from(b);
        err += diff * diff;
        norm += f64::from(b).powi(2);
        peak = peak.max(diff.abs());
      }
    }
    let relative = err.sqrt() / norm.sqrt().max(1e-8);
    if !relative.is_finite() || (relative > 1e-4 && peak > 1e-5) {
      return Err(format!("{name} relative L2 {relative}, max abs {peak}").into());
    }
    Ok(json!({"relative_l2":relative,"max_abs":peak}))
  }
}

fn inputs(
  c: &Architecture,
  ck: &Checkpoint,
  ids: &[usize],
  expected: &Expected,
) -> Result<(Vec<f32>, Vec<f32>)> {
  let (h, width, count) = (c.width, c.ple(), c.family.dimensions().layers);
  let mut x = Vec::new();
  for &token in ids {
    x.extend(ck.row("embed_tokens.weight", token, h)?);
  }
  if !c.family.qwen() {
    for item in &mut x {
      *item *= (h as f32).sqrt();
    }
  }
  if width == 0 {
    return Ok((x, vec![]));
  }
  let features = width * count;
  let matrix = ck.tensor("per_layer_model_projection.weight", &[features, h])?;
  let scale = ck.tensor("per_layer_projection_norm.weight", &[width])?;
  let mut projected = project_rows(&x, ids.len(), &matrix)?;
  for (&token, output) in ids.iter().zip(projected.chunks_exact_mut(features)) {
    let table = ck.row("embed_tokens_per_layer.weight", token, features)?;
    for v in output.iter_mut() {
      *v *= (h as f32).sqrt().recip();
    }
    for row in output.chunks_exact_mut(width) {
      norm(row, Some(&scale), c.eps, false);
    }
    for (v, w) in output.iter_mut().zip(table) {
      *v = (*v + w * (width as f32).sqrt()) * std::f32::consts::FRAC_1_SQRT_2;
    }
  }
  expected.check("ple", &[1, ids.len(), count, width], &projected)?;
  Ok((x, projected))
}

fn sigmoid(x: f32) -> f32 {
  1. / (1. + (-x).exp())
}

fn rotate(row: &mut [f32], table: &[f32]) {
  let (cos, sin) = table.split_at(table.len() / 2);
  let (x, y) = row[..cos.len()].split_at_mut(cos.len() / 2);
  for i in 0..x.len() {
    (x[i], y[i]) = (x[i] * cos[i] - y[i] * sin[i], y[i] * cos[i] + x[i] * sin[i]);
  }
}

struct Cache {
  key: Vec<f32>,
  value: Vec<f32>,
}

struct Replay<'a> {
  c: &'a Architecture,
  weights: &'a Parameters,
  rows: usize,
  spec: Layer,
  index: usize,
}

impl Replay<'_> {
  fn linear(&self, x: &[f32], key: &str) -> Result<Vec<f32>> {
    project_rows(x, self.rows, &self.weights[&format!("{key}.weight")])
  }

  fn normalized(&self, x: &[f32], key: &str) -> Vec<f32> {
    let scale = &self.weights[&format!("{key}.weight")];
    let mut output = x.to_vec();
    for row in output.chunks_exact_mut(scale.len()) {
      norm(row, Some(scale), self.c.eps, self.c.family.qwen());
    }
    output
  }

  fn ffn(&self, mut x: Vec<f32>, ple: &[f32]) -> Result<Vec<f32>> {
    let qwen = self.c.family.qwen();
    let before = if qwen {
      "post_attention_layernorm"
    } else {
      "pre_feedforward_layernorm"
    };
    let input = self.normalized(&x, before);
    let mut gate = self.linear(&input, "mlp.gate_proj")?;
    let up = self.linear(&input, "mlp.up_proj")?;
    for (g, u) in gate.iter_mut().zip(up) {
      *g = u * if qwen { *g * sigmoid(*g) } else { gelu(*g) };
    }
    let mut y = self.linear(&gate, "mlp.down_proj")?;
    if self.c.family == Family::Moe {
      y = self.normalized(&y, "post_feedforward_layernorm_1");
      let experts = sparse(self.weights, self.c.width, self.c.eps, &x)?;
      let other = self.normalized(&experts, "post_feedforward_layernorm_2");
      for (v, r) in y.iter_mut().zip(other) {
        *v += r;
      }
    }
    if !qwen {
      y = self.normalized(&y, "post_feedforward_layernorm");
    }
    for (v, w) in x.iter_mut().zip(y) {
      *v += w;
    }
    let width = self.c.ple();
    if width > 0 {
      let mut gate = self.linear(&x, "per_layer_input_gate")?;
      for (row, table) in gate
        .chunks_exact_mut(width)
        .zip(ple.chunks_exact(width * self.c.family.dimensions().layers))
      {
        for (v, &scale) in row.iter_mut().zip(&table[self.index * width..]) {
          *v = gelu(*v) * scale;
        }
      }
      let projected = self.linear(&gate, "per_layer_projection")?;
      let y = self.normalized(&projected, "post_per_layer_input_norm");
      for (v, w) in x.iter_mut().zip(y) {
        *v += w;
      }
    }
    if !qwen {
      let scale = self.weights["layer_scalar"][0];
      for v in &mut x {
        *v *= scale;
      }
    }
    Ok(x)
  }

  fn delta(&self, x: &[f32], report: &mut Value, expected: &Expected) -> Result<Vec<f32>> {
    let projected =
      ["qkv", "z", "a", "b"].map(|suffix| self.linear(x, &format!("linear_attn.in_proj_{suffix}")));
    let [qkv, z, a, b] = projected;
    let (qkv, z, a, b) = (qkv?, z?, a?, b?);
    let heads = a.len() / self.rows;
    let channels = qkv.len() / self.rows;
    let weights = FILTER
      .into_iter()
      .flat_map(|key| self.weights[key].iter().copied())
      .collect::<Vec<_>>();
    let mut mixed = vec![0.; z.len()];
    let (conv, state) = if self.c.family == Family::Qwen {
      let mut layer = native::DeltaM1::qwen35_9b(&weights)?;
      for (t, y) in mixed.chunks_exact_mut(4096).enumerate() {
        let row = |v: &[f32]| v.len() / self.rows;
        let mut packed = Vec::with_capacity(12352);
        for input in [&qkv, &z, &a, &b] {
          let k = row(input);
          packed.extend_from_slice(&input[t * k..][..k]);
        }
        layer.advance(&packed, y)?;
      }
      layer.snapshot()?
    } else {
      small_delta(&weights, &qkv, &z, &a, &b, &mut mixed)
    };
    let name = |key: &str| format!("layer.{}.{key}", self.index);
    report["convolution"] = expected.check(&name("convolution"), &[1, channels, 4], &conv)?;
    report["recurrence"] = expected.check(&name("recurrence"), &[1, heads, 128, 128], &state)?;
    self.linear(&mixed, "linear_attn.out_proj")
  }

  fn attention(
    &self,
    x: &[f32],
    banks: &mut BTreeMap<usize, Cache>,
    report: &mut Value,
    expected: &Expected,
  ) -> Result<Vec<f32>> {
    let c = self.c;
    let (d, k, q, m) = (self.spec.width, self.spec.heads, c.queries, self.rows);
    let rope = c.rotary(&self.spec)?;
    let qwen = c.family.qwen();
    let projected = self.linear(x, "self_attn.q_proj")?;
    let mut query = Vec::with_capacity(m * q * d);
    let mut gate = Vec::new();
    for pair in projected.chunks_exact(if qwen { 2 * d } else { d }) {
      query.extend_from_slice(&pair[..d]);
      gate.extend_from_slice(&pair[d..]);
    }
    query = self.normalized(&query, "self_attn.q_norm");
    if self.spec.owner == self.index {
      let key = self.linear(x, "self_attn.k_proj")?;
      let mut value = if c.values_from_keys(&self.spec) {
        key.clone()
      } else {
        self.linear(x, "self_attn.v_proj")?
      };
      let mut key = self.normalized(&key, "self_attn.k_norm");
      if !qwen {
        for head in value.chunks_exact_mut(d) {
          norm(head, None, c.eps, false);
        }
      }
      let mut cache = Cache {
        key: vec![0.; k * m * d],
        value: vec![0.; k * m * d],
      };
      for t in 0..m {
        let table = rope.row(t);
        for head in 0..k {
          let i = (t * k + head) * d;
          let j = (head * m + t) * d;
          rotate(&mut key[i..][..d], &table);
          cache.key[j..][..d].copy_from_slice(&key[i..][..d]);
          cache.value[j..][..d].copy_from_slice(&value[i..][..d]);
        }
      }
      for (tag, data) in [("key", &cache.key), ("value", &cache.value)] {
        let name = format!("layer.{}.{tag}", self.index);
        report[tag] = expected.check(&name, &[1, k, m, d], data)?;
      }
      banks.insert(self.index, cache);
    }
    let cache = banks
      .get(&self.spec.owner)
      .ok_or("Missing producer KV history")?;
    let mut output = vec![0.; query.len()];
    let scale = if qwen { (d as f32).sqrt().recip() } else { 1. };
    let mut scores = Vec::with_capacity(m);
    for t in 0..m {
      let table = rope.row(t);
      for head in 0..q {
        let first = (t * q + head) * d;
        let prefix = head / (q / k) * m * d;
        let row = &mut query[first..][..d];
        rotate(row, &table);
        scores.clear();
        // Masked slots have zero softmax mass. Shared readers stop at the same causal row.
        for i in 0..=t {
          let key = &cache.key[prefix + i * d..][..d];
          scores.push(row.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * scale);
        }
        softmax(&mut scores);
        let out = &mut output[first..][..d];
        for (i, &p) in scores.iter().enumerate() {
          let value = &cache.value[prefix + i * d..][..d];
          for (v, x) in out.iter_mut().zip(value) {
            *v += p * x;
          }
        }
      }
    }
    for (v, g) in output.iter_mut().zip(gate) {
      *v *= sigmoid(g);
    }
    let y = self.linear(&output, "self_attn.o_proj")?;
    Ok(if qwen {
      y
    } else {
      self.normalized(&y, "post_attention_layernorm")
    })
  }
}

// The 0.8B text checkpoint has one value head per key. The 9B M1 kernel above packs
// two value heads per key, and cannot consume this smaller state.
fn small_delta(
  w: &[f32],
  packed: &[f32],
  z: &[f32],
  a: &[f32],
  b: &[f32],
  mixed: &mut [f32],
) -> (Vec<f32>, Vec<f32>) {
  let (heads, width, channels) = (16, 128, 6144);
  let mut conv = vec![0.; channels * 4];
  let mut state = vec![0.; heads * width * width];
  let mut filtered = vec![0.; channels];
  let control = &w[channels * 4..];
  for (t, source) in packed.chunks_exact(channels).enumerate() {
    for (i, taps) in conv.chunks_exact_mut(4).enumerate() {
      taps.copy_within(1.., 0);
      taps[3] = source[i];
      let dot = taps
        .iter()
        .zip(&w[i * 4..])
        .map(|(x, k)| x * k)
        .sum::<f32>();
      filtered[i] = dot * sigmoid(dot);
    }
    for head in filtered[..2 * heads * width].chunks_exact_mut(width) {
      let inv = (head.iter().map(|v| v * v).sum::<f32>() + 1e-6)
        .sqrt()
        .recip();
      for item in head {
        *item *= inv;
      }
    }
    for (i, plane) in state.chunks_exact_mut(width * width).enumerate() {
      let [q, k, v] = [0, 1, 2].map(|part| &filtered[(part * heads + i) * width..][..width]);
      let id = t * heads + i;
      let time = a[id] + control[i];
      let decay = (-control[heads + i].exp() * (time.max(0.) + (-time.abs()).exp().ln_1p())).exp();
      let beta = sigmoid(b[id]);
      let mut prediction = [0.; 128];
      for (&gain, row) in k.iter().zip(plane.chunks_exact_mut(width)) {
        for (y, s) in prediction.iter_mut().zip(row) {
          *s *= decay;
          *y += gain * *s;
        }
      }
      let y = &mut mixed[id * width..][..width];
      for (j, row) in plane.chunks_exact_mut(width).enumerate() {
        let query = q[j] * (width as f32).sqrt().recip();
        for l in 0..width {
          row[l] += k[j] * ((v[l] - prediction[l]) * beta);
          y[l] += query * row[l];
        }
      }
      norm(y, Some(&control[2 * heads..]), 1e-6, false);
      for (item, &gate) in y.iter_mut().zip(&z[id * width..]) {
        *item *= gate * sigmoid(gate);
      }
    }
  }
  (conv, state)
}

pub(in crate::deploy::rk1828) struct Job {
  pub checkpoint: PathBuf,
  pub fixtures: Option<PathBuf>,
  pub layers: Vec<usize>,
  pub ids: PathBuf,
  pub capacity: usize,
  pub baseline: Option<PathBuf>,
  pub capture: Option<PathBuf>,
}

impl Job {
  fn fixture(&self, index: usize) -> Option<PathBuf> {
    self.fixtures.as_ref().map(|prefix| {
      let mut file = prefix.as_os_str().to_owned();
      file.push(format!("-{index}.safetensors"));
      PathBuf::from(file)
    })
  }
  pub fn run(&self, worker: &mut Worker) -> Result<Value> {
    let c = Architecture::read(&self.checkpoint)?;
    let owners = (0..c.family.dimensions().layers)
      .map(|i| Ok(c.family.layer(i)?.owner))
      .collect::<Result<Vec<_>>>()?;
    let ids: Vec<usize> = serde_json::from_value(reference::run(json!({"action":"dense",
      "layers":self.layers,"ids":self.ids,"fixtures":self.fixtures.is_some(),
      "capacity":self.capacity,"vocabulary":c.vocabulary,"owners":owners}))?)?;
    if self.baseline.is_some() && self.capture.is_some() {
      return Err("Choose a frozen baseline or a new capture, not both".into());
    }
    let scratch = if self.baseline.is_none() && self.capture.is_none() {
      Some(tempfile::tempdir()?)
    } else {
      None
    };
    let root = self
      .baseline
      .as_deref()
      .or(self.capture.as_deref())
      .or_else(|| scratch.as_ref().map(|dir| dir.path()))
      .ok_or("Missing reference output directory")?;
    let path = root.join("reference.json");
    let mut contract = json!({"schema_version":1,"model_type":c.config["model_type"],
      "layers":self.layers,"capacity":self.capacity,"ids":ids,"fixtures":self.fixtures.is_some(),
      "source":"transformers","dtype":"F32"});
    let shapes = if self.baseline.is_some() {
      let mut record = read_json(&path)?;
      let shapes = record
        .as_object_mut()
        .and_then(|m| m.remove("shapes"))
        .ok_or("Missing reference shapes")?;
      if record != contract {
        return Err("Dense reference metadata differs from the requested replay".into());
      }
      shapes
    } else {
      if self.capture.is_some() {
        fs::create_dir(root)?;
      }
      let args = json!({"checkpoint":absolute(&self.checkpoint)?,"output":absolute(root)?,
        "layers":self.layers,"ids":ids,"threads":std::thread::available_parallelism()?.get(),
        "fixtures":self.fixtures.as_ref().map(absolute).transpose()?});
      let shapes = worker.call("tools.reference.rk1828_dense", args)?;
      contract["shapes"] = shapes.clone();
      write_json(&path, &contract)?;
      shapes
    };
    let expected = Expected { root, shapes };
    let base = Checkpoint::open(&self.checkpoint, self.fixture(0).as_deref())?;
    let (mut hidden, ple) = inputs(&c, &base, &ids, &expected)?;
    let mut reports = vec![];
    let mut cache = BTreeMap::new();
    for &index in &self.layers {
      let source = if self.fixtures.is_some() && index != 0 {
        Some(Checkpoint::open(
          &self.checkpoint,
          self.fixture(index).as_deref(),
        )?)
      } else {
        None
      };
      let weights = parameters(source.as_ref().unwrap_or(&base), &c, index)?;
      let layer = Replay {
        c: &c,
        weights: &weights,
        rows: ids.len(),
        spec: c.family.layer(index)?,
        index,
      };
      let x = layer.normalized(&hidden, "input_layernorm");
      let mut report = json!({"layer":index,"tokens":ids.len()});
      let mixed = if layer.spec.heads == 0 {
        layer.delta(&x, &mut report, &expected)?
      } else {
        layer.attention(&x, &mut cache, &mut report, &expected)?
      };
      for (v, w) in hidden.iter_mut().zip(mixed) {
        *v += w;
      }
      hidden = layer.ffn(hidden, &ple)?;
      report["hidden"] = expected.check(
        &format!("layer.{index}.hidden"),
        &[1, ids.len(), c.width],
        &hidden,
      )?;
      reports.push(report);
    }
    Ok(Value::Array(reports))
  }
}

#[test]
fn frozen_expectations_reject_nonfinite_values_shape_and_large_errors() -> Result<()> {
  let tmp = tempfile::tempdir()?;
  let expected = Expected {
    root: tmp.path(),
    shapes: json!({"test":[1,2]}),
  };
  let file = tmp.path().join("test.f32");
  fs::write(
    &file,
    [1f32, 0.]
      .into_iter()
      .flat_map(f32::to_le_bytes)
      .collect::<Vec<_>>(),
  )?;
  expected.check("test", &[1, 2], &[1., 0.])?;
  assert!(expected.check("test", &[2, 1], &[1., 0.]).is_err());
  assert!(expected.check("test", &[1, 2], &[0.1, 0.]).is_err());
  assert!(expected.check("test", &[1, 2], &[f32::NAN, 0.]).is_err());
  fs::write(file, [0; 4])?;
  assert!(expected.check("test", &[1, 2], &[0., 0.]).is_err());
  Ok(())
}
