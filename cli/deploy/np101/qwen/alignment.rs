//! Compare the recurrent one-row reference to a triangular block calculation from empty state.
use super::*;
use crate::deploy::np101::qwen::{
  request::encode,
  weights::{checkpoint, components, verify},
};
use clap::Args;
use std::path::PathBuf;

#[derive(Debug, Args)]
pub struct Reference {
  /// Local checkpoint and tokenizer.
  #[arg(long)]
  model: PathBuf,
  #[arg(long)]
  deployment: PathBuf,
  /// New directory for raw snapshots, traces and pass/fail records.
  #[arg(long)]
  output: PathBuf,
  /// Compare sequential and chunk prefill at all power-of-two lengths up to this value.
  #[arg(long, default_value_t = 8)]
  rows: usize,
  /// Maximum CPU workers for this diagnostic.
  #[arg(long)]
  jobs: Option<usize>,
}

pub(super) fn chunk(delta: &mut Delta, c: &Components, w: &Weights, x: &[f32]) -> Result<Vec<f32>> {
  solve(delta, c, w, x, false)
}

fn solve(
  delta: &mut Delta,
  c: &Components,
  w: &Weights,
  x: &[f32],
  fixed: bool,
) -> Result<Vec<f32>> {
  let (n, k, v) = (c.delta_heads, c.key_dim, c.value_dim);
  let rows = x.len() / c.hidden;
  let linear = |x: &[f32], name: &str| -> Result<Vec<f32>> {
    let matrix = &w[&format!("linear_attn.{name}.weight")];
    if !fixed {
      return block_half(x, rows, matrix);
    }
    // Keep each projected row identical to the scalar path for the recurrence-only comparison.
    let mut projected = vec![];
    for row in x.chunks_exact(x.len() / rows) {
      projected.extend(project_half(row, matrix)?);
    }
    Ok(projected)
  };
  let packed = linear(x, "in_proj_qkv")?;
  let gate = linear(x, "in_proj_z")?;
  let a = linear(x, "in_proj_a")?;
  let b = linear(x, "in_proj_b")?;
  let qkv: Vec<_> = packed
    .chunks_exact(n * (2 * k + v))
    .map(|p| delta.convolve(c, w, p))
    .collect();
  let bias = &w["linear_attn.dt_bias"];
  let log = &w["linear_attn.A_log"];
  let norm = &w["linear_attn.norm.weight"];
  let mut heads = vec![0.; n * rows * v];
  delta
    .recurrent
    .par_chunks_exact_mut(k * v)
    .zip(heads.par_chunks_exact_mut(rows * v))
    .enumerate()
    .for_each(|(h, (state, output))| {
      let query = |i: usize| &qkv[i][h * k..(h + 1) * k];
      let key = |i: usize| &qkv[i][(n + h) * k..(n + h + 1) * k];
      let value = |i: usize| &qkv[i][2 * n * k + h * v..2 * n * k + (h + 1) * v];
      let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f32>();
      let mut g = vec![0.; rows];
      let mut solved = vec![0.; rows * v];
      for t in 0..rows {
        let time = a[t * n + h] + bias[h];
        let softplus = if time > 20. { time } else { time.exp().ln_1p() };
        g[t] = if t == 0 { 0. } else { g[t - 1] } - log[h].exp() * softplus;
        let beta = half(sigmoid(b[t * n + h]));
        let y = &mut output[t * v..(t + 1) * v];
        // Solve a strictly lower triangular system for all value corrections.
        for j in 0..v {
          solved[t * v + j] = beta * value(t)[j];
        }
        for i in 0..t {
          let factor = beta * dot(key(t), key(i)) * (g[t] - g[i]).exp();
          for j in 0..v {
            solved[t * v + j] -= factor * solved[i * v + j];
          }
        }
        // Read causal values directly. Only the final state needs materializing.
        for i in 0..=t {
          let decay = (g[t] - g[i]).exp();
          let score = dot(query(t), key(i)) * decay;
          for j in 0..v {
            y[j] += score * solved[i * v + j];
          }
          if t + 1 == rows {
            for (row, &val) in state.chunks_exact_mut(v).zip(key(i)) {
              for j in 0..v {
                row[j] += val * decay * solved[i * v + j];
              }
            }
          }
        }
        for item in y.iter_mut() {
          *item = half(*item);
        }
        let inv = (square_sum(y) / v as f32 + c.epsilon).sqrt().recip();
        for j in 0..v {
          y[j] = half(half(y[j] * inv) * norm[j] * silu(gate[(t * n + h) * v + j]));
        }
      }
    });
  let mut merged = Vec::with_capacity(heads.len());
  for t in 0..rows {
    for h in 0..n {
      let i = (h * rows + t) * v;
      merged.extend_from_slice(&heads[i..i + v]);
    }
  }
  linear(&merged, "out_proj")
}

struct Trace {
  root: PathBuf,
  index: Value,
}

impl Trace {
  fn new(root: PathBuf) -> Result<Self> {
    fs::create_dir(&root)?;
    Ok(Self {
      root,
      index: json!({}),
    })
  }

  fn tensor(&mut self, name: &str, values: &[f32], shape: &[usize], wide: bool) -> Result<()> {
    if shape.iter().product::<usize>() != values.len() || values.iter().any(|x| !x.is_finite()) {
      return Err(format!("Invalid Qwen diagnostic tensor {name}").into());
    }
    let path = format!("{name}.bin");
    let bytes = if wide {
      values
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect::<Vec<_>>()
    } else {
      values
        .iter()
        .flat_map(|&x| f16::from_f32(x).to_le_bytes())
        .collect()
    };
    File::create_new(self.root.join(&path))?.write_all(&bytes)?;
    self.index[name] = json!({"shape":shape,"dtype":if wide{"<f4"}else{"<f2"},"path":path,
      "bytes":bytes.len(),"max_abs":values.iter().fold(0f32,|m,x|m.max(x.abs()))});
    Ok(())
  }

  fn finish(self) -> Result<()> {
    write_json(&self.root.join("index.json"), &self.index)
  }
}

struct Snapshot {
  data: Vec<f32>,
  shape: Vec<usize>,
  wide: bool,
}

fn states(model: &Model, c: &Components, rows: usize) -> BTreeMap<String, Snapshot> {
  let mut all = BTreeMap::new();
  for (index, layer) in model.layers.iter().enumerate() {
    let mut add = |key: &str, data: Vec<f32>, shape: Vec<usize>, wide: bool| {
      all.insert(
        format!("layer.{index}.{key}"),
        Snapshot { data, shape, wide },
      );
    };
    match &layer.state {
      State::Delta(m) => {
        let channels = c.delta_heads * (2 * c.key_dim + c.value_dim);
        add(
          "convolution",
          m.convolution.clone(),
          vec![1, channels, c.convolution_width],
          false,
        );
        add(
          "recurrent",
          m.recurrent.clone(),
          vec![1, c.delta_heads, c.key_dim, c.value_dim],
          true,
        );
      }
      State::Attention(m) => {
        let shape = vec![1, c.kv_heads, rows, c.head_dim];
        add("keys", m.keys.concat(), shape.clone(), false);
        add("values", m.values.concat(), shape, false);
      }
    }
  }
  all
}

fn compare(a: &[f32], b: &[f32], tolerance: &Value) -> Result<Value> {
  if a.len() != b.len() || a.is_empty() {
    return Err("Invalid CPU comparison size".into());
  }
  let atol = tolerance["atol"]
    .as_f64()
    .ok_or("Missing absolute tolerance")?;
  let rtol = tolerance["rtol"]
    .as_f64()
    .ok_or("Missing relative tolerance")?;
  let mut failures = 0;
  let mut max = 0f64;
  for (&x, &y) in a.iter().zip(b) {
    if !x.is_finite() || !y.is_finite() {
      return Err("Nonfinite CPU comparison".into());
    }
    let diff = (f64::from(x) - f64::from(y)).abs();
    max = max.max(diff);
    if diff > atol + rtol * f64::from(y).abs() {
      failures += 1;
    }
  }
  Ok(
    json!({"pass":failures==0,"elements":a.len(),"over_budget":failures,
    "max_abs":max,"atol":atol,"rtol":rtol}),
  )
}

fn logits(model: &Model, c: &Components, mut x: Vec<f32>) -> Result<Vec<f32>> {
  let rows = x.len() / c.hidden;
  for row in x.chunks_exact_mut(c.hidden) {
    rms(row, &model.norm, c.epsilon);
  }
  block_half(&x, rows, &model.embedding)
}

fn save_states(
  root: PathBuf,
  states: &BTreeMap<String, Snapshot>,
  logits: &[f32],
  rows: usize,
) -> Result<()> {
  let mut trace = Trace::new(root)?;
  trace.tensor("logits", logits, &[1, rows, VOCABULARY as usize], false)?;
  for (name, state) in states {
    trace.tensor(name, &state.data, &state.shape, state.wide)?;
  }
  trace.finish()
}

impl Reference {
  pub fn run(&self) -> Result<Value> {
    if !matches!(self.rows, 1 | 2 | 4 | 8) || self.jobs == Some(0) {
      return Err("Expected 1, 2, 4 or 8 reference rows and a positive worker count".into());
    }
    let m = verify(&self.deployment)?;
    let config = checkpoint(&self.model)?;
    if config != m["text_config"] {
      return Err("Qwen reference and checkpoint differ".into());
    }
    let c = components(&config, 512)?;
    let prompt = "中国的首都是哪里？请只回答城市名。";
    let (_, tokens) = encode(&self.model, prompt)?;
    let ids = tokens
      .get(..self.rows)
      .ok_or("Qwen alignment prompt too short")?;
    if let Some(parent) = self.output.parent() {
      fs::create_dir_all(parent)?;
    }
    fs::create_dir(&self.output)?;
    let check = || self.check(&m, &c, ids).map_err(|e| e.to_string());
    let report = if let Some(jobs) = self.jobs {
      rayon::ThreadPoolBuilder::new()
        .num_threads(jobs)
        .build()?
        .install(check)?
    } else {
      check()?
    };
    write_json(&self.output.join("reference.json"), &report)?;
    if report["status"] != "passed" {
      return Err("Qwen CPU alignment exceeded tolerances".into());
    }
    Ok(report)
  }

  fn check(&self, m: &Value, c: &Components, ids: &[u32]) -> Result<Value> {
    let limits: Value = serde_json::from_str(include_str!(
      "../../../../tools/validate/qwen3_5/tolerances.json"
    ))?;
    let mut model = Model::load(&self.deployment, m, c)?;
    let mut trace = Trace::new(self.output.join("trace"))?;
    let mut seq = vec![];
    let mut inputs = vec![];
    let mut fixed_inputs = vec![];
    let mut checkpoints = BTreeMap::new();
    let mut fixed = vec![];
    let mut passed = true;
    for (step, &id) in ids.iter().enumerate() {
      let rows = step + 1;
      let offset = id as usize * c.hidden;
      let mut x = model.embedding[offset..offset + c.hidden].to_vec();
      inputs.extend_from_slice(&x);
      for (i, layer) in model.layers.iter_mut().enumerate() {
        let prefix = format!("token.{rows:04}.layer.{i}");
        let selected = matches!(i, 0 | 3);
        let mut mixed = vec![];
        layer.forward(c, &mut x, step, |field, data| {
          if selected {
            trace.tensor(&format!("{prefix}.{field}"), data, &[1, 1, c.hidden], false)?;
          }
          if i == 0 {
            if field == "normalized" {
              fixed_inputs.extend_from_slice(data);
            }
            if field == "mixer" {
              mixed.extend_from_slice(data);
            }
          }
          Ok(())
        })?;
        if let State::Delta(mixer) = &layer.state {
          if i == 0 {
            trace.tensor(
              &format!("{prefix}.recurrent"),
              &mixer.recurrent,
              &[1, c.delta_heads, c.key_dim, c.value_dim],
              true,
            )?;
            let mut from_zero = Delta::new(c);
            let output = solve(&mut from_zero, c, &layer.weights, &fixed_inputs, true)?;
            let state = compare(
              &from_zero.recurrent,
              &mixer.recurrent,
              &limits["fixed_input_fp32_state"],
            )?;
            let output = compare(
              &output[step * c.hidden..],
              &mixed,
              &limits["fixed_input_fp16_output"],
            )?;
            passed &= state["pass"] == true && output["pass"] == true;
            fixed.push(json!({"step":rows,"state":state,"output":output}));
          }
        }
      }
      seq.extend(logits(&model, c, x)?);
      if rows.is_power_of_two() {
        checkpoints.insert(rows, states(&model, c, rows));
      }
    }
    trace.finish()?;
    write_json(&self.output.join("fixed-input-recurrence.json"), &fixed)?;
    let mut comparisons = vec![];
    for (rows, expected) in checkpoints {
      let mut x = inputs[..rows * c.hidden].to_vec();
      for (layer, kind) in model.layers.iter_mut().zip(&c.layer_types) {
        layer.state = match kind {
          Mixer::Delta => State::Delta(Delta::new(c)),
          Mixer::Attention => State::Attention(Attention::new(c)),
        };
        layer.step(c, &mut x, 0)?;
      }
      let chunked = logits(&model, c, x)?;
      let actual = states(&model, c, rows);
      let expected_logits = &seq[..chunked.len()];
      save_states(
        self.output.join(format!("prefill-{rows}")),
        &actual,
        &chunked,
        rows,
      )?;
      save_states(
        self.output.join(format!("sequential-{rows}")),
        &expected,
        expected_logits,
        rows,
      )?;
      let scores = compare(&chunked, expected_logits, &limits["fp16_pipeline"])?;
      let mut states = json!({});
      let mut ok = scores["pass"] == true;
      for (name, state) in actual {
        let key = if state.wide {
          "fp32_state_from_fp16_pipeline"
        } else {
          "fp16_pipeline"
        };
        let result = compare(&state.data, &expected[&name].data, &limits[key])?;
        ok &= result["pass"] == true;
        states[&name] = result;
      }
      comparisons.push(json!({"tokens":rows,"logits":scores,"states":states,"pass":ok}));
      passed &= ok;
    }
    write_json(&self.output.join("prefill-alignment.json"), &comparisons)?;
    Ok(
      json!({"schema_version":2,"pack_id":m["pack_id"],"tokens":ids,"reference":origin(),
      "comparisons":comparisons.len(),"status":if passed{"passed"}else{"failed"},
      "output":self.output,"hardware_execution_proven":false}),
    )
  }
}

#[test]
fn triangular_delta_and_causal_attention_match_single_row_execution() -> Result<()> {
  let c = Components::parse(
    "specferry-qwen-components 1\n4 6 2 1 4 128 2 10000 1e-6 2 3 2 4\ndelta attention",
  )?;
  let mut weights = Weights::new();
  for (name, size) in [
    ("linear_attn.in_proj_qkv.weight", 16 * 4),
    ("linear_attn.in_proj_z.weight", 4 * 4),
    ("linear_attn.in_proj_a.weight", 2 * 4),
    ("linear_attn.in_proj_b.weight", 2 * 4),
    ("linear_attn.conv1d.weight", 16 * 4),
    ("linear_attn.dt_bias", 2),
    ("linear_attn.A_log", 2),
    ("linear_attn.norm.weight", 2),
    ("linear_attn.out_proj.weight", 4 * 4),
    ("self_attn.q_proj.weight", 16 * 4),
    ("self_attn.k_proj.weight", 4 * 4),
    ("self_attn.v_proj.weight", 4 * 4),
    ("self_attn.q_norm.weight", 4),
    ("self_attn.k_norm.weight", 4),
    ("self_attn.o_proj.weight", 8 * 4),
  ] {
    weights.insert(
      name.into(),
      (0..size)
        .map(|i| ((i * 7) % 13) as f32 / 16. - 0.25)
        .collect(),
    );
  }
  let x: Vec<_> = (0..16).map(|i| i as f32 / 16. - 0.5).collect();
  let mut sequential = Delta::new(&c);
  let mut block = Delta::new(&c);
  let mut sequential_attn = Attention::new(&c);
  let mut block_attn = Attention::new(&c);
  let mut delta = vec![];
  let mut attn = vec![];
  for (position, row) in x.chunks_exact(4).enumerate() {
    delta.extend(sequential.step(&c, &weights, row, position)?);
    attn.extend(sequential_attn.step(&c, &weights, row, position)?);
  }
  let block_out = block.step(&c, &weights, &x, 0)?;
  let block_attended = block_attn.step(&c, &weights, &x, 0)?;
  assert_eq!(attn, block_attended);
  assert_eq!(sequential_attn.keys, block_attn.keys);
  assert_eq!(sequential_attn.values, block_attn.values);
  assert_eq!(sequential.convolution, block.convolution);
  let tol = json!({"atol":0.0001,"rtol":0.001});
  assert_eq!(
    compare(&block.recurrent, &sequential.recurrent, &tol)?["pass"],
    true
  );
  assert_eq!(compare(&block_out, &delta, &tol)?["pass"], true);
  assert!(block.step(&c, &weights, &x, 4).is_err());
  Ok(())
}
