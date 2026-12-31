//! Independent teacher-forced, input/output and tied-head diagnostic fixtures.
use super::{
  cpu::{bytes, Cpu, Trace},
  model_config, verify_export, weight_sizes,
};
use crate::{
  deploy::weights,
  validate::{Comparator, Dtype, Kernel, Prefixes, Validate},
};
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::{read_json, valid_id, write_json},
  opt_plan::{Config, ModelConfig, MODEL_SCHEMA},
  session::read_requests,
  Result,
};
use std::{collections::BTreeMap, fs, path::Path};

const SEED: [u32; 8] = [2, 2061, 32, 52, 259, 13, 1768, 116];

fn save(dir: &Path, name: &str, data: &[f32]) -> Result<()> {
  Ok(fs::write(dir.join(format!("{name}.bin")), bytes(data)?)?)
}

fn best(scores: &[f32]) -> u32 {
  let mut id = 0;
  for (i, &score) in scores.iter().enumerate().skip(1) {
    if score > scores[id] {
      id = i;
    }
  }
  id as u32
}

fn metadata(
  dir: &Path,
  model: ModelConfig,
  manifest: &Value,
  mode: &str,
  tokens: Vec<u32>,
) -> Result<Value> {
  let weights = weight_sizes(manifest)?;
  let teacher = mode == "teacher";
  let mut names = model.io_shapes();
  if teacher {
    for layer in 0..model.decoder.layers {
      names.extend(model.decoder.layer_shapes(layer)?);
    }
  }
  let mut weight_bytes = 0;
  for name in names.keys() {
    weight_bytes += weights.get(name).ok_or("Missing OPT fixture weight")?;
  }
  let report = json!({"schema_version":MODEL_SCHEMA,"pack_id":manifest["pack_id"],
    "mode":mode,"tokens":tokens,"count":tokens.len(),"capacity":model.decoder.capacity,
    "layers":model.decoder.layers,"weight_bytes":weight_bytes,
    "state_bytes":if teacher{super::weights::kv_bytes(model)}else{0},
    "hardware_execution_proven":false});
  write_json(&dir.join("model.json"), &model)?;
  write_json(&dir.join("reference.json"), &report)?;
  Ok(report)
}

fn save_io(
  dir: &Path,
  i: usize,
  input: &[f32],
  hidden: &[f32],
  projected: &[f32],
  logits: &[f32],
) -> Result<u32> {
  for (name, data) in [
    ("embedding", input),
    ("hidden", hidden),
    ("projected", projected),
    ("logits", logits),
  ] {
    save(dir, &format!("{name}.{i}"), data)?;
  }
  Ok(best(logits))
}

fn tiny() -> ModelConfig {
  ModelConfig {
    schema_version: MODEL_SCHEMA,
    decoder: Config {
      hidden: 8,
      intermediate: 16,
      heads: 2,
      layers: 1,
      capacity: 8,
      epsilon: 1e-5,
    },
    embedding: 8,
    vocabulary: 19,
    positions: 8,
    position_offset: 2,
    block_rows: 8,
    bos: 2,
    eos: 2,
    pad: 1,
  }
}

pub(super) fn selection(dir: &Path) -> Result<Value> {
  // Score columns isolate negative maxima, equal scores across shard boundaries, and
  // the short last shard. Basis vectors make the expected logits exact FP16 values.
  let mut table = [[0f32; 8]; 19];
  for (i, row) in table.iter_mut().enumerate() {
    row[4] = -((i + 1) as f32);
  }
  for (row, col, value) in [
    (3, 1, 2.),
    (9, 1, 2.),
    (18, 2, 3.),
    (17, 3, 2.),
    (18, 3, 2.),
    (9, 5, 4.),
    (7, 6, 3.),
    (8, 6, 3.),
  ] {
    table[row][col] = value;
  }
  let mut identity = [[0f32; 8]; 8];
  for (i, row) in identity.iter_mut().enumerate() {
    row[i] = 1.;
  }
  let mut records = Vec::new();
  let mut raw = Vec::new();
  for (name, data) in [
    ("embed_tokens", table.as_flattened()),
    ("embed_positions", &[0.; 80]),
    ("project_in", identity.as_flattened()),
    ("project_out", identity.as_flattened()),
  ] {
    let start = raw.len() as u64;
    raw.extend(bytes(data)?);
    let name = format!("decoder.{name}.weight");
    records.push(weights::Entry {
      text_name: name.clone(),
      source_name: name,
      file: "source.f16".into(),
      dtype: "F16".into(),
      target_dtype: "F16".into(),
      shape: vec![(data.len() / 8) as u32, 8],
      data_offsets: [start, raw.len() as u64],
    });
  }
  fs::write(dir.join("source.f16"), raw)?;
  let deployment = dir.join("deployment");
  fs::create_dir(&deployment)?;
  let manifest = weights::build_raw(&deployment, dir, &records, 8, json!({"synthetic":true}))?;
  let mut tokens = Vec::new();
  let mut cases = String::new();
  for (i, id) in [0, 3, 7, 8, 9, 17, 18].into_iter().enumerate() {
    cases.push_str(&format!("{id} {i}\n"));
    let logits = table.map(|row| row[i]);
    tokens.push(save_io(
      dir,
      i,
      &table[id],
      &identity[i],
      &identity[i],
      &logits,
    )?);
  }
  fs::write(dir.join("cases.txt"), cases)?;
  metadata(dir, tiny(), &manifest, "selection", tokens)
}

pub(super) fn io(dir: &Path, deployment: &Path, capacity: usize) -> Result<Value> {
  let model = model_config(capacity)?;
  let manifest = verify_export(deployment)?;
  // A shorter cache still uses the same causal final-layer activations.
  let capture = Cpu::open(
    deployment,
    &manifest,
    model_config(capacity.max(SEED.len()))?,
  )?;
  let mut trace = Trace::new();
  let mut state = capture.session();
  capture.forward(&mut state, &SEED, false, Some(&mut trace))?;
  let mut tokens = Vec::new();
  let mut cases = String::new();
  let d = model.decoder;
  for (i, id) in [0, 2, 4095, 4096, 49152, 50271].into_iter().enumerate() {
    let position = if i == 5 {
      capacity - 1
    } else {
      i.min(capacity - 1)
    };
    cases.push_str(&format!("{id} {position}\n"));
    let hidden = &trace["layer.23.output"][i * d.hidden..(i + 1) * d.hidden];
    let (projected, logits) = capture.head(hidden)?;
    let input = capture.embedding(&[id], position)?;
    tokens.push(save_io(dir, i, &input, hidden, &projected, &logits)?);
  }
  fs::write(dir.join("cases.txt"), cases)?;
  metadata(dir, model, &manifest, "io", tokens)
}

pub(super) fn teacher(
  dir: &Path,
  deployment: &Path,
  capacity: usize,
  layers: usize,
  steps: usize,
  path: Option<&Path>,
) -> Result<Value> {
  let mut model = model_config(capacity)?;
  if !(1..=model.decoder.layers).contains(&layers) {
    return Err("Invalid teacher layer count".into());
  }
  model.decoder.layers = layers;
  let tokens = if let Some(path) = path {
    let mut rows = read_requests(path, model.vocabulary as u32, capacity)?;
    if rows.len() != 1 {
      return Err("Expected one OPT teacher sequence".into());
    }
    rows.remove(0)
  } else {
    if !(1..=capacity).contains(&steps) {
      return Err("Invalid teacher step count".into());
    }
    SEED.into_iter().cycle().take(steps).collect()
  };
  let manifest = verify_export(deployment)?;
  let cpu = Cpu::open(deployment, &manifest, model)?;
  let mut state = cpu.session();
  let selected: Vec<_> = (0..layers).collect();
  let mut predictions = Vec::new();
  for (i, &token) in tokens.iter().enumerate() {
    let input = cpu.embedding(&[token], i)?;
    let trace = cpu.trace_slice(&mut state, &input, &selected)?;
    let prefix = format!("teacher.{i}");
    save(dir, &format!("{prefix}.embedding"), &input)?;
    for &j in &selected {
      let name = format!("layer.{j}");
      save(
        dir,
        &format!("{prefix}.{name}"),
        &trace[&format!("{name}.output")],
      )?;
      for (v, part) in [(false, "keys"), (true, "values")] {
        save(dir, &format!("{prefix}.{name}.{part}"), &state.cache(j, v))?;
      }
      if i == 0 {
        for key in ["attention_norm", "mlp"] {
          save(
            dir,
            &format!("{prefix}.{name}.{key}"),
            &trace[&format!("{name}.{key}")],
          )?;
        }
      }
    }
    let (projection, logits) = cpu.head(&trace[&format!("layer.{}.output", layers - 1)])?;
    save(dir, &format!("{prefix}.projected"), &projection)?;
    save(dir, &format!("{prefix}.logits"), &logits)?;
    predictions.push(best(&logits));
  }
  super::request::write_rows(&dir.join("tokens.txt"), &[tokens])?;
  metadata(dir, model, &manifest, "teacher", predictions)
}

fn actual_tokens(path: &Path) -> Result<Vec<u32>> {
  let tokens = fs::read_to_string(path)?;
  Ok(
    tokens
      .split_whitespace()
      .map(str::parse)
      .collect::<std::result::Result<_, _>>()?,
  )
}

fn history(path: &Path, c: Config, count: usize) -> Result<Vec<u8>> {
  let size = 2 * c.hidden * c.capacity;
  let data = fs::read(path)?;
  if data.len() != size || count > c.capacity {
    return Err("Invalid OPT teacher cache shape".into());
  }
  let visible = 2 * c.head_dim() * count;
  Ok(
    data
      .chunks_exact(size / c.heads)
      .flat_map(|head| &head[..visible])
      .copied()
      .collect(),
  )
}

pub(super) fn evaluate(
  dir: &Path,
  actual: &Path,
  evidence: &Path,
  reference: &Value,
) -> Result<Value> {
  let c = ModelConfig::open(dir)?;
  let d = c.decoder;
  let teacher = reference["mode"] == "teacher";
  let exact = reference["mode"] == "selection";
  let expected: Vec<u32> = serde_json::from_value(reference["tokens"].clone())?;
  let n = expected.len();
  let mut geometry = if exact {
    tiny()
  } else {
    model_config(d.capacity)?
  };
  if teacher && d.layers <= 24 {
    geometry.decoder.layers = d.layers;
  }
  if (!teacher && !exact && reference["mode"] != "io")
    || serde_json::to_value(c)? != serde_json::to_value(geometry)?
    || reference["schema_version"] != MODEL_SCHEMA
    || reference["layers"] != d.layers
    || reference["capacity"] != d.capacity
    || reference["count"] != n
    || !reference["pack_id"].as_str().is_some_and(valid_id)
    || expected.iter().any(|&id| c.validate_token(id).is_err())
    || !(if teacher {
      (1..=d.capacity).contains(&n)
    } else if exact {
      n == 7
    } else {
      n == 6
    })
  {
    return Err("OPT fixture and model configurations disagree".into());
  }
  let execution = read_json(&actual.join("execution.json"))?;
  let evidence = read_json(evidence)?;
  let mut checks = BTreeMap::new();
  let lifecycle = super::evaluate::released(&execution, &execution)
    && crate::np101::ep::clean_execution(&evidence)
    && execution["pack_id"] == reference["pack_id"]
    && execution["bounds_rejected"] == true
    && if teacher {
      execution["reset_rejected_stale"] == true
        && execution["steps"] == n * 4
        && execution["layers"] == d.layers
        && execution["cache_writes"] == n * 4 * d.layers
    } else {
      execution["cases"] == n
    };
  checks.insert("lifecycle".to_owned(), lifecycle);
  let mut comparator = Comparator::new(1, Kernel::Auto)?;
  let sequences: &[&str] = if teacher {
    &["teacher", "reset", "final", "fresh"]
  } else {
    &["io"]
  };
  let mut comparisons = BTreeMap::new();
  for &sequence in sequences {
    let first = if matches!(sequence, "final" | "fresh") {
      n - 1
    } else {
      0
    };
    let file = if teacher {
      format!("{sequence}.tokens.txt")
    } else {
      "tokens.txt".into()
    };
    checks.insert(
      file.clone(),
      actual_tokens(&actual.join(file))? == expected[first..],
    );
    for i in first..n {
      let mut fields = vec![
        ("embedding".to_owned(), d.hidden, false),
        ("projected".to_owned(), c.embedding, false),
        ("logits".to_owned(), c.vocabulary, false),
      ];
      if teacher {
        for layer in 0..d.layers {
          fields.push((format!("layer.{layer}"), d.hidden, false));
          for key in ["keys", "values"] {
            fields.push((format!("layer.{layer}.{key}"), d.hidden * (i + 1), true));
          }
        }
      }
      for (name, elements, cache) in fields {
        let base = if teacher {
          format!("teacher.{i}.{name}")
        } else {
          format!("{name}.{i}")
        };
        let label = if teacher {
          format!("{sequence}.{i}.{name}")
        } else {
          base.clone()
        };
        let current = actual.join(format!("{label}.bin"));
        let matched = comparator
          .tensor(&Validate {
            expected: dir.join(format!("{base}.bin")),
            actual: current.clone(),
            dtype: Dtype::F16,
            elements: Some(elements as u64),
            row_elements: None,
            bitwise: false,
            prefixes: cache.then_some(Prefixes {
              visible: (2 * (i + 1) * d.head_dim()) as u64,
              stride: (2 * d.capacity * d.head_dim()) as u64,
            }),
            atol: if exact { 0. } else { 0.08 },
            rtol: if exact { 0. } else { 0.02 },
          })?
          .summary;
        checks.insert(label.clone(), matched["passed"] == true);
        comparisons.insert(label.clone(), matched);
        if cache && i > first {
          let prior = actual.join(format!("{sequence}.{}.{name}.bin", i - 1));
          checks.insert(
            format!("{label}.history"),
            history(&current, d, i)? == history(&prior, d, i)?,
          );
        }
        if teacher && sequence != "teacher" {
          let original = actual.join(format!("{base}.bin"));
          let same = if cache {
            history(&current, d, i + 1)? == history(&original, d, i + 1)?
          } else {
            fs::read(&current)? == fs::read(&original)?
          };
          checks.insert(format!("{label}.repeat"), same);
        }
      }
    }
  }
  let passed = checks.values().all(|&v| v);
  Ok(
    json!({"schema_version":MODEL_SCHEMA,"passed":passed,"checks":checks,
    "comparisons":comparisons,"status":if passed{"numerical_pass"}else{"failed"},
    "execution":execution,"evidence":evidence,"hardware_execution_proven":false,
    "device_residency_verified":false}),
  )
}

#[cfg(test)]
mod tests {
  use super::*;
  #[test]
  fn tied_head_resolves_negative_maxima_short_tail_and_cross_block_ties() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let metadata = selection(dir)?;
    assert_eq!(metadata["tokens"], json!([0, 3, 18, 17, 0, 9, 7]));
    let device = dir.join("synthetic");
    fs::create_dir(&device)?;
    for i in 0..7 {
      for field in ["embedding", "projected", "logits"] {
        let name = format!("{field}.{i}.bin");
        fs::copy(dir.join(&name), device.join(&name))?;
      }
    }
    let evidence = dir.join("synthetic-evidence.json");
    write_json(
      &evidence,
      &json!({"returncode":0,"process_group_exited":true,
       "device_recovery_required":false,"timeout":false,"remaining_processes":[]}),
    )?;
    write_json(
      &device.join("execution.json"),
      &json!({"pack_id":metadata["pack_id"],
      "schema_version":2,"status":"executed","phase":"complete","released":true,
      "cases":7,"bounds_rejected":true,"const_peak_bytes":1024,"nonconst_peak_bytes":64,
      "const_live_bytes":0,"nonconst_live_bytes":0}),
    )?;
    fs::write(device.join("tokens.txt"), "0 3 18 17 0 9 7")?;
    assert_eq!(
      evaluate(dir, &device, &evidence, &metadata)?["passed"],
      true
    );
    fs::write(device.join("tokens.txt"), "0 9 18 17 0 9 7")?;
    assert_eq!(
      evaluate(dir, &device, &evidence, &metadata)?["passed"],
      false
    );
    Ok(())
  }

  #[test]
  fn appending_preserves_prior_teacher_slots_bitwise() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let d = tiny().decoder;
    let mut raw = vec![0; d.capacity * d.hidden * 2];
    fs::write(dir.join("old"), &raw)?;
    raw[8] = 1;
    fs::write(dir.join("valid"), &raw)?;
    raw[65] = 0x80;
    fs::write(dir.join("changed"), &raw)?;
    let first = |name: &str| history(&dir.join(name), d, 1);
    assert_eq!(first("old")?, first("valid")?);
    assert_ne!(first("old")?, first("changed")?);
    Ok(())
  }
}
