//! CPU fixtures and post-run checks for the resident decoder-slice probe.
use super::{
  cpu::{bytes, Cpu},
  diagnostics::compare,
  model_config, verify_export, weight_sizes,
};
use crate::deploy::publish;
use clap::Args;
use half::f16;
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::{read_json, valid_id, write_json},
  opt_plan::{Config, MODEL_SCHEMA},
  Result,
};
use std::{
  collections::BTreeMap,
  fs,
  path::{Path, PathBuf},
};

const OUTPUTS: [&str; 14] = [
  "query",
  "key",
  "value",
  "probabilities",
  "mixer",
  "attention_residual",
  "attention_norm",
  "fc1",
  "activation",
  "mlp",
  "ffn_residual",
  "output",
  "keys",
  "values",
];

#[derive(Debug, Args)]
pub struct PrepareComponents {
  /// Decoder slice, teacher-forced model, real checkpoint IO, or exact synthetic tied head.
  #[arg(long,default_value="decoder",value_parser=["decoder","teacher","io","selection"])]
  mode: String,
  #[arg(long)]
  deployment: Option<PathBuf>,
  /// Directory containing trace/manifest.json and reference.json.
  #[arg(long)]
  reference: Option<PathBuf>,
  /// A single pre-tokenized teacher sequence instead of the standard repeating sequence.
  #[arg(long, conflicts_with = "steps")]
  tokens: Option<PathBuf>,
  #[arg(long)]
  output: PathBuf,
  #[arg(long, default_value_t = 0)]
  first_layer: usize,
  #[arg(long)]
  layers: Option<usize>,
  #[arg(long)]
  steps: Option<usize>,
  #[arg(long)]
  capacity: Option<usize>,
  #[arg(long, default_value_t = 0)]
  prompt: usize,
}

#[derive(Debug, Args)]
pub struct EvaluateComponents {
  #[arg(long)]
  fixture: PathBuf,
  #[arg(long)]
  actual: PathBuf,
  /// Process supervisor evidence for this run.
  #[arg(long)]
  evidence: PathBuf,
  /// New file for the numerical comparison report, including failures.
  #[arg(long)]
  output: PathBuf,
}

pub(super) fn read(path: &Path, elements: usize) -> Result<Vec<f32>> {
  let meta = path.symlink_metadata()?;
  if !meta.is_file() || meta.len() != 2 * elements as u64 {
    return Err(format!("Invalid FP16 fixture size: {}", path.display()).into());
  }
  Ok(
    fs::read(path)?
      .chunks_exact(2)
      .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
      .collect(),
  )
}

fn inputs(
  dir: &Path,
  trace: &Value,
  first: usize,
  prompt: usize,
  hidden: usize,
) -> Result<BTreeMap<usize, Vec<f32>>> {
  let prefix = format!("prompt.{prompt}.token.");
  let suffix = format!(".layer.{first}.input");
  let mut rows = BTreeMap::new();
  for record in trace["tensors"]
    .as_array()
    .ok_or("Expected OPT activation traces")?
  {
    let key = record["name"]
      .as_str()
      .ok_or("Missing OPT activation name")?;
    let Some(step) = key
      .strip_prefix(&prefix)
      .and_then(|s| s.strip_suffix(&suffix))
    else {
      continue;
    };
    let number = step.parse::<usize>()?;
    if record["path"] != format!("{key}.bin")
      || record["shape"] != json!([1, 1, hidden])
      || record["dtype"] != "F16"
      || step != number.to_string()
    {
      return Err(format!("Invalid captured OPT activation {key}").into());
    }
    let value = read(&dir.join(format!("{key}.bin")), hidden)?;
    if value.iter().any(|v| !v.is_finite()) || rows.insert(number, value).is_some() {
      return Err("Duplicate or nonfinite OPT layer input".into());
    }
  }
  if rows.is_empty() {
    return Err("Trace lacks the specified OPT layer boundary".into());
  }
  Ok(rows)
}

fn layers(c: Config, first: usize, n: usize, steps: usize) -> Result<Vec<usize>> {
  if !(2..=c.capacity).contains(&steps)
    || !(1..=4).contains(&n)
    || first.checked_add(n).is_none_or(|end| end > c.layers)
  {
    return Err("Expected 1..4 contiguous OPT layers and 2..capacity steps".into());
  }
  Ok((first..first + n).collect())
}

fn sequences(n: usize) -> [(&'static str, usize); 4] {
  [
    ("zero", n),
    ("reset", n.min(8)),
    ("final", n.min(32)),
    ("fresh", n.min(8)),
  ]
}

fn capture(sequence: &str, step: usize, count: usize) -> bool {
  step + 1 == count || (sequence != "final" && matches!(step, 0 | 1 | 3 | 7 | 31 | 255 | 511))
}

fn shape(c: Config, field: &str) -> Vec<usize> {
  match field {
    "keys" | "values" => vec![1, c.heads, c.capacity, c.head_dim()],
    "query" | "key" | "value" => vec![1, c.heads, 1, c.head_dim()],
    "probabilities" => vec![1, c.heads, 1, c.capacity],
    "fc1" | "activation" => vec![1, 1, c.intermediate],
    _ => vec![1, 1, c.hidden],
  }
}

fn pad(values: &[f32], active: usize, width: usize) -> Vec<f32> {
  let mut data = Vec::new();
  for row in values.chunks_exact(active) {
    data.extend_from_slice(row);
    data.resize(data.len() + width - active, 0.);
  }
  data
}

impl PrepareComponents {
  pub fn run(&self) -> Result<Value> {
    if self.mode != "decoder" {
      if self.reference.is_some()
        || self.prompt != 0
        || self.first_layer != 0
        || (self.mode != "teacher"
          && (self.tokens.is_some() || self.layers.is_some() || self.steps.is_some()))
        || (self.mode == "selection" && (self.deployment.is_some() || self.capacity.is_some()))
      {
        return Err("Unexpected options for this OPT component mode".into());
      }
      if let Some(parent) = self.output.parent() {
        fs::create_dir_all(parent)?;
      }
      return publish(&self.output, |dir| {
        if self.mode == "selection" {
          return super::generation::selection(dir);
        }
        let deployment = self.deployment.as_deref().ok_or("Missing OPT deployment")?;
        let capacity = self.capacity.unwrap_or(512);
        if self.mode == "io" {
          return super::generation::io(dir, deployment, capacity);
        }
        super::generation::teacher(
          dir,
          deployment,
          capacity,
          self.layers.unwrap_or(24),
          self.steps.unwrap_or(8),
          self.tokens.as_deref(),
        )
      });
    }
    if self.tokens.is_some() {
      return Err("Explicit tokens require --mode teacher".into());
    }
    let deployment = self.deployment.as_deref().ok_or("Missing OPT deployment")?;
    let reference = self.reference.as_deref().ok_or("Missing OPT reference")?;
    let steps = self.steps.unwrap_or(8);
    let manifest = verify_export(deployment)?;
    let model = model_config(self.capacity.unwrap_or(512))?;
    let config = model.decoder;
    let selected = layers(config, self.first_layer, self.layers.unwrap_or(1), steps)?;
    let report = read_json(&reference.join("reference.json"))?;
    let trace = reference.join("trace");
    let index = read_json(&trace.join("manifest.json"))?;
    if report["status"] != "passed"
      || [&index, &report]
        .iter()
        .any(|v| v["pack_id"] != manifest["pack_id"] || v["schema_version"] != MODEL_SCHEMA)
    {
      return Err("Expected a matching, successful OPT CPU reference".into());
    }
    let inputs = inputs(&trace, &index, self.first_layer, self.prompt, config.hidden)?;
    let names: Vec<_> = inputs.keys().copied().collect();
    let rows: Vec<_> = inputs.values().collect();
    let cpu = Cpu::slice(deployment, &manifest, model, &selected)?;
    let weights = weight_sizes(&manifest)?;
    let mut weight_bytes = 0;
    for &i in &selected {
      weight_bytes += config
        .layer_shapes(i)?
        .keys()
        .map(|key| weights[key])
        .sum::<usize>();
    }
    if let Some(parent) = self.output.parent() {
      fs::create_dir_all(parent)?;
    }
    publish(&self.output, |dir| {
      write_json(
        &dir.join("components.json"),
        &json!({"schema_version":MODEL_SCHEMA,
        "decoder":config}),
      )?;
      let ids = selected
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(" ");
      fs::write(dir.join("layers.txt"), format!("{ids}\n"))?;
      for i in 0..steps {
        fs::write(
          dir.join(format!("input.{i}.bin")),
          bytes(rows[i % rows.len()])?,
        )?;
      }
      let mut alignment = json!({});
      let mut observations = Vec::new();
      for (sequence, count) in sequences(steps) {
        let mut state = cpu.session();
        for i in 0..count {
          let values = cpu.trace_slice(&mut state, rows[i % rows.len()], &selected)?;
          if !capture(sequence, i, count) {
            continue;
          }
          let mut outputs = json!({});
          for &layer in &selected {
            for field in OUTPUTS {
              let key = format!("layer.{layer}.{field}");
              let data = match field {
                "keys" | "values" => pad(
                  &state.cache(layer, field == "values"),
                  (i + 1) * config.head_dim(),
                  config.capacity * config.head_dim(),
                ),
                "probabilities" => pad(&values[&key], i + 1, config.capacity),
                "query" => values[&format!("layer.{layer}.scaled_query")].clone(),
                "key" => values[&format!("layer.{layer}.k")].clone(),
                "value" => values[&format!("layer.{layer}.v")].clone(),
                _ => values[&key].clone(),
              };
              let dims = shape(config, field);
              if data.len() != dims.iter().product::<usize>() {
                return Err(format!("Incorrect OPT trace dimensions for {key}").into());
              }
              fs::write(dir.join(format!("{sequence}.{key}.{i}.bin")), bytes(&data)?)?;
              outputs[&key] = json!({"dtype":"F16","shape":dims,"bytes":2*data.len()});
              if field == "output" && sequence == "zero" && i < names.len() {
                let name = format!("prompt.{}.token.{}.{key}", self.prompt, names[i]);
                let reference = read(&trace.join(format!("{name}.bin")), config.hidden)?;
                let result = compare(&data, &reference, 0.02, 0.01)?;
                if result["pass"] != true {
                  return Err(format!("OPT decoder slice differs from CPU trace {name}").into());
                }
                alignment[name] = result;
              }
            }
          }
          observations.push(json!({"sequence":sequence,"index":i,"length":i+1,"outputs":outputs}));
        }
      }
      let mut summary = json!({"schema_version":MODEL_SCHEMA,"pack_id":manifest["pack_id"],
        "mode":"decoder","steps":steps,"layers":selected,"config":config,"prompt":self.prompt,
        "weight_bytes":weight_bytes,"state_bytes":selected.len()*config.capacity*config.hidden*4,
        "input_token_indices":names,"input_policy":"cycle captured OPT layer inputs",
        "hardware_execution_proven":false});
      let result = summary.clone();
      summary["observations"] = json!(observations);
      summary["trace_alignment"] = alignment;
      write_json(&dir.join("reference.json"), &summary)?;
      Ok(result)
    })
  }
}

fn active(values: &[f32], c: Config, length: usize) -> Vec<f32> {
  let width = c.head_dim();
  values
    .chunks_exact(c.capacity * width)
    .flat_map(|row| row[..length * width].iter().copied())
    .collect()
}

fn masked(values: &[f32], capacity: usize, length: usize) -> bool {
  values
    .chunks_exact(capacity)
    .all(|row| row[length..].iter().all(|&p| p == 0.))
}

fn lifecycle(evidence: &Value, execution: &Value, total: usize) -> bool {
  crate::np101::ep::clean_execution(evidence)
    && execution["status"] == "executed"
    && execution["phase"] == "complete"
    && execution["released"] == true
    && execution["steps"] == total
    && execution["sequences"] == 4
}

/// Resolve executable and arguments from the independently prepared reference.
pub(crate) fn component_arguments(
  fixture: &Path,
  deployment: Option<&Path>,
  out: &Path,
) -> Result<(&'static str, Vec<std::ffi::OsString>)> {
  let dir = fixture.canonicalize()?;
  let metadata = read_json(&dir.join("reference.json"))?;
  let mode = metadata["mode"]
    .as_str()
    .ok_or("Missing OPT component mode")?;
  let (weights, manifest) = if mode == "selection" {
    if deployment.is_some() {
      return Err("Selection uses its bundled tied weights".into());
    }
    let weights = dir.join("deployment");
    let manifest = read_json(&weights.join("deployment-manifest.json"))?;
    if manifest["synthetic"] != true {
      return Err("Missing synthetic OPT weights".into());
    }
    (weights, manifest)
  } else {
    let weights = deployment
      .ok_or("Missing OPT component deployment")?
      .canonicalize()?;
    let manifest = verify_export(&weights)?;
    (weights, manifest)
  };
  if metadata["schema_version"] != MODEL_SCHEMA
    || !metadata["pack_id"].as_str().is_some_and(valid_id)
    || metadata["pack_id"] != manifest["pack_id"]
  {
    return Err("OPT component fixture and deployment disagree".into());
  }
  let mut args = vec![
    weights.into_os_string(),
    dir.into_os_string(),
    out.as_os_str().to_owned(),
  ];
  let mut push = |field: &str, maximum: u64| -> Result<()> {
    let value = metadata[field]
      .as_u64()
      .filter(|v| (1..=maximum).contains(v))
      .ok_or_else(|| format!("Invalid OPT component {field}"))?;
    args.push(value.to_string().into());
    Ok(())
  };
  let program = match mode {
    "decoder" => {
      push("steps", 512)?;
      "decoder"
    }
    "teacher" => {
      push("layers", 24)?;
      push("count", 512)?;
      "generation"
    }
    "io" | "selection" => "opt_io",
    _ => return Err("Unknown OPT component mode".into()),
  };
  Ok((program, args))
}

pub(crate) fn evaluate_component(fixture: &Path, actual: &Path) -> Result<Value> {
  let report = EvaluateComponents {
    fixture: fixture.to_owned(),
    actual: actual.to_owned(),
    evidence: actual.join("execution-evidence.json"),
    output: actual.join("result.json"),
  }
  .evaluate()?;
  Ok(json!({"passed":report["passed"],"component":report}))
}

impl EvaluateComponents {
  fn evaluate(&self) -> Result<Value> {
    let metadata = read_json(&self.fixture.join("reference.json"))?;
    if metadata["mode"] != "decoder" {
      return super::generation::evaluate(&self.fixture, &self.actual, &self.evidence, &metadata);
    }
    let c = Config::open(&self.fixture)?;
    let selected: Vec<usize> = serde_json::from_value(metadata["layers"].clone())?;
    let steps: usize = serde_json::from_value(metadata["steps"].clone())?;
    if selected.is_empty()
      || selected != layers(c, selected[0], selected.len(), steps)?
      || metadata["schema_version"] != MODEL_SCHEMA
      || !metadata["pack_id"].as_str().is_some_and(valid_id)
      || metadata["config"] != json!(c)
      || json!(model_config(c.capacity)?.decoder) != json!(c)
    {
      return Err("Invalid OPT decoder fixture geometry or identity".into());
    }
    let mut checks = json!({});
    let mut total = 0;
    for (sequence, count) in sequences(steps) {
      total += count;
      for i in 0..count {
        if !capture(sequence, i, count) {
          continue;
        }
        for &layer in &selected {
          for field in OUTPUTS {
            let key = format!("{sequence}.layer.{layer}.{field}.{i}");
            let cache = matches!(field, "keys" | "values");
            let load = |file: PathBuf| -> Result<Vec<f32>> {
              let values = read(&file, shape(c, field).iter().product())?;
              Ok(if cache {
                active(&values, c, i + 1)
              } else {
                values
              })
            };
            let actual = load(self.actual.join(format!("{key}.bin")))?;
            let expected = load(self.fixture.join(format!("{key}.bin")))?;
            checks[&key] = compare(&actual, &expected, 0.08, 0.02)?;
            if sequence != "zero" {
              let original = load(
                self
                  .actual
                  .join(format!("zero.layer.{layer}.{field}.{i}.bin")),
              )?;
              checks[format!("repeat.{key}")] = compare(&actual, &original, 0., 0.)?;
            }
            if field == "probabilities" {
              checks[format!("mask.{key}")] = json!({"pass":masked(&actual,c.capacity,i+1)});
            }
          }
        }
      }
    }
    let execution = read_json(&self.actual.join("execution.json"))?;
    let evidence = read_json(&self.evidence)?;
    let lifecycle = lifecycle(&evidence, &execution, total)
      && super::evaluate::released(&execution, &execution)
      && execution["schema_version"] == MODEL_SCHEMA
      && execution["pack_id"] == metadata["pack_id"]
      && execution["cache_writes"] == total * selected.len()
      && execution["reads"] == 0
      && execution["uploads"] == total * (1 + selected.len())
      && execution["upload_bytes"] == total * (2 * c.hidden + 4 * selected.len())
      && execution["invalid_input_rejected"] == true
      && execution["empty_output_rejected"] == true
      && execution["const_live_bytes"] == 0
      && execution["nonconst_live_bytes"] == 0;
    checks["lifecycle"] = json!({"pass":lifecycle});
    let passed = checks
      .as_object()
      .unwrap()
      .values()
      .all(|v| v["pass"] == true);
    Ok(
      json!({"schema_version":MODEL_SCHEMA,"status":if passed{"numerical_pass"}else{"failed"},
      "passed":passed,"checks":checks,"execution":execution,"evidence":evidence,
      "hardware_execution_proven":false,"device_residency_verified":false,
      "weight_bytes":metadata["weight_bytes"],"state_bytes":metadata["state_bytes"]}),
    )
  }

  pub fn run(&self) -> Result<Value> {
    let result = self.evaluate()?;
    serde_json::to_writer_pretty(fs::File::create_new(&self.output)?, &result)?;
    if result["passed"] != true {
      return Err(
        format!(
          "OPT decoder validation failed. See {}",
          self.output.display()
        )
        .into(),
      );
    }
    Ok(json!({"status":result["status"],"report":self.output,"hardware_execution_proven":false}))
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  #[test]
  fn capture_order_is_numeric_and_types_are_checked() -> Result<()> {
    let root = tempfile::tempdir()?;
    let mut records = Vec::new();
    for i in [10, 2] {
      let name = format!("prompt.0.token.{i}.layer.23.input");
      let path = format!("{name}.bin");
      fs::write(root.path().join(&path), bytes(&[i as f32; 4])?)?;
      records.push(json!({"name":name,"path":path,"shape":[1,1,4],"dtype":"F16"}));
    }
    let mut trace = json!({"tensors":records});
    let values = inputs(root.path(), &trace, 23, 0, 4)?;
    let cycled: Vec<_> = values.values().cycle().take(3).map(|v| v[0]).collect();
    assert_eq!(cycled, [2., 10., 2.]);
    trace["tensors"][0]["dtype"] = json!("F32");
    assert!(inputs(root.path(), &trace, 23, 0, 4).is_err());
    Ok(())
  }

  #[test]
  fn only_valid_cache_prefix_participates_but_mask_and_repeat_are_strict() -> Result<()> {
    let c = Config {
      hidden: 4,
      heads: 2,
      layers: 1,
      intermediate: 8,
      capacity: 4,
      epsilon: 1e-5,
    };
    let mut values = vec![0.; 16];
    for head in values.chunks_exact_mut(8) {
      head[4..].fill(99.);
    }
    assert_eq!(active(&values, c, 2), vec![0.; 8]);
    values[2] = 99.;
    assert_ne!(active(&values, c, 2), vec![0.; 8]);
    assert!(masked(&[1., 0., 0., 0.], 4, 1));
    assert!(!masked(&[1., 0., 0., 0.001], 4, 1));
    assert_eq!(compare(&[0.999], &[1.], 0., 0.)?["pass"], false);
    let evidence = json!({"returncode":0,"process_group_exited":true,
      "device_recovery_required":false,"timeout":false,"remaining_processes":[]});
    let mut exec = json!({"status":"executed","phase":"complete","released":true,
      "steps":8,"sequences":4});
    assert!(lifecycle(&evidence, &exec, 8));
    exec["released"] = json!(false);
    assert!(!lifecycle(&evidence, &exec, 8));
    exec["released"] = json!(true);
    exec["phase"] = json!("initialize");
    assert!(!lifecycle(&evidence, &exec, 8));
    Ok(())
  }
}
