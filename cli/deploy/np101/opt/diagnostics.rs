//! Compare cached decode with fresh prefixes and retain selected decoder activations.
use super::{
  cpu::{bytes, Cpu, Trace},
  model_config,
  request::tokenizer,
  verify_export,
  weights::source_config,
};
use clap::Args;
use serde_json::{json, Value};
use specferry_inference::{artifacts::write_json, opt_plan::MODEL_SCHEMA, Result};
use std::{fs, path::PathBuf};

#[derive(Debug, Args)]
pub struct Reference {
  #[arg(long)]
  deployment: PathBuf,
  #[arg(long)]
  model: PathBuf,
  #[arg(long)]
  output: PathBuf,
  /// Repeat to replace the three standard CPU prompts.
  #[arg(long)]
  prompt: Vec<String>,
  #[arg(long, default_value_t = 20)]
  max_new_tokens: usize,
}

fn comparison(a: &[f32], b: &[f32]) -> Result<Value> {
  compare(a, b, 0.02, 0.01)
}

pub(super) fn compare(a: &[f32], b: &[f32], atol: f32, rtol: f32) -> Result<Value> {
  if a.len() != b.len() || a.is_empty() {
    return Err("OPT reference tensor length differs".into());
  }
  let mut max = 0.0f32;
  let mut bad = 0;
  let mut error = 0.0f64;
  for (&x, &y) in a.iter().zip(b) {
    if !x.is_finite() || !y.is_finite() {
      return Err("Nonfinite OPT CPU comparison".into());
    }
    let d = (x - y).abs();
    if d > atol + rtol * y.abs() {
      bad += 1;
    }
    max = max.max(d);
    error += f64::from(d);
  }
  Ok(json!({"pass":bad==0,"elements":a.len(),"max_abs_error":max,
    "mean_abs_error":error/a.len() as f64,"outside_tolerance":bad,"atol":atol,"rtol":rtol}))
}

impl Reference {
  pub fn run(&self) -> Result<Value> {
    let manifest = verify_export(&self.deployment)?;
    if source_config(&self.model)? != manifest["config"] {
      return Err("OPT CPU checkpoint differs from the weight pack".into());
    }
    let c = model_config(512)?;
    let tokenizer = tokenizer(&self.model, c)?;
    let prompts = if self.prompt.is_empty() {
      vec![
        "What are we having for dinner?".to_owned(),
        "The capital of France is".to_owned(),
        "Once upon a time,".to_owned(),
      ]
    } else {
      self.prompt.clone()
    };
    if self.max_new_tokens == 0 || prompts.len() > 64 {
      return Err("Expected a positive output limit and at most 64 prompts".into());
    }
    let mut inputs = Vec::new();
    for text in &prompts {
      let input = tokenizer
        .encode(text.as_str(), false)
        .map_err(|e| e.to_string())?;
      let mut ids = vec![c.bos];
      ids.extend_from_slice(input.get_ids());
      if ids.len() + 4 > c.decoder.capacity {
        return Err("Not enough OPT context for four cached/fresh decode checks".into());
      }
      inputs.push(ids);
    }
    if let Some(parent) = self.output.parent() {
      fs::create_dir_all(parent)?;
    }
    fs::create_dir(&self.output)?;
    let trace_dir = self.output.join("trace");
    fs::create_dir(&trace_dir)?;
    let cpu = Cpu::open(&self.deployment, &manifest, c)?;
    let mut checks = json!({});
    let mut generations = Vec::new();
    let mut records = Vec::new();
    for (i, (text, ids)) in prompts.iter().zip(&inputs).enumerate() {
      let mut cached = cpu.session();
      let mut logits = Vec::new();
      for (step, id) in ids.iter().enumerate() {
        let mut trace = Trace::new();
        cpu.forward(&mut cached, &[*id], false, Some(&mut trace))?;
        logits.extend_from_slice(&cached.logits);
        for (name, array) in trace {
          let part = format!("prompt.{i}.token.{step}.{name}");
          let path = format!("{part}.bin");
          fs::write(trace_dir.join(&path), bytes(&array)?)?;
          records.push(json!({"name":part,"path":path,"dtype":"F16","shape":[1,1,array.len()]}));
        }
      }
      let mut full = cpu.session();
      cpu.forward(&mut full, ids, true, None)?;
      checks[format!("prompt.{i}.logits")] = comparison(&logits, &full.logits)?;
      for layer in 0..c.decoder.layers {
        for (value, name) in [(false, "keys"), (true, "values")] {
          checks[format!("prompt.{i}.layer.{layer}.{name}")] =
            comparison(&cached.cache(layer, value), &full.cache(layer, value))?;
        }
      }
      let (_, output) = cpu.generate(ids, self.max_new_tokens)?;
      let mut sequence = ids.clone();
      for (j, &token) in output.iter().take(4).enumerate() {
        sequence.push(token);
        cpu.forward(&mut full, &[token], false, None)?;
        let mut fresh = cpu.session();
        cpu.forward(&mut fresh, &sequence, false, None)?;
        checks[format!("prompt.{i}.decode.{j}")] = comparison(&full.logits, &fresh.logits)?;
      }
      let result = tokenizer.decode(&output, true).map_err(|e| e.to_string())?;
      if result.trim().is_empty() || result.contains('\u{fffd}') {
        return Err("OPT CPU generation produced empty or invalid text".into());
      }
      generations.push(json!({"prompt":text,"input_ids":ids,"output_ids":output,"text":result}));
    }
    let passed = checks
      .as_object()
      .unwrap()
      .values()
      .all(|c| c["pass"] == true);
    let status = if passed { "passed" } else { "failed" };
    let summary = json!({"schema_version":MODEL_SCHEMA,"pack_id":manifest["pack_id"],
      "status":status,"checks":checks.as_object().unwrap().len(),"generations":generations,
      "device":"host-cpu","reference":"specferry-opt-fp16","embedding_head_share_storage":true,
      "hardware_execution_proven":false,"trace_tensors":records.len(),
      "tolerances":{"cpu":{"atol":0.02,"rtol":0.01},"device":{"atol":0.08,"rtol":0.02}}});
    write_json(
      &trace_dir.join("manifest.json"),
      &json!({"schema_version":MODEL_SCHEMA,
      "pack_id":manifest["pack_id"],"tensors":records}),
    )?;
    write_json(&self.output.join("inventory.json"), &manifest)?;
    let mut report = summary.clone();
    report["checks"] = checks;
    let report_path = self.output.join("reference.json");
    write_json(&report_path, &report)?;
    if !passed {
      return Err(format!("OPT CPU comparison failed. See {}", report_path.display()).into());
    }
    Ok(summary)
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  #[test]
  fn tolerance_and_finite_checks() -> Result<()> {
    assert_eq!(comparison(&[0.01, 0.5], &[0., 0.49])?["pass"], true);
    assert_eq!(comparison(&[0.03], &[0.])?["pass"], false);
    assert!(comparison(&[f32::NAN], &[0.]).is_err());
    assert!(comparison(&[0.], &[]).is_err());
    Ok(())
  }
}
