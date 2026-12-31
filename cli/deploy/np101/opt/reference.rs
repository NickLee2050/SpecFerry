//! Independent reference outputs accompanying graph-executor requests.
use super::{
  cpu::{bytes, Cpu},
  model_config,
  request::Prepare,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use specferry_inference::{
  artifacts::{read_json, write_json, Dtype},
  opt_plan::{
    GraphOptions, GraphRequest, HistoryMode, KvTransfer, ModelConfig, Readback, Variant,
    MODEL_SCHEMA,
  },
  Result,
};
use std::{fs, path::Path};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Prediction {
  prompt: Vec<u32>,
  tokens: Vec<u32>,
  prompt_length: usize,
  consumed: usize,
  repeat_of: Option<usize>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Reference {
  schema_version: u32,
  pack_id: String,
  layers: usize,
  heads: usize,
  width: usize,
  capacity: usize,
  vocabulary: usize,
  prefill_block: usize,
  cache_readback: Readback,
  cache_layer_range: [usize; 2],
  pub(super) cache_dtype: Dtype,
  reference_cache_dtype: Dtype,
  logits_dtype: String,
  logits_scope: String,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub(super) present_kv_layer: Option<usize>,
  requests: Vec<Prediction>,
}

fn native_cache(o: &GraphOptions, requested: Option<Dtype>) -> Result<Dtype> {
  let dtype = match o.variant {
    Variant::CompiledFullgraph => requested.ok_or("Expected --cache-dtype for an OPT fullgraph")?,
    Variant::CompiledDecoder => Dtype::F32,
    _ => Dtype::F16,
  };
  if !matches!(dtype, Dtype::F16 | Dtype::F32)
    || requested.is_some_and(|d| d != dtype)
    || (dtype == Dtype::F16
      && o.variant == Variant::CompiledFullgraph
      && o.kv_transfer != KvTransfer::MappedSlot)
  {
    return Err("OPT reference cache dtype differs from the selected executor".into());
  }
  Ok(dtype)
}

impl Reference {
  pub fn new(c: ModelConfig, o: &GraphOptions, dtype: Option<Dtype>) -> Result<Self> {
    let d = c.decoder;
    Ok(Self {
      schema_version: MODEL_SCHEMA,
      pack_id: o.pack_id.clone(),
      layers: d.layers,
      heads: d.heads,
      width: d.head_dim(),
      capacity: d.capacity,
      vocabulary: c.vocabulary,
      prefill_block: o.block,
      cache_readback: o.readback,
      cache_layer_range: [o.cache_first_layer, o.cache_last_layer],
      cache_dtype: native_cache(o, dtype)?,
      reference_cache_dtype: Dtype::F16,
      logits_dtype: "<f2".into(),
      logits_scope: "last_consumed_token".into(),
      present_kv_layer: None,
      requests: Vec::new(),
    })
  }

  fn files(&self, index: usize) -> Vec<(String, usize)> {
    let prefix = format!("expected.{index}");
    let mut files = Vec::new();
    if self.cache_readback == Readback::Logits {
      files.push((format!("{prefix}.logits.bin"), self.vocabulary * 2));
    }
    for layer in self.cache_layers() {
      let n = self.heads * self.requests[index].consumed * self.width * 2;
      for part in ["keys", "values"] {
        files.push((format!("{prefix}.{layer}.{part}.bin"), n));
      }
    }
    files
  }

  fn cache_layers(&self) -> std::ops::Range<usize> {
    if let Some(layer) = self.present_kv_layer {
      layer..layer + 1
    } else if self.cache_readback == Readback::Kv {
      self.cache_layer_range[0] - 1..self.cache_layer_range[1]
    } else {
      0..0
    }
  }

  fn check(&self, c: ModelConfig, o: &GraphOptions, prompts: &[Vec<u32>]) -> Result<()> {
    let d = c.decoder;
    if self.schema_version != MODEL_SCHEMA
      || self.pack_id != o.pack_id
      || self.layers != d.layers
      || self.heads != d.heads
      || self.width != d.head_dim()
      || self.capacity != d.capacity
      || self.vocabulary != c.vocabulary
      || self.prefill_block != o.block
      || self.cache_readback != o.readback
      || self.cache_layer_range != [o.cache_first_layer, o.cache_last_layer]
      || native_cache(o, Some(self.cache_dtype))? != self.cache_dtype
      || self.reference_cache_dtype != Dtype::F16
      || self.logits_dtype != "<f2"
      || self.logits_scope != "last_consumed_token"
      || self
        .present_kv_layer
        .is_some_and(|layer| layer != 23 || !o.model_check(c, prompts))
      || self.requests.len() != prompts.len()
    {
      return Err("Incompatible OPT reference identity, precision or geometry".into());
    }
    for (i, (row, prompt)) in self.requests.iter().zip(prompts).enumerate() {
      if row.prompt != *prompt
        || row.prompt_length != prompt.len()
        || row.tokens.is_empty()
        || row.consumed != prompt.len() + row.tokens.len() - 1
        || row.consumed > self.capacity
        || row.repeat_of != prompts[..i].iter().position(|p| p == prompt)
        || row
          .repeat_of
          .is_some_and(|j| self.requests[j].tokens != row.tokens)
      {
        return Err(format!("Invalid OPT reference request {i}").into());
      }
    }
    Ok(())
  }

  fn check_files(&self, root: &Path, destination: Option<&Path>) -> Result<()> {
    for i in 0..self.requests.len() {
      for (name, expected) in self.files(i) {
        let path = root.join(&name);
        let metadata = path.symlink_metadata()?;
        if !metadata.is_file() || metadata.len() != expected as u64 {
          return Err(format!("Unexpected OPT reference tensor {name}").into());
        }
        if let Some(output) = destination {
          if fs::copy(&path, output.join(&name))? != expected as u64 {
            return Err(format!("Truncated OPT reference tensor {name}").into());
          }
        }
      }
    }
    Ok(())
  }
}

impl Reference {
  pub fn predict(&mut self, cpu: &Cpu, dir: &Path, prompt: &[u32], max: usize) -> Result<Vec<u32>> {
    let i = self.requests.len();
    let repeat = self.requests.iter().position(|p| p.prompt == prompt);
    let tokens = if let Some(j) = repeat {
      self.requests[j].tokens.clone()
    } else {
      cpu.generate(prompt, max)?.1
    };
    let consumed = prompt.len() + tokens.len() - 1;
    self.requests.push(Prediction {
      prompt: prompt.to_vec(),
      tokens: tokens.clone(),
      prompt_length: prompt.len(),
      consumed,
      repeat_of: repeat,
    });
    if let Some(j) = repeat {
      for ((source, len), (destination, _)) in self.files(j).into_iter().zip(self.files(i)) {
        if fs::copy(dir.join(source), dir.join(destination))? != len as u64 {
          return Err("Truncated repeated OPT reference".into());
        }
      }
    } else if self.cache_readback != Readback::None {
      // Recompute the full consumed trajectory from clean state. The returned final
      // prediction has never been fed to the decoder and cannot be in these tensors.
      let mut trajectory = prompt.to_vec();
      trajectory.extend_from_slice(&tokens[..tokens.len() - 1]);
      let mut state = cpu.session();
      cpu.forward(&mut state, &trajectory, false, None)?;
      if state.consumed != consumed {
        return Err("Wrong OPT reference length".into());
      }
      if self.cache_readback == Readback::Logits {
        fs::write(
          dir.join(format!("expected.{i}.logits.bin")),
          bytes(&state.logits)?,
        )?;
      }
      for layer in self.cache_layers() {
        for (value, part) in [(false, "keys"), (true, "values")] {
          let path = dir.join(format!("expected.{i}.{layer}.{part}.bin"));
          fs::write(path, bytes(&state.cache(layer, value))?)?;
        }
      }
    }
    Ok(tokens)
  }
}

pub(super) fn prepare(
  action: &Prepare,
  dir: &Path,
  manifest: &Value,
  model: ModelConfig,
  options: &GraphOptions,
  rows: &[Vec<u32>],
) -> Result<Vec<Vec<u32>>> {
  let reference = if let Some(path) = &action.reference {
    let reference: Reference = serde_json::from_value(read_json(path)?)?;
    reference.check(model, options, rows)?;
    reference.check_files(
      path.parent().ok_or("Invalid OPT reference path")?,
      Some(dir),
    )?;
    reference
  } else if action.cpu_reference || action.expected.is_some() {
    let mut reference = Reference::new(model, options, action.cache_dtype)?;
    if options.model_check(model, rows) && reference.cache_dtype == Dtype::F32 {
      reference.present_kv_layer = Some(23);
    }
    let cpu = Cpu::open(&action.deployment, manifest, model)?;
    for prompt in rows {
      reference.predict(&cpu, dir, prompt, options.max_new_tokens)?;
    }
    reference
  } else {
    return Err("OPT graph requests require --cpu-reference, --reference or --expected".into());
  };
  reference.check(model, options, rows)?;
  write_json(&dir.join("reference.json"), &reference)?;
  Ok(reference.requests.into_iter().map(|r| r.tokens).collect())
}

pub fn validate_soc_request(dir: &Path) -> Result<GraphRequest> {
  let request = validate_request(dir)?;
  let c = request.config;
  let o = &request.options;
  if o.variant != Variant::CompiledFullgraph
    || o.kv_transfer != KvTransfer::MappedSlot
    || o.history_mode != HistoryMode::Reset
    || (o.block == 16 && o.benchmark)
    || serde_json::to_value(c)? != serde_json::to_value(model_config(c.decoder.capacity)?)?
  {
    return Err("SoC OPT requires complete mapped-slot M1 or reset-only M16".into());
  }
  Ok(request)
}

pub fn validate_request(dir: &Path) -> Result<GraphRequest> {
  Ok(checked_reference(dir)?.0)
}

pub(super) fn checked_reference(dir: &Path) -> Result<(GraphRequest, Reference)> {
  let request = GraphRequest::open(dir)?;
  let c = request.config;
  let o = &request.options;
  let mut model = model_config(c.decoder.capacity)?;
  if c.decoder.layers > model.decoder.layers || (o.package.is_some() && c.decoder.layers != 24) {
    return Err("Invalid OPT reference layer count".into());
  }
  model.decoder.layers = c.decoder.layers;
  if serde_json::to_value(c)? != serde_json::to_value(model)? {
    return Err("Unexpected OPT-350M request geometry".into());
  }
  let reference: Reference = serde_json::from_value(read_json(&dir.join("reference.json"))?)?;
  reference.check(c, o, &request.requests)?;
  if !reference
    .requests
    .iter()
    .map(|r| &r.tokens)
    .eq(request.expected.iter())
  {
    return Err("Expected OPT output differs from the independent reference".into());
  }
  reference.check_files(dir, None)?;
  Ok((request, reference))
}

#[cfg(test)]
mod tests {
  use super::*;
  use specferry_inference::opt_plan::PrefillHead;

  #[test]
  fn reference_is_bound_to_pack_prompt_and_pending_token() -> Result<()> {
    let c = model_config(256)?;
    let options = GraphOptions {
      variant: Variant::CompiledFullgraph,
      kv_transfer: KvTransfer::MappedSlot,
      block: 16,
      prefill_head: PrefillHead::LastToken,
      pack_id: "a".repeat(32),
      package: Some("model".into()),
      ..Default::default()
    };
    assert!(Reference::new(c, &options, None).is_err());
    let mut r = Reference::new(c, &options, Some(Dtype::F16))?;
    let prompts = vec![vec![2, 1, 0]];
    r.requests.push(Prediction {
      prompt: prompts[0].clone(),
      prompt_length: 3,
      consumed: 4,
      tokens: vec![4, 2],
      repeat_of: None,
    });
    r.check(c, &options, &prompts)?;
    assert!(r.check(c, &options, &[vec![2, 1, 1]]).is_err());
    r.requests[0].consumed += 1;
    assert!(r.check(c, &options, &prompts).is_err());
    r.requests[0].consumed -= 1;
    r.pack_id = "b".repeat(32);
    assert!(r.check(c, &options, &prompts).is_err());
    Ok(())
  }
}
