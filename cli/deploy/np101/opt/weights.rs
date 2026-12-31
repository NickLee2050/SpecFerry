use super::archive;
use crate::deploy::{publish, weights};
use clap::Args;
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::{read_json, write_json},
  opt_plan::{Config, ModelConfig, MODEL_SCHEMA, OPT_CONSTANT_LIMIT},
  Result,
};
use std::{
  collections::BTreeMap,
  fs,
  path::{Path, PathBuf},
};

pub const MODEL_ID: &str = "facebook/opt-350m";
pub const REVISION: &str = "08ab08cc4b72ff5593870b5d527cf4230323703c";

#[derive(Debug, Args)]
pub struct ExportWeights {
  /// Local facebook/opt-350m checkpoint directory.
  #[arg(long)]
  pub model: PathBuf,
  /// New directory for the binary, index, manifest and budget.
  #[arg(long, required_unless_present = "inspect", conflicts_with = "inspect")]
  pub output: Option<PathBuf>,
  #[arg(long, default_value_t = 512)]
  pub capacity: usize,
  /// Check local source metadata without reading tensor payloads or publishing a pack.
  #[arg(long)]
  pub inspect: bool,
}

#[derive(Debug, Args)]
pub struct VerifyWeights {
  #[arg(long)]
  pub deployment: PathBuf,
}

pub fn model_config(capacity: usize) -> Result<ModelConfig> {
  let model = ModelConfig {
    schema_version: MODEL_SCHEMA,
    decoder: Config {
      hidden: 1024,
      intermediate: 4096,
      heads: 16,
      layers: 24,
      capacity,
      epsilon: 1e-5,
    },
    embedding: 512,
    vocabulary: 50272,
    positions: 2048,
    position_offset: 2,
    block_rows: 4096,
    bos: 2,
    eos: 2,
    pad: 1,
  };
  model.validate()?;
  Ok(model)
}

pub fn check_config(source: &Value, model: &ModelConfig) -> Result<()> {
  let expected = json!({
    "model_type":"opt","hidden_size":model.decoder.hidden,"ffn_dim":model.decoder.intermediate,
    "num_hidden_layers":model.decoder.layers,"num_attention_heads":model.decoder.heads,
    "word_embed_proj_dim":model.embedding,"vocab_size":model.vocabulary,
    "max_position_embeddings":model.positions,"activation_function":"relu",
    "do_layer_norm_before":false,"torch_dtype":"float16",
    "bos_token_id":model.bos,"eos_token_id":model.eos,"pad_token_id":model.pad,
  });
  for (key, value) in expected.as_object().unwrap() {
    if source[key] != *value {
      return Err(format!("Unexpected OPT-350M checkpoint field {key}").into());
    }
  }
  for key in [
    "enable_bias",
    "layer_norm_elementwise_affine",
    "tie_word_embeddings",
  ] {
    if source.get(key).is_some_and(|v| v != true) {
      return Err(format!("The OPT-350M checkpoint requires {key}").into());
    }
  }
  Ok(())
}

pub fn shapes(model: ModelConfig) -> Result<BTreeMap<String, Vec<u32>>> {
  let mut tensors = model.io_shapes();
  for layer in 0..model.decoder.layers {
    tensors.extend(model.decoder.layer_shapes(layer)?);
  }
  tensors
    .into_iter()
    .map(|(name, axes)| {
      let shape = axes
        .into_iter()
        .rev()
        .map(u32::try_from)
        .collect::<std::result::Result<_, _>>()?;
      Ok((name, shape))
    })
    .collect()
}

pub fn weight_sizes(manifest: &Value) -> Result<BTreeMap<String, usize>> {
  manifest["tensors"]
    .as_array()
    .ok_or("Missing OPT tensors")?
    .iter()
    .map(|entry| {
      let name = entry["name"].as_str().ok_or("Missing OPT name")?;
      let bytes = entry["bytes"].as_u64().ok_or("Missing OPT bytes")?;
      Ok((name.to_owned(), usize::try_from(bytes)?))
    })
    .collect()
}

fn aliases() -> Value {
  json!({"lm_head.weight":"decoder.embed_tokens.weight"})
}

fn verify_metadata(manifest: &Value) -> Result<()> {
  let model = model_config(512)?;
  check_config(&manifest["config"], &model)?;
  if manifest["repo_id"] != MODEL_ID
    || manifest["revision"] != REVISION
    || manifest["aliases"] != aliases()
  {
    return Err("Expected the pinned OPT-350M checkpoint and tied head".into());
  }
  let mut expected = shapes(model)?;
  let mut ranges = Vec::new();
  for t in manifest["tensors"]
    .as_array()
    .ok_or("Missing OPT tensor metadata")?
  {
    let name = t["name"].as_str().ok_or("Missing OPT tensor name")?;
    let shape = expected
      .remove(name)
      .ok_or_else(|| format!("Unexpected OPT tensor {name}"))?;
    let [start, end]: [u64; 2] = serde_json::from_value(t["source_data_offsets"].clone())?;
    if t["source_name"] != name
      || t["source_file"] != archive::SOURCE
      || t["shape"] != json!(shape)
      || t["dtype"] != "F16"
      || t["source_dtype"] != "F16"
      || t["transformed"] != false
      || end.checked_sub(start) != t["bytes"].as_u64()
      || end > archive::CHECKPOINT_BYTES
    {
      return Err(format!("Expected unchanged OPT FP16 weight {name}").into());
    }
    ranges.push((start, end));
  }
  ranges.sort_unstable();
  if !expected.is_empty() || ranges.windows(2).any(|r| r[0].1 > r[1].0) {
    return Err("Missing or overlapping OPT tensors".into());
  }
  Ok(())
}

pub fn verify_export(dir: &Path) -> Result<Value> {
  weights::verify(dir)?;
  let manifest = read_json(&dir.join("deployment-manifest.json"))?;
  verify_metadata(&manifest)?;
  Ok(manifest)
}

pub fn kv_bytes(model: ModelConfig) -> usize {
  let d = model.decoder;
  4 * d.capacity * d.hidden * d.layers
}

fn budget(model: ModelConfig, weights: usize) -> Value {
  let kv = kv_bytes(model);
  let total = weights + kv;
  json!({
    "status":if total>OPT_CONSTANT_LIMIT{"exceeds_pool"}else{"unverified"},
    "context_capacity":model.decoder.capacity,
    "known_bytes":{"text_weights":weights,"kv_cache":kv},"estimated_bytes":{},
    "unknown_components":["sdk_packing_and_copies","activations_graphs_and_workspace"],
    "known_lower_bound_bytes":total,"total_with_estimates_bytes":total,
    "reported_pool_bytes":OPT_CONSTANT_LIMIT,
    "headroom_against_pool_bytes":OPT_CONSTANT_LIMIT as i64 - total as i64,
    "pool_is_free_memory":false,"actual_device_allocation_verified":false,
    "device_residency_verified":false
  })
}

pub fn source_config(root: &Path) -> Result<Value> {
  let lock = root.join("download-lock.json");
  if lock.try_exists()? {
    let source = read_json(&lock)?;
    if source["repo_id"] != MODEL_ID || source["resolved_revision"] != REVISION {
      return Err("Unexpected OPT-350M download origin or revision".into());
    }
  }
  let config = read_json(&root.join("config.json"))?;
  check_config(&config, &model_config(512)?)?;
  Ok(config)
}

impl ExportWeights {
  pub fn run(&self) -> Result<Value> {
    let model = model_config(self.capacity)?;
    let config = source_config(&self.model)?;
    let entries = archive::inventory(&self.model, shapes(model)?)?;
    let bytes = entries
      .iter()
      .map(|e| (e.data_offsets[1] - e.data_offsets[0]) as usize)
      .sum();
    let budget = budget(model, bytes);
    let mut report = json!({"repo_id":MODEL_ID,"revision":REVISION,"tensors":entries.len(),
      "weight_bytes":bytes,"memory_budget":budget});
    if self.inspect {
      report["status"] = json!("inspected");
      report["payloads_read"] = json!(false);
      return Ok(report);
    }
    let output = self.output.as_deref().ok_or("Missing OPT export path")?;
    if let Some(parent) = output.parent() {
      fs::create_dir_all(parent)?;
    }
    publish(output, |stage| {
      let manifest = weights::build_raw(
        stage,
        &self.model,
        &entries,
        model.block_rows.try_into()?,
        json!({"repo_id":MODEL_ID,"revision":REVISION,"config":config,"aliases":aliases(),
          "precision_policy":"Unchanged FP16 storage, no norm folding",
          "memory_budget":budget,"deployment_ready":false}),
      )?;
      verify_metadata(&manifest)?;
      write_json(&stage.join("memory-budget.json"), &budget)?;
      report["status"] = json!("exported");
      report["pack_id"] = manifest["pack_id"].clone();
      report["output"] = json!(output);
      Ok(report)
    })
  }
}

impl VerifyWeights {
  pub fn run(&self) -> Result<Value> {
    let m = verify_export(&self.deployment)?;
    Ok(json!({"status":"verified","deployment":self.deployment,
      "pack_id":m["pack_id"],"tensors":weight_sizes(&m)?.len(),"files":m["files"]}))
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn fp16_pack_preserves_signed_zero_and_subnormals_but_rejects_invalid_ranges() -> Result<()> {
    let source = tempfile::tempdir()?;
    let bytes = [0u16, 0x8000, 1, 0x8001, 0x3c01, 0xbc01]
      .into_iter()
      .flat_map(u16::to_le_bytes)
      .collect::<Vec<_>>();
    let file = source.path().join("pytorch_model.bin");
    std::fs::write(&file, &bytes)?;
    let mut entry = weights::Entry {
      text_name: "decoder.project_in.weight".into(),
      source_name: "project_in.weight".into(),
      file: "pytorch_model.bin".into(),
      dtype: "F16".into(),
      target_dtype: "F16".into(),
      shape: vec![2, 3],
      data_offsets: [0, 12],
    };
    let pack = |entry: &weights::Entry| -> Result<Vec<u8>> {
      let dir = tempfile::tempdir()?;
      let m = weights::build_raw(
        dir.path(),
        source.path(),
        std::slice::from_ref(entry),
        2,
        json!({}),
      )?;
      assert_eq!(m["tensors"][0]["sdk_shape"], json!([3, 2]));
      Ok(std::fs::read(dir.path().join("weights.bin"))?)
    };
    assert_eq!(pack(&entry)?, bytes);
    entry.shape[0] = 3;
    assert!(pack(&entry).is_err());
    entry.shape[0] = 2;
    std::fs::write(
      &file,
      [0x7e00u16; 6]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>(),
    )?;
    assert!(pack(&entry).is_err());
    Ok(())
  }

  #[test]
  fn physical_shapes_and_memory_count_the_tied_matrix_once() -> Result<()> {
    let model = model_config(256)?;
    let tensors = shapes(model)?;
    assert_eq!(tensors.len(), 388);
    assert_eq!(tensors["decoder.layers.0.fc1.weight"], [4096, 1024]);
    assert_eq!(tensors["decoder.project_out.weight"], [512, 1024]);
    assert_eq!(tensors["decoder.embed_tokens.weight"], [50272, 512]);
    assert_eq!(kv_bytes(model), 24 * 1024 * 1024);
    assert!(!tensors.contains_key("lm_head.weight"));
    assert!(model_config(2049).is_err());
    Ok(())
  }
}
