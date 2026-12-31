use crate::common::child;
use crate::deploy::{publish, weights};
use clap::Args;
use serde::Serialize;
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::{read_json, write_json, Dtype, Port},
  qwen_plan::{weight_specs, Components, Mixer, DELTA_LAYERS, LAYERS, VOCABULARY},
  Result,
};
use std::{
  collections::{BTreeMap, BTreeSet},
  fs,
  path::{Path, PathBuf},
};

pub(super) const MODEL_ID: &str = "Qwen/Qwen3.5-0.8B";
pub(super) const REVISION: &str = "2fc06364715b967f1860aea9cf38778875588b17";
const BLOCK_ROWS: u32 = 4096;

#[derive(Debug, Args)]
pub struct ExportWeights {
  /// Local Qwen/Qwen3.5-0.8B checkpoint directory.
  #[arg(long)]
  pub model: PathBuf,
  /// New deployment directory. Nothing is published in inspect mode.
  #[arg(long)]
  pub output: PathBuf,
  /// Check local source metadata without reading the tensor payloads.
  #[arg(long)]
  pub inspect: bool,
  #[command(flatten)]
  pub options: WeightOptions,
}

#[derive(Debug, Args)]
pub struct WeightOptions {
  /// Capacity for planning only. An actual request selects a supported context size.
  #[arg(long, default_value_t = 512)]
  pub capacity: usize,
  /// Reported pool size. This is not a measurement of free memory.
  #[arg(long)]
  pub pool_bytes: Option<u64>,
  /// Explicit planning estimate of SDK copies and packing.
  #[arg(long)]
  pub sdk_overhead_bytes: Option<u64>,
  /// Explicit planning estimate of workspace and activations.
  #[arg(long)]
  pub workspace_bytes: Option<u64>,
  /// Include an extra embedding layout in the estimate. The packed output stays tied.
  #[arg(long)]
  pub estimate_second_layout: bool,
}

fn aliases() -> Value {
  json!({"lm_head.weight":"model.embed_tokens.weight"})
}

pub(super) fn components(config: &Value, capacity: usize) -> Result<Components> {
  let rope = &config["rope_parameters"];
  if config["vocab_size"] != VOCABULARY
    || config["num_hidden_layers"] != LAYERS
    || config["linear_num_key_heads"] != config["linear_num_value_heads"]
    || config["tie_word_embeddings"] != true
    || config["attn_output_gate"] != true
    || config["hidden_act"] != "silu"
    || config["attention_bias"] != false
    || rope["rope_type"] != "default"
    || rope["partial_rotary_factor"] != 0.25
  {
    return Err("Unexpected Qwen3.5 text configuration".into());
  }
  let dim = |key: &str| -> Result<usize> {
    Ok(
      config[key]
        .as_u64()
        .ok_or_else(|| format!("Missing dimension {key}"))?
        .try_into()?,
    )
  };
  let head_dim = dim("head_dim")?;
  let c = Components {
    hidden: dim("hidden_size")?,
    intermediate: dim("intermediate_size")?,
    query_heads: dim("num_attention_heads")?,
    kv_heads: dim("num_key_value_heads")?,
    head_dim,
    capacity,
    rotary_dim: head_dim / 4,
    rope_theta: serde_json::from_value(rope["rope_theta"].clone())?,
    epsilon: serde_json::from_value(config["rms_norm_eps"].clone())?,
    delta_heads: dim("linear_num_value_heads")?,
    key_dim: dim("linear_key_head_dim")?,
    value_dim: dim("linear_value_head_dim")?,
    convolution_width: dim("linear_conv_kernel_dim")?,
    layer_types: config["layer_types"]
      .as_array()
      .ok_or("Missing layer types")?
      .iter()
      .map(|kind| match kind.as_str() {
        Some("linear_attention") => Ok(Mixer::Delta),
        Some("full_attention") => Ok(Mixer::Attention),
        _ => Err("Unknown mixer in checkpoint"),
      })
      .collect::<std::result::Result<_, _>>()?,
  };
  c.validate_model()?;
  Ok(c)
}

pub(super) fn checkpoint(root: &Path) -> Result<Value> {
  let root = root.canonicalize()?;
  let manifest = read_json(&child(&root, "download-manifest.json")?)?;
  if manifest["repo_id"] != MODEL_ID
    || manifest["resolved_revision"] != REVISION
    || manifest["status"] != "complete"
  {
    return Err("Expected a complete Qwen3.5-0.8B checkpoint at the pinned revision".into());
  }
  let mut paths = BTreeSet::new();
  for file in manifest["files"]
    .as_array()
    .ok_or("Missing checkpoint files")?
  {
    let path = file["path"].as_str().ok_or("Missing checkpoint filename")?;
    if path.contains(['\\', '\0'])
      || path.split('/').any(|s| matches!(s, "" | "." | ".."))
      || !paths.insert(path)
      || file["size"] != fs::metadata(child(&root, path)?)?.len()
    {
      return Err(format!("Invalid checkpoint file {path}").into());
    }
  }
  for required in [
    "config.json",
    "model.safetensors.index.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
  ] {
    if !paths.contains(required) {
      return Err(format!("Unlisted checkpoint file {required}").into());
    }
  }
  if root.join("generation_config.json").try_exists()? && !paths.contains("generation_config.json")
  {
    return Err("Generation configuration is not in the source manifest".into());
  }
  let index = read_json(&root.join("model.safetensors.index.json"))?;
  let map = index["weight_map"]
    .as_object()
    .ok_or("Expected a weight map")?;
  if map.is_empty()
    || map
      .values()
      .any(|name| !name.as_str().is_some_and(|s| paths.contains(s)))
  {
    return Err("Weight index refers to an unlisted shard".into());
  }
  Ok(read_json(&root.join("config.json"))?["text_config"].take())
}

fn precision(port: &Port) -> Result<(&'static str, &'static str)> {
  match port.dtype {
    Dtype::F16 => Ok(("BF16", "F16")),
    Dtype::F32 => Ok(("F32", "F32")),
    _ => Err("Unexpected Qwen weight precision".into()),
  }
}

fn specs(c: &Components) -> Result<BTreeMap<String, Port>> {
  Ok(
    weight_specs(c)?
      .into_iter()
      .map(|port| (port.name.clone(), port))
      .collect(),
  )
}

fn verify_metadata(m: &Value) -> Result<()> {
  if m["repo_id"] != MODEL_ID || m["revision"] != REVISION || m["aliases"] != aliases() {
    return Err("Qwen deployment has a different revision or tied head".into());
  }
  let mut expected = specs(&components(&m["text_config"], 512)?)?;
  for row in m["tensors"]
    .as_array()
    .ok_or("Missing Qwen tensor inventory")?
  {
    let name = row["name"].as_str().ok_or("Missing Qwen weight name")?;
    let port = expected
      .remove(name)
      .ok_or_else(|| format!("Unexpected Qwen weight {name}"))?;
    let (original, target) = precision(&port)?;
    let source = name.replacen("model.", "model.language_model.", 1);
    if row["sdk_shape"] != json!(port.shape)
      || row["source_dtype"] != original
      || row["dtype"] != target
      || row["source_name"] != source
    {
      return Err(format!("Invalid Qwen weight shape or precision for {name}").into());
    }
  }
  if !expected.is_empty() {
    return Err("Incomplete Qwen tensor inventory".into());
  }
  Ok(())
}

pub fn verify(deployment: &Path) -> Result<Value> {
  weights::verify(deployment)?;
  let m = read_json(&deployment.join("deployment-manifest.json"))?;
  verify_metadata(&m)?;
  Ok(m)
}

pub(super) fn sizes(m: &Value) -> Result<BTreeMap<String, usize>> {
  m["tensors"]
    .as_array()
    .ok_or("Missing Qwen tensor list")?
    .iter()
    .map(|t| {
      let name = t["name"]
        .as_str()
        .ok_or("Missing Qwen tensor name")?
        .to_owned();
      let bytes = t["bytes"]
        .as_u64()
        .ok_or("Missing Qwen tensor size")?
        .try_into()?;
      Ok((name, bytes))
    })
    .collect()
}

#[derive(Default, Serialize)]
struct Group {
  tensors: usize,
  parameters: u64,
  bytes: u64,
}

fn inventory(root: &Path, c: &Components) -> Result<(Vec<weights::Entry>, Value, u64)> {
  let mut expected = specs(c)?;
  let mut entries = vec![];
  let mut groups: BTreeMap<&str, Group> = BTreeMap::new();
  let mut total = 0u64;
  for mut entry in weights::inventory(root)? {
    let name = &entry.source_name;
    let kind = if let Some(suffix) = name.strip_prefix("model.language_model.") {
      entry.text_name = format!("model.{suffix}");
      let port = expected
        .remove(&entry.text_name)
        .ok_or_else(|| format!("Unexpected Qwen source {name}"))?;
      let (original, target) = precision(&port)?;
      if entry.dtype != original || !entry.shape.iter().rev().map(|d| *d as usize).eq(port.shape) {
        return Err(format!("Unexpected Qwen shape or precision for {name}").into());
      }
      entry.target_dtype = target.into();
      "text"
    } else if name.starts_with("model.visual.") {
      "vision"
    } else if name.starts_with("mtp.") {
      "mtp"
    } else {
      return Err(format!("Unclassified Qwen source {name}").into());
    };
    let group = groups.entry(kind).or_default();
    group.tensors += 1;
    let count = entry
      .shape
      .iter()
      .try_fold(1u64, |n, &d| n.checked_mul(u64::from(d)))
      .ok_or("Qwen parameter count overflow")?;
    group.parameters = group
      .parameters
      .checked_add(count)
      .ok_or("Group parameter count overflow")?;
    let [start, stop] = entry.data_offsets;
    let bytes = stop.checked_sub(start).ok_or("Invalid weight range")?;
    total = total.checked_add(bytes).ok_or("Checkpoint size overflow")?;
    group.bytes += bytes;
    if kind == "text" {
      entries.push(entry);
    }
  }
  let index = read_json(&root.join("model.safetensors.index.json"))?;
  if !expected.is_empty() || index["metadata"]["total_size"] != total {
    return Err("Missing text weights or incorrect checkpoint size".into());
  }
  entries.sort_unstable_by(|a, b| a.text_name.cmp(&b.text_name));
  Ok((entries, json!(groups), groups["text"].bytes))
}

fn budget(c: &Components, weights: u64, opts: &WeightOptions) -> Result<Value> {
  let capacity = c.capacity;
  let channels = c.delta_heads * (2 * c.key_dim + c.value_dim);
  let rows = VOCABULARY.div_ceil(BLOCK_ROWS);
  let known = json!({
    "text_weights":weights,
    "recurrent_state_double_buffer":2*DELTA_LAYERS*c.delta_heads*c.key_dim*c.value_dim*4,
    "conv_state_double_buffer":2*DELTA_LAYERS*channels*c.convolution_width*2,
    "compact_kv_cache":(LAYERS-DELTA_LAYERS)*capacity*2*c.kv_heads*c.head_dim*2,
    "rope_cos_sin_fp32":2*capacity*c.rotary_dim*4,
    "position_ids_int32":capacity*4,"attention_mask_fp32":capacity*4,
    "head_block_logits_fp16":BLOCK_ROWS*2,"head_block_winners":rows*8,
    "optional_second_embedding_layout":if opts.estimate_second_layout{
      c.hidden*VOCABULARY as usize*2
    }else{0}
  });
  let lower: u64 = known
    .as_object()
    .unwrap()
    .values()
    .map(|v| v.as_u64().unwrap())
    .sum();
  let mut total = lower;
  let mut estimates = json!({});
  let mut unknown = vec![];
  for (key, amount) in [
    ("sdk_packing_and_copies", opts.sdk_overhead_bytes),
    ("activations_graphs_and_workspace", opts.workspace_bytes),
  ] {
    if let Some(n) = amount {
      total = total.checked_add(n).ok_or("Budget overflow")?;
      estimates[key] = json!(n);
    } else {
      unknown.push(key);
    }
  }
  let over = opts.pool_bytes.is_some_and(|n| n < total);
  let headroom = opts
    .pool_bytes
    .map(|n| i64::try_from(i128::from(n) - i128::from(total)))
    .transpose()?;
  Ok(json!({
    "status":if over{"exceeds_pool"}else{"unverified"},
    "context_capacity":capacity,"known_bytes":known,"estimated_bytes":estimates,
    "unknown_components":unknown,"known_lower_bound_bytes":lower,
    "total_with_estimates_bytes":total,"reported_pool_bytes":opts.pool_bytes,
    "headroom_against_pool_bytes":headroom,
    "pool_is_free_memory":false,"actual_device_allocation_verified":false,
    "device_residency_verified":false
  }))
}

impl ExportWeights {
  pub fn run(&self) -> Result<Value> {
    let text = checkpoint(&self.model)?;
    let c = components(&text, self.options.capacity)?;
    let (entries, groups, bytes) = inventory(&self.model, &c)?;
    let memory = budget(&c, bytes, &self.options)?;
    let mut report = json!({"repo_id":MODEL_ID,"revision":REVISION,"tensors":entries.len(),
      "weight_bytes":bytes,"memory_budget":memory,"source_groups":groups});
    if self.inspect {
      report["status"] = json!("inspected");
      report["payloads_read"] = json!(false);
      return Ok(report);
    }
    if let Some(parent) = self.output.parent() {
      fs::create_dir_all(parent)?;
    }
    publish(&self.output, |dir| {
      let metadata = json!({"repo_id":MODEL_ID,"revision":REVISION,"text_config":text,
        "source_groups":groups,"aliases":aliases(),"memory_budget":memory,
        "precision_policy":"BF16 to FP16, native FP32 retained, no norm folding",
        "deployment_ready":false});
      let m = weights::build(dir, &self.model, &entries, BLOCK_ROWS, metadata)?;
      verify_metadata(&m)?;
      write_json(&dir.join("memory-budget.json"), &memory)?;
      report["status"] = json!("exported");
      report["pack_id"] = m["pack_id"].clone();
      report["output"] = json!(self.output);
      Ok(report)
    })
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn unknown_and_duplicate_allocations_are_distinct_from_verified_capacity() -> Result<()> {
    let c = components(&super::super::tests::config(), 512)?;
    let mut opts = WeightOptions {
      capacity: 512,
      pool_bytes: Some(2_008_023_040),
      sdk_overhead_bytes: None,
      workspace_bytes: None,
      estimate_second_layout: false,
    };
    let bytes = 1_504_791_232;
    let single = budget(&c, bytes, &opts)?;
    assert_eq!(single["status"], "unverified");
    assert_eq!(single["actual_device_allocation_verified"], false);
    assert_eq!(single["unknown_components"].as_array().unwrap().len(), 2);
    assert_eq!(single["known_bytes"]["compact_kv_cache"], 6 << 20);
    assert_eq!(
      single["known_bytes"]["recurrent_state_double_buffer"],
      36 << 20
    );
    opts.estimate_second_layout = true;
    let duplicated = budget(&c, bytes, &opts)?;
    assert_eq!(duplicated["status"], "exceeds_pool");
    assert_eq!(
      duplicated["known_bytes"]["optional_second_embedding_layout"],
      248320 * 1024 * 2
    );
    opts.estimate_second_layout = false;
    opts.sdk_overhead_bytes = Some(1 << 30);
    opts.workspace_bytes = Some(64 << 20);
    assert_eq!(budget(&c, bytes, &opts)?["status"], "exceeds_pool");
    Ok(())
  }

  #[test]
  fn exact_inventory_requires_every_name_and_native_precision() -> Result<()> {
    let config = super::super::tests::config();
    let ports = weight_specs(&components(&config, 128)?)?;
    assert_eq!(ports.len(), 320);
    let mut metadata = json!({"repo_id":MODEL_ID,"revision":REVISION,
      "text_config":config,"aliases":aliases()});
    let mut tensors = Vec::new();
    for p in ports {
      let (source, target) = precision(&p)?;
      tensors.push(json!({"name":p.name,"source_dtype":source,"dtype":target,
        "source_name":p.name.replacen("model.","model.language_model.",1),"sdk_shape":p.shape}));
    }
    metadata["tensors"] = json!(tensors);
    verify_metadata(&metadata)?;
    let changed = tensors.iter().position(|r| r["dtype"] == "F32").unwrap();
    for (key, value) in [
      ("name", json!("renamed")),
      ("source_dtype", json!("BF16")),
      ("sdk_shape", json!([1])),
    ] {
      metadata["tensors"][changed][key] = value;
      assert!(verify_metadata(&metadata).is_err(), "{key}");
      metadata["tensors"][changed][key] = tensors[changed][key].clone();
    }
    metadata["tensors"].as_array_mut().unwrap().pop();
    assert!(verify_metadata(&metadata).is_err());
    Ok(())
  }
}
