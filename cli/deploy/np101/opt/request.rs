use super::weights::{kv_bytes, model_config, source_config, verify_export, weight_sizes};
use crate::deploy::publish;
use clap::Args;
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::{read_json, write_json, Dtype},
  opt_plan::{GraphOptions, ModelConfig, ResidentOptions, MODEL_SCHEMA},
  session::read_requests,
  Result,
};
use std::{
  fs,
  path::{Path, PathBuf},
};
use tokenizers::{models::bpe::BPE, pre_tokenizers::byte_level::ByteLevel, AddedToken, Tokenizer};

#[derive(Debug, Args)]
pub struct Prepare {
  /// Local checkpoint directory containing tokenizer and generation settings.
  #[arg(long)]
  pub model: PathBuf,
  #[arg(long)]
  pub deployment: PathBuf,
  #[arg(long)]
  pub output: PathBuf,
  #[arg(long, default_value_t = 512)]
  pub capacity: usize,
  /// Use a prefix of the 24 layers for diagnostics.
  #[arg(long)]
  pub layers: Option<usize>,
  /// One plain-text request. The checkpoint inserts BOS.
  #[arg(
    long,
    required_unless_present = "requests",
    conflicts_with = "requests"
  )]
  pub prompt: Option<String>,
  /// Use this many tokens of the encoded text, counting BOS.
  #[arg(long, requires = "prompt")]
  pub prompt_tokens: Option<usize>,
  /// Pre-tokenized rows, including all desired special tokens.
  #[arg(long, required_unless_present = "prompt")]
  pub requests: Option<PathBuf>,
  /// Select the graph executor and read its options from JSON.
  #[arg(long)]
  pub graph_options: Option<PathBuf>,
  /// Calculate greedy predictions and requested snapshots independently on the CPU.
  #[arg(long, requires = "graph_options", conflicts_with = "reference")]
  pub cpu_reference: bool,
  /// Native KV precision for a compiled full-model CPU comparison.
  #[arg(long,requires="graph_options",conflicts_with="reference",
    value_parser=super::export::parse_cache)]
  pub cache_dtype: Option<Dtype>,
  /// Import a schema 2 reference and its requested snapshots.
  #[arg(long, requires = "graph_options")]
  pub reference: Option<PathBuf>,
  /// Require exact agreement with these token rows, in addition to the independent reference.
  #[arg(long, requires = "graph_options")]
  pub expected: Option<PathBuf>,
  #[arg(long)]
  pub max_new_tokens: Option<u32>,
  #[arg(long)]
  pub warmups: Option<usize>,
  #[arg(long)]
  pub repeats: Option<usize>,
  /// Explicit unfiltered multinomial sampling on the resident executor.
  #[arg(long, conflicts_with = "graph_options")]
  pub sample: bool,
  #[arg(long, conflicts_with = "graph_options")]
  pub seed: Option<u32>,
}

pub(super) fn tokenizer(root: &Path, model: ModelConfig) -> Result<Tokenizer> {
  let config = read_json(&root.join("tokenizer_config.json"))?;
  let special = read_json(&root.join("special_tokens_map.json"))?;
  if config["add_prefix_space"] != false || config["add_bos_token"] != true {
    return Err("Unexpected OPT byte-level tokenization policy".into());
  }
  for (key, symbol) in [
    ("bos_token", "</s>"),
    ("eos_token", "</s>"),
    ("unk_token", "</s>"),
    ("pad_token", "<pad>"),
  ] {
    for item in [&config[key], &special[key]] {
      if item["content"] != symbol
        || item["normalized"] != true
        || ["lstrip", "rstrip", "single_word"]
          .iter()
          .any(|&f| item[f] != false)
      {
        return Err(format!("Invalid OPT special token {key}").into());
      }
    }
  }
  let path = |name: &str| -> Result<String> {
    Ok(
      root
        .join(name)
        .to_str()
        .ok_or("Expected a UTF-8 tokenizer path")?
        .to_owned(),
    )
  };
  let bpe = BPE::from_file(&path("vocab.json")?, &path("merges.txt")?)
    .unk_token("</s>".to_owned())
    .build()
    .map_err(|e| e.to_string())?;
  let mut tokenizer = Tokenizer::new(bpe);
  let byte = ByteLevel::new(false, true, true);
  tokenizer
    .with_pre_tokenizer(Some(byte))
    .with_decoder(Some(byte));
  for (symbol, id) in [("</s>", model.bos), ("<pad>", model.pad)] {
    if tokenizer.token_to_id(symbol) != Some(id) {
      return Err(format!("Unexpected OPT special ID for {symbol}").into());
    }
  }
  tokenizer
    .add_special_tokens(["</s>", "<pad>"].map(|s| AddedToken::from(s, true).normalized(true)))
    .map_err(|e| e.to_string())?;
  if tokenizer.get_vocab_size(true) > model.vocabulary {
    return Err("OPT tokenizer exceeds the checkpoint vocabulary".into());
  }
  Ok(tokenizer)
}

fn encode(
  root: &Path,
  model: ModelConfig,
  text: &str,
  count: Option<usize>,
) -> Result<(String, Vec<u32>)> {
  let tokenizer = tokenizer(root, model)?;
  let encoded = tokenizer.encode(text, false).map_err(|e| e.to_string())?;
  let mut tokens = vec![model.bos];
  tokens.extend_from_slice(encoded.get_ids());
  let prompt = if let Some(n) = count {
    if n == 0 || n > tokens.len() {
      return Err("Invalid OPT token prefix length".into());
    }
    tokens.truncate(n);
    tokenizer.decode(&tokens, true).map_err(|e| e.to_string())?
  } else {
    text.to_owned()
  };
  if tokens.len() > model.decoder.capacity {
    return Err("OPT prompt exceeds cache capacity".into());
  }
  for token in &tokens {
    model.validate_token(*token)?;
  }
  Ok((prompt, tokens))
}

// The retained checkpoint has no active filters. Resolve missing fields using
// the Transformers 5.16.1 defaults and reject policy changes we cannot execute.
pub(super) fn selection(
  mut config: Value,
  model: ModelConfig,
  sample: bool,
  seed: Option<u32>,
) -> Result<(Option<u32>, Value)> {
  let defaults = crate::deploy::np101::generation_defaults();
  for (k, v) in config
    .as_object()
    .ok_or("Missing OPT generation settings")?
  {
    if k.starts_with('_')
      || v.is_null()
      || matches!(
        k.as_str(),
        "bos_token_id"
          | "eos_token_id"
          | "pad_token_id"
          | "transformers_version"
          | "do_sample"
          | "max_length"
          | "max_new_tokens"
          | "temperature"
          | "top_p"
          | "top_k"
      )
    {
      continue;
    }
    if v != &defaults[k] {
      return Err(format!("Unsupported OPT generation field {k}").into());
    }
  }
  for (key, id) in [
    ("bos_token_id", model.bos),
    ("eos_token_id", model.eos),
    ("pad_token_id", model.pad),
  ] {
    if config[key] != id {
      return Err(format!("Invalid checkpoint generation {key}").into());
    }
  }
  for (key, value) in defaults.as_object().unwrap() {
    if config[key].is_null() {
      config[key] = value.clone();
    }
  }
  if sample {
    config["do_sample"] = json!(true);
    config["temperature"] = json!(1.0);
    config["top_k"] = json!(0);
    config["top_p"] = json!(1.0);
  }
  let enabled = config["do_sample"]
    .as_bool()
    .ok_or("Invalid OPT do_sample")?;
  if enabled
    && (config["temperature"].as_f64() != Some(1.0)
      || config["top_p"].as_f64() != Some(1.0)
      || config["top_k"] != 0)
  {
    return Err("OPT sampling requires temperature=1, top_p=1 and top_k=0".into());
  }
  if !enabled && seed.is_some() {
    return Err("OPT seed requires sampling".into());
  }
  let seed = enabled.then_some(seed.unwrap_or(0));
  let report = json!({"mode":if enabled{"multinomial"}else{"greedy"},
    "origin":if sample{"explicit_sample"}else{"model_default"},
    "defaults_from":"transformers-5.16.1","resolved_config":config,"seed":seed,
    "temperature":enabled.then_some(1.0),"top_k":enabled.then_some(0),
    "top_p":enabled.then_some(1.0)});
  Ok((seed, report))
}

pub(super) fn write_rows(file: &Path, rows: &[Vec<u32>]) -> Result<()> {
  let mut text = String::new();
  for row in rows {
    text.push_str(&row.iter().map(u32::to_string).collect::<Vec<_>>().join(" "));
    text.push('\n');
  }
  fs::write(file, text)?;
  Ok(())
}

impl Prepare {
  fn graph_settings(&self, path: &Path, id: &str, model: &ModelConfig) -> Result<GraphOptions> {
    let mut raw = read_json(path)?;
    if let Some(version) = raw
      .as_object_mut()
      .ok_or("Invalid graph settings")?
      .remove("schema_version")
    {
      if version != MODEL_SCHEMA {
        return Err("Expected graph request schema 2".into());
      }
    }
    let mut options: GraphOptions = serde_json::from_value(raw)?;
    if !options.pack_id.is_empty() && options.pack_id != id {
      return Err("Graph options and deployment have different pack IDs".into());
    }
    options.pack_id = id.to_owned();
    if let Some(n) = self.max_new_tokens {
      options.max_new_tokens = n as usize;
    }
    if let Some(n) = self.warmups {
      options.warmups = n;
    }
    if let Some(n) = self.repeats {
      options.repeats = n;
    }
    options.validate(model)?;
    if options.package.is_some() && model.decoder.layers != 24 {
      return Err("Compiled OPT requires all decoder layers".into());
    }
    Ok(options)
  }

  pub fn run(&self) -> Result<Value> {
    let manifest = verify_export(&self.deployment)?;
    if source_config(&self.model)? != manifest["config"] {
      return Err("OPT checkpoint and deployment configurations differ".into());
    }
    let id = manifest["pack_id"]
      .as_str()
      .ok_or("Missing OPT weight pack ID")?;
    let mut model = model_config(self.capacity)?;
    if let Some(n) = self.layers {
      if !(1..=24).contains(&n) {
        return Err("Expected one to 24 OPT layers".into());
      }
      model.decoder.layers = n;
    }
    let path = self.model.join("generation_config.json");
    let (seed, mut policy) = selection(read_json(&path)?, model, self.sample, self.seed)?;
    policy["source"] = json!(path.canonicalize()?);
    let read = |p: &Path| read_requests(p, model.vocabulary as u32, self.capacity);
    let (prompt, rows) = match (&self.prompt, &self.requests) {
      (Some(text), None) => {
        let (prompt, ids) = encode(&self.model, model, text, self.prompt_tokens)?;
        (Some(prompt), vec![ids])
      }
      (None, Some(path)) => (None, read(path)?),
      _ => return Err("Expected either OPT text or a token file".into()),
    };
    let weights = weight_sizes(&manifest)?;
    let bytes: usize = super::weights::shapes(model)?
      .keys()
      .map(|name| weights[name])
      .sum();
    let mut report = json!({"schema_version":MODEL_SCHEMA,"pack_id":id,"prompt":prompt,
      "tokens":if rows.len()==1{json!(rows[0])}else{json!(rows)},
      "capacity":self.capacity,"layers":model.decoder.layers,"batch_size":1,"selection":policy,
      "attention_policy":"every supplied token is attended; no padded batches",
      "consumed_policy":"last predicted token is returned before it is appended to KV",
      "weight_bytes":bytes,"kv_bytes":kv_bytes(model),"hardware_execution_proven":false});
    if let Some(parent) = self.output.parent() {
      fs::create_dir_all(parent)?;
    }
    publish(&self.output, |dir| {
      write_json(&dir.join("model.json"), &model)?;
      write_json(
        &dir.join("components.json"),
        &json!({"schema_version":MODEL_SCHEMA,"decoder":model.decoder}),
      )?;
      let mut settings = if let Some(path) = &self.graph_options {
        if seed.is_some() {
          return Err("The OPT graph executor requires greedy generation".into());
        }
        let options = self.graph_settings(path, id, &model)?;
        let supplied = self.expected.as_deref().map(read).transpose()?;
        let expected = super::reference::prepare(self, dir, &manifest, model, &options, &rows)?;
        if let Some(supplied) = &supplied {
          if supplied != &expected {
            let index = supplied.iter().zip(&expected).position(|(x, y)| x != y);
            return Err(
              format!("OPT reference differs from expected output at row {index:?}").into(),
            );
          }
        }
        write_rows(&dir.join("requests.txt"), &rows)?;
        write_rows(&dir.join("expected.txt"), &expected)?;
        serde_json::to_value(options)?
      } else {
        if rows.len() != 1 {
          return Err("Resident OPT accepts one request".into());
        }
        write_rows(&dir.join("tokens.txt"), &rows)?;
        serde_json::to_value(ResidentOptions {
          pack_id: id.to_owned(),
          max_new_tokens: self.max_new_tokens.unwrap_or(8),
          warmups: self.warmups.unwrap_or(0),
          repeats: self.repeats.unwrap_or(1),
          seed,
        })?
      };
      settings["schema_version"] = json!(MODEL_SCHEMA);
      write_json(&dir.join("run-options.json"), &settings)?;
      if self.graph_options.is_some() {
        super::validate_request(dir)?;
      } else {
        ResidentOptions::open(dir)?;
      }
      report["run_options"] = settings;
      write_json(&dir.join("request.json"), &report)?;
      Ok(report)
    })
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn pinned_generation_defaults_and_sampling_are_distinct() -> Result<()> {
    let model = model_config(256)?;
    let config = json!({"bos_token_id":2,"eos_token_id":2,"pad_token_id":1});
    assert_eq!(selection(config.clone(), model, false, None)?.0, None);
    assert!(selection(config.clone(), model, false, Some(1)).is_err());
    let (seed, info) = selection(config.clone(), model, true, Some(42))?;
    assert_eq!(seed, Some(42));
    assert_eq!(info["top_k"], 0);
    for (field, value) in [
      ("do_sample", json!(true)),
      ("num_beams", json!(4)),
      ("eos_token_id", json!(1)),
      ("bad_words_ids", json!([[7]])),
    ] {
      let mut changed = config.clone();
      changed[field] = value;
      assert!(selection(changed, model, false, None).is_err());
    }
    Ok(())
  }
}
