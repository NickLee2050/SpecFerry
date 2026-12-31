//! Render one non-thinking text turn using the checkpoint's local template and tokenizer.
use super::weights::{checkpoint, components, verify, MODEL_ID, REVISION};
use crate::deploy::{np101::generation_defaults, publish};
use clap::Args;
use minijinja::{context, Environment, Error, ErrorKind};
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::{read_json, write_json},
  qwen_plan::{Options, Request, VOCABULARY},
  Result,
};
use std::{
  fs,
  path::{Path, PathBuf},
};
use tokenizers::Tokenizer;

#[derive(Debug, Args)]
pub struct Prepare {
  /// Local checkpoint including tokenizer and the chat template.
  #[arg(long)]
  pub model: PathBuf,
  #[arg(long)]
  pub deployment: PathBuf,
  #[arg(long)]
  pub output: PathBuf,
  #[command(flatten)]
  pub options: RequestOptions,
}

#[derive(Debug, Args)]
pub struct RequestOptions {
  /// One user turn. Generation always starts in non-thinking mode.
  #[arg(long)]
  pub prompt: String,
  #[arg(long, default_value_t = 128)]
  pub capacity: usize,
  #[arg(long, default_value_t = 16)]
  pub max_new_tokens: usize,
  #[arg(long, default_value_t = 1)]
  pub repeats: usize,
  #[arg(long,default_value="soc",value_parser=["soc","ep"])]
  pub target: String,
  /// SoC preparation options or EP execution options as a JSON object.
  #[arg(long)]
  pub options: Option<PathBuf>,
  /// Produce independent CPU tokens, hidden state, recurrent state and KV snapshots.
  #[arg(long)]
  pub reference: bool,
}

fn render(root: &Path, prompt: &str) -> Result<String> {
  let source = fs::read_to_string(root.join("chat_template.jinja"))?;
  let mut env = Environment::new();
  env.set_trim_blocks(true);
  env.set_lstrip_blocks(true);
  env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
  env.add_function(
    "raise_exception",
    |message: String| -> std::result::Result<String, Error> {
      Err(Error::new(ErrorKind::InvalidOperation, message))
    },
  );
  let messages = json!([{"role":"user","content":prompt}]);
  let rendered = env.render_str(
    &source,
    context!(
      messages=>messages,add_generation_prompt=>true,enable_thinking=>false
    ),
  )?;
  if !rendered.ends_with("<think>\n\n</think>\n\n") {
    return Err("Qwen chat template does not close non-thinking mode".into());
  }
  Ok(rendered)
}

pub(super) fn encode(root: &Path, prompt: &str) -> Result<(String, Vec<u32>)> {
  let rendered = render(root, prompt)?;
  let tokenizer = Tokenizer::from_file(root.join("tokenizer.json")).map_err(|e| e.to_string())?;
  if tokenizer.get_truncation().is_some()
    || tokenizer.get_padding().is_some()
    || tokenizer.get_vocab_size(true) > VOCABULARY as usize
  {
    return Err("Unexpected Qwen tokenizer padding, truncation or vocabulary".into());
  }
  let encoding = tokenizer
    .encode(rendered.as_str(), false)
    .map_err(|e| e.to_string())?;
  Ok((rendered, encoding.get_ids().to_vec()))
}

fn resolve(config: &Value, origin: &str, maximum: usize) -> Result<(u32, u32, Value)> {
  let mut effective = generation_defaults();
  let token = |key: &str| -> Result<Option<u32>> {
    let id: Option<u32> = serde_json::from_value(config[key].clone())?;
    if id.is_some_and(|id| id >= VOCABULARY) {
      return Err(format!("Invalid Qwen {key}").into());
    }
    Ok(id)
  };
  let bos = token("bos_token_id")?;
  let eos = token("eos_token_id")?.ok_or("Expected one EOS ID for Qwen greedy generation")?;
  let pad = token("pad_token_id")?;
  for (key, value) in config
    .as_object()
    .ok_or("Malformed Qwen generation settings")?
  {
    if key.starts_with('_')
      || value.is_null()
      || matches!(
        key.as_str(),
        "bos_token_id"
          | "eos_token_id"
          | "pad_token_id"
          | "max_length"
          | "max_new_tokens"
          | "transformers_version"
      )
    {
      continue;
    }
    let default = &effective[key];
    if value != default && !(value.is_number() && value.as_f64() == default.as_f64()) {
      return Err(format!("Unsupported Qwen generation setting {key}").into());
    }
  }
  effective["eos_token_id"] = json!(eos);
  effective["bos_token_id"] = json!(bos);
  effective["pad_token_id"] = json!(pad);
  effective["max_new_tokens"] = json!(maximum);
  let report = json!({"mode":"greedy","origin":origin,"defaults_from":"transformers-5.16.1",
    "effective":effective,"overrides":{"max_new_tokens":maximum},
    "empty_prompt":"empty token sequences are rejected, BOS sentinel is unused"});
  Ok((bos.unwrap_or(0), eos, report))
}

fn selection(root: &Path, text: &Value, maximum: usize) -> Result<(u32, u32, Value)> {
  let path = root.join("generation_config.json");
  if path.try_exists()? {
    return resolve(&read_json(&path)?, "generation_config", maximum);
  }
  let defaults = generation_defaults();
  let mut policy = json!({});
  for (key, value) in text.as_object().ok_or("Missing Qwen text configuration")? {
    if defaults.get(key).is_some()
      || matches!(
        key.as_str(),
        "bos_token_id"
          | "eos_token_id"
          | "pad_token_id"
          | "stop_strings"
          | "forced_eos_token_id"
          | "forced_bos_token_id"
          | "suppress_tokens"
          | "begin_suppress_tokens"
          | "bad_words_ids"
          | "min_new_tokens"
          | "max_time"
          | "penalty_alpha"
          | "min_p"
          | "sequence_bias"
      )
    {
      policy[key] = value.clone();
    }
  }
  resolve(&policy, "pinned_reference_model_defaults", maximum)
}

impl Prepare {
  pub fn run(&self) -> Result<Value> {
    let opts = &self.options;
    let (capacity, maximum, repeats) = (opts.capacity, opts.max_new_tokens, opts.repeats);
    let raw = opts
      .options
      .as_deref()
      .map(read_json)
      .transpose()?
      .unwrap_or_else(|| json!({}));
    let options = if opts.target == "soc" {
      Options::preparation(&raw)?
    } else {
      Options::request(raw, &opts.target, capacity)?
    };
    options.validate(&opts.target, Some(capacity))?;
    if !(1..=64).contains(&maximum) || !(1..=3).contains(&repeats) {
      return Err("Qwen output limit or repeat count exceeds bounds".into());
    }
    let manifest = verify(&self.deployment)?;
    let config = checkpoint(&self.model)?;
    if config != manifest["text_config"] {
      return Err("Qwen checkpoint and deployment configurations differ".into());
    }
    let c = components(&config, capacity)?;
    let (bos, eos, selection) = selection(&self.model, &config, maximum)?;
    let (rendered, tokens) = encode(&self.model, &opts.prompt)?;
    if !(1..=capacity).contains(&tokens.len()) {
      return Err("Qwen prompt length exceeds bounds".into());
    }
    let id = &manifest["pack_id"];
    let mut settings = serde_json::to_value(options)?;
    settings["schema_version"] = json!(2);
    settings["pack_id"] = id.clone();
    let report = json!({"schema_version":2,"repo_id":MODEL_ID,"revision":REVISION,
      "pack_id":id,"target":opts.target,"prompt":opts.prompt,"rendered":rendered,
      "tokens":tokens,"capacity":capacity,"maximum":maximum,"repeats":repeats,
      "options":options,"reference":super::reference::origin(),"selection":selection,
      "hardware_execution_proven":false});
    if let Some(parent) = self.output.parent() {
      fs::create_dir_all(parent)?;
    }
    publish(&self.output, |dir| {
      let row = tokens
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(" ");
      fs::write(dir.join("components.txt"), c.to_text())?;
      fs::write(dir.join("tokens.txt"), format!("{row}\n"))?;
      let policy = format!("{VOCABULARY} {capacity} {bos} {eos} {maximum} {repeats}\n");
      fs::write(dir.join("policy.txt"), policy)?;
      write_json(&dir.join("run-options.json"), &settings)?;
      write_json(&dir.join("request.json"), &report)?;
      let checked = validate_request(dir, &manifest, &opts.target)?;
      if opts.reference {
        super::reference::generate(&self.deployment, dir, &manifest, &checked)?;
      }
      Ok(report)
    })
  }
}

pub(super) fn validate_request(dir: &Path, m: &Value, target: &str) -> Result<Request> {
  let request = Request::read(dir, target)?;
  let c = components(&m["text_config"], request.config.capacity)?;
  if c.to_text() != request.config.to_text() || m["pack_id"] != request.pack_id {
    return Err("Qwen request and weights differ".into());
  }
  validate_metadata(dir, &request, target)?;
  Ok(request)
}

pub(crate) fn validate_metadata(dir: &Path, request: &Request, target: &str) -> Result<()> {
  let report = read_json(&dir.join("request.json"))?;
  let effective = &report["selection"]["effective"];
  let origin = report["selection"]["origin"]
    .as_str()
    .filter(|s| matches!(*s, "generation_config" | "pinned_reference_model_defaults"))
    .ok_or("Unexpected Qwen selection origin")?;
  let (bos, eos, selection) = resolve(effective, origin, request.maximum)?;
  if report["schema_version"] != 2
    || report["reference"] != super::reference::origin()
    || report["target"] != target
    || report["repo_id"] != MODEL_ID
    || report["revision"] != REVISION
    || report["pack_id"] != request.pack_id
    || report["options"] != json!(request.options)
    || report["tokens"] != json!(request.prompt)
    || report["capacity"] != request.config.capacity
    || report["maximum"] != request.maximum
    || report["repeats"] != request.repeats
    || report["selection"] != selection
    || (bos, eos) != (request.bos, request.eos)
  {
    return Err("Qwen request metadata disagrees with the execution files".into());
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;
  #[test]
  fn greedy_defaults_reject_unhandled_filters() {
    let mut cfg = json!({"eos_token_id":248044});
    let (bos, eos, info) = resolve(&cfg, "model", 16).unwrap();
    assert_eq!((bos, eos), (0, 248044));
    assert_eq!(info["effective"]["do_sample"], false);
    for (key, value) in [
      ("eos_token_id", json!([248044, 248046])),
      ("top_k", json!(42)),
      ("do_sample", json!(true)),
      ("forced_bos_token_id", json!(1)),
    ] {
      let original = cfg[key].clone();
      cfg[key] = value;
      assert!(resolve(&cfg, "model", 16).is_err(), "{key}");
      cfg[key] = original;
    }
  }
}

#[test]
fn request_report_and_native_inputs_must_agree() -> Result<()> {
  let tmp = tempfile::tempdir()?;
  let dir = tmp.path();
  let id = "a4abffbb10754b8dbabf7b3881ded0f9";
  let m = json!({"text_config":super::tests::config(),"pack_id":id});
  let c = components(&m["text_config"], 128)?;
  let opts = Options::preparation(&json!({}))?;
  let mut settings = json!(opts);
  settings["schema_version"] = json!(2);
  settings["pack_id"] = json!(id);
  let (_, _, policy) = resolve(&json!({"eos_token_id":248044}), "generation_config", 2)?;
  let report = json!({"schema_version":2,"repo_id":MODEL_ID,"revision":REVISION,
    "target":"soc","pack_id":id,"tokens":[1,2],"options":opts,"capacity":128,
    "maximum":2,"repeats":1,"reference":super::reference::origin(),"selection":policy});
  fs::write(dir.join("components.txt"), c.to_text())?;
  fs::write(dir.join("tokens.txt"), "1 2\n")?;
  fs::write(dir.join("policy.txt"), "248320 128 0 248044 2 1\n")?;
  write_json(&dir.join("run-options.json"), &settings)?;
  let check = |report: &Value| -> Result<Request> {
    write_json(&dir.join("request.json"), report)?;
    validate_request(dir, &m, "soc")
  };
  let req = check(&report)?;
  assert_eq!(req.options.handwritten_ffn_layer, 9);
  assert_eq!(
    req.options.head_backend,
    specferry_inference::qwen_plan::Head::SharedFclSplit
  );
  for field in [
    "handwritten_ffn_layer",
    "state_commit",
    "decoder_layout",
    "ffn_batch_tokens",
  ] {
    let mut changed = report.clone();
    changed["options"][field] = json!(8);
    assert!(check(&changed).is_err());
  }
  let mut changed = report.clone();
  changed["tokens"] = json!([1, 3]);
  assert!(check(&changed).is_err());
  changed = report.clone();
  changed["selection"]["effective"]["eos_token_id"] = json!([248044, 248046]);
  assert!(check(&changed).is_err());
  let mut outdated = settings.clone();
  outdated["matmul_feed_forward_layer"] = json!(9);
  write_json(&dir.join("run-options.json"), &outdated)?;
  assert!(check(&report).is_err());
  Ok(())
}
