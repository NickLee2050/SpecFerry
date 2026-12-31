//! Prepare the fixed three-turn OPT conversation; the EP supervisor owns execution.
use super::{
  cpu::Cpu,
  model_config,
  reference::Reference,
  request::{selection, tokenizer, write_rows},
  verify_export, verify_package,
  weights::source_config,
};
use crate::deploy::{np101::identity::EP_PROFILE, publish};
use clap::Args;
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::{read_json, write_json},
  generation::retained_positions,
  opt_plan::{
    GraphOptions, GraphRequest, PrefillHead, Projection, Readback, Transport, Variant, MODEL_SCHEMA,
  },
  Result,
};
use std::{
  fs,
  path::{Path, PathBuf},
};

const TURNS: [&str; 3] = [
  concat!(
    "Facts: Alice lives in Paris. Bob lives in Rome. Alice owns a red bicycle.\n",
    "Question: Based on these facts, where does Alice live?\nAnswer:"
  ),
  concat!(
    "\nQuestion: Remember the facts above about Alice and Bob. ",
    "What does Alice own, and what color is it?\nAnswer:"
  ),
  concat!(
    "\nQuestion: Using the earlier facts, write a short summary about Alice. ",
    "Mention both her city and her bicycle.\nAnswer:"
  ),
];

#[derive(Debug, Args)]
pub struct Conversation {
  /// Local OPT checkpoint and tokenizer.
  #[arg(long)]
  pub model: PathBuf,
  #[arg(long)]
  pub deployment: PathBuf,
  /// C256 FFN package within the request's parent directory.
  #[arg(long)]
  pub package: PathBuf,
  #[arg(long)]
  pub sdk_libraries: PathBuf,
  /// New request directory.
  #[arg(long)]
  pub output: PathBuf,
  #[arg(long,default_value="reuse",value_parser=["reuse","reset"])]
  pub history_mode: String,
  #[arg(long,default_value_t=16,value_parser=clap::value_parser!(u32).range(1..=16))]
  pub max_new_tokens: u32,
}

impl Conversation {
  pub fn run(&self) -> Result<Value> {
    let manifest = verify_export(&self.deployment)?;
    let package = verify_package(&self.package, &manifest, &self.sdk_libraries)?;
    let model = model_config(256)?;
    if source_config(&self.model)? != manifest["config"]
      || package.capacity != 256
      || package.sdk.profile != EP_PROFILE
      || package.graph("head", None).is_none()
      || !(0..24)
        .all(|i| package.graph("qkv", Some(i)).is_some() && package.graph("out", Some(i)).is_some())
    {
      return Err(
        "OPT conversation requires the complete EP C256 projection and head package".into(),
      );
    }
    let (seed, policy) = selection(
      read_json(&self.model.join("generation_config.json"))?,
      model,
      false,
      None,
    )?;
    if seed.is_some() {
      return Err("OPT conversation requires greedy checkpoint settings".into());
    }
    let tokenizer = tokenizer(&self.model, model)?;
    let output = std::path::absolute(&self.output)?;
    let parent = output
      .parent()
      .ok_or("Expected a new OPT request directory")?;
    fs::create_dir_all(parent)?;
    let relative = self
      .package
      .canonicalize()?
      .strip_prefix(parent.canonicalize()?)
      .map_err(|_| "Place the OPT package inside the request's parent directory")?
      .to_path_buf();
    let options = GraphOptions {
      variant: Variant::CompiledFfnFinish,
      package: Some(relative),
      pack_id: package.pack_id.clone(),
      max_new_tokens: self.max_new_tokens as usize,
      block: 16,
      projection_backend: Projection::Nbg,
      prefill_head: PrefillHead::LastToken,
      history_mode: serde_json::from_value(json!(self.history_mode))?,
      readback: Readback::Kv,
      readback_transport: Transport::Mapped,
      cache_first_layer: 24,
      cache_last_layer: 24,
      ..Default::default()
    };
    options.validate(&model)?;
    package.resolve(&options)?;
    publish(&output, |dir| {
      let cpu = Cpu::open(&self.deployment, &manifest, model)?;
      let mut reference = Reference::new(model, &options, None)?;
      let mut history = Vec::new();
      let mut requests = Vec::new();
      let mut responses = Vec::new();
      let mut turns = Vec::new();
      for (i, text) in TURNS.iter().enumerate() {
        let prior = history.len();
        if i == 0 {
          history.push(model.bos);
        }
        let added = tokenizer.encode(*text, false).map_err(|e| e.to_string())?;
        history.extend_from_slice(added.get_ids());
        if history.len() + options.max_new_tokens - 1 > 256 {
          return Err("OPT conversation exceeds C256 without truncation".into());
        }
        let tokens = reference.predict(&cpu, dir, &history, options.max_new_tokens)?;
        let answer = tokenizer.decode(&tokens, true).map_err(|e| e.to_string())?;
        turns.push(json!({"turn":i+1,"input_text":text,"output_text":answer,
          "history_tokens":prior,"new_input_tokens":history.len()-prior,
          "prompt_tokens":history.len(),"consumed":history.len()+tokens.len()-1,
          "tokens":tokens}));
        requests.push(history.clone());
        // Avoid re-tokenizing the preceding text at a byte-pair boundary.
        history.extend_from_slice(&tokens);
        responses.push(tokens);
      }
      write_rows(&dir.join("requests.txt"), &requests)?;
      write_rows(&dir.join("expected.txt"), &responses)?;
      write_json(&dir.join("model.json"), &model)?;
      write_json(&dir.join("reference.json"), &reference)?;
      let mut settings = json!(options);
      settings["schema_version"] = MODEL_SCHEMA.into();
      write_json(&dir.join("run-options.json"), &settings)?;
      let conversation = json!({"schema_version":MODEL_SCHEMA,"pack_id":options.pack_id,
        "history_mode":options.history_mode,"max_new_tokens":options.max_new_tokens,
        "capacity":256,"selection":policy,"turns":turns});
      write_json(&dir.join("conversation.json"), &conversation)?;
      write_json(
        &dir.join("request.json"),
        &json!({"schema_version":MODEL_SCHEMA,
        "pack_id":options.pack_id,"tokens":requests,"selection":policy,"run_options":settings}),
      )?;
      let plan = super::validate_request(dir)?;
      check(&plan, &conversation)?;
      Ok(conversation)
    })
  }
}

fn check(plan: &GraphRequest, record: &Value) -> Result<()> {
  let o = &plan.options;
  if o.variant != Variant::CompiledFfnFinish
    || o.prefill_head != PrefillHead::LastToken
    || o.projection_backend != Projection::Nbg
    || o.block != 16
    || o.readback != Readback::Kv
    || o.readback_transport != Transport::Mapped
    || o.cache_first_layer != 24
    || o.cache_last_layer != 24
    || o.max_new_tokens > 16
    || plan.config.decoder.capacity != 256
    || plan.requests.len() != TURNS.len()
    || record["schema_version"] != MODEL_SCHEMA
    || record["capacity"] != 256
    || record["pack_id"] != o.pack_id
    || record["selection"]["mode"] != "greedy"
    || record["max_new_tokens"] != o.max_new_tokens
    || record["history_mode"] != json!(o.history_mode)
    || record["turns"].as_array().map(Vec::len) != Some(TURNS.len())
  {
    return Err("Invalid OPT conversation options".into());
  }
  let mut previous = Vec::new();
  for (i, prompt) in plan.requests.iter().enumerate() {
    let tokens = &plan.expected[i];
    let turn = &record["turns"][i];
    if i != 0 {
      retained_positions(Some(&previous), prompt)?;
    }
    if prompt.first() != Some(&plan.config.bos)
      || prompt.len() <= previous.len()
      || turn["turn"] != i + 1
      || turn["input_text"] != TURNS[i]
      || turn["tokens"] != json!(tokens)
      || turn["prompt_tokens"] != prompt.len()
      || turn["history_tokens"] != previous.len()
      || turn["new_input_tokens"] != prompt.len() - previous.len()
      || turn["consumed"] != prompt.len() + tokens.len() - 1
      || prompt.len() + o.max_new_tokens - 1 > 256
    {
      return Err(format!("Invalid OPT conversation turn {}", i + 1).into());
    }
    previous = prompt.clone();
    previous.extend_from_slice(tokens);
  }
  Ok(())
}

pub(super) fn metrics(dir: &Path, plan: &GraphRequest, result: &mut Value) -> Result<()> {
  let path = dir.join("conversation.json");
  if !path.try_exists()? {
    return Ok(());
  }
  let record = read_json(&path)?;
  check(plan, &record)?;
  let native = &result["native"];
  if native["head_backend"] != "nbg" || native["cache_suffix_checked_bytes"] == 0 {
    return Err("Missing OPT shared head or cache suffix evidence".into());
  }
  if result["passed"] != true {
    return Ok(());
  }
  let mut turns = Vec::new();
  let (mut total, mut first) = (0., 0.);
  for (i, row) in result["generations"]
    .as_array()
    .ok_or("Missing turns")?
    .iter()
    .enumerate()
  {
    let mut item = record["turns"][i].clone();
    let seconds = |k: &str| row[k].as_f64().ok_or("Missing OPT turn timing");
    let preparation = seconds("state_preparation_seconds")?;
    let ttft = preparation + seconds("first_token_seconds")?;
    let wall = preparation + seconds("total_seconds")?;
    first += ttft;
    total += wall;
    item["turn_ttft_seconds"] = ttft.into();
    item["turn_seconds"] = wall.into();
    item["replayed_prompt_tokens"] = row["replayed_prompt_tokens"].clone();
    turns.push(item);
  }
  let performance = &result["performance"];
  let count = performance["generated_tokens"]
    .as_u64()
    .ok_or("Missing OPT token count")?;
  result["conversation"] = json!({"history_mode":plan.options.history_mode,"turns":turns,
    "generated_tokens":count,"active_seconds":total,"mean_ttft_seconds":first/TURNS.len()as f64,
    "output_tokens_per_second":count as f64/total,
    "interval_tokens_per_second":performance["interval_tokens_per_second"],
    "decode_tokens_per_second":performance["decode_tokens_per_second"]});
  Ok(())
}
