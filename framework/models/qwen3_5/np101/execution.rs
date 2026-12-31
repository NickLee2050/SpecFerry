use super::compiled::Artifacts;
use super::model::Model;
use super::Config;
use crate::api::*;
use serde_json::{json, Value};
use specferry_inference::artifacts::write_json;
use specferry_inference::requests::channel::HistoryMode;
use specferry_inference::sdk_timing::{SdkScope, SdkTimings};
use specferry_inference::session::ExecutionPaths;
use specferry_inference::text::np101::{Mixer, Request};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub(super) fn phase(output: &Path, name: &str) -> Result<()> {
  let unix = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64();
  write_json(
    &output.join("phase.json"),
    &json!({"schema_version":2, "phase":name, "unix_seconds":unix}),
  )
}

/// One resident model and its Context. History always belongs to this instance.
pub struct Session {
  model: Model,
  context: Context,
  timings: SdkTimings,
  initialize: f64,
  pack_id: String,
  completed: usize,
}

impl Session {
  pub fn open(paths: &ExecutionPaths, compiled: &Path) -> Result<(Self, Request)> {
    let request = Request::read(&paths.request, runtime_profile().target)?;
    let config = Config::new(request.config.clone())?;
    let options = request.options;
    let weights = WeightStore::new(&paths.deployment)?;
    if weights.pack_id() != request.pack_id {
      return Err("Qwen request and weights differ in pack_id".into());
    }
    let artifacts = Artifacts::load(compiled, &weights, &config, options)?;
    let output = &paths.output;
    fs::create_dir_all(output)?;
    for entry in fs::read_dir(output)? {
      let name = entry?.file_name();
      let name = name.to_string_lossy();
      if name.starts_with("measured.")
        || matches!(
          name.as_ref(),
          "run.json"
            | "platform.json"
            | "initialization.json"
            | "phase.json"
            | "sdk-calls.tsv"
            | "sdk-summary.tsv"
        )
      {
        return Err(format!("Qwen output already exists: {name}").into());
      }
    }
    write_runtime_profile(output)?;
    let timings = SdkTimings::open(output)?;
    phase(output, "initialize")?;
    let start = Instant::now();
    let budget = MemoryBudget::with_extended_constants(options.constant_limit())?;
    let context = Context::new(budget.clone())?;
    let model = Model::new(
      &context,
      &weights,
      config,
      options,
      &artifacts,
      request.eos,
      output,
    )
    .map_err(|e| {
      format!(
        "Qwen initialization failed: const_peak_bytes={} nonconst_peak_bytes={} \
       const_live_bytes={} nonconst_live_bytes={}: {e}",
        budget.peak(true),
        budget.peak(false),
        budget.live(true),
        budget.live(false)
      )
    })?;
    let initialize = start.elapsed().as_secs_f64();
    let mut stats = serde_json::to_value(options)?;
    let fused = artifacts.mixers.values().filter(|m| m.normalized).count();
    stats["schema_version"] = json!(2);
    stats["pack_id"] = json!(request.pack_id);
    stats["initialize_seconds"] = json!(initialize);
    stats["capacity"] = json!(request.config.capacity);
    stats["const_peak_bytes"] = json!(budget.peak(true));
    stats["nonconst_peak_bytes"] = json!(budget.peak(false));
    stats["compiled_mixers"] = json!(artifacts.mixers.len());
    stats["compiled_input_norm_layers"] = json!(fused);
    stats["compiled_feed_forward"] = json!(artifacts.feed_forward.len());
    stats["compiled_prefill_mixers"] = json!(artifacts.prefill.len());
    let packed = artifacts
      .prefill
      .values()
      .filter(|m| m.packed_layer.is_some())
      .count();
    if packed != 0 {
      stats["packed_delta_layers"] = json!(packed);
    }
    if options.delta_batch_tokens == 32 {
      stats["attention_batch_tokens"] = json!(options.mixer_width(Mixer::Attention));
      stats["attention_ffn_batch_tokens"] = json!(options.ffn_width(Mixer::Attention));
    }
    write_json(&output.join("initialization.json"), &stats)?;
    notify_model_ready()?;
    Ok((
      Self {
        model,
        context,
        timings,
        initialize,
        pack_id: request.pack_id.clone(),
        completed: 0,
      },
      request,
    ))
  }

  pub fn generate(&mut self, prompt: &[u32], maximum: usize, mode: HistoryMode) -> Result<Value> {
    let result = self.model.generate(prompt, maximum, mode)?;
    self.completed += 1;
    Ok(result)
  }

  pub fn read(&self, layer: usize, field: &str) -> Result<Vec<u8>> {
    self.model.read(layer, field)
  }

  /// Publish a completion record only after the final graph, SDK context and
  /// timing writer have reported a clean release.
  pub fn close(self) -> Result<Value> {
    let Self {
      model,
      context,
      timings,
      initialize,
      pack_id,
      completed,
    } = self;
    let revalidations = model.revalidations();
    let memory = context.memory().clone();
    drop(model);
    if memory.live(true) != 0 || memory.live(false) != 0 {
      return Err("Qwen retained tensor payload after model release".into());
    }
    context.close()?;
    timings.flush()?;
    if completed == 0 {
      return Err("Qwen session released without a complete request".into());
    }
    Ok(json!({
      "schema_version":2,"status":"executed","phase":"complete","released":true,
      "pack_id":pack_id,"completed_requests":completed,
      "initialize_seconds":initialize,"kv_revalidations":revalidations,
      "const_live_bytes":memory.live(true),"nonconst_live_bytes":memory.live(false),
      "const_peak_bytes":memory.peak(true),"nonconst_peak_bytes":memory.peak(false)
    }))
  }
}

pub fn execute(paths: &ExecutionPaths, compiled: &Path) -> Result<()> {
  let (mut session, request) = Session::open(paths, compiled)?;
  let output = &paths.output;
  for repeat in 0..request.repeats {
    phase(output, &format!("request.{repeat}"))?;
    let stem = format!("measured.{repeat}");
    let _scope = SdkScope::new("request", &stem);
    let mut result = session.generate(&request.prompt, request.maximum, HistoryMode::Reset)?;
    result["pack_id"] = json!(request.pack_id);
    write_json(&output.join(format!("{stem}.json")), &result)?;
    // Coarse diagnostics stay outside the generation clock.
    for (layer, field, name) in [
      (23, "output", "hidden"),
      (22, "recurrent", "recurrent"),
      (23, "keys", "keys"),
      (23, "values", "values"),
    ] {
      let bytes = session.read(layer, field)?;
      let mut file = File::create_new(output.join(format!("{stem}.{name}.bin")))?;
      file.write_all(&bytes)?;
      file.sync_data()?;
    }
  }
  phase(output, "release")?;
  let result = session.close()?;
  write_json(&output.join("run.json"), &result)
}
