use super::graph::{Build, Package};
use super::partitioned::Partitioned;
use super::report::{self, progress, status, CpuPhases};
use super::*;
use serde_json::{json, Value};
use specferry_inference::artifacts::write_json;
use specferry_inference::generation::GenerationPolicy;
use specferry_inference::sdk_timing::SdkTimings;
use specferry_inference::session::{
  generate_observed, read_requests, ExecutionPaths, Executor, History,
};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

fn output_directory(dir: &Path) -> Result<()> {
  fs::create_dir_all(dir)?;
  if !dir.symlink_metadata()?.is_dir()
    || dir.join("run.json").try_exists()?
    || dir.join("execution.json").try_exists()?
  {
    return Err("Expected an OPT output directory without a prior execution".into());
  }
  write_runtime_profile(dir)
}

fn release(context: Context, timings: &SdkTimings) -> Result<MemoryBudget> {
  let memory = context.memory().clone();
  if memory.live(true) != 0 || memory.live(false) != 0 {
    return Err("OPT release left application tensor storage alive".into());
  }
  context.close()?;
  timings.flush()?;
  Ok(memory)
}

pub fn execute(paths: &ExecutionPaths) -> Result<()> {
  let options = ResidentOptions::open(&paths.request)?;
  let max = options.max_new_tokens as usize;
  let warmups = options.warmups;
  let repeats = options.repeats;
  let sampling = SamplingOptions {
    enabled: options.seed.is_some(),
    seed: options.seed.unwrap_or(0),
  };
  let config = ModelConfig::open(&paths.request)?;
  let prompts = read_requests(
    &paths.request.join("tokens.txt"),
    config.vocabulary as u32,
    config.decoder.capacity,
  )?;
  let [prompt] = prompts.as_slice() else {
    return Err("Expected one resident OPT prompt".into());
  };
  let weights = WeightStore::new(&paths.deployment)?;
  if weights.pack_id() != options.pack_id {
    return Err("Resident OPT request and weight pack IDs differ".into());
  }
  let dir = &paths.output;
  output_directory(dir)?;
  let timings = SdkTimings::open(dir)?;
  let start = Instant::now();
  let (context, mut model) = {
    let _scope = SdkScope::new("phase", "initialize");
    let context = Context::new(MemoryBudget::default())?;
    let model = Model::new(&context, &weights, config, config.decoder.layers, sampling)?;
    (context, model)
  };
  let initialize = start.elapsed().as_secs_f64();
  for i in 0..warmups + repeats {
    if i == warmups {
      notify_model_ready()?;
    }
    let name = if i < warmups {
      format!("warmup.{i}")
    } else {
      format!("measured.{}", i - warmups)
    };
    let _scope = SdkScope::new("request", &name);
    let before = tensor_transfers();
    let mut result = model.generate(prompt, max)?;
    report::transfers(&mut result, before);
    write_json(&dir.join(format!("{name}.json")), &result)?;
  }
  let start = Instant::now();
  let _scope = SdkScope::new("phase", "release");
  drop(model);
  let memory = release(context, &timings)?;
  let mut result = json!({
    "schema_version":2,"status":"executed","phase":"complete","released":true,
    "initialize_seconds":initialize,"release_seconds":start.elapsed().as_secs_f64(),
    "capacity":config.decoder.capacity,"layers":config.decoder.layers,
    "sampling":options.seed.is_some(),"seed":options.seed,
    "pack_id":weights.pack_id(),
  });
  report::memory(&mut result, &memory);
  write_json(&dir.join("execution.json"), &result)
}

fn prepare(paths: &ExecutionPaths, request: &GraphRequest) -> Result<(WeightStore, Package, f64)> {
  let start = Instant::now();
  let weights = WeightStore::new(&paths.deployment)?;
  if weights.pack_id() != request.options.pack_id {
    return Err("OPT request and weight pack IDs differ".into());
  }
  validate_model_weights(&weights, request.config, request.config.decoder.layers)?;
  let mut steps = vec![json!({"name":"weights","seconds":start.elapsed().as_secs_f64()})];
  let package = if let Some(dir) = request.options.package_dir(&paths.request)? {
    let before = Instant::now();
    let package = Package::open(&dir, request, &weights)?;
    steps.push(json!({"name":"model","seconds":before.elapsed().as_secs_f64()}));
    package
  } else {
    Package::default()
  };
  let seconds = start.elapsed().as_secs_f64();
  write_json(
    &paths.output.join("preparation.json"),
    &json!({
      "schema_version":2,"total_seconds":seconds,"steps":steps,"pack_id":weights.pack_id(),
    }),
  )?;
  Ok((weights, package, seconds))
}

#[derive(Default)]
struct Observations {
  mismatch: bool,
  dirty_suffix: bool,
  suffix_bytes: usize,
  capacity_checks: usize,
  closed_checks: usize,
  reads: usize,
  read_bytes: usize,
  runs: Vec<Value>,
}

pub(super) fn check_suffix(
  bytes: &[u8],
  spec: TensorSpec,
  consumed: usize,
) -> Result<(bool, usize)> {
  if spec.shape.len() != 3 || bytes.len() != spec.bytes()? || consumed > spec.shape[1] {
    return Err("OPT cache readback differs from the configured layout".into());
  }
  let row = spec.shape[0] * dtype_bytes(spec.dtype);
  let head = row * spec.shape[1];
  let valid = bytes
    .chunks_exact(head)
    .all(|h| h[consumed * row..].iter().all(|&v| v == 0));
  Ok((valid, (head - consumed * row) * spec.shape[2]))
}

fn write_bytes(dir: &Path, name: &str, bytes: &[u8]) -> Result<()> {
  let mut file = File::create_new(dir.join(name))?;
  file.write_all(bytes)?;
  file.sync_data()?;
  Ok(())
}

fn require_rejected(model: &mut Partitioned, token: u32) -> Result<()> {
  let transfers = tensor_transfers();
  let launches = model.counts.launches();
  let position = model.position();
  if model.consume(token).is_ok()
    || transfers != tensor_transfers()
    || launches != model.counts.launches()
    || position != model.position()
  {
    return Err("Rejected OPT append changed state or performed IO".into());
  }
  Ok(())
}

impl Observations {
  fn passed(&self) -> bool {
    !self.mismatch && !self.dirty_suffix
  }

  fn diagnostics(
    &mut self,
    dir: &Path,
    name: &str,
    request: &GraphRequest,
    model: &mut Partitioned,
    prompt: &[u32],
  ) -> Result<()> {
    let _scope = SdkScope::new("phase", "diagnostic");
    let before = tensor_transfers();
    let options = &request.options;
    let method = match options.readback_transport {
      Transport::Mapped => TensorReadback::MappedHost,
      Transport::Sdk => TensorReadback::SdkCopy,
    };
    if options.readback == Readback::Logits {
      let logits = model.read_output("logits", method)?;
      write_bytes(dir, &format!("{name}.logits.bin"), &logits)?;
    }
    if model.position() == request.config.decoder.capacity {
      require_rejected(model, prompt[0])?;
      self.capacity_checks += 1;
    }
    if options.readback == Readback::Kv {
      for layer in options.cache_first_layer - 1..options.cache_last_layer {
        for (values, part) in [(false, "keys"), (true, "values")] {
          let data = model.read_cache(layer, values, method)?;
          let (valid, checked) = check_suffix(&data, model.cache_spec()?, model.position())?;
          self.dirty_suffix |= !valid;
          self.suffix_bytes += checked;
          write_bytes(dir, &format!("{name}.layer.{layer}.{part}.bin"), &data)?;
        }
      }
    }
    let after = tensor_transfers();
    self.reads += after.reads - before.reads;
    self.read_bytes += after.read_bytes - before.read_bytes;
    Ok(())
  }

  fn save(&self, dir: &Path, request: &GraphRequest, report: &mut Value) -> Result<()> {
    let o = &request.options;
    if o.benchmark {
      write_json(
        &dir.join("benchmark.json"),
        &json!({
          "schema_version":2,"warmups":o.warmups,"repeats":o.repeats,
          "request_count":request.requests.len(),"completed":self.passed(),"runs":self.runs,
        }),
      )?;
    }
    report["status"] = if self.passed() {
      "executed"
    } else {
      "numerical_mismatch"
    }
    .into();
    report["released"] = true.into();
    report["host_peak_rss_kib"] = report::peak_rss_kib()?.into();
    report["capacity_checks"] = self.capacity_checks.into();
    report["capacity_rejections"] = self.capacity_checks.into();
    report["closed_checks"] = self.closed_checks.into();
    report["closed_rejections"] = self.closed_checks.into();
    report["cache_suffix_checked_bytes"] = self.suffix_bytes.into();
    report["cache_suffix_matches"] = (!self.dirty_suffix).into();
    report["diagnostic_reads"] = self.reads.into();
    report["diagnostic_read_bytes"] = self.read_bytes.into();
    write_json(&dir.join("run.json"), report)
  }
}

fn run_requests(
  dir: &Path,
  request: &GraphRequest,
  model: &mut Partitioned,
) -> Result<Observations> {
  let mut observed = Observations::default();
  let o = &request.options;
  let c = request.config;
  let stop = [c.eos];
  let policy = GenerationPolicy::new(c.vocabulary as u32, &stop, c.decoder.capacity)?;
  let mut history = (o.history_mode == HistoryMode::Reuse).then(History::default);
  for (index, (prompt, expected)) in request.requests.iter().zip(&request.expected).enumerate() {
    for repeat in 0..o.warmups + o.repeats {
      if index == 0 && repeat == o.warmups {
        notify_model_ready()?;
      }
      let (kind, iteration) = if repeat < o.warmups {
        ("warmup", repeat)
      } else {
        ("measured", repeat - o.warmups)
      };
      let mut name = format!("{kind}.{index}");
      if o.benchmark {
        name.push_str(&format!(".{iteration}"));
      }
      progress(dir, &name)?;
      let _scope = SdkScope::new("request", &name);
      let transfers = tensor_transfers();
      let before = model.counts;
      let mut cpu = CpuPhases::start()?;
      let mut result = generate_observed(
        policy,
        model,
        prompt,
        o.max_new_tokens,
        history.as_mut(),
        |phase| cpu.observe(phase),
      )?;
      cpu.finish(&mut result)?;
      if result["consumed"] != model.position() {
        return Err("OPT retained position differs from the generated history".into());
      }
      result["prefill_block"] = o.block.into();
      report::counts(&mut result, model.counts.since(before));
      report::transfers(&mut result, transfers);
      let file = format!("{name}.json");
      write_json(&dir.join(&file), &result)?;
      observed.diagnostics(dir, &name, request, model, prompt)?;
      observed.mismatch = result["tokens"] != json!(expected);
      if o.benchmark {
        observed.runs.push(json!({
          "name":name,"request_index":index,"iteration":iteration,"prompt_length":prompt.len(),
          "kind":kind,"result_file":file,"tokens_match":!observed.mismatch,
        }));
      }
      if !observed.passed() {
        eprintln!(
          "OPT {name} failed: expected {expected:?}, got {}, clean suffix: {}",
          result["tokens"], !observed.dirty_suffix
        );
        return Ok(observed);
      }
    }
  }
  Ok(observed)
}

fn partitioned(paths: &ExecutionPaths, released: &mut bool) -> Result<()> {
  let dir = &paths.output;
  let request = GraphRequest::open(&paths.request)?;
  let (weights, package, preparation) = prepare(paths, &request)?;
  progress(dir, "initialize")?;
  let timings = SdkTimings::open(dir)?;
  let start = Instant::now();
  let (context, mut model) = {
    let _scope = SdkScope::new("phase", "initialize");
    let context = Context::new(MemoryBudget::default())?;
    let model = Partitioned::new(&Build {
      context: &context,
      weights: &weights,
      config: request.config,
      options: &request.options,
      package: &package,
      phase: &|name| progress(dir, name),
    })?;
    (context, model)
  };
  let initialize = start.elapsed().as_secs_f64();
  let mut report = report::initialization(
    &request,
    &package,
    &model,
    context.memory(),
    preparation,
    initialize,
  )?;
  report["pack_id"] = weights.pack_id().into();
  write_json(&dir.join("initialization.json"), &report)?;
  let requests = run_requests(dir, &request, &mut model);
  report::counts(&mut report, model.counts);
  progress(dir, "release")?;
  let start = Instant::now();
  let _scope = SdkScope::new("phase", "release");
  model.close();
  require_rejected(&mut model, request.requests[0][0])?;
  let memory = release(context, &timings)?;
  *released = true;
  report::memory(&mut report, &memory);
  report["release_seconds"] = start.elapsed().as_secs_f64().into();
  let mut observed = requests?;
  observed.closed_checks += 1;
  observed.save(dir, &request, &mut report)?;
  if !observed.passed() {
    return Err("OPT tokens or unwritten KV suffix differ".into());
  }
  status(dir, "complete", "executed", true)
}

pub fn execute_partitioned(paths: &ExecutionPaths) -> Result<()> {
  output_directory(&paths.output)?;
  let mut released = false;
  if let Err(error) = partitioned(paths, &mut released) {
    if let Err(report) = status(&paths.output, "failed", "failed", released) {
      return Err(format!("{error}; failed to record OPT error: {report}").into());
    }
    return Err(error);
  }
  Ok(())
}
