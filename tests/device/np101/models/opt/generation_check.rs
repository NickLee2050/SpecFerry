//! Explicit teacher-forced layer and generation diagnostics.
#[path = "../../../../support/np101/mod.rs"]
mod support;

use serde_json::json;
use specferry_inference::{
  artifacts::{read_json, write_json},
  main_entry,
  session::{read_requests, Executor},
};
use specferry_np101::{
  api::*,
  opt::{Model, ModelConfig},
};
use std::{fs, io::Write, path::Path, process::ExitCode};

fn teacher(
  model: &mut Model,
  output: &Path,
  layers: usize,
  tokens: &[u32],
  name: &str,
  final_only: bool,
) -> Result<()> {
  let mut file = fs::File::create_new(output.join(format!("{name}.tokens.txt")))?;
  for (index, &token) in tokens.iter().enumerate() {
    model.consume(token)?;
    if final_only && index + 1 != tokens.len() {
      continue;
    }
    writeln!(file, "{}", model.predict()?)?;
    let save = |field: &str, bytes: Vec<u8>| {
      fs::write(output.join(format!("{name}.{index}.{field}.bin")), bytes)
    };
    for field in ["embedding", "projected", "logits"] {
      save(field, model.read(field, 0)?)?;
    }
    for layer in 0..layers {
      save(&format!("layer.{layer}"), model.read("output", layer)?)?;
      for field in ["keys", "values"] {
        save(&format!("layer.{layer}.{field}"), model.read(field, layer)?)?;
      }
    }
  }
  file.sync_data()?;
  Ok(())
}

fn run(
  deployment: &Path,
  fixture: &Path,
  output: &Path,
  layers: usize,
  steps: usize,
) -> Result<()> {
  let config = ModelConfig::open(fixture)?;
  let prompts = read_requests(
    &fixture.join("tokens.txt"),
    config.vocabulary as u32,
    config.decoder.capacity,
  )?;
  let [tokens] = prompts.as_slice() else {
    return Err("Expected one teacher input".into());
  };
  if tokens.len() != steps || !(1..=config.decoder.layers).contains(&layers) {
    return Err("Invalid OPT teacher token or layer count".into());
  }
  let weights = WeightStore::new(deployment)?;
  let reference = read_json(&fixture.join("reference.json"))?;
  if reference["schema_version"] != 2
    || reference["mode"] != "teacher"
    || reference["pack_id"] != weights.pack_id()
    || reference["count"] != steps
    || reference["capacity"] != config.decoder.capacity
    || reference["layers"] != layers
    || config.decoder.layers != layers
  {
    return Err("Invalid OPT teacher fixture identity, length or dimensions".into());
  }
  let context = Context::new(MemoryBudget::default())?;
  let create = || {
    Model::new(
      &context,
      &weights,
      config,
      layers,
      SamplingOptions::default(),
    )
  };
  let mut model = create()?;
  teacher(&mut model, output, layers, tokens, "teacher", false)?;
  let before = tensor_transfers();
  let writes = model.cache_writes();
  if model.consume(u32::MAX).is_ok()
    || model.consume(config.vocabulary as u32).is_ok()
    || (steps == config.decoder.capacity && model.consume(tokens[0]).is_ok())
    || model.length() != steps
    || model.cache_writes() != writes
    || tensor_transfers() != before
  {
    return Err("Invalid OPT generation input changed state or used IO".into());
  }
  for (name, final_only) in [("reset", false), ("final", true)] {
    model.reset()?;
    if model.length() != 0 || model.predict().is_ok() || model.read("embedding", 0).is_ok() {
      return Err("OPT reset exposed stale diagnostic tensors".into());
    }
    teacher(&mut model, output, layers, tokens, name, final_only)?;
  }
  let previous_writes = model.cache_writes();
  drop(model);
  let mut fresh = create()?;
  teacher(&mut fresh, output, layers, tokens, "fresh", true)?;
  let cache_writes = previous_writes + fresh.cache_writes();
  if cache_writes != 4 * steps * layers {
    return Err("Invalid OPT teacher cache write count".into());
  }
  drop(fresh);
  let budget = context.memory().clone();
  if budget.live(true) != 0 || budget.live(false) != 0 {
    return Err("OPT generation check retained tensor storage".into());
  }
  context.close()?;
  write_json(
    &output.join("execution.json"),
    &json!({
      "schema_version":2,"status":"executed","phase":"complete","released":true,
      "bounds_rejected":true,"reset_rejected_stale":true,"steps":steps*4,
      "pack_id":weights.pack_id(),"layers":layers,"cache_writes":cache_writes,
      "const_live_bytes":budget.live(true),"nonconst_live_bytes":budget.live(false),
      "const_peak_bytes":budget.peak(true),"nonconst_peak_bytes":budget.peak(false),
    }),
  )
}

fn main() -> ExitCode {
  let usage = "usage: np101_generation_check DEPLOYMENT FIXTURE OUTPUT LAYERS STEPS";
  main_entry(usage, |args| {
    let [dir, fixture, out, layers, steps] = args else {
      return Err(usage.into());
    };
    let output = Path::new(out);
    let layers = layers.to_str().ok_or("Expected layer count")?.parse()?;
    let steps = steps.to_str().ok_or("Expected step count")?.parse()?;
    support::run_test(output, || {
      run(Path::new(dir), Path::new(fixture), output, layers, steps)
    })
  })
}
