//! Explicit hardware probe for resident decoder slices.
#[path = "../../../../support/np101/mod.rs"]
mod support;

use serde_json::json;
use specferry_inference::{artifacts::write_json, main_entry};
use specferry_np101::{
  api::*,
  opt::{self, Config, DecoderSlice},
};
use std::{fs, path::Path, process::ExitCode, time::Instant};

struct Case<'a> {
  output: &'a Path,
  layers: Vec<usize>,
  inputs: Vec<Vec<u8>>,
  seconds: Vec<f64>,
  transfers: TensorTransfers,
  writes: usize,
}

impl Case<'_> {
  fn sequence(&mut self, model: &mut DecoderSlice, name: &str, count: usize) -> Result<()> {
    let mut elapsed = 0.0;
    let writes = model.cache_writes();
    for (index, input) in self.inputs.iter().take(count).enumerate() {
      let before = tensor_transfers();
      let start = Instant::now();
      model.step(input)?;
      elapsed += start.elapsed().as_secs_f64();
      let after = tensor_transfers();
      if after.uploads - before.uploads != self.layers.len() + 1
        || after.upload_bytes - before.upload_bytes != input.len() + 4 * self.layers.len()
        || after.reads != before.reads
        || model.length() != index + 1
      {
        return Err("Unexpected OPT decoder transfers or position".into());
      }
      self.transfers.uploads += after.uploads - before.uploads;
      self.transfers.upload_bytes += after.upload_bytes - before.upload_bytes;
      if index + 1 != count && (name == "final" || !matches!(index, 0 | 1 | 3 | 7 | 31 | 255 | 511))
      {
        continue;
      }
      for &layer in &self.layers {
        for field in [
          "query",
          "key",
          "value",
          "probabilities",
          "mixer",
          "attention_residual",
          "attention_norm",
          "fc1",
          "activation",
          "mlp",
          "ffn_residual",
          "output",
          "keys",
          "values",
        ] {
          let file = format!("{name}.layer.{layer}.{field}.{index}.bin");
          fs::write(self.output.join(file), model.read(layer, field)?)?;
        }
      }
    }
    if model.cache_writes() - writes != count * self.layers.len() {
      return Err("Unexpected OPT cache write count".into());
    }
    self.writes += model.cache_writes() - writes;
    self.seconds.push(elapsed);
    Ok(())
  }
}

fn run(deployment: &Path, fixture: &Path, output: &Path, steps: usize) -> Result<()> {
  let config = Config::open(fixture)?;
  let layers = fs::read_to_string(fixture.join("layers.txt"))?
    .split_whitespace()
    .map(str::parse)
    .collect::<std::result::Result<Vec<usize>, _>>()?;
  if !(2..=config.capacity).contains(&steps) || !(1..=4).contains(&layers.len()) {
    return Err("Expected 1..4 layers and 2..capacity steps".into());
  }
  let weights = WeightStore::new(deployment)?;
  let reference = specferry_inference::artifacts::read_json(&fixture.join("reference.json"))?;
  if reference["schema_version"] != opt::MODEL_SCHEMA
    || reference["pack_id"] != weights.pack_id()
    || reference["steps"] != steps
    || reference["layers"] != json!(layers)
    || reference["config"] != json!(config)
    || layers.windows(2).any(|w| w[0].checked_add(1) != Some(w[1]))
  {
    return Err("OPT decoder fixture identity or layers differ".into());
  }
  opt::validate_weights(&weights, config, &layers)?;
  let bytes = opt::hidden_spec(config).bytes()?;
  let inputs = (0..steps)
    .map(|i| support::read_bytes(fixture, format!("input.{i}.bin"), bytes))
    .collect::<Result<Vec<_>>>()?;
  let mut case = Case {
    output,
    layers,
    inputs,
    seconds: Vec::new(),
    transfers: TensorTransfers::default(),
    writes: 0,
  };
  let context = Context::new(MemoryBudget::default())?;
  let mut model = DecoderSlice::new(&context, &weights, config, &case.layers)?;
  case.sequence(&mut model, "zero", steps)?;
  let before = tensor_transfers();
  if model.step(&[]).is_ok()
    || (steps == config.capacity && model.step(&case.inputs[0]).is_ok())
    || model.length() != steps
    || tensor_transfers() != before
  {
    return Err("Rejected input modified OPT state or used IO".into());
  }
  for (name, count) in [("reset", steps.min(8)), ("final", steps.min(32))] {
    model.reset()?;
    if model.read(case.layers[0], "output").is_ok() || model.length() != 0 {
      return Err("Reset exposed stale OPT output".into());
    }
    case.sequence(&mut model, name, count)?;
  }
  drop(model);
  let mut fresh = DecoderSlice::new(&context, &weights, config, &case.layers)?;
  case.sequence(&mut fresh, "fresh", steps.min(8))?;
  drop(fresh);
  let budget = context.memory().clone();
  if budget.live(true) != 0 || budget.live(false) != 0 {
    return Err("OPT decoder check retained tensor storage".into());
  }
  context.close()?;
  write_json(
    &output.join("execution.json"),
    &json!({
      "schema_version":2,"pack_id":weights.pack_id(),"status":"executed",
      "phase":"complete","released":true,"sequences":4,
      "steps":steps+steps.min(32)+2*steps.min(8),"sequence_seconds":case.seconds,
      "cache_writes":case.writes,"uploads":case.transfers.uploads,"reads":case.transfers.reads,
      "upload_bytes":case.transfers.upload_bytes,"invalid_input_rejected":true,
      "empty_output_rejected":true,"const_peak_bytes":budget.peak(true),
      "nonconst_peak_bytes":budget.peak(false),"const_live_bytes":budget.live(true),
      "nonconst_live_bytes":budget.live(false),
    }),
  )
}

fn main() -> ExitCode {
  let usage = "usage: np101_decoder_check DEPLOYMENT FIXTURE OUTPUT STEPS";
  main_entry(usage, |args| {
    let [dir, fixture, out, n] = args else {
      return Err(usage.into());
    };
    let output = Path::new(out);
    let steps = n.to_str().ok_or("Expected a step count")?.parse()?;
    support::run_test(output, || {
      run(Path::new(dir), Path::new(fixture), output, steps)
    })
  })
}
