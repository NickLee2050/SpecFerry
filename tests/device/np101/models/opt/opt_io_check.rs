//! Independently exercise tied embedding lookup and projection of supplied hidden vectors.
#[path = "../../../../support/np101/mod.rs"]
mod support;

use serde_json::json;
use specferry_inference::{
  artifacts::{read_json, write_json},
  main_entry,
};
use specferry_np101::{
  api::*,
  opt::{hidden_spec, InputEmbedding, ModelConfig, OutputProjection},
};
use std::{fs, io::Write, path::Path, process::ExitCode};

fn run(deployment: &Path, fixture: &Path, output: &Path) -> Result<()> {
  let config = ModelConfig::open(fixture)?;
  let weights = WeightStore::new(deployment)?;
  let cases = fs::read_to_string(fixture.join("cases.txt"))?
    .split_whitespace()
    .map(str::parse)
    .collect::<std::result::Result<Vec<u32>, _>>()?;
  let reference = read_json(&fixture.join("reference.json"))?;
  if cases.is_empty()
    || cases.len() % 2 != 0
    || reference["schema_version"] != 2
    || reference["pack_id"] != weights.pack_id()
    || reference["count"] != cases.len() / 2
    || reference["capacity"] != config.decoder.capacity
    || !matches!(reference["mode"].as_str(), Some("io" | "selection"))
    || cases.chunks_exact(2).any(|pair| {
      config.validate_token(pair[0]).is_err() || pair[1] as usize >= config.decoder.capacity
    })
  {
    return Err("Expected token/position pairs".into());
  }
  let context = Context::new(MemoryBudget::default())?;
  {
    let input = InputEmbedding::new(&context, &weights, config)?;
    let hidden = Graph::new(&context, 1, 0)?;
    let spec = hidden_spec(config.decoder);
    let id = add_tensor(&hidden, spec, false, &vec![0; spec.bytes()?])?;
    let projection = OutputProjection::new(&context, &weights, config, &hidden.binding(id))?;
    let head = VocabularyHead::new(
      &context,
      input.table(),
      &projection.binding(),
      SamplingOptions::default(),
      LinearBackend::MatMul,
      0,
    )?;
    let mut predictions = fs::File::create_new(output.join("tokens.txt"))?;
    for (index, pair) in cases.chunks_exact(2).enumerate() {
      input.run(pair[0], pair[1] as usize)?;
      fs::write(output.join(format!("embedding.{index}.bin")), input.read()?)?;
      let bytes = support::read_bytes(fixture, format!("hidden.{index}.bin"), spec.bytes()?)?;
      upload_tensor(&hidden, id, &bytes)?;
      projection.run()?;
      writeln!(predictions, "{}", head.select(TensorReadback::SdkCopy)?)?;
      fs::write(
        output.join(format!("projected.{index}.bin")),
        projection.read()?,
      )?;
      fs::write(
        output.join(format!("logits.{index}.bin")),
        head.read_logits()?,
      )?;
    }
    predictions.sync_data()?;
    let before = tensor_transfers();
    if input.run(u32::MAX, 0).is_ok()
      || input.run(config.vocabulary as u32, 0).is_ok()
      || input.run(0, config.decoder.capacity).is_ok()
      || tensor_transfers() != before
    {
      return Err("OPT accepted an invalid token/position or performed IO".into());
    }
  }
  let budget = context.memory().clone();
  if budget.live(true) != 0 || budget.live(false) != 0 {
    return Err("OPT IO check retained tensor storage".into());
  }
  context.close()?;
  write_json(
    &output.join("execution.json"),
    &json!({
      "schema_version":2,"status":"executed","phase":"complete","released":true,
      "bounds_rejected":true,"cases":cases.len()/2,
      "pack_id":weights.pack_id(),
      "const_live_bytes":budget.live(true),"nonconst_live_bytes":budget.live(false),
      "const_peak_bytes":budget.peak(true),"nonconst_peak_bytes":budget.peak(false),
    }),
  )
}

fn main() -> ExitCode {
  let usage = "usage: np101_opt_io_check DEPLOYMENT FIXTURE OUTPUT";
  main_entry(usage, |args| {
    let [dir, fixture, out] = args else {
      return Err(usage.into());
    };
    let output = Path::new(out);
    support::run_test(output, || run(Path::new(dir), Path::new(fixture), output))
  })
}
