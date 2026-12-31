//! Explicit NP101 device probe.
#[path = "../../../support/np101/mod.rs"]
mod support;

use specferry_inference::main_entry;
use specferry_np101::api::*;
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "usage: np101_sampling_check OUTPUT F16|F32|F16_TO_F32 CLASSES SAMPLES";

struct Sampler {
  g: GraphBuilder,
  logits: Tensor,
  seed: Tensor,
  output: Tensor,
}

impl Sampler {
  fn new(
    ctx: &Context,
    classes: usize,
    count: usize,
    dtype: DataType,
    promote: bool,
  ) -> Result<Self> {
    let g = GraphBuilder::new(ctx, 4, 2, None)?;
    let logits = g.tensor(TensorSpec::new(dtype, [classes, 1]))?;
    let seed = g.tensor(TensorSpec::new(DataType::Int32, [4]))?;
    let input = if promote {
      g.convert(logits, DataType::Float32)?
    } else {
      logits
    };
    let output = g.multinomial(input, seed, count)?;
    let sampler = Self {
      g,
      logits,
      seed,
      output,
    };
    sampler.upload(&vec![0.0; classes], 3141, 17)?;
    sampler.g.compile(&[logits, seed], &[output])?;
    Ok(sampler)
  }

  fn upload(&self, values: &[f32], key: i32, counter: i32) -> Result<()> {
    let words = [key, counter, 0, 0]
      .into_iter()
      .flat_map(i32::to_le_bytes)
      .collect::<Vec<_>>();
    let data = encode_floats(values, self.logits.spec.dtype)?;
    upload_tensor(&self.g.graph, self.logits.id, &data)?;
    upload_tensor(&self.g.graph, self.seed.id, &words)
  }

  fn sample(&self, path: &Path, values: &[f32], key: i32, counter: i32) -> Result<()> {
    self.upload(values, key, counter)?;
    self.g.run()?;
    let bytes = read_tensor(&self.g.graph, self.output.id, TensorReadback::SdkCopy)?;
    std::fs::write(path, bytes)?;
    Ok(())
  }
}

fn run(args: &[std::ffi::OsString]) -> Result<()> {
  let [output, mode, classes, samples] = args else {
    return Err(USAGE.into());
  };
  let (dtype, promote) = match support::text(mode)? {
    "F16" => (DataType::Float16, false),
    "F32" => (DataType::Float32, false),
    "F16_TO_F32" => (DataType::Float16, true),
    _ => return Err(USAGE.into()),
  };
  let (classes, count) = (support::integer(classes)?, support::integer(samples)?);
  if !(8..=50272).contains(&classes) || classes % 8 != 0 || !(1..=8192).contains(&count) {
    return Err("unsupported sampling diagnostic dimensions".into());
  }
  let dir = Path::new(output);
  support::run_test(dir, || {
    support::with_context(|ctx| {
      let sampler = Sampler::new(ctx, classes, count, dtype, promote)?;
      let mut logits = vec![0.0; classes];
      for (i, key) in [3141, 2718, 3141].into_iter().enumerate() {
        sampler.sample(&dir.join(format!("uniform.{i}.bin")), &logits, key, 17)?;
      }
      sampler.sample(&dir.join("counter.bin"), &logits, 3141, 18)?;
      logits.fill(-1000.0);
      for (index, value) in logits[..8].iter_mut().enumerate() {
        *value = ((index + 1) as f32).ln();
      }
      sampler.sample(&dir.join("weighted.bin"), &logits, 3141, 17)?;
      logits.fill(-1000.0);
      logits[classes - 1] = 0.0;
      sampler.sample(&dir.join("last.bin"), &logits, 3141, 17)?;
      drop(sampler);
      let fresh = Sampler::new(ctx, classes, count, dtype, promote)?;
      logits.fill(0.0);
      fresh.sample(&dir.join("fresh.bin"), &logits, 3141, 17)
    })?;
    specferry_inference::artifacts::write_json(
      &dir.join("execution.json"),
      &serde_json::json!({"status":"executed","released":true}),
    )
  })
}

fn main() -> ExitCode {
  main_entry(USAGE, run)
}
