use specferry_rk1828::graph::Graph;
use specferry_rk1828::runtime::tensor::save_results;
use std::error::Error;
use std::ffi::OsString;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, Instant};

mod hybrid_router;
mod moe;
mod shared_expert;

const INPUT_BYTES: usize = 1024 * 2;
const OUTPUT_BYTES: usize = 3584 * 2;
const SAMPLE_COUNT: usize = 16;
const TIMED_ROUNDS: usize = 8;
const USAGE: &str =
  "Usage: specferry_rk1828_projection [--moe] DEVICE MODEL_DIR SAMPLES.bin OUTPUTS.bin
       specferry_rk1828_projection --moe-pair DEVICE_A DEVICE_B MODEL_DIR SAMPLES.bin GOLDEN.bin
       specferry_rk1828_projection --split DEVICE MODEL_DIR OUTPUT.bin
       specferry_rk1828_projection --shared-expert DEVICE CASE_DIR SAMPLES.bin OUTPUT_DIR
       specferry_rk1828_projection --hybrid DEVICE SCORES_DIR EXPERTS_DIR OUTPUT_DIR
       specferry_rk1828_projection --routed-layer DEVICE LAYER_DIR OUTPUT_DIR
       specferry_rk1828_projection --routed-chunks DEVICE LAYER_DIR BUNDLES OUTPUT_DIR
       specferry_rk1828_projection --compare-relay DEVICE LAYER_DIR BUNDLES OUTPUT_DIR
Default: 16 FP16 hidden-to-gate projections, 1024 to 3584 elements.
--moe: 16 FP16 hidden-to-output rows of 2048 elements, with separate graph and end-to-end timings.";

fn run(arguments: &[OsString]) -> Result<(), Box<dyn Error>> {
  if let [flag, device, dir, output] = arguments {
    if flag == "--routed-layer" {
      return hybrid_router::layer(device, Path::new(dir), None, Path::new(output), false);
    }
    if flag == "--split" {
      return split(device, Path::new(dir), Path::new(output));
    }
  }
  if let [mode, a, b, model, samples, golden] = arguments {
    if mode == "--moe-pair" {
      return moe::pair(
        a,
        b,
        Path::new(model),
        Path::new(samples),
        Path::new(golden),
      );
    }
  }
  if let [mode, device, model, samples, outputs] = arguments {
    if mode == "--shared-expert" {
      return shared_expert::run(device, model, samples, outputs);
    }
    if mode == "--routed-chunks" || mode == "--compare-relay" {
      return hybrid_router::layer(
        device,
        Path::new(model),
        Some(Path::new(samples)),
        Path::new(outputs),
        mode == "--compare-relay",
      );
    }
    if mode == "--hybrid" {
      return hybrid_router::measure(
        device,
        Path::new(model),
        Path::new(samples),
        Path::new(outputs),
      );
    }
    if mode == "--moe" {
      return moe::measure(
        device,
        Path::new(model),
        Path::new(samples),
        Path::new(outputs),
      );
    }
  }
  let [device, model_directory, samples_path, output_path] = arguments else {
    return Err(USAGE.into());
  };
  let samples = fs::read(samples_path)?;
  if samples.len() != SAMPLE_COUNT * INPUT_BYTES {
    return Err(format!("Expected {SAMPLE_COUNT} FP16 input rows of {INPUT_BYTES} bytes").into());
  }

  let graph = Graph::open(device, Path::new(model_directory), 1, 1, 0)?;
  let input = graph.bind("hidden", false, INPUT_BYTES)?;
  let output = graph.bind("gate", true, OUTPUT_BYTES)?;
  let mut results = vec![0; SAMPLE_COUNT * OUTPUT_BYTES];
  for (sample, result) in samples
    .chunks_exact(INPUT_BYTES)
    .zip(results.chunks_exact_mut(OUTPUT_BYTES))
  {
    input.write_row(sample)?;
    graph.run()?;
    output.read_row(result)?;
  }

  let mut timings = [Duration::ZERO; TIMED_ROUNDS];
  for elapsed in &mut timings {
    for sample in samples.chunks_exact(INPUT_BYTES) {
      input.write_row(sample)?;
      let start = Instant::now();
      graph.run()?;
      *elapsed += start.elapsed();
    }
  }
  graph.close()?;

  save_results(Path::new(output_path), &results)?;

  let mut report = BufWriter::new(io::stdout().lock());
  writeln!(report, "round,calls,completed_run_us")?;
  for (round, elapsed) in timings.iter().enumerate() {
    let elapsed_us = elapsed.as_secs_f64() * 1_000_000.0;
    writeln!(report, "{},{SAMPLE_COUNT},{elapsed_us:.3}", round + 1)?;
  }
  report.flush()?;
  Ok(())
}

fn main() -> ExitCode {
  specferry_rk1828::runtime::main_entry(USAGE, run)
}

// Run only standalone routing or expert graphs. Scales are supplied by the CPU reference.
fn split(device: &std::ffi::OsStr, dir: &Path, output: &Path) -> Result<(), Box<dyn Error>> {
  use specferry_rk1828::graph::TensorLayout;
  let (kind, n) = dir
    .file_name()
    .and_then(|v| v.to_str())
    .and_then(|s| s.split_once('-'))
    .ok_or("Missing split case")?;
  let rows: u32 = n.parse()?;
  let (mask, width) = match (kind, rows) {
    ("fixed", 1 | 16 | 128) => (255, 2816),
    ("route", 1 | 128) | ("scores8" | "late8", 16 | 128) => (255, 64),
    ("top1" | "norm1", 16) => (1, 16),
    ("top8" | "norm8", 16) => (255, 16),
    ("mask1", 16) => (1, 512),
    ("mask8", 16) => (255, 512),
    ("cast1", 16) => (1, 520),
    ("cast8", 16) => (255, 520),
    ("expand1" | "reduce1", 16) => (1, 64),
    ("expand8" | "reduce8", 16) => (255, 64),
    _ => return Err("Unknown or held split case".into()),
  };
  let fixed = kind == "fixed";
  let read = |name: &str, width: u32| -> Result<Vec<u16>, Box<dyn Error>> {
    let data = fs::read(dir.join(name))?;
    if data.len() != (rows * width * 2) as usize {
      return Err("Wrong input size".into());
    }
    Ok(
      data
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect(),
    )
  };
  let input_width = match kind {
    "mask1" | "mask8" | "expand1" | "expand8" => 16,
    "reduce1" | "reduce8" => 512,
    _ => 2816,
  };
  let hidden = read("hidden.f16", input_width)?;
  let scales = fixed.then(|| read("scales.f16", 64)).transpose()?;
  let g = Graph::open(device, dir, if fixed { 2 } else { 1 }, 1, 0)?;
  if g.core_mask() != mask {
    return Err("Unexpected split graph core mask".into());
  }
  let layout = TensorLayout::Undefined;
  g.bind_fp16_tensor("hidden", false, layout, &[rows, input_width])?
    .write(&hidden)?;
  if let Some(weights) = scales {
    g.bind_fp16_tensor("scales", false, TensorLayout::Undefined, &[rows, 64])?
      .write(&weights)?;
  }
  let result = g.bind_fp16_tensor("result", true, TensorLayout::Undefined, &[rows, width])?;
  let mut values = vec![0u16; (rows * width) as usize];
  for i in 0..4 {
    let start = Instant::now();
    g.run()?;
    let elapsed = start.elapsed();
    result.read(&mut values)?;
    if values.iter().any(|v| v & 0x7c00 == 0x7c00) {
      return Err("Nonfinite result".into());
    }
    let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    if i == 0 {
      save_results(output, &bytes)?
    } else if fs::read(output)? != bytes {
      return Err("Unstable split output".into());
    }
    println!("iteration={i} graph_us={:.3}", elapsed.as_secs_f64() * 1e6);
  }
  g.close()?;
  Ok(())
}
