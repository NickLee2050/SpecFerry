//! Explicit NBG compatibility control. Preserve every upload/run/read sequence.
#[path = "../../../support/np101/mod.rs"]
mod support;

use specferry_inference::{
  artifacts::write_json,
  fp16,
  sdk_timing::{SdkScope, SdkTimings},
};
use specferry_np101::api::*;
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "usage: np101_compiled_graph_check FIXTURE OUTPUT [12]";
const LIMIT: usize = 32 << 20;

struct Port {
  name: String,
  spec: TensorSpec,
  atol: f64,
  rtol: f64,
}

struct Case {
  inputs: Vec<Vec<u8>>,
  expected: Vec<Vec<u8>>,
}

struct Fixture {
  graph: CompiledGraphSpec,
  outputs: Vec<Port>,
  cases: Vec<Case>,
}

struct Fields<'a>(std::str::SplitAsciiWhitespace<'a>);

impl Fields<'_> {
  fn next<T: std::str::FromStr>(&mut self) -> Result<T> {
    self
      .0
      .next()
      .and_then(|s| s.parse().ok())
      .ok_or_else(|| "invalid or missing graph fixture field".into())
  }

  fn ports(&mut self, count: usize, output: bool) -> Result<Vec<Port>> {
    let mut seen = BTreeSet::new();
    let mut ports = Vec::new();
    for _ in 0..count {
      let name: String = self.next()?;
      let dtype = parse_dtype(&self.next::<String>()?)?;
      let rank = self.next::<usize>()?;
      if !name
        .bytes()
        .all(|c| c.is_ascii_alphanumeric() || b"_.".contains(&c))
        || !seen.insert(name.clone())
        || !(1..=3).contains(&rank)
      {
        return Err("invalid or duplicate compiled graph port".into());
      }
      let shape = (0..rank)
        .map(|_| self.next::<usize>())
        .collect::<Result<Vec<_>>>()?;
      let spec = TensorSpec::new(dtype, shape);
      if spec.bytes()? > 1 << 20
        || !(matches!(dtype, DataType::Float16 | DataType::Float32)
          || !output && dtype == DataType::Int32)
      {
        return Err("invalid bounded compiled graph shape or dtype".into());
      }
      let (atol, rtol) = if output {
        (self.next::<f64>()?, self.next::<f64>()?)
      } else {
        (0.0, 0.0)
      };
      if !atol.is_finite() || !rtol.is_finite() || atol < 0.0 || rtol < 0.0 {
        return Err("invalid output tolerance".into());
      }
      ports.push(Port {
        name,
        spec,
        atol,
        rtol,
      });
    }
    Ok(ports)
  }
}

impl Fixture {
  fn load(root: &Path) -> Result<Self> {
    let text = fs::read_to_string(root.join("contract.txt"))?;
    let mut fields = Fields(text.split_ascii_whitespace());
    let graph_version = [fields.next()?, fields.next()?, fields.next()?];
    let constant_bytes = fields.next()?;
    let (count, n, m) = (fields.next()?, fields.next()?, fields.next()?);
    if graph_version[0] == 0
      || !(1..=LIMIT).contains(&constant_bytes)
      || !(1..=3usize).contains(&count)
      || !(1..=5).contains(&n)
      || !(1..=3).contains(&m)
    {
      return Err("invalid bounded compiled graph contract".into());
    }
    let inputs = fields.ports(n, false)?;
    let outputs = fields.ports(m, true)?;
    if fields.0.next().is_some() {
      return Err("invalid compiled graph contract suffix".into());
    }
    let path = root.join("model.nb");
    let metadata = path.symlink_metadata()?;
    if !metadata.is_file() || !(1..=LIMIT as u64).contains(&metadata.len()) {
      return Err("invalid bounded NBG file".into());
    }
    let graph = CompiledGraphSpec {
      path,
      graph_version,
      constant_bytes,
      inputs: inputs.iter().map(|port| port.spec).collect(),
      outputs: outputs.iter().map(|port| port.spec).collect(),
    };
    let mut cases = Vec::new();
    for case in 0..count {
      let directory = root.join(format!("case{case}"));
      let read = |prefix: &str, ports: &[Port]| -> Result<Vec<Vec<u8>>> {
        ports
          .iter()
          .map(|port| {
            let name = format!("{prefix}.{}.bin", port.name);
            support::fixture::read_bytes(&directory, name, port.spec.bytes()?)
          })
          .collect()
      };
      cases.push(Case {
        inputs: read("input", &inputs)?,
        expected: read("expected", &outputs)?,
      });
    }
    Ok(Self {
      graph,
      outputs,
      cases,
    })
  }
}

fn compare(port: &Port, actual: &[u8], expected: &[u8]) -> Result<(f64, usize)> {
  if actual.len() != expected.len() || actual.len() != port.spec.bytes()? {
    return Err("compiled graph readback byte count differs".into());
  }
  let width = dtype_bytes(port.spec.dtype);
  let decode = |bytes: &[u8]| -> Result<f64> {
    Ok(f64::from(if width == 4 {
      f32::from_le_bytes(bytes.try_into()?)
    } else {
      fp16::to_float(u16::from_le_bytes(bytes.try_into()?))
    }))
  };
  let (mut maximum, mut failed) = (0f64, 0usize);
  for (actual, expected) in actual.chunks_exact(width).zip(expected.chunks_exact(width)) {
    let (value, reference) = (decode(actual)?, decode(expected)?);
    let error = (value - reference).abs();
    maximum = maximum.max(error);
    if !value.is_finite()
      || !reference.is_finite()
      || error > port.atol + port.rtol * reference.abs()
    {
      failed += 1;
    }
  }
  Ok((maximum, failed))
}

fn trace(file: &mut File, event: &str, run: usize, case: usize, status: &str) -> Result<()> {
  let mut t = libc::timespec {
    tv_sec: 0,
    tv_nsec: 0,
  };
  if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) } != 0 {
    return Err(std::io::Error::last_os_error().into());
  }
  writeln!(
    file,
    "{event}\t{}\t{case}\t{}.{:09}\t{status}",
    run + 1,
    t.tv_sec,
    t.tv_nsec
  )?;
  file.flush()?;
  Ok(())
}

fn run(fixture: Fixture, directory: &Path, repeat: bool) -> Result<bool> {
  let count = fixture.cases.len();
  if repeat && count != 3 {
    return Err("alternating control requires three input cases".into());
  }
  let runs = if repeat { 12 } else { count };
  fs::create_dir_all(directory)?;
  let timing = SdkTimings::open(directory)?;
  let mut calls = File::create_new(directory.join("rungraph-calls.tsv"))?;
  let mut numerical = File::create_new(directory.join("numerical.tsv"))?;
  writeln!(calls, "event\tsequence\tcase\tmonotonic_seconds\tstatus")?;
  writeln!(
    numerical,
    "run\tcase\toutput\telements\tmax_abs_error\tfailed"
  )?;
  println!("phase=CreateContext");
  let start = Instant::now();
  let budget = MemoryBudget::default();
  let context = Context::new(budget.clone())?;
  let spec = &fixture.graph;
  let graph = GraphBuilder::new(&context, spec.inputs.len() + spec.outputs.len(), 1, None)?;
  let inputs = spec
    .inputs
    .iter()
    .map(|&spec| graph.tensor(spec))
    .collect::<Result<Vec<_>>>()?;
  let outputs = graph.compiled(spec, &inputs, &[])?;
  let (mut upload_s, mut read_s, mut graph_s) = (0.0, 0.0, 0.0);
  let mut upload = |index: usize| -> Result<()> {
    let start = Instant::now();
    for (tensor, data) in inputs.iter().zip(&fixture.cases[index].inputs) {
      upload_tensor(&graph.graph, tensor.id, data)?;
    }
    upload_s += start.elapsed().as_secs_f64();
    Ok(())
  };
  upload(0)?;
  println!("phase=SetupVerify");
  graph.compile(&inputs, &outputs)?;
  let prepare_s = start.elapsed().as_secs_f64();
  let mut passed = true;
  let mut completed = 0;
  for iteration in 0..runs {
    let index = iteration % count;
    let _request = SdkScope::new("request", &format!("run.{iteration}"));
    println!("phase=run.{iteration}.upload");
    upload(index)?;
    println!("phase=run.{iteration}.RunGraph");
    trace(&mut calls, "begin", iteration, index, "pending")?;
    let start = Instant::now();
    let status = graph.graph.run_status()?;
    graph_s += start.elapsed().as_secs_f64();
    trace(&mut calls, "end", iteration, index, &status.to_string())?;
    if status != 0 {
      return Err(format!("RunGraph failed: SDK status={status}").into());
    }
    println!("phase=run.{iteration}.readback");
    for (slot, tensor) in outputs.iter().enumerate() {
      let start = Instant::now();
      let actual = read_tensor(&graph.graph, tensor.id, TensorReadback::MappedHost)?;
      read_s += start.elapsed().as_secs_f64();
      let port = &fixture.outputs[slot];
      let (error, failed) = compare(port, &actual, &fixture.cases[index].expected[slot])?;
      let name = &port.name;
      let elements = port.spec.elements()?;
      writeln!(
        numerical,
        "{iteration}\t{index}\t{name}\t{elements}\t{error}\t{failed}"
      )?;
      if failed > 0 || iteration + count >= runs {
        fs::write(directory.join(format!("case{index}.{name}.bin")), actual)?;
      }
      passed &= failed == 0;
    }
    completed += 1;
    if !passed {
      break;
    }
  }
  println!("phase=ReleaseGraph_ReleaseContext");
  let start = Instant::now();
  drop(graph);
  context.close()?;
  let release_s = start.elapsed().as_secs_f64();
  timing.flush()?;
  if budget.live(true) != 0 || budget.live(false) != 0 {
    return Err("application payload remained after release".into());
  }
  write_json(
    &directory.join("execution.json"),
    &serde_json::json!({
      "numerical_passed":passed, "released":true, "requested_runs":runs, "completed_runs":completed,
      "const_peak_bytes":budget.peak(true), "nonconst_peak_bytes":budget.peak(false),
      "const_live_bytes":0, "nonconst_live_bytes":0,
      "preparation_seconds":prepare_s, "upload_seconds":upload_s, "graph_seconds":graph_s,
      "readback_seconds":read_s, "release_seconds":release_s,
    }),
  )?;
  println!(
    "phase={}",
    if passed {
      "complete"
    } else {
      "numerical_failure"
    }
  );
  Ok(passed)
}

fn main() -> ExitCode {
  let args = std::env::args_os().skip(1).collect::<Vec<_>>();
  if args.len() == 1 && args[0] == "--help" {
    println!("{USAGE}");
    return ExitCode::SUCCESS;
  }
  if args.len() != 2 && !(args.len() == 3 && args[2] == "12") {
    eprintln!("{USAGE}");
    return ExitCode::from(2);
  }
  let result = Fixture::load(Path::new(&args[0]))
    .and_then(|fixture| run(fixture, Path::new(&args[1]), args.len() == 3));
  match result {
    Ok(true) => ExitCode::SUCCESS,
    Ok(false) => ExitCode::from(3),
    Err(error) => {
      eprintln!("{error}");
      ExitCode::FAILURE
    }
  }
}
