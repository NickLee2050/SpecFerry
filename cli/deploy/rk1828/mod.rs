//! Host-side RK1828 graph export and independent reference checks.
mod dense;
mod export;
mod graph;
mod layers;
mod oracle;
mod packed;
mod qwen;
mod reference;
mod topology;
mod worker;

use crate::common::Report;
pub(super) use reference::QWEN4_REVISION;
use serde::Deserialize;
use serde_json::{json, Value};
use specferry_inference::Result;
use std::path::Path;
use worker::Worker;

#[derive(Deserialize)]
#[serde(
  tag = "task",
  content = "request",
  rename_all = "kebab-case",
  deny_unknown_fields
)]
enum Task {
  Dense(Value),
  Export(Value),
  Onnx(Value),
  Graph(Value),
  Reference(Value),
  Qwen(qwen::Request),
  Layers(layers::Request),
  Oracle(oracle::Request),
}

impl Task {
  // A Python callback may only perform a native operation, never dispatch another batch.
  fn native(self) -> Result<Value> {
    match self {
      Self::Dense(v) => dense::run(v),
      Self::Export(v) => export::run(v),
      Self::Onnx(v) => topology::run(v),
      Self::Graph(v) => graph::run(v),
      Self::Reference(v) => reference::run(v),
      _ => Err("Unexpected worker callback".into()),
    }
  }

  fn execute(self, worker: &mut Worker) -> Result<Value> {
    match self {
      Self::Qwen(r) => r.run(worker),
      Self::Layers(r) => r.run(worker),
      Self::Oracle(r) => r.run(worker),
      native => native.native(),
    }
  }
}

pub(super) fn run(root: &Path) -> Result<Report> {
  let input: Value = serde_json::from_reader(std::io::stdin().lock())?;
  let mut worker = Worker::new(root);
  let mut report = Report::new(&["result"]);
  if input.is_array() {
    let batch: Vec<Value> = serde_json::from_value(input)?;
    if batch.is_empty() {
      return Err("Empty request batch".into());
    }
    for (index, task) in batch.into_iter().enumerate() {
      let number = index + 1;
      let run = || -> Result<Value> { serde_json::from_value::<Task>(task)?.execute(&mut worker) };
      match run() {
        Ok(result) => report.rows.push(json!({"index":number,"result":result})),
        Err(e) => {
          report.errors.push(format!("Request {number}: {e}"));
          report
            .rows
            .push(json!({"index":number,"result":null,"error":e.to_string()}));
        }
      }
    }
    report.summary["adapter_starts"] = json!(worker.starts);
  } else {
    let result = serde_json::from_value::<Task>(input)?.execute(&mut worker)?;
    report.rows.push(json!({"result":result}));
  }
  Ok(report)
}

// A remote package owns all outputs. Never accept an arbitrary planner or reference
// action here: those may edit existing files or invoke a user-selected runner.
pub(crate) fn remote_request(path: &Path, model: &str) -> Result<Value> {
  use std::path::Component;
  #[derive(Deserialize)]
  #[serde(deny_unknown_fields)]
  struct ExportBatch {
    model: String,
    tasks: Vec<Value>,
  }
  let entry: ExportBatch = serde_json::from_slice(&std::fs::read(path)?)?;
  if entry.model != model {
    return Err("Export model does not match catalog request".into());
  }
  let mut tasks = entry.tasks;
  let mut outputs = Vec::<std::path::PathBuf>::new();
  if tasks.is_empty() {
    return Err("Empty export batch".into());
  }
  for item in &mut tasks {
    let r = item.get_mut("request").ok_or("Missing request")?;
    let output = r["output"].as_str().ok_or("Missing output")?;
    if output.is_empty()
      || !Path::new(output)
        .components()
        .all(|c| matches!(c, Component::Normal(_)))
      || Path::new(output).starts_with("payload.tsv")
      || outputs
        .iter()
        .any(|p| p.starts_with(output) || Path::new(output).starts_with(p))
    {
      return Err("Expected relative output inside the package".into());
    }
    outputs.push(output.into());
    r["output"] = json!(Path::new("package").join(output));
    if r["action"] == "delta-chunk" {
      if r.get("model").is_some() && r["model"] != model {
        return Err("DeltaNet recipe conflicts with selected model".into());
      }
      r["model"] = json!(model);
    }
    match serde_json::from_value::<Task>(item.clone())? {
      Task::Layers(l) => {
        l.plan()?;
      }
      Task::Qwen(qwen::Request::Context { check: true, .. }) => {
        return Err("Expected a file export".into())
      }
      Task::Qwen(_) => {}
      _ => return Err("Expected qwen or layers export".into()),
    }
  }
  Ok(Value::Array(tasks))
}

#[test]
fn export_request_uses_script_budgets_without_requiring_a_script() {
  use clap::Parser;
  let args = [
    "specferry",
    "compile",
    "model",
    "--export-request",
    "export.json",
    "--memory-mib",
    "4096",
    "--scratch-mib",
    "512",
    "--package-mib",
    "64",
  ];
  assert!(crate::Cli::try_parse_from(args).is_ok());
  assert!(crate::Cli::try_parse_from(args.into_iter().chain(["--script", "other"])).is_err());
}
