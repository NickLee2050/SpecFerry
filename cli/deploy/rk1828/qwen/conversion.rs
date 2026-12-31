//! Native graph publication. Only ONNX's checker and the vendor converter run externally.
use super::super::{export, graph, topology, Worker};
use serde::Deserialize;
use serde_json::{json, Value};
use specferry_inference::Result;
use std::{fs, path::Path};

type Port = (String, i32);

#[derive(Deserialize)]
pub(super) struct Ports {
  inputs: Vec<Port>,
  outputs: Vec<Port>,
}

fn attributes(items: &[Port], fp16: bool) -> Result<Vec<Value>> {
  items
    .iter()
    .map(|(name, id)| {
      let dtype = match if fp16 { 10 } else { *id } {
        1 => "float32",
        2 => "uint8",
        3 => "int8",
        4 => "uint16",
        5 => "int16",
        6 => "int32",
        7 => "int64",
        9 => "bool",
        10 => "float16",
        11 => "float64",
        12 => "uint32",
        13 => "uint64",
        _ => return Err(format!("Unsupported ONNX data type {id} for {name}").into()),
      };
      Ok(json!([name,{"dtype":dtype}]))
    })
    .collect()
}

pub(super) fn check(worker: &mut Worker, source: &Path) -> Result<()> {
  worker.call(
    "common.onnx_tools",
    json!({"source":source,"action":"check"}),
  )?;
  Ok(())
}

/// Check the staged protobuf before making it visible. Never overwrite a prior export.
pub(super) fn publish(worker: &mut Worker, output: &Path, mut edit: Value) -> Result<Ports> {
  if output.try_exists()? {
    return Err(format!("{} already exists", output.display()).into());
  }
  let dir = output
    .parent()
    .filter(|p| !p.as_os_str().is_empty())
    .unwrap_or(Path::new("."));
  let temp = tempfile::tempdir_in(dir)?;
  let graph = temp.path().join("model.onnx");
  edit["output"] = json!(graph);
  let ports = serde_json::from_value(topology::run(edit)?)?;
  check(worker, &graph)?;
  fs::hard_link(&graph, output)?;
  Ok(ports)
}

pub(super) struct Conversion<'a> {
  pub cores: usize,
  pub precision: Option<&'a str>,
  pub fp16: bool,
  pub moe: Option<bool>,
  pub verbose: bool,
}

impl Conversion<'_> {
  pub fn run(&self, worker: &mut Worker, source: &Path, dir: &Path, ports: &Ports) -> Result<()> {
    let config = export::run(
      json!({"action":"config","cores":self.cores,"precision":self.precision,
      "enable_moe_tc":self.moe}),
    )?;
    worker.convert(
      json!({"source":source.canonicalize()?,"directory":dir.canonicalize()?,
      "inputs":attributes(&ports.inputs,self.fp16)?,"outputs":attributes(&ports.outputs,self.fp16)?,
      "config":config,"verbose":self.verbose,"quantize":self.precision.is_some()}),
    )?;
    export::run(json!({"action":"record","directory":dir}))?;
    Ok(())
  }
}

pub(super) fn graph_file(worker: &mut Worker, source: &Path) -> Result<Ports> {
  check(worker, source)?;
  Ok(serde_json::from_value(topology::inspect(source)?)?)
}

pub(super) fn fp16_compile(
  worker: &mut Worker,
  source: &Path,
  dir: &Path,
  precision: &str,
  moe: Option<bool>,
) -> Result<()> {
  let ports = serde_json::from_value(topology::inspect(source)?)?;
  fs::create_dir(dir)?;
  Conversion {
    cores: 1,
    precision: Some(precision),
    fp16: true,
    moe,
    verbose: false,
  }
  .run(worker, source, dir, &ports)
}

const DELTA: Conversion<'static> = Conversion {
  cores: 1,
  precision: Some("w8a16"),
  fp16: true,
  moe: Some(false),
  verbose: true,
};

pub(super) fn pair(
  worker: &mut Worker,
  source: &Path,
  dir: &Path,
  layer: usize,
  compile: bool,
) -> Result<Value> {
  let root = source.canonicalize()?;
  let [post, pre]: [std::path::PathBuf; 2] = serde_json::from_value(graph::run(
    json!({"action":"delta-pair","source":root,"layer":layer}),
  )?)?;
  let output = dir.join("model.onnx");
  let stage = crate::deploy::publish(dir, |staging| {
    let file = staging.join("model.onnx");
    let ports = publish(
      worker,
      &file,
      json!({"action":"join-delta","source":post,"pre":pre}),
    )?;
    let names = |entries: &[Port]| entries.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>();
    graph::run(
      json!({"action":"delta-record","source":root,"output":staging,
      "record":{"kind":"pair","layer":layer,"inputs":names(&ports.inputs),
        "outputs":names(&ports.outputs)}}),
    )?;
    if compile {
      let target = staging.join("w8a16");
      fs::create_dir(&target)?;
      DELTA.run(worker, &file, &target, &ports)?;
    }
    Ok(json!({"output":output}))
  })?;
  Ok(stage)
}

pub(super) fn block(worker: &mut Worker, source: &Path, dir: &Path, post: bool) -> Result<Value> {
  let source = source.canonicalize()?;
  let stage = if post { "post" } else { "pre" };
  crate::deploy::publish(dir, |staging| {
    let file = staging.join(format!("{stage}.onnx"));
    let ports = publish(
      worker,
      &file,
      json!({"action":"resize-mixer","source":source,
      "stage":stage,"rows":8}),
    )?;
    let target = staging.join(stage);
    fs::create_dir(&target)?;
    DELTA.run(worker, &file, &target, &ports)?;
    if !post {
      // The M1 gate preserves the low-end saturation of the original graph.
      let gate = staging.join("gate.onnx");
      worker.call(
        "common.onnx_tools",
        json!({"action":"gate","source":source,"output":gate}),
      )?;
      let target = staging.join("gate");
      fs::create_dir(&target)?;
      DELTA.run(
        worker,
        &gate,
        &target,
        &serde_json::from_value(topology::inspect(&gate)?)?,
      )?;
    }
    graph::run(
      json!({"action":"delta-record","source":source,"output":staging,
      "record":{"kind":"prefill","stage":stage}}),
    )?;
    Ok(json!({"output":dir}))
  })
}

#[test]
fn mixed_state_and_explicit_fp16_ports_are_distinct() -> Result<()> {
  let ports = [
    ("state".to_owned(), 1),
    ("row".to_owned(), 10),
    ("slot".to_owned(), 6),
  ];
  let attrs = attributes(&ports, false)?;
  assert_eq!(attrs[0][1]["dtype"], "float32");
  assert_eq!(attrs[1][1]["dtype"], "float16");
  assert_eq!(attrs[2][1]["dtype"], "int32");
  assert_eq!(attributes(&ports, true)?[0][1]["dtype"], "float16");
  Ok(())
}
