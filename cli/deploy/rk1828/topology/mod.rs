//! RK graph construction and edits. Protobuf preserves SDK extensions on retained nodes.
mod attention;
mod delta;
mod expert;
mod mixers;
mod proto;
pub(super) use proto::{context, current_rows, inspect};
mod qwen35_rk;
mod routing;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use specferry_inference::text::{Family, QWEN35_08B};
use specferry_inference::Result;
use std::path::PathBuf;

const FLOAT: i32 = 1;
const INT32: i32 = 6;
const INT64: i32 = 7;
const HALF: i32 = 10;

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "kebab-case", deny_unknown_fields)]
enum Request {
  Delta {
    width: usize,
    shape: delta::Geometry,
    weights: Option<PathBuf>,
    output: PathBuf,
  },
  SharedExpert {
    checkpoint: PathBuf,
    part: expert::Part,
    batch: usize,
    rows: usize,
    cores: usize,
    samples: Option<PathBuf>,
    output: PathBuf,
  },
  Embedding {
    table: PathBuf,
    index: usize,
    output: PathBuf,
  },
  Vocabulary {
    source: PathBuf,
    table: PathBuf,
    output: PathBuf,
  },
  History {
    source: PathBuf,
    output: PathBuf,
  },
  Widen {
    source: PathBuf,
    output: PathBuf,
    capacity: usize,
  },
  Context {
    inputs: Vec<Value>,
    outputs: Vec<Value>,
    capacity: usize,
  },
  Attention {
    source: PathBuf,
    output: PathBuf,
    edit: attention::Action,
  },
  SeparateResiduals {
    source: PathBuf,
    output: PathBuf,
  },
  ResizeMixer {
    source: PathBuf,
    output: PathBuf,
    rows: usize,
    stage: String,
  },
  JoinDelta {
    source: PathBuf,
    pre: PathBuf,
    output: PathBuf,
  },
  JoinAttention {
    source: PathBuf,
    pre: PathBuf,
    post: PathBuf,
    output: PathBuf,
    layer: usize,
    rows: usize,
  },
  ValidateRouters {
    source: PathBuf,
    start: usize,
    end: usize,
  },
  SplitRouters {
    source: PathBuf,
    output: PathBuf,
    start: usize,
    end: usize,
  },
}

pub(super) fn run(value: Value) -> Result<Value> {
  proto::execute(serde_json::from_value(value)?)
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Graph {
  inputs: Vec<Value>,
  outputs: Vec<Value>,
  constants: Vec<Value>,
  nodes: Vec<Node>,
}

#[derive(Clone, Serialize, Deserialize)]
struct Node {
  #[serde(default, skip_serializing_if = "Option::is_none")]
  origin: Option<usize>,
  op: String,
  inputs: Vec<String>,
  outputs: Vec<String>,
  name: String,
  attrs: Value,
}

impl Graph {
  fn input(&mut self, name: &str, dtype: i32, dims: &[usize]) {
    self.inputs.push(json!([name, dtype, dims]))
  }
  fn output(&mut self, name: &str, dtype: i32, dims: &[usize]) {
    self.outputs.push(json!([name, dtype, dims]))
  }
  fn weight(&mut self, name: &str, key: &str, wide: bool) {
    self
      .constants
      .push(json!({"name":name,"source":key,"wide":wide}));
  }
  fn constant(&mut self, name: &str, dtype: &str, value: impl Serialize) {
    self
      .constants
      .push(json!({"name":name,"dtype":dtype,"value":value}));
  }
  fn emit(&mut self, op: &str, inputs: &[&str], outputs: &[&str], name: &str, attrs: Value) {
    self.nodes.push(Node {
      origin: None,
      op: op.into(),
      inputs: inputs.iter().map(|s| s.to_string()).collect(),
      outputs: outputs.iter().map(|s| s.to_string()).collect(),
      name: name.into(),
      attrs,
    })
  }
  fn node(&mut self, op: &str, inputs: &[&str], name: &str, attrs: Value) {
    self.emit(op, inputs, &[name], name, attrs)
  }
  fn op(&mut self, op: &str, inputs: &[&str], name: &str) {
    self.node(op, inputs, name, json!({}))
  }
  fn cast(&mut self, x: &str, name: &str, dtype: i32) {
    self.node("Cast", &[x], name, json!({"to":dtype}))
  }
}
