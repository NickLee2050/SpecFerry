//! Apply the Qwen4 mixer plans directly to ONNX messages, moving large tensors once.
use super::super::graph as rk_graph;
use super::{proto, INT64};
use onnx_protobuf::{GraphProto, ModelProto};
use serde_json::{json, Value};
use specferry_inference::Result;
use std::path::Path;

pub(super) fn load(path: &Path) -> Result<ModelProto> {
  let mut model = proto::load(path)?;
  let graph = model.graph.as_mut().ok_or("Missing ONNX graph")?;
  // Input files can be in different directories. Embed sidecars before moving tensors.
  for tensor in &mut graph.initializer {
    if !tensor.external_data.is_empty() {
      tensor.raw_data =
        proto::external(tensor, path.parent().ok_or("Missing ONNX directory")?, None)?;
      tensor.external_data.clear();
      tensor.data_location = Default::default();
    }
  }
  Ok(model)
}

fn ports(graph: &GraphProto) -> Value {
  let inputs: Vec<_> = graph.input.iter().map(proto::port).collect();
  let outputs: Vec<_> = graph.output.iter().map(proto::port).collect();
  json!({"inputs":inputs, "outputs":outputs})
}

pub(super) fn resize(path: &Path, rows: usize, stage: &str) -> Result<ModelProto> {
  let mut model = load(path)?;
  let graph = model.graph.as_mut().unwrap();
  let mut shapes = json!({});
  for t in &graph.initializer {
    if !t.name.ends_with("_lane_shape") && !t.name.ends_with("_row_shape") {
      continue;
    }
    if t.data_type != INT64 || t.raw_data.len() % 8 != 0 {
      return Err("Invalid Qwen4 reshape tensor".into());
    }
    let dims = if t.raw_data.is_empty() {
      t.int64_data.clone()
    } else {
      t.raw_data
        .chunks_exact(8)
        .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
        .collect()
    };
    if t.dims != [dims.len() as i64] {
      return Err("Expected a vector of Qwen4 reshape dimensions".into());
    }
    shapes[&t.name] = json!(dims);
  }
  let changes = rk_graph::run(json!({"action":"resize","stage":stage,"rows":rows,
    "ports":ports(graph),"shapes":shapes}))?;
  graph.value_info.clear();
  for p in graph.input.iter_mut().chain(&mut graph.output) {
    let t = p.type_.mut_or_insert_default().mut_tensor_type();
    t.shape.mut_or_insert_default().dim[1].set_dim_value(rows as i64);
  }
  for t in &mut graph.initializer {
    if let Some(value) = changes.get(&t.name) {
      let dims: Vec<i64> = serde_json::from_value(value.clone())?;
      t.int64_data.clear();
      t.raw_data = dims.into_iter().flat_map(i64::to_le_bytes).collect();
    }
  }
  Ok(model)
}

fn connect(pre: &mut GraphProto, post: &GraphProto, core: Option<&mut GraphProto>) -> Result<()> {
  let router: Vec<_> = post
    .node
    .iter()
    .filter(|n| n.op_type == "exUnifiedMoE")
    .map(|n| {
      let mut attrs = json!({});
      for attr in &n.attribute {
        attrs[&attr.name] = json!(attr.i);
      }
      (&n.domain, attrs)
    })
    .collect();
  let aliases = rk_graph::run(json!({"action":"join","pre":ports(pre),"post":ports(post),
    "router":router,"core":core.as_deref().map(ports)}))?;
  let middle = core.unwrap_or(pre);
  for name in middle
    .node
    .iter_mut()
    .flat_map(|n| n.input.iter_mut().chain(&mut n.output))
    .chain(middle.output.iter_mut().map(|p| &mut p.name))
  {
    if let Some(new) = aliases.get(name.as_str()).and_then(Value::as_str) {
      *name = new.to_owned();
    }
  }
  Ok(())
}

pub(super) fn join_delta(post: &Path, pre: &Path) -> Result<ModelProto> {
  let mut model = load(post)?;
  let mut pre = load(pre)?;
  if model.ir_version != pre.ir_version
    || pre
      .opset_import
      .iter()
      .any(|s| !model.opset_import.contains(s))
  {
    return Err("Incompatible ONNX versions for the two DeltaNet graphs".into());
  }
  let mut projection = pre.graph.take().unwrap();
  let graph = model.graph.as_mut().unwrap();
  connect(&mut projection, graph, None)?;
  graph.node.extend(projection.node);
  graph.initializer.extend(projection.initializer);
  graph.output.extend(projection.output);
  Ok(model)
}

pub(super) fn join_attention(
  source: &Path,
  pre: &Path,
  post: &Path,
  layer: usize,
  rows: usize,
) -> Result<ModelProto> {
  let mut pre = resize(pre, rows, "pre")?.graph.take().unwrap();
  let mut core = load(source)?.graph.take().unwrap();
  let mut model = resize(post, rows, "post")?;
  let graph = model.graph.as_mut().unwrap();
  connect(&mut pre, graph, Some(&mut core))?;
  // Residual still consumes the original hidden input. Preserve both mixer reductions.
  graph.name = format!("Qwen4Layer{layer:02}CausalM{rows}");
  graph.input = pre.input;
  graph.input.extend(core.input.into_iter().skip(1));
  graph.output.extend(core.output.into_iter().skip(1));
  graph.initializer.extend(pre.initializer);
  graph.initializer.extend(core.initializer);
  pre.node.extend(core.node);
  pre.node.append(&mut graph.node);
  graph.node = pre.node;
  Ok(model)
}
