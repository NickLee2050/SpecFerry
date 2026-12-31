//! Convert validated static Gemma graphs to the exact profiles accepted by the runner.
use onnx_protobuf::{ModelProto, ValueInfoProto};
use serde_json::Value;
use specferry_inference::Result;
use std::collections::BTreeSet;

fn symbolic(port: &mut ValueInfoProto, expected: &[i64], axis: usize, label: &str) -> Result<()> {
  let tensor = port.type_.mut_or_insert_default().mut_tensor_type();
  let shape = &mut tensor.shape.mut_or_insert_default().dim;
  if !shape
    .iter()
    .map(|d| d.dim_value())
    .eq(expected.iter().copied())
  {
    return Err(format!("Unexpected static dimensions for {}", port.name).into());
  }
  shape[axis].set_dim_param(label.into());
  Ok(())
}

pub(super) fn dynamic(model: &mut ModelProto, shapes: &Value) -> Result<()> {
  let [[step, old], [wide, past]]: [[Vec<i64>; 2]; 2] = serde_json::from_value(shapes.clone())?;
  let ([1, 128, features], [1, heads, history, width]) = (wide.as_slice(), past.as_slice()) else {
    return Err("Expected the packed M128 profile".into());
  };
  if *history <= 0 || step != [1, 1, *features] || old != [1, *heads, history + 127, *width] {
    return Err("Incompatible M1 and M128 history lengths".into());
  }
  let graph = model.graph.as_mut().ok_or("Missing Gemma graph")?;
  let ([bundle, cache], [result]) = (graph.input.as_mut_slice(), graph.output.as_mut_slice())
  else {
    return Err("Expected two inputs and one output".into());
  };
  if bundle.name != "bundle" || cache.name != "history" || result.name != "result" {
    return Err("Unexpected Gemma packed ports".into());
  }
  let hidden = features - 2 * width - history - 128;
  if hidden <= 0 {
    return Err("Invalid packed row width".into());
  }
  symbolic(bundle, &wide, 1, "rows")?;
  symbolic(cache, &past, 2, "past")?;
  // The result packs one fresh key and value per head after the hidden row.
  symbolic(result, &[1, 128, hidden + heads * width], 1, "rows")?;
  dynamic_rows(graph)
}

// Profiles are produced by Graph::plan. Check each port against the concrete export
// before relaxing its dimensions. Never make head count or hidden width dynamic.
pub(super) fn history(model: &mut ModelProto, profiles: &Value) -> Result<()> {
  let profiles: Vec<Vec<Vec<i64>>> = serde_json::from_value(profiles.clone())?;
  let largest = profiles.last().ok_or("Missing dynamic profiles")?;
  let graph = model.graph.as_mut().ok_or("Missing Gemma graph")?;
  if profiles.len() < 2 || profiles.iter().any(|p| p.len() != graph.input.len()) {
    return Err("Unexpected dynamic input count".into());
  }
  // All ports carrying a shared symbolic dimension must agree even in the
  // smaller profiles. A valid trace of the largest shape cannot establish that.
  for profile in &profiles {
    let mut rows = None;
    let mut capacity = None;
    for (port, dims) in graph.input.iter().zip(profile) {
      let (axis, expected) = match port.name.as_str() {
        "hidden" | "bundle" | "cos" | "sin" | "ple" => (1, &mut rows),
        "residual" | "scales" => (0, &mut rows),
        "key" | "value" => (2, &mut capacity),
        "mask" => {
          if dims.get(3) != capacity.as_ref() {
            return Err("Mask and KV capacity disagree".into());
          }
          (2, &mut rows)
        }
        "history" => continue,
        _ => return Err("Unexpected dynamic Gemma input".into()),
      };
      let value = *dims.get(axis).ok_or("Missing Gemma profile axis")?;
      if *expected.get_or_insert(value) != value {
        return Err("Inconsistent Gemma profile axes".into());
      }
    }
  }
  let mut dynamic = false;
  for (i, port) in graph.input.iter_mut().enumerate() {
    let axes = &mut port
      .type_
      .mut_or_insert_default()
      .mut_tensor_type()
      .shape
      .mut_or_insert_default()
      .dim;
    if !axes
      .iter()
      .map(|d| d.dim_value())
      .eq(largest[i].iter().copied())
      || profiles
        .iter()
        .any(|p| p[i].len() != axes.len() || p[i].iter().any(|&d| d <= 0))
    {
      return Err(format!("Unexpected profile for {}", port.name).into());
    }
    for (axis, dim) in axes.iter_mut().enumerate() {
      if profiles.iter().all(|p| p[i][axis] == largest[i][axis]) {
        continue;
      }
      let label = match (port.name.as_str(), axis) {
        ("bundle", 2) => "fields",
        ("history", 2) => "past",
        ("key" | "value", 2) | ("mask", 3) => "capacity",
        ("mask", 2)
        | ("bundle" | "hidden" | "cos" | "sin" | "ple", 1)
        | ("residual" | "scales", 0) => {
          if largest[i][axis] != 128 {
            return Err("Expected a traced M128 row axis".into());
          }
          dynamic = true;
          "rows"
        }
        _ => return Err(format!("Unsupported dynamic axis {axis} of {}", port.name).into()),
      };
      dim.set_dim_param(label.into());
    }
  }
  graph.value_info.clear();
  if dynamic {
    for port in &mut graph.output {
      let axes = &mut port
        .type_
        .mut_or_insert_default()
        .mut_tensor_type()
        .shape
        .mut_or_insert_default()
        .dim;
      let axis = match port.name.as_str() {
        "scores" | "residual" => 0,
        "result" if axes.len() == 2 => 0,
        "kv" | "result" => 1,
        _ => return Err("Unexpected dynamic output".into()),
      };
      axes
        .get_mut(axis)
        .filter(|d| d.dim_value() == 128)
        .ok_or("Unexpected output row count")?
        .set_dim_param("rows".into());
    }
    dynamic_rows(graph)?;
  }
  Ok(())
}

fn dynamic_rows(graph: &mut onnx_protobuf::GraphProto) -> Result<()> {
  // M128 is distinct from all head and feature widths in these Gemma layouts.
  // Never rewrite a constant used as actual data or a different operator's input.
  let mut shapes = BTreeSet::new();
  let mut others = BTreeSet::new();
  for node in &graph.node {
    for (i, name) in node.input.iter().enumerate() {
      if node.op_type == "Reshape" && i == 1 {
        shapes.insert(name);
      } else {
        others.insert(name);
      }
    }
  }
  for tensor in &mut graph.initializer {
    if !shapes.remove(&tensor.name) {
      continue;
    }
    if tensor.data_type != crate::deploy::onnx::I64
      || tensor.dims.len() != 1
      || tensor.dims[0] <= 0
      || !tensor.int64_data.is_empty()
      || tensor.dims[0] as usize != tensor.raw_data.len() / 8
      || tensor.raw_data.len() % 8 != 0
    {
      return Err("Expected a packed INT64 reshape constant".into());
    }
    let mut changed = false;
    for raw in tensor.raw_data.chunks_exact_mut(8) {
      let value = i64::from_le_bytes((&*raw).try_into()?);
      if value == 128 {
        if changed || others.contains(&tensor.name) {
          return Err("Ambiguous row axis".into());
        }
        raw.copy_from_slice(&(-1i64).to_le_bytes());
        changed = true;
      } else if value <= 0 {
        return Err("Expected positive static reshape axes".into());
      }
    }
  }
  if !shapes.is_empty() {
    return Err("Expected static shape inputs".into());
  }
  graph.value_info.clear();
  Ok(())
}
