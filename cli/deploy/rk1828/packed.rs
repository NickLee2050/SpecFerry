//! The two supported Gemma profiles keep the same combined history and query extent.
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
  // Only the row dimension can be 128 in a packed Unified attention reshape.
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
