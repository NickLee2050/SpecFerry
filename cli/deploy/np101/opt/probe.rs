//! Check isolated FFN and projection ONNX programs against packed source tensors.
use super::{
  cpu::{bytes, half, linear, norm},
  graph::GraphSpec,
};
use crate::deploy::{
  np101::reference::read_tensor,
  onnx::{F16, F32},
};
use half::f16;
use onnx_protobuf::GraphProto;
use serde_json::{json, Value};
use specferry_inference::Result;
use std::{collections::BTreeMap, fs, path::Path};

struct Tensor {
  dtype: i32,
  data: Vec<f32>,
}

// This evaluator is restricted to our one-input projections and FFN finish.
// Graph::finish already checked ranks, broadcast rules and projection axes.
fn evaluate(graph: &GraphProto, input: &[f32], rows: usize) -> Result<Vec<Vec<f32>>> {
  let [port] = graph.input.as_slice() else {
    return Err("Expected one OPT probe input".into());
  };
  let mut env = BTreeMap::new();
  env.insert(
    port.name.as_str(),
    Tensor {
      dtype: F16,
      data: input.to_vec(),
    },
  );
  for value in &graph.initializer {
    let data = match value.data_type {
      F16 => value
        .raw_data
        .chunks_exact(2)
        .map(|v| f16::from_le_bytes([v[0], v[1]]).to_f32())
        .collect(),
      F32 => value
        .raw_data
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect(),
      _ => return Err("Unsupported OPT probe initializer".into()),
    };
    env.insert(
      &value.name,
      Tensor {
        dtype: value.data_type,
        data,
      },
    );
  }
  for node in &graph.node {
    let arg = |index: usize| -> Result<&Tensor> {
      let key = node.input.get(index).ok_or("Missing OPT probe argument")?;
      env
        .get(key.as_str())
        .ok_or_else(|| format!("Missing OPT probe input {key}").into())
    };
    let x = arg(0)?;
    let mut dtype = x.dtype;
    let op = node.op_type.as_str();
    let mut data = match op {
      "Gemm" => linear(&x.data, x.data.len() / rows, &arg(1)?.data, None)?,
      "Add" | "Sub" | "Mul" => {
        let b = &arg(1)?.data;
        let column = x.data.len() / rows;
        x.data
          .iter()
          .enumerate()
          .map(|(i, &a)| {
            let b = if b.len() == rows {
              b[i / column]
            } else {
              b[i % b.len()]
            };
            match op {
              "Add" => a + b,
              "Sub" => a - b,
              _ => a * b,
            }
          })
          .collect()
      }
      "Relu" => x.data.iter().map(|v| v.max(0.)).collect(),
      "Identity" => x.data.clone(),
      "Cast" => {
        dtype = node
          .attribute
          .iter()
          .find(|a| a.name == "to")
          .ok_or("Missing Cast target")?
          .i
          .try_into()?;
        x.data.clone()
      }
      "ReduceMean" => x
        .data
        .chunks_exact(x.data.len() / rows)
        .map(|r| r.iter().sum::<f32>() / r.len() as f32)
        .collect(),
      "Sqrt" => x.data.iter().map(|v| v.sqrt()).collect(),
      "Reciprocal" => x.data.iter().map(|v| v.recip()).collect(),
      _ => return Err(format!("Unexpected OPT projection operation {op}").into()),
    };
    if dtype == F16 {
      for v in &mut data {
        *v = half(*v);
      }
    }
    if data.iter().any(|v| !v.is_finite()) {
      return Err(format!("Nonfinite OPT probe result in {}", node.name).into());
    }
    let [key] = node.output.as_slice() else {
      return Err("Expected a single output".into());
    };
    env.insert(key, Tensor { dtype, data });
  }
  graph
    .output
    .iter()
    .map(|port| {
      let result = env
        .remove(port.name.as_str())
        .ok_or("Missing OPT probe output")?;
      if result.dtype != F16 {
        return Err("Expected FP16 output".into());
      }
      Ok(result.data)
    })
    .collect()
}

fn expected(
  spec: &GraphSpec,
  dir: &Path,
  manifest: &Value,
  x: &[f32],
  rows: usize,
) -> Result<Vec<Vec<f32>>> {
  let prefix = spec
    .layer
    .map(|i| format!("decoder.layers.{i}."))
    .unwrap_or_default();
  let records = manifest["tensors"]
    .as_array()
    .ok_or("Missing OPT source records")?;
  let source = |part: &str| -> Result<Vec<f32>> {
    let name = format!("{prefix}{part}");
    let record = records
      .iter()
      .find(|r| r["name"] == name)
      .ok_or("Missing OPT probe weights")?;
    read_tensor(dir, record)
  };
  let project = |x: &[f32], key: &str, bias: bool| -> Result<Vec<f32>> {
    let weights = source(&format!("{key}.weight"))?;
    let mut y = linear(x, x.len() / rows, &weights, None)?;
    if bias {
      let bias = source(&format!("{key}.bias"))?;
      for (i, v) in y.iter_mut().enumerate() {
        *v = half(*v + bias[i % bias.len()]);
      }
    }
    Ok(y)
  };
  Ok(match spec.role.as_str() {
    "head" => {
      let hidden = project(x, "decoder.project_out", false)?;
      vec![project(&hidden, "decoder.embed_tokens", false)?]
    }
    "qkv" => {
      let mut q = project(x, "self_attn.q_proj", true)?;
      for v in &mut q {
        *v = half(*v * 0.125);
      }
      vec![
        q,
        project(x, "self_attn.k_proj", true)?,
        project(x, "self_attn.v_proj", true)?,
      ]
    }
    "out" => vec![project(x, "self_attn.out_proj", true)?],
    "ffn-finish" | "prefill-ffn" => {
      let mut first = project(x, "fc1", true)?;
      for v in &mut first {
        *v = v.max(0.);
      }
      let mut second = project(&first, "fc2", true)?;
      if spec.role == "ffn-finish" {
        for (v, &input) in second.iter_mut().zip(x) {
          *v = half(*v + input);
        }
        second = norm(
          &second,
          &source("final_layer_norm.weight")?,
          &source("final_layer_norm.bias")?,
        );
      }
      vec![second]
    }
    _ => return Err("Unexpected OPT probe role".into()),
  })
}

pub fn check(
  spec: &GraphSpec,
  model: &GraphProto,
  deployment: &Path,
  manifest: &Value,
  output: &Path,
) -> Result<Value> {
  let rows = if spec.role == "prefill-ffn" { 16 } else { 1 };
  let n = rows * 1024;
  let x: Vec<_> = (0..n)
    .map(|i| half((i as f64 / (n - 1) as f64 - 0.5) as f32))
    .collect();
  let actual = evaluate(model, &x, rows)?;
  let expected = expected(spec, deployment, manifest, &x, rows)?;
  if expected.len() != actual.len() {
    return Err("OPT projection output count differs".into());
  }
  fs::write(output.join("input0.bin"), bytes(&x)?)?;
  let mut error = 0.0f32;
  for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
    if a.len() != b.len() {
      return Err("OPT projection output shape differs".into());
    }
    for (x, y) in a.iter().zip(&b) {
      error = error.max((x - y).abs());
    }
    fs::write(output.join(format!("expected{i}.bin")), bytes(&b)?)?;
  }
  if error > 0.02 {
    return Err(format!("{} CPU precision error {error}", spec.name()).into());
  }
  Ok(json!({"status":"passed","rows":rows,"cpu_max_abs_error":error,"outputs":actual.len()}))
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::deploy::onnx::Graph;
  #[test]
  fn isolated_probe_interprets_layer_boundaries() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("weights.bin"), [])?;
    let mut g = Graph::new(dir.path(), &json!({"tensors":[]}))?;
    g.input("x", F16, &[1, 2]);
    g.scalar("scale", F16, 0.125);
    g.node("Mul", &["x", "scale"], "y", &[]);
    g.output("y", F16, &[1, 2]);
    let model = g.finish("scale")?;
    let out = evaluate(model.graph.as_ref().unwrap(), &[1., -2.], 1)?;
    assert_eq!(out, vec![vec![0.125, -0.25]]);
    Ok(())
  }
}
