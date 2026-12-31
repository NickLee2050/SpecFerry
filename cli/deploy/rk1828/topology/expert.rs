//! Locate the first shared expert's BF16 tensors and describe its W8A16 graph.
use super::super::graph::shards;
use super::*;
use crate::common::child;
use crate::deploy::graphs::shard_header;
use onnx_protobuf::{ModelProto, TensorProto};
use specferry_inference::{fp16, tensor};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Deserialize, Copy, Clone, PartialEq)]
#[serde(rename_all = "lowercase")]
pub(super) enum Part {
  Joined,
  Expand,
  Down,
  Reference,
}

pub(super) struct Weights {
  matrices: BTreeMap<String, Vec<f32>>,
  hidden: usize,
  intermediate: usize,
}

pub(super) fn load(checkpoint: &Path, batch: usize, rows: usize, cores: usize) -> Result<Weights> {
  if batch == 0 || rows == 0 || !matches!(cores, 1 | 2 | 4 | 8) {
    return Err("Expected positive dimensions and 1/2/4/8 cores".into());
  }
  let checkpoint = checkpoint.canonicalize()?;
  let key = |name: &str| format!("model.layers.0.mlp.shared_expert.{name}_proj.weight");
  let names = ["gate", "up", "down"]
    .into_iter()
    .map(String::from)
    .collect();
  let mut weights = BTreeMap::new();
  let mut geometry = None;
  for (filename, names) in shards(&checkpoint, names, key)? {
    let path = child(&checkpoint, &filename)?;
    let mut file = File::open(&path)?;
    let (base, header) = shard_header(&mut file)?;
    let size = file
      .metadata()?
      .len()
      .checked_sub(base)
      .ok_or("Truncated shard")?;
    for name in names {
      let tensor = header
        .get(&key(&name))
        .ok_or_else(|| format!("Missing {name}"))?;
      let [start, end]: [u64; 2] = serde_json::from_value(tensor["data_offsets"].clone())?;
      let [m, n]: [u64; 2] = serde_json::from_value(tensor["shape"].clone())?;
      let bytes = m
        .checked_mul(n)
        .and_then(|v| v.checked_mul(2))
        .ok_or("Tensor overflow")?;
      if tensor["dtype"] != "BF16"
        || bytes == 0
        || end > size
        || end.checked_sub(start) != Some(bytes)
      {
        return Err(format!("Invalid BF16 shared expert tensor {name}").into());
      }
      let dims = if name == "down" { (m, n) } else { (n, m) };
      if *geometry.get_or_insert(dims) != dims {
        return Err("Inconsistent shared expert geometry".into());
      }
      file.seek(SeekFrom::Start(base + start))?;
      let mut raw = vec![0; usize::try_from(bytes)?];
      file.read_exact(&mut raw)?;
      let data = raw
        .chunks_exact(2)
        .map(|v| f32::from_le_bytes([0, 0, v[0], v[1]]))
        .collect::<Vec<_>>();
      if data.iter().any(|v| !v.is_finite()) {
        return Err("Nonfinite BF16 expert weights".into());
      }
      weights.insert(name, data);
    }
  }
  let (hidden, intermediate) = geometry.ok_or("Missing shared expert")?;
  Ok(Weights {
    matrices: weights,
    hidden: hidden.try_into()?,
    intermediate: intermediate.try_into()?,
  })
}

fn linear(input: &[f32], weights: &[f32]) -> Vec<f32> {
  weights
    .chunks_exact(input.len())
    .map(|w| w.iter().zip(input).map(|(a, b)| a * b).sum())
    .collect()
}

impl Weights {
  pub(super) fn reference(&self, path: &Path, output: &Path) -> Result<()> {
    let inputs = tensor::read_words(path)?;
    if inputs.len() != 16 * self.hidden {
      return Err("Expected 16 hidden rows".into());
    }
    let mut result = Vec::with_capacity(inputs.len());
    for row in inputs.chunks_exact(self.hidden) {
      let x: Vec<_> = row.iter().copied().map(fp16::to_float).collect();
      let mut gate = linear(&x, &self.matrices["gate"]);
      let up = linear(&x, &self.matrices["up"]);
      for (g, u) in gate.iter_mut().zip(up) {
        *g = *g / (1.0 + (-*g).exp()) * u;
      }
      let y = linear(&gate, &self.matrices["down"]);
      if y.iter().any(|v| !v.is_finite()) || y.iter().all(|&v| v == 0.0) {
        return Err("Invalid shared expert reference".into());
      }
      result.extend(y);
    }
    tensor::write_words(output, &result, f32::to_le_bytes)?;
    Ok(())
  }

  pub(super) fn model(self, part: Part, batch: usize, rows: usize) -> Result<ModelProto> {
    let mut model = proto::new_model("shared_expert");
    model.ir_version = 9;
    model.opset_import[0].version = 17;
    let graph = model.graph.mut_or_insert_default();
    let mut plan = Graph::default();
    let h = [batch, rows, self.hidden];
    let m = [batch, rows, self.intermediate];
    if part == Part::Down {
      plan.input("mixed", FLOAT, &m);
    } else {
      plan.input("hidden", FLOAT, &h);
      plan.op("MatMul", &["hidden", "gate"], "g");
      plan.op("MatMul", &["hidden", "up"], "u");
      plan.op("Sigmoid", &["g"], "s");
      plan.op("Mul", &["g", "s"], "silu");
      plan.op("Mul", &["silu", "u"], "mixed");
    }
    if part == Part::Expand {
      plan.output("mixed", FLOAT, &m);
    } else {
      plan.op("MatMul", &["mixed", "down"], "output");
      plan.output("output", FLOAT, &h);
    }
    plan.apply(graph, BTreeMap::new())?;
    for name in ["gate", "up", "down"] {
      if !graph
        .node
        .iter()
        .any(|node| node.input.iter().any(|n| n == name))
      {
        continue;
      }
      let (n, k) = if name == "down" {
        (self.hidden, self.intermediate)
      } else {
        (self.intermediate, self.hidden)
      };
      let mut t = TensorProto::new();
      t.name = name.into();
      t.data_type = FLOAT;
      t.dims = vec![k as i64, n as i64];
      // Checkpoints store [out, in]. ONNX MatMul consumes [in, out].
      let src = &self.matrices[name];
      t.raw_data.reserve(src.len() * 4);
      for i in 0..k {
        for j in 0..n {
          t.raw_data.extend(src[j * k + i].to_le_bytes());
        }
      }
      graph.initializer.push(t);
    }
    Ok(model)
  }
}

#[test]
fn shared_expert_ports_match_joined_and_split_graphs() -> Result<()> {
  for (part, input, output, count) in [
    (Part::Joined, "hidden", "output", 3),
    (Part::Expand, "hidden", "mixed", 2),
    (Part::Down, "mixed", "output", 1),
  ] {
    let weights = Weights {
      matrices: ["gate", "up", "down"]
        .map(|n| (n.into(), vec![0.; 6]))
        .into(),
      hidden: 3,
      intermediate: 2,
    };
    let model = weights.model(part, 1, 4)?;
    let graph = model.graph.as_ref().unwrap();
    let port = |name: &str| json!([name, FLOAT, [1, 4, if name == "mixed" { 2 } else { 3 }]]);
    assert_eq!(proto::port(&graph.input[0]), port(input));
    assert_eq!(proto::port(&graph.output[0]), port(output));
    assert_eq!(graph.initializer.len(), count);
  }
  Ok(())
}
