//! Static ONNX graphs shared by the offline exporters. Keep source axes through Gemm.
use onnx_protobuf::{
  attribute_proto::AttributeType, tensor_proto::DataType, AttributeProto, GraphProto, Message,
  ModelProto, NodeProto, OperatorSetIdProto, TensorProto, ValueInfoProto,
};
use serde_json::Value;
use specferry_inference::{fp16, Result};
use std::{
  collections::{BTreeMap, BTreeSet},
  fs::File,
  io::{BufWriter, Read, Seek, SeekFrom, Write},
  path::Path,
};

pub const F16: i32 = DataType::FLOAT16 as i32;
pub const F32: i32 = DataType::FLOAT as i32;
pub const I32: i32 = DataType::INT32 as i32;
pub const I64: i32 = DataType::INT64 as i32;
pub const BOOL: i32 = DataType::BOOL as i32;

pub type Attr = AttributeProto;

pub fn int(key: &str, value: i64) -> Attr {
  Attr {
    name: key.into(),
    type_: AttributeType::INT.into(),
    i: value,
    ..Default::default()
  }
}

pub fn ints(key: &str, values: &[i64]) -> Attr {
  Attr {
    name: key.into(),
    type_: AttributeType::INTS.into(),
    ints: values.into(),
    ..Default::default()
  }
}

pub fn float(key: &str, value: f32) -> Attr {
  Attr {
    name: key.into(),
    type_: AttributeType::FLOAT.into(),
    f: value,
    ..Default::default()
  }
}

fn port(name: &str, dtype: i32, shape: &[usize]) -> ValueInfoProto {
  let mut p = ValueInfoProto {
    name: name.into(),
    ..Default::default()
  };
  let t = p.type_.mut_or_insert_default().mut_tensor_type();
  t.elem_type = dtype;
  let dims = &mut t.shape.mut_or_insert_default().dim;
  dims.resize_with(shape.len(), Default::default);
  for (axis, &dim) in dims.iter_mut().zip(shape) {
    axis.set_dim_value(dim as i64);
  }
  p
}

struct Source {
  shape: Vec<usize>,
  dtype: i32,
  bytes: usize,
  offset: u64,
}

#[derive(Default)]
pub struct Graph {
  pub model: GraphProto,
  pub sources: BTreeMap<String, usize>,
  weights: Option<File>,
  records: BTreeMap<String, Source>,
}

impl Graph {
  pub fn new(deployment: &Path, manifest: &Value) -> Result<Self> {
    let weights = File::open(deployment.join("weights.bin"))?;
    let length = weights.metadata()?.len();
    let mut records = BTreeMap::new();
    for t in manifest["tensors"]
      .as_array()
      .ok_or("Missing weight records")?
    {
      let name = t["name"].as_str().ok_or("Missing weight name")?;
      let dtype = match t["dtype"].as_str() {
        Some("F16") => F16,
        Some("F32") => F32,
        _ => return Err(format!("Unsupported dtype for {name}").into()),
      };
      let shape: Vec<usize> = serde_json::from_value(t["shape"].clone())?;
      let offset = t["offset"].as_u64().ok_or("Missing weight offset")?;
      let bytes = shape
        .iter()
        .try_fold(width(dtype)?, |n, d| n.checked_mul(*d))
        .ok_or("Weight size overflow")?;
      if name.is_empty()
        || bytes == 0
        || shape.is_empty()
        || t["bytes"] != bytes
        || offset
          .checked_add(bytes as u64)
          .is_none_or(|end| end > length)
        || records
          .insert(
            name.to_owned(),
            Source {
              shape,
              dtype,
              bytes,
              offset,
            },
          )
          .is_some()
      {
        return Err(format!("Invalid weight {name}").into());
      }
    }
    Ok(Self {
      weights: Some(weights),
      records,
      sources: BTreeMap::new(),
      model: GraphProto::new(),
    })
  }

  pub fn branch(
    &mut self,
    op: &str,
    inputs: &[&str],
    outputs: &[&str],
    name: &str,
    attrs: &[Attr],
  ) {
    self.model.node.push(NodeProto {
      name: name.into(),
      op_type: op.into(),
      input: inputs.iter().map(|&s| s.to_owned()).collect(),
      output: outputs.iter().map(|&s| s.to_owned()).collect(),
      attribute: attrs.into(),
      ..Default::default()
    });
  }

  pub fn node(&mut self, op: &str, inputs: &[&str], name: &str, attrs: &[Attr]) -> String {
    self.branch(op, inputs, &[name], name, attrs);
    name.into()
  }

  pub fn cast(&mut self, value: &str, name: &str, dtype: i32) -> String {
    self.node("Cast", &[value], name, &[int("to", dtype.into())])
  }

  pub fn reshape(&mut self, value: &str, name: &str, shape: &[usize]) -> String {
    let dims: Vec<_> = shape.iter().map(|&x| x as i64).collect();
    let spec = self.integers(&format!("{name}_shape"), &dims);
    self.node("Reshape", &[value, &spec], name, &[])
  }

  pub fn input(&mut self, name: &str, dtype: i32, shape: &[usize]) -> String {
    self.model.input.push(port(name, dtype, shape));
    name.into()
  }

  pub fn output(&mut self, name: &str, dtype: i32, shape: &[usize]) {
    self.model.output.push(port(name, dtype, shape));
  }

  pub fn constant(&mut self, name: &str, dtype: i32, shape: &[usize], bytes: Vec<u8>) -> String {
    self.model.initializer.push(TensorProto {
      name: name.into(),
      data_type: dtype,
      dims: shape.iter().map(|&d| d as i64).collect(),
      raw_data: bytes,
      ..Default::default()
    });
    name.into()
  }

  pub fn scalar(&mut self, name: &str, dtype: i32, value: f32) -> String {
    let bytes = match dtype {
      F32 => value.to_le_bytes().to_vec(),
      F16 => fp16::from_float(value).to_le_bytes().to_vec(),
      _ => vec![], // Rejected by finish.
    };
    self.constant(name, dtype, &[1], bytes)
  }

  pub fn integers(&mut self, name: &str, values: &[i64]) -> String {
    let bytes = values.iter().flat_map(|n| n.to_le_bytes()).collect();
    self.constant(name, I64, &[values.len()], bytes)
  }

  pub fn weight(&mut self, name: &str, source: &str, wide: bool) -> Result<String> {
    let record = self
      .records
      .get(source)
      .ok_or_else(|| format!("Missing tensor {source}"))?;
    let weights = self.weights.as_mut().ok_or("Missing packed weights")?;
    weights.seek(SeekFrom::Start(record.offset))?;
    let mut bytes = vec![0; record.bytes];
    weights.read_exact(&mut bytes)?;
    let mut dtype = record.dtype;
    if wide && dtype == F16 {
      dtype = F32;
      bytes = bytes
        .chunks_exact(2)
        .flat_map(|v| fp16::to_float(u16::from_le_bytes([v[0], v[1]])).to_le_bytes())
        .collect();
    }
    self.sources.insert(source.to_owned(), record.bytes);
    let shape = record.shape.clone();
    Ok(self.constant(name, dtype, &shape, bytes))
  }

  pub fn project(&mut self, value: &str, prefix: &str, source: &str, bias: bool) -> Result<String> {
    let w = self.weight(
      &format!("{prefix}_weight"),
      &format!("{source}.weight"),
      false,
    )?;
    let product = self.node(
      "Gemm",
      &[value, &w],
      &format!("{prefix}_product"),
      &[int("transB", 1), float("alpha", 1.0), float("beta", 0.0)],
    );
    if !bias {
      return Ok(product);
    }
    let b = self.weight(&format!("{prefix}_bias"), &format!("{source}.bias"), false)?;
    Ok(self.node("Add", &[&product, &b], &format!("{prefix}_biased"), &[]))
  }

  pub fn finish(mut self, name: &str) -> Result<ModelProto> {
    self.model.name = name.into();
    validate(&self.model)?;
    Ok(ModelProto {
      ir_version: 7,
      producer_name: "SpecFerry".into(),
      graph: Some(self.model).into(),
      opset_import: vec![OperatorSetIdProto {
        version: 11,
        ..Default::default()
      }],
      ..Default::default()
    })
  }
}

pub fn save(model: &ModelProto, path: &Path) -> Result<()> {
  let mut out = BufWriter::new(File::create_new(path)?);
  model.write_to_writer(&mut out)?;
  out.flush()?;
  Ok(())
}

fn width(dtype: i32) -> Result<usize> {
  match dtype {
    BOOL => Ok(1),
    F16 => Ok(2),
    I32 | F32 => Ok(4),
    I64 => Ok(8),
    _ => Err(format!("Unknown ONNX dtype {dtype}").into()),
  }
}

// The converters consume only this fixed subset of opset 11. Check every inferred edge,
// including all unrolled state updates, before asking the vendor compiler to run.
#[derive(Clone, PartialEq, Eq, Debug)]
struct Tensor(i32, Vec<i64>);

impl Tensor {
  fn port(port: &ValueInfoProto) -> Self {
    let t = port.type_.tensor_type();
    Self(
      t.elem_type,
      t.shape.dim.iter().map(|d| d.dim_value()).collect(),
    )
  }

  fn bytes(&self) -> Result<usize> {
    if self.1.iter().any(|d| *d <= 0) {
      return Err("Non-positive ONNX dimension".into());
    }
    Ok(
      self
        .1
        .iter()
        .try_fold(width(self.0)?, |n, d| n.checked_mul(*d as usize))
        .ok_or("ONNX tensor size overflow")?,
    )
  }
}

fn broadcast(a: &[i64], b: &[i64]) -> Result<Vec<i64>> {
  let n = a.len().max(b.len());
  let mut shape = vec![1; n];
  for source in [a, b] {
    for (out, &d) in shape[n - source.len()..].iter_mut().zip(source) {
      if d != 1 {
        if *out != 1 && *out != d {
          return Err("Incompatible ONNX broadcast dimensions".into());
        }
        *out = d;
      }
    }
  }
  Ok(shape)
}

fn axis(index: i64, rank: usize) -> Result<usize> {
  let i = if index < 0 {
    index + rank as i64
  } else {
    index
  };
  if i < 0 || i as usize >= rank {
    return Err("ONNX axis out of range".into());
  }
  Ok(i as usize)
}

fn infer(
  n: &NodeProto,
  inputs: &[&Tensor],
  constants: &BTreeMap<&str, Vec<i64>>,
) -> Result<Vec<Tensor>> {
  let attr = |key: &str| {
    n.attribute
      .iter()
      .find(|a| a.name == key)
      .ok_or("Missing ONNX attribute")
  };
  let index = |i: usize| -> Result<&[i64]> {
    let key = n.input.get(i).ok_or("Missing control tensor")?;
    Ok(
      constants
        .get(key.as_str())
        .ok_or("Expected integer control tensor")?,
    )
  };
  let op = n.op_type.as_str();
  let count = match op {
    "Where" | "ScatterND" => 3,
    "Add" | "Sub" | "Mul" | "Div" | "Equal" | "MatMul" | "Gemm" | "Reshape" | "Gather"
    | "GatherND" | "TopK" => 2,
    "ReduceSum" | "Unsqueeze" if inputs.len() == 2 => 2,
    "Slice" if inputs.len() == 4 => 4,
    "Slice" => 5,
    "Concat" => inputs.len(),
    _ => 1,
  };
  if inputs.len() != count || inputs.is_empty() {
    return Err("Wrong ONNX input count".into());
  }
  let mut out = inputs[0].clone();
  let rank = out.1.len();
  let dim = |key: &str, rank| axis(attr(key)?.i, rank);
  if matches!(
    op,
    "Add" | "Sub" | "Mul" | "Div" | "Equal" | "Gemm" | "MatMul" | "Concat"
  ) && inputs.iter().any(|t| t.0 != out.0)
  {
    return Err("Mixed ONNX input dtypes".into());
  }
  match op {
    "Add" | "Sub" | "Mul" | "Div" | "Equal" => {
      out.1 = broadcast(&out.1, &inputs[1].1)?;
      if op == "Equal" {
        out.0 = BOOL;
      }
    }
    "Cast" => out.0 = attr("to")?.i.try_into()?,
    "Identity" | "Sqrt" | "Reciprocal" | "Sigmoid" | "Softplus" | "Exp" | "Relu" | "Neg"
    | "Abs" | "Tanh" => (),
    "TopK" => {
      let [k] = index(1)? else {
        return Err("Expected one TopK count".into());
      };
      let axis = dim("axis", rank)?;
      if *k <= 0 || *k > out.1[axis] {
        return Err("Invalid TopK count".into());
      }
      out.1[axis] = *k;
      return Ok(vec![out.clone(), Tensor(I64, out.1)]);
    }
    "Softmax" => {
      dim("axis", rank)?;
    }
    "Gemm" => {
      let b = &inputs[1].1;
      if rank != 2 || b.len() != 2 || attr("transB")?.i != 1 || out.1[1] != b[1] {
        return Err("Invalid transposed projection".into());
      }
      out.1[1] = b[0];
    }
    "MatMul" => {
      let b = &inputs[1].1;
      if rank < 2 || b.len() < 2 || out.1[rank - 1] != b[b.len() - 2] {
        return Err("Invalid MatMul dimensions".into());
      }
      let mut dims = broadcast(&out.1[..rank - 2], &b[..b.len() - 2])?;
      dims.extend([out.1[rank - 2], b[b.len() - 1]]);
      out.1 = dims;
    }
    "ArgMax" | "ReduceMean" | "ReduceSum" => {
      let reduced = if op == "ArgMax" {
        out.0 = I64;
        dim("axis", rank)?
      } else {
        let axes = if inputs.len() == 2 {
          index(1)?
        } else {
          attr("axes")?.ints.as_slice()
        };
        let [a] = axes else {
          return Err("Expected one axis".into());
        };
        axis(*a, rank)?
      };
      if attr("keepdims")?.i == 0 {
        out.1.remove(reduced);
      } else {
        out.1[reduced] = 1;
      }
    }
    "Transpose" => {
      let perm = &attr("perm")?.ints;
      if perm.len() != rank || perm.iter().collect::<BTreeSet<_>>().len() != rank {
        return Err("Bad transpose permutation".into());
      }
      out.1 = perm
        .iter()
        .map(|&i| out.1.get(i as usize).copied().ok_or("Invalid transpose"))
        .collect::<std::result::Result<_, _>>()?;
    }
    "Reshape" => {
      out.1 = index(1)?.to_vec();
      if out.bytes()? != inputs[0].bytes()? {
        return Err("Invalid ONNX reshape".into());
      }
    }
    "Slice" => {
      let first = index(1)?;
      let last = index(2)?;
      let axes = index(3)?;
      if first.len() != axes.len()
        || last.len() != axes.len()
        || (inputs.len() == 5 && index(4)? != vec![1; axes.len()])
      {
        return Err("Invalid ONNX slice controls".into());
      }
      for ((&a, &start), &stop) in axes.iter().zip(first).zip(last) {
        let d = &mut out.1[axis(a, rank)?];
        if start < 0 || start >= *d || stop <= start {
          return Err("Invalid ONNX slice range".into());
        }
        *d = stop.min(*d) - start;
      }
    }
    "Concat" => {
      let d = dim("axis", rank)?;
      for tensor in &inputs[1..] {
        if tensor.1.len() != rank
          || tensor.1[..d] != out.1[..d]
          || tensor.1[d + 1..] != out.1[d + 1..]
        {
          return Err("Incompatible Concat shapes".into());
        }
        out.1[d] = out.1[d].checked_add(tensor.1[d]).ok_or("Concat overflow")?;
      }
    }
    "Split" => {
      let d = dim("axis", rank)?;
      let split = &attr("split")?.ints;
      let mut remaining = out.1[d];
      let mut outputs = Vec::new();
      for &size in split {
        if size <= 0 || size > remaining {
          return Err("Invalid Split size".into());
        }
        out.1[d] = size;
        outputs.push(out.clone());
        remaining -= size;
      }
      if remaining != 0 {
        return Err("Incomplete ONNX split".into());
      }
      return Ok(outputs);
    }
    "Unsqueeze" => {
      let axes = if inputs.len() == 2 {
        if inputs[1].0 != I64 || attr("axes").is_ok() {
          return Err("Expected one INT64 axes input".into());
        }
        index(1)?
      } else {
        attr("axes")?.ints.as_slice()
      };
      let [a] = axes else {
        return Err("Expected one new axis".into());
      };
      out.1.insert(axis(*a, rank + 1)?, 1);
    }
    "Where" => {
      if out.0 != BOOL || inputs[1].0 != inputs[2].0 {
        return Err("Invalid Where dtype".into());
      }
      out.0 = inputs[1].0;
      out.1 = broadcast(&broadcast(&out.1, &inputs[1].1)?, &inputs[2].1)?;
    }
    "Gather" => {
      if !matches!(inputs[1].0, I32 | I64) {
        return Err("Expected integer indices for Gather".into());
      }
      let d = dim("axis", rank)?;
      out.1.splice(d..=d, inputs[1].1.iter().copied());
    }
    "GatherND" | "ScatterND" => {
      let (width, batch) = inputs[1].1.split_last().ok_or("Empty indices")?;
      if inputs[1].0 != I64 || *width as usize > rank {
        return Err("Bad ONNX indices".into());
      }
      let mut dims = batch.to_vec();
      dims.extend(&out.1[*width as usize..]);
      let updates = Tensor(out.0, dims);
      if op == "GatherND" {
        out = updates;
      } else if inputs[2] != &updates {
        return Err("Invalid ScatterND updates".into());
      }
    }
    _ => return Err(format!("Unsupported fixed ONNX operator {op}").into()),
  }
  Ok(vec![out])
}

pub fn validate(graph: &GraphProto) -> Result<()> {
  if graph.input.is_empty() || graph.output.is_empty() || graph.node.is_empty() {
    return Err("Empty ONNX graph".into());
  }
  let mut tensors = BTreeMap::new();
  let mut controls = BTreeMap::new();
  for input in &graph.input {
    let spec = Tensor::port(input);
    spec.bytes()?;
    if input.name.is_empty() || tensors.insert(&input.name, spec).is_some() {
      return Err("Duplicate or missing ONNX input name".into());
    }
  }
  for value in &graph.initializer {
    let spec = Tensor(value.data_type, value.dims.clone());
    if value.name.is_empty()
      || spec.bytes()? != value.raw_data.len()
      || tensors.insert(&value.name, spec).is_some()
    {
      return Err(format!("Invalid ONNX constant {}", value.name).into());
    }
    if value.data_type == I64 {
      controls.insert(
        value.name.as_str(),
        value
          .raw_data
          .chunks_exact(8)
          .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
          .collect(),
      );
    }
  }
  for n in &graph.node {
    let inputs = n
      .input
      .iter()
      .map(|s| tensors.get(s).ok_or_else(|| format!("Unknown tensor {s}")))
      .collect::<std::result::Result<Vec<_>, _>>()?;
    let outputs =
      infer(n, &inputs, &controls).map_err(|e| format!("{} ({}): {e}", n.name, n.op_type))?;
    if outputs.len() != n.output.len() {
      return Err("Invalid ONNX output count".into());
    }
    for (key, spec) in n.output.iter().zip(outputs) {
      spec.bytes()?;
      if key.is_empty() || tensors.insert(key, spec).is_some() {
        return Err(format!("Invalid or repeated output name {key}").into());
      }
    }
  }
  let mut seen = BTreeSet::new();
  for p in &graph.output {
    if !seen.insert(&p.name) || tensors.get(&p.name) != Some(&Tensor::port(p)) {
      return Err(format!("Unexpected ONNX output specification {}", p.name).into());
    }
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;
  #[test]
  fn unsqueeze_accepts_one_axis_source() -> Result<()> {
    let mut g = Graph::default();
    g.input("rows", F32, &[1, 8, 32]);
    let axes = g.integers("axis", &[1]);
    g.node("Unsqueeze", &["rows", &axes], "mask", &[]);
    g.output("mask", F32, &[1, 1, 8, 32]);
    let mut model = g.finish("mask")?;
    model.opset_import[0].version = 17;
    model.graph.mut_or_insert_default().node[0]
      .attribute
      .push(ints("axes", &[1]));
    assert!(validate(&model.graph).is_err());
    Ok(())
  }

  #[test]
  fn graph_keeps_source_axes_and_checks_inferred_ports() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let manifest = serde_json::json!({"tensors":[
      {"name":"w.weight","dtype":"F16","shape":[2,3],"offset":0,"bytes":12},
      {"name":"w.bias","dtype":"F16","shape":[2],"offset":12,"bytes":4}
    ]});
    std::fs::write(dir.path().join("weights.bin"), [0; 16])?;
    let mut g = Graph::new(dir.path(), &manifest)?;
    let x = g.input("x", F16, &[4, 3]);
    let y = g.project(&x, "test", "w", true)?;
    g.output(&y, F16, &[4, 2]);
    assert_eq!(g.sources["w.weight"], 12);
    let mut model = g.finish("projection")?;
    let path = dir.path().join("model.onnx");
    save(&model, &path)?;
    let restored = ModelProto::parse_from_bytes(&std::fs::read(path)?)?;
    assert_eq!(restored.graph.initializer[0].dims, [2, 3]);
    model.graph.mut_or_insert_default().output[0] = port(&y, F16, &[4, 3]);
    assert!(validate(&model.graph).is_err());
    Ok(())
  }
}
