//! Keep tensors in ONNX files, not in the CLI's JSON control messages.
use super::*;
use onnx_protobuf::{
  attribute_proto::AttributeType, AttributeProto, GraphProto, Message, ModelProto, NodeProto,
  OperatorSetIdProto, TensorProto, ValueInfoProto,
};
use std::{
  collections::BTreeMap,
  fs::{self, File},
  io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
  path::Path,
};

fn save(path: &Path, model: &impl Message) -> Result<Value> {
  let mut file = BufWriter::new(File::create_new(path)?);
  model.write_to_writer(&mut file)?;
  file.flush()?;
  Ok(Value::Null)
}

pub(super) fn port(p: &ValueInfoProto) -> Value {
  let t = p.type_.tensor_type();
  let dims: Vec<_> = t.shape.dim.iter().map(|d| d.dim_value()).collect();
  json!([p.name, t.elem_type, dims])
}

fn update_ports(dst: &mut Vec<ValueInfoProto>, ports: Vec<Value>) -> Result<()> {
  let mut old = std::mem::take(dst);
  for item in ports {
    let (name, dtype, dims): (String, i32, Vec<i64>) = serde_json::from_value(item)?;
    let mut p = old
      .iter()
      .position(|p| p.name == name)
      .map(|i| old.swap_remove(i))
      .unwrap_or_default();
    p.name = name;
    let t = p.type_.mut_or_insert_default().mut_tensor_type();
    t.elem_type = dtype;
    let shape = &mut t.shape.mut_or_insert_default().dim;
    shape.resize_with(dims.len(), Default::default);
    for (axis, dim) in shape.iter_mut().zip(dims) {
      if axis.dim_value() != dim || !axis.has_dim_param() {
        axis.set_dim_value(dim);
      }
    }
    dst.push(p);
  }
  Ok(())
}

impl Graph {
  fn read(g: &GraphProto) -> Self {
    let nodes = g
      .node
      .iter()
      .map(|node| {
        let mut attrs = json!({});
        for attr in &node.attribute {
          if matches!(attr.name.as_str(), "to" | "axis") {
            attrs[&attr.name] = json!(attr.i);
          }
        }
        Node {
          op: node.op_type.clone(),
          inputs: node.input.clone(),
          outputs: node.output.clone(),
          name: node.name.clone(),
          origin: None,
          attrs,
        }
      })
      .collect();
    Self {
      inputs: g.input.iter().map(port).collect(),
      outputs: g.output.iter().map(port).collect(),
      constants: vec![],
      nodes,
    }
  }

  pub(super) fn apply(
    self,
    g: &mut GraphProto,
    mut weights: BTreeMap<String, Vec<u8>>,
  ) -> Result<()> {
    update_ports(&mut g.input, self.inputs)?;
    update_ports(&mut g.output, self.outputs)?;
    let mut original = std::mem::take(&mut g.node);
    for node in self.nodes {
      let mut out = if let Some(i) = node.origin {
        std::mem::take(original.get_mut(i).ok_or("Missing original ONNX node")?)
      } else {
        let mut n = NodeProto::new();
        n.op_type = node.op;
        n.name = node.name;
        for (key, val) in node.attrs.as_object().ok_or("Invalid attribute map")? {
          let mut a = AttributeProto::new();
          a.name = key.clone();
          if let Some(v) = val.as_i64() {
            a.type_ = AttributeType::INT.into();
            a.i = v;
          } else {
            a.type_ = AttributeType::INTS.into();
            a.ints = serde_json::from_value(val.clone())?;
          }
          n.attribute.push(a);
        }
        n
      };
      out.input = node.inputs;
      out.output = node.outputs;
      g.node.push(out);
    }
    for entry in self.constants {
      let mut t = TensorProto::new();
      t.name = entry["name"]
        .as_str()
        .ok_or("Missing initializer name")?
        .into();
      if let Some(key) = entry["source"].as_str() {
        t.raw_data = weights.remove(key).ok_or("Missing DeltaNet weight")?;
        t.data_type = FLOAT;
        t.dims.push((t.raw_data.len() / 4) as i64);
      } else {
        t.data_type = match entry["dtype"].as_str() {
          Some("i8") => INT64,
          Some("f4") => FLOAT,
          Some("f2") => HALF,
          _ => return Err("Unsupported graph constant type".into()),
        };
        encode_constant(&entry["value"], &mut t, 0)?;
      }
      g.initializer.push(t);
    }
    Ok(())
  }
}

fn encode_constant(v: &Value, t: &mut TensorProto, depth: usize) -> Result<()> {
  if let Some(values) = v.as_array() {
    let n = values.len() as i64;
    if depth == t.dims.len() {
      t.dims.push(n);
    }
    if t.dims[depth] != n {
      return Err("Unequal constant dimensions".into());
    }
    for value in values {
      encode_constant(value, t, depth + 1)?;
    }
  } else {
    match t.data_type {
      INT64 => t
        .raw_data
        .extend(v.as_i64().ok_or("Expected an i64")?.to_le_bytes()),
      FLOAT => t
        .raw_data
        .extend((v.as_f64().ok_or("Expected a float")? as f32).to_le_bytes()),
      // The FP16 history selector contains only exact zeroes and ones.
      HALF => t.raw_data.extend(
        match v.as_i64() {
          Some(0) => 0u16,
          Some(1) => 0x3c00,
          _ => return Err("Invalid history selector".into()),
        }
        .to_le_bytes(),
      ),
      _ => return Err("Unsupported ONNX element type".into()),
    }
  }
  Ok(())
}

fn delta_weights(path: &Path) -> Result<BTreeMap<String, Vec<u8>>> {
  const CHANNELS: usize = 8192;
  const TAPS: usize = 4;
  const N: usize = CHANNELS * TAPS + 32 + 32 + 128;
  if fs::metadata(path)?.len() != (N * 4) as u64 {
    return Err("Invalid Qwen4 weight length".into());
  }
  let data = fs::read(path)?;
  if data.len() != 4 * N
    || data
      .chunks_exact(4)
      .any(|s| !f32::from_le_bytes(s.try_into().unwrap()).is_finite())
  {
    return Err("Expected finite Qwen4 FP32 weights".into());
  }
  let (kernel, tail) = data.split_at(CHANNELS * TAPS * 4);
  let mut tensors = BTreeMap::new();
  for tap in 0..TAPS {
    let bytes = kernel
      .chunks_exact(4)
      .skip(tap)
      .step_by(TAPS)
      .flatten()
      .copied()
      .collect();
    tensors.insert(format!("tap{tap}"), bytes);
  }
  tensors.insert("bias".into(), tail[..128].to_vec());
  tensors.insert("log_a".into(), tail[128..256].to_vec());
  tensors.insert("norm".into(), tail[256..].to_vec());
  Ok(tensors)
}

fn table(path: &Path, index: Option<usize>) -> Result<TensorProto> {
  const ROWS: usize = QWEN35_08B.vocabulary as usize;
  const WIDTH: usize = QWEN35_08B.hidden;
  const SHARDS: usize = 8;
  let mut source = File::open(path)?;
  if source.metadata()?.len() != (ROWS * WIDTH * 2) as u64 || index.is_some_and(|i| i >= SHARDS) {
    return Err("Invalid Qwen3.5-0.8B tied table or shard".into());
  }
  let mut t = TensorProto::new();
  let rows = if index.is_some() { ROWS / SHARDS } else { ROWS };
  t.name = if index.is_some() { "table" } else { "weight" }.into();
  t.data_type = HALF;
  t.dims = vec![rows as i64, WIDTH as i64];
  let size = rows * WIDTH * 2;
  source.seek(SeekFrom::Start((index.unwrap_or_default() * size) as u64))?;
  t.raw_data.resize(size, 0);
  source.read_exact(&mut t.raw_data)?;
  Ok(t)
}

pub(super) fn new_model(name: &str) -> ModelProto {
  let mut model = ModelProto::new();
  model.ir_version = 7;
  model.opset_import.push(OperatorSetIdProto {
    version: 11,
    ..Default::default()
  });
  model.graph.mut_or_insert_default().name = name.into();
  model
}

fn selectors(g: &GraphProto) -> BTreeMap<String, Value> {
  g.initializer
    .iter()
    .map(|t| {
      let x = match (t.dims.as_slice(), t.data_type, t.raw_data.as_slice()) {
        ([1], INT64, bytes) if bytes.len() == 8 => {
          Some(i64::from_le_bytes(bytes.try_into().unwrap()))
        }
        ([1], INT64, []) if t.int64_data.len() == 1 => Some(t.int64_data[0]),
        ([1], INT32, bytes) if bytes.len() == 4 => {
          Some(i32::from_le_bytes(bytes.try_into().unwrap()) as i64)
        }
        ([1], INT32, []) if t.int32_data.len() == 1 => Some(t.int32_data[0] as i64),
        _ => None,
      };
      (t.name.clone(), x.map_or(Value::Null, |i| json!([i])))
    })
    .collect()
}

fn residuals(graph: &mut GraphProto) -> Result<()> {
  let mut names = [
    "post_attention_layernorm",
    "post_feedforward_layernorm",
    "post_per_layer_input_norm",
  ]
  .into_iter();
  for mut n in std::mem::take(&mut graph.node) {
    if n.op_type == "Add"
      && n
        .name
        .rsplit_once('/')
        .is_some_and(|(p, _)| p == "/step/layer")
    {
      let key = names.next().ok_or("Extra E4B residual")?;
      if n.input.len() != 2 || !n.input[1].contains(key) {
        return Err("Unexpected E4B residual order".into());
      }
      // Neg + Sub prevents an M1-only normalization/add fusion in the SDK.
      let mid = format!("{key}_negative");
      let input = std::mem::replace(&mut n.input[1], mid.clone());
      graph.node.push(NodeProto {
        input: vec![input],
        output: vec![mid.clone()],
        op_type: "Neg".into(),
        name: mid,
        ..Default::default()
      });
      n.op_type = "Sub".into();
      n.name.push_str("_sub");
    }
    graph.node.push(n);
  }
  if names.next().is_some() {
    return Err("Missing E4B residual".into());
  }
  Ok(())
}

pub(super) fn external(
  tensor: &TensorProto,
  base: &Path,
  expected: Option<usize>,
) -> Result<Vec<u8>> {
  let field = |name: &str| {
    tensor
      .external_data
      .iter()
      .find(|p| p.key == name)
      .map(|p| p.value.as_str())
  };
  let base = base.canonicalize()?;
  let path = base
    .join(field("location").ok_or("Missing external ONNX path")?)
    .canonicalize()?;
  if !path.starts_with(&base) || !path.is_file() {
    return Err("Invalid external ONNX path".into());
  }
  let mut file = File::open(path)?;
  let offset = field("offset").unwrap_or("0").parse::<u64>()?;
  let remaining = file
    .metadata()?
    .len()
    .checked_sub(offset)
    .ok_or("Invalid external offset")?;
  let bytes = field("length")
    .map(str::parse::<usize>)
    .transpose()?
    .or(expected)
    .unwrap_or(usize::try_from(remaining)?);
  if bytes as u64 > remaining || expected.is_some_and(|e| bytes != e) {
    return Err("Invalid external ONNX byte length".into());
  }
  file.seek(SeekFrom::Start(offset))?;
  let mut raw = vec![0; bytes];
  file.read_exact(&mut raw)?;
  Ok(raw)
}

pub(super) fn load(path: &Path) -> Result<ModelProto> {
  Ok(ModelProto::parse_from_reader(&mut BufReader::new(
    File::open(path)?,
  ))?)
}

pub(super) fn execute(task: Request) -> Result<Value> {
  let (model, output) = match task {
    Request::Delta {
      width,
      shape,
      weights,
      output,
    } => {
      let mut plan = Graph::default();
      plan.chunk(width, shape, weights.is_some())?;
      let weights = weights
        .as_deref()
        .map(delta_weights)
        .transpose()?
        .unwrap_or_default();
      let mut model = new_model("parallel");
      plan.apply(model.graph.as_mut().unwrap(), weights)?;
      (model, output)
    }
    Request::SharedExpert {
      checkpoint,
      part,
      batch,
      rows,
      cores,
      samples,
      output,
    } => {
      let weights = expert::load(&checkpoint, batch, rows, cores)?;
      if part == expert::Part::Reference {
        let path = samples.ok_or("Missing samples for shared expert reference")?;
        weights.reference(&path, &output)?;
        return Ok(Value::Null);
      }
      (weights.model(part, batch, rows)?, output)
    }
    Request::Embedding {
      table: path,
      index,
      output,
    } => {
      let mut model = new_model("Fixed FP16 token embedding");
      let mut plan = Graph::default();
      plan.embedding();
      let g = model.graph.as_mut().unwrap();
      plan.apply(g, BTreeMap::new())?;
      g.initializer.push(table(&path, Some(index))?);
      (model, output)
    }
    Request::Vocabulary {
      source,
      table: path,
      output,
    } => {
      let mut model = mixers::load(&source)?;
      let g = model.graph.as_mut().ok_or("Missing head graph")?;
      Graph::read(g).vocabulary()?.apply(g, BTreeMap::new())?;
      g.initializer.push(table(&path, None)?);
      (model, output)
    }
    Request::History { source, output } => {
      let mut model = mixers::load(&source)?;
      let g = model.graph.as_mut().ok_or("Missing history graph")?;
      Graph::read(g)
        .history(&selectors(g))?
        .apply(g, BTreeMap::new())?;
      (model, output)
    }
    Request::Widen {
      source,
      output,
      capacity,
    } => {
      if !matches!(capacity, 512 | 1024 | 2048) {
        return Err("Expected a larger offline context capacity".into());
      }
      let mut model = mixers::load(&source)?;
      let graph = model.graph.as_mut().ok_or("Missing Qwen3.5 decoder")?;
      let axes = Graph::read(graph).context_axes(128)?;
      for (ports, updates) in [
        (&mut graph.input, axes.inputs),
        (&mut graph.output, axes.outputs),
      ] {
        for change in updates {
          let [index, axis]: [usize; 2] = serde_json::from_value(change)?;
          let tensor = ports[index].type_.mut_or_insert_default().mut_tensor_type();
          tensor.shape.mut_or_insert_default().dim[axis].set_dim_value(capacity as i64);
        }
      }
      (model, output)
    }
    Request::Context {
      inputs,
      outputs,
      capacity,
    } => {
      let plan = Graph {
        inputs,
        outputs,
        ..Default::default()
      }
      .context_axes(capacity)?;
      return Ok(json!({"inputs":plan.inputs,"outputs":plan.outputs}));
    }
    Request::Attention {
      source,
      output,
      edit,
    } => {
      let mut g = GraphProto::parse_from_reader(&mut BufReader::new(File::open(source)?))?;
      Graph::read(&g)
        .attention(edit)?
        .apply(&mut g, BTreeMap::new())?;
      return save(&output, &g);
    }
    Request::SeparateResiduals { source, output } => {
      let mut model = load(&source)?;
      residuals(model.graph.as_mut().ok_or("Missing residual graph")?)?;
      (model, output)
    }
    Request::ResizeMixer {
      source,
      output,
      rows,
      stage,
    } => (mixers::resize(&source, rows, &stage)?, output),
    Request::JoinDelta {
      source,
      pre,
      output,
    } => (mixers::join_delta(&source, &pre)?, output),
    Request::JoinAttention {
      source,
      pre,
      post,
      output,
      layer,
      rows,
    } => (
      mixers::join_attention(&source, &pre, &post, layer, rows)?,
      output,
    ),
    Request::ValidateRouters { source, start, end } => {
      let model = load(&source)?;
      routing::validate(
        model.graph.as_ref().ok_or("Missing router graph")?,
        start,
        end,
      )?;
      return Ok(Value::Null);
    }
    Request::SplitRouters {
      source,
      output,
      start,
      end,
    } => {
      let mut model = load(&source)?;
      routing::split(
        model.graph.as_mut().ok_or("Missing router graph")?,
        start,
        end,
        source.parent().ok_or("Missing model directory")?,
      )?;
      (model, output)
    }
  };
  let io = signature(&model)?;
  save(&output, &model)?;
  Ok(io)
}

fn signature(model: &ModelProto) -> Result<Value> {
  let graph = model.graph.as_ref().ok_or("Missing graph")?;
  let signature = |ports: &[ValueInfoProto]| {
    ports
      .iter()
      .map(|v| (&v.name, v.type_.tensor_type().elem_type))
      .map(|p| json!(p))
      .collect::<Vec<_>>()
  };
  Ok(json!({"inputs":signature(&graph.input),"outputs":signature(&graph.output)}))
}

pub(in crate::deploy::rk1828) fn inspect(path: &Path) -> Result<Value> {
  signature(&load(path)?)
}

pub(in crate::deploy::rk1828) fn context(path: &Path, capacity: usize) -> Result<usize> {
  let model = load(path)?;
  let graph = model.graph.as_ref().ok_or("Missing ONNX graph")?;
  let axes = Graph {
    inputs: graph.input.iter().map(port).collect(),
    outputs: graph.output.iter().map(port).collect(),
    ..Graph::default()
  }
  .context_axes(capacity)?;
  Ok(axes.inputs.len() + axes.outputs.len())
}

/// Keep the original weights in place while editing the attention body.
pub(in crate::deploy::rk1828) fn current_rows(
  input: &Path,
  output: &Path,
  rows: usize,
) -> Result<()> {
  let mut model = load(input)?;
  let graph = model.graph.as_mut().ok_or("Missing ONNX graph")?;
  Graph::read(graph)
    .attention(attention::Action::CurrentRows { rows })?
    .apply(graph, BTreeMap::new())?;
  graph.value_info.clear();
  if rows == 4 {
    Graph::read(graph)
      .attention(attention::Action::SplitRotary)?
      .apply(graph, BTreeMap::new())?;
  }
  save(output, &model)?;
  Ok(())
}

#[test]
fn projected_delta_checks_exact_size_and_finite_values() -> Result<()> {
  let temp = tempfile::tempdir()?;
  let p = temp.path().join("delta.f32");
  fs::write(&p, [0; 4])?;
  assert!(delta_weights(&p).is_err());
  fs::write(&p, f32::INFINITY.to_le_bytes().repeat(32960))?;
  assert!(delta_weights(&p).is_err());
  Ok(())
}
