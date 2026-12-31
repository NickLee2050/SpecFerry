//! Gemma4 MoE Session router edits. Keep large external weights outside the protobuf.
use super::{FLOAT, INT64};
use onnx_protobuf::{
  attribute_proto::AttributeType, AttributeProto, GraphProto, NodeProto, TensorProto,
};
use specferry_inference::Result;
use std::{
  collections::{HashMap, HashSet},
  path::Path,
};

const EXPERTS: usize = 64;
const HIDDEN: usize = 2816;

fn weights(tensor: &TensorProto, base: &Path) -> Result<Vec<u8>> {
  const BYTES: usize = EXPERTS * HIDDEN * 4;
  if tensor.dims != [EXPERTS as i64, HIDDEN as i64] || tensor.data_type != FLOAT {
    return Err("Expected a 64 x 2816 FP32 Gemma4 router".into());
  }
  if tensor.external_data.is_empty() {
    if tensor.float_data.len() == EXPERTS * HIDDEN {
      return Ok(
        tensor
          .float_data
          .iter()
          .flat_map(|v| v.to_le_bytes())
          .collect(),
      );
    }
    if tensor.raw_data.len() != BYTES {
      return Err("Incomplete Gemma4 router weights".into());
    }
    return Ok(tensor.raw_data.clone());
  }
  super::proto::external(tensor, base, Some(BYTES))
}

fn replace(graph: &mut GraphProto, layer: usize, nodes: &[NodeProto], base: &Path) -> Result<()> {
  let p = &nodes[0];
  let softmax = &nodes[1];
  let rank = &nodes[11];
  let ops = [
    "Softmax",
    "Unsqueeze",
    "Unsqueeze",
    "Greater",
    "Cast",
    "Mul",
    "GreaterOrEqual",
    "Cast",
    "Mul",
    "Add",
    "ReduceSum",
    "Less",
  ];
  let attr = |key: &str| p.attribute.iter().find(|a| a.name == key);
  if p.input.len() != 2
    || p.output.len() != 1
    || attr("alpha").is_some_and(|a| a.f != 1.)
    || attr("transA").is_some_and(|a| a.i != 0)
    || attr("transB").map(|a| a.i) != Some(1)
    || !nodes[1..].iter().map(|n| n.op_type.as_str()).eq(ops)
    || softmax.input != p.output
    || softmax.output.len() != 1
    || nodes[2..4]
      .iter()
      .any(|n| n.input.first() != softmax.output.first())
    || rank.output.len() != 1
    || nodes[12].input.first() != rank.output.first()
  {
    return Err(format!("Unexpected ranked router at layer {layer}").into());
  }
  let tensor = graph
    .initializer
    .iter()
    .find(|t| t.name == p.input[1])
    .ok_or("Missing router")?;
  let raw = weights(tensor, base)?;
  let key = |s: &str| format!("gate{layer}_{s}");
  let mut constants = |name: &str, dims: &[i64], data_type, raw_data| {
    graph.initializer.push(TensorProto {
      name: key(name),
      dims: dims.to_vec(),
      data_type,
      raw_data,
      ..Default::default()
    });
  };
  for (name, values) in [
    ("axis", &[1i64][..]),
    ("start_0", &[0]),
    ("stop_0", &[1408]),
    ("start_1", &[1408]),
    ("stop_1", &[2816]),
    ("others_shape", &[1, 64, 1, -1]),
    ("candidate_shape", &[1, 1, 64, -1]),
    ("channel", &[1]),
    ("flat_shape", &[64, -1]),
  ] {
    constants(
      name,
      &[values.len() as i64],
      INT64,
      values.iter().flat_map(|x| x.to_le_bytes()).collect(),
    );
  }
  // Keep all 64 outputs in each GEMM. Split the reduction dimension at a group boundary.
  for (i, name) in ["weight_0", "weight_1"].into_iter().enumerate() {
    let start = i * HIDDEN * 2;
    let half = raw
      .chunks_exact(HIDDEN * 4)
      .flat_map(|row| row[start..start + HIDDEN * 2].iter().copied())
      .collect();
    constants(name, &[64, 1408], FLOAT, half);
  }
  for name in ["earlier", "later"] {
    let mask = (0..EXPERTS * EXPERTS)
      .flat_map(|n| {
        let earlier = n / EXPERTS < n % EXPERTS;
        ((earlier == (name == "earlier")) as u8 as f32).to_le_bytes()
      })
      .collect();
    constants(name, &[1, 64, 64, 1], FLOAT, mask);
  }
  let mut emit = |op: &str, inputs: &[&str], name: &str, attribute: Option<(&str, i64)>| {
    let output = match name {
      "sum" => p.output[0].clone(),
      "rank" => rank.output[0].clone(),
      _ => key(name),
    };
    let attribute = attribute.map(|(name, i)| {
      let mut a = AttributeProto {
        name: name.into(),
        ..Default::default()
      };
      if name == "perm" {
        a.type_ = AttributeType::INTS.into();
        a.ints = vec![1, 0];
      } else {
        a.type_ = AttributeType::INT.into();
        a.i = i;
      }
      a
    });
    graph.node.push(NodeProto {
      op_type: op.into(),
      name: key(name),
      attribute: attribute.into_iter().collect(),
      input: inputs
        .iter()
        .map(|&s| match s {
          "hidden" => p.input[0].clone(),
          "scores" => softmax.output[0].clone(),
          _ => key(s),
        })
        .collect(),
      output: vec![output],
      ..Default::default()
    });
    if name == "sum" {
      graph.node.push(softmax.clone());
    }
  };
  emit(
    "Slice",
    &["hidden", "start_0", "stop_0", "axis"],
    "split_0",
    None,
  );
  emit(
    "Gemm",
    &["split_0", "weight_0"],
    "part_0",
    Some(("transB", 1)),
  );
  emit(
    "Slice",
    &["hidden", "start_1", "stop_1", "axis"],
    "split_1",
    None,
  );
  emit(
    "Gemm",
    &["split_1", "weight_1"],
    "part_1",
    Some(("transB", 1)),
  );
  emit("Add", &["part_0", "part_1"], "sum", None);
  emit("Transpose", &["scores"], "transpose", Some(("perm", 0)));
  emit("Reshape", &["transpose", "others_shape"], "others", None);
  emit(
    "Reshape",
    &["transpose", "candidate_shape"],
    "candidate",
    None,
  );
  // Earlier expert IDs win ties. A rank of zero means no other expert wins.
  emit("Greater", &["others", "candidate"], "larger", None);
  emit(
    "GreaterOrEqual",
    &["others", "candidate"],
    "not_smaller",
    None,
  );
  emit("Cast", &["larger"], "gt_f", Some(("to", FLOAT.into())));
  emit("Mul", &["gt_f", "later"], "later_wins", None);
  emit("Cast", &["not_smaller"], "ge_f", Some(("to", FLOAT.into())));
  emit("Mul", &["ge_f", "earlier"], "earlier_wins", None);
  emit("Add", &["later_wins", "earlier_wins"], "beats", None);
  emit(
    "ReduceSum",
    &["beats", "channel"],
    "count",
    Some(("keepdims", 1)),
  );
  emit("Reshape", &["count", "flat_shape"], "flat", None);
  emit("Transpose", &["flat"], "rank", Some(("perm", 0)));
  Ok(())
}

pub(super) fn split(graph: &mut GraphProto, start: usize, end: usize, base: &Path) -> Result<()> {
  let mut layer = start;
  let mut iter = std::mem::take(&mut graph.node).into_iter();
  while let Some(node) = iter.next() {
    if node.op_type != "Gemm"
      || !node
        .input
        .get(1)
        .is_some_and(|n| n.contains(".router.proj.weight"))
    {
      graph.node.push(node);
      continue;
    }
    let mut block = vec![node];
    block.extend(iter.by_ref().take(12));
    if block.len() != 13 || layer >= end {
      return Err("Incomplete or extra Gemma4 router".into());
    }
    replace(graph, layer, &block, base)?;
    // Less still consumes the new rank tensor.
    graph.node.push(block.pop().unwrap());
    layer += 1;
  }
  if layer != end {
    return Err("Unexpected Gemma4 ranked router count".into());
  }
  let used: HashSet<_> = graph.node.iter().flat_map(|n| &n.input).collect();
  let live: HashSet<_> = graph.node.iter().flat_map(|n| &n.output).collect();
  graph.initializer.retain(|t| used.contains(&t.name));
  graph.value_info.retain(|v| live.contains(&v.name));
  Ok(())
}

pub(super) fn validate(graph: &GraphProto, start: usize, end: usize) -> Result<()> {
  const INPUTS: [&str; 6] = [
    "input_embeds",
    "attention_mask",
    "position_ids",
    "attention_mask_1",
    "position_ids_1",
    "num_logits_to_keep",
  ];
  let expected = &INPUTS[..if end == 30 { 6 } else { 5 }];
  if start >= end
    || end > 30
    || !graph
      .input
      .iter()
      .map(|v| v.name.as_str())
      .eq(expected.iter().copied())
  {
    return Err("Unexpected Gemma4 Session stage or inputs".into());
  }
  for v in &graph.input[..5] {
    if !v
      .type_
      .tensor_type()
      .shape
      .dim
      .get(1)
      .is_some_and(|d| !d.dim_param().is_empty())
    {
      return Err("Static Gemma4 Session sequence input".into());
    }
  }
  let mut deps: HashMap<&str, u8> = expected
    .iter()
    .enumerate()
    .map(|(i, &s)| (s, 1 << i))
    .collect();
  let mut casts = HashSet::<&String>::new();
  let mut routers = 0;
  for n in &graph.node {
    let get = |s: &String| deps.get(s.as_str()).copied().unwrap_or(0);
    let sources = n.input.iter().map(get).fold(0, |a, b| a | b);
    match n.op_type.as_str() {
      "TopK" => return Err("Unsafe TopK routing".into()),
      "GatherND"
        if n.input.len() != 2
          || !casts.contains(&n.input[0])
          || get(&n.input[1]) & !((1 << 2) | (1 << 4)) != 0 =>
      {
        return Err(format!("Unexpected GatherND outside mask construction: {}", n.name).into())
      }
      "Cast"
        if n
          .input
          .first()
          .is_some_and(|s| matches!(s.as_str(), "attention_mask" | "attention_mask_1")) =>
      {
        casts.extend(n.output.iter())
      }
      "GreaterOrEqual" if sources & 1 == 1 => routers += 1,
      _ => {}
    }
    for s in &n.output {
      deps.insert(s, sources);
    }
  }
  if routers != end - start {
    return Err(format!("Expected {} ranked routers, got {routers}", end - start).into());
  }
  Ok(())
}
