use super::super::sdk::{self, *};
use super::super::tensor::NativeTensor;
use super::super::weights::CHUNK_LIMIT;
use super::super::{
  add_tensor, bind_tensor, encode_floats, prepare_weight_chunk, Context, DataType, Graph, Result,
  TensorBinding, TensorId, TensorSpec, WeightBank, WeightRecord, WeightStore,
  SEGMENT_PAYLOAD_LIMIT,
};
use specferry_inference::sdk_timing::sdk_call;
use std::cell::RefCell;
use std::ptr;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Tensor {
  pub id: TensorId,
  pub spec: TensorSpec,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Op {
  Add,
  Multiply,
  Subtract,
  Maximum,
  Minimum,
  Sigmoid,
  Relu,
  Swish,
  Rsqrt,
  DataConvert,
}

/// Constructs one graph. SDK views borrow stable graph-owned arrays and paths.
/// The builder never executes during construction except for Setup and Verify.
pub struct GraphBuilder {
  pub graph: Graph,
  pub(super) weights: Option<WeightBank>,
  weight_inputs: RefCell<Vec<TensorId>>,
}

impl GraphBuilder {
  pub fn new(
    context: &Context,
    tensors: usize,
    nodes: usize,
    weights: Option<&WeightBank>,
  ) -> Result<Self> {
    Ok(Self {
      graph: Graph::new(context, tensors, nodes)?,
      weights: weights.cloned(),
      weight_inputs: RefCell::default(),
    })
  }

  pub fn tensor(&self, spec: TensorSpec) -> Result<Tensor> {
    Ok(Tensor {
      id: add_tensor(&self.graph, spec, false, &[])?,
      spec,
    })
  }

  pub fn constant(&self, spec: TensorSpec, bytes: &[u8]) -> Result<Tensor> {
    Ok(Tensor {
      id: add_tensor(&self.graph, spec, true, bytes)?,
      spec,
    })
  }

  pub fn floats(
    &self,
    values: &[f32],
    shape: impl AsRef<[usize]>,
    dtype: DataType,
  ) -> Result<Tensor> {
    let spec = TensorSpec::new(dtype, shape);
    if spec.elements()? != values.len() {
      return Err("floating constant shape mismatch".into());
    }
    self.constant(spec, &encode_floats(values, dtype)?)
  }

  pub fn scalar(&self, value: f32, dtype: DataType) -> Result<Tensor> {
    self.floats(&[value], [1], dtype)
  }

  pub fn integer(&self, value: i32) -> Result<Tensor> {
    self.constant(TensorSpec::new(DataType::Int32, [1]), &value.to_le_bytes())
  }

  pub fn constant_weight(&self, store: &WeightStore, record: &WeightRecord) -> Result<Tensor> {
    if record.bytes > SEGMENT_PAYLOAD_LIMIT {
      return Err("constant weight exceeds the tensor payload limit".into());
    }
    let mut data = Vec::with_capacity(record.bytes);
    for first in (0..record.bytes).step_by(CHUNK_LIMIT) {
      data.extend(store.read(record, first, CHUNK_LIMIT.min(record.bytes - first))?);
    }
    self
      .constant(record.spec, &data)
      .map_err(|e| format!("cannot load constant weight {}: {e}", record.name).into())
  }

  pub fn weight(
    &self,
    store: &WeightStore,
    record: &WeightRecord,
    expected: TensorSpec,
  ) -> Result<Tensor> {
    if record.spec != expected {
      return Err(format!("weight contract differs: {}", record.name).into());
    }
    self.weight_chunk(store, record, expected, 0)
  }

  pub fn weight_chunk(
    &self,
    store: &WeightStore,
    record: &WeightRecord,
    spec: TensorSpec,
    offset: usize,
  ) -> Result<Tensor> {
    if let Some(bank) = &self.weights {
      let id = bank.bind(&self.graph, store, record, spec, offset)?;
      self.weight_inputs.borrow_mut().push(id);
      Ok(Tensor { id, spec })
    } else {
      self.constant(spec, &prepare_weight_chunk(store, record, spec, offset)?)
    }
  }

  pub fn share(&self, owner: &GraphBuilder, source: Tensor) -> Result<Tensor> {
    self.bind(&owner.graph.binding(source.id), source.spec)
  }

  pub fn bind(&self, source: &TensorBinding, spec: TensorSpec) -> Result<Tensor> {
    Ok(Tensor {
      id: bind_tensor(source, &self.graph, spec)?,
      spec,
    })
  }

  pub(super) fn native(&self, tensor: Tensor) -> Result<NativeTensor<'_>> {
    let raw = NativeTensor::get(&self.graph, tensor.id)?;
    if raw.spec()? != tensor.spec {
      return Err(
        format!(
          "SDK tensor {} differs from the declared contract",
          tensor.id
        )
        .into(),
      );
    }
    Ok(raw)
  }

  fn ids(&self, tensors: &[Tensor]) -> Result<Vec<u32>> {
    tensors
      .iter()
      .map(|&tensor| {
        self.native(tensor)?;
        Ok(tensor.id)
      })
      .collect()
  }

  pub(super) fn ports(
    &self,
    op: u32,
    inputs: &[Tensor],
    outputs: &[Tensor],
    exact: Option<(usize, usize)>,
  ) -> Result<sdk::Node<'_>> {
    self.graph.check_building()?;
    let inputs = self.ids(inputs)?;
    let outputs = self.ids(outputs)?;
    let (n, m) = exact.unwrap_or((0, 0));
    sdk_call("vsi_nn_AddNode", || {
      // Each AddNode returns a fresh SDK-owned node. Node cannot outlive the graph.
      unsafe {
        let raw = vsi_nn_AddNode(
          self.graph.raw(),
          op,
          n.try_into()?,
          m.try_into()?,
          ptr::null_mut(),
        );
        sdk::Node::new(&self.graph, raw, &inputs, &outputs, exact)
      }
    })
  }

  pub(super) fn node(&self, op: u32, inputs: &[Tensor], output: Tensor) -> Result<sdk::Node<'_>> {
    self.ports(op, inputs, &[output], None)
  }

  pub fn copy(&self, source: Tensor, output: Tensor) -> Result<()> {
    if source.spec.elements()? != output.spec.elements()? {
      return Err("copy tensor element counts differ".into());
    }
    self.node(VSI_NN_OP_DATACONVERT, &[source], output)?;
    Ok(())
  }

  pub fn unary(&self, op: Op, input: Tensor, dtype: DataType) -> Result<Tensor> {
    let code = match op {
      Op::Sigmoid => VSI_NN_OP_SIGMOID,
      Op::Swish => VSI_NN_OP_SWISH,
      Op::Relu => VSI_NN_OP_RELU,
      Op::Rsqrt => VSI_NN_OP_RSQRT,
      Op::DataConvert => VSI_NN_OP_DATACONVERT,
      _ => return Err("expected a unary operator".into()),
    };
    let output = self.tensor(TensorSpec::new(dtype, input.spec.shape))?;
    let mut node = self.node(code, &[input], output)?;
    if op == Op::Swish {
      node.params().swish.beta = 1.0;
      node.params().swish.type_ = VSI_NN_SWISH;
    }
    Ok(output)
  }

  pub fn convert(&self, input: Tensor, dtype: DataType) -> Result<Tensor> {
    self.unary(Op::DataConvert, input, dtype)
  }

  pub fn binary(&self, op: Op, left: Tensor, right: Tensor) -> Result<Tensor> {
    let code = match op {
      Op::Add => VSI_NN_OP_ADD,
      Op::Multiply => VSI_NN_OP_MULTIPLY,
      Op::Subtract => VSI_NN_OP_SUBTRACT,
      Op::Maximum => VSI_NN_OP_MAXIMUM,
      Op::Minimum => VSI_NN_OP_MINIMUM,
      _ => return Err("expected a binary operator".into()),
    };
    if right.spec.shape.len() > left.spec.shape.len()
      || right
        .spec
        .shape
        .iter()
        .zip(left.spec.shape.iter())
        .any(|(&b, &a)| b != 1 && b != a)
    {
      return Err("invalid binary broadcast".into());
    }
    let output = self.tensor(left.spec)?;
    let mut node = self.node(code, &[left, right], output)?;
    if op == Op::Multiply {
      node.params().multiply.scale = 1.0;
    }
    Ok(output)
  }

  pub fn reshape(&self, input: Tensor, shape: impl AsRef<[usize]>) -> Result<Tensor> {
    let spec = TensorSpec::new(input.spec.dtype, shape);
    if spec.elements()? != input.spec.elements()? {
      return Err("reshape changes element count".into());
    }
    let output = self.tensor(spec)?;
    let mut node = self.node(VSI_NN_OP_RESHAPE, &[input], output)?;
    node.params().reshape.size = self.graph.params(&spec.shape)?;
    node.params().reshape.dim_num = spec.shape.len() as u32;
    Ok(output)
  }

  pub fn permute(&self, input: Tensor, order: impl AsRef<[usize]>) -> Result<Tensor> {
    let order = order.as_ref();
    if order.len() != input.spec.shape.len() || order.is_empty() {
      return Err("permutation rank differs from input".into());
    }
    let mut shape = Vec::with_capacity(order.len());
    for (index, &axis) in order.iter().enumerate() {
      if axis >= order.len() || order[..index].contains(&axis) {
        return Err("permutation must contain each input axis exactly once".into());
      }
      shape.push(input.spec.shape[axis]);
    }
    let output = self.tensor(TensorSpec::new(input.spec.dtype, shape))?;
    let mut node = self.node(VSI_NN_OP_PERMUTE, &[input], output)?;
    node.params().permute.perm = self.graph.params(order)?;
    node.params().permute.dim_num = order.len() as u32;
    Ok(output)
  }

  pub fn slice(
    &self,
    input: Tensor,
    start: impl AsRef<[usize]>,
    length: impl AsRef<[usize]>,
  ) -> Result<Tensor> {
    let (start, length) = (start.as_ref(), length.as_ref());
    if start.len() != input.spec.shape.len() || start.len() != length.len() {
      return Err("slice rank mismatch".into());
    }
    for axis in 0..start.len() {
      let bound = input.spec.shape[axis];
      if start[axis] > bound || length[axis] > bound - start[axis] {
        return Err("slice exceeds input".into());
      }
    }
    let output = self.tensor(TensorSpec::new(input.spec.dtype, length))?;
    let mut node = self.node(VSI_NN_OP_SLICE, &[input], output)?;
    node.params().slice.dims = start.len() as u32;
    node.params().slice.start = self.graph.params(start)?;
    node.params().slice.length = self.graph.params(length)?;
    Ok(output)
  }

  pub fn concat(&self, left: Tensor, right: Tensor, axis: usize) -> Result<Tensor> {
    let mut shape = left.spec.shape.to_vec();
    if left.spec.dtype != right.spec.dtype
      || shape.len() != right.spec.shape.len()
      || axis >= shape.len()
      || shape
        .iter()
        .enumerate()
        .any(|(i, &n)| i != axis && n != right.spec.shape[i])
    {
      return Err("concat shape/type mismatch".into());
    }
    shape[axis] += right.spec.shape[axis];
    let output = self.tensor(TensorSpec::new(left.spec.dtype, shape))?;
    self
      .node(VSI_NN_OP_CONCAT, &[left, right], output)?
      .params()
      .concat
      .axis = axis as u32;
    Ok(output)
  }

  pub fn reduce(&self, input: Tensor, mean: bool, axis: usize) -> Result<Tensor> {
    let mut shape = input.spec.shape.to_vec();
    *shape.get_mut(axis).ok_or("reduction axis exceeds rank")? = 1;
    let output = self.tensor(TensorSpec::new(input.spec.dtype, shape))?;
    let mut node = self.node(VSI_NN_OP_REDUCE, &[input], output)?;
    let kind = if mean {
      VSI_NN_REDUCE_MEAN
    } else {
      VSI_NN_REDUCE_SUM
    };
    node.params().reduce.type_ = kind as i32;
    node.params().reduce.axis = self.graph.params(&[axis])?.cast();
    node.params().reduce.axis_num = 1;
    node.params().reduce.keep_dim = 1;
    Ok(output)
  }

  fn gather_spec(input: Tensor, indices: Tensor, axis: usize) -> Result<TensorSpec> {
    let mut shape = input.spec.shape.to_vec();
    if axis >= shape.len() || indices.spec.dtype != DataType::Int32 || indices.spec.shape.len() != 1
    {
      return Err("gather expects a valid axis and an INT32 index vector".into());
    }
    shape[axis] = indices.spec.shape[0];
    Ok(TensorSpec::new(input.spec.dtype, shape))
  }

  pub fn gather(&self, input: Tensor, indices: Tensor, axis: usize) -> Result<Tensor> {
    let output = self.tensor(Self::gather_spec(input, indices, axis)?)?;
    self.gather_node(input, indices, axis, output)?;
    Ok(output)
  }

  pub fn gather_into(
    &self,
    input: Tensor,
    indices: Tensor,
    axis: usize,
    output: Tensor,
  ) -> Result<()> {
    if output.spec != Self::gather_spec(input, indices, axis)? {
      return Err("invalid gather output contract".into());
    }
    self.gather_node(input, indices, axis, output)
  }

  fn gather_node(&self, input: Tensor, indices: Tensor, axis: usize, output: Tensor) -> Result<()> {
    self
      .node(VSI_NN_OP_GATHER, &[input, indices], output)?
      .params()
      .gather
      .axis = axis as i32;
    Ok(())
  }

  pub fn argmax(&self, input: Tensor, axis: usize) -> Result<Tensor> {
    let mut shape = input.spec.shape.to_vec();
    if axis >= shape.len() {
      return Err("argmax axis exceeds rank".into());
    }
    shape.remove(axis);
    if shape.is_empty() {
      shape.push(1);
    }
    let output = self.tensor(TensorSpec::new(DataType::Int32, shape))?;
    self
      .node(VSI_NN_OP_ARGMAX, &[input], output)?
      .params()
      .argmax
      .axis = axis as i32;
    Ok(output)
  }

  pub fn setup(&self, inputs: &[Tensor], outputs: &[Tensor]) -> Result<()> {
    let mut ids = self.ids(inputs)?;
    ids.extend_from_slice(&self.weight_inputs.borrow());
    self.graph.setup(ids, self.ids(outputs)?)
  }

  pub fn verify(&self) -> Result<()> {
    self.graph.verify()
  }

  pub fn compile(&self, inputs: &[Tensor], outputs: &[Tensor]) -> Result<()> {
    self.setup(inputs, outputs)?;
    self.verify()
  }

  pub fn run(&self) -> Result<()> {
    self.graph.run()
  }
}
