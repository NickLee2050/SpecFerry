use super::super::sdk::*;
use super::super::{
  tensor::reshape_backing, validate_cache_append, DataType, Result, TensorSpec, WeightRecord,
  WeightStore,
};
use super::{GraphBuilder, LinearBackend, Op, Tensor};
use DataType::{Bool8, Float16, Float32, Int32};

pub fn indexed_append(
  g: &GraphBuilder,
  column: Tensor,
  index: Tensor,
  storage: Tensor,
) -> Result<Tensor> {
  // The SDK fails during reshape for the three-dimensional multi-head writer.
  validate_cache_append(column.spec, index.spec, storage.spec)?;
  g.node(VSI_NN_OP_TENSORSTACKCONCAT, &[column, index], storage)?
    .params()
    .tensorstackconcat
    .axis = 1;
  Ok(storage)
}

pub fn storage_reshape(
  g: &GraphBuilder,
  source: Tensor,
  shape: impl AsRef<[usize]>,
) -> Result<Tensor> {
  g.native(source)?;
  let spec = TensorSpec::new(source.spec.dtype, shape);
  Ok(Tensor {
    id: reshape_backing(&g.graph, source.id, spec)?,
    spec,
  })
}

impl GraphBuilder {
  pub fn normalize(&self, input: Tensor, mean: bool, epsilon: f32, axis: usize) -> Result<Tensor> {
    if input.spec.dtype != Float32 || !epsilon.is_finite() || epsilon <= 0.0 {
      return Err("normalization requires FP32 and a finite positive epsilon".into());
    }
    let squares = self.binary(Op::Multiply, input, input)?;
    let reduced = self.reduce(squares, mean, axis)?;
    let sum = self.binary(Op::Add, reduced, self.scalar(epsilon, Float32)?)?;
    let inverse = self.unary(Op::Rsqrt, sum, Float32)?;
    self.binary(Op::Multiply, input, inverse)
  }

  pub fn layer_norm(
    &self,
    input: Tensor,
    scale: Tensor,
    bias: Tensor,
    epsilon: f32,
  ) -> Result<Tensor> {
    if input.spec.dtype != Float16
      || input.spec.shape.len() != 2
      || scale.spec != TensorSpec::new(Float32, [input.spec.shape[0], 1])
      || bias.spec != scale.spec
    {
      return Err("layer norm requires FP16 [width,tokens] and FP32 [width,1] affine".into());
    }
    let values = self.convert(input, Float32)?;
    let centered = self.binary(Op::Subtract, values, self.reduce(values, true, 0)?)?;
    let normalized = self.normalize(centered, true, epsilon, 0)?;
    let scaled = self.binary(Op::Multiply, normalized, scale)?;
    self.convert(self.binary(Op::Add, scaled, bias)?, Float16)
  }

  pub fn rms_norm(
    &self,
    input: Tensor,
    scale: Tensor,
    epsilon: f32,
    scale_offset: f32,
    output_type: DataType,
  ) -> Result<Tensor> {
    let normalized = self.normalize(self.convert(input, Float32)?, true, epsilon, 0)?;
    let weight = self.convert(scale, Float32)?;
    let weight = self.binary(Op::Add, weight, self.scalar(scale_offset, Float32)?)?;
    let mut shape = vec![1; input.spec.shape.len()];
    shape[0] = input.spec.shape[0];
    let result = self.binary(Op::Multiply, normalized, self.reshape(weight, shape)?)?;
    self.convert(result, output_type)
  }

  pub(super) fn compare(
    &self,
    left: Tensor,
    right: Tensor,
    spec: TensorSpec,
    operation: u32,
  ) -> Result<Tensor> {
    let output = self.tensor(spec)?;
    self
      .node(VSI_NN_OP_RELATIONAL_OPS, &[left, right], output)?
      .params()
      .relational_ops
      .op = operation;
    Ok(output)
  }

  pub fn select(&self, mask: Tensor, left: Tensor, right: Tensor) -> Result<Tensor> {
    if mask.spec.dtype != Bool8 || left.spec.dtype != right.spec.dtype {
      return Err("select requires a boolean mask and matching tensor dtypes".into());
    }
    let output = self.tensor(left.spec)?;
    self.node(VSI_NN_OP_SELECT, &[mask, left, right], output)?;
    Ok(output)
  }
}

pub struct AttentionResult {
  pub attended: Tensor,
  pub probabilities: Tensor,
}

pub fn attention_core(
  g: &GraphBuilder,
  query: Tensor,
  keys: Tensor,
  values: Tensor,
  valid_length: Tensor,
  scale: f32,
) -> Result<AttentionResult> {
  let (q, k) = (query.spec.shape, keys.spec.shape);
  let count = valid_length.spec.elements()?;
  if q.len() != 3
    || k.len() != 3
    || keys.spec != values.spec
    || q[0] != k[0]
    || q[2] != k[2]
    || !scale.is_finite()
    || scale <= 0.0
    || query.spec.dtype != Float16
    || keys.spec.dtype != Float16
    || valid_length.spec.dtype != Int32
    || (count != 1 && count != q[1])
  {
    return Err("attention Q/K/V contract mismatch".into());
  }
  let (dimension, capacity, groups, heads) = (k[0], k[1], q[1], k[2]);
  let scores = g.matmul(query, keys, [capacity, groups, heads], false, true)?;
  let scores = g.binary(Op::Multiply, scores, g.scalar(scale, Float16)?)?;
  // Rank-three softmax did not honor the token axis on this SDK.
  let scores = g.reshape(g.convert(scores, Float32)?, [capacity, groups * heads])?;
  let positions = (0..i32::try_from(capacity)?)
    .flat_map(i32::to_le_bytes)
    .collect::<Vec<_>>();
  let positions = g.constant(TensorSpec::new(Int32, [capacity, 1]), &positions)?;
  let limits = if count == 1 {
    valid_length
  } else {
    let mut limits = g.reshape(valid_length, [1, groups])?;
    let mut copied = 1;
    while copied < heads {
      let added = copied.min(heads - copied);
      let repeated = if added == copied {
        limits
      } else {
        g.slice(limits, [0, 0], [1, groups * added])?
      };
      limits = g.concat(limits, repeated, 1)?;
      copied += added;
    }
    limits
  };
  let shape = [capacity, if count == 1 { 1 } else { groups * heads }];
  let valid = g.compare(
    positions,
    limits,
    TensorSpec::new(Bool8, shape),
    VSI_NN_RELATIONAL_OPS_LESS,
  )?;
  let masked = g.select(valid, scores, g.scalar(-1e9, Float32)?)?;
  let fp32 = g.tensor(masked.spec)?;
  let mut softmax = g.node(VSI_NN_OP_SOFTMAX, &[masked], fp32)?;
  softmax.params().softmax.axis = 0;
  softmax.params().softmax.beta = 1.0;
  let probabilities = g.reshape(g.convert(fp32, Float16)?, [capacity, groups, heads])?;
  let result = g.matmul(
    probabilities,
    values,
    [dimension, groups, heads],
    false,
    false,
  )?;
  let attended = g.reshape(result, [dimension, groups * heads])?;
  Ok(AttentionResult {
    attended,
    probabilities,
  })
}

pub fn swiglu(
  g: &GraphBuilder,
  input: Tensor,
  weights: &WeightStore,
  gate: &WeightRecord,
  up: &WeightRecord,
  down: &WeightRecord,
  backend: LinearBackend,
) -> Result<Tensor> {
  let gated = g.project(input, weights, gate, backend)?;
  let values = g.project(input, weights, up, backend)?;
  let activated = g.unary(Op::Swish, gated, Float16)?;
  g.project(
    g.binary(Op::Multiply, activated, values)?,
    weights,
    down,
    backend,
  )
}
