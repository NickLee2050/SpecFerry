use super::super::sdk::*;
use super::super::weights::CHUNK_LIMIT;
use super::super::{DataType::Float16, Result, TensorSpec, WeightRecord, WeightStore};
use super::{GraphBuilder, Op, Tensor};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LinearBackend {
  #[default]
  MatMul,
  FullyConnected,
  SharedFullyConnected,
}

fn matrix_shape(left: TensorSpec, right: TensorSpec, a: bool, b: bool) -> Result<TensorSpec> {
  let (x, y) = (left.shape, right.shape);
  if x.len() < 2 || y.len() < 2 || left.dtype != right.dtype || x[a as usize] != y[!b as usize] {
    return Err("matmul reduction dimensions disagree".into());
  }
  let mut shape = vec![y[b as usize], x[!a as usize]];
  for axis in 2..x.len().max(y.len()) {
    let m = x.get(axis).copied().unwrap_or(1);
    let n = y.get(axis).copied().unwrap_or(1);
    if m != n && m != 1 && n != 1 {
      return Err("matmul batch dimensions disagree".into());
    }
    shape.push(m.max(n));
  }
  Ok(TensorSpec::new(left.dtype, shape))
}

impl GraphBuilder {
  pub fn matmul_into(
    &self,
    left: Tensor,
    right: Tensor,
    output: Tensor,
    transpose_left: bool,
    transpose_right: bool,
  ) -> Result<()> {
    if matrix_shape(left.spec, right.spec, transpose_left, transpose_right)? != output.spec {
      return Err("matmul output shape disagrees with operands".into());
    }
    let mut node = self.node(VSI_NN_OP_MATRIXMUL, &[left, right], output)?;
    node.params().matrixmul.transpose = [i32::from(transpose_left), i32::from(transpose_right)];
    Ok(())
  }

  pub fn matmul(
    &self,
    left: Tensor,
    right: Tensor,
    shape: impl AsRef<[usize]>,
    transpose_left: bool,
    transpose_right: bool,
  ) -> Result<Tensor> {
    let expected = matrix_shape(left.spec, right.spec, transpose_left, transpose_right)?;
    if expected.shape.as_slice() != shape.as_ref() {
      return Err("matmul output dimensions disagree".into());
    }
    let output = self.tensor(expected)?;
    self.matmul_into(left, right, output, transpose_left, transpose_right)?;
    Ok(output)
  }

  pub fn fully_connected(
    &self,
    input: Tensor,
    weights: Tensor,
    immutable_shared_weights: bool,
    destination: Option<Tensor>,
  ) -> Result<Tensor> {
    let attr = self.native(weights)?.attr();
    let (data, matrix) = (input.spec.shape, weights.spec.shape);
    if input.spec.dtype != Float16
      || weights.spec.dtype != Float16
      || data.len() != 2
      || matrix.len() != 2
      || data[0] != matrix[0]
      || attr.vtl != 0
      || (attr.is_const == 0 && !immutable_shared_weights)
    {
      return Err("FCL expects FP16 [K,M] input and static [K,N] weights".into());
    }
    let spec = TensorSpec::new(Float16, [matrix[1], data[1]]);
    let output = match destination {
      None => self.tensor(spec)?,
      Some(t) if t.spec == spec => t,
      _ => return Err("invalid FCL output binding".into()),
    };
    let mut node = self.node(VSI_NN_OP_FCL, &[input, weights], output)?;
    node.params().fcl.weights = matrix[1].try_into()?;
    node.projection_rounding();
    Ok(output)
  }

  pub fn batch_pointwise_projection(&self, input: Tensor, weights: Tensor) -> Result<Tensor> {
    let attr = self.native(weights)?.attr();
    let (data, matrix) = (input.spec.shape, weights.spec.shape);
    if input.spec.dtype != Float16
      || weights.spec.dtype != Float16
      || data.len() != 2
      || data[1] != 16
      || matrix.len() != 4
      || matrix[..3] != [1, 1, data[0]]
      || matrix[3] == 0
      || attr.vtl != 0
      || attr.is_const != 0
    {
      return Err("pointwise projection requires FP16 [K,16] and [1,1,K,N]".into());
    }
    let rows = matrix[3];
    let x = self.reshape(input, [1, 1, data[0], 16])?;
    let output = self.tensor(TensorSpec::new(Float16, [1, 1, rows, 16]))?;
    let mut node = self.ports(VSI_NN_OP_CONV2D, &[x, weights], &[output], Some((3, 1)))?;
    // The anonymous struct also holds pool.local, initialized and owned by AddNode.
    let params = unsafe { &mut node.params().__bindgen_anon_1.conv2d };
    params.ksize = [1, 1];
    params.stride = [1, 1];
    params.pad = [0; 4];
    params.pad_type = VSI_NN_PAD_VALID;
    params.weights = rows.try_into()?;
    params.group = 1;
    params.dilation = [1, 1];
    params.multiplier = 0;
    node.projection_rounding();
    self.reshape(output, [rows, 16])
  }

  pub fn project(
    &self,
    input: Tensor,
    store: &WeightStore,
    record: &WeightRecord,
    backend: LinearBackend,
  ) -> Result<Tensor> {
    let data = input.spec.shape;
    let weight = record.spec.shape;
    if data.len() != 2
      || weight.len() != 2
      || data[0] != weight[0]
      || input.spec.dtype != Float16
      || record.spec.dtype != Float16
    {
      return Err("projection requires FP16 [K,tokens] and [K,N]".into());
    }
    match backend {
      LinearBackend::FullyConnected => {
        self.fully_connected(input, self.constant_weight(store, record)?, false, None)
      }
      LinearBackend::SharedFullyConnected => {
        if self.weights.is_none() {
          return Err("shared FCL requires a weight bank".into());
        }
        self.fully_connected(input, self.weight(store, record, record.spec)?, true, None)
      }
      LinearBackend::MatMul => {
        if weight[1] > 8192 {
          return Err("projection exceeds the validated two-block width".into());
        }
        self.project_chunks(input, store, record, 4096)
      }
    }
  }

  fn project_chunks(
    &self,
    input: Tensor,
    store: &WeightStore,
    matrix: &WeightRecord,
    rows: usize,
  ) -> Result<Tensor> {
    let (width, count) = (matrix.spec.shape[0], matrix.spec.shape[1]);
    let mut output = None;
    for start in (0..count).step_by(rows) {
      let n = (count - start).min(rows);
      let spec = TensorSpec::new(Float16, [width, n]);
      let part = self.weight_chunk(store, matrix, spec, start * width * 2)?;
      let result = self.matmul(input, part, [n, input.spec.shape[1]], false, true)?;
      output = Some(match output {
        Some(previous) => self.concat(previous, result, 0)?,
        None => result,
      });
    }
    output.ok_or_else(|| "empty projection".into())
  }

  pub fn linear(
    &self,
    input: Tensor,
    store: &WeightStore,
    matrix: &WeightRecord,
    bias: &WeightRecord,
    output_parts: usize,
    backend: LinearBackend,
  ) -> Result<Tensor> {
    let shape = matrix.spec.shape;
    if input.spec.dtype != Float16
      || input.spec.shape.len() != 2
      || matrix.spec.dtype != Float16
      || shape.len() != 2
      || shape[0] != input.spec.shape[0]
      || bias.spec != TensorSpec::new(Float16, [shape[1]])
      || output_parts == 0
      || shape[1] == 0
      || shape[1] % output_parts != 0
    {
      return Err("linear expects FP16 [K,tokens], [K,N], [N] with even output parts".into());
    }
    let projected = match backend {
      LinearBackend::FullyConnected if output_parts == 1 && matrix.bytes <= CHUNK_LIMIT => {
        self.fully_connected(input, self.constant_weight(store, matrix)?, false, None)?
      }
      LinearBackend::MatMul if output_parts == 1 => self.project(input, store, matrix, backend)?,
      LinearBackend::MatMul => {
        self.project_chunks(input, store, matrix, shape[1] / output_parts)?
      }
      _ => return Err("unsupported linear backend or FCL matrix size".into()),
    };
    self.binary(Op::Add, projected, self.weight(store, bias, bias.spec)?)
  }
}

#[test]
fn reduction_and_batch_axes_use_sdk_order() {
  let x = TensorSpec::new(Float16, [8, 3, 2]);
  let y = TensorSpec::new(Float16, [8, 5, 1]);
  assert_eq!(matrix_shape(x, y, false, true).unwrap().shape, [5, 3, 2]);
  assert!(matrix_shape(x, y, false, false).is_err());
  assert!(matrix_shape(x, TensorSpec::new(Float16, [5, 8, 3]), false, false).is_err());
}
