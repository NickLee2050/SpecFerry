use super::sdk::{self, check};
use super::{dtype_bytes, DataType, Graph, Result, TensorSpec};
use specferry_inference::sdk_timing::sdk_call;
use std::cell::Cell;
use std::ptr::{self, NonNull};

pub type TensorId = u32;

#[derive(Clone)]
pub struct TensorBinding {
  pub owner: Graph,
  pub id: TensorId,
}

#[derive(Clone)]
pub struct TensorCopyBinding {
  pub source: TensorBinding,
  pub destination: TensorBinding,
  pub spec: TensorSpec,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TensorTransfers {
  pub uploads: usize,
  pub upload_bytes: usize,
  pub reads: usize,
  pub read_bytes: usize,
}

thread_local! {
  static TRANSFERS: Cell<TensorTransfers> = Cell::default();
}

pub fn tensor_transfers() -> TensorTransfers {
  TRANSFERS.get()
}

fn transferred(write: bool, bytes: usize) {
  let mut stats = tensor_transfers();
  if write {
    stats.uploads += 1;
    stats.upload_bytes += bytes;
  } else {
    stats.reads += 1;
    stats.read_bytes += bytes;
  }
  TRANSFERS.set(stats);
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TensorReadback {
  #[default]
  SdkCopy,
  MappedHost,
}

fn sdk_dtype(dtype: DataType) -> sdk::vsi_nn_dtype_t {
  let vx_type = match dtype {
    DataType::Float16 => sdk::VSI_NN_TYPE_FLOAT16,
    DataType::Float32 => sdk::VSI_NN_TYPE_FLOAT32,
    DataType::Int32 => sdk::VSI_NN_TYPE_INT32,
    DataType::Bool8 => sdk::VSI_NN_TYPE_BOOL8,
  };
  let mut value = sdk::vsi_nn_dtype_t {
    fmt: sdk::VSI_NN_DIM_FMT_NCHW,
    vx_type,
    ..Default::default()
  };
  value.__bindgen_anon_1.qnt_type = sdk::VSI_NN_QNT_TYPE_NONE;
  value
}

/// The M1 graphs use SDK conversion including its FP16 rounding mode.
pub fn encode_floats(values: &[f32], dtype: DataType) -> Result<Vec<u8>> {
  if !matches!(dtype, DataType::Float16 | DataType::Float32) {
    return Err("floating constants require FP16 or FP32".into());
  }
  let width = dtype_bytes(dtype);
  let mut bytes = vec![
    0;
    values
      .len()
      .checked_mul(width)
      .ok_or("float byte count overflow")?
  ];
  let attr = sdk_dtype(dtype);
  for (&value, word) in values.iter().zip(bytes.chunks_exact_mut(width)) {
    if !value.is_finite() {
      return Err("nonfinite floating constant".into());
    }
    check(
      unsafe { sdk::vsi_nn_Float32ToDtype(value, word.as_mut_ptr(), &attr) },
      "encode float",
    )?;
  }
  Ok(bytes)
}

/// An SDK tensor wrapper never outlives its graph. The opaque pointer is only
/// dereferenced while the synchronous SDK is idle on this thread.
pub(super) struct NativeTensor<'a> {
  graph: &'a Graph,
  ptr: NonNull<sdk::vsi_nn_tensor_t>,
}

impl<'a> NativeTensor<'a> {
  pub fn get(graph: &'a Graph, id: TensorId) -> Result<Self> {
    graph.lease(id)?;
    let ptr = NonNull::new(unsafe { sdk::vsi_nn_GetTensor(graph.raw(), id) })
      .ok_or_else(|| format!("missing SDK tensor {id}"))?;
    Ok(Self { graph, ptr })
  }

  pub fn raw(&self) -> *mut sdk::vsi_nn_tensor_t {
    self.ptr.as_ptr()
  }

  pub fn attr(&self) -> sdk::vsi_nn_tensor_attr_t {
    unsafe { sdk::tensor_attr(self.raw()) }
  }

  pub fn vx(&self) -> sdk::vx_tensor {
    unsafe { sdk::tensor_handle(self.raw()).read() }
  }

  pub fn spec(&self) -> Result<TensorSpec> {
    let attr = self.attr();
    let dtype = match attr.dtype.vx_type {
      sdk::VSI_NN_TYPE_FLOAT16 => DataType::Float16,
      sdk::VSI_NN_TYPE_FLOAT32 => DataType::Float32,
      sdk::VSI_NN_TYPE_INT32 => DataType::Int32,
      sdk::VSI_NN_TYPE_BOOL8 => DataType::Bool8,
      _ => return Err("unexpected SDK tensor dtype".into()),
    };
    if attr.dtype.__bindgen_anon_1.qnt_type != sdk::VSI_NN_QNT_TYPE_NONE {
      return Err("expected an unquantized tensor".into());
    }
    let axes = attr.size.map(|d| d as usize);
    let shape = axes
      .get(..attr.dim_num as usize)
      .ok_or("unresolved SDK tensor rank")?;
    let spec = TensorSpec::new(dtype, shape);
    spec.bytes()?;
    Ok(spec)
  }

  pub fn ordinary(&self, mutable: bool) -> Result<sdk::vx_tensor> {
    let attr = self.attr();
    let vx = self.vx();
    if vx.is_null()
      || attr.vtl != 0
      || attr.is_created_from_handle != 0
      || (mutable && attr.is_const != 0)
    {
      return Err("expected an ordinary materialized SDK tensor".into());
    }
    Ok(vx)
  }

  fn replace(&self, mut alias: sdk::vx_tensor) -> Result<()> {
    let field = unsafe { sdk::tensor_handle(self.raw()) };
    if !self.vx().is_null() {
      let status = unsafe { sdk::vxReleaseTensor(field) };
      if status != 0 {
        if unsafe { sdk::vxReleaseTensor(&mut alias) } != 0 {
          self
            .graph
            .context()
            .release_failed("cannot release rejected alias");
        }
        return check(status, "release unused tensor allocation");
      }
    }
    unsafe { field.write(alias) };
    Ok(())
  }
}

fn allocate(
  graph: &Graph,
  mut attr: sdk::vsi_nn_tensor_attr_t,
  bytes: usize,
  initial: &[u8],
) -> Result<TensorId> {
  graph.check_building()?;
  let charge = graph
    .context()
    .memory()
    .reserve(attr.is_const != 0, bytes)?;
  let data = if initial.is_empty() {
    ptr::null_mut()
  } else {
    initial.as_ptr().cast_mut()
  };
  let id = sdk_call("vsi_nn_AddTensor", || {
    // The SDK copies initial data and owns the resulting tensor.
    let id = unsafe { sdk::vsi_nn_AddTensor(graph.raw(), sdk::SF_TENSOR_AUTO, &mut attr, data) };
    if id == sdk::SF_TENSOR_NA {
      return Err(format!("vsi_nn_AddTensor failed for {bytes} bytes").into());
    }
    Ok(id)
  })?;
  graph.record(id, charge);
  NativeTensor::get(graph, id)?;
  Ok(id)
}

pub fn add_tensor(
  graph: &Graph,
  spec: TensorSpec,
  constant: bool,
  initial: &[u8],
) -> Result<TensorId> {
  let bytes = spec.bytes()?;
  if (!initial.is_empty() || constant) && initial.len() != bytes {
    return Err("tensor initialization size mismatch".into());
  }
  let mut attr = sdk::vsi_nn_tensor_attr_t {
    dim_num: spec.shape.len() as u32,
    is_const: i32::from(constant),
    dtype: sdk_dtype(spec.dtype),
    ..Default::default()
  };
  for (dst, &src) in attr.size.iter_mut().zip(spec.shape.iter()) {
    *dst = src.try_into()?;
  }
  allocate(graph, attr, bytes, initial)
}

pub fn retain_tensor(owner: &Graph, id: TensorId, receiver: &Graph) -> Result<TensorId> {
  if !owner.same_context(receiver.context()) {
    return Err("shared tensors must belong to one context".into());
  }
  let source = NativeTensor::get(owner, id)?;
  let handle = source.ordinary(true)?;
  let lease = owner.lease(id)?;
  // Keep the wrapper's temporary backing charged until replacement succeeds.
  let shared = allocate(receiver, source.attr(), source.spec()?.bytes()?, &[])?;
  let destination = NativeTensor::get(receiver, shared)?;
  check(
    unsafe { sdk::vxRetainReference(handle.cast()) },
    "retain tensor",
  )?;
  destination.replace(handle)?;
  receiver.record(shared, lease);
  Ok(shared)
}

pub fn bind_tensor(
  binding: &TensorBinding,
  receiver: &Graph,
  expected: TensorSpec,
) -> Result<TensorId> {
  if NativeTensor::get(&binding.owner, binding.id)?.spec()? != expected {
    return Err("bound tensor differs from the expected shape or dtype".into());
  }
  retain_tensor(&binding.owner, binding.id, receiver)
}

pub(super) fn reshape_backing(graph: &Graph, id: TensorId, spec: TensorSpec) -> Result<TensorId> {
  let source = NativeTensor::get(graph, id)?;
  let actual = source.spec()?;
  if actual.dtype != spec.dtype || actual.elements()? != spec.elements()? {
    return Err("storage reshape must preserve dtype and size".into());
  }
  let input = source.ordinary(true)?;
  let lease = graph.lease(id)?;
  let mut dims = spec
    .shape
    .iter()
    .map(|&d| i32::try_from(d))
    .collect::<std::result::Result<Vec<_>, _>>()?;
  let output = add_tensor(graph, spec, false, &[])?;
  let wrapper = NativeTensor::get(graph, output)?;
  let mut alias = unsafe { sdk::vxReshapeTensor(input, dims.as_mut_ptr(), dims.len() as u32) };
  if alias.is_null() {
    return Err("cache alias creation returned null".into());
  }
  let status = unsafe { sdk::vxGetStatus(alias.cast()) };
  if status != 0 {
    if unsafe { sdk::vxReleaseTensor(&mut alias) } != 0 {
      graph
        .context()
        .release_failed("cannot release invalid reshaped tensor");
    }
    return Err(format!("reshape cache storage failed: SDK status={status}").into());
  }
  wrapper.replace(alias)?;
  graph.record(output, lease);
  Ok(output)
}

pub fn upload_tensor(graph: &Graph, id: TensorId, data: &[u8]) -> Result<()> {
  let tensor = NativeTensor::get(graph, id)?;
  if tensor.attr().is_const != 0 || data.len() != tensor.spec()?.bytes()? {
    return Err("upload requires a mutable tensor with an exact byte count".into());
  }
  sdk_call("vsi_nn_CopyDataToTensor", || {
    check(
      unsafe {
        sdk::vsi_nn_CopyDataToTensor(graph.raw(), tensor.raw(), data.as_ptr().cast_mut().cast())
      },
      "CopyDataToTensor",
    )
  })?;
  transferred(true, data.len());
  Ok(())
}

pub fn read_tensor(graph: &Graph, id: TensorId, method: TensorReadback) -> Result<Vec<u8>> {
  let tensor = NativeTensor::get(graph, id)?;
  let spec = tensor.spec()?;
  if method == TensorReadback::MappedHost {
    return read_tensor_region(graph, id, &[0; 8][..spec.shape.len()], spec.shape);
  }
  let bytes = spec.bytes()?;
  let data = sdk_call("vsi_nn_ConvertTensorToData", || {
    NonNull::new(unsafe { sdk::vsi_nn_ConvertTensorToData(graph.raw(), tensor.raw()) })
      .ok_or_else(|| "ConvertTensorToData returned null".into())
  })?;
  let result = unsafe {
    let packed = std::slice::from_raw_parts(data.as_ptr(), bytes).to_vec();
    sdk::vsi_nn_Free(data.as_ptr().cast());
    packed
  };
  transferred(false, bytes);
  Ok(result)
}

enum Transfer<'a> {
  Read(&'a mut Vec<u8>),
  Write(&'a [u8]),
}

pub(super) fn patch_layout(
  spec: TensorSpec,
  start: &[usize],
  end: &[usize],
) -> Result<([usize; 3], usize)> {
  spec.bytes()?;
  let rank = spec.shape.len();
  if rank > 3 || start.len() != rank || end.len() != rank {
    return Err("mapped transfer requires matching rank in 1..=3".into());
  }
  let mut length = [1; 3];
  for axis in 0..rank {
    if start[axis] >= end[axis] || end[axis] > spec.shape[axis] {
      return Err("mapped tensor region exceeds storage".into());
    }
    length[axis] = end[axis] - start[axis];
  }
  Ok((
    length,
    length.iter().product::<usize>() * dtype_bytes(spec.dtype),
  ))
}

pub(super) fn validate_stride(
  rank: usize,
  width: usize,
  length: [usize; 3],
  stride: [usize; 3],
) -> Result<()> {
  if stride[0] != width {
    return Err("mapped tensor stride does not match the element size".into());
  }
  let mut span = width * length[0];
  for axis in 1..rank {
    if stride[axis] < span {
      return Err("mapped tensor strides overlap".into());
    }
    span = (length[axis] - 1)
      .checked_mul(stride[axis])
      .and_then(|extra| span.checked_add(extra))
      .filter(|&n| n <= isize::MAX as usize)
      .ok_or("mapped tensor stride overflow")?;
  }
  Ok(())
}

fn transfer(
  graph: &Graph,
  id: TensorId,
  start: &[usize],
  end: &[usize],
  mut transfer: Transfer<'_>,
) -> Result<()> {
  let tensor = NativeTensor::get(graph, id)?;
  let write = matches!(transfer, Transfer::Write(_));
  let handle = tensor.ordinary(write)?;
  let spec = tensor.spec()?;
  let (length, bytes) = patch_layout(spec, start, end)?;
  let width = dtype_bytes(spec.dtype);
  let row_bytes = length[0] * width;
  let usage = match &mut transfer {
    Transfer::Write(data) => {
      if data.len() != bytes {
        return Err("mapped write byte count differs from the region".into());
      }
      sdk::VX_WRITE_ONLY
    }
    Transfer::Read(data) => {
      data.resize(bytes, 0);
      sdk::VX_READ_ONLY
    }
  };
  let mut stride = [0; 3];
  let mut map_id = 0;
  let mut pointer = ptr::null_mut();
  sdk_call("vxMapTensorPatch", || {
    check(
      unsafe {
        sdk::vxMapTensorPatch(
          handle,
          start.len(),
          start.as_ptr(),
          end.as_ptr(),
          &mut map_id,
          stride.as_mut_ptr(),
          &mut pointer,
          usage as i32,
          sdk::VX_MEMORY_TYPE_HOST as i32,
        )
      },
      "map tensor for host transfer",
    )
  })?;
  // Complete unmap even on invalid pointers or stride errors. No mapped
  // address is exposed to callers or kept across synchronous graph execution.
  let copied = (|| -> Result<()> {
    let pointer = NonNull::new(pointer.cast::<u8>()).ok_or("mapped tensor pointer is null")?;
    validate_stride(start.len(), width, length, stride)?;
    for plane in 0..length[2] {
      for row in 0..length[1] {
        let offset = plane * stride[2] + row * stride[1];
        let packed = (plane * length[1] + row) * row_bytes;
        unsafe {
          let mapped = pointer.as_ptr().add(offset);
          match &mut transfer {
            Transfer::Write(data) => {
              ptr::copy_nonoverlapping(data.as_ptr().add(packed), mapped, row_bytes)
            }
            Transfer::Read(data) => {
              ptr::copy_nonoverlapping(mapped, data.as_mut_ptr().add(packed), row_bytes)
            }
          }
        }
      }
    }
    Ok(())
  })();
  sdk_call("vxUnmapTensorPatch", || {
    check(
      unsafe { sdk::vxUnmapTensorPatch(handle, map_id) },
      "unmap host tensor transfer",
    )
  })?;
  copied?;
  transferred(write, bytes);
  Ok(())
}

pub fn read_tensor_region(
  graph: &Graph,
  id: TensorId,
  start: impl AsRef<[usize]>,
  end: impl AsRef<[usize]>,
) -> Result<Vec<u8>> {
  let mut data = Vec::new();
  read_tensor_region_into(graph, id, start, end, &mut data)?;
  Ok(data)
}

pub fn read_tensor_region_into(
  graph: &Graph,
  id: TensorId,
  start: impl AsRef<[usize]>,
  end: impl AsRef<[usize]>,
  data: &mut Vec<u8>,
) -> Result<()> {
  transfer(
    graph,
    id,
    start.as_ref(),
    end.as_ref(),
    Transfer::Read(data),
  )
}

pub fn upload_tensor_region(
  graph: &Graph,
  id: TensorId,
  start: impl AsRef<[usize]>,
  end: impl AsRef<[usize]>,
  data: &[u8],
) -> Result<()> {
  transfer(
    graph,
    id,
    start.as_ref(),
    end.as_ref(),
    Transfer::Write(data),
  )
}
