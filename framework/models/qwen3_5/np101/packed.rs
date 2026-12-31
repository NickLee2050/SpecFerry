//! The two UINT8 projections bracket a four-tap OpenCL front end and an NBG
//! combining the four state products. The current and next states never alias.
use crate::api::*;
use specferry_inference::{artifacts::Dtype, text::np101::packed::*};
use std::{path::Path, rc::Rc};

fn spec(index: usize) -> TensorSpec {
  let (ty, dims) = SLOTS[index];
  TensorSpec::new(
    match ty {
      Dtype::F16 => DataType::Float16,
      Dtype::F32 => DataType::Float32,
      Dtype::I32 => DataType::Int32,
    },
    dims,
  )
}

pub(super) struct Front;
impl OpenClOp for Front {
  const NAME: &'static str = "com.ljmicrocorp.extension.cl.sf_delta_frontpacked";
  const SOURCE: &'static std::ffi::CStr = match std::ffi::CStr::from_bytes_with_nul(
    concat!(include_str!("delta_front.cl"), "\0").as_bytes(),
  ) {
    Ok(source) => source,
    Err(_) => panic!("OpenCL source must not contain embedded NULs"),
  };
  const INPUTS: usize = 5;
  const PORTS: usize = FRONT.len();
  const LOCAL: [usize; 3] = [16, 1, 1];
  const GLOBAL: [usize; 3] = [16, 512, 1];
  fn port(index: usize) -> TensorSpec {
    spec(FRONT[index])
  }
}

pub(super) fn compile(
  owner: &GraphBuilder,
  kernel: &Rc<OpenClKernel>,
  layer: usize,
  projection: &Path,
  bindings: [Tensor; 6],
) -> Result<HybridGraph> {
  let dir = projection
    .parent()
    .ok_or("missing DeltaNet binary directory")?;
  let coeff = std::fs::read(dir.join(coeff_file(layer)))?;
  if coeff.len() != COEFF_BYTES
    || coeff
      .chunks_exact(4)
      .any(|word| !f32::from_le_bytes(word.try_into().unwrap()).is_finite())
  {
    return Err("invalid DeltaNet coefficients".into());
  }
  let mut graph = HybridGraph::new(owner, kernel)?;
  let mut tensors = Vec::with_capacity(SLOTS.len());
  for i in 0..SLOTS.len() {
    let expected = spec(i);
    let tensor = if let Some(j) = BORROWED.iter().position(|&slot| slot == i) {
      bindings[j]
    } else {
      owner.tensor(expected)?
    };
    if tensor.spec != expected || tensors.iter().any(|t: &Tensor| t.id == tensor.id) {
      return Err("packed DeltaNet binding mismatch".into());
    }
    tensors.push(tensor);
  }
  let ports = |slots: &[usize]| slots.iter().map(|&i| tensors[i]).collect::<Vec<_>>();
  graph.import(projection, PROJECTION_BYTES, 1, &ports(PROJECTION))?;
  graph.opencl(Front::INPUTS, &ports(FRONT))?;
  graph.import(
    &dir.join(PRODUCTS_FILE),
    PRODUCTS_BYTES,
    6,
    &ports(PRODUCTS),
  )?;
  graph.import(
    &dir.join(output_file(layer)),
    OUTPUT_BYTES,
    2,
    &ports(OUTPUT),
  )?;
  graph.verify()?;
  upload_tensor(&owner.graph, tensors[4].id, &coeff)?;
  Ok(graph)
}
