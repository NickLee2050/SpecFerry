//! Only the public SDK fields are accessed. Opaque members use offsets compiled
//! from the complete C types. All device pointers are confined to this API.
#![allow(
  non_upper_case_globals,
  non_camel_case_types,
  non_snake_case,
  dead_code
)]

use super::Result;
use std::mem::offset_of;

include!(concat!(env!("OUT_DIR"), "/sdk.rs"));

const _: () = {
  assert!(size_of::<vsi_nn_graph_t>() == SF_GRAPH_SIZE as usize);
  assert!(size_of::<vsi_nn_node_t>() == SF_NODE_SIZE as usize);
  assert!(size_of::<vsi_nn_tensor_t>() == SF_TENSOR_SIZE as usize);
  assert!(size_of::<vsi_nn_tensor_attr_t>() == SF_ATTR_SIZE as usize);
  assert!(size_of::<vsi_nn_nn_param_t>() == SF_PARAM_SIZE as usize);
  assert!(align_of::<vsi_nn_graph_t>() == SF_GRAPH_ALIGN as usize);
  assert!(align_of::<vsi_nn_node_t>() == SF_NODE_ALIGN as usize);
  assert!(align_of::<vsi_nn_tensor_t>() == SF_TENSOR_ALIGN as usize);
  assert!(offset_of!(vsi_nn_tensor_attr_t, dtype) == SF_ATTR_DTYPE as usize);
  assert!(offset_of!(vsi_nn_dtype_t, __bindgen_anon_1.qnt_type) == SF_DTYPE_QNT as usize);
};

/// The caller owns a live SDK graph for the duration of the read.
pub unsafe fn vx_graph_handle(graph: *mut vsi_nn_graph_t) -> vx_graph {
  graph
    .byte_add(SF_GRAPH_VX as usize)
    .cast::<vx_graph>()
    .read()
}

pub unsafe fn tensor_attr(tensor: *mut vsi_nn_tensor_t) -> vsi_nn_tensor_attr_t {
  tensor
    .byte_add(SF_TENSOR_ATTR as usize)
    .cast::<vsi_nn_tensor_attr_t>()
    .read()
}

pub unsafe fn tensor_handle(tensor: *mut vsi_nn_tensor_t) -> *mut vx_tensor {
  tensor.byte_add(SF_TENSOR_VX as usize).cast()
}

pub struct Node<'a> {
  raw: *mut vsi_nn_node_t,
  _graph: &'a super::Graph,
}

impl<'a> Node<'a> {
  /// The node was just created in this graph and has not escaped the builder.
  pub unsafe fn new(
    graph: &'a super::Graph,
    raw: *mut vsi_nn_node_t,
    inputs: &[u32],
    outputs: &[u32],
    exact: Option<(usize, usize)>,
  ) -> Result<Self> {
    if raw.is_null() {
      return Err("vsi_nn_AddNode returned null".into());
    }
    let count = |offset| raw.byte_add(offset as usize).cast::<u32>().read() as usize;
    let ids = |offset| raw.byte_add(offset as usize).cast::<*mut u32>().read();
    let (n, m) = (count(SF_INPUT_NUM), count(SF_OUTPUT_NUM));
    let (src, dst) = (ids(SF_INPUT_IDS), ids(SF_OUTPUT_IDS));
    if src.is_null()
      || dst.is_null()
      || n < inputs.len()
      || m < outputs.len()
      || exact.is_some_and(|expected| (n, m) != expected)
    {
      return Err("SDK node ports differ from the requested contract".into());
    }
    std::ptr::copy_nonoverlapping(inputs.as_ptr(), src, inputs.len());
    for slot in inputs.len()..n {
      src.add(slot).write(SF_TENSOR_NA);
    }
    std::ptr::copy_nonoverlapping(outputs.as_ptr(), dst, outputs.len());
    Ok(Self { raw, _graph: graph })
  }

  // Assign individual public members only. The SDK owns the union's local state.
  pub fn params(&mut self) -> &mut vsi_nn_nn_param_t {
    unsafe { &mut *self.raw.byte_add(SF_PARAM as usize).cast() }
  }

  pub fn projection_rounding(&mut self) {
    let vx = unsafe {
      &mut *self
        .raw
        .byte_add(SF_VX_PARAM as usize)
        .cast::<vsi_nn_vx_param_t>()
    };
    vx.overflow_policy = VX_CONVERT_POLICY_SATURATE as i32;
    vx.rounding_policy = VX_ROUND_POLICY_TO_NEAREST_EVEN as i32;
    vx.down_scale_size_rounding = SF_FLOOR as i32;
  }
}

pub fn check(status: i32, operation: &str) -> Result<()> {
  if status != 0 {
    return Err(format!("{operation} failed: SDK status={status}").into());
  }
  Ok(())
}

pub fn verify_version() -> Result<()> {
  let linked = unsafe {
    [
      vsi_nn_GetVersionMajor(),
      vsi_nn_GetVersionMinor(),
      vsi_nn_GetVersionPatch(),
    ]
  };
  if linked
    != [
      VSI_NN_VERSION_MAJOR,
      VSI_NN_VERSION_MINOR,
      VSI_NN_VERSION_PATCH,
    ]
  {
    return Err(format!("linked ovxlib version differs from SDK headers: {linked:?}").into());
  }
  Ok(())
}
