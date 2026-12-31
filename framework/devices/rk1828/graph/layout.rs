use super::Region;
use crate::sdk::*;

fn shape(a: &rknn3_tensor_attr) -> Option<&[u32]> {
  a.shape
    .get(..a.n_dims as usize)
    .filter(|dims| !dims.is_empty())
}

fn strides(a: &rknn3_tensor_attr) -> Option<&[u64]> {
  a.stride
    .get(..a.n_stride as usize)
    .filter(|dims| !dims.is_empty())
}

pub(super) fn same_shape(a: &rknn3_tensor_attr, b: &rknn3_tensor_attr) -> bool {
  a.n_elems != 0
    && a.n_elems == b.n_elems
    && a.dtype == b.dtype
    && a.layout == b.layout
    && a.qnt_type == RKNN3_TENSOR_QNT_NONE
    && b.qnt_type == RKNN3_TENSOR_QNT_NONE
    && shape(a).is_some()
    && shape(a) == shape(b)
}

pub(super) fn same_layout(a: &rknn3_tensor_attr, b: &rknn3_tensor_attr) -> bool {
  same_shape(a, b) && strides(a).is_some() && strides(a) == strides(b)
}

// A two-core producer may also publish a complete tensor on its first core.
// The binding checks both physical allocations separately at submission.
pub(super) fn can_borrow(
  producer: u32,
  consumer: u32,
  attr: &rknn3_tensor_attr,
  bytes: u64,
) -> bool {
  let width = match attr.dtype {
    RKNN3_TENSOR_FLOAT16 => 2,
    RKNN3_TENSOR_FLOAT32 => 4,
    _ => return false,
  };
  let single = producer.is_power_of_two() && producer & consumer != 0;
  let gathered = consumer.is_power_of_two()
    && consumer < 128
    && producer == 3 * consumer
    && attr.core_id == consumer.trailing_zeros() as i32
    && attr.layout == RKNN3_TENSOR_UNDEFINED
    && compact(attr, RKNN3_TENSOR_FLOAT16)
    && attr.aligned_size == u64::from(attr.n_elems) * width;
  (single || gathered)
    && u64::from(attr.n_elems) * width <= attr.aligned_size
    && attr.aligned_size <= bytes
}

pub(super) fn row_bytes(a: &rknn3_tensor_attr) -> usize {
  let bytes = u64::from(a.n_elems) * 2;
  if a.dtype == RKNN3_TENSOR_FLOAT16
    && bytes <= a.aligned_size
    && shape(a).and_then(|s| s.last()) == Some(&a.n_elems)
    && strides(a).and_then(|s| s.last()) == Some(&1)
  {
    bytes as usize
  } else {
    0
  }
}

pub(super) fn compact(a: &rknn3_tensor_attr, dtype: rknn3_tensor_type) -> bool {
  let (Some(dims), Some(strides)) = (shape(a), strides(a)) else {
    return false;
  };
  if a.dtype != dtype || a.qnt_type != RKNN3_TENSOR_QNT_NONE || dims.len() != strides.len() {
    return false;
  }
  let bytes = if dtype == RKNN3_TENSOR_FLOAT16 { 2 } else { 4 };
  let capacity = a.aligned_size / bytes;
  let mut count = 1u64;
  for (&dim, &stride) in dims.iter().zip(strides).rev() {
    if dim == 0 || (dim > 1 && count != stride) || count > capacity / u64::from(dim) {
      return false;
    }
    count *= u64::from(dim);
  }
  count == u64::from(a.n_elems)
}

pub(super) fn check_region(
  a: &rknn3_tensor_attr,
  region: Region,
  bytes: usize,
) -> Result<Option<usize>, String> {
  let limit = a.n_elems as usize * 2;
  if bytes > 0 && bytes % 2 == 0 {
    match region {
      Region::Row if bytes == row_bytes(a) => return Ok(None),
      Region::Tensor if compact(a, RKNN3_TENSOR_FLOAT16) && bytes == limit => return Ok(None),
      Region::Range(offset)
        if compact(a, RKNN3_TENSOR_FLOAT16)
          && offset % 2 == 0
          && offset <= limit
          && bytes <= limit - offset =>
      {
        return Ok(Some(offset))
      }
      _ => {}
    }
  }
  Err("Invalid FP16 tensor size, layout or range".into())
}

// NCHW -> NC1HWC2 interleaves lanes within one channel group.
pub(super) fn packing(
  a: &rknn3_tensor_attr,
  b: &rknn3_tensor_attr,
) -> Option<(usize, usize, usize)> {
  if a.layout != RKNN3_TENSOR_NCHW
    || b.layout != RKNN3_TENSOR_NC1HWC2
    || !compact(a, RKNN3_TENSOR_FLOAT32)
    || !compact(b, RKNN3_TENSOR_FLOAT32)
  {
    return None;
  }
  let [batch, channels, h, w] = shape(a)? else {
    return None;
  };
  let [n, groups, y, x, lanes] = shape(b)? else {
    return None;
  };
  if n != batch || h != y || w != x || groups.checked_mul(*lanes) != Some(*channels) {
    return None;
  }
  Some(((batch * groups) as usize, (h * w) as usize, *lanes as usize))
}

#[cfg(test)]
mod tests {
  use super::*;
  fn tensor(dims: &[u32], layout: rknn3_tensor_layout) -> rknn3_tensor_attr {
    let mut a = rknn3_tensor_attr {
      dtype: RKNN3_TENSOR_FLOAT32,
      layout,
      n_dims: dims.len() as u32,
      n_stride: dims.len() as u32,
      n_elems: 1,
      ..Default::default()
    };
    for (i, &dim) in dims.iter().enumerate().rev() {
      a.shape[i] = dim;
      a.stride[i] = u64::from(a.n_elems);
      a.n_elems *= dim;
    }
    a.aligned_size = 4 * u64::from(a.n_elems);
    a
  }
  #[test]
  fn borrowed_bindings_preserve_core_and_allocation_constraints() {
    let mut a = tensor(&[1, 4], RKNN3_TENSOR_UNDEFINED);
    a.dtype = RKNN3_TENSOR_FLOAT32;
    assert!(can_borrow(2, 3, &a, 16));
    assert!(!can_borrow(2, 1, &a, 16));
    assert!(!can_borrow(3, 3, &a, 16));
    assert!(!can_borrow(2, 3, &a, 15));
    a.aligned_size = 8;
    assert!(!can_borrow(1, 1, &a, 16));
    a.dtype = RKNN3_TENSOR_FLOAT16;
    assert!(can_borrow(1, 1, &a, 8));
    assert!(can_borrow(3, 1, &a, 8));
    assert!(!can_borrow(3, 2, &a, 8));
    assert!(!can_borrow(6, 2, &a, 8));
    a.core_id = 1;
    assert!(can_borrow(6, 2, &a, 8));
    assert!(!can_borrow(6, 2, &a, 7));
    assert!(!can_borrow(7, 2, &a, 8));
    assert!(!can_borrow(6, 6, &a, 8));
    a.stride[1] = 2;
    assert!(!can_borrow(6, 2, &a, 8));
  }
  #[test]
  fn ranges_exclude_padding_and_malformed_descriptors() {
    let mut a = tensor(&[1, 4], RKNN3_TENSOR_UNDEFINED);
    a.dtype = RKNN3_TENSOR_FLOAT16;
    assert_eq!(check_region(&a, Region::Row, 8), Ok(None));
    assert_eq!(check_region(&a, Region::Range(6), 2), Ok(Some(6)));
    for (offset, len) in [(0, 0), (1, 2), (6, 4), (usize::MAX - 1, 2)] {
      assert!(check_region(&a, Region::Range(offset), len).is_err());
    }
    let mut b = a;
    b.stride[1] = 2;
    assert!(same_shape(&a, &b) && !same_layout(&a, &b));
    assert!(check_region(&b, Region::Tensor, 8).is_err());
    b.n_dims = u32::MAX;
    assert_eq!(row_bytes(&b), 0);
    assert!(!same_shape(&b, &b));
  }
  #[test]
  fn padded_single_row_exposes_only_live_scores() {
    let mut a = tensor(&[1, 64], RKNN3_TENSOR_UNDEFINED);
    a.dtype = RKNN3_TENSOR_FLOAT16;
    a.aligned_size = 512;
    a.stride[0] = 256;
    assert_eq!(check_region(&a, Region::Tensor, 128), Ok(None));
    assert!(check_region(&a, Region::Tensor, 512).is_err());
    assert!(check_region(&a, Region::Range(128), 2).is_err());
    a.stride[1] = 2;
    assert!(check_region(&a, Region::Tensor, 128).is_err());
  }
  #[test]
  fn recurrent_state_requires_matching_channels() {
    let source = tensor(&[2, 8, 1, 3], RKNN3_TENSOR_NCHW);
    let target = tensor(&[2, 2, 1, 3, 4], RKNN3_TENSOR_NC1HWC2);
    assert_eq!(packing(&source, &target), Some((4, 3, 4)));
    let mismatch = tensor(&[2, 2, 1, 3, 8], RKNN3_TENSOR_NC1HWC2);
    assert_eq!(packing(&source, &mismatch), None);
  }
}
