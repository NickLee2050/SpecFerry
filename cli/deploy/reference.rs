//! CPU projection for independent host-side references. Weights are [out, in] row-major.
use faer::{ColRef, MatRef};
#[cfg(target_arch = "x86_64")]
use rayon::prelude::*;
use specferry_inference::Result;
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_wide(x: &[f32], w: &[f32]) -> f32 {
  use std::arch::x86_64::*;
  let mut sum = _mm512_setzero_ps();
  let n = x.len() / 16 * 16;
  for i in (0..n).step_by(16) {
    let a = _mm512_loadu_ps(x.as_ptr().add(i));
    let b = _mm512_loadu_ps(w.as_ptr().add(i));
    sum = _mm512_fmadd_ps(a, b, sum);
  }
  x[n..]
    .iter()
    .zip(&w[n..])
    .fold(_mm512_reduce_add_ps(sum), |s, (a, b)| s + a * b)
}

pub fn project(input: &[f32], weight: &[f32]) -> Result<Vec<f32>> {
  let columns = input.len();
  if columns == 0 || weight.is_empty() || !weight.len().is_multiple_of(columns) {
    return Err("Invalid reference projection shape".into());
  }
  #[cfg(target_arch = "x86_64")]
  if is_x86_feature_detected!("avx512f") {
    // Each worker owns complete rows. No nested threaded GEMV calls.
    return Ok(
      weight
        .par_chunks_exact(columns)
        .with_min_len(16)
        .map(|w| unsafe { dot_wide(input, w) })
        .collect(),
    );
  }
  let matrix = MatRef::from_row_major_slice(weight, weight.len() / columns, columns);
  Ok(
    (matrix * ColRef::from_slice(input))
      .iter()
      .copied()
      .collect(),
  )
}

/// Matrix projections for a row-major block. Each column of the product is one output row.
pub fn project_rows(input: &[f32], rows: usize, weight: &[f32]) -> Result<Vec<f32>> {
  if rows == 0 || input.is_empty() || !input.len().is_multiple_of(rows) {
    return Err("Invalid CPU reference input block".into());
  }
  let k = input.len() / rows;
  if weight.is_empty() || !weight.len().is_multiple_of(k) {
    return Err("Invalid CPU reference weight shape".into());
  }
  if rows == 1 {
    return project(input, weight);
  }
  let outputs = weight.len() / k;
  let total = outputs
    .checked_mul(rows)
    .ok_or("Reference projection size overflow")?;
  let weights = MatRef::from_row_major_slice(weight, outputs, k);
  let inputs = MatRef::from_row_major_slice(input, rows, k);
  let result = weights * inputs.transpose();
  let mut packed = Vec::with_capacity(total);
  for i in 0..rows {
    packed.extend_from_slice(result.col_as_slice(i));
  }
  Ok(packed)
}

#[test]
fn reference_projection_preserves_rows_and_short_tail() -> Result<()> {
  let x: Vec<_> = (0..35).map(|i| i as f32 / 32.).collect();
  let matrix: Vec<_> = (0..35 * 257).map(|i| (i % 11) as f32 / 64.).collect();
  let expected: Vec<f32> = matrix
    .chunks_exact(35)
    .map(|w| w.iter().zip(&x).map(|(a, b)| a * b).sum())
    .collect();
  assert_eq!(project(&x, &matrix)?, expected);
  let mut pair = x.clone();
  pair.extend(x.iter().map(|v| -v));
  let product = project_rows(&pair, 2, &matrix)?;
  assert_eq!(&product[..257], expected);
  assert_eq!(
    &product[257..],
    expected.iter().map(|v| -v).collect::<Vec<_>>()
  );
  assert!(project_rows(&pair, 3, &matrix).is_err());
  assert!(project_rows(&pair, 0, &matrix).is_err());
  assert!(project(&x, &matrix[1..]).is_err());
  Ok(())
}
