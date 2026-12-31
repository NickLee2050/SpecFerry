//! CPU reference only. Packed weights use [out, in] row-major matrices.
use rayon::prelude::*;
use serde_json::Value;
use specferry_inference::Result;
use std::{fs::File, os::unix::fs::FileExt, path::Path};

pub fn read_tensor(dir: &Path, record: &Value) -> Result<Vec<f32>> {
  let offset = record["offset"].as_u64().ok_or("Missing tensor offset")?;
  let n = record["bytes"].as_u64().ok_or("Missing tensor size")?;
  let width = match record["dtype"].as_str() {
    Some("F16") => 2,
    Some("F32") => 4,
    _ => return Err("Unsupported reference precision".into()),
  };
  let file = File::open(dir.join("weights.bin"))?;
  if n == 0
    || n % width != 0
    || offset.checked_add(n).ok_or("Tensor overflow")? > file.metadata()?.len()
  {
    return Err("Invalid reference tensor range".into());
  }
  let mut bytes = vec![0; n.try_into()?];
  file.read_exact_at(&mut bytes, offset)?;
  let values: Vec<_> = bytes
    .par_chunks_exact(width as usize)
    .with_min_len(16384)
    .map(|word| {
      if width == 4 {
        f32::from_le_bytes(word.try_into().unwrap())
      } else {
        half::f16::from_le_bytes(word.try_into().unwrap()).to_f32()
      }
    })
    .collect();
  if values.iter().any(|x| !x.is_finite()) {
    return Err("Nonfinite reference weight".into());
  }
  Ok(values)
}
