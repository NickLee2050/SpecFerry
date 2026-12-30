//! Qwen4 snapshot files are little-endian. Validate the stored extent before
//! reading, even if only the live prefix will participate in a comparison.
use specferry_inference::tensor;
use std::path::Path;

pub const HEADS: usize = 2;
pub const WIDTH: usize = 256;
pub const LANES: usize = 16;

pub fn read<T>(
  path: &Path,
  elements: usize,
  decode: fn(&Path) -> specferry_inference::Result<Vec<T>>,
) -> Result<Vec<T>, String> {
  let invalid = || format!("Unexpected tensor size in {}", path.display());
  let size = path
    .metadata()
    .map_err(|e| format!("{}: {e}", path.display()))?
    .len();
  let bytes = elements.checked_mul(size_of::<T>()).ok_or_else(invalid)?;
  if elements == 0 || bytes as u64 != size {
    return Err(invalid());
  }
  let data = decode(path).map_err(|e| format!("{}: {e}", path.display()))?;
  if data.len() != elements {
    return Err(invalid());
  }
  Ok(data)
}

pub fn words(path: &Path, elements: usize) -> Result<Vec<u16>, String> {
  read(path, elements, tensor::read_words)
}

pub fn check_mask(mask: &[u16], capacity: usize, occupied: usize) -> Result<(), String> {
  if occupied >= capacity || mask.len() != capacity * LANES {
    return Err("Invalid mask geometry".into());
  }
  for (i, row) in mask.chunks_exact(LANES).enumerate() {
    let hidden = (occupied..capacity - 1).contains(&i);
    if row[0] != if hidden { 0xf0e2 } else { 0 } || row[1..].iter().any(|&x| x != 0) {
      return Err(format!("Incorrect visibility at position {i}"));
    }
  }
  Ok(())
}
