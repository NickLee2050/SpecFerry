//! Read a fixed-size fixture without depending on the device SDK.
use specferry_inference::Result;
use std::fs;
use std::io::Read;
use std::path::Path;

pub fn read_bytes(root: &Path, name: impl AsRef<Path>, expected: usize) -> Result<Vec<u8>> {
  let path = root.join(name);
  let mut file = fs::File::open(&path)?;
  let meta = file.metadata()?;
  if !meta.is_file() || meta.len() != expected as u64 {
    return Err(format!("wrong fixture type or byte count: {}", path.display()).into());
  }
  let mut data = vec![0; expected];
  file.read_exact(&mut data)?;
  Ok(data)
}
