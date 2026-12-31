pub mod generation;
pub mod health;
pub(crate) mod sdk_summary;

use crate::common::Query;
use serde_json::Value;
use std::path::Path;

pub const MARKER: &str = "np101-recovery-required.json";

// Release field of the validated x86_64 EP galcore module's vermagic.
pub(crate) const EP_KERNEL: &str = "5.15.0-67-generic";

pub(crate) fn check_ep_kernel(arch: &str, release: &str) -> Query<()> {
  if arch != "x86_64" || release != EP_KERNEL {
    return Err(format!(
      "Expected NP101 EP kernel x86_64 {EP_KERNEL}, found {arch} {release}"
    ));
  }
  Ok(())
}

#[test]
fn ep_requires_the_exact_driver_kernel() {
  assert!(check_ep_kernel("x86_64", EP_KERNEL).is_ok());
  for release in ["5.15.0-67", "5.15.0-68-generic", "5.15.0-67-generic-extra"] {
    assert!(check_ep_kernel("x86_64", release).is_err());
  }
  assert!(check_ep_kernel("aarch64", EP_KERNEL).is_err());
}

pub fn read(path: &Path) -> Query<Value> {
  if !path.is_file() {
    return Err(format!("Expected a JSON file: {}", path.display()));
  }
  let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
  let data: Value = serde_json::from_reader(f).map_err(|e| format!("{}: {e}", path.display()))?;
  if !data.is_object() {
    return Err(format!("Expected an object: {}", path.display()));
  }
  Ok(data)
}
