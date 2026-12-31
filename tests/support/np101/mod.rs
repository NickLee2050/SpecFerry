//! Shared IO and error handling for explicitly selected NP101 device probes.
#![allow(dead_code)]

use specferry_inference::{sdk_timing::SdkTimings, Result};
use std::fs;
use std::path::Path;

pub mod fixture;

pub fn run_test(output: &Path, action: impl FnOnce() -> Result<()>) -> Result<()> {
  fs::create_dir_all(output)?;
  let timings = SdkTimings::open(output)?;
  let result = action();
  let flushed = timings.flush();
  result?;
  flushed?;
  println!("Completed; graph/context released");
  Ok(())
}

pub fn with_context<T>(
  action: impl FnOnce(&specferry_np101::api::Context) -> Result<T>,
) -> Result<T> {
  let context = specferry_np101::api::Context::new(Default::default())?;
  let budget = context.memory().clone();
  let result = action(&context);
  context.close()?;
  if budget.live(true) != 0 || budget.live(false) != 0 {
    return Err("application allocation budget did not return to zero".into());
  }
  result
}

pub fn text(value: &std::ffi::OsStr) -> Result<&str> {
  value
    .to_str()
    .ok_or_else(|| "expected UTF-8 argument".into())
}

pub fn integer(value: &std::ffi::OsStr) -> Result<usize> {
  let raw = text(value)?;
  if !raw.bytes().all(|b| b.is_ascii_digit()) {
    return Err("expected unsigned integer".into());
  }
  Ok(raw.parse()?)
}
