//! Model-independent contracts shared by board runners and replay tools.

pub mod artifacts;
pub mod correction;
pub mod fp16;
pub mod generation;
pub mod kv;
pub mod metrics;
#[path = "../models/opt/np101/plan.rs"]
pub mod opt_plan;
pub mod prefill;
#[path = "../models/qwen3_5/np101/plan.rs"]
pub mod qwen_plan;
pub mod requests;
pub mod sdk_timing;
pub mod session;
pub mod tensor;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Keep usage, OS-native paths and failure status consistent across device tools.
pub fn main_entry(
  usage: &str,
  run: impl FnOnce(&[std::ffi::OsString]) -> Result<()>,
) -> std::process::ExitCode {
  use std::process::ExitCode;

  let arguments: Vec<_> = std::env::args_os().skip(1).collect();
  if arguments.len() == 1 && arguments[0] == "--help" {
    println!("{usage}");
    return ExitCode::SUCCESS;
  }
  match run(&arguments) {
    Ok(()) => ExitCode::SUCCESS,
    Err(error) => {
      eprintln!("{error}");
      ExitCode::FAILURE
    }
  }
}
