//! Explicit NP101 device probe.
#[path = "../../../support/np101/mod.rs"]
mod support;

use specferry_inference::main_entry;
use specferry_np101::api::*;
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "usage: np101_memory_check OUTPUT";

fn pattern(bytes: usize, seed: u32) -> Vec<u8> {
  (0..bytes / 4)
    .flat_map(|index| {
      let bits = 0x3f000000 | ((index as u32 + seed * 104729) & 0x007fffff);
      bits.to_le_bytes()
    })
    .collect()
}

fn run(args: &[std::ffi::OsString]) -> Result<()> {
  let [output] = args else {
    return Err(USAGE.into());
  };
  support::run_test(Path::new(output), || {
    let peaks = support::with_context(|ctx| {
      // Storage only. No graph setup, verification, or execution.
      let graph = Graph::new(ctx, 6, 1)?;
      let mut blocks = Vec::new();
      for mib in [1, 4, 16] {
        for constant in [false, true] {
          let spec = TensorSpec::new(DataType::Float32, [1024, mib * 256]);
          let bytes = spec.bytes()?;
          let seed = (blocks.len() + 1) as u32;
          println!("allocating const={constant} bytes={bytes}");
          let allocation = add_tensor(&graph, spec, constant, &pattern(bytes, seed));
          // Even an allocation failure must leave evidence for every retained block.
          if let Ok(id) = &allocation {
            blocks.push((*id, bytes, seed));
          }
          let mut mismatch = Vec::new();
          for &(id, size, key) in &blocks {
            match read_tensor(&graph, id, TensorReadback::MappedHost) {
              Ok(data) if data == pattern(size, key) => {}
              Ok(_) => mismatch.push(format!("retained tensor {id} differs")),
              Err(e) => mismatch.push(format!("tensor {id} read failed: {e}")),
            }
          }
          if let Err(error) = allocation {
            mismatch.push(error.to_string());
          }
          if !mismatch.is_empty() {
            return Err(mismatch.join(", ").into());
          }
          println!(
            "readback passed const_live={} nonconst_live={}",
            ctx.memory().live(true),
            ctx.memory().live(false)
          );
        }
      }
      Ok((ctx.memory().peak(true), ctx.memory().peak(false)))
    })?;
    println!("released const_peak={} nonconst_peak={}", peaks.0, peaks.1);
    Ok(())
  })
}

fn main() -> ExitCode {
  main_entry(USAGE, run)
}
