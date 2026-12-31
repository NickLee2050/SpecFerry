//! Explicit NP101 device probe.
#[path = "../../../support/np101/mod.rs"]
mod support;

use specferry_inference::main_entry;
use specferry_np101::api::*;
use std::path::Path;
use std::process::ExitCode;
use TensorReadback::SdkCopy;

const USAGE: &str = "usage: np101_fp16_preservation_check OUTPUT add|select";

fn bits(values: &[u16]) -> Vec<u8> {
  values.iter().copied().flat_map(u16::to_le_bytes).collect()
}

fn check(ctx: &Context, directory: &Path, select: bool) -> Result<()> {
  let expected = [
    0x0000, 0x0001, 0x0002, 0x0010, 0x0100, 0x0200, 0x03ff, 0x0400, 0x8001, 0x8100, 0x8200, 0x83ff,
    0x8400, 0x3555, 0x3c00, 0xbc00,
  ];
  let mut sides = [[0u16; 16]; 2];
  let mut mask = [0u8; 16];
  for (i, &word) in expected.iter().enumerate() {
    sides[i % 2][i] = word;
    mask[i] = u8::from(i % 2 == 0);
  }
  let [left, right] = sides.map(|words| bits(&words));
  let g = GraphBuilder::new(ctx, 4, 1, None)?;
  let spec = TensorSpec::new(DataType::Float16, [16, 1]);
  let (a, b) = (g.tensor(spec)?, g.tensor(spec)?);
  let mut inputs = vec![a, b];
  let output = if select {
    let condition = g.tensor(TensorSpec::new(DataType::Bool8, [16, 1]))?;
    upload_tensor(&g.graph, condition.id, &mask)?;
    inputs.push(condition);
    g.select(condition, a, b)?
  } else {
    g.binary(Op::Add, a, b)?
  };
  upload_tensor(&g.graph, a.id, &left)?;
  upload_tensor(&g.graph, b.id, &right)?;
  let unchanged = || -> Result<bool> {
    Ok(
      read_tensor(&g.graph, a.id, SdkCopy)? == left
        && read_tensor(&g.graph, b.id, SdkCopy)? == right,
    )
  };
  if !unchanged()? {
    return Err("input bits changed before graph compilation".into());
  }
  std::fs::write(directory.join("expected.bin"), bits(&expected))?;
  std::fs::write(directory.join("left.bin"), &left)?;
  std::fs::write(directory.join("right.bin"), &right)?;
  g.compile(&inputs, &[output])?;
  g.run()?;
  let actual = read_tensor(&g.graph, output.id, SdkCopy)?;
  std::fs::write(directory.join("actual.bin"), &actual)?;
  if actual.len() != expected.len() * 2 {
    return Err("FP16 output byte count differs".into());
  }
  let mut mismatches = 0;
  let mut flushed = 0;
  for (i, (&word, bytes)) in expected.iter().zip(actual.chunks_exact(2)).enumerate() {
    let seen = u16::from_le_bytes([bytes[0], bytes[1]]);
    if word != seen {
      mismatches += 1;
      if (1..=0x03ff).contains(&(word & 0x7fff)) && seen & 0x7fff == 0 {
        flushed += 1;
      }
      eprintln!("index={i} expected=0x{word:04x} actual=0x{seen:04x}");
    }
  }
  let intact = unchanged()?;
  if !intact || mismatches != 0 {
    return Err(format!("mismatches={mismatches} flushed={flushed} inputs_intact={intact}").into());
  }
  Ok(())
}

fn run(args: &[std::ffi::OsString]) -> Result<()> {
  let [output, mode] = args else {
    return Err(USAGE.into());
  };
  let select = match support::text(mode)? {
    "add" => false,
    "select" => true,
    _ => return Err(USAGE.into()),
  };
  let directory = Path::new(output);
  support::run_test(directory, || {
    support::with_context(|ctx| check(ctx, directory, select))
  })
}

fn main() -> ExitCode {
  main_entry(USAGE, run)
}
