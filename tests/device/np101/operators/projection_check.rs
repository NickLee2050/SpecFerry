//! Explicit NP101 device probe.
#[path = "../../../support/np101/mod.rs"]
mod support;

use specferry_inference::main_entry;
use specferry_np101::api::*;
use std::path::Path;
use std::process::ExitCode;
use DataType::Float16;

const USAGE: &str = "usage: np101_projection_check OUTPUT matmul-add|mapped-readback";

fn projection(ctx: &Context) -> Result<()> {
  let g = GraphBuilder::new(ctx, 6, 3, None)?;
  let input = g.tensor(TensorSpec::new(Float16, [8, 1]))?;
  let mut identity = [0f32; 64];
  for index in 0..8 {
    identity[index * 9] = 1.0;
  }
  let matrix = g.floats(&identity, [8, 8], Float16)?;
  let bias = g.floats(&[0.25; 8], [8], Float16)?;
  let result = g.matmul(input, matrix, [8, 1], false, true)?;
  let output = g.binary(Op::Add, result, g.reshape(bias, [8, 1])?)?;
  upload_tensor(&g.graph, input.id, &encode_floats(&[1.0; 8], Float16)?)?;
  g.compile(&[input], &[output])?;
  for value in [1.0, -0.5] {
    upload_tensor(&g.graph, input.id, &encode_floats(&[value; 8], Float16)?)?;
    g.run()?;
    let actual = read_tensor(&g.graph, output.id, TensorReadback::SdkCopy)?;
    if actual != encode_floats(&[value + 0.25; 8], Float16)? {
      return Err("projection differs from exact FP16 reference".into());
    }
  }
  Ok(())
}

fn readback(ctx: &Context) -> Result<()> {
  for shape in [&[1024, 16][..], &[1, 4096], &[1, 1120], &[16]] {
    let spec = TensorSpec::new(Float16, shape);
    let n = spec.elements()?;
    let g = GraphBuilder::new(ctx, 3, 1, None)?;
    let input = g.tensor(spec)?;
    let bias = g.floats(&vec![0.5; n], shape, Float16)?;
    let output = g.binary(Op::Add, input, bias)?;
    upload_tensor(&g.graph, input.id, &vec![0; spec.bytes()?])?;
    g.compile(&[input], &[output])?;
    for i in 0..4 {
      let values: Vec<_> = (0..n)
        .map(|j| 0.125 * ((j % 31) as f32 - 15.0) + (i % 2) as f32)
        .collect();
      upload_tensor(&g.graph, input.id, &encode_floats(&values, Float16)?)?;
      g.run()?;
      let expected = values.iter().map(|&x| x + 0.5).collect::<Vec<_>>();
      let actual = read_tensor(&g.graph, output.id, TensorReadback::MappedHost)?;
      if actual != encode_floats(&expected, Float16)? {
        return Err(format!("mapped output differs for {shape:?}, iteration {i}").into());
      }
    }
  }
  Ok(())
}

fn run(args: &[std::ffi::OsString]) -> Result<()> {
  let [output, mode] = args else {
    return Err(USAGE.into());
  };
  let action = match support::text(mode)? {
    "matmul-add" => projection,
    "mapped-readback" => readback,
    _ => return Err(USAGE.into()),
  };
  support::run_test(Path::new(output), || support::with_context(action))
}

fn main() -> ExitCode {
  main_entry(USAGE, run)
}
