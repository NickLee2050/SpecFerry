//! Explicit NP101 device probe.
#[path = "../../../support/np101/mod.rs"]
mod support;

use specferry_inference::main_entry;
use specferry_np101::api::*;
use std::path::Path;
use std::process::ExitCode;
use DataType::Float16;

const USAGE: &str = "usage: np101_cache_append_check OUTPUT 2";

fn run(args: &[std::ffi::OsString]) -> Result<()> {
  let [output, rank] = args else {
    return Err(USAGE.into());
  };
  if rank != "2" {
    return Err("only the validated two-dimensional writer may run on NP101".into());
  }
  let output = Path::new(output);
  support::run_test(output, || {
    support::with_context(|ctx| {
      let builder = GraphBuilder::new(ctx, 3, 1, None)?;
      let column = builder.tensor(TensorSpec::new(Float16, [8, 1]))?;
      let index = builder.tensor(TensorSpec::new(DataType::Int32, [1]))?;
      let cache = builder.tensor(TensorSpec::new(Float16, [8, 8]))?;
      let mut expected = [0f32; 64];
      let graph = &builder.graph;
      upload_tensor(graph, cache.id, &encode_floats(&expected, Float16)?)?;
      upload_tensor(graph, column.id, &encode_floats(&[1.0; 8], Float16)?)?;
      upload_tensor(graph, index.id, &0i32.to_le_bytes())?;
      indexed_append(&builder, column, index, cache)?;
      builder.compile(&[column, index], &[cache])?;
      for position in 0..2usize {
        let row: [f32; 8] = std::array::from_fn(|i| (1 + position * 32 + i) as f32);
        expected[position * 8..(position + 1) * 8].copy_from_slice(&row);
        upload_tensor(graph, column.id, &encode_floats(&row, Float16)?)?;
        upload_tensor(graph, index.id, &(position as i32).to_le_bytes())?;
        graph.run()?;
        let actual = read_tensor(graph, cache.id, TensorReadback::SdkCopy)?;
        let reference = encode_floats(&expected, Float16)?;
        std::fs::write(output.join(format!("expected.{position}.bin")), &reference)?;
        std::fs::write(output.join(format!("actual.{position}.bin")), &actual)?;
        if actual != reference {
          return Err("cache append damaged previous data or wrote the wrong slot".into());
        }
      }
      Ok(())
    })
  })
}

fn main() -> ExitCode {
  main_entry(USAGE, run)
}
