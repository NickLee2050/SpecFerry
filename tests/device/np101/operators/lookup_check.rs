//! Explicit NP101 device probe.
#[path = "../../../support/np101/mod.rs"]
mod support;

use specferry_inference::main_entry;
use specferry_np101::api::*;
use std::path::Path;
use std::process::ExitCode;
use TensorReadback::SdkCopy;

const USAGE: &str = "usage: np101_lookup_check OUTPUT embedding|gather";

fn run(args: &[std::ffi::OsString]) -> Result<()> {
  let [output, op] = args else {
    return Err(USAGE.into());
  };
  let embedding = match support::text(op)? {
    "embedding" => true,
    "gather" => false,
    _ => return Err(USAGE.into()),
  };
  support::run_test(Path::new(output), || {
    support::with_context(|ctx| {
      let early = [0u16, 0x8000, 1, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400];
      let bytes = early
        .into_iter()
        .chain(0x3008..0x3040)
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
      let table = TensorSpec::new(DataType::Float16, [8, 8]);
      let result = TensorSpec::new(DataType::Float16, [8, 1]);
      let storage = Graph::new(ctx, 2, 0)?;
      let id = add_tensor(&storage, table, false, &bytes)?;
      let dest = add_tensor(&storage, result, false, &[0; 16])?;
      let g = GraphBuilder::new(ctx, 3, 1, None)?;
      let index = g.tensor(TensorSpec::new(DataType::Int32, [1]))?;
      let inputs = g.bind(&storage.binding(id), table)?;
      let output = g.bind(&storage.binding(dest), result)?;
      if embedding {
        g.embedding_lookup(inputs, index, output)?;
      } else {
        g.gather_into(inputs, index, 1, output)?;
      }
      upload_tensor(&g.graph, index.id, &0i32.to_le_bytes())?;
      g.compile(&[inputs, index], &[output])?;
      for row in [0i32, 7, 3, 1, 6, 2, 5, 4, 0, 7] {
        upload_tensor(&g.graph, index.id, &row.to_le_bytes())?;
        g.run()?;
        let offset = row as usize * 16;
        if read_tensor(&g.graph, output.id, SdkCopy)? != bytes[offset..offset + 16] {
          return Err(format!("lookup mismatch at row {row}").into());
        }
      }
      if read_tensor(&storage, id, SdkCopy)? != bytes {
        return Err("lookup changed the source table".into());
      }
      Ok(())
    })
  })
}

fn main() -> ExitCode {
  main_entry(USAGE, run)
}
