use specferry_inference::{main_entry, session::ExecutionPaths};
use std::process::ExitCode;

fn main() -> ExitCode {
  let usage = "usage: specferry_opt_graph_generate DEPLOYMENT REQUEST OUTPUT";
  main_entry(usage, |args| {
    let [deployment, request, output] = args else {
      return Err(usage.into());
    };
    specferry_np101::opt::execute_partitioned(&ExecutionPaths {
      deployment: deployment.into(),
      request: request.into(),
      output: output.into(),
    })
  })
}
