use specferry_inference::{main_entry, session::ExecutionPaths};
use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
  let usage = "usage: specferry_qwen_generate DEPLOYMENT MIXERS REQUEST OUTPUT";
  main_entry(usage, |args| {
    let [deployment, mixers, request, output] = args else {
      return Err(usage.into());
    };
    let paths = ExecutionPaths {
      deployment: deployment.into(),
      request: request.into(),
      output: output.into(),
    };
    specferry_np101::qwen::execute(&paths, Path::new(mixers))
  })
}
