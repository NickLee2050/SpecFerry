use specferry_rk1828::qwen35::{generate, USAGE};
use std::process::ExitCode;

fn main() -> ExitCode {
  let args: Vec<_> = std::env::args_os().skip(1).collect();
  if args.len() == 1 && args[0] == "--help" {
    println!("{USAGE}");
    return ExitCode::SUCCESS;
  }
  if args.len() < 7 {
    eprintln!("{USAGE}");
    return ExitCode::from(2);
  }
  match generate(&args) {
    Ok(()) => ExitCode::SUCCESS,
    Err(error) => {
      eprintln!("{error}");
      ExitCode::FAILURE
    }
  }
}
