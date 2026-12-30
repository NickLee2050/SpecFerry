use specferry_rk1828::qwen35::mixed::{run, USAGE};
use std::process::ExitCode;

fn main() -> ExitCode {
  let args: Vec<_> = std::env::args_os().skip(1).collect();
  let command = args.first().and_then(|arg| arg.to_str());
  if command == Some("--help") {
    print!("{USAGE}");
    return ExitCode::SUCCESS;
  }
  let valid = match command {
    Some("--plan") => args.len() >= 3,
    Some("--check") => args.len() == 3,
    Some("--diagnostic" | "--diagnostic-frozen") => args.len() >= 8,
    _ => false,
  };
  if !valid {
    eprint!("{USAGE}");
    return ExitCode::from(2);
  }
  match run(&args) {
    Ok(()) => ExitCode::SUCCESS,
    Err(error) => {
      eprintln!("{error}");
      ExitCode::FAILURE
    }
  }
}
