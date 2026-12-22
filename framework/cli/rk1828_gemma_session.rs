use specferry_rk1828::{runtime::main_entry, session::gemma};

fn main() -> std::process::ExitCode {
  main_entry(gemma::USAGE, gemma::run)
}
