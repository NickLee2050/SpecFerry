use specferry_rk1828::{runtime::main_entry, session::qwen};

fn main() -> std::process::ExitCode {
  main_entry(qwen::USAGE, qwen::run)
}
