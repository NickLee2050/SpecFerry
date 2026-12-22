#[path = "../models/gemma4/rk1828/mod.rs"]
mod gemma4;

fn main() -> std::process::ExitCode {
  specferry_rk1828::runtime::main_entry(gemma4::USAGE, gemma4::run)
}
