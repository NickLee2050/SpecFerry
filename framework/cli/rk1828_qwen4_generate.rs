#[path = "../models/qwen4/rk1828/mod.rs"]
mod qwen4;

fn main() -> std::process::ExitCode {
  specferry_rk1828::runtime::main_entry(qwen4::USAGE, qwen4::run)
}
