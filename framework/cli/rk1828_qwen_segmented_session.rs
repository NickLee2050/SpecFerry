use specferry_rk1828::{runtime::main_entry, session::qwen_segmented};

fn main() -> std::process::ExitCode {
  main_entry(qwen_segmented::USAGE, qwen_segmented::run)
}
