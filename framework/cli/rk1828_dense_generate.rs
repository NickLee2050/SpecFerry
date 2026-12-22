#[path = "../models/text/rk1828/runner.rs"]
mod runner;

fn main() -> std::process::ExitCode {
  specferry_rk1828::runtime::main_entry(
    concat!(
      "specferry_rk1828_dense_generate PACKAGE IDS MAX_NEW REPEATS --greedy ",
      "[--ranged-kv|--compare-kv|--compare-delta|--parallel-delta|--pipeline|",
      "--pipeline-delta|--compare-pipeline] [--requests]\n",
      "With --requests, read one independent prompt per line.\n",
      "Append --request-caps N,N,... for independent prompts within the global limit.\n",
      "Append --skip-duplicates to skip identical ID and cap pairs within this batch only."
    ),
    runner::generate,
  )
}
