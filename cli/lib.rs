pub mod bench;
pub mod build;
pub mod catalog;
pub mod common;
pub mod config;
mod deploy;
pub mod discovery;
pub mod experiments;
pub mod logs;
pub mod platform;
pub mod remote;
mod scheduler;
pub mod status;
mod validate;
pub mod workflow;

use clap::{Parser, Subcommand};
use common::{locate, Options, Query, Report};

#[derive(Parser)]
#[command(
  version,
  disable_help_subcommand = true,
  about = "Compile, benchmark and analyze inference workloads"
)]
pub struct Cli {
  #[command(flatten)]
  pub options: Options,
  #[command(subcommand)]
  pub command: Command,
}

#[derive(Subcommand)]
pub enum Command {
  /// Build models, operators and programs for one or more targets.
  #[command(subcommand)]
  Compile(workflow::Compile),
  /// Preview or run supervised benchmarks.
  #[command(subcommand)]
  Bench(bench::Bench),
  /// Inspect definitions, measurements and numerical evidence offline.
  #[command(subcommand)]
  Analyze(workflow::Analyze),
  /// Inspect and manage environments, deployments, workloads and queues.
  #[command(subcommand)]
  Manage(workflow::Manage),
  /// Browse topics, commands, examples or a command path offline.
  Help(discovery::Help),
  #[command(name = "__dispatch", hide = true)]
  Dispatch,
  #[command(name = "__parity-worker", hide = true)]
  ParityWorker {
    #[arg(num_args = 5)]
    paths: Vec<std::path::PathBuf>,
  },
}

impl Cli {
  pub fn query(&self) -> Query<Report> {
    let opts = &self.options;
    let path = || locate(opts.location.as_deref());
    match &self.command {
      Command::Compile(a) => a.run(&path()?),
      Command::Analyze(a) => a.run(&path()?),
      Command::Manage(a) => a.run(&path()?, opts),
      Command::Help(a) => a.report(opts.location.as_deref()),
      Command::Dispatch => scheduler::dispatch(&path()?),
      Command::ParityWorker { paths } => {
        bench::work(paths.clone()).map_err(|e| e.to_string())?;
        Ok(Report::new(&[]))
      }
      Command::Bench(a) => a.run(&path()?),
    }
  }
}
