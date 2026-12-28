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
  Dispatch {
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=64))]
    compile_slots: Option<u8>,
  },
  #[command(name = "__parity-worker", hide = true)]
  ParityWorker {
    #[arg(num_args = 5)]
    paths: Vec<std::path::PathBuf>,
  },
}

impl Cli {
  pub fn query(&self) -> Query<Report> {
    let opts = &self.options;
    if !opts.fields.is_empty() {
      let allowed = match &self.command {
        Command::Analyze(_) => true,
        Command::Manage(workflow::Manage::Queues(q)) => q.read_only(),
        Command::Manage(workflow::Manage::Jobs(j)) => j.read_only(),
        Command::Manage(workflow::Manage::Artifacts(a)) => a.is_listing(),
        _ => false,
      };
      if !allowed {
        return Err("--fields requires analyze or a read-only queues/jobs/artifacts query".into());
      }
    }
    let path = || locate(opts.location.as_deref());
    match &self.command {
      Command::Compile(a) => a.run(&path()?),
      Command::Analyze(a) => a.run(&path()?),
      Command::Manage(a) => a.run(&path()?, opts),
      Command::Help(a) => a.report(opts.location.as_deref()),
      Command::Dispatch { compile_slots } => scheduler::dispatch(&path()?, *compile_slots),
      Command::ParityWorker { paths } => {
        bench::work(paths.clone()).map_err(|e| e.to_string())?;
        Ok(Report::new(&[]))
      }
      Command::Bench(a) => a.run(&path()?),
    }?
    .select(&opts.fields)
  }
}
