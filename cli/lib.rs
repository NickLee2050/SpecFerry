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
pub mod status;
mod validate;
pub mod workflow;

use clap::{Parser, Subcommand};
use common::{locate, Options, Query, Report};

#[derive(Parser)]
#[command(
  version,
  about = "Manage deployments, validate tensors and run supervised experiments"
)]
pub struct Cli {
  #[command(flatten)]
  pub options: Options,
  #[command(subcommand)]
  pub command: Command,
}

#[derive(Subcommand)]
pub enum Command {
  /// Inspect and manage environments, models and workloads.
  #[command(subcommand)]
  Manage(workflow::Manage),
  #[command(name = "__parity-worker", hide = true)]
  ParityWorker {
    #[arg(num_args = 5)]
    paths: Vec<std::path::PathBuf>,
  },
  /// Inspect the workspace layout or diagnose local toolchain and SDK configuration.
  Doctor(config::Doctor),
  /// Show resolved child environment settings.
  Env(config::Env),
  /// Run an explicit command with the selected environment.
  Exec(config::Exec),
  /// Build isolated target artifacts.
  Build(build::Build),
  /// Run offline checks.
  Test(build::Test),
  /// Inspect remote hosts and transfer artifacts.
  Remote(remote::Remote),
  /// Browse commands, targets, profiles and experiment templates offline.
  List(discovery::List),
  /// Stage or verify a local deployment without opening any device.
  Deploy(deploy::Deploy),
  /// Compare little-endian reference and candidate tensors.
  Validate(validate::Validate),
  /// Discover archived runs and inspect their evidence.
  Experiments(catalog::Experiments),
  /// Summarize recorded coverage and recovery constraints.
  Context(catalog::Context),
  /// Count selected results by model, backend and precision.
  Coverage(experiments::Coverage),
  /// Schedule supervised benchmarks or estimate regression scope offline.
  Bench(bench::Bench),
  /// List recorded timings, including diagnostic and excluded requests.
  Results(experiments::Filters),
  /// Compare matched requests in baseline,candidate order.
  Compare(experiments::Comparison),
  /// Summarize recorded task events or NP101 health evidence, without probing devices.
  Status,
  /// Inspect bounded tails of a log file or associated task logs.
  Logs(logs::Logs),
}

impl Cli {
  pub fn query(&self) -> Query<Report> {
    let opts = &self.options;
    if opts.platform.is_some() && matches!(self.command, Command::Manage(_)) {
      return Err("Select workflow targets with --target".into());
    }
    let path = || locate(opts.location.as_deref());
    match &self.command {
      Command::Manage(a) => a.run(&path()?),
      Command::ParityWorker { paths } => {
        bench::work(paths.clone()).map_err(|e| e.to_string())?;
        Ok(Report::new(&[]))
      }
      Command::Doctor(d) => d.doctor(&path()?),
      Command::Env(d) => d.config.env(&path()?),
      Command::Exec(d) => d.run(&path()?),
      Command::Build(d) => d.run(&path()?),
      Command::Test(d) => d.run(&path()?),
      Command::Remote(d) => d.run(&path()?),
      Command::List(a) => a.report(),
      Command::Deploy(d) => d.run().map_err(|e| e.to_string()),
      Command::Validate(v) => v.run().map_err(|e| e.to_string()),
      Command::Experiments(a) => catalog::experiments(&path()?, opts, a),
      Command::Context(a) => catalog::context(&path()?, opts, a),
      Command::Coverage(a) => experiments::coverage(&path()?, opts, a),
      Command::Bench(a) => bench::bench(&path()?, opts, a),
      Command::Results(f) => experiments::results(&path()?, opts, f),
      Command::Compare(c) => experiments::compare(&path()?, opts, c),
      Command::Status => status::status(&path()?, opts),
      Command::Logs(l) => logs::logs(&path()?, opts, l),
    }
  }
}
