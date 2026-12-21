pub mod bench;
pub mod catalog;
pub mod common;
pub mod experiments;
pub mod logs;
pub mod platform;
pub mod status;

use clap::{Parser, Subcommand};
use common::{locate, Options, Query, Report};

#[derive(Parser)]
#[command(
    version,
    about = "Inspect experiment records and schedule supervised benchmarks"
)]
pub struct Cli {
    #[command(flatten)]
    pub options: Options,
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand)]
pub enum Command {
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
        let path = locate(opts.location.as_deref())?;
        match &self.command {
            Command::Experiments(a) => catalog::experiments(&path, opts, a),
            Command::Context(a) => catalog::context(&path, opts, a),
            Command::Coverage(a) => experiments::coverage(&path, opts, a),
            Command::Bench(a) => bench::bench(&path, opts, a),
            Command::Results(f) => experiments::results(&path, opts, f),
            Command::Compare(c) => experiments::compare(&path, opts, c),
            Command::Status => status::status(&path, opts),
            Command::Logs(l) => logs::logs(&path, opts, l),
        }
    }
}
