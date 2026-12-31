//! Offline analysis and bounded scheduling through an explicit board supervisor.
pub(crate) mod decision;
mod impact;
mod merge;
mod metrics;
pub(crate) use metrics::summarize;
mod plan;
mod schedule;
pub(crate) use schedule::experiment::legacy_trim;
pub(crate) use schedule::order::{edit, next_job};
pub(crate) use schedule::prefill::expert as measure_expert;
pub(crate) use schedule::{binding, input_files, preview, SupervisedRun};

use crate::common::{Query, Report};
use clap::Subcommand;
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::Path;

#[derive(Subcommand)]
pub enum Bench {
  /// Run an NP101 workload under the device supervisor.
  #[command(subcommand)]
  Np101(crate::np101::Action),
  /// Benchmark a model, selection or registered artifact.
  Model(crate::workflow::Request),
  /// Benchmark a registered isolated operator.
  Operator(crate::workflow::Request),
  /// Benchmark a registered program.
  Program(crate::workflow::Request),
  /// Group requests from a TSV or a bounded TOML plan for a synchronous board supervisor.
  Requests(schedule::Schedule),
}

impl Bench {
  pub fn run(&self, root: &Path) -> Query<Report> {
    match self {
      Self::Np101(action) => action
        .run(root)
        .map(crate::deploy::payload_report)
        .map_err(|e| e.to_string()),
      Self::Model(r) => r.run(root, "models", "bench"),
      Self::Operator(r) => r.run(root, "operators", "bench"),
      Self::Program(r) => r.run(root, "programs", "bench"),
      Self::Requests(s) => s.run(root),
    }
  }
}

#[derive(Subcommand)]
pub enum Study {
  /// Recompute parity and timing from released jobs at --location.
  Parity,
  /// Refresh a candidate ledger from released RK1828 runs and verified fixtures.
  Ledger(merge::Merge),
  /// Summarize measured generation JSON, an array or a directory of measured.*.json.
  Measurements,
  /// Forecast natural Decode from complete, untraced observations. Does not launch requests.
  Budget(metrics::Budget),
  /// Replay independent local Gemma Session launches from a released queue.
  Grouping {
    /// Restrict the simulation to one historical series of task tags.
    #[arg(long)]
    prefix: String,
    /// Maximum requests per simulated process.
    #[arg(long, default_value = "3")]
    max_group: NonZeroUsize,
    /// Total reserved seconds per simulated process.
    #[arg(long, default_value = "900")]
    budget: NonZeroU64,
  },
  /// Recommend regression scope. Unknown changes conservatively affect all active cases.
  Impact {
    /// Repository path or deployment:MODEL:BACKEND:PRECISION. May be repeated.
    #[arg(long, required = true)]
    change: Vec<String>,
  },
}

impl Study {
  pub fn run(&self, location: &Path) -> Query<Report> {
    match self {
      Self::Measurements => metrics::summarize(&metrics::records(location)?),
      Self::Budget(b) => b.estimate(&metrics::records(location)?),
      Self::Parity => schedule::experiment::report(location).map_err(|e| e.to_string()),
      Self::Ledger(m) => m.run(location).map_err(|e| e.to_string()),
      Self::Grouping {
        prefix,
        max_group,
        budget,
      } => plan::replay(location, prefix, max_group.get(), budget.get()),
      Self::Impact { change } => impact::select(location, change),
    }
  }
}
