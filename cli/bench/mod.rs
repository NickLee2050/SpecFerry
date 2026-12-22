//! Offline analysis and bounded scheduling through an explicit board supervisor.
mod impact;
mod merge;
mod metrics;
mod plan;
mod schedule;

use crate::common::{Options, Platform, Query, Report};
use clap::{Args, Subcommand};
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::Path;

#[derive(Args)]
pub struct Bench {
  #[command(subcommand)]
  action: Action,
}

#[derive(Subcommand)]
enum Action {
  /// Refresh a candidate ledger from released RK1828 runs and verified fixtures.
  Merge(merge::Merge),
  /// Summarize measured generation JSON, an array or a directory of measured.*.json.
  Summarize,
  /// Forecast natural Decode from complete, untraced observations. Does not launch requests.
  Budget(metrics::Budget),
  /// Group fresh requests or run independent regression controls under supervision.
  Schedule(schedule::Schedule),
  /// Replay independent local Gemma Session launches from a released queue.
  Plan {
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

pub fn bench(location: &Path, opts: &Options, args: &Bench) -> Query<Report> {
  match &args.action {
    Action::Summarize => metrics::summarize(&metrics::records(location, opts.platform)?),
    Action::Budget(budget) => budget.estimate(&metrics::records(location, opts.platform)?),
    _ if opts.platform == Some(Platform::Np101) => {
      Err("Only RK1828 benchmarking is supported".into())
    }
    Action::Merge(args) => args.run(location).map_err(|e| e.to_string()),
    Action::Schedule(schedule) => schedule.run(location),
    Action::Plan {
      prefix,
      max_group,
      budget,
    } => plan::replay(location, prefix, max_group.get(), budget.get()),
    Action::Impact { change } => impact::select(location, change),
  }
}
