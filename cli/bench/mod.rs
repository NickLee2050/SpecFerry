//! Offline analysis and bounded scheduling through an explicit board supervisor.
mod impact;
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
    if opts.platform == Some(Platform::Np101) {
        return Err("Only RK1828 benchmarking is supported".into());
    }
    match &args.action {
        Action::Schedule(schedule) => schedule.run(location),
        Action::Plan {
            prefix,
            max_group,
            budget,
        } => plan::replay(location, prefix, max_group.get(), budget.get()),
        Action::Impact { change } => impact::select(location, change),
    }
}
