mod location;
mod output;
pub(crate) mod source;
pub(crate) mod storage;

pub use location::{child, locate, repository, NP_RUNS, RK_RUNS};
pub(crate) use location::{is_measurement_file, output_dir};
pub use output::Report;

use clap::Args;
use std::num::NonZeroUsize;
use std::path::PathBuf;

pub type Query<T> = Result<T, String>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Platform {
  Rk1828,
  Np101,
}

#[derive(Args, Debug, Default)]
pub struct Options {
  /// Repository, run directory or supported data file.
  #[arg(long, global = true)]
  pub location: Option<PathBuf>,
  /// Print a brief summary and tab-separated rows (default limit 10).
  #[arg(long, global = true, conflicts_with_all = ["json", "verbose"])]
  pub compact: bool,
  /// Print a single JSON object.
  #[arg(long, global = true, conflicts_with = "verbose")]
  pub json: bool,
  /// Include all recorded fields.
  #[arg(long, global = true)]
  pub verbose: bool,
  /// Select columns for analyze or read-only queues/jobs/artifacts queries, e.g. job,state.
  #[arg(long, global = true, value_delimiter = ',', conflicts_with = "verbose")]
  pub fields: Vec<String>,
  /// Limit detail rows after filtering and aggregation.
  #[arg(long, global = true)]
  pub limit: Option<NonZeroUsize>,
}
