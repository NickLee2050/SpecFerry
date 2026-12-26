use super::{environment::Environment, registry::Catalog};
use crate::common::{Query, Report};
use clap::{Args, Subcommand};
use std::path::Path;

#[derive(Subcommand)]
pub enum Manage {
  /// Initialize, inspect and check build hosts, targets and runtime devices.
  Env(Environment),
  /// Show definitions or change local model availability without deleting data.
  Models {
    #[command(flatten)]
    selection: Selection,
    /// Retire on selected targets or everywhere if no target is given.
    #[arg(long, requires = "name", conflicts_with = "restore")]
    retire: bool,
    /// Remove a local retirement. Project exclusions still apply.
    #[arg(long, requires = "name")]
    restore: bool,
    #[arg(long)]
    dry_run: bool,
  },
  /// Show registered inputs and request policies.
  Workloads(Selection),
}

#[derive(Args)]
pub struct Selection {
  #[arg(long)]
  pub name: Option<String>,
  #[arg(long = "target", value_delimiter = ',')]
  pub targets: Vec<String>,
}

impl Manage {
  pub fn run(&self, root: &Path) -> Query<Report> {
    match self {
      Self::Env(e) => e.run(root),
      Self::Models {
        selection,
        retire,
        restore,
        dry_run,
      } => {
        let db = Catalog::load(root)?;
        let targets = db.targets(&selection.targets)?;
        if *retire || *restore {
          return db.lifecycle(root, selection.name.as_deref(), &targets, *retire, *dry_run);
        }
        db.list("models", selection.name.as_deref(), &targets)
      }
      Self::Workloads(s) => {
        let db = Catalog::load(root)?;
        db.list("workloads", s.name.as_deref(), &db.targets(&s.targets)?)
      }
    }
  }
}
