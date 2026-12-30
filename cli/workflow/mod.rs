//! Workflow commands share a catalog and delegate to the original execution adapters.
mod analysis;
mod binding;
mod environment;
pub(crate) mod history;
mod manage;
pub(crate) mod placement;
pub(crate) mod plan;
pub(crate) mod registry;
mod reports;
pub(crate) mod requests;

pub use analysis::Analyze;
pub use manage::Manage;
pub(crate) use plan::Task;
pub use plan::{Compile, Request};

use crate::common::Query;

pub(crate) fn error(e: impl std::fmt::Display) -> String {
  e.to_string()
}

pub(crate) fn identifier(s: &str) -> Query<()> {
  if s.len() > 120
    || !s.as_bytes().first().is_some_and(u8::is_ascii_alphanumeric)
    || !s
      .bytes()
      .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
  {
    return Err(format!("Invalid name: {s:?}"));
  }
  Ok(())
}

fn local_target(
  root: &std::path::Path,
  names: &[String],
  overrides: Vec<String>,
) -> Query<crate::config::TargetArgs> {
  let db = registry::Catalog::load(root)?;
  let selected = db.targets(names)?;
  let key = match selected.as_slice() {
    [] => "native",
    [one] => one,
    _ => return Err("Select a single local target".into()),
  };
  let adapter = db.0["targets"][key]["adapter"]
    .as_str()
    .ok_or("Missing adapter")?;
  crate::config::TargetArgs::new(adapter, overrides)
}
