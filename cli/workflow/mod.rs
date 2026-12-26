//! Workflow commands share a catalog and delegate to the original execution adapters.
mod environment;
mod manage;
pub(crate) mod registry;

pub use manage::Manage;

use crate::common::{Query, Report};
use crate::Cli;
use clap::Parser;
use std::path::Path;

pub(crate) fn legacy(root: &Path, args: &[&str]) -> Query<Report> {
  let mut cli = Cli::try_parse_from(std::iter::once("specferry").chain(args.iter().copied()))
    .map_err(|e| e.to_string())?;
  cli.options.location = Some(root.to_owned());
  cli.query()
}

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
