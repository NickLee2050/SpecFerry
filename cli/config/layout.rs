//! Inspect output locations without walking build trees, model packages or device records.
use crate::common::{repository, Query, Report};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
  fs,
  io::ErrorKind,
  path::{Path, PathBuf},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Mode {
  Release,
  Debug,
}

impl Mode {
  pub(crate) fn from_debug(debug: bool) -> Self {
    if debug {
      Self::Debug
    } else {
      Self::Release
    }
  }

  pub(crate) fn name(self) -> &'static str {
    match self {
      Self::Release => "Release",
      Self::Debug => "Debug",
    }
  }

  pub(crate) fn cli_link(self) -> &'static Path {
    Path::new(match self {
      Self::Release => "intermediate/cargo/release/specferry",
      Self::Debug => "intermediate/cargo/debug/specferry",
    })
  }

  pub(crate) fn cli_path(self, root: &Path) -> PathBuf {
    root.join("build").join(self.cli_link())
  }
}

fn recognized(parent: &str, name: &str, kind: fs::FileType) -> bool {
  if parent != "build" && name == "README.md" && kind.is_file() {
    return true;
  }
  match parent {
    "build" => kind.is_dir() && matches!(name, "intermediate" | "runtime"),
    ".cache/work" => kind.is_dir() && matches!(name, "plans" | "handoffs" | "archive"),
    ".cache/specferry/scheduler" => match name {
      "events" => kind.is_dir(),
      "state.json" | "writer.lock" | "controller.lock" | "build.lock" => kind.is_file(),
      _ => false,
    },
    ".cache" => {
      kind.is_dir()
        && matches!(
          name,
          "work"
            | "build"
            | "reports"
            | "recovery"
            | "rk1828"
            | "runs"
            | "np101"
            | "models"
            | "deploy"
            | "requests"
            | "transfers"
            | "specferry"
            | "ruff"
        )
    }
    _ => false,
  }
}

pub(crate) fn inspect(root: &Path) -> Query<Report> {
  if !repository(root) {
    return Err("Select a SpecFerry checkout with --location".into());
  }
  let mut report = Report::new(&["path", "reason"]);
  for parent in [
    "build",
    ".cache",
    ".cache/work",
    ".cache/specferry/scheduler",
  ] {
    if parent == ".cache/specferry/scheduler" && root.join(".cache/specferry").is_symlink() {
      return Err("Refusing to inspect a linked scheduler parent".into());
    }
    let dir = root.join(parent);
    match dir.symlink_metadata() {
      Err(e) if e.kind() == ErrorKind::NotFound => continue,
      Err(e) => return Err(format!("{parent}: {e}")),
      Ok(meta) if !meta.is_dir() => return Err(format!("Expected a real directory: {parent}")),
      _ => {}
    }
    for entry in fs::read_dir(dir).map_err(|e| e.to_string())? {
      let entry = entry.map_err(|e| e.to_string())?;
      let name = entry.file_name();
      let name = name.to_string_lossy();
      let kind = entry.file_type().map_err(|e| e.to_string())?;
      if parent == "build"
        && name == "specferry"
        && kind.is_symlink()
        && fs::read_link(entry.path())
          .is_ok_and(|link| link.as_os_str() == Mode::Release.cli_link().as_os_str())
      {
        continue;
      }
      if !recognized(parent, &name, kind) {
        report.rows.push(json!({
          "path":format!("{parent}/{name}"),
          "reason":if kind.is_symlink() {"link not followed"} else {"unexpected entry"}
        }));
      }
    }
  }
  report
    .rows
    .sort_by(|a, b| a["path"].as_str().cmp(&b["path"].as_str()));
  report.summary = json!({"review":report.rows.len(),"read_only":true});
  Ok(report)
}
