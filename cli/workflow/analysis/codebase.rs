//! Offline physical line counts. A Git revision always means committed blobs, not a checkout.
use crate::common::{source, Query, Report};
use clap::{Args, ValueEnum};
use serde_json::json;
use std::{
  collections::BTreeMap,
  fs,
  io::{BufRead, BufReader, Read, Write},
  path::{Component, Path, PathBuf},
  process::{Command, Stdio},
};

#[derive(Args)]
pub struct Codebase {
  /// Group by one or more dimensions, e.g. platform,language.
  #[arg(long, value_delimiter = ',', default_value = "language")]
  group_by: Vec<Group>,
  /// Select a branch, tag or commit. Defaults to the working tree.
  #[arg(long, visible_alias = "branch")]
  revision: Option<String>,
  /// Compare against a branch, tag or commit, e.g. HEAD.
  #[arg(long)]
  baseline: Option<String>,
  /// Filter by explicit platform path markers. Shared includes unmarked files.
  #[arg(long, value_parser = ["rk1828", "np101", "shared"])]
  platform: Option<String>,
  /// Restrict to a path relative to the repository root, e.g. framework/models.
  #[arg(long)]
  module: Option<PathBuf>,
}

#[derive(Clone, Copy, ValueEnum)]
enum Group {
  Language,
  Platform,
  Module,
}

impl Group {
  fn column(self) -> &'static str {
    match self {
      Self::Language => "language",
      Self::Platform => "platform",
      Self::Module => "module",
    }
  }
}

#[derive(Clone, Copy, Default)]
struct Count {
  files: i64,
  lines: i64,
}

fn platform(name: &str) -> &'static str {
  if name.contains("rk1828") || name.ends_with("/test_qwen_delta_chunk.py") {
    "rk1828"
  } else if name.contains("np101") {
    "np101"
  } else {
    "shared"
  }
}

fn git(root: &Path, args: &[&str]) -> Query<String> {
  let out = Command::new("git")
    .current_dir(root)
    .args(args)
    .output()
    .map_err(|e| format!("git {}: {e}", args[0]))?;
  if !out.status.success() {
    return Err(String::from_utf8_lossy(&out.stderr).trim().to_owned());
  }
  String::from_utf8(out.stdout).map_err(|e| format!("Non-UTF-8 Git output: {e}"))
}

// Use a single reader for all selected blobs. No checkout, text conversion or Git filters.
fn revision(root: &Path, name: &str, mut visit: impl FnMut(&Path, &str) -> Query<()>) -> Query<()> {
  let commit = git(
    root,
    &[
      "rev-parse",
      "--verify",
      "--end-of-options",
      &format!("{name}^{{commit}}"),
    ],
  )?;
  let tree = git(root, &["ls-tree", "-rz", commit.trim()])?;
  for entry in tree.split_terminator('\0') {
    let (header, path) = entry.split_once('\t').ok_or("Invalid Git tree")?;
    if let Some(id) = header
      .strip_prefix("100644 blob ")
      .or_else(|| header.strip_prefix("100755 blob "))
    {
      visit(Path::new(path), id)?;
    }
  }
  Ok(())
}

fn read_blobs(
  root: &Path,
  blobs: &[(String, Vec<String>)],
  mut add: impl FnMut(&[String], &[u8]),
) -> Query<()> {
  let mut child = Command::new("git")
    .current_dir(root)
    .args(["cat-file", "--batch"])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .spawn()
    .map_err(|e| format!("git cat-file: {e}"))?;
  let result = (|| -> Query<()> {
    let mut input = child.stdin.take().unwrap();
    let mut output = BufReader::new(child.stdout.take().unwrap());
    let error = |e: std::io::Error| format!("Reading Git blobs: {e}");
    let mut data = Vec::new();
    for (oid, key) in blobs {
      writeln!(input, "{oid}").map_err(error)?;
      let mut header = String::new();
      output.read_line(&mut header).map_err(error)?;
      let size = header
        .trim()
        .strip_prefix(&format!("{oid} blob "))
        .and_then(|size| size.parse::<usize>().ok())
        .ok_or("Invalid Git blob header")?;
      data.resize(size + 1, 0);
      output.read_exact(&mut data).map_err(error)?;
      add(key, &data[..size]);
    }
    Ok(())
  })();
  let status = child.wait().map_err(|e| e.to_string())?;
  result?;
  if !status.success() {
    return Err(format!("git cat-file failed: {status}"));
  }
  Ok(())
}

impl Codebase {
  fn key(&self, path: &Path) -> Option<Vec<String>> {
    let language = source::language(path)?;
    let platform = platform(path.to_str()?);
    if self.platform.as_deref().is_some_and(|p| p != platform)
      || self
        .module
        .as_ref()
        .is_some_and(|dir| !path.starts_with(dir))
    {
      return None;
    }
    let dir = path.parent()?;
    let module = dir.components().take(2).collect::<PathBuf>();
    Some(
      self
        .group_by
        .iter()
        .map(|group| match group {
          Group::Language => language.to_owned(),
          Group::Platform => platform.to_owned(),
          Group::Module if module.as_os_str().is_empty() => ".".into(),
          Group::Module => module.display().to_string(),
        })
        .collect(),
    )
  }

  pub(super) fn run(&self, root: &Path) -> Query<Report> {
    if git(root, &["rev-parse", "--show-prefix"])? != "\n" {
      return Err("Expected a Git worktree root".into());
    }
    if self.module.as_ref().is_some_and(|path| {
      path.as_os_str().is_empty() || !path.components().all(|c| matches!(c, Component::Normal(_)))
    }) {
      return Err("Expected --module relative to the repository root".into());
    }
    let mut columns = Vec::new();
    for group in &self.group_by {
      if columns.contains(&group.column()) {
        return Err("Repeated --group-by dimension".into());
      }
      columns.push(group.column());
    }
    let mut report = Report::new(&[]);
    report.extend_columns(&columns);
    report.extend_columns(&["files", "lines", "percent"]);
    if self.baseline.is_some() {
      report.extend_columns(&["base_files", "base_lines", "delta_files", "delta_lines"]);
    }
    let mut groups = BTreeMap::<Vec<String>, [Count; 2]>::new();
    let mut totals = [Count::default(); 2];
    for (side, reference) in [self.revision.as_deref(), self.baseline.as_deref()]
      .into_iter()
      .enumerate()
    {
      let mut add = |key: &[String], data: &[u8]| {
        let lines = data.iter().filter(|&&b| b == b'\n').count() as i64
          + i64::from(!data.is_empty() && !data.ends_with(b"\n"));
        for count in [
          &mut totals[side],
          &mut groups.entry(key.to_vec()).or_default()[side],
        ] {
          count.files += 1;
          count.lines += lines;
        }
      };
      if let Some(reference) = reference {
        let mut blobs = Vec::new();
        revision(root, reference, |path, oid| {
          if let Some(key) = self.key(path) {
            blobs.push((oid.to_owned(), key));
          }
          Ok(())
        })?;
        read_blobs(root, &blobs, add)?;
      } else if side == 0 {
        for path in source::files(root, &[])? {
          if let Some(key) = self.key(&path) {
            let data =
              fs::read(root.join(&path)).map_err(|e| format!("{}: {e}", path.display()))?;
            add(&key, &data);
          }
        }
      }
    }
    let [total, base] = totals;
    report.summary = json!({"revision":self.revision.as_deref().unwrap_or("worktree"),
      "files":total.files,"lines":total.lines});
    if let Some(baseline) = &self.baseline {
      report.summary["baseline"] = json!(baseline);
      report.summary["delta_files"] = json!(total.files - base.files);
      report.summary["delta_lines"] = json!(total.lines - base.lines);
    }
    for (key, [now, before]) in groups {
      let percent = (now.lines as f64 * 10000.0 / total.lines.max(1) as f64).round() / 100.0;
      let mut row = json!({"files":now.files, "lines":now.lines, "percent":percent});
      for (column, value) in columns.iter().zip(key) {
        row[*column] = json!(value);
      }
      if self.baseline.is_some() {
        row["base_files"] = json!(before.files);
        row["base_lines"] = json!(before.lines);
        row["delta_files"] = json!(now.files - before.files);
        row["delta_lines"] = json!(now.lines - before.lines);
      }
      report.rows.push(row);
    }
    report
      .rows
      .sort_by_key(|r| std::cmp::Reverse(r["lines"].as_i64()));
    Ok(report)
  }
}
