use crate::common::{child, Platform, Query, Report};
use crate::platform::{rk1828, source};
use serde_json::json;
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::num::NonZeroUsize;
use std::path::Path;
use time::{format_description::well_known::Rfc3339, OffsetDateTime};

const WINDOW: u64 = 64 * 1024;
const MAX_FILES: usize = 64;

pub struct Logs {
  pub errors: bool,
  pub tail: NonZeroUsize,
  pub job: Option<String>,
  pub include_ranges: bool,
}

impl Logs {
  pub(crate) fn read(&self, path: &Path) -> Query<Report> {
    logs(path, self)
  }
}

fn error_like(line: &str) -> bool {
  let line = line.to_ascii_lowercase();
  // A zero counter is normal, but a separate error on the same line still matters.
  let line = if line.contains("=0") {
    line
      .split_whitespace()
      .filter(|word| !matches!(*word, "failed=0" | "errors=0"))
      .collect::<Vec<_>>()
      .join(" ")
  } else {
    line
  };
  [
    "error",
    "fail",
    "fault",
    "assert",
    "denied",
    "deferred",
    "mismatch",
    "unavailable",
    "refused",
    "timeout",
    "timed out",
    "panic",
    "oops",
    "blocked",
    "cma_alloc",
    "traceback",
    "bad substitution",
    "not found",
    "no such file",
    "aborted",
    "incomplete",
    "killed",
  ]
  .iter()
  .any(|word| line.contains(word))
    || line
      .split_whitespace()
      .any(|s| s.trim_matches(|c: char| !c.is_alphabetic()) == "hang")
}

fn parse(report: &mut Report, path: &Path, args: &Logs) -> std::io::Result<()> {
  let mut file = std::fs::File::open(path)?;
  let size = file.metadata()?.len();
  let start = size.saturating_sub(WINDOW);
  file.seek(SeekFrom::Start(start.saturating_sub(1)))?;
  let mut buf = vec![];
  file.take(WINDOW + 1).read_to_end(&mut buf)?;
  let mut offset = if start == 0 {
    0
  } else {
    buf
      .iter()
      .position(|b| *b == b'\n')
      .map_or(buf.len(), |i| i + 1)
  };
  let mut lines = vec![];
  for bytes in buf[offset..].split_inclusive(|b| *b == b'\n') {
    lines.push((start.saturating_sub(1) + offset as u64, bytes));
    offset += bytes.len();
  }
  let first = lines.len().saturating_sub(args.tail.get());
  let begin = lines.get(first).map_or(size, |v| v.0);
  report.summary["ranges"]
    .as_array_mut()
    .unwrap()
    .push(json!({"file":path,"start":begin,"end":size}));
  let mut seen = HashMap::new();
  let mut timestamp = None;
  for &(pos, bytes) in &lines[first..] {
    let text = String::from_utf8_lossy(bytes);
    let line = text.trim_end();
    // The controller timestamps event lines, while shell diagnostics follow on their own lines.
    let (prefix, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
    let message =
      if prefix.len() <= 40 && OffsetDateTime::parse(&prefix.replace(',', "."), &Rfc3339).is_ok() {
        timestamp = Some(prefix.to_owned());
        rest
      } else {
        line
      };
    let time = timestamp.as_deref();
    if args.errors && !error_like(line) {
      continue;
    }
    if args.errors {
      if let Some(&index) = seen.get(message) {
        let row: &mut serde_json::Value = &mut report.rows[index];
        row["count"] = json!(row["count"].as_u64().unwrap() + 1);
        row["last_byte"] = json!(pos);
        row["last_time"] = json!(time);
        continue;
      }
      seen.insert(message.to_owned(), report.rows.len());
    }
    report.rows.push(json!({
      "file": path.file_name().map(|s| s.to_string_lossy()),
      "source": path,
      "byte": pos,
      "last_byte": pos,
      "time": time,
      "last_time": time,
      "count": 1,
      "message": message
    }));
  }
  Ok(())
}

pub fn logs(location: &Path, args: &Logs) -> Query<Report> {
  let mut report = Report::new(&["file", "byte", "time", "count", "message"]);
  let mut paths = vec![];
  if location.is_file() && location.extension().is_some_and(|s| s == "log") {
    if args.job.is_some() {
      return Err("--job requires a queue".into());
    }
    paths.push(location.to_owned());
  } else {
    let (kind, root) = source(location, false)?;
    match kind {
      Platform::Rk1828 => {
        let mut queue = Report::new(&[]);
        rk1828::queue::status(&root, &mut queue)?;
        report.errors = queue.errors;
        report.warnings = queue.warnings;
        if args.job.is_none() && root.join("evidence/queue.log").exists() {
          paths.push(child(&root, "evidence/queue.log")?);
        }
        'jobs: for row in queue.rows {
          let key = row["record"].as_str().unwrap();
          if args
            .job
            .as_ref()
            .map_or(row["time"].is_null(), |j| j != key)
          {
            continue;
          }
          // A supervisor can fail before the runner creates stdout.log.
          let mut found = false;
          for name in [
            format!("evidence/{key}.log"),
            format!("results/{key}/failure.txt"),
            format!("results/{key}/supervisor.log"),
            format!("results/{key}/stdout.log"),
            format!("results/{key}/deferred"),
            format!("results/{key}/results/seed-0001/supervisor.log"),
            format!("results/{key}/results/grouped-0002/supervisor.log"),
            format!("results/{key}/results/grouped-0002/stdout.log"),
          ] {
            if root
              .join(&name)
              .symlink_metadata()
              .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
            {
              continue;
            }
            found = true;
            if paths.len() == MAX_FILES {
              report
                .warnings
                .push("Reached log file limit. Use --job to narrow the selection.".into());
              break 'jobs;
            }
            match child(&root, &name) {
              Ok(file) => paths.push(file),
              Err(e) => report.errors.push(e),
            }
          }
          if !found {
            report.errors.push(format!("No logs found for job {key}"));
          }
        }
      }
      Platform::Np101 => {
        if args.job.is_some() || !root.is_dir() {
          return Err("Select an NP101 directory or a .log file".into());
        }
        for name in [
          "native.log",
          "supervisor-native.log",
          "monitor.log",
          "postflight.log",
          "kernel-stream.log",
          "board/native.log",
          "board/supervisor-native.log",
          "board/kernel-stream.log",
        ] {
          if root.join(name).exists() {
            paths.push(child(&root, name)?);
          }
        }
      }
    }
  }
  if paths.is_empty() && report.errors.is_empty() {
    return Err("No matching logs. Select a recorded job or a .log file".into());
  }
  report.summary = json!({"files":paths.len(),"tail":args.tail,"window_bytes":WINDOW,"ranges":[]});
  for file in paths {
    if let Err(e) = parse(&mut report, &file, args) {
      report.errors.push(format!("{}: {e}", file.display()));
    }
  }
  if !args.include_ranges {
    let truncated = report.summary["ranges"]
      .as_array()
      .unwrap()
      .iter()
      .filter(|r| r["start"] != 0)
      .count();
    report.summary["truncated_files"] = json!(truncated);
    report.summary.as_object_mut().unwrap().remove("ranges");
  }
  Ok(report)
}
