//! Read one scheduler revision and each selected external plan at most once.
use super::{progress, Jobs, Query, Report, State};
use crate::common::Options;
use serde_json::{json, Value};
use std::{collections::HashSet, path::Path};

// Filters can leave only one controller type or no matches. Common queries
// should keep working as jobs finish or when the other controller is idle.
pub(super) const JOB_FIELDS: &[&str] = &[
  "queue",
  "queue_owner",
  "queue_type",
  "position",
  "target",
  "tag",
  "tags",
  "batch",
  "backend",
  "location",
  "numerics",
  "exit_code",
  "release",
  "release_confirmed",
  "diagnostic_log",
  "id",
  "name",
  "precision",
  "devices",
  "compile_host",
  "build_mode",
  "artifact",
];

fn count(rows: &[Value]) -> Value {
  let mut totals = json!({});
  progress(&mut totals, rows.iter().filter_map(|r| r["state"].as_str()));
  for key in ["pending", "running", "cancelled", "excluded"] {
    totals[key] = json!(totals["counts"][key].as_u64().unwrap_or(0));
  }
  totals
}

impl Jobs {
  pub(super) fn matches_state(&self, state: &str) -> bool {
    (!self.running || state == "running")
      && (!self.failed || matches!(state, "invalid" | "failed" | "safety-stop"))
      && (self.state.is_empty() || self.state.iter().any(|s| s == state))
  }

  pub(super) fn grouped(
    &self,
    root: &Path,
    state: &State,
    opts: &Options,
    logs: &mut crate::logs::Logs,
  ) -> Query<Report> {
    let mut report = Report::new(&["queue", "queue_type", "queue_owner"]);
    let mut queues = HashSet::new();
    let mut paths = HashSet::new();
    let mut summaries = vec![];
    let mut skipped = 0usize;
    let names = if self.queue.is_empty() {
      state.queues.keys().collect::<Vec<_>>()
    } else {
      self.queue.iter().collect()
    };
    for key in names {
      if !queues.insert(key) {
        continue;
      }
      let Some(queue) = state.queues.get(key) else {
        report.errors.push(format!("Unknown queue: {key}"));
        continue;
      };
      if let Some(path) = &queue.observed {
        if !self.all_queues && self.queue.is_empty() {
          continue;
        }
        if self.today || self.batch.is_some() {
          skipped += 1;
          continue;
        }
        if !self.target.is_empty() && !self.target.iter().any(|t| t == "rk1828") {
          continue;
        }
        if !paths.insert(path) {
          report
            .warnings
            .push(format!("{key}: duplicate observed path, counted once"));
          continue;
        }
      }
      let mut part = match self.selected(root, state, Some(key), opts, logs) {
        Ok(r) => r,
        Err(e) => {
          report.errors.push(format!("{key}: {e}"));
          continue;
        }
      };
      if part.rows.is_empty() {
        continue;
      }
      if self.summary {
        let mut row = count(&part.rows);
        row["queue"] = json!(key);
        row["queue_owner"] = part.rows[0]["queue_owner"].clone();
        row["queue_type"] = json!(queue.kind);
        summaries.push(row);
      }
      report.rows.append(&mut part.rows);
    }
    if skipped > 0 {
      report.warnings.push(format!(
        "Skipped {skipped} observed queues: --today and --batch require workflow metadata"
      ));
    }
    report.summary = count(&report.rows);
    report.summary["version"] = json!(state.version);
    report.summary["safety_stop"] = json!(state.stop);
    report.summary["matched"] = json!(report.rows.len());
    if self.summary {
      report.rows = summaries;
      report.optional_fields(&["counts", "progress", "finished"]);
      for column in [
        "total",
        "done",
        "failed",
        "blocked",
        "skipped",
        "pending",
        "running",
        "no_report",
        "unverified_report",
        "unverified",
        "cancelled",
        "excluded",
      ] {
        if report.rows.is_empty() || report.summary[column] != 0 {
          report.extend_columns(&[column]);
        }
      }
    } else {
      report.optional_fields(JOB_FIELDS);
      report.extend_columns(&[
        "job",
        "state",
        "target",
        "attempt",
        "measurement",
        "release_confirmed",
        "reason",
      ]);
    }
    if !opts.json && !opts.verbose {
      report
        .summary
        .as_object_mut()
        .unwrap()
        .retain(|key, _| matches!(key.as_str(), "matched" | "counts" | "safety_stop"));
    }
    Ok(report)
  }
}
