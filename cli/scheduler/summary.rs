//! Offline snapshots only. A released process or completed job is not an accuracy verdict.
use super::{Job, State};
use crate::common::Report;
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub(super) const QUEUE_COLUMNS: &[&str] = &[
  "queue",
  "type",
  "owner",
  "state",
  "progress",
  "done",
  "failed",
  "skipped",
  "blocked",
  "no_report",
  "unverified_report",
  "accuracy_mismatches",
  "pending",
  "running",
  "control",
  "next",
];

pub(super) fn filter_queues(report: &mut Report, states: &[String]) {
  if !states.is_empty() {
    report
      .rows
      .retain(|r| states.iter().any(|s| r["state"] == *s));
  }
  if report.rows.len() != 1 || !states.is_empty() {
    let mut counts = BTreeMap::new();
    for row in &report.rows {
      *counts
        .entry(row["state"].as_str().unwrap_or("unknown"))
        .or_insert(0) += 1;
    }
    report.summary["queue_states"] = json!(counts);
  }
}

pub(super) const DETAILS: &[&[&str]] = &[
  &["queue", "state", "owner", "type", "release"],
  &[
    "progress",
    "done",
    "failed",
    "accuracy_mismatches",
    "skipped",
    "blocked",
    "unverified",
    "no_report",
    "unverified_report",
  ],
  &["running", "control", "pending", "next"],
  &["issue", "issue_order"],
  &["remaining_s", "eta_basis"],
  &["reports", "diagnostic_logs"],
  &["analyze"],
  &["inspect"],
];

fn finish(row: &mut Value, issue: Option<String>, order: &str) {
  row["issue"] = Value::Null;
  if let Some(issue) = issue {
    row["issue"] = json!(issue);
    row["issue_order"] = json!(order);
  }
  if row["remaining_s"].is_null() {
    row["remaining_s"] = Value::Null;
    row["eta_basis"] = json!(match row["state"].as_str() {
      Some("safety-stop" | "paused" | "blocked") => "dispatch stopped",
      Some("idle" | "done" | "partial" | "released-unverified") => "finished",
      Some("unverified") => "incomplete or expired evidence",
      _ if row["owner"] == "external" => "external plan has no verified per-task cost",
      _ if row["type"] == "compile" => "compiler concurrency not recorded",
      _ => "need active serial dispatch and matching completed attempts",
    });
  }
}

pub(super) fn observed(report: &mut Report, released: bool) {
  let row = &mut report.summary;
  let mut reports = BTreeMap::new();
  let mut logs = 0;
  let stopped = row["state"] == "safety-stop";
  let mut issue = None;
  for j in &mut report.rows {
    if stopped {
      j["diagnostic_log"] = json!(false);
    }
    if let Some(file) = j["measurement"].as_str() {
      *reports.entry(file).or_insert(0) += 1;
    }
    if j["diagnostic_log"] == true {
      logs += 1;
    }
    let state = j["state"].as_str().unwrap_or_default();
    if state == "safety-stop"
      || !stopped
        && matches!(
          state,
          "invalid" | "failed" | "unverified" | "report-unverified"
        )
    {
      issue = Some(format!(
        "{}: {}",
        j["job"].as_str().unwrap_or_default(),
        j["reason"].as_str().unwrap_or(state)
      ));
    }
  }
  row["release"] = json!(if stopped || row["state"] == "unverified" {
    "unverified"
  } else if released {
    "recorded"
  } else {
    "not confirmed"
  });
  row["reports"] = json!(reports);
  row["accuracy_mismatches"] = json!(report
    .rows
    .iter()
    .filter(|j| j["numerics"] == "mismatch")
    .count());
  row["diagnostic_logs"] = json!(logs);
  finish(row, issue, "plan");
}

fn receipt(j: &Job) -> bool {
  j.attempts.last().is_some_and(|a| {
    a.end.is_some() && a.state == j.state && a.location.join("report.json").is_file()
  })
}

fn released(j: &Job) -> Option<bool> {
  j.task.uses_board().then(|| {
    receipt(j)
      && j
        .attempts
        .last()
        .is_some_and(|a| a.location.join("supervised/evidence/drained").is_file())
  })
}

pub(super) fn job(j: &Job, row: &mut Value) {
  row["release"] = json!(released(j));
  row["measurement"] = json!(receipt(j).then_some("report.json"));
}

pub(super) fn workflow(row: &mut Value, jobs: Vec<&Job>, state: &State) {
  let release = jobs
    .iter()
    .filter(|j| !j.attempts.is_empty())
    .filter_map(|j| released(j));
  let mut release = release.peekable();
  row["release"] = json!(if !jobs.iter().any(|j| j.task.uses_board()) {
    "n/a"
  } else if release.peek().is_none() {
    "not started"
  } else if release.all(|v| v) {
    "recorded"
  } else {
    "not confirmed"
  });
  row["reports"] = json!(jobs.iter().filter(|j| receipt(j)).count());
  let issue = if row["state"] == "safety-stop" {
    state.stop.clone()
  } else {
    jobs
      .iter()
      .filter_map(|j| {
        let a = j.attempts.last()?;
        if a.reason.is_empty() || a.state != j.state {
          return None;
        }
        Some((
          a.end?,
          format!("{} #{}: {}", j.name, j.attempts.len(), a.reason),
        ))
      })
      .max_by_key(|v| v.0)
      .map(|v| v.1)
  };
  if row["type"] == "bench"
    && row["state"] == "running"
    && !state.jobs.values().any(|j| {
      j.task.action == "bench"
        && j.queue != row["queue"]
        && matches!(j.state.as_str(), "running" | "pending" | "blocked")
    })
  {
    if let Some(remaining) = estimate(&jobs) {
      row["remaining_s"] = json!(remaining);
      row["eta_basis"] = json!("serial matched attempts incl. setup and release");
    }
  }
  finish(row, issue, "attempt end");
}

fn estimate(jobs: &[&Job]) -> Option<u64> {
  let now = time::OffsetDateTime::now_utc().unix_timestamp();
  let mut total = 0;
  for j in jobs {
    match j.state.as_str() {
      "running" | "pending" => (),
      "blocked" => return None,
      _ => continue,
    }
    if !j.task.dependencies.is_empty() {
      return None;
    }
    let mut samples = Vec::new();
    for finished in jobs
      .iter()
      .filter(|f| f.state == "done" && f.task == j.task)
    {
      if !receipt(finished) || released(finished) == Some(false) {
        continue;
      }
      let a = finished.attempts.last()?;
      let elapsed = a.end?.checked_sub(a.start)?;
      if elapsed > 0 {
        samples.push(elapsed);
      }
    }
    samples.sort_unstable();
    let expected = samples.get(samples.len() / 2)?;
    let used = if j.state == "running" {
      now.checked_sub(j.attempts.last()?.start)?
    } else {
      0
    };
    if !(0..*expected).contains(&used) {
      return None;
    }
    total += expected - used;
  }
  u64::try_from(total).ok()
}
