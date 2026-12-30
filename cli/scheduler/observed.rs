//! Read a named plan without importing external jobs into the dispatcher's pending list.
#[path = "dialogue.rs"]
mod dialogue;

use super::{manage::progress, store, Queue};
use crate::common::{child, Query, Report, RK_RUNS};
use crate::experiments::record::{Experiment, SUFFIX};
use crate::workflow::history::origin;
use crate::workflow::{error, history::read, identifier};
use serde_json::json;
use std::path::{Path, PathBuf};

pub(super) fn resolve(root: &Path, path: &Path) -> Query<PathBuf> {
  let full = root.join(path).canonicalize().map_err(error)?;
  if full.parent().is_none_or(|p| p != root.join(RK_RUNS)) || !full.is_dir() {
    return Err(format!("Select a run directly under {RK_RUNS}"));
  }
  Ok(full)
}

pub(super) fn register(root: &Path, name: &str, path: &Path) -> Query<()> {
  identifier(name)?;
  if matches!(name, "bench" | "compile") {
    return Err("Choose a name other than the default queues".into());
  }
  let full = resolve(root, path)?;
  read_run(&full, name)?;
  let relative = full.strip_prefix(root).map_err(error)?.to_owned();
  store::edit(root, "observe", |s| {
    if let Some(queue) = s.queues.get(name) {
      if queue.observed.as_ref() == Some(&relative) {
        return Ok(());
      }
      return Err(format!("Queue name already in use: {name}"));
    }
    s.queues.insert(
      name.into(),
      Queue {
        kind: "bench".into(),
        paused: false,
        pending: vec![],
        observed: Some(relative),
      },
    );
    Ok(())
  })
}

pub(super) fn snapshot(root: &Path, name: &str, path: &Path) -> Query<Report> {
  read_run(&resolve(root, path)?, name)
}

pub(crate) fn location(root: &Path, name: &str) -> Query<PathBuf> {
  locations(root, &[name.to_string()]).map(|mut rows| rows.remove(0))
}

pub(crate) fn locations(root: &Path, names: &[String]) -> Query<Vec<PathBuf>> {
  let state = store::read(root)?;
  names
    .iter()
    .map(|name| {
      let path = state
        .queues
        .get(name)
        .ok_or("Unknown queue")?
        .observed
        .as_deref()
        .ok_or("Select --of-job for a workflow queue")?;
      resolve(root, path)
    })
    .collect()
}

// A final successful cleanup step is not proof that the next one returned.
fn stop_reason(root: &Path, case: &str) -> Option<String> {
  let log = read(root, &format!("{case}/stdout.log")).unwrap_or_default();
  let last = log
    .lines()
    .rev()
    .find(|s| !s.trim().is_empty())
    .unwrap_or("");
  let stage = log.lines().rev().find_map(|s| {
    s.strip_prefix("release_start stage=")
      .or_else(|| s.starts_with("release_end stage=").then_some(""))
  });
  let hint = match stage.filter(|s| identifier(s).is_ok()) {
    Some(s) if last.starts_with("destroy_mem_us=") && last.ends_with(" rc=0") => {
      format!("{s} has no context destroy result after the memory step")
    }
    _ if log.starts_with("Usage: ") => "Command printed usage".into(),
    _ => last.chars().take(160).collect(),
  };
  let mut details = vec![];
  if let Ok(value) = read(root, &format!("{case}/status")) {
    if let Ok(code) = value.trim().parse::<i32>() {
      details.push(format!("exit {code}"));
    }
  }
  if !hint.is_empty() {
    details.push(hint);
  }
  if let Ok(reason) = read(root, "control/stop") {
    if let Some(line) = reason.lines().find(|s| !s.trim().is_empty()) {
      details.push(line.chars().take(160).collect());
    }
  }
  (!details.is_empty()).then(|| details.join(" | "))
}

// Controllers may append the input length and reference name after the exact job key.
fn accuracy_job(line: &str) -> Option<&str> {
  line.strip_prefix("accuracy:")?.split_whitespace().next()
}

pub(super) const MEASUREMENTS: [&str; 4] = [
  "metrics",
  "operator.jsonl",
  "generation.json",
  "generation.jsonl",
];

pub(super) fn plan_keys(plan: &str) -> Query<std::collections::HashSet<&str>> {
  let mut keys = std::collections::HashSet::new();
  for key in plan.lines() {
    identifier(key)?;
    if !keys.insert(key) {
      return Err(format!("Duplicate planned job: {key}"));
    }
  }
  if keys.is_empty() {
    return Err("Empty observed plan".into());
  }
  Ok(keys)
}

pub(crate) fn read_run(root: &Path, name: &str) -> Query<Report> {
  let plan = read(root, "evidence/plan")?;
  let keys = plan_keys(&plan)?;
  let mut report = Report::new(&[
    "position",
    "job",
    "attempt",
    "state",
    "measurement",
    "exit_code",
    "release_confirmed",
    "diagnostic_log",
    "reason",
  ]);
  let exists = |p: &str| root.join(p).is_file();
  let recorded = |path: &str| {
    child(root, path)
      .and_then(|p| p.metadata().map_err(error))
      .is_ok_and(|m| m.is_file() && m.len() > 0)
  };
  let halt = ["control/halt", "qualify/halt"].into_iter().any(exists);
  let drained = exists("evidence/finished");
  // The independent controller publishes a per-job released marker after
  // its guard returns. A snapshot or stdout alone says nothing about accuracy.
  let independent = exists("control/begin") && exists("evidence/controller.log");
  let note = |path: &str| -> Query<String> {
    if independent && exists(path) {
      read(root, path)
    } else {
      Ok(String::new())
    }
  };
  let mismatches = note("evidence/not-equal")?;
  let skipped = note("evidence/skipped")?;
  let expired = exists("qualify/deadline")
    && read(root, "qualify/deadline")?
      .trim()
      .parse::<i64>()
      .map_err(error)?
      < time::OffsetDateTime::now_utc().unix_timestamp();
  let mut running = Vec::new();
  let mut pending = Vec::new();
  let mut safety_stop = halt;
  let mut control = None;
  for (i, key) in plan.lines().enumerate() {
    let case = format!("qualify/results/{key}");
    let marker = |suffix: &str| exists(&format!("{case}/{suffix}"));
    let skip = skipped.lines().find_map(|line| {
      let (job, reason) = line.split_once(':')?;
      (job.strip_prefix("skipped ").unwrap_or(job) == key && !reason.trim().is_empty())
        .then(|| reason.trim().chars().take(160).collect::<String>())
    });
    let comparison = if independent {
      dialogue::comparison_name(root, key).map(|name| if keys.contains(name) { key } else { name })
    } else {
      None
    };
    let accuracy_note = mismatches.lines().find(|line| {
      accuracy_job(line).is_some_and(|job| {
        job == key
          || Some(job) == comparison
          || (job == "generation" && key == "generate" && !keys.contains(job))
      })
    });
    let mut mismatch = accuracy_note.is_some();
    let mut measurement = MEASUREMENTS
      .into_iter()
      .find(|suffix| recorded(&format!("evidence/{key}.{suffix}")));
    let mut report_issue = None;
    if independent {
      if exists(&format!("evidence/{key}.invalid")) {
        mismatch = true;
      }
      if let Some(name) = comparison {
        measurement = None;
        match dialogue::review(root, key, name, &plan, &mismatches) {
          dialogue::Review::Verified => measurement = Some("comparison.json"),
          dialogue::Review::Invalid => mismatch = true,
          dialogue::Review::Unverified(message) => report_issue = Some(message.to_owned()),
          dialogue::Review::Missing => (),
        }
      }
    }
    let failure = format!("evidence/{key}.failed");
    let origin::Guard {
      release,
      exit,
      confirmed,
      ..
    } = origin::guard(root, &case)?;
    // Decode only a bounded single-request report. Keep attempt and result unknown for
    // legacy logs without metadata rather than assuming this is the first attempt.
    let mut evidence = json!({});
    let mut malformed = None;
    let mut declared_stop = false;
    let mut declared_mismatch = false;
    let portable = format!("evidence/{key}{SUFFIX}");
    if exists(&portable) {
      match child(root, &portable).and_then(|_| Experiment::load(&root.join("evidence"), key)) {
        Err(e) => report_issue = Some(e),
        Ok(record) if record.target != "rk1828" => {
          report_issue = Some("Experiment target conflicts with RK1828 controller".into());
        }
        Ok(record) => {
          declared_stop = record.execution == "stopped" || record.release == "failed";
          if record.execution == "failed" {
            malformed = Some("Experiment recorded execution failure".into());
          }
          declared_mismatch = record.numerics == "mismatch";
          mismatch |= declared_mismatch;
          // Raw dialogue and generation checks retain precedence over self-reported summaries.
          if comparison.is_none() && measurement.is_none() {
            if record.execution == "completed"
              && record.release == "verified"
              && record.numerics == "passed"
              && !record.metrics.is_empty()
            {
              measurement = Some("experiment.json");
              evidence["numerics"] = json!("passed");
              evidence["backend"] = json!(record.backend());
            } else {
              report_issue = Some("Experiment lacks verified results or measurements".into());
            }
          }
        }
      }
    }
    if measurement == Some("generation.json") && confirmed {
      let dir = root.join("evidence");
      let file = format!("{key}.generation.json");
      let sample = read(&dir, &file)
        .and_then(|raw| serde_json::from_str(&raw).map_err(error))
        .and_then(|v| crate::workflow::history::single_generation(&dir, key, &file, &v));
      match sample {
        Ok(value) => {
          mismatch |= value["numerics"] == "mismatch";
          evidence = value;
        }
        Err(e) => malformed = Some(e),
      }
    }
    if accuracy_note.is_some() || declared_mismatch {
      evidence["numerics"] = json!("mismatch");
    }
    if evidence["backend"].is_null() {
      let command = origin::command(root, &case).unwrap_or_default();
      evidence["backend"] = json!(crate::experiments::provenance::route(
        command["compile_backend"].as_str().unwrap_or_default(),
        command["execution_backend"].as_str().unwrap_or_default(),
        &[key],
      ));
    }
    let started = marker("start") || marker("status");
    let mut reason = None;
    let state = if marker("halt") || declared_stop {
      safety_stop = true;
      reason =
        stop_reason(root, &case).or_else(|| Some("Experiment recorded a safety stop".into()));
      "safety-stop"
    } else if exists(&failure) {
      reason = Some(
        read(root, &failure)?
          .trim()
          .chars()
          .take(160)
          .collect::<String>(),
      );
      if measurement.is_some() {
        "invalid"
      } else {
        "failed"
      }
    } else if confirmed {
      // Snapshot-only runs can finish before a separate process compares
      // tensors. Never present them as active or as accepted measurements.
      if malformed.is_some() {
        reason = malformed;
        "invalid"
      } else if mismatch {
        reason = Some(
          accuracy_note
            .unwrap_or("Controller recorded an accuracy mismatch")
            .chars()
            .take(160)
            .collect(),
        );
        "invalid"
      } else if let Some(message) = report_issue {
        reason = Some(message);
        "report-unverified"
      } else if measurement.is_some() {
        "done"
      } else {
        reason = Some("Release recorded, no recognized measurement report".into());
        "released"
      }
    } else if started || measurement.is_some() {
      if halt {
        reason = stop_reason(root, &case);
        "safety-stop"
      } else if drained || expired {
        "unverified"
      } else {
        if marker("status") {
          reason = Some("Process exited, release checks not confirmed".into());
        }
        running.push(key);
        "running"
      }
    } else if skip.is_some() && !marker("pre/status") && !release && !marker("pass") {
      reason = skip;
      "skipped"
    } else if drained {
      "unverified"
    } else {
      if independent && marker("pre/status") {
        control = Some(format!("preflight-{key}"));
      }
      pending.push(key);
      "pending"
    };
    report.rows.push(
      json!({"position":i+1,"job":key,"queue":name,"target":"rk1828",
      "tag":key,"attempt":evidence["attempt"],"exit_code":exit,"location":root.join(&case),
      "backend":evidence["backend"],"quality":if mismatch {"invalid"} else {"unknown"},
      "numerics":evidence["numerics"].as_str().unwrap_or("unknown"),
      "release_confirmed":confirmed,
      "diagnostic_log":confirmed && recorded(&format!("{case}/stdout.log")),
      "state":state,"measurement":measurement,"release":release,"reason":reason}),
    );
  }
  if independent {
    // Known guard probes run outside the plan. Do not infer an active step
    // from the controller log's last "released" line or scan kernel logs.
    let checks = ["nodes".to_owned(), "final-check".to_owned()]
      .into_iter()
      .chain(keys.iter().map(|key| format!("check-{key}")));
    for check in checks.filter(|key| !keys.contains(key.as_str())) {
      let case = format!("qualify/results/{check}");
      safety_stop |= exists(&format!("{case}/halt"));
      if (exists(&format!("{case}/start")) || exists(&format!("{case}/pre/status")))
        && !(recorded(&format!("{case}/pass"))
          && recorded(&format!("{case}/release"))
          && read(root, &format!("{case}/status")).is_ok_and(|s| s.trim() == "0"))
      {
        control = Some(check);
      }
    }
  }
  // A hold may be recorded only on an individual step. Classify unsent work
  // after reading the whole plan so the result is independent of step order.
  let blocked = if safety_stop {
    for row in &mut report.rows {
      if row["state"] == "pending" {
        row["state"] = json!("blocked");
        row["reason"] = json!("Not started before the safety stop");
      }
    }
    std::mem::take(&mut pending)
  } else {
    Vec::new()
  };
  let paused = exists("control/pause") || exists("control/stop");
  let state = if safety_stop {
    "safety-stop"
  } else if drained {
    let incomplete =
      |r: &serde_json::Value| matches!(r["state"].as_str(), Some("released" | "report-unverified"));
    let missing_evidence = report.rows.iter().any(incomplete);
    if !exists("evidence/released")
      || report.rows.iter().any(|r| r["state"] == "unverified")
      || (missing_evidence && !independent)
      || (independent
        && (!recorded("evidence/released") || !recorded("evidence/finished") || control.is_some()))
    {
      "unverified"
    } else if exists("evidence/partial")
      || !mismatches.is_empty()
      || !skipped.is_empty()
      || report
        .rows
        .iter()
        .any(|r| r["state"] != "done" && !incomplete(r))
    {
      "partial"
    } else if missing_evidence {
      "released-unverified"
    } else {
      "done"
    }
  } else if paused {
    "paused"
  } else if expired {
    "unverified"
  } else if exists("evidence/started") {
    "in-progress"
  } else {
    "planned"
  };
  let next = matches!(state, "in-progress" | "planned")
    .then(|| pending.first())
    .flatten();
  // Controls can outlast the actual measurement. Report them outside the plan count.
  let activity = if state == "in-progress" && running.is_empty() && independent {
    control
  } else if state == "in-progress" && running.is_empty() && exists("evidence/board.log") {
    read(root, "evidence/board.log")
      .ok()
      .and_then(|log| {
        log.lines().rev().find_map(|line| {
          let (stamp, step) = line.split_once(' ')?;
          (stamp.contains('T') && identifier(step).is_ok()).then(|| step.to_string())
        })
      })
      .filter(|step| !keys.contains(step.as_str()))
  } else {
    None
  };
  report.summary = json!({"queue":name,"type":"bench","owner":"external","state":state,
    "running":running,"control":activity,"next":next,"pending":pending.len(),
    "order":pending,"paused":paused,"blocked":blocked.len(),"blocked_jobs":blocked,
    "read_only":true,"location":root});
  progress(
    &mut report.summary,
    report.rows.iter().map(|r| r["state"].as_str().unwrap()),
  );
  super::summary::observed(&mut report, recorded("evidence/released"));
  Ok(report)
}
