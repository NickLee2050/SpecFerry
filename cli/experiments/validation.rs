//! Review evidence without inferring earlier stages from a successful generation.
use super::provenance;
use crate::common::{child, Query, Report};
use serde_json::{json, Value};
use std::{
  collections::BTreeMap,
  fs::File,
  io::{BufRead, BufReader},
  path::Path,
};

const STAGES: [&str; 3] = ["local", "expanded", "full"];
const IDENTITY: [&str; 5] = ["feature", "model", "decoder", "deployment", "request_id"];
const SIZES: [&str; 3] = ["capacity", "input", "cap"];

pub fn is_index(path: &Path) -> bool {
  path.is_file() && path.extension().is_some_and(|v| v == "jsonl")
    || path.join("validation.jsonl").is_file()
}

// A small tensor report from analyze output is stronger than a hand-entered pass.
// Do not infer state, answer quality or release from a tensor comparison.
fn check_source(dir: &Path, index: &Path, row: &mut Value) -> Option<()> {
  let path = child(dir, row["source"].as_str()?).ok()?;
  let bytes = path.metadata().ok()?.len();
  if bytes == 0 || path == index {
    return None;
  }
  if bytes <= 65536 && path.extension().is_some_and(|v| v == "json") {
    let data: Value = serde_json::from_reader(File::open(path).ok()?).ok()?;
    let summary = &data["summary"];
    if summary["failed_elements"].is_u64() && summary["elements"].is_u64() {
      if summary["passed"] == false || summary["failed_elements"] != 0 {
        row["numerics"] = json!("mismatch");
      } else if data["incomplete"] != false || summary["passed"] != true || summary["elements"] == 0
      {
        return None;
      } else if row["numerics"].is_null() {
        row["numerics"] = json!("passed");
      }
    }
  }
  Some(())
}

/// An explicit index records an operator's checks against the original files.
/// It does not re-run checks or alter the supervisor's release decision.
pub fn load(path: &Path) -> Query<Report> {
  let index = if path.is_dir() {
    child(path, "validation.jsonl")?
  } else {
    path.to_owned()
  };
  let dir = index.parent().ok_or("Missing validation directory")?;
  let mut report = Report::new(&[]);
  report.summary = json!({"source_type":"validation","index":index});
  let file = File::open(&index).map_err(|e| format!("{}: {e}", index.display()))?;
  for (i, line) in BufReader::new(file).lines().enumerate() {
    let line = line.map_err(|e| e.to_string())?;
    if line.trim().is_empty() {
      continue;
    }
    let mut row: Value = match serde_json::from_str::<Value>(&line) {
      Ok(v)
        if v["stage"]
          .as_str()
          .is_some_and(|stage| STAGES.contains(&stage)) =>
      {
        v
      }
      _ => {
        report.errors.push(format!(
          "{}:{}: Expected a JSON object with stage local, expanded or full",
          index.display(),
          i + 1
        ));
        continue;
      }
    };
    let text = |k: &str| row[k].as_str().unwrap_or_default();
    let backend = provenance::route(
      text("compile_backend"),
      text("execution_backend"),
      &[
        text("backend"),
        text("profile"),
        text("path"),
        text("deployment"),
      ],
    );
    row["source_present"] = json!(check_source(dir, &index, &mut row).is_some());
    row["backend"] = json!(provenance::segments(backend, &[&row]));
    row["index_line"] = json!(i + 1);
    report.rows.push(row);
  }
  Ok(report)
}

fn stage(row: &Value) -> &str {
  match row["stage"].as_str() {
    Some(s) if STAGES.contains(&s) => s,
    _ => match row["scope"].as_str() {
      Some("operator replay" | "row replay") => "local",
      Some("suffix replay" | "state comparison") => "expanded",
      _ => "full",
    },
  }
}

fn missing_identity(row: &Value) -> Vec<&'static str> {
  let mut missing = Vec::new();
  for key in IDENTITY {
    if !row[key].as_str().is_some_and(|s| !s.trim().is_empty()) {
      missing.push(key);
    }
  }
  for key in SIZES {
    if !row[key].as_u64().is_some_and(|n| n > 0) {
      missing.push(key);
    }
  }
  if row["backend"] == "unknown" {
    missing.push("backend");
  }
  missing
}

fn inspect(row: &Value, stage: &str, checks: &mut Vec<&'static str>) -> &'static str {
  let scope = provenance::scope(row, "generation");
  if matches!(row["status"].as_str(), Some("planned" | "skipped")) || scope == "excluded-capacity" {
    return "not-tested";
  }
  let full = stage == "full";
  if row["source_present"] == false || !row["source"].is_string() {
    checks.push("source");
  }
  if row["release"] != "verified" || row["released"] == false {
    checks.push("release");
  }
  if row["numerics"] != "passed" || row["ids_match"] == false {
    checks.push("numerics");
  }
  if row["state_match"] == false || stage != "local" && row["state_match"] != true {
    checks.push("state_match");
  }
  if full {
    if row["quality"] != "passed" || row["answer_valid"] == false {
      checks.push("quality");
    }
    if row["reset_match"] != true {
      checks.push("reset_match");
    }
    let cap = row["cap"].as_u64().unwrap_or(0);
    if !row["output"].as_u64().is_some_and(|n| {
      n > 0 && n <= cap && (row["stop"] == "eos" || row["stop"] == "max_new_tokens" && n == cap)
    }) {
      checks.push("output/stop");
    }
  }
  if row["backend"] == "mixed" {
    checks.push("pure-path");
    return "diagnostic";
  }
  if row["reset_match"] == false || row["release"] == "failed" || provenance::failed(row) {
    return "failed";
  }
  if row["status"] == "diagnostic"
    || row["use"] == "diagnostic"
    || row["timing_valid"] == false
    || matches!(scope, "diagnostic" | "profiling" | "primed-replay")
    || full && !matches!(scope, "generation" | "turn" | "single" | "repeated")
  {
    "diagnostic"
  } else if checks.is_empty() {
    "passed"
  } else {
    "missing"
  }
}

/// Check each observation before grouping. A repeated pass cannot repair another
/// observation's missing checks, diagnostic provenance or mismatched output.
pub fn summarize(input: Report, features: bool) -> Report {
  let mut report = Report::new(&[
    "target",
    "feature",
    "model",
    "backend",
    "decoder",
    "deployment",
    "request_id",
    "capacity",
    "input",
    "cap",
    "local",
    "expanded",
    "full",
    "checks",
    "next",
    "source",
  ]);
  let mut groups = BTreeMap::new();
  let mut summary = json!({
    "view":"validation","records":input.rows.len(),"complete":0,"unclassified":0
  });
  for key in ["index", "source_type"] {
    if !input.summary[key].is_null() {
      summary[key] = input.summary[key].clone();
    }
  }
  for (index, mut row) in input.rows.into_iter().enumerate() {
    if matches!(
      row["scope"].as_str(),
      Some("device status" | "unparsed" | "compiler estimate")
    ) {
      summary["unclassified"] = json!(summary["unclassified"].as_u64().unwrap() + 1);
      continue;
    }
    row["backend"] = json!(provenance::normalize(
      row["backend"].as_str().unwrap_or_default()
    ));
    let mut group = json!({});
    for key in IDENTITY.into_iter().chain(SIZES).chain([
      "backend",
      "target",
      "width",
      "placement",
      "policy",
      "schedule",
      "history",
      "conversation",
      "turn",
      "path",
      "profile",
      "reused_tokens",
    ]) {
      if !row[key].is_null() {
        group[key] = row[key].clone();
      }
    }
    let mut checks = missing_identity(&row);
    let key = (group.to_string(), (!checks.is_empty()).then_some(index));
    let group = groups.entry(key).or_insert_with(|| {
      for k in STAGES {
        group[k] = json!("not-tested");
      }
      group["checks"] = json!([]);
      group["source"] = json!([]);
      group["evidence"] = json!([]);
      group
    });
    let stage = stage(&row);
    let status = inspect(&row, stage, &mut checks);
    if features && stage == "full" && status != "not-tested" {
      // Missing KV or reset evidence need not hide an independently checked answer.
      let verified = status != "diagnostic"
        && checks
          .iter()
          .all(|k| matches!(*k, "state_match" | "reset_match" | "numerics" | "quality"));
      for (key, passed) in [
        ("ids", row["ids_match"] == true),
        (
          "answers",
          row["quality"] == "passed" && row["answer_valid"] != false,
        ),
      ] {
        group[key] = json!(verified && passed && group[key] != false);
      }
    }
    let priority = |s| match s {
      "failed" => 4,
      "diagnostic" => 3,
      "missing" => 2,
      "passed" => 1,
      _ => 0,
    };
    if priority(status) > priority(group[stage].as_str().unwrap()) {
      group[stage] = json!(status);
    }
    let source = row["evidence"].as_str().or_else(|| row["source"].as_str());
    if let Some(source) = source {
      group["source"].as_array_mut().unwrap().push(json!(source));
    }
    if !checks.is_empty() {
      let detail = format!("{stage}:{}", checks.join("+"));
      group["checks"].as_array_mut().unwrap().push(json!(detail));
    }
    group["evidence"].as_array_mut().unwrap().push(json!({
      "stage":stage,"status":status,"checks":checks,"source":source,"line":row["index_line"],
      "scope":row["scope"],"job":row["job"],"output":row["output"],"stop":row["stop"],
      "release":row["release"],"numerics":row["numerics"],"reason":row["reason"]
    }));
  }
  for mut group in groups.into_values() {
    let mut next = None;
    for stage in STAGES {
      let status = group[stage].as_str().unwrap();
      let count = &mut summary[stage][status];
      *count = json!(count.as_u64().unwrap_or(0) + 1);
      if next.is_none() && status != "passed" {
        let action = match status {
          "failed" => "investigate",
          "diagnostic" => "review",
          "missing" => "verify",
          _ => "test",
        };
        next = Some(format!("{action}-{stage}"));
      }
    }
    if next.is_none() {
      summary["complete"] = json!(summary["complete"].as_u64().unwrap() + 1);
    }
    group["next"] = if group["evidence"].as_array().unwrap().iter().any(|item| {
      item["status"] != "not-tested"
        && item["checks"]
          .as_array()
          .unwrap()
          .iter()
          .any(|k| k == "release")
    }) {
      json!("verify-release")
    } else if group["backend"] == "mixed" {
      json!("use-pure-path")
    } else {
      json!(next.as_deref().unwrap_or("review-results"))
    };
    report.rows.push(group);
  }
  report.summary = summary;
  report.errors = input.errors;
  report.warnings = input.warnings;
  if features {
    by_feature(report)
  } else {
    report
  }
}

/// Count independent stages across requests. Only a single case passing all
/// stages is a complete chain, even when each stage has a passing sample.
fn by_feature(cases: Report) -> Report {
  let mut report = Report::new(&[
    "feature", "model", "backend", "decoder", "target", "cases", "local", "expanded", "full",
    "ids", "answers", "complete", "issues",
  ]);
  let mut groups = BTreeMap::new();
  for row in &cases.rows {
    let mut identity = json!({});
    for key in ["feature", "model", "backend", "decoder", "target"] {
      identity[key] = row[key].clone();
    }
    groups
      .entry(identity.to_string())
      .or_insert_with(|| (identity, Vec::new()))
      .1
      .push(row);
  }
  for (mut group, rows) in groups.into_values() {
    group["cases"] = json!(rows.len());
    for key in ["ids", "answers"] {
      let tested = rows.iter().filter(|r| r["full"] != "not-tested").count();
      let passed = rows.iter().filter(|r| r[key] == true).count();
      group[key] = json!(format!("{passed}/{tested}"));
    }
    group["complete"] = json!(rows
      .iter()
      .filter(|r| STAGES.iter().all(|s| r[*s] == "passed"))
      .count());
    let mut issues = vec![];
    for stage in STAGES {
      let mut counts = BTreeMap::new();
      for row in &rows {
        if let Some(status) = row[stage].as_str().filter(|&s| s != "not-tested") {
          *counts.entry(status).or_insert(0usize) += 1;
        }
      }
      let tested: usize = counts.values().sum();
      let passed = counts.get("passed").copied().unwrap_or(0);
      group[stage] = json!(format!("{passed}/{tested}"));
      group["stage_counts"][stage] = json!(counts);
      for (status, count) in counts {
        if status != "passed" {
          issues.push(format!("{stage}:{status}={count}"));
        }
      }
    }
    group["issues"] = json!(issues);
    report.rows.push(group);
  }
  report.summary = cases.summary;
  report.summary["stages"] = json!("passed/tested");
  report.summary["cases"] = json!(cases.rows.len());
  report.errors = cases.errors;
  report.warnings = cases.warnings;
  report
}
