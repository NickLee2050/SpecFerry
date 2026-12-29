//! Sum work once per load, and measure the span separately so overlap and
//! controller gaps cannot be mistaken for serial execution time.
use crate::common::Report;
use serde_json::{json, Value};
use std::{collections::BTreeMap, path::Path};
use time::{format_description::well_known::Rfc3339, OffsetDateTime};

fn stamp(value: &Value) -> Option<OffsetDateTime> {
  OffsetDateTime::parse(&value.as_str()?.trim().replace(',', "."), &Rfc3339).ok()
}

fn span(row: &Value) -> Option<(OffsetDateTime, OffsetDateTime)> {
  let start = stamp(&row["started_at"])?;
  let end = stamp(&row["released_at"])?;
  (end > start).then_some((start, end))
}

fn number(v: &Value) -> Option<f64> {
  v.as_f64().filter(|s| *s >= 0.)
}

/// Propagate a setup measured only on the first request before filtering
/// individual requests. A conflicting repeat makes the setup unknown.
pub(crate) fn load_setup(rows: &mut [Value], warnings: &mut Vec<String>) {
  let mut setup = BTreeMap::new();
  for row in rows.iter() {
    if row["setup_s"].is_null() {
      continue;
    }
    let Some(id) = row["load_id"].as_str() else {
      continue;
    };
    let value = number(&row["setup_s"]).filter(|s| *s > 0.);
    let prev = setup.entry(id.to_owned()).or_insert(value);
    if *prev != value || value.is_none() {
      *prev = None;
      warnings.push(format!("Conflicting or invalid setup time: {id}"));
    }
  }
  for row in rows {
    row["load_setup_s"] = json!(row["load_id"].as_str().and_then(|id| setup.get(id)));
  }
}

fn add_total(v: &mut Value, key: &str, count: usize, values: impl Iterator<Item = f64>) {
  let (n, sum) = values.fold((0, 0.), |(n, s), x| (n + 1, s + x));
  v[format!("{key}_s")] = json!((n > 0 && sum.is_finite()).then_some(sum));
  v[format!("missing_{key}")] = json!(count - n);
}

fn totals(rows: &[&Value]) -> Value {
  let mut loads = BTreeMap::new();
  let mut processes = BTreeMap::new();
  let mut unknown = 0;
  for row in rows {
    let Some(id) = row["load_id"].as_str() else {
      unknown += 1;
      continue;
    };
    loads.entry(id).or_insert(*row);
    processes
      .entry(row["process_id"].as_str().unwrap_or(id))
      .or_insert(*row);
  }
  let mut v = json!({"requests":rows.len(),"loads":loads.len(),"processes":processes.len(),
    "unknown_load_requests":unknown});
  add_total(
    &mut v,
    "setup",
    loads.len(),
    loads.values().filter_map(|r| number(&r["load_setup_s"])),
  );
  add_total(
    &mut v,
    "reset",
    rows.len(),
    rows.iter().filter_map(|r| number(&r["reset_s"])),
  );
  add_total(
    &mut v,
    "generation",
    rows.len(),
    rows.iter().filter_map(|r| number(&r["wall_s"])),
  );
  let intervals: Vec<_> = processes.values().filter_map(|r| span(r)).collect();
  let supervised = processes.values().filter_map(|r| {
    number(&r["supervised_s"])
      .filter(|v| *v > 0.)
      .or_else(|| span(r).map(|(a, b)| (b - a).as_seconds_f64()))
  });
  add_total(&mut v, "supervised", processes.len(), supervised);
  v["missing_interval"] = json!(processes.len() - intervals.len());
  let bound = intervals
    .iter()
    .copied()
    .reduce(|(a, b), (c, d)| (a.min(c), b.max(d)));
  if let Some((a, b)) = bound {
    if unknown == 0 && processes.len() == intervals.len() {
      v["elapsed_s"] = json!((b - a).as_seconds_f64());
      v["started_at"] = json!(a.format(&Rfc3339).ok());
      v["released_at"] = json!(b.format(&Rfc3339).ok());
    }
  }
  v
}

pub(crate) fn summarize(report: &mut Report) {
  let mut scopes = BTreeMap::new();
  for row in &mut report.rows {
    *scopes
      .entry(row["scope"].as_str().unwrap_or("unknown").to_owned())
      .or_insert(0usize) += 1;
    if row["platform"] == "np101" && row["scope"] != "summary" {
      if let Some(dir) = row["source"].as_str().and_then(|s| Path::new(s).parent()) {
        let initialization = dir.join("initialization.json");
        if initialization.is_file() {
          row["load_id"] = json!(initialization);
          row["load_setup_s"] = row["prepare_s"].clone();
        }
      }
    }
  }
  report.summary["scopes"] = json!(scopes);
  let mut rows = report
    .rows
    .iter()
    .filter(|r| r["source_type"] != "experiment")
    .filter(|r| {
      matches!(r["scope"].as_str(), Some("generation" | "turn"))
        || (r["platform"] == "np101" && r["timing"] == "generation" && r["scope"] != "summary")
    })
    .collect::<Vec<_>>();
  if rows.is_empty() {
    return;
  }
  let raw = rows.len();
  rows.retain(|r| {
    r["use"] != "diagnostic" && r["status"] != "unverified" && r["timing_valid"] != false
  });
  report.summary["excluded_requests"] = json!(raw - rows.len());
  let summary = totals(&rows);
  for (key, value) in summary.as_object().unwrap() {
    report.summary[key] = value.clone();
  }
  if summary["missing_setup"] != 0 {
    let known: Vec<_> = rows
      .iter()
      .copied()
      .filter(|r| r["load_setup_s"].is_number())
      .collect();
    if !known.is_empty() {
      report.summary["with_setup"] = totals(&known);
    }
  }
  for field in ["arm", "backend"] {
    let mut groups = BTreeMap::new();
    for row in &rows {
      if let Some(name) = row[field].as_str() {
        groups.entry(name).or_insert_with(Vec::new).push(*row);
      }
    }
    for (name, members) in groups {
      report.summary[format!("by_{field}")][name] = totals(&members);
    }
  }
}
