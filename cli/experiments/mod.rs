mod compare;
pub(crate) mod provenance;
pub mod record;
pub(crate) mod timing;
pub(crate) mod validation;
use crate::common::{Platform, Query, Report};
use crate::platform::{np101, rk1828, source};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub struct Filters {
  pub model: Option<String>,
  pub backend: Option<String>,
  pub precision: Option<String>,
  pub input: Option<u64>,
}

#[derive(Debug)]
pub struct Comparison {
  pub filters: Filters,
  pub candidate: Option<PathBuf>,
}

fn precision(value: &str) -> String {
  let lower = value.to_ascii_lowercase();
  match lower.as_str() {
    "w4" | "w6" | "w8" => lower + "a16",
    _ => lower,
  }
}

pub(crate) fn accept(row: &Value, key: &str, filter: Option<&str>) -> bool {
  filter.is_none_or(|value| {
    row[key].as_str().is_some_and(|s| {
      value.split(',').any(|v| {
        if key == "decoder" {
          precision(s) == precision(v)
        } else if key == "backend" && provenance::normalize(v) != "unknown" {
          provenance::normalize(s) == provenance::normalize(v)
        } else {
          s.eq_ignore_ascii_case(v)
        }
      })
    })
  })
}

fn load(location: &Path, f: &Filters) -> Query<Report> {
  let (kind, path) = source(location, true)?;
  let mut report = Report::new(&[
    "source_type",
    "target",
    "model",
    "backend",
    "scope",
    "use",
    "decoder",
    "input",
    "capacity",
    "cap",
    "output",
    "ttft_s",
    "decode_tok_s",
    "output_tok_s",
    "runs",
    "quality",
    "source",
  ]);
  match kind {
    Platform::Rk1828 => rk1828::ledger::load(&path, &mut report)?,
    Platform::Np101 => {
      np101::generation::load(&path, &mut report)?;
      for row in &mut report.rows {
        row["source_type"] = json!("np101");
        provenance::stamp(row, "unknown", false);
      }
    }
  }
  report.rows.retain(|r| {
    accept(r, "model", f.model.as_deref())
      && accept(r, "backend", f.backend.as_deref())
      && accept(r, "decoder", f.precision.as_deref())
      && f.input.is_none_or(|n| r["input"] == n)
  });
  report.rows.sort_by(|a, b| {
    let key = |r: &Value| {
      (
        r["model"].to_string(),
        r["input"].as_u64(),
        r["decoder"].to_string(),
        r["backend"].to_string(),
      )
    };
    key(a).cmp(&key(b))
  });
  Ok(report)
}

pub fn results(location: &Path, filters: &Filters) -> Query<Report> {
  let mut report = load(location, filters)?;
  let mut scopes = std::collections::BTreeMap::new();
  for row in &report.rows {
    *scopes
      .entry(row["scope"].as_str().unwrap_or("unknown"))
      .or_insert(0) += 1;
  }
  report.summary = json!({"scopes":scopes});
  let first = report.rows.first();
  if let Some(row) = first {
    report.summary["source_type"] = row["source_type"].clone();
  }
  if first.is_some_and(|row| row["source_type"] == "np101") {
    timing::summarize(&mut report);
  }
  Ok(report)
}

pub use compare::compare;

pub struct Coverage {
  pub filters: Filters,
  pub features: bool,
}

pub fn coverage(location: &Path, args: &Coverage) -> Query<Report> {
  let data = results(location, &args.filters)?;
  let mut report = Report::new(&[
    "source_type",
    "target",
    "model",
    "backend",
    "decoder",
    "path",
    "executed",
    "qualified",
    "external_reference",
    "diagnostic",
    "excluded",
    "summary",
    "other",
    "inputs",
  ]);
  let mut groups = std::collections::BTreeMap::new();
  for row in &data.rows {
    let path = if args.features {
      &row["path"]
    } else {
      &Value::Null
    };
    let key = ["target", "model", "backend", "decoder"].map(|k| row[k].as_str());
    let group = groups.entry((key, path.as_str())).or_insert_with(|| {
      json!({
        "platform":row["platform"],
        "target":row["target"],
        "source_type":row["source_type"],
        "model": row["model"],
        "backend": row["backend"],
        "decoder": row["decoder"],
        "path": path,
        "executed": 0,
        "qualified":0,
        "external_reference":0,
        "diagnostic": 0,
        "excluded": 0,
        "summary": 0,
        "other": 0,
        "inputs": [],
        "records": []
      })
    });
    let scope = row["scope"].as_str().unwrap_or("unknown");
    let field = match scope {
      "single" | "repeated" | "diagnostic" => "executed",
      "excluded-capacity" => "excluded",
      "summary" => "summary",
      _ => "other",
    };
    group[field] = json!(group[field].as_u64().unwrap() + 1);
    if scope == "diagnostic" || row["use"] == "diagnostic" {
      group["diagnostic"] = json!(group["diagnostic"].as_u64().unwrap() + 1);
    }
    for field in ["qualified", "external_reference"] {
      if row[field] == true {
        group[field] = json!(group[field].as_u64().unwrap() + 1);
      }
    }
    if field == "executed" {
      if let Some(input) = row["input"].as_u64() {
        group["inputs"].as_array_mut().unwrap().push(json!(input));
      }
    }
    group["records"].as_array_mut().unwrap().push(json!({
      "source": row["source"],
      "input": row["input"],
      "capacity": row["capacity"],
      "cap": row["cap"],
      "output": row["output"],
      "path": row["path"],
      "use":row["use"],
      "scope": scope
    }));
  }
  report.rows = groups.into_values().collect();
  report.summary = data.summary;
  report.summary["records"] = json!(data.rows.len());
  for field in ["executed", "qualified", "external_reference", "diagnostic"] {
    report.summary[field] = json!(report
      .rows
      .iter()
      .filter_map(|r| r[field].as_u64())
      .sum::<u64>());
  }
  report.errors = data.errors;
  report.warnings = data.warnings;
  Ok(report)
}
