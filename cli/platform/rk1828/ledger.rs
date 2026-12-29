use crate::common::{child, Query, Report};
use crate::experiments::provenance;
use crate::platform::LEDGER;
use serde_json::{json, Value};
use std::path::Path;

fn number(name: &str, raw: &str) -> Query<Value> {
  if raw.is_empty() {
    return Ok(Value::Null);
  }
  let n = raw.parse::<f64>().map_err(|_| format!("Invalid {name}"))?;
  if !n.is_finite() || n < 0.0 {
    return Err(format!("Invalid {name}"));
  }
  Ok(json!(n))
}

fn parse(headers: &csv::StringRecord, record: &csv::StringRecord, reviewed: bool) -> Query<Value> {
  let mut row = json!({"platform":"rk1828","target":"rk1828","timing":"generation"});
  for (name, raw) in headers.iter().zip(record.iter()) {
    // Do not import derived claims (including legacy ratios) from an arbitrary TSV.
    if !matches!(
      name,
      "model"
        | "backend"
        | "decoder"
        | "input"
        | "capacity"
        | "path"
        | "cap"
        | "output"
        | "stop"
        | "runs"
        | "scope"
        | "source"
        | "request_id"
        | "timing"
        | "profile"
        | "compile_backend"
        | "execution_backend"
        | "segments"
        | "quality"
        | "release"
        | "numerics"
        | "deployment"
        | "width"
        | "placement"
        | "policy"
        | "timing_valid"
        | "ttft_s"
        | "wall_s"
        | "output_tok_s"
        | "decode_tok_s"
        | "ttft_range_s"
        | "wall_range_s"
        | "output_range_tok_s"
        | "decode_range_tok_s"
        | "prepare_s"
        | "host_setup_s"
        | "session_setup_s"
        | "reset_s"
        | "first_decode_s"
    ) {
      continue;
    }
    row[name] = match name {
      "segments" if !raw.is_empty() => {
        serde_json::from_str(raw).map_err(|e| format!("Invalid segments: {e}"))?
      }
      "input" | "output" | "capacity" | "runs" | "cap" | "width" if !raw.is_empty() => {
        json!(raw.parse::<u64>().map_err(|_| format!("Invalid {name}"))?)
      }
      _ if name.ends_with("_s") && !name.contains("range") => number(name, raw)?,
      _ if raw.is_empty() => Value::Null,
      _ => json!(raw),
    };
  }
  for key in [
    "model", "backend", "decoder", "input", "capacity", "scope", "source", "runs",
  ] {
    if row[key].is_null() {
      return Err(format!("Missing {key}"));
    }
  }
  if row["scope"] != "excluded-capacity" {
    for k in ["cap", "output", "wall_s", "ttft_s", "output_tok_s", "runs"] {
      if !row[k].as_f64().is_some_and(|v| v > 0.0) {
        return Err(format!("Missing or invalid {k}"));
      }
    }
    let n = row["output"].as_u64().unwrap();
    let cap = row["cap"].as_u64().unwrap();
    let wall = row["wall_s"].as_f64().unwrap();
    let first = row["ttft_s"].as_f64().unwrap();
    if !matches!(row["stop"].as_str(), Some("max_new_tokens" | "eos"))
      || n > cap
      || (row["stop"] == "max_new_tokens" && n != cap)
      || wall < first
      || (n > 1 && (wall <= first || !row["decode_tok_s"].as_f64().is_some_and(|x| x > 0.0)))
    {
      return Err("Inconsistent generation counts or timings".into());
    }
    if n == 1 {
      row["decode_tok_s"] = Value::Null;
    }
    if !reviewed && row["runs"] == 1 {
      row["output_tok_s"] = json!(n as f64 / wall);
      row["decode_tok_s"] = json!(specferry_inference::metrics::decode_rate(
        n as usize, first, wall
      ));
    }
    // The published ledger requires a verified family fixture for each request.
    // Arbitrary TSVs must supply their own request identity.
    if reviewed && row["request_id"].is_null() {
      row["request_id"] = json!(format!(
        "reviewed/{}/{}",
        row["model"].as_str().unwrap(),
        row["input"]
      ));
    }
  }
  provenance::ledger(&mut row, reviewed);
  Ok(row)
}

pub fn load(path: &Path, report: &mut Report) -> Query<()> {
  let path = if path.is_dir() {
    child(path, "generation-coverage.tsv")?
  } else {
    path.to_owned()
  };
  if !path.is_file() {
    return Err("Expected a TSV file".into());
  }
  let reviewed = Path::new(env!("CARGO_MANIFEST_DIR"))
    .parent()
    .is_some_and(|root| root.join(LEDGER) == path);
  let (mut reader, headers) = open(&path)?;
  for (i, record) in reader.records().enumerate() {
    match record
      .map_err(|e| e.to_string())
      .and_then(|r| parse(&headers, &r, reviewed))
    {
      Ok(row) => report.rows.push(row),
      Err(e) => report
        .errors
        .push(format!("{} row {}: {e}", path.display(), i + 2)),
    }
  }
  Ok(())
}

pub(crate) fn open(path: &Path) -> Query<(csv::Reader<std::fs::File>, csv::StringRecord)> {
  let mut reader = csv::ReaderBuilder::new()
    .delimiter(b'\t')
    .from_path(path)
    .map_err(|e| e.to_string())?;
  let headers = reader.headers().map_err(|e| e.to_string())?.clone();
  if headers
    .iter()
    .collect::<std::collections::HashSet<_>>()
    .len()
    != headers.len()
  {
    return Err("Duplicate TSV column".into());
  }
  for key in [
    "model",
    "backend",
    "decoder",
    "input",
    "capacity",
    "cap",
    "output",
    "stop",
    "runs",
    "scope",
    "ttft_s",
    "wall_s",
    "output_tok_s",
    "decode_tok_s",
    "source",
  ] {
    if !headers.iter().any(|h| h == key) {
      return Err(format!("Missing TSV column {key}"));
    }
  }
  Ok((reader, headers))
}
