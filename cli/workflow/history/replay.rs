//! Recognize numerical traces and partial replays without promoting them to generation.
mod joint;
mod prefill;

use super::{error, finite, generation_batch, identifier, origin, read, single_generation};
use crate::common::{Query, Report};
use serde_json::{json, Value};
use std::path::Path;

pub(super) fn table() -> Report {
  Report::new(&[
    "queue",
    "job",
    "tag",
    "arm",
    "backend",
    "scope",
    "index",
    "input",
    "cap",
    "output",
    "quality",
    "status",
    "release",
    "depth",
    "width",
    "repeat",
    "prefill_s",
    "history_bytes",
    "m_bins",
    "c_bins",
    "m_blocks",
    "c_blocks",
    "single_rows",
    "baseline",
    "same_blocks_different_kv",
    "ttft_x",
    "wall_x",
    "decode_x",
    "kv_saved_pct",
    "resident",
    "history_us",
    "select_us",
    "numerics",
    "comparison_flagged",
    "switch_us",
    "load_us",
    "append_s",
    "identical",
    "ttft_s",
    "post_first_tok_s",
    "wall_s",
    "captured",
    "bad_router_rows",
    "token",
    "devices",
    "variant",
    "ref",
    "pairs",
    "bytes",
    "fail",
    "prefix_ms",
    "decode15_ms",
    "tail_ms",
    "mode",
    "before_us",
    "traced_us",
    "after_us",
    "stable",
    "exact",
    "graph_us",
    "relay_us",
    "wall_us",
    "cosine",
    "rel_l2",
  ])
}

fn row_replay(line: &str, key: &str) -> Query<Value> {
  let raw: Value = if line.starts_with("rows=") {
    let mut fields = json!({"tag":key});
    for word in line.split_whitespace() {
      let (name, value) = word.split_once('=').ok_or("Invalid row replay")?;
      let field = match name {
        "valid" => "input",
        "rows" => "width",
        other => other,
      };
      if fields.get(field).is_some() {
        return Err(format!("Duplicate {field}"));
      }
      fields[field] = serde_json::from_str(value).map_err(error)?;
    }
    fields
  } else {
    serde_json::from_str(line).map_err(error)?
  };
  if raw["tag"] != key
    || !raw["identical"].is_boolean()
    || ["width", "repeat"]
      .iter()
      .any(|k| raw[k].as_u64().unwrap_or_default() == 0)
    || ["prefill_s", "append_s"]
      .iter()
      .any(|k| !raw[k].as_f64().is_some_and(|n| n > 0.))
  {
    return Err(format!("Invalid row replay: {key}"));
  }
  let mut row = json!({"scope":"row replay","status":"diagnostic"});
  for field in [
    "input",
    "width",
    "repeat",
    "prefill_s",
    "append_s",
    "setup_s",
    "identical",
  ] {
    row[field] = raw[field].clone();
  }
  Ok(row)
}

pub(super) fn metrics(dir: &Path, key: &str, file: &str, report: &mut Report) -> Query<()> {
  identifier(key)?;
  let text = read(dir, file)?;
  let first = text.lines().next().unwrap_or_default();
  if text
    .lines()
    .any(|s| s.starts_with("resident=") && s.contains(" executed="))
    && (text.contains("\ntrial=0 schedule=") || text.contains("\npartial_equal="))
  {
    let info = origin::metadata(dir, key, file)?;
    report.rows.extend(joint::parse(dir, key, &text, &info)?);
    return Ok(());
  }
  if first.starts_with("mode=") && first.contains(" next_mask=") {
    let info = origin::metadata(dir, key, file)?;
    let replay = super::stage_trace::graph_chain::parse(&text)?;
    for mut row in replay.rows {
      row["scope"] = replay.summary["scope"].clone();
      row["status"] = json!("diagnostic");
      row["mode"] = replay.summary["mode"].clone();
      origin::apply(&mut row, &info, &Value::Null);
      report.rows.push(row);
    }
    return Ok(());
  }
  if let Some(records) = prefill::parse(dir, key, &text) {
    let info = origin::metadata(dir, key, file)?;
    for mut row in records? {
      row["status"] = json!("diagnostic");
      origin::apply(&mut row, &info, &Value::Null);
      report.rows.push(row);
    }
    return Ok(());
  }
  let data = serde_json::from_str::<Value>(first).unwrap_or_default();
  if data["variant"].is_string() && data.get("pairs").is_some() {
    let info = origin::metadata(dir, key, file)?;
    for line in text.lines() {
      let raw: Value = serde_json::from_str(line).map_err(error)?;
      let mut row = json!({"scope":"state comparison","status":"diagnostic"});
      for key in ["variant", "ref"] {
        row[key] = json!(raw[key]
          .as_str()
          .filter(|v| !v.is_empty())
          .ok_or("Missing variant")?);
      }
      for key in ["pairs", "bytes", "fail"] {
        row[key] = json!(raw[key].as_u64().ok_or_else(|| format!("Invalid {key}"))?);
      }
      origin::apply(&mut row, &info, &raw);
      report.rows.push(row);
    }
    return Ok(());
  }
  if (first.starts_with("rows=") && first.contains("append_s="))
    || (data.get("prefill_s").is_some() && data.get("append_s").is_some())
  {
    let info = origin::metadata(dir, key, file)?;
    for line in text.lines() {
      let mut row = row_replay(line, key)?;
      origin::apply(&mut row, &info, &data);
      report.rows.push(row);
    }
    return Ok(());
  }
  if data["index"].is_u64() && data["ids"].is_array() && data["ttft_s"].is_number() {
    return generation_batch(dir, key, file, report);
  }
  if data["depth"].is_u64() && data["events"].is_array() {
    if text.lines().count() != 1 {
      return Err("Expected one suffix replay".into());
    }
    let mut row = single_generation(dir, key, file, &data)?;
    row["depth"] = data["depth"].clone();
    row["trace"] = data["trace"].clone();
    row["unload_s"] = data["unload_s"].clone();
    row["status"] = json!("diagnostic");
    report.rows.push(row);
    return Ok(());
  }
  let mut row = json!({"status":"diagnostic","scope":"unparsed"});
  if data["scope"] == "traced" && data.get("bad_router_rows").is_some() {
    if data["tag"] != key || text.lines().count() != 1 {
      return Err("Invalid route trace".into());
    }
    row["scope"] = json!("route trace");
    for field in ["input", "captured", "bad_router_rows", "token"] {
      row[field] = json!(data[field]
        .as_u64()
        .ok_or_else(|| format!("Invalid {field}"))?);
    }
  } else if let Some(raw) = first.strip_prefix("rc 0 devices ") {
    let devices = raw.parse::<usize>().map_err(error)?;
    let queries = text.lines().filter_map(|s| s.strip_prefix("query rc="));
    row["scope"] = json!("device status");
    row["devices"] = json!(devices);
    row["queries"] = json!(queries.clone().count());
    row["failed_queries"] = json!(queries.filter(|s| *s != "0").count());
  } else {
    for field in text.split_whitespace() {
      if let Some((k @ ("prefix_ms" | "decode15_ms" | "tail_ms"), value)) = field.split_once('=') {
        let n = finite(value)?;
        if n < 0. || !row[k].is_null() {
          return Err(format!("Invalid {k}"));
        }
        row[k] = json!(n);
        row["scope"] = json!("replay");
      }
    }
    if row["scope"] == "unparsed" {
      row["status"] = json!("unparsed");
      report.warnings.push(format!("Unparsed evidence: {file}"));
    }
  }
  origin::apply(&mut row, &origin::metadata(dir, key, file)?, &data);
  report.rows.push(row);
  Ok(())
}
