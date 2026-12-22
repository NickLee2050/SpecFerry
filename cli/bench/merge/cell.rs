//! Select complete measurements and reduce repeated samples for one ledger cell.
use super::{count, number, text};
use serde_json::{json, Value};
use specferry_inference::{metrics::decode_rate, Result};
use std::{
  cmp::Reverse,
  collections::BTreeSet,
  fs,
  path::{Path, PathBuf},
};

pub(super) fn admits(n: usize, cap: usize) -> bool {
  matches!(
    (n, cap),
    (64 | 384 | 513 | 1025 | 1920, 16) | (193, 64) | (896, 16..)
  )
}

pub(super) fn schedule(row: &Value, cmd: &[String]) -> Result<&'static str> {
  if row["backend"] == "Session" {
    return Ok("native");
  }
  let flag = |name: &str| cmd.iter().any(|s| s == name);
  match row["model"].as_str().unwrap_or_default() {
    "Qwen4-9B-A3B"
      if row["comparison"] == "exact"
        && [
          "--paired-rows",
          "--compact-kv-graphs",
          "--delta-pair-graphs",
        ]
        .into_iter()
        .all(flag) =>
    {
      return Ok("paired-compact-joined")
    }
    "Gemma4-E4B" if flag("--m1-tail") && text(&row["variant"]).contains("wide") => {
      return Ok(if text(&row["variant"]).contains("tail2") {
        "M128-M1-tail"
      } else {
        "M128"
      })
    }
    model @ ("Qwen3.5-9B" | "Gemma4-14B-A4B") => {
      if cmd.len() < 2
        || Path::new(&cmd[0])
          .file_name()
          .is_none_or(|s| s != "specferry_rk1828_dense_generate")
        || !Path::new(&cmd[1]).is_dir()
      {
        return Err("Missing dense adapter or package".into());
      }
      let layout = Path::new(&cmd[1]).join("layout");
      let grouped = layout.try_exists()?;
      if grouped && fs::read_to_string(layout)?.trim() != "grouped-c512" {
        return Err("Unknown package layout".into());
      }
      if model == "Qwen3.5-9B" && flag("--pipeline-delta") {
        return Ok(if grouped {
          "grouped-pipeline"
        } else {
          "pipeline"
        });
      }
      if model == "Gemma4-14B-A4B" && flag("--ranged-kv") {
        return Ok(if grouped { "grouped-M1" } else { "M1" });
      }
    }
    _ => (),
  }
  Err(format!("Unreviewed schedule: {}", row["tag"]).into())
}

pub(super) fn validate(row: &Value, fixtures: &[PathBuf]) -> Result<()> {
  let n = count(row, "input")?;
  let cap = count(row, "limit")?;
  let out = count(row, "output")?;
  let capacity = count(row, "capacity")?;
  let family = if text(&row["model"]).starts_with("Gemma4") {
    "g4"
  } else {
    "q9"
  };
  let prompt = text(&row["prompt_ids"]);
  let mut seen = false;
  for base in fixtures {
    let file = base.join(format!("{family}-{n}.ids"));
    if file.try_exists()? {
      if !fs::read_to_string(file)?
        .split_whitespace()
        .eq(prompt.split_whitespace())
      {
        return Err(format!("Different prompt for {}", row["tag"]).into());
      }
      seen = true;
    }
  }
  if !seen
    || n == 0
    || n.checked_add(cap).is_none_or(|x| x > capacity)
    || prompt.split_whitespace().count() != n
    || row["valid"] != true
    || out == 0
    || out > cap
    || text(&row["ids"]).split_whitespace().count() != out
    || !(row["stop"] == "eos" || (row["stop"] == "max_new_tokens" && out == cap))
  {
    return Err(format!("Invalid generation for {}", row["tag"]).into());
  }
  let first = number(row, "ttft_s")?;
  let wall = number(row, "wall_s")?;
  let check = |field: &str, rate: f64| -> Result<()> {
    let actual = number(row, field)?;
    if !rate.is_finite() || (actual - rate).abs() > 1e-6f64.max(1e-4 * actual.abs().max(rate.abs()))
    {
      return Err(format!("Inconsistent {field} for {}", row["tag"]).into());
    }
    Ok(())
  };
  if first <= 0. || first > wall {
    return Err("Invalid TTFT".into());
  }
  check("output_tok_s", out as f64 / wall)?;
  if out > 1 {
    check(
      "decode_tok_s",
      decode_rate(out, first, wall).ok_or("Invalid Decode timing")?,
    )?
  }
  Ok(())
}

pub(super) fn summarize(rows: &[Value], path: &str, alias: &str) -> Result<Value> {
  let first = rows.first().ok_or("No samples")?;
  let mut seen = BTreeSet::new();
  for row in rows {
    for key in [
      "model",
      "backend",
      "precision",
      "capacity",
      "input",
      "prompt_ids",
      "limit",
      "tag",
      "ids",
      "stop",
      "variant",
    ] {
      if text(&row[key]) != text(&first[key]) || (key != "variant" && row[key].is_null()) {
        return Err(format!("Mixed or missing {key} in {}", first["tag"]).into());
      }
    }
    let index = if path == "screen" && row.get("index").is_some() {
      count(row, "index")?
    } else {
      0
    };
    if !seen.insert((index, count(row, "repeat")?)) {
      return Err("Duplicate observation".into());
    }
  }
  let diagnostic = rows.iter().any(|r| r["comparison"] == "diagnostic")
    || (first["backend"] == "SpecFerry"
      && first["precision"] == "W4A16"
      && matches!(
        first["model"].as_str(),
        Some("Gemma4-14B-A4B" | "Qwen3.5-0.8B")
      ));
  let scope = if diagnostic {
    "diagnostic"
  } else if rows.len() >= 3 {
    "repeated"
  } else {
    "single"
  };
  let source = format!("{alias}/{}", text(&first["tag"]));
  let mut result = json!({"decoder":first["precision"],"path":path,"cap":first["limit"],
    "runs":rows.len(),"scope":scope,"source":source});
  for k in ["model", "backend", "input", "capacity", "output", "stop"] {
    result[k] = first[k].clone()
  }
  for (field, range) in [
    ("ttft_s", "ttft_range_s"),
    ("wall_s", "wall_range_s"),
    ("output_tok_s", "output_range_tok_s"),
    ("decode_tok_s", "decode_range_tok_s"),
    ("prepare_s", ""),
    ("host_setup_s", ""),
    ("session_setup_s", ""),
    ("reset_s", ""),
    ("first_decode_s", ""),
  ] {
    if field == "decode_tok_s" && count(first, "output")? == 1
      || rows.iter().any(|r| r[field].is_null() || r[field] == "")
    {
      continue;
    }
    let mut values = rows
      .iter()
      .map(|r| number(r, field))
      .collect::<Result<Vec<_>>>()?;
    values.sort_by(f64::total_cmp);
    let last = values.len() - 1;
    let median = (values[last / 2] + values[values.len() / 2]) * 0.5;
    result[field] = json!(format!("{median:.6}"));
    if !range.is_empty() && last > 0 {
      result[range] = json!(format!("{:.6}..{:.6}", values[0], values[last]))
    }
  }
  Ok(result)
}

pub(super) fn priority(r: &Value) -> Result<(usize, bool, bool, Reverse<usize>, usize)> {
  Ok((
    if text(&r["cap"]).is_empty() {
      0
    } else {
      count(r, "cap")?
    },
    r["path"] == "paired-compact-joined" && r["scope"] == "repeated",
    r["path"] == "M128-M1-tail" && matches!(count(r, "input")? % 128, 1 | 2),
    Reverse(count(r, "capacity")?),
    count(r, "runs")?,
  ))
}
