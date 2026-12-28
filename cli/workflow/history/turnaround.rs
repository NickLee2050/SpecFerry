//! Read the early supervisor's separate and grouped trials. Its stored ratio
//! is deliberately ignored. Job clocks include supervisor entry and release.
use super::{error, finite, identifier, origin, read};
use crate::common::{Query, Report};
use crate::experiments::timing;
use serde_json::{json, Value};
use std::path::Path;
use time::{format_description::well_known::Rfc3339, OffsetDateTime};

fn timestamp(dir: &Path, file: &str) -> Query<String> {
  let ms = read(dir, file)?.trim().parse::<i64>().map_err(error)?;
  OffsetDateTime::from_unix_timestamp_nanos(i128::from(ms) * 1_000_000)
    .map_err(error)?
    .format(&Rfc3339)
    .map_err(error)
}

pub(super) fn load(dir: &Path, jobs: &str, report: &mut Report) -> Query<()> {
  let data: Value = serde_json::from_str(&read(dir, "evidence/comparison.json")?).map_err(error)?;
  let requests = |k: &str| {
    data[k]["requests"]
      .as_array()
      .ok_or("Expected independent and grouped runs")
  };
  let (separate, group) = (requests("separate")?, requests("group")?);
  let plan: Vec<_> = jobs
    .lines()
    .filter_map(|s| s.split_once(' '))
    .filter(|(_, mode)| *mode != "qualification")
    .map(|(job, _)| job)
    .collect();
  let (last, controls) = plan.split_last().ok_or("Missing comparison plan")?;
  if controls.len() != separate.len() || group.len() != separate.len() || group.is_empty() {
    return Err("Comparison plan differs from recorded requests".into());
  }
  for (i, job) in plan.iter().enumerate() {
    identifier(job)?;
    let joined = i == controls.len();
    let rows = if joined {
      group.as_slice()
    } else {
      std::slice::from_ref(&separate[i])
    };
    let case = format!("results/{job}");
    let mut info = origin::case(&dir.join("evidence"), job, "comparison.json", &case)?;
    let cmd = shlex::split(&read(dir, &format!("{case}/command"))?).ok_or("Invalid command")?;
    let caps = cmd
      .windows(2)
      .find(|v| v[0] == "--request-caps")
      .map(|v| v[1].as_str());
    let cap = rows[0]["keys"]["max_new_tokens"]
      .as_str()
      .or_else(|| cmd.get(3).map(String::as_str));
    info["source_type"] = json!("archived comparison");
    info["arm"] = json!(if joined { "grouped" } else { "independent" });
    info["started_at"] = json!(timestamp(dir, &format!("{case}/began"))?);
    if info["release"] == "recorded" {
      info["released_at"] = json!(timestamp(dir, &format!("{case}/finished"))?);
    }
    for (j, request) in rows.iter().enumerate() {
      let keys = &request["keys"];
      let time = |k: &str| finite(keys[k].as_str().ok_or("Missing request timing")?);
      let count = |k: &str| {
        keys[k]
          .as_str()
          .ok_or("Missing count")?
          .parse::<usize>()
          .map_err(error)
      };
      let signature = &request["signature"];
      let ids: Vec<u32> = serde_json::from_value(signature[1].clone()).map_err(error)?;
      let (input, n) = (count("input_tokens")?, count("output_tokens")?);
      let (first, wall) = (time("ttft_s")?, time("wall_s")?);
      let stop = &keys["stop_reason"];
      let limit = caps
        .and_then(|s| s.split(',').nth(j))
        .or(cap)
        .and_then(|s| s.parse::<usize>().ok());
      if signature[0] != input
        || signature[2] != *stop
        || input == 0
        || n == 0
        || n != ids.len()
        || count("request")? != j + 1
        || first <= 0.
        || wall < first
        || (n > 1 && wall == first)
        || !matches!(stop.as_str(), Some("max_new_tokens" | "eos"))
        || limit.is_some_and(|c| n > c || (stop == "max_new_tokens" && n != c))
      {
        return Err(format!("Inconsistent recorded request: {job}"));
      }
      let ordinal = if joined { j } else { i };
      let matches = separate[ordinal]["signature"] == group[ordinal]["signature"];
      let setup = keys["prepare_s"]
        .as_f64()
        .or(keys["session_setup_s"].as_str().map(finite).transpose()?);
      let mut row = json!({"index":j+1,"tag":controls[ordinal],"ordinal":ordinal+1,
        "input":input,"output":n,"stop":stop,"cap":limit,"scope":"generation",
        "result":{"ids":ids,"stop_reason":stop},"ttft_s":first,"wall_s":wall,
        "post_first_tok_s":specferry_inference::metrics::decode_rate(n,first,wall),
        "output_tok_s":n as f64/wall,"setup_s":setup,"reset_s":time("reset_s")?,
        "numerics":if matches {"ids-match"}else{"mismatch"},
        "status":if !matches {"diagnostic"}else if info["release"]!="recorded" {
          "unverified"
        }else{"measured"}});
      origin::apply(&mut row, &info, request);
      report.rows.push(row);
    }
  }
  timing::load_setup(&mut report.rows, &mut report.warnings);
  report.summary = json!({"source_type":"archived comparison","scope":"generation",
    "grouped_job":last,"drained":dir.join("evidence/drained").is_file()});
  Ok(())
}
