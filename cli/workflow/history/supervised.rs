//! A supervisor accepts one process at a time. A request result by itself
//! does not confirm which deployment ran, or whether the process released it.
use super::{error, identifier, read};
use crate::common::{Query, Report};
use crate::experiments::{provenance, timing};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::path::Path;

fn released(dir: &Path, data: &Value) -> Query<bool> {
  Ok(
    data["released"] != false
      && !dir.join("halt").try_exists().map_err(error)?
      && dir.join("pass").is_file()
      && dir.join("released").is_file()
      && read(dir, "status").is_ok_and(|s| s.trim() == "0")
      && read(dir, "deployment").is_ok_and(|s| {
        !s.trim().is_empty()
          && data["deployment"]
            .as_str()
            .is_some_and(|v| v.trim() == s.trim())
      })
      && (!dir.join("monitor").try_exists().map_err(error)?
        || crate::platform::rk1828::release::monitor(dir).is_ok()),
  )
}

/// Verify the complete ordered request sequence, including duplicates and
/// the effective output limit. Do not serialize the input IDs in a report.
fn turnaround(dir: &Path, report: &Report) -> Option<f64> {
  if report.summary["drained"] != true || !report.errors.is_empty() || !report.warnings.is_empty() {
    return None;
  }
  let summary: Value = serde_json::from_str(&read(dir, "evidence/summary.json").ok()?).ok()?;
  if summary["invalid_groups"] != 0
    || summary["deferred_groups"] != 0
    || summary["skipped_requests"].as_u64().is_some_and(|n| n > 0)
    || !summary["turnaround_ratio"].is_number()
  {
    return None;
  }
  let mut independent = Vec::new();
  let mut grouped = Vec::new();
  let (mut base, mut candidate) = (0., 0.);
  let deployment = report.rows.first()?["deployment"].as_str()?;
  for process in report.rows.chunk_by(|a, b| a["job"] == b["job"]) {
    if process.iter().any(|row| {
      row["release"] != "verified"
        || row["backend"] != "specferry"
        || !row["profile"].is_string()
        || row["deployment"] != deployment
        || row["scope"] != "generation"
        || row["status"] != "measured"
        || row["timing_valid"] != true
    }) {
      return None;
    }
    let first = process.first()?;
    let (items, total) = match first["arm"].as_str()? {
      "seed" => continue,
      "independent" => (&mut independent, &mut base),
      "grouped" => (&mut grouped, &mut candidate),
      _ => return None,
    };
    let case = first["job"].as_str()?;
    *total += first["supervised_s"].as_f64().filter(|s| *s > 0.)?;
    let prompts = read(dir, &format!("results/{case}/prompts.ids")).ok()?;
    let manifest = read(dir, &format!("results/{case}/requests.jsonl")).ok()?;
    if prompts.lines().count() != process.len() || manifest.lines().count() != process.len() {
      return None;
    }
    for ((row, prompt), line) in process.iter().zip(prompts.lines()).zip(manifest.lines()) {
      let request: Value = serde_json::from_str(line).ok()?;
      let ids = prompt
        .split_whitespace()
        .map(str::parse::<u32>)
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
      if ids.is_empty()
        || row["input"] != ids.len()
        || ["tag", "ordinal", "cap"]
          .iter()
          .any(|k| row[*k] != request[*k])
      {
        return None;
      }
      items.push((
        row["ordinal"].as_u64()?,
        row["tag"].as_str()?,
        ids,
        row["cap"].as_u64()?,
        &row["result"],
        &row["width"],
        &row["schedule"],
        &row["wide_rows"],
        &row["single_rows"],
      ));
    }
  }
  let ratio = base / candidate;
  (!independent.is_empty() && independent == grouped && ratio.is_finite()).then_some(ratio)
}

pub(crate) fn supervised(root: &Path, output: bool) -> Query<Report> {
  load(root, output, false)
}

pub(super) fn load(root: &Path, output: bool, compare: bool) -> Query<Report> {
  let dir = if root.join("supervised").is_dir() {
    root.join("supervised")
  } else {
    root.into()
  };
  let jobs = read(&dir, "control/jobs")?;
  let profile = dir
    .join("control/profile")
    .is_file()
    .then(|| read(&dir, "control/profile"))
    .transpose()?;
  let profile = profile.as_deref().map(str::trim);
  let spec = profile.map(crate::bench::binding).transpose()?;
  let expert = spec.as_ref().is_some_and(|v| v.replay);
  let mut report = if expert && !output {
    Report::new(&[
      "job", "tag", "case", "mode", "graph_us", "relay_us", "wall_us", "status",
    ])
  } else if output {
    Report::new(&["job", "tag", "result"])
  } else {
    Report::new(&[
      "job",
      "tag",
      "arm",
      "backend",
      "scope",
      "input",
      "cap",
      "output",
      "setup_s",
      "reset_s",
      "ttft_s",
      "post_first_tok_s",
      "wall_s",
      "quality",
      "status",
      "release",
    ])
  };
  if profile.is_none() && dir.join("evidence/comparison.json").is_file() {
    super::turnaround::load(&dir, &jobs, &mut report)?;
    return Ok(report);
  }
  let mut seen = BTreeSet::new();
  for line in jobs.lines() {
    let mut fields = line.split_whitespace();
    let id = fields.next().ok_or("Invalid job name")?;
    identifier(id)?;
    let case = dir.join("results").join(id);
    if !case.join("accepted.json").try_exists().map_err(error)? {
      report.warnings.push(format!("No accepted data: {id}"));
      continue;
    }
    let data: Value =
      serde_json::from_str(&read(&dir, &format!("results/{id}/accepted.json"))?).map_err(error)?;
    if !seen.insert(id)
      || data["job"] != id
      || fields.next().is_some_and(|a| data["arm"] != a)
      || data["profile"].as_str().is_some_and(|p| profile != Some(p))
    {
      return Err(format!("Inconsistent accepted job: {id}"));
    }
    let verified = released(&case, &data)?;
    let release = if !verified {
      "unverified"
    } else if data["released"] == true {
      "verified"
    } else {
      "recorded"
    };
    let requests = data["requests"]
      .as_array()
      .filter(|v| !v.is_empty())
      .ok_or("Missing requests")?;
    for (index, sample) in requests.iter().enumerate() {
      let mut row = sample.clone();
      let object = row.as_object_mut().ok_or("Invalid accepted request")?;
      if !compare {
        object.remove("input_ids");
      }
      object.retain(|key, _| {
        !matches!(
          key.as_str(),
          "ratio"
            | "ratios"
            | "speedup"
            | "rank"
            | "ranking"
            | "released_at"
            | "supervised_s"
            | "timing_valid"
            | "output_tok_s"
            | "post_first_tok_s"
        ) && !key.ends_with("_x")
          && !key.ends_with("_ratio")
      });
      let label = |key: &str| data[key].as_str().unwrap_or_default();
      let hint = |key: &str| sample[key].as_str().unwrap_or_default();
      let backend = provenance::route(
        label("compile_backend"),
        label("execution_backend"),
        &[
          label("backend"),
          hint("backend"),
          hint("compile_backend"),
          hint("execution_backend"),
          profile.unwrap_or_default(),
          spec.as_ref().map_or("", |s| s.backend),
        ],
      );
      let backend = provenance::segments(backend, &[&data, sample]);
      for k in [
        "arm",
        "load_id",
        "deployment",
        "model",
        "precision",
        "capacity",
        "started_at",
        "compile_backend",
        "execution_backend",
        "attempt",
      ] {
        row[k] = data[k].clone();
      }
      row["job"] = json!(id);
      row["source_type"] = json!("supervised");
      row["source"] = json!(case.join("accepted.json"));
      row["backend"] = json!(backend);
      row["profile"] = json!(profile);
      row["release"] = json!(release);
      row["process_id"] = json!(case);
      let load = sample["load_id"]
        .as_str()
        .or_else(|| data["load_id"].as_str());
      row["load_id"] = match load.filter(|s| !s.is_empty()) {
        Some(event) if Path::new(event) != case => json!(format!("{}#{event}", case.display())),
        _ => json!(case),
      };
      if let Some(spec) = &spec {
        row["model"] = json!(spec.model);
        row["decoder"] = json!(spec.precision);
        row["capacity"] = json!(spec.capacity);
      }
      if verified {
        row["supervised_s"] = data["elapsed_s"].clone();
        row["released_at"] = data["released_at"].clone();
      }
      let scope = provenance::scope(
        sample,
        if expert {
          "operator replay"
        } else {
          "generation"
        },
      );
      row["scope"] = json!(scope);
      if backend == "mixed" || provenance::rejected(&data) || provenance::rejected(sample) {
        row["status"] = json!("diagnostic");
      } else if !verified {
        row["status"] = json!("unverified");
      } else if row["status"].is_null() {
        row["status"] = json!("measured");
      }
      if row["quality"].is_null() {
        row["quality"] = json!("unknown");
      }
      if let Some(stop) = sample["result"].get("stop_reason") {
        row["stop"] = stop.clone();
      }
      if let (true, Some(n), Some(first), Some(wall)) = (
        matches!(scope, "generation" | "turn"),
        row["output"].as_u64(),
        row["ttft_s"].as_f64(),
        row["wall_s"].as_f64(),
      ) {
        let valid = n > 0
          && first > 0.
          && wall >= first
          && (n == 1 || wall > first)
          && row["input"].as_u64().is_some_and(|n| n > 0)
          && (backend == "mixed"
            || (row["index"] == index + 1
              && row["cap"].as_u64().is_some_and(|cap| {
                cap >= n
                  && (row["stop"] == "eos"
                    || row["stop"] == "max_new_tokens" && n == cap
                    || row["status"] == "diagnostic" && row["stop"].is_null())
              })))
          && row["result"]["ids"].as_array().is_some_and(|ids| {
            ids.len() == n as usize
              && ids
                .iter()
                .all(|v| v.as_u64().is_some_and(|i| i <= u32::MAX as u64))
          });
        if !valid {
          row["status"] = json!("diagnostic");
          report.errors.push(format!(
            "Invalid accepted generation: {id} request {}",
            index + 1
          ));
        }
        row["timing_valid"] = json!(valid && row["status"] == "measured");
        row["output_tok_s"] = json!(valid.then(|| n as f64 / wall));
        row["post_first_tok_s"] =
          json!(valid.then(|| specferry_inference::metrics::decode_rate(n as usize, first, wall)));
      } else if matches!(scope, "generation" | "turn") {
        row["timing_valid"] = json!(false);
        row["status"] = json!("diagnostic");
        report
          .warnings
          .push(format!("Incomplete timing: {id} request {}", index + 1));
      }
      provenance::stamp(&mut row, backend, false);
      report.rows.push(row);
    }
  }
  timing::load_setup(&mut report.rows, &mut report.warnings);
  let drained = dir.join("evidence/drained").is_file()
    && !dir.join("control/halt").try_exists().map_err(error)?;
  report.summary = json!({"scope":if expert {"operator replay"}else{"accepted requests"},
    "source_type":"supervised","drained":drained});
  if let Some(ratio) = turnaround(&dir, &report) {
    report.summary["turnaround_ratio"] = json!(ratio);
    report.summary["turnaround_basis"] = json!("independent / grouped supervised time");
  }
  Ok(report)
}
