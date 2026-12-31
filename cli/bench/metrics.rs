//! Offline measurements use the same records as the NP101 validators. Input observations
//! for planning must already have passed deployment, correctness and tracing checks.
use crate::common::{child, is_measurement_file, Query, Report};
use clap::Args;
use serde_json::{json, Value};
use specferry_inference::metrics::{decode_rate, forecast, output_rate, valid_intervals};
use std::path::Path;

pub(super) fn records(location: &Path) -> Query<Vec<Value>> {
  let mut paths = vec![];
  if location.is_dir() {
    for entry in location.read_dir().map_err(|e| e.to_string())? {
      let name = entry.map_err(|e| e.to_string())?.file_name();
      let name = name.to_string_lossy();
      if is_measurement_file(&name) {
        paths.push(child(location, &name)?);
      }
    }
    if paths.is_empty() {
      return Err("Select a JSON file or directory with measured.*.json".into());
    }
    paths.sort();
  } else if location.is_file() {
    paths.push(location.to_owned());
  } else {
    return Err("Expected a regular JSON file or directory".into());
  }
  let mut records = vec![];
  for path in paths {
    let data = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut value: Value =
      serde_json::from_slice(&data).map_err(|e| format!("{}: {e}", path.display()))?;
    if value["passed"] == false {
      return Err(format!("Failed validation: {}", path.display()));
    }
    let items = match value {
      Value::Array(rows) => rows,
      _ if value.get("generations").is_some() => match value["generations"].take() {
        Value::Array(rows) => rows,
        _ => return Err("Expected an array of generations".into()),
      },
      _ => vec![value],
    };
    for mut item in items {
      if !item.is_object() {
        return Err(format!("Expected a measurement in {}", path.display()));
      }
      if item["passed"] == false
        || item["warmup"] == true
        || item["kind"] == "warmup"
        || item["traced"] == true
        || item["replay"] == true
        || item["profiling"] == true
        || matches!(item["stop_reason"].as_str(), Some("prefix" | "forced"))
      {
        continue;
      }
      if item.get("source").is_none() {
        item["source"] = json!(path.to_string_lossy());
      }
      records.push(item);
    }
  }
  Ok(records)
}

fn seconds(value: &Value) -> Query<f64> {
  value
    .as_f64()
    .filter(|v| v.is_finite() && *v >= 0.)
    .ok_or_else(|| "Expected a finite nonnegative generation duration".into())
}

pub(crate) fn summarize(runs: &[Value]) -> Query<Report> {
  if runs.is_empty() {
    return Err("No measured generations".into());
  }
  let mut prefill = 0.;
  let mut first = 0.;
  let mut wall = 0.;
  let mut decode = 0.;
  let mut post_first_wall = 0.;
  let mut count = 0;
  let mut intervals = 0;
  for run in runs {
    let ids = run["tokens"].as_array().ok_or("Missing tokens")?;
    if !ids.iter().all(Value::is_u64) {
      return Err("Expected unsigned token IDs".into());
    }
    let tokens = ids.len();
    let times = run["token_seconds"]
      .as_array()
      .ok_or("Missing token_seconds")?;
    let p = seconds(&run["prefill_seconds"])?;
    let f = seconds(&run["first_token_seconds"])?;
    let t = seconds(&run["total_seconds"])?;
    let steps = times.iter().map(seconds).collect::<Result<Vec<_>, _>>()?;
    if p > f || !valid_intervals(tokens, f, t, &steps) {
      return Err("Inconsistent generation timings".into());
    }
    prefill += p;
    first += f;
    wall += t;
    decode += steps.iter().sum::<f64>();
    if tokens > 1 {
      post_first_wall += t - f;
    }
    count += tokens;
    intervals += times.len();
  }
  let n = runs.len() as f64;
  let mut report = Report::new(&[]);
  if !wall.is_finite() || !decode.is_finite() {
    return Err("Generation timing overflow".into());
  }
  // A single-token answer contributes to output rate but has no post-first interval.
  report.summary = json!({
    "measured_requests": runs.len(),
    "generated_tokens": count,
    "output_tokens_per_second": output_rate(count,wall),
    "prefill_seconds": prefill / n,
    "ttft_seconds": first / n,
    "decode_intervals": intervals,
    "decode_tokens_per_second": output_rate(intervals,post_first_wall),
    "interval_tokens_per_second": output_rate(intervals,decode),
    "request_seconds": wall / n,
  });
  Ok(report)
}

#[derive(Clone)]
pub(super) struct Observation {
  pub count: usize,
  pub rate: f64,
  pub source: Value,
}

impl Observation {
  pub(super) fn from_row(row: &Value, source: Value) -> Option<Self> {
    let count = usize::try_from(row["output"].as_u64()?).ok()?;
    let rate = decode_rate(count, row["ttft_s"].as_f64()?, row["wall_s"].as_f64()?)?;
    Some(Self {
      count,
      rate,
      source,
    })
  }
}

pub(super) fn estimate_cap(cap: usize, samples: &[Observation]) -> Option<(f64, &Value)> {
  samples
    .iter()
    .filter(|s| (2..cap).contains(&s.count) && s.rate.is_finite() && s.rate > 0.)
    .max_by(|a, b| a.rate.total_cmp(&b.rate))
    .map(|v| (forecast(cap, v.rate), &v.source))
}

#[derive(Args)]
pub struct Budget {
  /// Exact deployment key, including backend, model, precision, capacity and settings.
  #[arg(long)]
  deployment: String,
  /// Estimate one output cap instead of choosing the largest eligible standard cap.
  #[arg(long)]
  cap: Option<usize>,
  /// Optimistic post-first-token time budget, excluding TTFT.
  #[arg(long, default_value_t = 60.)]
  seconds: f64,
  /// Reserve every requested row when checking capacity, including the final prediction.
  #[arg(long, requires = "capacity")]
  prompt_tokens: Option<usize>,
  #[arg(long, requires = "prompt_tokens")]
  capacity: Option<usize>,
}

// Pre-screened archives contain only deployment and timings. Never let an
// explicit provenance, validity or release failure be hidden by this legacy form.
fn usable(row: &Value) -> bool {
  use crate::experiments::provenance;
  let text = |key: &str| row[key].as_str().unwrap_or("");
  let route = provenance::route(
    text("compile_backend"),
    text("execution_backend"),
    &[text("backend"), text("profile"), text("deployment")],
  );
  let declared = [
    "compile_backend",
    "execution_backend",
    "segments",
    "backend",
  ]
  .iter()
  .any(|k| row.get(k).is_some());
  route != "mixed"
    && (!declared || provenance::segments(route, &[row]) == "specferry")
    && !matches!(text("scope"), "replay" | "primed-replay" | "profiling")
    && !matches!(text("status"), "diagnostic" | "invalid" | "unverified")
    && row["released"] != false
    && row["timing_valid"] != false
    && row["passed"] != false
    && row["release"].as_str().is_none_or(|r| r == "verified")
    && row["replay"] != true
    && row["traced"] != true
    && row["profiling"] != true
}

impl Budget {
  pub(super) fn estimate(&self, samples: &[Value]) -> Query<Report> {
    if self.deployment.is_empty() || self.cap.is_some_and(|v| v < 2) {
      return Err("Expected a deployment and an output cap of at least two".into());
    }
    if !self.seconds.is_finite() || self.seconds <= 0. || self.prompt_tokens == Some(0) {
      return Err("Expected positive finite budget and prompt length".into());
    }
    let mut report = Report::new(&["cap", "forecast_seconds", "within_budget", "source"]);
    let caps = self.cap.as_ref().map_or(
      [1024, 512, 256, 128, 64, 16].as_slice(),
      std::slice::from_ref,
    );
    for &cap in caps {
      if let (Some(prompt), Some(capacity)) = (self.prompt_tokens, self.capacity) {
        if prompt.checked_add(cap).is_none_or(|n| n > capacity) {
          if self.cap.is_some() {
            return Err(format!("Request {prompt}+{cap} does not fit C{capacity}"));
          }
          continue;
        }
      }
      let mut observations = Vec::new();
      for sample in samples {
        let key = sample["deployment"]
          .as_str()
          .ok_or("Missing deployment key")?;
        if key != self.deployment || !usable(sample) {
          continue;
        }
        let generated = sample["generated"]
          .as_u64()
          .and_then(|v| usize::try_from(v).ok())
          .or_else(|| sample["tokens"].as_array().map(Vec::len))
          .ok_or("Missing generated count")?;
        if !(2..cap).contains(&generated) {
          continue;
        }
        let first = seconds(
          sample
            .get("first_seconds")
            .unwrap_or(&sample["first_token_seconds"]),
        )?;
        let wall = seconds(&sample["total_seconds"])?;
        let rate = decode_rate(generated, first, wall).ok_or("Invalid generation timing")?;
        observations.push(Observation {
          count: generated,
          rate,
          source: sample["source"].clone(),
        });
      }
      let Some((best, source)) = estimate_cap(cap, &observations) else {
        continue;
      };
      if self.cap.is_some() || best <= self.seconds {
        report.rows.push(json!({
          "cap": cap,
          "forecast_seconds": best,
          "within_budget": best <= self.seconds,
          "source": source,
        }));
        break;
      }
    }
    let selected = report.rows.first().filter(|v| v["within_budget"] == true);
    report.summary = json!({
      "deployment": self.deployment,
      "budget_seconds": self.seconds,
      "selected_cap": selected.map(|v| &v["cap"]),
    });
    Ok(report)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn distinguishes_wall_time_from_recorded_intervals() {
    let mut run = json!({
      "tokens":[1, 2, 3], "prefill_seconds":1., "first_token_seconds":2.,
      "token_seconds":[0.5, 0.5], "total_seconds":4.
    });
    let summary = summarize(std::slice::from_ref(&run)).unwrap().summary;
    assert_eq!(summary["interval_tokens_per_second"], 2.);
    assert_eq!(summary["decode_tokens_per_second"], 1.);
    assert_eq!(summary["output_tokens_per_second"], 0.75);
    run["total_seconds"] = json!(2.9);
    assert!(summarize(&[run]).is_err());
    assert!(summarize(&[]).is_err());
  }

  #[test]
  fn select_only_shorter_matching_samples_and_reserve_the_last_row() {
    let mut budget = Budget {
      deployment: "a".into(),
      seconds: 60.,
      cap: None,
      capacity: None,
      prompt_tokens: None,
    };
    let mut samples = json!([
      {"deployment":"b","generated":2,"first_seconds":0.,"total_seconds":0.001},
      {"deployment":"a","generated":1,"first_seconds":2.,"total_seconds":2.},
      {"deployment":"a","generated":18,"first_seconds":2.,"total_seconds":7.,"source":"short"}
    ]);
    let records = samples.as_array_mut().unwrap();
    let report = budget.estimate(records).unwrap();
    assert_eq!(report.summary["selected_cap"], 256);
    assert_eq!(report.rows[0]["forecast_seconds"], 60.);
    records[2]["total_seconds"] = json!(7.000001);
    assert_eq!(
      budget.estimate(records).unwrap().summary["selected_cap"],
      128
    );
    budget.cap = Some(18);
    budget.prompt_tokens = Some(494);
    budget.capacity = Some(512);
    assert!(budget.estimate(records).unwrap().rows.is_empty());
    budget.prompt_tokens = Some(495);
    assert!(budget.estimate(records).is_err());
  }
}
