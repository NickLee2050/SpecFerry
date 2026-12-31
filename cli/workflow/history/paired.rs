//! Compare only independently reviewed, released requests. Tags join records,
//! but a tag or a matching token count never proves the requests were identical.
use super::{provenance, Query, Report};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn reject(a: &Value, b: &Value, vary: &[String]) -> Option<String> {
  for row in [a, b] {
    if row["backend"] == "mixed" {
      return Some("mixed path".into());
    }
    if !matches!(row["backend"].as_str(), Some("specferry" | "llm-session")) {
      return Some("unknown execution or compilation path".into());
    }
    if !matches!(row["scope"].as_str(), Some("generation" | "turn"))
      || row["status"] != "measured"
      || row["timing_valid"] != true
      || provenance::rejected(row)
    {
      return Some("diagnostic or incomplete timing".into());
    }
    if row["release"] != "verified" || row["source_type"] != "supervised" {
      return Some("unverified release".into());
    }
    if row["quality"] != "passed" || row["numerics"] != "passed" {
      return Some("quality or numerics not passed".into());
    }
    let ids = row["input_ids"].as_array();
    if !ids.is_some_and(|ids| {
      !ids.is_empty()
        && row["input"] == ids.len()
        && ids
          .iter()
          .all(|v| v.as_u64().is_some_and(|n| n <= u32::MAX as u64))
    }) {
      return Some("missing or invalid input IDs".into());
    }
    if row["reused_tokens"]
      .as_u64()
      .zip(row["input"].as_u64())
      .is_none_or(|(reused, input)| reused > input)
    {
      return Some("invalid reused token count".into());
    }
    if row["scope"] == "turn" && row["state_match"] != true {
      return Some("unverified history".into());
    }
  }
  for key in [
    "model",
    "weights",
    "decoder",
    "input_ids",
    "history_mode",
    "reused_tokens",
    "cap",
    "policy",
    "capacity",
    "placement",
    "history_trace",
    "scope",
    "stop",
    "output",
    "width",
    "schedule",
  ] {
    for v in [&a[key], &b[key]] {
      let valid = match key {
        "input_ids" | "reused_tokens" => true, // Checked against the input length above.
        "cap" | "capacity" | "output" | "width" => v.as_u64().is_some_and(|n| n > 0),
        _ => {
          v.as_str()
            .is_some_and(|s| !matches!(s.trim(), "" | "unknown"))
            || v.as_array().is_some_and(|items| !items.is_empty())
        }
      };
      if !valid {
        return Some(format!("missing {key}"));
      }
    }
    if !vary.iter().any(|s| s == key) && a[key] != b[key] {
      return Some(format!("different {key}"));
    }
  }
  if a["history_trace"] != "off" || a["result"]["ids"] != b["result"]["ids"] {
    return Some("traced or different output IDs".into());
  }
  None
}

fn measurements(row: &Value) -> Value {
  let steady = (|| {
    let remaining = row["output"].as_u64()?.checked_sub(2)?;
    let second = row["second_token_wait_s"].as_f64()?;
    let duration = row["wall_s"].as_f64()? - row["ttft_s"].as_f64()? - second;
    (remaining > 0 && second > 0. && duration > 0.).then(|| remaining as f64 / duration)
  })();
  json!({"queue":row["queue"],"job":row["job"],"attempt":row["attempt"],
    "model":row["model"],"backend":row["backend"],"status":row["status"],"release":row["release"],
    "quality":row["quality"],"numerics":row["numerics"],"input":row["input"],
    "output":row["output"],"stop":row["stop"],"ttft_s":row["ttft_s"],
    "width":row["width"],"schedule":row["schedule"],"second_s":row["second_token_wait_s"],
    "steady_tok_s":steady,"wall_s":row["wall_s"],"post_first_tok_s":row["post_first_tok_s"]})
}

pub(in crate::workflow) fn compare_queues(
  mut report: Report,
  queues: &[String],
  vary: &[String],
) -> Query<Report> {
  if queues.len() != 2 || report.summary["runs"] != 2 {
    return Err("Select two distinct observed runs".into());
  }
  let mut groups = BTreeMap::<_, [Vec<Value>; 2]>::new();
  for row in report.rows.drain(..) {
    let label = |key: &str| row[key].as_str().unwrap_or_default().to_string();
    let tag = row["tag"]
      .as_str()
      .or(row["job"].as_str())
      .unwrap_or_default()
      .to_string();
    // Grouped runs may execute the same named request at another slot.
    let index = if row["tag"].is_string() {
      None
    } else {
      row["index"].as_u64()
    };
    let key = (tag, label("conversation"), row["turn"].as_u64(), index);
    let side = usize::from(row["queue"] == queues[1]);
    groups.entry(key).or_default()[side].push(row);
  }
  let mut out = Report::new(&[
    "tag",
    "turn",
    "input",
    "output",
    "use",
    "base_ttft_s",
    "new_ttft_s",
    "base_second_s",
    "new_second_s",
    "base_steady_tok_s",
    "new_steady_tok_s",
    "base_wall_s",
    "new_wall_s",
    "reason",
  ]);
  let mut totals = [[0.; 2]; 2];
  let mut matched = 0;
  for ((tag, conversation, turn, index), [left, right]) in groups {
    let reason = match (&left[..], &right[..]) {
      ([], _) | (_, []) => Some("unpaired request".to_owned()),
      ([a], [b]) => reject(a, b, vary).or_else(|| {
        (!report.errors.is_empty() || report.summary["incomplete_run"] == true)
          .then(|| "incomplete run or evidence errors".into())
      }),
      _ => Some("ambiguous request".into()),
    };
    let a = left.first().unwrap_or(&Value::Null);
    let b = right.first().unwrap_or(&Value::Null);
    let usage = if reason.is_some() {
      "excluded"
    } else if a["backend"] != "specferry" || b["backend"] != "specferry" {
      "external-reference"
    } else {
      matched += 1;
      for (total, v) in totals.iter_mut().zip([a, b]) {
        total[0] += v["ttft_s"].as_f64().unwrap();
        total[1] += v["wall_s"].as_f64().unwrap();
      }
      "comparison"
    };
    let sample = if a.is_null() { b } else { a };
    let mut row = json!({"tag":tag,"conversation":conversation,"turn":turn,"index":index,
      "input":sample["input"],"output":sample["output"],"use":usage,"reason":reason,
      "baseline":left.iter().map(measurements).collect::<Vec<_>>(),
      "candidate":right.iter().map(measurements).collect::<Vec<_>>()});
    for (prefix, k) in [("base", "baseline"), ("new", "candidate")] {
      if row[k].as_array().unwrap().len() == 1 {
        for metric in ["ttft_s", "second_s", "steady_tok_s", "wall_s"] {
          row[format!("{prefix}_{metric}")] = row[k][0][metric].clone();
        }
      }
    }
    out.rows.push(row);
  }
  out.errors = report.errors;
  out.warnings = report.warnings;
  if out.rows.is_empty() {
    out
      .warnings
      .push("No matching measurements in the selected queues".into());
  }
  out.summary = json!({"baseline":queues[0],"candidate":queues[1],"vary":vary,"comparisons":matched,
    "ttft_x":(matched>0).then(||totals[0][0]/totals[1][0]),
    "wall_x":(matched>0).then(||totals[0][1]/totals[1][1])});
  Ok(out)
}

#[test]
fn compare_only_reviewed_matches_and_sum_durations_first() {
  let mut report = Report::new(&[]);
  report.summary = json!({"runs":2});
  for (i, (base, new)) in [
    (2., 1.),
    (3., 3.),
    (3., 2.),
    (1., 1.),
    (3., 2.),
    (2., 1.),
    (2., 1.),
  ]
  .into_iter()
  .enumerate()
  {
    for (queue, ttft) in [("old", base), ("new", new)] {
      let mut row = json!({"queue":queue,"backend":"specferry","scope":"turn",
        "tag":format!("turn{i}"),"status":"measured","timing_valid":true,"release":"verified",
        "source_type":"supervised","quality":"passed","numerics":"passed","state_match":true,
        "input_ids":[1,2],"input":2,"output":3,"stop":"eos","cap":4,"model":"test",
        "weights":"w","decoder":"w4a16","history_mode":"reset","reused_tokens":0,
        "policy":"greedy","capacity":128,"placement":"p","history_trace":"off",
        "width":if queue=="old" {128} else {64},"schedule":"serial","result":{"ids":[3,4,5]},
        "ttft_s":ttft,"wall_s":ttft+2.,"second_token_wait_s":1.});
      match (queue, i) {
        ("old", 2) => row["backend"] = json!("mixed"),
        ("new", 3) => row["input_ids"][1] = json!(33),
        ("old", 4) => row["backend"] = json!("llm-session"),
        ("new", 5) => row["width"] = json!("n/a"),
        (_, 6) => row["reused_tokens"] = json!(3),
        _ => {}
      }
      report.rows.push(row);
    }
  }
  let out = compare_queues(report, &["old".into(), "new".into()], &["width".into()]).unwrap();
  assert_eq!(out.summary["comparisons"], 2);
  assert_eq!(out.summary["ttft_x"], 1.25);
  assert_eq!(out.rows[0]["base_steady_tok_s"], 1.);
  assert_eq!(out.rows[2]["reason"], "mixed path");
  assert_eq!(out.rows[3]["reason"], "different input_ids");
  assert_eq!(out.rows[4]["use"], "external-reference");
  assert_eq!(out.rows[5]["reason"], "missing width");
  assert_eq!(out.rows[6]["reason"], "invalid reused token count");
}
