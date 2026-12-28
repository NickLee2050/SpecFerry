//! Synchronous module timers are nested. Never add a sub-timer to its enclosing wall time.
use super::super::finite;
use super::{BTreeMap, Query, Report};
use serde_json::json;

const MODULES: [&str; 3] = ["attention", "delta", "head"];

fn append(fields: &BTreeMap<&str, &str>, out: &mut Report) -> Query<()> {
  let get = |k: &str| fields.get(k).copied().ok_or_else(|| format!("Missing {k}"));
  let count = |k: &str| get(k)?.parse::<u64>().map_err(|_| format!("Invalid {k}"));
  let request = count("request")?;
  let input = count("input_tokens")?;
  let new = count("new_prefill_tokens")?;
  let steps = count("decode_rows")?;
  let first = fields
    .keys()
    .any(|k| k.starts_with("history_first_decode_"));
  let decode = fields.keys().any(|k| k.starts_with("history_decode_"));
  if request == 0
    || new == 0
    || new > input
    || decode != (steps > 0)
    || (first && !decode)
    || (fields.contains_key("reused_tokens") && count("reused_tokens")? != input - new)
    || count("output_tokens")?.checked_sub(1) != Some(steps)
  {
    return Err(format!("Inconsistent history trace for request {request}"));
  }
  let mut phases = vec![
    ("prefill_total", "prefill", 1),
    ("decode_mean", "decode", steps),
  ];
  if first {
    phases.push(("first_decode", "first_decode", 1));
    phases.push(("later_decode_mean", "decode", steps - 1));
  }
  for (label, phase, divisor) in phases {
    if divisor == 0 {
      continue;
    }
    let metric = |field: &str| -> Query<f64> {
      let value = |p: &str| {
        let key = format!("history_{p}_{field}");
        if field.ends_with("_calls") {
          count(&key).map(|v| v as f64)
        } else {
          finite(get(&key)?)
        }
      };
      let mut total = value(phase)?;
      if phase == "first_decode" {
        let all = value("decode")?;
        if total > all || (steps == 1 && total != all) {
          return Err(format!("First step inconsistent with Decode for {field}"));
        }
      } else if label == "later_decode_mean" {
        total -= value("first_decode")?;
      }
      let factor = if field.ends_with("_s") { 1000.0 } else { 1.0 };
      let mean = total * factor / divisor as f64;
      if !mean.is_finite() || mean < 0.0 {
        return Err(format!("Invalid {phase} metric {field}"));
      }
      Ok(mean)
    };
    let inputs = metric("embedding_rope_s")?;
    let mut row = json!({
      "request":request,"input":input,"new_prefill_tokens":new,"phase":label,
      "steps":divisor,"use":"diagnostic","embedding_rope_ms":inputs,
      "mask_ms":metric("attention_mask_s")?,"recurrence_ms":metric("delta_state_s")?
    });
    for key in ["wall_s", "graph_s", "read_s", "write_s", "graph_calls"] {
      let timers = MODULES
        .iter()
        .map(|module| metric(&format!("{module}_{key}")))
        .collect::<Query<Vec<_>>>()?;
      if key == "wall_s" {
        row["measured_ms"] = json!(inputs + timers.iter().sum::<f64>());
      }
      row[key.replace("_s", "_ms")] = json!(timers);
    }
    if ["projection_graph_s", "output_ffn_graph_s"]
      .iter()
      .any(|field| fields.contains_key(format!("history_{phase}_{field}").as_str()))
    {
      let projection = metric("projection_graph_s")?;
      let output = metric("output_ffn_graph_s")?;
      // Each input is rounded to 10 ns, and later steps subtract two snapshots.
      if (projection + output - metric("delta_graph_s")?).abs() > 0.00004 {
        return Err(format!("Inconsistent Delta graph breakdown for {phase}"));
      }
      row["projection_graph_ms"] = json!(projection);
      row["output_ffn_graph_ms"] = json!(output);
    }
    out.rows.push(row);
  }
  Ok(())
}

pub(super) fn parse(text: &str) -> Query<Report> {
  let mut out = Report::new(&[
    "request",
    "input",
    "new_prefill_tokens",
    "phase",
    "steps",
    "measured_ms",
    "wall_ms",
    "graph_ms",
    "read_ms",
    "write_ms",
    "recurrence_ms",
    "projection_graph_ms",
    "output_ffn_graph_ms",
    "mask_ms",
    "embedding_rope_ms",
  ]);
  out.summary = json!({"scope":"qwen_history_trace","modules":MODULES,"use":"diagnostic"});
  let mut fields = BTreeMap::new();
  for line in text.lines().chain(std::iter::once("request=")) {
    if line.starts_with("request=") {
      if fields.get("history_trace") == Some(&"on") {
        append(&fields, &mut out)?;
      }
      fields.clear();
    }
    for (key, value) in line.split_whitespace().filter_map(|s| s.split_once('=')) {
      if (key.starts_with("history_")
        || matches!(
          key,
          "request" | "input_tokens" | "new_prefill_tokens" | "decode_rows" | "reused_tokens"
        )
        || key == "output_tokens" && line.starts_with("repeat="))
        && fields.insert(key, value).is_some()
      {
        return Err(format!("Duplicate history field {key}"));
      }
    }
  }
  Ok(out)
}

#[cfg(test)]
mod tests {
  use super::*;
  use std::fmt::Write;

  fn phase(log: &mut String, name: &str, seconds: f64, calls: u64) {
    for field in ["embedding_rope_s", "attention_mask_s", "delta_state_s"] {
      writeln!(log, "history_{name}_{field}={seconds}").unwrap();
    }
    for module in MODULES {
      for field in ["wall_s", "graph_s", "read_s", "write_s"] {
        writeln!(log, "history_{name}_{module}_{field}={seconds}").unwrap();
      }
      writeln!(log, "history_{name}_{module}_graph_calls={calls}").unwrap();
    }
  }

  #[test]
  fn first_step_is_optional_and_already_included_in_decode() {
    let mut log = String::from(
      "request=1 history_trace=off\nrequest=2 input_tokens=16 new_prefill_tokens=8 \
       decode_rows=3 history_trace=on\n",
    );
    phase(&mut log, "prefill", 1.0, 1);
    phase(&mut log, "decode", 0.75, 3);
    let finished = |record: &str| parse(&format!("{record}repeat=1 output_tokens=4\n"));
    assert!(parse(&log).is_err());
    assert!(parse(&format!("{log}output_tokens=4\n")).is_err());
    assert!(parse(&format!("{log}repeat=1 output_tokens=3\n")).is_err());
    let old = finished(&log).unwrap();
    assert_eq!(old.rows.len(), 2);
    assert_eq!(old.rows[0]["measured_ms"], 4000.0);
    assert_eq!(old.rows[1]["recurrence_ms"], 250.0);
    phase(&mut log, "first_decode", 0.5, 1);
    let new = finished(&log).unwrap();
    assert_eq!(new.rows[2]["wall_ms"], json!([500.0, 500.0, 500.0]));
    assert_eq!(new.rows[3]["recurrence_ms"], 125.0);
    assert!(new.rows[3].get("projection_graph_ms").is_none());
    log.push_str("history_decode_projection_graph_s=0.25 history_decode_output_ffn_graph_s=0.5\n");
    assert!(finished(&log).is_err());
    log.push_str(
      "history_first_decode_projection_graph_s=0.125 \
       history_first_decode_output_ffn_graph_s=0.375\n",
    );
    let split = finished(&log).unwrap();
    assert_eq!(split.rows[3]["projection_graph_ms"], 62.5);
    assert_eq!(split.rows[3]["output_ffn_graph_ms"], 62.5);
    assert!(finished(&log.replace("projection_graph_s=0.25", "projection_graph_s=0.26")).is_err());
    assert!(finished(&log.replace("0.5", "0.875")).is_err());
    assert!(finished(&log.replace("first_decode_delta_state_s", "bad")).is_err());
  }
}
