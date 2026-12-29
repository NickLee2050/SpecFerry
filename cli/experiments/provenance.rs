//! Keep backend evidence independent of token equality and recorded timing.
use serde_json::{json, Value};

pub(crate) fn normalize(raw: &str) -> &'static str {
  match raw.trim().to_ascii_lowercase().as_str() {
    "specferry" => "specferry",
    "session" | "llm-session" => "llm-session",
    "hybrid" | "mixed" => "mixed",
    _ => "unknown",
  }
}

pub(crate) fn hybrid(label: &str) -> bool {
  let label = label.to_ascii_lowercase();
  label.contains("hybrid")
    || label.contains("mixed")
    || (label.contains("specferry") && label.contains("session"))
}

/// A recorded label can contradict a known route, but cannot establish purity.
pub(crate) fn route(compile: &str, execute: &str, hints: &[&str]) -> &'static str {
  let (a, b) = (normalize(compile), normalize(execute));
  let mut sf = false;
  let mut session = false;
  for label in [compile, execute].into_iter().chain(hints.iter().copied()) {
    if hybrid(label) {
      return "mixed";
    }
    sf |= normalize(label) == "specferry";
    session |= normalize(label) == "llm-session";
  }
  match (a, b) {
    _ if sf && session => "mixed",
    ("unknown", _) | (_, "unknown") => "unknown",
    _ => a,
  }
}

/// A timed subset cannot prove the purity of an entire request.
pub(crate) fn segments(path: &'static str, records: &[&Value]) -> &'static str {
  let mut labels = vec![path];
  let mut incomplete = false;
  for record in records {
    for field in ["backend", "compile_backend", "execution_backend"] {
      if let Some(label) = record[field].as_str() {
        labels.push(label);
      }
    }
    let Some(value) = record.get("segments") else {
      continue;
    };
    let Some(parts) = value.as_array().filter(|v| !v.is_empty()) else {
      incomplete = true;
      continue;
    };
    for part in parts {
      let route = part.as_str().or_else(|| part["backend"].as_str());
      incomplete |= route.is_none()
        && (!part["compile_backend"].is_string() || !part["execution_backend"].is_string());
      for label in [
        route,
        part["compile_backend"].as_str(),
        part["execution_backend"].as_str(),
      ]
      .into_iter()
      .flatten()
      {
        incomplete |= normalize(label) == "unknown";
        labels.push(label);
      }
    }
  }
  match route(path, path, &labels) {
    "mixed" => "mixed",
    _ if incomplete => "unknown",
    backend => backend,
  }
}

pub(crate) fn scope<'a>(row: &'a Value, fallback: &'a str) -> &'a str {
  let scope = row["scope"].as_str().unwrap_or(fallback);
  if row["depth"].is_u64() && row["events"].is_array() {
    "suffix replay"
  } else if row["fixed_history"] == true || scope == "primed-replay" {
    "primed-replay"
  } else if row["profiling"] == true || row["traced"] == true || row["history_trace"] == "on" {
    "profiling"
  } else if row["replay"] == true {
    "replay"
  } else if scope == "generation"
    && row["conversation"].is_string()
    && row["turn"].as_u64().is_some_and(|n| n > 0)
  {
    "turn"
  } else {
    scope
  }
}

/// Observed errors are distinct from incomplete or diagnostic-only measurements.
pub(crate) fn failed(row: &Value) -> bool {
  row["passed"] == false
    || row["released"] == false
    || row["ids_match"] == false
    || row["state_match"] == false
    || row["answer_valid"] == false
    || matches!(row["status"].as_str(), Some("invalid" | "failed"))
    || matches!(row["quality"].as_str(), Some("invalid" | "failed"))
    || matches!(row["numerics"].as_str(), Some("mismatch" | "failed"))
}

/// Negative evidence overrides a successful process exit or matching output IDs.
pub(crate) fn rejected(row: &Value) -> bool {
  failed(row) || row["timing_valid"] == false || row["status"] == "diagnostic"
}

pub(crate) fn stamp(row: &mut Value, backend: &str, review: bool) {
  let replay = matches!(
    row["scope"].as_str(),
    Some("primed-replay" | "profiling" | "replay" | "suffix replay")
  );
  if replay {
    row["timing_valid"] = json!(false);
    row["post_first_tok_s"] = Value::Null;
    row["output_tok_s"] = Value::Null;
  }
  let eligible = review && !replay && matches!(backend, "specferry" | "llm-session");
  row["qualified"] = json!(eligible && backend == "specferry");
  row["external_reference"] = json!(eligible && backend == "llm-session");
  row["use"] = json!(match backend {
    "specferry" if eligible => "comparison",
    "llm-session" if eligible => "external-reference",
    "mixed" => "diagnostic",
    _ if replay || row["status"] == "diagnostic" || row["scope"] == "diagnostic" => "diagnostic",
    _ => "insufficient-evidence",
  });
}

/// The published table was reviewed separately. Exported or user-supplied TSVs
/// have to carry both route declarations and their own validation and release.
pub(crate) fn ledger(row: &mut Value, published: bool) {
  let label = row["backend"].as_str().unwrap_or_default().to_owned();
  let text = |k: &str| row[k].as_str().unwrap_or_default();
  let step = |key: &str| {
    row[key]
      .as_str()
      .unwrap_or(if published { &label } else { "" })
  };
  let compile = step("compile_backend");
  let execute = step("execution_backend");
  let backend = route(compile, execute, &[&label, text("path"), text("profile")]);
  let backend = segments(backend, &[row]);
  let measured = matches!(text("scope"), "single" | "repeated") && text("timing") == "generation";
  let explicit = ["request_id", "deployment", "path", "placement", "policy"]
    .iter()
    .all(|field| !text(field).trim().is_empty())
    && text("quality") == "passed"
    && text("release") == "verified"
    && text("numerics") == "passed"
    && text("timing_valid") == "true"
    && row["width"].as_u64().is_some_and(|n| n > 0);
  let (compile, execute) = (normalize(compile), normalize(execute));
  row["source_type"] = json!(if published { "published" } else { "ledger" });
  row["reported_backend"] = json!(label);
  row["backend"] = json!(match backend {
    "specferry" => "SpecFerry",
    "llm-session" => "Session",
    _ => backend,
  });
  row["compile_backend"] = json!(compile);
  row["execution_backend"] = json!(execute);
  if published && row["scope"] != "excluded-capacity" {
    row["release"] = json!("verified");
    row["quality"] = json!(if measured { "reviewed" } else { "diagnostic" });
  }
  row["timing_valid"] = json!(measured && (published || row["timing_valid"] == "true"));
  stamp(row, backend, measured && (published || explicit));
}

#[test]
fn replay_and_untimed_segments_override_nominal_labels() {
  assert_eq!(route("specferry", "Session", &[]), "mixed");
  assert_eq!(route("Session", "Session", &["qwen4-hybrid-w8"]), "mixed");
  assert_eq!(route("Session", "Session", &["specferry"]), "mixed");
  assert_eq!(route("", "", &["llm-session", "matched"]), "unknown");
  let hybrid =
    json!({"segments":[{"backend":"llm-session"},{"backend":"SpecFerry","timed":false}]});
  assert_eq!(segments("llm-session", &[&hybrid]), "mixed");
  assert_eq!(
    segments("specferry", &[&json!({"segments":[{}]})]),
    "unknown"
  );
}
