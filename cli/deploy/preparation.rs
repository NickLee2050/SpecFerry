//! NP101 SoC preparation does not override SDK identity or runtime safety policy.
use crate::common::Report;
use serde_json::Value;
use specferry_inference::{artifacts, text::np101::Options, Result};
use specferry_supervise::np101::package::MODEL_FAMILY;
use std::{io::Read, path::Path};

pub(super) fn validate(plan: &Value) -> Result<Option<Options>> {
  if plan["schema_version"].as_u64() != Some(2) {
    return Err("unsupported preparation schema_version".into());
  }
  if plan["model_family"] != MODEL_FAMILY {
    return Err(format!("preparation model_family must be {MODEL_FAMILY}").into());
  }
  const PATHS: [&str; 5] = ["binary", "deployment", "package", "request", "sdk"];
  for (key, v) in plan.as_object().ok_or("Expected preparation object")? {
    match key.as_str() {
      "model_family" | "schema_version" | "request_options" => (),
      path if PATHS.contains(&path) => (),
      "linux_memory_mib" if matches!(v.as_u64(), Some(512 | 640 | 768)) => (),
      "linux_memory_reserve_mib" if v.as_u64().is_some_and(|n| (32..=512).contains(&n)) => (),
      _ => return Err(format!("unknown preparation field: {key}").into()),
    }
  }
  for key in PATHS {
    if plan[key]
      .as_str()
      .is_none_or(|s| s.trim().is_empty() || s.contains('\0'))
    {
      return Err(format!("missing or invalid NP101 preparation path: {key}").into());
    }
  }
  plan
    .get("request_options")
    .map(Options::preparation)
    .transpose()
}

pub(super) fn check(path: Option<&Path>) -> Result<Report> {
  let config = match path {
    Some(path) => artifacts::read_json(path)?,
    None => {
      let mut buf = Vec::new();
      std::io::stdin().lock().read_to_end(&mut buf)?;
      artifacts::parse_json(&buf)?
    }
  };
  validate(&config)?;
  let mut out = Report::new(&["model_family", "schema_version", "request_options"]);
  out.rows.push(config);
  Ok(out)
}

#[test]
fn preparation_rejects_ambiguous_options_before_staging() {
  use serde_json::json;
  let plan = json!({"schema_version":2,"model_family":"qwen3_5","package":"graphs","deployment":"w",
    "binary":"program","request":"request","sdk":"sdk"});
  assert!(validate(&plan).unwrap().is_none());
  let mut explicit = plan.clone();
  explicit["request_options"] = json!({});
  assert!(validate(&explicit).unwrap().is_some());
  for (key, value) in [
    ("model_family", json!("opt")),
    ("model_family", json!("unknown")),
    ("model_family", Value::Null),
    ("sdk", Value::Null),
    ("request", json!(" ")),
    ("binary", json!("app\0ignored")),
    ("request_options", Value::Null),
    ("request_options", json!({"delta_batch_tokens":32})),
    ("schema_version", json!(1)),
    ("unsafe_overrides", json!(true)),
    ("linux_memory_mib", json!(4096)),
  ] {
    let mut bad = plan.clone();
    bad[key] = value;
    assert!(validate(&bad).is_err(), "{key}");
  }
  explicit.as_object_mut().unwrap().remove("model_family");
  assert!(validate(&explicit).is_err());
  assert!(artifacts::parse_json(br#"{"o":{"width":8,"width":16}}"#).is_err());
}
