//! NP101 SoC preparation does not override SDK identity or runtime safety policy.
use crate::common::Report;
use serde_json::{json, Value};
use specferry_inference::{artifacts, qwen_plan, Result};
use std::{io::Read, path::Path};

pub(super) fn validate(plan: Value) -> Result<Report> {
  if plan["schema_version"].as_u64() != Some(2) {
    return Err("unsupported preparation schema_version".into());
  }
  for (key, v) in plan.as_object().ok_or("Expected preparation object")? {
    match key.as_str() {
      "model_family" | "schema_version" | "request_options" => (),
      "linux_memory_mib" if matches!(v.as_u64(), Some(512 | 640 | 768)) => (),
      "linux_memory_reserve_mib" if v.as_u64().is_some_and(|n| (32..=512).contains(&n)) => (),
      "binary" | "deployment" | "package" | "request" | "sdk" => {
        if v
          .as_str()
          .is_none_or(|s| s.trim().is_empty() || s.contains('\0'))
        {
          return Err(format!("invalid preparation path: {key}").into());
        }
      }
      _ => return Err(format!("unknown preparation field: {key}").into()),
    }
  }
  for key in ["binary", "deployment", "package", "request", "sdk"] {
    if !plan.get(key).is_some_and(Value::is_string) {
      return Err(format!("Missing NP101 preparation path: {key}").into());
    }
  }
  let empty = json!({});
  let opts = plan.get("request_options").unwrap_or(&empty);
  match plan["model_family"].as_str() {
    Some("qwen3_5") => {
      qwen_plan::Options::preparation(opts)?;
    }
    Some("opt") if opts == &empty => (),
    Some("opt") => return Err("OPT execution options come from the validated request".into()),
    _ => return Err("preparation model_family must be opt or qwen3_5".into()),
  }
  let mut out = Report::new(&["model_family", "schema_version", "request_options"]);
  out.rows.push(plan);
  Ok(out)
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
  validate(config)
}

#[test]
fn preparation_rejects_ambiguous_options_before_staging() {
  let plan = json!({"schema_version":2,"model_family":"opt","package":"graphs","deployment":"w",
    "binary":"program","request":"request","sdk":"sdk"});
  assert!(validate(plan.clone()).is_ok());
  let mut qwen = plan.clone();
  qwen["model_family"] = json!("qwen3_5");
  assert!(validate(qwen.clone()).is_ok());
  for (key, value) in [
    ("sdk", Value::Null),
    ("request_options", json!({"delta_batch_tokens":32})),
    ("schema_version", json!(1)),
    ("unsafe_overrides", json!(true)),
    ("linux_memory_mib", json!(4096)),
  ] {
    let mut bad = qwen.clone();
    bad[key] = value;
    assert!(validate(bad).is_err(), "{key}");
  }
  let mut opt = plan;
  opt["request_options"] = json!({"ffn_batch_tokens":1});
  assert!(validate(opt).is_err());
  assert!(artifacts::parse_json(br#"{"o":{"width":8,"width":16}}"#).is_err());
}
