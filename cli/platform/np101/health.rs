use super::{read, MARKER};
use crate::common::{child, Query, Report};
use crate::config::Target;
use serde_json::{json, Value};
use std::path::Path;

pub fn status(path: &Path, report: &mut Report) -> Query<()> {
  if path.is_file()
    && ![
      MARKER,
      "incident.json",
      "preflight.json",
      "health.json",
      "result.json",
    ]
    .iter()
    .any(|name| path.ends_with(name))
  {
    return Err("Select an NP101 status file or run directory".into());
  }
  let root = if path.is_dir() {
    path
  } else {
    path.parent().unwrap()
  };
  let mut held = false;
  let mut found = false;
  for name in [
    MARKER,
    "incident.json",
    "preflight.json",
    "health.json",
    "result.json",
    "board/result.json",
  ] {
    match root.join(name).symlink_metadata() {
      Ok(_) => (),
      Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
      Err(e) => return Err(format!("{name}: {e}")),
    }
    found = true;
    if name == MARKER {
      held = true;
    }
    match child(root, name).and_then(|file| read(&file)) {
      Ok(data) => {
        let state = if name == MARKER {
          "recovery-required"
        } else if name == "incident.json" {
          "incident"
        } else if data["passed"] == false
          || data["clean"] == false
          || data["device_recovery_required"] == true
        {
          "failed"
        } else if let Some(status) = data["status"].as_str() {
          status
        } else if data["passed"] == true || data["clean"] == true {
          "passed"
        } else {
          "recorded"
        };
        if data["device_recovery_required"] == true {
          held = true;
        }
        report.rows.push(json!({
          "record": name,
          "state": state,
          "audit": audit(name, &data),
          "time": data["checked_at"],
          "reason": data.get("reason").unwrap_or(&data["stop_reason"]),
          "source": root.join(name)
        }));
      }
      Err(e) => report.errors.push(e),
    }
  }
  if !found {
    return Err("No recognized NP101 health records at this location".into());
  }
  report.summary = json!({
    "platform": "np101",
    "recovery": if held { "required" } else { "unknown" },
    "source": root,
    "live": false
  });
  Ok(())
}

// A consistency check on recorded evidence only. Never authorizes device access.
fn audit(record: &str, data: &Value) -> Value {
  let (target, faults, delay, minimum, complete) = match record {
    "health.json" => {
      let execution = &data["execution"];
      let first = &data["immediate"];
      let last = &data["postflight"];
      let time = |snapshot: &Value| {
        time::OffsetDateTime::parse(
          snapshot["checked_at"].as_str()?,
          &time::format_description::well_known::Rfc3339,
        )
        .ok()
      };
      let delay = time(last)
        .zip(time(first))
        .map(|(a, b)| (a - b).as_seconds_f64());
      let ok = data["passed"] == true
        && execution["returncode"] == 0
        && execution["timeout"] == false
        && execution["process_group_exited"] == true
        && execution["remaining_processes"] == json!([])
        && execution["device_recovery_required"] == false
        && first["owners"] == ""
        && last["owners"] == ""
        && first["boot_id"].as_str().is_some_and(|s| !s.is_empty())
        && first["boot_id"] == last["boot_id"];
      (
        Target::Np101Ep,
        vec![&first["faults"], &last["faults"]],
        delay,
        45.,
        ok,
      )
    }
    "result.json" | "board/result.json" if data.get("clean").is_some() => {
      let ok = data["clean"] == true
        && data["exit"] == 0
        && data["remaining_processes"] == json!([])
        && data["owners_delayed"] == json!([])
        && data["pool_released"] == true
        && data["gfp_released"] == true
        && data["monitor_error"].is_null()
        && data["final_check_error"].is_null();
      (
        Target::Np101Soc,
        vec![
          &data["faults"],
          &data["kernel_faults"],
          &data["delayed_faults"],
        ],
        data["delayed_seconds"].as_f64(),
        10.,
        ok,
      )
    }
    _ => return Value::Null,
  };
  let fault_seen = faults
    .iter()
    .any(|f| f.as_array().is_some_and(|a| !a.is_empty()));
  let consistent = complete
    && delay.is_some_and(|t| t >= minimum)
    && faults
      .iter()
      .all(|f| f.as_array().is_some_and(Vec::is_empty))
    && data["device_recovery_required"] != true
    && data["error"].is_null()
    && data["stop_reason"].is_null();
  json!({"target":target.to_string(),"delayed_seconds":delay,"minimum_seconds":minimum,
    "observed_fault":fault_seen,"release_evidence_consistent":consistent})
}

#[test]
fn release_requires_clean_delayed_records() {
  let mut ep = json!({"passed":true,"execution":{"returncode":0,"timeout":false,
    "process_group_exited":true,"remaining_processes":[],"device_recovery_required":false},
    "immediate":{"checked_at":"2026-01-01T00:00:00Z","boot_id":"a","faults":[],"owners":""},
    "postflight":{"checked_at":"2026-01-01T00:00:45Z","boot_id":"a","faults":[],"owners":""}});
  let mut soc = json!({"clean":true,"exit":0,"remaining_processes":[],"owners_delayed":[],
    "pool_released":true,"gfp_released":true,"faults":[],"kernel_faults":[],"delayed_faults":[],
    "delayed_seconds":10});
  let field = "release_evidence_consistent";
  assert_eq!(audit("health.json", &ep)[field], true);
  assert_eq!(audit("board/result.json", &soc)[field], true);
  ep["postflight"]["faults"] = json!(["Oops"]);
  assert_eq!(audit("health.json", &ep)[field], false);
  soc["delayed_seconds"] = json!(9);
  assert_eq!(audit("result.json", &soc)[field], false);
  assert_eq!(audit("result.json", &json!({"clean":true}))[field], false);
}
