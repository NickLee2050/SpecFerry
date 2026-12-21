use super::{read, MARKER};
use crate::common::{child, Query, Report};
use serde_json::json;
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
                report.rows.push(json!({"record":name,"state":state,"time":data["checked_at"],
                    "reason":data.get("reason").unwrap_or(&data["stop_reason"]),"source":root.join(name)}));
            }
            Err(e) => report.errors.push(e),
        }
    }
    if !found {
        return Err("No recognized NP101 health records at this location".into());
    }
    report.summary = json!({"platform":"np101","recovery":if held{"required"}else{"unknown"},"source":root,"live":false});
    Ok(())
}
