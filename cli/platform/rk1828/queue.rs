use crate::common::{child, Query, Report};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;
use time::{format_description::well_known::Rfc3339, OffsetDateTime};

#[derive(Default)]
struct Job {
    kind: String,
    time: Option<String>,
    start: Option<i64>,
    seconds: Option<i64>,
    state: String,
    exit: Option<i32>,
}

fn eta(jobs: &BTreeMap<String, Job>, controller: &str, serial: bool) -> Value {
    // Estimate work at the last event, never extrapolate a live clock from old logs.
    if !serial || controller != "started" || jobs.is_empty() {
        return Value::Null;
    }
    let mut samples = vec![];
    let mut pending = 0;
    let kind = &jobs.values().next().unwrap().kind;
    for j in jobs.values() {
        if &j.kind != kind {
            return Value::Null;
        }
        match j.state.as_str() {
            "queued" | "running" => pending += 1,
            "done" if j.seconds.is_some_and(|s| s > 0) => samples.push(j.seconds.unwrap() as f64),
            _ => return Value::Null,
        }
    }
    if samples.len() < 3 || pending == 0 {
        return Value::Null;
    }
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    json!({"remaining_s":(pending as f64*mean).round(),"samples":samples.len(),
        "assumption":"serial, same kind, full duration for running job"})
}

pub fn status(root: &Path, report: &mut Report) -> Query<()> {
    let plan = child(root, "control/jobs")?;
    let mut jobs = BTreeMap::new();
    for (n, line) in std::fs::read_to_string(&plan)
        .map_err(|e| e.to_string())?
        .lines()
        .enumerate()
    {
        let mut fields = line.split_whitespace();
        let Some(key) = fields.next() else { continue };
        if key.starts_with('#') {
            continue;
        }
        let Some(kind) = fields.next() else {
            report
                .errors
                .push(format!("Missing kind on jobs line {}", n + 1));
            continue;
        };
        if !key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
            || key == "queue"
        {
            report
                .errors
                .push(format!("Invalid job key on line {}", n + 1));
            continue;
        }
        if jobs.get(key).is_some_and(|j: &Job| j.kind != kind) {
            report.errors.push(format!("Conflicting kinds for {key}"));
            continue;
        }
        jobs.insert(
            key.to_owned(),
            Job {
                kind: kind.into(),
                state: "queued".into(),
                ..Default::default()
            },
        );
    }
    let events = child(root, "evidence/tasks.tsv")?;
    let bytes = std::fs::read(&events).map_err(|e| e.to_string())?;
    let end = bytes.iter().rposition(|b| *b == b'\n').map_or(0, |i| i + 1);
    if end < bytes.len() {
        report
            .warnings
            .push("Ignored unfinished final event".into());
    }
    let mut controller = "unknown";
    let mut serial = true;
    let mut previous = None;
    let mut last_time = None;
    for (n, raw) in bytes[..end].split_inclusive(|b| *b == b'\n').enumerate() {
        let invalid = || format!("Invalid event at {}:{}", events.display(), n + 1);
        let Ok(line) = std::str::from_utf8(raw) else {
            report.errors.push(invalid());
            continue;
        };
        let fields = line
            .trim_end_matches(['\n', '\r'])
            .split('\t')
            .collect::<Vec<_>>();
        let [when, key, state, code] = fields.as_slice() else {
            report.errors.push(invalid());
            continue;
        };
        let (Ok(time), Ok(code)) = (OffsetDateTime::parse(when, &Rfc3339), code.parse::<i32>())
        else {
            report.errors.push(invalid());
            continue;
        };
        let ts = time.unix_timestamp();
        if previous.is_some_and(|p| p > ts) {
            serial = false;
        }
        previous = Some(ts);
        if *key == "queue" {
            if !matches!(
                *state,
                "started" | "stopped" | "paused" | "drained" | "held"
            ) {
                report.errors.push(invalid());
                continue;
            }
            if controller != "unknown" {
                serial = false;
            }
            controller = state;
        } else {
            if !matches!(
                *state,
                "running"
                    | "done"
                    | "incomplete"
                    | "failed"
                    | "deferred"
                    | "interrupted"
                    | "skipped"
            ) || (*state == "done" && code != 0)
            {
                report.errors.push(invalid());
                continue;
            }
            if *state == "running" && jobs.values().any(|j| j.state == "running") {
                serial = false;
            }
            let Some(job) = jobs.get_mut(*key) else {
                report
                    .errors
                    .push(format!("Unplanned job {key} at line {}", n + 1));
                continue;
            };
            if *state == "running" {
                if job.time.is_some() {
                    serial = false;
                }
                job.start = Some(ts);
            } else {
                job.seconds = job.start.take().map(|start| ts - start);
            }
            job.time = Some(when.to_string());
            job.state = state.to_string();
            job.exit = (*state != "running").then_some(code);
        }
        last_time = Some(*when);
    }
    if root.join("control/halt").exists() {
        controller = "held";
    } else if root.join("control/pause").exists() {
        controller = "pause requested";
    } else if root.join("evidence/drained").is_file() {
        controller = "drained";
    }
    let mut counts = BTreeMap::new();
    for (key, job) in &jobs {
        *counts.entry(&job.state).or_insert(0) += 1;
        report.rows.push(
            json!({"record":key,"kind":job.kind,"time":job.time,"state":job.state,
            "exit":job.exit,"source":events}),
        );
    }
    report
        .rows
        .sort_by(|a, b| b["time"].as_str().cmp(&a["time"].as_str()));
    let estimate = eta(
        &jobs,
        controller,
        serial && report.errors.is_empty() && report.warnings.is_empty(),
    );
    report.summary = json!({"controller":controller,"counts":counts,"last_event":last_time,
        "platform":"rk1828","source":root,"live":false,"eta":estimate});
    Ok(())
}
