use super::{present, Entry};
use crate::common::{child, Query, Report};
use crate::platform::np101;
use serde_json::{json, Value};
use std::{collections::BTreeMap, fs, path::Path};

pub(super) struct Event {
    pub time: String,
    pub state: String,
    count: String,
    attempt: usize,
}

fn lines(file: &Path, report: &mut Report) -> Query<String> {
    let mut bytes = fs::read(file).map_err(|e| e.to_string())?;
    if !bytes.is_empty() && !bytes.ends_with(b"\n") {
        report
            .warnings
            .push(format!("Ignored unfinished line in {}", file.display()));
        bytes.truncate(bytes.iter().rposition(|c| *c == b'\n').map_or(0, |i| i + 1));
    }
    String::from_utf8(bytes).map_err(|e| e.to_string())
}

pub(super) fn events(dir: &Path, report: &mut Report) -> Query<BTreeMap<String, Event>> {
    let file = child(dir, "evidence/tasks.tsv")?;
    let mut latest = BTreeMap::<String, Event>::new();
    for (n, line) in lines(&file, report)?.lines().enumerate() {
        let parts = line.split('\t').collect::<Vec<_>>();
        let [time, tag, state, count] = parts.as_slice() else {
            report
                .errors
                .push(format!("Invalid event {}:{}", file.display(), n + 1));
            continue;
        };
        let attempt = latest.get(*tag).map_or(0, |e| e.attempt) + usize::from(*state == "running");
        latest.insert(
            tag.to_string(),
            Event {
                time: time.to_string(),
                state: state.to_string(),
                count: count.to_string(),
                attempt,
            },
        );
    }
    Ok(latest)
}

fn samples(dir: &Path, kind: &str, report: &mut Report) -> Query<Vec<Value>> {
    let mut rows = vec![];
    if kind == "samples" {
        let path = child(dir, "evidence/samples.jsonl")?;
        for (i, line) in lines(&path, report)?.lines().enumerate() {
            match serde_json::from_str::<Value>(line) {
                Ok(mut data) if data.is_object() => {
                    data["line"] = json!(i + 1);
                    rows.push(data);
                }
                _ => report
                    .errors
                    .push(format!("Malformed sample {}:{}", path.display(), i + 1)),
            }
        }
    } else if kind == "queue" {
        let path = child(dir, "evidence/summary.tsv")?;
        let mut reader = csv::ReaderBuilder::new()
            .delimiter(b'\t')
            .from_path(&path)
            .map_err(|e| e.to_string())?;
        let header = reader.headers().map_err(|e| e.to_string())?.clone();
        for (i, line) in reader.records().enumerate() {
            let mut row = json!({"line":i+2});
            match line {
                Ok(record) => {
                    for (key, v) in header.iter().zip(&record) {
                        row[key] = json!(v);
                    }
                    rows.push(row);
                }
                Err(e) => report.errors.push(format!("{}: {e}", path.display())),
            }
        }
    }
    Ok(rows)
}

fn released(path: &Path) -> bool {
    !present(path, "halt")
        && ["pass", "released"].iter().all(|f| child(path, f).is_ok())
        && child(path, "status")
            .ok()
            .and_then(|f| fs::read_to_string(f).ok())
            .is_some_and(|v| v.trim() == "0")
}

pub(super) fn details(
    root: &Path,
    entry: &Entry,
    report: &mut Report,
    aliases: &mut usize,
) -> Query<()> {
    let dir = &entry.dir;
    if entry.kind == "np101" {
        let before = report.rows.len();
        let native = dir.join("native-run");
        let source = if child(dir, "native-run/board/native/measured.0.json").is_ok()
            && native.canonicalize().ok().as_ref() == Some(&native)
        {
            &native
        } else {
            dir
        };
        if let Err(err) = np101::generation::load(source, report) {
            let mut health = Report::new(&[]);
            np101::health::status(dir, &mut health).map_err(|_| err)?;
            report.rows.extend(health.rows);
            report.errors.extend(health.errors);
        }
        for row in &mut report.rows[before..] {
            row["id"] = json!(entry.id);
            if row["state"].is_null() {
                row["state"] = row["scope"].clone();
            }
        }
        return Ok(());
    }
    let prior_errors = report.errors.len();
    let prior_warnings = report.warnings.len();
    let mut latest = events(dir, report)?;
    let mut groups = BTreeMap::<String, Vec<Value>>::new();
    for row in samples(dir, entry.kind, report)? {
        let Some(tag) = row["tag"].as_str().filter(|s| {
            !s.is_empty()
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
                && *s != "."
                && *s != ".."
        }) else {
            report
                .errors
                .push(format!("Invalid sample tag in {}", entry.id));
            continue;
        };
        groups.entry(tag.to_string()).or_default().push(row);
    }
    let complete = prior_errors == report.errors.len() && prior_warnings == report.warnings.len();
    let mut external = 0;
    for (tag, rows) in groups {
        let path = dir.join("results").join(&tag);
        let event = latest.remove(&tag);
        // Only trust direct result directories. A linked directory is an alias even
        // if the target is unavailable or outside the selected archive.
        if path.is_symlink() || dir.join("results").is_symlink() {
            *aliases += rows.len();
            let target = path.canonicalize().ok().filter(|p| p.starts_with(root));
            if target.is_none() {
                external += 1;
            }
            continue;
        }
        let verified = complete && released(&path);
        let qualified = verified
            && event.as_ref().is_some_and(|e| {
                e.attempt == 1
                    && e.count.parse::<usize>() == Ok(rows.len())
                    && e.state
                        .split(',')
                        .all(|s| matches!(s, "exact" | "prefix" | "diagnostic" | "observed"))
            });
        for data in rows {
            let mut sample = json!({"id":entry.id,"tag":tag,"source":dir,"released":qualified,
                "attempt":event.as_ref().map(|e|e.attempt),"state":event.as_ref().map(|e|&e.state)});
            if entry.kind == "queue" {
                sample["state"] = data["state"].clone();
                sample["released"] = json!(
                    data["state"] == "released"
                        && verified
                        && event.as_ref().is_none_or(|e| e.state == "done")
                );
            }
            for key in [
                "line",
                "model",
                "backend",
                "precision",
                "capacity",
                "variant",
                "schedule",
                "index",
                "repeat",
                "input",
                "limit",
                "output",
                "ttft_s",
                "wall_s",
                "comparison",
                "stop",
            ] {
                sample[key] = data[key].clone();
            }
            report.rows.push(sample);
        }
    }
    if external > 0 {
        report.warnings.push(format!(
            "{}: {external} external or unresolved references omitted",
            entry.id
        ));
    }
    for (tag, event) in latest {
        report.rows.push(
            json!({"id":entry.id,"tag":tag,"state":event.state,"time":event.time,
            "attempt":event.attempt,"source":dir,"released":false}),
        );
    }
    Ok(())
}
