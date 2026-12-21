//! Historical counterfactual for single-request processes with one common output cap.
//! Records are read as data. Never execute an archived command or reuse its device lease.
use crate::common::{child, Query, Report};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;
use time::{format_description::well_known::Rfc3339, OffsetDateTime};

struct Sample {
    contract: Value,
    tag: String,
    input: u64,
    cap: u64,
    output: u64,
    setup: f64,
    rate: f64,
    budget: u64,
    start: i64,
    end: i64,
}

fn read(base: &Path, path: &str) -> Query<String> {
    std::fs::read_to_string(child(base, path)?).map_err(|e| format!("{path}: {e}"))
}

fn load(base: &Path, prefix: &str) -> Query<Vec<Sample>> {
    if prefix.trim().is_empty() {
        return Err("Specify a nonempty series prefix".into());
    }
    let mut records = HashMap::new();
    for line in read(base, "evidence/samples.jsonl")?.lines() {
        let row: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
        let tag = row["tag"].as_str().ok_or("Missing tag")?.to_owned();
        if !tag.starts_with(prefix) {
            continue;
        }
        if !tag
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c))
            || tag == "."
            || tag == ".."
        {
            return Err("Invalid tag".into());
        }
        if records.insert(tag, row).is_some() {
            return Err("Expected one sample per independent launch".into());
        }
    }
    if records.is_empty() {
        return Err("No matching samples".into());
    }
    let mut jobs = Vec::new();
    let mut pending = None;
    let events = read(base, "evidence/tasks.tsv")?;
    if !events.ends_with('\n') {
        return Err("Incomplete event record".into());
    }
    for line in events.lines() {
        let cols: Vec<_> = line.split('\t').collect();
        let [time, tag, state, count] = cols.as_slice() else {
            return Err("Invalid task event".into());
        };
        let Some(row) = records.get(*tag) else {
            continue;
        };
        let ts = OffsetDateTime::parse(time, &Rfc3339)
            .map_err(|e| e.to_string())?
            .unix_timestamp();
        if *state == "running" {
            let seconds = count.parse::<u64>().map_err(|e| e.to_string())?;
            if seconds == 0 || pending.replace((*tag, ts, seconds)).is_some() {
                return Err("Expected serial launches".into());
            }
            continue;
        }
        let Some((name, start, budget)) = pending.take() else {
            return Err(format!("Unexpected event for {tag}"));
        };
        if name != *tag || !matches!(*state, "observed" | "exact") || *count != "1" || ts <= start {
            return Err(format!("Unqualified event for {tag}"));
        }
        let dir = format!("results/{tag}");
        child(base, &format!("{dir}/pass"))?;
        child(base, &format!("{dir}/released"))?;
        if base.join(&dir).join("halt").symlink_metadata().is_ok()
            || read(base, &format!("{dir}/status"))?.trim() != "0"
            || row["valid"] != true
            || row["backend"] != "Session"
        {
            return Err(format!("Unreleased or invalid Session {tag}"));
        }
        let command = read(base, &format!("{dir}/command"))?;
        jobs.push(
            parse(row, command.trim(), start, ts, budget).map_err(|e| format!("{tag}: {e}"))?,
        );
    }
    if pending.is_some()
        || jobs.len() != records.len()
        || jobs.windows(2).any(|w| w[0].end > w[1].start)
    {
        return Err("Incomplete or overlapping series".into());
    }
    Ok(jobs)
}

fn parse(row: &Value, command: &str, start: i64, end: i64, budget: u64) -> Query<Sample> {
    let text = |key: &str| row[key].as_str().ok_or_else(|| format!("Missing {key}"));
    let int = |key: &str| text(key)?.parse::<u64>().map_err(|e| e.to_string());
    let seconds = |key: &str| text(key)?.parse::<f64>().map_err(|e| e.to_string());
    let (input, output, cap, capacity) = (
        int("input")?,
        int("output")?,
        int("limit")?,
        int("capacity")?,
    );
    let (setup, wall, first) = (
        seconds("session_setup_s")?,
        seconds("wall_s")?,
        seconds("ttft_s")?,
    );
    let words: Vec<_> = command.split_whitespace().collect();
    let [runner, "--local-12b", front, tail, package, _ids, limit] = words.as_slice() else {
        return Err("Expected a local two-stage Gemma command".into());
    };
    if !runner.ends_with("specferry_rk1828_gemma_session")
        || front == tail
        || *limit != cap.to_string()
        || input == 0
        || input.checked_add(cap).is_none_or(|n| n > capacity)
        || output == 0
        || output > cap
        || text("prompt_ids")?.split_whitespace().count() as u64 != input
        || text("ids")?.split_whitespace().count() as u64 != output
        || ![setup, first, wall]
            .iter()
            .all(|s| s.is_finite() && *s > 0.0)
        || first > wall
        || (output > 1 && first == wall)
    {
        return Err("Inconsistent command, shape or timing".into());
    }
    let contract = json!([
        runner,
        front,
        tail,
        package,
        text("model")?,
        text("precision")?,
        capacity,
        row["variant"],
        row["schedule"]
    ]);
    let rate = if output > 1 {
        (output - 1) as f64 / (wall - first)
    } else {
        0.0
    };
    Ok(Sample {
        contract,
        tag: text("tag")?.into(),
        input,
        output,
        cap,
        setup,
        rate,
        start,
        end,
        budget,
    })
}

fn estimate(jobs: &[Sample], max_group: usize, ceiling: u64) -> Report {
    let mut report = Report::new(&[
        "tag",
        "input",
        "cap",
        "group",
        "reserved_s",
        "requires",
        "decode_s",
        "decision",
    ]);
    let (mut loads, mut size, mut reserved, mut savings, mut deferred) = (0, 0, 0, 0.0, 0);
    let mut eligible: Vec<&Sample> = vec![];
    for (i, j) in jobs.iter().enumerate() {
        // Older samples in this projected group would not yet have been released.
        let seed = j.cap <= 8;
        let compatible = size > 0
            && size < max_group
            && j.contract == jobs[i - 1].contract
            && j.cap == jobs[i - 1].cap
            && !seed
            && j.budget <= ceiling - reserved;
        let fastest = |end: usize| {
            eligible[..end]
                .iter()
                .copied()
                .filter(|a| a.contract == j.contract && a.output < j.cap && a.rate > 0.0)
                .max_by(|a, b| a.rate.total_cmp(&b.rate))
        };
        let available = fastest(if compatible {
            eligible.len() - size
        } else {
            eligible.len()
        })
        .filter(|a| (j.cap - 1) as f64 / (1.25 * a.rate) <= 60.);
        let best = fastest(eligible.len());
        let depends = if seed { None } else { available.or(best) };
        let forecast = depends.map(|p| (j.cap - 1) as f64 / (1.25 * p.rate));
        let reason = if j.budget > ceiling {
            "over-budget"
        } else if !seed && depends.is_none() {
            "needs-seed"
        } else if forecast.is_some_and(|s| s > 60.) {
            "defer-decode"
        } else {
            "simulate"
        };
        let group = if reason == "simulate" {
            if compatible && available.is_some() {
                savings += j.setup;
            } else {
                loads += 1;
                size = 0;
                reserved = 0;
            }
            size += 1;
            reserved += j.budget;
            eligible.push(j);
            Some(loads)
        } else {
            size = 0;
            deferred += 1;
            None
        };
        report.rows.push(json!({"tag":j.tag,"input":j.input,"cap":j.cap,"output":j.output,"group":group,
            "reserved_s":group.map(|_|reserved),"requires":depends.map(|p|&p.tag),"decode_s":forecast,"decision":reason}));
    }
    let elapsed = (jobs.last().unwrap().end - jobs[0].start) as f64;
    let estimate = (deferred == 0 && savings < elapsed).then_some(elapsed - savings);
    report.summary = json!({"simulation_only":true,"loads":loads,"deferred":deferred,"historical_span_s":elapsed,
        "saved_setup_s":savings,"estimated_span_s":estimate,"ratio":estimate.map(|s|elapsed/s)});
    report
}

pub(super) fn replay(base: &Path, prefix: &str, max_group: usize, budget: u64) -> Query<Report> {
    Ok(estimate(&load(base, prefix)?, max_group, budget))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn request(cap: u64) -> Sample {
        Sample {
            contract: json!("deployment"),
            tag: cap.to_string(),
            input: 64,
            cap,
            output: cap,
            setup: 2.,
            rate: 1.,
            budget: 10,
            start: 0,
            end: 100,
        }
    }
    #[test]
    fn admission_and_splitting() {
        let jobs = [request(6), request(76), request(76), request(77)];
        let plan = estimate(&jobs, 3, 20);
        assert_eq!(plan.rows[1]["decode_s"], 60.);
        assert_eq!(plan.rows[2]["group"], 2);
        assert_eq!(plan.rows[3]["decision"], "defer-decode");
        assert!(plan.summary["ratio"].is_null());
        assert_eq!(estimate(&jobs, 3, 10).rows[2]["group"], 3);
        assert_eq!(estimate(&jobs, 3, 9).summary["loads"], 0);
    }
    #[test]
    fn do_not_borrow_other_seeds() {
        let mut next = request(16);
        next.contract = json!("other");
        assert_eq!(
            estimate(&[request(6), next], 3, 20).rows[1]["decision"],
            "needs-seed"
        );
    }
}
