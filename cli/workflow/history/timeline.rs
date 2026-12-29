//! Controller spans share one monotonic clock. A span is time spent, not proof of acceptance.
use super::{identifier, read};
use crate::common::{Query, Report};
use serde::Deserialize;
use serde_json::json;
use std::{
  collections::{BTreeMap, BTreeSet},
  path::Path,
};

#[derive(Deserialize)]
struct Span<'a> {
  clock: &'a str,
  job: &'a str,
  phase: &'a str,
  start_us: u64,
  end_us: u64,
  load: Option<&'a str>,
}

#[derive(Default)]
struct Phase {
  count: usize,
  work: u64,
  alone: u64,
  first: u64,
}

pub(in crate::workflow) fn read_spans(root: &Path, job: Option<&str>) -> Query<Report> {
  let file = if root.join("evidence").is_dir() {
    "evidence/timeline.jsonl"
  } else {
    "timeline.jsonl"
  };
  summarize(&read(root, file)?, job)
}

fn seconds(us: u64) -> f64 {
  us as f64 / 1e6
}

fn summarize(source: &str, job: Option<&str>) -> Query<Report> {
  let mut events = Vec::new();
  let mut phases = BTreeMap::<&str, Phase>::new();
  let mut loads = BTreeSet::new();
  let mut jobs = BTreeSet::new();
  let mut clock = None;
  for (i, line) in source.lines().enumerate() {
    let s: Span =
      serde_json::from_str(line).map_err(|e| format!("Timeline line {}: {e}", i + 1))?;
    for key in [s.job, s.phase, s.clock].into_iter().chain(s.load) {
      identifier(key)?;
    }
    if clock.replace(s.clock).is_some_and(|value| value != s.clock) {
      return Err("Cannot combine different monotonic clocks".into());
    }
    if s.start_us >= s.end_us {
      return Err(format!("Invalid timeline interval on line {}", i + 1));
    }
    if job.is_some_and(|key| key != s.job) {
      continue;
    }
    jobs.insert(s.job);
    loads.extend(s.load);
    let p = phases.entry(s.phase).or_default();
    if p.count == 0 || p.first > s.start_us {
      p.first = s.start_us;
    }
    p.count += 1;
    p.work = p
      .work
      .checked_add(s.end_us - s.start_us)
      .ok_or("Timeline overflow")?;
    // End events precede start events at the same instant.
    events.push((s.start_us, true, i, s.phase));
    events.push((s.end_us, false, i, s.phase));
  }
  events.sort_unstable();
  let first = events.first().ok_or("No matching timeline spans")?.0;
  let mut last = first;
  let mut active = BTreeMap::<usize, &str>::new();
  let (mut gap, mut overlap) = (0, 0);
  for (time, start, id, phase) in events {
    let elapsed = time - last;
    match active.len() {
      0 => gap += elapsed,
      1 => {
        let (_, key) = active.first_key_value().unwrap();
        phases.get_mut(key).unwrap().alone += elapsed;
      }
      _ => overlap += elapsed,
    }
    if start {
      active.insert(id, phase);
    } else {
      active.remove(&id);
    }
    last = time;
  }
  let wall = last - first;
  let mut report = Report::new(&["phase", "spans", "work_s", "alone_s", "concurrent_s"]);
  report.summary = json!({
    "clock":clock, "jobs":jobs.len(), "recorded_loads":loads.len(),
    "span_s":seconds(wall), "covered_s":seconds(wall-gap),
    "overlap_s":seconds(overlap), "unaccounted_s":seconds(gap)
  });
  let mut rows: Vec<_> = phases.into_iter().collect();
  rows.sort_by_key(|(_, p)| p.first);
  for (phase, p) in rows {
    report.rows.push(json!({
      "phase":phase,"spans":p.count,"work_s":seconds(p.work),
      "alone_s":seconds(p.alone),"concurrent_s":seconds(p.work-p.alone)
    }));
  }
  Ok(report)
}

#[cfg(test)]
mod tests {
  use super::*;

  const LOG: &str = r#"{"clock":"x","job":"b","phase":"run","start_us":6,"end_us":9}
{"clock":"x","job":"a","phase":"audit","start_us":1,"end_us":8,"load":"1"}
{"clock":"x","job":"a","phase":"audit","start_us":5,"end_us":7,"load":"1"}
{"clock":"x","job":"b","phase":"report","start_us":12,"end_us":15}"#;

  #[test]
  fn concurrent_jobs_count_wall_time_once() {
    let r = summarize(LOG, None).unwrap();
    assert_eq!(r.summary["recorded_loads"], 1);
    assert_eq!(r.summary["span_s"], 14e-6);
    assert_eq!(r.summary["covered_s"], 11e-6);
    assert_eq!(r.summary["overlap_s"], 3e-6);
    assert_eq!(r.rows[0]["work_s"], 9e-6);
    assert_eq!(r.rows[0]["alone_s"], 4e-6);
    assert_eq!(summarize(LOG, Some("b")).unwrap().summary["overlap_s"], 0.0);
    assert!(summarize(LOG, Some("c")).is_err());
    assert!(summarize(&LOG.replacen("\"x\"", "\"y\"", 1), None).is_err());
    assert!(summarize(&LOG.replace(":15", ":11"), None).is_err());
  }
}
