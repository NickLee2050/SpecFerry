//! Match controller comparisons to their declared dialogue slots and actual answers.
use crate::workflow::history::read;
use serde_json::Value;
use std::path::Path;

#[path = "dialogue/sequence.rs"]
mod sequence;

fn lines(root: &Path, name: &str) -> Option<Vec<Value>> {
  read(root, name)
    .ok()?
    .lines()
    .map(|s| serde_json::from_str(s).ok())
    .collect()
}

fn clean(row: &Value) -> bool {
  row.is_object()
    && [
      "accepted",
      "matched",
      "guard_released",
      "identical_prediction",
    ]
    .iter()
    .all(|&k| row.get(k).is_none_or(|v| v == true))
    && row
      .get("unequal_files")
      .is_none_or(|v| v.as_array().is_some_and(Vec::is_empty))
    && ["skipped", "invalid"]
      .iter()
      .all(|&k| row[k].is_null() || row[k] == "" || row[k] == false)
}

fn equal(fields: &Value) -> bool {
  fields.as_object().is_some_and(|map| {
    ["ids", "input_ids", "stop", "cap"]
      .iter()
      .all(|&k| fields[k] == true)
      && map.values().all(|v| v == true)
  })
}

fn measured(row: &Value, answer: &Value) -> bool {
  clean(row)
    && row["wall_s"].as_f64() >= row["ttft_s"].as_f64()
    && answer["wall_s"].as_f64() >= answer["ttft_s"].as_f64()
    && row["cap"] == answer["cap"]
    && row["output"].as_u64().is_some_and(|n| {
      n > 0
        && n <= row["cap"].as_u64().unwrap_or(0)
        && answer["ids"]
          .as_array()
          .is_some_and(|ids| ids.len() as u64 == n)
    })
    && answer["input_ids"]
      .as_array()
      .is_some_and(|ids| !ids.is_empty() && row["input"] == ids.len())
    && row["first_id"].is_u64()
    && row["first_id"] == answer["ids"][0]
    && row["stop"].as_str().is_some_and(|s| !s.is_empty())
    && row["stop"] == answer["stop"]
    && ["ttft_s", "wall_s"].iter().all(|&k| {
      // The compact slot report rounds both durations to microseconds.
      row[k]
        .as_f64()
        .zip(answer[k].as_f64())
        .is_some_and(|(a, b)| a > 0. && b > 0. && (a - b).abs() <= 0.000000501)
    })
}

fn same_slot(q: &Value, a: &Value, index: usize) -> bool {
  clean(q)
    && clean(a)
    && q["slot"] == index + 1
    && q["tag"].as_str().is_some_and(|s| !s.is_empty())
    && ["slot", "tag", "cap"].iter().all(|&k| q[k] == a[k])
}

fn slots(root: &Path, job: &str, report: &Value, grouped: bool) -> Option<usize> {
  let requests = lines(root, &format!("evidence/{job}/requests.jsonl"))?;
  let answers = lines(root, &format!("evidence/{job}/answers.jsonl"))?;
  let n = requests.len();
  let batch = report.get("batch").is_some();
  if !clean(report)
    || n == 0
    || n != answers.len()
    || (if batch {
      grouped || report["batch"] != job || report["slots"] != n || report["matched"] != true
    } else {
      report["accepted"] != true
    })
  {
    return None;
  }
  let mut rows = report["rows"].as_array()?.iter();
  for (i, (q, a)) in requests.iter().zip(&answers).enumerate() {
    if !same_slot(q, a, i) {
      return None;
    }
    // A first turn can also serve as the frozen reference for the same slot.
    let frozen = batch && q["also_frozen"] == true;
    for copy in 0..=usize::from(frozen) {
      let row = rows.next()?;
      if !clean(row) || row["slot"] != q["slot"] {
        return None;
      }
      if batch {
        let sample = if copy == 0 {
          q["sample"].as_str()?
        } else {
          "frozen"
        };
        if row["task"] != q["task"].as_str()?
          || row["turn"] != q["turn"].as_u64()?
          || row["sample"] != sample
          || row["accepted"] != true
          || !equal(&row["identical"])
          || !measured(&row["candidate"], a)
        {
          return None;
        }
      } else if row["tag"] != q["tag"]
        || !measured(row, a)
        || row["guard_released"] != true
        || (if grouped {
          row["ids"] != a["ids"] || row["input_ids"] != a["input_ids"]
        } else {
          row["accepted"] != true || q["ids"] != a["input_ids"]
        })
      {
        return None;
      }
    }
  }
  rows.next().is_none().then_some(n)
}

fn group(root: &Path, name: &str, plan: &str, report: &Value) -> Option<()> {
  let prefix = format!("{name}-");
  let jobs: Vec<_> = plan.lines().filter(|s| s.starts_with(&prefix)).collect();
  let runs = report["runs"].as_array()?;
  if jobs.len() < 2 || runs.len() != jobs.len() || !clean(report) || report["accepted"] != true {
    return None;
  }
  let mut comparisons = report["comparison"].as_array()?.iter();
  let n = runs[0]["rows"].as_array()?.len();
  for (i, (job, run)) in jobs.into_iter().zip(runs).enumerate() {
    crate::workflow::identifier(job).ok()?;
    if root.join(format!("evidence/{job}.invalid")).is_file() {
      return None;
    }
    if run["strategy"] != job || slots(root, job, run, true)? != n {
      return None;
    }
    if i != 0 {
      for slot in 1..=n {
        let row = comparisons.next()?;
        let reference = &runs[0]["rows"][slot - 1];
        let candidate = &run["rows"][slot - 1];
        if row["candidate"] != job
          || row["slot"] != slot
          || !equal(&row["equal"])
          || ["tag", "cap", "input_ids", "ids", "stop"]
            .iter()
            .any(|&k| reference[k] != candidate[k])
        {
          return None;
        }
      }
    }
  }
  comparisons.next().is_none().then_some(())
}

fn comparison(root: &Path, name: &str) -> Option<Value> {
  let raw = read(root, &format!("evidence/{name}-comparison.json")).ok()?;
  serde_json::from_str(&raw).ok()
}

fn finalized(root: &Path, group: &str, mut interim: Value) -> Option<Value> {
  for file in ["finished", "released"] {
    if read(root, &format!("evidence/{file}"))
      .ok()?
      .trim()
      .is_empty()
    {
      return None;
    }
  }
  if !interim["final"].as_bool()? {
    // The controller must preserve the interim report and separately confirm its contents.
    interim["final"] = Value::Bool(true);
    if interim != comparison(root, &format!("{group}-final"))? {
      return None;
    }
  }
  Some(interim)
}

fn pipeline_flags(root: &Path, job: &str) -> Option<Vec<String>> {
  let command = read(root, &format!("evidence/{job}/command.json")).ok()?;
  let args: Vec<String> = serde_json::from_str(&command).ok()?;
  let mut ranges = args
    .iter()
    .enumerate()
    .filter(|(_, arg)| matches!(arg.as_str(), "--pipeline" | "--request-channel"));
  let (begin, first) = ranges.next()?;
  let (end, last) = ranges.next()?;
  if first != "--pipeline" || last != "--request-channel" || ranges.next().is_some() {
    return None;
  }
  if args[..begin].iter().chain(&args[end + 1..]).any(|s| {
    matches!(
      s.as_str(),
      "--all64" | "--adaptive-widths" | "--reset-policies"
    )
  }) {
    return None;
  }
  Some(args[begin + 1..end].to_vec())
}

fn history_matches(query: &Value, answer: &Value, reused: u64) -> bool {
  query["history"] == answer["history"]
    && query["history"] == if reused == 0 { "reset" } else { "retain" }
}

// A checkpoint comparison embeds both per-job reports. Its rows use tags, not slot numbers.
fn checkpoint_answers(root: &Path, job: &str, report: &Value) -> Option<Vec<Value>> {
  let requests = lines(root, &format!("evidence/{job}/requests.jsonl"))?;
  let answers = lines(root, &format!("evidence/{job}/answers.jsonl"))?;
  let rows = report["rows"].as_array()?;
  let policy = report.get("flags").is_some();
  if !clean(report)
    || report["accepted"] != true
    || (if policy {
      report["batch"] != job || report["answer_check"] != true
    } else {
      report["reused_checkpoint"] != true
    })
    || rows.len() != requests.len()
    || rows.len() != answers.len()
  {
    return None;
  }
  let mut tags = std::collections::HashSet::new();
  let mut reused = false;
  for (i, ((q, a), r)) in requests.iter().zip(&answers).zip(rows).enumerate() {
    let history = r["reused"].as_u64()?;
    if !same_slot(q, a, i)
      || !tags.insert(q["tag"].as_str()?)
      || q["tag"] != r["tag"]
      || q["ids"] != a["input_ids"]
      || !history_matches(q, a, history)
      || !measured(r, a)
      || r[if policy { "valid" } else { "correct" }] != true
      || r["answer"].as_str()? != a["answer"]
      || a["same_input"] != true
      || a["same_output"] != true
      || r["reused"] != a["reused_tokens"]
      || r["new"] != a["new_prefill_tokens"]
      || history.checked_add(r["new"].as_u64()?)? != r["input"]
      || !r["checkpoint_rows"].is_u64()
      || r["status"].as_str()?.is_empty()
      || (policy && r["status"] != if history == 0 { "reset" } else { "checkpoint" })
    {
      return None;
    }
    reused |= history > 0;
  }
  if policy {
    let flags = pipeline_flags(root, job)?;
    let orders = flags
      .iter()
      .filter(|s| matches!(s.as_str(), "--all64" | "--adaptive-widths"));
    if orders.count() != 1
      || flags.iter().any(|s| s == "--reset-policies")
      || report["flags"] != serde_json::to_value(&flags).ok()?
    {
      return None;
    }
    return reused.then_some(answers);
  }
  for (total, field) in [("sum_wall_s", "wall_s"), ("sum_ttft_s", "ttft_s")] {
    let sum: f64 = rows.iter().filter_map(|r| r[field].as_f64()).sum();
    if (report[total].as_f64()? - sum).abs() > 0.000000501 {
      return None;
    }
  }
  reused.then_some(answers)
}

fn checkpoint_pair(root: &Path, key: &str, plan: &str, report: &Value) -> Option<()> {
  let prefix = key.rsplit_once('-')?.0;
  let policy = report.get("flags").is_some();
  let pair = if policy {
    let group = format!("{prefix}-policy");
    finalized(root, &group, comparison(root, &group)?)?
  } else {
    comparison(root, prefix)?
  };
  let left = &pair["baseline"];
  let right = &pair["candidate"];
  let field = if policy { "batch" } else { "tag" };
  let jobs = [left[field].as_str()?, right[field].as_str()?];
  if !clean(&pair) || pair["accepted"] != true || jobs[0] == jobs[1] || !jobs.contains(&key) {
    return None;
  }
  for (job, embedded) in jobs.into_iter().zip([left, right]) {
    if embedded.get("flags").is_some() != policy
      || job.rsplit_once('-')?.0 != prefix
      || !plan.lines().any(|s| s == job)
      || root.join(format!("evidence/{job}.invalid")).is_file()
      || root.join(format!("evidence/{job}.failed")).is_file()
      || !crate::workflow::history::origin::guard(root, &format!("qualify/results/{job}"))
        .ok()?
        .confirmed
      || (if job == key {
        report != embedded
      } else {
        comparison(root, job)? != *embedded
      })
    {
      return None;
    }
  }
  let a = checkpoint_answers(root, jobs[0], left)?;
  let b = checkpoint_answers(root, jobs[1], right)?;
  let checks = pair["identical"].as_array()?;
  if a.len() != b.len() || a.len() != checks.len() {
    return None;
  }
  let fields = [
    "input_ids",
    "ids",
    "stop",
    "history",
    "reused_tokens",
    "new_prefill_tokens",
  ];
  for (i, check) in checks.iter().enumerate() {
    let extra = if policy {
      ["cap", "answer"].as_slice()
    } else {
      ["tag"].as_slice()
    };
    if check.as_object()?.values().any(|v| v != true)
      || ["tag", "cap"].iter().any(|&k| a[i][k] != b[i][k])
      || fields
        .iter()
        .chain(extra)
        .any(|&k| check[k] != true || a[i][k] != b[i][k])
      || ["status", "checkpoint_rows"]
        .iter()
        .any(|&k| (!policy && check[k] != true) || left["rows"][i][k] != right["rows"][i][k])
    {
      return None;
    }
  }
  Some(())
}

pub(super) fn comparison_name<'a>(root: &Path, key: &'a str) -> Option<&'a str> {
  if root
    .join(format!("evidence/{key}-comparison.json"))
    .is_file()
  {
    return Some(key);
  }
  if !["requests", "answers"]
    .iter()
    .any(|file| root.join(format!("evidence/{key}/{file}.jsonl")).is_file())
  {
    return None;
  }
  Some(key.rsplit_once('-').map_or(key, |(s, _)| s))
}

pub(super) enum Review {
  Missing,
  Unverified(&'static str),
  Invalid,
  Verified,
}

/// A partial comparison must not fall back to a raw metrics file.
pub(super) fn review(root: &Path, key: &str, name: &str, plan: &str, mismatches: &str) -> Review {
  let invalid = |job: &str| {
    root.join(format!("evidence/{job}.invalid")).is_file()
      || mismatches.lines().any(|s| {
        s.split_once(':')
          .is_some_and(|(_, suffix)| suffix.split_whitespace().next() == Some(job))
      })
  };
  if invalid(name) || invalid(key) {
    return Review::Invalid;
  }
  if !root
    .join(format!("evidence/{name}-comparison.json"))
    .is_file()
  {
    return Review::Missing;
  }
  let Some(report) = comparison(root, name) else {
    return Review::Unverified("Unreadable or malformed comparison report");
  };
  if report["accepted"] == false || report["matched"] == false {
    return Review::Invalid;
  }
  let verified = if name != key {
    group(root, name, plan, &report)
  } else if report.get("reset_policies").is_some() {
    sequence::review(root, key, report)
  } else if report.get("reused_checkpoint").is_some()
    || (report.get("flags").is_some() && report.get("answer_check").is_some())
  {
    if key
      .rsplit_once('-')
      .is_some_and(|(prefix, _)| invalid(prefix) || invalid(&format!("{prefix}-policy")))
    {
      return Review::Invalid;
    }
    if report["answer_check"] == false {
      return Review::Invalid;
    }
    checkpoint_pair(root, key, plan, &report)
  } else {
    slots(root, key, &report, false).map(|_| ())
  };
  if verified.is_some() {
    Review::Verified
  } else {
    Review::Unverified("Comparison format unsupported or evidence incomplete or inconsistent")
  }
}
