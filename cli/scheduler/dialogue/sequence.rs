//! Validate repeated policy groups in one loaded process. Keep the native records authoritative.
use super::{clean, finalized, history_matches, lines, measured, pipeline_flags, same_slot};
use crate::workflow::history::read;
use serde_json::Value;
use std::path::Path;

pub(super) fn review(root: &Path, job: &str, report: Value) -> Option<()> {
  let report = finalized(root, job, report)?;
  let groups = report["groups"].as_array()?;
  let queries = lines(root, &format!("evidence/{job}/requests.jsonl"))?;
  let answers = lines(root, &format!("evidence/{job}/answers.jsonl"))?;
  let count = queries.len();
  if !clean(&report)
    || report["batch"] != job
    || report["accepted"] != true
    || report["budget_stop"] != false
    || report["reproducible"] != true
    || report["executed"] != count
    || report["planned"] != count
    || count == 0
    || answers.len() != count
    || groups.len() != 3
    || groups[0]["policy"] != groups[2]["policy"]
    || groups[0]["policy"] == groups[1]["policy"]
    || count % groups.len() != 0
  {
    return None;
  }
  let width = count / groups.len();
  let mut resets = Vec::new();
  let mut tags = std::collections::HashSet::new();
  for (g, group) in groups.iter().enumerate() {
    let rows = group["rows"].as_array()?;
    let policy = group["policy"].as_str()?;
    if !matches!(policy, "all64" | "adaptive")
      || !clean(group)
      || group["valid"] != true
      || rows.len() != width
    {
      return None;
    }
    for (offset, row) in rows.iter().enumerate() {
      let i = g * width + offset;
      let (q, a) = (&queries[i], &answers[i]);
      let reused = row["reused"].as_u64()?;
      let restored = row["checkpoint_restore_s"].as_f64()?;
      if !same_slot(q, a, i)
        || !tags.insert(q["tag"].as_str()?)
        || !history_matches(q, a, reused)
        || (offset == 0 && reused != 0)
        || q["policy"] != policy
        || a["policy"] != policy
        || q["ids"] != a["input_ids"]
        || a["same_input"] != true
        || a["same_output"] != true
        || a["answer"].as_str()? != row["answer"]
        || row["valid"] != true
        || row["tag"] != q["tag"]
        || row["slot"] != i + 1
        || !row["differences"].as_array()?.is_empty()
        || row["status"] != if reused == 0 { "reset" } else { "checkpoint" }
        || row["checkpoint_save_s"].as_f64()? <= 0.
        || restored < 0.
        || (restored > 0.) != (reused > 0)
        || row["reused"] != a["reused_tokens"]
        || row["new"] != a["new_prefill_tokens"]
        || reused.checked_add(row["new"].as_u64()?)? != row["input"]
        || !measured(row, a)
      {
        return None;
      }
      if reused == 0 {
        resets.push(policy);
      }
      for field in [
        "input_ids",
        "ids",
        "cap",
        "stop",
        "answer",
        "history",
        "reused_tokens",
        "new_prefill_tokens",
      ] {
        if answers[offset][field] != a[field] {
          return None;
        }
      }
    }
  }
  let flags = pipeline_flags(root, job)?;
  let log = read(root, &format!("qualify/results/{job}/stdout.log")).ok()?;
  let recorded = log.lines().filter_map(|s| s.strip_prefix("reset_policy="));
  let selected = resets.join(",");
  (report["reset_policies"] == serde_json::to_value(&resets).ok()?
    && recorded.eq(resets)
    && flags.iter().filter(|s| *s == "--reset-policies").count() == 1
    && flags
      .windows(2)
      .any(|v| v[0] == "--reset-policies" && v[1] == selected))
  .then_some(())
}
