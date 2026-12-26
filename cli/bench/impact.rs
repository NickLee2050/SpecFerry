use crate::common::{child, repository, Query, Report};
use crate::platform::{rk1828::ledger, LEDGER};
use serde_json::{json, Value};
use std::path::Path;

fn affected(change: &str, row: &Value) -> bool {
  let model = row["model"].as_str().unwrap_or_default();
  let session = row["backend"] == "Session";
  match change {
    p if p.starts_with("framework/devices/rk1828/graph") => !session,
    p if p.starts_with("framework/devices/rk1828/session")
      || p.starts_with("framework/devices/rk1828/rust/session/")
      || p.ends_with("_session.rs")
      || p.ends_with("/rk1828/session.rs") =>
    {
      session
    }
    "framework/cli/rk1828_gemma_session.cpp" | "framework/models/gemma4/rk1828/session.cpp" => {
      session && model.starts_with("Gemma")
    }
    // The DeltaNet implementation has callers in more than one model family.
    p if p.starts_with("framework/models/qwen4/rk1828/delta_m1")
      || p.starts_with("framework/models/qwen4/rk1828/ops/delta")
      || p.starts_with("framework/devices/rk1828/rust/models/qwen4/ops/delta") =>
    {
      !session && (model.starts_with("Qwen4-") || model == "Qwen3.5-9B")
    }
    p if p.starts_with("framework/devices/rk1828/rust/models/qwen4/")
      || p.starts_with("framework/models/qwen4/rk1828/")
      || p == "framework/cli/rk1828_qwen4_generate.rs" =>
    {
      !session && model.starts_with("Qwen4-")
    }
    "framework/cli/rk1828_dense_generate.rs" | "framework/models/text/rk1828/runner.rs" => {
      !session && (model == "Qwen3.5-9B" || model.starts_with("Gemma"))
    }
    "framework/models/text/rk1828/model/pipeline.rs" => !session && model == "Qwen3.5-9B",
    "framework/cli/rk1828_gemma_generate.rs"
    | "framework/models/gemma4/rk1828/mod.rs"
    | "framework/models/text/rk1828/model/gemma.rs" => !session && model.starts_with("Gemma"),
    "framework/models/gemma4/rk1828/unified.rs" => !session && model == "Gemma4-12B",
    p if p.starts_with("framework/models/text/rk1828/") => {
      !session && (model.starts_with("Gemma") || model == "Qwen3.5-9B")
    }
    p if p.starts_with("deployment:") => {
      p == format!(
        "deployment:{model}:{}:{}",
        row["backend"].as_str().unwrap_or_default(),
        row["decoder"].as_str().unwrap_or_default()
      )
    }
    _ => true,
  }
}

fn reporting(path: &str) -> bool {
  matches!(
    path,
    "cli/bench/merge.rs" | "cli/bench/merge/cell.rs" | "docs/rk1828/performance/context-scaling.md"
  )
}

pub(super) fn select(location: &Path, changes: &[String]) -> Query<Report> {
  let path = if repository(location) {
    child(location, LEDGER)?
  } else {
    location.to_path_buf()
  };
  let mut report = Report::new(&[
    "model", "backend", "decoder", "input", "scope", "action", "source",
  ]);
  ledger::load(&path, &mut report)?;
  let mut rules = vec![];
  for change in changes {
    let path = change.strip_prefix("./").unwrap_or(change);
    if path.split('/').any(|p| p == "..") || path.trim().is_empty() {
      return Err(format!("Invalid change {change}"));
    }
    if path.starts_with("deployment:") && !report.rows.iter().any(|r| affected(path, r)) {
      return Err(format!("Unrecognized deployment {path}"));
    }
    if !reporting(path) {
      rules.push(path);
    }
  }
  let mut counts = std::collections::BTreeMap::new();
  for row in &mut report.rows {
    let action = if row["scope"] == "excluded-capacity" {
      "excluded"
    } else if rules.is_empty() {
      "reprocess"
    } else if rules.iter().any(|p| affected(p, row)) {
      "affected"
    } else if row["scope"] == "diagnostic" {
      "diagnostic"
    } else {
      "needs-evidence"
    };
    row["action"] = json!(action);
    *counts.entry(action).or_insert(0) += 1;
  }
  report.rows.sort_by_key(|r| r["action"] != "affected");
  report.summary = json!({
    "counts": counts,
    "authorized_reuse": 0,
    "required": "deployment, runner, libraries, placement, policy, prompt IDs, \
      repeat and timing contracts"
  });
  Ok(report)
}

#[cfg(test)]
mod tests {
  use super::*;
  #[test]
  fn reviewed_changes() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    for (change, n) in [
      ("framework/devices/rk1828/graph.cpp", 122),
      ("framework/devices/rk1828/graph/graph.cpp", 122),
      ("framework/devices/rk1828/graph/native.rs", 122),
      ("framework/models/text/rk1828/model/pipeline.rs", 21),
      ("framework/models/text/rk1828/mod.rs", 80),
      ("framework/models/qwen4/rk1828/ops/delta/native.rs", 42),
      ("framework/models/gemma4/rk1828/unified.rs", 19),
      ("framework/inference/requests.rs", 150),
      ("framework/models/qwen4/rk1828/requests.rs", 21),
      ("framework/devices/rk1828/rust/models/qwen4/requests.rs", 21),
      ("deployment:Gemma4-E4B:SpecFerry:W8A16", 7),
      ("unknown", 150),
    ] {
      let report = select(root, &[change.to_owned()]).unwrap();
      assert_eq!(report.summary["counts"]["affected"], n);
      assert_eq!(report.summary["counts"]["excluded"], 4);
    }
  }
}
