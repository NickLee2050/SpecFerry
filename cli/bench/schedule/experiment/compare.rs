//! Read the same raw outputs for historical controls and new scheduled runs.
use super::super::{results, Launch, Request};
use super::{Arm, ARMS};
use crate::common::Report;
use serde_json::{json, Value};
use specferry_inference::Result;
use std::{fs, path::Path};

fn release(dir: &Path) -> Result<()> {
  if dir.join("halt").try_exists()?
    || fs::read_to_string(dir.join("status"))?.trim() != "0"
    || !dir.join("pass").is_file()
    || !dir.join("released").is_file()
  {
    return Err(format!("Unreleased or failed job {}", dir.display()).into());
  }
  Ok(())
}

pub(super) fn read_arm(root: &Path, arm: Arm, legacy: bool) -> Result<Value> {
  let base = root.join("results").join(arm.name);
  use crate::platform::rk1828::release::{audit, monitor};
  let dir = if legacy {
    base.clone()
  } else {
    base.join("results/grouped-0002")
  };
  release(&dir)?;
  let read = |name: &str| fs::read_to_string(dir.join(name));
  let inputs = if legacy {
    audit(&dir)?;
    let family = arm.name.split_once('-').unwrap().0;
    fs::read_to_string(root.join(format!("control/{family}.ids")))?
  } else {
    let seed = base.join("results/seed-0001");
    release(&seed)?;
    monitor(&seed)?;
    monitor(&dir)?;
    if !base.join("evidence/drained").is_file()
      || base.join("control/halt").try_exists()?
      || read("deployment")?.trim().is_empty()
      || read("deployment")? != fs::read_to_string(seed.join("deployment"))?
    {
      return Err("Incomplete queue or changed deployment".into());
    }
    read("prompts.ids")?
  };
  let prompts = inputs.lines().collect::<Vec<_>>();
  if prompts.len() != 2 || prompts[0] != prompts[1] || prompts[0].split_whitespace().count() != 64 {
    return Err("Expected two identical 64-token inputs".into());
  }
  let rows = [(1, "A"), (2, "B")].map(|(ordinal, tag)| Request {
    replay_case: None,
    ordinal,
    screen: false,
    tag: tag.into(),
    seed: false,
    ids: prompts[0].into(),
    cap: 16,
    seconds: arm.seconds / 2,
  });
  let job = Launch {
    name: arm.name.into(),
    arm: "grouped",
    seconds: arm.seconds,
    rows: &rows,
  };
  let samples = results::validate(arm.profile, &job, &read("stdout.log")?)?;
  if samples[0].signature != samples[1].signature {
    return Err("Reset mismatch".into());
  }
  let mean = |field: &str| {
    samples
      .iter()
      .map(|s| s.record[field].as_f64().unwrap())
      .sum::<f64>()
      / 2.
  };
  let first = mean("ttft_s");
  let wall = mean("wall_s");
  let count = samples[0].count;
  let peak = if dir.join("rss-kib").is_file() {
    read("rss-kib")?
      .lines()
      .map(str::parse::<u64>)
      .collect::<std::result::Result<Vec<_>, _>>()?
      .into_iter()
      .max()
      .map(|k| k as f64 / 1024.)
  } else {
    None
  };
  Ok(
    json!({"profile":arm.name(),"backend":arm.backend,"input":prompts[0],"output":count,
    "signature":samples[0].signature,"setup_s":samples[0].record["setup_s"],
    "reset_s":mean("reset_s"),
    "ttft_s":first,"output_tok_s":count as f64/wall,
    "decode_tok_s":specferry_inference::metrics::decode_rate(count as usize,first,wall),
    "rss_mib":peak,"released":true}),
  )
}

pub(super) fn same(left: &Value, right: &Value) -> Result<()> {
  if left["input"] != right["input"] || left["signature"] != right["signature"] {
    return Err("Backend prompt, token, callback or stop mismatch".into());
  }
  Ok(())
}

pub(super) fn rows(root: &Path, legacy: bool, trimmed: bool) -> Result<Vec<Value>> {
  let arms = if trimmed { &ARMS[..2] } else { &ARMS[..] };
  let mut data = arms
    .iter()
    .map(|a| read_arm(root, *a, legacy))
    .collect::<Result<Vec<_>>>()?;
  for pair in data.chunks_exact_mut(2) {
    same(&pair[0], &pair[1])?;
    for row in pair {
      row.as_object_mut().unwrap().remove("input");
    }
  }
  Ok(data)
}

pub fn report(root: &Path) -> Result<Report> {
  let paused = super::legacy_trim(root);
  if !paused
    && (!root.join("evidence/drained").is_file() || root.join("control/halt").try_exists()?)
  {
    return Err("Queue held or incomplete".into());
  }
  let legacy = !root.join("plan.toml").try_exists()?;
  if legacy {
    crate::platform::rk1828::release::audit(&root.join("results/nodes"))?;
  } else if fs::read_to_string(root.join("plan.toml"))? != super::plan() {
    return Err("Unknown plan".into());
  }
  let mut report = Report::new(&[
    "profile",
    "backend",
    "output",
    "setup_s",
    "reset_s",
    "ttft_s",
    "output_tok_s",
    "decode_tok_s",
    "rss_mib",
    "released",
  ]);
  let trimmed = paused || (!legacy && super::trimmed(root)?);
  if trimmed {
    for arm in &ARMS[2..] {
      if root.join("results").join(arm.name).try_exists()? {
        return Err("A skipped job has results".into());
      }
    }
  }
  report.rows = rows(root, legacy, trimmed)?;
  report.summary =
    json!({"template":"rust-parity","input":64,"repeats":2,"exact":true,"legacy":legacy});
  if trimmed {
    report.summary["skipped"] = json!(["qwen-control", "qwen-rk"]);
    report.summary["legacy_pause"] = json!(paused);
  }
  Ok(report)
}

#[test]
fn incomplete_or_divergent_controls_never_pass() -> Result<()> {
  let root = std::env::temp_dir().join(format!("parity-report-{}", std::process::id()));
  fs::create_dir(&root)?;
  for marker in ["pass", "released", "status"] {
    fs::write(root.join(marker), "0")?;
  }
  release(&root)?;
  fs::remove_file(root.join("released"))?;
  assert!(release(&root).is_err());
  fs::remove_dir_all(root)?;
  let control = json!({"input":"1 2","signature":{"ids":[3,4]}});
  let mut candidate = control.clone();
  candidate["signature"]["ids"][1] = json!(5);
  assert!(same(&control, &candidate).is_err());
  Ok(())
}
