use super::super::execution::record_halt;
use super::super::order::Dispatch;
use super::{compare, plan, ARMS};
use specferry_inference::Result;
use std::{
  fs,
  io::Write,
  path::{Path, PathBuf},
};
use time::{format_description::well_known::Rfc3339, OffsetDateTime};

fn event(root: &Path, tag: &str, state: &str, value: u32) -> Result<()> {
  let now = OffsetDateTime::now_utc().format(&Rfc3339)?;
  let mut file = fs::OpenOptions::new()
    .append(true)
    .open(root.join("evidence/tasks.tsv"))?;
  writeln!(file, "{now}\t{tag}\t{state}\t{value}")?;
  Ok(())
}

pub(super) fn run(paths: Vec<PathBuf>) -> Result<()> {
  let [root, supervisors @ ..] = paths.as_slice() else {
    return Err("Missing run".into());
  };
  if supervisors.len() != ARMS.len() || fs::read_to_string(root.join("plan.toml"))? != plan() {
    return Err("Plan changed".into());
  }
  fs::File::create_new(root.join("control/started"))?;
  event(root, "queue", "started", std::process::id())?;
  let mut active = "queue";
  let result = (|| -> Result<()> {
    // The worker owns the board across all seeds, controls and delayed release checks.
    use std::os::fd::AsRawFd;
    let runs = root.parent().ok_or("Invalid run directory")?;
    if !runs.ends_with(crate::common::RK_RUNS) {
      return Err("Expected an RK1828 run directory".into());
    }
    let lock = fs::OpenOptions::new()
      .append(true)
      .create(true)
      .open(runs.join("board.lock"))?;
    if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
      return Err(std::io::Error::last_os_error().into());
    }
    let mut dispatch = Dispatch::open(root, ARMS.iter().map(|a| (a.name, a.name())))?;
    let mut skipped = 0;
    for _ in ARMS {
      active = "queue";
      for marker in ["control/halt", "control/pause"] {
        if root.join(marker).try_exists()? {
          return Err(marker.into());
        }
      }
      let index = dispatch.claim()?;
      let arm = ARMS[index];
      if index >= 2 && super::trimmed(root)? {
        event(root, arm.name, "skipped", 0)?;
        skipped += 1;
        continue;
      }
      active = arm.name;
      event(root, active, "running", 2 * arm.seconds)?;
      let dir = root.join("results").join(active);
      let schedule = arm.schedule(&dir, supervisors[index].clone());
      let table = root.join(format!("control/{active}.tsv"));
      let output = schedule.run(&table)?;
      if output.summary["measurement"]["deferred_groups"] != 0 {
        return Err("Missing independent Decode admission".into());
      }
      let samples = compare::read_arm(root, arm, false)?;
      if arm.backend == "rust" {
        let control = ARMS
          .iter()
          .find(|a| a.profile == arm.profile && a.backend == "cpp")
          .unwrap();
        compare::same(&compare::read_arm(root, *control, false)?, &samples)?;
      }
      event(root, active, "done", 0)?;
    }
    active = "queue";
    fs::write(
      root.join("evidence/comparison.json"),
      serde_json::to_vec(&compare::rows(root, false, skipped == 2)?)?,
    )?;
    event(root, "queue", "drained", 0)?;
    fs::File::create_new(root.join("evidence/drained"))?;
    Ok(())
  })();
  if let Err(ref error) = result {
    record_halt(root, &format!("{active}: {error}"))?;
    if active != "queue" {
      event(root, active, "failed", 1)?;
    }
    event(root, "queue", "held", 1)?;
  }
  result
}
