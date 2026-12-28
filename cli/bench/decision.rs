//! A controller owns one predeclared slot at a time. Operator commands may
//! narrow its choices. They never submit a new request or touch a device.
use crate::common::storage;
use serde_json::{json, Value};
use std::{
  fs::{self, File, OpenOptions},
  io::{Error, ErrorKind, Result, Write},
  path::Path,
  time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

fn now_ms() -> u64 {
  SystemTime::now()
    .duration_since(UNIX_EPOCH)
    .unwrap_or_default()
    .as_millis() as u64
}

fn guard(root: &Path) -> Result<File> {
  let start = Instant::now();
  loop {
    match storage::lock(&root.join("control/decision.lock"), false) {
      Err(e) if e.kind() == ErrorKind::WouldBlock && start.elapsed() < Duration::from_secs(1) => {
        std::thread::sleep(Duration::from_millis(10))
      }
      result => return result,
    }
  }
}

fn live(root: &Path) -> Result<()> {
  for file in ["control/halt", "control/pause", "evidence/drained"] {
    if root.join(file).try_exists()? {
      return Err(Error::other("Attempt is held or complete"));
    }
  }
  let probe = File::open(root.join("control/dispatch.lock"))?;
  match storage::exclusive(&probe, libc::LOCK_NB) {
    Err(e) if e.kind() == ErrorKind::WouldBlock => Ok(()),
    Err(e) => Err(e),
    Ok(()) => Err(Error::other("Controller no longer owns this attempt")),
  }
}

pub(crate) fn current(root: &Path) -> Result<Option<Value>> {
  let file = root.join("control/decision.json");
  match fs::read(file) {
    Ok(data) => Ok(Some(serde_json::from_slice(&data)?)),
    Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
    Err(e) => Err(e),
  }
}

fn write(root: &Path, record: &Value) -> Result<()> {
  let mut file = OpenOptions::new()
    .create(true)
    .append(true)
    .open(root.join("evidence/decisions.jsonl"))?;
  writeln!(file, "{record}")?;
  storage::atomic(
    &root.join("control/decision.json"),
    &serde_json::to_vec(record)?,
  )
}

pub(crate) fn submit(
  root: &Path,
  attempt: usize,
  id: usize,
  action: &str,
  cap: Option<u32>,
) -> Result<Value> {
  let _guard = guard(root)?;
  live(root)?;
  let mut slot = current(root)?.ok_or(Error::other("No current decision"))?;
  let time = now_ms();
  let reject = |reason: &str| -> Result<Value> {
    let mut log = OpenOptions::new()
      .create(true)
      .append(true)
      .open(root.join("evidence/rejected-decisions.jsonl"))?;
    let entry = json!({"attempt":attempt,"decision":id,"action":action,"cap":cap,
      "reason":reason,"at_ms":time,"pid":std::process::id()});
    writeln!(log, "{entry}")?;
    Err(Error::other(reason.to_owned()))
  };
  if slot["attempt"] != attempt || slot["decision"] != id || slot["selection"] != "external" {
    return reject("Stale or non-interactive decision");
  }
  if !slot["request"].is_null() {
    if slot["request"]["action"] == action && slot["request"]["cap"] == json!(cap) {
      return Ok(slot);
    }
    return reject("Conflicting decision");
  }
  if slot["state"] != "waiting" || slot["deadline_ms"].as_u64().is_none_or(|t| t <= time) {
    return reject("Decision window closed");
  }
  match (action, cap) {
    ("choose", Some(n))
      if slot["eligible"]
        .as_array()
        .is_some_and(|v| v.contains(&json!(n))) => {}
    ("skip" | "finish", None) => {}
    _ => return reject("Select a listed eligible cap or skip/finish"),
  }
  slot["state"] = json!("received");
  slot["request"] = json!({"action":action,"cap":cap,"at_ms":time,"pid":std::process::id(),
    "user":std::env::var("USER").ok()});
  write(root, &slot)?;
  Ok(slot)
}

#[derive(Debug, PartialEq)]
pub(crate) enum Action {
  Run(u32),
  Skip,
  Finish,
}

fn resolve(slot: &mut Value, waited: Duration) -> Result<Action> {
  let (action, cap, source) = if let Some(action) = slot["request"]["action"].as_str() {
    (action, slot["request"]["cap"].as_u64(), "external")
  } else if slot["selection"] == "external" && slot["on_timeout"] != "auto" {
    ("skip", None, "timeout")
  } else {
    let origin = if slot["selection"] == "external" {
      "timeout-auto"
    } else {
      "automatic"
    };
    ("choose", slot["suggested_cap"].as_u64(), origin)
  };
  let result = match (action, cap) {
    ("choose", Some(n))
      if slot["eligible"]
        .as_array()
        .is_some_and(|v| v.contains(&json!(n))) =>
    {
      Action::Run(u32::try_from(n).map_err(Error::other)?)
    }
    ("finish", None) => Action::Finish,
    ("skip" | "choose", None) => Action::Skip,
    _ => return Err(Error::other("Invalid live decision")),
  };
  slot["wait_s"] = json!(waited.as_secs_f64());
  slot["decision_source"] = json!(source);
  slot["locked"] = json!(true);
  slot["chosen_cap"] = json!(cap);
  slot["state"] = json!(match result {
    Action::Run(_) => "adopted",
    Action::Skip => "skipped",
    Action::Finish => "finished",
  });
  Ok(result)
}

pub(crate) fn choose(root: &Path, mut slot: Value, wait: Duration) -> Result<(Action, Value)> {
  let start = Instant::now();
  slot["deadline_ms"] = json!(now_ms() + wait.as_millis() as u64);
  slot["state"] = json!("waiting");
  slot["locked"] = json!(false);
  let interactive = slot["selection"] == "external" && !wait.is_zero();
  if interactive {
    let _guard = guard(root)?;
    live(root)?;
    write(root, &slot)?;
  }
  loop {
    let _guard = guard(root)?;
    live(root)?;
    if interactive {
      let received = current(root)?.ok_or(Error::other("Missing open decision"))?;
      for k in [
        "attempt",
        "decision",
        "selection",
        "deadline_ms",
        "eligible",
        "tag",
        "deployment",
      ] {
        if received[k] != slot[k] {
          return Err(Error::other("Modified control window"));
        }
      }
      slot["request"] = received["request"].clone();
      if !slot["request"].is_null()
        && slot["request"]["at_ms"]
          .as_u64()
          .is_none_or(|t| t >= slot["deadline_ms"].as_u64().unwrap())
      {
        return Err(Error::other("Expired external command"));
      }
      let remaining = wait.saturating_sub(start.elapsed());
      if slot["request"].is_null() && !remaining.is_zero() {
        drop(_guard);
        std::thread::sleep(remaining.min(Duration::from_millis(100)));
        continue;
      }
    }
    let result = resolve(&mut slot, start.elapsed())?;
    write(root, &slot)?;
    return Ok((result, slot));
  }
}

pub(crate) fn confirm(root: &Path) -> Result<()> {
  let _guard = guard(root)?;
  if let Some(mut slot) = current(root)? {
    if slot["state"] == "executed" {
      slot["state"] = json!("verified");
      slot["at_ms"] = json!(now_ms());
      write(root, &slot)?;
    }
  }
  Ok(())
}

pub(crate) fn transition(root: &Path, slot: &mut Value, state: &str) -> Result<()> {
  let _guard = guard(root)?;
  slot["state"] = json!(state);
  slot["at_ms"] = json!(now_ms());
  write(root, slot)
}

#[cfg(test)]
mod tests {
  use super::*;
  #[test]
  fn external_expiry_never_upgrades_without_permission() {
    let slot = json!({"selection":"external","suggested_cap":128,"eligible":[64,128]});
    assert_eq!(
      resolve(&mut slot.clone(), Duration::ZERO).unwrap(),
      Action::Skip
    );
    let mut auto = slot;
    auto["on_timeout"] = json!("auto");
    assert_eq!(
      resolve(&mut auto, Duration::ZERO).unwrap(),
      Action::Run(128)
    );
    auto["request"] = json!({"action":"choose","cap":64});
    assert_eq!(resolve(&mut auto, Duration::ZERO).unwrap(), Action::Run(64));
    auto["request"]["cap"] = json!(256);
    assert!(resolve(&mut auto, Duration::ZERO).is_err());
    auto["request"] = json!({"action":"finish"});
    assert_eq!(resolve(&mut auto, Duration::ZERO).unwrap(), Action::Finish);
  }
}
