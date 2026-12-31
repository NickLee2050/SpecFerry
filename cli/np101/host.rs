//! Host-side NP101 exclusivity and read-only kernel inspection.
use serde_json::{json, Value};
use specferry_inference::Result;
use specferry_supervise::np101::{boot_id, health, lock, optional, save, MARKER};
use std::{
  fs::{self, File},
  path::{Path, PathBuf},
  process::Command,
};

pub struct Gate {
  _lock: File,
  pub state: PathBuf,
  pub marker: PathBuf,
  pub previous: Value,
}

pub fn namespace() -> Result<PathBuf> {
  Ok(fs::read_link("/proc/self/ns/pid")?)
}

impl Gate {
  pub fn acquire(root: &Path, recovery: bool) -> Result<Self> {
    let state = root.join(".cache/runs");
    fs::create_dir_all(&state)?;
    let handle = lock(&state.join(".np101-diagnostic.lock"))?;
    let marker = state.join(MARKER);
    let previous = optional(&marker)?;
    if !previous.is_null() && !recovery {
      return Err(format!("recovery required, preserve {}", marker.display()).into());
    }
    Ok(Self {
      _lock: handle,
      state,
      marker,
      previous,
    })
  }

  pub fn pending(&self, out: &Path, reason: &str) -> Result<Value> {
    let record = json!({
      "reason":reason,"boot_id":boot_id()?,"pid_namespace":namespace()?,
      "members":[],"evidence":out,
    });
    save(&self.marker, &record)?;
    Ok(record)
  }
}

pub fn journal(sudo: bool, out: &Path) -> Result<String> {
  let mut cmd = Command::new("timeout");
  cmd.args(["-k", "2", "20"]);
  if sudo {
    cmd.args(["sudo", "-n"]);
  }
  let result = cmd
    .args([
      "journalctl",
      "-k",
      "-b",
      "--no-pager",
      "-o",
      "short-iso-precise",
    ])
    .output()?;
  fs::write(out, &result.stdout)?;
  let err = String::from_utf8_lossy(&result.stderr).to_lowercase();
  let log = String::from_utf8(result.stdout)?;
  if !result.status.success()
    || err.contains("permission")
    || err.contains("not seeing messages")
    || !log.contains(" kernel: Linux version ")
    || !log.ends_with('\n')
  {
    return Err(format!("host kernel journal is incomplete or unavailable: {err}").into());
  }
  Ok(log)
}

pub fn isolated(log: &Path) -> Result<()> {
  let kernel = journal(true, log)?;
  if !health::occurrences(&kernel).is_empty()
    || Path::new("/dev/galcore").try_exists()?
    || Path::new("/sys/module/galcore").try_exists()?
  {
    return Err("host kernel fault or NP101 EP isolation not established".into());
  }
  Ok(())
}
