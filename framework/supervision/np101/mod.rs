//! NP101 execution contracts. These checks never load the compute SDK.
pub mod board;
pub mod control;
pub mod health;
#[path = "../../devices/np101/api/identity.rs"]
pub mod identity;
pub mod package;
pub mod policy;
pub mod watchdog;
pub mod wire;

use serde_json::Value;
pub use specferry_inference::artifacts::{parse_json, read_json as read};
use specferry_inference::Result;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

pub const STATE: &str = "/root/specferry-soc";
pub const SDK: &str = "/np101_driver/build/sdk/drivers";
pub const MARKER: &str = "np101-recovery-required.json";
pub const SUPERVISOR: &str = "bin/specferry_supervise";
pub const DELAY_SECONDS: u64 = 10;
pub const EPOCH: &str = "np101-recovery-epoch.json";

pub fn lock(path: &Path) -> Result<File> {
  let file = OpenOptions::new()
    .append(true)
    .create(true)
    .mode(0o600)
    .custom_flags(libc::O_NOFOLLOW)
    .open(path)?;
  if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_NB | libc::LOCK_EX) } != 0 {
    return Err(
      format!(
        "NP101 lock unavailable: {}: {}",
        path.display(),
        io::Error::last_os_error()
      )
      .into(),
    );
  }
  Ok(file)
}

pub fn wall() -> Result<f64> {
  Ok(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64())
}

pub fn boot_id() -> Result<String> {
  let boot = fs::read_to_string("/proc/sys/kernel/random/boot_id")?;
  let boot = boot.trim();
  if !valid_boot(boot) {
    return Err("invalid boot ID".into());
  }
  Ok(boot.to_owned())
}

pub fn valid_boot(id: &str) -> bool {
  id.len() == 36
    && id.bytes().enumerate().all(|(i, c)| {
      if matches!(i, 8 | 13 | 18 | 23) {
        c == b'-'
      } else {
        c.is_ascii_hexdigit() && !c.is_ascii_uppercase()
      }
    })
}

pub fn optional(path: &Path) -> Result<Value> {
  match path.symlink_metadata() {
    Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Value::Null),
    Err(e) => Err(e.into()),
    Ok(_) => {
      let record = read(path)?;
      if !record.is_object() {
        return Err(format!("expected JSON object: {}", path.display()).into());
      }
      Ok(record)
    }
  }
}

pub fn save(path: &Path, value: &Value) -> Result<()> {
  let mut data = serde_json::to_vec(value)?;
  data.push(b'\n');
  replace(path, &data)
}

pub fn replace(path: &Path, data: &[u8]) -> Result<()> {
  specferry_inference::artifacts::atomic_write(path, data, true)?;
  Ok(())
}

pub fn retain(marker: &Path, backup: &Path, expected: &Value) -> Result<()> {
  let data = fs::read(marker)?;
  if expected.is_null() || parse_json(&data)? != *expected {
    return Err("recovery marker differs from the approved incident".into());
  }
  let mut file = File::create_new(backup)?;
  file.write_all(&data)?;
  file.sync_all()?;
  Ok(())
}

/// Preserve older incidents, including their exact original representation.
/// The current gate is never absent during restoration after a diagnostic.
pub fn accept_marker(marker: &Path, accepted: &Path, retained: &Path, prior: &Value) -> Result<()> {
  let now = fs::read(marker)?;
  let dir = accepted.parent().ok_or("missing acceptance directory")?;
  if prior.is_null() {
    if accepted.try_exists()? {
      return Err("unrelated accepted marker already exists".into());
    }
    // Host and board archives may live on another filesystem.
    let mut file = File::create_new(accepted)?;
    file.write_all(&now)?;
    file.sync_all()?;
    File::open(dir)?.sync_all()?;
    fs::remove_file(marker)?;
    File::open(marker.parent().ok_or("missing marker directory")?)?.sync_all()?;
  } else {
    let data = fs::read(retained)?;
    if parse_json(&data)? != *prior {
      return Err("retained incident differs".into());
    }
    replace(accepted, &now)?;
    replace(marker, &data)?;
  }
  Ok(())
}

pub fn merge(target: &mut Value, fields: Value) -> Result<()> {
  let Value::Object(fields) = fields else {
    return Err("expected evidence object".into());
  };
  target
    .as_object_mut()
    .ok_or("missing evidence object")?
    .extend(fields);
  Ok(())
}

#[cfg(test)]
#[path = "../../../tests/unit/tools/np101_policy.rs"]
mod tests;
