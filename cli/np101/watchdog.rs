//! One durable attempt per SoC boot. Transport loss is never proof of a reset.
use super::{
  host::{isolated, Gate},
  transport::{self, Response},
};
use clap::{Args, ValueEnum};
use serde_json::{json, Value};
use specferry_inference::Result;
use specferry_supervise::np101::{boot_id, package::stamp, read, save, valid_boot, wall, watchdog};
use std::{
  fs::{self, File},
  io::Write,
  path::{Path, PathBuf},
  time::{Duration, Instant},
};

#[derive(Clone, Debug, Args)]
pub struct Watchdog {
  action: Operation,
  folder: PathBuf,
}

#[derive(Clone, Debug, ValueEnum)]
enum Operation {
  Inspect,
  ResetOnce,
}

fn invoke(binary: &Path, input: &Value, timeout: u32) -> Result<Response> {
  transport::temporary("np101", binary, "watchdog", input, timeout)
}

fn snapshot(binary: &Path) -> Result<Value> {
  invoke(binary, &json!({"action":"snapshot"}), 15)?.json()
}

fn claim(root: &Path, boot: &str, folder: &Path) -> Result<()> {
  if !valid_boot(boot) {
    return Err("invalid watchdog boot ID".into());
  }
  let path = root.join(format!("np101-watchdog-{boot}.attempt"));
  let mut claim = File::create_new(path)?;
  writeln!(claim, "{}", folder.canonicalize()?.display())?;
  claim.sync_all()?;
  File::open(root)?.sync_all()?;
  Ok(())
}

fn inspect(binary: &Path, folder: &Path, gate: &Gate) -> Result<Value> {
  let folder = std::path::absolute(folder)?;
  fs::create_dir_all(folder.parent().ok_or("invalid inspection directory")?)?;
  fs::create_dir(&folder)?;
  isolated(&folder.join("host.log"))?;
  let state = snapshot(binary)?;
  save(&folder.join("board.json"), &state)?;
  watchdog::require_idle(&state)?;
  let identity = stamp(binary)?;
  let response = invoke(binary, &json!({"action":"inspect","state":state}), 30)?;
  response.log(&folder.join("inspect.log"))?;
  let checked = response.json()?;
  if checked["verified"] != true || checked["boot"] != state["boot"] || stamp(binary)? != identity {
    return Err("watchdog identity check failed".into());
  }
  let receipt = json!({"timestamp":wall()?,"host":boot_id()?,"boot":state["boot"],
    "binary":identity,"marker":gate.previous});
  save(&folder.join("inspection.json"), &receipt)?;
  Ok(json!({"verified":true,"boot":state["boot"],"reset_requested":false,"folder":folder}))
}

fn confirm(binary: &Path, folder: &Path, old: &Value, host: &str) -> Result<Value> {
  let deadline = Instant::now() + Duration::from_secs(120);
  let blocked = folder.join("blocked-before-reboot.json");
  loop {
    if Instant::now() + Duration::from_secs(5) > deadline {
      return Err("new SoC boot unconfirmed, do not retry the reset".into());
    }
    std::thread::sleep(Duration::from_secs(5));
    let remaining = deadline
      .saturating_duration_since(Instant::now())
      .as_secs()
      .min(15) as u32;
    if remaining == 0 {
      continue;
    }
    let action = json!({"action":"snapshot"});
    let current = match invoke(binary, &action, remaining).and_then(|r| r.json()) {
      Ok(state) => state,
      Err(error) => {
        save(
          &folder.join("reconnection-error.json"),
          &json!({"error":error.to_string()}),
        )?;
        continue;
      }
    };
    if current["boot"] == old["boot"] {
      if current["blocked"] != json!([]) && !blocked.try_exists()? {
        save(&blocked, &current)?;
      }
      continue;
    }
    save(&folder.join("after.json"), &current)?;
    isolated(&folder.join("host-after.log"))?;
    if boot_id()? != host {
      return Err("host boot changed during watchdog operation".into());
    }
    watchdog::confirm_reboot(old, &current)?;
    return Ok(
      json!({"new_boot":current["boot"],"recovery_control_required":true,
      "marker_preserved":true,"folder":folder}),
    );
  }
}

fn reset(binary: &Path, folder: &Path, gate: &Gate) -> Result<Value> {
  let receipt = read(&folder.join("inspection.json"))?;
  if !watchdog::current_receipt(&receipt, wall()?)
    || gate.previous.is_null()
    || receipt["marker"] != gate.previous
    || stamp(binary)? != receipt["binary"]
  {
    return Err("expired inspection or changed supervisor or incident".into());
  }
  isolated(&folder.join("host-before.log"))?;
  let old = read(&folder.join("board.json"))?;
  let state = snapshot(binary)?;
  if state["blocked"] != json!([]) {
    let name = format!(
      "blocked-before-reset-{}.json",
      crate::deploy::np101::publication_id()?
    );
    save(&folder.join(name), &state)?;
  }
  watchdog::require_idle(&state)?;
  let host = boot_id()?;
  let boot = state["boot"].as_str().ok_or("invalid current boot")?;
  if !watchdog::same_snapshot(&old, &state)
    || receipt["boot"] != boot
    || receipt["host"] != host
    || read(&gate.marker)? != gate.previous
  {
    return Err("host, board or incident changed since inspection".into());
  }
  let evidence = Path::new(
    gate.previous["evidence"]
      .as_str()
      .ok_or("missing board evidence")?,
  );
  watchdog::check_incident(&state, &gate.previous, &host, &evidence.join("board"))?;
  let packet = json!({"action":"reset-once","state":state,"inspection":receipt,
    "incident":gate.previous,"host_boot_id":host});
  if !watchdog::current_receipt(&receipt, wall()?) || stamp(binary)? != receipt["binary"] {
    return Err("inspection expired or guard changed before reset".into());
  }
  claim(&gate.state, boot, folder)?;
  let response = invoke(binary, &packet, 30)?;
  response.log(&folder.join("reset-once.log"))?;
  let timed_out = matches!(response.code, Some(124 | 137));
  save(
    &folder.join("transport.json"),
    &json!({"action":"reset-once",
    "exit":response.code,"timed_out":timed_out}),
  )?;
  if !timed_out && !matches!(response.code, None | Some(255)) {
    return Err("watchdog returned without rebooting, preserve the gate".into());
  }
  confirm(binary, folder, &old, &host)
}

impl Watchdog {
  pub fn run(&self, root: &Path) -> Result<Value> {
    let binary = root.join("build/runtime/np101-soc/default/release/specferry_supervise");
    let gate = Gate::acquire(root, true)?;
    match self.action {
      Operation::Inspect => inspect(&binary, &self.folder, &gate),
      Operation::ResetOnce => reset(&binary, &self.folder, &gate),
    }
  }
}

#[test]
fn attempts_survive_interrupted_ssh_and_are_not_replayable() -> Result<()> {
  let dir = tempfile::tempdir()?;
  let path = dir.path();
  let boot = "01234567-abcd-4def-8080-1234567890ab";
  assert!(claim(path, "../bad", path).is_err());
  claim(path, boot, path)?;
  assert!(claim(path, boot, path).is_err());
  Ok(())
}
