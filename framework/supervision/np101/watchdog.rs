//! NP101 SoC watchdog safety gates, shared by host inspection and board execution.
//! The register mapping exists only on the RISC-V target.
use super::{boot_id, health, optional, policy, read, valid_boot, wire, MARKER, STATE};
use regex::Regex;
use serde_json::{json, Value};
use specferry_inference::{artifacts::valid_id, Result};
use std::{
  fs::{self, File},
  io,
  os::fd::AsRawFd,
  path::Path,
};

#[cfg(target_arch = "riscv64")]
#[path = "watchdog_mmio.rs"]
mod mmio;

const DEVICES: [&str; 5] = [
  "/dev/galcore",
  "/dev/mem",
  "/dev/LJMwdt",
  "/dev/watchdog",
  "/dev/watchdog0",
];
const IDLE: [&str; 9] = [
  "init", "syslogd", "klogd", "mdev", "ntpd", "dropbear", "telnetd", "getty", "dropbear",
];
const VIRTUAL: [&str; 15] = [
  "proc",
  "sysfs",
  "tmpfs",
  "devtmpfs",
  "devpts",
  "debugfs",
  "cgroup",
  "cgroup2",
  "configfs",
  "tracefs",
  "ramfs",
  "securityfs",
  "pstore",
  "mqueue",
  "bpf",
];

fn diagnostic(path: impl AsRef<Path>) -> Option<String> {
  fs::read(path)
    .ok()
    .map(|v| String::from_utf8_lossy(&v).trim().to_owned())
}

fn snapshot() -> Result<Value> {
  let mut users = Vec::new();
  let mut owners = Vec::new();
  let mut blocked = serde_json::Map::new();
  health::each_process(|pid, dir| {
    let name = fs::read_to_string(dir.join("comm"))?.trim().to_owned();
    if !fs::read(dir.join("cmdline"))?.is_empty() && pid != std::process::id() {
      users.push(name.clone());
    }
    let stat = fs::read_to_string(dir.join("stat"))?;
    let fields = stat
      .rsplit_once(") ")
      .ok_or(io::Error::other("invalid task stat"))?
      .1;
    if fields.starts_with('D') {
      blocked.insert(
        pid.to_string(),
        json!({"comm":name,"stat":stat.trim(),
        "wchan":diagnostic(dir.join("wchan")),"stack":diagnostic(dir.join("stack"))}),
      );
    }
    if health::holds(dir, &DEVICES)? {
      owners.push(pid.to_string());
    }
    Ok(())
  })?;
  users.sort_unstable();
  let mounts = fs::read_to_string("/proc/mounts")?;
  let mounted: Vec<_> = mounts
    .lines()
    .map(|line| line.split_whitespace().collect::<Vec<_>>())
    .collect();
  let swaps = fs::read_to_string("/proc/swaps")?;
  let pool = Path::new(health::POOL);
  let gfp = Path::new(health::GFP);
  let mut record = json!({
    "boot":boot_id()?,"users":users,"owners":owners,"blocked":blocked.keys().collect::<Vec<_>>(),
    "mounts":mounted,
    "swaps":swaps.lines().skip(1).collect::<Vec<_>>(),
    "free":wire::available(Path::new("/"))?,
    "errors":fs::read_to_string("/sys/fs/ext4/mmcblk0p2/errors_count")?.trim(),
    "marker":optional(&Path::new(STATE).join(MARKER))?,
    "kernel":health::kernel()?,
    "pool":if pool.try_exists()?{Some(health::used(&fs::read_to_string(pool)?)?)}else{None},
    "gfp":if gfp.try_exists()?{Some(fs::read_to_string(gfp)?)}else{None},
  });
  if !blocked.is_empty() {
    record["blocked_details"] = json!({
      "tasks":blocked,"uptime":diagnostic("/proc/uptime"),
      "mmcblk0_stat":diagnostic("/sys/block/mmcblk0/stat"),
      "interrupts":diagnostic("/proc/interrupts")
    });
  }
  Ok(record)
}

pub fn require_idle(state: &Value) -> Result<()> {
  let mut idle = IDLE;
  idle.sort_unstable();
  if state["users"] != json!(idle) || state["owners"] != json!([]) || state["blocked"] != json!([])
  {
    return Err("board busy, blocked or serving another login".into());
  }
  if state["errors"] != "0"
    || state["free"].as_u64().is_none_or(|n| n < 4 << 30)
    || state["swaps"] != json!([])
    || !state["boot"].as_str().is_some_and(valid_boot)
  {
    return Err("unexpected board boot, root filesystem, free space or swap".into());
  }
  let mounts: Vec<Vec<String>> = serde_json::from_value(state["mounts"].clone())?;
  let mut roots = 0;
  for row in mounts {
    let [source, path, kind, options, ..] = &row[..] else {
      return Err("invalid mount record".into());
    };
    let rw = options.split(',').any(|s| s == "rw");
    if path == "/" {
      if source != "/dev/root" || kind != "ext4" || !rw {
        return Err("unexpected root mount".into());
      }
      roots += 1;
    } else if rw && !VIRTUAL.contains(&kind.as_str()) {
      return Err(format!("extra writable filesystem: {source}").into());
    }
  }
  if roots != 1 {
    return Err("expected a single root filesystem".into());
  }
  Ok(())
}

pub fn same_snapshot(left: &Value, right: &Value) -> bool {
  // Each snapshot independently enforces free space. No other variation is allowed.
  let Some(a) = left.as_object() else {
    return false;
  };
  let Some(b) = right.as_object() else {
    return false;
  };
  a.len() == b.len()
    && a
      .iter()
      .all(|(name, value)| name == "free" || b.get(name) == Some(value))
}

fn recorded_hang(line: &str, raw: bool) -> Result<(u64, String)> {
  let prefix = if raw {
    r"^\d+,\d+,(\d+),[^;]*;"
  } else {
    r"^\[\s*(\d+)\.(\d{6})\]\s*"
  };
  let pattern = Regex::new(&format!(
    "{prefix}{}",
    r"(\[galcore\]: NP\[\d+\] hang, automatic recovery\.)$"
  ))?;
  let fields = pattern.captures(line).ok_or("unrecognized NP hang")?;
  let time = fields[1].parse::<u64>()?;
  if raw {
    return Ok((time, fields[2].to_owned()));
  }
  let micros = time
    .checked_mul(1_000_000)
    .and_then(|n| n.checked_add(fields[2].parse().ok()?))
    .ok_or("invalid NP hang timestamp")?;
  Ok((micros, fields[3].to_owned()))
}

pub fn check_incident(state: &Value, record: &Value, host: &str, board_dir: &Path) -> Result<()> {
  require_idle(state)?;
  let result = &record["final_health"];
  let boot = &state["boot"];
  if !result.is_object()
    || record["boot_id"] != host
    || record["board_boot_id"] != *boot
    || result["board_boot_id"] != *boot
    || record["members"] != json!([])
    || result["clean"] != false
    || result["child_started"] != true
    || !result["error"].is_null()
    || !matches!(result["exit"].as_i64(), Some(0 | -15))
    || !policy::released(result)
    || result["stop_reason"] != "kernel fault"
    || result["output"] != record["remote_output"]
    || !result["bundle_id"].as_str().is_some_and(valid_id)
    || result["schema_version"] != 2
  {
    return Err("incomplete or stale NP101 incident".into());
  }
  let mut expected = result.clone();
  expected["reason"] = json!("SoC run failed");
  if state["marker"] != expected {
    return Err("board and host incident records differ".into());
  }
  if state["gfp"].as_str().is_none_or(|s| s.trim().is_empty())
    || state["pool"].as_array().is_none_or(Vec::is_empty)
    || ["before", "after"]
      .iter()
      .any(|&k| result[k]["pool_used"] != state["pool"] || result[k]["gfp"] != state["gfp"])
  {
    return Err("device allocations differ from the pre-incident baseline".into());
  }
  let earlier: Vec<String> = match result["diagnostic"].get("kernel_faults") {
    Some(events) => serde_json::from_value(events.clone())?,
    None => vec![],
  };
  if !health::recovered_storage_event(&earlier) {
    return Err("unrecognized historical storage event".into());
  }
  let events: Vec<String> = serde_json::from_value(result["kernel_faults"].clone())?;
  let raw: Vec<String> = serde_json::from_value(result["faults"].clone())?;
  if raw.len() != 1
    || events.len() != 1
    || record["kernel_faults"] != result["kernel_faults"]
    || recorded_hang(&raw[0], true)? != recorded_hang(&events[0], false)?
  {
    return Err("expected a single matching NP hang".into());
  }
  let before = fs::read_to_string(board_dir.join("kernel-before-child.log"))?;
  let delayed = fs::read_to_string(board_dir.join("kernel-delayed.log"))?;
  let now = state["kernel"]
    .as_str()
    .ok_or("missing current kernel history")?;
  if !health::complete(&before)
    || !delayed.starts_with(&before)
    || !delayed.ends_with('\n')
    || !now.starts_with(&delayed)
    || !now.ends_with('\n')
    || health::occurrences(&before) != earlier
  {
    return Err("missing or discontinuous kernel history".into());
  }
  let mut all = earlier;
  all.extend(events);
  if health::occurrences(&delayed) != all || health::occurrences(now) != all {
    return Err("unrecognized kernel event before watchdog operation".into());
  }
  Ok(())
}

pub fn confirm_reboot(old: &Value, new: &Value) -> Result<()> {
  require_idle(new)?;
  let log = new["kernel"].as_str().ok_or("new kernel log missing")?;
  if old["boot"] == new["boot"]
    || old["marker"] != new["marker"]
    || !health::complete(log)
    || !health::occurrences(log).is_empty()
  {
    return Err("invalid boot transition or dirty new kernel".into());
  }
  Ok(())
}

pub fn current_receipt(receipt: &Value, now: f64) -> bool {
  receipt["timestamp"]
    .as_f64()
    .is_some_and(|t| (0.0..=120.).contains(&(now - t)))
}

pub fn check_message(line: &str) -> Result<()> {
  let (metadata, text) = line.split_once(';').ok_or("malformed kernel record")?;
  let level = metadata
    .split_once(',')
    .ok_or("unknown kernel priority")?
    .0
    .parse::<u32>()?;
  if level & 7 <= 4 || text.is_empty() || text.contains('\0') || health::fault(text) {
    return Err("unsafe kernel activity during watchdog operation".into());
  }
  Ok(())
}

fn checked(packet: &Value, reset: bool) -> Result<Value> {
  let lock = File::open(Path::new(STATE).join(".run.lock"))?;
  if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
    return Err("board is in use".into());
  }
  let limit = libc::rlimit {
    rlim_cur: 0,
    rlim_max: 0,
  };
  if unsafe { libc::setrlimit(libc::RLIMIT_CORE, &limit) } != 0 {
    return Err(io::Error::last_os_error().into());
  }
  // The same cursor spans the final snapshot, sync, remount and register writes.
  let log = health::cursor()?;
  let state = snapshot()?;
  if state["blocked"] != json!([]) {
    eprintln!("{state}");
  }
  require_idle(&state)?;
  if !same_snapshot(&state, &packet["state"]) || state["boot"] != boot_id()? {
    return Err("board changed during inspection".into());
  }
  if reset {
    let record = &packet["incident"];
    let out = Path::new(
      record["remote_output"]
        .as_str()
        .ok_or("missing board incident path")?,
    );
    let id = out
      .file_name()
      .and_then(|s| s.to_str())
      .filter(|s| valid_id(s))
      .ok_or("unknown incident run ID")?;
    if Path::new(STATE).join("runs").join(id) != out
      || out.canonicalize()? != out
      || read(&out.join("result.json"))? != record["final_health"]
    {
      return Err("board incident path differs".into());
    }
    check_incident(
      &state,
      record,
      packet["host_boot_id"].as_str().ok_or("unknown host boot")?,
      out,
    )?;
    let receipt = &packet["inspection"];
    if receipt["boot"] != state["boot"]
      || receipt["host"] != packet["host_boot_id"]
      || receipt["marker"] != *record
    {
      return Err("watchdog inspection does not cover the incident".into());
    }
  }
  #[cfg(target_arch = "riscv64")]
  {
    mmio::verify_or_reset(log, reset)?;
    Ok(json!({"verified":true,"boot":state["boot"]}))
  }
  #[cfg(not(target_arch = "riscv64"))]
  {
    drop(log);
    Err("watchdog operation requires NP101 SoC".into())
  }
}

pub(super) fn dispatch(packet: &Value) -> Result<Value> {
  match packet["action"].as_str() {
    Some("snapshot") => snapshot(),
    Some("inspect") => checked(packet, false),
    Some("reset-once") => checked(packet, true),
    _ => Err("unknown watchdog operation".into()),
  }
}
