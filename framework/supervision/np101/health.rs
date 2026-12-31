//! NP101 kernel event matching, complete snapshots and continuous log cursor.
use regex::Regex;
use serde_json::{json, Value};
use specferry_inference::Result;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom};
use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::LazyLock;

pub const POOL: &str = "/sys/kernel/debug/gc/meminfo";
pub const GFP: &str = "/sys/kernel/debug/allocators/gfp/usage";

static FAULT: LazyLock<Regex> = LazyLock::new(|| {
  Regex::new(concat!(
    r"(?i)NP.*hang|EDMA.*timeout|\bBUG:|\bOops:|unable to handle|general protection fault|",
    r"invalid opcode|soft lockup|Hardware Error|GPU DRV CONFIG|Stop driver to keep scene|",
    r"mmc\d+:.*Timeout waiting for hardware(?: (?:cmd|data))? interrupt|EXT4-fs error|",
    r"out of memory|I/O error|kernel panic",
  ))
  .unwrap()
});
static STORAGE: LazyLock<Regex> = LazyLock::new(|| {
  Regex::new(r"(?i)(?:\bmmc(?:blk)?\d+(?:p\d+)?\b|\bsdhci\w*|\bEXT4-fs\b|\bJBD2\b)").unwrap()
});
static FAILED: LazyLock<Regex> = LazyLock::new(|| {
  Regex::new(r"(?i)\b(?:errors?|failed|abort(?:ed|ing)?|timed out|timeout)\b").unwrap()
});
static HEADER: LazyLock<Regex> =
  LazyLock::new(|| Regex::new(r"^\d{4}-\d{2}-\d{2}T\S+\s+\S+\s+kernel:").unwrap());

pub fn fault(text: &str) -> bool {
  if FAULT.is_match(text) {
    return true;
  }
  // A normal ext4 remount advertises its policy. In an SD register dump
  // "Timeout: 0x..." is a register value, not a second incident.
  STORAGE.is_match(text)
    && FAILED.is_match(
      &text
        .to_ascii_lowercase()
        .replace("errors=remount-ro", "")
        .replace("timeout: 0x", ""),
    )
}

pub fn complete(log: &str) -> bool {
  static BANNER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\[ *0\.000000\] Linux version \S+").unwrap());
  BANNER.is_match(log) && log.ends_with('\n')
}

pub fn kernel() -> Result<String> {
  let mut dmesg = Command::new("/bin/dmesg");
  // BusyBox omits timeout on the SoC. The alarm survives exec and only affects
  // this child. Use async-signal-safe calls between fork and exec.
  unsafe {
    dmesg.pre_exec(|| {
      let mut set = std::mem::zeroed();
      if libc::sigemptyset(&mut set) != 0
        || libc::sigaddset(&mut set, libc::SIGALRM) != 0
        || libc::sigprocmask(libc::SIG_UNBLOCK, &set, std::ptr::null_mut()) != 0
        || libc::signal(libc::SIGALRM, libc::SIG_DFL) == libc::SIG_ERR
      {
        return Err(io::Error::last_os_error());
      }
      libc::alarm(5);
      Ok(())
    });
  }
  let output = dmesg.output()?;
  if !output.status.success() || !output.stderr.is_empty() {
    return Err(
      format!(
        "dmesg unavailable: {}",
        String::from_utf8_lossy(&output.stderr)
      )
      .into(),
    );
  }
  let log = String::from_utf8(output.stdout)?;
  if !complete(&log) {
    return Err("incomplete NP101 kernel history".into());
  }
  Ok(log)
}

pub fn storage() -> Result<()> {
  // An ext4 error count can survive a reboot into a clean kernel log.
  if fs::read_to_string("/sys/fs/ext4/mmcblk0p2/errors_count")?.trim() != "0"
    || super::wire::available(Path::new("/"))? == 0
  {
    return Err("NP101 root filesystem has errors or no free space".into());
  }
  Ok(())
}

pub fn recovered_storage_event(events: &[String]) -> bool {
  // The only documented exception is one previously reviewed TF timeout.
  static OLD_TIMEOUT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\[\s*\d+\.\d{6}\] mmc0: Timeout waiting for hardware cmd interrupt\.$").unwrap()
  });
  events.is_empty() || events.len() == 1 && OLD_TIMEOUT.is_match(&events[0])
}

pub fn occurrences(log: &str) -> Vec<String> {
  let mut prefix = "";
  let mut events = Vec::new();
  for line in log.lines() {
    let header = HEADER.find(line);
    if let Some(found) = header {
      prefix = found.as_str();
    }
    if fault(line) {
      events.push(if header.is_some() || prefix.is_empty() {
        line.to_owned()
      } else {
        format!("{prefix} {}", line.trim())
      });
    }
  }
  events
}

/// Only exact occurrences, including the timestamp and multiplicity, may be acknowledged.
pub fn partition(events: Vec<String>, known: &[String]) -> (Vec<String>, Vec<String>) {
  let mut remaining = BTreeMap::new();
  for event in known {
    *remaining.entry(event.as_str()).or_insert(0usize) += 1;
  }
  events.into_iter().partition(|event| {
    if let Some(n) = remaining.get_mut(event.as_str()) {
      if *n > 0 {
        *n -= 1;
        return false;
      }
    }
    true
  })
}

pub fn new_faults(log: &str, known: &[String]) -> Vec<String> {
  partition(occurrences(log), known).0
}

pub fn cursor() -> Result<File> {
  let mut log = OpenOptions::new()
    .read(true)
    .custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW)
    .open("/dev/kmsg")?;
  let meta = log.metadata()?;
  if !meta.file_type().is_char_device() || meta.rdev() != libc::makedev(1, 11) {
    return Err("unexpected kernel log device".into());
  }
  log.seek(SeekFrom::End(0))?;
  Ok(log)
}

/// EPIPE indicates dropped records. EOF is also unsafe on a live kernel cursor.
pub fn drain(
  log: &mut impl Read,
  buffer: &mut [u8],
  max: usize,
  mut observe: impl FnMut(&str) -> Result<()>,
) -> Result<bool> {
  for _ in 0..max {
    match log.read(buffer) {
      Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(true),
      Err(e) => return Err(e.into()),
      Ok(0) => return Err("unexpected end of kernel log".into()),
      Ok(n) => observe(std::str::from_utf8(&buffer[..n])?)?,
    }
  }
  Ok(false)
}

pub fn each_process(mut visit: impl FnMut(u32, &Path) -> io::Result<()>) -> Result<()> {
  for entry in fs::read_dir("/proc")? {
    let entry = entry?;
    if let Ok(pid) = entry.file_name().to_string_lossy().parse() {
      match visit(pid, &entry.path()) {
        Err(e) if e.kind() == io::ErrorKind::NotFound || e.raw_os_error() == Some(libc::ESRCH) => {}
        other => other?,
      }
    }
  }
  Ok(())
}

pub fn holds(path: &Path, devices: &[&str]) -> io::Result<bool> {
  for fd in fs::read_dir(path.join("fd"))? {
    let target: PathBuf = match fs::read_link(fd?.path()) {
      Ok(path) => path,
      Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
      Err(e) => return Err(e),
    };
    if devices.iter().any(|name| Path::new(name) == target) {
      return Ok(true);
    }
  }
  Ok(false)
}

pub fn owners() -> Result<Vec<u32>> {
  let mut pids = Vec::new();
  each_process(|pid, path| {
    if holds(path, &["/dev/galcore"])? {
      pids.push(pid);
    }
    Ok(())
  })?;
  Ok(pids)
}

pub fn used(pool: &str) -> Result<Vec<String>> {
  static USED: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?m)^\s+Used\s*:\s*(\d+)").unwrap());
  let used: Vec<_> = USED
    .captures_iter(pool)
    .map(|row| row[1].to_owned())
    .collect();
  if used.is_empty() {
    return Err("unknown NP101 pool usage".into());
  }
  Ok(used)
}

pub fn system_pool(pool: &str) -> Result<u64> {
  static SYSTEM: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)POOL SYSTEM:.*?Total\s*:\s*(\d+)").unwrap());
  Ok(SYSTEM.captures(pool).ok_or("missing SYSTEM pool")?[1].parse()?)
}

pub fn snapshot() -> Result<Value> {
  let memory = fs::read_to_string("/proc/meminfo")?;
  let free: u64 = memory
    .lines()
    .find_map(|l| l.strip_prefix("MemAvailable:"))
    .and_then(|s| s.split_whitespace().next())
    .ok_or("missing MemAvailable")?
    .parse()?;
  let pool = fs::read_to_string(POOL)?;
  let gfp = fs::read_to_string(GFP)?;
  if gfp.trim().is_empty() {
    return Err("missing GFP usage".into());
  }
  let mut time = std::mem::MaybeUninit::uninit();
  if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, time.as_mut_ptr()) } != 0 {
    return Err(io::Error::last_os_error().into());
  }
  let time = unsafe { time.assume_init() };
  Ok(json!({
    "monotonic_seconds":time.tv_sec as f64 + time.tv_nsec as f64 * 1e-9,
    "mem_available_kib":free, "pool_used":used(&pool)?, "pool":pool, "gfp":gfp
  }))
}
