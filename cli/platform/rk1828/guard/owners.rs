//! Observe transient status readers, never exempt them from the final holder check.
use super::{require, CARDS};
use std::{
  collections::{BTreeMap, BTreeSet},
  fs,
  io::{Error, ErrorKind, Result},
  path::Path,
  process::{Command, Output},
  thread,
  time::{Duration, Instant},
};

const SMI: &str = "/usr/bin/rknn-smi";
const SERVICE: &str = "0::/system.slice/firefly_temp_control.service";

fn stat(pid: u32) -> Result<(u32, u64)> {
  let bytes = fs::read(format!("/proc/{pid}/stat"))?;
  let text = String::from_utf8_lossy(&bytes);
  // comm can itself contain spaces or a closing parenthesis.
  let (prefix, tail) = text
    .rsplit_once(") ")
    .ok_or_else(|| Error::other("malformed stat"))?;
  require(
    prefix.starts_with(&format!("{pid} (")),
    "invalid PID record",
  )?;
  let mut fields = tail.split_ascii_whitespace();
  let ppid = fields
    .nth(1)
    .and_then(|s| s.parse().ok())
    .ok_or_else(|| Error::other("missing parent"))?;
  let start = fields
    .nth(17)
    .and_then(|s| s.parse().ok())
    .filter(|&n| n > 0)
    .ok_or_else(|| Error::other("invalid start time"))?;
  Ok((ppid, start))
}

fn executable(pid: u32, exe: &str) -> Result<bool> {
  Ok(fs::read_link(format!("/proc/{pid}/exe"))?.as_os_str() == exe)
}

fn reader(pid: u32) -> Result<Option<u64>> {
  if !executable(pid, SMI)? {
    return Ok(None);
  }
  let (mut parent, started) = stat(pid)?;
  let args = fs::read(format!("/proc/{pid}/cmdline"))?;
  if args != b"rknn-smi\0info\0" && args != b"/usr/bin/rknn-smi\0info\0" {
    return Ok(None);
  }
  let group = fs::read_to_string(format!("/proc/{pid}/cgroup"))?;
  let mut ok = group.lines().any(|line| line == SERVICE);
  if !ok {
    for _ in 0..3 {
      if executable(parent, "/usr/bin/watch")? {
        ok = true;
        break;
      }
      parent = stat(parent)?.0;
    }
  }
  if !ok {
    return Ok(None);
  }
  require(
    stat(pid)?.1 == started && executable(pid, SMI)?,
    "reader identity changed",
  )?;
  Ok(Some(started))
}

fn gone(e: &Error) -> bool {
  e.kind() == ErrorKind::NotFound || e.raw_os_error() == Some(libc::ESRCH)
}

fn observe(seen: &mut BTreeMap<u32, u64>) -> Result<()> {
  for entry in fs::read_dir("/proc")? {
    let Ok(pid) = entry?.file_name().to_string_lossy().parse::<u32>() else {
      continue;
    };
    match reader(pid) {
      Ok(Some(start)) => require(
        seen.insert(pid, start).is_none_or(|old| old == start),
        "reader PID changed during observation",
      )?,
      Ok(None) => (),
      Err(e) if gone(&e) => (),
      Err(e) => return Err(e),
    }
  }
  Ok(())
}

fn parse_fuser(devices: &[String], output: Output) -> Result<BTreeSet<u32>> {
  let err = String::from_utf8(output.stderr).map_err(Error::other)?;
  let out = String::from_utf8(output.stdout).map_err(Error::other)?;
  eprint!("{err}");
  if output.status.code() == Some(1) && out.trim().is_empty() && err.trim().is_empty() {
    return Ok(BTreeSet::new());
  }
  require(
    output.status.success()
      && err.lines().all(|line| {
        let Some((name, flags)) = line.rsplit_once(':') else {
          return false;
        };
        devices.iter().any(|device| device == name)
          && flags.chars().all(|c| " cFefrm.\t".contains(c))
      }),
    "fuser failed or reported unexpected diagnostics",
  )?;
  let mut owners = BTreeSet::new();
  for token in out.split_whitespace() {
    require(
      !token.starts_with('0') && token.bytes().all(|c| c.is_ascii_digit()),
      "invalid PID",
    )?;
    owners.insert(token.parse::<u32>().map_err(Error::other)?);
  }
  require(!owners.is_empty(), "empty fuser owner list")?;
  Ok(owners)
}

pub(super) fn snapshot(devices: &[String], proxies: &BTreeSet<u32>) -> Result<()> {
  require(
    unsafe { libc::geteuid() } == 0,
    "fuser needs visibility into all device holders",
  )?;
  let expected = CARDS.map(|s| format!("/dev/pcie-rkep-{s}"));
  require(
    expected.iter().all(|s| devices.contains(s))
      && devices.iter().all(|s| {
        expected.contains(s) || matches!(s.as_str(), "/dev/dri/card1" | "/dev/dri/renderD129")
      }),
    "expected all RK1828 device paths",
  )?;
  for attempt in 0..5 {
    let mut seen = BTreeMap::new();
    observe(&mut seen)?;
    let result = thread::scope(|scope| -> Result<Output> {
      let scan = scope.spawn(|| {
        Command::new("/usr/bin/timeout")
          .args(["--signal=KILL", "5", "/usr/bin/fuser"])
          .args(devices)
          .env_clear()
          .env("LC_ALL", "C")
          .output()
      });
      while !scan.is_finished() {
        observe(&mut seen)?;
        thread::sleep(Duration::from_millis(2));
      }
      scan
        .join()
        .map_err(|_| Error::other("owner scan aborted"))?
    })?;
    let owners = parse_fuser(devices, result)?;
    observe(&mut seen)?;
    if &owners == proxies {
      return Ok(());
    }
    require(proxies.is_subset(&owners), "missing proxy")?;
    let extra: Vec<_> = owners.difference(proxies).copied().collect();
    for &pid in &extra {
      let started = seen
        .get(&pid)
        .ok_or_else(|| Error::other(format!("unknown owner {pid}")))?;
      match reader(pid) {
        Ok(time) => require(time == Some(*started), "reader identity changed")?,
        Err(e) if gone(&e) => (),
        Err(e) => return Err(e),
      }
      eprintln!("telemetry {pid} {started}");
    }
    let until = Instant::now() + Duration::from_millis(700);
    while attempt < 4 && Instant::now() < until {
      if !extra
        .iter()
        .any(|pid| Path::new(&format!("/proc/{pid}")).exists())
      {
        break;
      }
      thread::sleep(Duration::from_millis(20));
    }
  }
  Err(Error::other(
    "status queries still holding devices after five samples",
  ))
}

#[test]
fn only_fuser_access_modes_are_diagnostics() {
  use std::os::unix::process::ExitStatusExt;
  let devices = [format!("/dev/pcie-rkep-{}", CARDS[0])];
  let parse = |flags: &str| {
    parse_fuser(
      &devices,
      Output {
        stdout: b"  2000 2001 2001".to_vec(),
        stderr: format!("{}: {flags}\n", devices[0]).into_bytes(),
        status: std::process::ExitStatus::from_raw(0),
      },
    )
  };
  assert_eq!(parse("Fm").unwrap(), BTreeSet::from([2000, 2001]));
  assert!(parse("permission denied").is_err());
}
