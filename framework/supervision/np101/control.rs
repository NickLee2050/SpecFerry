//! Policy owns only the notification pipe. The independent guard owns the
//! deadline, ready pipe, child process group and bounded release.
use super::{read, save};
use serde_json::{json, Value};
use specferry_inference::Result;
use std::ffi::OsString;
use std::fs::File;
use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
pub struct Deadlines {
  pub preparation: Option<u32>,
  pub execution: u32,
  pub maximum: u32,
}

impl Deadlines {
  pub fn validate(self) -> Result<Self> {
    if self.preparation.is_some_and(|p| !(1..=240).contains(&p))
      || !(1..=self.maximum).contains(&self.execution)
      || !(self.maximum == 300 || self.maximum == 600 && self.preparation.is_some())
    {
      return Err("invalid NP101 deadline".into());
    }
    Ok(self)
  }
}

fn nonblocking(pipe: &impl AsRawFd) -> io::Result<()> {
  let fd = pipe.as_raw_fd();
  let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
  if flags < 0 || unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
    return Err(io::Error::last_os_error());
  }
  Ok(())
}

fn watch(
  child: &mut Child,
  out: &Path,
  monitor: &mut impl FnMut() -> Result<Option<String>>,
) -> Result<()> {
  let mut pipe = child
    .stdout
    .take()
    .ok_or("missing guard notification pipe")?;
  nonblocking(&pipe)?;
  let mut prefix = Vec::new();
  let mut started = false;
  let mut block = [0; 4096];
  loop {
    let exited = child.try_wait()?.is_some();
    if !started {
      match pipe.read(&mut block) {
        Ok(n) => prefix.extend_from_slice(&block[..n]),
        Err(e)
          if matches!(
            e.kind(),
            io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
          ) => {}
        Err(e) => return Err(e.into()),
      }
      if prefix.len() > 4096 {
        return Err("oversized guard start record".into());
      }
      if prefix.contains(&b'\n') {
        let record: Value = serde_json::from_slice(&prefix)?;
        if record["child_started"] != true || record["child_pid"].as_u64().is_none() {
          return Err("invalid guard start record".into());
        }
        save(&out.join("child-start.json"), &record)?;
        started = true;
      }
    }
    if exited {
      return Ok(());
    }
    if let Some(reason) = monitor()? {
      let mut pipe = child.stdin.take().ok_or("missing guard stop pipe")?;
      nonblocking(&pipe)?;
      let mut line = reason.replace(['\r', '\n'], " ").into_bytes();
      line.truncate(2000);
      line.push(b'\n');
      match pipe.write_all(&line) {
        Ok(()) => {}
        Err(e)
          if matches!(
            e.kind(),
            io::ErrorKind::BrokenPipe | io::ErrorKind::WouldBlock
          ) => {}
        Err(e) => return Err(e.into()),
      }
      break;
    }
    std::thread::sleep(Duration::from_millis(50));
  }
  Ok(())
}

pub fn supervise(
  guard: &mut Command,
  out: &Path,
  cwd: &Path,
  command: &[OsString],
  limits: Deadlines,
  mut monitor: impl FnMut() -> Result<Option<String>>,
) -> Result<Value> {
  let limits = limits.validate()?;
  let path = out.join("child.json");
  if command.is_empty() || path.try_exists()? {
    return Err("missing command or stale child record".into());
  }
  let mut child = guard
    .arg(out)
    .arg(
      limits
        .preparation
        .map(|x| x.to_string())
        .unwrap_or_else(|| "-1".into()),
    )
    .arg(limits.execution.to_string())
    .arg(limits.maximum.to_string())
    .arg(cwd)
    .arg("--")
    .args(command)
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(File::create_new(out.join("supervisor-native.log"))?)
    .spawn()
    .inspect_err(|e| {
      let record = json!({"child_started":false,"error":e.to_string()});
      if let Err(io) = save(&path, &record) {
        eprintln!("cannot save spawn error: {io}");
      }
    })?;
  let watch_result = watch(&mut child, out, &mut monitor);
  // EOF also stops the model after policy failure, interrupted IO or panic.
  drop(child.stdin.take());
  let start = Instant::now();
  let status = loop {
    if let Some(status) = child.try_wait()? {
      break status;
    }
    if start.elapsed() >= Duration::from_secs(12) {
      // Do not kill this guard. An uninterruptible model must remain identifiable.
      unsafe {
        libc::kill(child.id() as i32, libc::SIGTERM);
      }
      return Err("guard failed to finish bounded release".into());
    }
    std::thread::sleep(Duration::from_millis(20));
  };
  if !path.try_exists()? {
    let start = super::optional(&out.join("child-start.json"))?;
    save(
      &path,
      &json!({"start":start,"error":"guard exited without child evidence"}),
    )?;
  }
  watch_result?;
  let evidence = read(&path)?;
  if !status.success() || evidence.get("exit").is_none() {
    return Err("independent supervisor failed".into());
  }
  Ok(evidence)
}
