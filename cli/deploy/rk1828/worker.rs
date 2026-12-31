//! A private, synchronous channel per Python process. Native library output goes to stderr.
use super::Task;
use serde_json::{json, Value};
use specferry_inference::Result;
use std::io::{BufRead, BufReader, Write};
use std::os::fd::OwnedFd;
use std::os::unix::{net::UnixStream, process::CommandExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::time::Duration;

pub(super) struct Worker {
  root: PathBuf,
  session: Option<Session>,
  next: u64,
  pub(super) starts: usize,
}

struct Session {
  key: Value,
  child: Child,
  pipe: BufReader<UnixStream>,
}

impl Drop for Session {
  fn drop(&mut self) {
    let _ = self.pipe.get_mut().shutdown(std::net::Shutdown::Write);
    // Let normal Python shutdown flush logs and release library resources.
    for delay in [1, 5, 25, 100, 250, 500] {
      if matches!(self.child.try_wait(), Ok(Some(_))) {
        return;
      }
      std::thread::sleep(Duration::from_millis(delay));
    }
    // Also reap a still-running reference helper if its parent broke the protocol.
    unsafe {
      libc::kill(-(self.child.id() as i32), libc::SIGKILL);
    }
    let _ = self.child.wait();
  }
}

impl Worker {
  pub(super) fn new(root: &Path) -> Self {
    Self {
      root: root.to_owned(),
      session: None,
      next: 0,
      starts: 0,
    }
  }

  pub(super) fn convert(&mut self, args: Value) -> Result<Value> {
    // Isolate native compiler state from both prior conversions and live reference models.
    let mut worker = Self::new(&self.root);
    let result = worker.call("common.compiler", args);
    self.starts += worker.starts;
    result
  }

  pub(super) fn call(&mut self, module: &'static str, args: Value) -> Result<Value> {
    let key = json!([module, args["checkpoint"], args["threads"]]);
    if self.session.as_ref().is_none_or(|s| s.key != key) {
      self.session.take();
      self.session = Some(Session::open(&self.root, key)?);
      self.starts += 1;
    }
    self.next += 1;
    let response = self
      .session
      .as_mut()
      .unwrap()
      .request(self.next, module, args);
    if response.is_err() {
      self.session.take();
    }
    response
  }
}

impl Session {
  fn open(root: &Path, key: Value) -> Result<Self> {
    let (parent, child) = UnixStream::pair()?;
    let timeout = Some(Duration::from_secs(3600));
    parent.set_read_timeout(timeout)?;
    parent.set_write_timeout(timeout)?;
    let process =
      Command::new(std::env::var_os("SPECFERRY_EXPORT_PYTHON").unwrap_or_else(|| "python3".into()))
        .args(["-I", "-B", "-u"])
        .env("HF_HUB_OFFLINE", "1")
        .arg(root.join("tools/deploy/export/rk1828/worker.py"))
        .stdin(OwnedFd::from(child.try_clone()?))
        .stdout(OwnedFd::from(child))
        .process_group(0)
        .spawn()?;
    Ok(Self {
      key,
      child: process,
      pipe: BufReader::new(parent),
    })
  }

  fn request(&mut self, id: u64, module: &str, args: Value) -> Result<Value> {
    let mut outgoing = json!({"module":module,"args":args});
    loop {
      outgoing["version"] = json!(1);
      outgoing["id"] = json!(id);
      writeln!(self.pipe.get_mut(), "{outgoing}")?;
      let mut line = String::new();
      self.pipe.read_line(&mut line)?;
      if !line.ends_with('\n') {
        return Err("Incomplete Python worker response".into());
      }
      let mut reply: Value = serde_json::from_str(&line)?;
      if reply["version"] != 1 || reply["id"] != id {
        return Err("Mismatched Python worker response".into());
      }
      if let Some(error) = reply["error"].as_str() {
        return Err(error.to_owned().into());
      }
      if let Some(v) = reply.get_mut("result") {
        return Ok(v.take());
      }
      let callback = reply["callback"].take();
      if module != "qwen4.attention"
        || callback["task"] != "graph"
        || callback["request"]["action"] != "attention"
      {
        return Err("Unexpected Python worker callback".into());
      }
      let result = serde_json::from_value::<Task>(callback)?.native();
      outgoing = match result {
        Ok(v) => json!({"result":v}),
        Err(e) => json!({"error":e.to_string()}),
      };
    }
  }
}
