//! Linux primitives for one supervised process group.
use super::{Options, INTERRUPTED};
use libc::{pid_t, SIGKILL, SIGTERM};
use serde_json::{json, Value};
use std::ffi::CString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Error, ErrorKind, Read};
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::os::unix::{ffi::OsStrExt, fs::OpenOptionsExt};
use std::ptr;
use std::sync::atomic::Ordering;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

extern "C" fn on_signal(signal: i32) {
  INTERRUPTED.store(signal, Ordering::Relaxed);
}

pub fn now() -> f64 {
  // CLOCK_MONOTONIC matches the ready timestamp emitted by the model and the adapter.
  let mut t: libc::timespec = unsafe { std::mem::zeroed() };
  assert_eq!(
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) },
    0
  );
  t.tv_sec as f64 + t.tv_nsec as f64 * 1e-9
}

pub fn nonblocking(fd: RawFd) -> io::Result<()> {
  unsafe {
    let flags = libc::fcntl(fd, libc::F_GETFL);
    if flags < 0 || libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) < 0 {
      return Err(Error::last_os_error());
    }
  }
  Ok(())
}

pub fn setup() -> io::Result<()> {
  unsafe {
    let owner = libc::getppid();
    let mut handler: libc::sigaction = std::mem::zeroed();
    handler.sa_sigaction = on_signal as *const () as libc::sighandler_t;
    libc::sigemptyset(&mut handler.sa_mask);
    if libc::sigaction(SIGTERM, &handler, ptr::null_mut()) != 0
      || libc::sigaction(libc::SIGINT, &handler, ptr::null_mut()) != 0
      || libc::signal(libc::SIGPIPE, libc::SIG_IGN) == libc::SIG_ERR
      || libc::prctl(libc::PR_SET_PDEATHSIG, SIGTERM) != 0
    {
      return Err(Error::last_os_error());
    }
    if owner == 1 || libc::getppid() != owner {
      return Err(Error::other("supervisor policy owner disappeared"));
    }
  }
  nonblocking(libc::STDIN_FILENO)
}

fn pipe() -> io::Result<(File, File)> {
  let mut fds = [-1; 2];
  unsafe {
    if libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) != 0 {
      return Err(Error::last_os_error());
    }
    let ends = (File::from_raw_fd(fds[0]), File::from_raw_fd(fds[1]));
    nonblocking(fds[0])?;
    Ok(ends)
  }
}

pub struct Child {
  pub pid: pid_t,
  pub exit: Option<i32>,
  pub ready: File,
  exec: File,
  released: bool,
}

pub fn launch(options: &Options) -> io::Result<(Child, f64, f64)> {
  let (ready, notify) = pipe()?;
  let (exec, failure) = pipe()?;
  let input = File::open("/dev/null")?;
  let log = OpenOptions::new()
    .write(true)
    .create(true)
    .truncate(true)
    .mode(0o600)
    .open(options.output.join("native.log"))?;
  let cwd = CString::new(options.cwd.as_os_str().as_bytes())?;
  let args = options
    .command
    .iter()
    .map(|s| CString::new(s.as_bytes()))
    .collect::<Result<Vec<_>, _>>()?;
  let mut argv = args.iter().map(|s| s.as_ptr()).collect::<Vec<_>>();
  argv.push(ptr::null());
  let fd = notify.as_raw_fd();
  // Single-threaded, single-use guard. Prepare all allocations and environment before fork.
  unsafe {
    if options.preparation.is_some() {
      std::env::set_var("SPECFERRY_READY_FD", fd.to_string());
    } else {
      std::env::remove_var("SPECFERRY_READY_FD");
    }
  }
  let guard = unsafe { libc::getpid() };
  let started = now();
  let wall = SystemTime::now()
    .duration_since(UNIX_EPOCH)
    .map_err(Error::other)?
    .as_secs_f64();
  // Command::spawn can block until exec. The watchdog must instead start at fork.
  let pid = unsafe { libc::fork() };
  if pid < 0 {
    return Err(Error::last_os_error());
  }
  if pid == 0 {
    unsafe {
      // A stop can arrive before exec resets the inherited supervisor handlers.
      // Replay that signal rather than running an already cancelled command.
      libc::signal(SIGTERM, libc::SIG_DFL);
      libc::signal(libc::SIGINT, libc::SIG_DFL);
      let pending = INTERRUPTED.load(Ordering::Relaxed);
      if pending != 0 {
        libc::raise(pending);
        libc::_exit(128 + pending);
      }
      if libc::setsid() >= 0
        && libc::prctl(libc::PR_SET_PDEATHSIG, SIGKILL) == 0
        && libc::getppid() == guard
        && libc::dup2(input.as_raw_fd(), 0) >= 0
        && libc::dup2(log.as_raw_fd(), 1) >= 0
        && libc::dup2(log.as_raw_fd(), 2) >= 0
        && libc::chdir(cwd.as_ptr()) == 0
        && (options.preparation.is_none() || libc::fcntl(fd, libc::F_SETFD, 0) == 0)
      {
        libc::execvp(argv[0], argv.as_ptr());
      }
      let code = *libc::__errno_location();
      libc::write(
        failure.as_raw_fd(),
        ptr::addr_of!(code).cast(),
        size_of::<i32>(),
      );
      libc::_exit(127);
    }
  }
  Ok((
    Child {
      pid,
      exit: None,
      ready,
      exec,
      released: false,
    },
    started,
    wall,
  ))
}

fn members(group: pid_t) -> io::Result<Vec<pid_t>> {
  let mut pids = vec![];
  for entry in fs::read_dir("/proc")? {
    let entry = entry?;
    let Ok(pid) = entry.file_name().to_string_lossy().parse::<pid_t>() else {
      continue;
    };
    let stat = match fs::read(entry.path().join("stat")) {
      Ok(data) => data,
      Err(e) if e.kind() == ErrorKind::NotFound || e.raw_os_error() == Some(libc::ESRCH) => {
        continue
      }
      Err(e) => return Err(e),
    };
    // comm may contain spaces, parentheses, non-UTF-8 bytes and newlines.
    let stat = String::from_utf8_lossy(&stat);
    let mut fields = stat
      .rsplit_once(')')
      .ok_or_else(|| Error::other("invalid process stat"))?
      .1
      .split_ascii_whitespace();
    let state = fields.next();
    let pgrp = fields
      .nth(1)
      .and_then(|v| v.parse::<pid_t>().ok())
      .ok_or_else(|| Error::other("invalid process group record"))?;
    if group == pgrp && state != Some("Z") {
      pids.push(pid);
    }
  }
  Ok(pids)
}

impl Child {
  pub fn poll(&mut self) -> io::Result<bool> {
    if self.exit.is_some() {
      return Ok(true);
    }
    let mut status = 0;
    let pid = unsafe { libc::waitpid(self.pid, &mut status, libc::WNOHANG) };
    if pid < 0 {
      let error = Error::last_os_error();
      if error.kind() != ErrorKind::Interrupted {
        return Err(error);
      }
    } else if pid == self.pid {
      self.exit = Some(if libc::WIFSIGNALED(status) {
        -libc::WTERMSIG(status)
      } else {
        libc::WEXITSTATUS(status)
      });
    }
    Ok(self.exit.is_some())
  }

  fn signal(&self, signal: i32) -> io::Result<bool> {
    // The leader may have exited with live descendants, or may not yet have called setsid.
    if unsafe { libc::kill(-self.pid, signal) } == 0 {
      return Ok(true);
    }
    let error = Error::last_os_error();
    if error.raw_os_error() != Some(libc::ESRCH) {
      return Err(error);
    }
    if self.exit.is_some() {
      return Ok(false);
    }
    if unsafe { libc::kill(self.pid, signal) } == 0 {
      return Ok(true);
    }
    let error = Error::last_os_error();
    if error.raw_os_error() != Some(libc::ESRCH) {
      return Err(error);
    }
    Ok(false)
  }

  pub fn release(&mut self, evidence: &mut Value) -> io::Result<()> {
    let mut actions = vec![];
    for (signal, name) in [(SIGTERM, "SIGTERM"), (SIGKILL, "SIGKILL")] {
      if self.signal(signal)? {
        actions.push(json!({"signal": name, "monotonic_seconds": now()}));
      }
      if signal == SIGTERM {
        self.signal(libc::SIGCONT)?;
      }
      let until = now() + 3.;
      while !self.poll()? && now() < until {
        std::thread::sleep(Duration::from_millis(10));
      }
    }
    self.released = true;
    evidence["actions"] = json!(actions);
    let mut bytes = [0; size_of::<i32>()];
    match self.exec.read(&mut bytes) {
      Ok(0) => (),
      Ok(n) if n == bytes.len() => {
        evidence["child_started"] = json!(false);
        let error = Error::from_raw_os_error(i32::from_ne_bytes(bytes));
        evidence["spawn_error"] = json!(error.to_string());
      }
      Ok(_) => return Err(Error::other("truncated exec status")),
      Err(e) if e.kind() == ErrorKind::WouldBlock && self.exit.is_none() => (),
      Err(e) => return Err(e),
    }
    let until = now() + 3.;
    loop {
      let remaining = members(self.pid)?;
      if remaining.is_empty() || now() >= until {
        evidence["remaining_processes"] = json!(remaining);
        return Ok(());
      }
      std::thread::sleep(Duration::from_millis(10));
    }
  }
}

impl Drop for Child {
  fn drop(&mut self) {
    if !self.released {
      let _ = self.signal(SIGKILL);
      let _ = self.poll();
    }
  }
}
