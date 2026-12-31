//! Linux process guard. The policy adapter handles device health and deployment integrity.
//! Keep the watchdog independent of policy callbacks, filesystem writes and even a blocked exec.
mod process;

use process::{launch, nonblocking, now, setup, Child};
use serde_json::{json, Value};
use std::ffi::{OsStr, OsString};
use std::fs::{self, File};
use std::io::{self, Error, ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicI32, Ordering};

static INTERRUPTED: AtomicI32 = AtomicI32::new(0);

struct Options {
  output: PathBuf,
  preparation: Option<f64>,
  execution: f64,
  cwd: PathBuf,
  command: Vec<OsString>,
}

fn seconds(value: &OsStr) -> io::Result<f64> {
  value
    .to_str()
    .and_then(|v| v.parse::<f64>().ok())
    .filter(|v| v.is_finite())
    .ok_or_else(|| Error::other("invalid supervisor budget"))
}

impl Options {
  fn parse(mut args: Vec<OsString>) -> io::Result<Self> {
    let prep = seconds(&args[1])?;
    let preparation = (prep != -1.).then_some(prep);
    let execution = seconds(&args[2])?;
    let limit = seconds(&args[3])?;
    if limit != 300. && limit != 600. {
      return Err(Error::other("unsupported execution limit"));
    }
    if (limit == 600. && preparation.is_none()) || execution <= 0. || execution > limit {
      return Err(Error::other(
        "invalid supervisor execution budget or command",
      ));
    }
    if preparation.is_some() && (prep <= 0. || prep > 240.) {
      return Err(Error::other("invalid supervisor preparation budget"));
    }
    if args[5] != "--" {
      return Err(Error::other("missing supervisor command separator"));
    }
    Ok(Self {
      output: PathBuf::from(&args[0]),
      preparation,
      execution,
      cwd: PathBuf::from(&args[4]),
      command: args.split_off(6),
    })
  }
}

fn publish(path: &Path, value: &Value) -> io::Result<()> {
  let temporary = path.with_extension("json.tmp");
  fs::write(&temporary, format!("{value}\n"))?;
  fs::rename(temporary, path)
}

fn observe_ready(
  pipe: &mut File,
  record: &mut Vec<u8>,
  started: f64,
  deadline: f64,
) -> io::Result<Option<f64>> {
  let mut buffer = [0; 128];
  match pipe.read(&mut buffer) {
    Ok(count) => record.extend_from_slice(&buffer[..count]),
    Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => {
      return Ok(None)
    }
    Err(e) => return Err(e),
  }
  if record.len() > 64 {
    return Err(Error::other(
      "invalid model readiness notification: oversized record",
    ));
  }
  if !record.contains(&b'\n') {
    return Ok(None);
  }
  let timestamp = std::str::from_utf8(record)
    .ok()
    .and_then(|s| s.trim().parse::<f64>().ok())
    .filter(|&t| t >= started && t <= deadline && t <= now())
    .ok_or_else(|| Error::other("invalid model readiness notification: invalid timestamp"))?;
  Ok(Some(timestamp))
}

struct Run {
  child: Child,
  started: f64,
  phase: &'static str,
  ready: Option<f64>,
  evidence: Value,
}

impl Run {
  fn monitor(&mut self, options: &Options) -> io::Result<Option<String>> {
    // A single bounded write on a nonblocking pipe. Only the policy owner publishes this file.
    nonblocking(libc::STDOUT_FILENO)?;
    let initial = format!("{}\n", self.evidence);
    let sent = unsafe { libc::write(libc::STDOUT_FILENO, initial.as_ptr().cast(), initial.len()) };
    if sent != initial.len() as isize {
      return Err(Error::other(
        "cannot publish child identity to policy owner",
      ));
    }
    let mut deadline = self.started + options.preparation.unwrap_or(options.execution);
    let mut ready = Vec::new();
    let mut control = Vec::new();
    let mut stop = libc::pollfd {
      fd: libc::STDIN_FILENO,
      events: libc::POLLIN,
      revents: 0,
    };
    loop {
      let exited = self.child.poll()?;
      if self.phase == "preparation" {
        if let Some(t) = observe_ready(&mut self.child.ready, &mut ready, self.started, deadline)? {
          self.ready = Some(t);
          self.evidence["ready_monotonic_seconds"] = json!(t);
          self.evidence["preparation_seconds"] = json!(t - self.started);
          deadline = t + options.execution;
          self.phase = "inference";
        }
      }
      let signal = INTERRUPTED.load(Ordering::Relaxed);
      if signal != 0 {
        return Ok(Some(format!("supervisor interrupted by signal {signal}")));
      }
      if now() >= deadline {
        return Ok(Some(format!("{} deadline expired", self.phase)));
      }
      if exited {
        return Ok(None);
      }
      let mut buffer = [0u8; 1024];
      let count = unsafe { libc::read(stop.fd, buffer.as_mut_ptr().cast(), buffer.len()) };
      if count == 0 {
        return Ok(Some("policy owner closed stop channel".into()));
      }
      if count < 0 {
        let error = Error::last_os_error();
        if !matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) {
          return Err(error);
        }
      } else {
        control.extend_from_slice(&buffer[..count as usize]);
        if control.len() > 4096 {
          return Ok(Some("invalid policy stop notification".into()));
        }
        if let Some(end) = control.iter().position(|&b| b == b'\n') {
          return Ok(Some(if end == 0 {
            "policy requested stop".into()
          } else {
            String::from_utf8_lossy(&control[..end]).into_owned()
          }));
        }
      }
      if unsafe { libc::poll(&mut stop, 1, 20) } < 0 {
        let error = Error::last_os_error();
        if error.kind() != ErrorKind::Interrupted {
          return Err(error);
        }
      }
    }
  }
}

fn supervise(options: Options) -> io::Result<()> {
  setup()?;
  let (child, started, wall) = launch(&options)?;
  let mut evidence = json!({
    "child_start_monotonic_seconds": started,
    "child_start_wall_seconds": wall,
    "child_started": true, "child_pid": child.pid,
    "supervisor_implementation": "rust", "stop_reason": null,
    "actions": [], "remaining_processes": [],
  });
  let phase = if let Some(prep) = options.preparation {
    evidence["preparation_limit_seconds"] = json!(prep);
    evidence["inference_limit_seconds"] = json!(options.execution);
    "preparation"
  } else {
    "child"
  };
  let mut run = Run {
    child,
    started,
    phase,
    ready: None,
    evidence,
  };
  let mut reason = run.monitor(&options).unwrap_or_else(|error| {
    run.evidence["error"] = json!(error.to_string());
    Some(error.to_string())
  });
  let stopped_at = now();
  let Run {
    mut child,
    phase,
    ready,
    mut evidence,
    ..
  } = run;
  if let Err(error) = child.release(&mut evidence) {
    evidence["error"] = json!(error.to_string());
    reason.get_or_insert_with(|| error.to_string());
  }
  if evidence.get("spawn_error").is_some() {
    reason = Some("model exec failed".into());
  } else if phase == "preparation" && reason.is_none() && child.exit == Some(0) {
    reason = Some("model readiness not reported".into());
  }
  let finished = now();
  evidence["exit"] = json!(child.exit);
  evidence["child_seconds"] = json!(finished - started);
  if let Some(t) = ready {
    evidence["post_ready_child_seconds"] = json!(finished - t);
  }
  if let Some(reason) = reason {
    evidence["stop_reason"] = json!(reason);
    let watchdog = json!({"expired_at": stopped_at, "child_pid": child.pid, "phase": phase});
    publish(&options.output.join("watchdog.json"), &watchdog)?;
  }
  publish(&options.output.join("child.json"), &evidence)
}

fn main() -> ExitCode {
  let args = std::env::args_os().skip(1).collect::<Vec<_>>();
  if args.first().is_some_and(|s| s == "np101") {
    if let Err(error) = specferry_supervise::np101::board::execute(&args[1..]) {
      eprintln!("{error}");
      return ExitCode::FAILURE;
    }
    return ExitCode::SUCCESS;
  }
  if args.len() < 7 {
    eprintln!("usage: specferry_supervise OUTPUT PREPARATION EXECUTION LIMIT CWD -- COMMAND...");
    return ExitCode::from(2);
  }
  if let Err(error) = Options::parse(args).and_then(supervise) {
    eprintln!("{error}");
    return ExitCode::FAILURE;
  }
  ExitCode::SUCCESS
}

#[test]
fn enforce_protocol_budgets_even_without_policy_adapter() {
  let accepts = |prep, execution, limit| {
    let args = [".", prep, execution, limit, ".", "--", "true"];
    Options::parse(args.into_iter().map(OsString::from).collect()).is_ok()
  };
  assert!(accepts("-1", "300", "300"));
  assert!(accepts("240", "600", "600"));
  assert!(!accepts("-1", "300", "600"));
  assert!(!accepts("241", "1", "300"));
  assert!(!accepts("1", "601", "600"));
  assert!(!accepts("0", "1", "300"));
  assert!(!accepts("-1", "NaN", "300"));
}
