//! Exercise the real stop pipe and child process group without a board.
use serde_json::Value;
use std::{
  fs,
  io::{BufRead, BufReader, Write},
  process::{Command, Stdio},
};

#[test]
fn stop_and_release() {
  let dir = std::env::temp_dir().join(format!("specferry-guard-{}", std::process::id()));
  fs::create_dir(&dir).unwrap();
  let supervisor = env!("CARGO_BIN_EXE_specferry_supervise");
  let mut child = Command::new(supervisor)
    .arg(&dir)
    .args(["-1", "3", "300", ".", "--", "/bin/sleep", "5"])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .spawn()
    .unwrap_or_else(|error| panic!("Cannot start {supervisor}: {error}"));
  let mut initial = String::new();
  BufReader::new(child.stdout.take().unwrap())
    .read_line(&mut initial)
    .unwrap();
  let start: Value = serde_json::from_str(&initial).unwrap();
  child
    .stdin
    .as_mut()
    .unwrap()
    .write_all(b"test stop\n")
    .unwrap();
  assert!(child.wait().unwrap().success());
  let result: Value = serde_json::from_slice(&fs::read(dir.join("child.json")).unwrap()).unwrap();
  assert_eq!(result["child_pid"], start["child_pid"]);
  assert_eq!(result["stop_reason"], "test stop");
  assert_eq!(result["remaining_processes"], serde_json::json!([]));
  assert!(dir.join("watchdog.json").is_file());
  fs::remove_dir_all(dir).unwrap();
}

use specferry_inference::Result;
use specferry_supervise::np101::{
  control::{supervise, Deadlines},
  read,
};
use std::{ffi::OsString, io, os::fd::FromRawFd, time::Duration};

const GUARD: &str = env!("CARGO_BIN_EXE_specferry_supervise");

fn guard_run(
  prep: &str,
  execution: &str,
  maximum: &str,
  args: &[OsString],
  mode: &str,
) -> Result<Value> {
  let dir = tempfile::tempdir()?;
  let mut guard = Command::new(GUARD)
    .arg(dir.path())
    .args([prep, execution, maximum, ".", "--"])
    .args(args)
    .env("SPEC_TEST_GUARD", mode)
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .spawn()?;
  let input = guard.stdin.take().unwrap();
  let mut first = String::new();
  BufReader::new(guard.stdout.take().unwrap()).read_line(&mut first)?;
  assert!(guard.wait()?.success());
  drop(input);
  let result = read(&dir.path().join("child.json"))?;
  let identity: Value = serde_json::from_str(&first)?;
  assert_eq!(result["child_pid"], identity["child_pid"]);
  assert_eq!(result["remaining_processes"], serde_json::json!([]));
  Ok(result)
}

fn shell(command: &str) -> Vec<OsString> {
  vec!["/bin/sh".into(), "-c".into(), command.into()]
}

#[test]
fn ready_is_private_switches_once_and_is_collected_at_clean_exit() -> Result<()> {
  if let Some(mode) = std::env::var_os("SPEC_TEST_GUARD") {
    let fd: i32 = std::env::var("SPECFERRY_READY_FD")?.parse()?;
    if fd < 3 {
      return Err("invalid notification pipe".into());
    }
    let mut pipe = unsafe { std::fs::File::from_raw_fd(fd) };
    let now = || {
      let mut stamp: libc::timespec = unsafe { std::mem::zeroed() };
      assert_eq!(
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut stamp) },
        0
      );
      stamp.tv_sec as f64 + stamp.tv_nsec as f64 * 1e-9
    };
    match mode.to_str().unwrap() {
      "none" => (),
      "bad" => writeln!(pipe, "NaN")?,
      "late" => std::thread::sleep(Duration::from_secs(5)),
      "ready" => writeln!(pipe, "{}", now())?,
      "repeat" => {
        writeln!(pipe, "{}", now())?;
        for _ in 0..12 {
          std::thread::sleep(Duration::from_millis(50));
          writeln!(pipe, "{}", now())?;
        }
      }
      _ => panic!(),
    }
    return Ok(());
  }
  let args = [
    std::env::current_exe()?.into_os_string(),
    "--exact".into(),
    "ready_is_private_switches_once_and_is_collected_at_clean_exit".into(),
  ];
  let clean = guard_run("1", "0.5", "600", &args, "ready")?;
  assert_eq!(clean["exit"], 0);
  assert!(clean["preparation_seconds"].is_number());
  assert!(clean["post_ready_child_seconds"].is_number());
  assert_eq!(clean["inference_limit_seconds"], 0.5);
  assert!(clean["stop_reason"].is_null());
  let missing = guard_run("1", "1", "300", &args, "none")?;
  assert_eq!(missing["stop_reason"], "model readiness not reported");
  let invalid = guard_run("1", "1", "300", &args, "bad")?;
  assert!(invalid["stop_reason"]
    .as_str()
    .unwrap()
    .contains("invalid timestamp"));
  let pre = guard_run("0.12", "3", "300", &args, "late")?;
  assert_eq!(pre["stop_reason"], "preparation deadline expired");
  assert!(pre["ready_monotonic_seconds"].is_null());
  let repeated = guard_run("1", "0.2", "300", &args, "repeat")?;
  assert_eq!(repeated["stop_reason"], "inference deadline expired");
  assert!(repeated["post_ready_child_seconds"].as_f64().unwrap() < 0.55);
  Ok(())
}

#[test]
fn monitor_stall_cannot_delay_child_deadline_even_on_zero_exit() -> Result<()> {
  let out = tempfile::tempdir()?;
  let limits = Deadlines {
    preparation: None,
    execution: 1,
    maximum: 300,
  };
  let guard = supervise(
    &mut Command::new(GUARD),
    out.path(),
    out.path(),
    &shell("trap 'exit 0' TERM; sleep 9"),
    limits,
    || {
      std::thread::sleep(Duration::from_millis(1700));
      Ok(None)
    },
  )?;
  assert_eq!(guard["stop_reason"], "child deadline expired");
  assert_eq!(guard["exit"], 0);
  assert!(guard["child_seconds"].as_f64().unwrap() < 1.65);
  assert_eq!(guard["remaining_processes"], serde_json::json!([]));
  Ok(())
}

#[test]
fn monitor_stop_error_and_lost_policy_pipe_release_stopped_processes() -> Result<()> {
  for mode in ["stop", "error", "record"] {
    let out = tempfile::tempdir()?;
    if mode == "record" {
      fs::create_dir(out.path().join("child-start.json"))?;
    }
    let limits = Deadlines {
      preparation: None,
      execution: 10,
      maximum: 300,
    };
    let mut seen = false;
    let result = supervise(
      &mut Command::new(GUARD),
      out.path(),
      out.path(),
      &shell("kill -STOP $$; sleep 10"),
      limits,
      || {
        if !seen || mode == "record" {
          seen = true;
          return Ok(None);
        }
        if mode == "error" {
          return Err(io::Error::other("policy IO error").into());
        }
        Ok(Some("kernel fault".into()))
      },
    );
    if mode == "stop" {
      assert_eq!(result?["stop_reason"], "kernel fault");
    } else {
      assert!(result.is_err());
    }
    let record = read(&out.path().join("child.json"))?;
    assert_eq!(record["remaining_processes"], serde_json::json!([]));
    assert!(record["child_seconds"].as_f64().unwrap() < 5.);
    assert!(record["stop_reason"].is_string());
  }
  Ok(())
}

#[test]
fn release_checks_descendants_and_discards_failed_exec() -> Result<()> {
  let descendants = guard_run("-1", "1", "300", &shell("sleep 7 & exit 0"), "")?;
  assert_eq!(descendants["exit"], 0);
  assert!(!descendants["actions"].as_array().unwrap().is_empty());
  let stopped = guard_run("-1", "0.2", "300", &shell("kill -STOP $$; sleep 9"), "")?;
  assert_eq!(stopped["stop_reason"], "child deadline expired");
  let lost = guard_run("-1", "1", "300", &["/absent/test-executable".into()], "")?;
  assert_eq!(lost["child_started"], false);
  assert_eq!(lost["stop_reason"], "model exec failed");
  assert!(lost["spawn_error"].is_string());
  let out = tempfile::tempdir()?;
  let limits = Deadlines {
    preparation: None,
    execution: 1,
    maximum: 300,
  };
  assert!(supervise(
    &mut Command::new("/absent/test-guard"),
    out.path(),
    out.path(),
    &shell("exit 0"),
    limits,
    || Ok(None)
  )
  .is_err());
  assert_eq!(
    read(&out.path().join("child.json"))?["child_started"],
    false
  );
  Ok(())
}
