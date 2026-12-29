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
