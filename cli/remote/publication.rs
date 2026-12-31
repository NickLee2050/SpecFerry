//! Reconnect without resubmitting the compiler. Its original attempt must have finished
//! verification and atomic publication, including the reservation release.
use super::{check_name, ssh};
use crate::common::Query;
use std::{fs::File, path::Path, time::Duration};

const LOOKUP: &str = r#"set -euo pipefail
base="$HOME/models/SpecFerry"
job="$base/jobs"
pkg="$base/packages/$1"
shopt -s nullglob
records=("$job/$1"-????????)
(( ${#records[@]} == 1 )) || { echo unresolved; exit; }
dir=${records[0]}
[[ -d "$dir" && ! -L "$dir" && -s "$dir/job.sh" ]] || { echo unresolved; exit; }
cmp -s - "$dir/job.sh" || { echo mismatch; exit; }
if [[ ! -s "$dir/status" || -f "$job/reservations/${dir##*/}.claim" ]]; then
  echo unresolved
elif [[ $(cat "$dir/status") != 0 ]]; then
  echo failed
elif [[ -d "$pkg" && ! -L "$pkg" && -s "$pkg/payload.tsv" && -s "$dir/verified" ]] &&
     cmp -s "$dir/files" "$dir/manifest" && [[ ! -s "$dir/special" ]]; then
  echo published
else
  echo mismatch
fi"#;

fn outcome(response: &[u8]) -> Query<bool> {
  match response {
    b"published\n" => Ok(true),
    b"unresolved\n" => Ok(false),
    b"failed\n" => Err("Remote compiler recorded failure. Inspect the original attempt.".into()),
    _ => Err("Cannot match this attempt to a verified publication".into()),
  }
}

pub(crate) fn published(key: &str, script: &Path) -> Query<bool> {
  check_name(key)?;
  let command = shlex::try_quote(LOOKUP).map_err(|e| e.to_string())?;
  let output = ssh()
    .args([
      "-o",
      "ServerAliveInterval=15",
      "-o",
      "ServerAliveCountMax=2",
    ])
    .arg(format!("bash -c {command} -- {key}"))
    .stdin(File::open(script).map_err(|e| e.to_string())?)
    .output()
    .map_err(|e| e.to_string())?;
  if !output.status.success() {
    return if output.status.code() == Some(255) {
      Ok(false)
    } else {
      Err(format!("Remote verification failed: {}", output.status))
    };
  }
  outcome(&output.stdout)
}

pub(super) fn after_disconnect(key: &str, script: &Path) -> Query<bool> {
  for delay in [30, 120, 300] {
    std::thread::sleep(Duration::from_secs(delay));
    if published(key, script)? {
      return Ok(true);
    }
  }
  Ok(false)
}

#[test]
fn a_disconnect_is_not_a_failed_or_successful_build() {
  assert_eq!(outcome(b"unresolved\n"), Ok(false));
  assert_eq!(outcome(b"published\n"), Ok(true));
  for response in ["failed\n", "mismatch\n", "", "published\nother\n"] {
    assert!(outcome(response.as_bytes()).is_err());
  }
}
