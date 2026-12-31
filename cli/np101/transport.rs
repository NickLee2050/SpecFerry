//! Fixed SSH operations with bounded IO. No package-supplied program names,
//! shell payloads or archive extraction. Lost submission replies are never retried.
use serde_json::Value;
use specferry_inference::Result;
use specferry_supervise::np101::{
  package::Package,
  parse_json,
  policy::{check_host, deployment},
  wire::{self, Files},
  SUPERVISOR,
};
use std::{
  fs::{self, File},
  io::{self, Read, Write},
  os::unix::fs::MetadataExt,
  path::Path,
  process::{Command, Stdio},
};

pub struct Response {
  pub code: Option<i32>,
  pub body: Vec<u8>,
  pub errors: Vec<u8>,
  pub upload_error: Option<String>,
}

impl Response {
  pub fn checked(&self) -> Result<()> {
    if self.code != Some(0) || self.upload_error.is_some() {
      return Err(
        format!(
          "NP101 transport {:?}: {} {}",
          self.code,
          String::from_utf8_lossy(&self.errors),
          self.upload_error.as_deref().unwrap_or("")
        )
        .into(),
      );
    }
    Ok(())
  }

  pub fn json(&self) -> Result<Value> {
    self.checked()?;
    parse_json(&self.body)
  }

  pub fn log(&self, path: &Path) -> Result<()> {
    let mut log = File::create_new(path)?;
    log.write_all(&self.body)?;
    log.write_all(&self.errors)?;
    if let Some(error) = &self.upload_error {
      writeln!(log, "{error}")?;
    }
    log.sync_all()?;
    Ok(())
  }
}

fn ssh(
  host: &str,
  command: &str,
  seconds: u32,
  output: Option<File>,
  send: impl FnOnce(&mut dyn Write) -> Result<()> + Send,
) -> Result<Response> {
  check_host(host)?;
  let mut child = Command::new("timeout")
    .args([
      "-k",
      "3",
      &seconds.to_string(),
      "ssh",
      "-4",
      "-T",
      "-o",
      "BatchMode=yes",
      "-o",
      "ConnectTimeout=8",
      "-o",
      "ConnectionAttempts=1",
      "-o",
      "ProxyCommand=none",
      "-o",
      "StrictHostKeyChecking=yes",
      "-o",
      "UpdateHostKeys=no",
      host,
      command,
    ])
    .stdin(Stdio::piped())
    .stdout(output.map_or_else(Stdio::piped, Stdio::from))
    .stderr(Stdio::piped())
    .spawn()?;
  let mut stdin = child.stdin.take().ok_or("missing SSH input pipe")?;
  // Drain both return streams while uploading. Timeout kills the local SSH
  // process only. A submitted board worker retains its own deadline.
  std::thread::scope(|scope| {
    let writer = scope.spawn(move || send(&mut stdin).map_err(|e| e.to_string()));
    let output = child.wait_with_output()?;
    let upload_error = writer
      .join()
      .map_err(|_| "NP101 transfer worker panicked")?
      .err();
    Ok(Response {
      code: output.status.code(),
      body: output.stdout,
      errors: output.stderr,
      upload_error,
    })
  })
}

fn temporary_launcher(action: &str, bytes: u64) -> Result<String> {
  if !matches!(action, "stage" | "watchdog") || !(20..=128 << 20).contains(&bytes) {
    return Err("invalid transient NP101 helper".into());
  }
  // The board's BusyBox has wc but no stat. Count only the supervisor ELF.
  // Split the exact-length ELF and framed request on an executable tmpfs.
  // Unlink both before exec, preserving their descriptors and no TF-card files.
  Ok(format!(
    r#"set -eu
umask 077
base=$(awk '$3=="tmpfs" && $4 !~ /noexec/ && $4 ~ /(^|,)rw(,|$)/ {{
  if ($2=="/run") {{base=$2; exit}}
  if ($2=="/tmp" || $2=="/dev/shm") base=$2
}} END {{print base}}' /proc/mounts)
test -n "$base"
d=$(mktemp -d "$base/np101.XXXXXX")
trap 'rm -f "$d/all" "$d/guard" "$d/request"; rmdir "$d"' EXIT
cat > "$d/all"
head -c {bytes} "$d/all" > "$d/guard"
tail -c +{first} "$d/all" > "$d/request"
test "$(wc -c < "$d/guard")" -eq {bytes}
chmod 500 "$d/guard"
exec 8<"$d/request" 9<"$d/guard"
rm "$d/all" "$d/request" "$d/guard"
rmdir "$d"
trap - EXIT
exec /proc/self/fd/9 np101 {action} <&8"#,
    first = bytes + 1
  ))
}

pub fn temporary(
  host: &str,
  binary: &Path,
  action: &str,
  packet: &Value,
  seconds: u32,
) -> Result<Response> {
  let mut file = File::open(binary)?;
  let meta = file.metadata()?;
  let bytes = meta.len();
  if !meta.is_file() || meta.mode() & 0o111 == 0 {
    return Err("missing SoC supervisor".into());
  }
  let mut header = [0; 20];
  file.read_exact(&mut header)?;
  if &header[..7] != b"\x7fELF\x02\x01\x01" || header[18..] != [243, 0] {
    return Err("expected RISC-V ELF64 SoC supervisor".into());
  }
  let command = temporary_launcher(action, bytes)?;
  ssh(host, &command, seconds, None, move |mut input| {
    input.write_all(&header)?;
    if io::copy(&mut file, input)? != bytes - 20 {
      return Err("supervisor changed during transfer".into());
    }
    wire::send(&mut input, packet)
  })
}

fn command(remote: &Path, package: &Package, action: &str) -> Result<String> {
  deployment(remote)?;
  if !matches!(
    action,
    "upload" | "verify" | "submit" | "status" | "collect" | "accept"
  ) {
    return Err("unsupported board request".into());
  }
  let path = remote.join(SUPERVISOR);
  let bytes = package.manifest.files[SUPERVISOR].bytes;
  Ok(format!(
    r#"set -eu
test "$(readlink -f {path})" = "{path}" && test -f {path} && test -x {path} &&
  test "$(wc -c < {path})" -eq {bytes} || exit 78
exec {path} np101 {action}"#,
    path = path.display()
  ))
}

pub struct Remote<'a> {
  pub host: &'a str,
  pub remote: &'a Path,
  pub package: &'a Package,
}

fn upload_timeout_seconds(bytes: u64) -> u32 {
  // The 100 Mbps link sustained about 5 MiB/s with SSH and TF-card writes.
  // Budget 3 MiB/s plus setup and final verification, independently of inference.
  let seconds = 60 + bytes.div_ceil(3 << 20);
  seconds.clamp(300, 1800) as u32
}

impl Remote<'_> {
  pub fn call(&self, action: &str, packet: &Value, seconds: u32) -> Result<Response> {
    let cmd = command(self.remote, self.package, action)?;
    ssh(self.host, &cmd, seconds, None, |mut input| {
      wire::send(&mut input, packet)
    })
  }

  pub fn upload(&self, packet: &Value, files: &Files) -> Result<(Value, u64)> {
    let cmd = command(self.remote, self.package, "upload")?;
    // Staging already sent the supervisor and excluded any reused directories.
    let bytes = files.values().sum();
    let seconds = upload_timeout_seconds(bytes);
    let response = ssh(self.host, &cmd, seconds, None, |mut input| {
      wire::send(&mut input, packet)?;
      wire::write_files(&self.package.root, files, &mut input)
    })?;
    let receipt = response.json().map_err(|error| {
      format!("NP101 upload failed ({bytes} bytes, {seconds} s limit): {error}")
    })?;
    Ok((receipt, bytes))
  }

  pub fn collect(&self, packet: &Value, staging: &Path) -> Result<()> {
    fs::create_dir(staging)?;
    let archive = staging.with_extension("transfer");
    let file = File::create_new(&archive)?;
    let cmd = command(self.remote, self.package, "collect")?;
    ssh(self.host, &cmd, 90, Some(file), |mut input| {
      wire::send(&mut input, packet)
    })?
    .checked()?;
    let mut file = File::open(&archive)?;
    let files: Files = serde_json::from_value(wire::receive(&mut file)?)?;
    let size = files
      .values()
      .try_fold(0u64, |n, &k| n.checked_add(k))
      .ok_or("evidence too large")?;
    if !files.contains_key("result.json")
      || size > file.metadata()?.len()
      || wire::available(staging)? < size.saturating_add(64 << 20)
    {
      return Err("missing result or insufficient evidence storage".into());
    }
    wire::read_files(staging, &files, &mut file, |_| false)?;
    specferry_supervise::np101::read(&staging.join("result.json"))?;
    fs::remove_file(archive)?;
    Ok(())
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn upload_timeout_scales_with_remaining_payload_and_stays_bounded() {
    assert_eq!(upload_timeout_seconds(720 << 20), 300);
    assert_eq!(upload_timeout_seconds((720 << 20) + 1), 301);
    assert_eq!(upload_timeout_seconds(2_312_104_971), 795);
    assert_eq!(upload_timeout_seconds(u64::MAX), 1800);
  }

  #[test]
  fn launcher_only_accepts_bounded_operations_and_parses_as_posix_shell() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("launcher");
    for action in ["watchdog", "stage"] {
      let script = temporary_launcher(action, 500)?;
      // dash evaluates the -c argument despite -n. Use a real script file.
      fs::write(&path, &script)?;
      assert!(Command::new("sh").arg("-n").arg(&path).status()?.success());
      assert!(script.contains("tail -c +501"));
    }
    assert!(temporary_launcher("watchdog && exit 0", 500).is_err());
    assert!(temporary_launcher("stage", 19).is_err());
    assert!(temporary_launcher("stage", (128 << 20) + 1).is_err());
    Ok(())
  }

  #[test]
  fn interrupted_upload_never_accepts_a_partial_response() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("partial.log");
    let response = Response {
      code: Some(0),
      body: b"{}".to_vec(),
      errors: b"stderr".to_vec(),
      upload_error: Some("interrupted".into()),
    };
    assert!(response.json().is_err());
    response.log(&path)?;
    assert_eq!(fs::read_to_string(&path)?, "{}stderrinterrupted\n");
    assert!(response.log(&path).is_err());
    Ok(())
  }
}
