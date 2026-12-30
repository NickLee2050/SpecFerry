//! Publish only a verified Cargo executable. Never run the old or newly built CLI.
use super::{Mode, Path, Query};
use std::{
  fs::{self, File, OpenOptions},
  io::{self, ErrorKind},
  os::fd::AsRawFd,
  os::unix::fs::{symlink, OpenOptionsExt, PermissionsExt},
};

pub(super) fn lock(root: &Path) -> io::Result<File> {
  let dir = File::open(root.join("build"))?;
  // The lock covers Cargo and the final link change, including legacy entry migration.
  if unsafe { libc::flock(dir.as_raw_fd(), libc::LOCK_EX) } != 0 {
    return Err(io::Error::last_os_error());
  }
  Ok(dir)
}

fn current(root: &Path) -> io::Result<Option<Mode>> {
  match fs::read_link(root.join("build/specferry")) {
    Ok(link) if link.as_os_str() == Mode::Release.cli_link().as_os_str() => Ok(Some(Mode::Release)),
    Ok(link) if link.as_os_str() == Mode::Debug.cli_link().as_os_str() => Ok(Some(Mode::Debug)),
    Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
    _ => Err(io::Error::other(
      "Refusing to replace an unexpected build/specferry",
    )),
  }
}

pub(super) fn check_build(root: &Path, mode: Mode) -> Query<()> {
  let mut path = root.join("build");
  if path.is_symlink() {
    return Err("Refusing to build through a linked build directory".into());
  }
  for component in &mode.cli_link() {
    path.push(component);
    if path.is_symlink() {
      return Err(format!("Refusing to build through {}", path.display()));
    }
  }
  if current(root).map_err(|e| e.to_string())? == Some(Mode::Debug) && mode == Mode::Debug {
    return Err("Publish the Release CLI before rebuilding the legacy Debug entry".into());
  }
  Ok(())
}

// A successful Cargo exit alone could refer to a custom target triple and leave a stale binary.
pub(super) fn check_artifact(output: &[u8], executable: &Path, mode: Mode) -> Query<()> {
  check_cargo(output, executable, mode, false)
}

pub(super) fn check_cargo(
  output: &[u8],
  executable: &Path,
  mode: Mode,
  transferred: bool,
) -> Query<()> {
  let remote = Path::new("aarch64-unknown-linux-gnu")
    .join(mode.directory())
    .join("specferry");
  for line in output.split(|b| *b == b'\n').filter(|s| !s.is_empty()) {
    let event: serde_json::Value = serde_json::from_slice(line).map_err(|e| e.to_string())?;
    if event["reason"] == "compiler-artifact"
      && event["target"]["name"] == "specferry"
      && event["executable"].as_str().is_some_and(|file| {
        let path = Path::new(file);
        if transferred {
          path.ends_with(&remote)
        } else {
          path == executable
        }
      })
      && event["profile"]["test"] == false
      && (mode == Mode::Debug || event["profile"]["opt_level"] == "3")
      && executable
        .metadata()
        .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
      && executable
        .canonicalize()
        .is_ok_and(|path| path == executable)
    {
      return Ok(());
    }
  }
  Err(format!(
    "Missing {} Cargo executable: {}",
    mode.directory(),
    executable.display()
  ))
}

fn replace_legacy(root: &Path, entry: &Path) -> io::Result<()> {
  let debug = Mode::Debug.cli_path(root);
  // Linux refuses a writable descriptor for a running ELF (ETXTBSY). Do not truncate or write.
  // Keep the descriptor until the switch so a second exec cannot race the migration.
  let _idle = match debug.symlink_metadata() {
    Err(e) if e.kind() == ErrorKind::NotFound => None,
    Err(e) => return Err(e),
    Ok(m) if m.is_file() && debug.canonicalize()? == debug => Some(
      OpenOptions::new()
        .write(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(debug)
        .map_err(|e| io::Error::other(format!("Legacy Debug CLI is busy or inaccessible: {e}")))?,
    ),
    _ => return Err(io::Error::other("Unexpected legacy Debug executable")),
  };
  let pending = root.join(format!(
    "build/intermediate/.publish-{}",
    std::process::id()
  ));
  symlink(Mode::Release.cli_link(), &pending)?;
  let result = match current(root) {
    Ok(Some(Mode::Debug)) => fs::rename(&pending, entry),
    _ => Err(io::Error::other("CLI entry changed during migration")),
  };
  if result.is_err() {
    fs::remove_file(pending)?;
  }
  result
}

pub(super) fn publish(root: &Path) -> io::Result<()> {
  let expected = Mode::Release.cli_path(root);
  if !expected.is_file() || expected.canonicalize()? != expected {
    return Err(io::Error::other(
      "Missing or linked default Release executable",
    ));
  }
  let entry = root.join("build/specferry");
  match current(root)? {
    None => symlink(Mode::Release.cli_link(), &entry),
    Some(Mode::Debug) => replace_legacy(root, &entry),
    Some(Mode::Release) => Ok(()),
  }
}

#[test]
fn cli_publication_checks_the_linked_artifact_and_migrates_only_idle_debug() -> io::Result<()> {
  use serde_json::json;
  use std::{env, os::unix::fs::MetadataExt, time::SystemTime};
  // A hard link to this running test exercises ETXTBSY without racing a fresh file's exec.
  let running = env::current_exe()?;
  let nonce = SystemTime::now()
    .duration_since(SystemTime::UNIX_EPOCH)
    .unwrap()
    .as_nanos();
  let root = running
    .parent()
    .unwrap()
    .join(format!("sf-publish-{nonce}"));
  fs::create_dir(&root)?;
  let entry = root.join("build/specferry");
  let release = Mode::Release.cli_path(&root);
  let debug = Mode::Debug.cli_path(&root);
  fs::create_dir_all(release.parent().unwrap())?;
  assert!(publish(&root).is_err());
  assert_eq!(current(&root)?, None);

  fs::write(&release, "release")?;
  fs::set_permissions(&release, fs::Permissions::from_mode(0o700))?;
  let artifact = |path: &Path, level: &str| {
    let message = json!({
      "reason":"compiler-artifact", "target":{"name":"specferry"},
      "executable":path, "profile":{"test":false, "opt_level":level}
    });
    check_artifact(message.to_string().as_bytes(), &release, Mode::Release)
  };
  assert!(artifact(&debug, "3").is_err());
  assert!(artifact(&release, "0").is_err());
  assert!(artifact(&release, "3").is_ok());
  assert_eq!(current(&root)?, None);
  publish(&root)?;
  assert_eq!(fs::read_to_string(&entry)?, "release");
  let ino = entry.symlink_metadata()?.ino();
  publish(&root)?;
  assert_eq!(entry.symlink_metadata()?.ino(), ino);
  fs::remove_file(&entry)?;

  fs::write(&entry, "keep")?;
  assert!(publish(&root).is_err());
  assert_eq!(fs::read_to_string(&entry)?, "keep");
  fs::remove_file(&entry)?;
  symlink("custom", &entry)?;
  assert!(publish(&root).is_err());
  assert_eq!(fs::read_link(&entry)?, Path::new("custom"));
  fs::remove_file(&entry)?;

  fs::create_dir_all(debug.parent().unwrap())?;
  fs::hard_link(&running, &debug)?;
  symlink(Mode::Debug.cli_link(), &entry)?;
  assert!(check_build(&root, Mode::Debug).is_err());
  let result = publish(&root);
  assert!(result.is_err());
  assert_eq!(current(&root)?, Some(Mode::Debug));
  fs::remove_file(&debug)?;
  fs::write(&debug, "idle")?;
  publish(&root)?;
  assert_eq!(current(&root)?, Some(Mode::Release));
  assert!(check_build(&root, Mode::Debug).is_ok());
  assert!(debug.is_file());
  fs::remove_dir_all(&root)
}
