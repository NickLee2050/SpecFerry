//! Publish only a verified Cargo executable. Never run the old or newly built CLI.
use super::{Mode, Path, Query};
use std::{
  fs::{self, File},
  io::{self, ErrorKind},
  os::fd::AsRawFd,
  os::unix::fs::{symlink, PermissionsExt},
};

pub(super) fn lock(root: &Path) -> io::Result<File> {
  let dir = File::open(root.join("build"))?;
  // The lock covers Cargo and the final link change, including cross builds.
  if unsafe { libc::flock(dir.as_raw_fd(), libc::LOCK_EX) } != 0 {
    return Err(io::Error::last_os_error());
  }
  Ok(dir)
}

const PUBLISHED: &str = "intermediate/specferry";

fn current(root: &Path) -> io::Result<bool> {
  let build = root.join("build");
  let linked = match fs::read_link(build.join("specferry")) {
    Ok(link) if link.as_os_str() == PUBLISHED => true,
    Err(e) if e.kind() == ErrorKind::NotFound => false,
    _ => {
      return Err(io::Error::other(
        "Refusing to replace an unexpected build/specferry",
      ))
    }
  };
  match build.join(PUBLISHED).symlink_metadata() {
    Ok(m) if linked && m.is_file() => Ok(true),
    Err(e) if e.kind() == ErrorKind::NotFound => Ok(linked),
    _ => Err(io::Error::other("Unexpected CLI publication target")),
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
  current(root).map_err(|e| e.to_string())?;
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

// Cargo tests can relink the CLI before their assertions run. Publish a separate inode
// so a failed build or test cannot replace the executable used by a new process.
pub(super) fn publish(root: &Path) -> io::Result<()> {
  let src = Mode::Release.cli_path(root);
  let dst = root.join("build").join(PUBLISHED);
  let metadata = src.symlink_metadata()?;
  if !metadata.is_file() || metadata.permissions().mode() & 0o111 == 0 || src.canonicalize()? != src
  {
    return Err(io::Error::other("Expected a regular executable"));
  }
  let linked = current(root)?;
  let mut pending = tempfile::NamedTempFile::new_in(dst.parent().unwrap())?;
  let mut input = File::open(&src)?;
  if io::copy(&mut input, &mut pending)? != metadata.len() {
    return Err(io::Error::other("Truncated CLI executable"));
  }
  pending.as_file().set_permissions(metadata.permissions())?;
  let pending = pending.into_temp_path();
  if linked {
    pending.persist(&dst).map_err(|e| e.error)?;
  } else {
    pending.persist_noclobber(&dst).map_err(|e| e.error)?;
    if let Err(e) = symlink(PUBLISHED, root.join("build/specferry")) {
      fs::remove_file(dst)?;
      return Err(e);
    }
  }
  Ok(())
}

#[test]
fn cli_publication_preserves_unknown_entries() -> io::Result<()> {
  use serde_json::json;
  use std::os::unix::fs::MetadataExt;
  let tmp = tempfile::tempdir()?;
  let root = tmp.path().canonicalize()?;
  let entry = root.join("build/specferry");
  let release = Mode::Release.cli_path(&root);
  let debug = Mode::Debug.cli_path(&root);
  fs::create_dir_all(release.parent().unwrap())?;
  assert!(publish(&root).is_err());
  assert!(!current(&root)?);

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
  assert!(!current(&root)?);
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

  symlink(Mode::Debug.cli_link(), &entry)?;
  assert!(check_build(&root, Mode::Debug).is_err());
  assert!(publish(&root).is_err());
  assert_eq!(fs::read_link(&entry)?, Mode::Debug.cli_link());
  Ok(())
}
