//! Advisory locks use stable files. Atomically replaced snapshots must never own a lock.
use std::{
  fs::{self, File, OpenOptions},
  io::{self, Write},
  os::{fd::AsRawFd, unix::fs::OpenOptionsExt},
  path::Path,
};

pub(crate) fn exclusive(file: &File, flags: i32) -> io::Result<()> {
  // The open descriptor owns the lock until its final close.
  if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | flags) } != 0 {
    return Err(io::Error::last_os_error());
  }
  Ok(())
}

pub fn lock(path: &Path, wait: bool) -> io::Result<File> {
  let f = OpenOptions::new()
    .mode(0o600)
    .create(true)
    .append(true)
    .custom_flags(libc::O_NOFOLLOW)
    .open(path)?;
  exclusive(&f, if wait { 0 } else { libc::LOCK_NB })?;
  Ok(f)
}

pub(crate) fn atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
  let parent = path.parent().ok_or(io::Error::other("Missing parent"))?;
  let tmp = parent.join(format!(
    ".write-{}-{}",
    std::process::id(),
    time::OffsetDateTime::now_utc().unix_timestamp_nanos()
  ));
  let mut file = OpenOptions::new()
    .mode(0o600)
    .create_new(true)
    .write(true)
    .open(&tmp)?;
  file.write_all(bytes)?;
  file.sync_all()?;
  fs::rename(tmp, path)?;
  File::open(parent)?.sync_all()
}
