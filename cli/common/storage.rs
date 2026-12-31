//! Advisory locks use stable files. Atomically replaced snapshots must never own a lock.
use rustix::fs::{flock, FlockOperation};
use std::{
  fs::{File, OpenOptions},
  io,
  os::unix::fs::OpenOptionsExt,
  path::Path,
};

pub(crate) fn exclusive(file: &File, wait: bool) -> io::Result<()> {
  // The open descriptor owns the lock until its final close.
  let operation = if wait {
    FlockOperation::LockExclusive
  } else {
    FlockOperation::NonBlockingLockExclusive
  };
  Ok(flock(file, operation)?)
}

pub fn lock(path: &Path, wait: bool) -> io::Result<File> {
  let f = OpenOptions::new()
    .mode(0o600)
    .create(true)
    .append(true)
    .custom_flags(libc::O_NOFOLLOW)
    .open(path)?;
  exclusive(&f, wait)?;
  Ok(f)
}

pub(crate) fn atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
  specferry_inference::artifacts::atomic_write(path, bytes, true)
}

#[test]
fn lock_lives_until_the_last_descriptor_closes() -> io::Result<()> {
  let dir = tempfile::tempdir()?;
  let path = dir.path().join("control.lock");
  let owner = lock(&path, true)?;
  let duplicate = owner.try_clone()?;
  drop(owner);
  assert_eq!(
    lock(&path, false).unwrap_err().kind(),
    io::ErrorKind::WouldBlock
  );
  drop(duplicate);
  drop(lock(&path, false)?);
  Ok(())
}
