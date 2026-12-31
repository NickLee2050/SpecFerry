//! One bounded metadata frame followed by the named regular files in sorted
//! order. Both sides select paths from the inventory, never from a shell command.
use super::parse_json;
use serde_json::Value;
use specferry_inference::Result;
use std::{
  collections::BTreeMap,
  fs::{self, File, OpenOptions},
  io::{self, Read, Write},
  os::unix::fs::OpenOptionsExt,
  path::Path,
};

pub const MAX_FRAME: usize = 32 * 1024 * 1024;
pub type Files = BTreeMap<String, u64>;

pub fn send(output: &mut impl Write, doc: &Value) -> Result<()> {
  let bytes = serde_json::to_vec(doc)?;
  if bytes.len() > MAX_FRAME {
    return Err("oversized NP101 protocol frame".into());
  }
  output.write_all(&(bytes.len() as u32).to_be_bytes())?;
  output.write_all(&bytes)?;
  Ok(())
}

pub fn receive(input: &mut impl Read) -> Result<Value> {
  let mut size = [0; 4];
  input.read_exact(&mut size)?;
  let size = u32::from_be_bytes(size) as usize;
  if size > MAX_FRAME {
    return Err("oversized NP101 protocol frame".into());
  }
  let mut bytes = vec![0; size];
  input.read_exact(&mut bytes)?;
  parse_json(&bytes)
}

fn path(root: &Path, name: &str) -> Result<std::path::PathBuf> {
  if name.contains(['\r', '\n', '\t', '\\', '\0'])
    || name.split('/').any(|part| matches!(part, "" | "." | ".."))
  {
    return Err("invalid payload name".into());
  }
  let path = root.join(name);
  let mut dir = root.to_owned();
  for part in name.split('/').take(name.split('/').count() - 1) {
    dir.push(part);
    if dir.is_symlink() {
      return Err("linked parent in NP101 transfer".into());
    }
  }
  Ok(path)
}

pub fn write_files(root: &Path, files: &Files, writer: &mut impl Write) -> Result<()> {
  for (name, &bytes) in files {
    let file = File::options()
      .read(true)
      .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
      .open(path(root, name)?)?;
    let metadata = file.metadata()?;
    if !metadata.is_file()
      || metadata.len() != bytes
      || io::copy(&mut file.take(bytes), writer)? != bytes
    {
      return Err(format!("source changed during transfer: {name}").into());
    }
  }
  writer.flush()?;
  Ok(())
}

pub fn read_files(
  root: &Path,
  files: &Files,
  reader: &mut impl Read,
  executable: impl Fn(&str) -> bool,
) -> Result<()> {
  read_checked_files(root, files, reader, executable, || Ok(()))
}

pub(super) fn read_checked_files(
  root: &Path,
  files: &Files,
  reader: &mut impl Read,
  executable: impl Fn(&str) -> bool,
  mut check: impl FnMut() -> Result<()>,
) -> Result<()> {
  let mut data = vec![0u8; 1 << 20];
  for (name, &bytes) in files {
    check()?;
    let path = path(root, name)?;
    fs::create_dir_all(path.parent().ok_or("missing payload directory")?)?;
    let mut file = OpenOptions::new()
      .write(true)
      .create_new(true)
      .mode(if executable(name) { 0o700 } else { 0o600 })
      .open(&path)?;
    let mut left = bytes;
    while left > 0 {
      let size = left.min(data.len() as u64) as usize;
      reader
        .read_exact(&mut data[..size])
        .map_err(|e| format!("incomplete transfer: {name}: {e}"))?;
      // An SSH read can stall. Recheck before committing any subsequent block.
      check()?;
      file.write_all(&data[..size])?;
      left -= size as u64;
    }
    check()?;
    file.sync_all()?;
  }
  if reader.read(&mut [0])? != 0 {
    return Err("unexpected trailing payload".into());
  }
  Ok(())
}

pub fn available(root: &Path) -> Result<u64> {
  use std::os::unix::ffi::OsStrExt;
  let path = std::ffi::CString::new(root.as_os_str().as_bytes())?;
  let mut stat = std::mem::MaybeUninit::uninit();
  if unsafe { libc::statvfs(path.as_ptr(), stat.as_mut_ptr()) } != 0 {
    return Err(io::Error::last_os_error().into());
  }
  let stat = unsafe { stat.assume_init() };
  if stat.f_flag & libc::ST_RDONLY != 0 {
    return Err("read-only filesystem".into());
  }
  Ok(stat.f_bavail.saturating_mul(stat.f_frsize))
}
