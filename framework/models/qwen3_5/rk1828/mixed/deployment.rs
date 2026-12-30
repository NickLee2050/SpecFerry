//! Check the original GNU stat records and the per-core budget before opening
//! the first graph. Neither this check nor a successful plan clears a device hold.
use super::{Result, GIB, GROUPS, VOCABULARY, WIDTH};
use std::collections::BTreeSet;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::Path;

type Files = BTreeSet<String>;

fn files() -> Files {
  let mut files = Files::new();
  let mut add = |graph: &str| {
    files.insert(format!("n1/{graph}/model.rknn"));
    files.insert(format!("n1/{graph}/model.weight"));
  };
  for graph in ["lookup", "head", "embed", "decoder"] {
    add(graph);
  }
  for group in 0..GROUPS {
    add(&format!("causal{group}"));
    for layer in group * 4..group * 4 + 3 {
      add(&format!("front{layer}"));
      add(&format!("tail{layer}"));
    }
  }
  files
}

fn stat_line(root: &Path, name: &str) -> Result<(String, u64)> {
  let info = fs::symlink_metadata(root.join(name))?;
  if !info.is_file() || info.len() == 0 {
    return Err(format!("Missing or invalid deployed file {name}").into());
  }
  let timestamp = info.mtime() as libc::time_t;
  let mut time = std::mem::MaybeUninit::<libc::tm>::uninit();
  let mut buffer = [0u8; 64];
  // Match the deployment's local timezone including any daylight-saving offset.
  let written = unsafe {
    let local = libc::localtime_r(&timestamp, time.as_mut_ptr());
    if local.is_null() {
      return Err("Invalid mixed deployment timestamp".into());
    }
    libc::strftime(
      buffer.as_mut_ptr().cast(),
      buffer.len(),
      c"%Y-%m-%d %H:%M:%S %z".as_ptr(),
      local,
    )
  };
  let (clock, zone) = std::str::from_utf8(&buffer[..written])?
    .rsplit_once(' ')
    .ok_or("Invalid mixed deployment timezone")?;
  Ok((
    format!(
      "{} {clock}.{:09} {zone} {} {name}",
      info.len(),
      info.mtime_nsec(),
      info.ino()
    ),
    info.len(),
  ))
}

fn verify_metadata(root: &Path, record: &Path, mut expected: Files) -> Result<u64> {
  let mut constants = 0;
  for line in fs::read_to_string(record)?.split_terminator('\n') {
    let name = line.rsplit(' ').next().unwrap_or_default();
    if !expected.remove(name) {
      return Err(format!("Unexpected or duplicate path in {}", record.display()).into());
    }
    let (actual, size) = stat_line(root, name)?;
    if line != actual {
      return Err(format!("Mixed package changed since deployment: {name}").into());
    }
    if name.ends_with(".weight") || name == "embedding.bin" {
      if size > GIB - constants {
        return Err("Oversized mixed package constants".into());
      }
      constants += size;
    }
  }
  if !expected.is_empty() {
    return Err("Incomplete mixed package metadata".into());
  }
  Ok(constants)
}

fn budgets(text: &str, weights: u64) -> Result<()> {
  let invalid = "Unverified mixed package weights or constant payload overflow";
  let (prefix, body) = text.trim().split_once('[').ok_or(invalid)?;
  let mut header = prefix.split_ascii_whitespace();
  let reported = header.nth(1);
  if prefix.split_ascii_whitespace().next() != Some("causal")
    || reported.ok_or(invalid)?.parse::<u64>()? != weights
    || header.next().is_some()
    || weights + (2 * (1024 + 128) * WIDTH * 2) as u64 > GIB
  {
    return Err(invalid.into());
  }
  let mut fields = body.strip_suffix(']').ok_or(invalid)?.split(',');
  for core in 0..8 {
    let cost = fields.next().ok_or(invalid)?.trim().parse::<u64>()?;
    let limit = (if core == 0 { 480 } else { 180 }) << 20;
    if cost == 0 || cost > limit {
      return Err(format!("Invalid mixed graph budget for core {core}").into());
    }
  }
  if fields.next().is_some() {
    return Err("Unexpected trailing mixed graph budget".into());
  }
  Ok(())
}

pub(super) fn verify(root: &Path, records: &Path) -> Result<()> {
  let paths = files();
  let mut pending = paths.clone();
  for line in fs::read_to_string(records.join("models.ok"))?.split_terminator('\n') {
    if !line
      .strip_suffix(": OK")
      .is_some_and(|name| pending.remove(name))
    {
      return Err("Unexpected mixed model verification record".into());
    }
  }
  if !pending.is_empty() {
    return Err("Incomplete mixed model deployment verification".into());
  }
  let weights = verify_metadata(root, &records.join("models.meta"), paths)?;
  budgets(&fs::read_to_string(records.join("budget"))?, weights)?;
  let embedding = Files::from(["embedding.bin".to_owned()]);
  if verify_metadata(root, &records.join("embedding.meta"), embedding)?
    != (VOCABULARY * WIDTH * 2) as u64
  {
    return Err("Unexpected mixed embedding size".into());
  }
  Ok(())
}
