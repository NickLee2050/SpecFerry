use crate::common::sha256_file;
use serde_json::Value;
use specferry_inference::Result;
use std::{
  collections::{BTreeMap, BTreeSet},
  fs::{self, File},
  io::Write,
  path::Path,
};

const SUMS: &str = "SHA256SUMS";
const BUNDLE: &str = "bundle.json";

pub(super) fn files(root: &Path) -> Result<BTreeSet<String>> {
  if !root.symlink_metadata()?.is_dir() {
    return Err("Expected a package directory".into());
  }
  fn walk(root: &Path, dir: &Path, names: &mut BTreeSet<String>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
      let entry = entry?;
      let kind = entry.file_type()?;
      let path = entry.path();
      if kind.is_dir() {
        walk(root, &path, names)?;
      } else if kind.is_file() {
        let name = path
          .strip_prefix(root)?
          .to_str()
          .ok_or("Expected UTF-8 filenames")?;
        if name.contains(['\n', '\r', '\\']) {
          return Err("Unsupported manifest filename".into());
        }
        names.insert(name.to_owned());
      } else {
        return Err(format!("Non-regular package entry: {}", path.display()).into());
      }
    }
    Ok(())
  }
  let mut names = BTreeSet::new();
  walk(root, root, &mut names)?;
  Ok(names)
}

pub(crate) fn transfer_identity(dir: &Path) -> Result<String> {
  let sums = dir.join(SUMS);
  if !dir.symlink_metadata()?.is_dir() || !sums.symlink_metadata()?.is_file() {
    return Err("Expected a remote package with a regular SHA256SUMS".into());
  }
  digest(&sums)
}

fn digest(path: &Path) -> Result<String> {
  sha256_file(path).map_err(|e| format!("Could not hash {}: {e}", path.display()).into())
}

pub(super) type Checksums = BTreeMap<String, String>;

fn checksums(dir: &Path) -> Result<Checksums> {
  let path = dir.join(SUMS);
  if !path.symlink_metadata()?.is_file() {
    return Err("Expected a regular SHA256SUMS".into());
  }
  let mut sums = Checksums::new();
  for line in fs::read_to_string(path)?.lines() {
    let (sha, name) = line.split_once("  ").ok_or("Malformed SHA256SUMS")?;
    let name = name.strip_prefix("./").unwrap_or(name);
    if sha.len() != 64
      || !sha
        .bytes()
        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
      || name.contains(['\r', '\\'])
      || name.split('/').any(|part| matches!(part, "" | "." | ".."))
      || sums.insert(name.into(), sha.into()).is_some()
    {
      return Err(format!("Invalid or repeated SHA256SUMS entry: {name}").into());
    }
  }
  Ok(sums)
}

/// Authenticate metadata before it can affect placement. Only access caller-selected
/// paths here, never an arbitrary path supplied by a manifest.
pub(super) fn verified(dir: &Path, names: &[&str]) -> Result<Checksums> {
  let sums = checksums(dir)?;
  for &name in names {
    let path = dir.join(name);
    if !path.symlink_metadata()?.is_file() || sums.get(name) != Some(&digest(&path)?) {
      return Err(format!("Unverified package entry: {}", path.display()).into());
    }
  }
  Ok(sums)
}

pub(super) fn write(dir: &Path) -> Result<usize> {
  write_checked(dir, &Checksums::new())
}

pub(super) fn write_checked(dir: &Path, expected: &Checksums) -> Result<usize> {
  write_overlay(dir, expected, Checksums::new())
}

/// A compact context patch carries only replacement files. Its manifest describes
/// the complete destination, so the patch alone cannot pass full verification.
pub(super) fn write_overlay(
  dir: &Path,
  expected: &Checksums,
  mut base: Checksums,
) -> Result<usize> {
  let names = files(dir)?;
  if expected.keys().any(|name| !names.contains(name)) {
    return Err("Missing inherited package entry".into());
  }
  if !base.is_empty() && names.iter().any(|name| !base.contains_key(name)) {
    return Err("Missing base package entry for patch".into());
  }
  for name in &names {
    let sha = digest(&dir.join(name))?;
    if expected.get(name).is_some_and(|old| old != &sha) {
      return Err(format!("Digest mismatch: {name}").into());
    }
    base.insert(name.clone(), sha);
  }
  let mut sums = File::create_new(dir.join(SUMS))?;
  for (name, sha) in base {
    writeln!(sums, "{sha}  {name}")?;
  }
  sums.sync_all()?;
  Ok(names.len())
}

pub(super) fn verify(dir: &Path) -> Result<usize> {
  let mut pending = files(dir)?;
  let count = pending.len().saturating_sub(1);
  let sums = pending.remove(SUMS);
  let bundle = pending.remove(BUNDLE);
  if count == 0 || sums == bundle {
    return Err("Expected one manifest and nonempty payload".into());
  }
  let mut check = |name: &str, expected: &str, size: Option<u64>| -> Result<()> {
    // Only entries actually visited by walk are readable, including for untrusted manifests.
    if !pending.remove(name) {
      return Err(format!("Unknown or repeated path: {name}").into());
    }
    let path = dir.join(name);
    if let Some(bytes) = size {
      if fs::metadata(&path)?.len() != bytes {
        return Err(format!("Size mismatch: {name}").into());
      }
    }
    if digest(&path)? != expected {
      return Err(format!("Digest mismatch: {name}").into());
    }
    Ok(())
  };
  if sums {
    for (name, sha) in checksums(dir)? {
      check(&name, &sha, None)?;
    }
  } else {
    let doc: Value = serde_json::from_reader(File::open(dir.join(BUNDLE))?)?;
    if doc["schema_version"] != 1 || doc["target"] != "np101-soc-riscv64" {
      return Err("Unsupported NP101 package".into());
    }
    if doc.get("verified_prefill_cache").is_some() {
      return Err("Retired NP101 Verify cache".into());
    }
    let mut total = 0u64;
    for (name, file) in doc["files"].as_object().ok_or("Missing payload")? {
      if matches!(
        name.as_str(),
        "model/verified-prefill-cache.txt" | "model/cache-producer.bin"
      ) || name.starts_with("model/verify-cache/")
      {
        return Err("Retired NP101 Verify cache".into());
      }
      let bytes = file["bytes"].as_u64().ok_or("Missing size")?;
      check(
        name,
        file["sha256"].as_str().ok_or("Missing digest")?,
        Some(bytes),
      )?;
      total = total.checked_add(bytes).ok_or("Payload size overflow")?;
      if file["executable"]
        .as_bool()
        .ok_or("Missing executable flag")?
      {
        use std::os::unix::fs::PermissionsExt;
        if fs::metadata(dir.join(name))?.permissions().mode() & 0o111 == 0 {
          return Err(format!("Missing executable permission: {name}").into());
        }
      }
    }
    if doc["payload_bytes"].as_u64() != Some(total) {
      return Err("Incorrect NP101 payload size".into());
    }
  }
  if !pending.is_empty() {
    return Err("Unlisted package files".into());
  }
  Ok(count)
}
