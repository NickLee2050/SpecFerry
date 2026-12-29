use serde_json::Value;
use specferry_inference::Result;
use std::{
  collections::BTreeSet,
  fs::{self, File},
  io::Write,
  path::Path,
  process::Command,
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
  let output = Command::new("sha256sum")
    .stdin(File::open(path)?)
    .output()?;
  let text = std::str::from_utf8(&output.stdout)?;
  let hex = text.split_whitespace().next().unwrap_or_default();
  if !output.status.success() || hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
    return Err(format!("Could not hash {}", path.display()).into());
  }
  Ok(hex.into())
}

pub(super) fn write(dir: &Path) -> Result<usize> {
  let names = files(dir)?;
  let mut sums = File::create_new(dir.join(SUMS))?;
  for name in &names {
    writeln!(sums, "{}  {name}", digest(&dir.join(name))?)?;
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
    for line in fs::read_to_string(dir.join(SUMS))?.lines() {
      let (sha, name) = line.split_once("  ").ok_or("Malformed SHA256SUMS")?;
      check(name.strip_prefix("./").unwrap_or(name), sha, None)?;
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
