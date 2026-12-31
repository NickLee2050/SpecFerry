use serde_json::Value;
use specferry_inference::Result;
use std::{
  collections::{BTreeMap, BTreeSet},
  fs::{self, File},
  io::Write,
  path::Path,
};

const INVENTORY: &str = "payload.tsv";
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
        if name.contains(['\n', '\r', '\t', '\\']) {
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

/// Bind retries to the exact local publication, including metadata for same-size replacements.
pub(crate) fn transfer_identity(dir: &Path) -> Result<Value> {
  use std::os::unix::fs::MetadataExt;
  let mut identity = serde_json::Map::new();
  for name in files(dir)? {
    let m = dir.join(&name).symlink_metadata()?;
    identity.insert(
      name,
      serde_json::json!([m.dev(), m.ino(), m.len(), m.mtime(), m.mtime_nsec()]),
    );
  }
  if !identity.contains_key(INVENTORY) {
    return Err("Missing package inventory".into());
  }
  Ok(identity.into())
}

pub(super) type Inventory = BTreeMap<String, u64>;

fn inventory(dir: &Path) -> Result<Inventory> {
  let path = dir.join(INVENTORY);
  if !path.symlink_metadata()?.is_file() {
    return Err("Expected regular payload.tsv".into());
  }
  let mut files = Inventory::new();
  for line in fs::read_to_string(path)?.lines() {
    let (size, name) = line.split_once('\t').ok_or("Malformed payload.tsv")?;
    let bytes: u64 = size.parse()?;
    if size != bytes.to_string()
      || name.contains(['\r', '\t', '\\', '\0'])
      || name == INVENTORY
      || name.split('/').any(|part| matches!(part, "" | "." | ".."))
      || files.insert(name.into(), bytes).is_some()
    {
      return Err(format!("Invalid or repeated payload.tsv entry: {name}").into());
    }
  }
  if files.is_empty() {
    return Err("Empty payload inventory".into());
  }
  Ok(files)
}

pub(super) fn verified(dir: &Path, names: &[&str]) -> Result<Inventory> {
  let sizes = inventory(dir)?;
  for &name in names {
    let path = dir.join(name);
    let m = path.symlink_metadata()?;
    if !m.is_file() || sizes.get(name) != Some(&m.len()) {
      return Err(format!("Invalid package entry: {}", path.display()).into());
    }
  }
  Ok(sizes)
}

pub(super) fn write(dir: &Path) -> Result<usize> {
  write_checked(dir, &Inventory::new())
}

pub(super) fn write_checked(dir: &Path, expected: &Inventory) -> Result<usize> {
  write_overlay(dir, expected, Inventory::new())
}

/// A compact context patch carries only replacement files. Its manifest describes
/// the complete destination, so the patch alone cannot pass full verification.
pub(super) fn write_overlay(
  dir: &Path,
  expected: &Inventory,
  mut base: Inventory,
) -> Result<usize> {
  let names = files(dir)?;
  if expected.keys().any(|name| !names.contains(name)) {
    return Err("Missing inherited package entry".into());
  }
  if !base.is_empty() && names.iter().any(|name| !base.contains_key(name)) {
    return Err("Missing base package entry for patch".into());
  }
  for name in &names {
    let bytes = dir.join(name).symlink_metadata()?.len();
    if expected.get(name).is_some_and(|old| old != &bytes) {
      return Err(format!("Size mismatch: {name}").into());
    }
    base.insert(name.clone(), bytes);
  }
  let mut sums = File::create_new(dir.join(INVENTORY))?;
  for (name, size) in base {
    writeln!(sums, "{size}\t{name}")?;
  }
  sums.sync_all()?;
  Ok(names.len())
}

pub(super) fn verify(dir: &Path) -> Result<usize> {
  let mut pending = files(dir)?;
  let count = pending.len().saturating_sub(1);
  let indexed = pending.remove(INVENTORY);
  let bundle = pending.remove(BUNDLE);
  if count == 0 || indexed == bundle {
    return Err("Expected one manifest and nonempty payload".into());
  }
  let mut check = |name: &str, bytes: u64| -> Result<()> {
    if !pending.remove(name) {
      return Err(format!("Unknown or repeated path: {name}").into());
    }
    if dir.join(name).symlink_metadata()?.len() != bytes {
      return Err(format!("Size mismatch: {name}").into());
    }
    Ok(())
  };
  if indexed {
    for (name, bytes) in inventory(dir)? {
      check(&name, bytes)?;
    }
  } else {
    let doc = specferry_inference::artifacts::read_json(&dir.join(BUNDLE))?;
    if doc["schema_version"] != 2 || doc["target"] != "np101-soc-riscv64" {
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
      check(name, bytes)?;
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
