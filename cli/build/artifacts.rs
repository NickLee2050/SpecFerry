//! Only replace published programs after checking every requested binary.
use super::{Mode, Query, Target, RK_BINARIES};
use serde::Deserialize;
use std::{
  collections::{BTreeMap, BTreeSet},
  fs,
  io::{self, Read},
  os::unix::fs::PermissionsExt,
  path::Path,
};

#[derive(Deserialize)]
struct Package {
  bin: Vec<Binary>,
}

#[derive(Deserialize)]
struct Binary {
  name: String,
  #[serde(default, rename = "required-features")]
  features: Vec<String>,
}

fn expected(target: Target, checks: bool) -> Query<BTreeSet<String>> {
  use Target::*;
  let programs = match target {
    Host => include_str!("../../framework/inference/Cargo.toml"),
    Np101Ep | Np101Soc => include_str!("../../framework/devices/np101/Cargo.toml"),
    Rk1828 => return Ok(RK_BINARIES.lines().map(str::to_owned).collect()),
  };
  let mut names = BTreeSet::new();
  for manifest in [
    programs,
    include_str!("../../framework/supervision/Cargo.toml"),
  ] {
    let package: Package = toml::from_str(manifest).map_err(|e| e.to_string())?;
    for bin in package.bin {
      if bin.features.is_empty() || (checks && bin.features == ["device-checks"]) {
        names.insert(bin.name);
      }
    }
  }
  Ok(names)
}

fn executable(path: &Path, machine: Option<u16>) -> io::Result<fs::File> {
  let mut file = fs::File::open(path)?;
  let meta = path.symlink_metadata()?;
  if !meta.is_file() || meta.permissions().mode() & 0o111 == 0 {
    return Err(io::Error::other("Expected an executable file"));
  }
  if let Some(machine) = machine {
    let mut header = [0; 20];
    file.read_exact(&mut header)?;
    if &header[..7] != b"\x7fELF\x02\x01\x01"
      || header[18..] != machine.to_le_bytes()
      || !matches!(u16::from_le_bytes([header[16], header[17]]), 2 | 3)
    {
      return Err(io::Error::other(
        "Unexpected target ELF architecture or type",
      ));
    }
    io::Seek::rewind(&mut file)?;
  }
  Ok(file)
}

pub(super) fn publish(
  target: Target,
  checks: bool,
  mode: Mode,
  messages: &[u8],
  directory: &Path,
  transferred: Option<&Path>,
) -> Query<Vec<String>> {
  let mut required = expected(target, checks)?;
  let mut sources = BTreeMap::new();
  for line in messages.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
    let msg: serde_json::Value = serde_json::from_slice(line).map_err(|e| e.to_string())?;
    if msg["reason"] != "compiler-artifact" || msg["target"]["kind"][0] != "bin" {
      continue;
    }
    let Some(file) = msg["executable"].as_str() else {
      continue;
    };
    let name = msg["target"]["name"]
      .as_str()
      .ok_or("Missing Cargo target name")?;
    let path = Path::new(file);
    if path.file_name() != Some(name.as_ref())
      || !required.remove(name)
      || msg["profile"]["test"] != false
      || (mode == Mode::Release && msg["profile"]["opt_level"] != "3")
      || directory.join(name).is_symlink()
      || directory.join(name).is_dir()
    {
      return Err(format!("Unexpected executable or destination for {file}"));
    }
    sources.insert(
      name.to_owned(),
      transferred.map_or_else(|| path.to_owned(), |dir| dir.join(name)),
    );
  }
  if !required.is_empty() || sources.is_empty() {
    return Err(format!("Missing runtime binaries: {required:?}"));
  }
  let machine = match target {
    Target::Np101Soc => Some(243),
    Target::Rk1828 => Some(183),
    _ if cfg!(target_arch = "x86_64") => Some(62),
    _ if cfg!(target_arch = "aarch64") => Some(183),
    _ => None,
  };
  let mut staged = Vec::with_capacity(sources.len());
  for (name, path) in &sources {
    let copy = || -> io::Result<_> {
      let mut file = executable(path, machine)?;
      let mut temp = tempfile::NamedTempFile::new_in(directory)?;
      let meta = file.metadata()?;
      if io::copy(&mut file, &mut temp)? != meta.len() {
        return Err(io::Error::other("Truncated Cargo artifact"));
      }
      temp.as_file().set_permissions(meta.permissions())?;
      Ok((temp.into_temp_path(), directory.join(name)))
    };
    staged.push(copy().map_err(|e| format!("Stage {}: {e}", path.display()))?);
  }
  for (tmp, dest) in staged {
    tmp.persist(dest).map_err(|e| e.to_string())?;
  }
  Ok(sources.into_keys().collect())
}

#[test]
fn incomplete_build_leaves_previous_release_in_place() {
  let dir = tempfile::tempdir().unwrap();
  let old = dir.path().join("specferry_supervise");
  fs::write(&old, b"previous").unwrap();
  let msg = serde_json::json!({"reason":"compiler-artifact","target":{"kind":["bin"],
    "name":"specferry_supervise"},"executable":old,"profile":{"test":false,"opt_level":"3"}});
  let error = publish(
    Target::Np101Soc,
    true,
    Mode::Release,
    msg.to_string().as_bytes(),
    dir.path(),
    None,
  )
  .unwrap_err();
  assert!(error.contains("np101_kv_cache_check") && error.contains("specferry_qwen_generate"));
  assert_eq!(fs::read(&old).unwrap(), b"previous");
}
