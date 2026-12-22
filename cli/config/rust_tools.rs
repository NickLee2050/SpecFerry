//! Prefer a working PATH over versioned distribution packages.
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

pub(super) const MINIMUM: &str = env!("CARGO_PKG_RUST_VERSION");

fn version(value: &str) -> Option<[u32; 3]> {
  let mut parts = value.split('-').next()?.split('.');
  let major = parts.next()?.parse().ok()?;
  let minor = parts.next()?.parse().ok()?;
  let patch = parts.next().unwrap_or("0").parse().ok()?;
  parts.next().is_none().then_some([major, minor, patch])
}

fn supported(dir: &Path) -> bool {
  let minimum = version(MINIMUM).expect("invalid package rust-version");
  ["rustc", "cargo"].iter().all(|tool| {
    let Ok(out) = Command::new(dir.join(tool))
      .arg("--version")
      .env("RUSTUP_AUTO_INSTALL", "0")
      .output()
    else {
      return false;
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut words = stdout.split_whitespace();
    out.status.success()
      && words.next() == Some(*tool)
      && words.next().and_then(version).is_some_and(|v| v >= minimum)
  })
}

fn installed(lib: &Path) -> Option<PathBuf> {
  let mut packages = Vec::new();
  for entry in lib.read_dir().ok()?.flatten() {
    let name = entry.file_name();
    let Some(v) = name
      .to_str()
      .and_then(|s| s.strip_prefix("rust-"))
      .and_then(version)
    else {
      continue;
    };
    packages.push((v, entry.path().join("bin")));
  }
  packages.sort_unstable();
  packages
    .into_iter()
    .rev()
    .map(|(_, dir)| dir)
    .find(|dir| supported(dir))
}

pub(super) fn discover(path: &Path, lib: &Path) -> Option<PathBuf> {
  env::split_paths(path)
    .filter(|dir| dir.is_absolute() && dir.join("rustc").is_file() && dir.join("cargo").is_file())
    .find(|dir| supported(dir))
    .or_else(|| installed(lib))
}

#[test]
fn prefer_path_then_newest_complete_package() {
  use std::{fs, os::unix::fs::PermissionsExt};

  let lib = env::temp_dir().join(format!("specferry-toolchains-{}", std::process::id()));
  fs::create_dir(&lib).unwrap();
  let install = |release: &str| {
    let dir = lib.join(format!("rust-{release}/bin"));
    fs::create_dir_all(&dir).unwrap();
    for tool in ["rustc", "cargo"] {
      let path = dir.join(tool);
      fs::write(&path, format!("#!/bin/sh\necho {tool} {release}.0\n")).unwrap();
      fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
    }
    dir
  };
  let old = install("1.75");
  assert_eq!(discover(&old, &lib), None);
  let preferred = install(MINIMUM);
  let latest = install("1.100");
  let incomplete = install("1.101");
  fs::remove_file(incomplete.join("cargo")).unwrap();
  assert_eq!(discover(&old, &lib), Some(latest));
  assert_eq!(discover(&preferred, &lib), Some(preferred));
  fs::remove_dir_all(lib).unwrap();
}
