//! Publish only the checkout's default CLI. Isolated builds must leave it alone.
use std::{env, fs, path::PathBuf};

fn main() -> std::io::Result<()> {
  println!("cargo:rerun-if-changed=build/entry.rs");
  let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
  let root = manifest.parent().unwrap().join("build");
  let profile = root.join("intermediate/cargo/debug");
  let output = PathBuf::from(env::var_os("OUT_DIR").unwrap());
  if output.ancestors().nth(3) != Some(profile.as_path()) {
    return Ok(());
  }

  let entry = root.join("specferry");
  let target = std::path::Path::new("intermediate/cargo/debug/specferry");
  match fs::read_link(&entry) {
    Ok(current) if current == target => Ok(()),
    Err(e) if e.kind() == std::io::ErrorKind::NotFound => std::os::unix::fs::symlink(target, entry),
    _ => Err(std::io::Error::other(
      "Refusing to replace an unexpected build/specferry",
    )),
  }
}
