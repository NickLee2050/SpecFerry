//! Record build capabilities. Cargo runs this before linking, so never publish here.
use std::{env, path::PathBuf, process::Command};

fn check_avx512_support() -> std::io::Result<()> {
  println!("cargo:rustc-check-cfg=cfg(specferry_avx512)");
  let version = Command::new(env::var_os("RUSTC").unwrap())
    .arg("--version")
    .output()?;
  let stdout = String::from_utf8_lossy(&version.stdout);
  let mut parts = stdout.split_whitespace().nth(1).unwrap_or("").split('.');
  let mut next = || parts.next()?.parse::<u32>().ok();
  if version.status.success() && next().zip(next()).is_some_and(|v| v >= (1, 89)) {
    // Availability of stable intrinsics does not imply runtime CPU support.
    println!("cargo:rustc-cfg=specferry_avx512");
  }
  Ok(())
}

fn main() -> std::io::Result<()> {
  println!("cargo:rerun-if-changed=build/entry.rs");
  check_avx512_support()?;
  let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
  let release = manifest
    .parent()
    .unwrap()
    .join("build/intermediate/cargo/release");
  let output = PathBuf::from(env::var_os("OUT_DIR").unwrap());
  if output.ancestors().nth(3) == Some(release.as_path()) {
    // The published symlink already points here. Reject overrides before Cargo links the CLI.
    if env::var("PROFILE").as_deref() != Ok("release")
      || env::var("OPT_LEVEL").as_deref() != Ok("3")
    {
      return Err(std::io::Error::other(
        "The default Release CLI requires opt-level=3. Use Debug or a separate target directory.",
      ));
    }
    println!("cargo:rustc-env=SPECFERRY_RELEASE_CLI=1");
  }
  Ok(())
}
