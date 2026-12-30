//! Configure a fresh tree so a cached probe or a changed SDK cannot mask link errors.
use super::{configure, Environment, Path, Query, Target};
use crate::common::output_dir;
use std::{fs, process, time::SystemTime};

pub(crate) fn check_sdk(root: &Path, env: &Environment, target: Target) -> Query<()> {
  let parent = Path::new(".cache/build");
  let stamp = SystemTime::now()
    .duration_since(SystemTime::UNIX_EPOCH)
    .map_err(|e| e.to_string())?
    .as_nanos();
  let dir = root
    .join(parent)
    .join(format!("sdk-check-{}-{stamp}", process::id()));
  output_dir(root, parent)
    .and_then(|_| fs::create_dir(&dir))
    .map_err(|e| format!("Cannot create SDK check directory: {e}"))?;
  let result = probe(root, env, target, &dir);
  if let Err(e) = fs::remove_dir_all(&dir) {
    return Err(format!(
      "{}Cannot remove {}: {e}",
      result
        .err()
        .map(|msg| format!("{msg}. "))
        .unwrap_or_default(),
      dir.display()
    ));
  }
  result
}

fn probe(root: &Path, env: &Environment, target: Target, dir: &Path) -> Query<()> {
  let mut cmd = configure(env, target, dir, "Release");
  if target == Target::Rk1828 {
    // Probe the real C ABI without requiring a Rust toolchain or generating bindings.
    cmd.args(["-DSPECFERRY_CHECK_SDK=ON", "-DSPECFERRY_RK1828_SDK_ONLY=ON"]);
  }
  env.configure(&mut cmd);
  let output = cmd
    .current_dir(root)
    .args(["-DBUILD_TESTING=OFF", "-C", "cmake/cli.cmake"])
    .output()
    .map_err(|e| format!("Cannot start CMake: {e}"))?;
  if !output.status.success() {
    let stderr = String::from_utf8_lossy(&output.stderr);
    return Err(diagnostic(&stderr));
  }
  // A checkout predating the probe may configure successfully without checking the SDK.
  let cache = fs::read_to_string(dir.join("CMakeCache.txt")).map_err(|e| e.to_string())?;
  if !cache.lines().any(|s| s == "SPECFERRY_SDK_LINKS:INTERNAL=1") {
    return Err("CMake did not confirm the SDK link test".into());
  }
  Ok(())
}

fn diagnostic(stderr: &str) -> String {
  let lines = || stderr.lines().map(str::trim).filter(|s| !s.is_empty());
  // Different relocations can report the same missing symbol at different addresses.
  let mut seen = std::collections::HashSet::new();
  let mut causes: Vec<_> = lines()
    .filter(|s| {
      s.contains("undefined reference")
        || s.contains("error:")
        || s.contains("cannot find")
        || s.contains("undefined symbol")
    })
    .filter(|s| seen.insert(s.find("undefined reference").map_or(*s, |i| &s[i..])))
    .take(4)
    .collect();
  if causes.is_empty() {
    causes = lines().take(4).collect();
  }
  format!("SDK compile/link check failed: {}", causes.join(" "))
}

#[test]
fn linker_summary_keeps_distinct_missing_symbols() {
  let output = diagnostic(
    "0: undefined reference to a\n1: undefined reference to a\n\
    2: undefined reference to b\n3: undefined reference to b\n4: undefined reference to c",
  );
  assert_eq!(output.matches("undefined reference").count(), 3);
  assert!(output.contains("reference to c"));
}

#[test]
#[cfg(unix)]
fn sdk_check_requires_fresh_link_evidence_and_cleans_up() {
  use std::os::unix::fs::PermissionsExt;
  let root = std::env::temp_dir().join(format!("sf sdk check {}", process::id()));
  fs::create_dir(&root).unwrap();
  let env = Environment {
    vars: [("PATH", root.clone())].into(),
    missing: vec![],
  };
  let cmake = root.join("cmake");
  let run = |script: &str| {
    fs::write(&cmake, format!("#!/bin/sh\nset -eu\n{script}")).unwrap();
    fs::set_permissions(&cmake, fs::Permissions::from_mode(0o700)).unwrap();
    let result = check_sdk(&root, &env, Target::Rk1828);
    assert_eq!(fs::read_dir(root.join(".cache/build")).unwrap().count(), 0);
    result
  };
  run(r#"echo SPECFERRY_SDK_LINKS:INTERNAL=1 > "$4/CMakeCache.txt""#).unwrap();
  assert!(run(r#": > "$4/CMakeCache.txt""#).is_err());
  let err = run("echo 'undefined reference to exp@GLIBC_2.29' >&2; exit 1").unwrap_err();
  assert!(err.contains("exp@GLIBC_2.29"));
  fs::remove_dir_all(root).unwrap();
}
