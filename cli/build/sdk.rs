//! Link against the SDK in a fresh directory. Never run the probe on the host.
use super::{Environment, Path, Query, Target};
use crate::common::output_dir;
use std::{
  fs,
  io::Write,
  process::{self, Command, Stdio},
  time::SystemTime,
};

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
  let setting = |key: &str| env.vars.get(key).ok_or_else(|| format!("Missing {key}"));
  let mut cmd = Command::new(setting("CC")?);
  if target == Target::Np101Soc {
    let toolchain = setting("NP101_TOOLCHAIN_ROOT")?;
    let sysroot = Command::new(setting("NP101_SDK_CC")?)
      .arg("-print-sysroot")
      .output()
      .map_err(|e| e.to_string())?;
    let location = String::from_utf8(sysroot.stdout).map_err(|e| e.to_string())?;
    if !sysroot.status.success() || !Path::new(location.trim()).is_dir() {
      return Err("Cannot locate NP101 SDK sysroot".into());
    }
    cmd.args([
      "--target=riscv64-unknown-linux-gnu",
      "-march=rv64gc",
      "-mabi=lp64d",
      "-fuse-ld=lld",
    ]);
    cmd.arg(format!("--sysroot={}", location.trim()));
    cmd.arg(format!("--gcc-toolchain={}", toolchain.display()));
  }
  let exe = dir.join("probe");
  cmd
    .current_dir(root)
    .arg("-o")
    .arg(&exe)
    .args(["-x", "c", "-", "-x", "none"]);
  let source = match target {
    Target::Rk1828 => {
      cmd
        .arg("-I")
        .arg(setting("RKNN3_INCLUDE_DIR")?)
        .arg(setting("RKNN3_LIBRARY")?);
      r#"#include <rknn3_api.h>
        int main(void) {
          __typeof__(&rknn3_set_shape) volatile shape = &rknn3_set_shape;
          __typeof__(&rknn3_mem_sync_range) volatile sync = &rknn3_mem_sync_range;
          __typeof__(&rknn3_session_destroy) volatile clear = &rknn3_session_destroy;
          rknn3_context c = {0};
          rknn3_init_extend o = {0};
          return !shape || !sync || !clear || rknn3_init(&c, &o) || rknn3_destroy(c);
        }"#
    }
    Target::Np101Soc | Target::Np101Ep => {
      let headers = setting("NP101_SDK_INCLUDE_DIR")?;
      let libs = setting("NP101_SDK_LIBRARY_DIR")?;
      for name in [
        "",
        "HAL",
        "acuity-ovxlib-dev",
        "acuity-ovxlib-dev/utils",
        "acuity-ovxlib-dev/client",
        "acuity-ovxlib-dev/ops",
      ] {
        cmd.arg("-I").arg(headers.join(name));
      }
      cmd
        .arg("-DLINUX")
        .arg(format!("-Wl,-rpath-link,{}", libs.display()));
      for name in [
        "ovxlib",
        "OpenVX",
        "OpenVXU",
        "CLC",
        "VSC",
        "GAL",
        "ArchModelSw",
        "NNArchPerf",
      ] {
        cmd.arg(libs.join(format!("lib{name}.so")));
      }
      cmd.args(["-pthread", "-lm"]);
      r#"#include <vsi_nn_pub.h>
        int main(void) {
          vsi_nn_context_t c = vsi_nn_CreateContext();
          if (c) vsi_nn_ReleaseContext(&c);
          return 0;
        }"#
    }
    Target::Host => return Err("The host has no SDK".into()),
  };
  env.configure(&mut cmd);
  let mut job = cmd
    .stdin(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .map_err(|e| format!("Cannot start SDK compiler: {e}"))?;
  let written = job.stdin.take().unwrap().write_all(source.as_bytes());
  let out = job.wait_with_output().map_err(|e| e.to_string())?;
  if !out.status.success() {
    return Err(diagnostic(&String::from_utf8_lossy(&out.stderr)));
  }
  written.map_err(|e| e.to_string())?;
  if !exe.metadata().is_ok_and(|m| m.is_file() && m.len() > 0) {
    return Err("SDK link check produced no executable".into());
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
  let tmp = tempfile::tempdir().unwrap();
  let root = tmp.path();
  let env = Environment {
    vars: [
      ("CC", root.join("clang")),
      ("PATH", root.to_owned()),
      ("RKNN3_INCLUDE_DIR", root.to_owned()),
      ("RKNN3_LIBRARY", root.join("sdk.so")),
    ]
    .into(),
    missing: vec![],
  };
  let cc = root.join("clang");
  let run = |script: &str| {
    fs::write(
      &cc,
      format!("#!/bin/sh\nset -eu\n/bin/cat >/dev/null\n{script}"),
    )
    .unwrap();
    fs::set_permissions(&cc, fs::Permissions::from_mode(0o700)).unwrap();
    let result = check_sdk(root, &env, Target::Rk1828);
    assert_eq!(fs::read_dir(root.join(".cache/build")).unwrap().count(), 0);
    result
  };
  run(r#"echo ok > "$2""#).unwrap();
  assert!(run(":").is_err());
  let err = run("echo 'undefined reference to exp@GLIBC_2.29' >&2; exit 1").unwrap_err();
  assert!(err.contains("exp@GLIBC_2.29"));
}
