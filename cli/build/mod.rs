mod formatting;
#[path = "../../tools/build/rk1828/mod.rs"]
pub(crate) mod rk1828;
mod sdk;
pub use formatting::format;
pub(crate) use sdk::check_sdk;

use crate::common::{Query, Report};
use crate::config::{Environment, Mode, Target, TargetArgs};
use serde_json::json;
use std::path::Path;
use std::{fs, process::Command};

#[test]
fn soc_preview_uses_only_explicit_target_paths() {
  let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
  let config = TargetArgs::new(
    "np101-soc",
    vec![
      "board_root=snapshot".into(),
      "openssl_include=snapshot/usr/include".into(),
      "openssl_crypto=snapshot/usr/lib/libcrypto.so.1.1".into(),
    ],
  )
  .unwrap();
  let report = test(root, &config, Mode::Release, true, None).unwrap();
  let command = report.rows[0]["command"].as_str().unwrap();
  for (key, path) in [
    ("CMAKE_FIND_ROOT_PATH", "snapshot"),
    ("OPENSSL_INCLUDE_DIR", "snapshot/usr/include"),
    (
      "OPENSSL_CRYPTO_LIBRARY",
      "snapshot/usr/lib/libcrypto.so.1.1",
    ),
  ] {
    assert!(command.contains(&format!("-D{key}={}", root.join(path).display())));
  }
}

#[test]
fn rk1828_runtime_and_offline_controls_use_distinct_targets() {
  let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
  let preview = |implementation| {
    program(
      root,
      "runtime",
      "rk1828",
      implementation,
      Mode::Release,
      false,
      true,
    )
  };
  assert!(preview(Some("cpp")).is_err());
  assert!(preview(Some("all")).is_err());
  let report = preview(Some("rust")).unwrap();
  assert_eq!(report.rows.len(), 2);
  assert!(report.rows[0]["command"]
    .as_str()
    .unwrap()
    .contains("-DBUILD_TESTING=OFF"));
  assert!(report.rows[1]["command"]
    .as_str()
    .unwrap()
    .ends_with("--target specferry_rk1828_runtime"));
  let config = TargetArgs::new("rk1828", vec![]).unwrap();
  let report = test(root, &config, Mode::Release, true, None).unwrap();
  let command = |i: usize| report.rows[i]["command"].as_str().unwrap();
  assert!(command(0).contains("-DBUILD_TESTING=ON"));
  assert!(command(1).ends_with("--target specferry_cpu_tests"));
  assert!(command(2).starts_with("ctest "));
  assert!(command(3).contains("-p specferry-rk1828"));
}

pub(crate) fn program(
  root: &Path,
  name: &str,
  adapter: &str,
  implementation: Option<&str>,
  mode: Mode,
  cross: bool,
  preview: bool,
) -> Query<Report> {
  let config = TargetArgs::new(adapter, vec![])?;
  if name != "runtime" {
    return Err("Unsupported local program".into());
  }
  if let Some(choice) = implementation {
    if config.target != Target::Rk1828 || choice != "rust" {
      return Err("Only --implementation rust for rk1828 is supported".into());
    }
  }
  if cross {
    if config.target != Target::Rk1828 {
      return Err("fpga03 runtime cross builds require rk1828".into());
    }
    return cross_runtime(root, mode, preview);
  }
  let mut plan = Plan::new(&config, root, preview, true)?;
  if config.target == Target::Host {
    let mut cargo = plan.cargo("build", mode);
    // A runtime build must not implicitly relink the CLI.
    cargo.args(["-p", "specferry-inference", "-p", "specferry-supervise"]);
    plan.step(&mut cargo)?;
  }
  plan.native(config.target, mode, false)?;
  Ok(plan.report)
}

fn cross_runtime(root: &Path, mode: Mode, preview: bool) -> Query<Report> {
  let mut report = Report::new(&["command", "artifacts"]);
  report.summary = json!({"target":"rk1828","compile_host":crate::remote::HOST,
    "build_mode":mode,"preview":preview});
  let profile = mode.name().to_ascii_lowercase();
  let output = Path::new("build/runtime/rk1828/rust").join(&profile);
  let command = format!("bash tools/build/rk1828/cross.sh rust {profile} <staging>");
  report
    .rows
    .push(json!({"command":command,"artifacts":output}));
  if !preview {
    let error = |e: std::io::Error| e.to_string();
    let stage = rk1828::fetch(root, "rust", &profile).map_err(error)?;
    let destination = rk1828::directory(root, &output).map_err(error)?;
    let binaries = include_str!("../../cmake/devices/rk1828/runners.txt").lines();
    for name in binaries.clone() {
      if !stage.0.join(name).is_file() || destination.join(name).is_symlink() {
        return Err(format!(
          "Missing cross output or linked destination: {name}"
        ));
      }
    }
    for name in binaries {
      fs::rename(stage.0.join(name), destination.join(name)).map_err(error)?;
    }
    stage.published();
  }
  Ok(report)
}

struct Plan<'a> {
  root: &'a Path,
  env: Environment,
  preview: bool,
  report: Report,
}

fn configure(env: &Environment, target: Target, dir: &Path, mode: &str) -> Command {
  use Target::*;
  let platform = match target {
    Host => "host",
    Rk1828 => "rk1828",
    Np101Ep => "ep",
    Np101Soc => "soc",
  };
  let mut configure = Command::new("cmake");
  configure
    .args(["-S", ".", "-B"])
    .arg(dir)
    .args(["-G", "Ninja"])
    .arg(format!("-DSPECFERRY_TARGET={platform}"))
    .arg(format!("-DCMAKE_BUILD_TYPE={mode}"));
  if target == Np101Soc {
    configure.arg("-DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/np101-riscv64.cmake");
    for (key, var) in [
      ("CMAKE_FIND_ROOT_PATH", "NP101_BOARD_ROOT"),
      ("OPENSSL_INCLUDE_DIR", "NP101_OPENSSL_INCLUDE"),
      ("OPENSSL_CRYPTO_LIBRARY", "NP101_OPENSSL_CRYPTO"),
    ] {
      // A reused Ninja tree must not retain paths from a previous board snapshot.
      if let Some(path) = env.vars.get(var) {
        configure.arg(format!("-D{key}={}", path.display()));
      } else {
        configure.arg(format!("-U{key}"));
      }
    }
  }
  configure
}

impl<'a> Plan<'a> {
  fn new(config: &TargetArgs, root: &'a Path, preview: bool, native: bool) -> Query<Self> {
    let mut env = config.resolve(root)?;
    if !native {
      env
        .missing
        .retain(|tool| !matches!(tool.as_str(), "cmake" | "ninja"));
    }
    let mut report = Report::new(&["command"]);
    report.summary = json!({"target":config.target.to_string(),"preview":preview});
    if !preview && !env.missing.is_empty() {
      return Err(format!("Missing prerequisites: {}", env.missing.join(", ")));
    }
    report.warnings = env.missing.clone();
    Ok(Self {
      root,
      env,
      preview,
      report,
    })
  }

  fn step(&mut self, job: &mut Command) -> Query<()> {
    self.run(job).map(drop)
  }

  fn run(&mut self, job: &mut Command) -> Query<Vec<u8>> {
    let args = std::iter::once(job.get_program()).chain(job.get_args());
    let args = args.map(|arg| arg.to_str().ok_or("Non-UTF-8 build argument"));
    let command =
      shlex::try_join(args.collect::<Result<Vec<_>, _>>()?).map_err(|e| e.to_string())?;
    self.report.rows.push(json!({"command":command}));
    if !self.preview {
      self.env.configure(job);
      let result = job
        .current_dir(self.root)
        .output()
        .map_err(|e| format!("{command}: {e}"))?;
      if !result.status.success() {
        let stderr = String::from_utf8_lossy(&result.stderr);
        let stdout = String::from_utf8_lossy(&result.stdout);
        return Err(format!("{command}: {}\n{stdout}{stderr}", result.status));
      }
      return Ok(result.stdout);
    }
    Ok(vec![])
  }

  fn cargo(&mut self, action: &str, mode: Mode) -> Command {
    self.report.summary["build_mode"] = json!(mode);
    let mut job = Command::new("cargo");
    job.args([action, "--locked", "--offline"]);
    if mode == Mode::Release {
      job.arg("--release");
    }
    job
  }

  fn native(&mut self, target: Target, mode: Mode, test: bool) -> Query<()> {
    use Target::*;
    self.report.summary["build_mode"] = json!(mode);
    let mode = mode.name();
    let variant = if target == Rk1828 { "rust" } else { "default" };
    let config = Path::new(&target.to_string())
      .join(variant)
      .join(mode.to_ascii_lowercase());
    let dir = Path::new("build/intermediate/cmake").join(&config);
    let runtime = Path::new("build/runtime").join(&config);
    let mut configure = configure(&self.env, target, &dir, mode);
    let mut build = Command::new("cmake");
    build.arg("--build").arg(&dir);
    if target == Rk1828 {
      let testing = if test { "ON" } else { "OFF" };
      configure.arg(format!("-DBUILD_TESTING={testing}"));
      // Offline validation does not publish or rebuild the device runners.
      build.arg("--target").arg(if test {
        "specferry_cpu_tests"
      } else {
        "specferry_rk1828_runtime"
      });
    }
    // Load paths from the resolved child environment after selecting the target.
    configure.args(["-C", "cmake/cli.cmake"]);
    let first_command = self.report.rows.len();
    self.step(&mut configure)?;
    self.step(&mut build)?;
    if !self.preview {
      let cpu_tests = test && target == Rk1828;
      let artifacts = if cpu_tests {
        dir.join("tests")
      } else {
        runtime
      };
      let record = serde_json::to_vec_pretty(&json!({
        "target":target.to_string(),"backend":variant,"mode":mode,
        "cache":"CMakeCache.txt","commands":&self.report.rows[first_command..],
        "artifacts":artifacts
      }))
      .map_err(|e| e.to_string())?;
      let name = if cpu_tests {
        "test-build.json"
      } else {
        "build.json"
      };
      fs::write(self.root.join(&dir).join(name), record).map_err(|e| e.to_string())?;
    }
    if test && target != Np101Soc {
      let output = self.run(
        Command::new("ctest")
          .arg("--test-dir")
          .arg(&dir)
          .arg("--output-on-failure"),
      )?;
      if !self.preview {
        let output = String::from_utf8_lossy(&output);
        let passed = output
          .lines()
          .filter(|line| line.contains("Test #") && line.contains(" Passed "))
          .count();
        if passed == 0 {
          return Err("CTest did not report any passed tests".into());
        }
        self.report.summary["ctest_passed"] = json!(passed);
      }
    }
    Ok(())
  }
}

pub(crate) fn test(
  root: &Path,
  config: &TargetArgs,
  mode: Mode,
  dry_run: bool,
  filter: Option<&str>,
) -> Query<Report> {
  let target = config.target;
  if let Some(name) = filter {
    if target != Target::Host || name.trim().is_empty() || name.starts_with('-') {
      return Err("Supply a native test name substring (not a flag) for --filter".into());
    }
  }
  if target == Target::Np101Soc && !dry_run {
    return Err("Cross-built tests require supervised execution. Use --dry-run to inspect.".into());
  }
  let mut plan = Plan::new(config, root, dry_run, target != Target::Host)?;
  if target != Target::Host {
    plan.native(target, mode, true)?;
  }
  if matches!(target, Target::Host | Target::Rk1828) {
    let mut cargo = plan.cargo("test", mode);
    if target == Target::Host {
      cargo.args(["-p", "specferry-inference", "-p", "specferry-supervise"]);
    } else {
      cargo.args(["-p", "specferry-rk1828", "-p", "specferry-inference"]);
    }
    if let Some(name) = filter {
      cargo.arg(name);
    }
    let output = plan.run(&mut cargo)?;
    if !dry_run {
      let count: u64 = String::from_utf8_lossy(&output)
        .lines()
        .filter_map(|line| {
          line
            .strip_prefix("test result: ok. ")?
            .split_once(" passed;")?
            .0
            .parse::<u64>()
            .ok()
        })
        .sum();
      // RK1828 also runs CTest. Do not present Rust-only counts as the combined total.
      let key = if target == Target::Host {
        "passed"
      } else {
        "rust_passed"
      };
      plan.report.summary[key] = json!(count);
      if count == 0 {
        if let Some(name) = filter {
          plan.report.errors.push(format!(
            "No tests ran for filter {name}. For CLI tests use make test-cli FILTER=NAME"
          ));
        }
      }
    }
  }
  Ok(plan.report)
}
