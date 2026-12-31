mod artifacts;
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

const RK_BINARIES: &str = include_str!("../../tools/build/rk1828/runners.txt");
const SOC_TRIPLE: &str = "riscv64gc-unknown-linux-gnu";

#[test]
fn previews_select_rust_targets_without_running_cross_binaries() {
  let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
  for (target, required) in [
    ("np101-ep", "specferry-np101"),
    ("np101-soc", SOC_TRIPLE),
    ("rk1828", "specferry_rk1828_qwen4_generate"),
  ] {
    let config = TargetArgs::new(target, vec![]).unwrap();
    let plan = program(root, "runtime", target, None, Mode::Release, false, true).unwrap();
    let cmd = plan.rows[0]["command"].as_str().unwrap();
    assert!(cmd.starts_with("cargo build --locked --offline --release"));
    assert!(cmd.contains(required) && !cmd.contains("device-checks"));
    let tests = test(root, &config, Mode::Release, true, None).unwrap();
    let cmd = tests.rows[0]["command"].as_str().unwrap();
    assert_eq!(cmd.contains("--no-run"), target == "np101-soc");
  }
  assert!(program(
    root,
    "runtime",
    "rk1828",
    Some("cpp"),
    Mode::Release,
    false,
    true
  )
  .is_err());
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
  let checks = name == "device-checks";
  if checks && !matches!(config.target, Target::Np101Ep | Target::Np101Soc) {
    return Err("Device checks require np101-soc or np101-ep".into());
  }
  if !checks && name != "runtime" {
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
  let mut plan = Plan::new(&config, root, preview)?;
  plan.build_runtime(config.target, mode, checks)?;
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
    let messages = fs::read(stage.0.join("messages.jsonl")).map_err(error)?;
    report.summary["binaries"] = json!(artifacts::publish(
      Target::Rk1828,
      false,
      mode,
      &messages,
      &destination,
      Some(&stage.0)
    )?);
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

// Vendor GCC supplies the board ABI and sysroot. Its GNU linker predates the
// zifencei ELF attribute, so we select LLD for this target only.
fn lld_dir(env: &Environment) -> Query<std::path::PathBuf> {
  let mut cmd = Command::new("rustc");
  env.configure(&mut cmd);
  let out = cmd
    .args(["--print", "target-libdir"])
    .output()
    .map_err(|e| e.to_string())?;
  let lib = String::from_utf8(out.stdout).map_err(|e| e.to_string())?;
  let dir = Path::new(lib.trim())
    .parent()
    .ok_or("Missing host toolchain")?
    .join("bin/gcc-ld");
  if !out.status.success() || !dir.join("ld.lld").is_file() {
    return Err("Rust's bundled LLD is required for NP101 SoC".into());
  }
  Ok(dir)
}

impl<'a> Plan<'a> {
  fn new(config: &TargetArgs, root: &'a Path, preview: bool) -> Query<Self> {
    let env = config.resolve(root)?;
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

  fn cross_flags(&self, cmd: &mut Command) -> Query<()> {
    cmd.args(["--target", SOC_TRIPLE]);
    if !self.preview {
      let dir = lld_dir(&self.env)?;
      cmd.env(
        "CARGO_TARGET_RISCV64GC_UNKNOWN_LINUX_GNU_RUSTFLAGS",
        format!("-C link-arg=-B{}/ -C link-arg=-fuse-ld=lld", dir.display()),
      );
    }
    Ok(())
  }

  fn build_runtime(&mut self, target: Target, mode: Mode, checks: bool) -> Query<()> {
    use Target::*;
    let mut cmd = self.cargo("build", mode);
    match target {
      Host => {
        cmd.args([
          "-p",
          "specferry-inference",
          "-p",
          "specferry-supervise",
          "--bins",
        ]);
      }
      Np101Soc | Np101Ep => {
        if target == Np101Soc {
          self.cross_flags(&mut cmd)?;
        }
        cmd.args([
          "-p",
          "specferry-np101",
          "-p",
          "specferry-supervise",
          "--bins",
        ]);
        if checks {
          cmd.args(["--features", "specferry-np101/device-checks"]);
        }
      }
      Rk1828 => {
        cmd.args(["-p", "specferry-rk1828"]);
        for bin in RK_BINARIES.lines() {
          cmd.args(["--bin", bin]);
        }
      }
    }
    let variant = if target == Rk1828 { "rust" } else { "default" };
    let relative = Path::new("build/runtime")
      .join(target.to_string())
      .join(variant)
      .join(mode.name().to_ascii_lowercase());
    self.report.summary["artifacts"] = json!(relative);
    cmd.arg("--message-format=json-render-diagnostics");
    let messages = self.run(&mut cmd)?;
    if self.preview {
      return Ok(());
    }
    crate::common::output_dir(self.root, &relative).map_err(|e| e.to_string())?;
    let dest = self.root.join(relative);
    let binaries = artifacts::publish(target, checks, mode, &messages, &dest, None)?;
    self.report.summary["binaries"] = json!(binaries);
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
  if filter.is_some_and(|s| s.trim().is_empty() || s.starts_with('-')) {
    return Err("Supply a test name substring (not a flag) for --filter".into());
  }
  let mut plan = Plan::new(config, root, dry_run)?;
  let mut cargo = plan.cargo("test", mode);
  use Target::*;
  match config.target {
    Host => {
      cargo.args(["-p", "specferry-inference", "-p", "specferry-supervise"]);
    }
    Rk1828 => {
      cargo.args(["-p", "specferry-rk1828", "-p", "specferry-inference"]);
    }
    Np101Ep | Np101Soc => {
      cargo.args(["-p", "specferry-np101", "--lib"]);
      if config.target == Np101Soc {
        plan.cross_flags(&mut cargo)?;
        cargo.arg("--no-run");
        plan.report.summary["compile_only"] = json!(true);
      }
    }
  }
  if let Some(name) = filter {
    cargo.arg(name);
  }
  let out = plan.run(&mut cargo)?;
  if !dry_run && config.target != Np101Soc {
    let count: u64 = String::from_utf8_lossy(&out)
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
    plan.report.summary["passed"] = json!(count);
    if count == 0 {
      plan
        .report
        .errors
        .push("No tests selected. Run FILTER=NAME cmake --build --preset test-cli".into());
    }
  }
  Ok(plan.report)
}
