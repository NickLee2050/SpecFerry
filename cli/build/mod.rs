use crate::common::{Query, Report};
use crate::config::Environment;
use crate::config::{Target, TargetArgs};
use clap::ValueEnum;
use serde_json::json;
use std::path::Path;
use std::{fs, process::Command};

#[derive(Clone, Copy, ValueEnum, PartialEq)]
enum Backend {
  Cpp,
  Rust,
  All,
}

struct Build {
  config: TargetArgs,
  cli: bool,
  backend: Option<Backend>,
  dry_run: bool,
}

pub fn program(
  root: &Path,
  name: &str,
  adapter: &str,
  implementation: Option<&str>,
  preview: bool,
) -> Query<Report> {
  let config = TargetArgs::new(adapter, vec![])?;
  if name == "cli" && (config.target != Target::Host || implementation.is_some()) {
    return Err("The CLI requires native without --implementation".into());
  }
  Build {
    config,
    cli: name == "cli",
    backend: implementation
      .map(|s| Backend::from_str(s, false))
      .transpose()?,
    dry_run: preview,
  }
  .run(root)
}

struct Plan<'a> {
  root: &'a Path,
  env: Environment,
  preview: bool,
  report: Report,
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
    }
    Ok(())
  }

  fn native(&mut self, target: Target, backend: Backend, debug: bool, test: bool) -> Query<()> {
    use Target::*;
    let mode = if debug { "Debug" } else { "Release" };
    let variant = match (target, backend) {
      (Rk1828, Backend::Rust) => "rust",
      (Rk1828, _) => "cpp",
      _ => "default",
    };
    let config = Path::new(&target.to_string())
      .join(variant)
      .join(mode.to_ascii_lowercase());
    let dir = Path::new("build/intermediate/cmake").join(&config);
    let runtime = Path::new("build/runtime").join(&config);
    let platform = match target {
      Host => "host",
      Rk1828 => "rk1828",
      Np101Ep => "ep",
      Np101Soc => "soc",
    };
    let mut configure = Command::new("cmake");
    configure
      .args(["-S", ".", "-B"])
      .arg(&dir)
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
        if let Some(path) = self.env.vars.get(var) {
          configure.arg(format!("-D{key}={}", path.display()));
        } else {
          configure.arg(format!("-U{key}"));
        }
      }
    }
    let mut build = Command::new("cmake");
    build.arg("--build").arg(&dir);
    if target == Rk1828 {
      let native = if variant == "rust" { "ON" } else { "OFF" };
      configure
        .arg("-DSPECFERRY_BUILD_RK1828_RUST=ON")
        .arg(format!("-DSPECFERRY_NATIVE_RKNN3={native}"));
      if !test {
        build.args([
          "--target",
          "specferry_rk1828_gemma_session",
          "specferry_rk1828_dense_generate",
          "specferry_rk1828_qwen4_generate",
        ]);
      }
    }
    // Load paths from the resolved child environment after selecting the target.
    configure.args(["-C", "cmake/cli.cmake"]);
    let first_command = self.report.rows.len();
    self.step(&mut configure)?;
    self.step(&mut build)?;
    if !self.preview {
      let record = serde_json::to_vec_pretty(&json!({
        "target":target.to_string(),"backend":variant,"mode":mode,
        "cache":"CMakeCache.txt","commands":&self.report.rows[first_command..],
        "artifacts":runtime
      }))
      .map_err(|e| e.to_string())?;
      fs::write(self.root.join(&dir).join("build.json"), record).map_err(|e| e.to_string())?;
    }
    if test {
      self.step(
        Command::new("ctest")
          .arg("--test-dir")
          .arg(dir)
          .arg("--output-on-failure"),
      )?;
    }
    Ok(())
  }
}

impl Build {
  pub fn run(&self, root: &Path) -> Query<Report> {
    let target = self.config.target;
    if self.backend.is_some() && target != Target::Rk1828 {
      return Err("Only rk1828 supports --implementation".into());
    }
    let mut plan = Plan::new(&self.config, root, self.dry_run, !self.cli)?;
    if target == Target::Host {
      let mut cargo = Command::new("cargo");
      cargo.args(["build", "--offline", "--locked"]);
      if self.cli {
        plan.report.summary["target"] = json!("cli");
        cargo.args([
          "-p",
          env!("CARGO_PKG_NAME"),
          "--target-dir",
          "build/intermediate/cargo",
        ]);
        plan.step(&mut cargo)?;
        return Ok(plan.report);
      }
      cargo.arg("--release");
      plan.step(&mut cargo)?;
    }
    match self.backend.unwrap_or(Backend::Rust) {
      Backend::All => {
        for backend in [Backend::Cpp, Backend::Rust] {
          plan.native(target, backend, false, false)?;
        }
      }
      backend => plan.native(target, backend, false, false)?,
    }
    Ok(plan.report)
  }
}

pub fn test(root: &Path, config: &TargetArgs, dry_run: bool) -> Query<Report> {
  let target = config.target;
  if target == Target::Np101Soc && !dry_run {
    return Err("Cross-built tests require supervised execution. Use --dry-run to inspect.".into());
  }
  let mut plan = Plan::new(config, root, dry_run, target != Target::Host)?;
  if matches!(target, Target::Host | Target::Rk1828) {
    let mut cargo = Command::new("cargo");
    cargo.args(["test", "--locked", "--offline"]);
    if target == Target::Rk1828 {
      cargo.args([
        "-p",
        "specferry-rk1828",
        "--features",
        "native-sdk,native-delta",
      ]);
    }
    plan.step(&mut cargo)?;
  }
  if target != Target::Host {
    plan.native(target, Backend::Rust, false, true)?;
  }
  Ok(plan.report)
}
