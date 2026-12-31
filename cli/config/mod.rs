//! Resolve checkout-local build settings without mutating the caller's environment.
mod layout;
pub(crate) use layout::{inspect, Mode};
mod rust_tools;

use crate::common::{repository, Query, Report};
use clap::ValueEnum;
use serde_json::json;
use std::{
  collections::BTreeMap,
  env,
  ffi::OsString,
  fmt, fs,
  path::{Path, PathBuf},
  process::Command,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum Target {
  Host,
  Rk1828,
  Np101Ep,
  Np101Soc,
}

const SHARED_PATHS: &[&str] = &["rust_bin", "cargo_home"];

impl Target {
  pub(crate) fn path_keys(self) -> impl Iterator<Item = &'static str> {
    let specific: &[&str] = match self {
      Self::Host => &[],
      Self::Rk1828 => &["sdk_include", "sdk_lib", "bindgen", "libclang"],
      Self::Np101Ep => &["sdk_include", "sdk_lib", "bindgen", "libclang"],
      Self::Np101Soc => &["sdk_include", "sdk_lib", "toolchain", "bindgen", "libclang"],
    };
    SHARED_PATHS.iter().chain(specific).copied()
  }
}

impl fmt::Display for Target {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(self.to_possible_value().unwrap().get_name())
  }
}

pub fn settings(root: &Path) -> Query<toml::Table> {
  if !repository(root) {
    return Err("Specify a SpecFerry checkout with --location".into());
  }
  let path = root.join(".specferry/local.toml");
  match fs::read_to_string(&path) {
    Ok(s) => s.parse().map_err(|e| format!("{}: {e}", path.display())),
    Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(toml::Table::new()),
    Err(e) => Err(format!("{}: {e}", path.display())),
  }
}

pub struct TargetArgs {
  pub target: Target,
  overrides: Vec<String>,
}

impl TargetArgs {
  pub fn new(adapter: &str, overrides: Vec<String>) -> Query<Self> {
    Ok(Self {
      target: Target::from_str(adapter, false)?,
      overrides,
    })
  }
  pub fn exports(&self, root: &Path) -> Query<String> {
    let mut output = String::new();
    for (key, path) in self.resolve(root)?.vars {
      let value = path.to_str().ok_or_else(|| format!("Non-UTF-8 {key}"))?;
      if value.chars().any(char::is_control) {
        return Err(format!("Control character in {key}"));
      }
      let quoted = shlex::try_quote(value).map_err(|e| e.to_string())?;
      output.push_str(&format!("export {key}={quoted}\n"));
    }
    Ok(output)
  }
}

impl TargetArgs {
  pub fn check(&self, root: &Path) -> Query<Report> {
    let mut report = self.env(root)?;
    report.errors = std::mem::take(&mut report.warnings);
    report.summary["ready"] = json!(report.errors.is_empty());
    Ok(report)
  }
}

pub struct Environment {
  pub vars: BTreeMap<&'static str, PathBuf>,
  pub missing: Vec<String>,
}

impl Environment {
  pub fn configure(&self, command: &mut Command) {
    command.envs(&self.vars);
  }
}

fn binary(path: &Path, name: &str) -> Option<PathBuf> {
  env::split_paths(path)
    .filter(|p| p.is_absolute())
    .map(|p| p.join(name))
    .find(|p| p.is_file())
}

// Distributions may install versioned Clang pairs without an unversioned alias.
fn system_clang() -> Option<u32> {
  fs::read_dir("/usr/bin")
    .ok()?
    .flatten()
    .filter_map(|file| {
      let name = file.file_name();
      let version: u32 = name.to_str()?.strip_prefix("clang-")?.parse().ok()?;
      Path::new(&format!("/usr/bin/clang++-{version}"))
        .is_file()
        .then_some(version)
    })
    .max()
}

impl TargetArgs {
  pub fn resolve(&self, root: &Path) -> Query<Environment> {
    use Target::*;
    let mut cfg = settings(root)?;
    let section = self.target.to_string();
    let mut local = cfg
      .remove(&section)
      .unwrap_or(toml::Value::Table(toml::Table::new()));
    let table = local
      .as_table_mut()
      .ok_or("Expected target configuration table")?;
    for pair in &self.overrides {
      let (key, value) = pair.split_once('=').ok_or("Expected --set KEY=PATH")?;
      if !self.target.path_keys().any(|name| name == key) {
        return Err(format!("Unknown path setting {key} for {section}"));
      }
      table.insert(key.into(), toml::Value::String(value.into()));
    }
    let path = |key: &str| -> Query<Option<PathBuf>> {
      let common = SHARED_PATHS.contains(&key);
      let value = table.get(key).or_else(|| {
        if common {
          cfg.get("host")?.get(key)
        } else {
          None
        }
      });
      value
        .map(|v| {
          v.as_str()
            .filter(|s| !s.is_empty())
            .map(|s| root.join(s))
            .ok_or_else(|| format!("Expected path for {key}"))
        })
        .transpose()
    };
    let mut vars = BTreeMap::new();
    let mut missing = Vec::new();
    // Keep the compiled CLI ahead of any other checkout on PATH.
    let mut dirs = Vec::new();
    dirs.push(root.join("build"));
    dirs.push(root.to_path_buf());
    let old = env::var_os("PATH");
    let inherited_path = Path::new(old.as_deref().unwrap_or_default());
    let mut rust = path("rust_bin")?;
    if rust.is_none() {
      rust = rust_tools::discover(inherited_path, Path::new("/usr/lib"));
      if rust.is_none() {
        missing.push(format!("rustc and cargo >= {}", rust_tools::MINIMUM));
      }
    }
    if let Some(rust) = rust {
      for name in ["rustc", "cargo"] {
        if !rust.join(name).is_file() {
          return Err(format!("Missing {name} in rust_bin {}", rust.display()));
        }
      }
      // Do not move a system directory ahead of unrelated tools on PATH.
      let already_selected = ["rustc", "cargo"]
        .iter()
        .all(|name| binary(inherited_path, name) == Some(rust.join(name)));
      if !already_selected && !dirs.contains(&rust) {
        dirs.push(rust);
      }
    }
    let inherited = old
      .iter()
      .flat_map(env::split_paths)
      .filter(|p| !dirs.contains(p));
    let search =
      env::join_paths(dirs.iter().cloned().chain(inherited)).map_err(|e| e.to_string())?;
    let search = PathBuf::from(search);
    // Keep the compiler names on PATH so a system ccache wrapper stays active.
    let clang = system_clang();
    vars.insert(
      "CCACHE_DIR",
      env::var_os("CCACHE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("build/intermediate/ccache")),
    );
    for (key, executable) in [("CC", "clang"), ("CXX", "clang++")] {
      let default =
        clang.and_then(|version| binary(inherited_path, &format!("{executable}-{version}")));
      if let Some(tool) = env::var_os(key)
        .map(PathBuf::from)
        .or(default)
        .or_else(|| binary(inherited_path, executable))
      {
        vars.insert(key, tool);
      } else {
        missing.push(executable.into());
      }
    }
    let cache = root.join(".cache/specferry/cargo");
    if let Some(home) = path("cargo_home")?
      .or_else(|| env::var_os("CARGO_HOME").map(PathBuf::from))
      .or_else(|| cache.join("registry").is_dir().then_some(cache))
    {
      vars.insert("CARGO_HOME", home);
    }
    enum Required {
      Directory,
      File,
      Contains(&'static str),
    }
    use Required::*;
    let mut add = |name, key: &str, default: Option<PathBuf>, required: Required| -> Query<()> {
      if let Some(p) = path(key)?.or(default) {
        let found = match required {
          Directory => p.is_dir(),
          File => p.is_file(),
          Contains(child) => p.join(child).is_file(),
        };
        if !found {
          missing.push(format!("{key} ({})", p.display()));
        }
        vars.insert(name, p);
      } else {
        missing.push(key.to_owned());
      }
      Ok(())
    };
    match self.target {
      Host => (),
      Rk1828 => {
        let include = ["/usr/include/rknn3", "/usr/include", "/usr/local/include"]
          .map(PathBuf::from)
          .into_iter()
          .find(|d| d.join("rknn3_api.h").is_file());
        add(
          "RKNN3_INCLUDE_DIR",
          "sdk_include",
          include,
          Contains("rknn3_api.h"),
        )?;
        add(
          "RKNN3_LIBRARY",
          "sdk_lib",
          Some("/usr/lib/librknn3_api.so".into()),
          File,
        )?;
      }
      Np101Soc | Np101Ep => {
        let ep = self.target == Np101Ep;
        add(
          "NP101_SDK_INCLUDE_DIR",
          "sdk_include",
          ep.then(|| "/usr/inc".into()),
          Contains("acuity-ovxlib-dev/vsi_nn_pub.h"),
        )?;
        add(
          "NP101_SDK_LIBRARY_DIR",
          "sdk_lib",
          ep.then(|| "/usr/lib/ljmicro".into()),
          Directory,
        )?;
        if !ep {
          add(
            "NP101_TOOLCHAIN_ROOT",
            "toolchain",
            None,
            Contains("bin/riscv64-unknown-linux-gnu-gcc"),
          )?;
        }
      }
    }
    if self.target != Host {
      add("BINDGEN", "bindgen", binary(&search, "bindgen"), File)?;
      if let Some(p) = path("libclang")? {
        if !p.exists() {
          missing.push("libclang".into());
        }
        vars.insert("LIBCLANG_PATH", p);
      }
    }
    match self.target {
      Rk1828 if env::consts::ARCH != "aarch64" => missing.push("ARM64 host".into()),
      Np101Ep if env::consts::ARCH != "x86_64" => missing.push("x86_64 host".into()),
      _ => (),
    }
    if let Some(root) = vars.get("NP101_TOOLCHAIN_ROOT") {
      let linker = root.join("bin/riscv64-unknown-linux-gnu-gcc");
      vars.insert("NP101_SDK_CC", linker.clone());
      vars.insert("CARGO_TARGET_RISCV64GC_UNKNOWN_LINUX_GNU_LINKER", linker);
    }
    vars.insert("PATH", search);
    Ok(Environment { vars, missing })
  }

  pub fn env(&self, root: &Path) -> Query<Report> {
    Ok(self.resolve(root)?.report(self.target))
  }
}

impl Environment {
  pub(crate) fn report(&self, target: Target) -> Report {
    let mut report = Report::new(&["variable", "value"]);
    report.summary = json!({"target":target.to_string()});
    for (key, path) in &self.vars {
      report.rows.push(json!({"variable":key,"value":path}));
    }
    report.warnings = self.missing.clone();
    report
  }
}

impl TargetArgs {
  pub fn execute(&self, root: &Path, argv: &[OsString]) -> Query<Report> {
    let (program, args) = argv.split_first().ok_or("Missing local command after --")?;
    let mut command = Command::new(program);
    command.args(args).current_dir(root);
    self.resolve(root)?.configure(&mut command);
    let status = command.status().map_err(|e| e.to_string())?;
    if !status.success() {
      return Err(format!("Command failed: {status}"));
    }
    let mut report = Report::new(&[]);
    report.summary = json!({"exit":0});
    Ok(report)
  }
}

#[test]
fn separate_platform_settings_and_override_precedence() {
  let root = std::env::temp_dir().join(format!("specferry-paths-{}", std::process::id()));
  fs::create_dir(&root).unwrap();
  fs::create_dir_all(root.join("framework/inference")).unwrap();
  fs::create_dir(root.join(".specferry")).unwrap();
  fs::write(root.join("Cargo.toml"), "").unwrap();
  fs::write(
    root.join(".specferry/local.toml"),
    "[host]\ncargo_home='cached'\n[np101-ep]\nsdk_lib='host-only'",
  )
  .unwrap();
  let mut config = TargetArgs {
    target: Target::Np101Soc,
    overrides: vec![],
  };
  let soc = config.resolve(&root).unwrap();
  assert!(!soc.vars.contains_key("NP101_SDK_LIBRARY_DIR"));
  assert_eq!(soc.vars["CARGO_HOME"], root.join("cached"));
  config.overrides.push("toolchain=toolchain".into());
  let partial = config.resolve(&root).unwrap();
  assert_eq!(
    partial.vars["NP101_SDK_CC"],
    root.join("toolchain/bin/riscv64-unknown-linux-gnu-gcc")
  );
  config.target = Target::Np101Ep;
  assert!(config.resolve(&root).is_err());
  config.overrides.clear();
  config.overrides.push("sdk_lib=other".into());
  let mut command = Command::new("true");
  let original = env::var_os("CARGO_HOME");
  let ep = config.resolve(&root).unwrap();
  ep.configure(&mut command);
  assert_eq!(ep.vars["NP101_SDK_LIBRARY_DIR"], root.join("other"));
  assert_eq!(env::var_os("CARGO_HOME"), original);
  fs::remove_dir_all(root).unwrap();
}
