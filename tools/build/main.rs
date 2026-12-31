//! Independent workspace build task. No CLI, scheduler or device SDK dependency.
mod publish;
mod rk1828;
use std::{
  env, fs, io,
  path::{Path, PathBuf},
  process::{Command, Stdio},
};

type Query<T> = Result<T, String>;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
  Release,
  Debug,
}

impl Mode {
  fn directory(self) -> &'static str {
    match self {
      Self::Release => "release",
      Self::Debug => "debug",
    }
  }

  fn cli_link(self) -> PathBuf {
    Path::new("intermediate/cargo")
      .join(self.directory())
      .join("specferry")
  }

  fn cli_path(self, root: &Path) -> PathBuf {
    root.join("build").join(self.cli_link())
  }
}

fn cargo(root: &Path) -> Query<(Command, bool)> {
  let local = root.join(".specferry/local.toml");
  let config: toml::Table = match fs::read_to_string(&local) {
    Ok(text) => toml::from_str(&text).map_err(|e| format!("Invalid local configuration: {e}"))?,
    Err(e) if e.kind() == io::ErrorKind::NotFound => toml::Table::new(),
    Err(e) => return Err(format!("{}: {e}", local.display())),
  };
  let setting = |key: &str| -> Query<Option<PathBuf>> {
    config
      .get("host")
      .and_then(|host| host.get(key))
      .map(|value| {
        value
          .as_str()
          .filter(|s| !s.is_empty())
          .map(|s| root.join(s))
          .ok_or_else(|| format!("Expected a path for host.{key}"))
      })
      .transpose()
  };
  let mut command = if let Some(dir) = setting("rust_bin")? {
    let mut cmd = Command::new(dir.join("cargo"));
    cmd.env("RUSTC", dir.join("rustc"));
    cmd
  } else {
    Command::new("cargo")
  };
  if let Some(home) = setting("cargo_home")? {
    command.env("CARGO_HOME", home);
  }
  command.current_dir(root);
  let host = match env::var("COMPILE_HOST").as_deref() {
    Ok("local") => "local",
    Ok("fpga03") => "fpga03",
    Err(env::VarError::NotPresent) => rk1828::host(&config)?,
    _ => return Err("Expected COMPILE_HOST=local or fpga03".into()),
  };
  Ok((command, host == "fpga03"))
}

fn run(root: &Path, mut cmd: Command, action: &str) -> Query<()> {
  let mode = match action {
    "cli" | "test-cli" => Mode::Release,
    "cli-debug" => Mode::Debug,
    _ => return Err("Use cmake --build --preset cli, cli-debug or test-cli".into()),
  };
  let _lock = publish::lock(root).map_err(|e| e.to_string())?;
  publish::check_build(root, mode)?;
  let test = action == "test-cli";
  cmd.arg(if test { "test" } else { "build" });
  cmd.args([
    "--locked",
    "-p",
    "specferry",
    "--target-dir",
    "build/intermediate/cargo",
  ]);
  if mode == Mode::Release {
    cmd.arg("--release");
  }
  if test {
    cmd.args(["-p", "specferry-build"]);
    if let Some(filter) = env::var_os("FILTER").filter(|s| !s.is_empty()) {
      cmd.arg("--").arg("--").arg(filter);
    }
  } else {
    cmd.args([
      "--bin",
      "specferry",
      "--message-format=json-render-diagnostics",
    ]);
  }
  let out = cmd
    .stderr(Stdio::inherit())
    .output()
    .map_err(|e| e.to_string())?;
  if test {
    let text = String::from_utf8_lossy(&out.stdout);
    print!("{text}");
    if out.status.success()
      && !text
        .lines()
        .any(|s| s.starts_with("test ") && s.ends_with(" ... ok"))
    {
      return Err("No matching tests passed".into());
    }
  }
  if !out.status.success() {
    return Err(format!("Cargo failed ({})", out.status));
  }
  if !test {
    let exe = mode.cli_path(root);
    publish::check_artifact(&out.stdout, &exe, mode)?;
    if mode == Mode::Release {
      publish::publish(root).map_err(|e| format!("Cannot publish build/specferry: {e}"))?;
      println!("Ready: build/specferry");
    } else {
      println!("Ready: {}", exe.strip_prefix(root).unwrap().display());
    }
  }
  Ok(())
}

fn cross(root: &Path, mode: Mode) -> Query<()> {
  let error = |e: io::Error| e.to_string();
  let _lock = publish::lock(root).map_err(error)?;
  publish::check_build(root, mode)?;
  let stage = rk1828::fetch(root, "cli", mode.directory()).map_err(error)?;
  let pending = stage.0.join("specferry");
  let events = fs::read(stage.0.join("messages.jsonl")).map_err(error)?;
  publish::check_cargo(&events, &pending, mode, true)?;
  let release = Path::new("build/intermediate/cargo").join(mode.directory());
  rk1828::directory(root, &release).map_err(error)?;
  publish::check_build(root, mode)?;
  fs::rename(pending, mode.cli_path(root)).map_err(error)?;
  if mode == Mode::Release {
    publish::publish(root).map_err(error)?;
    println!("Ready: build/specferry");
  } else {
    println!("Ready: {}", release.join("specferry").display());
  }
  stage.published();
  Ok(())
}

fn main() -> Query<()> {
  let root = Path::new(env!("CARGO_MANIFEST_DIR"))
    .parent()
    .unwrap()
    .parent()
    .unwrap();
  let (cmd, remote) = cargo(root)?;
  let action = env::args().nth(1).unwrap_or_default();
  match (remote, action.as_str()) {
    (true, "cli") => cross(root, Mode::Release),
    (true, "cli-debug") => cross(root, Mode::Debug),
    _ => run(root, cmd, &action),
  }
}

#[test]
fn cli_build_failure_or_debug_never_switches_release() {
  use std::os::unix::fs::PermissionsExt;
  let root = env::temp_dir().join(format!("sf-external-build-{}", std::process::id()));
  fs::create_dir(&root).unwrap();
  let executable = Mode::Release.cli_path(&root);
  fs::create_dir_all(executable.parent().unwrap()).unwrap();
  let entry = root.join("build/specferry");
  fs::write(&executable, "previous version").unwrap();
  fs::set_permissions(&executable, fs::Permissions::from_mode(0o700)).unwrap();
  publish::publish(&root).unwrap();
  let stub = root.join("cargo");
  fs::write(
    &stub,
    "#!/bin/sh\nprintf broken > build/intermediate/cargo/release/specferry\nexit 8\n",
  )
  .unwrap();
  fs::set_permissions(&stub, fs::Permissions::from_mode(0o700)).unwrap();
  let command = || {
    let mut command = Command::new(&stub);
    command.current_dir(&root);
    command
  };
  for action in ["cli", "test-cli"] {
    assert!(run(&root, command(), action).is_err());
    assert_eq!(fs::read_to_string(&executable).unwrap(), "broken");
    assert_eq!(fs::read_to_string(&entry).unwrap(), "previous version");
  }
  fs::write(
    &stub,
    r#"#!/bin/sh
path="$PWD/build/intermediate/cargo/debug/specferry"
mkdir -p "$(dirname "$path")"
printf debug > "$path"
chmod 700 "$path"
printf '{"reason":"compiler-artifact","target":{"name":"specferry"},"executable":"%s",' "$path"
printf '"profile":{"test":false,"opt_level":"0"}}\n'
"#,
  )
  .unwrap();
  run(&root, command(), "cli-debug").unwrap();
  assert_eq!(
    fs::read_to_string(Mode::Debug.cli_path(&root)).unwrap(),
    "debug"
  );
  assert_eq!(fs::read_to_string(entry).unwrap(), "previous version");
  fs::remove_dir_all(&root).unwrap();
}
