//! Shared by the external bootstrap and runtime builder. No CLI or board dependency.
use std::{
  fs, io,
  os::unix::fs::DirBuilderExt,
  path::{Path, PathBuf},
  process::Command,
};

pub fn host(config: &toml::Table) -> Result<&str, String> {
  match config.get("rk1828").and_then(|v| v.get("compile_host")) {
    None => Ok("local"),
    Some(value) => match value.as_str() {
      Some(host @ ("local" | "fpga03")) => Ok(host),
      _ => Err("Expected rk1828.compile_host = local or fpga03".into()),
    },
  }
}

pub struct Stage(pub PathBuf);

pub fn directory(root: &Path, relative: &Path) -> io::Result<PathBuf> {
  let mut path = root.to_owned();
  for part in relative {
    path.push(part);
    if path.is_symlink() {
      return Err(io::Error::other(format!(
        "Unexpected symlink: {}",
        path.display()
      )));
    }
    fs::create_dir_all(&path)?;
  }
  Ok(path)
}

pub fn fetch(root: &Path, kind: &str, mode: &str) -> io::Result<Stage> {
  let parent = directory(root, Path::new("build/intermediate"))?;
  let path = parent.join(format!(
    ".cross-{}-{kind}-{}",
    std::process::id(),
    std::time::SystemTime::now()
      .duration_since(std::time::UNIX_EPOCH)
      .unwrap_or_default()
      .as_nanos()
  ));
  fs::DirBuilder::new().mode(0o700).create(&path)?;
  let stage = Stage(path);
  eprintln!("Cross build staging: {}", stage.0.display());
  let status = Command::new("bash")
    .current_dir(root)
    .args(["tools/build/rk1828/cross.sh", kind, mode])
    .arg(&stage.0)
    .status()?;
  if !status.success() {
    return Err(io::Error::other(format!(
      "fpga03 {kind} cross build failed: {status}"
    )));
  }
  Ok(stage)
}

impl Stage {
  pub fn published(self) {
    let Ok(path) = fs::read_to_string(self.0.join("remote-stage")) else {
      eprintln!("Missing remote stage; retained {}", self.0.display());
      return;
    };
    let valid = path
      .strip_prefix("/tmp/specferry-source.")
      .is_some_and(|id| id.len() == 8 && id.bytes().all(|b| b.is_ascii_alphanumeric()));
    if !valid
      || !Command::new("ssh")
        .args([
          "-nT",
          "-o",
          "BatchMode=yes",
          "fpga03",
          "rm",
          "-rf",
          "--",
          &path,
        ])
        .status()
        .is_ok_and(|s| s.success())
    {
      eprintln!("Remote cleanup failed; retained {}", self.0.display());
      return;
    }

    if let Err(e) = fs::remove_dir_all(&self.0) {
      eprintln!("Could not remove {}: {e}", self.0.display());
    }
  }
}
