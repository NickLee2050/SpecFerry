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

impl Drop for Stage {
  fn drop(&mut self) {
    if let Err(e) = fs::remove_dir_all(&self.0) {
      eprintln!("Could not remove {}: {e}", self.0.display());
    }
  }
}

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
  let path = parent.join(format!(".cross-{}-{kind}", std::process::id()));
  fs::DirBuilder::new().mode(0o700).create(&path)?;
  let stage = Stage(path);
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
