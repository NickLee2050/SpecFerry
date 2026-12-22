use super::Query;
use std::path::{Path, PathBuf};

pub const RK_RUNS: &str = ".cache/rk1828";
pub const NP_RUNS: &str = ".cache/runs";

/// Generation uses a request index. Resident benchmarks append a repeat index.
pub(crate) fn is_measurement_file(name: &str) -> bool {
  let Some(indices) = name
    .strip_prefix("measured.")
    .and_then(|s| s.strip_suffix(".json"))
  else {
    return false;
  };
  let valid = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
  match indices.split_once('.') {
    Some((request, repeat)) => valid(request) && valid(repeat),
    None => valid(indices),
  }
}

/// Create a project-owned path one directory at a time, refusing symbolic links.
pub(crate) fn output_dir(root: &Path, relative: &Path) -> std::io::Result<()> {
  let mut path = root.to_owned();
  for part in relative.components() {
    let std::path::Component::Normal(name) = part else {
      return Err(std::io::Error::other("Invalid project output path"));
    };
    path.push(name);
    match std::fs::create_dir(&path) {
      Ok(()) => {}
      Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
        if !path.symlink_metadata()?.is_dir() {
          return Err(std::io::Error::other(format!(
            "Expected a directory: {}",
            path.display()
          )));
        }
      }
      Err(e) => return Err(e),
    }
  }
  Ok(())
}

pub fn repository(path: &Path) -> bool {
  path.join("CMakeLists.txt").is_file() && path.join("tools/benchmark").is_dir()
}

pub fn locate(explicit: Option<&Path>) -> Query<PathBuf> {
  if let Some(path) = explicit {
    return path
      .canonicalize()
      .map_err(|e| format!("{}: {e}", path.display()));
  }
  let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
  cwd
    .ancestors()
    .find(|p| repository(p))
    .map(Path::to_owned)
    .ok_or_else(|| "Outside a SpecFerry checkout. Specify --location.".into())
}

#[test]
fn output_paths_do_not_follow_links() -> std::io::Result<()> {
  let root = std::env::temp_dir().join(format!("sf-path-{}", std::process::id()));
  std::fs::create_dir(&root)?;
  output_dir(&root, Path::new(RK_RUNS))?;
  std::os::unix::fs::symlink("rk1828", root.join(".cache/transfers"))?;
  assert!(output_dir(&root, Path::new(".cache/transfers/sample")).is_err());
  assert!(!root.join(RK_RUNS).join("sample").exists());
  std::fs::remove_dir_all(root)
}

// Paths derived from records must stay inside the selected evidence directory.
pub fn child(base: &Path, name: &str) -> Query<PathBuf> {
  let path = base.join(name);
  let resolved = locate(Some(&path))?;
  if !resolved.starts_with(base) || !resolved.is_file() {
    return Err(format!(
      "Not a regular file within the selected location: {}",
      path.display()
    ));
  }
  Ok(resolved)
}
