//! Source discovery for working-tree analysis and formatting.
use super::Query;
use std::{
  collections::BTreeSet,
  path::{Path, PathBuf},
  process::Command,
};

pub(crate) fn files(root: &Path, selectors: &[PathBuf]) -> Query<BTreeSet<PathBuf>> {
  let output = Command::new("git")
    .current_dir(root)
    .args([
      "--literal-pathspecs",
      "ls-files",
      "-z",
      "--cached",
      "--others",
    ])
    .args(["--exclude-standard", "--"])
    .args(selectors.iter().map(|path| {
      if path.as_os_str().is_empty() {
        Path::new(".")
      } else {
        path.as_path()
      }
    }))
    .output()
    .map_err(|e| format!("git ls-files: {e}"))?;
  if !output.status.success() {
    return Err(String::from_utf8_lossy(&output.stderr).into_owned());
  }
  let files = std::str::from_utf8(&output.stdout)
    .map_err(|e| format!("Non-UTF-8 source path: {e}"))?
    .split_terminator('\0')
    .map(PathBuf::from)
    .filter(|path| language(path).is_some())
    .filter(|path| {
      let full = root.join(path);
      full.is_file() && full.canonicalize().is_ok_and(|p| p == full)
    })
    .collect::<BTreeSet<_>>();
  Ok(files)
}

pub(crate) fn language(path: &Path) -> Option<&'static str> {
  if path.starts_with(".cache") || path.starts_with("build") {
    return None;
  }
  match path.file_name()?.to_str()? {
    "Makefile" | "GNUmakefile" => return Some("makefile"),
    "CMakeLists.txt" => return Some("cmake"),
    _ => {}
  }
  match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
    "cmake" => Some("cmake"),
    "sh" | "bash" => Some("shell"),
    "c" => Some("c"),
    "rs" => Some("rust"),
    "cc" | "cpp" | "cxx" | "h" | "hh" | "hpp" | "hxx" | "ipp" | "tpp" => Some("cpp"),
    "py" => Some("python"),
    _ => None,
  }
}
