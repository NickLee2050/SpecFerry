use super::{json, Command, Path, Plan, Query, Report, TargetArgs};
use std::{collections::BTreeSet, path::PathBuf};

fn sources(root: &Path, paths: &[PathBuf]) -> Query<BTreeSet<PathBuf>> {
  let mut selectors = Vec::new();
  for path in paths {
    let absolute = root.join(path);
    let resolved = absolute
      .canonicalize()
      .map_err(|e| format!("{}: {e}", path.display()))?;
    if path.as_os_str().is_empty() || resolved != absolute || !resolved.starts_with(root) {
      return Err(format!(
        "Expected a project path without symlinks: {}",
        path.display()
      ));
    }
    selectors.push(absolute.strip_prefix(root).unwrap().to_owned());
  }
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
    .filter(|path| !path.starts_with(".cache") && !path.starts_with("build"))
    .filter(|path| language(path).is_some())
    .filter(|path| {
      let full = root.join(path);
      full.is_file() && full.canonicalize().is_ok_and(|p| p == full)
    })
    .collect::<BTreeSet<_>>();
  for selector in selectors {
    if !files.iter().any(|p| p.starts_with(&selector)) {
      return Err(format!(
        "No eligible Rust, C++ or Python sources under {}",
        root.join(selector).display()
      ));
    }
  }
  Ok(files)
}

fn language(path: &Path) -> Option<&'static str> {
  match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
    "rs" => Some("rust"),
    "cc" | "cpp" | "cxx" | "h" | "hh" | "hpp" | "hxx" | "ipp" | "tpp" => Some("cpp"),
    "py" => Some("python"),
    _ => None,
  }
}

pub fn format(root: &Path, paths: &[PathBuf], check: bool, dry_run: bool) -> Query<Report> {
  let config = TargetArgs::new("host", vec![])?;
  let mut plan = Plan::new(&config, root, true, false)?;
  plan.preview = dry_run;
  let all = paths.is_empty();
  let files = if all {
    if !check {
      return Err("Specify paths to format".into());
    }
    plan.report.extend_columns(&["status"]);
    BTreeSet::new()
  } else {
    plan.report = Report::new(&["step", "files", "status"]);
    let files = sources(root, paths)?;
    plan.report.summary = json!({"files": files.len(), "selected": paths});
    files
  };
  plan.report.summary["preview"] = json!(dry_run);
  plan.report.summary["check"] = json!(check);
  for (step, program, args) in [
    (
      "rust",
      "rustfmt",
      &["--edition", "2021", "--config", "skip_children=true"][..],
    ),
    ("cpp", "python3", &["tools/format/cpp.py"]),
    ("python", "python3", &["tools/format/python.py"]),
    ("width", "bash", &["tools/format/check-width.sh"]),
  ] {
    let selected = files
      .iter()
      .filter(|p| step == "width" || language(p) == Some(step))
      .collect::<Vec<_>>();
    if !all && selected.is_empty() {
      continue;
    }
    let mut command = if all && step == "rust" {
      let mut cargo = Command::new("cargo");
      cargo.args(["fmt", "--all"]);
      cargo
    } else {
      let mut command = Command::new(program);
      command.args(args);
      command
    };
    if check && step != "width" {
      command.arg("--check");
    }
    if !all {
      if step != "width" {
        command.arg("--");
      }
      command.args(&selected);
    }
    let index = plan.report.rows.len();
    let status = match plan.step(&mut command) {
      Err(e) if index == plan.report.rows.len() => return Err(e),
      Err(e) => {
        plan.report.errors.push(e);
        "failed"
      }
      Ok(()) if dry_run => "preview",
      Ok(()) => "passed",
    };
    let row = &mut plan.report.rows[index];
    row["status"] = json!(status);
    row["step"] = json!(step);
    if !all {
      row["files"] = json!(selected.len());
    }
  }
  Ok(plan.report)
}

#[test]
fn scoped_format_preview_limits_paths_and_stops_module_recursion() {
  use std::{fs, os::unix::fs::symlink};

  let root = std::env::temp_dir().join(format!("sf-format-{}", std::process::id()));
  fs::create_dir(&root).unwrap();
  let root = root.canonicalize().unwrap();
  assert!(Command::new("git")
    .args(["init", "-q"])
    .current_dir(&root)
    .status()
    .unwrap()
    .success());
  for dir in ["tools/benchmark", "cli/build", "build", ".cache"] {
    fs::create_dir_all(root.join(dir)).unwrap();
  }
  for file in [
    "CMakeLists.txt",
    "cli/build/mod.rs",
    "cli/build/child.rs",
    "build/tmp.rs",
    ".cache/tmp.cpp",
    "script.py",
    "note.md",
    "a b.hpp",
  ] {
    fs::write(root.join(file), "").unwrap();
  }
  symlink("script.py", root.join("link.py")).unwrap();
  let files = sources(&root, &[".".into(), "cli/build".into()]).unwrap();
  assert_eq!(files.len(), 4);
  for path in ["build", ".cache", "link.py", "note.md", "..", ""] {
    assert!(sources(&root, &["cli/build".into(), path.into()]).is_err());
  }
  let report = format(
    &root,
    &["cli/build/mod.rs".into(), "a b.hpp".into()],
    true,
    true,
  )
  .unwrap();
  assert_eq!(report.rows.len(), 3);
  let command = report.rows[0]["command"].as_str().unwrap();
  assert!(command.contains("skip_children=true") && command.contains("--check"));
  assert!(!command.contains("child.rs"));
  assert_eq!(report.rows[2]["files"], 2);
  fs::remove_dir_all(root).unwrap();
}
