use super::{json, Command, Path, Plan, Query, Report, TargetArgs};
use crate::common::source::{files, language};
use std::{collections::BTreeSet, env, os::unix::fs::PermissionsExt, path::PathBuf};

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
  let files = files(root, &selectors)?
    .into_iter()
    .filter(|p| matches!(language(p), Some("rust" | "cpp" | "python")))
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

fn executable(path: &Path) -> bool {
  path
    .metadata()
    .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
}

fn formatter(path: &Path, name: &str) -> Option<PathBuf> {
  env::split_paths(path)
    .filter(|p| p.is_absolute())
    .map(|dir| dir.join(name))
    .find(|file| executable(file))
}

fn clang_format(path: &Path) -> PathBuf {
  if let Some(bin) = formatter(path, "clang-format") {
    return bin;
  }
  // Some distributions provide only a versioned executable. Preserve PATH tie order.
  let mut best = (0u32, PathBuf::from("clang-format"));
  for dir in env::split_paths(path).filter(|p| p.is_absolute()) {
    let Ok(entries) = dir.read_dir() else {
      continue;
    };
    for file in entries.flatten() {
      let name = file.file_name();
      let Some(n) = name
        .to_str()
        .and_then(|s| s.strip_prefix("clang-format-"))
        .and_then(|v| v.parse::<u32>().ok())
      else {
        continue;
      };
      if n > best.0 && executable(&file.path()) {
        best = (n, file.path());
      }
    }
  }
  best.1
}

fn ruff(root: &Path, path: &Path) -> Query<Command> {
  let settings = crate::config::settings(root)?;
  if let Some(setting) = settings.get("format").and_then(|v| v.get("ruff")) {
    let file = root.join(
      setting
        .as_str()
        .ok_or("Expected a format.ruff executable path")?,
    );
    if !executable(&file) {
      return Err("Expected format.ruff to point to an executable file".into());
    }
    Ok(Command::new(file))
  } else if let Some(file) = formatter(path, "ruff") {
    Ok(Command::new(file))
  } else {
    let mut cmd = Command::new("python3");
    cmd.args(["-m", "ruff"]);
    Ok(cmd)
  }
}

pub fn format(root: &Path, paths: &[PathBuf], check: bool, dry_run: bool) -> Query<Report> {
  let config = TargetArgs::new("host", vec![])?;
  let mut plan = Plan::new(&config, root, true, false)?;
  plan.preview = dry_run;
  let all = paths.is_empty();
  if all && !check {
    return Err("Specify paths to format".into());
  }
  // A checkout preview (including a source tarball) needs no Git checkout or built tools.
  let files = if all && dry_run && !root.join(".git").exists() {
    BTreeSet::new()
  } else {
    sources(root, paths)?
  };
  plan.report = Report::new(&["step", "files", "status"]);
  plan.report.summary = json!({"preview":dry_run, "check":check});
  if !all {
    plan.report.summary["selected"] = json!(paths);
    plan.report.summary["files"] = json!(files.len());
  }
  let path = plan.env.vars.get("PATH").cloned().unwrap_or_default();
  for step in ["rust", "cpp", "python", "width"] {
    let selected = files
      .iter()
      .filter(|p| step == "width" || language(p) == Some(step))
      .collect::<Vec<_>>();
    if selected.is_empty() && (!all || (step == "cpp" && !dry_run)) {
      continue;
    }
    let start = plan.report.rows.len();
    let mut failed = false;
    let mut execute = |cmd: &mut Command| {
      if let Err(err) = plan.step(cmd) {
        plan.report.errors.push(err);
        failed = true;
        return false;
      }
      true
    };
    match step {
      "rust" if all => {
        execute(Command::new("cargo").args(["fmt", "--all", "--check"]));
      }
      "rust" => {
        let mut cmd = Command::new("rustfmt");
        cmd.args(["--edition", "2021", "--config", "skip_children=true"]);
        if check {
          cmd.arg("--check");
        }
        execute(cmd.arg("--").args(&selected));
      }
      "cpp" => {
        let mut cmd = Command::new(clang_format(&path));
        cmd.arg("--style=file");
        if check {
          cmd.args(["--dry-run", "--Werror"]);
        } else {
          cmd.arg("-i");
        }
        execute(cmd.arg("--").args(&selected));
      }
      "python" => match ruff(root, &path) {
        Err(err) => {
          plan.report.errors.push(err);
          failed = true;
        }
        Ok(ruff) => {
          let mut run = |args: &[&str]| {
            let mut cmd = Command::new(ruff.get_program());
            cmd.args(ruff.get_args()).args(args).arg("--");
            if all {
              cmd.arg(".");
            } else {
              cmd.args(&selected);
            }
            execute(&mut cmd)
          };
          if check {
            run(&["format", "--check"]);
            run(&["check"]);
          } else if run(&["check", "--fix-only"]) {
            run(&["format"]);
            run(&["check"]);
          }
        }
      },
      _ => {
        let mut cmd = Command::new("bash");
        cmd.arg("tools/format/check-width.sh");
        if !all {
          cmd.args(&selected);
        }
        execute(&mut cmd);
      }
    }
    // Preserve the four public steps and keep the exact commands available in JSON.
    let status = if failed {
      "failed"
    } else if dry_run {
      "preview"
    } else {
      "passed"
    };
    let commands = plan.report.rows.split_off(start);
    let mut row = json!({"status":status, "step":step});
    if let Some(first) = commands.first() {
      row["command"] = first["command"].clone();
      if commands.len() > 1 {
        row["commands"] = json!(commands.iter().map(|c| &c["command"]).collect::<Vec<_>>());
      }
    }
    if !all || step == "cpp" && !selected.is_empty() {
      row["files"] = json!(selected.len());
    }
    plan.report.rows.push(row);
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
  let clang = report.rows[1]["command"].as_str().unwrap();
  assert!(clang.contains("clang-format") && clang.contains("--dry-run --Werror"));
  assert!(!clang.contains("cpp.py"));
  let python = format(&root, &["script.py".into()], false, true).unwrap();
  let tools = python.rows[0]["commands"].as_array().unwrap();
  assert_eq!(tools.len(), 3);
  assert!(tools[0].as_str().unwrap().contains("ruff check --fix-only"));
  assert!(tools[1]
    .as_str()
    .unwrap()
    .contains("ruff format -- script.py"));
  assert!(!tools[2].as_str().unwrap().contains("--fix-only"));
  fs::remove_dir_all(root).unwrap();
}
