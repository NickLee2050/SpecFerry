//! Resolve a named queue without scanning caches or interpreting measurement contents.
use super::{observed, store, Query, Report};
use crate::common::{child, NP_RUNS, RK_RUNS};
use crate::experiments::record::SUFFIX;
use crate::workflow::{history, identifier};
use serde_json::json;
use std::path::{Path, PathBuf};

fn display(path: &Path, base: &Path, absolute: bool) -> PathBuf {
  if absolute {
    path.to_owned()
  } else if path == base {
    ".".into()
  } else {
    path.strip_prefix(base).unwrap_or(path).to_owned()
  }
}

fn directory(base: &Path, path: &Path) -> Option<PathBuf> {
  let dir = base.join(path).canonicalize().ok()?;
  (dir.starts_with(base) && dir.is_dir()).then_some(dir)
}

fn controller(run: &Path) -> Option<PathBuf> {
  [
    "evidence/controller.log",
    "evidence/queue.log",
    "evidence/board.log",
  ]
  .iter()
  .find_map(|file| child(run, file).ok())
}

// A same-named report directory can belong to an earlier run. Only link it
// when its small run pointer names this exact registration.
fn linked_report(root: &Path, name: &str, run: &Path) -> Option<PathBuf> {
  let dir = root.join(".cache/reports").join(name);
  if dir.canonicalize().ok()? != dir {
    return None;
  }
  let pointer = child(&dir, "run").ok()?;
  if pointer.metadata().ok()?.len() > 4096 {
    return None;
  }
  let value = std::fs::read_to_string(pointer).ok()?;
  (root.join(value.trim()) == run).then_some(dir)
}

pub(super) fn inspect(
  root: &Path,
  name: &str,
  kind: Option<&str>,
  log: Option<crate::logs::Logs>,
  absolute: bool,
) -> Query<Report> {
  identifier(name)?;
  let state = store::read(root)?;
  let queue = state.queues.get(name).ok_or("Unknown queue")?;
  if kind.is_some_and(|kind| kind != queue.kind) {
    return Err("Wrong queue type".into());
  }
  let mut report = Report::new(&["job", "directory", "log", "reports"]);
  report.summary = json!({"queue":name,"type":queue.kind});
  if let Some(path) = &queue.observed {
    let run = observed::resolve(root, path)?;
    let source = controller(&run);
    if let Some(log) = log {
      let file = source.ok_or("No controller log in the registered run")?;
      let mut r = log.read(&file)?;
      r.summary["queue"] = json!(name);
      return Ok(r);
    }
    let plan = history::read(&run, "evidence/plan")?;
    observed::plan_keys(&plan)?;
    let show = |p: PathBuf| display(&p, &run, absolute);
    report.summary["base"] = json!(display(&run, root, absolute));
    if let Some(dir) = linked_report(root, name, &run) {
      report.summary["report_dir"] = json!(display(&dir, root, absolute));
    }
    report.rows.push(json!({
      "job":if absolute { None } else { Some("(queue)") },
      "directory":show(run.clone()),"log":source.map(show),
      "reports":[show(run.join("evidence"))]
    }));
    for key in plan.lines() {
      let dir = directory(&run, Path::new(&format!("qualify/results/{key}")));
      let reports: Vec<_> = observed::MEASUREMENTS
        .into_iter()
        .chain(["tsv", "comparison.json", SUFFIX.trim_start_matches('.')])
        .filter_map(|suffix| child(&run, &format!("evidence/{key}.{suffix}")).ok())
        .map(show)
        .collect();
      report.rows.push(json!({
        "job":key, "directory":dir.map(show),
        "log":history::job_log(&run,key).ok().map(show), "reports":reports
      }));
    }
  } else {
    if log.is_some() {
      return Err(format!(
        "Workflow logs belong to attempts. Use manage jobs --in-queue {name} --name JOB --log"
      ));
    }
    report.summary["base"] = json!(display(root, root, absolute));
    let show = |p: PathBuf| display(&p, root, absolute);
    for job in state.jobs.values().filter(|j| j.queue == name) {
      let dir = job
        .attempts
        .last()
        .and_then(|a| directory(root, &a.location))
        .filter(|p| {
          [".cache/reports", RK_RUNS, NP_RUNS]
            .iter()
            .any(|dir| p.parent() == Some(root.join(dir).as_path()))
        });
      let file = |key: &str| dir.as_ref().and_then(|p| child(p, key).ok()).map(show);
      let reports = [file("report.json"), file(&format!("{}{SUFFIX}", job.name))];
      report.rows.push(json!({
        "job":job.name,"directory":dir.as_ref().map(|p|display(p,root,absolute)),
        "log":file("run.log"),"reports":reports.into_iter().flatten().collect::<Vec<_>>()
      }));
    }
  }
  Ok(report)
}
