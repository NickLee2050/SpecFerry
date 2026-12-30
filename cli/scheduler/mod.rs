//! Durable queue state is independent of the foreground console.
mod execute;
mod manage;
mod observed;
mod recovery;
mod store;
mod summary;
use crate::common::{Query, Report};
use crate::workflow::{error, identifier, Task};
pub use manage::{Jobs, Queues};
pub(crate) use observed::{
  location as observed_location, locations as observed_locations, read_run as observed_run,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
  collections::BTreeMap,
  path::{Path, PathBuf},
};
use time::OffsetDateTime;

pub fn now() -> i128 {
  OffsetDateTime::now_utc().unix_timestamp_nanos()
}

#[derive(Serialize, Deserialize, Clone, PartialEq)]
struct Queue {
  kind: String,
  paused: bool,
  pending: Vec<String>,
  /// Relative evidence directory. The original controller retains ownership.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  observed: Option<PathBuf>,
}

#[derive(Serialize, Deserialize, Clone, PartialEq)]
struct Attempt {
  start: i64,
  end: Option<i64>,
  owner: String,
  state: String,
  reason: String,
  location: PathBuf,
}

#[derive(Serialize, Deserialize, Clone, PartialEq)]
pub(crate) struct Job {
  id: String,
  name: String,
  batch: String,
  queue: String,
  task: Task,
  state: String,
  reason: String,
  created: i64,
  attempts: Vec<Attempt>,
}

impl Job {
  fn package_key(&self) -> String {
    if self.attempts.len() <= 1 {
      self.name.clone()
    } else {
      format!("{}-r{}", self.name, self.attempts.len())
    }
  }

  fn row(&self) -> Value {
    let last = self.attempts.last();
    let s = &self.task.settings;
    let mode = matches!(self.task.executor, crate::workflow::plan::Executor::Build)
      .then(|| self.task.local_build_mode())
      .or(self.task.build_mode);
    let reservation = match &self.task.executor {
      crate::workflow::plan::Executor::Remote {
        memory,
        scratch,
        package,
        ..
      } => json!({"memory_mib":memory,"scratch_mib":scratch,"package_mib":package}),
      _ => Value::Null,
    };
    json!({"id":self.id,"job":self.name,"batch":self.batch,"queue":self.queue,
      "action":self.task.action,"name":self.task.name,"kind":self.task.kind,
      "target":self.task.target,"build_mode":mode,
      "backend":s.backend,"precision":s.precision,"compile_host":s.compile_host,
      "reservation":reservation,"context_capacity":s.context_capacity,
      "layers":s.layers,"component":s.component,"shape_mode":s.shape_mode,
      "devices":s.devices,"cores":s.cores,"tokens_per_pass":s.tokens_per_pass,
      "state":self.state,"reason":self.reason,"tags":self.task.tags,
      "dependencies":self.task.dependencies,"attempt":self.attempts.len(),
      "location":last.map(|a|&a.location),"owner":last.map(|a|&a.owner),
      "artifact":self.task.artifact,"settings":s,"sources":self.task.sources,
      "attempts":self.attempts})
  }
}

#[derive(Serialize, Deserialize, Clone, PartialEq)]
struct State {
  schema: u32,
  version: u64,
  event: String,
  queues: BTreeMap<String, Queue>,
  jobs: BTreeMap<String, Job>,
  requests: BTreeMap<String, String>,
  stop: Option<String>,
}

impl State {
  fn empty() -> Self {
    Self {
      schema: 1,
      version: 0,
      event: String::new(),
      queues: BTreeMap::new(),
      jobs: BTreeMap::new(),
      requests: BTreeMap::new(),
      stop: None,
    }
  }
  fn find(&self, key: &str) -> Query<&Job> {
    self
      .jobs
      .get(key)
      .or_else(|| self.jobs.values().find(|j| j.name == key))
      .ok_or_else(|| format!("Unknown job {key}"))
  }
  fn insert(&mut self, mut tasks: Vec<Task>, options: &Submission) -> Query<String> {
    for task in &mut tasks {
      if let Some(parent) = &mut task.origin {
        *parent = self.find(parent)?.id.clone();
        task.dependencies.push(parent.clone())
      }
      for key in &mut task.dependencies {
        *key = self.find(key)?.id.clone()
      }
      task.dependencies.sort();
      task.dependencies.dedup();
    }
    if let Some(batch) = options.request.and_then(|id| self.requests.get(id)) {
      let old = self
        .jobs
        .values()
        .filter(|j| &j.batch == batch)
        .collect::<Vec<_>>();
      if old.len() != tasks.len()
        || old.iter().zip(&tasks).any(|(j, t)| {
          j.queue != options.queue
            || j.task != *t
            || options
              .name
              .is_some_and(|n| tasks.len() == 1 && n != j.name)
        })
      {
        return Err("Request ID already used for different parameters".into());
      }
      return Ok(batch.clone());
    }
    let batch = format!("batch-{}", now());
    let count = tasks.len();
    let queue = options.queue;
    let kind = tasks[0].action.clone();
    let q = self
      .queues
      .entry(queue.to_owned())
      .or_insert_with(|| Queue {
        kind: kind.clone(),
        paused: false,
        pending: vec![],
        observed: None,
      });
    if q.observed.is_some() {
      return Err(format!("{queue} is read-only. Choose a workflow queue"));
    }
    if q.kind != kind {
      return Err(format!("{queue} is a {} queue", q.kind));
    }
    let mut pos = options.position.unwrap_or(q.pending.len() + 1) - 1;
    if pos > q.pending.len() {
      return Err("Position outside pending list".into());
    }
    for task in tasks {
      let base = options
        .name
        .map(str::to_owned)
        .unwrap_or_else(|| format!("{}-{}", task.name, kind));
      let base = if count > 1 {
        format!("{base}-{}", task.target)
      } else {
        base
      };
      let mut name = base.clone();
      let mut number = 1;
      while self.find(&name).is_ok() {
        if options.name.is_some() && count == 1 {
          return Err(format!("Job name exists: {name}"));
        }
        number += 1;
        name = format!("{base}-{number}");
      }
      identifier(&name)?;
      if name.starts_with("job-") {
        return Err("The job- prefix is reserved for stable IDs".into());
      }
      let id = format!("job-{:012}", self.jobs.len() + 1);
      let blocked = task.blocked.clone();
      if blocked.is_none() {
        self
          .queues
          .get_mut(queue)
          .unwrap()
          .pending
          .insert(pos, id.clone());
        pos += 1;
      }
      let state = if blocked.is_some() {
        "excluded"
      } else {
        "pending"
      };
      self.jobs.insert(
        id.clone(),
        Job {
          id,
          name,
          task,
          queue: queue.to_string(),
          created: OffsetDateTime::now_utc().unix_timestamp(),
          batch: batch.clone(),
          state: state.into(),
          reason: blocked.unwrap_or_default(),
          attempts: vec![],
        },
      );
    }
    if let Some(key) = options.request {
      self.requests.insert(key.into(), batch.clone());
    }
    Ok(batch)
  }
}

/// Resolve the package published by the current successful attempt, including retries.
pub(crate) fn published_package(root: &Path, key: &str) -> Query<String> {
  let state = store::read(root)?;
  let job = state.find(key)?;
  if job.task.action != "compile"
    || !matches!(
      job.task.executor,
      crate::workflow::plan::Executor::Remote { .. }
    )
  {
    return Err("Expected a remote compile job".into());
  }
  let last = job.attempts.last().ok_or("No compile attempt yet")?;
  if job.state != "done" || last.state != "done" || last.end.is_none() {
    return Err("The latest compile attempt has not succeeded".into());
  }
  let record = std::fs::read(last.location.join("report.json")).map_err(error)?;
  let receipt: Value = serde_json::from_slice(&record).map_err(error)?;
  let package = job.package_key();
  if receipt["summary"]["package"] != package || receipt["incomplete"] != false {
    return Err("Compile publication does not match the selected job".into());
  }
  identifier(&package)?;
  Ok(package)
}

pub(crate) fn producer(root: &Path, key: &str, output: Option<&str>) -> Query<(String, Value)> {
  let state = store::read(root)?;
  let job = state.find(key)?;
  if job.task.action != "compile" || output.is_some_and(|s| s != "package") {
    return Err("Expected a compile job with output package".into());
  }
  let t = &job.task;
  Ok((
    job.name.clone(),
    json!({"name":t.name,"kind":t.kind,"settings":t.settings,
    "target":t.target,"tags":t.tags}),
  ))
}

pub struct Submission<'a> {
  pub queue: &'a str,
  pub name: Option<&'a str>,
  pub position: Option<usize>,
  pub preview: bool,
  pub background: bool,
  pub enqueue: bool,
  pub request: Option<&'a str>,
}

pub(crate) fn submit(root: &Path, tasks: Vec<Task>, opts: Submission) -> Query<Report> {
  let total = tasks.len();
  let eligible = tasks.iter().filter(|t| t.blocked.is_none()).count();
  if total == 0 {
    return Err("Empty task matrix".into());
  }
  let mut report = Report::new(&[
    "job",
    "target",
    "compile_host",
    "devices",
    "backend",
    "precision",
    "context_capacity",
    "layers",
    "cores",
    "tokens_per_pass",
    "state",
    "reason",
    "location",
  ]);
  let (batch, state) = if opts.preview || eligible == 0 {
    let mut state = store::read(root)?;
    let batch = state.insert(tasks, &opts)?;
    (batch, state)
  } else {
    let batch = store::edit(root, "submit", |s| s.insert(tasks, &opts))?;
    if !opts.enqueue {
      start(root, opts.background, None)?;
    }
    (batch, store::read(root)?)
  };
  let mut counts = BTreeMap::<String, usize>::new();
  for job in state.jobs.values().filter(|j| j.batch == batch) {
    let mut row = job.row();
    if let crate::workflow::plan::Executor::Remote {
      export: Some(tasks),
      ..
    } = &job.task.executor
    {
      row["export_tasks"] = tasks.clone();
      report.extend_columns(&["export_tasks"]);
    }
    if !row["build_mode"].is_null() {
      report.extend_columns(&["build_mode"]);
    }
    if let crate::workflow::plan::Executor::Schedule {
      preview: Some(plan),
      ..
    } = &job.task.executor
    {
      row["plan"] = plan.clone();
      row["loads"] = plan["planned_groups"].clone();
      row["requests"] = plan["scheduled_requests"].clone();
      report.extend_columns(&["loads", "requests"]);
    }
    if opts.preview && row["state"] == "pending" {
      row["state"] = json!("eligible")
    }
    *counts
      .entry(row["state"].as_str().unwrap().to_owned())
      .or_default() += 1;
    if !opts.preview
      && matches!(
        job.state.as_str(),
        "failed" | "invalid" | "safety-stop" | "skipped" | "excluded" | "cancelled"
      )
    {
      report
        .errors
        .push(format!("{} {}: {}", job.name, job.state, job.reason));
    }
    report.rows.push(row);
  }
  let submitted = !opts.preview && eligible > 0;
  let query = submitted.then(|| format!("specferry manage queues --name {}", opts.queue));
  let jobs = submitted.then(|| {
    format!(
      "specferry manage jobs --in-queue {} --batch {batch}",
      opts.queue
    )
  });
  report.summary = json!({"preview":opts.preview,"batch":submitted.then_some(batch),
    "eligible":eligible,"candidates":total,"counts":counts,"queue":opts.queue,"query":query,
    "jobs_query":jobs});
  Ok(report)
}

fn start(root: &Path, background: bool, compile_slots: Option<u8>) -> Query<()> {
  if !background {
    return execute::drain(root, compile_slots);
  }
  let cmd = std::env::current_exe().map_err(error)?;
  let status = std::process::Command::new("systemd-run")
    .args([
      "--user",
      "--collect",
      "--quiet",
      "--service-type=exec",
      "--working-directory",
    ])
    .arg(root)
    .arg(cmd)
    .arg("__dispatch")
    .args(compile_slots.map(|n| format!("--compile-slots={n}")))
    .status()
    .map_err(error)?;
  if !status.success() {
    return Err("Background service failed. Check manage jobs before retry".into());
  }
  Ok(())
}

pub(crate) fn dispatch(root: &Path, compile_slots: Option<u8>) -> Query<Report> {
  execute::drain(root, compile_slots)?;
  Ok(Report::new(&[]))
}

pub(crate) fn results(root: &Path, key: &str) -> Query<PathBuf> {
  evidence(root, key, None)
}

pub(crate) fn evidence(root: &Path, key: &str, expected: Option<&str>) -> Query<PathBuf> {
  evidence_attempt(root, key, expected).map(|(dir, _)| dir)
}

pub(crate) fn evidence_attempt(
  root: &Path,
  key: &str,
  expected: Option<&str>,
) -> Query<(PathBuf, usize)> {
  let state = store::read(root)?;
  let job = state.find(key)?;
  if let Some(action) = expected {
    if job.task.action != action {
      return Err(format!(
        "Expected a {action} job, found {}: {key}",
        job.task.action
      ));
    }
  }
  let location = job
    .attempts
    .last()
    .ok_or("Job has not run")?
    .location
    .clone();
  Ok((location, job.attempts.len()))
}

pub(crate) fn records(root: &Path) -> Query<Vec<Value>> {
  Ok(store::read(root)?.jobs.values().map(Job::row).collect())
}
