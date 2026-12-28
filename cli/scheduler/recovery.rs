//! Reconcile a named, idle queue without starting a compiler or accessing a device.
use super::{store, Job, State};
use crate::common::{storage, Options, Query, Report};
use crate::workflow::{error, plan::Executor};
use serde_json::json;
use std::{fs, path::Path};

fn receipt(job: &Job) -> Query<Option<Vec<u8>>> {
  let attempt = job.attempts.last().ok_or("Missing remote attempt")?;
  let dir = &attempt.location;
  let path = dir.join("export.sh");
  let Executor::Remote { script, .. } = &job.task.executor else {
    return Err("Only a remote compile can be reconciled".into());
  };
  let name = dir
    .file_name()
    .and_then(|s| s.to_str())
    .ok_or("Missing attempt")?;
  let contents = fs::read_to_string(&path).map_err(error)?;
  if contents != format!("# SpecFerry attempt: {name}\n{script}") {
    return Err("Export script lacks the current attempt identity".into());
  }
  let key = job.package_key();
  if !crate::remote::published(&key, &path)? {
    return Ok(None);
  }
  let mut report = Report::new(&[]);
  report.summary = json!({"host":crate::remote::HOST,"package":key,"recovered":true});
  let mut data = vec![];
  report
    .write(
      &Options {
        json: true,
        ..Default::default()
      },
      &mut data,
    )
    .map_err(error)?;
  Ok(Some(data))
}

fn requeue_consumers(state: &mut State, queue: &str, root: &Path) -> Query<Vec<String>> {
  let mut ready = vec![];
  for job in state.jobs.values() {
    if job.queue == queue
      && job.state == "skipped"
      && job.reason.starts_with("Dependency ")
      && !job.task.dependencies.is_empty()
      && job.task.dependencies.iter().all(|key| {
        state
          .jobs
          .get(key)
          .is_some_and(|parent| parent.state == "done")
      })
      && (!job.task.uses_board() || state.stop.is_none())
    {
      job.task.check_current(root)?;
      ready.push(job.id.clone());
    }
  }
  for id in &ready {
    let job = state.jobs.get_mut(id).ok_or("Missing consumer")?;
    let q = state.queues.get_mut(queue).ok_or("Missing destination")?;
    if q.pending.contains(id) {
      return Err("Duplicate consumer in queue".into());
    }
    q.pending.push(id.clone());
    job.state = "pending".into();
    job.reason.clear();
  }
  Ok(ready)
}

pub(super) fn reconcile(
  root: &Path,
  queue: &str,
  kind: Option<&str>,
  expected: Option<u64>,
) -> Query<Vec<String>> {
  if !crate::common::repository(root) {
    return Err("Select a checkout".into());
  }
  let state = store::read(root)?;
  let q = state.queues.get(queue).ok_or("Unknown queue")?;
  if q.observed.is_some() || kind.is_some_and(|k| k != q.kind) {
    return Err("Select a matching workflow queue".into());
  }
  if expected.is_some_and(|v| state.version != v) {
    return Err("Stale queue version".into());
  }
  let _controller = storage::lock(&root.join(store::DIR).join("controller.lock"), false)
    .map_err(|e| format!("Need an idle dispatcher: {e}"))?;
  let mut receipts = vec![];
  for job in state.jobs.values().filter(|j| j.queue == queue) {
    if matches!(job.task.executor, Executor::Remote { .. })
      && (job.state == "running"
        || (job.state == "failed" && job.reason.starts_with("ssh: exit status: 255")))
    {
      job.task.check_current(root)?;
      if let Some(data) = receipt(job)? {
        receipts.push((job.id.clone(), data));
      }
    }
  }
  store::edit(root, "recover queue", |current| {
    if current.version != state.version {
      return Err("Queue changed while checking remote evidence".into());
    }
    let mut recovered = vec![];
    for (id, data) in receipts {
      let job = current.jobs.get_mut(&id).ok_or("Missing producer")?;
      let attempt = job.attempts.last_mut().ok_or("Missing attempt")?;
      let path = attempt.location.join("report.json");
      if path.try_exists().map_err(error)? {
        let prior: serde_json::Value =
          serde_json::from_slice(&fs::read(path).map_err(error)?).map_err(error)?;
        if prior["summary"]["package"] != job.package_key() || prior["incomplete"] != false {
          return Err("Conflicting local publication record".into());
        }
      } else {
        storage::atomic(&path, &data).map_err(error)?;
      }
      let attempt = job.attempts.last_mut().ok_or("Missing attempt")?;
      attempt
        .end
        .get_or_insert_with(|| time::OffsetDateTime::now_utc().unix_timestamp());
      attempt.state = "done".into();
      attempt.reason = format!("Verified remote publication after {}", job.state);
      job.reason = attempt.reason.clone();
      job.state = "done".into();
      recovered.push(id);
    }
    recovered.extend(requeue_consumers(current, queue, root)?);
    Ok(recovered)
  })
}
