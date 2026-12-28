use super::{start, store, State};
use crate::common::{Query, Report};
use clap::{ArgGroup, Args};
use serde_json::json;
use std::path::Path;

#[derive(Args)]
#[command(group(ArgGroup::new("action").args(["pause","resume","run"])))]
pub struct Queues {
  /// Select the next eligible request of a live supervisor at --location.
  #[arg(long,requires="location",conflicts_with_all=["action","name","kind","stop_after"])]
  next: Option<String>,
  /// End a live parity run after the Gemma pair.
  #[arg(long,requires="location",value_parser=["gemma-rk"],
    conflicts_with_all=["action","name","kind"])]
  stop_after: Option<String>,
  #[arg(long)]
  name: Option<String>,
  #[arg(long="type",value_parser=["compile","bench"])]
  kind: Option<String>,
  #[arg(long, requires = "name")]
  pause: bool,
  /// Resume dispatch eligibility. Does not clear a safety stop.
  #[arg(long, requires = "name")]
  resume: bool,
  /// Dispatch pending work across all unpaused queues.
  #[arg(long,conflicts_with_all=["name","kind"])]
  run: bool,
  #[arg(long, requires = "run")]
  background: bool,
  #[arg(long, requires = "action")]
  if_version: Option<u64>,
}

#[derive(Args)]
#[command(group(ArgGroup::new("mutation").args([
  "move_before","move_after","move_to","move_to_end","cancel","retry"
])))]
pub struct Jobs {
  /// Stable job name or ID. Required for mutations.
  #[arg(long, visible_alias = "id")]
  name: Option<String>,
  #[arg(long = "in-queue", visible_alias = "queue")]
  queue: Option<String>,
  #[arg(long)]
  batch: Option<String>,
  #[arg(long)]
  tag: Vec<String>,
  #[arg(long, value_delimiter = ',')]
  target: Vec<String>,
  #[arg(long)]
  running: bool,
  #[arg(long, conflicts_with = "running")]
  failed: bool,
  /// Jobs created today (UTC).
  #[arg(long)]
  today: bool,
  #[arg(long)]
  latest: bool,
  /// Inspect durable attempt evidence.
  #[arg(long)]
  log: bool,
  /// Retain only error messages in each log tail.
  #[arg(long, requires = "log")]
  errors: bool,
  #[arg(long, requires = "log")]
  tail: Option<std::num::NonZeroUsize>,
  /// Inspect a recorded controller or device recovery state at --location.
  #[arg(long,requires="location",conflicts_with_all=["mutation","log","check_remote"])]
  status: bool,
  /// Query the compiler's last attempt explicitly. Never resubmit a job.
  #[arg(long, requires="name",conflicts_with_all=["log","mutation"])]
  check_remote: bool,
  #[arg(long, requires = "name")]
  move_before: Option<String>,
  #[arg(long, requires = "name")]
  move_after: Option<String>,
  #[arg(long, requires = "name")]
  move_to: Option<std::num::NonZeroUsize>,
  #[arg(long, requires = "name")]
  move_to_end: bool,
  #[arg(long, requires = "name")]
  cancel: bool,
  /// Append a new attempt for a failed job. Never retries a safety stop.
  #[arg(long, requires = "name")]
  retry: bool,
  #[arg(long, requires = "mutation")]
  if_version: Option<u64>,
}

fn version(state: &State, expected: Option<u64>) -> Query<()> {
  if expected.is_some_and(|n| n != state.version) {
    return Err("Stale queue version".into());
  }
  Ok(())
}

impl Queues {
  pub fn run(&self, root: &Path) -> Query<Report> {
    if self.next.is_some() || self.stop_after.is_some() {
      return crate::bench::edit(root, self.next.as_deref()).map_err(|e| e.to_string());
    }
    if self.run {
      if self.if_version.is_some() {
        return Err("Use --if-version with pause or resume".into());
      }
      start(root, self.background)?;
    }
    if self.pause || self.resume {
      store::edit(root, if self.pause { "pause" } else { "resume" }, |s| {
        version(s, self.if_version)?;
        let q = s
          .queues
          .get_mut(self.name.as_ref().ok_or("Missing queue")?)
          .ok_or("Unknown queue")?;
        if self.kind.as_ref().is_some_and(|k| k != &q.kind) {
          return Err("Wrong queue type".into());
        }
        q.paused = self.pause;
        Ok(())
      })?;
    }
    let state = store::read(root)?;
    let mut r = Report::new(&[
      "queue", "type", "paused", "running", "pending", "next", "order",
    ]);
    r.summary = json!({"version":state.version,"safety_stop":state.stop});
    for (key, q) in &state.queues {
      if self.name.as_ref().is_some_and(|v| v != key)
        || self.kind.as_ref().is_some_and(|k| k != &q.kind)
      {
        continue;
      }
      let running: Vec<_> = state
        .jobs
        .values()
        .filter(|j| j.queue == *key && j.state == "running")
        .map(|j| &j.name)
        .collect();
      let order = q
        .pending
        .iter()
        .map(|id| &state.jobs[id].name)
        .collect::<Vec<_>>();
      let next = q
        .pending
        .iter()
        .map(|id| &state.jobs[id])
        .find(|j| {
          !q.paused
            && !(state.stop.is_some() && j.task.uses_board())
            && j
              .task
              .dependencies
              .iter()
              .all(|d| state.jobs[d].state == "done")
        })
        .map(|j| &j.name);
      r.rows.push(
        json!({"queue":key,"type":q.kind,"paused":q.paused,"running":running,
        "pending":q.pending.len(),"next":next,"order":order}),
      );
    }
    if self.name.is_some() && r.rows.is_empty() {
      return Err("Unknown queue".into());
    }
    Ok(r)
  }
}

impl Jobs {
  fn change(&self, state: &mut State) -> Query<()> {
    version(state, self.if_version)?;
    let j = state.find(self.name.as_deref().ok_or("Choose a job")?)?;
    let key = j.id.clone();
    let queue = j.queue.clone();
    let reference = self
      .move_before
      .as_ref()
      .or(self.move_after.as_ref())
      .map(|id| state.find(id).map(|j| j.id.clone()))
      .transpose()?;
    let q = state.queues.get_mut(&queue).ok_or("Unknown queue")?;
    let job = state.jobs.get_mut(&key).unwrap();
    if self.retry {
      if !matches!(job.state.as_str(), "failed" | "invalid" | "skipped") {
        return Err("Retry requires a failed, invalid or skipped job".into());
      }
      q.pending.push(key);
      job.state = "pending".into();
      job.reason.clear();
      return Ok(());
    }
    let pos = q
      .pending
      .iter()
      .position(|v| *v == key)
      .ok_or("Job is not pending")?;
    q.pending.remove(pos);
    if self.cancel {
      job.state = "cancelled".into();
      return Ok(());
    }
    let target = if let Some(other) = reference {
      q.pending
        .iter()
        .position(|v| *v == other)
        .ok_or("Anchor must be another pending job in this queue")?
        + usize::from(self.move_after.is_some())
    } else {
      self.move_to.map_or(q.pending.len(), |v| v.get() - 1)
    };
    if target > q.pending.len() {
      return Err("Position outside pending list".into());
    }
    q.pending.insert(target, key);
    Ok(())
  }
  pub fn run(&self, root: &Path, opts: &crate::common::Options) -> Query<Report> {
    if self.status {
      if self.name.is_some()
        || self.queue.is_some()
        || self.batch.is_some()
        || !self.tag.is_empty()
        || !self.target.is_empty()
        || self.latest
        || self.today
        || self.running
        || self.failed
      {
        return Err("Select a controller by --location only".into());
      }
      return crate::status::status(root);
    }
    let mut logs = crate::logs::Logs {
      job: self.name.clone(),
      include_ranges: opts.json || opts.verbose,
      errors: self.errors,
      tail: self.tail.unwrap_or(100.try_into().unwrap()),
    };
    let write = self.cancel
      || self.retry
      || self.move_after.is_some()
      || self.move_before.is_some()
      || self.move_to.is_some()
      || self.move_to_end;
    if write {
      if self.latest
        || self.running
        || self.failed
        || self.today
        || self.log
        || !self.tag.is_empty()
        || self.batch.is_some()
        || self.queue.is_some()
        || !self.target.is_empty()
      {
        return Err("Use a single exact job name without query filters".into());
      }
      store::edit(root, "edit job", |s| {
        if self.retry {
          s.find(self.name.as_deref().ok_or("Choose a job")?)?
            .task
            .check_current(root)?;
        }
        self.change(s)
      })?;
    }
    if !crate::common::repository(root) {
      if write || self.check_remote {
        return Err("Cannot edit archived runs".into());
      }
      return crate::workflow::history::jobs(root, self.name.as_deref(), self.log.then_some(&logs));
    }
    if self.log && self.name.is_none() {
      return Err("Choose a job with --name".into());
    }
    let state = store::read(root)?;
    if let Some(key) = &self.name {
      state.find(key)?;
    }
    let mut r = Report::new(&[
      "job",
      "queue",
      "position",
      "state",
      "target",
      "compile_host",
      "devices",
      "attempt",
      "reason",
      "location",
    ]);
    r.summary = json!({"version":state.version,"safety_stop":state.stop,
      "eta":null,"eta_reason":"No calibrated timing for this queue"});
    let today = time::OffsetDateTime::now_utc().unix_timestamp() / 86400;
    for j in state.jobs.values() {
      if self
        .name
        .as_ref()
        .is_some_and(|n| *n != j.name && *n != j.id)
        || self.queue.as_ref().is_some_and(|q| q != &j.queue)
        || self.batch.as_ref().is_some_and(|b| b != &j.batch)
        || !self.tag.iter().all(|t| j.task.tags.contains(t))
        || !self.target.is_empty() && !self.target.contains(&j.task.target)
        || self.running && j.state != "running"
        || self.today && j.created / 86400 != today
        || self.failed && !matches!(j.state.as_str(), "failed" | "invalid" | "safety-stop")
      {
        continue;
      }
      if self.check_remote {
        if !matches!(
          j.task.executor,
          crate::workflow::plan::Executor::Remote { .. }
        ) || j.attempts.is_empty()
        {
          return Err("Select a remote compile job with at least one attempt".into());
        }
        return crate::remote::inspect_attempt(&j.package_key());
      }
      if self.log {
        let a = j.attempts.last().ok_or("Job has not run")?;
        logs.job = None;
        return logs.read(&a.location.join("run.log"));
      }
      let mut row = j.row();
      row["position"] = json!(state.queues[&j.queue]
        .pending
        .iter()
        .position(|id| id == &j.id)
        .map(|i| i + 1));
      r.rows.push(row);
    }
    if self.latest {
      r.rows.reverse();
      r.rows.truncate(1)
    }
    Ok(r)
  }
}
