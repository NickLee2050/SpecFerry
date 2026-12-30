mod paths;
mod query;

use super::{observed, start, store, State};
use crate::common::{Query, Report};
use clap::{ArgGroup, Args};
use serde_json::json;
use std::path::Path;

#[derive(Args)]
struct LogOptions {
  /// Retain only error messages in the log tail.
  #[arg(long, requires = "log")]
  errors: bool,
  /// Read the last N lines (at most 64 KiB).
  #[arg(long, requires = "log")]
  tail: Option<std::num::NonZeroUsize>,
}

impl LogOptions {
  fn reader(&self, opts: &crate::common::Options, job: Option<String>) -> crate::logs::Logs {
    crate::logs::Logs {
      job,
      include_ranges: opts.json || opts.verbose,
      errors: self.errors,
      tail: self.tail.unwrap_or(100.try_into().unwrap()),
    }
  }
}

#[derive(Args)]
#[command(group(ArgGroup::new("action").args(["pause","resume","run","observe","recover"])))]
#[command(group(ArgGroup::new("inspect").args(["paths","log"]).requires("name")
  .conflicts_with_all(["action","next","states"])))]
pub struct Queues {
  /// Select the next eligible request of a live supervisor at --location.
  #[arg(long,requires="location",conflicts_with_all=["action","name","kind"])]
  next: Option<String>,
  #[arg(long)]
  name: Option<String>,
  /// Locate run directories, logs and reports for one queue without opening devices.
  #[arg(long)]
  paths: bool,
  /// Read an observed queue's controller log. Use manage jobs --log for a single job.
  #[arg(long)]
  log: bool,
  #[command(flatten)]
  log_options: LogOptions,
  #[arg(long="type",value_parser=["compile","bench"])]
  kind: Option<String>,
  /// Filter by exact queue states, e.g. running,in-progress. Read-only.
  #[arg(long = "state", value_delimiter = ',', conflicts_with_all = ["action","next"],
    value_parser = ["idle","paused","pending","running","blocked","safety-stop","planned",
      "in-progress","done","partial","unverified","released-unverified","unknown"])]
  states: Vec<String>,
  /// Register an existing RK1828 run for read-only progress queries. Never dispatch it.
  #[arg(long, requires = "name", conflicts_with = "if_version")]
  observe: Option<std::path::PathBuf>,
  #[arg(long, requires = "name")]
  pause: bool,
  /// Resume dispatch eligibility. Does not clear a safety stop.
  #[arg(long, requires = "name")]
  resume: bool,
  /// Reconcile verified remote publications and requeue skipped jobs whose dependencies succeeded.
  /// Never launches workers or resets a device stop. Requires an idle dispatcher.
  #[arg(long, requires = "name")]
  recover: bool,
  /// Dispatch pending work across all unpaused queues.
  #[arg(long,conflicts_with_all=["name","kind"])]
  run: bool,
  /// Override concurrent compiles for this dispatch only. Remote resource checks still apply.
  #[arg(long, requires = "run", value_parser = clap::value_parser!(u8).range(1..=64))]
  compile_slots: Option<u8>,
  #[arg(long, requires = "run")]
  background: bool,
  #[arg(long, requires = "action")]
  if_version: Option<u64>,
}

#[derive(Args)]
#[command(group(ArgGroup::new("operation")
  .args(["choose_cap","skip_next","finish_after_current"])
  .requires_all(["name","attempt","decision"])
  .conflicts_with_all(["mutation","status","log","check_remote"])))]
#[command(group(ArgGroup::new("mutation").args([
  "move_before","move_after","move_to","move_to_end","cancel","retry"
])))]
pub struct Jobs {
  /// Current attempt number for a live decision.
  #[arg(long, requires = "operation")]
  attempt: Option<std::num::NonZeroUsize>,
  /// Current decision number within this attempt.
  #[arg(long, requires = "operation")]
  decision: Option<std::num::NonZeroUsize>,
  /// Choose one eligible output cap at the next request boundary.
  #[arg(long)]
  choose_cap: Option<u32>,
  /// Skip the request at the current external decision.
  #[arg(long)]
  skip_next: bool,
  /// End this group at the current external decision, then verify release.
  #[arg(long)]
  finish_after_current: bool,
  /// Stable job name or ID. Required for mutations.
  #[arg(long, visible_alias = "id")]
  name: Option<String>,
  /// Read selected workflow or observed queues. Repeat or separate names with commas.
  #[arg(long = "in-queue", visible_alias = "queue", value_delimiter = ',')]
  queue: Vec<String>,
  /// Include every registered queue, including observed runs (read-only).
  #[arg(long, conflicts_with = "queue")]
  all_queues: bool,
  /// Count matching jobs per queue before the display limit.
  #[arg(long, conflicts_with_all = ["log", "check_remote"])]
  summary: bool,
  /// Match exact job states. Repeat or separate states with commas.
  #[arg(long, value_delimiter = ',', conflicts_with_all = ["running", "failed"],
    value_parser = ["pending", "running", "done", "failed", "invalid", "safety-stop", "skipped",
      "blocked", "excluded", "cancelled", "released", "report-unverified", "unverified"])]
  state: Vec<String>,
  #[arg(long)]
  batch: Option<String>,
  #[arg(long)]
  tag: Vec<String>,
  #[arg(long, value_delimiter = ',')]
  target: Vec<String>,
  #[arg(long)]
  running: bool,
  /// Include failed, invalid and safety-stop jobs.
  #[arg(long, conflicts_with = "running")]
  failed: bool,
  /// Jobs created today (UTC).
  #[arg(long)]
  today: bool,
  /// With multiple queues, select the last matching job per queue.
  #[arg(long)]
  latest: bool,
  /// Inspect durable attempt evidence.
  #[arg(long)]
  log: bool,
  #[command(flatten)]
  log_options: LogOptions,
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
  pub(crate) fn read_only(&self) -> bool {
    !self.pause
      && !self.resume
      && !self.recover
      && !self.run
      && self.observe.is_none()
      && self.next.is_none()
  }

  pub fn run(&self, root: &Path, opts: &crate::common::Options) -> Query<Report> {
    if self.paths || self.log {
      let name = self.name.as_deref().ok_or("Choose a queue with --name")?;
      let log = self.log.then(|| self.log_options.reader(opts, None));
      return paths::inspect(root, name, self.kind.as_deref(), log, opts.json);
    }
    if let Some(next) = self.next.as_deref() {
      return crate::bench::edit(root, next).map_err(|e| e.to_string());
    }
    if self.run {
      if self.if_version.is_some() {
        return Err("Use --if-version with pause or resume".into());
      }
      start(root, self.background, self.compile_slots)?;
    }
    if let Some(path) = &self.observe {
      if self.kind.as_deref() == Some("compile") {
        return Err("Observed RK1828 runs require --type bench".into());
      }
      observed::register(root, self.name.as_deref().ok_or("Missing name")?, path)?;
    }
    let recovered = if self.recover {
      let queue = self.name.as_deref().ok_or("Supply a queue name")?;
      super::recovery::reconcile(root, queue, self.kind.as_deref(), self.if_version)?
    } else {
      vec![]
    };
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
        if q.observed.is_some() {
          return Err("Read-only queue. Use the original controller".into());
        }
        q.paused = self.pause;
        Ok(())
      })?;
    }
    let state = store::read(root)?;
    let mut r = Report::new(super::summary::QUEUE_COLUMNS);
    r.optional_fields(&[
      "issue",
      "release",
      "counts",
      "remaining_s",
      "eta_basis",
      "reports",
    ]);
    r.summary = json!({"version":state.version,"safety_stop":state.stop});
    if self.recover {
      r.summary["recovered"] = json!(recovered);
    }
    for (key, q) in &state.queues {
      if self.name.as_ref().is_some_and(|v| v != key)
        || self.kind.as_ref().is_some_and(|k| k != &q.kind)
      {
        continue;
      }
      if let Some(path) = &q.observed {
        match observed::snapshot(root, key, path) {
          Ok(snapshot) => r.rows.push(snapshot.summary),
          Err(e) => {
            r.warnings.push(format!("{key}: {e}"));
            r.rows
              .push(json!({"queue":key,"type":q.kind,"owner":"external","state":"unknown"}));
          }
        }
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
      let jobs = || state.jobs.values().filter(|j| j.queue == *key);
      let blocked = jobs().any(|j| j.state == "safety-stop")
        || state.stop.is_some() && jobs().any(|j| j.task.uses_board() && q.pending.contains(&j.id));
      let status = if blocked {
        "safety-stop"
      } else if q.paused {
        "paused"
      } else if !running.is_empty() {
        "running"
      } else if q.pending.is_empty() {
        "idle"
      } else if next.is_none() {
        "blocked"
      } else {
        "pending"
      };
      let mut row = json!({"queue":key,"type":q.kind,"owner":"workflow","state":status,
        "paused":q.paused,"running":running,"pending":q.pending.len(),"next":next,"order":order});
      progress(&mut row, jobs().map(|j| j.state.as_str()));
      super::summary::workflow(&mut row, jobs().collect(), &state);
      r.rows.push(row);
    }
    if let Some(key) = &self.name {
      let row = r.rows.first_mut().ok_or("Unknown queue")?;
      r.details = super::summary::DETAILS;
      row["inspect"] = json!(format!("specferry manage jobs --in-queue {key}"));
      if row["owner"] == "external" && row["state"] != "safety-stop" {
        let cmd = format!("specferry analyze performance --in-queue {key}");
        if row["reports"].as_object().is_some_and(|m| !m.is_empty()) {
          row["analyze"] = json!(cmd);
        } else if row["diagnostic_logs"].as_u64().is_some_and(|n| n > 0) {
          row["analyze"] = json!(format!("{cmd} --view breakdown"));
        }
      }
    }
    if self.read_only() {
      super::summary::filter_queues(&mut r, &self.states);
    }
    Ok(r)
  }
}

pub(super) fn progress<'a>(row: &mut serde_json::Value, states: impl Iterator<Item = &'a str>) {
  let mut counts = std::collections::BTreeMap::new();
  for state in states {
    *counts.entry(state).or_insert(0usize) += 1;
  }
  let total = counts.values().sum::<usize>();
  let count = |key| counts.get(key).copied().unwrap_or_default();
  let failed = count("failed") + count("invalid") + count("safety-stop");
  let finished = count("done")
    + count("released")
    + count("report-unverified")
    + failed
    + count("skipped")
    + count("excluded")
    + count("cancelled");
  row["progress"] = json!(format!("{finished}/{total}"));
  row["finished"] = json!(finished);
  row["total"] = json!(total);
  row["done"] = json!(count("done"));
  row["no_report"] = json!(count("released"));
  row["unverified_report"] = json!(count("report-unverified"));
  row["failed"] = json!(failed);
  row["blocked"] = json!(count("blocked"));
  row["unverified"] = json!(count("unverified"));
  row["skipped"] = json!(count("skipped"));
  row["counts"] = json!(counts);
}

impl Jobs {
  fn change_requested(&self) -> bool {
    self.cancel
      || self.retry
      || self.move_after.is_some()
      || self.move_before.is_some()
      || self.move_to.is_some()
      || self.move_to_end
  }

  pub(crate) fn read_only(&self) -> bool {
    !self.change_requested() && self.decision.is_none()
  }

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
    let multi = self.all_queues || self.queue.len() > 1;
    if multi && (self.log || self.check_remote) {
      return Err("Choose one queue to inspect an individual attempt".into());
    }
    let filtered = self.all_queues
      || !self.queue.is_empty()
      || self.summary
      || !self.state.is_empty()
      || self.batch.is_some()
      || !self.tag.is_empty()
      || !self.target.is_empty()
      || self.latest
      || self.today
      || self.running
      || self.failed;
    if self.status {
      if self.name.is_some() || filtered {
        return Err("Select a controller by --location only".into());
      }
      if root.join("evidence/plan").is_file() && !root.join("control/jobs").exists() {
        return observed::read_run(root, "recorded");
      }
      return crate::status::status(root);
    }
    if let (Some(attempt), Some(decision)) = (self.attempt, self.decision) {
      if filtered {
        return Err("Use a single exact job name without query filters".into());
      }
      let state = store::read(root)?;
      let job = state.find(self.name.as_deref().ok_or("Choose a job")?)?;
      if state.stop.is_some()
        || !job.task.uses_board()
        || job.state != "running"
        || job.attempts.len() != attempt.get()
      {
        return Err("Expected the current running board attempt".into());
      }
      let dir = job.attempts.last().unwrap().location.join("supervised");
      let op = if self.skip_next {
        "skip"
      } else if self.finish_after_current {
        "finish"
      } else {
        "choose"
      };
      let row =
        crate::bench::decision::submit(&dir, attempt.get(), decision.get(), op, self.choose_cap)
          .map_err(super::error)?;
      let mut r = Report::new(&["attempt", "decision", "tag", "state", "request"]);
      r.rows.push(row);
      return Ok(r);
    }
    let mut logs = self.log_options.reader(opts, self.name.clone());
    let write = self.change_requested();
    if write {
      if filtered || self.log {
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
      if multi || self.summary || !self.state.is_empty() || !self.queue.is_empty() {
        return Err("Select a checkout to query registered queues".into());
      }
      if self.log && root.join("evidence/plan").is_file() && !root.join("control/jobs").is_file() {
        logs.job = None;
      }
      return crate::workflow::history::jobs(root, self.name.as_deref(), self.log.then_some(&logs));
    }
    if self.log && self.name.is_none() {
      return Err("Choose a job with --name".into());
    }
    let state = store::read(root)?;
    if multi || self.summary {
      return self.grouped(root, &state, opts, &mut logs);
    }
    let mut result = self.selected(root, &state, self.queue.first(), opts, &mut logs)?;
    if !self.log && !self.check_remote {
      result.optional_fields(query::JOB_FIELDS);
    }
    Ok(result)
  }

  fn selected(
    &self,
    root: &Path,
    state: &State,
    key: Option<&String>,
    opts: &crate::common::Options,
    logs: &mut crate::logs::Logs,
  ) -> Query<Report> {
    if let Some(key) = key {
      let queue = state.queues.get(key).ok_or("Unknown queue")?;
      if let Some(path) = &queue.observed {
        if self.today || self.batch.is_some() || self.check_remote {
          return Err("This filter requires a workflow queue".into());
        }
        let mut r = observed::snapshot(root, key, path)?;
        if let Some(name) = &self.name {
          r.rows.retain(|row| row["job"] == *name);
          if r.rows.is_empty() && !self.all_queues && self.queue.len() == 1 {
            return Err(format!("Unknown job {name} in {key}"));
          }
        }
        r.rows.retain(|row| {
          self.matches_state(row["state"].as_str().unwrap_or_default())
            && self.tag.iter().all(|tag| row["tag"] == *tag)
            && (self.target.is_empty() || self.target.iter().any(|v| row["target"] == *v))
        });
        if self.latest {
          r.rows
            .retain(|row| row["state"] != "pending" && row["state"] != "blocked");
          r.rows.reverse();
          r.rows.truncate(1);
        }
        if self.log {
          if r.rows.is_empty() {
            return Err("No matching job".into());
          }
          logs.job = None;
          return crate::workflow::history::jobs(
            &root.join(path),
            self.name.as_deref(),
            Some(logs),
          );
        }
        if !opts.json && !opts.verbose {
          r.summary.as_object_mut().unwrap().retain(|k, _| {
            matches!(
              k.as_str(),
              "queue"
                | "state"
                | "progress"
                | "done"
                | "failed"
                | "skipped"
                | "no_report"
                | "unverified_report"
                | "blocked"
                | "control"
            )
          });
        }
        for row in &mut r.rows {
          row["queue_owner"] = json!("external");
          row["queue_type"] = json!(queue.kind);
        }
        return Ok(r);
      }
    }
    if let Some(name) = &self.name {
      if !self.all_queues && self.queue.len() <= 1 {
        state.find(name)?;
      }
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
      "measurement",
      "release",
      "reason",
    ]);
    r.summary = json!({"version":state.version,"safety_stop":state.stop,"eta":null});
    let today = time::OffsetDateTime::now_utc().unix_timestamp() / 86400;
    for j in state.jobs.values() {
      if self
        .name
        .as_ref()
        .is_some_and(|n| *n != j.name && *n != j.id)
        || key.is_some_and(|q| q != &j.queue)
        || self.batch.as_ref().is_some_and(|b| b != &j.batch)
        || !self.tag.iter().all(|t| j.task.tags.contains(t))
        || !self.target.is_empty() && !self.target.contains(&j.task.target)
        || self.today && j.created / 86400 != today
        || !self.matches_state(&j.state)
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
      row["queue_owner"] = json!("workflow");
      row["queue_type"] = json!(state.queues[&j.queue].kind);
      super::summary::job(j, &mut row);
      row["release_confirmed"] = row["release"].clone();
      if j.task.uses_board() && (j.state == "running" || self.name.is_some()) {
        if let Some(a) = j.attempts.last() {
          let root = a.location.join("supervised");
          let info = crate::bench::decision::current(&root).map_err(super::error)?;
          if let Some(info) = info {
            for k in [
              "decision",
              "eligible",
              "chosen_cap",
              "deadline_ms",
              "locked",
            ] {
              row[k] = info[k].clone();
            }
            row["next_request"] = info["tag"].clone();
            row["decision_state"] = info["state"].clone();
            row["decision_details"] = info;
          }
        }
      }
      row["position"] = json!(state.queues[&j.queue]
        .pending
        .iter()
        .position(|id| id == &j.id)
        .map(|i| i + 1));
      r.rows.push(row);
    }
    if r.rows.iter().any(|v| v["decision"].is_number()) {
      r.extend_columns(&[
        "decision",
        "next_request",
        "eligible",
        "chosen_cap",
        "deadline_ms",
        "decision_state",
        "locked",
      ]);
    }
    if self.latest {
      r.rows.reverse();
      r.rows.truncate(1)
    }
    Ok(r)
  }
}
