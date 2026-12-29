use super::{store, Attempt, Job, State, Task};
use crate::common::{output_dir, storage, Query, Report, RK_RUNS};
use crate::workflow::{error, plan::Executor};
use serde_json::json;
use std::{fs, path::Path, process::Command, time::Instant};
use time::OffsetDateTime;

impl Task {
  pub(super) fn uses_board(&self) -> bool {
    matches!(self.executor, Executor::Schedule { .. })
  }
}

fn seconds() -> i64 {
  OffsetDateTime::now_utc().unix_timestamp()
}

fn owner() -> Query<String> {
  Ok(format!(
    "{}:{}",
    fs::read_to_string("/proc/sys/kernel/random/boot_id")
      .map_err(error)?
      .trim(),
    std::process::id()
  ))
}

impl State {
  fn claim(
    &mut self,
    root: &Path,
    compile_slots: usize,
    deferred: &std::collections::HashSet<String>,
  ) -> Query<Option<Job>> {
    loop {
      let mut changed = false;
      let busy = |kind: &str| {
        self
          .jobs
          .values()
          .filter(|j| j.state == "running" && j.task.action == kind)
          .count()
      };
      let full = busy("compile") >= compile_slots;
      let bench_busy = busy("bench") > 0;
      for q in self.queues.values_mut().filter(|q| !q.paused) {
        let mut skip = vec![];
        let mut selected = None;
        for (pos, id) in q.pending.iter().enumerate() {
          if deferred.contains(id) {
            continue;
          }
          let t = &self.jobs[id].task;
          let mut blocked = None;
          let mut failed = None;
          for key in &t.dependencies {
            let dep = self.jobs.get(key).ok_or("Missing dependency")?;
            match dep.state.as_str() {
              "done" => (),
              "running" | "pending" | "blocked" => {
                blocked = Some(format!("Waiting for {}", dep.name))
              }
              _ => failed = Some(format!("Dependency {} is {}", dep.name, dep.state)),
            }
          }
          if let Some(reason) = failed {
            skip.push((id.clone(), reason));
            continue;
          }
          if t.uses_board() && self.stop.is_some() {
            blocked = self.stop.clone()
          }
          if let Some(reason) = blocked {
            let job = self.jobs.get_mut(id).unwrap();
            job.state = "blocked".into();
            job.reason = reason;
            continue;
          }
          if (q.kind == "bench" && bench_busy) || (q.kind == "compile" && full) {
            continue;
          }
          selected = Some(pos);
          break;
        }
        if let Some(pos) = selected {
          let id = q.pending.remove(pos);
          let j = self.jobs.get_mut(&id).unwrap();
          let parent = if j.task.uses_board() {
            RK_RUNS
          } else {
            ".cache/reports"
          };
          let location = root
            .join(parent)
            .join(format!("workflow-{}-{}", j.id, super::now()));
          j.state = "running".into();
          j.reason.clear();
          j.attempts.push(Attempt {
            start: seconds(),
            end: None,
            owner: owner()?,
            state: "running".into(),
            reason: String::new(),
            location,
          });
          return Ok(Some(j.clone()));
        }
        for (id, reason) in skip {
          let j = self.jobs.get_mut(&id).unwrap();
          j.state = "skipped".into();
          j.reason = reason;
          q.pending.retain(|k| k != &id);
          changed = true
        }
      }
      if !changed {
        return Ok(None);
      }
    }
  }
  fn finish(&mut self, id: &str, status: &str, reason: String) -> Query<()> {
    let j = self.jobs.get_mut(id).ok_or("Missing claimed job")?;
    if j.state != "running" {
      return Err("Claim owner changed".into());
    }
    let a = j.attempts.last_mut().ok_or("Missing attempt")?;
    if a.owner != owner()? {
      return Err("Owner changed".into());
    }
    if status == "safety-stop" {
      self.stop = Some(format!("{}: {reason}", j.name))
    }
    if status == "blocked" {
      self
        .queues
        .get_mut(&j.queue)
        .ok_or("Missing queue")?
        .pending
        .push(j.id.clone());
    }
    j.state = status.into();
    j.reason = reason.clone();
    a.reason = reason;
    a.state = status.into();
    a.end = Some(seconds());
    Ok(())
  }
}

pub fn drain(root: &Path, compile_slots: Option<u8>) -> Query<()> {
  if !crate::common::repository(root) {
    return Err("Select a checkout".into());
  }
  output_dir(root, Path::new(store::DIR)).map_err(error)?;
  let _controller =
    storage::lock(&root.join(store::DIR).join("controller.lock"), true).map_err(error)?;
  let state = store::read(root)?;
  if state.jobs.values().any(|j| j.state == "running") {
    return Err("Unresolved previous owner. Inspect job evidence before recovery".into());
  }
  let settings = crate::config::settings(root)?;
  let configured = settings
    .get("scheduler")
    .and_then(|v| v.get("compile_slots"))
    .map(|v| v.as_integer().ok_or("Expected integer compiler slots"))
    .transpose()?
    .unwrap_or(1);
  let slots = compile_slots.map(i64::from).unwrap_or(configured);
  if !(1..=64).contains(&slots) {
    return Err("Expected 1..64 compiler slots".into());
  }
  std::thread::scope(|scope| -> Query<()> {
    let (tx, rx) = std::sync::mpsc::channel();
    let mut active = 0;
    let mut deferred = std::collections::HashSet::new();
    let mut reconsidered = std::collections::HashSet::new();
    loop {
      let mut revision = 0;
      while let Some(job) = store::edit(root, "claim", |s| {
        revision = s.version;
        s.claim(root, slots as usize, &deferred)
      })? {
        active += 1;
        let tx = tx.clone();
        scope.spawn(move || {
          let remote = matches!(job.task.executor, Executor::Remote { .. });
          let run = std::panic::catch_unwind(|| execute(root, &job));
          let (status, reason) = run.unwrap_or(("safety-stop", "Executor panic".into()));
          let _ = tx.send((job.id, status, reason, remote));
        });
      }
      if active == 0 {
        break;
      }
      // A late submission should not wait for a long compiler or board worker to finish.
      // Check one immutable event path while idle, without repeatedly locking the writer.
      let finished = loop {
        match rx.recv_timeout(std::time::Duration::from_secs(10)) {
          Ok(result) => break Some(result),
          Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            if store::updated(root, revision)? {
              break None;
            }
          }
          Err(err) => return Err(error(err)),
        }
      };
      let Some((id, status, reason, remote)) = finished else {
        continue;
      };
      active -= 1;
      store::edit(root, status, |s| s.finish(&id, status, reason))?;
      if status == "blocked" {
        deferred.insert(id);
      } else if remote && status == "done" {
        // A completed remote worker returned its reservation. Recheck each deferral once.
        deferred.retain(|key| !reconsidered.insert(key.clone()));
      }
    }
    Ok(())
  })
}

fn execute(root: &Path, job: &Job) -> (&'static str, String) {
  let t = &job.task;
  let dir = &job.attempts.last().unwrap().location;
  let mut safety = false;
  let run = (|| -> Query<Report> {
    output_dir(
      root,
      dir
        .strip_prefix(root)
        .map_err(error)?
        .parent()
        .ok_or("Missing parent")?,
    )
    .map_err(error)?;
    use std::os::unix::fs::DirBuilderExt;
    fs::DirBuilder::new()
      .mode(0o700)
      .create(dir)
      .map_err(error)?;
    t.check_current(root)?;
    let s = &t.settings;
    match &t.executor {
      Executor::Build => {
        let _build =
          storage::lock(&root.join(store::DIR).join("build.lock"), true).map_err(error)?;
        let mode = t.local_build_mode();
        let mut report = crate::build::program(
          root,
          &t.name,
          &t.adapter,
          s.implementation.as_deref(),
          mode,
          false,
        )?;
        if t.name == "cli" && report.errors.is_empty() {
          // A later build can replace the checkout binary before the consumer starts.
          let dest = cli_snapshot(root, job);
          output_dir(root, Path::new(".cache/build/workflow")).map_err(error)?;
          fs::create_dir(dest.parent().unwrap()).map_err(error)?;
          fs::copy(mode.cli_path(root), &dest).map_err(error)?;
          report.summary["executable"] = json!(dest);
        }
        Ok(report)
      }
      Executor::Remote {
        script,
        memory,
        scratch,
        package,
      } => {
        let path = dir.join("export.sh");
        let attempt = dir
          .file_name()
          .and_then(|s| s.to_str())
          .ok_or("Missing attempt name")?;
        fs::write(&path, format!("# SpecFerry attempt: {attempt}\n{script}")).map_err(error)?;
        let key = job.package_key();
        let mut r = crate::remote::Action::Compile {
          name: key.clone(),
          script: path,
          scratch_mib: *scratch,
          package_mib: *package,
          memory_mib: *memory,
        }
        .run(root)?;
        if r.errors.is_empty() {
          r.summary["package"] = json!(key);
        }
        Ok(r)
      }
      Executor::Schedule {
        profile,
        supervisor,
        requests,
        deployment,
        files,
        package,
        ..
      } => {
        if let Some(p) = package {
          stage(root, job, p)?;
        }
        for p in files {
          if !p.is_file() {
            return Err(format!("Missing input {}", p.display()));
          }
        }
        let table = dir.join("requests.tsv");
        fs::write(&table, requests).map_err(error)?;
        let board = root.join(RK_RUNS);
        let lock = storage::lock(&board.join("board.lock"), false).map_err(error)?;
        let run = dir.join("supervised");
        safety = true;
        let mut r = crate::bench::supervised(
          profile,
          s.mode.as_deref().unwrap_or("grouped"),
          supervisor,
          root,
          requests,
          &run,
          deployment,
          lock,
          job.attempts.len(),
        )?;
        safety = false;
        if r.summary["measurement"]["invalid_groups"]
          .as_u64()
          .unwrap_or(0)
          > 0
        {
          r.errors
            .push("Numerically invalid groups excluded after release checks".into())
        }
        Ok(r)
      }
      Executor::NativeGemm => native_gemm(),
      Executor::CliVersion => {
        let exe = if let Some(parent) = &t.origin {
          let state = store::read(root)?;
          let build = state.find(parent)?;
          if build.state != "done" || !matches!(build.task.executor, Executor::Build) {
            return Err("Expected a completed local CLI build".into());
          }
          cli_snapshot(root, build)
        } else {
          std::env::current_exe().map_err(error)?
        };
        let start = Instant::now();
        let out = Command::new(&exe)
          .arg("--version")
          .output()
          .map_err(error)?;
        if !out.status.success() {
          return Err("CLI version failed".into());
        }
        let mut r = Report::new(&[]);
        r.summary = json!({"scope":"process-start","wall_s":start.elapsed().as_secs_f64(),
          "executable":exe, "version":String::from_utf8_lossy(&out.stdout).trim()});
        Ok(r)
      }
      Executor::Unavailable => Err("Missing executor".into()),
    }
  })();
  let (status, result) = match run {
    Ok(report) => {
      let mut data = vec![];
      if let Err(e) = report.write(
        &crate::common::Options {
          json: true,
          ..Default::default()
        },
        &mut data,
      ) {
        return ("safety-stop", e.to_string());
      }
      if let Err(e) = storage::atomic(&dir.join("report.json"), &data) {
        return ("safety-stop", error(e));
      }
      if matches!(t.executor, Executor::NativeGemm | Executor::CliVersion)
        && report.errors.is_empty()
      {
        if let Err(e) = crate::experiments::record::native(dir, &job.name, &report.summary) {
          return ("failed", e);
        }
      }
      let deferred = report.summary["measurement"]["deferred_groups"]
        .as_u64()
        .unwrap_or(0)
        > 0;
      if report.summary["deferred"] == true && matches!(t.executor, Executor::Remote { .. }) {
        ("blocked", report.errors.join(", "))
      } else if !report.errors.is_empty() {
        ("invalid", report.errors.join(", "))
      } else if deferred {
        (
          "skipped",
          "Deferred requests require a shorter control".into(),
        )
      } else {
        ("done", String::new())
      }
    }
    Err(e) => (if safety { "safety-stop" } else { "failed" }, e),
  };
  let log = format!("{} {status} {result}\n", job.name);
  if let Err(e) = storage::atomic(&dir.join("run.log"), log.as_bytes()) {
    return ("safety-stop", e.to_string());
  }
  (status, result)
}

fn cli_snapshot(root: &Path, job: &Job) -> std::path::PathBuf {
  root
    .join(".cache/build/workflow")
    .join(format!("{}-{}", job.id, job.attempts.len()))
    .join("specferry")
}

fn stage(root: &Path, consumer: &Job, path: &Path) -> Query<()> {
  let parent = consumer.task.origin.as_ref().ok_or("Missing producer")?;
  let state = store::read(root)?;
  let job = state.find(parent)?;
  if job.state != "done" || !matches!(job.task.executor, Executor::Remote { .. }) {
    return Err("Producer has no verified remote package".into());
  }
  let report = job
    .attempts
    .last()
    .ok_or("No package attempt")?
    .location
    .join("report.json");
  let data: serde_json::Value =
    serde_json::from_reader(fs::File::open(report).map_err(error)?).map_err(error)?;
  let key = data["summary"]["package"]
    .as_str()
    .ok_or("Missing package identity")?;
  if key != job.package_key() || data["incomplete"] != false {
    return Err("Conflicting producer report".into());
  }
  let relative = path.strip_prefix(root).map_err(error)?;
  if !relative.starts_with(".cache/deploy") {
    return Err("Invalid deployment path".into());
  }
  output_dir(root, relative.parent().ok_or("No parent")?).map_err(error)?;
  let (current, previous) = consumer
    .attempts
    .split_last()
    .ok_or("No benchmark attempt")?;
  let identity = json!({"producer":job.id,"package":key,"destination":relative});
  let history = previous.iter().rev().map(|a| a.location.as_path());
  stage_verified(path, identity, &current.location, history, || {
    crate::remote::fetch(root, key, path).map(drop)
  })
}

fn stage_verified<'a>(
  path: &Path,
  mut identity: serde_json::Value,
  current: &Path,
  previous: impl Iterator<Item = &'a Path>,
  fetch: impl FnOnce() -> Query<()>,
) -> Query<()> {
  // Keep the receipt outside the immutable package, even if a later check fails.
  const RECEIPT: &str = "staged-package.json";
  let mut prior = None;
  for dir in previous {
    match fs::read(dir.join(RECEIPT)) {
      Ok(bytes) => {
        prior = Some(serde_json::from_slice::<serde_json::Value>(&bytes).map_err(error)?);
        break;
      }
      Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
      Err(e) => return Err(error(e)),
    }
  }
  let reuse = path.try_exists().map_err(error)?;
  if reuse {
    if prior.is_none() {
      return Err("Existing deployment has no verified receipt for this job".into());
    }
  } else {
    fetch()?;
  }
  identity["manifest_sha256"] = json!(crate::deploy::transfer_identity(path).map_err(error)?);
  if prior.is_some_and(|record| record != identity) {
    return Err("Deployment no longer matches the verified package".into());
  }
  if reuse {
    crate::deploy::verify(path).map_err(error)?;
  }
  storage::atomic(
    &current.join(RECEIPT),
    &serde_json::to_vec(&identity).map_err(error)?,
  )
  .map_err(error)
}

#[test]
fn retry_reuses_only_the_original_verified_package() {
  let root = std::env::temp_dir().join(format!("sf-retry-{}", super::now()));
  let source = root.join("source");
  let path = root.join("deploy");
  let first = root.join("first");
  let retry = root.join("retry");
  fs::create_dir(&root).unwrap();
  for dir in [&source, &first, &retry] {
    fs::create_dir(dir).unwrap();
  }
  let sums = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad  model\n";
  fs::write(source.join("model"), b"abc").unwrap();
  fs::write(source.join("SHA256SUMS"), sums).unwrap();
  let id = json!({"producer":"p","package":"model-r2","destination":"deploy"});
  stage_verified(&path, id.clone(), &first, std::iter::empty(), || {
    crate::deploy::stage(&source, &path)
      .map(drop)
      .map_err(error)
  })
  .unwrap();
  let check = |identity, previous: Vec<&Path>| {
    stage_verified(&path, identity, &retry, previous.into_iter(), || {
      panic!("refetched")
    })
  };
  assert!(check(id.clone(), vec![]).is_err());
  assert!(check(json!({"producer":"other"}), vec![&first]).is_err());
  check(id.clone(), vec![&root.join("failed-before-fetch"), &first]).unwrap();
  fs::write(path.join("model"), b"bad").unwrap();
  assert!(check(id.clone(), vec![&first])
    .unwrap_err()
    .contains("Digest mismatch"));
  fs::write(path.join("model"), b"abc").unwrap();
  fs::write(path.join("SHA256SUMS"), sums.replace("model", "./model")).unwrap();
  assert!(check(id, vec![&first])
    .unwrap_err()
    .contains("no longer matches"));
  fs::remove_dir_all(root).unwrap();
}

fn native_gemm() -> Query<Report> {
  // Explicit CPU control. Never label this as a device measurement.
  let a = std::hint::black_box([1f32; 256]);
  let b = std::hint::black_box([2f32; 256]);
  let mut c = [0f32; 256];
  let start = Instant::now();
  for _ in 0..16 {
    for (i, out) in c.iter_mut().enumerate() {
      *out = (0..16)
        .map(|k| a[i / 16 * 16 + k] * b[k * 16 + i % 16])
        .sum();
    }
    std::hint::black_box(&c);
  }
  let elapsed = start.elapsed().as_secs_f64();
  if c.iter().any(|x| *x != 32.) {
    return Err("CPU control mismatch".into());
  }
  let mut r = Report::new(&[]);
  r.summary = json!({"scope":"cpu-control","shape":[16,16,16],"repeat":16,"wall_s":elapsed});
  Ok(r)
}
