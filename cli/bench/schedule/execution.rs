use super::{results, Launch, Mode, Profile, Schedule};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Error, Result, Write};
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;
use time::{format_description::well_known::Rfc3339, OffsetDateTime};

// A concurrent operator stop must keep its original reason.
pub(super) fn record_halt(root: &Path, reason: &str) -> Result<()> {
  match File::create_new(root.join("control/halt")) {
    Ok(mut marker) => writeln!(marker, "{reason}"),
    Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
    Err(err) => Err(err),
  }
}

pub(super) struct Queue<'a> {
  config: &'a Schedule,
  supervisor: PathBuf,
  root: PathBuf,
  events: File,
  rates: Vec<(u32, f64)>,
  controls: HashMap<String, Value>,
  deployment: Option<String>,
  durations: HashMap<&'static str, f64>,
  deferred: usize,
  invalid: usize,
}

impl<'a> Queue<'a> {
  pub fn open(config: &'a Schedule, jobs: &[Launch], aliases: &[Value]) -> Result<Option<Self>> {
    let Some(path) = &config.supervisor else {
      return Ok(None);
    };
    let supervisor = path.canonicalize()?;
    if !supervisor.is_file() {
      return Err(Error::other("Expected a supervisor executable"));
    }
    let output = config
      .output
      .as_ref()
      .ok_or_else(|| Error::other("Missing output"))?;
    fs::DirBuilder::new().mode(0o700).create(output)?;
    let root = output.canonicalize()?;
    for dir in ["control", "evidence", "results"] {
      fs::create_dir(root.join(dir))?;
    }
    if !aliases.is_empty() {
      fs::write(
        root.join("control/skipped.json"),
        json!(aliases).to_string(),
      )?;
    }
    let mut plan = File::create_new(root.join("control/jobs"))?;
    for job in jobs {
      writeln!(plan, "{} {}", job.name, job.arm)?;
      let dir = root.join("results").join(&job.name);
      fs::create_dir(&dir)?;
      let mut prompts = File::create_new(dir.join("prompts.ids"))?;
      let mut manifest = File::create_new(dir.join("requests.jsonl"))?;
      for row in job.rows {
        writeln!(prompts, "{}", row.ids)?;
        writeln!(
          manifest,
          "{}",
          json!({"tag":row.tag,"ordinal":row.ordinal,"cap":row.cap,"seconds":row.seconds})
        )?;
      }
    }
    let events = File::create_new(root.join("evidence/tasks.tsv"))?;
    let mut q = Self {
      config,
      supervisor,
      root,
      events,
      rates: vec![],
      controls: HashMap::new(),
      deployment: None,
      durations: HashMap::new(),
      deferred: 0,
      invalid: 0,
    };
    q.event("queue", "started", std::process::id())?;
    Ok(Some(q))
  }

  fn event(&mut self, name: &str, state: &str, code: u32) -> Result<()> {
    let now = OffsetDateTime::now_utc()
      .format(&Rfc3339)
      .map_err(Error::other)?;
    writeln!(self.events, "{now}\t{name}\t{state}\t{code}")
  }

  fn check_holds(&self, dir: &Path) -> Result<()> {
    for marker in ["control/halt", "control/pause"] {
      if self.root.join(marker).try_exists()? {
        return Err(Error::other(marker.to_owned()));
      }
    }
    if dir.join("halt").try_exists()? {
      return Err(Error::other("Job held"));
    }
    Ok(())
  }

  // Only a trusted board supervisor can supply the verified deployment prefix,
  // enforce the process deadline and attest delayed resource release.
  fn launch(&mut self, job: &Launch, dir: &Path) -> Result<()> {
    self.check_holds(dir)?;
    if self.config.parity {
      let parent = self
        .root
        .ancestors()
        .nth(2)
        .ok_or(Error::other("Missing experiment"))?;
      for flag in ["control/halt", "control/pause"] {
        if parent.join(flag).try_exists()? {
          return Err(Error::other(flag));
        }
      }
    }
    let mut command = Command::new(&self.supervisor);
    let cap = job.rows.iter().map(|r| r.cap).max().unwrap().to_string();
    let input = dir.join("prompts.ids");
    command
      .arg(dir)
      .arg(job.seconds.to_string())
      .arg(self.config.profile.name());
    match self.config.profile {
      Profile::Gemma12W4 => {
        command
          .arg(input)
          .arg(cap)
          .arg("--progress")
          .arg(dir.join("progress"));
      }
      profile => {
        command.arg(input).args([&cap, "1"]);
        match profile {
          Profile::Qwen4W6 => command.arg("--independent-prompts"),
          Profile::Qwen35Dense => command.args(["--greedy", "--pipeline-delta", "--requests"]),
          Profile::GemmaE4b => command.args(["--greedy", "--requests"]),
          Profile::GemmaMoe => command.args(["--greedy", "--ranged-kv", "--requests"]),
          Profile::Gemma12W4 => unreachable!(),
        };
        if job.arm == "grouped" {
          let caps = job
            .rows
            .iter()
            .map(|r| r.cap.to_string())
            .collect::<Vec<_>>()
            .join(",");
          command.args(["--request-caps", &caps]);
        }
      }
    }
    let start = Instant::now();
    let log = File::create_new(dir.join("supervisor.log"))?;
    let status = command.stdout(log.try_clone()?).stderr(log).status()?;
    let elapsed = start.elapsed().as_secs_f64();
    self.check_holds(dir)?;
    if !status.success()
      || elapsed > f64::from(job.seconds)
      || fs::read_to_string(dir.join("status"))?.trim() != "0"
      || !dir.join("released").is_file()
      || !dir.join("pass").is_file()
    {
      return Err(Error::other(
        "Supervisor failed, exceeded budget or did not release",
      ));
    }
    if self.config.parity || self.config.expected_deployment.is_some() {
      crate::platform::rk1828::release::monitor(dir)?;
    }
    let identity = fs::read_to_string(dir.join("deployment"))?;
    if identity.trim().is_empty()
      || self.deployment.as_ref().is_some_and(|old| old != &identity)
      || self
        .config
        .expected_deployment
        .as_ref()
        .is_some_and(|d| identity.trim() != d)
    {
      return Err(Error::other("Missing or changed deployment identity"));
    }
    self.deployment = Some(identity);
    // Only an explicit supervisor verdict after verified release can isolate a bad output.
    if self.config.expected_deployment.is_some() && dir.join("numerical-invalid").try_exists()? {
      let reason = fs::read_to_string(dir.join("numerical-invalid"))?;
      if !matches!(reason.trim(), "all-zero" | "tolerance-exceeded") {
        return Err(Error::other("Unknown numerical verdict"));
      }
      self.invalid += 1;
      return Ok(());
    }
    let samples = results::validate(
      self.config.profile,
      job,
      &fs::read_to_string(dir.join("stdout.log"))?,
    )?;
    let mut records = Vec::new();
    for sample in samples {
      if self.config.mode == Mode::Compare
        && job.arm == "grouped"
        && self.controls.get(&sample.tag) != Some(&sample.signature)
      {
        return Err(Error::other(format!(
          "Isolation mismatch for {}",
          sample.tag
        )));
      }
      if job.arm == "independent" {
        self.controls.insert(sample.tag, sample.signature);
      }
      self.rates.push((sample.count, sample.rate));
      records.push(sample.record);
    }
    let payload = json!({
      "job": job.name,
      "elapsed_s": elapsed,
      "requests": records,
      "deployment": self.deployment,
      "arm": job.arm
    });
    fs::write(dir.join("pending.json"), payload.to_string())?;
    self.check_holds(dir)?;
    fs::rename(dir.join("pending.json"), dir.join("accepted.json"))?;
    *self.durations.entry(job.arm).or_default() += elapsed;
    Ok(())
  }

  pub fn execute(&mut self, job: &Launch) -> Result<&'static str> {
    let dir = self.root.join("results").join(&job.name);
    for r in job.rows {
      let missing_control = self.config.mode == Mode::Compare
        && job.arm == "grouped"
        && !self.controls.contains_key(&r.tag);
      let rate = self
        .rates
        .iter()
        .filter(|(n, _)| *n < r.cap)
        .map(|(_, v)| *v)
        .fold(0., f64::max);
      if missing_control
        || (r.cap > 8
          && (rate == 0. || specferry_inference::metrics::forecast(r.cap as usize, rate) > 60.))
      {
        fs::write(
          dir.join("deferred"),
          format!("{}: check shorter rate ({rate}) and control", r.tag),
        )?;
        self.event(&job.name, "deferred", 0)?;
        self.deferred += 1;
        return Ok("deferred");
      }
    }
    self.event(&job.name, "running", job.seconds)?;
    let previous = self.invalid;
    if let Err(e) = self.launch(job, &dir) {
      fs::write(dir.join("failure.txt"), e.to_string())?;
      record_halt(&self.root, &format!("{}: {e}", job.name))?;
      self.event(&job.name, "failed", 1)?;
      self.event("queue", "held", 1)?;
      return Err(e);
    }
    if self.invalid != previous {
      self.event(&job.name, "invalid", 1)?;
      return Ok("invalid");
    }
    self.event(&job.name, "done", 0)?;
    Ok("done")
  }

  pub fn finish(mut self) -> Result<Value> {
    let ratio = match (
      self.durations.get("independent"),
      self.durations.get("grouped"),
    ) {
      (Some(a), Some(b)) if self.deferred == 0 && self.invalid == 0 && *b > 0. => Some(a / b),
      _ => None,
    };
    let summary = json!({
      "supervised_s": self.durations,
      "turnaround_ratio": ratio,
      "invalid_groups":self.invalid,
      "deferred_groups": self.deferred
    });
    fs::write(self.root.join("evidence/summary.json"), summary.to_string())?;
    self.event("queue", "drained", 0)?;
    File::create_new(self.root.join("evidence/drained"))?;
    Ok(summary)
  }
}
