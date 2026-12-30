//! Controller helpers. Never clear a hold, grant device access or run an inference job.
mod evidence;
mod owners;
#[cfg(test)]
mod tests;

use crate::common::Report;
use serde::Deserialize;
use std::{
  collections::BTreeSet,
  io::{Error, Result},
  path::{Path, PathBuf},
};

const CARDS: [&str; 4] = [
  "0000:01:00.0",
  "0001:11:00.0",
  "0002:21:00.0",
  "0003:31:00.0",
];

#[derive(clap::Subcommand)]
pub enum Guard {
  /// Inspect live device holders. Only this action needs a complete privileged /proc view.
  Owners {
    #[arg(required = true, num_args = 4)]
    proxies: Vec<u32>,
    #[arg(required = true, num_args = 1..)]
    devices: Vec<String>,
  },
  /// Validate a recorded four-card sample.
  Cards { sample: PathBuf },
  /// Validate the DMA maps of one known endpoint.
  Maps { file: PathBuf, address: String },
  /// Check one recorded hot observation against the approved boot and proxy identities.
  Inspect {
    sample: PathBuf,
    log: PathBuf,
    boot: String,
    #[arg(required = true, num_args = 4)]
    proxies: Vec<u32>,
  },
  /// Replay a complete fast/shadow observation sequence. Never authorizes a new run.
  Verify { log: PathBuf },
}

fn require(ok: bool, reason: &str) -> Result<()> {
  if ok {
    Ok(())
  } else {
    Err(Error::other(reason))
  }
}

fn pids(proxies: &[u32]) -> Result<BTreeSet<u32>> {
  let ids: BTreeSet<_> = proxies.iter().copied().collect();
  require(
    proxies.len() == 4 && ids.len() == 4 && ids.iter().all(|&n| n > 1),
    "expected four distinct proxies",
  )?;
  Ok(ids)
}

impl Guard {
  pub(crate) fn run(&self) -> Result<Report> {
    let mut report = Report::new(&[]);
    let mut decision = "ok".to_owned();
    match self {
      Self::Owners { proxies, devices } => {
        let ids = pids(proxies)?;
        owners::snapshot(devices, &ids)?;
        decision = format!(
          "owners {}",
          ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" ")
        );
      }
      Self::Cards { sample } => evidence::cards(sample)?,
      Self::Maps { file, address } => {
        require(CARDS.contains(&address.as_str()), "unknown endpoint")?;
        evidence::maps(file, address)?;
      }
      Self::Inspect {
        sample,
        log,
        boot,
        proxies,
      } => {
        if !evidence::inspect(sample, log, boot, proxies)? {
          decision = "telemetry".into();
          report
            .errors
            .push("telemetry still holding a device".into());
        }
      }
      Self::Verify { log } => verify(log)?,
    }
    report.summary = serde_json::json!({"decision":decision});
    Ok(report)
  }
}

const SECOND: u64 = 1_000_000_000;
const GAPS: [u64; 3] = [0, SECOND / 4, SECOND];

#[derive(Deserialize)]
struct Observation {
  name: String,
  start_ns: u64,
  end_ns: u64,
  stable: bool,
}

#[derive(Deserialize)]
struct Timing {
  after_ns: u64,
  effective: String,
  status: i32,
  application_status: i32,
  samples: Vec<Observation>,
}

#[derive(Deserialize)]
struct Plan {
  boot: String,
  proxies: [u32; 4],
}

// Rebuild the release decision from the first observation on every call. A previous fault
// cannot be cleared by appending successful samples or by supplying a later start time.
fn verify(log: &Path) -> Result<()> {
  let plan: Plan = serde_json::from_str(&evidence::read(&log.join("release-plan.json"))?)?;
  let time: Timing = serde_json::from_str(&evidence::read(&log.join("release-timing.json"))?)?;
  require(
    !log.join("halt").try_exists()? && time.status == 0 && time.application_status == 0,
    "held or failed observation sequence",
  )?;
  require(
    matches!(time.effective.as_str(), "fast" | "shadow"),
    "no hot release sequence",
  )?;
  verify_samples(time.after_ns, &time.samples, |name| {
    evidence::inspect(&log.join(name), log, &plan.boot, &plan.proxies)
  })
}

fn verify_samples(
  after: u64,
  samples: &[Observation],
  inspect: impl Fn(&str) -> Result<bool>,
) -> Result<()> {
  require(
    matches!(samples.len(), 2 | 3),
    "need two or three observations",
  )?;
  let mut last = after;
  for (i, sample) in samples.iter().enumerate() {
    let Observation {
      name,
      start_ns: start,
      end_ns: end,
      stable,
    } = sample;
    require(
      *name == format!("observation-{}", i + 1),
      "unexpected sample order",
    )?;
    require(
      start.checked_sub(last).is_some_and(|gap| gap >= GAPS[i]) && start < end,
      "non-monotonic or overlapping checks",
    )?;
    require(
      end - start <= 5 * SECOND && end - after <= 16 * SECOND,
      "release timeout",
    )?;
    require(
      *stable == (i > 0 || samples.len() == 2) && inspect(name)? == *stable,
      "cannot confirm stable release",
    )?;
    last = *end;
  }
  Ok(())
}
