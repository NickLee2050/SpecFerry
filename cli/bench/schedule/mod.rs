//! One immutable deployment per invocation. Only the supervisor owns devices.
mod execution;
pub(crate) mod experiment;
pub(super) mod order;
mod results;

use crate::common::{Query, Report};
use clap::{Args, ValueEnum};
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};

// The profile is the ABI of the existing board supervisor. Keep the public name,
// input capacity and deployment identity in one place.
#[derive(Clone, Copy, Debug, ValueEnum, PartialEq)]
enum Profile {
  Gemma12W4,
  Qwen4W6,
  #[value(name = "qwen35-9b-w4")]
  Qwen35Dense,
  #[value(name = "gemma4-e4b-w4")]
  GemmaE4b,
  #[value(name = "gemma4-14b-w6")]
  GemmaMoe,
}

pub(crate) struct Binding {
  pub model: &'static str,
  pub backend: &'static str,
  pub precision: &'static str,
  pub capacity: usize,
  pub description: &'static str,
}

pub(crate) fn binding(profile: &str) -> Query<Binding> {
  Ok(Profile::from_str(profile, false)?.binding())
}

impl Profile {
  fn name(self) -> &'static str {
    match self {
      Self::Gemma12W4 => "gemma12-w4",
      Self::Qwen4W6 => "qwen4-w6",
      Self::Qwen35Dense => "qwen35-9b-w4",
      Self::GemmaE4b => "gemma4-e4b-w4",
      Self::GemmaMoe => "gemma4-14b-w6",
    }
  }
  fn binding(self) -> Binding {
    let (model, precision, capacity, description) = match self {
      Self::Gemma12W4 => ("gemma4-12b", "w4a16", 2048, "dual-card Session"),
      Self::Qwen4W6 => ("qwen4-9b-a3b", "w6a16", 512, "four-card generation"),
      Self::Qwen35Dense => ("qwen3.5-9b", "w4a16", 512, "grouped pipeline"),
      Self::GemmaE4b => ("gemma4-e4b", "w4a16", 1024, "M128 generation"),
      Self::GemmaMoe => ("gemma4-14b-a4b", "w6a16", 512, "grouped ranged KV"),
    };
    Binding {
      model,
      precision,
      capacity,
      description,
      backend: if self == Self::Gemma12W4 {
        "llm-session"
      } else {
        "specferry"
      },
    }
  }

  fn capacity(self) -> usize {
    self.binding().capacity
  }
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq)]
enum Mode {
  Grouped,
  Independent,
  Compare,
}

#[derive(Args)]
pub struct Schedule {
  #[arg(skip)]
  expected_deployment: Option<String>,
  #[arg(skip)]
  parity: bool,
  #[arg(long, value_enum)]
  profile: Profile,
  #[arg(long, value_enum, default_value = "grouped")]
  mode: Mode,
  /// Maximum number of consecutive requests in one process.
  #[arg(long, default_value = "3")]
  max_group: NonZeroUsize,
  /// Maximum sum of reserved seconds per launch, including teardown.
  #[arg(long, default_value = "900")]
  budget: NonZeroU32,
  /// Trusted, synchronous board supervisor. Omit for a conditional preview.
  #[arg(long, requires = "output")]
  supervisor: Option<PathBuf>,
  /// New private queue directory. Never resumes a previous run.
  #[arg(long, requires = "supervisor")]
  output: Option<PathBuf>,
}

pub(crate) fn preview(table: &Path, profile: &str, mode: &str) -> Query<Report> {
  Schedule::new(profile, mode)?.run(table)
}
impl Schedule {
  fn new(profile: &str, mode: &str) -> Query<Self> {
    Ok(Self {
      profile: Profile::from_str(profile, false)?,
      mode: Mode::from_str(mode, false)?,
      parity: false,
      expected_deployment: None,
      max_group: 3.try_into().unwrap(),
      budget: 900.try_into().unwrap(),
      supervisor: None,
      output: None,
    })
  }
}
pub(crate) fn supervised(
  profile: &str,
  mode: &str,
  supervisor: &Path,
  table: &Path,
  run: &Path,
  deployment: &str,
) -> Query<Report> {
  Schedule {
    expected_deployment: Some(deployment.into()),
    supervisor: Some(supervisor.into()),
    output: Some(run.into()),
    ..Schedule::new(profile, mode)?
  }
  .run(table)
}

struct Request {
  ordinal: usize,
  tag: String,
  ids: String,
  cap: u32,
  seconds: u32,
  seed: bool,
  screen: bool,
}

fn requests(path: &Path, capacity: usize, budget: u32) -> Query<Vec<Request>> {
  let text = std::fs::read_to_string(path).map_err(|e| format!("Request TSV: {e}"))?;
  let mut lines = text.lines();
  if lines.next() != Some("tag\tkind\tcap\tseconds\tids") {
    return Err("Expected TSV header: tag, kind, cap, seconds, ids".into());
  }
  let mut seen = HashSet::new();
  let mut rows = Vec::new();
  for (i, line) in lines.enumerate() {
    let invalid = || format!("Invalid or duplicate request on line {}", i + 2);
    let fields: Vec<_> = line.split('\t').collect();
    let [tag, kind, cap, seconds, ids] = fields.as_slice() else {
      return Err(invalid());
    };
    let cap = cap.parse::<u32>().map_err(|_| invalid())?;
    let seconds = seconds.parse::<u32>().map_err(|_| invalid())?;
    let tokens: Vec<_> = ids.split_ascii_whitespace().collect();
    if tag.is_empty()
      || !seen.insert(*tag)
      || !matches!(*kind, "seed" | "request" | "screen")
      || (*kind == "seed" && !(2..=8).contains(&cap))
      || !(1..=budget).contains(&seconds)
      || cap == 0
      || tokens.is_empty()
      || tokens.len() + cap as usize > capacity
      || tokens.iter().any(|v| v.parse::<u32>().is_err())
    {
      return Err(invalid());
    }
    rows.push(Request {
      ordinal: i + 1,
      tag: tag.to_string(),
      seed: *kind == "seed",
      screen: *kind == "screen",
      cap,
      seconds,
      ids: tokens.join(" "),
    });
  }
  if rows.is_empty() {
    return Err("Empty request table".into());
  }
  Ok(rows)
}

// Only consecutive, explicitly disposable screens may alias an earlier request.
// A control or seed always starts a new series, even for identical token IDs.
fn deduplicate(rows: &mut Vec<Request>) -> Vec<serde_json::Value> {
  let mut first = HashMap::new();
  let mut aliases = Vec::new();
  rows.retain(|row| {
    if !row.screen {
      first.clear();
      return true;
    }
    let source = first
      .entry((row.ids.clone(), row.cap))
      .or_insert_with(|| row.tag.clone());
    if source == &row.tag {
      return true;
    }
    aliases.push(json!({"ordinal":row.ordinal,"tag":row.tag,"duplicate_of":source}));
    false
  });
  aliases
}

struct Launch<'a> {
  name: String,
  rows: &'a [Request],
  seconds: u32,
  arm: &'static str,
}

impl Schedule {
  fn launches<'a>(&self, rows: &'a [Request]) -> Vec<Launch<'a>> {
    let mut jobs = Vec::new();
    for arm in ["independent", "grouped"] {
      if matches!(
        (self.mode, arm),
        (Mode::Independent, "grouped") | (Mode::Grouped, "independent")
      ) {
        continue;
      }
      let mut remaining = rows;
      while let Some(first) = remaining.first() {
        if first.seed && self.mode == Mode::Compare && arm == "grouped" {
          remaining = &remaining[1..];
          continue;
        }
        let mut count = 1;
        let mut seconds = first.seconds;
        if arm == "grouped" && !first.seed {
          for next in remaining.iter().take(self.max_group.get()).skip(1) {
            if next.seed
              || next.seconds > self.budget.get() - seconds
              || (self.profile == Profile::Gemma12W4 && next.cap != first.cap)
            {
              break;
            }
            seconds += next.seconds;
            count += 1;
          }
        }
        let arm = if first.seed { "seed" } else { arm };
        let (group, tail) = remaining.split_at(count);
        jobs.push(Launch {
          name: format!("{arm}-{:04}", jobs.len() + 1),
          rows: group,
          seconds,
          arm,
        });
        remaining = tail;
      }
    }
    jobs
  }

  pub(super) fn run(&self, path: &Path) -> Query<Report> {
    let mut rows = requests(path, self.profile.capacity(), self.budget.get())?;
    let count = rows.len();
    let aliases = if self.mode == Mode::Grouped {
      deduplicate(&mut rows)
    } else {
      vec![]
    };
    let jobs = self.launches(&rows);
    let mut report = Report::new(&["job", "tags", "caps", "reserved_s", "state"]);
    let mut queue = execution::Queue::open(self, &jobs, &aliases).map_err(|e| e.to_string())?;
    let mut dispatch = match (&queue, &self.output) {
      (Some(_), Some(root)) if !self.parity => {
        let items = jobs.iter().map(|j| (j.name.as_str(), j.arm));
        Some(order::Dispatch::open(root, items).map_err(|e| e.to_string())?)
      }
      _ => None,
    };
    for index in 0..jobs.len() {
      let index = match &mut dispatch {
        Some(d) => d.claim().map_err(|e| e.to_string())?,
        None => index,
      };
      let job = &jobs[index];
      let state = match &mut queue {
        None => "conditional",
        Some(q) => q.execute(job).map_err(|e| format!("{}: {e}", job.name))?,
      };
      report.rows.push(json!({
        "job": job.name,
        "tags": job.rows.iter().map(|r| &r.tag).collect::<Vec<_>>(),
        "caps": job.rows.iter().map(|r| r.cap).collect::<Vec<_>>(),
        "reserved_s": job.seconds,
        "state": state
      }));
    }
    let measured = queue
      .map(|q| q.finish())
      .transpose()
      .map_err(|e| e.to_string())?;
    report.summary = json!({
      "preview": self.supervisor.is_none(),
      "planned_groups": jobs.len(),
      "requests": count,
      "scheduled_requests": rows.len(),
      "skipped": aliases,
      "output": self.output,
      "measurement": measured
    });
    Ok(report)
  }
}
