//! One immutable deployment per invocation. Only the supervisor owns devices.
mod conversation;
mod execution;
mod planned;
pub(crate) use planned::input_files;
pub(crate) mod experiment;
pub(super) mod order;
pub(crate) mod prefill;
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
  #[value(name = "qwen4-w8-dialogue")]
  Qwen4Dialogue,
  #[value(name = "qwen4-hybrid-w8")]
  Hybrid,
  #[value(name = "qwen4-shared-expert-w8")]
  Expert,
  #[value(name = "qwen35-9b-w4")]
  Qwen35Dense,
  #[value(name = "qwen35-9b-w4-c2048")]
  Qwen35Rows,
  #[value(name = "qwen35-9b-w4-c2048-m64")]
  Qwen35Pipeline,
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
  pub replay: bool,
  pub independent: bool,
}

pub(crate) fn binding(profile: &str) -> Query<Binding> {
  Ok(Profile::from_str(profile, false)?.binding())
}

impl Profile {
  fn name(self) -> &'static str {
    match self {
      Self::Gemma12W4 => "gemma12-w4",
      Self::Qwen4W6 => "qwen4-w6",
      Self::Qwen4Dialogue => "qwen4-w8-dialogue",
      Self::Hybrid => "qwen4-hybrid-w8",
      Self::Expert => "qwen4-shared-expert-w8",
      Self::Qwen35Dense => "qwen35-9b-w4",
      Self::Qwen35Rows => "qwen35-9b-w4-c2048",
      Self::Qwen35Pipeline => "qwen35-9b-w4-c2048-m64",
      Self::GemmaE4b => "gemma4-e4b-w4",
      Self::GemmaMoe => "gemma4-14b-w6",
    }
  }
  fn binding(self) -> Binding {
    let (model, precision, capacity, description) = match self {
      Self::Gemma12W4 => ("gemma4-12b", "w4a16", 2048, "dual-card Session"),
      Self::Qwen4Dialogue => ("qwen4-9b-a3b", "w8a16", 128, "M1 replay/retain compare"),
      Self::Qwen4W6 => ("qwen4-9b-a3b", "w6a16", 512, "four-card generation"),
      Self::Hybrid => (
        "qwen4-9b-a3b",
        "w8a16",
        128,
        "SpecFerry L0 + PLE, Session L1-39",
      ),
      Self::Expert => (
        "qwen4-9b-a3b",
        "w8a16",
        128,
        "L0 shared expert, including 2/4/8 shards",
      ),
      Self::Qwen35Rows => (
        "qwen3.5-9b",
        "w4a16",
        2048,
        "four-card M128 rows, M1 tail <= 2",
      ),
      Self::Qwen35Pipeline => (
        "qwen3.5-9b",
        "w4a16",
        2048,
        "four-card M64 Rows8 adjacent pipeline, M1/M64 resident",
      ),
      Self::Qwen35Dense => ("qwen3.5-9b", "w4a16", 512, "grouped pipeline"),
      Self::GemmaE4b => ("gemma4-e4b", "w4a16", 1024, "M128 generation"),
      Self::GemmaMoe => ("gemma4-14b-a4b", "w6a16", 512, "grouped ranged KV"),
    };
    Binding {
      model,
      precision,
      capacity,
      description,
      replay: self == Self::Expert,
      independent: matches!(self, Self::Hybrid | Self::Expert),
      backend: if self == Self::Hybrid {
        "mixed"
      } else if self == Self::Gemma12W4 {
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
  board_lock: Option<std::fs::File>,
  #[arg(skip)]
  attempt: usize,
  #[arg(skip)]
  expected_deployment: Option<String>,
  #[arg(long, value_enum)]
  profile: Profile,
  #[arg(long, value_enum, default_value = "grouped")]
  mode: Mode,
  /// Maximum requests in one process. Default: three for TSV, declared count for TOML.
  #[arg(long)]
  max_group: Option<NonZeroUsize>,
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

pub(crate) fn preview(root: &Path, text: &str, profile: &str, mode: &str) -> Query<Report> {
  Schedule::new(profile, mode)?.run_text(root, text)
}
impl Schedule {
  fn new(profile: &str, mode: &str) -> Query<Self> {
    Ok(Self {
      profile: Profile::from_str(profile, false)?,
      mode: Mode::from_str(mode, false)?,
      board_lock: None,
      attempt: 0,
      expected_deployment: None,
      max_group: None,
      budget: 900.try_into().unwrap(),
      supervisor: None,
      output: None,
    })
  }
}

pub(crate) struct SupervisedRun<'a> {
  pub profile: &'a str,
  pub mode: &'a str,
  pub supervisor: &'a Path,
  pub output: &'a Path,
  pub deployment: &'a str,
  pub lock: std::fs::File,
  pub attempt: usize,
}

impl SupervisedRun<'_> {
  pub fn execute(self, root: &Path, requests: &str) -> Query<Report> {
    Schedule {
      board_lock: Some(self.lock),
      attempt: self.attempt,
      expected_deployment: Some(self.deployment.into()),
      supervisor: Some(self.supervisor.into()),
      output: Some(self.output.into()),
      ..Schedule::new(self.profile, self.mode)?
    }
    .run_text(root, requests)
  }
}

#[derive(Clone)]
struct Request {
  replay_case: Option<String>,
  ordinal: usize,
  tag: String,
  ids: String,
  cap: u32,
  seconds: u32,
  seed: bool,
  screen: bool,
}

fn requests(text: &str, capacity: usize, budget: u32) -> Query<Vec<Request>> {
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
      replay_case: None,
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
          for next in remaining
            .iter()
            .take(self.max_group.map_or(3, NonZeroUsize::get))
            .skip(1)
          {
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
    // Standalone bench requests accepts a file, without a selected checkout.
    let text = std::fs::read_to_string(path).map_err(|e| format!("Request plan: {e}"))?;
    self.run_text(Path::new(""), &text)
  }

  fn run_text(&self, root: &Path, text: &str) -> Query<Report> {
    let binding = self.profile.binding();
    if binding.independent {
      if self.mode != Mode::Independent {
        return Err("Use --mode independent for this profile".into());
      }
      if self.supervisor.is_some() && self.expected_deployment.is_none() {
        return Err("Use bench model with a registered artifact and trusted supervisor".into());
      }
    }
    let plan = planned::Plan::parse(text, self, root)?;
    if self.profile == Profile::Qwen35Pipeline && plan.is_none() {
      return Err("M64 pipeline requires a grouped TOML request plan".into());
    }
    let mut rows = if let Some(p) = &plan {
      p.requests()?
    } else if binding.replay {
      prefill::cases(text, self.budget.get())?
    } else {
      requests(text, self.profile.capacity(), self.budget.get())?
    };
    if self.profile == Profile::Qwen4Dialogue
      && (self.mode != Mode::Grouped
        || rows.len() != 2
        || self.max_group.map_or(3, NonZeroUsize::get) < 2
        || rows.iter().any(|r| r.cap != 8 || r.seed || r.screen)
        || rows
          .iter()
          .map(|r| r.ids.split_whitespace().count() + 8)
          .sum::<usize>()
          > 128
        || rows.iter().map(|r| u64::from(r.seconds)).sum::<u64>() > u64::from(self.budget.get()))
    {
      return Err("Expected two grouped Qwen4 turns of at most 8 outputs within C128".into());
    }
    if matches!(
      self.profile,
      Profile::Qwen4Dialogue | Profile::Qwen35Rows | Profile::Qwen35Pipeline
    ) {
      if self.supervisor.is_some() && self.expected_deployment.is_none() {
        return Err("Use bench model with a trusted supervisor for this deployment".into());
      }
      if rows.iter().any(|r| {
        r.ids
          .split_whitespace()
          .any(|v| v.parse::<u32>().map_or(true, |id| id >= 248320))
      }) {
        return Err("Input outside the Qwen vocabulary".into());
      }
    }
    let count = rows.len();
    let aliases = if self.mode == Mode::Grouped {
      deduplicate(&mut rows)
    } else {
      vec![]
    };
    let jobs = if let Some(p) = &plan {
      vec![Launch {
        name: "grouped-0001".into(),
        rows: &rows,
        seconds: p.budget_s,
        arm: "grouped",
      }]
    } else {
      self.launches(&rows)
    };
    let mut report = if binding.replay {
      Report::new(&["job", "tags", "case", "reserved_s", "state"])
    } else {
      Report::new(&["job", "tags", "caps", "reserved_s", "state"])
    };
    let mut queue =
      execution::Queue::open(self, &jobs, &aliases, plan.as_ref()).map_err(|e| e.to_string())?;
    let mut dispatch = match (&queue, &self.output) {
      (Some(_), Some(root)) => {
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
        "case": job.rows[0].replay_case,
        "caps": (!binding.replay).then(||job.rows.iter().map(|r| r.cap).collect::<Vec<_>>()),
        "reserved_s": job.seconds,
        "state": state
      }));
    }
    let measured = queue
      .map(|q| q.finish())
      .transpose()
      .map_err(|e| e.to_string())?;
    report.summary = json!({
      "profile":self.profile.name(),
      "preview": self.supervisor.is_none(),
      "planned_groups": jobs.len(),
      "decisions":plan.as_ref().map(|p|p.preview()),
      "requests": count,
      "scheduled_requests": rows.len(),
      "skipped": aliases,
      "output": self.output,
      "measurement": measured
    });
    if self.profile == Profile::Qwen35Pipeline {
      report.summary["execution"] = json!({
        "bank":[1,64,128], "resident":[1,64], "planner_width":128, "prefill_width":64,
        "schedule":"m64-rows8-adjacent", "backend":binding.backend, "loads":jobs.len(),
        "budget_s":plan.as_ref().map(|p|p.budget_s), "load_used_only":true
      });
    }
    Ok(report)
  }
}
