//! One immutable deployment per invocation. Only the supervisor owns devices.
mod execution;
mod results;

use crate::common::{Query, Report};
use clap::{Args, ValueEnum};
use serde_json::json;
use std::collections::HashSet;
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq)]
enum Profile {
    Gemma12W4,
    Qwen4W6,
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq)]
enum Mode {
    Grouped,
    Independent,
    Compare,
}

#[derive(Args)]
pub(super) struct Schedule {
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

struct Request {
    tag: String,
    ids: String,
    cap: u32,
    seconds: u32,
    seed: bool,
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
            || !matches!(*kind, "seed" | "request")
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
            tag: tag.to_string(),
            seed: *kind == "seed",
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
        let capacity = match self.profile {
            Profile::Gemma12W4 => 2048,
            Profile::Qwen4W6 => 512,
        };
        let rows = requests(path, capacity, self.budget.get())?;
        let jobs = self.launches(&rows);
        let mut report = Report::new(&["job", "tags", "caps", "reserved_s", "state"]);
        let mut queue = execution::Queue::open(self, &jobs).map_err(|e| e.to_string())?;
        for job in &jobs {
            let state = match &mut queue {
                None => "conditional",
                Some(q) => q.execute(job).map_err(|e| format!("{}: {e}", job.name))?,
            };
            report.rows.push(json!({"job":job.name,"tags":job.rows.iter().map(|r|&r.tag).collect::<Vec<_>>(),
              "caps":job.rows.iter().map(|r|r.cap).collect::<Vec<_>>(),"reserved_s":job.seconds,"state":state}));
        }
        let measured = queue
            .map(|q| q.finish())
            .transpose()
            .map_err(|e| e.to_string())?;
        report.summary = json!({"preview":self.supervisor.is_none(),"planned_groups":jobs.len(),
            "requests":rows.len(),"output":self.output,"measurement":measured});
        Ok(report)
    }
}
