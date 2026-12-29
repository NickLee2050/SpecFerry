//! DeltaNet team measurements nested in the existing stage recurrence timer.
use super::{json, number, BTreeMap, Query, Report, Trace, Value, HALF};
use std::collections::BTreeSet;

const FIELDS: [&str; 10] = [
  "calls=",
  "wall_us=",
  "pending_us=",
  "main_work_us=",
  "helper_work_us=",
  "wait_us=",
  "cpu_us=",
  "main_cpu_us=",
  "convert_cpu_us=",
  "recur_cpu_us=",
];

const COLUMNS: [&str; 10] = [
  "team_calls",
  "team_wall_us",
  "team_pending_us",
  "team_main_work_us",
  "team_helper_work_us",
  "team_wait_us",
  "team_cpu_us",
  "team_main_cpu_us",
  "team_sampled_convert_cpu_us",
  "team_sampled_recur_cpu_us",
];

pub(super) fn threads(schedule: &str) -> Query<u64> {
  match schedule {
    "serial" | "pipeline" | "residual" | "adjacent" | "stripe32" | "refresh" | "combined"
    | "rows8" | "rows8-refresh" | "rows8-adjacent" | "pairs" | "rows8-pairs" | HALF => Ok(4),
    _ => match schedule.strip_prefix("pipeline-").map(str::as_bytes) {
      Some([b'1'..=b'4', b'x', n @ (b'2' | b'4')]) => Ok(u64::from(*n - b'0')),
      _ => Err(format!("Invalid stage schedule {schedule}")),
    },
  }
}

pub(super) fn check_groups(
  requests: &BTreeMap<(u64, &str), Trace<'_>>,
  out: &mut Report,
) -> Query<()> {
  // The runner emits the same selected schedules for every request, but only
  // one request may be traced. Recover the expected set from all headers.
  let mut schedules = BTreeSet::new();
  let mut traced = BTreeMap::new();
  let mut detailed = false;
  for (&(request, schedule), trace) in requests {
    schedules.insert(schedule);
    if !trace.spans.is_empty() {
      traced.insert(request, trace.rows);
      detailed |= !trace.workers.is_empty();
    }
  }
  let half = schedules.contains(HALF);
  let paired = schedules.contains("rows8-adjacent")
    || (schedules.contains("rows8") && schedules.contains("adjacent"));
  let handoff = !paired && (schedules.contains("residual") || schedules.contains("adjacent"));
  if schedules.contains("pairs") || schedules.contains("rows8-pairs") {
    if schedules != BTreeSet::from(["pipeline", "rows8", "pairs", "rows8-pairs"]) {
      return Err("Expected the four pair comparison schedules".into());
    }
  } else if paired {
    if schedules
      .iter()
      .any(|s| !matches!(*s, "pipeline" | "rows8" | "adjacent" | "rows8-adjacent"))
    {
      return Err("Unexpected schedule in paired handoff comparison".into());
    }
    schedules.extend(["rows8", "adjacent", "rows8-adjacent"]);
  } else if schedules.contains("rows8") || schedules.contains("rows8-refresh") {
    schedules.extend(["rows8", "refresh", "rows8-refresh"]);
  } else if schedules
    .iter()
    .any(|s| matches!(*s, "stripe32" | "refresh" | "combined"))
  {
    schedules.extend(["stripe32", "refresh", "combined"]);
  }
  let plans = half
    || schedules.contains("stripe32")
    || schedules.contains("rows8")
    || schedules.iter().any(|s| s.starts_with("pipeline-"));
  if handoff || plans {
    if !half {
      schedules.insert("pipeline");
    }
    if handoff {
      schedules.extend(["residual", "adjacent"]);
    }
  } else {
    schedules.extend(["serial", "pipeline"]);
  }
  for (request, rows) in traced {
    for &schedule in &schedules {
      let trace = requests.get(&(request, schedule));
      if !handoff && !plans && trace.is_none() {
        out
          .warnings
          .push(format!("No {schedule} header for traced request {request}"));
        continue;
      }
      if !trace.is_some_and(|t| {
        t.rows == rows
          && !t.spans.is_empty()
          && (!(detailed || handoff || plans) || !t.workers.is_empty())
      }) {
        return Err(format!(
          "Missing or inconsistent request={request} schedule={schedule} trace"
        ));
      }
    }
  }
  if detailed {
    out.extend_columns(&COLUMNS);
    out.summary["team_timing"] = json!({
      "scope":"sum_across_stage_blocks",
      "wall_inside":"worker_recurrence_us",
      "wall_includes":["pending","main_work","wait"],
      "helper_work":"overlapping_wall_sum",
      "cpu_includes":"main_cpu",
      "cpu_split":"row loop CPU estimated from sampled conversion and recurrence",
      "replay":"no gaps, fixed non-team durations, half or no measured team wall per block"
    });
  }
  Ok(())
}

#[derive(Default)]
pub(super) struct Records(BTreeMap<(u64, u64), [u64; 10]>);

impl Records {
  pub(super) fn is_empty(&self) -> bool {
    self.0.is_empty()
  }

  pub(super) fn insert(&mut self, line: &str) -> Query<()> {
    let mut fields = line.split_whitespace();
    let layer = number(fields.next(), "worker_layer=")?;
    let pos = number(fields.next(), "position=")?;
    let mut times = [0; 10];
    for (slot, name) in times.iter_mut().zip(FIELDS) {
      *slot = number(fields.next(), name)?;
    }
    if fields.next().is_some() || self.0.insert((pos, layer), times).is_some() {
      return Err(format!(
        "Invalid or duplicate worker_layer={layer} position={pos}"
      ));
    }
    Ok(())
  }

  pub(super) fn layer_wall(&self, layer: u64) -> u128 {
    self
      .0
      .iter()
      .filter(|((_, i), _)| *i == layer)
      .map(|(_, times)| u128::from(times[1]))
      .sum()
  }

  pub(super) fn append(&self, trace: &Trace<'_>, schedule: &str, row: &mut Value) -> Query<()> {
    if self.is_empty() {
      return Ok(());
    }
    if self.0.keys().ne(trace.spans.keys()) {
      return Err("Missing or unexpected worker block".into());
    }
    let threads = u128::from(threads(schedule)?);
    let mut totals = [0_u64; 10];
    let mut blocks = Vec::new();
    for (&(pos, layer), times) in &self.0 {
      let (start, end) = trace.spans[&(pos, layer)];
      let [calls, wall, pending, main, helpers, wait, cpu, main_cpu, convert, recur] =
        times.map(u128::from);
      // Each eight-layer stage has six recurrent layers. A single valid row
      // takes the scalar submission path, outside advance_rows timing.
      let single = trace.rows - pos == 1;
      if (single && times.iter().any(|&x| x != 0))
        || (!single && (calls != 6 || wall == 0 || cpu == 0))
        || wall > u128::from(end - start)
        || pending + main + wait > wall
        || helpers >= (wall + 1 - pending) * (threads - 1)
        || main_cpu > cpu
        || cpu >= (wall + 1) * threads
        || convert + recur > cpu
      {
        return Err(format!("Inconsistent worker_layer={layer} position={pos}"));
      }
      let valid = trace.width().min(trace.rows - pos);
      let mut block = json!({"worker_layer":layer,"position":pos,"valid":valid});
      block["stage_us"] = json!(end - start);
      for ((total, &value), column) in totals.iter_mut().zip(times).zip(COLUMNS) {
        *total = total.checked_add(value).ok_or("DeltaNet total overflow")?;
        block[column] = json!(value);
      }
      blocks.push(block);
    }
    for (name, value) in COLUMNS.into_iter().zip(totals) {
      row[name] = json!(value);
    }
    row["worker_blocks"] = json!(blocks);
    // The per-block checks above guarantee complete and bounded wall durations.
    let estimate = |d: u64| trace.replay(|pos, layer| self.0[&(pos, layer)][1] / d);
    row["estimated_half_team_us"] = json!(estimate(2));
    row["estimated_without_team_us"] = json!(estimate(1));
    Ok(())
  }
}
