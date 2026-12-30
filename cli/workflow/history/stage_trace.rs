//! Host timing diagnostics. These are not NPU activity or speedups.
pub(super) mod graph_chain;
mod phases;
mod resident;
mod workers;
use super::{read, Query, Report};
use serde_json::{json, Value};
use std::{collections::BTreeMap, path::Path};

const ROWS: u64 = 128;
const HALF: &str = "m64-rows8-adjacent";
const LAYERS: [u64; 4] = [0, 8, 16, 24];

#[derive(Default)]
struct Trace<'a> {
  rows: u64,
  half: bool,
  // A worker prints all of its intervals together, after generation.
  spans: BTreeMap<(u64, u64), (u64, u64)>,
  counters: BTreeMap<&'a str, &'a str>,
  workers: workers::Records,
}

impl Trace<'_> {
  fn width(&self) -> u64 {
    if self.half {
      64
    } else {
      ROWS
    }
  }

  // Sum across workers, not across the wall clock. Sub-graph counters are
  // already included in their module and must not be added a second time.
  fn worker_costs(&self, busy: &[u64; 4], row: &mut Value) -> Query<()> {
    if self.counters.is_empty() {
      return Ok(());
    }
    let mut totals = [0.0; 3];
    for (i, layer) in LAYERS.into_iter().enumerate() {
      let us = |metric: &str| -> Query<f64> {
        let key = format!("history_stage{layer}_{metric}_s");
        let value = self
          .counters
          .get(key.as_str())
          .ok_or_else(|| format!("Missing {key}"))?;
        let value = super::finite(value)?;
        if value < 0.0 {
          return Err(format!("Negative duration for {key}"));
        }
        Ok(value * 1e6)
      };
      let mut costs = [0.0, 0.0, us("delta_state")?];
      if self.workers.layer_wall(layer) as f64 > costs[2] + 1.0 {
        return Err(format!("DeltaNet wall exceeds recurrence at layer {layer}"));
      }
      for module in ["attention", "delta", "head"] {
        costs[0] += us(&format!("{module}_graph"))?;
        costs[1] += us(&format!("{module}_read"))? + us(&format!("{module}_write"))?;
      }
      // Durations are printed in hundredths of a microsecond. Each block's
      // endpoint timestamps are truncated to whole microseconds.
      let rounding = self.rows.div_ceil(self.width()) as f64 + 1.0;
      if costs.iter().sum::<f64>() > busy[i] as f64 + rounding {
        return Err(format!(
          "Worker counters exceed measured time at layer {layer}"
        ));
      }
      for (total, cost) in totals.iter_mut().zip(costs) {
        *total += cost;
      }
    }
    let names = ["worker_graph_us", "worker_io_us", "worker_recurrence_us"];
    for (name, value) in names.into_iter().zip(totals) {
      row[name] = json!(value.round() as u64);
    }
    Ok(())
  }

  // Replay a complete, checked trace with no gaps between ready blocks.
  // A change can move the critical path. Never subtract four overlapping totals.
  fn replay(&self, saved: impl Fn(u64, u64) -> u64) -> u64 {
    let mut ready = [0; LAYERS.len()];
    let width = self.width();
    for block in 0..self.rows.div_ceil(width) {
      let pos = block * width;
      let mut upstream = 0;
      for (slot, layer) in ready.iter_mut().zip(LAYERS) {
        let (begin, end) = self.spans[&(pos, layer)];
        *slot = (*slot).max(upstream) + (end - begin - saved(pos, layer));
        upstream = *slot;
      }
    }
    ready[LAYERS.len() - 1]
  }

  fn summarize(&self, schedule: &str) -> Query<Value> {
    let width = self.width();
    let blocks = self.rows.div_ceil(width);
    let mut busy = [0_u64; 4];
    let mut events = BTreeMap::<u64, i32>::new();
    for block in 0..blocks {
      let pos = block * width;
      for (i, layer) in LAYERS.into_iter().enumerate() {
        let &(begin, end) = self
          .spans
          .get(&(pos, layer))
          .ok_or_else(|| format!("missing stage_layer={layer} position={pos}"))?;
        // The preceding stage must finish this block, and this stage its preceding block.
        if (i > 0 && self.spans[&(pos, LAYERS[i - 1])].1 > begin)
          || (block > 0 && self.spans[&(pos - width, layer)].1 > begin)
          || (schedule == "serial" && block > 0 && self.spans[&(pos - width, 24)].1 > begin)
        {
          return Err(format!(
            "causal violation at stage_layer={layer} position={pos}"
          ));
        }
        busy[i] += end - begin;
        *events.entry(begin).or_default() += 1;
        *events.entry(end).or_default() -= 1;
      }
    }

    // Count wall time at concurrency >= 2 once, even with three or four active stages.
    let first = self.spans[&(0, 0)].0;
    let (mut last, mut active, mut idle, mut overlap) = (first, 0_i32, 0_u64, 0_u64);
    for (time, delta) in events {
      if active == 0 {
        idle += time - last;
      } else if active >= 2 {
        overlap += time - last;
      }
      active += delta;
      last = time;
    }
    let mut row = json!({
      "schedule":schedule, "input":self.rows, "blocks":blocks, "span_us":last-first,
      "busy_us":busy, "overlap_us":overlap, "idle_us":idle,
      "estimated_pipeline_us":self.replay(|_, _| 0), "use":"diagnostic"
    });
    self.worker_costs(&busy, &mut row)?;
    self.workers.append(self, schedule, &mut row)?;
    Ok(row)
  }
}

fn number(field: Option<&str>, key: &str) -> Query<u64> {
  field
    .and_then(|s| s.strip_prefix(key))
    .and_then(|v| v.parse().ok())
    .ok_or_else(|| format!("Expected integer field {key} in the stage trace"))
}

fn parse(text: &str) -> Query<Report> {
  let mut requests = BTreeMap::<_, Trace>::new();
  let mut current = None;
  let mut half = false;
  for line in text.lines() {
    // A mixed-width comparison can emit the same schedule name. Only the
    // single-schedule deployment announces the omitted 32-layer M128 bank.
    if line.contains("skipped_m128_graphs=") {
      if half || current.is_some() || line != "skipped_m128_graphs=56" {
        return Err("Invalid M128 omission marker in stage trace".into());
      }
      half = true;
      continue;
    }
    if line.starts_with("worker_layer=") {
      let key = current.ok_or("Worker trace without request")?;
      let trace = requests.get_mut(&key).ok_or("Missing stage trace header")?;
      trace.workers.insert(line)?;
      continue;
    }
    if line.starts_with("history_stage") {
      let key = current.ok_or("Stage counters without request")?;
      let trace = requests.get_mut(&key).ok_or("Missing stage trace header")?;
      for field in line.split_whitespace() {
        let (key, value) = field.split_once('=').ok_or("Malformed stage counter")?;
        if trace.counters.insert(key, value).is_some() {
          return Err(format!("Duplicate stage counter {key}"));
        }
      }
      continue;
    }
    if !line.starts_with("request=") && !line.starts_with("stage_layer=") {
      continue;
    }
    let mut fields = line.split_whitespace();
    if line.starts_with("request=") {
      let request = number(fields.next(), "request=")?;
      let schedule = fields
        .next()
        .and_then(|s| s.strip_prefix("schedule="))
        .ok_or("Missing stage schedule")?;
      workers::threads(schedule)?;
      if half != (schedule == HALF) {
        return Err("M128 omission marker and stage schedule disagree".into());
      }
      let rows = number(fields.next(), "rows=")?;
      if request == 0 || rows == 0 || fields.next().is_some() {
        return Err("Invalid Qwen trace header".into());
      }
      let key = (request, schedule);
      let entry = Trace {
        rows,
        half,
        ..Trace::default()
      };
      if requests.insert(key, entry).is_some() {
        return Err(format!("Duplicate request={request} schedule={schedule}"));
      }
      current = Some(key);
    } else {
      let key = current.ok_or("Stage trace without request")?;
      let trace = requests.get_mut(&key).ok_or("Missing stage trace header")?;
      let layer = number(fields.next(), "stage_layer=")?;
      let pos = number(fields.next(), "position=")?;
      let valid = number(fields.next(), "valid=")?;
      let begin = number(fields.next(), "begin_us=")?;
      let end = number(fields.next(), "end_us=")?;
      if !LAYERS.contains(&layer)
        || pos >= trace.rows
        || pos % trace.width() != 0
        || valid != trace.width().min(trace.rows - pos)
        || end < begin
        || fields.next().is_some()
        || trace.spans.insert((pos, layer), (begin, end)).is_some()
      {
        return Err(format!(
          "Invalid or duplicate stage_layer={layer} position={pos}"
        ));
      }
    }
  }
  let mut out = Report::new(&[
    "request",
    "schedule",
    "input",
    "blocks",
    "span_us",
    "busy_us",
    "overlap_us",
    "idle_us",
    "estimated_pipeline_us",
    "worker_graph_us",
    "worker_io_us",
    "worker_recurrence_us",
  ]);
  out.summary = json!({"scope":"prefill_host_trace", "stage_layers":LAYERS, "use":"diagnostic"});
  if half {
    out.summary["skipped_m128_graphs"] = json!(56);
    out.summary["block_rows"] = json!(64);
  }
  workers::check_groups(&requests, &mut out)?;
  for (&(request, schedule), trace) in &requests {
    if trace.spans.is_empty() {
      if !trace.counters.is_empty() || !trace.workers.is_empty() {
        return Err(format!(
          "Stage counters without spans for request={request}"
        ));
      }
      continue;
    }
    let mut row = trace
      .summarize(schedule)
      .map_err(|e| format!("request={request} schedule={schedule}: {e}"))?;
    row["request"] = json!(request);
    out.rows.push(row);
  }
  out.rows.sort_by_key(|row| {
    let order = match row["schedule"].as_str() {
      Some("serial") => 0,
      Some("pipeline") => 1,
      Some("adjacent" | "pairs") => 3,
      Some("rows8-adjacent" | "rows8-refresh" | "rows8-pairs" | "combined") => 4,
      _ => 2,
    };
    (row["request"].as_u64(), order)
  });
  Ok(out)
}

/// A summary never substitutes a diagnostic log for a measurement.
pub(in crate::workflow) fn suggest(
  root: &Path,
  queue: &str,
  requested: Option<&str>,
  report: &mut Report,
) -> Query<()> {
  let status = crate::scheduler::observed_run(root, queue)?;
  let mut tags = status
    .rows
    .iter()
    .filter(|row| row["diagnostic_log"] == true)
    .filter_map(|row| row["job"].as_str())
    .peekable();
  if tags.peek().is_none() {
    return Ok(());
  }
  let mut hint = format!("specferry analyze performance --in-queue {queue} --view breakdown");
  if let Some(tag) = requested {
    if !tags.any(|name| name == tag) {
      return Err(format!(
        "No measurement or released log for --tag {tag}. Inspect specferry manage jobs \
         --in-queue {queue} --fields job,state,diagnostic_log"
      ));
    }
    hint.push_str(&format!(" --tag {tag}"));
    return Err(format!(
      "No measurement for --tag {tag}. Inspect the diagnostic log: {hint}"
    ));
  }
  report
    .warnings
    .push(format!("To check for diagnostic timings: {hint}"));
  Ok(())
}

/// Called only when the requested breakdown has no matching measurement.
/// The queue reader decides release eligibility. A readable log alone never does.
pub(in crate::workflow) fn observed(
  root: &Path,
  queue: &str,
  requested: Option<&str>,
  input: Option<u64>,
  formal: &Report,
) -> Query<Option<Report>> {
  let status = crate::scheduler::observed_run(root, queue)?;
  if status.summary["state"] == "safety-stop" {
    return Err(format!(
      "Queue {queue} is stopped for safety. Inspect manage jobs --in-queue {queue}"
    ));
  }
  let mut labels = std::collections::BTreeSet::new();
  for row in &formal.rows {
    if let Some(tag) = row["tag"].as_str().or(row["job"].as_str()) {
      labels.insert(tag);
    }
  }
  let mut choices = Vec::new();
  let mut selected = None;
  let mut skipped = Vec::new();
  for row in &status.rows {
    let tag = row["job"].as_str().ok_or("Missing observed job name")?;
    if row["diagnostic_log"] != true {
      continue;
    }
    labels.insert(tag);
    if requested.is_some_and(|name| name != tag) {
      continue;
    }
    super::identifier(tag)?;
    let file = format!("qualify/results/{tag}/stdout.log");
    let mut trace = match load(&super::child(root, &file)?) {
      Ok(Some(trace)) => trace,
      Ok(None) => continue,
      Err(e) if requested.is_some() => return Err(format!("{tag}: {e}")),
      Err(e) => {
        skipped.push(format!("{tag}: {e}"));
        continue;
      }
    };
    trace
      .rows
      .retain(|row| input.is_none_or(|n| row["input"] == n));
    if trace.rows.is_empty() || !trace.errors.is_empty() {
      skipped.push(format!("{tag}: incomplete trace or no matching input"));
      continue;
    }
    let kind = trace.summary["scope"].as_str().unwrap_or("trace");
    let attempt = row["attempt"]
      .as_u64()
      .map_or("?".into(), |n| n.to_string());
    choices.push(format!(
      "job={tag} attempt={attempt} {kind}: specferry analyze performance \
       --view breakdown --in-queue {queue} --tag {tag}"
    ));
    trace.summary["job"] = json!(tag);
    trace.summary["attempt"] = row["attempt"].clone();
    trace.summary["queue"] = json!(queue);
    trace.summary["state"] = status.summary["state"].clone();
    trace.summary["job_state"] = row["state"].clone();
    trace.summary["source"] = json!(file);
    trace.summary["use"] = json!("diagnostic");
    trace.summary["qualified"] = json!(false);
    selected = Some(trace);
  }
  if choices.len() > 1 {
    return Err(format!(
      "Multiple diagnostic traces. Choose one:\n{}",
      choices.join("\n")
    ));
  }
  if let Some(mut trace) = selected {
    trace.warnings.extend(skipped);
    return Ok(Some(trace));
  }
  if let Some(tag) = requested {
    let available = labels.into_iter().collect::<Vec<_>>().join(", ");
    return Err(format!(
      "No measurement or released matching trace for --tag {tag}. \
       Recorded labels: [{available}]. Inspect specferry manage jobs --in-queue {queue}"
    ));
  }
  if !skipped.is_empty() {
    return Err(skipped.join("\n"));
  }
  Ok(None)
}

pub(in crate::workflow) fn load(path: &Path) -> Query<Option<Report>> {
  let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
    return Ok(None);
  };
  if path.metadata().is_ok_and(|m| m.len() > 1024 * 1024) {
    return Ok(None);
  }
  let text = read(path.parent().ok_or("Missing trace directory")?, name)?;
  if text
    .lines()
    .any(|s| s.starts_with("mode=") && s.contains(" next_mask="))
  {
    return graph_chain::parse(&text).map(Some);
  }
  if text
    .lines()
    .any(|s| s.starts_with("prefill_parts_us=") || s.starts_with("prefill_block="))
  {
    return super::moe_stages::parse(&text).map(Some);
  }
  if text.lines().any(|s| s.starts_with("resident_phase=")) {
    return resident::parse(&text).map(Some);
  }
  if text
    .split_whitespace()
    .any(|field| field == "history_trace=on")
  {
    return phases::parse(&text).map(Some);
  }
  text
    .lines()
    .any(|l| l.starts_with("stage_layer=") || l.starts_with("worker_layer="))
    .then(|| parse(&text))
    .transpose()
}

#[cfg(test)]
mod tests {
  use super::*;
  use std::fmt::Write;

  #[test]
  fn overlap_counts_wall_time_once_and_requires_all_dependencies() {
    let mut log = String::from("request=1 schedule=serial rows=1\n");
    for (schedule, gap) in [("serial", 42usize), ("pipeline", 10)] {
      writeln!(log, "request=2 schedule={schedule} rows=257").unwrap();
      for (i, layer) in LAYERS.into_iter().enumerate() {
        for (block, valid) in [128, 128, 1].into_iter().enumerate() {
          let start = block * gap + i * 10;
          let pos = block * 128;
          let fields = format!("stage_layer={layer} position={pos} valid={valid}");
          writeln!(log, "{fields} begin_us={start} end_us={}", start + 10).unwrap();
        }
      }
    }
    let result = parse(&log).unwrap();
    assert_eq!(result.rows.len(), 2);
    assert_eq!(result.rows[0]["idle_us"], 4);
    assert_eq!(result.rows[1]["span_us"], 60);
    assert_eq!(result.rows[1]["busy_us"], json!([30, 30, 30, 30]));
    assert_eq!(result.rows[1]["overlap_us"], 40);
    assert_eq!(result.rows[0]["estimated_pipeline_us"], 60);
    assert_eq!(result.rows[1]["estimated_pipeline_us"], 60);
    assert!(parse(&log.replace("begin_us=10 ", "begin_us=9 ")).is_err());
    assert!(parse(&log.replace("valid=1 ", "valid=2 ")).is_err());
    assert!(parse(log.trim_end().rsplit_once('\n').unwrap().0).is_err());
  }

  #[test]
  fn replay_recomputes_the_longest_path_after_unequal_savings() {
    let mut t = Trace {
      rows: 256,
      ..Trace::default()
    };
    for (pos, stages) in [(0, [2, 9, 2, 2]), (128, [7, 3, 2, 2])] {
      for (layer, cost) in LAYERS.into_iter().zip(stages) {
        t.spans.insert((pos, layer), (0, cost));
      }
    }
    assert_eq!(t.replay(|_, _| 0), 18);
    assert_eq!(t.replay(|p, l| if (p, l) == (0, 8) { 8 } else { 0 }), 16);
  }

  #[test]
  fn sums_worker_costs_without_counting_nested_timers_twice() {
    let mut log = String::from("request=1 schedule=pipeline rows=128\n");
    for layer in LAYERS {
      let start = layer * 10;
      let span = format!("stage_layer={layer} position=0 valid=128 begin_us={start}");
      writeln!(log, "{span} end_us={}", start + 80).unwrap();
      let key = format!("history_stage{layer}");
      for module in ["attention", "delta", "head"] {
        for part in ["graph", "read", "write"] {
          writeln!(log, "{key}_{module}_{part}_s=0.000005").unwrap();
        }
      }
      writeln!(
        log,
        "{key}_projection_graph_s=0.000002 {key}_delta_state_s=0.000010"
      )
      .unwrap();
    }
    let report = parse(&log).unwrap();
    assert_eq!(report.rows[0]["worker_graph_us"], 60);
    assert_eq!(report.rows[0]["worker_io_us"], 120);
    assert_eq!(report.rows[0]["worker_recurrence_us"], 40);
    assert!(parse(&log.replace("0.000010", "0.000090")).is_err());
    assert!(parse(log.trim_end().rsplit_once('\n').unwrap().0).is_err());
    assert!(parse(&format!("{log}history_stage0_delta_state_s=0.0")).is_err());
  }

  #[test]
  fn worker_groups_keep_cpu_and_wait_nested() {
    let entry = |schedule: &str| {
      let mut log = format!("request=1 schedule={schedule} rows=128\n");
      for layer in LAYERS {
        let start = layer * 10;
        let fields = format!("stage_layer={layer} position=0 valid=128 begin_us={start}");
        writeln!(log, "{fields} end_us={}", start + 80).unwrap();
        writeln!(
          log,
          "worker_layer={layer} position=0 calls=6 wall_us=70 pending_us=10 \
           main_work_us=30 helper_work_us=40 wait_us=20 cpu_us=75 \
           main_cpu_us=35 convert_cpu_us=7 recur_cpu_us=60"
        )
        .unwrap();
      }
      log
    };
    let original = entry("pipeline");
    let log = format!(
      "{original}{}{}",
      entry("pipeline-1x4"),
      entry("pipeline-2x2")
    );
    let report = parse(&log).unwrap();
    assert!(report.warnings.is_empty());
    assert_eq!(report.rows.len(), 3);
    let row = &report.rows[2];
    assert_eq!(row["team_wall_us"], 280);
    assert_eq!(row["team_cpu_us"], 300);
    assert_eq!(row["team_sampled_recur_cpu_us"], 240);
    assert_eq!(row["worker_blocks"][3]["worker_layer"], 24);
    assert_eq!(row["worker_blocks"][3]["stage_us"], 80);
    assert_eq!(row["estimated_pipeline_us"], 320);
    assert_eq!(row["estimated_half_team_us"], 180);
    assert_eq!(row["estimated_without_team_us"], 40);
    assert!(parse(&log.replace("pipeline-2x2", "pipeline-5x2")).is_err());
    assert!(parse(&log.replace("wait_us=20", "wait_us=40")).is_err());
    assert!(parse(&log.replace("recur_cpu_us=60", "recur_cpu_us=70")).is_err());
    assert!(parse(log.trim_end().rsplit_once('\n').unwrap().0).is_err());
    assert!(parse(&format!("{log}{}", log.lines().last().unwrap())).is_err());
    let pair = format!("{original}{}", entry("residual"));
    assert!(parse(&pair).is_err());
    assert_eq!(parse(&(pair + &entry("adjacent"))).unwrap().rows.len(), 3);
    let pair = format!("{original}{}{}", entry("rows8"), entry("adjacent"));
    assert!(parse(&pair).is_err());
    let log = pair + &entry("rows8-adjacent");
    let report = parse(&log).unwrap();
    assert_eq!(report.rows[3]["schedule"], "rows8-adjacent");
    assert!(parse(&(log + &entry("refresh"))).is_err());
    let pairs = format!("{original}{}{}", entry("rows8"), entry("pairs"));
    assert!(parse(&pairs).is_err());
    let log = pairs + &entry("rows8-pairs");
    let report = parse(&log).unwrap();
    assert_eq!(report.rows[2]["schedule"], "pairs");
    assert_eq!(report.rows[3]["schedule"], "rows8-pairs");
    assert_eq!(report.rows[3]["blocks"], 1);
    assert!(parse(&(log + &entry("adjacent"))).is_err());
  }

  #[test]
  fn skipped_graphs_select_only_the_m64_trace() {
    let marker = "skipped_m128_graphs=56\n";
    let mut log = String::from(marker);
    for i in 1..=3 {
      writeln!(log, "request={i} schedule={HALF} rows=81").unwrap();
    }
    for layer in LAYERS {
      for (pos, valid) in [(0, 64), (64, 17)] {
        let begin = layer + pos / 8;
        writeln!(
          log,
          "stage_layer={layer} position={pos} valid={valid} begin_us={begin} end_us={}",
          begin + 8
        )
        .unwrap();
        writeln!(
          log,
          "worker_layer={layer} position={pos} calls=6 wall_us=6 pending_us=1 \
           main_work_us=3 helper_work_us=4 wait_us=2 cpu_us=7 \
           main_cpu_us=3 convert_cpu_us=1 recur_cpu_us=5"
        )
        .unwrap();
      }
    }
    let report = parse(&log).unwrap();
    assert!(report.warnings.is_empty());
    assert_eq!(report.rows.len(), 1);
    let row = &report.rows[0];
    assert_eq!(row["request"], 3);
    assert_eq!(row["blocks"], 2);
    assert_eq!(row["worker_blocks"][0]["valid"], 64);
    assert_eq!(row["worker_blocks"][4]["valid"], 17);
    assert_eq!(row["estimated_pipeline_us"], 40);
    assert_eq!(row["estimated_without_team_us"], 10);
    assert!(parse(log.strip_prefix(marker).unwrap()).is_err());
    assert!(parse(&format!("{marker}{log}")).is_err());
    assert!(parse(&log.replace("=56", "=55")).is_err());
    assert!(parse(&log.replacen(HALF, "pipeline", 1)).is_err());
    assert!(parse(&log.replace("position=64", "position=128")).is_err());
    assert!(parse(&log.replace("valid=64", "valid=81")).is_err());
  }

  #[test]
  fn replay_keeps_each_stage_and_block_dependency() {
    let mut trace = Trace {
      rows: 256,
      ..Trace::default()
    };
    // Deliberately staggered. The second block waits on the previous block
    // at stage 1, then on its own upstream output at stages 2 and 3.
    for (block, widths) in [[1, 9, 1, 1], [2, 1, 9, 2]].into_iter().enumerate() {
      for (i, duration) in widths.into_iter().enumerate() {
        let start = 50 * block as u64 + 10 * i as u64;
        trace
          .spans
          .insert((block as u64 * ROWS, LAYERS[i]), (start, start + duration));
      }
    }
    let row = trace.summarize("serial").unwrap();
    assert_eq!(row["estimated_pipeline_us"], 22);
    assert_eq!(row["span_us"], 82);
  }
}
