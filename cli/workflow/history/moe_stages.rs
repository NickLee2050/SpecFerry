//! Four-card Gemma MoE generation. Each forward call has its own host clock.
use super::{finite, json, Query, Report, Value};
use specferry_inference::metrics::decode_rate;
use std::{collections::BTreeMap, str::Lines};

const PARTS: [&str; 7] = [
  "select_us",
  "input_us",
  "attention_us",
  "route_us",
  "relay_us",
  "ffn_us",
  "output_us",
];

fn after<'a>(line: Option<&'a str>, prefix: &str) -> Query<&'a str> {
  line
    .and_then(|s| s.strip_prefix(prefix))
    .ok_or_else(|| format!("Expected {prefix} in MoE generation trace"))
}

fn integer(s: &str) -> Query<u64> {
  s.parse().map_err(|_| "Invalid MoE integer".into())
}

fn metric(line: Option<&str>, prefix: &str) -> Query<f64> {
  let v = finite(after(line, prefix)?)?;
  if v < 0. {
    return Err(format!("Negative {prefix} in MoE generation trace"));
  }
  Ok(v)
}

// Reuse measured stage durations. The next block can enter only when a
// slot has been released by the last stage, even if card zero is idle.
fn estimated_span(durations: &[[u64; 4]], window: usize) -> Query<u64> {
  let mut ends = [0u64; 4];
  let mut done = vec![0; durations.len() + window];
  for (block, parts) in durations.iter().enumerate() {
    let mut ready = done[block];
    for (end, elapsed) in ends.iter_mut().zip(parts) {
      ready = ready
        .max(*end)
        .checked_add(*elapsed)
        .ok_or("MoE duration overflow")?;
      *end = ready;
    }
    done[block + window] = ready;
  }
  Ok(ends[3])
}

fn prefill(
  lines: &mut Lines<'_>,
  blocks: u64,
  window: usize,
  ttft: f64,
  row: &mut Value,
) -> Query<()> {
  let parts: [u64; 7] = serde_json::from_str(after(lines.next(), "prefill_parts_us=")?)
    .map_err(|_| "Expected seven MoE Prefill counters")?;
  let mut events = BTreeMap::<u64, i32>::new();
  let mut ends = [0; 4];
  let mut busy = [0u64; 4];
  let mut released = [0; 4];
  let mut durations = vec![];
  for block in 0..blocks {
    let prefix = format!("prefill_block={block} stages_us=[(");
    let mut pairs = after(lines.next(), &prefix)?
      .strip_suffix(")]")
      .ok_or("Invalid MoE stage list")?
      .split("), (");
    let mut parts = [0; 4];
    let slot = block as usize % window;
    let mut ready = released[slot];
    for stage in 0..4 {
      let (start, end) = pairs
        .next()
        .and_then(|s| s.split_once(", "))
        .ok_or("Missing MoE stage interval")?;
      let (start, end) = (integer(start)?, integer(end)?);
      if start < ready.max(ends[stage]) || start >= end || end as f64 > ttft * 1e6 + 1. {
        return Err(format!("Invalid interval at block={block} stage={stage}"));
      }
      parts[stage] = end - start;
      busy[stage] += parts[stage];
      ends[stage] = end;
      ready = end;
      *events.entry(start).or_default() += 1;
      *events.entry(end).or_default() -= 1;
    }
    durations.push(parts);
    released[slot] = ready;
    if pairs.next().is_some() {
      return Err("Extra MoE stage interval".into());
    }
  }
  // Parts sum over layers and blocks. Only the union of concurrent intervals
  // measures overlap, counting three or four active stages just once.
  let sum = |v: &[u64]| v.iter().copied().map(u128::from).sum::<u128>();
  if sum(&parts) > sum(&busy) {
    return Err("MoE Prefill counters exceed stage time".into());
  }
  let first = *events.keys().next().ok_or("Missing MoE stages")?;
  let (mut last, mut active, mut overlap) = (first, 0, 0);
  let mut peak = 0;
  for (time, delta) in events {
    if active >= 2 {
      overlap += time - last;
    }
    active += delta;
    peak = peak.max(active);
    last = time;
  }
  row["blocks"] = json!(blocks);
  row["prefill_window"] = json!(window);
  row["peak_stages"] = json!(peak);
  if window > 1 {
    row["estimated_window3_us"] = json!(estimated_span(&durations, 3)?);
    row["estimated_window4_us"] = json!(estimated_span(&durations, 4)?);
  }
  row["span_us"] = json!(last - first);
  row["overlap_us"] = json!(overlap);
  row["busy_us"] = json!(busy);
  for (part, time) in PARTS.into_iter().zip(parts) {
    row[part] = json!(time);
  }
  Ok(())
}

fn generation(
  lines: &mut Lines<'_>,
  request: usize,
  schedule: &str,
  capacity: u64,
  window: usize,
) -> Query<Value> {
  let header = format!("request={request} schedule={schedule} rows=");
  let input = integer(after(lines.next(), &header)?)?;
  if capacity == 512 && !matches!(input, 128 | 256 | 384 | 512) {
    return Err("Expected full M128 blocks within C512".into());
  }
  if capacity == 2048 && (!(128..=capacity).contains(&input) || input % 128 > 1) {
    return Err("Expected complete M128 blocks and at most one M1 tail row within C2048".into());
  }
  let available = capacity + 1 - input;
  // An audit omits the generation report and cannot supply any of these fields.
  let reset = metric(lines.next(), "reset_and_validate_s=")?;
  if lines.next() != Some("kv_sync=ranged") {
    return Err("Missing MoE ranged KV synchronization".into());
  }
  let mut fields = after(lines.next(), "repeat=1 ")?.split_whitespace();
  let n = integer(after(fields.next(), "output_tokens=")?)?;
  let ttft = metric(fields.next(), "ttft_s=")?;
  let wall = metric(fields.next(), "wall_s=")?;
  let rate = metric(fields.next(), "output_tok_s=")?;
  if fields.next().is_some() || n == 0 || n > available || ttft <= 0. || rate <= 0. {
    return Err("Invalid MoE generation metrics".into());
  }
  let decode = decode_rate(n as usize, ttft, wall);
  if n == 1 {
    if ttft != wall {
      return Err("Single-token generation must end at TTFT".into());
    }
  } else if decode.is_none() || metric(lines.next(), "post_first_tok_s=")? <= 0. {
    return Err("Invalid MoE Decode timing".into());
  }
  let stop = after(lines.next(), "stop_reason=")?;
  let ids = after(lines.next(), "ids ")?
    .split_whitespace()
    .map(integer)
    .collect::<Query<Vec<_>>>()?;
  let eos = ids.iter().position(|id| matches!(*id, 1 | 106 | 50));
  let valid = match stop {
    "eos" => eos == Some(n as usize - 1),
    "max_new_tokens" => eos.is_none(),
    "capacity" => eos.is_none() && n == available,
    _ => false,
  };
  if !valid || ids.len() != n as usize || ids.iter().any(|&id| id >= 262144) {
    return Err("Invalid MoE output IDs or stop reason".into());
  }
  let second = if n > 1 {
    let wait = metric(lines.next(), "second_token_wait_s=")?;
    if wait <= 0. || wait > wall - ttft + 2e-6 {
      return Err("Invalid MoE second token wait".into());
    }
    Some(wait)
  } else {
    None
  };
  let irregular = integer(after(lines.next(), "irregular_rows=")?)?;
  let mut row = json!({
    "request":request, "schedule":schedule, "input":input, "output":n, "stop_reason":stop,
    "ids":ids, "irregular_rows":irregular, "reset_and_validate_s":reset, "ttft_s":ttft,
    "wall_s":wall, "second_token_wait_s":second, "decode_tok_s":decode,
    "output_tok_s":n as f64 / wall, "use":"diagnostic"
  });
  if capacity == 2048 {
    row["stage_rows"] = json!(input / 128 * 128);
    row["tail_rows"] = json!(input % 128);
  }
  let limit = if schedule == "pipeline" { window } else { 1 };
  prefill(lines, input / 128, limit, ttft, &mut row)?;
  Ok(row)
}

pub(super) fn parse(text: &str) -> Query<Report> {
  let mut lines = text.trim().lines();
  let prepare = metric(lines.next(), "prepare_s=")?;
  let capacity = if lines.clone().next() == Some("context_capacity=2048") {
    lines.next();
    2048
  } else {
    512
  };
  let window = if lines.clone().next() == Some("prefill_window=4") {
    lines.next();
    4
  } else {
    3
  };
  let mut report = Report::new(&[
    "request",
    "schedule",
    "input",
    "output",
    "stop_reason",
    "irregular_rows",
    "schedules_match",
    "ttft_s",
    "wall_s",
    "second_token_wait_s",
    "decode_tok_s",
    "span_us",
    "overlap_us",
    "busy_us",
    "prefill_window",
    "peak_stages",
    "estimated_window3_us",
    "estimated_window4_us",
  ]);
  report.extend_columns(&PARTS);
  report.summary = json!({"scope":"moe_stage_generation","use":"diagnostic",
    "prepare_s":prepare, "parts":"prefill_worker_sums", "route_us":"read+route+write"});
  report.summary["estimates"] = json!("fixed M128 stage durations, no dispatch delay or M1 tail");
  if capacity == 2048 {
    report.extend_columns(&["stage_rows", "tail_rows"]);
    report.summary["context_capacity"] = json!(capacity);
    report.summary["stage_scope"] = json!("complete M128 blocks only, including worker counters");
    report.summary["ttft_scope"] = json!("entire prompt including any M1 tail and first token");
  }
  // The producer emits all three schedules for each prompt in a single load.
  // Strict order also rejects partial groups and concatenated foreign reports.
  while lines.clone().next().is_some() {
    let request = report.rows.len() / 3 + 1;
    let mut group = vec![];
    for schedule in ["relay", "serial", "pipeline"] {
      let row = generation(&mut lines, request, schedule, capacity, window)
        .map_err(|e| format!("request={request} schedule={schedule}: {e}"))?;
      group.push(row);
    }
    if group.iter().any(|r| r["input"] != group[0]["input"]) {
      return Err(format!("Inconsistent input length for request={request}"));
    }
    let matched = group
      .iter()
      .all(|r| r["ids"] == group[0]["ids"] && r["stop_reason"] == group[0]["stop_reason"]);
    for mut row in group {
      row["schedules_match"] = json!(matched);
      report.rows.push(row);
    }
  }
  if report.rows.is_empty() {
    return Err("Missing MoE generation records".into());
  }
  Ok(report)
}

#[cfg(test)]
mod tests {
  use super::*;
  use std::fmt::Write;

  fn batch() -> String {
    records([384, 128])
  }

  fn records(lengths: [usize; 2]) -> String {
    records_with_window(lengths, 3)
  }

  fn records_with_window([first, second]: [usize; 2], window: usize) -> String {
    let mut text = String::from("prepare_s=2\n");
    for (request, rows) in [(1, first), (2, second)] {
      for schedule in ["relay", "serial", "pipeline"] {
        writeln!(text, "request={request} schedule={schedule} rows={rows}").unwrap();
        text.push_str("reset_and_validate_s=0.1\nkv_sync=ranged\n");
        text.push_str("repeat=1 output_tokens=2 ttft_s=1 wall_s=2 output_tok_s=1\n");
        text.push_str("post_first_tok_s=1\nstop_reason=eos\nids 100 106\n");
        text.push_str("second_token_wait_s=0.99\nirregular_rows=0\n");
        text.push_str("prefill_parts_us=[1, 2, 3, 4, 0, 6, 7]\n");
        for block in 0..rows / 128 {
          let start = if schedule == "pipeline" {
            (block + block / window * (4 - window)) * 10
          } else {
            block * 40
          };
          let stages = [0, 10, 20, 30].map(|t| (start + t, start + t + 10));
          writeln!(text, "prefill_block={block} stages_us={stages:?}").unwrap();
        }
      }
    }
    text
  }

  #[test]
  fn independent_requests_count_concurrent_time_once() {
    let rows = parse(&batch()).unwrap().rows;
    assert_eq!(rows.len(), 6);
    assert_eq!(rows[1]["span_us"], 120);
    assert_eq!(rows[1]["overlap_us"], 0);
    assert_eq!(rows[2]["span_us"], 60);
    assert_eq!(rows[2]["overlap_us"], 40);
    assert_eq!(rows[2]["busy_us"], json!([30, 30, 30, 30]));
    assert_eq!(rows[2]["route_us"], 4);
    assert_eq!(rows[5]["overlap_us"], 0);
    assert_eq!(rows[5]["decode_tok_s"], 1.0);
    let log = batch().replacen("ids 100", "ids 101", 1);
    assert_eq!(parse(&log).unwrap().rows[2]["schedules_match"], false);
  }

  fn long_batch(first: usize) -> String {
    records([first, 1920]).replacen("prepare_s=2\n", "prepare_s=2\ncontext_capacity=2048\n", 1)
  }

  #[test]
  fn long_prompt_times_only_complete_blocks_but_counts_the_tail_at_ttft() {
    let log = long_batch(1025);
    let result = parse(&log).unwrap();
    assert_eq!(result.summary["context_capacity"], 2048);
    let row = &result.rows[2];
    assert_eq!(row["input"], 1025);
    assert_eq!(row["stage_rows"], 1024);
    assert_eq!(row["tail_rows"], 1);
    assert_eq!(row["blocks"], 8);
    assert_eq!(row["span_us"], 130);
    assert_eq!(row["peak_stages"], 3);
    assert_eq!(row["estimated_window3_us"], 130);
    assert_eq!(row["estimated_window4_us"], 110);
    assert_eq!(row["ttft_s"], 1.0);
    assert_eq!(result.rows[5]["blocks"], 15);
    assert_eq!(result.rows[5]["tail_rows"], 0);
    assert!(parse(&log.replace("context_capacity=2048\n", "")).is_err());
    assert!(parse(&log.replace("context_capacity=2048", "context_capacity=1024")).is_err());
    assert!(parse(&log.replacen("rows=1025", "rows=1152", 1)).is_err());
    assert!(parse(&log.replace("rows=1025", "rows=897")).is_err());
  }

  #[test]
  fn fourth_slot_needs_an_explicit_limit() {
    let open = records_with_window([512, 128], 4).replacen(
      "prepare_s=2\n",
      "prepare_s=2\ncontext_capacity=2048\n",
      1,
    );
    assert!(parse(&open).is_err());
    let four = open.replacen("capacity=2048", "capacity=2048\nprefill_window=4", 1);
    let row = &parse(&four).unwrap().rows[2];
    assert_eq!(row["span_us"], 70);
    assert_eq!(row["peak_stages"], 4);
    assert!(parse(&four.replace("window=4", "window=5")).is_err());
  }

  #[test]
  fn long_context_still_limits_input_and_output() {
    for rows in [1, 1026, 2048, 2049] {
      // At 2048 rows the fixture's second generated token cannot fit.
      assert!(parse(&long_batch(rows)).is_err(), "rows={rows}");
    }
    assert!(parse(&records([129, 128])).is_err());
    let full = long_batch(2048)
      .replace(
        "output_tokens=2 ttft_s=1 wall_s=2",
        "output_tokens=1 ttft_s=1 wall_s=1",
      )
      .replace(
        "post_first_tok_s=1\nstop_reason=eos",
        "stop_reason=capacity",
      )
      .replace("ids 100 106\nsecond_token_wait_s=0.99", "ids 100");
    let first = full.split("request=2 ").next().unwrap();
    assert_eq!(parse(first).unwrap().rows[0]["blocks"], 16);
  }

  #[test]
  fn reject_audits_mixed_incomplete_and_impossible_records() {
    let log = batch();
    for (from, to) in [
      ("prepare_s=2", "backend=llm-session\nprepare_s=2"),
      ("ids 100 106\n", ""),
      ("second_token_wait_s=0.99", "second_token_wait_s=NaN"),
      ("(10, 20)", "(9, 20)"),
      ("prefill_block=2", "prefill_block=1"),
    ] {
      assert!(parse(&log.replacen(from, to, 1)).is_err(), "{from}");
    }
    assert!(parse(log.split("request=2 schedule=pipeline").next().unwrap()).is_err());
    let audit = "prepare_s=2\nrequest=1 schedule=relay rows=128\nirregular_rows=0\n";
    assert!(parse(audit).is_err());
  }
}
