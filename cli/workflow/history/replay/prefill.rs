//! Local Prefill diagnostics. Audit runs and shape warmups are never timing samples.
use super::{error, finite, identifier, json, read, Path, Query, Value};
use std::collections::BTreeMap;

pub(super) fn parse(dir: &Path, key: &str, text: &str) -> Option<Query<Vec<Value>>> {
  let mut lines = text
    .lines()
    .skip_while(|s| s.starts_with("skipped_m128_graphs=") || s.starts_with("stage_card="));
  let first = lines.next()?;
  if first.starts_with("part=") && first.contains(" load_us=") {
    return Some(shapes(key, text));
  }
  if first.starts_with("layers=") && first.contains(" prepare_s=") {
    if text
      .lines()
      .any(|s| s.starts_with("repeat=1 output_tokens="))
    {
      return Some(generated(first, lines));
    }
    if text
      .lines()
      .any(|s| s.contains(" prefill_us=") || s.contains(" history_bytes="))
    {
      return Some(stages(dir, key, first, lines));
    }
  }
  None
}

pub(super) fn fields<'a, const N: usize>(line: &'a str, names: [&str; N]) -> Query<[&'a str; N]> {
  let mut words = line.split_whitespace();
  let mut result = [""; N];
  for (value, key) in result.iter_mut().zip(names) {
    *value = words
      .next()
      .and_then(|s| s.split_once('='))
      .filter(|(name, v)| *name == key && !v.is_empty())
      .map(|(_, v)| v)
      .ok_or_else(|| format!("Expected {key} in replay"))?;
  }
  if words.next().is_some() {
    return Err("Unexpected replay fields".into());
  }
  Ok(result)
}

pub(super) fn number(s: &str) -> Query<u64> {
  s.parse::<u64>().map_err(error)
}

fn mean(values: &[u64]) -> f64 {
  values.iter().map(|&n| n as f64).sum::<f64>() / values.len() as f64
}

fn trace_line(line: &str) -> bool {
  [
    "stage_layer=",
    "worker_layer=",
    "history_stage",
    "dispatch_layer=",
  ]
  .iter()
  .any(|prefix| line.starts_with(prefix))
}

fn dispatch(line: &str, depth: u64, rows: u64) -> Query<Value> {
  let keys = [
    "dispatch_layer",
    "position",
    "ready_us",
    "queued_us",
    "first_us",
    "last_us",
    "mixed_us",
    "submit_us",
    "finish_us",
  ];
  let values = fields(line, keys)?
    .into_iter()
    .map(number)
    .collect::<Query<Vec<_>>>()?;
  if values[0] >= depth || values[1] >= rows || !values[2..].is_sorted() {
    return Err("Invalid layer, block or timestamp order in CPU dispatch".into());
  }
  Ok(
    keys
      .into_iter()
      .zip(values.into_iter().map(Value::from))
      .collect(),
  )
}

// A paired generation has no forced append row. IDs can validate the schedules
// against each other, but cannot establish agreement with an external baseline.
fn generated<'a>(header: &str, lines: impl Iterator<Item = &'a str>) -> Query<Vec<Value>> {
  let [depth, setup] = fields(header, ["layers", "prepare_s"])?;
  let setup = finite(setup)?;
  if number(depth)? != 32 || setup < 0. {
    return Err("Invalid generation deployment".into());
  }
  let mut out = vec![];
  let mut current = 0;
  let mut input = 0;
  let mut reference = vec![];
  let mut seen = std::collections::BTreeSet::new();
  let mut lines = lines.peekable();
  while let Some(line) = lines.next() {
    let [id, arm, n] = fields(line, ["request", "schedule", "rows"])?;
    identifier(arm)?;
    let (index, n) = (number(id)?, number(n)?);
    if index == current + 1 {
      reference.clear();
      current = index;
      input = n;
    }
    if index == 0 || current != index || n == 0 || input != n || !seen.insert((index, arm)) {
      return Err("Invalid paired generation request".into());
    }
    let mut traced = false;
    let mut dispatches = Vec::new();
    while let Some(line) = lines.next_if(|s| trace_line(s)) {
      if line.starts_with("dispatch_layer=") {
        dispatches.push(dispatch(line, 32, n)?);
      }
      traced = true;
    }
    let mut next = || lines.next().ok_or("Incomplete paired generation");
    let reset = finite(fields(next()?, ["reset_and_validate_s"])?[0])?;
    if reset < 0. || next()? != "kv_sync=ranged" {
      return Err("Missing reset or KV synchronization".into());
    }
    let [repeat, count, first, end, rate] = fields(
      next()?,
      [
        "repeat",
        "output_tokens",
        "ttft_s",
        "wall_s",
        "output_tok_s",
      ],
    )?;
    let (count, ttft, wall) = (number(count)?, finite(first)?, finite(end)?);
    if repeat != "1" || count == 0 || ttft <= 0. || wall < ttft || finite(rate)? <= 0. {
      return Err("Invalid generation timing".into());
    }
    let decode = if count > 1 {
      let measured = finite(fields(next()?, ["post_first_tok_s"])?[0])?;
      if measured <= 0. || wall == ttft {
        return Err("Invalid Decode timing".into());
      }
      Some(measured)
    } else {
      None
    };
    let [stop] = fields(next()?, ["stop_reason"])?;
    let ids = next()?
      .strip_prefix("ids ")
      .ok_or("Missing output IDs")?
      .split_whitespace()
      .map(number)
      .collect::<Query<Vec<_>>>()?;
    if ids.len() as u64 != count || !matches!(stop, "eos" | "capacity" | "max_new_tokens") {
      return Err("Invalid generation output".into());
    }
    let second = if count > 1 {
      let wait = finite(fields(next()?, ["second_token_wait_s"])?[0])?;
      if wait < 0. || wait > wall - ttft + 2e-6 {
        return Err("Invalid second token delay".into());
      }
      Some(wait)
    } else {
      None
    };
    // In a dispatch comparison each width has its own unpooled reference.
    if arm == "m128-prefix" && seen.contains(&(index, "m64-shared")) {
      reference.clear();
    }
    let equal = if reference.is_empty() {
      reference.clone_from(&ids);
      None
    } else {
      let equal = ids == reference;
      if fields(next()?, ["ids_equal"])?[0] != equal.to_string() {
        return Err("Reported ID comparison disagrees with output".into());
      }
      Some(equal)
    };
    out.push(
      json!({"scope":"paired generation","arm":arm,"index":index,"depth":32,
      "input":input,"output":count,"ids":ids,"identical":equal,"stop_reason":stop,
      "setup_s":setup,"reset_and_validate_s":reset,"ttft_s":ttft,"wall_s":wall,
      "post_first_tok_s":decode,"second_token_wait_s":second,"traced":traced,
      "dispatches":dispatches}),
    );
  }
  Ok(out)
}

#[derive(Default)]
struct Audit {
  input: u64,
  snapshots: Vec<Value>,
  selections: Vec<Value>,
  graphs: Vec<Value>,
  audit_s: Option<f64>,
  samples: Vec<u64>,
  first: Option<u64>,
  dispatches: Vec<Value>,
  trace_us: Option<u64>,
}

// Compare only the candidate named in the report. A reference is not its own validation.
fn compare(
  dir: &Path,
  job: &str,
  index: u64,
  arm: &str,
  reference: &str,
  row: &mut Value,
) -> Query<()> {
  let primary = format!("{index}-{reference}");
  let candidate = format!("{index}-{arm}");
  let file = |r: &str| format!("{job}-report-{r}/comparison.json");
  // The controller writes each pair separately to avoid overwriting an earlier comparison.
  let alias = match arm {
    "fit64-prefix" => Some("fixed16"),
    "m128-prefix" => Some("fixed128"),
    "m64-prefix" => Some("static"),
    _ => None,
  }
  .map(|suffix| format!("{index}-{suffix}"));
  let (reference, candidate) = if let Some(name) = alias
    .iter()
    .chain(std::iter::once(&primary))
    .find(|name| dir.join(file(name)).is_file())
  {
    (name.as_str(), candidate.as_str())
  } else if index == 1 && dir.join(file("loaded")).is_file() {
    ("loaded", arm)
  } else {
    return Ok(());
  };
  if reference == candidate {
    row["numerics"] = json!("reference");
    return Ok(());
  }
  let records: Vec<Value> = serde_json::from_str(&read(dir, &file(reference))?).map_err(error)?;
  let pairs: Vec<_> = records
    .iter()
    .filter(|r| r["candidate"] == candidate)
    .collect();
  if pairs.is_empty() {
    return Ok(());
  }
  if pairs.iter().any(|r| {
    r["tag"] != job
      || r["reference"] != reference
      || r["elements"].as_u64().unwrap_or_default() == 0
      || !r["passed"].is_boolean()
      || !r["identical"].is_boolean()
      || !r["max_abs_error"].as_f64().is_some_and(|n| n >= 0.)
  }) {
    return Err(format!("Invalid comparison for {job}/{candidate}"));
  }
  row["ref"] = json!(reference);
  row["max_abs"] = json!(pairs
    .iter()
    .filter_map(|v| v["max_abs_error"].as_f64())
    .reduce(f64::max));
  row["pairs"] = json!(pairs.len());
  row["fail"] = json!(pairs.iter().filter(|v| v["passed"] == false).count());
  row["identical"] = json!(pairs.iter().all(|v| v["identical"] == true));
  row["numerics"] = json!(if row["fail"] != 0 {
    row["invalid"] = json!("Tensor comparison outside tolerance");
    "out-of-tolerance"
  } else if row["identical"] == true {
    "identical"
  } else {
    "within-tolerance"
  });
  Ok(())
}

fn stages<'a>(
  dir: &Path,
  job: &str,
  header: &str,
  lines: impl Iterator<Item = &'a str>,
) -> Query<Vec<Value>> {
  let [depth, setup] = fields(header, ["layers", "prepare_s"])?;
  let (depth, setup) = (number(depth)?, finite(setup)?);
  let mut audits = BTreeMap::new();
  let mut references = BTreeMap::new();
  let mut index = 0;
  let mut active = None;
  let mut last_arm = None;
  let mut tracing = false;
  for line in lines {
    if active.is_none() && (trace_line(line) || line.contains(" traced_prefill_us=")) {
      let arm = last_arm.ok_or("Trace outside Prefill replay")?;
      let a: &mut Audit = audits.get_mut(&(index, arm)).ok_or("Missing replay")?;
      if a.samples.len() != 1 || a.trace_us.is_some() {
        return Err("Expected one trace between ordinary Prefill samples".into());
      }
      if trace_line(line) {
        tracing = true;
        if line.starts_with("dispatch_layer=") {
          a.dispatches.push(dispatch(line, depth, a.input)?);
        }
      } else {
        let [input, schedule, us] = fields(line, ["prompt", "schedule", "traced_prefill_us"])?;
        if !tracing || arm != schedule || number(input)? != a.input || number(us)? == 0 {
          return Err("Invalid traced Prefill duration".into());
        }
        a.trace_us = Some(number(us)?);
        tracing = false;
      }
    } else if tracing {
      return Err("Incomplete CPU dispatch trace".into());
    } else if line.starts_with("request=") && active.is_none() {
      let [id, arm, rows] = fields(line, ["request", "schedule", "rows"])?;
      identifier(arm)?;
      let id = number(id)?;
      let rows = number(rows)?;
      if id == 0 || id < index || id > index + 1 || rows < 2 || depth == 0 || setup < 0. {
        return Err("Invalid Prefill request or setup".into());
      }
      index = id;
      let (_, len) = references.entry(id).or_insert((arm, rows));
      if *len != rows || audits.contains_key(&(index, arm)) {
        return Err("Duplicate schedule or inconsistent request size".into());
      }
      audits.insert(
        (index, arm),
        Audit {
          input: rows - 1,
          ..Default::default()
        },
      );
      active = Some(arm);
      last_arm = Some(arm);
    } else if let Some(arm) = active {
      let audit = audits
        .get_mut(&(index, arm))
        .ok_or("Missing Prefill snapshot")?;
      if line.starts_with("audit_s=") {
        let elapsed = finite(fields(line, ["audit_s"])?[0])?;
        if elapsed < 0. {
          return Err("Negative audit time".into());
        }
        audit.audit_s = Some(elapsed);
        active = None;
      } else if line.starts_with("shape_layer=") {
        let [layer, part, pos, width, us] = fields(
          line,
          ["shape_layer", "part", "position", "width", "select_us"],
        )?;
        identifier(part)?;
        if number(layer)? >= depth || number(width)? == 0 {
          return Err("Invalid shape layer or width".into());
        }
        audit
          .selections
          .push(json!({"layer":number(layer)?, "part":part,
          "position":number(pos)?, "width":number(width)?, "select_us":number(us)?}));
      } else if line.contains(" graph_us=") {
        let [layer, pos, width, us] = fields(line, ["layer", "position", "width", "graph_us"])?;
        if number(layer)? >= depth || number(width)? == 0 {
          return Err("Invalid graph layer or width".into());
        }
        audit
          .graphs
          .push(json!({"layer":number(layer)?, "position":number(pos)?,
          "width":number(width)?, "graph_us":number(us)?}));
      } else {
        let [layer, pos, width, bytes, us] = fields(
          line,
          ["layer", "position", "width", "history_bytes", "history_us"],
        )?;
        if number(layer)? >= depth || number(width)? == 0 {
          return Err("Invalid history layer or width".into());
        }
        audit
          .snapshots
          .push(json!({"layer":number(layer)?,"position":number(pos)?,
          "width":number(width)?,"history_bytes":number(bytes)?,"history_us":number(us)?}));
      }
    } else {
      let [input, arm, sample, us] = fields(line, ["prompt", "schedule", "sample", "prefill_us"])?;
      let a = audits
        .get_mut(&(index, arm))
        .ok_or("Missing Prefill audit")?;
      let sample = number(sample)?;
      let us = number(us)?;
      let first = *a.first.get_or_insert(sample);
      if first > 1
        || sample != first + a.samples.len() as u64
        || a.input != number(input)?
        || us == 0
      {
        return Err("Invalid Prefill sample".into());
      }
      a.samples.push(us);
    }
  }
  let mut out = vec![];
  let mut counts = BTreeMap::new();
  let notes = if dir.join("not-equal").is_file() {
    read(dir, "not-equal")?
  } else {
    String::new()
  };
  for ((index, arm), a) in audits {
    if tracing
      || a.samples.is_empty()
      || (a.trace_us.is_some() && a.samples.len() != 2)
      || a.audit_s.is_none()
      || *counts.entry(index).or_insert(a.samples.len()) != a.samples.len()
    {
      return Err("Incomplete Prefill replay".into());
    }
    let sum = |events: &[Value], k: &str| -> Query<Option<u64>> {
      if events.is_empty() {
        return Ok(None);
      }
      events
        .iter()
        .try_fold(0u64, |s, r| s.checked_add(r[k].as_u64()?))
        .map(Some)
        .ok_or_else(|| format!("Overflow in {k}"))
    };
    let mut row = json!({"scope":"prefill replay","index":index,"arm":arm,"depth":depth,
      "setup_s":setup,"input":a.input,"audit_s":a.audit_s,"repeat":a.samples.len(),
      "prefill_s":mean(&a.samples)/1e6,"samples_us":a.samples,"sample_start":a.first,
      "traced_prefill_us":a.trace_us,"dispatches":a.dispatches,
      "history_bytes":sum(&a.snapshots,"history_bytes")?,
      "history_us":sum(&a.snapshots,"history_us")?,
      "select_us":sum(&a.selections,"select_us")?,"selections":a.selections,
      "graph_us":sum(&a.graphs,"graph_us")?,"graphs":a.graphs,
      "history":a.snapshots,"numerics":"unknown"});
    compare(dir, job, index, arm, references[&index].0, &mut row)?;
    // A controller can require bitwise equality even when the tensor tolerance passed.
    // Its marker names the entire comparison, never an individual candidate.
    if let Some(reference) = row["ref"].as_str() {
      let marker = format!("accuracy: {job} {} {reference}", a.input);
      if notes.lines().any(|line| line.trim() == marker) {
        row["comparison_flagged"] = json!(true);
      }
    }
    out.push(row);
  }
  Ok(out)
}

// Each width selection emits the same switch time on passes 0, 1 and 2.
// Keep one row per selection, charging a load only on its first selection.
fn shapes(job: &str, text: &str) -> Query<Vec<Value>> {
  let mut lines = text.lines().peekable();
  let mut out = vec![];
  let mut closed = false;
  while let Some(line) = lines.next() {
    if let Some(name) = line.strip_prefix("closed=") {
      closed = name == job && lines.next().is_none();
      break;
    }
    let [part, m, bytes, load] = fields(line, ["part", "m", "bytes", "load_us"])?;
    let dynamic = number(m)? == 0;
    if part != job || !lines.peek().is_some_and(|s| s.starts_with("m=")) {
      return Err("Invalid module or missing shape passes".into());
    }
    let mut first = true;
    while lines.peek().is_some_and(|s| s.starts_with("m=")) {
      let mut event = None;
      let mut graph = [0; 3];
      let mut wall = [0; 3];
      let mut checks = vec![];
      let mut failed = 0;
      for pass in 0..3 {
        let [model, n, p, switch, us, run, finite, stable, reference, exact] = fields(
          lines.next().ok_or("Missing shape pass")?,
          [
            "m",
            "n",
            "pass",
            "switch_us",
            "us",
            "graph_us",
            "finite",
            "stable",
            "reference",
            "exact",
          ],
        )?;
        let selection = (number(n)?, number(switch)?);
        graph[pass] = number(run)?;
        wall[pass] = number(us)?;
        if model != m
          || (!dynamic && n != m)
          || selection.0 == 0
          || number(p)? != pass as u64
          || *event.get_or_insert(selection) != selection
          || graph[pass] > wall[pass]
        {
          return Err("Inconsistent shape selection".into());
        }
        let [finite, stable, reference, exact] =
          [finite, stable, reference, exact].map(str::parse::<bool>);
        let vals = json!({"finite":finite.map_err(error)?,"stable":stable.map_err(error)?,
          "reference":reference.map_err(error)?,"exact":exact.map_err(error)?});
        if vals.as_object().unwrap().values().any(|b| b == false) {
          failed += 1;
        }
        checks.push(vals);
      }
      let (width, switch) = event.unwrap();
      let mut row = json!({"scope":"shape replay","index":out.len()+1,"input":width,
        "width":width,"mode":if dynamic {"dynamic"} else {"static"},
        "switch_us":dynamic.then_some(switch),"repeat":2,"warmup_us":wall[0],
        "warmup_graph_us":graph[0],"graph_us":mean(&graph[1..]),"wall_us":mean(&wall[1..]),
        "samples_us":wall[1..],"graph_samples_us":graph[1..],"checks":checks,"fail":failed,
        "numerics":if failed==0 {"identical"} else {"mismatch"}});
      if first {
        row["bytes"] = json!(number(bytes)?);
        row["load_us"] = json!(number(load)?);
        first = false;
      }
      if failed > 0 {
        row["invalid"] = json!("Shape replay check failed");
      }
      out.push(row);
    }
  }
  if !closed || out.is_empty() {
    return Err("Incomplete shape replay".into());
  }
  Ok(out)
}

#[cfg(test)]
mod tests {
  use super::*;
  #[test]
  fn prefill_replay_separates_dispatch_trace_from_samples() {
    let sample = "layers=4 prepare_s=1\nrequest=1 schedule=m64-shared rows=82\naudit_s=1\n\
      prompt=81 schedule=m64-shared sample=1 prefill_us=1000\n\
      dispatch_layer=2 position=0 ready_us=2 queued_us=3 first_us=4 last_us=5 mixed_us=6 \
      submit_us=7 finish_us=10\nprompt=81 schedule=m64-shared traced_prefill_us=9000\n\
      prompt=81 schedule=m64-shared sample=2 prefill_us=3000\n";
    let parse = |s: &str| super::parse(Path::new("."), "job", s).unwrap();
    let result = parse(sample).unwrap();
    assert_eq!(result[0]["prefill_s"], 0.002);
    assert_eq!(result[0]["traced_prefill_us"], 9000);
    assert_eq!(result[0]["dispatches"][0]["first_us"], 4);
    assert!(parse(&sample.replace("last_us=5", "last_us=8")).is_err());
    assert!(parse(&sample.replace("traced_prefill_us", "prefill_us")).is_err());
  }
  #[test]
  fn prefill_replay_retains_repeated_lengths_and_separates_audit() {
    let a = "request=1 schedule=test rows=82\n\
      shape_layer=0 part=projection position=0 width=64 select_us=1\n\
      layer=3 position=0 width=64 graph_us=1234\n\
      layer=3 position=64 width=32 history_bytes=8192 history_us=102\n\
      audit_s=0.12\nprompt=81 schedule=test sample=0 prefill_us=2000\n";
    let text = format!(
      "stage_card=0 shapes=3 free_bytes=[3, 5]\nlayers=4 prepare_s=3\n{a}{}",
      a.replace("request=1", "request=2")
    );
    let parse = |s: &str| super::parse(Path::new("."), "job", s).unwrap();
    let rows = parse(&text).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["history_bytes"], 8192);
    assert_eq!(rows[0]["select_us"], 1);
    assert_eq!(rows[0]["graph_us"], 1234);
    assert_eq!(rows[0]["selections"][0]["part"], "projection");
    assert!(parse(&text.replace("shape_layer=0", "shape_layer=4")).is_err());
    assert_eq!(rows[1]["index"], 2);
    assert_eq!(rows[1]["prefill_s"], 0.002);
    assert!(parse(&text.replace("prompt=81", "prompt=82")).is_err());
    assert!(parse(&format!("{text}request=3 schedule=test rows=82")).is_err());
  }

  #[test]
  fn prefill_replay_reads_paired_generation_with_placement_header() {
    let body = "reset_and_validate_s=0.1\nkv_sync=ranged\n\
      repeat=1 output_tokens=2 ttft_s=1 wall_s=2 output_tok_s=1\n\
      post_first_tok_s=1\nstop_reason=eos\nids 4 248046\nsecond_token_wait_s=1\n";
    let text = format!(
      "stage_card=0 shapes=3 free_bytes=[1, 2]\nlayers=32 prepare_s=1\n\
      request=1 schedule=m64-prefix rows=81\n{body}\
      request=1 schedule=fit32-prefix rows=81\n{body}ids_equal=true\n"
    );
    let parse = |s: &str| super::parse(Path::new("."), "job", s).unwrap();
    let rows = parse(&text).unwrap();
    assert_eq!(rows[0]["input"], 81);
    assert_eq!(rows[1]["identical"], true);
    assert!(parse(&text.replace("ids_equal=true", "ids_equal=false")).is_err());
  }

  #[test]
  fn prefill_replay_counts_one_switch_and_one_load() {
    let mut s = "part=ffn m=0 bytes=1024 load_us=450\n".to_string();
    for n in [64, 16] {
      for p in 0..3 {
        s.push_str(&format!(
          "m=0 n={n} pass={p} switch_us=45 us={} graph_us=9 \
           finite=true stable=true reference=true exact=true\n",
          [60, 11, 15][p]
        ));
      }
    }
    assert!(shapes("ffn", &s).is_err());
    s.push_str("closed=ffn\n");
    let rows = shapes("ffn", &s).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["switch_us"], 45);
    assert_eq!(rows[0]["wall_us"], 13.);
    assert_eq!(rows[0]["warmup_us"], 60);
    assert!(rows[1]["load_us"].is_null());
    assert!(shapes("ffn", &s.replace("pass=2", "pass=1")).is_err());
    let bad = shapes("ffn", &s.replacen("exact=true", "exact=false", 1)).unwrap();
    assert_eq!(bad[0]["fail"], 1);
  }
}
