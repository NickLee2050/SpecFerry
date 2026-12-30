//! Read small, explicitly recognized evidence files. Never infer device release from a build.
mod compilation;
pub(super) use compilation::{compilation, remote_compilation};
mod moe_stages;
pub(crate) mod origin;
mod paired;
pub(super) use paired::compare_queues;
mod replay;
pub(super) mod stage_trace;
mod supervised;
pub(super) mod timeline;
mod turnaround;
use super::{error, identifier};
use crate::common::{child, Query, Report};
use crate::experiments::{provenance, record, timing};
use serde_json::{json, Value};
use std::{fs, path::Path};
pub(super) use supervised::supervised;

// Only the RK1828 adapters produce these supervised/replay logs and raw stage traces.
pub(super) const TRACE_TARGET: &str = "rk1828";

pub(super) fn identify_trace(report: &mut Report) {
  for row in &mut report.rows {
    if row["target"].is_null() {
      row["target"] = json!(TRACE_TARGET);
    }
  }
}

fn files(dir: &Path) -> Query<Vec<String>> {
  let mut names = vec![];
  for f in fs::read_dir(dir).map_err(error)? {
    let f = f.map_err(error)?;
    if f.file_type().map_err(error)?.is_file() {
      names.push(f.file_name().to_string_lossy().into_owned())
    }
  }
  names.sort();
  Ok(names)
}
pub(crate) fn read(dir: &Path, file: &str) -> Query<String> {
  let path = child(dir, file)?;
  if fs::metadata(&path).map_err(error)?.len() > 1024 * 1024 {
    return Err(format!("Oversized evidence: {file}"));
  }
  fs::read_to_string(path).map_err(error)
}
pub(crate) fn job_log(root: &Path, key: &str) -> Query<std::path::PathBuf> {
  let file = format!("qualify/results/{key}/stdout.log");
  if root.join(&file).is_file() {
    child(root, &file)
  } else {
    child(root, &format!("evidence/{key}.log"))
  }
}

pub fn jobs(root: &Path, name: Option<&str>, log: Option<&crate::logs::Logs>) -> Query<Report> {
  if let Some(key) = name {
    identifier(key)?;
  }
  let dir = root.join("evidence");
  if root.join("control/jobs").is_file() || !dir.join("plan").is_file() {
    if let Some(log) = log {
      return log.read(root);
    }
    let mut r = crate::status::status(root)?;
    if let Some(k) = name {
      r.rows.retain(|row| row["record"] == k)
    }
    return Ok(r);
  }
  let results = root.join("qualify/results");
  if let Some(log) = log {
    let key = name.ok_or("Missing name")?;
    return log.read(&job_log(root, key)?);
  }
  let mut report = Report::new(&[
    "job",
    "compile",
    "ready",
    "measurement",
    "failure",
    "reason",
    "release",
  ]);
  let names = files(&dir)?;
  let mut keys = std::collections::BTreeSet::new();
  for line in read(&dir, "plan")?.lines() {
    identifier(line)?;
    keys.insert(line.to_string());
  }
  for file in &names {
    if let Some((key, "compiled" | "ready" | "failed" | "metrics")) = file.rsplit_once('.') {
      identifier(key)?;
      keys.insert(key.into());
    }
  }
  if results.try_exists().map_err(error)? {
    let results = results.canonicalize().map_err(error)?;
    if !results.starts_with(root) {
      return Err("Unexpected results directory".into());
    }
    for entry in fs::read_dir(results).map_err(error)? {
      let entry = entry.map_err(error)?;
      if entry.file_type().map_err(error)?.is_dir() && entry.path().join("status").is_file() {
        let key = entry
          .file_name()
          .into_string()
          .map_err(|_| "Invalid case name")?;
        identifier(&key)?;
        keys.insert(key);
      }
    }
  }
  for key in keys {
    if name.is_some_and(|k| k != key) {
      continue;
    }
    let seen = |suffix: &str| names.contains(&format!("{key}.{suffix}"));
    let evidence = |flag: bool| if flag { "recorded" } else { "unknown" };
    let case = results.join(&key);
    let failed = seen("failed") || case.join("halt").is_file();
    let reason = if failed && case.join("stdout.log").is_file() {
      let log = read(root, &format!("qualify/results/{key}/stdout.log"))?;
      log
        .lines()
        .rev()
        .find(|s| !s.is_empty())
        .map(|s| s.chars().take(240).collect::<String>())
    } else {
      None
    };
    report
      .rows
      .push(json!({"job":key,"compile":evidence(seen("compiled")),
      "ready":evidence(seen("ready")),
      "measurement":evidence(seen("metrics") || seen("operator.jsonl") || seen("experiment.json") ||
        seen("generation.json") || seen("generation.jsonl")),
      "failure":failed,"reason":reason,"release":evidence(case.join("release").is_file())}));
  }
  report.summary = json!({"source":dir,
    "halt":root.join("control/halt").try_exists().map_err(error)?,
    "partial":dir.join("partial").is_file(),"verified_deployment":false});
  Ok(report)
}

fn finite(v: &str) -> Query<f64> {
  v.parse::<f64>()
    .ok()
    .filter(|v| v.is_finite())
    .ok_or_else(|| format!("Invalid metric {v}"))
}

pub fn accuracy(dir: &Path) -> Query<Report> {
  let mut report = Report::new(&["pair", "start", "end", "relative_l2", "cosine", "max_abs"]);
  for line in read(dir, "accuracy")?.lines() {
    let cols = line.split_whitespace().collect::<Vec<_>>();
    let [pair, start, end, rel, cos, max] = cols.as_slice() else {
      return Err("Unknown accuracy layout".into());
    };
    report.rows.push(
      json!({"pair":pair,"start":start.parse::<usize>().map_err(error)?,
      "end":end.parse::<usize>().map_err(error)?,"relative_l2":finite(rel)?,
      "cosine":finite(cos)?,"max_abs":finite(max)?}),
    );
  }
  report.summary = json!({"scope":"recorded pairs","reference":"second","accepted":null});
  Ok(report)
}

pub fn has_generation(dir: &Path) -> Query<bool> {
  Ok(
    files(dir)?
      .iter()
      .any(|s| s.ends_with(".generation.json") || s.ends_with(".generation.jsonl")),
  )
}

// Portable records supplement, but never override, reviewed timings or comparisons.
fn append_experiments(dir: &Path, run: &mut Report) -> Query<()> {
  if !dir.join("plan").is_file() {
    return Ok(());
  }
  let plan = read(dir, "plan")?;
  let mut has_answers = false;
  for name in plan.lines() {
    identifier(name)?;
    has_answers |= dir.join(name).join("answers.jsonl").is_file();
    if !dir.join(format!("{name}{}", record::SUFFIX)).is_file() {
      continue;
    }
    match record::Experiment::load(dir, name) {
      Ok(sample) => run.rows.push(sample.row()),
      Err(e) => run.warnings.push(format!("{name}: {e}")),
    }
  }
  if has_answers && dir.ends_with("evidence") {
    append_dialogues(dir, run)?;
  }
  Ok(())
}

// Reuse the observer's comparison and release checks. Frozen references are not extra runs.
fn append_dialogues(dir: &Path, run: &mut Report) -> Query<()> {
  let root = dir.parent().ok_or("Missing controller directory")?;
  let observed = crate::scheduler::observed_run(root, "history")?;
  for job in observed.rows {
    if job["measurement"] != "comparison.json" || job["state"] != "done" {
      continue;
    }
    let name = job["job"].as_str().ok_or("Missing dialogue job")?;
    if run
      .rows
      .iter()
      .any(|v| v["job"] == name && v["scope"] != "unparsed")
    {
      continue;
    }
    let file = format!("{name}/answers.jsonl");
    let info = origin::metadata(dir, name, &file)?;
    let mut turns = Vec::new();
    for line in read(dir, &file)?.lines() {
      let a: Value = serde_json::from_str(line).map_err(error)?;
      let n = a["ids"].as_array().ok_or("Missing dialogue output")?.len();
      let first = a["ttft_s"].as_f64().ok_or("Missing dialogue TTFT")?;
      let wall = a["wall_s"].as_f64().ok_or("Missing dialogue time")?;
      let mut row = json!({"job":name, "scope":"dialogue", "index":a["slot"],
        "conversation":a["task"],"turn":a["turn"],"workload":a["tag"],
        "input":a["input_ids"].as_array().map(Vec::len), "cap":a["cap"],"output":n,
        "ttft_s":first, "wall_s":wall, "status":"diagnostic","stop":a["stop"],
        "reused_tokens":a["reused_tokens"],"new_prefill_tokens":a["new_prefill_tokens"],
        "post_first_tok_s":specferry_inference::metrics::decode_rate(n,first,wall)});
      origin::apply(&mut row, &info, &a);
      turns.push(row);
    }
    if !turns.is_empty() {
      run
        .rows
        .retain(|r| r["job"] != name || r["scope"] != "unparsed");
      run
        .warnings
        .retain(|s| s != &format!("Unparsed evidence: {name}.metrics"));
      run.rows.extend(turns);
      run.extend_columns(&[
        "workload",
        "index",
        "input",
        "cap",
        "output",
        "ttft_s",
        "post_first_tok_s",
        "wall_s",
        "use",
      ]);
    }
  }
  Ok(())
}

/// Two queue names may observe the same controller and therefore the same
/// attempt. The scheduler has already canonicalized each run directory.
pub fn observations(paths: &[std::path::PathBuf], queues: &[String], view: &str) -> Query<Report> {
  let mut seen = std::collections::BTreeSet::new();
  let mut runs = Vec::new();
  let mut incomplete = false;
  for (index, path) in paths.iter().enumerate() {
    let path = if path.join("supervised/control/jobs").is_file() {
      path.join("supervised")
    } else {
      path.clone()
    };
    if !seen.insert(path.clone()) {
      continue;
    }
    let dir = if path.join("evidence").is_dir() {
      path.join("evidence")
    } else {
      path.to_owned()
    };
    let scheduled = path.join("control/jobs").is_file()
      && (path.join("control/profile").is_file() || dir.join("comparison.json").is_file());
    let generated = !scheduled && has_generation(&dir)?;
    let mut run = if scheduled {
      supervised::load(&path, false, view == "compare")?
    } else if generated {
      generation(&dir, false)?
    } else {
      performance(&dir)?
    };
    if generated && view == "breakdown" {
      let mut traces = performance(&dir)?;
      traces.rows.extend(run.rows);
      traces.warnings.extend(run.warnings);
      traces.errors.extend(run.errors);
      run = traces;
    }
    if matches!(view, "summary" | "breakdown") {
      append_experiments(&dir, &mut run)?;
    }
    if view == "compare" {
      incomplete |= run.summary["drained"] != true
        || path.join("qualify/halt").try_exists().map_err(error)?
        || run
          .warnings
          .iter()
          .any(|w| w.starts_with("No accepted data:"));
    }
    if run.rows.is_empty() && run.errors.is_empty() {
      run
        .warnings
        .push(format!("No recorded measurements in {}", dir.display()));
    }
    for row in &mut run.rows {
      row["queue"] = json!(queues.get(index));
    }
    runs.push(run);
  }
  let mut report = if runs.len() == 1 {
    runs.pop().unwrap()
  } else {
    let mut merged = replay::table();
    for run in runs {
      merged.rows.extend(run.rows);
      merged.warnings.extend(run.warnings);
      merged.errors.extend(run.errors);
    }
    merged.summary = json!({"source_type":"observed","scope":"recorded evidence"});
    merged
  };
  if report.rows.iter().any(|r| r["source_type"] == "experiment") {
    record::columns(&mut report);
  }
  if report.rows.iter().any(|r| r["scope"] == "dialogue") {
    report.extend_columns(&["workload", "use"]);
  }
  report.omit_absent_columns();
  if view == "compare" {
    report.summary["incomplete_run"] = json!(incomplete);
  }
  report.summary["generation"] = json!(report.rows.iter().any(|v| {
    matches!(
      v["scope"].as_str(),
      Some("generation" | "paired generation")
    )
  }));
  if !queues.is_empty() {
    report.summary["queues"] = json!(queues);
    report.summary["runs"] = json!(seen.len());
    report.summary["duplicate_observations"] = json!(paths.len() - seen.len());
  }
  Ok(report)
}

pub fn recompute(root: &Path, key: &str, external: Option<&Path>) -> Query<Report> {
  identifier(key)?;
  let plan = read(root, "evidence/plan")?;
  if !plan.lines().any(|tag| tag == key) {
    return Err("Tag outside recorded plan".into());
  }
  let cases = read(root, "control/cases")?;
  let case = cases
    .lines()
    .find_map(|s| {
      let (tag, case) = s.split_once(' ')?;
      (tag == key).then_some(case)
    })
    .ok_or("Not a recorded expert case")?;
  let relative = format!("qualify/results/{key}");
  let dir = root.join(&relative);
  if read(root, &format!("{relative}/status"))?.trim() != "0"
    || dir.join("halt").exists()
    || ["pass", "release"]
      .iter()
      .any(|name| read(root, &format!("{relative}/{name}")).map_or(true, |v| v.trim().is_empty()))
  {
    return Err("Requires a successful, released replay".into());
  }
  let reference = if key.starts_with("shard-") {
    "shards"
  } else {
    "expert"
  };
  let reference = match external {
    Some(p) => p.to_owned(),
    None => child(root, &format!("scratch/{reference}/expected.f32"))
      .map_err(|e| format!("{e}. Specify the verified --reference FILE"))?,
  };
  let mut r = Report::new(&[
    "tag", "mode", "graph_us", "relay_us", "wall_us", "cosine", "rel_l2", "status",
  ]);
  r.rows = crate::bench::measure_expert(&dir, &reference, key, case).map_err(error)?;
  for row in &mut r.rows {
    for field in ["cosine", "rel_l2", "max_abs"] {
      row[field] = row["result"][field].clone();
    }
    if root.join(format!("evidence/{key}.failed")).exists() {
      row["status"] = json!("diagnostic");
    }
  }
  r.summary = json!({"scope":"operator replay","recomputed":true});
  Ok(r)
}

/// Parse one completed generation per line. Recompute rates from request wall clocks.
fn generation_batch(dir: &Path, key: &str, file: &str, report: &mut Report) -> Query<()> {
  identifier(key)?;
  let invalid = || format!("Invalid generation batch: {file}");
  let info = origin::metadata(dir, key, file)?;
  let recorded = info["release"] == "recorded";
  let failed = dir
    .join(format!("{key}.failed"))
    .try_exists()
    .map_err(error)?;
  let text = read(dir, file)?;
  if text.trim().is_empty() {
    return Err(invalid());
  }
  for (i, line) in text.lines().enumerate() {
    let raw: Value = serde_json::from_str(line).map_err(error)?;
    let mut row = raw.clone();
    let n = row["output"].as_u64().ok_or_else(invalid)?;
    let cap = row["cap"].as_u64().ok_or_else(invalid)?;
    let first = row["ttft_s"].as_f64().ok_or_else(invalid)?;
    let wall = row["wall_s"].as_f64().ok_or_else(invalid)?;
    let ids: Vec<u32> = serde_json::from_value(row["ids"].clone()).map_err(error)?;
    if row["tag"] != key
      || row["index"].as_u64() != Some(i as u64 + 1)
      || row["input"].as_u64().unwrap_or_default() == 0
      || n == 0
      || n > cap
      || n != ids.len() as u64
      || first <= 0.
      || wall < first
      || (n > 1 && first == wall)
      || !(row["stop"] == "eos" || (row["stop"] == "max_new_tokens" && n == cap))
    {
      return Err(invalid());
    }
    let diagnostic = failed || !matches!(row["invalid"].as_str(), Some(""));
    // Rebuild the public row so untrusted annotations cannot claim validation or speedups.
    let fields = row.as_object_mut().ok_or_else(invalid)?;
    fields.retain(|field, _| {
      matches!(
        field.as_str(),
        "index"
          | "input"
          | "cap"
          | "output"
          | "ids"
          | "stop"
          | "ttft_s"
          | "wall_s"
          | "setup_s"
          | "reset_s"
          | "first_decode_s"
          | "width"
          | "schedule"
          | "wide_blocks"
          | "m64_blocks"
          | "m128_blocks"
          | "wide_rows"
          | "single_rows"
          | "decode_rows"
          | "incremental_calls"
          | "callbacks"
          | "tail"
          | "conversation"
          | "turn"
          | "new_prefill_tokens"
          | "reused_tokens"
          | "second_token_wait_s"
          | "invalid"
      )
    });
    row["job"] = json!(key);
    row["scope"] = json!(provenance::scope(&raw, "generation"));
    row["output_tok_s"] = json!(n as f64 / wall);
    row["post_first_tok_s"] = json!(specferry_inference::metrics::decode_rate(
      ids.len(),
      first,
      wall
    ));
    row["status"] = json!(if !recorded {
      "unverified"
    } else if diagnostic {
      "diagnostic"
    } else {
      "measured"
    });
    origin::apply(&mut row, &info, &raw);
    report.rows.push(row);
  }
  Ok(())
}

pub fn generation(dir: &Path, output: bool) -> Query<Report> {
  let names = files(dir)?;
  let mut r = if output {
    Report::new(&[
      "job",
      "backend",
      "index",
      "input",
      "output",
      "stop",
      "matching",
      "first_mismatch_zero_based",
      "status",
      "ids",
    ])
  } else {
    Report::new(&[
      "queue",
      "job",
      "backend",
      "scope",
      "index",
      "input",
      "cap",
      "output",
      "ttft_s",
      "post_first_tok_s",
      "wall_s",
      "quality",
      "status",
      "release",
    ])
  };
  for file in names {
    if let Some(key) = file.strip_suffix(".generation.jsonl") {
      if let Err(e) = generation_batch(dir, key, &file, &mut r) {
        r.errors.push(format!("{file}: {e}"));
      }
      continue;
    }
    let Some(key) = file.strip_suffix(".generation.json") else {
      continue;
    };
    let row = read(dir, &file)
      .and_then(|s| serde_json::from_str(&s).map_err(error))
      .and_then(|v| single_generation(dir, key, &file, &v));
    match row {
      Ok(row) => r.rows.push(row),
      Err(e) => r.errors.push(format!("{file}: {e}")),
    }
  }
  if r.rows.is_empty() && r.errors.is_empty() {
    return Err("No generation record yet".into());
  }
  timing::load_setup(&mut r.rows, &mut r.warnings);
  r.summary = json!({"scope":"generation","source_type":"observed","generation":true});
  Ok(r)
}

pub(crate) fn single_generation(dir: &Path, key: &str, file: &str, v: &Value) -> Query<Value> {
  identifier(key)?;
  let invalid = || format!("Invalid generation evidence: {file}");
  let ids: Vec<u32> = serde_json::from_value(v["ids"].clone()).map_err(error)?;
  let n = ids.len();
  let time = |legacy: &str, seconds: &str| {
    let value = v
      .get(seconds)
      .unwrap_or(&v[legacy])
      .as_f64()
      .ok_or_else(invalid)?;
    if v.get(legacy).is_some_and(|old| old.as_f64() != Some(value)) {
      return Err(invalid());
    }
    Ok(value)
  };
  let first = time("ttft", "ttft_s")?;
  let wall = time("wall", "wall_s")?;
  let matching = v["matching"].as_u64().ok_or_else(invalid)?;
  let mismatch = v["first_mismatch_zero_based"]
    .as_i64()
    .ok_or_else(invalid)?;
  if let Some(reference) = v.get("expected") {
    let expected: Vec<u32> = serde_json::from_value(reference.clone()).map_err(error)?;
    let matches = ids.iter().zip(&expected).filter(|(a, b)| a == b).count();
    let first_diff = ids
      .iter()
      .zip(&expected)
      .position(|(a, b)| a != b)
      .or_else(|| (expected.len() != n).then_some(expected.len().min(n)));
    if matching != matches as u64 || mismatch != first_diff.map_or(-1, |i| i as i64) {
      return Err(invalid());
    }
  }
  if n == 0
    || v.get("tag").is_some_and(|tag| tag != key)
    || v
      .get("cap")
      .is_some_and(|cap| cap.as_u64().unwrap_or(0) < n as u64)
    || v["output"].as_u64() != Some(n as u64)
    || matching > n as u64
    || first <= 0.
    || wall < first
    || (n > 1 && first == wall)
    || v["input"].as_u64().unwrap_or(0) == 0
    || !(-1..=n as i64).contains(&mismatch)
  {
    return Err(invalid());
  }
  let info = origin::metadata(dir, key, file)?;
  let recorded = info["release"] == "recorded";
  let valid = recorded
    && mismatch == -1
    && matching == n as u64
    && !dir
      .join(format!("{key}.failed"))
      .try_exists()
      .map_err(error)?;
  let status = if !recorded {
    "unverified"
  } else if valid {
    "matched"
  } else {
    "diagnostic"
  };
  let numerics = match v.get("expected") {
    None => "unknown",
    Some(_) if mismatch < 0 => "ids-match",
    _ => "mismatch",
  };
  let mut row = json!({"job":key,"input":v["input"],"output":n,"ids":ids,
      "ttft_s":first,"wall_s":wall,"output_tok_s":n as f64/wall,
      "post_first_tok_s":specferry_inference::metrics::decode_rate(n,first,wall),
      "matching":matching,"first_mismatch_zero_based":(mismatch>=0).then_some(mismatch),
      "cap":v["cap"],"stop":v["stop"],"first_decode_s":v["first_decode_s"],
      "scope":provenance::scope(v,"generation"),"index":1,
      "setup_s":v["setup_s"], "reset_s":v["reset_s"],"status":status,
      "numerics":numerics});
  origin::apply(&mut row, &info, v);

  Ok(row)
}

/// Count recorded requests without treating repeated runs as different workloads.
/// A legacy generation file without an output cap leaves the cap unknown.
pub fn generation_coverage(rows: &[Value], input: Option<u64>, features: bool) -> Report {
  count_requests(rows, input, features)
}

fn count_requests(rows: &[Value], input: Option<u64>, features: bool) -> Report {
  let mut groups = std::collections::BTreeMap::new();
  for row in rows {
    let Some(length) = row["input"].as_u64() else {
      continue;
    };
    if input.is_some_and(|n| n != length) {
      continue;
    }
    let method = if features {
      row["schedule"].as_str()
    } else {
      None
    };
    let width = if features {
      row["width"].as_u64()
    } else {
      None
    };
    let Some(job) = row["job"].as_str() else {
      continue;
    };
    let key = (
      row["target"].as_str(),
      row["queue"].as_str(),
      row["backend"].as_str(),
      job,
      length,
      row["cap"].as_u64(),
      method,
      width,
    );
    groups.entry(key).or_insert_with(Vec::new).push(row);
  }
  let mut r = Report::new(if features {
    &[
      "queue",
      "backend",
      "job",
      "qualified",
      "input",
      "cap",
      "schedule",
      "width",
      "requests",
      "min_n",
      "max_n",
      "eos",
      "capped",
      "diagnostic",
      "unverified",
    ]
  } else {
    &[
      "queue",
      "backend",
      "job",
      "qualified",
      "input",
      "cap",
      "requests",
      "min_n",
      "max_n",
      "eos",
      "capped",
      "diagnostic",
      "unverified",
    ]
  });
  for ((target, queue, backend, job, length, cap, method, width), group) in groups {
    let sizes = group.iter().filter_map(|v| v["output"].as_u64());
    let count = |k: &str, v: &str| group.iter().filter(|t| t[k] == v).count();
    let mut entry = json!({
      "target":target,
      "queue":queue,"backend":backend,"job":job,"input":length,"cap":cap,"requests":group.len(),
      "qualified":group.iter().filter(|v| v["qualified"]==true).count(),
      "min_n":sizes.clone().min(),"max_n":sizes.max(),
      "eos":count("stop","eos"),"capped":count("stop","max_new_tokens"),
      "diagnostic":count("status","diagnostic"),"unverified":count("status","unverified")
    });
    if features {
      entry["schedule"] = json!(method);
      entry["width"] = json!(width);
    }
    r.rows.push(entry);
  }
  r.summary = json!({"scope":"observed requests","generation":true,"source_type":"observed",
    "qualified":r.rows.iter().filter_map(|v|v["qualified"].as_u64()).sum::<u64>()});
  r
}

pub fn performance(dir: &Path) -> Query<Report> {
  let names = files(dir)?;
  let mut r = replay::table();
  for file in names {
    if let Some(id) = file.strip_suffix(".operator.jsonl") {
      identifier(id)?;
      let info = origin::metadata(dir, id, &file)?;
      for line in read(dir, &file)?.lines() {
        let v: Value = serde_json::from_str(line).map_err(error)?;
        if v["tag"] != id || !v["mode"].is_string() {
          return Err(format!("Invalid operator record in {file}"));
        }
        let invalid = !v["invalid"].is_null() || dir.join(format!("{id}.failed")).exists();
        let mut row = json!({"job":id, "scope":"operator replay", "mode":v["mode"],
          "status":if invalid {"diagnostic"} else {"measured"},"source":file,
          "cosine":v["cosine"],"rel_l2":v["rel_l2"],"max_abs":v["max_abs"]});
        if v["invalid"].is_null() {
          for key in ["graph_us", "relay_us", "wall_us"] {
            let [median, min, max] = [0, 1, 2].map(|i| v[key][i].as_f64());
            if !matches!((median,min,max),(Some(m),Some(a),Some(b)) if a>=0. && a<=m && m<=b) {
              return Err(format!("Invalid {key} distribution in {file}"));
            }
            row[key] = v[key][0].clone();
            row[format!("{key}_range")] = json!([min, max]);
          }
        }
        origin::apply(&mut row, &info, &v);
        r.rows.push(row);
      }
      continue;
    }
    let Some(id) = file.strip_suffix(".metrics") else {
      continue;
    };
    if dir.join(format!("{id}.generation.jsonl")).is_file()
      || dir.join(format!("{id}.generation.json")).is_file()
    {
      // Several controllers write .metrics as a hard link to the generation file.
      continue;
    }
    if let Err(e) = replay::metrics(dir, id, &file, &mut r) {
      r.errors.push(format!("{file}: {e}"));
    }
  }
  timing::load_setup(&mut r.rows, &mut r.warnings);
  r.summary = json!({"scope":"recorded evidence","source_type":"observed","generation":false});
  Ok(r)
}

#[test]
fn observed_coverage_keeps_distinct_caps_and_optional_schedules() {
  let mut rows = vec![];
  for (cap, n, width, status) in [
    (16, 3, 1, "measured"),
    (16, 16, 128, "diagnostic"),
    (64, 16, 128, "unverified"),
  ] {
    rows.push(
      json!({"job":"test","input":64,"cap":cap,"output":n,"width":width,
      "stop":if cap==n {"max_new_tokens"}else{"eos"},"status":status}),
    );
  }
  let grouped = count_requests(&rows, None, false);
  assert_eq!(grouped.rows.len(), 2);
  let first = &grouped.rows[0];
  assert_eq!(first["requests"], 2);
  assert_eq!(first["min_n"], 3);
  assert_eq!(first["max_n"], 16);
  assert_eq!(first["diagnostic"], 1);
  assert_eq!(first["capped"], 1);
  assert_eq!(first["eos"], 1);
  assert_eq!(grouped.rows[1]["unverified"], 1);
  assert_eq!(count_requests(&rows, Some(64), true).rows.len(), 3);
  assert!(count_requests(&rows, Some(65), true).rows.is_empty());
}
