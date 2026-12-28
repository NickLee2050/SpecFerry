//! Read small, explicitly recognized evidence files. Never infer device release from a build.
use super::{error, identifier};
use crate::common::{child, Query, Report};
use serde_json::{json, Value};
use std::{fs, path::Path};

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
fn read(dir: &Path, file: &str) -> Query<String> {
  let path = child(dir, file)?;
  if fs::metadata(&path).map_err(error)?.len() > 1024 * 1024 {
    return Err(format!("Oversized evidence: {file}"));
  }
  fs::read_to_string(path).map_err(error)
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
    let file = if results.join(key).join("stdout.log").is_file() {
      format!("qualify/results/{key}/stdout.log")
    } else {
      format!("evidence/{key}.log")
    };
    return log.read(&child(root, &file)?);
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
      "ready":evidence(seen("ready")),"measurement":evidence(seen("metrics")),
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

pub fn performance(dir: &Path) -> Query<Report> {
  let mut r = Report::new(&["job", "prefix_ms", "decode15_ms", "tail_ms", "scope"]);
  for file in files(dir)? {
    let Some(id) = file.strip_suffix(".metrics") else {
      continue;
    };
    let mut row = json!({"job":id,"scope":"replay","source":file});
    for field in read(dir, &file)?.split_whitespace() {
      if let Some((k @ ("prefix_ms" | "decode15_ms" | "tail_ms"), value)) = field.split_once('=') {
        let n = finite(value)?;
        if n < 0. || !row[k].is_null() {
          return Err(format!("Invalid {k}"));
        }
        row[k] = json!(n)
      }
    }
    if row["prefix_ms"].is_null() || row["decode15_ms"].is_null() {
      return Err(format!("Unknown replay fields in {file}"));
    }
    r.rows.push(row);
  }
  if r.rows.is_empty() {
    return Err("Missing replay timings".into());
  }
  r.summary = json!({"scope":"replay","generation":false});
  Ok(r)
}

pub fn compilation(dir: &Path) -> Query<Report> {
  let mut r = Report::new(&[
    "job",
    "weights_mib",
    "peak_core_mib",
    "io_mib",
    "max_command_bytes",
    "source",
  ]);
  for file in files(dir)? {
    let Some((job, "placement" | "budget")) = file.rsplit_once('.') else {
      continue;
    };
    let data = read(dir, &file)?;
    let get = |key: &str| {
      data
        .split_once(&format!("{key}:"))
        .map(|(_, v)| v.trim_start())
    };
    let scalar = |k: &str| -> Query<Option<f64>> {
      get(k)
        .map(|s| finite(s.split([',', '}', '\n']).next().unwrap().trim()))
        .transpose()
    };
    let vector = |k: &str| -> Query<Vec<f64>> {
      let Some(s) = get(k) else { return Ok(vec![]) };
      let list = s
        .strip_prefix('[')
        .and_then(|v| v.split_once(']'))
        .ok_or("Malformed array")?
        .0;
      list.split(',').map(|v| finite(v.trim())).collect()
    };
    let weights = vector("weights")?;
    let peak = scalar("peakCore")?.or(vector("loads")?.into_iter().reduce(f64::max));
    let io = scalar("ioMiB")?;
    let command = scalar("maxCmd")?;
    if peak.is_none() && io.is_none() && command.is_none() && weights.is_empty() {
      r.warnings.push(format!("Unknown budget layout: {file}"));
      continue;
    }
    r.rows.push(
      json!({"job":job,"weights_mib":if weights.is_empty(){Value::Null}
      else{json!(weights.iter().sum::<f64>())},"peak_core_mib":peak,"io_mib":io,
      "io_mb":scalar("ioMB")?,"max_command_bytes":command,"source":file}),
    );
  }
  if r.rows.is_empty() {
    return Err("No recognized static memory report".into());
  }
  r.summary = json!({"scope":"compiler estimate","measured":false});
  Ok(r)
}
