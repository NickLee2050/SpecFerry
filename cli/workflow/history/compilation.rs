//! Collect local and remote static estimates separately from measured results.
use super::{error, files, finite, read};
use crate::common::{child, Query, Report};
use crate::platform::rk1828::compiler::estimate;
use serde_json::{json, Value};
use std::{fs, path::Path};

fn graph_estimate(dir: &Path) -> Query<Value> {
  let html = read(dir, "model_report.html")?;
  let mut sizes = Vec::new();
  for name in files(dir)? {
    if name == "model.weight"
      || name
        .strip_prefix("weights-")
        .is_some_and(|s| s.parse::<u32>().is_ok())
    {
      let bytes = fs::metadata(child(dir, &name)?).map_err(error)?.len();
      sizes.push(bytes);
    }
  }
  estimate(dir.file_name().and_then(|v| v.to_str()), &html, &sizes)
}

fn compilation_table() -> Report {
  Report::new(&[
    "job",
    "weights_mib",
    "peak_core_mib",
    "io_mib",
    "max_command_bytes",
    "source",
  ])
}

/// A remote inspection reads reports only. Deployment still requires the full verified package.
pub(in crate::workflow) fn remote_compilation(
  job: &str,
  package: &str,
  data: &[u8],
) -> Query<Report> {
  let mut r = compilation_table();
  let data = std::str::from_utf8(data).map_err(error)?;
  let mut parts = data
    .strip_suffix('\0')
    .ok_or("Missing or partial remote reports")?
    .split('\0');
  while let Some(path) = parts.next() {
    let sizes = parts
      .next()
      .ok_or("Missing weight sizes")?
      .lines()
      .map(|s| s.parse::<u64>().map_err(error))
      .collect::<Query<Vec<_>>>()?;
    let html = parts.next().ok_or("Missing report body")?;
    let name = path.strip_prefix("./").unwrap_or(path);
    r.rows.push(estimate(Some(name), html, &sizes)?);
  }
  r.summary = json!({"scope":"compiler estimate","measured":false,"job":job,
    "host":crate::remote::HOST,"package":package,"deployed":false});
  Ok(r)
}

pub(in crate::workflow) fn compilation(dir: &Path) -> Query<Report> {
  let mut r = compilation_table();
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
  if r.rows.is_empty() && dir.join("model_report.html").is_file() {
    r.rows.push(graph_estimate(dir)?);
  }
  if r.rows.is_empty() {
    // A package can contain several sibling builds. Avoid scanning the whole workspace.
    for entry in fs::read_dir(dir).map_err(error)? {
      let entry = entry.map_err(error)?;
      if entry.file_type().map_err(error)?.is_dir()
        && entry.path().join("model_report.html").is_file()
      {
        r.rows.push(graph_estimate(&entry.path())?);
      }
    }
    r.rows.sort_by_key(|v| v["job"].as_str().map(str::to_owned));
  }
  if r.rows.is_empty() {
    return Err("No recognized static memory report".into());
  }
  r.summary = json!({"scope":"compiler estimate","measured":false});
  Ok(r)
}

#[test]
fn remote_compilation_checks_frames_and_estimates_each_core() {
  let report = json!({
    "header":{"io_configs":[{"inputs":[{"plan_size":10}],"outputs":[{"plan_size":3}]}]},
    "sub_models":[{"compute_graphs":[
      {"memory_allocations":[{"core_index":1,"total_size":100},{"core_index":0,"total_size":40}],
       "tasks":[{"commands":[{"size":5}]}]},
      {"memory_allocations":[{"core_index":0,"total_size":70},{"core_index":1,"total_size":30}],
       "tasks":[{"commands":[{"size":4},{"size":6}]}]}
    ]}]
  });
  let body = format!("const modelData = {report};\n");
  let frame = format!("./part\0{}\n{}\n\0{body}\0", 7, 9);
  let read = |data: &[u8]| remote_compilation("job", "package", data);
  let r = read(frame.repeat(2).as_bytes()).unwrap();
  assert_eq!(r.rows.len(), 2);
  assert_eq!(r.rows[0]["job"], "part");
  assert_eq!(r.rows[0]["core_bytes"], json!({"0":70,"1":100}));
  assert_eq!(r.rows[0]["weight_file_bytes"], json!([7, 9]));
  assert_eq!(r.rows[0]["io_bytes"], 13);
  assert_eq!(r.rows[0]["max_command_bytes"], 10);
  assert!(read(b"").is_err());
  assert!(read(b"part\0").is_err());
  assert!(read(&frame.as_bytes()[..frame.len() - 1]).is_err());
}
