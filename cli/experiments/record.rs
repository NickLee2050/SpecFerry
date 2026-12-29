//! One measurement per file. The scheduler's report.json remains its own execution receipt.
use super::provenance;
use crate::common::{child, Query, Report};
use crate::workflow::{error, identifier};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Component, Path, PathBuf};

pub const SUFFIX: &str = ".experiment.json";
const LIMIT: u64 = 1024 * 1024;
const METRICS: &[&str] = &[
  "wall_s",
  "ttft_s",
  "prefill_s",
  "setup_s",
  "post_first_tok_s",
  "graph_us",
  "relay_us",
  "wall_us",
  "bytes",
  "peak_bytes",
  "max_abs",
  "rel_l2",
  "cosine",
];

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Experiment {
  pub schema_version: u32,
  pub name: String,
  pub target: String,
  pub scope: String,
  pub execution: String,
  pub numerics: String,
  pub release: String,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub model: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub precision: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub compile_backend: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub execution_backend: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub workload: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub capacity: Option<u64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub cap: Option<u64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub input: Option<u64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub output: Option<u64>,
  pub metrics: BTreeMap<String, Value>,
  #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
  pub extensions: BTreeMap<String, Value>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub attachments: Vec<String>,
}

impl Experiment {
  pub fn parse(source: impl Read) -> Query<Self> {
    let mut bytes = vec![];
    source
      .take(LIMIT + 1)
      .read_to_end(&mut bytes)
      .map_err(error)?;
    if bytes.len() as u64 > LIMIT {
      return Err("Experiment exceeds 1 MiB. Store large data in attachments".into());
    }
    serde_json::from_slice(&bytes).map_err(error)
  }

  pub fn validate(&self, dir: &Path) -> Query<()> {
    if self.schema_version != 1 {
      return Err(format!(
        "Unsupported experiment version: {}",
        self.schema_version
      ));
    }
    for key in [&self.name, &self.target] {
      identifier(key)?;
    }
    if self.scope.trim().is_empty() || self.scope.chars().any(char::is_control) {
      return Err("Expected a measurement scope".into());
    }
    for label in [
      &self.model,
      &self.precision,
      &self.compile_backend,
      &self.execution_backend,
    ]
    .into_iter()
    .flatten()
    {
      identifier(label)?;
    }
    if !matches!(
      self.execution.as_str(),
      "completed" | "failed" | "skipped" | "stopped" | "unknown"
    ) || !matches!(
      self.numerics.as_str(),
      "passed" | "mismatch" | "unknown" | "not-applicable"
    ) || !matches!(
      self.release.as_str(),
      "verified" | "failed" | "unknown" | "not-applicable"
    ) {
      return Err("Invalid execution, numerics or release status".into());
    }
    for (key, value) in &self.metrics {
      if !METRICS.contains(&key.as_str()) {
        return Err(format!(
          "Unknown metric {key}. Use extensions for custom measurements"
        ));
      }
      let n = value
        .as_f64()
        .ok_or_else(|| format!("Expected a number for {key}"))?;
      if !n.is_finite()
        || (key == "cosine" && !(-1.0..=1.0).contains(&n))
        || (key != "cosine" && n < 0.)
        || (key.ends_with("bytes") && !value.is_u64())
      {
        return Err(format!("Invalid metric: {key}"));
      }
    }
    let get = |k: &str| self.metrics.get(k).and_then(Value::as_f64);
    if self.output.zip(self.cap).is_some_and(|(n, cap)| n > cap)
      || get("wall_s")
        .zip(get("ttft_s"))
        .is_some_and(|(wall, t)| wall < t)
      || get("post_first_tok_s").is_some() && self.output.is_some_and(|n| n < 2)
    {
      return Err("Inconsistent generation timing or output length".into());
    }
    for file in &self.attachments {
      if Path::new(file)
        .components()
        .any(|p| !matches!(p, Component::Normal(_)))
      {
        return Err("Attachments must be relative to the report directory".into());
      }
      child(dir, file)?;
    }
    Ok(())
  }

  pub fn load(dir: &Path, name: &str) -> Query<Self> {
    identifier(name)?;
    let path = child(dir, &format!("{name}{SUFFIX}"))?;
    let record = Self::parse(File::open(path).map_err(error)?)?;
    if name != record.name {
      return Err("Experiment name does not match file".into());
    }
    record.validate(dir)?;
    Ok(record)
  }

  /// Publish a complete file without overwriting an existing result, even with concurrent writers.
  pub fn publish(&self, dir: &Path, preview: bool) -> Query<PathBuf> {
    let dir = dir.canonicalize().map_err(error)?;
    if !dir.is_dir() {
      return Err("Select an existing output directory".into());
    }
    self.validate(&dir)?;
    let path = dir.join(format!("{}{SUFFIX}", self.name));
    if path.try_exists().map_err(error)? {
      return Err(format!("Report exists: {}", path.display()));
    }
    let data = serde_json::to_vec(self).map_err(error)?;
    if data.len() as u64 > LIMIT {
      return Err("Experiment exceeds 1 MiB".into());
    }
    if !preview {
      let tmp = dir.join(format!(
        ".experiment-{}-{}",
        std::process::id(),
        time::OffsetDateTime::now_utc().unix_timestamp_nanos()
      ));
      let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp)
        .map_err(error)?;
      let result = file
        .write_all(&data)
        .and_then(|_| file.sync_all())
        .and_then(|_| fs::hard_link(&tmp, &path));
      fs::remove_file(&tmp).map_err(error)?;
      result.map_err(error)?;
      File::open(&dir).and_then(|d| d.sync_all()).map_err(error)?;
    }
    Ok(path)
  }

  pub(crate) fn backend(&self) -> &'static str {
    provenance::route(
      self.compile_backend.as_deref().unwrap_or_default(),
      self.execution_backend.as_deref().unwrap_or_default(),
      &[&self.name],
    )
  }

  // Self-declarations can describe an experiment but cannot replace independent checks.
  pub(crate) fn row(&self) -> Value {
    let mut row = json!({"source_type":"experiment","job":self.name,"target":self.target,
      "scope":self.scope,"model":self.model,"decoder":self.precision,"input":self.input,
      "workload":self.workload,"capacity":self.capacity,"cap":self.cap,
      "output":self.output,"backend":self.backend(),"execution":self.execution,
      "compile_backend":self.compile_backend,"execution_backend":self.execution_backend,
      "numerics":self.numerics,"reported_release":self.release,"release":"unverified",
      "status":"diagnostic","qualified":false,"external_reference":false,"use":"diagnostic",
      "extensions":self.extensions,"attachments":self.attachments});
    for (key, value) in &self.metrics {
      row[key] = value.clone();
    }
    row
  }
}

pub(crate) fn native(dir: &Path, name: &str, summary: &Value) -> Query<()> {
  let sample: Experiment = serde_json::from_value(json!({
    "schema_version":1,"name":name,"target":"native","scope":summary["scope"],
    "execution":"completed","release":"not-applicable",
    "numerics":if summary["scope"]=="cpu-control" {"passed"} else {"not-applicable"},
    "metrics":{"wall_s":summary["wall_s"]},"attachments":["report.json"]
  }))
  .map_err(error)?;
  sample.publish(dir, false).map(|_| ())
}

pub(crate) fn columns(report: &mut Report) {
  report.extend_columns(&[
    "job",
    "target",
    "model",
    "decoder",
    "scope",
    "backend",
    "execution",
    "numerics",
    "reported_release",
    "use",
    "workload",
    "capacity",
    "input",
    "cap",
    "output",
  ]);
  report.extend_columns(METRICS);
  report.omit_absent_columns();
}

pub(crate) fn inspect(path: &Path) -> Query<Report> {
  let name = path
    .file_name()
    .and_then(|s| s.to_str())
    .and_then(|s| s.strip_suffix(SUFFIX))
    .ok_or("Expected NAME.experiment.json")?;
  let record = Experiment::load(path.parent().ok_or("Missing parent")?, name)?;
  let mut r = Report::new(&[]);
  r.summary = json!({"schema_version":record.schema_version,"source":path});
  r.rows.push(record.row());
  columns(&mut r);
  Ok(r)
}
