//! Use a few flags for common metrics or read a complete experiment from another producer.
use super::error;
use crate::common::{Query, Report};
use crate::experiments::record::Experiment;
use clap::Args;
use serde_json::{json, Value};
use std::{collections::BTreeMap, fs::File, path::PathBuf};

#[derive(Args)]
pub struct Reports {
  /// Existing directory for NAME.experiment.json. Existing reports are never overwritten.
  #[arg(long)]
  output: PathBuf,
  /// Read a full versioned JSON document from a file or '-' for stdin.
  #[arg(long, conflicts_with_all=[
    "name","target","scope","metric","numerics","execution","release"
  ])]
  from: Option<PathBuf>,
  /// Experiment name, identical to the job name for an observed queue.
  #[arg(long, required_unless_present = "from")]
  name: Option<String>,
  /// One execution target.
  #[arg(long, required_unless_present = "from")]
  target: Option<String>,
  /// Measurement scope, for example operator, prefill or generation.
  #[arg(long, required_unless_present = "from")]
  scope: Option<String>,
  /// Common metric as KEY=NUMBER. Repeat for multiple metrics.
  #[arg(long, required_unless_present = "from")]
  metric: Vec<String>,
  #[arg(long, value_parser=["completed","failed","skipped","stopped","unknown"])]
  execution: Option<String>,
  #[arg(long, value_parser=["passed","mismatch","not-applicable","unknown"])]
  numerics: Option<String>,
  #[arg(long, value_parser=["verified","failed","not-applicable","unknown"])]
  release: Option<String>,
  /// Validate without publishing a report.
  #[arg(long)]
  dry_run: bool,
}

impl Reports {
  pub fn run(&self) -> Query<Report> {
    let record = match &self.from {
      Some(path) if path.as_os_str() == "-" => Experiment::parse(std::io::stdin().lock())?,
      Some(path) => Experiment::parse(File::open(path).map_err(error)?)?,
      None => {
        let mut metrics = BTreeMap::<String, Value>::new();
        for s in &self.metric {
          let (key, raw) = s.split_once('=').ok_or("Expected --metric KEY=NUMBER")?;
          if metrics
            .insert(key.into(), serde_json::from_str(raw).map_err(error)?)
            .is_some()
          {
            return Err(format!("Repeated metric: {key}"));
          }
        }
        let status = |v: &Option<String>| v.clone().unwrap_or_else(|| "unknown".into());
        Experiment {
          schema_version: 1,
          name: self.name.clone().ok_or("Missing name")?,
          target: self.target.clone().ok_or("Missing target")?,
          scope: self.scope.clone().ok_or("Missing scope")?,
          execution: status(&self.execution),
          numerics: status(&self.numerics),
          release: status(&self.release),
          metrics,
          model: None,
          precision: None,
          workload: None,
          capacity: None,
          cap: None,
          input: None,
          output: None,
          compile_backend: None,
          execution_backend: None,
          extensions: BTreeMap::new(),
          attachments: vec![],
        }
      }
    };
    let output = record.publish(&self.output, self.dry_run)?;
    let mut report = Report::new(&[]);
    report.rows.push(record.row());
    crate::experiments::record::columns(&mut report);
    report.summary = json!({"preview":self.dry_run,"output":output,"schema_version":1});
    Ok(report)
  }
}
