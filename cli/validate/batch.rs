//! One JSON object per line, with paths relative to the manifest. Tensor pairs
//! are independent. A snapshot keeps its own ordered checks and report layout.
mod np101_qwen;

use super::{pool::WINDOW, Comparator, Dtype, Prefixes, Report, Result, Validate};
use crate::common::Query;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
  collections::HashSet,
  fs::File,
  io::{BufRead, BufReader},
  path::{Path, PathBuf},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pair {
  id: String,
  reference: PathBuf,
  actual: PathBuf,
  #[serde(skip)]
  prefixes: Option<Prefixes>,
  dtype: Option<Dtype>,
  elements: Option<u64>,
  row_elements: Option<u64>,
  atol: Option<f64>,
  rtol: Option<f64>,
  #[serde(default)]
  bitwise: bool,
  #[serde(default)]
  snapshots: bool,
}

impl Pair {
  fn parse(line: &str, base: &Path) -> Result<Self> {
    let mut pair: Self = serde_json::from_str(line)?;
    if pair.id.trim().is_empty() || pair.id.chars().any(char::is_control) {
      return Err("Expected a nonempty comparison id without control characters".into());
    }
    if pair.reference.as_os_str().is_empty() || pair.actual.as_os_str().is_empty() {
      return Err("Expected nonempty reference and actual paths".into());
    }
    if pair.bitwise && (pair.atol.is_some() || pair.rtol.is_some()) {
      return Err("Choose bitwise comparison or tolerances".into());
    }
    if pair.snapshots {
      if pair.dtype.is_some() || pair.elements.is_some() || pair.row_elements.is_some() {
        return Err("Snapshots cannot specify dtype, elements or row_elements".into());
      }
    } else if pair.dtype.is_none() {
      return Err("Expected a dtype for each tensor pair".into());
    }
    pair.reference = base.join(&pair.reference);
    pair.actual = base.join(&pair.actual);
    Ok(pair)
  }

  fn tensor(&self) -> Validate {
    Validate {
      expected: self.reference.clone(),
      actual: self.actual.clone(),
      prefixes: self.prefixes,
      dtype: self.dtype.expect("validated tensor dtype"),
      elements: self.elements,
      row_elements: self.row_elements,
      atol: self.atol.unwrap_or_default(),
      rtol: self.rtol.unwrap_or_default(),
      bitwise: self.bitwise,
    }
  }

  fn record(&self, report: &mut Report, result: Query<Report>, check: bool) {
    let id = &self.id;
    let mut row = match result {
      Ok(mut pair) => {
        super::apply_check(
          &mut pair,
          check || self.bitwise || self.atol.is_some() || self.rtol.is_some(),
        );
        let message = |s: String| format!("{id}: {s}");
        report.errors.extend(pair.errors.into_iter().map(message));
        report
          .warnings
          .extend(pair.warnings.into_iter().map(message));
        if !pair.rows.is_empty() {
          pair.summary["rows"] = Value::Array(pair.rows);
        }
        pair.summary
      }
      Err(error) => {
        report.errors.push(format!("{id}: {error}"));
        json!({"error":error,"passed":false})
      }
    };
    row["id"] = json!(id);
    report.rows.push(row);
  }
}

fn manifest(path: &Path) -> Result<Vec<Pair>> {
  let base = path.parent().ok_or("Missing batch directory")?;
  let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
  let mut pairs = Vec::new();
  let mut ids = HashSet::new();
  for (index, line) in BufReader::new(file).lines().enumerate() {
    let line = line?;
    if line.trim().is_empty() {
      continue;
    }
    let pair =
      Pair::parse(&line, base).map_err(|e| format!("{}:{}: {e}", path.display(), index + 1))?;
    if !ids.insert(pair.id.clone()) {
      return Err(format!("Duplicate comparison id {:?}", pair.id).into());
    }
    pairs.push(pair);
  }
  if pairs.is_empty() {
    return Err("Empty comparison batch".into());
  }
  Ok(pairs)
}

impl Comparator {
  pub fn batch(&mut self, path: &Path, check: bool) -> Result<Report> {
    self.compare_pairs(&manifest(path)?, check)
  }

  pub fn np101_qwen(&mut self, reference: &Path, actual: &Path) -> Result<Report> {
    self.compare_pairs(&np101_qwen::pairs(reference, actual)?, true)
  }

  fn compare_pairs(&mut self, pairs: &[Pair], check: bool) -> Result<Report> {
    let mut references = HashSet::new();
    let mut repeated = HashSet::new();
    for pair in pairs {
      if !references.insert(&pair.reference) {
        repeated.insert(pair.reference.clone());
      }
    }
    self.reuse(repeated);
    let mut report = Report::new(&[
      "id",
      "passed",
      "identical",
      "elements",
      "failed_elements",
      "max_abs_error",
      "first_failed_index",
      "first_failed_tensor",
      "error",
    ]);
    let mut rest = pairs;
    while let Some(pair) = rest.first() {
      if pair.snapshots {
        let result = self.snapshots(
          &pair.reference,
          &pair.actual,
          pair.atol.unwrap_or_default(),
          pair.rtol.unwrap_or_default(),
          pair.bitwise,
        );
        pair.record(&mut report, result.map_err(|e| e.to_string()), check);
        rest = &rest[1..];
      } else {
        let jobs: Vec<_> = rest
          .iter()
          .take(WINDOW)
          .take_while(|p| !p.snapshots)
          .map(Pair::tensor)
          .collect();
        for (pair, result) in rest.iter().zip(self.run(&jobs)?) {
          pair.record(&mut report, result, check);
        }
        rest = &rest[jobs.len()..];
      }
    }
    let failed = report.rows.iter().filter(|v| v["passed"] == false).count();
    report.summary = json!({
      "comparisons": report.rows.len(), "failed": failed, "passed": failed == 0,
      "threads": self.threads(), "kernel": self.kernel(),
    });
    report.omit_absent_columns();
    Ok(report)
  }
}
