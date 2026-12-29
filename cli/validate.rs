//! Stream raw tensors in fixed-size blocks. Never load two full model outputs.
mod qwen_history;

use crate::common::Report;
use clap::ValueEnum;
use serde_json::json;
use specferry_inference::{fp16, Result};
use std::{
  collections::BTreeSet,
  fs::{self, File},
  io::Read,
  path::{Path, PathBuf},
};

#[derive(ValueEnum, Clone, Copy)]
pub enum Dtype {
  F16,
  Bf16,
  F32,
  F64,
  I8,
  U8,
  I16,
  I32,
  U32,
}

impl Dtype {
  fn width(self) -> usize {
    match self {
      Self::I8 | Self::U8 => 1,
      Self::F16 | Self::Bf16 | Self::I16 => 2,
      Self::F64 => 8,
      _ => 4,
    }
  }
  fn decode(self, b: &[u8]) -> f64 {
    match self {
      Self::F16 => fp16::to_float(u16::from_le_bytes(b.try_into().unwrap())) as f64,
      Self::Bf16 => f32::from_le_bytes([0, 0, b[0], b[1]]) as f64,
      Self::F32 => f32::from_le_bytes(b.try_into().unwrap()) as f64,
      Self::F64 => f64::from_le_bytes(b.try_into().unwrap()),
      Self::I8 => b[0] as i8 as f64,
      Self::U8 => b[0] as f64,
      Self::I16 => i16::from_le_bytes(b.try_into().unwrap()) as f64,
      Self::I32 => i32::from_le_bytes(b.try_into().unwrap()) as f64,
      Self::U32 => u32::from_le_bytes(b.try_into().unwrap()) as f64,
    }
  }
}

pub struct Validate {
  pub expected: PathBuf,
  pub actual: PathBuf,
  pub dtype: Dtype,
  pub elements: Option<u64>,
  pub row_elements: Option<u64>,
  pub atol: f64,
  pub rtol: f64,
  pub bitwise: bool,
}

#[derive(Default)]
pub(crate) struct Distances {
  squared: f64,
  norm: f64,
  actual_norm: f64,
  dot: f64,
  pub max_error: f64,
}

impl Distances {
  pub fn add(&mut self, reference: f64, value: f64) {
    let err = (reference - value).abs();
    self.max_error = self.max_error.max(err);
    self.squared += err * err;
    self.norm += reference * reference;
    self.actual_norm += value * value;
    self.dot += reference * value;
  }
  pub fn relative_l2(&self) -> Option<f64> {
    (self.norm > 0.).then(|| self.squared.sqrt() / self.norm.sqrt())
  }
  pub fn cosine(&self) -> Option<f64> {
    (self.norm > 0. && self.actual_norm > 0.)
      .then(|| self.dot / self.norm.sqrt() / self.actual_norm.sqrt())
  }
}

#[derive(Default)]
struct TensorErrors {
  distances: Distances,
  failed: u64,
  first: Option<u64>,
}

impl TensorErrors {
  fn observe(&mut self, index: u64, reference: f64, actual: f64, failed: bool) {
    self.distances.add(reference, actual);
    if failed {
      self.failed += 1;
      self.first.get_or_insert(index);
    }
  }
}

fn tensor_files(dir: &Path) -> Result<BTreeSet<String>> {
  let mut files = BTreeSet::new();
  for entry in fs::read_dir(dir)? {
    let entry = entry?;
    if !entry.file_type()?.is_file() {
      return Err(
        format!(
          "Expected a regular tensor file at {}",
          entry.path().display()
        )
        .into(),
      );
    }
    files.insert(
      entry
        .file_name()
        .into_string()
        .map_err(|_| "Invalid UTF-8 tensor name")?,
    );
  }
  if files.is_empty() {
    return Err(format!("Empty tensor snapshot at {}", dir.display()).into());
  }
  Ok(files)
}

/// Compare corresponding tensors. A truncated snapshot must never pass as a common subset.
pub fn snapshots(
  expected: &Path,
  actual: &Path,
  atol: f64,
  rtol: f64,
  bitwise: bool,
) -> Result<Report> {
  let names = tensor_files(expected)?;
  let other = tensor_files(actual)?;
  if let Some(name) = names.symmetric_difference(&other).next() {
    return Err(format!("Tensor {name} exists in only one snapshot").into());
  }
  if qwen_history::recognizes(&names) {
    return qwen_history::compare(expected, actual, names, atol, rtol, bitwise);
  }
  compare_tensors(expected, actual, names, atol, rtol, bitwise)
}

fn compare_tensors(
  expected: &Path,
  actual: &Path,
  names: BTreeSet<String>,
  atol: f64,
  rtol: f64,
  bitwise: bool,
) -> Result<Report> {
  let mut report = Report::new(&[
    "file",
    "identical",
    "passed",
    "failed_elements",
    "elements",
    "max_abs_error",
    "relative_l2",
    "cosine",
  ]);
  let (mut elements, mut failed, mut identical, mut rejected) = (0u64, 0u64, 0usize, 0usize);
  for name in names {
    let suffix = name
      .rsplit_once('.')
      .ok_or_else(|| format!("Missing dtype in {name}"))?
      .1;
    let dtype = Dtype::from_str(suffix, false).map_err(|_| format!("Unknown dtype in {name}"))?;
    let mut row = Validate {
      expected: expected.join(&name),
      actual: actual.join(&name),
      dtype,
      elements: None,
      row_elements: None,
      atol,
      rtol,
      bitwise,
    }
    .run()
    .map_err(|e| format!("{name}: {e}"))?
    .summary;
    elements += row["elements"].as_u64().ok_or("Missing tensor size")?;
    failed += row["failed_elements"]
      .as_u64()
      .ok_or("Missing error count")?;
    identical += usize::from(row["identical"] == true);
    rejected += usize::from(row["passed"] == false);
    row["file"] = json!(name);
    report.rows.push(row);
  }
  let first = |key: &str| {
    report
      .rows
      .iter()
      .find(|r| r[key] == false)
      .map(|r| &r["file"])
  };
  report.summary = json!({
    "tensors": report.rows.len(), "identical_tensors": identical, "failed_tensors": rejected,
    "first_difference": first("identical"), "first_failed_tensor": first("passed"),
    "elements": elements, "failed_elements": failed, "passed": failed == 0,
    "atol": atol, "rtol": rtol, "bitwise": bitwise,
  });
  if failed > 0 {
    report.errors.push(format!(
      "{failed} tensor elements differ across {rejected} tensors"
    ));
  }
  Ok(report)
}

impl Validate {
  pub fn run(&self) -> Result<Report> {
    if [self.atol, self.rtol]
      .iter()
      .any(|v| !v.is_finite() || *v < 0.)
    {
      return Err("Expected finite nonnegative tolerances".into());
    }
    let expected = File::open(&self.expected)?;
    let actual = File::open(&self.actual)?;
    let size = expected.metadata()?.len();
    if size != actual.metadata()?.len() {
      return Err("Empty, truncated or mismatched tensor sizes".into());
    }
    self.compare(expected, actual, size)
  }

  fn compare(
    &self,
    mut expected: impl Read,
    mut actual: impl Read,
    mut remaining: u64,
  ) -> Result<Report> {
    let width = self.dtype.width();
    if remaining == 0
      || remaining % width as u64 != 0
      || self.elements.is_some_and(|n| n != remaining / width as u64)
    {
      return Err("Empty, truncated or mismatched tensor sizes".into());
    }
    let (mut a, mut b) = (vec![0; 65536], vec![0; 65536]);
    let mut index = 0;
    let mut identical = true;
    let mut total = TensorErrors::default();
    let mut row = TensorErrors::default();
    let mut report = Report::new(&[]);
    if let Some(n) = self.row_elements {
      if n == 0 || remaining / width as u64 % n != 0 {
        return Err("Row length must divide the tensor element count".into());
      }
      report = Report::new(&[
        "row",
        "failed_elements",
        "first_failed_column",
        "max_abs_error",
        "relative_l2",
        "cosine",
      ]);
    }
    while remaining > 0 {
      let n = remaining.min(a.len() as u64) as usize;
      expected.read_exact(&mut a[..n])?;
      actual.read_exact(&mut b[..n])?;
      let equal = a[..n] == b[..n];
      identical &= equal;
      // Unused KV capacity is often entirely +0. Keep signed zero and nonfinite checks.
      static ZERO: [u8; 65536] = [0; 65536];
      if self.row_elements.is_none() && equal && a[..n] == ZERO[..n] {
        index += (n / width) as u64;
        remaining -= n as u64;
        continue;
      }
      for (x, y) in a[..n].chunks_exact(width).zip(b[..n].chunks_exact(width)) {
        let (reference, value) = (self.dtype.decode(x), self.dtype.decode(y));
        let err = (reference - value).abs();
        if !err.is_finite() {
          return Err(format!("Nonfinite difference at element {index}").into());
        }
        let failed = (self.bitwise && x != y) || err > self.atol + self.rtol * reference.abs();
        total.observe(index, reference, value, failed);
        if let Some(size) = self.row_elements {
          let column = index % size;
          row.observe(column, reference, value, failed);
          if column + 1 == size {
            report.rows.push(json!({
              "row":index/size, "failed_elements":row.failed, "first_failed_column":row.first,
              "max_abs_error":row.distances.max_error,"relative_l2":row.distances.relative_l2(),
              "cosine":row.distances.cosine(),
            }));
            row = TensorErrors::default();
          }
        }
        index += 1;
      }
      remaining -= n as u64;
    }
    let TensorErrors {
      failed,
      first,
      distances,
    } = total;
    report.summary = json!({"passed":failed==0,"elements":index,"failed_elements":failed,
      "relative_l2":distances.relative_l2(),"cosine":distances.cosine(),
      "first_failed_index":first,"max_abs_error":distances.max_error,"atol":self.atol,
      "rtol":self.rtol,
      "bitwise":self.bitwise,"identical":identical});
    if let Some(size) = self.row_elements {
      report.summary["row_elements"] = json!(size);
      report.summary["first_failed_row"] = json!(first.map(|i| i / size));
    }
    if failed > 0 {
      report
        .errors
        .push(format!("{failed} tensor elements differ"));
    }
    Ok(report)
  }
}

#[test]
fn compare_rows_across_read_boundaries() {
  let mut comparison = Validate {
    expected: PathBuf::new(),
    actual: PathBuf::new(),
    dtype: Dtype::U8,
    elements: Some(90000),
    row_elements: Some(30000),
    atol: 1.,
    rtol: 0.,
    bitwise: false,
  };
  let x = vec![1; 90000];
  let mut y = x.clone();
  y[29999] = 2;
  y[60000] = 3;
  y[65536] = 7;
  let run = |v: &Validate| v.compare(&x[..], &y[..], 90000);
  let r = run(&comparison).unwrap();
  assert_eq!(r.rows.len(), 3);
  assert_eq!(r.rows[0]["failed_elements"], 0);
  assert_eq!(r.rows[2]["failed_elements"], 2);
  assert_eq!(r.rows[2]["first_failed_column"], 0);
  assert_eq!(r.summary["first_failed_index"], 60000);
  assert_eq!(r.summary["first_failed_row"], 2);
  comparison.row_elements = None;
  assert_eq!(run(&comparison).unwrap().summary["failed_elements"], 2);
  comparison.row_elements = Some(7);
  assert!(run(&comparison).is_err());
}
