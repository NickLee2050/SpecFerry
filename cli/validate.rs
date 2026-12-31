//! Stream raw tensors in fixed-size blocks. Never load two full model outputs.
mod batch;
mod kernel;
mod pool;
mod qwen_history;

pub use kernel::Kernel;
pub use pool::Comparator;

use crate::common::Report;
use clap::ValueEnum;
use kernel::{Decoder, TILE};
use pool::Reference;
use serde::Deserialize;
use serde_json::json;
use specferry_inference::{fp16, Result};
use std::{
  collections::BTreeSet,
  fs::{self, File},
  io::{self, Read},
  os::unix::fs::{FileExt, OpenOptionsExt},
  path::{Path, PathBuf},
};

const BLOCK: usize = 65536;

#[derive(ValueEnum, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[serde(rename_all = "lowercase")]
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

struct Buffers {
  expected: Vec<u8>,
  actual: Vec<u8>,
}

impl Buffers {
  fn new() -> Self {
    Self {
      expected: vec![0; BLOCK],
      actual: vec![0; BLOCK],
    }
  }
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

#[derive(Clone)]
pub struct Validate {
  pub expected: PathBuf,
  pub actual: PathBuf,
  pub prefixes: Option<Prefixes>,
  pub dtype: Dtype,
  pub elements: Option<u64>,
  pub row_elements: Option<u64>,
  pub atol: f64,
  pub rtol: f64,
  pub bitwise: bool,
}

pub fn apply_check(report: &mut Report, check: bool) {
  if !check && report.summary["passed"] == false {
    report.warnings.append(&mut report.errors);
    report.summary["diagnostic"] = json!(true);
  }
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
fn snapshots(
  comparator: &mut Comparator,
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
    return qwen_history::compare(comparator, expected, actual, names, atol, rtol, bitwise);
  }
  compare_tensors(comparator, expected, actual, names, atol, rtol, bitwise)
}

fn compare_tensors(
  comparator: &mut Comparator,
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
  let mut jobs = Vec::with_capacity(names.len());
  for name in &names {
    let suffix = name
      .rsplit_once('.')
      .ok_or_else(|| format!("Missing dtype in {name}"))?
      .1;
    let dtype = Dtype::from_str(suffix, false).map_err(|_| format!("Unknown dtype in {name}"))?;
    jobs.push(Validate {
      expected: expected.join(name),
      actual: actual.join(name),
      prefixes: None,
      dtype,
      elements: None,
      row_elements: None,
      atol,
      rtol,
      bitwise,
    });
  }
  for (name, result) in names.into_iter().zip(comparator.run(&jobs)?) {
    let mut row = result.map_err(|e| format!("{name}: {e}"))?.summary;
    elements = elements
      .checked_add(row["elements"].as_u64().ok_or("Missing tensor size")?)
      .ok_or("Tensor element count overflow")?;
    failed = failed
      .checked_add(
        row["failed_elements"]
          .as_u64()
          .ok_or("Missing error count")?,
      )
      .ok_or("Tensor failure count overflow")?;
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

fn open_tensor(path: &Path) -> Result<(File, fs::Metadata)> {
  // Reject pipes and devices without waiting indefinitely for a writer.
  let file = File::options()
    .read(true)
    .custom_flags(libc::O_NONBLOCK)
    .open(path)
    .map_err(|e| format!("{}: {e}", path.display()))?;
  let metadata = file.metadata()?;
  if !metadata.is_file() {
    return Err(format!("Expected a regular tensor file at {}", path.display()).into());
  }
  Ok((file, metadata))
}

/// Read only the visible prefix of each fixed-size record in the observed file.
#[derive(Clone, Copy)]
pub struct Prefixes {
  pub(crate) visible: u64,
  pub(crate) stride: u64,
}

impl Prefixes {
  fn file_len(self, logical: u64) -> Result<u64> {
    if self.visible == 0 || self.visible > self.stride || !logical.is_multiple_of(self.visible) {
      return Err("Invalid tensor record size".into());
    }
    (logical / self.visible)
      .checked_mul(self.stride)
      .ok_or_else(|| "Tensor byte count overflow".into())
  }
}

struct Actual {
  file: File,
  prefixes: Option<Prefixes>,
  position: u64,
}

impl Read for Actual {
  fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
    let Some(Prefixes { visible, stride }) = self.prefixes else {
      return self.file.read(buf);
    };
    // file_len checked the full extent. A block can span several disjoint prefixes.
    let within = self.position % visible;
    let offset = self.position / visible * stride + within;
    let len = (visible - within).min(buf.len() as u64) as usize;
    let count = self.file.read_at(&mut buf[..len], offset)?;
    self.position += count as u64;
    Ok(count)
  }
}

impl Validate {
  fn run(
    &self,
    decoder: Decoder,
    buffers: &mut Buffers,
    cache: Option<&Reference>,
  ) -> Result<Report> {
    if [self.atol, self.rtol]
      .iter()
      .any(|v| !v.is_finite() || *v < 0.)
    {
      return Err("Expected finite nonnegative tolerances".into());
    }
    let (mut expected, metadata) = open_tensor(&self.expected)?;
    let (file, observed) = open_tensor(&self.actual)?;
    let size = metadata.len();
    let physical = self.prefixes.map_or(Ok(size), |p| p.file_len(size))?;
    if physical != observed.len() {
      return Err("Empty, truncated or mismatched tensor sizes".into());
    }
    let actual = Actual {
      file,
      prefixes: self.prefixes,
      position: 0,
    };
    if let Some(cache) = cache {
      let bytes = cache.read(&mut expected, metadata)?;
      self.compare(bytes, actual, size, decoder, buffers, Some(cache))
    } else {
      self.compare(expected, actual, size, decoder, buffers, None)
    }
  }

  fn compare(
    &self,
    mut expected: impl Read,
    mut actual: impl Read,
    mut remaining: u64,
    decoder: Decoder,
    buffers: &mut Buffers,
    cache: Option<&Reference>,
  ) -> Result<Report> {
    let width = self.dtype.width();
    if remaining == 0
      || !remaining.is_multiple_of(width as u64)
      || self.elements.is_some_and(|n| n != remaining / width as u64)
    {
      return Err("Empty, truncated or mismatched tensor sizes".into());
    }
    let Buffers {
      expected: a,
      actual: b,
    } = buffers;
    let mut index = 0;
    let mut identical = true;
    let mut total = TensorErrors::default();
    let mut row = TensorErrors::default();
    let mut report = Report::new(&[]);
    if let Some(n) = self.row_elements {
      if n == 0 || !(remaining / width as u64).is_multiple_of(n) {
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
      remaining -= n as u64;
      if self.row_elements.is_none() && equal {
        // Unused KV capacity is often entirely +0, even after an earlier mismatch.
        static ZERO: [u8; BLOCK] = [0; BLOCK];
        if a[..n] == ZERO[..n] {
          index += (n / width) as u64;
          continue;
        }
        // Until the first different byte, all three sums have the exact same terms.
        // A finite sum proves every operand is finite. On overflow or NaN/Inf, replay
        // this block through the full checks to preserve the earliest failing index.
        if identical {
          let d = &mut total.distances;
          let block = (index * width as u64 / BLOCK as u64) as usize;
          let norm = || decoder.norm(self.dtype, &a[..n], d.norm);
          let norm = match cache {
            Some(reference) => reference.norm(block, norm),
            None => norm(),
          };
          if norm.is_finite() {
            d.norm = norm;
            d.actual_norm = norm;
            d.dot = norm;
            index += (n / width) as u64;
            continue;
          }
        }
      }
      let mut left = [0.; TILE];
      let mut right = [0.; TILE];
      for (x, y) in a[..n].chunks(width * TILE).zip(b[..n].chunks(width * TILE)) {
        let count = x.len() / width;
        decoder.decode(self.dtype, x, &mut left[..count]);
        decoder.decode(self.dtype, y, &mut right[..count]);
        for k in 0..count {
          let (reference, value) = (left[k], right[k]);
          let err = (reference - value).abs();
          if !err.is_finite() {
            return Err(format!("Nonfinite difference at element {index}").into());
          }
          let bytes = k * width..(k + 1) * width;
          let failed = (self.bitwise && x[bytes.clone()] != y[bytes])
            || err > self.atol + self.rtol * reference.abs();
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
      }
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
fn identical_prefix_keeps_exact_norm_and_full_error_statistics() {
  let length = BLOCK / 4 * 3 + 5;
  let mut job = Validate {
    expected: PathBuf::new(),
    actual: PathBuf::new(),
    prefixes: None,
    dtype: Dtype::F32,
    elements: Some(length as u64),
    row_elements: None,
    atol: 0.125,
    rtol: 0.,
    bitwise: false,
  };
  let values: Vec<_> = (0..length).map(|i| (i % 29) as f32 / 11. - 1.).collect();
  let a: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
  let mut observed = values.clone();
  let boundary = BLOCK / 4;
  for changes in [false, true] {
    if changes {
      observed[boundary] += 0.0625;
      observed[boundary + 3] -= 0.5;
    }
    let b: Vec<_> = observed.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut original = Distances::default();
    for (&x, &y) in values.iter().zip(&observed) {
      original.add(x.into(), y.into());
    }
    for kernel in [
      Kernel::Scalar,
      Kernel::Auto,
      Kernel::Avx2,
      Kernel::Avx512,
      Kernel::Neon,
    ] {
      let Ok(decoder) = kernel.select() else {
        continue;
      };
      for rows in [None, job.elements] {
        job.row_elements = rows;
        let r = job
          .compare(
            &a[..],
            &b[..],
            a.len() as u64,
            decoder,
            &mut Buffers::new(),
            None,
          )
          .unwrap();
        assert_eq!(r.summary["identical"], !changes);
        assert_eq!(r.summary["failed_elements"], usize::from(changes));
        assert_eq!(
          r.summary["first_failed_index"],
          json!(changes.then_some(boundary + 3))
        );
        assert_eq!(r.summary["relative_l2"], json!(original.relative_l2()));
        assert_eq!(r.summary["cosine"], json!(original.cosine()));
        assert_eq!(r.summary["max_abs_error"], original.max_error);
        if rows.is_some() {
          assert_eq!(r.rows[0]["cosine"], r.summary["cosine"]);
        }
      }
    }
  }
}

#[test]
fn identical_nonfinite_and_overflowing_squares_use_full_checks() {
  let mut job = Validate {
    expected: PathBuf::new(),
    actual: PathBuf::new(),
    prefixes: None,
    dtype: Dtype::F64,
    elements: None,
    row_elements: None,
    atol: 0.,
    rtol: 0.,
    bitwise: true,
  };
  let run = |v: &Validate, bytes: &[u8]| {
    v.compare(
      bytes,
      bytes,
      bytes.len() as u64,
      Kernel::Auto.select().unwrap(),
      &mut Buffers::new(),
      None,
    )
  };
  let r = run(&job, &f64::MAX.to_le_bytes()).unwrap();
  assert_eq!(r.summary["passed"], true);
  assert!(r.summary["cosine"].is_null());
  let r = run(&job, &(-0f64).to_le_bytes()).unwrap();
  assert!(r.summary["relative_l2"].is_null());
  for (dtype, word) in [
    (Dtype::F64, f64::NAN.to_le_bytes().to_vec()),
    (Dtype::F32, f32::INFINITY.to_le_bytes().to_vec()),
    (Dtype::F16, 0xfc00u16.to_le_bytes().to_vec()),
    (Dtype::Bf16, 0x7fc1u16.to_le_bytes().to_vec()),
  ] {
    job.dtype = dtype;
    let index = BLOCK / word.len() + 7;
    let mut bytes = vec![0x11; BLOCK * 2];
    bytes[index * word.len()..(index + 1) * word.len()].copy_from_slice(&word);
    let message = run(&job, &bytes).err().unwrap().to_string();
    assert_eq!(message, format!("Nonfinite difference at element {index}"));
  }
}

#[test]
fn compare_rows_across_read_boundaries() {
  let mut comparison = Validate {
    expected: PathBuf::new(),
    actual: PathBuf::new(),
    prefixes: None,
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
  let run = |v: &Validate| {
    v.compare(
      &x[..],
      &y[..],
      90000,
      Kernel::Auto.select().unwrap(),
      &mut Buffers::new(),
      None,
    )
  };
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
