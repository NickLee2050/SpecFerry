//! Stream raw tensors in fixed-size blocks. Never load two full model outputs.
use crate::common::Report;
use clap::ValueEnum;
use serde_json::json;
use specferry_inference::{fp16, Result};
use std::{fs::File, io::Read, path::PathBuf};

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
  pub atol: f64,
  pub rtol: f64,
  pub bitwise: bool,
}

impl Validate {
  pub fn run(&self) -> Result<Report> {
    if [self.atol, self.rtol]
      .iter()
      .any(|v| !v.is_finite() || *v < 0.)
    {
      return Err("Expected finite nonnegative tolerances".into());
    }
    let mut expected = File::open(&self.expected)?;
    let mut actual = File::open(&self.actual)?;
    let mut remaining = expected.metadata()?.len();
    let width = self.dtype.width();
    if remaining == 0
      || remaining != actual.metadata()?.len()
      || remaining % width as u64 != 0
      || self.elements.is_some_and(|n| n != remaining / width as u64)
    {
      return Err("Empty, truncated or mismatched tensor sizes".into());
    }
    let (mut a, mut b) = (vec![0; 65536], vec![0; 65536]);
    let (mut index, mut failed, mut first, mut max_error) = (0u64, 0u64, None, 0f64);
    let (mut squared, mut norm, mut actual_norm, mut dot) = (0., 0., 0., 0.);
    while remaining > 0 {
      let n = remaining.min(a.len() as u64) as usize;
      expected.read_exact(&mut a[..n])?;
      actual.read_exact(&mut b[..n])?;
      for (x, y) in a[..n].chunks_exact(width).zip(b[..n].chunks_exact(width)) {
        let (reference, value) = (self.dtype.decode(x), self.dtype.decode(y));
        let err = (reference - value).abs();
        if !err.is_finite() {
          return Err(format!("Nonfinite difference at element {index}").into());
        }
        max_error = max_error.max(err);
        squared += err * err;
        norm += reference * reference;
        actual_norm += value * value;
        dot += reference * value;
        if (self.bitwise && x != y) || err > self.atol + self.rtol * reference.abs() {
          failed += 1;
          first.get_or_insert(index);
        }
        index += 1;
      }
      remaining -= n as u64;
    }
    let mut report = Report::new(&[]);
    report.summary = json!({"passed":failed==0,"elements":index,"failed_elements":failed,
      "relative_l2":(norm>0.).then(||squared.sqrt()/norm.sqrt()),
      "cosine":(norm>0.&&actual_norm>0.).then(||dot/norm.sqrt()/actual_norm.sqrt()),
      "first_failed_index":first,"max_abs_error":max_error,"atol":self.atol,"rtol":self.rtol,
      "bitwise":self.bitwise});
    if failed > 0 {
      report
        .errors
        .push(format!("{failed} tensor elements differ"));
    }
    Ok(report)
  }
}
