//! Compare paired-worker Qwen4 snapshots across capacities without opening a device.
mod qwen4_snapshot;

use qwen4_snapshot::{check_mask, read, words, HEADS, LANES, WIDTH};
use specferry_inference::{fp16, tensor};
use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str =
  "Usage: specferry_rk1828_qwen4_state REF_DIR REF_CAP TEST_DIR TEST_CAP INPUTS OUTPUTS";

#[derive(Default)]
struct Difference {
  elements: u64,
  changed: u64,
  peak: f64,
  squared: f64,
  norm: f64,
}

impl Difference {
  fn compare<T: Copy>(
    &mut self,
    left: &[T],
    right: &[T],
    decode: fn(T) -> f32,
  ) -> Result<(), String> {
    if left.len() != right.len() {
      return Err("Unequal live tensor lengths".into());
    }
    for (&a, &b) in left.iter().zip(right) {
      let (a, b) = (decode(a), decode(b));
      if !a.is_finite() || !b.is_finite() {
        return Err("Non-finite value in tensor comparison".into());
      }
      self.changed += u64::from(a.to_bits() != b.to_bits());
      let distance = (f64::from(a) - f64::from(b)).abs();
      self.peak = self.peak.max(distance);
      self.squared += distance * distance;
      self.norm += f64::from(a) * f64::from(a);
    }
    self.elements += left.len() as u64;
    Ok(())
  }

  fn relative_l2(&self) -> f64 {
    if self.squared == 0. {
      0.
    } else {
      (self.squared / self.norm).sqrt()
    }
  }
}

// Preserve the original six-significant-digit TSV, including scientific notation.
fn number(value: f64) -> String {
  let scientific = format!("{value:.5e}");
  let Some((mantissa, exponent)) = scientific.split_once('e') else {
    return scientific;
  };
  let exponent: i32 = exponent.parse().unwrap();
  let trim = |text: &str| text.trim_end_matches('0').trim_end_matches('.').to_owned();
  match exponent {
    -4..=4 => trim(&format!("{value:.*}", (5 - exponent) as usize)),
    5 => format!("{value:.0}"),
    _ => format!("{}e{exponent:+03}", trim(mantissa)),
  }
}

struct Snapshot<'a> {
  directory: &'a Path,
  capacity: usize,
}

impl Snapshot<'_> {
  fn attention(&self, key: &str, kind: &str, occupied: usize) -> Result<Vec<u16>, String> {
    let path = self.directory.join(key);
    if kind == "mask.f16" {
      let mut mask = words(&path, self.capacity * LANES)?;
      check_mask(&mask, self.capacity, occupied)
        .map_err(|e| format!("Invalid next-step mask at {key}: {e}"))?;
      mask.truncate(occupied * LANES);
      return Ok(mask);
    }
    if kind.starts_with("past-") {
      let mut rows = words(&path, (self.capacity - 1) * WIDTH * LANES)?;
      rows.truncate(occupied * WIDTH * LANES);
      return Ok(rows);
    }
    let data = words(&path, HEADS * self.capacity * WIDTH)?;
    Ok(present_rows(&data, self.capacity, occupied))
  }
}

fn present_rows(data: &[u16], capacity: usize, occupied: usize) -> Vec<u16> {
  // Each dense head puts the newly generated row in the last physical slot.
  let mut rows = Vec::with_capacity(HEADS * occupied * WIDTH);
  for head in data.chunks_exact(capacity * WIDTH) {
    rows.extend_from_slice(&head[..(occupied - 1) * WIDTH]);
    rows.extend_from_slice(&head[(capacity - 1) * WIDTH..]);
  }
  rows
}

type Results = BTreeMap<&'static str, Difference>;

fn compare(
  reference: Snapshot<'_>,
  actual: Snapshot<'_>,
  prompt: usize,
  outputs: usize,
) -> Result<Results, String> {
  let mut results = Results::new();
  let limit = reference.capacity.min(actual.capacity);
  for pos in 0..prompt + outputs - 1 {
    let occupied = pos + 1;
    let row = format!("pos-{pos:03}-");
    let mut half = |prefix: &str, kind, count| {
      let key = format!("{prefix}{kind}");
      let left = words(&reference.directory.join(&key), count)?;
      let right = words(&actual.directory.join(&key), count)?;
      results
        .entry(kind)
        .or_default()
        .compare(&left, &right, fp16::to_float)
    };
    for layer in (1..40).step_by(2) {
      half(&format!("{row}layer-{layer:02}-"), "hidden.f16", 8192)?;
    }
    if occupied < prompt {
      continue;
    }
    half(&row, "logits.f16", 248320)?;
    half(&row, "ple.f16", 73728)?;
    for layer in 0..40 {
      let prefix = format!("{row}layer-{layer:02}-");
      if layer % 4 == 3 {
        for kind in [
          "mask.f16",
          "past-k.f16",
          "past-v.f16",
          "present-k.f16",
          "present-v.f16",
        ] {
          if occupied == limit && !kind.starts_with("present-") {
            continue;
          }
          let key = format!("{prefix}{kind}");
          let left = reference.attention(&key, kind, occupied)?;
          let right = actual.attention(&key, kind, occupied)?;
          results
            .entry(kind)
            .or_default()
            .compare(&left, &right, fp16::to_float)?;
        }
      } else {
        for (kind, count) in [("convolution.f32", 32768), ("recurrent.f32", 524288)] {
          let key = format!("{prefix}{kind}");
          let left = read(&reference.directory.join(&key), count, tensor::read_f32)?;
          let right = read(&actual.directory.join(&key), count, tensor::read_f32)?;
          results
            .entry(kind)
            .or_default()
            .compare(&left, &right, |x| x)?;
        }
      }
    }
  }
  Ok(results)
}

fn positive(text: &OsStr, limit: usize) -> Result<usize, String> {
  text
    .to_str()
    .and_then(|s| s.trim_ascii_start().parse().ok())
    .filter(|n| (1..=limit).contains(n))
    .ok_or_else(|| "Invalid snapshot geometry".into())
}

fn run() -> specferry_inference::Result<ExitCode> {
  let args: Vec<_> = std::env::args_os().skip(1).collect();
  let [left, a, right, b, prompt, outputs] = args.as_slice() else {
    return Err(USAGE.into());
  };
  let reference = Snapshot {
    directory: Path::new(left),
    capacity: positive(a, 512)?,
  };
  let actual = Snapshot {
    directory: Path::new(right),
    capacity: positive(b, 512)?,
  };
  let limit = reference.capacity.min(actual.capacity);
  let prompt = positive(prompt, limit)?;
  let results = compare(
    reference,
    actual,
    prompt,
    positive(outputs, limit - prompt + 1)?,
  )?;
  let mut out = io::stdout().lock();
  writeln!(out, "tensor\telements\tchanged\tpeak\trelative_l2")?;
  let mut status = ExitCode::SUCCESS;
  for (kind, diff) in results {
    writeln!(
      out,
      "{kind}\t{}\t{}\t{}\t{}",
      diff.elements,
      diff.changed,
      number(diff.peak),
      number(diff.relative_l2())
    )?;
    if diff.changed != 0 {
      status = ExitCode::FAILURE;
    }
  }
  Ok(status)
}

fn main() -> ExitCode {
  run().unwrap_or_else(|error| {
    eprintln!("{error}");
    ExitCode::from(2)
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn bit_changes_and_distances_are_independent() {
    let mut diff = Difference::default();
    diff
      .compare(&[0, 0x3c00], &[0x8000, 0x4000], fp16::to_float)
      .unwrap();
    assert_eq!((diff.changed, diff.peak, diff.relative_l2()), (2, 1., 1.));
    assert!(diff.compare(&[f32::NAN], &[f32::NAN], |x| x).is_err());
    let mut diff = Difference::default();
    diff.compare(&[0], &[0x8000], fp16::to_float).unwrap();
    assert_eq!(diff.changed, 1);
    assert_eq!(diff.relative_l2(), 0.);
    diff.compare(&[0.], &[1.], |x| x).unwrap();
    assert_eq!(diff.relative_l2(), f64::INFINITY);
    diff.compare(&[1.], &[1.], |x| x).unwrap();
    assert_eq!((diff.changed, diff.peak, diff.relative_l2()), (2, 1., 1.));
    assert!(diff.compare(&[f32::NAN], &[0.], |x| x).is_err());
    assert!(diff.compare(&[0], &[0xfc00], fp16::to_float).is_err());
    assert!(diff.compare(&[1], &[], fp16::to_float).is_err());
  }

  #[test]
  fn present_heads_take_the_last_slot_and_only_live_history() {
    let data: Vec<_> = (0..8).flat_map(|i| [i; WIDTH]).collect();
    for (n, live) in [
      (1, vec![3, 7]),
      (2, vec![0, 3, 4, 7]),
      (4, (0..8).collect()),
    ] {
      let expected: Vec<_> = live.iter().flat_map(|&i| [i; WIDTH]).collect();
      assert_eq!(present_rows(&data, 4, n), expected);
    }
  }

  #[test]
  fn checks_unused_mask_rows_and_geometry() {
    let mut mask = vec![0; 4 * LANES];
    mask[2 * LANES] = 0xf0e2;
    check_mask(&mask, 4, 2).unwrap();
    assert!(check_mask(&mask, 4, 4).is_err());
    assert!(check_mask(&mask[..3 * LANES], 4, 2).is_err());
    mask[3 * LANES + 1] = 1;
    assert_eq!(
      check_mask(&mask, 4, 2).unwrap_err(),
      "Incorrect visibility at position 3"
    );
    for invalid in ["0", "513", "-1", "12x"] {
      assert!(positive(OsStr::new(invalid), 512).is_err());
    }
    assert_eq!(positive(OsStr::new("512"), 512).unwrap(), 512);
  }

  #[test]
  fn keeps_tsv_precision_and_exponents() {
    assert_eq!(number(10.), "10");
    assert_eq!(number(123450.), "123450");
    assert_eq!(number(1.23456789), "1.23457");
    assert_eq!(number(0.0001), "0.0001");
    assert_eq!(number(0.00001), "1e-05");
    assert_eq!(number(1234567.), "1.23457e+06");
  }
}
