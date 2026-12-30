//! One host process per replay. Each layer sends a mode line, FP32 tensors
//! (space-separated dimensions, newline, little-endian data), then reads JSON.
use specferry_inference::{fp16, main_entry, Result};
use std::io::{self, BufRead, Write};

// Only the serial CPU recurrence is used here. No SDK or device.
#[allow(dead_code)]
#[path = "../../framework/models/qwen4/rk1828/ops/delta/native.rs"]
mod delta;

fn line(input: &mut impl BufRead) -> Result<String> {
  let mut text = String::new();
  if input.read_line(&mut text)? == 0 || !text.ends_with('\n') || text.len() > 128 {
    return Err("Missing or invalid tensor header".into());
  }
  text.pop();
  Ok(text)
}

fn shape(input: &mut impl BufRead) -> Result<Vec<usize>> {
  let dims: Vec<usize> = line(input)?
    .split_whitespace()
    .map(str::parse)
    .collect::<std::result::Result<_, _>>()?;
  if !(1..=4).contains(&dims.len()) || dims.contains(&0) {
    return Err(format!("Invalid tensor dimensions {dims:?}").into());
  }
  Ok(dims)
}

// Stream the reference directly into the comparison. Only the candidate is retained.
fn values(input: &mut impl BufRead, dims: &[usize], mut visit: impl FnMut(f32)) -> Result<()> {
  let mut count = dims
    .iter()
    .try_fold(1usize, |n, d| n.checked_mul(*d))
    .filter(|&n| n <= 1 << 28)
    .ok_or("Invalid tensor length")?;
  let mut buffer = [0; 65536];
  while count != 0 {
    let size = count.min(buffer.len() / 4);
    input.read_exact(&mut buffer[..4 * size])?;
    for bytes in buffer[..4 * size].chunks_exact(4) {
      let value = f32::from_le_bytes(bytes.try_into().unwrap());
      if !value.is_finite() {
        return Err("Nonfinite FP32 input".into());
      }
      visit(value);
    }
    count -= size;
  }
  Ok(())
}

fn tensor(input: &mut impl BufRead, dims: &[usize]) -> Result<Vec<f32>> {
  if shape(input)? != dims {
    return Err(format!("Expected tensor shape {dims:?}").into());
  }
  let mut data = Vec::new();
  values(input, dims, |v| data.push(v))?;
  Ok(data)
}

fn check(input: &mut impl BufRead, name: &str, dims: &[usize], data: &[f32]) -> Result<String> {
  if shape(input)? != dims {
    return Err(format!("Expected {name} shape {dims:?}").into());
  }
  let (mut err, mut norm, mut peak) = (0., 0., 0f64);
  let mut i = 0;
  values(input, dims, |reference| {
    let diff = f64::from(data[i]) - f64::from(reference);
    i += 1;
    err += diff * diff;
    norm += f64::from(reference).powi(2);
    peak = peak.max(diff.abs());
  })?;
  let relative = err.sqrt() / norm.sqrt().max(1e-8);
  if !relative.is_finite() || (relative > 1e-4 && peak > 1e-5) {
    return Err(format!("{name} relative L2 {relative}, max abs {peak}").into());
  }
  Ok(format!(
    r#""{name}":{{"relative_l2":{relative},"max_abs":{peak}}}"#
  ))
}

fn pair(input: &mut impl BufRead, name: &str, count: usize, axis: usize) -> Result<String> {
  let dims = shape(input)?;
  if dims.get(axis) != Some(&count) || dims[0] != 1 {
    return Err(format!("Invalid {name} shape {dims:?}").into());
  }
  let mut data = Vec::new();
  values(input, &dims, |v| data.push(v))?;
  check(input, name, &dims, &data)
}

fn replay(
  input: &mut impl BufRead,
  out: &mut impl Write,
  count: usize,
  layer: usize,
) -> Result<()> {
  let mut mode = line(input)?;
  if mode == "ple" {
    pair(input, "ple", count, 1)?;
    mode = line(input)?;
  }
  let mut metrics = vec![];
  match mode.as_str() {
    "delta" => {
      let mut state = delta::DeltaM1::qwen35_9b(&tensor(input, &[32960])?)?;
      let mut mixed = vec![0.; count * 4096];
      for row in mixed.chunks_exact_mut(4096) {
        state.advance(&tensor(input, &[1, 1, 12352])?, row)?;
      }
      let (conv, recurrent) = state.snapshot()?;
      metrics.push(check(input, "convolution", &[1, 8192, 4], &conv)?);
      metrics.push(check(input, "recurrence", &[1, 32, 128, 128], &recurrent)?);
      for value in mixed {
        out.write_all(&value.to_le_bytes())?;
      }
      out.flush()?;
    }
    "kv" => {
      metrics.push(pair(input, "key", count, 2)?);
      metrics.push(pair(input, "value", count, 2)?);
    }
    "shared" => {}
    _ => return Err(format!("Unexpected layer mode {mode}").into()),
  }
  metrics.push(pair(input, "hidden", count, 1)?);
  writeln!(
    out,
    r#"{{"layer":{layer},"tokens":{count},{}}}"#,
    metrics.join(",")
  )?;
  Ok(out.flush()?)
}

fn main() -> std::process::ExitCode {
  main_entry("specferry_rk1828_dense_reference ROWS LAYER...", |args| {
    let [rows, layers @ ..] = args else {
      return Err("Expected a row count and layer list".into());
    };
    let rows: usize = rows.to_str().ok_or("Invalid row count")?.parse()?;
    if !(1..=512).contains(&rows) || layers.is_empty() {
      return Err("Expected 1 to 512 rows and at least one layer".into());
    }
    let mut input = io::stdin().lock();
    let mut output = io::BufWriter::new(io::stdout().lock());
    for layer in layers {
      let index = layer.to_str().ok_or("Invalid layer")?.parse()?;
      replay(&mut input, &mut output, rows, index).map_err(|e| format!("Layer {index}: {e}"))?;
    }
    if !input.fill_buf()?.is_empty() {
      return Err("Trailing data after final layer".into());
    }
    Ok(())
  })
}
