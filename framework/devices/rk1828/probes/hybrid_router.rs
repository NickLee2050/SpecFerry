//! Isolated routing measurements and complete Gemma4 layer replay.
use super::*;
use specferry_inference::fp16::to_float;
use specferry_rk1828::graph::TensorLayout::Undefined;
use specferry_rk1828::text::routing::{pack_updates, route, RoutedLayer};
use std::ffi::OsStr;

fn hidden(path: &Path, rows: u32) -> io::Result<Vec<u16>> {
  let raw = fs::read(path.join("hidden.f16"))?;
  if raw.len() != rows as usize * 2816 * 2 {
    return Err(io::Error::other("Wrong hidden size"));
  }
  Ok(
    raw
      .chunks_exact(2)
      .map(|v| u16::from_le_bytes([v[0], v[1]]))
      .collect(),
  )
}

pub fn measure(
  device: &OsStr,
  scores: &Path,
  experts: &Path,
  out: &Path,
) -> Result<(), Box<dyn Error>> {
  let (kind, n) = scores
    .file_name()
    .and_then(OsStr::to_str)
    .and_then(|s| s.split_once('-'))
    .ok_or("Expected scores graph")?;
  let rows: u32 = n.parse()?;
  if !matches!(kind, "scores1" | "scores8")
    || !matches!(rows, 1 | 16 | 128)
    || experts.file_name() != Some(OsStr::new(&format!("fixed-{rows}")))
  {
    return Err("Wrong routing pair".into());
  }
  let x = hidden(scores, rows)?;
  let h = hidden(experts, rows)?;
  let raw = fs::read(scores.join("scale.f32"))?;
  let scale: Vec<_> = raw
    .chunks_exact(4)
    .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
    .collect();
  if raw.len() != 256 || !scale.iter().all(|x| x.is_finite()) {
    return Err("Invalid expert scaling".into());
  }
  let a = Graph::open(device, scores, 1, 1, 0)?;
  let b = Graph::open(device, experts, 2, 1, 0)?;
  if a.core_mask() != (if kind == "scores1" { 1 } else { 255 }) || b.core_mask() != 255 {
    return Err("Wrong core mask".into());
  }
  let input = a.bind_fp16_tensor("hidden", false, Undefined, &[rows, 2816])?;
  let prob = a.bind_fp16_tensor("result", true, Undefined, &[rows, 64])?;
  let hidden = b.bind_fp16_tensor("hidden", false, Undefined, &[rows, 2816])?;
  let scales = b.bind_fp16_tensor("scales", false, Undefined, &[rows, 64])?;
  let result = b.bind_fp16_tensor("result", true, Undefined, &[rows, 2816])?;
  let mut p = vec![0; rows as usize * 64];
  let mut w = vec![0; p.len()];
  let mut y = vec![0; x.len()];
  let mut first = None;
  println!("iteration,inputs_ns,scores_ns,read_ns,cpu_ns,write_ns,experts_ns,output_ns,total_ns");
  for i in 0..=7 {
    let start = Instant::now();
    input.write(&x)?;
    hidden.write(&h)?;
    let t1 = Instant::now();
    a.run()?;
    let t2 = Instant::now();
    prob.read(&mut p)?;
    let t3 = Instant::now();
    route(&p, &scale, &mut w)?;
    let t4 = Instant::now();
    scales.write(&w)?;
    let t5 = Instant::now();
    b.run()?;
    let t6 = Instant::now();
    result.read(&mut y)?;
    let end = Instant::now();
    if !y.iter().all(|&v| to_float(v).is_finite()) {
      return Err("Nonfinite output".into());
    }
    match &first {
      None => first = Some((w.clone(), y.clone())),
      Some((weights, output)) if weights != &w || output != &y => {
        return Err("Unstable replay".into())
      }
      _ => {}
    }
    print!("{i}");
    for d in [
      t1 - start,
      t2 - t1,
      t3 - t2,
      t4 - t3,
      t5 - t4,
      t6 - t5,
      end - t6,
      end - start,
    ] {
      print!(",{}", d.as_nanos())
    }
    println!();
  }
  b.close()?;
  a.close()?;
  for (name, data) in [("output", y), ("scales", w), ("scores", p)] {
    save_results(
      &out.join(name),
      &data
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>(),
    )?;
  }
  Ok(())
}

pub fn layer(
  device: &OsStr,
  root: &Path,
  prompt: Option<&Path>,
  out: &Path,
  compare_relay: bool,
) -> Result<(), Box<dyn Error>> {
  let shape = fs::read_to_string(root.join("shape"))?;
  let (heads, dim, m): (usize, usize, usize) = match shape.trim() {
    "0 16" => (8, 256, 16),
    "5 16" => (2, 512, 16),
    "0 128" => (8, 256, 128),
    "5 128" => (2, 512, 128),
    _ => return Err("Expected a verified C512 M16/M128 local or full layer".into()),
  };
  let cols = 2816 + 2 * dim + 512;
  let rows = m as u32;
  let tokens = if prompt.is_some() { 129 } else { m };
  let first = fs::read(root.join("bundle.f16"))?;
  let raw = if let Some(file) = prompt {
    fs::read(file)?
  } else {
    first.clone()
  };
  if first.len() != m * cols * 2
    || !raw.starts_with(&first)
    || raw.len() != tokens.div_ceil(m) * m * cols * 2
  {
    return Err("Invalid chunk input or first block mismatch".into());
  }
  let bundles: Vec<_> = raw
    .chunks_exact(2)
    .map(|b| u16::from_le_bytes([b[0], b[1]]))
    .collect();
  if bundles.iter().any(|&v| !to_float(v).is_finite()) {
    return Err("Invalid bundle".into());
  }
  let bytes: [u8; 256] = fs::read(root.join("scale.f32"))?
    .try_into()
    .map_err(|_| "Invalid scales")?;
  let scale =
    std::array::from_fn(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()));
  let a = Graph::open(device, &root.join("attention"), 2, 3, 0)?;
  let b = Graph::open(device, &root.join("ffn"), 2, 1, 0)?;
  let mut layer = RoutedLayer::new(&a, &b, m, scale)?;
  let input = a.bind_fp16_tensor("bundle", false, Undefined, &[1, rows, cols as u32])?;
  let history = a.bind_fp16_tensor(
    "history",
    false,
    specferry_rk1828::graph::TensorLayout::Nc1hwc2,
    &[1, 1, 512 - rows, dim as u32, 16],
  )?;
  let width = heads * dim * 2;
  let update = a.bind_fp16_tensor("kv", true, Undefined, &[1, rows, width as u32])?;
  let output = b.bind_fp16_tensor("result", true, Undefined, &[rows, 2816])?;
  let mut kv = vec![0; m * width];
  let mut y = vec![0; m * 2816];
  let stripe = m * dim * 16;
  let mut packed = vec![0; (512 - m) * dim * 16];
  let mut baseline = Vec::new();
  let mut relay = compare_relay.then(|| vec![0; m * 2816]);
  println!(
    "mode,iteration,position,valid,history_ns,input_ns,attention_ns,read_ns,cpu_ns,\
     write_ns,ffn_ns,output_ns,pack_ns,total_ns"
  );
  for i in 0..=if compare_relay { 6 } else { 3 } {
    for alternate in [i % 2 == 1, i % 2 == 0] {
      let ranged = compare_relay || alternate;
      if ranged && prompt.is_none() {
        continue;
      }
      packed.fill(0);
      for (index, bundle) in bundles.chunks_exact(m * cols).enumerate() {
        let pos = index * m;
        let valid = m.min(tokens - pos);
        let start = Instant::now();
        if pos == 0 {
          history.zero()?;
        } else if ranged {
          let end = index * stripe;
          history.write_range((end - stripe) * 2, &packed[end - stripe..end])?;
        } else {
          history.write(&packed)?;
        }
        let sent = Instant::now();
        input.write(bundle)?;
        let begin = Instant::now();
        let times = layer.execute_with_relay(if alternate {
          relay.as_deref_mut()
        } else {
          None
        })?;
        let done = Instant::now();
        update.read(&mut kv)?;
        output.read(&mut y)?;
        let read = Instant::now();
        if pos + m < tokens {
          pack_updates(&mut packed[index * stripe..][..stripe], &kv, heads, dim);
        }
        let end = Instant::now();
        if y.iter().chain(&kv).any(|&x| !to_float(x).is_finite()) {
          return Err("Nonfinite routed layer".into());
        }
        let tensors = [&y, &kv, &layer.weights, &layer.scores];
        if i == 0 && !alternate {
          baseline.push(tensors.map(|v| v.clone()));
        } else if tensors != baseline[index].each_ref() {
          return Err(format!("Routed output, KV or routing mismatch at {pos}").into());
        }
        let mode = match (compare_relay, alternate) {
          (true, true) => "host",
          (true, false) => "device",
          (false, true) => "range",
          (false, false) => "full",
        };
        print!(
          "{mode},{i},{pos},{valid},{},{}",
          (sent - start).as_nanos(),
          (begin - sent).as_nanos()
        );
        for time in times {
          print!(",{}", time.as_nanos());
        }
        println!(
          ",{},{},{}",
          (read - done).as_nanos(),
          (end - read).as_nanos(),
          (end - start).as_nanos()
        );
      }
    }
  }
  b.close()?;
  a.close()?;
  for (j, name) in ["output", "kv", "scales", "scores"].iter().enumerate() {
    let bytes = baseline
      .iter()
      .flat_map(|chunk| chunk[j].iter())
      .flat_map(|v| v.to_le_bytes())
      .collect::<Vec<_>>();
    save_results(&out.join(name), &bytes[..baseline[0][j].len() * 2])?;
    if prompt.is_some() {
      save_results(
        &out.join(format!("{name}.live")),
        &bytes[..tokens * baseline[0][j].len() / m * 2],
      )?;
    }
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;
  #[test]
  fn kv_rows_keep_zero_padding() {
    let mut dst = [0; 64];
    pack_updates(&mut dst, &[1, 2, 3, 4, 5, 6, 7, 8], 1, 2);
    assert_eq!(&dst[..3], &[1, 3, 0]);
    assert_eq!(&dst[48..51], &[6, 8, 0]);
  }
}
