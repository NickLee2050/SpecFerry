use super::*;
use std::ffi::OsString;

pub const USAGE: &str = concat!(
  "Usage: specferry_rk1828_gemma_session [--local-e4b] DEVICE E4B_DIRECTORY PROMPT_IDS MAX_NEW\n",
  "       --local-e4b FIRST SECOND DIRECTORY PROMPT_IDS MAX_NEW\n",
  "       [--local-12b] FIRST SECOND DIRECTORY PROMPT_IDS MAX_NEW\n",
  "       --local-12b FIRST SECOND THIRD DIRECTORY PROMPT_IDS MAX_NEW\n",
  "       --local-12b FIRST SECOND [THIRD] DIRECTORY IDS --trace-stages REF\n",
  "       --local-14b FIRST SECOND THIRD FOURTH DIRECTORY PROMPT_IDS MAX_NEW\n",
  "       --local-14b FIRST SECOND THIRD FOURTH DIRECTORY IDS --trace-stages REF\n",
  "       --local-14b FIRST SECOND THIRD FOURTH DIRECTORY --replay-stages PLAN\n",
  "       --local-14b FIRST SECOND THIRD FOURTH DIRECTORY IDS --compare-chunks OUTPUT\n",
  "       Append --chunks N,N,... to select distinct prompt split sizes from 1 to 128.\n",
  "       --probe-moe DEVICE DIRECTORY LAYER OUTPUT_DIRECTORY\n",
  "Append --progress FILE for provisional results or ",
  "--request-caps N,N,... for per-request limits. ",
  "Replace PROMPT_IDS MAX_NEW with ",
  "--inspect-config for a supervised configuration query without generation."
);
const VOCAB: u32 = 262144;

fn package<'a>(
  root: &Path,
  device: &'a OsStr,
  capacity: usize,
  index: Option<usize>,
) -> Result<Package<'a>> {
  let dir = index.map_or_else(|| root.to_owned(), |i| root.join(format!("seg{i}")));
  let (model, count, total) = if let Some(i) = index {
    let models = ["gemma-4-12b-it-40960_seg0.rknn", "gemma-4-12b-it_seg1.rknn"];
    (root.join(models[i]), 7, [3547235328, 3617473024][i])
  } else {
    (root.join("llm_gemma-4-e4b-it-16384.rknn"), 6, 3000512512)
  };
  let parts = (0..count)
    .map(|i| dir.join(format!("weights-{i}")))
    .collect();
  Ok(Package {
    device,
    model,
    weights: Weights::Stream(parts, total),
    external: Some(inputs::Tables::gemma(
      &dir,
      root,
      capacity,
      index.is_none(),
    )?),
  })
}

pub fn run(args: &[OsString]) -> Result<()> {
  if let [flag, device, root, layer, out] = args {
    if flag == "--probe-moe" {
      return probe(device, Path::new(root), layer, Path::new(out));
    }
  }
  let start = Instant::now();
  let (args, options) = RequestOptions::split(args)?;
  let (args, chunks) = match args {
    [rest @ .., flag, values] if flag == "--chunks" => {
      if rest.len() != 9 || rest[0] != "--local-14b" || rest[7] != "--compare-chunks" {
        return Err(USAGE.into());
      }
      let mut chunks = Vec::new();
      for value in values.to_str().ok_or(USAGE)?.split(',') {
        let n = value.parse::<usize>()?;
        if !(1..=128).contains(&n) || chunks.contains(&n) {
          return Err(USAGE.into());
        }
        chunks.push(n);
      }
      (rest, chunks)
    }
    _ => (args, vec![128, 64, 16, 1, 127]),
  };
  let (args, trace) = match args {
    [rest @ .., flag, path]
      if (rest.len() == 7
        && rest[0] == "--local-14b"
        && (flag == "--trace-stages" || flag == "--compare-chunks"))
        || (matches!(rest.len(), 5 | 6)
          && rest[0] == "--local-12b"
          && flag == "--trace-stages") =>
    {
      (&args[..args.len() - 1], Some(Path::new(path)))
    }
    _ => (args, None),
  };
  let (args, progress) = match args {
    [rest @ .., flag, path] if flag == "--progress" => (rest, Some(path.as_os_str())),
    _ => (args, None),
  };
  let local = match args.first().and_then(|s| s.to_str()) {
    Some("--local-14b") => Some("gemma4-14b"),
    Some("--local-12b") => Some("gemma4-12b"),
    Some("--local-e4b") => Some("gemma4-e4b"),
    _ => None,
  };
  let (devices, root, request) = match &args[local.is_some() as usize..] {
    [devices @ .., root, flag] if flag == "--inspect-config" && progress.is_none() => {
      (devices, root, None)
    }
    [devices @ .., root, ids, limit] => (devices, root, Some((ids, limit))),
    _ => return Err(USAGE.into()),
  };
  let root = Path::new(root);
  let manifest = local
    .map(|family| inputs::Manifest::open(root, family))
    .transpose()?;
  match &manifest {
    Some(package) if package.segments() != devices.len() => return Err(USAGE.into()),
    None if !matches!(devices.len(), 1 | 2) => return Err(USAGE.into()),
    _ => {}
  }
  let segmented = devices.len() > 1;
  let capacity = manifest
    .as_ref()
    .map_or(if segmented { 40960 } else { 16384 }, |m| m.capacity);
  let (width, name) = if local == Some("gemma4-e4b") || !segmented {
    (2560, "gemma-4-e4b-it.embed.bin")
  } else if devices.len() == 4 {
    (2816, "gemma-4-14b.embed.bin")
  } else {
    (3840, "gemma-4-12b-it.embed.bin")
  };
  let spec = Model {
    vocabulary: VOCAB,
    bos: Some(2),
    width,
    capacity,
    linefeed: 107,
    stops: &[1, 106, 50],
    embedding: root.join(name),
  };
  let packages = devices
    .iter()
    .enumerate()
    .map(|(i, device)| match &manifest {
      Some(local) => local.package(root, device, i),
      None => package(root, device, capacity, segmented.then_some(i)),
    })
    .collect::<Result<Vec<_>>>()?;
  let Some((ids, limit)) = request else {
    return spec.inspect(&packages);
  };
  if ids == "--replay-stages" && local == Some("gemma4-14b") && packages.len() == 4 {
    return engine::replay::run(&spec, &packages, Path::new(limit));
  }
  if let Some(dir) = trace {
    let mut prompts = spec.requests(ids)?;
    if prompts.len() != 1 || prompts[0].len() != 128 || prompts[0][0] != 2 {
      return Err("Expected one 128-token BOS prompt".into());
    }
    spec.validate_packages(&packages)?;
    if limit == "--compare-chunks" {
      return compare_chunks(&spec, &packages, &mut prompts[0], dir, &chunks);
    }
    let boundaries = packages
      .len()
      .checked_sub(1)
      .filter(|n| *n > 0)
      .ok_or(USAGE)?;
    let mut reference = Vec::with_capacity(boundaries);
    for i in 0..boundaries {
      let data = fs::read(dir.join(format!("seg{i}.f16")))?;
      if data.len() != 128 * width as usize * 2 {
        return Err("Invalid reference length".into());
      }
      let row: Vec<_> = data
        .chunks_exact(2)
        .map(|v| u16::from_le_bytes([v[0], v[1]]))
        .collect();
      if row.iter().any(|x| x & 0x7c00 == 0x7c00) {
        return Err("Nonfinite reference".into());
      }
      reference.push(row);
    }
    let table = Embedding::open(&spec.embedding, VOCAB, width as usize * 2)?;
    let mut stages = Vec::new();
    for (i, package) in packages.iter().enumerate() {
      stages.push(Stage::open(&spec, package, &table, true, i < boundaries)?);
    }
    for (name, input) in [
      ("chain", None),
      ("isolated", Some(reference.as_mut_slice())),
    ] {
      if input.is_some() {
        for stage in &stages {
          stage.reset()?;
        }
      }
      let out = dir.join(name);
      fs::create_dir(&out)?;
      stages[boundaries].trace_bucket(
        &stages[..boundaries],
        &spec,
        &mut prompts[0],
        input,
        &out,
      )?;
    }
    for stage in stages.iter_mut().rev() {
      stage.close()?;
    }
    return Ok(());
  }
  spec.run(
    &packages,
    &mut spec.requests(ids)?,
    positive(limit)?,
    options,
    1,
    Some((progress, start)),
  )
}

fn compare_chunks(
  spec: &Model,
  packages: &[Package],
  prompt: &mut [u32],
  dir: &Path,
  chunks: &[usize],
) -> Result<()> {
  let table = Embedding::open(&spec.embedding, VOCAB, spec.width as usize * 2)?;
  let mut stages = Vec::new();
  for (i, package) in packages.iter().enumerate() {
    stages.push(Stage::open(spec, package, &table, true, i < 3)?);
  }
  let width = spec.width as usize;
  let len = prompt.len() * width;
  for (index, &chunk) in chunks.iter().enumerate() {
    if index != 0 {
      for stage in &stages {
        stage.reset()?;
      }
    }
    let mut states: Vec<_> = (0..3).map(|_| Vec::with_capacity(len)).collect();
    let tail = &stages[3];
    tail.prepare(16);
    let (result, start, wall) =
      tail.segmented(&stages[..3], spec, prompt, 16, Some((chunk, &mut states)))?;
    println!(
      "chunk={chunk} ttft_s={} wall_s={wall} ids={:?}",
      (result.first - start).as_secs_f64(),
      result.ids
    );
    let out = dir.join(format!("chunk{chunk}"));
    fs::create_dir(&out)?;
    for (i, state) in states.iter().enumerate() {
      if state.len() != len {
        return Err("Incomplete stage trace".into());
      }
      let bytes: Vec<_> = state.iter().flat_map(|v| v.to_le_bytes()).collect();
      File::create_new(out.join(format!("seg{i}.f16")))?.write_all(&bytes)?;
    }
  }
  for stage in stages.iter_mut().rev() {
    stage.close()?;
  }
  Ok(())
}

// Exercise lookup and intermediate embed input on identical rows. The caller
// compares both schedules to the unquantized layer and checks the continuation.
fn probe(device: &OsStr, root: &Path, layer: &OsStr, out: &Path) -> Result<()> {
  use crate::sdk::rknn3_llm_tensor;
  let width = match layer.to_str() {
    Some("0") => 256,
    Some("5") => 512,
    _ => return Err(USAGE.into()),
  };
  let spec = Model {
    width: 2816,
    // A standalone local layer reports its sliding window, even with 2048 RoPE positions.
    capacity: if width == 256 { 1024 } else { 2048 },
    bos: Some(2),
    linefeed: 107,
    stops: &[1, 106, 50],
    vocabulary: VOCAB,
    embedding: root.join("input.f16"),
  };
  let package = Package {
    device,
    model: root.join("block.rknn"),
    weights: Weights::File(root.join("block.weight")),
    external: Some(inputs::Tables::read(
      root,
      2048,
      &inputs::ROTARY_PORTS,
      &[width, width],
      None,
    )?),
  };
  spec.validate(&package.weights)?;
  let stride = spec.width as usize;
  let table = Embedding::open(&spec.embedding, 129, 2 * stride)?;
  let mut data: Vec<u16> = fs::read(&spec.embedding)?
    .chunks_exact(2)
    .map(|v| u16::from_le_bytes([v[0], v[1]]))
    .collect();
  let mut stage = Stage::open(&spec, &package, &table, true, true)?;
  config::inspect(&stage, 0, &spec)?;
  let rows = stage.bucket();
  let mut ids: Vec<i32> = (0..129).collect();
  for (name, chunks) in [
    ("lookup", &[rows, 1][..]),
    ("embed", &[rows / 2, rows / 2, 1][..]),
  ] {
    if name == "embed" {
      stage.reset()?
    }
    let mut file = File::create_new(out.join(name))?;
    let mut offset = 0;
    for &rows in chunks {
      let mut input = rknn3_llm_tensor {
        n_tokens: rows as u64,
        ..Default::default()
      };
      if name == "lookup" {
        input.tokens = ids[offset..].as_mut_ptr()
      } else {
        input.embed = data[offset * stride..].as_mut_ptr().cast()
      }
      let start = Instant::now();
      let hidden = stage.forward(input, spec.width)?;
      println!(
        "mode={name} rows={rows} ms={:.3}",
        start.elapsed().as_secs_f64() * 1e3
      );
      let bytes: Vec<_> = hidden.data[..rows * stride]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
      file.write_all(&bytes)?;
      offset += rows;
    }
  }
  stage.close()
}
