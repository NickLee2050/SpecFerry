//! Diagnostic teacher forcing. Each line specifies output, reference directory,
//! input chunk lengths, first sampled prefix length, and the boundary to replace.
//! Never use a replay (including the native control) for generation timing.
use super::*;
use std::ffi::{c_char, c_void};

struct Scores {
  values: Vec<u16>,
  picked: Option<usize>,
}

fn greedy(values: &[u16]) -> Option<usize> {
  // Map IEEE binary16 bits to ascending order, breaking equal scores by lowest ID.
  let mut best = None;
  let mut peak = 0;
  for (i, &bits) in values.iter().enumerate() {
    if bits & 0x7fff >= 0x7c00 {
      continue;
    }
    let key = if bits & 0x8000 == 0 {
      bits | 0x8000
    } else {
      (!bits) + 1
    };
    if best.is_none() || key > peak {
      peak = key;
      best = Some(i);
    }
  }
  best
}

unsafe extern "C" fn sample(user: *mut c_void, data: *mut float16, _: *mut c_char) -> i32 {
  if user.is_null() || data.is_null() || !data.cast::<u16>().is_aligned() {
    return -1;
  }
  let Ok(mut scores) = (&*user.cast::<Mutex<Scores>>()).lock() else {
    return -1;
  };
  if scores.picked.is_some() {
    return -1;
  }
  // The registered output must be a single, contiguous FP16 vocabulary row.
  let row = std::slice::from_raw_parts(data.cast::<u16>(), scores.values.len());
  scores.values.copy_from_slice(row);
  scores.picked = greedy(row);
  scores.picked.map_or(-1, |v| v as i32)
}

struct Case {
  output: PathBuf,
  tokens: Vec<u32>,
  chunks: Vec<usize>,
  sample_after: usize,
  inputs: Vec<Option<Vec<u16>>>,
}

fn load(spec: &Model, count: usize, path: &Path, line: &str) -> Result<Case> {
  let fields = line.split_whitespace().collect::<Vec<_>>();
  let [name, source, sizes, at, replace] = fields[..] else {
    return Err("Expected NAME SOURCE ROWS SAMPLE_AFTER BOUNDARY".into());
  };
  let root = path.parent().ok_or("Missing replay directory")?;
  for s in [name, source] {
    if !s
      .bytes()
      .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
      return Err("Invalid replay label".into());
    }
  }
  let output = root.join(name);
  let source = root.join(source);
  let chunks = sizes
    .split(',')
    .map(str::parse)
    .collect::<std::result::Result<Vec<usize>, _>>()?;
  let sample_after = at.parse()?;
  let mut rows = 0;
  if output.exists()
    || chunks.len() > spec.capacity
    || chunks.iter().any(|&n| {
      rows += n.min(BUCKET as usize);
      !(1..=BUCKET as usize).contains(&n)
    })
    || !(1..=rows).contains(&sample_after)
  {
    return Err("Invalid replay extent or existing output".into());
  }
  let mut ids = spec.requests(source.join("tokens.ids").as_os_str())?;
  if ids.len() != 1 || ids[0].len() < rows {
    return Err("Incomplete teacher-forcing input".into());
  }
  let tokens = ids.remove(0);
  let target = match replace {
    "none" | "all" => None,
    _ => Some(replace.parse::<usize>()?),
  };
  if target.is_some_and(|i| i >= count) {
    return Err("Invalid reference boundary".into());
  }
  let mut inputs = Vec::new();
  for i in 0..count {
    let state = if replace == "all" || target == Some(i) {
      let bytes = fs::read(source.join(format!("seg{i}.f16")))?;
      if bytes.len() != tokens.len() * (spec.width as usize) * 2 {
        return Err("Reference state length mismatch".into());
      }
      let values = bytes
        .chunks_exact(2)
        .map(|v| u16::from_le_bytes([v[0], v[1]]))
        .collect::<Vec<_>>();
      if values.iter().any(|v| v & 0x7c00 == 0x7c00) {
        return Err("Nonfinite reference state".into());
      }
      Some(values)
    } else {
      None
    };
    inputs.push(state);
  }
  Ok(Case {
    output,
    tokens,
    chunks,
    sample_after,
    inputs,
  })
}

fn record(file: &mut File, values: &[u16]) -> Result<()> {
  let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
  file.write_all(&bytes)?;
  Ok(())
}

fn replay(spec: &Model, stages: &[Stage], scores: &Mutex<Scores>, case: Case) -> Result<()> {
  let Case {
    output,
    mut tokens,
    chunks,
    sample_after,
    inputs,
  } = case;
  let (tail, heads) = stages.split_last().ok_or("Missing tail")?;
  let width = spec.width as usize;
  fs::create_dir(&output)?;
  let mut files = (0..heads.len())
    .map(|i| File::create_new(output.join(format!("seg{i}.f16"))))
    .collect::<std::io::Result<Vec<_>>>()?;
  let mut state = File::create_new(output.join("steps.tsv"))?;
  writeln!(
    state,
    "start\trows\tstage\ttotal\treuse\tinput\toutput\tpick"
  )?;
  let mut pos = 0;
  for n in chunks {
    let end = pos + n;
    let capture = end >= sample_after;
    tail.prepare(1);
    forward_chain(
      heads.len(),
      &mut tokens[pos..end],
      spec.width,
      |i, input| {
        let mut hidden = heads[i].forward(input, spec.width)?;
        let data = &mut hidden.data[..n * width];
        record(&mut files[i], data)?;
        if let Some(reference) = &inputs[i] {
          data.copy_from_slice(&reference[pos * width..end * width]);
        }
        Ok(hidden)
      },
      |input, hidden, ids| {
        tail.run_tail(
          input,
          hidden,
          ids,
          pos,
          &mut rknn3_llm_infer_param {
            keep_history: 1,
            max_new_tokens: 1,
            prefill_only: true,
            disable_sampling: !capture,
            ..Default::default()
          },
        )
      },
    )?;
    let result = tail.take_result();
    if let Some(reason) = result.failure {
      return Err(reason.into());
    }
    let mut row = scores.lock().map_err(|_| "Sampling lock failed")?;
    let picked = row.picked.take();
    if picked.is_some() != capture {
      return Err("Unexpected sampling callback count".into());
    }
    if let Some(id) = picked {
      record(
        &mut File::create_new(output.join(format!("prefix{end}.f16")))?,
        &row.values,
      )?;
      println!(
        "case={} rows={end} picked={id} result={:?}",
        output.display(),
        result.ids
      );
    }
    for (i, stage) in stages.iter().enumerate() {
      let s = stage.state()?;
      writeln!(
        state,
        "{pos}\t{n}\t{i}\t{}\t{}\t{}\t{}\t{:?}",
        s.n_total_tokens, s.n_reuse_tokens, s.n_input_tokens, s.n_output_tokens, picked
      )?;
    }
    pos = end;
  }
  Ok(())
}

pub(in crate::session) fn run(spec: &Model, packages: &[Package], path: &Path) -> Result<()> {
  spec.validate_packages(packages)?;
  let plan = fs::read_to_string(path)?;
  let mut cases = Vec::new();
  for line in plan
    .lines()
    .filter(|s| !s.trim().is_empty() && !s.starts_with('#'))
  {
    let case = load(spec, packages.len() - 1, path, line)?;
    if cases.len() >= 32 || cases.iter().any(|c: &Case| c.output == case.output) {
      return Err("Duplicate replay label or too many cases".into());
    }
    cases.push(case);
  }
  if cases.is_empty() {
    return Err("No replay cases".into());
  }
  let table = Embedding::open(&spec.embedding, spec.vocabulary, spec.width as usize * 2)?;
  let scores = Mutex::new(Scores {
    values: vec![0; spec.vocabulary as usize],
    picked: None,
  });
  let mut stages = Vec::new();
  for (i, p) in packages.iter().enumerate() {
    stages.push(Stage::open(spec, p, &table, true, i + 1 < packages.len())?);
  }
  let tail = stages.last_mut().ok_or("Missing tail")?;
  let mut out = rknn3_tensor_attr::default();
  tail.query(RKNN3_QUERY_OUTPUT_ATTR, &mut out)?;
  if out.dtype != RKNN3_TENSOR_FLOAT16
    || out.n_dims != 3
    || out.shape[..3] != [1, 1, spec.vocabulary]
    || out.aligned_size != spec.vocabulary as u64 * 2
  {
    return Err("Expected single FP16 vocabulary output".into());
  }
  tail.callbacks.sampling_callback = Some(sample);
  tail.callbacks.sampling_userdata = userdata(&scores);
  check(
    unsafe { rknn3_session_set_callback(tail.handle, &mut *tail.callbacks) },
    "set sampler",
  )?;
  for (i, case) in cases.into_iter().enumerate() {
    if i > 0 {
      for stage in &stages {
        stage.reset()?;
      }
    }
    replay(spec, &stages, &scores, case)?;
  }
  for stage in stages.iter_mut().rev() {
    stage.close()?;
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::greedy;
  #[test]
  fn binary16_rank_and_ties() {
    assert_eq!(greedy(&[0xbc00, 0xc000, 0xb800, 0x7c00]), Some(2));
    assert_eq!(greedy(&[0x8000, 0, 0xb800]), Some(0));
    assert_eq!(greedy(&[0x8000, 1, 0x3c00, 0x3c00]), Some(2));
    assert_eq!(greedy(&[0x7e00]), None);
  }
}
