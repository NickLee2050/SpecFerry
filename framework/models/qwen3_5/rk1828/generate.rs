//! Qwen3.5-0.8B fixed-head M1 generation for the six-group and packed packages.
#[path = "generate/graphs.rs"]
mod graphs;
#[path = "generate/report.rs"]
mod report;

use super::{GIB, STOPS, VOCABULARY, WIDTH};
use crate::runtime::{
  generation::{GenerationPolicy, Mode, Phase},
  package, Result,
};
use graphs::{Deployment, Model};
use report::{Profile, Request};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const USAGE: &str = concat!(
  "Usage: specferry_rk1828_qwen_generate DECODER_DEVICE DECODER_DIR ",
  "HEAD_DEVICE HEAD_DIR PROMPT_IDS MAX_NEW OUTPUT_DIR [FIXED_EMBEDDING_DIR] ",
  "[--packed] [--capacity 128|512|1024|2048] [--chat] [--independent-prompts] ",
  "[--repeats N] [--profile] [--single-row] [--direct-head]"
);

const TILE: usize = 128;
const SHARDS: usize = 8;

struct Options<'a> {
  device: &'a OsStr,
  root: &'a Path,
  head_device: &'a OsStr,
  head_root: &'a Path,
  request: &'a Path,
  maximum: usize,
  output: &'a Path,
  shards: Option<&'a Path>,
  packed: bool,
  capacity: usize,
  repeats: usize,
  chat: bool,
  independent: bool,
  profile: bool,
  single_row: bool,
  direct: bool,
}

fn positive(value: &OsStr) -> Result<usize> {
  let digits = value
    .to_str()
    .filter(|s| s.bytes().all(|b| b.is_ascii_digit()))
    .ok_or("Expected an unsigned integer")?;
  let n = digits.parse::<u32>()?;
  if n == 0 {
    return Err("Expected a positive integer".into());
  }
  Ok(n as usize)
}

impl<'a> Options<'a> {
  fn parse(args: &'a [OsString]) -> Result<Self> {
    let [device, root, head_device, head_root, request, maximum, output, flags @ ..] = args else {
      return Err(USAGE.into());
    };
    let mut options = Self {
      device,
      root: Path::new(root),
      head_device,
      head_root: Path::new(head_root),
      request: Path::new(request),
      maximum: positive(maximum)?,
      output: Path::new(output),
      shards: None,
      packed: false,
      capacity: 128,
      repeats: 1,
      chat: false,
      independent: false,
      profile: false,
      single_row: false,
      direct: false,
    };
    let mut flags = flags.iter().enumerate();
    while let Some((index, flag)) = flags.next() {
      let mut number = || positive(flags.next().ok_or("Missing argument")?.1);
      match flag.to_str() {
        Some("--packed") => options.packed = true,
        Some("--capacity") => options.capacity = number()?,
        Some("--repeats") => options.repeats = number()?,
        Some("--chat") => options.chat = true,
        Some("--independent-prompts") => options.independent = true,
        Some("--profile") => options.profile = true,
        Some("--single-row") => options.single_row = true,
        Some("--direct-head") => options.direct = true,
        _ if index == 0 && !flag.is_empty() && !flag.as_encoded_bytes().starts_with(b"-") => {
          options.shards = Some(Path::new(flag));
        }
        _ => return Err("Unknown option or missing argument".into()),
      }
    }
    if !matches!(options.capacity, 128 | 512 | 1024 | 2048)
      || (!options.packed && options.capacity != 128)
      || options.repeats > 64
      || (options.direct && (!options.packed || head_device != device))
      || (options.single_row && options.shards.is_some())
    {
      return Err("Invalid decoder capacity, placement or request options".into());
    }
    Ok(options)
  }

  fn embedding_paths(&self) -> Vec<PathBuf> {
    match self.shards {
      None => vec![self.root.join("embed")],
      Some(dir) => (0..SHARDS)
        .map(|i| dir.join(format!("embed-{i}")))
        .collect(),
    }
  }

  fn decoder_paths(&self) -> Vec<PathBuf> {
    if self.packed {
      vec![self.root.join("decoder")]
    } else {
      (0..6)
        .map(|i| self.root.join(format!("stage{i}")))
        .collect()
    }
  }

  fn check_constants(&self, embeddings: &[PathBuf], groups: &[PathBuf]) -> Result<()> {
    // Account for the host tile and the device copy even for single-row updates.
    let mut bytes = if self.shards.is_none() {
      (2 * TILE * WIDTH * 2) as u64
    } else {
      0
    };
    let paths = embeddings.iter().chain(groups).map(PathBuf::as_path);
    for path in paths.chain([self.head_root]) {
      let weights = fs::metadata(path.join("model.weight"))?;
      if !weights.is_file() || !(1..=GIB).contains(&weights.len()) {
        return Err(format!("Invalid RK1828 weights in {}", path.display()).into());
      }
      bytes += weights.len();
    }
    if bytes > if self.packed { GIB } else { 2 * GIB } {
      return Err("Qwen fixed-head constant budget exceeded".into());
    }
    Ok(())
  }

  fn policy(&self) -> Result<GenerationPolicy<'static>> {
    let stops = if self.chat { &STOPS[..] } else { &STOPS[..1] };
    GenerationPolicy::new(VOCABULARY as u32, stops, self.capacity)
  }
}

fn run(
  model: &mut Model<'_>,
  options: &Options<'_>,
  prompts: &[Vec<u32>],
  policy: GenerationPolicy<'_>,
) -> Result<()> {
  let single = prompts.len() == 1 && options.repeats == 1;
  for trial in 0..options.repeats {
    for (index, prompt) in prompts.iter().enumerate() {
      let mut prefill = Profile::new(options.profile);
      let mut decode = Profile::new(options.profile);
      let mut predictions = Vec::with_capacity(options.maximum.min(options.capacity));
      let mut prefill_end = None;
      let reset = Instant::now();
      model.reset()?;
      let preparation = reset.elapsed();
      let result = policy.run(
        prompt,
        Mode::Generate(options.maximum),
        0,
        |ids, offset, phase| {
          let profile = match phase {
            Phase::Prefill => &mut prefill,
            Phase::Decode => &mut decode,
          };
          for (row, &id) in ids.iter().enumerate() {
            model.consume(id as usize, offset + row, profile)?;
          }
          if phase == Phase::Prefill {
            prefill_end = Some(Instant::now());
          }
          let id = model.predict(profile)?;
          predictions.push(Instant::now());
          Ok(Some(id))
        },
      )?;
      let destination = if single {
        options.output.to_owned()
      } else {
        let path = options.output.join(format!("run-{trial}-{index}"));
        fs::create_dir(&path)?;
        path
      };
      // Avoid copying device state inside the request window or on later passes.
      if trial == 0 {
        model.snapshot(&destination)?;
      }
      Request {
        input: prompt.len(),
        result,
        preparation,
        prefill_end: prefill_end.ok_or("Missing prefill")?,
        predictions,
        prefill,
        decode,
      }
      .write(&destination, options, index + 1, trial + 1)?;
    }
  }
  Ok(())
}

pub fn generate(args: &[OsString]) -> Result<()> {
  let options = Options::parse(args)?;
  let prompts = package::requests(options.request)?;
  if prompts.len() > 64 || (!options.independent && prompts.len() != 1) {
    return Err(
      "Expected 1..64 request lines, multiple prompts require --independent-prompts".into(),
    );
  }
  let policy = options.policy()?;
  for prompt in &prompts {
    policy.validate(prompt, Mode::Generate(options.maximum))?;
  }
  let embeddings = options.embedding_paths();
  let groups = options.decoder_paths();
  options.check_constants(&embeddings, &groups)?;
  fs::create_dir(options.output)?;
  let graphs = Deployment::open(&options, &embeddings, &groups)?;
  let result = Model::bind(&graphs, &options)
    .and_then(|mut model| run(&mut model, &options, &prompts, policy));
  let closed = graphs.close();
  match (result, closed) {
    (Err(error), Err(release)) => Err(format!("{error}, graph release failed: {release}").into()),
    (result, closed) => result.and(closed),
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn arguments(flags: &str) -> Vec<OsString> {
    format!("card root card head ids 4294967295 out {flags}")
      .split_ascii_whitespace()
      .map(OsString::from)
      .collect()
  }

  #[test]
  fn six_groups_preserve_the_checkpoint_and_declared_limits() {
    let args = arguments("");
    let default = Options::parse(&args).unwrap();
    assert_eq!(default.decoder_paths().len(), 6);
    assert_eq!(default.embedding_paths(), [Path::new("root/embed")]);
    assert_eq!(default.maximum, u32::MAX as usize);
    assert_eq!(default.policy().unwrap().capacity(), 128);
    for cap in [128, 512, 1024, 2048] {
      let args = arguments(&format!(
        "shards --packed --capacity {cap} --chat --repeats 64"
      ));
      let packed = Options::parse(&args).unwrap();
      assert_eq!(packed.embedding_paths().len(), 8);
      assert_eq!(packed.decoder_paths(), [Path::new("root/decoder")]);
      assert_eq!(packed.policy().unwrap().capacity(), cap);
      assert_eq!(packed.repeats, 64);
    }
  }

  #[test]
  fn rejects_ambiguous_placement_and_partial_numbers() {
    for flags in [
      "--direct-head",
      "--packed --capacity 256",
      "--capacity 512",
      "--repeats 65",
      "--repeats 0",
      "--repeats +1",
      "--repeats 2x",
      "--repeats 4294967296",
      "--repeats",
      "--capacity",
      "shards --single-row",
      "--packed shards",
      "--extra",
    ] {
      assert!(Options::parse(&arguments(flags)).is_err(), "{flags}");
    }
    let mut args = arguments("--packed --direct-head");
    args[2] = "other".into();
    assert!(Options::parse(&args).is_err());
  }
}
