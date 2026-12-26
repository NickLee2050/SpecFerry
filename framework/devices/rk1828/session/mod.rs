//! Greedy Session runners. The SDK owns execution and KV storage. Every independent
//! request after the first clears all stages before starting the generation clock.
mod callbacks;
mod config;
mod engine;
#[path = "../../../models/gemma4/rk1828/session.rs"]
pub mod gemma;
mod inputs;
#[path = "../../../models/qwen3_5/rk1828/session.rs"]
pub mod qwen;
#[path = "../../../models/qwen3_5/rk1828/segmented_session.rs"]
pub mod qwen_segmented;

use crate::runtime::{package::requests, Result};
use callbacks::{Embedding, Observation};
use engine::Stage;
use specferry_inference::metrics::decode_rate;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime};

struct Package<'a> {
  device: &'a OsStr,
  model: PathBuf,
  weights: Weights,
  external: Option<inputs::Tables>,
}

enum Weights {
  File(PathBuf),
  Stream(Vec<PathBuf>, u64),
}

struct Model {
  bos: Option<i32>,
  vocabulary: u32,
  width: u32,
  capacity: usize,
  linefeed: i32,
  stops: &'static [i32],
  embedding: PathBuf,
}

fn positive(value: &OsStr) -> Result<usize> {
  let n = value.to_str().ok_or("Invalid number")?.parse()?;
  if n == 0 {
    return Err("Expected positive integer".into());
  }
  Ok(n)
}

impl Model {
  fn validate_packages(&self, packages: &[Package]) -> Result<()> {
    if packages.is_empty()
      || packages
        .iter()
        .enumerate()
        .any(|(i, p)| packages[..i].iter().any(|q| p.device == q.device))
    {
      return Err("Distinct Session devices required".into());
    }
    for package in packages {
      self.validate(&package.weights)?;
    }
    Ok(())
  }

  fn inspect(&self, packages: &[Package]) -> Result<()> {
    self.validate_packages(packages)?;
    let table = Embedding::open(&self.embedding, self.vocabulary, self.width as usize * 2)?;
    for (index, package) in packages.iter().enumerate() {
      // Query each initialized model separately. No Session, callbacks or generation are needed.
      let mut stage = Stage::load(package, &table)?;
      let result = config::inspect(&stage, index, self);
      stage.close()?;
      result?;
    }
    Ok(())
  }

  fn requests(&self, path: &OsStr) -> Result<Vec<Vec<u32>>> {
    let ids = requests(Path::new(path))?;
    if ids.len() > 64
      || ids
        .iter()
        .any(|p| p.len() > self.capacity || p.iter().any(|&id| id >= self.vocabulary))
    {
      return Err("Invalid Session token, request count or length".into());
    }
    Ok(ids)
  }

  fn validate(&self, weights: &Weights) -> Result<()> {
    const LIMIT: u64 = 1 << 30;
    match weights {
      Weights::File(path) => {
        let len = fs::metadata(path)?.len();
        if len >= LIMIT || (LIMIT - len) < self.capacity as u64 * self.width as u64 * 2 {
          return Err("Session payload exceeds budget".into());
        }
      }
      Weights::Stream(parts, total) => {
        let mut remaining = *total;
        for part in parts {
          let size = fs::metadata(part)?.len();
          if size == 0 || size >= LIMIT || size > remaining {
            return Err("Invalid weight part".into());
          }
          remaining -= size;
        }
        if remaining != 0 {
          return Err("Incomplete Session weights".into());
        }
      }
    }
    Ok(())
  }

  fn run(
    &self,
    packages: &[Package],
    prompts: &mut [Vec<u32>],
    limit: usize,
    index: usize,
    host: Option<(Option<&OsStr>, Instant)>,
  ) -> Result<()> {
    let segmented = packages.len() > 1;
    let gemma = self.bos.is_some();
    self.validate_packages(packages)?;
    for prompt in prompts.iter() {
      if limit > self.capacity - prompt.len()
        || self
          .bos
          .is_some_and(|bos| prompt.first() != Some(&(bos as u32)))
      {
        return Err("Invalid generation limit or missing Gemma BOS".into());
      }
    }
    let host_setup = host
      .map(|(_, start)| start.elapsed().as_secs_f64())
      .unwrap_or_default();
    let mut file = host
      .and_then(|(path, _)| path)
      .map(|path| File::options().create_new(true).write(true).open(path))
      .transpose()?;
    let start = Instant::now();
    let table = Embedding::open(&self.embedding, self.vocabulary, self.width as usize * 2)?;
    let mut stages = Vec::new();
    for (i, package) in packages.iter().enumerate() {
      stages.push(Stage::open(
        self,
        package,
        &table,
        segmented,
        i + 1 < packages.len(),
      )?);
    }
    if segmented && stages[..stages.len() - 1].iter().any(|s| s.bucket() != 128) {
      return Err("Expected M128 intermediate stage".into());
    }
    let setup = start.elapsed().as_secs_f64();
    let mut records = String::new();
    for (i, prompt) in prompts.iter_mut().enumerate() {
      let tail = stages.last().unwrap();
      tail.prepare(limit);
      let reset = if i > 0 {
        let now = Instant::now();
        for stage in &stages {
          stage.reset()?;
        }
        now.elapsed().as_secs_f64()
      } else {
        0.
      };
      let (result, start, wall) = if segmented {
        tail.segmented(&stages[..stages.len() - 1], self, prompt, limit, None)?
      } else {
        tail.independent(self, prompt, limit)?
      };
      if gemma && segmented && result.ids.iter().any(|&id| matches!(id, 258882 | 258883)) {
        return Err("Session selected a suppressed Gemma4-12B token".into());
      }
      let mut record = String::new();
      use std::fmt::Write as _;
      if !segmented {
        write!(record, "session_reported={} ", result.reported)?;
      }
      write!(record, "callbacks={}", result.callbacks)?;
      if gemma || !segmented {
        write!(record, " terminal_id_hidden={}", result.hidden as u8)?;
      }
      if !gemma && !segmented {
        write!(
          record,
          " finish_seen={} limit_seen={} last_callback_s={:.9}",
          result.finish as u8,
          result.at_limit as u8,
          (result.last - start).as_secs_f64()
        )?;
      }
      let first = (result.first - start).as_secs_f64();
      let count = result.ids.len();
      if count == 0 || first <= 0. || wall < first || (count > 1 && wall == first) {
        return Err("Invalid completed generation".into());
      }
      writeln!(
        record,
        "\nrequest={} input_tokens={}",
        index + i,
        prompt.len()
      )?;
      writeln!(
        record,
        "repeat=1 output_tokens={count} ttft_s={first:.9} wall_s={wall:.9} output_tok_s={:.9}",
        count as f64 / wall
      )?;
      if let Some(rate) = decode_rate(count, first, wall) {
        writeln!(record, "post_first_tok_s={:.9}", rate)?;
      }
      write!(record, "reset_s={reset:.9}\nids")?;
      for id in &result.ids {
        write!(record, " {id}")?;
      }
      let reason = if self.stops.contains(result.ids.last().unwrap()) {
        "eos"
      } else if count == limit {
        "max_new_tokens"
      } else {
        "unreported"
      };
      writeln!(record, "\nstop_reason={reason}")?;
      if let Some(output) = &mut file {
        if i == 0 {
          writeln!(
            output,
            "host_setup_s={} session_setup_s={setup} max_new_tokens={limit}",
            host_setup
          )?;
        }
        let now = SystemTime::now()
          .duration_since(SystemTime::UNIX_EPOCH)?
          .as_millis();
        writeln!(
          output,
          "{record}recorded_unix_ms={now}\nprovisional_request={}",
          i + 1
        )?;
        output.flush()?;
      }
      records.push_str(&record);
    }
    while let Some(mut stage) = stages.pop() {
      stage.close()?;
    }
    if let Some(output) = file {
      output.sync_data()?;
    }
    if gemma {
      print!("host_setup_s={host_setup} ");
    }
    if gemma || segmented {
      println!("session_setup_s={setup}");
    }
    print!("{records}");
    Ok(())
  }
}
