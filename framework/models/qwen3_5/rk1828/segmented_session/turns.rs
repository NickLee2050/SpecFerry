//! Opt-in diagnostics for local two-stage Qwen sessions. A frozen prefix must
//! be computed with both stages, even when its time is reported separately.
use super::*;
use crate::runtime::{generation::GenerationPolicy, supervised_channel};
use specferry_inference::requests::channel::{Channel, Completed, Step};
use std::io;
use std::time::Duration;

#[path = "checkpoint.rs"]
mod checkpoint;

const BUCKET: usize = engine::BUCKET as usize;

enum Source {
  Frozen { retain: bool, prime: Vec<usize> },
  Controller { channel: Channel, deadline: Instant },
}

impl Source {
  fn open(flags: &[OsString], prompts: &[Vec<u32>]) -> Result<Self> {
    match flags {
      [flag, mode] if flag == "--history" && (mode == "reset" || mode == "retain") => {
        Ok(Self::Frozen {
          retain: mode == "retain",
          prime: vec![0; prompts.len()],
        })
      }
      [flag, rows] if flag == "--prime-rows" => {
        let prime = rows
          .to_str()
          .ok_or(USAGE)?
          .split(',')
          .map(str::parse::<usize>)
          .collect::<std::result::Result<Vec<_>, _>>()?;
        if prime.len() != prompts.len() || prime.iter().zip(prompts).any(|(&n, p)| n >= p.len()) {
          return Err("Provide one prefix length shorter than each prompt".into());
        }
        Ok(Self::Frozen {
          retain: false,
          prime,
        })
      }
      [flag] if flag == "--request-channel" => {
        let (channel, deadline) = supervised_channel()?;
        Ok(Self::Controller { channel, deadline })
      }
      _ => Err(USAGE.into()),
    }
  }

  fn next(&mut self, last: usize, prompts: &[Vec<u32>], caps: &[usize]) -> Result<Option<Step>> {
    match self {
      Self::Frozen { retain, prime } => Ok(prompts.get(last).map(|input| {
        Step {
          slot: last + 1,
          mode: if *retain && last > 0 || prime[last] > 0 {
            "retain"
          } else {
            "reset"
          }
          .into(),
          input: input.clone(),
          cap: caps[last],
          prime: prime[last],
          trace: false,
          snapshot: false,
        }
      })),
      Self::Controller { channel, deadline } => {
        let left = deadline.saturating_duration_since(Instant::now());
        channel.timeout(left.max(Duration::from_millis(500)))?;
        if last == 0 {
          channel.ready(left)?;
        }
        let step = channel.next_step()?;
        if step.is_some() && Instant::now() >= *deadline {
          return Err("Session request budget expired".into());
        }
        Ok(step)
      }
    }
  }
}

fn validate(
  step: &Step,
  last: usize,
  spec: &Model,
  prompts: &[Vec<u32>],
  caps: &[usize],
) -> Result<()> {
  if step.trace || step.snapshot || step.prime > 0 && step.mode != "retain" {
    return Err("Unsupported Session trace, snapshot or prefix mode".into());
  }
  // The SDK owns stop IDs. Only vocabulary and capacity constrain incoming requests.
  let policy = GenerationPolicy::new(spec.vocabulary, &[], spec.capacity)?;
  step.validate(last, prompts, |i| caps.get(i).copied(), policy)?;
  Ok(())
}

fn stage_counts(
  stages: &[Stage],
  slot: usize,
  total: usize,
  last_rows: usize,
  sampled: Option<&Observation>,
) -> Result<bool> {
  let mut matched = true;
  for (index, stage) in stages.iter().enumerate() {
    let expected = if index + 1 == stages.len() {
      sampled
    } else {
      None
    };
    matched &= stage.check_history(slot, index, total, last_rows, expected)?;
  }
  Ok(matched)
}

fn last_chunk(rows: usize) -> usize {
  (rows - 1) % BUCKET + 1
}

#[derive(Default)]
struct History {
  committed: Vec<u32>,
  valid: bool,
}

impl History {
  fn reuse(&self, input: &[u32]) -> usize {
    if self.valid && input.len() > self.committed.len() && input.starts_with(&self.committed) {
      self.committed.len()
    } else {
      0
    }
  }

  fn generate(&mut self, spec: &Model, stages: &[Stage], step: &mut Step) -> Result<Completed> {
    let (tail, heads) = stages.split_last().ok_or("Missing Session stages")?;
    let mut reused = 0;
    let mut prime_s = 0.;
    let mut reset_s = 0.;
    let mut mode = step.mode.as_str();
    if mode == "retain" && step.prime == 0 {
      reused = self.reuse(&step.input);
      if reused == 0 {
        mode = if self.valid {
          "prefix-mismatch"
        } else {
          "unverified-history"
        };
      }
    }
    if reused == 0 && !self.committed.is_empty() {
      let start = Instant::now();
      for stage in stages {
        stage.reset()?;
      }
      reset_s = start.elapsed().as_secs_f64();
    }
    if step.prime > 0 {
      mode = "primed-replay";
      let start = Instant::now();
      tail.prime_prefix(heads, spec, &mut step.input[..step.prime])?;
      prime_s = start.elapsed().as_secs_f64();
      if !stage_counts(stages, step.slot, step.prime, last_chunk(step.prime), None)? {
        return Err("Cannot continue from an unverified primed prefix".into());
      }
      reused = step.prime;
    }
    tail.prepare(step.cap);
    let (result, start, wall) =
      tail.segmented(heads, spec, &mut step.input[reused..], step.cap, None)?;
    let (first, timing, stop) = result.completion(start, wall, spec.stops, step.cap)?;
    let count = result.ids.len();
    let terminal = *result.ids.last().ok_or("No sampled Session token")?;
    if result.callbacks + usize::from(result.hidden) != count {
      return Err("Session callback count disagrees with generation".into());
    }
    if stop == "unreported" {
      return Err("Unexpected Session termination".into());
    }
    // Only the final selected token remains outside the KV and DeltaNet state.
    self.committed.clone_from(&step.input);
    self
      .committed
      .extend(result.ids[..count - 1].iter().map(|&id| id as u32));
    let total = self.committed.len();
    let rows = step.input.len() - reused;
    let last_rows = if count > 1 { 1 } else { last_chunk(rows) };
    self.valid = stage_counts(stages, step.slot, total, last_rows, Some(&result))?;
    println!(
      "callbacks={} terminal_id_hidden={}",
      result.callbacks, result.hidden as u8
    );
    println!("request={} input_tokens={}", step.slot, step.input.len());
    println!("history_mode={mode} reused_tokens={reused} new_prefill_tokens={rows}");
    println!(
      "committed_tokens={total} pending_id={terminal} state_match={}",
      self.valid as u8
    );
    println!(
      "slot={} prime_s={prime_s:.9}\nreset_s={reset_s:.9}",
      step.slot
    );
    print!("{timing}ids");
    for id in &result.ids {
      print!(" {id}");
    }
    println!("\nstop_reason={stop}");
    io::stdout().flush()?;
    Ok(Completed {
      slot: step.slot,
      stop: stop.into(),
      first,
      wall,
      reused,
      singles: usize::from(last_chunk(rows) == 1),
      ids: result.ids.into_iter().map(|id| id as u32).collect(),
    })
  }
}

pub(super) fn run(
  spec: &Model,
  packages: &[Package],
  prompts: Vec<Vec<u32>>,
  maximum: usize,
  options: RequestOptions,
  flags: &[OsString],
) -> Result<()> {
  spec.validate_packages(packages)?;
  let limits = options.plan(&prompts, true, maximum)?;
  let mut caps = Vec::new();
  for (slot, prompt) in prompts.iter().enumerate() {
    let cap = limits
      .limit(slot, maximum)
      .ok_or("Cannot skip history slots")?;
    if prompt.is_empty() || cap > spec.capacity - prompt.len() {
      return Err("Session generation exceeds context".into());
    }
    caps.push(cap);
  }
  let checkpoint = checkpoint::Checkpoint::parse(flags, &prompts, &caps)?;
  let mut source = if checkpoint.is_some() {
    Source::Frozen {
      retain: false,
      prime: vec![0; prompts.len()],
    }
  } else {
    Source::open(flags, &prompts)?
  };
  let start = Instant::now();
  let table = Embedding::open(&spec.embedding, spec.vocabulary, spec.width as usize * 2)?;
  let mut stages = Vec::new();
  for (i, package) in packages.iter().enumerate() {
    stages.push(Stage::open(
      spec,
      package,
      &table,
      true,
      i + 1 < packages.len(),
    )?);
  }
  if stages[0].bucket() != BUCKET {
    return Err("Expected M128 Session intermediate stage".into());
  }
  if let Some(control) = &checkpoint {
    if !control.enable(&stages)? {
      println!("checkpoint_status=unsupported_layout");
      while let Some(mut stage) = stages.pop() {
        stage.close()?;
      }
      return Ok(());
    }
  }
  println!("session_setup_s={:.9}", start.elapsed().as_secs_f64());
  let mut last = 0;
  let mut history = History::default();
  let mut baseline = None;
  while let Some(mut step) = source.next(last, &prompts, &caps)? {
    validate(&step, last, spec, &prompts, &caps)?;
    let mut restore = 0.;
    if let Some(control) = checkpoint.as_ref().filter(|_| step.slot == 3) {
      let Some(elapsed) = control.restore(&stages, &mut history)? else {
        println!("checkpoint_status=unverified_state");
        break;
      };
      step.mode = "retain".into();
      restore = elapsed;
    }
    let result = history.generate(spec, &stages, &mut step)?;
    if checkpoint.is_some() {
      if step.slot == 1 && history.valid {
        baseline = Some(result.ids.clone());
      } else if step.slot == 3 {
        let passed = history.valid && result.reused > 0 && baseline.as_ref() == Some(&result.ids);
        println!(
          "restore_s={restore:.9} restored_ttft_s={:.9} restored_wall_s={:.9} checkpoint_match={}",
          restore + result.first,
          restore + result.wall,
          passed as u8
        );
      }
    }
    if let Source::Controller { channel, .. } = &mut source {
      channel.completed(&result)?;
    }
    last = step.slot;
  }
  while let Some(mut stage) = stages.pop() {
    stage.close()?;
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn only_verified_identical_consumed_tokens_can_continue() {
    let mut previous = History {
      committed: vec![1, 2, 3],
      valid: true,
    };
    assert_eq!(previous.reuse(&[1, 2, 3, 4]), 3);
    assert_eq!(previous.reuse(&[1, 2, 3]), 0);
    assert_eq!(previous.reuse(&[1, 2, 7, 4]), 0);
    previous.valid = false;
    assert_eq!(previous.reuse(&[1, 2, 3, 4]), 0);
    assert_eq!([1, 128, 129, 384].map(last_chunk), [1, 128, 1, 128]);
  }

  #[test]
  fn no_implicit_continuation_or_unsupported_state_access() {
    let spec = qwen::model(PathBuf::new(), 4096, 2048);
    let prompts = [vec![1, 2], vec![1, 2, 3]];
    let mut step = Step {
      slot: 2,
      cap: 4,
      mode: "retain".into(),
      prime: 0,
      trace: false,
      snapshot: false,
      input: vec![1, 2, 3],
    };
    let valid = |s: &Step, last| validate(s, last, &spec, &prompts, &[4, 4]).is_ok();
    assert!(!valid(&step, 0));
    assert!(valid(&step, 1));
    step.prime = 2;
    assert!(valid(&step, 0));
    step.input[0] = 9;
    assert!(!valid(&step, 1));
    step.prime = 0;
    step.snapshot = true;
    assert!(!valid(&step, 1));
    step.snapshot = false;
    step.input[0] = spec.vocabulary;
    assert!(!valid(&step, 1));
    step.input = vec![1; 2045];
    assert!(!valid(&step, 1));
  }
}
