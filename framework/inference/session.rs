//! Runtime request contract for adapters that expose prediction separately from consumption.
use crate::{
  artifacts::read_json,
  generation::{retained_positions, GenerationPolicy, Mode, Phase},
  metrics,
  sdk_timing::SdkScope,
  Result,
};
use serde_json::{json, Value};
use std::{
  fs,
  path::{Path, PathBuf},
  time::Instant,
};

pub struct ExecutionPaths {
  pub deployment: PathBuf,
  pub request: PathBuf,
  pub output: PathBuf,
}

pub struct RunSettings(Value);

impl RunSettings {
  pub fn open(directory: &Path) -> Result<Self> {
    let path = directory.join("run-options.json");
    let mut value = read_json(&path)?;
    if value
      .as_object_mut()
      .and_then(|m| m.remove("schema_version"))
      != Some(json!(2))
    {
      return Err(format!("{} requires request schema 2", path.display()).into());
    }
    Ok(Self(value))
  }

  pub fn into_value(self) -> Value {
    self.0
  }

  pub fn contains(&self, key: &str) -> bool {
    self.0.get(key).is_some()
  }

  pub fn number(&mut self, key: &str, default: usize, min: usize, max: usize) -> Result<usize> {
    let Some(value) = self.0.as_object_mut().unwrap().remove(key) else {
      return Ok(default);
    };
    value
      .as_u64()
      .and_then(|n| usize::try_from(n).ok())
      .filter(|n| (min..=max).contains(n))
      .ok_or_else(|| format!("Invalid run option: {key}").into())
  }

  pub fn finish(self) -> Result<()> {
    if let Some(k) = self.0.as_object().unwrap().keys().next() {
      return Err(format!("Unknown run option: {k}").into());
    }
    Ok(())
  }
}

pub fn read_requests(path: &Path, vocabulary: u32, capacity: usize) -> Result<Vec<Vec<u32>>> {
  let mut prompts = Vec::new();
  for line in fs::read_to_string(path)?.lines() {
    if prompts.len() == 64 {
      return Err("Expected one to 64 request lines".into());
    }
    let mut ids = Vec::new();
    for word in line.split_ascii_whitespace() {
      let id: u32 = word.parse()?;
      if id >= vocabulary || ids.len() == capacity {
        return Err("Prompt exceeds vocabulary or capacity".into());
      }
      ids.push(id);
    }
    if ids.is_empty() {
      return Err("Expected a nonempty prompt".into());
    }
    prompts.push(ids);
  }
  if prompts.is_empty() {
    return Err("Missing requests".into());
  }
  Ok(prompts)
}

pub trait Executor {
  fn reset(&mut self) -> Result<()>;
  fn consume(&mut self, id: u32) -> Result<()>;
  fn predict(&mut self) -> Result<u32>;

  fn prefill(&mut self, ids: &[u32]) -> Result<()> {
    ids.iter().try_for_each(|&id| self.consume(id))
  }

  fn prepare_prefill(&mut self, _prefix: usize, _appended: usize) -> Result<usize> {
    Ok(0)
  }
}

#[derive(Default)]
pub struct History {
  // Includes the last prediction, which has not yet been consumed.
  pub(crate) tokens: Vec<u32>,
  pub(crate) invalid: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenerationPhase {
  Reset,
  Prefill,
  Decode,
}

pub fn generate(
  policy: GenerationPolicy<'_>,
  model: &mut impl Executor,
  prompt: &[u32],
  maximum: usize,
  history: Option<&mut History>,
) -> Result<Value> {
  generate_observed(policy, model, prompt, maximum, history, |_| Ok(()))
}

pub fn generate_observed(
  policy: GenerationPolicy<'_>,
  model: &mut impl Executor,
  prompt: &[u32],
  maximum: usize,
  mut history: Option<&mut History>,
  mut observer: impl FnMut(GenerationPhase) -> Result<()>,
) -> Result<Value> {
  let mode = Mode::Generate(maximum);
  policy.validate(prompt, if maximum == 0 { Mode::Prefix } else { mode })?;
  let mut prefix = 0;
  if let Some(state) = history.as_deref_mut() {
    if state.invalid || maximum == 0 {
      return Err("Cannot resume an incomplete generation".into());
    }
    if !state.tokens.is_empty() {
      prefix = retained_positions(Some(&state.tokens), prompt)?;
    }
    // From this point an error may have left partial KV or recurrent state on the device.
    state.invalid = true;
  }
  let start = Instant::now();
  let replay = if prefix == 0 {
    observer(GenerationPhase::Reset)?;
    let _phase = SdkScope::new("phase", "reset");
    model.reset()?;
    0
  } else {
    model.prepare_prefill(prefix, prompt.len() - prefix)?
  };
  let reused = prefix
    .checked_sub(replay)
    .ok_or("Replay exceeds retained history")?;
  let preparation = start.elapsed().as_secs_f64();
  let mut prefill = 0.;
  let mut times = Vec::new();
  let mut last = None;
  if maximum != 0 {
    observer(GenerationPhase::Prefill)?;
  }
  let (ids, first, wall, reason) = if maximum == 0 {
    (Vec::new(), 0., 0., "max_new_tokens")
  } else {
    let output = policy.run(prompt, mode, reused, |ids, _, phase| {
      if phase == Phase::Decode && times.is_empty() {
        observer(GenerationPhase::Decode)?;
      }
      let _phase = SdkScope::new(
        "phase",
        if phase == Phase::Prefill {
          "prefill"
        } else {
          "decode"
        },
      );
      match phase {
        Phase::Prefill => {
          let start = Instant::now();
          model.prefill(ids)?;
          prefill = start.elapsed().as_secs_f64();
        }
        Phase::Decode => model.consume(ids[0])?,
      }
      let prediction = model.predict()?;
      let now = Instant::now();
      if let Some(previous) = last.replace(now) {
        times.push(now.duration_since(previous).as_secs_f64());
      }
      Ok(Some(prediction))
    })?;
    (
      output.ids,
      output.ttft.as_secs_f64(),
      output.wall.as_secs_f64(),
      output.stop_reason.label(),
    )
  };
  let count = ids.len();
  let consumed = if count == 0 {
    0
  } else {
    prompt.len() + count - 1
  };
  let intervals: f64 = times.iter().sum();
  if !metrics::valid_intervals(count, first, wall, &times) || prefill > first {
    return Err("Inconsistent generation timings".into());
  }
  if let Some(state) = history {
    state.tokens.clear();
    state.tokens.extend_from_slice(prompt);
    state.tokens.extend_from_slice(&ids);
    state.invalid = false;
  }
  Ok(json!({
    "schema_version":2,"tokens":ids,"consumed":consumed,"stop_reason":reason,
    "state_preparation_seconds":preparation,"replayed_prompt_tokens":replay,
    "prefill_seconds":prefill,"first_token_seconds":first,"total_seconds":wall,
    "token_seconds":times,"generated_tokens":count,"decode_intervals":times.len(),
    "output_tokens_per_second":metrics::output_rate(count,wall),
    "decode_tokens_per_second":metrics::decode_rate(count,first,wall),
    "interval_tokens_per_second":metrics::output_rate(times.len(),intervals)
  }))
}

pub fn plan_prefill(tokens: usize, block: usize, position: usize) -> Result<Vec<(usize, usize)>> {
  if !(1..=16).contains(&block) {
    return Err("Prefill block must be in 1..=16".into());
  }
  let mut result = Vec::new();
  let mut offset = 0;
  while offset < tokens {
    let aligned = (position % block + offset % block) % block == 0;
    let count = if aligned && tokens - offset >= block {
      block
    } else {
      1
    };
    result.push((offset, count));
    offset += count;
  }
  Ok(result)
}

pub fn prefill_replay_tokens(
  position: usize,
  appended: usize,
  block: usize,
  single: f64,
  wide: f64,
) -> Result<usize> {
  if !(1..=16).contains(&block) {
    return Err("Prefill block must be in 1..=16".into());
  }
  let replay = position % block;
  let valid = |time: f64| time.is_finite() && time > 0.;
  if replay != 0
    && appended >= block - replay
    && valid(single)
    && valid(wide)
    && (block - replay) as f64 * single > wide
  {
    Ok(replay)
  } else {
    Ok(0)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[derive(Default)]
  struct Model {
    consumed: Vec<u32>,
    fail: bool,
  }
  impl Executor for Model {
    fn reset(&mut self) -> Result<()> {
      self.consumed.clear();
      Ok(())
    }
    fn consume(&mut self, id: u32) -> Result<()> {
      self.consumed.push(id);
      if self.fail {
        return Err("state commit failed".into());
      }
      Ok(())
    }
    fn predict(&mut self) -> Result<u32> {
      Ok(self.consumed.last().unwrap() + 1)
    }
  }

  #[test]
  fn resume_consumes_the_last_prediction_once_and_rejects_partial_commits() -> Result<()> {
    let mut model = Model::default();
    let p = GenerationPolicy::new(16, &[15], 8)?;
    let mut h = History::default();
    generate(p, &mut model, &[1, 2], 2, Some(&mut h))?;
    assert_eq!(model.consumed, [1, 2, 3]);
    assert!(generate(p, &mut model, &[1, 2, 3, 9], 1, Some(&mut h)).is_err());
    let second = generate(p, &mut model, &[1, 2, 3, 4, 7], 1, Some(&mut h))?;
    assert_eq!(second["tokens"], json!([8]));
    assert_eq!(model.consumed, [1, 2, 3, 4, 7]);
    model.fail = true;
    assert!(generate(p, &mut model, &[1, 2, 3, 4, 7, 8], 1, Some(&mut h)).is_err());
    model.fail = false;
    assert!(generate(p, &mut model, &[1, 2, 3, 4, 7, 8], 1, Some(&mut h)).is_err());
    generate(p, &mut model, &[7], 1, None)?;
    assert_eq!(model.consumed, [7]);
    Ok(())
  }

  proptest::proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(32))]
    #[test]
    fn prefill_never_pads(start in 0..32usize, count in 0..65usize, width in 1..17usize) {
      let mut next = 0;
      for (offset, n) in plan_prefill(count, width, start).unwrap() {
        assert_eq!(offset, next);
        assert!(n==1 || (n==width && (start+offset)%width==0));
        next += n;
      }
      assert_eq!(count, next);
    }
  }

  #[rstest::rstest]
  #[case(3, 1, 0.5, 3)]
  #[case(3, 2, 1., 0)]
  #[case(3, 0, 0.1, 0)]
  #[case(0, 4, 0.1, 0)]
  fn replay_only_when_it_saves_a_step(
    #[case] pos: usize,
    #[case] added: usize,
    #[case] wide: f64,
    #[case] expected: usize,
  ) {
    assert_eq!(
      prefill_replay_tokens(pos, added, 4, 1., wide).unwrap(),
      expected
    );
  }
}
