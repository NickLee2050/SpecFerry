//! Runtime request contract for adapters that expose prediction separately from consumption.
use crate::{
  artifacts::read_json,
  generation::{GenerationPolicy, Mode, Phase, StopReason},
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

pub fn read_run_options(directory: &Path) -> Result<Value> {
  let path = directory.join("run-options.json");
  let mut value = read_json(&path)?;
  if value
    .as_object_mut()
    .and_then(|m| m.remove("schema_version"))
    != Some(json!(2))
  {
    return Err(format!("{} requires request schema 2", path.display()).into());
  }
  Ok(value)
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

impl History {
  pub(crate) fn retained(&self, prompt: &[u32]) -> Option<usize> {
    prompt
      .starts_with(&self.tokens)
      .then(|| self.tokens.len().saturating_sub(1))
  }
}

pub fn generate(
  policy: GenerationPolicy<'_>,
  model: &mut impl Executor,
  prompt: &[u32],
  maximum: usize,
  mut history: Option<&mut History>,
) -> Result<Value> {
  let mode = Mode::Generate(maximum);
  policy.validate(prompt, if maximum == 0 { Mode::Prefix } else { mode })?;
  let mut prefix = 0;
  if let Some(state) = history.as_deref_mut() {
    if state.invalid || maximum == 0 {
      return Err("Cannot resume an incomplete generation".into());
    }
    prefix = state
      .retained(prompt)
      .ok_or("Prompt must include the exact previous input and generated tokens")?;
    // From this point an error may have left partial KV or recurrent state on the device.
    state.invalid = true;
  }
  let start = Instant::now();
  let replay = if prefix == 0 {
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
  let (ids, consumed, first, wall, reason) = if maximum == 0 {
    // A zero-token session resets the adapter without consuming the prompt.
    (Vec::new(), 0, 0., 0., StopReason::MaxNewTokens)
  } else {
    let output = policy.run(prompt, mode, reused, |ids, _, phase| {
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
      output.consumed,
      output.ttft.as_secs_f64(),
      output.wall.as_secs_f64(),
      output.stop_reason,
    )
  };
  let count = ids.len();
  let intervals: f64 = times.iter().sum();
  if !metrics::valid_intervals(count, first, wall, &times) || prefill > first {
    return Err("Inconsistent generation timings".into());
  }
  if let Some(state) = history {
    // The previous turn matched exactly, including the prediction consumed this turn.
    state
      .tokens
      .extend_from_slice(&prompt[state.tokens.len()..]);
    state.tokens.extend_from_slice(&ids);
    state.invalid = false;
  }
  Ok(json!({
    "schema_version":2,"tokens":ids,"consumed":consumed,"stop_reason":reason.label(),
    "state_preparation_seconds":preparation,"replayed_prompt_tokens":replay,
    "prefill_seconds":prefill,"first_token_seconds":first,"total_seconds":wall,
    "token_seconds":times,"generated_tokens":count,"decode_intervals":times.len(),
    "output_tokens_per_second":metrics::output_rate(count,wall),
    "decode_tokens_per_second":metrics::decode_rate(count,first,wall),
    "interval_tokens_per_second":metrics::output_rate(times.len(),intervals)
  }))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[derive(Default)]
  struct Model {
    consumed: Vec<u32>,
    fail: bool,
    replay: usize,
  }
  impl Executor for Model {
    fn reset(&mut self) -> Result<()> {
      self.consumed.clear();
      Ok(())
    }
    fn prepare_prefill(&mut self, prefix: usize, _: usize) -> Result<usize> {
      assert_eq!(self.consumed.len(), prefix);
      self.consumed.truncate(prefix.saturating_sub(self.replay));
      Ok(self.replay)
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
    assert!(generate(p, &mut model, &[1, 2, 3], 1, Some(&mut h)).is_err());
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

  #[test]
  fn partial_replay_restores_exact_rows_and_excess_replay_invalidates_history() -> Result<()> {
    let p = GenerationPolicy::new(16, &[15], 6)?;
    let mut model = Model::default();
    let mut h = History::default();
    generate(p, &mut model, &[1, 2, 3], 1, Some(&mut h))?;
    model.replay = 2;
    let second = generate(p, &mut model, &[1, 2, 3, 4, 7], 1, Some(&mut h))?;
    assert_eq!(model.consumed, [1, 2, 3, 4, 7]);
    assert_eq!(second["consumed"], 5);
    assert_eq!(second["replayed_prompt_tokens"], 2);
    let prompt = [1, 2, 3, 4, 7, 8];
    model.replay = 6;
    assert!(generate(p, &mut model, &prompt, 1, Some(&mut h)).is_err());
    model.replay = 0;
    assert!(generate(p, &mut model, &prompt, 1, Some(&mut h)).is_err());
    Ok(())
  }

  #[test]
  fn zero_limit_only_resets_an_independent_session() -> Result<()> {
    let p = GenerationPolicy::new(16, &[15], 6)?;
    let mut model = Model::default();
    let mut h = History::default();
    generate(p, &mut model, &[1], 1, Some(&mut h))?;
    assert!(generate(p, &mut model, &[1, 2], 0, Some(&mut h)).is_err());
    assert_eq!(model.consumed, [1]);
    let empty = generate(p, &mut model, &[1], 0, None)?;
    assert!(model.consumed.is_empty());
    assert_eq!(empty["consumed"], 0);
    assert_eq!(empty["stop_reason"], "max_new_tokens");
    assert_eq!(empty["total_seconds"], 0.);
    assert!(empty["output_tokens_per_second"].is_null());
    Ok(())
  }
}
