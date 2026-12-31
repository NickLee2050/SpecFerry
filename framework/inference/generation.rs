//! Single-request generation over a model-supplied forward operation.
//! Tokenization, graph placement, state storage and sampling stay in the adapter.
use super::Result;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Phase {
  Prefill,
  Decode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode<'a> {
  /// Generate until a checkpoint stop ID, a request limit or context exhaustion.
  Generate(usize),
  /// Replay an intermediate prefix without requesting any prediction.
  Prefix,
  /// Feed a recorded history even if the model predicts a different token.
  Forced(&'a [u32]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
  Eos,
  MaxNewTokens,
  Capacity,
  Prefix,
  Forced,
}

impl StopReason {
  pub fn label(self) -> &'static str {
    match self {
      Self::Eos => "eos",
      Self::MaxNewTokens => "max_new_tokens",
      Self::Capacity => "capacity",
      Self::Prefix => "prefix",
      Self::Forced => "forced",
    }
  }

  pub fn is_generation(self) -> bool {
    matches!(self, Self::Eos | Self::MaxNewTokens | Self::Capacity)
  }
}

#[derive(Debug)]
pub struct Generation {
  pub ids: Vec<u32>,
  /// Absolute next input position. The final prediction has not entered model state.
  pub consumed: usize,
  pub started_at: Instant,
  pub ttft: Duration,
  pub wall: Duration,
  pub reused: usize,
  pub stop_reason: StopReason,
}

impl Generation {
  /// Replay predictions are diagnostics, never throughput samples.
  pub fn output_rate(&self) -> Option<f64> {
    self.stop_reason.is_generation().then_some(())?;
    super::metrics::output_rate(self.ids.len(), self.wall.as_secs_f64())
  }

  pub fn post_first_rate(&self) -> Option<f64> {
    self.stop_reason.is_generation().then_some(())?;
    super::metrics::decode_rate(
      self.ids.len(),
      self.ttft.as_secs_f64(),
      self.wall.as_secs_f64(),
    )
  }
}

/// A checkpoint's vocabulary and stop IDs, with capacity from its compiled package.
#[derive(Clone, Copy, Debug)]
pub struct GenerationPolicy<'a> {
  vocabulary: u32,
  stop_ids: &'a [u32],
  capacity: usize,
}

/// The ordinary loop and diagnostics with a separate Decode pass use the same stopping rules.
#[derive(Clone, Copy)]
pub struct PredictionBudget<'a> {
  pub limit: usize,
  stop_ids: &'a [u32],
  reason: StopReason,
}

impl PredictionBudget<'_> {
  pub fn stop_reason(self, last: u32, count: usize) -> Option<StopReason> {
    if self.reason.is_generation() && self.stop_ids.contains(&last) {
      Some(StopReason::Eos)
    } else {
      (count == self.limit).then_some(self.reason)
    }
  }
}

impl<'a> GenerationPolicy<'a> {
  pub fn new(vocabulary: u32, stop_ids: &'a [u32], capacity: usize) -> Result<Self> {
    if capacity == 0 || vocabulary == 0 || stop_ids.iter().any(|&id| id >= vocabulary) {
      return Err("Invalid vocabulary, stop IDs or context capacity".into());
    }
    Ok(Self {
      vocabulary,
      stop_ids,
      capacity,
    })
  }

  pub(crate) fn valid(self, id: u32) -> bool {
    id < self.vocabulary
  }
  pub(crate) fn is_stop(self, id: u32) -> bool {
    self.stop_ids.contains(&id)
  }

  pub fn capacity(self) -> usize {
    self.capacity
  }

  /// A prompt of C rows can still yield one token on a C-row graph.
  pub fn budget(self, prompt: &[u32], mode: Mode<'_>) -> Result<PredictionBudget<'a>> {
    if prompt.is_empty() || prompt.len() > self.capacity || prompt.iter().any(|&id| !self.valid(id))
    {
      return Err(
        format!(
          "Expected 1..={} prompt tokens with IDs below {}",
          self.capacity, self.vocabulary
        )
        .into(),
      );
    }
    let available = self.capacity - prompt.len() + 1;
    let (limit, reason) = match mode {
      Mode::Generate(0) => return Err("Expected a positive generation limit".into()),
      Mode::Generate(count) if count > available => (available, StopReason::Capacity),
      Mode::Generate(count) => (count, StopReason::MaxNewTokens),
      Mode::Prefix => (0, StopReason::Prefix),
      Mode::Forced(inputs) => {
        if inputs.is_empty()
          || inputs.len() >= available
          || inputs.iter().any(|&id| !self.valid(id) || self.is_stop(id))
        {
          return Err("Expected a complete, in-context replay of non-stop token IDs".into());
        }
        (inputs.len() + 1, StopReason::Forced)
      }
    };
    Ok(PredictionBudget {
      limit,
      reason,
      stop_ids: self.stop_ids,
    })
  }

  /// Allow adapters to reject incompatible prompts before opening device graphs.
  pub fn validate(self, prompt: &[u32], mode: Mode<'_>) -> Result<()> {
    self.budget(prompt, mode).map(|_| ())
  }

  /// Reset is performed by the caller outside the timing window. The adapter
  /// must have committed the prefix through position `reused - 1` if retained.
  pub fn run(
    self,
    prompt: &[u32],
    mode: Mode<'_>,
    reused: usize,
    mut forward: impl FnMut(&[u32], usize, Phase) -> Result<Option<u32>>,
  ) -> Result<Generation> {
    let budget = self.budget(prompt, mode)?;
    if reused >= prompt.len() {
      return Err("A retained prompt needs a final row to consume".into());
    }

    let mut ids = Vec::with_capacity(budget.limit);
    let started_at = Instant::now();
    let first = forward(&prompt[reused..], reused, Phase::Prefill)?;
    let ttft = started_at.elapsed();
    let stop_reason = if mode == Mode::Prefix {
      if first.is_some() {
        return Err("Unexpected sampling in prefix replay".into());
      }
      StopReason::Prefix
    } else {
      let mut prediction = first.ok_or("Missing first token")?;
      loop {
        if !self.valid(prediction) {
          return Err("Prediction outside the checkpoint vocabulary".into());
        }
        ids.push(prediction);
        if let Some(reason) = budget.stop_reason(prediction, ids.len()) {
          break reason;
        }
        let index = ids.len() - 1;
        let input = match mode {
          Mode::Forced(inputs) => inputs[index],
          _ => prediction,
        };
        let position = prompt.len() + index;
        prediction = forward(&[input], position, Phase::Decode)?.ok_or("Missing Decode output")?;
      }
    };
    let wall = if ids.len() < 2 {
      ttft
    } else {
      started_at.elapsed()
    };
    Ok(Generation {
      consumed: prompt.len() + ids.len().saturating_sub(1),
      ids,
      started_at,
      ttft,
      wall,
      reused,
      stop_reason,
    })
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn both_eos_ids_win_at_the_first_token_and_at_the_limit() {
    let policy = GenerationPolicy::new(50, &[40, 42], 8).unwrap();
    for eos in [40, 42] {
      for limit in [1, 2, 8] {
        let mut calls = 0;
        let response = policy
          .run(&[9], Mode::Generate(limit), 0, |_, position, _| {
            assert_eq!(position, calls);
            calls += 1;
            Ok(Some(if calls == limit { eos } else { 12 }))
          })
          .unwrap();
        assert_eq!(response.stop_reason, StopReason::Eos);
        assert_eq!(response.ids.len(), limit);
        if limit == 1 {
          assert_eq!(response.wall, response.ttft);
          assert!(response.post_first_rate().is_none());
        }
      }
    }
  }

  #[test]
  fn full_prompt_yields_one_prediction_without_accessing_an_extra_row() {
    for capacity in [128, 512, 1024] {
      let policy = GenerationPolicy::new(10, &[5], capacity).unwrap();
      let prompt = vec![2; capacity];
      let response = policy
        .run(
          &prompt,
          Mode::Generate(usize::MAX),
          0,
          |tokens, position, phase| {
            assert_eq!(position, 0);
            assert_eq!(tokens, prompt);
            assert_eq!(phase, Phase::Prefill);
            Ok(Some(3))
          },
        )
        .unwrap();
      assert_eq!(response.ids, [3]);
      assert_eq!(response.stop_reason, StopReason::Capacity);
    }
  }

  #[test]
  fn length_sweep_keeps_only_valid_rows_and_counts_predictions() {
    let policy = GenerationPolicy::new(50, &[42], 512).unwrap();
    for (length, max_new, expected, stop) in [
      (32, 256, 256, StopReason::MaxNewTokens),
      (96, 16, 16, StopReason::MaxNewTokens),
      (256, 256, 256, StopReason::MaxNewTokens),
      (496, 16, 16, StopReason::MaxNewTokens),
      (496, 256, 17, StopReason::Capacity),
      (511, 256, 2, StopReason::Capacity),
    ] {
      let mut consumed = 0;
      let response = policy
        .run(
          &vec![4; length],
          Mode::Generate(max_new),
          0,
          |tokens, position, phase| {
            assert_eq!(position, consumed);
            if phase == Phase::Decode {
              assert_eq!(tokens, [22]);
            }
            consumed += tokens.len();
            assert!(consumed <= policy.capacity());
            Ok(Some(22))
          },
        )
        .unwrap();
      assert_eq!(consumed, length + expected - 1);
      assert_eq!(response.consumed, consumed);
      assert_eq!(response.ids.len(), expected);
      assert_eq!(response.stop_reason, stop);
    }
  }

  #[test]
  fn invalid_requests_do_not_enter_the_model() {
    let policy = GenerationPolicy::new(7, &[6], 3).unwrap();
    assert!(GenerationPolicy::new(7, &[7], 3).is_err());
    assert!(GenerationPolicy::new(7, &[3], 0).is_err());
    for (prompt, mode, reused) in [
      (&[1, 2][..], Mode::Forced(&[2, 3]), 0),
      (&[1, 2], Mode::Forced(&[6]), 0),
      (&[1], Mode::Forced(&[7]), 0),
      (&[1], Mode::Generate(0), 0),
      (&[], Mode::Generate(1), 0),
      (&[1], Mode::Generate(1), 1),
      (&[1, 2, 3, 4], Mode::Generate(1), 0),
      (&[7], Mode::Generate(1), 0),
    ] {
      assert!(policy
        .run(prompt, mode, reused, |_, _, _| unreachable!())
        .is_err());
    }
  }

  #[test]
  fn replay_ignores_prediction_eos_but_never_counts_predictions_as_throughput() {
    let policy = GenerationPolicy::new(50, &[49], 4).unwrap();
    let mut seen = Vec::new();
    let replay = policy
      .run(
        &[10, 20],
        Mode::Forced(&[30, 40]),
        0,
        |tokens, position, _| {
          assert_eq!(position, seen.len());
          seen.extend_from_slice(tokens);
          Ok(Some(49))
        },
      )
      .unwrap();
    assert_eq!(seen, [10, 20, 30, 40]);
    assert_eq!(replay.ids, [49; 3]);
    assert_eq!(replay.consumed, seen.len());
    assert_eq!(replay.stop_reason, StopReason::Forced);
    assert_eq!(replay.output_rate(), None);
    assert_eq!(replay.post_first_rate(), None);
    let prefix = policy
      .run(&[10, 20], Mode::Prefix, 0, |_, _, _| Ok(None))
      .unwrap();
    assert_eq!(prefix.stop_reason, StopReason::Prefix);
    assert_eq!(prefix.consumed, 2);
    assert_eq!(prefix.output_rate(), None);
    assert_eq!(prefix.post_first_rate(), None);
  }

  #[test]
  fn retained_generation_consumes_only_the_uncommitted_suffix() {
    let prompt = [8, 9, 10, 11, 12];
    let policy = GenerationPolicy::new(20, &[19], 8).unwrap();
    let retained = policy
      .run(&prompt, Mode::Generate(1), 3, |tokens, position, _| {
        assert_eq!(tokens, [11, 12]);
        assert_eq!(position, 3);
        Ok(Some(9))
      })
      .unwrap();
    assert_eq!(retained.reused, 3);
    assert_eq!(retained.consumed, prompt.len());
  }
}
