//! Keep a draft's final prediction outside the state until the next accepted turn.
//! The host supplies decisions. This module never generates speculative branches.
use crate::{
  generation::GenerationPolicy,
  session::{generate, Executor, History},
  Result,
};
use serde_json::Value;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
pub struct Decision {
  pub revision: u64,
  pub accept: usize,
  pub replacement: Option<u32>,
}

#[derive(Debug)]
pub struct Response {
  pub revision: u64,
  pub generation: Option<Value>,
  pub retained: usize,
  pub replayed: usize,
  pub elapsed: Duration,
}

pub struct Correction<'a> {
  policy: GenerationPolicy<'a>,
  bos: u32,
  retain: bool,
  revision: u64,
  history: History,
  accepted: Vec<u32>,
  pending: bool,
}

impl<'a> Correction<'a> {
  pub fn new(policy: GenerationPolicy<'a>, bos: u32, retain: bool) -> Result<Self> {
    if !policy.valid(bos) {
      return Err("Invalid beginning token".into());
    }
    Ok(Self {
      policy,
      bos,
      retain,
      revision: 0,
      history: History::default(),
      accepted: Vec::new(),
      pending: false,
    })
  }

  pub fn accepted(&self) -> &[u32] {
    &self.accepted
  }

  pub fn start(
    &mut self,
    model: &mut impl Executor,
    prompt: &[u32],
    maximum: usize,
  ) -> Result<Response> {
    let ids = if prompt.is_empty() {
      vec![self.bos]
    } else {
      prompt.to_vec()
    };
    self.advance(model, ids, maximum, None, false)
  }

  pub fn apply(
    &mut self,
    model: &mut impl Executor,
    decision: Decision,
    maximum: usize,
  ) -> Result<Response> {
    if !self.pending || self.history.invalid || decision.revision != self.revision {
      return Err("No proposal matching this revision".into());
    }
    let old = &self.history.tokens;
    let count = self
      .accepted
      .len()
      .checked_add(decision.accept)
      .ok_or("Accepted count overflow")?;
    let mut prefix = old
      .get(..count)
      .ok_or("Acceptance exceeds proposal")?
      .to_vec();
    let mut finished = decision.accept > 0 && self.policy.is_stop(prefix[count - 1]);
    if let Some(token) = decision.replacement {
      if finished || !self.policy.valid(token) {
        return Err("Invalid replacement token".into());
      }
      prefix.push(token);
      finished = self.policy.is_stop(token);
    }
    if prefix.len() - 1 > self.policy.capacity() {
      return Err("Correction exceeds capacity".into());
    }
    finished |= prefix.len() > self.policy.capacity();
    let retained = if self.retain {
      self.history.retained(&prefix)
    } else {
      None
    };
    self.advance(model, prefix, maximum, retained, finished)
  }

  fn advance(
    &mut self,
    model: &mut impl Executor,
    prefix: Vec<u32>,
    maximum: usize,
    prefix_rows: Option<usize>,
    finished: bool,
  ) -> Result<Response> {
    if !finished {
      self
        .policy
        .validate(&prefix, crate::generation::Mode::Generate(maximum))?;
    }
    let revision = self
      .revision
      .checked_add(1)
      .ok_or("Correction revision exhausted")?;
    let start = Instant::now();
    let mut retained = 0;
    let mut replayed = 0;
    self.pending = false;
    let generation = if finished {
      None
    } else {
      if prefix_rows.is_none() {
        self.history = History::default();
        replayed = prefix.len();
      }
      // Commit the accepted prefix only after generation succeeds. On failure, generation
      // invalidates the partially written state and only a fresh start may use the device.
      let output = generate(
        self.policy,
        model,
        &prefix,
        maximum,
        Some(&mut self.history),
      )?;
      if let Some(rows) = prefix_rows {
        replayed = output["replayed_prompt_tokens"]
          .as_u64()
          .unwrap_or_default() as usize;
        retained = rows.checked_sub(replayed).ok_or("Invalid replay count")?;
      }
      Some(output)
    };
    self.revision = revision;
    self.pending = !finished;
    self.accepted = prefix;
    Ok(Response {
      generation,
      revision,
      retained,
      replayed,
      elapsed: start.elapsed(),
    })
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[derive(Default)]
  struct Model(Vec<u32>, bool);
  impl Executor for Model {
    fn reset(&mut self) -> Result<()> {
      self.0.clear();
      Ok(())
    }
    fn consume(&mut self, id: u32) -> Result<()> {
      self.0.push(id);
      if self.1 {
        return Err("device write failed".into());
      }
      Ok(())
    }
    fn predict(&mut self) -> Result<u32> {
      Ok(self.0.last().unwrap() + 1)
    }
  }

  #[test]
  fn decisions_consume_prediction_once_and_reject_stale_results() -> Result<()> {
    let mut run = Correction::new(GenerationPolicy::new(20, &[11, 12], 12)?, 1, true)?;
    let mut m = Model::default();
    let first = run.start(&mut m, &[], 2)?;
    let accept = Decision {
      revision: first.revision,
      accept: 2,
      replacement: None,
    };
    let second = run.apply(&mut m, accept, 1)?;
    assert_eq!((second.retained, m.0.as_slice()), (2, &[1, 2, 3][..]));
    assert!(run.apply(&mut m, accept, 1).is_err());
    let replace = Decision {
      revision: second.revision,
      accept: 0,
      replacement: Some(7),
    };
    let third = run.apply(&mut m, replace, 1)?;
    assert_eq!((third.replayed, m.0.as_slice()), (4, &[1, 2, 3, 7][..]));
    let end = Decision {
      revision: third.revision,
      accept: 1,
      replacement: Some(12),
    };
    assert!(run.apply(&mut m, end, 0)?.generation.is_none());
    assert_eq!(run.accepted(), [1, 2, 3, 7, 8, 12]);
    Ok(())
  }

  #[test]
  fn failed_apply_invalidates_until_reset_and_capacity_stops_without_a_forward() -> Result<()> {
    let mut m = Model::default();
    let mut run = Correction::new(GenerationPolicy::new(20, &[11], 3)?, 1, true)?;
    let first = run.start(&mut m, &[1], 1)?;
    let decision = Decision {
      revision: first.revision,
      accept: 1,
      replacement: None,
    };
    m.1 = true;
    assert!(run.apply(&mut m, decision, 1).is_err());
    assert!(run.apply(&mut m, decision, 1).is_err());
    assert_eq!(run.accepted(), [1]);
    m.1 = false;
    let last = run.start(&mut m, &[1, 2, 3], 1)?;
    let end = Decision {
      revision: last.revision,
      ..decision
    };
    assert!(run.apply(&mut m, end, 0)?.generation.is_none());
    assert_eq!(m.0, [1, 2, 3]);
    Ok(())
  }
}
