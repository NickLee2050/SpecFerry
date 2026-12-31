//! The coordinator owns token history only. A checkpoint is taken by each
//! stage as the boundary passes, without draining the pipeline at that row.
use super::super::history::selection::{self, CheckpointPolicy};
use super::super::{AttentionMode, DialogueModel, History, HistoryMode, Plan, Usage};
use super::{
  greedy, Duration, Generation, Instant, Message, Mode, Order, Phase, Pipeline, Result, TextModel,
};
use std::os::unix::fs::DirBuilderExt;
use std::path::Path;

pub struct Conversation<'p, 'a> {
  pipe: &'p mut Pipeline<'a>,
  history: Option<History>,
  checkpoint: Option<usize>,
  checkpoints: CheckpointPolicy,
  order: Order,
  crossover: Option<usize>,
  resets: Option<std::vec::IntoIter<Order>>,
}

impl<'a> Pipeline<'a> {
  pub fn dialogue(&mut self) -> Result<Conversation<'_, 'a>> {
    if self.capacity != 2048
      || self.heads.len() != 4
      || self.attention != AttentionMode::RepeatCurrentKv
    {
      return Err("Staged conversations require all Qwen layers and repeat-current KV".into());
    }
    Ok(Conversation {
      pipe: self,
      history: None,
      checkpoint: None,
      checkpoints: CheckpointPolicy::default(),
      order: Order::Pipeline,
      crossover: None,
      resets: None,
    })
  }
}

impl Conversation<'_, '_> {
  /// Set once before the first turn. No input ID is removed or modified.
  pub fn checkpoint_policy(&mut self, block: usize, mutable_suffix: usize) -> Result<()> {
    let policy = CheckpointPolicy::new(block, mutable_suffix)?;
    if self.history.is_some()
      || (policy != CheckpointPolicy::default()
        && (!matches!(
          self.order,
          Order::Half | Order::Quarter | Order::Cost { .. }
        ) || self.resets.is_some()
          || self.crossover.is_some()))
    {
      return Err("Invalid conversation checkpoint policy".into());
    }
    self.checkpoints = policy;
    Ok(())
  }

  pub fn plan_resets(&mut self, orders: Vec<Order>) -> Result<()> {
    if !orders.is_empty() {
      if self.order != Order::Adaptive
        || self.history.is_some()
        || self.resets.is_some()
        || !orders
          .iter()
          .all(|s| matches!(s, Order::Half | Order::Adaptive))
      {
        return Err("Invalid reset policy sequence".into());
      }
      self.resets = Some(orders.into_iter());
    }
    Ok(())
  }

  pub fn adaptive_tails(&mut self, crossover: Option<usize>) {
    self.crossover = crossover;
  }

  pub fn split_prompt(&mut self, order: Order) -> Result<()> {
    match order {
      Order::Pipeline
      | Order::Quarter
      | Order::Half
      | Order::HalfFirst
      | Order::HalfLast
      | Order::HalfEnds
      | Order::Adaptive
      | Order::AdaptiveSmall
      | Order::Cost { .. }
      | Order::Fit32
      | Order::Fit64 => {
        self.order = self.pipe.price_for_bank(order);
        Ok(())
      }
      _ => Err("Expected a prompt block policy".into()),
    }
  }
}

impl DialogueModel for Conversation<'_, '_> {
  fn turn(
    &mut self,
    prompt: &[u32],
    mode: Mode<'_>,
    history: HistoryMode,
    trace: bool,
  ) -> Result<(Generation, Usage)> {
    let pipe = &*self.pipe;
    let previous = self.history.take();
    let point = self.checkpoint.take();
    let model = TextModel::Qwen35;
    let policy = model.generation_policy(pipe.capacity)?;
    policy.validate(prompt, mode)?;
    if trace || matches!(mode, Mode::Forced(_)) {
      return Err("Staged conversations support untraced generation and priming only".into());
    }
    if matches!(mode, Mode::Generate(limit) if limit > pipe.capacity - prompt.len()) {
      return Err("Staged conversation exceeds the context".into());
    }
    // A policy can change only at a new conversation. Retained turns keep their original plan.
    if let Some(orders) = &mut self.resets {
      if history == HistoryMode::Reset {
        self.order = orders.next().ok_or("Unexpected extra reset")?;
        let name = if self.order == Order::Half {
          "all64"
        } else {
          "adaptive"
        };
        println!("reset_policy={name}");
      }
    }
    let (mut plan, restore, selected) = if matches!(self.order, Order::Cost { .. })
      || self.checkpoints != CheckpointPolicy::default()
    {
      if self.crossover.is_some() || self.resets.is_some() {
        return Err("Checkpoint planning cannot change the tail or reset policy".into());
      }
      let start = Instant::now();
      let (plan, restore, decision) = selection::plan(
        previous,
        point,
        history,
        prompt,
        pipe.capacity,
        self.order,
        self.checkpoints,
      )?;
      (plan, restore, decision.map(|d| (d, start.elapsed())))
    } else {
      let (mut plan, restore) = Plan::staged(
        previous,
        point,
        history,
        prompt,
        pipe.capacity,
        self.crossover,
      )?;
      if self.order != Order::Pipeline {
        plan.split_prompt(self.order);
      }
      (plan, restore, None)
    };
    let reuse = plan.reused;
    let boundary = self.checkpoints.boundary(prompt.len());
    let checkpoint = if boundary > reuse {
      boundary
    } else if reuse > 0 {
      point.unwrap_or(0)
    } else {
      0
    };
    if reuse == 0 {
      pipe.control(Message::Reset)?;
    }
    let mut usage = Usage {
      history_status: if restore { "checkpoint" } else { plan.status },
      reused: reuse,
      fixed_history: plan.fixed,
      checkpoint_rows: checkpoint,
      ..Usage::default()
    };
    let mut second_ready = None;
    let mut result = policy.run(prompt, mode, reuse, |input, start, phase| {
      if phase == Phase::Prefill {
        let begin = Instant::now();
        pipe.control(Message::Begin {
          start,
          restore,
          checkpoint: boundary,
        })?;
        if restore {
          usage.restored = begin.elapsed();
        }
      }
      let last = plan.consume(input, start, phase, |position, ids, width, ranged| {
        let reply = position + ids.len() == start + input.len();
        let updates = pipe
          .attention
          .incremental(position, width, ids.len(), pipe.capacity, ranged);
        usage.record(
          phase,
          width,
          ids.len(),
          updates * (model.family().dimensions().layers / 4),
        );
        pipe.send_block(Message::Block {
          position,
          ids: ids.to_vec(),
          width,
          hidden: None,
          audit: None,
          previous: None,
          completed: None,
          reply,
        })
      })?;
      let row = last.ok_or("Missing final staged row")?;
      if mode == Mode::Prefix {
        return Ok(None);
      }
      let id = greedy(model, pipe.heads, &row)?;
      if phase == Phase::Decode && second_ready.is_none() {
        second_ready = Some(Instant::now());
      }
      Ok(Some(id))
    })?;
    // This is the sum of owner copy times, already included in the request.
    // No snapshot is transferred back to the coordinator while generating.
    let Message::End { saved, .. } = pipe.exchange(Message::End {
      position: plan.committed,
      checkpoint,
      saved: Duration::ZERO,
    })?
    else {
      return Err("Missing staged history confirmation".into());
    };
    usage.saved = saved;
    usage.second_wait = second_ready.map(|at| at.duration_since(result.started_at) - result.ttft);
    if let Some((decision, elapsed)) = selected {
      // Reset remains separate. Charge online selection once, before the first token.
      result.started_at -= elapsed;
      result.ttft += elapsed;
      result.wall += elapsed;
      println!(
        "width_choice selection_ns={} {}",
        elapsed.as_nanos(),
        decision.summary()
      );
    }
    usage.committed_rows = plan.committed;
    usage.computed_rows = usage.wide_rows + usage.single_rows;
    self.history = Some(History::completed(
      prompt,
      &result.ids,
      plan.blocks,
      result.stop_reason,
      plan.fixed,
    )?);
    self.checkpoint = (checkpoint != 0).then_some(checkpoint);
    Ok((result, usage))
  }

  fn save_state(&self, dir: &Path) -> Result<()> {
    let history = self
      .history
      .as_ref()
      .ok_or("No completed staged conversation")?;
    std::fs::DirBuilder::new().mode(0o700).create(dir)?;
    self.pipe.control(Message::Save(dir.to_owned()))?;
    history.save(dir)
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::text::QWEN_WIDTH;

  #[test]
  fn resume_discards_only_the_unaligned_suffix_before_dispatching() -> Result<()> {
    for order in [
      Order::Pipeline,
      Order::Fit32,
      Order::Fit64,
      Order::Half,
      Order::Quarter,
    ] {
      resume_from_checkpoint(order, 128, 1, 256)?;
    }
    resume_from_checkpoint(Order::Quarter, 64, 4, 192)
  }

  fn resume_from_checkpoint(order: Order, block: usize, suffix: usize, saved: usize) -> Result<()> {
    // Simulate the last owner. It only replies to the last block of each turn.
    super::super::with_chain(
      1,
      |_, input, output, ready| {
        ready.send(())?;
        let mut blocks = Vec::new();
        let mut end_positions = [257, 289].into_iter();
        for mut message in input {
          match &mut message {
            Message::Begin {
              start,
              restore,
              checkpoint,
            } => {
              assert_eq!(
                (*start, *restore),
                if blocks.is_empty() {
                  (0, false)
                } else {
                  (saved, true)
                }
              );
              assert_eq!(*checkpoint, if blocks.is_empty() { saved } else { 256 });
            }
            Message::Block {
              position,
              ids,
              width,
              hidden,
              reply,
              ..
            } => {
              blocks.push((*position, *width, ids.len()));
              if !*reply {
                continue;
              }
              *hidden = Some(vec![1; QWEN_WIDTH * ids.len()]);
            }
            Message::End {
              position,
              checkpoint,
              ..
            } => {
              assert_eq!(Some(*position), end_positions.next());
              assert_eq!(*checkpoint, if *position == 257 { saved } else { 256 });
            }
            Message::Reset => assert!(blocks.is_empty()),
            _ => panic!("Unexpected stage control"),
          }
          output
            .send(message)
            .map_err(|_| "Test owner lost receiver")?;
        }
        assert!(end_positions.next().is_none());
        let width = match order {
          Order::Pipeline => 128,
          Order::Quarter => 32,
          _ => 64,
        };
        let mut expected: Vec<_> = (0..256).step_by(width).map(|p| (p, width, width)).collect();
        expected.push((256, 1, 1));
        expected.extend(
          (saved..289)
            .step_by(width)
            .map(|p| (p, width, width.min(289 - p))),
        );
        assert_eq!(blocks, expected);
        Ok(())
      },
      |tx, rx| {
        let mut pipe = Pipeline {
          capacity: 2048,
          attention: AttentionMode::RepeatCurrentKv,
          heads: &[],
          tx,
          rx,
          shared: None,
          all_short_widths: false,
          pending_wide: None,
        };
        let mut chat = Conversation {
          pipe: &mut pipe,
          history: None,
          checkpoint: None,
          checkpoints: CheckpointPolicy::default(),
          order: Order::Pipeline,
          crossover: None,
          resets: None,
        };
        chat.split_prompt(order)?;
        chat.checkpoint_policy(block, suffix)?;
        chat.turn(&[7; 257], Mode::Prefix, HistoryMode::Reset, false)?;
        let (_, used) = chat.turn(&[7; 289], Mode::Prefix, HistoryMode::Retain, false)?;
        assert_eq!((used.reused, used.computed_rows), (saved, 289 - saved));
        assert_eq!(used.checkpoint_rows, 256);
        assert_eq!(used.history_status, "checkpoint");
        Ok(())
      },
    )
  }
}
