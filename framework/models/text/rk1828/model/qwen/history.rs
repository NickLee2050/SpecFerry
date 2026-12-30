//! The last prediction of a turn is visible to the template but absent from KV
//! and DeltaNet. A fixed prefix has no prediction and is entirely committed.

#[path = "selection.rs"]
pub(super) mod selection;

use crate::runtime::generation::{retained_positions, Phase, StopReason};
use crate::runtime::prefill::PromptPlan;
use crate::runtime::tensor::{save_results, write_words};
use crate::runtime::Result;
use std::fmt::Write;
use std::path::Path;

pub use crate::runtime::requests::channel::HistoryMode;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Block {
  pub width: usize,
  pub valid: usize,
}

impl Block {
  pub const SINGLE: Self = Self { width: 1, valid: 1 };
}

pub(super) struct History {
  tokens: Vec<u32>,
  blocks: Vec<Block>,
  stop: StopReason,
  fixed: bool,
}

impl History {
  pub fn completed(
    prompt: &[u32],
    predictions: &[u32],
    blocks: Vec<Block>,
    stop: StopReason,
    fixed: bool,
  ) -> Result<Self> {
    if !(stop == StopReason::Prefix && predictions.is_empty()
      || stop.is_generation() && !predictions.is_empty())
    {
      return Err("Only completed generation or fixed prefixes can be retained".into());
    }
    let tokens = [prompt, predictions].concat();
    let history = Self {
      tokens,
      blocks,
      stop,
      fixed: fixed || stop == StopReason::Prefix,
    };
    if history.committed()
      != history
        .blocks
        .iter()
        .map(|block| block.valid)
        .sum::<usize>()
    {
      return Err("Committed Qwen rows disagree with the history".into());
    }
    Ok(history)
  }

  pub fn committed(&self) -> usize {
    self.tokens.len() - usize::from(self.stop.is_generation())
  }

  /// Select the matching block only when the next prompt would otherwise
  /// discard history or start with a fragment of single-row calls.
  pub(super) fn select_prefix(
    &mut self,
    prompt: &[u32],
    width: usize,
    rows: usize,
    tail: usize,
  ) -> Result<bool> {
    if rows == 0 || width == 0 || rows > self.committed() || !rows.is_multiple_of(width) {
      return Err("Invalid recurrent checkpoint position".into());
    }
    let complete = prompt.starts_with(&self.tokens);
    // An intact history can be closer than one configured M1 tail to the
    // next boundary. Avoid replaying almost an entire block in that case.
    let next = self.committed().next_multiple_of(width).min(prompt.len());
    let leading = next.saturating_sub(self.committed());
    if (self.fixed && !complete)
      || (complete && leading <= tail)
      || rows >= prompt.len()
      || !prompt.starts_with(&self.tokens[..rows])
    {
      return Ok(false);
    }
    let mut committed = 0;
    let last = self
      .blocks
      .iter()
      .position(|block| {
        committed += block.valid;
        committed == rows
      })
      .ok_or("Recurrent checkpoint falls inside a block")?;
    self.tokens.truncate(rows);
    self.blocks.truncate(last + 1);
    self.stop = StopReason::Prefix;
    Ok(true)
  }

  /// The token file includes the unconsumed prediction. Write the index last.
  pub fn save(&self, dir: &Path) -> Result<()> {
    write_words(&dir.join("tokens.u32"), &self.tokens, u32::to_le_bytes)?;
    let mut blocks = String::from("position\twidth\tvalid\n");
    let mut position = 0;
    for block in &self.blocks {
      writeln!(blocks, "{position}\t{}\t{}", block.width, block.valid)?;
      position += block.valid;
    }
    save_results(&dir.join("blocks.tsv"), blocks.as_bytes())?;
    let index = format!(
      "committed_rows\tpending_rows\tstop_reason\n{}\t{}\t{}\n",
      self.committed(),
      usize::from(self.stop.is_generation()),
      self.stop.label()
    );
    save_results(&dir.join("state.tsv"), index.as_bytes())?;
    Ok(())
  }
}

pub(super) struct Plan {
  pub blocks: Vec<Block>,
  first: usize,
  // Recompute executes from block zero but must preserve the recorded prefix widths.
  prefix_blocks: usize,
  previous_width: Option<usize>,
  pub committed: usize,
  pub reused: usize,
  pub status: &'static str,
  pub fixed: bool,
}

impl Plan {
  pub(super) fn with_checkpoint(
    mut previous: Option<History>,
    checkpoint: Option<usize>,
    mode: HistoryMode,
    prompt: &[u32],
    count: usize,
    tail: usize,
    capacity: usize,
  ) -> Result<(Self, bool)> {
    let restore = match (previous.as_mut(), checkpoint, mode) {
      (Some(prior), Some(rows), HistoryMode::Retain) => {
        prior.select_prefix(prompt, count, rows, tail)?
      }
      _ => false,
    };
    Ok((
      Self::new(previous, mode, prompt, count, tail, capacity)?,
      restore,
    ))
  }

  /// The crossover counts only rows still to consume. A wide graph already
  /// inside a pipeline costs less than a cold first block, so do not apply
  /// the same threshold to a tail behind other wide blocks.
  pub(super) fn staged(
    previous: Option<History>,
    checkpoint: Option<usize>,
    mode: HistoryMode,
    prompt: &[u32],
    capacity: usize,
    adaptive: Option<usize>,
  ) -> Result<(Self, bool)> {
    let usual =
      |history, point| Self::with_checkpoint(history, point, mode, prompt, 128, 2, capacity);
    let Some(limit) = adaptive else {
      return usual(previous, checkpoint);
    };
    if !(1..=12).contains(&limit) {
      return Err("Expected a measured M1 crossover between 1 and 12 rows".into());
    }
    let mut point = checkpoint;
    if mode == HistoryMode::Retain {
      let live = previous.as_ref().ok_or("Missing continuation state")?;
      if prompt.starts_with(&live.tokens) {
        let committed = live.committed();
        let added = prompt.len() - committed;
        if added <= limit {
          // The last prediction has no KV yet. Preserve it in the new M1 suffix.
          point = None;
        } else if point.is_none()
          && !live.fixed
          && committed.next_multiple_of(128).min(prompt.len()) - committed > limit
        {
          // Without an aligned checkpoint a short history can otherwise cause
          // up to 127 M1 calls before the first supported wide position.
          let mut plan = Self::new(None, HistoryMode::Reset, prompt, 128, 2, capacity)?;
          plan.status = "recomputed";
          return Ok((plan, false));
        }
      }
    }
    let (mut plan, restore) = usual(previous, point)?;
    let pending = prompt.len() - plan.reused;
    if pending <= limit && mode != HistoryMode::Recompute {
      plan.blocks.truncate(plan.first);
      plan
        .blocks
        .extend(std::iter::repeat_n(Block::SINGLE, pending));
    }
    Ok((plan, restore))
  }

  // A template can rewrite even an aligned prompt. Keep the last earlier boundary.
  pub(super) fn checkpoint_rows(prompt: &[u32], count: usize) -> usize {
    prompt.len().saturating_sub(1) / count * count
  }

  /// Split newly requested wide blocks only. Older entries describe the
  /// exact state on the device and must remain valid for later checkpoints.
  pub(super) fn split_prompt(&mut self, order: super::stages::Order) {
    let pending = self.blocks.split_off(self.prefix_blocks);
    // Neither the saved prefix nor an unaligned leading fragment feeds
    // the wide pipeline. Keep the same decision throughout the new suffix.
    let order = order.for_prompt(
      pending
        .iter()
        .filter(|block| block.width == 128)
        .map(|block| block.valid)
        .sum(),
    );
    let mut first = true;
    for block in pending {
      if block.width != 128 {
        self.blocks.push(block);
        continue;
      }
      // Only the last piece may be padded. Never cross a checkpoint boundary.
      let mut offset = if first { 0 } else { block.width };
      let mut remaining = block.valid;
      while remaining > 0 {
        let width = order.next_rows(block.width, offset, remaining);
        let valid = width.min(remaining);
        self.blocks.push(Block { width, valid });
        offset += valid;
        remaining -= valid;
      }
      first = false;
    }
  }

  pub fn new(
    previous: Option<History>,
    mode: HistoryMode,
    prompt: &[u32],
    count: usize,
    tail: usize,
    capacity: usize,
  ) -> Result<Self> {
    if !matches!(count, 1 | 32 | 64 | 128) || (count > 1 && tail >= count) {
      return Err("Invalid Qwen graph width or single-row tail".into());
    }
    let mut plan = Self {
      blocks: Vec::new(),
      first: 0,
      prefix_blocks: 0,
      previous_width: None,
      committed: 0,
      reused: 0,
      status: "reset",
      fixed: false,
    };
    let mut position = 0;
    if mode != HistoryMode::Reset {
      let previous = previous.ok_or("No completed Qwen history in this conversation")?;
      plan.fixed = previous.fixed;
      if prompt.starts_with(&previous.tokens) {
        position = if previous.stop == StopReason::Prefix {
          previous.committed()
        } else {
          retained_positions(Some(&previous.tokens), prompt)?
        };
        plan.blocks = previous.blocks;
        plan.prefix_blocks = plan.blocks.len();
        if mode == HistoryMode::Retain {
          plan.first = plan.prefix_blocks;
          plan.reused = position;
          plan.status = "retained";
        } else {
          plan.status = "recomputed";
        }
      } else if plan.fixed {
        return Err("Fixed replay requires its exact primed prefix".into());
      } else {
        // No compatible saved prefix survived the template change.
        plan.status = "template_changed";
      }
    }
    if position >= prompt.len() || prompt.len() > capacity {
      return Err("Qwen history needs at least one new row within capacity".into());
    }

    // Only aligned absolute positions are legal for a wide attention graph.
    // M1 covers a leading fragment. Plan the remaining aligned suffix locally.
    let aligned = position.next_multiple_of(count).min(prompt.len());
    plan
      .blocks
      .extend(std::iter::repeat_n(Block::SINGLE, aligned - position));
    if aligned < prompt.len() {
      let suffix = &prompt[aligned..];
      let schedule = PromptPlan::new(suffix.len(), count, tail, capacity - aligned)?;
      for (_, ids, wide) in schedule.chunks(0, suffix) {
        plan.blocks.push(Block {
          width: if wide { count } else { 1 },
          valid: ids.len(),
        });
      }
    }
    plan.committed = plan.reused;
    Ok(plan)
  }

  pub fn consume<T>(
    &mut self,
    input: &[u32],
    start: usize,
    phase: Phase,
    mut execute: impl FnMut(usize, &[u32], usize, bool) -> Result<T>,
  ) -> Result<T> {
    if start != self.committed || (phase == Phase::Prefill) != (start == self.reused) {
      return Err("Qwen generation and committed positions differ".into());
    }
    let first = if phase == Phase::Decode {
      self.blocks.push(Block::SINGLE);
      self.blocks.len() - 1
    } else {
      self.first
    };
    let mut last = None;
    for &block in &self.blocks[first..] {
      let offset = self.committed - start;
      let ids = input
        .get(offset..offset + block.valid)
        .ok_or("Invalid committed Qwen block")?;
      // Refresh every graph on first use and after each width change.
      // This includes returning to M128 after an unaligned M1 fragment.
      let ranged = self.previous_width == Some(block.width);
      last = Some(execute(self.committed, ids, block.width, ranged)?);
      self.previous_width = Some(block.width);
      self.committed += block.valid;
    }
    if self.committed != start + input.len() {
      return Err("Qwen generation did not consume the complete input".into());
    }
    last.ok_or_else(|| "Missing Qwen generation input".into())
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn split_valid_rows_only_at_aligned_boundaries() -> Result<()> {
    let mut p = Plan::new(None, HistoryMode::Reset, &[0; 300], 128, 2, 512)?;
    p.split_prompt(super::super::stages::Order::HalfEnds);
    let mut calls = vec![];
    p.consume(&[0; 300], 0, Phase::Prefill, |pos, ids, width, ranged| {
      calls.push((pos, ids.len(), width, ranged));
      Ok(())
    })?;
    assert_eq!(
      calls,
      [
        (0, 64, 64, false),
        (64, 64, 64, true),
        (128, 128, 128, false),
        (256, 44, 64, false)
      ]
    );
    let mut plan = Plan::new(None, HistoryMode::Reset, &[0; 300], 128, 2, 512)?;
    plan.split_prompt(super::super::stages::Order::Half);
    calls.clear();
    plan.consume(&[0; 300], 0, Phase::Prefill, |pos, ids, width, ranged| {
      calls.push((pos, ids.len(), width, ranged));
      Ok(())
    })?;
    assert_eq!(calls.len(), 5);
    for (i, &(pos, n, width, _)) in calls.iter().enumerate() {
      assert_eq!((pos, n, width), (i * 64, 64.min(300 - i * 64), 64));
    }
    Ok(())
  }
  use HistoryMode::*;

  #[test]
  fn adaptive_widths_use_only_the_new_suffix_after_restore() -> Result<()> {
    use super::super::stages::Order::{Adaptive, AdaptiveSmall};
    for (order, extra, expected) in [
      (Adaptive, 145, vec![64, 64, 32]),
      (Adaptive, 657, vec![64, 64, 128, 128, 128, 128, 32]),
      (AdaptiveSmall, 72, vec![64, 8]),
      (AdaptiveSmall, 77, vec![64, 16]),
      (AdaptiveSmall, 648, vec![64, 64, 128, 128, 128, 128, 8]),
    ] {
      let prefix = [7; 641];
      let mut initial = plan(None, Reset, &prefix);
      initial.split_prompt(Adaptive);
      let prior = History::completed(&prefix, &[], initial.blocks, StopReason::Prefix, true)?;
      let prompt = vec![7; 640 + extra];
      let (mut next, restored) = Plan::staged(Some(prior), Some(640), Retain, &prompt, 2048, None)?;
      assert!(restored && next.reused == 640);
      next.split_prompt(order);
      let mut calls = Vec::new();
      next.consume(&prompt[640..], 640, Phase::Prefill, |pos, _, width, _| {
        assert_eq!(pos % width, 0);
        calls.push(width);
        Ok(())
      })?;
      assert_eq!(calls, expected);
    }
    Ok(())
  }

  #[test]
  fn fit_replays_only_new_aligned_chunks_and_preserves_the_checkpoint() -> Result<()> {
    use super::super::stages::Order::{Fit32, Fit64};
    for (order, narrow) in [(Fit32, 32), (Fit64, 16)] {
      for (n, last) in [(65, 1), (77, narrow), (81, 32), (97, 64)] {
        let prefix = [7; 129];
        let mut initial = plan(None, Reset, &prefix);
        initial.split_prompt(order);
        let history = History::completed(&prefix, &[], initial.blocks, StopReason::Prefix, true)?;
        let prompt = vec![7; 128 + n];
        let (mut next, restore) =
          Plan::staged(Some(history), Some(128), Retain, &prompt, 2048, None)?;
        assert!(restore && next.reused == 128);
        next.split_prompt(order);
        let mut calls = vec![];
        next.consume(
          &prompt[128..],
          128,
          Phase::Prefill,
          |pos, ids, width, ranged| {
            calls.push((pos, ids.len(), width, ranged));
            Ok(())
          },
        )?;
        assert_eq!(
          calls,
          [(128, 64, 64, false), (192, n - 64, last, last == 64)]
        );
      }
    }
    Ok(())
  }

  fn plan(history: Option<History>, mode: HistoryMode, prompt: &[u32]) -> Plan {
    Plan::new(history, mode, prompt, 128, 2, 2048).unwrap()
  }

  fn prior(input: &[u32], predictions: &[u32], stop: StopReason) -> History {
    let mut first = plan(None, Reset, input);
    first.blocks.extend(std::iter::repeat_n(
      Block::SINGLE,
      predictions.len().saturating_sub(1),
    ));
    History::completed(input, predictions, first.blocks, stop, false).unwrap()
  }

  #[test]
  fn first64_recompute_splits_only_the_first_new_block() -> Result<()> {
    use super::super::stages::Order::HalfFirst;
    let prefix = [7; 256];
    let mut initial = plan(None, Reset, &prefix);
    initial.split_prompt(HalfFirst);
    let old = || {
      History::completed(
        &prefix,
        &[],
        initial.blocks.clone(),
        StopReason::Prefix,
        true,
      )
    };
    let mut retained = plan(Some(old()?), Retain, &[7; 384]);
    let mut replay = plan(Some(old()?), Recompute, &[7; 384]);
    retained.split_prompt(HalfFirst);
    replay.split_prompt(HalfFirst);
    assert_eq!((retained.first, replay.first), (3, 0));
    assert_eq!(replay.blocks, retained.blocks);
    assert_eq!(
      replay.blocks,
      [64, 64, 128, 64, 64].map(|width| Block {
        width,
        valid: width
      })
    );
    Ok(())
  }

  #[test]
  fn measured_crossover_requires_exact_live_tokens_and_excludes_the_last_prediction() {
    let retained = || Some(prior(&[7; 252], &[7, 7], StopReason::MaxNewTokens));
    let run = |p: &[u32], n| Plan::staged(retained(), Some(128), Retain, p, 2048, Some(n)).unwrap();
    let (p, restore) = run(&[7; 258], 5);
    assert!(!restore && p.reused == 253 && p.blocks[p.first..] == [Block::SINGLE; 5]);
    let (p, restore) = run(&[7; 259], 5);
    assert!(restore && p.reused == 128);
    let mut changed = [7; 258];
    changed[253] = 8;
    let (p, restore) = run(&changed, 5);
    assert!(restore && p.reused == 128);
    changed[100] = 8;
    let (p, restore) = run(&changed, 5);
    assert!(!restore && p.reused == 0);
    let short = prior(&[1; 10], &[1], StopReason::MaxNewTokens);
    let (p, restore) = Plan::staged(Some(short), None, Retain, &[1; 83], 2048, Some(5)).unwrap();
    assert!(!restore && p.reused == 0 && p.blocks.len() == 1);
  }

  #[test]
  fn checkpoint_requires_the_actual_block_prefix_and_respects_fixed_inputs() {
    let mut prompt = vec![1; 162];
    let make = || prior(&[1; 134], &[2, 3], StopReason::MaxNewTokens);
    let mut old = make();
    assert!(old.select_prefix(&prompt, 128, 128, 2).unwrap());
    let restored = plan(Some(old), Retain, &prompt);
    assert_eq!(restored.reused, 128);
    assert_eq!(restored.blocks.last().unwrap().valid, 34);
    assert!(!restored.fixed);

    let mut old = make();
    old.fixed = true;
    assert!(!old.select_prefix(&prompt, 128, 128, 2).unwrap());
    assert!(Plan::new(Some(old), Retain, &prompt, 128, 2, 2048).is_err());
    prompt[127] = 90;
    assert!(!make().select_prefix(&prompt, 128, 128, 2).unwrap());
    assert!(make().select_prefix(&prompt, 128, 129, 2).is_err());
  }

  #[test]
  fn keep_live_state_for_a_short_aligned_append_or_a_short_remainder() {
    for (h, extra, restore) in [(1151, 32, false), (1025, 32, true), (1056, 1, false)] {
      let input = vec![1; h + extra];
      let mut old = prior(&input[..h], &[], StopReason::Prefix);
      assert_eq!(old.select_prefix(&input, 128, 1024, 2).unwrap(), restore);
      let next = plan(Some(old), Retain, &input);
      assert_eq!(next.reused, if restore { 1024 } else { h });
      assert_eq!(
        next.blocks[next.first..]
          .iter()
          .map(|b| b.valid)
          .sum::<usize>(),
        input.len() - next.reused
      );
    }
  }

  #[test]
  fn fixed_points_change_history_and_valid_rows_independently() {
    for (history, added) in [(128, 32), (1536, 32), (128, 128)] {
      let prefix = vec![5; history];
      let prompt = [prefix.as_slice(), &vec![7; added]].concat();
      let old = || Some(prior(&prefix, &[], StopReason::Prefix));
      let retained = plan(old(), Retain, &prompt);
      let recomputed = plan(old(), Recompute, &prompt);
      assert_eq!(retained.reused, history);
      assert!(retained.fixed && recomputed.fixed);
      assert_eq!(recomputed.reused, 0);
      assert_eq!(retained.blocks, recomputed.blocks);
      assert_eq!(
        &retained.blocks[retained.first..],
        &[Block {
          width: 128,
          valid: added
        }]
      );
      assert!(Plan::new(old(), Retain, &prefix, 128, 2, 2048).is_err());
      assert!(Plan::new(old(), Retain, &[3, 4], 128, 2, 2048).is_err());
    }
  }

  #[test]
  fn decode_then_unaligned_expansion_replays_the_original_blocks() {
    let prefix = vec![7; 118];
    let predictions = [11, 12, 13, 14];
    let old = || Some(prior(&prefix, &predictions, StopReason::MaxNewTokens));
    let prompt = [&prefix[..], &predictions, &vec![4; 136]].concat();
    let retained = plan(old(), Retain, &prompt);
    let recomputed = plan(old(), Recompute, &prompt);
    assert_eq!(retained.reused, 121);
    assert_eq!(prompt[retained.reused], 14);
    assert_eq!(retained.first, 4);
    assert_eq!(recomputed.first, 0);
    assert_eq!(recomputed.blocks, retained.blocks);
    assert_eq!(
      retained.blocks[0],
      Block {
        width: 128,
        valid: 118
      }
    );
    assert_eq!(&retained.blocks[4..11], &[Block::SINGLE; 7]);
    assert_eq!(
      retained.blocks[11],
      Block {
        width: 128,
        valid: 128
      }
    );
    assert_eq!(&retained.blocks[12..], &[Block::SINGLE; 2]);
  }

  #[test]
  fn both_paths_refresh_on_every_width_change_and_commit_only_valid_positions() {
    use crate::runtime::generation::{GenerationPolicy, Mode};
    let policy = GenerationPolicy::new(100, &[99], 2048).unwrap();
    let prefix = vec![7; 118];
    let predictions = [11, 12, 13, 14];
    let prompt = [&prefix[..], &predictions, &vec![4; 167]].concat();
    for mode in [Retain, Recompute] {
      let old = prior(&prefix, &predictions, StopReason::MaxNewTokens);
      let mut plan = plan(Some(old), mode, &prompt);
      let mut consumed = prompt[..plan.reused].to_vec();
      let mut refresh = Vec::new();
      let result = policy
        .run(
          &prompt,
          Mode::Generate(3),
          plan.reused,
          |ids, start, phase| {
            plan.consume(ids, start, phase, |position, valid, width, ranged| {
              assert_eq!(position, consumed.len());
              assert_eq!(position % width, 0);
              if !ranged {
                refresh.push(position);
              }
              consumed.extend_from_slice(valid);
              Ok(())
            })?;
            Ok(Some(if consumed.len() == prompt.len() + 2 {
              99
            } else {
              8
            }))
          },
        )
        .unwrap();
      assert_eq!(result.ids, [8, 8, 99]);
      assert_eq!(consumed, [&prompt[..], &[8, 8]].concat());
      assert_eq!(plan.committed, 291);
      assert_eq!(
        refresh,
        if mode == Retain {
          vec![121, 128, 289]
        } else {
          vec![0, 118, 128, 289]
        }
      );
      assert!(plan
        .consume(&[99], 292, Phase::Decode, |_, _, _, _| -> Result<()> {
          unreachable!()
        })
        .is_err());
    }
  }

  #[test]
  fn even_first_token_eos_must_match_and_be_consumed() {
    for eos in [248044, 248046] {
      let old = || Some(prior(&[1, 2, 3], &[eos], StopReason::Eos));
      let prompt = [1, 2, 3, eos, 6];
      let retained = plan(old(), Retain, &prompt);
      assert_eq!(retained.reused, 3);
      assert_eq!(&retained.blocks[retained.first..], &[Block::SINGLE; 2]);
      for mode in [Retain, Recompute] {
        for changed in [[1, 2, 3, 6], [1, 9, 3, eos]] {
          let fallback = plan(old(), mode, &changed);
          assert_eq!(fallback.status, "template_changed");
          assert_eq!(fallback.reused, 0);
          assert_eq!(fallback.blocks, plan(None, Reset, &changed).blocks);
        }
      }
      assert_eq!(plan(old(), Reset, &prompt).reused, 0);
    }
  }

  #[test]
  fn incomplete_or_unavailable_history_cannot_be_used() {
    assert!(History::completed(&[1], &[2], vec![], StopReason::Eos, false).is_err());
    for mode in [Retain, Recompute] {
      assert!(Plan::new(None, mode, &[1], 128, 2, 2048).is_err());
    }
    let prior = prior(&vec![8; 2046], &[9], StopReason::MaxNewTokens);
    let mut prompt = prior.tokens.clone();
    prompt.push(7);
    let end = plan(Some(prior), Retain, &prompt);
    assert_eq!(end.reused, 2046);
    assert_eq!(&end.blocks[end.first..], &[Block::SINGLE; 2]);
    assert!(Plan::new(None, Reset, &vec![1; 2049], 128, 2, 2048).is_err());
  }
}
