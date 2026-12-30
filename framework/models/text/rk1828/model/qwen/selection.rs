//! Cost selection for the four-owner Qwen3.5-9B C2048 pipeline.
//! Score only schedules supported by the existing width and history paths.

use super::super::{stages::Order, Mode, TextModel};
use super::{Block, History, HistoryMode, Plan, Result};
use std::fmt::Write;

#[cfg(test)]
#[path = "selection/tests.rs"]
mod tests;

const CAPACITY: usize = 2048;
const BOUNDARY: usize = 128;
const FIXED: Order = Order::Half;

/// Save one completed recurrent state before a potentially rewritten template suffix.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in super::super) struct CheckpointPolicy {
  block: usize,
  mutable_suffix: usize,
}

impl Default for CheckpointPolicy {
  fn default() -> Self {
    Self {
      block: BOUNDARY,
      mutable_suffix: 1,
    }
  }
}

impl CheckpointPolicy {
  pub(in super::super) fn new(block: usize, mutable_suffix: usize) -> Result<Self> {
    if !matches!(block, 64 | 128) || !(1..=block).contains(&mutable_suffix) {
      return Err("Expected a 64/128-row checkpoint and a suffix of 1..=block rows".into());
    }
    Ok(Self {
      block,
      mutable_suffix,
    })
  }

  pub(in super::super) fn boundary(self, end: usize) -> usize {
    end.saturating_sub(self.mutable_suffix) / self.block * self.block
  }
}

pub(in super::super) struct Decision {
  pub(in super::super) blocks: Vec<Block>,
  estimated_us: u64,
  fixed_us: u64,
  best_us: u64,
  reused: usize,
  restore: bool,
  bound_width: usize,
}

impl Decision {
  /// Only called after generation or during an explicit audit.
  pub(in super::super) fn summary(&self) -> String {
    let mut line = format!(
      concat!(
        "estimated_us={} fixed_us={} best_us={} margin_us={} selected_reuse={} ",
        "restore={} bound_width={} sequence="
      ),
      self.estimated_us,
      self.fixed_us,
      self.best_us,
      margin(self.fixed_us),
      self.reused,
      self.restore,
      self.bound_width,
    );
    for (i, block) in self.blocks.iter().enumerate() {
      let separator = if i == 0 { "" } else { "," };
      write!(line, "{separator}{}:{}", block.width, block.valid).unwrap();
    }
    line
  }
}

// Repeated untraced M64/Fit32 samples varied by up to 97.5 ms for short
// prompts and 3.34% at 257/657 rows. This is a guard, not a confidence interval.
fn margin(fixed_us: u64) -> u64 {
  100_000.max((fixed_us * 35).div_ceil(1_000))
}

#[derive(Clone, Copy)]
struct Request<'a> {
  end: usize,
  widths: &'a [usize],
  shared: bool,
  short_history: bool,
  bound_width: usize,
  alignment: usize,
  checkpoint: Option<usize>,
}

impl<'a> Request<'a> {
  fn new(
    end: usize,
    widths: &'a [usize],
    shared: bool,
    policy: Option<CheckpointPolicy>,
  ) -> Result<Self> {
    Order::cost(widths, shared)?;
    if !(1..=CAPACITY).contains(&end) {
      return Err("Invalid Qwen C2048 input length".into());
    }
    Ok(Self {
      end,
      widths,
      shared,
      short_history: false,
      bound_width: 0,
      alignment: policy.map_or(BOUNDARY, |p| p.block),
      checkpoint: policy.map(|p| p.boundary(end)),
    })
  }

  fn crosses_checkpoint(self, position: usize, rows: usize) -> bool {
    self
      .checkpoint
      .is_some_and(|at| position < at && position + rows > at)
  }

  fn blocks(self, start: usize, order: Order) -> impl Iterator<Item = Block> + 'a {
    let mut position = start;
    let aligned = start.next_multiple_of(self.alignment);
    // If a restored M64 checkpoint splits a logical M128 chunk, its second
    // half starts at offset 64. An M128 must wait for the next absolute boundary.
    let origin = aligned / BOUNDARY * BOUNDARY;
    std::iter::from_fn(move || {
      let remaining = self.end.checked_sub(position).filter(|n| *n > 0)?;
      // Preserve the dialogue's leading fragment and final one- or two-row M1 tail.
      let tail = self.checkpoint.is_some() && remaining <= 2 && self.end % BOUNDARY <= 2;
      let mut width = if position < aligned || tail {
        1
      } else {
        order.next_rows(BOUNDARY, position - origin, remaining)
      };
      // Preserve the candidate's aligned middle even if its first or last
      // M128 would straddle a saved M64 boundary.
      if width == BOUNDARY
        && (!position.is_multiple_of(width) || self.crosses_checkpoint(position, width))
      {
        width /= 2;
      }
      let valid = remaining.min(width);
      position += valid;
      Some(Block { width, valid })
    })
  }

  /// Approximate per-owner microseconds. The graph has a padded cost even
  /// for a short tail. DeltaNet and host contention depend on valid rows.
  fn service(self, position: usize, previous: usize, block: Block) -> u64 {
    let valid = block.valid as u64;
    let width = block.width;
    if width == 1 {
      return if previous == 1 { 99_000 } else { 245_000 };
    }
    let bound = if previous <= 1 {
      self.bound_width
    } else {
      previous
    };
    let switch = if self.widths.contains(&32) && bound > 0 && bound != width {
      40_000
    } else {
      0
    };
    // Selection survives a reset, but an independent or restored sequence
    // still needs its KV prefix copied to the selected attention input.
    let refresh = if previous == width {
      0
    } else {
      78 * position as u64
    };
    let work = if self.short_history {
      Self::window_service(position, previous, width, valid)
    } else {
      self.original_service(previous, width, valid)
    };
    work + refresh + switch
  }

  fn original_service(self, previous: usize, width: usize, valid: u64) -> u64 {
    let graph = match width {
      32 => 185_000 + 3_400 * valid,
      64 => 346_000 + (if self.shared { 1_400 } else { 1_750 }) * valid,
      128 => 590_000 + 2_350 * valid,
      _ => unreachable!(),
    };
    let host = match (previous, self.shared, width) {
      (0, _, 32) => 60_000,
      (0, _, _) => 20_000,
      (_, true, _) => 360 * valid,
      (_, false, 128) => 550 * valid,
      _ => 800 * valid,
    };
    graph + host
  }

  // Qwen3.5-9B W4, four owners. Fixed-width replays at 81 and 257 rows
  // constrain the short path. The 657/1920-row inputs also exercise expansion.
  // Charge the exposed part of a newly selected storage region only once.
  fn window_service(position: usize, previous: usize, width: usize, valid: u64) -> u64 {
    let (fixed, per_row, extra) = match width {
      32 => (190_000, 1_200, 36_000),
      64 => (310_000, 1_200, 66_000),
      128 => (505_000, 1_600, 120_000),
      _ => unreachable!(),
    };
    let work = fixed + per_row * valid;
    if position + 2 * width <= 512 {
      return work;
    }
    let expanding = previous > 1 && position + previous <= 512;
    work + extra + if expanding { 55_000 } else { 0 }
  }

  /// Each owner waits for both the upstream result and its own prior block.
  /// Include pipeline fill and drain, graph selection, handoff and the head.
  fn estimate(
    self,
    start: usize,
    restore: bool,
    fixed: bool,
    blocks: impl Iterator<Item = Block>,
  ) -> Option<u64> {
    let mut ready = [if restore { 22_000 } else { 0 }; 4];
    let mut position = start;
    let mut previous = 0;
    for block in blocks {
      let width = block.width;
      if !self.widths.contains(&width)
        || !position.is_multiple_of(width)
        || !(1..=width).contains(&block.valid)
        || position % BOUNDARY + block.valid > BOUNDARY
        || self.crosses_checkpoint(position, block.valid)
      {
        return None;
      }
      // The fixed path already uses serial attention at the capacity edge.
      // Do not switch to a new graph there without room for both KV windows.
      if !fixed && width > 1 && position + 2 * width > CAPACITY {
        return None;
      }
      let mut service = self.service(position, previous, block);
      position += block.valid;
      if self.checkpoint == Some(position) {
        service += 8_500;
      }
      let mut upstream = 0;
      for clock in &mut ready {
        *clock = upstream.max(*clock) + service;
        upstream = *clock;
      }
      previous = width;
    }
    (position == self.end && start < position).then_some(ready[3] + 35_000)
  }

  fn select(self, start: usize, restore: bool) -> Result<Decision> {
    let fixed_us = self
      .estimate(start, restore, true, self.blocks(start, FIXED))
      .ok_or("Invalid fixed Qwen block sequence")?;
    let mut best_us = fixed_us;
    let mut winner = FIXED;
    // Restrict the search to qualified first, interior and tail combinations.
    // Fit32 also covers a final singleton without requiring a resident M32.
    for order in [
      Order::Fit32,
      Order::Quarter,
      Order::Pipeline,
      Order::HalfFirst,
      Order::HalfLast,
      Order::HalfEnds,
      Order::Adaptive,
    ] {
      // Consecutive M32 calls fill the pipeline earlier than one M64 followed
      // by a short tail. Only the shared-worker path has been calibrated.
      if order == Order::Quarter && (!self.shared || !self.widths.contains(&32)) {
        continue;
      }
      if let Some(us) = self.estimate(start, restore, false, self.blocks(start, order)) {
        if us < best_us {
          best_us = us;
          winner = order;
        }
      }
    }
    let use_best = best_us + margin(fixed_us) < fixed_us;
    let order = if use_best { winner } else { FIXED };
    Ok(Decision {
      blocks: self.blocks(start, order).collect(),
      estimated_us: if use_best { best_us } else { fixed_us },
      fixed_us,
      best_us,
      reused: start,
      restore,
      bound_width: self.bound_width,
    })
  }

  /// A short intact continuation may be cheaper than restoring and replaying
  /// the last block. Check the same saved boundary before skipping a restore.
  fn intact(self, previous: &History, point: usize, prompt: &[u32]) -> Result<Option<Decision>> {
    let start = previous.committed();
    if point == 0
      || !point.is_multiple_of(self.alignment)
      || point > start
      || start >= self.end
      || !prompt.starts_with(&previous.tokens)
    {
      return Ok(None);
    }
    let leading = start.next_multiple_of(self.alignment).min(self.end) - start;
    if !(3..=12).contains(&leading) {
      return Ok(None);
    }
    let mut covered = 0;
    if !previous.blocks.iter().any(|block| {
      covered += block.valid;
      covered == point
    }) {
      return Err("Recurrent checkpoint falls inside a block".into());
    }
    let original = self.select(point, true)?;
    let mut live = self.select(start, false)?;
    if live.estimated_us + margin(original.fixed_us) >= original.estimated_us {
      return Ok(None);
    }
    live.fixed_us = original.fixed_us;
    Ok(Some(live))
  }
}

#[cfg(test)]
fn choose(rows: usize, widths: &[usize], shared: bool) -> Result<Decision> {
  choose_request(rows, widths, shared, false)
}

pub(in super::super) fn choose_request(
  rows: usize,
  widths: &[usize],
  shared: bool,
  short_history: bool,
) -> Result<Decision> {
  let mut request = Request::new(rows, widths, shared, None)?;
  request.short_history = short_history;
  request.select(0, false)
}

pub(in super::super) fn plan(
  previous: Option<History>,
  checkpoint: Option<usize>,
  mode: HistoryMode,
  prompt: &[u32],
  capacity: usize,
  order: Order,
  policy: CheckpointPolicy,
) -> Result<(Plan, bool, Option<Decision>)> {
  if capacity != CAPACITY {
    return Err("Qwen cost selection requires C2048".into());
  }
  TextModel::Qwen35
    .generation_policy(capacity)?
    .validate(prompt, Mode::Prefix)?;
  let (widths, shared): (&[usize], _) = match order {
    Order::Cost { widths, shared, .. } => (widths, shared),
    Order::Half => (&[1, 64], false),
    // Every eligible short bank has these widths. Only M32 and M1 are dispatched.
    Order::Quarter => (&[1, 32, 64], false),
    _ => return Err("Configurable checkpoints need fixed M32/M64 or cost selection".into()),
  };
  let mut request = Request::new(prompt.len(), widths, shared, Some(policy))?;
  request.short_history = matches!(
    order,
    Order::Cost {
      short_history: true,
      ..
    }
  );
  if widths.contains(&32) {
    request.bound_width = previous
      .as_ref()
      .and_then(|p| p.blocks.iter().rev().find(|block| block.width > 1))
      .map_or(0, |block| block.width);
  }
  let intact = match (order, mode, previous.as_ref(), checkpoint) {
    (Order::Cost { .. }, HistoryMode::Retain, Some(prior), Some(rows)) => {
      request.intact(prior, rows, prompt)?
    }
    _ => None,
  };
  let point = if intact.is_some() { None } else { checkpoint };
  let (mut plan, restore) =
    Plan::with_checkpoint(previous, point, mode, prompt, policy.block, 2, capacity)?;
  plan.blocks.truncate(plan.prefix_blocks);
  let fixed = matches!(order, Order::Half | Order::Quarter);
  if fixed || plan.first < plan.prefix_blocks {
    // Preserve saved widths when replaying. For the checkpoint-only control
    // keep the original M1 tail rule, even when the boundary moves to M64.
    let start = plan.blocks.iter().map(|block| block.valid).sum();
    plan
      .blocks
      .extend(request.blocks(start, if fixed { order } else { FIXED }));
    if fixed {
      return Ok((plan, restore, None));
    }
    let cost = request
      .estimate(0, false, true, plan.blocks.iter().copied())
      .ok_or("Invalid saved Qwen block sequence")?;
    let decision = Decision {
      blocks: plan.blocks.clone(),
      estimated_us: cost,
      best_us: cost,
      fixed_us: cost,
      reused: 0,
      restore: false,
      bound_width: request.bound_width,
    };
    return Ok((plan, false, Some(decision)));
  }
  let decision = match intact {
    Some(live) => live,
    None => request.select(plan.reused, restore)?,
  };
  // Reuse the owned history allocation. Only small block descriptors are
  // duplicated for the optional summary; no IDs or model state are copied.
  plan.blocks.extend_from_slice(&decision.blocks);
  Ok((plan, restore, Some(decision)))
}
