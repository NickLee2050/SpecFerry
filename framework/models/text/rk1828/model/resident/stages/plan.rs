//! Use the resident pair. Only the M128 deployment has a calibrated tail estimator.
use super::{Options, M};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TailPolicy {
  Exact,
  M1,
  M128,
  Auto,
}

impl std::str::FromStr for TailPolicy {
  type Err = &'static str;

  fn from_str(value: &str) -> Result<Self, Self::Err> {
    match value {
      "m1" => Ok(Self::M1),
      "m128" => Ok(Self::M128),
      "auto" => Ok(Self::Auto),
      _ => Err("Expected a MoE tail policy m1|m128|auto"),
    }
  }
}

impl TailPolicy {
  pub(super) fn name(self) -> &'static str {
    match self {
      Self::Exact => "exact",
      Self::M1 => "m1",
      Self::M128 => "m128",
      Self::Auto => "auto",
    }
  }
}

#[derive(Clone, Copy, Debug)]
pub struct TailPolicies {
  order: [TailPolicy; 3],
  len: usize,
}

impl std::str::FromStr for TailPolicies {
  type Err = &'static str;

  fn from_str(value: &str) -> Result<Self, Self::Err> {
    let mut list = Self {
      order: [TailPolicy::Exact; 3],
      len: 0,
    };
    for item in value.split(',') {
      let policy = item.parse()?;
      if list.as_slice().contains(&policy) {
        return Err("Duplicate MoE tail policy");
      }
      list.order[list.len] = policy;
      list.len += 1;
    }
    Ok(list)
  }
}

impl TailPolicies {
  pub fn as_slice(&self) -> &[TailPolicy] {
    &self.order[..self.len]
  }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Part {
  pub offset: usize,
  pub valid: usize,
  pub width: usize,
}

#[derive(Clone, Copy)]
pub(super) struct Plan {
  pub(super) block_rows: usize,
  full: usize,
  tail: usize,
  width: usize,
  window: usize,
  overlap: bool,
  estimates: Option<[u64; 2]>,
}

impl Plan {
  pub fn new(rows: usize, options: Options) -> Self {
    let block_rows = options.tokens_per_pass;
    let mut plan = Self {
      block_rows,
      full: rows / block_rows,
      tail: rows % block_rows,
      width: 1,
      window: options.prefill_window,
      overlap: options.overlap_tail,
      estimates: None,
    };
    match options.tail_policy {
      TailPolicy::Exact | TailPolicy::M1 => plan,
      TailPolicy::M128 => {
        plan.width = M;
        plan
      }
      TailPolicy::Auto => {
        let (mut narrow, n) = plan.best_window();
        if plan.tail == 0 {
          return narrow;
        }
        plan.width = M;
        let (mut padded, p) = plan.best_window();
        // Retain the established one-row path. For other remainders keep the single
        // padded block unless the predicted margin exceeds the old serial variation.
        let selected = if plan.tail == 1 || n + p / 100 < p {
          &mut narrow
        } else {
          &mut padded
        };
        selected.estimates = Some([n, p]);
        *selected
      }
    }
  }

  pub fn count(self) -> usize {
    self.full
      + if self.width == 1 {
        self.tail
      } else {
        usize::from(self.tail > 0)
      }
  }

  pub fn part(self, i: usize) -> Part {
    debug_assert!(i < self.count());
    let width = self.block_rows;
    if i < self.full {
      Part {
        offset: i * width,
        valid: width,
        width,
      }
    } else {
      Part {
        offset: self.full * width + (i - self.full),
        valid: if self.width == 1 { 1 } else { self.tail },
        width: self.width,
      }
    }
  }

  pub fn ahead(self, i: usize, pipeline: bool) -> usize {
    if pipeline && (self.part(i).width == self.block_rows || self.overlap) {
      self.window
    } else {
      1
    }
  }

  pub fn print(self, pipeline: bool) {
    let width = if self.tail == 0 { 0 } else { self.width };
    let window = if pipeline { self.window } else { 1 };
    println!(
      "moe_full_blocks={} tail_rows={} tail_width={width} selected_window={window}",
      self.full, self.tail
    );
    if let (true, Some([n, p])) = (pipeline, self.estimates) {
      println!("estimated_m1_us={n} estimated_m128_us={p}");
    }
  }

  fn best_window(mut self) -> (Self, u64) {
    if self.count() <= 3 {
      self.window = 3;
    }
    let time = self.estimate();
    if self.window == 4 {
      let three = Self { window: 3, ..self };
      let shorter = three.estimate();
      if time + shorter / 100 >= shorter {
        return (three, shorter);
      }
    }
    (self, time)
  }

  // Four-stage W6A16 C2048 host observations, microseconds. The first M128 uses the
  // isolated 128-row request; the later M128 costs average blocks 2..15 of 1920.
  // M1 adds the width switch and pending KV once. Its stage split is estimated by
  // layer count from 1025-row TTFT after the wide blocks, then the second-token wait,
  // excluding about 30 ms of embedding and output work common to both candidates.
  fn estimate(self) -> u64 {
    let mut ready = [0; 4];
    let mut returned = [0; 4];
    for i in 0..self.count() {
      let cost = match (self.part(i).width, i) {
        (M, 0) => [630_000, 564_000, 628_000, 580_000],
        (M, _) => [701_000, 627_000, 696_000, 657_000],
        (_, j) if j > 0 && j == self.full => [235_000, 206_000, 235_000, 206_000],
        _ => [168_000, 147_000, 168_000, 147_000],
      };
      let mut arrival = i
        .checked_sub(self.ahead(i, true))
        .map_or(0, |j| returned[j % 4]);
      for (end, service) in ready.iter_mut().zip(cost) {
        *end = arrival.max(*end) + service;
        arrival = *end;
      }
      returned[i % 4] = arrival;
    }
    ready[3]
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn each_real_row_is_submitted_once_with_no_future_rows() {
    for policy in [TailPolicy::M1, TailPolicy::M128, TailPolicy::Auto] {
      for rows in [1, 2, 64, 127, 128, 129, 132, 257, 1025, 1920, 2047, 2048] {
        let plan = Plan::new(
          rows,
          Options {
            tail_policy: policy,
            prefill_window: 4,
            overlap_tail: true,
            ..Options::default()
          },
        );
        let mut actual = 0;
        for i in 0..plan.count() {
          let part = plan.part(i);
          assert_eq!(part.offset, actual);
          assert!(part.valid > 0 && part.valid <= part.width);
          assert!(part.offset + part.width <= 2048);
          if part.valid < part.width {
            assert_eq!(i + 1, plan.count());
          }
          actual += part.valid;
        }
        assert_eq!(actual, rows);
      }
    }
  }

  #[test]
  fn shared_width_respects_capacity() -> super::super::Result<()> {
    use super::super::SharedWidth::*;
    for (rows, chosen) in [
      (1, M),
      (63, M),
      (64, 64),
      (128, 64),
      (384, 64),
      (385, M),
      (2048, M),
    ] {
      assert_eq!(Auto.select(rows)?, chosen);
      assert_eq!(Fixed128.select(rows)?, M);
      assert_eq!(Fixed64.select(rows).is_ok(), rows <= 384);
    }
    Ok(())
  }

  #[test]
  fn m64_prefill_preserves_the_absolute_offset_of_each_m1_tail_row() {
    use super::super::{CompactHistory, HistoryWindow};
    let mut options = Options {
      tokens_per_pass: 64,
      history_window: Some(HistoryWindow::Short),
      compact_history: Some(CompactHistory::Both),
      tail_policy: TailPolicy::M1,
      ..Options::default()
    };
    assert!(options.validate_width().is_ok());
    for rows in [1, 2, 63, 64, 65, 66, 127, 129, 384, 1025, 1920, 2047, 2048] {
      let plan = Plan::new(rows, options);
      assert_eq!(plan.count(), rows / 64 + rows % 64);
      let mut start = 0;
      for i in 0..plan.count() {
        let p = plan.part(i);
        assert_eq!(p.offset, start);
        assert_eq!(p.width, if rows - start >= 64 { 64 } else { 1 });
        assert_eq!(p.valid, p.width);
        assert_eq!(plan.ahead(i, true), if p.width == 64 { 3 } else { 1 });
        start += p.valid;
      }
      assert_eq!(start, rows);
    }
    options.overlap_tail = true;
    let plan = Plan::new(129, options);
    assert_eq!(plan.ahead(2, true), 3);
    assert_eq!(plan.ahead(2, false), 1);
  }

  #[test]
  fn tail_overlap_changes_the_choice_without_changing_capacity() {
    let mut options = Options {
      tail_policy: TailPolicy::Auto,
      prefill_window: 4,
      ..Options::default()
    };
    assert_eq!(Plan::new(129, options).width, 1);
    assert_eq!(Plan::new(132, options).width, M);
    options.overlap_tail = true;
    assert_eq!(Plan::new(132, options).width, 1);
    assert_eq!(Plan::new(191, options).width, M);
    assert_eq!(Plan::new(1920, options).window, 4);
    assert_eq!(Plan::new(384, options).window, 3);
  }
}
