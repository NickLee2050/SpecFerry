//! Two consecutive 32-row submissions for a single M64 projection and FFN.
//! The pool only sees owned CPU data. Both transfer callbacks stay on the owner.
use super::{BlockKernel, DeltaM1, DeltaTeam, Dispatch, Instant, ThreadClock, Workers, PAIRED};

type Transfer = (Instant, Instant);

#[derive(Debug)]
pub(crate) struct SplitTimes {
  pub layer_index: usize,
  pub first_end: Instant,
  pub second_queue: Instant,
  pub second_start: Instant,
  pub read: Transfer,
  pub write: Transfer,
}

impl DeltaTeam {
  fn check_halves(&self, workers: &Workers) -> Result<(), String> {
    if !self.block_prefill
      || self.threads != 4
      || self.shared.is_none()
      || self.downstream.is_some()
      || self.permits.is_some()
      || workers.block.kernel != BlockKernel::Rows8Window
    {
      return Err("Split transfers require four shared Rows8Window workers".into());
    }
    Ok(())
  }

  pub(crate) fn check_split_transfer(&self) -> Result<(), String> {
    let workers = self
      .workers
      .try_lock()
      .map_err(|_| "Concurrent DeltaNet submission")?;
    self.check_halves(&workers)
  }

  /// The first projection half has been read. Leave the last mixed half for
  /// the caller to upload after the last collection. On failure discard state.
  pub(crate) fn advance_halves(
    &self,
    layer: &mut DeltaM1,
    projection: &mut [u16],
    mixed: &mut [u16],
    overlap: bool,
    mut read_tail: impl FnMut(&mut [u16]) -> Result<(), String>,
    mut write_head: impl FnMut(&[u16]) -> Result<(), String>,
  ) -> Result<(), String> {
    if projection.len() != 64 * PAIRED.projection
      || mixed.len() != 64 * PAIRED.value
      || layer.0.shape.group != PAIRED.group
      || !layer.0.silu
    {
      return Err("Expected a full Qwen3.5-9B M64 projection".into());
    }
    let mut workers = self
      .workers
      .try_lock()
      .map_err(|_| "Concurrent DeltaNet submission")?;
    self.check_halves(&workers)?;
    let clock = workers
      .block
      .timing
      .is_some()
      .then(ThreadClock::start)
      .transpose()?;
    let (a, b) = projection.split_at_mut(32 * PAIRED.projection);
    let (x, y) = mixed.split_at_mut(32 * PAIRED.value);
    let first = self.half(&mut workers, layer, a, x, overlap, || read_tail(b))?;
    let second = self.half(&mut workers, layer, b, y, overlap, || write_head(x))?;
    let span = if let (Some((first, read)), Some((second, write))) = (first, second) {
      let (queue, start, first_end) = first;
      let (second_queue, second_start, end) = second;
      let mut times = workers.block.times()?;
      let layer_index = times.dispatches.len();
      times.splits.push(SplitTimes {
        layer_index,
        first_end,
        second_queue,
        second_start,
        read,
        write,
      });
      Some((queue, start, end))
    } else {
      None
    };
    self.record_rows(&workers.block, clock, span)
  }

  fn half(
    &self,
    workers: &mut Workers,
    layer: &DeltaM1,
    projection: &[u16],
    mixed: &mut [u16],
    overlap: bool,
    mut transfer: impl FnMut() -> Result<(), String>,
  ) -> Result<Option<(Dispatch, Transfer)>, String> {
    let timed = workers.block.timing.is_some();
    let mut range = None;
    let mut owner = || {
      let start = timed.then(Instant::now);
      transfer()?;
      range = start.map(|t| (t, Instant::now()));
      Ok(())
    };
    let span = if overlap {
      self.run_rows(workers, layer, projection, mixed, Some(&mut owner))?
    } else {
      let span = self.run_rows(workers, layer, projection, mixed, None)?;
      owner()?;
      span
    };
    Ok(span.zip(range))
  }
}

#[cfg(test)]
mod tests {
  use super::super::{DispatchPool, WIDTH};
  use super::*;
  use std::sync::Arc;

  fn team() -> DeltaTeam {
    let mut team = DeltaTeam::for_decode(4).unwrap().unwrap();
    team.shared = Some(DispatchPool::new().unwrap());
    team.block_prefill = true;
    team
  }

  #[test]
  fn overlap_transfers_after_submission_before_the_last_shard_finishes() {
    use std::sync::mpsc::channel;
    use std::time::Duration;
    let team = team();
    let weights = vec![0.; PAIRED.filter + 2 * PAIRED.heads + WIDTH];
    let layer = DeltaM1::qwen35_9b(&weights).unwrap();
    let input = vec![0; PAIRED.projection];
    let mut output = vec![0x7e00; PAIRED.value];
    let (locked, acquired) = channel();
    let (release, callback) = channel();
    std::thread::scope(|scope| {
      // Keep one rank from finishing until the callback starts. The bounded
      // wait also lets a broken implementation drain instead of hanging.
      let owner = &layer;
      let gate = scope.spawn(move || {
        let _shard = owner.0.shard(0).unwrap();
        locked.send(()).unwrap();
        callback.recv_timeout(Duration::from_secs(5))
      });
      acquired.recv().unwrap();
      let mut workers = team.workers.lock().unwrap();
      team
        .half(&mut workers, &layer, &input, &mut output, true, || {
          assert!(Arc::strong_count(&layer.0) > 1);
          release
            .send(())
            .map_err(|_| "Transfer started after collection".to_string())
        })
        .unwrap();
      gate.join().unwrap().unwrap();
      assert_eq!(Arc::strong_count(&layer.0), 1);
    });
  }

  #[test]
  fn failed_owner_transfer_drains_every_submitted_shard() {
    let mut team = team();
    assert!(team.check_split_transfer().is_err());
    let weights = vec![0.; PAIRED.filter + 2 * PAIRED.heads + WIDTH];
    let layer = DeltaM1::qwen35_9b(&weights).unwrap();
    let input = vec![0; PAIRED.projection];
    let mut output = vec![0x7e00; PAIRED.value];
    let owner = std::thread::current().id();
    for overlap in [true, false] {
      let mut calls = 0;
      let mut workers = team.workers.lock().unwrap();
      let failed = team.half(&mut workers, &layer, &input, &mut output, overlap, || {
        assert_eq!(owner, std::thread::current().id());
        calls += 1;
        Err("test transfer error".into())
      });
      assert_eq!(failed.unwrap_err(), "test transfer error");
      assert_eq!(calls, 1);
      assert_eq!(Arc::strong_count(&workers.block), 1);
      assert_eq!(Arc::strong_count(&layer.0), 1);
      drop(workers);
      team.set_block_kernel(BlockKernel::Original).unwrap();
    }
  }

  #[test]
  #[cfg(target_arch = "aarch64")]
  fn split_full_rows_preserve_output_state_and_logical_dispatch_counts() {
    use super::super::from_float;
    use std::cell::Cell;
    if !std::arch::is_aarch64_feature_detected!("neon") {
      return;
    }
    let mut team = team();
    team.set_block_kernel(BlockKernel::Rows8Window).unwrap();
    team.check_split_transfer().unwrap();
    let sample = |i: usize| ((i * 31 % 257) as f32 - 128.) / 256.;
    let weights = (0..PAIRED.filter + 2 * PAIRED.heads + WIDTH)
      .map(sample)
      .collect::<Vec<_>>();
    let make = || DeltaM1::qwen35_9b(&weights).unwrap();
    let mut reference = make();
    let input = (0..64 * PAIRED.projection)
      .map(|i| from_float(sample(i)))
      .collect::<Vec<_>>();
    let mut expected = vec![0; 64 * PAIRED.value];
    team
      .advance_rows(&mut reference, &input, &mut expected)
      .unwrap();
    let (taps, state) = reference.snapshot().unwrap();
    let middle = 32 * PAIRED.projection;
    for overlap in [false, true] {
      let mut layer = make();
      let mut features = input.clone();
      features[middle..].fill(0x7e00);
      let mut mixed = vec![0x7e00; expected.len()];
      let phase = Cell::new(0);
      let timed = cfg!(target_os = "linux");
      if timed {
        team.begin_block_timing().unwrap();
      }
      team
        .advance_halves(
          &mut layer,
          &mut features,
          &mut mixed,
          overlap,
          |tail| {
            assert_eq!(phase.replace(1), 0);
            assert!(tail.iter().all(|&v| v == 0x7e00));
            tail.copy_from_slice(&input[middle..]);
            Ok(())
          },
          |head| {
            assert_eq!(phase.replace(2), 1);
            assert!(head == &expected[..32 * PAIRED.value]);
            Ok(())
          },
        )
        .unwrap();
      assert_eq!(phase.get(), 2);
      assert!(input == features && mixed == expected);
      let (a, b) = layer.snapshot().unwrap();
      assert!(a
        .iter()
        .chain(&b)
        .map(|x| x.to_bits())
        .eq(taps.iter().chain(&state).map(|x| x.to_bits())));
      if timed {
        let times = team.end_block_timing().unwrap();
        assert_eq!(
          (times.calls, times.dispatches.len(), times.splits.len()),
          (1, 1, 1)
        );
        let (queue, first, last) = times.dispatches[0];
        let s = &times.splits[0];
        assert!([
          queue,
          first,
          s.first_end,
          s.second_queue,
          s.second_start,
          last
        ]
        .is_sorted());
        assert!([
          queue,
          s.read.0,
          s.read.1,
          s.second_queue,
          s.write.0,
          s.write.1
        ]
        .is_sorted());
        if !overlap {
          assert!(s.first_end <= s.read.0 && last <= s.write.0);
        }
        assert!(times.pending + times.wait <= times.wall);
      }
    }
  }
}
