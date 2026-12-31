//! Optional host timings. Transfers include synchronous waits. They are not bus counters.
use super::{history::SHORT, View};
use std::time::{Duration, Instant};

/// Each bit identifies a consumer block (position / width). Commit and execution
/// can fall in different phases when the owner overlaps the next wide write.
#[derive(Clone, Copy, Default)]
pub(super) struct History {
  wide: u32,
  short: u32,
  writes: u32,
  short_writes: u32,
  narrow: usize,
}

impl History {
  pub(super) fn execute(&mut self, view: View, pos: usize) {
    if view.rows > 1 {
      let bit = 1u32 << (pos / view.rows);
      self.wide |= bit;
      if view.capacity == SHORT {
        self.short |= bit;
      }
    } else {
      self.narrow += 1;
    }
  }

  pub(super) fn commit(&mut self, view: View, pos: usize) {
    let bit = 1u32 << (pos / view.rows);
    self.writes |= bit;
    if view.capacity == SHORT {
      self.short_writes |= bit;
    }
  }

  pub(super) fn add(&mut self, other: Self) {
    self.wide |= other.wide;
    self.short |= other.short;
    self.writes |= other.writes;
    self.short_writes |= other.short_writes;
    self.narrow += other.narrow;
  }

  fn fields(self) -> String {
    if self.wide == 0 && self.narrow == 0 {
      return String::new();
    }
    format!(
      " wide_mask={} short_mask={} wide_commit_mask={} short_commit_mask={} m1_calls={}",
      self.wide, self.short, self.writes, self.short_writes, self.narrow
    )
  }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Detail {
  pub parts: [u128; 7],
  pub io: [u128; 8],
  pub narrow_bytes: usize,
  pub wide_bytes: usize,
  pub after_handoff: u128,
  pub concurrent: u128,
  pub history: History,
  calls: usize,
}

pub(super) fn lap(clock: &mut Option<Instant>) -> u128 {
  let Some(previous) = clock else { return 0 };
  let now = Instant::now();
  let time = now.duration_since(*previous);
  *previous = now;
  time.as_micros()
}

impl Detail {
  fn add(&mut self, sample: &Self) {
    self.calls += 1;
    self.narrow_bytes += sample.narrow_bytes;
    self.wide_bytes += sample.wide_bytes;
    self.after_handoff += sample.after_handoff;
    self.concurrent += sample.concurrent;
    self.history.add(sample.history);
    for (target, part) in self.parts.iter_mut().zip(sample.parts) {
      *target += part;
    }
    for (target, part) in self.io.iter_mut().zip(sample.io) {
      *target += part;
    }
  }

  fn print(&self, phase: &str, layer: usize) {
    let [select, input, attention, route, relay, ffn, output] = self.parts;
    let [wide, narrow, bundle, upload, hidden, kv, finite, pack] = self.io;
    println!(
      "moe_phase={phase} layer={layer} calls={} select_us={select} input_us={input} \
       attention_us={attention} route_us={route} relay_us={relay} ffn_us={ffn} \
       output_us={output} wide_write_us={wide} narrow_write_us={narrow} \
       bundle_us={bundle} upload_us={upload} hidden_read_us={hidden} kv_read_us={kv} \
       check_us={finite} pack_us={pack} wide_bytes={} narrow_bytes={} \
       after_handoff_us={} concurrent_us={}{}",
      self.calls,
      self.wide_bytes,
      self.narrow_bytes,
      self.after_handoff,
      self.concurrent,
      self.history.fields()
    );
  }
}

#[derive(Default)]
pub(super) struct Profile {
  layers: [Vec<Detail>; 4],
  pub forward: Duration,
  pub head: Duration,
  pub tail: Option<[(u64, u64); 4]>,
}

impl Profile {
  pub fn record(
    &mut self,
    position: usize,
    rows: usize,
    width: usize,
    prompt: usize,
    layers: &[Detail],
    stages: [(u64, u64); 4],
  ) {
    let group = match (rows, position) {
      (valid, p) if valid < width && p < prompt => {
        self.tail = Some(stages);
        2
      }
      (1, p) if p == prompt => 3,
      (1, _) => return,
      (_, 0) => 0,
      _ => 1,
    };
    let totals = &mut self.layers[group];
    totals.resize(layers.len(), Detail::default());
    for (total, sample) in totals.iter_mut().zip(layers) {
      total.add(sample);
    }
  }

  pub fn print(&self, count: usize) {
    if !self.forward.is_zero() {
      println!(
        "moe_prefill_us={} moe_greedy_us={}",
        self.forward.as_micros(),
        self.head.as_micros()
      );
    }
    if let Some(tail) = &self.tail {
      println!("moe_tail_stages_us={:?}", &tail[..count]);
    }
    for (phase, layers) in ["first", "next", "tail", "second"]
      .into_iter()
      .zip(&self.layers)
    {
      for (index, layer) in layers.iter().enumerate() {
        layer.print(phase, index);
      }
    }
  }
}

#[cfg(test)]
mod tests {
  use super::super::M;
  use super::*;
  use crate::text::resident::window::LONG;

  #[test]
  fn a_full_m64_block_is_not_a_tail() {
    let mut profile = Profile::default();
    for (pos, rows) in [(0, 64), (64, 64), (128, 1), (129, 1), (130, 1), (131, 1)] {
      profile.record(pos, rows, 64, 130, &[Detail::default()], [(0, 0); 4]);
    }
    assert_eq!(profile.layers.map(|group| group[0].calls), [1, 1, 2, 1]);
  }

  #[test]
  fn short_history_proof_distinguishes_early_writes_and_m1_append() {
    for (width, blocks, exec, writes) in [
      (M, 3, 7, 6),
      (M, 4, 15, 14),
      (M, 16, 65535, 65534),
      (64, 6, 63, 62),
      (64, 7, 127, 126),
      (64, 32, u32::MAX, u32::MAX - 1),
    ] {
      let short = SHORT / width;
      let mut total = History::default();
      for i in 0..blocks {
        let mut view = View::new(LONG, 512, width);
        if i < short {
          view.capacity = SHORT;
        }
        total.execute(view, i * width);
        if i + 1 < blocks {
          let mut early = History::default();
          if i + 1 == short {
            view.capacity = LONG;
          }
          early.commit(view, (i + 1) * width);
          total.add(early);
        }
      }
      if blocks * width < LONG {
        total.execute(View::new(LONG, 512, 1), blocks * width);
      }
      assert_eq!(total.narrow, usize::from(blocks * width < LONG));
      let mask = if width == 64 { 63 } else { 7 };
      assert_eq!((total.wide, total.short), (exec, mask));
      assert_eq!((total.writes, total.short_writes), (writes, mask - 1));
    }
    assert_eq!(History::default().fields(), "");
  }
}
