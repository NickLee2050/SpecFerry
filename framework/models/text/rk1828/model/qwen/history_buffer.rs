//! Track one physical repeated-KV input across shape changes and request resets.
//! Only a successful write certifies a zero suffix. A smaller view cannot certify
//! any part of the hidden region, which retains the conservative dirty bound.

use std::ops::Range;

#[derive(Default)]
pub(super) struct HistoryBuffer {
  initialized: usize,
  dirty: usize,
  zeroed: Range<usize>,
}

impl HistoryBuffer {
  fn refresh_end(&self, slots: usize) -> Option<usize> {
    (self.initialized >= slots).then(|| self.dirty.min(slots))
  }

  pub(super) fn required(&self, slots: usize, ranged: bool, refresh: bool) -> Option<usize> {
    // After a shrink, the old dirty bound may be outside the active shape.
    // Inside this view we already cleared every row past its previous prefix.
    if refresh && slots <= self.zeroed.end {
      return Some(self.zeroed.start.min(slots));
    }
    if ranged {
      // An expanding input exposes rows the smaller view never initialized.
      // The common prefix remains resident. Clear every potentially stale row.
      Some(self.refresh_end(slots).unwrap_or(slots))
    } else {
      self.refresh_end(slots).filter(|_| refresh)
    }
  }

  pub(super) fn written(self, slots: usize, position: usize) -> Self {
    // A smaller visible region cannot clear an older, longer hidden suffix.
    Self {
      initialized: self.initialized.max(slots),
      zeroed: position..slots,
      dirty: if self.dirty > slots {
        self.dirty
      } else {
        position
      },
    }
  }
}

#[cfg(test)]
mod tests {
  use super::HistoryBuffer;

  #[test]
  fn history_suffix_survives_shrink_until_cleared() {
    let cold = HistoryBuffer::default();
    let narrow = HistoryBuffer::default().written(384, 384);
    assert_eq!(narrow.required(1920, true, true), Some(1920));
    let stale = narrow.written(1920, 640).written(384, 384);
    assert_eq!(stale.required(1920, true, false), Some(640));
    assert_eq!(stale.required(1920, false, false), None);
    assert_eq!(cold.refresh_end(1920), None);
    let short = cold.written(1920, 64);
    assert_eq!(short.refresh_end(2016), None);
    let long = short.written(2016, 2000);
    assert_eq!(long.refresh_end(1920), Some(1920));
    let shrunk = long.written(1920, 0);
    assert_eq!(shrunk.refresh_end(2016), Some(2000));
    assert_eq!(shrunk.written(2016, 64).refresh_end(1920), Some(64));
  }

  #[test]
  fn short_blocks_clear_the_visible_suffix_once() {
    let mut state = HistoryBuffer::default().written(1920, 640);
    let mut uploaded = 0;
    for position in (0usize..=384).step_by(64) {
      let ranged = position != 0;
      let end = state.required(384, ranged, true).unwrap().max(position);
      let start = position.saturating_sub(64);
      assert_eq!(end - start, if ranged { 64 } else { 384 });
      // The unoptimized schedule remains available as a control.
      assert_eq!(state.required(384, ranged, false), ranged.then_some(384));
      uploaded += end - start;
      state = state.written(384, position);
    }
    assert_eq!(uploaded, 768);
    assert_eq!(state.required(1920, true, true), Some(640));
    assert_eq!(state.required(1984, false, true), None);
  }

  #[derive(Default)]
  struct Port {
    bounds: HistoryBuffer,
    words: Vec<u16>,
  }

  impl Port {
    // Represent each row with one unique word. The oracle replaces the whole
    // visible tensor. The simulated port preserves all bytes outside the upload.
    fn apply(&mut self, slots: usize, live: &[u16], previous: Option<usize>, refresh: bool) {
      let position = live.len();
      assert!(position <= slots);
      let mut full = vec![0; slots];
      full[..position].copy_from_slice(live);
      let dirty = self.bounds.required(slots, previous.is_some(), refresh);
      let start = previous.map_or(0, |width| position - width);
      let end = dirty.unwrap_or(slots).max(position);
      assert!(start <= end && end <= slots);
      self.words.resize(self.words.len().max(slots), 0xffff);
      self.words[start..end].copy_from_slice(&full[start..end]);
      assert_eq!(&self.words[..slots], full.as_slice());
      self.bounds = std::mem::take(&mut self.bounds).written(slots, position);
    }
  }

  #[test]
  fn shape_changes_and_restore_match_full_uploads() {
    for refresh in [false, true] {
      let mut wide = Port::default();
      let mut other = Port::default();
      let original: Vec<u16> = (1..=2016).collect();
      let next: Vec<u16> = (8192..8192 + 2016).collect();
      // Two independent allocations retain different stale tails.
      wide.apply(1920, &original[..1536], None, refresh);
      other.apply(1792, &original[..1024], None, refresh);
      for position in (0..=384).step_by(64) {
        let previous = (position != 0).then_some(64);
        wide.apply(384, &next[..position], previous, refresh);
      }
      // M64 extends the active profile without changing the logical prefix.
      wide.apply(896, &next[..448], Some(64), refresh);
      wide.apply(896, &next[..512], Some(64), refresh);
      wide.apply(1920, &next[..576], Some(64), refresh);
      // Return after a different graph, M1 appends, or a prefix restore.
      other.apply(1792, &next[..640], None, refresh);
      wide.apply(1984, &next[..800], None, refresh);
      wide.apply(448, &next[..128], None, refresh);
      other.apply(256, &next[..128], None, refresh);
      wide.apply(384, &next[..192], None, refresh);
      wide.apply(1792, &next[..256], None, refresh);
      wide.apply(1920, &next[..384], None, refresh);
      other.apply(1792, &next[..512], None, refresh);
      // A fresh request may expose an uninitialized region at another width.
      wide.apply(2016, &[], None, refresh);
      wide.apply(2016, &original[..16], Some(16), refresh);
      wide.apply(2032, &original[..32], None, refresh);
    }
  }
}
