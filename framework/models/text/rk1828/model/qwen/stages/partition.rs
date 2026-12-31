//! Each graph remains on its owner thread. Only disjoint wide graphs run
//! concurrently on one card. Loading and releasing contexts need exclusive access.
use super::{BTreeMap, Graph, Result};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::RwLock;

pub(super) struct Partition {
  pub size: usize,
  pub count: usize,
  cards: Vec<RwLock<u32>>,
  six_shapes: bool,
  cancelled: AtomicBool,
}

impl Partition {
  pub fn separate(layers: usize, size: usize) -> Self {
    Self {
      size,
      count: layers / size,
      cards: Vec::new(),
      six_shapes: false,
      cancelled: AtomicBool::new(false),
    }
  }

  pub fn new(layers: usize, size: usize, heads: usize) -> Result<Self> {
    if !matches!(layers, 8 | 16 | 32)
      || !matches!(size, 4 | 8)
      || !(heads == 0 || (layers == 32 && heads == 4))
    {
      return Err("Expected one or two stages per complete eight-layer Qwen card".into());
    }
    let mut plan = Self::separate(layers, size);
    if size == 4 {
      plan.cards = (0..layers / 8).map(|_| RwLock::new(0)).collect();
    }
    Ok(plan)
  }

  pub fn six_shape_audit(layers: usize, size: usize) -> Result<Self> {
    let mut plan = Self::new(layers, size, 0)?;
    plan.six_shapes = true;
    Ok(plan)
  }

  pub fn paired(&self) -> bool {
    !self.cards.is_empty()
  }

  pub fn owner(&self, index: usize) -> Owner<'_> {
    let card = if self.paired() { index / 2 } else { index };
    Owner {
      index,
      card,
      cores: self.cards.get(card),
      six_shapes: self.six_shapes,
      cancelled: &self.cancelled,
    }
  }
}

pub(super) struct Owner<'a> {
  pub index: usize,
  pub card: usize,
  cores: Option<&'a RwLock<u32>>,
  six_shapes: bool,
  cancelled: &'a AtomicBool,
}

impl Owner<'_> {
  pub fn paired(&self) -> bool {
    self.cores.is_some()
  }

  pub fn stopped(&self) -> bool {
    self.cancelled.load(Ordering::Acquire)
  }

  fn check(&self) -> Result<()> {
    if self.stopped() {
      return Err("Qwen stage cancelled".into());
    }
    Ok(())
  }

  /// Never hold the card guard across a pipeline send or receive.
  pub fn execute<T>(&self, run: impl FnOnce() -> Result<T>) -> Result<T> {
    let _active = self
      .cores
      .map(|lock| lock.read().unwrap_or_else(|e| e.into_inner()));
    self.check()?;
    let result = run();
    if result.is_err() {
      self.cancelled.store(true, Ordering::Release);
    }
    result
  }

  fn reserve(&self, graphs: &BTreeMap<String, Graph>) -> Result<()> {
    if !self.paired() && !self.six_shapes {
      return Ok(());
    }
    let mut mask = 0;
    let mut count = 0;
    let mut attention = 0;
    for (name, graph) in graphs {
      if name.starts_with("multi/") {
        let wide_attention = self.six_shapes && name.ends_with("/attention");
        let shapes = if wide_attention { 6 } else { 3 };
        if graph.shape_count() != shapes || !graph.core_mask().is_power_of_two() {
          return Err(format!("Expected a single-core graph with {shapes} shapes: {name}").into());
        }
        if wide_attention {
          verify_attention_inputs(graph)?;
          attention += 1;
        }
        mask |= graph.core_mask();
        count += 1;
      }
    }
    let groups = if self.paired() { 1 } else { 2 };
    if graphs.len() != 14 * groups
      || count != 7 * groups
      || (self.six_shapes && attention != groups)
    {
      return Err("Incomplete Qwen graph set for partition".into());
    }
    if let Some(cores) = self.cores {
      reserve(cores, mask)?;
    }
    if self.six_shapes {
      println!(
        "stage_owner={} card={} attention={attention} attention_shapes=6 core_mask={mask}",
        self.index, self.card
      );
    }
    Ok(())
  }

  pub fn serve(
    &self,
    open: impl FnOnce() -> Result<BTreeMap<String, Graph>>,
    run: impl FnOnce(&BTreeMap<String, Graph>) -> Result<()>,
  ) -> Result<()> {
    // with_chain waits for the owner's ready message before opening the next
    // stage. No request starts until every owner has registered its core mask.
    let graphs = open()?;
    let mut result = catch_unwind(AssertUnwindSafe(|| {
      self.reserve(&graphs)?;
      run(&graphs)
    }))
    .unwrap_or_else(|_| Err("Qwen stage panicked during execution".into()));
    if result.is_err() {
      self.cancelled.store(true, Ordering::Release);
    }
    let _release = self
      .cores
      .map(|lock| lock.write().unwrap_or_else(|e| e.into_inner()));
    for (key, graph) in graphs {
      if let Err(error) = graph.close() {
        self.cancelled.store(true, Ordering::Release);
        let failure = format!("card {} release {key}: {error}", self.card);
        result = Err(match result {
          Ok(()) => failure.into(),
          Err(previous) => format!("{previous}; {failure}").into(),
        });
      }
    }
    result
  }
}

// Resolve both physical input descriptors without selecting the shape. Matching
// only the query width would not distinguish the two history lengths.
fn verify_attention_inputs(graph: &Graph) -> Result<()> {
  use crate::graph::TensorLayout::{Nc1hwc2, Undefined};
  for capacity in [512u32, 2048] {
    for rows in [32, 64, 128] {
      let columns = crate::text::QWEN_WIDTH as u32 + 2 * 64 + capacity;
      let history = [1, 1, capacity - 2 * rows, 256, 16];
      let bundle = graph.find_shape("bundle", false, Undefined, &[1, rows, columns])?;
      if bundle != graph.find_shape("history", false, Nc1hwc2, &history)? {
        return Err("Mismatched Qwen bundle and history shape IDs".into());
      }
    }
  }
  Ok(())
}

fn reserve(cores: &RwLock<u32>, mask: u32) -> Result<()> {
  let mut used = cores.write().map_err(|_| "Poisoned Qwen card lock")?;
  if mask == 0 || mask >= 1 << 8 || *used & mask != 0 {
    return Err("Concurrent Qwen stages must use disjoint wide cores".into());
  }
  *used |= mask;
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn six_shape_audits_keep_the_original_card_ownership() {
    for layers in [8, 16, 32] {
      for size in [4, 8] {
        let audit = Partition::six_shape_audit(layers, size).unwrap();
        let control = Partition::new(layers, size, 0).unwrap();
        assert_eq!(audit.count, layers / size);
        for i in 0..audit.count {
          let owner = audit.owner(i);
          assert!(owner.six_shapes);
          assert!(!control.owner(i).six_shapes);
          assert_eq!(owner.paired(), size == 4);
          assert_eq!(owner.card, i * size / 8);
        }
      }
    }
    assert!(Partition::six_shape_audit(4, 4).is_err());
  }

  #[test]
  fn stages_share_only_their_physical_card_guard() {
    for layers in [8, 16, 32] {
      let layout = Partition::new(layers, 4, 0).unwrap();
      assert_eq!(layout.count, layers / 4);
      for i in 0..layout.count {
        let owner = layout.owner(i);
        assert_eq!(owner.card, i / 2);
        let cores = owner.cores.unwrap();
        let mask = if i % 2 == 0 { 0x28 } else { 0xc0 };
        reserve(cores, mask).unwrap();
        assert!(reserve(cores, mask).is_err());
      }
      let single = Partition::new(layers, 8, 0).unwrap();
      assert_eq!(single.count, layers / 8);
      assert!(!single.paired());
    }
    assert!(Partition::new(8, 4, 4).is_err());
    assert!(Partition::new(32, 4, 4).is_ok());
    assert!(Partition::new(32, 2, 0).is_err());
    assert!(Partition::new(4, 4, 0).is_err());
  }

  #[test]
  fn failure_stops_siblings_and_release_cannot_overlap_execution() {
    let layout = Partition::new(16, 4, 0).unwrap();
    let a = layout.owner(0);
    let b = layout.owner(1);
    let c = layout.owner(2);
    let result: Result<()> = a.execute(|| {
      assert!(b.cores.unwrap().try_read().is_ok());
      assert!(b.cores.unwrap().try_write().is_err());
      assert!(c.cores.unwrap().try_write().is_ok());
      Err("failed graph".into())
    });
    assert!(result.is_err());
    assert!(b.cores.unwrap().try_write().is_ok());
    assert!(b.execute::<()>(|| panic!("cancelled stage ran")).is_err());
    assert!(c.stopped());
  }
}
