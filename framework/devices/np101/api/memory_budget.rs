use super::Result;
use std::cell::Cell;
use std::rc::Rc;

const MIB: usize = 1024 * 1024;
pub const SEGMENT_PAYLOAD_LIMIT: usize = 1024 * MIB;

struct Segment {
  limit: usize,
  live: Cell<usize>,
  peak: Cell<usize>,
}

pub struct Allocation {
  segment: Rc<Segment>,
  bytes: usize,
}

impl Drop for Allocation {
  fn drop(&mut self) {
    self.segment.live.set(self.segment.live.get() - self.bytes);
  }
}

pub(super) type Lease = Rc<Allocation>;

/// Independent constant and nonconstant application storage. An alias shares
/// the original lease, including when the owner is released before its readers.
#[derive(Clone)]
pub struct MemoryBudget([Rc<Segment>; 2]);

impl Default for MemoryBudget {
  fn default() -> Self {
    Self::limits([SEGMENT_PAYLOAD_LIMIT; 2])
  }
}

impl MemoryBudget {
  fn limits(limits: [usize; 2]) -> Self {
    Self(limits.map(|limit| {
      Rc::new(Segment {
        limit,
        live: Cell::new(0),
        peak: Cell::new(0),
      })
    }))
  }

  pub fn new(limit: usize) -> Result<Self> {
    if !(1..=SEGMENT_PAYLOAD_LIMIT).contains(&limit) {
      return Err("segment payload limit must be in 1..=1 GiB".into());
    }
    Ok(Self::limits([limit; 2]))
  }

  #[cfg(any(test, feature = "device-checks"))]
  pub fn for_capacity_probe(limit: usize) -> Result<Self> {
    if !(1..=4096 * MIB).contains(&limit) {
      return Err("capacity probe limit must be in 1..=4 GiB".into());
    }
    Ok(Self::limits([limit; 2]))
  }

  pub fn with_extended_constants(limit: usize) -> Result<Self> {
    if !(SEGMENT_PAYLOAD_LIMIT..=1408 * MIB).contains(&limit) && limit != 1472 * MIB {
      return Err("unsupported constant memory profile".into());
    }
    Ok(Self::limits([SEGMENT_PAYLOAD_LIMIT, limit]))
  }

  pub fn reserve(&self, constant: bool, bytes: usize) -> Result<Lease> {
    let segment = &self.0[constant as usize];
    let live = segment.live.get();
    if bytes > segment.limit - live {
      let name = if constant { "const" } else { "non-const" };
      return Err(
        format!(
          "application payload budget exceeded: {name} live={live} requested={bytes} limit={} \
         (SDK allocation was not attempted)",
          segment.limit
        )
        .into(),
      );
    }
    let lease = Rc::new(Allocation {
      segment: segment.clone(),
      bytes,
    });
    segment.live.set(live + bytes);
    segment.peak.set(segment.peak.get().max(live + bytes));
    Ok(lease)
  }

  pub fn live(&self, constant: bool) -> usize {
    self.0[constant as usize].live.get()
  }

  pub fn peak(&self, constant: bool) -> usize {
    self.0[constant as usize].peak.get()
  }
}
