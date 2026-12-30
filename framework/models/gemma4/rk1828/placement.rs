//! Fixed E4B coordinates shared by the offline packer and the paired generation runner.
pub(super) const HEAD_CORES: [u32; 4] = [3, 1, 0, 2];
pub(super) const PLE_CORES: [u32; 2] = [2, 6];

pub(super) fn core(index: usize, wide: bool, capacity: usize, w8: bool) -> u32 {
  match (wide, capacity, index) {
    // At W8 the M1 layers leave too little space on core 0.
    (true, 1024, 21 | 32) if w8 => 4,
    (true, 1024, 21 | 32) => 0,
    (true, 1024, 33) => 3,
    (true, _, _) => (index % 4) as u32 + 4,
    (false, _, _) => (index % 4) as u32,
  }
}
