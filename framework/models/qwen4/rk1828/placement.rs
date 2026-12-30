//! Split the fixed four-card decoder layout into consecutive, disjoint worker ranges.
use super::package::{Package, CARDS, LAYERS};
use super::Result;
use std::ops::Range;
use std::sync::{Arc, RwLock};

// For each card, the first and last five layers use disjoint sets of four
// cores. This preserves the number of DeltaNet and attention graphs on each
// core, including the PLE placement and the relocation of decoder layer 9.
const TWO_GROUPS: [u32; LAYERS] = [
  0, 1, 2, 3, 0, 5, 6, 7, 4, 4, // card 0
  2, 7, 4, 5, 2, 3, 0, 1, 6, 3, // card 1
  4, 1, 6, 7, 4, 5, 2, 3, 0, 5, // card 2
  6, 3, 0, 1, 6, 7, 4, 5, 2, 7, // card 3
];

// Each group owns two cores. Keep the original layer count per core. On
// cards 1 and 3 the two attention layers sharing a core were four layers
// apart, so one trades places with a DeltaNet layer in the other group.
const FOUR_GROUPS: [u32; LAYERS] = [
  2, 1, 0, 3, 0, 5, 6, 7, 4, 4, // card 0
  4, 7, 2, 5, 2, 6, 0, 1, 3, 3, // card 1
  6, 1, 4, 7, 4, 0, 2, 3, 5, 5, // card 2
  0, 3, 6, 1, 6, 2, 4, 5, 7, 7, // card 3
];

// Exchange local layers 3 and 4 so that two-layer cuts never share a
// core. The same placement also permits four workers for a direct control.
const FIVE_GROUPS: [u32; LAYERS] = [
  2, 1, 0, 0, 3, 5, 6, 7, 4, 4, // card 0
  4, 7, 2, 2, 5, 6, 0, 1, 3, 3, // card 1
  6, 1, 4, 4, 7, 0, 2, 3, 5, 5, // card 2
  0, 3, 6, 6, 1, 2, 4, 5, 7, 7, // card 3
];

// The front worker keeps layer 0 separate from the concurrent PLE projection.
// Every other worker owns one core for both layers. Keep layer 9 on core 4
// and leave card 3's core 0 as the output base. The C512 mixer spans cores
// 0–1 and the vocabulary graph spans all eight cores on that card.
const PAIRED: [u32; LAYERS] = [
  2, 1, 0, 0, 3, 3, 7, 7, 4, 4, // card 0
  4, 4, 2, 2, 5, 5, 0, 0, 3, 3, // card 1
  6, 6, 4, 4, 7, 7, 2, 2, 5, 5, // card 2
  3, 3, 6, 6, 1, 1, 4, 4, 7, 7, // card 3
];

// C2048 attention can exhaust a core shared with a decoder and a head shard.
// The final card gives each attention layer a separate core and splits L32/L33.
const LONG_W6: [u32; LAYERS] = [
  2, 1, 0, 0, 3, 3, 7, 7, 4, 4, // card 0
  4, 4, 2, 2, 5, 5, 0, 0, 3, 3, // card 1
  6, 6, 4, 4, 7, 7, 2, 2, 5, 5, // card 2
  3, 1, 3, 6, 6, 7, 4, 4, 5, 2, // card 3
];
const LONG_W8: [u32; LAYERS] = [
  2, 1, 0, 3, 5, 5, 6, 7, 4, 4, // card 0
  4, 7, 2, 2, 5, 6, 0, 0, 3, 1, // card 1
  6, 6, 4, 1, 7, 7, 2, 3, 5, 5, // card 2
  3, 1, 3, 6, 6, 7, 4, 4, 5, 2, // card 3
];

type CoreMap = &'static [u32; LAYERS];

pub(super) fn core_map(workers: usize, groups: usize) -> Result<Option<CoreMap>> {
  match (workers, groups) {
    (1, 1) => Ok(None),
    (1 | 2, 2) => Ok(Some(&TWO_GROUPS)),
    (1 | 2 | 4, 4) => Ok(Some(&FOUR_GROUPS)),
    (1 | 2 | 4 | 5, 5) => Ok(Some(&FIVE_GROUPS)),
    _ => Err("Use 1, 2, 4 or 5 workers and at least as many core groups (1, 2, 4 or 5)".into()),
  }
}

pub(super) type SharedCard = RwLock<()>;

pub(super) struct StagePlan {
  pub range: Range<usize>,
  pub(super) cores: Option<CoreMap>,
  pub(super) shared: Option<Arc<SharedCard>>,
  delta_pair: bool,
}

impl StagePlan {
  /// Links never cross a worker or a card boundary. A second DeltaNet
  /// layer needs a larger residual allocation than an attention layer.
  pub(super) fn adjacent_rows(&self) -> bool {
    let first = self.range.start;
    self.range.len() == 2
      && (first % 4 == 2 || self.delta_pair)
      && self
        .cores
        .is_some_and(|cores| cores[first] == cores[first + 1])
  }

  pub(super) fn output_capacity(&self, index: usize) -> usize {
    // The deployed W8 residual binds 256 KiB, even for a 16 KiB row.
    // The graph still checks the actual consumer capacity at each link.
    if self.delta_pair && index == self.range.start {
      256 * 1024
    } else {
      0
    }
  }
}

pub(super) fn paired_plan(package: &Package<'_>) -> Result<Vec<StagePlan>> {
  let mut stages = plan(package, 5, 5)?;
  let cores = match (package.precision, package.policy.capacity()) {
    ("W6A16", 2048) => &LONG_W6,
    ("W8A16", 2048) => &LONG_W8,
    _ => &PAIRED,
  };
  if cores != &PAIRED {
    let final_card = stages
      .last_chunk_mut::<5>()
      .ok_or("Missing final card workers")?;
    for (stage, range) in final_card
      .iter_mut()
      .zip([30..33, 33..35, 35..36, 36..38, 38..40])
    {
      stage.range = range;
    }
  }
  for stage in &mut stages {
    stage.cores = Some(cores);
    let first = stage.range.start;
    stage.delta_pair =
      first != 0 && first % 4 == 0 && stage.range.len() == 2 && cores[first] == cores[first + 1];
  }
  Ok(stages)
}

pub(super) fn plan(package: &Package<'_>, workers: usize, groups: usize) -> Result<Vec<StagePlan>> {
  let cores = core_map(workers, groups)?;
  let mut stages = Vec::with_capacity(CARDS * workers);
  for range in package.ranges() {
    if cores.is_some() && range.len() != LAYERS / CARDS {
      return Err("Partitioned cores require ten consecutive decoder layers per card".into());
    }
    if workers == 1 {
      stages.push(StagePlan {
        range,
        cores,
        shared: None,
        delta_pair: false,
      });
      continue;
    }
    // Leave room for PLE on the first stage and the output head on the last.
    // Every boundary of the two-worker control is also a four-worker boundary.
    let cuts: &[usize] = match workers {
      2 => &[0, 5, 10],
      4 => &[0, 2, 5, 8, 10],
      5 => &[0, 2, 4, 6, 8, 10],
      _ => unreachable!("Worker count validated by core_map"),
    };
    let shared = Arc::new(RwLock::new(()));
    for pair in cuts.windows(2) {
      stages.push(StagePlan {
        range: range.start + pair[0]..range.start + pair[1],
        cores,
        shared: Some(Arc::clone(&shared)),
        delta_pair: false,
      });
    }
  }
  Ok(stages)
}

#[cfg(test)]
mod tests {
  use super::super::package::{CORES_PER_CARD, PLE_BEFORE_LAYER};
  use super::*;

  #[test]
  fn paired_workers_reserve_only_delta_producers_and_keep_disjoint_cores() {
    let manifest = super::super::package::tests::test_manifest();
    let package = Package::parse(&manifest).unwrap();
    let stages = paired_plan(&package).unwrap();
    assert_eq!(stages.len(), 20);
    assert_eq!(PAIRED[PLE_BEFORE_LAYER], 1);
    assert_ne!(PAIRED[0], PAIRED[1]);
    assert_eq!(PAIRED[9], 4);
    assert!(!PAIRED[30..].contains(&0));
    for card in stages.chunks_exact(5) {
      let mut used = 0_u32;
      for stage in card {
        let first = stage.range.start;
        assert_eq!(stage.adjacent_rows(), first != 0);
        let reserved = first != 0 && first % 4 == 0;
        assert_eq!(
          stage.output_capacity(first),
          if reserved { 256 * 1024 } else { 0 }
        );
        assert_eq!(stage.output_capacity(first + 1), 0);
        let mut mask = 0_u32;
        for index in stage.range.clone() {
          let core = PAIRED[index];
          assert!(core < CORES_PER_CARD as u32);
          mask |= 1 << core;
        }
        assert_eq!(used & mask, 0);
        used |= mask;
      }
    }
  }

  #[test]
  fn long_context_workers_have_disjoint_cores_and_complete_layer_coverage() {
    let original = super::super::package::tests::test_manifest();
    for (bits, joins) in [(4, 9), (6, 8), (8, 8)] {
      let manifest = original.replacen(
        "specferry-qwen4-c128-v1\tW8A16",
        &format!("specferry-qwen4-v2\tW{bits}A16\t2048"),
        1,
      );
      let package = Package::parse(&manifest).unwrap();
      let stages = paired_plan(&package).unwrap();
      assert_eq!(stages.iter().filter(|p| p.delta_pair).count(), joins);
      for (index, card) in stages.chunks_exact(5).enumerate() {
        let mut used = 0;
        let mut next = index * 10;
        for stage in card {
          assert_eq!(stage.range.start, next);
          let map = stage.cores.unwrap();
          let mut mask = 0;
          for layer in stage.range.clone() {
            assert!(map[layer] < CORES_PER_CARD as u32);
            mask |= 1u32 << map[layer];
          }
          assert_eq!(mask & used, 0);
          used |= mask;
          next = stage.range.end;
        }
        assert_eq!(next, (index + 1) * 10);
      }
    }
  }

  #[test]
  fn adjacent_rows_use_only_same_core_delta_attention_stages() {
    let manifest = super::super::package::tests::test_manifest();
    let package = Package::parse(&manifest).unwrap();
    for (workers, expected) in [(4, vec![18, 38]), (5, vec![2, 18, 22, 38])] {
      let plans = plan(&package, workers, workers).unwrap();
      let selected = plans
        .iter()
        .filter(|p| p.adjacent_rows())
        .map(|p| {
          let first = p.range.start;
          assert_eq!(p.range.end, first + 2);
          assert_eq!(
            package.layers[first].card(),
            package.layers[first + 1].card()
          );
          assert_eq!(p.cores.unwrap()[first], p.cores.unwrap()[first + 1]);
          first
        })
        .collect::<Vec<_>>();
      assert_eq!(selected, expected);
    }
  }

  #[test]
  fn workers_cover_all_layers_on_disjoint_cores_with_fixed_layer_counts() {
    let manifest = super::super::package::tests::test_manifest();
    let package = Package::parse(&manifest).unwrap();
    let uneven = manifest.replacen("card1", "card0", 1);
    let uneven = Package::parse(&uneven).unwrap();
    assert!(plan(&uneven, 1, 1).is_ok());
    assert!(plan(&package, 2, 1).is_err());

    for (workers, groups) in [
      (1, 2),
      (2, 2),
      (1, 4),
      (2, 4),
      (4, 4),
      (1, 5),
      (2, 5),
      (4, 5),
      (5, 5),
    ] {
      assert!(plan(&uneven, workers, groups).is_err());
      let stages = plan(&package, workers, groups).unwrap();
      assert_eq!(stages.len(), CARDS * workers);
      assert_eq!(
        stages
          .iter()
          .flat_map(|s| s.range.clone())
          .collect::<Vec<_>>(),
        (0..LAYERS).collect::<Vec<_>>()
      );
      assert!(stages[0].range.contains(&PLE_BEFORE_LAYER));
      let cores = stages[0].cores.unwrap();
      assert_eq!(cores[9], 4);
      assert_eq!(cores[PLE_BEFORE_LAYER], 1);
      if workers > 1 {
        let locks = |i: usize| stages[i].shared.as_ref().unwrap();
        assert!(Arc::ptr_eq(locks(0), locks(workers - 1)));
        assert!(!Arc::ptr_eq(locks(0), locks(workers)));
      }
      for (card, range) in stages.chunks(workers).zip(package.ranges()) {
        let mut owner = [None; CORES_PER_CARD];
        let mut before = [[0; 2]; CORES_PER_CARD];
        let mut after = before;
        for (worker, stage) in card.iter().enumerate() {
          for index in stage.range.clone() {
            assert!(range.contains(&index));
            let core = cores[index] as usize;
            assert_eq!(*owner[core].get_or_insert(worker), worker);
            let kind = usize::from(index % 4 == 3);
            before[package.core_for_layer(index) as usize][kind] += 1;
            after[core][kind] += 1;
          }
        }
        if groups == 2 {
          assert_eq!(before, after);
        }
        assert_eq!(before.map(|[d, a]| d + a), after.map(|[d, a]| d + a));
      }
    }
  }
}
