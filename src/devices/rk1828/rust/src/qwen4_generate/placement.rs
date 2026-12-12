//! Split the fixed four-card decoder layout into consecutive, disjoint worker ranges.
use super::{Package, Result, CARDS, LAYERS};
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
            });
        }
    }
    Ok(stages)
}

#[cfg(test)]
mod tests {
    use super::super::{CORES_PER_CARD, PLE_BEFORE_LAYER};
    use super::*;

    #[test]
    fn workers_cover_all_layers_on_disjoint_cores_with_fixed_layer_counts() {
        let manifest = super::super::tests::test_manifest();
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
