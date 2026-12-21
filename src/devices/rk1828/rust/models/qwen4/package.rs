//! Model-specific topology, placement defaults and checkpoint policy.
use super::Result;
use specferry_rk1828::qwen4_attention_graph::{validate_capacity, CAPACITY};
use specferry_rk1828::qwen4_output::LOGIT_BYTES;
use specferry_rk1828::runtime::generation::GenerationPolicy;
use std::collections::HashSet;
use std::ops::Range;

pub(super) const LAYERS: usize = 40;
pub(super) const CARDS: usize = 4;
pub(super) const CORES_PER_CARD: usize = 8;
pub(super) const PLE_BEFORE_LAYER: usize = 1;
const RELOCATED_LAYER: usize = 9;
const RELOCATED_CORE: u32 = 4;
pub(super) const HISTORY_EOS: u32 = 248044;
pub(super) const STOP_IDS: [u32; 2] = [248046, 248044];
pub(super) const VOCAB: u32 = (LOGIT_BYTES / 2) as u32;

pub(super) enum LayerSpec<'manifest> {
    Delta {
        card: &'manifest str,
        pre: &'manifest str,
        post: &'manifest str,
        host: &'manifest str,
    },
    Attention {
        card: &'manifest str,
        pre: &'manifest str,
        core: &'manifest str,
        post: &'manifest str,
    },
}

impl<'manifest> LayerSpec<'manifest> {
    pub(super) fn card(&self) -> &'manifest str {
        match *self {
            Self::Delta { card, .. } | Self::Attention { card, .. } => card,
        }
    }
}

pub(super) struct Package<'manifest> {
    pub precision: &'manifest str,
    pub policy: GenerationPolicy<'static>,
    pub layers: Vec<LayerSpec<'manifest>>,
    pub ple: [&'manifest str; 3],
    pub output: [&'manifest str; 2],
}

impl<'manifest> Package<'manifest> {
    pub(super) fn ranges(&self) -> Vec<Range<usize>> {
        let mut ranges = Vec::with_capacity(CARDS);
        let mut first = 0;
        for index in 1..self.layers.len() {
            if self.layers[index].card() != self.layers[first].card() {
                ranges.push(first..index);
                first = index;
            }
        }
        ranges.push(first..self.layers.len());
        ranges
    }

    pub(super) fn core_for_layer(&self, index: usize) -> u32 {
        // The W8 MoE suffix at layer 9 fails when sharing core 1 with PLE on
        // the first stage. Core 4 passed with identical weights and input.
        // Use the same placement for the intermediate W6 weight size.
        if matches!(self.precision, "W8A16" | "W6A16")
            && index == RELOCATED_LAYER
            && self.layers[index].card() == self.layers[PLE_BEFORE_LAYER].card()
        {
            return RELOCATED_CORE;
        }
        decoder_core(index)
    }

    pub(super) fn parse(manifest: &'manifest str) -> Result<Self> {
        let mut lines = manifest
            .lines()
            .map(|line| line.split('\t').collect::<Vec<_>>());
        let header = lines.next().ok_or("Empty Qwen4 package manifest")?;
        let (precision, capacity) = match header.as_slice() {
            ["specferry-qwen4-c128-v1", precision] => (*precision, CAPACITY as usize),
            ["specferry-qwen4-v2", precision, rows] => (*precision, rows.parse::<usize>()?),
            _ => return Err("Expected a Qwen4 C128 v1 or capacity-tagged v2 manifest".into()),
        };
        if !matches!(precision, "W8A16" | "W6A16" | "W4A16") {
            return Err(format!("Unsupported Qwen4 precision {precision}").into());
        }
        validate_capacity(capacity)?;
        let policy = GenerationPolicy::new(VOCAB, &STOP_IDS, capacity)?;
        let mut layers = Vec::with_capacity(LAYERS);
        let mut cards = HashSet::new();
        let mut previous_card = None;
        for index in 0..LAYERS {
            let fields = lines.next().ok_or("Missing decoder layer")?;
            let spec = match fields.as_slice() {
                ["delta", card, pre, post, host] if index % 4 != 3 => LayerSpec::Delta {
                    card,
                    pre,
                    post,
                    host,
                },
                ["attention", card, pre, core, post] if index % 4 == 3 => LayerSpec::Attention {
                    card,
                    pre,
                    core,
                    post,
                },
                _ => return Err(format!("Unexpected decoder stanza at layer {index}").into()),
            };
            let card = spec.card();
            if card.is_empty() || (previous_card != Some(card) && !cards.insert(card)) {
                return Err(format!("Invalid card placement at layer {index}").into());
            }
            previous_card = Some(card);
            layers.push(spec);
        }
        if cards.len() != CARDS {
            return Err("Qwen4 requires four distinct consecutive card ranges".into());
        }
        let ple = lines.next().ok_or("Missing Qwen4 PLE graphs")?;
        let ["ple", projections, tail, scales] = ple.as_slice() else {
            return Err("Invalid Qwen4 PLE stanza".into());
        };
        let output = lines.next().ok_or("Missing Qwen4 output graphs")?;
        let ["output", mixer, head] = output.as_slice() else {
            return Err("Invalid Qwen4 output stanza".into());
        };
        if lines.next().is_some() {
            return Err("Unexpected content after the Qwen4 output stanza".into());
        }
        Ok(Self {
            precision,
            policy,
            layers,
            ple: [projections, tail, scales],
            output: [mixer, head],
        })
    }
}

pub(super) fn decoder_core(index: usize) -> u32 {
    // These graphs are compiled for one core. Spreading resident layers avoids
    // the SDK setup failure observed when one core held the entire card range.
    (index % CORES_PER_CARD) as u32
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(crate) fn test_manifest() -> String {
        let mut manifest = String::from("specferry-qwen4-c128-v1\tW8A16\n");
        for index in 0..40 {
            let layer = if index % 4 == 3 { "attention" } else { "delta" };
            manifest.push_str(&format!(
                "{layer}\tcard{}\tpre\tintermediate\tpost\n",
                index / 10
            ));
        }
        manifest.push_str("ple\tprojection\ttail\tscales\noutput\tmixer\thead\n");
        manifest
    }

    #[test]
    fn requires_all_layers_and_four_contiguous_card_ranges() {
        let manifest = test_manifest();
        let w8 = Package::parse(&manifest).unwrap();
        assert_eq!(w8.layers.len(), 40);
        assert_eq!(w8.core_for_layer(9), 4);
        let w4_manifest = manifest.replacen("W8A16", "W4A16", 1);
        assert_eq!(Package::parse(&w4_manifest).unwrap().core_for_layer(9), 1);
        assert!(Package::parse(&manifest.replacen("card1", "card0", 1)).is_ok());
        assert!(Package::parse(&manifest.replacen("card2", "card0", 1)).is_err());
        assert!(Package::parse(&manifest.replacen("attention", "delta", 1)).is_err());
    }

    #[test]
    fn capacity_is_explicit_and_unrecognized_layouts_fail_closed() {
        let legacy = test_manifest();
        let v2 = |precision: &str, rows: &str| {
            legacy.replacen(
                "specferry-qwen4-c128-v1\tW8A16",
                &format!("specferry-qwen4-v2\t{precision}\t{rows}"),
                1,
            )
        };
        assert_eq!(Package::parse(&legacy).unwrap().policy.capacity(), 128);
        for precision in ["W4A16", "W6A16", "W8A16"] {
            for capacity in [128, 512, 1024, 2048] {
                let manifest = v2(precision, &capacity.to_string());
                let package = Package::parse(&manifest).unwrap();
                assert_eq!(package.policy.capacity(), capacity);
                assert_eq!(package.precision, precision);
                assert_eq!(
                    package.core_for_layer(9),
                    if precision == "W4A16" { 1 } else { 4 }
                );
            }
        }
        for capacity in ["0", "4096", "512\t128", "C512"] {
            assert!(Package::parse(&v2("W8A16", capacity)).is_err());
        }
        assert!(Package::parse(&v2("W5A16", "512")).is_err());
    }
}
