//! Graph ownership and binding for the Qwen4 attention and DeltaNet decoders.
use super::package::{LayerSpec, CORES_PER_CARD, LAYERS};
use super::{Options, Result};
use specferry_rk1828::graph::Graph;
use specferry_rk1828::qwen4_attention_graph::AttentionLayer;
use specferry_rk1828::qwen4_delta_layer::DeltaLayer;
use specferry_rk1828::runtime::package::{asset, open, open_with_capacity};
use specferry_rk1828::runtime::tensor::read_f32;
use std::fs;
use std::path::Path;

pub(super) enum LayerGraphs {
    Delta {
        pre: Graph,
        post: Graph,
        weights: Vec<f32>,
    },
    Attention {
        pre: Graph,
        core: Graph,
        post: Graph,
    },
}

pub(super) enum Decoder<'graph> {
    Delta(DeltaLayer<'graph>),
    Attention(AttentionLayer<'graph>),
}

pub(super) struct PrefillGraphs {
    projection: Graph,
    gate: Graph,
    pub suffix: Option<Graph>,
}

#[derive(Clone, Copy)]
pub(super) struct PrefillPlacement {
    pub projection_core: u32,
    pub suffix_core: Option<u32>,
}

pub(super) fn read_prefill_placement(
    directory: &Path,
) -> Result<Option<[Option<PrefillPlacement>; LAYERS]>> {
    let file = directory.join("placement.tsv");
    let source = match fs::read_to_string(&file) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        result => result?,
    };
    let mut placement = [None; LAYERS];
    for line in source.lines() {
        let fields: Vec<_> = line.split('\t').collect();
        let [layer, projection, suffix] = fields.as_slice() else {
            return Err(format!("Malformed prefill placement in {}", file.display()).into());
        };
        let layer: usize = layer.parse()?;
        let projection_core: u32 = projection.parse()?;
        let suffix_core = if *suffix == "-" {
            None
        } else {
            Some(suffix.parse::<u32>()?)
        };
        if layer >= LAYERS
            || layer % 4 == 3
            || placement[layer].is_some()
            || projection_core >= CORES_PER_CARD as u32
            || suffix_core.is_some_and(|core| core >= CORES_PER_CARD as u32)
        {
            return Err(format!("Invalid prefill placement for layer {layer}").into());
        }
        placement[layer] = Some(PrefillPlacement {
            projection_core,
            suffix_core,
        });
    }
    if placement.iter().flatten().count() != LAYERS * 3 / 4 {
        return Err("Prefill placement must list every DeltaNet layer".into());
    }
    Ok(Some(placement))
}

impl PrefillGraphs {
    pub fn load(
        root: &Path,
        suffix_root: Option<&Path>,
        layer: &LayerSpec<'_>,
        index: usize,
        placement: PrefillPlacement,
    ) -> Result<Option<Self>> {
        let LayerSpec::Delta { card, .. } = *layer else {
            return Ok(None);
        };
        let layer_dir = format!("layer-{index:02}");
        let directory = root.join(&layer_dir);
        let suffix = suffix_root
            .zip(placement.suffix_core)
            .map(|(root, core)| open(&root.join(&layer_dir), "post", card, 3, 1, core))
            .transpose()?;
        Ok(Some(Self {
            projection: open(&directory, "pre", card, 1, 2, placement.projection_core)?,
            gate: open(&directory, "gate", card, 1, 1, placement.projection_core)?,
            suffix,
        }))
    }

    pub fn close(self) -> Result<()> {
        self.gate.close()?;
        self.projection.close()?;
        if let Some(suffix) = self.suffix {
            suffix.close()?;
        }
        Ok(())
    }
}

impl LayerGraphs {
    pub fn load(spec: &LayerSpec<'_>, root: &Path, core_index: u32) -> Result<Self> {
        Self::load_with_capacity(spec, root, core_index, 0)
    }

    pub fn load_with_capacity(
        spec: &LayerSpec<'_>,
        root: &Path,
        core_index: u32,
        output_capacity: usize,
    ) -> Result<Self> {
        match *spec {
            LayerSpec::Delta {
                card,
                pre,
                post,
                host,
            } => Ok(Self::Delta {
                pre: open(root, pre, card, 1, 2, core_index)?,
                post: open_with_capacity(root, post, card, 3, 1, core_index, output_capacity)?,
                weights: read_f32(&asset(root, host)?)?,
            }),
            LayerSpec::Attention {
                card,
                pre,
                core,
                post,
            } => Ok(Self::Attention {
                pre: open(root, pre, card, 1, 2, core_index)?,
                core: open(root, core, card, 6, 3, core_index)?,
                post: open(root, post, card, 3, 1, core_index)?,
            }),
        }
    }

    pub fn bind<'graph>(
        &'graph self,
        capacity: usize,
        prefill: Option<&'graph PrefillGraphs>,
        options: &Options<'_>,
    ) -> Result<Decoder<'graph>> {
        let device_rows = options.device_rows;
        match self {
            Self::Delta { pre, post, weights } => {
                let mut layer = DeltaLayer::new(pre, post, weights)?.with_device_rows(device_rows);
                if options.ranged_hidden {
                    layer.enable_ranged_hidden()?;
                }
                let layer = match prefill {
                    Some(graphs) => layer.with_prefill(
                        &graphs.projection,
                        &graphs.gate,
                        graphs.suffix.as_ref(),
                    )?,
                    None => layer,
                };
                Ok(Decoder::Delta(layer))
            }
            Self::Attention { pre, core, post } if options.compact_kv.is_some() => {
                Ok(Decoder::Attention(
                    AttentionLayer::with_current_row(pre, core, post)?
                        .with_device_rows(device_rows),
                ))
            }
            Self::Attention { pre, core, post } => Ok(Decoder::Attention(
                AttentionLayer::with_context(pre, core, post, options.kv, capacity)?
                    .with_device_rows(device_rows),
            )),
        }
    }

    pub fn close(self) -> Result<()> {
        match self {
            Self::Delta { pre, post, .. } => {
                post.close()?;
                pre.close()?;
            }
            Self::Attention { pre, core, post } => {
                post.close()?;
                core.close()?;
                pre.close()?;
            }
        }
        Ok(())
    }
}
