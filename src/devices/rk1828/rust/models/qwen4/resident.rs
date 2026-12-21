//! Keep all graph handles on the thread that opened them, through explicit release.
use super::early::{EarlyProjection, Rows};
use super::layers::{Decoder, LayerGraphs};
use super::package::{decoder_core, LayerSpec, Package, LAYERS, PLE_BEFORE_LAYER};
use super::pipeline::Worker;
use super::placement::StagePlan;
use super::stage::{Front, Head, PleSchedule, Stage};
use super::{InputAssets, Options, Result};
use specferry_rk1828::graph::Graph;
use specferry_rk1828::qwen4_delta_layer::DeltaLayer;
use specferry_rk1828::qwen4_inputs::{HIDDEN_BYTES, PLE_BYTES};
use specferry_rk1828::qwen4_output::{OutputHead, LOGIT_BYTES};
use specferry_rk1828::qwen4_ple_graph::{PleLayer, PleTail};
use specferry_rk1828::runtime::package::{asset, open, open_with_capacity};
use specferry_rk1828::runtime::tensor::read_f32;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

enum ProjectionGraph {
    Inline(Graph),
    Early(EarlyProjection),
}

pub(super) struct FrontGraphs {
    projections: ProjectionGraph,
    tail: Graph,
    scales: Vec<f32>,
}

impl FrontGraphs {
    pub fn load(package: &Package<'_>, root: &Path, overlap: bool) -> Result<Self> {
        let card = package.layers[PLE_BEFORE_LAYER].card();
        let [projections, tail, scales] = package.ple;
        let core = decoder_core(PLE_BEFORE_LAYER);
        let projections = if overlap {
            ProjectionGraph::Early(EarlyProjection::open(root, projections, card, core)?)
        } else {
            ProjectionGraph::Inline(open(root, projections, card, 1, 2, core)?)
        };
        Ok(Self {
            projections,
            tail: open(root, tail, card, 3, 2, core)?,
            scales: read_f32(&asset(root, scales)?)?,
        })
    }

    pub fn bind<'a, 'g>(
        &'g self,
        assets: &'a InputAssets,
        device_history: bool,
    ) -> Result<Front<'a, 'g>> {
        Ok(Front {
            encoder: assets.encoder()?,
            ple: match &self.projections {
                ProjectionGraph::Inline(graph) => PleSchedule::Inline(PleLayer::with_history(
                    graph,
                    &self.tail,
                    &self.scales,
                    device_history,
                )?),
                ProjectionGraph::Early(worker) => PleSchedule::Early {
                    worker,
                    rows: Rows::new(),
                    tail: PleTail::with_history(&self.tail, &self.scales, device_history)?,
                },
            },
            ngram: vec![0; PLE_BYTES],
        })
    }

    pub fn close(self) -> Result<()> {
        let tail = self.tail.close();
        match self.projections {
            ProjectionGraph::Inline(graph) => graph.close()?,
            ProjectionGraph::Early(worker) => worker.close()?,
        }
        tail?;
        Ok(())
    }
}

pub(super) struct HeadGraphs {
    mixer: Graph,
    vocab: Graph,
}

impl HeadGraphs {
    pub fn load(package: &Package<'_>, root: &Path) -> Result<Self> {
        let card = package.layers[LAYERS - 1].card();
        let [mixer, vocab] = package.output;
        Ok(Self {
            mixer: open(root, mixer, card, 1, 1, 0)?,
            vocab: open(root, vocab, card, 1, 1, 0)?,
        })
    }

    pub fn bind(&self) -> Result<Head<'_>> {
        Ok(Head {
            output: OutputHead::new(&self.mixer, &self.vocab)?,
            logits: vec![0; LOGIT_BYTES],
        })
    }

    pub fn close(self) -> Result<()> {
        self.vocab.close()?;
        self.mixer.close()?;
        Ok(())
    }
}

enum StageLayers {
    Separate(Vec<LayerGraphs>),
    // One owner for the graph shared between two adjacent DeltaNet calls.
    Joined {
        pre: Graph,
        middle: Graph,
        post: Graph,
        weights: [Vec<f32>; 2],
    },
}

impl StageLayers {
    fn load(
        package: &Package<'_>,
        root: &Path,
        plan: &StagePlan,
        options: &Options<'_>,
    ) -> Result<Self> {
        let range = &plan.range;
        let first = range.start;
        if let Some(dir) = options
            .delta_pairs
            .filter(|_| plan.output_capacity(first) > 0)
        {
            let [LayerSpec::Delta {
                card, pre, host: a, ..
            }, LayerSpec::Delta {
                card: other,
                post,
                host: b,
                ..
            }] = &package.layers[range.clone()]
            else {
                return Err("A joined worker requires two DeltaNet layers".into());
            };
            if card != other || !plan.adjacent_rows() || first == 0 || first % 4 != 0 {
                return Err("Incompatible placement for joined DeltaNet graphs".into());
            }
            let core = plan.cores.ok_or("Missing paired core placement")?[first];
            return Ok(Self::Joined {
                pre: open(root, pre, card, 1, 2, core)?,
                middle: open_with_capacity(
                    dir,
                    &format!("layer-{first:02}"),
                    card,
                    3,
                    3,
                    core,
                    plan.output_capacity(first),
                )?,
                post: open(root, post, card, 3, 1, core)?,
                weights: [read_f32(&asset(root, a)?)?, read_f32(&asset(root, b)?)?],
            });
        }
        let mut layers = Vec::with_capacity(range.len());
        for index in range.clone() {
            let core = plan
                .cores
                .map_or_else(|| package.core_for_layer(index), |cores| cores[index]);
            let spec = &package.layers[index];
            let graph = match (options.compact_kv, spec) {
                (
                    Some(dir),
                    LayerSpec::Attention {
                        card, pre, post, ..
                    },
                ) => LayerGraphs::Attention {
                    pre: open(root, pre, card, 1, 2, core)?,
                    core: open(dir, &format!("layer-{index:02}"), card, 6, 3, core)?,
                    post: open(root, post, card, 3, 1, core)?,
                },
                _ => {
                    LayerGraphs::load_with_capacity(spec, root, core, plan.output_capacity(index))?
                }
            };
            layers.push(graph);
        }
        Ok(Self::Separate(layers))
    }

    fn close(self) -> Result<()> {
        match self {
            Self::Separate(layers) => {
                for layer in layers.into_iter().rev() {
                    layer.close()?;
                }
                Ok(())
            }
            Self::Joined {
                pre, middle, post, ..
            } => {
                post.close()?;
                middle.close()?;
                pre.close()?;
                Ok(())
            }
        }
    }
}

struct Resident {
    first: usize,
    layers: StageLayers,
    front: Option<FrontGraphs>,
    head: Option<HeadGraphs>,
}

impl Resident {
    fn load(
        package: &Package<'_>,
        root: &Path,
        plan: &StagePlan,
        options: &Options<'_>,
    ) -> Result<Self> {
        let range = &plan.range;
        let layers = StageLayers::load(package, root, plan, options)?;
        let overlap = options.overlap_ple;
        if overlap && range.start == 0 {
            let cores = plan
                .cores
                .ok_or("Missing core placement for concurrent PLE")?;
            let reserved = decoder_core(PLE_BEFORE_LAYER);
            if cores[0] == reserved || cores[1] != reserved || range.end != 2 {
                return Err("PLE and layer 0 require disjoint core placement".into());
            }
            let StageLayers::Separate(front) = &layers else {
                return Err("PLE requires separate graphs".into());
            };
            let LayerGraphs::Delta { pre, post, .. } = &front[0] else {
                return Err("Expected DeltaNet at layer 0".into());
            };
            if pre.core_mask() != 1 << cores[0] || post.core_mask() != 1 << cores[0] {
                return Err("Unexpected layer-0 core mask".into());
            }
        }
        Ok(Self {
            first: range.start,
            layers,
            front: (range.start == 0)
                .then(|| FrontGraphs::load(package, root, overlap))
                .transpose()?,
            head: (range.end == LAYERS)
                .then(|| HeadGraphs::load(package, root))
                .transpose()?,
        })
    }

    fn serve(
        &self,
        assets: &InputAssets,
        options: &Options<'_>,
        worker: &Worker<'_>,
        plan: &StagePlan,
    ) -> Result<()> {
        let mut layers = match &self.layers {
            StageLayers::Joined {
                pre,
                middle,
                post,
                weights,
            } => DeltaLayer::joined_pair(pre, middle, post, [&weights[0], &weights[1]])?
                .into_iter()
                .map(Decoder::Delta)
                .collect(),
            StageLayers::Separate(graphs) => graphs
                .iter()
                .enumerate()
                .map(|(offset, graph)| {
                    graph
                        .bind(assets.rotary.capacity(), None, options)
                        .map_err(|error| {
                            format!("Bind decoder layer {}: {error}", self.first + offset).into()
                        })
                })
                .collect::<Result<Vec<_>>>()?,
        };
        let mut front = self
            .front
            .as_ref()
            .map(|graphs| graphs.bind(assets, options.device_ple_history))
            .transpose()?;
        let mut head = self.head.as_ref().map(HeadGraphs::bind).transpose()?;
        let mut next = vec![0; HIDDEN_BYTES];
        worker.serve(&mut Stage {
            rotary: &assets.rotary,
            delta_team: options.delta_team.as_ref(),
            first: self.first,
            layers: &mut layers,
            front: front.as_mut(),
            head: head.as_mut(),
            next: &mut next,
            snapshots: options.diagnostics.snapshot.as_deref(),
            capture: options.capture,
            adjacent_rows: options.adjacent_rows && plan.adjacent_rows(),
            card: plan.shared.as_deref(),
        })
    }

    fn close(self) -> Result<()> {
        if let Some(head) = self.head {
            head.close()?;
        }
        if let Some(front) = self.front {
            front.close()?;
        }
        self.layers.close()
    }
}

pub(super) fn run_worker(
    package: &Package<'_>,
    root: &Path,
    plan: &StagePlan,
    assets: &InputAssets,
    options: &Options<'_>,
    worker: &Worker<'_>,
) -> Result<()> {
    let resident = Resident::load(package, root, plan, options)?;
    let card = plan.shared.as_deref();
    // A panic must not drop graph handles while the sibling is still executing.
    // After unwinding we cancel the request and only use the resident for release.
    let result = catch_unwind(AssertUnwindSafe(|| {
        resident.serve(assets, options, worker, plan)
    }))
    .unwrap_or_else(|_| Err("Worker panicked during execution".into()));
    if result.is_err() {
        worker.cancel();
    }
    // On cancellation a sibling may still be in a graph call. Wait for that
    // row only, never for the sibling's channel receive or thread exit.
    let _exclusive = card.map(|c| c.write().unwrap_or_else(|e| e.into_inner()));
    let release = resident.close();
    match (result, release) {
        (Err(error), Err(release)) => Err(format!("{error}, release failed: {release}").into()),
        (result, release) => result.and(release),
    }
}
