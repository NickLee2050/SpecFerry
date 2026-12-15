//! Keep all graph handles on the thread that opened them, through explicit release.
use super::early::{EarlyProjection, Rows};
use super::pipeline::Worker;
use super::placement::StagePlan;
use super::stage::{Front, Head, PleSchedule, Stage};
use super::{
    asset, decoder_core, floats, open, Graph, InputAssets, LayerGraphs, Options, OutputHead,
    Package, PleLayer, Result, HIDDEN_BYTES, LAYERS, LOGIT_BYTES, PLE_BEFORE_LAYER, PLE_BYTES,
};
use specferry_rk1828::qwen4_ple_graph::PleTail;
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
            scales: floats(&asset(root, scales)?)?,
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

struct Resident {
    first: usize,
    layers: Vec<LayerGraphs>,
    front: Option<FrontGraphs>,
    head: Option<HeadGraphs>,
}

impl Resident {
    fn load(package: &Package<'_>, root: &Path, plan: &StagePlan, overlap: bool) -> Result<Self> {
        let range = &plan.range;
        let layers = range
            .clone()
            .map(|index| {
                let core = plan
                    .cores
                    .map_or_else(|| package.core_for_layer(index), |cores| cores[index]);
                LayerGraphs::load_with_capacity(
                    &package.layers[index],
                    root,
                    core,
                    plan.output_capacity(index),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        if overlap && range.start == 0 {
            let cores = plan
                .cores
                .ok_or("Missing core placement for concurrent PLE")?;
            let reserved = decoder_core(PLE_BEFORE_LAYER);
            if cores[0] == reserved || cores[1] != reserved || range.end != 2 {
                return Err("PLE and layer 0 require disjoint core placement".into());
            }
            let LayerGraphs::Delta { pre, post, .. } = &layers[0] else {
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
        let mut layers = self
            .layers
            .iter()
            .enumerate()
            .map(|(offset, graph)| {
                graph.bind(options.kv, None, options).map_err(|error| {
                    format!("Bind decoder layer {}: {error}", self.first + offset).into()
                })
            })
            .collect::<Result<Vec<_>>>()?;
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
        for layer in self.layers.into_iter().rev() {
            layer.close()?;
        }
        Ok(())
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
    let resident = Resident::load(package, root, plan, options.overlap_ple)?;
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
