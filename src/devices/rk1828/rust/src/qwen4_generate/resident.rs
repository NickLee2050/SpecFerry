//! Keep all graph handles on the thread that opened them, through explicit release.
use super::pipeline::Worker;
use super::placement::{SharedCard, StagePlan};
use super::stage::{Front, Head, Stage};
use super::{
    asset, decoder_core, floats, open, Graph, InputAssets, LayerGraphs, Options, OutputHead,
    Package, PleLayer, Result, HIDDEN_BYTES, LAYERS, LOGIT_BYTES, PLE_BEFORE_LAYER, PLE_BYTES,
};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

pub(super) struct FrontGraphs {
    projections: Graph,
    tail: Graph,
    scales: Vec<f32>,
}

impl FrontGraphs {
    pub fn load(package: &Package<'_>, root: &Path) -> Result<Self> {
        let card = package.layers[PLE_BEFORE_LAYER].card();
        let [projections, tail, scales] = package.ple;
        let core = decoder_core(PLE_BEFORE_LAYER);
        Ok(Self {
            projections: open(root, projections, card, 1, 2, core)?,
            tail: open(root, tail, card, 3, 2, core)?,
            scales: floats(&asset(root, scales)?)?,
        })
    }

    pub fn bind<'a, 'g>(&'g self, assets: &'a InputAssets) -> Result<Front<'a, 'g>> {
        Ok(Front {
            encoder: assets.encoder()?,
            ple: PleLayer::new(&self.projections, &self.tail, &self.scales)?,
            ngram: vec![0; PLE_BYTES],
        })
    }

    pub fn close(self) -> Result<()> {
        self.tail.close()?;
        self.projections.close()?;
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
    fn load(package: &Package<'_>, root: &Path, plan: &StagePlan) -> Result<Self> {
        let range = &plan.range;
        let layers = range
            .clone()
            .map(|index| {
                let core = plan
                    .cores
                    .map_or_else(|| package.core_for_layer(index), |cores| cores[index]);
                LayerGraphs::load(&package.layers[index], root, core)
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            first: range.start,
            layers,
            front: (range.start == 0)
                .then(|| FrontGraphs::load(package, root))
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
        card: Option<&SharedCard>,
    ) -> Result<()> {
        let mut layers = self
            .layers
            .iter()
            .enumerate()
            .map(|(offset, graph)| {
                graph
                    .bind(options.kv, None, options.device_rows)
                    .map_err(|error| {
                        format!("Bind decoder layer {}: {error}", self.first + offset).into()
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut front = self
            .front
            .as_ref()
            .map(|graphs| graphs.bind(assets))
            .transpose()?;
        let mut head = self.head.as_ref().map(HeadGraphs::bind).transpose()?;
        let mut next = vec![0; HIDDEN_BYTES];
        worker.serve(&mut Stage {
            assets,
            first: self.first,
            layers: &mut layers,
            front: front.as_mut(),
            head: head.as_mut(),
            next: &mut next,
            snapshots: options.diagnostics.snapshot.as_deref(),
            card,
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
    let resident = Resident::load(package, root, plan)?;
    let card = plan.shared.as_deref();
    // A panic must not drop graph handles while the sibling is still executing.
    // After unwinding we cancel the request and only use the resident for release.
    let result = catch_unwind(AssertUnwindSafe(|| {
        resident.serve(assets, options, worker, card)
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
