//! Shared single-position execution for the serial control and each pipeline worker.
use super::assets::RotaryTables;
use super::diagnostics::Snapshot;
use super::early::{EarlyProjection, Rows};
use super::layers::Decoder;
use super::package::PLE_BEFORE_LAYER;
use super::placement::SharedCard;
use super::Result;
pub(super) use specferry_rk1828::qwen4_attention_graph::KvCommit;
use specferry_rk1828::qwen4_delta::DeltaTeam;
use specferry_rk1828::qwen4_inputs::InputEncoder;
use specferry_rk1828::qwen4_output::OutputHead;
use specferry_rk1828::qwen4_ple_graph::PleLayer;
use specferry_rk1828::qwen4_ple_graph::PleTail;
use specferry_rk1828::runtime::generation::Phase;
use std::path::Path;
use std::sync::RwLockReadGuard;

pub(super) struct Front<'weights, 'graph> {
    pub encoder: InputEncoder<'weights>,
    pub ple: PleSchedule<'graph>,
    pub ngram: Vec<u8>,
}

pub(super) enum PleSchedule<'graph> {
    Inline(PleLayer<'graph>),
    Early {
        worker: &'graph EarlyProjection,
        rows: Rows,
        tail: PleTail<'graph>,
    },
}

impl PleSchedule<'_> {
    pub fn reset(&mut self) -> Result<()> {
        match self {
            Self::Inline(layer) => layer.reset()?,
            Self::Early { tail, .. } => tail.reset()?,
        }
        Ok(())
    }

    pub fn apply(&mut self, hidden: &mut [u8], ngram: &[u8]) -> Result<()> {
        match self {
            Self::Inline(layer) => layer.apply(hidden, ngram)?,
            Self::Early { tail, rows, .. } => tail.apply(hidden, &rows.key, &rows.value)?,
        }
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u16>> {
        Ok(match self {
            Self::Inline(layer) => layer.snapshot()?,
            Self::Early { tail, .. } => tail.snapshot()?,
        })
    }
}

pub(super) struct Head<'graph> {
    pub output: OutputHead<'graph>,
    pub logits: Vec<u8>,
}

impl Head<'_> {
    pub fn predict(&mut self, hidden: &[u8], snapshot: Option<&Snapshot<'_>>) -> Result<u32> {
        let token = self.output.run(hidden, &mut self.logits)?;
        if let Some(snapshot) = snapshot {
            snapshot.bytes("logits.f16", &self.logits)?;
        }
        Ok(token as u32)
    }
}

pub(super) fn reset_layers(first: usize, layers: &mut [Decoder<'_>]) -> Result<()> {
    for (index, layer) in (first..).zip(layers) {
        match layer {
            Decoder::Delta(layer) => layer.reset(),
            Decoder::Attention(layer) => {
                layer.reset();
                layer.initialize_kv().map_err(|error| {
                    format!("Initialize attention KV for decoder layer {index}: {error}")
                })?;
            }
        }
    }
    Ok(())
}

// Hold a read guard only while operating on this card. The release path
// takes a write guard, and neither side waits on a channel while locked.
fn active_row(card: Option<&SharedCard>) -> Result<Option<RwLockReadGuard<'_, ()>>> {
    card.map(|lock| lock.read())
        .transpose()
        .map_err(|_| "Card release lock poisoned".into())
}

/// All mutable data belongs to the worker. Only the hidden row changes ownership.
pub(super) struct Stage<'a, 'weights, 'graph> {
    pub rotary: &'weights RotaryTables,
    pub delta_team: Option<&'a DeltaTeam>,
    pub first: usize,
    pub layers: &'a mut [Decoder<'graph>],
    pub front: Option<&'a mut Front<'weights, 'graph>>,
    pub head: Option<&'a mut Head<'graph>>,
    pub next: &'a mut Vec<u8>,
    pub snapshots: Option<&'a Path>,
    pub capture: Option<&'a Path>,
    pub adjacent_rows: bool,
    pub card: Option<&'a SharedCard>,
}

impl Stage<'_, '_, '_> {
    pub fn commit_position(&mut self, position: usize) -> Result<()> {
        let _active = active_row(self.card)?;
        let row = self.snapshots.map(|root| Snapshot { root, position });
        for (index, layer) in (self.first..).zip(self.layers.iter_mut()) {
            if let Decoder::Attention(layer) = layer {
                let step = layer
                    .commit_position(position, row.is_some())
                    .map_err(|error| {
                        format!("Commit attention layer {index}, position {position}: {error}")
                    })?;
                if let Some(snapshot) = &row {
                    snapshot.attention(index, step)?;
                }
            }
        }
        Ok(())
    }

    pub fn prepare_attention(&mut self, position: usize) -> Result<()> {
        let _active = active_row(self.card)?;
        let (cos, sin) = self.rotary.row(position);
        for (index, layer) in (self.first..).zip(self.layers.iter_mut()) {
            if let Decoder::Attention(layer) = layer {
                layer
                    .prepare_position(position, cos, sin)
                    .map_err(|error| {
                        format!("Prepare attention layer {index}, position {position}: {error}")
                    })?;
            }
        }
        Ok(())
    }

    pub fn reset(&mut self) -> Result<()> {
        let _active = active_row(self.card)?;
        if let Some(front) = &mut self.front {
            front.encoder.reset();
            front.ple.reset()?;
        }
        reset_layers(self.first, self.layers)
    }

    pub fn run_row(
        &mut self,
        token: Option<u32>,
        position: usize,
        hidden: &mut Vec<u8>,
        predict: bool,
        commit: KvCommit,
        phase: Phase,
    ) -> Result<Option<u32>> {
        if commit == KvCommit::AfterHandoff
            && (self.head.is_some() || self.capture.is_some() || !predict)
        {
            return Err("Only a single non-final Decode stage may defer KV updates".into());
        }
        let _active = active_row(self.card)?;
        let row = self.snapshots.map(|root| Snapshot { root, position });
        let checkpoint = row.as_ref().filter(|_| predict);
        // The last Prefill row predicts too. Only Decode has a single row in flight.
        let team = match phase {
            Phase::Prefill => None,
            Phase::Decode => self.delta_team,
        };
        if self.first == 0 {
            let front = self.front.as_mut().ok_or("Missing input stage")?;
            front.encoder.write(
                token.ok_or("Missing input token")?,
                hidden,
                &mut front.ngram,
            )?;
        }
        if self.adjacent_rows {
            self.run_adjacent(position, hidden, checkpoint, commit, team)?;
        } else {
            self.run_layers(position, hidden, checkpoint, commit, team)?;
        }
        if let Some(row) = &row {
            let last = self.first + self.layers.len() - 1;
            row.bytes(&format!("layer-{last:02}-hidden.f16"), hidden)?;
        }
        if predict {
            if let Some(head) = &mut self.head {
                return head.predict(hidden, checkpoint).map(Some);
            }
        }
        Ok(None)
    }

    fn run_adjacent(
        &mut self,
        position: usize,
        hidden: &mut [u8],
        checkpoint: Option<&Snapshot<'_>>,
        commit: KvCommit,
        team: Option<&DeltaTeam>,
    ) -> Result<()> {
        if self.front.is_some() || self.capture.is_some() || self.card.is_none() {
            return Err("Adjacent rows require an ordinary partitioned decoder stage".into());
        }
        let [Decoder::Delta(delta), next] = &mut *self.layers else {
            return Err("Expected two adjacent layers starting with DeltaNet".into());
        };
        let first = self.first;
        let linked_error = |error: String| {
            format!(
                "Linked layers {first}-{}, position {position}: {error}",
                first + 1
            )
        };
        match next {
            Decoder::Delta(second) => {
                second
                    .run_after_delta(delta, hidden, team)
                    .map_err(linked_error)?;
                if let Some(snapshot) = checkpoint {
                    snapshot.delta(first + 1, second.snapshot()?)?;
                }
            }
            Decoder::Attention(attention) => {
                let step = attention
                    .run_after_delta(
                        delta,
                        team,
                        position,
                        hidden,
                        self.rotary.row(position),
                        commit,
                        checkpoint.is_some(),
                    )
                    .map_err(linked_error)?;
                // Deferred KV is captured once by commit_position after handoff.
                if let (Some(snapshot), Some(step)) = (checkpoint, step) {
                    snapshot.attention(first + 1, step)?;
                }
            }
        }
        if let Some(snapshot) = checkpoint {
            snapshot.delta(first, delta.snapshot()?)?;
        }
        Ok(())
    }

    fn run_layers(
        &mut self,
        position: usize,
        hidden: &mut Vec<u8>,
        checkpoint: Option<&Snapshot<'_>>,
        commit: KvCommit,
        team: Option<&DeltaTeam>,
    ) -> Result<()> {
        let (cos, sin) = self.rotary.row(position);
        for (index, layer) in (self.first..).zip(self.layers.iter_mut()) {
            if index == PLE_BEFORE_LAYER {
                let front = self.front.as_mut().ok_or("PLE needs the input stage")?;
                front.ple.apply(hidden, &front.ngram)?;
                if let Some(snapshot) = checkpoint {
                    snapshot.fp16("ple", &front.ple.snapshot()?)?;
                }
            }
            let mut execute =
                || match layer {
                    Decoder::Delta(layer) => {
                        layer.run_with_team(hidden, self.next, team).and_then(|()| {
                            if let Some(snapshot) = checkpoint {
                                snapshot
                                    .delta(index, layer.snapshot()?)
                                    .map_err(|e| e.to_string())?;
                            }
                            Ok(())
                        })
                    }
                    Decoder::Attention(layer) if commit == KvCommit::AfterHandoff => {
                        layer.run_before_commit(position, hidden, cos, sin, self.next)
                    }
                    Decoder::Attention(layer) => match checkpoint {
                        Some(snapshot) => layer
                            .run_capturing(hidden, cos, sin, self.next)
                            .and_then(|step| {
                                snapshot.attention(index, step).map_err(|e| e.to_string())
                            }),
                        None => layer.run(hidden, cos, sin, self.next),
                    },
                };
            let result = if index == 0 {
                let front = self.front.as_mut().ok_or("Missing input stage")?;
                match &mut front.ple {
                    PleSchedule::Inline(_) => execute(),
                    PleSchedule::Early { worker, rows, .. } => {
                        std::mem::swap(&mut rows.ngram, &mut front.ngram);
                        worker.during(position, rows, execute)?
                    }
                }
            } else {
                execute()
            };
            result
                .map_err(|error| format!("Decoder layer {index}, position {position}: {error}"))?;
            std::mem::swap(hidden, self.next);
            if let Some(directory) = self.capture {
                super::block::capture_layer(directory, position, index, hidden, layer)?;
            }
        }
        Ok(())
    }
}
