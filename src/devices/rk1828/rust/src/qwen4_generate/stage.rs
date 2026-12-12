//! Shared single-position execution for the serial control and each pipeline worker.
use super::diagnostics::Snapshot;
use super::placement::SharedCard;
use super::{Decoder, InputAssets, InputEncoder, OutputHead, PleLayer, Result, PLE_BEFORE_LAYER};
use std::path::Path;
use std::sync::RwLockReadGuard;

pub(super) struct Front<'weights, 'graph> {
    pub encoder: InputEncoder<'weights>,
    pub ple: PleLayer<'graph>,
    pub ngram: Vec<u8>,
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
    pub assets: &'weights InputAssets,
    pub first: usize,
    pub layers: &'a mut [Decoder<'graph>],
    pub front: Option<&'a mut Front<'weights, 'graph>>,
    pub head: Option<&'a mut Head<'graph>>,
    pub next: &'a mut Vec<u8>,
    pub snapshots: Option<&'a Path>,
    pub card: Option<&'a SharedCard>,
}

impl Stage<'_, '_, '_> {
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
    ) -> Result<Option<u32>> {
        let _active = active_row(self.card)?;
        let row = self.snapshots.map(|root| Snapshot { root, position });
        let checkpoint = row.as_ref().filter(|_| predict);
        if self.first == 0 {
            let front = self.front.as_mut().ok_or("Missing input stage")?;
            front.encoder.write(
                token.ok_or("Missing input token")?,
                hidden,
                &mut front.ngram,
            )?;
        }
        let (cos, sin) = self.assets.rotary(position);
        for (index, layer) in (self.first..).zip(self.layers.iter_mut()) {
            if index == PLE_BEFORE_LAYER {
                let front = self.front.as_mut().ok_or("PLE needs the input stage")?;
                front.ple.apply(hidden, &front.ngram)?;
                if let Some(snapshot) = checkpoint {
                    snapshot.fp16("ple", &front.ple.snapshot()?)?;
                }
            }
            let result =
                match layer {
                    Decoder::Delta(layer) => layer.run(hidden, self.next).and_then(|()| {
                        if let Some(snapshot) = checkpoint {
                            snapshot
                                .delta(index, layer.snapshot()?)
                                .map_err(|e| e.to_string())?;
                        }
                        Ok(())
                    }),
                    Decoder::Attention(layer) => match checkpoint {
                        Some(snapshot) => layer
                            .run_capturing(hidden, cos, sin, self.next)
                            .and_then(|step| {
                                snapshot.attention(index, step).map_err(|e| e.to_string())
                            }),
                        None => layer.run(hidden, cos, sin, self.next),
                    },
                };
            result
                .map_err(|error| format!("Decoder layer {index}, position {position}: {error}"))?;
            std::mem::swap(hidden, self.next);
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
}
