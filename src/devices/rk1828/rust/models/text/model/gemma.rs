//! Dense Gemma4 generation with a fixed-width Prefill bank and single-row Decode.
//! Both banks use the same logical KV history. Each physical graph must receive
//! a complete initial image before incremental updates become valid.
use super::{Layer, Rotary, Table, TextDecoder, TextModel};
use crate::graph::{Graph, TensorLayout};
use crate::runtime::generation::{Generation, Mode, Phase};
use crate::runtime::prefill::PromptPlan;
use crate::runtime::tensor::write_words;
use crate::runtime::Result;
use crate::text::{
    gemma_inputs, greedy, read, rows, Attention, AttentionToken, History, GEMMA_LAYERS,
    GEMMA_WIDTH, LANES, PLE_WIDTH, UNIFIED_WIDTH,
};
use std::path::Path;
use std::time::{Duration, Instant};

const TABLE_WIDTH: usize = GEMMA_LAYERS * PLE_WIDTH;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ports {
    Separate,
    Packed,
    ProducersOnly,
}

impl Ports {
    pub fn packed(self, index: usize) -> bool {
        self == Self::Packed || (self == Self::ProducersOnly && index < 24)
    }
}

pub struct Bank<'a> {
    rows: usize,
    ports: Ports,
    ple: Option<&'a Graph>,
    // A missing wide layer reuses its resident M1 graph, one valid row at a time.
    layers: Vec<Option<&'a Graph>>,
}

impl<'a> Bank<'a> {
    pub fn bind(
        rows: usize,
        ports: Ports,
        mut graph: impl FnMut(&str) -> Result<&'a Graph>,
    ) -> Result<Self> {
        if !matches!(rows, 1 | 16 | 48 | 64 | 128) {
            return Err("Unknown Gemma row count".into());
        }
        let ple = Some(graph("ple")?);
        let layers = (0..GEMMA_LAYERS)
            .map(|i| graph(&format!("layer-{i:02}/attention")).map(Some))
            .collect::<Result<_>>()?;
        Ok(Self {
            rows,
            ports,
            ple,
            layers,
        })
    }

    fn inputs(
        &self,
        words: &Table,
        table: Option<&Table>,
        ids: &[u32],
    ) -> Result<(Vec<u16>, Option<Vec<u16>>)> {
        if self.ple.is_none() && table.is_none() {
            let mut hidden = vec![0; self.rows * words.width];
            for (id, row) in ids.iter().zip(hidden.chunks_exact_mut(words.width)) {
                row.copy_from_slice(&words.lookup(*id)?);
            }
            return Ok((hidden, None));
        }
        let table = table.ok_or("Missing Gemma per-layer table")?;
        let ple = self.ple.ok_or("Missing Gemma per-layer projection")?;
        let mut hidden = vec![0; self.rows * GEMMA_WIDTH];
        let mut features = vec![0; self.rows * TABLE_WIDTH];
        for ((&id, h), p) in ids
            .iter()
            .zip(hidden.chunks_exact_mut(GEMMA_WIDTH))
            .zip(features.chunks_exact_mut(TABLE_WIDTH))
        {
            h.copy_from_slice(&words.lookup(id)?);
            p.copy_from_slice(&table.lookup(id)?);
        }
        let projected = if self.rows == 1 {
            gemma_inputs(ple, &hidden, &features)?
        } else {
            for (port, values) in [("hidden", &hidden), ("table", &features)] {
                if values.iter().any(|v| v & 0x7c00 == 0x7c00) {
                    return Err(format!("Non-finite Gemma {port}").into());
                }
                ple.bind_fp16_tensor(
                    port,
                    false,
                    TensorLayout::Undefined,
                    &[1, self.rows as u32, (values.len() / self.rows) as u32],
                )?
                .write(values)?;
            }
            ple.run()?;
            read(
                ple,
                "ple",
                TensorLayout::Undefined,
                &[1, self.rows as u32, TABLE_WIDTH as u32],
            )?
        };
        Ok((hidden, Some(projected)))
    }
}

/// A layer without a second graph keeps its M1 cache warm across chunks.
fn single_rows(
    history: &mut History,
    graph: &Graph,
    token: AttentionToken<'_>,
    valid: usize,
) -> Result<Vec<u16>> {
    let (_, width) = history.kind.dimensions();
    let mut output = vec![0; token.hidden.len()];
    for i in 0..valid {
        let row = i * UNIFIED_WIDTH..(i + 1) * UNIFIED_WIDTH;
        let rotary = i * width..(i + 1) * width;
        let input = AttentionToken {
            layer: token.layer,
            position: token.position + i,
            hidden: &token.hidden[row.clone()],
            cos: &token.cos[rotary.clone()],
            sin: &token.sin[rotary],
            ple: None,
        };
        output[row].copy_from_slice(&history.step_with_sync(graph, input, true)?);
    }
    Ok(output)
}

fn angles(table: &Rotary, start: usize, count: usize) -> (Vec<u16>, Vec<u16>) {
    let mut cos = Vec::with_capacity(count * table.width);
    let mut sin = Vec::with_capacity(count * table.width);
    for i in start..start + count {
        let (c, s) = table.position(i);
        cos.extend_from_slice(c);
        sin.extend_from_slice(s);
    }
    (cos, sin)
}

fn per_layer(projected: &[u16], layer: usize) -> Vec<u16> {
    let mut result = Vec::with_capacity(projected.len() / GEMMA_LAYERS);
    for row in projected.chunks_exact(TABLE_WIDTH) {
        result.extend_from_slice(&row[layer * PLE_WIDTH..(layer + 1) * PLE_WIDTH]);
    }
    result
}

/// Only collected on untimed, teacher-forced requests. KV contains all live
/// keys then values in layer order. Hidden rows include the first Decode step.
pub struct Snapshot {
    hidden: Vec<Vec<u16>>,
    kv: Vec<u16>,
}

impl Snapshot {
    pub fn new() -> Self {
        Self {
            hidden: Vec::new(),
            kv: Vec::new(),
        }
    }

    pub fn save(&self, root: &Path) -> Result<()> {
        std::fs::create_dir(root)?;
        for (i, data) in self.hidden.iter().enumerate() {
            write_words(
                &root.join(format!("layer-{i:02}.f16")),
                data,
                u16::to_le_bytes,
            )?;
        }
        write_words(&root.join("kv.f16"), &self.kv, u16::to_le_bytes)?;
        Ok(())
    }
}

impl Default for Snapshot {
    fn default() -> Self {
        Self::new()
    }
}

pub struct Gemma<'a> {
    shape_pair: bool,
    model: TextDecoder<'a>,
    single: Option<Bank<'a>>,
    wide: Option<Bank<'a>>,
    max_m1_tail: usize,
}

impl<'a> Gemma<'a> {
    pub fn new(
        root: &Path,
        capacity: usize,
        ports: Ports,
        mut graph: impl FnMut(&str) -> Result<&'a Graph>,
        wide: Option<Bank<'a>>,
    ) -> Result<Self> {
        let model = TextDecoder::from_graphs(root, TextModel::Gemma4, capacity, &mut graph)?;
        let single = Bank::bind(1, ports, graph)?;
        Ok(Self {
            shape_pair: false,
            model,
            single: Some(single),
            wide,
            max_m1_tail: 0,
        })
    }

    /// The TTFT-only placement omits duplicate M1 graphs. A mixed placement
    /// keeps every M1 graph and can resume ordinary autoregressive Decode.
    pub fn unified(
        root: &Path,
        capacity: usize,
        rows: usize,
        packed: bool,
        prefill_only: bool,
        head_count: usize,
        shape_pair: bool,
        graph: impl Fn(&str) -> Option<&'a Graph>,
    ) -> Result<Self> {
        if shape_pair && (rows != 128 || !packed || prefill_only) {
            return Err("The shape pair requires packed M128 and M1".into());
        }
        if !matches!(rows, 64 | 128) {
            return Err("Expected M64 or M128 for Gemma4-12B".into());
        }
        let model = TextDecoder::from_graphs_with_heads(
            root,
            TextModel::Gemma4Unified,
            capacity,
            head_count,
            |name| {
                graph(name)
                    .or_else(|| {
                        if prefill_only {
                            graph(&format!("wide/{name}"))
                        } else {
                            None
                        }
                    })
                    .ok_or_else(|| format!("Missing Gemma4-12B graph {name}").into())
            },
        )?;
        let mut narrow = Vec::new();
        let mut wide = Vec::new();
        for i in 0..model.decoder.layers.len() {
            let name = format!("layer-{i:02}/attention");
            narrow.push(graph(&name));
            wide.push(if shape_pair {
                Some(graph(&name).ok_or("Missing dual-shape decoder")?)
            } else {
                graph(&format!("wide/{name}"))
            });
        }
        if !wide.iter().any(Option::is_some) {
            return Err("Expected at least one wide graph".into());
        }
        Ok(Self {
            shape_pair,
            model,
            single: (!prefill_only).then_some(Bank {
                rows: 1,
                ports: if shape_pair {
                    Ports::Packed
                } else {
                    Ports::Separate
                },
                ple: None,
                layers: narrow,
            }),
            wide: Some(Bank {
                rows,
                ports: if packed {
                    Ports::Packed
                } else {
                    Ports::Separate
                },
                ple: None,
                layers: wide,
            }),
            max_m1_tail: 0,
        })
    }

    /// Run a short final Prefill block on the existing Decode bank. Zero
    /// restores padding. Requests that select only M1 are unaffected.
    pub fn set_m1_tail(&mut self, max_rows: usize) -> Result<()> {
        if max_rows != 0
            && (self.single.is_none() || !self.wide.as_ref().is_some_and(|b| max_rows < b.rows))
        {
            return Err("A short M1 tail requires both banks and fewer rows than one block".into());
        }
        self.max_m1_tail = max_rows;
        Ok(())
    }

    pub fn generate(
        &mut self,
        prompt: &[u32],
        mode: Mode<'_>,
        wide: bool,
        mut audit: Option<&mut Snapshot>,
    ) -> Result<(Generation, Option<Duration>)> {
        let capacity = self.model.capacity;
        let width = self.model.embeddings.width;
        if self.single.is_none() && (!wide || mode != Mode::Generate(1)) {
            return Err("Prefill-only placement supports one wide prediction".into());
        }
        let policy = self.model.family.generation_policy(capacity)?;
        policy.validate(prompt, mode)?;
        if audit.is_some() && !matches!(mode, Mode::Forced(_)) {
            return Err("Use fixed history for Gemma snapshots".into());
        }
        let prefill = if wide {
            self.wide.as_ref().ok_or("Missing Prefill bank")?
        } else {
            self.single.as_ref().ok_or("Missing single-row bank")?
        };
        let plan = PromptPlan::new(prompt.len(), prefill.rows, self.max_m1_tail, capacity)?;
        self.model.reset();
        let decoder = &mut self.model.decoder;
        let table = self.model.ple.as_ref().map(|(table, _)| table);
        if let Some(snapshot) = audit.as_deref_mut() {
            snapshot.hidden = vec![Vec::new(); decoder.layers.len()];
            snapshot.kv.clear();
        }
        let mut first_decode = None;
        let output = policy.run(prompt, mode, 0, |tokens, start, phase| {
            let timer = (phase == Phase::Decode && start == prompt.len()).then(Instant::now);
            let mut last = Vec::new();
            for (position, ids, use_wide) in plan.chunks(start, tokens) {
                let bank = if use_wide {
                    prefill
                } else {
                    self.single.as_ref().ok_or("Missing single-row bank")?
                };
                let (mut hidden, projected) = bank.inputs(&self.model.embeddings, table, ids)?;
                let local = angles(
                    decoder
                        .local
                        .as_ref()
                        .ok_or("Missing sliding rotary table")?,
                    position,
                    bank.rows,
                );
                let global = angles(&decoder.global, position, bank.rows);

                for (i, graph) in bank.layers.iter().enumerate() {
                    let Layer::Attention {
                        owner,
                        kind,
                        graph: primary,
                    } = decoder.layers[i]
                    else {
                        return Err("Expected Gemma attention".into());
                    };
                    let (cos, sin) =
                        if matches!(kind, Attention::GemmaLocal | Attention::UnifiedLocal) {
                            &local
                        } else {
                            &global
                        };
                    let ple = projected.as_ref().map(|data| per_layer(data, i));
                    let token = AttentionToken {
                        layer: i,
                        position,
                        hidden: &hidden,
                        cos,
                        sin,
                        ple: ple.as_deref(),
                    };
                    let history = decoder.history[owner]
                        .as_mut()
                        .ok_or("Missing Gemma history")?;
                    let packed = bank.ports.packed(i);
                    if self.shape_pair {
                        // RKNN3 orders these two compiled shapes by descending row count.
                        graph
                            .ok_or("Missing dual-shape layer")?
                            .select_shape(u32::from(bank.rows == 1))?;
                    }
                    let ranged = plan.incremental(position, prefill.layers[i].is_some());
                    hidden = match graph {
                        None => single_rows(history, primary, token, ids.len())?,
                        Some(graph) if bank.rows == 1 && !packed => {
                            history.step_with_sync(graph, token, ranged)?
                        }
                        Some(graph) => rows::step_with_sync(
                            history,
                            graph,
                            token,
                            bank.rows,
                            ids.len(),
                            packed,
                            ranged,
                        )?,
                    };
                    if let Some(snapshot) = audit.as_deref_mut() {
                        snapshot.hidden[i].extend_from_slice(&hidden[..ids.len() * width]);
                    }
                }
                let end = ids.len() * width;
                last = hidden[end - width..end].to_vec();
            }
            let id = greedy(self.model.family, &self.model.heads, &last)?;
            if let Some(t) = timer {
                first_decode = Some(t.elapsed())
            }
            Ok(Some(id))
        })?;
        if let Some(snapshot) = audit {
            let count = prompt.len() + output.ids.len() - 1;
            if snapshot
                .hidden
                .iter()
                .any(|rows| rows.len() != count * width)
            {
                return Err("Incomplete Gemma hidden snapshot".into());
            }
            for h in decoder.history.iter().flatten() {
                if h.cache.occupied() != count {
                    return Err("Incomplete Gemma KV snapshot".into());
                }
                let (keys, values, _) = h.cache.inputs()?;
                let (heads, width) = h.kind.dimensions();
                for data in [keys, values] {
                    for stripe in data[..count * width * LANES].chunks_exact(LANES) {
                        snapshot.kv.extend_from_slice(&stripe[..heads]);
                    }
                }
            }
        }
        Ok((output, first_decode))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn producer_grouping_stops_at_first_shared_reader() {
        for index in 0..GEMMA_LAYERS {
            assert_eq!(
                Ports::ProducersOnly.packed(index),
                Attention::gemma(index).unwrap().1 == index
            );
            assert!(Ports::Packed.packed(index));
            assert!(!Ports::Separate.packed(index));
        }
    }

    #[test]
    fn per_layer_rows_keep_the_token_stride() {
        let mut table = vec![0; 3 * TABLE_WIDTH];
        table[TABLE_WIDTH + 5 * PLE_WIDTH] = 17;
        table[2 * TABLE_WIDTH + 6 * PLE_WIDTH - 1] = 42;
        let packed = per_layer(&table, 5);
        assert_eq!(packed.len(), 3 * PLE_WIDTH);
        assert_eq!(packed[PLE_WIDTH], 17);
        assert_eq!(packed.last(), Some(&42));
    }
}
