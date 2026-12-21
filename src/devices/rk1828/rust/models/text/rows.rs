//! Causal Gemma4 chunks and grouped single-row attention. Producers append the current block inside the
//! graph. Shared readers see the same block in its final host cache positions.

use super::{
    read, Attention, AttentionToken, History, GEMMA_WIDTH, LANES, PLE_WIDTH, UNIFIED_WIDTH,
};
use crate::fp16::from_float;
use crate::graph::{Graph, TensorLayout};
use crate::runtime::Result;
use std::ops::Range;

/// E4B C128 accepts the original pilot widths. The longer contexts use a
/// packed one-row bank and a separate M128 bank with unpacked shared readers.
pub fn e4b_rows(capacity: usize, rows: usize) -> bool {
    matches!(
        (capacity, rows),
        (128, 1 | 16 | 48 | 64) | (512 | 1024 | 2048, 1 | 128)
    )
}

struct Chunk {
    window: usize,
    position: usize,
    rows: usize,
    valid: usize,
    width: usize,
    shared: bool,
    capacity: usize,
    heads: usize,
    hidden: usize,
}

impl Chunk {
    fn new(
        history: &History,
        token: &AttentionToken<'_>,
        rows: usize,
        valid: usize,
    ) -> Result<Self> {
        let position = token.position;
        let shared = token.layer != history.owner;
        let (heads, width) = history.kind.dimensions();
        let capacity = history.capacity;
        // The Qwen rotary table covers only 64 of 256 channels.
        let shape = match history.kind {
            Attention::Qwen if token.layer < 32 && token.layer % 4 == 3 => {
                Some((super::QWEN_WIDTH, 64))
            }
            Attention::MoeLocal | Attention::MoeGlobal
                if Attention::moe(token.layer)? == history.kind =>
            {
                Some((super::MOE_WIDTH, width))
            }
            _ => None,
        };
        if let Some((hidden, rotary)) = shape {
            if shared
                || rows != 1
                || valid != 1
                || capacity != 512
                || position >= capacity
                || history.cache.occupied() != position
                || token.hidden.len() != hidden
                || token.sin.len() != rotary
                || token.cos.len() != rotary
                || token.ple.is_some()
            {
                return Err("Invalid grouped M1 history or row".into());
            }
            return Ok(Self {
                window: history.kind.window(capacity),
                position,
                rows,
                valid,
                width,
                shared,
                capacity,
                heads,
                hidden,
            });
        }
        let unified = matches!(
            history.kind,
            Attention::UnifiedLocal | Attention::UnifiedGlobal
        );
        let (kind, owner) = if unified {
            (Attention::unified(token.layer)?, token.layer)
        } else {
            Attention::gemma(token.layer)?
        };
        let hidden = if unified { UNIFIED_WIDTH } else { GEMMA_WIDTH };
        let valid_shape = if unified {
            capacity >= 512 && matches!(rows, 1 | 64 | 128)
        } else {
            e4b_rows(capacity, rows)
        };
        if (kind, owner) != (history.kind, history.owner)
            || !valid_shape
            || !(1..=rows).contains(&valid)
            || position > capacity - rows
            || position % rows != 0
            || history.cache.occupied() != position + if shared { valid } else { 0 }
        {
            return Err("Incompatible Gemma chunk or out-of-order KV history".into());
        }
        if token.hidden.len() != rows * hidden
            || token.sin.len() != rows * width
            || token.cos.len() != rows * width
            || token.ple.map(<[u16]>::len) != (!unified).then_some(rows * PLE_WIDTH)
        {
            return Err("Unexpected Gemma chunk inputs".into());
        }
        Ok(Self {
            window: kind.window(capacity),
            position,
            rows,
            valid,
            width,
            shared,
            capacity,
            heads,
            hidden,
        })
    }

    fn slots(&self) -> usize {
        if self.shared {
            self.capacity
        } else {
            self.capacity - self.rows
        }
    }

    fn sync_words(&self, ranged: bool) -> Range<usize> {
        let stripe = self.width * LANES;
        let rows = if !ranged || self.position == 0 {
            0..self.slots()
        } else if self.shared {
            self.position..self.position + self.valid
        } else {
            self.position - self.rows..self.position
        };
        rows.start * stripe..rows.end * stripe
    }

    fn mask(&self) -> Vec<u16> {
        let mut mask = vec![from_float(-10_000.); self.rows * self.capacity];
        let current = if self.shared {
            self.position
        } else {
            self.slots()
        };
        for (index, row) in mask.chunks_exact_mut(self.capacity).enumerate() {
            // Padded queries still need a nonempty softmax. They never write history.
            let visible = (index + 1).min(self.valid);
            // The producer appends at a fixed offset. Window expiry depends
            // on the logical query, never the physical position of that append.
            let first = (self.position + visible).saturating_sub(self.window);
            row[first..self.position].fill(0);
            row[current..current + visible].fill(0);
        }
        mask
    }

    fn write_history(
        &self,
        history: &History,
        graph: &Graph,
        packed: bool,
        ranged: bool,
    ) -> Result<()> {
        let (keys, values, _) = history.cache.inputs()?;
        let range = self.sync_words(ranged);
        let byte_offset = range.start * 2;
        let shape = [1, 1, self.slots() as u32, self.width as u32, LANES as u32];
        let send = |name: &str, data: &[u16]| -> Result<()> {
            let port = graph.bind_fp16_tensor(name, false, TensorLayout::Nc1hwc2, &shape)?;
            if ranged && self.position != 0 {
                port.write_range(byte_offset, data)?;
            } else {
                port.write(data)?;
            }
            Ok(())
        };
        if packed && history.cache.occupied() == 0 {
            // Both reset banks contain only zeros. Either one already has the
            // exact blocked size of the combined input.
            send("history", &keys[range])?;
        } else if packed {
            send(
                "history",
                &pack_history(&keys[range.clone()], &values[range], self.heads),
            )?;
        } else {
            send("key", &keys[range.clone()])?;
            send("value", &values[range])?;
        }
        Ok(())
    }

    fn write_inputs(&self, token: &AttentionToken<'_>, graph: &Graph, packed: bool) -> Result<()> {
        let mask = self.mask();
        let mut inputs = vec![
            ("hidden", token.hidden),
            ("cos", token.cos),
            ("sin", token.sin),
        ];
        if let Some(ple) = token.ple {
            inputs.push(("ple", ple));
        }
        if packed {
            let width = self.hidden
                + 2 * token.cos.len() / self.rows
                + if token.ple.is_some() { PLE_WIDTH } else { 0 }
                + self.capacity;
            let mut bundle = Vec::with_capacity(self.rows * width);
            for (i, row) in mask.chunks_exact(self.capacity).enumerate() {
                for &(_, data) in &inputs {
                    let columns = data.len() / self.rows;
                    bundle.extend_from_slice(&data[i * columns..(i + 1) * columns]);
                }
                bundle.extend_from_slice(row);
            }
            write_rows(graph, "bundle", self.rows, &bundle)?;
        } else {
            let mut blocked = vec![0; mask.len() * LANES];
            for (word, value) in blocked.iter_mut().step_by(LANES).zip(mask) {
                *word = value;
            }
            graph
                .bind_fp16_tensor(
                    "mask",
                    false,
                    TensorLayout::Nc1hwc2,
                    &[1, 1, self.rows as u32, self.capacity as u32, LANES as u32],
                )?
                .write(&blocked)?;
            for (name, data) in inputs {
                write_rows(graph, name, self.rows, data)?;
            }
        }
        Ok(())
    }

    fn read_outputs(&self, history: &mut History, graph: &Graph, packed: bool) -> Result<Vec<u16>> {
        let columns = if packed && !self.shared {
            self.hidden + 2 * self.heads * self.width
        } else {
            self.hidden
        };
        let mut hidden = read(
            graph,
            "result",
            TensorLayout::Undefined,
            &[1, self.rows as u32, columns as u32],
        )?;
        if !self.shared {
            if packed {
                self.unpack_result(history, &mut hidden)?;
            } else {
                let shape = [1, self.heads as u32, self.rows as u32, self.width as u32];
                let keys = read(graph, "new_key", TensorLayout::Nchw, &shape)?;
                let values = read(graph, "new_value", TensorLayout::Nchw, &shape)?;
                self.append_heads(history, &keys, &values)?;
            }
        }
        hidden[self.valid * self.hidden..].fill(0);
        Ok(hidden)
    }

    fn unpack_result(&self, history: &mut History, output: &mut Vec<u16>) -> Result<()> {
        let columns = self.hidden + 2 * self.heads * self.width;
        for i in 0..self.valid {
            let start = i * columns;
            let data = &output[start + self.hidden..start + columns];
            let (keys, values) = data.split_at(self.heads * self.width);
            history.cache.append_row(keys, values)?;
            output.copy_within(start..start + self.hidden, i * self.hidden);
        }
        output.truncate(self.rows * self.hidden);
        Ok(())
    }

    fn append_heads(&self, history: &mut History, keys: &[u16], values: &[u16]) -> Result<()> {
        // Each separate output is [1, heads, rows, width]. The cache takes one
        // token at a time with the heads next to each other.
        let mut key = vec![0; self.heads * self.width];
        let mut value = vec![0; self.heads * self.width];
        for row in 0..self.valid {
            for head in 0..self.heads {
                let start = (head * self.rows + row) * self.width;
                let source = start..start + self.width;
                let dest = head * self.width..(head + 1) * self.width;
                key[dest.clone()].copy_from_slice(&keys[source.clone()]);
                value[dest].copy_from_slice(&values[source]);
            }
            history.cache.append_row(&key, &value)?;
        }
        Ok(())
    }
}

fn write_rows(graph: &Graph, name: &str, rows: usize, values: &[u16]) -> Result<()> {
    if values.iter().any(|v| v & 0x7c00 == 0x7c00) {
        return Err(format!("Non-finite input in {name}").into());
    }
    graph
        .bind_fp16_tensor(
            name,
            false,
            TensorLayout::Undefined,
            &[1, rows as u32, (values.len() / rows) as u32],
        )?
        .write(values)?;
    Ok(())
}

fn pack_history(keys: &[u16], values: &[u16], heads: usize) -> Vec<u16> {
    // Local 12B layers use all 16 lanes. Other shapes leave zero padding.
    let mut packed = keys.to_vec();
    for (dst, src) in packed
        .chunks_exact_mut(LANES)
        .zip(values.chunks_exact(LANES))
    {
        dst[heads..2 * heads].copy_from_slice(&src[..heads]);
    }
    packed
}

/// Use one graph per layer and visit consecutive chunks starting at position
/// zero. Only the final chunk may have fewer valid tokens than compiled rows.
pub fn step(
    history: &mut History,
    graph: &Graph,
    token: AttentionToken<'_>,
    rows: usize,
    valid: usize,
    packed: bool,
) -> Result<Vec<u16>> {
    step_with_sync(history, graph, token, rows, valid, packed, true)
}

/// Pass `ranged=false` to initialize a different graph at a phase boundary.
pub fn step_with_sync(
    history: &mut History,
    graph: &Graph,
    token: AttentionToken<'_>,
    rows: usize,
    valid: usize,
    packed: bool,
    ranged: bool,
) -> Result<Vec<u16>> {
    let chunk = Chunk::new(history, &token, rows, valid)?;
    if rows == 1 && !packed {
        return history.step_with_sync(graph, token, ranged);
    }
    chunk.write_history(history, graph, packed, ranged)?;
    chunk.write_inputs(&token, graph, packed)?;
    graph.run()?;
    chunk.read_outputs(history, graph, packed)
}

#[cfg(test)]
mod tests {
    use super::*;
    const CAPACITY: usize = 128;
    const HEADS: usize = 2;

    #[test]
    fn e4b_c512_owner_and_reader_agree_on_a_partial_fourth_chunk() {
        for layer in [22, 23, 24, 29] {
            let (kind, owner) = Attention::gemma(layer).unwrap();
            let (heads, width) = kind.dimensions();
            let mut history = History::new(kind, owner, 512).unwrap();
            let shared = layer != owner;
            let row = vec![1; heads * width];
            for _ in 0..384 + usize::from(shared) {
                history.cache.append_row(&row, &row).unwrap();
            }
            let ple = vec![0; 128 * PLE_WIDTH];
            let token = AttentionToken {
                layer,
                position: 384,
                hidden: &vec![0; 128 * GEMMA_WIDTH],
                cos: &vec![0; 128 * width],
                sin: &vec![0; 128 * width],
                ple: Some(&ple),
            };
            let chunk = Chunk::new(&history, &token, 128, 1).unwrap();
            let stripe = width * LANES;
            let expected = if shared { 384..385 } else { 256..384 };
            assert_eq!(
                chunk.sync_words(true),
                expected.start * stripe..expected.end * stripe
            );
            for mask in chunk.mask().chunks_exact(512) {
                assert!(mask[..385].iter().all(|&value| value == 0));
                assert!(mask[385..].iter().all(|&value| value != 0));
            }
            assert_eq!(history.cache.occupied(), 384 + usize::from(shared));
        }
        assert!(!e4b_rows(128, 128));
        assert!(e4b_rows(1024, 128));
        assert!(!e4b_rows(1024, 64));
    }

    #[test]
    fn unified_tail_keeps_only_real_rows_and_all_live_lanes() {
        for layer in [0, 5] {
            let kind = Attention::unified(layer).unwrap();
            let (heads, width) = kind.dimensions();
            let mut history = History::new(kind, layer, 512).unwrap();
            let hidden = vec![0; 128 * UNIFIED_WIDTH];
            let angles = vec![0; 128 * width];
            let row = vec![7; heads * width];
            for _ in 0..384 {
                history.cache.append_row(&row, &row).unwrap();
            }
            let token = AttentionToken {
                layer,
                position: 384,
                hidden: &hidden,
                cos: &angles,
                sin: &angles,
                ple: None,
            };
            let chunk = Chunk::new(&history, &token, 128, 1).unwrap();
            assert_eq!(
                chunk.sync_words(true),
                256 * width * LANES..384 * width * LANES
            );
            for mask in chunk.mask().chunks_exact(512) {
                assert!(mask[..385].iter().all(|&v| v == 0));
                assert!(mask[385..].iter().all(|&v| v != 0));
            }
            let mut output = vec![0; 128 * (UNIFIED_WIDTH + 2 * heads * width)];
            let tail = &mut output[UNIFIED_WIDTH..];
            tail[..heads * width].fill(11);
            tail[heads * width..2 * heads * width].fill(19);
            chunk.unpack_result(&mut history, &mut output).unwrap();
            assert_eq!(history.cache.occupied(), 385);
            let (keys, values, _) = history.cache.inputs().unwrap();
            let start = 384 * width * LANES;
            let packed = pack_history(
                &keys[start..start + LANES],
                &values[start..start + LANES],
                heads,
            );
            assert_eq!(packed[..heads], vec![11; heads]);
            assert_eq!(packed[heads..2 * heads], vec![19; heads]);
            assert!(packed[2 * heads..].iter().all(|&v| v == 0));
            assert!(Chunk::new(&history, &token, 128, 1).is_err());
        }
    }

    #[test]
    fn local_and_global_windows_use_absolute_query_positions() {
        for kind in [
            Attention::GemmaLocal,
            Attention::MoeLocal,
            Attention::UnifiedLocal,
            Attention::GemmaGlobal,
            Attention::Qwen,
        ] {
            let window = kind.window(2048);
            for position in [384, 512, 896, 1024, 1920] {
                for shared in [false, true] {
                    let mut chunk = Chunk {
                        window,
                        capacity: 2048,
                        rows: 128,
                        valid: 128,
                        position,
                        shared,
                        width: 256,
                        heads: 2,
                        hidden: GEMMA_WIDTH,
                    };
                    for valid in [1, 127, 128] {
                        chunk.valid = valid;
                        for (q, row) in chunk.mask().chunks_exact(2048).enumerate() {
                            let last = position + q.min(valid - 1);
                            let start = if shared { position } else { 1920 };
                            let actual: Vec<_> = row
                                .iter()
                                .enumerate()
                                .filter(|(_, x)| **x == 0)
                                .map(|(slot, _)| {
                                    if slot < position {
                                        slot
                                    } else {
                                        position + slot.checked_sub(start).unwrap()
                                    }
                                })
                                .collect();
                            assert_eq!(
                                actual,
                                ((last + 1).saturating_sub(window)..=last).collect::<Vec<_>>()
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn producer_and_shared_masks_exclude_future_rows_and_tail_padding() {
        for shared in [false, true] {
            let chunk = Chunk {
                window: CAPACITY,
                heads: HEADS,
                hidden: GEMMA_WIDTH,
                capacity: CAPACITY,
                position: 16,
                rows: 16,
                valid: 7,
                width: 256,
                shared,
            };
            let current = if shared { 16 } else { 112 };
            for (query, row) in chunk.mask().chunks_exact(CAPACITY).enumerate() {
                for (key, &value) in row.iter().enumerate() {
                    let visible = key < 16 || (current..=current + query.min(6)).contains(&key);
                    assert_eq!(value, if visible { 0 } else { 0xf0e2 });
                }
            }
        }
    }

    #[test]
    fn first_chunk_and_phase_change_refresh_every_slot() {
        let stripe = 512 * LANES;
        let mut chunk = Chunk {
            window: CAPACITY,
            heads: HEADS,
            hidden: GEMMA_WIDTH,
            capacity: CAPACITY,
            position: 0,
            rows: 16,
            valid: 16,
            width: 512,
            shared: false,
        };
        assert_eq!(chunk.sync_words(true), 0..112 * stripe);
        chunk.position = 32;
        chunk.valid = 11;
        assert_eq!(chunk.sync_words(true), 16 * stripe..32 * stripe);
        chunk.shared = true;
        assert_eq!(chunk.sync_words(true), 32 * stripe..43 * stripe);
        chunk.rows = 1;
        chunk.valid = 1;
        chunk.position = 43;
        assert_eq!(chunk.sync_words(false), 0..128 * stripe);
        assert_eq!(chunk.sync_words(true), 43 * stripe..44 * stripe);
        chunk.shared = false;
        assert_eq!(chunk.sync_words(false), 0..127 * stripe);
        assert_eq!(chunk.sync_words(true), 42 * stripe..43 * stripe);
    }

    #[test]
    fn packed_and_separate_outputs_commit_identical_live_heads() {
        let mut packed = History::new(Attention::GemmaLocal, 22, CAPACITY).unwrap();
        let mut split = History::new(Attention::GemmaLocal, 22, CAPACITY).unwrap();
        let chunk = Chunk {
            window: CAPACITY,
            heads: HEADS,
            hidden: GEMMA_WIDTH,
            capacity: CAPACITY,
            position: 0,
            rows: 16,
            valid: 7,
            width: 256,
            shared: false,
        };
        let plane = chunk.rows * chunk.width;
        let keys: Vec<_> = (0..HEADS * plane).map(|i| i as u16).collect();
        let values: Vec<_> = keys.iter().map(|v| v + 8192).collect();
        let mut result = Vec::new();
        for row in 0..chunk.rows {
            result.extend_from_slice(&[row as u16; GEMMA_WIDTH]);
            for data in [&keys, &values] {
                for head in 0..HEADS {
                    let start = head * plane + row * chunk.width;
                    result.extend_from_slice(&data[start..start + chunk.width]);
                }
            }
        }
        chunk.unpack_result(&mut packed, &mut result).unwrap();
        chunk.append_heads(&mut split, &keys, &values).unwrap();
        assert_eq!(packed.cache.occupied(), chunk.valid);
        assert_eq!(
            packed.cache.inputs().unwrap(),
            split.cache.inputs().unwrap()
        );
        for row in 0..chunk.valid {
            assert_eq!(
                &result[row * GEMMA_WIDTH..(row + 1) * GEMMA_WIDTH],
                &[row as u16; GEMMA_WIDTH]
            );
        }
        let (k, v, _) = packed.cache.inputs().unwrap();
        let joined = pack_history(k, v, HEADS);
        assert_eq!(&joined[LANES..LANES + 4], &[1, 4097, 8193, 12289]);
        assert!(joined[chunk.valid * chunk.width * LANES..]
            .iter()
            .all(|&v| v == 0));
    }
}
