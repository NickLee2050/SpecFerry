//! Chronological positions for fixed Gemma4 attention graphs. The current rows
//! are always at the right of the key axis. Only old KV slots wrap.
use super::{
  open, read_f32, read_words, BlockTrace, Capture, Graph, Layer, Pair, C, FOUR_CARD_ORDER, H, M,
};
use crate::fp16::from_float;
use crate::runtime::Result;
use std::path::Path;

pub(super) const LONG: usize = 2048;
const WINDOW: usize = 1024;

#[derive(Clone, Copy)]
pub(super) struct View {
  pub capacity: usize,
  pub rows: usize,
  limit: usize,
}

impl View {
  pub fn new(context: usize, dim: usize, rows: usize) -> Self {
    debug_assert!(matches!(context, C | LONG));
    debug_assert!(matches!(rows, 1 | M) || (context == LONG && rows == 64));
    debug_assert!(matches!(dim, 256 | 512));
    let limit = if dim == 256 {
      context.min(WINDOW)
    } else {
      context
    };
    let capacity = if context > limit && rows > 1 {
      limit + rows
    } else {
      limit
    };
    Self {
      capacity,
      rows,
      limit,
    }
  }

  pub fn past(self) -> usize {
    self.capacity - self.rows
  }

  // The M1 graph is idle while full blocks run. Its history is a ring, so only the last
  // past() slots written before its first use can survive. Keep offsets in absolute rows.
  pub fn retained<'a>(
    self,
    end: usize,
    before_use: usize,
    packed: &'a [u16],
    stride: usize,
  ) -> &'a [u16] {
    let oldest = before_use.saturating_sub(self.past());
    let keep = end.saturating_sub(oldest).min(packed.len() / stride);
    &packed[packed.len() - keep * stride..]
  }

  // Each query sees exactly the last limit keys, including its own. Keep
  // absolute positions for RoPE even as old keys wrap in physical storage.
  pub fn mask(self, mask: &mut [u16], start: usize, query: usize) {
    debug_assert_eq!(mask.len(), self.capacity);
    debug_assert!(query < self.rows);
    let first = (start + query + 1).saturating_sub(self.limit);
    let past = self.past();
    let visible = start - first;
    let offset = first % past;
    let n = visible.min(past - offset);
    mask.fill(from_float(-10000.0));
    mask[offset..offset + n].fill(0);
    mask[..visible - n].fill(0);
    mask[past..=past + query].fill(0);
  }

  pub fn commit(
    self,
    end: usize,
    packed: &[u16],
    stride: usize,
    mut write: impl FnMut(usize, &[u16]) -> Result<()>,
  ) -> Result<()> {
    if stride == 0 || packed.is_empty() || packed.len() % stride != 0 {
      return Err("Invalid packed KV rows".into());
    }
    let count = packed.len() / stride;
    if count > self.past() || count > end {
      return Err("Invalid KV commit position".into());
    }
    let offset = (end - count) % self.past();
    let split = count.min(self.past() - offset) * stride;
    write(2 * offset * stride, &packed[..split])?;
    if split < packed.len() {
      write(0, &packed[split..])?;
    }
    Ok(())
  }
}

fn snapshot(graph: &Graph, name: &str) -> Result<()> {
  println!("snapshot={name} free_bytes={:?}", graph.free_bytes()?);
  Ok(())
}

impl Layer {
  pub(super) fn windowed(
    bank: &Path,
    root: &Path,
    index: usize,
    dim: usize,
    (card, narrow, wide): (usize, u32, u32),
    inspect: bool,
  ) -> Result<Self> {
    let dir = root.join(format!("layer-{index:02}"));
    let device = FOUR_CARD_ORDER[card];
    let load = |rows, core| -> Result<Graph> {
      let label = format!("m{rows}");
      let graph = open(&dir, &label, device, 2, 3, core)?;
      let view = View::new(LONG, dim, rows);
      graph.bind_fp16_tensor(
        "bundle",
        false,
        super::Undefined,
        &[1, rows as u32, (H + 2 * dim + view.capacity) as u32],
      )?;
      if inspect {
        snapshot(&graph, &label)?;
      }
      Ok(graph)
    };
    let attention = Pair {
      graph: load(1, narrow)?,
      width: M,
      wide: None,
      fixed: Some(load(M, wide)?),
    };
    let layer = Self::with_attention(attention, bank, index, dim, LONG, (narrow == 0, card), None)?;
    if read_f32(&dir.join("scale.f32"))? != layer.scale {
      return Err("Mismatched expert scales in long attention package".into());
    }
    if inspect {
      snapshot(&layer.attention.graph, "loaded")?;
    }
    Ok(layer)
  }
}

/// Replay one real input, including the first narrow append. Use the same
/// layer input for the C512 reference and the long-window candidate.
pub fn audit(
  deployment: &super::stages::Deployment<'_>,
  index: usize,
  input: &Path,
  output: &Path,
) -> Result<()> {
  if !matches!(index, 0 | 5) {
    return Err("Expected L0 or L5".into());
  }
  let features = read_words(input)?;
  if features.len() != (M + 1) * H || features.iter().any(|v| v & 0x7c00 == 0x7c00) {
    return Err("Expected 129 finite hidden rows".into());
  }
  let (owner, rope) = deployment.inputs(index)?;
  let mut layer = deployment.layer(index, owner, rope.width, true)?;
  std::fs::create_dir(output)?;
  let mut timings = Vec::with_capacity(4);
  for pass in ["first", "reset"] {
    let directory = output.join(pass);
    std::fs::create_dir(&directory)?;
    layer.reset(rope.width)?;
    let mut hidden = features.clone();
    for (pos, rows) in [(0, M), (M, 1)] {
      let capture = Capture::Audit(
        BlockTrace {
          directory: &directory,
          layer: index,
        },
        None,
      );
      layer.borrow = owner.core(rows) == 0;
      layer.step(
        &mut hidden[pos * H..(pos + rows) * H],
        &rope,
        pos,
        rows,
        Some(capture),
        None,
      )?;
      timings.push((pass, rows, layer.timings));
      if pass == "first" {
        snapshot(&layer.attention.graph, &format!("after-{rows}"))?;
      }
      println!(
        "pass={pass} rows={rows} irregular_rows={}",
        layer.irregular_rows
      );
    }
  }
  layer.ffn.close()?;
  layer.attention.close()?;
  // Keep timing output outside the measured calls. The last phase includes audit file IO.
  for (pass, rows, [select, input, attention, route, relay, ffn, output]) in timings {
    println!(
      "moe_window_pass={pass} layer={index} rows={rows} select_us={select} input_us={input} \
       attention_us={attention} route_us={route} relay_us={relay} ffn_us={ffn} \
       audit_output_us={output}"
    );
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn trimmed_narrow_commits_reproduce_all_physical_slots() -> Result<()> {
    for (dim, width) in [(256, M), (512, M), (256, 64), (512, 64)] {
      let view = View::new(LONG, dim, 1);
      for blocks in 1..=LONG / width {
        for append in [false, true] {
          let before_use = (blocks - usize::from(!append)) * width;
          let mut reference = vec![0; view.past()];
          let mut candidate = reference.clone();
          let mut skipped = 0;
          for end in (width..=before_use).step_by(width) {
            let data = (end - width + 1..=end)
              .map(|x| x as u16)
              .collect::<Vec<_>>();
            let kept = view.retained(end, before_use, &data, 1);
            skipped += width - kept.len();
            for (target, rows) in [(&mut reference, &data[..]), (&mut candidate, kept)] {
              if !rows.is_empty() {
                view.commit(end, rows, 1, |offset, values| {
                  let start = offset / 2;
                  target[start..start + values.len()].copy_from_slice(values);
                  Ok(())
                })?;
              }
            }
          }
          assert_eq!(reference, candidate);
          assert_eq!(skipped, before_use.saturating_sub(view.past()));
        }
      }
    }
    Ok(())
  }

  #[test]
  fn partial_wide_block_masks_padding_and_appends_only_real_keys() -> Result<()> {
    for dim in [256, 512] {
      let wide = View::new(LONG, dim, M);
      let narrow = View::new(LONG, dim, 1);
      for start in [0, M, WINDOW, LONG - M] {
        for valid in [1, 2, 31, M - 1] {
          let mut mask = vec![0; wide.capacity];
          for query in 0..valid {
            wide.mask(&mut mask, start, query);
            assert!(mask[wide.past()..=wide.past() + query]
              .iter()
              .all(|&v| v == 0));
            assert!(mask[wide.past() + query + 1..].iter().all(|&v| v != 0));
          }
          let end = start + valid;
          let mut history = vec![u16::MAX; narrow.past()];
          for position in 0..start {
            history[position % narrow.past()] = position as u16;
          }
          let tail = (start as u16..end as u16).collect::<Vec<_>>();
          narrow.commit(end, &tail, 1, |offset, values| {
            let index = offset / 2;
            history[index..index + values.len()].copy_from_slice(values);
            Ok(())
          })?;
          mask.resize(narrow.capacity, 0);
          narrow.mask(&mut mask, end, 0);
          let mut visible = history
            .into_iter()
            .zip(&mask)
            .filter_map(|(id, &v)| (v == 0).then_some(id))
            .collect::<Vec<_>>();
          visible.sort_unstable();
          assert!(visible
            .into_iter()
            .eq(end.saturating_sub(narrow.past()) as u16..end as u16));
        }
      }
    }
    Ok(())
  }

  // Model a simultaneous write to the warm M1 history and each wide consumer.
  // Check every visible absolute key, including the 1023/1024 transition,
  // rather than simply counting the number of unmasked slots.
  #[test]
  fn rolling_history_preserves_positions_and_causality() -> Result<()> {
    for (context, dim) in [(C, 256), (C, 512), (LONG, 256), (LONG, 512)] {
      for width in [M, 1, 64] {
        if width == 64 && context != LONG {
          continue;
        }
        let view = View::new(context, dim, width);
        let mut history = vec![u16::MAX; view.past()];
        let mut mask = vec![0; view.capacity];
        let mut start = 0;
        let mut last = 0;
        loop {
          if start + width > context {
            break;
          }
          if start > 0 {
            let block = (last as u16..start as u16).collect::<Vec<_>>();
            view.commit(start, &block, 1, |offset, values| {
              let i = offset / 2;
              history[i..i + values.len()].copy_from_slice(values);
              Ok(())
            })?;
          }
          for q in 0..width {
            view.mask(&mut mask, start, q);
            let mut keys = history
              .iter()
              .copied()
              .chain((start..start + width).map(|v| v as u16))
              .zip(&mask)
              .filter_map(|(id, v)| (*v == 0).then_some(id))
              .collect::<Vec<_>>();
            keys.sort_unstable();
            let low = if dim == 256 {
              (start + q + 1).saturating_sub(WINDOW)
            } else {
              0
            };
            assert!(keys.iter().copied().eq((low..=start + q).map(|v| v as u16)));
          }
          last = start;
          start += if width == 1 && start + M < context && start < 1024 {
            M
          } else {
            width
          };
        }
      }
    }
    Ok(())
  }
}
