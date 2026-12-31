//! Fixed Qwen3.5-0.8B SoC ABI. The UINT8 NBGs expose floating-point ports.
//! In the hybrid graph only the projection, products and output are imported.
//! The convolution and recurrent state tensors are shared with single-step decoding.
use super::{Implementation, Metadata};
use crate::artifacts::{Dtype, Entry, Manifest};
use crate::Result;
use std::{fs::File, io::Read, path::Path};
use Dtype::{F16, F32};

// The SDK reserves uncompressed source bytes for each imported node, even when
// all layers read the same weight-free products binary.
pub const PROJECTION_BYTES: usize = 16_846_856;
pub const OUTPUT_BYTES: usize = 4_194_820;
pub const PRODUCTS_BYTES: usize = 528_384;
pub const CONSTANT_BYTES: usize = PROJECTION_BYTES + OUTPUT_BYTES + PRODUCTS_BYTES;
pub const PRODUCTS_FILE: &str = "products.nb";
pub const COEFF_BYTES: usize = 6160 * 4 * 4;

pub fn output_file(layer: usize) -> String {
  format!("out{layer:02}.nb")
}

pub fn coeff_file(layer: usize) -> String {
  format!("taps{layer:02}.bin")
}

pub type Slot = (Dtype, &'static [usize]);
const GATE: Slot = (F16, &[16, 32]);
const HISTORY: Slot = (F16, &[4, 6144]);
const STATE: Slot = (F32, &[128, 128, 16]);
const RATE: Slot = (F32, &[16, 32]);
const ROWS: Slot = (F32, &[128, 512]);
const HIDDEN: Slot = (F16, &[1024, 32]);

// The slot numbers are local to a layer, independent of SDK tensor IDs.
pub const SLOTS: [Slot; 17] = [
  GATE,
  GATE,
  (F16, &[6144, 32]),
  HISTORY,
  (F32, &[4, 6160]),
  STATE,
  (F32, &[128, 32, 16]),
  STATE,
  HISTORY,
  RATE,
  RATE,
  ROWS,
  ROWS,
  ROWS,
  HIDDEN,
  (F16, &[2048, 32]),
  HIDDEN,
];
pub const PROJECTION: &[usize] = &[14, 0, 1, 2, 15];
pub const FRONT: &[usize] = &[0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 13];
pub const PRODUCTS: &[usize] = &[9, 10, 11, 12, 13, 5, 6, 7];
pub const OUTPUT: &[usize] = &[15, 6, 16];
pub const BORROWED: [usize; 6] = [14, 5, 3, 16, 7, 8];

pub fn temporary_bytes() -> usize {
  SLOTS
    .iter()
    .enumerate()
    .filter(|(i, _)| !BORROWED.contains(i))
    .map(|(_, (ty, dims))| dims.iter().product::<usize>() * if *ty == F32 { 4 } else { 2 })
    .sum()
}

// VPMN 1.17 has a 512-byte header and 116-byte public descriptors in SDK order.
// Check output names too for the fixed recipe: equal shapes cannot distinguish K/V or a/b.
fn descriptors(
  path: &Path,
  inputs: usize,
  ports: &[(Dtype, &[usize])],
  output_ids: &[u32],
) -> Result<()> {
  let mut file = File::open(path)?;
  let mut header = [0; 512];
  file.read_exact(&mut header)?;
  let word = |bytes: &[u8], i: usize| {
    u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()) as usize
  };
  if &header[..8] != b"VPMN\x11\x00\x01\x00"
    || word(&header, 21) != inputs
    || word(&header, 22) != ports.len() - inputs
  {
    return Err(format!("invalid Qwen NBG header or arity: {}", path.display()).into());
  }
  for (index, &(ty, dims)) in ports.iter().enumerate() {
    let mut raw = [0; 116];
    file.read_exact(&mut raw)?;
    let name = raw[52..].split(|&b| b == 0).next().unwrap();
    let label = if index < inputs {
      Some(format!("input[{index}]"))
    } else {
      output_ids
        .get(index - inputs)
        .map(|id| format!("uid_{id}_out_0"))
    };
    if !matches!(dims.len(), 2 | 3)
      || word(&raw, 0) != dims.len()
      || dims
        .iter()
        .enumerate()
        .any(|(i, &d)| word(&raw, i + 1) != d)
      || !matches!((ty, word(&raw, 7)), (F32, 0) | (F16, 1))
      || word(&raw, 8) != 0
      || (!output_ids.is_empty() && label.is_none_or(|s| s.as_bytes() != name))
    {
      return Err(format!("invalid Qwen NBG port {index}: {}", path.display()).into());
    }
  }
  Ok(())
}

fn check_node(path: &Path, slots: &[usize], outputs: &[u32]) -> Result<()> {
  let ports: Vec<_> = slots.iter().map(|&i| SLOTS[i]).collect();
  descriptors(path, slots.len() - outputs.len(), &ports, outputs)
}

pub fn check_binary(graph: &Entry<Metadata>, path: &Path) -> Result<()> {
  let ids: &[u32] = match graph.metadata.implementation {
    Implementation::Packed { .. } => return check_node(path, PROJECTION, &[7, 6, 5, 4]),
    Implementation::Uint8 => match graph.role.as_str() {
      // The unrolled M16 exporter assigns a different UID to the final state.
      "delta" if graph.metadata.batch_tokens == 16 => &[5, 8, 3],
      "delta" => &[5, 7, 3],
      "attention" => &[5, 4, 3],
      "ffn" => &[1],
      _ => return Err("invalid UINT8 graph role".into()),
    },
    Implementation::Compiled => &[],
  };
  let ports: Vec<_> = graph
    .inputs
    .iter()
    .chain(&graph.outputs)
    .map(|p| (p.dtype, p.shape.as_slice()))
    .collect();
  descriptors(path, graph.inputs.len(), &ports, ids)
}

/// Attachments are flat, have canonical names and cannot redirect reads outside the package.
pub fn attachments(m: &Manifest<Metadata>, root: &Path) -> Result<Vec<(String, usize)>> {
  let mut files = Vec::new();
  for g in &m.graphs {
    let Implementation::Packed { output_bytes } = g.metadata.implementation else {
      continue;
    };
    let layer = g.layer.ok_or("missing packed DeltaNet layer")?;
    if files.is_empty() {
      files.push((PRODUCTS_FILE.to_owned(), PRODUCTS_BYTES));
    }
    files.push((output_file(layer), output_bytes));
    files.push((coeff_file(layer), COEFF_BYTES));
  }
  for (name, size) in &files {
    let path = root.join(name);
    let file = path.symlink_metadata()?;
    if !file.is_file() || file.len() != *size as u64 {
      return Err(format!("invalid packed DeltaNet attachment: {name}").into());
    }
    if name == PRODUCTS_FILE {
      check_node(&path, PRODUCTS, &[3, 4])?;
    } else if name.ends_with(".nb") {
      check_node(&path, OUTPUT, &[1])?;
    }
  }
  Ok(files)
}
