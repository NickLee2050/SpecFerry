//! Validate split weights and supply external rotary and per-layer tensors.
use super::*;
use crate::sdk::*;
use std::ffi::c_void;
use std::io::Read;
use std::sync::Mutex;

const LAYER_BYTES: usize = 42 * 256 * 2;
const VECTOR_BYTES: usize = 2560 * 2;
const GEMMA_PORTS: [&[u8]; 6] = [
  b"rope_cos_cache_0",
  b"rope_sin_cache_0",
  b"rope_cos_cache_1",
  b"rope_sin_cache_1",
  b"per_layer_inputs",
  b"source_vector",
];

pub(super) const ROTARY_PORTS: [&[u8]; 2] = [b"rope_cos_cache", b"rope_sin_cache"];

pub(super) struct Manifest {
  family: &'static str,
  pub(super) capacity: usize,
  sizes: Vec<(u64, u64)>,
}

impl Manifest {
  fn parse(text: &str) -> Result<Self> {
    let mut rows = text.lines();
    let (family, capacity, count) = match rows.next() {
      Some("specferry-gemma4-12b-c1024-w4a16-m128-session-v1") => ("gemma4-12b", 1024, 2),
      Some("specferry-gemma4-12b-c2048-w4a16-m128-session-v1") => ("gemma4-12b", 2048, 2),
      Some(
        "specferry-gemma4-12b-c2048-w4a16-3seg-m128-session-v1"
        | "specferry-gemma4-12b-c2048-w6a16-m128-session-v1"
        | "specferry-gemma4-12b-c2048-w8a16-3seg-m128-session-v1",
      ) => ("gemma4-12b", 2048, 3),
      Some("specferry-gemma4-14b-c2048-w6a16-m128-session-v1") => ("gemma4-14b", 2048, 4),
      Some("specferry-gemma4-e4b-c2048-2seg-m128-session-v1") => ("gemma4-e4b", 2048, 2),
      Some("specferry-gemma4-e4b-c2048-m128-session-v1") => ("gemma4-e4b", 2048, 1),
      Some("specferry-qwen35-9b-c2048-m128-session-v1") => ("qwen35-9b", 2048, 2),
      _ => return Err("Invalid local Session manifest header".into()),
    };
    let mut sizes = vec![(0u64, 0u64); count];
    for (i, pair) in sizes.iter_mut().enumerate() {
      let row = rows.next().ok_or("Missing segment sizes")?;
      let value = row
        .strip_prefix(&format!("seg{i}\t"))
        .ok_or("Unordered segments")?;
      let (model, weights) = value.split_once('\t').ok_or("Missing weight size")?;
      *pair = (model.parse()?, weights.parse()?);
      if !(1..1 << 30).contains(&pair.0) || !(1..5 << 30).contains(&pair.1) {
        return Err("Invalid Session model or weight size".into());
      }
    }
    if rows.next().is_some() {
      return Err("Unexpected manifest data".into());
    }
    Ok(Self {
      family,
      capacity,
      sizes,
    })
  }
}

impl Manifest {
  pub(super) fn segments(&self) -> usize {
    self.sizes.len()
  }

  pub(super) fn open(root: &Path, family: &str) -> Result<Self> {
    if fs::metadata(root.join(".deployment"))?.len() == 0 {
      return Err("Missing deployment record".into());
    }
    let parsed = Self::parse(&fs::read_to_string(root.join("session.tsv"))?)?;
    if parsed.family != family {
      return Err("Unexpected Session model family".into());
    }
    Ok(parsed)
  }

  pub(super) fn package<'a>(
    &self,
    root: &Path,
    device: &'a OsStr,
    i: usize,
  ) -> Result<Package<'a>> {
    let dir = root.join(format!("seg{i}"));
    let &(len, total) = self.sizes.get(i).ok_or("Missing Session segment")?;
    let model = dir.join("model.rknn");
    let mut file = File::open(&model)?;
    let mut header = [0; 4];
    file.read_exact(&mut header)?;
    if &header != b"RKNX" || file.metadata()?.len() != len {
      return Err("Invalid Session model".into());
    }

    let chunk = 512 << 20;
    let mut parts = Vec::new();
    for n in 0..total.div_ceil(chunk) {
      let part = dir.join(format!("weights-{n}"));
      if fs::metadata(&part)?.len() != (total - n * chunk).min(chunk) {
        return Err("Wrong Session weight part size".into());
      }
      parts.push(part);
    }
    let external = match self.family {
      "qwen35-9b" => Tables::read(&dir, self.capacity, &ROTARY_PORTS, &[64, 64], None)?,
      "gemma4-e4b" => {
        let mut tables = Tables::gemma(&dir, root, self.capacity, true)?;
        if i == 1 {
          tables.names = &GEMMA_PORTS;
          tables.source = Some(Source {
            embedding: Embedding::open(
              &root.join("gemma-4-e4b-it.embed.bin"),
              262144,
              VECTOR_BYTES,
            )?,
            rows: Mutex::default(),
          });
        }
        tables
      }
      "gemma4-12b" | "gemma4-14b" => Tables::gemma(&dir, root, self.capacity, false)?,
      _ => return Err("Unsupported Session family".into()),
    };
    Ok(Package {
      device,
      model,
      weights: Weights::Stream(parts, total),
      external: Some(external),
    })
  }
}

// A second E4B stage takes hidden states, but its per-layer projection still
// depends on the original input embedding and per-token table for this block.
#[derive(Default)]
struct TokenBlock {
  offset: usize,
  ids: Vec<i32>,
  hidden: Vec<u16>,
  used: usize,
}

impl TokenBlock {
  fn set(&mut self, offset: usize, tokens: &[u32]) {
    self.offset = offset;
    self.hidden.clear();
    self.used = 0;
    self.ids.clear();
    self.ids.extend(tokens.iter().map(|&v| v as i32));
  }

  fn next_hidden(&mut self, tokens: &[i32]) -> Option<&[u16]> {
    let start = self.used;
    let end = start.checked_add(tokens.len())?;
    if tokens.is_empty() || self.ids.get(start..end)? != tokens {
      return None;
    }
    let width = VECTOR_BYTES / 2;
    let data = self.hidden.get(start * width..end * width)?;
    self.used = end;
    Some(data)
  }

  fn rows(&self, pos: usize, count: usize) -> Option<&[i32]> {
    let start = pos.checked_sub(self.offset)?;
    self.ids.get(start..start.checked_add(count)?)
  }
}

struct Source {
  embedding: Embedding,
  rows: Mutex<TokenBlock>,
}

pub(super) struct Tables {
  capacity: usize,
  names: &'static [&'static [u8]],
  rotary: Vec<Vec<u8>>,
  layers: Option<Embedding>,
  source: Option<Source>,
}

impl Tables {
  pub(super) fn gemma(dir: &Path, root: &Path, capacity: usize, per_layer: bool) -> Result<Self> {
    let layers = if per_layer {
      Some(Embedding::open(
        &root.join("gemma-4-e4b-it_per_layer_inputs.embed.bin"),
        262144,
        LAYER_BYTES,
      )?)
    } else {
      None
    };
    let names = if per_layer {
      &GEMMA_PORTS[..5]
    } else {
      &GEMMA_PORTS[..4]
    };
    Self::read(dir, capacity, names, &[256, 256, 512, 512], layers)
  }

  pub(super) fn read(
    dir: &Path,
    capacity: usize,
    names: &'static [&'static [u8]],
    widths: &[usize],
    layers: Option<Embedding>,
  ) -> Result<Self> {
    let mut rotary = Vec::new();
    for (name, width) in names.iter().zip(widths) {
      let mut file = File::open(dir.join(format!("{}.f16", std::str::from_utf8(name)?)))?;
      let bytes = capacity * width * 2;
      if file.metadata()?.len() != bytes as u64 {
        return Err("Invalid rotary table".into());
      }
      let mut table = vec![0; bytes];
      file.read_exact(&mut table)?;
      rotary.push(table);
    }
    Ok(Self {
      capacity,
      names,
      rotary,
      layers,
      source: None,
    })
  }

  // E4B needs original IDs for its per-layer inputs. RKNN3 rejects EMBED
  // with that callback, so TOKEN mode must return the preceding stage's
  // hidden rows instead of looking up input embeddings a second time.
  pub fn register_source(&self, callbacks: &mut RKLLMCallback) {
    if let Some(source) = &self.source {
      callbacks.embed_callback = Some(handoff);
      callbacks.embed_userdata = std::ptr::from_ref(&source.rows).cast_mut().cast();
    }
  }

  pub fn bind_hidden(&self, pos: usize, tokens: &[u32], hidden: &[u16]) -> Result<bool> {
    let Some(source) = &self.source else {
      return Ok(false);
    };
    if tokens.is_empty()
      || pos
        .checked_add(tokens.len())
        .is_none_or(|end| end > self.capacity)
      || hidden.len() != tokens.len() * (VECTOR_BYTES / 2)
      || tokens.iter().any(|&id| id >= 262144)
    {
      return Err("Invalid E4B intermediate rows".into());
    }
    let mut block = source.rows.lock().map_err(|_| "Source token lock failed")?;
    block.set(pos, tokens);
    block.hidden.extend_from_slice(hidden);
    Ok(true)
  }

  pub fn check_hidden(&self) -> Result<()> {
    if let Some(source) = &self.source {
      let block = source.rows.lock().map_err(|_| "Source token lock failed")?;
      if block.used != block.ids.len() {
        return Err("Incomplete E4B embedding callback".into());
      }
    }
    Ok(())
  }

  pub fn ports(&self, stage: &Stage) -> Result<Vec<i32>> {
    let mut ports = rknn3_input_output_num::default();
    stage.query(RKNN3_QUERY_IN_OUT_NUM, &mut ports)?;
    let mut indices = Vec::new();
    let mut found = vec![false; self.names.len()];
    for index in 0..ports.n_input {
      let mut attr = rknn3_tensor_attr {
        index,
        ..Default::default()
      };
      stage.query(RKNN3_QUERY_INPUT_ATTR, &mut attr)?;
      let name = tensor_name(&attr)?;
      if let Some(i) = self.names.iter().position(|&port| port == name) {
        if found[i] || attr.dtype != RKNN3_TENSOR_FLOAT16 {
          return Err("Invalid external Session input".into());
        }
        found[i] = true;
        indices.push(index as i32);
      }
    }
    let mut output = rknn3_tensor_attr::default();
    stage.query(RKNN3_QUERY_OUTPUT_ATTR, &mut output)?;
    if ports.n_output != 1 || tensor_name(&output)? != b"output" || found.iter().any(|seen| !seen) {
      return Err("Unexpected Session ports".into());
    }
    Ok(indices)
  }

  unsafe fn fill(&self, tensor: &rknn3_tensor, request: &LLMInputCallbackParam) -> bool {
    let (Some(attr), Some(mem)) = (tensor.attr.as_ref(), tensor.mem.as_ref()) else {
      return false;
    };
    if mem.virt_addr.is_null()
      || attr.dtype != RKNN3_TENSOR_FLOAT16
      || request.num_tokens <= 0
      || request.pos < 0
    {
      return false;
    }
    let pos = request.pos as usize;
    let rows = request.num_tokens as usize;
    if pos + rows > self.capacity {
      return false;
    }
    let shape = &attr.shape;
    let Ok(name) = tensor_name(attr) else {
      return false;
    };
    let Some(index) = self.names.iter().position(|&port| port == name) else {
      return false;
    };
    if index >= self.rotary.len() {
      let (table, stride, per_layer) = match name {
        b"per_layer_inputs" if attr.n_dims == 4 && shape[2..4] == [42, 256] => {
          (self.layers.as_ref(), LAYER_BYTES, true)
        }
        b"source_vector" if attr.n_dims == 3 && shape[2] == 2560 => (
          self.source.as_ref().map(|s| &s.embedding),
          VECTOR_BYTES,
          false,
        ),
        _ => return false,
      };
      let bytes = (rows * stride) as u64;
      let Some(table) = table else {
        return false;
      };
      if shape[0] != 1 || shape[1] < rows as u32 || mem.size < bytes {
        return false;
      }
      if let Some(source) = &self.source {
        let Ok(block) = source.rows.lock() else {
          return false;
        };
        let Some(ids) = block.rows(pos, rows) else {
          return false;
        };
        return table.fill(ids.as_ptr(), rows as u64, mem.virt_addr, bytes, per_layer);
      }
      return table.fill(request.tokens, rows as u64, mem.virt_addr, bytes, per_layer);
    }
    // NC1HWC2 places the time axis within each group of 16 channels.
    let table = &self.rotary[index];
    let channels = table.len() / (self.capacity * 32);
    let width = shape[3] as usize;
    if attr.n_dims != 5
      || shape[..3] != [1, channels as u32, 1]
      || shape[4] != 16
      || width < rows
      || pos + width > self.capacity
      || mem.size < (channels * width * 32) as u64
    {
      return false;
    }
    for c in 0..channels {
      std::ptr::copy_nonoverlapping(
        table.as_ptr().add((c * self.capacity + pos) * 32),
        mem.virt_addr.cast::<u8>().add(c * width * 32),
        width * 32,
      );
    }
    true
  }
}

unsafe extern "C" fn handoff(
  user: *mut c_void,
  ids: *mut i32,
  count: u64,
  dst: *mut c_void,
  bytes: u64,
) -> i32 {
  if user.is_null()
    || ids.is_null()
    || dst.is_null()
    || count == 0
    || count > super::engine::BUCKET as u64
    || bytes != count * VECTOR_BYTES as u64
  {
    return -1;
  }
  let Ok(mut block) = (&*user.cast::<Mutex<TokenBlock>>()).lock() else {
    return -1;
  };
  let Some(rows) = block.next_hidden(std::slice::from_raw_parts(ids, count as usize)) else {
    return -1;
  };
  std::ptr::copy_nonoverlapping(rows.as_ptr().cast::<u8>(), dst.cast(), bytes as usize);
  0
}

pub(super) unsafe extern "C" fn supply(
  user: *mut c_void,
  tensors: *mut rknn3_tensor,
  count: u32,
  request: LLMInputCallbackParam,
) -> i32 {
  if user.is_null() || tensors.is_null() || count == 0 || count as usize > GEMMA_PORTS.len() {
    return -1;
  }
  let tables = &*user.cast::<Tables>();
  if count as usize > tables.names.len() {
    return -1;
  }
  for i in 0..count {
    if !tables.fill(&*tensors.add(i as usize), &request) {
      return -1;
    }
  }
  0
}

#[test]
fn repeated_tokens_copy_distinct_hidden_rows_in_order() {
  let mut b = TokenBlock::default();
  b.set(0, &[12, 12, 4]);
  b.hidden.extend(
    [1, 2, 3]
      .into_iter()
      .flat_map(|v| std::iter::repeat_n(v, VECTOR_BYTES / 2)),
  );
  assert!(b.next_hidden(&[12, 4]).is_none());
  assert_eq!(b.next_hidden(&[12]).unwrap()[0], 1);
  let next = b.next_hidden(&[12, 4]).unwrap();
  assert_eq!(next[0], 2);
  assert_eq!(next[VECTOR_BYTES / 2], 3);
  assert!(b.next_hidden(&[4]).is_none());
  b.set(3, &[4]);
  assert!(b.next_hidden(&[4]).is_none());
  assert_eq!(b.used, 0);
}

#[test]
fn original_rows_follow_chunks_and_reset() {
  let mut block = TokenBlock::default();
  assert!(block.rows(0, 1).is_none());
  block.set(128, &[7, 13, 19]);
  assert_eq!(block.rows(129, 2), Some(&[13, 19][..]));
  assert!(block.rows(127, 1).is_none());
  assert!(block.rows(129, 3).is_none());
  block.set(131, &[11]);
  assert!(block.rows(128, 1).is_none());
  assert_eq!(block.rows(131, 1), Some(&[11][..]));
  block.set(0, &[2]);
  assert!(block.rows(131, 1).is_none());
  assert_eq!(block.rows(0, 1), Some(&[2][..]));
}

#[cfg(test)]
#[test]
fn local_segments_are_ordered_and_bounded() {
  let text = "specferry-gemma4-12b-c2048-w4a16-m128-session-v1\nseg0\t10\t20\nseg1\t30\t40\n";
  assert_eq!(Manifest::parse(text).unwrap().sizes[1], (30, 40));
  let split = text.replace("12b-c2048-w4a16", "e4b-c2048-2seg");
  assert_eq!(Manifest::parse(&split).unwrap().segments(), 2);
  assert!(Manifest::parse(&split.replace("2seg-", "")).is_err());
  let three = text.replace("w4a16", "w6a16");
  assert!(Manifest::parse(&three).is_err());
  let three = format!("{three}seg2\t50\t60\n");
  for variant in ["w4a16-3seg", "w6a16", "w8a16-3seg"] {
    assert_eq!(
      Manifest::parse(&three.replace("w6a16", variant))
        .unwrap()
        .segments(),
      3
    );
  }
  assert!(Manifest::parse(&three.replace("w6a16", "w4a16")).is_err());
  assert!(Manifest::parse(&text.replace("seg1", "seg0")).is_err());
  assert!(Manifest::parse(&text.replace("40", "5368709120")).is_err());
}
