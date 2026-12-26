//! Validate split weights and supply external rotary and per-layer tensors.
use super::*;
use crate::sdk::*;
use std::ffi::c_void;
use std::io::Read;

const LAYER_BYTES: usize = 42 * 256 * 2;
const GEMMA_PORTS: [&[u8]; 5] = [
  b"rope_cos_cache_0",
  b"rope_sin_cache_0",
  b"rope_cos_cache_1",
  b"rope_sin_cache_1",
  b"per_layer_inputs",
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
      Some("specferry-gemma4-14b-c2048-w6a16-m128-session-v1") => ("gemma4-14b", 2048, 4),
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
      "gemma4-e4b" => Tables::gemma(&dir, root, self.capacity, true)?,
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

pub(super) struct Tables {
  capacity: usize,
  names: &'static [&'static [u8]],
  rotary: Vec<Vec<u8>>,
  layers: Option<Embedding>,
}

pub(super) fn name(attr: &rknn3_tensor_attr) -> &[u8] {
  let bytes = unsafe { std::slice::from_raw_parts(attr.name.as_ptr().cast(), attr.name.len()) };
  bytes.split(|&b| b == 0).next().unwrap_or_default()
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
      &GEMMA_PORTS[..]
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
    })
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
      if let Some(i) = self.names.iter().position(|&port| port == name(&attr)) {
        if found[i] || attr.dtype != RKNN3_TENSOR_FLOAT16 {
          return Err("Invalid external Session input".into());
        }
        found[i] = true;
        indices.push(index as i32);
      }
    }
    let mut output = rknn3_tensor_attr::default();
    stage.query(RKNN3_QUERY_OUTPUT_ATTR, &mut output)?;
    if ports.n_output != 1 || name(&output) != b"output" || found.iter().any(|seen| !seen) {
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
    let Some(index) = self.names.iter().position(|&port| port == name(attr)) else {
      return false;
    };
    if index == self.rotary.len() {
      let Some(layers) = &self.layers else {
        return false;
      };
      let bytes = (rows * LAYER_BYTES) as u64;
      return attr.n_dims == 4
        && shape[0] == 1
        && shape[1] >= rows as u32
        && shape[2..4] == [42, 256]
        && mem.size >= bytes
        && layers.fill(request.tokens, rows as u64, mem.virt_addr, bytes, true);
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

pub(super) unsafe extern "C" fn supply(
  user: *mut c_void,
  tensors: *mut rknn3_tensor,
  count: u32,
  request: LLMInputCallbackParam,
) -> i32 {
  if user.is_null() || tensors.is_null() || count == 0 || count > 5 {
    return -1;
  }
  let tables = &*user.cast::<Tables>();
  for i in 0..count {
    if !tables.fill(&*tensors.add(i as usize), &request) {
      return -1;
    }
  }
  0
}

#[test]
fn local_segments_are_ordered_and_bounded() {
  let text = "specferry-gemma4-12b-c2048-w4a16-m128-session-v1\nseg0\t10\t20\nseg1\t30\t40\n";
  assert_eq!(Manifest::parse(text).unwrap().sizes[1], (30, 40));
  assert!(Manifest::parse(&text.replace("seg1", "seg0")).is_err());
  assert!(Manifest::parse(&text.replace("40", "5368709120")).is_err());
}
