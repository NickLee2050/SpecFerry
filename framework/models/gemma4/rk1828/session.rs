use super::*;
use crate::sdk::*;
use std::ffi::{c_void, OsString};
use std::io::Read;

pub const USAGE: &str = concat!(
  "Usage: specferry_rk1828_gemma_session DEVICE E4B_DIRECTORY PROMPT_IDS MAX_NEW\n",
  "       specferry_rk1828_gemma_session [--local-12b] FIRST SECOND DIRECTORY PROMPT_IDS MAX_NEW\n",
  "Append --progress FILE to save provisional requests in a new file."
);
const VOCAB: u32 = 262144;
const LAYER_BYTES: usize = 42 * 256 * 2;
const PORTS: [&[u8]; 5] = [
  b"rope_cos_cache_0",
  b"rope_sin_cache_0",
  b"rope_cos_cache_1",
  b"rope_sin_cache_1",
  b"per_layer_inputs",
];

struct Manifest {
  capacity: usize,
  sizes: [(u64, u64); 2],
}

impl Manifest {
  fn parse(text: &str) -> Result<Self> {
    let mut rows = text.lines();
    let capacity = match rows.next() {
      Some("specferry-gemma4-12b-c1024-w4a16-m128-session-v1") => 1024,
      Some("specferry-gemma4-12b-c2048-w4a16-m128-session-v1") => 2048,
      _ => return Err("Invalid local Session manifest header".into()),
    };
    let mut sizes = [(0u64, 0u64); 2];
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
    Ok(Self { capacity, sizes })
  }
}

fn package<'a>(
  root: &Path,
  device: &'a OsStr,
  capacity: usize,
  index: Option<usize>,
  manifest: Option<&Manifest>,
) -> Result<Package<'a>> {
  let dir = index.map_or_else(|| root.to_owned(), |i| root.join(format!("seg{i}")));
  let (model, count, total) = if let Some(i) = index {
    if let Some(manifest) = manifest {
      let (len, total) = manifest.sizes[i];
      let model = dir.join("model.rknn");
      let mut file = File::open(&model)?;
      let mut header = [0; 4];
      file.read_exact(&mut header)?;
      if &header != b"RKNX" || file.metadata()?.len() != len {
        return Err("Invalid Session model".into());
      }
      (model, total.div_ceil(512 << 20), total)
    } else {
      let models = ["gemma-4-12b-it-40960_seg0.rknn", "gemma-4-12b-it_seg1.rknn"];
      (root.join(models[i]), 7, [3547235328, 3617473024][i])
    }
  } else {
    (root.join("llm_gemma-4-e4b-it-16384.rknn"), 6, 3000512512)
  };
  let mut parts = Vec::new();
  for i in 0..count {
    let part = dir.join(format!("weights-{i}"));
    if manifest.is_some() && fs::metadata(&part)?.len() != (total - i * (512 << 20)).min(512 << 20)
    {
      return Err("Wrong local Session weight part size".into());
    }
    parts.push(part);
  }
  let layers = if index.is_none() {
    Some(Embedding::open(
      &dir.join("gemma-4-e4b-it_per_layer_inputs.embed.bin"),
      VOCAB,
      LAYER_BYTES,
    )?)
  } else {
    None
  };
  let mut rotary = Vec::new();
  for (i, name) in PORTS[..4].iter().enumerate() {
    let file = dir.join(format!("{}.f16", std::str::from_utf8(name)?));
    let mut file = File::open(file)?;
    let bytes = capacity * if i < 2 { 512 } else { 1024 };
    if file.metadata()?.len() != bytes as u64 {
      return Err("Invalid Gemma rotary table".into());
    }
    let mut table = vec![0; bytes];
    file.read_exact(&mut table)?;
    rotary.push(table);
  }
  Ok(Package {
    device,
    model,
    weights: Weights::Stream(parts, total),
    external: Some(Tables {
      capacity,
      rotary,
      layers,
    }),
  })
}

pub fn run(args: &[OsString]) -> Result<()> {
  let start = Instant::now();
  let (args, progress) = match args {
    [rest @ .., flag, path] if flag == "--progress" => (rest, Some(path.as_os_str())),
    _ => (args, None),
  };
  let local = args.first().is_some_and(|s| s == "--local-12b");
  let [devices @ .., root, ids, limit] = &args[local as usize..] else {
    return Err(USAGE.into());
  };
  let segmented = devices.len() == 2;
  if !segmented && (local || devices.len() != 1) {
    return Err(USAGE.into());
  }
  let root = Path::new(root);
  let manifest = if local {
    if fs::metadata(root.join(".deployment"))?.len() == 0 {
      return Err("Missing deployment record".into());
    }
    Some(Manifest::parse(&fs::read_to_string(
      root.join("session.tsv"),
    )?)?)
  } else {
    None
  };
  let capacity = manifest
    .as_ref()
    .map_or(if segmented { 40960 } else { 16384 }, |m| m.capacity);
  let (width, name) = if segmented {
    (3840, "gemma-4-12b-it.embed.bin")
  } else {
    (2560, "gemma-4-e4b-it.embed.bin")
  };
  let spec = Model {
    vocabulary: VOCAB,
    width,
    capacity,
    linefeed: 107,
    stops: &[1, 106, 50],
    embedding: root.join(name),
  };
  let packages = devices
    .iter()
    .enumerate()
    .map(|(i, device)| {
      package(
        root,
        device,
        capacity,
        segmented.then_some(i),
        manifest.as_ref(),
      )
    })
    .collect::<Result<Vec<_>>>()?;
  spec.run(
    &packages,
    &mut spec.requests(ids)?,
    positive(limit)?,
    1,
    Some((progress, start)),
  )
}

pub(super) struct Tables {
  capacity: usize,
  rotary: Vec<Vec<u8>>,
  layers: Option<Embedding>,
}

fn name(attr: &rknn3_tensor_attr) -> &[u8] {
  let bytes = unsafe { std::slice::from_raw_parts(attr.name.as_ptr().cast(), attr.name.len()) };
  bytes.split(|&b| b == 0).next().unwrap_or_default()
}

impl Tables {
  pub fn ports(&self, stage: &Stage) -> Result<Vec<i32>> {
    let mut ports = rknn3_input_output_num::default();
    stage.query(RKNN3_QUERY_IN_OUT_NUM, &mut ports)?;
    let mut indices = Vec::new();
    let mut found = [false; 5];
    for index in 0..ports.n_input {
      let mut attr = rknn3_tensor_attr {
        index,
        ..Default::default()
      };
      stage.query(RKNN3_QUERY_INPUT_ATTR, &mut attr)?;
      if let Some(i) = PORTS.iter().position(|&port| port == name(&attr)) {
        if found[i] || attr.dtype != RKNN3_TENSOR_FLOAT16 {
          return Err("Invalid Gemma input".into());
        }
        found[i] = true;
        indices.push(index as i32);
      }
    }
    let mut output = rknn3_tensor_attr::default();
    stage.query(RKNN3_QUERY_OUTPUT_ATTR, &mut output)?;
    if ports.n_output != 1
      || name(&output) != b"output"
      || found[..4] != [true; 4]
      || found[4] != self.layers.is_some()
    {
      return Err("Unexpected Gemma Session ports".into());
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
    let Some(index) = PORTS.iter().position(|&port| port == name(attr)) else {
      return false;
    };
    if index == 4 {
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
