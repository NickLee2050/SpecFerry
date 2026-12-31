use super::*;
use crate::artifacts::check_ports;

const LAYERS: usize = 24;
const ORDINARY_FFN: usize = 4;

fn port(name: impl Into<String>, dtype: Dtype, shape: impl Into<Vec<usize>>) -> Port {
  Port {
    name: name.into(),
    dtype,
    shape: shape.into(),
  }
}

/// Semantic order. NBG node order is recorded separately by the exporter.
pub fn expected_ports(
  role: &str,
  capacity: usize,
  cache: Dtype,
  current: bool,
) -> Result<(Vec<Port>, Vec<Port>)> {
  use Dtype::{F16, F32, I32};
  if !matches!(cache, F16 | F32)
    || (current && role != "fullgraph")
    || (role == "fullgraph" && cache == F16 && !current)
    || (role == "decoder" && cache != F32)
  {
    return Err("Invalid OPT KV precision or current-slot contract".into());
  }
  let block = if role.starts_with("prefill-") { 16 } else { 1 };
  let hidden = port("hidden", F16, [1024, block]);
  let output = port("hidden_out", F16, [1024, block]);
  let logits = port("logits", F16, [50272, 1]);
  let cache_shape = [64, capacity, 16];
  let indices = port("kv_indices", I32, [2, 16]);
  let mask = port("attention_mask", F32, [capacity, block]);
  Ok(match role {
    "fullgraph" => {
      let mut inputs = vec![
        port("token", I32, [1, 1]),
        port("position", I32, [1, 1]),
        indices,
        mask,
      ];
      let mut outputs = vec![logits, port("selected", I32, [1])];
      let (layout, slots) = if current {
        ("current", 1)
      } else {
        ("present", capacity)
      };
      for layer in 0..LAYERS {
        for part in ["key", "value"] {
          inputs.push(port(
            format!("layer{layer}.past_{part}"),
            cache,
            cache_shape,
          ));
          outputs.push(port(
            format!("layer{layer}.{layout}_{part}"),
            cache,
            [64, slots, 16],
          ));
        }
      }
      (inputs, outputs)
    }
    "decoder" | "prefill-decoder" | "prefill-attention" => {
      let control = if block == 16 {
        port("block_index", I32, [1])
      } else {
        indices
      };
      let output = if role == "prefill-attention" {
        port("attention_norm_output", F16, [1024, 16])
      } else {
        output
      };
      (
        vec![
          hidden,
          port("past_key", cache, cache_shape),
          port("past_value", cache, cache_shape),
          control,
          mask,
        ],
        vec![
          output,
          port("present_key", cache, cache_shape),
          port("present_value", cache, cache_shape),
        ],
      )
    }
    "ffn-finish" | "prefill-ffn" => (vec![hidden], vec![output]),
    "head" => (vec![hidden], vec![logits]),
    "qkv" => (
      vec![hidden],
      ["query", "key", "value"]
        .map(|s| port(s, F16, [1024, 1]))
        .to_vec(),
    ),
    "out" => (
      vec![port("attended", F16, [1024, 1])],
      vec![port("mixer", F16, [1024, 1])],
    ),
    _ => return Err(format!("Unknown OPT graph role {role}").into()),
  })
}

/// Names include the layer so an equal-sized pair cannot silently switch layers.
pub fn source_weights(
  role: &str,
  layer: Option<usize>,
  weights: &BTreeMap<String, usize>,
) -> Result<BTreeMap<String, usize>> {
  const ATTENTION: [&str; 5] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.out_proj",
    "self_attn_layer_norm",
  ];
  const FFN: [&str; 3] = ["fc1", "fc2", "final_layer_norm"];
  let mut names = Vec::new();
  match (role, layer) {
    ("fullgraph", None) => return Ok(weights.clone()),
    ("head", None) => names.extend([
      "decoder.project_out.weight".to_owned(),
      "decoder.embed_tokens.weight".to_owned(),
    ]),
    (_, Some(index)) if index < LAYERS => {
      let parts: Vec<_> = match role {
        "decoder" | "prefill-decoder" => [ATTENTION.as_slice(), FFN.as_slice()].concat(),
        "prefill-attention" => ATTENTION.to_vec(),
        "qkv" => ATTENTION[..3].to_vec(),
        "out" => ATTENTION[3..4].to_vec(),
        "prefill-ffn" => FFN[..2].to_vec(),
        "ffn-finish" => FFN.to_vec(),
        _ => return Err(format!("Unknown OPT layer graph {role}").into()),
      };
      for part in parts {
        for suffix in ["weight", "bias"] {
          names.push(format!("decoder.layers.{index}.{part}.{suffix}"));
        }
      }
    }
    _ => return Err(format!("Unexpected layer for OPT graph {role}").into()),
  }
  names
    .into_iter()
    .map(|name| {
      let bytes = *weights
        .get(&name)
        .ok_or_else(|| format!("Missing OPT weight {name}"))?;
      Ok((name, bytes))
    })
    .collect()
}

impl Entry {
  pub fn current_cache_outputs(&self) -> bool {
    self.metadata.kv_update == Some(KvUpdate::NarrowSelect)
  }

  fn validate_opt(
    &self,
    capacity: usize,
    dtype: Dtype,
    weights: &BTreeMap<String, usize>,
  ) -> Result<()> {
    let role = self.role.as_str();
    let compiled = matches!(role, "decoder" | "fullgraph");
    if compiled != self.metadata.cache_dtype.is_some()
      || compiled != self.metadata.kv_update.is_some()
    {
      return Err("OPT M1 decoder and fullgraph require explicit KV metadata".into());
    }
    let version_ok = match role {
      "fullgraph" | "prefill-attention" | "prefill-decoder" => self.graph_version == [1, 1, 35],
      "decoder" => matches!(self.graph_version, [1, 1, 34 | 35]),
      _ => self.graph_version == [1, 1, 34],
    };
    if !version_ok {
      return Err(format!("Unsupported OPT graph version for {role}").into());
    }
    let (inputs, outputs) = expected_ports(
      role,
      capacity,
      self.metadata.cache_dtype.unwrap_or(dtype),
      self.current_cache_outputs(),
    )?;
    check_ports(&self.inputs, &self.input_order, &inputs, compiled)?;
    check_ports(
      &self.outputs,
      &self.output_order,
      &outputs,
      compiled || role == "qkv",
    )?;
    let expected = source_weights(role, self.layer, weights)?;
    if self.sources != expected {
      return Err(format!("Compiled OPT source weights differ for {}", self.path).into());
    }
    // The fused M1 exporter widens norm parameters. M16 bounds also cover the NBG itself.
    let mut payload = 0usize;
    for (name, &bytes) in &self.sources {
      let wide = !role.starts_with("prefill-") && name.contains("layer_norm");
      let size = bytes
        .checked_mul(if wide { 2 } else { 1 })
        .ok_or("OPT source overflow")?;
      payload = payload
        .checked_add(size)
        .ok_or("OPT source total overflow")?;
    }
    if payload == 0
      || payload.max(self.bytes) > self.constant_bytes
      || self.constant_bytes > OPT_CONSTANT_LIMIT
    {
      return Err(format!("Invalid OPT constant budget for {}", self.path).into());
    }
    Ok(())
  }
}

impl Manifest {
  pub fn open(dir: &Path) -> Result<Self> {
    Self::read(&dir.join("manifest.json"))
  }

  pub fn graph(&self, role: &str, layer: Option<usize>) -> Option<&Entry> {
    self
      .graphs
      .iter()
      .find(|g| g.role == role && g.layer == layer)
  }

  pub fn validate(
    &self,
    root: &Path,
    model: &ModelConfig,
    pack_id: &str,
    weights: &BTreeMap<String, usize>,
  ) -> Result<()> {
    model.validate()?;
    let d = model.decoder;
    let full = self.kind == "fullgraph";
    if self.schema_version != artifacts::SCHEMA
      || self.pack_id != pack_id
      || !artifacts::valid_id(pack_id)
      || self.capacity != d.capacity
      || !matches!(d.capacity, 64 | 128 | 256 | 512)
      || (d.capacity == 512 && !full)
      || d.layers != LAYERS
      || d.hidden != 1024
      || d.intermediate != 4096
      || d.heads != 16
      || d.epsilon != 1e-5
      || model.embedding != 512
      || model.vocabulary != 50272
    {
      return Err("Compiled OPT schema, pack ID, capacity or model geometry differs".into());
    }
    let mut shapes = model.io_shapes();
    for i in 0..LAYERS {
      shapes.extend(d.layer_shapes(i)?);
    }
    if weights.len() != shapes.len()
      || shapes.iter().any(|(name, shape)| {
        weights.get(name).copied() != Some(2 * shape.iter().product::<usize>())
      })
    {
      return Err("Compiled OPT requires the complete FP16 weight inventory".into());
    }
    let dtype = self
      .graph("fullgraph", None)
      .and_then(|g| g.metadata.cache_dtype)
      .unwrap_or(Dtype::F32);
    let mut files = BTreeSet::new();
    let mut counts = BTreeMap::<&str, usize>::new();
    let mut constants = 0usize;
    for graph in &self.graphs {
      let role = graph.role.as_str();
      let group = match (self.kind.as_str(), role) {
        ("fullgraph", "prefill-attention" | "prefill-decoder") => "block",
        ("fullgraph", "fullgraph")
        | ("decoders", "decoder")
        | ("ffn-finish", "ffn-finish" | "head" | "qkv" | "out" | "prefill-ffn") => role,
        _ => return Err(format!("Unexpected graph {role} in OPT {}", self.kind).into()),
      };
      let count = counts.entry(group).or_default();
      if !matches!(role, "head" | "fullgraph") {
        let first = if role == "prefill-ffn" {
          ORDINARY_FFN
        } else {
          0
        };
        if graph.layer != Some(*count + first) {
          return Err(format!("Expected ordered OPT layers for {role}").into());
        }
      }
      *count += 1;
      graph.validate(root)?;
      if !files.insert(&graph.path) || graph.path == "manifest.json" {
        return Err("Duplicate or invalid OPT NBG filename".into());
      }
      graph.validate_opt(self.capacity, dtype, weights)?;
      constants = constants
        .checked_add(graph.constant_bytes)
        .ok_or("OPT constants overflow")?;
    }
    let count = |role: &str| counts.get(role).copied().unwrap_or(0);
    let complete = match self.kind.as_str() {
      "fullgraph" => count("fullgraph") == 1 && matches!(count("block"), 0 | LAYERS),
      "decoders" => count("decoder") == LAYERS,
      "ffn-finish" => {
        count("ffn-finish") == LAYERS
          && count("head") <= 1
          && count("qkv") == count("out")
          && matches!(count("qkv"), 0 | LAYERS)
          && (count("prefill-ffn") == 0
            || (count("prefill-ffn") == LAYERS - ORDINARY_FFN
              && matches!(self.capacity, 64 | 256)
              && count("head") == 1))
      }
      _ => false,
    };
    let reserve = if self.sdk.profile == "np101-soc-riscv64" && count("block") != 0 {
      8 * 1024 * 1024
    } else {
      0
    };
    if !complete || constants > OPT_CONSTANT_LIMIT - reserve {
      return Err("Incomplete OPT package or excessive NBG constants".into());
    }
    Ok(())
  }

  /// Resolve automatic projection selection once, before constructing any device graph.
  pub fn resolve(&self, options: &GraphOptions) -> Result<Projection> {
    if options.variant.kind() != Some(self.kind.as_str()) {
      return Err("OPT package kind differs from requested graph variant".into());
    }
    if let Some(graph) = self.graph("fullgraph", None) {
      if graph.current_cache_outputs() && options.kv_transfer != KvTransfer::MappedSlot {
        return Err("Current-slot OPT outputs require mapped-slot KV commits".into());
      }
      if options.block == 16 && !self.graphs.iter().any(|g| g.role.starts_with("prefill-")) {
        return Err("Missing headless OPT M16 prefill chain".into());
      }
    }
    if options.variant != Variant::CompiledFfnFinish {
      return Ok(Projection::Auto);
    }
    if options.block == 16 && self.graph("prefill-ffn", Some(ORDINARY_FFN)).is_none() {
      return Err("Missing OPT M16 FFN package".into());
    }
    let has_projection = self.graph("qkv", Some(0)).is_some();
    let projection = match options.projection_backend {
      Projection::Auto if has_projection => Projection::Nbg,
      Projection::Auto => Projection::Fcl,
      backend => backend,
    };
    if !has_projection && projection != Projection::Fcl {
      return Err("Missing OPT projection NBGs".into());
    }
    let matrices =
      3 * usize::from(!projection.compiled_query()) + usize::from(!projection.compiled_output());
    let mut constants = matrices * LAYERS * 1024 * 1024 * 2;
    if self.graph("head", None).is_none() {
      constants += (1024 + 50272) * 512 * 2;
    }
    for graph in &self.graphs {
      let active = match graph.role.as_str() {
        "prefill-ffn" => options.block == 16,
        "qkv" => projection.compiled_query(),
        "out" => projection.compiled_output(),
        _ => true,
      };
      if active {
        constants = constants
          .checked_add(graph.constant_bytes)
          .ok_or("OPT constants overflow")?;
      }
    }
    if constants > OPT_CONSTANT_LIMIT {
      return Err("OPT FFN and projection constants exceed the application budget".into());
    }
    Ok(projection)
  }
}
