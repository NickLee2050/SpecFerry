use super::{compiled::Block, Config};
use crate::api::*;
use specferry_inference::fp16;
use specferry_inference::text::np101::{
  KvWrite, Layout, Options, Projections, ATTENTION_ROWS as ROWS,
};
use DataType::{Float16 as F16, Float32 as F32, Int32 as I32};

fn rotary_table(config: &Config, sine: bool) -> Vec<f32> {
  let width = config.rotary_dim;
  let mut table = vec![0.0; config.capacity * width];
  for dim in 0..width {
    let exponent = (2 * (dim % (width / 2))) as f32 / width as f32;
    let frequency = 1.0 / config.rope_theta.powf(exponent);
    for position in 0..config.capacity {
      let angle = position as f32 * frequency;
      table[position * width + dim] = if sine { angle.sin() } else { angle.cos() };
    }
  }
  table
}

fn rotate(
  graph: &GraphBuilder,
  input: Tensor,
  cosine: Tensor,
  sine: Tensor,
  width: usize,
) -> Result<Tensor> {
  let heads = input.spec.shape[1];
  let rotary = graph.slice(input, [0, 0], [width, heads])?;
  let first = graph.slice(rotary, [0, 0], [width / 2, heads])?;
  let second = graph.slice(rotary, [width / 2, 0], [width / 2, heads])?;
  let negated = graph.binary(Op::Multiply, second, graph.scalar(-1.0, F16)?)?;
  let turned = graph.concat(negated, first, 0)?;
  let rotated = graph.binary(
    Op::Add,
    graph.binary(Op::Multiply, rotary, cosine)?,
    graph.binary(Op::Multiply, turned, sine)?,
  )?;
  if width == input.spec.shape[0] {
    return Ok(rotated);
  }
  let tail = graph.slice(input, [width, 0], [input.spec.shape[0] - width, heads])?;
  graph.concat(rotated, tail, 0)
}

struct Projection {
  builder: GraphBuilder,
  position: Tensor,
  query: Tensor,
  key: Tensor,
  value: Tensor,
  gate: Tensor,
}

struct Setup<'a> {
  context: &'a Context,
  weights: &'a WeightStore,
  config: &'a Config,
  bank: &'a WeightBank,
  layer: usize,
  shared: bool,
}

impl Setup<'_> {
  fn weight(&self, graph: &GraphBuilder, name: &str, shape: impl AsRef<[usize]>) -> Result<Tensor> {
    let name = format!("model.layers.{}.self_attn.{name}.weight", self.layer);
    let record = self.weights.find(&name)?;
    graph.weight(
      self.weights,
      record,
      TensorSpec::new(F16, shape.as_ref().to_vec()),
    )
  }

  fn projection(&self, input: &TensorBinding, fused: bool) -> Result<Projection> {
    let (tensors, nodes) = if fused { (116, 92) } else { (100, 80) };
    let graph = GraphBuilder::new(self.context, tensors, nodes, Some(self.bank))?;
    let config = self.config;
    let (d, qh, kh) = (config.head_dim, config.query_heads, config.kv_heads);
    let hidden = graph.bind(input, config.hidden_spec())?;
    let position = graph.tensor(TensorSpec::new(I32, [1]))?;
    // The fused path preserves FP32 normalization followed by the same FP16 cast.
    let incoming = if fused {
      let name = format!("model.layers.{}.input_layernorm.weight", self.layer);
      config.norm(&graph, self.weights, &name, hidden)?
    } else {
      hidden
    };
    let project = |name, rows| -> Result<Tensor> {
      let weights = self.weight(&graph, name, [config.hidden, rows])?;
      if self.shared {
        graph.fully_connected(incoming, weights, true, None)
      } else {
        graph.matmul(incoming, weights, [rows, 1], false, true)
      }
    };
    let norm = |name, tensor| -> Result<Tensor> {
      let weights = self.weight(&graph, name, [d])?;
      graph.rms_norm(tensor, weights, config.epsilon, 1.0, F16)
    };
    let packed = graph.reshape(project("q_proj", 2 * d * qh)?, [2 * d, qh])?;
    let query = norm("q_norm", graph.slice(packed, [0, 0], [d, qh])?)?;
    let gate = graph.slice(packed, [d, 0], [d, qh])?;
    let key = norm(
      "k_norm",
      graph.reshape(project("k_proj", d * kh)?, [d, kh])?,
    )?;
    let value = graph.reshape(project("v_proj", d * kh)?, [d, 1, kh])?;
    let rope = |sine| -> Result<Tensor> {
      let shape = [config.rotary_dim, config.capacity];
      let data = graph.floats(&rotary_table(config, sine), shape, F16)?;
      graph.gather(data, position, 1)
    };
    let cosine = rope(false)?;
    let sine = rope(true)?;
    let query = rotate(&graph, query, cosine, sine, config.rotary_dim)?;
    let query = graph.reshape(query, [d, qh / kh, kh])?;
    let key = rotate(&graph, key, cosine, sine, config.rotary_dim)?;
    let key = graph.reshape(key, [d, 1, kh])?;
    graph.compile(&[hidden, position], &[query, key, value, gate])?;
    Ok(Projection {
      builder: graph,
      position,
      query,
      key,
      value,
      gate,
    })
  }

  fn reader(
    &self,
    producer: &Projection,
    cache: &KvCache,
    destination: &TensorBinding,
  ) -> Result<Reader> {
    let graph = GraphBuilder::new(self.context, 100, 80, Some(self.bank))?;
    let config = self.config;
    let query = graph.share(&producer.builder, producer.query)?;
    let gate = graph.share(&producer.builder, producer.gate)?;
    let [keys, values] = retain_cache(cache, &graph.graph)?;
    let length = graph.tensor(TensorSpec::new(I32, [1]))?;
    let scale = 1.0 / (config.head_dim as f32).sqrt();
    let core = attention_core(&graph, query, keys, values, length, scale)?;
    let gated = graph.binary(
      Op::Multiply,
      core.attended,
      graph.unary(Op::Sigmoid, gate, F16)?,
    )?;
    let output = graph.bind(destination, config.hidden_spec())?;
    let width = config.head_dim * config.query_heads;
    let matrix = self.weight(&graph, "o_proj", [width, config.hidden])?;
    let incoming = graph.reshape(gated, [width, 1])?;
    if self.shared {
      graph.fully_connected(incoming, matrix, true, Some(output))?;
    } else {
      graph.matmul_into(incoming, matrix, output, false, true)?;
    }
    graph.compile(
      &[query, gate, keys, values, length],
      &[output, core.probabilities],
    )?;
    Ok(Reader {
      builder: graph,
      length,
      output,
      probabilities: core.probabilities,
    })
  }
}

fn retain_cache(cache: &KvCache, graph: &Graph) -> Result<[Tensor; 2]> {
  let spec = cache.spec().tensor();
  Ok([
    Tensor {
      id: cache.retain_keys(graph)?,
      spec,
    },
    Tensor {
      id: cache.retain_values(graph)?,
      spec,
    },
  ])
}

struct Reader {
  builder: GraphBuilder,
  length: Tensor,
  output: Tensor,
  probabilities: Tensor,
}

struct Prefill {
  builder: GraphBuilder,
  kv: KvSpec,
  hidden: Tensor,
  rotations: [(Tensor, Vec<u8>); 2],
  mask: Tensor,
  mask_bytes: Vec<u8>,
  history: [Tensor; 2],
  fresh: [Tensor; 2],
  patch: Vec<u8>,
  output: Tensor,
}

impl Prefill {
  fn new(context: &Context, config: &Config, cache: &KvCache, artifact: &Block) -> Result<Self> {
    let graph = GraphBuilder::new(context, 16, 1, None)?;
    let kv = cache.spec();
    let hidden = graph.tensor(TensorSpec::new(F16, [config.hidden, ROWS]))?;
    // The exported block rounds to nearest FP16. M1 uses the SDK conversion instead.
    let rotation = |sine| -> Result<_> {
      let tensor = graph.tensor(TensorSpec::new(F16, [config.rotary_dim, 1, ROWS]))?;
      let bytes = rotary_table(config, sine)
        .into_iter()
        .flat_map(|v| fp16::from_float(v).to_ne_bytes())
        .collect::<Vec<_>>();
      Ok((tensor, bytes))
    };
    let rotations = [rotation(false)?, rotation(true)?];
    let history = retain_cache(cache, &graph.graph)?;
    let mask = graph.tensor(TensorSpec::new(F32, [kv.capacity + ROWS, ROWS, 1]))?;
    let inputs = [
      hidden,
      rotations[0].0,
      rotations[1].0,
      history[0],
      history[1],
      mask,
    ];
    let outputs = artifact.bind(&graph, &inputs, &[])?;
    graph.compile(&inputs, &outputs)?;
    Ok(Self {
      builder: graph,
      kv,
      hidden,
      rotations,
      mask,
      mask_bytes: vec![0; mask.spec.bytes()?],
      history,
      fresh: [outputs[0], outputs[1]],
      patch: Vec::new(),
      output: outputs[2],
    })
  }

  fn run(&mut self, rows: &[u8], position: usize) -> Result<Vec<u8>> {
    let graph = &self.builder.graph;
    upload_tensor_region(graph, self.hidden.id, [0, 0], self.hidden.spec.shape, rows)?;
    for (tensor, table) in &self.rotations {
      let bytes = tensor.spec.bytes()?;
      let offset = position * bytes / ROWS;
      upload_tensor(graph, tensor.id, &table[offset..offset + bytes])?;
    }
    fill_mask(&mut self.mask_bytes, self.kv.capacity, position);
    upload_tensor(graph, self.mask.id, &self.mask_bytes)?;
    graph.run()?;
    let (dim, heads) = (self.kv.head_dim, self.kv.heads);
    for (fresh, history) in self.fresh.into_iter().zip(self.history) {
      read_tensor_region_into(graph, fresh.id, [0; 3], [dim, ROWS, heads], &mut self.patch)?;
      upload_tensor_region(
        graph,
        history.id,
        [0, position, 0],
        [dim, position + ROWS, heads],
        &self.patch,
      )?;
    }
    read_tensor(graph, self.output.id, TensorReadback::MappedHost)
  }
}

/// Reset does not clear storage. Only the active prefix and causal fresh triangle are visible.
fn fill_mask(bytes: &mut [u8], capacity: usize, position: usize) {
  for (i, slot) in bytes.chunks_exact_mut(4).enumerate() {
    let (row, column) = (i / (capacity + ROWS), i % (capacity + ROWS));
    let visible = column < position || (capacity..=capacity + row).contains(&column);
    let value = if visible { 0f32 } else { -1e9f32 };
    slot.copy_from_slice(&value.to_ne_bytes());
  }
}

pub(super) struct Attention {
  // The prefill and reader graphs borrow the cache, which borrows the producer.
  prefill: Option<Prefill>,
  reader: Reader,
  cache: KvCache,
  producer: Projection,
  pub position: usize,
  scalar_output: bool,
}

impl Attention {
  pub fn new(
    context: &Context,
    weights: &WeightStore,
    config: &Config,
    layer: usize,
    bank: &WeightBank,
    options: Options,
    input: &TensorBinding,
    output: &TensorBinding,
  ) -> Result<Self> {
    let setup = Setup {
      context,
      weights,
      config,
      layer,
      bank,
      shared: options.projections == Projections::SharedFcl,
    };
    let producer = setup.projection(input, options.decoder_layout == Layout::FusedAttentionNorm)?;
    let mode = match options.kv_write_mode {
      KvWrite::Mapped => KvWriteMode::MappedHost,
      KvWrite::CopyGraph => KvWriteMode::CopyGraph,
    };
    let cache = KvCache::new(
      context,
      &producer.builder.graph,
      producer.key.id,
      producer.value.id,
      config.kv,
      mode,
    )?;
    let reader = setup.reader(&producer, &cache, output)?;
    Ok(Self {
      prefill: None,
      reader,
      cache,
      producer,
      position: 0,
      scalar_output: false,
    })
  }

  pub fn enable_prefill(&mut self, ctx: &Context, config: &Config, block: &Block) -> Result<()> {
    if self.prefill.is_some() || self.position != 0 || block.width != ROWS {
      return Err("attention prefill requires one matching M16 graph".into());
    }
    self.prefill = Some(Prefill::new(ctx, config, &self.cache, block)?);
    Ok(())
  }

  pub fn step(&mut self) -> Result<()> {
    if self.position >= self.cache.spec().capacity {
      return Err("Qwen attention capacity exhausted".into());
    }
    self.scalar_output = false;
    let producer = &self.producer.builder.graph;
    let position = self.position as i32;
    upload_tensor(producer, self.producer.position.id, &position.to_ne_bytes())?;
    producer.run()?;
    self.cache.write(self.position)?;
    let reader = &self.reader.builder.graph;
    upload_tensor(reader, self.reader.length.id, &(position + 1).to_ne_bytes())?;
    reader.run()?;
    self.position += 1;
    self.scalar_output = true;
    Ok(())
  }

  pub fn block(&mut self, rows: &[u8]) -> Result<Vec<u8>> {
    if self.position + ROWS > self.cache.spec().capacity {
      return Err("Qwen attention capacity exhausted by block".into());
    }
    let block = self
      .prefill
      .as_mut()
      .ok_or("missing Qwen attention block")?;
    self.scalar_output = false;
    let result = block.run(rows, self.position)?;
    self.position += ROWS;
    Ok(result)
  }

  pub fn reset(&mut self) {
    self.position = 0;
    self.scalar_output = false;
  }

  pub fn revalidations(&self) -> usize {
    self.cache.revalidations()
  }

  pub fn read(&self, name: &str) -> Result<Vec<u8>> {
    let method = TensorReadback::MappedHost;
    if self.position == 0 {
      return Err("empty Qwen attention state".into());
    }
    let source = &self.producer;
    let reader = &self.reader;
    let (graph, tensor) = match name {
      "keys" => return self.cache.read_keys(method),
      "values" => return self.cache.read_values(method),
      _ if !self.scalar_output => return Err("no scalar attention output after block".into()),
      "query" => (&source.builder.graph, source.query),
      "key" => (&source.builder.graph, source.key),
      "value" => (&source.builder.graph, source.value),
      "mixer" => (&reader.builder.graph, reader.output),
      "probabilities" => (&reader.builder.graph, reader.probabilities),
      _ => return Err(format!("unknown Qwen attention output: {name}").into()),
    };
    read_tensor(graph, tensor.id, method)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn reset_hides_stale_kv_slots_without_masking_the_new_triangle() {
    let stride = 128 + ROWS;
    let mut mask = vec![0; 4 * ROWS * stride];
    fill_mask(&mut mask, 128, 96);
    fill_mask(&mut mask, 128, 3);
    for (row, bytes) in mask.chunks_exact(4 * stride).enumerate() {
      for (i, value) in bytes.chunks_exact(4).enumerate() {
        let allowed = i < 3 || (i >= 128 && i - 128 <= row);
        let expected = if allowed { 0f32 } else { -1e9f32 };
        assert_eq!(value, expected.to_ne_bytes());
      }
    }
  }
}
