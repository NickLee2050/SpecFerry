//! Resident post-norm decoder. Each layer binds its predecessor once and owns a KV pair.
use super::layer::{kv_spec, Layer};
use super::*;
use specferry_inference::generation::GenerationPolicy;
use specferry_inference::session::{generate, Executor};
use std::collections::{BTreeMap, VecDeque};
use DataType::{Float16, Int32};
use LinearBackend::MatMul;
use TensorReadback::SdkCopy;

pub struct InputEmbedding {
  graph: GraphBuilder,
  position: Tensor,
  hidden: Tensor,
  config: ModelConfig,
  table: Vocabulary,
}

impl InputEmbedding {
  pub fn new(context: &Context, weights: &WeightStore, config: ModelConfig) -> Result<Self> {
    config.validate()?;
    let table = Vocabulary::new(
      context,
      weights,
      weights.find("decoder.embed_tokens.weight")?,
      config.block_rows,
      VocabularyLookup::Gather,
    )?;
    if table.width() != config.embedding || table.rows() != config.vocabulary {
      return Err("OPT vocabulary dimensions differ".into());
    }
    let graph = GraphBuilder::new(context, 12, 4, None)?;
    let embedding = graph.bind(
      &table.embedding(),
      TensorSpec::new(Float16, [config.embedding, 1]),
    )?;
    let position = graph.tensor(TensorSpec::new(Int32, [1]))?;
    let record = weights.find("decoder.embed_positions.weight")?;
    let positions = graph.weight(weights, record, record.spec)?;
    let matrix = weights.find("decoder.project_in.weight")?;
    let projected = graph.project(embedding, weights, matrix, MatMul)?;
    let hidden = graph.binary(Op::Add, projected, graph.gather(positions, position, 1)?)?;
    graph.compile(&[embedding, position], &[hidden])?;
    Ok(Self {
      graph,
      position,
      hidden,
      config,
      table,
    })
  }

  pub fn run(&self, token: u32, position: usize) -> Result<()> {
    self.config.validate_token(token)?;
    if position >= self.config.decoder.capacity {
      return Err("OPT position exceeds cache capacity".into());
    }
    let _scope = SdkScope::new("role", "embedding");
    self.table.lookup(token as i32)?;
    let index = (position + self.config.position_offset) as i32;
    upload_tensor(&self.graph.graph, self.position.id, &index.to_le_bytes())?;
    self.graph.graph.run()
  }

  pub fn table(&self) -> &Vocabulary {
    &self.table
  }

  pub fn binding(&self) -> TensorBinding {
    self.graph.graph.binding(self.hidden.id)
  }

  pub fn read(&self) -> Result<Vec<u8>> {
    read_tensor(&self.graph.graph, self.hidden.id, SdkCopy)
  }
}

pub struct OutputProjection {
  graph: GraphBuilder,
  output: Tensor,
}

impl OutputProjection {
  pub fn new(
    context: &Context,
    weights: &WeightStore,
    config: ModelConfig,
    hidden: &TensorBinding,
  ) -> Result<Self> {
    let graph = GraphBuilder::new(context, 3, 1, None)?;
    let input = graph.bind(hidden, hidden_spec(config.decoder))?;
    let output = graph.project(
      input,
      weights,
      weights.find("decoder.project_out.weight")?,
      MatMul,
    )?;
    // The last OPT-350M layer already normalized its output.
    graph.compile(&[input], &[output])?;
    Ok(Self { graph, output })
  }

  pub fn run(&self) -> Result<()> {
    let _scope = SdkScope::new("role", "output-projection");
    self.graph.graph.run()
  }

  pub fn binding(&self) -> TensorBinding {
    self.graph.graph.binding(self.output.id)
  }

  pub fn read(&self) -> Result<Vec<u8>> {
    read_tensor(&self.graph.graph, self.output.id, SdkCopy)
  }
}

// Field order releases consumers before their bound tensors.
struct ResidentLayer {
  tail: GraphBuilder,
  cache: KvCache,
  projection: GraphBuilder,
  number: usize,
  qkv: [Tensor; 3],
  valid_length: Tensor,
  outputs: BTreeMap<&'static str, Tensor>,
}

impl ResidentLayer {
  fn new(
    context: &Context,
    layer: Layer<'_>,
    number: usize,
    input: &TensorBinding,
  ) -> Result<Self> {
    let config = layer.config;
    let kv = kv_spec(config);
    let projection = GraphBuilder::new(context, 128, 96, None)?;
    let hidden = projection.bind(input, hidden_spec(config))?;
    let [q, k, v] = layer.projections(&projection, hidden, MatMul)?;
    let slot = kv.slot().shape;
    let qkv = [
      projection.reshape(q, slot)?,
      projection.reshape(k, slot)?,
      projection.reshape(v, slot)?,
    ];
    projection.compile(&[hidden], &qkv)?;
    let cache = KvCache::new(
      context,
      &projection.graph,
      qkv[1].id,
      qkv[2].id,
      kv,
      KvWriteMode::CopyGraph,
    )?;
    let tail = GraphBuilder::new(context, 128, 96, None)?;
    let hidden = tail.share(&projection, hidden)?;
    let query = tail.share(&projection, qkv[0])?;
    let keys = Tensor {
      id: cache.retain_keys(&tail.graph)?,
      spec: kv.tensor(),
    };
    let values = Tensor {
      id: cache.retain_values(&tail.graph)?,
      spec: kv.tensor(),
    };
    let valid_length = tail.tensor(TensorSpec::new(Int32, [1]))?;
    let attention = attention_core(&tail, query, keys, values, valid_length, 1.0)?;
    let attended = tail.reshape(attention.attended, hidden_spec(config).shape)?;
    let mut outputs = layer.decoder_tail(&tail, hidden, attended, false)?;
    outputs.insert("probabilities", attention.probabilities);
    let snapshots: Vec<_> = outputs.values().copied().collect();
    tail.compile(&[hidden, query, keys, values, valid_length], &snapshots)?;
    Ok(Self {
      tail,
      cache,
      projection,
      number,
      qkv,
      valid_length,
      outputs,
    })
  }

  fn binding(&self) -> TensorBinding {
    self.tail.graph.binding(self.outputs["output"].id)
  }

  fn step(&self, position: usize) -> Result<()> {
    let role = format!("decoder.{}", self.number);
    {
      let _scope = SdkScope::new("role", &format!("{role}.qkv"));
      self.projection.graph.run()?;
    }
    {
      let _scope = SdkScope::new("role", &format!("{role}.kv"));
      self.cache.write(position)?;
    }
    let _scope = SdkScope::new("role", &format!("{role}.attention-ffn"));
    upload_tensor(
      &self.tail.graph,
      self.valid_length.id,
      &((position + 1) as i32).to_le_bytes(),
    )?;
    self.tail.graph.run()
  }

  fn read(&self, name: &str) -> Result<Vec<u8>> {
    let index = match name {
      "keys" => return self.cache.read_keys(SdkCopy),
      "values" => return self.cache.read_values(SdkCopy),
      "query" => 0,
      "key" => 1,
      "value" => 2,
      _ => {
        let tensor = self
          .outputs
          .get(name)
          .ok_or("Unknown OPT diagnostic tensor")?;
        return read_tensor(&self.tail.graph, tensor.id, SdkCopy);
      }
    };
    read_tensor(&self.projection.graph, self.qkv[index].id, SdkCopy)
  }
}

pub struct DecoderSlice {
  // Reverse storage order also covers errors during partial construction.
  layers: VecDeque<ResidentLayer>,
  upload: Option<TensorBinding>,
  config: Config,
  position: usize,
  failed: bool,
}

impl DecoderSlice {
  pub fn new(
    context: &Context,
    weights: &WeightStore,
    config: Config,
    selected: &[usize],
  ) -> Result<Self> {
    validate_weights(weights, config, selected)?;
    Self::build(context, weights, config, selected, None)
  }

  fn build(
    context: &Context,
    weights: &WeightStore,
    config: Config,
    selected: &[usize],
    external: Option<TensorBinding>,
  ) -> Result<Self> {
    let upload = if external.is_none() {
      let storage = Graph::new(context, 1, 0)?;
      let spec = hidden_spec(config);
      let id = add_tensor(&storage, spec, false, &vec![0; spec.bytes()?])?;
      Some(storage.binding(id))
    } else {
      None
    };
    let mut producer = external
      .or_else(|| upload.clone())
      .ok_or("Missing decoder input")?;
    let mut layers = VecDeque::with_capacity(selected.len());
    for &number in selected {
      let layer = Layer::new(weights, config, number)?;
      let resident = ResidentLayer::new(context, layer, number, &producer)?;
      producer = resident.binding();
      layers.push_front(resident);
    }
    Ok(Self {
      layers,
      upload,
      config,
      position: 0,
      failed: false,
    })
  }

  fn require_live(&self) -> Result<()> {
    if self.failed {
      return Err("Partial OPT decoder failure requires reconstruction".into());
    }
    Ok(())
  }

  pub fn step(&mut self, hidden: &[u8]) -> Result<()> {
    self.advance(Some(hidden))
  }

  fn advance(&mut self, hidden: Option<&[u8]>) -> Result<()> {
    self.require_live()?;
    if self.upload.is_some() != hidden.is_some()
      || hidden.is_some_and(|x| x.len() != 2 * self.config.hidden)
    {
      return Err("OPT hidden input or binding differs".into());
    }
    if self.position >= self.config.capacity {
      return Err("OPT KV capacity exhausted".into());
    }
    self.failed = true;
    if let (Some(input), Some(bytes)) = (&self.upload, hidden) {
      upload_tensor(&input.owner, input.id, bytes)?;
    }
    for layer in self.layers.iter().rev() {
      layer.step(self.position)?;
    }
    self.position += 1;
    self.failed = false;
    Ok(())
  }

  fn output_binding(&self) -> Result<TensorBinding> {
    self.require_live()?;
    Ok(self.layers.front().ok_or("Empty decoder slice")?.binding())
  }

  pub fn reset(&mut self) -> Result<()> {
    self.require_live()?;
    self.position = 0;
    Ok(())
  }

  pub fn length(&self) -> usize {
    self.position
  }

  pub fn cache_writes(&self) -> usize {
    self.layers.iter().map(|layer| layer.cache.writes()).sum()
  }

  pub fn read(&self, layer: usize, name: &str) -> Result<Vec<u8>> {
    self.require_live()?;
    if self.position == 0 {
      return Err("No valid OPT output".into());
    }
    self
      .layers
      .iter()
      .find(|x| x.number == layer)
      .ok_or("Layer not selected")?
      .read(name)
  }
}

pub struct Model {
  head: VocabularyHead,
  output: OutputProjection,
  decoder: DecoderSlice,
  input: InputEmbedding,
  config: ModelConfig,
  prediction_valid: bool,
  failed: bool,
}

impl Model {
  pub fn new(
    context: &Context,
    weights: &WeightStore,
    config: ModelConfig,
    layers: usize,
    sampling: SamplingOptions,
  ) -> Result<Self> {
    validate_model_weights(weights, config, layers)?;
    let input = InputEmbedding::new(context, weights, config)?;
    let selected: Vec<_> = (0..layers).collect();
    let decoder = DecoderSlice::build(
      context,
      weights,
      config.decoder,
      &selected,
      Some(input.binding()),
    )?;
    let output = OutputProjection::new(context, weights, config, &decoder.output_binding()?)?;
    let head = VocabularyHead::new(
      context,
      input.table(),
      &output.binding(),
      sampling,
      MatMul,
      0,
    )?;
    Ok(Self {
      head,
      output,
      decoder,
      input,
      config,
      prediction_valid: false,
      failed: false,
    })
  }

  fn require_live(&self) -> Result<()> {
    if self.failed {
      return Err("Partial OPT execution failure requires reconstruction".into());
    }
    Ok(())
  }

  pub fn length(&self) -> usize {
    self.decoder.length()
  }

  pub fn cache_writes(&self) -> usize {
    self.decoder.cache_writes()
  }

  pub fn read(&self, name: &str, layer: usize) -> Result<Vec<u8>> {
    self.require_live()?;
    if self.length() == 0 || (matches!(name, "logits" | "projected") && !self.prediction_valid) {
      return Err("Invalid or stale OPT diagnostic output".into());
    }
    match name {
      "embedding" => self.input.read(),
      "projected" => self.output.read(),
      "logits" => self.head.read_logits(),
      _ => self.decoder.read(layer, name),
    }
  }

  pub fn generate(&mut self, prompt: &[u32], maximum: usize) -> Result<serde_json::Value> {
    self.require_live()?;
    if self.decoder.layers.len() != self.config.decoder.layers {
      return Err("OPT generation requires every decoder layer".into());
    }
    let stop = [self.config.eos];
    let start = [self.config.bos];
    let prompt = if prompt.is_empty() { &start } else { prompt };
    let policy = GenerationPolicy::new(
      self.config.vocabulary as u32,
      &stop,
      self.config.decoder.capacity,
    )?;
    generate(policy, self, prompt, maximum, None)
  }
}

impl Executor for Model {
  fn consume(&mut self, token: u32) -> Result<()> {
    self.require_live()?;
    self.config.validate_token(token)?;
    if self.length() >= self.config.decoder.capacity {
      return Err("OPT KV capacity exhausted".into());
    }
    self.failed = true;
    self.prediction_valid = false;
    self.input.run(token, self.length())?;
    self.decoder.advance(None)?;
    self.failed = false;
    Ok(())
  }

  fn predict(&mut self) -> Result<u32> {
    self.require_live()?;
    if self.length() == 0 {
      return Err("OPT prediction requires an input".into());
    }
    self.failed = true;
    self.output.run()?;
    let token = u32::try_from(self.head.select(SdkCopy)?)?;
    self.config.validate_token(token)?;
    self.prediction_valid = true;
    self.failed = false;
    Ok(token)
  }

  fn reset(&mut self) -> Result<()> {
    self.require_live()?;
    self.decoder.reset()?;
    self.head.reset();
    self.prediction_valid = false;
    Ok(())
  }
}
