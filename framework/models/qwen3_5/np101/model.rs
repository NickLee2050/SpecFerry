use super::compiled::Artifacts;
use super::decoder::Decoder;
use super::delta::commit_graph;
use super::execution::phase;
use super::Config;
use crate::api::*;
use serde_json::Value;
use specferry_inference::generation::GenerationPolicy;
use specferry_inference::qwen_plan::{
  Head, Lookup, Options, Readback, StateCommit, DELTA_LAYERS, LAYERS, VOCABULARY,
};
use specferry_inference::requests::channel::HistoryMode;
use specferry_inference::session::{generate, Executor, History};
use std::path::{Path, PathBuf};

/// A later layer may retain both the scalar and batched outputs of its predecessor.
#[derive(Default)]
struct Layers(Vec<Decoder>);

impl Drop for Layers {
  fn drop(&mut self) {
    while self.0.pop().is_some() {}
  }
}

struct Core {
  head: VocabularyHead,
  normalization: GraphBuilder,
  commit: Option<GraphBuilder>,
  layers: Layers,
  vocabulary: Vocabulary,
  _bank: WeightBank,
  config: Config,
  options: Options,
  position: usize,
  failed: bool,
  trace: Option<PathBuf>,
}

pub(super) struct Model {
  core: Core,
  history: Option<History>,
  eos: u32,
}

impl Model {
  pub fn new(
    context: &Context,
    weights: &WeightStore,
    config: Config,
    options: Options,
    artifacts: &Artifacts,
    eos: u32,
    output: &Path,
  ) -> Result<Self> {
    let setup = |name: &str| phase(output, &format!("setup.{name}"));
    let bank = WeightBank::new(context)?;
    let lookup = match options.embedding_lookup {
      Lookup::Gather => VocabularyLookup::Gather,
      Lookup::GatherNd => VocabularyLookup::GatherNd,
    };
    setup(match options.embedding_lookup {
      Lookup::Gather => "embedding.gather",
      Lookup::GatherNd => "embedding.gather-nd",
    })?;
    let table = weights.find("model.embed_tokens.weight")?;
    let vocabulary = Vocabulary::new(context, weights, table, 4096, lookup)?;
    let mut layers = Layers::default();
    for layer in 0..LAYERS {
      setup(&format!("layer.{layer}"))?;
      let previous = layers.0.last();
      let input = previous.map_or_else(|| vocabulary.embedding(), Decoder::output);
      let residual = if options.delta_batch_tokens == 8 {
        previous.map(Decoder::block_output).transpose()?
      } else {
        None
      };
      layers.0.push(Decoder::new(
        context, &config, weights, &bank, artifacts, options, layer, input, residual,
      )?);
    }
    let commit = if options.state_commit == StateCommit::Combined {
      setup("combined-state-commit")?;
      let mut copies = Vec::new();
      for layer in &layers.0 {
        copies.extend(layer.state_copies()?);
      }
      if copies.len() != 2 * DELTA_LAYERS {
        return Err("combined commit requires two states per DeltaNet".into());
      }
      Some(commit_graph(context, &copies)?)
    } else {
      None
    };
    setup("final-normalization")?;
    let normalization = GraphBuilder::new(context, 32, 24, Some(&bank))?;
    let hidden = normalization.bind(&layers.0[LAYERS - 1].output(), config.hidden_spec())?;
    let normalized = config.norm(&normalization, weights, "model.norm.weight", hidden)?;
    normalization.compile(&[hidden], &[normalized])?;
    setup("lm-head")?;
    let (backend, groups) = match options.head_backend {
      Head::Matmul => (LinearBackend::MatMul, 0),
      Head::SharedFcl => (LinearBackend::FullyConnected, 0),
      Head::SharedFclSplit => (LinearBackend::FullyConnected, 8),
    };
    let input = normalization.graph.binding(normalized.id);
    let head = VocabularyHead::new(
      context,
      &vocabulary,
      &input,
      SamplingOptions::default(),
      backend,
      groups,
    )?;
    // M1 state is already materialized. Bind the prefill graphs only after
    // M1, FFN, normalization and head, retaining the verified allocation order.
    let wide = options.attention_prefill();
    let prefix = if wide { "mixer" } else { "delta" };
    for (&layer, block) in &artifacts.prefill {
      setup(&format!("{prefix}-prefill.layer.{layer}"))?;
      layers.0[layer].enable_prefill(context, &config, block)?;
    }
    let trace =
      (std::env::var("SPECFERRY_SDK_TIMING").as_deref() == Ok("calls")).then(|| output.to_owned());
    let core = Core {
      head,
      normalization,
      commit,
      layers,
      vocabulary,
      _bank: bank,
      config,
      options,
      position: 0,
      failed: false,
      trace,
    };
    Ok(Self {
      core,
      history: None,
      eos,
    })
  }

  pub fn generate(&mut self, prompt: &[u32], maximum: usize, mode: HistoryMode) -> Result<Value> {
    self.core.live()?;
    let stops = [self.eos];
    let policy = GenerationPolicy::new(VOCABULARY, &stops, self.core.config.capacity)?;
    if prompt.is_empty() {
      return Err("Qwen requires a nonempty rendered prompt".into());
    }
    use specferry_inference::generation::Mode;
    policy.validate(
      prompt,
      if maximum == 0 {
        Mode::Prefix
      } else {
        Mode::Generate(maximum)
      },
    )?;
    if mode == HistoryMode::Retain {
      if self.history.is_none() {
        return Err("no completed Qwen history to retain".into());
      }
    } else {
      self.history = (maximum != 0).then(History::default);
    }
    generate(
      policy,
      &mut self.core,
      prompt,
      maximum,
      self.history.as_mut(),
    )
  }

  pub fn read(&self, layer: usize, field: &str) -> Result<Vec<u8>> {
    self.core.live()?;
    if self.core.position == 0 {
      return Err("No consumed Qwen row to snapshot".into());
    }
    self
      .core
      .layers
      .0
      .get(layer)
      .ok_or("invalid Qwen snapshot layer")?
      .read(field)
  }

  pub fn revalidations(&self) -> usize {
    self.core.layers.0.iter().map(Decoder::revalidations).sum()
  }
}

impl Core {
  fn live(&self) -> Result<()> {
    if self.failed {
      return Err("failed Qwen model must be recreated".into());
    }
    Ok(())
  }

  fn validate_input(&self, ids: &[u32]) -> Result<()> {
    self.live()?;
    if ids.is_empty()
      || ids.len() > self.config.capacity - self.position
      || ids.iter().any(|&id| id >= VOCABULARY)
    {
      return Err("invalid Qwen prompt or insufficient capacity".into());
    }
    Ok(())
  }

  fn embeddings(&self, ids: &[u32]) -> Result<Vec<u8>> {
    let mut rows = Vec::with_capacity(ids.len() * self.config.hidden_spec().bytes()?);
    for &id in ids {
      self.vocabulary.lookup(id as i32)?;
      let binding = self.vocabulary.embedding();
      rows.extend(read_tensor(
        &binding.owner,
        binding.id,
        TensorReadback::MappedHost,
      )?);
    }
    Ok(rows)
  }

  fn run_layers(&mut self, blocks: &mut [Vec<u8>], prompt_end: usize) -> Result<()> {
    let row_bytes = self.config.hidden_spec().bytes()?;
    let options = self.options;
    for (layer, decoder) in self.layers.0.iter_mut().enumerate() {
      if decoder.position != self.position {
        return Err("Qwen prefill layer positions disagree".into());
      }
      if let Some(dir) = &self.trace {
        phase(
          dir,
          &format!("token.{}.prefill.decoder.{layer}", self.position),
        )?;
      }
      for rows in blocks.iter_mut() {
        let count = rows.len() / row_bytes;
        let end = decoder.position + count;
        let publish = options.delta_batch_tokens == 1 || (layer + 1 == LAYERS && end == prompt_end);
        let output = decoder.prefill(rows, count, publish)?;
        if decoder.position != end || output.len() != rows.len() {
          return Err("Qwen prefill returned an incomplete block".into());
        }
        *rows = output;
      }
    }
    Ok(())
  }
}

impl Executor for Core {
  fn reset(&mut self) -> Result<()> {
    self.live()?;
    self.failed = true;
    if self.position != 0 {
      for layer in &mut self.layers.0 {
        layer.reset()?;
      }
    }
    self.head.reset();
    self.position = 0;
    self.failed = false;
    Ok(())
  }

  fn prepare_prefill(&mut self, prefix: usize, appended: usize) -> Result<usize> {
    self.live()?;
    if prefix != self.position || appended > self.config.capacity - prefix {
      return Err("Qwen history no longer matches model state".into());
    }
    // Recurrent and convolution states cannot be rolled back to an earlier boundary.
    Ok(0)
  }

  fn consume(&mut self, id: u32) -> Result<()> {
    self.validate_input(&[id])?;
    self.failed = true;
    if self.layers.0.iter().any(|d| d.position != self.position) {
      return Err("Qwen decode layer positions disagree".into());
    }
    self.vocabulary.lookup(id as i32)?;
    for (layer, decoder) in self.layers.0.iter_mut().enumerate() {
      if let Some(dir) = &self.trace {
        phase(dir, &format!("token.{}.decoder.{layer}", self.position))?;
      }
      decoder.step()?;
    }
    if let Some(commit) = &self.commit {
      commit.graph.run()?;
      for layer in &mut self.layers.0 {
        layer.confirm()?;
      }
    }
    self.position += 1;
    self.failed = false;
    Ok(())
  }

  fn prefill(&mut self, ids: &[u32]) -> Result<()> {
    self.validate_input(ids)?;
    let options = self.options;
    if options.ffn_batch_tokens == 1 {
      return ids.iter().try_for_each(|&id| self.consume(id));
    }
    self.failed = true;
    let prompt_end = self.position + ids.len();
    let layer_major = options.attention_prefill();
    let mut offset = 0;
    while offset < ids.len() {
      let begin = offset;
      let mut blocks = Vec::new();
      loop {
        let count = options.next_rows(ids.len() - offset);
        let end = offset + count;
        blocks.push(self.embeddings(&ids[offset..end])?);
        offset = end;
        // M8 reuses one FFN block between adjacent layers. Consume that block
        // through the complete decoder before allowing the next to overwrite it.
        if !layer_major || offset == ids.len() {
          break;
        }
      }
      self.run_layers(&mut blocks, prompt_end)?;
      self.position += offset - begin;
    }
    self.failed = false;
    Ok(())
  }

  fn predict(&mut self) -> Result<u32> {
    self.live()?;
    if self.position == 0 {
      return Err("no completed Qwen output".into());
    }
    self.failed = true;
    self.normalization.graph.run()?;
    let transport = match self.options.token_readback {
      Readback::Sdk => TensorReadback::SdkCopy,
      Readback::Mapped => TensorReadback::MappedHost,
    };
    let id = u32::try_from(self.head.select(transport)?)?;
    if id >= VOCABULARY {
      return Err("Qwen predicted an invalid token".into());
    }
    self.failed = false;
    Ok(id)
  }
}
