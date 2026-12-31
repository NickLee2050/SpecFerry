use super::compiled::Artifacts;
use super::decoder::{Decoder, Mode};
use super::delta::commit_graph;
use super::execution::phase;
use super::{Config, LayerSetup};
use crate::api::*;
use serde_json::Value;
use specferry_inference::generation::GenerationPolicy;
use specferry_inference::requests::channel::HistoryMode;
use specferry_inference::session::{generate, Executor, History};
use specferry_inference::text::np101::{
  Head, Lookup, Mixer, Options, Readback, StateCommit, ATTENTION_ROWS, DELTA_LAYERS, LAYERS,
  VOCABULARY,
};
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
    let mut vocabulary = Vocabulary::new(context, weights, table, 4096, lookup)?;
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
      let layer_setup = LayerSetup {
        context,
        weights,
        config: &config,
        bank: &bank,
        layer,
        options,
      };
      layers
        .0
        .push(Decoder::new(&layer_setup, artifacts, input, residual)?);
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
    let head = VocabularyHead::new(context, &vocabulary, &input, backend, groups)?;
    // M1 state is already materialized. Bind the prefill graphs only after
    // M1, FFN, normalization and head, retaining the verified allocation order.
    let wide = options.attention_prefill();
    let prefix = if wide { "mixer" } else { "delta" };
    let mut kernel = None;
    for (&layer, block) in &artifacts.prefill {
      setup(&format!("{prefix}-prefill.layer.{layer}"))?;
      if block.packed_layer.is_some() && kernel.is_none() {
        kernel = Some(OpenClKernel::compile::<super::packed::Front>(context)?);
      }
      layers.0[layer].enable_prefill(context, &config, block, kernel.as_ref())?;
    }
    if wide && options.ffn_batch_tokens == options.delta_batch_tokens {
      setup("embedding-prefill")?;
      vocabulary.enable_prefill(context, ATTENTION_ROWS)?;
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
      let kind = self.config.mixer(layer)?;
      for rows in blocks.iter_mut() {
        // Split M32 rows only for the M16 attention layers, keeping the original
        // contiguous block for the next DeltaNet layer. A second slice may be short.
        let slice_bytes = if options.delta_batch_tokens == 32 {
          options.mixer_width(kind) * row_bytes
        } else {
          rows.len()
        };
        for slice in rows.chunks_mut(slice_bytes) {
          let count = slice.len() / row_bytes;
          let end = decoder.position + count;
          let (mode, publish) = action(options, layer, kind, decoder.position, count, prompt_end);
          let output = decoder.prefill(slice, count, publish, mode)?;
          let omitted = mode == Mode::FinalAttentionKvOnly;
          if decoder.position != end || output.len() != if omitted { 0 } else { slice.len() } {
            return Err("Qwen prefill returned an incomplete block".into());
          }
          if !omitted {
            slice.copy_from_slice(&output);
          }
        }
      }
    }
    Ok(())
  }
}

fn action(
  options: Options,
  layer: usize,
  kind: Mixer,
  position: usize,
  count: usize,
  prompt_end: usize,
) -> (Mode, bool) {
  let last = layer + 1 == LAYERS;
  let end = position + count;
  let publish = options.delta_batch_tokens == 1 || (last && end == prompt_end);
  let mode = if options.delta_batch_tokens == 32 && count == ATTENTION_ROWS {
    match kind {
      Mixer::Delta if position == 0 => Mode::InitialDeltaHalf,
      Mixer::Attention if last && end < prompt_end => Mode::FinalAttentionKvOnly,
      _ => Mode::Full,
    }
  } else {
    Mode::Full
  };
  (mode, publish)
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
    let row_bytes = self.config.hidden_spec().bytes()?;
    let prompt_end = self.position + ids.len();
    let layer_major = options.attention_prefill();
    let embeddings =
      if layer_major && options.ffn_batch_tokens == options.delta_batch_tokens && ids.len() > 1 {
        let tokens: Vec<_> = ids.iter().map(|&id| id as i32).collect();
        let rows = self.vocabulary.lookup_prompt(&tokens)?;
        if rows.len() != ids.len() * row_bytes {
          return Err("incomplete Qwen prompt embedding".into());
        }
        Some(rows)
      } else {
        None
      };
    let mut offset = 0;
    while offset < ids.len() {
      let begin = offset;
      let mut blocks = Vec::new();
      loop {
        let count = options.next_rows(self.position + offset - begin, ids.len() - offset);
        let end = offset + count;
        let rows = if let Some(data) = &embeddings {
          data[offset * row_bytes..end * row_bytes].to_vec()
        } else {
          self.embeddings(&ids[offset..end])?
        };
        blocks.push(rows);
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

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn final_attention_suppresses_only_complete_nonfinal_slices() {
    let options = Options {
      delta_batch_tokens: 32,
      ffn_batch_tokens: 32,
      ..Options::default()
    };
    for index in 0..6 {
      let result = action(options, 23, Mixer::Attention, index * 16, 16, 96);
      let expected = if index == 5 {
        (Mode::Full, true)
      } else {
        (Mode::FinalAttentionKvOnly, false)
      };
      assert_eq!(result, expected);
    }
    assert_eq!(
      action(options, 19, Mixer::Attention, 0, 16, 96),
      (Mode::Full, false)
    );
    assert_eq!(
      action(options, 23, Mixer::Attention, 96, 1, 97),
      (Mode::Full, true)
    );
    assert_eq!(
      action(options, 0, Mixer::Delta, 0, 16, 48),
      (Mode::InitialDeltaHalf, false)
    );
    assert_eq!(
      action(options, 0, Mixer::Delta, 32, 16, 48),
      (Mode::Full, false)
    );
  }
}
