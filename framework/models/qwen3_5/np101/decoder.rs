use super::attention::Attention;
use super::compiled::{Artifacts, Block};
use super::delta::{add_copy, commit_graph, Delta};
use super::{Config, LayerSetup};
use crate::api::*;
use specferry_inference::text::np101::{Layout, Mixer, Projections, StateCommit, LAYERS};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Mode {
  Full,
  InitialDeltaHalf,
  FinalAttentionKvOnly,
}

#[derive(Clone, Copy, Default)]
struct Readback {
  scalar_mixer: bool,
  published: bool,
}

impl Readback {
  fn check(self, field: &str) -> Result<()> {
    match field {
      "output" if !self.published => Err("Qwen output not published by last execution".into()),
      "mixer" | "normalized" if !self.scalar_mixer => {
        Err("no scalar mixer diagnostics after Qwen block prefill".into())
      }
      _ => Ok(()),
    }
  }
}

enum State {
  Delta(Box<Delta>),
  Attention(Box<Attention>),
}

impl State {
  fn position(&self) -> usize {
    match self {
      Self::Delta(m) => m.position,
      Self::Attention(m) => m.position,
    }
  }

  fn confirm(&mut self) -> Result<()> {
    if let Self::Delta(delta) = self {
      delta.confirm()?;
    }
    Ok(())
  }
}

struct Batch {
  residual_row: Tensor,
  mixer_row: Tensor,
  residual: Tensor,
  mixer: Tensor,
  public: TensorBinding,
  // M8 layers after the first bind their preceding FFN output directly.
  residual_bytes: Option<Vec<u8>>,
  mixer_bytes: Vec<u8>,
  row_bytes: Vec<u8>,
}

impl Batch {
  fn prepare_decode(&mut self, graph: &Graph) -> Result<()> {
    let size = self.row_bytes.len();
    let end = [self.mixer_row.spec.shape[0], 1];
    if let Some(bytes) = &mut self.residual_bytes {
      bytes.fill(0);
      read_tensor_region_into(
        graph,
        self.residual_row.id,
        [0, 0],
        end,
        &mut self.row_bytes,
      )?;
      bytes[..size].copy_from_slice(&self.row_bytes);
    }
    self.mixer_bytes.fill(0);
    read_tensor_region_into(graph, self.mixer_row.id, [0, 0], end, &mut self.row_bytes)?;
    self.mixer_bytes[..size].copy_from_slice(&self.row_bytes);
    Ok(())
  }

  fn upload(&self, graph: &Graph) -> Result<()> {
    let end = self.mixer.spec.shape;
    if let Some(bytes) = &self.residual_bytes {
      upload_tensor_region(graph, self.residual.id, [0, 0], end, bytes)?;
    }
    upload_tensor_region(graph, self.mixer.id, [0, 0], end, &self.mixer_bytes)
  }
}

pub(super) struct Decoder {
  // Declaration order releases consumers before the graphs owning their bindings.
  local_commit: Option<GraphBuilder>,
  feed_forward: GraphBuilder,
  state: State,
  normalization: Option<(GraphBuilder, Tensor)>,
  batch: Option<Batch>,
  incoming: TensorBinding,
  _storage: Graph,
  outputs: BTreeMap<&'static str, Tensor>,
  mixer_width: usize,
  batch_width: usize,
  capacity: usize,
  commit_in_ffn: bool,
  final_attention: bool,
  readback: Readback,
  pub position: usize,
}

impl Decoder {
  pub fn new(
    setup: &LayerSetup<'_>,
    artifacts: &Artifacts,
    incoming: TensorBinding,
    residual_block: Option<TensorBinding>,
  ) -> Result<Self> {
    let LayerSetup {
      context,
      weights,
      config,
      bank,
      layer,
      options,
    } = *setup;
    let kind = config.mixer(layer)?;
    let ffn = artifacts.feed_forward.get(&layer);
    let compiled = artifacts.mixers.get(&layer);
    let batch_width = options.ffn_width(kind);
    let deferred = options.state_commit != StateCommit::PerLayer;
    let commit_in_ffn = options.state_commit == StateCommit::Ffn;
    if batch_width != ffn.map_or(1, |block| block.width)
      || (batch_width == 1 && (residual_block.is_some() || commit_in_ffn))
      || (residual_block.is_some() && options.delta_batch_tokens != 8)
    {
      return Err("Qwen batch width and residual bindings disagree".into());
    }
    let storage = Graph::new(context, if batch_width > 1 { 2 } else { 1 }, 0)?;
    let spec = config.hidden_spec();
    let mixed = add_tensor(&storage, spec, false, &vec![0; spec.bytes()?])?;
    let mixed = storage.binding(mixed);
    let tail = GraphBuilder::new(context, 64, 48, Some(bank))?;
    let prefix = format!("model.layers.{layer}.");
    let fused = match kind {
      Mixer::Delta => compiled.is_some_and(|m| m.normalized),
      Mixer::Attention => options.decoder_layout == Layout::FusedAttentionNorm,
    };
    let normalization = if fused {
      None
    } else {
      let graph = GraphBuilder::new(context, 64, 48, Some(bank))?;
      let input = graph.bind(&incoming, spec)?;
      let name = format!("{prefix}input_layernorm.weight");
      let output = config.norm(&graph, weights, &name, input)?;
      graph.compile(&[input], &[output])?;
      Some((graph, output))
    };
    let input = normalization
      .as_ref()
      .map(|(g, out)| g.graph.binding(out.id))
      .unwrap_or_else(|| incoming.clone());
    let state = match kind {
      Mixer::Delta => State::Delta(Box::new(Delta::new(
        context,
        config,
        compiled.ok_or("missing DeltaNet mixer")?,
        &input,
        &mixed,
        deferred,
      )?)),
      Mixer::Attention => State::Attention(Box::new(Attention::new(setup, &input, &mixed)?)),
    };
    let mixer_output = match &state {
      State::Delta(delta) if deferred => delta.output()?,
      _ => mixed,
    };
    let residual = tail.bind(&incoming, spec)?;
    let mixer = tail.bind(&mixer_output, spec)?;
    let mut outputs = BTreeMap::new();
    let mut local_commit = None;
    let mut batch = None;
    if let Some(artifact) = ffn {
      let semantic = if batch_width == 1 {
        [residual, mixer]
      } else {
        let shape = TensorSpec::new(DataType::Float16, [config.hidden, batch_width]);
        let residual_input = match &residual_block {
          Some(binding) => tail.bind(binding, shape)?,
          None => tail.tensor(shape)?,
        };
        let mixer_input = tail.tensor(shape)?;
        let size = shape.bytes()?;
        let row_bytes = vec![0; spec.bytes()?];
        let public = storage.binding(add_tensor(&storage, spec, false, &row_bytes)?);
        batch = Some(Batch {
          residual_row: residual,
          mixer_row: mixer,
          residual: residual_input,
          mixer: mixer_input,
          public,
          residual_bytes: residual_block.is_none().then(|| vec![0; size]),
          mixer_bytes: vec![0; size],
          row_bytes,
        });
        [residual_input, mixer_input]
      };
      let bound = artifact.bind(&tail, &semantic, &[])?;
      outputs.insert("output", bound[0]);
      if let State::Delta(delta) = &state {
        if commit_in_ffn {
          // Exposing these copies as extra graph ports corrupted FFN output on the
          // validated SoC SDK. Keep retained bindings off the public NBG boundary.
          for copy in &delta.state_copies()? {
            add_copy(&tail, copy)?;
          }
        }
      }
      tail.compile(&semantic, &bound)?;
      if let State::Delta(delta) = &state {
        if batch_width > 1 && deferred {
          local_commit = Some(commit_graph(context, &delta.state_copies()?)?);
        }
      }
    } else {
      let sum = tail.binary(Op::Add, residual, mixer)?;
      let norm = config.norm(
        &tail,
        weights,
        &format!("{prefix}post_attention_layernorm.weight"),
        sum,
      )?;
      let backend = match options.projections {
        Projections::SharedFcl => LinearBackend::SharedFullyConnected,
        Projections::Matmul => LinearBackend::MatMul,
      };
      let weight = |name| weights.find(&format!("{prefix}mlp.{name}.weight"));
      let mlp = swiglu(
        &tail,
        norm,
        weights,
        weight("gate_proj")?,
        weight("up_proj")?,
        weight("down_proj")?,
        backend,
      )?;
      let output = tail.binary(Op::Add, sum, mlp)?;
      outputs.extend([
        ("residual", sum),
        ("post_norm", norm),
        ("mlp", mlp),
        ("output", output),
      ]);
      // Preserve the original ordered diagnostic graph outputs.
      tail.compile(
        &[residual, mixer],
        &outputs.values().copied().collect::<Vec<_>>(),
      )?;
    }
    Ok(Self {
      local_commit,
      feed_forward: tail,
      state,
      normalization,
      batch,
      incoming,
      _storage: storage,
      outputs,
      mixer_width: 0,
      batch_width,
      capacity: config.capacity,
      commit_in_ffn,
      final_attention: layer + 1 == LAYERS && kind == Mixer::Attention,
      readback: Readback::default(),
      position: 0,
    })
  }

  pub fn enable_prefill(
    &mut self,
    ctx: &Context,
    config: &Config,
    block: &Block,
    kernel: Option<&std::rc::Rc<OpenClKernel>>,
  ) -> Result<()> {
    let width = block.width;
    if self.position != 0
      || self.mixer_width != 0
      || !self.commit_in_ffn
      || (width != self.batch_width && !(width == 16 && self.batch_width == 8))
      || (width != 8 && self.shared_residual())
    {
      return Err("incompatible Qwen prefill bindings".into());
    }
    match &mut self.state {
      State::Delta(delta) => delta.enable_prefill(ctx, block, config.hidden, kernel)?,
      State::Attention(attention) => attention.enable_prefill(ctx, config, block)?,
    }
    self.mixer_width = width;
    Ok(())
  }

  fn shared_residual(&self) -> bool {
    self
      .batch
      .as_ref()
      .is_some_and(|b| b.residual_bytes.is_none())
  }

  pub fn output(&self) -> TensorBinding {
    match &self.batch {
      Some(batch) => batch.public.clone(),
      None => self.feed_forward.graph.binding(self.outputs["output"].id),
    }
  }

  pub fn block_output(&self) -> Result<TensorBinding> {
    if self.batch.is_none() {
      return Err("shared residual requires a batched FFN".into());
    }
    Ok(self.feed_forward.graph.binding(self.outputs["output"].id))
  }

  pub fn state_copies(&self) -> Result<Vec<TensorCopyBinding>> {
    match &self.state {
      State::Delta(delta) => Ok(Vec::from(delta.state_copies()?)),
      State::Attention(_) => Ok(Vec::new()),
    }
  }

  pub fn confirm(&mut self) -> Result<()> {
    self.state.confirm()
  }

  pub fn revalidations(&self) -> usize {
    match &self.state {
      State::Delta(_) => 0,
      State::Attention(m) => m.revalidations(),
    }
  }

  pub fn reset(&mut self) -> Result<()> {
    match &mut self.state {
      State::Delta(m) => m.reset()?,
      State::Attention(m) => m.reset(),
    }
    self.position = 0;
    self.readback = Readback::default();
    Ok(())
  }

  fn check_position(&self) -> Result<()> {
    if self.position != self.state.position() {
      return Err("decoder and mixer positions disagree".into());
    }
    Ok(())
  }

  fn mix(&mut self) -> Result<()> {
    if let Some((graph, _)) = &self.normalization {
      graph.graph.run()?;
    }
    match &mut self.state {
      State::Delta(m) => m.step(),
      State::Attention(m) => m.step(),
    }
  }

  pub fn step(&mut self) -> Result<()> {
    self.check_position()?;
    if self.position >= self.capacity {
      return Err("Qwen decoder capacity exhausted".into());
    }
    self.mix()?;
    if let Some(batch) = &mut self.batch {
      batch.prepare_decode(&self.feed_forward.graph)?;
      self.run_batch(1, true, true)?;
    } else {
      self.feed_forward.graph.run()?;
    }
    self.position += 1;
    self.readback = Readback {
      scalar_mixer: true,
      published: true,
    };
    self.check_position()
  }

  fn run_batch(&mut self, count: usize, publish: bool, last: bool) -> Result<Vec<u8>> {
    let batch = self.batch.as_ref().ok_or("missing batched FFN")?;
    let graph = &self.feed_forward.graph;
    batch.upload(graph)?;
    graph.run()?;
    if self.commit_in_ffn && last {
      self.state.confirm()?;
    }
    let hidden = batch.mixer.spec.shape[0];
    let output = read_tensor_region(graph, self.outputs["output"].id, [0, 0], [hidden, count])?;
    if publish {
      let row = &output[output.len() - batch.row_bytes.len()..];
      upload_tensor_region(
        &batch.public.owner,
        batch.public.id,
        [0, 0],
        [hidden, 1],
        row,
      )?;
    }
    Ok(output)
  }

  pub fn prefill(
    &mut self,
    rows: &[u8],
    count: usize,
    publish: bool,
    mode: Mode,
  ) -> Result<Vec<u8>> {
    self.check_position()?;
    let batch = self
      .batch
      .as_ref()
      .ok_or("Qwen prefill requires a batched FFN")?;
    let full = count == self.mixer_width;
    if count == 0
      || (!full && count > self.batch_width)
      || count > self.capacity - self.position
      || rows.len() != count * batch.row_bytes.len()
    {
      return Err("invalid Qwen prefill shape or capacity".into());
    }
    if mode == Mode::FinalAttentionKvOnly
      && (!self.final_attention
        || publish
        || !full
        || count != 16
        || self.batch_width != 16
        || self.shared_residual())
    {
      return Err("KV-only prefill requires unpublished final attention".into());
    }
    let half = mode == Mode::InitialDeltaHalf;
    if half
      && (self.position != 0
        || publish
        || count != 16
        || self.mixer_width != 32
        || self.batch_width != 32
        || self.shared_residual()
        || !matches!(self.state, State::Delta(_)))
    {
      return Err("initial half block requires empty M32 DeltaNet state".into());
    }
    let result = if half {
      let mut padded = vec![0; 2 * rows.len()];
      padded[rows.len()..].copy_from_slice(rows);
      let mut output = self.run_block(&padded, count, publish, mode)?;
      output.split_off(rows.len())
    } else if full {
      self.run_block(rows, count, publish, mode)?
    } else {
      self.run_scalar_rows(rows, count, publish)?
    };
    self.position += count;
    self.check_position()?;
    self.readback = Readback {
      scalar_mixer: !(full || half),
      published: publish,
    };
    Ok(result)
  }

  fn run_block(&mut self, rows: &[u8], count: usize, publish: bool, mode: Mode) -> Result<Vec<u8>> {
    let mut mixed = match &mut self.state {
      State::Delta(m) => m.block(rows, count)?,
      State::Attention(m) => m.block(rows)?,
    };
    if mixed.len() != rows.len() {
      return Err("compiled Qwen mixer output length differs".into());
    }
    if mode == Mode::FinalAttentionKvOnly {
      return Ok(Vec::new());
    }
    let bytes = self
      .batch
      .as_ref()
      .ok_or("missing batched FFN")?
      .mixer_bytes
      .len();
    if mixed.len() % bytes != 0 {
      return Err("FFN width does not divide the Qwen mixer block".into());
    }
    // An M8 FFN may consume an M16 mixer in two slices. Both copy the same next
    // state, which becomes valid only when the final slice has succeeded.
    for offset in (0..mixed.len()).step_by(bytes) {
      let end = offset + bytes;
      let batch = self.batch.as_mut().ok_or("missing batched FFN")?;
      if let Some(residual) = &mut batch.residual_bytes {
        residual.copy_from_slice(&rows[offset..end]);
      }
      batch.mixer_bytes.copy_from_slice(&mixed[offset..end]);
      let last = end == mixed.len();
      let output = self.run_batch(self.batch_width, publish && last, last)?;
      mixed[offset..end].copy_from_slice(&output);
    }
    Ok(mixed)
  }

  fn run_scalar_rows(&mut self, rows: &[u8], count: usize, publish: bool) -> Result<Vec<u8>> {
    let batch = self.batch.as_mut().ok_or("missing batched FFN")?;
    if let Some(residual) = &mut batch.residual_bytes {
      residual.fill(0);
      residual[..rows.len()].copy_from_slice(rows);
    }
    batch.mixer_bytes.fill(0);
    let end = [batch.mixer_row.spec.shape[0], 1];
    let size = batch.row_bytes.len();
    for (row, input) in rows.chunks_exact(size).enumerate() {
      upload_tensor_region(&self.incoming.owner, self.incoming.id, [0, 0], end, input)?;
      self.mix()?;
      let batch = self.batch.as_mut().ok_or("missing batched FFN")?;
      read_tensor_region_into(
        &self.feed_forward.graph,
        batch.mixer_row.id,
        [0, 0],
        end,
        &mut batch.row_bytes,
      )?;
      batch.mixer_bytes[row * size..(row + 1) * size].copy_from_slice(&batch.row_bytes);
      if let Some(local) = &self.local_commit {
        if !self.commit_in_ffn || row + 1 < count {
          local.graph.run()?;
          self.state.confirm()?;
        }
      }
    }
    self.run_batch(count, publish, true)
  }

  pub fn read(&self, field: &str) -> Result<Vec<u8>> {
    if self.position == 0 {
      return Err("decoder has no completed output".into());
    }
    self.readback.check(field)?;
    let binding = match field {
      "normalized" => {
        let (graph, output) = self
          .normalization
          .as_ref()
          .ok_or("fused normalization has no separate output")?;
        graph.graph.binding(output.id)
      }
      "output" => self.output(),
      _ if self.outputs.contains_key(field) => {
        self.feed_forward.graph.binding(self.outputs[field].id)
      }
      _ => {
        return match &self.state {
          State::Delta(m) => m.read(field),
          State::Attention(m) => m.read(field),
        }
      }
    };
    read_tensor(&binding.owner, binding.id, TensorReadback::MappedHost)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn block_prefill_never_reports_stale_scalar_outputs() {
    for scalar_mixer in [true, false] {
      for published in [true, false] {
        let state = Readback {
          scalar_mixer,
          published,
        };
        assert_eq!(state.check("output").is_ok(), published);
        for name in ["mixer", "normalized"] {
          assert_eq!(state.check(name).is_ok(), scalar_mixer);
        }
        assert!(state.check("recurrent").is_ok());
        assert!(state.check("convolution").is_ok());
      }
    }
  }
}
