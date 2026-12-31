//! Synchronous graph execution. Advance the logical prefix only after all KV commits.
use super::graph::{Build, Cache, Execution, Graphs, Head, Output};
use super::*;
use specferry_inference::session::{prefill_replay_tokens, Executor};
use std::time::Instant;

impl Cache {
  fn commit_slot(&mut self, position: usize) -> Result<()> {
    let Some(mapped) = &mut self.mapped else {
      return Ok(());
    };
    let _scope = SdkScope::new("role", "block1.kv-commit-mapped-slot");
    let spec = self.tensors[0].spec;
    let start = |slot| [0, slot, 0];
    let end = |slot| [spec.shape[0], slot + 1, spec.shape[2]];
    let (from, to) = kv_transfer_slots(mapped.current, position, spec.shape[1])?;
    for (source, destination) in mapped.outputs.iter().zip(&self.tensors) {
      read_tensor_region_into(
        &self.owner,
        source.id,
        start(from),
        end(from),
        &mut mapped.slot,
      )?;
      upload_tensor_region(
        &self.owner,
        destination.id,
        start(to),
        end(to),
        &mapped.slot,
      )?;
    }
    Ok(())
  }
}

impl Execution {
  fn forward(
    &self,
    cache: &mut Cache,
    tokens: &[u32],
    position: usize,
    head: bool,
    decode: &Execution,
  ) -> Result<()> {
    let prefix = &self.prefix;
    {
      let _scope = SdkScope::new("role", &format!("{prefix}.controls"));
      if let Some(pos) = self.full_position {
        let graph = &self.head.output()?.graph.graph;
        upload_tensor(graph, self.controls.id, &tokens[0].to_le_bytes())?;
        upload_tensor(graph, pos.id, &(position as i32).to_le_bytes())?;
      } else {
        let entry = self.embedding.as_ref().ok_or("Missing OPT entry graph")?;
        upload_tensor(
          &entry.graph,
          self.controls.id,
          &control_bytes(tokens, position),
        )?;
      }
    }
    if let Some([indices, mask]) = cache.controls {
      let _scope = SdkScope::new("role", &format!("{prefix}.compiled-controls"));
      let ids = kv_indices(indices.spec.shape[1], position);
      upload_tensor(&cache.owner, indices.id, &ids)?;
      upload_tensor(
        &cache.owner,
        mask.id,
        &attention_mask(mask.spec.shape[0], position, 1),
      )?;
    }
    if let Some(embedding) = &self.embedding {
      run(embedding, &format!("{prefix}.embedding"))?;
    } else {
      run(&self.head.output()?.graph, &format!("{prefix}.fullgraph"))?;
    }
    for (role, graph) in self.stages.iter().rev() {
      run(graph, role)?;
    }
    if let Some(commit) = &self.commit {
      run(commit, &format!("{prefix}.kv-commit"))?;
    } else {
      cache.commit_slot(position)?;
    }
    if head && self.full_position.is_none() {
      let prediction = match &self.head {
        Head::Own(output) => {
          run(&output.graph, &format!("{prefix}.head"))?;
          output
        }
        Head::Shared(bridge) => {
          run(bridge, &format!("{prefix}.head"))?;
          let owner = decode.head.output()?;
          run(&owner.graph, &format!("{prefix}.shared-head"))?;
          owner
        }
      };
      if let Some(selection) = &prediction.selection {
        run(selection, &format!("{prefix}.selection"))?;
      }
    }
    Ok(())
  }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Counts {
  pub decode: usize,
  pub prefill: usize,
  pub heads: usize,
}

impl Counts {
  pub fn launches(self) -> usize {
    self.decode + self.prefill
  }

  pub fn since(self, before: Self) -> Self {
    Self {
      decode: self.decode - before.decode,
      prefill: self.prefill - before.prefill,
      heads: self.heads - before.heads,
    }
  }
}

pub(super) struct Partitioned {
  graphs: Option<Graphs>,
  config: ModelConfig,
  options: GraphOptions,
  projection: Projection,
  position: usize,
  prediction_block: Option<usize>,
  failed: bool,
  single_seconds: f64,
  block_seconds: f64,
  pub counts: Counts,
}

impl Partitioned {
  pub fn new(build: &Build<'_>) -> Result<Self> {
    Ok(Self {
      graphs: Some(build.build()?),
      config: build.config,
      options: build.options.clone(),
      projection: build.package.projection,
      position: 0,
      prediction_block: None,
      failed: false,
      single_seconds: 0.0,
      block_seconds: 0.0,
      counts: Counts::default(),
    })
  }

  pub fn close(&mut self) {
    self.prediction_block = None;
    self.graphs = None;
  }

  fn live(&self) -> Result<&Graphs> {
    if self.failed {
      return Err("Partial OPT execution failure requires reconstruction".into());
    }
    self
      .graphs
      .as_ref()
      .ok_or_else(|| "Closed OPT model".into())
  }

  pub fn position(&self) -> usize {
    self.position
  }

  pub fn weight_bytes(&self) -> Result<usize> {
    let g = self.live()?;
    Ok(
      g.constants
        + g.bank.as_ref().map_or(0, WeightBank::payload_bytes)
        + g.full_prefill.as_ref().map_or(0, |p| p.weight_bytes()),
    )
  }

  pub fn reset_uploads(&self) -> Result<usize> {
    let g = self.live()?;
    Ok(if g.reset.is_some() {
      0
    } else {
      g.cache.tensors.len()
    })
  }

  pub fn cache_spec(&self) -> Result<TensorSpec> {
    let dtype = self.live()?.cache.tensors[0].spec.dtype;
    let d = self.config.decoder;
    Ok(TensorSpec::new(dtype, [d.head_dim(), d.capacity, d.heads]))
  }

  fn append(&mut self, tokens: &[u32], head: bool) -> Result<()> {
    self.live()?;
    let block = tokens.len();
    if block == 0 || (block != 1 && block != self.options.block) || self.position % block != 0 {
      return Err("OPT append differs from fixed block geometry".into());
    }
    if block > self.config.decoder.capacity - self.position {
      return Err("OPT KV capacity exhausted".into());
    }
    for &token in tokens {
      self.config.validate_token(token)?;
    }
    self.failed = true;
    self.prediction_block = None;
    let graphs = self.graphs.as_mut().ok_or("Closed OPT model")?;
    let headless = block != 1 && graphs.full_prefill.is_some();
    let ran_head = !headless && (head || self.options.variant == Variant::CompiledFullgraph);
    if headless {
      graphs
        .full_prefill
        .as_mut()
        .ok_or("Missing OPT M16 chain")?
        .consume(tokens, self.position)?;
    } else {
      let _phase = SdkScope::new("phase", &format!("token.position.{}", self.position));
      let execution = if block == 1 {
        &graphs.decode
      } else {
        graphs.prefill.as_ref().ok_or("Missing OPT prefill chain")?
      };
      if execution.block != block {
        return Err("OPT block width mismatch".into());
      }
      execution.forward(
        &mut graphs.cache,
        tokens,
        self.position,
        ran_head,
        &graphs.decode,
      )?;
    }
    self.position += block;
    if block == 1 {
      self.counts.decode += 1;
    } else {
      self.counts.prefill += 1;
    }
    if ran_head {
      self.counts.heads += 1;
      self.prediction_block = Some(block);
    }
    self.failed = false;
    Ok(())
  }

  fn prediction(&self) -> Result<&Output> {
    let g = self.live()?;
    let width = self.prediction_block.ok_or("No OPT prediction available")?;
    if width != 1 {
      let prefill = g.prefill.as_ref().ok_or("Missing OPT prefill head")?;
      if let Head::Own(output) = &prefill.head {
        return Ok(output);
      }
    }
    g.decode.head.output()
  }

  pub fn read_output(&self, name: &str, method: TensorReadback) -> Result<Vec<u8>> {
    let output = self.prediction()?;
    let graph = &output.graph.graph;
    match name {
      "projected" => {
        let t = output
          .projected
          .ok_or("NBG head does not expose a projection")?;
        read_tensor(graph, t.id, method)
      }
      "selected" => {
        let owner = output.selection.as_ref().unwrap_or(&output.graph);
        read_tensor(&owner.graph, output.selected.id, method)
      }
      "logits" => {
        let mut result = Vec::with_capacity(self.config.vocabulary * 2);
        for part in &output.logits {
          result.extend(read_tensor(graph, part.id, method)?);
        }
        if result.len() != self.config.vocabulary * 2 {
          return Err("Unexpected OPT logit length".into());
        }
        Ok(result)
      }
      _ => Err("Unknown OPT output".into()),
    }
  }

  pub fn read_cache(&self, layer: usize, values: bool, method: TensorReadback) -> Result<Vec<u8>> {
    let cache = &self.live()?.cache;
    if layer >= self.config.decoder.layers {
      return Err("OPT cache layer out of range".into());
    }
    let tensor = cache.tensors[2 * layer + usize::from(values)];
    let packed = read_tensor(&cache.owner, tensor.id, method)?;
    let spec = self.cache_spec()?;
    if packed.len() != spec.bytes()? {
      return Err("Unexpected OPT cache length".into());
    }
    if tensor.spec == spec {
      return Ok(packed);
    }
    unpack_merged(&packed, spec)
  }
}

pub(super) fn unpack_merged(packed: &[u8], spec: TensorSpec) -> Result<Vec<u8>> {
  if spec.dtype != DataType::Float16 || spec.shape.len() != 3 || packed.len() != spec.bytes()? {
    return Err("Invalid merged OPT KV tensor".into());
  }
  let row = spec.shape[0] * 2;
  let capacity = spec.shape[1];
  let heads = spec.shape[2];
  let mut result = vec![0; packed.len()];
  for slot in 0..capacity {
    for head in 0..heads {
      let from = (slot * heads + head) * row;
      let to = (head * capacity + slot) * row;
      result[to..to + row].copy_from_slice(&packed[from..from + row]);
    }
  }
  Ok(result)
}

impl Executor for Partitioned {
  fn consume(&mut self, id: u32) -> Result<()> {
    self.append(&[id], true)
  }

  fn predict(&mut self) -> Result<u32> {
    let block = self.prediction_block.ok_or("No OPT prediction available")?;
    let _scope = SdkScope::new("role", &format!("block{block}.selection"));
    // Never silently switch to an SDK copy if mapped INT32 readback fails.
    let result = (|| {
      let bytes = self.read_output("selected", TensorReadback::MappedHost)?;
      let id = u32::from_le_bytes(
        bytes
          .try_into()
          .map_err(|_| "Expected one INT32 OPT token")?,
      );
      self.config.validate_token(id)?;
      Ok(id)
    })();
    if result.is_err() {
      self.failed = true;
    }
    result
  }

  fn reset(&mut self) -> Result<()> {
    self.live()?;
    let _scope = SdkScope::new("role", "kv-reset");
    self.prediction_block = None;
    self.failed = true;
    let g = self.graphs.as_ref().ok_or("Closed OPT model")?;
    if self.position != 0 {
      if let Some(reset) = &g.reset {
        run(reset, "kv-reset")?;
      } else {
        g.cache.clear()?;
      }
    }
    self.position = 0;
    self.failed = false;
    Ok(())
  }

  fn prefill(&mut self, tokens: &[u32]) -> Result<()> {
    self.live()?;
    for (offset, count) in self.options.prompt_chunks(tokens.len(), self.position)? {
      let head =
        self.options.prefill_head == PrefillHead::EveryToken || offset + count == tokens.len();
      let start = Instant::now();
      self.append(&tokens[offset..offset + count], head)?;
      if !head && self.options.block > 1 {
        let elapsed = start.elapsed().as_secs_f64();
        // Conservative extrema keep a slow first scalar step from biasing replay selection.
        if count != 1 {
          self.block_seconds = self.block_seconds.max(elapsed);
        } else if self.single_seconds == 0.0 || elapsed < self.single_seconds {
          self.single_seconds = elapsed;
        }
      }
    }
    Ok(())
  }

  fn prepare_prefill(&mut self, prefix: usize, appended: usize) -> Result<usize> {
    self.live()?;
    if self.options.kv_transfer == KvTransfer::MappedSlot || self.position != prefix {
      return Err("OPT history position or transfer mode does not permit continuation".into());
    }
    if self.options.block != 16
      || self.options.variant != Variant::CompiledFfnFinish
      || self.projection != Projection::Nbg
    {
      return Ok(0);
    }
    let replay = prefill_replay_tokens(
      prefix,
      appended,
      16,
      self.single_seconds,
      self.block_seconds,
    )?;
    // Causal masks hide future positions until the partial block has been overwritten.
    self.position -= replay;
    self.prediction_block = None;
    Ok(replay)
  }
}
