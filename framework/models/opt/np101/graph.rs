//! Fixed graph construction. NBG nodes remain isolated from ordinary decoder operators.
use super::layer::Layer;
use super::prefill::BlockPrefill;
use super::*;
use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use DataType::{Float16, Float32, Int32};
use LinearBackend::{FullyConnected, MatMul};

#[path = "stages.rs"]
mod stages;

pub(super) struct Binary {
  pub spec: CompiledGraphSpec,
  pub input_order: Vec<usize>,
  pub output_order: Vec<usize>,
  pub current: bool,
}

impl Binary {
  fn sdk_inputs(&self, semantic: &[Tensor]) -> Result<Vec<Tensor>> {
    if self.input_order.len() != semantic.len() {
      return Err("Compiled OPT input count differs".into());
    }
    let mut ordered = semantic.to_vec();
    for (tensor, &index) in semantic.iter().zip(&self.input_order) {
      ordered[index] = *tensor;
    }
    Ok(ordered)
  }

  fn outputs(&self, sdk: &[Tensor]) -> Result<Vec<Tensor>> {
    self
      .output_order
      .iter()
      .map(|&i| {
        sdk
          .get(i)
          .copied()
          .ok_or_else(|| "Compiled OPT port missing".into())
      })
      .collect()
  }
}

#[derive(Default)]
pub(super) struct Package {
  entries: BTreeMap<String, BTreeMap<Option<usize>, Binary>>,
  pub projection: Projection,
}

impl Package {
  pub fn open(root: &Path, request: &GraphRequest, weights: &WeightStore) -> Result<Self> {
    let manifest = Manifest::open(root)?;
    let inventory = weights
      .records()
      .iter()
      .map(|r| (r.name.clone(), r.bytes))
      .collect();
    manifest.validate(root, &request.config, weights.pack_id(), &inventory)?;
    verify_compiled_sdk(&manifest.sdk)?;
    let projection = manifest.resolve(&request.options)?;
    let mut entries = BTreeMap::<String, BTreeMap<Option<usize>, Binary>>::new();
    let mut graphs = manifest.graphs;
    if verify_primary_model_last() {
      graphs.sort_by_key(|g| g.role == "fullgraph");
    }
    for entry in graphs {
      let binary = Binary {
        spec: CompiledGraphSpec::from_entry(&entry, root, weights)?,
        current: entry.current_cache_outputs(),
        input_order: entry.input_order,
        output_order: entry.output_order,
      };
      entries
        .entry(entry.role)
        .or_default()
        .insert(entry.layer, binary);
    }
    Ok(Self {
      entries,
      projection,
    })
  }

  pub fn find(&self, role: &str, layer: Option<usize>) -> Option<&Binary> {
    self.entries.get(role)?.get(&layer)
  }

  pub fn get(&self, role: &str, layer: Option<usize>) -> Result<&Binary> {
    self
      .find(role, layer)
      .ok_or_else(|| format!("Missing OPT {role} at layer {layer:?}").into())
  }
}

pub(super) struct Cache {
  pub owner: Graph,
  pub tensors: Vec<Tensor>,
  pub controls: Option<[Tensor; 2]>,
  pub mapped: Option<MappedSlots>,
}

pub(super) struct MappedSlots {
  pub outputs: Vec<Tensor>,
  pub slot: Vec<u8>,
  pub current: bool,
}

impl Cache {
  fn new(owner: Graph, config: Config, compiled: bool) -> Result<Self> {
    let spec = if compiled {
      TensorSpec::new(Float32, [config.head_dim(), config.capacity, config.heads])
    } else {
      TensorSpec::new(Float16, [config.hidden, config.capacity])
    };
    let control = |spec| -> Result<Tensor> {
      Ok(Tensor {
        id: add_tensor(&owner, spec, false, &[])?,
        spec,
      })
    };
    let controls = if compiled {
      Some([
        control(TensorSpec::new(Int32, [2, config.heads]))?,
        control(TensorSpec::new(Float32, [config.capacity, 1]))?,
      ])
    } else {
      None
    };
    let zeroes = vec![0; spec.bytes()?];
    let mut tensors = Vec::new();
    for _ in 0..2 * config.layers {
      tensors.push(Tensor {
        id: add_tensor(&owner, spec, false, &zeroes)?,
        spec,
      });
    }
    Ok(Self {
      owner,
      tensors,
      controls,
      mapped: None,
    })
  }

  pub fn clear(&self) -> Result<()> {
    let zeroes = vec![0; self.tensors[0].spec.bytes()?];
    for tensor in &self.tensors {
      upload_tensor(&self.owner, tensor.id, &zeroes)?;
    }
    Ok(())
  }

  fn bind(&self, g: &GraphBuilder, tensor: Tensor) -> Result<Tensor> {
    g.bind(&self.owner.binding(tensor.id), tensor.spec)
  }

  fn bind_controls(&self, g: &GraphBuilder) -> Result<[Tensor; 2]> {
    let [indices, mask] = self.controls.ok_or("Missing compiled OPT controls")?;
    Ok([self.bind(g, indices)?, self.bind(g, mask)?])
  }
}

pub(super) struct Output {
  pub selection: Option<GraphBuilder>,
  pub graph: GraphBuilder,
  pub input: Tensor,
  pub logits: Vec<Tensor>,
  pub selected: Tensor,
  pub projected: Option<Tensor>,
}

pub(super) enum Head {
  Own(Output),
  // The M16 bridge writes the fixed M1 head input and owns no logits.
  Shared(GraphBuilder),
}

impl Head {
  pub fn output(&self) -> Result<&Output> {
    match self {
      Self::Own(output) => Ok(output),
      Self::Shared(_) => Err("Use the M1 prediction owner for this OPT block".into()),
    }
  }
}

pub(super) struct Execution {
  pub head: Head,
  pub commit: Option<GraphBuilder>,
  pub stages: VecDeque<(String, GraphBuilder)>,
  pub embedding: Option<GraphBuilder>,
  pub controls: Tensor,
  pub full_position: Option<Tensor>,
  pub prefix: String,
  pub block: usize,
}

// Drop M16 consumers first, then M1, then the cache and shared ordinary weight bank.
pub(super) struct Graphs {
  pub full_prefill: Option<BlockPrefill>,
  pub reset: Option<GraphBuilder>,
  pub prefill: Option<Execution>,
  pub decode: Execution,
  pub cache: Cache,
  pub bank: Option<WeightBank>,
  pub constants: usize,
}

struct Commit {
  graph: GraphBuilder,
  inputs: Vec<Tensor>,
  outputs: Vec<Tensor>,
}

impl Commit {
  fn new(context: &Context, layers: usize) -> Result<Self> {
    Ok(Self {
      graph: GraphBuilder::new(context, 4 * layers, 2 * layers, None)?,
      inputs: Vec::new(),
      outputs: Vec::new(),
    })
  }

  fn push(&mut self, owner: &GraphBuilder, source: Tensor, destination: Tensor) -> Result<()> {
    let source = self.graph.share(owner, source)?;
    let destination = self.graph.share(owner, destination)?;
    self.graph.copy(source, destination)?;
    self.inputs.push(source);
    self.outputs.push(destination);
    Ok(())
  }

  fn finish(self, phase: &Phase<'_>) -> Result<GraphBuilder> {
    phase("setup.kv-commit")?;
    self.graph.compile(&self.inputs, &self.outputs)?;
    Ok(self.graph)
  }
}

pub(super) type Phase<'a> = dyn Fn(&str) -> Result<()> + 'a;

pub(super) struct Build<'a> {
  pub context: &'a Context,
  pub weights: &'a WeightStore,
  pub config: ModelConfig,
  pub options: &'a GraphOptions,
  pub package: &'a Package,
  pub phase: &'a Phase<'a>,
}

impl Build<'_> {
  pub fn build(&self) -> Result<Graphs> {
    let d = self.config.decoder;
    if self.options.kv_transfer == KvTransfer::MappedSlot {
      let (decode, cache, constants) = self.full(None)?;
      let full_prefill = if self.options.block == 16 {
        let _scope = SdkScope::new("role", "block16.storage");
        Some(BlockPrefill::new(self, &cache)?)
      } else {
        None
      };
      return Ok(Graphs {
        full_prefill,
        reset: None,
        prefill: None,
        decode,
        cache,
        bank: None,
        constants,
      });
    }
    let bank = WeightBank::new(self.context)?;
    let storage = Graph::new(self.context, 2 * d.layers + 2, 0)?;
    let variant = self.options.variant;
    let compiled = matches!(
      variant,
      Variant::CompiledDecoder | Variant::CompiledFullgraph
    );
    for layer in 0..d.layers {
      if variant == Variant::MergedKvFc1Split2
        || (variant == Variant::CompiledFfnFinish
          && self.options.block == 16
          && self.package.find("prefill-ffn", Some(layer)).is_none())
      {
        // Preload the largest ordinary matrices before decoder setup reserves SDK resources.
        let matrix = self
          .weights
          .find(&format!("{}fc2.weight", d.prefix(layer)?))?;
        bank.preload(self.weights, matrix, matrix.spec, 0)?;
      }
    }
    let cache = Cache::new(storage, d, compiled)?;
    let (decode, cache, mut constants) = if variant == Variant::CompiledFullgraph {
      self.full(Some(cache))?
    } else {
      let (execution, constants) = self.execution(&bank, &cache, 1, None)?;
      (execution, cache, constants)
    };
    let prefill = if self.options.block != 1 {
      let (execution, extra) = self.execution(&bank, &cache, self.options.block, Some(&decode))?;
      constants += extra;
      Some(execution)
    } else {
      None
    };
    let reset = if compiled || variant == Variant::CompiledFfnFinish {
      let count = cache.tensors.len();
      let g = GraphBuilder::new(self.context, count + 1, count, None)?;
      let spec = cache.tensors[0].spec;
      // One runtime input avoids folding these reset copies into constant tensors.
      let id = add_tensor(&g.graph, spec, false, &vec![0; spec.bytes()?])?;
      let zeros = Tensor { id, spec };
      let mut outputs = Vec::new();
      for &storage in &cache.tensors {
        let output = cache.bind(&g, storage)?;
        g.copy(zeros, output)?;
        outputs.push(output);
      }
      (self.phase)("setup.kv-reset")?;
      g.compile(&[zeros], &outputs)?;
      Some(g)
    } else {
      None
    };
    Ok(Graphs {
      full_prefill: None,
      reset,
      prefill,
      decode,
      cache,
      bank: Some(bank),
      constants,
    })
  }

  fn full(&self, cache: Option<Cache>) -> Result<(Execution, Cache, usize)> {
    let _scope = SdkScope::new("role", "block1.fullgraph");
    let artifact = self.package.get("fullgraph", None)?;
    let spec = &artifact.spec;
    let mapped = cache.is_none();
    let g = GraphBuilder::new(self.context, if mapped { 104 } else { 128 }, 1, None)?;
    let (inputs, sdk_inputs) = if let Some(cache) = &cache {
      let mut inputs = vec![
        g.tensor(spec.inputs[artifact.input_order[0]])?,
        g.tensor(spec.inputs[artifact.input_order[1]])?,
      ];
      inputs.extend(cache.bind_controls(&g)?);
      for &tensor in &cache.tensors {
        inputs.push(cache.bind(&g, tensor)?);
      }
      let sdk_inputs = artifact.sdk_inputs(&inputs)?;
      (inputs, sdk_inputs)
    } else {
      // Mapped fullgraph Verify uses the SDK port order, including its public inputs.
      let sdk_inputs = spec
        .inputs
        .iter()
        .map(|&s| g.tensor(s))
        .collect::<Result<Vec<_>>>()?;
      let inputs = artifact
        .input_order
        .iter()
        .map(|&i| sdk_inputs[i])
        .collect::<Vec<_>>();
      (inputs, sdk_inputs)
    };
    let sdk_outputs = g.compiled(spec, &sdk_inputs, &[])?;
    let outputs = artifact.outputs(&sdk_outputs)?;
    (self.phase)("setup.fullgraph")?;
    if mapped {
      g.compile(&sdk_inputs, &sdk_outputs)?;
    } else {
      g.compile(&inputs, &outputs)?;
    }
    let (cache, commit) = if let Some(cache) = cache {
      let mut commit = Commit::new(self.context, self.config.decoder.layers)?;
      for (&source, &dest) in outputs[2..].iter().zip(&inputs[4..]) {
        commit.push(&g, source, dest)?;
      }
      (cache, Some(commit.finish(self.phase)?))
    } else {
      let cache = Cache {
        owner: g.graph.clone(),
        tensors: inputs[4..].to_vec(),
        controls: Some([inputs[2], inputs[3]]),
        mapped: Some(MappedSlots {
          outputs: outputs[2..].to_vec(),
          slot: Vec::new(),
          current: artifact.current,
        }),
      };
      cache.clear()?;
      (cache, None)
    };
    let head = Head::Own(Output {
      graph: g,
      input: inputs[0],
      logits: vec![outputs[0]],
      selected: outputs[1],
      selection: None,
      projected: None,
    });
    let execution = Execution {
      head,
      commit,
      stages: VecDeque::new(),
      embedding: None,
      controls: inputs[0],
      full_position: Some(inputs[1]),
      prefix: "block1".into(),
      block: 1,
    };
    Ok((execution, cache, spec.constant_bytes))
  }

  fn table(&self, g: &GraphBuilder, rows: usize) -> Result<Vec<Tensor>> {
    let c = self.config;
    let record = self.weights.find("decoder.embed_tokens.weight")?;
    (0..c.vocabulary)
      .step_by(rows)
      .map(|first| {
        let spec = TensorSpec::new(Float16, [c.embedding, rows.min(c.vocabulary - first)]);
        g.weight_chunk(self.weights, record, spec, first * c.embedding * 2)
      })
      .collect()
  }

  pub fn embedding(
    &self,
    bank: &WeightBank,
    block: usize,
    version: Option<[u32; 3]>,
  ) -> Result<(GraphBuilder, Tensor, Tensor)> {
    let g = GraphBuilder::new(self.context, 512, 256, Some(bank))?;
    if let Some(version) = version {
      g.graph.set_version(version)?;
    }
    let controls = g.tensor(TensorSpec::new(Int32, [2 * block + 1]))?;
    let token = g.slice(controls, [0], [block])?;
    let position = g.slice(controls, [block], [block])?;
    let rows = if version.is_some() {
      prefill_embedding_block_rows(self.config.block_rows)
    } else {
      g.slice(controls, [2 * block], [1])?;
      self.config.block_rows
    };
    let lookup = lookup_blocks(&g, &self.table(&g, rows)?, token)?;
    let projection = self.weights.find("decoder.project_in.weight")?;
    let projected = if version.is_some() {
      g.fully_connected(
        lookup,
        g.weight(self.weights, projection, projection.spec)?,
        true,
        None,
      )?
    } else {
      g.project(lookup, self.weights, projection, MatMul)?
    };
    let record = self.weights.find("decoder.embed_positions.weight")?;
    let table = g.weight(self.weights, record, record.spec)?;
    let position = g.binary(
      Op::Add,
      position,
      g.integer(self.config.position_offset as i32)?,
    )?;
    let hidden = g.binary(Op::Add, projected, g.gather(table, position, 1)?)?;
    Ok((g, controls, hidden))
  }
}
