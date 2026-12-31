//! Headless M16 writes the same KV input storage as mapped M1.
use super::graph::{Binary, Build, Cache};
use super::layer::Layer;
use super::*;
use std::collections::VecDeque;

const WIDTH: usize = 16;

struct Stage {
  graph: GraphBuilder,
  role: String,
  cache: Option<(usize, [Tensor; 2])>,
}

pub(super) struct BlockPrefill {
  stages: VecDeque<Stage>,
  cache: Graph,
  bank: WeightBank,
  storage: Vec<Tensor>,
  controls: Tensor,
  block_index: Tensor,
  mask: Tensor,
  reuse: bool,
  readback: Vec<u8>,
  constants: usize,
}

fn projection_spec(matrix: &WeightRecord, pointwise: bool) -> TensorSpec {
  if pointwise {
    TensorSpec::new(
      DataType::Float16,
      [1, 1, matrix.spec.shape[0], matrix.spec.shape[1]],
    )
  } else {
    matrix.spec
  }
}

fn projection(
  g: &GraphBuilder,
  layer: &Layer<'_>,
  input: Tensor,
  name: &str,
  pointwise: bool,
) -> Result<Tensor> {
  let matrix = layer.weight(&format!("{name}.weight"))?;
  let bias = layer.weight(&format!("{name}.bias"))?;
  // The bank key includes shape. Match the preloaded 4D view for the 1x1 kernel.
  let kernel = g.weight_chunk(layer.weights, matrix, projection_spec(matrix, pointwise), 0)?;
  let projected = if pointwise {
    g.batch_pointwise_projection(input, kernel)?
  } else {
    g.fully_connected(input, kernel, true, None)?
  };
  g.binary(
    Op::Add,
    projected,
    g.weight(layer.weights, bias, bias.spec)?,
  )
}

fn artifact<'a>(build: &'a Build<'_>, index: usize) -> Result<(&'a Binary, bool)> {
  if let Some(full) = build.package.find("prefill-decoder", Some(index)) {
    Ok((full, true))
  } else {
    Ok((build.package.get("prefill-attention", Some(index))?, false))
  }
}

impl BlockPrefill {
  pub fn new(build: &Build<'_>, shared: &Cache) -> Result<Self> {
    let d = build.config.decoder;
    let bank = WeightBank::new(build.context)?;
    let cache = Graph::new(build.context, 2 * d.layers + 4, 0)?;
    let reuse = reuse_prefill_cache_outputs();
    let pointwise = pointwise_prefill_layers();
    for index in 0..d.layers {
      if !artifact(build, index)?.1 {
        let _scope = SdkScope::new("role", "block16.preload");
        let layer = Layer::new(build.weights, d, index)?;
        let matrix = layer.weight("fc2.weight")?;
        bank.preload(
          build.weights,
          matrix,
          projection_spec(matrix, index < pointwise),
          0,
        )?;
      }
    }
    let first = &artifact(build, 0)?.0.spec;
    let state = first.inputs[1];
    if shared.tensors.len() != 2 * d.layers || shared.tensors.iter().any(|t| t.spec != state) {
      return Err("M16 state differs from the M1 KV contract".into());
    }
    let mut storage = Vec::new();
    for tensor in &shared.tensors {
      let _scope = SdkScope::new("role", "block16.cache-bindings");
      let id = bind_tensor(&shared.owner.binding(tensor.id), &cache, state)?;
      storage.push(Tensor { id, spec: state });
    }
    let allocate = |spec| -> Result<Tensor> {
      Ok(Tensor {
        id: add_tensor(&cache, spec, false, &[])?,
        spec,
      })
    };
    let scratch = if reuse {
      Some([allocate(state)?, allocate(state)?])
    } else {
      None
    };
    let block_index = allocate(first.inputs[3])?;
    let mask = allocate(first.inputs[4])?;
    let mut stages = VecDeque::<Stage>::new();
    let compile = |role: &str,
                   graph: GraphBuilder,
                   inputs: &[Tensor],
                   outputs: &[Tensor],
                   cache: Option<(usize, [Tensor; 2])>|
     -> Result<Stage> {
      let name = format!("block16.{role}");
      let _scope = SdkScope::new("role", &name);
      (build.phase)(&format!("setup.prefill16.{role}"))?;
      graph
        .compile(inputs, outputs)
        .map_err(|e| format!("OPT M16 {role} setup: {e}"))?;
      Ok(Stage {
        graph,
        role: name,
        cache,
      })
    };
    let (entry, controls, mut hidden) = {
      let _scope = SdkScope::new("role", "block16.embedding");
      build.embedding(&bank, WIDTH, Some(first.graph_version))?
    };
    stages.push_front(compile("embedding", entry, &[controls], &[hidden], None)?);
    let mut constants = 0;
    for index in 0..d.layers {
      let (binary, full) = artifact(build, index)?;
      let role = format!(
        "decoder.{index}.{}",
        if full { "compiled" } else { "attention" }
      );
      let _scope = SdkScope::new("role", &format!("block16.{role}"));
      let graph = GraphBuilder::new(build.context, 8, 1, None)?;
      let bind = |t: Tensor| graph.bind(&cache.binding(t.id), t.spec);
      let inputs = [
        graph.share(&stages[0].graph, hidden)?,
        bind(storage[2 * index])?,
        bind(storage[2 * index + 1])?,
        bind(block_index)?,
        bind(mask)?,
      ];
      let bindings = if let Some([k, v]) = scratch {
        vec![graph.tensor(binary.spec.outputs[0])?, bind(k)?, bind(v)?]
      } else {
        Vec::new()
      };
      let outputs = graph.compiled(&binary.spec, &inputs, &bindings)?;
      hidden = outputs[0];
      let pair = Some((index, [outputs[1], outputs[2]]));
      stages.push_front(compile(&role, graph, &inputs, &outputs, pair)?);
      constants += binary.spec.constant_bytes;
      if full {
        continue;
      }
      let role = format!("decoder.{index}.ordinary_ffn");
      let _scope = SdkScope::new("role", &format!("block16.{role}"));
      let g = GraphBuilder::new(build.context, 128, 64, Some(&bank))?;
      g.graph.set_version(binary.spec.graph_version)?;
      let normalized = g.share(&stages[0].graph, hidden)?;
      let layer = Layer::new(build.weights, d, index)?;
      let fc1 = projection(&g, &layer, normalized, "fc1", index < pointwise)?;
      let activation = g.unary(Op::Relu, fc1, DataType::Float16)?;
      let fc2 = projection(&g, &layer, activation, "fc2", index < pointwise)?;
      hidden = layer.ffn_finish(&g, normalized, fc2)?.1;
      stages.push_front(compile(&role, g, &[normalized], &[hidden], None)?);
    }
    Ok(Self {
      stages,
      cache,
      bank,
      storage,
      controls,
      block_index,
      mask,
      reuse,
      readback: Vec::new(),
      constants,
    })
  }

  pub fn weight_bytes(&self) -> usize {
    self.constants + self.bank.payload_bytes()
  }

  pub fn consume(&mut self, tokens: &[u32], position: usize) -> Result<()> {
    let capacity = self.mask.spec.shape[0];
    if tokens.len() != WIDTH || position % WIDTH != 0 || position + WIDTH >= capacity {
      return Err("Headless OPT M16 needs a full block and one M1 tail slot".into());
    }
    let _phase = SdkScope::new("phase", &format!("prefill.position.{position}"));
    {
      let _scope = SdkScope::new("role", "block16.controls");
      let graph = &self
        .stages
        .back()
        .ok_or("Missing OPT M16 embedding")?
        .graph
        .graph;
      upload_tensor_region(
        graph,
        self.controls.id,
        [0],
        [2 * WIDTH + 1],
        &control_bytes(tokens, position),
      )?;
    }
    let index = ((position / WIDTH) as i32).to_le_bytes();
    upload_tensor_region(&self.cache, self.block_index.id, [0], [1], &index)?;
    let mask = attention_mask(capacity, position, WIDTH);
    upload_tensor_region(&self.cache, self.mask.id, [0, 0], [capacity, WIDTH], &mask)?;
    let mut commit = |stage: &Stage| -> Result<()> {
      let Some((layer, pair)) = stage.cache else {
        return Ok(());
      };
      let _scope = SdkScope::new("role", "block16.kv-commit");
      let start = [0, position, 0];
      let end = [
        pair[0].spec.shape[0],
        position + WIDTH,
        pair[0].spec.shape[2],
      ];
      for (i, t) in pair.iter().enumerate() {
        read_tensor_region_into(&stage.graph.graph, t.id, start, end, &mut self.readback)?;
        upload_tensor_region(
          &self.cache,
          self.storage[2 * layer + i].id,
          start,
          end,
          &self.readback,
        )?;
      }
      Ok(())
    };
    for stage in self.stages.iter().rev() {
      run(&stage.graph, &stage.role)?;
      // Shared scratch must be drained before the next producer overwrites it.
      if self.reuse {
        commit(stage)?;
      }
    }
    if !self.reuse {
      for stage in self.stages.iter().rev() {
        commit(stage)?;
      }
    }
    Ok(())
  }
}
