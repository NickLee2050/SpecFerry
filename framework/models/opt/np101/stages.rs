use super::*;

struct Bound {
  binding: TensorBinding,
  spec: TensorSpec,
}

impl Bound {
  fn new(g: &GraphBuilder, t: Tensor) -> Self {
    Self {
      binding: g.graph.binding(t.id),
      spec: t.spec,
    }
  }

  fn bind(&self, g: &GraphBuilder) -> Result<Tensor> {
    g.bind(&self.binding, self.spec)
  }
}

struct Stages<'a, 'b> {
  build: &'a Build<'b>,
  cache: &'a Cache,
  bank: &'a WeightBank,
  block: usize,
  prefix: String,
  setup: String,
  graphs: VecDeque<(String, GraphBuilder)>,
  constants: usize,
}

impl Stages<'_, '_> {
  fn compile(
    &self,
    role: &str,
    g: &GraphBuilder,
    inputs: &[Tensor],
    outputs: &[Tensor],
  ) -> Result<()> {
    (self.build.phase)(&format!("setup.{}{role}", self.setup))?;
    g.compile(inputs, outputs)
      .map_err(|e| format!("OPT {role} setup: {e}").into())
  }

  fn keep(
    &mut self,
    index: usize,
    name: &str,
    g: GraphBuilder,
    inputs: &[Tensor],
    outputs: &[Tensor],
  ) -> Result<Bound> {
    let role = format!("{index}{name}");
    self.compile(&format!("layer.{role}"), &g, inputs, outputs)?;
    let next = Bound::new(&g, outputs[0]);
    self
      .graphs
      .push_front((format!("{}.decoder.{role}", self.prefix), g));
    Ok(next)
  }

  fn append(
    &self,
    g: &GraphBuilder,
    column: Tensor,
    storage: Tensor,
    slot: Tensor,
  ) -> Result<Tensor> {
    let d = self.build.config.decoder;
    let mut bound = self.cache.bind(g, storage)?;
    let mut value = column;
    if self.block != 1 {
      let width = d.hidden * self.block;
      // The fixed alias shares the original writable backing before Verify.
      bound = storage_reshape(g, bound, [width, d.capacity / self.block])?;
      value = g.reshape(column, [width, 1])?;
    }
    indexed_append(g, value, slot, bound)
  }

  fn attention(
    &mut self,
    layer: &Layer<'_>,
    index: usize,
    g: &GraphBuilder,
    hidden: Tensor,
    controls: Tensor,
    provided: Option<[Tensor; 3]>,
  ) -> Result<Tensor> {
    let d = layer.config;
    let block = self.block;
    let slot = g.slice(controls, [2 * block], [1])?;
    let position = g.slice(controls, [block], [block])?;
    let limit = g.binary(Op::Add, position, g.integer(1)?)?;
    let [query, key, value] = if let Some(qkv) = provided {
      qkv
    } else {
      let backend = if self.block == 1 && self.build.options.variant == Variant::CompiledFfnFinish {
        self.constants += 3 * d.hidden * d.hidden * 2;
        FullyConnected
      } else {
        MatMul
      };
      layer.projections(g, hidden, backend)?
    };
    let key = self.append(g, key, self.cache.tensors[2 * index], slot)?;
    let value = self.append(g, value, self.cache.tensors[2 * index + 1], slot)?;
    // These are graph nodes after the write, not storage aliases. Attention must observe the write.
    let shape = [d.head_dim(), d.heads, d.capacity];
    let keys = g.permute(g.reshape(key, shape)?, [0, 2, 1])?;
    let values = g.permute(g.reshape(value, shape)?, [0, 2, 1])?;
    let query = if block == 1 {
      g.reshape(query, [d.head_dim(), 1, d.heads])?
    } else {
      g.permute(g.reshape(query, [d.head_dim(), d.heads, block])?, [0, 2, 1])?
    };
    let mut mixed = attention_core(g, query, keys, values, limit, 1.0)?.attended;
    if block != 1 {
      mixed = g.permute(g.reshape(mixed, [d.head_dim(), block, d.heads])?, [0, 2, 1])?;
    }
    g.reshape(mixed, [d.hidden, block])
  }

  fn compiled_decoder(
    &mut self,
    index: usize,
    previous: &Bound,
    commit: &mut Commit,
  ) -> Result<Bound> {
    let build = self.build;
    let graph = GraphBuilder::new(build.context, 16, 1, Some(self.bank))?;
    let binary = build.package.get("decoder", Some(index))?;
    let mut inputs = vec![previous.bind(&graph)?];
    for &storage in &self.cache.tensors[2 * index..2 * index + 2] {
      inputs.push(self.cache.bind(&graph, storage)?);
    }
    inputs.extend(self.cache.bind_controls(&graph)?);
    let sdk_outputs = graph.compiled(&binary.spec, &binary.sdk_inputs(&inputs)?, &[])?;
    let outputs = binary.outputs(&sdk_outputs)?;
    self.compile(&format!("layer.{index}"), &graph, &inputs, &outputs)?;
    for i in [1, 2] {
      commit.push(&graph, outputs[i], inputs[i])?;
    }
    self.constants += binary.spec.constant_bytes;
    let next = Bound::new(&graph, outputs[0]);
    self
      .graphs
      .push_front((format!("{}.decoder.{index}.compiled", self.prefix), graph));
    Ok(next)
  }

  fn mixed_decoder(
    &mut self,
    layer: &Layer<'_>,
    index: usize,
    previous: &Bound,
    g: GraphBuilder,
    hidden: Tensor,
    controls: Tensor,
  ) -> Result<Bound> {
    let build = self.build;
    let package = build.package;
    let m1 = package.get("ffn-finish", Some(index))?;
    let mlp = if self.block == 1 {
      Some(m1)
    } else {
      package.find("prefill-ffn", Some(index))
    };
    let version = mlp.unwrap_or(m1).spec.graph_version;
    g.graph.set_version(version)?;
    let mut inputs = vec![hidden, controls];
    let qkv = if self.block == 1 && package.projection.compiled_query() {
      let binary = package.get("qkv", Some(index))?;
      let graph = GraphBuilder::new(build.context, 8, 1, None)?;
      let input = previous.bind(&graph)?;
      // NBG node ports follow the SDK permutation, public outputs retain Q/K/V order.
      let outputs = binary.outputs(&graph.compiled(&binary.spec, &[input], &[])?)?;
      self.keep(index, ".qkv", graph, &[input], &outputs)?;
      let owner = &self.graphs[0].1;
      let projected = [
        g.share(owner, outputs[0])?,
        g.share(owner, outputs[1])?,
        g.share(owner, outputs[2])?,
      ];
      inputs.extend(projected);
      self.constants += binary.spec.constant_bytes;
      Some(projected)
    } else {
      None
    };
    let attended = self.attention(layer, index, &g, hidden, controls, qkv)?;
    let normalized = if self.block == 1 && package.projection.compiled_output() {
      let attended = self.keep(index, ".attention", g, &inputs, &[attended])?;
      let binary = package.get("out", Some(index))?;
      let out = GraphBuilder::new(build.context, 8, 1, None)?;
      let input = attended.bind(&out)?;
      let mixer = out.compiled(&binary.spec, &[input], &[])?[0];
      let mixer = self.keep(index, ".out_proj", out, &[input], &[mixer])?;
      self.constants += binary.spec.constant_bytes;
      let finish = GraphBuilder::new(build.context, 128, 64, Some(self.bank))?;
      finish.graph.set_version(version)?;
      let hidden = previous.bind(&finish)?;
      let mixer = mixer.bind(&finish)?;
      let (_, normalized) = layer.attention_finish(&finish, hidden, mixer)?;
      self.keep(
        index,
        ".attention_finish",
        finish,
        &[hidden, mixer],
        &[normalized],
      )?
    } else {
      let backend = if self.block == 1 {
        self.constants += layer.config.hidden * layer.config.hidden * 2;
        FullyConnected
      } else {
        MatMul
      };
      let mixer = layer.output_projection(&g, attended, backend)?;
      let (_, normalized) = layer.attention_finish(&g, hidden, mixer)?;
      self.keep(index, ".attention", g, &inputs, &[normalized])?
    };
    // SDK v105 rejects mixed ordinary/NBG nodes. Keep both sides of the boundary resident.
    let Some(mlp) = mlp else {
      let ordinary = GraphBuilder::new(build.context, 128, 64, Some(self.bank))?;
      ordinary.graph.set_version(version)?;
      let input = normalized.bind(&ordinary)?;
      let output = layer.feed_forward(&ordinary, input, true)?[4];
      return self.keep(index, ".ordinary_ffn_finish", ordinary, &[input], &[output]);
    };
    let graph = GraphBuilder::new(build.context, 16, 8, None)?;
    let input = normalized.bind(&graph)?;
    let output = graph.compiled(&mlp.spec, &[input], &[])?[0];
    self.constants += mlp.spec.constant_bytes;
    if self.block == 1 {
      return self.keep(index, ".ffn_finish", graph, &[input], &[output]);
    }
    let output = self.keep(index, ".ffn", graph, &[input], &[output])?;
    let finish = GraphBuilder::new(build.context, 128, 64, Some(self.bank))?;
    finish.graph.set_version(version)?;
    let residual = normalized.bind(&finish)?;
    let hidden = output.bind(&finish)?;
    let (_, result) = layer.ffn_finish(&finish, residual, hidden)?;
    self.keep(index, ".residual", finish, &[residual, hidden], &[result])
  }

  fn head(&mut self, previous: &Bound, decode: Option<&Execution>) -> Result<Head> {
    let b = self.build;
    let g = GraphBuilder::new(b.context, 512, 256, Some(self.bank))?;
    let shared = previous.bind(&g)?;
    let hidden = if self.block == 1 {
      shared
    } else {
      g.slice(shared, [0, self.block - 1], [b.config.decoder.hidden, 1])?
    };
    if let Some(binary) = b.package.find("head", None) {
      if let Some(decode) = decode {
        let owner = decode.head.output()?;
        let destination = g.share(&owner.graph, owner.input)?;
        g.copy(hidden, destination)?;
        self.compile("head-bridge", &g, &[shared], &[destination])?;
        return Ok(Head::Shared(g));
      }
      let logits = g.compiled(&binary.spec, &[hidden], &[])?;
      self.compile("head-projection", &g, &[shared], &logits)?;
      let selection = GraphBuilder::new(b.context, 16, 8, None)?;
      let input = selection.share(&g, logits[0])?;
      let selected = selection.argmax(input, 0)?;
      self.compile("selection", &selection, &[input], &[selected])?;
      self.constants += binary.spec.constant_bytes;
      return Ok(Head::Own(Output {
        selection: Some(selection),
        graph: g,
        input: hidden,
        logits,
        selected,
        projected: None,
      }));
    }
    let project_out = b.weights.find("decoder.project_out.weight")?;
    let (projected, logits, selected) = if b.options.variant == Variant::CompiledFfnFinish {
      let record = b.weights.find("decoder.embed_tokens.weight")?;
      let weights = g.constant_weight(b.weights, project_out)?;
      let projected = g.fully_connected(hidden, weights, false, None)?;
      let table = g.constant_weight(b.weights, record)?;
      let logits = g.fully_connected(projected, table, false, None)?;
      self.constants += project_out.bytes + record.bytes;
      (projected, vec![logits], g.argmax(logits, 0)?)
    } else {
      let projected = g.project(hidden, b.weights, project_out, MatMul)?;
      let mut logits = Vec::new();
      for matrix in b.table(&g, b.config.block_rows)? {
        logits.push(g.matmul(projected, matrix, [matrix.spec.shape[1], 1], false, true)?);
      }
      let selected = greedy_token(&g, &logits, b.config.block_rows)?;
      (projected, logits, selected)
    };
    self.compile("head", &g, &[shared], &[selected])?;
    Ok(Head::Own(Output {
      selection: None,
      graph: g,
      input: hidden,
      logits,
      selected,
      projected: Some(projected),
    }))
  }
}

impl Build<'_> {
  pub(super) fn execution(
    &self,
    bank: &WeightBank,
    cache: &Cache,
    block: usize,
    decode: Option<&Execution>,
  ) -> Result<(Execution, usize)> {
    let (entry, controls, embedded) = self.embedding(bank, block, None)?;
    let mut stages = Stages {
      build: self,
      cache,
      bank,
      block,
      prefix: format!("block{block}"),
      setup: if block == 1 {
        String::new()
      } else {
        format!("prefill{block}.")
      },
      graphs: VecDeque::new(),
      constants: 0,
    };
    stages.compile("embedding", &entry, &[controls], &[embedded])?;
    let variant = self.options.variant;
    let mut commit = if variant == Variant::CompiledDecoder {
      Some(Commit::new(self.context, self.config.decoder.layers)?)
    } else {
      None
    };
    let mut previous = Bound::new(&entry, embedded);
    for index in 0..self.config.decoder.layers {
      if let Some(commit) = &mut commit {
        previous = stages.compiled_decoder(index, &previous, commit)?;
        continue;
      }
      let layer = Layer::new(self.weights, self.config.decoder, index)?;
      let graph = GraphBuilder::new(self.context, 512, 256, Some(bank))?;
      let hidden = previous.bind(&graph)?;
      let controls = graph.share(&entry, controls)?;
      previous = if variant == Variant::CompiledFfnFinish {
        stages.mixed_decoder(&layer, index, &previous, graph, hidden, controls)?
      } else {
        let attended = stages.attention(&layer, index, &graph, hidden, controls, None)?;
        let split = variant == Variant::MergedKvFc1Split2;
        let output = layer.decoder_tail(&graph, hidden, attended, split)?["output"];
        stages.keep(index, "", graph, &[hidden, controls], &[output])?
      };
    }
    let commit = commit.map(|c| c.finish(self.phase)).transpose()?;
    let head = stages.head(&previous, decode)?;
    Ok((
      Execution {
        head,
        commit,
        stages: stages.graphs,
        embedding: Some(entry),
        controls,
        full_position: None,
        prefix: stages.prefix,
        block,
      },
      stages.constants,
    ))
  }
}
