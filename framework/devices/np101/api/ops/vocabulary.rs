use super::super::sdk::*;
use super::super::weights::CHUNK_LIMIT;
use super::super::{
  add_tensor, read_tensor, upload_tensor, Context, DataType::*, Graph, Result, TensorBinding,
  TensorId, TensorReadback, TensorSpec, WeightRecord, WeightStore,
};
use super::{GraphBuilder, LinearBackend, Op, Tensor};
use specferry_inference::sdk_timing::SdkScope;
use std::cell::Cell;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum VocabularyLookup {
  #[default]
  Gather,
  GatherNd,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SamplingOptions {
  pub enabled: bool,
  pub seed: u32,
}

impl GraphBuilder {
  pub fn multinomial(&self, input: Tensor, seed: Tensor, count: usize) -> Result<Tensor> {
    if input.spec.shape.len() != 2
      || !matches!(input.spec.dtype, Float16 | Float32)
      || seed.spec != TensorSpec::new(Int32, [4])
      || count == 0
      || count > i32::MAX as usize
    {
      return Err("invalid multinomial logits, seed, or count".into());
    }
    let output = self.tensor(TensorSpec::new(Int32, [count, input.spec.shape[1]]))?;
    self
      .node(VSI_NN_OP_RANDOM_MULTINOMIAL, &[input, seed], output)?
      .params()
      .random_multinomial
      .sample_num = count as i32;
    Ok(output)
  }

  #[cfg(feature = "device-checks")]
  pub fn embedding_lookup(&self, table: Tensor, indices: Tensor, output: Tensor) -> Result<()> {
    self.node(VSI_NN_OP_EMBEDDING_LOOKUP, &[indices, table], output)?;
    Ok(())
  }
}

/// Selection avoids FP16 addition, which can flush subnormal embedding values.
pub fn lookup_blocks(g: &GraphBuilder, blocks: &[Tensor], tokens: Tensor) -> Result<Tensor> {
  if tokens.spec.dtype != Int32 || tokens.spec.shape.len() != 1 || blocks.is_empty() {
    return Err("blocked lookup requires FP16 blocks and an INT32 token vector".into());
  }
  let count = tokens.spec.shape[0];
  let mut result = None;
  let mut offset = 0i32;
  for &block in blocks {
    let dims = block.spec.shape;
    if block.spec.dtype != Float16 || dims.len() != 2 || dims[0] != blocks[0].spec.shape[0] {
      return Err("vocabulary block widths/dtypes differ".into());
    }
    let rows = i32::try_from(dims[1])?;
    let local = g.binary(Op::Subtract, tokens, g.integer(offset)?)?;
    let positive = g.binary(Op::Maximum, local, g.integer(0)?)?;
    let bounded = g.binary(Op::Minimum, positive, g.integer(rows - 1)?)?;
    let embedding = g.gather(block, bounded, 1)?;
    let mask = TensorSpec::new(Bool8, [count]);
    let lower = g.compare(
      local,
      g.integer(0)?,
      mask,
      VSI_NN_RELATIONAL_OPS_GREAT_EQUAL,
    )?;
    let upper = g.compare(local, g.integer(rows)?, mask, VSI_NN_RELATIONAL_OPS_LESS)?;
    let previous = match result {
      None => g.scalar(0.0, Float16)?,
      Some(tensor) => tensor,
    };
    let selected = g.select(g.reshape(lower, [1, count])?, embedding, previous)?;
    result = Some(g.select(g.reshape(upper, [1, count])?, selected, previous)?);
    offset = offset
      .checked_add(rows)
      .ok_or("vocabulary row count overflow")?;
  }
  result.ok_or_else(|| "empty vocabulary".into())
}

fn concatenate(g: &GraphBuilder, blocks: &[Tensor]) -> Result<Tensor> {
  let (&first, rest) = blocks.split_first().ok_or("empty logit blocks")?;
  rest
    .iter()
    .try_fold(first, |left, &right| g.concat(left, right, 0))
}

fn reduce_blocks(
  g: &GraphBuilder,
  logits: &[Tensor],
  rows: usize,
  first: usize,
) -> Result<(Tensor, Tensor)> {
  if logits.is_empty() || rows == 0 {
    return Err("greedy selection requires ordered logit blocks".into());
  }
  let mut scores = Vec::new();
  let mut tokens = Vec::new();
  for (index, &logit) in logits.iter().enumerate() {
    let local = g.argmax(logit, 0)?;
    scores.push(g.reshape(g.gather(logit, local, 0)?, [1])?);
    let start = (first + index)
      .checked_mul(rows)
      .ok_or("vocabulary offset overflow")?;
    tokens.push(g.binary(Op::Add, local, g.integer(start.try_into()?)?)?);
  }
  Ok((concatenate(g, &scores)?, concatenate(g, &tokens)?))
}

pub fn greedy_token(g: &GraphBuilder, logits: &[Tensor], rows: usize) -> Result<Tensor> {
  let (scores, tokens) = reduce_blocks(g, logits, rows, 0)?;
  g.gather(tokens, g.argmax(scores, 0)?, 0)
}

struct Lookup {
  builder: GraphBuilder,
  index: Tensor,
}

impl Lookup {
  fn new(
    context: &Context,
    table: &TensorBinding,
    spec: TensorSpec,
    destination: TensorBinding,
    op: VocabularyLookup,
  ) -> Result<Self> {
    let builder = GraphBuilder::new(context, 3, 1, None)?;
    let index = builder.tensor(match op {
      VocabularyLookup::Gather => TensorSpec::new(Int32, [1]),
      VocabularyLookup::GatherNd => TensorSpec::new(Int32, [1, 1]),
    })?;
    let values = builder.bind(table, spec)?;
    let output = builder.bind(&destination, TensorSpec::new(Float16, [spec.shape[0], 1]))?;
    match op {
      VocabularyLookup::Gather => builder.gather_into(values, index, 1, output)?,
      VocabularyLookup::GatherNd => {
        builder.node(VSI_NN_OP_GATHER_ND, &[values, index], output)?;
      }
    }
    builder.compile(&[values, index], &[output])?;
    Ok(Self { builder, index })
  }

  fn run(&self, indices: &[u8]) -> Result<()> {
    upload_tensor(&self.builder.graph, self.index.id, indices)?;
    self.builder.run()
  }
}

pub struct Vocabulary {
  lookups: Vec<Lookup>,
  storage: Graph,
  blocks: Vec<Tensor>,
  output: TensorId,
  rows: usize,
  width: usize,
  block_rows: usize,
}

impl Vocabulary {
  pub fn new(
    context: &Context,
    store: &WeightStore,
    table: &WeightRecord,
    block_rows: usize,
    op: VocabularyLookup,
  ) -> Result<Self> {
    table.spec.bytes()?;
    let shape = table.spec.shape;
    if table.spec.dtype != Float16
      || shape.len() != 2
      || !(1..=4096).contains(&block_rows)
      || shape[1] > i32::MAX as usize
      || shape[0] * block_rows * 2 > CHUNK_LIMIT
    {
      return Err("vocabulary requires bounded FP16 row blocks".into());
    }
    let (width, rows) = (shape[0], shape[1]);
    let storage = Graph::new(context, rows.div_ceil(block_rows) + 1, 0)?;
    let output = add_tensor(
      &storage,
      TensorSpec::new(Float16, [width, 1]),
      false,
      &vec![0; width * 2],
    )?;
    let mut blocks = Vec::new();
    let mut lookups = Vec::new();
    for first in (0..rows).step_by(block_rows) {
      let spec = TensorSpec::new(Float16, [width, block_rows.min(rows - first)]);
      let bytes = store.read(table, first * width * 2, spec.bytes()?)?;
      let id = add_tensor(&storage, spec, false, &bytes)?;
      blocks.push(Tensor { id, spec });
      lookups.push(Lookup::new(
        context,
        &storage.binding(id),
        spec,
        storage.binding(output),
        op,
      )?);
    }
    Ok(Self {
      lookups,
      storage,
      blocks,
      output,
      rows,
      width,
      block_rows,
    })
  }

  fn locate(&self, token: i32) -> Result<(usize, i32)> {
    if token < 0 || token as usize >= self.rows {
      return Err("token exceeds vocabulary".into());
    }
    Ok((
      token as usize / self.block_rows,
      token % self.block_rows as i32,
    ))
  }

  pub fn lookup(&self, token: i32) -> Result<()> {
    let _role = SdkScope::new("role", "embedding.lookup");
    let (shard, local) = self.locate(token)?;
    self.lookups[shard].run(&local.to_le_bytes())
  }

  pub fn embedding(&self) -> TensorBinding {
    self.storage.binding(self.output)
  }

  pub fn block(&self, index: usize) -> Result<TensorBinding> {
    Ok(
      self
        .storage
        .binding(self.blocks.get(index).ok_or("invalid vocabulary block")?.id),
    )
  }

  pub fn block_spec(&self, index: usize) -> Result<TensorSpec> {
    Ok(
      self
        .blocks
        .get(index)
        .ok_or("invalid vocabulary block")?
        .spec,
    )
  }

  pub fn rows(&self) -> usize {
    self.rows
  }
  pub fn width(&self) -> usize {
    self.width
  }
  pub fn block_rows(&self) -> usize {
    self.block_rows
  }
  pub fn blocks(&self) -> usize {
    self.blocks.len()
  }
}

struct ProjectionGroup {
  builder: GraphBuilder,
  logits: Vec<Tensor>,
  score: Tensor,
  token: Tensor,
}

fn project_blocks(
  g: &GraphBuilder,
  table: &Vocabulary,
  source: &TensorBinding,
  range: std::ops::Range<usize>,
  backend: LinearBackend,
) -> Result<(Vec<Tensor>, Vec<Tensor>)> {
  let input = g.bind(source, TensorSpec::new(Float16, [table.width(), 1]))?;
  let mut inputs = vec![input];
  let mut logits = Vec::new();
  for index in range {
    let weight = g.bind(&table.block(index)?, table.block_spec(index)?)?;
    inputs.push(weight);
    logits.push(match backend {
      LinearBackend::FullyConnected => g.fully_connected(input, weight, true, None)?,
      LinearBackend::MatMul => g.matmul(input, weight, [weight.spec.shape[1], 1], false, true)?,
      _ => return Err("unsupported vocabulary head backend".into()),
    });
  }
  Ok((inputs, logits))
}

impl ProjectionGroup {
  fn new(
    context: &Context,
    table: &Vocabulary,
    source: &TensorBinding,
    first: usize,
    count: usize,
  ) -> Result<Self> {
    let g = GraphBuilder::new(context, count * 16 + 16, count * 12 + 8, None)?;
    let (inputs, logits) = project_blocks(
      &g,
      table,
      source,
      first..first + count,
      LinearBackend::FullyConnected,
    )?;
    let (scores, tokens) = reduce_blocks(&g, &logits, table.block_rows(), first)?;
    let best = g.argmax(scores, 0)?;
    let score = g.gather(scores, best, 0)?;
    let token = g.gather(tokens, best, 0)?;
    let mut outputs = logits.clone();
    outputs.extend([score, token]);
    g.compile(&inputs, &outputs)?;
    Ok(Self {
      builder: g,
      logits,
      score,
      token,
    })
  }
}

pub struct VocabularyHead {
  // Selection retains group outputs. Release this consumer before its producers.
  builder: GraphBuilder,
  groups: Vec<ProjectionGroup>,
  logits: Vec<Tensor>,
  rows: usize,
  seed: Option<(Tensor, u32)>,
  token: Tensor,
  draws: Cell<u32>,
}

impl VocabularyHead {
  pub fn new(
    context: &Context,
    table: &Vocabulary,
    source: &TensorBinding,
    sampling: SamplingOptions,
    backend: LinearBackend,
    blocks_per_graph: usize,
  ) -> Result<Self> {
    let n = table.blocks();
    let rows = table.rows();
    let draws = Cell::new(0);
    if blocks_per_graph != 0 {
      if sampling.enabled || backend != LinearBackend::FullyConnected || blocks_per_graph != 8 {
        return Err("split head requires greedy shared FCL groups of eight blocks".into());
      }
      let g = GraphBuilder::new(context, 64, 32, None)?;
      let mut groups = Vec::new();
      for first in (0..n).step_by(blocks_per_graph) {
        let count = blocks_per_graph.min(n - first);
        groups.push(ProjectionGroup::new(context, table, source, first, count)?);
      }
      let mut inputs = Vec::new();
      let mut scores = Vec::new();
      let mut tokens = Vec::new();
      for group in &groups {
        let score = g.share(&group.builder, group.score)?;
        let token = g.share(&group.builder, group.token)?;
        inputs.extend([score, token]);
        scores.push(g.reshape(score, [1])?);
        tokens.push(g.reshape(token, [1])?);
      }
      // Group order preserves the first-index tie policy across equal block maxima.
      let scores = concatenate(&g, &scores)?;
      let tokens = concatenate(&g, &tokens)?;
      let token = g.gather(tokens, g.argmax(scores, 0)?, 0)?;
      g.compile(&inputs, &[token])?;
      return Ok(Self {
        builder: g,
        groups,
        logits: vec![],
        rows,
        seed: None,
        token,
        draws,
      });
    }
    let g = GraphBuilder::new(context, n * 16 + 8, n * 12 + 4, None)?;
    let (mut inputs, logits) = project_blocks(&g, table, source, 0..n, backend)?;
    let (token, seed) = if sampling.enabled {
      let values = g.convert(concatenate(&g, &logits)?, Float32)?;
      let seed = g.tensor(TensorSpec::new(Int32, [4]))?;
      inputs.push(seed);
      (g.multinomial(values, seed, 1)?, Some((seed, sampling.seed)))
    } else {
      (greedy_token(&g, &logits, table.block_rows())?, None)
    };
    let mut outputs = logits.clone();
    outputs.push(token);
    g.compile(&inputs, &outputs)?;
    Ok(Self {
      builder: g,
      groups: vec![],
      logits,
      rows,
      seed,
      token,
      draws,
    })
  }

  pub fn select(&self, readback: TensorReadback) -> Result<i32> {
    let _role = SdkScope::new("role", "lm-head-selection");
    if let Some((tensor, seed)) = self.seed {
      if self.draws.get() == u32::MAX {
        return Err("sampling draw counter exhausted".into());
      }
      let mut bytes = [0; 16];
      bytes[..4].copy_from_slice(&seed.to_le_bytes());
      bytes[4..8].copy_from_slice(&self.draws.get().to_le_bytes());
      upload_tensor(&self.builder.graph, tensor.id, &bytes)?;
    }
    for group in &self.groups {
      group.builder.run()?;
    }
    self.builder.run()?;
    let bytes = read_tensor(&self.builder.graph, self.token.id, readback)?;
    let token = i32::from_le_bytes(bytes.as_slice().try_into()?);
    if token < 0 || token as usize >= self.rows {
      return Err("head returned a token outside the vocabulary".into());
    }
    if self.seed.is_some() {
      self.draws.set(self.draws.get() + 1);
    }
    Ok(token)
  }

  pub fn reset(&self) {
    self.draws.set(0)
  }

  pub fn read_logits(&self) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(self.rows * 2);
    let mut append = |graph: &Graph, parts: &[Tensor]| -> Result<()> {
      for tensor in parts {
        bytes.extend(read_tensor(graph, tensor.id, TensorReadback::SdkCopy)?);
      }
      Ok(())
    };
    for group in &self.groups {
      append(&group.builder.graph, &group.logits)?;
    }
    append(&self.builder.graph, &self.logits)?;
    Ok(bytes)
  }
}
