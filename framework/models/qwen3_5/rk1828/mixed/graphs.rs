use super::{plan::*, Result, VOCABULARY, WIDTH};
use crate::fp16::to_float;
use crate::graph::{FixedPort, FixedState, Graph, Scalar, TransferOrder};
use crate::runtime::tensor::save_results;
use specferry_inference::text::qwen_delta_layer;
use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fmt::Write;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::time::Instant;

const ROW: usize = WIDTH * 2;
const MIB: u64 = 1 << 20;

#[derive(Default)]
pub(super) struct Audit {
  trace: String,
  captures: BTreeMap<String, Vec<u8>>,
}

impl Audit {
  fn save(&mut self, name: &str, data: &[u8]) {
    self
      .captures
      .entry(name.to_owned())
      .or_insert_with(|| data.to_vec());
  }

  fn inspect(
    &mut self,
    layer: usize,
    start: usize,
    padding: usize,
    name: &str,
    dtype: Scalar,
    data: &[u8],
  ) -> Result<()> {
    if layer == 21 {
      self.save(name, data);
    }
    let mut peak = 0f32;
    let bytes = if matches!(dtype, Scalar::F16) { 2 } else { 4 };
    for (i, word) in data.chunks_exact(bytes).enumerate() {
      let value = if bytes == 2 {
        to_float(u16::from_le_bytes([word[0], word[1]]))
      } else {
        f32::from_le_bytes(word.try_into()?)
      };
      if !value.is_finite() {
        return Err(
          format!(
            "Nonfinite mixed Prefill layer {layer} tensor {name} block start \
                            {start} padding {padding} index {i}"
          )
          .into(),
        );
      }
      peak = peak.max(value.abs());
    }
    // Match the archived six-significant-digit TSV representation.
    let mut value = [0u8; 32];
    let count = unsafe {
      libc::snprintf(
        value.as_mut_ptr().cast(),
        value.len(),
        c"%.6g".as_ptr(),
        f64::from(peak),
      )
    };
    let text = std::str::from_utf8(value.get(..count as usize).ok_or("Invalid audit peak")?)?;
    writeln!(self.trace, "{layer}\t{start}\t{padding}\t{name}\t{text}")?;
    Ok(())
  }

  pub fn write(&self, root: &Path) -> Result<()> {
    let table = format!("layer\tblock_start\tpadding\ttensor\tpeak\n{}", self.trace);
    save_results(&root.join("prefill.tsv"), table.as_bytes())?;
    for (name, data) in &self.captures {
      save_results(&root.join(format!("layer21-{name}.bin")), data)?;
    }
    Ok(())
  }
}

struct LayerGraphs {
  index: usize,
  front: Graph,
  tail: Graph,
}

struct Block {
  attention: Graph,
  layers: Vec<LayerGraphs>,
}

pub(super) struct Deployment {
  table: File,
  embed: Graph,
  head: Graph,
  decoder: Graph,
  blocks: Vec<Block>,
  lookup: Graph,
  pub allocated: u64,
}

impl Deployment {
  pub fn open(device: &OsStr, root: &Path) -> Result<Self> {
    let table = File::open(root.join("embedding.bin"))?;
    let models = root.join("n1");
    let open = |name: &str, inputs, outputs, core| {
      Graph::open(device, &models.join(name), inputs, outputs, core)
    };
    let embed = open("embed", 2, 1, 6)?;
    let head = open("head", 1, 2, 0)?;
    let decoder = open("decoder", 53, 49, 0)?;
    if embed.core_mask() != 64
      || head.core_mask() != 255
      || decoder.core_mask() != 1
      || decoder.allocated_bytes() != 42_668_800
    {
      return Err("Unexpected mixed Decode placement or memory contract".into());
    }
    let mut allocated =
      embed.allocated_bytes() + head.allocated_bytes() + decoder.allocated_bytes();
    let mut blocks = Vec::with_capacity(GROUPS);
    for group in 0..GROUPS {
      let attention = open(&format!("causal{group}"), 7, 3, 7)?;
      if attention.core_mask() != 128 {
        return Err("Unexpected attention placement".into());
      }
      allocated += attention.allocated_bytes();
      let mut layers = Vec::with_capacity(3);
      let core = group as u32 + 1;
      for index in 4 * group..4 * group + 3 {
        let front = open(&format!("front{index}"), 2, 7, core)?;
        let tail = open(&format!("tail{index}"), 8, 2, core)?;
        for graph in [&front, &tail] {
          if graph.core_mask() != 1 << core || graph.allocated_bytes() >= 9 * MIB {
            return Err("Unexpected DeltaNet placement or binding budget".into());
          }
          allocated += graph.allocated_bytes();
        }
        layers.push(LayerGraphs { index, front, tail });
      }
      if allocated >= 360 * MIB {
        return Err("Mixed Prefill bindings exceeded their budget".into());
      }
      blocks.push(Block { attention, layers });
    }
    // The batched lookup was allocated last in the audited package.
    let lookup = open("lookup", 2, 1, 3)?;
    allocated += lookup.allocated_bytes();
    if lookup.core_mask() != 8 || lookup.allocated_bytes() >= 3 * MIB || allocated >= 360 * MIB {
      return Err("Unexpected batch embedding placement or memory contract".into());
    }
    Ok(Self {
      table,
      embed,
      head,
      decoder,
      blocks,
      lookup,
      allocated,
    })
  }

  pub fn close(self) -> Result<()> {
    let mut status = Ok(());
    for block in self.blocks {
      for layer in block.layers {
        status = status.and(layer.tail.close()).and(layer.front.close());
      }
      status = status.and(block.attention.close());
    }
    for graph in [self.decoder, self.head, self.lookup, self.embed] {
      status = status.and(graph.close());
    }
    Ok(status?)
  }
}

const EDGES: [(&str, usize, Scalar); 6] = [
  ("L0_in_proj_z_product", 2048, Scalar::F16),
  ("L0_beta_heads", 16, Scalar::F32),
  ("L0_decay_heads", 16, Scalar::F32),
  ("L0_key_norm_rounded_fp32", 2048, Scalar::F32),
  ("L0_scaled_query_fp32", 2048, Scalar::F32),
  ("L0_value_fp32", 2048, Scalar::F32),
];

struct Delta<'g> {
  graphs: &'g LayerGraphs,
  rows: usize,
  front_hidden: FixedPort<'g>,
  tail_hidden: FixedPort<'g>,
  next: FixedPort<'g>,
  convolution: FixedState<'g>,
  recurrent: FixedState<'g>,
  edges: Vec<(FixedPort<'g>, FixedPort<'g>)>,
}

impl<'g> Delta<'g> {
  fn bind(graphs: &'g LayerGraphs) -> Result<Self> {
    let rows = layer_rows(graphs.index)?;
    let (front, tail) = (&graphs.front, &graphs.tail);
    let convolution = FixedState::bind(front, "L0_", "convolution", CONV, Scalar::F16, false)?;
    let recurrent = FixedState::bind(tail, "L0_", "recurrent", RECURRENT, Scalar::F32, false)?;
    let mut edges = Vec::with_capacity(6);
    for (key, count, dtype) in EDGES {
      edges.push((
        front.fixed(key, true, rows * count, dtype)?,
        tail.fixed(key, false, rows * count, dtype)?,
      ));
    }
    Ok(Self {
      graphs,
      rows,
      convolution,
      recurrent,
      edges,
      front_hidden: front.fixed("hidden", false, rows * WIDTH, Scalar::F16)?,
      tail_hidden: tail.fixed("hidden", false, rows * WIDTH, Scalar::F16)?,
      next: tail.fixed("L0_next", true, rows * WIDTH, Scalar::F16)?,
    })
  }

  fn step(
    &self,
    hidden: &mut [u8],
    previous: Option<&FixedPort<'g>>,
    return_hidden: bool,
    start: usize,
    padding: usize,
    audit: &mut Audit,
  ) -> Result<()> {
    let layer = self.graphs.index;
    if layer == 21 {
      if previous.is_some() {
        return Err("Expected a host-visible layer 21 input".into());
      }
      audit.save("hidden", hidden);
      audit.save("history", &self.convolution.read_input()?);
    }
    let residual = if let Some(previous) = previous {
      self.front_hidden.run_with(previous)?;
      previous
    } else {
      self.front_hidden.write(hidden)?;
      self.graphs.front.run()?;
      &self.front_hidden
    };
    self.convolution.advance()?;
    let links = std::array::from_fn::<_, 7, _>(|i| {
      if i == 0 {
        (residual, &self.tail_hidden)
      } else {
        (&self.edges[i - 1].0, &self.edges[i - 1].1)
      }
    });
    self.graphs.tail.run_with_fixed(links)?;
    self.recurrent.advance()?;
    if return_hidden {
      self.next.read(hidden)?;
    }
    for ((name, _, dtype), (source, _)) in EDGES.into_iter().zip(&self.edges) {
      audit.inspect(layer, start, padding, name, dtype, &source.snapshot()?)?;
    }
    for (state, dtype) in [
      (&self.convolution, Scalar::F16),
      (&self.recurrent, Scalar::F32),
    ] {
      audit.inspect(
        layer,
        start,
        padding,
        state.name()?,
        dtype,
        &state.snapshot()?,
      )?;
    }
    audit.inspect(
      layer,
      start,
      padding,
      "L0_next",
      Scalar::F16,
      &self.next.snapshot()?,
    )
  }
}

struct Stage<'g> {
  graph: &'g Graph,
  hidden: FixedPort<'g>,
  cosine: FixedPort<'g>,
  sine: FixedPort<'g>,
  mask: FixedPort<'g>,
  slots: FixedPort<'g>,
  next: FixedPort<'g>,
  positions: Positions,
  states: Vec<FixedState<'g>>,
}

impl<'g> Stage<'g> {
  fn bind(graph: &'g Graph, group: usize) -> Result<Self> {
    let packed = group == GROUPS;
    let positions = Positions::new(if packed { 1 } else { CAP })?;
    let mut states = Vec::new();
    for layer in 0..4 * GROUPS {
      if !packed && layer != 4 * group + 3 {
        continue;
      }
      let prefix = format!("L{layer}_");
      let mut bind = |name, count, dtype| -> Result<()> {
        // The wide recurrent edge may flatten the leading axes. Mixed packages
        // require dense scalars and equal byte counts across the host copy.
        states.push(FixedState::bind(graph, &prefix, name, count, dtype, false)?);
        Ok(())
      };
      if !qwen_delta_layer(layer) {
        bind("key", KV, Scalar::F16)?;
        bind("value", KV, Scalar::F16)?;
      } else {
        bind("convolution", CONV, Scalar::F16)?;
        bind("recurrent", RECURRENT, Scalar::F32)?;
      }
    }
    let input = |name, count| graph.fixed(name, false, count, Scalar::F16);
    Ok(Self {
      graph,
      states,
      hidden: input("hidden", positions.rows * WIDTH)?,
      cosine: input("cos", positions.cosine.len())?,
      sine: input("sin", positions.sine.len())?,
      mask: input("mask", positions.mask.len())?,
      slots: input("slot", positions.slots.len())?,
      next: graph.fixed("next", true, positions.rows * WIDTH, Scalar::F16)?,
      positions,
    })
  }

  fn step(&mut self, hidden: &mut [u8], position: usize, padding: usize, keep: bool) -> Result<()> {
    self.positions.prepare(position, padding)?;
    self.hidden.write(hidden)?;
    self.cosine.write(self.positions.cosine.as_flattened())?;
    self.sine.write(self.positions.sine.as_flattened())?;
    self.mask.write(self.positions.mask.as_flattened())?;
    self.slots.write(self.positions.slots.as_flattened())?;
    self.graph.run()?;
    for state in &self.states {
      state.advance()?;
    }
    if !keep {
      self.next.read(hidden)?;
    }
    Ok(())
  }
}

struct Group<'g> {
  attention: Stage<'g>,
  layers: Vec<Delta<'g>>,
}

impl Group<'_> {
  fn step(
    &mut self,
    index: usize,
    hidden: &mut [u8],
    padding: usize,
    audit: &mut Audit,
  ) -> Result<()> {
    let mut previous = None;
    for (i, layer) in self.layers.iter().enumerate() {
      if layer.rows < CAP {
        if previous.is_some() {
          return Err("Unexpected chunk boundary after borrowed state".into());
        }
        // Skip only complete padding chunks. Left padding within a live chunk
        // must traverse the original convolution and recurrence.
        for start in (padding / layer.rows * layer.rows..CAP).step_by(layer.rows) {
          layer.step(
            &mut hidden[start * ROW..(start + layer.rows) * ROW],
            None,
            true,
            start,
            padding,
            audit,
          )?;
        }
      } else {
        layer.step(
          hidden,
          previous,
          i + 1 == self.layers.len(),
          0,
          padding,
          audit,
        )?;
        previous = Some(&layer.next);
      }
    }
    self.attention.step(hidden, 0, padding, false)?;
    let last = 4 * index + 3;
    audit.inspect(
      last,
      0,
      padding,
      "next",
      Scalar::F16,
      &self.attention.next.snapshot()?,
    )?;
    for state in &self.attention.states {
      audit.inspect(
        last,
        0,
        padding,
        state.name()?,
        Scalar::F16,
        &state.snapshot()?,
      )?;
    }
    hidden[..padding * ROW].fill(0);
    Ok(())
  }
}

struct Lookup<'g> {
  graph: &'g Graph,
  weights: FixedPort<'g>,
  selector: FixedPort<'g>,
  output: FixedPort<'g>,
  tile: Vec<u8>,
  selection: Vec<Half>,
}

impl<'g> Lookup<'g> {
  fn bind(graph: &'g Graph, rows: usize, tokens: usize) -> Result<Self> {
    Ok(Self {
      graph,
      weights: graph.fixed("weight", false, rows * WIDTH, Scalar::F16)?,
      selector: graph.fixed("selector", false, tokens * rows, Scalar::F16)?,
      output: graph.fixed("hidden", true, tokens * WIDTH, Scalar::F16)?,
      tile: vec![0; rows * ROW],
      selection: vec![[0; 2]; tokens * rows],
    })
  }

  fn batch(
    &mut self,
    table: &File,
    prompt: &[u32],
    padding: usize,
    hidden: &mut [u8],
  ) -> Result<()> {
    for (i, &token) in prompt.iter().enumerate() {
      let id = token as usize;
      self.selection[selector_index(padding, i, id)?] = ONE;
      table.read_exact_at(
        &mut self.tile[i * 8 * ROW..(i + 1) * 8 * ROW],
        ((id - id % 8) * ROW) as u64,
      )?;
    }
    self.weights.write(&self.tile)?;
    self.selector.write(self.selection.as_flattened())?;
    self.graph.run()?;
    Ok(self.output.read(hidden)?)
  }

  fn token(
    &mut self,
    table: &File,
    id: usize,
    single: bool,
    ready: &mut bool,
    hidden: &mut [u8],
  ) -> Result<()> {
    if single {
      if !*ready {
        self.selection.fill([0; 2]);
        self.selection[0] = ONE;
        self.selector.write(self.selection.as_flattened())?;
        *ready = true;
      }
      table.read_exact_at(&mut self.tile[..ROW], (id * ROW) as u64)?;
      self.weights.write_prefix(&self.tile[..ROW])?;
    } else {
      self.selection.fill([0; 2]);
      self.selection[id % CAP] = ONE;
      table.read_exact_at(&mut self.tile, ((id - id % CAP) * ROW) as u64)?;
      self.weights.write(&self.tile)?;
      self.selector.write(self.selection.as_flattened())?;
      *ready = false;
    }
    self.graph.run()?;
    Ok(self.output.read(hidden)?)
  }
}

#[derive(PartialEq)]
enum Phase {
  Loaded,
  Ready,
  Prefilled,
  Predicted,
  Transferred,
  Decoding,
}

pub(super) struct Graphs<'g> {
  package: &'g Deployment,
  embed: Lookup<'g>,
  lookup: Lookup<'g>,
  head_hidden: FixedPort<'g>,
  selected: FixedPort<'g>,
  groups: Vec<Group<'g>>,
  decoder: Stage<'g>,
  hidden: Vec<u8>,
  phase: Phase,
  prompt_size: usize,
  position: usize,
  selector_ready: bool,
  pub audit: Audit,
}

impl<'g> Graphs<'g> {
  pub fn bind(package: &'g Deployment) -> Result<Self> {
    let mut groups = Vec::with_capacity(GROUPS);
    for (i, block) in package.blocks.iter().enumerate() {
      groups.push(Group {
        attention: Stage::bind(&block.attention, i)?,
        layers: block
          .layers
          .iter()
          .map(Delta::bind)
          .collect::<Result<_>>()?,
      });
    }
    package
      .head
      .fixed("logits", true, VOCABULARY, Scalar::F16)?;
    let graphs = Self {
      package,
      groups,
      embed: Lookup::bind(&package.embed, CAP, 1)?,
      lookup: Lookup::bind(&package.lookup, 1024, CAP)?,
      head_hidden: package.head.fixed("hidden", false, WIDTH, Scalar::F16)?,
      selected: package.head.fixed("id", true, 1, Scalar::I32)?,
      decoder: Stage::bind(&package.decoder, GROUPS)?,
      hidden: vec![0; CAP * ROW],
      phase: Phase::Loaded,
      prompt_size: 0,
      position: 0,
      selector_ready: false,
      audit: Audit::default(),
    };
    if graphs.decoder.states.len() != STATES || graphs.sources().count() != STATES {
      return Err("Incomplete Prefill handoff plan".into());
    }
    for (i, (src, dst)) in graphs.sources().zip(&graphs.decoder.states).enumerate() {
      let name = if i % 8 < 6 {
        format!(
          "L{}_past_{}",
          i / 2,
          if i % 2 == 0 {
            "convolution"
          } else {
            "recurrent"
          }
        )
      } else {
        src.name()?.to_owned()
      };
      if name != dst.name()? {
        return Err(format!("Incompatible state transfer for {name}").into());
      }
    }
    Ok(graphs)
  }

  fn sources(&self) -> impl Iterator<Item = &FixedState<'g>> {
    self.groups.iter().flat_map(|group| {
      group
        .layers
        .iter()
        .flat_map(|layer| [&layer.convolution, &layer.recurrent])
        .chain(&group.attention.states)
    })
  }

  pub fn reset(&mut self) -> Result<()> {
    if self.phase != Phase::Loaded {
      return Err("Mixed diagnostics allow only one Prefill".into());
    }
    self.embed.weights.zero()?;
    for state in self.sources() {
      state.reset()?;
    }
    self.phase = Phase::Ready;
    Ok(())
  }

  pub fn prefill(&mut self, prompt: &[u32]) -> Result<()> {
    if self.phase != Phase::Ready || !(1..=CAP).contains(&prompt.len()) {
      return Err("Expected a single C128 mixed Prefill".into());
    }
    let padding = CAP - prompt.len();
    self
      .lookup
      .batch(&self.package.table, prompt, padding, &mut self.hidden)?;
    for (i, group) in self.groups.iter_mut().enumerate() {
      group.step(i, &mut self.hidden, padding, &mut self.audit)?;
    }
    self.prompt_size = prompt.len();
    self.phase = Phase::Prefilled;
    Ok(())
  }

  fn predict(&self, row: Option<&[u8]>) -> Result<u32> {
    if let Some(row) = row {
      self.head_hidden.write(row)?;
      self.package.head.run()?;
    } else {
      self.head_hidden.run_with(&self.decoder.next)?;
    }
    let mut id = [0u8; 4];
    self.selected.read(&mut id)?;
    let token = u32::from_le_bytes(id);
    if token as usize >= VOCABULARY {
      return Err("Invalid mixed head prediction".into());
    }
    Ok(token)
  }

  pub fn first(&mut self) -> Result<u32> {
    if self.phase != Phase::Prefilled {
      return Err("Missing mixed Prefill output".into());
    }
    let token = self.predict(Some(&self.hidden[(CAP - 1) * ROW..]))?;
    self.phase = Phase::Predicted;
    Ok(token)
  }

  pub fn transfer(&mut self, order: TransferOrder) -> Result<()> {
    if !matches!(self.phase, Phase::Predicted | Phase::Decoding) {
      return Err("Missing resolved mixed Prefill".into());
    }
    self.selector_ready = false;
    let sources = self.sources().collect::<Vec<_>>();
    FixedState::transfer(order, 8, &sources, &self.decoder.states)?;
    self.position = self.prompt_size;
    self.phase = Phase::Transferred;
    Ok(())
  }

  pub fn inspect(&mut self) -> Result<()> {
    if self.phase != Phase::Transferred {
      return Err("Missing mixed state handoff".into());
    }
    for (from, to) in self.sources().zip(&self.decoder.states) {
      if from.read_input()? != to.read_input()? {
        return Err(format!("State copy changed {}", to.name()?).into());
      }
    }
    self.phase = Phase::Decoding;
    Ok(())
  }

  pub fn compare(&self, reference: &mut Vec<Vec<u8>>, capture: bool) -> Result<()> {
    if self.phase != Phase::Decoding {
      return Err("Missing verified Decode state".into());
    }
    for (i, state) in self.decoder.states.iter().enumerate() {
      let bytes = state.read_input()?;
      if capture {
        reference.push(bytes);
      } else if reference.get(i) != Some(&bytes) {
        return Err(format!("Replay state changed at {}", state.name()?).into());
      }
    }
    Ok(())
  }

  pub fn decode(&mut self, id: u32, position: usize, mode: Mode, lookup: &mut f64) -> Result<u32> {
    if self.phase != Phase::Decoding
      || position != self.position
      || position >= CAP
      || id as usize >= VOCABULARY
    {
      return Err("Invalid mixed Decode step".into());
    }
    let start = Instant::now();
    let row = &mut self.hidden[..ROW];
    self.embed.token(
      &self.package.table,
      id as usize,
      mode.single_row,
      &mut self.selector_ready,
      row,
    )?;
    *lookup += start.elapsed().as_secs_f64();
    self.decoder.step(row, position, 0, mode.direct_head)?;
    self.position += 1;
    self.predict((!mode.direct_head).then_some(&self.hidden[..ROW]))
  }
}
