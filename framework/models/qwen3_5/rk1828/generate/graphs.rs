use super::report::{Profile, Region};
use super::{Options, Result, GIB, SHARDS, TILE, VOCABULARY, WIDTH};
use crate::fp16::from_float;
use crate::graph::{FixedPort, FixedState, Graph, Scalar};
use crate::runtime::tensor::save_results;
use specferry_inference::text::{Family, QWEN35_08B, QWEN35_ROTARY_WIDTH as ROTARY};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

type Hidden = [u8; WIDTH * 2];
type Half = [u8; 2];
const ONE: Half = 0x3c00u16.to_le_bytes();
const MASKED: Half = 0xfbffu16.to_le_bytes(); // -65504

pub(super) struct Deployment {
  embeddings: Vec<Graph>,
  table: Option<File>,
  head: Graph,
  groups: Vec<Graph>,
}

impl Deployment {
  pub(super) fn open(
    options: &Options<'_>,
    embeddings: &[PathBuf],
    groups: &[PathBuf],
  ) -> Result<Self> {
    let table = if options.shards.is_none() {
      let table = File::open(options.root.join("embedding.bin"))?;
      if table.metadata()?.len() != (VOCABULARY * WIDTH * 2) as u64 {
        return Err("Unexpected tied embedding table size".into());
      }
      Some(table)
    } else {
      None
    };
    let mut bytes = 0;
    let mut track = |graph: Graph| -> Result<Graph> {
      bytes += graph.allocated_bytes();
      if 2 * bytes + (8 << 20) > GIB {
        return Err("Qwen fixed-head mutable budget exceeded".into());
      }
      Ok(graph)
    };
    let embeddings = embeddings
      .iter()
      .enumerate()
      .map(|(i, path)| {
        let (inputs, core) = if table.is_some() {
          (2, 6)
        } else {
          (1, i as u32)
        };
        track(Graph::open(options.device, path, inputs, 1, core)?)
      })
      .collect::<Result<Vec<_>>>()?;
    let head = track(Graph::open(
      options.head_device,
      options.head_root,
      1,
      2,
      0,
    )?)?;
    if options.packed && head.core_mask() != 255 {
      return Err("Packed deployment requires an eight-core output head".into());
    }
    let groups = groups
      .iter()
      .enumerate()
      .map(|(i, path)| {
        let (inputs, outputs, core) = if options.packed {
          (53, 49, 0)
        } else {
          (13, 9, 2 * (i as u32 % 4))
        };
        let graph = track(Graph::open(options.device, path, inputs, outputs, core)?)?;
        if options.packed && graph.core_mask() != 1 && (graph.core_mask() != 3 || options.direct) {
          return Err("Packed decoder requires core 0 or cores 0-1 with host handoff".into());
        }
        Ok(graph)
      })
      .collect::<Result<Vec<_>>>()?;
    Ok(Self {
      embeddings,
      table,
      head,
      groups,
    })
  }

  pub(super) fn close(self) -> Result<()> {
    let mut status = Ok(());
    for graph in self
      .groups
      .into_iter()
      .chain([self.head])
      .chain(self.embeddings)
    {
      status = status.and(graph.close());
    }
    Ok(status?)
  }
}

struct Embedding<'g> {
  graph: &'g Graph,
  input: FixedPort<'g>,
  hidden: FixedPort<'g>,
}

struct Stream<'g> {
  table: &'g File,
  selector: FixedPort<'g>,
  tile: Vec<u8>,
  ready: bool,
}

impl Stream<'_> {
  fn upload(&mut self, weight: &FixedPort<'_>, id: usize) -> Result<()> {
    let mut selector = [[0u8; 2]; TILE];
    let row = WIDTH * 2;
    if self.tile.len() == row {
      if !self.ready {
        // A zero selector cannot mask NaNs in uninitialized rows.
        weight.zero()?;
        selector[0] = ONE;
        self.selector.write(selector.as_flattened())?;
        self.ready = true;
      }
      self
        .table
        .read_exact_at(&mut self.tile, (id * row) as u64)?;
      weight.write_prefix(&self.tile)?;
    } else {
      let start = id / TILE * TILE;
      self
        .table
        .read_exact_at(&mut self.tile, (start * row) as u64)?;
      weight.write(&self.tile)?;
      selector[id - start] = ONE;
      self.selector.write(selector.as_flattened())?;
    }
    Ok(())
  }
}

struct State<'g> {
  pair: FixedState<'g>,
  snapshot: Option<&'static str>,
}

struct Group<'g> {
  graph: &'g Graph,
  hidden: FixedPort<'g>,
  next: FixedPort<'g>,
  cosine: FixedPort<'g>,
  sine: FixedPort<'g>,
  mask: FixedPort<'g>,
  slot: FixedPort<'g>,
  states: Vec<State<'g>>,
}

impl<'g> Group<'g> {
  fn bind(graph: &'g Graph, index: usize, options: &Options<'_>) -> Result<Self> {
    let layers = if options.packed { QWEN35_08B.layers } else { 4 };
    let mut states = Vec::with_capacity(layers * 2);
    for layer in index * layers..(index + 1) * layers {
      let prefix = format!("L{layer}_");
      let mut bind = |name, count, scalar, snapshot| -> Result<()> {
        let pair = FixedState::bind(graph, &prefix, name, count, scalar, options.packed)?;
        states.push(State { pair, snapshot });
        Ok(())
      };
      let spec = Family::QwenSmall.layer(layer)?;
      if spec.heads != 0 {
        let length = spec.heads * options.capacity * spec.width;
        let last = layer + 1 == QWEN35_08B.layers;
        bind("key", length, Scalar::F16, last.then_some("keys.bin"))?;
        bind("value", length, Scalar::F16, last.then_some("values.bin"))?;
      } else {
        bind(
          "recurrent",
          16 * 128 * 128,
          Scalar::F32,
          (layer + 2 == QWEN35_08B.layers).then_some("recurrent.bin"),
        )?;
        bind("convolution", 6144 * 4, Scalar::F16, None)?;
      }
    }
    Ok(Self {
      graph,
      hidden: graph.fixed("hidden", false, WIDTH, Scalar::F16)?,
      next: graph.fixed("next", true, WIDTH, Scalar::F16)?,
      cosine: graph.fixed("cos", false, ROTARY, Scalar::F16)?,
      sine: graph.fixed("sin", false, ROTARY, Scalar::F16)?,
      mask: graph.fixed("mask", false, options.capacity, Scalar::F16)?,
      slot: graph.fixed("slot", false, options.capacity, Scalar::F16)?,
      states,
    })
  }
}

struct Rotation {
  cosine: [Half; ROTARY],
  sine: [Half; ROTARY],
}

impl Rotation {
  fn new(position: usize) -> Self {
    let mut cosine = [[0; 2]; ROTARY];
    let mut sine = [[0; 2]; ROTARY];
    for j in 0..ROTARY {
      let exponent = (2 * (j % (ROTARY / 2))) as f32 / ROTARY as f32;
      let angle = position as f32 / 10_000_000.0_f32.powf(exponent);
      cosine[j] = from_float(angle.cos()).to_le_bytes();
      sine[j] = from_float(angle.sin()).to_le_bytes();
    }
    Self { cosine, sine }
  }
}

pub(super) struct Model<'g> {
  embeddings: Vec<Embedding<'g>>,
  stream: Option<Stream<'g>>,
  groups: Vec<Group<'g>>,
  head: &'g Graph,
  head_hidden: FixedPort<'g>,
  selected: FixedPort<'g>,
  logits: FixedPort<'g>,
  direct: bool,
  hidden: Hidden,
  slot: Vec<Half>,
  mask: Vec<Half>,
  rotations: Vec<Rotation>,
}

impl<'g> Model<'g> {
  pub(super) fn bind(graphs: &'g Deployment, options: &Options<'_>) -> Result<Self> {
    let stream = if let Some(table) = &graphs.table {
      let rows = if options.single_row { 1 } else { TILE };
      Some(Stream {
        table,
        selector: graphs.embeddings[0].fixed("selector", false, TILE, Scalar::F16)?,
        tile: vec![0; rows * WIDTH * 2],
        ready: false,
      })
    } else {
      None
    };
    let embeddings = graphs
      .embeddings
      .iter()
      .map(|graph| {
        let input = if stream.is_some() {
          graph.fixed("weight", false, TILE * WIDTH, Scalar::F16)?
        } else {
          graph.fixed("token", false, 1, Scalar::I32)?
        };
        Ok(Embedding {
          graph,
          input,
          hidden: graph.fixed("hidden", true, WIDTH, Scalar::F16)?,
        })
      })
      .collect::<Result<_>>()?;
    let head = &graphs.head;
    Ok(Self {
      embeddings,
      stream,
      groups: graphs
        .groups
        .iter()
        .enumerate()
        .map(|(i, graph)| Group::bind(graph, i, options))
        .collect::<Result<_>>()?,
      head,
      head_hidden: head.fixed("hidden", false, WIDTH, Scalar::F16)?,
      selected: head.fixed("id", true, 1, Scalar::I32)?,
      logits: head.fixed("logits", true, VOCABULARY, Scalar::F16)?,
      direct: options.direct,
      hidden: [0; WIDTH * 2],
      slot: vec![[0; 2]; options.capacity],
      mask: vec![MASKED; options.capacity],
      rotations: (0..options.capacity).map(Rotation::new).collect(),
    })
  }

  pub(super) fn reset(&self) -> Result<()> {
    for state in self.groups.iter().flat_map(|group| &group.states) {
      state.pair.reset()?;
    }
    Ok(())
  }

  fn lookup(&mut self, id: usize) -> Result<()> {
    const ROWS: usize = VOCABULARY / SHARDS;
    let embedding = if let Some(stream) = &mut self.stream {
      let embedding = &self.embeddings[0];
      stream.upload(&embedding.input, id)?;
      embedding
    } else {
      let embedding = &self.embeddings[id / ROWS];
      embedding.input.write(&((id % ROWS) as i32).to_le_bytes())?;
      embedding
    };
    embedding.graph.run()?;
    embedding.hidden.read(&mut self.hidden)?;
    Ok(())
  }

  pub(super) fn consume(
    &mut self,
    id: usize,
    position: usize,
    profile: &mut Profile,
  ) -> Result<()> {
    if id >= VOCABULARY || position >= self.slot.len() {
      return Err("Invalid Qwen token or position".into());
    }
    profile.measure(Region::Embedding, || self.lookup(id))?;
    self.slot.fill([0; 2]);
    self.slot[position] = ONE;
    self.mask.fill(MASKED);
    self.mask[..=position].fill([0; 2]);
    let rotation = &self.rotations[position];
    for group in &self.groups {
      profile.measure(Region::Upload, || {
        group.hidden.write(&self.hidden)?;
        group.cosine.write(rotation.cosine.as_flattened())?;
        group.sine.write(rotation.sine.as_flattened())?;
        group.mask.write(self.mask.as_flattened())?;
        group.slot.write(self.slot.as_flattened())?;
        Ok(())
      })?;
      profile.measure(Region::Decoder, || Ok(group.graph.run()?))?;
      profile.measure(Region::Handoff, || {
        for state in &group.states {
          state.pair.advance()?;
        }
        if !self.direct {
          group.next.read(&mut self.hidden)?;
        }
        Ok(())
      })?;
    }
    Ok(())
  }

  pub(super) fn predict(&self, profile: &mut Profile) -> Result<u32> {
    profile.measure(Region::Head, || {
      if self.direct {
        self.head_hidden.run_with(&self.groups[0].next)?;
      } else {
        self.head_hidden.write(&self.hidden)?;
        self.head.run()?;
      }
      let mut id = [0u8; 4];
      self.selected.read(&mut id)?;
      Ok(u32::from_le_bytes(id))
    })
  }

  pub(super) fn snapshot(&mut self, destination: &Path) -> Result<()> {
    let mut logits = vec![0; VOCABULARY * 2];
    self.logits.read(&mut logits)?;
    let last = self.groups.last().ok_or("Missing decoder graph")?;
    if self.direct {
      last.next.read(&mut self.hidden)?;
    }
    save_results(&destination.join("logits.bin"), &logits)?;
    save_results(&destination.join("hidden.bin"), &self.hidden)?;
    for state in &last.states {
      if let Some(filename) = state.snapshot {
        save_results(&destination.join(filename), &state.pair.snapshot()?)?;
      }
    }
    Ok(())
  }
}
