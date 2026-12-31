use super::{compiled::Block, Config};
use crate::api::*;

struct Prefill {
  hybrid: Option<HybridGraph>,
  graph: GraphBuilder,
  input: Tensor,
  output: Tensor,
}

/// Borrow both current and next M1 state. Sequential producers share destinations,
/// and the old state remains distinct until its copy graph succeeds.
impl Prefill {
  fn new(
    context: &Context,
    artifact: &Block,
    hidden: usize,
    state: [TensorCopyBinding; 2],
    kernel: Option<&std::rc::Rc<OpenClKernel>>,
  ) -> Result<Self> {
    let slots = if artifact.packed_layer.is_some() {
      specferry_inference::text::np101::packed::SLOTS.len()
    } else {
      16
    };
    let graph = GraphBuilder::new(context, slots, 1, None)?;
    let input = graph.tensor(TensorSpec::new(DataType::Float16, [hidden, artifact.width]))?;
    let current = [
      graph.bind(&state[0].destination, state[0].spec)?,
      graph.bind(&state[1].destination, state[1].spec)?,
    ];
    let next = [
      graph.bind(&state[0].source, state[0].spec)?,
      graph.bind(&state[1].source, state[1].spec)?,
    ];
    let output = graph.tensor(input.spec)?;
    let inputs = [input, current[0], current[1]];
    let outputs = [output, next[0], next[1]];
    let hybrid = if let Some(layer) = artifact.packed_layer {
      Some(super::packed::compile(
        &graph,
        kernel.ok_or("missing DeltaNet kernel")?,
        layer,
        &artifact.graph.path,
        [input, current[0], current[1], output, next[0], next[1]],
      )?)
    } else {
      artifact.bind(&graph, &inputs, &outputs)?;
      graph.compile(&inputs, &outputs)?;
      None
    };
    Ok(Self {
      hybrid,
      graph,
      input,
      output,
    })
  }

  fn run(&self, input: &[u8]) -> Result<Vec<u8>> {
    upload_tensor(&self.graph.graph, self.input.id, input)?;
    match &self.hybrid {
      Some(graph) => graph.run()?,
      None => self.graph.graph.run()?,
    }
    read_tensor(
      &self.graph.graph,
      self.output.id,
      TensorReadback::MappedHost,
    )
  }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Status {
  Ready,
  Pending,
  Failed,
}

pub(super) struct Delta {
  prefill: Option<Prefill>,
  commit: Option<GraphBuilder>,
  execution: GraphBuilder,
  current: [Tensor; 2],
  outputs: [Tensor; 3],
  capacity: usize,
  pub position: usize,
  status: Status,
}

impl Delta {
  pub fn new(
    context: &Context,
    config: &Config,
    artifact: &Block,
    incoming: &TensorBinding,
    destination: &TensorBinding,
    deferred: bool,
  ) -> Result<Self> {
    let execution = GraphBuilder::new(context, 16, 1, None)?;
    let input = execution.bind(incoming, config.hidden_spec())?;
    let current = [
      execution.tensor(config.delta.recurrent())?,
      execution.tensor(config.delta.convolution()?)?,
    ];
    let inputs = [input, current[0], current[1]];
    let outputs: [Tensor; 3] = artifact
      .bind(&execution, &inputs, &[])?
      .try_into()
      .map_err(|_| "DeltaNet requires three outputs")?;
    execution.compile(&inputs, &outputs)?;
    let commit = if deferred {
      None
    } else {
      let graph = GraphBuilder::new(context, 6, 3, None)?;
      let destinations = [
        graph.bind(destination, config.hidden_spec())?,
        graph.share(&execution, current[0])?,
        graph.share(&execution, current[1])?,
      ];
      let mut sources = Vec::new();
      for (output, dest) in outputs.into_iter().zip(destinations) {
        let source = graph.share(&execution, output)?;
        graph.copy(source, dest)?;
        sources.push(source);
      }
      graph.compile(&sources, &destinations)?;
      Some(graph)
    };
    let mut delta = Self {
      prefill: None,
      commit,
      execution,
      current,
      outputs,
      capacity: config.capacity,
      position: 0,
      status: Status::Ready,
    };
    delta.reset()?;
    Ok(delta)
  }

  pub fn state_copies(&self) -> Result<[TensorCopyBinding; 2]> {
    if self.commit.is_some() || self.status != Status::Ready {
      return Err("external copies require deferred DeltaNet state".into());
    }
    Ok(std::array::from_fn(|i| TensorCopyBinding {
      source: self.execution.graph.binding(self.outputs[i + 1].id),
      destination: self.execution.graph.binding(self.current[i].id),
      spec: self.current[i].spec,
    }))
  }

  pub fn output(&self) -> Result<TensorBinding> {
    if self.commit.is_some() || self.status != Status::Ready {
      return Err("direct DeltaNet output requires deferred state".into());
    }
    Ok(self.execution.graph.binding(self.outputs[0].id))
  }

  pub fn enable_prefill(
    &mut self,
    context: &Context,
    artifact: &Block,
    hidden: usize,
    kernel: Option<&std::rc::Rc<OpenClKernel>>,
  ) -> Result<()> {
    if self.position != 0 || self.prefill.is_some() {
      return Err("DeltaNet prefill must be bound before the first token".into());
    }
    self.prefill = Some(Prefill::new(
      context,
      artifact,
      hidden,
      self.state_copies()?,
      kernel,
    )?);
    Ok(())
  }

  pub fn reset(&mut self) -> Result<()> {
    if self.status != Status::Ready {
      return Err("DeltaNet cannot reset failed or uncommitted state".into());
    }
    self.status = Status::Failed;
    for tensor in self.current {
      upload_tensor(
        &self.execution.graph,
        tensor.id,
        &vec![0; tensor.spec.bytes()?],
      )?;
    }
    self.position = 0;
    self.status = Status::Ready;
    Ok(())
  }

  fn begin(&mut self, count: usize) -> Result<()> {
    if self.status != Status::Ready || count == 0 || count > self.capacity - self.position {
      return Err("DeltaNet requires a committed prefix and available capacity".into());
    }
    self.status = Status::Failed;
    Ok(())
  }

  pub fn step(&mut self) -> Result<()> {
    self.begin(1)?;
    self.execution.graph.run()?;
    self.status = if let Some(commit) = &self.commit {
      commit.graph.run()?;
      Status::Ready
    } else {
      Status::Pending
    };
    self.position += 1;
    Ok(())
  }

  pub fn block(&mut self, input: &[u8], count: usize) -> Result<Vec<u8>> {
    self.begin(count)?;
    let block = self
      .prefill
      .as_ref()
      .ok_or("missing DeltaNet prefill graph")?;
    let width = block.input.spec.shape[1];
    if count != width && !(width == 32 && count == 16 && self.position == 0) {
      return Err("invalid DeltaNet block length".into());
    }
    let rows = block.run(input)?;
    self.position += count;
    self.status = Status::Pending;
    Ok(rows)
  }

  pub fn confirm(&mut self) -> Result<()> {
    if self.status != Status::Pending {
      return Err("no pending DeltaNet state to commit".into());
    }
    self.status = Status::Ready;
    Ok(())
  }

  pub fn read(&self, name: &str) -> Result<Vec<u8>> {
    if self.status != Status::Ready || self.position == 0 {
      return Err("DeltaNet has no committed output".into());
    }
    let index = match name {
      "mixer" => 0,
      "recurrent" => 1,
      "convolution" => 2,
      _ => return Err(format!("unknown DeltaNet output: {name}").into()),
    };
    read_tensor(
      &self.execution.graph,
      self.outputs[index].id,
      TensorReadback::MappedHost,
    )
  }
}

pub(super) fn add_copy(graph: &GraphBuilder, copy: &TensorCopyBinding) -> Result<(Tensor, Tensor)> {
  let source = graph.bind(&copy.source, copy.spec)?;
  let destination = graph.bind(&copy.destination, copy.spec)?;
  graph.copy(source, destination)?;
  Ok((source, destination))
}

pub(super) fn commit_graph(
  context: &Context,
  copies: &[TensorCopyBinding],
) -> Result<GraphBuilder> {
  let graph = GraphBuilder::new(context, copies.len() * 2, copies.len(), None)?;
  let mut sources = Vec::new();
  let mut destinations = Vec::new();
  for copy in copies {
    let (source, destination) = add_copy(&graph, copy)?;
    sources.push(source);
    destinations.push(destination);
  }
  graph.compile(&sources, &destinations)?;
  Ok(graph)
}
