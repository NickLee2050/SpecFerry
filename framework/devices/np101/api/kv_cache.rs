use super::sdk::{self, check};
use super::tensor::NativeTensor;
use super::{
  add_tensor, read_tensor, read_tensor_region_into, retain_tensor, upload_tensor_region, Context,
  Graph, KvSpec, Result, TensorId, TensorReadback,
};
use specferry_inference::sdk_timing::sdk_call;
use std::cell::{Cell, RefCell};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum KvWriteMode {
  #[default]
  CopyGraph,
  MappedHost,
}

struct View {
  handle: sdk::vx_tensor,
  context: Context,
}

impl Drop for View {
  fn drop(&mut self) {
    if !self.handle.is_null() && unsafe { sdk::vxReleaseTensor(&mut self.handle) } != 0 {
      self
        .context
        .release_failed("vxReleaseTensor failed for a KV slot view");
    }
  }
}

impl View {
  fn new(storage: &Graph, id: TensorId, spec: KvSpec, position: usize) -> Result<Self> {
    let mut start = [0, position.try_into()?, 0];
    let mut end = [
      spec.head_dim.try_into()?,
      (position + 1).try_into()?,
      spec.heads.try_into()?,
    ];
    let tensor = NativeTensor::get(storage, id)?;
    let handle = unsafe {
      sdk::vsi_nn_CreateViewTensor(
        storage.raw(),
        start.as_mut_ptr(),
        end.as_mut_ptr(),
        tensor.raw(),
      )
    };
    let view = Self {
      handle,
      context: storage.context().clone(),
    };
    if handle.is_null() {
      return Err("cannot create KV slot view".into());
    }
    check(
      unsafe { sdk::vxGetStatus(handle.cast()) },
      "create KV slot view",
    )?;
    Ok(view)
  }
}

struct CopyGraph {
  // Rust drops struct fields in declaration order. Release copy nodes before views.
  graph: Graph,
  slots: Vec<[View; 2]>,
  selected: Cell<Option<usize>>,
}

fn expose_destination(graph: &Graph, source: sdk::vx_tensor, view: &View) -> Result<()> {
  let mut node = unsafe { sdk::vxTensorCopyNode(graph.vx(), source, view.handle) };
  if node.is_null() {
    return Err("cannot create KV slot copy node".into());
  }
  let mut parameter = unsafe { sdk::vxGetParameterByIndex(node, 1) };
  let added = if parameter.is_null() {
    Err("KV copy node has no destination parameter".into())
  } else {
    let status = unsafe { sdk::vxAddParameterToGraph(graph.vx(), parameter) };
    let released = unsafe { sdk::vxReleaseParameter(&mut parameter) };
    check(released, "release KV destination parameter")
      .and_then(|_| check(status, "expose KV copy destination"))
  };
  check(
    unsafe { sdk::vxReleaseNode(&mut node) },
    "release KV copy node",
  )?;
  added
}

impl CopyGraph {
  fn new(
    storage: &Graph,
    ids: [TensorId; 2],
    sources: [sdk::vx_tensor; 2],
    spec: KvSpec,
  ) -> Result<Self> {
    let mut slots = Vec::with_capacity(spec.capacity);
    for pos in 0..spec.capacity {
      slots.push([
        View::new(storage, ids[0], spec, pos)?,
        View::new(storage, ids[1], spec, pos)?,
      ]);
    }
    let graph = Graph::new(storage.context(), 0, 0)?;
    for (source, view) in sources.into_iter().zip(&slots[0]) {
      expose_destination(&graph, source, view)?;
    }
    sdk_call("vxVerifyGraph", || {
      check(
        unsafe { sdk::vxVerifyGraph(graph.vx()) },
        "verify KV slot-copy graph",
      )
    })?;
    Ok(Self {
      graph,
      slots,
      selected: Cell::new(Some(0)),
    })
  }

  fn write(&self, position: usize, revalidations: &Cell<usize>) -> Result<()> {
    // Rebinding an unchanged destination can invalidate the initial verification.
    if self.selected.get() != Some(position) {
      self.selected.set(None);
      let labels = [
        "vxSetGraphParameterByIndex.key",
        "vxSetGraphParameterByIndex.value",
      ];
      for (index, (view, label)) in self.slots[position].iter().zip(labels).enumerate() {
        sdk_call(label, || {
          check(
            unsafe {
              sdk::vxSetGraphParameterByIndex(self.graph.vx(), index as u32, view.handle.cast())
            },
            "select KV destination",
          )
        })?;
      }
      self.selected.set(Some(position));
    }
    if !self.graph.is_verified() {
      revalidations.set(revalidations.get() + 1);
      sdk_call("vxVerifyGraph", || {
        check(
          unsafe { sdk::vxVerifyGraph(self.graph.vx()) },
          "reverify KV slot-copy graph",
        )
      })?;
    }
    sdk_call("vxProcessGraph", || {
      check(
        unsafe { sdk::vxProcessGraph(self.graph.vx()) },
        "write KV slot",
      )
    })
  }
}

enum Writer {
  Copy(CopyGraph),
  Mapped(RefCell<[Vec<u8>; 2]>),
}

pub struct KvCache {
  writer: Writer,
  storage: Graph,
  producer: Graph,
  spec: KvSpec,
  source: [TensorId; 2],
  ids: [TensorId; 2],
  completed: Cell<usize>,
  revalidations: Cell<usize>,
}

impl KvCache {
  pub fn new(
    context: &Context,
    producer: &Graph,
    key: TensorId,
    value: TensorId,
    spec: KvSpec,
    mode: KvWriteMode,
  ) -> Result<Self> {
    spec.validate()?;
    if !producer.same_context(context) {
      return Err("KV producer and storage must use one context".into());
    }
    let source = |id| {
      let tensor = NativeTensor::get(producer, id)?;
      if tensor.spec()? != spec.slot() {
        return Err("KV producer shape/dtype differs from the configured slot".into());
      }
      tensor.ordinary(true)
    };
    let sources = [source(key)?, source(value)?];
    let storage = Graph::new(context, 2, 0)?;
    let bytes = spec.tensor().bytes()?;
    if bytes > super::SEGMENT_PAYLOAD_LIMIT / 2 {
      return Err("KV storage exceeds the nonconstant payload limit".into());
    }
    let zeros = vec![0; bytes];
    let ids = [
      add_tensor(&storage, spec.tensor(), false, &zeros)?,
      add_tensor(&storage, spec.tensor(), false, &zeros)?,
    ];
    let writer = match mode {
      KvWriteMode::CopyGraph => Writer::Copy(CopyGraph::new(&storage, ids, sources, spec)?),
      KvWriteMode::MappedHost => Writer::Mapped(RefCell::default()),
    };
    Ok(Self {
      writer,
      storage,
      producer: producer.clone(),
      spec,
      source: [key, value],
      ids,
      completed: Cell::default(),
      revalidations: Cell::default(),
    })
  }

  pub fn write(&self, position: usize) -> Result<()> {
    if position >= self.capacity() {
      return Err("KV write position exceeds capacity".into());
    }
    match &self.writer {
      Writer::Copy(copy) => copy.write(position, &self.revalidations)?,
      Writer::Mapped(buffers) => {
        let mut buffers = buffers.borrow_mut();
        for (source, data) in self.source.into_iter().zip(buffers.iter_mut()) {
          read_tensor_region_into(&self.producer, source, [0; 3], self.spec.slot().shape, data)?;
        }
        let end = [self.spec.head_dim, position + 1, self.spec.heads];
        for (id, data) in self.ids.into_iter().zip(buffers.iter()) {
          upload_tensor_region(&self.storage, id, [0, position, 0], end, data)?;
        }
      }
    }
    self.completed.set(self.completed.get() + 1);
    Ok(())
  }

  pub fn retain_keys(&self, reader: &Graph) -> Result<TensorId> {
    retain_tensor(&self.storage, self.ids[0], reader)
  }

  pub fn retain_values(&self, reader: &Graph) -> Result<TensorId> {
    retain_tensor(&self.storage, self.ids[1], reader)
  }

  pub fn read_keys(&self, method: TensorReadback) -> Result<Vec<u8>> {
    read_tensor(&self.storage, self.ids[0], method)
  }

  pub fn read_values(&self, method: TensorReadback) -> Result<Vec<u8>> {
    read_tensor(&self.storage, self.ids[1], method)
  }

  pub fn spec(&self) -> KvSpec {
    self.spec
  }
  pub fn capacity(&self) -> usize {
    self.spec.capacity
  }
  pub fn writes(&self) -> usize {
    self.completed.get()
  }
  pub fn revalidations(&self) -> usize {
    self.revalidations.get()
  }
}
