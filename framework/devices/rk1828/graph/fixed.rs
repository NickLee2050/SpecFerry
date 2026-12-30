//! Fixed-shape, dense activations. The legacy graphs may omit strides or pad
//! singleton axes. Keep dynamic row and compact tensor checks independent.
use super::*;

#[derive(Clone, Copy)]
pub(crate) enum Scalar {
  F16,
  F32,
  I32,
}

fn dense_size(attr: &rknn3_tensor_attr, elements: usize, scalar: Scalar) -> Option<usize> {
  let (dtype, width) = match scalar {
    Scalar::F16 => (RKNN3_TENSOR_FLOAT16, 2),
    Scalar::F32 => (RKNN3_TENSOR_FLOAT32, 4),
    Scalar::I32 => (RKNN3_TENSOR_INT32, 4),
  };
  let shape = attr.shape.get(..attr.n_dims as usize)?;
  let strides = attr.stride.get(..attr.n_stride as usize)?;
  if shape.is_empty()
    || attr.dtype != dtype
    || attr.qnt_type != RKNN3_TENSOR_QNT_NONE
    || attr.n_elems as usize != elements
    || (!strides.is_empty() && strides.len() < shape.len())
  {
    return None;
  }
  let mut count = 1usize;
  for (index, &extent) in shape.iter().rev().enumerate() {
    if extent == 0
      || (extent > 1 && !strides.is_empty() && strides[strides.len() - 1 - index] != count as u64)
    {
      return None;
    }
    count = count.checked_mul(extent as usize)?;
  }
  (count == elements).then_some(count)?.checked_mul(width)
}

pub(crate) struct FixedPort<'graph> {
  port: Port<'graph>,
  bytes: usize,
}

impl Graph {
  /// A completed producer may lend both its unmodified residual input and
  /// its outputs to the next synchronous graph on the same device.
  pub(crate) fn run_with_fixed<const N: usize>(
    &self,
    links: [(&FixedPort<'_>, &FixedPort<'_>); N],
  ) -> Result<(), String> {
    if links.is_empty()
      || links
        .iter()
        .any(|(src, _)| !src.port.graph.output_ready.get())
    {
      return Err("Expected completed producers for fixed handoff".into());
    }
    self.execute(links.map(|(src, dst)| (&src.port, &dst.port)))
  }

  pub(crate) fn allocated_bytes(&self) -> u64 {
    LIMIT - self.handle.remaining
  }

  pub(crate) fn fixed(
    &self,
    name: &str,
    output: bool,
    elements: usize,
    scalar: Scalar,
  ) -> Result<FixedPort<'_>, String> {
    let port = self.bind_port(name, output)?;
    if self.handle.shape.get().is_some() {
      return Err("Expected fixed-shape RK1828 graph".into());
    }
    let bytes = dense_size(port.attr(), elements, scalar)
      .filter(|&size| size <= port.allocation_bytes())
      .ok_or_else(|| format!("Unexpected dense RK1828 tensor contract for {name}"))?;
    Ok(FixedPort { port, bytes })
  }
}

impl FixedPort<'_> {
  pub(crate) fn snapshot(&self) -> Result<Vec<u8>, String> {
    let mut data = vec![0; self.bytes];
    self.read(&mut data)?;
    Ok(data)
  }

  pub(crate) fn zero(&self) -> Result<(), String> {
    if self.port.output {
      return Err("Expected fixed input".into());
    }
    self.port.graph.output_ready.set(false);
    // The entire allocation rotates between past and present, including padding.
    unsafe { ptr::write_bytes(self.port.data(), 0, self.port.allocation_bytes()) };
    self.port.sync(None, 0)
  }

  pub(crate) fn write(&self, bytes: &[u8]) -> Result<(), String> {
    if bytes.len() != self.bytes {
      return Err("Unexpected fixed input size".into());
    }
    self.write_prefix(bytes)
  }

  pub(crate) fn write_prefix(&self, bytes: &[u8]) -> Result<(), String> {
    if self.port.output || bytes.is_empty() || bytes.len() > self.bytes {
      return Err("Invalid fixed input range".into());
    }
    self.port.graph.output_ready.set(false);
    // Fixed ports retain their validated size even when a state pair rotates.
    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), self.port.data(), bytes.len()) };
    self
      .port
      .sync((bytes.len() < self.bytes).then_some(0), bytes.len())
  }

  pub(crate) fn read(&self, bytes: &mut [u8]) -> Result<(), String> {
    if !self.port.output || !self.port.graph.output_ready.get() || bytes.len() != self.bytes {
      return Err("Expected a complete fixed graph output".into());
    }
    self.port.sync(None, 0)?;
    // The synchronous run populated the logical elements, excluding trailing padding.
    unsafe { ptr::copy_nonoverlapping(self.port.data(), bytes.as_mut_ptr(), self.bytes) };
    Ok(())
  }

  pub(crate) fn run_with(&self, source: &FixedPort<'_>) -> Result<(), String> {
    self.port.graph.run_with_rows([(&source.port, &self.port)])
  }
}

/// Fixed graphs rotate all recurrent, convolution and KV pairs after one run.
/// The separate hidden output remains readable for the subsequent handoff.
pub(crate) struct FixedState<'graph> {
  past: FixedPort<'graph>,
  present: FixedPort<'graph>,
  initialized: Cell<bool>,
}

impl<'graph> FixedState<'graph> {
  pub(crate) fn bind(
    graph: &'graph Graph,
    prefix: &str,
    key: &str,
    count: usize,
    scalar: Scalar,
    packed: bool,
  ) -> Result<Self, String> {
    let past = graph.fixed(&format!("{prefix}past_{key}"), false, count, scalar)?;
    let present = graph.fixed(&format!("{prefix}present_{key}"), true, count, scalar)?;
    let (a, b) = (&past.port, &present.port);
    if !a.exclusive()
      || !b.exclusive()
      || a.memory().size != b.memory().size
      || a.memory().core_id != b.memory().core_id
      || a.memory().mem_type != b.memory().mem_type
      || a.attr().core_id != b.attr().core_id
      || (packed && !same_layout(a.attr(), b.attr()))
    {
      return Err(format!(
        "Incompatible fixed state buffers for {prefix}{key}"
      ));
    }
    Ok(Self {
      past,
      present,
      initialized: Cell::new(false),
    })
  }

  pub(crate) fn reset(&self) -> Result<(), String> {
    self.past.zero()?;
    self.initialized.set(true);
    Ok(())
  }

  pub(crate) fn advance(&self) -> Result<(), String> {
    let graph = self.past.port.graph;
    if !graph.output_ready.get() {
      return Err("Cannot rotate state before a successful graph run".into());
    }
    std::mem::swap(
      &mut graph.handle.inputs.bindings.borrow_mut()[self.past.port.binding.index].mem,
      &mut graph.handle.outputs.bindings.borrow_mut()[self.present.port.binding.index].mem,
    );
    self.initialized.set(true);
    Ok(())
  }

  pub(crate) fn snapshot(&self) -> Result<Vec<u8>, String> {
    if !self.past.port.graph.output_ready.get() {
      return Err("Cannot snapshot state before a successful graph run".into());
    }
    self.read_input()
  }

  pub(crate) fn name(&self) -> Result<&str, String> {
    std::str::from_utf8(tensor_name(self.past.port.attr())?).map_err(|e| e.to_string())
  }

  pub(crate) fn read_input(&self) -> Result<Vec<u8>, String> {
    if !self.initialized.get() {
      return Err("Cannot read uninitialized state".into());
    }
    let port = &self.past.port;
    // An input now owns the last output. Its normal sync direction is reversed.
    check(
      unsafe {
        rknn3_mem_sync(
          port.graph.handle.context,
          port.tensor().mem,
          RKNN3_MEMORY_SYNC_FROM_DEVICE,
        )
      },
      "read fixed state",
    )?;
    let mut data = vec![0; self.past.bytes];
    unsafe { ptr::copy_nonoverlapping(port.data(), data.as_mut_ptr(), data.len()) };
    Ok(data)
  }
}

#[test]
fn fixed_ports_check_logical_strides_and_element_types() {
  let mut a = rknn3_tensor_attr {
    n_dims: 3,
    n_elems: 8,
    dtype: RKNN3_TENSOR_FLOAT32,
    qnt_type: RKNN3_TENSOR_QNT_NONE,
    ..Default::default()
  };
  a.shape[..3].copy_from_slice(&[2, 1, 4]);
  assert_eq!(dense_size(&a, 8, Scalar::F32), Some(32));
  assert_eq!(dense_size(&a, 8, Scalar::I32), None);
  a.n_stride = 4;
  a.stride[..4].copy_from_slice(&[12, 4, 9, 1]);
  assert_eq!(dense_size(&a, 8, Scalar::F32), Some(32));
  a.stride[1] = 8;
  assert_eq!(dense_size(&a, 8, Scalar::F32), None);
  a.n_stride = 1;
  assert_eq!(dense_size(&a, 8, Scalar::F32), None);
  a.n_stride = 0;
  a.shape[0] = 1;
  assert_eq!(dense_size(&a, 8, Scalar::F32), None);
}

#[derive(Clone, Copy)]
pub(crate) enum TransferOrder {
  Serial,
  Group,
  Tensor,
}

type Status = Result<(), String>;

fn ordered_transfer(
  order: TransferOrder,
  count: usize,
  group: usize,
  mut read: impl FnMut(usize) -> Status + Send,
  mut write: impl FnMut(usize) -> Status,
) -> Status {
  use std::sync::atomic::{AtomicBool, Ordering};
  use std::thread;
  if group == 0 || count == 0 || count % group != 0 {
    return Err("Expected a positive number of complete transfer groups".into());
  }
  let cancelled = AtomicBool::new(false);
  let mut checked_read = |i| {
    if cancelled.load(Ordering::Acquire) {
      return Ok(());
    }
    read(i).inspect_err(|_| cancelled.store(true, Ordering::Release))
  };
  let mut checked_write = |i| {
    if cancelled.load(Ordering::Acquire) {
      return Ok(());
    }
    write(i).inspect_err(|_| cancelled.store(true, Ordering::Release))
  };
  match order {
    TransferOrder::Serial => {
      for index in 0..count {
        read(index)?;
        write(index)?;
      }
    }
    TransferOrder::Group => {
      // One group of lookahead. The reader joins even if the writer fails.
      (0..group).try_for_each(&mut checked_read)?;
      for start in (0..count).step_by(group) {
        let next = start + group;
        thread::scope(|scope| -> Status {
          let task = if next < count {
            Some(
              thread::Builder::new()
                .spawn_scoped(scope, || {
                  (next..next + group).try_for_each(&mut checked_read)
                })
                .map_err(|e| e.to_string())?,
            )
          } else {
            None
          };
          (start..next).try_for_each(&mut checked_write)?;
          if let Some(task) = task {
            task.join().map_err(|_| "State group reader panicked")??;
          }
          Ok(())
        })?;
      }
    }
    TransferOrder::Tensor => {
      thread::scope(|scope| -> Status {
        let (sender, receiver) = std::sync::mpsc::channel();
        let worker = thread::Builder::new()
          .spawn_scoped(scope, move || -> Status {
            for i in 0..count {
              checked_read(i)?;
              if sender.send(i).is_err() {
                break;
              }
            }
            Ok(())
          })
          .map_err(|e| e.to_string())?;
        for index in receiver {
          checked_write(index)?;
        }
        worker.join().map_err(|_| "State reader panicked")?
      })?;
    }
  }
  Ok(())
}

impl FixedState<'_> {
  /// Publish a completed producer buffer only after SDK synchronization. Read
  /// workers never touch graph bindings or the destination graph's SDK context.
  pub(crate) fn transfer(
    order: TransferOrder,
    group: usize,
    sources: &[&Self],
    targets: &[Self],
  ) -> Status {
    struct Reader(rknn3_context, *mut rknn3_tensor_mem);
    // Private to this scope. The owning graphs stay borrowed through all joins.
    // Exactly one thread synchronizes the sources and none can run or rebind.
    unsafe impl Send for Reader {}
    let owner = targets
      .first()
      .ok_or("Missing state targets")?
      .past
      .port
      .graph;
    if sources.len() != targets.len() {
      return Err("Mismatched state counts".into());
    }
    let mut readers = Vec::with_capacity(sources.len());
    for (source, target) in sources.iter().zip(targets) {
      let (from, to) = (&source.past.port, &target.past.port);
      if !ptr::eq(owner, to.graph)
        || owner.handle.context == from.graph.handle.context
        || !from.graph.output_ready.get()
        || !source.initialized.get()
        || from.attr().dtype != to.attr().dtype
        || source.past.bytes != target.past.bytes
        || ptr::eq(from.memory(), to.memory())
      {
        return Err("Incompatible fixed state transfer".into());
      }
      readers.push(Reader(from.graph.handle.context, from.tensor().mem));
    }
    owner.output_ready.set(false);
    ordered_transfer(
      order,
      readers.len(),
      group,
      move |i| {
        let reader = &readers[i];
        check(
          unsafe { rknn3_mem_sync(reader.0, reader.1, RKNN3_MEMORY_SYNC_FROM_DEVICE) },
          "read producer state",
        )
      },
      |i| {
        // The two independently owned ports have equal validated logical sizes.
        let to = &targets[i].past.port;
        unsafe {
          ptr::copy(
            sources[i].past.port.data(),
            to.data(),
            targets[i].past.bytes,
          )
        };
        to.sync(None, 0)?;
        targets[i].initialized.set(true);
        Ok(())
      },
    )
  }
}

#[test]
fn mixed_state_copy_preserves_order_and_propagates_both_worker_faults() {
  use std::sync::atomic::{AtomicBool, Ordering};
  for order in [
    TransferOrder::Serial,
    TransferOrder::Group,
    TransferOrder::Tensor,
  ] {
    let ready = [const { AtomicBool::new(false) }; 48];
    let mut expected = 0;
    ordered_transfer(
      order,
      48,
      8,
      |i| {
        ready[i].store(true, Ordering::Relaxed);
        Ok(())
      },
      |i| {
        assert_eq!(i, expected);
        assert!(ready[i].load(Ordering::Relaxed));
        expected += 1;
        Ok(())
      },
    )
    .unwrap();
    assert_eq!(expected, 48);
    assert!(ordered_transfer(order, 47, 8, |_| Ok(()), |_| Ok(())).is_err());
    for fail_read in [true, false] {
      let fail = |i, reading| {
        if i == 10 && fail_read == reading {
          Err("transfer".to_owned())
        } else {
          Ok(())
        }
      };
      assert!(ordered_transfer(order, 48, 8, |i| fail(i, true), |i| fail(i, false)).is_err());
    }
  }
}
