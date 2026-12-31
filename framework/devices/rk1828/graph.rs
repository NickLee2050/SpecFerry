#[path = "graph/native.rs"]
mod backend;
pub(crate) use backend::fixed::{FixedPort, FixedState, Scalar, TransferOrder};

use crate::timing::Activity;
use backend::{Binding, Handle};
use std::mem::size_of_val;
use std::{cell::Cell, ffi::OsStr, path::Path, ptr};

#[repr(i32)]
pub enum TensorLayout {
  Nchw,
  Nc1hwc2,
  Undefined,
}

#[derive(Clone, Copy)]
enum Layout {
  Fixed(usize),
  Dynamic(usize),
}

pub struct Graph {
  handle: Handle,
  port_counts: (u32, u32),
  shape_count: usize,
  output_ready: Cell<bool>,
}

impl Graph {
  /// Native SDK snapshot of free bytes on this card, indexed by physical core.
  /// Check whole-card and host budgets separately. This is neither a reservation
  /// nor a release check. Query only outside timed work on a supervised device.
  pub fn free_bytes(&self) -> Result<[u64; 8], String> {
    self.handle.free_bytes()
  }

  pub fn open(
    device: &OsStr,
    directory: &Path,
    inputs: u32,
    outputs: u32,
    first_core: u32,
  ) -> Result<Self, String> {
    Self::open_with_output_capacity(device, directory, inputs, outputs, first_core, 0)
  }

  /// Reserve extra backing for a single output consumed by a more padded input.
  /// This does not relax any row, device or core compatibility checks.
  pub fn open_with_output_capacity(
    device: &OsStr,
    directory: &Path,
    inputs: u32,
    outputs: u32,
    first_core: u32,
    output_capacity: usize,
  ) -> Result<Self, String> {
    Self::open_layout(
      device,
      directory,
      inputs,
      outputs,
      first_core,
      Layout::Fixed(output_capacity),
    )
  }

  pub fn open_pair(
    device: &OsStr,
    directory: &Path,
    inputs: u32,
    outputs: u32,
    first_core: u32,
  ) -> Result<Self, String> {
    Self::open_multi(device, directory, inputs, outputs, first_core, 2)
  }

  pub fn open_multi(
    device: &OsStr,
    directory: &Path,
    inputs: u32,
    outputs: u32,
    first_core: u32,
    shape_count: usize,
  ) -> Result<Self, String> {
    Self::open_layout(
      device,
      directory,
      inputs,
      outputs,
      first_core,
      Layout::Dynamic(shape_count),
    )
  }

  fn open_layout(
    device: &OsStr,
    directory: &Path,
    inputs: u32,
    outputs: u32,
    first_core: u32,
    layout: Layout,
  ) -> Result<Self, String> {
    let handle = Handle::open(device, directory, inputs, outputs, first_core, layout)?;
    Ok(Self {
      handle,
      port_counts: (inputs, outputs),
      shape_count: match layout {
        Layout::Fixed(_) => 1,
        Layout::Dynamic(n) => n,
      },
      output_ready: Cell::new(false),
    })
  }

  pub fn shape_count(&self) -> usize {
    self.shape_count
  }

  /// Look up one unambiguous compiled shape, without switching the graph.
  pub fn find_shape(
    &self,
    name: &str,
    output: bool,
    layout: TensorLayout,
    shape: &[u32],
  ) -> Result<u32, String> {
    self.handle.find_shape(name, output, layout, shape)
  }

  /// Counts checked by the backend when opening this graph.
  pub(crate) fn port_counts(&self) -> (u32, u32) {
    self.port_counts
  }

  /// Change a dynamic shape between executions. Rebind all ports afterwards.
  pub fn switch_shape(&mut self, id: u32) -> Result<(), String> {
    self.select_shape(id)
  }

  /// Called between synchronous executions, before binding any row ports.
  pub(crate) fn select_shape(&self, id: u32) -> Result<(), String> {
    if self.handle.current_shape() == Some(id as usize) {
      return Ok(());
    }
    self.output_ready.set(false);
    self.handle.select_shape(id)
  }

  pub fn core_mask(&self) -> u32 {
    self.handle.core_mask()
  }

  pub fn bind(&self, name: &str, output: bool, expected_bytes: usize) -> Result<Port<'_>, String> {
    let port = self.bind_row(name, output)?;
    if port.row_bytes() != expected_bytes {
      return Err(format!(
        "{name}: expected {expected_bytes} bytes, got {}",
        port.row_bytes()
      ));
    }
    Ok(port)
  }

  pub fn bind_row(&self, name: &str, output: bool) -> Result<Port<'_>, String> {
    let port = self.bind_port(name, output)?;
    if port.row_bytes() == 0 {
      return Err(format!("{name}: expected a packed FP16 row"));
    }
    Ok(port)
  }

  pub fn bind_port(&self, name: &str, output: bool) -> Result<Port<'_>, String> {
    let binding = self.handle.bind_port(name, output)?;
    Ok(Port {
      graph: self,
      binding,
      output,
      ranged_write: false,
    })
  }

  pub fn bind_fp16_tensor(
    &self,
    name: &str,
    output: bool,
    layout: TensorLayout,
    shape: &[u32],
  ) -> Result<Fp16Tensor<'_>, String> {
    let port = self.bind_port(name, output)?;
    port
      .check_layout(layout, shape)
      .map_err(|error| format!("Bind {name}: {error}"))?;
    Ok(Fp16Tensor(port))
  }

  pub fn run(&self) -> Result<(), String> {
    self.execute::<0>([])
  }

  /// Use the owning graph's input for both calls. Upload it here so a temporary
  /// alias from a previous run can never be mistaken for the current row.
  pub(crate) fn run_with_shared_input(
    &self,
    owner: &Port<'_>,
    target: &Port<'_>,
    bytes: &[u8],
  ) -> Result<(), String> {
    owner.write_row(bytes)?;
    self.execute([(owner, target)])
  }

  /// Upload an FP16 batch to the residual owner, then lend it to a synchronous
  /// projection. This does not change the projection's permanent input binding.
  pub(crate) fn run_with_shared_tensor(
    &self,
    owner: &Fp16Tensor<'_>,
    target: &Fp16Tensor<'_>,
    values: &[u16],
  ) -> Result<(), String> {
    if owner.0.output || target.0.output || !ptr::eq(self, target.0.graph) {
      return Err("Expected two graph inputs for a shared tensor".into());
    }
    owner.write(values)?;
    self.execute([(&owner.0, &target.0)])
  }

  /// Borrow one completed producer tensor for this synchronous call only.
  pub fn run_with_tensor(
    &self,
    source: &Fp16Tensor<'_>,
    target: &Fp16Tensor<'_>,
  ) -> Result<(), String> {
    self.run_with_rows([(&source.0, &target.0)])
  }

  /// Borrow only outputs from completed producers.
  pub(crate) fn run_with_rows<const N: usize>(
    &self,
    rows: [(&Port<'_>, &Port<'_>); N],
  ) -> Result<(), String> {
    for (source, _) in rows {
      if !source.output || !source.graph.output_ready.get() {
        return Err("Expected a completed producer output".into());
      }
    }
    self.execute(rows)
  }

  fn execute<const N: usize>(&self, rows: [(&Port<'_>, &Port<'_>); N]) -> Result<(), String> {
    self.output_ready.set(false);
    for (_, target) in rows {
      if target.output || !ptr::eq(self, target.graph) {
        return Err("Expected a borrowed input of this graph".into());
      }
    }
    let _timer = Activity::Graph.start();
    self.execute_bound(rows)?;
    self.output_ready.set(true);
    Ok(())
  }

  pub fn close(mut self) -> Result<(), String> {
    self.handle.release()
  }
}

pub struct Port<'graph> {
  graph: &'graph Graph,
  binding: Binding,
  output: bool,
  ranged_write: bool,
}

pub struct Fp16Tensor<'graph>(Port<'graph>);

impl Fp16Tensor<'_> {
  pub fn allocation_bytes(&self) -> usize {
    self.0.allocation_bytes()
  }

  pub fn write_range(&self, byte_offset: usize, values: &[u16]) -> Result<(), String> {
    self.upload(Region::Range(byte_offset), values)
  }

  pub fn read_range(&self, byte_offset: usize, values: &mut [u16]) -> Result<(), String> {
    self.download(Region::Range(byte_offset), values)
  }

  pub fn write(&self, values: &[u16]) -> Result<(), String> {
    self.upload(Region::Tensor, values)
  }

  pub fn read(&self, values: &mut [u16]) -> Result<(), String> {
    self.download(Region::Tensor, values)
  }

  fn upload(&self, region: Region, values: &[u16]) -> Result<(), String> {
    // Every u16 is initialized and has no padding. Preserve native FP16 byte order.
    let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) };
    self.0.upload(region, bytes)
  }

  fn download(&self, region: Region, values: &mut [u16]) -> Result<(), String> {
    // The exclusive borrow covers the entire transfer, and all bit patterns are valid.
    let bytes =
      unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), size_of_val(values)) };
    self.0.download(region, bytes)
  }

  pub fn zero(&self) -> Result<(), String> {
    self.0.zero()
  }

  pub fn commit_to(&self, input: &Self) -> Result<(), String> {
    self.0.commit_to(&input.0)
  }

  /// Rotate dedicated buffers before the next run, after all snapshots and output reads.
  pub(crate) fn swap_state_with(&self, input: &Self) -> Result<(), String> {
    let (output, input) = (&self.0, &input.0);
    if !output.output
      || input.output
      || !ptr::eq(output.graph, input.graph)
      || !output.graph.output_ready.get()
    {
      return Err("State exchange requires an output and input of the completed graph".into());
    }
    // Fail closed. On success the previous output now backs the input.
    output.graph.output_ready.set(false);
    output.swap(input)
  }
}

enum Region {
  Row,
  Tensor,
  Range(usize),
}

impl Port<'_> {
  /// Transfer just the contiguous FP16 row. The consumer still owns its
  /// original, possibly larger, allocation for every graph invocation.
  pub(crate) fn enable_ranged_write(&mut self, expected_allocation: usize) -> Result<(), String> {
    // The port borrows this allocation for the lifetime of its owning graph.
    let allocation = self.allocation_bytes();
    if self.output
      || self.row_bytes() == 0
      || self.row_bytes() >= allocation
      || allocation != expected_allocation
    {
      return Err(format!(
        "Expected a padded input allocation of {expected_allocation} bytes, got \
          {allocation} for {} bytes",
        self.row_bytes()
      ));
    }
    self.ranged_write = true;
    Ok(())
  }

  pub fn row_bytes(&self) -> usize {
    self.binding.fp16_row_bytes
  }

  pub fn transfer_to(&self, input: &Port<'_>) -> Result<(), String> {
    let _timer = Activity::Transfer.start();
    if !self.output || !self.graph.output_ready.get() || input.output {
      return Err("Handoff requires a completed graph output and a graph input".into());
    }
    input.graph.output_ready.set(false);
    self.copy_row(input)
  }

  pub fn zero(&self) -> Result<(), String> {
    if self.output {
      return Err("State initialization requires an input".into());
    }
    self.graph.output_ready.set(false);
    self.clear()
  }

  pub fn commit_to(&self, input: &Port<'_>) -> Result<(), String> {
    let _timer = Activity::Transfer.start();
    if !self.output
      || !self.graph.output_ready.get()
      || input.output
      || !ptr::eq(self.graph, input.graph)
    {
      return Err("State commit requires an output and input of the completed graph".into());
    }
    // State writeback updates inputs. Other outputs from the completed run remain readable.
    self.commit(input)
  }

  pub fn write_row(&self, source: &[u8]) -> Result<(), String> {
    self.upload(Region::Row, source)
  }

  pub fn read_row(&self, destination: &mut [u8]) -> Result<(), String> {
    self.download(Region::Row, destination)
  }

  fn upload(&self, region: Region, source: &[u8]) -> Result<(), String> {
    let _timer = Activity::Write.start();
    if self.output {
      return Err("Write requires a graph input".into());
    }
    self.graph.output_ready.set(false);
    let region = if matches!(region, Region::Row) && self.ranged_write {
      if source.len() != self.row_bytes() {
        return Err("Expected a complete FP16 input row".into());
      }
      Region::Range(0)
    } else {
      region
    };
    self.write_bytes(region, source)
  }

  fn download(&self, region: Region, destination: &mut [u8]) -> Result<(), String> {
    let _timer = Activity::Read.start();
    if !self.output || !self.graph.output_ready.get() {
      return Err("Read requires an output from a completed graph run".into());
    }
    self.read_bytes(region, destination)
  }
}
