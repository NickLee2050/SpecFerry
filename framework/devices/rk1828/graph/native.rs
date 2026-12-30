//! Synchronous RKNN3 graph backend. All SDK allocations belong to one handle.
//! A Port borrows its graph and stores a slot, never an allocation address.
use super::{Graph, Layout, Port, Region, TensorLayout};
use crate::sdk::*;
use std::cell::{Cell, RefCell};
use std::ffi::{CString, OsStr};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr;

// Resolve every graph call to a host fixture when testing the library. Never
// open a device to execute synthetic model files, even with a real SDK linked.
#[cfg(test)]
#[path = "../../../../tests/unit/devices/rk1828/qwen_sdk.rs"]
mod mock;
#[cfg(test)]
use mock::{
  rknn3_create_mem, rknn3_destroy, rknn3_destroy_mem, rknn3_init, rknn3_load_model_from_path,
  rknn3_mem_sync, rknn3_mem_sync_range, rknn3_model_init, rknn3_query, rknn3_run, rknn3_set_shape,
};

#[path = "fixed.rs"]
pub(crate) mod fixed;
#[path = "layout.rs"]
mod layout;
use layout::{check_region, compact, packing, row_bytes, same_layout, same_shape};

const MAX_PORTS: usize = 128;
const LIMIT: u64 = 1 << 30;

pub(super) struct Binding {
  index: usize,
  shape: Option<usize>,
  pub(super) fp16_row_bytes: usize,
}

#[derive(Default)]
struct Ports {
  attributes: Vec<Vec<rknn3_tensor_attr>>,
  bindings: RefCell<Vec<rknn3_tensor>>,
}

pub(super) struct Handle {
  context: rknn3_context,
  open: bool,
  device: CString,
  core_mask: u32,
  shape: Cell<Option<usize>>,
  inputs: Ports,
  outputs: Ports,
  allocations: Vec<*mut rknn3_tensor_mem>,
  remaining: u64,
}

impl Handle {
  pub(super) fn open(
    device: &OsStr,
    directory: &Path,
    inputs: u32,
    outputs: u32,
    first_core: u32,
    layout: Layout,
  ) -> Result<Self, String> {
    let (reserve, shape_count) = match layout {
      Layout::Fixed(capacity) => (capacity as u64, 1),
      Layout::Dynamic(n) if (2..=RKNN3_MAX_DYNAMIC_SHAPE_NUM as usize).contains(&n) => (0, n),
      _ => return Err("Invalid RK1828 shape count".into()),
    };
    let model = directory.join("model.rknn");
    let weights = directory.join("model.weight");
    if !model.is_file() || !weights.is_file() {
      return Err("Missing model.rknn or model.weight".into());
    }
    if !(1..=LIMIT).contains(&weights.metadata().map_err(|e| e.to_string())?.len()) {
      return Err("Compiled RK1828 weights exceed the supported payload or are empty".into());
    }
    let cstring = |s: &OsStr| CString::new(s.as_bytes()).map_err(|e| e.to_string());
    let model = cstring(model.as_os_str())?;
    let weights = cstring(weights.as_os_str())?;
    let device = cstring(device)?;
    let mut options = rknn3_init_extend {
      device_id: device.as_ptr().cast_mut(),
      ..Default::default()
    };
    let mut context = 0;
    check(
      unsafe { rknn3_init(&mut context, &mut options) },
      "rknn3_init",
    )?;
    // Install the cleanup guard before any further fallible operation.
    let mut handle = Self {
      context,
      open: true,
      device,
      core_mask: 0,
      shape: Cell::new((shape_count > 1).then_some(0)),
      inputs: Ports::default(),
      outputs: Ports::default(),
      allocations: Vec::new(),
      remaining: LIMIT,
    };
    check(
      unsafe { rknn3_load_model_from_path(context, model.as_ptr(), weights.as_ptr()) },
      "load model",
    )?;
    let cores = handle.query(RKNN3_QUERY_CORE_NUMBER, 0u32)?;
    if !(1..=8).contains(&cores) || first_core > 8 - cores {
      return Err("Invalid compiled RK1828 core count".into());
    }
    handle.core_mask = ((1 << cores) - 1) << first_core;
    let mut config = rknn3_config {
      run_core_mask: handle.core_mask,
      ..Default::default()
    };
    check(
      unsafe { rknn3_model_init(context, &mut config) },
      "initialize RK1828 model",
    )?;
    let count = handle.query(RKNN3_QUERY_IN_OUT_NUM, rknn3_input_output_num::default())?;
    if count.n_input != inputs || count.n_output != outputs {
      return Err("Compiled graph has an unexpected number of ports".into());
    }
    if shape_count > 1 {
      let shapes = handle.query(
        RKNN3_QUERY_DYNAMIC_SHAPE_CONFIG,
        rknn3_shape_config::default(),
      )?;
      // One M1 shape and either one or two Prefill widths share the expert weights.
      let routed_ffn = matches!(shape_count, 2 | 3) && cores == 8 && inputs == 2 && outputs == 1;
      if (cores != 1 && !routed_ffn) || shapes.n_shapes as usize != shape_count {
        return Err(format!(
          "Expected {shape_count} shapes on one core or a two/three-shape eight-core FFN, \
           got {} shapes on {cores} cores with {inputs} inputs and {outputs} outputs",
          shapes.n_shapes
        ));
      }
    }
    let joined = inputs == 3 && outputs == 3;
    if reserve != 0 && outputs != 1 && !joined {
      return Err("Unsupported reserved output capacity".into());
    }
    handle.inputs = handle.allocate(inputs, RKNN3_QUERY_INPUT_ATTR, 0, shape_count)?;
    handle.outputs = handle.allocate(outputs, RKNN3_QUERY_OUTPUT_ATTR, reserve, shape_count)?;
    if reserve != 0 && joined {
      for key in ["output", "projection", "next_attn_scales"] {
        handle.bind_port(key, true)?;
      }
    }
    Ok(handle)
  }

  pub(super) fn free_bytes(&self) -> Result<[u64; 8], String> {
    let info: rknn3_dev_mem_info = self.query(RKNN3_QUERY_DEVICE_MEM_INFO, Default::default())?;
    if info.node_num != 8
      || info.node_mem_info[..8]
        .iter()
        .any(|n| n.total == 0 || n.free > n.total)
    {
      return Err("Invalid RK1828 core memory report".into());
    }
    Ok(std::array::from_fn(|i| info.node_mem_info[i].free))
  }

  fn query<T>(&self, command: rknn3_query_cmd, mut value: T) -> Result<T, String> {
    // Private call sites supply the corresponding SDK POD for each command.
    check(
      unsafe {
        rknn3_query(
          self.context,
          command,
          ptr::addr_of_mut!(value).cast(),
          std::mem::size_of::<T>() as u64,
        )
      },
      "query RK1828 graph",
    )?;
    Ok(value)
  }

  fn allocate(
    &mut self,
    count: u32,
    command: rknn3_query_cmd,
    reserve: u64,
    shape_count: usize,
  ) -> Result<Ports, String> {
    if count == 0 || count as usize > MAX_PORTS {
      return Err("Invalid graph port count".into());
    }
    let query_ports = || {
      (0..count)
        .map(|index| {
          self.query(
            command,
            rknn3_tensor_attr {
              index,
              ..Default::default()
            },
          )
        })
        .collect::<Result<Vec<_>, _>>()
    };
    let mut ports = Ports::default();
    for id in 1..shape_count {
      check(
        unsafe { rknn3_set_shape(self.context, id as i32) },
        "select alternate shape",
      )?;
      ports.attributes.push(query_ports()?);
    }
    if shape_count > 1 {
      check(
        unsafe { rknn3_set_shape(self.context, 0) },
        "restore default shape",
      )?;
    }
    ports.attributes.insert(0, query_ports()?);
    for index in 0..count as usize {
      let attr = &ports.attributes[0][index];
      let key = tensor_name(attr)?;
      if attr.aligned_size == 0
        || ports.attributes[0][..index]
          .iter()
          .any(|a| tensor_name(a).ok() == Some(key))
      {
        return Err("Invalid or duplicate port".into());
      }
      let mut size = attr.aligned_size;
      if count == 1 || key == b"output" {
        size = size.max(reserve);
      }
      for other in ports.attributes.iter().skip(1).map(|list| &list[index]) {
        if key != tensor_name(other)?
          || attr.core_id != other.core_id
          || attr.dtype != other.dtype
          || other.aligned_size == 0
        {
          return Err("Incompatible alternate tensor".into());
        }
        size = size.max(other.aligned_size);
      }
      if size > self.remaining {
        return Err("Graph tensor payload exceeds 1 GiB".into());
      }
      let mem = unsafe {
        rknn3_create_mem(
          self.context,
          size,
          attr.core_id,
          RKNN3_FLAG_MEMORY_CACHEABLE,
        )
      };
      if mem.is_null() {
        return Err(format!(
          "Allocation failed for {}",
          String::from_utf8_lossy(key)
        ));
      }
      self.allocations.push(mem);
      let allocation = unsafe { &*mem };
      if allocation.virt_addr.is_null() || !(size..=self.remaining).contains(&allocation.size) {
        return Err("Invalid RK1828 allocation".into());
      }
      self.remaining -= allocation.size;
      // The attribute vectors never change length after binding.
      ports.bindings.get_mut().push(rknn3_tensor {
        mem,
        attr: (attr as *const rknn3_tensor_attr).cast_mut(),
      });
    }
    Ok(ports)
  }

  pub(super) fn current_shape(&self) -> Option<usize> {
    self.shape.get()
  }

  pub(super) fn find_shape(
    &self,
    key: &str,
    output: bool,
    layout: TensorLayout,
    shape: &[u32],
  ) -> Result<u32, String> {
    let index = self.bind_port(key, output)?.index;
    let mut found = None;
    for (id, attrs) in self.ports(output).attributes.iter().enumerate() {
      if matches_fp16(&attrs[index], &layout, shape) && found.replace(id as u32).is_some() {
        return Err(format!("Multiple shapes match port {key}"));
      }
    }
    found.ok_or_else(|| format!("No matching FP16 shape at port {key}"))
  }

  pub(super) fn select_shape(&self, id: u32) -> Result<(), String> {
    let index = id as usize;
    if self.shape.get().is_none() || index >= self.inputs.attributes.len() {
      return Err("No such dynamic shape".into());
    }
    check(
      unsafe { rknn3_set_shape(self.context, id as i32) },
      "switch graph shape",
    )?;
    for ports in [&self.inputs, &self.outputs] {
      for (tensor, attr) in ports
        .bindings
        .borrow_mut()
        .iter_mut()
        .zip(&ports.attributes[index])
      {
        // The SDK reads caller-supplied descriptors during synchronous execution.
        tensor.attr = (attr as *const rknn3_tensor_attr).cast_mut();
      }
    }
    self.shape.set(Some(index));
    Ok(())
  }

  pub(super) fn core_mask(&self) -> u32 {
    self.core_mask
  }

  fn ports(&self, output: bool) -> &Ports {
    if output {
      &self.outputs
    } else {
      &self.inputs
    }
  }

  pub(super) fn bind_port(&self, key: &str, output: bool) -> Result<Binding, String> {
    let ports = self.ports(output);
    let attrs = &ports.attributes[self.shape.get().unwrap_or(0)];
    let index = attrs
      .iter()
      .position(|attr| tensor_name(attr).ok() == Some(key.as_bytes()))
      .ok_or_else(|| format!("Missing graph port {key}"))?;
    Ok(Binding {
      index,
      shape: self.shape.get(),
      fp16_row_bytes: row_bytes(&attrs[index]),
    })
  }

  pub(super) fn release(&mut self) -> Result<(), String> {
    if !std::mem::take(&mut self.open) {
      return Ok(());
    }
    let mut result = Ok(());
    for mem in self.allocations.drain(..) {
      result = result.and(check(
        unsafe { rknn3_destroy_mem(self.context, mem) },
        "destroy tensor",
      ));
    }
    result.and(check(
      unsafe { rknn3_destroy(self.context) },
      "release graph",
    ))
  }
}

impl Drop for Handle {
  fn drop(&mut self) {
    let _ = self.release();
  }
}

impl Graph {
  pub(super) fn execute_bound<const N: usize>(
    &self,
    rows: [(&Port<'_>, &Port<'_>); N],
  ) -> Result<(), String> {
    let owner = &self.handle;
    let fixed = owner.inputs.bindings.borrow();
    if N > fixed.len() {
      return Err("Too many borrowed inputs".into());
    }
    // Never leave a borrowed buffer in a permanent slot, even on SDK failure.
    let mut scratch = [rknn3_tensor::default(); MAX_PORTS];
    let inputs = if N == 0 {
      fixed.as_ptr()
    } else {
      scratch[..fixed.len()].copy_from_slice(&fixed);
      for (source, target) in rows {
        source.check_current()?;
        target.check_current()?;
        let other = &source.graph.handle;
        let index = target.binding.index;
        let from = source.memory();
        let to = target.memory();
        if ptr::eq(source.graph, self)
          || owner.device.as_bytes().is_empty()
          || owner.device != other.device
          || scratch[index].mem != fixed[index].mem
          || !layout::can_borrow(other.core_mask, owner.core_mask, source.attr(), from.size)
          || !layout::can_borrow(other.core_mask, owner.core_mask, target.attr(), to.size)
          || !source.compatible(target)
          || (!other.core_mask.is_power_of_two() && from.core_id != source.attr().core_id)
          || from.size < target.attr().aligned_size
          || ptr::eq(from, to)
        {
          return Err("Incompatible or duplicate borrowed RK1828 input".into());
        }
        scratch[index].mem = source.tensor().mem;
      }
      scratch.as_ptr()
    };
    let mut outputs = owner.outputs.bindings.borrow_mut();
    check(
      unsafe {
        rknn3_run(
          owner.context,
          inputs,
          self.port_counts.0,
          outputs.as_mut_ptr(),
          self.port_counts.1,
        )
      },
      "execute graph",
    )
  }
}

fn matches_fp16(a: &rknn3_tensor_attr, layout: &TensorLayout, shape: &[u32]) -> bool {
  let expected = match layout {
    TensorLayout::Nchw => RKNN3_TENSOR_NCHW,
    TensorLayout::Nc1hwc2 => RKNN3_TENSOR_NC1HWC2,
    TensorLayout::Undefined => RKNN3_TENSOR_UNDEFINED,
  };
  a.layout == expected && compact(a, RKNN3_TENSOR_FLOAT16) && &a.shape[..a.n_dims as usize] == shape
}

impl Port<'_> {
  fn check_current(&self) -> Result<(), String> {
    if self.binding.shape != self.graph.handle.current_shape() {
      return Err("Rebind port after selecting a different shape".into());
    }
    Ok(())
  }
  fn tensor(&self) -> rknn3_tensor {
    self.graph.handle.ports(self.output).bindings.borrow()[self.binding.index]
  }

  fn attr(&self) -> &rknn3_tensor_attr {
    let handle = &self.graph.handle;
    &handle.ports(self.output).attributes[handle.shape.get().unwrap_or(0)][self.binding.index]
  }

  fn memory(&self) -> &rknn3_tensor_mem {
    // Only a dedicated allocation from this graph can replace a slot's memory.
    // The graph outlives all its ports, and release consumes the graph.
    unsafe { &*self.tensor().mem }
  }

  fn compatible(&self, input: &Self) -> bool {
    same_layout(self.attr(), input.attr())
      && self.attr().core_id == input.attr().core_id
      && self.memory().core_id == input.memory().core_id
      && self.memory().mem_type == input.memory().mem_type
  }

  pub(super) fn allocation_bytes(&self) -> usize {
    self.memory().size as usize
  }

  pub(super) fn check_layout(&self, layout: TensorLayout, shape: &[u32]) -> Result<(), String> {
    if !matches_fp16(self.attr(), &layout, shape) {
      return Err("Unexpected compact FP16 tensor layout".into());
    }
    Ok(())
  }

  fn sync(&self, offset: Option<usize>, bytes: usize) -> Result<(), String> {
    let owner = &self.graph.handle;
    let mode = if self.output {
      RKNN3_MEMORY_SYNC_FROM_DEVICE
    } else {
      RKNN3_MEMORY_SYNC_TO_DEVICE
    };
    let mem = self.tensor().mem;
    let aligned = self.attr().aligned_size;
    let range = if let Some(offset) = offset {
      Some((offset as u64, bytes as u64))
    } else if owner.shape.get().is_some() && aligned < self.memory().size {
      Some((0, aligned))
    } else {
      None
    };
    let status = unsafe {
      match range {
        Some((start, len)) => rknn3_mem_sync_range(owner.context, mem, mode, start, len),
        None => rknn3_mem_sync(owner.context, mem, mode),
      }
    };
    check(status, "synchronize tensor").map_err(|e| format!("{e} (mode {mode}, range {range:?})"))
  }

  fn data(&self) -> *mut u8 {
    self.memory().virt_addr.cast()
  }

  pub(super) fn write_bytes(&self, region: Region, bytes: &[u8]) -> Result<(), String> {
    self.check_current()?;
    let offset = check_region(self.attr(), region, bytes.len())?;
    // check_region bounds both copies by aligned_size, checked at allocation time.
    unsafe {
      ptr::copy_nonoverlapping(
        bytes.as_ptr(),
        self.data().add(offset.unwrap_or(0)),
        bytes.len(),
      )
    }
    self.sync(offset, bytes.len())
  }

  pub(super) fn read_bytes(&self, region: Region, bytes: &mut [u8]) -> Result<(), String> {
    self.check_current()?;
    let offset = check_region(self.attr(), region, bytes.len())?;
    self.sync(offset, bytes.len())?;
    unsafe {
      ptr::copy_nonoverlapping(
        self.data().add(offset.unwrap_or(0)),
        bytes.as_mut_ptr(),
        bytes.len(),
      )
    }
    Ok(())
  }

  pub(super) fn clear(&self) -> Result<(), String> {
    self.check_current()?;
    if self.attr().qnt_type != RKNN3_TENSOR_QNT_NONE {
      return Err("State initialization requires an unquantized input".into());
    }
    unsafe { ptr::write_bytes(self.data(), 0, self.attr().aligned_size as usize) }
    self.sync(None, 0)
  }

  fn copy_to(&self, input: &Self, len: usize) -> Result<(), String> {
    self.sync(None, 0)?;
    // Callers validate the active descriptor sizes on both sides.
    unsafe { ptr::copy(self.data(), input.data(), len) }
    input.sync(None, 0)
  }

  pub(super) fn copy_row(&self, input: &Self) -> Result<(), String> {
    self.check_current()?;
    input.check_current()?;
    let bytes = self.row_bytes();
    if bytes == 0
      || bytes != row_bytes(self.attr())
      || bytes != row_bytes(input.attr())
      || !same_shape(self.attr(), input.attr())
    {
      return Err("Incompatible RK1828 handoff tensor layouts".into());
    }
    self.copy_to(input, bytes)
  }

  pub(super) fn commit(&self, input: &Self) -> Result<(), String> {
    self.check_current()?;
    input.check_current()?;
    let (a, b) = (self.attr(), input.attr());
    if let Some((groups, plane, lanes)) = packing(a, b) {
      self.sync(None, 0)?;
      let src = self.data();
      let dst = input.data();
      // Both compact FP32 tensors contain exactly groups * plane * lanes values.
      for group in 0..groups {
        for pixel in 0..plane {
          for lane in 0..lanes {
            let i = (group * lanes + lane) * plane + pixel;
            let j = (group * plane + pixel) * lanes + lane;
            unsafe { ptr::copy(src.add(i * 4), dst.add(j * 4), 4) }
          }
        }
      }
      return input.sync(None, 0);
    }
    if !same_layout(a, b) {
      return Err("Incompatible RK1828 state layouts".into());
    }
    let bytes = row_bytes(a);
    if bytes != 0 && bytes == row_bytes(b) {
      self.copy_to(input, bytes)
    } else if a.aligned_size == b.aligned_size {
      self.copy_to(input, a.aligned_size as usize)
    } else {
      Err("Incompatible RK1828 state allocation sizes".into())
    }
  }

  fn exclusive(&self) -> bool {
    let owner = &self.graph.handle;
    let mem = self.memory();
    let bindings = |p: &Ports| {
      p.bindings
        .borrow()
        .iter()
        .filter(|t| ptr::eq(t.mem, mem))
        .count()
    };
    if bindings(&owner.inputs) + bindings(&owner.outputs) != 1 {
      return false;
    }
    let mut found = 0;
    for &other in &owner.allocations {
      if ptr::eq(other, mem) {
        found += 1;
        continue;
      }
      let other = unsafe { &*other };
      let a = mem.virt_addr as usize;
      let b = other.virt_addr as usize;
      if (mem.buffer_id != 0 && mem.buffer_id == other.buffer_id)
        || a.abs_diff(b) < if a >= b { other.size } else { mem.size } as usize
      {
        return false;
      }
    }
    found == 1
  }

  pub(super) fn swap(&self, input: &Self) -> Result<(), String> {
    self.check_current()?;
    input.check_current()?;
    let owner = &self.graph.handle;
    let (a, b) = (self.attr(), input.attr());
    if !owner.core_mask.is_power_of_two()
      || !self.compatible(input)
      || a.layout != RKNN3_TENSOR_UNDEFINED
      || a.n_dims != 3
      || !compact(a, RKNN3_TENSOR_FLOAT16)
      || !compact(b, RKNN3_TENSOR_FLOAT16)
      || a.aligned_size != u64::from(a.n_elems) * 2
      || a.aligned_size != b.aligned_size
      || self.memory().size != input.memory().size
      || !self.exclusive()
      || !input.exclusive()
    {
      return Err("State exchange requires matching dedicated compact FP16 allocations".into());
    }
    std::mem::swap(
      &mut owner.outputs.bindings.borrow_mut()[self.binding.index].mem,
      &mut owner.inputs.bindings.borrow_mut()[input.binding.index].mem,
    );
    Ok(())
  }
}
