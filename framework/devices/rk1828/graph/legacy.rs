use super::{Graph, Port, Region, TensorLayout};
use crate::bridge::call;
use std::ffi::{c_char, c_int, c_uint, c_void, CString, OsStr};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr::{self, NonNull};

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Binding {
  handle: *mut c_void,
  pub(super) fp16_row_bytes: usize,
}

#[repr(C)]
struct RowLink {
  source: *mut c_void,
  from: Binding,
  to: Binding,
}

extern "C" {
  fn specferry_rk1828_open_pair(
    device: *const c_char,
    directory: *const c_char,
    inputs: c_uint,
    outputs: c_uint,
    first_core: c_uint,
    graph: *mut *mut c_void,
    error: *mut c_char,
  ) -> c_int;
  fn specferry_rk1828_select_shape(graph: *mut c_void, id: c_uint, error: *mut c_char) -> c_int;
  fn specferry_rk1828_open_with_output_capacity(
    device: *const c_char,
    directory: *const c_char,
    inputs: c_uint,
    outputs: c_uint,
    first_core: c_uint,
    output_capacity: usize,
    graph: *mut *mut c_void,
    error: *mut c_char,
  ) -> c_int;
  fn specferry_rk1828_core_mask(graph: *const c_void) -> c_uint;
  fn specferry_rk1828_bind(
    graph: *mut c_void,
    name: *const c_char,
    output: c_int,
    port: *mut Binding,
    error: *mut c_char,
  ) -> c_int;
  fn specferry_rk1828_write_row(
    graph: *mut c_void,
    port: Binding,
    source: *const c_void,
    bytes: usize,
    error: *mut c_char,
  ) -> c_int;
  fn specferry_rk1828_run(graph: *mut c_void, error: *mut c_char) -> c_int;
  fn specferry_rk1828_run_with_rows(
    target: *mut c_void,
    links: *const RowLink,
    count: usize,
    error: *mut c_char,
  ) -> c_int;
  fn specferry_rk1828_read_row(
    graph: *mut c_void,
    port: Binding,
    destination: *mut c_void,
    bytes: usize,
    error: *mut c_char,
  ) -> c_int;
  fn specferry_rk1828_check_fp16_layout(
    port: Binding,
    layout: c_int,
    shape: *const c_uint,
    rank: c_uint,
    error: *mut c_char,
  ) -> c_int;
  fn specferry_rk1828_write_fp16(
    graph: *mut c_void,
    port: Binding,
    source: *const c_void,
    bytes: usize,
    error: *mut c_char,
  ) -> c_int;
  fn specferry_rk1828_read_fp16(
    graph: *mut c_void,
    port: Binding,
    destination: *mut c_void,
    bytes: usize,
    error: *mut c_char,
  ) -> c_int;
  fn specferry_rk1828_port_allocation_bytes(port: Binding) -> usize;
  fn specferry_rk1828_write_fp16_range(
    graph: *mut c_void,
    port: Binding,
    offset: usize,
    source: *const c_void,
    bytes: usize,
    error: *mut c_char,
  ) -> c_int;
  fn specferry_rk1828_read_fp16_range(
    graph: *mut c_void,
    port: Binding,
    offset: usize,
    destination: *mut c_void,
    bytes: usize,
    error: *mut c_char,
  ) -> c_int;
  fn specferry_rk1828_transfer_row(
    source: *mut c_void,
    output: Binding,
    target: *mut c_void,
    input: Binding,
    error: *mut c_char,
  ) -> c_int;
  fn specferry_rk1828_zero_state(graph: *mut c_void, input: Binding, error: *mut c_char) -> c_int;
  fn specferry_rk1828_commit_state(
    graph: *mut c_void,
    output: Binding,
    input: Binding,
    error: *mut c_char,
  ) -> c_int;
  fn specferry_rk1828_swap_state(
    graph: *mut c_void,
    output: Binding,
    input: Binding,
    error: *mut c_char,
  ) -> c_int;
  fn specferry_rk1828_close(graph: *mut c_void, error: *mut c_char) -> c_int;
}

pub(super) struct Handle {
  handle: Option<NonNull<c_void>>,
}

impl Handle {
  pub(super) fn open(
    device: &OsStr,
    directory: &Path,
    inputs: u32,
    outputs: u32,
    first_core: u32,
    fixed_capacity: Option<usize>,
  ) -> Result<Self, String> {
    let device = CString::new(device.as_bytes()).map_err(|error| error.to_string())?;
    let directory =
      CString::new(directory.as_os_str().as_bytes()).map_err(|error| error.to_string())?;
    let mut handle = ptr::null_mut();
    // The strings and output pointer are live for the duration of open.
    call(|error| unsafe {
      let Some(output_capacity) = fixed_capacity else {
        return specferry_rk1828_open_pair(
          device.as_ptr(),
          directory.as_ptr(),
          inputs,
          outputs,
          first_core,
          &mut handle,
          error,
        );
      };
      specferry_rk1828_open_with_output_capacity(
        device.as_ptr(),
        directory.as_ptr(),
        inputs,
        outputs,
        first_core,
        output_capacity,
        &mut handle,
        error,
      )
    })?;
    let handle = NonNull::new(handle).ok_or("RK1828 bridge returned an empty graph")?;
    Ok(Self {
      handle: Some(handle),
    })
  }

  fn as_ptr(&self) -> *mut c_void {
    self.handle.expect("graph already closed").as_ptr()
  }

  pub(super) fn select_shape(&self, id: u32) -> Result<(), String> {
    // The owning graph stays live throughout the synchronous SDK call.
    call(|error| unsafe { specferry_rk1828_select_shape(self.as_ptr(), id, error) })
  }

  /// Requested placement using the width returned by the compiled graph.
  pub(super) fn core_mask(&self) -> u32 {
    // The bridge only reads the placement of this live graph.
    unsafe { specferry_rk1828_core_mask(self.as_ptr()) }
  }

  pub(super) fn bind_port(&self, name: &str, output: bool) -> Result<Binding, String> {
    let name_c = CString::new(name).map_err(|error| error.to_string())?;
    let mut binding = Binding {
      handle: ptr::null_mut(),
      fp16_row_bytes: 0,
    };
    // A bound port borrows this graph, so Rust prevents closing it while in use.
    call(|error| unsafe {
      specferry_rk1828_bind(
        self.as_ptr(),
        name_c.as_ptr(),
        output.into(),
        &mut binding,
        error,
      )
    })
    .map_err(|error| format!("Bind {name}: {error}"))?;
    if binding.handle.is_null() {
      return Err(format!("{name}: RK1828 bridge returned an empty port"));
    }
    Ok(binding)
  }

  pub(super) fn release(&mut self) -> Result<(), String> {
    if let Some(handle) = self.handle.take() {
      return call(|error| unsafe { specferry_rk1828_close(handle.as_ptr(), error) });
    }
    Ok(())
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
    if N == 0 {
      call(|error| unsafe { specferry_rk1828_run(self.handle.as_ptr(), error) })?;
    } else {
      let links = rows.map(|(source, target)| RowLink {
        source: source.graph.handle.as_ptr(),
        from: source.binding,
        to: target.binding,
      });
      // All ports, graphs and backing allocations outlive the native call.
      call(|error| unsafe {
        specferry_rk1828_run_with_rows(self.handle.as_ptr(), links.as_ptr(), N, error)
      })?;
    }
    Ok(())
  }
}

impl Port<'_> {
  pub(super) fn allocation_bytes(&self) -> usize {
    unsafe { specferry_rk1828_port_allocation_bytes(self.binding) }
  }

  pub(super) fn check_layout(&self, layout: TensorLayout, shape: &[u32]) -> Result<(), String> {
    let rank = u32::try_from(shape.len()).map_err(|error| error.to_string())?;
    call(|error| unsafe {
      specferry_rk1828_check_fp16_layout(self.binding, layout as i32, shape.as_ptr(), rank, error)
    })
  }

  pub(super) fn clear(&self) -> Result<(), String> {
    call(|error| unsafe {
      specferry_rk1828_zero_state(self.graph.handle.as_ptr(), self.binding, error)
    })
  }

  pub(super) fn swap(&self, input: &Port<'_>) -> Result<(), String> {
    call(|error| unsafe {
      specferry_rk1828_swap_state(
        self.graph.handle.as_ptr(),
        self.binding,
        input.binding,
        error,
      )
    })
  }

  pub(super) fn commit(&self, input: &Port<'_>) -> Result<(), String> {
    call(|error| unsafe {
      specferry_rk1828_commit_state(
        self.graph.handle.as_ptr(),
        self.binding,
        input.binding,
        error,
      )
    })
  }

  pub(super) fn copy_row(&self, input: &Port<'_>) -> Result<(), String> {
    call(|error| unsafe {
      specferry_rk1828_transfer_row(
        self.graph.handle.as_ptr(),
        self.binding,
        input.graph.handle.as_ptr(),
        input.binding,
        error,
      )
    })
  }

  pub(super) fn write_bytes(&self, region: Region, bytes: &[u8]) -> Result<(), String> {
    let handle = self.graph.handle.as_ptr();
    let data = bytes.as_ptr().cast();
    call(|error| unsafe {
      match region {
        Region::Row => specferry_rk1828_write_row(handle, self.binding, data, bytes.len(), error),
        Region::Tensor => {
          specferry_rk1828_write_fp16(handle, self.binding, data, bytes.len(), error)
        }
        Region::Range(offset) => {
          specferry_rk1828_write_fp16_range(handle, self.binding, offset, data, bytes.len(), error)
        }
      }
    })
  }

  pub(super) fn read_bytes(&self, region: Region, bytes: &mut [u8]) -> Result<(), String> {
    let handle = self.graph.handle.as_ptr();
    let data = bytes.as_mut_ptr().cast();
    call(|error| unsafe {
      match region {
        Region::Row => specferry_rk1828_read_row(handle, self.binding, data, bytes.len(), error),
        Region::Tensor => {
          specferry_rk1828_read_fp16(handle, self.binding, data, bytes.len(), error)
        }
        Region::Range(offset) => {
          specferry_rk1828_read_fp16_range(handle, self.binding, offset, data, bytes.len(), error)
        }
      }
    })
  }
}
