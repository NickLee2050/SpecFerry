use crate::bridge::call;
use crate::timing::Activity;
use std::cell::Cell;
use std::ffi::{c_char, c_int, c_uint, c_void, CString, OsStr};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr::{self, NonNull};

#[repr(C)]
#[derive(Clone, Copy)]
struct Binding {
    handle: *mut c_void,
    fp16_row_bytes: usize,
}

#[repr(C)]
struct RowLink {
    source: *mut c_void,
    from: Binding,
    to: Binding,
}

#[repr(i32)]
pub enum TensorLayout {
    Nchw,
    Nc1hwc2,
    Undefined,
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
    fn specferry_rk1828_zero_state(graph: *mut c_void, input: Binding, error: *mut c_char)
        -> c_int;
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

pub struct Graph {
    handle: Option<NonNull<c_void>>,
    port_counts: (u32, u32),
    output_ready: Cell<bool>,
}

impl Graph {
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
            Some(output_capacity),
        )
    }

    pub fn open_pair(
        device: &OsStr,
        directory: &Path,
        inputs: u32,
        outputs: u32,
        first_core: u32,
    ) -> Result<Self, String> {
        Self::open_layout(device, directory, inputs, outputs, first_core, None)
    }

    fn open_layout(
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
            port_counts: (inputs, outputs),
            output_ready: Cell::new(false),
        })
    }

    /// Counts checked by the bridge when opening this graph.
    pub(crate) fn port_counts(&self) -> (u32, u32) {
        self.port_counts
    }

    fn handle(&self) -> *mut c_void {
        self.handle.expect("graph already closed").as_ptr()
    }

    /// Called between synchronous executions, before binding any row ports.
    pub(crate) fn select_shape(&self, id: u32) -> Result<(), String> {
        self.output_ready.set(false);
        // The owning graph stays live throughout the synchronous SDK call.
        call(|error| unsafe { specferry_rk1828_select_shape(self.handle(), id, error) })
    }

    /// Requested placement using the width returned by the compiled graph.
    pub fn core_mask(&self) -> u32 {
        // The bridge only reads the placement of this live graph.
        unsafe { specferry_rk1828_core_mask(self.handle()) }
    }

    pub fn bind(
        &self,
        name: &str,
        output: bool,
        expected_bytes: usize,
    ) -> Result<Port<'_>, String> {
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
        let name_c = CString::new(name).map_err(|error| error.to_string())?;
        let mut binding = Binding {
            handle: ptr::null_mut(),
            fp16_row_bytes: 0,
        };
        // A bound port borrows this graph, so Rust prevents closing it while in use.
        call(|error| unsafe {
            specferry_rk1828_bind(
                self.handle(),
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
        let rank = u32::try_from(shape.len()).map_err(|error| error.to_string())?;
        call(|error| unsafe {
            specferry_rk1828_check_fp16_layout(
                port.binding,
                layout as i32,
                shape.as_ptr(),
                rank,
                error,
            )
        })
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
        if N == 0 {
            call(|error| unsafe { specferry_rk1828_run(self.handle(), error) })?;
        } else {
            let links = rows.map(|(source, target)| RowLink {
                source: source.graph.handle(),
                from: source.binding,
                to: target.binding,
            });
            // All ports, graphs and backing allocations outlive the native call.
            call(|error| unsafe {
                specferry_rk1828_run_with_rows(self.handle(), links.as_ptr(), N, error)
            })?;
        }
        self.output_ready.set(true);
        Ok(())
    }

    pub fn close(mut self) -> Result<(), String> {
        self.release()
    }

    fn release(&mut self) -> Result<(), String> {
        if let Some(handle) = self.handle.take() {
            return call(|error| unsafe { specferry_rk1828_close(handle.as_ptr(), error) });
        }
        Ok(())
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        let _ = self.release();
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
        unsafe { specferry_rk1828_port_allocation_bytes(self.0.binding) }
    }

    pub fn write_range(&self, byte_offset: usize, values: &[u16]) -> Result<(), String> {
        let _timer = Activity::Write.start();
        let port = &self.0;
        if port.output {
            return Err("Write requires a graph input".into());
        }
        port.graph.output_ready.set(false);
        call(|error| unsafe {
            specferry_rk1828_write_fp16_range(
                port.graph.handle(),
                port.binding,
                byte_offset,
                values.as_ptr().cast(),
                std::mem::size_of_val(values),
                error,
            )
        })
    }

    pub fn read_range(&self, byte_offset: usize, values: &mut [u16]) -> Result<(), String> {
        let _timer = Activity::Read.start();
        let port = &self.0;
        if !port.output || !port.graph.output_ready.get() {
            return Err("Read requires an output from a completed graph run".into());
        }
        call(|error| unsafe {
            specferry_rk1828_read_fp16_range(
                port.graph.handle(),
                port.binding,
                byte_offset,
                values.as_mut_ptr().cast(),
                std::mem::size_of_val(values),
                error,
            )
        })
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
            return Err(
                "State exchange requires an output and input of the completed graph".into(),
            );
        }
        // Fail closed. On success the previous output now backs the input.
        output.graph.output_ready.set(false);
        call(|error| unsafe {
            specferry_rk1828_swap_state(output.graph.handle(), output.binding, input.binding, error)
        })
    }

    pub fn write(&self, values: &[u16]) -> Result<(), String> {
        let _timer = Activity::Write.start();
        let port = &self.0;
        if port.output {
            return Err("Write requires a graph input".into());
        }
        port.graph.output_ready.set(false);
        call(|error| unsafe {
            specferry_rk1828_write_fp16(
                port.graph.handle(),
                port.binding,
                values.as_ptr().cast(),
                std::mem::size_of_val(values),
                error,
            )
        })
    }

    pub fn read(&self, values: &mut [u16]) -> Result<(), String> {
        let _timer = Activity::Read.start();
        let port = &self.0;
        if !port.output || !port.graph.output_ready.get() {
            return Err("Read requires an output from a completed graph run".into());
        }
        call(|error| unsafe {
            specferry_rk1828_read_fp16(
                port.graph.handle(),
                port.binding,
                values.as_mut_ptr().cast(),
                std::mem::size_of_val(values),
                error,
            )
        })
    }
}

impl Port<'_> {
    /// Transfer just the contiguous FP16 row. The consumer still owns its
    /// original, possibly larger, allocation for every graph invocation.
    pub(crate) fn enable_ranged_write(&mut self, expected_allocation: usize) -> Result<(), String> {
        // The port borrows this allocation for the lifetime of its owning graph.
        let allocation = unsafe { specferry_rk1828_port_allocation_bytes(self.binding) };
        if self.output
            || self.row_bytes() == 0
            || self.row_bytes() >= allocation
            || allocation != expected_allocation
        {
            return Err(format!(
                "Expected a padded input allocation of {expected_allocation} bytes, got {allocation} for {} bytes",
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
        call(|error| unsafe {
            specferry_rk1828_transfer_row(
                self.graph.handle(),
                self.binding,
                input.graph.handle(),
                input.binding,
                error,
            )
        })
    }

    pub fn zero(&self) -> Result<(), String> {
        if self.output {
            return Err("State initialization requires an input".into());
        }
        self.graph.output_ready.set(false);
        call(|error| unsafe {
            specferry_rk1828_zero_state(self.graph.handle(), self.binding, error)
        })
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
        call(|error| unsafe {
            specferry_rk1828_commit_state(self.graph.handle(), self.binding, input.binding, error)
        })
    }

    pub fn write_row(&self, source: &[u8]) -> Result<(), String> {
        let _timer = Activity::Write.start();
        if self.output {
            return Err("Write requires a graph input".into());
        }
        self.graph.output_ready.set(false);
        if self.ranged_write {
            if source.len() != self.row_bytes() {
                return Err("Expected a complete FP16 input row".into());
            }
            // The range bridge checks contiguity, type and allocation bounds.
            return call(|error| unsafe {
                specferry_rk1828_write_fp16_range(
                    self.graph.handle(),
                    self.binding,
                    0,
                    source.as_ptr().cast(),
                    source.len(),
                    error,
                )
            });
        }
        // The bridge copies the slice into its bound buffer and synchronizes before returning.
        call(|error| unsafe {
            specferry_rk1828_write_row(
                self.graph.handle(),
                self.binding,
                source.as_ptr().cast(),
                source.len(),
                error,
            )
        })
    }

    pub fn read_row(&self, destination: &mut [u8]) -> Result<(), String> {
        let _timer = Activity::Read.start();
        if !self.output || !self.graph.output_ready.get() {
            return Err("Read requires an output from a completed graph run".into());
        }
        call(|error| unsafe {
            specferry_rk1828_read_row(
                self.graph.handle(),
                self.binding,
                destination.as_mut_ptr().cast(),
                destination.len(),
                error,
            )
        })
    }
}
