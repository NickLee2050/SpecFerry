use super::memory_budget::Lease;
use super::sdk::{self, check};
use super::{MemoryBudget, Result, TensorBinding, TensorId};
use specferry_inference::sdk_timing::sdk_call;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::ffi::CString;
use std::rc::Rc;

struct ContextState {
  raw: sdk::vsi_nn_context_t,
  memory: MemoryBudget,
  release_error: Cell<Option<&'static str>>,
}

impl ContextState {
  fn release(&mut self) -> Result<()> {
    if !self.raw.is_null() {
      sdk_call("vsi_nn_ReleaseContext", || {
        // All graph owners hold a strong reference to this allocation.
        // Even on a release error, never attempt to free the same pointer twice.
        let mut raw = std::mem::replace(&mut self.raw, std::ptr::null_mut());
        unsafe { sdk::vsi_nn_ReleaseContext(&mut raw) };
        if !raw.is_null() {
          return Err("vsi_nn_ReleaseContext did not clear its handle".into());
        }
        Ok(())
      })?;
    }
    if let Some(error) = self.release_error.take() {
      return Err(error.into());
    }
    Ok(())
  }
}

impl Drop for ContextState {
  fn drop(&mut self) {
    if !self.raw.is_null() {
      if let Err(error) = self.release() {
        eprintln!("NP101 context cleanup failed: {error}");
      }
    }
  }
}

#[derive(Clone)]
pub struct Context(Rc<ContextState>);

impl Context {
  pub fn new(memory: MemoryBudget) -> Result<Self> {
    sdk::verify_version()?;
    let raw = sdk_call("vsi_nn_CreateContext", || {
      let raw = unsafe { sdk::vsi_nn_CreateContext() };
      if raw.is_null() {
        return Err("vsi_nn_CreateContext returned null".into());
      }
      Ok(raw)
    })?;
    let ctx = Self(Rc::new(ContextState {
      raw,
      memory,
      release_error: Cell::new(None),
    }));
    check(
      unsafe { sdk::vxGetStatus((*raw).c.cast()) },
      "vxGetStatus(context)",
    )?;
    Ok(ctx)
  }

  pub fn memory(&self) -> &MemoryBudget {
    &self.0.memory
  }

  pub(super) fn vx(&self) -> sdk::vx_context {
    unsafe { (*self.0.raw).c }
  }

  pub(super) fn release_failed(&self, operation: &'static str) {
    self.0.release_error.set(Some(operation));
  }

  pub fn close(self) -> Result<()> {
    let mut state = Rc::try_unwrap(self.0).map_err(|_| "NP101 context still has live owners")?;
    state.release()
  }
}

#[derive(Default)]
struct Resources {
  tensors: BTreeMap<TensorId, Lease>,
  compiled: Vec<Lease>,
  // Every array or C string passed by pointer must outlive ReleaseGraph, even
  // when a TensorBinding keeps this graph alive longer than its builder.
  params: Vec<Box<[u32]>>,
  paths: Vec<CString>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum GraphStage {
  Building,
  Setup,
  Verified,
  Failed,
}

struct GraphState {
  raw: *mut sdk::vsi_nn_graph_t,
  context: Context,
  resources: RefCell<Resources>,
  version: Cell<[u32; 3]>,
  stage: Cell<GraphStage>,
}

impl Drop for GraphState {
  fn drop(&mut self) {
    let result = sdk_call("vsi_nn_ReleaseGraph", || {
      unsafe { sdk::vsi_nn_ReleaseGraph(&mut self.raw) };
      if !self.raw.is_null() {
        return Err("vsi_nn_ReleaseGraph did not clear its handle".into());
      }
      Ok(())
    });
    if let Err(error) = result {
      // An unreleased SDK graph might still reference its arrays.
      if !self.raw.is_null() {
        std::mem::forget(std::mem::take(self.resources.get_mut()));
      }
      self.context.release_failed("NP101 graph release failed");
      eprintln!("NP101 graph cleanup failed: {error}");
    }
  }
}

#[derive(Clone)]
pub struct Graph(Rc<GraphState>);

impl Graph {
  pub fn new(context: &Context, tensors: usize, nodes: usize) -> Result<Self> {
    let raw = sdk_call("vsi_nn_CreateGraph", || {
      let raw =
        unsafe { sdk::vsi_nn_CreateGraph(context.0.raw, tensors.try_into()?, nodes.try_into()?) };
      if raw.is_null() {
        return Err("vsi_nn_CreateGraph returned null".into());
      }
      Ok(raw)
    })?;
    Ok(Self(Rc::new(GraphState {
      context: context.clone(),
      raw,
      resources: RefCell::default(),
      version: Cell::new([0; 3]),
      stage: Cell::new(GraphStage::Building),
    })))
  }

  pub(super) fn raw(&self) -> *mut sdk::vsi_nn_graph_t {
    self.0.raw
  }

  pub(super) fn vx(&self) -> sdk::vx_graph {
    unsafe { sdk::vx_graph_handle(self.raw()) }
  }

  pub(super) fn context(&self) -> &Context {
    &self.0.context
  }

  pub(super) fn same_context(&self, other: &Context) -> bool {
    Rc::ptr_eq(&self.context().0, &other.0)
  }

  pub fn binding(&self, id: TensorId) -> TensorBinding {
    TensorBinding {
      owner: self.clone(),
      id,
    }
  }

  pub(super) fn record(&self, id: TensorId, lease: Lease) {
    self.0.resources.borrow_mut().tensors.insert(id, lease);
  }

  pub(super) fn lease(&self, id: TensorId) -> Result<Lease> {
    self
      .0
      .resources
      .borrow()
      .tensors
      .get(&id)
      .cloned()
      .ok_or_else(|| format!("unregistered graph tensor {id}").into())
  }

  pub(super) fn compiled_path(
    &self,
    path: CString,
    bytes: usize,
  ) -> Result<*const std::ffi::c_char> {
    let mut resources = self.0.resources.borrow_mut();
    resources
      .compiled
      .push(self.context().memory().reserve(true, bytes)?);
    let address = path.as_ptr();
    resources.paths.push(path);
    Ok(address)
  }

  pub(super) fn params(&self, dims: &[usize]) -> Result<*const u32> {
    let data = dims
      .iter()
      .map(|&d| u32::try_from(d))
      .collect::<std::result::Result<_, _>>()?;
    Ok(self.keep_array(data))
  }

  fn keep_array(&self, values: Vec<u32>) -> *mut u32 {
    let mut values = values.into_boxed_slice();
    let ptr = values.as_mut_ptr();
    self.0.resources.borrow_mut().params.push(values);
    ptr
  }

  pub fn set_version(&self, version: [u32; 3]) -> Result<()> {
    self.check_building()?;
    let existing = self.0.version.get();
    if version[0] == 0 || (existing[0] != 0 && existing != version) {
      return Err("graph requires one explicit compatible version".into());
    }
    if existing[0] == 0 {
      let [a, b, c] = version;
      check(
        unsafe { sdk::vsi_nn_SetGraphVersion(self.raw(), a, b, c) },
        "set graph version",
      )?;
      self.0.version.set(version);
    }
    Ok(())
  }

  pub(super) fn check_building(&self) -> Result<()> {
    if self.0.stage.get() != GraphStage::Building {
      return Err("graph can no longer be modified".into());
    }
    Ok(())
  }

  pub(super) fn setup(&self, inputs: Vec<u32>, outputs: Vec<u32>) -> Result<()> {
    self.check_building()?;
    self.0.stage.set(GraphStage::Failed);
    let n = inputs.len().try_into()?;
    let m = outputs.len().try_into()?;
    let inputs = self.keep_array(inputs);
    let outputs = self.keep_array(outputs);
    if unsafe {
      sdk::vsi_nn_SetGraphInputs(self.raw(), inputs, n) == 0
        || sdk::vsi_nn_SetGraphOutputs(self.raw(), outputs, m) == 0
    } {
      return Err("graph IO declaration failed".into());
    }
    sdk_call("vsi_nn_SetupGraph", || {
      check(
        unsafe { sdk::vsi_nn_SetupGraph(self.raw(), 0) },
        "SetupGraph",
      )
    })?;
    self.0.stage.set(GraphStage::Setup);
    Ok(())
  }

  pub(super) fn verify(&self) -> Result<()> {
    if self.0.stage.get() != GraphStage::Setup {
      return Err("graph setup required before verify".into());
    }
    self.0.stage.set(GraphStage::Failed);
    sdk_call("vsi_nn_VerifyGraph", || {
      check(
        unsafe { sdk::vsi_nn_VerifyGraph(self.raw()) },
        "VerifyGraph",
      )
    })?;
    self.0.stage.set(GraphStage::Verified);
    Ok(())
  }

  pub fn is_verified(&self) -> bool {
    unsafe { sdk::vxIsGraphVerified(self.vx()) != 0 }
  }

  fn submit(&self) -> Result<i32> {
    if self.0.stage.get() != GraphStage::Verified {
      return Err("cannot run an unverified graph".into());
    }
    let status = unsafe { sdk::vsi_nn_RunGraph(self.raw()) };
    if status != 0 {
      self.0.stage.set(GraphStage::Failed);
    }
    Ok(status)
  }

  pub fn run(&self) -> Result<()> {
    sdk_call("vsi_nn_RunGraph", || check(self.submit()?, "RunGraph"))
  }

  /// Standalone probes record the actual return code and interval in their own trace.
  #[cfg(feature = "device-checks")]
  pub fn run_status(&self) -> Result<i32> {
    self.submit()
  }
}
