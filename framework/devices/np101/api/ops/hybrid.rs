//! A native OpenVX graph containing both NBG imports and a source kernel.
//! All tensor bindings and charges stay owned by the originating Graph.
use super::super::{
  sdk::{self, check},
  Context, DataType, Graph, Result, TensorSpec,
};
use super::{GraphBuilder, Tensor};
use specferry_inference::sdk_timing::sdk_call;
use std::{
  ffi::{CStr, CString},
  path::Path,
  ptr,
  rc::Rc,
};

pub(crate) trait OpenClOp {
  const SOURCE: &'static CStr;
  const NAME: &'static str;
  const INPUTS: usize;
  const PORTS: usize;
  const LOCAL: [usize; 3];
  const GLOBAL: [usize; 3];
  fn port(index: usize) -> TensorSpec;
}

fn direction(input: bool) -> i32 {
  if input {
    sdk::SF_INPUT as i32
  } else {
    sdk::SF_OUTPUT as i32
  }
}

// The extension reports uint32 dimensions even on a 64-bit target.
unsafe extern "C" fn validate<K: OpenClOp>(
  _: sdk::vx_node,
  args: *const sdk::vx_reference,
  count: u32,
  _: *mut sdk::vx_meta_format,
) -> i32 {
  if args.is_null() || count as usize != K::PORTS {
    return sdk::SF_INVALID;
  }
  for (i, &arg) in std::slice::from_raw_parts(args, K::PORTS)
    .iter()
    .enumerate()
  {
    let spec = K::port(i);
    let expected = match spec.dtype {
      DataType::Float16 => sdk::VSI_NN_TYPE_FLOAT16,
      DataType::Float32 => sdk::VSI_NN_TYPE_FLOAT32,
      _ => return sdk::SF_INVALID,
    };
    let mut rank = 0u32;
    let mut dims = [0u32; 2];
    let mut ty = 0u32;
    if arg.is_null()
      || sdk::vxQueryTensor(
        arg.cast(),
        sdk::SF_RANK as _,
        ptr::from_mut(&mut rank).cast(),
        4,
      ) != 0
      || rank != 2
      || sdk::vxQueryTensor(arg.cast(), sdk::SF_DIMS as _, dims.as_mut_ptr().cast(), 8) != 0
      || sdk::vxQueryTensor(
        arg.cast(),
        sdk::SF_TYPE as _,
        ptr::from_mut(&mut ty).cast(),
        4,
      ) != 0
      || ty != expected as u32
      || dims.map(|n| n as usize) != spec.shape.as_slice()
    {
      return sdk::SF_INVALID;
    }
  }
  0
}

unsafe extern "C" fn initialize<K: OpenClOp>(
  node: sdk::vx_node,
  _: *const sdk::vx_reference,
  count: u32,
) -> i32 {
  if count as usize != K::PORTS || node.is_null() {
    return sdk::SF_INVALID;
  }
  let params = sdk::vx_kernel_execution_parameters_t {
    workDim: 2,
    globalWorkOffset: [0; 3],
    globalWorkScale: [1; 3],
    localWorkSize: K::LOCAL,
    globalWorkSize: K::GLOBAL,
  };
  sdk::vxSetNodeAttribute(
    node,
    sdk::SF_GRID as _,
    ptr::from_ref(&params).cast(),
    size_of_val(&params),
  )
}

unsafe extern "C" fn deinit(_: sdk::vx_node, _: *const sdk::vx_reference, _: u32) -> i32 {
  0
}

pub(crate) struct OpenClKernel {
  context: Context,
  program: sdk::vx_program,
  kernel: sdk::vx_kernel,
  name: [sdk::vx_char; sdk::SF_NAME_BYTES as usize],
}

impl Drop for OpenClKernel {
  fn drop(&mut self) {
    unsafe {
      if !self.kernel.is_null() && sdk::vxReleaseKernel(&mut self.kernel) != 0 {
        self.context.release_failed("OpenCL kernel release failed");
      }
      if !self.program.is_null() && sdk::vxReleaseProgram(&mut self.program) != 0 {
        self.context.release_failed("OpenCL program release failed");
      }
    }
  }
}

impl OpenClKernel {
  pub fn compile<K: OpenClOp>(context: &Context) -> Result<Rc<Self>> {
    let mut op = Rc::new(Self {
      context: context.clone(),
      program: ptr::null_mut(),
      kernel: ptr::null_mut(),
      name: [0; sdk::SF_NAME_BYTES as usize],
    });
    let k = Rc::get_mut(&mut op).unwrap();
    if K::NAME.len() >= k.name.len() || K::INPUTS >= K::PORTS || K::NAME.contains('\0') {
      return Err("invalid OpenCL kernel signature".into());
    }
    for (dst, b) in k.name.iter_mut().zip(K::NAME.bytes()) {
      *dst = b as _;
    }
    let c = context.vx();
    let mut source = K::SOURCE.as_ptr();
    let mut len = K::SOURCE.to_bytes().len();
    let mut id = 0;
    unsafe {
      k.program = sdk::vxCreateProgramWithSource(c, 1, &mut source, &mut len);
      if k.program.is_null() {
        return Err("vxCreateProgramWithSource failed".into());
      }
      let options = c"-cl-viv-vx-extension -D VX_VERSION=2 -D USE_40BITS_VA=0";
      check(
        sdk::vxBuildProgram(k.program, options.as_ptr()),
        "vxBuildProgram",
      )?;
      check(
        sdk::vxAllocateUserKernelId(c, &mut id),
        "vxAllocateUserKernelId",
      )?;
      k.kernel = sdk::vxAddKernelInProgram(
        k.program,
        k.name.as_mut_ptr(),
        id,
        K::PORTS as u32,
        Some(validate::<K>),
        Some(initialize::<K>),
        Some(deinit),
      );
      status(k.kernel, "vxAddKernelInProgram")?;
      for i in 0..K::PORTS {
        check(
          sdk::vxAddParameterToKernel(
            k.kernel,
            i as u32,
            direction(i < K::INPUTS),
            sdk::SF_TENSOR as _,
            sdk::SF_REQUIRED as _,
          ),
          "vxAddParameterToKernel",
        )?;
      }
      check(sdk::vxFinalizeKernel(k.kernel), "vxFinalizeKernel")?;
    }
    Ok(op)
  }
}

fn status<T>(object: *mut T, operation: &str) -> Result<()> {
  if object.is_null() {
    return Err(format!("{operation} returned null").into());
  }
  check(unsafe { sdk::vxGetStatus(object.cast()) }, operation)
}

pub(crate) struct HybridGraph {
  storage: Graph,
  kernel: Rc<OpenClKernel>,
  graph: sdk::vx_graph,
  nodes: Vec<sdk::vx_node>,
  imports: Vec<sdk::vx_kernel>,
  verified: bool,
}

impl Drop for HybridGraph {
  fn drop(&mut self) {
    let ctx = self.storage.context();
    unsafe {
      for n in &mut self.nodes {
        if !n.is_null() && sdk::vxReleaseNode(n) != 0 {
          ctx.release_failed("node release failed");
        }
      }
      if !self.graph.is_null() && sdk::vxReleaseGraph(&mut self.graph) != 0 {
        ctx.release_failed("hybrid graph release failed");
      }
      for k in &mut self.imports {
        if !k.is_null() && sdk::vxReleaseKernel(k) != 0 {
          ctx.release_failed("NBG release failed");
        }
      }
    }
  }
}

impl HybridGraph {
  pub fn new(storage: &GraphBuilder, kernel: &Rc<OpenClKernel>) -> Result<Self> {
    if !storage.graph.same_context(&kernel.context) {
      return Err("OpenCL kernel belongs to a different Context".into());
    }
    let graph = Self {
      storage: storage.graph.clone(),
      kernel: kernel.clone(),
      graph: unsafe { sdk::vxCreateGraph(kernel.context.vx()) },
      nodes: Vec::new(),
      imports: Vec::new(),
      verified: false,
    };
    status(graph.graph, "vxCreateGraph")?;
    Ok(graph)
  }

  pub fn import(
    &mut self,
    file: &Path,
    charge: usize,
    inputs: usize,
    ports: &[Tensor],
  ) -> Result<()> {
    let meta = file.symlink_metadata()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > charge as u64 {
      return Err("invalid hybrid graph binary".into());
    }
    let path = CString::new(std::path::absolute(file)?.as_os_str().as_encoded_bytes())?;
    let url = self.storage.compiled_path(path, charge)?;
    let kernel = unsafe {
      sdk::vxImportKernelFromURL(
        self.storage.context().vx(),
        sdk::VX_LJMICRO_IMPORT_KERNEL_FROM_FILE.as_ptr().cast(),
        url,
      )
    };
    self.imports.push(kernel);
    status(kernel, "vxImportKernelFromURL")?;
    self.bind(kernel, inputs, ports)
  }

  pub fn opencl(&mut self, inputs: usize, ports: &[Tensor]) -> Result<()> {
    self.bind(self.kernel.kernel, inputs, ports)
  }

  fn bind(&mut self, kernel: sdk::vx_kernel, inputs: usize, ports: &[Tensor]) -> Result<()> {
    if self.verified {
      return Err("cannot change a verified hybrid graph".into());
    }
    let mut count = 0u32;
    unsafe {
      check(
        sdk::vxQueryKernel(
          kernel,
          sdk::SF_KERNEL_PARAMS as _,
          ptr::from_mut(&mut count).cast(),
          4,
        ),
        "vxQueryKernel",
      )?;
      if count as usize != ports.len() {
        return Err("hybrid graph arity mismatch".into());
      }
      let node = sdk::vxCreateGenericNode(self.graph, kernel);
      self.nodes.push(node);
      status(node, "vxCreateGenericNode")?;
      for (i, port) in ports.iter().enumerate() {
        let tensor = super::super::tensor::NativeTensor::get(&self.storage, port.id)?;
        if tensor.spec()? != port.spec {
          return Err("hybrid port type mismatch".into());
        }
        let mut param = sdk::vxGetParameterByIndex(node, i as u32);
        let mut dir = 0i32;
        let rc = status(param, "vxGetParameterByIndex").and_then(|_| {
          check(
            sdk::vxQueryParameter(
              param,
              sdk::SF_DIRECTION as _,
              ptr::from_mut(&mut dir).cast(),
              4,
            ),
            "vxQueryParameter",
          )
        });
        if !param.is_null() {
          check(sdk::vxReleaseParameter(&mut param), "vxReleaseParameter")?;
        }
        rc?;
        if dir != direction(i < inputs) {
          return Err("hybrid port direction mismatch".into());
        }
        check(
          sdk::vxSetParameterByIndex(node, i as u32, tensor.ordinary(true)?.cast()),
          "vxSetParameterByIndex",
        )?;
      }
    }
    Ok(())
  }

  pub fn verify(&mut self) -> Result<()> {
    // No graph-wide IO declaration: imported kernels have different port counts.
    sdk_call("vxVerifyGraph", || {
      check(unsafe { sdk::vxVerifyGraph(self.graph) }, "vxVerifyGraph")
    })?;
    self.verified = true;
    Ok(())
  }

  pub fn run(&self) -> Result<()> {
    if !self.verified {
      return Err("unverified hybrid graph".into());
    }
    sdk_call("vxProcessGraph", || {
      check(unsafe { sdk::vxProcessGraph(self.graph) }, "vxProcessGraph")
    })
  }
}
