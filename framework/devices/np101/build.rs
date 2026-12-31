//! Generate NP101 bindings from the target's public SDK without running target code.
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

// libclang sees three SDK forward declarations before the definitions. Request
// opaque storage for those types and extract the offsets of public fields from
// the complete C declarations. No C functions or vendor structs are redefined.
const WRAPPER: &str = r#"
#include <stddef.h>
#include <vsi_nn_pub.h>
#include <VX/vx_ext_program.h>
#include <VX/vx_khr_import_kernel.h>
_Static_assert(sizeof(vsi_size_t) == 4, "unsupported VSI shape type");
_Static_assert(VX_VA40_EXT_SUPPORT == 0, "unsupported OpenVX tensor ABI");
_Static_assert(VSI_NN_MAX_DIM_NUM == 8, "unsupported SDK tensor rank");
_Static_assert(VSI_SUCCESS == 0 && VX_SUCCESS == 0, "unexpected success code");
enum sf_layout {
  SF_TENSOR_AUTO = VSI_NN_TENSOR_ID_AUTO,
  SF_TENSOR_NA = VSI_NN_TENSOR_ID_NA,
  SF_FLOOR = VX_CONVOLUTIONAL_NETWORK_DS_SIZE_ROUNDING_FLOOR,
  SF_KERNEL_PARAMS = VX_KERNEL_PARAMETERS,
  SF_DIRECTION = VX_PARAMETER_DIRECTION,
  SF_INPUT = VX_INPUT,
  SF_OUTPUT = VX_OUTPUT,
  SF_TENSOR = VX_TYPE_TENSOR,
  SF_REQUIRED = VX_PARAMETER_STATE_REQUIRED,
  SF_GRID = VX_NODE_ATTRIBUTE_KERNEL_EXECUTION_PARAMETERS,
  SF_NAME_BYTES = VX_MAX_KERNEL_NAME,
  SF_RANK = VX_TENSOR_NUMBER_OF_DIMS,
  SF_DIMS = VX_TENSOR_DIMS,
  SF_TYPE = VX_TENSOR_DATA_TYPE,
  SF_GRAPH_VX = offsetof(vsi_nn_graph_t, g),
  SF_TENSOR_VX = offsetof(vsi_nn_tensor_t, t),
  SF_TENSOR_ATTR = offsetof(vsi_nn_tensor_t, attr),
  SF_INPUT_IDS = offsetof(vsi_nn_node_t, input.tensors),
  SF_INPUT_NUM = offsetof(vsi_nn_node_t, input.num),
  SF_OUTPUT_IDS = offsetof(vsi_nn_node_t, output.tensors),
  SF_OUTPUT_NUM = offsetof(vsi_nn_node_t, output.num),
  SF_PARAM = offsetof(vsi_nn_node_t, nn_param),
  SF_VX_PARAM = offsetof(vsi_nn_node_t, vx_param),
  SF_GRAPH_SIZE = sizeof(vsi_nn_graph_t),
  SF_NODE_SIZE = sizeof(vsi_nn_node_t),
  SF_TENSOR_SIZE = sizeof(vsi_nn_tensor_t),
  SF_ATTR_SIZE = sizeof(vsi_nn_tensor_attr_t),
  SF_PARAM_SIZE = sizeof(vsi_nn_nn_param_t),
  SF_ATTR_DTYPE = offsetof(vsi_nn_tensor_attr_t, dtype),
  SF_DTYPE_QNT = offsetof(vsi_nn_dtype_t, qnt_type),
  SF_NODE_ALIGN = _Alignof(vsi_nn_node_t),
  SF_GRAPH_ALIGN = _Alignof(vsi_nn_graph_t),
  SF_TENSOR_ALIGN = _Alignof(vsi_nn_tensor_t)
};
enum sf_error { SF_INVALID = VX_ERROR_INVALID_PARAMETERS };
"#;

fn setting(key: &str, ep: &str, soc: bool) -> PathBuf {
  println!("cargo:rerun-if-env-changed={key}");
  match env::var_os(key) {
    Some(path) => PathBuf::from(path)
      .canonicalize()
      .expect("missing NP101 SDK path"),
    None if !soc => PathBuf::from(ep),
    None => panic!("{key} is required for the SoC target"),
  }
}

fn main() {
  let soc = match env::var("TARGET").unwrap().as_str() {
    "x86_64-unknown-linux-gnu" => false,
    "riscv64gc-unknown-linux-gnu" => true,
    other => panic!("unsupported NP101 target {other}"),
  };
  let headers = setting("NP101_SDK_INCLUDE_DIR", "/usr/inc", soc);
  let lib = setting("NP101_SDK_LIBRARY_DIR", "/usr/lib/ljmicro", soc);
  let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
  let wrapper = out.join("np101_sdk.h");
  fs::write(&wrapper, WRAPPER).unwrap();
  println!("cargo:rerun-if-changed=build.rs");
  println!("cargo:rerun-if-changed={}", headers.display());
  for key in ["BINDGEN", "LIBCLANG_PATH"] {
    println!("cargo:rerun-if-env-changed={key}");
  }
  let mut cmd = Command::new(env::var_os("BINDGEN").unwrap_or_else(|| "bindgen".into()));
  cmd
    .arg(&wrapper)
    .args([
      "--allowlist-function",
      concat!(
        "vsi_nn_(CreateContext|ReleaseContext|GetVersion(Major|Minor|Patch)|CreateGraph|",
        "ReleaseGraph|SetGraphVersion|SetGraphInputs|SetGraphOutputs|SetupGraph|VerifyGraph|",
        "RunGraph|AddTensor|GetTensor|AddNode|CopyDataToTensor|ConvertTensorToData|Free|",
        "CreateViewTensor|Float32ToDtype)|vx(GetStatus|IsGraphVerified|",
        "RetainReference|ReleaseTensor|TensorCopyNode|ReleaseNode|",
        "CreateProgramWithSource|BuildProgram|ReleaseProgram|AllocateUserKernelId|",
        "AddKernelInProgram|AddParameterToKernel|FinalizeKernel|ReleaseKernel|",
        "ImportKernelFromURL|QueryKernel|CreateGenericNode|QueryParameter|",
        "SetParameterByIndex|QueryTensor|SetNodeAttribute|CreateGraph|ReleaseGraph|",
        "GetParameterByIndex|AddParameterToGraph|ReleaseParameter|SetGraphParameterByIndex|",
        "VerifyGraph|ProcessGraph|MapTensorPatch|UnmapTensorPatch)"
      ),
      "--allowlist-type",
      concat!(
        "(sf_layout|sf_error|vx_kernel_execution_parameters_t|",
        "vsi_nn_(nn_param_t|vx_param_t|tensor_attr_t)|",
        "vx_(accessor|memory_type|convert_policy|round_policy)_e)"
      ),
      "--allowlist-var",
      "VSI_NN_(OP|VERSION|REDUCE|RELATIONAL_OPS)_.*|VX_LJMICRO_IMPORT_KERNEL_FROM_FILE",
      "--opaque-type",
      "_vsi_nn_(graph|node|tensor)",
      "--no-prepend-enum-name",
      "--with-derive-default",
      "--no-layout-tests",
      "--no-doc-comments",
      "-o",
    ])
    .arg(out.join("sdk.rs"))
    .args(["--", "-DLINUX", "-std=gnu11"]);
  if soc {
    let cc = setting("NP101_SDK_CC", "", true);
    println!("cargo:rerun-if-changed={}", cc.display());
    let sysroot = Command::new(cc)
      .arg("-print-sysroot")
      .output()
      .expect("missing SoC compiler");
    let path = std::str::from_utf8(&sysroot.stdout).unwrap().trim();
    assert!(
      sysroot.status.success() && Path::new(path).is_dir(),
      "invalid SoC sysroot"
    );
    cmd.args([
      "--target=riscv64-unknown-linux-gnu",
      "-march=rv64gc",
      "-mabi=lp64d",
    ]);
    cmd.arg(format!("--sysroot={path}"));
  }
  for dir in [
    "",
    "HAL",
    "acuity-ovxlib-dev",
    "acuity-ovxlib-dev/utils",
    "acuity-ovxlib-dev/client",
    "acuity-ovxlib-dev/ops",
  ] {
    cmd.arg("-I").arg(headers.join(dir));
  }
  let status = cmd
    .status()
    .expect("bindgen is required for NP101 SDK builds");
  assert!(status.success(), "failed to generate NP101 SDK bindings");
  link(&lib, soc);
}

fn link(lib: &Path, soc: bool) {
  println!("cargo:rustc-link-search=native={}", lib.display());
  println!("cargo:rustc-link-arg=-Wl,-rpath-link,{}", lib.display());
  if !soc {
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
  }
  for name in [
    "ovxlib",
    "OpenVX",
    "OpenVXU",
    "CLC",
    "VSC",
    "GAL",
    "ArchModelSw",
    "NNArchPerf",
  ] {
    let path = lib.join(format!("lib{name}.so"));
    assert!(path.is_file(), "missing {}", path.display());
    println!("cargo:rerun-if-changed={}", path.display());
    println!("cargo:rustc-link-lib=dylib={name}");
  }
}
