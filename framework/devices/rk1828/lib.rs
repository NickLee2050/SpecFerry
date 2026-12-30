use specferry_inference::fp16;
pub mod graph;
#[path = "../../models/qwen3_5/rk1828/mod.rs"]
pub mod qwen35;
#[path = "../../models/qwen4/rk1828/ops/mod.rs"]
pub mod qwen4_ops;
pub mod runtime;
#[path = "../../models/text/rk1828/mod.rs"]
pub mod text;
pub mod timing;

pub use fp16::finite_fp16;

// Keep the original module paths for callers and the standalone probes.
pub use qwen4_ops::{
  attention_graph as qwen4_attention_graph, delta as qwen4_delta, delta_layer as qwen4_delta_layer,
  inputs as qwen4_inputs, ngram as qwen4_ngram, output as qwen4_output, ple as qwen4_ple,
  ple_graph as qwen4_ple_graph,
};
pub use runtime::kv as qwen4_attention;
pub use text as dense;

pub(crate) mod sdk {
  #![allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    unused_imports,
    dead_code
  )]
  include!(concat!(env!("OUT_DIR"), "/sdk.rs"));

  pub(crate) fn check(status: i32, operation: &str) -> Result<(), String> {
    if status == RKNN3_SUCCESS as i32 {
      Ok(())
    } else {
      Err(format!("{operation} returned {status}"))
    }
  }

  pub(crate) fn tensor_name(attr: &rknn3_tensor_attr) -> Result<&[u8], String> {
    // c_char may be signed. Never read beyond the fixed-size SDK field.
    let bytes = unsafe { std::slice::from_raw_parts(attr.name.as_ptr().cast(), attr.name.len()) };
    std::ffi::CStr::from_bytes_until_nul(bytes)
      .map(std::ffi::CStr::to_bytes)
      .map_err(|_| "Unterminated RKNN3 tensor name".into())
  }

  #[test]
  fn tensor_names_are_bounded() {
    let mut attr = rknn3_tensor_attr::default();
    attr.name.fill(65);
    assert!(tensor_name(&attr).is_err());
    attr.name[1] = 0;
    assert_eq!(tensor_name(&attr).unwrap(), b"A");
  }
}

pub mod session;
