#[cfg(any(
  not(feature = "native-sdk"),
  not(feature = "native-delta"),
  all(test, feature = "delta-reference-test")
))]
mod bridge;
use specferry_inference::fp16;
pub mod graph;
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

#[cfg(feature = "native-sdk")]
pub mod sdk {
  #![allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    dead_code
  )]
  include!(concat!(env!("OUT_DIR"), "/sdk.rs"));
}

#[cfg(feature = "native-sdk")]
pub mod session;
