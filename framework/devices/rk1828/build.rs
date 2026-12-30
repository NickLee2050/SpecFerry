use std::env;

fn main() {
  use std::{path::PathBuf, process::Command};
  for key in [
    "BINDGEN",
    "RKNN3_INCLUDE_DIR",
    "RKNN3_LIBRARY",
    "LIBCLANG_PATH",
  ] {
    println!("cargo:rerun-if-env-changed={key}");
  }
  let headers = PathBuf::from(env::var_os("RKNN3_INCLUDE_DIR").expect("missing RKNN3_INCLUDE_DIR"));
  println!("cargo:rerun-if-changed={}", headers.display());
  let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("sdk.rs");
  let status = Command::new(env::var_os("BINDGEN").unwrap_or_else(|| "bindgen".into()))
    .arg(headers.join("rknn3_api.h"))
    .args([
      "--allowlist-function",
      concat!(
        "rknn3_(init|destroy|query|model_init|load_model_from_path|load_weight_chunk|",
        "create_mem|destroy_mem|mem_sync(_range)?|set_shape|run|",
        "session_(init|destroy|run|query_state|set_callback|clear_kvcache|set_kvcache_policy))"
      ),
      "--allowlist-var",
      "(RKNN3|RKLLM|LLM).*",
      "--allowlist-type",
      "(rknn3_|RKLLM|LLM).*",
      "--no-prepend-enum-name",
      "--with-derive-default",
      "--no-layout-tests",
      "--no-doc-comments",
      "-o",
    ])
    .arg(out)
    .status()
    .expect("install bindgen for native SDK builds");
  assert!(status.success(), "failed to generate RKNN3 bindings");
  if let Some(lib) = env::var_os("RKNN3_LIBRARY") {
    println!(
      "cargo:rustc-link-search=native={}",
      PathBuf::from(lib).parent().unwrap().display()
    );
  }
  println!("cargo:rustc-link-lib=dylib=rknn3_api");
}
