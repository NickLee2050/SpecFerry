use std::env;

fn main() {
  if env::var_os("CARGO_FEATURE_NATIVE_SDK").is_some() {
    generate_sdk();
  }
  if cfg!(all(
    feature = "native-sdk",
    feature = "native-delta",
    not(feature = "delta-reference-test")
  )) {
    return;
  }
  println!("cargo:rerun-if-env-changed=SPECFERRY_RK1828_BRIDGE_DIR");
  let directory = env::var("SPECFERRY_RK1828_BRIDGE_DIR")
    .expect("build the Rust runner through the RK1828 CMake target");
  println!("cargo:rustc-link-search=native={directory}");
  println!("cargo:rustc-link-lib=dylib=specferry_rk1828_bridge");
  println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
}

fn generate_sdk() {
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
      "rknn3_.*",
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
