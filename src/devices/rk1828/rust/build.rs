use std::env;

fn main() {
    println!("cargo:rerun-if-env-changed=SPECFERRY_RK1828_BRIDGE_DIR");
    let directory = env::var("SPECFERRY_RK1828_BRIDGE_DIR")
        .expect("build the Rust runner through the RK1828 CMake target");
    println!("cargo:rustc-link-search=native={directory}");
    println!("cargo:rustc-link-lib=dylib=specferry_rk1828_bridge");
    println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
}
