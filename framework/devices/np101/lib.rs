//! NP101 operators and model adapters backed by the target's OpenVX SDK.

pub mod api;

#[path = "../../models/opt/np101/mod.rs"]
pub mod opt;
#[path = "../../models/qwen3_5/np101/mod.rs"]
pub mod qwen;
