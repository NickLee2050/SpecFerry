//! NP101 execution is synchronous. Handles, mapped regions and SDK references
//! are confined to their owning thread, and all budgets are charged before use.

mod context;
pub mod identity;
mod kv_cache;
mod memory_budget;
mod ops;
mod runtime_profile;
mod sdk;
mod tensor;
mod tensor_spec;
mod weights;

pub use context::{Context, Graph};
pub use kv_cache::*;
pub use memory_budget::{MemoryBudget, SEGMENT_PAYLOAD_LIMIT};
pub use ops::*;
pub use runtime_profile::*;
pub use specferry_inference::Result;
pub use tensor::*;
pub use tensor_spec::*;
pub use weights::*;

#[cfg(test)]
#[path = "../../../../tests/unit/devices/np101/mod.rs"]
mod tests;
