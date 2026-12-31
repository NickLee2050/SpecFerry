//! NP101 Qwen3.5-0.8B text deployment. The host never links the device executor.
mod compiler;
mod graphs;
mod package;
mod reference;
mod request;
mod weights;

use clap::Subcommand;
use serde_json::{json, Value};
use specferry_inference::Result;
use std::path::PathBuf;

pub use package::validate_package;
pub use reference::validate as validate_reference;
pub(crate) use request::validate_metadata;
pub use weights::verify;

#[derive(Debug, Subcommand)]
pub enum QwenAction {
  /// Inspect or publish the pinned Qwen3.5 text checkpoint and memory estimate.
  ExportWeights(weights::ExportWeights),
  /// Verify the complete text tensor inventory, axes and precision policy.
  VerifyWeights {
    #[arg(long)]
    deployment: PathBuf,
  },
  /// Render one chat request, resolve greedy generation and optionally compute a CPU reference.
  Prepare(request::Prepare),
  /// Compare sequential and block CPU references with layer 0 and 3 diagnostic traces.
  Reference(reference::alignment::Reference),
  /// Export single-step or block ONNX layers and optionally compile an audited NBG group.
  ExportGraphs(compiler::ExportGraphs),
  /// Import source-bound M16 or mixed M32 prefill graphs after checking VPMN descriptors.
  ImportPrefill(package::ImportPrefill),
  /// Assemble audited M1, FFN and optional prefill groups for a request.
  Package(package::Assemble),
  /// Check a complete package, request and CPU reference without loading the SDK.
  VerifyPackage(package::VerifyPackage),
}

impl QwenAction {
  pub fn run(&self) -> Result<Value> {
    match self {
      Self::ExportWeights(action) => action.run(),
      Self::VerifyWeights { deployment } => {
        let m = verify(deployment)?;
        Ok(
          json!({"status":"verified","pack_id":m["pack_id"],"repo_id":m["repo_id"],
          "revision":m["revision"],"tensors":weights::sizes(&m)?.len(),
          "bytes":m["files"]["weights.bin"]["bytes"]}),
        )
      }
      Self::Prepare(action) => action.run(),
      Self::Reference(action) => action.run(),
      Self::ExportGraphs(action) => action.run(),
      Self::ImportPrefill(action) => action.run(),
      Self::Package(action) => action.run(),
      Self::VerifyPackage(action) => validate_package(
        &action.deployment,
        &action.package,
        &action.request,
        &action.target,
      ),
    }
  }
}

#[cfg(test)]
mod tests;
