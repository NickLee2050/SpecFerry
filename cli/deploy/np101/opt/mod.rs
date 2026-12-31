//! Host-side OPT-350M preparation. The CLI has no board runtime dependency.
mod archive;
mod compiler;
mod components;
mod conversation;
mod counters;
mod cpu;
mod diagnostics;
mod evaluate;
mod export;
mod generation;
mod graph;
pub(crate) mod model_check;
mod probe;
mod reference;
mod request;
mod weights;

use clap::Subcommand;
use serde_json::Value;
use specferry_inference::Result;

pub(crate) use components::{component_arguments, evaluate_component};
pub use evaluate::{evaluate, evaluate_resident};
pub use export::verify_package;
pub use reference::{validate_request, validate_soc_request};
pub use weights::{model_config, verify_export, weight_sizes, MODEL_ID, REVISION};

#[derive(Debug, Subcommand)]
pub enum OptAction {
  /// Read local OPT-350M tensors and publish an FP16 weight pack.
  ExportWeights(weights::ExportWeights),
  /// Validate a weight pack's index, shapes, origin and tied head.
  VerifyWeights(weights::VerifyWeights),
  /// Prepare a resident or graph-executor request with checkpoint selection settings.
  Prepare(request::Prepare),
  /// Prepare the supervised EP C256 three-turn benchmark with fresh CPU references.
  Conversation(conversation::Conversation),
  /// Compare cached OPT inference with fresh prefixes and retain CPU traces.
  Reference(diagnostics::Reference),
  /// Prepare a decoder, teacher, embedding or synthetic selection fixture.
  PrepareComponents(components::PrepareComponents),
  /// Compare a supervised OPT probe with its independent CPU fixture.
  EvaluateComponents(components::EvaluateComponents),
  /// Build fixed-shape OPT ONNX models and optionally compile NBGs.
  ExportGraphs(export::ExportGraphs),
  /// Validate an OPT export and publish only the runtime binaries and manifest.
  Package(export::Package),
  /// Check an OPT runtime package against local weights and SDK files.
  VerifyPackage(export::VerifyPackage),
}

impl OptAction {
  pub fn run(&self) -> Result<Value> {
    match self {
      Self::ExportWeights(action) => action.run(),
      Self::VerifyWeights(action) => action.run(),
      Self::Prepare(action) => action.run(),
      Self::Conversation(action) => action.run(),
      Self::Reference(action) => action.run(),
      Self::PrepareComponents(action) => action.run(),
      Self::EvaluateComponents(action) => action.run(),
      Self::ExportGraphs(action) => action.run(),
      Self::Package(action) => action.run(),
      Self::VerifyPackage(action) => action.run(),
    }
  }
}
