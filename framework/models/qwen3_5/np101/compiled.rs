use super::Config;
use crate::api::*;
use specferry_inference::artifacts::Manifest;
use specferry_inference::text::np101::*;
use std::collections::BTreeMap;
use std::path::Path;

pub(super) struct Block {
  pub graph: CompiledGraphSpec,
  pub packed_layer: Option<usize>,
  pub normalized: bool,
  pub width: usize,
  input_order: Vec<usize>,
  output_order: Vec<usize>,
}

impl Block {
  /// Only the NBG node uses SDK slot order. Graph IO stays in logical order.
  pub fn bind(
    &self,
    builder: &GraphBuilder,
    inputs: &[Tensor],
    destinations: &[Tensor],
  ) -> Result<Vec<Tensor>> {
    if self.packed_layer.is_some() {
      return Err("packed DeltaNet must bind all three NBGs and its source kernel".into());
    }
    let reorder = |logical: &[Tensor], order: &[usize]| -> Result<Vec<Tensor>> {
      if logical.len() != order.len() {
        return Err("Qwen NBG binding count differs".into());
      }
      let mut sdk = logical.to_vec();
      for (&slot, tensor) in order.iter().zip(logical) {
        sdk[slot] = *tensor;
      }
      Ok(sdk)
    };
    let sdk_inputs = reorder(inputs, &self.input_order)?;
    let sdk_outputs = if destinations.is_empty() {
      Vec::new()
    } else {
      reorder(destinations, &self.output_order)?
    };
    let bound = builder.compiled(&self.graph, &sdk_inputs, &sdk_outputs)?;
    if bound.len() != self.output_order.len() {
      return Err("Qwen NBG output count differs".into());
    }
    Ok(self.output_order.iter().map(|&slot| bound[slot]).collect())
  }
}

type Blocks = BTreeMap<usize, Block>;

pub(super) struct Artifacts {
  pub mixers: Blocks,
  pub feed_forward: Blocks,
  pub prefill: Blocks,
}

impl Artifacts {
  /// Complete all file, SDK, source and budget checks before creating a Context.
  pub fn load(
    directory: &Path,
    weights: &WeightStore,
    config: &Config,
    options: Options,
  ) -> Result<Self> {
    let specs = weight_specs(config)?;
    if specs.len() != weights.records().len() {
      return Err("Unexpected Qwen tensor count".into());
    }
    let mut sizes = BTreeMap::new();
    for port in specs {
      let record = weights.find(&port.name)?;
      if record.spec != TensorSpec::from_port(&port)? {
        return Err(format!("Qwen weight shape or precision differs: {}", port.name).into());
      }
      sizes.insert(port.name, record.bytes);
    }
    let package = PackageSet::read(
      directory,
      config,
      options,
      weights.pack_id(),
      &sizes,
      runtime_profile().target,
    )?;
    verify_compiled_sdk(&package.mixers.sdk)?;
    let load = |manifest: Manifest<Metadata>, root: &Path| -> Result<Blocks> {
      let mut result = Blocks::new();
      for entry in manifest.graphs {
        let graph = CompiledGraphSpec::from_entry(&entry, root, weights)?;
        let layer = entry.layer.ok_or("missing Qwen layer")?;
        let packed = matches!(entry.metadata.implementation, Implementation::Packed { .. });
        result.insert(
          layer,
          Block {
            graph,
            packed_layer: packed.then_some(layer),
            normalized: entry.metadata.includes_input_norm,
            width: entry.metadata.batch_tokens,
            input_order: entry.input_order,
            output_order: entry.output_order,
          },
        );
      }
      Ok(result)
    };
    let mixers = load(package.mixers, directory)?;
    let mut feed_forward = load(package.feed_forward, directory)?;
    if let Ok(layer) = usize::try_from(options.handwritten_ffn_layer) {
      feed_forward.remove(&layer);
    }
    let prefill = package
      .prefill
      .map(|m| load(m, &directory.join("prefill")))
      .transpose()?
      .unwrap_or_default();
    Ok(Self {
      mixers,
      feed_forward,
      prefill,
    })
  }
}
