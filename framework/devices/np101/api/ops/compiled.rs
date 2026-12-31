use super::super::{sdk, Result, TensorSpec, WeightStore};
use super::{GraphBuilder, Tensor};
use specferry_inference::artifacts::{Entry, Port};
use std::ffi::CString;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Default)]
pub struct CompiledGraphSpec {
  pub path: PathBuf,
  pub inputs: Vec<TensorSpec>,
  pub outputs: Vec<TensorSpec>,
  pub constant_bytes: usize,
  pub graph_version: [u32; 3],
}

fn ports(ports: &[Port], order: &[usize]) -> Result<Vec<TensorSpec>> {
  if ports.is_empty() || order.len() != ports.len() {
    return Err("invalid compiled graph port count".into());
  }
  let mut seen = vec![false; order.len()];
  for &slot in order {
    if slot >= seen.len() || seen[slot] {
      return Err("invalid compiled graph port permutation".into());
    }
    seen[slot] = true;
  }
  ports.iter().map(TensorSpec::from_port).collect()
}

impl CompiledGraphSpec {
  pub fn from_entry<T>(entry: &Entry<T>, root: &Path, weights: &WeightStore) -> Result<Self> {
    let path = entry.validate(root)?;
    for (name, &bytes) in &entry.sources {
      if weights.find(name)?.bytes != bytes {
        return Err(format!("compiled weight size differs: {name}").into());
      }
    }
    if entry.graph_version[0] == 0 {
      return Err("missing compiled graph version".into());
    }
    Ok(Self {
      path,
      inputs: ports(&entry.inputs, &entry.input_order)?,
      outputs: ports(&entry.outputs, &entry.output_order)?,
      graph_version: entry.graph_version,
      constant_bytes: entry.constant_bytes,
    })
  }
}

impl GraphBuilder {
  pub fn compiled(
    &self,
    spec: &CompiledGraphSpec,
    inputs: &[Tensor],
    bindings: &[Tensor],
  ) -> Result<Vec<Tensor>> {
    let metadata = spec.path.symlink_metadata()?;
    if !metadata.is_file() || metadata.len() == 0 {
      return Err("compiled graph requires a nonempty regular file".into());
    }
    let path = CString::new(
      std::path::absolute(&spec.path)?
        .as_os_str()
        .as_encoded_bytes(),
    )?;
    if inputs.is_empty()
      || inputs.len() != spec.inputs.len()
      || spec.outputs.is_empty()
      || (!bindings.is_empty() && bindings.len() != spec.outputs.len())
    {
      return Err("compiled graph port count mismatch".into());
    }
    for (&input, &expected) in inputs.iter().zip(&spec.inputs) {
      if input.spec != expected {
        return Err("compiled graph input contract differs".into());
      }
      self.native(input)?;
    }
    for output in &spec.outputs {
      output.bytes()?;
    }
    for (index, &tensor) in bindings.iter().enumerate() {
      let storage = self.native(tensor)?;
      if storage.attr().is_const != 0 || tensor.spec != spec.outputs[index] {
        return Err("invalid compiled graph output binding".into());
      }
      for &other in inputs.iter().chain(&bindings[..index]) {
        let alias = self.native(other)?;
        if tensor.id == other.id
          || (!storage.vx().is_null() && storage.vx() == alias.vx())
          || std::rc::Rc::ptr_eq(&self.graph.lease(tensor.id)?, &self.graph.lease(other.id)?)
        {
          return Err("compiled graph output aliases another port".into());
        }
      }
    }
    self.graph.set_version(spec.graph_version)?;
    // Charge each NBG node independently before the SDK imports its constants.
    let path = self.graph.compiled_path(path, spec.constant_bytes)?;
    let outputs = if bindings.is_empty() {
      spec
        .outputs
        .iter()
        .map(|&s| self.tensor(s))
        .collect::<Result<Vec<_>>>()?
    } else {
      bindings.to_vec()
    };
    let ports = (inputs.len(), outputs.len());
    let mut node = self.ports(sdk::VSI_NN_OP_NBG, inputs, &outputs, Some(ports))?;
    node.params().nbg.type_ = sdk::VSI_NN_NBG_FILE;
    node.params().nbg.url = path;
    Ok(outputs)
  }
}
