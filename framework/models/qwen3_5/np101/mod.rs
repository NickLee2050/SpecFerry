//! Qwen3.5-0.8B on NP101. All SDK graphs execute synchronously in one Context.
mod attention;
mod compiled;
mod decoder;
mod delta;
mod execution;
mod model;
mod packed;

use crate::api::*;
pub use execution::{execute, Session};
use specferry_inference::text::np101::{Components, Options};
use std::ops::Deref;

struct Config {
  components: Components,
  kv: KvSpec,
  delta: DeltaSpec,
}

/// Borrowed only during construction. The model owns the bank and all graph bindings.
struct LayerSetup<'a> {
  context: &'a Context,
  weights: &'a WeightStore,
  config: &'a Config,
  bank: &'a WeightBank,
  layer: usize,
  options: Options,
}

impl Deref for Config {
  type Target = Components;

  fn deref(&self) -> &Components {
    &self.components
  }
}

impl Config {
  fn new(components: Components) -> Result<Self> {
    components.validate_model()?;
    let kv = KvSpec {
      heads: components.kv_heads,
      head_dim: components.head_dim,
      capacity: components.capacity,
    };
    let delta = DeltaSpec {
      hidden: components.hidden,
      heads: components.delta_heads,
      key_dim: components.key_dim,
      value_dim: components.value_dim,
      convolution_width: components.convolution_width,
      epsilon: components.epsilon,
    };
    kv.validate()?;
    delta.validate()?;
    Ok(Self {
      components,
      kv,
      delta,
    })
  }

  fn hidden_spec(&self) -> TensorSpec {
    TensorSpec::new(DataType::Float16, [self.hidden, 1])
  }

  fn norm(
    &self,
    graph: &GraphBuilder,
    weights: &WeightStore,
    name: &str,
    input: Tensor,
  ) -> Result<Tensor> {
    let scale = graph.weight(
      weights,
      weights.find(name)?,
      TensorSpec::new(DataType::Float16, [self.hidden]),
    )?;
    graph.rms_norm(input, scale, self.epsilon, 1.0, DataType::Float16)
  }
}
