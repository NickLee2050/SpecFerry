//! Checkpoint names and the common FP16 projection / FP32 normalization boundaries.
use super::*;
use std::collections::BTreeMap;
use DataType::{Float16, Float32};
use LinearBackend::MatMul;

pub fn hidden_spec(config: Config) -> TensorSpec {
  TensorSpec::new(Float16, [config.hidden, 1])
}

pub(super) fn kv_spec(config: Config) -> KvSpec {
  KvSpec {
    heads: config.heads,
    head_dim: config.head_dim(),
    capacity: config.capacity,
  }
}

fn check_shapes(weights: &WeightStore, expected: BTreeMap<String, Vec<usize>>) -> Result<()> {
  for (name, shape) in expected {
    let record = weights.find(&name)?;
    if record.spec != TensorSpec::new(Float16, shape) || record.bytes != record.spec.bytes()? {
      return Err(format!("OPT FP16 weight shape or length differs: {name}").into());
    }
  }
  Ok(())
}

pub fn validate_weights(weights: &WeightStore, config: Config, selected: &[usize]) -> Result<()> {
  config.check_selection(selected)?;
  kv_spec(config).validate()?;
  for &layer in selected {
    check_shapes(weights, config.layer_shapes(layer)?)?;
  }
  Ok(())
}

pub fn validate_model_weights(
  weights: &WeightStore,
  config: ModelConfig,
  layers: usize,
) -> Result<()> {
  config.validate()?;
  if layers == 0 || layers > config.decoder.layers || layers > weights.records().len() / 16 {
    return Err("Missing OPT layers or invalid resident count".into());
  }
  check_shapes(weights, config.io_shapes())?;
  validate_weights(weights, config.decoder, &(0..layers).collect::<Vec<_>>())
}

pub(super) struct Layer<'a> {
  pub weights: &'a WeightStore,
  pub config: Config,
  pub prefix: String,
}

impl<'a> Layer<'a> {
  pub fn new(weights: &'a WeightStore, config: Config, layer: usize) -> Result<Self> {
    Ok(Self {
      weights,
      config,
      prefix: config.prefix(layer)?,
    })
  }

  pub fn weight(&self, name: &str) -> Result<&WeightRecord> {
    self.weights.find(&format!("{}{name}", self.prefix))
  }

  fn linear(
    &self,
    g: &GraphBuilder,
    input: Tensor,
    name: &str,
    parts: usize,
    backend: LinearBackend,
  ) -> Result<Tensor> {
    g.linear(
      input,
      self.weights,
      self.weight(&format!("{name}.weight"))?,
      self.weight(&format!("{name}.bias"))?,
      parts,
      backend,
    )
  }

  fn norm(&self, g: &GraphBuilder, input: Tensor, name: &str) -> Result<Tensor> {
    let affine = |part: &str| {
      let record = self.weight(&format!("{name}.{part}"))?;
      g.weight_chunk(
        self.weights,
        record,
        TensorSpec::new(Float32, [input.spec.shape[0], 1]),
        0,
      )
    };
    g.layer_norm(
      input,
      affine("weight")?,
      affine("bias")?,
      self.config.epsilon,
    )
  }

  pub fn projections(
    &self,
    g: &GraphBuilder,
    hidden: Tensor,
    backend: LinearBackend,
  ) -> Result<[Tensor; 3]> {
    let q = self.linear(g, hidden, "self_attn.q_proj", 1, backend)?;
    let scale = g.scalar(1.0 / (self.config.head_dim() as f32).sqrt(), Float16)?;
    Ok([
      g.binary(Op::Multiply, q, scale)?,
      self.linear(g, hidden, "self_attn.k_proj", 1, backend)?,
      self.linear(g, hidden, "self_attn.v_proj", 1, backend)?,
    ])
  }

  pub fn output_projection(
    &self,
    g: &GraphBuilder,
    attended: Tensor,
    backend: LinearBackend,
  ) -> Result<Tensor> {
    self.linear(g, attended, "self_attn.out_proj", 1, backend)
  }

  pub fn attention_finish(
    &self,
    g: &GraphBuilder,
    hidden: Tensor,
    mixer: Tensor,
  ) -> Result<(Tensor, Tensor)> {
    let residual = g.binary(Op::Add, hidden, mixer)?;
    Ok((residual, self.norm(g, residual, "self_attn_layer_norm")?))
  }

  pub fn ffn_finish(
    &self,
    g: &GraphBuilder,
    normalized: Tensor,
    mlp: Tensor,
  ) -> Result<(Tensor, Tensor)> {
    let residual = g.binary(Op::Add, normalized, mlp)?;
    Ok((residual, self.norm(g, residual, "final_layer_norm")?))
  }

  pub fn feed_forward(
    &self,
    g: &GraphBuilder,
    normalized: Tensor,
    split: bool,
  ) -> Result<[Tensor; 5]> {
    let fc1 = self.linear(g, normalized, "fc1", if split { 2 } else { 1 }, MatMul)?;
    let activation = g.unary(Op::Relu, fc1, Float16)?;
    let mlp = self.linear(g, activation, "fc2", 1, MatMul)?;
    let (residual, output) = self.ffn_finish(g, normalized, mlp)?;
    Ok([fc1, activation, mlp, residual, output])
  }

  pub fn decoder_tail(
    &self,
    g: &GraphBuilder,
    hidden: Tensor,
    attended: Tensor,
    split: bool,
  ) -> Result<BTreeMap<&'static str, Tensor>> {
    let mixer = self.output_projection(g, attended, MatMul)?;
    let (residual, normalized) = self.attention_finish(g, hidden, mixer)?;
    let [fc1, activation, mlp, ffn_residual, output] = self.feed_forward(g, normalized, split)?;
    Ok(BTreeMap::from([
      ("mixer", mixer),
      ("attention_residual", residual),
      ("attention_norm", normalized),
      ("fc1", fc1),
      ("activation", activation),
      ("mlp", mlp),
      ("ffn_residual", ffn_residual),
      ("output", output),
    ]))
  }
}
