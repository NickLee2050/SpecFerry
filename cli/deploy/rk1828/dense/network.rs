//! Static FP32 source graphs. RKNN3 owns all requested quantization and port conversion.
use super::checkpoint::{Architecture, Checkpoint};
use super::experts::EXPERTS;
use super::{Family, Layer};
use crate::deploy::onnx::{int, ints, Graph, F32};
use onnx_protobuf::ModelProto;
use rayon::prelude::*;
use specferry_inference::Result;
use std::collections::BTreeMap;

pub(super) type Parameters = BTreeMap<String, Vec<f32>>;
pub(super) const FILTER: [&str; 4] = [
  "linear_attn.conv1d.weight",
  "linear_attn.dt_bias",
  "linear_attn.A_log",
  "linear_attn.norm.weight",
];

pub(super) fn parameters(ck: &Checkpoint, c: &Architecture, layer: usize) -> Result<Parameters> {
  filtered_parameters(ck, c, layer, |_| true)
}

pub(super) fn filtered_parameters(
  ck: &Checkpoint,
  c: &Architecture,
  layer: usize,
  include: impl Fn(&str) -> bool,
) -> Result<Parameters> {
  let shapes = c.layer_shapes(layer)?;
  let load = |(name, shape): (String, Vec<usize>)| -> Result<(String, Vec<f32>)> {
    let data = ck.tensor(&format!("layers.{layer}.{name}"), &shape)?;
    Ok((name, data))
  };
  shapes
    .into_iter()
    .filter(|(name, _)| include(name))
    .map(load)
    .collect()
}

pub(super) struct Network<'a> {
  pub c: &'a Architecture,
  pub weights: &'a Parameters,
  pub rows: usize,
  pub g: Graph,
  pub repeat: bool,
  pub separate: bool,
  pub dynamic_capacity: bool,
}

impl<'a> Network<'a> {
  pub fn new(c: &'a Architecture, weights: &'a Parameters, rows: usize) -> Self {
    Self {
      c,
      weights,
      rows,
      g: Graph::default(),
      repeat: false,
      separate: false,
      dynamic_capacity: false,
    }
  }
  pub fn finish(
    mut self,
    name: &str,
    outputs: Vec<(&str, String, Vec<usize>)>,
  ) -> Result<ModelProto> {
    for (out, value, shape) in outputs {
      if out != value {
        self.g.node("Identity", &[&value], out, &[]);
      }
      self.g.output(out, F32, &shape);
    }
    // All operators use the opset 17 signatures (including ReduceSum axes as an input).
    let mut model = self.g.finish(name)?;
    model.opset_import[0].version = 17;
    model.ir_version = 8;
    Ok(model)
  }

  pub fn tensor(&mut self, name: &str, shape: &[usize], data: &[f32]) -> String {
    self.g.constant(
      name,
      F32,
      shape,
      data.iter().flat_map(|x| x.to_le_bytes()).collect(),
    )
  }
  pub fn scale(&mut self, x: &str, factor: f32, out: &str) -> String {
    let w = self.g.scalar(&format!("{out}_scale"), F32, factor);
    self.g.node("Mul", &[x, &w], out, &[])
  }
  pub fn slice(&mut self, x: &str, axis: i64, first: usize, len: usize, name: &str) -> String {
    let begin = self.g.integers(&format!("{name}_start"), &[first as i64]);
    let end = self
      .g
      .integers(&format!("{name}_end"), &[(first + len) as i64]);
    let axes = self.g.integers(&format!("{name}_axes"), &[axis]);
    self.g.node("Slice", &[x, &begin, &end, &axes], name, &[])
  }
  pub fn concat(&mut self, values: &[&str], axis: i64, name: &str) -> String {
    self.g.node("Concat", values, name, &[int("axis", axis)])
  }
  pub fn swap_heads(&mut self, value: &str, name: &str) -> String {
    self
      .g
      .node("Transpose", &[value], name, &[ints("perm", &[0, 2, 1, 3])])
  }
  pub fn matmul(&mut self, x: &str, k: usize, matrix: &[f32], name: &str) -> String {
    // F.linear stores [out, in]. Tile the transpose so the compiler sees [in, out]
    // initializers directly, without adding a runtime transpose to each projection.
    let n = matrix.len() / k;
    let mut raw = vec![0; 4 * matrix.len()];
    raw
      .par_chunks_mut(16 * n * 4)
      .enumerate()
      .for_each(|(block, bytes)| {
        let cols = bytes.len() / (4 * n);
        for (j, row) in matrix.chunks_exact(k).enumerate() {
          let input = &row[block * 16..][..cols];
          for (col, &v) in input.iter().enumerate() {
            let offset = (col * n + j) * 4;
            bytes[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
          }
        }
      });
    let w = self
      .g
      .constant(&format!("{name}_weight"), F32, &[k, n], raw);
    self.g.node("MatMul", &[x, &w], name, &[])
  }
  pub fn linear(&mut self, x: &str, k: usize, source: &str, name: &str) -> String {
    self.matmul(x, k, &self.weights[&format!("{source}.weight")], name)
  }
  pub fn rms(&mut self, x: &str, source: Option<&str>, name: &str) -> String {
    let key = |suffix: &str| format!("{name}_{suffix}");
    let square = self.g.node("Mul", &[x, x], &key("squared"), &[]);
    let mean = self.g.node(
      "ReduceMean",
      &[&square],
      &key("mean"),
      &[ints("axes", &[-1]), int("keepdims", 1)],
    );
    let eps = self.g.scalar(&key("eps"), F32, self.c.eps);
    let variance = self.g.node("Add", &[&mean, &eps], &key("variance"), &[]);
    let root = self.g.node("Sqrt", &[&variance], &key("root"), &[]);
    let value = self.g.node("Div", &[x, &root], &key("normalized"), &[]);
    let Some(source) = source else {
      return value;
    };
    let mut weights = self.weights[&format!("{source}.weight")].clone();
    if self.c.family.qwen() {
      for w in &mut weights {
        *w += 1.;
      }
    }
    let scale = self.tensor(&key("weight"), &[weights.len()], &weights);
    self.g.node("Mul", &[&value, &scale], name, &[])
  }
  pub fn activate(&mut self, x: &str, name: &str) -> String {
    let key = |suffix: &str| format!("{name}_{suffix}");
    if self.c.family.qwen() {
      let gate = self.g.node("Sigmoid", &[x], &key("sigmoid"), &[]);
      return self.g.node("Mul", &[x, &gate], name, &[]);
    }
    let square = self.g.node("Mul", &[x, x], &key("square"), &[]);
    let cube = self.g.node("Mul", &[x, &square], &key("cube"), &[]);
    let cubic = self.scale(&cube, 0.044715, &key("cubic"));
    let inner = self.g.node("Add", &[x, &cubic], &key("inner"), &[]);
    let scaled = self.scale(&inner, (2. / std::f32::consts::PI).sqrt(), &key("scaled"));
    let tanh = self.g.node("Tanh", &[&scaled], &key("tanh"), &[]);
    let one = self.g.scalar(&key("one"), F32, 1.);
    let shifted = self.g.node("Add", &[&tanh, &one], &key("shifted"), &[]);
    let half = self.scale(x, 0.5, &key("half"));
    self.g.node("Mul", &[&shifted, &half], name, &[])
  }

  pub fn ple(mut self) -> Result<ModelProto> {
    let (h, layers, width) = (
      self.c.width,
      self.c.family.dimensions().layers,
      self.c.ple(),
    );
    let shape = [1, self.rows, layers, width];
    self.g.input("hidden", F32, &[1, self.rows, h]);
    self.g.input("table", F32, &[1, self.rows, layers * width]);
    let projected = self.linear("hidden", h, "per_layer_model_projection", "projected");
    let scaled = self.scale(&projected, (h as f32).sqrt().recip(), "scaled");
    let reshaped = self.g.reshape(&scaled, "projected_features", &shape);
    let normalized = self.rms(&reshaped, Some("per_layer_projection_norm"), "ple_norm");
    let table = self.g.reshape("table", "token_features", &shape);
    let scaled = self.scale(&table, (width as f32).sqrt(), "table_scaled");
    let combined = self.g.node("Add", &[&normalized, &scaled], "combined", &[]);
    let result = self.scale(&combined, std::f32::consts::FRAC_1_SQRT_2, "blended");
    let (output, dims) = if self.rows == 1 {
      (result, shape.to_vec())
    } else {
      let dims = vec![1, self.rows, layers * width];
      (self.g.reshape(&result, "flattened", &dims), dims)
    };
    self.finish("gemma_ple", vec![("ple", output, dims)])
  }

  pub fn head(mut self, matrix: &[f32]) -> Result<ModelProto> {
    let h = self.c.width;
    self.g.input("hidden", F32, &[1, 1, h]);
    let x = self.rms("hidden", Some("norm"), "normalized");
    let mut y = self.matmul(&x, h, matrix, "scores");
    if let Some(cap) = self.c.config["final_logit_softcapping"].as_f64() {
      let cap = cap as f32;
      if !cap.is_finite() || cap <= 0. {
        return Err("Invalid final logit cap".into());
      }
      let scalar = self.g.scalar("cap", F32, cap);
      let scaled = self.g.node("Div", &[&y, &scalar], "scaled", &[]);
      let saturated = self.g.node("Tanh", &[&scaled], "saturated", &[]);
      y = self.g.node("Mul", &[&saturated, &scalar], "capped", &[]);
    }
    self.finish(
      "dense_head",
      vec![("logits", y, vec![1, 1, matrix.len() / h])],
    )
  }

  pub fn delta(mut self, input: bool, grouping: &str) -> Result<ModelProto> {
    let (m, h) = (self.rows, self.c.width);
    let n = self.weights["linear_attn.dt_bias"].len();
    self.g.input("hidden", F32, &[1, m, h]);
    if input {
      let normalized = self.rms("hidden", Some("input_layernorm"), "input_norm");
      let parts = ["qkv", "z", "a", "b"];
      let separate = match grouping {
        "separate" => 4,
        "gates" => 2,
        "all" => 0,
        _ => return Err("Invalid projection grouping".into()),
      };
      let mut outputs = Vec::new();
      for name in &parts[..separate] {
        outputs.push(self.linear(&normalized, h, &format!("linear_attn.in_proj_{name}"), name));
      }
      if separate < 4 {
        let weights = parts[separate..]
          .iter()
          .flat_map(|name| {
            self.weights[&format!("linear_attn.in_proj_{name}.weight")]
              .iter()
              .copied()
          })
          .collect::<Vec<_>>();
        outputs.push(self.matmul(&normalized, h, &weights, "grouped"));
      }
      let out = if outputs.len() == 1 {
        outputs.remove(0)
      } else {
        self.concat(
          &outputs.iter().map(String::as_str).collect::<Vec<_>>(),
          2,
          "projection",
        )
      };
      self.finish(
        "dense_delta_in",
        vec![("projection", out, vec![1, m, 4096 + 258 * n])],
      )
    } else {
      self.g.input("mixed", F32, &[1, m, 128 * n]);
      let projected = self.linear("mixed", 128 * n, "linear_attn.out_proj", "mixer");
      let residual = self
        .g
        .node("Add", &["hidden", &projected], "after_attention", &[]);
      let y = self.ffn(&residual, None, None)?;
      self.finish("dense_delta_out", vec![("result", y, vec![1, m, h])])
    }
  }

  fn residual(&mut self, x: &str, y: &str, out: &str) -> String {
    if self.separate {
      let negative = self.g.node("Neg", &[y], &format!("{out}_negative"), &[]);
      self.g.node("Sub", &[x, &negative], out, &[])
    } else {
      self.g.node("Add", &[x, y], out, &[])
    }
  }

  pub fn routed_ffn(mut self) -> Result<ModelProto> {
    if self.c.family != Family::Moe {
      return Err("External expert scales require a MoE layer".into());
    }
    let shape = [self.rows, self.c.width];
    self.g.input("residual", F32, &shape);
    self.g.input("scales", F32, &[self.rows, EXPERTS]);
    let result = self.ffn("residual", None, Some("scales"))?;
    self.finish("routed_ffn", vec![("result", result, shape.to_vec())])
  }

  fn ffn(&mut self, residual: &str, ple: Option<&str>, scales: Option<&str>) -> Result<String> {
    let h = self.c.width;
    let qwen = self.c.family.qwen();
    let pre = if qwen {
      "post_attention_layernorm"
    } else {
      "pre_feedforward_layernorm"
    };
    let x = self.rms(residual, Some(pre), "before_ffn");
    let gate = self.linear(&x, h, "mlp.gate_proj", "gate");
    let up = self.linear(&x, h, "mlp.up_proj", "up");
    let act = self.activate(&gate, "activation");
    let gated = self.g.node("Mul", &[&act, &up], "gated", &[]);
    let k = self.weights["mlp.gate_proj.weight"].len() / h;
    let mut y = self.linear(&gated, k, "mlp.down_proj", "down");
    if self.c.family == Family::Moe {
      let dense = self.rms(&y, Some("post_feedforward_layernorm_1"), "dense_norm");
      let routed = match scales {
        Some(weights) => self.weighted_experts(residual, weights)?,
        None => self.experts(residual)?,
      };
      let routed = self.rms(&routed, Some("post_feedforward_layernorm_2"), "routed_norm");
      y = self.g.node("Add", &[&dense, &routed], "mixture", &[]);
    }
    if !qwen {
      y = self.rms(&y, Some("post_feedforward_layernorm"), "after_ffn");
    }
    let mut x = self.residual(residual, &y, "ffn_residual");
    if let Some(ple) = ple {
      let gate = self.linear(&x, h, "per_layer_input_gate", "ple_gate");
      let act = self.activate(&gate, "ple_activation");
      let gated = self.g.node("Mul", &[&act, ple], "ple_gated", &[]);
      let projected = self.linear(
        &gated,
        self.c.ple(),
        "per_layer_projection",
        "ple_projection",
      );
      let y = self.rms(&projected, Some("post_per_layer_input_norm"), "after_ple");
      x = self.residual(&x, &y, "ple_residual");
    }
    if !qwen {
      x = self.scale(&x, self.weights["layer_scalar"][0], "layer_output");
    }
    Ok(x)
  }

  fn rotate(&mut self, x: &str, d: usize, r: usize, name: &str) -> String {
    let key = |suffix: &str| format!("{name}_{suffix}");
    let first = self.slice(x, 3, 0, r / 2, &key("first"));
    let second = self.slice(x, 3, r / 2, r / 2, &key("second"));
    let minus = self.g.node("Neg", &[&second], &key("negated"), &[]);
    let turned = self.concat(&[&minus, &first], 3, &key("turn"));
    let rotary = if d == r {
      x.into()
    } else {
      self.slice(x, 3, 0, r, &key("prefix"))
    };
    let a = self.g.node("Mul", &[&rotary, "cosine"], &key("real"), &[]);
    let b = self.g.node("Mul", &[&turned, "sine"], &key("imag"), &[]);
    let result = self.g.node("Add", &[&a, &b], &key("sum"), &[]);
    if d == r {
      return result;
    }
    let tail = self.slice(x, 3, r, d - r, &key("tail"));
    self.concat(&[&result, &tail], 3, name)
  }

  fn inputs(
    &mut self,
    spec: &Layer,
    shared: bool,
    capacity: usize,
    r: usize,
    packed: bool,
  ) -> Result<()> {
    let (m, h, w, d, k) = (
      self.rows,
      self.c.width,
      self.c.ple(),
      spec.width,
      spec.heads,
    );
    let past = if shared {
      capacity
    } else {
      capacity - if self.repeat { 2 * m } else { m }
    };
    if packed {
      let total = h + 2 * r + w + capacity;
      self.g.input("bundle", F32, &[1, m, total]);
      self.g.input("history", F32, &[1, 2 * k, past, d]);
      let mut start = 0;
      for (name, width) in [
        ("hidden", h),
        ("cos", r),
        ("sin", r),
        ("ple", w),
        ("bias", capacity),
      ] {
        if width != 0 {
          self.slice("bundle", 2, start, width, name);
          start += width;
        }
      }
      if self.dynamic_capacity {
        let axis = self.g.integers("mask_axis", &[1]);
        self.g.node("Unsqueeze", &["bias", &axis], "mask", &[]);
      } else {
        self.g.reshape("bias", "mask", &[1, 1, m, capacity]);
      }
      self.slice("history", 1, 0, k, "key");
      self.slice("history", 1, k, k, "value");
    } else {
      self.g.input("hidden", F32, &[1, m, h]);
      self.g.input("cos", F32, &[1, m, r]);
      self.g.input("sin", F32, &[1, m, r]);
      self.g.input("key", F32, &[1, k, past, d]);
      self.g.input("value", F32, &[1, k, past, d]);
      self.g.input("mask", F32, &[1, 1, m, capacity]);
      if w != 0 {
        self.g.input("ple", F32, &[1, m, w]);
      }
    }
    self.g.reshape("cos", "cosine", &[1, m, 1, r]);
    self.g.reshape("sin", "sine", &[1, m, 1, r]);
    Ok(())
  }

  pub fn attention(self, index: usize, capacity: usize, packed: bool) -> Result<ModelProto> {
    self.attention_graph(index, capacity, packed, None)
  }

  pub fn routed_attention(
    self,
    index: usize,
    capacity: usize,
    channel_softmax: bool,
  ) -> Result<ModelProto> {
    if self.c.family != Family::Moe {
      return Err("External routing requires a MoE layer".into());
    }
    self.attention_graph(index, capacity, true, Some(channel_softmax))
  }

  fn attention_graph(
    mut self,
    index: usize,
    capacity: usize,
    packed: bool,
    router: Option<bool>,
  ) -> Result<ModelProto> {
    let spec = self.c.family.layer(index)?;
    let (d, k, h, m, q) = (
      spec.width,
      spec.heads,
      self.c.width,
      self.rows,
      self.c.queries,
    );
    let shared = spec.owner != index;
    let qwen = self.c.family.qwen();
    let r = self.c.rotary(&spec)?.width();
    self.inputs(&spec, shared, capacity, r, packed)?;
    let x = self.rms("hidden", Some("input_layernorm"), "input_norm");
    let projected = self.linear(&x, h, "self_attn.q_proj", "q_proj");
    let channels = if qwen { 2 * d } else { d };
    let query = self.g.reshape(&projected, "q_heads", &[1, m, q, channels]);
    let (query, gate) = if qwen {
      let gate = self.slice(&query, 3, d, d, "gate_heads");
      let gate = self.g.reshape(&gate, "q_gate", &[1, m, q * d]);
      (self.slice(&query, 3, 0, d, "q_rows"), Some(gate))
    } else {
      (query, None)
    };
    let query = self.rms(&query, Some("self_attn.q_norm"), "q_norm");
    let query = self.rotate(&query, d, r, "q_rotary");
    let query = self.swap_heads(&query, "query");
    let (key, value) = if shared {
      (String::from("key"), String::from("value"))
    } else {
      let key = self.linear(&x, h, "self_attn.k_proj", "k_proj");
      let key = self.g.reshape(&key, "key_heads", &[1, m, k, d]);
      let value = if self.c.values_from_keys(&spec) {
        key.clone()
      } else {
        let projected = self.linear(&x, h, "self_attn.v_proj", "v_proj");
        self.g.reshape(&projected, "value_heads", &[1, m, k, d])
      };
      let key = self.rms(&key, Some("self_attn.k_norm"), "k_norm");
      let key = self.rotate(&key, d, r, "k_rotary");
      let value = if qwen {
        value
      } else {
        self.rms(&value, None, "v_norm")
      };
      self.swap_heads(&key, "new_key");
      self.swap_heads(&value, "new_value");
      let n = if self.repeat { 3 } else { 2 };
      (
        self.concat(&["key", "new_key", "new_key"][..n], 2, "keys"),
        self.concat(&["value", "new_value", "new_value"][..n], 2, "values"),
      )
    };
    let groups = (0..q).map(|i| (i / (q / k)) as i64).collect::<Vec<_>>();
    let indices = self.g.integers("groups", &groups);
    let keys = self.g.node(
      "Gather",
      &[&key, &indices],
      "grouped_keys",
      &[int("axis", 1)],
    );
    let values = self.g.node(
      "Gather",
      &[&value, &indices],
      "grouped_values",
      &[int("axis", 1)],
    );
    let transposed = self.g.node(
      "Transpose",
      &[&keys],
      "key_columns",
      &[ints("perm", &[0, 1, 3, 2])],
    );
    let mut scores = self
      .g
      .node("MatMul", &[&query, &transposed], "attention_scores", &[]);
    if qwen {
      scores = self.scale(&scores, (d as f32).sqrt().recip(), "scaled_scores");
    }
    let masked = self.g.node("Add", &[&scores, "mask"], "masked", &[]);
    let p = self
      .g
      .node("Softmax", &[&masked], "probabilities", &[int("axis", -1)]);
    let result = self.g.node("MatMul", &[&p, &values], "attended", &[]);
    let rows = self.swap_heads(&result, "attended_rows");
    let mut joined = self.g.reshape(&rows, "flat", &[1, m, q * d]);
    if let Some(gate) = gate {
      let sigmoid = self.g.node("Sigmoid", &[&gate], "q_sigmoid", &[]);
      joined = self.g.node("Mul", &[&joined, &sigmoid], "q_gated", &[]);
    }
    let mut mixer = self.linear(&joined, q * d, "self_attn.o_proj", "mixer");
    if !qwen {
      mixer = self.rms(&mixer, Some("post_attention_layernorm"), "mixer_norm");
    }
    let residual = self.residual("hidden", &mixer, "after_attention");
    let kv = (!shared && packed).then(|| {
      ["new_key", "new_value"].map(|name| {
        let rows = self.swap_heads(name, &format!("{name}_rows"));
        self
          .g
          .reshape(&rows, &format!("{name}_flat"), &[1, m, k * d])
      })
    });
    if let Some(channel_softmax) = router {
      let [key, value] = kv.ok_or("Routed attention must own its KV updates")?;
      let updates = self.concat(&[&key, &value], 2, "kv");
      let residual = self.g.reshape(&residual, "residual", &[m, h]);
      let scores = self.router_scores(&residual, channel_softmax);
      return self.finish(
        "routed_attention",
        vec![
          ("residual", residual, vec![m, h]),
          ("scores", scores, vec![m, EXPERTS]),
          ("kv", updates, vec![1, m, 2 * k * d]),
        ],
      );
    }
    let output = self.ffn(&residual, (self.c.ple() != 0).then_some("ple"), None)?;
    let mut ports = vec![("result", output, vec![1, m, h])];
    if let Some([key, value]) = kv {
      let combined = self.concat(&[&ports[0].1, &key, &value], 2, "packed");
      ports[0] = ("result", combined, vec![1, m, h + 2 * k * d]);
    } else if !shared {
      for name in ["new_key", "new_value"] {
        ports.push((name, name.into(), vec![1, k, m, d]));
      }
    }
    self.finish("dense_attention", ports)
  }
}
