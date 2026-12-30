//! RK1828 static chunked DeltaNet. The public state remains FP32 and token-major
//! input rows are regrouped by head only inside the graph.
use super::*;

#[derive(Deserialize, Clone, Copy)]
pub(super) struct Geometry {
  key_heads: u16,
  value_heads: u16,
  key_dim: u16,
  value_dim: u16,
}

struct Chunk<'a> {
  g: &'a mut Graph,
  width: usize,
  shape: Geometry,
}

#[test]
fn reject_invalid_delta_width_and_non_integral_head_groups() {
  let shape = Geometry {
    key_heads: 16,
    value_heads: 16,
    key_dim: 128,
    value_dim: 128,
  };
  let invalid = Geometry {
    key_heads: 3,
    value_heads: 8,
    ..shape
  };
  for (width, shape) in [(17, shape), (8, invalid)] {
    let mut graph = Graph::default();
    let error = graph.chunk(width, shape, false).unwrap_err();
    assert!(error.to_string().contains("invalid DeltaNet"));
    assert!(graph.inputs.is_empty() && graph.outputs.is_empty() && graph.nodes.is_empty());
  }
}

impl Graph {
  pub(super) fn chunk(&mut self, width: usize, shape: Geometry, projected: bool) -> Result<()> {
    let Geometry {
      key_heads: k,
      value_heads: h,
      key_dim: d,
      value_dim: v,
    } = shape;
    if !matches!(width, 8 | 16 | 32 | 64) || k == 0 || h == 0 || h % k != 0 || d == 0 || v == 0 {
      return Err("invalid DeltaNet shape or chunk width".into());
    }
    let mut graph = Chunk {
      g: self,
      width,
      shape,
    };
    if projected {
      if (k, h, d, v) != (16, 32, 128, 128) {
        return Err("expected Qwen4 projection geometry".into());
      }
      graph.projected()
    } else {
      graph.isolated()
    }
    Ok(())
  }
}

impl Chunk<'_> {
  fn constant(&mut self, dtype: &str, value: impl Serialize) -> String {
    let name = format!("c{}", self.g.constants.len());
    self.g.constant(&name, dtype, value);
    name
  }
  fn weight(&mut self, key: &str) -> String {
    let name = format!("c{}", self.g.constants.len());
    self.g.weight(&name, key, false);
    name
  }
  fn node(&mut self, op: &str, inputs: &[&str], attrs: Value) -> String {
    let name = format!("n{}", self.g.nodes.len());
    self.g.node(op, inputs, &name, attrs);
    name
  }
  fn binary(&mut self, op: &str, x: &str, y: &str) -> String {
    self.node(op, &[x, y], json!({}))
  }
  fn reshape(&mut self, x: &str, shape: impl Serialize) -> String {
    let dims = self.constant("i8", shape);
    self.binary("Reshape", x, &dims)
  }
  fn out(&mut self, x: &str, name: &str, shape: &[usize]) {
    self.g.output(name, FLOAT, shape);
    let dims = self.constant("i8", shape);
    self.g.op("Reshape", &[x, &dims], name);
  }
  fn heads(&mut self, x: &str, count: u16) -> String {
    let grouped = self.reshape(x, [self.width as i64, count.into(), -1]);
    self.node("Transpose", &[&grouped], json!({"perm":[1,0,2]}))
  }
  fn mul(&mut self, a: &str, b: &str) -> String {
    self.binary("Mul", a, b)
  }
  fn matmul(&mut self, a: &str, b: &str) -> String {
    self.binary("MatMul", a, b)
  }
  fn add(&mut self, a: &str, b: &str) -> String {
    self.binary("Add", a, b)
  }
  fn mask(&mut self, f: impl Fn(usize, usize) -> f32) -> String {
    let w = self.width;
    let rows: Vec<Vec<_>> = (0..w).map(|i| (0..w).map(|j| f(i, j)).collect()).collect();
    self.constant("f4", [rows])
  }
  fn column(&mut self, index: usize) -> String {
    self.constant(
      "f4",
      [(0..self.width)
        .map(|i| [u8::from(i == index)])
        .collect::<Vec<_>>()],
    )
  }
  fn eye(&mut self) -> String {
    self.mask(|i, j| u8::from(i == j) as f32)
  }
  fn transport(&mut self, decay: &str) -> String {
    // Powers of the strict shift avoid dividing by a tiny cumulative decay.
    let shift = self.mask(|i, j| u8::from(i == j + 1) as f32);
    let mut step = self.mul(decay, &shift);
    let eye = self.eye();
    let mut result = self.add(&step, &eye);
    for _ in 1..self.width.ilog2() {
      step = self.matmul(&step, &step);
      let offset = self.matmul(&step, &result);
      result = self.add(&result, &offset);
    }
    result
  }
  fn solve(&mut self, lower: &str, rhs: &str) -> String {
    let link = |g: &mut Self, size| {
      let mask = g.mask(|i, j| u8::from(i / size % 2 == 1 && i / size == j / size + 1) as f32);
      g.mul(lower, &mask)
    };
    let first = link(self, 1usize);
    let eye = self.eye();
    let mut inverse = self.add(&first, &eye);
    for level in 1..self.width.ilog2() {
      let coupling = link(self, 1usize << level);
      let left = self.matmul(&inverse, &coupling);
      let joined = self.matmul(&left, &inverse);
      inverse = self.add(&inverse, &joined);
    }
    self.matmul(&inverse, rhs)
  }
  fn recurrent(&mut self, [beta, decay, key, query, value, state]: [&str; 6]) -> (String, String) {
    let Geometry {
      key_heads: k,
      value_heads: h,
      key_dim: d,
      value_dim: v,
    } = self.shape;
    let beta = self.heads(beta, h);
    let decay = self.heads(decay, h);
    let mut key = self.heads(key, k);
    let mut query = self.heads(query, k);
    let value = self.heads(value, h);
    if k != h {
      let groups = self.constant("i8", (0..h).map(|i| i / (h / k)).collect::<Vec<_>>());
      key = self.node("Gather", &[&key, &groups], json!({"axis":0}));
      query = self.node("Gather", &[&query, &groups], json!({"axis":0}));
    }
    let state = self.reshape(state, [h, d, v]);
    let transport = self.transport(&decay);
    let first = self.column(0);
    let start = self.mul(&decay, &first);
    let prefix = self.matmul(&transport, &start);
    let end = self.column(self.width - 1);
    let last = self.mul(&transport, &end);
    let last = self.node("ReduceSum", &[&last], json!({"axes":[1],"keepdims":1}));
    let kt = self.node("Transpose", &[&key], json!({"perm":[0,2,1]}));
    let gram = self.matmul(&key, &kt);
    let gram = self.mul(&beta, &gram);
    let mask = self.mask(|i, j| -(u8::from(i > j) as f32));
    let masked = self.mul(&transport, &mask);
    let lower = self.mul(&gram, &masked);
    let prior = self.matmul(&key, &state);
    let predicted = self.mul(&prefix, &prior);
    let residual = self.binary("Sub", &value, &predicted);
    let rhs = self.mul(&beta, &residual);
    let update = self.solve(&lower, &rhs);
    let old = self.matmul(&query, &state);
    let old = self.mul(&prefix, &old);
    let dot = self.matmul(&query, &kt);
    let scores = self.mul(&dot, &transport);
    let correction = self.matmul(&scores, &update);
    let result = self.add(&old, &correction);
    let first = self.column(0);
    let start = self.mul(&decay, &first);
    let scale = self.matmul(&last, &start);
    let previous = self.mul(&scale, &state);
    let carried = self.mul(&kt, &last);
    let delta = self.matmul(&carried, &update);
    let next = self.add(&previous, &delta);
    let rows = self.node("Transpose", &[&result], json!({"perm":[1,0,2]}));
    (rows, next)
  }
  fn isolated(&mut self) {
    let Geometry {
      key_heads: k,
      value_heads: h,
      key_dim: d,
      value_dim: v,
    } = self.shape;
    let (k, h, d, v) = (k as usize, h as usize, d as usize, v as usize);
    let key = if (k, h, d, v) == (16, 16, 128, 128) {
      "L0_key_norm_rounded_fp32"
    } else {
      "L0_key_norm_fp32"
    };
    let rows = h * self.width;
    self.g.input("L0_beta_heads", FLOAT, &[rows, 1, 1]);
    self.g.input("L0_decay_heads", FLOAT, &[rows, 1, 1]);
    self.g.input(key, FLOAT, &[k * self.width, 1, d]);
    self
      .g
      .input("L0_scaled_query_fp32", FLOAT, &[k * self.width, 1, d]);
    self.g.input("L0_value_fp32", FLOAT, &[rows, 1, v]);
    self.g.input("L0_past_recurrent", FLOAT, &[h * d, v]);
    let (result, state) = self.recurrent([
      "L0_beta_heads",
      "L0_decay_heads",
      key,
      "L0_scaled_query_fp32",
      "L0_value_fp32",
      "L0_past_recurrent",
    ]);
    self.out(&result, "L0_core_fp32", &[rows, 1, v]);
    self.out(&state, "L0_present_recurrent", &[h * d, v]);
  }
  fn slice(&mut self, x: &str, lo: usize, hi: usize, axis: usize) -> String {
    let [a, b, c] = [lo, hi, axis].map(|v| self.constant("i8", [v]));
    self.node("Slice", &[x, &a, &b, &c], json!({}))
  }
  fn norm(&mut self, x: &str, scale: f64) -> String {
    let x = self.reshape(x, [-1, i32::from(self.shape.key_dim)]);
    let squares = self.mul(&x, &x);
    let sum = self.node("ReduceSum", &[&squares], json!({"axes":[1],"keepdims":1}));
    let eps = self.constant("f4", 1e-6);
    let regular = self.add(&sum, &eps);
    let len = self.node("Sqrt", &[&regular], json!({}));
    let numerator = self.constant("f4", scale);
    let inv = self.binary("Div", &numerator, &len);
    self.mul(&x, &inv)
  }
  fn projected(&mut self) {
    let h = self.shape.value_heads as usize;
    let d = self.shape.key_dim as usize;
    let v = self.shape.value_dim as usize;
    let keys = d * self.shape.key_heads as usize;
    let values = v * h;
    let channels = 2 * keys + values;
    let taps = 4;
    let end = channels + values;
    self
      .g
      .input("projection", FLOAT, &[self.width, end + 2 * h]);
    self.g.input("past_convolution", FLOAT, &[channels, taps]);
    self.g.input("past_recurrent", FLOAT, &[h * d, v]);
    let data = self.slice("projection", 0, channels, 1);
    let gate = self.slice("projection", channels, end, 1);
    let a = self.slice("projection", end, end + h, 1);
    let b = self.slice("projection", end + h, end + 2 * h, 1);
    let history = self.node("Transpose", &["past_convolution"], json!({"perm":[1,0]}));
    let sequence = self.node("Concat", &[&history, &data], json!({"axis":0}));
    let mut terms = None::<String>;
    for tap in 0..taps {
      let rows = self.slice(&sequence, tap + 1, tap + 1 + self.width, 0);
      let weight = self.weight(&format!("tap{tap}"));
      let term = self.mul(&rows, &weight);
      terms = Some(match terms {
        Some(prev) => self.add(&prev, &term),
        None => term,
      });
    }
    let next = self.slice(&sequence, self.width, self.width + taps, 0);
    let filtered = terms.unwrap();
    let sigmoid = self.node("Sigmoid", &[&filtered], json!({}));
    let filtered = self.mul(&filtered, &sigmoid);
    let q = self.slice(&filtered, 0, keys, 1);
    let k = self.slice(&filtered, keys, 2 * keys, 1);
    let value = self.slice(&filtered, 2 * keys, channels, 1);
    let query = self.norm(&q, (d as f64).sqrt().recip());
    let key = self.norm(&k, 1.0);
    let beta = self.node("Sigmoid", &[&b], json!({}));
    let bias = self.weight("bias");
    let x = self.add(&a, &bias);
    let duration = self.node("Softplus", &[&x], json!({}));
    let log = self.weight("log_a");
    let rate = self.node("Exp", &[&log], json!({}));
    let rate = self.node("Neg", &[&rate], json!({}));
    let exp = self.mul(&rate, &duration);
    let decay = self.node("Exp", &[&exp], json!({}));
    let (result, state) = self.recurrent([&beta, &decay, &key, &query, &value, "past_recurrent"]);
    let rows = self.reshape(&result, [-1, v as i32]);
    let sq = self.mul(&rows, &rows);
    let mean = self.node("ReduceMean", &[&sq], json!({"axes":[1],"keepdims":1}));
    let eps = self.constant("f4", 1e-6);
    let sum = self.add(&mean, &eps);
    let root = self.node("Sqrt", &[&sum], json!({}));
    let inv = self.node("Reciprocal", &[&root], json!({}));
    let norm = self.mul(&rows, &inv);
    let weight = self.weight("norm");
    let norm = self.mul(&norm, &weight);
    self.g.output("delta", FLOAT, &[self.width, values]);
    let projected = self.reshape(&norm, [self.width, values]);
    let act = self.node("Sigmoid", &[&gate], json!({}));
    self.g.op("Mul", &[&projected, &act], "delta");
    self
      .g
      .output("present_convolution", FLOAT, &[channels, taps]);
    self.g.node(
      "Transpose",
      &[&next],
      "present_convolution",
      json!({"perm":[1,0]}),
    );
    self.out(&state, "present_recurrent", &[h * d, v]);
  }
}
