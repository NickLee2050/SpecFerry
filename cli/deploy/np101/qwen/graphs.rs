//! Preserve the half-precision boundaries of the original single-step DeltaNet and FFN graphs.
use crate::deploy::onnx::{int, ints, Graph, F16, F32};
use specferry_inference::text::np101::{Components, Metadata, Mixer};
use specferry_inference::Result;
use std::collections::BTreeMap;

fn swish(g: &mut Graph, value: &str, prefix: &str) -> String {
  let sigmoid = g.node("Sigmoid", &[value], &format!("{prefix}_sigmoid"), &[]);
  g.node("Mul", &[value, &sigmoid], &format!("{prefix}_swish"), &[])
}

fn slice(g: &mut Graph, value: &str, name: &str, first: usize, end: usize) -> String {
  let first = g.integers(&format!("{name}_starts"), &[first as i64]);
  let end = g.integers(&format!("{name}_ends"), &[end as i64]);
  let axes = g.integers(&format!("{name}_axes"), &[1]);
  let steps = g.integers(&format!("{name}_steps"), &[1]);
  g.node("Slice", &[value, &first, &end, &axes, &steps], name, &[])
}

fn reduce(g: &mut Graph, value: &str, name: &str, axis: i64, mean: bool, keep: bool) -> String {
  let op = if mean { "ReduceMean" } else { "ReduceSum" };
  g.node(
    op,
    &[value],
    name,
    &[ints("axes", &[axis]), int("keepdims", keep as i64)],
  )
}

fn normalize(g: &mut Graph, value: &str, prefix: &str, epsilon: f32, mean: bool) -> String {
  let wide = g.cast(value, &format!("{prefix}_fp32"), F32);
  let squared = g.node("Mul", &[&wide, &wide], &format!("{prefix}_squares"), &[]);
  let variance = reduce(g, &squared, &format!("{prefix}_reduction"), -1, mean, true);
  let epsilon = g.scalar(&format!("{prefix}_epsilon"), F32, epsilon);
  let adjusted = g.node(
    "Add",
    &[&variance, &epsilon],
    &format!("{prefix}_regularized"),
    &[],
  );
  let root = g.node("Sqrt", &[&adjusted], &format!("{prefix}_root"), &[]);
  let normalized = g.node("Div", &[&wide, &root], &format!("{prefix}_normalized"), &[]);
  let half = g.cast(&normalized, &format!("{prefix}_fp16"), F16);
  g.cast(&half, &format!("{prefix}_rounded_fp32"), F32)
}

fn rms_norm(g: &mut Graph, x: &str, source: &str, name: &str, epsilon: f32) -> Result<String> {
  let tag = |key: &str| format!("{name}_norm_{key}");
  let wide = g.cast(x, &tag("fp32"), F32);
  let squared = g.node("Mul", &[&wide, &wide], &tag("squares"), &[]);
  let mean = reduce(g, &squared, &tag("variance"), -1, true, true);
  let eps = g.scalar(&tag("epsilon"), F32, epsilon);
  let adjusted = g.node("Add", &[&mean, &eps], &tag("regularized"), &[]);
  let root = g.node("Sqrt", &[&adjusted], &tag("root"), &[]);
  let inv = g.node("Reciprocal", &[&root], &tag("inverse"), &[]);
  let normalized = g.node("Mul", &[&wide, &inv], &tag("normalized"), &[]);
  let weight = g.weight(&tag("weight"), source, false)?;
  let scale = g.cast(&weight, &tag("scale_fp32"), F32);
  let one = g.scalar(&tag("one"), F32, 1.);
  let scale = g.node("Add", &[&scale, &one], &tag("shifted_scale"), &[]);
  let scaled = g.node("Mul", &[&normalized, &scale], &tag("scaled"), &[]);
  Ok(g.cast(&scaled, &format!("{name}_normalized"), F16))
}

fn input_norm(g: &mut Graph, x: &str, layer: usize, epsilon: f32) -> Result<String> {
  let name = format!("model.layers.{layer}.input_layernorm.weight");
  rms_norm(g, x, &name, "input", epsilon)
}

fn rotate(g: &mut Graph, x: &str, name: &str, d: usize, width: usize) -> String {
  let first = format!("{name}_x");
  let second = format!("{name}_y");
  let tail = format!("{name}_tail");
  let half = width as i64 / 2;
  g.branch(
    "Split",
    &[x],
    &[&first, &second, &tail],
    &format!("{name}_split"),
    &[
      int("axis", 2),
      ints("split", &[half, half, (d - width) as i64]),
    ],
  );
  let minus = g.scalar(&format!("{name}_minus"), F16, -1.);
  let negative = g.node("Mul", &[&second, &minus], &format!("{name}_neg"), &[]);
  let pair = g.node(
    "Concat",
    &[&first, &second],
    &format!("{name}_pair"),
    &[int("axis", 2)],
  );
  let turn = g.node(
    "Concat",
    &[&negative, &first],
    &format!("{name}_turn"),
    &[int("axis", 2)],
  );
  let cos = g.node("Mul", &[&pair, "cos"], &format!("{name}_cos"), &[]);
  let sin = g.node("Mul", &[&turn, "sin"], &format!("{name}_sin"), &[]);
  let rotated = g.node("Add", &[&cos, &sin], &format!("{name}_rotated"), &[]);
  g.node("Concat", &[&rotated, &tail], name, &[int("axis", 2)])
}

/// M16 consumes the same history capacity even when paired with M32 DeltaNet layers.
pub(super) fn attention(g: &mut Graph, layer: usize, c: &Components) -> Result<()> {
  use specferry_inference::text::np101::ATTENTION_ROWS as M;
  if c.mixer(layer)? != Mixer::Attention || c.capacity != 128 || c.head_dim <= c.rotary_dim {
    return Err("Expected a C128 Qwen attention layer with partial rotary embeddings".into());
  }
  let (d, q, k) = (c.head_dim, c.query_heads, c.kv_heads);
  let span = c.capacity + M;
  let prefix = format!("model.layers.{layer}.self_attn");
  let x = g.input("hidden", F16, &[M, c.hidden]);
  g.input("cos", F16, &[M, 1, c.rotary_dim]);
  g.input("sin", F16, &[M, 1, c.rotary_dim]);
  let past_key = g.input("past_key", F16, &[k, c.capacity, d]);
  let past_value = g.input("past_value", F16, &[k, c.capacity, d]);
  let mask = g.input("mask", F32, &[1, M, span]);
  let x = input_norm(g, &x, layer, c.epsilon)?;
  let packed = g.project(&x, "query", &format!("{prefix}.q_proj"), false)?;
  let key = g.project(&x, "key", &format!("{prefix}.k_proj"), false)?;
  let value = g.project(&x, "value", &format!("{prefix}.v_proj"), false)?;
  let packed = g.reshape(&packed, "q_and_gate", &[M * q, 2 * d]);
  let query = slice(g, &packed, "query_slice", 0, d);
  let query = g.reshape(&query, "query_heads", &[M, q, d]);
  let gate = slice(g, &packed, "gate_slice", d, 2 * d);
  let gate = g.reshape(&gate, "gate", &[M, q * d]);
  let key = g.reshape(&key, "key_heads", &[M, k, d]);
  let value = g.reshape(&value, "value_heads", &[M, k, d]);
  let query = rms_norm(
    g,
    &query,
    &format!("{prefix}.q_norm.weight"),
    "query",
    c.epsilon,
  )?;
  let key = rms_norm(
    g,
    &key,
    &format!("{prefix}.k_norm.weight"),
    "key",
    c.epsilon,
  )?;
  let query = rotate(g, &query, "query", d, c.rotary_dim);
  let key = rotate(g, &key, "key", d, c.rotary_dim);
  let order = ints("perm", &[1, 0, 2]);
  let query = g.node(
    "Transpose",
    &[&query],
    "head_queries",
    std::slice::from_ref(&order),
  );
  let key = g.node(
    "Transpose",
    &[&key],
    "fresh_key",
    std::slice::from_ref(&order),
  );
  let value = g.node(
    "Transpose",
    &[&value],
    "fresh_value",
    std::slice::from_ref(&order),
  );
  let key = g.node(
    "Concat",
    &[&past_key, &key],
    "key_window",
    &[int("axis", 1)],
  );
  let value = g.node(
    "Concat",
    &[&past_value, &value],
    "value_window",
    &[int("axis", 1)],
  );
  let key = g.node("Transpose", &[&key], "key_t", &[ints("perm", &[0, 2, 1])]);
  // Flatten all query heads sharing one KV head without materializing repeated histories.
  let grouped = g.reshape(&query, "grouped_queries", &[k, q / k * M, d]);
  let scores = g.node("MatMul", &[&grouped, &key], "scores", &[]);
  let scale = g.scalar("attention_scale", F16, (d as f32).sqrt().recip());
  let scores = g.node("Mul", &[&scores, &scale], "scaled_scores", &[]);
  let scores = g.reshape(&scores, "per_head_scores", &[q, M, span]);
  let wide = g.cast(&scores, "scores_fp32", F32);
  let masked = g.node("Add", &[&wide, &mask], "masked_scores_fp32", &[]);
  let probs = g.node(
    "Softmax",
    &[&masked],
    "probabilities_fp32",
    &[int("axis", 2)],
  );
  let probs = g.cast(&probs, "probabilities", F16);
  let probs = g.reshape(&probs, "grouped_probabilities", &[k, q / k * M, span]);
  let core = g.node("MatMul", &[&probs, &value], "core", &[]);
  let heads = g.reshape(&core, "context_heads", &[q, M, d]);
  let context = g.node("Transpose", &[&heads], "context", &[order]);
  let context = g.reshape(&context, "flat_context", &[M, q * d]);
  let activation = g.node("Sigmoid", &[&gate], "gate_sigmoid", &[]);
  let gated = g.node("Mul", &[&context, &activation], "gated", &[]);
  let y = g.project(&gated, "out_proj", &format!("{prefix}.o_proj"), false)?;
  g.output("fresh_key", F16, &[k, M, d]);
  g.output("fresh_value", F16, &[k, M, d]);
  g.output(&y, F16, &[M, c.hidden]);
  Ok(())
}

pub(super) fn delta(g: &mut Graph, layer: usize, c: &Components, meta: &Metadata) -> Result<()> {
  let rows = meta.batch_tokens;
  if c.mixer(layer)? != Mixer::Delta || !matches!(rows, 1 | 8 | 16 | 32) {
    return Err("Invalid DeltaNet layer or block width".into());
  }
  let product = match meta.outer_product.as_deref() {
    Some("matmul") => "MatMul",
    Some("multiply") => "Mul",
    _ => return Err("Invalid DeltaNet outer product".into()),
  };
  let joint = meta.joint_state_reads.ok_or("Missing state read policy")?;
  if rows > 1 && !(product == "Mul" && joint && meta.includes_input_norm) {
    return Err("Block DeltaNet requires fused normalization, multiply and joint reads".into());
  }
  let (heads, k, v) = (c.delta_heads, c.key_dim, c.value_dim);
  let channels = heads * (2 * k + v);
  let prefix = format!("model.layers.{layer}.linear_attn");
  let mut x = g.input("hidden", F16, &[rows, c.hidden]);
  if meta.includes_input_norm {
    x = input_norm(g, &x, layer, c.epsilon)?;
  }
  let state = g.input("past_recurrent", F32, &[heads, k, v]);
  let history = g.input("past_convolution", F16, &[channels, c.convolution_width]);
  let mut project = |part: &str| g.project(&x, part, &format!("{prefix}.{part}"), false);
  let packed = project("in_proj_qkv")?;
  let gate = project("in_proj_z")?;
  let a = project("in_proj_a")?;
  let b = project("in_proj_b")?;
  let start = g.model.node.len();
  let retained = slice(g, &history, "retained_history", 1, c.convolution_width);
  let column = g.reshape(&packed, "packed_column", &[channels, 1]);
  let history = g.node(
    "Concat",
    &[&retained, &column],
    "present_convolution",
    &[int("axis", 1)],
  );
  let kernel = g.weight(
    "convolution_kernel",
    &format!("{prefix}.conv1d.weight"),
    false,
  )?;
  let kernel = g.reshape(&kernel, "flat_kernel", &[channels, c.convolution_width]);
  let wide = g.cast(&history, "history_fp32", F32);
  let kernel = g.cast(&kernel, "kernel_fp32", F32);
  let products = g.node("Mul", &[&wide, &kernel], "convolution_products_fp32", &[]);
  let reduced = reduce(g, &products, "convolution_sum_fp32", 1, false, false);
  let conv = g.cast(&reduced, "convolution_fp16", F16);
  let activated = swish(g, &conv, "convolution");
  let convolved = g.reshape(&activated, "convolved", &[1, channels]);
  let mut take = |name: &str, offset: usize, width: usize| {
    let part = slice(
      g,
      &convolved,
      &format!("{name}_slice"),
      offset,
      offset + heads * width,
    );
    g.reshape(&part, name, &[heads, 1, width])
  };
  let query = take("query", 0, k);
  let key = take("key", heads * k, k);
  let value = take("value", 2 * heads * k, v);
  let query = normalize(g, &query, "query_norm", 1e-6, false);
  let key = normalize(g, &key, "key_norm", 1e-6, false);
  let scale = g.scalar("query_scale", F32, (k as f64).sqrt().recip() as f32);
  let query = g.node("Mul", &[&query, &scale], "scaled_query_fp32", &[]);
  let value = g.cast(&value, "value_fp32", F32);
  let bias = g.weight("dt_bias", &format!("{prefix}.dt_bias"), false)?;
  let bias = g.cast(&bias, "dt_bias_fp32", F32);
  let a_wide = g.cast(&a, "a_fp32", F32);
  let time = g.node("Add", &[&a_wide, &bias], "biased_time_fp32", &[]);
  let time = g.node("Softplus", &[&time], "time_fp32", &[]);
  let log = g.weight("A_log", &format!("{prefix}.A_log"), false)?;
  let rate = g.node("Exp", &[&log], "rate_fp32", &[]);
  let minus = g.scalar("negative_one", F32, -1.);
  let rate = g.node("Mul", &[&rate, &minus], "negative_rate_fp32", &[]);
  let time = g.node("Mul", &[&time, &rate], "scaled_time_fp32", &[]);
  let decay = g.node("Exp", &[&time], "decay_fp32", &[]);
  let decay = g.reshape(&decay, "decay_heads", &[heads, 1, 1]);
  let beta = g.node("Sigmoid", &[&b], "beta_fp16", &[]);
  let beta = g.cast(&beta, "beta_fp32", F32);
  let beta = g.reshape(&beta, "beta_heads", &[heads, 1, 1]);
  let decayed = g.node("Mul", &[&state, &decay], "decayed_state_fp32", &[]);
  if joint {
    let both = g.node(
      "Concat",
      &[&key, &query],
      "joint_queries_fp32",
      &[int("axis", 1)],
    );
    let result = g.node("MatMul", &[&both, &decayed], "joint_predictions_fp32", &[]);
    g.branch(
      "Split",
      &[&result],
      &["prediction_fp32", "prior_core_fp32"],
      "separate_predictions_fp32",
      &[int("axis", 1), ints("split", &[1, 1])],
    );
  } else {
    g.node("MatMul", &[&key, &decayed], "prediction_fp32", &[]);
  }
  let error = g.node("Sub", &[&value, "prediction_fp32"], "error_fp32", &[]);
  let correction = g.node("Mul", &[&error, &beta], "correction_fp32", &[]);
  let transposed = g.node(
    "Transpose",
    &[&key],
    "transposed_key",
    &[ints("perm", &[0, 2, 1])],
  );
  let update = g.node(product, &[&transposed, &correction], "update_fp32", &[]);
  let next = g.node("Add", &[&decayed, &update], "present_recurrent", &[]);
  let core = if joint {
    // q(S + k^T d) = qS + (q k^T)d. This changes rounding, so it is an explicit option.
    let products = g.node("Mul", &[&query, &key], "query_key_products_fp32", &[]);
    let dot = reduce(g, &products, "query_key_dot_fp32", 2, false, true);
    let contribution = g.node("Mul", &[&dot, &correction], "core_correction_fp32", &[]);
    g.node("Add", &["prior_core_fp32", &contribution], "core_fp32", &[])
  } else {
    g.node("MatMul", &[&query, &next], "core_fp32", &[])
  };
  let core = g.reshape(&core, "flat_core", &[heads, v]);
  let normalized = normalize(g, &core, "output_norm", c.epsilon, true);
  let scale = g.weight(
    "output_norm_weight",
    &format!("{prefix}.norm.weight"),
    false,
  )?;
  let scaled = g.node("Mul", &[&normalized, &scale], "scaled_core_fp32", &[]);
  let gate_heads = g.reshape(&gate, "gate_heads", &[heads, v]);
  let gate_wide = g.cast(&gate_heads, "gate_fp32", F32);
  let activated = swish(g, &gate_wide, "gate");
  let gated = g.node("Mul", &[&scaled, &activated], "gated_fp32", &[]);
  let half = g.cast(&gated, "gated_fp16", F16);
  let mut flat = g.reshape(&half, "flat_gated", &[1, heads * v]);
  if rows > 1 {
    flat = unroll(g, start, [packed, gate, a, b], rows)?;
  }
  let output = g.project(&flat, "out_proj", &format!("{prefix}.out_proj"), false)?;
  g.output(&output, F16, &[rows, c.hidden]);
  g.output(&next, F32, &[heads, k, v]);
  g.output(&history, F16, &[channels, c.convolution_width]);
  Ok(())
}

// Share projection weights and all constants; only the recurrent core is repeated per row.
fn unroll(g: &mut Graph, start: usize, projections: [String; 4], rows: usize) -> Result<String> {
  let body = g.model.node.split_off(start);
  let shared: BTreeMap<_, _> = g
    .model
    .initializer
    .iter()
    .map(|x| (x.name.clone(), x.name.clone()))
    .collect();
  let mut recurrent = "past_recurrent".to_owned();
  let mut convolution = "past_convolution".to_owned();
  let mut gated = Vec::new();
  for step in 0..rows {
    let prefix = format!("step{step:02}.");
    let mut names = shared.clone();
    names.insert("past_recurrent".into(), recurrent);
    names.insert("past_convolution".into(), convolution);
    let mut control =
      |suffix: &str, v: usize| g.integers(&format!("block_slice_{step}_{suffix}"), &[v as i64]);
    let first = control("start", step);
    let end = control("end", step + 1);
    let axis = control("axis", 0);
    let stride = control("step", 1);
    for name in &projections {
      let slice = g.node(
        "Slice",
        &[name, &first, &end, &axis, &stride],
        &format!("{prefix}{name}"),
        &[],
      );
      names.insert(name.clone(), slice);
    }
    for original in &body {
      let mut node = original.clone();
      node.name.insert_str(0, &prefix);
      for input in &mut node.input {
        *input = names
          .get(input)
          .ok_or("Unbound DeltaNet state input")?
          .clone();
      }
      for key in &mut node.output {
        let last =
          step + 1 == rows && matches!(key.as_str(), "present_recurrent" | "present_convolution");
        let new = if last {
          key.clone()
        } else {
          format!("{prefix}{key}")
        };
        names.insert(key.clone(), new.clone());
        *key = new;
      }
      g.model.node.push(node);
    }
    recurrent = names
      .remove("present_recurrent")
      .ok_or("Missing DeltaNet recurrence")?;
    convolution = names
      .remove("present_convolution")
      .ok_or("Missing convolution history")?;
    gated.push(names.remove("flat_gated").ok_or("Missing gated output")?);
  }
  let inputs: Vec<_> = gated.iter().map(String::as_str).collect();
  Ok(g.node("Concat", &inputs, "block_gated", &[int("axis", 0)]))
}

pub(super) fn ffn(g: &mut Graph, layer: usize, c: &Components, rows: usize) -> Result<()> {
  c.mixer(layer)?;
  if !matches!(rows, 1 | 4 | 8 | 16 | 32) {
    return Err("Unsupported FFN width".into());
  }
  let prefix = format!("model.layers.{layer}");
  let residual = g.input("residual", F16, &[rows, c.hidden]);
  let mixer = g.input("mixer", F16, &[rows, c.hidden]);
  let summed = g.node("Add", &[&residual, &mixer], "residual_sum", &[]);
  let wide = g.cast(&summed, "residual_fp32", F32);
  let squares = g.node("Mul", &[&wide, &wide], "squares_fp32", &[]);
  let variance = reduce(g, &squares, "variance_fp32", -1, true, true);
  let epsilon = g.scalar("epsilon", F32, c.epsilon);
  let adjusted = g.node("Add", &[&variance, &epsilon], "regularized_fp32", &[]);
  let root = g.node("Sqrt", &[&adjusted], "root_fp32", &[]);
  let normalized = g.node("Div", &[&wide, &root], "normalized_fp32", &[]);
  let scale = g.weight(
    "norm_weight",
    &format!("{prefix}.post_attention_layernorm.weight"),
    true,
  )?;
  let one = g.scalar("one", F32, 1.);
  let scale = g.node("Add", &[&scale, &one], "scale_fp32", &[]);
  let scaled = g.node("Mul", &[&normalized, &scale], "scaled_fp32", &[]);
  let normalized = g.cast(&scaled, "normalized", F16);
  let gate = g.project(
    &normalized,
    "gate",
    &format!("{prefix}.mlp.gate_proj"),
    false,
  )?;
  let up = g.project(&normalized, "up", &format!("{prefix}.mlp.up_proj"), false)?;
  let activated = swish(g, &gate, "gate_activation");
  let product = g.node("Mul", &[&activated, &up], "gated", &[]);
  let projected = g.project(&product, "down", &format!("{prefix}.mlp.down_proj"), false)?;
  let y = g.node("Add", &[&summed, &projected], "output", &[]);
  g.output(&y, F16, &[rows, c.hidden]);
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;
  use serde_json::json;

  #[test]
  fn delta_unroll_links_both_states_and_shares_projections() -> Result<()> {
    let c = Components::parse(
      "specferry-qwen-components 1\n4 6 2 1 2 128 2 10000 0.000001 2 3 2 4\ndelta",
    )?;
    let dir = tempfile::tempdir()?;
    let mut bytes = 0;
    let mut tensors = vec![];
    for (part, dtype, shape) in [
      ("input_layernorm.weight", "F16", vec![4]),
      ("linear_attn.in_proj_qkv.weight", "F16", vec![16, 4]),
      ("linear_attn.in_proj_z.weight", "F16", vec![4, 4]),
      ("linear_attn.in_proj_a.weight", "F16", vec![2, 4]),
      ("linear_attn.in_proj_b.weight", "F16", vec![2, 4]),
      ("linear_attn.conv1d.weight", "F16", vec![16, 1, 4]),
      ("linear_attn.dt_bias", "F16", vec![2]),
      ("linear_attn.A_log", "F32", vec![2]),
      ("linear_attn.norm.weight", "F32", vec![2]),
      ("linear_attn.out_proj.weight", "F16", vec![4, 4]),
      ("post_attention_layernorm.weight", "F16", vec![4]),
      ("mlp.gate_proj.weight", "F16", vec![6, 4]),
      ("mlp.up_proj.weight", "F16", vec![6, 4]),
      ("mlp.down_proj.weight", "F16", vec![4, 6]),
    ] {
      let size = shape.iter().product::<usize>() * if dtype == "F16" { 2 } else { 4 };
      tensors.push(
        json!({"name":format!("model.layers.0.{part}"),"dtype":dtype,"shape":shape,
        "offset":bytes,"bytes":size}),
      );
      bytes += size;
    }
    std::fs::write(dir.path().join("weights.bin"), vec![0; bytes])?;
    let manifest = json!({"tensors":tensors});
    let mut g = Graph::new(dir.path(), &manifest)?;
    ffn(&mut g, 0, &c, 16)?;
    assert_eq!(g.sources.len(), 4);
    g.finish("FFN")?;
    for rows in [1, 8] {
      let mut g = Graph::new(dir.path(), &manifest)?;
      let meta = Metadata {
        implementation: Default::default(),
        batch_tokens: rows,
        includes_input_norm: rows > 1,
        outer_product: Some(if rows > 1 { "multiply" } else { "matmul" }.into()),
        joint_state_reads: Some(rows > 1),
      };
      delta(&mut g, 0, &c, &meta)?;
      assert_eq!(g.sources.len(), if rows > 1 { 10 } else { 9 });
      let model = g.finish("DeltaNet")?;
      let graph = &model.graph;
      assert_eq!(graph.node.iter().filter(|n| n.op_type == "Gemm").count(), 5);
      if rows > 1 {
        for (op, source) in [
          ("decayed_state_fp32", "present_recurrent"),
          ("retained_history", "present_convolution"),
        ] {
          let n = graph
            .node
            .iter()
            .find(|n| n.name == format!("step07.{op}"))
            .unwrap();
          assert_eq!(n.input[0], format!("step06.{source}"));
        }
      }
    }
    Ok(())
  }
}
