//! Fixed-shape OPT graphs. Public SDK ports are the reverse of ONNX axes.
use crate::deploy::onnx::*;
use onnx_protobuf::ModelProto;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use specferry_inference::{
  artifacts::{Dtype, Port},
  opt_plan::{expected_ports, source_weights, KvUpdate, Metadata},
  Result,
};
use std::path::Path;

#[cfg(test)]
#[path = "cache_tests.rs"]
mod cache_tests;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct GraphSpec {
  pub role: String,
  pub layer: Option<usize>,
  pub capacity: usize,
  pub cache: Dtype,
  pub update: KvUpdate,
}

fn dtype(port: &Port, input: bool) -> i32 {
  match port.dtype {
    Dtype::F16 => F16,
    Dtype::F32 => F32,
    Dtype::I32 if input && port.name != "block_index" => I64,
    Dtype::I32 => I32,
  }
}

fn axes(port: &Port) -> Vec<usize> {
  port.shape.iter().rev().copied().collect()
}

fn norm(g: &mut Graph, x: &str, name: &str, source: &str, standalone: bool) -> Result<String> {
  let key = |part: &str| format!("{name}_{part}");
  let wide = g.cast(x, &key("fp32"), F32);
  let reduction = [ints("axes", &[1]), int("keepdims", 1)];
  let mean = g.node("ReduceMean", &[&wide], &key("mean"), &reduction);
  let centered = g.node("Sub", &[&wide, &mean], &key("centered"), &[]);
  let square = g.node("Mul", &[&centered, &centered], &key("squares"), &[]);
  let variance = g.node("ReduceMean", &[&square], &key("variance"), &reduction);
  let epsilon = g.scalar(&key("epsilon"), F32, 1e-5);
  let regular = g.node("Add", &[&variance, &epsilon], &key("regularized"), &[]);
  let root = g.node("Sqrt", &[&regular], &key("sqrt"), &[]);
  let normalized = if standalone {
    let inverse = g.node("Reciprocal", &[&root], &key("inverse"), &[]);
    g.node("Mul", &[&centered, &inverse], &key("normalized"), &[])
  } else {
    g.node("Div", &[&centered, &root], &key("normalized"), &[])
  };
  let parameter = |g: &mut Graph, part: &str| -> Result<String> {
    let value = g.weight(&key(part), &format!("{source}.{part}"), !standalone)?;
    Ok(if standalone {
      g.cast(&value, &key(&format!("{part}_fp32")), F32)
    } else {
      value
    })
  };
  let scale = parameter(g, "weight")?;
  let bias = parameter(g, "bias")?;
  let scaled = g.node("Mul", &[&normalized, &scale], &key("scaled"), &[]);
  let shifted = g.node("Add", &[&scaled, &bias], &key("affine"), &[]);
  Ok(g.cast(&shifted, &key("output"), F16))
}

fn ffn(g: &mut Graph, x: &str, p: &str, source: &str, role: &str) -> Result<String> {
  let standalone = role == "ffn-finish";
  let project = |g: &mut Graph, x: &str, name: &str| {
    let prefix = if standalone {
      format!("{name}_0")
    } else {
      format!("{p}{name}")
    };
    g.project(x, &prefix, &format!("{source}{name}"), true)
  };
  let first = project(g, x, "fc1")?;
  let activation = g.node("Relu", &[&first], &format!("{p}activation"), &[]);
  let second = project(g, &activation, "fc2")?;
  let result = if role == "prefill-ffn" {
    // Its resident consumer performs the residual and final normalization.
    second
  } else {
    let residual = if standalone {
      "residual0".into()
    } else {
      format!("{p}ffn_residual")
    };
    let y = g.node("Add", &[x, &second], &residual, &[]);
    let name = if standalone {
      "norm0".into()
    } else {
      format!("{p}final_layer_norm")
    };
    norm(
      g,
      &y,
      &name,
      &format!("{source}final_layer_norm"),
      standalone,
    )?
  };
  Ok(g.node("Identity", &[&result], &format!("{p}hidden_out"), &[]))
}

fn query(g: &mut Graph, x: &str, p: &str, source: &str) -> Result<String> {
  let q = g.project(
    x,
    &format!("{p}self_attn.q_proj"),
    &format!("{source}self_attn.q_proj"),
    true,
  )?;
  let scale = g.scalar(&format!("{p}query_scale"), F16, 0.125);
  Ok(g.node("Mul", &[&q, &scale], &format!("{p}scaled_query"), &[]))
}

fn input_projection(g: &mut Graph, table: &str) -> Result<String> {
  let embedding = g.node("GatherND", &[table, "token"], "token_embedding", &[]);
  let x = g.project(&embedding, "input_projection", "decoder.project_in", false)?;
  let offset = g.integers("position_offset", &[2]);
  let position = g.node("Add", &["position", &offset], "learned_position_index", &[]);
  let key = "decoder.embed_positions.weight";
  let positions = g.weight(key, key, false)?;
  let pos = g.node(
    "GatherND",
    &[&positions, &position],
    "learned_position",
    &[],
  );
  Ok(g.node("Add", &[&x, &pos], "embedded_hidden", &[]))
}

fn head(g: &mut Graph, hidden: &str, table: &str, select: bool) -> Result<()> {
  let projected = g.project(hidden, "projected_hidden", "decoder.project_out", false)?;
  g.node(
    "Gemm",
    &[&projected, table],
    "logits",
    &[int("transB", 1), float("alpha", 1.0), float("beta", 0.)],
  );
  if select {
    let scores = g.cast("logits", "selection_scores", F32);
    let id = g.node(
      "ArgMax",
      &[&scores],
      "selected_int64",
      &[int("axis", 1), int("keepdims", 0)],
    );
    g.cast(&id, "selected", I32);
  }
  Ok(())
}

impl GraphSpec {
  pub fn name(&self) -> String {
    match self.layer {
      Some(i) => format!("{}-{i:02}", self.role),
      None => self.role.clone(),
    }
  }

  pub fn metadata(&self) -> Metadata {
    if matches!(self.role.as_str(), "fullgraph" | "decoder") {
      Metadata {
        cache_dtype: Some(self.cache),
        kv_update: Some(self.update),
      }
    } else {
      Metadata::default()
    }
  }

  pub fn ports(&self) -> Result<(Vec<Port>, Vec<Port>)> {
    let current = self.metadata().kv_update == Some(KvUpdate::NarrowSelect);
    expected_ports(&self.role, self.capacity, self.cache, current)
  }

  fn block(&self) -> usize {
    if self.role.starts_with("prefill-") {
      16
    } else {
      1
    }
  }

  fn selection(&self, g: &mut Graph) {
    let cap = self.capacity;
    if self.block() == 16 {
      let slots = (0..(cap / 16) as i32).flat_map(i32::to_le_bytes).collect();
      g.constant("blocks", I32, &[cap / 16], slots);
      let block = g.node("Equal", &["block_index", "blocks"], "matched_block", &[]);
      g.reshape(&block, "selection", &[1, cap / 16, 1, 1]);
    } else if self.update != KvUpdate::Scatter {
      // The pinned converter accepts Slice for the fixed position column.
      let start = g.integers("selection_start", &[1]);
      let end = g.integers("selection_end", &[2]);
      let axis = g.integers("selection_axis", &[1]);
      let position = g.node(
        "Slice",
        &["kv_indices", &start, &end, &axis],
        "positions",
        &[],
      );
      let slots = (0..cap as i64).flat_map(i64::to_le_bytes).collect();
      g.constant("slots", I64, &[1, cap], slots);
      let mask = g.node("Equal", &[&position, "slots"], "selected_slots", &[]);
      g.reshape(&mask, "selection", &[16, cap, 1]);
    }
  }

  fn heads(&self, g: &mut Graph, x: &str, name: &str) -> String {
    if self.block() == 1 {
      return g.reshape(x, name, &[16, 1, 64]);
    }
    let rows = g.reshape(x, &format!("{name}_rows"), &[16, 16, 64]);
    g.node("Transpose", &[&rows], name, &[ints("perm", &[1, 0, 2])])
  }

  fn update_cache(&self, g: &mut Graph, p: &str, part: &str, x: &str) -> String {
    let name = |prefix: &str| format!("{p}{prefix}_{part}");
    let old = name("past");
    let state = name("present");
    let narrow = name("attention");
    let column = self.heads(g, x, &name("column"));
    if self.block() == 16 {
      let blocks = self.capacity / 16;
      let old = g.reshape(&old, &name("past_blocks"), &[16, blocks, 16, 64]);
      let update = g.reshape(&column, &name("block"), &[16, 1, 16, 64]);
      let update = if self.cache == Dtype::F32 {
        g.cast(&update, &name("wide_block"), F32)
      } else {
        update
      };
      let next = g.node("Where", &["selection", &update, &old], &name("blocks"), &[]);
      g.reshape(&next, &state, &[16, self.capacity, 64]);
      if self.cache == Dtype::F16 {
        return state;
      }
    } else {
      let row = g.reshape(&column, &name("update"), &[16, 64]);
      let axes = [ints("axes", &[1])];
      if self.update == KvUpdate::NarrowSelect {
        // Return just slot zero. The mapped runtime writes to the requested
        // position and leaves every untouched canonical cache byte intact.
        let half = g.node("Unsqueeze", &[&row], &name("new_half"), &axes);
        let (past, current) = if self.cache == Dtype::F32 {
          let wide = g.cast(&row, &name("wide"), F32);
          (
            g.cast(&old, &name("past_half"), F16),
            g.node("Unsqueeze", &[&wide], &name("new_wide"), &axes),
          )
        } else {
          (old, half.clone())
        };
        g.node("Identity", &[&current], &name("current"), &[]);
        return g.node("Where", &["selection", &half, &past], &narrow, &[]);
      }
      let wide = g.cast(&row, &name("wide"), F32);
      if self.update == KvUpdate::Scatter {
        g.node("ScatterND", &[&old, "kv_indices", &wide], &state, &[]);
      } else {
        let expanded = g.node("Unsqueeze", &[&wide], &name("new_wide"), &axes);
        g.node("Where", &["selection", &expanded, &old], &state, &[]);
      }
    }
    g.cast(&state, &narrow, F16)
  }

  fn decoder(&self, g: &mut Graph, layer: usize, p: &str, x: &str) -> Result<String> {
    let source = format!("decoder.layers.{layer}.");
    let cap = self.capacity;
    let m = self.block();
    let q = query(g, x, p, &source)?;
    let q = self.heads(g, &q, &format!("{p}query"));
    let update = |g: &mut Graph, part: &str, proj: &str| -> Result<String> {
      let y = g.project(
        x,
        &format!("{p}self_attn.{proj}"),
        &format!("{source}self_attn.{proj}"),
        true,
      )?;
      Ok(self.update_cache(g, p, part, &y))
    };
    let k = update(g, "key", "k_proj")?;
    let v = update(g, "value", "v_proj")?;
    let key = g.node(
      "Transpose",
      &[&k],
      &format!("{p}transposed_key"),
      &[ints("perm", &[0, 2, 1])],
    );
    let scores = g.node("MatMul", &[&q, &key], &format!("{p}scores"), &[]);
    let scores = if m == 1 {
      g.reshape(&scores, &format!("{p}flat_scores"), &[16, cap])
    } else {
      scores
    };
    let wide = g.cast(&scores, &format!("{p}scores_fp32"), F32);
    let masked = g.node(
      "Add",
      &[&wide, "attention_mask"],
      &format!("{p}masked_scores"),
      &[],
    );
    let rows = if m == 1 {
      masked
    } else {
      g.reshape(&masked, &format!("{p}masked_rows"), &[16 * m, cap])
    };
    let prob = g.node(
      "Softmax",
      &[&rows],
      &format!("{p}probability_fp32"),
      &[int("axis", 1)],
    );
    let half = g.cast(&prob, &format!("{p}probability_fp16"), F16);
    let prob = g.reshape(&half, &format!("{p}probability"), &[16, m, cap]);
    let heads = g.node("MatMul", &[&prob, &v], &format!("{p}attended_heads"), &[]);
    let heads = if m == 1 {
      heads
    } else {
      g.node(
        "Transpose",
        &[&heads],
        &format!("{p}attended_rows"),
        &[ints("perm", &[1, 0, 2])],
      )
    };
    let attended = g.reshape(&heads, &format!("{p}attended"), &[m, 1024]);
    let out = g.project(
      &attended,
      &format!("{p}self_attn.out_proj"),
      &format!("{source}self_attn.out_proj"),
      true,
    )?;
    let residual = g.node("Add", &[x, &out], &format!("{p}attention_residual"), &[]);
    let normalized = norm(
      g,
      &residual,
      &format!("{p}self_attn_layer_norm"),
      &format!("{source}self_attn_layer_norm"),
      false,
    )?;
    if self.role == "prefill-attention" {
      return Ok(g.node("Identity", &[&normalized], "attention_norm_output", &[]));
    }
    ffn(g, &normalized, p, &source, &self.role)
  }

  pub fn build(&self, deployment: &Path, manifest: &Value) -> Result<ModelProto> {
    let mut g = Graph::new(deployment, manifest)?;
    let (inputs, outputs) = self.ports()?;
    let sizes = super::weight_sizes(manifest)?;
    let expected = source_weights(&self.role, self.layer, &sizes)?;
    for port in &inputs {
      g.input(&port.name, dtype(port, true), &axes(port));
    }
    let source = self
      .layer
      .map(|i| format!("decoder.layers.{i}."))
      .unwrap_or_default();
    match self.role.as_str() {
      "fullgraph" | "head" => {
        let name = "decoder.embed_tokens.weight";
        let table = g.weight(name, name, false)?;
        let mut hidden = "hidden".to_owned();
        let full = self.role == "fullgraph";
        if full {
          hidden = input_projection(&mut g, &table)?;
          self.selection(&mut g);
          for layer in 0..24 {
            hidden = self.decoder(&mut g, layer, &format!("layer{layer}."), &hidden)?;
          }
        }
        head(&mut g, &hidden, &table, full)?;
      }
      "decoder" | "prefill-attention" | "prefill-decoder" => {
        self.selection(&mut g);
        self.decoder(
          &mut g,
          self.layer.ok_or("Missing OPT decoder index")?,
          "",
          "hidden",
        )?;
      }
      "ffn-finish" | "prefill-ffn" => {
        ffn(&mut g, "hidden", "", &source, &self.role)?;
      }
      "qkv" => {
        let q = query(&mut g, "hidden", "", &source)?;
        g.node("Identity", &[&q], "query", &[]);
        for (part, proj) in [("key", "k_proj"), ("value", "v_proj")] {
          let y = g.project("hidden", proj, &format!("{source}self_attn.{proj}"), true)?;
          g.node("Identity", &[&y], part, &[]);
        }
      }
      "out" => {
        let y = g.project(
          "attended",
          "out_proj",
          &format!("{source}self_attn.out_proj"),
          true,
        )?;
        g.node("Identity", &[&y], "mixer", &[]);
      }
      role => return Err(format!("Unsupported OPT graph {role}").into()),
    }
    if g.sources != expected {
      return Err("OPT graph and expected source bindings differ".into());
    }
    for port in outputs {
      g.output(&port.name, dtype(&port, false), &axes(&port));
    }
    g.finish(&self.name())
  }
}
