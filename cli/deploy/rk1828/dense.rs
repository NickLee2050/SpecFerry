//! RK1828 text checkpoint geometry, offline ONNX and CPU replay.
mod checkpoint;
mod experts;
mod export;
mod network;
mod replay;
#[cfg(test)]
mod tests;

pub(super) use export::run as export_layers;
pub(super) use replay::Job as Replay;
use serde::Deserialize;
use serde_json::{json, Value};
use specferry_inference::text::{
  rk1828::{
    e4b_layout, supported_capacity, Precision, LONG_CAPACITIES, M1_HEADS, UNIFIED_SPLIT_HEADS,
  },
  Family, Layer, E4B_PLE_WIDTH, E4B_PRODUCERS, E4B_SHARED_LAYERS, GEMMA4_E4B, QWEN35_08B,
};
use specferry_inference::Result;
use std::collections::BTreeMap;

pub(super) fn portfolio(root: &std::path::Path, check_shapes: bool) -> Result<Value> {
  let c = checkpoint::Architecture::read(root)?;
  if check_shapes {
    return Ok(json!({"expected":c.model_shapes()?, "tied":c.config["tie_word_embeddings"]}));
  }
  Ok(
    json!({"model_type":c.config["model_type"],"vocabulary":c.vocabulary,
    "positions":c.config["max_position_embeddings"],"eos_token_id":c.config["eos_token_id"]}),
  )
}

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
  Checkpoint { config: Value },
  Graph(Graph),
}

#[derive(Clone, Copy, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Mode {
  Step,
  Rows,
  Pair,
  Probe,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Graph {
  family: Family,
  mode: Mode,
  fixture: bool,
  rows: usize,
  capacity: Option<usize>,
  precision: Option<String>,
  window: Option<usize>,
  #[serde(default)]
  packed: bool,
  #[serde(default)]
  packed_producers: bool,
}

fn identify(config: &Value) -> Result<Family> {
  let (family, fields) = match config["model_type"].as_str() {
    Some("qwen3_5_text") => (
      if config["hidden_size"] == QWEN35_08B.hidden {
        Family::QwenSmall
      } else {
        Family::Qwen
      },
      json!({"linear_num_key_heads":16,
        "linear_num_value_heads":if config["hidden_size"] == QWEN35_08B.hidden {16} else {32},
        "linear_key_head_dim":128,"linear_value_head_dim":128,
        "linear_conv_kernel_dim":4,"rms_norm_eps":1e-6}),
    ),
    Some("gemma4_unified_text") => (
      Family::Unified,
      json!({"hidden_size_per_layer_input":0,
        "num_kv_shared_layers":0,"enable_moe_block":false,"attention_k_eq_v":true,
        "intermediate_size":15360,"num_attention_heads":16}),
    ),
    Some("gemma4_text") if config["enable_moe_block"] == true => (
      Family::Moe,
      json!({"hidden_size_per_layer_input":0,"num_kv_shared_layers":0,
          "top_k_experts":8,"moe_intermediate_size":704,"hidden_activation":"gelu_pytorch_tanh",
          "num_experts":64}),
    ),
    Some("gemma4_text") => (
      Family::E4b,
      json!({"hidden_size_per_layer_input":E4B_PLE_WIDTH,
        "num_kv_shared_layers":E4B_SHARED_LAYERS,"enable_moe_block":false}),
    ),
    _ => return Err("Unsupported RK1828 dense text checkpoint".into()),
  };
  let dims = family.dimensions();
  if config["hidden_size"] != dims.hidden
    || config["num_hidden_layers"] != dims.layers
    || config["layer_types"].as_array().map(Vec::len) != Some(dims.layers)
  {
    return Err("Unexpected RK1828 decoder dimensions".into());
  }
  for (name, expected) in fields.as_object().unwrap() {
    if &config[name] != expected {
      return Err(format!("Unexpected dense text checkpoint field {name}").into());
    }
  }
  Ok(family)
}

fn describe_checkpoint(config: &Value, family: Family) -> Result<Value> {
  let dims = family.dimensions();
  let (count, hidden) = (dims.layers, dims.hidden);
  let mut layers = Vec::with_capacity(count);
  let mut rotary = BTreeMap::new();
  for index in 0..count {
    let layer = family.layer(index)?;
    if config["layer_types"][index] != layer.kind {
      return Err(format!("Unexpected dense attention type at layer {index}").into());
    }
    if layer.heads != 0 {
      rotary.entry(layer.kind).or_insert(index);
    }
    layers.push(layer);
  }
  let mut tables = json!({"embed_tokens":hidden});
  if family == Family::E4b {
    tables["embed_tokens_per_layer"] = json!(count * E4B_PLE_WIDTH);
  }
  let vocabulary = config["vocab_size"]
    .as_u64()
    .filter(|&n| n > 0)
    .ok_or("Missing dense vocabulary size")?;
  let mut slices = BTreeMap::new();
  // Checkpoint inspection reports every divisible split, independently of the runner.
  for count in [M1_HEADS as u64, UNIFIED_SPLIT_HEADS as u64] {
    if vocabulary % count == 0 {
      let width = vocabulary / count;
      let ranges: Vec<_> = (0..count).map(|i| [i * width, (i + 1) * width]).collect();
      slices.insert(count.to_string(), ranges);
    }
  }
  let head = if family.qwen() && config["tie_word_embeddings"] != true {
    "lm_head.weight"
  } else {
    "embed_tokens.weight"
  };
  Ok(
    json!({"family":family,"gemma":!family.qwen(),"layers":layers,"tables":tables,"rotary":rotary,
      "slices":slices,"head":head}),
  )
}

fn e4b_packing(capacity: usize, rows: usize, packed: bool, producers: bool) -> Result<Vec<bool>> {
  if !e4b_layout(capacity, rows, packed, producers) {
    return Err("Invalid E4B capacity, row count or packing policy".into());
  }
  Ok(
    (0..GEMMA4_E4B.layers)
      .map(|i| packed || (producers && i < E4B_PRODUCERS))
      .collect(),
  )
}

impl Graph {
  fn plan(self) -> Result<Value> {
    let Self {
      family,
      mode,
      fixture,
      rows,
      capacity,
      precision,
      window,
      packed,
      packed_producers,
    } = self;
    let count = family.dimensions().layers;
    let mut packing = vec![packed; count];
    let capacity = match (mode, capacity) {
      (_, Some(n)) => n,
      (Mode::Rows, None) if family == Family::Unified => 512,
      (Mode::Rows, None) => 128,
      _ => return Err("Missing RK1828 graph capacity".into()),
    };
    let high = LONG_CAPACITIES.contains(&capacity);
    let precision = precision.as_deref().map(Precision::parse).transpose()?;
    match mode {
      Mode::Step => {
        if rows != 1 || !supported_capacity(capacity) || packed || packed_producers {
          return Err("Expected a fixed M1 decoder".into());
        }
      }
      Mode::Probe => {
        if !high
          || (family == Family::Moe && capacity != 512)
          || !matches!(rows, 1 | 8 | 16 | 32 | 64 | 128)
          || precision.is_none()
          || !(family.qwen() || family == Family::Moe)
          || packed_producers
        {
          return Err("Expected a C512 Qwen or Gemma MoE producer probe".into());
        }
        packing.fill(true);
      }
      Mode::Rows | Mode::Pair => {
        if fixture || !matches!(family, Family::Unified | Family::E4b) {
          return Err("Expected a full dense Gemma4 checkpoint".into());
        }
        if family == Family::Unified {
          if !high || !matches!(rows, 64 | 128) || packed_producers {
            return Err("Expected Gemma4-12B M64 or M128 at C512 or larger".into());
          }
          if mode == Mode::Pair {
            if rows != 128 || precision.is_none() {
              return Err("Expected a packed Gemma4-12B M128/M1 pair with precision".into());
            }
            packing.fill(true);
          }
        } else {
          if mode == Mode::Pair {
            return Err("Shape pairs require Gemma4-12B".into());
          }
          packing = e4b_packing(capacity, rows, packed, packed_producers)?;
        }
        if window != family.window() {
          return Err("Unexpected Gemma4 sliding attention window".into());
        }
      }
    }
    let hidden = family.dimensions().hidden;
    let mut plans = Vec::with_capacity(count);
    for (index, packed) in packing.into_iter().enumerate() {
      if mode == Mode::Probe && family == Family::Moe && !matches!(index, 0 | 5) {
        plans.push(Value::Null);
        continue;
      }
      let Layer {
        owner,
        heads,
        width,
        kind,
      } = family.layer(index)?;
      if kind == "linear_attention" {
        plans.push(json!({"projection":["projection"],"outputs":["result"]}));
        continue;
      }
      let shared = owner != index;
      let slots = if shared { capacity } else { capacity - rows };
      let mask_window = if mode == Mode::Rows && kind == "sliding_attention" {
        window
      } else {
        None
      };
      let outputs = if packed || shared {
        vec!["result"]
      } else {
        vec!["result", "new_key", "new_value"]
      };
      let mut plan = json!({"capacity":capacity,"packed":packed,"window":mask_window,
        "outputs":outputs,"owner":owner,"cache":[1,heads,slots,width]});
      if mode == Mode::Rows {
        plan["rotary_width"] = json!(width);
      }
      if mode == Mode::Pair {
        // The traced example uses the wider of the two shapes.
        let shapes = [1, 128].map(|r| {
          json!([
            [1, r, hidden + 2 * width + capacity],
            [1, 2 * heads, capacity - r, width]
          ])
        });
        plan["shapes"] = json!(shapes);
      }
      plans.push(plan);
    }
    Ok(Value::Array(plans))
  }
}

pub(super) fn run(request: Value) -> Result<Value> {
  match serde_json::from_value(request)? {
    Request::Checkpoint { config } => describe_checkpoint(&config, identify(&config)?),
    Request::Graph(graph) => graph.plan(),
  }
}

#[test]
fn e4b_layout_packs_only_requested_producers() -> Result<()> {
  assert!(e4b_packing(512, 1, true, false)?.into_iter().all(|v| v));
  for (i, packed) in e4b_packing(512, 128, false, true)?.into_iter().enumerate() {
    assert_eq!(packed, i < 24);
  }
  for (c, m) in [(128, 128), (512, 128), (512, 48)] {
    assert!(e4b_packing(c, m, true, false).is_err());
  }
  Ok(())
}
