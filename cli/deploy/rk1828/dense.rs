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
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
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

#[derive(Clone, Copy, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Family {
  Qwen,
  QwenSmall,
  E4b,
  Unified,
  Moe,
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

#[derive(Serialize)]
struct Layer {
  kind: &'static str,
  owner: usize,
  heads: usize,
  width: usize,
}

impl Family {
  fn qwen(self) -> bool {
    matches!(self, Self::Qwen | Self::QwenSmall)
  }

  fn identify(config: &Value) -> Result<Self> {
    let (family, fields) = match config["model_type"].as_str() {
      Some("qwen3_5_text") => (
        if config["hidden_size"] == 1024 {
          Self::QwenSmall
        } else {
          Self::Qwen
        },
        json!({"linear_num_key_heads":16,
        "linear_num_value_heads":if config["hidden_size"] == 1024 {16} else {32},
        "linear_key_head_dim":128,"linear_value_head_dim":128,
        "linear_conv_kernel_dim":4,"rms_norm_eps":1e-6}),
      ),
      Some("gemma4_unified_text") => (
        Self::Unified,
        json!({"hidden_size_per_layer_input":0,
        "num_kv_shared_layers":0,"enable_moe_block":false,"attention_k_eq_v":true,
        "intermediate_size":15360,"num_attention_heads":16}),
      ),
      Some("gemma4_text") if config["enable_moe_block"] == true => (
        Self::Moe,
        json!({"hidden_size_per_layer_input":0,"num_kv_shared_layers":0,
          "top_k_experts":8,"moe_intermediate_size":704,"hidden_activation":"gelu_pytorch_tanh",
          "num_experts":64}),
      ),
      Some("gemma4_text") => (
        Self::E4b,
        json!({"hidden_size_per_layer_input":256,
        "num_kv_shared_layers":18,"enable_moe_block":false}),
      ),
      _ => return Err("Unsupported RK1828 dense text checkpoint".into()),
    };
    let (layers, hidden) = family.dimensions();
    if config["hidden_size"] != hidden
      || config["num_hidden_layers"] != layers
      || config["layer_types"].as_array().map(Vec::len) != Some(layers)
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

  fn dimensions(self) -> (usize, usize) {
    match self {
      Self::Qwen => (32, 4096),
      Self::QwenSmall => (24, 1024),
      Self::E4b => (42, 2560),
      Self::Unified => (48, 3840),
      Self::Moe => (30, 2816),
    }
  }

  fn layer(self, index: usize) -> Result<Layer> {
    if index >= self.dimensions().0 {
      return Err("Layer index outside checkpoint".into());
    }
    if self.qwen() && index % 4 != 3 {
      return Ok(Layer {
        kind: "linear_attention",
        owner: index,
        heads: 0,
        width: 0,
      });
    }
    let local = !self.qwen() && index % 6 != 5;
    // E4B readers share the last producer of their own attention type.
    let owner = if self == Self::E4b {
      index.min(if local { 22 } else { 23 })
    } else {
      index
    };
    let (heads, width) = match (self, local) {
      (Self::Qwen, _) => (4, 256),
      (Self::QwenSmall, _) => (2, 256),
      (Self::E4b, true) => (2, 256),
      (_, true) => (8, 256),
      (Self::Unified, false) => (1, 512),
      (_, false) => (2, 512),
    };
    Ok(Layer {
      kind: if local {
        "sliding_attention"
      } else {
        "full_attention"
      },
      owner,
      heads,
      width,
    })
  }

  fn checkpoint(config: &Value) -> Result<Value> {
    let family = Self::identify(config)?;
    let (count, hidden) = family.dimensions();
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
    if family == Self::E4b {
      tables["embed_tokens_per_layer"] = json!(count * 256);
    }
    let vocabulary = config["vocab_size"]
      .as_u64()
      .filter(|&n| n > 0)
      .ok_or("Missing dense vocabulary size")?;
    let mut slices = BTreeMap::new();
    for count in [4u64, 8] {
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
}

fn e4b_packing(capacity: usize, rows: usize, packed: bool, producers: bool) -> Result<Vec<bool>> {
  let short = capacity == 128 && matches!(rows, 1 | 16 | 48 | 64) && !(rows == 1 && producers);
  let long =
    matches!(capacity, 512 | 1024 | 2048) && ((rows == 1 && packed) || (rows == 128 && producers));
  if (packed && producers) || !(short || long) {
    return Err("Invalid E4B capacity, row count or packing policy".into());
  }
  (0..Family::E4b.dimensions().0)
    .map(|i| Ok(packed || (producers && Family::E4b.layer(i)?.owner == i)))
    .collect()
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
    let count = family.dimensions().0;
    let mut packing = vec![packed; count];
    let capacity = match (mode, capacity) {
      (_, Some(n)) => n,
      (Mode::Rows, None) if family == Family::Unified => 512,
      (Mode::Rows, None) => 128,
      _ => return Err("Missing RK1828 graph capacity".into()),
    };
    let high = matches!(capacity, 512 | 1024 | 2048);
    let precision = precision.as_deref();
    if !matches!(precision, None | Some("w4a16" | "w6a16" | "w8a16")) {
      return Err("Invalid RK1828 weight precision".into());
    }
    match mode {
      Mode::Step => {
        if rows != 1 || !(high || capacity == 128) || packed || packed_producers {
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
        if window != Some(if family == Family::Unified { 1024 } else { 512 }) {
          return Err("Unexpected Gemma4 sliding attention window".into());
        }
      }
    }
    let (_, hidden) = family.dimensions();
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
    Request::Checkpoint { config } => Family::checkpoint(&config),
    Request::Graph(graph) => graph.plan(),
  }
}

#[test]
fn e4b_layout() -> Result<()> {
  assert!(e4b_packing(512, 1, true, false)?.into_iter().all(|v| v));
  for (i, packed) in e4b_packing(512, 128, false, true)?.into_iter().enumerate() {
    assert_eq!(packed, i < 24);
  }
  for (c, m) in [(128, 128), (512, 128), (512, 48)] {
    assert!(e4b_packing(c, m, true, false).is_err());
  }
  Ok(())
}
