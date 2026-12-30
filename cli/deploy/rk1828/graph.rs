//! Qwen4 layer stitching. Only metadata crosses the process boundary.
mod delta;

use serde::Deserialize;
use serde_json::{json, Value};
use specferry_inference::Result;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

type Port = (String, i32, Vec<usize>);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Ports {
  inputs: Vec<Port>,
  outputs: Vec<Port>,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Stage {
  Pre,
  Post,
}

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "kebab-case", deny_unknown_fields)]
enum Action {
  DeltaPair {
    source: PathBuf,
    layer: usize,
  },
  DeltaRecord {
    source: PathBuf,
    output: PathBuf,
    record: delta::Record,
  },
  Resize {
    stage: Stage,
    rows: usize,
    ports: Ports,
    shapes: BTreeMap<String, Value>,
  },
  Join {
    pre: Ports,
    post: Ports,
    router: Vec<(String, Value)>,
    core: Option<Ports>,
  },
  Attention {
    checkpoint: PathBuf,
    layer: usize,
    revision: String,
    names: Vec<String>,
    capacity: usize,
    config: Value,
  },
}

const ROW: usize = 8192;
const HIDDEN: usize = 2048;
const STREAMS: usize = 4;
const PROJECTION: usize = 12352;
const LAYERS: usize = 40;
const ATTENTION_INTERVAL: usize = 4;

fn geometry(
  stage: Stage,
  attention: bool,
) -> (Vec<(&'static str, usize)>, Vec<(&'static str, usize)>) {
  match stage {
    Stage::Pre => (
      vec![("hidden", ROW)],
      vec![
        if attention {
          ("input", HIDDEN)
        } else {
          ("projection", PROJECTION)
        },
        ("attn_scales", STREAMS),
      ],
    ),
    Stage::Post => (
      vec![
        if attention {
          ("attention", HIDDEN)
        } else {
          ("delta", 4096)
        },
        ("hidden", ROW),
        ("attn_scales", STREAMS),
      ],
      vec![("output", ROW)],
    ),
  }
}

impl Ports {
  fn verify(&self, stage: Stage, attention: bool, rows: usize) -> Result<()> {
    let (inputs, outputs) = geometry(stage, attention);
    for (ports, expected) in [(&self.inputs, inputs), (&self.outputs, outputs)] {
      if ports.len() != expected.len() {
        return Err("Unexpected Qwen4 mixer port count".into());
      }
      for ((actual, dtype, dims), (name, width)) in ports.iter().zip(expected) {
        if actual != name || (!attention && *dtype != 1) || dims != &[1, rows, width] {
          return Err(format!("Unexpected M{rows} source port {actual}, expected {name}").into());
        }
      }
    }
    Ok(())
  }
}

fn resize(
  stage: Stage,
  rows: usize,
  ports: Ports,
  shapes: BTreeMap<String, Value>,
) -> Result<Value> {
  if !matches!(rows, 1 | 4 | 8) {
    return Err("Expected M1/M4 attention or M8 DeltaNet".into());
  }
  ports.verify(stage, rows != 8, 1)?;
  let names: &[&str] = match stage {
    Stage::Pre => &["attn_row_shape", "attn_lane_shape"],
    Stage::Post => &[
      "after_attn_row_shape",
      "mlp_row_shape",
      "mlp_lane_shape",
      "output_row_shape",
    ],
  };
  let mut changes = BTreeMap::new();
  for &name in names {
    let mut shape = if name.ends_with("_lane_shape") {
      json!([1, 1, STREAMS, HIDDEN])
    } else {
      json!([1, 1, ROW])
    };
    if shapes.get(name) != Some(&shape) {
      return Err(format!("Missing or unexpected M1 reshape {name}").into());
    }
    shape[1] = json!(rows);
    changes.insert(name, shape);
  }
  Ok(json!(changes))
}

fn join(
  pre: Ports,
  post: Ports,
  router: Vec<(String, Value)>,
  core: Option<Ports>,
) -> Result<Value> {
  let [(domain, attrs)] = router.as_slice() else {
    return Err("Expected one mixture of experts in the residual graph".into());
  };
  if (core.is_none() && domain != "rknn")
    || attrs["n_routed_experts"] != 48
    || attrs["num_experts_per_token"] != 8
  {
    return Err("Expected eight active experts among 48".into());
  }
  if let Some(core) = core {
    let rows = *pre
      .inputs
      .first()
      .and_then(|p| p.2.get(1))
      .ok_or("Missing layer input")?;
    pre.verify(Stage::Pre, true, rows)?;
    post.verify(Stage::Post, true, rows)?;
    if !matches!(rows, 1 | 4)
      || core.inputs.first().map(|p| p.0.as_str()) != Some("hidden")
      || core.outputs.first().map(|p| p.0.as_str()) != Some("attention")
    {
      return Err("Unexpected Qwen4 mixer ports".into());
    }
    Ok(json!({"hidden":"input"}))
  } else {
    pre.verify(Stage::Pre, false, 1)?;
    post.verify(Stage::Post, false, 1)?;
    Ok(json!({"hidden":"output","attn_scales":"next_attn_scales"}))
  }
}

fn attention(
  checkpoint: PathBuf,
  layer: usize,
  revision: &str,
  names: Vec<String>,
  capacity: usize,
  config: Value,
) -> Result<Value> {
  use super::reference::QWEN4_REVISION;
  if layer >= LAYERS
    || (layer + 1) % ATTENTION_INTERVAL != 0
    || !matches!(capacity, 128 | 512 | 1024 | 2048)
    || !matches!(
      config["layer_types"][layer].as_str(),
      Some("full_attention" | "indexed_attention")
    )
    || config["hidden_size"] != HIDDEN
    || config["num_key_value_heads"] != 2
    || config["head_dim"] != 256
    || config["num_experts"] != 48
    || config["num_experts_per_tok"] != 8
    || config["indexer_budget"].as_u64().unwrap_or(0) < capacity as u64
    || revision != QWEN4_REVISION
    || !checkpoint.join(".verified").is_file()
  {
    return Err(
      "Unsupported or unverified Qwen4 attention checkpoint, geometry or capacity".into(),
    );
  }
  let prefix = format!("model.layers.{layer}.self_attn.");
  Ok(json!(shards(&checkpoint, names, |name| format!(
    "{prefix}{name}"
  ))?))
}

pub(super) fn shards(
  checkpoint: &Path,
  names: Vec<String>,
  key: impl Fn(&str) -> String,
) -> Result<BTreeMap<String, Vec<String>>> {
  let index: Value = serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(
    checkpoint.join("model.safetensors.index.json"),
  )?))?;
  let mut shards: BTreeMap<String, Vec<String>> = BTreeMap::new();
  for name in names {
    let key = key(&name);
    let file = index["weight_map"][&key]
      .as_str()
      .ok_or_else(|| format!("Missing {key}"))?;
    if std::path::Path::new(file)
      .file_name()
      .and_then(|s| s.to_str())
      != Some(file)
    {
      return Err(format!("Invalid checkpoint shard name {file}").into());
    }
    shards.entry(file.to_owned()).or_default().push(name);
  }
  Ok(shards)
}

pub(super) fn run(request: Value) -> Result<Value> {
  match serde_json::from_value(request)? {
    Action::DeltaPair { source, layer } => Ok(json!(delta::pair(&source, layer)?)),
    Action::DeltaRecord {
      source,
      output,
      record,
    } => delta::record(&source, &output, record),
    Action::Resize {
      stage,
      rows,
      ports,
      shapes,
    } => resize(stage, rows, ports, shapes),
    Action::Join {
      pre,
      post,
      router,
      core,
    } => join(pre, post, router, core),
    Action::Attention {
      checkpoint,
      layer,
      revision,
      names,
      capacity,
      config,
    } => attention(checkpoint, layer, &revision, names, capacity, config),
  }
}

#[test]
fn delta_pair_requires_single_row_and_eight_active_experts() -> Result<()> {
  let pair = |rows: usize, active: usize| {
    run(json!({
      "action":"join",
      "pre":{"inputs":[["hidden",1,[1,rows,8192]]],
             "outputs":[["projection",1,[1,1,12352]],["attn_scales",1,[1,1,4]]]},
      "post":{"inputs":[["delta",1,[1,1,4096]],["hidden",1,[1,1,8192]],["attn_scales",1,[1,1,4]]],
              "outputs":[["output",1,[1,1,8192]]]},
      "router":[["rknn",{"n_routed_experts":48,"num_experts_per_token":active}]]
    }))
  };
  assert_eq!(
    pair(1, 8)?,
    json!({"hidden":"output","attn_scales":"next_attn_scales"})
  );
  for (rows, active, why) in [(8, 8, "M1"), (1, 4, "experts")] {
    assert!(pair(rows, active).unwrap_err().to_string().contains(why));
  }
  Ok(())
}
