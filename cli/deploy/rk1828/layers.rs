//! Offline layer exports. Model-specific geometry is checked by dense::Graph.
use super::Worker;
use crate::common::storage::atomic;
use serde::Deserialize;
use serde_json::{json, Value};
use specferry_inference::Result;
use std::path::{Path, PathBuf};

fn default_size<const SIZE: usize>() -> usize {
  SIZE
}

fn separate() -> String {
  "separate".into()
}
fn baseline() -> String {
  "baseline".into()
}

fn channel_softmax() -> bool {
  true
}

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "kebab-case", deny_unknown_fields)]
pub(super) enum Request {
  Dense {
    checkpoint: PathBuf,
    output: PathBuf,
    layer: usize,
    fixture: Option<PathBuf>,
    #[serde(default = "default_size::<128>")]
    capacity: usize,
    #[serde(default = "default_size::<1>")]
    cores: usize,
    precision: Option<String>,
  },
  DenseIo {
    checkpoint: PathBuf,
    output: PathBuf,
    part: String,
    fixture: Option<PathBuf>,
    #[serde(default = "default_size::<128>")]
    capacity: usize,
    #[serde(default = "default_size::<1>")]
    cores: usize,
    precision: Option<String>,
    #[serde(default = "default_size::<4>")]
    head_slices: usize,
    #[serde(default = "default_size::<1>")]
    rows: usize,
  },
  RowProbe {
    checkpoint: PathBuf,
    output: PathBuf,
    layer: usize,
    rows: usize,
    precision: String,
    #[serde(default = "default_size::<512>")]
    capacity: usize,
    #[serde(default = "separate")]
    projection_grouping: String,
    #[serde(default)]
    repeat_current_kv: bool,
  },
  GemmaRows {
    checkpoint: PathBuf,
    output: PathBuf,
    layer: usize,
    rows: usize,
    capacity: Option<usize>,
    precision: Option<String>,
    #[serde(default)]
    packed: bool,
    #[serde(default)]
    shape_pair: bool,
    #[serde(default)]
    packed_producers: bool,
    #[serde(default)]
    history_shapes: bool,
    #[serde(default)]
    joint_shapes: bool,
    #[serde(default)]
    match_attention: bool,
  },
  GemmaRouted {
    checkpoint: PathBuf,
    output: PathBuf,
    layer: usize,
    rows: usize,
    hidden: Option<PathBuf>,
    partner: Option<usize>,
    #[serde(default)]
    ffn_pair: bool,
    #[serde(default = "channel_softmax")]
    channel_softmax: bool,
  },
  GemmaSession {
    checkpoint: PathBuf,
    output: PathBuf,
    index: usize,
    #[serde(default = "baseline")]
    router_layout: String,
  },
}

impl Request {
  pub(super) fn plan(&self) -> Result<(&Path, &'static str)> {
    use Request::*;
    let (output, manifest, capacity, cores, precision) = match self {
      Dense {
        output,
        capacity,
        cores,
        precision,
        ..
      } => (
        output,
        "layer.json",
        Some(*capacity),
        *cores,
        precision.as_deref(),
      ),
      DenseIo {
        output,
        part,
        capacity,
        cores,
        rows,
        head_slices,
        precision,
        ..
      } => {
        let valid_head = part.strip_prefix("head").is_some_and(|suffix| {
          suffix.len() == 1 && suffix.parse::<usize>().is_ok_and(|i| i < *head_slices)
        });
        if !matches!(head_slices, 4 | 8)
          || !(valid_head || matches!(part.as_str(), "tables" | "ple"))
          || !matches!(rows, 1 | 16 | 48 | 64 | 128)
          || (*rows != 1 && part != "ple")
        {
          return Err("Invalid dense part, vocabulary split or PLE row count".into());
        }
        let file = if part == "tables" {
          "tables.json"
        } else {
          "part.json"
        };
        (output, file, Some(*capacity), *cores, precision.as_deref())
      }
      RowProbe {
        output,
        capacity,
        rows,
        projection_grouping,
        precision,
        ..
      } => {
        if !matches!(rows, 1 | 8 | 16 | 32 | 64 | 128)
          || *capacity == 128
          || !matches!(projection_grouping.as_str(), "separate" | "gates" | "all")
        {
          return Err("Invalid probe rows, capacity or projection grouping".into());
        }
        (
          output,
          "profile.json",
          Some(*capacity),
          1,
          Some(precision.as_str()),
        )
      }
      GemmaRows {
        output,
        rows,
        capacity,
        precision,
        shape_pair,
        packed,
        packed_producers,
        history_shapes,
        joint_shapes,
        match_attention,
        ..
      } => {
        if [*packed, *shape_pair, *packed_producers]
          .iter()
          .filter(|&&b| b)
          .count()
          > 1
          || !matches!(rows, 1 | 16 | 48 | 64 | 128)
        {
          return Err("Invalid Gemma4 packing or row count".into());
        }
        let high = matches!(capacity, Some(512 | 1024 | 2048));
        let file = if *shape_pair {
          if *match_attention
            || *history_shapes
            || *joint_shapes
            || *rows != 128
            || !high
            || precision.is_none()
          {
            return Err("Shape pairs require fixed M128, C512 or larger and precision".into());
          }
          "pair.json"
        } else {
          if matches!(precision.as_deref(), Some("w6a16" | "w8a16"))
            && !(high && ((*rows == 1 && *packed) || (*rows == 128 && *packed_producers)))
          {
            return Err("W6/W8 require C512 or larger and packed M1 or M128 producers".into());
          }
          "layer.json"
        };
        (output, file, *capacity, 1, precision.as_deref())
      }
      GemmaRouted {
        output,
        layer,
        rows,
        hidden,
        partner,
        ffn_pair,
        channel_softmax,
        ..
      } => {
        if *layer >= specferry_inference::text::GEMMA4_14B_A4B.layers
          || !matches!(rows, 16 | 128)
          || (hidden.is_some() && (*ffn_pair || partner.is_some()))
          || (partner.is_some() && *rows != 128)
          || (*ffn_pair && (*rows != 128 || partner.is_some() || !*channel_softmax))
        {
          return Err("Expected M16/M128 routed layer, M128 attention pair or M1/M128 FFN".into());
        }
        (output, "routed.json", Some(512), 1, Some("w6a16"))
      }
      GemmaSession {
        output,
        index,
        router_layout,
        ..
      } => {
        if *index >= 4 || !matches!(router_layout.as_str(), "baseline" | "split-k") {
          return Err("Invalid Gemma4 Session segment or router layout".into());
        }
        return Ok((output, "block.onnx"));
      }
    };
    if !matches!(capacity, None | Some(128 | 512 | 1024 | 2048)) {
      return Err("Unsupported context capacity".into());
    }
    super::export::run(json!({"action":"config","cores":cores,"precision":precision}))?;
    Ok((output, manifest))
  }

  pub(super) fn run(self, worker: &mut Worker) -> Result<Value> {
    let (output, manifest) = self.plan()?;
    if output.try_exists()? {
      return Err(format!("Expected a new export directory: {}", output.display()).into());
    }
    if let Self::GemmaSession {
      checkpoint,
      index,
      router_layout,
      ..
    } = &self
    {
      let path = output.join(manifest);
      let start = index * 8;
      let end = (start + 8).min(30);
      worker.call(
        "gemma4.session_segments",
        json!({"checkpoint":checkpoint,"start":start,"end":end,"output":output}),
      )?;
      if router_layout == "split-k" {
        let tmp = output.join("split.onnx");
        super::topology::run(
          json!({"action":"split-routers","source":path,"output":tmp,"start":start,"end":end}),
        )?;
        worker.call("common.onnx_tools", json!({"action":"check","source":tmp}))?;
        std::fs::rename(tmp, &path)?;
      }
      super::topology::run(
        json!({"action":"validate-routers","source":path,"start":start,"end":end}),
      )?;
      return Ok(json!({"output":output,"manifest":manifest}));
    }
    let result = super::dense::export_layers(worker, &self)?;
    if !result.is_object() {
      return Err("Layer export returned no metadata".into());
    }
    let mut bytes = serde_json::to_vec_pretty(&result)?;
    bytes.push(b'\n');
    atomic(&output.join(manifest), &bytes)?;
    Ok(json!({"output":output,"manifest":manifest}))
  }
}

#[test]
fn layer_export_options() -> Result<()> {
  let plan = |mut request: Value| -> Result<_> {
    request["checkpoint"] = json!("model");
    request["output"] = json!("new");
    let request: Request = serde_json::from_value(request)?;
    let (_, manifest) = request.plan()?;
    Ok(manifest)
  };
  for (request, file) in [
    (json!({"action":"gemma-session","index":3}), "block.onnx"),
    (json!({"action":"dense","layer":0}), "layer.json"),
    (json!({"action":"dense-io","part":"tables"}), "tables.json"),
    (
      json!({"action":"row-probe","layer":0,"rows":8,"precision":"w6a16"}),
      "profile.json",
    ),
    (
      json!({"action":"gemma-rows","layer":0,"rows":128,"shape_pair":true,
            "precision":"w4a16","capacity":512}),
      "pair.json",
    ),
  ] {
    assert_eq!(plan(request)?, file);
  }
  for invalid in [
    json!({"action":"dense-io","part":"head4"}),
    json!({"action":"gemma-rows","layer":0,"rows":128,"shape_pair":true,
           "precision":"w4a16","capacity":512,"packed":true}),
    json!({"action":"gemma-session","index":4}),
  ] {
    assert!(plan(invalid).is_err());
  }
  Ok(())
}
