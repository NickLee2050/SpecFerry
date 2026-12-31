//! Offline Qwen recipes. Only ONNX checks, Torch and RKNN need a Python process.
mod conversion;
use super::{topology, Worker, QWEN4_REVISION};
use crate::deploy::graphs::{Qwen4Inputs, GRAPH_FILES};
use conversion::{check, publish, Conversion};
use serde::Deserialize;
use serde_json::{json, Value};
use specferry_inference::artifacts::write_json;
use specferry_inference::text::qwen_delta_layer;
use specferry_inference::Result;
use std::{
  fs,
  path::{Path, PathBuf},
};

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "kebab-case", deny_unknown_fields)]
pub(super) enum Request {
  CompileGraph {
    source: PathBuf,
    output: PathBuf,
    cores: usize,
    precision: String,
  },
  Context {
    source: PathBuf,
    output: Option<PathBuf>,
    capacity: u64,
    #[serde(default)]
    check: bool,
  },
  History {
    source: PathBuf,
    output: PathBuf,
  },
  DeltaChunk {
    width: usize,
    model: Option<String>,
    output: PathBuf,
  },
  ProjectedDelta {
    width: usize,
    weights: PathBuf,
    output: PathBuf,
  },
  Embedding {
    embedding: PathBuf,
    output: PathBuf,
  },
  Head {
    streamed_head: PathBuf,
    embedding: PathBuf,
    output: PathBuf,
  },
  Attention {
    checkpoint: PathBuf,
    layer: usize,
    capacity: u64,
    output: PathBuf,
    #[serde(default)]
    compile: Vec<String>,
  },
  CausalAttention {
    checkpoint: PathBuf,
    layer: usize,
    rows: Option<usize>,
    mixers: Option<PathBuf>,
    output: PathBuf,
    #[serde(default)]
    compile: bool,
  },
  DeltaPair {
    source: PathBuf,
    output: PathBuf,
    layer: usize,
    #[serde(default)]
    compile: bool,
  },
  DeltaPrefill {
    source: PathBuf,
    output: PathBuf,
    #[serde(default)]
    post: bool,
  },
  SharedExpert {
    checkpoint: PathBuf,
    part: String,
    samples: Option<PathBuf>,
    batch: Option<usize>,
    rows: Option<usize>,
    cores: Option<usize>,
    output: Option<PathBuf>,
  },
  Inputs {
    checkpoint: PathBuf,
    output: PathBuf,
    capacity: Option<u64>,
    reuse_assets: Option<PathBuf>,
  },
}

fn capacity_check(capacity: u64) -> Result<()> {
  if !matches!(capacity, 128 | 512 | 1024 | 2048) {
    return Err("Unsupported context capacity".into());
  }
  Ok(())
}
fn attention_layer(layer: usize) -> Result<String> {
  if layer >= 40 || qwen_delta_layer(layer) {
    return Err("Expected a Qwen4 attention layer".into());
  }
  Ok(format!("layer-{layer:02}"))
}
fn precision(value: &str) -> Result<String> {
  match value.to_ascii_lowercase().as_str() {
    p @ ("w4a16" | "w6a16" | "w8a16") => Ok(p.to_owned()),
    _ => Err("Expected w4a16, w6a16 or w8a16".into()),
  }
}

fn graph(
  worker: &mut Worker,
  source: Option<PathBuf>,
  output: PathBuf,
  mut edit: Value,
  cores: Option<usize>,
  precision: Option<String>,
) -> Result<Value> {
  let build = |directory: Option<&Path>| -> Result<Value> {
    let dest = directory
      .map(|dir| dir.join("model.onnx"))
      .unwrap_or_else(|| output.clone());
    let (file, ports) = if edit.is_null() {
      let file = source.ok_or("Missing ONNX source")?;
      let ports = conversion::graph_file(worker, &file)?;
      (file, ports)
    } else {
      if let Some(file) = source {
        edit["source"] = json!(file.canonicalize()?);
      }
      let ports = publish(worker, &dest, edit)?;
      (dest, ports)
    };
    if let (Some(dir), Some(n)) = (directory, cores) {
      Conversion {
        cores: n,
        precision: precision.as_deref(),
        fp16: false,
        moe: None,
        verbose: false,
      }
      .run(worker, &file, dir, &ports)?;
    }
    Ok(json!({"output":output}))
  };
  if cores.is_some() {
    crate::deploy::publish(&output, |dir| build(Some(dir)))
  } else {
    build(None)
  }
}

fn causal(
  worker: &mut Worker,
  checkpoint: PathBuf,
  layer: usize,
  rows: usize,
  mixers: Option<PathBuf>,
  output: &Path,
  compile: bool,
) -> Result<Value> {
  crate::deploy::publish(output, |dir| {
    let scratch = tempfile::tempdir_in(dir)?;
    let raw = scratch.path().join("raw.onnx");
    let errors = worker.call(
      "qwen4.attention",
      json!({"checkpoint":checkpoint,"revision":QWEN4_REVISION,
      "layer":layer,"capacity":512,"rows":rows,"target":raw}),
    )?;
    let core = dir.join("core.onnx");
    topology::current_rows(&raw, &core, rows)?;
    check(worker, &core)?;
    let mut sizes = json!({"core.onnx":core.metadata()?.len()});
    let source = if let Some(root) = &mixers {
      let pre = root.join("pre-source/pre.onnx");
      let post = root.join("post-source/post.onnx");
      let converted = scratch.path().join("core-v19.onnx");
      worker.call(
        "common.onnx_tools",
        json!({"source":core,"action":"opset19","output":converted}),
      )?;
      let joined = dir.join("joined.onnx");
      publish(
        worker,
        &joined,
        json!({"action":"join-attention","source":converted,
        "pre":pre,"post":post,"layer":layer,"rows":rows}),
      )?;
      for path in [&pre, &post, &joined] {
        sizes[path.file_name().unwrap().to_str().unwrap()] = json!(path.metadata()?.len());
      }
      joined
    } else {
      core
    };
    let reference = if rows == 1 {
      "checkpoint"
    } else {
      "serial_attention"
    };
    write_json(
      &dir.join("manifest.json"),
      &json!({"checkpoint_revision":QWEN4_REVISION,
      "layer":layer,"rows":rows,"capacity":512,"source":source.file_name().and_then(|v|v.to_str()),
      "source_bytes":sizes,"core_reference":reference,"core_max_abs_by_prefix":errors}),
    )?;
    if compile {
      conversion::fp16_compile(
        worker,
        &source,
        &dir.join("w8a16"),
        "w8a16",
        mixers.is_some().then_some(false),
      )?;
    }
    Ok(json!({"output":output}))
  })
}

fn delta(
  worker: &mut Worker,
  width: usize,
  model: &str,
  weights: Option<PathBuf>,
  output: PathBuf,
) -> Result<Value> {
  let heads = match model {
    "qwen3.5-0.8b" => 16,
    "qwen4-9b-a3b" => 32,
    _ => return Err("Unknown DeltaNet model".into()),
  };
  if !matches!(width, 8 | 16 | 32 | 64) {
    return Err("Unsupported DeltaNet width".into());
  }
  let edit = json!({"action":"delta","width":width,"weights":weights,
    "shape":{"key_heads":16,"value_heads":heads,"key_dim":128,"value_dim":128}});
  graph(worker, None, output, edit, None, None)
}

impl Request {
  pub(super) fn run(self, worker: &mut Worker) -> Result<Value> {
    match self {
      Self::CompileGraph {
        source,
        output,
        cores,
        precision: p,
      } => {
        if !matches!(cores, 1 | 2 | 4 | 8) {
          return Err("Invalid core count".into());
        }
        let quantized = if p == "unquantized" {
          None
        } else {
          Some(precision(&p)?)
        };
        graph(
          worker,
          Some(source.canonicalize()?),
          output,
          Value::Null,
          Some(cores),
          quantized,
        )
      }
      Self::Context {
        source,
        output,
        capacity,
        check,
      } => {
        capacity_check(capacity)?;
        if check == output.is_some() {
          return Err("Supply exactly one of check=true or output".into());
        }
        if let Some(out) = output {
          publish(
            worker,
            &out,
            json!({"action":"widen","source":source,"capacity":capacity}),
          )?;
          Ok(json!({"output":out}))
        } else {
          let ports = topology::context(&source, capacity.try_into()?)?;
          conversion::check(worker, &source)?;
          Ok(json!({"ports":ports}))
        }
      }
      Self::History { source, output } => graph(
        worker,
        Some(source),
        output,
        json!({"action":"history"}),
        None,
        None,
      ),
      Self::DeltaChunk {
        width,
        model,
        output,
      } => delta(
        worker,
        width,
        model.as_deref().unwrap_or("qwen3.5-0.8b"),
        None,
        output,
      ),
      Self::ProjectedDelta {
        width,
        weights,
        output,
      } => delta(worker, width, "qwen4-9b-a3b", Some(weights), output),
      Self::Embedding { embedding, output } => {
        let table = embedding.canonicalize()?;
        fs::create_dir(&output)?;
        for index in 0..8 {
          graph(
            worker,
            None,
            output.join(format!("embed-{index}")),
            json!({
           "action":"embedding","table":table,"index":index}),
            Some(1),
            None,
          )?;
        }
        Ok(json!({"output":output}))
      }
      Self::Head {
        streamed_head,
        embedding,
        output,
      } => graph(
        worker,
        Some(streamed_head),
        output,
        json!({"action":"vocabulary","table":embedding.canonicalize()?}),
        Some(8),
        None,
      ),
      Self::Attention {
        checkpoint,
        layer,
        capacity,
        output,
        compile,
      } => {
        capacity_check(capacity)?;
        let target = output.join(attention_layer(layer)?);
        let mut precisions = Vec::new();
        for p in compile {
          let value = precision(&p)?;
          if precisions.contains(&value) {
            return Err("Repeated precision".into());
          }
          precisions.push(value);
        }
        fs::create_dir_all(&output)?;
        crate::deploy::publish(&target, |dir| {
          let source = dir.join("core.onnx");
          let errors = worker.call(
            "qwen4.attention",
            json!({"checkpoint":checkpoint,"revision":QWEN4_REVISION,"target":source,
            "layer":layer,"rows":1,"capacity":capacity}),
          )?;
          write_json(
            &dir.join("manifest.json"),
            &json!({"checkpoint_revision":QWEN4_REVISION,
            "layer":layer,"capacity":capacity,"max_abs_vs_reference_by_prefix":errors,
            "onnx_bytes":source.metadata()?.len()}),
          )?;
          for precision in precisions {
            let compiled = dir.join(&precision);
            fs::create_dir(&compiled)?;
            conversion::fp16_compile(worker, &source, &compiled.join("core"), &precision, None)?;
          }
          Ok(json!({"output":target}))
        })
      }
      Self::CausalAttention {
        checkpoint,
        layer,
        rows,
        mixers,
        output,
        compile,
      } => {
        let expected = attention_layer(layer)?;
        let rows = rows.unwrap_or(4);
        if !matches!(rows, 1 | 4) {
          return Err("Expected one or four causal rows".into());
        }
        if let Some(dir) = &mixers {
          let name = dir.file_name().and_then(|s| s.to_str()).unwrap_or("");
          if name != expected && !name.starts_with(&format!("{expected}-")) {
            return Err("Mixer layer number does not match attention layer".into());
          }
        }
        causal(worker, checkpoint, layer, rows, mixers, &output, compile)
      }
      Self::DeltaPair {
        source,
        output,
        layer,
        compile,
      } => conversion::pair(worker, &source, &output, layer, compile),
      Self::DeltaPrefill {
        source,
        output,
        post,
      } => conversion::block(worker, &source, &output, post),
      Self::SharedExpert {
        checkpoint,
        part,
        samples,
        batch,
        rows,
        cores,
        output,
      } => {
        let reference = part == "reference";
        if reference && samples.is_none() {
          return Err("Reference requires samples".into());
        }
        let directory = output.unwrap_or_else(|| PathBuf::from("."));
        if !directory.try_exists()? {
          fs::create_dir(&directory)?;
        }
        let path = directory.join(if reference {
          "expected.f32"
        } else {
          "step.onnx"
        });
        let cores = cores.unwrap_or(1);
        let edit = json!({"action":"shared-expert","checkpoint":checkpoint,"part":part,
          "samples":samples,"batch":batch.unwrap_or(1),"rows":rows.unwrap_or(128),
          "cores":cores,"output":path});
        if reference {
          topology::run(edit)?;
        } else {
          for name in GRAPH_FILES.into_iter().chain(["sizes.json"]) {
            if directory.join(name).try_exists()? {
              return Err(format!("Shared expert output {name} already exists").into());
            }
          }
          let ports = publish(worker, &path, edit)?;
          Conversion {
            cores,
            precision: Some("w8a16"),
            fp16: true,
            moe: None,
            verbose: false,
          }
          .run(worker, &path, &directory, &ports)?;
        }
        Ok(json!({"output":path}))
      }
      Self::Inputs {
        checkpoint,
        output,
        capacity,
        reuse_assets,
      } => {
        let capacity = capacity.unwrap_or(128);
        capacity_check(capacity)?;
        if output.try_exists()? {
          return Err("Expected a new Qwen4 input directory".into());
        }
        let tmp = tempfile::tempdir()?;
        worker.call(
          "qwen4.rotary",
          json!({"checkpoint":checkpoint,"output":tmp.path(),
          "capacity":capacity}),
        )?;
        Qwen4Inputs {
          source: checkpoint,
          output: output.clone(),
          capacity,
          reuse_assets,
          rotary: tmp.path().to_owned(),
        }
        .run()?;
        Ok(json!({"output":output}))
      }
    }
  }
}

#[test]
fn rk1828_qwen_recipes() {
  for request in [
    json!({"action":"compile-graph","source":"s","output":"o","cores":1,"precision":"unquantized"}),
    json!({"action":"context","source":"s","capacity":512,"check":true}),
    json!({"action":"history","source":"s","output":"o"}),
    json!({"action":"delta-chunk","output":"o","width":16}),
    json!({"action":"projected-delta","output":"o","width":32,"weights":"w"}),
    json!({"action":"embedding","embedding":"e","output":"o"}),
    json!({"action":"head","streamed_head":"s","embedding":"e","output":"o"}),
    json!({"action":"attention","checkpoint":"c","output":"o","layer":3,"capacity":128,
      "compile":["W4A16","W6A16"]}),
    json!({"action":"causal-attention","checkpoint":"c","output":"o","layer":7,"compile":true}),
    json!({"action":"delta-pair","source":"s","output":"o","layer":1}),
    json!({"action":"delta-prefill","source":"s","output":"o"}),
    json!({"action":"shared-expert","part":"expand","checkpoint":"c"}),
    json!({"action":"inputs","checkpoint":"c","output":"o"}),
  ] {
    serde_json::from_value::<Request>(request).unwrap();
  }
  let wrong =
    json!({"action":"delta-pair","source":"s","output":"o","layer":1,"compile":["w8a16"]});
  assert!(serde_json::from_value::<Request>(wrong).is_err());
}
