//! Validate RKNN3 options before importing the SDK. Keep ordered port maps in the binding.
use crate::common::{sha256_file, storage::atomic};
use crate::deploy::graphs::{copy_table, shard_header, GRAPH_FILES};
use serde::Deserialize;
use serde_json::{json, Value};
use specferry_inference::Result;
use std::fs::File;
use std::path::PathBuf;

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "kebab-case", deny_unknown_fields)]
enum Request {
  Config {
    cores: usize,
    precision: Option<String>,
    enable_moe_tc: Option<bool>,
    dynamic_input: Option<Vec<Vec<Vec<usize>>>>,
  },
  Digest {
    path: PathBuf,
  },
  Record {
    directory: PathBuf,
  },
  Table {
    source: PathBuf,
    key: String,
    shape: [u64; 2],
    output: PathBuf,
  },
}
pub(super) fn run(request: Value) -> Result<Value> {
  match serde_json::from_value(request)? {
    Request::Config {
      cores,
      precision,
      enable_moe_tc,
      dynamic_input,
    } => {
      if !matches!(cores, 1 | 2 | 4 | 8) {
        return Err("Expected 1, 2, 4 or 8 cores".into());
      }
      let mut cfg = json!({"target_platform":"rk1828","core_num":cores});
      if let Some(p) = precision {
        if !matches!(p.as_str(), "w4a16" | "w6a16" | "w8a16") {
          return Err(format!("Unsupported group32 precision {p}").into());
        }
        cfg["quantized_dtype"] = json!(p);
        cfg["quantized_method"] = json!("group32");
        cfg["quantized_algorithm"] = json!("normal");
      }
      if let Some(flag) = enable_moe_tc {
        cfg["enable_moe_tc"] = json!(flag);
      }
      if let Some(shapes) = dynamic_input {
        cfg["dynamic_input"] = json!(shapes);
      }
      Ok(cfg)
    }
    Request::Table {
      source,
      key,
      shape,
      output,
    } => {
      let mut shard = File::open(source)?;
      let (base, fields) = shard_header(&mut shard)?;
      copy_table(&mut shard, base, &fields, &key, &shape, &output)?;
      Ok(json!(output))
    }
    Request::Digest { path } => Ok(json!(sha256_file(&path)?)),
    Request::Record { directory } => {
      let mut record = json!({});
      for file in GRAPH_FILES {
        record[file] = json!(sha256_file(&directory.join(file))?);
      }
      let mut bytes = serde_json::to_vec_pretty(&record)?;
      bytes.push(b'\n');
      atomic(&directory.join("sha256.json"), &bytes)?;
      Ok(record)
    }
  }
}
