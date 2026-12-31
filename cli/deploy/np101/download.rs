//! Fetch only the pinned public OPT checkpoint. The Hub client owns transfer and resume.
use super::opt::{MODEL_ID, REVISION};
use clap::Args;
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::{parse_json, read_json, write_json},
  Result,
};
use std::{
  collections::BTreeMap,
  fs,
  path::{Path, PathBuf},
  process::Command,
};

#[derive(Args)]
pub struct Download {
  /// Model store containing repositories in owner/name order.
  #[arg(long, default_value = ".cache/models")]
  output: PathBuf,
  /// Print the pinned checkpoint without contacting the Hub.
  #[arg(long)]
  dry_run: bool,
  #[arg(long,default_value_t=4,value_parser=clap::value_parser!(u32).range(1..=80))]
  workers: u32,
  /// Disable Xet transport on installations that require direct HTTPS.
  #[arg(long)]
  http_only: bool,
}

fn select(info: &Value) -> Result<BTreeMap<String, u64>> {
  if info["sha"] != REVISION || info["id"] != MODEL_ID {
    return Err("Unexpected checkpoint repository or revision".into());
  }
  let files = info["siblings"]
    .as_array()
    .ok_or("Missing model file inventory")?;
  let safe = files.iter().any(|f| {
    f["rfilename"]
      .as_str()
      .is_some_and(|p| p.ends_with(".safetensors"))
  });
  let mut result = BTreeMap::new();
  let mut has_weights = false;
  for file in files {
    let name = file["rfilename"].as_str().ok_or("Missing file name")?;
    let weights = if safe {
      name.ends_with(".safetensors")
    } else {
      name.starts_with("pytorch_model") && name.ends_with(".bin")
    };
    if name
      == if safe {
        "pytorch_model.bin.index.json"
      } else {
        "model.safetensors.index.json"
      }
    {
      continue;
    }
    if !weights
      && !matches!(name, "LICENSE" | "README.md")
      && !name.starts_with("LICENSE.")
      && ![".json", ".txt", ".model", ".tiktoken", ".jinja"]
        .iter()
        .any(|suffix| name.ends_with(suffix))
    {
      continue;
    }
    if !specferry_supervise::np101::package::safe_name(name)
      || matches!(name, "download-lock.json" | "download-manifest.json")
    {
      return Err("Invalid checkpoint path".into());
    }
    let size = file["size"]
      .as_u64()
      .filter(|&n| n > 0)
      .ok_or("Expected a positive file size")?;
    if result.insert(name.to_owned(), size).is_some() {
      return Err("Duplicate checkpoint file".into());
    }
    has_weights |= weights;
  }
  if !has_weights
    || !result.contains_key("config.json")
    || !(result.contains_key("tokenizer.json")
      || (result.contains_key("vocab.json") && result.contains_key("merges.txt")))
  {
    return Err("Incomplete model, configuration or tokenizer".into());
  }
  Ok(result)
}

fn verify(dir: &Path, files: &BTreeMap<String, u64>) -> Result<()> {
  for (name, &bytes) in files {
    let path = dir.join(name);
    let meta = path.symlink_metadata()?;
    if !meta.is_file() || meta.len() != bytes {
      return Err(format!("Invalid checkpoint file: {name}").into());
    }
    if name.ends_with(".index.json") {
      let index = read_json(&path)?;
      let weights = index["weight_map"]
        .as_object()
        .ok_or("Missing weight map")?;
      if weights.is_empty()
        || weights
          .values()
          .any(|v| v.as_str().is_none_or(|p| !files.contains_key(p)))
      {
        return Err("Weight index refers to an unselected file".into());
      }
    }
  }
  Ok(())
}

impl Download {
  pub fn run(&self, root: &Path) -> Result<Value> {
    let dir = root.join(&self.output).join(MODEL_ID);
    let lock =
      json!({"repo_id":MODEL_ID,"requested_revision":REVISION,"resolved_revision":REVISION});
    if self.dry_run {
      return Ok(json!({"source":lock,"directory":dir,"preview":true}));
    }
    let url =
      format!("https://huggingface.co/api/models/{MODEL_ID}/revision/{REVISION}?blobs=true");
    let info = Command::new("curl")
      .args([
        "-q",
        "--fail",
        "--silent",
        "--show-error",
        "--location",
        "--proto",
        "=https",
        "--max-time",
        "60",
        &url,
      ])
      .output()?;
    if !info.status.success() {
      return Err("Cannot retrieve the pinned Hub inventory".into());
    }
    let files = select(&parse_json(&info.stdout)?)?;
    let receipt = dir.join("download-manifest.json");
    let source = dir.join("download-lock.json");
    let manifest = json!({"schema_version":2,"source":lock,"files":files});
    if dir.try_exists()? {
      if !dir.symlink_metadata()?.is_dir() || read_json(&source)? != lock {
        return Err("Download directory is not owned by this revision".into());
      }
      if receipt.try_exists()? {
        if read_json(&receipt)? != manifest {
          return Err("Checkpoint inventory changed; use a new destination".into());
        }
        verify(&dir, &files)?;
        return Ok(json!({"source":lock,"directory":dir,"reused":true}));
      }
    } else {
      fs::create_dir_all(dir.parent().ok_or("Invalid checkpoint root")?)?;
      fs::create_dir(&dir)?;
      write_json(&source, &lock)?;
    }
    for name in files.keys() {
      let path = dir.join(name);
      if path.is_symlink() || (path.try_exists()? && !path.is_file()) {
        return Err("Expected regular checkpoint files".into());
      }
    }
    let mut client = Command::new("hf");
    client
      .args(["download", MODEL_ID, "--revision", REVISION, "--local-dir"])
      .arg(&dir)
      .args(["--max-workers", &self.workers.to_string()])
      .args(files.keys())
      .stdout(std::process::Stdio::null());
    if self.http_only {
      client.env("HF_HUB_DISABLE_XET", "1");
    }
    if !client
      .status()
      .map_err(|e| format!("Cannot run the Hugging Face CLI: {e}"))?
      .success()
    {
      return Err("Download interrupted; resume with the same output directory".into());
    }
    verify(&dir, &files)?;
    write_json(&receipt, &manifest)?;
    Ok(json!({"source":lock,"directory":dir,"files":files.len(),"reused":false}))
  }
}

#[test]
fn one_weights_format_and_no_unsafe_file_names() {
  let mut info = json!({"id":MODEL_ID,"sha":REVISION,"siblings":[
    {"rfilename":"config.json","size":1},{"rfilename":"tokenizer.json","size":1},
    {"rfilename":"model.safetensors","size":1},{"rfilename":"pytorch_model.bin","size":1}
  ]});
  let files = select(&info).unwrap();
  assert!(files.contains_key("model.safetensors") && !files.contains_key("pytorch_model.bin"));
  info["siblings"][0]["rfilename"] = json!("../config.json");
  assert!(select(&info).is_err());
}
