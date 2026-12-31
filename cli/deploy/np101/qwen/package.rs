use super::{
  reference,
  request::validate_request,
  weights::{components, sizes, verify},
};
use crate::deploy::{
  np101::identity::{EP_PROFILE, LIBRARIES, SOC_PROFILE},
  publish,
};
use clap::Args;
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::{Entry, Manifest, Sdk, SCHEMA},
  text::np101::{packed, validate_manifest, Metadata, Options, Package, PackageSet},
  Result,
};
use std::{
  collections::BTreeSet,
  fs::{self, File},
  path::{Path, PathBuf},
};

pub(super) type Group = Manifest<Metadata>;
pub(super) type Block = Entry<Metadata>;

#[derive(Debug, Args)]
pub struct Assemble {
  #[arg(long)]
  pub deployment: PathBuf,
  /// Request with reference tokens and all four expected snapshots.
  #[arg(long)]
  pub request: PathBuf,
  /// Single-step DeltaNet package.
  #[arg(long)]
  pub mixers: PathBuf,
  #[arg(long)]
  pub feed_forward: PathBuf,
  /// Separate prefill mixers, required for blocked DeltaNet.
  #[arg(long)]
  pub prefill: Option<PathBuf>,
  #[arg(long)]
  pub output: PathBuf,
  #[arg(long,default_value="soc",value_parser=["soc","ep"])]
  pub target: String,
}

#[derive(Debug, Args)]
pub struct ImportPrefill {
  /// Source-bound VPMN 1.17 prefill package and its mixers.json manifest.
  #[arg(long)]
  pub source: PathBuf,
  #[arg(long)]
  pub deployment: PathBuf,
  /// Matching M1 package with the accepted SDK identity.
  #[arg(long)]
  pub package: PathBuf,
  #[arg(long)]
  pub output: PathBuf,
}

#[derive(Debug, Args)]
pub struct VerifyPackage {
  #[arg(long)]
  pub deployment: PathBuf,
  #[arg(long)]
  pub package: PathBuf,
  #[arg(long)]
  pub request: PathBuf,
  #[arg(long,default_value="soc",value_parser=["soc","ep"])]
  pub target: String,
}

pub(super) fn profile(target: &str) -> Result<&'static str> {
  match target {
    "soc" => Ok(SOC_PROFILE),
    "ep" => Ok(EP_PROFILE),
    _ => Err("Expected Qwen target soc or ep".into()),
  }
}

fn check_sdk(sdk: &Sdk, target: &str) -> Result<()> {
  if sdk.profile != profile(target)?
    || sdk.libraries.len() != LIBRARIES.len()
    || LIBRARIES
      .iter()
      .any(|&name| sdk.libraries.get(name).is_none_or(|&n| n == 0))
  {
    return Err("Mismatched Qwen SDK profile or library inventory".into());
  }
  Ok(())
}

pub(super) fn copy_block(file: &Path, output: &Path, block: &mut Block) -> Result<()> {
  let layer = block.layer.ok_or("Missing Qwen layer")?;
  block.path = format!("{}{:02}.nb", block.role, layer);
  copy_file(file, &output.join(&block.path), block.bytes)
}

fn copy_file(file: &Path, dest: &Path, size: usize) -> Result<()> {
  let mut from = File::open(file)?;
  let mut to = File::create_new(dest)?;
  if std::io::copy(&mut from, &mut to)? != size as u64 {
    return Err(format!("NBG file length changed for {}", file.display()).into());
  }
  to.sync_all()?;
  Ok(())
}

fn copy_group(source: &Path, directory: &Path, kind: Package, mut manifest: Group) -> Result<()> {
  let mut files = BTreeSet::new();
  for (name, size) in packed::attachments(&manifest, source)? {
    let file = source.join(&name);
    copy_file(&file, &directory.join(name), size)?;
    files.insert(file);
  }
  for block in &mut manifest.graphs {
    let path = block.validate(source)?;
    if !files.insert(path.clone()) {
      return Err("Repeated Qwen NBG path".into());
    }
    copy_block(&path, directory, block)?;
  }
  manifest.write(&directory.join(kind.file()))
}

fn validate_graphs(m: &Value, package: &Path, dir: &Path, target: &str) -> Result<Value> {
  let request = validate_request(dir, m, target)?;
  reference::validate(dir, &request)?;
  let c = &request.config;
  let options = request.options;
  let set = PackageSet::read(package, c, options, &request.pack_id, &sizes(m)?, target)?;
  check_sdk(&set.mixers.sdk, target)?;
  let path = package.join("model-id.txt");
  let meta = path.symlink_metadata()?;
  if !meta.is_file() || meta.len() != 33 {
    return Err("Missing or malformed Qwen model publication ID".into());
  }
  let contents = fs::read_to_string(path)?;
  let model_id = contents
    .strip_suffix('\n')
    .filter(|s| specferry_inference::artifacts::valid_id(s))
    .ok_or("Invalid Qwen model publication ID")?;
  let mut files = vec!["model-id.txt".to_owned()];
  let mut add = |kind: Package, group: &Group, prefix: &str| {
    files.push(format!("{prefix}{}", kind.file()));
    for block in &group.graphs {
      files.push(format!("{prefix}{}", block.path));
    }
  };
  add(Package::Mixers, &set.mixers, "");
  add(Package::FeedForward, &set.feed_forward, "");
  if let Some(group) = &set.prefill {
    add(Package::Prefill, group, "prefill/");
    for file in &set.prefill_files {
      files.push(format!("prefill/{file}"));
    }
  }
  Ok(
    json!({"status":"verified","schema_version":SCHEMA,"pack_id":request.pack_id,
    "model_id":model_id,"packed_delta_layers":set.packed_layers,
    "target":target,"capacity":c.capacity,"maximum":request.maximum,"repeats":request.repeats,
    "options":options,"sdk":set.mixers.sdk,"constant_bytes":set.constant_bytes,
    "tensor_bytes":set.tensor_bytes,"constant_limit":options.constant_limit(),"files":files}),
  )
}

pub fn validate_package(
  deployment: &Path,
  package: &Path,
  request: &Path,
  target: &str,
) -> Result<Value> {
  validate_graphs(&verify(deployment)?, package, request, target)
}

impl Assemble {
  pub fn run(&self) -> Result<Value> {
    let m = verify(&self.deployment)?;
    let request = validate_request(&self.request, &m, &self.target)?;
    reference::validate(&self.request, &request)?;
    if (request.options.delta_batch_tokens > 1) != self.prefill.is_some() {
      return Err("Qwen request and prefill package selection differ".into());
    }
    let mut groups = vec![
      (Package::Mixers, self.mixers.as_path()),
      (Package::FeedForward, self.feed_forward.as_path()),
    ];
    if let Some(prefill) = &self.prefill {
      groups.push((Package::Prefill, prefill));
    }
    let weights = sizes(&m)?;
    let mut prepared = vec![];
    for (kind, source) in groups {
      let manifest = Group::read(&source.join(kind.file()))?;
      check_sdk(&manifest.sdk, &self.target)?;
      validate_manifest(
        &manifest,
        kind,
        &request.config,
        request.options,
        &request.pack_id,
        &weights,
        &self.target,
      )?;
      prepared.push((kind, source, manifest));
    }
    if let Some(parent) = self.output.parent() {
      fs::create_dir_all(parent)?;
    }
    publish(&self.output, |stage| {
      for (kind, source, manifest) in prepared {
        let target = if kind == Package::Prefill {
          let subdir = stage.join("prefill");
          fs::create_dir(&subdir)?;
          subdir
        } else {
          stage.to_owned()
        };
        copy_group(source, &target, kind, manifest)?;
      }
      let model_id = crate::deploy::np101::publication_id()?;
      fs::write(stage.join("model-id.txt"), format!("{model_id}\n"))?;
      validate_graphs(&m, stage, &self.request, &self.target)
    })
  }
}

impl ImportPrefill {
  pub fn run(&self) -> Result<Value> {
    let m = verify(&self.deployment)?;
    let id = m["pack_id"]
      .as_str()
      .ok_or("Missing weight pack identifier")?;
    let weights = sizes(&m)?;
    let config = components(&m["text_config"], 128)?;
    let base = Group::read(&self.package.join(Package::Mixers.file()))?;
    let group = Group::read(&self.source.join(Package::Prefill.file()))?;
    let rows = group.graphs[0].metadata.batch_tokens;
    if !matches!(rows, 16 | 32) || base.sdk != group.sdk {
      return Err("Expected matching SoC M1 and M16 or mixed-width prefill SDKs".into());
    }
    check_sdk(&group.sdk, "soc")?;
    let options = Options::preparation(&json!({"state_commit":"ffn","delta_batch_tokens":rows,
      "ffn_batch_tokens":rows,"kv_write_mode":"mapped","decoder_layout":"fused-attention-norm"}))?;
    for (kind, root, manifest) in [
      (Package::Mixers, &self.package, &base),
      (Package::Prefill, &self.source, &group),
    ] {
      validate_manifest(manifest, kind, &config, options, id, &weights, "soc")?;
      for block in &manifest.graphs {
        let path = block.validate(root)?;
        if kind == Package::Prefill {
          if block.graph_version != [1, 1, 35] {
            return Err("Unsupported Qwen resident prefill binary".into());
          }
          packed::check_binary(block, &path)?;
        }
      }
    }
    if let Some(parent) = self.output.parent() {
      fs::create_dir_all(parent)?;
    }
    publish(&self.output, |stage| {
      copy_group(&self.source, stage, Package::Prefill, group)?;
      Ok(
        json!({"status":"imported","pack_id":id,"capacity":128,"delta_batch_tokens":rows,
        "attention_batch_tokens":16,"output":self.output}),
      )
    })
  }
}
