use super::{compiler, graph::GraphSpec, model_config, verify_export, weight_sizes};
use crate::deploy::{
  np101::{
    compiled::{jobs, length, BINARY},
    identity::{EP_PROFILE, SOC_PROFILE},
    sdk,
  },
  onnx, publish,
};
use clap::{Args, ValueEnum};
use onnx_protobuf::{GraphProto, ModelProto, ValueInfoProto};
use rayon::prelude::*;
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::{self, read_json, write_json, Dtype, Sdk},
  opt_plan::{source_weights, Entry, KvUpdate, Manifest},
  Result,
};
use std::{
  fs,
  path::{Path, PathBuf},
};

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
enum Scope {
  Fullgraph,
  Decoders,
  FfnFinish,
}

impl Scope {
  fn name(self) -> &'static str {
    match self {
      Self::Fullgraph => "fullgraph",
      Self::Decoders => "decoders",
      Self::FfnFinish => "ffn-finish",
    }
  }
}

fn parse_update(value: &str) -> std::result::Result<KvUpdate, String> {
  serde_json::from_value(json!(value)).map_err(|e| e.to_string())
}
pub(super) fn parse_cache(value: &str) -> std::result::Result<Dtype, String> {
  match value {
    "F16" => Ok(Dtype::F16),
    "F32" => Ok(Dtype::F32),
    _ => Err("Expected F16 or F32".into()),
  }
}

#[derive(Debug, Args)]
pub struct ExportGraphs {
  #[arg(long)]
  deployment: PathBuf,
  /// New export directory. Failed converter stages and their logs are retained.
  #[arg(
    long,
    required_unless_present = "validate_only",
    conflicts_with = "validate_only"
  )]
  output: Option<PathBuf>,
  /// Build and validate ONNX graphs in memory without saving or invoking vendor tools.
  #[arg(long)]
  validate_only: bool,
  #[arg(long, value_enum)]
  scope: Scope,
  #[arg(long)]
  capacity: usize,
  /// scatter, select or narrow-select. Only narrow-select publishes current slots.
  #[arg(long,default_value="scatter",value_parser=parse_update)]
  kv_update: KvUpdate,
  #[arg(long,default_value="F32",value_parser=parse_cache)]
  cache_dtype: Dtype,
  /// Include aligned M16 stages as well as the M1 decode graph.
  #[arg(long)]
  prefill: bool,
  /// Fullgraph M16 layers that use separately constructed FFNs, starting at zero.
  #[arg(long, requires = "prefill")]
  ordinary_layers: Option<usize>,
  /// Include QKV and output NBGs with FFN finish.
  #[arg(long)]
  projections: bool,
  /// Include the tied vocabulary head with FFN finish.
  #[arg(long)]
  head: bool,
  /// Supplying a local vendor rootfs enables isolated NBG compilation.
  #[arg(long,requires_all=["sdk_libraries","target"],conflicts_with="validate_only")]
  rootfs: Option<PathBuf>,
  /// Limit concurrent vendor converter processes.
  #[arg(long, requires = "rootfs")]
  jobs: Option<usize>,
  #[arg(long, requires = "rootfs")]
  sdk_libraries: Option<PathBuf>,
  #[arg(long,requires="rootfs",value_parser=["np101-ep","np101-soc"])]
  target: Option<String>,
}

#[derive(Debug, Args)]
pub struct Package {
  #[arg(long)]
  deployment: PathBuf,
  #[arg(long)]
  exports: PathBuf,
  #[arg(long)]
  output: PathBuf,
  #[arg(long)]
  sdk_libraries: PathBuf,
}

#[derive(Debug, Args)]
pub struct VerifyPackage {
  #[arg(long)]
  deployment: PathBuf,
  #[arg(long)]
  package: PathBuf,
  #[arg(long)]
  sdk_libraries: PathBuf,
}

impl ExportGraphs {
  fn specs(&self) -> Result<Vec<GraphSpec>> {
    let full = self.scope == Scope::Fullgraph;
    let ffn = self.scope == Scope::FfnFinish;
    let ordinary = self.ordinary_layers.unwrap_or(19);
    if !matches!(self.capacity, 64 | 128 | 256 | 512)
      || (!full && (self.capacity == 512 || self.kv_update == KvUpdate::NarrowSelect))
      || (self.cache_dtype == Dtype::F16 && (!full || self.kv_update != KvUpdate::NarrowSelect))
      || (ffn && self.kv_update != KvUpdate::Scatter)
      || (self.prefill && !full && (!ffn || !self.head || !matches!(self.capacity, 64 | 256)))
      || (self.ordinary_layers.is_some() && (!full || !self.prefill || ordinary > 24))
      || (!ffn && (self.projections || self.head))
    {
      return Err("Incompatible OPT scope, KV contract, capacity or prefill settings".into());
    }
    let mut graphs = Vec::new();
    let mut push = |role: &str, layer: Option<usize>| {
      graphs.push(GraphSpec {
        role: role.into(),
        layer,
        capacity: self.capacity,
        cache: self.cache_dtype,
        update: self.kv_update,
      });
    };
    match self.scope {
      Scope::Fullgraph => {
        push("fullgraph", None);
        if self.prefill {
          for i in 0..24 {
            let role = if i < ordinary {
              "prefill-attention"
            } else {
              "prefill-decoder"
            };
            push(role, Some(i));
          }
        }
      }
      Scope::Decoders => {
        for i in 0..24 {
          push("decoder", Some(i));
        }
      }
      Scope::FfnFinish => {
        for i in 0..24 {
          push("ffn-finish", Some(i));
          if self.projections {
            push("qkv", Some(i));
            push("out", Some(i));
          }
          if self.prefill && i >= 4 {
            push("prefill-ffn", Some(i));
          }
        }
        if self.head {
          push("head", None);
        }
      }
    }
    Ok(graphs)
  }

  fn sdk(&self) -> Result<Option<Sdk>> {
    match (self.target.as_deref(), &self.sdk_libraries, &self.rootfs) {
      (None, None, None) => Ok(None),
      (Some(target), Some(dir), Some(_)) => {
        let profile = match target {
          "np101-ep" => EP_PROFILE,
          "np101-soc" => SOC_PROFILE,
          _ => return Err("Unsupported OPT target".into()),
        };
        Ok(Some(sdk(profile, dir)?))
      }
      _ => Err("NBG compilation requires rootfs, SDK libraries and target".into()),
    }
  }

  pub fn run(&self) -> Result<Value> {
    let specs = self.specs()?;
    let sdk = self.sdk()?;
    let manifest = verify_export(&self.deployment)?;
    let id = manifest["pack_id"].as_str().ok_or("Missing OPT pack ID")?;
    let weights = weight_sizes(&manifest)?;
    if let Some(output) = &self.output {
      if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
      }
      fs::create_dir(output)?;
    }
    let pool = self.rootfs.as_ref().map(|_| jobs(self.jobs)).transpose()?;
    let mut nodes = 0;
    let mut payload = 0;
    // Process one graph at a time. The full model alone contains over 630 MiB
    // of initializers, which never need to coexist with its entire M16 chain.
    for spec in &specs {
      let model = spec.build(&self.deployment, &manifest)?;
      let graph = model.graph.as_ref().ok_or("Empty OPT graph")?;
      let mut constants = graph
        .initializer
        .iter()
        .map(|v| v.raw_data.len())
        .sum::<usize>();
      if spec.role == "ffn-finish" {
        constants += 8192;
      }
      payload += constants;
      nodes += graph.node.len();
      let Some(output) = &self.output else {
        continue;
      };
      let dir = output.join(spec.name());
      fs::create_dir(&dir)?;
      let path = dir.join("model.onnx");
      onnx::save(&model, &path)?;
      let sources = source_weights(&spec.role, spec.layer, &weights)?;
      let mut source = json!({"schema_version":artifacts::SCHEMA,"spec":spec,"pack_id":id,
        "sources":sources,"onnx_bytes":length(&path)?,"constant_bytes":constants});
      if self.scope == Scope::FfnFinish {
        source["probe"] = super::probe::check(spec, graph, &self.deployment, &manifest, &dir)?;
      }
      write_json(&dir.join("source.json"), &source)?;
    }
    let kind = self.scope.name();
    let status = if self.validate_only {
      "validated"
    } else if sdk.is_some() {
      "compiled"
    } else {
      "exported"
    };
    let summary = json!({"schema_version":artifacts::SCHEMA,"kind":kind,"status":status,
      "graphs":specs.len(),"nodes":nodes,"capacity":self.capacity,"pack_id":id,
      "constant_payload_bound":payload,"hardware_execution_proven":false});
    if let Some(output) = &self.output {
      if let (Some(sdk), Some(root), Some(pool)) = (sdk, &self.rootfs, pool) {
        let compile = |spec: &GraphSpec| -> Result<Entry> {
          let dir = output.join(spec.name());
          let source = read_json(&dir.join("source.json"))?;
          compiler::compile(root, &dir, spec)?;
          let entry = compiler::audit(&dir, spec, &port_names(spec)?, &source, &weights)?;
          write_json(&dir.join("artifact.json"), &entry)?;
          Ok(entry)
        };
        let exported = pool.install(|| {
          specs
            .par_iter()
            .map(|s| compile(s).map_err(|e| format!("{}: {e}", s.name())))
            .collect::<std::result::Result<Vec<_>, String>>()
        })?;
        let package = Manifest {
          schema_version: artifacts::SCHEMA,
          pack_id: id.into(),
          kind: kind.into(),
          capacity: self.capacity,
          graphs: exported,
          sdk,
        };
        package.validate(output, &model_config(self.capacity)?, id, &weights)?;
        package.write(&output.join("manifest.json"))?;
      }
      write_json(&output.join("export.json"), &summary)?;
    }
    Ok(summary)
  }
}

// Recheck generated wrapper bindings using the semantic names from the current
// contract. Reading hundreds of megabytes of ONNX initializers is unnecessary.
fn port_names(spec: &GraphSpec) -> Result<ModelProto> {
  let (inputs, outputs) = spec.ports()?;
  let name = |p: artifacts::Port| ValueInfoProto {
    name: p.name,
    ..Default::default()
  };
  let graph = GraphProto {
    input: inputs.into_iter().map(name).collect(),
    output: outputs.into_iter().map(name).collect(),
    ..Default::default()
  };
  Ok(ModelProto {
    graph: Some(graph).into(),
    ..Default::default()
  })
}

pub fn verify_package(root: &Path, deployment: &Value, libraries: &Path) -> Result<Manifest> {
  let package = Manifest::open(root)?;
  let id = deployment["pack_id"]
    .as_str()
    .ok_or("Missing OPT pack ID")?;
  let model = model_config(package.capacity)?;
  package.validate(root, &model, id, &weight_sizes(deployment)?)?;
  let profile = package.sdk.profile.as_str();
  if !matches!(profile, EP_PROFILE | SOC_PROFILE) || package.sdk != sdk(profile, libraries)? {
    return Err("OPT package SDK profile or library lengths differ".into());
  }
  Ok(package)
}

fn summary(root: &Path, m: &Manifest) -> Value {
  json!({"status":"verified","kind":m.kind,"path":root,"pack_id":m.pack_id,
    "capacity":m.capacity,"graphs":m.graphs.len(),"sdk":m.sdk,
    "constant_bytes":m.graphs.iter().map(|e|e.constant_bytes).sum::<usize>()})
}

impl VerifyPackage {
  pub fn run(&self) -> Result<Value> {
    let deployment = verify_export(&self.deployment)?;
    let package = verify_package(&self.package, &deployment, &self.sdk_libraries)?;
    Ok(summary(&self.package, &package))
  }
}

impl Package {
  pub fn run(&self) -> Result<Value> {
    let deployment = verify_export(&self.deployment)?;
    let weights = weight_sizes(&deployment)?;
    let mut package = verify_package(&self.exports, &deployment, &self.sdk_libraries)?;
    let cache = package
      .graph("fullgraph", None)
      .and_then(|e| e.metadata.cache_dtype)
      .unwrap_or(Dtype::F32);
    if let Some(parent) = self.output.parent() {
      fs::create_dir_all(parent)?;
    }
    publish(&self.output, |stage| {
      for entry in &mut package.graphs {
        let source = entry.validate(&self.exports)?;
        let dir = source
          .parent()
          .and_then(Path::parent)
          .ok_or("Invalid OPT export directory")?;
        let metadata = read_json(&dir.join("source.json"))?;
        let spec: GraphSpec = serde_json::from_value(metadata["spec"].clone())?;
        if metadata["schema_version"] != artifacts::SCHEMA
          || metadata["pack_id"] != package.pack_id
          || spec.role != entry.role
          || spec.layer != entry.layer
          || spec.capacity != package.capacity
          || spec.cache != cache
          || entry.path != format!("{}/{}", spec.name(), BINARY)
        {
          return Err("OPT source record differs from its compiled package".into());
        }
        let checked = compiler::audit(dir, &spec, &port_names(&spec)?, &metadata, &weights)?;
        let record = read_json(&dir.join("artifact.json"))?;
        if json!(checked) != record || json!(entry) != record {
          return Err(format!("Compiled OPT artifact changed: {}", entry.path).into());
        }
        entry.path = format!("{}.nb", spec.name());
        if fs::copy(source, stage.join(&entry.path))? != entry.bytes as u64 {
          return Err(format!("Truncated OPT binary {}", entry.path).into());
        }
      }
      package.write(&stage.join("manifest.json"))?;
      let checked = verify_package(stage, &deployment, &self.sdk_libraries)?;
      Ok(summary(&self.output, &checked))
    })
  }
}
