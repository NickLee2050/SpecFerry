//! Export independent layers in separate working directories; publish only audited graph groups.
use super::{
  graphs,
  package::{copy_block, profile, Block, Group},
  weights::{components, sizes, verify},
};
use crate::deploy::{
  np101::{compiled, sdk},
  onnx, publish,
};
use clap::{Args, ValueEnum};
use onnx_protobuf::{attribute_proto::AttributeType, Message, ModelProto};
use rayon::prelude::*;
use regex::Regex;
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::{write_json, Sdk, SCHEMA},
  text::np101::{
    sources, validate_entry, validate_manifest, Components, Metadata, Mixer, Options, Package,
    LAYERS,
  },
  Result,
};
use std::{
  collections::BTreeMap,
  fs,
  path::{Path, PathBuf},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Part {
  Mixer,
  FeedForward,
}

#[derive(Debug, Args)]
pub struct ExportGraphs {
  #[arg(long)]
  pub deployment: PathBuf,
  /// New directory for ONNX graphs and converter logs. Keep failures for diagnosis.
  #[arg(long)]
  pub output: PathBuf,
  /// Run the isolated vendor compiler when supplied. Otherwise export ONNX only.
  #[arg(long, requires = "sdk_dir")]
  pub rootfs: Option<PathBuf>,
  /// Target SDK identity for compiled graphs.
  #[arg(long, requires = "rootfs")]
  pub sdk_dir: Option<PathBuf>,
  #[arg(long,default_value="soc",value_parser=["soc","ep"])]
  pub target: String,
  #[arg(long, default_value_t = 128)]
  pub capacity: usize,
  #[arg(long, value_enum, default_value = "mixer")]
  part: Part,
  #[arg(long, default_value_t = 1)]
  pub batch_tokens: usize,
  /// One zero-based layer for diagnostics. The default is layer 0.
  #[arg(long, conflicts_with = "all_layers")]
  pub layer: Option<usize>,
  #[arg(long)]
  pub all_layers: bool,
  /// DeltaNet update. SoC and all prefill graphs require multiply.
  #[arg(long,value_parser=["matmul","multiply"])]
  pub outer_product: Option<String>,
  /// Include input normalization in EP M1 mixers. SoC and prefill always include it.
  #[arg(long)]
  pub fuse_input_norm: bool,
  /// Read the recurrent state once for K and Q. Required by blocked prefill.
  #[arg(long)]
  pub joint_state_reads: bool,
  /// Directory containing an already validated M1 mixer package.
  #[arg(long,requires_all=["all_layers","rootfs"])]
  pub reuse_first_layer: Option<PathBuf>,
  /// Publish a complete group of audited NBGs outside the build directory.
  #[arg(long,requires_all=["rootfs","all_layers"])]
  pub package_output: Option<PathBuf>,
  /// Limit concurrent layer builds, each in its own converter process.
  #[arg(long)]
  pub jobs: Option<usize>,
}

struct Source<'a> {
  deployment: &'a Path,
  config: Components,
  manifest: &'a Value,
  sizes: BTreeMap<String, usize>,
  pack_id: &'a str,
  sdk: Option<Sdk>,
}

impl ExportGraphs {
  fn group(&self) -> Package {
    match (self.part, self.batch_tokens) {
      (Part::FeedForward, _) => Package::FeedForward,
      (Part::Mixer, 1) => Package::Mixers,
      (Part::Mixer, _) => Package::Prefill,
    }
  }

  fn plan(&self) -> Result<Options> {
    let rows = self.batch_tokens;
    if self.jobs == Some(0) {
      return Err("Expected a positive layer worker count".into());
    }
    if self.part == Part::FeedForward {
      if self.outer_product.is_some() || self.fuse_input_norm || self.joint_state_reads {
        return Err("DeltaNet controls require --part mixer".into());
      }
      if rows == 4 && self.package_output.is_some() {
        return Err("M4 FFN graphs are for diagnostics only".into());
      }
    } else if self.outer_product.as_deref() == Some("matmul") && (self.target == "soc" || rows > 1)
    {
      return Err("SoC and blocked mixers require a multiply outer product".into());
    }
    if self.reuse_first_layer.is_some() && self.group() != Package::Mixers {
      return Err("Layer zero reuse is limited to single-step mixers".into());
    }
    let options = if rows == 1 || (rows == 4 && self.part == Part::FeedForward) {
      if self.target == "soc" {
        Options::preparation(&json!({}))?
      } else {
        Options::default()
      }
    } else {
      let delta = if self.part == Part::Mixer || rows == 32 {
        rows
      } else {
        1
      };
      Options::preparation(&json!({"state_commit":"ffn","kv_write_mode":"mapped",
        "decoder_layout":"fused-attention-norm","ffn_batch_tokens":rows,
        "delta_batch_tokens":delta}))?
    };
    options.validate(&self.target, Some(self.capacity))?;
    Ok(options)
  }

  fn metadata(&self, c: &Components, layer: usize) -> Result<(&'static str, Metadata)> {
    let mixer = c.mixer(layer)?;
    let attention = mixer == Mixer::Attention;
    let rows = if self.batch_tokens == 32 && attention {
      16
    } else {
      self.batch_tokens
    };
    let role = if self.part == Part::FeedForward {
      "ffn"
    } else if attention {
      if rows != 16 {
        return Err("Compiled Qwen attention requires M16".into());
      }
      "attention"
    } else {
      "delta"
    };
    let fused = self.target == "soc" || rows > 1;
    let outer = if fused {
      "multiply"
    } else {
      self.outer_product.as_deref().unwrap_or("matmul")
    };
    Ok((
      role,
      Metadata {
        implementation: Default::default(),
        batch_tokens: rows,
        includes_input_norm: role != "ffn" && (fused || self.fuse_input_norm),
        outer_product: (role == "delta").then(|| outer.to_owned()),
        joint_state_reads: (role == "delta").then_some(rows > 1 || self.joint_state_reads),
      },
    ))
  }

  fn export_layer(&self, src: &Source, layer: usize) -> Result<Option<(PathBuf, Block)>> {
    let (role, meta) = self.metadata(&src.config, layer)?;
    let required = sources(&src.sizes, role, layer, meta.includes_input_norm)?;
    let rows = meta.batch_tokens;
    let dir = self.output.join(format!("layer{layer}"));
    fs::create_dir(&dir)?;
    if let Some(root) = self.reuse_first_layer.as_ref().filter(|_| layer == 0) {
      let group = Group::read(&root.join(Package::Mixers.file()))?;
      let mut block = group
        .graphs
        .into_iter()
        .next()
        .ok_or("Missing first mixer")?;
      if Some(&group.sdk) != src.sdk.as_ref()
        || group.pack_id != src.pack_id
        || group.capacity != self.capacity
        || group.kind != self.group().kind()
        || block.metadata != meta
      {
        return Err("The existing first layer belongs to a different deployment".into());
      }
      validate_entry(&block, layer, role, rows, &src.sizes, self.target == "soc")?;
      let original = block.validate(root)?;
      copy_block(&original, &dir, &mut block)?;
      write_json(&dir.join("artifact.json"), &block)?;
      return Ok(Some((dir, block)));
    }
    let mut g = onnx::Graph::new(src.deployment, src.manifest)?;
    match role {
      "ffn" => graphs::ffn(&mut g, layer, &src.config, rows)?,
      "attention" => graphs::attention(&mut g, layer, &src.config)?,
      _ => graphs::delta(&mut g, layer, &src.config, &meta)?,
    }
    if g.sources != required {
      return Err(format!("Incomplete ONNX source set at layer {layer}").into());
    }
    let mut model = g.finish(&format!("Qwen {rows}-token {role}"))?;
    preserve_zero_attributes(&mut model);
    let path = dir.join("model.onnx");
    onnx::save(&model, &path)?;
    let bytes = compiled::length(&path)?;
    let source = json!({"schema_version":SCHEMA,"layer":layer,"role":role,
      "pack_id":src.pack_id,"capacity":self.capacity,"target":self.target,
      "metadata":meta,"sources":required,"model_bytes":bytes,"sdk":src.sdk});
    write_json(&dir.join("source.json"), &source)?;
    let Some(root) = &self.rootfs else {
      return Ok(None);
    };
    compiled::compile_model(root, &dir)?;
    audit_precision(&dir)?;
    let binary = dir.join(compiled::BINARY);
    let bytes = compiled::length(&binary)?;
    let constant_bytes = bytes.max(compiled::length(&dir.join("model.data"))?);
    let (wrapper, aliases) = wrapper_names(&model, role, rows);
    let (inputs, mut outputs) = compiled::compiled_ports(&dir, &wrapper)?;
    for port in &mut outputs.ports {
      if let Some(name) = aliases.get(&port.name) {
        port.name.clone_from(name);
      }
    }
    let block = Block {
      role: role.to_owned(),
      layer: Some(layer),
      path: compiled::BINARY.into(),
      bytes,
      constant_bytes,
      graph_version: compiled::version(&dir)?,
      sources: required,
      inputs: inputs.ports,
      outputs: outputs.ports,
      input_order: inputs.order,
      output_order: outputs.order,
      metadata: meta,
    };
    validate_entry(&block, layer, role, rows, &src.sizes, self.target == "soc")?;
    block.validate(&dir)?;
    write_json(&dir.join("artifact.json"), &block)?;
    Ok(Some((dir, block)))
  }

  pub fn run(&self) -> Result<Value> {
    let options = self.plan()?;
    let m = verify(&self.deployment)?;
    let profile = profile(&self.target)?;
    let source = Source {
      deployment: &self.deployment,
      config: components(&m["text_config"], self.capacity)?,
      manifest: &m,
      sizes: sizes(&m)?,
      pack_id: m["pack_id"].as_str().ok_or("Missing pack ID")?,
      sdk: self
        .sdk_dir
        .as_deref()
        .map(|dir| sdk(profile, dir))
        .transpose()?,
    };
    let layers: Vec<_> = if self.all_layers {
      (0..LAYERS)
        .filter(|&layer| {
          self.part == Part::FeedForward
            || options.attention_prefill()
            || source.config.layer_types[layer] == Mixer::Delta
        })
        .collect()
    } else {
      vec![self.layer.unwrap_or_default()]
    };
    for &layer in &layers {
      self.metadata(&source.config, layer)?;
    }
    if let Some(parent) = self.output.parent() {
      fs::create_dir_all(parent)?;
    }
    fs::create_dir(&self.output)?;
    let pool = compiled::jobs(self.jobs)?;
    let jobs = pool.current_num_threads().min(layers.len());
    let blocks = pool.install(|| {
      layers
        .par_iter()
        .map(|&layer| {
          self
            .export_layer(&source, layer)
            .map_err(|e| format!("Qwen layer {layer}: {e}"))
        })
        .collect::<std::result::Result<Vec<_>, String>>()
    })?;
    if let Some(output) = &self.package_output {
      let kind = self.group();
      let mut group = Group {
        schema_version: SCHEMA,
        pack_id: source.pack_id.to_owned(),
        kind: kind.kind().into(),
        capacity: self.capacity,
        sdk: source.sdk.ok_or("Missing SDK identity")?,
        graphs: vec![],
      };
      if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
      }
      publish(output, |stage| {
        for built in blocks {
          let (root, mut block) = built.ok_or("Expected a compiled Qwen graph")?;
          let binary = block.validate(&root)?;
          copy_block(&binary, stage, &mut block)?;
          group.graphs.push(block);
        }
        validate_manifest(
          &group,
          kind,
          &source.config,
          options,
          source.pack_id,
          &source.sizes,
          &self.target,
        )?;
        group.write(&stage.join(kind.file()))
      })?;
    }
    let status = if self.rootfs.is_some() {
      "compiled"
    } else {
      "exported"
    };
    Ok(
      json!({"status":status,"pack_id":source.pack_id,"layers":layers,"jobs":jobs,
      "output":self.output,"package":self.package_output,"hardware_execution_proven":false}),
    )
  }
}

// Pegasus checks attribute presence. onnx-protobuf 0.2.3 omits zero scalars,
// so emit the missing AttributeProto.f (2) and .i (3) fields explicitly.
fn preserve_zero_attributes(model: &mut ModelProto) {
  for node in &mut model.graph.mut_or_insert_default().node {
    for attr in &mut node.attribute {
      match attr.type_.enum_value() {
        Ok(AttributeType::FLOAT) if attr.f == 0.0 => {
          let bits = attr.f.to_bits();
          attr.mut_unknown_fields().add_fixed32(2, bits);
        }
        Ok(AttributeType::INT) if attr.i == 0 => attr.mut_unknown_fields().add_varint(3, 0),
        _ => {}
      }
    }
  }
}

fn wrapper_names(
  model: &ModelProto,
  role: &str,
  rows: usize,
) -> (ModelProto, BTreeMap<String, String>) {
  let mut wrapper = ModelProto::new();
  let graph = wrapper.graph.mut_or_insert_default();
  graph.input.clone_from(&model.graph.input);
  graph.output.clone_from(&model.graph.output);
  // For unrolled state tensors the generated wrapper uses the final producer's name.
  let mut aliases = BTreeMap::new();
  for port in &mut graph.output {
    if role == "delta"
      && rows > 1
      && matches!(
        port.name.as_str(),
        "present_recurrent" | "present_convolution"
      )
    {
      let public = port.name.clone();
      port.name = format!("step{:02}.{public}", rows - 1);
      aliases.insert(port.name.clone(), public);
    }
    if port.name == "out_proj_product" {
      aliases.insert(port.name.clone(), "output".to_owned());
    }
  }
  (wrapper, aliases)
}

fn audit_precision(dir: &Path) -> Result<()> {
  let text = fs::read_to_string(dir.join("export_model/vnn_network.c"))?;
  let definitions = Regex::new(concat!(
    r"(?s)/\*\s*@([^*]+):(?:out0|data)\s*\*/.*?",
    r"NEW_(?:VIRTUAL|NORM|CONST)_TENSOR\([^;]*VSI_NN_TYPE_(\w+)"
  ))?;
  let wide = Regex::new(concat!(
    r"_fp32|present_recurrent|",
    r"(?:input|query|key)_norm_(?:squares|variance|regularized|root|normalized|scaled)"
  ))?;
  let mut found = false;
  for row in definitions.captures_iter(&text) {
    if wide.is_match(&row[1]) {
      found = true;
      if &row[2] != "FLOAT32" {
        return Err(format!("Compiler narrowed {}", &row[1]).into());
      }
    }
  }
  if !found {
    return Err("No required FP32 stage found in the compiled Qwen graph".into());
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn wrapper_names_are_only_for_port_resolution() {
    let mut model = ModelProto::new();
    let p = onnx_protobuf::ValueInfoProto {
      name: "present_recurrent".into(),
      ..Default::default()
    };
    model.graph.mut_or_insert_default().output.push(p);
    for (rows, name) in [
      (1, "present_recurrent"),
      (8, "step07.present_recurrent"),
      (16, "step15.present_recurrent"),
      (32, "step31.present_recurrent"),
    ] {
      let (public, _) = wrapper_names(&model, "delta", rows);
      assert_eq!(public.graph.output[0].name, name);
      assert_eq!(model.graph.output[0].name, "present_recurrent");
    }
  }

  #[test]
  fn compiler_must_preserve_normalization_and_state_precision() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let export = dir.path().join("export_model");
    fs::create_dir(&export)?;
    for dtype in ["FLOAT32", "FLOAT16"] {
      let text = format!(
        "/* @present_recurrent:out0 */\nNEW_VIRTUAL_TENSOR(0, attr, VSI_NN_TYPE_FLOAT32);\n\
        /* @ReduceMean_input_norm_variance_1:out0 */\n\
        NEW_VIRTUAL_TENSOR(1, attr, VSI_NN_TYPE_{dtype});\n\
        /* @Cast_input_normalized_2:out0 */\nNEW_VIRTUAL_TENSOR(2, attr, VSI_NN_TYPE_FLOAT16);"
      );
      fs::write(export.join("vnn_network.c"), text)?;
      assert_eq!(audit_precision(dir.path()).is_ok(), dtype == "FLOAT32");
    }
    Ok(())
  }
}
