//! Resolve the text decoder only. Read individual rows directly from the local shard.
use super::{Family, Layer};
use crate::deploy::weights::header;
use rayon::prelude::*;
use serde_json::{json, Value};
use specferry_inference::text::{Qwen35, E4B_PLE_WIDTH, GEMMA4_12B, GEMMA4_E4B};
use specferry_inference::{artifacts::read_json, Result};
use std::{
  collections::BTreeMap,
  fs::{self, File},
  os::unix::fs::FileExt,
  path::Path,
};

pub(super) struct Architecture {
  pub config: Value,
  pub profile: Value,
  pub family: Family,
  pub width: usize,
  pub mlp: usize,
  pub queries: usize,
  pub vocabulary: usize,
  pub eps: f32,
}

pub(super) fn positive(config: &Value, key: &str) -> Result<usize> {
  config[key]
    .as_u64()
    .filter(|v| (1..=1_048_576).contains(v))
    .map(|v| v as usize)
    .ok_or_else(|| format!("Invalid decoder dimension {key}").into())
}

impl Architecture {
  pub fn read(root: &Path) -> Result<Self> {
    let raw = read_json(&root.join("config.json"))?;
    let mut config = raw.get("text_config").unwrap_or(&raw).clone();
    if !config.is_object() {
      return Err("Invalid text model configuration".into());
    }
    if config.get("tie_word_embeddings").is_none() {
      if let Some(tied) = raw.get("tie_word_embeddings") {
        config["tie_word_embeddings"] = tied.clone();
      }
    }
    Self::new(config)
  }

  pub fn new(mut config: Value) -> Result<Self> {
    let model = config["model_type"]
      .as_str()
      .ok_or("Missing text model type")?;
    let unified = model == "gemma4_unified_text";
    let gemma = unified || model == "gemma4_text";
    let defaults = if gemma {
      json!({"num_kv_shared_layers":0,"enable_moe_block":false,
      "max_position_embeddings":if unified {262144}else{131072},
      "vocab_size":GEMMA4_E4B.vocabulary,"num_attention_heads":8,"intermediate_size":9216,
      "hidden_size_per_layer_input":if unified {0}else{E4B_PLE_WIDTH},
      "attention_k_eq_v":false,"hidden_activation":"gelu_pytorch_tanh",
      "sliding_window":if unified {1024}else{512},"tie_word_embeddings":true,
      "rms_norm_eps":1e-6,"eos_token_id":1})
    } else if model == "qwen3_5_text" {
      let qwen = Qwen35::from_hidden(positive(&config, "hidden_size")?)?;
      json!({"hidden_act":"silu","tie_word_embeddings":false,"rms_norm_eps":1e-6,
        "max_position_embeddings":32768,"vocab_size":qwen.family.dimensions().vocabulary,
        "num_attention_heads":qwen.queries,"num_key_value_heads":qwen.kv_heads,
        "intermediate_size":qwen.intermediate,"linear_num_key_heads":Qwen35::KEY_HEADS,
        "linear_num_value_heads":qwen.value_heads,"linear_key_head_dim":Qwen35::HEAD_WIDTH,
        "linear_value_head_dim":Qwen35::HEAD_WIDTH,"linear_conv_kernel_dim":Qwen35::TAPS})
    } else {
      return Err("Unsupported RK1828 dense text checkpoint".into());
    };
    for (name, value) in defaults.as_object().unwrap() {
      if config.get(name).is_none() {
        config[name] = value.clone();
      }
    }
    if config["attention_bias"] == true
      || config["use_bidirectional_attention"] == "all"
      || (gemma && config["hidden_activation"] != "gelu_pytorch_tanh")
      || (!gemma && config["hidden_act"] != "silu")
      || (!gemma && config["attn_output_gate"] == false)
    {
      return Err("Unsupported dense text attention or activation".into());
    }
    if config["layer_types"].is_null() {
      let count = positive(&config, "num_hidden_layers")?;
      if count > GEMMA4_12B.layers {
        return Err("Unexpected number of dense layers".into());
      }
      let period = if gemma {
        6
      } else if config.get("full_attention_interval").is_some() {
        positive(&config, "full_attention_interval")?
      } else {
        4
      };
      let other = if gemma {
        "sliding_attention"
      } else {
        "linear_attention"
      };
      config["layer_types"] = json!((1..=count)
        .map(|i| if i % period == 0 {
          "full_attention"
        } else {
          other
        })
        .collect::<Vec<_>>());
    }
    let family = super::identify(&config)?;
    let profile = super::describe_checkpoint(&config, family)?;
    let width = family.dimensions().hidden;
    let queries = positive(&config, "num_attention_heads")?;
    let mlp = positive(&config, "intermediate_size")?;
    let vocabulary = positive(&config, "vocab_size")?;
    if family == Family::E4b
      && config.get("vocab_size_per_layer_input").is_some()
      && positive(&config, "vocab_size_per_layer_input")? != vocabulary
    {
      return Err("Unsupported per-layer input vocabulary".into());
    }
    let eps = config["rms_norm_eps"]
      .as_f64()
      .ok_or("Missing RMS epsilon")? as f32;
    if !eps.is_finite() || eps <= 0. || queries > 128 || mlp > 65536 {
      return Err("Unsupported dense text geometry".into());
    }
    for index in 0..family.dimensions().layers {
      let layer = family.layer(index)?;
      if layer.heads == 0 {
        continue;
      }
      let global = gemma && layer.kind == "full_attention";
      let width_key = if global {
        "global_head_dim"
      } else {
        "head_dim"
      };
      let heads_key = if global
        && config["attention_k_eq_v"] == true
        && config["num_global_key_value_heads"].is_number()
      {
        "num_global_key_value_heads"
      } else {
        "num_key_value_heads"
      };
      let overrides = &config["per_layer_config"][index.to_string()];
      let axis = |key: &str, base: &str, default: usize| {
        overrides
          .get(key)
          .or_else(|| config.get(base))
          .and_then(Value::as_u64)
          .unwrap_or(default as u64) as usize
      };
      if queries % layer.heads != 0
        || axis("head_dim", width_key, if global { 512 } else { 256 }) != layer.width
        || axis("num_key_value_heads", heads_key, 4) != layer.heads
      {
        return Err(format!("Dense attention head layout differs at layer {index}").into());
      }
    }
    Ok(Self {
      config,
      profile,
      family,
      width,
      mlp,
      queries,
      vocabulary,
      eps,
    })
  }

  pub fn ple(&self) -> usize {
    if self.family == Family::E4b {
      E4B_PLE_WIDTH
    } else {
      0
    }
  }
  pub fn values_from_keys(&self, layer: &Layer) -> bool {
    layer.kind == "full_attention" && self.config["attention_k_eq_v"] == true
  }
  pub fn rotary(&self, layer: &Layer) -> Result<Rotary> {
    let all = &self.config["rope_parameters"];
    let params = if self.family.qwen() {
      all.clone()
    } else if !all.is_null() {
      all[layer.kind].clone()
    } else if layer.kind == "sliding_attention" {
      json!({"rope_type":"default","rope_theta":10000})
    } else {
      json!({"rope_type":"proportional","rope_theta":1000000,"partial_rotary_factor":0.25})
    };
    Rotary::new(&params, layer.width)
  }

  pub fn layer_shapes(&self, index: usize) -> Result<Shapes> {
    let spec = self.family.layer(index)?;
    let h = self.width;
    let mut out = Shapes::new();
    let mut put = |name: &str, shape: &[usize]| {
      out.insert(name.to_owned(), shape.to_owned());
    };
    let qwen = self.family.qwen();
    let mlp = if self.config["use_double_wide_mlp"] == true && index != spec.owner {
      2 * self.mlp
    } else {
      self.mlp
    };
    for norm in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
      put(norm, &[h]);
    }
    put("mlp.gate_proj.weight", &[mlp, h]);
    put("mlp.up_proj.weight", &[mlp, h]);
    put("mlp.down_proj.weight", &[h, mlp]);
    if spec.heads == 0 {
      let heads = positive(&self.config, "linear_num_value_heads")?;
      let value = Qwen35::HEAD_WIDTH * heads;
      let channels = 2 * Qwen35::KEY_HEADS * Qwen35::HEAD_WIDTH + value;
      put("linear_attn.in_proj_qkv.weight", &[channels, h]);
      put("linear_attn.in_proj_z.weight", &[value, h]);
      for x in [
        "linear_attn.in_proj_a.weight",
        "linear_attn.in_proj_b.weight",
      ] {
        put(x, &[heads, h]);
      }
      put("linear_attn.out_proj.weight", &[h, value]);
      put("linear_attn.dt_bias", &[heads]);
      put("linear_attn.A_log", &[heads]);
      put("linear_attn.conv1d.weight", &[channels, 1, Qwen35::TAPS]);
      put("linear_attn.norm.weight", &[Qwen35::HEAD_WIDTH]);
      return Ok(out);
    }
    let q = spec.width * self.queries;
    let kv = spec.width * spec.heads;
    put(
      "self_attn.q_proj.weight",
      &[if qwen { 2 * q } else { q }, h],
    );
    put("self_attn.q_norm.weight", &[spec.width]);
    put("self_attn.o_proj.weight", &[h, q]);
    if index == spec.owner {
      put("self_attn.k_proj.weight", &[kv, h]);
      if !self.values_from_keys(&spec) {
        put("self_attn.v_proj.weight", &[kv, h]);
      }
      put("self_attn.k_norm.weight", &[spec.width]);
    }
    if !qwen {
      put("pre_feedforward_layernorm.weight", &[h]);
      put("post_feedforward_layernorm.weight", &[h]);
      put("layer_scalar", &[1]);
      if self.ple() != 0 {
        put("per_layer_input_gate.weight", &[self.ple(), h]);
        put("per_layer_projection.weight", &[h, self.ple()]);
        put("post_per_layer_input_norm.weight", &[h]);
      }
      if self.family == Family::Moe {
        for key in [
          "post_feedforward_layernorm_1.weight",
          "post_feedforward_layernorm_2.weight",
          "pre_feedforward_layernorm_2.weight",
          "router.scale",
        ] {
          put(key, &[h]);
        }
        put("router.proj.weight", &[64, h]);
        put("router.per_expert_scale", &[64]);
        put("experts.gate_up_proj", &[64, 1408, h]);
        put("experts.down_proj", &[64, h, 704]);
      }
    }
    Ok(out)
  }

  pub fn model_shapes(&self) -> Result<Shapes> {
    let mut model = Shapes::new();
    let table = vec![self.vocabulary, self.width];
    model.insert("model.embed_tokens.weight".into(), table.clone());
    model.insert("lm_head.weight".into(), table);
    model.insert("model.norm.weight".into(), vec![self.width]);
    if self.ple() > 0 {
      let features = self.ple() * self.family.dimensions().layers;
      model.insert(
        "model.embed_tokens_per_layer.weight".into(),
        vec![self.vocabulary, features],
      );
      model.insert(
        "model.per_layer_model_projection.weight".into(),
        vec![features, self.width],
      );
      model.insert(
        "model.per_layer_projection_norm.weight".into(),
        vec![self.ple()],
      );
    }
    for i in 0..self.family.dimensions().layers {
      for (name, shape) in self.layer_shapes(i)? {
        model.insert(format!("model.layers.{i}.{name}"), shape);
      }
    }
    Ok(model)
  }
}

pub(super) type Shapes = BTreeMap<String, Vec<usize>>;

pub(super) struct Rotary(pub Vec<f32>);

impl Rotary {
  fn new(params: &Value, width: usize) -> Result<Self> {
    let theta = params["rope_theta"].as_f64().ok_or("Missing RoPE theta")? as f32;
    let factor = params["factor"].as_f64().unwrap_or(1.) as f32;
    let fraction = params["partial_rotary_factor"].as_f64().unwrap_or(1.);
    let angles = (width as f64 * fraction * 0.5) as usize;
    let proportional = match params["rope_type"].as_str() {
      Some("default") if factor == 1. => false,
      Some("proportional") => true,
      _ => return Err("Unsupported RK1828 rotary policy".into()),
    };
    if !theta.is_finite()
      || theta <= 0.
      || !factor.is_finite()
      || factor <= 0.
      || angles == 0
      || angles > width / 2
      || fraction > 1.
    {
      return Err("Invalid RoPE dimensions or scaling".into());
    }
    let dim = if proportional { width } else { 2 * angles };
    let frequencies = (0..dim / 2)
      .map(|i| {
        if i < angles {
          1. / theta.powf((2 * i) as f32 / dim as f32) / factor
        } else {
          0.
        }
      })
      .collect();
    Ok(Self(frequencies))
  }
  pub fn width(&self) -> usize {
    2 * self.0.len()
  }
  pub fn row(&self, position: usize) -> Vec<f32> {
    let mut row = Vec::with_capacity(2 * self.width());
    for sine in [false, true] {
      for &f in &self.0 {
        let t = position as f32 * f;
        row.push(if sine { t.sin() } else { t.cos() });
      }
      row.extend_from_within(row.len() - self.0.len()..);
    }
    row
  }
}

struct Record {
  file: usize,
  offset: u64,
  shape: Vec<usize>,
  dtype: String,
}

pub(super) struct Checkpoint {
  files: Vec<File>,
  data: BTreeMap<String, Record>,
}

impl Checkpoint {
  pub fn open(root: &Path, fixture: Option<&Path>) -> Result<Self> {
    let mut paths = vec![];
    if let Some(path) = fixture {
      paths.push(path.to_owned());
    } else {
      for entry in fs::read_dir(root)? {
        let path = entry?.path();
        if path.extension().is_some_and(|s| s == "safetensors") {
          paths.push(path);
        }
      }
      paths.sort();
    }
    let mut files = vec![];
    let mut data = BTreeMap::new();
    for path in paths {
      let mut file = File::open(path)?;
      let (base, meta) = header(&mut file)?;
      for (key, info) in meta.tensors() {
        let name = if fixture.is_some() || key == "lm_head.weight" {
          key.as_str()
        } else if let Some(key) = key.strip_prefix("model.language_model.") {
          key
        } else {
          continue;
        };
        let record = Record {
          file: files.len(),
          offset: base + info.data_offsets.0 as u64,
          shape: info.shape.clone(),
          dtype: format!("{:?}", info.dtype),
        };
        if data.insert(name.to_string(), record).is_some() {
          return Err(format!("Duplicate checkpoint tensor {name}").into());
        }
      }
      files.push(file);
    }
    if data.is_empty() {
      return Err("No text checkpoint tensors".into());
    }
    Ok(Self { files, data })
  }

  fn find(&self, name: &str) -> Result<&Record> {
    self
      .data
      .get(name)
      .ok_or_else(|| format!("Missing text tensor {name}").into())
  }

  pub fn require(&self, name: &str, shape: &[usize]) -> Result<()> {
    if self.find(name)?.shape != shape {
      return Err(format!("Wrong checkpoint tensor shape for {name}, expected {shape:?}").into());
    }
    Ok(())
  }

  pub fn table(&self, name: &str, shape: [usize; 2], out: &Path) -> Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    self.require(name, &shape)?;
    let r = self.find(name)?;
    if r.dtype != "BF16" {
      return Err("Expected BF16 embedding table".into());
    }
    let bytes = (shape[0] * shape[1] * 2) as u64;
    let mut input = self.files[r.file].try_clone()?;
    input.seek(SeekFrom::Start(r.offset))?;
    if std::io::copy(&mut input.take(bytes), &mut File::create_new(out)?)? != bytes {
      return Err("Incomplete embedding table".into());
    }
    Ok(())
  }

  pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    self.require(name, shape)?;
    self.slice(name, 0, shape.iter().product())
  }

  pub fn row(&self, name: &str, index: usize, width: usize) -> Result<Vec<f32>> {
    let shape = &self.find(name)?.shape;
    if shape.len() != 2 || shape[1] != width || index >= shape[0] {
      return Err(format!("Invalid embedding row {index} of {name}").into());
    }
    self.slice(name, index * width, width)
  }

  pub fn slice(&self, name: &str, begin: usize, count: usize) -> Result<Vec<f32>> {
    let r = self.find(name)?;
    let length = r.shape.iter().product::<usize>();
    if count == 0 || begin > length || count > length - begin {
      return Err("Tensor range exceeds shard".into());
    }
    let width = match r.dtype.as_str() {
      "BF16" | "F16" => 2,
      "F32" => 4,
      _ => return Err(format!("Unsupported dense tensor type for {name}").into()),
    };
    let file = &self.files[r.file];
    let mut out = vec![0f32; count];
    out
      .par_chunks_mut(1 << 17)
      .enumerate()
      .try_for_each(|(i, chunk)| -> std::io::Result<()> {
        let offset = (begin + (i << 17)) * width;
        let mut raw = vec![0; chunk.len() * width];
        file.read_exact_at(&mut raw, r.offset + offset as u64)?;
        for (dst, word) in chunk.iter_mut().zip(raw.chunks_exact(width)) {
          *dst = match r.dtype.as_str() {
            "BF16" => half::bf16::from_le_bytes(word.try_into().unwrap()).to_f32(),
            "F16" => half::f16::from_le_bytes(word.try_into().unwrap()).to_f32(),
            _ => f32::from_le_bytes(word.try_into().unwrap()),
          };
        }
        Ok(())
      })?;
    if out.par_iter().with_min_len(65536).any(|x| !x.is_finite()) {
      return Err(format!("Nonfinite checkpoint weight {name}").into());
    }
    Ok(out)
  }
}
