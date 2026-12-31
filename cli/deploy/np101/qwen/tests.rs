use super::{package::Block, weights::components};
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::{Dtype, Manifest, Sdk, SCHEMA},
  text::np101::{
    ports, sources, validate_entry, weight_specs, Metadata, Mixer, Options, Package, PackageSet,
  },
  Result,
};
use std::collections::BTreeMap;

pub(super) fn config() -> Value {
  let layers: Vec<_> = (0..24)
    .map(|i| {
      if i % 4 == 3 {
        "full_attention"
      } else {
        "linear_attention"
      }
    })
    .collect();
  json!({
    "vocab_size":248320,"num_hidden_layers":24,"tie_word_embeddings":true,
    "attn_output_gate":true,"attention_bias":false,"hidden_act":"silu",
    "rope_parameters":{"rope_type":"default","partial_rotary_factor":0.25,"rope_theta":10000000},
    "hidden_size":1024,"intermediate_size":3584,"num_attention_heads":8,
    "num_key_value_heads":2,"head_dim":256,"rms_norm_eps":1e-6,"linear_num_key_heads":16,
    "linear_num_value_heads":16,"linear_key_head_dim":128,"linear_value_head_dim":128,
    "linear_conv_kernel_dim":4,"layer_types":layers
  })
}

fn inventory() -> Result<BTreeMap<String, usize>> {
  Ok(
    weight_specs(&components(&config(), 128)?)?
      .into_iter()
      .map(|port| {
        let bytes =
          port.shape.iter().product::<usize>() * if port.dtype == Dtype::F32 { 4 } else { 2 };
        (port.name, bytes)
      })
      .collect(),
  )
}

fn block(
  weights: &BTreeMap<String, usize>,
  role: &str,
  layer: usize,
  rows: usize,
) -> Result<Block> {
  let (inputs, outputs) = ports(role, rows)?;
  let normalized = role != "ffn";
  let sources = sources(weights, role, layer, normalized)?;
  Ok(Block {
    role: role.into(),
    layer: Some(layer),
    path: format!("{role}{layer}.nb"),
    bytes: 1,
    graph_version: [1, 1, 35],
    constant_bytes: sources.values().sum(),
    sources,
    input_order: (0..inputs.len()).collect(),
    output_order: (0..outputs.len()).collect(),
    inputs,
    outputs,
    metadata: Metadata {
      implementation: Default::default(),
      includes_input_norm: normalized,
      batch_tokens: rows,
      outer_product: (role == "delta").then(|| "multiply".into()),
      joint_state_reads: (role == "delta").then_some(true),
    },
  })
}

#[test]
fn compiled_ffn_orders_and_attention_precision_are_semantic() -> Result<()> {
  let weights = inventory()?;
  for rows in [1, 4, 8, 16, 32] {
    let mut graph = block(&weights, "ffn", 0, rows)?;
    let check = |g: &Block| validate_entry(g, 0, "ffn", rows, &weights, true);
    graph.inputs.swap(0, 1);
    assert!(check(&graph).is_err());
    graph.input_order.swap(0, 1);
    check(&graph)?;
    let mut altered = graph.clone();
    altered.outputs[0].shape[1] = 2;
    assert!(check(&altered).is_err());
    altered = graph.clone();
    altered.inputs[0].dtype = Dtype::F32;
    assert!(check(&altered).is_err());
    graph.metadata.batch_tokens = if rows == 1 { 8 } else { 1 };
    assert!(check(&graph).is_err());
  }
  let graph = block(&weights, "attention", 3, 16)?;
  let check = |g: &Block| validate_entry(g, 3, "attention", 16, &weights, true);
  check(&graph)?;
  for index in [3, 4, 5] {
    let mut changed = graph.clone();
    if index == 5 {
      changed.inputs[index].dtype = Dtype::F16;
    } else {
      changed.inputs[index].shape[1] = 64;
    }
    assert!(check(&changed).is_err());
  }
  Ok(())
}

#[test]
fn extended_payload_is_available_only_to_the_requested_mixer() -> Result<()> {
  let m1 = Options::preparation(&json!({}))?;
  assert_eq!(m1.constant_limit(), 1 << 30);
  for (width, ffn, limit) in [
    (1, 8, 1024),
    (8, 8, 1408),
    (16, 8, 1472),
    (16, 16, 1472),
    (32, 32, 1472),
  ] {
    let options = Options::preparation(&json!({"delta_batch_tokens":width,
      "ffn_batch_tokens":ffn,"kv_write_mode":"mapped","state_commit":"ffn",
      "decoder_layout":"fused-attention-norm"}))?;
    assert_eq!(options.constant_limit(), limit << 20);
    assert!(options.validate("soc", Some(64)).is_err());
    assert_eq!(options.validate("soc", Some(512)).is_ok(), width < 16);
  }
  Ok(())
}

#[test]
fn mixed_package_requires_distinct_files_and_checked_m1_and_prefill_budgets() -> Result<()> {
  use std::fs;
  let staging = tempfile::tempdir()?;
  let root = staging.path();
  let c = components(&config(), 128)?;
  let weights = inventory()?;
  let options = Options::preparation(&json!({"delta_batch_tokens":32,
    "ffn_batch_tokens":32,"kv_write_mode":"mapped","state_commit":"ffn",
    "decoder_layout":"fused-attention-norm"}))?;
  let id = "1234567890abcdef1234567890abcdef";
  let make = |kind: Package| -> Result<Manifest<Metadata>> {
    let mut graphs = vec![];
    for (i, &mixer) in c.layer_types.iter().enumerate() {
      let (role, width) = match (kind, mixer) {
        (Package::Mixers, Mixer::Delta) => ("delta", 1),
        (Package::Mixers, Mixer::Attention) => continue,
        (Package::FeedForward, _) => ("ffn", options.ffn_width(mixer)),
        (Package::Prefill, Mixer::Delta) => ("delta", 32),
        (Package::Prefill, Mixer::Attention) => ("attention", 16),
      };
      graphs.push(block(&weights, role, i, width)?);
    }
    Ok(Manifest {
      schema_version: SCHEMA,
      pack_id: id.into(),
      kind: kind.kind().into(),
      capacity: 128,
      sdk: Sdk {
        profile: "fixture".into(),
        libraries: BTreeMap::new(),
      },
      graphs,
    })
  };
  let mut expected = 0;
  for kind in [Package::Mixers, Package::FeedForward, Package::Prefill] {
    let group = make(kind)?;
    let dir = if kind == Package::Prefill {
      root.join("prefill")
    } else {
      root.to_owned()
    };
    fs::create_dir_all(&dir)?;
    for entry in &group.graphs {
      fs::write(dir.join(&entry.path), [0])?;
      expected += entry.constant_bytes;
    }
    group.write(&dir.join(kind.file()))?;
  }
  let read = || PackageSet::read(root, &c, options, id, &weights, "soc");
  let set = read()?;
  assert_eq!(set.constant_bytes, expected);
  assert!(expected > 1 << 30 && expected <= options.constant_limit());
  assert!(set.tensor_bytes < 1 << 30);
  let path = root.join(Package::Mixers.file());
  let reject = |change: &dyn Fn(&mut Block)| -> Result<()> {
    let mut manifest = set.mixers.clone();
    change(&mut manifest.graphs[0]);
    fs::write(&path, serde_json::to_vec(&manifest)?)?;
    assert!(read().is_err());
    Ok(())
  };
  reject(&|g| g.constant_bytes += 1 << 28)?;
  reject(&|g| g.sources.clear())?;
  fs::write(root.join("model-id.txt"), [0])?;
  reject(&|g| g.path = "model-id.txt".into())?;
  fs::write(path, serde_json::to_vec(&set.mixers)?)?;
  fs::write(root.join("prefill/attention3.nb"), [])?;
  assert!(read().is_err());
  Ok(())
}

#[test]
fn packed_prefill_requires_the_whole_m32_contract() -> Result<()> {
  use specferry_inference::text::np101::{packed, Implementation};
  let weights = inventory()?;
  let mut graph = block(&weights, "delta", 0, 32)?;
  graph.metadata.implementation = Implementation::Packed { output_bytes: 1 };
  graph.constant_bytes = packed::CONSTANT_BYTES;
  let check = |b: &Block, soc| validate_entry(b, 0, "delta", 32, &weights, soc);
  check(&graph, true)?;
  assert!(check(&graph, false).is_err());
  let mut swapped = graph.clone();
  swapped.inputs.swap(0, 1);
  swapped.input_order.swap(0, 1);
  assert!(check(&swapped, true).is_err());
  graph.constant_bytes -= packed::PRODUCTS_BYTES;
  assert!(check(&graph, true).is_err());
  Ok(())
}

#[test]
fn packed_prefill_rejects_swapped_same_shape_gates_and_missing_state_graph() -> Result<()> {
  use specferry_inference::text::np101::{packed, Implementation};
  let dir = tempfile::tempdir()?;
  let path = dir.path().join("projection.nb");
  let mut graph = block(&inventory()?, "delta", 0, 32)?;
  graph.metadata.implementation = Implementation::Packed { output_bytes: 1 };
  let mut bytes = vec![0u8; 512 + 116 * 5];
  bytes[..8].copy_from_slice(b"VPMN\x11\0\x01\0");
  bytes[84] = 1;
  bytes[88] = 4;
  let names = [
    "input[0]",
    "uid_7_out_0",
    "uid_6_out_0",
    "uid_5_out_0",
    "uid_4_out_0",
  ];
  for (i, (&slot, name)) in packed::PROJECTION.iter().zip(names).enumerate() {
    let offset = 512 + 116 * i;
    bytes[offset] = 2;
    for (j, &dimension) in packed::SLOTS[slot].1.iter().enumerate() {
      let at = offset + 4 * (j + 1);
      bytes[at..at + 4].copy_from_slice(&(dimension as u32).to_le_bytes());
    }
    bytes[offset + 28] = 1;
    bytes[offset + 52..offset + 52 + name.len()].copy_from_slice(name.as_bytes());
  }
  std::fs::write(&path, &bytes)?;
  packed::check_binary(&graph, &path)?;
  bytes.swap(512 + 116 + 56, 512 + 232 + 56);
  std::fs::write(&path, &bytes)?;
  assert!(packed::check_binary(&graph, &path).is_err());
  let m = Manifest {
    schema_version: SCHEMA,
    pack_id: "1234567890abcdef1234567890abcdef".into(),
    kind: Package::Prefill.kind().into(),
    capacity: 128,
    sdk: Sdk {
      profile: "fixture".into(),
      libraries: BTreeMap::new(),
    },
    graphs: vec![graph],
  };
  assert!(packed::attachments(&m, dir.path()).is_err());
  Ok(())
}
