use super::*;
use crate::artifacts::{Sdk, SCHEMA};
use std::fs;

fn model() -> ModelConfig {
  ModelConfig {
    schema_version: MODEL_SCHEMA,
    decoder: Config {
      hidden: 1024,
      intermediate: 4096,
      heads: 16,
      layers: 24,
      capacity: 256,
      epsilon: 1e-5,
    },
    embedding: 512,
    vocabulary: 50272,
    positions: 2048,
    position_offset: 2,
    block_rows: 4096,
    bos: 2,
    eos: 2,
    pad: 1,
  }
}

#[test]
fn invalid_dimensions_selection_and_ids_fail_before_model_creation() -> Result<()> {
  let m = model();
  let d = m.decoder;
  m.validate()?;
  assert_eq!(d.head_dim(), 64);
  assert!(d.prefix(24).is_err());
  for selection in [&[][..], &[0, 0], &[24]] {
    assert!(d.check_selection(selection).is_err());
  }
  for bad in [
    Config { hidden: 63, ..d },
    Config { heads: 0, ..d },
    Config {
      capacity: 2049,
      ..d
    },
    Config {
      intermediate: 4097,
      ..d
    },
    Config {
      epsilon: f32::NAN,
      ..d
    },
    Config { epsilon: 0.0, ..d },
    Config {
      hidden: usize::MAX,
      heads: 1,
      ..d
    },
  ] {
    assert!(bad.validate().is_err(), "{bad:?}");
  }
  for bad in [
    ModelConfig {
      position_offset: 0,
      ..m
    },
    ModelConfig {
      positions: 255,
      ..m
    },
    ModelConfig { block_rows: 0, ..m },
    ModelConfig { bos: 50272, ..m },
    ModelConfig { pad: 2, ..m },
    ModelConfig {
      schema_version: 1,
      ..m
    },
  ] {
    assert!(bad.validate().is_err(), "{bad:?}");
  }
  m.validate_token(0)?;
  m.validate_token(50271)?;
  assert!(m.validate_token(50272).is_err());
  assert!(m.validate_token(u32::MAX).is_err());
  let mut json = serde_json::to_value(m)?;
  json["decoder"]["hidden"] = true.into();
  assert!(serde_json::from_value::<ModelConfig>(json).is_err());
  let dir = tempfile::tempdir()?;
  for positional in [
    serde_json::json!([MODEL_SCHEMA, d]),
    serde_json::json!({"schema_version": MODEL_SCHEMA, "decoder": [1024,4096,16,24,256,1e-5]}),
  ] {
    fs::write(
      dir.path().join("components.json"),
      serde_json::to_vec(&positional)?,
    )?;
    assert!(Config::open(dir.path()).is_err());
  }
  Ok(())
}

fn mapped() -> GraphOptions {
  GraphOptions {
    pack_id: "1234567890abcdef1234567890abcdef".into(),
    variant: Variant::CompiledFullgraph,
    package: Some("model".into()),
    block: 16,
    prefill_head: PrefillHead::LastToken,
    kv_transfer: KvTransfer::MappedSlot,
    max_new_tokens: 16,
    readback: Readback::Kv,
    readback_transport: Transport::Mapped,
    cache_first_layer: 24,
    cache_last_layer: 24,
    ..Default::default()
  }
}

#[test]
fn accepted_c256_request_reserves_m1_and_does_not_consume_final_prediction() -> Result<()> {
  // Token IDs and counts from the 2026-11-12 SoC OPT acceptance record.
  let dir = tempfile::tempdir()?;
  let write = |name: &str, bytes: &[u8]| fs::write(dir.path().join(name), bytes);
  write("model.json", &serde_json::to_vec(&model())?)?;
  write(
    "requests.txt",
    b"2 133 2866 5707 1357 10 92 6318 59 5 750 9 11730 4 18394 64 5393\n",
  )?;
  write(
    "expected.txt",
    b"5 750 9 11730 31 5 419 360 9 5 3034 7 452 4 50118 50118\n",
  )?;
  let o = mapped();
  o.validate(&model())?;
  let chunks = o.prompt_chunks(17, 0)?;
  assert_eq!(chunks, [(0, 16), (16, 1)]);
  assert_eq!(
    o.prompt_chunks(16, 0)?,
    (0..16).map(|i| (i, 1)).collect::<Vec<_>>()
  );
  assert!(o.prompt_chunks(16, 1).is_err());
  let mut settings = serde_json::to_value(&o)?;
  settings["schema_version"] = 2.into();
  write("run-options.json", &serde_json::to_vec(&settings)?)?;
  let request = GraphRequest::open(dir.path())?;
  let length = request.requests[0].len();
  let returned = request.expected[0].len();
  assert_eq!((length, returned), (17, 16));
  assert_eq!(length + returned - 1, 32);
  assert_eq!(chunks.len() + returned - 1, 17);
  write("expected.txt", b"11\n13\n")?;
  assert!(GraphRequest::open(dir.path()).is_err());
  write("expected.txt", b"50272\n")?;
  assert!(GraphRequest::open(dir.path()).is_err());
  Ok(())
}

#[test]
fn reuse_requires_the_previous_prompt_and_all_predictions_before_execution() -> Result<()> {
  let dir = tempfile::tempdir()?;
  let write = |name: &str, bytes: &[u8]| fs::write(dir.path().join(name), bytes);
  write("model.json", &serde_json::to_vec(&model())?)?;
  write("expected.txt", b"4 5\n7 2\n")?;
  let mut settings = serde_json::json!({
    "schema_version":MODEL_SCHEMA, "pack_id":mapped().pack_id,
    "history_mode":"reuse", "max_new_tokens":2
  });
  write("run-options.json", &serde_json::to_vec(&settings)?)?;
  for next in ["2 3 4 5", "2 3 4 5 6"] {
    write("requests.txt", format!("2 3\n{next}\n").as_bytes())?;
    GraphRequest::open(dir.path())?;
  }
  for next in ["2 3 4", "2 3 4 6", "2 6"] {
    write("requests.txt", format!("2 3\n{next}\n").as_bytes())?;
    assert!(GraphRequest::open(dir.path()).is_err());
  }
  settings["history_mode"] = "reset".into();
  write("run-options.json", &serde_json::to_vec(&settings)?)?;
  GraphRequest::open(dir.path())?;
  Ok(())
}

#[test]
fn incompatible_mode_and_unknown_options_are_rejected() -> Result<()> {
  let m = model();
  GraphOptions::default().validate(&m)?;
  for bad in [
    GraphOptions {
      history_mode: HistoryMode::Reuse,
      ..mapped()
    },
    GraphOptions {
      prefill_head: PrefillHead::EveryToken,
      ..mapped()
    },
    GraphOptions {
      kv_transfer: KvTransfer::DeviceCopy,
      ..mapped()
    },
    GraphOptions {
      block: 8,
      ..mapped()
    },
    GraphOptions {
      benchmark: true,
      ..mapped()
    },
    GraphOptions {
      cache_first_layer: 0,
      ..mapped()
    },
    GraphOptions {
      package: Some("../model".into()),
      ..mapped()
    },
    GraphOptions {
      package: Some("/model".into()),
      ..mapped()
    },
    GraphOptions {
      projection_backend: Projection::Nbg,
      ..mapped()
    },
  ] {
    assert!(bad.validate(&m).is_err(), "{bad:?}");
  }
  assert!(serde_json::from_str::<GraphOptions>(r#"{"unknown":true}"#).is_err());
  assert!(serde_json::from_str::<GraphOptions>(r#"{"seed":10}"#).is_err());
  Ok(())
}

#[test]
fn package_binds_source_inventory_precision_ports_and_file_length() -> Result<()> {
  let m = model();
  let root = tempfile::tempdir()?;
  let mut shapes = m.io_shapes();
  for layer in 0..m.decoder.layers {
    shapes.extend(m.decoder.layer_shapes(layer)?);
  }
  let weights = shapes
    .into_iter()
    .map(|(name, shape)| (name, shape.iter().product::<usize>() * 2))
    .collect::<BTreeMap<_, _>>();
  let (mut inputs, outputs) = expected_ports("fullgraph", 256, Dtype::F16, true)?;
  assert_eq!((inputs.len(), outputs.len()), (52, 50));
  inputs.swap(4, 5);
  let mut input_order: Vec<_> = (0..52).collect();
  input_order.swap(4, 5);
  let graph = Entry {
    role: "fullgraph".into(),
    layer: None,
    path: "model.nb".into(),
    bytes: 4,
    graph_version: [1, 1, 35],
    constant_bytes: OPT_CONSTANT_LIMIT,
    inputs,
    outputs,
    input_order,
    output_order: (0..50).collect(),
    sources: weights.clone(),
    metadata: Metadata {
      cache_dtype: Some(Dtype::F16),
      kv_update: Some(KvUpdate::NarrowSelect),
    },
  };
  let pack_id = "1234567890abcdef1234567890abcdef";
  let manifest = Manifest {
    schema_version: SCHEMA,
    pack_id: pack_id.into(),
    kind: "fullgraph".into(),
    capacity: 256,
    sdk: Sdk {
      profile: "test".into(),
      libraries: BTreeMap::new(),
    },
    graphs: vec![graph],
  };
  fs::write(root.path().join("model.nb"), b"data")?;
  manifest.write(&root.path().join("manifest.json"))?;
  let manifest = Manifest::open(root.path())?;
  let validate = |item: &Manifest| item.validate(root.path(), &m, pack_id, &weights);
  validate(&manifest)?;
  assert!(manifest.resolve(&mapped()).is_err());
  for change in [
    (|g: &mut Entry| g.input_order.swap(4, 5)) as fn(&mut Entry),
    |g| g.input_order[1] = 0,
    |g| g.metadata.cache_dtype = None,
    |g| g.metadata.kv_update = Some(KvUpdate::Select),
    |g| g.outputs[2].dtype = Dtype::F32,
    |g| g.outputs[2].shape[1] = 256,
    |g| g.sources.clear(),
    |g| g.constant_bytes = 5,
    |g| g.path = "../model.nb".into(),
  ] {
    let mut bad = manifest.clone();
    change(&mut bad.graphs[0]);
    assert!(validate(&bad).is_err());
  }
  assert!(expected_ports("decoder", 256, Dtype::F32, true).is_err());
  assert!(expected_ports("fullgraph", 256, Dtype::F16, false).is_err());
  fs::write(root.path().join("model.nb"), b"dat")?;
  assert!(validate(&manifest).is_err());
  Ok(())
}
