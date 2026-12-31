use super::{
  checkpoint::{Architecture, Checkpoint},
  network::Network,
  Family,
};
use crate::deploy::rk1828::packed;
use serde_json::json;
use specferry_inference::Result;
use std::{collections::BTreeMap, fs};

// Keep actual rotary/cache widths, reduce only projection dimensions in graph fixtures.
fn fixture(family: Family) -> Architecture {
  let qwen = family.qwen();
  let mut config = json!({"linear_num_value_heads":if family==Family::Qwen {32}else{16},
    "attention_k_eq_v":matches!(family,Family::Moe|Family::Unified)});
  if qwen {
    config["rope_parameters"] = json!({"rope_type":"default","rope_theta":1e7,
      "partial_rotary_factor":0.25});
  }
  Architecture {
    family,
    width: 4,
    mlp: 8,
    queries: if qwen { 4 } else { 8 },
    eps: 1e-6,
    vocabulary: 32,
    config,
    profile: json!({}),
  }
}

#[test]
fn static_attention_layers_pass_shape_checks_for_supported_layouts() -> Result<()> {
  for (family, index, packed, rows) in [
    (Family::QwenSmall, 3, false, 1),
    (Family::Qwen, 3, true, 8),
    (Family::E4b, 0, false, 16),
    (Family::E4b, 28, true, 48),
    (Family::Unified, 5, true, 128),
    (Family::Moe, 5, true, 8),
  ] {
    let c = fixture(family);
    let w = c
      .layer_shapes(index)?
      .into_iter()
      .map(|(name, s)| (name, vec![0.5; s.iter().product()]))
      .collect();
    let mut model = Network::new(&c, &w, rows).attention(index, 512, packed)?;
    assert_eq!(model.graph.output.len(), if packed { 1 } else { 3 });
    if family == Family::Unified {
      let features = c.width + 1024 + 512;
      let mut shapes = json!([
        [[1, 1, features], [1, 2, 511, 512]],
        [[1, 128, features], [1, 2, 384, 512]]
      ]);
      let mut invalid = model.clone();
      packed::dynamic(&mut model, &shapes)?;
      assert_eq!(
        model.graph.output[0].type_.tensor_type().shape.dim[1].dim_param(),
        "rows"
      );
      shapes[0][1][2] = json!(510);
      assert!(packed::dynamic(&mut invalid, &shapes).is_err());
    }
  }
  Ok(())
}

#[test]
fn qwen_delta_and_gemma_io_follow_native_output_order() -> Result<()> {
  for family in [Family::Qwen, Family::QwenSmall] {
    let c = fixture(family);
    let w = c
      .layer_shapes(0)?
      .into_iter()
      .map(|(name, s)| (name, vec![0.; s.iter().product()]))
      .collect();
    for input in [true, false] {
      let model = Network::new(&c, &w, 16).delta(input)?;
      assert_eq!(model.graph.input.len(), if input { 1 } else { 2 });
    }
  }
  let c = fixture(Family::E4b);
  let params = BTreeMap::from([
    ("norm.weight".into(), vec![1.; 4]),
    (
      "per_layer_model_projection.weight".into(),
      vec![1.; 42 * 256 * 4],
    ),
    ("per_layer_projection_norm.weight".into(), vec![1.; 256]),
  ]);
  for rows in [1, 16] {
    let model = Network::new(&c, &params, rows).ple()?;
    let output = &model.graph.output[0];
    assert_eq!(
      output.type_.tensor_type().shape.dim.len(),
      if rows == 1 { 4 } else { 3 }
    );
  }
  let model = Network::new(&c, &params, 1).head(&[0.; 32])?;
  assert_eq!(model.graph.output[0].name, "logits");
  Ok(())
}

#[test]
fn checkpoint_rejects_missing_or_nonfinite_rows_and_duplicate_names() -> Result<()> {
  let dir = tempfile::tempdir()?;
  let file = dir.path().join("model.safetensors");
  let meta = json!({"model.language_model.embed_tokens.weight":{
    "dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}})
  .to_string();
  let mut raw = (meta.len() as u64).to_le_bytes().to_vec();
  raw.extend(meta.as_bytes());
  raw.extend([0, 0, 128, 63, 0, 0, 128, 127]);
  fs::write(&file, &raw)?;
  let ck = Checkpoint::open(dir.path(), None)?;
  assert_eq!(ck.row("embed_tokens.weight", 0, 2)?, [0., 1.]);
  assert!(ck.row("embed_tokens.weight", 1, 2).is_err());
  assert!(ck.row("embed_tokens.weight", 2, 2).is_err());
  fs::write(dir.path().join("other.safetensors"), raw)?;
  assert!(Checkpoint::open(dir.path(), None).is_err());
  Ok(())
}

#[test]
fn packed_ports_keep_distinct_fields_and_producer_kv_order() -> Result<()> {
  for (family, index) in [
    (Family::Unified, 0),
    (Family::Unified, 5),
    (Family::E4b, 1),
    (Family::E4b, 28),
    (Family::E4b, 29),
  ] {
    let c = fixture(family);
    let spec = family.layer(index)?;
    let w = c
      .layer_shapes(index)?
      .into_iter()
      .map(|(name, s)| (name, vec![0.5; s.iter().product()]))
      .collect();
    let model = Network::new(&c, &w, 16).attention(index, 512, true)?;
    let graph = &model.graph;
    assert_eq!(graph.input[0].name, "bundle");
    assert_eq!(graph.input[1].name, "history");
    let control = |name: &str| -> i64 {
      let bytes = &graph
        .initializer
        .iter()
        .find(|i| i.name == name)
        .unwrap()
        .raw_data;
      i64::from_le_bytes(bytes.as_slice().try_into().unwrap())
    };
    let mut start = 0;
    for (field, n) in [
      ("hidden", c.width),
      ("cos", spec.width),
      ("sin", spec.width),
      ("ple", c.ple()),
      ("bias", 512),
    ] {
      if n == 0 {
        assert!(!graph.node.iter().any(|n| n.name == field));
        continue;
      }
      assert_eq!(control(&format!("{field}_start")), start);
      start += n as i64;
      assert_eq!(control(&format!("{field}_end")), start);
    }
    assert_eq!(
      graph.input[0].type_.tensor_type().shape.dim[2].dim_value(),
      start
    );
    assert_eq!(control("key_start"), 0);
    assert_eq!(control("key_end"), spec.heads as i64);
    assert_eq!(control("value_start"), spec.heads as i64);
    assert_eq!(control("value_end"), (spec.heads * 2) as i64);
    let packed = graph.node.iter().find(|n| n.name == "packed");
    if spec.owner == index {
      assert_eq!(
        packed.unwrap().input[1..],
        ["new_key_flat", "new_value_flat"]
      );
      for name in ["new_key_rows", "new_value_rows"] {
        let node = graph.node.iter().find(|n| n.name == name).unwrap();
        assert_eq!(node.attribute[0].ints, [0, 2, 1, 3]);
      }
    } else {
      assert!(packed.is_none());
    }
  }
  Ok(())
}

#[test]
fn grouped_experts_preserve_the_independent_sparse_sum() -> Result<()> {
  let c = fixture(Family::Moe);
  let mut w = BTreeMap::new();
  for (name, shape) in c.layer_shapes(0)? {
    let data = (0..shape.iter().product())
      .map(|i: usize| ((i % 61) as f32 - 30.) / 128.)
      .collect();
    w.insert(name, data);
  }
  let samples = [0.1, 1., -0.5, 0.25, -0.2, -0.75, 0.5, 0.0625];
  for group in [8, 64] {
    assert!(super::experts::check(&w, c.width, c.eps, &samples, group)? < 1e-5);
  }
  Ok(())
}
