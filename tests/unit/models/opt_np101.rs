use super::*;

#[test]
fn controls_and_causal_limits_cover_each_row_of_an_aligned_block() {
  let controls = control_bytes(&[18, 7, 10, 3], 8);
  let decoded: Vec<_> = controls
    .chunks_exact(4)
    .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
    .collect();
  assert_eq!(decoded, [18, 7, 10, 3, 8, 9, 10, 11, 2]);
  let mask = attention_mask(4, 1, 2);
  let values: Vec<_> = mask
    .chunks_exact(4)
    .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
    .collect();
  assert_eq!(values, [0., 0., -1e9, -1e9, 0., 0., 0., -1e9]);
  let indices = kv_indices(2, 3);
  assert_eq!(
    indices,
    [0u32, 3, 1, 3]
      .into_iter()
      .flat_map(u32::to_le_bytes)
      .collect::<Vec<_>>()
  );
}

#[test]
fn distinct_kv_planes_reorder_heads_and_require_a_clean_suffix() -> Result<()> {
  let spec = TensorSpec::new(DataType::Float16, [1, 3, 2]);
  let packed = |slots: [u16; 6]| {
    slots
      .into_iter()
      .flat_map(u16::to_le_bytes)
      .collect::<Vec<_>>()
  };
  let keys = packed([0x8000, 2, 3, 4, 0, 0]);
  let values = packed([5, 6, 7, 8, 0, 0]);
  let actual = [
    partitioned::unpack_merged(&keys, spec)?,
    partitioned::unpack_merged(&values, spec)?,
  ];
  let reference = [packed([0x8000, 3, 0, 2, 4, 0]), packed([5, 7, 0, 6, 8, 0])];
  assert_eq!(actual, reference);
  let mut switched = actual.clone();
  switched.swap(0, 1);
  assert_ne!(switched, reference);
  for mut plane in actual {
    assert_eq!(execution::check_suffix(&plane, spec, 2)?, (true, 4));
    plane[11] = 1;
    assert_eq!(execution::check_suffix(&plane, spec, 2)?, (false, 4));
    assert_eq!(execution::check_suffix(&plane, spec, 3)?, (true, 0));
    assert!(execution::check_suffix(&plane, spec, 4).is_err());
    assert!(partitioned::unpack_merged(&plane[..10], spec).is_err());
  }
  Ok(())
}

#[test]
fn missing_projection_bias_fails_before_opening_an_sdk_context() -> Result<()> {
  let root = tempfile::tempdir()?;
  std::fs::write(root.path().join("weights.bin"), [0; 8])?;
  std::fs::write(
    root.path().join("weights.index"),
    concat!(
      "specferry-np101-weights 2 1234567890abcdef1234567890abcdef\n",
      "decoder.layers.0.self_attn.q_proj.weight F16 2,2 0 8\n"
    ),
  )?;
  let weights = WeightStore::new(root.path())?;
  let config = Config {
    hidden: 2,
    intermediate: 4,
    heads: 1,
    layers: 1,
    capacity: 2,
    epsilon: 1e-5,
  };
  assert!(validate_weights(&weights, config, &[0]).is_err());
  Ok(())
}
