use super::*;
use specferry_inference::{
  artifacts::write_json,
  opt_plan::{GraphOptions, KvTransfer, PrefillHead, Transport, Variant},
};

fn plan() -> Result<GraphRequest> {
  let config = model_config(256)?;
  let options = GraphOptions {
    pack_id: "a".repeat(32),
    variant: Variant::CompiledFullgraph,
    package: Some("model".into()),
    block: 16,
    kv_transfer: KvTransfer::MappedSlot,
    prefill_head: PrefillHead::LastToken,
    max_new_tokens: 16,
    ..Default::default()
  };
  options.validate(&config)?;
  Ok(GraphRequest {
    options,
    config,
    requests: vec![vec![5; 17]],
    expected: vec![vec![6; 16]],
  })
}

#[test]
fn benchmark_validates_warmups_options_release_and_diagnostic_absence() -> Result<()> {
  let temp = tempfile::tempdir()?;
  let dir = temp.path();
  let pack = "b".repeat(32);
  let config = model_config(64)?;
  let save = |name: &str, v: &Value| write_json(&dir.join(format!("{name}.json")), v);
  save("model", &json!(config))?;
  save(
    "run-options",
    &json!({"schema_version":2,"pack_id":pack,"variant":"merged-kv",
    "max_new_tokens":3,"warmups":1,"repeats":2,"benchmark":true,"block":4}),
  )?;
  fs::write(dir.join("requests.txt"), "2 3 4 5 6\n")?;
  fs::write(dir.join("expected.txt"), "1 4 5\n")?;
  save(
    "reference",
    &json!({"schema_version":2,"pack_id":pack,"layers":24,"heads":16,
    "width":64,"capacity":64,"vocabulary":50272,"prefill_block":4,"cache_readback":"none",
    "cache_layer_range":[0,0],"cache_dtype":"F16","reference_cache_dtype":"F16",
    "logits_dtype":"<f2","logits_scope":"last_consumed_token","requests":[{
      "prompt":[2,3,4,5,6],"tokens":[1,4,5],"prompt_length":5,"consumed":7,"repeat_of":null
    }]}),
  )?;
  save("preparation", &json!({"schema_version":2,"pack_id":pack}))?;
  let init = json!({"schema_version":2,"pack_id":pack,"variant":"merged-kv",
    "decoder_group_size":1,"prefill_head_policy":"every-token","readback_transport":"sdk",
    "prefill_cache_policy":"independent","cache_dtype":"F16",
    "prefill_backend":"handwritten-attention","token_readback_transport":"mapped",
    "head_backend":"matmul","attention_projection_backend":"matmul","prefill_block":4,
    "kv_reset_uploads_per_request":48,"capacity":64,"layers":24,"kv_transfer":"device-copy",
    "graph_layout":"partitioned","history_mode":"reset","cache_readback":"none",
    "cache_first_layer":0,"cache_last_layer":0,"launches":0,"prefill_steps":0,
    "decode_steps":0,"head_runs":0});
  save("initialization", &init)?;
  let mut native = init.clone();
  let after = json!({"status":"executed","released":true,"phase":"complete",
    "closed_checks":1,"closed_rejections":1,"capacity_checks":0,"capacity_rejections":0,
    "cache_suffix_matches":true,"cache_suffix_checked_bytes":0,"diagnostic_reads":0,
    "diagnostic_read_bytes":0,"const_live_bytes":0,"const_peak_bytes":24,
    "nonconst_live_bytes":0,"nonconst_peak_bytes":64,"launches":12,"prefill_steps":3,
    "decode_steps":9,"head_runs":12});
  native
    .as_object_mut()
    .unwrap()
    .extend(after.as_object().unwrap().clone());
  save("run", &native)?;
  save("execution", &native)?;
  let mut rows = vec![];
  for (kind, i) in [("warmup", 0), ("measured", 0), ("measured", 1)] {
    let name = format!("{kind}.0.{i}");
    let reset = if kind == "warmup" { 0 } else { 48 };
    save(
      &name,
      &json!({"schema_version":2,"tokens":[1,4,5],"stop_reason":"max_new_tokens",
      "consumed":7,"generated_tokens":3,"prefill_block":4,"replayed_prompt_tokens":0,
      "launches":4,"prefill_steps":1,"decode_steps":3,"head_runs":4,"reads":3,
      "read_bytes":12,"uploads":4+reset,"upload_bytes":72+reset*2048*64,
      "state_preparation_seconds":0.1,"first_token_seconds":1.2,"prefill_seconds":1.1,
      "token_seconds":[0.1,0.2],"decode_intervals":2,"total_seconds":1.6}),
    )?;
    rows.push(
      json!({"name":name,"iteration":i,"request_index":0,"prompt_length":5,
      "kind":kind,"tokens_match":true,"result_file":format!("{name}.json")}),
    );
  }
  save(
    "benchmark",
    &json!({"schema_version":2,"request_count":1,"warmups":1,
    "repeats":2,"completed":true,"runs":rows}),
  )?;
  let valid = evaluate(dir, dir)?;
  assert_eq!(valid["passed"], true, "{}", valid["checks"]);
  assert_eq!(valid["performance"]["measured_requests"], 2);
  for (file, key, value) in [
    ("warmup.0.0", "tokens", json!([1, 4, 6])),
    ("measured.0.1", "consumed", json!(8)),
    ("benchmark", "completed", json!(false)),
    ("initialization", "prefill_block", json!(8)),
    ("initialization", "readback_transport", json!("mapped")),
    ("run", "closed_rejections", json!(0)),
    ("run", "diagnostic_reads", json!(1)),
    ("run", "diagnostic_read_bytes", json!(1)),
    ("run", "head_runs", json!(9)),
    ("run", "const_live_bytes", json!(1)),
    ("run", "nonconst_peak_bytes", json!(1073741825)),
    ("execution", "released", json!(false)),
  ] {
    let base = read_json(&dir.join(format!("{file}.json")))?;
    let mut changed = base.clone();
    changed[key] = value;
    save(file, &changed)?;
    let invalid = evaluate(dir, dir)?;
    assert_eq!(invalid["passed"], false, "{file}:{key}");
    assert!(invalid["performance"].is_null());
    save(file, &base)?;
  }
  fs::remove_file(dir.join("measured.0.0.json"))?;
  assert!(evaluate(dir, dir).is_err());
  Ok(())
}

#[test]
fn mapped_prefill_preserves_the_last_prediction_and_all_cache_transfer_bytes() -> Result<()> {
  let mut p = plan()?;
  // 16 prompt tokens in one block, one final prompt token and 15 additional M1 launches.
  for (dtype, plane) in [(Dtype::F16, 2048), (Dtype::F32, 4096)] {
    let commit = 32 * 48 * plane;
    let controls = 16 * (8 + 128 + 1024) + 132 + 4 + 16 * 1024;
    let mut row = json!({"replayed_prompt_tokens":0,"prefill_block":16,"launches":17,
      "decode_steps":16,"prefill_steps":1,"head_runs":16,"uploads":16*52+51,
      "reads":17*48+16,"upload_bytes":controls+commit,"read_bytes":commit+64});
    let mut schedule = Schedule::new(&p, dtype, &Value::Null);
    assert!(schedule.check(&row, 0, 0)?);
    assert!(!schedule.check(&row, 0, 1)?);
    row["uploads"] = json!(16 * 52 + 51 + 48);
    row["upload_bytes"] = json!(controls + commit + 256 * 48 * plane);
    assert!(schedule.check(&row, 0, 1)?);
    for key in [
      "uploads",
      "reads",
      "upload_bytes",
      "read_bytes",
      "prefill_block",
      "head_runs",
      "launches",
      "decode_steps",
      "prefill_steps",
    ] {
      let mut wrong = row.clone();
      wrong[key] = true.into();
      assert!(!schedule.check(&wrong, 0, 1)?, "{key}");
    }
  }
  p.requests[0].pop();
  assert!(p
    .options
    .prompt_chunks(16, 0)?
    .iter()
    .all(|&(_, width)| width == 1));
  Ok(())
}

#[test]
fn compiled_decoder_masks_and_ffn_device_reset_are_distinct() -> Result<()> {
  let mut p = plan()?;
  p.options.block = 1;
  p.options.kv_transfer = KvTransfer::DeviceCopy;
  for (variant, controls) in [
    (Variant::CompiledDecoder, 3),
    (Variant::CompiledFfnFinish, 1),
    (Variant::CompiledFullgraph, 4),
  ] {
    p.options.variant = variant;
    let full = variant == Variant::CompiledFullgraph;
    p.options.prefill_head = if full {
      PrefillHead::EveryToken
    } else {
      PrefillHead::LastToken
    };
    p.options.validate(&p.config)?;
    let bytes = match controls {
      1 => 12,
      3 => 12 + 128 + 1024,
      _ => 8 + 128 + 1024,
    };
    let mut row = json!({"replayed_prompt_tokens":0,"prefill_block":1,"launches":32,
      "decode_steps":32,"prefill_steps":0,"head_runs":if full{32}else{16},
      "uploads":32*controls,"reads":16,"upload_bytes":bytes*32,"read_bytes":64});
    let dtype = if controls == 1 {
      Dtype::F16
    } else {
      Dtype::F32
    };
    let mut schedule = Schedule::new(&p, dtype, &Value::Null);
    assert!(schedule.check(&row, 0, 1)?);
    row["uploads"] = json!(32 * controls + 48);
    assert!(!schedule.check(&row, 0, 1)?);
  }
  Ok(())
}

#[test]
fn kv_checks_each_head_prefix_native_precision_tail_and_duplicate() -> Result<()> {
  let temp = tempfile::tempdir()?;
  let dir = temp.path();
  let mut p = plan()?;
  p.options.readback = Readback::Kv;
  p.options.cache_first_layer = 24;
  p.options.cache_last_layer = 24;
  p.options.readback_transport = Transport::Mapped;
  p.options.validate(&p.config)?;
  p.requests.push(p.requests[0].clone());
  p.expected.push(p.expected[0].clone());
  for (dtype, item) in [(Dtype::F16, 2usize), (Dtype::F32, 4)] {
    let mut expected = vec![0u8; 16 * 32 * 64 * 2];
    let mut data = vec![0u8; 16 * 256 * 64 * item];
    let last = (15 * 256 + 31) * 64 * item;
    let end = 15 * 256 * 64;
    expected[(15 * 32 + 31) * 128 + 1] = 0x3c;
    if item == 2 {
      data[last + 1] = 0x3c;
    } else {
      data[last..last + 4].copy_from_slice(&1f32.to_le_bytes());
    }
    for part in ["keys", "values"] {
      for i in 0..2 {
        fs::write(dir.join(format!("expected.{i}.23.{part}.bin")), &expected)?;
        fs::write(dir.join(format!("measured.{i}.layer.23.{part}.bin")), &data)?;
      }
    }
    let mut checks = Checks::new();
    snapshots(dir, dir, &p, dtype, &mut checks)?;
    assert!(checks.values().all(|&v| v));
    data[last..last + item].fill(0);
    data[(end + 32 * 64) * item] = 1;
    fs::write(dir.join("measured.1.layer.23.keys.bin"), &data)?;
    snapshots(dir, dir, &p, dtype, &mut checks)?;
    for suffix in ["", ".reset", ".suffix"] {
      assert!(!checks[&format!("measured.1.layer.23.keys{suffix}")]);
    }
    assert!(checks["measured.1.layer.23.values"]);
  }
  Ok(())
}

#[test]
fn logits_are_required_and_repeated_predictions_must_match_bitwise() -> Result<()> {
  let temp = tempfile::tempdir()?;
  let dir = temp.path();
  let mut p = plan()?;
  p.options.readback = Readback::Logits;
  p.requests.push(p.requests[0].clone());
  p.expected.push(p.expected[0].clone());
  let mut checks = Checks::new();
  assert!(snapshots(dir, dir, &p, Dtype::F16, &mut checks).is_err());
  let mut raw = vec![0; 50272 * 2];
  for i in 0..2 {
    fs::write(dir.join(format!("expected.{i}.logits.bin")), &raw)?;
    fs::write(dir.join(format!("measured.{i}.logits.bin")), &raw)?;
  }
  raw[0] = 1;
  fs::write(dir.join("measured.1.logits.bin"), &raw)?;
  snapshots(dir, dir, &p, Dtype::F16, &mut checks)?;
  assert!(checks["measured.1.logits"]);
  assert!(!checks["measured.1.logits.reset"]);
  raw[1] = 0x3c;
  fs::write(dir.join("measured.1.logits.bin"), &raw)?;
  snapshots(dir, dir, &p, Dtype::F16, &mut checks)?;
  assert!(!checks["measured.1.logits"]);
  Ok(())
}
