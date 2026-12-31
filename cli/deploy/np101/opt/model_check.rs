//! EP fullgraph diagnostic. Compare both public present outputs before the next reset.
use super::{components::read, diagnostics::compare, reference, verify_export, verify_package};
use crate::deploy::np101::identity::EP_PROFILE;
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::{read_json, Dtype},
  opt_plan::GraphRequest,
  Result,
};
use std::{fs, path::Path};

fn fixture(request: &Path) -> Result<GraphRequest> {
  let (plan, reference) = reference::checked_reference(request)?;
  if !plan.options.model_check(plan.config, &plan.requests)
    || plan.expected[0].len() != 16
    || reference.cache_dtype != Dtype::F32
    || reference.present_kv_layer != Some(23)
  {
    return Err("Expected C64 OPT 17/16 logits and layer 23 K/V reference".into());
  }
  Ok(plan)
}

pub(crate) fn validate(deployment: &Path, request: &Path) -> Result<()> {
  let plan = fixture(request)?;
  let weights = verify_export(deployment)?;
  let dir = plan
    .options
    .package_dir(request)?
    .ok_or("Missing OPT fullgraph")?;
  let package = verify_package(&dir, &weights, Path::new("/usr/lib/ljmicro"))?;
  package.resolve(&plan.options)?;
  if package.sdk.profile != EP_PROFILE
    || package.pack_id != plan.options.pack_id
    || package.capacity != plan.config.decoder.capacity
    || package
      .graph("fullgraph", None)
      .and_then(|g| g.metadata.cache_dtype)
      != Some(Dtype::F32)
  {
    return Err("Incompatible EP fullgraph, KV type, SDK or weights".into());
  }
  Ok(())
}

fn cache(bytes: &[u8], expected: &[f32], plan: &GraphRequest) -> Result<Value> {
  let d = plan.config.decoder;
  let consumed = plan.requests[0].len() + plan.expected[0].len() - 1;
  if consumed > d.capacity || bytes.len() != d.hidden * d.capacity * 4 {
    return Err("Wrong fullgraph present-cache extent".into());
  }
  let visible = consumed * d.head_dim() * 4;
  let mut actual = Vec::with_capacity(consumed * d.hidden);
  let mut clean = true;
  for head in bytes.chunks_exact(d.capacity * d.head_dim() * 4) {
    clean &= head[visible..].iter().all(|&byte| byte == 0);
    for row in head[..visible].chunks_exact(4) {
      actual.push(f32::from_le_bytes(row.try_into()?));
    }
  }
  let mut comparison = compare(&actual, expected, 0.08, 0.02)?;
  comparison["unwritten_slots_bit_zero"] = json!(clean);
  Ok(comparison)
}

fn counts(plan: &GraphRequest, native: &Value) -> bool {
  let d = plan.config.decoder;
  let n = plan.expected[0].len();
  let consumed = plan.requests[0].len() + n - 1;
  let plane = d.capacity * d.hidden * 4;
  // Two resets, then four control uploads and two graph calls per consumed row.
  // Each prediction reads one INT32. Only the measured run maps the three outputs.
  let controls = (2 + 2 * d.heads + d.capacity) * 4;
  native["graph_runs"] == 4 * consumed
    && native["uploads"] == 2 * (2 * d.layers + 4 * consumed)
    && native["upload_bytes"] == 2 * (2 * d.layers * plane + consumed * controls)
    && native["reads"] == 2 * n + 3
    && native["read_bytes"] == 2 * n * 4 + 2 * plan.config.vocabulary + 2 * plane
}

pub(crate) fn evaluate(request: &Path, actual: &Path) -> Result<Value> {
  let plan = fixture(request)?;
  let native = read_json(&actual.join("execution.json"))?;
  let warmup = read_json(&actual.join("warmup.json"))?;
  let measured = read_json(&actual.join("measured.json"))?;
  let prompt = plan.requests[0].len();
  let tokens = &plan.expected[0];
  let generation = |row| super::evaluate::generation(row, plan.config, prompt, 16, tokens);
  let mut checks = json!({
    "warmup":generation(&warmup)?,"measured":generation(&measured)?,
    "release":super::evaluate::released(&native,&native),"counts":counts(&plan,&native),
    "pack_id":native["pack_id"]==plan.options.pack_id
  });
  let vocabulary = plan.config.vocabulary;
  let logits = compare(
    &read(&actual.join("logits.bin"), vocabulary)?,
    &read(&request.join("expected.0.logits.bin"), vocabulary)?,
    0.08,
    0.02,
  )?;
  checks["logits"] = logits["pass"].clone();
  let mut present = json!({});
  for (port, field) in [("key", "keys"), ("value", "values")] {
    let file = actual.join(format!("layer23.present_{port}.bin"));
    let expected = request.join(format!("expected.0.23.{field}.bin"));
    let d = plan.config.decoder;
    let meta = file.symlink_metadata()?;
    if !meta.is_file() || meta.len() != (d.hidden * d.capacity * 4) as u64 {
      return Err(format!("Wrong fullgraph output: {}", file.display()).into());
    }
    let n = (prompt + tokens.len() - 1) * d.hidden;
    let result = cache(&fs::read(file)?, &read(&expected, n)?, &plan)?;
    checks[field] = json!(result["pass"] == true && result["unwritten_slots_bit_zero"] == true);
    present[field] = result;
  }
  let passed = checks.as_object().unwrap().values().all(|v| v == true);
  let performance = if passed {
    crate::bench::summarize(std::slice::from_ref(&measured))?.summary
  } else {
    Value::Null
  };
  Ok(
    json!({"passed":passed,"checks":checks,"native":native,"warmup":warmup,
    "generations":[measured],"performance":performance,"logits":logits,"cache":present,
    "hardware_execution_proven":false}),
  )
}

#[test]
fn raw_ports_cover_last_write_untouched_suffix_and_both_runs() -> Result<()> {
  use specferry_inference::artifacts::write_json;
  let temp = tempfile::tempdir()?;
  let dir = temp.path();
  let save = |name: &str, v: &Value| write_json(&dir.join(format!("{name}.json")), v);
  let pack = "a".repeat(32);
  let config = super::model_config(64)?;
  save("model", &json!(config))?;
  save(
    "run-options",
    &json!({"schema_version":2,"pack_id":pack,"variant":"compiled-fullgraph",
      "package":"model","readback":"logits","readback_transport":"mapped","max_new_tokens":16}),
  )?;
  fs::write(dir.join("requests.txt"), "5 ".repeat(17))?;
  fs::write(dir.join("expected.txt"), "3 ".repeat(16))?;
  let reference = json!({"schema_version":2,"pack_id":pack,"layers":24,"heads":16,
    "width":64,"capacity":64,"vocabulary":50272,"prefill_block":1,"cache_readback":"logits",
    "cache_layer_range":[0,0],"cache_dtype":"F32","reference_cache_dtype":"F16",
    "logits_dtype":"<f2","logits_scope":"last_consumed_token","present_kv_layer":23,
    "requests":[{"prompt":vec![5;17],"tokens":vec![3;16],"prompt_length":17,
      "consumed":32,"repeat_of":null}]});
  save("reference", &reference)?;
  let native = json!({"schema_version":2,"status":"executed","phase":"complete",
    "released":true,"pack_id":pack,"graph_runs":128,"uploads":352,"upload_bytes":25190912,
    "reads":35,"read_bytes":624960,"const_peak_bytes":24,"nonconst_peak_bytes":64,
    "const_live_bytes":0,"nonconst_live_bytes":0});
  save("execution", &native)?;
  let row = json!({"schema_version":2,"tokens":vec![3;16],"stop_reason":"max_new_tokens",
    "generated_tokens":16,"consumed":32,"state_preparation_seconds":0.1,"prefill_seconds":1.,
    "first_token_seconds":2.,"total_seconds":17.,"decode_intervals":15,
    "token_seconds":vec![1.;15]});
  save("warmup", &row)?;
  save("measured", &row)?;
  for name in ["expected.0.logits.bin", "logits.bin"] {
    fs::write(dir.join(name), vec![0; 50272 * 2])?;
  }
  let mut keys = vec![0; 16 * 32 * 64 * 2];
  let mut raw = vec![0; 16 * 64 * 64 * 4];
  let file = dir.join("layer23.present_key.bin");
  fs::write(dir.join("expected.0.23.values.bin"), &keys)?;
  fs::write(dir.join("layer23.present_value.bin"), &raw)?;
  // Mark the first element of the last visible row of the last head.
  let start = (15 * 32 + 31) * 64 * 2;
  keys[start..start + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
  fs::write(dir.join("expected.0.23.keys.bin"), &keys)?;
  let start = (15 * 64 + 31) * 64 * 4;
  raw[start..start + 4].copy_from_slice(&1f32.to_le_bytes());
  fs::write(&file, &raw)?;
  let report = evaluate(dir, dir)?;
  assert_eq!(report["passed"], true, "{}", report["checks"]);
  assert_eq!(report["performance"]["measured_requests"], 1);
  for (name, record, key, value) in [
    ("warmup", &row, "tokens", json!(vec![4; 16])),
    ("measured", &row, "consumed", json!(33)),
    ("execution", &native, "read_bytes", json!(624956)),
    ("execution", &native, "released", json!(false)),
  ] {
    let mut changed = record.clone();
    changed[key] = value;
    save(name, &changed)?;
    let invalid = evaluate(dir, dir)?;
    assert_eq!(invalid["passed"], false, "{name}/{key}");
    assert!(invalid["performance"].is_null());
    save(name, record)?;
  }
  for offset in [start + 3, start + 64 * 4 + 3] {
    raw[offset] ^= 0x80;
    fs::write(&file, &raw)?;
    assert_eq!(evaluate(dir, dir)?["checks"]["keys"], false);
    raw[offset] ^= 0x80;
  }
  let mut missing = reference;
  missing["present_kv_layer"] = Value::Null;
  save("reference", &missing)?;
  assert!(fixture(dir).is_err());
  Ok(())
}
