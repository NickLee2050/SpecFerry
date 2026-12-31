//! Validate RK1828 text reference inputs and results. Only the independent model
//! evaluation and tokenizer need the external libraries.
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{json, Value};
use specferry_inference::Result;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};

pub(in crate::deploy) const QWEN4_REVISION: &str = "bc7fad8d9ce46b2229d8031506c2d3c3950fb810";

type Shapes = BTreeMap<String, Vec<u64>>;

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "kebab-case", deny_unknown_fields)]
enum Request {
  Shapes {
    checkpoint: PathBuf,
    expected: Shapes,
    tied: bool,
  },
  Portfolio {
    checkpoint: PathBuf,
    ids: PathBuf,
    model_type: String,
    vocabulary: u32,
    positions: usize,
    maximum: usize,
    eos_token_id: Option<Value>,
  },
  Dense {
    ids: PathBuf,
    layers: Vec<usize>,
    fixtures: bool,
    capacity: usize,
    vocabulary: u32,
    owners: Vec<usize>,
  },
  SharedIds {
    ids: PathBuf,
  },
  Qwen4 {
    reference: PathBuf,
    ids: PathBuf,
    capacity: usize,
    maximum: usize,
  },
  Match {
    workload: PathBuf,
    rows: Vec<Prompt>,
    observed: Vec<Decoded>,
  },
  Generated {
    request: Value,
    tokens: Vec<u32>,
    elapsed: Vec<f64>,
    text: Option<String>,
    maximum: Option<usize>,
  },
  OutputLimit {
    input_count: usize,
    capacity: usize,
    requested: usize,
  },
}

fn read<T: DeserializeOwned>(path: &Path) -> Result<T> {
  let data = BufReader::new(File::open(path).map_err(|e| format!("{}: {e}", path.display()))?);
  serde_json::from_reader(data).map_err(|e| format!("{}: {e}", path.display()).into())
}

fn shapes(root: &Path, expected: Shapes, tied: bool) -> Result<Value> {
  #[derive(Deserialize)]
  struct Tensor {
    shape: Vec<u64>,
  }
  let mut actual = Shapes::new();
  let mut record = |name: &str, shape| -> Result<()> {
    let key = name.replacen("model.language_model.", "model.", 1);
    if actual.insert(key.clone(), shape).is_some() {
      return Err(format!("Duplicate tensor {key}").into());
    }
    Ok(())
  };
  // A complete checkpoint is authoritative. Standalone header copies support early
  // model selection on hosts where the full weight shards have not been staged.
  let mut headers = Vec::new();
  let mut weights = false;
  for entry in fs::read_dir(root)? {
    let file = entry?;
    let name = file.file_name();
    let name = name.to_string_lossy();
    if name.ends_with(".safetensors.header.json") {
      headers.push(file.path());
    }
    weights |= name.ends_with(".safetensors");
  }
  if weights {
    for entry in crate::deploy::weights::inventory(root)? {
      record(
        &entry.source_name,
        entry.shape.into_iter().map(u64::from).collect(),
      )?;
    }
  } else {
    for file in headers {
      let mut data = specferry_inference::artifacts::read_json(&file)?;
      data
        .as_object_mut()
        .ok_or("Invalid tensor header")?
        .remove("__metadata__");
      let shard: BTreeMap<String, Tensor> = serde_json::from_value(data)?;
      for (name, tensor) in shard {
        record(&name, tensor.shape)?;
      }
    }
  }
  if tied {
    if let Some(embedding) = actual.get("model.embed_tokens.weight").cloned() {
      actual.entry("lm_head.weight".into()).or_insert(embedding);
    }
  }
  let mut mismatch = vec![];
  let mut missing = vec![];
  for (name, shape) in &expected {
    match actual.get(name) {
      None if missing.len() < 4 => missing.push(name),
      Some(value) if value != shape && mismatch.len() < 4 => mismatch.push(name),
      _ => (),
    }
  }
  if !mismatch.is_empty() || !missing.is_empty() {
    return Err(format!("Incompatible shapes {mismatch:?}, missing {missing:?}").into());
  }
  Ok(json!({"matched":expected.len(),"required":expected.len()}))
}

fn ids(path: &Path) -> Result<Vec<Vec<u32>>> {
  let mut rows = Vec::new();
  for (i, line) in fs::read_to_string(path)?.lines().enumerate() {
    let row = line
      .split_whitespace()
      .map(str::parse)
      .collect::<std::result::Result<Vec<u32>, _>>()
      .map_err(|_| format!("Invalid prompt IDs on line {} of {}", i + 1, path.display()))?;
    if !row.is_empty() {
      rows.push(row);
    }
  }
  Ok(rows)
}

fn policy(root: &Path, model: &str, eos: Option<Value>) -> Result<(Vec<u32>, Vec<u32>)> {
  let settings = root.join("generation_config.json");
  if settings.is_file() {
    let data: Value = read(&settings)?;
    let stop = &data["eos_token_id"];
    let stops = if stop.is_array() {
      serde_json::from_value(stop.clone())?
    } else {
      vec![serde_json::from_value(stop.clone())?]
    };
    let suppressed: Option<Vec<u32>> = serde_json::from_value(data["suppress_tokens"].clone())?;
    return Ok((stops, suppressed.unwrap_or_default()));
  }
  if model != "qwen3_5_text" {
    return Err("Missing checkpoint stop policy".into());
  }
  // Qwen3.5-9B publishes its turn terminator separately from decoder end-of-text.
  let tokenizer: Value = read(&root.join("tokenizer_config.json"))?;
  let turn = tokenizer["eos_token"]
    .as_str()
    .ok_or("Missing chat EOS token")?;
  let mut matches = tokenizer["added_tokens_decoder"]
    .as_object()
    .ok_or("Missing tokenizer added tokens")?
    .iter()
    .filter(|(_, v)| v["content"] == turn);
  let (id, _) = matches.next().ok_or("Missing chat stop ID")?;
  if matches.next().is_some() {
    return Err("Ambiguous chat stop ID".into());
  }
  let decoder = serde_json::from_value(eos.ok_or("Missing decoder EOS token")?)?;
  Ok((vec![id.parse()?, decoder], vec![]))
}

fn limit(input: usize, capacity: usize, maximum: usize) -> Result<usize> {
  if input == 0 || input > capacity || maximum == 0 {
    return Err("Invalid prompt or generation limit for this context".into());
  }
  // The final prediction is returned without writing another KV row.
  Ok(maximum.min(capacity - input + 1))
}

#[derive(Deserialize, serde::Serialize)]
struct Prompt {
  input_ids: Vec<u32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  policy: Option<Value>,
  #[serde(skip_serializing_if = "Option::is_none")]
  stop_reason: Option<String>,
}

#[derive(Deserialize)]
struct Decoded {
  text: String,
  canonical: Vec<u32>,
  chat: Option<(usize, String)>,
}

fn qwen4(root: &Path, path: &Path, capacity: usize, maximum: usize) -> Result<Value> {
  let manifest: Value = read(&root.join("reference-fixtures/manifest.json"))?;
  if manifest["checkpoint_revision"] != QWEN4_REVISION
    || !root.join("checkpoint/.verified").is_file()
  {
    return Err("Expected the verified Qwen4-9B-A3B checkpoint".into());
  }
  let stop = &manifest["reference_generation"]["eos_token_ids"];
  if stop != &manifest["published_generation"]["eos_token_id"]
    || !stop
      .as_array()
      .is_some_and(|v| !v.is_empty() && v.iter().all(Value::is_u64))
  {
    return Err("Reference must retain the published end-of-sequence IDs".into());
  }
  if !matches!(capacity, 128 | 512 | 1024 | 2048) {
    return Err("Unsupported Qwen4 package capacity".into());
  }
  let revision = manifest
    .get("transformers_revision")
    .ok_or("Missing Transformers revision")?;
  let mut rows = vec![];
  for input_ids in ids(path)? {
    let budget = limit(input_ids.len(), capacity, maximum)?;
    let reason = if budget < maximum {
      "capacity"
    } else {
      "max_new_tokens"
    };
    rows.push(Prompt {
      input_ids,
      stop_reason: Some(reason.into()),
      policy: Some(
        json!({"do_sample":false,"eos_token_ids":stop,"max_new_tokens":budget,
        "attention":"eager","precision":"BF16","capacity_budget":capacity,
        "checkpoint_revision":QWEN4_REVISION,"transformers_revision":revision}),
      ),
    });
  }
  Ok(json!(rows))
}

fn match_requests(path: &Path, rows: Vec<Prompt>, observed: Vec<Decoded>) -> Result<Value> {
  let source: BTreeMap<String, String> = read(path)?;
  let count = source.len();
  let mut pending: BTreeMap<_, _> = source
    .into_iter()
    .map(|(name, text)| (text, name))
    .collect();
  if count == 0 || pending.len() != count {
    return Err("Workload must contain distinct prompts".into());
  }
  if rows.is_empty() || rows.len() != observed.len() {
    return Err(
      "Expected at least one shared token sequence and matching tokenizer results".into(),
    );
  }
  let mut checks = json!({});
  let mut requests = vec![];
  for (row, decoded) in rows.into_iter().zip(observed) {
    let name = pending
      .remove(&decoded.text)
      .ok_or("Shared IDs decode to a duplicate or unknown prompt")?;
    let n = row.input_ids.len();
    let mut check = json!({"same_text":true,"same_ids":row.input_ids==decoded.canonical,
      "input_count":n,"q4_canonical_tokens":decoded.canonical.len()});
    if let Some((length, text)) = decoded.chat {
      check["q4_chat_tokens"] = json!(length);
      check["template_text_equal"] = json!(text == decoded.text);
    }
    checks[&name] = check;
    // Keep the original segmentation and input order, even if the tokenizer disagrees.
    let mut request = json!(row);
    request["name"] = json!(name);
    request["input_count"] = json!(n);
    requests.push(request);
  }
  Ok(json!({"requests":requests,"checks":checks}))
}

// Validate the Torch result independently before recording a successful greedy run.
// Keep both historical report formats readable by the existing comparison tools.
fn generated(
  mut request: Value,
  tokens: Vec<u32>,
  elapsed: Vec<f64>,
  text: Option<String>,
  maximum: Option<usize>,
) -> Result<Value> {
  let qwen4 = request.get("policy").is_some();
  let (stop, limit) = if qwen4 {
    let policy = &request["policy"];
    (
      &policy["eos_token_ids"],
      serde_json::from_value(policy["max_new_tokens"].clone())?,
    )
  } else {
    (
      &request["stop_ids"],
      maximum.ok_or("Missing generation budget")?,
    )
  };
  let stop: Vec<u32> = serde_json::from_value(stop.clone())?;
  let Some((&last, prefix)) = tokens.split_last() else {
    return Err("Empty reference".into());
  };
  let ended = stop.contains(&last);
  if stop.is_empty()
    || tokens.len() > limit
    || (!ended && tokens.len() != limit)
    || elapsed.len() != tokens.len()
    || elapsed.iter().any(|&n| !n.is_finite() || n < 0.0)
    || prefix.iter().any(|id| stop.contains(id))
  {
    return Err("Reference tokens, timestamps or stopping point do not match the policy".into());
  }
  if ended {
    request["stop_reason"] = json!("eos");
  }
  if qwen4 {
    request["output_count"] = json!(tokens.len());
    request["output_ids"] = json!(tokens);
    request["seconds_per_step"] = json!(elapsed);
    request["decoded_text"] = json!(text.ok_or("Missing decoded response")?);
  } else {
    let suppressed: Vec<u32> = serde_json::from_value(request["suppress_tokens"].clone())?;
    if tokens.iter().any(|id| suppressed.contains(id)) {
      return Err("Reference selected a suppressed token".into());
    }
    request["tokens"] = json!(tokens);
    if !ended {
      request["stop_reason"] = json!("max_new_tokens");
    }
  }
  Ok(request)
}

pub(super) fn run(request: Value) -> Result<Value> {
  match serde_json::from_value(request)? {
    Request::Shapes {
      checkpoint,
      expected,
      tied,
    } => shapes(&checkpoint, expected, tied),
    Request::Portfolio {
      checkpoint,
      ids: path,
      model_type,
      vocabulary,
      positions,
      maximum,
      eos_token_id,
    } => {
      let rows = ids(&path)?;
      if maximum == 0
        || rows.is_empty()
        || rows.iter().any(|row| {
          row.len().checked_add(maximum).is_none_or(|n| n > positions)
            || row.iter().any(|&id| id >= vocabulary)
        })
      {
        return Err("Missing or invalid prompt IDs".into());
      }
      let (stop, suppressed) = policy(&checkpoint, &model_type, eos_token_id)?;
      if stop.is_empty() || stop.iter().chain(&suppressed).any(|&id| id >= vocabulary) {
        return Err("Invalid stop or suppressed token in checkpoint policy".into());
      }
      Ok(json!({"prompts":rows,"stop_ids":stop,"suppress_tokens":suppressed,"greedy":true}))
    }
    Request::Dense {
      ids: path,
      layers,
      fixtures,
      capacity,
      vocabulary,
      owners,
    } => {
      let tokens = ids(&path)?.into_iter().flatten().collect::<Vec<_>>();
      if !matches!(capacity, 128 | 512)
        || !(2..capacity).contains(&tokens.len())
        || layers.is_empty()
        || layers.iter().any(|&i| i >= owners.len())
        || layers.windows(2).any(|w| w[0] >= w[1])
        || tokens.iter().any(|&id| id >= vocabulary)
      {
        return Err("Expected 2 to capacity-1 valid tokens and strictly increasing layers".into());
      }
      for (position, &layer) in layers.iter().enumerate() {
        let owner = owners[layer];
        if owner != layer && !layers[..position].contains(&owner) {
          return Err(format!("Layer {layer} needs the history of layer {owner}").into());
        }
      }
      Ok(if fixtures {
        json!((0..tokens.len()).collect::<Vec<_>>())
      } else {
        json!(tokens)
      })
    }
    Request::SharedIds { ids: path } => Ok(json!(ids(&path)?
      .into_iter()
      .map(|input_ids| Prompt {
        input_ids,
        policy: None,
        stop_reason: None
      })
      .collect::<Vec<_>>())),
    Request::Qwen4 {
      reference,
      ids,
      capacity,
      maximum,
    } => qwen4(&reference, &ids, capacity, maximum),
    Request::Match {
      workload,
      rows,
      observed,
    } => match_requests(&workload, rows, observed),
    Request::Generated {
      request,
      tokens,
      elapsed,
      text,
      maximum,
    } => generated(request, tokens, elapsed, text, maximum),
    Request::OutputLimit {
      input_count,
      capacity,
      requested,
    } => Ok(json!(limit(input_count, capacity, requested)?)),
  }
}

#[test]
fn portfolio_checks_local_weights_before_standalone_headers() -> Result<()> {
  let tmp = tempfile::tempdir()?;
  let root = tmp.path();
  let expected = Shapes::from([("lm_head.weight".to_owned(), vec![2, 2])]);
  let metadata = json!({"__metadata__":{"format":"pt"},"model.language_model.embed_tokens.weight":{
      "shape":[2,2],"dtype":"BF16","data_offsets":[0,8]}})
  .to_string();
  let header = root.join("model.safetensors.header.json");
  fs::write(&header, &metadata)?;
  assert!(shapes(root, expected.clone(), false).is_err());
  assert_eq!(shapes(root, expected.clone(), true)?["matched"], 1);
  let file = root.join("model.safetensors");
  let mut raw = (metadata.len() as u64).to_le_bytes().to_vec();
  raw.extend(metadata.as_bytes());
  fs::write(&file, &raw)?;
  assert!(shapes(root, expected.clone(), true).is_err());
  raw.extend([0; 8]);
  fs::write(&file, raw)?;
  fs::write(&header, "{}")?;
  assert_eq!(shapes(root, expected, true)?["matched"], 1);
  Ok(())
}

#[test]
fn output_budget_includes_first_prediction() -> Result<()> {
  assert_eq!(limit(512, 512, 16)?, 1);
  assert_eq!(limit(496, 512, 128)?, 17);
  assert_eq!(limit(384, 512, 128)?, 128);
  assert!(limit(513, 512, 16).is_err());
  Ok(())
}

#[test]
fn shared_ids_match_text_and_preserve_segmentation() -> Result<()> {
  let root = std::env::temp_dir().join(format!("specferry-shared-ids-{}", std::process::id()));
  fs::create_dir(&root)?;
  let source = root.join("workload.json");
  let inputs = root.join("all.ids");
  fs::write(&source, r#"{"one":"first","two":"second"}"#)?;
  fs::write(&inputs, "1 2\n")?;
  let rows = run(json!({"action":"shared-ids","ids":inputs}))?;
  let check = |text: &str| {
    run(json!({
      "action":"match", "workload":source, "rows":rows,
      "observed":[{"text":text,"canonical":[7]}]
    }))
  };
  let matched = check("second")?;
  assert_eq!(
    matched["requests"],
    json!([{"name":"two","input_count":2,"input_ids":[1,2]}])
  );
  assert_eq!(matched["checks"]["two"]["same_ids"], false);
  assert!(check("unexpected")
    .unwrap_err()
    .to_string()
    .contains("unknown"));
  fs::remove_dir_all(root)?;
  Ok(())
}
