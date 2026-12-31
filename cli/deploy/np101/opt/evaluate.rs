//! Validate detached NP101 evidence against requests and independent CPU predictions.
use super::{
  counters::Schedule, cpu::Cpu, model_config, reference::checked_reference, verify_export,
};
use crate::validate::{Comparator, Dtype as TensorDtype, Kernel, Prefixes, Validate};
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::{read_json, Dtype},
  generation::StopReason,
  opt_plan::{GraphRequest, ModelConfig, Readback, ResidentOptions},
  session::read_requests,
  Result,
};
use specferry_supervise::np101::policy::native_complete;
use std::{collections::BTreeMap, fs, path::Path};

type Checks = BTreeMap<String, bool>;

#[cfg(test)]
#[path = "evidence_tests.rs"]
mod tests;

pub(super) fn released(run: &Value, execution: &Value) -> bool {
  native_complete(run, execution, 1 << 30)
    && ["const_peak_bytes", "nonconst_peak_bytes"]
      .iter()
      .all(|&k| run[k].as_u64().is_some_and(|v| v > 0))
}

pub(super) fn generation(
  row: &Value,
  model: ModelConfig,
  length: usize,
  maximum: usize,
  tokens: &[u32],
) -> Result<bool> {
  let n = tokens.len();
  let available = model.decoder.capacity - length + 1;
  let eos = tokens.last() == Some(&model.eos);
  let stop = if eos {
    StopReason::Eos
  } else if maximum > available {
    StopReason::Capacity
  } else {
    StopReason::MaxNewTokens
  };
  Ok(
    super::super::validate::valid_timing(row, n)?
      && row["tokens"] == json!(tokens)
      && row["consumed"] == if n == 0 { 0 } else { length + n - 1 }
      && n <= available.min(maximum)
      && (eos || n == available.min(maximum))
      && tokens.iter().all(|&id| model.validate_token(id).is_ok())
      && !tokens[..n.saturating_sub(1)].contains(&model.eos)
      && row["stop_reason"] == stop.label(),
  )
}

fn report(checks: Checks, runs: Vec<Value>, native: &Value) -> Result<Value> {
  let passed = checks.values().all(|&b| b);
  let performance = if passed {
    crate::bench::summarize(&runs)?.summary
  } else {
    Value::Null
  };
  Ok(json!({"passed":passed,"checks":checks,"generations":runs,
    "native":native,"performance":performance}))
}

pub fn evaluate_resident(deployment: &Path, request: &Path, actual: &Path) -> Result<Value> {
  let model = ModelConfig::open(request)?;
  let o = ResidentOptions::open(request)?;
  let max = o.max_new_tokens as usize;
  let manifest = verify_export(deployment)?;
  let mut expected_model = model_config(model.decoder.capacity)?;
  if model.decoder.layers > expected_model.decoder.layers {
    return Err("Too many resident OPT decoder layers".into());
  }
  expected_model.decoder.layers = model.decoder.layers;
  if manifest["pack_id"] != o.pack_id
    || serde_json::to_value(model)? != serde_json::to_value(expected_model)?
  {
    return Err("Inconsistent resident OPT weights or model geometry".into());
  }
  let prompts = read_requests(
    &request.join("tokens.txt"),
    model.vocabulary as u32,
    model.decoder.capacity,
  )?;
  let [prompt] = prompts.as_slice() else {
    return Err("Expected one resident OPT prompt".into());
  };
  let native = read_json(&actual.join("execution.json"))?;
  let mut checks = Checks::new();
  checks.insert("release".into(), released(&native, &native));
  checks.insert(
    "options".into(),
    native["capacity"] == model.decoder.capacity
      && native["layers"] == model.decoder.layers
      && native["pack_id"] == o.pack_id
      && native["sampling"] == o.seed.is_some()
      && native.get("seed") == Some(&json!(o.seed)),
  );
  let mut expected = if max == 0 {
    Some(vec![])
  } else if o.seed.is_some() {
    None
  } else {
    Some(
      Cpu::open(deployment, &manifest, model)?
        .generate(prompt, max)?
        .1,
    )
  };
  let mut runs = Vec::new();
  for ordinal in 0..o.warmups + o.repeats {
    let warmup = ordinal < o.warmups;
    let name = if warmup {
      format!("warmup.{ordinal}")
    } else {
      format!("measured.{}", ordinal - o.warmups)
    };
    let row = read_json(&actual.join(format!("{name}.json")))?;
    if expected.is_none() {
      expected = Some(serde_json::from_value(row["tokens"].clone())?);
    }
    let tokens = expected.as_deref().ok_or("Missing OPT generation")?;
    let consumed = if tokens.is_empty() {
      0
    } else {
      prompt.len() + tokens.len() - 1
    };
    let controls = consumed * (model.decoder.layers + 2);
    let draws = usize::from(o.seed.is_some()) * tokens.len();
    checks.insert(
      name,
      generation(&row, model, prompt.len(), max, tokens)?
        && row["replayed_prompt_tokens"] == 0
        && row["uploads"] == controls + draws
        && row["upload_bytes"] == 4 * controls + 16 * draws
        && row["reads"] == tokens.len()
        && row["read_bytes"] == tokens.len() * 4,
    );
    if !warmup {
      runs.push(row);
    }
  }
  let mut result = report(checks, runs, &native)?;
  if o.seed.is_some() {
    result["reference"] = if o.warmups + o.repeats > 1 {
      json!("seeded-repetition")
    } else {
      json!("seeded-observation")
    };
  } else {
    result["reference"] = json!("cpu-greedy");
    result["expected_tokens"] = json!(expected);
  }
  Ok(result)
}

fn snapshots(
  request: &Path,
  actual: &Path,
  plan: &GraphRequest,
  dtype: Dtype,
  checks: &mut Checks,
) -> Result<BTreeMap<String, Value>> {
  let mut comparisons = BTreeMap::new();
  let o = &plan.options;
  let c = plan.config;
  let d = c.decoder;
  if o.readback == Readback::None {
    return Ok(comparisons);
  }
  let mut comparator = Comparator::new(1, Kernel::Auto)?;
  for (i, prompt) in plan.requests.iter().enumerate() {
    let consumed = prompt.len() + plan.expected[i].len() - 1;
    let previous = plan.requests[..i].iter().position(|p| p == prompt);
    let logits = o.readback == Readback::Logits;
    let fields = if logits {
      vec!["logits".to_owned()]
    } else {
      (o.cache_first_layer - 1..o.cache_last_layer)
        .flat_map(|layer| [format!("{layer}.keys"), format!("{layer}.values")])
        .collect()
    };
    for field in fields {
      let suffix = if logits {
        field.clone()
      } else {
        format!("layer.{field}")
      };
      let name = format!("measured.{i}.{suffix}");
      let path = actual.join(format!("{name}.bin"));
      let expected = request.join(format!("expected.{i}.{field}.bin"));
      let wide = !logits && dtype == Dtype::F32;
      let item = if wide { 4 } else { 2 };
      let elements = if logits {
        c.vocabulary
      } else {
        consumed * d.hidden
      };
      let len = if logits {
        elements * item
      } else {
        d.capacity * d.hidden * item
      };
      let meta = path.symlink_metadata()?;
      if !meta.is_file() || meta.len() != len as u64 {
        return Err(format!("Invalid size or type of OPT snapshot {name}").into());
      }
      let visible = consumed * d.head_dim() * item;
      let stride = d.capacity * d.head_dim() * item;
      let bytes = fs::read(&path)?;
      if !logits {
        let clean = bytes
          .chunks_exact(stride)
          .all(|h| h[visible..].iter().all(|&v| v == 0));
        checks.insert(format!("{name}.suffix"), clean);
      }
      if let Some(j) = previous {
        let prior = actual.join(format!("measured.{j}.{suffix}.bin"));
        checks.insert(format!("{name}.reset"), fs::read(prior)? == bytes);
      }
      let comparison = if wide {
        let reference = super::components::read(&expected, elements)?;
        let values: Vec<f32> = bytes
          .chunks_exact(stride)
          .flat_map(|head| head[..visible].chunks_exact(4))
          .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
          .collect();
        let mut report = super::diagnostics::compare(&values, &reference, 0.08, 0.02)?;
        report["passed"] = report["pass"].take();
        report
      } else {
        comparator
          .tensor(&Validate {
            expected,
            actual: path,
            prefixes: (!logits).then_some(Prefixes {
              visible: visible as u64,
              stride: stride as u64,
            }),
            dtype: TensorDtype::F16,
            elements: Some(elements as u64),
            row_elements: None,
            atol: 0.08,
            rtol: 0.02,
            bitwise: false,
          })?
          .summary
      };
      checks.insert(name.clone(), comparison["passed"] == true);
      comparisons.insert(name, comparison);
    }
  }
  Ok(comparisons)
}

pub fn evaluate(request: &Path, actual: &Path) -> Result<Value> {
  let (plan, reference) = checked_reference(request)?;
  let dtype = reference.cache_dtype;
  let o = &plan.options;
  let native = read_json(&actual.join("run.json"))?;
  let execution = read_json(&actual.join("execution.json"))?;
  let prep = read_json(&actual.join("preparation.json"))?;
  let init = read_json(&actual.join("initialization.json"))?;
  let mut schedule = Schedule::new(&plan, dtype, &init);
  let mut checks = Checks::new();
  checks.insert("release".into(), released(&native, &execution));
  checks.insert("options".into(), schedule.options(&init, &native));
  checks.insert(
    "weights".into(),
    prep["schema_version"] == 2 && prep["pack_id"] == o.pack_id,
  );
  let mut runs = Vec::new();
  let mut records = Vec::new();
  for (i, (prompt, tokens)) in plan.requests.iter().zip(&plan.expected).enumerate() {
    for repeat in 0..o.warmups + o.repeats {
      let (kind, iteration) = if repeat < o.warmups {
        ("warmup", repeat)
      } else {
        ("measured", repeat - o.warmups)
      };
      let mut name = format!("{kind}.{i}");
      if o.benchmark {
        name.push_str(&format!(".{iteration}"));
      }
      let file = format!("{name}.json");
      let mut row = read_json(&actual.join(&file))?;
      let matched = generation(&row, plan.config, prompt.len(), o.max_new_tokens, tokens)?;
      checks.insert(name.clone(), matched);
      checks.insert(format!("{name}.counts"), schedule.check(&row, i, repeat)?);
      if o.benchmark {
        records.push(json!({"name":name,"request_index":i,"iteration":iteration,
          "prompt_length":prompt.len(),"kind":kind,"result_file":file,"tokens_match":matched}));
      }
      if kind == "measured" {
        row["request_index"] = i.into();
        row["iteration"] = iteration.into();
        runs.push(row);
      }
    }
  }
  if o.benchmark {
    let expected = json!({"schema_version":2,"warmups":o.warmups,"repeats":o.repeats,
      "request_count":plan.requests.len(),"completed":true,"runs":records});
    checks.insert(
      "benchmark".into(),
      read_json(&actual.join("benchmark.json"))? == expected,
    );
  }
  checks.insert("counts".into(), schedule.total.complete(&native));
  let comparisons = snapshots(request, actual, &plan, dtype, &mut checks)?;
  let mut result = report(checks, runs, &native)?;
  result["comparisons"] = json!(comparisons);
  super::conversation::metrics(request, &plan, &mut result)?;
  Ok(result)
}
