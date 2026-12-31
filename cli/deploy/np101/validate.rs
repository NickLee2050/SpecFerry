//! Apply the same independent numerical and resource checks on EP and SoC.
use super::{opt, qwen};
use crate::validate::{Comparator, Kernel};
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::read_json, metrics::valid_intervals, qwen_plan::Request, Result,
};
use specferry_supervise::np101::policy::native_complete;
use std::{collections::BTreeMap, fs, path::Path};

pub(super) fn valid_timing(row: &Value, n: usize) -> Result<bool> {
  let intervals: Vec<f64> = serde_json::from_value(row["token_seconds"].clone())?;
  let number = |field: &str| row[field].as_f64().unwrap_or(-1.);
  let first = number("first_token_seconds");
  let wall = number("total_seconds");
  Ok(
    row["schema_version"] == 2
      && row["generated_tokens"] == n
      && row["decode_intervals"] == intervals.len()
      && number("state_preparation_seconds") >= 0.
      && (0.0..=first).contains(&number("prefill_seconds"))
      && if n == 0 {
        first == 0. && wall == 0. && intervals.is_empty()
      } else {
        first > 0. && valid_intervals(n, first, wall, &intervals)
      },
  )
}

pub fn evaluate(family: &str, request: &Path, actual: &Path) -> Result<Value> {
  match family {
    "opt" => opt::evaluate(request, actual),
    "qwen3_5" => evaluate_qwen(request, actual, "soc"),
    _ => Err("Unknown NP101 model family".into()),
  }
}

// Reset invalidates the prefix. A previously written but now masked suffix may
// remain in place. Slots above the highest written position must stay bit-zero.
fn visible_only(
  current: &[u8],
  prior: &[u8],
  capacity: usize,
  consumed: usize,
  high: usize,
) -> bool {
  const WIDTH: usize = 256 * 2;
  if capacity == 0
    || high > capacity
    || consumed > capacity
    || current.len() != 2 * capacity * WIDTH
    || (high > consumed && prior.len() != current.len())
  {
    return false;
  }
  (0..2).all(|head| {
    let at = |p| (head * capacity + p) * WIDTH;
    current[at(high.max(consumed))..at(capacity)]
      .iter()
      .all(|&b| b == 0)
      && (high <= consumed || current[at(consumed)..at(high)] == prior[at(consumed)..at(high)])
  })
}

pub(crate) fn evaluate_qwen(dir: &Path, actual: &Path, target: &str) -> Result<Value> {
  let request = Request::read(dir, target)?;
  qwen::validate_metadata(dir, &request, target)?;
  qwen::validate_reference(dir, &request)?;
  let reference = read_json(&dir.join("reference.json"))?;
  let native = read_json(&actual.join("run.json"))?;
  let init = read_json(&actual.join("initialization.json"))?;
  let opts = json!(request.options);
  let mut checks = BTreeMap::new();
  checks.insert(
    "initialization".to_owned(),
    init["schema_version"] == 2
      && init["pack_id"] == request.pack_id
      && init["capacity"] == request.config.capacity
      && init["initialize_seconds"].as_f64().is_some_and(|v| v >= 0.)
      && init["initialize_seconds"] == native["initialize_seconds"]
      && opts
        .as_object()
        .ok_or("Invalid Qwen options")?
        .iter()
        .all(|(key, v)| init.get(key) == Some(v)),
  );
  checks.insert(
    "release".to_owned(),
    native["schema_version"] == 2
      && native_complete(&native, &native, request.options.constant_limit())
      && native["completed_requests"] == request.repeats
      && native["pack_id"] == request.pack_id,
  );
  let mut comparator = Comparator::new(std::thread::available_parallelism()?.get(), Kernel::Auto)?;
  let tensors = comparator.np101_qwen(dir, actual)?;
  checks.insert("snapshots".to_owned(), tensors.summary["passed"] == true);
  let mut prior = BTreeMap::<&str, Vec<u8>>::new();
  let mut high = 0;
  let mut runs = Vec::new();
  for i in 0..request.repeats {
    let run = read_json(&actual.join(format!("measured.{i}.json")))?;
    let consumed = usize::try_from(run["consumed"].as_u64().ok_or("Missing consumed count")?)?;
    let count = run["tokens"]
      .as_array()
      .ok_or("Missing output tokens")?
      .len();
    checks.insert(
      format!("request.{i}"),
      valid_timing(&run, count)?
        && run["pack_id"] == request.pack_id
        && ["tokens", "consumed", "stop_reason"]
          .iter()
          .all(|k| run[*k] == reference[*k]),
    );
    for name in ["keys", "values", "hidden", "recurrent"] {
      let bytes = fs::read(actual.join(format!("measured.{i}.{name}.bin")))?;
      if matches!(name, "keys" | "values") {
        let previous = prior.get(name).map(Vec::as_slice).unwrap_or_default();
        checks.insert(
          format!("request.{i}.{name}.visibility"),
          visible_only(&bytes, previous, request.config.capacity, consumed, high),
        );
      }
      if i != 0 {
        let original = if i == 1 {
          &prior[name]
        } else {
          &fs::read(actual.join(format!("measured.0.{name}.bin")))?
        };
        checks.insert(format!("request.{i}.{name}.reset"), &bytes == original);
      }
      prior.insert(name, bytes);
    }
    high = high.max(consumed);
    runs.push(run);
  }
  let passed = checks.values().all(|&b| b);
  let perf = if passed {
    crate::bench::summarize(&runs)?.summary
  } else {
    Value::Null
  };
  Ok(
    json!({"passed":passed,"checks":checks,"comparisons":tensors.rows,
    "generations":runs,"performance":perf}),
  )
}

#[test]
fn reset_preserves_masked_slots_but_never_writes_past_the_high_water_mark() {
  let mut prior = vec![0; 2 * 4 * 512];
  prior[6 * 512] = 11;
  let mut current = prior.clone();
  current[4 * 512] = 12;
  assert!(visible_only(&current, &prior, 4, 1, 3));
  assert!(!visible_only(&current, &[], 4, 1, 3));
  current[6 * 512] = 0;
  assert!(!visible_only(&current, &prior, 4, 1, 3));
  current[6 * 512] = 11;
  current[3 * 512 + 1] = 0x80;
  assert!(!visible_only(&current, &prior, 4, 1, 3));
}
