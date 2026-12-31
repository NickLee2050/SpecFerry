//! Offline timing analysis. No device discovery, runtime loading or subprocesses.
use crate::common::{Query, Report};
use serde::Deserialize;
use serde_json::{json, Value};
use specferry_inference::metrics::{decode_rate, output_rate};
use std::collections::{BTreeMap, HashSet};
use std::io::{IsTerminal, Read};
use std::path::Path;

#[derive(Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Row {
  request: String,
  phase: String,
  role: String,
  api: String,
  count: u64,
  completed: u64,
  exceptions: u64,
  nested_count: u64,
  total_seconds: f64,
  min_seconds: f64,
  max_seconds: f64,
}

impl Row {
  fn kind(&self) -> &'static str {
    match self.api.as_str() {
      "vsi_nn_RunGraph" | "vxProcessGraph" => "graph",
      "vsi_nn_CopyDataToTensor"
      | "vsi_nn_ConvertTensorToData"
      | "vxMapTensorPatch"
      | "vxUnmapTensorPatch" => "io",
      "vsi_nn_VerifyGraph" | "vxVerifyGraph" => "verify",
      "vsi_nn_SetupGraph" => "setup",
      _ => "other",
    }
  }
  fn measured(&self) -> bool {
    matches!(self.phase.as_str(), "prefill" | "decode")
  }
  fn compilation(&self) -> bool {
    matches!(self.kind(), "setup" | "verify")
  }
  fn validate(&self) -> Query<()> {
    let t = self.total_seconds;
    let eps = 1e-9_f64.max(t * 1e-10);
    if ![t, self.min_seconds, self.max_seconds]
      .iter()
      .all(|v| v.is_finite())
      || self.count == 0
      || self.completed.checked_add(self.exceptions) != Some(self.count)
      || self.nested_count > self.count
      || self.min_seconds < 0.
      || t < 0.
      || self.min_seconds > self.max_seconds
      || t < self.count as f64 * self.min_seconds - eps
      || t > self.count as f64 * self.max_seconds + eps
      || self.api.is_empty()
      || [&self.request, &self.phase, &self.role, &self.api]
        .iter()
        .any(|v| v.contains(['\t', '\r', '\n']))
    {
      return Err(format!(
        "Invalid SDK aggregate for {}/{}",
        self.request, self.api
      ));
    }
    Ok(())
  }
}

#[derive(Deserialize)]
struct Generation {
  tokens: Vec<u64>,
  consumed: Option<usize>,
  prefill_seconds: f64,
  first_token_seconds: f64,
  total_seconds: f64,
}
impl Generation {
  fn validate(&self) -> Query<()> {
    if self.prefill_seconds < 0.
      || self.prefill_seconds > self.first_token_seconds
      || self.first_token_seconds > self.total_seconds
    {
      return Err("Invalid generation wall times".into());
    }
    Ok(())
  }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
  request: String,
  prompt_length: usize,
  generation: Generation,
  expected_tokens: Option<Vec<u64>>,
}

fn sample(rows: &[Row], req: Request) -> Query<Value> {
  let Request {
    request,
    prompt_length,
    generation: g,
    expected_tokens,
  } = req;
  if prompt_length == 0 {
    return Err("prompt_length must be positive".into());
  }
  let consumed = g
    .consumed
    .filter(|n| *n >= prompt_length)
    .ok_or("generation consumed count is smaller than the prompt")?;
  let steps = consumed - prompt_length;
  g.validate()?;
  let mut times: BTreeMap<&str, BTreeMap<&str, f64>> = BTreeMap::new();
  let mut counts: BTreeMap<&str, BTreeMap<&str, u64>> = BTreeMap::new();
  let mut graph_counts: BTreeMap<&str, u64> = BTreeMap::new();
  let mut hotspots = vec![];
  let mut excluded = vec![];
  let mut risks = vec![];
  let mut compilation = false;
  let mut accounted = 0.;
  let mut reset = 0.;
  let mut outer = HashSet::new();
  let add = |v: &mut u64, n: u64| -> Query<()> {
    *v = v.checked_add(n).ok_or("SDK count overflow")?;
    Ok(())
  };
  for row in rows.iter().filter(|r| r.request == request) {
    let (phase, role, api) = (row.phase.as_str(), row.role.as_str(), row.api.as_str());
    add(
      counts.entry(phase).or_default().entry(api).or_default(),
      row.count,
    )?;
    let label = format!("{phase}/{role}/{api}");
    if row.measured() && row.compilation() {
      compilation = true;
      risks.push(format!("{label}: runtime compilation observed"));
    }
    if row.exceptions > 0 {
      risks.push(format!("{label}: {} exception spans", row.exceptions));
    }
    if row.nested_count > 0 {
      let qualifier = if row.nested_count < row.count {
        "mixed outer/nested"
      } else {
        "nested"
      };
      risks.push(format!("{label}: {qualifier} aggregate excluded"));
      excluded.push(row);
      continue;
    }
    let t = row.total_seconds;
    *times
      .entry(row.kind())
      .or_default()
      .entry(phase)
      .or_default() += t;
    if row.kind() == "graph" {
      add(graph_counts.entry(phase).or_default(), row.count)?;
      outer.insert((phase, role));
      if row.measured() {
        hotspots.push(json!({"phase":phase,"role":role,"api":api,"seconds":t,"count":row.count}));
      }
    }
    if row.measured() {
      accounted += t
    } else if phase == "reset" {
      reset += t
    } else {
      risks.push(format!("{label}: outside generation/reset phases"))
    }
  }
  if counts.is_empty() {
    return Err(format!("no SDK summary rows for request {request}"));
  }
  if !accounted.is_finite()
    || !reset.is_finite()
    || times
      .values()
      .flat_map(|v| v.values())
      .any(|x| !x.is_finite())
  {
    return Err("SDK timing overflow".into());
  }
  let first = g.first_token_seconds;
  let wall = g.total_seconds;
  let residual = wall - accounted;
  if residual < -1e-6_f64.max(wall * 0.005) {
    risks.push(
      "accounted SDK spans exceed generation wall time; inspect overlap or phase labels".into(),
    );
  }
  let missing =
    !graph_counts.contains_key("prefill") || (steps > 0 && !graph_counts.contains_key("decode"));
  if missing {
    risks.push("expected prefill/decode graph spans are missing".into())
  }
  let complete = !missing
    && !excluded.iter().any(|r| {
      r.measured()
        && (r.compilation()
          || (r.kind() == "graph"
            && (r.nested_count < r.count || !outer.contains(&(r.phase.as_str(), r.role.as_str())))))
    });
  let graph = times.remove("graph").unwrap_or_default();
  let pre = graph.get("prefill").copied().unwrap_or_default();
  let dec = graph.get("decode").copied().unwrap_or_default();
  hotspots.sort_by(|a, b| {
    b["seconds"]
      .as_f64()
      .unwrap()
      .total_cmp(&a["seconds"].as_f64().unwrap())
  });
  let n = g.tokens.len();
  let mut out = json!({
    "request":request,"prompt_length":prompt_length,"consumed":consumed,"generated_count":n,
    "tokens":g.tokens,"tokens_match_expected":expected_tokens.map(|ids|ids==g.tokens),
    "decode_steps":steps,"graph_seconds_by_phase":graph,
    "io_seconds_by_phase":times.remove("io").unwrap_or_default(),
    "runtime_verify_seconds_by_phase":times.remove("verify").unwrap_or_default(),
    "runtime_setup_seconds_by_phase":times.remove("setup").unwrap_or_default(),
    "other_sdk_seconds_by_phase":times.remove("other").unwrap_or_default(),
    "runtime_compilation_observed":compilation,"counts_by_phase":counts,
    "graph_counts_by_phase":graph_counts,"reset_seconds":reset,
    "reset_timing_scope":"observed outer SDK spans before generation wall timer",
    "graph_total_seconds":pre+dec,"graph_attribution_complete":complete,
    "graph_timing_scope":concat!("outer graph calls excluding separately timed outer ",
      "Verify/Setup; ",
      "nested compilation prevents pure graph attribution"),
    "graph_decode_ms_per_token":(complete && steps>0).then(||1000.*dec/steps as f64),
    "graph_decode_tokens_per_second":(complete && steps>0 && dec>0.).then(||steps as f64/dec),
    "graph_prefill_ms_per_input":complete.then(||1000.*pre/prompt_length as f64),
    "wall_prefill_seconds":g.prefill_seconds,"wall_first_token_seconds":first,
    "wall_total_seconds":wall,"wall_decode_seconds":wall-first,
    "wall_output_tokens_per_second":output_rate(n,wall),
    "wall_decode_tokens_per_second":decode_rate(n,first,wall),
    "accounted_generation_sdk_seconds":accounted,"unattributed_generation_seconds":residual,
    "unattributed_scope":"unmeasured CPU work and SDK boundaries; not device stall time"
  });
  out["role_hotspots"] = json!(hotspots);
  out["excluded_nested_rows"] = json!(excluded);
  out["attribution_risks"] = json!(risks);
  Ok(out)
}

fn spread(samples: &[Value]) -> Query<Value> {
  if samples.is_empty() {
    return Err("at least one performance sample is required".into());
  }
  let mut metrics = json!({});
  for name in [
    "graph_total_seconds",
    "graph_decode_ms_per_token",
    "graph_decode_tokens_per_second",
    "graph_prefill_ms_per_input",
    "reset_seconds",
    "wall_prefill_seconds",
    "wall_first_token_seconds",
    "wall_total_seconds",
    "wall_decode_seconds",
    "wall_output_tokens_per_second",
    "wall_decode_tokens_per_second",
    "accounted_generation_sdk_seconds",
    "unattributed_generation_seconds",
  ] {
    let mut v = samples
      .iter()
      .map(|s| &s[name])
      .filter(|v| !v.is_null())
      .map(|x| x.as_f64().ok_or("invalid performance metric"))
      .collect::<Result<Vec<_>, _>>()?;
    v.sort_by(f64::total_cmp);
    let n = v.len();
    metrics[name] = if n == 0 {
      Value::Null
    } else {
      json!({"median":v[(n-1)/2]/2.+v[n/2]/2.,"min":v[0],"max":v[n-1],"count":n})
    }
  }
  Ok(json!({"sample_count":samples.len(),"metrics":metrics,"samples":samples}))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
enum Analysis {
  Generations(Vec<Value>),
  Samples(Vec<Value>),
  Sdk {
    #[serde(default)]
    rows: Option<Vec<Row>>,
    #[serde(default)]
    summary: Option<std::path::PathBuf>,
    requests: Vec<Request>,
  },
}
fn analyze(data: Analysis, base: &Path) -> Query<Report> {
  let mut report = Report::new(&[
    "request",
    "generated_count",
    "graph_total_seconds",
    "wall_total_seconds",
    "graph_attribution_complete",
    "measured_requests",
    "generated_tokens",
    "ttft_seconds",
    "decode_tokens_per_second",
    "sample_count",
  ]);
  match data {
    Analysis::Generations(runs) => report.rows.push(crate::bench::summarize(&runs)?.summary),
    Analysis::Samples(values) => report.rows.push(spread(&values)?),
    Analysis::Sdk {
      rows,
      summary,
      requests,
    } => {
      let rows = match (rows, summary) {
        (Some(rows), None) => rows,
        (None, Some(path)) => csv::ReaderBuilder::new()
          .delimiter(b'\t')
          .from_path(base.join(path))
          .map_err(|e| e.to_string())?
          .deserialize()
          .collect::<Result<Vec<Row>, _>>()
          .map_err(|e| e.to_string())?,
        _ => return Err("Specify either SDK rows or a summary file".into()),
      };
      if rows.is_empty() {
        return Err("Missing SDK summary rows".into());
      }
      let mut seen = HashSet::new();
      for row in &rows {
        row.validate()?;
        if !seen.insert((&row.request, &row.phase, &row.role, &row.api)) {
          return Err("duplicate SDK aggregate".into());
        }
      }
      report.summary = json!({"validated_rows":rows.len()});
      for req in requests {
        report.rows.push(sample(&rows, req)?);
      }
    }
  }
  Ok(report)
}

pub(crate) fn report(root: &Path) -> Query<Report> {
  let input: Box<dyn Read> = if root.is_file() {
    Box::new(std::fs::File::open(root).map_err(|e| e.to_string())?)
  } else if !std::io::stdin().is_terminal() {
    Box::new(std::io::stdin().lock())
  } else {
    return Err("Supply NP101 timing JSON through stdin or --location FILE".into());
  };
  let data = serde_json::from_reader(std::io::BufReader::new(input)).map_err(|e| e.to_string())?;
  let base = if root.is_file() {
    root.parent().unwrap_or(Path::new("."))
  } else {
    Path::new(".")
  };
  analyze(data, base)
}

#[test]
fn sdk_spans_exclude_reset_nested_graphs_and_distinguish_waits() {
  let tmp = tempfile::tempdir().unwrap();
  let input = json!({"sdk":{"summary":"sdk-summary.tsv","requests":[{
    "request":"hot","prompt_length":5,"generation":{"tokens":[21,22,23,24],"consumed":8,
      "prefill_seconds":4.1, "first_token_seconds":4.6,"total_seconds":13.}
  }]}});
  let header = concat!(
    "request\tphase\trole\tapi\tcount\ttotal_seconds\tmin_seconds\t",
    "max_seconds\tcompleted\texceptions\tnested_count\n"
  );
  let row = |phase: &str, api: &str, n: u64, t: f64, nested: u64| {
    let dt = t / n as f64;
    format!("hot\t{phase}\tffn\t{api}\t{n}\t{t}\t{dt}\t{dt}\t{n}\t0\t{nested}\n")
  };
  let data = [
    header.to_owned(),
    row("reset", "vxMapTensorPatch", 1, 1000., 0),
    row("prefill", "vsi_nn_RunGraph", 2, 4., 0),
    row("decode", "vsi_nn_RunGraph", 3, 6., 0),
    row("decode", "vxProcessGraph", 3, 5., 3),
    row("decode", "vxMapTensorPatch", 1, 0.5, 0),
    row("decode", "vxVerifyGraph", 1, 1., 0),
    row("decode", "vsi_nn_SetupGraph", 1, 0.5, 0),
  ]
  .concat();
  let run = |text: &str| {
    std::fs::write(tmp.path().join("sdk-summary.tsv"), text).unwrap();
    analyze(serde_json::from_value(input.clone()).unwrap(), tmp.path())
  };
  let report = run(&data).unwrap();
  let sample = &report.rows[0];
  assert_eq!(sample["accounted_generation_sdk_seconds"], 12.);
  assert_eq!(sample["graph_total_seconds"], 10.);
  assert_eq!(sample["runtime_verify_seconds_by_phase"]["decode"], 1.);
  assert_eq!(sample["reset_seconds"], 1000.);
  assert_eq!(sample["excluded_nested_rows"].as_array().unwrap().len(), 1);
  assert_eq!(sample["wall_decode_tokens_per_second"], 3. / (13. - 4.6));
  assert!(run(&(data.clone() + &row("decode", "vxVerifyGraph", 1, 1., 0))).is_err());
  assert!(run(&data.replace("1000", "NaN")).is_err());
}
