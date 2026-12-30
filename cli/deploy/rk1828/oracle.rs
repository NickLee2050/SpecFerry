//! Independent Transformers references. Exchange one result per prompt, never per token.
use super::{reference, Worker};
use serde::Deserialize;
use serde_json::{json, Value};
use specferry_inference::Result;
use std::fs::{self, File};
use std::io::Write;
use std::num::NonZeroUsize;
use std::path::{absolute, PathBuf};

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "kebab-case", deny_unknown_fields)]
pub(super) enum Request {
  Portfolio {
    checkpoint: PathBuf,
    #[serde(default)]
    check_shapes: bool,
    greedy_ids: Option<PathBuf>,
    max_new: Option<NonZeroUsize>,
    threads: Option<NonZeroUsize>,
  },
  Qwen4 {
    reference: PathBuf,
    workload: PathBuf,
    ids: PathBuf,
    output: PathBuf,
    greedy: bool,
    capacity: Option<usize>,
    max_new_tokens: Option<NonZeroUsize>,
    threads: Option<NonZeroUsize>,
  },
  Dense {
    checkpoint: PathBuf,
    layers: Vec<usize>,
    ids: PathBuf,
    fixtures: Option<PathBuf>,
    runner: Option<PathBuf>,
    capacity: Option<usize>,
  },
}

fn generate(
  worker: &mut Worker,
  module: &'static str,
  mut params: Value,
  prompts: Value,
  maximum: Option<usize>,
  mut stream: Option<File>,
) -> Result<Value> {
  let requests = prompts.as_array().ok_or("Missing reference prompts")?;
  if requests.is_empty() {
    return Err("Empty reference batch".into());
  }
  let mut rows = Vec::new();
  for (index, request) in requests.iter().enumerate() {
    params["prompt"] = request.clone();
    params["first"] = json!(index == 0);
    params["last"] = json!(index + 1 == requests.len());
    let result = worker.call(module, params.clone())?;
    let row = reference::run(json!({"action":"generated","request":request,
       "tokens":result["tokens"],"elapsed":result["elapsed"],"text":result["text"],
       "maximum":maximum}))?;
    if let Some(out) = stream.as_mut() {
      writeln!(out, "{row}")?;
    }
    rows.push(row);
  }
  Ok(Value::Array(rows))
}

impl Request {
  pub(super) fn run(self, worker: &mut Worker) -> Result<Value> {
    match self {
      Self::Portfolio {
        checkpoint,
        check_shapes,
        greedy_ids,
        max_new,
        threads,
      } => {
        if check_shapes == greedy_ids.is_some() {
          return Err("Select exactly one of check_shapes or greedy_ids".into());
        }
        let module = "tools.reference.rk1828_portfolio";
        let checkpoint = absolute(checkpoint)?;
        let maximum = max_new.map_or(16, NonZeroUsize::get);
        let params = json!({"checkpoint":checkpoint,"check_shapes":check_shapes,
          "maximum":maximum,"threads":threads.map_or(8,NonZeroUsize::get)});
        let mut config = worker.call(module, params.clone())?;
        config["checkpoint"] = json!(checkpoint);
        let Some(ids) = greedy_ids else {
          config["action"] = json!("shapes");
          return reference::run(config);
        };
        config["action"] = json!("portfolio");
        config["ids"] = json!(ids);
        config["maximum"] = json!(maximum);
        let mut policy = reference::run(config)?;
        let ids: Vec<Value> = serde_json::from_value(
          policy
            .as_object_mut()
            .and_then(|p| p.remove("prompts"))
            .ok_or("Missing portfolio prompts")?,
        )?;
        let prompts = ids
          .into_iter()
          .map(|tokens| {
            let mut row = policy.clone();
            row["input_ids"] = tokens;
            row
          })
          .collect();
        generate(
          worker,
          module,
          params,
          Value::Array(prompts),
          Some(maximum),
          None,
        )
      }
      Self::Qwen4 {
        reference: root,
        workload,
        ids,
        output,
        greedy,
        capacity,
        max_new_tokens,
        threads,
      } => {
        if !greedy {
          return Err("Qwen4 requires explicit greedy=true".into());
        }
        let root = absolute(root)?;
        let rows = reference::run(json!({"action":"qwen4","reference":root,
          "ids":ids,"capacity":capacity.unwrap_or(512),
          "maximum":max_new_tokens.map_or(128,NonZeroUsize::get)}))?;
        let module = "qwen4.reference";
        let mut params = json!({"checkpoint":root.join("checkpoint"),
          "threads":threads.map_or(12,NonZeroUsize::get),"rows":rows});
        let observed = worker.call(module, params.clone())?;
        let mut matched = reference::run(json!({"action":"match","workload":workload,
          "rows":rows,"observed":observed}))?;
        let output = absolute(output)?;
        fs::create_dir_all(output.parent().ok_or("Invalid reference output")?)?;
        fs::create_dir(&output)?;
        let mut checks = File::create_new(output.join("tokenizer.json"))?;
        serde_json::to_writer_pretty(&mut checks, &matched["checks"])?;
        writeln!(checks)?;
        params.as_object_mut().unwrap().remove("rows");
        params["output"] = json!(output);
        generate(
          worker,
          module,
          params,
          matched["requests"].take(),
          None,
          Some(File::create_new(output.join("results.jsonl"))?),
        )
      }
      Self::Dense {
        checkpoint,
        layers,
        ids,
        fixtures,
        runner,
        capacity,
      } => {
        let capacity = capacity.unwrap_or(128);
        if layers.is_empty()
          || layers.windows(2).any(|p| p[0] >= p[1])
          || !matches!(capacity, 128 | 512)
        {
          return Err("Expected increasing dense layers and capacity 128 or 512".into());
        }
        let reports = worker.call(
          "tools.reference.rk1828_dense",
          json!({
            "checkpoint":absolute(checkpoint)?,"layers":layers,"ids":absolute(ids)?,
            "fixtures":fixtures.map(absolute).transpose()?,
            "runner":runner.map(absolute).transpose()?,"capacity":capacity
          }),
        )?;
        let rows = reports
          .as_array()
          .ok_or("Missing dense reference reports")?;
        if rows.len() != layers.len() || rows.iter().zip(layers).any(|(r, i)| r["layer"] != i) {
          return Err("Mismatched dense reference layers".into());
        }
        Ok(reports)
      }
    }
  }
}

#[test]
fn oracle_parameters() -> Result<()> {
  let mut worker = Worker::new(std::path::Path::new("."));
  for args in [
    json!({"action":"portfolio","checkpoint":"c","greedy_ids":"i","check_shapes":true}),
    json!({"action":"qwen4","reference":"c","workload":"w","ids":"i","output":"o","greedy":false}),
    json!({"action":"dense","checkpoint":"c","ids":"i","layers":[4,3]}),
  ] {
    let request = serde_json::from_value::<Request>(args)?;
    assert!(request.run(&mut worker).is_err());
  }
  Ok(())
}
