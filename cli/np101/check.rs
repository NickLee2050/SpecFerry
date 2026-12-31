//! Bounded EP operator checks. Model checks require their own reference fixtures.
use super::ep;
use crate::deploy::np101::opt;
use clap::{Args, Subcommand};
use serde_json::{json, Value};
use specferry_inference::{fp16, Result};
use specferry_supervise::np101::{optional, save};
use std::{
  collections::BTreeMap,
  ffi::OsString,
  fs,
  path::{Path, PathBuf},
};

#[derive(Debug, Clone, Args)]
pub struct Check {
  #[command(subcommand)]
  case: Case,
  #[arg(long, global = true)]
  output: Option<PathBuf>,
  #[arg(long,global=true,default_value_t=120,value_parser=clap::value_parser!(u32).range(1..=300))]
  timeout: u32,
  #[arg(long, global = true)]
  sudo_read_only: bool,
  #[arg(long, global = true)]
  prepare_only: bool,
  #[arg(long, global = true)]
  sdk_timing: bool,
  #[arg(long, global = true)]
  trace_driver: bool,
}

#[derive(Debug, Clone, Subcommand)]
enum Case {
  Lookup {
    #[arg(long,value_parser=["gather","embedding"])]
    operator: String,
  },
  Projection {
    #[arg(long,value_parser=["matmul-add","mapped-readback"])]
    operator: String,
  },
  Fp16Preservation {
    #[arg(long,value_parser=["add","select"])]
    operator: String,
  },
  Sampling {
    #[arg(long,default_value="F16_TO_F32",value_parser=["F16","F32","F16_TO_F32"])]
    dtype: String,
    #[arg(long, default_value_t = 8)]
    classes: usize,
    #[arg(long, default_value_t = 4096)]
    samples: usize,
  },
  Kv,
  CacheAppend,
  Memory,
  /// Run an independently prepared OPT decoder, teacher, IO or selection check.
  Opt {
    #[arg(long)]
    fixture: PathBuf,
    /// Required for real checkpoints. Selection has synthetic weights.
    #[arg(long)]
    deployment: Option<PathBuf>,
  },
  CompiledGraph {
    #[arg(long)]
    fixture: PathBuf,
    #[arg(long)]
    repeat: bool,
  },
  /// Check OPT C64 with direct SDK port bindings and a separate full-cache commit graph.
  CompiledModel {
    #[arg(long)]
    deployment: PathBuf,
    #[arg(long)]
    request: PathBuf,
  },
}

impl Check {
  pub fn run(&self, root: &Path) -> Result<Value> {
    let out = std::path::absolute(self.output.as_ref().ok_or("specify --output")?)?;
    let device = out.join("device");
    let mut args: Vec<OsString> = vec![device.clone().into_os_string()];
    let mut op = |name, value: &String| {
      args.push(value.into());
      name
    };
    let stem = match &self.case {
      Case::Lookup { operator } => op("lookup", operator),
      Case::Projection { operator } => op("projection", operator),
      Case::Fp16Preservation { operator } => op("fp16_preservation", operator),
      Case::CacheAppend => {
        args.push("2".into());
        "cache_append"
      }
      Case::Kv => "kv_cache",
      Case::Memory => "memory",
      Case::Opt {
        fixture,
        deployment,
      } => {
        let (name, arguments) = opt::component_arguments(fixture, deployment.as_deref(), &device)?;
        args = arguments;
        name
      }
      Case::CompiledGraph { fixture, repeat } => {
        args.insert(0, fixture.canonicalize()?.into_os_string());
        if *repeat {
          args.push("12".into());
        }
        "compiled_graph"
      }
      Case::CompiledModel {
        deployment,
        request,
      } => {
        opt::model_check::validate(deployment, request)?;
        args.insert(0, request.canonicalize()?.into_os_string());
        args.insert(0, deployment.canonicalize()?.into_os_string());
        "compiled_model"
      }
      Case::Sampling {
        dtype,
        classes,
        samples,
      } => {
        if !(8..=50272).contains(classes) || classes % 8 != 0 || !(1..=8192).contains(samples) {
          return Err("expected 8..50272 classes (multiple of 8) and 1..8192 samples".into());
        }
        args.extend([dtype.clone(), classes.to_string(), samples.to_string()].map(OsString::from));
        "sampling"
      }
    };
    let binary = root
      .join("build/runtime/np101-ep/default/release")
      .join(format!("np101_{stem}_check"));
    if self.prepare_only {
      return Ok(json!({"executed":false,"binary":binary,
        "arguments":args.iter().map(|s|s.to_string_lossy()).collect::<Vec<_>>()}));
    }
    if out.try_exists()? {
      return Err("probe destination must be new".into());
    }
    let options = ep::Options {
      timeout: self.timeout,
      sudo_read_only: self.sudo_read_only,
      trace_driver: self.trace_driver,
      sdk_timing: self.sdk_timing,
      ..Default::default()
    };
    let mut report = ep::run_guarded(
      root,
      &binary,
      &args,
      &out,
      Path::new("/usr/lib/ljmicro"),
      &options,
      |evidence| match &self.case {
        Case::Sampling {
          dtype,
          classes,
          samples,
        } => samples_report(&device, dtype, *classes, *samples, evidence),
        Case::Opt { fixture, .. } => opt::evaluate_component(fixture, &device),
        Case::CompiledModel { request, .. } => opt::model_check::evaluate(request, &device),
        Case::CompiledGraph { .. } => {
          let run = optional(&device.join("execution.json"))?;
          Ok(
            json!({"passed":run["released"]==true && run["numerical_passed"]==true
              && run["requested_runs"]==run["completed_runs"],"native":run}),
          )
        }
        _ => Ok(json!({"passed":true,"hardware_execution_proven":false})),
      },
    )?;
    report["status"] = json!(if report["passed"] == true {
      "numerical_pass"
    } else {
      "failed"
    });
    report["output"] = json!(out);
    save(&out.join("result.json"), &report)?;
    Ok(report)
  }
}

/// Six-sigma bounds on marginal distributions. No assumption about the SDK RNG algorithm.
fn frequencies(values: &[i32], classes: Option<usize>, expected: [f64; 8]) -> Value {
  let mut observed = [0.; 8];
  let n = values.len() as f64;
  for &x in values {
    let i = x as usize;
    if let Some(bin) = observed.get_mut(classes.map_or(i, |c| i * 8 / c)) {
      *bin += 1. / n;
    }
  }
  let limits = expected.map(|p| 6. * (p * (1. - p) / n).sqrt() + 2. / n);
  let passed = (0..8).all(|i| (observed[i] - expected[i]).abs() <= limits[i]);
  json!({"passed":passed,"observed":observed,"expected":expected,"absolute_limits":limits})
}

fn samples_report(
  dir: &Path,
  dtype: &str,
  classes: usize,
  count: usize,
  evidence: &Value,
) -> Result<Value> {
  let mut checks = json!({});
  let mut cases = BTreeMap::new();
  for name in [
    "uniform.0",
    "uniform.1",
    "uniform.2",
    "counter",
    "weighted",
    "last",
    "fresh",
  ] {
    let file = dir.join(format!("{name}.bin"));
    let mut values = Vec::<i32>::new();
    if file.is_file() && file.metadata()?.len() == (4 * count) as u64 {
      let bytes = fs::read(&file)?;
      values.extend(
        bytes
          .chunks_exact(4)
          .map(|c| i32::from_le_bytes(c.try_into().unwrap())),
      );
    }
    let bad = values
      .iter()
      .filter(|&&x| x < 0 || x as usize >= classes)
      .count();
    checks[format!("{name}.range")] = json!({"passed":values.len()==count && bad==0,
      "sample_count":values.len(),"out_of_range":bad,
      "minimum":values.iter().min(),"maximum":values.iter().max()});
    cases.insert(name, values);
  }
  let uniform = &cases["uniform.0"];
  for (name, other, equal) in [
    ("repeat", "uniform.2", true),
    ("fresh", "fresh", true),
    ("changed_seed", "uniform.1", false),
    ("changed_counter", "counter", false),
  ] {
    checks[name] = json!({"passed":(uniform==&cases[other])==equal});
  }
  checks["last_token"] = json!({"passed":cases["last"].len()==count &&
    cases["last"].iter().all(|&x|x==classes as i32-1)});
  if checks["uniform.0.range"]["passed"] == true {
    checks["uniform_frequency"] = frequencies(uniform, Some(classes), [0.125; 8]);
  }
  if checks["weighted.range"]["passed"] == true {
    let weights: [f64; 8] = std::array::from_fn(|i| {
      let x = ((i + 1) as f32).ln();
      let logit = if dtype == "F32" {
        x
      } else {
        fp16::to_float(fp16::from_float(x))
      };
      f64::from(logit).exp()
    });
    let total: f64 = weights.iter().sum();
    let weighted = &cases["weighted"];
    checks["weighted_frequency"] = frequencies(weighted, None, weights.map(|w| w / total));
    checks["suppressed_tokens"] = json!({"passed":weighted.iter().all(|&x|x<8)});
  }
  let state = optional(&dir.join("execution.json"))?;
  checks["lifecycle"] = json!({"passed":ep::clean_execution(evidence)
    && state["status"]=="executed" && state["released"]==true});
  let failed: Vec<_> = checks
    .as_object()
    .unwrap()
    .iter()
    .filter_map(|(name, v)| (v["passed"] != true).then_some(name))
    .collect();
  Ok(
    json!({"passed":failed.is_empty(),"dtype":dtype,"classes":classes,"samples_per_case":count,
    "checks":checks,"failures":failed,"hardware_execution_proven":false}),
  )
}

#[test]
fn categorical_marginals_require_exact_count_valid_range_seed_counter_and_release() -> Result<()> {
  let dir = tempfile::tempdir()?;
  let root = dir.path();
  save(
    &root.join("execution.json"),
    &json!({"status":"executed","released":true}),
  )?;
  let write = |name: &str, values: Vec<i32>| {
    fs::write(
      root.join(format!("{name}.bin")),
      values
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect::<Vec<_>>(),
    )
  };
  let uniform: Vec<_> = (0..4096).map(|i| i % 8).collect();
  for case in ["uniform.0", "uniform.2", "fresh"] {
    write(case, uniform.clone())?;
  }
  for case in ["uniform.1", "counter"] {
    write(case, uniform.iter().rev().copied().collect())?;
  }
  write(
    "weighted",
    [114, 228, 341, 455, 569, 683, 796, 910]
      .into_iter()
      .enumerate()
      .flat_map(|(x, n)| std::iter::repeat_n(x as i32, n))
      .collect(),
  )?;
  write("last", vec![7; 4096])?;
  let e = json!({"returncode":0,"process_group_exited":true,"remaining_processes":[],
    "device_recovery_required":false,"timeout":false});
  let check = |e: &Value| samples_report(root, "F16_TO_F32", 8, 4096, e);
  assert_eq!(check(&e)?["passed"], true);
  for (name, value) in [
    ("returncode", json!(-11)),
    ("process_group_exited", json!(false)),
    ("device_recovery_required", json!(true)),
  ] {
    let mut bad = e.clone();
    bad[name] = value;
    assert_eq!(check(&bad)?["passed"], false);
  }
  for token in [0, 8] {
    write("weighted", vec![token; 4096])?;
    let bad = check(&e)?;
    assert_eq!(bad["passed"], false);
    assert_eq!(
      bad["checks"]["weighted.range"]["out_of_range"],
      if token == 0 { 0 } else { 4096 }
    );
  }
  write("weighted", vec![])?;
  assert_eq!(check(&e)?["checks"]["weighted.range"]["passed"], false);
  Ok(())
}
