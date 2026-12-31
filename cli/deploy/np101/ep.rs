//! Validate prepared inputs before acquiring an EP execution slot.
use super::{identity, opt, qwen, sdk, validate};
use crate::np101::ep::{run_guarded, Options};
use clap::Args;
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::{read_json, Dtype},
  opt_plan::{ModelConfig, ResidentOptions},
  Result,
};
use std::{
  ffi::OsString,
  path::{Path, PathBuf},
};

#[derive(Debug, Clone, Args)]
pub struct Run {
  #[arg(long,value_parser=["opt","qwen3_5"])]
  family: String,
  /// Verified NP101 weight directory.
  #[arg(long)]
  deployment: PathBuf,
  /// Request including the execution plan, generation policy and references.
  #[arg(long)]
  request: PathBuf,
  /// Qwen graph directory. OPT reads the bundle-relative path from its request.
  #[arg(long)]
  package: Option<PathBuf>,
  #[arg(long)]
  output: PathBuf,
  /// Validate files and preview arguments without opening the device.
  #[arg(long)]
  prepare_only: bool,
  #[command(flatten)]
  options: Options,
}

impl Run {
  pub fn run(&self, root: &Path) -> Result<Value> {
    let request = self.request.canonicalize()?;
    let deployment = self.deployment.canonicalize()?;
    let out = std::path::absolute(&self.output)?;
    let device = out.join("device");
    let sdk_lib = Path::new("/usr/lib/ljmicro");
    let mut arguments: Vec<OsString> = vec![deployment.clone().into_os_string()];
    let (program, resident) = match self.family.as_str() {
      "qwen3_5" => {
        let model = self
          .package
          .as_deref()
          .ok_or("Qwen requires --package")?
          .canonicalize()?;
        let evidence = qwen::validate_package(&deployment, &model, &request, "ep")?;
        if evidence["sdk"] != serde_json::to_value(sdk(identity::EP_PROFILE, sdk_lib)?)? {
          return Err("Qwen EP SDK identity differs from the compiled model".into());
        }
        arguments.push(model.into_os_string());
        ("specferry_qwen_generate", false)
      }
      "opt" => {
        if self.package.is_some() {
          return Err("Specify the OPT package in its request".into());
        }
        let weights = opt::verify_export(&deployment)?;
        let config = ModelConfig::open(&request)?;
        if read_json(&request.join("run-options.json"))?
          .get("variant")
          .is_some()
        {
          let plan = opt::validate_request(&request)?;
          let options = &plan.options;
          if weights["pack_id"] != options.pack_id {
            return Err("OPT request and deployment differ".into());
          }
          if let Some(dir) = options.package_dir(&request)? {
            let package = opt::verify_package(&dir, &weights, sdk_lib)?;
            package.resolve(options)?;
            if package.capacity != config.decoder.capacity
              || package.sdk.profile != identity::EP_PROFILE
            {
              return Err("OPT package capacity or SDK profile differs".into());
            }
            if let Some(graph) = package.graph("fullgraph", None) {
              let dtype = graph.metadata.cache_dtype.unwrap_or(Dtype::F32);
              if read_json(&request.join("reference.json"))?["cache_dtype"]
                != serde_json::to_value(dtype)?
              {
                return Err("OPT reference and package cache types differ".into());
              }
            }
          }
          ("specferry_opt_graph_generate", false)
        } else {
          let options = ResidentOptions::open(&request)?;
          if weights["pack_id"] != options.pack_id {
            return Err("Resident request and deployment differ".into());
          }
          if self.options.board_power_cycled || self.options.numerical_diagnostic {
            return Err("Recovery requires a prepared independent numerical reference".into());
          }
          ("specferry_opt_generate", true)
        }
      }
      _ => return Err("Unknown NP101 EP model".into()),
    };
    let binary = root
      .join("build/runtime/np101-ep/default/release")
      .join(program);
    arguments.extend([
      request.clone().into_os_string(),
      device.clone().into_os_string(),
    ]);
    if self.prepare_only {
      return Ok(json!({"binary":binary,
        "arguments":arguments.iter().map(|s|s.to_string_lossy()).collect::<Vec<_>>(),
        "executed":false}));
    }
    if out.try_exists()? {
      return Err("EP output directory already exists".into());
    }
    let report = run_guarded(
      root,
      &binary,
      &arguments,
      &out,
      sdk_lib,
      &self.options,
      |_| {
        if resident {
          opt::evaluate_resident(&deployment, &request, &device)
        } else if self.family == "qwen3_5" {
          validate::evaluate_qwen(&request, &device, "ep")
        } else {
          opt::evaluate(&request, &device)
        }
      },
    )?;
    if report["passed"] != true {
      return Err(
        format!(
          "EP validation failed; see {}",
          out.join("health.json").display()
        )
        .into(),
      );
    }
    Ok(report)
  }
}
