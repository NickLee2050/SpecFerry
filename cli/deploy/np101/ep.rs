//! Validate prepared inputs before acquiring an EP execution slot.
use super::{identity, qwen, sdk, validate};
use crate::np101::ep::{run_guarded, Options};
use clap::Args;
use serde_json::{json, Value};
use specferry_inference::Result;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Args)]
pub struct Run {
  /// Verified NP101 weight directory.
  #[arg(long)]
  deployment: PathBuf,
  /// Request including the execution plan, generation policy and references.
  #[arg(long)]
  request: PathBuf,
  /// Audited Qwen graph package.
  #[arg(long)]
  package: PathBuf,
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
    let model = self.package.canonicalize()?;
    let evidence = qwen::validate_package(&deployment, &model, &request, "ep")?;
    if evidence["sdk"] != serde_json::to_value(sdk(identity::EP_PROFILE, sdk_lib)?)? {
      return Err("Qwen EP SDK identity differs from the compiled model".into());
    }
    let binary = root.join("build/runtime/np101-ep/default/release/specferry_qwen_generate");
    let arguments = [
      deployment.into_os_string(),
      model.into_os_string(),
      request.clone().into_os_string(),
      device.clone().into_os_string(),
    ];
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
      |_| validate::evaluate(&request, &device, "ep"),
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
