//! Offline packaging only. Verification here does not admit a device run.
mod graphs;
mod manifest;
pub(crate) mod np101;
pub(crate) mod onnx;
mod preparation;
mod reference;
pub(crate) mod rk1828;
mod session;
mod weights;
pub(crate) use manifest::transfer_identity;

use crate::common::Report;
use clap::Subcommand;
use serde_json::json;
use specferry_inference::Result;
use std::ffi::CString;
use std::fs;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};

#[derive(Subcommand)]
pub enum Package {
  /// Fetch the pinned OPT-350M checkpoint through the Hugging Face CLI.
  Download(np101::download::Download),
  /// Check generation outputs, state and release against an independent NP101 fixture.
  Evaluate {
    #[arg(long,value_parser=["qwen3_5","opt"])]
    family: String,
    #[arg(long,value_parser=["ep","soc"])]
    target: String,
    #[arg(long)]
    request: PathBuf,
    #[arg(long)]
    actual: PathBuf,
  },
  /// Export and prepare NP101 OPT deployments and requests offline.
  #[command(subcommand)]
  Opt(np101::opt::OptAction),
  /// Export, prepare and check Qwen3.5 assets for NP101.
  #[command(subcommand)]
  Qwen(np101::qwen::QwenAction),
  /// Export or transform RK1828 ONNX and plan offline reference checks from JSON on stdin.
  #[command(name = "rk1828")]
  Rk1828,
  /// Package the Qwen4 embeddings together with the supplied rotary tables.
  #[command(name = "pack-qwen4-inputs")]
  Qwen4Inputs(graphs::Qwen4Inputs),
  /// Publish an offline NP101 SoC bundle with an explicit deployment and request.
  Bundle(np101::bundle::Prepare),
  /// Check NP101 SoC preparation options from a file or stdin, without accessing devices.
  CheckPreparation {
    /// Input JSON file. Omit to read stdin.
    #[arg(long)]
    config: Option<PathBuf>,
  },
  /// Verify an NP101 weight pack and its native index in one pass.
  VerifyWeights {
    /// Directory with weights, index and deployment manifest.
    #[arg(long)]
    directory: PathBuf,
  },
  /// Package local RK1828 single-core Qwen3.5 or Gemma4 graphs for four-card M1.
  PackGraphs(graphs::PackGraphs),
  /// Package a Gemma4-E4B graph bank, optionally checking a paired M1/M128 plan.
  #[command(name = "pack-e4b-bank")]
  PackE4bBank(graphs::PackE4bBank),
  /// Package Gemma4-12B M64/M128 graphs or M128/M1 shape pairs.
  #[command(name = "pack-12b-bank")]
  PackUnifiedBank(graphs::PackUnifiedBank),
  /// Assemble a local four-card Qwen4-9B-A3B C128 general-graph package.
  #[command(name = "pack-qwen4")]
  PackQwen4(graphs::PackQwen4),
  /// Write a compact Qwen4 context patch with the complete destination manifest.
  #[command(name = "patch-qwen4")]
  PatchQwen4(graphs::PatchQwen4),
  /// Package a local C2048 M128 export or a vendor RK1828 Session.
  PackSession {
    /// Matching embedding tables, or the flat vendor directory with all original files.
    #[arg(long)]
    tables: PathBuf,
    /// Vendor package layout. The Firefly 12B package remains on hold for board use.
    #[arg(long, value_enum, conflicts_with_all = ["model", "tail"])]
    vendor: Option<session::Vendor>,
    /// First or only local compiled model, with .weight and .safetensors siblings.
    #[arg(long, required_unless_present = "vendor")]
    model: Option<PathBuf>,
    #[arg(long)]
    output: PathBuf,
    /// Second compiled model for split Gemma4-E4B or Qwen3.5-9B.
    #[arg(long)]
    tail: Option<PathBuf>,
  },
  /// Package Gemma4-12B (two W4 or three stages) or four ranked Gemma4-14B stages.
  PackGemma {
    #[arg(long)]
    embedding: PathBuf,
    #[arg(long)]
    front: PathBuf,
    #[arg(long)]
    tail: PathBuf,
    #[arg(long)]
    output: PathBuf,
    /// Decoder precision from the compiler record. Required for three stages.
    #[arg(long, value_parser = ["w4a16", "w6a16", "w8a16"])]
    precision: Option<String>,
    /// One intermediate model for 12B or two ordered models for 14B W6 at C2048.
    #[arg(long, num_args = 1..=2)]
    middle: Vec<PathBuf>,
    #[arg(long, default_value = "1024", value_parser = ["1024", "2048"])]
    capacity: String,
  },
}

pub fn verify(source: &Path) -> Result<Report> {
  Ok(report(source, manifest::verify(source)?))
}
pub fn stage(source: &Path, output: &Path) -> Result<Report> {
  let dest = output
    .parent()
    .filter(|p| !p.as_os_str().is_empty())
    .unwrap_or(Path::new("."));
  if dest.canonicalize()?.starts_with(source.canonicalize()?) {
    return Err("Destination must be outside the source package".into());
  }
  let count = publish(output, |dir| {
    for name in manifest::files(source)? {
      let to = dir.join(&name);
      fs::create_dir_all(to.parent().unwrap())?;
      fs::copy(source.join(name), to)?;
    }
    manifest::verify(dir)
  })?;
  Ok(report(output, count))
}

pub(crate) fn payload_report(value: serde_json::Value) -> Report {
  let mut report = Report::new(&["result"]);
  if value["passed"] == false {
    report
      .errors
      .push("Validation failed; see the recorded checks".to_owned());
  }
  report.rows.push(json!({"result":value}));
  report
}

impl Package {
  pub fn run(&self, root: &Path) -> Result<Report> {
    let (path, count) = match self {
      Self::Download(input) => return Ok(payload_report(input.run(root)?)),
      Self::Evaluate {
        family,
        target,
        request,
        actual,
      } => {
        let report = if family == "qwen3_5" {
          np101::validate::evaluate_qwen(request, actual, target)?
        } else {
          if target == "soc" {
            np101::opt::validate_soc_request(request)?;
          }
          np101::opt::evaluate(request, actual)?
        };
        return Ok(payload_report(report));
      }
      Self::Opt(action) => return Ok(payload_report(action.run()?)),
      Self::Qwen(action) => return Ok(payload_report(action.run()?)),
      Self::Rk1828 => return rk1828::run(root),
      Self::Qwen4Inputs(args) => return args.run(),
      Self::Bundle(b) => return Ok(payload_report(b.run()?)),
      Self::CheckPreparation { config } => return preparation::check(config.as_deref()),
      Self::VerifyWeights { directory } => return weights::verify(directory),
      Self::PackGraphs(args) => return args.run(),
      Self::PackE4bBank(args) => return args.run(),
      Self::PackUnifiedBank(args) => return args.run(),
      Self::PackQwen4(args) => return args.run(),
      Self::PatchQwen4(args) => return args.run(),
      Self::PackSession {
        tables,
        vendor,
        model,
        output,
        tail,
      } => {
        let count = publish(output, |dir| {
          match (vendor, model, tail) {
            (Some(layout), None, None) => layout.pack(tables, dir)?,
            (None, Some(model), tail) => session::pack_local(tables, model, tail.as_deref(), dir)?,
            _ => return Err("Select a vendor layout or local Session models".into()),
          }
          manifest::write(dir)
        })?;
        (output, count)
      }
      Self::PackGemma {
        embedding,
        front,
        tail,
        middle,
        precision,
        capacity,
        output,
      } => {
        let count = publish(output, |dir| {
          let mut stages = vec![front.clone()];
          stages.extend_from_slice(middle);
          stages.push(tail.clone());
          session::pack(
            embedding,
            &stages,
            capacity.parse()?,
            precision.as_deref(),
            dir,
          )?;
          manifest::write(dir)
        })?;
        (output, count)
      }
    };
    Ok(report(path, count))
  }
}
fn report(path: &Path, count: usize) -> Report {
  let mut report = Report::new(&[]);
  report.summary = json!({"package":path,"payload_files":count});
  report
}

// No check-then-rename race, even if another process publishes an empty directory.
fn publish<T>(output: &Path, stage: impl FnOnce(&Path) -> Result<T>) -> Result<T> {
  if output.try_exists()? || output.file_name().is_none() {
    return Err(format!("Expected a new package path: {}", output.display()).into());
  }
  let dir = output.with_file_name(format!(".specferry-stage-{}", std::process::id()));
  fs::DirBuilder::new().mode(0o700).create(&dir)?;
  let result = stage(&dir).and_then(|count| {
    install(&dir, output)?;
    Ok(count)
  });
  if result.is_err() {
    fs::remove_dir_all(dir)?;
  }
  result
}

// The caller owns this new staging directory under an exclusive transfer lock.
// On an error keep it intact so a subsequent fetch can reuse the verified bytes.
pub(crate) fn install_transfer(dir: &Path, output: &Path) -> Result<usize> {
  use std::os::unix::fs::PermissionsExt;
  if !dir.symlink_metadata()?.is_dir() {
    return Err("Expected a transfer directory".into());
  }
  fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
  let count = manifest::verify(dir)?;
  install(dir, output)?;
  Ok(count)
}

fn install(dir: &Path, output: &Path) -> Result<()> {
  let from = CString::new(dir.as_os_str().as_encoded_bytes())?;
  let to = CString::new(output.as_os_str().as_encoded_bytes())?;
  // Both C strings live through the syscall. Paths share a parent filesystem.
  let rc = unsafe {
    libc::renameat2(
      libc::AT_FDCWD,
      from.as_ptr(),
      libc::AT_FDCWD,
      to.as_ptr(),
      libc::RENAME_NOREPLACE,
    )
  };
  if rc != 0 {
    return Err(std::io::Error::last_os_error().into());
  }
  Ok(())
}

#[test]
fn transfers_preserve_failed_sources_and_never_replace_a_destination() {
  let root = std::env::temp_dir().join(format!("specferry-fetch-{}", std::process::id()));
  fs::DirBuilder::new().mode(0o700).create(&root).unwrap();
  let src = root.join("src");
  let dst = root.join("dst");
  fs::create_dir(&src).unwrap();
  fs::write(src.join("data"), b"complete").unwrap();
  assert!(install_transfer(&src, &dst).is_err());
  assert!(!dst.exists());
  manifest::write(&src).unwrap();
  fs::create_dir(&dst).unwrap();
  assert!(install_transfer(&src, &dst).is_err());
  assert!(src.join("data").is_file());
  fs::remove_dir(&dst).unwrap();
  assert_eq!(install_transfer(&src, &dst).unwrap(), 1);
  assert_eq!(fs::read(dst.join("data")).unwrap(), b"complete");
  assert!(!src.exists());
  fs::remove_dir_all(root).unwrap();
}
