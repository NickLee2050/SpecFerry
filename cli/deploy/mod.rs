//! Offline packaging only. Verification here does not admit a device run.
mod gemma;
mod manifest;

use crate::common::Report;
use clap::Subcommand;
use serde_json::json;
use specferry_inference::Result;
use std::ffi::CString;
use std::fs;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};

#[derive(clap::Args)]
pub struct Deploy {
  #[command(subcommand)]
  action: Action,
}

#[derive(Subcommand)]
enum Action {
  /// Package two compiled Gemma4-12B Session stages and their embedding.
  Gemma {
    embedding: PathBuf,
    front: PathBuf,
    tail: PathBuf,
    output: PathBuf,
    #[arg(long, default_value = "1024", value_parser = ["1024", "2048"])]
    capacity: String,
  },
  /// Verify a complete SHA256SUMS tree or NP101 SoC bundle.json.
  Verify { source: PathBuf },
  /// Copy a package to a new local directory and verify the destination before publication.
  Stage { source: PathBuf, output: PathBuf },
}

impl Deploy {
  pub fn run(&self) -> Result<Report> {
    let (path, count) = match &self.action {
      Action::Verify { source } => (source, manifest::verify(source)?),
      Action::Stage { source, output } => {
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
        (output, count)
      }
      Action::Gemma {
        embedding,
        front,
        tail,
        capacity,
        output,
      } => {
        let count = publish(output, |dir| {
          gemma::pack(
            embedding,
            &[front.clone(), tail.clone()],
            capacity.parse()?,
            dir,
          )?;
          manifest::write(dir)
        })?;
        (output, count)
      }
    };
    let mut report = Report::new(&[]);
    report.summary = json!({"package":path,"payload_files":count});
    Ok(report)
  }
}

// No check-then-rename race, even if another process publishes an empty directory.
fn publish(output: &Path, stage: impl FnOnce(&Path) -> Result<usize>) -> Result<usize> {
  if output.try_exists()? || output.file_name().is_none() {
    return Err(format!("Expected a new package path: {}", output.display()).into());
  }
  let dir = output.with_file_name(format!(".specferry-stage-{}", std::process::id()));
  let from = CString::new(dir.as_os_str().as_encoded_bytes())?;
  let to = CString::new(output.as_os_str().as_encoded_bytes())?;
  fs::DirBuilder::new().mode(0o700).create(&dir)?;
  let result = stage(&dir).and_then(|count| {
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
    Ok(count)
  });
  if result.is_err() {
    fs::remove_dir_all(dir)?;
  }
  result
}
