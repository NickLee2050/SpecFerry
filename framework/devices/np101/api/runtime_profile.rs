use super::{identity::LIBRARIES, sdk, Result};
use serde::Serialize;
use specferry_inference::artifacts::Sdk;
use std::fs;
use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Serialize, Debug)]
pub struct RuntimeProfile {
  pub target: &'static str,
  pub architecture: &'static str,
  pub sdk_identity: &'static str,
  pub sdk_library_directory: &'static str,
}

#[cfg(target_arch = "x86_64")]
const PROFILE: RuntimeProfile = RuntimeProfile {
  target: "ep",
  architecture: "x86_64",
  sdk_identity: super::identity::EP_PROFILE,
  sdk_library_directory: "/usr/lib/ljmicro",
};

#[cfg(target_arch = "riscv64")]
const PROFILE: RuntimeProfile = RuntimeProfile {
  target: "soc",
  architecture: "riscv64",
  sdk_identity: super::identity::SOC_PROFILE,
  sdk_library_directory: "/np101_driver/build/sdk/drivers",
};

pub fn runtime_profile() -> &'static RuntimeProfile {
  &PROFILE
}

pub fn pointwise_prefill_layers() -> usize {
  if cfg!(target_arch = "riscv64") {
    4
  } else {
    0
  }
}

pub fn prefill_embedding_block_rows(configured: usize) -> usize {
  if cfg!(target_arch = "riscv64") && configured == 4096 {
    8192
  } else {
    configured
  }
}

pub fn verify_primary_model_last() -> bool {
  cfg!(target_arch = "riscv64")
}

pub fn reuse_prefill_cache_outputs() -> bool {
  cfg!(target_arch = "riscv64")
}

#[cfg(target_arch = "x86_64")]
pub fn verify_driver() -> Result<()> {
  let version = fs::read_to_string("/sys/module/galcore/srcversion")?;
  if version.trim() != PROFILE.sdk_identity {
    return Err("compiled package requires the accepted EP driver".into());
  }
  Ok(())
}

#[cfg(target_arch = "riscv64")]
pub fn verify_driver() -> Result<()> {
  use std::io::Read;
  let module = Path::new(PROFILE.sdk_library_directory).join("galcore.ko");
  if !module.symlink_metadata()?.is_file() {
    return Err("expected a regular galcore.ko".into());
  }
  let mut file = fs::File::open(module)?;
  let mut header = [0; 100];
  file.read_exact(&mut header)?;
  let note = fs::read("/sys/module/galcore/notes/.note.gnu.build-id")?;
  super::identity::check_soc_driver(file.metadata()?.len(), &header, Some(&note))
}

fn check_libraries(manifest: &Sdk, directory: &Path, maps: &str) -> Result<()> {
  for name in LIBRARIES {
    let expected = *manifest
      .libraries
      .get(name)
      .ok_or_else(|| format!("missing {name}"))?;
    let path = directory.join(name).canonicalize()?;
    let meta = path.metadata()?;
    if path.parent() != Some(directory)
      || !meta.is_file()
      || expected == 0
      || meta.len() != expected as u64
    {
      return Err(format!("invalid SDK library location or size: {name}").into());
    }
    // EP distributes the SONAME and unversioned names as independent files.
    // Check the mapped file itself as well as the recorded deployment entry.
    let mut seen = false;
    for line in maps.lines() {
      let mut fields = line.split_ascii_whitespace();
      let Some(inode) = fields.nth(4) else { continue };
      let Some(mapped) = fields.next() else {
        continue;
      };
      let mapped = Path::new(mapped);
      let Some(base) = mapped.file_name().and_then(|s| s.to_str()) else {
        continue;
      };
      if base != name
        && !(name == "libOpenVX.so" && matches!(base, "libOpenVX.so.1" | "libOpenVX.so.1.3.0"))
      {
        continue;
      }
      let linked = mapped.metadata()?;
      if mapped.parent() != Some(directory)
        || fields.next().is_some()
        || linked.ino() != inode.parse::<u64>()?
        || linked.len() != meta.len()
      {
        return Err(format!("loaded SDK library differs: {name}").into());
      }
      seen = true;
    }
    if !seen {
      return Err(format!("SDK library is not loaded: {name}").into());
    }
  }
  Ok(())
}

pub(super) fn validate_sdk_profile(manifest: &Sdk) -> Result<()> {
  if manifest.profile != PROFILE.sdk_identity {
    return Err(format!("SDK profile differs from build target: {}", PROFILE.target).into());
  }
  if manifest.libraries.len() != LIBRARIES.len() {
    return Err("compiled package SDK library count differs".into());
  }
  Ok(())
}

pub fn verify_compiled_sdk(manifest: &Sdk) -> Result<()> {
  validate_sdk_profile(manifest)?;
  verify_driver()?;
  sdk::verify_version()?;
  let directory = Path::new(PROFILE.sdk_library_directory).canonicalize()?;
  check_libraries(
    manifest,
    &directory,
    &fs::read_to_string("/proc/self/maps")?,
  )
}

pub fn write_runtime_profile(output: &Path) -> Result<()> {
  fs::write(
    output.join("platform.json"),
    format!("{}\n", serde_json::to_string(&PROFILE)?),
  )?;
  eprintln!(
    "SpecFerry target={} architecture={} sdk={}",
    PROFILE.target, PROFILE.architecture, PROFILE.sdk_identity
  );
  Ok(())
}

/// Notify only the inherited private readiness pipe. Unsupervised programs
/// without a pipe keep their single deadline.
pub fn notify_model_ready() -> Result<()> {
  static SENT: AtomicBool = AtomicBool::new(false);
  let Some(value) = std::env::var_os("SPECFERRY_READY_FD") else {
    return Ok(());
  };
  let descriptor = value
    .to_str()
    .filter(|s| s.bytes().all(|b| b.is_ascii_digit()))
    .ok_or("invalid supervisor readiness descriptor")?;
  let fd: i32 = descriptor.parse()?;
  if fd < 3 || SENT.swap(true, Ordering::AcqRel) {
    return Err("invalid or reused supervisor readiness descriptor".into());
  }
  let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
  if unsafe { libc::fstat(fd, stat.as_mut_ptr()) } != 0
    || unsafe { stat.assume_init().st_mode } & libc::S_IFMT != libc::S_IFIFO
  {
    return Err("readiness descriptor is not a pipe".into());
  }
  let mut now = libc::timespec {
    tv_sec: 0,
    tv_nsec: 0,
  };
  if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut now) } != 0 {
    return Err(io::Error::last_os_error().into());
  }
  let record = format!("{}.{:09}\n", now.tv_sec, now.tv_nsec);
  let written = loop {
    let rc = unsafe { libc::write(fd, record.as_ptr().cast(), record.len()) };
    if rc >= 0 || io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
      break rc;
    }
  };
  if unsafe { libc::close(fd) } != 0 || written != record.len() as isize {
    return Err("cannot notify supervisor of model readiness".into());
  }
  Ok(())
}
