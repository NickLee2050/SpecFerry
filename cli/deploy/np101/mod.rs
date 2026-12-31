//! NP101 host-side deployment. No vendor libraries are linked into the CLI.
pub mod bundle;
pub mod compiled;
mod defaults;
pub mod download;
pub mod ep;
pub use defaults::generation_defaults;
pub mod opt;
pub mod qwen;
pub use specferry_supervise::np101::identity;
pub mod reference;
pub mod validate;

use specferry_inference::{artifacts::Sdk, Result};
use std::{fs, io::Read, path::Path};

pub fn sdk(profile: &str, lib_dir: &Path) -> Result<Sdk> {
  if !matches!(profile, identity::EP_PROFILE | identity::SOC_PROFILE) {
    return Err("Unknown NP101 SDK profile".into());
  }
  let mut libraries = std::collections::BTreeMap::new();
  for name in identity::LIBRARIES {
    let meta = fs::metadata(lib_dir.join(name))?;
    if !meta.is_file() || meta.len() == 0 {
      return Err(format!("Missing SDK library {name}").into());
    }
    libraries.insert(name.into(), meta.len().try_into()?);
  }
  if profile == identity::SOC_PROFILE {
    let mut header = [0; 100];
    let mut driver = fs::File::open(lib_dir.join("galcore.ko"))?;
    driver.read_exact(&mut header)?;
    identity::check_soc_driver(driver.metadata()?.len(), &header, None)?;
  }
  Ok(Sdk {
    profile: profile.into(),
    libraries,
  })
}

// Generation identities are assigned once on publication, independent of file contents.
pub fn publication_id() -> Result<String> {
  let mut id = [0_u8; 16];
  fs::File::open("/dev/urandom")?.read_exact(&mut id)?;
  Ok(id.iter().map(|byte| format!("{byte:02x}")).collect())
}
