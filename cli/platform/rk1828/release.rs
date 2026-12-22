//! Replay the four-card monitor's release evidence, never probe a live board.
use std::{
  fs,
  io::{Error, Result},
  path::Path,
};

pub(crate) fn audit(dir: &Path) -> Result<()> {
  let read = |name: &str| fs::read_to_string(dir.join(name));
  let fields = |file: &str, key: &str| -> Result<Vec<String>> {
    Ok(
      read(file)?
        .lines()
        .filter_map(|line| line.split_once(':'))
        .filter(|(k, _)| k.trim() == key)
        .map(|(_, v)| v.trim().to_owned())
        .collect(),
    )
  };
  let ddr = fields("memory", "Free DDR Capacity(MB)")?;
  let cma = read("cma-before")?;
  let pcie = read("pcie_err")?;
  let counters: Vec<_> = pcie
    .lines()
    .filter_map(|s| s.split_once(':'))
    .filter(|(k, _)| k.trim() != "Device ID")
    .collect();
  if dir.join("halt").try_exists()?
    || read("status")?.trim() != "0"
    || read("released")?.trim().is_empty()
    || read("pass")?.trim().is_empty()
    || fields("health", "Chip Health")? != ["OK"; 4]
    || ddr.len() != 4
    || ddr != fields("pre/memory", "Free DDR Capacity(MB)")?
    || ddr
      .iter()
      .any(|v| !matches!(v.as_str(), "5083.70" | "5087.22"))
    || fields("pcie_err", "Device ID")? != ["0", "1", "2", "3"]
    || counters.len() != 112
    || counters.iter().any(|(_, v)| v.trim() != "0")
    || cma.trim().parse::<u64>().is_err()
    || cma != read("cma-delayed")?
    || cma != read("cma-release")?
  {
    return Err(Error::other(format!(
      "Failed RK1828 release audit at {}",
      dir.display()
    )));
  }
  Ok(())
}

pub(crate) fn monitor(job: &Path) -> Result<()> {
  let root = job.join("monitor");
  if root.join("control/halt").try_exists()? {
    return Err(Error::other("Monitor held"));
  }
  audit(&root.join("results/nodes"))?;
  audit(&root.join("results/measured"))
}
