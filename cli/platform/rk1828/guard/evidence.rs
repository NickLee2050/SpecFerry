//! Strict hot-card evidence. Historical parity audits may accept other DDR baselines.
use super::{pids, require, CARDS};
use regex::Regex;
use std::{
  collections::{BTreeMap, BTreeSet},
  fs::{self, OpenOptions},
  io::{Error, Read, Result},
  os::unix::fs::OpenOptionsExt,
  path::Path,
  sync::LazyLock,
};

static KERNEL_FAULT: LazyLock<Regex> = LazyLock::new(|| {
  Regex::new(concat!(
    r"(?i)rockchip_gem_iommu_map|out of I/O virtual memory|I/O error|EXT4-fs.*(warning|error)",
    r"|call trace:|panic|unable to handle kernel|segfault|oops|uas_eh|reset SuperSpeed",
    r"|USB disconnect|buffer I/O|SDHCI.*(timeout|timed out)|timeout waiting for hardware",
    r"|blk_update_request.*error|block.*I/?O error|BUG:|mmc.*(timeout|timed out|error)",
    r"|alloc failed|allocation fail|page allocation failure|rkep|AER:|pcie.*(error|timeout)",
    r"|hung task|out of memory|blocked for more than|rknn.*(error|fail|timeout)",
    r"|rknpu.*(error|fail|timeout)|journal.*(corrupt|failed)|missed .*kernel messages",
  ))
  .unwrap()
});

fn evidence(path: &Path) -> Result<String> {
  let mut file = OpenOptions::new()
    .read(true)
    .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
    .open(path)
    .map_err(|e| Error::other(format!("{}: {e}", path.display())))?;
  require(file.metadata()?.is_file(), "non-file evidence")?;
  let mut text = String::new();
  file.read_to_string(&mut text)?;
  require(!text.trim().is_empty(), "empty evidence")?;
  Ok(text)
}

pub(super) fn read(path: &Path) -> Result<String> {
  Ok(evidence(path)?.trim().to_owned())
}

fn records(text: &str) -> Result<Vec<BTreeMap<&str, &str>>> {
  let mut cards = Vec::new();
  for line in text.lines().filter(|s| !s.trim().is_empty()) {
    let (name, value) = line
      .split_once(':')
      .ok_or_else(|| Error::other("malformed record"))?;
    let (name, value) = (name.trim(), value.trim());
    require(!name.is_empty() && !value.is_empty(), "malformed record")?;
    if name == "Device ID" {
      require(
        value == cards.len().to_string(),
        "missing or duplicate device",
      )?;
      cards.push(BTreeMap::new());
    } else {
      let card = cards
        .last_mut()
        .ok_or_else(|| Error::other("expected Device ID"))?;
      require(card.insert(name, value).is_none(), "duplicate field")?;
    }
  }
  require(cards.len() == 4, "incomplete device list")?;
  Ok(cards)
}

pub(super) fn cards(sample: &Path) -> Result<()> {
  for (i, health) in records(&read(&sample.join("health"))?)?.iter().enumerate() {
    require(
      health == &BTreeMap::from([("Chip Count", "1"), ("Chip ID", "0"), ("Chip Health", "OK")]),
      &format!("card {i} health or chip count"),
    )?;
  }
  for (i, memory) in records(&read(&sample.join("memory"))?)?.iter().enumerate() {
    require(
      [
        ("Chip Count", "1"),
        ("Chip ID", "0"),
        ("Total DDR Capacity(MB)", "5120.00"),
        ("Free DDR Capacity(MB)", "5083.70"),
      ]
      .iter()
      .all(|(key, expected)| memory.get(key) == Some(expected)),
      &format!("card {i} DDR differs from the hot baseline"),
    )?;
  }
  let text = read(&sample.join("pcie_err"))?;
  let counters = records(&text)?;
  for (i, card) in counters.iter().enumerate() {
    require(
      card.len() == 28 && card == &counters[0] && card.values().all(|&v| v == "0"),
      &format!("card {i} missing or nonzero PCIe counters"),
    )?;
  }
  Ok(())
}

pub(super) fn maps(path: &Path, address: &str) -> Result<String> {
  let text = evidence(path)?;
  let mut regions = BTreeSet::new();
  let device = format!("/dev/pcie-rkep-{address}");
  for line in text.trim().lines() {
    let fields: Vec<_> = line.split_whitespace().collect();
    require(fields.len() == 6 && fields[5] == device, "proxy device")?;
    let (a, b) = fields[0]
      .split_once('-')
      .ok_or_else(|| Error::other("missing address range"))?;
    let start = u64::from_str_radix(a, 16).map_err(Error::other)?;
    let end = u64::from_str_radix(b, 16).map_err(Error::other)?;
    require(
      start < end && regions.insert((start, end)),
      "invalid proxy region",
    )?;
  }
  require(
    regions.iter().filter(|(a, b)| b - a == 262144).count() == 14,
    "proxy DMA maps",
  )?;
  Ok(text)
}

fn storage(root: &Path, label: &str) -> Result<BTreeSet<String>> {
  let mut mounts = BTreeSet::new();
  for line in read(&root.join(format!("ext4-{label}")))?.lines() {
    let fields: Vec<_> = line.split_whitespace().collect();
    require(
      fields.len() == 2
        && fields[0].starts_with("/sys/fs/ext4/")
        && fields[1] == "0"
        && mounts.insert(fields[0].to_owned()),
      "EXT4",
    )?;
  }
  let disk = read(&root.join(format!("disk-{label}")))?;
  require(
    disk.parse::<u64>().is_ok_and(|n| n >= 4194304),
    "less than 4 GiB available",
  )?;
  Ok(mounts)
}

fn proxies_unchanged(sample: &Path, log: &Path, proxies: &[u32]) -> Result<()> {
  let parent = log
    .parent()
    .ok_or_else(|| Error::other("missing qualification directory"))?;
  for (i, (address, pid)) in CARDS.iter().zip(proxies).enumerate() {
    let name = format!("proxy-{i}");
    let record = read(&sample.join(&name))?;
    let expected = Regex::new(&format!(
      r"^{pid}\s+[0-9]+\s+rknn3_transfer_proxy_[a-z0-9]+ -s {}$",
      regex::escape(address)
    ))
    .unwrap();
    require(
      expected.is_match(&record) && record == read(&log.join("pre").join(name))?,
      &format!("card {i} changed transfer proxy"),
    )?;
    let current = maps(&sample.join(format!("maps-{i}")), address)?;
    require(
      current == evidence(&parent.join(format!("cold-{i}/maps")))?,
      &format!("card {i} changed mappings"),
    )?;
  }
  Ok(())
}

pub(super) fn inspect(sample: &Path, log: &Path, boot: &str, proxies: &[u32]) -> Result<bool> {
  let expected = pids(proxies)?;
  cards(sample)?;
  let get = |name: &str| read(&sample.join(name));
  require(get("boot-delayed")? == boot, "boot changed")?;
  require(get("tainted-delayed")? == "0", "tainted kernel")?;
  require(
    get("devices-delayed")?
      .lines()
      .eq(CARDS.map(|id| format!("/dev/pcie-rkep-{id}"))),
    "device nodes",
  )?;
  require(get("pcie-delayed")?.lines().eq(CARDS), "PCIe endpoints")?;
  proxies_unchanged(sample, log, proxies)?;
  require(
    storage(sample, "delayed")? == storage(log, "before")?,
    "changed EXT4 mounts",
  )?;
  let zones = get("temp-delayed")?;
  require(
    zones.lines().count() == read(&log.join("temp-before"))?.lines().count()
      && zones
        .lines()
        .all(|v| v.parse::<u32>().is_ok_and(|t| (1..80000).contains(&t))),
    "temperature or thermal zone count",
  )?;
  let mem = get("mem-delayed")?;
  let values: Vec<_> = mem
    .lines()
    .filter_map(|line| line.strip_prefix("MemAvailable:"))
    .collect();
  require(
    values.len() == 1
      && values[0]
        .strip_suffix(" kB")
        .and_then(|v| v.trim_start().parse::<u64>().ok())
        .is_some_and(|v| v >= 3145728),
    "host memory",
  )?;
  let baseline = read(&log.join("cma-before"))?;
  require(
    baseline.bytes().all(|n| n.is_ascii_digit()),
    "invalid CMA baseline",
  )?;
  for phase in ["delayed", "release"] {
    require(
      get(&format!("cma-{phase}"))? == baseline,
      "CMA failure count changed",
    )?;
    require(
      !KERNEL_FAULT.is_match(&get(&format!("kernel-{phase}.log"))?),
      "kernel fault",
    )?;
  }
  let load = get("soc-load")?;
  let cores = Regex::new(r"Core(\d+):\s*(\d+)%").unwrap();
  require(
    cores
      .captures_iter(&load)
      .map(|m| m.extract::<2>().1)
      .eq([["0", "0"], ["1", "0"], ["2", "0"]]),
    "SoC NPU load",
  )?;
  let owners = get("owner-pids")?
    .split_whitespace()
    .map(str::parse::<u32>)
    .collect::<std::result::Result<BTreeSet<_>, _>>()
    .map_err(Error::other)?;
  require(expected.is_subset(&owners), "missing owner")?;
  if let Some(pid) = owners.difference(&expected).next() {
    require(
      owners.len() == 5 && get("telemetry")? == format!("{pid} rknn-smi info"),
      "unknown owner",
    )?;
    return Ok(false);
  }
  match fs::symlink_metadata(sample.join("telemetry")) {
    Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(true),
    Err(e) => Err(e),
    Ok(_) => Err(Error::other("conflicting owner records")),
  }
}
