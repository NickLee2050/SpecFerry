//! Offline text fixtures only. No live holders, sudo commands or board access.
use super::*;
use std::{collections::BTreeMap, fs};

#[test]
fn hot_evidence() -> Result<()> {
  let dir = std::env::temp_dir().join(format!("rk1828-guard-{}", std::process::id()));
  fs::create_dir(&dir)?;
  let log = dir.join("trial");
  let sample = log.join("observation-1");
  fs::create_dir_all(&sample)?;
  fs::create_dir(log.join("pre"))?;
  let proxies = [2000, 2001, 2002, 2003];
  let cards = |text: &str| {
    (0..4)
      .map(|i| format!("Device ID: {i}\n{text}\n"))
      .collect::<String>()
  };
  let counters = (0..28)
    .map(|i| format!("counter {i}: 0\n"))
    .collect::<String>();
  let mut files: BTreeMap<String, String> = [
    ("boot-delayed", "example".into()),
    ("tainted-delayed", "0".into()),
    (
      "devices-delayed",
      CARDS.map(|id| format!("/dev/pcie-rkep-{id}")).join("\n"),
    ),
    ("pcie-delayed", CARDS.join("\n")),
    ("ext4-delayed", "/sys/fs/ext4/sda1/errors_count 0".into()),
    ("disk-delayed", "4194304".into()),
    ("temp-delayed", "49000\n53000".into()),
    (
      "mem-delayed",
      "MemAvailable: 8000000 kB\nCmaFree: 4096 kB".into(),
    ),
    ("cma-delayed", "32".into()),
    ("cma-release", "32".into()),
    ("kernel-delayed.log", "-- No entries --".into()),
    ("kernel-release.log", "-- No entries --".into()),
    ("soc-load", "Core0: 0%, Core1: 0%, Core2: 0%".into()),
    ("owner-pids", "2000 2001 2002 2003".into()),
    (
      "health",
      cards("Chip Count: 1\nChip ID: 0\nChip Health: OK"),
    ),
    (
      "memory",
      cards(concat!(
        "Chip Count: 1\nChip ID: 0\nTotal DDR Capacity(MB): 5120.00",
        "\nFree DDR Capacity(MB): 5083.70"
      )),
    ),
    ("pcie_err", cards(&counters)),
  ]
  .into_iter()
  .map(|(k, v)| (k.into(), v))
  .collect();
  for key in ["ext4", "disk", "temp", "cma"] {
    fs::write(
      log.join(format!("{key}-before")),
      &files[&format!("{key}-delayed")],
    )?;
  }
  for (i, id) in CARDS.iter().enumerate() {
    let proxy = format!("{} 100 rknn3_transfer_proxy_test -s {id}", proxies[i]);
    fs::write(log.join(format!("pre/proxy-{i}")), &proxy)?;
    files.insert(format!("proxy-{i}"), proxy);
    let maps = (0..14)
      .map(|n| {
        format!(
          "{:x}-{:x} rw-s 0 00:06 19 /dev/pcie-rkep-{id}\n",
          n << 18,
          (n + 1) << 18
        )
      })
      .collect::<String>();
    fs::create_dir(dir.join(format!("cold-{i}")))?;
    fs::write(dir.join(format!("cold-{i}/maps")), &maps)?;
    files.insert(format!("maps-{i}"), maps);
  }
  for (name, data) in &files {
    fs::write(sample.join(name), data)?
  }
  let inspect = || evidence::inspect(&sample, &log, "example", &proxies);
  assert!(inspect()?);
  for (name, data) in &files {
    fs::remove_file(sample.join(name))?;
    assert!(inspect().is_err(), "{name}");
    fs::write(sample.join(name), data)?;
  }
  for (name, old, new) in [
    ("boot-delayed", "example", "other"),
    ("tainted-delayed", "0", "1"),
    ("devices-delayed", "0003:", "0002:"),
    ("pcie-delayed", "0001:", "0000:"),
    ("health", "Count: 1", "Count: 0"),
    ("memory", "5083.70", "5080.16"),
    ("pcie_err", "counter 0: 0", "counter 0: 1"),
    ("cma-release", "32", "33"),
    ("cma-delayed", "32", "31"),
    ("ext4-delayed", "count 0", "count 1"),
    ("disk-delayed", "4194304", "4194303"),
    ("soc-load", "Core1: 0%", "Core1: 4%"),
    ("temp-delayed", "53000", "80000"),
    ("mem-delayed", "8000000", "1048576"),
    ("proxy-2", "100", "101"),
    ("owner-pids", " 2003", ""),
    ("maps-3", "0-40000", "0-40001"),
    ("kernel-delayed.log", "-- No entries --", " "),
  ] {
    fs::write(sample.join(name), files[name].replacen(old, new, 1))?;
    assert!(inspect().is_err(), "{name}");
    fs::write(sample.join(name), &files[name])?;
  }
  for msg in [
    "mmc0: Timeout waiting for hardware interrupt",
    "sdhci: timeout",
    "EXT4-fs warning (device sda1)",
    "block IO error",
    "blk_update_request: critical medium error",
    "AER: Corrected error",
    "cma: __cma_alloc: cma: alloc failed, req-size: 64 pages, ret: -12",
    "rockchip_gem_iommu_map failed",
    "rknn timeout",
  ] {
    fs::write(sample.join("kernel-release.log"), msg)?;
    assert_eq!(inspect().unwrap_err().to_string(), "kernel fault");
  }
  fs::write(
    sample.join("kernel-release.log"),
    &files["kernel-release.log"],
  )?;
  fs::write(sample.join("owner-pids"), "2000 2001 2002 2003 3000")?;
  assert!(inspect().is_err());
  fs::write(sample.join("telemetry"), "3001 rknn-smi info")?;
  assert!(inspect().is_err());
  fs::write(sample.join("telemetry"), "3000 rknn-smi info")?;
  assert!(!inspect()?);
  fs::remove_dir_all(dir)
}

#[test]
fn release_timing() {
  let sample = |i, start_ns, end_ns, stable| Observation {
    name: format!("observation-{i}"),
    start_ns,
    end_ns,
    stable,
  };
  let check =
    |first, second| verify_samples(0, &[sample(1, 0, SECOND, first), second], |_| Ok(true));
  assert!(check(true, sample(2, SECOND + GAPS[1], 2 * SECOND, true)).is_ok());
  for (start, end, stable) in [
    (SECOND, 2 * SECOND, true),
    (2 * SECOND, 2 * SECOND, true),
    (2 * SECOND, 3 * SECOND, false),
    (2 * SECOND, 7 * SECOND + 1, true),
    (16 * SECOND, 16 * SECOND + 1, true),
  ] {
    assert!(check(true, sample(2, start, end, stable)).is_err());
  }
  let mut seq = [
    sample(1, 0, SECOND, false),
    sample(2, SECOND + GAPS[1], 2 * SECOND, true),
    sample(3, 3 * SECOND, 4 * SECOND, true),
  ];
  let replay = |s: &[Observation]| verify_samples(0, s, |name| Ok(name != "observation-1"));
  assert!(replay(&seq).is_ok());
  assert!(replay(&seq[..2]).is_err());
  seq[2].start_ns -= 1;
  assert!(replay(&seq).is_err());
}
