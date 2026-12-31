//! Replay the NP101 safety decisions with synthetic metadata only.
use super::{health, package::Manifest, policy::*, watchdog, *};
use serde_json::{json, Value};
use specferry_inference::Result;
use std::io::{self, Read};
use std::path::Path;

const BOOT: &str = "01234567-abcd-4def-8080-1234567890ab";
const REBOOT: &str = "01234567-abcd-4def-8080-1234567890ac";
const BANNER: &str = "[    0.000000] Linux version 5.10.4 (test)\n";
const HANG: &str = "[  25.123456] [galcore]: NP[0] hang, automatic recovery.";
const RAW: &str = "4,5,25123456,-;[galcore]: NP[0] hang, automatic recovery.";
const TIMEOUT: &str = "[  10.000000] mmc0: Timeout waiting for hardware cmd interrupt.";
const ID: &str = "00000000000000000000000000000001";
const OUTPUT: &str = "/root/specferry-soc/runs/00000000000000000000000000000001";

fn idle() -> Value {
  json!({
    "kernel":BANNER,"boot":BOOT,"pool":["10","0"],"gfp":"normal 5",
    "users":["dropbear","dropbear","getty","init","klogd","mdev","ntpd","syslogd","telnetd"],
    "owners":[],"blocked":[],"swaps":[],"free":5u64<<30,"errors":"0",
    "mounts":[["/dev/root","/","ext4","rw,relatime"]]
  })
}

fn session() -> Session {
  Session {
    host: "np101".into(),
    remote_bundle: "/root/specferry-soc/bundles/selected".into(),
    remote_output: OUTPUT.into(),
    bundle_id: ID.into(),
    preparation_timeout: 240,
    inference_timeout: 300,
    diagnostic: None,
  }
}

fn released_run() -> Value {
  let row = json!({"pool_used":["10","0"],"gfp":"normal 5"});
  json!({
    "schema_version":2,"bundle_id":ID,"clean":true,"board_boot_id":BOOT,
    "output":OUTPUT,"child_started":true,"exit":0,"delayed_seconds":10,
    "remaining_processes":[],"owners_delayed":[],"delayed_faults":[],"faults":[],
    "kernel_faults":[],"pool_released":true,"gfp_released":true,
    "before":row,"after":row,"stop_reason":null
  })
}

fn incident(folder: &Path, storage: bool) -> Result<(Value, Value)> {
  let before = if storage {
    format!("{BANNER}{TIMEOUT}\n")
  } else {
    BANNER.into()
  };
  let delayed = format!("{before}{HANG}\n");
  fs::write(folder.join("kernel-before-child.log"), before)?;
  fs::write(folder.join("kernel-delayed.log"), &delayed)?;
  let mut result = released_run();
  merge(
    &mut result,
    json!({
      "clean":false,"exit":-15,"faults":[RAW],"kernel_faults":[HANG],"stop_reason":"kernel fault"
    }),
  )?;
  if storage {
    result["diagnostic"] = json!({"kernel_faults":[TIMEOUT]});
  }
  let record = json!({"final_health":result,"boot_id":"host","board_boot_id":BOOT,
    "members":[],"kernel_faults":[HANG],"remote_output":OUTPUT,"evidence":folder});
  let mut state = idle();
  result["reason"] = json!("SoC run failed");
  state["kernel"] = json!(delayed);
  state["marker"] = result;
  Ok((state, record))
}

#[test]
fn exact_timestamped_fault_multiplicity_and_journal_continuations() {
  let prefix = "2026-10-14T18:25:45.057746+0800 host kernel:";
  let detail = "--------gckEDMA_StartTransfer---timeout---len:0x4----";
  let event = format!("{prefix} {detail}");
  let log = format!("{prefix}\n  {detail}\n{prefix} Waiting for HDMA Transfer...\n");
  assert_eq!(health::occurrences(&log), [event]);
  assert_eq!(
    health::new_faults(&format!("{HANG}\n{HANG}"), &[HANG.to_owned()]),
    [HANG]
  );
  for line in [
    "kernel: BUG: unable to handle page fault",
    "Oops: 0000",
    HANG,
    "GPU DRV CONFIG",
    "Stop driver to keep scene.",
    detail,
    TIMEOUT,
    "mmc1: Timeout waiting for hardware data interrupt.",
    "EXT4-fs error (device mmcblk0p2)",
    "Buffer I/O error on dev mmcblk0p2",
    "blk_update_request: I/O error, dev mmcblk0",
    "mmc0: req failed (CMD13): -110, retrying...",
    "mmcblk0: error -110 transferring data",
    "mmcblk0: errors=2",
    "mmc0: timeout waiting for card busy status",
    "JBD2: Aborting journal on device mmcblk0p2-8",
    "JBD2: I/O error writing journal",
    "EXT4-fs (mmcblk0p2): I/O error",
    "Out of memory: Killed process 34",
    "Kernel panic",
  ] {
    assert!(health::fault(line), "{line}");
  }
  assert!(!health::fault(
    "EXT4-fs (mmcblk0p2): re-mounted. Opts: errors=remount-ro"
  ));
}

#[test]
fn only_a_single_matching_hang_with_release_and_continuous_history_is_eligible() -> Result<()> {
  let dir = tempfile::tempdir()?;
  let check = |s: &Value, r: &Value| watchdog::check_incident(s, r, "host", dir.path());
  for storage in [false, true] {
    let (state, record) = incident(dir.path(), storage)?;
    check(&state, &record)?;
    for (k, v) in [
      ("clean", json!(true)),
      ("kernel_faults", json!([])),
      ("faults", json!([])),
      ("gfp_released", json!(false)),
      ("owners_delayed", json!([3])),
      ("delayed_seconds", json!(9)),
      ("exit", json!(-11)),
      ("stop_reason", json!("timeout")),
      ("monitor_error", json!("stopped")),
      ("faults", json!([RAW.replace("25123456", "25123457")])),
      ("diagnostic", json!({"kernel_faults":["unmatched"]})),
    ] {
      let (mut s, mut r) = (state.clone(), record.clone());
      s["marker"][k] = v.clone();
      r["final_health"][k] = v;
      assert!(check(&s, &r).is_err(), "{k}");
    }
    for (k, v) in [
      ("pool", json!(["11", "0"])),
      ("boot", json!(REBOOT)),
      ("marker", Value::Null),
      (
        "kernel",
        json!(format!("{}{TIMEOUT}\n", state["kernel"].as_str().unwrap())),
      ),
      (
        "kernel",
        json!(format!("{}Oops:\n", state["kernel"].as_str().unwrap())),
      ),
      ("kernel", json!(format!("{HANG}\n"))),
    ] {
      let mut s = state.clone();
      s[k] = v;
      assert!(check(&s, &record).is_err());
    }
    for name in ["kernel-before-child.log", "kernel-delayed.log"] {
      let file = dir.path().join(name);
      let original = fs::read(&file)?;
      for invalid in ["", HANG, "[    0.000000] Linux version 5.10.4 (test)"] {
        fs::write(&file, invalid)?;
        assert!(check(&state, &record).is_err());
      }
      fs::write(file, original)?;
    }
  }
  Ok(())
}

#[test]
fn extra_users_blocked_tasks_mounts_and_storage_state_prevent_reset() -> Result<()> {
  let start = idle();
  watchdog::require_idle(&start)?;
  for (field, value) in [
    ("users", json!(["dropbear"])),
    ("blocked", json!(["31"])),
    ("errors", json!("1")),
    ("swaps", json!(["/swap"])),
    ("free", json!(100)),
    ("owners", json!(["3"])),
    ("mounts", json!([["/dev/root", "/", "ext4", "ro"]])),
    (
      "mounts",
      json!([
        ["/dev/root", "/", "ext4", "rw"],
        ["/dev/sda1", "/data", "xfs", "rw"]
      ]),
    ),
  ] {
    let mut next = start.clone();
    next[field] = value;
    assert!(watchdog::require_idle(&next).is_err(), "{field}");
  }
  let mut next = start.clone();
  next["free"] = json!(6u64 << 30);
  assert!(watchdog::same_snapshot(&start, &next));
  assert!(watchdog::confirm_reboot(&start, &next).is_err());
  next["boot"] = json!(REBOOT);
  assert!(!watchdog::same_snapshot(&start, &next));
  watchdog::confirm_reboot(&start, &next)?;
  next["kernel"] = json!(format!("{BANNER}{HANG}\n"));
  assert!(watchdog::confirm_reboot(&start, &next).is_err());
  next["kernel"] = json!("");
  assert!(watchdog::confirm_reboot(&start, &next).is_err());
  for elapsed in [-1., 120.01, 400.] {
    assert!(!watchdog::current_receipt(
      &json!({"timestamp":0.}),
      elapsed
    ));
  }
  assert!(watchdog::current_receipt(&json!({"timestamp":0.}), 120.));
  Ok(())
}

#[test]
fn kernel_cursor_sees_events_arriving_after_preflight_and_rejects_dropped_records() -> Result<()> {
  struct Events(Vec<io::Result<&'static str>>);
  impl Read for Events {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
      let next = self.0.remove(0)?;
      buf[..next.len()].copy_from_slice(next.as_bytes());
      Ok(next.len())
    }
  }
  let mut events = Events(vec![
    Ok("6,1,4,-;normal"),
    Err(io::ErrorKind::WouldBlock.into()),
    Ok("7,4,5,-;mmc0: req failed"),
    Err(io::Error::from_raw_os_error(libc::EPIPE)),
  ]);
  let mut drain = || health::drain(&mut events, &mut [0; 4096], 5, watchdog::check_message);
  assert!(drain()?);
  assert!(drain().is_err());
  assert!(drain().is_err());
  for message in [
    "4,4,0,-;warning",
    "6;no-priority",
    "7,4,0,-;",
    "7,4,0,-;oops:",
    "7,4,0,-;a\0b",
  ] {
    assert!(watchdog::check_message(message).is_err(), "{message}");
  }
  Ok(())
}

#[test]
fn sdk_success_is_not_sufficient_without_release_and_both_budget_caps() {
  let good = json!({"schema_version":2,"status":"executed","phase":"complete","released":true,
    "completed_requests":1,
    "const_live_bytes":0,"nonconst_live_bytes":0,"const_peak_bytes":1472<<20,
    "nonconst_peak_bytes":1<<30});
  assert!(native_complete(&good, 1472 << 20));
  assert!(!native_complete(&good, 1408 << 20));
  for (field, value) in [
    ("schema_version", json!(1)),
    ("phase", json!("running")),
    ("status", json!("failed")),
    ("completed_requests", json!(0)),
    ("completed_requests", Value::Null),
    ("const_live_bytes", json!(1)),
    ("const_peak_bytes", json!(0)),
    ("nonconst_peak_bytes", json!(0)),
    ("nonconst_peak_bytes", json!(-1)),
    ("released", json!(false)),
    ("const_peak_bytes", json!(1.0)),
    ("nonconst_live_bytes", Value::Null),
  ] {
    let mut bad = good.clone();
    bad[field] = value;
    assert!(!native_complete(&bad, 1472 << 20), "{field}");
  }
  let mut result = released_run();
  assert!(clean(&result));
  result["stop_reason"] = json!("deadline expired");
  assert!(!clean(&result));
}

#[test]
fn diagnostics_never_allow_same_boot_hang_retry_unknown_fields_or_unreleased_resources(
) -> Result<()> {
  let mut job = session();
  let mut previous = released_run();
  let mut d = Diagnostic {
    board_boot_id: BOOT.into(),
    bundle_id: ID.into(),
    authorization: "recorded".into(),
    timeout: 300,
    preparation_timeout: 240,
    kernel_faults: vec![],
    host_marker: json!({"note":"prior"}),
    board_marker: previous.clone(),
  };
  let mut rejected = json!(d);
  rejected["soc_hang_retry"] = json!({});
  assert!(serde_json::from_value::<Diagnostic>(rejected).is_err());
  job.diagnostic = Some(d.clone());
  check_prior(&job, &previous, BOOT)?;
  for key in [
    "remaining_processes",
    "owners_delayed",
    "delayed_faults",
    "pool_released",
    "gfp_released",
    "delayed_seconds",
  ] {
    let mut invalid = previous.clone();
    invalid[key] = Value::Null;
    d.board_marker = invalid.clone();
    job.diagnostic = Some(d.clone());
    assert!(check_prior(&job, &invalid, BOOT).is_err());
  }
  previous["kernel_faults"] = json!([HANG]);
  d.board_marker = previous.clone();
  job.diagnostic = Some(d.clone());
  assert!(check_prior(&job, &previous, BOOT).is_err());
  d.board_boot_id = REBOOT.into();
  job.diagnostic = Some(d);
  check_prior(&job, &previous, REBOOT)?;
  Ok(())
}

#[test]
fn acceptance_restores_exact_earlier_marker_and_keeps_it_on_tampering() -> Result<()> {
  let dir = tempfile::tempdir()?;
  let file = |name| dir.path().join(name);
  let (marker, retained, accepted) = (file(MARKER), file("retained"), file("accepted"));
  let previous = json!({"old":"diagnostic"});
  let bytes = b"{ \"old\": \"diagnostic\" }\n";
  fs::write(&marker, bytes)?;
  retain(&marker, &retained, &previous)?;
  save(&marker, &json!({"current":true}))?;
  assert!(accept_marker(&marker, &accepted, &retained, &json!({"old":"unknown"})).is_err());
  assert_eq!(read(&marker)?, json!({"current":true}));
  accept_marker(&marker, &accepted, &retained, &previous)?;
  assert_eq!(fs::read(&marker)?, bytes);
  assert_eq!(read(&accepted)?, json!({"current":true}));
  Ok(())
}

#[test]
fn ssh_aliases_paths_limits_and_timeout_extensions_are_limited_to_eligible_sessions() -> Result<()>
{
  for path in [
    "../name",
    "/root/specferry-soc/bundles/../escape",
    "/root/specferry-soc",
    "/root/specferry-soc/bundles/unsafe,name",
    "/root/specferry-soc/bundles/a/b",
  ] {
    assert!(deployment(Path::new(path)).is_err());
  }
  for host in ["-flag", "alias;exec", "../ssh", ""] {
    assert!(check_host(host).is_err());
  }
  let mut job = session();
  let mut spec = Manifest {
    bundle_id: ID.into(),
    model_id: ID.into(),
    pack_id: ID.into(),
    model_family: "qwen3_5".into(),
    files: Default::default(),
    payload_bytes: 0,
    sdk: specferry_inference::artifacts::Sdk {
      profile: String::new(),
      libraries: Default::default(),
    },
    request_options: Value::Null,
    driver_parameters: Default::default(),
    linux_memory_reserve_mib: 64,
  };
  let defaults = job.validate(&spec)?;
  assert_eq!(defaults.preparation, Some(240));
  assert_eq!(defaults.execution, 300);
  for model in ["opt", "unknown", ""] {
    spec.model_family = model.into();
    assert!(job.validate(&spec).is_err(), "{model}");
    job.inference_timeout = 600;
    assert!(job.validate(&spec).is_err(), "{model}");
    job.inference_timeout = 300;
  }
  spec.model_family = "qwen3_5".into();
  job.inference_timeout = 600;
  assert_eq!(job.validate(&spec)?.execution, 600);
  for invalid in [0, 601] {
    job.inference_timeout = invalid;
    assert!(job.validate(&spec).is_err());
  }
  job.inference_timeout = 300;
  for invalid in [0, 241] {
    job.preparation_timeout = invalid;
    assert!(job.validate(&spec).is_err());
  }
  job.preparation_timeout = 240;
  job.diagnostic = Some(Diagnostic {
    board_boot_id: BOOT.into(),
    bundle_id: ID.into(),
    authorization: "TF storage reviewed".into(),
    timeout: 300,
    preparation_timeout: 240,
    kernel_faults: vec![TIMEOUT.into()],
    host_marker: json!({"members":[],"remote_output":OUTPUT}),
    board_marker: Value::Null,
  });
  job.validate(&spec)?;
  for faults in [
    vec![HANG.into()],
    vec![TIMEOUT.into(), TIMEOUT.into()],
    vec!["[  15.123456] Oops: kernel".into()],
    vec!["[  16.123456] EXT4-fs error".into()],
  ] {
    job.diagnostic.as_mut().unwrap().kernel_faults = faults;
    assert!(job.validate(&spec).is_err());
  }
  job.diagnostic.as_mut().unwrap().kernel_faults.clear();
  job.validate(&spec)?;
  for marker in [
    json!({"members":[],"reason":"EP execution failed"}),
    json!({"members":[12],"remote_output":OUTPUT}),
    json!({"members":[],"remote_output":"/root/specferry-soc/runs/../unrelated"}),
  ] {
    job.diagnostic.as_mut().unwrap().host_marker = marker;
    assert!(job.validate(&spec).is_err());
  }
  Ok(())
}
