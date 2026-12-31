//! Execute one EP workload with a single deadline and a held recovery gate.
use super::host::{journal, namespace, Gate};
use serde_json::{json, Value};
use specferry_inference::Result;
use specferry_supervise::np101::{
  accept_marker, boot_id,
  control::{supervise, Deadlines},
  health, identity, merge, optional,
  package::stamp,
  read, retain, save, EPOCH,
};
use std::{
  ffi::OsString,
  fs, io,
  os::unix::fs::{symlink, MetadataExt},
  path::{Path, PathBuf},
  process::Command,
  time::{Duration, Instant},
};
use time::{format_description::well_known::Rfc3339, OffsetDateTime};

#[derive(Debug, Clone, clap::Args)]
pub struct Options {
  #[arg(long,default_value_t=120,value_parser=clap::value_parser!(u32).range(1..=300))]
  pub timeout: u32,
  #[arg(long)]
  pub sudo_read_only: bool,
  #[arg(long, conflicts_with = "sdk_summary")]
  pub sdk_timing: bool,
  #[arg(long)]
  pub sdk_summary: bool,
  #[arg(long)]
  pub trace_driver: bool,
  #[arg(long, conflicts_with = "numerical_diagnostic")]
  pub board_power_cycled: bool,
  #[arg(long)]
  pub numerical_diagnostic: bool,
  #[arg(long)]
  pub profiler_output: Option<PathBuf>,
}

impl Default for Options {
  fn default() -> Self {
    Self {
      timeout: 120,
      sudo_read_only: false,
      sdk_timing: false,
      sdk_summary: false,
      trace_driver: false,
      board_power_cycled: false,
      numerical_diagnostic: false,
      profiler_output: None,
    }
  }
}

impl Options {
  fn recovery(&self) -> bool {
    self.board_power_cycled || self.numerical_diagnostic
  }

  fn validate(&self) -> Result<Deadlines> {
    if self.sdk_timing && self.sdk_summary {
      return Err("SDK call timing and summary timing are mutually exclusive".into());
    }
    if self.profiler_output.is_some()
      && (self.recovery() || self.sdk_summary || self.sdk_timing || self.trace_driver)
    {
      return Err("profiler capture requires a separate run".into());
    }
    if self.board_power_cycled && self.numerical_diagnostic {
      return Err("recovery modes cannot be combined".into());
    }
    Deadlines {
      preparation: None,
      execution: self.timeout,
      maximum: 300,
    }
    .validate()
  }

  fn timing(&self) -> &'static str {
    if self.sdk_timing {
      "calls"
    } else if self.sdk_summary {
      "summary"
    } else {
      "off"
    }
  }
}

fn healthy(record: &Value) -> bool {
  record["faults"] == json!([]) && record["owners"] == ""
}

fn filter(mut row: Value, baseline: &Value) -> Result<Value> {
  let events: Vec<String> = serde_json::from_value(row["faults"].clone())?;
  let mut known: Vec<String> = if row["boot_id"] == baseline["boot_id"] {
    serde_json::from_value(baseline["faults"].clone())?
  } else {
    Vec::new()
  };
  known.retain(|line| {
    let date = line.as_bytes();
    date.len() > 10
      && date[4] == b'-'
      && date[7] == b'-'
      && date[10] == b'T'
      && date[..10]
        .iter()
        .enumerate()
        .all(|(i, b)| i == 4 || i == 7 || b.is_ascii_digit())
  });
  let (current, old) = health::partition(events, &known);
  row["faults"] = json!(current);
  row["historical_faults"] = json!(old);
  Ok(row)
}

fn power_cycle(previous: &Value, boot: &str) -> Result<Value> {
  let mut known = Vec::<String>::new();
  if previous["boot_id"] == boot {
    let gate = previous
      .get("final_health")
      .unwrap_or(&previous["kernel_gate"]);
    for name in ["faults", "historical_faults"] {
      if let Some(lines) = gate.get(name) {
        known.extend(serde_json::from_value::<Vec<String>>(lines.clone())?);
      }
    }
  }
  Ok(json!({"boot_id":boot,"faults":known}))
}

fn recovery_check(previous: &Value, options: &Options, boot: &str) -> Result<()> {
  if previous.is_null() {
    if options.numerical_diagnostic {
      return Err("numerical diagnostic requires a recorded failure".into());
    }
    return Ok(());
  }
  if !options.recovery()
    || previous.get("remote_output").is_some()
    || previous.get("board_boot_id").is_some()
    || !previous["boot_id"]
      .as_str()
      .is_some_and(specferry_supervise::np101::valid_boot)
  {
    return Err("not a confirmed EP recovery".into());
  }
  let members = previous["members"]
    .as_array()
    .ok_or("missing EP release evidence")?;
  if previous["boot_id"] == boot {
    if previous["pid_namespace"] != json!(namespace()?) {
      return Err("inspect the EP incident in its original PID namespace".into());
    }
    for member in members {
      let pid = member
        .as_u64()
        .or_else(|| member["pid"].as_u64())
        .filter(|&pid| pid > 0 && pid <= i32::MAX as u64)
        .ok_or("invalid previous EP process")?;
      match fs::read_to_string(format!("/proc/{pid}/stat")) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
        Err(e) => return Err(e.into()),
        Ok(stat) => {
          let fields = stat
            .rsplit_once(')')
            .ok_or("invalid process record")?
            .1
            .split_whitespace()
            .collect::<Vec<_>>();
          let started = fields.get(19).ok_or("missing process start time")?;
          let expected = member.get("start_ticks").and_then(Value::as_str);
          if fields[0] != "Z" && expected.is_none_or(|t| t == *started) {
            return Err(format!("previous EP process {pid} remains active").into());
          }
        }
      }
    }
  }
  if options.numerical_diagnostic
    && (previous["boot_id"] != boot
      || !members.is_empty()
      || previous["numerical_only"] != true
      || !healthy(&previous["kernel_gate"])
      || !clean_execution(&previous["execution"]))
  {
    return Err("numerical diagnostic requires a fully released numerical failure".into());
  }
  Ok(())
}

fn snapshot(prefix: &Path, sudo: bool, base: &Value) -> Result<Value> {
  let log = journal(sudo, &prefix.with_extension("log"))?;
  // Only journalctl can be elevated. A failed ownership check is not evidence of release.
  let status = Command::new("timeout")
    .args(["-k", "1", "5", "fuser", "/dev/galcore"])
    .output()?;
  let owners = String::from_utf8(status.stdout)?;
  let owners = owners.trim();
  if !matches!(status.status.code(), Some(0 | 1))
    || (status.status.code() == Some(1) && !status.stderr.is_empty())
    || (status.status.success() && owners.is_empty())
  {
    return Err(
      format!(
        "cannot establish EP ownership: {}",
        String::from_utf8_lossy(&status.stderr)
      )
      .into(),
    );
  }
  let record = filter(
    json!({
      "checked_at":OffsetDateTime::now_utc().format(&Rfc3339)?,
      "boot_id":boot_id()?,"faults":health::occurrences(&log),"owners":owners,
    }),
    base,
  )?;
  save(&prefix.with_extension("json"), &record)?;
  Ok(record)
}

fn usage() -> Result<libc::rusage> {
  let mut out = std::mem::MaybeUninit::uninit();
  if unsafe { libc::getrusage(libc::RUSAGE_CHILDREN, out.as_mut_ptr()) } != 0 {
    return Err(io::Error::last_os_error().into());
  }
  Ok(unsafe { out.assume_init() })
}

fn seconds(t: libc::timeval) -> f64 {
  t.tv_sec as f64 + t.tv_usec as f64 / 1e6
}

pub fn clean_execution(execution: &Value) -> bool {
  execution["returncode"] == 0
    && execution["timeout"] == false
    && execution["process_group_exited"] == true
    && execution["remaining_processes"] == json!([])
    && execution["device_recovery_required"] == false
}

fn recovery_required(child: &Value) -> bool {
  child["exit"].as_i64().is_none_or(|code| code < 0)
    || !child["stop_reason"].is_null()
    || child["remaining_processes"] != json!([])
    || child["child_started"] != true
    || !child["error"].is_null()
}

struct Run<'a> {
  binary: &'a Path,
  arguments: &'a [OsString],
  sdk: &'a Path,
  options: &'a Options,
  limits: Deadlines,
  out: &'a Path,
  baseline: &'a Value,
}

impl Run<'_> {
  fn execute(&self) -> Result<Value> {
    let options = self.options;
    let binary = self.binary.canonicalize()?;
    let supervisor = binary.with_file_name("specferry_supervise");
    let sdk = self.sdk.canonicalize()?;
    let manifest = crate::deploy::np101::sdk(identity::EP_PROFILE, &sdk)?;
    if fs::read_to_string("/sys/module/galcore/srcversion")?.trim() != manifest.profile {
      return Err("unrecognized EP driver".into());
    }
    if std::env::var_os("LD_PRELOAD").is_some_and(|s| !s.is_empty()) {
      return Err("EP execution rejects inherited LD_PRELOAD".into());
    }
    let device = self.out.join("device");
    fs::create_dir(&device)?;
    let guard_out = device.join("supervision");
    fs::create_dir(&guard_out)?;
    symlink("supervision/native.log", device.join("sdk.log"))?;
    let header = Path::new("/usr/inc/CL/cl_viv_vx_ext.h");
    if header.is_file() {
      fs::copy(header, device.join("cl_viv_vx_ext.h"))?;
    }
    let mut guard = Command::new(&supervisor);
    for (key, _) in std::env::vars_os() {
      if ["LD_", "SPECFERRY_", "VP_", "VIV_"]
        .iter()
        .any(|p| key.to_string_lossy().starts_with(p))
      {
        guard.env_remove(key);
      }
    }
    guard
      .env("LD_LIBRARY_PATH", &sdk)
      .env("VIV_VX_ENABLE_PRINT_TARGET", "0")
      .env("VIV_VX_PROFILE", "0")
      .env("VIV_MEMORY_PROFILE", "0")
      .env("VP_ENABLE_PRINT", "0")
      .env("SPECFERRY_SDK_TIMING", options.timing());
    if let Some(path) = &options.profiler_output {
      let path = std::path::absolute(path)?;
      if path.try_exists()? || path.is_symlink() {
        return Err("profiler evidence already exists".into());
      }
      fs::create_dir_all(path.parent().ok_or("invalid profiler destination")?)?;
      guard.env("VIV_VX_PROFILE", "1").env("VP_OUTPUT", path);
    }
    let mut command: Vec<OsString> = Vec::new();
    if options.trace_driver {
      command.extend(
        [
          "strace",
          "-f",
          "-tt",
          "-T",
          "-yy",
          "-e",
          "trace=ioctl",
          "-o",
        ]
        .map(OsString::from),
      );
      command.push(device.join("driver.strace").into_os_string());
    }
    command.push(binary.clone().into_os_string());
    command.extend_from_slice(self.arguments);
    let mut evidence = json!({
      "command":command.iter().map(|s|s.to_string_lossy()).collect::<Vec<_>>(),
      "boot_id":boot_id()?,"binary":stamp(&binary)?,"supervisor":stamp(&supervisor)?,
      "sdk_library_directory":sdk,"sdk":manifest,"timeout":false,"timeout_seconds":options.timeout,
      "driver_traced":options.trace_driver,"sdk_timing":options.sdk_timing,
      "sdk_summary":options.sdk_summary,"hardware_execution_proven":false,
      "profiler":{"requested":options.profiler_output.is_some(),
        "output":options.profiler_output,"console_print_requested":false}
    });
    let file = device.join("execution-evidence.json");
    save(&file, &evidence)?;
    let before = usage()?;
    let start = Instant::now();
    let mut sample = start;
    let result = supervise(
      &mut guard,
      &guard_out,
      &device,
      &command,
      self.limits,
      || {
        if sample.elapsed() < Duration::from_secs(5) {
          return Ok(None);
        }
        sample = Instant::now();
        let now = snapshot(
          &self.out.join("monitor"),
          options.sudo_read_only,
          self.baseline,
        )?;
        if now["faults"] != json!([]) || now["boot_id"] != evidence["boot_id"] {
          return Ok(Some("kernel fault".into()));
        }
        Ok(None)
      },
    );
    let cpu = usage()?;
    let failed = result.is_err();
    let child = match result {
      Ok(value) => value,
      Err(e) => {
        evidence["supervisor_failure"] = json!(e.to_string());
        optional(&guard_out.join("child.json"))?
      }
    };
    let members = &child["remaining_processes"];
    merge(
      &mut evidence,
      json!({
        "returncode":child["exit"],"timeout":child["stop_reason"]=="child deadline expired",
        "remaining_processes":members,"process_group_exited":members==&json!([]),
        "device_recovery_required":failed || recovery_required(&child),
        "supervision":child,"wall_seconds":start.elapsed().as_secs_f64(),
        "host_cpu_user_seconds":seconds(cpu.ru_utime)-seconds(before.ru_utime),
        "host_cpu_system_seconds":seconds(cpu.ru_stime)-seconds(before.ru_stime),
        "host_peak_rss_kib":(cpu.ru_maxrss>before.ru_maxrss).then_some(cpu.ru_maxrss),
      }),
    )?;
    save(&file, &evidence)?;
    Ok(evidence)
  }
}

pub fn run_guarded(
  root: &Path,
  binary: &Path,
  arguments: &[OsString],
  output: &Path,
  sdk: &Path,
  options: &Options,
  evaluate: impl FnOnce(&Value) -> Result<Value>,
) -> Result<Value> {
  let limits = options.validate()?;
  let binary = binary.canonicalize()?;
  for path in [&binary, &binary.with_file_name("specferry_supervise")] {
    let metadata = path.symlink_metadata()?;
    if !metadata.is_file() || metadata.mode() & 0o111 == 0 {
      return Err(format!("missing EP executable: {}", path.display()).into());
    }
  }
  let gate = Gate::acquire(root, options.recovery())?;
  let prior = &gate.previous;
  let boot = boot_id()?;
  recovery_check(prior, options, &boot)?;
  let epoch = gate.state.join(EPOCH);
  let mut baseline = if options.board_power_cycled {
    power_cycle(prior, &boot)?
  } else {
    optional(&epoch)?
  };
  fs::create_dir_all(output)?;
  let out = output.canonicalize()?;
  for name in [
    "device",
    "health.json",
    "incident.json",
    "completed-run-marker.json",
  ] {
    if out.join(name).try_exists()? {
      return Err("EP destination contains existing evidence".into());
    }
  }
  let pre = snapshot(&out.join("preflight"), options.sudo_read_only, &baseline)?;
  if !healthy(&pre) || pre["boot_id"] != boot {
    return Err("EP preflight failed".into());
  }
  if !prior.is_null() {
    retain(
      &gate.marker,
      &out.join("previous-recovery-marker.json"),
      prior,
    )?;
  }
  if options.board_power_cycled {
    baseline["confirmed_at"] = pre["checked_at"].clone();
    baseline["evidence"] = json!(out);
    save(&out.join("board-power-cycle.json"), &baseline)?;
  }
  let pending = gate.pending(&out, "EP execution or delayed checks incomplete")?;
  let mut report = json!({"passed":false});
  let result = (Run {
    binary: &binary,
    arguments,
    sdk,
    options,
    limits,
    out: &out,
    baseline: &baseline,
  })
  .execute();
  let mut errors = Vec::new();
  match result {
    Ok(record) => report["execution"] = record,
    Err(e) => errors.push(e.to_string()),
  }
  // Preserve both inspections even if execution, evaluation or one journal read fails.
  for phase in ["immediate", "postflight"] {
    if phase == "postflight" {
      std::thread::sleep(Duration::from_secs(45));
    }
    match snapshot(&out.join(phase), options.sudo_read_only, &baseline) {
      Ok(record) => report[phase] = record,
      Err(e) => errors.push(e.to_string()),
    }
  }
  if clean_execution(&report["execution"]) {
    match evaluate(&report["execution"]) {
      Ok(evaluated) => {
        if !evaluated["passed"].is_boolean()
          || ["execution", "immediate", "postflight", "error"]
            .iter()
            .any(|k| evaluated.get(k).is_some())
        {
          errors.push("invalid numerical report".into());
        } else {
          merge(&mut report, evaluated)?;
        }
      }
      Err(e) => errors.push(e.to_string()),
    }
  }
  let release = ["immediate", "postflight"]
    .into_iter()
    .all(|name| healthy(&report[name]) && report[name]["boot_id"] == boot);
  let numerical_only = report["passed"] == false
    && report["checks"]["release"] == true
    && errors.is_empty()
    && release
    && clean_execution(&report["execution"]);
  report["passed"] = json!(report["passed"] == true && errors.is_empty() && release);
  if !errors.is_empty() {
    report["error"] = json!(errors);
  }
  save(&out.join("health.json"), &report)?;
  if read(&gate.marker)? != pending {
    return Err("EP marker changed while the lock was held".into());
  }
  if report["passed"] == true {
    if options.board_power_cycled {
      save(&epoch, &baseline)?;
    }
    accept_marker(
      &gate.marker,
      &out.join("completed-run-marker.json"),
      &out.join("previous-recovery-marker.json"),
      if options.numerical_diagnostic {
        prior
      } else {
        &Value::Null
      },
    )?;
  } else {
    let mut incident = pending;
    let phase = if out.join("device/phase.json").is_file() {
      "phase.json"
    } else {
      "execution.json"
    };
    merge(
      &mut incident,
      json!({
        "reason":"EP execution or acceptance failed","execution":report["execution"],
        "numerical_only":numerical_only,
        "kernel_gate":report["postflight"],"members":report["execution"]["remaining_processes"],
        "phase":optional(&out.join("device").join(phase))?,
        "established_cause":null,
        "next_action":"Stop, preserve evidence and review the incident ledger"
      }),
    )?;
    save(&out.join("incident.json"), &incident)?;
    save(&gate.marker, &incident)?;
  }
  Ok(report)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn recovery_cannot_discard_soc_or_still_active_incidents() -> Result<()> {
    let boot = boot_id()?;
    let mut record = json!({"boot_id":boot,"pid_namespace":namespace()?,
      "members":[],"kernel_gate":{"faults":[],"owners":""},"numerical_only":true,
      "execution":{"process_group_exited":true,"remaining_processes":[],"returncode":0,
      "timeout":false,"device_recovery_required":false}});
    let diagnostic = Options {
      numerical_diagnostic: true,
      ..Default::default()
    };
    let reset = Options {
      board_power_cycled: true,
      ..Default::default()
    };
    recovery_check(&record, &diagnostic, &boot)?;
    record["numerical_only"] = json!(false);
    assert!(recovery_check(&record, &diagnostic, &boot).is_err());
    recovery_check(&record, &reset, &boot)?;
    record["members"] = json!([std::process::id()]);
    assert!(recovery_check(&record, &reset, &boot).is_err());
    record["members"] = json!([]);
    record["remote_output"] = json!("runs/stopped");
    assert!(recovery_check(&record, &reset, &boot).is_err());
    Ok(())
  }
  #[test]
  fn acknowledged_faults_are_specific_to_boot_timestamp_and_occurrence() -> Result<()> {
    let old = "2026-10-14T18:25:45.057746+0800 host kernel: EDMA timeout";
    let new = "2026-10-15T08:55:00.000000+0800 host kernel: EDMA timeout";
    let prior = json!({"boot_id":"same","kernel_gate":{"faults":[old],"owners":""}});
    let base = power_cycle(&prior, "same")?;
    let row = json!({"boot_id":"same","faults":[old],"owners":""});
    let clean = filter(row.clone(), &base)?;
    assert!(healthy(&clean));
    assert_eq!(clean["historical_faults"], json!([old]));
    for faults in [
      json!([old, new]),
      json!([old, old]),
      json!(["EDMA timeout"]),
    ] {
      let mut row = row.clone();
      row["faults"] = faults;
      assert!(!healthy(&filter(row, &base)?));
    }
    assert!(!healthy(&filter(row, &power_cycle(&prior, "new")?)?));
    Ok(())
  }

  #[test]
  fn timing_and_deadline_choices_are_fixed_before_opening_the_device() {
    let mut options = Options::default();
    assert_eq!(options.timing(), "off");
    for timeout in [0, 301] {
      options.timeout = timeout;
      assert!(options.validate().is_err());
    }
    options.timeout = 300;
    options.sdk_summary = true;
    assert_eq!(options.timing(), "summary");
    options.sdk_timing = true;
    assert!(options.validate().is_err());
    options.sdk_summary = false;
    assert_eq!(options.timing(), "calls");
    options.profiler_output = Some("capture".into());
    assert!(options.validate().is_err());
    options.sdk_timing = false;
    assert!(options.validate().is_ok());
    options.board_power_cycled = true;
    assert!(options.validate().is_err());
  }

  #[test]
  fn timeout_or_signal_is_fatal_even_if_the_exit_code_looks_successful() {
    let mut child = json!({"child_started":true,"exit":0,"stop_reason":"child deadline expired",
      "remaining_processes":[]});
    assert!(recovery_required(&child));
    child["stop_reason"] = Value::Null;
    assert!(!recovery_required(&child));
    child["exit"] = json!(1);
    assert!(!recovery_required(&child));
    child["exit"] = json!(-15);
    assert!(recovery_required(&child));
    child["exit"] = json!(0);
    child["remaining_processes"] = json!([21]);
    assert!(recovery_required(&child));
  }

  #[test]
  fn no_ordinary_run_can_clear_a_pending_marker_or_contend_for_its_lock() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let guard = Gate::acquire(dir.path(), false)?;
    assert!(Gate::acquire(dir.path(), true).is_err());
    let path = guard.marker.clone();
    drop(guard);
    for contents in [
      "",
      "null",
      "{}",
      r#"{"boot_id":"previous","members":[]}"#,
      r#"{"pid_namespace":"another","members":[{"pid":1}]}"#,
    ] {
      fs::write(&path, contents)?;
      assert!(Gate::acquire(dir.path(), false).is_err());
      assert_eq!(fs::read_to_string(&path)?, contents);
    }
    Ok(())
  }
}
