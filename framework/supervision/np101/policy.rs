//! Board policy and host-visible session contract. Each accepted execution belongs
//! to one bundle publication, one fresh run directory and one board boot.
use super::{
  accept_marker, boot_id,
  control::{supervise, Deadlines},
  health, merge, optional,
  package::{safe_name, Manifest, Package},
  read, retain, save, valid_boot, DELAY_SECONDS, MARKER, SDK, STATE, SUPERVISOR,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use specferry_inference::{artifacts::valid_id, Result};
use std::{
  fs::{self, File},
  io::Write,
  path::{Path, PathBuf},
  process::Command,
  time::{Duration, Instant},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Diagnostic {
  pub board_boot_id: String,
  pub bundle_id: String,
  pub authorization: String,
  pub timeout: u32,
  pub preparation_timeout: u32,
  pub kernel_faults: Vec<String>,
  pub host_marker: Value,
  #[serde(default)]
  pub board_marker: Value,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Session {
  pub host: String,
  pub remote_bundle: PathBuf,
  pub remote_output: PathBuf,
  pub bundle_id: String,
  pub preparation_timeout: u32,
  pub inference_timeout: u32,
  pub diagnostic: Option<Diagnostic>,
}

pub fn deployment(path: &Path) -> Result<&str> {
  let name = path
    .file_name()
    .and_then(|n| n.to_str())
    .ok_or("invalid board path")?;
  let parent = Path::new(STATE).join("bundles");
  if !safe_name(name) || parent.join(name).as_os_str() != path.as_os_str() {
    return Err("expected a direct deployment under /root/specferry-soc/bundles".into());
  }
  Ok(name)
}

pub fn check_host(host: &str) -> Result<()> {
  if host.is_empty()
    || host.starts_with('-')
    || !host
      .bytes()
      .all(|c| c.is_ascii_alphanumeric() || b"_.@-".contains(&c))
  {
    return Err("invalid SSH alias".into());
  }
  Ok(())
}

impl Session {
  pub fn validate(&self, manifest: &Manifest) -> Result<Deadlines> {
    check_host(&self.host)?;
    deployment(&self.remote_bundle)?;
    let run_id = self
      .remote_output
      .file_name()
      .and_then(|s| s.to_str())
      .filter(|id| valid_id(id))
      .ok_or("missing unique run ID")?;
    if self.bundle_id != manifest.bundle_id
      || Path::new(STATE).join("runs").join(run_id).as_os_str() != self.remote_output.as_os_str()
    {
      return Err("execution publication or board output differs".into());
    }
    if let Some(d) = &self.diagnostic {
      if d.authorization.trim().is_empty()
        || !valid_boot(&d.board_boot_id)
        || d.bundle_id != self.bundle_id
        || d.timeout != self.inference_timeout
        || d.preparation_timeout != self.preparation_timeout
        || d.host_marker["members"] != json!([])
        || !d.host_marker["remote_output"].as_str().is_some_and(|path| {
          path
            .strip_prefix("/root/specferry-soc/runs/")
            .is_some_and(valid_id)
        })
        || !(d.board_marker.is_null() || d.board_marker.is_object())
        || !health::recovered_storage_event(&d.kernel_faults)
      {
        return Err("invalid diagnostic approval, previous SoC run or kernel baseline".into());
      }
    }
    Deadlines {
      preparation: Some(self.preparation_timeout),
      execution: self.inference_timeout,
      maximum: manifest.max_seconds(),
    }
    .validate()
  }

  pub fn acknowledged(&self) -> &[String] {
    self
      .diagnostic
      .as_ref()
      .map_or(&[], |d| d.kernel_faults.as_slice())
  }

  pub fn previous(&self) -> &Value {
    self
      .diagnostic
      .as_ref()
      .map_or(&Value::Null, |d| &d.board_marker)
  }
}

fn empty(v: &Value) -> bool {
  v.as_array().is_some_and(Vec::is_empty)
}

pub fn released(record: &Value) -> bool {
  ["remaining_processes", "owners_delayed", "delayed_faults"]
    .iter()
    .all(|&name| empty(&record[name]))
    && record["pool_released"] == true
    && record["gfp_released"] == true
    && record["delayed_seconds"]
      .as_f64()
      .is_some_and(|s| s.is_finite() && s >= DELAY_SECONDS as f64)
    && record["monitor_error"].is_null()
    && record["final_check_error"].is_null()
}

pub fn check_prior(session: &Session, prior: &Value, boot: &str) -> Result<()> {
  if session.previous() != prior
    || session
      .diagnostic
      .as_ref()
      .is_some_and(|d| d.board_boot_id != boot)
  {
    return Err("recovery marker or current boot differs from authorization".into());
  }
  if !prior.is_null() {
    let old = prior["board_boot_id"]
      .as_str()
      .filter(|s| valid_boot(s))
      .ok_or("unknown incident boot")?;
    if !released(prior)
      || (old == boot && (!empty(&prior["kernel_faults"]) || !empty(&prior["faults"])))
      || (old != boot && !session.acknowledged().is_empty())
    {
      return Err(
        "diagnostic requires released resources and no unresolved same-boot faults".into(),
      );
    }
  }
  Ok(())
}

pub fn native_complete(run: &Value, execution: &Value, constant_limit: usize) -> bool {
  [run, execution].iter().all(|item| {
    item["schema_version"] == 2 && item["status"] == "executed" && item["released"] == true
  }) && execution["phase"] == "complete"
    && [("const", constant_limit), ("nonconst", 1 << 30)]
      .into_iter()
      .all(|(part, max)| {
        run[format!("{part}_live_bytes")] == 0
          && run[format!("{part}_peak_bytes")]
            .as_u64()
            .is_some_and(|n| (1..=max as u64).contains(&n))
      })
}

pub fn clean(result: &Value) -> bool {
  result["clean"] == true
    && result["child_started"] == true
    && result["exit"] == 0
    && result["error"].is_null()
    && result["stop_reason"].is_null()
    && empty(&result["faults"])
    && empty(&result["kernel_faults"])
    && released(result)
}

fn kernel(out: &Path, name: &str) -> Result<String> {
  let log = health::kernel()?;
  fs::write(out.join(name), &log)?;
  Ok(log)
}

fn check_history(log: &str, known: &[String]) -> Result<()> {
  if health::occurrences(log) != known {
    return Err("kernel fault or mismatched historical record".into());
  }
  Ok(())
}

fn preflight(package: &Package, record: &mut Value) -> Result<Value> {
  let m = &package.manifest;
  let mut params = json!({});
  for (key, &value) in &m.driver_parameters {
    let text = fs::read_to_string(Path::new("/sys/module/galcore/parameters").join(key))?;
    let text = text.trim();
    let actual: u64 = match text.strip_prefix("0x") {
      Some(hex) => u64::from_str_radix(hex, 16)?,
      None => text.parse()?,
    };
    params[key] = json!(actual);
    if actual != value {
      return Err(format!("unexpected driver parameter {key}").into());
    }
  }
  let iomem = fs::read_to_string("/proc/iomem")?;
  let base = m.driver_parameters["contiguousBase"];
  let boundary = format!("-{:08x} : System RAM", base - 1);
  if !iomem.lines().any(|line| line.trim().ends_with(&boundary)) {
    return Err("Linux memory window does not match the device pool".into());
  }
  let before = health::snapshot()?;
  merge(
    record,
    json!({"driver_parameters":params,"iomem":iomem,"before":before,
    "linux_memory_reserve_mib":m.linux_memory_reserve_mib,
    "payload_verification":"publication-and-deployment-metadata"}),
  )?;
  if before["mem_available_kib"]
    .as_u64()
    .is_none_or(|n| n < m.linux_memory_reserve_mib * 1024)
    || health::system_pool(before["pool"].as_str().ok_or("no SYSTEM pool")?)?
      != m.driver_parameters["contiguousSize"]
  {
    return Err("low Linux reserve or invalid SYSTEM pool".into());
  }
  Ok(before)
}

struct Monitor {
  cursor: File,
  stream: File,
  buffer: Vec<u8>,
  reserve: u64,
  next: Instant,
  faults: Vec<String>,
  samples: Vec<Value>,
  breached: bool,
}

impl Monitor {
  fn new(out: &Path, reserve: u64) -> Result<Self> {
    Ok(Self {
      cursor: health::cursor()?,
      stream: File::create_new(out.join("kernel-stream.log"))?,
      buffer: vec![0; 262144],
      reserve,
      next: Instant::now(),
      faults: vec![],
      samples: vec![],
      breached: false,
    })
  }

  fn poll(&mut self) -> Result<Option<String>> {
    let drained = health::drain(&mut self.cursor, &mut self.buffer, 64, |record| {
      self.stream.write_all(record.as_bytes())?;
      self.stream.flush()?;
      self.faults.extend(health::occurrences(record));
      Ok(())
    })?;
    if !self.faults.is_empty() {
      return Ok(Some("kernel fault".into()));
    }
    if !drained {
      return Err("kernel stream backlog exceeds the safety bound".into());
    }
    if Instant::now() >= self.next {
      let sample = health::snapshot()?;
      self.breached |= sample["mem_available_kib"]
        .as_u64()
        .is_none_or(|n| n < self.reserve);
      self.samples.push(sample);
      self.next = Instant::now() + Duration::from_millis(500);
    }
    Ok(
      self
        .breached
        .then(|| "Linux memory reserve breached".into()),
    )
  }

  fn delay(&mut self, result: &mut Value) {
    let start = Instant::now();
    let count = self.faults.len();
    loop {
      if let Err(error) = self.poll() {
        result["monitor_error"] = json!(error.to_string());
      }
      if start.elapsed() >= Duration::from_secs(DELAY_SECONDS) {
        break;
      }
      std::thread::sleep(Duration::from_millis(100));
    }
    result["delayed_seconds"] = json!(start.elapsed().as_secs_f64());
    result["delayed_faults"] = json!(&self.faults[count..]);
    result["faults"] = json!(self.faults);
    if self.breached {
      result["monitor_error"] = json!("Linux memory reserve breached");
    }
  }
}

fn final_checks(
  session: &Session,
  before: &Value,
  constant_limit: usize,
  result: &mut Value,
) -> Result<()> {
  let out = &session.remote_output;
  let log = kernel(out, "kernel-delayed.log")?;
  result["kernel_faults"] = json!(health::new_faults(&log, session.acknowledged()));
  if !log.starts_with(&fs::read_to_string(out.join("kernel-before-child.log"))?) {
    return Err("kernel history changed or truncated".into());
  }
  let after = health::snapshot()?;
  merge(
    result,
    json!({
      "after":after,"owners_delayed":health::owners()?,
      "pool_released":before["pool_used"]==after["pool_used"],
      "gfp_released":before["gfp"]==after["gfp"],
    }),
  )?;
  health::storage()?;
  if result["exit"] == 0 && result["stop_reason"].is_null() && result["error"].is_null() {
    let run = read(&out.join("native/run.json"))?;
    let execution = if result["model_family"] == "qwen3_5" {
      if run["completed_requests"].as_u64().is_none_or(|n| n == 0) {
        return Err("no Qwen request completed".into());
      }
      &run
    } else {
      &read(&out.join("native/execution.json"))?
    };
    result["clean"] = json!(
      run["pack_id"] == result["pack_id"] && native_complete(&run, execution, constant_limit)
    );
    result["clean"] = json!(clean(result));
  }
  Ok(())
}

fn run_inner(session: &Session, doc: &Value, result: &mut Value) -> Result<()> {
  let out = &session.remote_output;
  let marker = Path::new(STATE).join(MARKER);
  let root = &session.remote_bundle;
  let boot = boot_id()?;
  let old = optional(&marker)?;
  check_prior(session, &old, &boot)?;
  let package = Package::deployed(root, doc, false)?;
  let m = &package.manifest;
  let limits = session.validate(m)?;
  let known = session.acknowledged();
  check_history(&kernel(out, "kernel-before.log")?, known)?;
  if !health::owners()?.is_empty() {
    return Err("existing galcore owner".into());
  }
  let before = preflight(&package, result)?;
  let mut monitor = Monitor::new(out, m.linux_memory_reserve_mib * 1024)?;
  let cwd = root.join("runtime");
  if cwd.canonicalize()? != cwd {
    return Err("missing NP101 runtime directory".into());
  }
  let mut guard = Command::new(root.join(SUPERVISOR));
  guard
    .env_clear()
    .env("PATH", "/usr/sbin:/usr/bin:/sbin:/bin")
    .env("LD_LIBRARY_PATH", SDK)
    .env("VIV_MGPU_AFFINITY", "1:0")
    .env("VIVANTE_SDK_DIR", Path::new(SDK).parent().unwrap())
    .env("LJMICRO_SDK_DIR", &cwd)
    .env("SPECFERRY_SDK_TIMING", "off")
    .env("VIV_VX_PROFILE", "0")
    .env("VP_ENABLE_PRINT", "0");
  let args = package.command(out)?;
  if !old.is_null() {
    retain(&marker, &out.join("retained-prior-board-marker.json"), &old)?;
  }
  if let Some(d) = &session.diagnostic {
    result["diagnostic"] = json!({"kernel_faults":known,"authorization":d.authorization,
      "board_boot_id":d.board_boot_id});
  }
  // Attach the live cursor before the final complete snapshot. A fault between
  // these checks and exec is therefore still observed.
  check_history(&kernel(out, "kernel-before-child.log")?, known)?;
  if !health::owners()?.is_empty() || optional(&marker)? != old {
    return Err("ownership or recovery gate changed".into());
  }
  if let Some(reason) = monitor.poll()? {
    return Err(reason.into());
  }
  health::storage()?;
  let mut pending = result.clone();
  pending["output"] = json!(out);
  pending["reason"] = json!("SoC execution or acceptance incomplete");
  save(&marker, &pending)?;
  save(&out.join("pending-marker.json"), &pending)?;
  result["child_started"] = json!(true);
  let child = supervise(&mut guard, out, &cwd, &args, limits, || monitor.poll());
  match child {
    Ok(record) => merge(result, record)?,
    Err(error) => {
      result["error"] = json!(error.to_string());
      if let Ok(record) = read(&out.join("child.json")) {
        if let Err(e) = merge(result, record) {
          result["child_record_error"] = json!(e.to_string());
        }
      }
    }
  }
  if let Err(e) = monitor.poll() {
    result["monitor_error"] = json!(e.to_string());
  }
  monitor.delay(result);
  if let Err(e) = final_checks(session, &before, package.constant_limit, result) {
    result["final_check_error"] = json!(e.to_string());
    result["clean"] = json!(false);
  }
  save(&out.join("memory-samples.json"), &json!(monitor.samples))?;
  let mut finished = result.clone();
  finished["output"] = json!(out);
  finished["reason"] = json!(if clean(result) {
    "awaiting host numerical acceptance"
  } else {
    "SoC run failed"
  });
  if read(&marker)? != pending {
    return Err("pending recovery marker changed".into());
  }
  save(&marker, &finished)?;
  Ok(())
}

pub fn run(session: &Session, doc: &Value) -> Result<Value> {
  let m = Manifest::parse(doc)?;
  session.validate(&m)?;
  let mut result = json!({
    "schema_version":2,"board_boot_id":boot_id()?,"bundle_id":m.bundle_id,
    "pack_id":m.pack_id,"model_id":m.model_id,"sdk":m.sdk,"model_family":m.model_family,
    "preparation_limit_seconds":session.preparation_timeout,
    "inference_limit_seconds":session.inference_timeout,
    "child_deadline_seconds":session.preparation_timeout+session.inference_timeout,
    "clean":false,"faults":[],"child_started":false,"output":session.remote_output,
  });
  if let Err(error) = run_inner(session, doc, &mut result) {
    result["error"] = json!(error.to_string());
    result["clean"] = json!(false);
  }
  save(&session.remote_output.join("result.json"), &result)?;
  Ok(result)
}

pub fn accept(session: &Session, expected: &Value) -> Result<Value> {
  let out = &session.remote_output;
  let marker = Path::new(STATE).join(MARKER);
  let current = optional(&marker)?;
  let accepted = out.join("accepted-marker.json");
  let retained = out.join("retained-prior-board-marker.json");
  let mut record = read(&out.join("result.json"))?;
  if record != *expected
    || !clean(&record)
    || record["output"] != json!(out)
    || record["bundle_id"] != session.bundle_id
    || record["board_boot_id"] != boot_id()?
    || !health::owners()?.is_empty()
  {
    return Err("acceptance identity, boot or owner differs".into());
  }
  record["reason"] = json!("awaiting host numerical acceptance");
  let completed = current == *session.previous() && optional(&accepted)? == record;
  if !completed && current != record {
    return Err("unrelated recovery gate".into());
  }
  if !session.previous().is_null() && read(&retained)? != *session.previous() {
    return Err("prior marker changed".into());
  }
  let before = fs::read_to_string(out.join("kernel-delayed.log"))?;
  let log = kernel(out, "kernel-accepted.log")?;
  check_history(&log, session.acknowledged())?;
  let after = health::snapshot()?;
  health::storage()?;
  if !log.starts_with(&before)
    || ["gfp", "pool_used"]
      .iter()
      .any(|&k| after[k] != record["before"][k])
  {
    return Err("kernel history or resource baseline changed before acceptance".into());
  }
  if !completed {
    accept_marker(&marker, &accepted, &retained, session.previous())?;
  }
  Ok(json!({"accepted":true,"bundle_id":session.bundle_id,"output":out}))
}
