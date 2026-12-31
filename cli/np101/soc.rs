//! NP101 SoC deployment, one-shot submission and resumable collection.
use super::{
  host::{isolated, namespace, Gate},
  transport::{self, Remote},
};
use crate::deploy::np101::{publication_id, qwen, validate};
use clap::Args;
use serde_json::{json, Value};
use specferry_inference::Result;
use specferry_supervise::np101::{
  accept_marker,
  board::upload_files,
  boot_id, merge,
  package::Package,
  policy::{self, Diagnostic, Session},
  read, retain, save, STATE, SUPERVISOR,
};
use std::{
  fs,
  path::{Path, PathBuf},
  time::{Duration, Instant},
};

#[derive(Debug, Clone, Args)]
struct Target {
  bundle: PathBuf,
  #[arg(long, default_value = "np101")]
  host: String,
  #[arg(long)]
  remote: Option<PathBuf>,
}

impl Target {
  // Collection must still retrieve the board evidence for a failed numerical check.
  fn checked_package(&self) -> Result<Package> {
    let package = Package::local(&self.bundle)?;
    let dir = package.root.join("request");
    qwen::validate_metadata(&package.request_metadata, &package.request, "soc")?;
    qwen::validate_reference(&dir, &package.request)?;
    Ok(package)
  }

  fn destination(&self) -> Result<PathBuf> {
    policy::check_host(&self.host)?;
    let destination = match &self.remote {
      Some(path) => path.clone(),
      None => Path::new(STATE).join("bundles").join(
        self
          .bundle
          .canonicalize()?
          .file_name()
          .ok_or("missing bundle name")?,
      ),
    };
    policy::deployment(&destination)?;
    Ok(destination)
  }
}

#[derive(Debug, Clone, Args)]
pub struct Deploy {
  #[command(flatten)]
  target: Target,
  /// Recheck an existing deployment and refresh its receipt.
  #[arg(long, conflicts_with = "reuse_from")]
  verify_only: bool,
  /// Direct, verified sibling deployment to reuse. Repeat for multiple sources.
  #[arg(long)]
  reuse_from: Vec<PathBuf>,
}

impl Deploy {
  pub fn run(&self, root: &Path) -> Result<Value> {
    let dest = self.target.destination()?;
    let bundle = self.target.checked_package()?;
    let sources = self
      .reuse_from
      .iter()
      .map(|p| policy::deployment(p))
      .collect::<Result<Vec<_>>>()?;
    let gate = Gate::acquire(root, self.verify_only)?;
    let path = gate.state.join("np101-deployments").join(publication_id()?);
    fs::create_dir_all(&path)?;
    isolated(&path.join("host-kernel-before.log"))?;
    let m = &bundle.manifest;
    let remote = Remote {
      host: &self.target.host,
      remote: &dest,
      package: &bundle,
    };
    let mut packet = json!({"remote_bundle":dest,"manifest":bundle.doc,"sources":sources});
    let start = Instant::now();
    let (mut verified, transferred) = if self.verify_only {
      (remote.call("verify", &packet, 300)?.json()?, 0)
    } else {
      let staging = transport::temporary(
        remote.host,
        &bundle.root.join(SUPERVISOR),
        "stage",
        &packet,
        90,
      )?
      .json()?;
      save(&path.join("staging.json"), &staging)?;
      if staging["bundle_id"] != m.bundle_id {
        return Err("remote publication differs".into());
      }
      let shared: Vec<String> = serde_json::from_value(staging["shared"].clone())?;
      let files = upload_files(m, &shared)?;
      packet["files"] = json!(files);
      let (receipt, bytes) = remote.upload(&packet, &files)?;
      (receipt, bytes + m.files[SUPERVISOR].bytes)
    };
    if verified["verified"] != true
      || verified["bundle_id"] != m.bundle_id
      || verified["pack_id"] != m.pack_id
      || verified["files"] != m.files.len()
    {
      return Err("remote deployment receipt differs from the selected bundle".into());
    }
    merge(
      &mut verified,
      json!({"host":remote.host,"remote":dest,"payload_bytes":m.payload_bytes,
      "transferred_payload_bytes":transferred,"verify_only":self.verify_only,
      "deployment_seconds":start.elapsed().as_secs_f64(),"evidence":path}),
    )?;
    save(&path.join("deployment.json"), &verified)?;
    Ok(verified)
  }
}

#[derive(Debug, Clone, Args)]
pub struct Run {
  #[command(flatten)]
  target: Target,
  #[arg(long)]
  output: PathBuf,
  #[arg(long,default_value_t=300,value_parser=clap::value_parser!(u32).range(1..=600))]
  timeout: u32,
  #[arg(long,default_value_t=240,value_parser=clap::value_parser!(u32).range(1..=240))]
  prepare_timeout: u32,
  /// Explicit diagnostic authorization bound to the retained markers and this publication.
  #[arg(long)]
  diagnostic_baseline: Option<PathBuf>,
}

fn launch(remote: &Remote<'_>, session: &Session, output: &Path) -> Result<()> {
  let packet = json!({"session":session,"remote_bundle":remote.remote,
    "manifest":remote.package.doc});
  submit_and_watch(
    packet,
    session,
    output,
    |op, data, seconds| remote.call(op, data, seconds),
    || std::thread::sleep(Duration::from_secs(5)),
  )
}

fn submit_and_watch(
  mut packet: Value,
  session: &Session,
  output: &Path,
  mut request: impl FnMut(&str, &Value, u32) -> Result<transport::Response>,
  mut pause: impl FnMut(),
) -> Result<()> {
  let response = request("submit", &packet, 30)?;
  response.log(&output.join("submit.log"))?;
  let pid = match response.code {
    Some(0) => {
      let reply = response.json()?;
      if reply["output"] != json!(session.remote_output) || reply["bundle_id"] != session.bundle_id
      {
        return Err("supervisor acknowledgement differs from this run".into());
      }
      save(&output.join("supervisor.json"), &reply)?;
      Some(
        reply["remote_pid"]
          .as_u64()
          .filter(|&n| n > 0 && n <= i32::MAX as u64)
          .ok_or("missing supervisor process ID")?,
      )
    }
    Some(124 | 137 | 255) | None => {
      save(
        &output.join("launch-transport-error.json"),
        &json!({"exit":response.code}),
      )?;
      None
    }
    _ => return Err("board rejected submission, see submit.log and preserve the gate".into()),
  };
  // Lost SSH can mean the worker already exists. Only ask for this run's state.
  packet["pid"] = json!(pid);
  let deadline = Instant::now()
    + Duration::from_secs(u64::from(session.preparation_timeout + session.inference_timeout) + 120);
  while Instant::now() < deadline {
    match request("status", &packet, 15).and_then(|reply| reply.json()) {
      Ok(reply) => {
        if reply["output"] != json!(session.remote_output) {
          return Err("unrelated board reply".into());
        }
        match reply["status"].as_str() {
          Some("ready") => return Ok(()),
          Some("pending") => {}
          Some("exited") => {
            save(&output.join("supervisor-exited.json"), &reply)?;
            return Err("board supervisor exited without a result, retain the gate".into());
          }
          _ => return Err("invalid board supervisor status".into()),
        }
      }
      Err(error) => save(
        &output.join("transport-error.json"),
        &json!({"error":error.to_string()}),
      )?,
    }
    pause();
  }
  Err("result unavailable, preserve the marker and resume collection".into())
}

impl Run {
  pub fn run(&self, root: &Path) -> Result<Value> {
    let package = self.target.checked_package()?;
    let diagnostic = self
      .diagnostic_baseline
      .as_deref()
      .map(|p| read(p).and_then(|v| Ok(serde_json::from_value::<Diagnostic>(v)?)))
      .transpose()?;
    let session = Session {
      host: self.target.host.clone(),
      remote_bundle: self.target.destination()?,
      remote_output: Path::new(STATE).join("runs").join(publication_id()?),
      bundle_id: package.manifest.bundle_id.clone(),
      preparation_timeout: self.prepare_timeout,
      inference_timeout: self.timeout,
      diagnostic,
    };
    session.validate(&package.manifest)?;
    let gate = Gate::acquire(root, session.diagnostic.is_some())?;
    if let Some(d) = &session.diagnostic {
      if gate.previous != d.host_marker
        || gate.previous.is_null()
        || gate.previous["pid_namespace"] != json!(namespace()?)
      {
        return Err("host incident differs from diagnostic authorization".into());
      }
    }
    let path = std::path::absolute(&self.output)?;
    fs::create_dir_all(path.parent().ok_or("invalid output path")?)?;
    fs::create_dir(&path)?;
    let out = path.canonicalize()?;
    isolated(&out.join("host-kernel-before.log"))?;
    save(&out.join("session.json"), &json!(session))?;
    if session.diagnostic.is_some() {
      retain(
        &gate.marker,
        &out.join("retained-prior-host-marker.json"),
        &gate.previous,
      )?;
    }
    let pending = json!({
      "boot_id":boot_id()?,"pid_namespace":namespace()?,"members":[],
      "reason":"SoC remote execution or acceptance incomplete","evidence":out,
      "remote_output":session.remote_output,"bundle_id":session.bundle_id,
    });
    save(&gate.marker, &pending)?;
    let remote = Remote {
      host: &session.host,
      remote: &session.remote_bundle,
      package: &package,
    };
    if let Err(error) = launch(&remote, &session, &out) {
      save(
        &out.join("interrupted.json"),
        &json!({"error":error.to_string(),
        "remote_output":session.remote_output}),
      )?;
      return Err(error);
    }
    collect(&gate, &out, &package, &session)
  }
}

#[derive(Debug, Clone, Args)]
pub struct Collect {
  bundle: PathBuf,
  #[arg(long)]
  output: PathBuf,
}

impl Collect {
  pub fn run(&self, root: &Path) -> Result<Value> {
    let out = self.output.canonicalize()?;
    let package = Package::local(&self.bundle)?;
    let session = serde_json::from_value(read(&out.join("session.json"))?)?;
    let gate = Gate::acquire(root, true)?;
    collect(&gate, &out, &package, &session)
  }
}

fn collect(gate: &Gate, out: &Path, package: &Package, session: &Session) -> Result<Value> {
  session.validate(&package.manifest)?;
  let mut pending = read(&gate.marker)?;
  if pending["evidence"] != json!(out)
    || pending["remote_output"] != json!(session.remote_output)
    || pending["boot_id"] != boot_id()?
    || pending["pid_namespace"] != json!(namespace()?)
    || pending["bundle_id"] != session.bundle_id
  {
    return Err("collection cannot release an unrelated recovery gate".into());
  }
  let remote = Remote {
    host: &session.host,
    remote: &session.remote_bundle,
    package,
  };
  let mut packet = json!({"session":session,"remote_bundle":session.remote_bundle,
    "manifest":package.doc});
  let folder = out.join("board");
  if !folder.try_exists()? {
    let staging = out.join(format!(".collect-{}", publication_id()?));
    if let Err(error) = remote.collect(&packet, &staging) {
      save(
        &out.join("collection-transport-error.json"),
        &json!({"error":error.to_string(),
        "partial":staging}),
      )?;
      return Err(error);
    }
    fs::rename(staging, &folder)?;
  }
  if folder.canonicalize()? != folder || read(&folder.join("launch.json"))? != packet {
    return Err("collected launch differs from requested run".into());
  }
  let board = read(&folder.join("result.json"))?;
  let m = &package.manifest;
  let matching = board["bundle_id"] == session.bundle_id
    && board["output"] == json!(session.remote_output)
    && board["pack_id"] == m.pack_id
    && board["model_id"] == m.model_id
    && board["model_family"] == m.model_family
    && board["sdk"] == json!(m.sdk);
  let numerical = if matching && policy::clean(&board) {
    validate::evaluate(&package.root.join("request"), &folder.join("native"), "soc")
      .unwrap_or_else(|error| json!({"passed":false,"error":error.to_string()}))
  } else {
    json!({"passed":false})
  };
  let host = isolated(&out.join("host-kernel-after.log"));
  let passed = host.is_ok() && numerical["passed"] == true && matching && policy::clean(&board);
  let mut summary = json!({"passed":false,"checks_passed":passed,"board":board,
    "model_family":m.model_family,"request_options":m.request_options,"numerical":numerical,
    "host_boot_id":boot_id()?,"output":out,"hardware_execution_proven":false});
  if let Err(e) = host {
    summary["host_error"] = json!(e.to_string());
  }
  save(&out.join("summary.json"), &summary)?;
  if read(&gate.marker)? != pending {
    return Err("pending gate changed while collecting".into());
  }
  if passed {
    let prior = session
      .diagnostic
      .as_ref()
      .map_or(&Value::Null, |d| &d.host_marker);
    let retained = out.join("retained-prior-host-marker.json");
    if !prior.is_null() && read(&retained)? != *prior {
      return Err("prior host marker changed".into());
    }
    packet["result"] = board;
    let reply = remote.call("accept", &packet, 30)?.json()?;
    if reply["accepted"] != true
      || reply["bundle_id"] != session.bundle_id
      || reply["output"] != json!(session.remote_output)
    {
      return Err("board did not acknowledge this run".into());
    }
    save(&out.join("board-acceptance.json"), &reply)?;
    accept_marker(
      &gate.marker,
      &out.join("accepted-host-marker.json"),
      &retained,
      prior,
    )?;
    summary["passed"] = json!(true);
    summary["recovery_cleared"] = json!(prior.is_null());
    save(&out.join("summary.json"), &summary)?;
  } else {
    merge(
      &mut pending,
      json!({"reason":"SoC execution or acceptance failed",
      "board_boot_id":board["board_boot_id"],"kernel_faults":board["kernel_faults"],
      "final_health":board}),
    )?;
    save(&gate.marker, &pending)?;
    save(
      &out.join("incident.json"),
      &json!({"observed":pending,"established_cause":null,
      "next_action":"Stop board work and review SDK and kernel evidence"}),
    )?;
  }
  Ok(summary)
}

#[cfg(test)]
use specferry_supervise::np101::{identity, package::PROGRAM};
#[cfg(test)]
#[path = "../../tests/unit/tools/np101_fixture.rs"]
mod np101_fixture;

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn deployment_and_launch_reject_same_size_input_changes_before_the_gate() -> Result<()> {
    use crate::deploy::np101::generation_defaults;
    use np101_fixture::{fixture, refresh, MODEL, PACK};

    let scratch = tempfile::tempdir()?;
    let target = Target {
      bundle: scratch.path().join("bundle"),
      host: "np101".into(),
      remote: None,
    };
    let doc = fixture(&target.bundle, MODEL, 1)?;
    let dir = target.bundle.join("request");
    let request = dir.join("request.json");
    let reference = dir.join("reference.json");
    let mut metadata = read(&request)?;
    let source = json!({"engine":"specferry-qwen-cpu","version":1,"precision":"deployment-fp16",
      "policy":"sequential","transformers_reference":"5.16.1"});
    let mut effective = generation_defaults();
    merge(&mut effective, metadata["selection"]["effective"].take())?;
    merge(
      &mut metadata,
      json!({
        "reference":source,
        "selection":{"mode":"greedy","origin":"generation_config",
          "defaults_from":"transformers-5.16.1",
          "effective":effective,"overrides":{"max_new_tokens":16},
          "empty_prompt":"empty token sequences are rejected, BOS sentinel is unused"}
      }),
    )?;
    save(&request, &metadata)?;
    let kv = json!({"shape":[1,2,3,256],"dtype":"<f2"});
    save(
      &reference,
      &json!({"schema_version":2,"pack_id":PACK,"tokens":[248044],
      "prompt_tokens":[1,7,9],"prompt_length":3,"consumed":3,"stop_reason":"eos",
      "reference":source,"snapshots":{"keys":kv,"values":kv,
        "hidden":{"shape":[1,1,1024],"dtype":"<f2"},
        "recurrent":{"shape":[1,16,128,128],"dtype":"<f4"}}}),
    )?;
    for (name, bytes) in [
      ("hidden", 2048),
      ("recurrent", 1 << 20),
      ("keys", 3072),
      ("values", 3072),
    ] {
      fs::File::create(dir.join(format!("expected.{name}.bin")))?.set_len(bytes)?;
    }
    refresh(&target.bundle, doc)?;
    target.checked_package()?;
    let deploy = Deploy {
      target: target.clone(),
      verify_only: false,
      reuse_from: vec![],
    };
    let run = Run {
      target: target.clone(),
      output: scratch.path().join("out"),
      timeout: 300,
      prepare_timeout: 240,
      diagnostic_baseline: None,
    };
    // A regular file as workspace also prevents any accidental gate acquisition.
    let blocked = target.bundle.join("bundle.json");
    for (file, key) in [(&request, "tokens"), (&reference, "prompt_tokens")] {
      let original = read(file)?;
      let mut wrong = original.clone();
      wrong[key] = json!([1, 7, 8]);
      save(file, &wrong)?;
      Package::local(&target.bundle)?;
      let expected = target
        .checked_package()
        .err()
        .ok_or("input change accepted")?
        .to_string();
      assert_eq!(deploy.run(&blocked).unwrap_err().to_string(), expected);
      assert_eq!(run.run(&blocked).unwrap_err().to_string(), expected);
      save(file, &original)?;
    }
    Ok(())
  }

  #[test]
  fn soc_preparation_and_execution_deadlines_are_fixed_before_launch() -> Result<()> {
    use clap::Parser;
    #[derive(Parser)]
    struct Command {
      #[command(flatten)]
      run: Run,
    }
    let parse = |extra: &[&str]| {
      Command::try_parse_from(
        ["run", "bundle", "--output", "out"]
          .into_iter()
          .chain(extra.iter().copied()),
      )
    };
    let defaults = parse(&[])?.run;
    assert_eq!((defaults.prepare_timeout, defaults.timeout), (240, 300));
    assert_eq!(parse(&["--timeout", "600"])?.run.timeout, 600);
    assert!(parse(&["--timeout", "601"]).is_err());
    assert!(parse(&["--prepare-timeout", "241"]).is_err());
    Ok(())
  }

  fn session() -> Session {
    Session {
      host: "np101".into(),
      remote_bundle: "bundles/check".into(),
      remote_output: "runs/check".into(),
      bundle_id: "valid".into(),
      preparation_timeout: 1,
      inference_timeout: 1,
      diagnostic: None,
    }
  }

  fn response(code: i32, body: Value) -> Result<transport::Response> {
    Ok(transport::Response {
      code: Some(code),
      body: serde_json::to_vec(&body)?,
      errors: vec![],
      upload_error: None,
    })
  }

  #[test]
  fn dropped_ssh_acknowledgement_never_resubmits_work() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut actions = Vec::new();
    let mut pauses = 0;
    submit_and_watch(
      json!({}),
      &session(),
      dir.path(),
      |op, packet, _| {
        actions.push(op.to_string());
        assert!(packet["pid"].is_null());
        match actions.len() {
          1 | 2 => response(255, Value::Null),
          3 => response(0, json!({"output":"runs/check","status":"pending"})),
          4 => response(0, json!({"output":"runs/check","status":"ready"})),
          _ => panic!("unexpected retry"),
        }
      },
      || pauses += 1,
    )?;
    assert_eq!(actions, ["submit", "status", "status", "status"]);
    assert_eq!(pauses, 2);
    for path in ["launch-transport-error.json", "transport-error.json"] {
      read(&dir.path().join(path))?;
    }
    Ok(())
  }

  #[test]
  fn submission_rejection_unrelated_reply_or_worker_exit_retains_evidence() -> Result<()> {
    for (code, output, status) in [
      (78, "runs/check", "ready"),
      (0, "runs/other", "ready"),
      (0, "runs/check", "exited"),
    ] {
      let dir = tempfile::tempdir()?;
      let mut n = 0;
      let result = submit_and_watch(
        json!({}),
        &session(),
        dir.path(),
        |op, packet, _| {
          n += 1;
          if op == "submit" {
            return response(
              code,
              json!({"output":"runs/check","remote_pid":123,"bundle_id":"valid"}),
            );
          }
          assert_eq!(op, "status");
          assert_eq!(packet["pid"], 123);
          response(0, json!({"output":output,"status":status}))
        },
        || panic!("unexpected retry"),
      );
      assert!(result.is_err());
      assert_eq!(n, if code == 0 { 2 } else { 1 });
      assert!(dir.path().join("submit.log").is_file());
      assert_eq!(
        dir.path().join("supervisor-exited.json").is_file(),
        status == "exited"
      );
    }
    Ok(())
  }
}
