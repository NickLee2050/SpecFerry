//! Board-side deployment, detached submission and recoverable result collection.
//! Never run a command supplied by the package or by the remote caller.
use super::{
  health, lock, optional,
  package::{reuse, Manifest, Package},
  policy::{self, Session},
  read, save,
  wire::{self, Files},
  MARKER, STATE, SUPERVISOR,
};
use serde_json::{json, Value};
use specferry_inference::Result;
use std::{
  ffi::OsString,
  fs::{self, File, OpenOptions},
  io::{self, Read, Write},
  os::fd::{AsRawFd, FromRawFd},
  os::unix::{
    fs::{MetadataExt, OpenOptionsExt},
    process::CommandExt,
  },
  path::Path,
  process::{Command, Stdio},
};

fn direct(dir: &Path) -> Result<()> {
  if dir.canonicalize()?.as_os_str() != dir.as_os_str() || !dir.is_dir() {
    return Err("board operation requires a direct directory".into());
  }
  Ok(())
}

fn executable(root: &Path) -> Result<()> {
  direct(root)?;
  let path = std::env::current_exe()?;
  if path != root.join(SUPERVISOR) || path.canonicalize()? != path {
    return Err("board supervisor path differs from requested deployment".into());
  }
  Ok(())
}

fn idle(verification: bool) -> Result<()> {
  let previous = optional(&Path::new(STATE).join(MARKER))?;
  if !verification && !previous.is_null() {
    return Err("board recovery required".into());
  }
  health::storage()?;
  if !health::owners()?.is_empty() || !health::occurrences(&health::kernel()?).is_empty() {
    return Err("device busy, kernel fault or storage error".into());
  }
  Ok(())
}

fn stage(root: &Path, packet: &Value, manifest: &Manifest) -> Result<Value> {
  idle(false)?;
  manifest.check_sdk(false)?;
  let parent = root.parent().ok_or("invalid deployment directory")?;
  fs::create_dir_all(parent)?;
  direct(parent)?;
  let binary = File::open("/proc/self/exe")?;
  let expected = manifest.files[SUPERVISOR].bytes;
  if binary.metadata()?.len() != expected
    || wire::available(parent)? < expected.saturating_add(64 << 20)
  {
    return Err("insufficient staging space or supervisor size differs".into());
  }
  fs::create_dir(root)?;
  fs::create_dir(root.join("bin"))?;
  fs::create_dir(root.join("runtime"))?;
  let mut target = OpenOptions::new()
    .write(true)
    .create_new(true)
    .mode(0o700)
    .open(root.join(SUPERVISOR))?;
  if io::copy(&mut binary.take(expected), &mut target)? != expected {
    return Err("incomplete supervisor transfer".into());
  }
  target.sync_all()?;
  let doc = &packet["manifest"];
  save(&root.join("bundle.json"), doc)?;
  let sources: Vec<String> = serde_json::from_value(packet["sources"].clone())?;
  let shared = reuse(root, doc, &sources)?;
  let files = upload_files(manifest, &shared)?;
  let required: u64 = files.values().sum();
  if wire::available(root)? < required.saturating_add(64 << 20) {
    return Err("insufficient deployment space".into());
  }
  save(&root.join(".transfer.json"), &json!(files))?;
  Ok(json!({"bundle_id":manifest.bundle_id,"shared":shared}))
}

pub fn upload_files(manifest: &Manifest, shared: &[String]) -> Result<Files> {
  let mut files: Files = manifest
    .files
    .iter()
    .map(|(k, e)| (k.clone(), e.bytes))
    .collect();
  files.remove(SUPERVISOR);
  for name in shared {
    if !(name.starts_with("weights/") || name.starts_with("model/")) || files.remove(name).is_none()
    {
      return Err("unknown or repeated shared payload".into());
    }
  }
  Ok(files)
}

fn verify(root: &Path, doc: &Value) -> Result<Value> {
  let package = Package::deployed(root, doc, true)?;
  idle(true)?;
  Ok(
    json!({"verified":true,"bundle_id":package.manifest.bundle_id,
    "files":package.manifest.files.len(),"pack_id":package.manifest.pack_id}),
  )
}

fn submit(session: &Session, packet: &Value, guard: &File) -> Result<Value> {
  let root = &session.remote_bundle;
  let out = &session.remote_output;
  let _package = Package::deployed(root, &packet["manifest"], false)?;
  let old = optional(&Path::new(STATE).join(MARKER))?;
  policy::check_prior(session, &old, &super::boot_id()?)?;
  health::storage()?;
  if health::occurrences(&health::kernel()?) != session.acknowledged()
    || !health::owners()?.is_empty()
  {
    return Err("board not idle or unresolved kernel fault".into());
  }
  let parent = out.parent().ok_or("missing run root")?;
  fs::create_dir_all(parent)?;
  direct(parent)?;
  fs::create_dir(out)?;
  let launch = out.join("launch.json");
  save(&launch, packet)?;
  let log = File::create_new(out.with_extension("supervisor.log"))?;
  let mut command = Command::new(root.join(SUPERVISOR));
  let fd = guard.as_raw_fd();
  command
    .args(["np101", "worker"])
    .arg(out)
    .arg(fd.to_string())
    .stdin(Stdio::null())
    .stdout(log.try_clone()?)
    .stderr(log)
    .env_clear()
    .env("PATH", "/usr/sbin:/usr/bin:/sbin:/bin");
  // Detach from SSH and keep the exact lock across exec. Dropping and
  // reacquiring it would permit another submission before the worker starts.
  unsafe {
    command.pre_exec(move || {
      if libc::setsid() < 0 || libc::fcntl(fd, libc::F_SETFD, 0) < 0 {
        return Err(io::Error::last_os_error());
      }
      Ok(())
    });
  }
  let child = command.spawn()?;
  Ok(json!({"remote_pid":child.id(),"output":out,"bundle_id":session.bundle_id}))
}

fn inherited_lock(fd: i32, path: &Path) -> Result<File> {
  if fd < 3 {
    return Err("missing inherited board lock".into());
  }
  let owned = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3) };
  if owned < 0 {
    return Err(io::Error::last_os_error().into());
  }
  // F_DUPFD_CLOEXEC creates a new owned descriptor for the same open file.
  let guard = unsafe { File::from_raw_fd(owned) };
  let held = guard.metadata()?;
  let expected = path.symlink_metadata()?;
  if !expected.is_file() || held.dev() != expected.dev() || held.ino() != expected.ino() {
    return Err("incorrect inherited board lock".into());
  }
  if unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } < 0
    || unsafe { libc::flock(owned, libc::LOCK_EX | libc::LOCK_NB) } != 0
  {
    return Err(io::Error::last_os_error().into());
  }
  Ok(guard)
}

fn worker(out: &Path, fd: i32) -> Result<Value> {
  let _guard = inherited_lock(fd, &Path::new(STATE).join(".run.lock"))?;
  direct(out)?;
  let packet = read(&out.join("launch.json"))?;
  let session: Session = serde_json::from_value(packet["session"].clone())?;
  session.validate(&Manifest::parse(&packet["manifest"])?)?;
  if session.remote_output != out {
    return Err("launch session changed".into());
  }
  executable(&session.remote_bundle)?;
  let mut started = File::create_new(out.join("worker.pid"))?;
  writeln!(started, "{}", std::process::id())?;
  started.sync_all()?;
  policy::run(&session, &packet["manifest"])
}

fn status(session: &Session, pid: Option<u32>) -> Result<Value> {
  let out = &session.remote_output;
  // SSH may have closed before acknowledgement. The worker publishes its
  // own identity before doing any device work, regardless of the connection.
  let pid = match fs::read_to_string(out.join("worker.pid")) {
    Ok(id) if id.ends_with('\n') => {
      let actual = id.trim().parse::<u32>()?;
      if actual == 0 || pid.is_some_and(|expected| actual != expected) {
        return Err("unexpected NP101 worker identity".into());
      }
      Some(actual)
    }
    Ok(_) => pid,
    Err(e) if e.kind() == io::ErrorKind::NotFound => pid,
    Err(e) => return Err(e.into()),
  };
  let active = if let Some(pid) = pid {
    match fs::read(format!("/proc/{pid}/cmdline")) {
      Ok(args) => args
        .split(|c| *c == 0)
        .any(|s| s == out.as_os_str().as_encoded_bytes()),
      Err(e) if e.kind() == io::ErrorKind::NotFound || e.raw_os_error() == Some(libc::ESRCH) => {
        false
      }
      Err(e) => return Err(e.into()),
    }
  } else {
    true
  };
  let state = if !active && out.join("result.json").is_file() {
    "ready"
  } else if active {
    "pending"
  } else {
    "exited"
  };
  Ok(json!({"status":state,"output":out}))
}

fn collect(out: &Path) -> Result<()> {
  fn inventory(root: &Path, dir: &Path, files: &mut Files) -> Result<()> {
    for entry in fs::read_dir(dir)? {
      let entry = entry?;
      let path = entry.path();
      let kind = entry.file_type()?;
      if kind.is_dir() {
        inventory(root, &path, files)?;
      } else if kind.is_file() {
        let relative = path
          .strip_prefix(root)?
          .to_str()
          .ok_or("invalid evidence path")?;
        files.insert(relative.to_owned(), entry.metadata()?.len());
      } else {
        return Err("special files are forbidden in evidence".into());
      }
    }
    Ok(())
  }
  direct(out)?;
  read(&out.join("result.json"))?;
  let mut names = Files::new();
  inventory(out, out, &mut names)?;
  let mut writer = io::stdout().lock();
  wire::send(&mut writer, &json!(names))?;
  wire::write_files(out, &names, &mut writer)
}

fn dispatch(args: &[OsString]) -> Result<Option<Value>> {
  if !cfg!(target_arch = "riscv64") {
    return Err("NP101 SoC policy requires the board target".into());
  }
  if let [action, out, fd] = args {
    if action == "worker" {
      let fd = fd.to_str().ok_or("invalid lock descriptor")?.parse()?;
      return worker(Path::new(out), fd).map(Some);
    }
  }
  let [action] = args else {
    return Err("invalid NP101 board operation".into());
  };
  let action = action.to_str().ok_or("invalid board operation")?;
  let mut input = io::stdin().lock();
  let packet = wire::receive(&mut input)?;
  if action == "watchdog" {
    return super::watchdog::dispatch(&packet).map(Some);
  }
  let doc = &packet["manifest"];
  let manifest = Manifest::parse(doc)?;
  let state = Path::new(STATE);
  if action == "stage" {
    idle(false)?;
    fs::create_dir_all(state)?;
  }
  direct(state)?;
  let root = Path::new(
    packet["remote_bundle"]
      .as_str()
      .ok_or("missing deployment")?,
  );
  policy::deployment(root)?;
  if action != "stage" {
    executable(root)?;
  }
  if action == "status" {
    let session: Session = serde_json::from_value(packet["session"].clone())?;
    session.validate(&manifest)?;
    let pid = serde_json::from_value(packet["pid"].clone())?;
    return status(&session, pid).map(Some);
  }
  let guard = lock(&state.join(".run.lock"))?;
  let result = match action {
    "stage" => stage(root, &packet, &manifest)?,
    "upload" => {
      let mut cursor = health::cursor()?;
      let mut buffer = vec![0; 262144];
      idle(false)?;
      let transfer = root.join(".transfer.json");
      if read(&root.join("bundle.json"))? != *doc
        || root.join(".deployment-verified.json").try_exists()?
      {
        return Err("deployment cannot receive more files".into());
      }
      let files: Files = serde_json::from_value(read(&transfer)?)?;
      if packet["files"] != json!(files)
        || !files
          .iter()
          .all(|(name, size)| manifest.files.get(name).is_some_and(|e| e.bytes == *size))
      {
        return Err("requested upload differs from staging inventory".into());
      }
      wire::read_checked_files(
        root,
        &files,
        &mut input,
        |name| manifest.files[name].executable,
        || {
          let clear = health::drain(&mut cursor, &mut buffer, 64, |event| {
            if health::fault(event) {
              return Err(format!("kernel fault during transfer: {event}").into());
            }
            Ok(())
          })?;
          if !clear {
            return Err("kernel stream backlog during transfer".into());
          }
          Ok(())
        },
      )?;
      idle(false)?;
      fs::remove_file(transfer)?;
      verify(root, doc)?
    }
    "verify" => {
      idle(true)?;
      verify(root, doc)?
    }
    "submit" | "collect" | "accept" => {
      let session: Session = serde_json::from_value(packet["session"].clone())?;
      session.validate(&manifest)?;
      if session.remote_bundle != root {
        return Err("selected deployment differs".into());
      }
      if action == "submit" {
        return submit(&session, &packet, &guard).map(Some);
      }
      let out = &session.remote_output;
      direct(out)?;
      let launch = read(&out.join("launch.json"))?;
      if launch["session"] != packet["session"] || launch["manifest"] != *doc {
        return Err("recorded launch differs".into());
      }
      if action == "collect" {
        collect(out)?;
        return Ok(None);
      }
      policy::accept(&session, &packet["result"])?
    }
    _ => return Err("unknown NP101 operation".into()),
  };
  Ok(Some(result))
}

pub fn execute(args: &[OsString]) -> Result<()> {
  if let Some(record) = dispatch(args)? {
    let mut output = io::stdout().lock();
    writeln!(output, "{record}")?;
  }
  Ok(())
}

#[test]
fn detached_worker_keeps_exclusive_lock_across_parent_exit() -> Result<()> {
  let folder = tempfile::tempdir()?;
  let path = folder.path().join(".run.lock");
  let parent = lock(&path)?;
  let other = lock(&folder.path().join("different.lock"))?;
  assert!(inherited_lock(other.as_raw_fd(), &path).is_err());
  assert!(inherited_lock(1, &path).is_err());
  let child = inherited_lock(parent.as_raw_fd(), &path)?;
  drop(parent);
  assert!(lock(&path).is_err());
  drop(child);
  lock(&path)?;
  Ok(())
}
