//! A command may select an existing launch, never supply its arguments.
use super::experiment;
use crate::common::Report;
use serde_json::{json, Value};
use specferry_inference::Result;
use std::{
  fs::{File, OpenOptions},
  io::{ErrorKind, Seek},
  os::unix::fs::OpenOptionsExt,
  path::Path,
};

// Keep the lifetime lock separate from the short request/dispatch critical section.
use crate::common::storage::exclusive as lock;

fn state(root: &Path, writable: bool) -> Result<File> {
  let file = OpenOptions::new()
    .read(true)
    .write(writable)
    .custom_flags(libc::O_NOFOLLOW)
    .open(root.join("control/pending.json"))?;
  lock(&file, 0)?;
  Ok(file)
}

pub(crate) fn next_job(root: &Path) -> Result<Option<String>> {
  if !root.join("control/pending.json").try_exists()? {
    return Ok(None);
  }
  let data: Value = serde_json::from_reader(state(root, false)?)?;
  let next = data["next"]
    .as_str()
    .or_else(|| data["pending"][0].as_str());
  Ok(next.map(str::to_owned))
}

fn write(mut file: File, data: Value) -> Result<()> {
  file.rewind()?;
  file.set_len(0)?;
  serde_json::to_writer(file, &data)?;
  Ok(())
}

pub(super) struct Dispatch<'a> {
  live: File,
  root: &'a Path,
  pending: Vec<(usize, &'a str, &'a str)>,
}

impl Drop for Dispatch<'_> {
  fn drop(&mut self) {
    use std::os::fd::AsRawFd;
    // A child between fork and exec can keep a copy of the descriptor alive.
    // Release the controller lock immediately even if that child has not exec'd yet.
    unsafe { libc::flock(self.live.as_raw_fd(), libc::LOCK_UN) };
  }
}

impl<'a> Dispatch<'a> {
  pub fn open(root: &'a Path, jobs: impl Iterator<Item = (&'a str, &'a str)>) -> Result<Self> {
    let live = File::create_new(root.join("control/dispatch.lock"))?;
    lock(&live, libc::LOCK_NB)?;
    let pending = jobs
      .enumerate()
      .map(|(i, (name, kind))| (i, name, kind))
      .collect();
    let dispatch = Self {
      live,
      root,
      pending,
    };
    let file = File::create_new(root.join("control/pending.json"))?;
    lock(&file, 0)?;
    write(file, dispatch.snapshot())?;
    Ok(dispatch)
  }

  fn eligible(&self) -> Vec<&str> {
    let Some(&(_, name, kind)) = self.pending.first() else {
      return Vec::new();
    };
    match kind {
      "independent" | "grouped" => self
        .pending
        .iter()
        .take_while(|j| j.2 == kind)
        .map(|j| j.1)
        .collect(),
      "seed" => vec![name],
      // The first outstanding arm of each profile can run next.
      _ => {
        let mut seen = std::collections::HashSet::new();
        self
          .pending
          .iter()
          .filter(|j| seen.insert(j.2))
          .map(|j| j.1)
          .collect()
      }
    }
  }

  fn snapshot(&self) -> Value {
    let pending: Vec<_> = self.pending.iter().map(|j| j.1).collect();
    json!({"pending":pending,"eligible":self.eligible(),"next":null})
  }

  pub fn claim(&mut self) -> Result<usize> {
    let mut file = state(self.root, true)?;
    let data: Value = serde_json::from_reader(&mut file)?;
    let index = match data["next"].as_str() {
      None => 0,
      Some(name) if self.eligible().contains(&name) => self
        .pending
        .iter()
        .position(|j| j.1 == name)
        .ok_or("Unknown job")?,
      Some(_) => return Err("Pending job has unfinished prerequisites".into()),
    };
    let (original, ..) = self.pending.remove(index);
    write(file, self.snapshot())?;
    Ok(original)
  }
}

pub(crate) fn edit(root: &Path, next: Option<&str>) -> Result<Report> {
  let mut file = state(root, true)?;
  let live = File::open(root.join("control/dispatch.lock"))?;
  match lock(&live, libc::LOCK_NB) {
    Err(e) if e.kind() == ErrorKind::WouldBlock => {}
    Err(e) => return Err(e.into()),
    Ok(()) => return Err("Queue controller is no longer running".into()),
  }
  for marker in [
    "control/halt",
    "control/pause",
    "control/trim",
    "evidence/drained",
  ] {
    if root.join(marker).try_exists()? {
      return Err(format!("Queue cannot be edited: {marker} exists").into());
    }
  }
  let mut data: Value = serde_json::from_reader(&mut file)?;
  let mut report = Report::new(&[]);
  if let Some(name) = next {
    if !data["eligible"]
      .as_array()
      .is_some_and(|items| items.iter().any(|item| item == name))
    {
      return Err(format!("Cannot promote {name}. Eligible jobs: {}", data["eligible"]).into());
    }
    data["next"] = json!(name);
    write(file, data)?;
    report.summary = json!({"requested_next":name});
  } else {
    experiment::request_trim(root, &data)?;
    report.summary = json!({"requested_after":"gemma-rk","skip":["qwen-control","qwen-rk"]});
  }
  Ok(report)
}

#[test]
fn only_pending_peers_can_move() -> Result<()> {
  let root = std::env::temp_dir().join(format!("sf-order-{}", std::process::id()));
  std::fs::create_dir(&root)?;
  std::fs::create_dir(root.join("control"))?;
  let jobs = [
    ("seed", "seed"),
    ("first", "independent"),
    ("last", "independent"),
    ("repeat", "grouped"),
  ];
  let mut dispatch = Dispatch::open(&root, jobs.into_iter())?;
  assert!(edit(&root, Some("last")).is_err());
  assert_eq!(dispatch.claim()?, 0);
  assert!(edit(&root, Some("seed")).is_err());
  assert!(edit(&root, Some("repeat")).is_err());
  edit(&root, Some("last"))?;
  assert_eq!(next_job(&root)?.as_deref(), Some("last"));
  assert_eq!(dispatch.claim()?, 2);
  assert_eq!(dispatch.claim()?, 1);
  let inherited = dispatch.live.try_clone()?;
  drop(dispatch);
  assert!(edit(&root, Some("repeat")).is_err());
  drop(inherited);
  std::fs::remove_dir_all(root)?;
  Ok(())
}
