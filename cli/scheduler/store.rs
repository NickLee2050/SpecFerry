//! One immutable event per revision. The snapshot is a replaceable read cache.
use super::State;
use crate::common::storage::{atomic, lock};
use crate::common::{output_dir, repository, Query};
use crate::workflow::error;
use std::{
  fs,
  path::{Path, PathBuf},
};

pub const DIR: &str = ".cache/specferry/scheduler";

fn event(base: &Path, revision: u64) -> PathBuf {
  base.join(format!("events/{revision:020}.jsonl"))
}
pub(super) fn updated(root: &Path, previous: u64) -> Query<bool> {
  event(&root.join(DIR), previous + 1)
    .try_exists()
    .map_err(error)
}

fn load(path: &Path) -> Query<State> {
  // Queue snapshots embed the submitted compiler scripts. Parsing an
  // unbuffered File performs a system call per byte on the board.
  let bytes = fs::read(path).map_err(error)?;
  let state: State = serde_json::from_slice(&bytes).map_err(error)?;
  if state.schema != 1 {
    return Err("Unsupported scheduler schema".into());
  }
  Ok(state)
}

pub(super) fn read(root: &Path) -> Query<State> {
  let dir = root.join(DIR);
  let snapshot = dir.join("state.json");
  let mut state = if snapshot.try_exists().map_err(error)? {
    load(&snapshot)?
  } else {
    State::empty()
  };
  loop {
    let next = event(&dir, state.version + 1);
    if !next.try_exists().map_err(error)? {
      break;
    }
    let replay = load(&next)?;
    if replay.version != state.version + 1 {
      return Err("Inconsistent scheduler revision".into());
    }
    // Entries never disappear. Later revisions carry only changed records.
    state.queues.extend(replay.queues);
    state.jobs.extend(replay.jobs);
    state.requests.extend(replay.requests);
    state.version = replay.version;
    state.event = replay.event;
    state.stop = replay.stop;
  }
  Ok(state)
}

pub(super) fn edit<T>(
  root: &Path,
  reason: &str,
  update: impl FnOnce(&mut State) -> Query<T>,
) -> Query<T> {
  if !repository(root) {
    return Err("Select a SpecFerry checkout".into());
  }
  output_dir(root, &Path::new(DIR).join("events")).map_err(error)?;
  let dir = root.join(DIR);
  let _guard = lock(&dir.join("writer.lock"), true).map_err(error)?;
  let mut state = read(root)?;
  let before = state.clone();
  let value = update(&mut state)?;
  if state != before {
    state.version += 1;
    state.event = reason.into();
    let snapshot = serde_json::to_vec(&state).map_err(error)?;
    state.queues.retain(|k, v| before.queues.get(k) != Some(v));
    state.jobs.retain(|k, v| before.jobs.get(k) != Some(v));
    state
      .requests
      .retain(|k, v| before.requests.get(k) != Some(v));
    let mut delta = serde_json::to_vec(&state).map_err(error)?;
    delta.push(b'\n');
    atomic(&event(&dir, state.version), &delta).map_err(error)?;
    atomic(&dir.join("state.json"), &snapshot).map_err(error)?;
  }
  Ok(value)
}
