//! Optional thread-local observation of public SDK calls. Recording never reads device tensors.
use crate::Result;
use std::{
  cell::RefCell,
  collections::BTreeMap,
  fs::File,
  io::{BufWriter, Write},
  marker::PhantomData,
  path::{Path, PathBuf},
  rc::Rc,
  time::{Instant, SystemTime, UNIX_EPOCH},
};

type Local = PhantomData<Rc<()>>;
#[derive(Default)]
struct Stats {
  count: usize,
  failures: usize,
  nested: usize,
  total: f64,
  min: f64,
  max: f64,
}

struct Trace {
  directory: PathBuf,
  calls: Option<BufWriter<File>>,
  labels: [String; 3],
  rows: BTreeMap<([String; 3], String), Stats>,
  depth: usize,
  dirty: bool,
  failure: Option<String>,
}

thread_local! {
  static ACTIVE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

pub struct SdkTimings {
  active: bool,
  _local: Local,
}

impl SdkTimings {
  pub fn open(dir: &Path) -> Result<Self> {
    let mode = std::env::var_os("SPECFERRY_SDK_TIMING").unwrap_or_else(|| "off".into());
    Self::start(dir, mode.to_str().ok_or("Invalid SDK timing mode")?)
  }

  fn start(dir: &Path, mode: &str) -> Result<Self> {
    let active = mode != "off";
    if active {
      ACTIVE.with_borrow_mut(|slot| -> Result<()> {
        if slot.is_some() {
          return Err("SDK timing requires one session per thread".into());
        }
        let calls = match mode {
          "calls" => {
            let mut file = BufWriter::new(File::create(dir.join("sdk-calls.tsv"))?);
            writeln!(
              file,
              "event\tapi\tseconds\tunix_seconds\trequest\tphase\trole\toutcome"
            )?;
            Some(file)
          }
          "summary" => None,
          _ => return Err("SDK timing must be off, calls or summary".into()),
        };
        *slot = Some(Trace {
          directory: dir.into(),
          calls,
          labels: Default::default(),
          rows: BTreeMap::new(),
          depth: 0,
          dirty: true,
          failure: None,
        });
        Ok(())
      })?;
    }
    Ok(Self {
      active,
      _local: PhantomData,
    })
  }

  pub fn enabled() -> bool {
    ACTIVE.with_borrow(Option::is_some)
  }

  pub fn flush(&self) -> Result<()> {
    if !self.active {
      return Ok(());
    }
    ACTIVE.with_borrow_mut(|slot| {
      let t = slot.as_mut().ok_or("Missing SDK timing session")?;
      if t.depth != 0 {
        return Err("Cannot flush during an SDK call".into());
      }
      if let Some(message) = &t.failure {
        return Err(message.clone().into());
      }
      if let Some(file) = &mut t.calls {
        file.flush()?;
      } else if t.dirty {
        let mut file = BufWriter::new(File::create(t.directory.join("sdk-summary.tsv"))?);
        writeln!(
          file,
          "request\tphase\trole\tapi\tcount\ttotal_seconds\tmin_seconds\tmax_seconds\
          \tcompleted\texceptions\tnested_count"
        )?;
        for (([request, phase, role], api), s) in &t.rows {
          writeln!(
            file,
            "{request}\t{phase}\t{role}\t{api}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            s.count,
            s.total,
            s.min,
            s.max,
            s.count - s.failures,
            s.failures,
            s.nested
          )?;
        }
        file.flush()?;
        t.dirty = false;
      }
      Ok(())
    })
  }
}

impl Drop for SdkTimings {
  fn drop(&mut self) {
    if self.active {
      let _ = self.flush();
      ACTIVE.set(None);
    }
  }
}

#[must_use]
pub struct SdkScope(Option<(usize, String)>, Local);

impl SdkScope {
  pub fn new(field: &str, value: &str) -> Self {
    let old = ACTIVE.with_borrow_mut(|slot| {
      let trace = slot.as_mut()?;
      if value.is_empty() {
        return None;
      }
      let index = ["request", "phase", "role"]
        .iter()
        .position(|&name| name == field)?;
      let value = value.replace(['\r', '\n', '\t'], " ");
      Some((index, std::mem::replace(&mut trace.labels[index], value)))
    });
    Self(old, PhantomData)
  }
}

impl Drop for SdkScope {
  fn drop(&mut self) {
    if let Some((index, value)) = self.0.take() {
      ACTIVE.with_borrow_mut(|slot| {
        if let Some(t) = slot {
          t.labels[index] = value;
        }
      });
    }
  }
}

fn record(t: &mut Trace, api: &str, result: Option<(f64, bool)>) -> Result<()> {
  if let Some(file) = &mut t.calls {
    let time = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64();
    let [request, phase, role] = &t.labels;
    let (event, seconds, outcome) = match result {
      Some((value, ok)) => (
        "end",
        value.to_string(),
        if ok { "returned" } else { "exception" },
      ),
      None => ("begin", String::new(), ""),
    };
    writeln!(
      file,
      "{event}\t{api}\t{seconds}\t{time:.6}\t{request}\t{phase}\t{role}\t{outcome}"
    )?;
    file.flush()?;
  } else if let Some((seconds, ok)) = result {
    let s = t
      .rows
      .entry((t.labels.clone(), api.to_owned()))
      .or_default();
    if s.count == 0 || seconds < s.min {
      s.min = seconds;
    }
    s.max = s.max.max(seconds);
    s.count += 1;
    s.total += seconds;
    s.failures += usize::from(!ok);
    s.nested += usize::from(t.depth != 0);
    t.dirty = true;
  }
  Ok(())
}

// Tracing is secondary to acquiring and releasing SDK resources. An I/O failure
// must neither skip the operation nor hide a successfully acquired handle.
impl Trace {
  fn observe(&mut self, api: &str, result: Option<(f64, bool)>) {
    if self.failure.is_none() {
      if api.contains(['\t', '\r', '\n']) {
        self.failure = Some("Invalid SDK timing label".into());
      } else if let Err(error) = record(self, api, result) {
        self.failure = Some(error.to_string());
      }
    }
  }
}

pub fn sdk_call<T>(api: &str, action: impl FnOnce() -> Result<T>) -> Result<T> {
  if !SdkTimings::enabled() {
    return action();
  }
  ACTIVE.with_borrow_mut(|slot| {
    if let Some(t) = slot {
      t.observe(api, None);
      t.depth += 1;
    }
  });
  let start = Instant::now();
  // Do not borrow the trace across callbacks, as the SDK may reenter.
  let result = action();
  let secs = start.elapsed().as_secs_f64();
  ACTIVE.with_borrow_mut(|slot| {
    if let Some(t) = slot {
      t.depth = t.depth.saturating_sub(1);
      t.observe(api, Some((secs, result.is_ok())));
    }
  });
  result
}

#[test]
fn tracing_error_does_not_skip_release_or_lose_a_handle() -> Result<()> {
  let dir = tempfile::tempdir()?;
  let trace = SdkTimings::start(dir.path(), "calls")?;
  let handle = sdk_call("bad\tlabel", || Ok(13))?;
  let mut released = false;
  sdk_call("release", || {
    released = handle == 13;
    Ok(())
  })?;
  assert!(released);
  assert!(trace.flush().is_err());
  Ok(())
}

#[test]
fn sdk_reports_nested_calls_and_restores_outer_scope() -> Result<()> {
  let dir = tempfile::tempdir()?;
  for mode in ["summary", "calls"] {
    let trace = SdkTimings::start(dir.path(), mode)?;
    assert!(SdkTimings::start(dir.path(), mode).is_err());
    let _phase = SdkScope::new("phase", "prefill");
    sdk_call("outer", || {
      let _inner = SdkScope::new("phase", "decode");
      assert!(trace.flush().is_err());
      assert!(sdk_call::<()>("inner", || Err("failure".into())).is_err());
      Ok(())
    })?;
    trace.flush()?;
  }
  let summary = std::fs::read_to_string(dir.path().join("sdk-summary.tsv"))?;
  let row = |name: &str| summary.lines().find(|s| s.contains(name)).unwrap();
  assert!(row("inner").ends_with("\t0\t1\t1"));
  assert!(row("outer").ends_with("\t1\t0\t0"));
  assert!(row("outer").contains("prefill"));
  let calls = std::fs::read_to_string(dir.path().join("sdk-calls.tsv"))?;
  assert_eq!(calls.lines().count(), 5);
  assert!(calls.contains("decode\t\texception"));
  assert!(!SdkTimings::enabled());
  Ok(())
}
