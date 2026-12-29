//! A comparison owns the workers and immutable references for one invocation.
//! Only the coordinator orders reports. Workers never touch device or queue state.
use super::{kernel::Decoder, Buffers, Dtype, Kernel, Report, Result, Validate, BLOCK};
use crate::common::Query;
use std::{
  collections::{HashMap, HashSet},
  fs::{self, File, Metadata},
  io::Read,
  mem::size_of,
  os::unix::fs::MetadataExt,
  path::{Path, PathBuf},
  sync::{mpsc, Arc, Mutex, OnceLock},
  thread::{self, JoinHandle},
};

pub(super) const WINDOW: usize = 256;
const MIB: usize = 1024 * 1024;

// Budget two file descriptors, two streaming buffers and a stack per worker.
// Leave space for unrelated descriptors and the caller's output report.
fn budgets(requested: usize) -> (usize, usize) {
  let available = fs::read_to_string("/proc/meminfo").ok().and_then(|text| {
    let field = text.lines().find_map(|s| s.strip_prefix("MemAvailable:"))?;
    field.split_whitespace().next()?.parse::<usize>().ok()
  });
  let budget = available.unwrap_or(0).saturating_mul(1024) / 16;
  let memory_per_worker = 2 * MIB + 2 * BLOCK;
  let mut limit = libc::rlimit {
    rlim_cur: 0,
    rlim_max: 0,
  };
  // SAFETY: getrlimit writes to a live, correctly aligned rlimit.
  let descriptors = if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } == 0 {
    let open = fs::read_dir("/proc/self/fd").map_or(8, |it| it.count());
    (limit.rlim_cur as usize).saturating_sub(open + 8) / 2
  } else {
    1
  };
  let workers = requested
    .min(thread::available_parallelism().map_or(1, |n| n.get()))
    .min(budget / memory_per_worker)
    .min(descriptors)
    .clamp(1, WINDOW);
  let cache = budget
    .saturating_sub(workers * memory_per_worker)
    .min(256 * MIB);
  (workers, cache)
}

// Store a reference only for repeated paths, and only within the invocation budget.
// A cached prefix is the running norm from element zero, never a partial reduction.
pub(super) struct Reference {
  size: usize,
  data: OnceLock<Query<(Metadata, Vec<u8>)>>,
  norms: Vec<OnceLock<f64>>,
}

fn unchanged(a: &Metadata, b: &Metadata) -> bool {
  a.dev() == b.dev()
    && a.ino() == b.ino()
    && a.len() == b.len()
    && a.mtime() == b.mtime()
    && a.mtime_nsec() == b.mtime_nsec()
    && a.ctime() == b.ctime()
    && a.ctime_nsec() == b.ctime_nsec()
}

impl Reference {
  pub(super) fn read(&self, file: &mut File, metadata: Metadata) -> Result<&[u8]> {
    if metadata.len() != self.size as u64 {
      return Err("Reference size changed during comparison".into());
    }
    let data = self.data.get_or_init(|| {
      let mut bytes = vec![0; self.size];
      file.read_exact(&mut bytes).map_err(|e| e.to_string())?;
      Ok((metadata, bytes))
    });
    let (original, bytes) = data.as_ref().map_err(String::as_str)?;
    if !unchanged(original, &file.metadata()?) {
      return Err("Reference changed during comparison".into());
    }
    Ok(bytes)
  }

  pub(super) fn norm(&self, block: usize, compute: impl FnOnce() -> f64) -> f64 {
    *self.norms[block].get_or_init(compute)
  }
}

struct Task {
  index: usize,
  validate: Validate,
  cache: Option<Arc<Reference>>,
}

impl Task {
  fn execute(self, decoder: Decoder, buffers: &mut Buffers) -> Query<Report> {
    self
      .validate
      .run(decoder, buffers, self.cache.as_deref())
      .map_err(|e| e.to_string())
  }
}

struct Work {
  tasks: Arc<Mutex<Vec<Task>>>,
  results: mpsc::Sender<(usize, Query<Report>)>,
}

pub struct Comparator {
  decoder: Decoder,
  limit: usize,
  buffers: Option<Buffers>,
  senders: Vec<mpsc::SyncSender<Work>>,
  workers: Vec<JoinHandle<()>>,
  repeated: HashSet<PathBuf>,
  cache: HashMap<(PathBuf, Dtype), Arc<Reference>>,
  remaining: usize,
}

impl Comparator {
  pub fn new(threads: usize, kernel: Kernel) -> Result<Self> {
    if threads == 0 {
      return Err("Expected a positive thread count".into());
    }
    let (limit, remaining) = budgets(threads);
    Ok(Self {
      decoder: kernel.select()?,
      limit,
      buffers: None,
      senders: Vec::new(),
      workers: Vec::new(),
      repeated: HashSet::new(),
      cache: HashMap::new(),
      remaining,
    })
  }

  pub fn snapshots(
    &mut self,
    expected: &Path,
    actual: &Path,
    atol: f64,
    rtol: f64,
    bitwise: bool,
  ) -> Result<Report> {
    super::snapshots(self, expected, actual, atol, rtol, bitwise)
  }

  pub fn tensor(&mut self, job: &Validate) -> Result<Report> {
    job.run(
      self.decoder,
      self.buffers.get_or_insert_with(Buffers::new),
      None,
    )
  }

  pub(super) fn kernel(&self) -> Kernel {
    self.decoder.kernel()
  }

  pub(super) fn threads(&self) -> usize {
    self.workers.len().max(1)
  }

  pub(super) fn reuse(&mut self, paths: HashSet<PathBuf>) {
    self.repeated = paths;
  }

  fn reference(&mut self, job: &Validate, bytes: u64) -> Option<Arc<Reference>> {
    let path = &job.expected;
    if !self.repeated.contains(path)
      && !path.parent().is_some_and(|dir| self.repeated.contains(dir))
    {
      return None;
    }
    let key = (path.clone(), job.dtype);
    if let Some(reference) = self.cache.get(&key) {
      return Some(reference.clone());
    }
    let size = usize::try_from(bytes).ok()?;
    if size == 0 || size > self.remaining {
      return None;
    }
    let blocks = size.div_ceil(BLOCK);
    let cost =
      size + blocks * size_of::<OnceLock<f64>>() + size_of::<Reference>() + path.as_os_str().len();
    self.remaining = self.remaining.checked_sub(cost)?;
    let reference = Arc::new(Reference {
      size,
      data: OnceLock::new(),
      norms: (0..blocks).map(|_| OnceLock::new()).collect(),
    });
    self.cache.insert(key, reference.clone());
    Some(reference)
  }

  fn grow(&mut self, count: usize) -> Result<()> {
    while self.workers.len() < count {
      let (sender, receiver) = mpsc::sync_channel::<Work>(1);
      let decoder = self.decoder;
      let handle = thread::Builder::new()
        .name("tensor-compare".into())
        .spawn(move || {
          let mut buffers = Buffers::new();
          while let Ok(work) = receiver.recv() {
            loop {
              let task = work.tasks.lock().expect("task queue poisoned").pop();
              let Some(task) = task else { break };
              let index = task.index;
              let result = task.execute(decoder, &mut buffers);
              if work.results.send((index, result)).is_err() {
                return;
              }
            }
          }
        })?;
      self.workers.push(handle);
      self.senders.push(sender);
    }
    Ok(())
  }

  pub(super) fn run(&mut self, jobs: &[Validate]) -> Result<Vec<Query<Report>>> {
    let mut results = Vec::with_capacity(jobs.len());
    for chunk in jobs.chunks(WINDOW) {
      let count = self.limit.min(chunk.len());
      if count == 1 {
        for job in chunk {
          let cache = if self.repeated.is_empty() {
            None
          } else {
            self.reference(job, job.expected.metadata().map_or(0, |m| m.len()))
          };
          let scratch = self.buffers.get_or_insert_with(Buffers::new);
          results.push(
            job
              .run(self.decoder, scratch, cache.as_deref())
              .map_err(|e| e.to_string()),
          );
        }
        continue;
      }
      self.grow(count)?;
      let mut tasks = Vec::with_capacity(chunk.len());
      for (index, job) in chunk.iter().enumerate() {
        let bytes = job.expected.metadata().map_or(0, |m| m.len());
        let task = Task {
          index,
          validate: job.clone(),
          cache: self.reference(job, bytes),
        };
        tasks.push((bytes, task));
      }
      // Pop the largest tensors first and immediately give idle workers more work.
      tasks.sort_unstable_by_key(|(size, task)| (*size, task.index));
      let tasks = Arc::new(Mutex::new(
        tasks.into_iter().map(|(_, task)| task).collect(),
      ));
      let (sender, receiver) = mpsc::channel();
      for worker in &self.senders[..count] {
        worker.send(Work {
          tasks: tasks.clone(),
          results: sender.clone(),
        })?;
      }
      drop(sender);
      let mut ordered: Vec<_> = (0..chunk.len()).map(|_| None).collect();
      for (index, result) in receiver {
        ordered[index] = Some(result);
      }
      for result in ordered {
        results.push(result.ok_or("Comparison worker exited without a result")?);
      }
    }
    Ok(results)
  }
}

impl Drop for Comparator {
  fn drop(&mut self) {
    self.senders.clear();
    for worker in self.workers.drain(..) {
      // Worker failures are reported by the missing result check above.
      let _ = worker.join();
    }
  }
}
