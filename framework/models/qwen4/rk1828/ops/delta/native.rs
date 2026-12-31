//! A key head and its associated value heads form an indivisible work unit. Splitting
//! only between heads keeps the per-row FP32 reduction order independent of rank.
use specferry_inference::fp16::{from_float, to_float};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[path = "dispatch.rs"]
mod dispatch;
pub(crate) use dispatch::DispatchPool;
#[path = "halves.rs"]
mod halves;

#[cfg(target_arch = "aarch64")]
#[path = "rows8.rs"]
mod rows8;

const WIDTH: usize = 128;
const KEYS: usize = 16;
const TAPS: usize = 4;
const QUERY: usize = KEYS * WIDTH;
// The small Qwen3.5 model has one value per key. Qwen4 and Qwen3.5-9B have two.
#[derive(Clone, Copy)]
struct Shape {
  group: usize,
  heads: usize,
  channels: usize,
  value: usize,
  filter: usize,
  state: usize,
  projection: usize,
}

impl Shape {
  const fn new(group: usize) -> Self {
    let heads = KEYS * group;
    let value = heads * WIDTH;
    let channels = 2 * QUERY + value;
    Self {
      group,
      heads,
      channels,
      value,
      filter: channels * TAPS,
      state: value * WIDTH,
      projection: channels + value + 2 * heads,
    }
  }

  fn validate(self, projection: &[f32], output: &[f32]) -> Result<(), String> {
    if projection.len() != self.projection || output.len() != self.value {
      return Err("Unexpected DeltaNet buffer length".into());
    }
    Ok(())
  }
}

const PAIRED: Shape = Shape::new(2);
const SHARDS: usize = 4;
const LOCAL: usize = KEYS / SHARDS;
const EPSILON: f32 = 1e-6;

pub struct DeltaM1(Arc<Layer>);

struct Layer {
  shape: Shape,
  weights: Vec<f32>,
  silu: bool,
  projection: Vec<f32>,
  shards: [Mutex<Shard>; SHARDS],
}

struct Shard {
  taps: Vec<f32>,
  state: Vec<f32>,
  output: Vec<f32>,
}

// Map the local Q/K/V subranges to their global channel offsets. Snapshot and
// restore retain the deployment order, irrespective of the active thread count.
fn segments(rank: usize, group: usize) -> [(usize, usize); 3] {
  let span = LOCAL * WIDTH;
  [
    (rank * span, span),
    (QUERY + rank * span, span),
    (2 * QUERY + rank * group * span, group * span),
  ]
}

impl DeltaM1 {
  pub fn new(weights: &[f32]) -> Result<Self, String> {
    Self::open(weights, false, PAIRED)
  }

  pub fn qwen35_9b(weights: &[f32]) -> Result<Self, String> {
    Self::open(weights, true, PAIRED)
  }

  pub fn qwen35_08b(weights: &[f32]) -> Result<Self, String> {
    Self::open(weights, true, Shape::new(1))
  }

  fn open(weights: &[f32], silu: bool, shape: Shape) -> Result<Self, String> {
    if weights.len() != shape.filter + 2 * shape.heads + WIDTH {
      return Err("Unexpected DeltaNet weight count".into());
    }
    Ok(Self(Arc::new(Layer {
      shape,
      weights: weights.to_vec(),
      silu,
      projection: vec![0.; shape.projection],
      shards: std::array::from_fn(|_| {
        Mutex::new(Shard {
          taps: vec![0.; shape.filter / SHARDS],
          state: vec![0.; shape.state / SHARDS],
          output: vec![0.; shape.value / SHARDS],
        })
      }),
    })))
  }

  pub fn reset(&mut self) {
    for shard in &self.0.shards {
      let mut guard = shard.lock().unwrap_or_else(|e| e.into_inner());
      guard.taps.fill(0.);
      guard.state.fill(0.);
    }
  }

  pub fn restore(&mut self, convolution: &[f32], recurrent: &[f32]) -> Result<(), String> {
    let shape = self.0.shape;
    if convolution.len() != shape.filter || recurrent.len() != shape.state {
      return Err("Invalid DeltaNet state length".into());
    }
    for (rank, src) in recurrent.chunks_exact(shape.state / SHARDS).enumerate() {
      let mut shard = self.0.shard(rank)?;
      shard.state.copy_from_slice(src);
      let mut taps = shard.taps.as_mut_slice();
      for (offset, len) in segments(rank, shape.group) {
        let (block, rest) = taps.split_at_mut(len * TAPS);
        block.copy_from_slice(&convolution[offset * TAPS..(offset + len) * TAPS]);
        taps = rest;
      }
    }
    Ok(())
  }

  pub fn snapshot(&self) -> Result<(Vec<f32>, Vec<f32>), String> {
    let shape = self.0.shape;
    let mut convolution = vec![0.; shape.filter];
    let mut recurrent = Vec::with_capacity(shape.state);
    for rank in 0..SHARDS {
      let shard = self.0.shard(rank)?;
      recurrent.extend_from_slice(&shard.state);
      let mut taps = shard.taps.as_slice();
      for (offset, len) in segments(rank, shape.group) {
        let (block, rest) = taps.split_at(len * TAPS);
        convolution[offset * TAPS..(offset + len) * TAPS].copy_from_slice(block);
        taps = rest;
      }
    }
    Ok((convolution, recurrent))
  }

  pub fn advance(&mut self, projection: &[f32], output: &mut [f32]) -> Result<(), String> {
    self.0.shape.validate(projection, output)?;
    self.0.run(0, 1, projection)?;
    self.0.collect(output)
  }
}

fn sigmoid(x: f32) -> f32 {
  1. / (1. + (-x).exp())
}

fn square_sum(row: &[f32]) -> f32 {
  row.iter().fold(0., |sum, x| sum + x * x)
}

fn normalize(row: &mut [f32], scale: f32) {
  let multiplier = scale / (square_sum(row) + EPSILON).sqrt();
  for x in row {
    *x *= multiplier;
  }
}

impl Layer {
  fn shard(&self, rank: usize) -> Result<std::sync::MutexGuard<'_, Shard>, String> {
    self.shards[rank]
      .lock()
      .map_err(|_| "DeltaNet worker failed".into())
  }

  fn run(&self, rank: usize, count: usize, projection: &[f32]) -> Result<(), String> {
    let span = SHARDS / count;
    for index in rank * span..(rank + 1) * span {
      self.shard(index)?.advance::<false>(index, self, projection);
    }
    Ok(())
  }

  fn collect(&self, output: &mut [f32]) -> Result<(), String> {
    for (rank, part) in output
      .chunks_exact_mut(self.shape.value / SHARDS)
      .enumerate()
    {
      part.copy_from_slice(&self.shard(rank)?.output);
    }
    Ok(())
  }
}

impl Shard {
  fn advance<const STRIPED: bool>(&mut self, rank: usize, layer: &Layer, projection: &[f32]) {
    #[cfg(target_arch = "aarch64")]
    let update = if STRIPED { update_stripe32 } else { update };
    let weights = &layer.weights;
    let shape = layer.shape;
    let mut filtered = [0.; PAIRED.channels / SHARDS];
    let mut cursor = 0;
    for (offset, len) in segments(rank, shape.group) {
      for channel in offset..offset + len {
        let taps = &mut self.taps[cursor * TAPS..][..TAPS];
        taps.copy_within(1.., 0);
        taps[TAPS - 1] = projection[channel];
        let kernel = &weights[channel * TAPS..][..TAPS];
        let x = taps.iter().zip(kernel).fold(0., |sum, (h, w)| sum + h * w);
        filtered[cursor] = x * sigmoid(x);
        cursor += 1;
      }
    }
    let (query, rest) = filtered.split_at_mut(LOCAL * WIDTH);
    let (key, value) = rest.split_at_mut(LOCAL * WIDTH);
    for head in query.chunks_exact_mut(WIDTH) {
      normalize(head, 1. / (WIDTH as f32).sqrt());
    }
    for head in key.chunks_exact_mut(WIDTH) {
      normalize(head, 1.);
    }
    let projected = &projection[shape.channels + shape.value..];
    let norm = &weights[shape.filter + 2 * shape.heads..];
    for local in 0..shape.group * LOCAL {
      let head = rank * shape.group * LOCAL + local;
      let gate = &projection[shape.channels + head * WIDTH..][..WIDTH];
      let beta = sigmoid(projected[shape.heads + head]);
      let a = projected[head] + weights[shape.filter + head];
      let softplus = a.max(0.) + (-a.abs()).exp().ln_1p();
      let decay = (-weights[shape.filter + shape.heads + head].exp() * softplus).exp();
      let plane = &mut self.state[local * WIDTH * WIDTH..][..WIDTH * WIDTH];
      let result = &mut self.output[local * WIDTH..][..WIDTH];
      update(
        plane,
        &query[local / shape.group * WIDTH..],
        &key[local / shape.group * WIDTH..],
        &value[local * WIDTH..],
        beta,
        decay,
        result,
      );
      let scale = 1. / (square_sum(result) / WIDTH as f32 + EPSILON).sqrt();
      for j in 0..WIDTH {
        let activation = sigmoid(gate[j]);
        let gain = if layer.silu {
          gate[j] * activation
        } else {
          activation
        };
        result[j] = result[j] * scale * norm[j] * gain;
      }
    }
  }
}

fn update(
  plane: &mut [f32],
  query: &[f32],
  key: &[f32],
  value: &[f32],
  beta: f32,
  decay: f32,
  result: &mut [f32],
) {
  // Disjoint slices allow vectorization across columns, never across rows.
  let mut delta = [0.; WIDTH];
  for (row, &k) in plane.chunks_exact_mut(WIDTH).zip(key) {
    for j in 0..WIDTH {
      row[j] *= decay;
      delta[j] += row[j] * k;
    }
  }
  for j in 0..WIDTH {
    delta[j] = (value[j] - delta[j]) * beta;
  }
  let result = &mut result[..WIDTH];
  result.fill(0.);
  for ((row, &k), &q) in plane.chunks_exact_mut(WIDTH).zip(key).zip(query) {
    for j in 0..WIDTH {
      row[j] += k * delta[j];
      result[j] += row[j] * q;
    }
  }
}

// Both passes operate on the same 32 independent columns before advancing
// to the next stripe. Preserve row order and separate FP32 multiply/add.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn update_stripe32(
  plane: &mut [f32],
  query: &[f32],
  key: &[f32],
  value: &[f32],
  beta: f32,
  decay: f32,
  result: &mut [f32],
) {
  for base in (0..WIDTH).step_by(32) {
    update_tile32(plane, base, query, key, value, beta, decay, result);
  }
}

// Windowed and token-at-a-time kernels share the exact FP32 instruction order.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn update_tile32(
  plane: &mut [f32],
  base: usize,
  query: &[f32],
  key: &[f32],
  value: &[f32],
  beta: f32,
  decay: f32,
  result: &mut [f32],
) {
  use std::arch::aarch64::{vaddq_f32, vdupq_n_f32, vld1q_f32, vmulq_n_f32, vst1q_f32, vsubq_f32};

  const LANES: usize = 4;
  const REGS: usize = 8;
  const TILE: usize = REGS * LANES;

  assert_eq!(plane.len(), WIDTH * WIDTH);
  let query = &query[..WIDTH];
  let key = &key[..WIDTH];
  let value = &value[..WIDTH];
  let result = &mut result[..WIDTH];
  const { assert!(TILE == 32 && WIDTH % TILE == 0) };
  assert!(base <= WIDTH - TILE);
  // SAFETY: set_block_kernel checks NEON support before enabling this path.
  // Each unaligned load/store spans four valid f32s.
  // The last offset in every tile is TILE - LANES. Mutable slices are disjoint.
  unsafe {
    let zero = vdupq_n_f32(0.);
    let mut pred = [zero; REGS];
    for (i, &k) in key.iter().enumerate() {
      let row = plane.as_mut_ptr().add(i * WIDTH + base);
      for r in 0..REGS {
        let p = row.add(LANES * r);
        let d = vmulq_n_f32(vld1q_f32(p), decay);
        vst1q_f32(p, d);
        pred[r] = vaddq_f32(pred[r], vmulq_n_f32(d, k));
      }
    }
    for r in 0..REGS {
      let v = vld1q_f32(value.as_ptr().add(base + LANES * r));
      pred[r] = vmulq_n_f32(vsubq_f32(v, pred[r]), beta);
    }
    let mut out = [zero; REGS];
    for (i, (&k, &q)) in key.iter().zip(query).enumerate() {
      let row = plane.as_mut_ptr().add(i * WIDTH + base);
      for r in 0..REGS {
        let p = row.add(LANES * r);
        let d = vld1q_f32(p);
        let next = vaddq_f32(d, vmulq_n_f32(pred[r], k));
        vst1q_f32(p, next);
        out[r] = vaddq_f32(out[r], vmulq_n_f32(next, q));
      }
    }
    for r in 0..REGS {
      vst1q_f32(result.as_mut_ptr().add(base + LANES * r), out[r]);
    }
  }
}

pub struct DeltaTeam {
  threads: usize,
  workers: Mutex<Workers>,
  pub(crate) block_prefill: bool,
  pub(crate) permits: Option<Arc<BlockPermits>>,
  pub(crate) shared: Option<Arc<DispatchPool>>,
  /// The next pipeline owner, or None for ordinary FIFO dispatch.
  pub(crate) downstream: Option<usize>,
}

/// Count only active CPU recurrences. Projection, output and KV operations
/// never hold a permit. A request can share the same limit across cards.
pub(crate) struct BlockPermits {
  free: Mutex<usize>,
  ready: std::sync::Condvar,
}

struct Permit<'a>(&'a BlockPermits);

impl BlockPermits {
  pub(crate) fn new(groups: usize) -> Result<Arc<Self>, String> {
    if groups == 0 {
      return Err("A prompt needs at least one active DeltaNet group".into());
    }
    Ok(Arc::new(Self {
      free: Mutex::new(groups),
      ready: std::sync::Condvar::new(),
    }))
  }

  fn acquire(&self) -> Result<Permit<'_>, String> {
    let free = self.free.lock().map_err(|_| "Poisoned DeltaNet count")?;
    let mut count = self
      .ready
      .wait_while(free, |n| *n == 0)
      .map_err(|_| "Poisoned DeltaNet permit")?;
    *count -= 1;
    Ok(Permit(self))
  }
}

impl Drop for Permit<'_> {
  fn drop(&mut self) {
    if let Ok(mut free) = self.0.free.lock() {
      *free += 1;
    }
    self.0.ready.notify_one();
  }
}

struct Workers {
  helpers: Vec<Worker>,
  block: Arc<Block>,
}

/// Select the CPU recurrence for wide prompt submissions, independently of M1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BlockKernel {
  #[default]
  Original,
  Stripe32,
  Rows8,
  Rows8Fused,
  Rows8Window,
}

impl BlockKernel {
  fn eight_rows(self) -> bool {
    matches!(self, Self::Rows8 | Self::Rows8Fused | Self::Rows8Window)
  }
}

// One scratch area per team, independent of the number of decoder layers.
#[derive(Default)]
struct Block {
  input: Vec<u16>,
  output: [Mutex<Vec<u16>>; SHARDS],
  timing: Option<Box<Mutex<DeltaTimes>>>,
  kernel: BlockKernel,
  shared: bool,
}

type Dispatch = (Instant, Instant, Instant);

/// Totals for completed layers within one stage and prompt block.
/// main_work and wait are inside wall. Helper wall times overlap each other
/// and the caller. cpu includes main_cpu once plus all helper work.
#[derive(Debug, Default)]
pub struct DeltaTimes {
  pub calls: usize,
  pub pending: Duration,
  pub wall: Duration,
  pub main_work: Duration,
  pub helper_wall: Duration,
  pub wait: Duration,
  pub cpu: Duration,
  pub main_cpu: Duration,
  /// Estimates partitioning the row loops only, excluding dispatch and copies.
  pub convert_cpu: Duration,
  pub recur_cpu: Duration,
  /// One span per layer, from the first submission through the final shard.
  pub dispatches: Vec<Dispatch>,
  pub(crate) splits: Vec<halves::SplitTimes>,
  pub downstream_waiting: usize,
  pub promoted: usize,
  active: Option<(Instant, Instant)>,
}

// The native DeltaNet source is also compiled standalone for CPU replay.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn thread_cpu() -> Result<Duration, String> {
  use std::ffi::{c_int, c_long};
  const CLOCK_THREAD_CPUTIME_ID: c_int = 3;
  #[repr(C)]
  struct Timespec {
    sec: c_long,
    nsec: c_long,
  }
  unsafe extern "C" {
    fn clock_gettime(clock: c_int, time: *mut Timespec) -> c_int;
  }
  let mut time = Timespec { sec: 0, nsec: 0 };
  // SAFETY: On 64-bit Linux timespec consists of two longs, written by libc.
  if unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut time) } != 0 {
    return Err(format!(
      "DeltaNet thread clock: {}",
      std::io::Error::last_os_error()
    ));
  }
  Ok(Duration::new(time.sec as u64, time.nsec as u32))
}

#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
fn thread_cpu() -> Result<Duration, String> {
  Err("DeltaNet thread timing requires 64-bit Linux".into())
}

struct ThreadClock {
  wall: Instant,
  cpu: Duration,
}

impl ThreadClock {
  fn start() -> Result<Self, String> {
    Ok(Self {
      wall: Instant::now(),
      cpu: thread_cpu()?,
    })
  }

  fn elapsed(self) -> Result<(Duration, Duration), String> {
    let cpu = thread_cpu()? - self.cpu;
    Ok((self.wall.elapsed(), cpu))
  }
}

impl Block {
  fn times(&self) -> Result<std::sync::MutexGuard<'_, DeltaTimes>, String> {
    self
      .timing
      .as_ref()
      .ok_or("DeltaNet timing inactive")?
      .lock()
      .map_err(|_| "Poisoned DeltaNet timing".into())
  }
}

#[derive(Clone)]
struct Task {
  layer: Arc<Layer>,
  block: Option<Arc<Block>>,
}

impl Task {
  fn run(&self, rank: usize, threads: usize) -> Result<(), String> {
    let layer = &self.layer;
    let Some(block) = &self.block else {
      return layer.run(rank, threads, &layer.projection);
    };
    if block.timing.is_some() {
      self.run_rows::<true>(rank, threads, block)
    } else {
      self.run_rows::<false>(rank, threads, block)
    }
  }

  fn run_rows<const TIMED: bool>(
    &self,
    rank: usize,
    threads: usize,
    block: &Block,
  ) -> Result<(), String> {
    let clock = TIMED.then(ThreadClock::start).transpose()?;
    let mut row_cpu = Duration::ZERO;
    let mut sampled = Duration::ZERO;
    let mut recurrence = Duration::ZERO;
    let layer = &self.layer;
    let shape = layer.shape;
    let span = SHARDS / threads;
    let width = shape.value / SHARDS;
    let heads = shape.heads / SHARDS;
    let mut row = [0.; PAIRED.projection];
    for index in rank * span..(rank + 1) * span {
      let mut shard = layer.shard(index)?;
      let mut result = block.output[index]
        .lock()
        .map_err(|_| "Poisoned DeltaNet output")?;
      result.clear();
      let rows = block.input.len() / shape.projection;
      result.reserve(rows * width);
      #[cfg(target_arch = "aarch64")]
      if block.kernel.eight_rows() {
        let start = TIMED.then(thread_cpu).transpose()?;
        let advance = if shape.group == 1 {
          rows8::advance::<TIMED, 1>
        } else {
          rows8::advance::<TIMED, 2>
        };
        let (sample, convert) = advance(
          &mut shard,
          index,
          layer,
          &block.input,
          &mut result,
          block.kernel,
        )?;
        if let Some(start) = start {
          row_cpu += thread_cpu()? - start;
          sampled += sample;
          recurrence += sample - convert;
        }
        continue;
      }
      let (a, b) = (
        shape.channels + shape.value,
        shape.channels + shape.value + shape.heads,
      );
      // Convert only the heads owned by this worker. Other slots are never read.
      let [q, k, v] = segments(index, shape.group);
      let ranges = [
        q,
        k,
        v,
        (shape.channels + index * width, width),
        (a + index * heads, heads),
        (b + index * heads, heads),
      ];
      let start = TIMED.then(thread_cpu).transpose()?;
      for (i, src) in block.input.chunks_exact(shape.projection).enumerate() {
        // Measure the full loop's CPU directly. Sample one row in 16 for
        // the conversion/recurrence split, rotating the offset across shards.
        let sample = TIMED && i % 16 == index % rows;
        let stamp = || {
          if sample {
            thread_cpu()
          } else {
            Ok(Duration::ZERO)
          }
        };
        let begin = stamp()?;
        for (offset, len) in ranges {
          let dst = &mut row[offset..offset + len];
          for (x, &y) in dst.iter_mut().zip(&src[offset..]) {
            *x = to_float(y);
          }
        }
        let before = stamp()?;
        let projection = &row[..shape.projection];
        if block.kernel == BlockKernel::Stripe32 {
          shard.advance::<true>(index, layer, projection);
        } else {
          shard.advance::<false>(index, layer, projection);
        }
        let after = stamp()?;
        result.extend(shard.output.iter().copied().map(from_float));
        if sample {
          sampled += thread_cpu()? - begin;
          recurrence += after - before;
        }
      }
      if let Some(start) = start {
        row_cpu += thread_cpu()? - start;
      }
    }
    if let Some(clock) = clock {
      let started = clock.wall;
      let (wall, cpu) = clock.elapsed()?;
      if sampled.is_zero() {
        return Err("Insufficient DeltaNet thread clock resolution".into());
      }
      let recur = row_cpu.mul_f64(recurrence.as_secs_f64() / sampled.as_secs_f64());
      let mut times = block.times()?;
      times.recur_cpu += recur;
      times.convert_cpu += row_cpu - recur;
      let finished = started + wall;
      times.active = Some(match times.active {
        Some((first, last)) => (first.min(started), last.max(finished)),
        None => (started, finished),
      });
      if rank == 0 && !block.shared {
        times.main_work += wall;
      } else {
        times.helper_wall += wall;
        times.cpu += cpu;
      }
    }
    Ok(())
  }
}

struct Worker {
  send: Option<mpsc::SyncSender<Task>>,
  finished: mpsc::Receiver<Result<(), String>>,
  thread: Option<JoinHandle<()>>,
}

impl Worker {
  fn new(rank: usize, count: usize) -> Result<Self, String> {
    let (send, receive) = mpsc::sync_channel::<Task>(1);
    let (done, finished) = mpsc::sync_channel(1);
    let thread = thread::Builder::new()
      .spawn(move || {
        while let Ok(task) = receive.recv() {
          let result = task.run(rank, count);
          drop(task);
          if done.send(result).is_err() {
            break;
          }
        }
      })
      .map_err(|e| e.to_string())?;
    Ok(Self {
      send: Some(send),
      finished,
      thread: Some(thread),
    })
  }
}

impl Drop for Worker {
  fn drop(&mut self) {
    self.send.take();
    if let Some(thread) = self.thread.take() {
      let _ = thread.join();
    }
  }
}

impl DeltaTeam {
  pub fn for_decode(threads: usize) -> Result<Option<Self>, String> {
    match threads {
      1 => return Ok(None),
      2 | 4 => {}
      _ => return Err("Use one, two or four total DeltaNet threads".into()),
    }
    let helpers = (1..threads)
      .map(|rank| Worker::new(rank, threads))
      .collect::<Result<Vec<_>, _>>()?;
    Ok(Some(Self {
      threads,
      permits: None,
      shared: None,
      downstream: None,
      block_prefill: false,
      workers: Mutex::new(Workers {
        helpers,
        block: Arc::default(),
      }),
    }))
  }

  pub fn threads(&self) -> usize {
    self.threads
  }

  /// All ranks receive the same Block. M1 always uses update.
  pub fn set_block_kernel(&mut self, kernel: BlockKernel) -> Result<(), String> {
    #[cfg(target_arch = "aarch64")]
    let supported = std::arch::is_aarch64_feature_detected!("neon");
    #[cfg(not(target_arch = "aarch64"))]
    let supported = false;
    if kernel != BlockKernel::Original && !supported {
      return Err("Optimized DeltaNet blocks require AArch64 NEON".into());
    }
    #[cfg(target_arch = "aarch64")]
    if kernel == BlockKernel::Rows8Window {
      rows8::prepare_window()?;
    }
    let workers = self
      .workers
      .get_mut()
      .map_err(|_| "Poisoned DeltaNet team")?;
    let block = Arc::get_mut(&mut workers.block).ok_or("DeltaNet block busy")?;
    block.kernel = kernel;
    Ok(())
  }

  pub(crate) fn begin_block_timing(&self) -> Result<(), String> {
    let mut workers = self
      .workers
      .try_lock()
      .map_err(|_| "Concurrent DeltaNet submission")?;
    let block = Arc::get_mut(&mut workers.block).ok_or("DeltaNet block busy")?;
    if block.timing.is_some() {
      return Err("Nested DeltaNet block timing".into());
    }
    thread_cpu()?;
    block.timing = Some(Box::default());
    Ok(())
  }

  pub(crate) fn end_block_timing(&self) -> Result<DeltaTimes, String> {
    let mut workers = self
      .workers
      .try_lock()
      .map_err(|_| "Concurrent DeltaNet submission")?;
    let block = Arc::get_mut(&mut workers.block).ok_or("DeltaNet block busy")?;
    let timing = block.timing.take().ok_or("DeltaNet timing inactive")?;
    timing
      .into_inner()
      .map_err(|_| "Poisoned DeltaNet timing".into())
  }

  pub(crate) fn advance(
    &self,
    layer: &mut DeltaM1,
    projection: &[f32],
    output: &mut [f32],
  ) -> Result<(), String> {
    layer.0.shape.validate(projection, output)?;
    let workers = self
      .workers
      .try_lock()
      .map_err(|_| "Concurrent DeltaNet submission")?;
    // Workers receive owned references only. One persistent projection buffer
    // replaces borrowed raw pointers crossing the worker lifetime boundary.
    Arc::get_mut(&mut layer.0)
      .ok_or("DeltaNet layer busy")?
      .projection
      .copy_from_slice(projection);
    let task = Task {
      layer: layer.0.clone(),
      block: None,
    };
    self.dispatch(&workers.helpers, task)?;
    layer.0.collect(output)
  }

  /// Advance valid prompt rows in order, synchronizing once for all rows.
  pub(crate) fn advance_rows(
    &self,
    layer: &mut DeltaM1,
    projection: &[u16],
    output: &mut [u16],
  ) -> Result<(), String> {
    let shape = layer.0.shape;
    let rows = projection.len() / shape.projection;
    if rows == 0
      || projection.len() != rows * shape.projection
      || output.len() != rows * shape.value
    {
      return Err("Invalid DeltaNet block length".into());
    }
    let mut workers = self
      .workers
      .try_lock()
      .map_err(|_| "Concurrent DeltaNet submission")?;
    let block = Arc::get_mut(&mut workers.block).ok_or("DeltaNet block busy")?;
    if block.kernel.eight_rows() && (!matches!(shape.group, 1 | 2) || !layer.0.silu) {
      return Err("DeltaNet rows8 requires one or two value heads per key with SiLU gating".into());
    }
    let clock = block
      .timing
      .is_some()
      .then(ThreadClock::start)
      .transpose()?;
    let queued = (clock.is_some() && self.permits.is_some()).then(Instant::now);
    let _permit = self.permits.as_ref().map(|p| p.acquire()).transpose()?;
    if let Some(start) = queued {
      block.times()?.pending += start.elapsed();
    }
    let span = self.run_rows(&mut workers, layer, projection, output, None)?;
    self.record_rows(&workers.block, clock, span)
  }

  // Hold the team lock across both halves. Only the owner can advance to the
  // second input, and only after collecting every shard of the first.
  fn run_rows(
    &self,
    workers: &mut Workers,
    layer: &DeltaM1,
    projection: &[u16],
    output: &mut [u16],
    during: Option<&mut dyn FnMut() -> Result<(), String>>,
  ) -> Result<Option<Dispatch>, String> {
    let shape = layer.0.shape;
    let block = Arc::get_mut(&mut workers.block).ok_or("DeltaNet block busy")?;
    block.input.clear();
    block.input.extend_from_slice(projection);
    block.shared = self.shared.is_some();
    let task = Task {
      layer: layer.0.clone(),
      block: Some(workers.block.clone()),
    };
    let dispatch = workers.block.timing.is_some().then(Instant::now);
    if let Some(pool) = &self.shared {
      pool.run(task, self.downstream, during)?;
    } else if during.is_some() {
      return Err("Overlapping DeltaNet transfers need a shared pool".into());
    } else {
      self.dispatch(&workers.helpers, task)?;
    }
    let width = shape.value / SHARDS;
    for (rank, out) in workers.block.output.iter().enumerate() {
      let words = out.lock().map_err(|_| "Poisoned DeltaNet output")?;
      for (dst, src) in output
        .chunks_exact_mut(shape.value)
        .zip(words.chunks_exact(width))
      {
        dst[rank * width..][..width].copy_from_slice(src);
      }
    }
    if let Some(dispatch) = dispatch {
      let (first, last) = workers
        .block
        .times()?
        .active
        .take()
        .ok_or("Missing DeltaNet timing")?;
      Ok(Some((dispatch, first, last)))
    } else {
      Ok(None)
    }
  }

  fn record_rows(
    &self,
    block: &Block,
    clock: Option<ThreadClock>,
    span: Option<Dispatch>,
  ) -> Result<(), String> {
    if let Some(clock) = clock {
      let (dispatch, first, last) = span.ok_or("Missing DeltaNet dispatch timing")?;
      let (wall, cpu) = clock.elapsed()?;
      let mut times = block.times()?;
      if self.shared.is_some() {
        times.pending += first - dispatch;
        times.wait += last - first;
      }
      times.dispatches.push((dispatch, first, last));
      times.calls += 1;
      times.wall += wall;
      times.main_cpu += cpu;
      // Includes rank zero's work and the CPU cost of dispatch and collection.
      times.cpu += cpu;
    }
    Ok(())
  }

  fn dispatch(&self, helpers: &[Worker], task: Task) -> Result<(), String> {
    let mut submitted = 0;
    let mut result = Ok(());
    for worker in helpers.iter() {
      if worker.send.as_ref().unwrap().send(task.clone()).is_err() {
        result = Err("DeltaNet worker stopped".into());
        break;
      }
      submitted += 1;
    }
    result = result.and_then(|()| task.run(0, self.threads));
    let waiting = task
      .block
      .as_deref()
      .filter(|block| block.timing.is_some())
      .map(|block| (block, Instant::now()));
    // Drain every accepted task even if another worker returned an error.
    for worker in &helpers[..submitted] {
      result = result.and(
        worker
          .finished
          .recv()
          .unwrap_or_else(|_| Err("DeltaNet worker stopped".into())),
      );
    }
    result?;
    if let Some((block, start)) = waiting {
      let wait = start.elapsed();
      block.times()?.wait += wait;
    }
    Ok(())
  }
}

#[test]
fn stripe32_switch_preserves_block_output_and_state_bits() {
  let mut team = DeltaTeam::for_decode(2).unwrap().unwrap();
  let selected = |team: &DeltaTeam| team.workers.lock().unwrap().block.kernel;
  assert_eq!(selected(&team), BlockKernel::Original);
  #[cfg(target_arch = "aarch64")]
  let supported = std::arch::is_aarch64_feature_detected!("neon");
  #[cfg(not(target_arch = "aarch64"))]
  let supported = false;
  if !supported {
    assert!(team.set_block_kernel(BlockKernel::Stripe32).is_err());
    assert!(team.set_block_kernel(BlockKernel::Rows8).is_err());
    assert!(team.set_block_kernel(BlockKernel::Rows8Window).is_err());
    team.set_block_kernel(BlockKernel::Original).unwrap();
    assert_eq!(selected(&team), BlockKernel::Original);
    return;
  }
  let data = |i: usize| ((i * 17 % 131) as f32 - 65.) / 128.;
  let weights: Vec<_> = (0..PAIRED.filter + 2 * PAIRED.heads + WIDTH)
    .map(data)
    .collect();
  let mut reference = DeltaM1::qwen35_9b(&weights).unwrap();
  let mut candidate = DeltaM1::qwen35_9b(&weights).unwrap();
  let mut input: Vec<_> = (0..2 * PAIRED.projection)
    .map(|i| from_float(data(i)))
    .collect();
  let mut actual = vec![0; 2 * PAIRED.value];
  let mut expected = vec![0.; PAIRED.value];
  for kernel in [
    BlockKernel::Original,
    BlockKernel::Stripe32,
    BlockKernel::Original,
  ] {
    team.set_block_kernel(kernel).unwrap();
    assert_eq!(selected(&team), kernel);
    input.rotate_left(3);
    team
      .advance_rows(&mut candidate, &input, &mut actual)
      .unwrap();
    for (row, out) in input
      .chunks_exact(PAIRED.projection)
      .zip(actual.chunks_exact(PAIRED.value))
    {
      let x: Vec<_> = row.iter().copied().map(to_float).collect();
      reference.advance(&x, &mut expected).unwrap();
      assert!(expected
        .iter()
        .copied()
        .map(from_float)
        .eq(out.iter().copied()));
    }
    let snapshot = |layer: &DeltaM1| {
      let (conv, state) = layer.snapshot().unwrap();
      conv
        .into_iter()
        .chain(state)
        .map(f32::to_bits)
        .collect::<Vec<_>>()
    };
    assert!(snapshot(&candidate) == snapshot(&reference));
  }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn rows8_keeps_state_across_partial_windows_and_kernel_switches() {
  if !std::arch::is_aarch64_feature_detected!("neon") {
    return;
  }
  compare_rows8(Shape::new(1), DeltaM1::qwen35_08b);
  compare_rows8(PAIRED, DeltaM1::qwen35_9b);
}

#[cfg(all(test, target_arch = "aarch64"))]
fn compare_rows8(shape: Shape, open: fn(&[f32]) -> Result<DeltaM1, String>) {
  let data = |i: usize| ((i * 31 % 257) as f32 - 134.) / 256.;
  let weights: Vec<_> = (0..shape.filter + 2 * shape.heads + WIDTH)
    .map(data)
    .collect();
  let input: Vec<_> = (0..17 * shape.projection)
    .map(|i| from_float(data(i)))
    .collect();
  let same = |a: &[f32], b: &[f32]| {
    assert!(a
      .iter()
      .map(|x| x.to_bits())
      .eq(b.iter().map(|x| x.to_bits())));
  };
  let original = DeltaTeam::for_decode(4).unwrap().unwrap();
  for count in [2, 4] {
    let mut team = DeltaTeam::for_decode(count).unwrap().unwrap();
    team.set_block_kernel(BlockKernel::Rows8).unwrap();
    let mut actual = vec![0x7e00; 17 * shape.value];
    let mut expected = vec![0; actual.len()];
    if shape.group == 2 {
      let mut unsupported = DeltaM1::new(&weights).unwrap();
      assert!(team
        .advance_rows(&mut unsupported, &input, &mut actual)
        .is_err());
      assert!(actual.iter().all(|&word| word == 0x7e00));
    }

    let mut reference = open(&weights).unwrap();
    let mut candidate = open(&weights).unwrap();
    for (kernel, rows) in [
      (BlockKernel::Rows8, 17),
      (BlockKernel::Stripe32, 2),
      (BlockKernel::Rows8Fused, 17),
      (BlockKernel::Rows8Fused, 8),
      (BlockKernel::Rows8Window, 17),
      (BlockKernel::Rows8Window, 8),
      (BlockKernel::Rows8, 3),
      (BlockKernel::Rows8Fused, 3),
      (BlockKernel::Rows8Window, 3),
      (BlockKernel::Original, 1),
    ] {
      team.set_block_kernel(kernel).unwrap();
      let x = &input[..rows * shape.projection];
      let len = rows * shape.value;
      original
        .advance_rows(&mut reference, x, &mut expected[..len])
        .unwrap();
      let timed = cfg!(all(target_os = "linux", target_pointer_width = "64")) && rows == 3;
      if timed {
        team.begin_block_timing().unwrap();
      }
      actual.fill(0x7e00);
      team
        .advance_rows(&mut candidate, x, &mut actual[..len])
        .unwrap();
      if timed {
        let times = team.end_block_timing().unwrap();
        assert_eq!(times.calls, 1);
        assert!(!times.convert_cpu.is_zero() && !times.recur_cpu.is_zero());
        assert!(times.convert_cpu + times.recur_cpu <= times.cpu);
      }
      assert!(actual[..len] == expected[..len]);
      let (taps, state) = candidate.snapshot().unwrap();
      let (ref_taps, ref_state) = reference.snapshot().unwrap();
      same(&taps, &ref_taps);
      same(&state, &ref_state);
      if rows == 17 {
        candidate.reset();
        candidate.restore(&taps, &state).unwrap();
      }
    }
  }
}

#[test]
fn single_value_heads_match_the_same_recurrence_with_duplicated_values() {
  fn duplicate(t: &[f32], width: usize) -> Vec<f32> {
    t.chunks_exact(width)
      .flat_map(|x| x.iter().chain(x))
      .copied()
      .collect()
  }
  let small = Shape::new(1);
  let data = |n| {
    (0..n)
      .map(|i| (i % 113) as f32 / 113. - 0.6)
      .collect::<Vec<_>>()
  };
  let w = data(small.filter + 2 * small.heads + WIDTH);
  let state_offset = small.filter + 2 * small.heads;
  let mut pair_weights = w[..2 * QUERY * TAPS].to_vec();
  pair_weights.extend(duplicate(&w[2 * QUERY * TAPS..small.filter], WIDTH * TAPS));
  pair_weights.extend(duplicate(&w[small.filter..state_offset], 1));
  pair_weights.extend_from_slice(&w[state_offset..]);
  let mut narrow = DeltaM1::qwen35_08b(&w).unwrap();
  let mut paired = DeltaM1::qwen35_9b(&pair_weights).unwrap();
  let team = DeltaTeam::for_decode(4).unwrap().unwrap();
  let mut output = vec![0.; small.value];
  let mut reference = vec![0.; PAIRED.value];
  let mut p = data(small.projection);
  for _ in 0..3 {
    p.rotate_left(3);
    let mut pp = p[..2 * QUERY].to_vec();
    pp.extend(duplicate(
      &p[2 * QUERY..small.channels + small.value],
      WIDTH,
    ));
    pp.extend(duplicate(&p[small.channels + small.value..], 1));
    team.advance(&mut narrow, &p, &mut output).unwrap();
    paired.advance(&pp, &mut reference).unwrap();
    assert_eq!(duplicate(&output, WIDTH), reference);
    let (conv, state) = narrow.snapshot().unwrap();
    narrow.reset();
    narrow.restore(&conv, &state).unwrap();
    assert_eq!(
      duplicate(&state, WIDTH * WIDTH),
      paired.snapshot().unwrap().1
    );
  }
}
