//! A key head and its two value heads form an indivisible work unit. Splitting
//! only between heads keeps the per-row FP32 reduction order independent of rank.
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};

const WIDTH: usize = 128;
const KEYS: usize = 16;
const HEADS: usize = KEYS * 2;
const TAPS: usize = 4;
const QUERY: usize = KEYS * WIDTH;
const VALUE: usize = HEADS * WIDTH;
const CHANNELS: usize = 2 * QUERY + VALUE;
const FILTER: usize = CHANNELS * TAPS;
const STATE: usize = VALUE * WIDTH;
const PROJECTION: usize = CHANNELS + VALUE + 2 * HEADS;
const SHARDS: usize = 4;
const LOCAL: usize = KEYS / SHARDS;
const EPSILON: f32 = 1e-6;

pub struct DeltaM1(Arc<Layer>);

struct Layer {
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
fn segments(rank: usize) -> [(usize, usize); 3] {
  let span = LOCAL * WIDTH;
  [
    (rank * span, span),
    (QUERY + rank * span, span),
    (2 * QUERY + rank * 2 * span, 2 * span),
  ]
}

impl DeltaM1 {
  pub fn new(weights: &[f32]) -> Result<Self, String> {
    Self::open(weights, false)
  }

  pub fn qwen35_9b(weights: &[f32]) -> Result<Self, String> {
    Self::open(weights, true)
  }

  fn open(weights: &[f32], silu: bool) -> Result<Self, String> {
    if weights.len() != FILTER + 2 * HEADS + WIDTH {
      return Err("Unexpected DeltaNet weight count".into());
    }
    Ok(Self(Arc::new(Layer {
      weights: weights.to_vec(),
      silu,
      projection: vec![0.; PROJECTION],
      shards: std::array::from_fn(|_| {
        Mutex::new(Shard {
          taps: vec![0.; FILTER / SHARDS],
          state: vec![0.; STATE / SHARDS],
          output: vec![0.; VALUE / SHARDS],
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
    if convolution.len() != FILTER || recurrent.len() != STATE {
      return Err("Invalid DeltaNet state length".into());
    }
    for (rank, src) in recurrent.chunks_exact(STATE / SHARDS).enumerate() {
      let mut shard = self.0.shard(rank)?;
      shard.state.copy_from_slice(src);
      let mut taps = shard.taps.as_mut_slice();
      for (offset, len) in segments(rank) {
        let (block, rest) = taps.split_at_mut(len * TAPS);
        block.copy_from_slice(&convolution[offset * TAPS..(offset + len) * TAPS]);
        taps = rest;
      }
    }
    Ok(())
  }

  pub fn snapshot(&self) -> Result<(Vec<f32>, Vec<f32>), String> {
    let mut convolution = vec![0.; FILTER];
    let mut recurrent = Vec::with_capacity(STATE);
    for rank in 0..SHARDS {
      let shard = self.0.shard(rank)?;
      recurrent.extend_from_slice(&shard.state);
      let mut taps = shard.taps.as_slice();
      for (offset, len) in segments(rank) {
        let (block, rest) = taps.split_at(len * TAPS);
        convolution[offset * TAPS..(offset + len) * TAPS].copy_from_slice(block);
        taps = rest;
      }
    }
    Ok((convolution, recurrent))
  }

  pub fn advance(&mut self, projection: &[f32], output: &mut [f32]) -> Result<(), String> {
    validate(projection, output)?;
    self.0.run(0, 1, projection)?;
    self.0.collect(output)
  }
}

fn validate(projection: &[f32], output: &[f32]) -> Result<(), String> {
  if projection.len() != PROJECTION || output.len() != VALUE {
    return Err("Unexpected DeltaNet buffer length".into());
  }
  Ok(())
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
      self.shard(index)?.advance(index, self, projection);
    }
    Ok(())
  }

  fn collect(&self, output: &mut [f32]) -> Result<(), String> {
    for (rank, part) in output.chunks_exact_mut(VALUE / SHARDS).enumerate() {
      part.copy_from_slice(&self.shard(rank)?.output);
    }
    Ok(())
  }
}

impl Shard {
  fn advance(&mut self, rank: usize, layer: &Layer, projection: &[f32]) {
    let weights = &layer.weights;
    let mut filtered = [0.; CHANNELS / SHARDS];
    let mut cursor = 0;
    for (offset, len) in segments(rank) {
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
    let projected = &projection[CHANNELS + VALUE..];
    let norm = &weights[FILTER + 2 * HEADS..];
    for local in 0..2 * LOCAL {
      let head = rank * 2 * LOCAL + local;
      let gate = &projection[CHANNELS + head * WIDTH..][..WIDTH];
      let beta = sigmoid(projected[HEADS + head]);
      let a = projected[head] + weights[FILTER + head];
      let softplus = a.max(0.) + (-a.abs()).exp().ln_1p();
      let decay = (-weights[FILTER + HEADS + head].exp() * softplus).exp();
      let plane = &mut self.state[local * WIDTH * WIDTH..][..WIDTH * WIDTH];
      let result = &mut self.output[local * WIDTH..][..WIDTH];
      update(
        plane,
        &query[local / 2 * WIDTH..],
        &key[local / 2 * WIDTH..],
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

pub struct DeltaTeam {
  threads: usize,
  helpers: Mutex<Vec<Worker>>,
}

struct Worker {
  send: Option<mpsc::SyncSender<Arc<Layer>>>,
  finished: mpsc::Receiver<Result<(), String>>,
  thread: Option<JoinHandle<()>>,
}

impl Worker {
  fn new(rank: usize, count: usize) -> Result<Self, String> {
    let (send, receive) = mpsc::sync_channel::<Arc<Layer>>(1);
    let (done, finished) = mpsc::sync_channel(1);
    let thread = thread::Builder::new()
      .spawn(move || {
        while let Ok(layer) = receive.recv() {
          let result = layer.run(rank, count, &layer.projection);
          drop(layer);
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
      helpers: Mutex::new(helpers),
    }))
  }

  pub fn threads(&self) -> usize {
    self.threads
  }

  pub(crate) fn advance(
    &self,
    layer: &mut DeltaM1,
    projection: &[f32],
    output: &mut [f32],
  ) -> Result<(), String> {
    validate(projection, output)?;
    let helpers = self
      .helpers
      .try_lock()
      .map_err(|_| "Concurrent DeltaNet submission")?;
    // Workers receive owned references only. One persistent projection buffer
    // replaces borrowed raw pointers crossing the worker lifetime boundary.
    Arc::get_mut(&mut layer.0)
      .ok_or("DeltaNet layer busy")?
      .projection
      .copy_from_slice(projection);
    let layer = &layer.0;
    let mut submitted = 0;
    let mut result = Ok(());
    for worker in helpers.iter() {
      if worker.send.as_ref().unwrap().send(layer.clone()).is_err() {
        result = Err("DeltaNet worker stopped".into());
        break;
      }
      submitted += 1;
    }
    result = result.and_then(|()| layer.run(0, self.threads, projection));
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
    layer.collect(output)
  }
}
