//! A bounded stream of consecutive prompt blocks through disjoint card owners.
//! No SDK handle, port, KV or recurrent state crosses a thread boundary.

mod dialogue;
mod partition;
pub use dialogue::Conversation;
use partition::{Owner, Partition};

use super::super::pipeline::with_chain;
use super::trace::{Delivery, PhaseTimes};
use super::{greedy, Generation, Graph, Mode, Phase, PromptChunk, QwenRows, Result, TextModel};
pub use crate::qwen4_delta::BlockKernel;
use crate::qwen4_delta::{BlockPermits, DeltaTeam, DeltaTimes, DispatchPool};
pub use crate::text::DeltaTransfer;
use crate::text::QWEN_WIDTH;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::Arc;
use std::time::{Duration, Instant};

const ROWS: usize = 128;

// Use the controller's clock. Keep wall-clock adjustments out of phase attribution.
pub fn monotonic_us() -> Result<u64> {
  let mut t = libc::timespec {
    tv_sec: 0,
    tv_nsec: 0,
  };
  // SAFETY: t is writable and clock_gettime does not retain a pointer to it.
  if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) } != 0 {
    return Err(std::io::Error::last_os_error().into());
  }
  Ok(t.tv_sec as u64 * 1_000_000 + t.tv_nsec as u64 / 1_000)
}

pub(super) fn record_phase(phase: &str, start: u64) -> Result<()> {
  let end = monotonic_us()?;
  if end > start {
    println!("phase={phase} start_us={start} end_us={end}");
  }
  Ok(())
}

#[derive(Clone, Copy, PartialEq)]
pub enum Order {
  Serial,
  Projection,
  Pipeline,
  PipelineTail,
  Quarter,
  Half,
  HalfFirst,
  HalfLast,
  HalfEnds,
  Fit64,
  Fit32,
  Fit8,
  Adaptive,
  AdaptiveSmall,
  Cost {
    widths: &'static [usize],
    shared: bool,
    short_history: bool,
  },
}

impl Order {
  /// Pin the actual resident widths. Never route to an unvalidated M8 or M16.
  pub fn cost(widths: &[usize], shared: bool) -> Result<Self> {
    let widths: &'static [usize] = match widths {
      [1, 32, 64] => &[1, 32, 64],
      [1, 32, 64, 128] => &[1, 32, 64, 128],
      [1, 64, 128] => &[1, 64, 128],
      [1, 64] => &[1, 64],
      _ => return Err("Cost selection needs M1 and M64, optionally M32 and M128".into()),
    };
    Ok(Self::Cost {
      widths,
      shared,
      short_history: false,
    })
  }

  /// Split the first block to feed the pipeline early. Only switch to M128
  /// if at least one full block per card remains to amortize the transition.
  pub(super) fn for_prompt(self, rows: usize) -> Self {
    match self {
      Self::Adaptive if rows / ROWS <= 4 => Self::Fit32,
      Self::AdaptiveSmall if rows / ROWS <= 4 => Self::Fit8,
      _ => self,
    }
  }

  pub(super) fn split_block(self, first: bool, remaining: usize) -> bool {
    self == Self::Half
      || (first && matches!(self, Self::HalfFirst | Self::HalfEnds))
      || (remaining <= ROWS / 2 && matches!(self, Self::HalfLast | Self::HalfEnds))
  }

  /// A narrow pair replaces an entire first M128 chunk. The next M128
  /// invocation must still start at an aligned logical position.
  pub(super) fn next_rows(self, width: usize, offset: usize, remaining: usize) -> usize {
    if width == ROWS {
      // Keep this width across consecutive M32 calls, including a padded tail.
      if self == Self::Quarter {
        return ROWS / 4;
      }
      if matches!(self, Self::Adaptive | Self::AdaptiveSmall) && offset >= ROWS && remaining >= ROWS
      {
        return ROWS;
      }
      let minimum = match self {
        Self::Fit8 | Self::AdaptiveSmall => 8,
        Self::Fit64 => 16,
        Self::Fit32 | Self::Adaptive => 32,
        _ => 0,
      };
      if minimum > 0 {
        // A short tail gets one call, even if two smaller calls would save padding.
        return if remaining == 1 {
          1
        } else {
          remaining.clamp(minimum, 64).next_power_of_two()
        };
      }
    }
    if width == ROWS && self.split_block(offset < ROWS, remaining) {
      ROWS / 2
    } else {
      self.graph_rows(width, remaining)
    }
  }

  /// Change only the final singleton. All owners still receive the same message in order.
  fn graph_rows(self, width: usize, valid: usize) -> usize {
    if self == Self::PipelineTail && valid == 1 {
      1
    } else {
      width
    }
  }
}

enum Message {
  Transfer(DeltaTransfer),
  Handoff(super::Handoff),
  RefreshKv(bool),
  HistoryShapes(super::HistoryShapes),
  ShortHistory(bool),
  TrimRows(bool),
  Workers {
    threads: usize,
    kernel: BlockKernel,
    permits: Option<Arc<BlockPermits>>,
    shared: Option<Arc<DispatchPool>>,
    priority: bool,
  },
  Reset,
  Drain,
  Begin {
    start: usize,
    restore: bool,
    checkpoint: usize,
  },
  End {
    position: usize,
    checkpoint: usize,
    saved: Duration,
  },
  Trace(Instant, bool),
  Report,
  Save(PathBuf),
  Block {
    position: usize,
    ids: Vec<u32>,
    width: usize,
    hidden: Option<Vec<u16>>,
    audit: Option<PathBuf>,
    previous: Option<Receiver<()>>,
    completed: Option<SyncSender<()>>,
    reply: bool,
  },
}

fn forward(
  stage: &mut QwenRows<'_>,
  input: &Receiver<Message>,
  output: &SyncSender<Message>,
  owner: &Owner<'_>,
  last: bool,
) -> Result<()> {
  let index = owner.index;
  let mut next = 0;
  let mut previous = None;
  let mut clock = None;
  let mut trace_dispatch = false;
  let mut spans: Vec<(_, _, _, _, DeltaTimes, Vec<Delivery>)> = Vec::new();
  let mut pair = None;
  let mut two_threads = false;
  let mut totals = PhaseTimes::default();
  let mut save_at = 0;
  let mut copy_time = Duration::ZERO;
  let mut notify: Option<Arc<DispatchPool>> = None;
  loop {
    let incoming = if let Some(pool) = &notify {
      match input.try_recv() {
        Ok(message) => Ok(message),
        Err(std::sync::mpsc::TryRecvError::Disconnected) => break,
        Err(std::sync::mpsc::TryRecvError::Empty) => {
          pool.waiting_for_input(index, true);
          let message = input.recv();
          pool.waiting_for_input(index, false);
          message
        }
      }
    } else {
      input.recv()
    };
    let Ok(mut message) = incoming else {
      break;
    };
    if owner.stopped() {
      break;
    }
    match &mut message {
      Message::Drain => {}
      Message::Transfer(mode) => {
        if *mode != DeltaTransfer::Whole {
          if two_threads {
            return Err("Split transfers require four shared workers".into());
          }
          stage
            .team
            .as_ref()
            .ok_or("Missing stage workers")?
            .check_split_transfer()?;
        }
        stage.transfer = *mode;
      }
      Message::Handoff(mode) => stage.handoff = *mode,
      Message::RefreshKv(enabled) => stage.refresh_kv = *enabled,
      Message::HistoryShapes(shapes) => {
        let start = stage.decoder.start;
        let end = start + stage.decoder.layers.len();
        let fixed = stage.model.family().dimensions().hidden + stage.decoder.global.width * 2;
        for (layer, _) in shapes.layers().filter(|(i, _)| (start..end).contains(i)) {
          let key = format!("multi/layer-{layer:02}/attention");
          let graph = stage.graphs.get(&key).ok_or("Missing dynamic attention")?;
          shapes.check(layer, graph, fixed)?;
        }
        stage.physical = shapes.clone();
      }
      Message::ShortHistory(enabled) => {
        if *enabled && !stage.physical.present() {
          return Err("No short history variants in this bank".into());
        }
        stage.short_history = *enabled;
      }
      Message::TrimRows(enabled) => stage.trim_rows(*enabled)?,
      Message::Workers {
        threads,
        kernel,
        permits,
        shared,
        priority,
      } => {
        if owner.paired() && shared.is_none() {
          return Err("Two Qwen stages per card require shared Prefill workers".into());
        }
        // A later schedule must explicitly opt into split transfers again.
        stage.transfer = DeltaTransfer::Whole;
        two_threads = *threads == 2;
        if two_threads && pair.is_none() {
          pair = DeltaTeam::for_decode(2)?;
        }
        let team = if two_threads {
          &mut pair
        } else {
          &mut stage.team
        };
        let team = team.as_mut().ok_or("Missing stage workers")?;
        team.set_block_kernel(*kernel)?;
        team.block_prefill = true;
        team.permits = permits.clone();
        team.shared = shared.clone();
        team.downstream = priority.then_some(index + 1);
        notify = if *priority { shared.clone() } else { None };
      }
      Message::Reset => {
        crate::text::SNAPSHOT_WRITES.take();
        stage.decoder.reset();
        stage.prefix = None;
        save_at = 0;
        next = 0;
        previous = None;
        clock = None;
      }
      Message::Begin {
        start,
        restore,
        checkpoint,
      } => {
        if *restore {
          let point = stage.prefix.as_ref().ok_or("No saved stage state")?;
          if point.rows != *start || next < *start {
            return Err("Wrong stage checkpoint".into());
          }
          point.restore(&mut stage.decoder)?;
          next = *start;
        }
        if next != *start {
          return Err("Wrong stage prefix length".into());
        }
        stage.check_local_position(next)?;
        previous = None;
        save_at = *checkpoint;
        copy_time = Duration::ZERO;
      }
      Message::End {
        position,
        checkpoint,
        saved,
      } => {
        if *position != next || *checkpoint != stage.prefix.as_ref().map_or(0, |p| p.rows) {
          return Err("Incomplete stage state".into());
        }
        stage.check_local_position(next)?;
        *saved += copy_time;
        save_at = 0;
      }
      Message::Trace(origin, detailed) => {
        // All owners use one host clock. Defer printing until generation ends.
        clock = Some(*origin);
        trace_dispatch = *detailed;
        spans.clear();
        totals = PhaseTimes::default();
      }
      Message::Report => {
        let layer = stage.decoder.start;
        let origin = clock.ok_or("Missing stage trace origin")?;
        let us = |at: Instant| at.duration_since(origin).as_micros();
        for (start, rows, begin, end, times, deliveries) in &spans {
          if notify.is_some() {
            println!(
              "priority_layer={layer} position={start} downstream_waiting={} promoted={}",
              times.downstream_waiting, times.promoted
            );
          }
          println!(
            "stage_layer={layer} position={start} valid={rows} begin_us={begin} end_us={end}"
          );
          println!(
            concat!(
              "worker_layer={} position={} calls={} wall_us={} pending_us={} ",
              "main_work_us={} helper_work_us={} wait_us={} cpu_us={} ",
              "main_cpu_us={} convert_cpu_us={} recur_cpu_us={}"
            ),
            layer,
            start,
            times.calls,
            times.wall.as_micros(),
            times.pending.as_micros(),
            times.main_work.as_micros(),
            times.helper_wall.as_micros(),
            times.wait.as_micros(),
            times.cpu.as_micros(),
            times.main_cpu.as_micros(),
            times.convert_cpu.as_micros(),
            times.recur_cpu.as_micros()
          );
          // The fourth layer of each group is Attention. A singleton tail
          // bypasses the block workers and has no shard timings.
          for (n, (d, &(send, first, last))) in deliveries.iter().zip(&times.dispatches).enumerate()
          {
            println!(
              concat!(
                "dispatch_layer={} position={} ready_us={} queued_us={} first_us={} ",
                "last_us={} mixed_us={} submit_us={} finish_us={}"
              ),
              layer + n + n / 3,
              start,
              us(d.ready),
              us(send),
              us(first),
              us(last),
              us(d.mixed),
              us(d.submit),
              us(d.finish),
            );
          }
          for split in &times.splits {
            let n = split.layer_index;
            println!(
              concat!(
                "split_layer={} position={} first_end_us={} second_queue_us={} ",
                "second_start_us={} read_start_us={} read_end_us={} ",
                "write_start_us={} write_end_us={}"
              ),
              layer + n + n / 3,
              start,
              us(split.first_end),
              us(split.second_queue),
              us(split.second_start),
              us(split.read.0),
              us(split.read.1),
              us(split.write.0),
              us(split.write.1),
            );
          }
        }
        totals.report(&format!("stage{layer}"));
        clock = None;
      }
      Message::Save(dir) => {
        let writes = crate::text::SNAPSHOT_WRITES.take();
        if !writes.is_zero() {
          println!(
            "layer_write_us={} start_layer={}",
            writes.as_micros(),
            stage.decoder.start
          );
        }
        stage.snapshot(dir, next)?;
      }
      Message::Block {
        position,
        ids,
        width,
        hidden,
        audit,
        previous: wait,
        completed,
        reply,
      } => {
        if *position != next || (stage.decoder.start == 0) != hidden.is_none() {
          return Err("Missing or out-of-order Qwen stage input".into());
        }
        if owner.paired() && stage.team.as_ref().is_none_or(|t| t.shared.is_none()) {
          return Err("Missing shared workers for paired Qwen stages".into());
        }
        let frame = PromptChunk {
          position: next,
          ids,
          count: *width,
          ranged: previous == Some(*width),
          input: hidden.take(),
          before_recurrence: wait.take(),
        };
        let span = clock
          .filter(|_| *width > 1)
          .map(|t| (t, t.elapsed().as_micros()));
        // The rank assignment changes only for wide prompts. Keep the original
        // team for single-token generation and never move the recurrent state.
        let use_pair = two_threads && *width > 1;
        if use_pair {
          std::mem::swap(&mut stage.team, &mut pair);
        }
        if span.is_some() {
          totals.delta.deliveries = trace_dispatch.then(|| Vec::with_capacity(6));
          stage
            .team
            .as_ref()
            .ok_or("Missing stage workers")?
            .begin_block_timing()?;
        }
        let rows =
          owner.execute(|| stage.run_chunk(frame, audit.as_deref(), span.map(|_| &mut totals)))?;
        if let Some((origin, begin)) = span {
          let end = origin.elapsed().as_micros();
          let times = stage
            .team
            .as_ref()
            .ok_or("Missing stage workers")?
            .end_block_timing()?;
          let deliveries = totals.delta.deliveries.take().unwrap_or_default();
          if trace_dispatch && ids.len() > 1 && deliveries.len() != times.dispatches.len() {
            return Err("Missing Qwen dispatch trace".into());
          }
          let split = stage.transfer.split(QWEN_WIDTH, *width, ids.len());
          let count = if split { times.dispatches.len() } else { 0 };
          if times.splits.iter().map(|s| s.layer_index).ne(0..count) {
            return Err("Incomplete Qwen half-block trace".into());
          }
          spans.push((next, ids.len(), begin, end, times, deliveries));
        }
        if use_pair {
          std::mem::swap(&mut stage.team, &mut pair);
        }
        previous = Some(*width);
        next += ids.len();
        if next == save_at {
          let start = Instant::now();
          stage.check_local_position(next)?;
          drop(stage.prefix.take());
          stage.prefix = Some(super::Checkpoint::take(&stage.decoder, next)?);
          copy_time = start.elapsed();
          save_at = 0;
        }
        if last && !*reply {
          if let Some(done) = completed.take() {
            done.send(()).map_err(|_| "Projection worker stopped")?;
          }
          continue;
        }
        *hidden = Some(rows);
      }
    }
    output
      .send(message)
      .map_err(|_| "Qwen stage output disconnected")?;
  }
  Ok(())
}

pub struct Pipeline<'a> {
  capacity: usize,
  all_short_widths: bool,
  attention: super::AttentionMode,
  heads: &'a [&'a Graph],
  tx: SyncSender<Message>,
  rx: Receiver<Message>,
  shared: Option<Arc<DispatchPool>>,
  // Only paired cards need a fence before M1. The coordinator is the sole sender.
  pending_wide: Option<Cell<bool>>,
}

impl<'a> Pipeline<'a> {
  /// One or two 4-layer stages for isolated replay, four 8-layer stages for generation.
  pub fn run<T>(
    root: &Path,
    layers: usize,
    capacity: usize,
    attention: super::AttentionMode,
    heads: &'a [&'a Graph],
    open: impl Fn(usize) -> Result<BTreeMap<String, Graph>> + Sync,
    run: impl FnOnce(&mut Self) -> Result<T>,
  ) -> Result<T> {
    match (layers, heads.len()) {
      (4 | 8, 0) => Self::run_plan(
        root,
        capacity,
        attention,
        heads,
        Partition::separate(layers, 4),
        open,
        run,
      ),
      (32, 0 | 4) => Self::partitioned(root, (layers, 8), capacity, attention, heads, open, run),
      _ => Err("Unsupported Qwen pipeline partition".into()),
    }
  }

  /// One or two independent owners per eight-layer card. The caller verifies
  /// physical device placement and opens only the requested stage's layers.
  pub fn partitioned<T>(
    root: &Path,
    (layers, stage_layers): (usize, usize),
    capacity: usize,
    attention: super::AttentionMode,
    heads: &'a [&'a Graph],
    open: impl Fn(usize) -> Result<BTreeMap<String, Graph>> + Sync,
    run: impl FnOnce(&mut Self) -> Result<T>,
  ) -> Result<T> {
    let plan = Partition::new(layers, stage_layers, heads.len())?;
    if plan.paired() && (capacity != 2048 || attention != super::AttentionMode::RepeatCurrentKv) {
      return Err("Paired Qwen stages require the C2048 repeated KV bank".into());
    }
    Self::run_plan(root, capacity, attention, heads, plan, open, run)
  }

  /// Forced prompts only. The original one-row graphs are used for appends.
  pub fn audit_six_shapes<T>(
    root: &Path,
    layers: usize,
    stage_layers: usize,
    open: impl Fn(usize) -> Result<BTreeMap<String, Graph>> + Sync,
    run: impl FnOnce(&mut Self) -> Result<T>,
  ) -> Result<T> {
    let plan = Partition::six_shape_audit(layers, stage_layers)?;
    Self::run_plan(
      root,
      2048,
      super::AttentionMode::RepeatCurrentKv,
      &[],
      plan,
      open,
      run,
    )
  }

  fn run_plan<T>(
    root: &Path,
    capacity: usize,
    attention: super::AttentionMode,
    heads: &'a [&'a Graph],
    plan: Partition,
    open: impl Fn(usize) -> Result<BTreeMap<String, Graph>> + Sync,
    run: impl FnOnce(&mut Self) -> Result<T>,
  ) -> Result<T> {
    let size = plan.size;
    with_chain(
      plan.count,
      |index, input, output, ready| {
        let owner = plan.owner(index);
        // Both channel ends stay live until this owner has closed its handles.
        owner.serve(
          || open(index),
          |graphs| {
            if let Some(g) = graphs.values().find(|g| g.shape_count() > 1) {
              println!(
                "stage_card={} shapes={} free_bytes={:?}",
                owner.card,
                g.shape_count(),
                g.free_bytes()?
              );
            }
            let mut stage = QwenRows::new(
              root,
              TextModel::Qwen35,
              capacity,
              index * size..(index + 1) * size,
              graphs,
            )?
            .with_attention(attention);
            stage.use_block_delta()?;
            ready.send(()).map_err(|_| "Pipeline startup interrupted")?;
            forward(&mut stage, &input, &output, &owner, index + 1 == plan.count)
          },
        )
      },
      |tx, rx| {
        run(&mut Self {
          capacity,
          all_short_widths: false,
          attention,
          heads,
          tx,
          rx,
          shared: None,
          pending_wide: plan.paired().then(|| Cell::new(false)),
        })
      },
    )
  }

  fn control(&self, message: Message) -> Result<()> {
    self.exchange(message).map(drop)
  }

  pub fn handoff(&self, mode: super::Handoff) -> Result<()> {
    self.control(Message::Handoff(mode))
  }

  pub fn refresh_kv(&self, enabled: bool) -> Result<()> {
    self.control(Message::RefreshKv(enabled))
  }

  pub fn history_shapes(&mut self, shapes: super::HistoryShapes) -> Result<()> {
    // The short-history estimate assumes every layer can take any of the
    // three C512 shapes. A bank with just one short width uses the old estimate.
    let all = shapes.present()
      && shapes.layers().all(|(_, layer)| {
        [32, 64, 128]
          .iter()
          .all(|&width| layer.contains(&(width, 512)))
      });
    self.control(Message::HistoryShapes(shapes))?;
    self.all_short_widths = all;
    Ok(())
  }

  fn price_for_bank(&self, mut order: Order) -> Order {
    if let Order::Cost { short_history, .. } = &mut order {
      *short_history &= self.all_short_widths;
    }
    order
  }

  pub fn short_history(&self, enabled: bool) -> Result<()> {
    self.control(Message::ShortHistory(enabled))
  }

  /// Keep each graph's input padding and trim only the result copied to the host.
  pub fn trim_rows(&self, enabled: bool) -> Result<()> {
    self.control(Message::TrimRows(enabled))
  }

  /// Select after configuring shared Rows8Window workers. Reconfiguring the
  /// workers restores whole transfers. M1 and partial blocks never split.
  pub fn delta_transfer(&self, mode: DeltaTransfer) -> Result<()> {
    self.control(Message::Transfer(mode))
  }

  /// Change CPU parallelism only between complete requests, before TTFT starts.
  pub fn prefill_workers(&self, groups: usize, threads: usize, kernel: BlockKernel) -> Result<()> {
    if !(1..=4).contains(&groups) || !matches!(threads, 2 | 4) {
      return Err("Use 1–4 active groups of 2 or 4 threads".into());
    }
    let permits = (groups < 4)
      .then(|| BlockPermits::new(groups))
      .transpose()?;
    self.control(Message::Workers {
      threads,
      kernel,
      permits,
      shared: None,
      priority: false,
    })
  }

  /// Start workers before either timed arm; they block on receive when idle.
  pub fn prepare_dispatch(&mut self) -> Result<()> {
    if self.shared.is_none() {
      self.shared = Some(DispatchPool::new()?);
    }
    Ok(())
  }

  /// Reuse one CPU pool across warm requests. Decode keeps its stage-local team.
  pub fn share_prefill_workers(&self, kernel: BlockKernel) -> Result<()> {
    self.dispatch_workers(kernel, false)
  }

  /// Prefer a whole layer whose next card is waiting for its input.
  pub fn prioritize_prefill_workers(&self, kernel: BlockKernel) -> Result<()> {
    self.dispatch_workers(kernel, true)
  }

  fn dispatch_workers(&self, kernel: BlockKernel, priority: bool) -> Result<()> {
    let pool = self.shared.as_ref().ok_or("Missing shared DeltaNet pool")?;
    self.control(Message::Workers {
      threads: 4,
      kernel,
      permits: None,
      shared: Some(pool.clone()),
      priority,
    })
  }

  fn exchange(&self, message: Message) -> Result<Message> {
    let kind = std::mem::discriminant(&message);
    self.tx.send(message).map_err(|_| "Pipeline halted")?;
    let completed = self.rx.recv()?;
    if std::mem::discriminant(&completed) != kind {
      return Err("Missing stage acknowledgement".into());
    }
    Ok(completed)
  }

  fn receive(&self, position: usize, valid: usize) -> Result<Vec<u16>> {
    match self.rx.recv()? {
      Message::Block {
        position: got,
        hidden: Some(rows),
        ..
      } if got == position => {
        let end = valid * QWEN_WIDTH;
        Ok(rows[end - QWEN_WIDTH..end].to_vec())
      }
      _ => Err("Unexpected Qwen block completion".into()),
    }
  }

  fn send_block(&self, mut message: Message) -> Result<Option<Vec<u16>>> {
    let Message::Block {
      position,
      ids,
      width,
      previous,
      completed,
      reply,
      ..
    } = &mut message
    else {
      return Err("Expected a Qwen block".into());
    };
    let (position, valid, requested) = (*position, ids.len(), *reply);
    if let Some(pending) = &self.pending_wide {
      if !matches!(*width, 1 | 64)
        || !(1..=*width).contains(&valid)
        || previous.is_some()
        || completed.is_some()
      {
        return Err("Paired Qwen stages require independent M64 blocks or M1 rows".into());
      }
      // Near capacity run_chunk uses M1 attention even for a full M64 block:
      // the history no longer fits before both copies of the current K/V.
      // M1 can use a sibling's cores, and singletons use private decode teams.
      // Drain prior work and await the entire block before sending more.
      if valid == 1 || position > self.capacity - 2 * *width {
        if pending.get() {
          self.control(Message::Drain)?;
        }
        *reply = true;
      }
    }
    let wait = *reply;
    self
      .tx
      .send(message)
      .map_err(|_| "Pipeline input disconnected")?;
    if let Some(pending) = &self.pending_wide {
      pending.set(!wait);
    }
    if wait {
      let row = self.receive(position, valid)?;
      Ok(requested.then_some(row))
    } else {
      Ok(None)
    }
  }

  fn submit(
    &self,
    start: usize,
    ids: &[u32],
    width: usize,
    order: Order,
    audit: Option<&Path>,
  ) -> Result<Vec<u16>> {
    let mut last = None;
    let mut wait = None;
    let mut offset = 0;
    let order = self.price_for_bank(order.for_prompt(ids.len()));
    let mut selected = if let Order::Cost {
      widths,
      shared,
      short_history,
    } = order
    {
      if start != 0 || width != ROWS {
        return Err("A fresh cost-selected prompt must start at zero".into());
      }
      let decision =
        super::history::selection::choose_request(ids.len(), widths, shared, short_history)?;
      if audit.is_some() {
        println!("width_choice {}", decision.summary());
      }
      Some(decision.blocks.into_iter())
    } else {
      None
    };
    while offset < ids.len() {
      let position = start + offset;
      let actual = if let Some(blocks) = &mut selected {
        let block = blocks.next().ok_or("Incomplete selected width sequence")?;
        if block.valid != block.width.min(ids.len() - offset) {
          return Err("Unexpected padding inside a selected prompt".into());
        }
        block.width
      } else {
        order.next_rows(width, offset, ids.len() - offset)
      };
      if actual == 0 || position % actual != 0 {
        return Err("Unaligned staged prompt block".into());
      }
      let chunk = &ids[offset..(offset + actual).min(ids.len())];
      offset += chunk.len();
      let reply = order == Order::Serial || offset == ids.len();
      let previous = wait.take();
      let completed = if order == Order::Projection && !reply {
        let (tx, rx) = sync_channel(1);
        wait = Some(rx);
        Some(tx)
      } else {
        None
      };
      let message = Message::Block {
        position,
        ids: chunk.to_vec(),
        width: actual,
        hidden: None,
        audit: audit.map(Path::to_owned),
        previous,
        completed,
        reply,
      };
      last = self.send_block(message)?;
    }
    if selected.is_some_and(|mut rest| rest.next().is_some()) {
      return Err("Extra selected prompt block".into());
    }
    last.ok_or_else(|| "Empty prompt block".into())
  }

  pub fn replay(
    &self,
    prompt: &[u32],
    append: u32,
    order: Order,
    dir: Option<&Path>,
  ) -> Result<Duration> {
    self.replay_inner(prompt, append, order, dir, None, false)
  }

  pub fn trace_replay(&self, prompt: &[u32], append: u32, order: Order) -> Result<Duration> {
    self.replay_inner(prompt, append, order, None, None, true)
  }

  /// Save boundary outputs even when layer writes are disabled, always outside Prefill.
  pub fn replay_boundaries(
    &self,
    prompt: &[u32],
    append: u32,
    order: Order,
    out: &Path,
    layers: bool,
  ) -> Result<Duration> {
    std::fs::create_dir(out)?;
    self.replay_inner(
      prompt,
      append,
      order,
      layers.then_some(out),
      Some(out),
      false,
    )
  }

  fn replay_inner(
    &self,
    prompt: &[u32],
    append: u32,
    order: Order,
    dir: Option<&Path>,
    boundaries: Option<&Path>,
    trace: bool,
  ) -> Result<Duration> {
    TextModel::Qwen35
      .generation_policy(self.capacity)?
      .validate(prompt, Mode::Forced(&[append]))?;
    let reset = monotonic_us()?;
    self.control(Message::Reset)?;
    record_phase("reset", reset)?;
    if trace {
      self.control(Message::Trace(Instant::now(), self.shared.is_some()))?;
    }
    let start = monotonic_us()?;
    let begin = Instant::now();
    let output = self.submit(0, prompt, ROWS, order, dir)?;
    let elapsed = begin.elapsed();
    let phase = match (dir, trace) {
      (Some(_), _) => "audit-prefill",
      (_, true) => "trace-prefill",
      _ => "prefill",
    };
    record_phase(phase, start)?;
    if trace {
      self.control(Message::Report)?;
    }
    if let Some(dir) = boundaries.or(dir) {
      let start = monotonic_us()?;
      if boundaries.is_some() {
        super::write_words(&dir.join("last.f16"), &output, u16::to_le_bytes)?;
      }
      self.control(Message::Save(dir.to_owned()))?;
      record_phase("save", start)?;
    }
    let start = monotonic_us()?;
    let added = self.submit(prompt.len(), &[append], 1, Order::Serial, dir)?;
    record_phase("append", start)?;
    if let Some(dir) = boundaries.or(dir) {
      let start = monotonic_us()?;
      let next = dir.join("append");
      std::fs::create_dir(&next)?;
      if boundaries.is_some() {
        super::write_words(&next.join("last.f16"), &added, u16::to_le_bytes)?;
      }
      self.control(Message::Save(next))?;
      record_phase("save-append", start)?;
    }
    Ok(elapsed)
  }

  pub fn generate(
    &self,
    prompt: &[u32],
    limit: usize,
    order: Order,
    trace: bool,
  ) -> Result<(Generation, Option<Duration>)> {
    if order == Order::Projection || (trace && order == Order::PipelineTail) {
      return Err("Invalid generation schedule for this trace".into());
    }
    if self.heads.len() != 4 {
      return Err("Generation requires all vocabulary shards".into());
    }
    self.control(Message::Reset)?;
    if trace {
      self.control(Message::Trace(Instant::now(), self.shared.is_some()))?;
    }
    let mut second = None;
    let result = TextModel::Qwen35.generation_policy(self.capacity)?.run(
      prompt,
      Mode::Generate(limit),
      0,
      |ids, start, phase| {
        let prefill = phase == Phase::Prefill;
        let row = self.submit(
          start,
          ids,
          if prefill { ROWS } else { 1 },
          if prefill { order } else { Order::Serial },
          None,
        )?;
        let id = greedy(TextModel::Qwen35, self.heads, &row)?;
        if !prefill && second.is_none() {
          second = Some(Instant::now());
        }
        Ok(Some(id))
      },
    )?;
    let wait = second.map(|time| time.duration_since(result.started_at) - result.ttft);
    if trace {
      self.control(Message::Report)?;
    }
    Ok((result, wait))
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn paired_cards_drain_before_singletons_and_wait_for_every_m1() -> Result<()> {
    with_chain(
      1,
      |_, input, output, ready| {
        ready.send(())?;
        let mut seen = Vec::new();
        for mut message in input {
          match &mut message {
            Message::Drain => seen.push((0, 0, true)),
            Message::Block {
              width,
              ids,
              hidden,
              reply,
              ..
            } => {
              seen.push((*width, ids.len(), *reply));
              if !*reply {
                continue;
              }
              *hidden = Some(vec![7; ids.len() * QWEN_WIDTH]);
            }
            _ => return Err("Unexpected test control".into()),
          }
          output.send(message).map_err(|_| "Missing test receiver")?;
        }
        assert_eq!(
          seen,
          [
            (64, 64, false),
            (64, 64, false),
            (0, 0, true),
            (64, 1, true),
            (64, 64, false),
            (0, 0, true),
            (1, 1, true),
            (1, 1, true),
            (64, 64, false),
            (0, 0, true),
            (64, 64, true),
          ]
        );
        Ok(())
      },
      |tx, rx| {
        let pipe = Pipeline {
          capacity: 2048,
          attention: super::super::AttentionMode::RepeatCurrentKv,
          heads: &[],
          tx,
          rx,
          shared: None,
          all_short_widths: false,
          pending_wide: Some(Cell::new(false)),
        };
        assert!(pipe.submit(0, &[1; 32], 128, Order::Quarter, None).is_err());
        let row = pipe.submit(0, &[1; 129], 128, Order::Half, None)?;
        assert_eq!(row, vec![7; QWEN_WIDTH]);
        for (position, width, last) in [(0, 64, false), (64, 1, false), (65, 1, true)] {
          let result = pipe.send_block(Message::Block {
            position,
            ids: vec![2; width],
            width,
            hidden: None,
            audit: None,
            previous: None,
            completed: None,
            reply: last,
          })?;
          assert_eq!(result.is_some(), last);
        }
        // At position 1920 both KV copies fit. At 1984 all attention calls
        // fall back to M1, independently of how many rows are valid.
        pipe.submit(1920, &[1; 128], 128, Order::Half, None)?;
        Ok(())
      },
    )
  }

  #[test]
  fn quarter_audit_uses_consecutive_aligned_rows_and_an_m1_append() {
    for start in [0, 64, 128, 1984] {
      for end in start + 1..=2048 {
        let mut pos = start;
        while pos < end {
          let width = Order::Quarter.next_rows(128, pos - start, end - pos);
          assert_eq!(width, 32);
          assert_eq!(pos % width, 0);
          assert!(pos + width <= 2048);
          pos += width.min(end - pos);
        }
        assert_eq!(pos, end);
        assert_eq!(Order::Quarter.next_rows(1, pos, 1), 1);
      }
    }
  }

  #[test]
  fn adaptive_switches_only_at_aligned_full_blocks() {
    for n in 1..=2048 {
      let order = Order::Adaptive.for_prompt(n);
      let mut pos = 0;
      while pos < n {
        let rows = order.next_rows(128, pos, n - pos);
        assert_eq!(pos % rows, 0);
        assert_eq!(rows == 128, n >= 640 && pos >= 128 && n - pos >= 128);
        assert_eq!(order.next_rows(1, pos, 1), 1);
        pos += rows.min(n - pos);
      }
    }
  }

  #[test]
  fn small_tails_reduce_padding_without_adding_calls() {
    for n in 1..=2048 {
      let old = Order::Adaptive.for_prompt(n);
      let new = Order::AdaptiveSmall.for_prompt(n);
      let mut pos = 0;
      while pos < n {
        let remaining = n - pos;
        let width = new.next_rows(128, pos, remaining);
        let previous = old.next_rows(128, pos, remaining);
        assert_eq!(pos % width, 0);
        assert_eq!(width.min(remaining), previous.min(remaining));
        assert_eq!(
          width,
          match remaining {
            2..=8 => 8,
            9..=16 => 16,
            _ => previous,
          }
        );
        pos += width.min(remaining);
      }
      assert_eq!(new.next_rows(1, n, 1), 1);
    }
  }

  #[test]
  fn fitted_tail_starts_on_an_aligned_boundary() {
    for n in 1..=2048 {
      let mut pos = 0;
      while pos < n {
        let rows = Order::Fit64.next_rows(128, pos, n - pos);
        assert_eq!(pos % rows, 0);
        assert_eq!(
          rows,
          [1, 16, 32, 64]
            .into_iter()
            .find(|&r| r >= (n - pos).min(64))
            .unwrap()
        );
        pos += rows;
      }
    }
  }

  #[test]
  fn narrow_first_is_paired_before_a_wide_block() {
    for n in [1, 45, 63, 64, 65, 127, 128, 129, 192, 257, 451, 513, 1920] {
      for order in [
        Order::HalfFirst,
        Order::HalfLast,
        Order::HalfEnds,
        Order::Half,
      ] {
        let mut pos = 0;
        while pos < n {
          let m = order.next_rows(128, pos, n - pos);
          assert_eq!(pos % m, 0);
          assert_eq!(order.next_rows(1, pos, 1), 1);
          if order == Order::HalfFirst {
            assert_eq!(m, if pos < 128 { 64 } else { 128 });
          }
          pos += m.min(n - pos);
        }
        assert_eq!(pos, n);
      }
    }
  }

  #[test]
  fn tail_changes_only_the_last_single_row_in_prefill() {
    for valid in 1..=ROWS {
      assert_eq!(Order::Pipeline.graph_rows(ROWS, valid), ROWS);
      assert_eq!(
        Order::PipelineTail.graph_rows(ROWS, valid),
        if valid == 1 { 1 } else { ROWS }
      );
    }
    assert_eq!(Order::Serial.graph_rows(1, 1), 1);
  }
}
