//! Each owner submits a layer of independent head shards. Idle workers may
//! take the next layer as soon as all four shards have been assigned.
//! Only the owner touches device buffers.
use super::{mpsc, thread, Arc, JoinHandle, Mutex, Task, SHARDS};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone)]
struct Group {
  task: Task,
  downstream: Option<usize>,
  reply: mpsc::Sender<Result<(), String>>,
}

struct Queue {
  input: mpsc::Receiver<Group>,
  pending: VecDeque<Group>,
  next_shard: usize,
  deferred: bool,
}

impl Queue {
  fn new(input: mpsc::Receiver<Group>) -> Self {
    Self {
      input,
      pending: VecDeque::new(),
      next_shard: 0,
      deferred: false,
    }
  }

  // Choose once per layer. Never split an in-progress group to serve another
  // card. An older group may be overtaken at most once before it runs.
  fn next(&mut self, waiting: &AtomicUsize) -> Option<(Group, usize, bool, bool)> {
    if self.pending.is_empty() {
      self.pending.push_back(self.input.recv().ok()?);
    }
    let shard = self.next_shard;
    let mut urgent = false;
    let mut promoted = false;
    if shard == 0 && self.pending[0].downstream.is_some() {
      self.pending.extend(self.input.try_iter());
      // An idle flag is only a scheduling hint. The stage channels still
      // enforce all graph and state dependencies.
      let idle = waiting.load(Ordering::Relaxed);
      let blocked = |g: &Group| g.downstream.is_some_and(|id| idle & (1 << id) != 0);
      if !self.deferred && !blocked(&self.pending[0]) {
        if let Some(index) = self.pending.iter().position(blocked) {
          let next = self.pending.remove(index)?;
          self.pending.push_front(next);
          promoted = true;
        }
      }
      self.deferred = promoted;
      urgent = blocked(&self.pending[0]);
    }
    self.next_shard = (shard + 1) % SHARDS;
    let group = if self.next_shard == 0 {
      self.pending.pop_front()?
    } else {
      self.pending[0].clone()
    };
    Some((group, shard, urgent, promoted))
  }
}

pub(crate) struct DispatchPool {
  send: Option<mpsc::Sender<Group>>,
  workers: Vec<JoinHandle<()>>,
  waiting: Arc<AtomicUsize>,
}

impl DispatchPool {
  pub(crate) fn new() -> Result<Arc<Self>, String> {
    // At most one outstanding group per stage, with private replies.
    let (send, receive) = mpsc::channel();
    let receive = Arc::new(Mutex::new(Queue::new(receive)));
    let mut pool = Self {
      send: Some(send),
      workers: Vec::with_capacity(SHARDS),
      waiting: Arc::default(),
    };
    for _ in 0..SHARDS {
      let input = receive.clone();
      let waiting = pool.waiting.clone();
      let worker = thread::Builder::new()
        .spawn(move || loop {
          let work = match input.lock() {
            Ok(mut queue) => queue.next(&waiting),
            Err(_) => return,
          };
          let Some((group, shard, urgent, promoted)) = work else {
            return;
          };
          let Group { task, reply, .. } = group;
          let result = task.run(shard, SHARDS).and_then(|()| {
            if urgent {
              if let Some(block) = task.block.as_ref().filter(|b| b.timing.is_some()) {
                let mut times = block.times()?;
                times.downstream_waiting += 1;
                times.promoted += usize::from(promoted);
              }
            }
            Ok(())
          });
          // The owner may reuse a block only after all four references drop.
          drop(task);
          let _ = reply.send(result);
        })
        .map_err(|err| err.to_string())?;
      pool.workers.push(worker);
    }
    Ok(Arc::new(pool))
  }

  pub(crate) fn waiting_for_input(&self, stage: usize, waiting: bool) {
    let bit = 1 << stage;
    if waiting {
      self.waiting.fetch_or(bit, Ordering::Relaxed);
    } else {
      self.waiting.fetch_and(!bit, Ordering::Relaxed);
    }
  }

  pub(super) fn run(
    &self,
    task: Task,
    downstream: Option<usize>,
    during: Option<&mut dyn FnMut() -> Result<(), String>>,
  ) -> Result<(), String> {
    let (reply, answers) = mpsc::channel();
    self
      .send
      .as_ref()
      .ok_or("DeltaNet pool closed")?
      .send(Group {
        task,
        downstream,
        reply,
      })
      .map_err(|_| "DeltaNet pool stopped")?;
    // The graph owner can transfer a disjoint range after submission. Never
    // move the closure into the pool or return while a worker holds its task.
    let mut outcome = match during {
      None => Ok(()),
      Some(owner) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(owner))
        .unwrap_or_else(|_| Err("DeltaNet owner panicked during transfer".into())),
    };
    for _ in 0..SHARDS {
      let answer = answers
        .recv()
        .unwrap_or_else(|_| Err("DeltaNet worker stopped".into()));
      if let Err(error) = answer {
        outcome = Err(match outcome {
          Ok(()) => error,
          Err(previous) => format!("{previous}; {error}"),
        });
      }
    }
    outcome
  }
}

impl Drop for DispatchPool {
  fn drop(&mut self) {
    self.send.take();
    for thread in self.workers.drain(..) {
      let _ = thread.join();
    }
  }
}

#[cfg(test)]
mod tests {
  use super::super::{from_float, BlockKernel, DeltaM1, DeltaTeam, PAIRED, WIDTH};
  use super::*;

  #[test]
  fn priority_moves_whole_groups_and_bounds_the_wait_of_the_oldest() {
    let weights = vec![0.; PAIRED.filter + 2 * PAIRED.heads + WIDTH];
    let layer = DeltaM1::qwen35_9b(&weights).unwrap();
    let (tx, rx) = mpsc::channel();
    let mut queue = Queue::new(rx);
    for id in [1, 2, 3] {
      tx.send(Group {
        task: Task {
          layer: layer.0.clone(),
          block: None,
        },
        downstream: Some(id),
        reply: mpsc::channel().0,
      })
      .unwrap();
    }
    drop(tx);
    let waiting = AtomicUsize::new(1 << 2 | 1 << 3);
    for (id, blocked, moved) in [(2, true, true), (1, false, false), (3, true, false)] {
      for rank in 0..SHARDS {
        let (group, shard, urgent, promoted) = queue.next(&waiting).unwrap();
        assert_eq!(group.downstream, Some(id));
        assert_eq!(shard, rank);
        assert_eq!(urgent, rank == 0 && blocked);
        assert_eq!(promoted, rank == 0 && moved);
      }
    }
    assert!(queue.next(&waiting).is_none());
  }

  #[test]
  fn shared_dispatch_preserves_each_stages_outputs_and_state_bits() {
    let pool = DispatchPool::new().unwrap();
    pool.waiting_for_input(2, true);
    thread::scope(|scope| {
      for stage in 0..4 {
        let pool = pool.clone();
        scope.spawn(move || {
          let value = |i| (((i * 31 + stage) % 139) as f32 - 69.) / 128.;
          let weights = (0..PAIRED.filter + 2 * PAIRED.heads + WIDTH)
            .map(value)
            .collect::<Vec<_>>();
          let mut expected = DeltaM1::qwen35_9b(&weights).unwrap();
          let mut actual = DeltaM1::qwen35_9b(&weights).unwrap();
          let input = (0..11 * PAIRED.projection)
            .map(|i| from_float(value(i)))
            .collect::<Vec<_>>();
          let mut team = DeltaTeam::for_decode(4).unwrap().unwrap();
          if cfg!(target_arch = "aarch64") {
            team.set_block_kernel(BlockKernel::Rows8).unwrap();
          }
          for rows in [11, 3] {
            let input = &input[..rows * PAIRED.projection];
            let mut left = vec![0; rows * PAIRED.value];
            let mut right = left.clone();
            team.shared = None;
            team.advance_rows(&mut expected, input, &mut left).unwrap();
            team.shared = Some(pool.clone());
            team.downstream = (rows == 3).then_some(stage + 1);
            let trace = cfg!(all(target_os = "linux", target_pointer_width = "64"));
            if trace {
              team.begin_block_timing().unwrap();
            }
            team.advance_rows(&mut actual, input, &mut right).unwrap();
            if trace {
              let times = team.end_block_timing().unwrap();
              assert_eq!(times.calls, 1);
              assert_eq!(
                times.downstream_waiting,
                usize::from(stage == 1 && rows == 3)
              );
              assert!(times.promoted <= times.downstream_waiting);
              let [(queued, first, last)] = times.dispatches[..] else {
                panic!("missing dispatch");
              };
              assert!(queued <= first && first <= last);
              assert!(times.pending + times.wait <= times.wall);
              assert!(times.recur_cpu + times.convert_cpu <= times.cpu);
            }
            assert!(left == right);
            let (taps, state) = expected.snapshot().unwrap();
            let (a, b) = actual.snapshot().unwrap();
            assert!(taps
              .iter()
              .chain(&state)
              .map(|x| x.to_bits())
              .eq(a.iter().chain(&b).map(|x| x.to_bits())));
          }
        });
      }
    });
    pool.waiting_for_input(2, false);
  }
}
