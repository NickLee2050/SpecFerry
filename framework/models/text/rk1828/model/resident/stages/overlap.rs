//! Keep every graph on its creator thread. The card still executes one layer at a time.
//! A second context may finish KV transfers while the next consumes checked hidden rows.
use super::super::Hidden;
use super::{
  Block, BlockTrace, Capture, Deployment, Detail, Layer, Message, Owner, Result, Rotary, H,
};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::{
  atomic::{AtomicBool, Ordering},
  mpsc::{channel, Receiver, Sender, SyncSender},
  RwLock,
};
use std::thread::{self, ScopedJoinHandle};
use std::time::Instant;

pub(super) struct Stage<'a> {
  pub deployment: &'a Deployment<'a>,
  pub owners: &'a [Owner],
  pub card: usize,
  pub phase_times: bool,
  pub local: &'a Rotary,
  pub global: &'a Rotary,
}

enum Command {
  Reset,
  Step {
    hidden: Vec<u16>,
    trace: Option<PathBuf>,
    position: usize,
    valid: usize,
    narrow_end: usize,
    relay: bool,
    overlap: bool,
    next_wide: bool,
  },
}

struct Span {
  begin: Instant,
  sent: Option<Instant>,
  end: Instant,
}

impl Span {
  fn record(&self, detail: &mut Detail, next: Option<&Self>) {
    if let Some(sent) = self.sent {
      detail.after_handoff = (self.end - sent).as_micros();
      if let Some(next) = next {
        let begin = sent.max(next.begin);
        let end = self.end.min(next.sent.unwrap_or(next.end));
        detail.concurrent = end.saturating_duration_since(begin).as_micros();
      }
    }
  }
}

#[derive(Default)]
struct Completion {
  parts: [u128; 7],
  irregular: usize,
  detail: Option<Detail>,
  span: Option<Span>,
}

#[derive(Default)]
struct Card {
  cancelled: AtomicBool,
  active: RwLock<()>,
}

struct Worker<'scope> {
  commands: Sender<Command>,
  hidden: Receiver<Vec<u16>>,
  done: Receiver<Completion>,
  thread: ScopedJoinHandle<'scope, std::result::Result<(), String>>,
}

struct Service<'a> {
  index: usize,
  owner: Owner,
  rope: &'a Rotary,
  card: &'a Card,
  requests: Receiver<Command>,
  hidden: Sender<Vec<u16>>,
  done: Sender<Completion>,
}

impl Service<'_> {
  fn serve(&self, layer: &mut Layer) -> Result<()> {
    self.done.send(Completion::default())?;
    for command in &self.requests {
      // Never wait for a command or a peer while this shared guard is held. Replies fit
      // in the one outstanding request per layer and use nonblocking channel sends.
      let _active = self.card.active.read().map_err(|_| "MoE owner failed")?;
      if self.card.cancelled.load(Ordering::Acquire) {
        return Err("MoE card cancelled".into());
      }
      let Command::Step {
        mut hidden,
        trace,
        position,
        valid,
        narrow_end,
        relay,
        overlap,
        next_wide,
      } = command
      else {
        layer.reset(self.rope.width)?;
        self.done.send(Completion::default())?;
        continue;
      };
      let begin = layer.detail.as_ref().map(|_| Instant::now());
      let rows = hidden.len() / H;
      let before = layer.irregular_rows;
      layer.borrow = self.owner.core(rows) == 0 && (!relay || rows == 1);
      layer.narrow_end = narrow_end;
      let capture = trace.as_deref().map(|directory| {
        Capture::Stages(BlockTrace {
          directory,
          layer: self.index,
        })
      });
      let mut sent = None;
      if overlap {
        if !self.owner.supports_wide(rows) || relay {
          return Err("Only full pipeline blocks support early KV transfer".into());
        }
        let output = Hidden::Forward {
          data: &mut hidden,
          sender: &self.hidden,
          sent: &mut sent,
        };
        layer.execute(output, self.rope, position, valid, capture, None)?;
        if next_wide {
          layer.prepare_wide(self.rope.width)?;
        }
      } else {
        layer.step(&mut hidden, self.rope, position, valid, capture, None)?;
        self.hidden.send(hidden)?;
      }
      self.done.send(Completion {
        parts: layer.timings,
        irregular: layer.irregular_rows - before,
        detail: layer.detail,
        span: begin.map(|begin| Span {
          begin,
          sent,
          end: Instant::now(),
        }),
      })?;
    }
    Ok(())
  }

  fn run(self, mut layer: Layer) -> std::result::Result<(), String> {
    // On failure or panic, retain ownership until the other active call has returned.
    let result = catch_unwind(AssertUnwindSafe(|| self.serve(&mut layer)))
      .unwrap_or_else(|_| Err("MoE owner panicked".into()));
    if result.is_err() {
      self.card.cancelled.store(true, Ordering::Release);
    }
    let _exclusive = self.card.active.write().unwrap_or_else(|e| e.into_inner());
    let errors = [result, layer.ffn.close(), layer.attention.close()]
      .into_iter()
      .filter_map(|result| result.err().map(|e| e.to_string()))
      .collect::<Vec<_>>();
    if !errors.is_empty() {
      return Err(format!("MoE layer {}: {}", self.index, errors.join(", ")));
    }
    Ok(())
  }
}

fn forward(block: &mut Block, workers: &[Worker<'_>]) -> Result<()> {
  let mut reports = Vec::with_capacity(workers.len());
  for (i, worker) in workers.iter().enumerate() {
    worker.commands.send(Command::Step {
      hidden: std::mem::take(&mut block.hidden),
      trace: block.trace.clone(),
      position: block.position,
      valid: block.valid,
      narrow_end: block.narrow_end,
      relay: block.relay,
      overlap: block.overlap,
      next_wide: block.next_wide,
    })?;
    block.hidden = worker.hidden.recv()?;
    // Bound outstanding history work to the previous layer and this one. No result
    // crosses the card boundary until every layer reports successful completion.
    if i > 0 {
      reports.push(workers[i - 1].done.recv()?);
    }
  }
  reports.push(workers.last().ok_or("Empty MoE stage")?.done.recv()?);
  for (i, report) in reports.iter().enumerate() {
    block.irregular += report.irregular;
    for (total, part) in block.parts.iter_mut().zip(report.parts) {
      *total += part;
    }
    if let (Some(span), Some(mut detail)) = (&report.span, report.detail) {
      span.record(
        &mut detail,
        reports.get(i + 1).and_then(|r| r.span.as_ref()),
      );
      block.layers.push(detail);
    }
  }
  Ok(())
}

impl Stage<'_> {
  pub(super) fn run(
    &self,
    rx: Receiver<Message>,
    tx: SyncSender<Message>,
    ready: SyncSender<()>,
  ) -> Result<()> {
    let card = Card::default();
    thread::scope(|scope| {
      let mut workers = Vec::new();
      let mut finish = false;
      let result = (|| -> Result<()> {
        for (index, &owner) in self.owners.iter().enumerate() {
          if owner.card != self.card {
            continue;
          }
          let rope = if index % 6 == 5 {
            self.global
          } else {
            self.local
          };
          let (commands, requests) = channel();
          let (out, hidden) = channel();
          let (reply, done) = channel();
          let service = Service {
            index,
            owner,
            rope,
            card: &card,
            requests,
            hidden: out,
            done: reply,
          };
          let thread = thread::Builder::new().spawn_scoped(scope, move || {
            let mut layer = self
              .deployment
              .layer(index, owner, rope.width, false)
              .map_err(|e| e.to_string())?;
            layer.detail = self.phase_times.then(Detail::default);
            service.run(layer)
          })?;
          workers.push(Worker {
            commands,
            hidden,
            done,
            thread,
          });
          // Preserve the original serial load order and its measured memory budget.
          workers.last().unwrap().done.recv()?;
        }
        ready.send(())?;
        for mut message in rx {
          match &mut message {
            Message::Reset => {
              for worker in &workers {
                worker.commands.send(Command::Reset)?;
                worker.done.recv()?;
              }
            }
            Message::Data(block) => {
              let begin = block.start.elapsed().as_micros() as u64;
              forward(block, &workers)?;
              block.stages[self.card] = (begin, block.start.elapsed().as_micros() as u64);
            }
            Message::Finish => {
              finish = true;
              break;
            }
          }
          tx.send(message).map_err(|_| "MoE consumer stopped")?;
        }
        Ok(())
      })();
      if result.is_err() {
        card.cancelled.store(true, Ordering::Release);
      }
      let mut errors = Vec::new();
      for worker in workers {
        drop(worker.commands);
        if let Err(error) = worker
          .thread
          .join()
          .unwrap_or_else(|_| Err("MoE panic".into()))
        {
          errors.push(error);
        }
      }
      if !errors.is_empty() {
        return Err(errors.join(", ").into());
      }
      result?;
      if finish {
        tx.send(Message::Finish)
          .map_err(|_| "Missing MoE shutdown receiver")?;
      }
      Ok(())
    })
  }
}

#[cfg(test)]
mod tests {
  use super::super::M;
  use super::*;
  use std::time::Duration;

  #[test]
  fn handoff_checks_output_and_preserves_only_audit_copies() -> Result<()> {
    let (sender, receiver) = channel();
    for capture in [true, false] {
      let mut data = vec![0x3c00, 0x8000];
      let mut sent = None;
      let mut hidden = Hidden::Forward {
        data: &mut data,
        sender: &sender,
        sent: &mut sent,
      };
      assert!(hidden.forward(capture)?);
      assert_eq!(receiver.recv()?, [0x3c00, 0x8000]);
      assert_eq!(!data.is_empty(), capture);
      assert!(sent.is_some());
    }
    let mut data = vec![0x7c00];
    let mut sent = None;
    let mut hidden = Hidden::Forward {
      data: &mut data,
      sender: &sender,
      sent: &mut sent,
    };
    assert!(hidden.forward(false).is_err());
    assert!(receiver.try_recv().is_err());
    assert!(sent.is_none());
    Ok(())
  }

  #[test]
  fn downstream_runs_before_commit_but_the_card_waits_for_success() {
    for fail in [false, true] {
      thread::scope(|scope| {
        let (signal, wait) = channel();
        let mut workers = Vec::new();
        let mut wait = Some(wait);
        for i in 0..2 {
          let (commands, requests) = channel();
          let (out, hidden) = channel();
          let (reply, done) = channel();
          let wait = wait.take();
          let signal = signal.clone();
          let thread = scope.spawn(move || {
            let Command::Step { mut hidden, .. } = requests.recv().unwrap() else {
              panic!("Expected data")
            };
            hidden[0] += 1;
            out.send(hidden).unwrap();
            if let Some(wait) = wait {
              wait.recv_timeout(Duration::from_secs(2)).unwrap();
              if fail {
                return Err("KV failed after handoff".to_string());
              }
            } else {
              signal.send(()).unwrap();
            }
            reply.send(Completion::default()).unwrap();
            Ok(())
          });
          workers.push(Worker {
            commands,
            hidden,
            done,
            thread,
          });
          assert_eq!(workers.len(), i + 1);
        }
        let mut block = Block {
          start: Instant::now(),
          position: 0,
          valid: M,
          hidden: vec![0; M * H],
          trace: None,
          relay: false,
          irregular: 0,
          stages: [(0, 0); 4],
          parts: [0; 7],
          narrow_end: 0,
          layers: Vec::new(),
          overlap: true,
          next_wide: true,
        };
        assert_eq!(forward(&mut block, &workers).is_err(), fail);
        assert_eq!(block.hidden[0], 2);
        for (i, worker) in workers.into_iter().enumerate() {
          assert_eq!(worker.thread.join().unwrap().is_err(), fail && i == 0);
        }
      });
    }
  }
}
