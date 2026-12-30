//! Qwen3.5 Prefill pipeline. One worker owns the eight layers on each card.
//! Only prompt rows overlap. The coordinator waits for the final row and all
//! its state updates before invoking the head or sending the next Decode row.

use super::{greedy, Decoder, Layer, Table, TextModel, QWEN_WIDTH};
use crate::graph::Graph;
use crate::qwen4_delta::DeltaTeam;
use crate::runtime::generation::{Generation, GenerationPolicy, Mode, Phase};
use crate::runtime::Result;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::thread;

const CARDS: usize = 4;
const VOCABULARY: u32 = TextModel::Qwen35.vocabulary();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schedule {
  Full,
  Ranged,
  Threaded,
  Pipeline,
  PipelineDelta,
}

impl Schedule {
  fn overlap(self) -> bool {
    matches!(self, Self::Pipeline | Self::PipelineDelta)
  }
}

// Only the diagnostic comparison captures state, after generation timing stops.
// Store FP32 bit patterns to distinguish negative zero and preserve exactness.
#[derive(PartialEq)]
struct Snapshot {
  rows: usize,
  recurrent: Vec<u32>,
  kv: Vec<u16>,
}

impl Snapshot {
  fn capture(decoder: &Decoder<'_>, rows: usize) -> Result<Self> {
    let mut recurrent = Vec::new();
    let mut kv = Vec::new();
    for layer in &decoder.layers {
      if let Layer::Delta { state, .. } = layer {
        let (conv, memory) = state.snapshot()?;
        recurrent.extend(conv.into_iter().chain(memory).map(f32::to_bits));
      }
    }
    for bank in decoder.history.iter().flatten() {
      if bank.cache.occupied() != rows {
        return Err("Unexpected populated KV length".into());
      }
      let (keys, values, mask) = bank.cache.inputs()?;
      kv.extend_from_slice(keys);
      kv.extend_from_slice(values);
      kv.extend_from_slice(mask);
    }
    Ok(Self {
      rows,
      recurrent,
      kv,
    })
  }
}

enum Message {
  SaveState,
  CheckState,
  Reset,
  Row {
    position: usize,
    hidden: Vec<u16>,
    phase: Phase,
    schedule: Schedule,
    last: bool,
  },
}

pub struct QwenPipeline<'a> {
  capacity: usize,
  embeddings: Table,
  heads: [&'a Graph; CARDS],
  input: SyncSender<Message>,
  output: Receiver<Message>,
}

fn worker(
  decoder: &mut Decoder<'_>,
  capacity: usize,
  input: Receiver<Message>,
  output: SyncSender<Message>,
  final_stage: bool,
  team: Option<&DeltaTeam>,
) -> Result<()> {
  let mut next = 0;
  let mut reference = None;
  for mut message in input {
    match &mut message {
      Message::SaveState => {
        reference = Some(Snapshot::capture(decoder, next)?);
      }
      Message::CheckState => {
        let current = Snapshot::capture(decoder, next)?;
        if reference.as_ref().ok_or("Missing pipeline control")? != &current {
          return Err(
            format!(
              "Final state differs at stage starting layer {}",
              decoder.start
            )
            .into(),
          );
        }
      }
      Message::Reset => {
        decoder.reset();
        next = 0;
      }
      Message::Row {
        position,
        hidden,
        phase,
        schedule,
        last,
      } => {
        if *position != next || next >= capacity {
          return Err("Out-of-order pipeline position".into());
        }
        // Only one stage at a time can borrow the team. This is true
        // during serial Prefill and every Decode step.
        let workers = match *schedule {
          Schedule::Threaded => Some(team.ok_or("Missing DeltaNet team")?),
          Schedule::PipelineDelta if *phase == Phase::Decode => {
            Some(team.ok_or("Missing Decode team")?)
          }
          _ => None,
        };
        *hidden = decoder.run(
          std::mem::take(hidden),
          next,
          *schedule != Schedule::Full,
          workers,
          None,
        )?;
        next += 1;
        if final_stage && !*last {
          continue;
        }
      }
    }
    output
      .send(message)
      .map_err(|_| "Pipeline consumer stopped")?;
  }
  Ok(())
}

/// Each stage opens its own contexts, signals readiness, then consumes all
/// messages in order. Closing the first sender drains the chain on any exit.
pub(super) fn with_chain<M: Send, T>(
  stages: usize,
  worker: impl Fn(usize, Receiver<M>, SyncSender<M>, SyncSender<()>) -> Result<()> + Sync,
  run: impl FnOnce(SyncSender<M>, Receiver<M>) -> Result<T>,
) -> Result<T> {
  thread::scope(|scope| {
    let (input, mut output) = sync_channel(1);
    let mut handles = Vec::new();
    let worker = &worker;
    let mut startup_error = None;
    for card in 0..stages {
      let (ready, started) = sync_channel(0);
      let (sender, receiver) = sync_channel(1);
      let handle =
        scope.spawn(move || worker(card, output, sender, ready).map_err(|e| e.to_string()));
      output = receiver;
      if started.recv().is_err() {
        startup_error = Some(match handle.join() {
          Ok(Err(error)) => error,
          Ok(Ok(())) => "Pipeline stage failed before startup".into(),
          Err(_) => "Pipeline setup panicked".into(),
        });
        break;
      }
      handles.push(handle);
    }
    let result = if let Some(error) = startup_error {
      drop((input, output));
      Err(error.into())
    } else {
      run(input, output)
    };
    // A disconnected upstream sender can finish before the failing owner.
    // Collect every execution and release error, including on partial startup.
    let mut errors = Vec::new();
    for (index, handle) in handles.into_iter().enumerate() {
      match handle.join() {
        Ok(Ok(())) => {}
        Ok(Err(error)) => errors.push(format!("stage {index}: {error}")),
        Err(_) => errors.push(format!("stage {index} panicked")),
      }
    }
    if !errors.is_empty() {
      if let Err(error) = result {
        errors.push(error.to_string());
      }
      return Err(errors.join("; ").into());
    }
    result
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn bounded_stages_forward_in_order_and_drain_on_disconnect() {
    let result: Result<Vec<usize>> = with_chain(
      4,
      |card, requests, replies, ready| {
        ready.send(())?;
        for row in requests {
          replies.send(row * 10 + card)?;
        }
        Ok(())
      },
      |tx, rx| {
        tx.send(5)?;
        tx.send(6)?;
        drop(tx);
        Ok(rx.into_iter().collect())
      },
    );
    assert_eq!(result.unwrap(), [50123, 60123]);
  }

  #[test]
  fn a_failed_stage_during_startup_does_not_launch_a_request() {
    let result: Result<()> = with_chain(
      3,
      |card, requests: Receiver<usize>, _, ready| {
        if card == 1 {
          return Err("stage unavailable".into());
        }
        ready.send(())?;
        assert!(requests.recv().is_err());
        Ok(())
      },
      |_, _| panic!("incomplete chain"),
    );
    assert_eq!(result.unwrap_err().to_string(), "stage unavailable");
  }

  #[test]
  fn all_owner_failures_survive_a_disconnection() {
    let result: Result<()> = with_chain(
      2,
      |index, input: Receiver<()>, _, ready| {
        ready.send(())?;
        let _ = input.recv();
        let error = if index == 0 {
          "upstream release"
        } else {
          "downstream run"
        };
        Err(error.into())
      },
      |_, _| Err("coordinator failed".into()),
    );
    let error = result.unwrap_err().to_string();
    for cause in ["upstream release", "downstream run", "coordinator failed"] {
      assert!(error.contains(cause));
    }
  }
}

impl<'a> QwenPipeline<'a> {
  /// Open stages in order. SDK handles must be created, used and released
  /// on their owner thread, including when a downstream worker fails.
  pub fn with_stages<T>(
    root: &Path,
    capacity: usize,
    heads: [&'a Graph; CARDS],
    open: impl Fn(usize) -> Result<BTreeMap<String, Graph>> + Sync,
    team: Option<&DeltaTeam>,
    run: impl FnOnce(&mut Self) -> Result<T>,
  ) -> Result<T> {
    if !matches!(capacity, 128 | 512 | 1024 | 2048) {
      return Err("Expected C128, C512, C1024 or C2048 for Qwen3.5-9B".into());
    }
    let embeddings = Table::open(
      &root.join("tables/embed_tokens.bf16"),
      QWEN_WIDTH,
      VOCABULARY,
      1.,
    )?;
    with_chain(
      CARDS,
      |card, input, output, ready| {
        let graphs = open(card)?;
        let mut decoder = Decoder::load(
          root,
          TextModel::Qwen35,
          capacity,
          card * 8..card * 8 + 8,
          |name| {
            graphs
              .get(name)
              .ok_or_else(|| format!("Missing stage graph {name}").into())
          },
        )?;
        ready.send(()).map_err(|_| "Coordinator stopped")?;
        let result = worker(
          &mut decoder,
          capacity,
          input,
          output,
          card + 1 == CARDS,
          team,
        );
        drop(decoder);
        for graph in graphs.into_values() {
          graph.close()?;
        }
        result
      },
      |input, output| {
        run(&mut Self {
          capacity,
          embeddings,
          heads,
          input,
          output,
        })
      },
    )
  }

  /// A comparison can keep graphs open across different prompts. Replace the
  /// reference after each prompt's control, and keep it through schedule resets.
  pub fn save_state(&mut self) -> Result<()> {
    self
      .input
      .send(Message::SaveState)
      .map_err(|_| "Pipeline state save failed")?;
    if !matches!(self.output.recv()?, Message::SaveState) {
      return Err("Missing state save acknowledgement".into());
    }
    Ok(())
  }

  pub fn check_state(&mut self) -> Result<()> {
    self
      .input
      .send(Message::CheckState)
      .map_err(|_| "Pipeline state check failed")?;
    if !matches!(self.output.recv()?, Message::CheckState) {
      return Err("Missing state acknowledgement".into());
    }
    Ok(())
  }

  pub fn generate(
    &mut self,
    ids: &[u32],
    stop: &[u32],
    limit: usize,
    schedule: Schedule,
  ) -> Result<Generation> {
    let policy = GenerationPolicy::new(VOCABULARY, stop, self.capacity)?;
    policy.validate(ids, Mode::Generate(limit))?;
    self
      .input
      .send(Message::Reset)
      .map_err(|_| "Pipeline reset failed")?;
    if !matches!(self.output.recv()?, Message::Reset) {
      return Err("Missing pipeline reset acknowledgement".into());
    }
    policy.run(ids, Mode::Generate(limit), 0, |tokens, start, phase| {
      let mut final_hidden = None;
      for (index, &token) in tokens.iter().enumerate() {
        // In serial controls, always wait for the last stage before
        // injecting another row. All arms keep the same graphs and channels.
        let last = !schedule.overlap() || index + 1 == tokens.len();
        let position = start + index;
        self
          .input
          .send(Message::Row {
            position,
            hidden: self.embeddings.lookup(token)?,
            phase,
            schedule,
            last,
          })
          .map_err(|_| "Pipeline input disconnected")?;
        if last {
          match self.output.recv()? {
            Message::Row {
              position: received,
              hidden,
              last: true,
              ..
            } if received == position => final_hidden = Some(hidden),
            _ => return Err("Unexpected pipeline output".into()),
          }
        }
      }
      Ok(Some(greedy(
        TextModel::Qwen35,
        self.heads,
        &final_hidden.ok_or("Missing final row")?,
      )?))
    })
  }
}
