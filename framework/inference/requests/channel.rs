//! Private, synchronous request boundaries. Only the controller creates
//! prompts. The board runner never parses shell commands or opens a server.
use crate::generation::{GenerationPolicy, Mode};
use std::{
  io::{self, BufRead, BufReader, Error, Read, Write},
  os::unix::net::UnixStream,
  time::Duration,
};

pub struct Channel(BufReader<UnixStream>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HistoryMode {
  /// Start an independent conversation, even if an earlier prompt matches.
  Reset,
  /// Extend the previous turn only when its token sequence still matches.
  Retain,
  /// Recompute the complete prompt from the start.
  Recompute,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Step {
  pub slot: usize,
  pub cap: usize,
  pub mode: String,
  pub prime: usize,
  pub trace: bool,
  pub snapshot: bool,
  pub input: Vec<u32>,
}

impl Step {
  /// Check a one-based slot against the declared batch before touching model state.
  /// The adapter supplies its zero-based limit lookup and validates optional features.
  pub fn validate(
    &self,
    last: usize,
    prompts: &[Vec<u32>],
    limit: impl FnOnce(usize) -> Option<usize>,
    policy: GenerationPolicy<'_>,
  ) -> crate::Result<HistoryMode> {
    if self.slot <= last || self.slot > prompts.len() {
      return Err("Expected a later slot in the declared batch".into());
    }
    let index = self.slot - 1;
    let cap = limit(index).ok_or("Unavailable request slot")?;
    policy.validate(&self.input, Mode::Generate(self.cap))?;
    // A supervised request must fit the entire cap, including its last prediction.
    if self.cap > cap
      || self.cap > policy.capacity() - self.input.len()
      || self.prime >= self.input.len()
    {
      return Err("Invalid request cap or prefix length".into());
    }
    let mode = match self.mode.as_str() {
      "reset" if self.prime == 0 => HistoryMode::Reset,
      "retain" => HistoryMode::Retain,
      "recompute" => HistoryMode::Recompute,
      _ => return Err("Invalid request history mode".into()),
    };
    if mode == HistoryMode::Reset || self.prime > 0 {
      if prompts[index] != self.input {
        return Err("Unexpected independent input".into());
      }
    } else if last == 0 || last != index {
      return Err("Continuation requires the preceding turn".into());
    }
    Ok(mode)
  }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Completed {
  pub slot: usize,
  pub stop: String,
  pub first: f64,
  pub wall: f64,
  pub reused: usize,
  pub singles: usize,
  pub ids: Vec<u32>,
}

fn invalid() -> Error {
  Error::new(io::ErrorKind::InvalidData, "Invalid request boundary")
}

fn ids(items: &[u32]) -> String {
  items
    .iter()
    .map(u32::to_string)
    .collect::<Vec<_>>()
    .join(" ")
}

impl Channel {
  pub fn new(stream: UnixStream) -> Self {
    Self(BufReader::new(stream))
  }

  pub fn timeout(&self, budget: Duration) -> io::Result<()> {
    self.0.get_ref().set_read_timeout(Some(budget))?;
    self.0.get_ref().set_write_timeout(Some(budget))
  }

  fn line(&mut self) -> io::Result<String> {
    let mut line = String::new();
    self.0.by_ref().take(65536).read_line(&mut line)?;
    if !line.ends_with('\n') {
      return Err(Error::new(
        io::ErrorKind::UnexpectedEof,
        "Incomplete controller message",
      ));
    }
    Ok(line)
  }

  pub fn ready(&mut self, remaining: Duration) -> io::Result<()> {
    writeln!(self.0.get_mut(), "READY {}", remaining.as_millis())
  }

  pub fn wait_ready(&mut self) -> io::Result<Duration> {
    let msg = self.line()?;
    let n = msg.trim().strip_prefix("READY ").ok_or_else(invalid)?;
    Ok(Duration::from_millis(n.parse().map_err(|_| invalid())?))
  }

  pub fn send(&mut self, step: &Step) -> io::Result<()> {
    writeln!(
      self.0.get_mut(),
      "RUN {} {} {} {} {} {} {}",
      step.slot,
      step.cap,
      step.mode,
      step.prime,
      step.trace,
      step.snapshot,
      ids(&step.input)
    )
  }

  pub fn finish(&mut self) -> io::Result<()> {
    writeln!(self.0.get_mut(), "END")
  }

  pub fn next_step(&mut self) -> io::Result<Option<Step>> {
    let line = self.line()?;
    let tokens: Vec<_> = line.split_ascii_whitespace().collect();
    match tokens.as_slice() {
      ["END"] => Ok(None),
      ["RUN", slot, cap, mode, prime, trace, snapshot, input @ ..] if !input.is_empty() => {
        Ok(Some(Step {
          slot: slot.parse().map_err(|_| invalid())?,
          cap: cap.parse().map_err(|_| invalid())?,
          mode: mode.to_string(),
          prime: prime.parse().map_err(|_| invalid())?,
          trace: trace.parse().map_err(|_| invalid())?,
          snapshot: snapshot.parse().map_err(|_| invalid())?,
          input: input
            .iter()
            .map(|v| v.parse().map_err(|_| invalid()))
            .collect::<io::Result<_>>()?,
        }))
      }
      _ => Err(invalid()),
    }
  }

  pub fn completed(&mut self, d: &Completed) -> io::Result<()> {
    writeln!(
      self.0.get_mut(),
      "DONE {} {} {} {} {} {} {}",
      d.slot,
      d.stop,
      d.first,
      d.wall,
      d.reused,
      d.singles,
      ids(&d.ids)
    )
  }

  pub fn receive(&mut self, step: &Step) -> io::Result<Completed> {
    let line = self.line()?;
    let tokens: Vec<_> = line.split_ascii_whitespace().collect();
    let ["DONE", slot, stop, first, wall, reused, singles, output @ ..] = tokens.as_slice() else {
      return Err(invalid());
    };
    let d = Completed {
      slot: slot.parse().map_err(|_| invalid())?,
      stop: stop.to_string(),
      first: first.parse().map_err(|_| invalid())?,
      wall: wall.parse().map_err(|_| invalid())?,
      reused: reused.parse().map_err(|_| invalid())?,
      singles: singles.parse().map_err(|_| invalid())?,
      ids: output
        .iter()
        .map(|v| v.parse().map_err(|_| invalid()))
        .collect::<io::Result<_>>()?,
    };
    if d.slot != step.slot
      || output.is_empty()
      || output.len() > step.cap
      || !matches!(*stop, "max_new_tokens" | "eos")
      || *stop == "max_new_tokens" && output.len() != step.cap
      || !d.first.is_finite()
      || !d.wall.is_finite()
      || d.first <= 0.
      || d.first > d.wall
      || output.len() > 1 && d.first == d.wall
      || d.reused >= step.input.len()
      || d.singles > step.input.len() - d.reused
    {
      return Err(invalid());
    }
    Ok(d)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn supervised_steps_obey_the_declared_slots_and_package_limits() {
    let prompts = [vec![1], vec![1, 2], vec![3]];
    let policy = GenerationPolicy::new(8, &[7], 6).unwrap();
    let validate =
      |step: &Step, last| step.validate(last, &prompts, |i| [None, Some(4), Some(4)][i], policy);
    let mut step = Step {
      slot: 2,
      cap: 4,
      mode: "reset".into(),
      prime: 0,
      trace: false,
      snapshot: false,
      input: vec![1, 2],
    };
    assert_eq!(validate(&step, 0).unwrap(), HistoryMode::Reset);
    assert!(validate(&step, 2).is_err());
    for slot in [0, 1, 4] {
      step.slot = slot;
      assert!(validate(&step, 0).is_err());
    }
    step.slot = 2;
    step.mode = "retain".into();
    assert!(validate(&step, 0).is_err());
    step.prime = 1;
    assert_eq!(validate(&step, 0).unwrap(), HistoryMode::Retain);
    step.input[0] = 3;
    assert!(validate(&step, 0).is_err());
    step.mode = "recompute".into();
    step.prime = 0;
    assert_eq!(validate(&step, 1).unwrap(), HistoryMode::Recompute);
    for cap in [0, 5, usize::MAX] {
      step.cap = cap;
      assert!(validate(&step, 1).is_err());
    }
    step.cap = 4;
    step.input.push(1);
    assert!(validate(&step, 1).is_err());
    step.cap = 3;
    step.input[0] = 8;
    assert!(validate(&step, 1).is_err());
  }

  #[test]
  fn exchange_requires_explicit_end_and_matching_slot() {
    let (a, b) = UnixStream::pair().unwrap();
    let (mut host, mut worker) = (Channel::new(a), Channel::new(b));
    let t = Duration::from_secs(15);
    worker.ready(t).unwrap();
    assert_eq!(host.wait_ready().unwrap(), t);
    let step = Step {
      slot: 2,
      cap: 2,
      mode: "reset".into(),
      prime: 0,
      trace: false,
      snapshot: true,
      input: vec![10, 11],
    };
    host.send(&step).unwrap();
    assert_eq!(worker.next_step().unwrap().unwrap(), step);
    let mut done = Completed {
      slot: 2,
      stop: "eos".into(),
      first: 1.,
      wall: 1.,
      reused: 0,
      singles: 0,
      ids: vec![99],
    };
    worker.completed(&done).unwrap();
    assert_eq!(host.receive(&step).unwrap(), done);
    done.slot = 1;
    worker.completed(&done).unwrap();
    assert!(host.receive(&step).is_err());
    host.finish().unwrap();
    assert!(worker.next_step().unwrap().is_none());
    drop(host);
    assert!(worker.next_step().is_err());
  }
}
