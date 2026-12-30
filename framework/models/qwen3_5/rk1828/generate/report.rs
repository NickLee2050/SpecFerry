use super::{Options, Result};
use crate::runtime::{generation::Generation, tensor::save_results};
use crate::timing::Counter;
use std::fmt::Write;
use std::path::Path;
use std::time::{Duration, Instant};

pub(super) enum Region {
  Embedding,
  Upload,
  Decoder,
  Handoff,
  Head,
}

pub(super) struct Profile {
  enabled: bool,
  counters: [Counter; 5],
}

impl Profile {
  pub(super) fn new(enabled: bool) -> Self {
    Self {
      enabled,
      counters: [Counter::default(); 5],
    }
  }

  pub(super) fn measure<T>(
    &mut self,
    region: Region,
    work: impl FnOnce() -> Result<T>,
  ) -> Result<T> {
    if !self.enabled {
      return work();
    }
    let start = Instant::now();
    let value = work()?;
    let counter = &mut self.counters[region as usize];
    counter.elapsed += start.elapsed();
    counter.calls += 1;
    Ok(value)
  }

  fn append(&self, data: &mut String, phase: &str) -> Result<()> {
    let names = ["embedding", "upload", "decoder", "handoff", "head"];
    write!(data, r#","{phase}_profile":{{"#)?;
    for (i, counter) in self.counters.iter().enumerate() {
      if i != 0 {
        data.push(',');
      }
      write!(
        data,
        r#""{}":{{"calls":{},"seconds":{}}}"#,
        names[i],
        counter.calls,
        counter.elapsed.as_secs_f64()
      )?;
    }
    data.push('}');
    Ok(())
  }
}

#[test]
fn profiling_executes_each_operation_once_and_counts_enabled_calls_only() {
  let mut executed = 0;
  for enabled in [false, true] {
    let mut profile = Profile::new(enabled);
    let value = profile
      .measure(Region::Head, || {
        executed += 1;
        Ok(42)
      })
      .unwrap();
    assert_eq!(value, 42);
    assert_eq!(
      profile.counters[Region::Head as usize].calls,
      usize::from(enabled)
    );
    assert_eq!(profile.counters[Region::Decoder as usize].calls, 0);
  }
  assert_eq!(executed, 2);
}

pub(super) struct Request {
  pub(super) input: usize,
  pub(super) result: Generation,
  pub(super) preparation: Duration,
  pub(super) prefill_end: Instant,
  pub(super) predictions: Vec<Instant>,
  pub(super) prefill: Profile,
  pub(super) decode: Profile,
}

impl Request {
  pub(super) fn write(
    self,
    destination: &Path,
    options: &Options<'_>,
    request: usize,
    repeat: usize,
  ) -> Result<()> {
    let input = self.input;
    let reset = self.preparation.as_secs_f64();
    let prefill = (self.prefill_end - self.result.started_at).as_secs_f64();
    let first = (self.predictions[0] - self.result.started_at).as_secs_f64();
    let wall = self.result.wall.as_secs_f64();
    let times: Vec<_> = self
      .predictions
      .windows(2)
      .map(|pair| (pair[1] - pair[0]).as_secs_f64())
      .collect();
    let measurement = super::super::Measurement {
      input,
      ids: &self.result.ids,
      stop: self.result.stop_reason.label(),
      reset,
      prefill,
      first,
      wall,
      times: &times,
    };
    let mut data = format!(
      r#"{{"input_tokens":{input},"max_new_tokens":{},"context_capacity":{}"#,
      options.maximum, options.capacity
    );
    measurement.append(&mut data)?;
    if options.profile {
      self.prefill.append(&mut data, "prefill")?;
      self.decode.append(&mut data, "decode")?;
    }
    data.push_str("}\n");
    save_results(&destination.join("generation.json"), data.as_bytes())?;
    if options.independent {
      print!("{}", measurement.record(request, repeat)?);
    }
    Ok(())
  }
}
