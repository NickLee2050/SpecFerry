use super::graphs::{Deployment, Graphs};
use super::{deployment, Diagnostic, Measurement, Mode, Result, CAP, MODES};
use crate::runtime::{generation::PredictionBudget, tensor::save_results};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write;
use std::time::Instant;

impl Diagnostic<'_> {
  fn check_reference(&self, budget: PredictionBudget<'_>) -> Result<()> {
    let first = self
      .expected
      .first()
      .ok_or("Mixed diagnostics require a reference token sequence")?;
    if self.frozen && budget.stop_reason(*first, 1).is_some() {
      return Err("Frozen state replay requires at least one Decode interval".into());
    }
    if self.expected.len() < budget.limit
      && !self
        .expected
        .iter()
        .any(|id| self.request.stops.contains(id))
    {
      return Err("Reference ends before the requested generation limit".into());
    }
    Ok(())
  }

  fn check(&self, index: usize, token: u32) -> Result<()> {
    if self.expected.get(index) != Some(&token) {
      return Err(format!("Reference mismatch at output {index}, observed {token}").into());
    }
    Ok(())
  }
}

#[derive(Default, Clone, Copy)]
struct Timings {
  setup: f64,
  reset: f64,
  prefill: f64,
  first: f64,
  handoff: f64,
  inspection: f64,
  lookup: f64,
  decode: f64,
}

struct Inspector<'a, 'b> {
  options: &'a Diagnostic<'b>,
  allocated: u64,
  budget: PredictionBudget<'a>,
  first: u32,
  predicted: Instant,
  times: Timings,
  transferred: Vec<Vec<u8>>,
  decoded: Vec<Vec<u8>>,
  file: &'a mut File,
}

impl Inspector<'_, '_> {
  fn trial(&mut self, graphs: &mut Graphs<'_>, mode: Mode, capture: bool) -> Result<()> {
    let request = &self.options.request;
    let frozen = self.options.frozen;
    let mut timing = self.times;
    let mut ids = Vec::with_capacity(self.budget.limit);
    let mut intervals = Vec::with_capacity(self.budget.limit - 1);
    ids.push(self.first);
    let mut consumed = request.prompt.len();
    let mut stop = self.budget.stop_reason(self.first, 1);
    if stop.is_none() {
      let start = Instant::now();
      graphs.transfer(mode.order)?;
      timing.handoff = start.elapsed().as_secs_f64();
      let start = Instant::now();
      graphs.inspect()?;
      if frozen {
        graphs.compare(&mut self.transferred, capture)?;
      }
      timing.inspection = start.elapsed().as_secs_f64();
      let start = Instant::now();
      // Only the inspected generation includes the phase switch in its first interval.
      let mut previous = if frozen { start } else { self.predicted };
      while ids.len() < self.budget.limit {
        let next = graphs.decode(ids[ids.len() - 1], consumed, mode, &mut timing.lookup)?;
        let now = Instant::now();
        intervals.push((now - previous).as_secs_f64());
        previous = now;
        self.options.check(ids.len(), next)?;
        consumed += 1;
        ids.push(next);
        stop = self.budget.stop_reason(next, ids.len());
        if stop.is_some() {
          break;
        }
      }
      timing.decode = (previous - start).as_secs_f64();
      if frozen {
        graphs.compare(&mut self.decoded, capture)?;
      }
    }
    let stop = stop.ok_or("Unfinished mixed generation")?.label();
    let wall = timing.first + self.predicted.elapsed().as_secs_f64();
    let input = request.prompt.len();
    let scope = if frozen {
      "frozen_continuation"
    } else {
      "inspected_generation"
    };
    let mut data = format!(
      r#"{{"scope":"{scope}","mode":"{}","capacity":{CAP}"#,
      mode.name
    );
    write!(
      data,
      r#","prompt_tokens":{input},"requested_maximum":{}"#,
      request.maximum
    )?;
    write!(
      data,
      r#","stop_ids":{:?},"binding_bytes":{}"#,
      request.stops, self.allocated
    )?;
    write!(
      data,
      r#","setup_seconds":{},"handoff_seconds":{}"#,
      timing.setup, timing.handoff
    )?;
    write!(data, r#","copy_audit_seconds":{}"#, timing.inspection)?;
    write!(
      data,
      r#","decode_loop_seconds":{},"decode_lookup_seconds":{}"#,
      timing.decode, timing.lookup
    )?;
    let record = if frozen {
      write!(data, r#","shared_prefill_seconds":{}"#, timing.prefill)?;
      write!(data, r#","shared_first_token_seconds":{}"#, timing.first)?;
      write!(
        data,
        r#","stop_reason":"{stop}","replay_steps":{}"#,
        intervals.len()
      )?;
      write!(data, r#","checked_tokens":{ids:?}"#)?;
      None
    } else {
      let result = Measurement {
        input,
        ids: &ids,
        stop,
        reset: timing.reset,
        prefill: timing.prefill,
        first: timing.first,
        wall,
        times: &intervals,
      };
      result.append(&mut data)?;
      Some(result.record(1, 1)?)
    };
    writeln!(self.file, "{data}}}")?;
    self.file.flush()?;
    if let Some(record) = record {
      save_results(
        &self.options.output.join("inspected.requests"),
        record.as_bytes(),
      )?;
    }
    Ok(())
  }
}

pub(super) fn diagnose(options: Diagnostic<'_>) -> Result<()> {
  let budget = options.request.budget()?;
  options.check_reference(budget)?;
  deployment::verify(options.root, options.records)?;
  if options.device.is_empty() {
    return Err("Specify one device".into());
  }
  fs::create_dir(options.output)?;
  let mut file = File::create_new(options.output.join("measurements.jsonl"))?;
  let opening = Instant::now();
  let package = Deployment::open(options.device, options.root)?;
  let mut graphs = Graphs::bind(&package)?;
  let reset = Instant::now();
  graphs.reset()?;
  let start = Instant::now();
  let outcome = (|| -> Result<()> {
    graphs.prefill(&options.request.prompt)?;
    let prefilled = Instant::now();
    let first = graphs.first()?;
    let predicted = Instant::now();
    let times = Timings {
      setup: (reset - opening).as_secs_f64(),
      reset: (start - reset).as_secs_f64(),
      prefill: (prefilled - start).as_secs_f64(),
      first: (predicted - start).as_secs_f64(),
      ..Default::default()
    };
    options.check(0, first)?;
    let mut inspector = Inspector {
      options: &options,
      allocated: package.allocated,
      budget,
      first,
      predicted,
      times,
      transferred: Vec::new(),
      decoded: Vec::new(),
      file: &mut file,
    };
    if options.frozen {
      for (i, mode) in MODES.into_iter().enumerate() {
        inspector.trial(&mut graphs, mode, i == 0)?;
      }
    } else {
      inspector.trial(&mut graphs, options.mode, false)?;
    }
    Ok(())
  })();
  // Always release all contexts and persist captured evidence on a failed trial.
  let audit = graphs.audit;
  let release = package.close();
  let evidence = audit.write(options.output);
  let errors = [outcome, release, evidence]
    .into_iter()
    .filter_map(Result::err)
    .map(|error| error.to_string())
    .collect::<Vec<_>>();
  if !errors.is_empty() {
    return Err(errors.join(", ").into());
  }
  file.sync_all()?;
  Ok(())
}
