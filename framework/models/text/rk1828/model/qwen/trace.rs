//! Per-phase, synchronous timings. Graph, port, mask and recurrence durations
//! are subsets of each module's wall time and must never be added to it.

use super::Usage;
use crate::timing;
use std::time::{Duration, Instant};

#[derive(Default)]
pub(super) struct Timings {
  pub prefill: PhaseTimes,
  pub first_decode: PhaseTimes,
  pub decode: PhaseTimes,
}

#[derive(Clone, Default)]
pub(super) struct PhaseTimes {
  pub inputs: Duration,
  pub attention: Module,
  pub delta: Module,
  pub head: Module,
}

#[derive(Clone, Default)]
pub(super) struct Module {
  wall: Duration,
  calls: usize,
  graph: Duration,
  projection: timing::Counter,
  read: Duration,
  write: Duration,
  mask: Duration,
  recurrence: Duration,
  pub(super) deliveries: Option<Vec<Delivery>>,
}

#[derive(Clone)]
pub(super) struct Delivery {
  pub ready: Instant,
  pub mixed: Instant,
  pub submit: Instant,
  pub finish: Instant,
}

pub(super) fn measured<T>(module: Option<&mut Module>, operation: impl FnOnce() -> T) -> T {
  let Some(module) = module else {
    return operation();
  };
  let start = Instant::now();
  let (result, totals) = timing::measure(operation);
  module.wall += start.elapsed();
  module.calls += totals.graph.calls;
  module.graph += totals.graph.elapsed;
  module.projection.calls += totals.projection_graph.calls;
  module.projection.elapsed += totals.projection_graph.elapsed;
  module.read += totals.read.elapsed;
  module.write += totals.write.elapsed;
  module.mask += totals.encoder.elapsed;
  module.recurrence += totals.delta.elapsed;
  if let (Some(records), Some((ready, mixed)), Some((submit, finish))) =
    (&mut module.deliveries, totals.last_delta, totals.last_graph)
  {
    records.push(Delivery {
      ready,
      mixed,
      submit,
      finish,
    });
  }
  result
}

impl PhaseTimes {
  pub(super) fn report(&self, phase: &str) {
    if self.head.calls == 0 && self.delta.calls == 0 && self.attention.calls == 0 {
      return;
    }
    let phase = format!("history_{phase}");
    println!(
      "{phase}_embedding_rope_s={:.8} {phase}_attention_mask_s={:.8} {phase}_delta_state_s={:.8}",
      self.inputs.as_secs_f64(),
      self.attention.mask.as_secs_f64(),
      self.delta.recurrence.as_secs_f64()
    );
    // Each Delta layer runs one projection and one output + FFN graph.
    if self.delta.calls > 0 && self.delta.calls == 2 * self.delta.projection.calls {
      println!(
        "{phase}_projection_graph_s={:.8} {phase}_output_ffn_graph_s={:.8}",
        self.delta.projection.elapsed.as_secs_f64(),
        (self.delta.graph - self.delta.projection.elapsed).as_secs_f64()
      );
    }
    for (name, module) in [
      ("attention", &self.attention),
      ("delta", &self.delta),
      ("head", &self.head),
    ] {
      let key = format!("{phase}_{name}");
      println!(
        "{key}_wall_s={:.8} {key}_graph_calls={} {key}_graph_s={:.8} \
          {key}_read_s={:.8} {key}_write_s={:.8}",
        module.wall.as_secs_f64(),
        module.calls,
        module.graph.as_secs_f64(),
        module.read.as_secs_f64(),
        module.write.as_secs_f64()
      );
    }
  }
}

impl Usage {
  /// Emit once, outside generation timing. Fixed inputs remain replay diagnostics.
  pub fn report_history(&self) {
    if self.checkpoint_rows != 0 || !self.restored.is_zero() {
      println!(
        "checkpoint_rows={} checkpoint_save_s={:.8} checkpoint_restore_s={:.8}",
        self.checkpoint_rows,
        self.saved.as_secs_f64(),
        self.restored.as_secs_f64()
      );
    }
    println!(
      "history_status={} reused_tokens={} new_prefill_tokens={} committed_rows={} \
        padded_rows={} fixed_history={} history_trace={}",
      self.history_status,
      self.reused,
      self.computed_rows,
      self.committed_rows,
      self.padded_rows,
      self.fixed_history,
      if self.timings.is_some() { "on" } else { "off" }
    );
    if let Some(timings) = &self.timings {
      timings.prefill.report("prefill");
      // The first step is a subset of the unchanged Decode totals.
      timings.first_decode.report("first_decode");
      timings.decode.report("decode");
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::timing::Activity;

  #[test]
  fn tracing_is_scoped_does_not_change_results_and_counts_graph_calls_once() {
    let mut module = Module::default();
    for enabled in [false, true, false] {
      let result = measured(enabled.then_some(&mut module), || {
        drop(Activity::Graph.start());
        17
      });
      assert_eq!(result, 17);
    }
    assert_eq!(module.calls, 1);
    assert!(module.wall >= module.graph);
  }
}
