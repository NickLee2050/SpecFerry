//! Execution evidence. Keep request timings separate from initialization and readback.
use super::graph::Package;
use super::partitioned::{Counts, Partitioned};
use super::*;
use serde_json::{json, Value};
use specferry_inference::artifacts::write_json;
use specferry_inference::session::GenerationPhase;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

pub(super) fn status(dir: &Path, phase: &str, status: &str, released: bool) -> Result<()> {
  let unix = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64();
  write_json(
    &dir.join("execution.json"),
    &json!({
      "schema_version":2, "status":status, "phase":phase,
      "phase_started_at":unix,"released":released,
    }),
  )
}

pub(super) fn progress(dir: &Path, phase: &str) -> Result<()> {
  status(dir, phase, "running", false)
}

pub(super) fn memory(report: &mut Value, budget: &MemoryBudget) {
  report["application_segment_limit_bytes"] = SEGMENT_PAYLOAD_LIMIT.into();
  report["const_live_bytes"] = budget.live(true).into();
  report["const_peak_bytes"] = budget.peak(true).into();
  report["nonconst_live_bytes"] = budget.live(false).into();
  report["nonconst_peak_bytes"] = budget.peak(false).into();
}

pub(super) fn transfers(report: &mut Value, before: TensorTransfers) {
  let after = tensor_transfers();
  report["uploads"] = (after.uploads - before.uploads).into();
  report["upload_bytes"] = (after.upload_bytes - before.upload_bytes).into();
  report["reads"] = (after.reads - before.reads).into();
  report["read_bytes"] = (after.read_bytes - before.read_bytes).into();
}

pub(super) fn counts(report: &mut Value, counts: Counts) {
  report["launches"] = counts.launches().into();
  report["decode_steps"] = counts.decode.into();
  report["prefill_steps"] = counts.prefill.into();
  report["head_runs"] = counts.heads.into();
}

fn usage(who: libc::c_int) -> Result<libc::rusage> {
  let mut usage = std::mem::MaybeUninit::uninit();
  // Linux fills the complete rusage record on success. Never read it on error.
  if unsafe { libc::getrusage(who, usage.as_mut_ptr()) } != 0 {
    return Err(std::io::Error::last_os_error().into());
  }
  Ok(unsafe { usage.assume_init() })
}

pub(super) fn peak_rss_kib() -> Result<i64> {
  Ok(usage(libc::RUSAGE_SELF)?.ru_maxrss)
}

struct Cpu {
  process: libc::rusage,
  thread: libc::rusage,
}

impl Cpu {
  fn read() -> Result<Self> {
    Ok(Self {
      process: usage(libc::RUSAGE_SELF)?,
      thread: usage(libc::RUSAGE_THREAD)?,
    })
  }

  fn since(&self, before: &Self) -> Value {
    let delta = |from: libc::timeval, to: libc::timeval| {
      (to.tv_sec - from.tv_sec) as f64 + (to.tv_usec - from.tv_usec) as f64 * 1e-6
    };
    json!({
      "process_user_seconds":delta(before.process.ru_utime,self.process.ru_utime),
      "process_system_seconds":delta(before.process.ru_stime,self.process.ru_stime),
      "main_thread_user_seconds":delta(before.thread.ru_utime,self.thread.ru_utime),
      "main_thread_system_seconds":delta(before.thread.ru_stime,self.thread.ru_stime),
    })
  }
}

pub(super) struct CpuPhases {
  start: Cpu,
  prefill: Option<Cpu>,
  decode: Option<Cpu>,
}

impl CpuPhases {
  pub fn start() -> Result<Self> {
    Ok(Self {
      start: Cpu::read()?,
      prefill: None,
      decode: None,
    })
  }

  pub fn observe(&mut self, phase: GenerationPhase) -> Result<()> {
    match phase {
      GenerationPhase::Reset => (),
      GenerationPhase::Prefill => self.prefill = Some(Cpu::read()?),
      GenerationPhase::Decode => self.decode = Some(Cpu::read()?),
    }
    Ok(())
  }

  pub fn finish(self, report: &mut Value) -> Result<()> {
    let end = Cpu::read()?;
    let total = end.since(&self.start);
    let prefill = self.prefill.as_ref().unwrap_or(&end);
    let decode = self.decode.as_ref().unwrap_or(&end);
    for field in [
      "process_user",
      "process_system",
      "main_thread_user",
      "main_thread_system",
    ] {
      report[format!("{field}_cpu_seconds")] = total[format!("{field}_seconds")].clone();
    }
    report["cpu_phases"] = json!({
      "reset":prefill.since(&self.start),"prefill":decode.since(prefill),"decode":end.since(decode),
    });
    Ok(())
  }
}

pub(super) fn initialization(
  request: &GraphRequest,
  package: &Package,
  model: &Partitioned,
  budget: &MemoryBudget,
  preparation: f64,
  initialize: f64,
) -> Result<Value> {
  let o = &request.options;
  let full = o.variant == Variant::CompiledFullgraph;
  let compiled_prefill = full && o.block == 16;
  let head = if full {
    "fullgraph-nbg"
  } else if package.find("head", None).is_some() {
    "nbg"
  } else if o.variant == Variant::CompiledFfnFinish {
    "fcl"
  } else {
    "matmul"
  };
  let projection = match o.variant {
    Variant::CompiledFullgraph => json!("nbg-fullgraph"),
    Variant::CompiledDecoder => json!("nbg-decoder"),
    Variant::CompiledFfnFinish => json!(package.projection),
    _ => json!("matmul"),
  };
  let prefill = if compiled_prefill {
    "compiled-attention"
  } else if o.block == 1 {
    "disabled"
  } else {
    "handwritten-attention"
  };
  let mut report = json!({
    "pack_id":o.pack_id,
    "schema_version":2,"initialize_seconds":initialize,"preparation_seconds":preparation,
    "ready_seconds":preparation+initialize,"weight_payload_bytes":model.weight_bytes()?,
    "variant":o.variant,"decoder_group_size":1,"prefill_head_policy":o.prefill_head,
    "readback_transport":o.readback_transport,"kv_transfer":o.kv_transfer,
    "prefill_cache_policy":if compiled_prefill {"shared-input"} else {"independent"},
    "cache_dtype":dtype_name(model.cache_spec()?.dtype),"prefill_backend":prefill,
    "token_readback_transport":"mapped","head_backend":head,
    "attention_projection_backend":projection,"prefill_block":o.block,
    "kv_reset_uploads_per_request":model.reset_uploads()?,
    "capacity":request.config.decoder.capacity,"layers":request.config.decoder.layers,
    "graph_layout":"partitioned","history_mode":o.history_mode,"cache_readback":o.readback,
    "cache_first_layer":o.cache_first_layer,"cache_last_layer":o.cache_last_layer,
  });
  counts(&mut report, model.counts);
  memory(&mut report, budget);
  Ok(report)
}
