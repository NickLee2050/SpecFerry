//! Request-scoped counters and host timelines. Snapshots use separate diagnostic runs.
use super::requests::Batch;
use super::Result;
use specferry_rk1828::qwen4_attention_graph::AttentionStep;
use specferry_rk1828::runtime::generation::Phase;
use specferry_rk1828::runtime::tensor::write_words;
use specferry_rk1828::timing::{self, Totals};
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(Default)]
pub(super) struct Diagnostics {
    pub snapshot: Option<PathBuf>,
    pub trace: Option<(usize, PathBuf)>,
}

impl Diagnostics {
    pub fn trace_file(&self, repeat: usize, arm: &str) -> Option<PathBuf> {
        let (selected, directory) = self.trace.as_ref()?;
        (*selected == repeat).then(|| directory.join(format!("{arm}.csv")))
    }

    pub fn prepare(&self, repeats: usize, conversation: bool) -> Result<()> {
        if let Some(path) = &self.snapshot {
            if conversation || repeats != 1 || self.trace.is_some() {
                return Err("Snapshots require one request without tracing".into());
            }
            fs::create_dir(path)?;
        }
        if let Some((repeat, path)) = &self.trace {
            if conversation || !(1..=repeats).contains(repeat) {
                return Err("Select one existing non-conversation repeat for tracing".into());
            }
            fs::create_dir(path)?;
        }
        Ok(())
    }
}

pub(super) struct Event {
    stage: usize,
    batch: Batch,
    phase: &'static str,
    start: Instant,
    end: Instant,
    totals: Totals,
    pub sent: Duration,
}

impl Event {
    pub fn measure<T>(
        stage: usize,
        batch: Batch,
        operation: impl FnOnce() -> T,
    ) -> (T, Option<Self>) {
        if !batch.trace {
            return (operation(), None);
        }
        let start = Instant::now();
        let (result, totals) = timing::measure(operation);
        let event = Self {
            stage,
            batch,
            phase: match batch.phase {
                Phase::Prefill => "prefill",
                Phase::Decode => "decode",
            },
            start,
            end: Instant::now(),
            totals,
            sent: Duration::ZERO,
        };
        (result, Some(event))
    }

    /// Attribute transfers outside a stage's row processing to their own
    /// intervals. No incoming queue time belongs to these local operations.
    pub fn attention(
        events: &mut Vec<Self>,
        stage: usize,
        mut batch: Batch,
        phase: &'static str,
        operation: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        batch.queued = None;
        let (result, sample) = Self::measure(stage, batch, operation);
        if let Some(mut event) = sample {
            event.phase = phase;
            events.push(event);
        }
        result
    }

    /// The incoming delay includes queueing and host scheduling. Outgoing send
    /// may overlap the next worker. Neither is a physical PCIe measurement.
    pub fn write(path: &Path, origin: Instant, events: &mut [Self]) -> Result<()> {
        events.sort_unstable_by_key(|event| event.start);
        let mut file = BufWriter::new(OpenOptions::new().write(true).create_new(true).open(path)?);
        writeln!(file, "stage,phase,position,rows,start_ns,end_ns,incoming_ns,send_ns,graph_ns,read_ns,write_ns,transfer_ns,encoder_ns,delta_ns,graph_calls,reads,writes,transfers,helper_wait_ns,helper_waits")?;
        for event in events {
            let batch = event.batch;
            let phase = event.phase;
            let elapsed = |instant: Instant| instant.duration_since(origin).as_nanos();
            let incoming = batch
                .queued
                .map(|queued| event.start.duration_since(queued))
                .unwrap_or_default();
            let totals = &event.totals;
            writeln!(
                file,
                "{},{phase},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                event.stage,
                batch.position,
                batch.rows,
                elapsed(event.start),
                elapsed(event.end),
                incoming.as_nanos(),
                event.sent.as_nanos(),
                totals.graph.elapsed.as_nanos(),
                totals.read.elapsed.as_nanos(),
                totals.write.elapsed.as_nanos(),
                totals.transfer.elapsed.as_nanos(),
                totals.encoder.elapsed.as_nanos(),
                totals.delta.elapsed.as_nanos(),
                totals.graph.calls,
                totals.read.calls,
                totals.write.calls,
                totals.transfer.calls,
                totals.helper_wait.elapsed.as_nanos(),
                totals.helper_wait.calls,
            )?;
        }
        file.flush()?;
        Ok(())
    }
}

pub(super) struct Snapshot<'a> {
    pub root: &'a Path,
    pub position: usize,
}

impl Snapshot<'_> {
    pub fn bytes(&self, name: &str, values: &[u8]) -> Result<()> {
        let path = self.root.join(format!("pos-{:03}-{name}", self.position));
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?
            .write_all(values)?;
        Ok(())
    }

    pub fn fp16(&self, name: &str, values: &[u16]) -> Result<()> {
        let path = self
            .root
            .join(format!("pos-{:03}-{name}.f16", self.position));
        Ok(write_words(&path, values, u16::to_le_bytes)?)
    }

    pub fn delta(&self, layer: usize, state: (Vec<f32>, Vec<f32>)) -> Result<()> {
        for (name, values) in [("convolution", state.0), ("recurrent", state.1)] {
            let path = self.root.join(format!(
                "pos-{:03}-layer-{layer:02}-{name}.f32",
                self.position
            ));
            write_words(&path, &values, f32::to_le_bytes)?;
        }
        Ok(())
    }

    pub fn attention(&self, layer: usize, step: &AttentionStep<'_>) -> Result<()> {
        let (present_k, present_v) = step.present();
        self.fp16(&format!("layer-{layer:02}-present-k"), present_k)?;
        self.fp16(&format!("layer-{layer:02}-present-v"), present_v)?;
        if self.position + 1 < step.capacity() {
            let (past_k, past_v, mask) = step.next_inputs()?;
            self.fp16(&format!("layer-{layer:02}-past-k"), past_k)?;
            self.fp16(&format!("layer-{layer:02}-past-v"), past_v)?;
            self.fp16(&format!("layer-{layer:02}-mask"), mask)?;
        }
        Ok(())
    }
}
