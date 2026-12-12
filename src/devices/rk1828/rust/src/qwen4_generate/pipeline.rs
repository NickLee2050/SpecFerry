//! One worker owns each stage. The coordinator recycles a fixed number of
//! messages. No SDK graph, port or mutable state moves between threads.
use super::diagnostics::Event;
use super::stage::Stage;
use super::{Batch, Engine, Phase, Result, CAPACITY, HIDDEN_BYTES};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::thread;
use std::time::Instant;

struct Block {
    batch: Batch,
    tokens: Vec<u32>,
    hidden: Vec<Vec<u8>>,
    prediction: Option<u32>,
}

impl Block {
    fn new(rows: usize) -> Self {
        Self {
            batch: Batch {
                position: 0,
                rows: 0,
                phase: Phase::Prefill,
                last: false,
                trace: false,
                queued: None,
            },
            tokens: Vec::with_capacity(rows),
            hidden: (0..rows).map(|_| vec![0; HIDDEN_BYTES]).collect(),
            prediction: None,
        }
    }
}

enum Command {
    Reset,
    Run(Block),
    Collect(Vec<Event>),
}

pub(super) trait Processor {
    fn reset(&mut self) -> Result<()>;
    fn process(
        &mut self,
        token: Option<u32>,
        position: usize,
        hidden: &mut Vec<u8>,
        predict: bool,
    ) -> Result<Option<u32>>;
}

impl Processor for Stage<'_, '_, '_> {
    fn reset(&mut self) -> Result<()> {
        self.reset()
    }

    fn process(
        &mut self,
        token: Option<u32>,
        position: usize,
        hidden: &mut Vec<u8>,
        predict: bool,
    ) -> Result<Option<u32>> {
        self.run_row(token, position, hidden, predict)
    }
}

pub(super) struct Worker<'a> {
    index: usize,
    input: Receiver<Command>,
    output: SyncSender<Command>,
    ready: SyncSender<()>,
    cancelled: &'a AtomicBool,
}

impl Worker<'_> {
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    fn process(&self, stage: &mut impl Processor, block: &mut Block) -> Result<()> {
        let batch = block.batch;
        let rows = &mut block.hidden[..batch.rows];
        for (offset, hidden) in rows.iter_mut().enumerate() {
            if self.cancelled.load(Ordering::Acquire) {
                return Err("Pipeline cancelled".into());
            }
            let token = block.tokens.get(offset).copied();
            let predict = batch.last && offset + 1 == batch.rows;
            block.prediction = stage.process(token, batch.position + offset, hidden, predict)?;
        }
        // Only the input stage needs the IDs. The allocation circulates with the hidden rows.
        block.tokens.clear();
        Ok(())
    }

    pub fn serve(&self, stage: &mut impl Processor) -> Result<()> {
        self.ready.send(()).map_err(|_| "Startup cancelled")?;
        let mut expected = None;
        let mut events = Vec::new();
        while let Ok(mut command) = self.input.recv() {
            if self.cancelled.load(Ordering::Acquire) {
                break;
            }
            let mut event = None;
            match &mut command {
                Command::Reset => {
                    stage.reset()?;
                    expected = Some(0);
                }
                Command::Run(block) => {
                    let batch = block.batch;
                    if expected != Some(batch.position)
                        || batch.rows == 0
                        || batch.rows > block.hidden.len()
                        || batch.rows > CAPACITY as usize - batch.position
                        || (self.index == 0 && block.tokens.len() != batch.rows)
                    {
                        return Err(
                            format!("Expected position {expected:?}, received {batch:?}").into(),
                        );
                    }
                    let (result, sample) =
                        Event::measure(self.index, batch, || self.process(stage, block));
                    result?;
                    event = sample;
                    expected = Some(batch.position + batch.rows);
                    block.batch.queued = batch.trace.then(Instant::now);
                }
                Command::Collect(report) => report.append(&mut events),
            }
            let send = event.as_ref().map(|_| Instant::now());
            self.output
                .send(command)
                .map_err(|_| "Downstream worker disconnected")?;
            if let (Some(mut event), Some(send)) = (event, send) {
                event.sent = send.elapsed();
                events.push(event);
            }
        }
        Ok(())
    }
}

pub(super) struct Pipeline {
    input: SyncSender<Command>,
    output: Receiver<Command>,
    free: Vec<Block>,
    rows: usize,
    window: usize,
}

impl Pipeline {
    pub fn set_serial(&mut self, serial: bool) {
        self.window = if serial { 1 } else { self.free.len() };
    }

    fn send(&self, command: Command) -> Result<()> {
        self.input
            .send(command)
            .map_err(|_| "Pipeline input closed".into())
    }

    fn receive(&self) -> Result<Command> {
        self.output
            .recv()
            .map_err(|_| "Pipeline output closed".into())
    }
}

impl Engine for Pipeline {
    fn reset(&mut self) -> Result<()> {
        self.send(Command::Reset)?;
        match self.receive()? {
            Command::Reset => Ok(()),
            _ => Err("Pipeline reset was not acknowledged".into()),
        }
    }

    fn forward(&mut self, tokens: &[u32], batch: Batch) -> Result<Option<u32>> {
        if tokens.is_empty()
            || tokens.len() != batch.rows
            || (batch.phase == Phase::Decode && batch.rows != 1)
        {
            return Err("Invalid pipeline input".into());
        }
        let mut submitted = 0;
        let mut received = 0;
        let mut pending = 0;
        let mut prediction = None;
        while received < tokens.len() {
            while submitted < tokens.len() && pending < self.window {
                let mut block = self.free.pop().ok_or("No free pipeline buffer")?;
                let end = (submitted + self.rows).min(tokens.len());
                block.tokens.extend_from_slice(&tokens[submitted..end]);
                block.prediction = None;
                block.batch = Batch {
                    position: batch.position + submitted,
                    rows: end - submitted,
                    last: end == tokens.len(),
                    queued: batch.trace.then(Instant::now),
                    ..batch
                };
                self.send(Command::Run(block))?;
                submitted = end;
                pending += 1;
            }
            let Command::Run(block) = self.receive()? else {
                return Err("Missing pipeline result".into());
            };
            let remaining = tokens.len() - received;
            if block.batch.position != batch.position + received
                || block.batch.rows != self.rows.min(remaining)
                || block.batch.last != (remaining <= self.rows)
                || block.batch.phase != batch.phase
                || (!block.batch.last && block.prediction.is_some())
            {
                return Err("Out-of-order pipeline result or premature prediction".into());
            }
            received += block.batch.rows;
            prediction = block.prediction;
            self.free.push(block);
            pending -= 1;
        }
        Ok(prediction)
    }

    fn take_events(&mut self) -> Result<Vec<Event>> {
        self.send(Command::Collect(Vec::new()))?;
        match self.receive()? {
            Command::Collect(events) => Ok(events),
            _ => Err("Missing pipeline trace".into()),
        }
    }
}

/// Initialize one stage at a time. Any failed worker drops its channel ends,
/// waking blocked neighbors. Drop both coordinator ends before joining.
pub(super) fn with_workers(
    stages: usize,
    rows: usize,
    worker: impl Fn(usize, &Worker<'_>) -> Result<()> + Sync,
    run: impl FnOnce(&mut Pipeline) -> Result<()>,
) -> Result<()> {
    let cancelled = AtomicBool::new(false);
    thread::scope(|scope| {
        // At most one running message per stage plus one waiting at each hop.
        // All results can drain even while the coordinator is sending.
        let window = 2 * stages - 1;
        let (input, mut receiver) = sync_channel(1);
        let mut handles = Vec::new();
        let mut ready = true;
        for index in 0..stages {
            let capacity = if index + 1 == stages { window } else { 1 };
            let (output, next) = sync_channel(capacity);
            let (signal, started) = sync_channel(0);
            let links = Worker {
                index,
                input: receiver,
                output,
                ready: signal,
                cancelled: &cancelled,
            };
            let worker = &worker;
            handles.push(
                thread::Builder::new()
                    .name(format!("rk1828-{index}"))
                    .spawn_scoped(scope, move || {
                        let result = worker(index, &links);
                        if result.is_err() {
                            links.cancelled.store(true, Ordering::Release);
                        }
                        result.map_err(|error| format!("Stage {index}: {error}"))
                    })?,
            );
            receiver = next;
            if started.recv().is_err() {
                ready = false;
                break;
            }
        }

        let mut pipeline = Pipeline {
            input,
            output: receiver,
            rows,
            window,
            free: (0..window).map(|_| Block::new(rows)).collect(),
        };
        let result = if ready {
            run(&mut pipeline)
        } else {
            Err("Pipeline startup failed".into())
        };
        if result.is_err() {
            cancelled.store(true, Ordering::Release);
        }
        drop(pipeline);
        let mut errors = Vec::new();
        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => errors.push(error),
                Err(_) => errors.push("Worker panicked".into()),
            }
        }
        if !errors.is_empty() {
            if let Err(error) = result {
                errors.push(error.to_string());
            }
            return Err(errors.join(", ").into());
        }
        result
    })
}

#[cfg(test)]
#[path = "pipeline_tests.rs"]
mod tests;
