//! A single outstanding PLE projection. The auxiliary worker owns its graph
//! and never needs the per-card lock held by the calling stage.
use specferry_rk1828::graph::Graph;
use specferry_rk1828::qwen4_inputs::{HIDDEN_BYTES, PLE_BYTES};
use specferry_rk1828::qwen4_ple_graph::PleProjection;
use specferry_rk1828::runtime::package::asset;
use specferry_rk1828::timing::wait_for_helper;
use std::ffi::OsStr;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::thread::{self, JoinHandle};

type Result<T> = std::result::Result<T, String>;

#[derive(Default)]
pub(super) struct Rows {
    pub ngram: Vec<u8>,
    pub key: Vec<u8>,
    pub value: Vec<u8>,
}

impl Rows {
    pub fn new() -> Self {
        Self {
            ngram: vec![0; PLE_BYTES],
            key: vec![0; HIDDEN_BYTES],
            value: vec![0; PLE_BYTES],
        }
    }
}

struct Task {
    position: usize,
    rows: Rows,
}

pub(super) struct EarlyProjection {
    sender: Option<SyncSender<Task>>,
    replies: Receiver<Result<Task>>,
    handle: Option<JoinHandle<Result<()>>>,
}

impl EarlyProjection {
    pub fn open(root: &Path, file: &str, device: &str, core: u32) -> Result<Self> {
        let directory = asset(root, file).map_err(|error| error.to_string())?;
        let device = device.to_owned();
        Self::start(move |requests, replies, ready| {
            let graph = Graph::open(OsStr::new(&device), &directory, 1, 2, core)?;
            let run = (|| {
                if graph.core_mask() != 1 << core {
                    return Err("PLE projection must have a dedicated single core".into());
                }
                let projection = PleProjection::new(&graph)?;
                serve(requests, replies, ready, |rows| {
                    projection.run(&rows.ngram, &mut rows.key, &mut rows.value)
                })
            })();
            let release = graph.close();
            match (run, release) {
                (Err(error), Err(release)) => {
                    Err(format!("{error}, PLE release failed: {release}"))
                }
                (result, release) => result.and(release),
            }
        })
    }

    fn start(
        worker: impl FnOnce(Receiver<Task>, SyncSender<Result<Task>>, SyncSender<()>) -> Result<()>
            + Send
            + 'static,
    ) -> Result<Self> {
        let (sender, requests) = sync_channel(1);
        let (responses, replies) = sync_channel(1);
        let (ready, started) = sync_channel(0);
        let handle = thread::Builder::new()
            .name("rk1828-ple".into())
            .spawn(move || worker(requests, responses, ready))
            .map_err(|error| error.to_string())?;
        let mut result = Self {
            sender: Some(sender),
            replies,
            handle: Some(handle),
        };
        if started.recv().is_err() {
            result.shutdown()?;
            return Err("PLE worker exited before binding".into());
        }
        Ok(result)
    }

    // Only a caller holding the stage's read lock can send work. Always drain
    // the reply before returning, even when layer 0 fails or unwinds.
    pub fn during<T>(
        &self,
        position: usize,
        rows: &mut Rows,
        layer: impl FnOnce() -> T,
    ) -> Result<T> {
        self.sender
            .as_ref()
            .ok_or("PLE worker closed")?
            .send(Task {
                position,
                rows: std::mem::take(rows),
            })
            .map_err(|_| "Cannot start PLE projection")?;
        let result = catch_unwind(AssertUnwindSafe(layer));
        let reply = wait_for_helper(|| self.replies.recv())
            .map_err(|_| "Missing PLE projection result")??;
        if reply.position != position {
            return Err(format!(
                "Expected PLE position {position}, received {}",
                reply.position
            ));
        }
        *rows = reply.rows;
        result.map_err(|_| "Decoder panicked while projecting PLE".into())
    }

    fn shutdown(&mut self) -> Result<()> {
        drop(self.sender.take());
        if let Some(handle) = self.handle.take() {
            handle.join().map_err(|_| "PLE worker panicked")??;
        }
        Ok(())
    }

    pub fn close(mut self) -> Result<()> {
        self.shutdown()
    }
}

impl Drop for EarlyProjection {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

fn serve(
    requests: Receiver<Task>,
    replies: SyncSender<Result<Task>>,
    ready: SyncSender<()>,
    mut process: impl FnMut(&mut Rows) -> Result<()>,
) -> Result<()> {
    ready.send(()).map_err(|_| "PLE startup cancelled")?;
    drop(ready);
    for mut task in &requests {
        let result = catch_unwind(AssertUnwindSafe(|| process(&mut task.rows)))
            .unwrap_or_else(|_| Err("PLE projection panicked".into()));
        if let Err(error) = result {
            replies
                .send(Err(error.clone()))
                .map_err(|_| "PLE consumer disconnected")?;
            // The owner closes the channel only under its exclusive release
            // lock. No other graph can be in flight when the SDK handle closes.
            while requests.recv().is_ok() {
                if replies.send(Err(error.clone())).is_err() {
                    break;
                }
            }
            // The request error was already delivered. Shutdown now reports
            // only actual worker or release failures.
            return Ok(());
        }
        replies
            .send(Ok(task))
            .map_err(|_| "PLE consumer disconnected")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    #[test]
    fn worker_reuses_the_same_rows_and_joins_before_layer_one() {
        let (running, started) = sync_channel(0);
        let (done, wait) = sync_channel(0);
        let worker = EarlyProjection::start(move |requests, replies, ready| {
            serve(requests, replies, ready, |rows| {
                running.send(rows.ngram[0]).unwrap();
                wait.recv().unwrap();
                rows.key[0] = rows.ngram[0];
                rows.value[0] = rows.ngram[0] + 1;
                Ok(())
            })
        })
        .unwrap();
        let mut rows = Rows::new();
        let key = rows.key.as_ptr();
        for position in [0, 1, 95, 96, 110, 0] {
            rows.ngram[0] = position as u8;
            worker
                .during(position, &mut rows, || {
                    assert_eq!(started.recv().unwrap(), position as u8);
                    done.send(()).unwrap();
                })
                .unwrap();
            assert_eq!(rows.key.as_ptr(), key);
            assert_eq!(rows.key[0], position as u8);
            assert_eq!(rows.value[0], position as u8 + 1);
        }
        worker.close().unwrap();
    }

    #[test]
    fn failure_is_reported_before_release_and_does_not_close_early() {
        let closed = Arc::new(AtomicBool::new(false));
        let finished = Arc::clone(&closed);
        let worker = EarlyProjection::start(move |requests, replies, ready| {
            serve(
                requests,
                replies,
                ready,
                |_| Err("projection failed".into()),
            )?;
            finished.store(true, Ordering::SeqCst);
            Ok(())
        })
        .unwrap();
        let mut rows = Rows::new();
        assert_eq!(
            worker.during(0, &mut rows, || ()).unwrap_err(),
            "projection failed"
        );
        assert!(!closed.load(Ordering::SeqCst));
        worker.close().unwrap();
        assert!(closed.load(Ordering::SeqCst));
    }

    #[test]
    fn both_layer_failure_and_panic_drain_the_reply() {
        for panic in [false, true] {
            let worker = EarlyProjection::start(|requests, replies, ready| {
                serve(requests, replies, ready, |rows| {
                    rows.value[0] = 77;
                    Ok(())
                })
            })
            .unwrap();
            let mut rows = Rows::new();
            let result = worker.during(96, &mut rows, || {
                assert!(!panic, "simulate layer-0 panic");
                Err::<(), _>("projection consumer failed")
            });
            if panic {
                assert!(result.is_err());
            } else {
                assert_eq!(result.unwrap(), Err("projection consumer failed"));
            }
            assert_eq!(rows.value[0], 77);
            worker.close().unwrap();
        }
    }

    #[test]
    fn startup_and_release_errors_propagate_to_owner() {
        let startup = EarlyProjection::start(|_, _, _| Err("bind failed".into()));
        assert_eq!(startup.err().unwrap(), "bind failed");
        let worker = EarlyProjection::start(|requests, replies, ready| {
            serve(requests, replies, ready, |_| Ok(()))?;
            Err("release failed".into())
        })
        .unwrap();
        assert_eq!(worker.close().unwrap_err(), "release failed");
    }
}
