use super::*;
use specferry_rk1828::qwen4_attention_graph::CAPACITY;
use std::sync::atomic::AtomicUsize;
use std::sync::Barrier;
use std::time::Duration;

fn batch(position: usize, rows: usize, phase: Phase) -> Batch {
    Batch {
        position,
        rows,
        phase,
        last: true,
        trace: true,
        queued: None,
    }
}

struct TestStage<'a> {
    full_queue: Option<&'a Barrier>,
    index: usize,
    end: usize,
    next: Option<usize>,
}

impl Processor for TestStage<'_> {
    fn reset(&mut self) -> Result<()> {
        self.next = Some(0);
        Ok(())
    }

    fn prepare_attention(&mut self, position: usize) -> Result<()> {
        assert_eq!(self.next, Some(position));
        Ok(())
    }

    fn commit_position(&mut self, position: usize) -> Result<()> {
        assert_eq!(self.next, Some(position + 1));
        assert!(self.index + 1 < self.end);
        Ok(())
    }

    fn process(
        &mut self,
        token: Option<u32>,
        position: usize,
        hidden: &mut Vec<u8>,
        predict: bool,
        commit: KvCommit,
        _: Phase,
    ) -> Result<Option<u32>> {
        if commit == KvCommit::AfterHandoff {
            assert!(predict && self.index + 1 < self.end);
        }
        assert_eq!(self.next, Some(position));
        self.next = Some(position + 1);
        if self.index == 0 {
            if let (2, Some(barrier)) = (position, self.full_queue) {
                barrier.wait();
            }
            hidden[..4].copy_from_slice(&token.unwrap().to_le_bytes());
        } else {
            assert_eq!(token, None);
        }
        let tag = u32::from_le_bytes(hidden[..4].try_into().unwrap());
        assert_eq!(tag as usize, position + self.index);
        hidden[..4].copy_from_slice(&(tag + 1).to_le_bytes());
        Ok((predict && self.index + 1 == self.end).then_some(tag + 1))
    }
}

#[test]
fn ordered_tail_decode_retain_and_reset_use_the_same_buffers() {
    for (stages, rows) in [(4, 8), (8, 1), (16, 1), (20, 1)] {
        with_workers(
            stages,
            rows,
            CAPACITY as usize,
            |index, worker| {
                worker.serve(&mut TestStage {
                    full_queue: None,
                    index,
                    end: stages,
                    next: None,
                })
            },
            |engine| {
                for serial in [true, false, true] {
                    engine.set_serial(serial);
                    engine.prepare_attention = !serial;
                    engine.overlap_kv = !serial;
                    engine.reset()?;
                    let tokens: Vec<_> = (0..107).collect();
                    let first = engine.forward(&tokens, batch(0, 107, Phase::Prefill))?;
                    assert_eq!(first, Some(106 + stages as u32));
                    let second = engine.forward(&[107], batch(107, 1, Phase::Decode))?;
                    assert_eq!(second, Some(107 + stages as u32));
                    let third = engine.forward(&[108, 109], batch(108, 2, Phase::Prefill))?;
                    assert_eq!(third, Some(109 + stages as u32));
                    assert_eq!(
                        engine.take_events()?.len(),
                        stages * (107_usize.div_ceil(rows) + 1 + 2_usize.div_ceil(rows))
                            + if serial { 0 } else { stages + stages - 1 }
                    );
                    assert!(engine.take_events()?.is_empty());
                    assert_eq!(engine.free.len(), 2 * stages - 1);
                }
                Ok(())
            },
        )
        .unwrap();
    }
}

#[test]
fn attention_policies_handle_consecutive_decodes_to_capacity_and_reset() {
    check_decode_boundary(16, CAPACITY as usize, 112);
    check_decode_boundary(20, 512, 256);
}

fn check_decode_boundary(stages: usize, capacity: usize, prompt_len: usize) {
    with_workers(
        stages,
        1,
        capacity,
        |index, worker| {
            worker.serve(&mut TestStage {
                full_queue: None,
                index,
                end: stages,
                next: None,
            })
        },
        |engine| {
            for (prepare, commit) in [(true, false), (false, true), (true, true), (false, false)] {
                engine.prepare_attention = prepare;
                engine.overlap_kv = commit;
                engine.reset()?;
                let prompt = (0..prompt_len as u32).collect::<Vec<_>>();
                engine.forward(&prompt, batch(0, prompt_len, Phase::Prefill))?;
                for position in prompt_len..capacity {
                    let token =
                        engine.forward(&[position as u32], batch(position, 1, Phase::Decode))?;
                    assert_eq!(token, Some((position + stages) as u32));
                }
                assert_eq!(engine.free.len(), 2 * stages - 1);
                let auxiliary = usize::from(prepare) * stages + usize::from(commit) * (stages - 1);
                assert_eq!(
                    engine.take_events()?.len(),
                    stages * capacity + (capacity - prompt_len) * auxiliary
                );
            }
            Ok(())
        },
    )
    .unwrap();
}

#[test]
fn preparation_forwards_before_local_upload_and_cancels_on_error() {
    struct Probe<'a> {
        index: usize,
        relay: &'a Barrier,
        preparations: &'a AtomicUsize,
    }
    impl Processor for Probe<'_> {
        fn reset(&mut self) -> Result<()> {
            Ok(())
        }
        fn prepare_attention(&mut self, position: usize) -> Result<()> {
            assert_eq!(position, 1);
            self.preparations.fetch_add(1, Ordering::Relaxed);
            self.relay.wait();
            if self.index == 1 {
                return Err("test position upload failure".into());
            }
            Ok(())
        }
        fn commit_position(&mut self, _: usize) -> Result<()> {
            panic!("Failed preparation cannot commit");
        }
        fn process(
            &mut self,
            _: Option<u32>,
            position: usize,
            _: &mut Vec<u8>,
            _: bool,
            _: KvCommit,
            _: Phase,
        ) -> Result<Option<u32>> {
            assert!(position == 0 || self.index == 0);
            Ok(None)
        }
    }
    let (done, receive) = sync_channel(1);
    let thread = thread::spawn(move || {
        let relay = Barrier::new(3);
        let preparations = AtomicUsize::new(0);
        let result = with_workers(
            3,
            1,
            CAPACITY as usize,
            |index, worker| {
                worker.serve(&mut Probe {
                    index,
                    relay: &relay,
                    preparations: &preparations,
                })
            },
            |engine| {
                engine.prepare_attention = true;
                engine.reset()?;
                engine.forward(&[0], batch(0, 1, Phase::Prefill))?;
                engine.forward(&[1], batch(1, 1, Phase::Decode))?;
                Ok(())
            },
        );
        done.send((
            preparations.load(Ordering::Relaxed),
            result.unwrap_err().to_string(),
        ))
        .unwrap();
    });
    let (count, error) = receive.recv_timeout(Duration::from_secs(5)).unwrap();
    thread.join().unwrap();
    assert_eq!(count, 3);
    assert!(error.contains("test position upload failure"), "{error}");
}

#[test]
fn decode_waits_for_all_kv_commits_and_does_not_predict_on_failure() {
    struct Consumer<'a> {
        index: usize,
        committed: &'a AtomicUsize,
        fail_at: Option<usize>,
        predictions: &'a AtomicUsize,
    }
    impl Processor for Consumer<'_> {
        fn reset(&mut self) -> Result<()> {
            Ok(())
        }
        fn prepare_attention(&mut self, _: usize) -> Result<()> {
            Ok(())
        }
        fn commit_position(&mut self, position: usize) -> Result<()> {
            assert_eq!(position, 1);
            if self.fail_at == Some(self.index) {
                return Err("test KV write failure".into());
            }
            self.committed.fetch_or(1 << self.index, Ordering::SeqCst);
            Ok(())
        }
        fn process(
            &mut self,
            _: Option<u32>,
            position: usize,
            _: &mut Vec<u8>,
            _: bool,
            commit: KvCommit,
            _: Phase,
        ) -> Result<Option<u32>> {
            if position == 0 {
                assert_eq!(commit, KvCommit::Inline);
            } else if self.index < 3 {
                assert_eq!(commit, KvCommit::AfterHandoff);
            } else {
                assert_eq!(commit, KvCommit::Inline);
                assert_eq!(self.committed.load(Ordering::SeqCst), 0b111);
                self.predictions.fetch_add(1, Ordering::Relaxed);
                return Ok(Some(42));
            }
            Ok(None)
        }
    }
    for fail_at in [None, Some(0), Some(1), Some(2)] {
        let (done, receive) = sync_channel(1);
        let thread = thread::spawn(move || {
            let predictions = AtomicUsize::new(0);
            let committed = AtomicUsize::new(0);
            let result = with_workers(
                4,
                1,
                CAPACITY as usize,
                |index, worker| {
                    worker.serve(&mut Consumer {
                        index,
                        committed: &committed,
                        fail_at,
                        predictions: &predictions,
                    })
                },
                |engine| {
                    engine.prepare_attention = true;
                    engine.overlap_kv = true;
                    engine.reset()?;
                    engine.forward(&[0], batch(0, 1, Phase::Prefill))?;
                    let token = engine.forward(&[1], batch(1, 1, Phase::Decode))?;
                    assert_eq!(token, Some(42));
                    Ok(())
                },
            );
            done.send((
                predictions.load(Ordering::Relaxed),
                result.err().map(|e| e.to_string()),
            ))
            .unwrap();
        });
        let (count, error) = receive.recv_timeout(Duration::from_secs(5)).unwrap();
        thread.join().unwrap();
        assert_eq!(count, usize::from(fail_at.is_none()));
        if fail_at.is_some() {
            assert!(error.unwrap().contains("test KV write failure"));
        } else {
            assert!(error.is_none());
        }
    }
}

#[test]
fn missing_or_repeated_position_stops_the_chain() {
    for invalid in [0, 2] {
        let error = with_workers(
            2,
            1,
            CAPACITY as usize,
            |index, worker| {
                worker.serve(&mut TestStage {
                    full_queue: None,
                    index,
                    end: 2,
                    next: None,
                })
            },
            |engine| {
                engine.reset()?;
                engine.forward(&[0], batch(0, 1, Phase::Prefill))?;
                engine.forward(&[1], batch(invalid, 1, Phase::Decode))?;
                Ok(())
            },
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("Expected position Some(1)"),
            "{error}"
        );
    }
}

#[test]
fn failed_setup_releases_earlier_workers_without_starting_later_cards() {
    let started = AtomicUsize::new(0);
    let result = with_workers(
        4,
        1,
        CAPACITY as usize,
        |index, worker| {
            started.fetch_add(1, Ordering::Relaxed);
            if index == 1 {
                return Err("setup error".into());
            }
            worker.serve(&mut TestStage {
                full_queue: None,
                index,
                end: 4,
                next: None,
            })
        },
        |_| panic!("unreachable after setup failure"),
    );
    assert!(result.unwrap_err().to_string().contains("setup error"));
    assert_eq!(started.load(Ordering::Relaxed), 2);
}

#[test]
fn failure_after_queue_saturation_cancels_and_joins_all_workers() {
    for stages in [4, 8, 16, 20] {
        // Stall the second stage until its one waiting slot is full and its
        // predecessor tries to publish the third message.
        let (complete, finished) = sync_channel(1);
        let supervisor = thread::spawn(move || {
            let joined = AtomicUsize::new(0);
            let full_queue = Barrier::new(2);
            let result = with_workers(
                stages,
                1,
                CAPACITY as usize,
                |index, worker| {
                    let result = if index == 1 {
                        worker.ready.send(()).unwrap();
                        assert!(matches!(worker.input.recv().unwrap(), Command::Reset));
                        worker.output.send(Command::Reset).unwrap();
                        assert!(matches!(worker.input.recv().unwrap(), Command::Run(_)));
                        full_queue.wait();
                        assert!(matches!(worker.input.try_recv(), Ok(Command::Run(_))));
                        worker.cancel();
                        Err("test device failure".into())
                    } else {
                        worker.serve(&mut TestStage {
                            full_queue: Some(&full_queue),
                            index,
                            end: stages,
                            next: None,
                        })
                    };
                    joined.fetch_add(1, Ordering::Relaxed);
                    result
                },
                |engine| {
                    engine.reset()?;
                    let tokens = (0..96).collect::<Vec<_>>();
                    engine.forward(&tokens, batch(0, 96, Phase::Prefill))?;
                    Ok(())
                },
            );
            complete
                .send((
                    result.unwrap_err().to_string(),
                    joined.load(Ordering::Relaxed),
                ))
                .unwrap();
        });
        let (error, joined) = finished.recv_timeout(Duration::from_secs(5)).unwrap();
        supervisor.join().unwrap();
        assert!(error.contains("test device failure"), "{error}");
        assert_eq!(joined, stages);
    }
}
