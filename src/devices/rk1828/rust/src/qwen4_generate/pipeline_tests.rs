use super::*;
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

    fn process(
        &mut self,
        token: Option<u32>,
        position: usize,
        hidden: &mut Vec<u8>,
        predict: bool,
    ) -> Result<Option<u32>> {
        assert_eq!(self.next, Some(position));
        self.next = Some(position + 1);
        if self.index == 0 {
            if let (2, Some(barrier)) = (position, self.full_queue) {
                barrier.wait();
            }
            hidden[0] = token.unwrap() as u8;
        } else {
            assert_eq!(token, None);
        }
        assert_eq!(hidden[0] as usize, position + self.index);
        hidden[0] += 1;
        Ok((predict && self.index + 1 == self.end).then_some(hidden[0] as u32))
    }
}

#[test]
fn ordered_tail_decode_retain_and_reset_use_the_same_buffers() {
    for (stages, rows) in [(4, 8), (8, 1), (16, 1), (20, 1)] {
        with_workers(
            stages,
            rows,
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
fn missing_or_repeated_position_stops_the_chain() {
    for invalid in [0, 2] {
        let error = with_workers(
            2,
            1,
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
