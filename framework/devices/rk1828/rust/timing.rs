//! Optional, per-thread counters for synchronous host operations.
//! Each measured call belongs to one category. The graph duration includes the
//! SDK completion wait, and each port call includes any associated synchronization.
use std::cell::{Cell, RefCell};
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub enum Activity {
    Graph,
    Read,
    Write,
    Transfer,
    Encoder,
    Delta,
    HelperWait,
}

#[derive(Clone, Copy, Default)]
pub struct Counter {
    pub calls: usize,
    pub elapsed: Duration,
}

#[derive(Default)]
pub struct Totals {
    pub graph: Counter,
    pub read: Counter,
    pub write: Counter,
    pub transfer: Counter,
    pub encoder: Counter,
    pub delta: Counter,
    pub helper_wait: Counter,
}

/// Only time the caller's blocking receive. Work on another thread overlaps
/// earlier operations and must never be added to the critical path twice.
pub fn wait_for_helper<T>(receive: impl FnOnce() -> T) -> T {
    let _timer = Activity::HelperWait.start();
    receive()
}

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static TOTALS: RefCell<Totals> = RefCell::new(Totals::default());
}

/// Aggregate one stage on this worker. Keep the fast path free of timestamp reads.
pub fn measure<T>(operation: impl FnOnce() -> T) -> (T, Totals) {
    struct Scope;
    impl Drop for Scope {
        fn drop(&mut self) {
            ACTIVE.set(false);
        }
    }
    assert!(!ACTIVE.replace(true), "Nested RK1828 timing scopes");
    let _scope = Scope;
    TOTALS.with(|totals| totals.replace(Totals::default()));
    let result = operation();
    (result, TOTALS.with(RefCell::take))
}

#[must_use]
pub(crate) struct Timer {
    activity: Activity,
    start: Option<Instant>,
}

impl Activity {
    #[inline]
    pub(crate) fn start(self) -> Timer {
        Timer {
            activity: self,
            start: ACTIVE.get().then(Instant::now),
        }
    }
}

impl Drop for Timer {
    #[inline]
    fn drop(&mut self) {
        let Some(start) = self.start else { return };
        let elapsed = start.elapsed();
        TOTALS.with(|totals| {
            let mut totals = totals.borrow_mut();
            let counter = match self.activity {
                Activity::Graph => &mut totals.graph,
                Activity::Read => &mut totals.read,
                Activity::Write => &mut totals.write,
                Activity::Transfer => &mut totals.transfer,
                Activity::Encoder => &mut totals.encoder,
                Activity::Delta => &mut totals.delta,
                Activity::HelperWait => &mut totals.helper_wait,
            };
            counter.calls += 1;
            counter.elapsed += elapsed;
        });
    }
}

#[cfg(test)]
mod tests {
    use super::{measure, Activity};

    #[test]
    fn counters_are_scoped_to_one_worker_and_one_measurement() {
        let (child, totals) = measure(|| {
            let child = std::thread::spawn(|| measure(|| drop(Activity::Write.start())).1);
            drop(Activity::Graph.start());
            super::wait_for_helper(|| child.join()).unwrap()
        });
        assert_eq!(child.write.calls, 1);
        assert_eq!(totals.write.calls, 0);
        assert_eq!(totals.graph.calls, 1);
        assert_eq!(totals.helper_wait.calls, 1);
        assert_eq!(child.helper_wait.calls, 0);
        assert_eq!(measure(|| ()).1.graph.calls, 0);
    }
}
