//! 計算を分け合うスレッド。1 文で数百回呼ぶので、次の仕事を少しの間は回りながら待つ。

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// 眠らずに次の仕事を待つ回数。数十マイクロ秒になる。
const SPINS: u32 = 2_000;

struct Job<'a> {
    run: &'a (dyn Fn(usize) + Sync),
    count: usize,
    next: AtomicUsize,
}

struct State {
    /// 仕事を出すたびに 1 増える。
    turn: AtomicUsize,
    job: AtomicPtr<Job<'static>>,
    /// まだ終わっていない手伝いの数。
    busy: AtomicUsize,
    failed: AtomicBool,
    stop: AtomicBool,
    lock: Mutex<()>,
    wake: Condvar,
}

pub struct Pool {
    state: Arc<State>,
    helpers: Vec<JoinHandle<()>>,
    /// 2 か所から同時に仕事を出させない。
    owner: Mutex<()>,
}

impl Job<'_> {
    fn work(&self) {
        loop {
            let i = self.next.fetch_add(1, Relaxed);
            if i >= self.count {
                return;
            }
            (self.run)(i);
        }
    }
}

fn spin(mut done: impl FnMut() -> bool, spins: u32) -> bool {
    for _ in 0..spins {
        if done() {
            return true;
        }
        std::hint::spin_loop();
    }
    done()
}

fn help(state: &State) {
    let mut seen = 0;
    loop {
        let changed = || state.turn.load(Acquire) != seen;
        if !spin(changed, SPINS) {
            let mut guard = state.lock.lock().unwrap();
            while !changed() {
                guard = state.wake.wait(guard).unwrap();
            }
        }
        seen = state.turn.load(Acquire);
        if state.stop.load(Relaxed) {
            return;
        }
        let job = state.job.load(Acquire);
        // SAFETY: busy が 0 になるまで、run が仕事を生かしておく
        let work = std::panic::AssertUnwindSafe(|| unsafe { (*job).work() });
        if std::panic::catch_unwind(work).is_err() {
            state.failed.store(true, Relaxed);
        }
        state.busy.fetch_sub(1, Release);
    }
}

impl Pool {
    pub fn new(threads: usize) -> Self {
        let state = Arc::new(State {
            turn: AtomicUsize::new(0),
            job: AtomicPtr::new(std::ptr::null_mut()),
            busy: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            lock: Mutex::new(()),
            wake: Condvar::new(),
        });
        let helpers = (1..threads.max(1))
            .map(|_| {
                let state = state.clone();
                std::thread::spawn(move || help(&state))
            })
            .collect();
        Pool { state, helpers, owner: Mutex::new(()) }
    }

    pub fn threads(&self) -> usize {
        self.helpers.len() + 1
    }

    /// `run(0)` から `run(count - 1)` までを、空いたスレッドから順に取って計算する。`run` の中からは呼べない。
    pub fn each(&self, count: usize, run: impl Fn(usize) + Sync) {
        if self.helpers.is_empty() || count <= 1 {
            (0..count).for_each(run);
            return;
        }
        let owner = self.owner.lock().unwrap_or_else(|e| e.into_inner());
        let job = Job { run: &run, count, next: AtomicUsize::new(0) };
        let state = &*self.state;
        state.busy.store(self.helpers.len(), Relaxed);
        state.job.store((&raw const job).cast_mut().cast(), Release);
        {
            let _guard = state.lock.lock().unwrap();
            state.turn.fetch_add(1, Release);
        }
        state.wake.notify_all();
        let own = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job.work()));
        while !spin(|| state.busy.load(Acquire) == 0, SPINS) {
            std::thread::yield_now();
        }
        let failed = state.failed.swap(false, Relaxed);
        drop(owner);
        if let Err(why) = own {
            std::panic::resume_unwind(why);
        }
        assert!(!failed, "計算中のスレッドが止まりました");
    }

    /// `0..total` を `size` ずつに分けて計算する。
    pub fn ranges(&self, total: usize, size: usize, run: impl Fn(std::ops::Range<usize>) + Sync) {
        self.each(total.div_ceil(size), |i| run(i * size..((i + 1) * size).min(total)));
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.state.stop.store(true, Relaxed);
        {
            let _guard = self.state.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.state.turn.fetch_add(1, Release);
        }
        self.state.wake.notify_all();
        for helper in self.helpers.drain(..) {
            let _ = helper.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_index_runs_once() {
        let pool = Pool::new(4);
        for count in [0, 1, 3, 1000] {
            let hits: Vec<_> = (0..count).map(|_| AtomicUsize::new(0)).collect();
            pool.each(count, |i| {
                hits[i].fetch_add(1, Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Relaxed) == 1));
        }
    }

    #[test]
    fn a_panic_reaches_the_caller_and_the_pool_survives() {
        let pool = Pool::new(3);
        let run = || pool.each(100, |i| assert!(i != 50));
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).is_err());
        let sum = AtomicUsize::new(0);
        pool.each(10, |i| {
            sum.fetch_add(i, Relaxed);
        });
        assert_eq!(sum.into_inner(), 45);
    }
}
