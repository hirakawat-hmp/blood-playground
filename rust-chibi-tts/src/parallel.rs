//! いくつかのスレッドで手分けする計算。

use std::cmp::Reverse;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

/// `items` のそれぞれに `work` をした結果を、もとの順に並べて返す。`threads` が 1 以下なら、このスレッドだけで順に進める。
///
/// 手分けするときは、終わったスレッドが、残っているうちで `size` が一番大きいものを取りに行く。大きいものが最後に残ると、ほかのスレッドが待つため。
pub fn map<T: Sync, R: Send>(
    threads: usize,
    items: &[T],
    size: impl Fn(&T) -> usize,
    work: impl Fn(usize, &T) -> R + Sync,
) -> Vec<R> {
    let mut order: Vec<usize> = (0..items.len()).collect();
    if threads > 1 {
        order.sort_by_cached_key(|i| Reverse(size(&items[*i])));
    }
    let next = AtomicUsize::new(0);
    let run = || {
        let mut done = Vec::new();
        loop {
            let Some(&i) = order.get(next.fetch_add(1, Ordering::Relaxed)) else { return done };
            done.push((i, work(i, &items[i])));
        }
    };
    let mut done = thread::scope(|scope| {
        let others: Vec<_> = (1..threads.min(items.len())).map(|_| scope.spawn(run)).collect();
        let mut done = run();
        for other in others {
            done.extend(other.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)));
        }
        done
    });
    done.sort_unstable_by_key(|(i, _)| *i);
    done.into_iter().map(|(_, result)| result).collect()
}

#[cfg(test)]
mod tests {
    use std::sync::{Barrier, Mutex};

    use super::*;

    #[test]
    fn the_largest_go_first_and_the_results_keep_their_order() {
        let (started, both) = (Mutex::new(Vec::new()), Barrier::new(2));
        let work = |i: usize, item: &usize| {
            started.lock().unwrap().push(*item);
            // 大きい 2 つは、2 つのスレッドが 1 つずつ持つまで終わらない
            if *item > 1 {
                both.wait();
            }
            (i, *item)
        };
        assert_eq!(map(2, &[1, 3, 2], |item| *item, work), [(0, 1), (1, 3), (2, 2)]);
        assert_eq!(started.lock().unwrap()[2], 1);
    }
}
