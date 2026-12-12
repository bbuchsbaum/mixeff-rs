//! Scoped dense linear algebra for hosts with thread-affine callbacks.

use crate::error::{MixedModelError, Result};
use crate::parallel::FloatingPointEnv;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::cell::RefCell;

enum Executor {
    Serial,
    Pool(ThreadPool),
}

thread_local! {
    static CURRENT: RefCell<Option<Executor>> = const { RefCell::new(None) };
}

// Restore before leaving std::thread::scope, including on a caught panic.
// Dropping the private pool tells its workers to exit so the scope can join them.
struct Restore(Option<Executor>);

impl Drop for Restore {
    fn drop(&mut self) {
        CURRENT.replace(self.0.take());
    }
}

/// Run a fit on the calling thread with a private budget for large dense kernels.
///
/// The closure may use thread-affine objects and callbacks. Only numerical
/// kernels enter the worker pool. One thread executes inline. Nested calls
/// restore the prior budget, and independent refit workers do not inherit it.
/// Enable `scoped-parallel` without `parallel` for a serial unscoped default.
///
/// Returns an error before calling `fit` for an invalid count or pool failure.
pub fn with_dense_threads<T>(threads: usize, fit: impl FnOnce() -> T) -> Result<T> {
    if threads == 0 || threads > rayon::max_num_threads() {
        return Err(MixedModelError::InvalidArgument(format!(
            "threads must be between 1 and {}",
            rayon::max_num_threads()
        )));
    }
    if threads == 1 {
        let _restore = Restore(CURRENT.replace(Some(Executor::Serial)));
        return Ok(fit());
    }
    let fp = FloatingPointEnv::capture();
    std::thread::scope(|scope| {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .spawn_handler(|worker| {
                std::thread::Builder::new().spawn_scoped(scope, move || {
                    fp.apply();
                    worker.run();
                })?;
                Ok(())
            })
            .build()
            .map_err(|e| {
                MixedModelError::InvalidArgument(format!(
                    "could not start {threads} dense workers: {e}"
                ))
            })?;
        let _restore = Restore(CURRENT.replace(Some(Executor::Pool(pool))));
        Ok(fit())
    })
}

pub(crate) fn run<T: Send>(
    fallback: fn() -> faer::Par,
    kernel: impl FnOnce(faer::Par) -> T + Send,
) -> T {
    CURRENT.with_borrow(|current| match current {
        Some(Executor::Serial) => kernel(faer::Par::Seq),
        Some(Executor::Pool(pool)) => pool.install(|| kernel(faer::Par::rayon(0))),
        None => kernel(fallback()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    fn observed() -> (usize, thread::ThreadId) {
        run(
            || faer::Par::Seq,
            |par| {
                if par != faer::Par::Seq {
                    assert_eq!(par.degree(), rayon::current_num_threads());
                }
                (par.degree(), thread::current().id())
            },
        )
    }

    #[test]
    fn switches_workers_without_moving_host_or_leaking_to_refits() {
        let host = thread::current().id();
        let local = std::rc::Rc::new(());
        for n in [1, 2, 1, 3] {
            with_dense_threads(n, || {
                let _non_send_host_data = local.clone();
                assert_eq!(thread::current().id(), host);
                let (actual, thread) = observed();
                assert_eq!(actual, n);
                assert_eq!(thread == host, n == 1);
                with_dense_threads(1, || assert_eq!(observed(), (1, host))).unwrap();
                assert_eq!(observed().0, n);
                assert_eq!(thread::spawn(observed).join().unwrap().0, 1);
            })
            .unwrap();
            assert_eq!(observed(), (1, host));
        }
    }

    #[test]
    fn restores_on_failure_and_rejects_invalid_counts_before_fit() {
        for n in [0, usize::MAX] {
            assert!(with_dense_threads(n, || panic!("invalid budget entered fit")).is_err());
        }
        with_dense_threads(2, || {
            let failed = std::panic::catch_unwind(|| {
                let _ = with_dense_threads(3, || panic!("host fit aborted"));
            });
            assert!(failed.is_err());
            assert_eq!(observed().0, 2);
        })
        .unwrap();
        assert_eq!(observed().0, 1);
    }
}
