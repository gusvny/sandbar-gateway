use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Default)]
pub struct Clock(Arc<Mutex<Option<i64>>>);

impl Clock {
    pub fn now(&self) -> i64 {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).unwrap_or_else(system_now)
    }

    #[cfg(test)]
    pub fn set(&self, now: i64) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(now);
    }
}

pub fn system_now() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clock_reads_the_system_until_a_test_sets_it() {
        let clock = Clock::default();
        let first = clock.now();
        assert!((first - system_now()).abs() <= 1, "the system clock: {first}");
        clock.set(1_700_000_000);
        assert_eq!(clock.now(), 1_700_000_000);
        clock.set(1_700_000_180);
        assert_eq!(clock.now(), 1_700_000_180);
        assert_ne!(Clock::default().now(), 1_700_000_180, "each clock is set on its own");
    }
}
