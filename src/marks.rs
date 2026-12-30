use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

pub const MARK_SECONDS: i64 = 180;
pub const FAILURE_WINDOW_SECONDS: i64 = 60;
pub const MARK_AFTER_FAILURES: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mark {
    pub recorded_at: i64,
    pub until: i64,
}

impl Mark {
    pub fn starting_at(now: i64) -> Mark {
        Mark { recorded_at: now, until: now + MARK_SECONDS }
    }

    pub fn lapsed_at(&self, now: i64) -> bool {
        self.until <= now
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeOutcome {
    Answered,
    Exhausted,
    NoAnswer,
}

#[derive(Default)]
struct Standing {
    marks: BTreeMap<String, Mark>,
    failures: BTreeMap<String, Vec<i64>>,
    probing: BTreeSet<String>,
}

impl Standing {
    fn retain(&mut self, mut keep: impl FnMut(&str) -> bool) {
        self.marks.retain(|route, _| keep(route));
        self.probing.retain(|route| keep(route));
    }

    fn forget_failures_outside_the_window(&mut self, now: i64) {
        self.failures.retain(|_, times| {
            times.retain(|at| now - *at <= FAILURE_WINDOW_SECONDS);
            !times.is_empty()
        });
    }

    fn due(&self, route: &str, now: i64) -> bool {
        self.marks.get(route).is_some_and(|mark| mark.lapsed_at(now)) && !self.probing.contains(route)
    }
}

fn named(route: &str) -> Option<&str> {
    let route = route.trim();
    (!route.is_empty()).then_some(route)
}

fn mark(standing: &mut Standing, route: &str, now: i64) {
    standing.marks.insert(route.to_owned(), Mark::starting_at(now));
    standing.failures.remove(route);
}

#[derive(Clone, Default)]
pub struct Marks(Arc<Mutex<Standing>>);

impl Marks {
    #[cfg(test)]
    pub fn record(&self, route: &str, now: i64) {
        let Some(route) = named(route) else { return };
        mark(&mut self.locked(), route, now);
    }

    pub fn cannot_serve(&self, route: &str, now: i64) -> bool {
        let Some(route) = named(route) else { return false };
        let mut standing = self.locked();
        let window_full = {
            let times = standing.failures.entry(route.to_owned()).or_default();
            times.retain(|at| now - *at <= FAILURE_WINDOW_SECONDS);
            times.push(now);
            times.len() >= MARK_AFTER_FAILURES
        };
        if !window_full {
            return false;
        }
        mark(&mut standing, route, now);
        true
    }

    pub fn served(&self, route: &str) {
        let mut standing = self.locked();
        standing.marks.remove(route);
        standing.failures.remove(route);
    }

    pub fn standing(&self, route: &str) -> Option<Mark> {
        self.locked().marks.get(route).copied()
    }

    pub fn standing_marks(&self) -> BTreeMap<String, Mark> {
        self.locked().marks.clone()
    }

    #[cfg(test)]
    pub fn failures_in_window(&self, route: &str) -> usize {
        self.locked().failures.get(route).map_or(0, Vec::len)
    }

    pub fn failures_in_window_at(&self, route: &str, now: i64) -> usize {
        self.locked().failures.get(route).map_or(0, |times| times.iter().filter(|at| now - **at <= FAILURE_WINDOW_SECONDS).count())
    }

    pub fn claim_probes<T>(&self, now: i64, mut target_of: impl FnMut(&str) -> Option<T>) -> Vec<(String, T)> {
        let mut standing = self.locked();
        standing.forget_failures_outside_the_window(now);
        let routes: BTreeSet<String> = standing.marks.keys().chain(standing.probing.iter()).cloned().collect();
        let targets: BTreeMap<String, T> = routes.iter().filter_map(|route| target_of(route).map(|target| (route.clone(), target))).collect();
        standing.retain(|route| targets.contains_key(route));
        let mut claimed = Vec::new();
        for (route, target) in targets {
            if standing.due(&route, now) {
                standing.probing.insert(route.clone());
                claimed.push((route, target));
            }
        }
        claimed
    }

    pub fn probe_finished(&self, route: &str, outcome: ProbeOutcome, now: i64) {
        let mut standing = self.locked();
        standing.probing.remove(route);
        match outcome {
            ProbeOutcome::Answered => {
                standing.marks.remove(route);
            }
            ProbeOutcome::Exhausted | ProbeOutcome::NoAnswer => {
                mark(&mut standing, route, now);
            }
        }
    }

    fn locked(&self) -> std::sync::MutexGuard<'_, Standing> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROUTE: &str = "zai-a/glm-5.4";

    #[test]
    fn a_mark_names_one_route_and_never_the_model_it_lists() {
        let marks = Marks::default();
        marks.record(ROUTE, 1_700_000_000);
        assert_eq!(marks.standing(ROUTE), Some(Mark { recorded_at: 1_700_000_000, until: 1_700_000_000 + MARK_SECONDS }));
        assert!(marks.standing("zai-b/glm-5.4").is_none(), "the other account is not marked");
        assert!(marks.standing("glm-5.4").is_none(), "the model name is not marked");
    }

    #[test]
    fn the_window_counts_cannot_serve_answers_and_marks_on_the_one_that_fills_it() {
        let marks = Marks::default();
        let first = 1_700_000_000;
        assert!(!marks.cannot_serve(ROUTE, first), "one failing answer marks nothing");
        assert!(marks.standing(ROUTE).is_none());
        assert_eq!(marks.failures_in_window(ROUTE), 1, "it is counted");
        assert!(marks.standing("zai-b/glm-5.4").is_none(), "the other account is not marked");
        assert!(marks.standing("glm-5.4").is_none(), "the model name is not marked");

        let second = first + FAILURE_WINDOW_SECONDS;
        assert!(marks.cannot_serve(ROUTE, second), "the second, within the window of the first, marks the route");
        assert_eq!(marks.standing(ROUTE), Some(Mark::starting_at(second)), "three minutes from the answer that filled the window");
        assert_eq!(marks.failures_in_window(ROUTE), 0, "and the window is emptied");

        assert!(!marks.cannot_serve(ROUTE, second + 1), "the next answer starts a new window: one answer alone marks nothing, on a route marked already too");
        assert_eq!(marks.standing(ROUTE), Some(Mark::starting_at(second)), "the mark stands as it was");
        assert!(marks.cannot_serve(ROUTE, second + 2), "and the one that fills the new window marks again");
        assert_eq!(marks.standing(ROUTE), Some(Mark::starting_at(second + 2)));
    }

    #[test]
    fn the_window_drops_a_failure_older_than_it() {
        let marks = Marks::default();
        let first = 1_700_000_000;
        assert!(!marks.cannot_serve(ROUTE, first));
        let late = first + FAILURE_WINDOW_SECONDS + 1;
        assert!(!marks.cannot_serve(ROUTE, late), "an answer further than the window from the first one is not counted with it");
        assert!(marks.standing(ROUTE).is_none());
        assert_eq!(marks.failures_in_window(ROUTE), 1, "the window holds the late answer alone");
        assert!(!marks.cannot_serve("zai-b/glm-5.4", late), "each route has its own window");
        assert!(marks.cannot_serve(ROUTE, late + 30), "so the next one within the window of the late answer marks");
        assert_eq!(marks.standing(ROUTE), Some(Mark::starting_at(late + 30)));
        assert!(marks.standing("zai-b/glm-5.4").is_none());
    }

    #[test]
    fn a_served_call_empties_the_window_and_takes_the_mark_away() {
        let marks = Marks::default();
        let first = 1_700_000_000;
        assert!(!marks.cannot_serve(ROUTE, first));
        marks.served(ROUTE);
        assert_eq!(marks.failures_in_window(ROUTE), 0, "a served call empties the window");
        assert!(!marks.cannot_serve(ROUTE, first + 1), "so the next failing answer is the first of a new window");
        assert!(marks.standing(ROUTE).is_none());

        assert!(marks.cannot_serve(ROUTE, first + 2));
        assert!(marks.standing(ROUTE).is_some());
        marks.served(ROUTE);
        assert!(marks.standing(ROUTE).is_none(), "a served call takes the mark away too");
        marks.served("glm-5.4");
        assert_eq!(marks.failures_in_window(ROUTE), 0, "serving the model name touches no route's window");
    }

    #[test]
    fn a_lapsed_mark_stands_until_a_probe_answers() {
        let marks = Marks::default();
        let served = |route: &str| (route == ROUTE).then_some(());
        let recorded = 1_700_000_000;
        let lapsed = recorded + MARK_SECONDS;
        marks.record(ROUTE, recorded);
        assert_eq!(marks.standing(ROUTE).map(|mark| mark.lapsed_at(lapsed - 1)), Some(false));
        assert_eq!(marks.standing(ROUTE).map(|mark| mark.lapsed_at(lapsed)), Some(true), "lapsed: until <= now");
        assert_eq!(marks.standing_marks().get(ROUTE), Some(&Mark::starting_at(recorded)), "reading it drops nothing");

        assert!(marks.claim_probes(lapsed - 1, served).is_empty(), "one second before the lapse nothing is probed");
        assert_eq!(marks.claim_probes(lapsed, served).len(), 1, "lapsed and unprobed: claimed");
        assert!(marks.claim_probes(lapsed + 1, served).is_empty(), "one probe per route is in flight");
        marks.probe_finished(ROUTE, ProbeOutcome::Answered, lapsed + 2);
        assert!(marks.standing(ROUTE).is_none(), "answered: the mark goes");
        assert!(marks.standing_marks().is_empty());

        marks.record(ROUTE, lapsed + 10);
        assert!(marks.claim_probes(lapsed + 10 + MARK_SECONDS - 1, served).is_empty(), "not yet lapsed");
        assert_eq!(marks.claim_probes(lapsed + 10 + MARK_SECONDS, served).len(), 1);
        marks.probe_finished(ROUTE, ProbeOutcome::Exhausted, lapsed + 195);
        assert_eq!(marks.standing(ROUTE), Some(Mark::starting_at(lapsed + 195)), "exhausted again: marked again from that moment");
        assert!(marks.claim_probes(lapsed + 195 + MARK_SECONDS - 1, served).is_empty(), "nothing more happens until that mark lapses");

        marks.served(ROUTE);
        marks.record(ROUTE, lapsed + 200);
        assert_eq!(marks.claim_probes(lapsed + 200 + MARK_SECONDS, served).len(), 1);
        marks.probe_finished(ROUTE, ProbeOutcome::NoAnswer, lapsed + 381);
        assert_eq!(marks.standing(ROUTE), Some(Mark::starting_at(lapsed + 381)), "no answer: marked again for three minutes from that moment, like a probe answered exhausted");
        assert!(marks.claim_probes(lapsed + 381 + MARK_SECONDS - 1, served).is_empty(), "and asked again only when that mark lapses");
        assert_eq!(marks.claim_probes(lapsed + 381 + MARK_SECONDS, served).len(), 1);
    }

    #[test]
    fn a_route_with_no_probe_target_left_the_configuration_and_loses_its_mark() {
        let marks = Marks::default();
        marks.record(ROUTE, 1_700_000_000);
        marks.record("zai-b/glm-5.4", 1_700_000_000);
        marks.cannot_serve("zai-c/glm-5.4", 1_700_000_000);
        let served = |route: &str| (route.starts_with("zai-b/")).then(|| route.to_owned());
        assert!(marks.claim_probes(1_700_000_000, served).is_empty(), "nothing has lapsed");
        assert_eq!(marks.standing_marks().keys().collect::<Vec<_>>(), ["zai-b/glm-5.4"], "the mark of the route that left is dropped, lapsed or not");
        assert_eq!(marks.failures_in_window("zai-c/glm-5.4"), 1, "a failure window is no target's business: the pass that drops marks leaves it, as it leaves every unmarked route's");
        assert_eq!(marks.claim_probes(1_700_000_000 + MARK_SECONDS, served), [("zai-b/glm-5.4".to_owned(), "zai-b/glm-5.4".to_owned())], "the lapsed one is claimed with its target");
    }

    #[test]
    fn a_pass_between_two_failing_answers_keeps_the_first_one_counted() {
        let marks = Marks::default();
        let nothing_marked = |_: &str| None::<()>;
        let first = 1_700_000_000;
        assert!(!marks.cannot_serve(ROUTE, first));
        for now in [first + 1, first + 2, first + 30] {
            assert!(marks.claim_probes(now, nothing_marked).is_empty(), "nothing is marked, so the sweeper's pass has no target at all");
            assert_eq!(marks.failures_in_window(ROUTE), 1, "and the first answer stays counted: a window lives by its own length, not by the marks");
        }
        let second = first + FAILURE_WINDOW_SECONDS;
        assert!(marks.claim_probes(second, nothing_marked).is_empty());
        assert!(marks.cannot_serve(ROUTE, second), "so the second answer, within the window of the first and a pass between them, marks the route");
        assert_eq!(marks.standing(ROUTE), Some(Mark::starting_at(second)));
    }

    #[test]
    fn a_window_no_answer_fills_is_forgotten_once_it_is_older_than_its_own_length() {
        let marks = Marks::default();
        let nothing_marked = |_: &str| None::<()>;
        let first = 1_700_000_000;
        assert!(!marks.cannot_serve(ROUTE, first));
        assert!(!marks.cannot_serve("zai-c/glm-5.4", first));
        assert!(marks.claim_probes(first + FAILURE_WINDOW_SECONDS, nothing_marked).is_empty());
        assert_eq!((marks.failures_in_window(ROUTE), marks.failures_in_window("zai-c/glm-5.4")), (1, 1), "kept to the last second of the window");
        assert!(marks.claim_probes(first + FAILURE_WINDOW_SECONDS + 1, nothing_marked).is_empty());
        assert_eq!((marks.failures_in_window(ROUTE), marks.failures_in_window("zai-c/glm-5.4")), (0, 0), "and forgotten by the next pass: nothing adds up across the window, so nothing is lost");
        assert!(!marks.cannot_serve(ROUTE, first + FAILURE_WINDOW_SECONDS + 2), "the next answer is the first of a new window");
        assert!(marks.standing(ROUTE).is_none());
    }

    #[test]
    fn a_success_clears_the_mark_but_never_the_record_of_a_probe_in_flight() {
        let marks = Marks::default();
        marks.record(ROUTE, 1_700_000_000);
        assert_eq!(marks.claim_probes(1_700_000_000 + MARK_SECONDS, |route| (route == ROUTE).then_some(())).len(), 1);
        marks.served(ROUTE);
        assert!(marks.standing(ROUTE).is_none());
        assert!(marks.claim_probes(1_700_000_000 + MARK_SECONDS, |route| (route == ROUTE).then_some(())).is_empty(), "the probe in flight is still one");
        marks.probe_finished(ROUTE, ProbeOutcome::Exhausted, 1_700_000_000 + MARK_SECONDS + 3);
        assert_eq!(marks.standing(ROUTE), Some(Mark::starting_at(1_700_000_000 + MARK_SECONDS + 3)), "a probe answered exhausted marks the source again, whatever cleared it meanwhile");
    }
}
