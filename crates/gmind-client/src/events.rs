//! Game events, shared between the connection that receives them and the ones that wait for them.
//!
//! The game sends events only to a connection that subscribed, and such a connection takes no
//! calls. An `EventFeed` hands what it receives to a `Client` that follows the feed, whose
//! `wait_event` then ends the moment the event arrives.

use serde_json::Value;
use std::collections::{HashSet, VecDeque};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;
use tokio::sync::Notify;
use tokio::time::Instant;

/// Events kept for a wait that starts after they arrived.
const KEPT: usize = 256;

/// The latest game events, and a wakeup for each new one.
#[derive(Debug, Default)]
pub struct EventFeed {
    log: Mutex<EventLog>,
    arrived: Notify,
}

#[derive(Debug, Default)]
struct EventLog {
    count: u64,
    latest: VecDeque<Event>,
    /// When the ship last landed from a cast.
    landed: Option<Instant>,
    /// The ships, by ball id, whose attacks are no reason to leave as long as they do not hit.
    harmless: HashSet<String>,
}

#[derive(Debug)]
struct Event {
    at: Instant,
    name: String,
    urgent: bool,
    body: Value,
}

impl EventFeed {
    /// Adds an event. An urgent one ends every wait, whatever that waits for.
    pub fn push(&self, name: &str, body: Value, urgent: bool) {
        let mut log = self.log.lock().unwrap_or_else(PoisonError::into_inner);
        log.count += 1;
        if log.latest.len() == KEPT {
            log.latest.pop_front();
        }
        log.latest.push_back(Event { at: Instant::now(), name: name.to_owned(), urgent, body });
        if name == "cast_arrived" {
            log.landed = Some(Instant::now());
            log.harmless.clear();
        }
        drop(log);
        self.arrived.notify_waiters();
    }

    /// Time since the ship last landed from a cast, if it has.
    pub fn since_landing(&self) -> Option<Duration> {
        let log = self.log.lock().unwrap_or_else(PoisonError::into_inner);
        log.landed.map(|at| at.elapsed())
    }

    /// Takes note of the ships, by ball id, whose attacks are no reason to leave as long as they do not hit, in place of
    /// those from before. It holds until the next landing at most.
    pub fn set_harmless(&self, ships: HashSet<String>) {
        self.log.lock().unwrap_or_else(PoisonError::into_inner).harmless = ships;
    }

    pub fn harmless(&self) -> HashSet<String> {
        self.log.lock().unwrap_or_else(PoisonError::into_inner).harmless.clone()
    }

    /// The events called `name` that came within the last `within`, unless too many have come since.
    pub fn recent(&self, name: &str, within: Duration) -> Vec<Value> {
        let log = self.log.lock().unwrap_or_else(PoisonError::into_inner);
        let recent = log.latest.iter().filter(|event| event.name == name && event.at.elapsed() <= within);
        recent.map(|event| event.body.clone()).collect()
    }

    /// How long ago the first of the events called `name` came whose body `is_meant` picks, of those within the last
    /// `within`.
    pub fn first(&self, name: &str, within: Duration, is_meant: impl Fn(&Value) -> bool) -> Option<Duration> {
        let log = self.log.lock().unwrap_or_else(PoisonError::into_inner);
        let meant = log.latest.iter().filter(|event| event.name == name && is_meant(&event.body));
        meant.map(|event| event.at.elapsed()).filter(|age| *age <= within).max()
    }

    /// Drops the events called `name` whose body `is_meant` picks, as if they had not come. Returns whether it met any.
    pub fn forget(&self, name: &str, is_meant: impl Fn(&Value) -> bool) -> bool {
        let mut log = self.log.lock().unwrap_or_else(PoisonError::into_inner);
        let mut any = false;
        for event in log.latest.iter_mut().filter(|event| event.name == name && is_meant(&event.body)) {
            // They keep their places, because each wait goes by how many events have come since its last one.
            (event.name, event.urgent, any) = (String::new(), false, true);
        }
        any
    }

    /// Waits for an event that is urgent or has one of `names`, counting those that came since
    /// `seen`, and moves `seen` up to now. A burst of events therefore ends one wait, not many, and the
    /// one named first in `names` counts.
    pub async fn next(&self, seen: &mut u64, names: &[&str]) -> Value {
        loop {
            let arrived = self.arrived.notified();
            tokio::pin!(arrived);
            arrived.as_mut().enable();
            if let Some(body) = self.news(seen, names) {
                return body;
            }
            arrived.await;
        }
    }

    fn news(&self, seen: &mut u64, names: &[&str]) -> Option<Value> {
        let log = self.log.lock().unwrap_or_else(PoisonError::into_inner);
        let fresh = usize::try_from(log.count - *seen).unwrap_or(KEPT).min(log.latest.len());
        *seen = log.count;
        let rank = |event: &Event| {
            let named = names.iter().position(|name| *name == event.name);
            if event.urgent { Some(0) } else { named }
        };
        log.latest
            .iter()
            .skip(log.latest.len() - fresh)
            .filter_map(|event| Some((rank(event)?, event)))
            .min_by_key(|(rank, _)| *rank)
            .map(|(_, event)| event.body.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    async fn next(feed: &EventFeed, seen: &mut u64, names: &[&str]) -> Option<Value> {
        tokio::time::timeout(Duration::from_millis(20), feed.next(seen, names)).await.ok()
    }

    #[tokio::test]
    async fn a_wait_ends_with_its_event_or_an_urgent_one() {
        let feed = EventFeed::default();
        let mut seen = 0;
        feed.push("jumped", json!("before the wait"), false);
        assert_eq!(next(&feed, &mut seen, &["jumped"]).await, Some(json!("before the wait")));
        assert_eq!(next(&feed, &mut seen, &["jumped"]).await, None, "seen already");
        feed.push("came_to_rest", json!("another"), false);
        assert_eq!(next(&feed, &mut seen, &["jumped"]).await, None);
        assert_eq!(next(&feed, &mut seen, &["came_to_rest"]).await, None, "passed over");
        feed.push("attacked_by", json!("combat"), true);
        assert_eq!(next(&feed, &mut seen, &[]).await, Some(json!("combat")));
    }

    #[tokio::test]
    async fn a_burst_of_events_ends_one_wait() {
        let feed = EventFeed::default();
        let mut seen = 0;
        for _ in 0..2 * KEPT {
            feed.push("object_added", Value::Null, false);
        }
        assert!(next(&feed, &mut seen, &["object_added"]).await.is_some());
        assert!(next(&feed, &mut seen, &["object_added"]).await.is_none());
    }

    #[tokio::test]
    async fn a_burst_ends_a_wait_with_the_event_named_first() {
        let feed = EventFeed::default();
        let mut seen = 0;
        for name in ["object_added", "scan_finished", "object_added"] {
            feed.push(name, json!(name), false);
        }
        let names = ["scan_finished", "object_added"];
        assert_eq!(next(&feed, &mut seen, &names).await, Some(json!("scan_finished")));
        assert_eq!(next(&feed, &mut seen, &names).await, None);
    }

    #[tokio::test(start_paused = true)]
    async fn the_time_since_a_landing_outlasts_the_events_that_follow_it() {
        let feed = EventFeed::default();
        assert_eq!(feed.since_landing(), None);
        feed.push("cast_arrived", json!("landed"), false);
        for _ in 0..2 * KEPT {
            feed.push("object_added", Value::Null, false);
        }
        tokio::time::advance(Duration::from_secs(3)).await;
        assert_eq!(feed.since_landing(), Some(Duration::from_secs(3)));
        feed.push("cast_arrived", json!("again"), false);
        assert_eq!(feed.since_landing(), Some(Duration::ZERO));
    }

    #[tokio::test(start_paused = true)]
    async fn the_feed_tells_of_the_latest_events_of_a_name() {
        let feed = EventFeed::default();
        for (name, body) in [("game_message", 1), ("jumped", 2), ("game_message", 3)] {
            tokio::time::advance(Duration::from_secs(4)).await;
            feed.push(name, json!(body), false);
        }
        tokio::time::advance(Duration::from_secs(4)).await;
        let within = |seconds| feed.recent("game_message", Duration::from_secs(seconds));
        assert_eq!([3, 4, 11, 12].map(within), [vec![], vec![json!(3)], vec![json!(3)], vec![json!(1), json!(3)]]);
        let first = |within_s, least| {
            let age = feed.first("game_message", Duration::from_secs(within_s), |body| body.as_i64() >= Some(least));
            age.map(|age| age.as_secs())
        };
        assert_eq!([first(60, 0), first(11, 0), first(60, 2), first(60, 4)], [Some(12), Some(4), Some(4), None]);
    }

    #[tokio::test]
    async fn an_event_that_is_dropped_neither_counts_nor_ends_a_wait_and_the_others_do() {
        let feed = EventFeed::default();
        let mut seen = 0;
        for (name, body) in [("game_message", 1), ("game_message", 2), ("jumped", 1)] {
            feed.push(name, json!(body), name == "game_message");
        }
        feed.forget("game_message", |body| *body == 1);
        let told = |name| feed.recent(name, Duration::from_secs(60));
        assert_eq!((told("game_message"), told("jumped")), (vec![json!(2)], vec![json!(1)]));
        assert_eq!(next(&feed, &mut seen, &["jumped"]).await, Some(json!(2)));
        feed.push("game_message", json!(1), true);
        feed.forget("game_message", |body| *body == 1);
        assert_eq!(next(&feed, &mut seen, &["game_message", "jumped"]).await, None, "seen or dropped");
        feed.push("jumped", json!(3), false);
        assert_eq!(next(&feed, &mut seen, &["jumped"]).await, Some(json!(3)));
    }

    #[tokio::test]
    async fn a_wait_ends_the_moment_its_event_arrives() {
        let feed = Arc::new(EventFeed::default());
        let sender = Arc::clone(&feed);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(30)).await;
            sender.push("cast_arrived", json!("landed"), false);
        });
        let started = Instant::now();
        assert_eq!(feed.next(&mut 0, &["cast_arrived"]).await, json!("landed"));
        assert!(started.elapsed() < Duration::from_millis(500));
    }
}
