//! Game events, shared between the connection that receives them and the ones that wait for them.
//!
//! The game sends events only to a connection that subscribed, and such a connection takes no
//! calls. An `EventFeed` hands what it receives to a `Client` that follows the feed, whose
//! `wait_event` then ends the moment the event arrives.

use serde_json::Value;
use std::collections::VecDeque;
use std::sync::{Mutex, PoisonError};
use tokio::sync::Notify;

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
}

#[derive(Debug)]
struct Event {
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
        log.latest.push_back(Event { name: name.to_owned(), urgent, body });
        drop(log);
        self.arrived.notify_waiters();
    }

    /// Waits for an event that is urgent or has one of `names`, counting those that came since
    /// `seen`, and moves `seen` up to now. A burst of events therefore ends one wait, not many.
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
        log.latest
            .iter()
            .skip(log.latest.len() - fresh)
            .find(|event| event.urgent || names.contains(&event.name.as_str()))
            .map(|event| event.body.clone())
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
