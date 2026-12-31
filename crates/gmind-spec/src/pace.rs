//! When to look at the ship again while a step waits.
//!
//! A wait ends by itself when its event arrives (`GhostClient::wait_event`). The game sends no event
//! for a nose coming onto its line, a capacitor filling up or a ship coming within reach, so for
//! those a step looks when they should be due.

use gmind_client::GhostClient;
use std::collections::HashMap;
use std::ops::RangeInclusive;
use std::time::Duration;
use tokio::time::Instant;

/// For a moment nothing foretells, and for the second look at something whose pace is not known yet.
pub const SOON: Duration = Duration::from_millis(250);
/// Over 167 landings the first object around the ship was listed within this time, or there was none.
pub const FIRST_OBJECT: Duration = Duration::from_millis(1_100);
/// Looks are at least this far apart, which is about what a look takes.
const CLOSEST_S: f64 = 0.1;

pub fn due_in(seconds: f64, longest: Duration) -> Duration {
    Duration::try_from_secs_f64(seconds.max(CLOSEST_S)).map_or(longest, |due| due.min(longest))
}

/// The longest wait for an event that takes up to `time`. None at a poll interval of zero, at which
/// steps run without pauses.
pub fn up_to(time: Duration, poll: Duration) -> Duration {
    if poll.is_zero() { Duration::ZERO } else { time }
}

/// Ends a loop of looks once it has waited as long as `polls` pauses of `poll`, however often it looks.
#[derive(Debug)]
pub struct Patience {
    polls: usize,
    time: Duration,
}

impl Patience {
    pub fn new(polls: usize, poll: Duration) -> Self {
        let time = poll.saturating_mul(u32::try_from(polls).unwrap_or(u32::MAX));
        Self { polls, time }
    }

    /// Waits for one of the events `names`, for at most `wait`. False when patience has run out.
    pub async fn wait(
        &mut self,
        client: &mut impl GhostClient,
        names: &[&str],
        wait: Duration,
    ) -> bool {
        self.wait_event(client, names, wait).await.is_some()
    }

    /// Like [`wait`](Self::wait), returning `Some(event)` while patience remains and `None` once it runs out.
    pub async fn wait_event(
        &mut self,
        client: &mut impl GhostClient,
        names: &[&str],
        wait: Duration,
    ) -> Option<Option<serde_json::Value>> {
        let more = self.polls > 0 || !self.time.is_zero();
        if !more {
            return None;
        }
        let started = Instant::now();
        let event = client.wait_event(names, wait).await.ok().flatten();
        let waited = if event.is_some() { started.elapsed().min(wait) } else { wait };
        self.spend(waited);
        Some(event)
    }

    /// The same for a caller that does the waiting itself.
    pub fn lasts(&mut self, wait: Duration) -> bool {
        let more = self.polls > 0 || !self.time.is_zero();
        self.spend(wait);
        more
    }

    fn spend(&mut self, time: Duration) {
        self.polls = self.polls.saturating_sub(1);
        self.time = self.time.saturating_sub(time);
    }
}

/// Waits for one of the events `names`, for at most `longest`, and returns how long that took.
pub async fn wait_for(
    client: &mut impl GhostClient,
    names: &[&str],
    longest: Duration,
) -> Duration {
    let started = Instant::now();
    match client.wait_event(names, longest).await {
        Ok(Some(_)) => started.elapsed().min(longest),
        _ => longest,
    }
}

/// Waits the whole time, whatever events arrive.
pub async fn wait_out(client: &mut impl GhostClient, time: Duration) {
    let mut left = time;
    while !left.is_zero() {
        left -= wait_for(client, &[], left).await;
    }
}

/// Why an order of the daemon's own is held back after the game refused it.
#[derive(Debug)]
enum HeldBack {
    /// Refused for another reason: tried again after as long as it has been refused so far.
    After(Instant, Instant),
    /// Refused because the hold lacked so many m3: tried again as soon as `list_cargo` shows that much free.
    Room(f64),
}

/// Orders of the daemon's own that the game has refused since it last took one.
#[derive(Debug, Default)]
pub struct Refusals(HashMap<String, HeldBack>);

impl Refusals {
    /// Books that the game has refused such an order, or done nothing with it.
    pub fn note(&mut self, order: &str) {
        let now = Instant::now();
        match self.0.get_mut(order) {
            Some(HeldBack::After(_, last)) => *last = now,
            _ => {
                self.0.insert(order.into(), HeldBack::After(now, now));
            }
        }
    }

    /// Books that the game refused such an order because the hold lacked `needs_m3` m3. If it was already waiting on
    /// room and `list_cargo` still showed enough, waits by time instead so the order cannot loop.
    pub fn note_room(&mut self, order: &str, needs_m3: f64, free_m3: Option<f64>) {
        let still_fits = matches!(self.0.get(order), Some(HeldBack::Room(_)))
            && free_m3.is_some_and(|free| free >= needs_m3);
        if still_fits {
            self.note(order);
        } else {
            self.0.insert(order.into(), HeldBack::Room(needs_m3));
        }
    }

    pub fn forget(&mut self, order: &str) {
        self.0.remove(order);
    }

    /// Forgets a wait for hold room, as when a finished job was collected by hand and the next order starts a new one.
    pub fn forget_room(&mut self, order: &str) {
        if matches!(self.0.get(order), Some(HeldBack::Room(_))) {
            self.0.remove(order);
        }
    }

    /// Forgets those of the orders that are no longer wanted.
    pub fn retain(&mut self, is_wanted: impl Fn(&str) -> bool) {
        self.0.retain(|order, _| is_wanted(order));
    }

    pub fn has(&self, order: &str) -> bool {
        self.0.contains_key(order)
    }

    pub fn waits_for_room(&self, order: &str) -> bool {
        matches!(self.0.get(order), Some(HeldBack::Room(_)))
    }

    /// Whether another one may go out: after as long as the game has refused them so far, within `pause`, or once
    /// `free_m3` from `list_cargo` shows at least the room that a full-hold refusal asked for.
    pub fn allow(&self, order: &str, pause: RangeInclusive<Duration>, free_m3: Option<f64>) -> bool {
        match self.0.get(order) {
            None => true,
            Some(HeldBack::After(first, last)) => {
                last.elapsed() >= (*last - *first).clamp(*pause.start(), *pause.end())
            }
            Some(HeldBack::Room(needs_m3)) => free_m3.is_some_and(|free| free >= *needs_m3),
        }
    }
}

/// Follows a reading on its way to a limit.
#[derive(Debug, Default)]
pub struct Trend {
    last: Option<(Instant, f64)>,
}

impl Trend {
    /// Time until `left`, the distance to the limit, runs out at the pace since the last look, or
    /// `longest` when it is not shrinking.
    pub fn due(&mut self, left: f64, longest: Duration) -> Duration {
        let now = Instant::now();
        let Some((at, before)) = self.last.replace((now, left)) else {
            return SOON.min(longest);
        };
        let pace = (before - left) / (now - at).as_secs_f64();
        if pace > 0.0 { due_in(left / pace, longest) } else { longest }
    }
}

/// Time until a guided flight with `left_m` to go at `speed_mps` is within `within_m` of its end. The
/// ship keeps its speed and then brakes to rest, twice as hard as it slows down when coasting, for
/// which it needs `tau_s`. Off by 0.1 s (median) for 50 m over 19 flights of the live ship.
pub fn arrival_due(
    left_m: f64,
    within_m: f64,
    speed_mps: f64,
    tau_s: f64,
    longest: Duration,
) -> Duration {
    if speed_mps < 1.0 {
        return longest;
    }
    let brake_s = tau_s / 2.0;
    let braking_m = (speed_mps * brake_s).min(left_m);
    let braking_s = brake_s * (braking_m / within_m).max(1.0).ln();
    due_in((left_m - braking_m.max(within_m)).max(0.0) / speed_mps + braking_s, longest)
}

/// Time for a coasting ship to slow down to `to_mps`.
pub fn coast_due(speed_mps: f64, to_mps: f64, tau_s: f64, longest: Duration) -> Duration {
    due_in(tau_s * (speed_mps / to_mps).max(1.0).ln(), longest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gmind_client::MockClient;

    const LONGEST: Duration = Duration::from_secs(2);

    #[tokio::test(start_paused = true)]
    async fn refused_orders_are_tried_ever_more_rarely() {
        let seconds = Duration::from_secs;
        for (pause, tries_s) in [
            (seconds(30)..=Duration::MAX, &[0, 30, 60, 120, 240][..]),
            (Duration::ZERO..=seconds(60), &[0, 1, 2, 4, 8, 16, 32, 64, 124, 184, 244]),
        ] {
            let (mut refusals, begin, mut tried_s) = (Refusals::default(), Instant::now(), Vec::new());
            while begin.elapsed() < seconds(300) {
                if refusals.allow("repair", pause.clone(), None) {
                    tried_s.push(begin.elapsed().as_secs());
                    refusals.note("repair");
                }
                tokio::time::sleep(seconds(1)).await;
            }
            assert_eq!(tried_s, tries_s);
            // Another order has nothing to do with it, and once the game takes one, the next goes out at once.
            assert!(refusals.has("repair") && !refusals.has("refuel") && refusals.allow("refuel", pause.clone(), None));
            refusals.forget("repair");
            assert!(refusals.allow("repair", pause, None));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_full_hold_refusal_waits_for_room_not_time() {
        let pause = Duration::ZERO..=Duration::from_secs(60);
        let mut refusals = Refusals::default();
        refusals.note_room("P1:fuel_print", 14.3, Some(2.0));
        tokio::time::sleep(Duration::from_secs(600)).await;
        assert!(!refusals.allow("P1:fuel_print", pause.clone(), None));
        assert!(!refusals.allow("P1:fuel_print", pause.clone(), Some(14.2)));
        assert!(refusals.allow("P1:fuel_print", pause.clone(), Some(14.3)));
        // If a second hold still made the game refuse it despite enough reported room, fall back to time backoff.
        refusals.note_room("P1:fuel_print", 14.3, Some(20.0));
        assert!(!refusals.waits_for_room("P1:fuel_print"));
        assert!(!refusals.allow("P1:fuel_print", Duration::from_secs(30)..=Duration::MAX, Some(20.0)));
    }

    #[tokio::test(start_paused = true)]
    async fn a_trend_is_due_when_the_rest_runs_out() {
        let half_a_second = Duration::from_millis(500);
        let mut turn = Trend::default();
        assert_eq!(turn.due(1.0, LONGEST), SOON);
        tokio::time::advance(half_a_second).await;
        let due = turn.due(0.6, LONGEST).as_secs_f64();
        assert!((due - 0.75).abs() < 0.01, "0.6 left at 0.8 a second: {due} s");
        tokio::time::advance(half_a_second).await;
        assert_eq!(turn.due(0.6, LONGEST), LONGEST, "a reading that stands still");
        assert_eq!(Trend::default().due(1.0, Duration::ZERO), Duration::ZERO);
    }

    #[test]
    fn a_flight_is_due_when_cruise_and_braking_are_over() {
        let far = Duration::from_secs(60);
        for (left_m, within_m, seconds) in [
            (1_000.0, 50.0, 13.14), // 10.9 s of cruise, then 2.3 s from 155 m down to 50 m
            (1_000.0, 600.0, 5.15), // there before the braking starts
        ] {
            let due = arrival_due(left_m, within_m, 77.7, 4.0, far).as_secs_f64();
            assert!((due - seconds).abs() < 0.05, "within {within_m} m: {due} s");
        }
        assert_eq!(arrival_due(1_000.0, 50.0, 0.0, 4.0, far), far, "not under way yet");
        assert_eq!(arrival_due(1_000.0, 50.0, 77.7, 4.0, LONGEST), LONGEST);
        let coast = coast_due(6_996.0, 200.0, 3.7, far).as_secs_f64();
        assert!((coast - 13.15).abs() < 0.05, "{coast} s");
    }

    #[tokio::test(start_paused = true)]
    async fn patience_counts_the_time_waited_and_looks_only_when_there_is_no_pause() {
        let mut patience = Patience::new(3, LONGEST);
        let looks = std::iter::from_fn(|| patience.lasts(SOON).then_some(())).count();
        assert_eq!(looks, 24, "6 s in quarters of a second");
        let mut patience = Patience::new(3, Duration::ZERO);
        let looks = std::iter::from_fn(|| patience.lasts(Duration::ZERO).then_some(())).count();
        assert_eq!(looks, 3);

        // Events that end waits at once use up no patience.
        let mut client = MockClient::new();
        let mut patience = Patience::new(3, LONGEST);
        for _ in 0..20 {
            client.push_wait("object_added", true);
            assert!(patience.wait(&mut client, &["object_added"], LONGEST).await);
        }
        for _ in 0..3 {
            assert!(patience.wait(&mut client, &["object_added"], LONGEST).await);
        }
        assert!(!patience.wait(&mut client, &["object_added"], LONGEST).await);
    }
}
