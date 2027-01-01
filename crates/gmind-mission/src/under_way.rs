//! Orders that go on beside the daemon's loop.
//!
//! The game takes seconds, and with many hundred stacks in the hold up to half a minute, to answer an order that changes
//! the hold. What it is asked on another connection it answers meanwhile. So such an order gets a connection of its own,
//! and the loop goes on looking at the ship and can get it away.
//!
//! The game's client may pass on an order to fly only after that answer. So an order that takes long waits while the ship
//! may have to leave before it is answered.

use crate::arbiter::{ArbiterWorld, CommandProposal, ResourceSlot, ShipCommand, execute_arbiter_command};
use crate::daemon::{EventSignals, now_ms};
use crate::group_fire::Arms;
use crate::runner::RunOptions;
pub(crate) use gmind_spec::safety::{HoldBlocker, danger_meanwhile_detail};
use crate::safety::{NearbyShipSummary, SafetyLimits, SafetySnapshot};
use crate::step::{FlightTo, Step};
use anyhow::Result;
use ghost_world::shapes::{Vec3, norm, sub};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::future::{Future, poll_fn};
use std::pin::{Pin, pin};
use std::rc::Rc;
use std::task::Poll;
use std::time::Duration;
use tokio::time::Instant;

/// An order that has been given, and what it goes by.
pub(crate) struct Order {
    pub action: Option<crate::telemetry::Action>,
    pub win: CommandProposal,
    pub options: RunOptions,
    /// How far its goal had come before.
    pub before: Value,
    pub started_ms: u64,
}

impl Order {
    pub fn new(win: CommandProposal, options: RunOptions, action: Option<crate::telemetry::Action>) -> Self {
        Self { action, before: options.progress.value(), win, options, started_ms: now_ms() }
    }
}

/// For how long the same failure of an order is counted and not logged again, because an escape repeats its orders at
/// every tick.
const SAME_FAILURE: Duration = Duration::from_secs(10);

/// The last `order_failed` line of each goal and command: when, its error, and how often that came again since.
#[derive(Default)]
pub(crate) struct FailedOrders(HashMap<String, (Instant, String, u32)>);

impl FailedOrders {
    /// Logs why an order of the safety or of the daemon's own failed, and for a cast how far it had come and its last
    /// quote. Those of missions have their own records.
    pub fn log(&mut self, win: &CommandProposal, error: &str, started_ms: u64, options: &RunOptions) {
        if win.priority > 1 {
            return;
        }
        let command = match &win.command {
            ShipCommand::ExecuteStep { step, .. } => json!(step.kind()),
            command => serde_json::to_value(command).map_or(Value::Null, |told| told["cmd"].clone()),
        };
        let key = format!("{} {command}", win.goal_id);
        let mut repeats = 0;
        if let Some((since, last, again)) = self.0.get_mut(&key) {
            if last.as_str() == error && since.elapsed() < SAME_FAILURE {
                *again += 1;
                return;
            }
            repeats = *again;
        }
        self.0.insert(key, (Instant::now(), error.to_owned(), 0));
        let mut what = json!({
            "priority": win.priority,
            "goal_id": win.goal_id,
            "command": command,
            "error": error,
            "seconds": now_ms().saturating_sub(started_ms) as f64 / 1e3,
            "repeats_of_last": repeats,
        });
        if let Some(log) = options.log.as_ref().filter(|_| is_cast(win)) {
            let watch = log.flight_watch();
            if let Some((_, cast)) = watch.last_cast.filter(|(at_ms, _)| *at_ms >= started_ms) {
                what["cast"] = if cast.under_way() {
                    json!({"stage": cast.phase_name.as_deref().unwrap_or("charge"), "left_s": cast.phase_left_s})
                } else {
                    json!({"stage": "turning", "off_rad": cast.off_rad})
                };
            }
            if let Some((_, quote)) = watch.last_cast_quote.filter(|(at_ms, _)| *at_ms >= started_ms) {
                what["quote"] = quote;
            }
        }
        options.log_decision("order_failed", what);
    }
}

/// An order that has a connection of its own.
pub(crate) struct UnderWay {
    pub order: Order,
    /// What the loop saw before it.
    pub world: Rc<ArbiterWorld>,
    since: Instant,
    goes_on: Pin<Box<dyn Future<Output = Result<Value>>>>,
    answer: Option<Result<Value>>,
}

impl UnderWay {
    /// Gives `order` on `client`, which nothing else uses.
    pub fn new(order: Order, world: &ArbiterWorld, base_hull: f64, mut client: impl GhostClient + 'static) -> Self {
        let world = Rc::new(world.clone());
        let (command, options, seen) = (order.win.command.clone(), order.options.clone(), Rc::clone(&world));
        let goes_on = async move { execute_arbiter_command(&mut client, &seen, &command, base_hull, &options).await };
        let goes_on = crate::telemetry::Action::scope(order.action.clone(), goes_on);
        Self { order, world, since: Instant::now(), goes_on: Box::pin(goes_on), answer: None }
    }

    pub fn is_answered(&self) -> bool {
        self.answer.is_some()
    }

    /// Waits for the answer.
    pub async fn answer(&mut self) -> Result<Value> {
        match self.answer.take() {
            Some(answer) => answer,
            None => self.goes_on.as_mut().await,
        }
    }
}

/// Sees the loop through, and what it has given beside itself. An answer that takes longer than a tick ends the loop's
/// wait, so that the next order need not wait for the end of it.
pub(crate) async fn drive<T>(
    this: impl Future<Output = T>,
    under_way: &RefCell<Option<UnderWay>>,
    signals: &EventSignals,
    tick: Duration,
) -> T {
    let mut this = pin!(this);
    poll_fn(|cx| {
        // The loop goes first, because it may give an order or drop one.
        let ended = this.as_mut().poll(cx);
        if let Some(out) = under_way.borrow_mut().as_mut().filter(|out| !out.is_answered())
            && let Poll::Ready(answer) = out.goes_on.as_mut().poll(cx)
        {
            out.answer = Some(answer);
            if out.since.elapsed() >= tick {
                signals.end_wait();
            }
        }
        ended
    })
    .await
}

/// Whether the game takes long to answer an order, because it changes the hold.
pub(crate) fn takes_long(order: &CommandProposal) -> bool {
    refuels(order) || is_for_machine(order)
}

/// How many seconds the game usually takes to answer an order that [takes long](takes_long), with so many stacks in the
/// hold. Half of 424 collects, 425 starts of a job and 589 refuellings took longer.
pub(crate) fn usual_s(order: &CommandProposal, stacks: usize) -> f64 {
    match order.command {
        ShipCommand::CollectCraft { .. } => 1.1 + 0.007 * stacks as f64,
        ShipCommand::StartCraft { .. } => 1.1,
        _ => 3.2,
    }
}

/// How long a stationary ship may hold a mission before a `hold_stuck` notice is emitted.
pub(crate) const HOLD_STUCK_AFTER: Duration = Duration::from_secs(180);
/// Minimum interval between repeated `hold_stuck` notices for the same stationary blocker.
const HOLD_STUCK_REPEAT: Duration = Duration::from_secs(600);
/// Position/distance change (m) above which a holding ship counts as having moved.
const STATIONARY_MOVE_M: f64 = 50.0;
/// Speed (m/s) above which a holding ship counts as moving rather than parked.
const STATIONARY_SPEED_MPS: f64 = 1.0;


/// Actionable notice emitted when the same stationary ship holds a mission for [`HOLD_STUCK_AFTER`].
#[derive(Debug, Clone)]
pub(crate) struct HoldStuckNotice {
    pub goal_id: String,
    pub ball_id: String,
    pub ship_name: String,
    pub distance_m: f64,
    pub stationary_s: u64,
    pub death_chance: f64,
    pub current_max_death_chance: f64,
    pub suggested_max_death_chance: f64,
    pub message: String,
}

impl HoldStuckNotice {
    pub(crate) fn to_json(&self) -> Value {
        json!({
            "goal_id": self.goal_id,
            "ball_id": self.ball_id,
            "ship_name": self.ship_name,
            "distance_m": self.distance_m.round(),
            "stationary_s": self.stationary_s,
            "death_chance": (self.death_chance * 1000.0).round() / 1000.0,
            "max_death_chance": (self.current_max_death_chance * 1000.0).round() / 1000.0,
            "suggested_max_death_chance": self.suggested_max_death_chance,
            "message": self.message,
        })
    }
}

#[derive(Debug, Clone)]
struct TrackedBlocker {
    first_seen: Instant,
    anchor_pos: Option<Vec3>,
    anchor_dist_m: f64,
    last_notified: Option<Instant>,
}

/// Tracks stationary ships holding missions so a wait that cannot end on its own is reported with
/// the ship's name, how long it has stood still, the estimated death chance, and how to proceed.
#[derive(Debug, Default)]
pub(crate) struct HoldStuckTracker {
    entries: HashMap<(String, String), TrackedBlocker>,
}

impl HoldStuckTracker {
    /// Updates stationary-blocker tracking for `goal_id` on the current tick and returns any
    /// notices that are newly due.
    pub(crate) fn observe(
        &mut self,
        goal_id: &str,
        blockers: &[HoldBlocker],
        now: Instant,
    ) -> Vec<HoldStuckNotice> {
        let current_ids: HashSet<&str> = blockers.iter().map(|b| b.ball_id.as_str()).collect();
        self.entries
            .retain(|(g, b), _| g != goal_id || current_ids.contains(b.as_str()));

        let mut notices = Vec::new();
        for b in blockers {
            let key = (goal_id.to_owned(), b.ball_id.clone());
            let moved = b.speed_mps >= STATIONARY_SPEED_MPS
                || self.entries.get(&key).is_some_and(|prev| match (prev.anchor_pos, b.position) {
                    (Some(a), Some(p)) => norm(sub(p, a)) >= STATIONARY_MOVE_M,
                    _ => (b.distance_m - prev.anchor_dist_m).abs() >= STATIONARY_MOVE_M,
                });
            let entry = self.entries.entry(key).or_insert_with(|| TrackedBlocker {
                first_seen: now,
                anchor_pos: b.position,
                anchor_dist_m: b.distance_m,
                last_notified: None,
            });
            if moved {
                entry.first_seen = now;
                entry.anchor_pos = b.position;
                entry.anchor_dist_m = b.distance_m;
                entry.last_notified = None;
                continue;
            }
            let elapsed = now.saturating_duration_since(entry.first_seen);
            if elapsed >= HOLD_STUCK_AFTER
                && entry
                    .last_notified
                    .is_none_or(|at| now.saturating_duration_since(at) >= HOLD_STUCK_REPEAT)
            {
                entry.last_notified = Some(now);
                let stationary_s = elapsed.as_secs();
                let mins = stationary_s as f64 / 60.0;
                let pct = (b.death_chance * 100.0).ceil();
                let limit_pct = b.max_death_chance * 100.0;
                let suggested = (((b.death_chance * 100.0).ceil() / 100.0) + 0.05).min(1.0);
                let suggested = (suggested * 100.0).round() / 100.0;
                let dist_km = b.distance_m / 1_000.0;
                let message = format!(
                    "mission \"{goal_id}\" has been held for {mins:.1} min by stationary ship \"{}\" ({dist_km:.1} km away, {:.0}% estimated chance of dying vs {:.0}% limit): set max_death_chance above {pct:.0}% (for example {suggested:.2}, up to 1.0) on the mission to proceed, or wait until the ship leaves",
                    b.name,
                    b.death_chance * 100.0,
                    limit_pct,
                );
                notices.push(HoldStuckNotice {
                    goal_id: goal_id.to_owned(),
                    ball_id: b.ball_id.clone(),
                    ship_name: b.name.clone(),
                    distance_m: b.distance_m,
                    stationary_s,
                    death_chance: b.death_chance,
                    current_max_death_chance: b.max_death_chance,
                    suggested_max_death_chance: suggested,
                    message,
                });
            }
        }
        notices
    }

    /// Drops tracking entries for any goals not currently held.
    pub(crate) fn retain_goals(&mut self, held_goals: &HashSet<String>) {
        self.entries.retain(|(g, _), _| held_goals.contains(g));
    }
}

/// Why a ship among other players cannot spare the `busy_s` in which it could not leave: if they attacked now, they might
/// kill it before it got away.
pub(crate) fn danger_meanwhile(snap: &SafetySnapshot, limits: &SafetyLimits, busy_s: f64) -> Option<String> {
    let active = crate::safety::players_for_limits(&snap.all_players, limits);
    danger_meanwhile_for(&active, snap, &limits.arms, busy_s, limits.max_death_chance)
}

pub(crate) fn danger_meanwhile_for(
    players: &[NearbyShipSummary],
    snap: &SafetySnapshot,
    arms: &Arms,
    busy_s: f64,
    max_death_chance: f64,
) -> Option<String> {
    danger_meanwhile_detail(players, snap, arms, busy_s, max_death_chance).map(|(why, _)| why)
}


pub(crate) fn refuels(order: &CommandProposal) -> bool {
    matches!(&order.command, ShipCommand::ExecuteStep { step, .. } if matches!(**step, Step::Refuel { .. }))
}

pub(crate) fn is_for_machine(order: &CommandProposal) -> bool {
    matches!(order.resource, ResourceSlot::Printer { .. })
}

/// Whether the order can leave a cast behind when it fails.
pub(crate) fn is_cast(order: &CommandProposal) -> bool {
    match &order.command {
        ShipCommand::EscapeCast => true,
        ShipCommand::ExecuteStep { step, .. } => matches!(
            **step,
            Step::Cast { .. }
                | Step::Flight(FlightTo::Home { .. })
                | Step::Jump { .. }
                | Step::LaidCast { .. }
                | Step::DuoCast { .. }
        ),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parked_blocker(name: &str, pos: [f64; 3], speed_mps: f64) -> HoldBlocker {
        HoldBlocker {
            ball_id: "b-1".into(),
            name: name.into(),
            distance_m: 26_400.0,
            position: Some(pos),
            speed_mps,
            death_chance: 0.11,
            max_death_chance: 0.10,
        }
    }

    #[tokio::test(start_paused = true)]
    async fn hold_stuck_tracker_reports_stationary_blocker_after_threshold_and_resets_on_motion() {
        let mut tracker = HoldStuckTracker::default();
        let t0 = Instant::now();
        let b = parked_blocker("GateWatcher", [26_400.0, 0.0, 0.0], 0.0);

        assert!(tracker.observe("miner-go", std::slice::from_ref(&b), t0).is_empty());
        let t_before = t0 + HOLD_STUCK_AFTER - Duration::from_secs(1);
        assert!(tracker.observe("miner-go", std::slice::from_ref(&b), t_before).is_empty());

        let t_due = t0 + HOLD_STUCK_AFTER;
        let due = tracker.observe("miner-go", std::slice::from_ref(&b), t_due);
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].ship_name, "GateWatcher");
        assert_eq!(due[0].stationary_s, HOLD_STUCK_AFTER.as_secs());
        assert!(due[0].message.contains("GateWatcher"), "{}", due[0].message);
        assert!(due[0].message.contains("max_death_chance"), "{}", due[0].message);

        // Suppressed until repeat interval.
        assert!(tracker.observe("miner-go", std::slice::from_ref(&b), t_due + Duration::from_secs(60)).is_empty());

        // Moving resets the stationary clock.
        let moved = parked_blocker("GateWatcher", [26_500.0, 0.0, 0.0], 0.0);
        assert!(tracker.observe("miner-go", &[moved], t_due + Duration::from_secs(120)).is_empty());
        let still_again = parked_blocker("GateWatcher", [26_500.0, 0.0, 0.0], 0.0);
        assert!(tracker.observe("miner-go", std::slice::from_ref(&still_again), t_due + Duration::from_secs(200)).is_empty());
        let after_reset = tracker.observe(
            "miner-go",
            &[still_again],
            t_due + Duration::from_secs(120) + HOLD_STUCK_AFTER,
        );
        assert_eq!(after_reset.len(), 1);
    }
}
