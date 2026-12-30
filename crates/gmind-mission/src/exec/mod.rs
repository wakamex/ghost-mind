//! Modular mission step executors backed by `gmind_client::GhostClient`, `ghost_world`, and
//! `crate::guard`.
//!
//! All executors share an explicit per-run `ExecContext` (no process-global statics), making them
//! re-entrant, parallel-testable with `MockClient`, and directly callable from both single-mission
//! runs and prioritized `stack` schedules.

pub mod beam;
pub mod bootstrap;
pub(crate) mod bursts;
pub(crate) mod can;
pub(crate) mod cast;
pub mod combat;
pub(crate) mod craft;
pub mod creche;
#[cfg(test)]
pub(crate) mod creche_game;
pub mod dock;
pub(crate) mod dodge;
pub(crate) mod duo_cast;
pub use duo_cast::{CastIntent, RiderAction, SharedCastPlan, plan_shared_cast, resolve_rider_action};
pub(crate) mod escape;
pub(crate) mod fit;
pub(crate) mod flight;
pub mod gate;
#[cfg(test)]
pub(crate) mod gun_game;
pub mod gun_power;
pub mod harvest;
pub(crate) mod home;
#[cfg(test)]
mod interrupted;
pub(crate) mod jump;
pub(crate) mod laid_cast;
pub mod leap;
#[cfg(test)]
pub(crate) mod hunter_game;
#[cfg(test)]
pub(crate) mod leap_game;
pub mod nav;
pub(crate) mod pace;
pub(crate) mod pickup;
pub(crate) mod repair;
pub(crate) mod route;
pub mod scan;
pub(crate) mod shade;
pub(crate) mod shell;
pub(crate) mod shield;
pub(crate) mod unseen;
pub(crate) mod wait_peer;
pub mod wreck;
pub mod weave;
pub mod wreck_clock;
pub mod wreck_fields;

use crate::exec::dock::{DropGoods, Keep};
use crate::exec::gate::{check_signals, check_stop_only, verify_snapshot};
use crate::exec::gun_power::power_gun;
use crate::exec::shell::look_after;
use crate::runner::RunOptions;
use crate::safety::{
    NearbyShipSummary, ObservedShipSample, SafetyLimits, SafetySnapshot, read_safety_snapshot,
};
use anyhow::Result;
use ghost_world::shapes::{Vec3, norm, sub};
use gmind_client::GhostClient;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::pin::pin;
use std::sync::Mutex;
use std::time::Duration;
use tokio::time::Instant;

/// How far a step has come, in a form of its own. When danger or an error has ended the step, the next try goes on from
/// there.
#[derive(Debug, Default)]
pub struct Progress(Mutex<Value>);

impl Progress {
    pub(crate) fn from(kept: Value) -> Self {
        Self(Mutex::new(kept))
    }

    /// What the last try has left, or the default for a step that begins.
    pub(crate) fn get<T: Default + DeserializeOwned>(&self) -> T {
        serde_json::from_value(self.value()).unwrap_or_default()
    }

    pub(crate) fn set(&self, so_far: &impl Serialize) {
        let value = json!(so_far);
        let mut previous = self.0.lock().expect("nothing panics while holding it");
        if *previous != value {
            crate::telemetry::Action::progress(&value);
            *previous = value;
        }
    }

    pub(crate) fn value(&self) -> Value {
        self.0.lock().expect("nothing panics while holding it").clone()
    }
}

/// A flight that ends where the game lists a ship that it did not when the flight set out, by ball id, but an NPC ship
/// of the `expected` kinds, such as those that a drill shoots at.
pub(crate) struct Lookout {
    pub listed: HashSet<String>,
    pub expected: Vec<String>,
}

/// Per-run mutable state passed into modular step executors (replacing global statics).
pub struct ExecContext<'a> {
    pub baseline_hull_damage: f64,
    pub options: &'a RunOptions,
    /// The limits of `options`, which a step can change for a while.
    pub limits: SafetyLimits,
    /// Chronological `(solar_system_id, position)` breadcrumbs recorded during this run for `Backtrack`.
    pub track: Vec<(u64, Vec3)>,
    /// Container ball IDs already emptied or given up during this run.
    pub emptied_containers: HashSet<String>,
    /// The wreck or container looted last and how many stacks it held, until the ship [has seen it
    /// emptied](dock::see_emptied).
    pub(crate) looted_last: Option<(String, usize)>,
    /// When the step gave an order to throw something out of the hold, the first time first.
    pub(crate) thrown: Vec<Instant>,
    /// What stays in the hold then, by the pilot's overlay and by the step.
    pub(crate) keep: Keep,
    /// Bulk goods to leave behind (jettisoned with floor 0 and proactively after looting/refining),
    /// unless explicitly protected by `keep`.
    pub(crate) drop: DropGoods,
    /// Consecutive position/distance samples for `speed: null` nearby ships (build 3871971+),
    /// used to verify `parked_ok` without re-sleeping on every poll.
    pub observed_ship_samples: HashMap<String, ObservedShipSample>,
    /// What a flight that the step set out on looks out for, when the step asks for that.
    pub(crate) lookout: Option<Lookout>,
    /// If set, multi-hop point travel stops short as soon as this player `pilot_id` appears in `list_ships`.
    pub(crate) stop_on_pilot: Option<u64>,
    /// When the step last [read](Self::read) how the ship is.
    looked: Instant,
    /// What it read then.
    pub(crate) seen: Option<SafetySnapshot>,
    /// Where raiders were, by ball id, when a place was last [judged](nav::raid_at) by that, and when that was.
    pub(crate) raiders_at: Option<(Instant, HashMap<String, Vec3>)>,
    /// True while an unarmed drill owns the step, so `look` never switches any gun on.
    pub(crate) unarmed: bool,
    /// True while an armed combat drill owns the step, so `look` keeps guns armed.
    pub(crate) drills: bool,
    /// Always-on projectile dodge overlay shared across blocking step loops.
    pub(crate) dodge: crate::exec::dodge::DodgeOverlay,
    /// Cached static collision surroundings within a structure so consecutive legs do not repeat
    /// rate-limited `get_collision_shapes` sweeps or redundant `come_to_rest` stops.
    pub(crate) cached_surroundings: Option<crate::exec::route::CachedSurroundings>,
    /// Planned arrival `(verified_shade_target, planned_speed_mps, hard_deadline)` while actively
    /// Leaping (or completing a short post-Leap glide) to a verified atlas shade, used to suppress
    /// false mortal `loss_forecast` alarms when predicted peak temperature stays well below overheat.
    pub(crate) shaded_leap_plan: Option<(ghost_world::shapes::Vec3, f64, Instant)>,
}

impl<'a> ExecContext<'a> {
    pub fn new(baseline_hull_damage: f64, options: &'a RunOptions) -> Self {
        Self {
            baseline_hull_damage,
            options,
            limits: options.limits.clone(),
            track: Vec::new(),
            emptied_containers: HashSet::new(),
            looted_last: None,
            thrown: Vec::new(),
            keep: options.overlay.keep.clone(),
            drop: options.overlay.drop.clone(),
            observed_ship_samples: HashMap::new(),
            lookout: None,
            stop_on_pilot: None,
            looked: Instant::now(),
            seen: None,
            raiders_at: None,
            unarmed: false,
            drills: false,
            dodge: crate::exec::dodge::DodgeOverlay::new(crate::daemon::now_ms()),
            cached_surroundings: None,
            shaded_leap_plan: None,
        }
    }

    /// Whether the game lists a ship in `snap` that it did not when the step set out on its flight, but an NPC ship of
    /// a kind that the step expects, or the `stop_on_pilot` target that a transit step was looking for.
    pub(crate) fn sees_others(&self, snap: &SafetySnapshot) -> bool {
        if let Some(pid) = self.stop_on_pilot
            && snap
                .all_players
                .iter()
                .chain(&snap.friends)
                .chain(&snap.aggressors)
                .any(|ship| ship.pilot_id == Some(pid))
        {
            return true;
        }
        let Some(Lookout { listed, expected }) = &self.lookout else { return false };
        let is_expected = |ship: &&NearbyShipSummary| expected.iter().any(|kind| kind.eq_ignore_ascii_case(&ship.type_name));
        let npcs = snap.npcs.iter().filter(|ship| !(ship.npc && is_expected(ship)));
        npcs.chain(&snap.all_players).any(|ship| !listed.contains(&ship.ball_id))
    }

    /// Looks after the ship while a step waits. Ends the step with an error when a stop was asked for,
    /// or when the ship is in danger, from which it gets away first. `doing` names the step in it.
    /// Otherwise it [sees to the pilot's shell and to the hull](look_after) on the way, and [powers its gun](power_gun)
    /// for a fight that may come.
    pub(crate) async fn look(
        &mut self,
        client: &mut impl GhostClient,
        doing: &str,
    ) -> Result<SafetySnapshot> {
        let options = self.options;
        check_stop_only(client, options, doing).await?;
        let snap = self.read(client).await?;
        // Always-on reactive slug evasion during blocking mission steps (mining, travel, waits).
        if snap.in_space && !snap.cannot_move() {
            let now = crate::daemon::now_ms();
            let ws = ghost_world::safety_filter::WorldState {
                pos: snap.position.unwrap_or_default(),
                cap_mj: snap.capacitor,
                leaping: snap.max_speed.is_some_and(|m| m > 500.0),
                ..ghost_world::safety_filter::WorldState::default()
            };
            let cloaked = options.signals.as_ref().is_some_and(|s| s.is_cloaked());
            if let Some(dodge) = self.dodge.evaluate(&snap, &ws, &self.limits, now, false, cloaked, false)
                && dodge.mode == "reactive"
            {
                let [x, y, z] = dodge.point;
                let _ = client
                    .call("fly_to", json!({"x": x, "y": y, "z": z, "distance": 50.0, "go_around": dodge.go_around}))
                    .await;
            }
        }
        // Only now, since the look tells whether an attack that the game has told of is a danger.
        check_signals(client, options, &self.limits, doing, true).await?;
        verify_snapshot(client, &snap, self.baseline_hull_damage, &self.limits, options, &format!("aborted while {doing}")).await?;
        look_after(client, &snap, options).await;
        if !self.unarmed {
            power_gun(client, &snap, options, self.drills).await;
        }
        Ok(snap)
    }

    /// Reads how the ship and its company are.
    pub(crate) async fn read(&mut self, client: &mut impl GhostClient) -> Result<SafetySnapshot> {
        let mut snap = read_safety_snapshot(client, &self.limits).await?;
        if self.limits.beside_parked
            && snap.all_players.iter().any(|p| !p.speed_known)
        {
            crate::safety::verify_unknown_player_speeds(
                client,
                &mut snap,
                &mut self.observed_ship_samples,
                Duration::from_secs(1),
            )
            .await;
            crate::safety::rejudge_company(&mut snap, &self.limits);
        }
        if !snap.is_shaded(self.limits.sunlit_k) {
            self.options
                .note_sunlit_temp(snap.solar_system_id, snap.position, snap.external_k);
        }
        if let Ok(mut lf) = self.options.loss_forecast.lock() {
            let shaded_leap_rem_s = self.shaded_leap_plan.and_then(|(target, planned_mps, deadline)| {
                let now = Instant::now();
                let deadline_left = deadline.checked_duration_since(now)?.as_secs_f64();
                let rem_s = match snap.position {
                    Some(here) => {
                        let rem_m = ghost_world::shapes::norm(ghost_world::shapes::sub(target, here));
                        let live_mps = snap
                            .speed
                            .max(snap.max_speed.unwrap_or(0.0))
                            .max(planned_mps);
                        rem_m / live_mps.max(25.0) + 4.0
                    }
                    None => deadline_left,
                };
                Some(rem_s)
            });
            lf.update_step_heat_with_plan(&snap, self.options, shaded_leap_rem_s);
        }
        (self.looked, self.seen) = (Instant::now(), Some(snap.clone()));
        if let Some(sightings) = &self.limits.sightings {
            let shielded = snap.cannot_move();
            for shot in sightings.drain_incoming_shots(
                snap.position,
                snap.ship_ball_id.as_deref(),
                &snap.all_players,
                &snap.npcs,
            ) {
                self.options.log_decision(
                    "incoming_shot",
                    json!({
                        "at_ms": shot.at_ms,
                        "fired_ms": shot.fired_ms,
                        "shooter": shot.shooter_label,
                        "shooter_ball_id": shot.shooter_ball_id,
                        "distance_m": shot.distance_m.map(|d| (d * 10.0).round() / 10.0),
                        "miss_m": shot.miss_m.map(|m| (m * 10.0).round() / 10.0),
                        "shield_up": shielded,
                        "aimed_at_us": shot.aimed_at_us,
                        "feral": false,
                    }),
                );
            }
        }
        for outcome in self.dodge.drain_outcomes(&snap, crate::daemon::now_ms()) {
            self.options.log_decision("slug_dodge", outcome);
        }
        // Damage that comes after a repair is new, also where there was as much before.
        self.baseline_hull_damage = self.baseline_hull_damage.min(snap.hull_damage);
        if let Some(position) = snap.position {
            self.record_position(snap.solar_system_id, position);
        }
        Ok(snap)
    }

    /// Time until the ship and its company are due for the next look.
    pub(crate) fn look_due(&self) -> Duration {
        self.options.poll_interval.saturating_sub(self.looked.elapsed())
    }

    /// Waits for one of the events `names`, for at most `longest`, and [looks](Self::look) at the ship and its
    /// company meanwhile as often as in flight. `None` when none of the events came.
    pub(crate) async fn watch(
        &mut self,
        client: &mut impl GhostClient,
        names: &[&str],
        longest: Duration,
        doing: &str,
    ) -> Result<Option<Value>> {
        let reason = crate::telemetry::classify_watch_reason(doing);
        let _planned_wait = self.options.log.as_ref().map(|log| {
            log.planned_wait_with(reason, doing, Some(longest.as_millis() as u64))
        });
        let ends = Instant::now() + longest;
        loop {
            let left = ends.saturating_duration_since(Instant::now());
            let look_due = self.look_due();
            let event = client.wait_event(names, left.min(look_due)).await?;
            // A combat event ends the wait as well.
            if event.as_ref().is_some_and(|event| names.iter().any(|name| event["event"] == *name)) {
                return Ok(event);
            }
            if left <= look_due && event.is_none() {
                return Ok(None);
            }
            self.look(client, doing).await?;
        }
    }

    /// Gives an order that the game can work on for seconds, such as one that changes the hold, and [looks](Self::look) at
    /// the ship and its company meanwhile as often as in flight. The order has a connection of its own for that, or is
    /// waited for without a look where the game takes no other. The outer error ends the step, and the inner one is the
    /// answer of the game.
    pub(crate) async fn order(
        &mut self,
        client: &mut impl GhostClient,
        command: &str,
        arguments: Value,
        doing: &str,
    ) -> Result<Result<Value>> {
        let Ok(mut other) = client.beside().await else {
            return Ok(client.call(command, arguments).await);
        };
        let mut answer = pin!(other.call(command, arguments));
        loop {
            tokio::select! {
                biased;
                answer = &mut answer => return Ok(answer),
                event = client.wait_event(&[], self.look_due()) => drop(event?),
            }
            self.look(client, doing).await?;
        }
    }

    /// Appends a ship position sample when the ship moved at least 25 m from the previous breadcrumb
    /// in the same solar system.
    pub fn record_position(&mut self, system_id: u64, pos: Vec3) {
        if system_id == 0 {
            return;
        }
        let should_push = self
            .track
            .last()
            .is_none_or(|&(sid, prev)| sid != system_id || norm(sub(pos, prev)) >= 25.0);
        if should_push {
            self.track.push((system_id, pos));
            if self.track.len() > 2_000 {
                let excess = self.track.len() - 2_000;
                self.track.drain(0..excess);
            }
        }
    }
}
