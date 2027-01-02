//! Modular mission step executors backed by `gmind_client::GhostClient`, `ghost_world`, and
//! `crate::guard`.
//!
//! All executors share an explicit per-run `ExecContext` (no process-global statics), making them
//! re-entrant, parallel-testable with `MockClient`, and directly callable from both single-mission
//! runs and prioritized `stack` schedules.

pub mod can;
pub mod cast;
pub mod dock;
pub mod dodge;
pub mod duo_cast;
pub use duo_cast::{CastIntent, RiderAction, SharedCastPlan, plan_shared_cast, resolve_rider_action};
pub mod flight;
pub mod gate;
pub mod home;
pub mod jump;
pub mod laid_cast;
pub mod leap;
pub mod nav;
pub mod outside;
pub mod pickup;
pub mod repair;
pub mod route;
pub mod scan;
pub mod shade;
pub mod shell;
pub mod shield;
pub mod unseen;
pub mod wait_peer;
pub mod weave;

pub use gmind_spec::escape;
pub use gmind_spec::gun_power;
pub use gmind_spec::pace;
pub use gmind_spec::run_options::Progress;
pub use gmind_spec::wreck_clock;
pub mod combat {
    pub use gmind_spec::ballistics;
    pub use gmind_spec::helm;
    pub use gmind_spec::run_options::{
        CRUISE_MPS, DEFAULT_SLUG_SPEED_MPS, DRILL_MAX_RANGE_M, LAUNCH_S, NAMED_SHIP_KEEP_MIN_M,
        NAMED_SHIP_MIN_M, SHOT_MIN_CAP_MJ, default_drill_reach_m, drill_weapon_range_m,
        is_beam_weapon_name, is_cutting_laser_name, target_is_beam_weapon,
    };
    pub use gmind_spec::track::{self, FightMoves, FightTrack, Track};
}
#[cfg(test)]
pub use gmind_testgame::{creche_game, gun_game, hunter_game, leap_game};

use crate::exec::dock::{DropGoods, Keep};
use crate::exec::gate::{check_signals, check_stop_only, verify_snapshot};
use crate::exec::gun_power::power_gun;
use crate::exec::shell::look_after;
use crate::group_fire::Company;
use crate::runner::RunOptions;
use crate::safety::{
    NearbyShipSummary, SafetyLimits, SafetySnapshot, read_safety_snapshot,
};
use anyhow::Result;
use ghost_world::shapes::{Vec3, norm, sub};
use gmind_client::{GhostClient, HullSince};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::pin::pin;
use std::time::Duration;
use tokio::time::Instant;



/// A flight that ends where the game lists a ship that it did not when the flight set out, by ball id, but an NPC ship
/// of the `expected` kinds, such as those that a drill shoots at.
pub struct Lookout {
    pub listed: HashSet<String>,
    pub expected: Vec<String>,
}

/// How near to a rock its [early beams](EarlyBeams) are lit, and at which speeds. Five lasers hit a rock from 10.5 km
/// at 347 m/s and stayed on it. A ship that hardly moves may be blocked.
const EARLY_BEAM_M: f64 = 10_000.0;
const EARLY_BEAM_MPS: std::ops::RangeInclusive<f64> = 5.0..=350.0;
/// The share of its heat limit at which a laser is put out in flight.
const EARLY_BEAM_HEAT: f64 = 0.92;

/// Lasers that are lit at a rock while the ship still brakes towards it. The cut takes them over.
pub struct EarlyBeams {
    pub lasers: Vec<Value>,
    pub ball_id: String,
    pub centre: Vec3,
    pub radius_m: f64,
    /// The point to aim at, from the centre.
    pub aim: Vec3,
    /// Whether the ship flies straight to the rock on its engines, with no flight order to come.
    pub is_last_flight: bool,
    /// Those that are lit, and since when.
    pub lit: Vec<(Value, Instant)>,
    /// They are lit once for each flight: what goes dark after that is for the cut to light again.
    pub tried: bool,
}

impl EarlyBeams {
    /// Puts out a laser that gets hot. The cut lights it again when it has cooled.
    async fn rest_hot(&mut self, client: &mut impl GhostClient) {
        for (laser, since) in std::mem::take(&mut self.lit) {
            let state = client.call("get_beam_state", json!({"module_id": laser})).await.unwrap_or_default();
            let heat = &state["heat"];
            if heat["overheated"] == true || heat["level"].as_f64().is_some_and(|level| level >= EARLY_BEAM_HEAT) {
                let _ = client.call("stop_mining", json!({"module_id": laser})).await;
            } else {
                self.lit.push((laser, since));
            }
        }
    }

    async fn put_out(&mut self, client: &mut impl GhostClient) {
        for (laser, _) in self.lit.drain(..) {
            let _ = client.call("stop_mining", json!({"module_id": laser})).await;
        }
    }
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
    pub looted_last: Option<(String, usize)>,
    /// When the step gave an order to throw something out of the hold, the first time first.
    pub thrown: Vec<Instant>,
    /// What stays in the hold then, by the pilot's overlay and by the step.
    pub keep: Keep,
    /// Bulk goods to leave behind (jettisoned with floor 0 and proactively after looting/refining),
    /// unless explicitly protected by `keep`.
    pub drop: DropGoods,
    /// What a flight that the step set out on looks out for, when the step asks for that.
    pub lookout: Option<Lookout>,
    /// The lasers that a harvest wants lit on the way to its rock, as soon as they reach it.
    pub early_beams: Option<EarlyBeams>,
    /// If set, a flight toward a rock's shade point stops early within this distance once mild sunlight is observed.
    pub stop_in_mild_sun_m: Option<f64>,
    /// If set, multi-hop point travel stops short as soon as this player `pilot_id` appears in `list_ships`.
    pub stop_on_pilot: Option<u64>,
    /// When the step last [read](Self::read) how the ship is.
    looked: Instant,
    /// What it read then.
    pub seen: Option<SafetySnapshot>,
    /// What the guard found before a Leap was chosen, and when. The travel that leaps goes by it while it is fresh.
    guarded: Option<(Instant, Box<(ghost_world::WorldState, ghost_world::ChainState)>)>,
    /// Where raiders were, by ball id, when a place was last [judged](nav::raid_at) by that, and when that was.
    pub raiders_at: Option<(Instant, HashMap<String, Vec3>)>,
    /// True while an unarmed drill owns the step, so `look` never switches any gun on.
    pub unarmed: bool,
    /// True while an armed combat drill owns the step, so `look` keeps guns armed.
    pub drills: bool,
    /// Always-on projectile dodge overlay shared across blocking step loops.
    pub dodge: crate::exec::dodge::DodgeOverlay,
    /// Cached static collision surroundings within a structure so consecutive legs do not repeat
    /// rate-limited `get_collision_shapes` sweeps or redundant `come_to_rest` stops.
    pub cached_surroundings: Option<crate::exec::route::CachedSurroundings>,
    /// Planned arrival `(target, planned_speed_mps, hard_deadline, dest_is_verified_shade, fallback_shade)`
    /// while actively Leaping (or completing a short post-Leap glide), used to suppress false mortal
    /// `loss_forecast` alarms while on schedule and include planned arrival when an alarm fires.
    pub shaded_leap_plan: Option<(
        ghost_world::shapes::Vec3,
        f64,
        Instant,
        bool,
        Option<ghost_world::shapes::Vec3>,
    )>,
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
            lookout: None,
            early_beams: None,
            stop_in_mild_sun_m: None,
            stop_on_pilot: None,
            looked: Instant::now(),
            seen: None,
            guarded: None,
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
    pub fn sees_others(&self, snap: &SafetySnapshot) -> bool {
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
    pub async fn look(
        &mut self,
        client: &mut impl GhostClient,
        doing: &str,
    ) -> Result<SafetySnapshot> {
        check_stop_only(client, self.options, doing).await?;
        let snap = self.read(client).await?;
        self.finish_look(client, &snap, doing).await?;
        Ok(snap)
    }

    /// Runs the post-read safety checks and maintenance portion of [`Self::look`] on an already-read snapshot.
    pub async fn finish_look(
        &mut self,
        client: &mut impl GhostClient,
        snap: &SafetySnapshot,
        doing: &str,
    ) -> Result<()> {
        let options = self.options;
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
            if let Some(dodge) = self.dodge.evaluate(snap, &ws, &self.limits, now, false, cloaked, false)
                && dodge.mode == "reactive"
            {
                let [x, y, z] = dodge.point;
                let flight = json!({"x": x, "y": y, "z": z, "distance": 50.0, "go_around": dodge.go_around});
                // Lasers take seconds to go out, so they do only when the game refuses the order.
                if client.call("fly_to", flight.clone()).await.is_err() && self.has_early_beams_lit() {
                    self.darken_early_beams(client).await;
                    let _ = client.call("fly_to", flight).await;
                }
            }
        }
        // Only now, since the look tells whether an attack that the game has told of is a danger.
        check_signals(client, options, &self.limits, doing, true).await?;
        verify_snapshot(client, snap, self.baseline_hull_damage, &self.limits, options, &format!("aborted while {doing}")).await?;
        look_after(client, snap, options).await;
        if !self.unarmed {
            power_gun(client, snap, options, self.drills).await;
        }
        Ok(())
    }

    /// The players around the ship, to tell how dangerous `place` is. Where only ships whose speed the game does not tell
    /// speak against it, a ship at rest looks at them a second time, as they may be parked.
    pub async fn company_for(
        &mut self,
        client: &mut impl GhostClient,
        snap: &mut SafetySnapshot,
        place: Vec3,
    ) -> Option<Company> {
        let company = Box::pin(crate::safety::see_company(client, snap, &self.limits)).await?;
        if snap.speed >= crate::safety::CRAFT_PARKED_SPEED_MPS
            || !crate::safety::is_free_if_parked(&company, snap, &self.limits, place)
        {
            return Some(company);
        }
        // (a first look of just now is too near to this one to tell anything)
        let mut samples = self.options.known_ship_speeds();
        samples.retain(|_, sample| sample.verified);
        Box::pin(crate::safety::verify_unknown_player_speeds(client, snap, &mut samples, Duration::from_secs(1))).await;
        self.options.keep_ship_speeds(samples);
        crate::safety::rejudge_company(snap, &self.limits);
        Box::pin(crate::safety::see_company(client, snap, &self.limits)).await
    }

    /// Reads how the ship and its company are.
    pub async fn read(&mut self, client: &mut impl GhostClient) -> Result<SafetySnapshot> {
        let mut snap = read_safety_snapshot(client, &self.limits).await?;
        let active_threat = !snap.aggressors.is_empty()
            || !snap.stronger.is_empty()
            || snap.all_players.iter().any(|p| p.attacking_me || p.targeting_me);
        let needs_active_verify =
            self.limits.beside_parked && snap.all_players.iter().any(|p| !p.speed_known);
        let needs_passive_observe = !active_threat
            && snap.all_players.iter().any(|p| {
                !p.speed_known && crate::safety::may_qualify_for_parked_odds(p, &self.limits, snap.hull_hp)
            });
        let mut rejudge = false;
        if needs_active_verify {
            let mut samples = self.options.known_ship_speeds();
            Box::pin(crate::safety::verify_unknown_player_speeds(
                client,
                &mut snap,
                &mut samples,
                Duration::from_secs(1),
            ))
            .await;
            self.options.keep_ship_speeds(samples);
            rejudge = true;
        } else if needs_passive_observe {
            let mut samples = self.options.known_ship_speeds();
            rejudge = Box::pin(crate::safety::observe_unknown_player_speeds(
                client,
                &mut snap,
                &mut samples,
                &self.limits,
                self.shaded_leap_plan.is_some(),
            ))
            .await;
            self.options.keep_ship_speeds(samples);
        }
        if !snap.is_shaded(self.limits.sunlit_k) {
            self.options
                .note_sunlit_temp(snap.solar_system_id, snap.position, snap.external_k);
        } else if let Some(here) = snap.position
            && let Some(sunlit_k) = crate::exec::route::estimate_sunlit_external_k(&snap, here, self.options)
        {
            snap.thermal_model = Some(snap.thermal_model_for(sunlit_k));
            rejudge |= !snap.all_players.is_empty();
        }
        if rejudge {
            crate::safety::rejudge_company(&mut snap, &self.limits);
        }
        if needs_passive_observe && self.shaded_leap_plan.is_none() {
            crate::safety::wait_for_speeds(&mut snap, &self.limits, &self.options.known_ship_speeds());
        }
        if let Ok(mut lf) = self.options.loss_forecast.lock() {
            let mut dest_is_verified_shade = false;
            let mut fallback_shade = None;
            let shaded_leap_rem_s = self.shaded_leap_plan.and_then(
                |(target, planned_mps, deadline, is_shade, fb_shade)| {
                    dest_is_verified_shade = is_shade;
                    fallback_shade = fb_shade;
                    let now = Instant::now();
                    let deadline_left = deadline.checked_duration_since(now)?.as_secs_f64();
                    let rem_s = match snap.position {
                        Some(here) => {
                            let rem_m =
                                ghost_world::shapes::norm(ghost_world::shapes::sub(target, here));
                            let live_mps = snap
                                .speed
                                .max(snap.max_speed.unwrap_or(0.0))
                                .max(planned_mps);
                            rem_m / live_mps.max(25.0) + 4.0
                        }
                        None => deadline_left,
                    };
                    Some(rem_s)
                },
            );
            lf.update_step_heat_with_context(
                &snap,
                self.options,
                shaded_leap_rem_s,
                dest_is_verified_shade,
                fallback_shade,
            );
        }
        (self.looked, self.seen) = (Instant::now(), Some(snap.clone()));
        Box::pin(self.tend_early_beams(client, &snap)).await;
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

    /// Lights the [early beams](Self::early_beams) once the ship is near and slow enough, under the same checks as
    /// at the start of a cut, and puts them out again while a ship is near their line.
    pub async fn tend_early_beams(&mut self, client: &mut impl GhostClient, snap: &SafetySnapshot) {
        let Some(mut beams) = self.early_beams.take() else { return };
        let left_m = snap.position.map(|here| {
            ghost_world::shapes::norm(ghost_world::shapes::sub(beams.centre, here)) - beams.radius_m
        });
        let in_reach = left_m.is_some_and(|left_m| left_m <= EARLY_BEAM_M) && EARLY_BEAM_MPS.contains(&snap.speed);
        if beams.lit.is_empty() && !(beams.is_last_flight && in_reach) {
            self.early_beams = Some(beams);
            return;
        }
        let [x, y, z] = beams.aim;
        let target = Some(ghost_world::shapes::add(beams.centre, beams.aim));
        let is_free = crate::safety::near_the_beam(client, snap, target).await.is_none();
        if !beams.lit.is_empty() {
            if !is_free {
                beams.put_out(client).await;
            }
            beams.rest_hot(client).await;
        } else if is_free && !beams.tried {
            let zones = &self.options.overlay.avoid_zones;
            let verdict =
                crate::safety::certify_start_mining_live(client, snap, &beams.ball_id, target, zones).await;
            if crate::safety::ensure_certified("early beams", verdict).is_ok() {
                beams.tried = true;
                for laser in &beams.lasers {
                    let on = json!({"module_id": laser, "ball_id": beams.ball_id, "x": x, "y": y, "z": z});
                    if client.call("start_mining", on).await.is_ok() {
                        beams.lit.push((laser.clone(), Instant::now()));
                    }
                }
                self.options.log_decision(
                    "early_beams",
                    json!({"ball_id": beams.ball_id, "lit": beams.lit.len(), "left_m": left_m, "speed": snap.speed}),
                );
            }
        }
        self.early_beams = Some(beams);
    }

    /// Puts out the [early beams](Self::early_beams) before a further flight order, as it is not known whether the game
    /// takes one with a beam on. They stay dark until the cut.
    pub async fn darken_early_beams(&mut self, client: &mut impl GhostClient) {
        if let Some(beams) = &mut self.early_beams {
            beams.is_last_flight = false;
            beams.put_out(client).await;
        }
    }

    pub fn has_early_beams_lit(&self) -> bool {
        self.early_beams.as_ref().is_some_and(|beams| !beams.lit.is_empty())
    }

    /// Whether the ship is in mild sunlight and already within the optional mild-sun stop distance.
    pub fn stops_in_mild_sun(&self, snap: &SafetySnapshot, dist_m: f64) -> bool {
        self.stop_in_mild_sun_m
            .is_some_and(|gap_m| dist_m <= gap_m && snap.is_in_mild_sun(self.limits.sunlit_k))
    }

    /// Lets the [early beams](Self::early_beams) be lit on the flight that was just ordered.
    pub fn allow_early_beams(&mut self) {
        if let Some(beams) = &mut self.early_beams {
            beams.is_last_flight = true;
        }
    }

    /// Ends the [early beams](Self::early_beams) of a flight that leads to no cut. Before an escape they go out after
    /// its first order, as those of a cut do.
    pub async fn drop_early_beams(&mut self, client: &mut impl GhostClient, is_interrupted: bool) {
        let Some(mut beams) = self.early_beams.take() else { return };
        if is_interrupted && self.options.defer_beam_stops_on_escape && beams.lit.len() > 1 {
            self.options.defer_beam_stops(beams.lit.into_iter().map(|(laser, _)| laser).collect());
        } else {
            beams.put_out(client).await;
        }
    }

    /// Time until the ship and its company are due for the next look.
    pub fn look_due(&self) -> Duration {
        self.options.poll_interval.saturating_sub(self.looked.elapsed())
    }

    /// Waits for one of the events `names`, for at most `longest`, and [looks](Self::look) at the ship and its
    /// company meanwhile as often as in flight. `None` when none of the events came.
    pub async fn watch(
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
    pub async fn order(
        &mut self,
        client: &mut impl GhostClient,
        command: &str,
        arguments: Value,
        doing: &str,
    ) -> Result<Result<Value>> {
        let Ok(mut other) = client.beside().await else {
            return Ok(client.call(command, arguments).await);
        };
        self.look_during(client, other.call(command, arguments), doing).await
    }

    /// Sees `work` through, which has a connection of its own, and [looks](Self::look) at the ship and its company
    /// meanwhile as often as in flight.
    async fn look_during<T>(
        &mut self,
        client: &mut impl GhostClient,
        work: impl Future<Output = T>,
        doing: &str,
    ) -> Result<T> {
        let mut work = pin!(work);
        loop {
            tokio::select! {
                biased;
                done = &mut work => return Ok(done),
                event = client.wait_event(&[], self.look_due()) => drop(event?),
            }
            self.look(client, doing).await?;
        }
    }

    /// The ship's Sections as soon as `shows` holds for them, for which they have a minute. After a change of the hull the
    /// game takes long over the list and is silent on the connection that asked for it, so it is asked on one of its own,
    /// and the ship is [looked](Self::look) after meanwhile. The outer error ends the step, as in [`order`](Self::order).
    pub async fn list_sections(
        &mut self,
        client: &mut impl GhostClient,
        doing: &str,
        shows: impl Fn(&[Value]) -> bool,
    ) -> Result<Result<Vec<Value>>> {
        let asked = client.kept().map(|mut kept| {
            kept.sections_asked = Some(Instant::now());
            (kept.hull, kept.hull_changes)
        });
        let (hull, changes) = asked.unwrap_or_default();
        let poll = self.options.poll_interval;
        let listed = match client.beside().await {
            Ok(mut other) => self.look_during(client, sections_that(&mut other, poll, shows), doing).await?,
            // The game has the list of a hull that has not changed at hand.
            Err(_) if hull == HullSince::Listed => sections_that(client, poll, shows).await,
            Err(err) => Err(err.context("after a change of the hull the Sections need a connection of their own")),
        };
        if let Ok(listed) = &listed
            && let Some(mut kept) = client.kept()
        {
            kept.note_sections(listed, changes);
        }
        Ok(listed.map(|listed| listed["sections"].as_array().cloned().unwrap_or_default()))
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

/// How long a change of the hull may take to show in the list of Sections, the time for the list included.
const SECTIONS_SHOW_WITHIN: Duration = Duration::from_secs(60);

/// The first reply of `list_sections` that `shows` what is waited for.
async fn sections_that(client: &mut impl GhostClient, poll: Duration, shows: impl Fn(&[Value]) -> bool) -> Result<Value> {
    let ends = Instant::now() + SECTIONS_SHOW_WITHIN;
    for _ in 0..SECTIONS_SHOW_WITHIN.as_secs() {
        let listed = client.call("list_sections", json!({})).await?;
        if shows(listed["sections"].as_array().map_or(&[], Vec::as_slice)) {
            return Ok(listed);
        }
        if Instant::now() >= ends {
            break;
        }
        pace::wait_out(client, pace::up_to(Duration::from_secs(1), poll)).await;
    }
    anyhow::bail!("list_sections does not show the change of the hull")
}

use gmind_spec::mission::Requirements;
use gmind_spec::resolve::{ASSEMBLY_GRID_SETTLE_MAX_CHECKS, ASSEMBLY_GRID_SETTLE_TIMEOUTS, ASSEMBLY_GRID_SETTLE_WAIT, ResolvedTarget, resolve_target};
use gmind_spec::safety::count_salves_from_value;
use gmind_spec::step::Target;
use ghost_world::shapes::parse_id_string;
/// Resolves `target` against live space objects, waiting briefly for the grid to populate when
/// targeting a named Assembly or `ship_item_id` that is not yet listed (for example right after
/// a cast or gate jump). Combat and stop signals abort the wait immediately via `ctx.watch`.
pub async fn resolve_target_settling(
    client: &mut impl GhostClient,
    target: &Target,
    ctx: &mut crate::exec::ExecContext<'_>,
) -> Result<ResolvedTarget> {
    let first = resolve_target(client, target).await;
    if first.is_ok()
        || !matches!(target, Target::ByAssembly(_) | Target::ByShipItemId(_))
        || ctx.options.poll_interval.is_zero()
    {
        return first;
    }
    let deadline = tokio::time::Instant::now() + ASSEMBLY_GRID_SETTLE_WAIT;
    let slice = crate::exec::pace::up_to(Duration::from_secs(1), ctx.options.poll_interval);
    let mut last_err = first.unwrap_err();
    let mut timeouts = 0usize;
    for _ in 0..ASSEMBLY_GRID_SETTLE_MAX_CHECKS {
        let now = tokio::time::Instant::now();
        if now >= deadline || timeouts >= ASSEMBLY_GRID_SETTLE_TIMEOUTS {
            return Err(last_err);
        }
        let wait = slice.min(deadline - now);
        let event = ctx
            .watch(client, &["object_added"], wait, "waiting for assembly on grid")
            .await?;
        if event.is_none() {
            timeouts += 1;
        }
        match resolve_target(client, target).await {
            Ok(found) => return Ok(found),
            Err(err) => last_err = err,
        }
    }
    Err(last_err)
}

const EVERYWHERE_M: f64 = 1e15;
/// Ids of everything around the ship that is ours, or `None` when the game does not say.
pub async fn own_objects(client: &mut impl GhostClient) -> Option<HashSet<String>> {
    let query = json!({"mine": true, "distance": EVERYWHERE_M});
    let ours = client.call("list_nearby", query).await.ok()?;
    Some(ours["objects"].as_array()?.iter().filter_map(|obj| parse_id_string(&obj["ball_id"])).collect())
}

pub const UNMET: &str = "mission requirement not met";
/// What the ship lacks of what a mission requires, by what the game tells of its modules, its hold and its fuel.
pub fn what_is_lacking(requires: &Requirements, modules: &Value, cargo: &Value, fuel_kg: f64) -> Option<String> {
    let is_fitted = |want: &String| {
        let names = |module: &Value| ["type_name", "group_name", "name"].map(|key| module[key].clone());
        let mut fitted = modules["modules"].as_array().into_iter().flatten().flat_map(names);
        fitted.any(|name| name.as_str().is_some_and(|name| name.eq_ignore_ascii_case(want)))
    };
    let (min_fuel, min_salves) = (requires.min_fuel.unwrap_or(0.0), requires.min_salves.unwrap_or(0));
    let salves = count_salves_from_value(cargo);
    if let Some(module) = requires.modules.iter().find(|want| !is_fitted(want)) {
        Some(format!("missing module \"{module}\""))
    } else if fuel_kg < min_fuel {
        Some(format!("fuel {fuel_kg:.1} is below required {min_fuel:.1}"))
    } else {
        (salves < min_salves).then(|| format!("{salves} Thermal Salve(s) in cargo, mission requires >= {min_salves}"))
    }
}
