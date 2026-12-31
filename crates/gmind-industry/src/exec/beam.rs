//! Cuts rock with a mining beam and keeps the beam on it. The beam cuts where its line first meets rock
//! that is left, so one held on the same point bores a hole and then cuts nothing.


pub use gmind_spec::run_options::{Faces, Rock};

use crate::exec::ExecContext;
use crate::exec::escape::break_off;
use crate::exec::gate::{check_signals, check_step_snapshot};
use crate::exec::harvest::tell_parked_from_moving;
use crate::exec::pace::{Patience, SOON, up_to, wait_for};
use crate::safety::{
    SafetySnapshot, certify_aim_mining_live, certify_start_mining_live,
    ensure_certified, near_the_beam,
};
use anyhow::{Context, Result, anyhow, bail};
use ghost_world::shapes::{Vec3, add, norm, sub};
use gmind_client::{GhostClient, MAX_BATCH_CALLS};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::time::Duration;
use tokio::time::Instant;

/// Within this time after a small swing the beam reports whether it hits (28 of 31 swings).
const SETTLES: Duration = Duration::from_millis(500);
/// How often a beam gets that time when there is no other point to go to. One that slips off its rock is
/// back on it within 3.1 s (30 cuts), or not at all.
const LOOKS_IN_PLACE: usize = 7;
/// How often its line is looked at while a ship keeps the beam off, and how many times at most. Half of the Silphids
/// moved on within 6 to 15 s, and nine of ten within 13 to 33 s.
const SHIP_LOOK: Duration = Duration::from_secs(1);
const SHIP_LOOKS: usize = 30;
/// Minimum time a multi-laser beam stays lit before checking `list_modules.active` for silent server drops.
const ACTIVE_SETTLE: Duration = Duration::from_secs(12);
/// Cadence for checking `list_modules.active` during multi-laser cuts.
const ACTIVE_CHECK_INTERVAL: Duration = Duration::from_secs(12);
/// Backoff before retrying an unlit laser after cooldown/stopping/active vs heat/capacitor refusal.
const RETRY_COOLDOWN: Duration = Duration::from_secs(2);
const RETRY_HEAT_OR_CAP: Duration = Duration::from_secs(5);
/// Minimum capacitor fraction required before relighting dark extra lasers during a multi-laser cut.
const MIN_RELIGHT_CAP_RATIO: f64 = 0.25;

/// How a cut went.
#[derive(Debug, Default)]
pub struct Cut {
    pub seconds: f64,
    /// How often the beam was moved.
    pub moves: usize,
    /// Whether the beam was seen on the rock.
    pub hit: bool,
    /// Whether no aim at the rock hit it any more.
    pub used_up: bool,
    /// How long the beam waited for ships to leave its line, and who did not, which ended the cut.
    pub waited_s: f64,
    pub blocked_by: Option<String>,
    /// How many distinct lasers lit at least once during this cut.
    pub lasers_fired: usize,
}

/// Summary of one `get_beam_state` poll across all currently lit lasers.
struct BeamLook {
    any_firing: bool,
    any_hitting: bool,
    all_miss: bool,
    dark_lit: Vec<usize>,
}

/// One or more mining lasers held together on a shared point of a rock.
struct Beam<'a> {
    lasers: &'a [Value],
    /// Lasers for which `start_mining` succeeded and `stop_mining` has not yet been sent.
    lit: Vec<bool>,
    /// Distinct lasers that lit at least once during this cut.
    ever_lit: Vec<bool>,
    /// Lasers that hit a non-transient refusal on `start_mining` and should not be hammered again.
    refused: Vec<bool>,
    /// When each currently lit laser was started.
    lit_since: Vec<Option<Instant>>,
    /// Earliest time to retry lighting an unlit laser after a transient refusal or drop.
    next_retry: Vec<Option<Instant>>,
    /// Last time `list_modules.active` was checked for silent drops in a multi-laser cut.
    last_active_check: Option<Instant>,
    ball_id: &'a str,
    rock: Option<Rock>,
    /// The point, given from the rock's centre.
    aim: Vec3,
    moves: usize,
    /// How the ship and its company were at the last look, and whether the line of the beam was looked at since.
    snap: SafetySnapshot,
    is_checked: bool,
    /// How long ships near its line have interrupted it, and who did not leave.
    paused: Duration,
    blocked_by: Option<String>,
}

fn is_rock_vanished(why: &str) -> bool {
    why.contains("no object") || why.contains("unknown_object") || why.contains("near your ship")
}

fn is_shield_sealed(why: &str) -> bool {
    why.contains("displacementshieldsealed") || why.contains("displacement shield")
}

fn is_transient_laser_error(why: &str) -> bool {
    [
        "cooldown",
        "active",
        "stopping",
        "cannot activate",
        "cannotactivate",
        "toohot",
        "too hot",
        "overheat",
        "notenoughenergy",
        "not enough energy",
        "capacitor",
    ]
    .iter()
    .any(|reason| why.contains(reason))
}

fn retry_backoff(why: &str) -> Duration {
    if why.contains("toohot")
        || why.contains("too hot")
        || why.contains("overheat")
        || why.contains("notenoughenergy")
        || why.contains("not enough energy")
        || why.contains("capacitor")
    {
        RETRY_HEAT_OR_CAP
    } else {
        RETRY_COOLDOWN
    }
}

/// Holds a single mining laser on a rock for `length`. See [`cut_many`] for the multi-laser version.
pub async fn cut(
    client: &mut impl GhostClient,
    laser: &Value,
    ball_id: &str,
    rock: Option<Rock>,
    length: Duration,
    snap: &SafetySnapshot,
    ctx: &mut ExecContext<'_>,
) -> Result<Cut> {
    cut_many(client, std::slice::from_ref(laser), ball_id, rock, length, snap, ctx).await
}

/// Holds every laser in `lasers` on a shared point of a rock for `length`, from where the last cut there ended.
/// When the beams hit nothing any more they move together across the rock until they hit again, and the time
/// for that is added. Every laser is stopped on normal finish, ship-near-line pause, escape, or error; one
/// laser that is cooling, too hot, or refused does not stop the others.
pub async fn cut_many(
    client: &mut impl GhostClient,
    lasers: &[Value],
    ball_id: &str,
    rock: Option<Rock>,
    length: Duration,
    snap: &SafetySnapshot,
    ctx: &mut ExecContext<'_>,
) -> Result<Cut> {
    if lasers.is_empty() {
        bail!("no cutting laser selected");
    }
    let options = ctx.options;
    let aim = rock.map_or([0.0; 3], |rock| options.faces.of(&rock));
    let n = lasers.len();
    let (snap, paused, since) = (snap.clone(), Duration::ZERO, Instant::now());
    let mut beam = Beam {
        lasers,
        lit: vec![false; n],
        ever_lit: vec![false; n],
        refused: vec![false; n],
        lit_since: vec![None; n],
        next_retry: vec![None; n],
        last_active_check: None,
        ball_id,
        rock,
        aim,
        moves: 0,
        snap,
        is_checked: true,
        paused,
        blocked_by: None,
    };
    let is_free = beam.has_free_line(client, ctx).await?;
    let (waited, mut cut) = (since.elapsed(), Cut::default());
    if is_free {
        let zones = &options.overlay.avoid_zones;
        let start = certify_start_mining_live(client, &beam.snap, ball_id, beam.target(aim), zones).await;
        ensure_certified("harvest", start)?;
        if beam.turn_on(client, ctx).await? {
            match beam.hold(client, length, ctx).await {
                Ok(held) => {
                    beam.stop_all_normal(client, ctx).await?;
                    cut = held;
                }
                Err(err) => {
                    beam.stop_all_urgent(client).await;
                    return Err(err);
                }
            }
        } else {
            cut.used_up = true;
        }
    }
    let lasers_fired = beam.ever_lit_count();
    Ok(Cut {
        waited_s: (waited + beam.paused).as_secs_f64(),
        blocked_by: beam.blocked_by,
        lasers_fired,
        ..cut
    })
}

impl Beam<'_> {
    /// Where in space a point of the rock is.
    fn target(&self, aim: Vec3) -> Option<Vec3> {
        self.rock.map(|rock| add(rock.centre, aim))
    }

    fn any_lit(&self) -> bool {
        self.lit.iter().any(|&on| on)
    }

    fn ever_lit_count(&self) -> usize {
        self.ever_lit.iter().filter(|&&on| on).count()
    }

    fn capacitor_ok(&self) -> bool {
        self.snap.capacitor_capacity <= 0.0
            || self.snap.capacitor / self.snap.capacitor_capacity >= MIN_RELIGHT_CAP_RATIO
    }

    async fn stop_one(&mut self, client: &mut impl GhostClient, idx: usize) {
        if self.lit[idx] {
            let _ = client.call("stop_mining", json!({"module_id": self.lasers[idx]})).await;
            self.lit[idx] = false;
            self.lit_since[idx] = None;
        }
    }

    /// Stops every lit laser concurrently over `client` and companion `beside()` connections so
    /// escaping from danger waits for at most one `stop_mining` settle window instead of N
    /// sequential stops. Falls back to sequential stops on single-connection clients.
    async fn stop_all_urgent(&mut self, client: &mut impl GhostClient) {
        let lit_indices: Vec<usize> = (0..self.lasers.len()).filter(|&i| self.lit[i]).collect();
        if lit_indices.is_empty() {
            return;
        }
        if lit_indices.len() == 1 {
            self.stop_one(client, lit_indices[0]).await;
            return;
        }
        let mut extras = Vec::with_capacity(lit_indices.len() - 1);
        for _ in 1..lit_indices.len() {
            match client.beside().await {
                Ok(link) => extras.push(link),
                Err(_) => break,
            }
        }
        if extras.is_empty() {
            for idx in lit_indices {
                self.stop_one(client, idx).await;
            }
            return;
        }
        let wave_size = 1 + extras.len();
        for chunk in lit_indices.chunks(wave_size) {
            let primary_id = self.lasers[chunk[0]].clone();
            let extra_ids: Vec<Value> = chunk[1..].iter().map(|&idx| self.lasers[idx].clone()).collect();
            for &idx in chunk {
                self.lit[idx] = false;
                self.lit_since[idx] = None;
            }
            let primary = client.call("stop_mining", json!({"module_id": primary_id}));
            let others = extras.iter_mut().zip(extra_ids).map(|(link, id)| async move {
                let _ = link.call("stop_mining", json!({"module_id": id})).await;
            });
            let _ = futures_util::future::join(primary, futures_util::future::join_all(others)).await;
        }
    }

    /// Stops every lit laser at a normal cut finish, running stops concurrently across `beside()`
    /// links when available and checking danger/signals between sequential stops (and after stopping).
    async fn stop_all_normal(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
    ) -> Result<()> {
        let lit_indices: Vec<usize> = (0..self.lasers.len()).filter(|&i| self.lit[i]).collect();
        if lit_indices.is_empty() {
            return Ok(());
        }
        if lit_indices.len() == 1 {
            self.stop_one(client, lit_indices[0]).await;
            return Ok(());
        }
        let mut extras = Vec::with_capacity(lit_indices.len() - 1);
        for _ in 1..lit_indices.len() {
            match client.beside().await {
                Ok(link) => extras.push(link),
                Err(_) => break,
            }
        }
        if extras.is_empty() {
            for (pos, idx) in lit_indices.into_iter().enumerate() {
                if pos > 0 {
                    self.check_danger(client, ctx, true).await?;
                }
                self.stop_one(client, idx).await;
            }
            self.check_danger(client, ctx, true).await?;
            return Ok(());
        }
        let wave_size = 1 + extras.len();
        for (wave_idx, chunk) in lit_indices.chunks(wave_size).enumerate() {
            if wave_idx > 0
                && let Err(err) = self.check_danger(client, ctx, true).await
            {
                drop(extras);
                return Err(err);
            }
            let primary_id = self.lasers[chunk[0]].clone();
            let extra_ids: Vec<Value> = chunk[1..].iter().map(|&idx| self.lasers[idx].clone()).collect();
            for &idx in chunk {
                self.lit[idx] = false;
                self.lit_since[idx] = None;
            }
            let primary = client.call("stop_mining", json!({"module_id": primary_id}));
            let others = extras.iter_mut().zip(extra_ids).map(|(link, id)| async move {
                let _ = link.call("stop_mining", json!({"module_id": id})).await;
            });
            let _ = futures_util::future::join(primary, futures_util::future::join_all(others)).await;
        }
        drop(extras);
        self.check_danger(client, ctx, true).await?;
        Ok(())
    }

    /// Whether the beam hits nothing, or something in front of the asteroid or behind it. The far side of
    /// its other rocks is at most two radii away, and the ship moves between two reads.
    fn misses(&self, state: &Value) -> bool {
        let seen = self.rock.zip(self.snap.position).zip(state["reach"].as_f64());
        let elsewhere = seen.is_some_and(|((rock, ship), reach)| {
            (reach - norm(sub(rock.centre, ship))).abs() > 3.0 * rock.radius_m
        });
        elsewhere || state["hitting"] == false
    }

    async fn hold(
        &mut self,
        client: &mut impl GhostClient,
        length: Duration,
        ctx: &mut ExecContext<'_>,
    ) -> Result<Cut> {
        let options = ctx.options;
        let started = Instant::now();
        let looks = length.as_secs().div_ceil(2).clamp(1, options.max_flight_polls.max(1) as u64);
        let poll = options.poll_interval;
        let mut patience = Patience::new(looks as usize, up_to(Duration::from_secs(2), poll));
        let mut searched = Duration::ZERO;
        let mut cut = Cut::default();
        loop {
            let ends = length + searched + self.paused;
            let left = ends.saturating_sub(started.elapsed());
            let events = ["beam_failed", "beam_hit_changed", "module_empty"];
            if !patience.wait(client, &events, left.min(poll)).await || started.elapsed() >= ends {
                break;
            }
            let look = self.look(client, None, ctx).await?;
            if !look.any_firing || !self.spares_ships(client, ctx).await? {
                break;
            }
            if self.lasers.len() > 1 {
                let now = Instant::now();
                for idx in look.dark_lit {
                    self.lit[idx] = false;
                    self.lit_since[idx] = None;
                    self.next_retry[idx] = Some(now + RETRY_COOLDOWN);
                }
                self.relight_dark(client, ctx).await?;
            }
            if !look.all_miss {
                cut.hit |= look.any_hitting;
                continue;
            }
            // Among crumbs the search takes longer than the cutting.
            if searched >= length {
                break;
            }
            let since = Instant::now();
            if !self.find_rock(client, ctx).await? {
                cut.used_up = self.blocked_by.is_none();
                break;
            }
            cut.hit = true;
            searched += since.elapsed();
        }
        cut.seconds = started.elapsed().saturating_sub(self.paused).as_secs_f64();
        cut.moves = self.moves;
        Ok(cut)
    }

    /// Waits until no ship is near the line of the beam, which is off. False when one stays there.
    async fn has_free_line(&mut self, client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<bool> {
        let look = up_to(SHIP_LOOK, ctx.options.poll_interval);
        let mut patience = Patience::new(SHIP_LOOKS, look);
        let mut blocked = None;
        while let Some(who) = near_the_beam(client, &self.snap, self.target(self.aim)).await {
            if let Some(log) = &ctx.options.log {
                blocked.get_or_insert_with(|| crate::telemetry::Interval::new(log, crate::telemetry::Wait::AnotherAsset,
                    json!({"until":"beam_line_clear","timeout_ms":look.as_millis()*SHIP_LOOKS as u128})));
            }
            if !patience.wait(client, &[], look).await {
                self.blocked_by = Some(who);
                return Ok(false);
            }
            self.look(client, None, ctx).await?;
        }
        Ok(true)
    }

    /// Interrupts every beam while a ship is near its line, of which each look at the company tells anew.
    /// False when one stays there.
    async fn spares_ships(&mut self, client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<bool> {
        if std::mem::replace(&mut self.is_checked, true)
            || near_the_beam(client, &self.snap, self.target(self.aim)).await.is_none()
        {
            return Ok(true);
        }
        let since = Instant::now();
        self.stop_all_urgent(client).await;
        let is_free = self.has_free_line(client, ctx).await?;
        let resumed = if is_free {
            self.turn_on(client, ctx).await?
        } else {
            false
        };
        self.paused += since.elapsed();
        Ok(resumed)
    }

    /// Moves all lit beams together when they hit nothing until rock is found again. False when no aim hits,
    /// and when ships near the line keep it from finding out.
    async fn find_rock(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
    ) -> Result<bool> {
        let options = ctx.options;
        let seen = self.rock.zip(self.snap.position);
        let around = seen.map_or_else(Vec::new, |(rock, ship)| rock.aims_around(self.aim, ship));
        let in_place = if around.is_empty() { LOOKS_IN_PLACE } else { 1 };
        let mut in_the_way = None;
        for aim in std::iter::repeat_n(self.aim, in_place).chain(around) {
            if aim != self.aim {
                let (Some(from), Some(to)) = (self.target(self.aim), self.target(aim)) else {
                    break;
                };
                let zones = &options.overlay.avoid_zones;
                let id = self.ball_id;
                let swing = certify_aim_mining_live(client, &self.snap, id, from, to, zones).await;
                let is_refused = ensure_certified("harvest", swing).is_err();
                let near = near_the_beam(client, &self.snap, Some(to)).await;
                if is_refused || near.is_some() {
                    in_the_way = near.or(in_the_way);
                    continue;
                }
                let lit_now: Vec<usize> = (0..self.lasers.len()).filter(|&i| self.lit[i]).collect();
                let mut moved = 0usize;
                for idx in lit_now {
                    let point = json!({"module_id": self.lasers[idx], "x": aim[0], "y": aim[1], "z": aim[2]});
                    if client.call("aim_mining", point).await.is_ok() {
                        moved += 1;
                    } else if self.lasers.len() > 1 {
                        self.lit[idx] = false;
                        self.lit_since[idx] = None;
                        self.next_retry[idx] = Some(Instant::now() + RETRY_COOLDOWN);
                    }
                }
                if moved == 0 {
                    // The game has dropped the beam(s), which the next look shows.
                    return Ok(true);
                }
                self.aim = aim;
                self.moves += 1;
            }
            // What the beam crosses on its way says nothing about the aim, so no event ends this wait.
            wait_for(client, &[], up_to(SETTLES, options.poll_interval)).await;
            let look = self.look(client, None, ctx).await?;
            if !look.any_firing {
                return Ok(true);
            }
            if !look.all_miss {
                if let Some((rock, face)) = self.rock.zip(self.target(self.aim)) {
                    options.faces.keep(rock, face);
                }
                return Ok(true);
            }
        }
        self.blocked_by = in_the_way;
        Ok(false)
    }

    /// Relights dark lasers during a multi-laser cut once off cooldown and with healthy capacitor.
    async fn relight_dark(&mut self, client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<()> {
        if self.lasers.len() <= 1 {
            return Ok(());
        }
        let now = Instant::now();
        let due_active_check = self
            .last_active_check
            .is_none_or(|t| now.saturating_duration_since(t) >= ACTIVE_CHECK_INTERVAL)
            && self
                .lit_since
                .iter()
                .enumerate()
                .any(|(i, t)| self.lit[i] && t.is_some_and(|at| now.saturating_duration_since(at) >= ACTIVE_SETTLE));
        if due_active_check {
            self.last_active_check = Some(now);
            if let Ok(mods) = client.call("list_modules", json!({})).await
                && let Some(arr) = mods["modules"].as_array()
            {
                let dropped: Vec<usize> = (0..self.lasers.len())
                    .filter(|&i| {
                        self.lit[i]
                            && self.lit_since[i]
                                .is_some_and(|at| now.saturating_duration_since(at) >= ACTIVE_SETTLE)
                            && arr.iter().any(|m| {
                                m["module_id"] == self.lasers[i] && m.get("active") == Some(&json!(false))
                            })
                    })
                    .collect();
                for idx in dropped {
                    self.stop_one(client, idx).await;
                    self.next_retry[idx] = Some(now + RETRY_COOLDOWN);
                }
            }
        }

        let candidates: Vec<usize> = (0..self.lasers.len())
            .filter(|&i| {
                !self.lit[i]
                    && !self.refused[i]
                    && self.next_retry[i].is_none_or(|at| at <= now)
            })
            .collect();
        if candidates.is_empty() || !self.capacitor_ok() {
            return Ok(());
        }

        let cooling = self.cooling_set(client).await;
        let [x, y, z] = self.aim;
        let mut attempted = 0usize;
        for idx in candidates {
            if cooling.contains(&idx) {
                continue;
            }
            if attempted > 0 {
                self.check_danger(client, ctx, true).await?;
            }
            attempted += 1;
            let on = json!({"module_id": self.lasers[idx], "ball_id": self.ball_id, "x": x, "y": y, "z": z});
            match client.call("start_mining", on).await {
                Ok(_) => {
                    self.lit[idx] = true;
                    self.ever_lit[idx] = true;
                    self.lit_since[idx] = Some(now);
                    self.next_retry[idx] = None;
                }
                Err(err) => {
                    let why = format!("{err:#}").to_ascii_lowercase();
                    if is_rock_vanished(&why) || is_shield_sealed(&why) {
                        break;
                    }
                    if is_transient_laser_error(&why) {
                        if why.contains("active") {
                            let _ = client.call("stop_mining", json!({"module_id": self.lasers[idx]})).await;
                        }
                        self.next_retry[idx] = Some(now + retry_backoff(&why));
                    } else {
                        self.refused[idx] = true;
                        ctx.options.log_decision(
                            "harvest_laser_refused",
                            json!({"module_id": self.lasers[idx], "error": format!("{err:#}")}),
                        );
                    }
                }
            }
        }
        if attempted > 1 {
            self.check_danger(client, ctx, true).await?;
        }
        Ok(())
    }

    /// Turns on every ready laser on the shared aim point. Returns `Ok(true)` once at least one laser
    /// lights (skipping any individual laser that is cooling, too hot, or refused without stopping the
    /// others). Returns `Ok(false)` when the target rock vanished before cutting started.
    async fn turn_on(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
    ) -> Result<bool> {
        let poll = ctx.options.poll_interval;
        let mut patience = Patience::new(3, poll.min(Duration::from_secs(3)));
        let [x, y, z] = self.aim;
        let mut refused_err = None;
        loop {
            let cooling = self.cooling_set(client).await;
            let now = Instant::now();
            let mut attempted = 0usize;
            for idx in 0..self.lasers.len() {
                if self.lit[idx] || self.refused[idx] || cooling.contains(&idx) {
                    continue;
                }
                if attempted > 0 {
                    self.check_danger(client, ctx, true).await?;
                }
                attempted += 1;
                let on = json!({"module_id": self.lasers[idx], "ball_id": self.ball_id, "x": x, "y": y, "z": z});
                match client.call("start_mining", on).await {
                    Ok(_) => {
                        self.lit[idx] = true;
                        self.ever_lit[idx] = true;
                        self.lit_since[idx] = Some(now);
                        self.next_retry[idx] = None;
                    }
                    Err(err) => {
                        let why = format!("{err:#}").to_ascii_lowercase();
                        if is_rock_vanished(&why) {
                            self.stop_all_urgent(client).await;
                            return Ok(false);
                        }
                        if is_shield_sealed(&why) {
                            self.stop_all_urgent(client).await;
                            return Err(err).context("start_mining failed");
                        }
                        if is_transient_laser_error(&why) {
                            if why.contains("active") {
                                let _ = client.call("stop_mining", json!({"module_id": self.lasers[idx]})).await;
                            }
                            self.next_retry[idx] = Some(now + retry_backoff(&why));
                            refused_err = Some(err);
                        } else {
                            self.refused[idx] = true;
                            ctx.options.log_decision(
                                "harvest_laser_refused",
                                json!({"module_id": self.lasers[idx], "error": format!("{err:#}")}),
                            );
                            refused_err = Some(err);
                        }
                    }
                }
            }
            if attempted > 1 {
                self.check_danger(client, ctx, true).await?;
            }
            if self.any_lit() {
                return Ok(true);
            }
            if self.refused.iter().all(|&r| r) {
                let err = refused_err.unwrap_or_else(|| anyhow!("all lasers refused"));
                return Err(err).context("start_mining failed");
            }
            let _cooldown = ctx.options.log.as_ref().map(|log| crate::telemetry::Interval::new(
                log, crate::telemetry::Wait::Cooldown, json!({"until":"laser_ready","retry":refused_err.is_some()})
            ));
            // No event tells when the laser is ready.
            if !patience.wait(client, &[], SOON.min(poll)).await {
                let err = refused_err.unwrap_or_else(|| anyhow!("the laser stays on cooldown"));
                return Err(err).context("start_mining failed");
            }
            if let Err(err) = check_signals(client, ctx.options, &ctx.limits, "harvest", false).await {
                self.stop_all_urgent(client).await;
                return Err(err);
            }
        }
    }

    async fn cooling_set(&self, client: &mut impl GhostClient) -> HashSet<usize> {
        let abilities = client.call("list_abilities", json!({})).await.unwrap_or_default();
        let mut out = HashSet::new();
        for module in abilities["modules"].as_array().into_iter().flatten() {
            if module["cooldown"] != true {
                continue;
            }
            for (idx, laser) in self.lasers.iter().enumerate() {
                if module["module_id"] == *laser {
                    out.insert(idx);
                }
            }
        }
        out
    }

    /// Checks signals and refreshes the safety snapshot when due or when a Pipe 1 combat hit/lock
    /// arrived while `stands_raiders` defers blind `check_signals` cuts to `check_step_snapshot`.
    /// Stops every lit laser urgently before returning any abort error.
    async fn check_danger(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
        between_orders: bool,
    ) -> Result<()> {
        if let Err(err) = check_signals(client, ctx.options, &ctx.limits, "harvest", false).await {
            self.stop_all_urgent(client).await;
            return Err(err);
        }
        let combat_pending = ctx
            .options
            .signals
            .as_ref()
            .is_some_and(|s| s.tells_of_hit() || s.tells_of_lock());
        let due = ctx.look_due().is_zero() && (!between_orders || !ctx.options.poll_interval.is_zero());
        if due || combat_pending {
            (self.snap, self.is_checked) = (ctx.read(client).await?, false);
            tell_parked_from_moving(client, &mut self.snap, ctx).await;
        }
        if let Err(reasons) = check_step_snapshot(
            client,
            &self.snap,
            ctx.baseline_hull_damage,
            &ctx.limits,
            ctx.options,
        ) {
            self.stop_all_urgent(client).await;
            let label = "aborted during harvest";
            return Err(break_off(client, label, &reasons).await);
        }
        Ok(())
    }

    /// Looks after the ship during a cut, as often as in flight, and reads the state of every lit beam.
    /// Turns every beam off before the step ends for a stop or a signal from the game, and before the
    /// ship gets away from a danger.
    async fn look(
        &mut self,
        client: &mut impl GhostClient,
        _signal: Option<(bool, String)>,
        ctx: &mut ExecContext<'_>,
    ) -> Result<BeamLook> {
        self.check_danger(client, ctx, false).await?;
        let lit_indices: Vec<usize> = (0..self.lasers.len()).filter(|&i| self.lit[i]).collect();
        if lit_indices.is_empty() {
            return Ok(BeamLook {
                any_firing: false,
                any_hitting: false,
                all_miss: true,
                dark_lit: Vec::new(),
            });
        }
        let mut states: Vec<(usize, Value)> = Vec::with_capacity(lit_indices.len());
        if lit_indices.len() == 1 {
            let idx = lit_indices[0];
            let state = client
                .call("get_beam_state", json!({"module_id": self.lasers[idx]}))
                .await
                .unwrap_or_default();
            states.push((idx, state));
        } else {
            for chunk in lit_indices.chunks(MAX_BATCH_CALLS) {
                let asks: Vec<(&str, Value)> = chunk
                    .iter()
                    .map(|&idx| ("get_beam_state", json!({"module_id": self.lasers[idx]})))
                    .collect();
                match client.call_batch(&asks).await {
                    Ok(replies) => {
                        for (&idx, reply) in chunk.iter().zip(replies) {
                            states.push((idx, reply.unwrap_or_default()));
                        }
                    }
                    Err(_) => {
                        for &idx in chunk {
                            let state = client
                                .call("get_beam_state", json!({"module_id": self.lasers[idx]}))
                                .await
                                .unwrap_or_default();
                            states.push((idx, state));
                        }
                    }
                }
            }
        }
        let mut any_firing = false;
        let mut any_hitting = false;
        let mut all_miss = true;
        let mut dark_lit = Vec::new();
        for (idx, state) in states {
            if state["firing"] == false {
                dark_lit.push(idx);
                continue;
            }
            any_firing = true;
            if !self.misses(&state) {
                all_miss = false;
                any_hitting |= state["hitting"] == true;
            }
        }
        Ok(BeamLook { any_firing, any_hitting, all_miss, dark_lit })
    }
}

