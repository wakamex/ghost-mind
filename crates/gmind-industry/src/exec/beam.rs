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
use anyhow::{Context, Result, anyhow};
use ghost_world::shapes::{Vec3, add, norm, sub};
use gmind_client::GhostClient;
use serde_json::{Value, json};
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
}

/// The beam of a laser, held on a point of a rock.
struct Beam<'a> {
    laser: &'a Value,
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

/// Holds the beam on a rock for `length`, from where the last cut there ended. When it hits nothing any
/// more it moves across the rock until it does, and the time for that is added. It is off while another ship is near its
/// line, because a Silphid that it touches brings its Guard down on the ship.
pub async fn cut(
    client: &mut impl GhostClient,
    laser: &Value,
    ball_id: &str,
    rock: Option<Rock>,
    length: Duration,
    snap: &SafetySnapshot,
    ctx: &mut ExecContext<'_>,
) -> Result<Cut> {
    let options = ctx.options;
    let aim = rock.map_or([0.0; 3], |rock| options.faces.of(&rock));
    let (snap, paused, since) = (snap.clone(), Duration::ZERO, Instant::now());
    let mut beam = Beam { laser, ball_id, rock, aim, moves: 0, snap, is_checked: true, paused, blocked_by: None };
    let is_free = beam.has_free_line(client, ctx).await?;
    let (waited, mut cut) = (since.elapsed(), Cut::default());
    if is_free {
        let zones = &options.overlay.avoid_zones;
        let start = certify_start_mining_live(client, &beam.snap, ball_id, beam.target(aim), zones).await;
        ensure_certified("harvest", start)?;
        if beam.turn_on(client, ctx).await? {
            let held = beam.hold(client, length, ctx).await;
            let _ = client.call("stop_mining", json!({"module_id": laser})).await;
            cut = held?;
        } else {
            cut.used_up = true;
        }
    }
    Ok(Cut { waited_s: (waited + beam.paused).as_secs_f64(), blocked_by: beam.blocked_by, ..cut })
}

impl Beam<'_> {
    /// Where in space a point of the rock is.
    fn target(&self, aim: Vec3) -> Option<Vec3> {
        self.rock.map(|rock| add(rock.centre, aim))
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
            let state = self.look(client, None, ctx).await?;
            if state["firing"] == false || !self.spares_ships(client, ctx).await? {
                break;
            }
            if !self.misses(&state) {
                cut.hit |= state["hitting"] == true;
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

    /// Interrupts the beam while a ship is near its line, of which each look at the company tells anew. False when one
    /// stays there.
    async fn spares_ships(&mut self, client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<bool> {
        if std::mem::replace(&mut self.is_checked, true)
            || near_the_beam(client, &self.snap, self.target(self.aim)).await.is_none()
        {
            return Ok(true);
        }
        let since = Instant::now();
        let _ = client.call("stop_mining", json!({"module_id": self.laser})).await;
        let is_free = self.has_free_line(client, ctx).await?;
        let resumed = if is_free {
            self.turn_on(client, ctx).await?
        } else {
            false
        };
        self.paused += since.elapsed();
        Ok(resumed)
    }

    /// Moves a beam that hits nothing until it is on the rock again. False when it hits nowhere, and when ships near the
    /// line keep it from finding out.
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
                let point = json!({"module_id": self.laser, "x": aim[0], "y": aim[1], "z": aim[2]});
                if client.call("aim_mining", point).await.is_err() {
                    // The game has dropped the beam, which the next look at it shows.
                    return Ok(true);
                }
                self.aim = aim;
                self.moves += 1;
            }
            // What the beam crosses on its way says nothing about the aim, so no event ends this wait.
            wait_for(client, &[], up_to(SETTLES, options.poll_interval)).await;
            let state = self.look(client, None, ctx).await?;
            if !self.misses(&state) {
                if let Some((rock, face)) = self.rock.zip(self.target(self.aim)) {
                    options.faces.keep(rock, face);
                }
                return Ok(true);
            }
        }
        self.blocked_by = in_the_way;
        Ok(false)
    }

    /// Turns the beam on, as soon as the laser is over the cooldown from its last cut.
    /// Returns `Ok(false)` when the target rock vanished before the beam started.
    async fn turn_on(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
    ) -> Result<bool> {
        let poll = ctx.options.poll_interval;
        let mut patience = Patience::new(3, poll.min(Duration::from_secs(3)));
        let [x, y, z] = self.aim;
        let on = json!({"module_id": self.laser, "ball_id": self.ball_id, "x": x, "y": y, "z": z});
        let mut refused = None;
        loop {
            if !self.cooling(client).await {
                let Err(err) = client.call("start_mining", on.clone()).await else {
                    return Ok(true);
                };
                let why = format!("{err:#}").to_ascii_lowercase();
                if why.contains("no object")
                    || why.contains("unknown_object")
                    || why.contains("near your ship")
                {
                    return Ok(false);
                }
                let passing = ["cooldown", "active", "stopping", "cannot activate", "cannotactivate"];
                if !passing.iter().any(|reason| why.contains(reason)) {
                    return Err(err).context("start_mining failed");
                }
                if why.contains("active") {
                    let _ = client.call("stop_mining", json!({"module_id": self.laser})).await;
                }
                refused = Some(err);
            }
            let _cooldown = ctx.options.log.as_ref().map(|log| crate::telemetry::Interval::new(
                log, crate::telemetry::Wait::Cooldown, json!({"until":"laser_ready","retry":refused.is_some()})
            ));
            // No event tells when the laser is ready.
            if !patience.wait(client, &[], SOON.min(poll)).await {
                let err = refused.unwrap_or_else(|| anyhow!("the laser stays on cooldown"));
                return Err(err).context("start_mining failed");
            }
            if let Err(err) = check_signals(client, ctx.options, &ctx.limits, "harvest", false).await {
                let _ = client.call("stop_mining", json!({"module_id": self.laser})).await;
                return Err(err);
            }
        }
    }

    async fn cooling(&self, client: &mut impl GhostClient) -> bool {
        let abilities = client.call("list_abilities", json!({})).await.unwrap_or_default();
        let mut modules = abilities["modules"].as_array().into_iter().flatten();
        modules.any(|module| module["module_id"] == *self.laser && module["cooldown"] == true)
    }

    /// Looks after the ship during a cut, as often as in flight, and reads the state of the beam. Turns the beam off
    /// before the step ends for a stop or a signal from the game, and before the ship gets away from a danger.
    async fn look(
        &mut self,
        client: &mut impl GhostClient,
        _signal: Option<(bool, String)>,
        ctx: &mut ExecContext<'_>,
    ) -> Result<Value> {
        let laser = json!({"module_id": self.laser});
        if let Err(err) = check_signals(client, ctx.options, &ctx.limits, "harvest", false).await {
            let _ = client.call("stop_mining", laser).await;
            return Err(err);
        }
        if ctx.look_due().is_zero() {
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
            let _ = client.call("stop_mining", laser).await;
            let label = "aborted during harvest";
            return Err(break_off(client, label, &reasons).await);
        }
        Ok(client.call("get_beam_state", laser).await.unwrap_or_default())
    }
}

