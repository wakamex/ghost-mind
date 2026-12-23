//! One Leap leg: turn onto the line, hold the Leap, let go in time to coast the rest.
//!
//! A Leap pushes along the nose, and engaging it ends the guided flight that was steering the ship.
//! So the nose has to rest on the line before the Leap starts, and the Leap has to be released a
//! coasting distance before the point. Neither the guided flight ending nor a repeated `fly_to`
//! (which the game refuses while a Leap runs) says anything about arrival.

use crate::daemon::{EventSignals, NeedsAnswers};
use crate::exec::nav::order_flight;
use crate::exec::pace::{Patience, SOON, Trend, coast_due, due_in, wait_out};
use crate::resolve::parse_vec3;
use crate::runner::{LeaseKeeper, RunOptions};
use anyhow::{Context, Result, anyhow};
use ghost_world::leap::{LeapShipParams, leap_hold_left_s};
use ghost_world::shapes::{Vec3, add, dot, norm, normalize, scale, sub};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;
use tokio::time::Instant;

/// Nose error allowed when flying to a point: 1 degree, which misses by 3 km over 170 km.
const ON_LINE_RAD: f64 = 0.0175;
/// A nose that still turns when the Leap engages swings on by its turn in 0.5 s, or up to 1.7 s when it turns
/// fast. After that the ship turns back to its line, but at only 6 degrees a second.
const SWING_S: f64 = 1.0;
/// How near to its line the nose of a ship that only opens range may swing: 10 degrees. In full turn it does so
/// from 70 degrees off.
const AWAY_RAD: f64 = 0.175;
/// Looks to give the turn before giving up. A turn from 150 degrees off takes about 4 s.
const TURN_LOOKS: usize = 12;
const TURN_LOOK: Duration = Duration::from_millis(500);
/// Looks, one every `SOON`, to give the game until it lets go of the ship. After a landing it has held a
/// ship for up to 19 s.
const HELD_LOOKS: usize = 120;
/// Half the width of the lane that has to be free before a Leap starts. The ship is 28 m wide to each side and
/// keeps to its line within 30 m.
const LANE_M: f64 = 60.0;
/// The game looks no farther.
pub(crate) const LONGEST_LOOK_M: f64 = 50_000.0;
/// Of the directions the ship looks in, only the one straight ahead is this near to its nose.
const STRAIGHT_AHEAD_RAD: f64 = 0.2;
/// Something big that reaches into a line, or into where the nose swings onto it, shows in a direction this near.
const NEAR_WAY_RAD: f64 = 1.05;
/// Time between looks from engaging the Leap until the ship reports the Leap's speed limit.
const FIRST_LOOK: Duration = Duration::from_millis(200);
const COAST_LOOK: Duration = Duration::from_secs(1);
/// Longest time between looks while the Leap is held.
const HOLD_LOOK_S: f64 = 2.0;
/// A release due within this time is waited for in place, because a late look at 7 km/s overshoots.
const RELEASE_HORIZON_S: f64 = 2.5;
/// Time for a release to take effect: 0.10 to 0.16 s over six Leaps of the live ship.
const RELEASE_DELAY_S: f64 = 0.11;
/// Allowed on top where a late release must not bring the ship closer than planned.
const RELEASE_SPARE_S: f64 = 0.19;
/// A ship whose speed or speed limit is lower than this after `STALLED_LOOKS` is not leaping.
const LEAPING_MPS: f64 = 500.0;
const STALLED_LOOKS: u32 = 10;
/// Slow enough for guided flight to take over. At 7 km/s the coast down takes about 13 s.
const COASTED_MPS: f64 = 200.0;
const AT_REST_MPS: f64 = 20.0;
const COAST_LOOKS: usize = 40;
/// Coasting time constant used when the ship's mass cannot be read. High is early, which is safe.
const FALLBACK_TAU_S: f64 = 4.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Turn,
    Hold,
    Coast,
}

/// How slowly the ship loses speed when it coasts, in seconds.
pub(crate) async fn coast_tau_s(client: &mut impl GhostClient) -> f64 {
    let stats = client.call("get_ship_stats", json!({})).await.ok();
    stats
        .and_then(|stats| LeapShipParams::from_ship_stats_json(&stats, 0.0, true, 1))
        .map_or(FALLBACK_TAU_S, |ship| ship.tau_s())
}

/// Which of the 26 directions around the ship are free, and which are not.
pub(crate) struct Around {
    pub free: Vec<Vec3>,
    pub blocked: Vec<Vec3>,
}

/// Looks for what stands within this distance of the ship.
pub(crate) async fn look_around(client: &mut impl GhostClient, distance_m: f64) -> Result<Around> {
    let reach = distance_m.clamp(100.0, LONGEST_LOOK_M);
    let args = json!({"directions": "all", "reach": reach, "width": LANE_M});
    let around = client.call("look_around", args).await?;
    let looks = around["looks"].as_array().into_iter().flatten();
    let (free, blocked): (Vec<&Value>, Vec<&Value>) = looks.partition(|look| look["distance"].is_null());
    let ways = |looks: &[&Value]| looks.iter().filter_map(|look| parse_vec3(&look["direction"])).collect();
    Ok(Around { free: ways(&free), blocked: ways(&blocked) })
}

/// Where a leg stands after a look.
#[derive(Debug)]
pub(crate) enum LegState {
    /// Turning or leaping. Look again after this long.
    Flying(Duration),
    /// Released and slowing down. Look again after this long.
    Coasting(Duration),
    /// Coasted down, or the nose never came onto the line.
    Over,
    /// The game did not engage the Leap. The guided flight is still under way.
    Refused(anyhow::Error),
}

/// A Leap toward a point the caller has just sent the ship to with `fly_to`, advanced one look at a
/// time so that the caller's own checks run in between.
#[derive(Debug)]
pub(crate) struct LeapLeg {
    module_id: Value,
    target: Vec3,
    gap_m: f64,
    stop_short_m: f64,
    /// So near to `target` the leg is over once the Leap is let go, however fast the ship still coasts.
    done_within_m: f64,
    spare_s: f64,
    /// The leg only opens range.
    is_away: bool,
    /// It engages while the nose still turns onto the line.
    swings_in: bool,
    pub(crate) tau_s: f64,
    /// How many times the ship's inertia the stats gave.
    inertia_times: f64,
    /// When the Leap was ordered, where, and at what speed.
    start: Option<(Instant, Vec3, f64)>,
    phase: Phase,
    looks: u32,
    held: Patience,
    patience: Patience,
    turn: Trend,
    /// The heading at the last look.
    nose: Option<(Instant, Vec3)>,
    /// The flight that turns the ship was ordered a second time.
    sent_again: bool,
    engaged: bool,
    signals: Option<Arc<EventSignals>>,
    /// From the order to engage the Leap until the ship has coasted down.
    under_way: Option<NeedsAnswers>,
    speed_mps: f64,
    position: Vec3,
}

impl LeapLeg {
    /// A leg that ends `gap_m` plus 1.5 km (and at least 2 km) short of `target`.
    pub(crate) async fn toward(
        client: &mut impl GhostClient,
        module_id: Value,
        target: Vec3,
        gap_m: f64,
        options: &RunOptions,
    ) -> Self {
        let tau_s = coast_tau_s(client).await;
        Self {
            module_id,
            target,
            gap_m,
            stop_short_m: (gap_m + 1_500.0).max(2_000.0),
            done_within_m: 0.0,
            spare_s: RELEASE_SPARE_S,
            is_away: false,
            swings_in: false,
            tau_s,
            inertia_times: 1.0,
            start: None,
            phase: Phase::Turn,
            looks: 0,
            held: Patience::new(HELD_LOOKS, SOON),
            patience: Patience::new(TURN_LOOKS, TURN_LOOK),
            turn: Trend::default(),
            nose: None,
            sent_again: false,
            engaged: false,
            signals: options.signals.clone(),
            under_way: None,
            speed_mps: 0.0,
            position: [0.0; 3],
        }
    }

    /// A leg that comes to rest `stop_short_m` short of `target`, as exactly as releases take effect.
    /// A late one runs on along the line, so the line has to pass beside whatever is there. The leg is over
    /// before that when the coasting ship comes within `done_within_m` of `target`.
    pub(crate) async fn resting(
        client: &mut impl GhostClient,
        module_id: Value,
        target: Vec3,
        stop_short_m: f64,
        done_within_m: f64,
        options: &RunOptions,
    ) -> Self {
        Self {
            stop_short_m,
            done_within_m,
            spare_s: 0.0,
            ..Self::toward(client, module_id, target, 0.0, options).await
        }
    }

    /// A leg that opens range: it engages while the nose still turns toward `target`, and flies as far as that is.
    pub(crate) async fn away(
        client: &mut impl GhostClient,
        module_id: Value,
        target: Vec3,
        options: &RunOptions,
    ) -> Self {
        Self {
            is_away: true,
            swings_in: true,
            ..Self::toward(client, module_id, target, 0.0, options).await
        }
    }

    /// Whether the Leap engaged at any time during this leg.
    pub(crate) fn engaged(&self) -> bool {
        self.engaged
    }

    /// Where the ship coasts, once it is slow enough for passing a place to count as arriving there.
    pub(crate) fn slow_at(&self) -> Option<Vec3> {
        (self.phase == Phase::Coast && self.speed_mps < COASTED_MPS).then_some(self.position)
    }

    /// Reads the ship once and does what is due: engage, release, or nothing. Looks come as close as 0.1 s, so each
    /// asks only for what it needs, and for that the game counts a batch as one request more than it has calls.
    pub(crate) async fn look(&mut self, client: &mut impl GhostClient) -> Result<LegState> {
        let read_at = Instant::now();
        let (ship, input) = match self.phase {
            Phase::Turn => {
                let input = client.call("get_flight_input", json!({})).await?;
                // The game takes no order while it holds the ship, as it does for some seconds after a
                // landing, and nothing tells when it lets go.
                if input["suppressed"] == true {
                    return Ok(if self.held.lasts(SOON) { LegState::Flying(SOON) } else { LegState::Over });
                }
                (client.call("get_ship_state", json!({})).await?, input)
            }
            Phase::Hold => {
                let both = [("get_ship_state", json!({})), ("get_flight_input", json!({}))];
                let mut replies = client.call_batch(&both).await?.into_iter();
                let mut reply = || replies.next().context("missing flight reading")?;
                (reply()?, reply()?)
            }
            Phase::Coast => (client.call("get_ship_state", json!({})).await?, Value::Null),
        };
        let position = parse_vec3(&ship["position"]).context("ship position unavailable")?;
        let heading = || parse_vec3(&input["forward"]).context("ship heading unavailable");
        let speed = ship["speed"].as_f64().unwrap_or(0.0);
        (self.speed_mps, self.position) = (speed, position);
        let to_target = sub(self.target, position);
        self.looks += 1;

        match self.phase {
            Phase::Turn => {
                let forward = heading()?;
                let line = normalize(to_target).unwrap_or(scale(forward, -1.0));
                let off_line = |way: Vec3| dot(line, way).clamp(-1.0, 1.0).acos();
                let off = off_line(forward);
                let last_look = self.nose.replace((read_at, forward));
                // How far off the line the nose would swing if the Leap engaged now.
                let swing = last_look.map(|(at, before)| {
                    scale(sub(forward, before), SWING_S / (read_at - at).as_secs_f64().max(0.01))
                });
                let swings_off = swing.and_then(|swing| normalize(add(forward, swing))).map_or(off, off_line);
                let (is_ready, near_rad) = if self.swings_in {
                    (swings_off <= AWAY_RAD, NEAR_WAY_RAD)
                } else {
                    (swing.is_some() && off.max(swings_off) <= ON_LINE_RAD, STRAIGHT_AHEAD_RAD)
                };
                // Whoever only opens range does not even turn to a line with something near it.
                if (is_ready || (self.swings_in && last_look.is_none()))
                    && let Ok(around) = look_around(client, norm(to_target) - self.stop_short_m).await
                    && around.blocked.iter().any(|look| off_line(*look) <= near_rad)
                {
                    let gain_m = |way: &Vec3| dot(to_target, *way);
                    let aside = around.free.into_iter().max_by(|a, b| gain_m(a).total_cmp(&gain_m(b)));
                    let Some(aside) = aside.filter(|way| self.is_away || gain_m(way) > self.stop_short_m) else {
                        self.order_turn(client, true).await?;
                        return Ok(LegState::Refused(anyhow!("something is in the way of the Leap")));
                    };
                    self.target = add(position, scale(aside, norm(to_target)));
                    self.swings_in = false;
                    self.patience = Patience::new(TURN_LOOKS, TURN_LOOK);
                    self.order_turn(client, false).await?;
                    return Ok(if self.patience.lasts(SOON) { LegState::Flying(SOON) } else { LegState::Over });
                }
                if !is_ready {
                    // The game ended a flight that was ordered while it held the ship.
                    if input["guided"]["flight"].is_null() && !self.sent_again {
                        self.order_turn(client, false).await?;
                        self.sent_again = true;
                    }
                    let wait = if self.swings_in {
                        self.turn.due(swings_off - AWAY_RAD, TURN_LOOK)
                    } else if off <= ON_LINE_RAD {
                        due_in(0.0, TURN_LOOK)
                    } else {
                        // The game brakes a turn evenly, so the root of the angle runs out at an even pace.
                        self.turn.due(off.sqrt(), TURN_LOOK)
                    };
                    return Ok(if self.patience.lasts(wait) { LegState::Flying(wait) } else { LegState::Over });
                }
                self.start = Some((Instant::now(), position, speed));
                self.under_way = NeedsAnswers::new(self.signals.as_ref());
                if let Err(err) = client
                    .call("activate_module", json!({"module_id": self.module_id}))
                    .await
                {
                    return Ok(LegState::Refused(err));
                }
                self.engaged = true;
                self.enter(Phase::Hold);
                Ok(LegState::Flying(FIRST_LOOK))
            }
            Phase::Hold => {
                let forward = heading()?;
                let leap_mps = ship["max_speed"].as_f64().unwrap_or(0.0);
                let starting = self.looks < STALLED_LOOKS;
                // For up to a second after engaging, the ship still reports its sublight limit.
                if leap_mps < LEAPING_MPS && starting {
                    return Ok(LegState::Flying(FIRST_LOOK));
                }
                let pushing = leap_mps >= LEAPING_MPS && (speed >= LEAPING_MPS || starting);
                let velocity = parse_vec3(&ship["velocity"]).unwrap_or(scale(forward, speed));
                self.check_tau(position, speed, leap_mps);
                let left_s = leap_hold_left_s(
                    sub(to_target, scale(forward, self.stop_short_m)),
                    velocity,
                    forward,
                    leap_mps,
                    self.tau_s,
                ) - RELEASE_DELAY_S
                    - self.spare_s
                    - read_at.elapsed().as_secs_f64();
                if pushing && left_s > RELEASE_HORIZON_S {
                    let next = (left_s / 2.0).min(HOLD_LOOK_S);
                    return Ok(LegState::Flying(Duration::from_secs_f64(next)));
                }
                if pushing && left_s > 0.0 {
                    wait_out(client, Duration::from_secs_f64(left_s)).await;
                }
                self.release(client).await;
                Ok(LegState::Coasting(coast_due(speed, COASTED_MPS, self.tau_s, COAST_LOOK)))
            }
            Phase::Coast => {
                // Below this speed the ship may come within reach at any moment.
                let wait = if speed < COASTED_MPS {
                    SOON
                } else {
                    coast_due(speed, COASTED_MPS, self.tau_s, COAST_LOOK)
                };
                // On its way a coasting ship loses that way over `tau_s` of its speed.
                let left_m = norm(to_target) - self.done_within_m;
                let then_mps = (speed - left_m / self.tau_s).max(1.0);
                let wait = wait.min(coast_due(speed, then_mps, self.tau_s, COAST_LOOK));
                Ok(if left_m <= 0.0 || speed < self.coasted_mps() || !self.patience.lasts(wait) {
                    LegState::Over
                } else {
                    LegState::Coasting(wait)
                })
            }
        }
    }

    /// Corrects the coasting constant where the ship's stats give twice or three times its inertia. The way the
    /// ship has made shows it: it falls behind the speed of the Leap by the constant times the speed it gained.
    /// The clock runs from before the order until after the reading, so slow replies make the ship seem more
    /// sluggish, never less: a correction that is not due would let the Leap go too late.
    fn check_tau(&mut self, position: Vec3, speed: f64, leap_mps: f64) {
        if let Some((ordered, from, slower)) = self.start {
            let behind_m = leap_mps * ordered.elapsed().as_secs_f64() - norm(sub(position, from));
            let times = (self.inertia_times * self.tau_s * (speed - slower) / behind_m).round();
            if times > self.inertia_times && times <= 3.0 {
                self.tau_s *= self.inertia_times / times;
                self.inertia_times = times;
            }
        }
    }

    /// Sends the ship toward the target with a guided flight, which turns it.
    async fn order_turn(&self, client: &mut impl GhostClient, go_around: bool) -> Result<()> {
        let ([x, y, z], gap_m) = (self.target, self.gap_m.max(50.0));
        let flight = json!({"ball_id": 0, "x": x, "y": y, "z": z, "distance": gap_m, "go_around": go_around});
        order_flight(client, flight).await.map(drop)
    }

    /// Lets go of a held Leap. `deactivate_module` alone can leave it engaged, so `stop` follows.
    /// Returns whether it did, since the game accepts one `stop` per second.
    pub(crate) async fn release(&mut self, client: &mut impl GhostClient) -> bool {
        let held = self.phase == Phase::Hold;
        if held {
            let _ = client
                .call("deactivate_module", json!({"module_id": self.module_id}))
                .await;
            let _ = client.call("stop", json!({})).await;
            self.enter(Phase::Coast);
        }
        held
    }

    /// Flies the leg with nothing else to watch, until it is over or, with `until_released`, until
    /// the Leap is let go. Returns whether the Leap engaged.
    pub(crate) async fn fly(
        &mut self,
        client: &mut impl GhostClient,
        lease: &mut LeaseKeeper,
        until_released: bool,
    ) -> bool {
        loop {
            let wait = match self.look(client).await {
                Ok(LegState::Flying(wait)) => wait,
                Ok(LegState::Coasting(wait)) if !until_released => wait,
                _ => break,
            };
            wait_out(client, wait).await;
            lease.tick(client).await;
        }
        self.release(client).await;
        self.engaged
    }

    /// Speed at which the coast is over. A leg that rests where it should needs no guided flight to
    /// finish, so it coasts nearly to a halt.
    fn coasted_mps(&self) -> f64 {
        if self.spare_s > 0.0 { COASTED_MPS } else { AT_REST_MPS }
    }

    fn enter(&mut self, phase: Phase) {
        self.phase = phase;
        self.looks = 0;
        self.patience = Patience::new(COAST_LOOKS, COAST_LOOK);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::{LEAP_ID, LeapGame};
    use crate::runner::RunOptions;

    /// Flies one leg to `target` past a rock at `centre`, which the model does not let a Leap touch, with the
    /// nose turned `off_deg` away from the target. Returns the game and whether the Leap engaged.
    async fn leap_past(centre: Vec3, radius: f64, target: Vec3, off_deg: f64, away: bool) -> (LeapGame, bool) {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], target, off_deg);
        game.rock = Some((centre, radius));
        let [x, y, z] = target;
        let flight = json!({"ball_id": 0, "x": x, "y": y, "z": z, "distance": 50.0, "go_around": false});
        order_flight(&mut game, flight).await.unwrap();
        let mut leg = if away {
            LeapLeg::away(&mut game, json!(LEAP_ID), target, &RunOptions::default()).await
        } else {
            LeapLeg::toward(&mut game, json!(LEAP_ID), target, 50.0, &RunOptions::default()).await
        };
        let mut lease = LeaseKeeper::for_options(&RunOptions::default());
        let leaped = leg.fly(&mut game, &mut lease, false).await;
        (game, leaped)
    }

    #[tokio::test(start_paused = true)]
    async fn no_leap_starts_into_what_is_in_the_way() {
        let start = [500_000.0, 0.0, 0.0];
        // A rock being cut, and a stargate the ship waits at.
        for (centre_m, radius) in [(1_500.0, 500.0), (20_500.0, 18_000.0)] {
            let centre = add(start, [centre_m, 0.0, 0.0]);
            for line_deg in [0.0_f64, 30.0, 60.0, 90.0, 180.0] {
                let (sin, cos) = line_deg.to_radians().sin_cos();
                let line = [cos, 0.0, sin];
                // (from 22 and 113 degrees off, no look goes along the line, and the rock shows only after a turn)
                for off_deg in [0.0, 22.0, 50.0, 113.0, 180.0] {
                    let case = format!("{radius} m, {line_deg} degrees beside it, nose {off_deg} degrees off");
                    // Away from someone 5 km behind.
                    let (game, leaped) = leap_past(centre, radius, add(start, scale(line, 17_000.0)), off_deg, true).await;
                    let range = norm(sub(game.position, add(start, scale(line, -5_000.0))));
                    assert!(leaped && range > 12_000.0, "{case}: {range:.0} m from them");
                    let (engaged_s, turns) = (game.engaged[0].0, game.flown_from.len());
                    assert!(engaged_s < 6.5 && turns <= 2, "{case}: {turns} turns, engaged after {engaged_s:.1} s");
                }
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_leap_keeps_to_its_line_from_any_heading_and_one_away_flies_its_whole_way() {
        let (start, nowhere) = ([500_000.0, 0.0, 0.0], [0.0, 0.0, 9.0e9]);
        let way = scale([0.6, 0.0, 0.8], 60_000.0);
        // (from 1 degree off, the first look finds the nose near enough to the line, but turning)
        for off_deg in [0.0, 1.0, 28.0, 57.0, 90.0, 150.0, 180.0] {
            for (away, aside_m, shortest_m) in [(false, 150.0, 55_000.0), (true, 5_000.0, 55_000.0)] {
                let (game, leaped) = leap_past(nowhere, 1.0, add(start, way), off_deg, away).await;
                let flown = sub(game.position, start);
                let along_m = dot(flown, way) / norm(way);
                let off_m = (dot(flown, flown) - along_m * along_m).max(0.0).sqrt();
                let case = format!("nose {off_deg} degrees off, away: {away}, {along_m:.0} m and {off_m:.0} m aside");
                assert!(leaped && off_m < aside_m && (shortest_m..60_000.0).contains(&along_m), "{case}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_leg_is_over_the_moment_the_coasting_ship_comes_within_reach() {
        let start = [500_000.0, 0.0, 0.0];
        for away_m in [40_000.0, 71_000.0, 102_000.0, 133_000.0, 164_000.0] {
            let target = add(start, [away_m, 0.0, 0.0]);
            let mut game = LeapGame::new(start, target, 60.0);
            let flight = json!({"ball_id": 0, "x": target[0], "y": 0.0, "z": 0.0, "distance": 50.0, "go_around": false});
            order_flight(&mut game, flight).await.unwrap();
            let options = RunOptions::default();
            let mut leg = LeapLeg::resting(&mut game, json!(LEAP_ID), target, 0.0, 4_000.0, &options).await;
            let mut lease = LeaseKeeper::for_options(&RunOptions::default());
            assert!(leg.fly(&mut game, &mut lease, false).await);
            let left_m = norm(sub(target, game.position));
            assert!((3_600.0..=4_000.0).contains(&left_m), "{away_m} m: over {left_m:.0} m before the target");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_leap_to_a_point_behind_something_ends_beside_it() {
        let target = [530_000.0, 0.0, 0.0];
        // (for the last one the ship turns by 180 degrees and then by 55)
        for (centre_m, radius, off_deg) in
            [(1_500.0, 500.0, 0.0), (1_500.0, 500.0, 60.0), (1_500.0, 500.0, 180.0), (3_000.0, 2_300.0, 180.0)]
        {
            let (game, leaped) = leap_past([500_000.0 + centre_m, 0.0, 0.0], radius, target, off_deg, false).await;
            let (left, case) = (norm(sub(target, game.position)), format!("{radius} m, nose {off_deg} degrees off"));
            assert!(leaped && left < 27_000.0, "{case}: {left:.0} m left");
            assert_eq!((game.engaged.len(), game.flown_from.len()), (1, 2), "{case}");
        }
        // What stands behind the point is not in the way.
        let (game, leaped) = leap_past([533_500.0, 0.0, 0.0], 3_000.0, target, 60.0, false).await;
        let left = norm(sub(target, game.position));
        assert!(leaped && left < 5_000.0, "{left:.0} m left");
        assert_eq!(game.flown_from.len(), 1);
        // Close to a wall every way on is blocked, and the game has to fly the ship around it.
        let (game, leaped) = leap_past([600_100.0, 0.0, 0.0], 100_000.0, target, 0.0, false).await;
        assert!(!leaped && game.engaged.is_empty(), "{:?}", game.engaged);
        assert_eq!((game.flown_from.len(), game.goes_around), (2, true));
    }

    #[tokio::test(start_paused = true)]
    async fn a_leg_ends_where_it_should_though_stats_give_a_multiple_of_the_inertia_or_replies_are_slow() {
        for distance_m in [30_000.0, 58_000.0, 168_000.0] {
            for mass_kg in [1_690_000.0, 2_338_000.0] {
                let start = [500_000.0, 0.0, 0.0];
                let target = add(start, scale([0.6, 0.0, 0.8], distance_m));
                // On a short way the first look at the pushing Leap is also the last, and shows it less exactly.
                let longest_m = if distance_m > 40_000.0 { 700.0 } else { 4_000.0 };
                let mut as_usual_m = None;
                for (times, late_s) in [(1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (1.0, 0.5), (1.0, 1.0), (1.0, 2.0)] {
                    let mut game = LeapGame::new(start, target, 53.0);
                    (game.leap_mps, game.mass_kg) = (6_996.0, mass_kg);
                    (game.inertia_times, game.late_reply_s) = (times, late_s);
                    let [x, y, z] = target;
                    let flight = json!({"ball_id": 0, "x": x, "y": y, "z": z, "distance": 50.0});
                    game.call("fly_to", flight).await.unwrap();
                    let options = RunOptions::default();
                    let mut leg = LeapLeg::toward(&mut game, json!(LEAP_ID), target, 50.0, &options).await;
                    let mut lease = LeaseKeeper::for_options(&RunOptions::default());
                    assert!(leg.fly(&mut game, &mut lease, false).await);
                    let left_m = norm(sub(target, game.position));
                    let short_m = left_m - *as_usual_m.get_or_insert(left_m);
                    let case = format!("{distance_m} m, {mass_kg} kg, {times} x, {late_s} s late");
                    assert!((-700.0..longest_m).contains(&short_m), "{case}: {short_m:.0} m short");
                }
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_leg_ends_just_short_of_its_point_from_any_heading_distance_and_mass() {
        for leap_mps in [2_078.0, 6_996.0] {
            for mass_kg in [1_690_000.0, 2_338_000.0] {
                for distance_m in [12_500.0, 30_000.0, 64_000.0, 168_000.0] {
                    for off_deg in [0.0, 53.0, 102.0, 147.0] {
                        let start = [500_000.0, 0.0, 0.0];
                        let target = add(start, scale([0.6, 0.0, 0.8], distance_m));
                        let mut game = LeapGame::new(start, target, off_deg);
                        (game.leap_mps, game.mass_kg) = (leap_mps, mass_kg);
                        let args = json!({"ball_id": 0, "x": target[0], "y": target[1], "z": target[2], "distance": 1_500.0});
                        game.call("fly_to", args).await.unwrap();

                        let options = RunOptions::default();
                        let mut leg = LeapLeg::toward(&mut game, json!(LEAP_ID), target, 1_500.0, &options).await;
                        let mut lease = LeaseKeeper::for_options(&RunOptions::default());
                        assert!(leg.fly(&mut game, &mut lease, false).await);

                        let case = format!("{leap_mps} m/s, {mass_kg} kg, {distance_m} m, {off_deg} deg");
                        let left = norm(sub(target, game.position));
                        assert!((1_500.0..4_500.0).contains(&left), "{case}: ended {left:.0} m away");
                        assert!(norm(game.velocity) < COASTED_MPS, "{case}");
                        assert_eq!((game.engaged.len(), game.stops), (1, 1), "{case}");
                    }
                }
            }
        }
    }
}
