//! One Leap leg: turn onto the line, hold the Leap, let go in time to coast the rest.
//!
//! A Leap pushes along the nose, and engaging it ends the guided flight that was steering the ship.
//! So the nose has to be on the line before the Leap starts, and the Leap has to be released a
//! coasting distance before the point. Neither the guided flight ending nor a repeated `fly_to`
//! (which the game refuses while a Leap runs) says anything about arrival.

use crate::exec::nav::order_flight;
use crate::exec::pace::{Patience, SOON, Trend, coast_due, wait_out};
use crate::resolve::parse_vec3;
use crate::runner::LeaseKeeper;
use anyhow::{Context, Result};
use ghost_world::leap::{LeapShipParams, leap_hold_left_s};
use ghost_world::shapes::{Vec3, add, dot, norm, normalize, scale, sub};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::time::{Duration, Instant};

/// Nose error allowed when flying to a point: 1 degree, which misses by 3 km over 170 km.
const ON_LINE_COS: f64 = 0.99985;
/// Nose error allowed when only opening range: 60 degrees still leaves at half the Leap's speed.
const AWAY_COS: f64 = 0.5;
/// Looks to give the turn before giving up. A turn from 150 degrees off takes about 4 s.
const TURN_LOOKS: usize = 12;
const TURN_LOOK: Duration = Duration::from_millis(500);
/// Looks, one every `SOON`, to give the game until it lets go of the ship. After a landing it has held a
/// ship for up to 19 s.
const HELD_LOOKS: usize = 120;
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
    spare_s: f64,
    min_cos: f64,
    tau_s: f64,
    phase: Phase,
    looks: u32,
    held: Patience,
    patience: Patience,
    turn: Trend,
    /// The flight that turns the ship was ordered a second time.
    sent_again: bool,
    engaged: bool,
    speed_mps: f64,
}

impl LeapLeg {
    /// A leg that ends `gap_m` plus 1.5 km (and at least 2 km) short of `target`.
    pub(crate) async fn toward(
        client: &mut impl GhostClient,
        module_id: Value,
        target: Vec3,
        gap_m: f64,
    ) -> Self {
        let tau_s = coast_tau_s(client).await;
        Self {
            module_id,
            target,
            gap_m,
            stop_short_m: (gap_m + 1_500.0).max(2_000.0),
            spare_s: RELEASE_SPARE_S,
            min_cos: ON_LINE_COS,
            tau_s,
            phase: Phase::Turn,
            looks: 0,
            held: Patience::new(HELD_LOOKS, SOON),
            patience: Patience::new(TURN_LOOKS, TURN_LOOK),
            turn: Trend::default(),
            sent_again: false,
            engaged: false,
            speed_mps: 0.0,
        }
    }

    /// A leg that comes to rest `stop_short_m` short of `target`, as exactly as releases take effect.
    /// A late one runs on along the line, so the line has to pass beside whatever is there.
    pub(crate) async fn resting(
        client: &mut impl GhostClient,
        module_id: Value,
        target: Vec3,
        stop_short_m: f64,
    ) -> Self {
        Self {
            stop_short_m,
            spare_s: 0.0,
            ..Self::toward(client, module_id, target, 0.0).await
        }
    }

    /// A leg that opens range: it engages on any heading within 60 degrees of `target` and flies the
    /// same distance along that heading.
    pub(crate) async fn away(
        client: &mut impl GhostClient,
        module_id: Value,
        target: Vec3,
    ) -> Self {
        Self {
            min_cos: AWAY_COS,
            ..Self::toward(client, module_id, target, 0.0).await
        }
    }

    /// Whether the Leap engaged at any time during this leg.
    pub(crate) fn engaged(&self) -> bool {
        self.engaged
    }

    /// Whether the ship is still too fast for passing a place to count as arriving there.
    pub(crate) fn leaping(&self) -> bool {
        self.phase == Phase::Hold || (self.phase == Phase::Coast && self.speed_mps >= COASTED_MPS)
    }

    /// Reads the ship once and does what is due: engage, release, or nothing.
    pub(crate) async fn look(&mut self, client: &mut impl GhostClient) -> Result<LegState> {
        let read_at = Instant::now();
        let mut replies = client
            .call_batch(&[("get_ship_state", json!({})), ("get_flight_input", json!({}))])
            .await?
            .into_iter();
        let mut reply = || replies.next().context("missing flight reading")?;
        let (ship, input) = (reply()?, reply()?);
        let position = parse_vec3(&ship["position"]).context("ship position unavailable")?;
        let forward = parse_vec3(&input["forward"]).context("ship heading unavailable")?;
        let speed = ship["speed"].as_f64().unwrap_or(0.0);
        self.speed_mps = speed;
        let to_target = sub(self.target, position);
        self.looks += 1;

        match self.phase {
            // The game takes no order while it holds the ship, as it does for some seconds after a
            // landing, and nothing tells when it lets go.
            Phase::Turn if input["suppressed"] == true => Ok(if self.held.lasts(SOON) {
                LegState::Flying(SOON)
            } else {
                LegState::Over
            }),
            Phase::Turn => {
                let off = normalize(to_target)
                    .map_or(std::f64::consts::PI, |line| dot(forward, line).clamp(-1.0, 1.0).acos());
                let left = off - self.min_cos.acos();
                if left > 0.0 {
                    // The game ended a flight that was ordered while it held the ship.
                    if input["guided"]["flight"].is_null() && !self.sent_again {
                        let [x, y, z] = self.target;
                        let gap_m = self.gap_m.max(50.0);
                        let flight = json!({"ball_id": 0, "x": x, "y": y, "z": z, "distance": gap_m, "go_around": false});
                        order_flight(client, flight).await?;
                        self.sent_again = true;
                    }
                    let wait = self.turn.due(left, TURN_LOOK);
                    return Ok(if self.patience.lasts(wait) {
                        LegState::Flying(wait)
                    } else {
                        LegState::Over
                    });
                }
                if let Err(err) = client
                    .call("activate_module", json!({"module_id": self.module_id}))
                    .await
                {
                    return Ok(LegState::Refused(err));
                }
                if self.min_cos < ON_LINE_COS {
                    self.target = add(position, scale(forward, norm(to_target)));
                }
                self.engaged = true;
                self.enter(Phase::Hold);
                Ok(LegState::Flying(FIRST_LOOK))
            }
            Phase::Hold => {
                let leap_mps = ship["max_speed"].as_f64().unwrap_or(0.0);
                let starting = self.looks < STALLED_LOOKS;
                // For up to a second after engaging, the ship still reports its sublight limit.
                if leap_mps < LEAPING_MPS && starting {
                    return Ok(LegState::Flying(FIRST_LOOK));
                }
                let pushing = leap_mps >= LEAPING_MPS && (speed >= LEAPING_MPS || starting);
                let velocity = parse_vec3(&ship["velocity"]).unwrap_or(scale(forward, speed));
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
                Ok(if speed < self.coasted_mps() || !self.patience.lasts(wait) {
                    LegState::Over
                } else {
                    LegState::Coasting(wait)
                })
            }
        }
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

                        let mut leg = LeapLeg::toward(&mut game, json!(LEAP_ID), target, 1_500.0).await;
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
