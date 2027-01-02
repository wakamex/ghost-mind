//! Navigation executors: multi-hop Leap-chain travel, rock-field waypoint flight, backtrack to
//! clear cast, system scouting, static cast, and Creche exit.

use crate::daemon::OnlyWaits;
use crate::exec::ExecContext;
use crate::exec::cast::{FORMS_S, surroundings_listed, watch_cast};
use crate::exec::dock::{FuelWanted, execute_refuel, see_emptied};
use crate::exec::escape::break_off;
use crate::exec::gate::{check_signals, check_step_snapshot, pending_signal, verify_snapshot};
use crate::exec::flight::{
    Destination, fly_object_guarded, fly_point_guarded_with_ctx, wait_for_flight_unsuppressed,
};
use crate::exec::laid_cast::{keeps_away, ships_near, too_near};
use crate::exec::leap::{
    Around, LONGEST_LOOK_M, LeapLeg, LegState, RELEASE_DELAY_S, RELEASE_SPARE_S, coast_tau_s,
    leap_release_delay_s, leap_reply_delay_s, leap_shortest_push_m, look_around, look_around_width,
    shut_off, trim_extra_online_leaps,
};
use crate::exec::pace::{Patience, SOON, Trend, arrival_due, coast_due};
use crate::exec::repair::repair_hull;
use crate::exec::route::shadows_around;
use crate::exec::shell::{inoculate, look_after, wrap_salve};
use crate::group_fire::Exposure;
use crate::guard::{cast_to_cold_space, evaluate_guard_chain};
use crate::raid::{Raid, Target as RaidTarget};
use crate::resolve::{
    SHADE_GAP_M, ShadeGeometry, compute_anti_sun_shade_point, parse_vec3, reach_told,
    record_permanent_leap_refusal, resolve_target, resolve_usable_leap_id,
};
use crate::runner::{POINT_GAP_M, RunOptions};
use crate::safety::{
    NearbyShipSummary, SafetySnapshot, list_ships, look, npcs_in, place_ships,
    read_leap_ship_params, read_safety_snapshot, recall, see_company,
};
use crate::step::Target;
use anyhow::{Context, Result, bail, ensure};
use ghost_world::cast::ESCAPE_LEAP_MIN_CAP_MJ;
use ghost_world::leap::{
    DEFAULT_CAP_RECHARGE_MW, FlightChoice, LeapShipParams, Stretch, StretchHeat, choose_way, simulate_leap_leg,
};
use ghost_world::thermal::LEAP_ALIGN_OVERHEAD_S;
use ghost_world::route_opt::{FlightPlanRequest, plan_flight};
use ghost_world::safety_filter::ChainState;
use ghost_world::shapes::{Sphere, Vec3, add, cross, dot, norm, normalize, scale, sub};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::Path;
use std::time::Duration;
pub use gmind_spec::detour::{DEFAULT_DETOUR_HOOK_TIMEOUT, DetourQuery, DetourReply, ObstacleBall, Surroundings, WaypointDetourHook, split_command_line};

/// A nearby floating or small solid obstacle (ship, wreck, container, or small assembly) passed
/// Minimum `get_cast_quote.arrival` threshold treated as an unobstructed cast corridor.
pub const CLEAR_CAST_ARRIVAL: f64 = 0.95;
/// Maximum radius around current position included when backtracking a local track segment.
pub const BACKTRACK_LOCAL_RADIUS_M: f64 = 25_000.0;
/// Maximum shortcut chord length (m) when simplifying a backtracking path over recorded samples.
pub const BACKTRACK_SHORTCUT_EDGE_M: f64 = 400.0;
/// Default stop distance (m) for `backtrack` waypoints.
pub const BACKTRACK_FLY_TO_DISTANCE_M: f64 = 40.0;
/// Farthest point a ship flies to: about 5 minutes at 7 km/s. Another place in the system is far
/// beyond this and needs a cast.
pub const TRAVEL_MAX_M: f64 = 2_000_000.0;
/// Single-order margin below `TRAVEL_MAX_M` so each leg stays safely inside the game's limit.
pub const TRAVEL_LEG_MAX_M: f64 = TRAVEL_MAX_M - 10_000.0;

/// Returns `target` when it is within `TRAVEL_MAX_M` of `here`, or a leg point `TRAVEL_LEG_MAX_M`
/// along the line toward `target` when it is farther.
pub fn leg_toward(here: Vec3, target: Vec3) -> (Vec3, bool) {
    let way = sub(target, here);
    let dist = norm(way);
    if dist <= TRAVEL_MAX_M || dist <= 0.0 {
        (target, true)
    } else {
        (add(here, scale(way, TRAVEL_LEG_MAX_M / dist)), false)
    }
}

/// Refuses a point too far to fly to, before the ship moves. A Leap toward one would not end: it
/// can run for an hour on its fuel.
pub fn ensure_within_travel(distance_m: f64) -> Result<()> {
    if distance_m > TRAVEL_MAX_M {
        bail!(
            "the point is {:.0} km away and travel covers {:.0} km at most: cast closer first",
            distance_m / 1_000.0,
            TRAVEL_MAX_M / 1_000.0
        );
    }
    Ok(())
}

/// Acceptance radius (m) for one waypoint in `fly_rock_waypoints`.
/// Intermediate waypoints scale with ship radius and leg length (40 to 120 m) so a heavy ship
/// cruising at 78 m/s does not overshoot and loop around a tiny 25 m trigger.
pub fn rock_waypoint_stop_m(
    start_dist_m: f64,
    is_last: bool,
    final_gap: f64,
    ship_radius_m: f64,
) -> f64 {
    if is_last {
        final_gap.max(40.0)
    } else {
        (ship_radius_m * 2.5)
            .max(start_dist_m * 0.25)
            .clamp(40.0, 120.0)
    }
}

/// Acceptance and pass-through radii (m) for one waypoint in `fly_rock_waypoints`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RockWaypointRadii {
    /// Distance (m) passed to `fly_to`.
    pub fly_to_m: f64,
    /// Distance (m) at which the waypoint is considered reached while moving.
    pub arrive_m: f64,
    /// Maximum closest-approach pass-through radius (m) for intermediate waypoints.
    pub pass_m: f64,
    /// Maximum distance (m) accepted when the game ends the guided flight on its own.
    pub end_ok_m: f64,
    /// Whether an explicit planner `turn_radius_m` capped this intermediate waypoint.
    pub capped: bool,
}

/// Computes `fly_rock_waypoints` acceptance and pass-through radii for one waypoint, capping
/// intermediate waypoints to an optional planner-verified `turn_radius_m` (matching
/// `route.rs::turns`).
pub fn rock_waypoint_radii(
    start_dist_m: f64,
    is_last: bool,
    final_gap: f64,
    ship_radius_m: f64,
    turn_radius_m: Option<f64>,
) -> RockWaypointRadii {
    let base_stop_m = rock_waypoint_stop_m(start_dist_m, is_last, final_gap, ship_radius_m);
    let base_pass_m = (base_stop_m * 1.5).min(180.0);
    if let Some(safe_m) = turn_radius_m.filter(|r| !is_last && r.is_finite() && *r >= 0.0) {
        // Cap each legacy stop/arrive/pass radius at `safe_m` so tight corners never cut early
        // while wide planner radii preserve the legacy +15 m lead and non-stopping corner speed.
        // Keep `fly_to_m >= 1.0` because the game treats `fly_to` distance 0 as 500 m.
        let arrive_m = (base_stop_m + 15.0).min(safe_m).max(3.5);
        let pass_m = base_pass_m.min(safe_m).max(3.5);
        let lead_m = (arrive_m * 0.2).clamp(2.0, 15.0);
        let fly_to_m = base_stop_m.min((arrive_m - lead_m).max(1.0)).max(1.0);
        let end_ok_m = pass_m + 10.0;
        RockWaypointRadii {
            fly_to_m,
            arrive_m,
            pass_m,
            end_ok_m,
            capped: true,
        }
    } else {
        RockWaypointRadii {
            fly_to_m: base_stop_m,
            arrive_m: base_stop_m + 15.0,
            pass_m: base_pass_m,
            end_ok_m: base_pass_m + 50.0,
            capped: false,
        }
    }
}

/// Outcome of flying a rock-field waypoint path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RockFlyOutcome {
    Done,
    Missed,
}

/// Flies a multi-waypoint rock-field path at sublight (`go_around: false`) with scaled
/// intermediate acceptance radius (`40..=120 m`, or capped by optional planner `turn_radii_m`),
/// closest-approach pass-through so a turning ship advances instead of looping 180 degrees,
/// pre-turn braking for `< 1 km` legs, and continuous guard checks.
pub async fn fly_rock_waypoints(
    client: &mut impl GhostClient,
    waypoints: &[Vec3],
    turn_radii_m: Option<&[f64]>,
    final_gap: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<RockFlyOutcome> {
    if waypoints.is_empty() {
        return Ok(RockFlyOutcome::Done);
    }
    let valid_radii = turn_radii_m.filter(|radii| radii.len() == waypoints.len());
    let last = waypoints.len() - 1;
    let tau_s = coast_tau_s(client).await;
    for (i, &point) in waypoints.iter().enumerate() {
        let is_last = i == last;
        let ship0 = client.call("get_ship_state", json!({})).await.ok();
        let here0 = ship0.as_ref().and_then(|s| parse_vec3(&s["position"]));
        let ship_radius = ship0
            .as_ref()
            .and_then(|s| s["radius"].as_f64())
            .filter(|r| r.is_finite() && *r > 1.0)
            .unwrap_or(30.0);
        let start_dist = here0.map_or(2_000.0, |p| norm(sub(point, p)));
        if start_dist > 15_000.0 {
            return Ok(RockFlyOutcome::Missed);
        }
        let radii = rock_waypoint_radii(
            start_dist,
            is_last,
            final_gap,
            ship_radius,
            valid_radii.map(|r| r[i]),
        );

        // Pre-turn brake before short (< 1 km) rock-field waypoints so inertia does not sling past.
        if start_dist < 1_000.0
            && ship0
                .as_ref()
                .and_then(|s| s["speed"].as_f64())
                .unwrap_or(0.0)
                > 40.0
        {
            let _ = client.call("stop", json!({})).await;
            let speed_mps = ship0.as_ref().and_then(|s| s["speed"].as_f64()).unwrap_or(0.0);
            let slowed = coast_due(speed_mps, 40.0, tau_s, ctx.options.poll_interval);
            let _ = client.wait_event(&[], slowed).await;
        }

        let flight = json!({
            "ball_id": 0,
            "x": point[0],
            "y": point[1],
            "z": point[2],
            "distance": radii.fly_to_m,
            "go_around": false,
        });
        order_flight(client, flight).await.context("fly_to rock waypoint failed")?;

        let mut closest_m = start_dist;
        let mut arrived = false;
        let poll = ctx.options.poll_interval;
        let mut patience = Patience::new(ctx.options.max_flight_polls.clamp(1, 120), poll);
        let mut wait = SOON.min(poll);
        let due_margin = if radii.capped {
            (radii.arrive_m * 0.25).clamp(2.0, 15.0)
        } else {
            15.0
        };
        loop {
            check_signals(client, ctx.options, &ctx.limits, "rock waypoint flight", true).await?;
            if !patience.wait(client, &["came_to_rest", "collision"], wait).await {
                break;
            }

            let snap = gmind_spec::run_options::on_heap(|| ctx.read(client)).await?;
            verify_snapshot(
                client,
                &snap,
                ctx.baseline_hull_damage,
                &ctx.limits,
                ctx.options,
                "aborted during rock waypoint flight",
            )
            .await?;
            look_after(client, &snap, ctx.options).await;

            let dist = snap
                .position
                .map_or(0.0, |p| norm(sub(point, p)));
            if dist < closest_m {
                closest_m = dist;
            }
            if dist <= radii.arrive_m {
                arrived = true;
                break;
            }
            // Closest-approach pass-through: if we already passed within pass_m and are pulling
            // away, advance to the next waypoint instead of turning 180 degrees to loop back.
            if !is_last && closest_m <= radii.pass_m && dist > closest_m + 15.0 {
                arrived = true;
                break;
            }
            let flight = client.call("get_flight_input", json!({})).await?;
            if flight["guided"]["flight"].is_null() {
                arrived = dist <= radii.end_ok_m;
                break;
            }
            wait = arrival_due(dist - radii.fly_to_m, due_margin, snap.speed, tau_s, poll);
        }
        if !arrived {
            return Ok(RockFlyOutcome::Missed);
        }
    }
    Ok(RockFlyOutcome::Done)
}

/// Minimum capacitor (MJ) needed before re-engaging a Leap after a mid-flight drop.
///
/// Computes the energy to finish the remaining leg at observed Leap speed (`2 MJ/s` + `30 MJ`
/// margin), clamped to `[40 MJ, 0.90 * capacity]`. For multi-tank legs exceeding `0.90 * capacity`,
/// skips the slow upper recharge tail in sunlight by resuming at `0.65 * capacity` (`0.90 * capacity`
/// in shade).
pub fn leap_resume_cap_mj(
    distance_m: f64,
    leap_speed_mps: f64,
    capacity_mj: f64,
    sunlit: bool,
) -> f64 {
    leap_resume_cap_mj_with_drain(distance_m, leap_speed_mps, capacity_mj, sunlit, LEAP_MJ_PER_S)
}

/// Capacitor charge (MJ) required to start or resume a Leap across `distance_m` when all online
/// Leaps drain `leap_drain_mw` MW together.
pub fn leap_resume_cap_mj_with_drain(
    distance_m: f64,
    leap_speed_mps: f64,
    capacity_mj: f64,
    sunlit: bool,
    leap_drain_mw: f64,
) -> f64 {
    let cap_max = (capacity_mj * 0.90).max(1.0);
    let speed = if leap_speed_mps > 500.0 {
        leap_speed_mps
    } else {
        1_500.0
    };
    let drain_mw = leap_drain_mw.max(LEAP_MJ_PER_S);
    let leg_need = (distance_m.max(0.0) / speed) * drain_mw + 30.0;
    if leg_need <= cap_max {
        leg_need.clamp(40.0_f64.min(cap_max), cap_max)
    } else if sunlit {
        (capacity_mj * 0.65).min(cap_max)
    } else {
        cap_max
    }
}

/// Orders a guided flight.
///
/// The game takes none (`FlightKeysHeld`) while an axis of the flight input is off zero. Its own
/// steering can leave one a little off, and then every flight is refused for up to a minute, an escape
/// too, so the axes are set back. Nor does it take one while a Leap runs, so a Leap that was not let go of
/// is stopped. An order also waits, for up to 15 s, while the lease is claimed again after a freeze of the game.
pub async fn order_flight(client: &mut impl GhostClient, args: Value) -> Result<Value> {
    let mut tries = 0;
    let mut shield_waits = 0usize;
    loop {
        let err = match client.call("fly_to", args.clone()).await {
            Ok(reply) => return Ok(reply),
            Err(err) => err,
        };
        let why = err.to_string();
        if why.contains("Max speed is 0") && shield_waits < 15 {
            // Right after a Displacement Shield deactivation (~11 s drop cycle), the game can
            // still refuse `fly_to` with `Max speed is 0` even after `list_abilities` shows
            // `active: false`. Wait out the drop cycle when a fitted shield is inactive and retry.
            let shield_spinning_down = client
                .call("list_abilities", json!({}))
                .await
                .ok()
                .is_some_and(|ab| {
                    crate::exec::shield::has_shield(&ab) && !crate::exec::shield::is_up(&ab)
                });
            if shield_spinning_down {
                shield_waits += 1;
                let _ = client.wait_event(&[], Duration::from_secs(1)).await;
                continue;
            }
        }
        let held = why.contains("FlightKeysHeld");
        let leaping = why.contains("The Leap is engaged");
        let most = if why.contains("control_required") {
            50
        } else if held || leaping {
            4
        } else {
            0
        };
        if tries >= most {
            return Err(err);
        }
        tries += 1;
        if held {
            let zero = json!({
                "pitch": 0, "yaw": 0, "roll": 0, "horizontal_strafe": 0, "vertical_strafe": 0, "brake": 0
            });
            let _ = client.call("set_flight_input", zero).await;
        }
        if leaping {
            let _ = client.call("stop", json!({})).await;
        }
        // (the game takes one `stop` a second)
        let _ = client.wait_event(&[], if leaping { Duration::from_secs(1) } else { SOON }).await;
    }
}

/// How the last guided flight ended, or `None` while it is under way.
pub async fn flight_end(client: &mut impl GhostClient) -> Option<String> {
    let input = client.call("get_flight_input", json!({})).await.unwrap_or_default();
    let guided = &input["guided"];
    guided["flight"].is_null().then(|| guided["last_end"].as_str().unwrap_or_default().to_owned())
}

/// Why the ship does not get to where a step wants it: the game finds no way around something, or other players
/// stand so near to it that the ship would have to leave them there.
#[derive(Debug)]
pub struct NoWay(pub String);

impl NoWay {
    fn too_close(danger: &Exposure) -> Self {
        Self(format!("other players are too close to it: {}", danger.reason()))
    }
}

impl std::fmt::Display for NoWay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NoWay {}

/// Substring reported in `guided.last_end` when the game client holds the throttle off what
/// `fly_to` sends (for example right after boarding a ship or dropping a shield).
pub const GAME_HOLDS_THROTTLE_END: &str = "holds the throttle off what fly_to sends";

/// Returns `true` when `guided.last_end` reports that the game held the throttle off `fly_to`
/// (distinct from a Leap holding the throttle at full).
pub fn is_held_throttle_end(end: &str) -> bool {
    end.contains(GAME_HOLDS_THROTTLE_END)
}

/// Clears a stuck throttle hold reported by `guided.last_end` before retrying `fly_to`: sends
/// `stop`, zeroes throttle (`set_throttle(0.0)`), and pauses briefly for the ship to settle.
/// Leaves `assisted_flight` unchanged so subsequent Leaps keep the ship's existing flight mode.
pub async fn clear_held_throttle(client: &mut impl GhostClient, options: &RunOptions) {
    let _ = client.call("stop", json!({})).await;
    let _ = client.call("set_throttle", json!({"fraction": 0.0})).await;
    options.log_decision("held_throttle_cleared", json!({"reason": GAME_HOLDS_THROTTLE_END}));
    let _ = client.wait_event(&["came_to_rest"], SOON.min(options.poll_interval)).await;
}

/// Fails with [`NoWay`] when the game says that the last guided flight ended before its end.
pub async fn ensure_arrived(client: &mut impl GhostClient) -> Result<()> {
    let end = flight_end(client).await.unwrap_or_default();
    ensure!(end.is_empty() || end.starts_with("arrived"), NoWay(format!("the flight ended short: {end}")));
    Ok(())
}

/// How far beside an object a Leap passes it, so that one that is released late goes by instead of hitting. A ship that
/// turns round to brake leaves this line by up to 870 m, and Leaps keep to it within 40 m.
const PASS_BESIDE_M: f64 = 1_100.0;
/// The same for the ball of a Stargate, beside which the ship also comes to rest. A jump works from 2.5 km, so a
/// ship that is up to 4 km too far or not far enough along the line can still jump from there.
const PASS_GATE_M: f64 = 2_000.0;
/// What a Leap takes of the ship's charge.
const LEAP_MJ_PER_S: f64 = ghost_world::leap::DEFAULT_LEAP_CAP_DRAIN_MW;
/// What braking takes at most: the first Leap goes on for up to 0.7 s longer, and the one back takes as long.
const BRAKE_MJ: f64 = 6.0;

/// How a Leap goes beside the body it is meant for, all distances from the body's surface.
#[derive(Debug, Clone, Copy)]
struct Pass<'a> {
    /// Which body that is, unless it is only a place.
    ball_id: Option<&'a str>,
    /// Where its line runs.
    beside_m: f64,
    /// From where on the coasting ship has arrived at any speed, provided that it also comes to rest that near.
    reach_m: f64,
    /// Whether the game has seen the way to be free up to there, so that it takes no detour hook to know that.
    is_free: bool,
    /// Whether a Leap comes to rest in reach, before it is level with the body, when nobody knows whether the way beside
    /// it is clear. Otherwise it ends well out of reach, as it does where that way is known to be shut.
    stops_in_reach: bool,
    /// How long the ship would take to what it can go to instead. When something keeps the way to the body shut and the
    /// rest of it should take longer than this, the ship turns away.
    other_s: f64,
}

/// A Leap that passes a body and comes to rest in reach of it.
#[derive(Debug)]
struct Beside {
    /// Where the ship comes to rest.
    aim: Vec3,
    /// Where it has arrived at any speed, provided that it also comes to rest in there.
    reach: Sphere,
    /// How far on its line it may run past `aim` and still do no harm and rest in reach.
    spare_m: f64,
    /// How far before `aim` it comes into reach.
    enters_m: f64,
    /// It ends before it is level with the body, and does not brake there.
    is_before: bool,
}

impl Beside {
    fn stretch(&self, here: Vec3, engines_m: f64) -> Stretch {
        Stretch {
            engines_m: engines_m.max(0.0),
            leap_m: norm(sub(self.aim, here)),
            spare_m: self.spare_m,
            coasts_in_m: self.enters_m,
            ..Stretch::default()
        }
    }
}

/// Where to aim a Leap on the same line as [`aim_beside`] that comes to rest before it is level with `body`: halfway from
/// where the line comes into reach to there. One that lets go late goes by, and has the whole rest of the reach for it.
/// `None` when no such line comes into reach.
fn aim_before(here: Vec3, body: &Sphere, pass: Pass<'_>) -> Option<Beside> {
    let near_m = body.radius + pass.beside_m;
    let nearest = past(here, sub(body.center, here), body.center, near_m)?;
    let reach = Sphere { center: body.center, radius: body.radius + pass.reach_m };
    let half_m = (reach.radius.powi(2) - near_m.powi(2)).max(0.0).sqrt() / 2.0;
    let way = sub(nearest, here);
    let aim = sub(nearest, scale(normalize(way)?, half_m));
    (half_m > 0.0 && norm(way) > half_m).then_some(Beside {
        aim,
        reach,
        spare_m: 3.0 * half_m,
        enters_m: half_m,
        is_before: true,
    })
}

/// Where to aim a Leap that passes `body`: halfway from the point of its line that is nearest to the body to where the
/// line leaves the reach. The ship then comes into reach faster, and so some 2 s sooner, than if it were to rest at the
/// nearest point, and one that lets go of the Leap 0.1 s late still comes to rest in reach. `None` when the ship is too
/// close to the body for such a line.
fn aim_beside(here: Vec3, body: &Sphere, pass: Pass<'_>) -> Option<Beside> {
    let near_m = body.radius + pass.beside_m;
    let nearest = past(here, sub(body.center, here), body.center, near_m)?;
    let reach = Sphere { center: body.center, radius: body.radius + pass.reach_m };
    let leaves_after_m = (reach.radius.powi(2) - near_m.powi(2)).max(0.0).sqrt();
    let on_m = if pass.is_free { 0.0 } else { leaves_after_m / 2.0 };
    let line = normalize(sub(nearest, here))?;
    let (spare_m, enters_m) = (leaves_after_m - on_m, leaves_after_m + on_m);
    Some(Beside { aim: add(nearest, scale(line, on_m)), reach, spare_m, enters_m, is_before: false })
}

/// A direction at a right angle to `line`.
pub fn square_to(line: Vec3) -> Option<Vec3> {
    let across = if line[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    normalize(cross(line, across))
}

/// Where to aim a Leap to `destination` so that it passes `body`. This is the destination itself, unless the
/// body is in the way: then it is the point next to the destination on the line that passes the body on that
/// side. `None` when the ship is too close to the body for such a line.
fn aim_past(here: Vec3, destination: Vec3, body: &Sphere) -> Option<Vec3> {
    let keep_m = body.radius + PASS_BESIDE_M;
    let (way, to_body) = (sub(destination, here), sub(body.center, here));
    let line = normalize(way)?;
    let level_m = dot(to_body, line);
    let in_between = level_m > 0.0 && level_m < norm(way);
    if !in_between || norm(sub(to_body, scale(line, level_m))) >= keep_m {
        return Some(destination);
    }
    past(here, way, body.center, keep_m)
}

/// The point next to the end of `way` on the line that passes `keep_m` beside `center`, on the side where the
/// way leads. `None` when the ship is nearer to it than that.
fn past(here: Vec3, way: Vec3, center: Vec3, keep_m: f64) -> Option<Vec3> {
    let to_body = sub(center, here);
    let sine = keep_m / norm(to_body);
    let ahead = normalize(to_body)?;
    let off = sub(way, scale(ahead, dot(way, ahead)));
    // Of a way straight through the body only rounding is left, which points anywhere.
    let aside = if norm(off) > 1e-6 * norm(way) { normalize(off) } else { square_to(ahead) }?;
    (sine < 1.0).then(|| {
        let line = add(scale(ahead, (1.0 - sine * sine).sqrt()), scale(aside, sine));
        add(here, scale(line, dot(way, line)))
    })
}

/// What is [kept](gmind_client::Kept::leap_ship) of the Leaps of the ship, with the speed and the number of them as last
/// seen. A ship that has not been looked at yet counts as the same one.
fn kept_leap_ship(client: &mut impl GhostClient, snap: Option<&SafetySnapshot>) -> Option<LeapShipParams> {
    let kept = client.kept()?;
    let (id, mut ship) = kept.leap_ship.clone()?;
    if snap.is_some_and(|snap| snap.ship_ball_id.as_ref() != Some(&id)) {
        return None;
    }
    if let Some((_, mps)) = kept.leap.as_ref().filter(|(of, mps)| *of == id && *mps > 500.0) {
        ship.leap_speed_mps = *mps;
    }
    if let Some((_, online)) = kept.online_leaps.as_ref().filter(|(of, online)| *of == id && !online.is_empty()) {
        ship.leap_cap_drain_mw = ghost_world::leap::leaps_drain_mw(online.len());
    }
    Some(ship)
}

/// Whether the ship has a Leap online.
async fn has_online_leap(client: &mut impl GhostClient, snap: Option<&SafetySnapshot>) -> bool {
    if kept_leap_ship(client, snap).is_some() {
        return true;
    }
    match client.call("list_modules", json!({})).await {
        Ok(modules) => ghost_world::wire::parse_fitted_modules(&modules).has_online_leap,
        Err(_) => snap.is_some_and(|snap| snap.leap_out_mps.is_some()),
    }
}

/// What the choice between a Leap and the engines has to know of the ship of `snap`.
pub(crate) async fn leap_figures(client: &mut impl GhostClient, snap: &SafetySnapshot) -> LeapShipParams {
    let mut ship = if let Some(ship) = kept_leap_ship(client, Some(snap)) {
        ship
    } else if has_online_leap(client, Some(snap)).await {
        read_leap_ship_params(client, snap).await
    } else {
        LeapShipParams { has_online_leap: false, ..ghost_world::WorldState::default().ship_params }
    };
    // (a shield holds the top speed at 0, and a Leap raises it)
    if let Some(mps) = snap.sublight_max_mps.or(snap.max_speed.filter(|mps| *mps <= 500.0)).filter(|mps| *mps > 1.0) {
        ship.cruise_speed_mps = mps;
    }
    (ship.cap_mj, ship.cap_max_mj) = (snap.capacitor, snap.capacitor_capacity);
    ship.fuel_units = snap.fuel.unwrap_or(ship.fuel_units);
    if let Some(kg) = snap.warp_burn_per_second.filter(|kg| *kg > 0.0) {
        ship.leap_fuel_rate_per_s = kg;
    }
    ship
}

/// Chooses between a Leap and the engines for a stretch that leads to `to`, by what each costs the ship now.
pub fn choose_way_now(
    ship: &LeapShipParams,
    snap: &SafetySnapshot,
    stretch: Stretch,
    to: Vec3,
    options: &RunOptions,
) -> FlightChoice {
    let external_k = crate::exec::route::estimate_sunlit_external_k(snap, to, options).unwrap_or(snap.external_k);
    let heat = StretchHeat {
        model: snap.thermal_model_for(external_k),
        internal_k: snap.internal_k,
        overheat_at_k: if snap.heat_immune { 0.0 } else { snap.overheat_at_k },
    };
    let is_sunlit = !snap.is_shaded(options.limits.sunlit_k);
    let start_mj = leap_resume_cap_mj_with_drain(
        stretch.leap_m,
        ship.leap_speed_mps,
        ship.cap_max_mj,
        is_sunlit,
        ship.leap_cap_drain_mw,
    );
    let stretch = Stretch { start_mj, ..stretch };
    choose_way(ship, &stretch, Some(&heat), DEFAULT_CAP_RECHARGE_MW, options.flight_economy)
}

/// How much fuel and charge count at least on a flight with a [lookout](ExecContext::lookout), as a drill flies to its next
/// place to shoot from: as much as time. The lasers and the Leap out of a fight live on the same charge, and a ship that
/// comes out of a short Leap is too fast to hit anything at first.
const LOOKOUT_ECONOMY: f64 = 0.5;

/// [Chooses](choose_way_now) for a ship that has not been looked at yet. `None` without a Leap online, and where the shortest
/// Leap is known to run past the end, for which nothing else is read.
pub async fn choose_flight(
    client: &mut impl GhostClient,
    stretch: Stretch,
    to: Vec3,
    ctx: &mut ExecContext<'_>,
) -> Result<Option<FlightChoice>> {
    let known = kept_leap_ship(client, ctx.seen.as_ref());
    if known.is_some_and(|ship| stretch.leap_m + stretch.spare_m < ship.shortest_leap_m())
        || !has_online_leap(client, ctx.seen.as_ref()).await
    {
        return Ok(None);
    }
    let snap = gmind_spec::run_options::on_heap(|| ctx.read(client)).await?;
    let ship = leap_figures(client, &snap).await;
    if ctx.lookout.is_some() {
        let flight_economy = ctx.options.flight_economy.max(LOOKOUT_ECONOMY);
        let options = RunOptions { flight_economy, ..ctx.options.clone() };
        return Ok(Some(choose_way_now(&ship, &snap, stretch, to, &options)));
    }
    Ok(Some(choose_way_now(&ship, &snap, stretch, to, ctx.options)))
}

/// Whether the ship [chooses](choose_flight) to leap a stretch, and a record of it when it does not. A travel that leaps
/// records that itself.
async fn leaps_there(
    client: &mut impl GhostClient,
    stretch: Stretch,
    to: Vec3,
    ctx: &mut ExecContext<'_>,
) -> Result<bool> {
    let Some(choice) = choose_flight(client, stretch, to, ctx).await? else { return Ok(false) };
    let leaps = choice.leaps && guard_lets_leap(client, ctx).await;
    if !leaps {
        log_choice(ctx.options, stretch.engines_m, &choice);
    }
    Ok(leaps)
}

/// Whether the ship could still get away in time if it set off on a Leap now, by what [`choose_flight`] has just seen.
async fn guard_lets_leap(client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> bool {
    let Some(snap) = ctx.seen.clone() else { return false };
    let found = gmind_spec::run_options::on_heap(|| {
        evaluate_guard_chain(client, &snap, ctx.baseline_hull_damage, None, ctx.options)
    })
    .await;
    let is_closed = found.1.is_closed();
    ctx.guarded = Some((tokio::time::Instant::now(), Box::new(found)));
    is_closed
}

/// How long a Leap over `leap_m` should take, with turning, until the coasting ship has slowed down to `end_mps`.
fn reckoned_leap_s(ship: &LeapShipParams, leap_m: f64, end_mps: f64) -> f64 {
    let flown = simulate_leap_leg(ship, leap_m, 0.0, 0.0, false);
    let coasts_s = ship.tau_s() * (flown.peak_speed_mps / end_mps.max(1.0)).max(1.0).ln();
    LEAP_ALIGN_OVERHEAD_S + flown.hold_s + coasts_s
}

/// Records what both ways of flying a stretch would cost, and which one the ship takes.
pub(crate) fn log_choice(options: &RunOptions, distance_m: f64, choice: &FlightChoice) {
    let mut record = json!(choice);
    record["distance_m"] = json!(distance_m.round());
    options.log_decision("leap_or_engines", record);
}

/// Whether the ship is inside the bounds of a large structure, whose walls may stand around it.
async fn is_enclosed(client: &mut impl GhostClient) -> bool {
    let listed = client.call("list_collision_objects", json!({})).await.unwrap_or_default();
    listed["objects"].as_array().into_iter().flatten().any(|object| {
        object["type_name"] != "Dungeon Decor"
            && object["gap"].as_f64().is_some_and(|gap_m| gap_m <= 0.0)
            && object["radius"].as_f64().is_some_and(|radius_m| radius_m >= 100.0)
    })
}

/// Flies to a point, by Leap when that costs the ship less than its engines.
pub async fn fly_point(
    client: &mut impl GhostClient,
    point: Vec3,
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    fly_point_with_leap(client, point, gap_m, false, ctx).await
}

/// Maximum reach (m) checked by the pre-departure `look_around` clear-lane probe. Capping this to
/// immediate departure clearance prevents a coarse 28.6 deg cube-grid cone from hitting the
/// destination structure's own flanking walls 15-20 km away; `LeapLeg` handles exact-corridor
/// obstacles along the real nose line once the Leap begins.
const DEPARTURE_LANE_LOOK_M: f64 = 2_000.0;
/// Minimum forward-hemisphere obstacle clearance (m) required before ordering `fly_to(go_around: false)`
/// to turn onto a Leap line. Covers both the blind zone below `LANE_M` (60 m) and the 60-66 m
/// close-approach band where a Leap turn can clip an obstacle at high speed, while staying below
/// 70 m so normal beside-rock departures (`>= 70 m`) do not add an unnecessary sublight backoff.
const CLOSE_LEAP_CLEARANCE_M: f64 = 69.5;
/// Descending 3-step `(width_m, reach_m)` probe ladder for close-obstacle detection. Probing
/// `width = 32 m` first detects every obstacle from 32 to 70 m (including narrow `radius >= 10 m`
/// arms between the 26 thin rays) in a single RPC; falling back to `10 m` then `0 m` covers 0-32 m
/// while adding at most 1 RPC over `#100` in open space.
const CLOSE_LEAP_PROBES: [(f64, f64); 3] = [
    (32.0, 100.0),
    (10.0, 50.0),
    (0.0, 15.0),
];
/// Thin-ray scan reach (m) used to pick a clear backoff direction away from a close obstacle.
const CLOSE_LEAP_BACKOFF_SCAN_M: f64 = 250.0;
/// Distance (m) flown away from a close obstacle before re-entering Leap alignment.
const CLOSE_LEAP_BACKOFF_STEP_M: f64 = 100.0;
/// Distance (m) the ship must move past a prior backoff spot before a later leg may back off again.
const CLOSE_LEAP_BACKOFF_RESET_M: f64 = 500.0;

enum CloseLeapClearance {
    Clear,
    BackedOff,
    Blocked(String),
}

/// Checks whether an obstacle sits within `CLOSE_LEAP_CLEARANCE_M` (68 m) in the forward
/// hemisphere of `leg_target` before ordering `fly_to(go_around: false)` for a Leap.
/// Probes a descending `(width_m, reach_m)` ladder so narrow arms (radius 10-25 m) between the
/// 26 thin rays are caught at every distance from 0 to 68 m without false triggers at >= 70 m.
/// When a close obstacle sits ahead, backs off `CLOSE_LEAP_BACKOFF_STEP_M` along a clear ray
/// pointing away from the close obstacle(s) so `LeapLeg` can turn and fly aside cleanly.
async fn clear_close_obstacle_before_leap(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    here: Vec3,
    leg_target: Vec3,
    backed_off_close: &mut Option<Vec3>,
    ctx: &mut ExecContext<'_>,
) -> Result<CloseLeapClearance> {
    if snap.speed >= 500.0 {
        return Ok(CloseLeapClearance::Clear);
    }
    if backed_off_close.is_some_and(|spot| norm(sub(here, spot)) > CLOSE_LEAP_BACKOFF_RESET_M) {
        *backed_off_close = None;
    }
    let Some(line) = normalize(sub(leg_target, here)) else {
        return Ok(CloseLeapClearance::Clear);
    };
    let mut probed: Option<(Around, f64)> = None;
    for &(width_m, reach_m) in &CLOSE_LEAP_PROBES {
        let Ok(around) = look_around_width(client, reach_m, width_m).await else {
            return Ok(CloseLeapClearance::Clear);
        };
        if around.free.is_empty() && around.blocked.is_empty() {
            return Ok(CloseLeapClearance::Clear);
        }
        if !around.blocked.is_empty() {
            probed = Some((around, width_m));
            break;
        }
    }
    let Some((around, wide_offset_m)) = probed else {
        return Ok(CloseLeapClearance::Clear);
    };
    let mut closest_ahead_m = f64::INFINITY;
    let mut closest_ahead_dir: Option<Vec3> = None;
    let mut close_dirs: Vec<Vec3> = Vec::new();
    for (way, hit) in &around.blocked {
        let Some(d) = hit["distance"]
            .as_f64()
            .map(|d| d + wide_offset_m)
            .filter(|d| d.is_finite() && *d < CLOSE_LEAP_CLEARANCE_M)
        else {
            continue;
        };
        close_dirs.push(*way);
        if dot(line, *way) > 0.0 && d < closest_ahead_m {
            closest_ahead_m = d;
            closest_ahead_dir = Some(*way);
        }
    }
    let Some(closest_obs_dir) = closest_ahead_dir else {
        return Ok(CloseLeapClearance::Clear);
    };
    if backed_off_close.is_some() {
        return Ok(CloseLeapClearance::Blocked(format!(
            "obstacle {closest_ahead_m:.0} m ahead blocks Leap turn after backoff"
        )));
    }
    let Ok(scan) = look_around_width(client, CLOSE_LEAP_BACKOFF_SCAN_M, 0.0).await else {
        return Ok(CloseLeapClearance::Blocked(format!(
            "obstacle {closest_ahead_m:.0} m ahead blocks Leap turn and backoff scan failed"
        )));
    };
    let away_margin = |dir: Vec3| -> f64 {
        close_dirs
            .iter()
            .map(|obs| -dot(dir, *obs))
            .fold(f64::INFINITY, f64::min)
    };
    let mean_away = |dir: Vec3| -> f64 {
        let sum: f64 = close_dirs.iter().map(|obs| -dot(dir, *obs)).sum();
        sum / (close_dirs.len().max(1) as f64)
    };
    let enclosed = is_enclosed_by_walls(&scan);
    let chosen: Option<(Vec3, f64)> = scan
        .free
        .iter()
        .copied()
        .filter(|&dir| away_margin(dir) >= 0.0)
        .max_by(|a, b| {
            away_margin(*a)
                .total_cmp(&away_margin(*b))
                .then_with(|| dot(line, *a).total_cmp(&dot(line, *b)))
        })
        .map(|dir| (dir, CLOSE_LEAP_BACKOFF_SCAN_M))
        .or_else(|| {
            // Wide probes beside a single large rock (>= 200 m radius at 20 m) can block an
            // ~85 deg cone so the nearest off-axis grid ray behind the ship has away_margin
            // slightly below 0 against an edge ray while pointing into open space. Never use
            // this fallback when thin-ray `scan` shows opposing walls (boxed-in ship).
            if enclosed {
                return None;
            }
            scan.free
                .iter()
                .copied()
                .filter(|&dir| -dot(dir, closest_obs_dir) > 0.2)
                .max_by(|a, b| {
                    mean_away(*a)
                        .total_cmp(&mean_away(*b))
                        .then_with(|| away_margin(*a).total_cmp(&away_margin(*b)))
                })
                .map(|dir| (dir, CLOSE_LEAP_BACKOFF_SCAN_M))
        })
        .or_else(|| {
            scan.blocked
                .iter()
                .filter_map(|(dir, hit)| {
                    let d = hit["distance"].as_f64().filter(|d| d.is_finite() && *d >= 120.0)?;
                    (away_margin(*dir) >= 0.0
                        || (!enclosed && -dot(*dir, closest_obs_dir) > 0.2))
                        .then_some((*dir, d))
                })
                .max_by(|a, b| a.1.total_cmp(&b.1))
        });
    let Some((back_dir, clear_m)) = chosen else {
        return Ok(CloseLeapClearance::Blocked(format!(
            "obstacle {closest_ahead_m:.0} m ahead blocks Leap turn and no clear backoff direction exists"
        )));
    };
    let step_m = CLOSE_LEAP_BACKOFF_STEP_M.min(clear_m * 0.5);
    let back_pt = add(here, scale(back_dir, step_m));
    if ctx.options.check_destination(snap.solar_system_id, back_pt).is_err() {
        return Ok(CloseLeapClearance::Blocked(format!(
            "obstacle {closest_ahead_m:.0} m ahead blocks Leap turn and backoff enters restricted zone"
        )));
    }
    if snap.speed > 1.0 {
        let _ = client.call("stop", json!({})).await;
    }
    ctx.options.log_decision(
        "leap_close_obstacle_backoff",
        json!({
            "closest_ahead_m": closest_ahead_m.round(),
            "back_dir": back_dir,
            "step_m": step_m.round(),
        }),
    );
    *backed_off_close = Some(here);
    let _ = crate::exec::route::fly_straight(client, back_pt, 25.0, ctx).await?;
    let _ = client.call("stop", json!({})).await;
    Ok(CloseLeapClearance::BackedOff)
}
/// Suggested distance (m) along the clearest open direction when refusing a Leap inside walls.
const ENCLOSED_EXIT_SUGGEST_M: f64 = 1_000.0;
/// Two blocked rays pointing nearly opposite each other (`dot <= -0.85`, >= 148 deg apart)
/// within this distance mean the ship sits between opposing structure walls rather than
/// outside one wall in open space.
const ENCLOSING_WALL_M: f64 = 500.0;
const OPPOSING_WALL_COS: f64 = -0.85;

/// Whether `around` shows the ship surrounded or boxed between opposing walls within
/// `ENCLOSING_WALL_M`.
fn is_enclosed_by_walls(around: &Around) -> bool {
    if around.free.is_empty() {
        return true;
    }
    let close_walls: Vec<Vec3> = around
        .blocked
        .iter()
        .filter(|(_, hit)| hit["distance"].as_f64().is_some_and(|d| d <= ENCLOSING_WALL_M))
        .map(|(way, _)| *way)
        .collect();
    close_walls.iter().enumerate().any(|(i, a)| {
        close_walls[i + 1..].iter().any(|b| dot(*a, *b) <= OPPOSING_WALL_COS)
    })
}

/// Checks via wide + thin `look_around` out to `DEPARTURE_LANE_LOOK_M` (2 km) whether a ship
/// inside a giant hollow structure's bounding sphere sits in a closed hall (no free rays within
/// 2 km) or between opposing walls within `ENCLOSING_WALL_M` (500 m), failing closed on a failed
/// or empty look.
pub async fn is_enclosed_by_walls_near_structure(client: &mut impl GhostClient) -> bool {
    let Ok(mut around) = look_around(client, DEPARTURE_LANE_LOOK_M).await else {
        return true;
    };
    if around.free.is_empty() && around.blocked.is_empty() {
        return true;
    }
    if around.blocked.is_empty() {
        let Ok(thin) = look_around_width(client, DEPARTURE_LANE_LOOK_M, 0.0).await else {
            return true;
        };
        if thin.free.is_empty() && thin.blocked.is_empty() {
            return true;
        }
        around = thin;
    }
    is_enclosed_by_walls(&around)
}

/// Outcome of checking whether a ship inside a large structure's bounding sphere can depart by Leap.
#[derive(Debug, Clone, PartialEq)]
pub enum LeapLaneCheck {
    /// Not enclosed by opposing walls and has clear forward-hemisphere space (either straight
    /// ahead or to fly aside around a structure arm).
    Clear,
    /// Enclosed by walls, blocked across the entire forward hemisphere, or `look_around` failed/empty.
    Blocked {
        /// Clearest open unit direction, suggested point to fly to first, and verified clear distance (m).
        clearest_opening: Option<(Vec3, Vec3, f64)>,
    },
}

impl LeapLaneCheck {
    pub fn is_clear(&self) -> bool {
        matches!(self, Self::Clear)
    }

    pub fn refusal_message(&self) -> String {
        match self {
            Self::Blocked { clearest_opening: Some((dir, pt, clear_m)) } => format!(
                "leap_required: ship is inside an enclosing structure and cannot Leap; clearest opening is dir [{:.2}, {:.2}, {:.2}] (clear {:.0} m), fly to [{:.0}, {:.0}, {:.0}] first",
                dir[0], dir[1], dir[2], clear_m, pt[0], pt[1], pt[2]
            ),
            _ => "leap_required: ship is inside an enclosing structure and cannot Leap".to_owned(),
        }
    }
}

/// Picks the clearest open departure direction and a waypoint to fly to first from `around`.
/// Prefers rays completely clear out to `reach_m` (choosing the one best aligned with `line`),
/// falling back to the farthest blocked ray when at least 100 m of room exists.
fn clearest_opening_from_around(
    around: &Around,
    here: Vec3,
    line: Vec3,
    reach_m: f64,
) -> Option<(Vec3, Vec3, f64)> {
    if let Some(&dir) = around
        .free
        .iter()
        .max_by(|a, b| dot(line, **a).total_cmp(&dot(line, **b)))
    {
        let step_m = reach_m.min(ENCLOSED_EXIT_SUGGEST_M);
        return Some((dir, add(here, scale(dir, step_m)), reach_m));
    }
    let (dir, clear_m) = around
        .blocked
        .iter()
        .filter_map(|(way, hit)| {
            let d = hit["distance"].as_f64().filter(|d| d.is_finite() && *d >= 100.0)?;
            Some((*way, d))
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    let step_m = (clear_m * 0.5).min(ENCLOSED_EXIT_SUGGEST_M);
    Some((dir, add(here, scale(dir, step_m)), clear_m))
}

/// Whether `around` shows the ship outside enclosing walls with at least one free departure ray in
/// the forward hemisphere (`dot(line, way) > 0`), so `LeapLeg` can either Leap straight or fly
/// aside around a structure arm on the direct line.
fn has_clear_leap_lane(around: &Around, line: Vec3) -> bool {
    if is_enclosed_by_walls(around) {
        return false;
    }
    around.free.iter().any(|way| dot(line, *way) > 0.0)
}

/// Checks `look_around` against nearby structure walls when `list_collision_objects` reports the
/// ship inside a large structure's bounding sphere (`gap <= 0`). Re-probes with thin rays
/// (`width: 0`) if the wide look returns no hits; when both looks are answered with free rays and
/// no walls appear within reach, the ship is in the open and can Leap. When outside opposing walls
/// and open space exists in the forward hemisphere, lets `LeapLeg` fly aside around any obstacle on
/// the direct line; when enclosed or blocked, includes the clearest open direction and waypoint to
/// fly to first.
pub async fn check_leap_lane_near_structure(
    client: &mut impl GhostClient,
    here: Vec3,
    point: Vec3,
    dist_m: f64,
) -> LeapLaneCheck {
    let Some(line) = normalize(sub(point, here)) else {
        return LeapLaneCheck::Blocked { clearest_opening: None };
    };
    let reach_m = dist_m.min(DEPARTURE_LANE_LOOK_M);
    let Ok(mut around) = look_around(client, reach_m).await else {
        return LeapLaneCheck::Blocked { clearest_opening: None };
    };
    if around.free.is_empty() && around.blocked.is_empty() {
        return LeapLaneCheck::Blocked { clearest_opening: None };
    }
    if around.blocked.is_empty() {
        let Ok(thin) = look_around_width(client, reach_m, 0.0).await else {
            return LeapLaneCheck::Blocked { clearest_opening: None };
        };
        if thin.free.is_empty() && thin.blocked.is_empty() {
            return LeapLaneCheck::Blocked { clearest_opening: None };
        }
        around = thin;
    }
    if has_clear_leap_lane(&around, line) {
        LeapLaneCheck::Clear
    } else {
        LeapLaneCheck::Blocked {
            clearest_opening: clearest_opening_from_around(&around, here, line, reach_m),
        }
    }
}

/// Convenience boolean wrapper around [`check_leap_lane_near_structure`].
pub async fn has_clear_leap_lane_near_structure(
    client: &mut impl GhostClient,
    here: Vec3,
    point: Vec3,
    dist_m: f64,
) -> bool {
    check_leap_lane_near_structure(client, here, point, dist_m)
        .await
        .is_clear()
}

/// Like [`fly_point`], optionally requiring a Leap (`require_leap = true`, from a `flight`
/// step with `leap: true`). When `require_leap` is set, refuses before leaving shade if the ship has no
/// online Leap/boosters, lacks a clear Leap lane out of an enclosing structure, or is closer than its
/// shortest Leap takes it.
pub async fn fly_point_with_leap(
    client: &mut impl GhostClient,
    point: Vec3,
    gap_m: f64,
    require_leap: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let ship = client.call("get_ship_state", json!({})).await.unwrap_or_default();
    let here = parse_vec3(&ship["position"]);
    if let Some(here_pos) = here {
        let dist_m = norm(sub(point, here_pos));
        if require_leap {
            let fitted = client
                .call("list_modules", json!({}))
                .await
                .ok()
                .map(|m| ghost_world::wire::parse_fitted_modules(&m));
            let has_ready_leap = fitted
                .as_ref()
                .is_some_and(|f| f.has_online_leap && f.online_boosters > 0);
            if !has_ready_leap {
                return Err(NoWay(
                    "leap_required: ship lacks an online Leap and online Leap Booster".into(),
                )
                .into());
            }
            if is_enclosed(client).await {
                let lane = check_leap_lane_near_structure(client, here_pos, point, dist_m).await;
                if !lane.is_clear() {
                    return Err(NoWay(lane.refusal_message()).into());
                }
            }
            let snap = gmind_spec::run_options::on_heap(|| ctx.read(client)).await?;
            let least_m = leap_figures(client, &snap).await.shortest_leap_m();
            if dist_m < least_m {
                return Err(NoWay(format!(
                    "leap_required: target is {dist_m:.0} m away (minimum Leap distance is {least_m:.0} m)"
                ))
                .into());
            }
            let style = TravelStyle {
                leap_into: true,
                plan_shaded: true,
                require_leap: true,
                leap_only: false,
            };
            let legs = travel_styled(client, &spot(point), gap_m, None, None, style, ctx).await?;
            let arrival = ctx.seen.as_ref();
            let external_k = arrival.map_or(0.0, |s| s.external_k);
            let shaded = arrival.is_some_and(|s| s.is_shaded(ctx.options.limits.sunlit_k));
            return Ok(json!({
                "point": point,
                "multihop": legs,
                "external_k": external_k,
                "shaded": shaded,
            }));
        }
        // So far off, the travel sees to cooling stops and to charge, by whichever way it flies.
        if dist_m >= gmind_spec::solids::REACH_M {
            let legs = travel_point_multihop(client, point, gap_m, ctx).await?;
            return Ok(json!({"point": point, "multihop": legs}));
        }
        if dist_m > gap_m {
            let choice = choose_flight(client, Stretch::to_point(dist_m, gap_m), point, ctx).await?;
            if let Some(ref choice) = choice {
                let has_leap = choice.leaps
                    && guard_lets_leap(client, ctx).await
                    && (!is_enclosed(client).await
                        || has_clear_leap_lane_near_structure(client, here_pos, point, dist_m).await);
                if !has_leap {
                    log_choice(ctx.options, dist_m, choice);
                }
                if has_leap {
                    let style = TravelStyle {
                        leap_into: true,
                        plan_shaded: true,
                        require_leap: false,
                        leap_only: false,
                    };
                    let legs =
                        travel_styled(client, &spot(point), gap_m, None, None, style, ctx).await?;
                    let arrival = ctx.seen.as_ref();
                    let external_k = arrival.map_or(0.0, |s| s.external_k);
                    let shaded = arrival.is_some_and(|s| s.is_shaded(ctx.options.limits.sunlit_k));
                    return Ok(json!({
                        "point": point,
                        "multihop": legs,
                        "external_k": external_k,
                        "shaded": shaded,
                    }));
                }
            }
            // (this refuses nothing to a ship that flees or whose mission overrides escape)
            let heat_check = crate::exec::route::check_short_sunlit_flight_heat_with_leap_hint(
                client,
                here_pos,
                point,
                "sunlit point flight",
                false,
                ctx,
            )
            .await;
            // When a sunlit leg would overheat on engines (heat_check refused), Leap it
            // with `require_leap = true` and `leap_into = true` if the ship can and an online Leap +
            // booster is fitted; otherwise fail `too_hot` in shade before moving.
            if let Err(heat_err) = heat_check {
                let has_leap = choice.is_some_and(|choice| choice.can_leap())
                    && client
                        .call("list_modules", json!({}))
                        .await
                        .ok()
                        .is_some_and(|m| {
                            let f = ghost_world::wire::parse_fitted_modules(&m);
                            f.has_online_leap && f.online_boosters > 0
                        });
                if has_leap {
                    let style = TravelStyle {
                        leap_into: true,
                        plan_shaded: true,
                        require_leap: true,
                        leap_only: false,
                    };
                    let legs =
                        travel_styled(client, &spot(point), gap_m, None, None, style, ctx).await?;
                    let arrival = ctx.seen.as_ref();
                    let external_k = arrival.map_or(0.0, |s| s.external_k);
                    let shaded = arrival.is_some_and(|s| s.is_shaded(ctx.options.limits.sunlit_k));
                    return Ok(json!({
                        "point": point,
                        "multihop": legs,
                        "external_k": external_k,
                        "shaded": shaded,
                    }));
                }
                return Err(heat_err);
            }
        }
    }
    fly_point_direct(client, point, gap_m, ctx).await
}

async fn fly_point_direct(
    client: &mut impl GhostClient,
    point: Vec3,
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    check_place(client, Destination::Point(point), ctx).await?;
    let options = ctx.options;
    let arrival = fly_point_guarded_with_ctx(client, point, gap_m, ctx).await?;
    let shaded = arrival.is_shaded(options.limits.sunlit_k);
    Ok(json!({"point": point, "external_k": arrival.external_k, "shaded": shaded}))
}

/// Travel to within `gap_m` of something small in open space, such as a wreck, where the ship may still coast at some
/// 600 m/s, but comes to rest within that distance. A Leap goes beside it when the detour hook knows the way to be clear,
/// and otherwise ends short of it as usual. Fails with [`NoWay`] when the way stays shut and should take longer than
/// `other_s`, in which the ship would get to something else.
pub async fn travel_into_reach(
    client: &mut impl GhostClient,
    destination: Vec3,
    ball_id: Option<&str>,
    gap_m: f64,
    other_s: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let (is_free, stops_in_reach) = (false, false);
    let pass = Pass { ball_id, beside_m: PASS_BESIDE_M, reach_m: gap_m, is_free, stops_in_reach, other_s };
    travel(client, &spot(destination), gap_m, Some(pass), None, ctx).await
}

/// Like [`travel_into_reach`], for a ship that goes to one such thing only. Its Leap ends short of the distance only where
/// the way beside the thing is known to be shut, and not already where nobody knows that way.
pub async fn travel_to_use(
    client: &mut impl GhostClient,
    destination: Vec3,
    ball_id: &str,
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let ball_id = Some(ball_id);
    let (is_free, stops_in_reach, other_s) = (false, true, f64::INFINITY);
    let pass = Pass { ball_id, beside_m: PASS_BESIDE_M, reach_m: gap_m, is_free, stops_in_reach, other_s };
    travel(client, &spot(destination), gap_m, Some(pass), None, ctx).await
}

/// Travel to within `gap_m` of the ball of a Stargate, from where the ship can jump at any speed. A Leap passes beside the
/// ball. It comes to rest before it is level with that when nobody knows the way to be clear, and out of reach before the
/// ball where the way is shut.
pub async fn travel_to_gate(
    client: &mut impl GhostClient,
    ball: &Sphere,
    ball_id: &str,
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let ball_id = Some(ball_id);
    let (is_free, stops_in_reach, other_s) = (false, true, f64::INFINITY);
    let pass = Pass { ball_id, beside_m: PASS_GATE_M, reach_m: gap_m, is_free, stops_in_reach, other_s };
    travel(client, ball, gap_m, Some(pass), None, ctx).await
}

/// Whether [`travel_to_gate`] is to take the ship from `here` to a gate: on a far way, or where a Leap costs less than the
/// engines.
pub async fn leaps_to_gate(
    client: &mut impl GhostClient,
    ball: &Sphere,
    here: Vec3,
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<bool> {
    let far_m = norm(sub(ball.center, here)) - ball.radius;
    if far_m >= gmind_spec::solids::REACH_M {
        return Ok(true);
    }
    let (is_free, stops_in_reach, other_s) = (false, true, f64::INFINITY);
    let pass = Pass { ball_id: None, beside_m: PASS_GATE_M, reach_m: gap_m, is_free, stops_in_reach, other_s };
    let Some(way) = aim_before(here, ball, pass) else { return Ok(false) };
    leaps_there(client, way.stretch(here, far_m - gap_m), near_side(ball, here), ctx).await
}

/// A place without a size.
fn spot(center: Vec3) -> Sphere {
    Sphere { center, radius: 0.0 }
}

/// Resolves 3D positions of NPCs in `snap.npcs` whose lower-bound distance to `place` could put them within
/// `FERAL_GUARD_M` or within harming range, reusing cached positions on `ctx.raiders_at` while fresh.
async fn resolve_raiders_near(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    here: Vec3,
    place: Vec3,
    target: RaidTarget,
    ctx: &mut ExecContext<'_>,
) -> HashMap<String, Vec3> {
    let holds = ctx.options.poll_interval;
    let (asked, mut known) = match ctx.raiders_at.take().filter(|(asked, _)| asked.elapsed() < holds) {
        Some(cached) => cached,
        None => (tokio::time::Instant::now(), HashMap::new()),
    };
    let span_m = norm(sub(place, here));
    let mut missing: Vec<(f64, NearbyShipSummary)> = snap
        .npcs
        .iter()
        .filter(|raider| !known.contains_key(&raider.ball_id))
        .filter_map(|raider| {
            let least_m = (raider.distance_m - span_m).abs();
            let candidate = NearbyShipSummary { distance_m: least_m, ..raider.clone() };
            let relevant = !crate::raid::is_peaceful(raider)
                && crate::raid::is_armed(raider)
                && (least_m <= crate::raid::FERAL_GUARD_M || crate::raid::could_harm(&candidate, &target));
            relevant.then(|| (least_m, raider.clone()))
        })
        .collect();
    if !missing.is_empty() {
        missing.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut to_place: Vec<NearbyShipSummary> = missing.into_iter().map(|(_, r)| r).collect();
        place_ships(client, here, &mut to_place).await;
        for raider in to_place {
            if let Some(pos) = raider.position {
                known.insert(raider.ball_id, pos);
            }
        }
    }
    ctx.raiders_at = Some((asked, known.clone()));
    known
}

/// What the raiders around the ship of `snap`, which is `here`, could do to it at `place` before a cast got it away. The
/// way there and a loot take as long as a cast, so what a Leap first would save does not count. Where the raiders are is
/// asked only when that decides, and then does for every place that the step judges until its next look would be due.
pub async fn raid_at(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    here: Vec3,
    place: Vec3,
    ctx: &mut ExecContext<'_>,
) -> Raid {
    let target = RaidTarget { leap_out_mps: None, corruption: None, ..snap.as_target(&ctx.limits) };
    let judge = |raiders_at: &HashMap<String, Vec3>| {
        let seen = snap.npcs.iter().map(|raider| {
            let least_m = (raider.distance_m - norm(sub(place, here))).abs();
            let distance_m = raiders_at.get(&raider.ball_id).map_or(least_m, |at| norm(sub(*at, place)));
            NearbyShipSummary { distance_m, ..raider.clone() }
        });
        Raid::new(seen, target)
    };
    let at_worst = judge(&HashMap::new());
    if !at_worst.is_to_be_avoided() {
        return at_worst;
    }
    let raiders_at = resolve_raiders_near(client, snap, here, place, target, ctx).await;
    judge(&raiders_at)
}

/// Evaluates both [`Raid`] and the list of armed non-peaceful ferals within [`FERAL_GUARD_M`](crate::raid::FERAL_GUARD_M)
/// of `place`, resolving 3D positions whenever any listed NPC could be near `place` or trigger `is_to_be_avoided`.
/// Returns `(raid, guarding_ferals_nearest_first, resolved_positions)`.
pub async fn listed_raiders_at(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    here: Vec3,
    place: Vec3,
    ctx: &mut ExecContext<'_>,
) -> (Raid, Vec<NearbyShipSummary>, HashMap<String, Vec3>) {
    let target = RaidTarget { leap_out_mps: None, corruption: None, ..snap.as_target(&ctx.limits) };
    let span_m = norm(sub(place, here));
    let project = |raiders_at: &HashMap<String, Vec3>| -> Vec<NearbyShipSummary> {
        snap.npcs
            .iter()
            .map(|raider| {
                let least_m = (raider.distance_m - span_m).abs();
                let position = raiders_at.get(&raider.ball_id).copied();
                let distance_m = position.map_or(least_m, |at| norm(sub(at, place)));
                NearbyShipSummary { distance_m, position, ..raider.clone() }
            })
            .collect()
    };
    let worst_seen = project(&HashMap::new());
    let worst_has_guard = worst_seen.iter().any(|r| {
        !crate::raid::is_peaceful(r) && crate::raid::is_armed(r) && r.distance_m <= crate::raid::FERAL_GUARD_M
    });
    let at_worst = Raid::new(worst_seen.into_iter(), target);
    if !worst_has_guard && !at_worst.is_to_be_avoided() {
        return (at_worst, Vec::new(), HashMap::new());
    }
    let raiders_at = resolve_raiders_near(client, snap, here, place, target, ctx).await;
    let seen = project(&raiders_at);
    let mut guarding: Vec<NearbyShipSummary> = seen
        .iter()
        .filter(|r| {
            !crate::raid::is_peaceful(r) && crate::raid::is_armed(r) && r.distance_m <= crate::raid::FERAL_GUARD_M
        })
        .cloned()
        .collect();
    guarding.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    let raid = Raid::new(seen.into_iter(), target);
    (raid, guarding, raiders_at)
}

/// The point of a body that is nearest to `here`.
fn near_side(body: &Sphere, here: Vec3) -> Vec3 {
    add(body.center, scale(safe_unit_toward(body.center, here), body.radius))
}

/// Refuses a place in the extreme heat of a star.
pub(crate) async fn keep_off_star(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    place: Vec3,
    ctx: &ExecContext<'_>,
) -> Result<()> {
    let atlas = ctx.options.atlas.as_ref();
    let (system, here) = (snap.solar_system_id, snap.position);
    let thermal =
        crate::exec::gate::resolve_system_star_thermal(client, system, atlas, here, snap.external_k, false).await;
    let is_fleeing = ctx.options.is_fleeing;
    crate::exec::gate::check_destination_star_and_heat(&thermal, here, place, 0.0, is_fleeing, "flight")?;
    Ok(())
}

/// Refuses a far point for all that [`fly_point`] refuses it for, before the ship sets out on a way round to it.
pub(crate) async fn check_far_point(
    client: &mut impl GhostClient,
    place: Vec3,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let mut snap = ctx.read(client).await?;
    ctx.options.check_destination(snap.solar_system_id, place)?;
    keep_off_star(client, &snap, place, ctx).await?;
    let company = ctx.company_for(client, &mut snap, place).await;
    if let Some(danger) = company.map(|c| c.danger_at(place)).filter(Exposure::must_leave) {
        return Err(NoWay::too_close(&danger).into());
    }
    Box::pin(keep_off_raiders(client, &snap, place, ctx)).await
}

/// Refuses a place where the raiders around the ship of `snap` could kill it or bring Corruption to its pilot's shell. A
/// step that looks out for others has judged them itself, as a drill does for its places.
async fn keep_off_raiders(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    place: Vec3,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    if ctx.lookout.is_some() || snap.npcs.is_empty() {
        return Ok(());
    }
    let here = snap.position.context("ship position unavailable")?;
    let raid = raid_at(client, snap, here, place, ctx).await;
    if raid.is_to_be_avoided() { Err(too_close(&raid, place, ctx)) } else { Ok(()) }
}

fn too_close(raid: &Raid, place: Vec3, ctx: &ExecContext<'_>) -> anyhow::Error {
    let why = raid.reason();
    ctx.options.log_decision("place_refused", json!({"place": place, "reason": why}));
    NoWay(format!("raiders are too close to it: {why}")).into()
}

/// The ship and the raiders around it by its last look, or by a new one when that is due. One look does for all places
/// that a step judges until then, such as those of wrecks that it leaves. `None` without raiders.
async fn see_raiders_around(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
) -> Result<Option<SafetySnapshot>> {
    if let Some(last) = ctx.seen.clone().filter(|_| !ctx.look_due().is_zero()) {
        return Ok(Some(last).filter(|last| !last.npcs.is_empty()));
    }
    if npcs_in(&list_ships(client).await.unwrap_or_default()).next().is_none() {
        return Ok(None);
    }
    Ok(Some(ctx.read(client).await?))
}

/// Refuses work that the ship could do from where it is when a raider's hit there would bring Corruption. Whether raiders
/// could kill it there, each look at the ship tells.
pub async fn check_here(client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<()> {
    let Some(snap) = see_raiders_around(client, ctx).await? else { return Ok(()) };
    let here = snap.position.context("ship position unavailable")?;
    match snap.raid.filter(Raid::brings_corruption) {
        Some(raid) => Err(too_close(&raid, here, ctx)),
        None => Ok(()),
    }
}

/// [Keeps off raiders](keep_off_raiders) before a flight straight to a point, or to the near side of an object.
pub async fn check_place(
    client: &mut impl GhostClient,
    to: Destination<'_>,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let Some(snap) = see_raiders_around(client, ctx).await? else { return Ok(()) };
    let place = match to {
        Destination::Point(point) => point,
        Destination::Object(ball_id) => {
            let way = client.call("get_direction", json!({"ball_id": ball_id})).await?;
            let here = snap.position.context("ship position unavailable")?;
            near_side(&reach_told(&way, here).context("get_direction does not tell the way")?, here)
        }
    };
    keep_off_raiders(client, &snap, place, ctx).await
}

/// Refuses a place for a longer stay. Unlike [`check_place`], which asks whether the ship could still get away from there,
/// this keeps it off any raider with a gun within `clear_m` of the place, and off those who are likelier to destroy it
/// there than it accepts if it first goes on with its work.
pub async fn check_work_place(
    client: &mut impl GhostClient,
    place: Vec3,
    clear_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let Some(snap) = see_raiders_around(client, ctx).await? else { return Ok(()) };
    let here = snap.position.context("ship position unavailable")?;
    let has_gun = |raider: &&NearbyShipSummary| !crate::raid::is_peaceful(raider) && crate::raid::is_armed(raider);
    let mut raiders: Vec<_> = snap.npcs.iter().filter(has_gun).cloned().collect();
    place_ships(client, here, &mut raiders).await;
    for raider in &mut raiders {
        let least_m = (raider.distance_m - norm(sub(place, here))).abs();
        raider.distance_m = raider.position.map_or(least_m, |at| norm(sub(at, place)));
    }
    // It will only just have landed there.
    let since_landing_s = Some(0.0);
    let target =
        RaidTarget { leap_out_mps: None, corruption: None, since_landing_s, ..snap.as_target(&ctx.limits) };
    let nearest_m = raiders.iter().map(|raider| raider.distance_m).fold(f64::INFINITY, f64::min);
    let raid = Raid::new(raiders.into_iter(), target);
    let dies = raid.death_chance_if_it_stays(&target, ctx.limits.raider_outlook_s);
    if nearest_m > clear_m && dies <= raid.max_death_chance && !raid.is_to_be_avoided() {
        return Ok(());
    }
    let why = format!(
        "raiders are still there, the nearest {:.0} km from it: {:.0}% estimated chance of dying if it works there",
        nearest_m / 1_000.0,
        100.0 * dies,
    );
    ctx.options.log_decision("place_refused", json!({"place": place, "reason": why}));
    Err(NoWay(why).into())
}

/// Goes to `wanted` beside an object, or to the safest place within `reach_m` of it when players make that
/// one dangerous. False when the ship can go to `wanted` as it does without any players around, and an error
/// of [`NoWay`] when there is no such place, or [raiders](keep_off_raiders) are too close to the object.
pub async fn go_beside(
    client: &mut impl GhostClient,
    ball_id: &str,
    wanted: impl FnOnce(&Sphere, Vec3) -> Vec3,
    reach_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<bool> {
    let snap = ctx.look(client, "choosing a place beside an object").await?;
    let company = see_company(client, &snap, &ctx.limits).await;
    if company.is_none() && snap.npcs.is_empty() {
        return Ok(false);
    }
    let way = client.call("get_direction", json!({"ball_id": ball_id})).await?;
    let here = snap.position.context("ship position unavailable")?;
    // Gaps beside the object are from hull to hull.
    let body = reach_told(&way, here).context("get_direction does not tell the way")?;
    keep_off_raiders(client, &snap, near_side(&body, here), ctx).await?;
    let Some(company) = company else {
        return Ok(false);
    };
    let wanted = wanted(&body, here);
    // The flight may end twice its gap from the place.
    let place = company.place_beside(&body, wanted, reach_m - 2.0 * POINT_GAP_M);
    if let Some(ref sink) = ctx.options.log {
        let danger = place.as_ref().map_or_else(Clone::clone, |place| company.danger_at(*place));
        let (chosen, chance) = (place.as_ref().ok(), danger.death_chance);
        let record = json!({"ball_id": ball_id, "wanted": wanted, "place": chosen, "death_chance": chance});
        sink.write("decision", "place_beside", record);
    }
    let place = place.map_err(|danger| NoWay::too_close(&danger))?;
    if place != wanted {
        travel(client, &spot(place), POINT_GAP_M, None, Some(&body), ctx).await?;
    }
    Ok(place != wanted)
}

/// Brings a ship that is far from an object, by Leap when it can, to where a guided flight can take over.
pub async fn travel_near(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let way = client.call("get_direction", json!({"ball_id": ball_id})).await.unwrap_or_default();
    let left_m = way["distance"].as_f64().unwrap_or(0.0) - gap_m;
    // A Leap ends this far before `front`, so from nearer there is nothing to choose.
    let stop_m = LeapLeg::stops_short_m(POINT_GAP_M);
    if left_m > stop_m {
        let is_far = left_m >= gmind_spec::solids::REACH_M;
        if !is_far && !has_online_leap(client, ctx.seen.as_ref()).await {
            return Ok(());
        }
        let ship = client.call("get_ship_state", json!({})).await?;
        let here = parse_vec3(&ship["position"]).context("ship position unavailable")?;
        let line = parse_vec3(&way["direction"]).context("get_direction missing direction")?;
        let front = add(here, scale(line, left_m));
        let stretch = Stretch::ends_short(left_m, POINT_GAP_M, stop_m);
        if is_far || leaps_there(client, stretch, front, ctx).await? {
            travel_point_multihop(client, front, POINT_GAP_M, ctx).await?;
        }
    }
    Ok(())
}

/// Brings a ship into drill standoff (`standoff_m`) of a listed target ship using timed Leaps
/// where they pay, and returns immediately without a sublight crawl toward a stale
/// point coordinate.
pub async fn travel_near_for_drill(
    client: &mut impl GhostClient,
    ball_id: &str,
    standoff_m: f64,
    in_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let way = client.call("get_direction", json!({"ball_id": ball_id})).await.unwrap_or_default();
    let dist_m = way["distance"].as_f64().unwrap_or(0.0);
    let need_m = dist_m - in_m;
    let left_m = dist_m - standoff_m;
    if need_m > 0.0 && left_m > 0.0 && has_online_leap(client, ctx.seen.as_ref()).await {
        let ship = client.call("get_ship_state", json!({})).await?;
        let here = parse_vec3(&ship["position"]).context("ship position unavailable")?;
        let line = parse_vec3(&way["direction"]).context("get_direction missing direction")?;
        let front = add(here, scale(line, left_m));
        let band_m = (in_m - standoff_m).clamp(1_000.0, 2_500.0);
        let style = TravelStyle {
            leap_into: true,
            leap_only: true,
            plan_shaded: false,
            require_leap: false,
        };
        travel_styled(client, &spot(front), band_m, None, None, style, ctx).await?;
    }
    Ok(())
}

/// Fast multi-hop point travel (such as attack transit in `go_home`): uses `LeapLeg::into`
/// with a reach sphere of `gap_m` (no 2 km stop-short crawl).
pub async fn travel_point_fast(
    client: &mut impl GhostClient,
    destination: Vec3,
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let style = TravelStyle {
        leap_into: true,
        leap_only: false,
        plan_shaded: false,
        require_leap: false,
    };
    travel_styled(client, &spot(destination), gap_m, None, None, style, ctx).await
}

/// Flies to a place in the shade of an object, past the object when that is in the way.
pub async fn fly_into_shade(
    client: &mut impl GhostClient,
    mut place: ShadeGeometry,
    clearance_m: f64,
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let body = Sphere { center: place.target_centre, radius: place.target_radius_m };
    let far_m = place.distance_from_ship_m;
    let stretch = Stretch::ends_short(far_m, gap_m, LeapLeg::stops_short_m(gap_m));
    if far_m > TRAVEL_MAX_M {
        let mut here = ctx.read(client).await?.position.unwrap_or_default();
        loop {
            let (leg, is_final) = leg_toward(here, place.shade_point);
            if is_final {
                break;
            }
            let detail = travel(client, &spot(leg), gap_m, None, None, ctx).await?;
            if detail["stopped_short"].as_bool() == Some(true) {
                break;
            }
            let next = ctx.read(client).await?.position.unwrap_or(leg);
            if norm(sub(place.shade_point, next)) >= norm(sub(place.shade_point, here)) {
                break;
            }
            here = next;
        }
    }
    let mut arrived = None;
    if far_m >= gmind_spec::solids::REACH_M
        || stretch.leap_m > 0.0 && leaps_there(client, stretch, place.shade_point, ctx).await?
    {
        ctx.darken_early_beams(client).await;
        travel(client, &spot(place.shade_point), gap_m, None, Some(&body), ctx).await?;
        // What was read in flight is off by how far the ship had flown meanwhile.
        place = compute_anti_sun_shade_point(client, &place.target_ball_id, clearance_m).await?;
        // Skip the follow-up `fly_point_direct` order when already at the recomputed shade point
        // with beams lit (`fly_point_guarded_inner` calls `darken_early_beams` before ordering a
        // flight), or when `travel` already stopped within `stop_in_mild_sun_m` in mild sunlight.
        if let Ok(snap) = ctx.read(client).await
            && let Some(here) = snap.position
        {
            let dist_m = norm(sub(place.shade_point, here));
            if ctx.stops_in_mild_sun(&snap, dist_m)
                || (ctx.has_early_beams_lit()
                    && snap.is_shaded(ctx.options.limits.sunlit_k)
                    && dist_m <= gap_m + 50.0)
            {
                arrived = Some(snap);
            }
        }
    }
    let mut flown = match arrived {
        Some(snap) => json!({
            "point": place.shade_point,
            "external_k": snap.external_k,
            "shaded": snap.is_shaded(ctx.options.limits.sunlit_k),
        }),
        None => fly_point_direct(client, place.shade_point, gap_m, ctx).await?,
    };
    flown["shade_point"] = json!(place.shade_point);
    Ok(flown)
}

/// Leap + sublight travel to `destination` within `gap_m`:
/// - On long sunlit flights that would reach the thermal warning ceiling (`overheat_at - margin`,
///   typically `450 K`) in one leg, plans shade-to-shade cooling hops across live visible occluders
///   plus Atlas remembered shades (`plan_shaded_transit`), stopping to cool at each intermediate
///   shade before continuing; refuses before departing when no safe shade chain exists.
/// - Where a Leap costs the ship less than its engines ([`choose_way`]), flies one Leap leg that ends a few km short
///   (`LeapLeg`) as soon as the capacitor covers it.
/// - Re-reads the remaining distance after each leg and finishes the final approach sublight.
/// - Stops where the game lists a ship that it did not when the step set out, if the step asks for that with
///   `ExecContext::lookout`, and says so with `stopped_short`.
/// - Refuses a destination beyond `TRAVEL_MAX_M` before moving, and fails when a leg is blocked or the
///   last one ends short.
pub async fn travel_point_multihop(
    client: &mut impl GhostClient,
    destination: Vec3,
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let style = TravelStyle {
        plan_shaded: true,
        ..TravelStyle::default()
    };
    travel_styled(client, &spot(destination), gap_m, None, None, style, ctx).await
}

/// Waits at an intermediate shade cooling stop until internal temperature, heat grace, and
/// capacitor reach the optimal partial-dwell targets computed by `route_opt::plan_flight`.
pub async fn cool_at_transit_stop(
    client: &mut impl GhostClient,
    stop_point: Vec3,
    cool_target_k: f64,
    target_grace: Option<f64>,
    next_cap_mj: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let options = ctx.options;
    let sunlit_k = ctx.limits.sunlit_k;
    let poll = options.poll_interval.max(Duration::from_millis(200));
    let max_polls = 240usize;
    let _planned_wait = ctx.options.log.as_ref().map(|log| {
        log.planned_wait_with(
            "thermal_recovery",
            "internal_temp_cooled",
            Some((poll * max_polls as u32).as_millis() as u64),
        )
    });
    let mut settled_in_sun = 0usize;
    let mut cool_sample: Option<(f64, tokio::time::Instant)> = None;
    for _ in 0..max_polls {
        if let Some((is_stop, reason)) = pending_signal(options, &ctx.limits) {
            if is_stop {
                bail!("shaded transit cooling stopped cleanly: {reason}");
            }
            return Err(
                break_off(client, "aborted during shaded transit cooling", &[reason]).await,
            );
        }
        let snap = ctx.read(client).await?;
        options.settle_awaiting_cast_shell(
            snap.shell_points,
            snap.shell_points_cap,
            snap.heat_triggered,
            is_snap_shaded_or_cool(&snap, sunlit_k),
        );
        verify_snapshot(
            client,
            &snap,
            ctx.baseline_hull_damage,
            &ctx.limits,
            options,
            "aborted during shaded transit cooling",
        )
        .await?;
        if !snap.is_shaded(sunlit_k) {
            cool_sample = None;
            if snap.speed < 1.0 {
                settled_in_sun += 1;
                if settled_in_sun >= 2 {
                    let why = format!("it was {:.0} K at cooling stop", snap.external_k);
                    options.no_shade.add(
                        client,
                        options.active_goal_id.as_deref(),
                        &snap,
                        stop_point,
                        &why,
                    );
                    return Err(NoWay(format!("cooling stop stood in sunlight: {why}")).into());
                }
            }
        } else {
            settled_in_sun = 0;
            // Respect binary-star shade ambient floor (`external_k + 25 K`) so cooling never waits
            // indefinitely below what the shadow can actually reach.
            let cool_floor_k = (snap.external_k + 25.0).max(cool_target_k);
            let grace_ready = !snap.heat_triggered
                && target_grace.is_none_or(|g| snap.heat_grace <= g + 0.02);
            let cap_goal_mj = next_cap_mj.min(snap.capacitor_capacity * 0.95);
            let cap_ready = cap_goal_mj <= 0.0 || snap.capacitor >= cap_goal_mj;
            if snap.internal_k <= cool_floor_k && grace_ready && cap_ready {
                return Ok(());
            }
            // Stop waiting if a warm hull's shade equilibrium plateaus above `cool_floor_k`
            // (< 0.5 K/s drop over 5 s once safely below overheat_at_k - 100 K).
            if grace_ready
                && cap_ready
                && snap.internal_k <= (snap.overheat_at_k - 100.0).max(cool_floor_k)
            {
                let now = tokio::time::Instant::now();
                match cool_sample {
                    None => cool_sample = Some((snap.internal_k, now)),
                    Some((prev_k, prev_at)) => {
                        let dt = now.saturating_duration_since(prev_at);
                        if dt >= Duration::from_secs(5) {
                            let drop_per_s = (prev_k - snap.internal_k) / dt.as_secs_f64();
                            if drop_per_s < 0.5 {
                                return Ok(());
                            }
                            cool_sample = Some((snap.internal_k, now));
                        }
                    }
                }
            } else {
                cool_sample = None;
            }
        }
        let _ = client.wait_event(&["came_to_rest"], poll).await;
    }
    Ok(())
}

/// How often the ship flies aside when something is in the line of its cast, each time as far as the game looks.
/// Two flights of 50 km clear a ball 36 km wide, the size of a Stargate, wherever the ship is beside it, and after
/// a jump one nearly always does.
pub const FLIGHTS_ASIDE: usize = 2;
/// How near it comes to the place it flies to. There it still coasts at some 2 km/s, but it is out of the way, and it
/// can turn for its cast meanwhile.
pub const ASIDE_GAP_M: f64 = 10_000.0;

/// Flies as far as the game looks, out of the `line` of a cast. Takes the free way that is most square to that line,
/// to all that stands around the ship, and to the way it came from the last of the places it `left`. Fails with
/// [`NoWay`] when there is none.
pub async fn fly_aside(
    client: &mut impl GhostClient,
    from: &SafetySnapshot,
    line: Option<Vec3>,
    left: &mut Vec<Vec3>,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let here = from.position.context("ship position unavailable")?;
    let came = left.last().and_then(|before| normalize(sub(here, *before)));
    left.push(here);
    let Around { free, blocked } = look_around(client, LONGEST_LOOK_M).await?;
    let shut = || blocked.iter().map(|(way, _)| *way).chain(line).chain(came);
    let along_one = |way: Vec3| shut().map(|other| dot(way, other).abs()).fold(0.0, f64::max);
    let place = end_of_best(from, here, free, LONGEST_LOOK_M, along_one, ctx.options)?;
    ctx.options.log_decision("cast_way_blocked", json!({"via": place, "by": "flight"}));
    leap_near(client, place, ctx).await
}

/// Flies `far_m` away from somebody in the direction `toward`, on the free way that leads away from them the most. So
/// two ships that both leave the other behind part. Fails with [`NoWay`] when no such way is free.
pub async fn fly_away(
    client: &mut impl GhostClient,
    from: &SafetySnapshot,
    toward: Vec3,
    far_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let here = from.position.context("ship position unavailable")?;
    // A Leap can end some km farther on.
    let mut free = look_around(client, 2.0 * far_m).await?.free;
    free.retain(|way| dot(*way, toward) < 0.0);
    let place = end_of_best(from, here, free, far_m, |way| dot(way, toward), ctx.options)?;
    leap_near(client, place, ctx).await
}

/// Where the one of these `free` ways from `here` leads after `far_m` that `costs` least.
fn end_of_best(
    from: &SafetySnapshot,
    here: Vec3,
    free: Vec<Vec3>,
    far_m: f64,
    costs: impl Fn(Vec3) -> f64,
    options: &RunOptions,
) -> Result<Vec3> {
    let places = free.into_iter().map(|way| (costs(way), add(here, scale(way, far_m))));
    let open = places.filter(|(_, place)| options.check_destination(from.solar_system_id, *place).is_ok());
    let best = open.min_by(|a, b| a.0.total_cmp(&b.0));
    Ok(best.ok_or_else(|| NoWay("no way around the ship is free".into()))?.1)
}

/// Flies to near `place`, to which the way is free.
async fn leap_near(client: &mut impl GhostClient, place: Vec3, ctx: &mut ExecContext<'_>) -> Result<()> {
    let (is_free, stops_in_reach, other_s) = (true, false, f64::INFINITY);
    let pass = Pass { ball_id: None, beside_m: 0.0, reach_m: ASIDE_GAP_M, is_free, stops_in_reach, other_s };
    travel(client, &spot(place), ASIDE_GAP_M, Some(pass), None, ctx).await?;
    Ok(())
}

/// Like [`travel_point_multihop`], but requires a Leap (used when a sunlit leg would overheat on
/// engines and must either Leap or fail `too_hot`).
pub async fn travel_point_hot_leap(
    client: &mut impl GhostClient,
    destination: Vec3,
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let style = TravelStyle {
        leap_into: true,
        plan_shaded: true,
        require_leap: true,
        ..TravelStyle::default()
    };
    travel_styled(client, &spot(destination), gap_m, None, None, style, ctx).await
}

#[derive(Clone, Copy, Default)]
struct TravelStyle {
    leap_into: bool,
    leap_only: bool,
    plan_shaded: bool,
    /// When true, the travel leaps at least once wherever the ship can, and fails when it cannot engage
    /// Leap instead of silently falling back to a slow sublight flight.
    require_leap: bool,
}

/// Goes to within `gap_m` of the surface of `to` as [`travel_point_multihop`] says, past the body that it is
/// `around`. With a `pass`, a Leap goes beside `to` where the way is known to be clear.
async fn travel(
    client: &mut impl GhostClient,
    to: &Sphere,
    gap_m: f64,
    pass: Option<Pass<'_>>,
    around: Option<&Sphere>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    travel_styled(client, to, gap_m, pass, around, TravelStyle::default(), ctx).await
}

/// Restores `RunOptions::planned_flight` when `travel_styled` exits (normal return, `?` error, or
/// dropped future), preserving any outer multi-hop plan across recursive cooling-leg calls.
struct PlannedFlightGuard {
    slot: std::sync::Arc<std::sync::Mutex<Option<ghost_world::PlannedFlightPath>>>,
    previous: Option<ghost_world::PlannedFlightPath>,
}

impl PlannedFlightGuard {
    fn new(slot: std::sync::Arc<std::sync::Mutex<Option<ghost_world::PlannedFlightPath>>>) -> Self {
        let previous = slot.lock().ok().and_then(|g| g.clone());
        Self { slot, previous }
    }
}

impl Drop for PlannedFlightGuard {
    fn drop(&mut self) {
        if let Ok(mut g) = self.slot.lock() {
            *g = self.previous.take();
        }
    }
}

/// Whether `snap` is currently in shade or cool space (below overheat threshold).
fn is_snap_shaded_or_cool(snap: &SafetySnapshot, sunlit_k: f64) -> bool {
    snap.is_shaded(sunlit_k) || (snap.overheat_at_k > 0.0 && snap.external_k < snap.overheat_at_k)
}

/// Reads `(shell_points, shell_points_cap)` with one lightweight `get_shell_status` call.
pub(crate) async fn read_shell_points_quick(client: &mut impl GhostClient) -> Option<(f64, f64)> {
    let reply = client.call("get_shell_status", json!({})).await.ok()?;
    let points = reply["shell_points"].as_f64()?;
    let cap = reply["shell_points_cap"].as_f64().unwrap_or(100.0).max(1.0);
    Some((points, cap))
}

async fn travel_styled(
    client: &mut impl GhostClient,
    to: &Sphere,
    gap_m: f64,
    pass: Option<Pass<'_>>,
    around: Option<&Sphere>,
    style: TravelStyle,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let planned_guard = PlannedFlightGuard::new(std::sync::Arc::clone(&ctx.options.planned_flight));
    let is_top_level = planned_guard.previous.is_none();
    let mut flight_shell_guard: Option<gmind_spec::run_options::FlightShellGuard> = None;
    let mut last_shell = (0.0_f64, 100.0_f64);
    let out = Box::pin(travel_styled_inner(
        client,
        to,
        gap_m,
        pass,
        around,
        style,
        is_top_level,
        &mut flight_shell_guard,
        &mut last_shell,
        ctx,
    ))
    .await;
    if let Some(guard) = flight_shell_guard.take() {
        let (shell_after, shell_cap) = if !ctx.options.is_flight_shell_managed_by_session()
            && out.is_err()
        {
            read_shell_points_quick(client).await.unwrap_or(last_shell)
        } else {
            last_shell
        };
        guard.finish(out.is_ok(), shell_after, shell_cap);
    }
    ctx.shaded_leap_plan = None;
    drop(planned_guard);
    out
}

#[allow(clippy::too_many_arguments)]
async fn travel_styled_inner(
    client: &mut impl GhostClient,
    to: &Sphere,
    gap_m: f64,
    pass: Option<Pass<'_>>,
    around: Option<&Sphere>,
    style: TravelStyle,
    is_top_level: bool,
    flight_shell_guard: &mut Option<gmind_spec::run_options::FlightShellGuard>,
    last_shell: &mut (f64, f64),
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let sunlit_k = ctx.limits.sunlit_k;
    let report = |snap: &SafetySnapshot, hops: usize, leaps_used: usize, left_m: f64| {
        json!({
            "hops": hops,
            "leaps_used": leaps_used,
            "remaining_m": left_m.round(),
            "external_k": snap.external_k,
            "shaded": snap.is_shaded(sunlit_k),
        })
    };
    let mut hops = 0usize;
    let mut leaps_used = 0usize;
    let max_hops = 8usize;
    // Legs on the engines that took the ship well on and only ran out of time. They do not count toward `max_hops`.
    let mut good_legs = 0usize;
    let mut was_on_engines = false;
    // A Leap into reach of the body that ran past its aim and out of reach may do so again, so the rest of the way takes no
    // such Leap. One that ended too early, or had to end elsewhere, has not been there yet. Where the last one began, and
    // its aim.
    let mut passed = false;
    let mut last_pass: Option<(Vec3, Vec3)> = None;
    let mut leg_from_m = 0.0;
    let mut leg_since = tokio::time::Instant::now();
    // What stood in the way of the last leg, and from when and how far the ship has been flying aside of such things.
    let mut met: Option<String> = None;
    let mut aside: Option<(tokio::time::Instant, f64)> = None;
    let mut backed_off_close: Option<Vec3> = None;
    let mut leap_permanently_refused = false;
    // Whether a Leap has found something close behind the destination, so that none can end at it.
    let mut has_rear_wall = false;
    let mut planned_shell_forecast: Option<(f64, f64, f64)> = None;

    loop {
        let mut snap = gmind_spec::run_options::on_heap(|| ctx.read(client)).await?;
        *last_shell = (snap.shell_points, snap.shell_points_cap.max(1.0));
        ctx.options.settle_awaiting_cast_shell(
            snap.shell_points,
            snap.shell_points_cap,
            snap.heat_triggered,
            is_snap_shaded_or_cool(&snap, sunlit_k),
        );
        if gmind_spec::run_options::on_heap(|| wrap_salve(client, &snap, &ctx.limits, ctx.options))
            .await
        {
            snap.heat_immune = true;
        }
        let here = snap.position.unwrap_or(to.center);
        let dist = norm(sub(to.center, here)) - to.radius;
        let defer_shell_limit_to_plan = hops == 0
            && style.plan_shaded
            && !snap.heat_immune
            && dist > gap_m + 50.0
            && ctx.options.overlay.max_shell_injuries.is_none()
            && snap.overheat_at_k > 0.0
            && ((!snap.is_shaded(sunlit_k) && snap.external_k + 20.0 >= snap.overheat_at_k)
                || ctx
                    .options
                    .known_sunlit_k(snap.solar_system_id, here)
                    .is_some_and(|k| k + 20.0 >= snap.overheat_at_k)
                || ctx
                    .options
                    .atlas
                    .as_ref()
                    .and_then(|at| at.system(snap.solar_system_id))
                    .is_some_and(|sys| sys.has_calibrated_sunlight()));
        let check_limits = if defer_shell_limit_to_plan {
            let mut l = ctx.limits.clone();
            l.max_shell_injuries = l
                .max_shell_injuries
                .max((snap.shell_points_cap - 1.0).max(0.0));
            std::borrow::Cow::Owned(l)
        } else {
            std::borrow::Cow::Borrowed(&ctx.limits)
        };
        gmind_spec::run_options::on_heap(|| {
            verify_snapshot(
                client,
                &snap,
                ctx.baseline_hull_damage,
                check_limits.as_ref(),
                ctx.options,
                "aborted during multi-hop travel",
            )
        })
        .await?;
        let stops_short = ctx.sees_others(&snap) || ctx.stops_in_mild_sun(&snap, dist);
        if dist <= gap_m + 50.0 || stops_short {
            ctx.shaded_leap_plan = None;
            let _ = client.call("stop", json!({})).await;
            if !stops_short
                && snap.speed >= 5.0
                && !snap.is_shaded(sunlit_k)
                && snap.overheat_at_k > 0.0
                && snap.internal_k >= snap.overheat_at_k
            {
                // Settle briefly after `stop` so a ship arriving from a Leap comes to rest
                // (< 5 m/s) before releasing `planned_flight` and handing off to the next step.
                // Exit immediately if the ship is not decelerating (e.g. a static test fixture).
                let settle_deadline = tokio::time::Instant::now() + Duration::from_secs(12);
                let mut prev_speed = snap.speed;
                while tokio::time::Instant::now() < settle_deadline {
                    if pending_signal(ctx.options, &ctx.limits).is_some() {
                        break;
                    }
                    let wait = ctx.options.poll_interval.min(Duration::from_secs(1));
                    let _ = client.wait_event(&["came_to_rest"], wait).await;
                    let Ok(next) = gmind_spec::run_options::on_heap(|| ctx.read(client)).await else { break };
                    let decel = prev_speed - next.speed;
                    snap = next;
                    if snap.speed < 5.0 || decel < 0.5 {
                        break;
                    }
                    prev_speed = snap.speed;
                }
            }
            if let (true, Some(sink)) = (stops_short, &ctx.options.log) {
                sink.write("decision", "travel_stopped_short", json!({"left_m": dist.round(), "hops": hops}));
            }
            let mut done = report(&snap, hops, leaps_used, dist);
            done["stopped_short"] = json!(stops_short);
            return Ok(done);
        }
        ensure_within_travel(dist)?;
        let destination = near_side(to, here);
        ctx.options.check_destination(snap.solar_system_id, destination)?;
        if hops == 0 {
            keep_off_star(client, &snap, destination, ctx).await?;
        }
        let company = ctx.company_for(client, &mut snap, destination).await;
        let danger_at = |place: Vec3| company.as_ref().map(|c| c.danger_at(place)).filter(Exposure::must_leave);
        if let Some(danger) = danger_at(destination) {
            return Err(NoWay::too_close(&danger).into());
        }
        // (a round looks after the wrecks that it passes itself, and at a gate the ship is gone in a moment)
        if pass.is_none() {
            Box::pin(keep_off_raiders(client, &snap, destination, ctx)).await?;
        }
        if hops == 0 {
            wait_for_flight_unsuppressed(client, ctx.options).await;
        } else {
            let end = flight_end(client).await;
            // A flight that is still under way after twice the time its way takes finds no way there.
            let wanders = end.is_none() && {
                let ship = client.call("get_ship_state", json!({})).await.unwrap_or_default();
                let flown_m = ship["max_speed"].as_f64().unwrap_or(0.0) * leg_since.elapsed().as_secs_f64();
                flown_m > 2.0 * leg_from_m
            };
            // The rest of the way at the pace so far. When a sidestep makes no net progress toward the target
            // (`from_m <= dist`), `rest_s` is infinite so the ship turns away immediately if the line is still shut.
            let rest_s = aside.map_or(0.0, |(since, from_m)| {
                since.elapsed().as_secs_f64() * dist / (from_m - dist).max(0.0)
            });
            let takes_too_long = match pass {
                Some(Pass { ball_id: Some(body), other_s, .. }) if rest_s > other_s => {
                    let just_looted = ctx.looted_last.as_ref().map(|(id, _)| id.as_str());
                    !shut_off(client, vec![body.to_owned()], just_looted).await.is_empty()
                }
                _ => false,
            };
            // How the guided flight ended does not tell why a Leap had to end elsewhere.
            let bounced_off = met.is_some();
            let end = met.take().map(|what| format!("{what} is in the way")).or(end);
            let end = end.unwrap_or_else(|| "still under way".into());
            // In overheating sunlight, if an obstacle bounce moved the ship further away from the
            // destination (or stalled progress over multiple bounces), break out immediately so the
            // ship does not burn 8 hops around a Creche wall in 666 K sun.
            let sunlit_bounce_regress = bounced_off
                && !snap.is_shaded(sunlit_k)
                && snap.overheat_at_k > 0.0
                && snap.external_k >= snap.overheat_at_k
                && ((hops >= 2 && dist > leg_from_m + 500.0)
                    || (hops >= 3 && dist > leg_from_m * 0.85));
            // (at half its top speed or better)
            let could_fly_m = snap.max_speed.unwrap_or(0.0) * leg_since.elapsed().as_secs_f64();
            good_legs += usize::from(was_on_engines && leg_from_m - dist > (could_fly_m / 2.0).max(1.0));
            if hops >= max_hops + good_legs
                || wanders
                || takes_too_long
                || sunlit_bounce_regress
                || end.starts_with("blocked")
            {
                let _ = client.call("stop", json!({})).await;
                let why = format!("travel ended {:.1} km short after {hops} legs: {end}", dist / 1_000.0);
                return Err(NoWay(why).into());
            }
            if is_held_throttle_end(&end) && dist >= leg_from_m - 10.0 {
                clear_held_throttle(client, ctx.options).await;
            }
        }
        hops += 1;
        (leg_from_m, leg_since) = (dist, tokio::time::Instant::now());

        // Consult optional external local collision/octree detour hook (strictly timed).
        let nearby_balls = if ctx.options.detour_hook.is_some() {
            crate::exec::route::collect_nearby_floating_balls(
                client,
                here,
                destination,
                snap.ship_ball_id.as_deref(),
                None,
                None,
            )
            .await
        } else {
            Vec::new()
        };
        let detour_hook = ctx.options.detour_hook.as_ref();
        let solar_system_id = snap.solar_system_id;
        // The balls do not hold our own hull, so the hook has to know how large that is.
        let ship_radius_m = snap.ship_radius_m.unwrap_or(0.0).max(30.0);
        let ask_hook = |to: Vec3| {
            let balls = nearby_balls.clone();
            async move {
                let hook = detour_hook?;
                let way = DetourQuery {
                    solar_system_id,
                    from: here,
                    to,
                    ship_radius_m,
                    surroundings: None,
                    saved_site: false,
                    balls,
                };
                hook.query(&way).await.ok()
            }
        };
        passed |= last_pass.take().is_some_and(|(from, aim)| dot(sub(here, aim), sub(aim, from)) > 0.0);
        let (figures, options) = (leap_figures(client, &snap).await, ctx.options);
        let leaps_to = |way: &Beside| {
            choose_way_now(&figures, &snap, way.stretch(here, dist - gap_m), destination, options).leaps
        };
        let may_rest_at = |way: &Beside| {
            options.check_destination(snap.solar_system_id, way.aim).is_ok() && danger_at(way.aim).is_none()
        };
        let shuts = |reply: &DetourReply| !matches!(reply, DetourReply::Clear | DetourReply::UnknownSite);
        // Whether the way beside the body is shut, once that has been asked.
        let mut is_shut = None;
        let beside = pass.filter(|_| !passed).and_then(|pass| aim_beside(here, to, pass)).filter(leaps_to);
        let mut beside = match beside {
            Some(cand) if may_rest_at(&cand) => {
                let reply = ask_hook(cand.aim).await;
                is_shut = Some(reply.as_ref().is_some_and(shuts));
                let clear = reply.map_or(pass.is_some_and(|pass| pass.is_free), |reply| reply == DetourReply::Clear);
                clear.then_some(cand)
            }
            Some(_) => {
                is_shut = Some(true);
                None
            }
            None => None,
        };
        // A guided flight goes around what is in the way. A Leap has to be aimed past it.
        let mut leg_target = destination;
        let mut aim = around.map_or(Some(destination), |body| aim_past(here, destination, body));
        if let Some(Beside { aim: clear, .. }) = beside {
            aim = Some(clear);
        } else if let Some(reply) = ask_hook(aim.unwrap_or(destination)).await {
            match reply {
                DetourReply::Clear | DetourReply::UnknownSite => {}
                DetourReply::Shut { reason } => {
                    let _ = client.call("stop", json!({})).await;
                    let why = match reason.as_deref().filter(|r| !r.is_empty()) {
                        Some(r) => format!("detour hook reported destination corridor shut: {r}"),
                        None => "detour hook reported destination corridor shut".into(),
                    };
                    return Err(NoWay(why).into());
                }
                DetourReply::LeapVia { point } => {
                    leg_target = point;
                    aim = Some(point);
                }
                DetourReply::RockPath { waypoints, turn_radii_m } if !waypoints.is_empty() => {
                    if gmind_spec::run_options::on_heap(|| {
                        fly_rock_waypoints(client, &waypoints, turn_radii_m.as_deref(), gap_m, ctx)
                    })
                    .await?
                        == RockFlyOutcome::Done
                    {
                        continue;
                    }
                }
                DetourReply::RockPath { .. } => {}
            }
        }
        // Without word of the way beside the body, the Leap ends on it as soon as it is in reach, when nothing has led it
        // elsewhere.
        if beside.is_none() && is_shut != Some(true) && around.is_none() && aim == Some(destination) {
            let before = pass
                .filter(|pass| pass.stops_in_reach && !passed)
                .and_then(|pass| aim_before(here, to, pass))
                .filter(|way| leaps_to(way) && may_rest_at(way));
            if let Some(before) = before
                && (is_shut.is_some() || !ask_hook(before.aim).await.as_ref().is_some_and(shuts))
            {
                aim = Some(before.aim);
                beside = Some(before);
            }
        }
        let leap_m = aim.map_or(0.0, |aim| norm(sub(aim, here)));

        let sunlit_ext_k = if !snap.is_shaded(sunlit_k) {
            Some(snap.external_k)
        } else {
            crate::exec::route::estimate_sunlit_external_k(&snap, destination, ctx.options)
        };
        let dangerous_sun_now = snap.overheat_at_k > 0.0
            && sunlit_ext_k.is_some_and(|k| k >= snap.overheat_at_k);
        let sublight_would_overheat = dangerous_sun_now && {
            let cruise = snap
                .max_speed
                .filter(|&v| v > 1.0 && v <= 500.0)
                .unwrap_or(60.0)
                .max(25.0);
            let ext_k = sunlit_ext_k.unwrap_or(snap.external_k);
            let tm = snap.thermal_model_for(ext_k);
            ghost_world::thermal::predict_temp_after(
                snap.internal_k,
                ext_k + tm.flight_offset_k,
                dist / cruise,
                tm.tau_heat_s,
            ) >= snap.overheat_at_k
        };
        // In dangerous sunlight, a Leap to a point in the open ends at it, and not some km short of it.
        let is_open_point = to.radius == 0.0 && pass.is_none() && around.is_none();
        let leaps_into = style.leap_into || (dangerous_sun_now && is_open_point);
        // A ship that still coasts from the last Leap has that much less left to fly.
        let line = aim.and_then(|aim| normalize(sub(aim, here)));
        let closing_mps = line.map_or(0.0, |line| dot(snap.velocity, line).max(0.0));
        let left_m = (leap_m - closing_mps * figures.tau_s()).max(0.0);
        let stretch = match beside {
            Some(ref beside) => beside.stretch(here, dist - gap_m),
            None if leaps_into && !has_rear_wall => Stretch::to_point(left_m, gap_m),
            // (such a Leap is let go early on purpose, so that a late release does not take the ship too far)
            None => {
                let early_m = RELEASE_SPARE_S * figures.leap_speed_mps;
                Stretch::ends_short(left_m, gap_m, LeapLeg::stops_short_m(gap_m) + early_m)
            }
        };
        let stretch = Stretch { engines_m: (dist - gap_m).max(0.0), ..stretch };
        let choice = choose_way_now(&figures, &snap, stretch, destination, ctx.options);
        log_choice(ctx.options, dist, &choice);
        let mut leaps = choice.leaps || (style.require_leap && leaps_used == 0 && choice.can_leap());

        // For final sublight approaches to a point beside a structure in
        // dangerous sunlight when a detour hook is configured, plan around the walls via
        // `fly_planned` instead of letting the game's `fly_to(go_around: true)` detour away into
        // overheating sun.
        if dangerous_sun_now
            && to.radius == 0.0
            && !style.leap_only
            && !leaps
            && ctx.options.detour_hook.is_some()
            && crate::exec::route::walls_within(client, dist.max(1_000.0)).await
        {
            match gmind_spec::run_options::on_heap(|| {
                crate::exec::route::fly_planned(client, destination, gap_m, ctx)
            })
            .await?
            {
                crate::exec::route::Flight::Flown(flown) => {
                    if is_top_level && flight_shell_guard.is_none() {
                        *flight_shell_guard = Some(ctx.options.arm_flight_shell(
                            "travel",
                            snap.shell_points,
                            snap.shell_points_cap,
                            0.0,
                            is_snap_shaded_or_cool(&snap, sunlit_k),
                            snap.heat_triggered,
                        ));
                        ctx.options.mark_flight_shell_departed();
                        if let Some(after) = read_shell_points_quick(client).await {
                            *last_shell = after;
                        }
                    }
                    let mut done = report(&snap, hops, leaps_used, 0.0);
                    done["planned_approach"] = flown;
                    return Ok(done);
                }
                crate::exec::route::Flight::NoWay(why) => return Err(NoWay(why).into()),
                crate::exec::route::Flight::Unplanned => {}
            }
        }

        // A Leap that pays goes as soon as the capacitor covers the distance. A flight on the engines that overheats the ship
        // may need stops to cool, which the same plan finds.
        let mut leap_id: Option<Value> = None;
        let mut leap_speed_mps: Option<f64> = None;
        let mut recharging_for: Option<(f64, f64)> = None;
        let mut can_brake = false;
        let mut live_shade_points: Vec<Vec3> = Vec::new();
        let mut release_delay_s = RELEASE_DELAY_S;
        if leaps || (hops == 1 && style.plan_shaded && is_open_point && sublight_would_overheat) {
            let holds = ctx.options.poll_interval;
            let (ws, chain_state) = match ctx.guarded.take().filter(|(since, _)| since.elapsed() < holds) {
                Some((_, found)) => *found,
                None => {
                    gmind_spec::run_options::on_heap(|| {
                        evaluate_guard_chain(client, &snap, ctx.baseline_hull_damage, None, ctx.options)
                    })
                    .await
                }
            };
            live_shade_points = crate::exec::shade::exact_shade_points(&ws);
            let (mut active_plan_safe, mut stays_ready) = (false, false);
            // Unified flight planner (`ghost_world::route_opt::plan_flight`): on hop 1 of a sunlit
            // transit, plan direct or multi-hop partial-dwell routes over coupled `(T, g, C, salves)`
            // using the Shell grace budget (`SAFE_PEAK_GRACE = 0.80`, ~72 s above 500 K, 0 injuries).
            if hops == 1 && style.plan_shaded && !snap.heat_immune {
                let atlas_has_sunlight = ctx
                    .options
                    .atlas
                    .as_ref()
                    .and_then(|at| at.system(snap.solar_system_id))
                    .is_some_and(|sys| sys.has_calibrated_sunlight());
                let known_sunlit = ctx.options.known_sunlit_k(snap.solar_system_id, here);
                if !snap.is_shaded(sunlit_k) || atlas_has_sunlight || known_sunlit.is_some() {
                    let sunlit_k_env = if !snap.is_shaded(sunlit_k) {
                        snap.external_k
                    } else if atlas_has_sunlight {
                        ws.sunlit_external_k
                    } else {
                        known_sunlit.unwrap_or(ws.sunlit_external_k)
                    };
                    let mut thermal = ws.thermal_model();
                    thermal.sunlit_external_k = sunlit_k_env;
                    if sunlit_k_env + thermal.flight_offset_k >= snap.overheat_at_k {
                        let candidates: Vec<Vec3> = live_shade_points
                            .iter()
                            .copied()
                            .filter(|&p| {
                                ctx.options.check_destination(snap.solar_system_id, p).is_ok()
                                    && danger_at(p).is_none()
                            })
                            .collect();
                        let goal_is_shade = crate::exec::route::is_known_atlas_shade(
                            ctx.options.atlas.as_ref(),
                            snap.solar_system_id,
                            destination,
                        ) || candidates
                            .iter()
                            .any(|&s| norm(sub(s, destination)) <= 700.0);
                        let start_in_shade = snap.is_shaded(sunlit_k);
                        let salves_aboard = if ws.thermal_salves > 0 {
                            ws.thermal_salves
                        } else {
                            crate::safety::count_salves_quick(client).await
                        };
                        let accepted_injuries = ctx.options.effective_max_shell_injuries();
                        let req = FlightPlanRequest {
                            start: here,
                            goal: destination,
                            goal_label: "destination",
                            goal_in_shade: goal_is_shade,
                            start_in_shade,
                            candidate_shades: &candidates,
                            shadows: None,
                            ship: &ws.ship_params,
                            thermal: &thermal,
                            initial_internal_k: snap.internal_k,
                            initial_grace: snap.heat_grace,
                            initial_heat_triggered: snap.heat_triggered,
                            initial_shell_points: snap.shell_points,
                            shell_points_cap: snap.shell_points_cap,
                            overheat_at_k: snap.overheat_at_k,
                            max_total_salves: salves_aboard,
                            max_peak_grace: ghost_world::thermal::SAFE_PEAK_GRACE,
                            max_shell_injuries: accepted_injuries,
                            desired_gap_m: gap_m,
                            allow_leap: !ws.indoors,
                            min_leap_m: ghost_world::safety_filter::BACKUP_LEAP_MIN_DISTANCE_M,
                            escape_cap_reserve_mj: Some(ws.ship_params.cap_max_mj * 0.08),
                        };
                        let mut plan = plan_flight(&req);
                        let direct_sublight_within_reach = plan.direct_safe
                            && plan.hops.first().is_some_and(|h| {
                                !h.uses_leap && h.distance_m <= gmind_spec::solids::REACH_M
                            });
                        if (!plan.direct_safe || direct_sublight_within_reach)
                            && let Some(scene) = gmind_spec::run_options::on_heap(|| {
                                shadows_around(client, snap.solar_system_id, start_in_shade, ctx.options)
                            })
                            .await
                        {
                            let run_m = (dist - gap_m.max(0.0)).max(0.0);
                            let stop_at = if gap_m > 0.0 && dist > 1e-6 {
                                add(here, scale(sub(destination, here), run_m / dist))
                            } else {
                                destination
                            };
                            if !plan.direct_safe
                                || !scene.is_way_open(
                                    here,
                                    stop_at,
                                    ghost_world::shadow::SHIP_REACH_M,
                                )
                            {
                                plan = plan_flight(&FlightPlanRequest {
                                    shadows: Some(&scene),
                                    ..req
                                });
                            }
                        }
                        ctx.options.log_decision(
                            "flight_plan",
                            json!({
                                "reachable": plan.reachable,
                                "direct_safe": plan.direct_safe,
                                "hops": plan.hops.len(),
                                "cooling_stops": plan.hops.iter().filter(|h| h.is_cooling_stop).count(),
                                "total_distance_m": plan.total_distance_m.round(),
                                "total_flight_s": plan.total_flight_s.round(),
                                "total_cooldown_s": plan.total_cooldown_s.round(),
                                "peak_internal_k": plan.peak_internal_k.round(),
                                "peak_grace": (plan.peak_grace * 100.0).round() / 100.0,
                                "initial_shell_points": (snap.shell_points * 10.0).round() / 10.0,
                                "expected_shell_injuries": (plan.expected_shell_injuries * 10.0).round() / 10.0,
                                "max_shell_injuries": ctx.options.max_shell_injuries,
                                "survives": plan.survives,
                                "salves_needed": plan.total_salves_needed,
                                "reason": plan.reason,
                            }),
                        );
                        if !plan.reachable {
                            return Err(NoWay(plan.reason).into());
                        }
                        if is_top_level && planned_shell_forecast.is_none() {
                            planned_shell_forecast = Some((
                                snap.shell_points,
                                snap.shell_points_cap.max(1.0),
                                plan.expected_shell_injuries,
                            ));
                        }
                        active_plan_safe = plan.survives
                            && plan.expected_shell_injuries <= accepted_injuries + 1e-4
                            && (accepted_injuries > 0.0
                                || (plan.expected_shell_injuries <= 0.01
                                    && plan.peak_grace
                                        <= ghost_world::thermal::SAFE_PEAK_GRACE + 1e-4));
                        let planned_path = {
                            let first_hop = plan.hops.first();
                            let first_expected = first_hop
                                .map_or(plan.expected_shell_injuries, |h| h.expected_shell_injuries);
                            let first_budget = if first_expected <= 0.01 {
                                0.0
                            } else {
                                first_expected.min(accepted_injuries)
                            };
                            ghost_world::PlannedFlightPath {
                                goal: first_hop.map_or(destination, |h| h.to),
                                goal_in_shade: first_hop
                                    .map_or(goal_is_shade, |h| h.is_cooling_stop || goal_is_shade),
                                remaining_s: first_hop.map_or(plan.total_flight_s, |h| h.flight_s),
                                peak_internal_k: first_hop.map_or(plan.peak_internal_k, |h| h.peak_internal_k),
                                peak_grace: first_hop.map_or(plan.peak_grace, |h| h.peak_grace),
                                expected_shell_injuries: first_expected,
                                survives: plan.survives,
                                leap_speed_mps: if !ws.indoors
                                    && ws.ship_params.has_online_leap
                                    && first_hop.is_none_or(|h| h.uses_leap)
                                {
                                    ws.ship_params.leap_speed_mps
                                } else {
                                    0.0
                                },
                                max_shell_injuries: first_budget,
                                initial_shell_points: snap.shell_points,
                                cap_recharge_mw: ws.cap_recharge_mw,
                            }
                        };
                        if let Ok(mut pf) = ctx.options.planned_flight.lock() {
                            *pf = Some(planned_path.clone());
                        }
                        if start_in_shade {
                            let cool_floor_k = (snap.external_k + 25.0)
                                .max(50.0)
                                .min((snap.overheat_at_k - 100.0).max(50.0));
                            let mut target_k = if plan.start_dwell_s > 0.5 {
                                Some(plan.start_dwell_target_temp_k.unwrap_or(cool_floor_k))
                            } else {
                                None
                            };
                            // `plan_flight` checks one-way arrival, whereas in-flight
                            // `PlannedFlightPath::live_remaining` checks the round-trip back to
                            // shade for sunlit destinations; cool in shade beforehand when a
                            // cooler start avoids an immediate mid-flight retreat abort.
                            if !planned_path.goal_in_shade
                                && !snap.heat_immune
                                && thermal.sunlit_external_k > sunlit_k
                            {
                                let cal = ghost_world::safety_filter::SafetyCalibration::default();
                                let mut probe_ws = ws.clone();
                                probe_ws.external_k = thermal.sunlit_external_k;
                                probe_ws.sunlit_external_k = thermal.sunlit_external_k;
                                probe_ws.heat_grace = 0.0;
                                probe_ws.heat_triggered = false;
                                probe_ws.cap_mj = probe_ws.cap_mj.max(plan.start_dwell_target_cap_mj);
                                let start_k = target_k.unwrap_or(snap.internal_k);
                                // Prefer cooling in shade beforehand when a cooler start avoids
                                // Shell injuries (or keeps the round-trip within budget).
                                let live_ok = |ws_base: &ghost_world::WorldState, k: f64| {
                                    let mut w = ws_base.clone();
                                    w.internal_k = k;
                                    let live = planned_path.live_remaining(&w, &cal);
                                    live.survives && live.new_shell_injuries <= 0.01
                                };
                                let budget_ok = |ws_base: &ghost_world::WorldState, k: f64| {
                                    let mut w = ws_base.clone();
                                    w.internal_k = k;
                                    let live = planned_path.live_remaining(&w, &cal);
                                    planned_path.within_budget(&w, &live)
                                };
                                if start_k > cool_floor_k + 1.0 {
                                    if !live_ok(&probe_ws, start_k) && live_ok(&probe_ws, cool_floor_k) {
                                        let (mut lo, mut hi) = (cool_floor_k, start_k);
                                        for _ in 0..12 {
                                            let mid = 0.5 * (lo + hi);
                                            if live_ok(&probe_ws, mid) {
                                                lo = mid;
                                            } else {
                                                hi = mid;
                                            }
                                        }
                                        target_k = Some((lo - 15.0).max(cool_floor_k));
                                    } else if !budget_ok(&probe_ws, start_k)
                                        && budget_ok(&probe_ws, cool_floor_k)
                                    {
                                        let (mut lo, mut hi) = (cool_floor_k, start_k);
                                        for _ in 0..12 {
                                            let mid = 0.5 * (lo + hi);
                                            if budget_ok(&probe_ws, mid) {
                                                lo = mid;
                                            } else {
                                                hi = mid;
                                            }
                                        }
                                        target_k = Some((lo - 15.0).max(cool_floor_k));
                                    }
                                }
                            }
                            if let Some(cool_k) = target_k {
                                gmind_spec::run_options::on_heap(|| {
                                    cool_at_transit_stop(
                                        client,
                                        here,
                                        cool_k,
                                        plan.start_dwell_target_grace.or(Some(0.0)),
                                        plan.start_dwell_target_cap_mj,
                                        ctx,
                                    )
                                })
                                .await?;
                                if let Ok(cooled) =
                                    gmind_spec::run_options::on_heap(|| ctx.read(client)).await
                                {
                                    let cap = cooled.shell_points_cap.max(1.0);
                                    snap.shell_points = cooled.shell_points;
                                    snap.shell_points_cap = cap;
                                    snap.heat_triggered = cooled.heat_triggered;
                                    *last_shell = (cooled.shell_points, cap);
                                    if let Some(f) = planned_shell_forecast.as_mut() {
                                        f.0 = cooled.shell_points;
                                        f.1 = cap;
                                    }
                                }
                            }
                        }
                        if plan.hops.len() > 1 {
                            if is_top_level && flight_shell_guard.is_none() {
                                let (before, cap, forecast) = planned_shell_forecast.unwrap_or((
                                    snap.shell_points,
                                    snap.shell_points_cap.max(1.0),
                                    plan.expected_shell_injuries,
                                ));
                                *flight_shell_guard = Some(ctx.options.arm_flight_shell(
                                    "travel",
                                    before,
                                    cap,
                                    forecast,
                                    is_snap_shaded_or_cool(&snap, sunlit_k),
                                    snap.heat_triggered,
                                ));
                            }
                            let stops = plan.hops.iter().filter(|l| l.is_cooling_stop).count();
                            let mut total_hops = 0usize;
                            let mut total_leaps = 0usize;
                            crate::exec::pace::wait_out(
                                client,
                                crate::exec::pace::up_to(
                                    Duration::from_secs(2),
                                    ctx.options.poll_interval,
                                ),
                            )
                            .await;
                            for (hop_idx, leg) in plan.hops.iter().enumerate() {
                                if let Ok(mut pf) = ctx.options.planned_flight.lock() {
                                    *pf = Some(ghost_world::PlannedFlightPath {
                                        goal: leg.to,
                                        goal_in_shade: leg.is_cooling_stop || goal_is_shade,
                                        remaining_s: leg.flight_s,
                                        peak_internal_k: leg.peak_internal_k,
                                        peak_grace: leg.peak_grace,
                                        expected_shell_injuries: leg.expected_shell_injuries,
                                        survives: plan.survives,
                                        leap_speed_mps: if leg.uses_leap && !ws.indoors {
                                            ws.ship_params.leap_speed_mps
                                        } else {
                                            0.0
                                        },
                                        max_shell_injuries: if leg.expected_shell_injuries <= 0.01 {
                                            0.0
                                        } else {
                                            leg.expected_shell_injuries.min(accepted_injuries)
                                        },
                                        initial_shell_points: snap.shell_points,
                                        cap_recharge_mw: ws.cap_recharge_mw,
                                    });
                                }
                                if leg.is_cooling_stop {
                                    let stop_spot = spot(leg.to);
                                    let leg_done = gmind_spec::run_options::on_heap(|| {
                                        travel(
                                            client,
                                            &stop_spot,
                                            SHADE_GAP_M,
                                            None,
                                            None,
                                            ctx,
                                        )
                                    })
                                    .await?;
                                    total_hops +=
                                        leg_done["hops"].as_u64().unwrap_or(0) as usize;
                                    total_leaps +=
                                        leg_done["leaps_used"].as_u64().unwrap_or(0) as usize;
                                    if leg.cooldown_s > 0.5 || leg.dwell_target_cap_mj > 0.0 {
                                        let target_k =
                                            leg.dwell_target_temp_k.unwrap_or(80.0);
                                        gmind_spec::run_options::on_heap(|| {
                                            cool_at_transit_stop(
                                                client,
                                                leg.to,
                                                target_k,
                                                leg.dwell_target_grace,
                                                leg.dwell_target_cap_mj,
                                                ctx,
                                            )
                                        })
                                        .await?;
                                    }
                                    if is_top_level
                                        && flight_shell_guard
                                            .as_ref()
                                            .is_some_and(|g| g.is_attached_to_cast())
                                        && let Ok(stop_snap) =
                                            gmind_spec::run_options::on_heap(|| ctx.read(client))
                                                .await
                                    {
                                        *last_shell = (
                                            stop_snap.shell_points,
                                            stop_snap.shell_points_cap.max(1.0),
                                        );
                                        ctx.options.settle_awaiting_cast_shell(
                                            stop_snap.shell_points,
                                            stop_snap.shell_points_cap,
                                            stop_snap.heat_triggered,
                                            is_snap_shaded_or_cool(&stop_snap, sunlit_k),
                                        );
                                        if !ctx.options.has_pending_flight_shell() {
                                            let rem_forecast: f64 = plan.hops[hop_idx + 1..]
                                                .iter()
                                                .map(|h| h.expected_shell_injuries)
                                                .sum();
                                            if let Some(mut old) = flight_shell_guard.take() {
                                                old.disarm();
                                            }
                                            *flight_shell_guard = Some(
                                                ctx.options.arm_flight_shell(
                                                    "travel",
                                                    stop_snap.shell_points,
                                                    stop_snap.shell_points_cap,
                                                    rem_forecast,
                                                    true,
                                                    stop_snap.heat_triggered,
                                                ),
                                            );
                                        }
                                    }
                                } else {
                                    let dest_spot = spot(destination);
                                    let mut done = gmind_spec::run_options::on_heap(|| {
                                        travel(
                                            client,
                                            &dest_spot,
                                            gap_m,
                                            None,
                                            None,
                                            ctx,
                                        )
                                    })
                                    .await?;
                                    if is_top_level && !ctx.options.is_flight_shell_managed_by_session()
                                        && let Some(after) = read_shell_points_quick(client).await
                                    {
                                        *last_shell = after;
                                    }
                                    total_hops += done["hops"].as_u64().unwrap_or(0) as usize;
                                    total_leaps +=
                                        done["leaps_used"].as_u64().unwrap_or(0) as usize;
                                    done["hops"] = json!(total_hops);
                                    done["leaps_used"] = json!(total_leaps);
                                    done["cooling_stops"] = json!(stops);
                                    return Ok(done);
                                }
                            }
                        }
                    }
                }
            }
            if leaps && let ChainState::Open { contact, plan, reason } = chain_state {
                let is_heat = matches!(
                    contact,
                    ghost_world::SafetyContact::Heat | ghost_world::SafetyContact::Cover
                );
                // Resting in full sun is no backup when sunlight heats the ship past staying put.
                let no_shade_backup = matches!(
                    plan,
                    None | Some(ghost_world::safety_filter::BackupPlan {
                        primitive: ghost_world::safety_filter::BackupPrimitive::Hold,
                        ..
                    })
                );
                let heating_in_sun = is_heat
                    && no_shade_backup
                    && !snap.is_shaded(ctx.limits.sunlit_k)
                    && snap.external_k > snap.internal_k
                    && (snap.is_sunlit_overheating(&ctx.limits)
                        || (snap.overheat_at_k > 0.0
                            && snap.internal_k >= snap.overheat_at_k - 20.0));
                if !((active_plan_safe || heating_in_sun) && is_heat) {
                    // So near, the engines take the ship there as well, and it stays ready to leave.
                    let is_near = dist < gmind_spec::solids::REACH_M;
                    if is_heat || !is_near || style.require_leap || style.leap_only {
                        return Err(break_off(client, "aborted before multi-hop Leap", &[reason]).await);
                    }
                    (leaps, stays_ready) = (false, true);
                }
            }
            let leap_mps = ws.ship_params.leap_speed_mps;
            let leap_refused = leap_permanently_refused
                || client
                    .kept()
                    .is_some_and(|k| k.is_leap_permanently_refused(snap.ship_ball_id.as_deref()));
            let mut why_not = if leap_refused {
                "Leap refused permanently under current fit; flying on engines"
            } else if stays_ready {
                "danger near; the ship stays ready to leave"
            } else if leaps {
                "no Leap online"
            } else {
                choice.reason
            };
            if leaps && ws.ship_params.has_online_leap && !leap_refused {
                let trimmed = trim_extra_online_leaps(client, snap.ship_ball_id.as_deref(), ctx.options).await;
                let leap_drain_mw = if trimmed.remaining > 0 {
                    ghost_world::leap::leaps_drain_mw(trimmed.remaining)
                } else {
                    ws.ship_params.leap_cap_drain_mw
                };
                release_delay_s = leap_release_delay_s(client, snap.ship_ball_id.as_deref());
                // (where the game is slow to let go, even the shortest Leap may run far past a near place)
                let reply_s = leap_reply_delay_s(client, snap.ship_ball_id.as_deref());
                let shortest_push_m = leap_shortest_push_m(leap_mps, release_delay_s.max(reply_s));
                let overshoots_target = if leaps_used > 0 {
                    shortest_push_m > stretch.leap_m + stretch.spare_m
                } else {
                    shortest_push_m > leap_m + gap_m.max(1_000.0)
                };
                if !style.require_leap && overshoots_target {
                    why_not = "shortest Leap push would overshoot target; flying on engines";
                } else if capacitor_missing_mj(&snap, leap_m, leap_mps, leap_drain_mw, ctx.options) <= 0.0 {
                    leap_id = match trimmed.leap_id {
                        Some(id) => Some(id),
                        None => resolve_usable_leap_id(client, snap.ship_ball_id.as_deref()).await,
                    };
                    leap_speed_mps = Some(leap_mps);
                    // The ship keeps the charge that an escape needs, even if it gets none on the way.
                    let left_mj = snap.capacitor - leap_drain_mw * leap_m / leap_mps - BRAKE_MJ;
                    can_brake = left_mj >= ESCAPE_LEAP_MIN_CAP_MJ;
                } else {
                    recharging_for = Some((leap_mps, leap_drain_mw));
                    why_not = "recharging the capacitor for a Leap";
                }
            }
            if leap_id.is_none() {
                log_sublight_leg(ctx.options, &snap, leg_target, why_not);
            }
        } else {
            if hops == 1
                && style.plan_shaded
                && !snap.heat_immune
                && snap.is_shaded(sunlit_k)
                && dangerous_sun_now
                && dist > gap_m
            {
                gmind_spec::run_options::on_heap(|| {
                    crate::exec::route::check_sunlit_flight_heat_over(
                        client,
                        here,
                        Some(destination),
                        (dist - gap_m).max(0.0),
                        "sunlit sublight travel",
                        false,
                        ctx,
                    )
                })
                .await?;
            }
            if aim.is_none() {
                log_sublight_leg(ctx.options, &snap, leg_target, "no room to Leap past what is in the way");
            }
        }

        if style.require_leap && leap_id.is_none() && (leaps || leaps_used == 0) {
            let _ = client.call("stop", json!({})).await;
            return Err(NoWay(format!(
                "leap_required: leg ({dist:.0} m) requires Leap, but Leap could not engage"
            ))
            .into());
        }
        if style.leap_only && leap_id.is_none() {
            let _ = client.call("stop", json!({})).await;
            let mut done = report(&snap, hops.saturating_sub(1), leaps_used, dist);
            done["stopped_short"] = json!(false);
            return Ok(done);
        }

        let use_leap = leap_id.is_some();
        if use_leap {
            leg_target = aim.unwrap_or(destination);
            match gmind_spec::run_options::on_heap(|| {
                clear_close_obstacle_before_leap(
                    client,
                    &snap,
                    here,
                    leg_target,
                    &mut backed_off_close,
                    ctx,
                )
            })
            .await?
            {
                CloseLeapClearance::Clear => {}
                CloseLeapClearance::BackedOff => {
                    hops = hops.saturating_sub(1);
                    continue;
                }
                CloseLeapClearance::Blocked(why) => {
                    let _ = client.call("stop", json!({})).await;
                    return Err(NoWay(why).into());
                }
            }
        }
        let flight = json!({
            "ball_id": 0,
            "x": leg_target[0],
            "y": leg_target[1],
            "z": leg_target[2],
            "distance": gap_m,
            "go_around": !use_leap,
        });
        ctx.darken_early_beams(client).await;
        let sent = tokio::time::Instant::now();
        if is_top_level && flight_shell_guard.is_none() {
            let (before, cap, forecast) = planned_shell_forecast.unwrap_or((
                snap.shell_points,
                snap.shell_points_cap.max(1.0),
                0.0,
            ));
            *flight_shell_guard = Some(ctx.options.arm_flight_shell(
                "travel",
                before,
                cap,
                forecast,
                is_snap_shaded_or_cool(&snap, sunlit_k),
                snap.heat_triggered,
            ));
        }
        order_flight(client, flight).await.context("fly_to multi-hop leg failed")?;
        ctx.options.mark_flight_shell_departed();
        if !use_leap {
            ctx.allow_early_beams();
        }

        let use_point_leap_into = !style.leap_into && leaps_into;
        last_pass = beside.as_ref().filter(|_| use_leap).map(|beside| (here, beside.aim));
        let mut leap = match (leap_id, beside) {
            (Some(id), Some(Beside { aim, reach, is_before: true, .. })) => Some(
                gmind_spec::run_options::on_heap(|| {
                    LeapLeg::into(client, id, aim, figures.leap_speed_mps, ctx.options)
                })
                .await
                .with_reach(reach),
            ),
            (Some(id), Some(Beside { aim, reach, .. })) => {
                let body = pass.and_then(|pass| pass.ball_id).filter(|_| can_brake).map(str::to_owned);
                Some(
                    gmind_spec::run_options::on_heap(|| {
                        LeapLeg::resting(client, id, aim, reach, body, ctx.options)
                    })
                    .await,
                )
            }
            (Some(id), None) if style.leap_into => {
                let mps = leap_speed_mps.unwrap_or(7_000.0);
                let reach = Sphere { center: leg_target, radius: gap_m.max(1_500.0) };
                let leg = gmind_spec::run_options::on_heap(|| {
                    LeapLeg::into(client, id, leg_target, mps, ctx.options)
                })
                .await
                .with_reach(reach);
                Some(if around.is_none() { leg.with_rear_wall_guard() } else { leg })
            }
            (Some(id), None) if use_point_leap_into => {
                let mps = leap_speed_mps.unwrap_or(7_000.0);
                let reach = Sphere { center: leg_target, radius: gap_m.max(500.0) };
                Some(
                    gmind_spec::run_options::on_heap(|| {
                        LeapLeg::into(client, id, leg_target, mps, ctx.options)
                    })
                    .await
                    .with_reach(reach)
                    .with_rear_wall_guard(),
                )
            }
            (Some(id), None) => {
                let mut leg = gmind_spec::run_options::on_heap(|| {
                    LeapLeg::toward(client, id, leg_target, gap_m, ctx.options)
                })
                .await;
                if release_delay_s > RELEASE_DELAY_S + 0.05
                    && let Some(real_mps) = client.kept().and_then(|k| {
                        k.leap
                            .as_ref()
                            .filter(|(ball, _)| snap.ship_ball_id.as_deref() == Some(ball.as_str()))
                            .map(|(_, mps)| *mps)
                    })
                {
                    leg = leg.with_leap_speed(real_mps);
                }
                Some(leg)
            }
            (None, _) => None,
        };
        if let Some(ref mut leap) = leap {
            leap.is_held = ctx.looted_last.is_some();
        }
        let tau_s = match leap {
            Some(ref leap) => leap.tau_s,
            None => coast_tau_s(client).await,
        };
        let initial_shade = snap.is_shaded(sunlit_k).then_some(here);
        let mut leg = TravelLeg {
            leap,
            target: leg_target,
            to: to.clone(),
            gap_m,
            leap_only: style.leap_only,
            require_leap: style.require_leap,
            recharging_for,
            tau_s,
            last_shade_pos: initial_shade,
            live_shades: live_shade_points,
            min_left_m: norm(sub(leg_target, here)),
            permanent_leap_refusal: false,
        };
        // Look-back 699 & 845: pass planned arrival to ExecContext::read both when Leaping to a
        // verified atlas shade AND when Leaping with a known departure/atlas shade in reach
        // (holding the heat forecast while on schedule and left_s > shade_s + 60 s). Keep the
        // plan across obstacle sidesteps (`met.is_some()`) within its original deadline; clear
        // immediately on failure or refused Leap.
        let target_is_verified_shade = crate::exec::route::is_known_atlas_shade(
            ctx.options.atlas.as_ref(),
            snap.solar_system_id,
            leg_target,
        );
        let fallback_shade = initial_shade.or_else(|| {
            nearest_known_shade_point(&snap, None, ctx.options.atlas.as_ref(), &leg.live_shades)
        });
        if leg.leap.is_some() && (target_is_verified_shade || fallback_shade.is_some()) {
            let v_est = leap_speed_mps.filter(|&v| v.is_finite() && v > 500.0).unwrap_or(2_000.0);
            let v_floor = v_est.min(2_000.0);
            let leg_dist = norm(sub(leg_target, here));
            let deadline_s = (leg_dist / v_floor + 30.0).clamp(25.0, 180.0);
            ctx.shaded_leap_plan = Some((
                leg_target,
                v_est,
                tokio::time::Instant::now() + Duration::from_secs_f64(deadline_s),
                target_is_verified_shade,
                fallback_shade,
            ));
        } else if target_is_verified_shade
            && leaps_used > 0
            && met.is_none()
            && !leaps
        {
            let cruise = snap.max_speed.unwrap_or(50.0).max(snap.speed).max(25.0);
            let leg_dist = norm(sub(leg_target, here));
            let deadline_s = (leg_dist / cruise + 15.0).clamp(10.0, 60.0);
            ctx.shaded_leap_plan = Some((
                leg_target,
                cruise,
                tokio::time::Instant::now() + Duration::from_secs_f64(deadline_s),
                true,
                fallback_shade,
            ));
        } else if met.is_none() {
            ctx.shaded_leap_plan = None;
        }
        let flown = gmind_spec::run_options::on_heap(|| leg.fly(client, snap, ctx)).await;
        leap_permanently_refused |= leg.permanent_leap_refusal;
        let leap_engaged = if let Some(ref mut leap) = leg.leap {
            leap.release(client).await;
            let eng = leap.engaged();
            leaps_used += usize::from(eng);
            has_rear_wall |= leap.stops_before_rear_wall();
            if !leap.passes() {
                last_pass = None;
            }
            met = leap.met.take();
            if let Some(engaged_at) = leap.engaged_at() {
                let after_s = |at: tokio::time::Instant| at.saturating_duration_since(sent).as_secs_f64();
                // (both until the leg was over, and neither for one that was broken off)
                let (ended_at, end_mps) = leap.ended.unzip();
                let record = json!({
                    "distance_m": leap_m.round(),
                    "reckoned_s": end_mps.map(|end_mps| reckoned_leap_s(&figures, stretch.leap_m, end_mps)),
                    "real_s": ended_at.map(after_s),
                    "end_mps": end_mps.map(f64::round),
                    "turn_s": after_s(engaged_at),
                    "met": met,
                });
                ctx.options.log_decision("leap_flown", record);
            }
            if leap.flies_aside {
                aside.get_or_insert((leg_since, leg_from_m));
            }
            eng
        } else {
            false
        };
        // Keep `shaded_leap_plan` across a Leap that engaged and only ended early to fly aside of
        // an obstacle (Look-back 845 Fix 2), clearing immediately on failure or refused Leap.
        if flown.is_err() || leg.leap.is_none() || (met.is_none() && !leap_engaged) {
            ctx.shaded_leap_plan = None;
        }
        flown?;
        was_on_engines = leg.leap.is_none();
        if style.leap_only && (met.is_some() || leg.leap.is_none()) {
            ctx.shaded_leap_plan = None;
            let snap = gmind_spec::run_options::on_heap(|| ctx.read(client)).await?;
            let here = snap.position.unwrap_or(to.center);
            let dist = norm(sub(to.center, here)) - to.radius;
            let mut done = report(&snap, hops, leaps_used, dist);
            done["stopped_short"] = json!(met.is_some());
            return Ok(done);
        }
    }
}

/// One leg of `travel_point_multihop`, already sent off with `fly_to`.
struct TravelLeg {
    leap: Option<LeapLeg>,
    target: Vec3,
    /// Where the travel leads.
    to: Sphere,
    gap_m: f64,
    /// Never fall back to a sublight crawl toward `target` if the Leap is refused.
    leap_only: bool,
    /// Hard-fail (`leap_required`) instead of falling back to sublight engines if the Leap is refused.
    require_leap: bool,
    /// Leap speed (m/s) and total online-Leap drain (MW) to resume at once the capacitor covers
    /// the distance left.
    recharging_for: Option<(f64, f64)>,
    tau_s: f64,
    /// Most recent shaded ship position seen on this leg (for return-to-shade margin and retreat).
    last_shade_pos: Option<Vec3>,
    /// Live visible shade points gathered when planning this leg (for nearest-shade lookup).
    live_shades: Vec<Vec3>,
    /// Closest distance to `target` seen during a sublight leg (detects `go_around` wandering away).
    min_left_m: f64,
    /// True when `activate_module` on the Leap failed with a lasting refusal (e.g. `LeapNeedsBooster`).
    permanent_leap_refusal: bool,
}

fn nearest_known_shade_point(
    snap: &SafetySnapshot,
    last_shade_pos: Option<Vec3>,
    atlas: Option<&ghost_world::Atlas>,
    live_shades: &[Vec3],
) -> Option<Vec3> {
    let here = snap.position?;
    let mut best: Option<(f64, Vec3)> = last_shade_pos.map(|p| (norm(sub(p, here)), p));
    if let Some(sys) = atlas.and_then(|a| a.system(snap.solar_system_id)) {
        for sh in &sys.shades {
            let d = norm(sub(sh.point, here));
            if best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, sh.point));
            }
        }
    }
    for &pt in live_shades {
        let d = norm(sub(pt, here));
        if best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, pt));
        }
    }
    best.map(|(_, p)| p)
}

/// Whether the engines take the ship to a shade before the heat harms its pilot.
fn engines_reach_shade(snap: &SafetySnapshot, shade: Vec3) -> bool {
    let Some(here) = snap.position else { return false };
    let cruise_mps = snap.max_speed.filter(|&v| v > 1.0 && v <= 500.0).unwrap_or(50.0).max(25.0);
    let takes_s = norm(sub(shade, here)) / cruise_mps + 6.0;
    !ghost_world::thermal::predict_shell_heat_exposure(
        &snap.thermal_model_for(snap.external_k),
        snap.internal_k,
        snap.heat_grace,
        snap.heat_triggered,
        snap.overheat_at_k,
        takes_s,
        0,
        30.0,
        true,
    )
    .triggers_injury
}

async fn steer_to_shade_without_stop(client: &mut impl GhostClient, shade_pt: Vec3, ctx: &mut ExecContext<'_>) {
    let flight = json!({
        "ball_id": 0,
        "x": shade_pt[0],
        "y": shade_pt[1],
        "z": shade_pt[2],
        "distance": 50.0,
        "go_around": true,
    });
    if order_flight(client, flight.clone()).await.is_err() && ctx.has_early_beams_lit() {
        ctx.darken_early_beams(client).await;
        let _ = order_flight(client, flight).await;
    }
}

impl TravelLeg {
    /// Flies until the ship arrives, its flight ends, or the travel should choose its next leg. A Leap may
    /// still be held when this returns an error. `snap` is the last look at the ship.
    async fn fly(
        &mut self,
        client: &mut impl GhostClient,
        mut snap: SafetySnapshot,
        ctx: &mut ExecContext<'_>,
    ) -> Result<()> {
        let options = ctx.options;
        let poll = options.poll_interval;
        let mut patience = Patience::new(options.max_flight_polls.clamp(1, 120), poll);
        let mut recharge = Trend::default();
        let mut wait = SOON.min(poll);
        let is_recharging = self.leap.is_none() && self.recharging_for.is_some();
        let _only_waits = is_recharging.then(|| OnlyWaits::new(options.signals.as_ref()));
        loop {
            if let Some((is_stop, reason)) = pending_signal(options, &ctx.limits) {
                let stopped = match self.leap {
                    Some(ref mut leap) => leap.release(client).await,
                    None => false,
                };
                if !stopped {
                    let _ = client.call("stop", json!({})).await;
                }
                if is_stop {
                    bail!("multi-hop travel stopped cleanly: {reason}");
                }
                return Err(break_off(client, "aborted during multi-hop travel for combat signal", &[reason]).await);
            }
            // A Leap leg ends by itself, after up to 5 minutes.
            let mut is_woken = false;
            if self.leap.is_some() {
                let _moving = ctx.options.log.as_ref().map(|log| crate::telemetry::Interval::new(
                    log, crate::telemetry::Wait::NavigationProgress, json!({"until":"leap_end","timeout_ms":wait.min(ctx.look_due()).as_millis()})
                ));
                let event = client.wait_event(&[], wait.min(ctx.look_due())).await;
                is_woken = event.is_ok_and(|event| event.is_some());
            } else if !patience.wait(client, &["came_to_rest", "collision"], wait).await {
                return Ok(());
            }

            // The looks of a Leap are closer together. With a look at the ship's company beside each of them, the
            // connection would run out of room for requests.
            if self.leap.is_none() || is_woken || ctx.look_due().is_zero() {
                snap = ctx.read(client).await?;
                if wrap_salve(client, &snap, &ctx.limits, options).await {
                    snap.heat_immune = true;
                }
                if snap.is_shaded(ctx.limits.sunlit_k)
                    && let Some(pos) = snap.position
                {
                    self.last_shade_pos = Some(pos);
                }
                if let Err(reasons) = check_step_snapshot(
                    client,
                    &snap,
                    ctx.baseline_hull_damage,
                    &ctx.limits,
                    options,
                ) {
                    if let Some(ref mut leap) = self.leap {
                        leap.release(client).await;
                    }
                    let heat_only = !reasons.is_empty()
                        && reasons.iter().all(|r| {
                            r.contains("internal temperature")
                                || r.contains("too_hot")
                                || r.contains("heat")
                        });
                    if heat_only
                        && let Some(shade_pt) = nearest_known_shade_point(
                            &snap,
                            self.last_shade_pos,
                            options.atlas.as_ref(),
                            &self.live_shades,
                        )
                        && engines_reach_shade(&snap, shade_pt)
                    {
                        steer_to_shade_without_stop(client, shade_pt, ctx).await;
                        return Err(NoWay(format!(
                            "aborted during multi-hop travel: {}",
                            reasons.join("; ")
                        ))
                        .into());
                    }
                    return Err(break_off(client, "aborted during multi-hop travel", &reasons).await);
                }
                if ctx.sees_others(&snap)
                    || snap.position.is_some_and(|pos| {
                        ctx.stops_in_mild_sun(&snap, norm(sub(self.to.center, pos)) - self.to.radius)
                    })
                {
                    if let Some(ref mut leap) = self.leap {
                        leap.release(client).await;
                    }
                    return Ok(());
                }
                inoculate(client, &snap, options).await;
                // A flight that waits for the charge of its next Leap has none to spare.
                if self.leap.is_none() && self.recharging_for.is_none() {
                    let _ = repair_hull(client, &snap, options).await;
                }
            }

            let to_go_m = |pos: Vec3| norm(sub(self.to.center, pos)) - self.to.radius - self.gap_m;
            if let Some(ref mut leap) = self.leap {
                match gmind_spec::run_options::on_heap(|| leap.look(client)).await? {
                    LegState::Refused(err) => {
                        self.leap = None;
                        ctx.shaded_leap_plan = None;
                        wait = poll;
                        let err_text = format!("{err:#}");
                        let permanent = ghost_world::wire::is_permanent_leap_refusal(&err_text);
                        if permanent {
                            self.permanent_leap_refusal = true;
                            record_permanent_leap_refusal(client, snap.ship_ball_id.as_deref()).await;
                        }
                        log_sublight_leg(options, &snap, self.target, &format!("Leap refused: {err_text}"));
                        if self.require_leap {
                            let _ = client.call("stop", json!({})).await;
                            return Err(NoWay(format!(
                                "leap_required: Leap was refused ({err_text}); refusing to fly on engines"
                            ))
                            .into());
                        }
                        if self.leap_only {
                            let _ = client.call("stop", json!({})).await;
                            return Ok(());
                        }
                        if permanent {
                            let flight = json!({
                                "ball_id": 0,
                                "x": self.target[0],
                                "y": self.target[1],
                                "z": self.target[2],
                                "distance": self.gap_m,
                                "go_around": true,
                            });
                            let _ = order_flight(client, flight).await;
                        }
                    }
                    LegState::Flying(next) | LegState::Coasting(next) => wait = next.min(poll),
                    // Goods that are still on their way mostly do not come once the ship is out of reach.
                    LegState::Ready => {
                        see_emptied(client, None, ctx).await?;
                        leap.is_held = false;
                        wait = Duration::ZERO;
                    }
                    LegState::Over => {
                        return Ok(());
                    }
                }
                continue;
            }
            let mut left_m_now = f64::INFINITY;
            if let Some(pos) = snap.position {
                let to_go_m = to_go_m(pos);
                if to_go_m <= 50.0 {
                    return Ok(());
                }
                wait = arrival_due(to_go_m, 50.0, snap.speed, self.tau_s, poll);
                let left_m = norm(sub(self.target, pos));
                left_m_now = left_m;
                if left_m < self.min_left_m {
                    self.min_left_m = left_m;
                }
                let approved_injury_plan = options
                    .planned_flight
                    .lock()
                    .ok()
                    .and_then(|pf| pf.clone())
                    .is_some_and(|pf| pf.survives && pf.max_shell_injuries > 0.0);
                if !snap.heat_immune
                    && !options.escape_overridden()
                    && !options.is_fleeing
                    && !approved_injury_plan
                    && snap.overheat_at_k > 0.0
                    && snap.external_k >= snap.overheat_at_k
                    && let Some(shade_pt) = nearest_known_shade_point(
                        &snap,
                        self.last_shade_pos,
                        options.atlas.as_ref(),
                        &self.live_shades,
                    )
                {
                    let retreat_dist = norm(sub(shade_pt, pos));
                    // Use true sublight cruise speed rather than an elevated post-Leap coast speed.
                    let cruise = snap
                        .max_speed
                        .filter(|&v| v > 1.0 && v <= 500.0)
                        .unwrap_or(50.0)
                        .max(25.0);
                    let target_is_shade = crate::exec::route::is_known_atlas_shade(
                        options.atlas.as_ref(),
                        snap.solar_system_id,
                        self.target,
                    ) || self.live_shades.iter().any(|&s| norm(sub(s, self.target)) <= 500.0);
                    let thermal = snap.thermal_model_for(snap.external_k);
                    let retreat_s = retreat_dist / cruise + 6.0;
                    let retreat_proj = ghost_world::thermal::predict_shell_heat_exposure(
                        &thermal,
                        snap.internal_k,
                        snap.heat_grace,
                        snap.heat_triggered,
                        snap.overheat_at_k,
                        retreat_s,
                        0,
                        30.0,
                        true,
                    );
                    let target_proj = ghost_world::thermal::predict_shell_heat_exposure(
                        &thermal,
                        snap.internal_k,
                        snap.heat_grace,
                        snap.heat_triggered,
                        snap.overheat_at_k,
                        left_m / cruise + 2.0,
                        0,
                        30.0,
                        target_is_shade,
                    );
                    let target_exceeds = target_proj.triggers_injury
                        || target_proj.peak_grace > ghost_world::thermal::SAFE_PEAK_GRACE + 1e-4;
                    let retreat_safer = !retreat_proj.triggers_injury
                        && retreat_proj.peak_grace < target_proj.peak_grace - 0.05;
                    // Only trigger a sublight return-to-shade retreat when continuing would exceed
                    // the Shell grace budget and a closer shade that the engines reach in time is
                    // strictly safer.
                    if retreat_dist > 50.0
                        && retreat_dist < left_m
                        && target_exceeds
                        && retreat_safer
                    {
                        steer_to_shade_without_stop(client, shade_pt, ctx).await;
                        return Err(NoWay(format!(
                            "too_hot: continuing ({:.0} m, grace {:.2}) exceeds Shell grace budget while nearby shade ({:.0} m, grace {:.2}) is safer; retreating to shade",
                            left_m, target_proj.peak_grace, retreat_dist, retreat_proj.peak_grace
                        ))
                        .into());
                    }
                }
                if let Some((leap_mps, leap_drain_mw)) = self.recharging_for {
                    let missing_mj =
                        capacitor_missing_mj(&snap, left_m, leap_mps, leap_drain_mw, options);
                    if missing_mj <= 0.0 {
                        return Ok(());
                    }
                    wait = wait.min(recharge.due(missing_mj, poll));
                }
            }
            let flight = client.call("get_flight_input", json!({})).await?;
            if !snap.heat_immune
                && !options.escape_overridden()
                && !options.is_fleeing
                && snap.overheat_at_k > 0.0
                && snap.external_k >= snap.overheat_at_k
                && flight["guided"]["detours"].as_u64().unwrap_or(0) > 0
                && left_m_now.is_finite()
                && left_m_now > self.min_left_m + 200.0
            {
                if let Some(shade_pt) = nearest_known_shade_point(
                    &snap,
                    self.last_shade_pos,
                    options.atlas.as_ref(),
                    &self.live_shades,
                )
                .filter(|&p| engines_reach_shade(&snap, p))
                {
                    steer_to_shade_without_stop(client, shade_pt, ctx).await;
                } else {
                    let _ = client.call("stop", json!({})).await;
                }
                return Err(NoWay(format!(
                    "too_hot: guided fly_to detoured away from target ({:.0} m -> {:.0} m) in {:.0} K sunlight",
                    self.min_left_m, left_m_now, snap.external_k
                ))
                .into());
            }
            if flight["guided"]["flight"].is_null() {
                return Ok(());
            }
        }
    }
}

/// What the capacitor lacks to Leap `distance_m`, or to start on a longer way, at `leap_drain_mw`.
fn capacitor_missing_mj(
    snap: &SafetySnapshot,
    distance_m: f64,
    leap_mps: f64,
    leap_drain_mw: f64,
    options: &RunOptions,
) -> f64 {
    let sunlit = !snap.is_shaded(options.limits.sunlit_k);
    let capacity = snap.capacitor_capacity.max(1.0);
    leap_resume_cap_mj_with_drain(distance_m, leap_mps, capacity, sunlit, leap_drain_mw)
        - snap.capacitor
}

/// Records why a leg long enough to Leap is flown at sublight speed, which takes 13 s per km.
fn log_sublight_leg(options: &RunOptions, snap: &SafetySnapshot, target: Vec3, reason: &str) {
    if let (Some(sink), Some(pos)) = (&options.log, snap.position) {
        sink.write(
            "decision",
            "sublight_leg",
            json!({
                "distance_m": norm(sub(target, pos)).round(),
                "capacitor_mj": snap.capacitor,
                "reason": reason,
            }),
        );
    }
}

/// Computes a shortest-path reversed backtrack route over recorded `samples` (oldest to newest),
/// starting at `current` and ending at the oldest continuous local sample within
/// `BACKTRACK_LOCAL_RADIUS_M`, cutting out wandering loops without jumping across walls.
pub fn shortcut_backtrack_path(samples: &[Vec3], current: Vec3, max_edge_m: f64) -> Vec<Vec3> {
    let mut rev: Vec<Vec3> = vec![current];
    for &p in samples.iter().rev() {
        if norm(sub(p, current)) > BACKTRACK_LOCAL_RADIUS_M {
            break;
        }
        let prev = *rev.last().unwrap();
        let step = norm(sub(p, prev));
        if step > 4_000.0 && rev.len() > 1 {
            break;
        }
        if step >= 20.0 {
            rev.push(p);
        }
        if rev.len() >= 400 {
            break;
        }
    }
    let n = rev.len();
    if n <= 1 {
        return Vec::new();
    }
    const HOP_PENALTY_M: f64 = 5.0;
    let mut dist = vec![f64::INFINITY; n];
    let mut parent = vec![usize::MAX; n];
    dist[0] = 0.0;
    for i in 0..(n - 1) {
        if !dist[i].is_finite() {
            continue;
        }
        for j in (i + 1)..n {
            let d = norm(sub(rev[i], rev[j]));
            if j == i + 1 || d <= max_edge_m {
                let cand = dist[i] + d + HOP_PENALTY_M;
                if cand < dist[j] {
                    dist[j] = cand;
                    parent[j] = i;
                }
            }
        }
    }
    if parent[n - 1] == usize::MAX {
        return rev[1..].to_vec();
    }
    let mut idx_path = Vec::new();
    let mut cur = n - 1;
    while cur != 0 && cur != usize::MAX {
        idx_path.push(cur);
        cur = parent[cur];
    }
    idx_path.reverse();
    let mut waypoints = Vec::with_capacity(idx_path.len());
    let mut last = current;
    for idx in idx_path {
        let p = rev[idx];
        if norm(sub(p, last)) >= 35.0 || idx == n - 1 {
            waypoints.push(p);
            last = p;
        }
    }
    waypoints
}

/// Result of probing cast clearance in opposite directions from the ship's current position.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CastClearance {
    Clear { max_arrival: f64, probed: usize },
    Trapped { max_arrival: f64, probed: usize },
    Unavailable,
}

/// Probes `get_cast_quote` along 6 cardinal directions at 300 Gm, stopping on the first clear ray.
pub async fn probe_cast_clearance(client: &mut impl GhostClient, here: Vec3) -> CastClearance {
    const PROBE_DIST_M: f64 = 300_000_000_000.0;
    const DIRS: [Vec3; 6] = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let mut max_arrival = -1.0_f64;
    let mut probed = 0usize;
    for d in DIRS {
        let pt = add(here, scale(d, PROBE_DIST_M));
        let Ok(q) = client
            .call(
                "get_cast_quote",
                json!({"target_id": 0, "x": pt[0], "y": pt[1], "z": pt[2], "distance": PROBE_DIST_M}),
            )
            .await
        else {
            continue;
        };
        let Some(arrival) = q["arrival"].as_f64() else {
            continue;
        };
        probed += 1;
        if arrival > max_arrival {
            max_arrival = arrival;
        }
        if arrival > CLEAR_CAST_ARRIVAL {
            return CastClearance::Clear {
                max_arrival,
                probed,
            };
        }
    }
    if probed == 0 {
        CastClearance::Unavailable
    } else {
        CastClearance::Trapped {
            max_arrival,
            probed,
        }
    }
}

/// Loads recorded `get_ship_state` positions for `system_id` from an NDJSON telemetry log file.
pub fn load_track_from_log(path: &Path, system_id: u64) -> Vec<Vec3> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut out: Vec<Vec3> = Vec::new();
    for line in raw.lines() {
        if !line.contains("\"get_ship_state\"") {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let res = &v["result"];
        if res["solar_system_id"].as_u64() != Some(system_id) {
            continue;
        }
        if let Some(pos) = parse_vec3(&res["position"])
            && out.last().is_none_or(|&prev| norm(sub(pos, prev)) >= 25.0)
        {
            out.push(pos);
        }
    }
    out
}

/// Executes `Step::Backtrack`: flies the recorded track backwards (`go_around: false`) until
/// `probe_cast_clearance` reports `arrival > 0.95`.
pub async fn execute_backtrack(
    client: &mut impl GhostClient,
    distance_m: Option<f64>,
    log_path: Option<&str>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let dist_m = distance_m.unwrap_or(BACKTRACK_FLY_TO_DISTANCE_M);
    let ship = client.call("get_ship_state", json!({})).await?;
    let here = parse_vec3(&ship["position"]).context("missing ship position for backtrack")?;
    let sys_id = ship["solar_system_id"].as_u64().unwrap_or(0);
    ctx.record_position(sys_id, here);

    if let CastClearance::Clear {
        max_arrival,
        probed,
    } = probe_cast_clearance(client, here).await
    {
        return Ok(json!({
            "cleared": true,
            "waypoints_flown": 0,
            "max_arrival": max_arrival,
            "probed": probed,
        }));
    }

    let mut samples: Vec<Vec3> = log_path
        .map(|p| load_track_from_log(Path::new(p), sys_id))
        .unwrap_or_default();
    for &(sid, p) in &ctx.track {
        if sid == sys_id && samples.last().is_none_or(|&prev| norm(sub(p, prev)) >= 25.0) {
            samples.push(p);
        }
    }

    let waypoints = shortcut_backtrack_path(&samples, here, BACKTRACK_SHORTCUT_EDGE_M);
    if waypoints.is_empty() {
        bail!("backtrack has no recorded track samples in system {sys_id}");
    }

    wait_for_flight_unsuppressed(client, ctx.options).await;
    let tau_s = coast_tau_s(client).await;
    for (idx, &wp) in waypoints.iter().enumerate() {
        let flight = json!({
            "ball_id": 0,
            "x": wp[0],
            "y": wp[1],
            "z": wp[2],
            "distance": dist_m,
            "go_around": false,
        });
        order_flight(client, flight).await.context("backtrack fly_to failed")?;

        let poll = ctx.options.poll_interval;
        let mut patience = Patience::new(ctx.options.max_flight_polls.clamp(1, 60), poll);
        let mut wait = SOON.min(poll);
        loop {
            check_signals(client, ctx.options, &ctx.limits, "backtrack flight", true).await?;
            if !patience.wait(client, &["came_to_rest", "collision"], wait).await {
                break;
            }
            let snap = look(client, &ctx.limits, ctx.options).await?;
            verify_snapshot(client, &snap, ctx.baseline_hull_damage, &ctx.limits, ctx.options, "aborted during backtrack").await?;
            let to_go_m = snap.position.map_or(0.0, |p| norm(sub(wp, p)) - dist_m);
            if snap.position.is_some() && to_go_m <= 25.0 {
                break;
            }
            let flight = client.call("get_flight_input", json!({})).await?;
            if flight["guided"]["flight"].is_null() {
                break;
            }
            wait = arrival_due(to_go_m, 25.0, snap.speed, tau_s, poll);
        }

        let pos = client
            .call("get_ship_state", json!({}))
            .await
            .ok()
            .and_then(|s| parse_vec3(&s["position"]))
            .unwrap_or(wp);
        if let CastClearance::Clear {
            max_arrival,
            probed,
        } = probe_cast_clearance(client, pos).await
        {
            let _ = client.call("stop", json!({})).await;
            return Ok(json!({
                "cleared": true,
                "waypoints_flown": idx + 1,
                "max_arrival": max_arrival,
                "probed": probed,
                "position": pos,
            }));
        }
    }

    let _ = client.call("stop", json!({})).await;
    bail!(
        "backtrack exhausted {} waypoint(s) without finding a clear cast",
        waypoints.len()
    )
}

async fn call_scout_retry(
    client: &mut impl GhostClient,
    command: &str,
    args: Value,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let poll = ctx.options.poll_interval;
    let mut patience = Patience::new(4, poll);
    loop {
        match client.call(command, args.clone()).await {
            Err(err)
                if err.to_string().contains("system_loading")
                    && patience.wait(client, &[], SOON.min(poll)).await => {}
            reply => return reply,
        }
    }
}

/// Executes `Step::ScoutSystem`: queries `get_system_map`, `list_cast_targets`, `list_sites`,
/// `list_overview`, and `list_ships` (retrying `system_loading`), checks `expect_system` if given,
/// and optionally refuels.
pub async fn execute_scout_system(
    client: &mut impl GhostClient,
    expect_system: Option<&str>,
    refuel: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let sys_map = call_scout_retry(client, "get_system_map", json!({}), ctx).await?;
    let cast_targets = call_scout_retry(client, "list_cast_targets", json!({}), ctx).await?;
    let sites = call_scout_retry(client, "list_sites", json!({}), ctx).await?;
    let overview = call_scout_retry(client, "list_overview", json!({}), ctx).await?;
    let mut ships = call_scout_retry(client, "list_ships", json!({}), ctx).await?;
    recall(client, &mut ships);

    let actual_name = sys_map["solar_system_name"].as_str().unwrap_or("");
    if let Some(expected) = expect_system
        && !actual_name.is_empty()
        && !actual_name.eq_ignore_ascii_case(expected)
    {
        bail!("scout_system expected \"{expected}\" but client is in \"{actual_name}\"");
    }

    let gates: Vec<String> = overview["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .chain(overview["entries"].as_array().into_iter().flatten())
        .filter(|o| o["group_name"].as_str() == Some("Stargate"))
        .filter_map(|o| o["name"].as_str().map(str::to_owned))
        .collect();
    let players: Vec<String> = ships["ships"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|s| !s["npc"].as_bool().unwrap_or(false))
        .filter_map(|s| {
            s["pilot_name"]
                .as_str()
                .or_else(|| s["owner_name"].as_str())
                .map(str::to_owned)
        })
        .collect();

    if refuel {
        execute_refuel(client, FuelWanted::default(), ctx.options, Some(ctx)).await?;
    }

    Ok(json!({
        "solar_system_id": sys_map["solar_system_id"],
        "solar_system_name": actual_name,
        "expect_system": expect_system,
        "cast_targets": cast_targets["targets"].as_array().map_or(0, Vec::len),
        "sites": sites["sites"].as_array().map_or(0, Vec::len),
        "gates": gates,
        "players": players,
        "refueled": refuel,
    }))
}

/// Executes `Step::StaticCast`: checks shell/capacitor/Thermal Salve readiness, initiates a static
/// caster (such as a Slingshot), flies into the field centre until `inside && ready`, commits, and
/// waits for landing under continuous guard monitoring.
pub async fn execute_static_cast(
    client: &mut impl GhostClient,
    target: &Target,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let snap = read_safety_snapshot(client, &ctx.limits).await?;
    if snap.shell_points > ctx.limits.max_shell_injuries {
        bail!(
            "static_cast refused: shell injuries {:.1} exceed limit {:.1}",
            snap.shell_points,
            ctx.limits.max_shell_injuries
        );
    }
    let cargo = client.call("list_cargo", json!({})).await.unwrap_or_default();
    let salves: f64 = cargo["items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|i| {
            i["type_name"]
                .as_str()
                .is_some_and(|n| n.eq_ignore_ascii_case("Thermal Salve"))
        })
        .map(|i| i["quantity"].as_f64().unwrap_or(0.0))
        .sum();
    if salves < 5.0 {
        bail!("static_cast requires at least 5 Thermal Salves aboard (found {salves:.0})");
    }

    let resolved = resolve_target(client, target).await?;
    let ball_arg: Value = resolved
        .ball_id
        .parse::<u64>()
        .map(Value::from)
        .unwrap_or_else(|_| Value::from(resolved.ball_id.clone()));

    if client
        .call("initiate_static_cast", json!({"ball_id": ball_arg}))
        .await
        .is_err()
    {
        fly_object_guarded(
            client,
            &resolved.ball_id,
            100.0,
            ctx.baseline_hull_damage,
            ctx.options,
        )
        .await
        .context("approaching static caster")?;
        client
            .call("initiate_static_cast", json!({"ball_id": ball_arg}))
            .await
            .context("initiate_static_cast failed")?;
    }

    let poll = ctx.options.poll_interval;
    let max_polls = ctx.options.max_flight_polls.clamp(1, 120);
    let tau_s = coast_tau_s(client).await;
    let mut patience = Patience::new(max_polls, poll);
    let mut flying = false;
    let mut ready = false;
    loop {
        let poll_snap = look(client, &ctx.limits, ctx.options).await?;
        if let Err(reasons) = check_step_snapshot(
            client,
            &poll_snap,
            ctx.baseline_hull_damage,
            &ctx.limits,
            ctx.options,
        ) {
            let _ = client.call("cast_abort", json!({})).await;
            return Err(break_off(client, "aborted during static_cast positioning", &reasons).await);
        }
        let status = client.call("get_cast_status", json!({})).await?;
        let fixed = &status["static"];
        if fixed["inside"] == true && fixed["ready"] == true {
            ready = true;
            break;
        }
        if !fixed["refused"].is_null() {
            bail!("static_cast refused: {}", fixed["refused"]);
        }
        let mut wait = poll;
        if let Some(centre) = parse_vec3(&fixed["field"]["centre"]) {
            if !flying || poll_snap.speed < 1.0 {
                let to_centre = json!({
                    "ball_id": 0,
                    "x": centre[0],
                    "y": centre[1],
                    "z": centre[2],
                    "distance": 1.0,
                });
                flying = order_flight(client, to_centre).await.is_ok();
            }
            let left_m = poll_snap.position.map_or(0.0, |pos| norm(sub(centre, pos)));
            wait = arrival_due(left_m, 1.0, poll_snap.speed, tau_s, poll);
        }
        if !patience.wait(client, &["came_to_rest"], wait).await {
            break;
        }
    }
    if !ready {
        let _ = client.call("cast_abort", json!({})).await;
        bail!("static_cast did not report inside && ready before timeout");
    }
    let near = ships_near(client, ctx.limits.cast_clearance_m).await?;
    if let Some(ship) = too_near(&near, &[], &ctx.limits) {
        let _ = client.call("cast_abort", json!({})).await;
        bail!("static_cast refused: {}", keeps_away(ship, &ctx.limits));
    }

    let commit = client.call("cast_commit", json!({})).await?;
    let mut patience = Patience::new(max_polls, poll);
    let mut charged = false;
    while patience.wait(client, &["cast_arrived"], poll).await {
        let status = client.call("get_cast_status", json!({})).await?;
        let Some(cast) = ghost_world::cast::parse_cast_status(&status) else { continue };
        // Until this cast charges, the game tells how the one before it ended.
        charged |= cast.under_way();
        if !charged {
            continue;
        }
        if cast.was_stopped() {
            bail!("static_cast charge was stopped before landing");
        }
        watch_cast(client, "the cast through a static", &cast, FORMS_S, ctx.options).await?;
        let is_down = cast.phase_name.as_deref() == Some("landing") && cast.phase_left_s.unwrap_or(1.0) <= 0.0;
        if !cast.under_way() && (cast.arrival_present || is_down || !cast.plotted && status["static"].is_null()) {
            surroundings_listed(client, ctx.options).await;
            return Ok(json!({"target_ball_id": resolved.ball_id, "commit": commit, "arrival": status["arrival"]}));
        }
    }
    bail!("static_cast did not land in time")
}

/// Helper: escapes via 300 Gm cold open-space cast (used by `Extract` and `WreckRound` fallbacks).
pub async fn cast_out_cold_space(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
) -> Result<Vec3> {
    let snap = read_safety_snapshot(client, &ctx.limits).await?;
    let ws = crate::safety::build_live_world_state(client, &snap, &ctx.options.overlay.avoid_zones).await;
    cast_to_cold_space(client, &ws, ctx.options).await
}

/// Computes a unit direction from `from` toward `to` with a safe fallback along +X.
pub fn safe_unit_toward(from: Vec3, to: Vec3) -> Vec3 {
    normalize(sub(to, from)).unwrap_or([1.0, 0.0, 0.0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::Lookout;
    use crate::exec::flight::fly_point_guarded;
    use crate::exec::leap_game::LeapGame;
    use crate::overlay::LocalOverlay;
    use crate::safety::list_ships;
    use gmind_client::MockClient;
    use std::time::Duration;

    fn fast_opts() -> RunOptions {
        RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        }
    }

    fn seed_clean_ship(client: &mut MockClient) {
        client.set_default(
            "get_ship_state",
            json!({
                "in_space": true,
                "ball_id": "self-1",
                "ship_name": "Scout",
                "type_name": "Reflex",
                "solar_system_id": 7,
                "position": [0.0, 0.0, 0.0],
                "speed": 0.0,
                "radius": 28.3
            }),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_shell_status",
            json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
        );
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("stop", json!({"ok": true}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    }

    #[test]
    fn rock_waypoint_stop_radius_scales_for_intermediate_legs() {
        let r_short = rock_waypoint_stop_m(188.6, false, 50.0, 28.3);
        assert!((70.0..=72.0).contains(&r_short), "got {r_short}");
        assert_eq!(rock_waypoint_stop_m(2_000.0, false, 50.0, 28.3), 120.0);
        assert_eq!(rock_waypoint_stop_m(500.0, true, 150.0, 28.3), 150.0);
        assert_eq!(rock_waypoint_stop_m(500.0, true, 10.0, 28.3), 40.0);

        // Without turn_radius_m, legacy stop/arrive/pass radii are preserved.
        let legacy = rock_waypoint_radii(2_000.0, false, 50.0, 28.3, None);
        assert_eq!(legacy.fly_to_m, 120.0);
        assert_eq!(legacy.arrive_m, 135.0);
        assert_eq!(legacy.pass_m, 180.0);
        assert!(!legacy.capped);

        // Tight planner turn_radius_m caps intermediate acceptance and pass-through radii.
        let tight = rock_waypoint_radii(2_000.0, false, 50.0, 28.3, Some(8.0));
        assert_eq!(tight.fly_to_m, 6.0);
        assert_eq!(tight.arrive_m, 8.0);
        assert_eq!(tight.pass_m, 8.0);
        assert!(tight.capped);

        // Zero turn_radius_m keeps fly_to_m >= 1.0 (game treats distance 0 as 500 m) and clamps
        // arrive_m / pass_m to the 3.5 m guided-stop floor.
        let zero = rock_waypoint_radii(2_000.0, false, 50.0, 28.3, Some(0.0));
        assert!(zero.fly_to_m >= 1.0, "fly_to distance 0 stops 500 m short: {zero:?}");
        assert_eq!(zero.arrive_m, 3.5);
        assert_eq!(zero.pass_m, 3.5);

        // Wide planner turn_radius_m preserves legacy non-stopping +15 m lead and caps at safe_m.
        let wide = rock_waypoint_radii(2_000.0, false, 50.0, 28.3, Some(120.0));
        assert_eq!(wide.arrive_m, 120.0);
        assert_eq!(wide.pass_m, 120.0);
        assert_eq!(wide.fly_to_m, 105.0);
        let open = rock_waypoint_radii(2_000.0, false, 50.0, 28.3, Some(200.0));
        assert_eq!(open.fly_to_m, 120.0);
        assert_eq!(open.arrive_m, 135.0);
        assert_eq!(open.pass_m, 180.0);

        // Final waypoint ignores turn_radius_m and honors final_gap.
        let last = rock_waypoint_radii(500.0, true, 60.0, 28.3, Some(0.0));
        assert_eq!(last.fly_to_m, 60.0);
        assert_eq!(last.arrive_m, 75.0);
        assert!(!last.capped);
    }

    #[tokio::test(start_paused = true)]
    async fn fly_rock_waypoints_honors_tight_turn_radii_around_solid_baffle_wall() {
        use ghost_world::shapes::OrientedBox;
        use gmind_testgame::walls::WallWorld;

        let origin = [1.0e9, 0.0, 0.0];
        let goal = add(origin, [800.0, 0.0, 0.0]);
        let wp0 = add(origin, [350.0, 340.0, 0.0]);
        let wp1 = add(origin, [450.0, 340.0, 0.0]);
        let waypoints = vec![wp0, wp1, goal];

        // Solid baffle wall across x in [390, 410], y in [-300, 300], z in [-120, 120]:
        // wp0 and wp1 clear the wall by 40 m (11.7 m outside the 28.3 m hull).
        let wall = WallWorld::new(
            "baffle-wall",
            "Structure",
            vec![OrientedBox {
                center: add(origin, [400.0, 0.0, 0.0]),
                axes: [[10.0, 0.0, 0.0], [0.0, 300.0, 0.0], [0.0, 0.0, 120.0]],
            }],
        );

        let opts = RunOptions::default();

        // Counterfactual: without turn_radii_m, the 120..180 m pass-through cuts early and clips the baffle.
        let mut game_uncapped = LeapGame::new(origin, goal, 0.0);
        game_uncapped.wall_world = Some(wall.clone());
        game_uncapped.may_wait_s = f64::INFINITY;
        let mut ctx_uncapped = ExecContext::new(0.0, &opts);
        let _ = fly_rock_waypoints(&mut game_uncapped, &waypoints, None, 40.0, &mut ctx_uncapped).await;
        assert!(
            game_uncapped.wall_hits > 0,
            "counterfactual must clip the baffle wall without turn_radii_m (min_clear={:.1} m)",
            game_uncapped.min_wall_clearance_m
        );

        // With tight turn_radii_m (including 0.0 and 2.0, which must never emit fly_to distance 0),
        // fly_rock_waypoints rounds both corners cleanly with 0 wall hits.
        for tight_r in [0.0_f64, 2.0, 8.0] {
            let tight_radii = vec![tight_r, tight_r, 0.0];
            let mut game_capped = LeapGame::new(origin, goal, 0.0);
            game_capped.wall_world = Some(wall.clone());
            game_capped.may_wait_s = f64::INFINITY;
            let mut ctx_capped = ExecContext::new(0.0, &opts);
            let out = fly_rock_waypoints(
                &mut game_capped,
                &waypoints,
                Some(&tight_radii),
                40.0,
                &mut ctx_capped,
            )
            .await
            .unwrap();
            assert_eq!(out, RockFlyOutcome::Done, "tight_r={tight_r} must finish cleanly");
            assert_eq!(
                game_capped.wall_hits, 0,
                "tight_r={tight_r} must round the 40 m-clearance baffle wall with 0 hits (locs={:?}, min_clear={:.1} m)",
                game_capped.wall_hit_locations,
                game_capped.min_wall_clearance_m
            );
            assert!(
                norm(sub(game_capped.position, goal)) <= 60.0,
                "tight_r={tight_r}: ship must arrive at goal, ended {:.1} m away",
                norm(sub(game_capped.position, goal))
            );
        }

        // Open 900 m right-angle corners with generous radius 120 m stay within ~2 s of legacy speed.
        let open_wps = vec![
            add(origin, [900.0, 0.0, 0.0]),
            add(origin, [900.0, 900.0, 0.0]),
            add(origin, [1_800.0, 900.0, 0.0]),
        ];
        let mut g_none = LeapGame::new(origin, open_wps[2], 0.0);
        g_none.may_wait_s = f64::INFINITY;
        let out_none = fly_rock_waypoints(&mut g_none, &open_wps, None, 40.0, &mut ExecContext::new(0.0, &opts))
            .await
            .unwrap();
        assert_eq!(out_none, RockFlyOutcome::Done);
        let mut g_wide = LeapGame::new(origin, open_wps[2], 0.0);
        g_wide.may_wait_s = f64::INFINITY;
        let out_wide = fly_rock_waypoints(
            &mut g_wide,
            &open_wps,
            Some(&[120.0, 120.0, 0.0]),
            40.0,
            &mut ExecContext::new(0.0, &opts),
        )
        .await
        .unwrap();
        assert_eq!(out_wide, RockFlyOutcome::Done);
        assert!(
            g_wide.time_s <= g_none.time_s + 2.5,
            "wide radius 120 m slowed open corners too much: {:.1} s vs {:.1} s",
            g_wide.time_s,
            g_none.time_s
        );
    }

    #[test]
    fn shortcut_backtrack_path_cuts_out_wandering_loops() {
        // Entry at [0,0,0] -> straight out to [600,0,0] -> wandering side loop -> back near [600,10,0].
        let samples = vec![
            [0.0, 0.0, 0.0],
            [300.0, 0.0, 0.0],
            [600.0, 0.0, 0.0],
            [650.0, 150.0, 0.0],
            [700.0, 150.0, 0.0],
            [610.0, 20.0, 0.0],
        ];
        let path = shortcut_backtrack_path(&samples, [600.0, 10.0, 0.0], BACKTRACK_SHORTCUT_EDGE_M);
        assert!(!path.is_empty());
        assert_eq!(*path.last().unwrap(), [0.0, 0.0, 0.0]);
        assert!(path.len() <= 3, "expected loop to be shortcut, got {path:?}");
    }

    #[tokio::test]
    async fn backtrack_flies_recorded_track_until_cast_clears() {
        let mut client = MockClient::new();
        seed_clean_ship(&mut client);
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        ctx.record_position(7, [0.0, 0.0, 0.0]);
        ctx.record_position(7, [300.0, 0.0, 0.0]);
        ctx.record_position(7, [600.0, 0.0, 0.0]);
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 7, "position": [600.0, 0.0, 0.0]}),
        );
        // First 6 probes (at [600,0,0]) are trapped (arrival 0.4); after flying first waypoint, clear!
        for _ in 0..6 {
            client.push_reply("get_cast_quote", json!({"arrival": 0.4}));
        }
        client.set_default("get_cast_quote", json!({"arrival": 0.99}));

        let out = execute_backtrack(&mut client, Some(40.0), None, &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["cleared"], json!(true));
        assert_eq!(out["waypoints_flown"], json!(1));
        assert!(client.history().iter().any(|c| c.command == "fly_to"));
    }

    #[tokio::test]
    async fn scout_system_runs_all_five_survey_calls_and_refuels() {
        let mut client = MockClient::new();
        seed_clean_ship(&mut client);
        client.set_default(
            "get_system_map",
            json!({"solar_system_id": 42, "solar_system_name": "SYS-TEST"}),
        );
        client.set_default("list_cast_targets", json!({"targets": [{"target_id": 1}]}));
        client.set_default("list_sites", json!({"sites": [{"id": 1}, {"id": 2}]}));
        client.set_default(
            "list_overview",
            json!({"objects": [{"group_name": "Stargate", "name": "Gate Alpha"}]}),
        );
        client.set_default("refuel", json!({"ok": true}));

        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_scout_system(&mut client, Some("SYS-TEST"), true, &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["solar_system_name"], json!("SYS-TEST"));
        assert_eq!(out["sites"], json!(2));
        assert_eq!(out["gates"], json!(["Gate Alpha"]));
        assert_eq!(out["refueled"], json!(true));
    }

    #[tokio::test(start_paused = true)]
    async fn scout_system_names_the_players_around_and_no_raider_without_details() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        for command in ["get_system_map", "list_cast_targets", "list_sites", "list_overview"] {
            game.mock.set_default(command, json!({}));
        }
        let place = [560_000.0, 0.0, 0.0];
        game.players = vec![("Stranger", place, [0.0; 3])];
        game.raiders = vec![("Frail Mycena", place, [0.0; 3])];
        // The game has told of the raider once.
        list_ships(&mut game).await.unwrap();
        game.untold = Some("Frail Mycena");
        let opts = RunOptions::default();
        let out = execute_scout_system(&mut game, None, false, &mut ExecContext::new(0.0, &opts)).await.unwrap();
        assert_eq!(out["players"], json!(["Stranger"]));
    }

    #[tokio::test]
    async fn static_cast_checks_salves_centers_field_and_commits() {
        let mut client = MockClient::new();
        seed_clean_ship(&mut client);
        client.set_default(
            "list_cargo",
            json!({"items": [{"type_name": "Thermal Salve", "quantity": 6}]}),
        );
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "55", "type_name": "Slingshot", "distance": 500.0}]}),
        );
        client.set_default("initiate_static_cast", json!({"ok": true}));
        client.push_reply(
            "get_cast_status",
            json!({"static": {"inside": false, "ready": false, "refused": null, "field": {"centre": [10.0, 0.0, 0.0]}}}),
        );
        client.push_reply(
            "get_cast_status",
            json!({"static": {"inside": true, "ready": true, "refused": null}}),
        );
        // At first the game still tells of the last casts: one arrived, and the charge of the next was broken off.
        for (phase, left_s) in [("stopped", 0.0), ("charge", 5.0), ("formation", 3.0), ("transit", 2.0)] {
            let (phase, last) = (json!({"name": phase, "left_s": left_s}), json!({"outcome": "arrived", "off_m": 1.0}));
            let charging = phase["name"] != "transit";
            let status = json!({"arrival": last, "charging": charging, "phase": phase, "static": {}});
            client.push_reply("get_cast_status", status);
        }
        let arrival = json!({"outcome": "arrived", "off_m": 2.0});
        client.set_default("get_cast_status", json!({"arrival": arrival, "phase": {"name": "landing", "left_s": 0.0}}));
        client.set_default("cast_commit", json!({"ok": true}));

        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let target = Target::ByType(crate::step::TypeTarget {
            type_name: "Slingshot".into(),
            max_distance: None,
        });
        let out = execute_static_cast(&mut client, &target, &mut ctx)
            .await
            .unwrap();
        assert_eq!((&out["target_ball_id"], &out["arrival"]["off_m"]), (&json!("55"), &json!(2.0)));
        let mut calls = client.history().iter().map(|call| call.command.as_str());
        assert!(calls.any(|command| command == "cast_commit"));
        assert_eq!(calls.filter(|command| *command == "get_vitals").count(), 3, "looks while it charges and forms");

        // A charge that is broken off fails the step, and so does a cast that never charges, whatever is still told.
        let ready = json!({"static": {"inside": true, "ready": true, "refused": null}});
        let told = |charging: bool, phase: &str| {
            let phase = json!({"name": phase, "left_s": 0.0});
            json!({"arrival": {"outcome": "arrived"}, "charging": charging, "phase": phase, "static": {}})
        };
        for (charges, last, says) in [
            (true, "stopped", "charge was stopped before landing"),
            (false, "stopped", "did not land in time"),
            (false, "landing", "did not land in time"),
        ] {
            client.push_reply("get_cast_status", ready.clone());
            if charges {
                client.push_reply("get_cast_status", told(true, "charge"));
            }
            client.set_default("get_cast_status", told(false, last));
            let failed = execute_static_cast(&mut client, &target, &mut ctx).await.unwrap_err();
            assert!(failed.to_string().contains(says), "{charges}, {last}: {failed}");
        }
        let commits = client.history().iter().filter(|call| call.command == "cast_commit").count();
        assert_eq!(commits, 4);

        // It has to start right there, so nobody else may be near, friend or not.
        let pal = json!({"ball_id": "77", "type_name": "Assembly", "npc": false, "pilot_id": 9_001,
            "pilot_name": "Pal", "distance": 900.0});
        let overlay = "[[pilot_profiles]]\nname = \"Pal\"\ntier = \"friend\"";
        ctx.limits = toml::from_str::<LocalOverlay>(overlay).unwrap().tighten_limits(ctx.limits.clone());
        client.set_default("list_ships", json!({"ships": [pal]}));
        client.set_default("get_cast_status", json!({"static": {"inside": true, "ready": true, "refused": null}}));
        client.set_default("cast_abort", json!({"ok": true}));
        let refused = execute_static_cast(&mut client, &target, &mut ctx).await.unwrap_err();
        assert!(refused.to_string().contains("Pal is too near for a cast: 900 m away"), "{refused}");
        let count = |name: &str| client.history().iter().filter(|call| call.command == name).count();
        assert_eq!((count("cast_commit"), count("cast_abort")), (4, 1));
    }

    #[tokio::test(start_paused = true)]
    async fn two_ships_that_leave_each_other_part() {
        let here = [500_000.0, 0.0, 0.0];
        let opts = RunOptions::default();
        let behind = |toward: Vec3, far_m: f64, radius_m: f64| (add(here, scale(toward, -far_m)), radius_m);
        // How far behind each ship, as seen from the other one, a rock with a radius of 3 km stands.
        for rock_m in [None, Some(10_000.0), Some(17_000.0)] {
            let mut ends = Vec::new();
            for toward in [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]] {
                let mut game = LeapGame::new(here, [0.0; 3], 0.0);
                (game.rock, game.sunny_k) = (rock_m.map(|far_m| behind(toward, far_m, 3_000.0)), 200.0);
                let snap = read_safety_snapshot(&mut game, &opts.limits).await.unwrap();
                fly_away(&mut game, &snap, toward, 12_600.0, &mut ExecContext::new(0.0, &opts)).await.unwrap();
                game.pass(15.0).await;
                let (flown, far_m) = (sub(game.position, here), norm(sub(game.position, here)));
                assert_eq!(dot(flown, toward) < -0.99 * far_m, rock_m.is_none(), "{flown:?} with {rock_m:?}");
                ends.push(game.position);
            }
            let apart_m = norm(sub(ends[0], ends[1]));
            assert!(apart_m > 12_000.0, "{apart_m:.0} m apart with {rock_m:?}");
        }
        // Beside a rock so big that nothing leads away from the other one, they might both take the same way.
        let toward = [0.0, 1.0, 0.0];
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        (game.rock, game.sunny_k) = (Some(behind(toward, 10_000.0, 9_800.0)), 200.0);
        let snap = read_safety_snapshot(&mut game, &opts.limits).await.unwrap();
        let refused = fly_away(&mut game, &snap, toward, 12_600.0, &mut ExecContext::new(0.0, &opts)).await;
        assert!(refused.unwrap_err().is::<NoWay>() && game.flown_from.is_empty());
    }

    #[test]
    fn leap_resume_cap_mj_avoids_sunlit_90pct_recharge_stall() {
        // 98 km remaining at 2,073 m/s on a 257.2 MJ cap needs ~124.6 MJ, not 90% (231.5 MJ).
        let need = leap_resume_cap_mj(98_000.0, 2_073.0, 257.2, true);
        assert!((124.0..=125.5).contains(&need), "got {need}");

        // Multi-tank leg in sunlight resumes at 65% cap; in shade waits for 90% cap.
        let sun_multi = leap_resume_cap_mj(500_000.0, 2_000.0, 257.2, true);
        let shade_multi = leap_resume_cap_mj(500_000.0, 2_000.0, 257.2, false);
        assert!((sun_multi - 257.2 * 0.65).abs() < 0.01, "got {sun_multi}");
        assert!((shade_multi - 257.2 * 0.90).abs() < 0.01, "got {shade_multi}");

        // Tiny remaining leg clamps to 40 MJ floor.
        let tiny = leap_resume_cap_mj(1_000.0, 2_000.0, 257.2, true);
        assert!((tiny - 40.0).abs() < 0.01, "got {tiny}");
    }

    #[tokio::test(start_paused = true)]
    async fn long_travel_turns_first_and_arrives_on_one_leap() {
        let opts = RunOptions::default();
        for (distance_m, off_deg) in [(168_000.0, 147.0), (64_000.0, 102.0), (14_000.0, 180.0)] {
            let start = [500_000.0, 0.0, 0.0];
            let target = add(start, scale([0.6, 0.0, -0.8], distance_m));
            let mut game = LeapGame::new(start, target, off_deg);
            let mut ctx = ExecContext::new(0.0, &opts);
            let done = travel_point_multihop(&mut game, target, 1_500.0, &mut ctx)
                .await
                .unwrap();

            assert_eq!(done["leaps_used"], json!(1), "{distance_m} m: {done}");
            let left = norm(sub(target, game.position));
            assert!(left < 2_000.0, "{distance_m} m: ended {left:.0} m away");
            let farthest = ctx.track.iter().map(|(_, p)| norm(sub(target, *p))).fold(0.0, f64::max);
            assert!(farthest < distance_m + 100.0, "{distance_m} m: went out to {farthest:.0} m");
            assert!(game.stops <= 3, "{distance_m} m: {} stops", game.stops);
            assert!(game.time_s < 120.0, "{distance_m} m: took {:.0} s", game.time_s);
        }
    }

    #[test]
    fn a_leap_is_aimed_past_what_is_in_the_way() {
        let body = Sphere { center: [0.0; 3], radius: 500.0 };
        let place = [800.0, 0.0, 0.0];
        for deg in (0..360).step_by(5) {
            let (sin, cos) = f64::from(deg).to_radians().sin_cos();
            let here = [60_000.0 * cos, 0.0, 60_000.0 * sin];
            let aim = aim_past(here, place, &body).unwrap();
            if !(90..=270).contains(&deg) {
                assert_eq!(aim, place, "from {deg} degrees nothing is in the way");
                continue;
            }
            let line = normalize(sub(aim, here)).unwrap();
            let beside_m = norm(cross(sub(body.center, here), line));
            assert!((beside_m - 1_600.0).abs() < 1.0, "{deg} degrees: passes at {beside_m:.0} m");
            let off_m = norm(sub(aim, place));
            assert!(off_m < 1_650.0, "{deg} degrees: aimed {off_m:.0} m beside the place");
        }
        for (x, y, z) in [(0.6, 0.0, -0.8), (0.3, -0.7, 0.2), (-0.1, 0.45, 0.9)] {
            let far = add(body.center, scale([x, y, z], -70_123.4));
            let behind = add(body.center, scale([x, y, z], 9_876.5));
            let line = normalize(sub(aim_past(far, behind, &body).unwrap(), far)).unwrap();
            let beside_m = norm(cross(sub(body.center, far), line));
            assert!((beside_m - 1_600.0).abs() < 1.0, "straight behind the body: passes at {beside_m:.0} m");
        }
        assert_eq!(aim_past([-1_000.0, 0.0, 0.0], place, &body), None, "no such line from so close");
        let onward = [60_000.0, 0.0, 0.0];
        assert_eq!(aim_past(place, onward, &body), Some(onward), "the body is behind the ship");
    }

    #[tokio::test(start_paused = true)]
    async fn only_a_flight_with_its_own_lookout_goes_to_a_place_beside_strong_raiders() {
        let options = RunOptions::default();
        for (from_km, has_lookout) in [(8.0, false), (8.0, true), (60.0, false), (60.0, true)] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
            let to = add(game.position, [0.0, from_km * 1_000.0, 0.0]);
            game.raiders = vec![("Armilla", add(to, [0.0, 5_000.0, 0.0]), [0.0; 3])];
            let mut ctx = ExecContext::new(0.0, &options);
            ctx.lookout = has_lookout.then(|| Lookout { listed: ["Armilla".to_owned()].into(), expected: vec![] });
            let flown = fly_point(&mut game, to, POINT_GAP_M, &mut ctx).await;
            assert_eq!(flown.is_ok(), has_lookout, "{from_km} km: {flown:?}");
            assert!(flown.is_ok() || flown.unwrap_err().is::<NoWay>());
        }
    }

    /// Travels to a wreck with a detour hook that answers `reply`.
    #[cfg(unix)]
    async fn go_to_a_wreck(reply: &str, distance_m: f64, set: impl FnOnce(&mut LeapGame)) -> LeapGame {
        let start = [500_000.0, 0.0, 0.0];
        let wreck = add(start, scale([0.6, 0.0, -0.8], distance_m));
        let mut game = LeapGame::new(start, wreck, 72.0);
        set(&mut game);
        game.wrecks = vec![("wreck-1", "Spawn Container", wreck)];
        let detour_hook = Some(WaypointDetourHook::parse_spec(&format!("echo {reply}")).unwrap());
        let opts = RunOptions { detour_hook, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let done = travel_into_reach(&mut game, wreck, Some("wreck-1"), 2_400.0, f64::INFINITY, &mut ctx).await.unwrap();
        assert!(done["remaining_m"].as_f64().unwrap() <= 2_450.0, "{distance_m} m: {done}");
        game
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_right_before_a_rock_leaps_out_from_beside_it() {
        let start = [500_000.0, 0.0, 0.0];
        // The way without a Leap takes more than 200 and 400 s.
        for (radius, way_m, most_s) in [(1_000.0, 17_000.0, 85.0), (10_000.0, 35_000.0, 125.0)] {
            for off_deg in [0.0, 40.0, 90.0, 180.0] {
                let wreck = add(start, [way_m, 0.0, 0.0]);
                let mut game = LeapGame::new(start, wreck, off_deg);
                (game.mass_kg, game.leap_mps, game.order_s) = (2.5e6, 6_996.0, 0.12);
                (game.rock, game.sunny_k) = (Some((add(start, [radius + 70.0, 0.0, 0.0]), radius)), 200.0);
                game.wrecks = vec![("wreck-1", "Spawn Container", wreck)];
                let options = RunOptions::default();
                let mut ctx = ExecContext::new(0.0, &options);
                let went = travel_into_reach(&mut game, wreck, Some("wreck-1"), 2_400.0, f64::INFINITY, &mut ctx).await;
                let case = format!("{radius} m, nose {off_deg} degrees off: {:.1} s, {went:?}", game.time_s);
                assert!(went.is_ok() && game.time_s < most_s, "{case}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_hit_during_a_leap_is_noticed_at_once() {
        let (start, far) = ([500_000.0, 0.0, 0.0], [500_000.0, 0.0, 200_000.0]);
        // (without news the ship looks at its company every 2 s)
        for hit_s in [8.0, 9.0] {
            let mut game = LeapGame::new(start, far, 0.0);
            game.hits = vec![(hit_s, 300.0)];
            let opts = RunOptions::default();
            let mut ctx = ExecContext::new(0.0, &opts);
            travel_point_multihop(&mut game, far, POINT_GAP_M, &mut ctx).await.unwrap_err();
            let after_s = game.released[0].0 - hit_s;
            assert!((0.0..0.6).contains(&after_s), "hit at {hit_s} s: let the Leap go {after_s:.2} s after that");
        }
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_leap_to_a_wreck_rests_in_reach_of_it_and_a_late_release_passes_beside() {
        const CLEAR: &str = r#"{"kind":"clear"}"#;
        for distance_m in [4_100.0, 5_000.0, 7_000.0, 10_000.0, 14_000.0, 80_000.0, 360_000.0] {
            for mass_kg in [900_000.0, 1_750_000.0, 2_600_000.0] {
                // A ship that slows down slowly brakes with a second Leap, for which it turns round.
                let slow_from_m = if mass_kg > 2.0e6 { 20_000.0 } else { 70_000.0 };
                let leaps = if mass_kg > 1.0e6 && distance_m > slow_from_m { 2 } else { 1 };
                for order_s in [0.05, 0.11, 0.2, 0.25] {
                    let set = |game: &mut LeapGame| {
                        (game.mass_kg, game.order_s, game.release_reply_s) = (mass_kg, order_s, Some(order_s));
                    };
                    let mut game = go_to_a_wreck(CLEAR, distance_m, set).await;
                    let case = format!("{distance_m} m, {mass_kg} kg, released in {order_s} s");
                    let from = game.position;
                    game.pass(40.0).await;
                    assert_eq!(game.engaged.len(), leaps, "{case}");
                    let coasted_m = norm(sub(game.position, from));
                    let is_late = leaps == 1 && coasted_m < 2_200.0;
                    assert!(!is_late, "{case}: in reach only when it had {coasted_m:.0} m left to coast");
                    let rest_m = norm(sub(game.wrecks[0].2, game.position));
                    assert!(rest_m <= 2_450.0, "{case}: came to rest {rest_m:.0} m away");
                    assert_eq!(game.flown_from.len(), leaps, "{case}: flew the rest at sublight speed");
                    assert!(game.closest_m > 900.0, "{case}: came within {:.0} m", game.closest_m);
                }
                // The release takes long, or the game shows only after a while that the Leap is on.
                for (order_s, limit_shown_s) in [(0.3, 0.35), (0.9, 0.35), (0.11, 1.5)] {
                    let set = |game: &mut LeapGame| {
                        (game.mass_kg, game.order_s, game.release_reply_s, game.limit_shown_s) =
                            (mass_kg, order_s, Some(order_s), limit_shown_s);
                    };
                    let late = go_to_a_wreck(CLEAR, distance_m, set).await;
                    let case = format!("{distance_m} m, {mass_kg} kg, {order_s} s, {limit_shown_s} s");
                    assert_eq!(late.engaged.len(), leaps, "{case}: one more Leap would run past it as well");
                    assert!(late.closest_m > 900.0, "{case}: came within {:.0} m", late.closest_m);
                }
            }
        }
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn after_a_leap_that_ended_elsewhere_the_next_one_ends_in_reach_of_the_wreck() {
        // The hook does not know of the rock, and the ship sees the last one only in flight. Clear flights of 80 and 150 km
        // take 23 and 33 s. A ship that still drifts from the Leap before comes too near to the wreck to brake there.
        for (distance_m, rock_m, radius_m, leaps, most_s) in [
            (80e3, 30e3, 3e3, 2, 45.0),
            (150e3, 10e3, 3e3, 2, 50.0),
            (14_500.0, 2_700.0, 500.0, 2, 30.0),
            (56_600.0, 52_800.0, 1_200.0, 3, 50.0),
        ] {
            let set = |game: &mut LeapGame| {
                game.rock = Some((add(game.position, scale([0.6, 0.0, -0.8], rock_m)), radius_m));
                game.sunny_k = 200.0;
            };
            let game = go_to_a_wreck(r#"{"kind":"clear"}"#, distance_m, set).await;
            let from_m = game.flown_from.iter().map(|(_, from)| norm(sub(game.wrecks[0].2, *from))).collect::<Vec<_>>();
            assert_eq!(game.engaged.len(), leaps, "{distance_m} m: flights from {from_m:.0?} m");
            assert!(game.time_s < most_s, "{distance_m} m: {:.1} s", game.time_s);
            // It stops well before what it sees in flight.
            assert!(rock_m < 50e3 || from_m[1] > distance_m - rock_m + radius_m + 2_500.0, "from {from_m:.0?} m");
        }
    }

    /// Has the ship of a round go 45 km to a wreck.
    #[cfg(unix)]
    async fn brake_at_a_wreck(set: impl FnOnce(&mut LeapGame)) -> LeapGame {
        let set = |game: &mut LeapGame| {
            (game.mass_kg, game.leap_mps, game.order_s) = (2.5e6, 6_996.0, 0.12);
            set(game);
        };
        go_to_a_wreck(r#"{"kind":"clear"}"#, 45e3, set).await
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_ship_whose_leap_back_does_not_push_passes_the_wreck_again() {
        let as_usual_s = brake_at_a_wreck(|_| {}).await.time_s;
        let game = brake_at_a_wreck(LeapGame::starve_the_second_leap).await;
        assert_eq!(game.engaged.len(), 3);
        // Without a Leap the way back takes a minute.
        assert!(game.time_s < as_usual_s + 30.0, "{:.1} s, otherwise {as_usual_s:.1} s", game.time_s);
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_ship_brakes_only_with_the_charge_for_an_escape_after_it() {
        // The way takes 14 MJ, the brake up to 6 MJ and an escape 40 MJ.
        for (charge_mj, leaps) in [(57.0, 1), (62.0, 2)] {
            let game = brake_at_a_wreck(|game| game.capacitor_mj = charge_mj).await;
            assert_eq!(game.engaged.len(), leaps, "{charge_mj} MJ");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_second_flight_aside_leads_neither_on_nor_back() {
        let line = [0.0, 0.0, 1.0];
        let options = RunOptions::default();
        for off_deg in [0.0, 20.0, 45.0, 70.0, 90.0] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], off_deg);
            game.sunny_k = 200.0;
            let mut ctx = ExecContext::new(0.0, &options);
            let mut left = Vec::new();
            for _ in 0..FLIGHTS_ASIDE {
                let from = ctx.read(&mut game).await.unwrap();
                fly_aside(&mut game, &from, Some(line), &mut left, &mut ctx).await.unwrap();
                game.pass(60.0).await;
                let flown_m = norm(sub(game.position, left[left.len() - 1]));
                assert!(flown_m < 51_000.0, "flew {flown_m:.0} m, farther than it had looked");
            }
            let ways = [sub(left[1], left[0]), sub(game.position, left[1])].map(|way| normalize(way).unwrap());
            let along = [dot(ways[0], line), dot(ways[1], line), dot(ways[0], ways[1])].map(f64::abs);
            assert!(along.iter().all(|share| *share < 0.6), "nose {off_deg} degrees off: {along:.2?}");
        }
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn no_leap_runs_past_a_wreck_that_is_near() {
        for distance_m in [2_600.0, 3_000.0, 3_500.0, 3_900.0] {
            let set = |game: &mut LeapGame| (game.mass_kg, game.order_s) = (900_000.0, 0.3);
            let game = go_to_a_wreck(r#"{"kind":"clear"}"#, distance_m, set).await;
            assert!(game.time_s < 26.0, "{distance_m} m took {:.1} s", game.time_s);
        }
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_leap_to_a_wreck_ends_short_unless_the_way_is_known_to_be_clear() {
        let game = go_to_a_wreck("no-answer", 80_000.0, |game| game.order_s = 0.11).await;
        let from_m: Vec<_> =
            game.flown_from.iter().map(|(_, from)| norm(sub(game.wrecks[0].2, *from))).collect();
        assert!(from_m.len() == 2 && from_m[1] > 3_900.0, "flights began at {from_m:?} m");
    }

    #[tokio::test(start_paused = true)]
    async fn travel_goes_on_past_parked_weak_beginners_in_sunlight_and_refuses_active_or_strict() {
        let arms: std::sync::Arc<crate::group_fire::Arms> = std::sync::Arc::new(
            serde_json::from_str(
                r#"{
                    "pilots": {
                        "BeginnerA": {"Cutting Laser": 1},
                        "BeginnerB": {"Cutting Laser": 1},
                        "BeginnerC": {"Cutting Laser": 1},
                        "BeginnerD": {"Cutting Laser": 1},
                        "BeginnerE": {"Cutting Laser": 1},
                        "KillerOne": {"Cutting Laser": 4}
                    }
                }"#,
            )
            .unwrap(),
        );
        let policy = std::sync::Arc::new(
            crate::duel::DuelPolicy::from_json_str(
                r#"{
                    "schema": "ghost.duel_policy.v1",
                    "valid_until_utc": "2099-01-01T00:00:00Z",
                    "us_hull_hp": 2100.0,
                    "ships": {
                        "BeginnerA": {"pilot": "BeginnerA", "loss_as_flown": 0.0},
                        "BeginnerB": {"pilot": "BeginnerB", "loss_as_flown": 0.0},
                        "BeginnerC": {"pilot": "BeginnerC", "loss_as_flown": 0.0},
                        "BeginnerD": {"pilot": "BeginnerD", "loss_as_flown": 0.0},
                        "BeginnerE": {"pilot": "BeginnerE", "loss_as_flown": 0.0},
                        "KillerOne": {"pilot": "KillerOne", "loss_as_flown": 0.85}
                    }
                }"#,
            )
            .unwrap(),
        );
        let (start, goal) = ([500_000.0, 0.0, 0.0], [500_000.0, 0.0, 65_000.0]);
        let beginners = || {
            vec![
                ("BeginnerA", add(goal, [2_000.0, 0.0, 0.0]), [0.0; 3]),
                ("BeginnerB", add(goal, [5_000.0, 0.0, 0.0]), [0.0; 3]),
                ("BeginnerC", add(goal, [8_000.0, 0.0, 0.0]), [0.0; 3]),
                ("BeginnerD", add(goal, [11_000.0, 0.0, 0.0]), [0.0; 3]),
                ("BeginnerE", add(goal, [17_000.0, 0.0, 0.0]), [0.0; 3]),
            ]
        };
        let make_opts = |strict: Option<f64>| {
            let mut limits = crate::safety::SafetyLimits {
                arms: std::sync::Arc::clone(&arms),
                duel_policy: Some(std::sync::Arc::clone(&policy)),
                sunlit_k: 300.0,
                ..crate::safety::SafetyLimits::default()
            };
            if let Some(limit) = strict {
                limits.accept_death_chance(limit);
            }
            let opts = RunOptions { limits, ..RunOptions::default() };
            opts.note_sunlit_temp(1, Some(goal), 511.0);
            opts
        };

        // 1. Five parked beginners 2..17 km from goal, 2.7 K shade at start, 511 K sun outside,
        //    list_ships omits speed: flight goes on and arrives.
        let mut game = LeapGame::new(start, goal, 30.0);
        game.players = beginners();
        let opts = make_opts(None);
        let mut ctx = ExecContext::new(0.0, &opts);
        let arrived = travel_point_multihop(&mut game, goal, 150.0, &mut ctx).await;
        assert!(arrived.is_ok(), "parked weak beginners must not turn flight back: {arrived:?}");

        // 2. With one of them attacking, it refuses immediately without a 1 s speed-verification stall.
        let mut attacking = LeapGame::new(start, goal, 30.0);
        attacking.players = beginners();
        attacking.attackers.push("BeginnerA");
        let opts = make_opts(None);
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = travel_point_multihop(&mut attacking, goal, 150.0, &mut ctx).await;
        assert!(err.is_err(), "attacking beginner must abort flight");
        assert!(attacking.time_s < 1.0, "must not stall 1 s verifying speeds on active attack: {:.2} s", attacking.time_s);

        // 3. With a known killer among them, it refuses immediately without a 1 s speed-verification stall.
        let mut with_killer = LeapGame::new(start, goal, 30.0);
        with_killer.players = beginners();
        with_killer.players[4].0 = "KillerOne";
        let opts = make_opts(None);
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = travel_point_multihop(&mut with_killer, goal, 150.0, &mut ctx).await;
        assert!(err.is_err(), "known killer must abort flight");
        assert!(with_killer.time_s < 1.0, "must not stall 1 s verifying speeds on known killer: {:.2} s", with_killer.time_s);

        // 4. With a mission whose max_death_chance is below the estimate, it turns back with NoWay.
        let mut strict_game = LeapGame::new(start, goal, 30.0);
        strict_game.players = beginners();
        let opts = make_opts(Some(0.0));
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = travel_point_multihop(&mut strict_game, goal, 150.0, &mut ctx).await.unwrap_err();
        assert!(err.is::<NoWay>(), "strict max_death_chance must turn back with NoWay: {err:#}");

        // 5. Unlisted parked strangers when list_ships omits speed are verified parked and do not turn the flight back.
        let mut unlisted_game = LeapGame::new(start, goal, 30.0);
        unlisted_game.players = vec![
            ("UnlistedA", add(goal, [5_000.0, 0.0, 0.0]), [0.0; 3]),
            ("UnlistedB", add(goal, [9_000.0, 0.0, 0.0]), [0.0; 3]),
        ];
        let opts = make_opts(None);
        let mut ctx = ExecContext::new(0.0, &opts);
        let arrived = travel_point_multihop(&mut unlisted_game, goal, 150.0, &mut ctx).await;
        assert!(arrived.is_ok(), "unlisted parked strangers must not turn flight back: {arrived:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_leap_to_a_gate_ends_where_the_ship_can_jump() {
        let start = [500_000.0, 0.0, 0.0];
        for (surface_m, leap_mps, mass_kg) in [(20_000.0, 4_000.0, 1_750_000.0), (40_000.0, 4_000.0, 5_500_000.0)] {
            // (also where the game is slow to let go)
            for release_reply_s in [None, Some(0.9)] {
                let ball = Sphere { center: add(start, [0.0, 0.0, surface_m + 18_000.0]), radius: 18_000.0 };
                let mut game = LeapGame::new(start, ball.center, 40.0);
                game.set_leap_speed(leap_mps);
                (game.mass_kg, game.rock, game.sunny_k) = (mass_kg, Some((ball.center, ball.radius)), 200.0);
                game.release_reply_s = release_reply_s;
                let opts = RunOptions::default();
                let mut ctx = ExecContext::new(0.0, &opts);
                let done = travel_to_gate(&mut game, &ball, "gate-1", 2_400.0, &mut ctx).await.unwrap();
                let case = format!("{surface_m} m, let go in {release_reply_s:?} s: {done}");
                assert!(done["remaining_m"].as_f64().unwrap() <= 2_450.0, "{case}");
                // (no flight on the engines after the Leap)
                assert_eq!((game.engaged.len(), game.flown_from.len()), (1, 1), "{case}");
            }
        }
    }

    /// The decisions of this name in a log.
    fn told(path: &Path, name: &str) -> Vec<Value> {
        let lines = std::fs::read_to_string(path).unwrap();
        let lines = lines.lines().map(|line| serde_json::from_str::<Value>(line).unwrap());
        lines.filter(|line| line["name"] == name).map(|line| line["payload"].clone()).collect()
    }

    #[tokio::test(start_paused = true)]
    async fn the_time_of_a_leap_is_reckoned_to_where_it_was_over() {
        let start = [500_000.0, 0.0, 0.0];
        // At a point, short of one, and as soon as it is in reach of something.
        for (far_m, is_point) in [(6_600.0, true), (40_000.0, true), (40_000.0, false)] {
            let goal = add(start, [0.0, 0.0, far_m]);
            let mut game = LeapGame::new(start, goal, 30.0);
            game.set_leap_speed(4_000.0);
            (game.cruise_mps, game.mass_kg, game.sunny_k) = (45.0, 5.5e6, 200.0);
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("watch.ndjson");
            let log = crate::telemetry::LogSink::spawn(&path, "gmind-test").unwrap();
            let options = RunOptions { log: Some(log.clone()), ..RunOptions::default() };
            let mut ctx = ExecContext::new(0.0, &options);
            if is_point {
                fly_point(&mut game, goal, POINT_GAP_M, &mut ctx).await.unwrap();
            } else {
                travel_to_use(&mut game, goal, "wreck-1", 2_250.0, &mut ctx).await.unwrap();
            }
            log.flush();
            let flown = told(&path, "leap_flown").remove(0);
            let [reckoned_s, real_s, turn_s] =
                ["reckoned_s", "real_s", "turn_s"].map(|name| flown[name].as_f64().unwrap());
            // (the turn is reckoned with a fixed time)
            let off_s = (real_s - turn_s) - (reckoned_s - LEAP_ALIGN_OVERHEAD_S);
            assert!(off_s.abs() < 3.0, "{far_m} m, to a point: {is_point}: {off_s:.1} s off, {flown}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_mission_that_overrides_escape_goes_by_what_costs_less_as_well() {
        let start = [500_000.0, 0.0, 0.0];
        let usual = ghost_world::leap::DEFAULT_FLIGHT_ECONOMY;
        for (far_m, flight_economy, leaps) in [(6_600.0, usual, true), (6_600.0, 1.0, false), (15_000.0, usual, true)] {
            let goal = add(start, [0.0, 0.0, far_m]);
            let mut game = LeapGame::new(start, goal, 30.0);
            game.sunny_k = 200.0;
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("watch.ndjson");
            let log = crate::telemetry::LogSink::spawn(&path, "gmind-test").unwrap();
            let options =
                RunOptions { override_escape: true, flight_economy, log: Some(log.clone()), ..RunOptions::default() };
            fly_point(&mut game, goal, POINT_GAP_M, &mut ExecContext::new(0.0, &options)).await.unwrap();
            assert_eq!(!game.engaged.is_empty(), leaps, "{far_m} m, economy {flight_economy}");
            log.flush();
            let choice = &told(&path, "leap_or_engines")[0];
            assert_eq!(choice["leaps"], leaps, "{far_m} m: {choice}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_mission_says_whether_a_short_way_goes_by_leap() {
        let (start, goal) = ([500_000.0, 0.0, 0.0], [500_000.0, 0.0, 6_600.0]);
        for (flight_economy, leaps) in [(ghost_world::leap::DEFAULT_FLIGHT_ECONOMY, true), (1.0, false)] {
            let mut game = LeapGame::new(start, goal, 30.0);
            game.sunny_k = 200.0;
            let options = RunOptions { flight_economy, ..RunOptions::default() };
            fly_point(&mut game, goal, POINT_GAP_M, &mut ExecContext::new(0.0, &options)).await.unwrap();
            assert_eq!(!game.engaged.is_empty(), leaps, "economy {flight_economy}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_slow_ship_that_saves_fuel_and_charge_gets_to_a_far_point_on_its_engines() {
        let (start, goal) = ([500_000.0, 0.0, 0.0], [500_000.0, 0.0, 100_000.0]);
        let mut game = LeapGame::new(start, goal, 30.0);
        game.set_leap_speed(4_000.0);
        (game.cruise_mps, game.mass_kg, game.sunny_k) = (45.0, 5.5e6, 200.0);
        (game.leap_drain_mw, game.fuel_kg) = (6.0, 2_000.0);
        let options = RunOptions { flight_economy: 1.0, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &options);
        let done = fly_point(&mut game, goal, POINT_GAP_M, &mut ctx).await.unwrap();
        let left_m = norm(sub(goal, game.position));
        assert!(left_m <= 110.0, "{left_m:.0} m left: {done}");
        assert!(game.engaged.is_empty(), "{done}");
        // (a leg ends after some 11 km at this speed)
        assert!(done["multihop"]["hops"].as_u64().unwrap() > 8, "{done}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_flight_with_a_lookout_saves_its_charge_on_a_short_way() {
        let (start, options) = ([500_000.0, 0.0, 0.0], RunOptions::default());
        for (far_m, has_lookout, leaps) in [(5_000.0, false, true), (5_000.0, true, false), (17_000.0, true, true)] {
            let goal = add(start, [0.0, 0.0, far_m]);
            let mut game = LeapGame::new(start, goal, 30.0);
            game.sunny_k = 200.0;
            let mut ctx = ExecContext::new(0.0, &options);
            ctx.lookout = has_lookout.then(|| Lookout { listed: Default::default(), expected: vec![] });
            fly_point(&mut game, goal, 2_000.0, &mut ctx).await.unwrap();
            assert_eq!(!game.engaged.is_empty(), leaps, "{far_m} m, lookout: {has_lookout}");
        }
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn travel_does_not_start_when_the_hook_calls_the_way_shut() {
        let (start, place) = ([500_000.0, 0.0, 0.0], [500_000.0, 0.0, 60_000.0]);
        let detour_hook = Some(WaypointDetourHook::parse_spec(r#"echo {"kind":"shut"}"#).unwrap());
        let opts = RunOptions { detour_hook, ..RunOptions::default() };
        let mut game = LeapGame::new(start, place, 30.0);
        let mut ctx = ExecContext::new(0.0, &opts);
        let went = travel_into_reach(&mut game, place, None, 2_400.0, f64::INFINITY, &mut ctx).await;
        assert!(went.unwrap_err().is::<NoWay>());
        assert_eq!((game.flown_from.len(), game.engaged.len()), (0, 0));
    }

    #[tokio::test(start_paused = true)]
    async fn travel_does_not_start_to_a_place_beside_players() {
        let (start, place) = ([500_000.0, 0.0, 0.0], [500_000.0, 0.0, 60_000.0]);
        for (off_m, goes) in [(30_000.0, true), (5_000.0, false)] {
            let mut game = LeapGame::new(start, place, 30.0);
            let beside = |x: f64| add(place, [x, off_m, 0.0]);
            game.players = vec![("First", beside(0.0), [10.0, 0.0, 0.0]), ("Second", beside(500.0), [10.0, 0.0, 0.0])];
            let opts = RunOptions::default();
            let mut ctx = ExecContext::new(0.0, &opts);
            let went = travel_point_multihop(&mut game, place, 150.0, &mut ctx).await;
            assert_eq!(went.is_ok(), goes, "{off_m} m from them: {went:?}");
            if let Err(err) = went {
                assert!(err.is::<NoWay>(), "{err:#}");
                assert_eq!(game.position, start);
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn travel_leaps_as_soon_as_the_capacitor_covers_the_distance() {
        let target = [668_000.0, 0.0, 0.0];
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], target, 30.0);
        game.capacitor_mj = 10.0;
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let done = travel_point_multihop(&mut game, target, 1_500.0, &mut ctx).await.unwrap();
        assert_eq!(done["leaps_used"], json!(1), "{done}");
        assert!(game.time_s < 150.0, "took {:.0} s", game.time_s);
    }

    #[tokio::test(start_paused = true)]
    async fn travel_refuses_a_point_out_of_reach_before_the_ship_moves() {
        let target = [128.0e9, 0.0, 0.0];
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], target, 0.0);
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = travel_point_multihop(&mut game, target, 1_500.0, &mut ctx).await.unwrap_err();
        assert!(err.to_string().contains("cast closer first"), "{err}");
        assert_eq!((game.longest_flight_m, game.engaged.len()), (0.0, 0));
    }

    #[tokio::test(start_paused = true)]
    async fn travel_stopped_in_the_middle_of_a_leap_lets_it_go_with_one_stop() {
        let target = [668_000.0, 0.0, 0.0];
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], target, 0.0);
        let file = std::env::temp_dir().join(format!("gmind_leap_stop_{}.json", std::process::id()));
        game.stop_file = Some(file.clone());
        let opts = RunOptions { control_file: Some(file.clone()), ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = travel_point_multihop(&mut game, target, 1_500.0, &mut ctx).await.unwrap_err();
        let _ = std::fs::remove_file(&file);
        assert!(err.to_string().contains("stopped cleanly"), "{err}");
        assert_eq!((game.stops, game.leaping()), (1, false));
    }

    #[tokio::test(start_paused = true)]
    async fn travel_that_cannot_get_close_fails_instead_of_reporting_success() {
        let target = [668_000.0, 0.0, 0.0];
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], target, 90.0);
        game.held = true;
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = travel_point_multihop(&mut game, target, 1_500.0, &mut ctx)
            .await
            .unwrap_err();
        assert_eq!(err.to_string(), "travel ended 168.0 km short after 8 legs: still under way");
        assert!(game.engaged.is_empty(), "a Leap started off the line");
    }

    #[tokio::test(start_paused = true)]
    async fn a_slow_ship_gets_there_on_its_second_leg() {
        let target = [511_500.0, 0.0, 0.0];
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], target, 0.0);
        game.cruise_mps = 30.0;
        game.mock.set_default("list_modules", json!({"modules": []}));
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = travel_point_multihop(&mut game, target, POINT_GAP_M, &mut ctx).await.unwrap();
        assert_eq!((&out["hops"], game.stops), (&json!(2), 1), "{out}");
    }

    #[tokio::test]
    async fn a_flight_that_ended_in_any_other_way_has_not_arrived() {
        for (guided, there) in [
            (json!({"flight": "fly_to", "last_end": null}), true),
            (json!({"flight": null, "last_end": "arrived: in dock range"}), true),
            (json!({"flight": null, "last_end": "timed out"}), false),
        ] {
            let mut client = MockClient::new();
            client.set_default("get_flight_input", json!({"guided": guided}));
            assert_eq!(ensure_arrived(&mut client).await.is_ok(), there, "{guided}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn fly_point_guarded_clears_held_throttle_and_retries() {
        assert!(is_held_throttle_end("the game holds the throttle off what fly_to sends"));
        assert!(!is_held_throttle_end(
            "leap engaged: the Leap holds the throttle at full; release it with deactivate_module or stop"
        ));
        assert!(!is_held_throttle_end("arrived"));

        let base_ship = json!({
            "in_space": true,
            "position": [1000.0, 0.0, 0.0],
            "speed": 0.0,
            "max_speed": 78.0,
            "solar_system_id": 1,
            "ball_id": "100",
        });
        let base_vitals = json!({
            "hull_damage": 0.0,
            "shield": 100.0,
            "shield_max": 100.0,
            "capacitor": 500.0,
            "capacitor_capacity": 500.0,
        });
        let base_temp = json!({"internal": 100.0, "external": 25.0, "overheat_at": 500.0});
        let base_shell = json!({"condition": "Nominal", "effects": []});

        // 1. Recovery case: first fly_to ends with held throttle; gmind clears throttle
        //    (stop + set_throttle 0.0 + set_flight_mode assisted:true) and retries to arrival.
        let mut client = MockClient::new();
        client.set_default("get_ship_state", base_ship.clone());
        client.set_default("get_vitals", base_vitals.clone());
        client.set_default("get_temperature", base_temp.clone());
        client.set_default("get_shell_status", base_shell.clone());
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default("fly_to", json!({"issued": true}));
        client.set_default("stop", json!({"issued": true}));
        client.set_default("set_throttle", json!({"issued": true}));
        client.set_default("set_flight_mode", json!({"issued": true}));
        // Call 1: wait_for_flight_unsuppressed -> not suppressed
        client.push_reply("get_flight_input", json!({"suppressed": false, "guided": {"flight": null, "last_end": null}}));
        // Call 2: monitor_guided_flight_outcome -> ended with held throttle
        client.push_reply(
            "get_flight_input",
            json!({
                "suppressed": false,
                "assisted_flight": false,
                "throttle": 1.0,
                "guided": {"flight": null, "last_end": "the game holds the throttle off what fly_to sends"}
            }),
        );
        // Call 3: fly_point_guarded flight_end check -> held throttle triggers clear + retry
        client.push_reply(
            "get_flight_input",
            json!({
                "suppressed": false,
                "assisted_flight": false,
                "throttle": 1.0,
                "guided": {"flight": null, "last_end": "the game holds the throttle off what fly_to sends"}
            }),
        );
        // Calls 4+: retry finishes cleanly with arrived
        client.set_default(
            "get_flight_input",
            json!({"suppressed": false, "assisted_flight": true, "throttle": 0.0, "guided": {"flight": null, "last_end": "arrived"}}),
        );

        let opts = RunOptions::default();
        fly_point_guarded(&mut client, [2500.0, 0.0, 0.0], 50.0, 0.0, &opts)
            .await
            .expect("retry after clearing held throttle should succeed");

        let commands: Vec<&str> = client.history().iter().map(|c| c.command.as_str()).collect();
        let fly_indices: Vec<usize> = commands
            .iter()
            .enumerate()
            .filter_map(|(i, &c)| (c == "fly_to").then_some(i))
            .collect();
        assert_eq!(fly_indices.len(), 2, "expected 2 fly_to calls: {commands:?}");
        let between = &client.history()[fly_indices[0] + 1..fly_indices[1]];
        assert!(between.iter().any(|c| c.command == "stop"), "expected stop between retries: {between:?}");
        assert!(
            between.iter().any(|c| c.command == "set_throttle" && c.arguments["fraction"] == json!(0.0)),
            "expected set_throttle(0.0) between retries: {between:?}"
        );
        assert!(
            !between.iter().any(|c| c.command == "set_flight_mode"),
            "must not change assisted_flight mode when clearing held throttle: {between:?}"
        );

        // 2. Persistent hold case: stops cleanly after bounded retries with NoWay error.
        let mut stuck = MockClient::new();
        stuck.set_default("get_ship_state", base_ship);
        stuck.set_default("get_vitals", base_vitals);
        stuck.set_default("get_temperature", base_temp);
        stuck.set_default("get_shell_status", base_shell);
        stuck.set_default("list_ships", json!({"ships": []}));
        stuck.set_default("list_modules", json!({"modules": []}));
        stuck.set_default("fly_to", json!({"issued": true}));
        stuck.set_default("stop", json!({"issued": true}));
        stuck.set_default("set_throttle", json!({"issued": true}));
        stuck.set_default("set_flight_mode", json!({"issued": true}));
        stuck.set_default(
            "get_flight_input",
            json!({
                "suppressed": false,
                "assisted_flight": false,
                "throttle": 1.0,
                "guided": {"flight": null, "last_end": "the game holds the throttle off what fly_to sends"}
            }),
        );

        let err = fly_point_guarded(&mut stuck, [2500.0, 0.0, 0.0], 50.0, 0.0, &opts)
            .await
            .expect_err("persistent throttle hold must fail after bounded retries");
        assert!(
            err.to_string().contains("the game holds the throttle off what fly_to sends"),
            "unexpected error: {err:#}"
        );
        assert_eq!(
            stuck.history().iter().filter(|c| c.command == "fly_to").count(),
            3,
            "expected 1 initial attempt + 2 throttle-clear retries"
        );
        assert_eq!(
            stuck.history().iter().filter(|c| c.command == "set_throttle").count(),
            2,
            "expected 2 set_throttle(0.0) clears"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn multihop_travel_clears_held_throttle_before_next_leg() {
        let mut client = MockClient::new();
        client.set_default("get_vitals", json!({"hull_damage": 0.0, "capacitor": 500.0, "capacitor_capacity": 500.0}));
        client.set_default("get_temperature", json!({"internal": 100.0, "external": 25.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"condition": "Nominal", "effects": []}));
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default("fly_to", json!({"issued": true}));
        client.set_default("stop", json!({"issued": true}));
        client.set_default("set_throttle", json!({"issued": true}));
        client.set_default("set_flight_mode", json!({"issued": true}));
        let start_ship = json!({
            "in_space": true,
            "position": [0.0, 0.0, 0.0],
            "speed": 0.0,
            "max_speed": 78.0,
            "solar_system_id": 1,
            "ball_id": "100",
        });
        let arrived_ship = json!({
            "in_space": true,
            "position": [2000.0, 0.0, 0.0],
            "speed": 0.0,
            "max_speed": 78.0,
            "solar_system_id": 1,
            "ball_id": "100",
        });
        // Hop 1 reads start position, ends with held throttle; Hop 2 reads start position, then arrives.
        client.push_reply("get_ship_state", start_ship.clone()); // hop 1 top
        client.push_reply("get_ship_state", start_ship.clone()); // hop 1 leg read
        client.push_reply("get_ship_state", start_ship.clone()); // hop 2 top
        client.push_reply("get_ship_state", arrived_ship.clone()); // hop 2 leg read -> within 50 m
        client.set_default("get_ship_state", arrived_ship);

        // Call 1: wait_for_flight_unsuppressed
        client.push_reply("get_flight_input", json!({"suppressed": false, "guided": {"flight": null, "last_end": null}}));
        // Call 2: TravelLeg::fly sees flight ended with held throttle
        client.push_reply("get_flight_input", json!({"suppressed": false, "guided": {"flight": null, "last_end": "the game holds the throttle off what fly_to sends"}}));
        // Call 3: travel_styled_inner flight_end sees held throttle -> clears before hop 2
        client.push_reply("get_flight_input", json!({"suppressed": false, "guided": {"flight": null, "last_end": "the game holds the throttle off what fly_to sends"}}));
        client.set_default("get_flight_input", json!({"suppressed": false, "guided": {"flight": null, "last_end": "arrived"}}));

        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = travel_point_multihop(&mut client, [2000.0, 0.0, 0.0], 50.0, &mut ctx)
            .await
            .expect("multihop travel should recover after clearing held throttle");
        assert_eq!(out["hops"], json!(2));
        let fly_indices: Vec<usize> = client
            .history()
            .iter()
            .enumerate()
            .filter_map(|(i, c)| (c.command == "fly_to").then_some(i))
            .collect();
        assert_eq!(fly_indices.len(), 2);
        let between = &client.history()[fly_indices[0] + 1..fly_indices[1]];
        assert!(between.iter().any(|c| c.command == "stop"), "expected stop before hop 2: {between:?}");
        assert!(
            between.iter().any(|c| c.command == "set_throttle" && c.arguments["fraction"] == json!(0.0)),
            "expected set_throttle(0.0) before hop 2: {between:?}"
        );
        assert!(
            !between.iter().any(|c| c.command == "set_flight_mode"),
            "must not change assisted_flight mode before hop 2: {between:?}"
        );

        // Progressing leg: if the leg already brought the ship meaningfully nearer (e.g. 600 m),
        // do not brake with stop/set_throttle before continuing to the next leg.
        let mut moving = MockClient::new();
        moving.set_default("get_vitals", json!({"hull_damage": 0.0, "capacitor": 500.0, "capacitor_capacity": 500.0}));
        moving.set_default("get_temperature", json!({"internal": 100.0, "external": 25.0, "overheat_at": 500.0}));
        moving.set_default("get_shell_status", json!({"condition": "Nominal", "effects": []}));
        moving.set_default("list_ships", json!({"ships": []}));
        moving.set_default("list_modules", json!({"modules": []}));
        moving.set_default("list_nearby", json!({"objects": []}));
        moving.set_default("fly_to", json!({"issued": true}));
        moving.set_default("stop", json!({"issued": true}));
        moving.set_default("set_throttle", json!({"issued": true}));
        let mid_ship = json!({
            "in_space": true,
            "position": [600.0, 0.0, 0.0],
            "speed": 80.0,
            "max_speed": 78.0,
            "solar_system_id": 1,
            "ball_id": "100",
        });
        let done_ship = json!({
            "in_space": true,
            "position": [2000.0, 0.0, 0.0],
            "speed": 0.0,
            "max_speed": 78.0,
            "solar_system_id": 1,
            "ball_id": "100",
        });
        moving.push_reply("get_ship_state", start_ship.clone()); // hop 1 top (2000 m left)
        moving.push_reply("get_ship_state", mid_ship.clone()); // hop 1 leg read
        moving.push_reply("get_ship_state", mid_ship); // hop 2 top (1400 m left -> made 600 m progress)
        moving.push_reply("get_ship_state", done_ship.clone()); // hop 2 leg read -> arrived
        moving.set_default("get_ship_state", done_ship);
        moving.push_reply("get_flight_input", json!({"suppressed": false, "guided": {"flight": null, "last_end": null}}));
        moving.push_reply("get_flight_input", json!({"suppressed": false, "guided": {"flight": null, "last_end": "the game holds the throttle off what fly_to sends"}}));
        moving.push_reply("get_flight_input", json!({"suppressed": false, "guided": {"flight": null, "last_end": "the game holds the throttle off what fly_to sends"}}));
        moving.set_default("get_flight_input", json!({"suppressed": false, "guided": {"flight": null, "last_end": "arrived"}}));

        let mut ctx2 = ExecContext::new(0.0, &opts);
        let out2 = travel_point_multihop(&mut moving, [2000.0, 0.0, 0.0], 50.0, &mut ctx2)
            .await
            .expect("progressing held leg should continue without braking");
        assert_eq!(out2["hops"], json!(2));
        let fly2: Vec<usize> = moving
            .history()
            .iter()
            .enumerate()
            .filter_map(|(i, c)| (c.command == "fly_to").then_some(i))
            .collect();
        assert_eq!(fly2.len(), 2);
        let between2 = &moving.history()[fly2[0] + 1..fly2[1]];
        assert!(
            !between2.iter().any(|c| c.command == "stop" || c.command == "set_throttle"),
            "progressing leg must not brake with stop/set_throttle: {between2:?}"
        );
    }

    #[tokio::test]
    async fn a_flight_waits_for_the_lease_to_be_claimed_again() {
        let mut client = MockClient::new();
        client.push_error(
            "fly_to",
            gmind_client::GameError::new(
                -32001,
                "control_required",
                "Claim writer control before changing this character.",
            ),
        );
        client.push_reply("fly_to", json!({"ok": true}));

        let flight = json!({"ball_id": 0, "x": 1.0, "y": 2.0, "z": 3.0});
        let out = order_flight(&mut client, flight).await.unwrap();
        assert_eq!(out["ok"], json!(true));
        assert_eq!(
            client.history().iter().filter(|c| c.command == "fly_to").count(),
            2
        );
        assert!(!client.history().iter().any(|c| c.command == "stop"));
    }

    #[tokio::test(start_paused = true)]
    async fn a_flight_sets_back_an_axis_that_the_game_left_off_zero() {
        let start = [500_000.0, 0.0, 0.0];
        let target = add(start, [0.0, 0.0, 5_000.0]);
        let mut game = LeapGame::new(start, target, 30.0);
        game.pitch = -0.014;
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        travel_point_multihop(&mut game, target, 500.0, &mut ctx).await.unwrap();
        assert_eq!((game.refused_flights, game.pitch), (1, 0.0));

        // Nor does it take one while a Leap runs, and the first order to end that one is lost.
        let mut game = LeapGame::new(start, target, 0.0);
        game.call("activate_module", json!({"module_id": crate::exec::leap_game::LEAP_ID})).await.unwrap();
        game.lost_releases = 1;
        order_flight(&mut game, json!({"ball_id": 0, "x": target[0], "y": target[1], "z": target[2], "distance": 50.0})).await.unwrap();
        assert_eq!((game.refused_flights, game.released.len()), (2, 1));

        // Somebody who goes on holding a key keeps the ship.
        let mut client = MockClient::new();
        for _ in 0..20 {
            let held = "The game refused it (FlightKeysHeld)";
            client.push_error("fly_to", gmind_client::GameError::new(-32000, "game_error", held));
        }
        let err = order_flight(&mut client, json!({"ball_id": 0})).await.unwrap_err();
        assert!(err.to_string().contains("FlightKeysHeld"), "{err}");
        assert_eq!(client.wait_calls().len(), 4);
    }

    #[test]
    fn detour_reply_json_contract_round_trips() {
        let via: DetourReply =
            serde_json::from_str(r#"{"kind":"leap_via","point":[1.0,2.0,3.0]}"#).unwrap();
        assert_eq!(via, DetourReply::LeapVia { point: [1.0, 2.0, 3.0] });
        let path: DetourReply = serde_json::from_str(
            r#"{"kind":"rock_path","waypoints":[[10.0,0.0,0.0],[20.0,0.0,0.0]]}"#,
        )
        .unwrap();
        assert_eq!(
            path,
            DetourReply::RockPath {
                waypoints: vec![[10.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
                turn_radii_m: None,
            }
        );
        let tight = r#"{"kind":"rock_path","waypoints":[[1.0,0.0,0.0],[2.0,0.0,0.0]],"turn_radii_m":[12.5,0.0]}"#;
        let DetourReply::RockPath { turn_radii_m, .. } = serde_json::from_str(tight).unwrap() else { panic!() };
        assert_eq!(turn_radii_m, Some(vec![12.5, 0.0]));
    }

    #[test]
    fn split_command_line_handles_quotes_and_windows_paths() {
        let parsed = WaypointDetourHook::parse_spec(
            r#""C:\Program Files\Ghost Tools\router.exe" --map 'C:\Data Dir\atlas.json' --fast"#,
        )
        .unwrap();
        assert_eq!(
            parsed.command,
            vec![
                r"C:\Program Files\Ghost Tools\router.exe",
                "--map",
                r"C:\Data Dir\atlas.json",
                "--fast",
            ]
        );
        assert!(WaypointDetourHook::parse_spec(r#""unterminated"#).is_err());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn detour_hook_enforces_timeout_without_hanging() {
        let mut hook = WaypointDetourHook::parse_spec("sleep 5").unwrap();
        hook.timeout = Duration::from_millis(60);
        let started = std::time::Instant::now();
        let err = hook
            .query(&DetourQuery {
                solar_system_id: 1,
                from: [0.0, 0.0, 0.0],
                to: [1_000.0, 0.0, 0.0],
                ship_radius_m: 30.0,
                surroundings: None,
                saved_site: false,
                balls: Vec::new(),
            })
            .await
            .unwrap_err();
        assert!(err.to_string().contains("timed out"), "{err:#}");
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "detour hook took {:?} instead of timing out quickly",
            started.elapsed()
        );
    }


    #[tokio::test(start_paused = true)]
    async fn sunlit_multihop_travel_plans_cooling_stops_across_rocks_and_arrives_below_warning_temp() {
        // 420 km sunlit flight at 666 K (starter Leap ~2.1 km/s, ~200 s direct) with two rocks
        // along the corridor (140 km and 280 km, both within 300 km live view). Direct flight
        // exceeds the 72 s grace budget; planning cooling stops behind the rocks lets the ship
        // cool at each stop and reach the destination without Shell injuries.
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.sun_k = 666.0;
        game.sunny_k = 100.0;
        game.set_leap_speed(2_100.0);
        game.rock = Some(([500_000.0, 0.0, 140_000.0], 200.0));
        game.others = vec![("rock-mid-2", [500_000.0, 0.0, 280_000.0], 200.0)];
        let options = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &options);
        let goal = [500_000.0, 0.0, 420_000.0];
        let done = travel_point_multihop(&mut game, goal, 500.0, &mut ctx)
            .await
            .expect("multi-rock sunlit transit must plan cooling stops and arrive");
        assert!(
            done["cooling_stops"].as_u64().unwrap_or(0) >= 1,
            "expected at least one intermediate cooling stop: {done}"
        );
        assert!(
            norm(sub(game.position, goal)) <= 600.0,
            "ship did not arrive at goal: {:?}",
            game.position
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_way_in_the_shadow_of_a_structure_needs_no_cooling_stop() {
        // 13 km on engines in 666 K, of which a body 2 km beside the way shades all but the last 2 km.
        const FAR_M: f64 = 500_000_000.0;
        let mut atlas = ghost_world::Atlas::default();
        for knows_the_shape in [true, false] {
            let mut game = LeapGame::new([FAR_M, 0.0, 13_000.0], [0.0; 3], 0.0);
            game.sun_k = 666.0;
            game.sunny_k = 100.0;
            game.rock = Some(([FAR_M - 8_000.0, 0.0, 8_000.0], 6_000.0));
            game.rock_hull = knows_the_shape.then_some(([0.0; 3], 6_000.0));
            game.mock.set_default("list_modules", json!({"modules": []}));
            game.mock.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
            let system = atlas.system_mut(game.system_id());
            system.stars = vec![[0.0; 3]];
            system.frostline_m = Some(FAR_M * (666.0_f64 / 150.0).powi(2));
            let options = RunOptions { atlas: Some(atlas.clone()), ..RunOptions::default() };
            let goal = [FAR_M, 0.0, 0.0];
            let done = travel_point_multihop(&mut game, goal, 100.0, &mut ExecContext::new(0.0, &options)).await;
            // Without the body's shape no way is known to be shaded, and the ship stops behind it to cool.
            let stops = done.unwrap()["cooling_stops"].as_u64().unwrap_or(0);
            assert_eq!(stops, u64::from(!knows_the_shape));
            assert!(norm(sub(game.position, goal)) <= 200.0);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn sunlit_multihop_travel_with_no_usable_shade_chain_refuses_before_departing() {
        // 420 km sunlit flight at 666 K (starter Leap ~2.1 km/s) with no reachable rock or atlas
        // shade anywhere in range. Direct flight exceeds the 72 s grace budget, so travel must
        // refuse before issuing fly_to.
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.sun_k = 666.0;
        game.sunny_k = 100.0;
        game.set_leap_speed(2_100.0);
        game.rock = Some(([9e9, 0.0, 0.0], 60.0));
        game.others.clear();
        let options = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &options);
        let err = travel_point_multihop(&mut game, [500_000.0, 0.0, 420_000.0], 500.0, &mut ctx)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("shade chain") || err.to_string().contains("exceeds"),
            "expected pre-departure plan refusal, got: {err:#}"
        );
        assert!(
            game.flown_from.is_empty(),
            "must refuse before departing; flew from {:?}",
            game.flown_from
        );
    }

    #[tokio::test(start_paused = true)]
    async fn sunlit_obstacle_bounce_breaks_out_early_instead_of_burning_all_hops() {
        // Ship in 666 K overheating sunlight Leaping toward a goal blocked by a wide wall/rock so
        // each Leap ends short (`met = Some(...)`) without making >= 15% progress must break out
        // early via `sunlit_bounce_regress` (<= 3 hops) instead of burning all 8 hops in the sun.
        let start = [500_000.0, 0.0, 0.0];
        let goal = [500_000.0, 0.0, 50_000.0];
        let mut game = LeapGame::new(start, goal, 0.0);
        (game.sun_k, game.sunny_k, game.shade_k) = (666.0, 120.0, 2.7);
        game.rock = Some(([500_000.0, 0.0, 50_000.0], 25_000.0));
        let options = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &options);
        let style = TravelStyle {
            leap_into: true,
            plan_shaded: false,
            require_leap: false,
            leap_only: false,
        };
        let err = travel_styled(&mut game, &spot(goal), 500.0, None, None, style, &mut ctx)
            .await
            .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("is in the way"),
            "expected obstacle bounce error, got: {msg}"
        );
        assert!(
            game.engaged.len() <= 3
                && (msg.contains("after 2 legs") || msg.contains("after 3 legs")),
            "sunlit obstacle bounce must break out after <= 3 legs instead of burning 8 hops (leaps={}, err={msg})",
            game.engaged.len()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn hot_sun_midrange_hop_falls_back_to_engines_when_capacitor_cannot_cover_leap() {
        // 5 km in 666 K sun from 300 K with no shade near: with low capacitor (10 or 22 MJ of
        // 250 MJ) fly_point_with_leap must fall back to sublight engines and arrive instead of
        // failing with 'no capacitor-feasible shade chain'; with 40 or 250 MJ it still arrives
        // via Leap.
        for (cap_mj, expect_leap) in [(10.0, false), (22.0, false), (40.0, true), (250.0, true)] {
            let start = [500_000.0, 0.0, 0.0];
            let goal = [500_000.0, 0.0, 5_000.0];
            let mut game = LeapGame::new(start, goal, 0.0);
            game.sun_k = 666.0;
            game.sunny_k = 300.0;
            game.capacitor_mj = cap_mj;
            // Distant rock (20 km off-axis) gives a backup shade without shading start or goal.
            game.rock = Some(([500_000.0, 20_000.0, 0.0], 200.0));
            game.others.clear();
            let options = RunOptions::default();
            let mut ctx = ExecContext::new(0.0, &options);
            let res = fly_point_with_leap(&mut game, goal, 500.0, false, &mut ctx).await;
            assert!(
                res.is_ok(),
                "cap={cap_mj} MJ: expected arrival, got {res:?}"
            );
            assert!(
                norm(sub(game.position, goal)) <= 700.0,
                "cap={cap_mj} MJ: did not arrive at goal: dist={:.0} m",
                norm(sub(game.position, goal))
            );
            if expect_leap {
                assert!(
                    !game.engaged.is_empty(),
                    "cap={cap_mj} MJ: expected Leap engagement"
                );
            } else {
                assert!(
                    game.engaged.is_empty(),
                    "cap={cap_mj} MJ: expected sublight engine fallback, not Leap"
                );
            }
        }
        // Even with zero shade occluders anywhere in view, 10, 22, 40, and 250 MJ fall back to
        // engines instead of aborting on an open safety chain in the sun.
        for cap_mj in [10.0, 22.0, 40.0, 250.0] {
            let start = [500_000.0, 0.0, 0.0];
            let goal = [500_000.0, 0.0, 5_000.0];
            let mut game = LeapGame::new(start, goal, 0.0);
            game.sun_k = 666.0;
            game.sunny_k = 300.0;
            game.capacitor_mj = cap_mj;
            game.rock = Some(([9e9, 0.0, 0.0], 60.0));
            game.others.clear();
            let options = RunOptions::default();
            let mut ctx = ExecContext::new(0.0, &options);
            let res = fly_point_with_leap(&mut game, goal, 500.0, false, &mut ctx).await;
            assert!(
                res.is_ok() && game.engaged.is_empty() && norm(sub(game.position, goal)) <= 700.0,
                "no-shade cap={cap_mj} MJ: expected sublight arrival, got res={res:?}, leaps={}",
                game.engaged.len()
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn leap_near_large_structure_uses_clear_lane_against_walls() {
        let start = [1.0e9, 0.0, 0.0];
        let dest = [1.0e9, 20_000.0, 0.0];
        let creche_bbox = json!({"objects": [{
            "ball_id": "9001",
            "type_name": "Creche 01",
            "gap": 0.0,
            "radius": 47_000.0,
            "boxes": 10
        }]});
        let options = RunOptions::default();

        // 1. Inside bounding sphere (gap <= 0), 200 m outside wall (behind ship), clear lane ahead:
        //    must Leap away cleanly and reach dest.
        let mut outside_clear = LeapGame::new(start, dest, 0.0);
        outside_clear.mock.set_default("list_collision_objects", creche_bbox.clone());
        outside_clear.rock = Some(([1.0e9, -500.0, 0.0], 300.0));
        let mut ctx1 = ExecContext::new(0.0, &options);
        let out1 = fly_point_with_leap(&mut outside_clear, dest, 50.0, true, &mut ctx1)
            .await
            .expect("ship outside structure walls with clear lane must Leap cleanly");
        assert!(
            !outside_clear.engaged.is_empty(),
            "expected Leap engagement outside walls: {out1}"
        );
        assert!(
            norm(sub(outside_clear.position, dest)) <= 100.0,
            "expected arrival at dest, ended at {:?}",
            outside_clear.position
        );

        // 2. Inside bounding sphere, 20 m outside wall so wide look_around is blind; thin probe
        //    reveals wall behind and clear lane ahead -> must Leap away cleanly.
        let mut close_outside = LeapGame::new(start, dest, 0.0);
        close_outside.mock.set_default("list_collision_objects", creche_bbox.clone());
        close_outside.rock = Some(([1.0e9, -320.0, 0.0], 300.0));
        let mut ctx2 = ExecContext::new(0.0, &options);
        let out2 = fly_point_with_leap(&mut close_outside, dest, 50.0, true, &mut ctx2)
            .await
            .expect("ship 20 m outside wall with clear thin lane ahead must Leap cleanly");
        assert!(
            !close_outside.engaged.is_empty(),
            "expected Leap engagement 20 m outside wall: {out2}"
        );
        assert!(
            norm(sub(close_outside.position, dest)) <= 100.0,
            "expected arrival at dest after thin probe, ended at {:?}",
            close_outside.position
        );

        // 3. Inside bounding sphere, between opposing side walls (150 m left and right) with an
        //    opening ahead -> must refuse before moving and suggest the clearest open direction/point.
        let mut between_walls = LeapGame::new(start, dest, 0.0);
        between_walls.mock.set_default("list_collision_objects", creche_bbox.clone());
        between_walls.rubble = vec![
            ([1.0e9 + 250.0, 0.0, 0.0], 100.0),
            ([1.0e9 - 250.0, 0.0, 0.0], 100.0),
        ];
        let mut ctx3 = ExecContext::new(0.0, &options);
        let err3 = fly_point_with_leap(&mut between_walls, dest, 50.0, true, &mut ctx3)
            .await
            .expect_err("ship between opposing walls must refuse Leap");
        let msg3 = format!("{err3:#}");
        assert!(
            msg3.contains("leap_required"),
            "expected leap_required between walls, got: {msg3}"
        );
        assert!(
            msg3.contains("clearest opening is dir [0.00, 1.00, 0.00]")
                && msg3.contains("fly to [1000000000, 1000, 0] first"),
            "enclosed refusal must suggest clearest open direction and waypoint, got: {msg3}"
        );
        assert!(
            between_walls.engaged.is_empty() && between_walls.flown_from.is_empty(),
            "ship between walls must refuse before moving"
        );

        // 4. Outside enclosing walls with a structure arm 800 m on the direct line and clear space
        //    to the side -> must NOT refuse as enclosed; LeapLeg flies aside and Leaps cleanly.
        let mut arm_ahead = LeapGame::new(start, dest, 0.0);
        arm_ahead.mock.set_default("list_collision_objects", creche_bbox.clone());
        arm_ahead.rock = Some(([1.0e9, 900.0, 0.0], 100.0));
        let mut ctx4 = ExecContext::new(0.0, &options);
        let out4 = fly_point_with_leap(&mut arm_ahead, dest, 50.0, true, &mut ctx4)
            .await
            .expect("structure arm 800 m ahead with clear side space must fly aside and Leap");
        assert!(
            !arm_ahead.engaged.is_empty(),
            "expected Leap engagement flying aside of 800 m arm: {out4}"
        );
        assert!(
            norm(sub(arm_ahead.position, dest)) <= 100.0,
            "expected arrival at dest after flying aside of 800 m arm, ended at {:?}",
            arm_ahead.position
        );

        // 4b. Wall covering the entire forward hemisphere (50 m ahead, 350 m radius, > 61 deg
        //     half-angle) with open space behind -> must refuse and suggest an open direction/point.
        let mut wall_hemisphere = LeapGame::new(start, dest, 0.0);
        wall_hemisphere.mock.set_default("list_collision_objects", creche_bbox.clone());
        wall_hemisphere.rubble = vec![([1.0e9, 400.0, 0.0], 350.0)];
        let mut ctx4b = ExecContext::new(0.0, &options);
        let err4b = fly_point_with_leap(&mut wall_hemisphere, dest, 50.0, true, &mut ctx4b)
            .await
            .expect_err("wall blocking entire forward hemisphere must refuse Leap");
        let msg4b = format!("{err4b:#}");
        assert!(
            msg4b.contains("leap_required") && msg4b.contains("clearest opening is dir"),
            "forward-hemisphere block must refuse with leap_required and opening hint, got: {msg4b}"
        );
        assert!(
            wall_hemisphere.engaged.is_empty() && wall_hemisphere.flown_from.is_empty(),
            "forward-hemisphere block must refuse before moving"
        );

        // 5. Inside bounding sphere, far outside all walls (no obstacles anywhere within look
        //    reach, answered free rays on wide and thin looks) -> must Leap away cleanly.
        let mut far_outside = LeapGame::new(start, dest, 0.0);
        far_outside.mock.set_default("list_collision_objects", creche_bbox.clone());
        let mut ctx5 = ExecContext::new(0.0, &options);
        let out5 = fly_point_with_leap(&mut far_outside, dest, 50.0, true, &mut ctx5)
            .await
            .expect("ship far outside structure walls with all rays free must Leap cleanly");
        assert!(
            !far_outside.engaged.is_empty(),
            "expected Leap engagement far outside walls: {out5}"
        );
        assert!(
            norm(sub(far_outside.position, dest)) <= 100.0,
            "expected arrival at dest from far outside walls, ended at {:?}",
            far_outside.position
        );

        // 6. Inside bounding sphere when look_around fails or returns empty looks -> must fail closed.
        let mut failed_look = gmind_client::MockClient::new();
        failed_look.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": start, "speed": 0.0, "max_speed": 61.4}),
        );
        failed_look.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 10, "type_name": "Leap", "online": true},
                {"module_id": 11, "type_name": "Leap Booster", "online": true}
            ]}),
        );
        failed_look.set_default("list_collision_objects", creche_bbox);
        failed_look.set_default("look_around", json!({"looks": []}));
        let mut ctx6 = ExecContext::new(0.0, &options);
        let err6 = fly_point_with_leap(&mut failed_look, dest, 50.0, true, &mut ctx6)
            .await
            .expect_err("empty look_around while gap <= 0 must refuse Leap");
        assert!(
            format!("{err6:#}").contains("leap_required"),
            "expected leap_required on empty look_around, got: {err6:#}"
        );
        assert!(
            failed_look
                .history()
                .iter()
                .all(|c| c.command != "fly_to" && c.command != "activate_module"),
            "empty look_around must refuse before moving"
        );

        // 7. Inside giant hollow bounding sphere (47 km), resting 20 km outside the structure and
        //    Leaping 19.4 km along a diagonal toward a point 500 m before the entrance while
        //    flanking structure walls sit 16-22 deg off-axis at 15-18 km (inside the 28.6 deg
        //    cube-grid cone): must NOT refuse as "inside an enclosing structure" and must Leap to
        //    the entrance cleanly.
        let diag_dir = normalize([0.748, 0.354, -0.562]).unwrap();
        let entrance_pt = add(start, scale(diag_dir, 19_400.0));
        // Flanking walls along cube-grid rays [1, 1, -1]/sqrt(3) (16.1 deg off-axis) and
        // [1, 0, -1]/sqrt(2) (22.0 deg off-axis) at 16 km from start (~4.5-6.2 km sideways of
        // the clear approach line, simulating the Creche hull flanking the entrance).
        let ray_a = normalize([1.0, 1.0, -1.0]).unwrap();
        let ray_b = normalize([1.0, 0.0, -1.0]).unwrap();
        let mut approach_creche = LeapGame::new(start, entrance_pt, 0.0);
        approach_creche.set_leap_speed(4_000.0);
        approach_creche.mock.set_default(
            "list_collision_objects",
            json!({"objects": [{
                "ball_id": "9001",
                "type_name": "Creche 01",
                "gap": 0.0,
                "radius": 47_673.0,
                "boxes": 30,
                "pieces": 30
            }]}),
        );
        approach_creche.rubble = vec![
            (add(start, scale(ray_a, 16_000.0)), 2_000.0),
            (add(start, scale(ray_b, 16_000.0)), 2_000.0),
            (add(start, scale(diag_dir, 20_500.0)), 600.0),
        ];
        let mut ctx7 = ExecContext::new(0.0, &options);
        let out7 = fly_point_with_leap(&mut approach_creche, entrance_pt, 100.0, true, &mut ctx7)
            .await
            .expect("ship 20 km outside hollow structure Leaping to entrance must not be refused as indoors");
        assert!(
            !approach_creche.engaged.is_empty(),
            "expected Leap engagement toward structure entrance: {out7}"
        );
        assert!(
            norm(sub(approach_creche.position, entrance_pt)) <= 200.0,
            "expected arrival 500 m before entrance, ended {:.0} m off",
            norm(sub(approach_creche.position, entrance_pt))
        );
    }

    #[tokio::test(start_paused = true)]
    async fn slow_leap_release_is_measured_and_short_travel_uses_engines() {
        // Proof for #75: ship with released_s = 2.5 s and 10.9 s coasting time traveling to a
        // target 5 km away arrives with at most one Leap past it, records the measured release
        // delay in Kept, and flies a second 5 km hop purely on engines.
        for (tag, leap_mps) in [("fast_leap", 7_000.0), ("heavy_ship_leap", 3_300.0)] {
            let start = [500_000.0, 0.0, 0.0];
            let target = [500_000.0, 0.0, 5_000.0];
            let mut game = LeapGame::new(start, target, 0.0);
            game.sunny_k = 100.0;
            game.sun_k = 100.0;
            game.mass_kg = 10.9 / 2.1e-6;
            game.released_s = 2.5;
            game.set_leap_speed(leap_mps);

            let options = RunOptions::default();
            let mut ctx = ExecContext::new(0.0, &options);
            travel_point_fast(&mut game, target, 200.0, &mut ctx)
                .await
                .unwrap_or_else(|e| panic!("{tag}: first 5 km travel failed: {e:#}"));
            assert!(
                norm(sub(game.position, target)) <= 250.0,
                "{tag}: did not arrive at 5 km target, pos={:?}",
                game.position
            );
            assert_eq!(
                game.engaged.len(),
                1,
                "{tag}: expected 1 Leap past target before measuring slow release, got {} ({:?})",
                game.engaged.len(),
                game.engaged
            );
            let measured = game
                .kept()
                .and_then(|k| k.leap_release_s.as_ref().map(|(_, s)| *s))
                .expect("slow release delay must be measured and saved in Kept");
            assert!(
                (2.0..=3.5).contains(&measured),
                "{tag}: measured release delay {measured:.2} s outside expected 2.0..=3.5 s range"
            );

            // Second 5 km travel on the same ship now knows its release delay and flies on engines
            // with zero Leaps.
            let leaps_before = game.engaged.len();
            let next_target = [500_000.0, 0.0, 10_000.0];
            let mut ctx2 = ExecContext::new(0.0, &options);
            travel_point_fast(&mut game, next_target, 200.0, &mut ctx2)
                .await
                .unwrap_or_else(|e| panic!("{tag}: second 5 km travel failed: {e:#}"));
            assert!(
                norm(sub(game.position, next_target)) <= 250.0,
                "{tag}: did not arrive at second 5 km target, pos={:?}",
                game.position
            );
            assert_eq!(
                game.engaged.len(),
                leaps_before,
                "{tag}: second 5 km hop must fly on engines once release delay is known"
            );
        }

        // With a normal 0.12 s release delay, a 20 km travel Leaps cleanly and does not inflate
        // the ship's release delay above RELEASE_DELAY_S.
        let start = [500_000.0, 0.0, 0.0];
        let target = [500_000.0, 0.0, 20_000.0];
        let mut fast = LeapGame::new(start, target, 0.0);
        fast.sunny_k = 100.0;
        fast.sun_k = 100.0;
        fast.released_s = 0.12;
        let options = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &options);
        travel(&mut fast, &spot(target), 200.0, None, None, &mut ctx)
            .await
            .expect("normal 0.12 s release travel must succeed");
        assert!(norm(sub(fast.position, target)) <= 250.0);
        assert_eq!(fast.engaged.len(), 1, "20 km travel with 0.12 s release should use 1 Leap");
        let delay = leap_release_delay_s(&mut fast, Some("self-1"));
        assert!(
            delay <= 0.25,
            "0.12 s release must not inflate release delay estimate, got {delay:.2} s"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn close_arm_ahead_does_not_collide_while_turning_for_leap() {
        let start = [1.0e9, 0.0, 0.0];
        let dest = [1.0e9, 20_000.0, 0.0];
        let creche_bbox = json!({"objects": [{
            "ball_id": "9001",
            "type_name": "Creche 01",
            "gap": 0.0,
            "radius": 47_000.0,
            "boxes": 10
        }]});
        let options = RunOptions::default();

        for (with_bbox, require_leap) in [(true, false), (true, true), (false, false), (false, true)] {
            for radius in [60.0_f64, 200.0, 600.0] {
                for off_deg in [0.0_f64, 45.0, 90.0] {
                    let mut game = LeapGame::new(start, dest, off_deg);
                    if with_bbox {
                        game.mock.set_default("list_collision_objects", creche_bbox.clone());
                    }
                    game.rock = Some(([1.0e9, radius + 30.0, 0.0], radius));
                    let mut ctx = ExecContext::new(0.0, &options);
                    let res = fly_point_with_leap(&mut game, dest, 50.0, require_leap, &mut ctx).await;
                    match res {
                        Ok(_) => {
                            assert!(
                                norm(sub(game.position, dest)) <= 250.0,
                                "bbox={with_bbox} leap={require_leap} r={radius} off={off_deg}: did not reach dest, pos={:?}",
                                game.position
                            );
                        }
                        Err(_) => {
                            assert!(
                                game.engaged.is_empty() && game.flown_from.is_empty(),
                                "bbox={with_bbox} leap={require_leap} r={radius} off={off_deg}: refused only after moving (flown={:?})",
                                game.flown_from
                            );
                        }
                    }
                }
            }
        }

        // Completely boxed in within 30 m on all 6 cardinal sides: refuses before moving.
        let mut boxed = LeapGame::new(start, dest, 0.0);
        boxed.rubble = vec![
            ([1.0e9, 90.0, 0.0], 60.0),
            ([1.0e9, -90.0, 0.0], 60.0),
            ([1.0e9 + 90.0, 0.0, 0.0], 60.0),
            ([1.0e9 - 90.0, 0.0, 0.0], 60.0),
            ([1.0e9, 0.0, 90.0], 60.0),
            ([1.0e9, 0.0, -90.0], 60.0),
        ];
        let mut ctx_box = ExecContext::new(0.0, &options);
        let err_box = fly_point_with_leap(&mut boxed, dest, 50.0, false, &mut ctx_box)
            .await
            .expect_err("ship boxed in on all sides within 30 m must refuse before moving");
        assert!(
            boxed.engaged.is_empty() && boxed.flown_from.is_empty(),
            "boxed-in ship must refuse before moving (err={err_box:#}, flown={:?})",
            boxed.flown_from
        );
    }

    #[tokio::test(start_paused = true)]
    async fn multi_leap_ship_with_little_charge_waits_for_full_drain_and_reaches_goal() {
        // Proof for #90: a ship with 9 online Leaps (18 MW drain) and little starting charge
        // (60 MJ) flying 40 km waits until its capacitor covers the whole Leap at 18 MW drain
        // (~132-141 MJ, not 42 MJ) before Leaping, never drains dry mid-Leap, and ends within
        // reach of its goal in one Leap.
        let start = [500_000.0, 0.0, 0.0];
        let target = [500_000.0, 0.0, 40_000.0];
        let mut game = LeapGame::new(start, target, 0.0);
        game.sunny_k = 100.0;
        game.sun_k = 100.0;
        game.capacitor_mj = 60.0;
        game.leap_drain_mw = ghost_world::leap::leaps_drain_mw(9);
        // Match the ~1.4 s release delay of 9 online Leaps so LeapLeg's pre-measurement estimate
        // (estimate_release_delay_s(9) = 1.39 s) releases right onto the 40 km goal in one Leap.
        game.released_s = 1.4;
        // 9 online Leaps with no booster links reported so trim_extra_online_leaps leaves all 9 on.
        let mut mods = game.fitted();
        for id in 901..=908 {
            mods.push(json!({"module_id": id, "type_name": "Leap", "online": true}));
        }
        game.mock.set_default("list_modules", json!({"modules": mods}));
        game.mock.set_default("list_module_links", json!({"modules": []}));

        let options = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &options);
        travel(&mut game, &spot(target), 200.0, None, None, &mut ctx)
            .await
            .expect("9-Leap ship with 60 MJ starting charge must recharge and reach 40 km goal");

        assert!(
            norm(sub(game.position, target)) <= 250.0,
            "ship did not arrive within reach of goal: pos={:?}",
            game.position
        );
        assert_eq!(
            game.engaged.len(),
            1,
            "must complete the 40 km hop in one Leap without running out of capacitor: {:?}",
            game.engaged
        );
        assert!(
            game.engaged[0].0 >= 20.0,
            "must wait to recharge for 18 MW drain before engaging Leap (engaged at {:.1} s)",
            game.engaged[0].0
        );
        assert!(
            game.capacitor_mj > 10.0,
            "capacitor must not run empty during the Leap (left {:.1} MJ)",
            game.capacitor_mj
        );
    }

    #[tokio::test(start_paused = true)]
    async fn close_and_narrow_arms_at_53_to_63m_and_non_grid_headings_never_touch() {
        // Proof for #109 + #110: arms of radius 10..600 m, 20..75 m ahead (including the 53..63 m
        // band and narrow 10..25 m arms sitting between the 26 thin rays), 0..60 deg off the line,
        // nose 0..180 deg off in non-45 deg steps: every flight arrives without touching the arm
        // or refuses before moving.
        let start = [1.0e9, 0.0, 0.0];
        let dest = [1.0e9, 20_000.0, 0.0];
        let options = RunOptions::default();

        for radius in [10.0_f64, 25.0, 60.0, 200.0, 600.0] {
            for gap_m in [20.0_f64, 35.0, 50.0, 55.0, 60.0, 63.0, 75.0] {
                for arm_deg in [0.0_f64, 30.0, 60.0] {
                    let rad = arm_deg.to_radians();
                    let dist_c = radius + gap_m;
                    let arm_pos = [
                        start[0] + dist_c * rad.sin(),
                        start[1] + dist_c * rad.cos(),
                        start[2],
                    ];
                    for nose_deg in [0.0_f64, 22.0, 70.0, 115.0, 160.0] {
                        let mut game = LeapGame::new(start, dest, nose_deg);
                        game.rubble = vec![(arm_pos, radius)];
                        let mut ctx = ExecContext::new(0.0, &options);
                        let res = fly_point_with_leap(&mut game, dest, 50.0, false, &mut ctx).await;
                        match res {
                            Ok(_) => {
                                assert!(
                                    norm(sub(game.position, dest)) <= 200.0,
                                    "r={radius} gap={gap_m} arm={arm_deg} nose={nose_deg}: did not reach dest, pos={:?}",
                                    game.position
                                );
                            }
                            Err(_) => {
                                assert!(
                                    game.engaged.is_empty() && game.flown_from.is_empty(),
                                    "r={radius} gap={gap_m} arm={arm_deg} nose={nose_deg}: refused only after moving"
                                );
                            }
                        }
                    }
                }
            }
        }

        // Per-leg backoff reset: after moving > 500 m from a prior backoff spot, a second close
        // obstacle on a later leg can also back off cleanly instead of refusing mid-journey.
        let mut backed_off = Some(start);
        let far_leg_start = [1.0e9, 10_000.0, 0.0];
        let far_leg_dest = [1.0e9, 30_000.0, 0.0];
        let mut game2 = LeapGame::new(far_leg_start, far_leg_dest, 22.0);
        game2.rubble = vec![([1.0e9, 10_035.0, 0.0], 10.0)];
        let mut ctx2 = ExecContext::new(0.0, &options);
        let snap2 = ctx2.read(&mut game2).await.unwrap();
        let clearance = clear_close_obstacle_before_leap(
            &mut game2,
            &snap2,
            far_leg_start,
            far_leg_dest,
            &mut backed_off,
            &mut ctx2,
        )
        .await
        .unwrap();
        assert!(
            matches!(clearance, CloseLeapClearance::BackedOff),
            "second close obstacle > 500 m from prior backoff must back off cleanly"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn shade_beyond_travel_max_is_reached_in_legs() {
        let here = [500_000.0, 0.0, 0.0];
        let rock = [here[0] + 2_500_000.0, 0.0, 0.0];
        let shade = [rock[0] + 300.0, 0.0, 0.0];
        let mut game = LeapGame::with_small_rock();
        (game.rock, game.rock_hull, game.sunny_k) = (Some(([here[0], 0.0, 9e9], 60.0)), None, 200.0);
        game.sun_k = 250.0;
        (game.leap_mps, game.capacitor_mj, game.capacitor_capacity_mj) = (7_000.0, 1_000.0, 1_000.0);
        game.may_wait_s *= 4.0;
        game.others.push(("hidden", rock, 200.0));

        let mut atlas = ghost_world::atlas::Atlas::default();
        atlas.system_mut(game.system_id()).record_verified_shade(
            serde_json::from_value(json!({"point": shade, "external_k": 2.7, "verified_ms": 1})).unwrap(),
        );
        let opts = RunOptions { atlas: Some(atlas), ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let found = crate::exec::shade::seek_shade(&mut game, None, None, &mut ctx).await.unwrap();
        assert_eq!(found["shaded"], json!(true), "{found}");
        assert!(game.shaded(), "ship did not reach 2,500 km shade: {:?}", game.position);
        assert!(
            norm(sub(game.position, shade)) < 5_000.0,
            "did not reach 2,500 km shade: {:?}",
            game.position
        );
        assert!(
            game.flown_from.len() >= 2,
            "expected multiple legs for 2,500 km shade, got {} flights",
            game.flown_from.len()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn ship_at_490k_in_full_sun_leaps_despite_open_heat_chain() {
        let start = [500_000.0, 0.0, 0.0];
        let target = [668_000.0, 0.0, 0.0];
        let mut game = LeapGame::new(start, target, 0.0);
        game.sun_k = 650.0;
        game.ship.internal_k = 490.0;
        game.capacitor_mj = 200.0;
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let done = travel_point_multihop(&mut game, target, 1_500.0, &mut ctx)
            .await
            .unwrap_or_else(|e| panic!("ship at 490 K in full sun must leap instead of aborting: {e:#}"));
        assert!(
            done["leaps_used"].as_u64().unwrap_or(0) >= 1,
            "expected at least one Leap at 490 K in full sun: {done}"
        );
    }
}
