//! Ways through the inside of structures, planned by the detour hook and flown point by point.
//!
//! The game steers round what it sees from where the ship is, and wanders inside a structure. So the
//! hook is told what stands around the ship and plans the whole way, and the ship keeps close to it.

use crate::exec::ExecContext;
use crate::exec::flight::{fly_point_guarded, steer_to_object, wait_for_flight_unsuppressed};
use crate::exec::leap::coast_tau_s;
use crate::exec::nav::{
    DetourQuery, DetourReply, NoWay, ObstacleBall, Surroundings, WaypointDetourHook,
    check_far_point, choose_flight, choose_way_now, ensure_within_travel, fly_point, keep_off_star, leap_figures,
    order_flight,
};
use crate::exec::pace::{Patience, SOON, arrival_due, coast_due, up_to};
use crate::resolve::{centre_told, parse_vec3, place_told};
use crate::safety::SafetySnapshot;
use anyhow::{Context, Result, bail};
use ghost_world::leap::Stretch;
use ghost_world::safety_filter::point_to_segment_distance;
use ghost_world::shadow::{SHIP_REACH_M, ShadowScene, WayClearance};
use ghost_world::shapes::{Hull, Vec3, add, dot, norm, normalize, scale, sub};
use gmind_client::{GhostClient, MAX_BATCH_CALLS, rate_limit_wait};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Duration;
use tokio::time::Instant;

/// How often to plan a way before giving it up. A ship that missed a point has to plan again.
const ROUTE_TRIES: usize = 3;
/// Maximum in-flight replans triggered by drifting obstacles before giving up.
const MAX_OBSTACLE_REPLANS: usize = 3;
/// How often a ship may circle points in one flight, whichever they are. The same point counts up to `ROUTE_TRIES`.
const MAX_CIRCLED: usize = 12;
/// How often to plan the corners of a way that also leads over open space, where the ship plans again after each Leap.
const CORNER_PLANS: usize = 8;
/// Include floating obstacle balls within this surface distance of the ship at query time.
const NEAR_SHIP_BALL_M: f64 = 1_000.0;
/// Include floating obstacle balls within this surface distance of the planned segment.
const NEAR_WAY_BALL_M: f64 = 500.0;
/// Maximum floating balls resolved via `get_direction` per detour query.
const MAX_FLOATING_BALLS: usize = 32;
/// Maximum nearby collision objects given world positions in `attach_nearby_obstacle_positions`.
const MAX_OBSTACLE_POS_ATTACH: usize = 48;
/// Extra lateral clearance beyond `ship_radius_m + ball.radius_m` when checking for drifting balls.
const DRIFT_CLEARANCE_MARGIN_M: f64 = 10.0;
/// Minimum centre displacement before a previously planned ball counts as having drifted.
const DRIFT_MOVE_TRIGGER_M: f64 = 5.0;
/// Minimum cadence between `list_nearby` checks for newly drifted obstacles during a planned leg.
const DRIFT_CHECK_INTERVAL: Duration = Duration::from_secs(3);
/// Minimum floor between obstacle rechecks even when an `object_added` event or side ship is near.
const DRIFT_MIN_RECHECK: Duration = Duration::from_millis(750);
/// Turning at a point any earlier cuts the corner, and a planned way keeps only some metres off the walls.
const TURN_M: f64 = 18.0;
/// Game `fly_to` begins braking once remaining distance drops below `speed * LIVE_BRAKE_LEAD_S`.
const LIVE_BRAKE_LEAD_S: f64 = 1.8;
/// Earlier waypoint switch on gentle bends (<= 25 deg) so sublight flight stays smooth instead of
/// crawling down to a stop at every straight-corridor waypoint.
const TURN_GENTLE_M: f64 = 100.0;
const GENTLE_TURN_COS: f64 = 0.90;
/// Collinear pruning thresholds for intermediate waypoints on a straight corridor (< 10 deg, <= 25 m).
const COLLINEAR_COS: f64 = 0.985;
const COLLINEAR_OFFSET_M: f64 = 25.0;
const END_M: f64 = 40.0;
/// How closely a way is searched for shade.
const SHADE_STEP_M: f64 = 50.0;
/// How much of a way is searched: the game lists the solid things this far around the ship.
const SHADE_WITHIN_M: f64 = gmind_spec::solids::REACH_M;
/// Conservative sunlit length (m) when a blocked straight way has no clear passage within reach.
const SHUT_WAY_SUNLIT_M: f64 = 100_000.0;
/// Farther than this from a point, a wall may stand in front of the next one.
pub const MISSED_M: f64 = 75.0;
const BACK_OFF_M: f64 = 250.0;
/// What the hook says of a ship that stands closer to a wall than its radius and the margin, as after a merge.
const START_SHUT: &str = "start inside obstacle margin";
/// How far such a ship moves at a time before it asks again. The game brakes so early that it stays slow on these.
const CLEAR_STEPS_M: [f64; 3] = [10.0, 20.0, 30.0];
/// How much more room a place must have to be worth the move.
const CLEAR_GAIN_M: f64 = 2.0;
/// How near to that place the ship brakes.
const CLEAR_NEAR_M: f64 = 5.0;
/// How many such moves one flight makes.
const MAX_CLEAR_MOVES: usize = 4;
const LOOK_M: f64 = 5_000.0;
/// Clearance beyond an enclosing structure's bounding box when deriving a fallback exit point.
pub const EXIT_CLEARANCE_M: f64 = 2_000.0;
/// How long and how far cached static structure surroundings remain reusable across legs.
const SURROUNDINGS_CACHE_AGE: Duration = Duration::from_secs(300);
const SURROUNDINGS_CACHE_MOVE_M: f64 = 20_000.0;
/// A hook takes seconds to plan through a large structure (hook self-limits at 25 s).
pub const PLAN_TIME: Duration = Duration::from_secs(30);
const AT_REST_MPS: f64 = 2.0;
/// A ship under way that has come no nearer to its point for this long circles it. At the start of a leg it has as
/// long again to turn.
const CIRCLING_AFTER: Duration = Duration::from_secs(5);
/// By how much the distance to a point has to fall below its least value for the ship to have come nearer.
const NEARER_M: f64 = 1.0;
/// An object of more parts than this can have an inside.
const LARGE_PARTS: u64 = 20;
/// So can a wide one of fewer boxes, such as a shipyard, and a ship can stand in it.
const HOLLOW_BOXES: u64 = 4;
const HOLLOW_RADIUS_M: f64 = 100.0;
const HOLLOW_GAP_M: f64 = 500.0;

fn parts(object: &Value) -> u64 {
    ["boxes", "pieces"].iter().filter_map(|part| object[part].as_u64()).sum()
}

/// Whether the hook has to know the shape of an object, because the ship may have to fly through it.
pub(crate) fn has_inside(object: &Value) -> bool {
    let is_near_hollow = object["boxes"].as_u64().is_some_and(|boxes| boxes >= HOLLOW_BOXES)
        && object["radius"].as_f64().is_some_and(|radius_m| radius_m >= HOLLOW_RADIUS_M)
        && object["gap"].as_f64().is_some_and(|gap_m| gap_m <= HOLLOW_GAP_M);
    object["type_name"] != "Dungeon Decor" && (parts(object) > LARGE_PARTS || is_near_hollow)
}

/// Cached collision surroundings sampled at `sampled_at`, translated on demand as the ship moves.
#[derive(Clone)]
pub struct CachedSurroundings {
    pub solar_system_id: u64,
    pub sampled_at: Vec3,
    pub sampled_time: Instant,
    pub surroundings: Surroundings,
    pub enclosing_only: bool,
}

/// Flies to a point as a `flight` step does. Where walls stand between, it goes round them: the whole way by the hook's
/// plan when a Leap past the walls would cost more than that, and else only up to the last corner, from where a Leap has the
/// way free.
pub async fn fly_to_point(
    client: &mut impl GhostClient,
    point: Vec3,
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    if ctx.options.detour_hook.is_some() {
        let ship = client.call("get_ship_state", json!({})).await?;
        let far_m = parse_vec3(&ship["position"]).map_or(0.0, |here| norm(sub(point, here)));
        // (before it flies round the walls)
        ensure_within_travel(far_m)?;
        let listed = client.call("list_collision_objects", json!({})).await.unwrap_or_default();
        let reach_m = far_m.max(1_000.0);
        if has_walls_within(&listed, reach_m) {
            if far_m < gmind_spec::solids::REACH_M {
                let way = Stretch { walled_m: walled_m(&listed, reach_m), ..Stretch::to_point(far_m, gap_m) };
                if !choose_flight(client, way, point, ctx).await?.is_some_and(|choice| choice.leaps) {
                    return fly_route(client, point, gap_m, ctx).await;
                }
            }
            check_far_point(client, point, ctx).await?;
            if let Flight::NoWay(why) = fly_planned_excluding(client, point, END_M, None, true, ctx).await? {
                return Err(NoWay(why).into());
            }
        }
    }
    fly_point(client, point, gap_m, ctx).await
}

/// Flies to a point near or inside a structure. Goes by the hook's plan when there is a hook and something
/// large around, and leaves the way to [`fly_point`] otherwise. Fails when the hook finds no way.
pub async fn fly_route(
    client: &mut impl GhostClient,
    point: Vec3,
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    if let Ok(snap) = ctx.read(client).await {
        keep_off_star(client, &snap, point, ctx).await?;
    }
    match fly_planned(client, point, gap_m, ctx).await? {
        Flight::Flown(flown) => Ok(flown),
        Flight::Unplanned => fly_point(client, point, gap_m, ctx).await,
        Flight::NoWay(why) => bail!(why),
    }
}

/// Flies straight to the next point of a way that ships have flown before. False when something stands in it.
pub async fn fly_on(
    client: &mut impl GhostClient,
    point: Vec3,
    ctx: &mut ExecContext<'_>,
) -> Result<bool> {
    wait_for_flight_unsuppressed(client, ctx.options).await;
    Ok(fly_straight(client, point, TURN_M, ctx).await? <= MISSED_M)
}

/// Flies to a point inside a structure like [`fly_route`], but leaves the way to the game also when the hook
/// finds none, and never Leaps, because no Leap gets through the walls.
pub async fn fly_by(
    client: &mut impl GhostClient,
    point: Vec3,
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    if !matches!(fly_planned(client, point, gap_m, ctx).await?, Flight::Flown(_)) {
        fly_point_guarded(client, point, gap_m, ctx.baseline_hull_damage, ctx.options).await?;
    }
    Ok(())
}

/// Flies to an object inside a structure: by the hook's plan where there is one, and the rest of the way, or
/// all of it, by the game's own steering.
pub async fn fly_near(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    if let Some(place) = place_of(client, ball_id).await?
        && let Flight::NoWay(why) =
            fly_planned_excluding(client, place, gap_m, Some(ball_id), false, ctx).await?
        && why.contains("missed the way")
        && let Ok(way) = client.call("get_direction", json!({"ball_id": ball_id})).await
        && way["distance"].as_f64().is_some_and(|d| d > gap_m.max(500.0))
    {
        bail!(why);
    }
    steer_to_object(client, ball_id, gap_m, ctx.baseline_hull_damage, ctx.options).await?;
    Ok(())
}

/// Flies round the walls between the ship and an object: by the corners of the hook's plan, with a Leap to one that is
/// far off, up to the last. From there the way to the object is clear, and left to a flight that can Leap and that
/// follows an object under way. Without a wall in between, the ship stays where it is.
pub async fn fly_round_walls(
    client: &mut impl GhostClient,
    ball_id: &str,
    distance_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Flight> {
    if ctx.options.detour_hook.is_none() || !walls_within(client, distance_m).await {
        return Ok(Flight::Unplanned);
    }
    match place_of(client, ball_id).await? {
        Some(place) => fly_planned_excluding(client, place, END_M, Some(ball_id), true, ctx).await,
        None => Ok(Flight::Unplanned),
    }
}

/// Whether a structure with walls to fly round, as a Creche or a shipyard, stands within `reach_m` of the ship.
pub async fn walls_within(client: &mut impl GhostClient, reach_m: f64) -> bool {
    let listed = client.call("list_collision_objects", json!({})).await.unwrap_or_default();
    has_walls_within(&listed, reach_m)
}

/// Pure check on a `list_collision_objects` reply for whether a structure with walls to fly round
/// stands within `reach_m` of the ship.
pub fn has_walls_within(listed: &Value, reach_m: f64) -> bool {
    let mut objects = listed["objects"].as_array().into_iter().flatten();
    objects.any(|object| has_inside(object) && object["gap"].as_f64().is_none_or(|gap_m| gap_m < reach_m))
}

/// How far the engines have to take the ship before the structures that [`has_walls_within`] finds are out of its way: to
/// one and half round it, or out from inside one.
pub fn walled_m(listed: &Value, reach_m: f64) -> f64 {
    let objects = listed["objects"].as_array().into_iter().flatten().filter(|object| has_inside(object));
    objects
        .filter_map(|object| {
            // (one of unknown size may fill the whole way)
            let (gap_m, radius_m) = (object["gap"].as_f64().unwrap_or(0.0), object["radius"].as_f64().unwrap_or(reach_m));
            let out_m = if gap_m > 0.0 { gap_m + std::f64::consts::PI * radius_m } else { radius_m };
            (gap_m < reach_m).then_some(out_m)
        })
        .fold(0.0, f64::max)
}

/// The centre of an object that does not move.
pub async fn place_of(client: &mut impl GhostClient, ball_id: &str) -> Result<Option<Vec3>> {
    let ship = client.call("get_ship_state", json!({})).await?;
    let way = client.call("get_direction", json!({"ball_id": ball_id})).await?;
    Ok(parse_vec3(&ship["position"]).and_then(|here| centre_told(&way, here)))
}

/// What came of a flight by the hook's plan.
pub enum Flight {
    Flown(Value),
    /// There is no hook, nothing large stands around, or the hook knows of nothing in the way.
    Unplanned,
    /// Why the ship did not get there.
    NoWay(String),
}

struct StructureContext {
    ball_id: Option<String>,
    type_name: Option<String>,
    enclosing: bool,
    samples: usize,
}

struct SavedPlan {
    reply: DetourReply,
    balls: Vec<ObstacleBall>,
    ship_radius_m: f64,
    own_ball_id: Option<String>,
}

struct DeferredRoute {
    waypoints: Vec<Vec3>,
    radii_m: Option<Vec<f64>>,
    planned: HashMap<String, Vec3>,
    ship_radius_m: f64,
    own_ball_id: Option<String>,
    leads_on: bool,
}

enum PlanOutcome {
    NoLargeStructure,
    Asked {
        reply: std::result::Result<DetourReply, String>,
        balls: Vec<ObstacleBall>,
        ship_radius_m: f64,
        own_ball_id: Option<String>,
        from: Vec3,
        structure: StructureContext,
        needs_stop: bool,
    },
}

enum WayOutcome {
    Arrived,
    Missed,
    /// The ship is as near to this point as it gets at its speed, and still under way.
    Circling(Vec3),
    ObstacleReplan {
        alert: ObstacleAlert,
        remaining_waypoints: Vec<Vec3>,
        remaining_radii_m: Option<Vec<f64>>,
    },
}

fn has_fresh_surroundings(ctx: &ExecContext<'_>) -> bool {
    let (Some(cached), Some(seen)) = (ctx.cached_surroundings.as_ref(), ctx.seen.as_ref()) else {
        return false;
    };
    let Some(here) = seen.position else { return false };
    !cached.enclosing_only
        && cached.sampled_time.elapsed() <= SURROUNDINGS_CACHE_AGE
        && cached.solar_system_id == seen.solar_system_id
        && norm(sub(here, cached.sampled_at)) <= SURROUNDINGS_CACHE_MOVE_M
}

pub async fn fly_planned(
    client: &mut impl GhostClient,
    point: Vec3,
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Flight> {
    fly_planned_excluding(client, point, gap_m, None, false, ctx).await
}

async fn fly_planned_excluding(
    client: &mut impl GhostClient,
    point: Vec3,
    gap_m: f64,
    exclude_ball_id: Option<&str>,
    corners_only: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<Flight> {
    wait_for_flight_unsuppressed(client, ctx.options).await;
    let Some(hook) = ctx.options.detour_hook.as_ref() else {
        return Ok(Flight::Unplanned);
    };
    let mut plans = 0usize;
    let mut missed = 0usize;
    let mut replans = 0usize;
    let mut clear_moves = 0usize;
    let mut circled: Vec<Vec3> = Vec::new();
    let mut prefer_saved = true;
    let mut in_flight_alert: Option<ObstacleAlert> = None;
    let mut resume_route: Option<DeferredRoute> = None;
    loop {
        plans += 1;
        // A ship that missed the way looks round again, which also renews what the hook keeps.
        let mut active_alert = in_flight_alert.take();
        let pending_resume = resume_route.take();
        let saved = if prefer_saved {
            plan_saved(client, hook, point, exclude_ball_id, active_alert.as_mut(), ctx).await?
        } else {
            None
        };
        if saved.is_none() && active_alert.is_some_and(|a| a.needs_brake) {
            come_to_rest(client, ctx).await?;
        }
        let in_flight_no_brake = active_alert.filter(|a| !a.needs_brake);
        let (
            mut waypoints,
            mut radii_m,
            planned_balls,
            ship_radius_m,
            own_ball_id,
            route_enclosing,
            resumed,
            prev_leads_on,
        ) = match saved {
            Some(SavedPlan {
                reply: DetourReply::RockPath { waypoints, turn_radii_m },
                balls,
                ship_radius_m,
                own_ball_id,
            }) if !waypoints.is_empty() => {
                if in_flight_no_brake.is_some() {
                    replans += 1;
                    if replans > MAX_OBSTACLE_REPLANS {
                        return Ok(Flight::NoWay(format!(
                            "drifting obstacle blocked planned route {replans} times"
                        )));
                    }
                }
                let planned = balls
                    .iter()
                    .filter_map(|b| Some((b.ball_id.clone()?, b.center)))
                    .collect();
                (waypoints, turn_radii_m, planned, ship_radius_m, own_ball_id, true, false, false)
            }
            _ if in_flight_no_brake.is_some() && !has_fresh_surroundings(ctx) => {
                let Some(prev) = pending_resume else {
                    return Ok(Flight::NoWay(
                        "drifting obstacle blocked planned route with no remaining way".into(),
                    ));
                };
                (
                    prev.waypoints,
                    prev.radii_m,
                    prev.planned,
                    prev.ship_radius_m,
                    prev.own_ball_id,
                    false,
                    true,
                    prev.leads_on,
                )
            }
            _ => match plan(client, hook, point, exclude_ball_id, in_flight_no_brake, ctx).await? {
                PlanOutcome::NoLargeStructure if in_flight_no_brake.is_some() => {
                    if let Some(prev) = pending_resume {
                        (
                            prev.waypoints,
                            prev.radii_m,
                            prev.planned,
                            prev.ship_radius_m,
                            prev.own_ball_id,
                            false,
                            true,
                            prev.leads_on,
                        )
                    } else {
                        return Ok(Flight::Unplanned);
                    }
                }
                PlanOutcome::NoLargeStructure => return Ok(Flight::Unplanned),
                PlanOutcome::Asked { reply, balls, ship_radius_m, own_ball_id, from, structure, needs_stop } => {
                    if needs_stop {
                        come_to_rest(client, ctx).await?;
                        prefer_saved = true;
                        continue;
                    }
                    match reply {
                        Ok(DetourReply::RockPath { waypoints, turn_radii_m })
                            if !waypoints.is_empty() =>
                        {
                            if in_flight_no_brake.is_some() {
                                replans += 1;
                                if replans > MAX_OBSTACLE_REPLANS {
                                    return Ok(Flight::NoWay(format!(
                                        "drifting obstacle blocked planned route {replans} times"
                                    )));
                                }
                            }
                            let planned = balls
                                .iter()
                                .filter_map(|b| Some((b.ball_id.clone()?, b.center)))
                                .collect();
                            (
                                waypoints,
                                turn_radii_m,
                                planned,
                                ship_radius_m,
                                own_ball_id,
                                structure.enclosing,
                                false,
                                false,
                            )
                        }
                        _ if in_flight_no_brake.is_some() => {
                            let Some(prev) = pending_resume else {
                                return Ok(Flight::NoWay(
                                    "drifting obstacle replan returned no way".into(),
                                ));
                            };
                            (
                                prev.waypoints,
                                prev.radii_m,
                                prev.planned,
                                prev.ship_radius_m,
                                prev.own_ball_id,
                                false,
                                true,
                                prev.leads_on,
                            )
                        }
                        Ok(DetourReply::Shut { reason }) => {
                            let why = match reason.as_deref().filter(|r| !r.is_empty()) {
                                Some(r) => format!("no way through the structure to {point:?}: {r}"),
                                None => format!("no way through the structure to {point:?}"),
                            };
                            let is_too_close = reason.as_deref().is_some_and(|r| r.contains(START_SHUT));
                            let clearer = if is_too_close && clear_moves < MAX_CLEAR_MOVES {
                                find_clearer_place(client, ship_radius_m, ctx).await?
                            } else {
                                None
                            };
                            log_plan_fallback(
                                ctx,
                                "shut",
                                reason.as_deref().unwrap_or("detour hook found no way"),
                                if clearer.is_some() { "move_clear" } else { "no_way" },
                                &structure,
                                balls.len(),
                                from,
                                point,
                            );
                            let Some(place) = clearer else { return Ok(Flight::NoWay(why)) };
                            clear_moves += 1;
                            fly_straight(client, place, CLEAR_NEAR_M, ctx).await?;
                            come_to_rest(client, ctx).await?;
                            continue;
                        }
                        Ok(other) => {
                            let (reply_kind, reason) = match other {
                                DetourReply::Clear => (
                                    "clear",
                                    "detour hook answered clear while inside/beside a large structure",
                                ),
                                DetourReply::UnknownSite => (
                                    "unknown_site",
                                    "detour hook answered unknown_site for structure surroundings",
                                ),
                                DetourReply::LeapVia { .. } => (
                                    "leap_via",
                                    "detour hook answered leap_via inside/beside a large structure",
                                ),
                                DetourReply::RockPath { .. } => (
                                    "empty_rock_path",
                                    "detour hook returned empty waypoints for large structure",
                                ),
                                DetourReply::Shut { .. } => unreachable!(),
                            };
                            log_plan_fallback(
                                ctx,
                                reply_kind,
                                reason,
                                "fallback_game_steering",
                                &structure,
                                balls.len(),
                                from,
                                point,
                            );
                            return Ok(Flight::Unplanned);
                        }
                        Err(why) => {
                            log_plan_fallback(
                                ctx,
                                "error",
                                &why,
                                "no_way",
                                &structure,
                                balls.len(),
                                from,
                                point,
                            );
                            return Ok(Flight::NoWay(why));
                        }
                    }
                }
            },
        };
        let mut leads_on = prev_leads_on;
        if corners_only && !resumed {
            let snap = ctx.read(client).await?;
            let here = snap.position.context("ship position unavailable")?;
            let ship = leap_figures(client, &snap).await;
            let starts = std::iter::once(&here).chain(&waypoints);
            let far = starts.zip(&waypoints).position(|(a, b)| {
                let leg_m = norm(sub(*b, *a));
                let way = Stretch::to_point(leg_m, TURN_M);
                leg_m >= gmind_spec::solids::REACH_M || choose_way_now(&ship, &snap, way, *b, ctx.options).leaps
            });
            let last = waypoints.len() - 1;
            let near = far.unwrap_or(last).min(last);
            leads_on = near < last;
            if leads_on && plans - circled.len() >= CORNER_PLANS {
                return Ok(Flight::NoWay(format!("no way round the walls to {point:?} after {plans} plans")));
            }
            if near == 0 {
                if !leads_on {
                    return Ok(Flight::Unplanned);
                }
                Box::pin(fly_point(client, waypoints[0], TURN_M, ctx)).await?;
                continue;
            }
            waypoints.truncate(near);
            radii_m = radii_m.map(|radii| radii.into_iter().take(near).collect());
        }
        // Pre-departure heat check over the full planned polyline when already in sunlight (or
        // outside an enclosing structure where the route is known sunlit) so infeasible routes
        // fail immediately instead of flying several minutes before SunEdgeGuard turns them back.
        if !resumed
            && !ctx.options.escape_overridden()
            && !ctx.options.is_fleeing
            && !ctx.limits.allow_hot_salved_step
            && let Ok(snap) = ctx.read(client).await
            && let Some(here) = snap.position
        {
            let mut total_route_m = 0.0_f64;
            let mut prev = here;
            for &wp in &waypoints {
                total_route_m += norm(sub(wp, prev));
                prev = wp;
            }
            let dest_is_known_shade = is_known_atlas_shade(
                ctx.options.atlas.as_ref(),
                snap.solar_system_id,
                point,
            );
            let sunlit_k_env = if !snap.is_shaded(ctx.limits.sunlit_k) {
                Some(snap.external_k)
            } else if !route_enclosing && !dest_is_known_shade {
                estimate_sunlit_external_k(&snap, point, ctx.options)
            } else {
                None
            };
            if let Some(sun_k) = sunlit_k_env
                && total_route_m > END_M
            {
                let thermal = crate::safety::read_ship_thermal_model(client, &snap, sun_k).await;
                let cruise = snap.max_speed.unwrap_or(50.0).max(snap.speed).max(25.0);
                if evaluate_sublight_heat_exposure_with_model(
                    total_route_m,
                    snap.internal_k,
                    &thermal,
                    snap.overheat_at_k,
                    snap.heat_grace,
                    snap.heat_triggered,
                    snap.heat_immune,
                    cruise,
                    0,
                )
                .is_some()
                {
                    let salves = crate::safety::count_salves_quick(client).await;
                    let way: Vec<Vec3> = std::iter::once(here).chain(waypoints.iter().copied()).collect();
                    let may_read = snap.is_shaded(ctx.limits.sunlit_k);
                    let sunlit_m = sunlit_part_m(
                        client,
                        Way::Laid(&way),
                        total_route_m,
                        snap.solar_system_id,
                        may_read,
                        ctx.options,
                    )
                    .await;
                    if let Some(mut refusal) = evaluate_sublight_heat_exposure_with_model(
                        sunlit_m,
                        snap.internal_k,
                        &thermal,
                        snap.overheat_at_k,
                        snap.heat_grace,
                        snap.heat_triggered,
                        snap.heat_immune,
                        cruise,
                        salves,
                    ) {
                        let mut cooled_safe = false;
                        if snap.is_shaded(ctx.limits.sunlit_k)
                            && let Some(cool_target_k) = shade_cool_target_for_sublight_leg(
                                sunlit_m,
                                snap.internal_k,
                                snap.external_k,
                                snap.overheat_at_k,
                                snap.heat_grace,
                                snap.heat_triggered,
                                snap.heat_immune,
                                &thermal,
                                cruise,
                                salves,
                            )
                        {
                            crate::exec::nav::cool_at_transit_stop(
                                client,
                                here,
                                cool_target_k,
                                Some(0.0),
                                0.0,
                                ctx,
                            )
                            .await?;
                            let after_cool = ctx.read(client).await?;
                            match evaluate_sublight_heat_exposure_with_model(
                                sunlit_m,
                                after_cool.internal_k,
                                &thermal,
                                after_cool.overheat_at_k,
                                after_cool.heat_grace,
                                after_cool.heat_triggered,
                                after_cool.heat_immune,
                                cruise,
                                salves,
                            ) {
                                None => cooled_safe = true,
                                Some(still_hot) => refusal = still_hot,
                            }
                        }
                        if !cooled_safe {
                            let allow_sunlit_escape_to_shade = !snap.is_shaded(ctx.limits.sunlit_k)
                                && dest_is_known_shade
                                && refusal_survives_to_shade(
                                    &thermal,
                                    snap.internal_k,
                                    snap.heat_grace,
                                    snap.heat_triggered,
                                    snap.overheat_at_k,
                                    refusal.travel_s,
                                    salves,
                                );
                            if !allow_sunlit_escape_to_shade {
                                ctx.options.log_decision(
                                    "route_too_hot",
                                    json!({
                                        "phase": "pre_departure",
                                        "remaining_m": refusal.distance_m.round(),
                                        "cruise_mps": refusal.cruise_mps.round(),
                                        "remaining_s": refusal.travel_s.round(),
                                        "sunlit_k": refusal.sunlit_k_env.round(),
                                        "internal_k": refusal.internal_k.round(),
                                        "peak_k": refusal.peak_k.round(),
                                        "peak_grace": (refusal.peak_grace * 100.0).round() / 100.0,
                                        "overheat_at_k": refusal.overheat_at_k.round(),
                                    }),
                                );
                                return Err(crate::exec::nav::NoWay(
                                    refusal.format_error_with_leap("planned sunlit route", false),
                                )
                                .into());
                            }
                        }
                    }
                }
            }
        }
        let mut watch = ObstacleWatch {
            planned: planned_balls,
            ship_radius_m,
            own_ball_id,
            exclude_ball_id,
            last_checked_at: (!resumed).then(Instant::now),
            defer_until_brake: resumed,
        };
        match fly_way(client, &waypoints, radii_m.as_deref(), gap_m, Some(&mut watch), ctx).await? {
            WayOutcome::Arrived if leads_on => {}
            WayOutcome::Arrived => {
                let flown = json!({"point": point, "plans": plans, "waypoints": waypoints.len()});
                return Ok(Flight::Flown(flown));
            }
            WayOutcome::ObstacleReplan { alert, remaining_waypoints, remaining_radii_m } => {
                if alert.needs_brake {
                    replans += 1;
                    if replans > MAX_OBSTACLE_REPLANS {
                        return Ok(Flight::NoWay(format!(
                            "drifting obstacle blocked planned route {replans} times"
                        )));
                    }
                    come_to_rest(client, ctx).await?;
                    resume_route = None;
                } else {
                    resume_route = Some(DeferredRoute {
                        waypoints: remaining_waypoints,
                        radii_m: remaining_radii_m,
                        planned: watch.planned,
                        ship_radius_m,
                        own_ball_id: watch.own_ball_id,
                        leads_on,
                    });
                    in_flight_alert = Some(alert);
                }
                prefer_saved = true;
            }
            WayOutcome::Missed => {
                missed += 1;
                if missed >= ROUTE_TRIES {
                    break;
                }
                back_off(client, ctx).await?;
                prefer_saved = false;
            }
            WayOutcome::Circling(at) => {
                // The plan from where the ship comes to rest leaves the point out when the next leg is clear from there.
                come_to_rest(client, ctx).await?;
                circled.push(at);
                let times = circled.iter().filter(|past| norm(sub(**past, at)) <= TURN_M).count();
                if times >= ROUTE_TRIES || circled.len() >= MAX_CIRCLED {
                    return Ok(Flight::NoWay(format!(
                        "missed the way to the point: the ship circled {at:?} {times} times, and {} points in all",
                        circled.len()
                    )));
                }
            }
        }
    }
    Ok(Flight::NoWay(format!("missed the way to the point {ROUTE_TRIES} times")))
}

#[allow(clippy::too_many_arguments)]
fn log_plan_fallback(
    ctx: &ExecContext<'_>,
    reply_kind: &str,
    reason: &str,
    action: &str,
    structure: &StructureContext,
    balls_count: usize,
    from: Vec3,
    to: Vec3,
) {
    ctx.options.log_decision(
        "route_plan_fallback",
        json!({
            "reply_kind": reply_kind,
            "reason": reason,
            "action": action,
            "enclosing": structure.enclosing,
            "structure_ball_id": structure.ball_id,
            "structure_type_name": structure.type_name,
            "samples": structure.samples,
            "balls": balls_count,
            "from": from,
            "to": to,
        }),
    );
}

/// The way to `point` through a structure that the hook has kept, without stopping the ship or looking
/// round. `None` when the hook keeps none here, finds no way through what it keeps, or does not know the
/// question. When `watch_obstacle` is set, monitors braking distance while waiting on the hook and
/// brakes only if the ship closes within stopping distance before a plan arrives or if the new way
/// turns sharply.
async fn plan_saved(
    client: &mut impl GhostClient,
    hook: &WaypointDetourHook,
    point: Vec3,
    exclude_ball_id: Option<&str>,
    mut watch_obstacle: Option<&mut ObstacleAlert>,
    ctx: &mut ExecContext<'_>,
) -> Result<Option<SavedPlan>> {
    let mut has_stopped = false;
    loop {
        let ship = client.call("get_ship_state", json!({})).await?;
        let Some(from) = parse_vec3(&ship["position"]) else { return Ok(None) };
        let own_ball_id = ball_id_str(&ship["ball_id"]);
        let balls = collect_nearby_floating_balls(
            client,
            from,
            point,
            own_ball_id.as_deref(),
            exclude_ball_id,
            None,
        )
        .await;
        let query = DetourQuery {
            saved_site: true,
            balls: balls.clone(),
            ..query_from(&ship, from, point)
        };
        let ship_radius_m = query.ship_radius_m;
        let (reply, braked, looked) =
            ask(client, hook, &query, watch_obstacle.as_deref().copied(), ctx).await?;
        if braked
            && let Some(alert) = watch_obstacle.as_deref_mut()
        {
            alert.needs_brake = true;
        }
        let first = match &reply {
            Ok(DetourReply::RockPath { waypoints, .. }) => waypoints.first().copied(),
            _ => None,
        };
        let Some(first) = first else { return Ok(None) };
        if braked && !has_stopped {
            come_to_rest(client, ctx).await?;
            has_stopped = true;
            watch_obstacle = None;
            continue;
        }
        let cur_from = if looked {
            ctx.seen.as_ref().and_then(|s| s.position).unwrap_or(from)
        } else {
            from
        };
        // A ship that is fast in another direction drifts off the way, and into a wall.
        if !has_stopped
            && let Some(velocity) = parse_vec3(&ship["velocity"])
            && norm(velocity) > AT_REST_MPS
            && !is_gentle_turn(velocity, sub(first, cur_from))
        {
            come_to_rest(client, ctx).await?;
            has_stopped = true;
            watch_obstacle = None;
            continue;
        }
        if let Some(seen) = ctx.seen.as_mut() {
            seen.position = Some(cur_from);
        }
        return Ok(reply.ok().map(|reply| SavedPlan { reply, balls, ship_radius_m, own_ball_id }));
    }
}

fn is_gentle_turn(along: Vec3, next: Vec3) -> bool {
    matches!((normalize(along), normalize(next)), (Some(a), Some(b)) if dot(a, b) >= GENTLE_TURN_COS)
}

/// What the hook answers about the way to `point`, or why it does not. `NoLargeStructure` when nothing
/// large stands around the ship.
async fn plan(
    client: &mut impl GhostClient,
    hook: &WaypointDetourHook,
    point: Vec3,
    exclude_ball_id: Option<&str>,
    watch_obstacle: Option<ObstacleAlert>,
    ctx: &mut ExecContext<'_>,
) -> Result<PlanOutcome> {
    let Some((ship, surroundings)) = surroundings(client, ctx).await? else {
        return Ok(PlanOutcome::NoLargeStructure);
    };
    let from = parse_vec3(&ship["position"]).context("ship position unavailable")?;
    let own_ball_id = ball_id_str(&ship["ball_id"]);
    let structure = summarize_structure(&surroundings);
    let balls = collect_nearby_floating_balls(
        client,
        from,
        point,
        own_ball_id.as_deref(),
        exclude_ball_id,
        Some(&surroundings.objects),
    )
    .await;
    let query = DetourQuery {
        surroundings: Some(surroundings),
        balls: balls.clone(),
        ..query_from(&ship, from, point)
    };
    let ship_radius_m = query.ship_radius_m;
    let (reply, braked, looked) = ask(client, hook, &query, watch_obstacle, ctx).await?;
    let cur_from = if looked {
        ctx.seen.as_ref().and_then(|s| s.position).unwrap_or(from)
    } else {
        from
    };
    let sharp_turn = if watch_obstacle.is_some()
        && let Ok(DetourReply::RockPath { waypoints, .. }) = &reply
        && let Some(&first) = waypoints.first()
        && let Some(velocity) = parse_vec3(&ship["velocity"])
        && norm(velocity) > AT_REST_MPS
    {
        !is_gentle_turn(velocity, sub(first, cur_from))
    } else {
        false
    };
    if let Some(seen) = ctx.seen.as_mut() {
        seen.position = Some(cur_from);
    }
    Ok(PlanOutcome::Asked {
        reply,
        balls,
        ship_radius_m,
        own_ball_id,
        from: cur_from,
        structure,
        needs_stop: braked || sharp_turn,
    })
}

fn summarize_structure(surroundings: &Surroundings) -> StructureContext {
    let enclosing_obj = surroundings.objects.iter().find(|o| {
        has_inside(o) && !o["gap"].as_f64().is_some_and(|g| g > 0.0)
    });
    let primary = enclosing_obj.or_else(|| surroundings.objects.iter().find(|o| has_inside(o)));
    StructureContext {
        ball_id: primary.and_then(|o| ball_id_str(&o["ball_id"])),
        type_name: primary.and_then(|o| o["type_name"].as_str().map(str::to_owned)),
        enclosing: enclosing_obj.is_some(),
        samples: surroundings.samples.len(),
    }
}

fn query_from(ship: &Value, from: Vec3, to: Vec3) -> DetourQuery {
    DetourQuery {
        solar_system_id: ship["solar_system_id"].as_u64().unwrap_or(0),
        from,
        to,
        ship_radius_m: ship["radius"].as_f64().unwrap_or(30.0),
        surroundings: None,
        saved_site: false,
        balls: Vec::new(),
    }
}

/// Asks the hook, and goes on watching over the ship while it plans. When `watch_obstacle` is set
/// (planning in flight for a distant obstacle ahead), sends `stop` if the ship closes within its
/// braking distance before a plan arrives. Returns `(reply, braked, looked)`.
async fn ask(
    client: &mut impl GhostClient,
    hook: &WaypointDetourHook,
    query: &DetourQuery,
    watch_obstacle: Option<ObstacleAlert>,
    ctx: &mut ExecContext<'_>,
) -> Result<(std::result::Result<DetourReply, String>, bool, bool)> {
    let hook = hook.clone().with_timeout(PLAN_TIME);
    let mut answer = std::pin::pin!(hook.query(query));
    let mut braked = false;
    let mut looked = false;
    loop {
        if let Ok(reply) = tokio::time::timeout(Duration::from_secs(1), &mut answer).await {
            return Ok((
                reply.map_err(|err| format!("planning a way through the structure: {err:#}")),
                braked,
                looked,
            ));
        }
        let snap = ctx.look(client, "planning a way").await?;
        looked = true;
        if !braked
            && let Some(alert) = watch_obstacle
            && let Some(here) = snap.position
        {
            let dist_m = (norm(sub(alert.center, here)) - alert.radius_m).max(0.0);
            let brake_m = obstacle_braking_distance_m(snap.speed, alert.tau_s, alert.ship_radius_m);
            if dist_m <= brake_m {
                let _ = client.call("stop", json!({})).await;
                braked = true;
            }
        }
    }
}

/// Stops the ship and waits until it rests.
pub async fn come_to_rest(client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<SafetySnapshot> {
    let snap = ctx.look(client, "coming to rest").await?;
    if snap.speed <= AT_REST_MPS {
        return Ok(snap);
    }
    let _ = client.call("stop", json!({})).await;
    coast_down(client, AT_REST_MPS, ctx).await
}

/// Waits until a ship that coasts has slowed down to `to_mps`.
pub async fn coast_down(
    client: &mut impl GhostClient,
    to_mps: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<SafetySnapshot> {
    let poll = ctx.options.poll_interval;
    let tau_s = coast_tau_s(client).await;
    let mut patience = None;
    loop {
        let snap = ctx.look(client, "slowing down").await?;
        if snap.speed <= to_mps {
            return Ok(snap);
        }
        let slowing = coast_due(snap.speed, to_mps, tau_s, Duration::MAX);
        // A ship that comes out of a Leap needs longer than one that was under way at sublight speed.
        let patience = patience.get_or_insert_with(|| Patience::new(15, up_to(slowing / 10, poll).max(poll)));
        if !patience.wait(client, &["came_to_rest"], slowing.min(poll)).await {
            bail!("the ship does not slow down: {:.0} m/s", snap.speed);
        }
    }
}

/// What the game tells about the objects in reach, with a sample of every large one that shows how it is
/// turned, and the state of the ship they are seen from, at rest. `None` when there is no large one.
pub async fn surroundings(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
) -> Result<Option<(Value, Surroundings)>> {
    surroundings_inner(client, ctx, false).await
}

/// Like [`surroundings`], but only fetches `get_collision_shapes` for large structures that enclose
/// the ship (`gap <= 0` or missing), avoiding minutes of rate-limited shape reads on nearby
/// non-enclosing assemblies and docks when identifying a creche hull.
pub async fn surroundings_enclosing(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
) -> Result<Option<(Value, Surroundings)>> {
    surroundings_inner(client, ctx, true).await
}

async fn surroundings_inner(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
    enclosing_only: bool,
) -> Result<Option<(Value, Surroundings)>> {
    if let Some(cached) = ctx.cached_surroundings.clone()
        && cached.sampled_time.elapsed() <= SURROUNDINGS_CACHE_AGE
        && (!cached.enclosing_only || enclosing_only)
    {
        let ship = client.call("get_ship_state", json!({})).await?;
        let sys = ship["solar_system_id"].as_u64().unwrap_or(0);
        if sys == cached.solar_system_id
            && let Some(here) = parse_vec3(&ship["position"])
            && norm(sub(here, cached.sampled_at)) <= SURROUNDINGS_CACHE_MOVE_M
        {
            let shifted = translate_surroundings(&cached.surroundings, sub(cached.sampled_at, here));
            return Ok(Some((ship, shifted)));
        }
    }
    come_to_rest(client, ctx).await?;
    let listed = read_geometry(client, "list_collision_objects", json!({}), ctx).await?;
    let mut objects = listed["objects"].as_array().cloned().unwrap_or_default();
    let mut samples = Vec::new();
    // Loose rocks are listed as one object, which has no way of being turned.
    for large in objects.iter().filter(|o| {
        has_inside(o)
            && (!enclosing_only || !o["gap"].as_f64().is_some_and(|g| g > 0.0))
    }) {
        let args = json!({"ball_id": large["ball_id"], "max_triangles": 100});
        samples.push(read_geometry(client, "get_collision_shapes", args, ctx).await?);
    }
    let ship = client.call("get_ship_state", json!({})).await?;
    if samples.is_empty() {
        return Ok(None);
    }
    // Whenever inside a large structure (including `surroundings_enclosing`), sample any
    // enclosing Dungeon Decor mesh (`gap <= 0`, `triangles > 100`) and attach world positions to
    // nearby interior obstacles (pipes, constructs, shipyard modules) so external detour hooks
    // receive the full interior obstacle set rather than an empty outer shell.
    for decor in objects.iter().filter(|o| {
        o["type_name"] == "Dungeon Decor"
            && !o["gap"].as_f64().is_some_and(|g| g > 0.0)
            && o["triangles"].as_u64().is_some_and(|t| t > 100)
    }) {
        let args = json!({"ball_id": decor["ball_id"], "max_triangles": 100});
        if let Ok(sample) = read_geometry(client, "get_collision_shapes", args, ctx).await {
            samples.push(sample);
        }
    }
    if let Some(here) = parse_vec3(&ship["position"]) {
        attach_nearby_obstacle_positions(client, &mut objects, here).await;
    }
    let around = Surroundings { objects, samples };
    if let Some(sampled_at) = parse_vec3(&ship["position"]) {
        ctx.cached_surroundings = Some(CachedSurroundings {
            solar_system_id: ship["solar_system_id"].as_u64().unwrap_or(0),
            sampled_at,
            sampled_time: Instant::now(),
            surroundings: around.clone(),
            enclosing_only,
        });
    }
    Ok(Some((ship, around)))
}

/// Translates cached ship-relative collision shapes by `shift` (`old_ship_pos - new_ship_pos`).
fn translate_surroundings(around: &Surroundings, shift: Vec3) -> Surroundings {
    if norm(shift) < 1e-6 {
        return around.clone();
    }
    let shift_pt = |val: &mut Value| {
        if let Some(arr) = val.as_array_mut()
            && arr.len() >= 3
            && let (Some(x), Some(y), Some(z)) = (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64())
        {
            arr[0] = json!(x + shift[0]);
            arr[1] = json!(y + shift[1]);
            arr[2] = json!(z + shift[2]);
        }
    };
    let mut samples = around.samples.clone();
    for sample in &mut samples {
        for obj in sample["objects"].as_array_mut().into_iter().flatten() {
            for b in obj["boxes"].as_array_mut().into_iter().flatten() {
                if let Some(center) = b.get_mut(0) {
                    shift_pt(center);
                }
            }
            for s in obj["spheres"].as_array_mut().into_iter().flatten() {
                shift_pt(s);
            }
            for f in obj["faces"].as_array_mut().into_iter().flatten() {
                for pt in f.as_array_mut().into_iter().flatten() {
                    shift_pt(pt);
                }
            }
        }
    }
    Surroundings { objects: around.objects.clone(), samples }
}

/// Derives an exit coordinate strictly outside the world-space axis-aligned bounding box of
/// enclosing structure `hulls`, projecting `EXIT_CLEARANCE_M` beyond the face closest to
/// `ship_pos`. Returns `None` when `hulls` contains no collision primitives.
pub fn derive_exit_point(hulls: &[Hull], ship_pos: Vec3) -> Option<Vec3> {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    let mut expand = |pt: Vec3| {
        for i in 0..3 {
            min[i] = min[i].min(pt[i]);
            max[i] = max[i].max(pt[i]);
        }
    };
    for hull in hulls {
        for b in &hull.boxes {
            for corner in b.corners() {
                expand(corner);
            }
        }
        for s in &hull.spheres {
            let r = s.radius.abs();
            expand([s.center[0] - r, s.center[1] - r, s.center[2] - r]);
            expand([s.center[0] + r, s.center[1] + r, s.center[2] + r]);
        }
        for f in &hull.faces {
            for &corner in &f.corners {
                expand(corner);
            }
        }
    }
    if !min[0].is_finite() || !max[0].is_finite() {
        return None;
    }
    let mut best_dist = f64::INFINITY;
    let mut best_exit = ship_pos;
    for axis in 0..3 {
        let neg_dist = ship_pos[axis] - min[axis];
        if neg_dist < best_dist {
            best_dist = neg_dist;
            let mut pt = ship_pos;
            pt[axis] = min[axis].min(ship_pos[axis]) - EXIT_CLEARANCE_M;
            best_exit = pt;
        }
        let pos_dist = max[axis] - ship_pos[axis];
        if pos_dist < best_dist {
            best_dist = pos_dist;
            let mut pt = ship_pos;
            pt[axis] = max[axis].max(ship_pos[axis]) + EXIT_CLEARANCE_M;
            best_exit = pt;
        }
    }
    Some(best_exit)
}

/// Read-only surroundings collector for dry-run detour queries (`gmind detour`): reads
/// `list_collision_objects`, samples each large non-decor structure with `get_collision_shapes`
/// (`max_triangles`), and returns `(ship_state, Some(Surroundings))` (or `None` when nothing large
/// stands nearby) without issuing `stop` or requiring a writer lease.
pub async fn collect_surroundings_readonly(
    client: &mut impl GhostClient,
    max_triangles: u64,
) -> Result<(Value, Option<Surroundings>)> {
    let listed = read_geometry_readonly(client, "list_collision_objects", json!({})).await?;
    let mut objects = listed["objects"].as_array().cloned().unwrap_or_default();
    let mut samples = Vec::new();
    for large in objects.iter().filter(|o| has_inside(o)) {
        let args = json!({"ball_id": large["ball_id"], "max_triangles": max_triangles});
        samples.push(read_geometry_readonly(client, "get_collision_shapes", args).await?);
    }
    let ship = client.call("get_ship_state", json!({})).await?;
    if !samples.is_empty() {
        for decor in objects.iter().filter(|o| {
            o["type_name"] == "Dungeon Decor"
                && !o["gap"].as_f64().is_some_and(|g| g > 0.0)
                && o["triangles"].as_u64().is_some_and(|t| t > 100)
        }) {
            let args = json!({"ball_id": decor["ball_id"], "max_triangles": max_triangles});
            if let Ok(sample) = read_geometry_readonly(client, "get_collision_shapes", args).await {
                samples.push(sample);
            }
        }
        if let Some(here) = parse_vec3(&ship["position"]) {
            attach_nearby_obstacle_positions(client, &mut objects, here).await;
        }
    }
    let around = (!samples.is_empty()).then_some(Surroundings { objects, samples });
    Ok((ship, around))
}

fn ball_id_str(v: &Value) -> Option<String> {
    v.as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| v.as_u64().map(|n| n.to_string()))
}

fn is_floating_obstacle_entry(obj: &Value) -> bool {
    let cat = obj["category_name"].as_str().unwrap_or("");
    let grp = obj["group_name"].as_str().unwrap_or("");
    let typ = obj["type_name"].as_str().unwrap_or("");
    if grp.eq_ignore_ascii_case("Dungeon Decor")
        || typ.eq_ignore_ascii_case("Dungeon Decor")
        || cat.eq_ignore_ascii_case("Asteroid")
        || grp.eq_ignore_ascii_case("Asteroid")
        || grp.eq_ignore_ascii_case("Ore")
        || grp.eq_ignore_ascii_case("Cloud")
        || grp.eq_ignore_ascii_case("Cosmic Anomaly")
        || grp.eq_ignore_ascii_case("Effect Beacon")
        || grp.eq_ignore_ascii_case("Stargate")
        || grp.eq_ignore_ascii_case("Sun")
        || typ.contains("Fueling Dock")
        || typ.contains("Invisible")
        || typ.contains("Guide Path")
    {
        return false;
    }
    cat.eq_ignore_ascii_case("Ship")
        || grp.eq_ignore_ascii_case("Wreck")
        || grp.eq_ignore_ascii_case("Cargo Container")
        || grp.eq_ignore_ascii_case("Spawn Container")
        || typ.contains("Wreck")
        || typ.contains("Container")
        || typ.contains("Assembly")
        || obj["lootable"] == true
}

/// Collects nearby floating obstacles (ships, wrecks, containers, and small 0-part assemblies)
/// near `from` or along `from -> to` in world coordinates for `DetourQuery::balls`.
pub async fn collect_nearby_floating_balls(
    client: &mut impl GhostClient,
    from: Vec3,
    to: Vec3,
    own_ball_id: Option<&str>,
    exclude_ball_id: Option<&str>,
    existing_objects: Option<&[Value]>,
) -> Vec<ObstacleBall> {
    let search_m = (norm(sub(to, from)) + NEAR_SHIP_BALL_M).clamp(2_000.0, 20_000.0);
    let mut seen_ids: HashSet<String> = HashSet::new();
    let mut resolved: Vec<ObstacleBall> = Vec::new();
    let mut to_resolve: Vec<(f64, Value, String, Option<String>)> = Vec::new();

    let is_ignored = |id: &str| {
        own_ball_id == Some(id) || exclude_ball_id == Some(id)
    };

    // 1. Reuse already-positioned floating or 0-part small objects from `surroundings.objects`.
    if let Some(objects) = existing_objects {
        for obj in objects {
            if obj["type_name"] == "Dungeon Decor" || has_inside(obj) {
                continue;
            }
            if !is_floating_obstacle_entry(obj) && parts(obj) > 0 {
                continue;
            }
            let Some(id) = ball_id_str(&obj["ball_id"]) else { continue };
            if is_ignored(&id) || !seen_ids.insert(id.clone()) {
                continue;
            }
            if let (Some(center), Some(radius_m)) = (
                parse_vec3(&obj["position"]),
                obj["radius"].as_f64().filter(|r| r.is_finite() && *r >= 1.0),
            ) {
                resolved.push(ObstacleBall {
                    center,
                    radius_m,
                    ball_id: Some(id),
                    type_name: obj["type_name"].as_str().filter(|s| !s.is_empty()).map(str::to_owned),
                });
            }
        }
    }

    // 2. Collect live ships/assemblies from `list_ships` and floating wrecks/containers from `list_nearby`.
    let mut push_candidate = |entry: &Value| {
        let Some(id) = ball_id_str(&entry["ball_id"]) else { return };
        if is_ignored(&id) || seen_ids.contains(&id) {
            return;
        }
        let dist = entry["distance"]
            .as_f64()
            .or_else(|| entry["gap"].as_f64())
            .unwrap_or(0.0);
        if dist.is_finite() && dist > search_m {
            return;
        }
        seen_ids.insert(id.clone());
        let type_name = entry["type_name"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        if let (Some(center), Some(radius_m)) = (
            parse_vec3(&entry["position"]),
            entry["radius"].as_f64().filter(|r| r.is_finite() && *r >= 1.0),
        ) {
            resolved.push(ObstacleBall { center, radius_m, ball_id: Some(id), type_name });
        } else if let Some(bid) = entry.get("ball_id").filter(|v| !v.is_null()) {
            to_resolve.push((dist, bid.clone(), id, type_name));
        }
    };

    if let Ok(ships) = client.call("list_ships", json!({})).await {
        for entry in ships["ships"].as_array().into_iter().flatten() {
            push_candidate(entry);
        }
    }
    if let Ok(nearby) = client
        .call("list_nearby", json!({"distance": search_m, "skip_category_ids": [2]}))
        .await
    {
        for entry in nearby["objects"].as_array().into_iter().flatten() {
            if is_floating_obstacle_entry(entry) {
                push_candidate(entry);
            }
        }
    }

    // 3. Resolve centre + radius for candidates lacking inline coordinates via batched `get_direction`.
    if !to_resolve.is_empty() {
        to_resolve.sort_by(|a, b| a.0.total_cmp(&b.0));
        to_resolve.truncate(MAX_FLOATING_BALLS);
        for chunk in to_resolve.chunks(MAX_BATCH_CALLS - 1) {
            // A direction counts from where the ship is when the game answers. A ship under way is some metres past
            // `from` by then, and a hull at rest would seem to drift.
            let asks: Vec<(&str, Value)> = std::iter::once(("get_ship_state", json!({})))
                .chain(chunk.iter().map(|(_, bid, _, _)| ("get_direction", json!({"ball_id": bid}))))
                .collect();
            let Ok(replies) = client.call_batch(&asks).await else {
                break;
            };
            let mut replies = replies.into_iter();
            let ship = replies.next().and_then(Result::ok).unwrap_or_default();
            let here = parse_vec3(&ship["position"]).unwrap_or(from);
            let ship_radius_m = ship["radius"].as_f64().unwrap_or(0.0);
            for ((_, _, id, type_name), way) in chunk.iter().zip(replies) {
                if let Ok(way) = way
                    && let Some(body) = place_told(&way, here, ship_radius_m)
                {
                    let radius_m = way["radius"].as_f64().map_or(body.radius, |told_m| told_m.max(body.radius));
                    // A small object, or one that touches the ship, is still in the way.
                    if radius_m.is_finite() && radius_m + ship_radius_m >= 1.0 {
                        resolved.push(ObstacleBall {
                            center: body.center,
                            radius_m: radius_m.max(1.0),
                            ball_id: Some(id.clone()),
                            type_name: type_name.clone(),
                        });
                    }
                }
            }
        }
    }

    // 4. Keep only balls near the ship or near the planned segment `from -> to`, ordered by way clearance.
    let mut kept: Vec<(f64, ObstacleBall)> = resolved
        .into_iter()
        .filter_map(|ball| {
            if !ball.radius_m.is_finite() || ball.radius_m < 1.0 {
                return None;
            }
            let dist_to_ship = norm(sub(ball.center, from)) - ball.radius_m;
            let dist_to_way = point_to_segment_distance(ball.center, from, to) - ball.radius_m;
            (dist_to_ship <= NEAR_SHIP_BALL_M || dist_to_way <= NEAR_WAY_BALL_M)
                .then_some((dist_to_way, ball))
        })
        .collect();
    kept.sort_by(|a, b| a.0.total_cmp(&b.0));
    kept.into_iter().map(|(_, b)| b).collect()
}

/// Read-only helper for dry-run CLI detour queries (`gmind detour`) to populate `DetourQuery::balls`.
pub async fn collect_nearby_floating_balls_readonly(
    client: &mut impl GhostClient,
    from: Vec3,
    to: Vec3,
    own_ball_id: Option<&str>,
    existing_objects: Option<&[Value]>,
) -> Vec<ObstacleBall> {
    collect_nearby_floating_balls(client, from, to, own_ball_id, None, existing_objects).await
}

/// Populates world-space `"position": [x, y, z]` via one batched `get_direction` call on nearby
/// non-decor obstacles that are not large sampled structures (including 0-part `< 20 m` wrecks,
/// player Assemblies, containers, and interior pipes/constructs within `10 km`) so external detour
/// hooks receive every solid obstacle around the ship.
async fn attach_nearby_obstacle_positions(
    client: &mut impl GhostClient,
    objects: &mut [Value],
    here: Vec3,
) {
    let mut targets: Vec<(f64, usize, Value)> = Vec::new();
    for (idx, obj) in objects.iter().enumerate() {
        if obj.get("position").is_some()
            || obj["type_name"] == "Dungeon Decor"
            || has_inside(obj)
        {
            continue;
        }
        let n_parts = parts(obj);
        let big_enough = obj["radius"].as_f64().is_some_and(|r| r.is_finite() && r >= 2.0);
        let gap = obj["gap"].as_f64();
        let close_enough = gap.is_some_and(|g| g.is_finite() && g <= 10_000.0);
        if n_parts <= LARGE_PARTS
            && big_enough
            && close_enough
            && let Some(bid) = obj.get("ball_id").filter(|v| !v.is_null())
        {
            targets.push((gap.unwrap_or(0.0), idx, bid.clone()));
        }
    }
    if targets.is_empty() {
        return;
    }
    targets.sort_by(|a, b| a.0.total_cmp(&b.0));
    targets.truncate(MAX_OBSTACLE_POS_ATTACH);
    for chunk in targets.chunks(MAX_BATCH_CALLS) {
        let asks: Vec<(&str, Value)> = chunk
            .iter()
            .map(|(_, _, bid)| ("get_direction", json!({"ball_id": bid})))
            .collect();
        let Ok(replies) = client.call_batch(&asks).await else {
            break;
        };
        for ((_, idx, _), way) in chunk.iter().zip(replies) {
            if let Ok(way) = way
                && let Some(centre) = centre_told(&way, here)
                && let Some(map) = objects[*idx].as_object_mut()
            {
                // Each of them is listed with its own radius already.
                map.insert("position".to_owned(), json!(centre));
            }
        }
    }
}

async fn read_geometry_readonly(
    client: &mut impl GhostClient,
    command: &str,
    args: Value,
) -> Result<Value> {
    let mut patience = Patience::new(30, Duration::from_millis(500));
    loop {
        let err = match client.call(command, args.clone()).await {
            Ok(reply) => return Ok(reply),
            Err(err) => err,
        };
        match rate_limit_wait(&err) {
            Some(wait) if patience.wait(client, &[], wait).await => {}
            _ => return Err(err),
        }
    }
}

/// Reads geometry, of which the game gives one piece every 2 s to all the programs on it together.
async fn read_geometry(
    client: &mut impl GhostClient,
    command: &str,
    args: Value,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let mut patience = Patience::new(30, ctx.options.poll_interval);
    loop {
        ctx.look(client, "reading the structure").await?;
        let err = match client.call(command, args.clone()).await {
            Ok(reply) => return Ok(reply),
            Err(err) => err,
        };
        match rate_limit_wait(&err) {
            Some(wait) if patience.wait(client, &[], wait).await => {}
            _ => return Err(err),
        }
    }
}

/// Drops strictly collinear intermediate waypoints (< 5 deg deflection and <= 8 m off the chord)
/// so straight corridors fly as one continuous leg without extra turn-in decelerations.
fn simplify_waypoints(from: Vec3, waypoints: &[Vec3]) -> Vec<Vec3> {
    if waypoints.len() <= 1 {
        return waypoints.to_vec();
    }
    let mut kept: Vec<Vec3> = Vec::with_capacity(waypoints.len());
    let mut prev = from;
    for i in 0..waypoints.len() {
        let cur = waypoints[i];
        if i + 1 < waypoints.len() {
            let next = waypoints[i + 1];
            if let (Some(d1), Some(d2)) = (normalize(sub(cur, prev)), normalize(sub(next, cur)))
                && dot(d1, d2) >= COLLINEAR_COS
                && point_to_segment_distance(cur, prev, next) <= COLLINEAR_OFFSET_M
            {
                continue;
            }
        }
        kept.push(cur);
        prev = cur;
    }
    kept
}

/// A point of a planned way, and from how near it the ship turns to the next one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Turn {
    pub point: Vec3,
    pub near_m: f64,
}

/// The points to fly by on a planned way. With the hook's own radii every point counts, because leaving one
/// out moves the ship off the way that they were worked out for.
pub fn turns(from: Option<Vec3>, waypoints: &[Vec3], radii_m: Option<&[f64]>) -> Vec<Turn> {
    let radii_m = radii_m.filter(|radii| radii.len() == waypoints.len());
    let chain = match from {
        Some(from) if radii_m.is_none() => simplify_waypoints(from, waypoints),
        _ => waypoints.to_vec(),
    };
    let mut prev = from;
    let mut turns = Vec::with_capacity(chain.len());
    for (i, &point) in chain.iter().enumerate() {
        let near_m = match (chain.get(i + 1), prev) {
            (None, _) => END_M,
            (Some(&next), Some(from)) if is_gentle_turn(sub(point, from), sub(next, point)) => {
                (norm(sub(point, from)) * 0.35).clamp(TURN_M, TURN_GENTLE_M)
            }
            _ => TURN_M,
        };
        let safe_m = radii_m.filter(|_| i + 1 < chain.len()).map_or(f64::INFINITY, |radii| radii[i]);
        turns.push(Turn { point, near_m: near_m.min(safe_m) });
        prev = Some(point);
    }
    turns
}

/// Farther than this from a point where the ship turns at `near_m`, a wall may stand in front of the next.
pub fn missed_m(near_m: f64) -> f64 {
    if near_m < TURN_M { TURN_M } else { near_m.max(MISSED_M) }
}

/// Live order reaction delay before a newly sent `fly_to` begins turning the ship.
const CORNER_ORDER_DELAY_S: f64 = 0.4;

/// Maximum lateral overshoot outside the planner-verified corner triangle `(sw, point, next)`.
const CORNER_MAX_OUTER_M: f64 = 0.5;

/// Corner-rounding parameters for an intermediate leg `leg_start -> point -> next_point`.
///
/// The ship follows its commanded velocity with time constant `tau_s` plus order delay, so it can
/// round a corner at speed inside the planner's clear corner room `room_m` by placing `aim_point`
/// so `fly_to` arrives at `room_m` within the safe cornering speed (aiming past `point` when full
/// speed fits, or before `point` on the checked incoming leg when braking is needed) and switching
/// once the remaining forward coast fits inside `room_m`.
#[derive(Debug, Clone, Copy)]
struct CornerPlan {
    u1_leg: Vec3,
    u1_here: Vec3,
    aim_point: Vec3,
    #[cfg(test)]
    aim_offset_m: f64,
    room_m: f64,
    turn_sin: f64,
    max_outer_m: f64,
    #[cfg(test)]
    safe_speed_mps: f64,
}

impl CornerPlan {
    fn new(
        leg_start: Vec3,
        here: Option<Vec3>,
        point: Vec3,
        next_point: Vec3,
        room_m: f64,
        max_speed_mps: f64,
        tau_s: f64,
    ) -> Option<Self> {
        if !room_m.is_finite() || room_m <= 0.0 || !max_speed_mps.is_finite() || max_speed_mps <= 1.0 {
            return None;
        }
        let u1_leg = normalize(sub(point, leg_start))?;
        let u1_here = here.and_then(|pos| normalize(sub(point, pos))).unwrap_or(u1_leg);
        let u2 = normalize(sub(next_point, point))?;
        let tau = tau_s.clamp(0.5, 15.0);
        // Corners >= 90 deg carry full incoming momentum across the outgoing leg;
        // shallower bends carry sin(theta) of it. Use the worst of the planned leg direction
        // and the live approach direction so curving out of the previous corner never masks a turn.
        let turn_sin_of = |u: Vec3| {
            let cos_t = dot(u, u2).clamp(-1.0, 1.0);
            if cos_t <= 0.0 { 1.0 } else { (1.0 - cos_t * cos_t).max(0.0).sqrt() }
        };
        let turn_sin = turn_sin_of(u1_leg).max(turn_sin_of(u1_here));
        let max_outer_m = (room_m * 0.05).min(CORNER_MAX_OUTER_M);
        let poll_cap_mps = room_m / (2.5 * SOON.as_secs_f64());
        let t_entry = tau + CORNER_ORDER_DELAY_S + SOON.as_secs_f64();
        let turn_speed_mps = if turn_sin < 1e-3 {
            max_speed_mps
        } else {
            (room_m + max_outer_m / turn_sin) / t_entry
        };
        let safe_speed_mps = turn_speed_mps.min(poll_cap_mps).min(max_speed_mps);
        let brake_lead_s = LIVE_BRAKE_LEAD_S.max(0.55 * tau);
        let aim_offset_m = if safe_speed_mps >= max_speed_mps {
            // Room allows full speed: aim past `point` along `here -> point` so fly_to never
            // brakes and never cuts outside the previous corner's checked chord.
            max_speed_mps * (brake_lead_s + 1.2)
        } else {
            // Tighter corner: place `aim_point` along the checked approach chord `here -> point`
            // so `fly_to` slows to `<= safe_speed_mps` by the time the ship enters `room_m`.
            let brake_lead = LIVE_BRAKE_LEAD_S.max(0.5 * tau);
            let d_after_sw = 2.8 + safe_speed_mps * brake_lead;
            (d_after_sw - room_m).clamp(-(room_m - 2.0).max(0.0), 0.0)
        };
        Some(Self {
            u1_leg,
            u1_here,
            aim_point: add(point, scale(u1_here, aim_offset_m)),
            #[cfg(test)]
            aim_offset_m,
            room_m,
            turn_sin,
            max_outer_m,
            #[cfg(test)]
            safe_speed_mps,
        })
    }

    #[cfg(test)]
    fn aim_past_m(&self) -> f64 {
        self.aim_offset_m.max(0.0)
    }

    fn ready_to_turn(&self, point: Vec3, here: Option<Vec3>, left_m: f64, speed_mps: f64, tau_s: f64) -> bool {
        if left_m > self.room_m {
            return false;
        }
        if self.turn_sin < 1e-3 {
            return true;
        }
        let along_m = here.map_or(left_m, |pos| {
            let to = sub(point, pos);
            dot(to, self.u1_leg).min(dot(to, self.u1_here)).max(0.0)
        });
        let t_coast = tau_s.clamp(0.5, 15.0) + CORNER_ORDER_DELAY_S;
        let max_coast_m = along_m + self.max_outer_m / self.turn_sin;
        speed_mps * t_coast <= max_coast_m || speed_mps <= AT_REST_MPS + 1.0
    }
}

/// Continuous sunlight confirmation window before aborting a shaded route at the sun edge,
/// so brief girder gaps/skylights inside a structure do not trigger false retreats.
const SUN_EDGE_CONFIRM: Duration = Duration::from_secs(5);

struct SunEdgeGuard<'a> {
    /// The corners from the end of this leg on.
    way_after: Vec<Vec3>,
    last_shaded_pos: &'a mut Option<Vec3>,
    deeper_shaded_pos: Option<Vec3>,
}

pub struct SunEdgeRefusal {
    pub shade_pt: Vec3,
    pub remaining_m: f64,
    pub cruise_mps: f64,
    pub remaining_s: f64,
    pub sunlit_k_env: f64,
    pub internal_k: f64,
    pub peak_k: f64,
    pub peak_grace: f64,
    pub overheat_at_k: f64,
    pub tau_heat_s: f64,
    pub flight_offset_k: f64,
    pub max_safe_cold_m: f64,
    pub needed_salves: u32,
}

/// Result of predicting sublight sunlit heat exposure before leaving shade or flying a `< 12 km` leg.
#[derive(Debug, Clone)]
pub struct SublightHeatRefusal {
    pub distance_m: f64,
    pub cruise_mps: f64,
    pub travel_s: f64,
    pub sunlit_k_env: f64,
    pub internal_k: f64,
    pub peak_k: f64,
    pub peak_grace: f64,
    pub overheat_at_k: f64,
    pub max_safe_cold_m: f64,
    pub needed_salves: u32,
}

impl SublightHeatRefusal {
    pub fn format_error(&self, label: &str) -> String {
        self.format_error_with_leap(label, false)
    }

    pub fn format_error_with_leap(&self, label: &str, has_online_leap: bool) -> String {
        let advice = if has_online_leap {
            format!("carry at least {} Thermal Salve(s) or use Leap across open space", self.needed_salves)
        } else {
            format!(
                "carry at least {} Thermal Salve(s) or fit an online Leap + Leap Booster",
                self.needed_salves
            )
        };
        format!(
            "too_hot: {label} ({:.0} m at {:.0} m/s, ~{:.0} s) in {:.0} K sunlight would reach {:.0} K (grace {:.2} > {:.2}, overheat {:.0} K) from {:.0} K; max safe sunlit leg from cold is {:.0} m ({advice})",
            self.distance_m,
            self.cruise_mps,
            self.travel_s,
            self.sunlit_k_env,
            self.peak_k,
            self.peak_grace,
            ghost_world::thermal::SAFE_PEAK_GRACE,
            self.overheat_at_k,
            self.internal_k,
            self.max_safe_cold_m,
        )
    }
}

pub fn is_known_atlas_shade(
    atlas: Option<&ghost_world::Atlas>,
    solar_system_id: u64,
    dest: Vec3,
) -> bool {
    atlas.and_then(|a| a.system(solar_system_id)).is_some_and(|sys| {
        sys.shades
            .iter()
            .any(|s| norm(sub(s.point, dest)) <= 250.0)
    })
}

fn refusal_survives_to_shade(
    thermal: &ghost_world::thermal::ThermalModel,
    internal_k: f64,
    heat_grace: f64,
    heat_triggered: bool,
    overheat_at_k: f64,
    travel_s: f64,
    salves: u32,
) -> bool {
    let proj = ghost_world::thermal::predict_shell_heat_exposure(
        thermal,
        internal_k,
        heat_grace,
        heat_triggered,
        overheat_at_k,
        travel_s,
        salves,
        30.0,
        true,
    );
    let crit = ghost_world::safety_filter::SafetyCalibration::default().critical_temp_ceiling_k;
    proj.predicted_shell_injuries == 0 && proj.peak_internal_k < crit
}

/// Best known sunlit external temperature (K) at `dest` in `snap.solar_system_id`: live sunlit
/// reading first, then recent local `known_sunlit_k`, then atlas star `star_external_temp_k`.
pub fn estimate_sunlit_external_k(
    snap: &SafetySnapshot,
    dest: Vec3,
    options: &crate::runner::RunOptions,
) -> Option<f64> {
    if !snap.is_shaded(options.limits.sunlit_k)
        && snap.external_k.is_finite()
        && snap.external_k > 0.0
    {
        return Some(snap.external_k);
    }
    if let Some(k) = options.known_sunlit_k(snap.solar_system_id, dest) {
        return Some(k);
    }
    if let Some(here) = snap.position
        && let Some(k) = options.known_sunlit_k(snap.solar_system_id, here)
    {
        return Some(k);
    }
    options
        .atlas
        .as_ref()
        .and_then(|atlas| atlas.predicted_sunlit_k(snap.solar_system_id, dest))
        .filter(|k| k.is_finite() && *k > options.limits.sunlit_k)
}

fn length_m(way: &[Vec3]) -> f64 {
    way.windows(2).map(|leg| norm(sub(leg[1], leg[0]))).sum()
}

/// The shadows around the ship, where the place and the heat of each star are known. New shapes take some ten seconds to
/// read, which a ship has in the shade (`may_read`) and not in the sun.
pub(crate) async fn shadows_around(
    client: &mut impl GhostClient,
    system_id: u64,
    may_read: bool,
    options: &crate::runner::RunOptions,
) -> Option<ShadowScene> {
    let suns = options.atlas.as_ref()?.system(system_id)?.calibrated_suns()?;
    gmind_spec::solids::shadow_scene(client, &suns, may_read).await.ok().flatten()
}

/// What is known of a flight that is to come.
#[derive(Clone, Copy)]
pub enum Way<'a> {
    /// Corners laid clear of everything solid. The ship flies straight from one to the next.
    Laid(&'a [Vec3]),
    /// From here to there. The game leads the ship round what stands between, nobody knows on which side.
    Straight(Vec3, Vec3),
    Unknown,
}

/// How much of a way of `dist_m` lies in the sun. All of it, when that cannot be told.
/// For a straight way crossed by solid matter, returns the length of the way round its nearest
/// edge (all sunlit), since the game steers the ship round on a side that nobody knows.
async fn sunlit_part_m(
    client: &mut impl GhostClient,
    way: Way<'_>,
    dist_m: f64,
    system_id: u64,
    may_read: bool,
    options: &crate::runner::RunOptions,
) -> f64 {
    if matches!(way, Way::Unknown) {
        return dist_m;
    }
    let Some(scene) = shadows_around(client, system_id, may_read, options).await else {
        return dist_m;
    };
    let is_shaded = |at| scene.is_point_shaded(at);
    match way {
        Way::Laid(corners) => sunlit_m(corners, is_shaded),
        Way::Straight(from, to) => {
            let full_m = norm(sub(to, from));
            let end = if dist_m < full_m && full_m > 1e-6 {
                add(from, scale(sub(to, from), dist_m / full_m))
            } else {
                to
            };
            match scene.way_clearance(from, end, SHIP_REACH_M) {
                WayClearance::Open => sunlit_m(&[from, end], is_shaded).min(dist_m),
                WayClearance::Around(around_m) => around_m.max(dist_m),
                WayClearance::Shut => dist_m.max(SHUT_WAY_SUNLIT_M),
            }
        }
        Way::Unknown => dist_m,
    }
}

/// A step counts as sunlit when either end of it is, and so does all of the way after the first `SHADE_WITHIN_M`.
fn sunlit_m(way: &[Vec3], is_shaded: impl Fn(Vec3) -> bool) -> f64 {
    let (mut searched_m, mut shaded_m) = (0.0, 0.0);
    for leg in way.windows(2) {
        let along = sub(leg[1], leg[0]);
        let steps = (norm(along) / SHADE_STEP_M).ceil().max(1.0);
        let step_m = norm(along) / steps;
        let (mut i, mut was_shaded) = (0.0, is_shaded(leg[0]));
        while i < steps && searched_m < SHADE_WITHIN_M {
            i += 1.0;
            searched_m += step_m;
            let now_shaded = is_shaded(add(leg[0], scale(along, i / steps)));
            if was_shaded && now_shaded {
                shaded_m += step_m;
            }
            was_shaded = now_shaded;
        }
    }
    (length_m(way) - shaded_m).max(0.0)
}

/// Pure sublight sunlit heat feasibility check shared across pre-departure mission checks,
/// `< 12 km` flight guards, and `creche_exit`. Returns `Some(refusal)` when `distance_m` at
/// `cruise_mps` in `sunlit_k_env` exceeds the Shell grace budget (`SAFE_PEAK_GRACE = 0.80`) or
/// causes injury without enough Thermal Salves aboard.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn evaluate_sublight_heat_exposure(
    distance_m: f64,
    internal_k: f64,
    sunlit_k_env: f64,
    overheat_at_k: f64,
    heat_grace: f64,
    heat_triggered: bool,
    heat_immune: bool,
    cruise_mps: f64,
    salves_aboard: u32,
) -> Option<SublightHeatRefusal> {
    let thermal = ghost_world::thermal::ThermalModel {
        sunlit_external_k: sunlit_k_env,
        ..ghost_world::thermal::ThermalModel::default()
    };
    evaluate_sublight_heat_exposure_with_model(
        distance_m,
        internal_k,
        &thermal,
        overheat_at_k,
        heat_grace,
        heat_triggered,
        heat_immune,
        cruise_mps,
        salves_aboard,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_sublight_heat_exposure_with_model(
    distance_m: f64,
    internal_k: f64,
    thermal: &ghost_world::thermal::ThermalModel,
    overheat_at_k: f64,
    heat_grace: f64,
    heat_triggered: bool,
    heat_immune: bool,
    cruise_mps: f64,
    salves_aboard: u32,
) -> Option<SublightHeatRefusal> {
    use ghost_world::safety_filter::SafetyCalibration;
    use ghost_world::thermal::{
        HEAT_GRACE_FILL_S, SAFE_PEAK_GRACE, predict_shell_heat_exposure, seconds_to_temp,
    };

    let sunlit_k_env = thermal.sunlit_external_k;
    if heat_immune || overheat_at_k <= 0.0 || distance_m <= END_M {
        return None;
    }
    let sunlit_eq = sunlit_k_env + thermal.flight_offset_k;
    if sunlit_eq < overheat_at_k {
        return None;
    }
    let cruise = cruise_mps.max(25.0);
    let travel_s = distance_m / cruise;
    let cal = SafetyCalibration::default();
    let proj = predict_shell_heat_exposure(
        thermal,
        internal_k,
        heat_grace,
        heat_triggered,
        overheat_at_k,
        travel_s,
        salves_aboard,
        30.0,
        true,
    );
    let exceeds_budget = proj.triggers_injury
        || proj.peak_grace > SAFE_PEAK_GRACE + 1e-4
        || proj.peak_internal_k >= cal.critical_temp_ceiling_k;
    if !exceeds_budget {
        return None;
    }
    let needed_salves = proj.salves_needed_zero_injury.max(1);
    if salves_aboard >= needed_salves && proj.peak_internal_k < cal.critical_temp_ceiling_k {
        return None;
    }
    let cold_to_overheat_s = seconds_to_temp(2.7, sunlit_eq, overheat_at_k, thermal.tau_heat_s);
    let max_safe_cold_m = if cold_to_overheat_s.is_finite() {
        (cold_to_overheat_s + SAFE_PEAK_GRACE * HEAT_GRACE_FILL_S * 0.75) * cruise
    } else {
        f64::INFINITY
    };
    Some(SublightHeatRefusal {
        distance_m,
        cruise_mps: cruise,
        travel_s,
        sunlit_k_env,
        internal_k,
        peak_k: proj.peak_internal_k,
        peak_grace: proj.peak_grace,
        overheat_at_k,
        max_safe_cold_m,
        needed_salves,
    })
}

/// Checks whether a `< 12 km` sublight flight from `here` to `dest` would overheat in known
/// overheating sunlight without enough Thermal Salves aboard.
///
/// - Skips during explicit `override_escape`, `is_fleeing`, or `allow_hot_salved_step`.
/// - When already in overheating sunlight and `dest` is a known verified shade in the atlas,
///   allows the rescue flight if it finishes before Shell injury (instead of stranding the ship).
/// - When starting in shade in open space (not inside an enclosing structure), predicts the leg
///   using `estimate_sunlit_external_k` so flights leaving shade into known hot sunlight are
///   checked before departing (shaded Creche corridors with an enclosing structure stay exempt).
#[doc(hidden)]
pub async fn check_short_sunlit_flight_heat(
    client: &mut impl GhostClient,
    here: Vec3,
    dest: Vec3,
    label: &str,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    check_short_sunlit_flight_heat_with_leap_hint(client, here, dest, label, false, ctx).await
}

pub async fn check_short_sunlit_flight_heat_with_leap_hint(
    client: &mut impl GhostClient,
    here: Vec3,
    dest: Vec3,
    label: &str,
    has_online_leap: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let dist_m = norm(sub(dest, here));
    check_sunlit_flight_heat_over(client, here, Some(dest), dist_m, label, has_online_leap, ctx).await
}

/// Computes the warmest shade starting temperature (at or above the shade ambient floor) from
/// which `sunlit_m` is feasible without Shell injury, or `None` if infeasible even from cold.
#[allow(clippy::too_many_arguments)]
pub fn shade_cool_target_for_sublight_leg(
    sunlit_m: f64,
    internal_k: f64,
    external_k: f64,
    overheat_at_k: f64,
    heat_grace: f64,
    heat_triggered: bool,
    heat_immune: bool,
    thermal: &ghost_world::thermal::ThermalModel,
    cruise_mps: f64,
    salves: u32,
) -> Option<f64> {
    let cool_floor_k = (external_k + 25.0)
        .max(50.0)
        .min((overheat_at_k - 100.0).max(50.0));
    if internal_k <= cool_floor_k && heat_grace <= 0.0 && !heat_triggered {
        return None;
    }
    if evaluate_sublight_heat_exposure_with_model(
        sunlit_m,
        cool_floor_k,
        thermal,
        overheat_at_k,
        0.0,
        false,
        heat_immune,
        cruise_mps,
        salves,
    )
    .is_some()
    {
        return None;
    }
    let mut lo = cool_floor_k;
    let mut hi = internal_k.max(cool_floor_k);
    for _ in 0..12 {
        let mid = 0.5 * (lo + hi);
        if evaluate_sublight_heat_exposure_with_model(
            sunlit_m,
            mid,
            thermal,
            overheat_at_k,
            0.0,
            false,
            heat_immune,
            cruise_mps,
            salves,
        )
        .is_none()
        {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some((lo - 5.0).max(cool_floor_k))
}

/// Checks (and cools in shade first when feasible) before an unplanned guided approach to `ball_id`
/// from the current position. Skips with zero extra RPCs when no atlas or local sunlight is known.
pub async fn check_sunlit_object_approach(
    client: &mut impl GhostClient,
    ball_id: &str,
    fly_gap_m: f64,
    arrive_range_m: f64,
    label: &str,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    if ctx.options.escape_overridden()
        || ctx.options.is_fleeing
        || ctx.limits.allow_hot_salved_step
    {
        return Ok(());
    }
    let has_sun_context = ctx.options.atlas.is_some()
        || ctx
            .options
            .last_sunlit_k
            .lock()
            .ok()
            .is_some_and(|g| g.is_some());
    if !has_sun_context {
        return Ok(());
    }
    let Ok(ship) = client.call("get_ship_state", json!({})).await else {
        return Ok(());
    };
    let Some(here) = crate::resolve::parse_vec3(&ship["position"]) else {
        return Ok(());
    };
    let Ok(dir) = client.call("get_direction", json!({"ball_id": ball_id})).await else {
        return Ok(());
    };
    let Some(dist_m) = dir["distance"]
        .as_f64()
        .or_else(|| dir["centre_distance"].as_f64())
    else {
        return Ok(());
    };
    if dist_m <= arrive_range_m {
        return Ok(());
    }
    let dest = centre_told(&dir, here);
    check_sunlit_flight_heat_over(
        client,
        here,
        dest,
        (dist_m - fly_gap_m).max(0.0),
        label,
        false,
        ctx,
    )
    .await
}

/// The same check for a flight of `dist_m` whose end may be unknown. Such a flight counts as sunlit all the way.
pub async fn check_sunlit_flight_heat_over(
    client: &mut impl GhostClient,
    here: Vec3,
    dest: Option<Vec3>,
    dist_m: f64,
    label: &str,
    has_online_leap: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    if ctx.options.escape_overridden()
        || ctx.options.is_fleeing
        || ctx.limits.allow_hot_salved_step
    {
        return Ok(());
    }
    if dist_m <= END_M {
        return Ok(());
    }
    let (
        solar_system_id,
        internal_k,
        external_k,
        overheat_at_k,
        heat_grace,
        heat_triggered,
        heat_immune,
        cruise_mps,
    ) = if let Some(s) = ctx.seen.as_ref().filter(|s| s.overheat_at_k > 0.0) {
        (
            s.solar_system_id,
            s.internal_k,
            s.external_k,
            s.overheat_at_k,
            s.heat_grace,
            s.heat_triggered,
            s.heat_immune,
            s.max_speed.unwrap_or(50.0).max(s.speed).max(25.0),
        )
    } else {
        let Ok(temp) = client.call("get_temperature", json!({})).await else {
            return Ok(());
        };
        let overheat_at_k = temp["overheat_at"].as_f64().unwrap_or(500.0);
        let internal_k = temp["internal"].as_f64().unwrap_or(0.0);
        let external_k = temp["external"].as_f64().unwrap_or(0.0);
        let ship = client.call("get_ship_state", json!({})).await.unwrap_or_default();
        let sys_id = ship["solar_system_id"].as_u64().unwrap_or(0);
        let max_speed = ship["max_speed"].as_f64().unwrap_or(50.0);
        let speed = ship["speed"].as_f64().unwrap_or(0.0);
        (
            sys_id,
            internal_k,
            external_k,
            overheat_at_k,
            0.0,
            false,
            false,
            max_speed.max(speed).max(25.0),
        )
    };
    if dest.is_none() && dist_m / cruise_mps.max(25.0) < 5.0 {
        return Ok(());
    }
    let dest_is_known_shade =
        dest.is_some_and(|dest| is_known_atlas_shade(ctx.options.atlas.as_ref(), solar_system_id, dest));
    let started_in_shade = !external_k.is_finite() || external_k <= ctx.options.limits.sunlit_k;
    let sunlit_k_env = if !started_in_shade {
        external_k
    } else {
        let known = ctx
            .options
            .known_sunlit_k(solar_system_id, dest.unwrap_or(here))
            .or_else(|| ctx.options.known_sunlit_k(solar_system_id, here))
            .or_else(|| {
                ctx.options
                    .atlas
                    .as_ref()
                    .and_then(|a| a.predicted_sunlit_k(solar_system_id, dest.unwrap_or(here)))
                    .filter(|k| k.is_finite() && *k > ctx.options.limits.sunlit_k)
            });
        let Some(k) = known else {
            return Ok(());
        };
        // Inside an enclosing structure (e.g. a shaded Creche hall), corridors stay shaded and
        // rely on `SunEdgeGuard` if a leg later exits into sunlight.
        let indoors = ctx.cached_surroundings.is_some()
            || client
                .call("list_collision_objects", json!({}))
                .await
                .ok()
                .and_then(|v| v["objects"].as_array().cloned())
                .is_some_and(|objs| {
                    objs.iter()
                        .any(|o| has_inside(o) && !o["gap"].as_f64().is_some_and(|g| g > 0.0))
                });
        if indoors {
            return Ok(());
        }
        k
    };
    let thermal = if let Some(s) = ctx.seen.as_ref() {
        crate::safety::read_ship_thermal_model(client, s, sunlit_k_env).await
    } else {
        let stats = client.call("get_ship_stats", json!({})).await.ok();
        let prof = stats
            .as_ref()
            .and_then(ghost_world::thermal::ShipThermalProfile::from_ship_stats_json);
        ghost_world::thermal::ThermalModel::for_ship(
            prof.as_ref(),
            &ghost_world::thermal::ShipFuelBurns::default(),
            sunlit_k_env,
        )
    };
    if heat_immune
        || overheat_at_k <= 0.0
        || thermal.sunlit_external_k + thermal.flight_offset_k < overheat_at_k
    {
        return Ok(());
    }
    let way = dest.map_or(Way::Unknown, |dest| Way::Straight(here, dest));
    let sunlit_m = match way {
        Way::Unknown => dist_m,
        Way::Straight(_, _) | Way::Laid(_) => {
            sunlit_part_m(client, way, dist_m, solar_system_id, started_in_shade, ctx.options).await
        }
    };
    if evaluate_sublight_heat_exposure_with_model(
        sunlit_m,
        internal_k,
        &thermal,
        overheat_at_k,
        heat_grace,
        heat_triggered,
        heat_immune,
        cruise_mps,
        0,
    )
    .is_none()
    {
        return Ok(());
    }
    let salves = crate::safety::count_salves_quick(client).await;
    let Some(mut refusal) = evaluate_sublight_heat_exposure_with_model(
        sunlit_m,
        internal_k,
        &thermal,
        overheat_at_k,
        heat_grace,
        heat_triggered,
        heat_immune,
        cruise_mps,
        salves,
    ) else {
        return Ok(());
    };
    if started_in_shade
        && let Some(cool_target_k) = shade_cool_target_for_sublight_leg(
            sunlit_m,
            internal_k,
            external_k,
            overheat_at_k,
            heat_grace,
            heat_triggered,
            heat_immune,
            &thermal,
            cruise_mps,
            salves,
        )
    {
        crate::exec::nav::cool_at_transit_stop(
            client,
            here,
            cool_target_k,
            Some(0.0),
            0.0,
            ctx,
        )
        .await?;
        let after = ctx.read(client).await?;
        let Some(still_hot) = evaluate_sublight_heat_exposure_with_model(
            sunlit_m,
            after.internal_k,
            &thermal,
            after.overheat_at_k,
            after.heat_grace,
            after.heat_triggered,
            after.heat_immune,
            cruise_mps,
            salves,
        ) else {
            return Ok(());
        };
        refusal = still_hot;
    }
    // Look-back 656 Fix 4: when the ship already stands in overheating sun and is flying to a
    // known verified shade, allow the sublight rescue if it finishes before Shell injury instead
    // of leaving the ship stopped in sunlight, unless an online Leap can make the hop
    // directly (in which case let `fly_point` Leap it instead of crawling on engines).
    let can_leap = has_online_leap
        && match ctx.seen.clone() {
            Some(snap) => leap_figures(client, &snap).await.shortest_leap_m() <= dist_m,
            None => true,
        };
    if !started_in_shade
        && dest_is_known_shade
        && !can_leap
        && refusal_survives_to_shade(
            &thermal,
            internal_k,
            heat_grace,
            heat_triggered,
            overheat_at_k,
            refusal.travel_s,
            salves,
        )
    {
        return Ok(());
    }
    if let Some(limit) = ctx
        .options
        .max_shell_injuries
        .filter(|v| v.is_finite() && *v > 0.0)
    {
        let proj = ghost_world::thermal::predict_shell_heat_exposure(
            &thermal,
            internal_k,
            heat_grace,
            heat_triggered,
            overheat_at_k,
            refusal.travel_s,
            salves,
            30.0,
            dest_is_known_shade,
        );
        let (shell_pts, shell_cap) = ctx
            .seen
            .as_ref()
            .map_or((0.0, 100.0), |s| (s.shell_points, s.shell_points_cap.max(1.0)));
        let crit = ghost_world::safety_filter::SafetyCalibration::default().critical_temp_ceiling_k;
        if proj.peak_internal_k < crit
            && (proj.predicted_shell_injuries as f64) <= limit + 1e-4
            && shell_pts + (proj.predicted_shell_injuries as f64) < shell_cap - 1.0
        {
            return Ok(());
        }
    }
    ctx.options.log_decision(
        "flight_too_hot",
        json!({
            "label": label,
            "distance_m": refusal.distance_m.round(),
            "cruise_mps": refusal.cruise_mps.round(),
            "travel_s": refusal.travel_s.round(),
            "sunlit_k": refusal.sunlit_k_env.round(),
            "internal_k": refusal.internal_k.round(),
            "peak_k": refusal.peak_k.round(),
            "peak_grace": (refusal.peak_grace * 100.0).round() / 100.0,
            "max_safe_cold_m": refusal.max_safe_cold_m.round(),
            "needed_salves": refusal.needed_salves,
        }),
    );
    let effective_has_leap = has_online_leap
        || client
            .call("list_modules", json!({}))
            .await
            .ok()
            .is_some_and(|m| ghost_world::wire::parse_fitted_modules(&m).has_online_leap);
    Err(crate::exec::nav::NoWay(refusal.format_error_with_leap(label, effective_has_leap)).into())
}

#[derive(Debug, Clone, Copy)]
struct ObstacleAlert {
    center: Vec3,
    radius_m: f64,
    distance_m: f64,
    ship_radius_m: f64,
    tau_s: f64,
    needs_brake: bool,
}

enum LegOutcome {
    Ended(f64),
    Circling,
    TooHotInSun(SunEdgeRefusal),
    ObstacleInWay(ObstacleAlert),
}

struct ObstacleWatch<'a> {
    /// Floating obstacles already passed to the detour hook when this route was planned.
    planned: HashMap<String, Vec3>,
    ship_radius_m: f64,
    own_ball_id: Option<String>,
    exclude_ball_id: Option<&'a str>,
    last_checked_at: Option<Instant>,
    /// Set after an in-flight replan found no usable way while there is still room to brake.
    /// Keeps flying until an obstacle enters braking distance or the way clears.
    defer_until_brake: bool,
}

/// Surface-to-surface distance (m) needed to brake before an obstacle ahead, including a 2 s
/// poll/RPC reaction buffer plus hull clearance.
fn obstacle_braking_distance_m(speed_mps: f64, tau_s: f64, ship_radius_m: f64) -> f64 {
    const BRAKE_BUFFER_S: f64 = 2.0;
    speed_mps.max(0.0) * (tau_s.max(0.0) + BRAKE_BUFFER_S)
        + ship_radius_m.max(0.0)
        + DRIFT_CLEARANCE_MARGIN_M
}

/// Checks whether a newly appeared floating obstacle (or a previously planned one that drifted
/// closer to the planned way) intersects `here -> leg_end` or `leg_end -> next_end`.
/// Returns the nearest threatening obstacle together with whether the ship must brake now.
#[allow(clippy::too_many_arguments)]
async fn check_drifting_obstacle(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    leg_start: Option<Vec3>,
    here: Vec3,
    leg_end: Vec3,
    next_end: Option<Vec3>,
    leg_index: usize,
    leg_count: usize,
    tau_s: f64,
    watch: &mut ObstacleWatch<'_>,
    ctx: &ExecContext<'_>,
) -> Option<ObstacleAlert> {
    if watch
        .last_checked_at
        .is_some_and(|t| t.elapsed() < DRIFT_MIN_RECHECK)
    {
        return None;
    }
    let periodic_due = watch
        .last_checked_at
        .is_none_or(|t| t.elapsed() >= DRIFT_CHECK_INTERVAL);
    let obj_added = client
        .recent_events("object_added", DRIFT_CHECK_INTERVAL)
        .is_some_and(|evs| !evs.is_empty());
    let close_new_ship = snap.all_players.iter().chain(&snap.npcs).any(|s| {
        !s.ball_id.is_empty()
            && watch.own_ball_id.as_deref() != Some(s.ball_id.as_str())
            && watch.exclude_ball_id != Some(s.ball_id.as_str())
            && s.distance_m <= 600.0
            && !watch.planned.contains_key(&s.ball_id)
    });
    if !periodic_due && !obj_added && !close_new_ship {
        return None;
    }
    watch.last_checked_at = Some(Instant::now());
    let check_to = next_end.unwrap_or(leg_end);
    let balls = collect_nearby_floating_balls(
        client,
        here,
        check_to,
        watch.own_ball_id.as_deref(),
        watch.exclude_ball_id,
        None,
    )
    .await;
    let segments: Vec<(Vec3, Vec3, Vec3)> = match next_end {
        Some(next) => vec![
            (leg_start.unwrap_or(here), here, leg_end),
            (leg_end, leg_end, next),
        ],
        None => vec![(leg_start.unwrap_or(here), here, leg_end)],
    };
    let brake_m = obstacle_braking_distance_m(snap.speed, tau_s, watch.ship_radius_m);
    let mut best: Option<(ObstacleAlert, Value)> = None;
    let mut saw_distant = false;
    for ball in balls {
        let old_center = ball
            .ball_id
            .as_deref()
            .and_then(|id| watch.planned.get(id))
            .copied();
        let hull_gap_m = ball.radius_m + watch.ship_radius_m;
        let needed_m = hull_gap_m + DRIFT_CLEARANCE_MARGIN_M;
        for &(planned_a, a, b) in &segments {
            let ab = sub(b, a);
            let ab_len = norm(ab);
            if ab_len < 1.0 {
                continue;
            }
            let proj_m = dot(sub(ball.center, a), ab) / ab_len;
            if proj_m < 0.0 || proj_m > ab_len + hull_gap_m {
                continue;
            }
            let dist_to_line = point_to_segment_distance(ball.center, a, b);
            let clearance_m = dist_to_line - needed_m;
            if clearance_m >= 0.0 {
                continue;
            }
            if let Some(old) = old_center {
                // A ball the plan already allowed for triggers a replan only when it drifts closer
                // to the planned way (not when drifting parallel along it or away from it).
                let old_dist = point_to_segment_distance(old, planned_a, b);
                let new_dist = point_to_segment_distance(ball.center, planned_a, b);
                let closer_m = old_dist - new_dist;
                let entered_corridor =
                    old_dist >= needed_m && new_dist < needed_m && closer_m > 0.5;
                let entered_hull =
                    old_dist >= hull_gap_m && new_dist < hull_gap_m && closer_m > 0.5;
                if closer_m < DRIFT_MOVE_TRIGGER_M && !entered_corridor && !entered_hull {
                    continue;
                }
            }
            let dist_to_ship = (norm(sub(ball.center, here)) - ball.radius_m).max(0.0);
            let needs_brake = dist_to_ship <= brake_m;
            if watch.defer_until_brake && !needs_brake {
                saw_distant = true;
                continue;
            }
            if best
                .as_ref()
                .is_none_or(|(prev, _)| dist_to_ship < prev.distance_m)
            {
                let alert = ObstacleAlert {
                    center: ball.center,
                    radius_m: ball.radius_m,
                    distance_m: dist_to_ship,
                    ship_radius_m: watch.ship_radius_m,
                    tau_s,
                    needs_brake,
                };
                let payload = json!({
                    "ball_id": ball.ball_id,
                    "type_name": ball.type_name,
                    "center": ball.center,
                    "radius_m": ball.radius_m,
                    "distance_m": dist_to_ship.round(),
                    "clearance_m": clearance_m.round(),
                    "braking_distance_m": brake_m.round(),
                    "braking": needs_brake,
                    "leg_index": leg_index,
                    "leg_count": leg_count,
                    "reason": "new_or_drifted_obstacle_in_path",
                });
                best = Some((alert, payload));
            }
        }
    }
    if let Some((alert, payload)) = best {
        ctx.options.log_decision("route_obstacle_replan", payload);
        return Some(alert);
    }
    if !saw_distant {
        watch.defer_until_brake = false;
    }
    None
}

/// Evaluates whether the remaining flight of `remaining_m` from a sunlit position will overheat before arrival. The
/// shaded part of `way` heats no ship (shared between `route::fly_way` and `flight::monitor_guided_flight_outcome`).
pub async fn check_sun_edge_infeasible_opts(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    shade_pt: Vec3,
    mut remaining_m: f64,
    way: Way<'_>,
    options: &crate::runner::RunOptions,
    _limits: &crate::safety::SafetyLimits,
) -> Option<SunEdgeRefusal> {
    use ghost_world::safety_filter::SafetyCalibration;
    use ghost_world::thermal::{
        HEAT_GRACE_FILL_S, SAFE_PEAK_GRACE, predict_shell_heat_exposure, seconds_to_temp,
    };

    if snap.heat_immune || snap.overheat_at_k <= 0.0 || remaining_m <= END_M {
        return None;
    }
    let sunlit_k_env = snap.external_k;
    let thermal = crate::safety::read_ship_thermal_model(client, snap, sunlit_k_env).await;
    let sunlit_eq = sunlit_k_env + thermal.flight_offset_k;
    if sunlit_eq < snap.overheat_at_k {
        return None;
    }
    let cruise_mps = snap.max_speed.unwrap_or(50.0).max(snap.speed).max(25.0);
    let cal = SafetyCalibration::default();
    let forecast = |sunlit_m: f64| {
        predict_shell_heat_exposure(
            &thermal,
            snap.internal_k,
            snap.heat_grace,
            snap.heat_triggered,
            snap.overheat_at_k,
            sunlit_m / cruise_mps,
            0,
            30.0,
            true,
        )
    };
    let is_fine = |heat: &ghost_world::thermal::ShellHeatProjection| {
        !heat.triggers_injury
            && heat.peak_grace <= SAFE_PEAK_GRACE + 1e-4
            && heat.peak_internal_k < cal.critical_temp_ceiling_k
    };
    let mut proj_no_salve = forecast(remaining_m);
    if matches!(way, Way::Straight(_, _)) || !is_fine(&proj_no_salve) {
        remaining_m = sunlit_part_m(client, way, remaining_m, snap.solar_system_id, false, options).await;
        proj_no_salve = forecast(remaining_m);
    }
    if is_fine(&proj_no_salve) {
        return None;
    }
    let remaining_s = remaining_m / cruise_mps;

    let salves_aboard = crate::safety::count_salves_quick(client).await;
    let needed_salves = proj_no_salve.salves_needed_zero_injury.max(1);
    if salves_aboard >= needed_salves && proj_no_salve.peak_internal_k < cal.critical_temp_ceiling_k
    {
        options.log_decision(
            "route_salve_carry",
            json!({
                "remaining_m": remaining_m.round(),
                "remaining_s": remaining_s.round(),
                "peak_k": proj_no_salve.peak_internal_k.round(),
                "salves_aboard": salves_aboard,
                "needed_salves": needed_salves,
            }),
        );
        return None;
    }

    let cold_to_overheat_s = seconds_to_temp(2.7, sunlit_eq, snap.overheat_at_k, thermal.tau_heat_s);
    let max_safe_cold_m = if cold_to_overheat_s.is_finite() {
        (cold_to_overheat_s + SAFE_PEAK_GRACE * HEAT_GRACE_FILL_S * 0.75) * cruise_mps
    } else {
        f64::INFINITY
    };
    Some(SunEdgeRefusal {
        shade_pt,
        remaining_m,
        cruise_mps,
        remaining_s,
        sunlit_k_env,
        internal_k: snap.internal_k,
        peak_k: proj_no_salve.peak_internal_k,
        peak_grace: proj_no_salve.peak_grace,
        overheat_at_k: snap.overheat_at_k,
        tau_heat_s: thermal.tau_heat_s,
        flight_offset_k: thermal.flight_offset_k,
        max_safe_cold_m,
        needed_salves,
    })
}

async fn check_sun_edge_infeasible(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    shade_pt: Vec3,
    remaining_m: f64,
    way: Way<'_>,
    ctx: &ExecContext<'_>,
) -> Option<SunEdgeRefusal> {
    check_sun_edge_infeasible_opts(client, snap, shade_pt, remaining_m, way, ctx.options, &ctx.limits).await
}

/// Flies straight from point to point. False when the ship ended too far from one to go on.
///
/// Shaded legs fly freely regardless of outside sunlight. When leaving shade into overheating
/// sunlight, compares the remaining route against what the ship can stand from its current
/// temperature: if it would overheat, retreats immediately into the shade just behind, cools if
/// cooling makes the remaining sunlit leg feasible, and otherwise fails with `too_hot`.
async fn fly_way(
    client: &mut impl GhostClient,
    waypoints: &[Vec3],
    radii_m: Option<&[f64]>,
    gap_m: f64,
    mut obstacle_watch: Option<&mut ObstacleWatch<'_>>,
    ctx: &mut ExecContext<'_>,
) -> Result<WayOutcome> {
    let (start_pos, mut max_speed_mps) = match ctx.seen.as_ref().and_then(|s| s.position) {
        Some(pos) => (Some(pos), ctx.seen.as_ref().and_then(|s| s.max_speed)),
        None => match client.call("get_ship_state", json!({})).await.ok() {
            Some(s) => (parse_vec3(&s["position"]), s["max_speed"].as_f64()),
            None => (None, None),
        },
    };
    let chain = turns(start_pos, waypoints, radii_m);
    let valid_radii = radii_m.filter(|radii| radii.len() == chain.len());
    let mut prev = start_pos;
    let mut flown_waypoints: Vec<Vec3> = start_pos.into_iter().collect();
    let mut last_shaded_wp_idx: usize = 0;
    let mut last_shaded_pos = ctx
        .seen
        .as_ref()
        .filter(|s| s.is_shaded(ctx.limits.sunlit_k))
        .and_then(|s| s.position);
    let mut cooled_at_sun_edge = false;

    let mut i = 0usize;
    while i < chain.len() {
        let Turn { point, near_m } = chain[i];
        let last = i + 1 == chain.len();
        let next_point = chain.get(i + 1).map(|t| t.point);
        let near_m = if last { gap_m.max(near_m) } else { near_m };
        // At the last corner the way to the end is clear. A ship that is close enough there has arrived.
        if last && i > 0 && ctx.seen.as_ref().and_then(|s| s.position).is_some_and(|at| norm(sub(point, at)) <= near_m) {
            break;
        }
        // When the planner provided verified `turn_radii_m`, honor the full clear corner room up to
        // 45% of the incoming leg so fast corners can turn early by `speed * tau` without braking.
        let room_m = if last {
            near_m
        } else if let Some(radii) = valid_radii {
            let leg_cap = prev.map_or(f64::INFINITY, |from| norm(sub(point, from)) * 0.45);
            radii[i].max(0.0).min(leg_cap)
        } else {
            near_m
        };
        // If this corner is already within `gap_m` of the final goal, fly_way will finish here, so
        // do not aim past it.
        let end_within_gap = next_point
            .is_some_and(|next| i + 2 == chain.len() && norm(sub(next, point)) <= gap_m.max(END_M));
        let round_next = if end_within_gap { None } else { next_point };
        max_speed_mps = ctx.seen.as_ref().and_then(|s| s.max_speed).or(max_speed_mps);
        let prev_shaded_pos = last_shaded_pos;
        let guard = SunEdgeGuard {
            way_after: chain[i..].iter().map(|turn| turn.point).collect(),
            last_shaded_pos: &mut last_shaded_pos,
            deeper_shaded_pos: None,
        };
        let outcome = fly_straight_leg(
            client,
            prev,
            point,
            room_m,
            // Well inside the gap, because a ship at rest just outside it has missed the end.
            if last { gap_m / 2.0 } else { 0.0 },
            !last,
            Some(guard),
            obstacle_watch.as_deref_mut(),
            next_point,
            round_next,
            max_speed_mps,
            i,
            chain.len(),
            ctx,
        )
        .await?;
        if last_shaded_pos != prev_shaded_pos {
            last_shaded_wp_idx = flown_waypoints.len().saturating_sub(1);
        }
        match outcome {
            LegOutcome::Ended(left_m) => {
                if left_m > missed_m(room_m) {
                    log_route_leg_hit(client, i, chain.len(), prev, point, left_m, ctx).await;
                    return Ok(WayOutcome::Missed);
                }
                flown_waypoints.push(point);
                prev = Some(point);
                i += 1;
            }
            LegOutcome::Circling => return Ok(WayOutcome::Circling(point)),
            LegOutcome::ObstacleInWay(alert) => {
                let remaining_waypoints = chain[i..].iter().map(|t| t.point).collect();
                let remaining_radii_m = valid_radii.map(|radii| radii[i..].to_vec());
                return Ok(WayOutcome::ObstacleReplan {
                    alert,
                    remaining_waypoints,
                    remaining_radii_m,
                });
            }
            LegOutcome::TooHotInSun(refusal) => {
                // Retreat back to shade along a planned detour path (if hook provides one) or by
                // retracing the already-flown waypoints in reverse so we never cut straight through
                // structure walls. Count any collisions along the retreat so the error is honest.
                let retreat_started = Instant::now();
                let mut retreat_pts: Vec<Vec3> = Vec::new();
                if let Some(hook) = ctx.options.detour_hook.as_ref()
                    && let Ok(Some(SavedPlan {
                        reply: DetourReply::RockPath { waypoints: back_wps, .. },
                        ..
                    })) = plan_saved(client, hook, refusal.shade_pt, None, None, ctx).await
                    && !back_wps.is_empty()
                    && back_wps
                        .last()
                        .is_some_and(|&end| norm(sub(end, refusal.shade_pt)) <= 50.0)
                {
                    retreat_pts = back_wps;
                }
                if retreat_pts.is_empty() {
                    let start_idx = last_shaded_wp_idx + 1;
                    if start_idx < flown_waypoints.len() {
                        for &wp in flown_waypoints[start_idx..].iter().rev() {
                            if norm(sub(wp, refusal.shade_pt)) > 20.0 {
                                retreat_pts.push(wp);
                            }
                        }
                    }
                    retreat_pts.push(refusal.shade_pt);
                }
                for (r_idx, &rp) in retreat_pts.iter().enumerate() {
                    let is_final = r_idx + 1 == retreat_pts.len();
                    let stop_gap = if is_final { 10.0 } else { TURN_M };
                    if let Err(err) = fly_straight(client, rp, stop_gap, ctx).await
                        && err.is::<crate::exec::escape::Interrupted>()
                    {
                        return Err(err);
                    }
                }
                if let Err(err) = come_to_rest(client, ctx).await
                    && err.is::<crate::exec::escape::Interrupted>()
                {
                    return Err(err);
                }
                let retreat_hits = client
                    .recent_events("collision", retreat_started.elapsed() + Duration::from_secs(1))
                    .map_or(0, |evs| evs.len());
                let shaded_snap = ctx.read(client).await?;
                let retreat_in_shade = shaded_snap.is_shaded(ctx.limits.sunlit_k);
                let cool_floor_k = (shaded_snap.external_k + 25.0)
                    .max(50.0)
                    .min((shaded_snap.overheat_at_k - 100.0).max(50.0));
                let cool_tm = ghost_world::thermal::ThermalModel {
                    tau_heat_s: refusal.tau_heat_s,
                    tau_cool_s: refusal.tau_heat_s,
                    sunlit_external_k: refusal.sunlit_k_env,
                    flight_offset_k: refusal.flight_offset_k,
                    ..ghost_world::thermal::ThermalModel::default()
                };
                let proj_from_cool = ghost_world::thermal::predict_shell_heat_exposure(
                    &cool_tm,
                    cool_floor_k,
                    0.0,
                    false,
                    refusal.overheat_at_k,
                    refusal.remaining_s,
                    0,
                    30.0,
                    true,
                );
                if !cooled_at_sun_edge
                    && retreat_in_shade
                    && !proj_from_cool.triggers_injury
                    && proj_from_cool.peak_grace <= ghost_world::thermal::SAFE_PEAK_GRACE + 1e-4
                {
                    if shaded_snap.internal_k > cool_floor_k || shaded_snap.heat_grace > 0.05 {
                        crate::exec::nav::cool_at_transit_stop(
                            client,
                            refusal.shade_pt,
                            cool_floor_k,
                            None,
                            0.0,
                            ctx,
                        )
                        .await?;
                    }
                    cooled_at_sun_edge = true;
                    let after_cool = ctx.read(client).await?;
                    let proj_now = ghost_world::thermal::predict_shell_heat_exposure(
                        &cool_tm,
                        after_cool.internal_k,
                        after_cool.heat_grace,
                        after_cool.heat_triggered,
                        refusal.overheat_at_k,
                        refusal.remaining_s,
                        0,
                        30.0,
                        true,
                    );
                    if !proj_now.triggers_injury
                        && proj_now.peak_grace <= ghost_world::thermal::SAFE_PEAK_GRACE + 1e-4
                    {
                        continue;
                    }
                }
                let retreat_note = if retreat_in_shade && retreat_hits == 0 {
                    "returned to shade".to_owned()
                } else if retreat_in_shade {
                    format!("returned to shade after {retreat_hits} collision(s)")
                } else if retreat_hits > 0 {
                    format!(
                        "retreat ended sunlit at {:.0} K after {retreat_hits} collision(s)",
                        shaded_snap.external_k
                    )
                } else {
                    format!("retreat ended sunlit at {:.0} K", shaded_snap.external_k)
                };
                ctx.options.log_decision(
                    "route_too_hot",
                    json!({
                        "remaining_m": refusal.remaining_m.round(),
                        "cruise_mps": refusal.cruise_mps.round(),
                        "remaining_s": refusal.remaining_s.round(),
                        "sunlit_k": refusal.sunlit_k_env.round(),
                        "internal_k": refusal.internal_k.round(),
                        "peak_k": refusal.peak_k.round(),
                        "peak_grace": (refusal.peak_grace * 100.0).round() / 100.0,
                        "overheat_at_k": refusal.overheat_at_k.round(),
                        "retreat_in_shade": retreat_in_shade,
                        "retreat_hits": retreat_hits,
                        "retreat_waypoints": retreat_pts.len(),
                    }),
                );
                return Err(crate::exec::nav::NoWay(format!(
                    "too_hot: remaining sunlit route ({:.0} m at {:.0} m/s, ~{:.0} s) in {:.0} K sunlight would reach {:.0} K (grace {:.2} > {:.2}, overheat {:.0} K) from {:.0} K; {retreat_note} (max safe sunlit leg from cold is {:.0} m; carry at least {} Thermal Salve(s) or fit an online Leap + Leap Booster)",
                    refusal.remaining_m,
                    refusal.cruise_mps,
                    refusal.remaining_s,
                    refusal.sunlit_k_env,
                    refusal.peak_k,
                    refusal.peak_grace,
                    ghost_world::thermal::SAFE_PEAK_GRACE,
                    refusal.overheat_at_k,
                    refusal.internal_k,
                    refusal.max_safe_cold_m,
                    refusal.needed_salves,
                ))
                .into());
            }
        }
    }
    Ok(WayOutcome::Arrived)
}

/// Logs `decision/route_leg_hit` when a polyline leg stops short so missed interior obstacles
/// (ball ID, type, gap, leg index, and distance along the leg) can be fed back to the detour hook.
async fn log_route_leg_hit(
    client: &mut impl GhostClient,
    leg_index: usize,
    leg_count: usize,
    from: Option<Vec3>,
    to: Vec3,
    remaining_m: f64,
    ctx: &ExecContext<'_>,
) {
    let at = ctx.seen.as_ref().and_then(|s| s.position);
    let leg_length_m = from.map(|f| norm(sub(to, f)));
    let distance_along_leg_m = match (from, at) {
        (Some(f), Some(p)) => Some(norm(sub(p, f))),
        (Some(f), None) => Some((norm(sub(to, f)) - remaining_m).max(0.0)),
        _ => None,
    };
    let collision_ev = client
        .recent_events("collision", Duration::from_secs(5))
        .and_then(|evs| evs.into_iter().last());
    let had_collision_event = collision_ev.is_some();
    let mut obstacle_ball_id = collision_ev.as_ref().and_then(|ev| {
        let p = &ev["payload"];
        p["ball_id"]
            .as_str()
            .or_else(|| p["other_ball_id"].as_str())
            .or_else(|| p["collider_ball_id"].as_str())
            .map(str::to_owned)
            .or_else(|| {
                p["ball_id"]
                    .as_u64()
                    .or_else(|| p["other_ball_id"].as_u64())
                    .map(|n| n.to_string())
            })
    });
    let mut obstacle_type_name = collision_ev.as_ref().and_then(|ev| {
        let p = &ev["payload"];
        p["type_name"]
            .as_str()
            .or_else(|| p["name"].as_str())
            .map(str::to_owned)
    });
    let mut obstacle_gap_m: Option<f64> = None;
    if obstacle_ball_id.is_none()
        && let Ok(listed) = client.call("list_collision_objects", json!({"reach": 500.0})).await
        && let Some(nearest) = listed["objects"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|o| o["gap"].as_f64().is_some_and(|g| g > 0.0))
            .min_by(|a, b| {
                a["gap"]
                    .as_f64()
                    .unwrap_or(f64::INFINITY)
                    .total_cmp(&b["gap"].as_f64().unwrap_or(f64::INFINITY))
            })
    {
        obstacle_ball_id = nearest["ball_id"]
            .as_str()
            .map(str::to_owned)
            .or_else(|| nearest["ball_id"].as_u64().map(|n| n.to_string()));
        obstacle_type_name = nearest["type_name"]
            .as_str()
            .or_else(|| nearest["name"].as_str())
            .map(str::to_owned);
        obstacle_gap_m = nearest["gap"].as_f64();
    }
    ctx.options.log_decision(
        "route_leg_hit",
        json!({
            "leg_index": leg_index,
            "leg_count": leg_count,
            "from": from,
            "to": to,
            "at": at,
            "leg_length_m": leg_length_m,
            "distance_along_leg_m": distance_along_leg_m,
            "remaining_m": remaining_m,
            "had_collision_event": had_collision_event,
            "obstacle_ball_id": obstacle_ball_id,
            "obstacle_type_name": obstacle_type_name,
            "obstacle_gap_m": obstacle_gap_m,
        }),
    );
}

/// Flies straight at a point until the ship is within `near_m` of it or its flight ends, and returns how
/// far off it is then.
pub(crate) async fn fly_straight(
    client: &mut impl GhostClient,
    point: Vec3,
    near_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<f64> {
    match fly_straight_leg(client, None, point, near_m, 0.0, false, None, None, None, None, None, 0, 1, ctx).await? {
        LegOutcome::Ended(left_m) => Ok(left_m),
        LegOutcome::Circling | LegOutcome::TooHotInSun(_) | LegOutcome::ObstacleInWay(_) => {
            unreachable!("a single leg runs without sun-edge guard or obstacle watch")
        }
    }
}

/// One leg of a way. The game's flight goes on when the leg is over, and comes to rest `stop_m` from the point.
#[allow(clippy::too_many_arguments)]
async fn fly_straight_leg(
    client: &mut impl GhostClient,
    leg_start: Option<Vec3>,
    point: Vec3,
    near_m: f64,
    stop_m: f64,
    advance_if_passed: bool,
    mut sun_guard: Option<SunEdgeGuard<'_>>,
    mut obstacle_watch: Option<&mut ObstacleWatch<'_>>,
    next_point: Option<Vec3>,
    round_next: Option<Vec3>,
    max_speed_mps: Option<f64>,
    leg_index: usize,
    leg_count: usize,
    ctx: &mut ExecContext<'_>,
) -> Result<LegOutcome> {
    let tau_s = coast_tau_s(client).await;
    let corner = leg_start
        .zip(round_next)
        .and_then(|(from, next)| {
            CornerPlan::new(
                from,
                ctx.seen.as_ref().and_then(|s| s.position),
                point,
                next,
                near_m,
                max_speed_mps.unwrap_or(45.0),
                tau_s,
            )
        });
    let [x, y, z] = corner.map_or(point, |c| c.aim_point);
    let flight =
        json!({"ball_id": 0, "x": x, "y": y, "z": z, "distance": stop_m.max(1.0), "go_around": false});
    order_flight(client, flight).await.context("fly_to waypoint failed")?;
    let poll = ctx.options.poll_interval;
    let mut patience = Patience::new(ctx.options.max_flight_polls, poll);
    let mut wait = SOON.min(poll);
    let mut prev_pos: Option<Vec3> = None;
    let mut sun_entered_at: Option<Instant> = None;
    let mut sun_exposure_checked = false;
    // Only the legs of a planned way have a sun guard, and only for those can the ship plan again.
    let is_planned = sun_guard.is_some();
    let mut nearest_m = f64::INFINITY;
    let mut nearer_at = Instant::now() + CIRCLING_AFTER;
    loop {
        let goes_on = patience.wait(client, &["came_to_rest", "collision"], wait).await;
        let snap = ctx.look(client, "flying a route").await?;
        let left_m = snap.position.map_or(f64::INFINITY, |here| norm(sub(point, here)));
        if let Some(corner) = corner {
            if corner.ready_to_turn(point, snap.position, left_m, snap.speed, tau_s) {
                return Ok(LegOutcome::Ended(left_m));
            }
        } else if left_m <= near_m {
            return Ok(LegOutcome::Ended(left_m));
        }
        if let (Some(watch), Some(here)) = (obstacle_watch.as_deref_mut(), snap.position)
            && let Some(alert) = check_drifting_obstacle(
                client,
                &snap,
                leg_start,
                here,
                point,
                next_point,
                leg_index,
                leg_count,
                tau_s,
                watch,
                ctx,
            )
            .await
        {
            if alert.needs_brake {
                let _ = client.call("stop", json!({})).await;
            }
            return Ok(LegOutcome::ObstacleInWay(alert));
        }
        if let Some(ref mut guard) = sun_guard {
            if snap.is_shaded(ctx.limits.sunlit_k) {
                if let Some(pos) = snap.position {
                    if let Some(prev_shaded) = *guard.last_shaded_pos
                        && norm(sub(pos, prev_shaded)) >= 40.0
                    {
                        guard.deeper_shaded_pos = Some(prev_shaded);
                    }
                    *guard.last_shaded_pos = Some(pos);
                }
                sun_entered_at = None;
                sun_exposure_checked = false;
            } else if let Some(shade_pt) = guard.deeper_shaded_pos.or(*guard.last_shaded_pos)
                && !sun_exposure_checked
            {
                let entered = *sun_entered_at.get_or_insert_with(Instant::now);
                let confirmed = entered.elapsed() >= SUN_EDGE_CONFIRM
                    || snap.internal_k >= (snap.overheat_at_k - 100.0).max(100.0);
                if confirmed {
                    let remaining_m = left_m + length_m(&guard.way_after);
                    let corners: Vec<Vec3> = snap.position.into_iter().chain(guard.way_after.iter().copied()).collect();
                    let way = if snap.position.is_some() { Way::Laid(&corners) } else { Way::Unknown };
                    if let Some(refusal) =
                        check_sun_edge_infeasible(client, &snap, shade_pt, remaining_m, way, ctx).await
                    {
                        let _ = client.call("stop", json!({})).await;
                        return Ok(LegOutcome::TooHotInSun(refusal));
                    }
                    sun_exposure_checked = true;
                }
            }
        }
        // If an intermediate waypoint slipped slightly astern as we flew past it within `missed_m`,
        // advance smoothly to the next waypoint instead of braking and turning 180 degrees.
        if advance_if_passed
            && left_m <= missed_m(near_m)
            && snap.speed > AT_REST_MPS
            && let (Some(prev), Some(here)) = (prev_pos, snap.position)
        {
            let step_vec = sub(here, prev);
            if norm(step_vec) > 1.0 && dot(step_vec, sub(point, here)) < 0.0 {
                return Ok(LegOutcome::Ended(left_m));
            }
        }
        if left_m < nearest_m - NEARER_M {
            if nearest_m.is_finite() {
                nearer_at = Instant::now();
            }
            nearest_m = left_m;
        } else if snap.speed <= AT_REST_MPS {
            // It turns on the spot before it sets off.
            nearer_at = Instant::now();
        } else if is_planned
            && snap.position.is_some()
            && Instant::now().saturating_duration_since(nearer_at) >= CIRCLING_AFTER
        {
            ctx.options.log_decision(
                "route_leg_circling",
                json!({
                    "leg_index": leg_index,
                    "leg_count": leg_count,
                    "to": point,
                    "at": snap.position,
                    "remaining_m": left_m.round(),
                    "nearest_m": nearest_m.round(),
                    "speed_mps": snap.speed.round(),
                }),
            );
            return Ok(LegOutcome::Circling);
        }
        prev_pos = snap.position;
        let flight = client.call("get_flight_input", json!({})).await?;
        if !goes_on || flight["guided"]["flight"].is_null() {
            let _ = client.call("stop", json!({})).await;
            return Ok(LegOutcome::Ended(left_m));
        }
        wait = if let Some(corner) = corner {
            if left_m <= corner.room_m {
                SOON.min(poll)
            } else {
                let cruise_s = (left_m - corner.room_m) / snap.speed.max(1.0);
                let dt = Duration::from_secs_f64(
                    (cruise_s * 0.5).clamp(SOON.as_secs_f64(), poll.as_secs_f64().max(SOON.as_secs_f64())),
                );
                up_to(dt, poll)
            }
        } else {
            arrival_due(left_m, near_m, snap.speed, tau_s, poll)
        };
    }
}

/// Scans all directions with a thin and a hull-width `look_around` sweep, returning how far each is free.
async fn look_all_round(client: &mut impl GhostClient, radius_m: f64) -> Result<Vec<(Vec3, f64)>> {
    let mut room: BTreeMap<String, (Vec3, f64)> = BTreeMap::new();
    // A wide look misses what is closer than its width, and a thin one what the hull would graze.
    for width in [0.0, radius_m.clamp(8.0, 20.0)] {
        let args = json!({"directions": "all", "reach": LOOK_M, "width": width});
        let around = client.call("look_around", args).await?;
        for look in around["looks"].as_array().into_iter().flatten() {
            let Some(direction) = parse_vec3(&look["direction"]) else { continue };
            let free_m = look["distance"].as_f64().unwrap_or(LOOK_M);
            let name = look["name"].as_str().unwrap_or_default().to_owned();
            let seen = room.entry(name).or_insert((direction, free_m));
            seen.1 = seen.1.min(free_m);
        }
    }
    Ok(room.into_values().collect())
}

/// The shortest obstacle distance across all directions and the clearest `(direction, free_m)`.
async fn scan_open_room(
    client: &mut impl GhostClient,
    radius_m: f64,
) -> Result<(f64, Option<(Vec3, f64)>)> {
    let room = look_all_round(client, radius_m).await?;
    let min_free = room.iter().map(|(_, d)| *d).fold(f64::INFINITY, f64::min);
    let most = room.into_iter().max_by(|a, b| a.1.total_cmp(&b.1));
    Ok((min_free, most))
}

/// Stops the ship and looks for a place close by with more room than it has. `None` when no look shows one.
async fn find_clearer_place(
    client: &mut impl GhostClient,
    radius_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Option<Vec3>> {
    let Some(here) = come_to_rest(client, ctx).await?.position else { return Ok(None) };
    let room = look_all_round(client, radius_m).await.unwrap_or_default();
    Ok(clearer_place(here, &room))
}

/// The place a short move away that is farthest from all that the looks met. On the way there the ship comes no
/// closer to any of it than the nearest is now, and never goes as far as what the look in its direction met.
fn clearer_place(here: Vec3, room: &[(Vec3, f64)]) -> Option<Vec3> {
    let met: Vec<Vec3> = room
        .iter()
        .filter(|(_, free_m)| *free_m < LOOK_M)
        .map(|(direction, free_m)| add(here, scale(*direction, *free_m)))
        .collect();
    if met.is_empty() {
        return None;
    }
    let nearest_m = |from: Vec3, to: Vec3| {
        met.iter().map(|at| point_to_segment_distance(*at, from, to)).fold(f64::INFINITY, f64::min)
    };
    let now_m = nearest_m(here, here);
    room.iter()
        .flat_map(|(direction, free_m)| {
            let steps = CLEAR_STEPS_M.into_iter().filter(move |step_m| step_m < free_m);
            steps.map(move |step_m| add(here, scale(*direction, step_m)))
        })
        .filter(|place| nearest_m(here, *place) >= now_m - 0.1)
        .map(|place| (place, nearest_m(place, place)))
        .filter(|(_, room_m)| *room_m >= now_m + CLEAR_GAIN_M)
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(place, _)| place)
}

/// Outcome of trying to back away from a touched structure.
pub(crate) struct BackOffOutcome {
    /// Best clear backoff point found via `look_around` when a direction has at least 30 m free.
    pub(crate) clear_point: Option<Vec3>,
    /// Actual distance moved during the straight backoff flight.
    pub(crate) moved_m: f64,
}

/// When an obstacle is within `touch_m` in any `look_around` direction, flies straight into the
/// clearest open direction up to `max_step_m`. Returns `Ok(None)` if no obstacle is within `touch_m`.
pub(crate) async fn back_off_if_touching(
    client: &mut impl GhostClient,
    touch_m: f64,
    max_step_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Option<BackOffOutcome>> {
    let ship = client.call("get_ship_state", json!({})).await?;
    let here = parse_vec3(&ship["position"]).context("ship position unavailable")?;
    let radius_m = ship["radius"].as_f64().unwrap_or(30.0);
    let (min_free, most) = scan_open_room(client, radius_m).await?;
    if min_free > touch_m {
        return Ok(None);
    }
    let Some((direction, free_m)) = most.filter(|(_, d)| *d >= 30.0) else {
        return Ok(Some(BackOffOutcome { clear_point: None, moved_m: 0.0 }));
    };
    let open = add(here, scale(direction, (free_m / 2.0).min(max_step_m)));
    let _ = fly_straight(client, open, END_M, ctx).await;
    let after = client
        .call("get_ship_state", json!({}))
        .await
        .ok()
        .and_then(|s| parse_vec3(&s["position"]))
        .unwrap_or(here);
    Ok(Some(BackOffOutcome { clear_point: Some(open), moved_m: norm(sub(after, here)) }))
}

/// Moves a ship that is stuck at a wall to where it has the most room.
/// Keeps `ctx.cached_surroundings` warm across retries (translated by ship motion in
/// `surroundings_inner`) so re-planning does not pay a fresh rate-limited collision sweep.
async fn back_off(client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<()> {
    let ship = client.call("get_ship_state", json!({})).await?;
    let here = parse_vec3(&ship["position"]).context("ship position unavailable")?;
    let radius_m = ship["radius"].as_f64().unwrap_or(30.0);
    let (_, most) = scan_open_room(client, radius_m).await?;
    let (direction, free_m) = most.context("look_around shows no direction")?;
    let open = add(here, scale(direction, (free_m / 2.0).min(BACK_OFF_M)));
    fly_straight(client, open, END_M, ctx).await.map(drop)
}

/// Lightweight escape-only waypoint planner for sublight shade escapes inside enclosing large
/// structures (such as a Creche). Returns `Ok(DetourReply::Clear)` immediately without sampling
/// geometry when the ship is not inside an enclosing large structure, and reuses `cached` across
/// shade candidates in the same structure so subsequent queries pay zero collision-shape sweeps.
pub async fn plan_escape_waypoints(
    client: &mut impl GhostClient,
    hook: &WaypointDetourHook,
    point: Vec3,
    cached: &mut Option<CachedSurroundings>,
    ship_pos: Vec3,
    solar_system_id: u64,
) -> Result<DetourReply> {
    let surroundings = if let Some(c) = cached.as_ref()
        && c.solar_system_id == solar_system_id
        && c.sampled_time.elapsed() <= SURROUNDINGS_CACHE_AGE
        && norm(sub(ship_pos, c.sampled_at)) <= SURROUNDINGS_CACHE_MOVE_M
    {
        translate_surroundings(&c.surroundings, sub(c.sampled_at, ship_pos))
    } else {
        let listed = client.call("list_collision_objects", json!({})).await?;
        let mut objects = listed["objects"].as_array().cloned().unwrap_or_default();
        let enclosing: Vec<Value> = objects
            .iter()
            .filter(|o| {
                parts(o) > LARGE_PARTS
                    && o["type_name"] != "Dungeon Decor"
                    && !o["gap"].as_f64().is_some_and(|g| g > 0.0)
            })
            .cloned()
            .collect();
        if enclosing.is_empty() {
            return Ok(DetourReply::Clear);
        }
        let mut samples = Vec::new();
        for large in &enclosing {
            let args = json!({"ball_id": large["ball_id"], "max_triangles": 100});
            if let Ok(sample) = client.call("get_collision_shapes", args).await {
                samples.push(sample);
            }
        }
        if samples.is_empty() {
            return Ok(DetourReply::Clear);
        }
        for decor in objects.iter().filter(|o| {
            o["type_name"] == "Dungeon Decor"
                && !o["gap"].as_f64().is_some_and(|g| g > 0.0)
                && o["triangles"].as_u64().is_some_and(|t| t > 100)
        }) {
            let args = json!({"ball_id": decor["ball_id"], "max_triangles": 100});
            if let Ok(sample) = client.call("get_collision_shapes", args).await {
                samples.push(sample);
            }
        }
        let sampled_at = client
            .call("get_ship_state", json!({}))
            .await
            .ok()
            .and_then(|s| parse_vec3(&s["position"]))
            .unwrap_or(ship_pos);
        attach_nearby_obstacle_positions(client, &mut objects, sampled_at).await;
        let around = Surroundings { objects, samples };
        *cached = Some(CachedSurroundings {
            solar_system_id,
            sampled_at,
            sampled_time: Instant::now(),
            surroundings: around.clone(),
            enclosing_only: true,
        });
        translate_surroundings(&around, sub(sampled_at, ship_pos))
    };

    let ship_state = client.call("get_ship_state", json!({})).await.ok();
    let ship_radius_m = ship_state
        .as_ref()
        .and_then(|s| s["radius"].as_f64())
        .unwrap_or(30.0);
    let own_ball_id = ship_state.as_ref().and_then(|s| ball_id_str(&s["ball_id"]));
    let balls = collect_nearby_floating_balls(
        client,
        ship_pos,
        point,
        own_ball_id.as_deref(),
        None,
        Some(&surroundings.objects),
    )
    .await;
    let query = DetourQuery {
        solar_system_id,
        from: ship_pos,
        to: point,
        ship_radius_m,
        surroundings: Some(surroundings),
        saved_site: false,
        balls,
    };
    hook.clone().with_timeout(PLAN_TIME).query(&query).await
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::exec::creche_game::CrecheGame;
    use crate::exec::flight::fly_object_guarded;
    use crate::exec::leap_game::LeapGame;
    use crate::resolve::object_ball_id;
    use crate::runner::RunOptions;

    const START: Vec3 = [500_000.0, 0.0, 0.0];
    const HALL: Vec3 = [500_000.0, 0.0, 900.0];
    const DOOR: Vec3 = [500_700.0, 0.0, 900.0];
    const END: Vec3 = [500_700.0, 800.0, 900.0];

    /// Options with a hook that writes down what it is asked and gives these answers in turn.
    /// Open-space `travel_styled` queries (neither `saved_site` nor `surroundings`) exit non-zero
    /// immediately without touching `asked`, so `plan_way` answers stay deterministic under load.
    fn hook_that_says(answers: Vec<DetourReply>) -> (RunOptions, impl Fn() -> Vec<DetourQuery>) {
        let dir = tempfile::tempdir().unwrap();
        let answers: Vec<String> = answers.iter().map(|a| serde_json::to_string(a).unwrap()).collect();
        std::fs::write(dir.path().join("answers"), answers.join("\n") + "\n").unwrap();
        let asked = dir.path().join("asked");
        let script = format!(
            r#"cd {} && q=$(cat) && case "$q" in *'"saved_site":true'*|*'"surroundings":{{'*) printf '%s\n' "$q" >> asked && sed -n "$(wc -l < asked | tr -d ' ')p" answers ;; *) exit 1 ;; esac"#,
            dir.path().display()
        );
        let command = vec!["sh".into(), "-c".into(), script];
        let hook = WaypointDetourHook::from_command(command, Duration::from_secs(5));
        let opts = RunOptions { detour_hook: Some(hook), ..RunOptions::default() };
        let queries = move || {
            let _kept = &dir;
            let asked = std::fs::read_to_string(&asked).unwrap_or_default();
            // A Leap waits a moment only for the hook, and the end of that can cut a line short.
            asked.lines().filter_map(|line| serde_json::from_str(line).ok()).collect()
        };
        (opts, queries)
    }

    fn way(waypoints: &[Vec3]) -> DetourReply {
        DetourReply::RockPath { waypoints: waypoints.to_vec(), turn_radii_m: None }
    }

    fn ship_in_the_hull() -> CrecheGame {
        CrecheGame::new(LeapGame::new(START, HALL, 60.0), Vec::new())
    }

    #[tokio::test(start_paused = true)]
    async fn a_route_goes_from_point_to_point_of_the_way_the_hook_plans() {
        let (opts, queries) = hook_that_says(vec![DetourReply::UnknownSite, way(&[HALL, DOOR, END])]);
        let mut game = ship_in_the_hull();
        game.ship.velocity = [0.0, 0.0, 70.0];
        let mut ctx = ExecContext::new(0.0, &opts);
        fly_route(&mut game, END, 100.0, &mut ctx).await.unwrap();

        let legs: Vec<Vec3> = game.ship.flown_from.iter().map(|leg| leg.1).collect();
        assert_eq!(legs.len(), 3);
        for (turned_at, corner) in legs[1..].iter().zip([HALL, DOOR]) {
            assert!(norm(sub(*turned_at, corner)) <= 18.0, "{turned_at:?} for {corner:?}");
        }
        let left_m = norm(sub(game.ship.position, END));
        assert!((50.0..=100.0).contains(&left_m), "there at {left_m} m");

        let queries = queries();
        assert_eq!(queries.len(), 2);
        assert!(queries[0].saved_site && queries[0].surroundings.is_none());
        // The ship was under way, and the hook has to know where it stands.
        assert!(norm(sub(queries[1].from, legs[0])) < 1.0, "{:?} and {:?}", queries[1].from, legs[0]);
        assert_eq!(queries[1].to, END);
        assert!(!queries[1].saved_site);
        let around = queries[1].surroundings.as_ref().unwrap();
        assert_eq!((around.objects.len(), around.samples.len()), (3, 1));
    }

    #[tokio::test(start_paused = true)]
    async fn a_way_ends_at_the_last_corner_when_that_is_near_enough_and_the_ship_stays_there() {
        for (gap_m, legs, rests_m) in [(1_000.0, 2, 780.0..=820.0), (100.0, 3, 45.0..=55.0)] {
            let (opts, _queries) = hook_that_says(vec![way(&[HALL, DOOR, END])]);
            let mut game = ship_in_the_hull();
            fly_route(&mut game, END, gap_m, &mut ExecContext::new(0.0, &opts)).await.unwrap();
            assert_eq!(game.ship.flown_from.len(), legs, "gap {gap_m}");
            game.wait_event(&[], Duration::from_secs(60)).await.unwrap();
            let left_m = norm(sub(game.ship.position, END));
            assert!(rests_m.contains(&left_m), "gap {gap_m}: at rest {left_m} m from the end");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_turns_as_late_as_the_hook_says_and_leaves_out_none_of_its_points() {
        let halfway = [500_350.0, 0.0, 900.0];
        let tight = DetourReply::RockPath {
            waypoints: vec![HALL, halfway, DOOR, END],
            turn_radii_m: Some(vec![6.0, 9.0, 4.0, 0.0]),
        };
        let (opts, _queries) = hook_that_says(vec![tight]);
        let mut game = ship_in_the_hull();
        fly_route(&mut game, END, 100.0, &mut ExecContext::new(0.0, &opts)).await.unwrap();
        let legs: Vec<Vec3> = game.ship.flown_from.iter().map(|leg| leg.1).collect();
        assert_eq!(legs.len(), 4);
        for (turned_at, (corner, near_m)) in legs[1..].iter().zip([(HALL, 6.0), (halfway, 9.0), (DOOR, 4.0)]) {
            assert!(norm(sub(*turned_at, corner)) <= near_m, "{turned_at:?} for {corner:?}");
        }
        assert!(norm(sub(game.ship.position, END)) <= 100.0);
    }

    /// Flies to a point by the plans of `plan`. The ship gets no nearer than 45 m to each of `corners` in turn, and circles
    /// it until it is told to stop or to fly elsewhere. Returns the game, when each circle began, and how the flight ended.
    async fn fly_in_circles(
        corners: Vec<Vec3>,
        point: Vec3,
        plan: impl Fn(Vec3) -> Vec<Vec3> + Send + Sync + 'static,
    ) -> (CrecheGame, Vec<f64>, Result<Value>) {
        const CIRCLE_M: f64 = 45.0;
        const CIRCLE_MPS: f64 = 18.0;

        struct CirclingGame {
            inner: CrecheGame,
            corners: Vec<Vec3>,
            begun_s: Vec<f64>,
            flies: bool,
            circles: bool,
        }

        impl CirclingGame {
            fn circle(&mut self) {
                let Some(&corner) = self.corners.first() else { return };
                let ship = &mut self.inner.ship;
                if !self.circles {
                    if !self.flies || norm(sub(ship.position, corner)) > CIRCLE_M {
                        return;
                    }
                    self.circles = true;
                    self.begun_s.push(ship.time_s);
                }
                let since_s = self.begun_s[self.begun_s.len() - 1];
                let (sin, cos) = ((ship.time_s - since_s) * CIRCLE_MPS / CIRCLE_M).sin_cos();
                ship.position = add(corner, scale([sin, 0.0, -cos], CIRCLE_M));
                ship.velocity = scale([cos, 0.0, sin], CIRCLE_MPS);
            }
        }

        impl GhostClient for CirclingGame {
            type Beside = <CrecheGame as GhostClient>::Beside;
            async fn beside(&self) -> Result<Self::Beside> {
                self.inner.beside().await
            }
            fn holds_lease(&self) -> bool {
                self.inner.holds_lease()
            }
            async fn try_claim(&mut self, holder: &str, lease_s: u32) -> Result<Value> {
                self.inner.try_claim(holder, lease_s).await
            }
            async fn release(&mut self) -> Result<()> {
                self.inner.release().await
            }
            async fn call(&mut self, command: &str, args: Value) -> Result<Value> {
                self.circle();
                if matches!(command, "stop" | "fly_to") {
                    self.flies = command == "fly_to";
                    if std::mem::take(&mut self.circles) {
                        self.corners.remove(0);
                    }
                }
                let reply = self.inner.call(command, args).await;
                self.circle();
                reply
            }
            async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
                let mut left = timeout;
                while !left.is_zero() {
                    let slice = left.min(Duration::from_millis(100));
                    left -= slice;
                    let event = self.inner.wait_event(names, slice).await?;
                    self.circle();
                    if event.is_some() {
                        return Ok(event);
                    }
                }
                Ok(None)
            }
            fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
                self.inner.kept()
            }
            fn since_landing(&self) -> Option<Duration> {
                self.inner.since_landing()
            }
            fn set_harmless(&self, ids: std::collections::HashSet<String>) {
                self.inner.set_harmless(ids);
            }
            fn is_in_front(&self) -> Option<bool> {
                self.inner.is_in_front()
            }
            fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>> {
                self.inner.recent_events(name, within)
            }
        }

        // So tight that 45 m from a corner is not there yet.
        let hook = WaypointDetourHook::in_process(move |query| {
            let waypoints = plan(query.from);
            let turn_radii_m = Some(vec![6.0; waypoints.len()]);
            Ok(DetourReply::RockPath { waypoints, turn_radii_m })
        });
        let opts = RunOptions { detour_hook: Some(hook), ..RunOptions::default() };
        let mut inner = ship_in_the_hull();
        inner.ship.cruise_mps = CIRCLE_MPS;
        inner.ship.mass_kg = 1.0 / 2.1e-6; // 1 s of velocity lag
        inner.ship.may_wait_s = f64::INFINITY;
        let mut game = CirclingGame { inner, corners, begun_s: Vec::new(), flies: false, circles: false };
        let flown = fly_route(&mut game, point, 100.0, &mut ExecContext::new(0.0, &opts)).await;
        (game.inner, game.begun_s, flown)
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_that_circles_corner_after_corner_goes_on_to_the_next_leg_each_time() {
        let corners = [HALL, DOOR, END];
        let goal = add(END, [800.0, 0.0, 0.0]);
        // From beside a corner the way to the next one is clear.
        let plan = move |from: Vec3| {
            let flown = corners.iter().position(|corner| norm(sub(from, *corner)) <= 90.0).map_or(0, |at| at + 1);
            corners[flown..].iter().copied().chain([goal]).collect::<Vec<Vec3>>()
        };
        let (game, begun_s, flown) = fly_in_circles(corners.to_vec(), goal, plan).await;
        flown.unwrap();

        let legs = &game.ship.flown_from;
        assert_eq!((begun_s.len(), legs.len()), (3, 4), "{legs:?}");
        for (since_s, next) in begun_s.iter().zip(&legs[1..]) {
            let circled_s = next.0 - since_s;
            assert!(circled_s <= 15.0, "set off for the next corner after {circled_s:.1} s");
        }
        assert!(norm(sub(game.ship.position, goal)) <= 100.0);
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_that_circles_the_same_corner_every_time_gives_up() {
        let (_, begun_s, flown) = fly_in_circles(vec![HALL; 9], END, |_| vec![HALL, DOOR, END]).await;
        let err = flown.unwrap_err();
        assert!(err.to_string().contains("circled"), "{err:#}");
        assert_eq!(begun_s.len(), ROUTE_TRIES);
    }

    #[test]
    fn the_hooks_radii_only_ever_make_a_turn_later() {
        let points = [[1_000.0, 0.0, 0.0], [2_000.0, 200.0, 0.0], [2_000.0, 900.0, 0.0]];
        let near = |radii: Option<&[f64]>| -> Vec<f64> {
            turns(Some([0.0; 3]), &points, radii).iter().map(|turn| turn.near_m).collect()
        };
        assert_eq!(near(None), [TURN_GENTLE_M, TURN_M, END_M]);
        assert_eq!(near(Some(&[60.0, 5.0, 0.0])), [60.0, 5.0, END_M]);
        assert_eq!(near(Some(&[500.0, 500.0, 0.0])), [TURN_GENTLE_M, TURN_M, END_M]);
        // A list that does not fit the points says nothing about them.
        assert_eq!(near(Some(&[5.0])), near(None));
        assert_eq!((missed_m(5.0), missed_m(TURN_M), missed_m(90.0)), (TURN_M, MISSED_M, 90.0));
    }

    fn times(game: &CrecheGame, command: &str) -> usize {
        game.ship.calls.get(command).copied().unwrap_or(0)
    }

    #[tokio::test(start_paused = true)]
    async fn a_way_through_a_kept_structure_needs_no_look_round() {
        let (opts, queries) = hook_that_says(vec![way(&[HALL, DOOR, END])]);
        let mut game = ship_in_the_hull();
        fly_route(&mut game, END, 100.0, &mut ExecContext::new(0.0, &opts)).await.unwrap();
        assert!(norm(sub(game.ship.position, END)) <= 100.0);
        assert_eq!(game.ship.flown_from.len(), 3);
        assert_eq!(queries().len(), 1);
        for command in ["list_collision_objects", "get_collision_shapes", "get_direction"] {
            assert_eq!(times(&game, command), 0, "{command}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_that_is_fast_in_another_direction_stops_before_it_takes_a_kept_way() {
        for (velocity, asked) in [([0.0, 0.0, 70.0], 1), ([70.0, 0.0, 0.0], 2)] {
            let (opts, queries) = hook_that_says(vec![way(&[HALL, DOOR, END]), way(&[HALL, DOOR, END])]);
            let mut game = ship_in_the_hull();
            game.ship.velocity = velocity;
            fly_route(&mut game, END, 100.0, &mut ExecContext::new(0.0, &opts)).await.unwrap();
            let queries = queries();
            assert_eq!(queries.len(), asked, "{velocity:?}");
            assert!(queries.iter().all(|query| query.saved_site));
            assert_eq!(times(&game, "list_collision_objects"), 0);
            if asked == 2 {
                let begun = game.ship.flown_from[0].1;
                assert!(norm(sub(queries[1].from, begun)) < 1.0, "{:?} and {begun:?}", queries[1].from);
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_hook_that_knows_no_way_through_a_kept_structure_is_told_the_surroundings() {
        // An older hook answers for the rocks it has kept, or not at all.
        for old in [DetourReply::Shut { reason: None }, DetourReply::Clear, DetourReply::LeapVia { point: DOOR }, way(&[])] {
            let (opts, queries) = hook_that_says(vec![old.clone(), way(&[HALL, DOOR, END])]);
            let mut game = ship_in_the_hull();
            fly_route(&mut game, END, 100.0, &mut ExecContext::new(0.0, &opts)).await.unwrap();
            assert_eq!(queries().len(), 2, "{old:?}");
            assert!(queries()[1].surroundings.is_some());
        }
        let command = "read q; case $q in *saved_site*) exit 1;; esac; echo '{\"kind\":\"shut\",\"reason\":\"looked\"}'";
        let hook = WaypointDetourHook::from_command(
            vec!["sh".into(), "-c".into(), command.into()],
            Duration::from_secs(5),
        );
        let opts = RunOptions { detour_hook: Some(hook), ..RunOptions::default() };
        let err = fly_route(&mut ship_in_the_hull(), END, 100.0, &mut ExecContext::new(0.0, &opts)).await.unwrap_err();
        assert!(err.to_string().contains("looked"), "{err:#}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_that_misses_a_point_backs_off_and_plans_again() {
        let (opts, queries) = hook_that_says(vec![way(&[HALL, DOOR, END]), way(&[DOOR, END])]);
        let mut game = ship_in_the_hull();
        game.short_flights = 1;
        let mut ctx = ExecContext::new(0.0, &opts);
        fly_route(&mut game, END, 50.0, &mut ctx).await.unwrap();
        assert!(norm(sub(game.ship.position, END)) <= 50.0);
        // The first flight ended 300 m short, and there was the most room to the left.
        let from = queries()[1].from;
        let missed = game.ship.flown_from[1].1;
        assert!((250.0..=350.0).contains(&norm(sub(missed, HALL))), "{missed:?}");
        assert!(norm(sub(from, add(missed, [0.0, 0.0, 250.0]))) <= END_M, "{missed:?}, then {from:?}");
        assert_eq!(queries().len(), 2);
        // What the hook had kept did not get the ship there, so it is told what stands there now.
        assert!(queries()[0].saved_site && !queries()[1].saved_site);
        assert!(queries()[1].surroundings.is_some());
    }

    #[tokio::test(start_paused = true)]
    async fn a_route_fails_when_the_hook_finds_no_way() {
        let shut = DetourReply::Shut { reason: Some("exit shaft sealed".into()) };
        let (opts, _queries) = hook_that_says(vec![shut.clone(), shut]);
        let mut game = ship_in_the_hull();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = fly_route(&mut game, END, 50.0, &mut ctx).await.unwrap_err();
        assert!(err.to_string().contains("no way through"), "{err:#}");
        assert!(err.to_string().contains("exit shaft sealed"), "{err:#}");
        assert!(game.ship.flown_from.is_empty());

        let bare: DetourReply = serde_json::from_str(r#"{"kind":"shut"}"#).unwrap();
        assert_eq!(bare, DetourReply::Shut { reason: None });
        let with_reason: DetourReply =
            serde_json::from_str(r#"{"kind":"shut","reason":"A* budget exhausted"}"#).unwrap();
        assert_eq!(
            with_reason,
            DetourReply::Shut { reason: Some("A* budget exhausted".into()) }
        );
    }

    #[tokio::test(start_paused = true)]
    async fn the_game_steers_the_rest_of_the_way_to_an_object_and_where_the_hook_finds_none() {
        for (answer, legs) in [
            (way(&[HALL, DOOR, END]), 4),
            (DetourReply::Shut { reason: None }, 1),
            (DetourReply::Clear, 1),
        ] {
            let (opts, queries) = hook_that_says(vec![answer.clone()]);
            let mut game = ship_in_the_hull();
            game.ship.others.push(("thing", END, 30.0));
            let mut ctx = ExecContext::new(0.0, &opts);
            fly_near(&mut game, "thing", 150.0, &mut ctx).await.unwrap();
            let left_m = norm(sub(game.ship.position, END));
            assert!(left_m <= 190.0, "{answer:?}: there at {left_m} m");
            assert_eq!(game.ship.flown_from.len(), legs, "{answer:?}");
            assert!(norm(sub(queries()[0].to, END)) < 1.0);
        }
        let (opts, _queries) = hook_that_says(vec![DetourReply::Shut { reason: None }]);
        let mut game = ship_in_the_hull();
        fly_by(&mut game, END, 50.0, &mut ExecContext::new(0.0, &opts)).await.unwrap();
        assert!(norm(sub(game.ship.position, END)) <= 60.0);
    }

    /// Flies to a ship at `target` by these answers of the hook, and returns the game, the time taken and the error.
    async fn fly_to_partner(target: Vec3, answers: Vec<DetourReply>) -> (CrecheGame, f64, Option<String>) {
        let (opts, _queries) = hook_that_says(answers);
        let mut game = ship_in_the_hull();
        game.ship.players = vec![("Partner", target, [0.0; 3])];
        let id = object_ball_id(&game.call("list_ships", json!({})).await.unwrap()["ships"][0]).unwrap();
        let begun_s = game.ship.time_s;
        let flown = fly_object_guarded(&mut game, &id, 150.0, 0.0, &opts).await;
        let took_s = game.ship.time_s - begun_s;
        (game, took_s, flown.err().map(|err| format!("{err:#}")))
    }

    #[tokio::test(start_paused = true)]
    async fn a_flight_to_a_ship_goes_round_the_walls_and_leaps_over_open_space() {
        let behind = add(DOOR, [0.0, 30_000.0, 0.0]);
        let ahead = add(START, [0.0, 30_000.0, 0.0]);
        let far_door = add(START, [30_000.0, 0.0, 0.0]);
        let inside = add(far_door, [0.0, 0.0, 900.0]);
        let cases = [
            ("in the next hall", END, vec![way(&[HALL, DOOR, END])], 2, false),
            ("far off, behind walls", behind, vec![way(&[HALL, DOOR, behind])], 2, true),
            ("far off, no wall between", ahead, vec![way(&[ahead])], 0, true),
            ("inside, from far off", inside, vec![way(&[far_door, inside]), way(&[inside]), way(&[inside])], 2, true),
        ];
        // Inside, from far off: one order to aim the Leap, and one from where it ends short of the door.
        for (case, target, answers, legs, leaps) in cases {
            let (game, took_s, err) = fly_to_partner(target, answers).await;
            assert_eq!(err, None, "{case}");
            let left_m = norm(sub(game.ship.position, target));
            assert!(left_m <= 190.0, "{case}: {left_m}");
            assert!(took_s < 120.0, "{case}: {took_s} s");
            assert_eq!(!game.ship.engaged.is_empty(), leaps, "{case}");
            assert_eq!(game.ship.flown_from.len(), legs, "{case}: {:?}", game.ship.flown_from);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn hook_that_says_ignores_travel_styled_queries_across_20_consecutive_runs() {
        let far_door = add(START, [30_000.0, 0.0, 0.0]);
        let inside = add(far_door, [0.0, 0.0, 900.0]);
        for run in 0..20 {
            let (opts, queries) = hook_that_says(vec![
                way(&[far_door, inside]),
                way(&[inside]),
                way(&[inside]),
            ]);
            let mut game = ship_in_the_hull();
            game.ship.players = vec![("Partner", inside, [0.0; 3])];
            let id = object_ball_id(&game.call("list_ships", json!({})).await.unwrap()["ships"][0]).unwrap();
            fly_object_guarded(&mut game, &id, 150.0, 0.0, &opts)
                .await
                .unwrap_or_else(|err| panic!("run {run}: {err:#}"));
            let recorded = queries();
            assert_eq!(recorded.len(), 3, "run {run}: unexpected query count");
            assert!(
                recorded.iter().all(|q| q.saved_site || q.surroundings.is_some()),
                "run {run}: open-space travel_styled query leaked into asked"
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_flight_to_a_point_goes_round_the_walls_and_leaps_over_open_space() {
        let behind = add(DOOR, [0.0, 30_000.0, 0.0]);
        let ahead = add(START, [0.0, 30_000.0, 0.0]);
        let shut = || DetourReply::Shut { reason: None };
        for (case, target, answer, corners, leaps, arrives) in [
            ("in the next hall", END, way(&[HALL, DOOR, END]), 2, false, true),
            ("far off, behind walls", behind, way(&[HALL, DOOR, behind]), 2, true, true),
            ("far off, no wall between", ahead, way(&[ahead]), 0, true, true),
            ("in the next hall, shut", END, shut(), 0, false, false),
            ("far off, shut", behind, shut(), 0, false, false),
        ] {
            // The hook runs beside the test's clock, so the ship may have to ask more than once.
            let (opts, _queries) = hook_that_says(vec![answer; 9]);
            let mut game = ship_in_the_hull();
            let flown = fly_to_point(&mut game, target, 100.0, &mut ExecContext::new(0.0, &opts)).await;
            assert_eq!((flown.is_ok(), !game.ship.engaged.is_empty()), (arrives, leaps), "{case}: {flown:?}");
            let left_m = norm(sub(game.ship.position, if arrives { target } else { START }));
            assert!(left_m <= 150.0, "{case}: {left_m}");
            let turned = |corner: &Vec3| game.ship.flown_from.iter().any(|leg| norm(sub(leg.1, *corner)) <= 75.0);
            assert_eq!([HALL, DOOR].iter().filter(|corner| turned(corner)).count(), corners, "{case}: {:?}", game.ship.flown_from);
        }

        // What makes the end unsafe is seen before the ship sets out for the first corner.
        let beside = add(behind, [0.0, 0.0, 2_000.0]);
        for (why, star, raider) in
            [("extreme star heat", Some(beside), None), ("raiders are too close to it", None, Some(beside))]
        {
            let (mut opts, _queries) = hook_that_says(vec![way(&[HALL, DOOR, behind]); 9]);
            let mut game = ship_in_the_hull();
            if let Some(star) = star {
                let system = game.call("get_ship_state", json!({})).await.unwrap()["solar_system_id"].as_u64().unwrap();
                let mut atlas = ghost_world::Atlas::default();
                let sun = json!({"name": "Sun", "kind": "sun", "position": star, "sun_frostline_m": 1.0e6});
                atlas.system_mut(system).landmarks.push(serde_json::from_value(sun).unwrap());
                opts.atlas = Some(atlas);
            }
            game.ship.raiders.extend(raider.map(|place| ("Armilla", place, [0.0; 3])));
            let refused = fly_to_point(&mut game, behind, 100.0, &mut ExecContext::new(0.0, &opts)).await.unwrap_err();
            assert!(format!("{refused:#}").contains(why), "{refused:#}");
            assert!(norm(sub(game.ship.position, START)) <= 1.0, "{why}: {:?}", game.ship.position);
        }

        // Nothing large stands around, so nobody is asked for a way round it.
        let (opts, queries) = hook_that_says(Vec::new());
        let mut game = LeapGame::new(START, ahead, 60.0);
        fly_to_point(&mut game, ahead, 100.0, &mut ExecContext::new(0.0, &opts)).await.unwrap();
        let about_walls = queries().iter().filter(|query| query.saved_site || query.surroundings.is_some()).count();
        assert_eq!((about_walls, game.engaged.len()), (0, 1));
    }

    #[tokio::test(start_paused = true)]
    async fn a_flight_to_a_ship_behind_walls_with_no_way_round_does_not_start() {
        let shut = DetourReply::Shut { reason: None };
        let (game, _, err) = fly_to_partner(END, vec![shut.clone(), shut]).await;
        assert!(err.unwrap().contains("no way through"));
        assert!(norm(sub(game.ship.position, START)) <= 1.0, "{:?}", game.ship.position);
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_under_way_is_stopped_so_that_it_comes_to_rest() {
        let mut game = LeapGame::new(START, HALL, 0.0);
        let far = json!({"ball_id": 0, "x": START[0], "y": 0.0, "z": 9_000.0, "distance": 50.0, "go_around": true});
        game.call("fly_to", far).await.unwrap();
        game.pass(20.0).await;
        assert!(norm(game.velocity) > 50.0, "{:?}", game.velocity);
        let options = RunOptions::default();
        come_to_rest(&mut game, &mut ExecContext::new(0.0, &options)).await.unwrap();
        assert!(norm(game.velocity) <= AT_REST_MPS, "{:?}", game.velocity);
    }

    #[tokio::test(start_paused = true)]
    async fn no_leap_starts_inside_a_structure() {
        let far = add(END, [0.0, 15_000.0, 0.0]);
        let (opts, _queries) = hook_that_says(vec![DetourReply::Clear, DetourReply::Clear]);
        let mut game = ship_in_the_hull();
        game.ship.others.push(("thing", END, 30.0));
        let mut ctx = ExecContext::new(0.0, &opts);
        fly_by(&mut game, far, 50.0, &mut ctx).await.unwrap();
        assert!(norm(sub(game.ship.position, far)) <= 60.0);
        fly_near(&mut game, "thing", 150.0, &mut ctx).await.unwrap();
        assert!(norm(sub(game.ship.position, END)) <= 190.0);
        assert_eq!(game.ship.engaged.len(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn the_game_steers_where_nothing_large_stands_or_the_hook_knows_of_nothing() {
        for (inside, asked) in [(false, 1), (true, 2)] {
            let (opts, queries) = hook_that_says(vec![DetourReply::UnknownSite, DetourReply::Clear]);
            let mut game = ship_in_the_hull();
            game.inside = inside;
            let mut ctx = ExecContext::new(0.0, &opts);
            fly_route(&mut game, END, 50.0, &mut ctx).await.unwrap();
            assert_eq!((queries().len(), game.ship.flown_from.len()), (asked, 1));
            assert!(norm(sub(game.ship.position, END)) <= 100.0);
        }
    }

    #[test]
    fn derive_exit_point_places_exit_outside_nearest_bounding_face() {
        let hull = Hull {
            ball_id: "1".into(),
            type_name: "Creche 02".into(),
            spheres: vec![],
            boxes: vec![ghost_world::shapes::OrientedBox {
                center: [100.0, 200.0, 300.0],
                axes: [[1_000.0, 0.0, 0.0], [0.0, 400.0, 0.0], [0.0, 0.0, 1_500.0]],
            }],
            faces: vec![],
        };
        // Ship is near +Y face (200 + 400 = 600, distance 50 m) -> exits at Y = 600 + 2000 = 2600.
        let exit = derive_exit_point(&[hull], [100.0, 550.0, 300.0]).unwrap();
        assert_eq!(exit, [100.0, 2_600.0, 300.0]);
        assert!(derive_exit_point(&[], [0.0; 3]).is_none());
    }

    #[test]
    fn a_ship_can_stand_inside_what_is_large_or_wide_and_near() {
        let object = |kind: &str, boxes: u64, radius_m: f64, gap_m: f64| {
            has_inside(&json!({"type_name": kind, "boxes": boxes, "pieces": 0, "radius": radius_m, "gap": gap_m}))
        };
        assert!(object("Creche 01", 360, 40_000.0, 3_000.0));
        assert!(object("Shipyard", 17, 187.0, 71.0));
        assert!(!object("Shipyard", 17, 187.0, 5_000.0));
        assert!(!object("Pipe", 1, 187.0, 71.0) && !object("Crate", 6, 20.0, 71.0));
        assert!(!object("Dungeon Decor", 360, 40_000.0, 0.0));
    }

    #[test]
    fn simplify_waypoints_drops_collinear_points_and_keeps_corners() {
        let from = [0.0, 0.0, 0.0];
        let chain = vec![
            [1_000.0, 0.0, 0.0],
            [2_000.0, 2.0, 0.0],  // nearly collinear with next
            [3_000.0, 0.0, 0.0],  // corner turning +Y
            [3_000.0, 1_500.0, 0.0],
            [3_000.0, 3_000.0, 0.0],
        ];
        let kept = simplify_waypoints(from, &chain);
        assert_eq!(kept, vec![[3_000.0, 0.0, 0.0], [3_000.0, 3_000.0, 0.0]]);
    }

    #[tokio::test]
    async fn surroundings_samples_enclosing_dungeon_decor_and_attaches_pipe_positions() {
        let mut client = gmind_client::MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"solar_system_id": 1, "position": [1_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default(
            "list_collision_objects",
            json!({"objects": [
                {"ball_id": "10", "type_name": "Creche 01", "boxes": 360, "pieces": 7889, "triangles": 269548, "radius": 47673.0, "gap": 0.0},
                {"ball_id": "20", "type_name": "Dungeon Decor", "boxes": 0, "pieces": 2128, "triangles": 82649, "radius": 276077.0, "gap": 0.0},
                {"ball_id": "30", "type_name": "kb_int_exr_pipes_02v01", "boxes": 0, "pieces": 1, "triangles": 126, "radius": 103.0, "gap": 500.0},
            ]}),
        );
        client.push_reply(
            "get_collision_shapes",
            json!({"objects": [{"ball_id": "10", "type_name": "Creche 01", "boxes": [], "spheres": [], "faces": []}]}),
        );
        client.push_reply(
            "get_collision_shapes",
            json!({"objects": [{"ball_id": "20", "type_name": "Dungeon Decor", "boxes": [], "spheres": [], "faces": [[[0.0,0.0,0.0],[10.0,0.0,0.0],[0.0,10.0,0.0]]]}]}),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "distance": 500.0, "centre_distance": 603.0, "radius": 103.0}),
        );
        let (_ship, around) = collect_surroundings_readonly(&mut client, 100).await.unwrap();
        let around = around.expect("expected surroundings");
        assert_eq!(around.samples.len(), 2, "must sample both Creche 01 and enclosing Dungeon Decor");
        let pipe = around
            .objects
            .iter()
            .find(|o| o["ball_id"] == "30")
            .expect("pipe object present");
        let pos = parse_vec3(&pipe["position"]).expect("pipe must carry world position");
        assert!((pos[0] - 1_603.0).abs() < 1e-3, "got {pos:?}");
    }

    #[tokio::test]
    async fn surroundings_enclosing_includes_decor_and_chunks_more_than_16_interior_pipes() {
        let mut client = gmind_client::MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "solar_system_id": 1, "position": [1_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_shell_status",
            json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
        );
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));

        let mut objects = vec![
            json!({"ball_id": "10", "type_name": "Creche 01", "boxes": 360, "pieces": 7889, "triangles": 269548, "radius": 47673.0, "gap": 0.0}),
            json!({"ball_id": "20", "type_name": "Dungeon Decor", "boxes": 0, "pieces": 2128, "triangles": 82649, "radius": 276077.0, "gap": 0.0}),
            json!({"ball_id": "25", "type_name": "Assembly", "boxes": 12, "pieces": 40, "triangles": 500, "radius": 300.0, "gap": 900.0}),
        ];
        // 24 interior pipes (> MAX_BATCH_CALLS = 16) to verify batch chunking.
        for i in 0..24 {
            objects.push(json!({
                "ball_id": format!("pipe-{i}"),
                "type_name": "kb_int_exr_pipes_02v01",
                "boxes": 0,
                "pieces": 1,
                "triangles": 126,
                "radius": 103.0,
                "gap": 500.0 + f64::from(i) * 50.0,
            }));
        }
        client.set_default("list_collision_objects", json!({"objects": objects}));
        client.push_reply(
            "get_collision_shapes",
            json!({"objects": [{"ball_id": "10", "type_name": "Creche 01", "boxes": [], "spheres": [], "faces": []}]}),
        );
        client.push_reply(
            "get_collision_shapes",
            json!({"objects": [{"ball_id": "20", "type_name": "Dungeon Decor", "boxes": [], "spheres": [], "faces": [[[0.0,0.0,0.0],[10.0,0.0,0.0],[0.0,10.0,0.0]]]}]}),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "distance": 500.0, "centre_distance": 603.0, "radius": 103.0}),
        );

        let opts = crate::runner::RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let (_ship, around) = surroundings_enclosing(&mut client, &mut ctx)
            .await
            .unwrap()
            .expect("expected enclosing surroundings");
        // Must sample Creche 01 and enclosing Dungeon Decor, skipping non-enclosing Assembly 25.
        assert_eq!(around.samples.len(), 2);
        let sampled_ids: Vec<&str> = around
            .samples
            .iter()
            .filter_map(|s| s["objects"][0]["ball_id"].as_str())
            .collect();
        assert_eq!(sampled_ids, vec!["10", "20"]);
        // Every one of the 24 pipes must have a world-space position attached across 2 batches.
        let pipes_with_pos = around
            .objects
            .iter()
            .filter(|o| o["type_name"] == "kb_int_exr_pipes_02v01" && parse_vec3(&o["position"]).is_some())
            .count();
        assert_eq!(pipes_with_pos, 24, "all 24 pipes (> MAX_BATCH_CALLS) must receive world positions");
    }

    #[tokio::test(start_paused = true)]
    async fn a_way_in_the_shade_of_a_hall_is_flown_however_hot_the_sun_outside() {
        let far = add(START, [0.0, 0.0, 6_000.0]);
        let (opts, _queries) = hook_that_says(vec![way(&[far])]);
        let mut game = ship_in_the_hull();
        (game.ship.sun_k, game.ship.sunny_k, game.ship.shade_k) = (2.7, 2.7, 2.7);
        let sys = game.ship.system_id();
        opts.note_sunlit_temp(sys, Some(START), 666.0);
        let flown = fly_route(&mut game, far, 100.0, &mut ExecContext::new(0.0, &opts)).await;
        assert!(flown.is_ok(), "{:#}", flown.unwrap_err());
    }

    #[tokio::test(start_paused = true)]
    async fn leaving_shade_into_infeasible_sunlight_retreats_into_shade_and_fails_too_hot() {
        // Ship starts in shade behind a rock at START, with a 15 km planned route extending into
        // 666 K sunlight at sublight speed. Once it crosses out of shade into continuous 666 K sun,
        // it must retreat back into shade after only seconds and fail with too_hot.
        let far = add(START, [0.0, 15_000.0, 0.0]);
        let (opts, _queries) = hook_that_says(vec![way(&[far])]);
        let mut game = ship_in_the_hull();
        // Place a rock directly sunward of START so START..START+300m is shaded and beyond is sunlit.
        game.ship.rock = Some(([START[0] - 500.0, START[1], START[2]], 300.0));
        game.ship.sun_k = 666.0;
        game.ship.sunny_k = 120.0;
        game.ship.shade_k = 2.7;
        game.ship.ship.internal_k = 40.0;
        let err = fly_route(&mut game, far, 100.0, &mut ExecContext::new(0.0, &opts))
            .await
            .expect_err("15 km sunlit leg from shade must fail with too_hot");
        let msg = format!("{err:#}");
        assert!(msg.contains("too_hot:"), "{msg}");
        assert_eq!(crate::script_ipc::classify_reason(&msg), "too_hot");
        assert!(
            game.ship.shaded(),
            "ship must retreat back into shade before failing too_hot (pos {:?})",
            game.ship.position
        );
        assert!(
            norm(sub(game.ship.position, START)) < 1_500.0,
            "ship must turn back near the shade edge, not fly 85 s into sunlight: dist {:.0} m",
            norm(sub(game.ship.position, START))
        );
    }

    #[tokio::test]
    async fn check_sun_edge_infeasible_flags_long_sunlit_leg_and_allows_short_hop() {
        let mut client = gmind_client::MockClient::new();
        gmind_testgame::seed_safe_space(&mut client);
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "solar_system_id": 1, "position": [400.0, 0.0, 0.0], "speed": 77.0, "max_speed": 77.0}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 666.0, "internal": 80.0, "overheat_at": 500.0}),
        );
        client.set_default("list_cargo", json!({"items": [], "containers": []}));
        let opts = crate::runner::RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let snap = ctx.read(&mut client).await.unwrap();

        // 15 km remaining in 666 K sun at 77 m/s (~195 s) -> infeasible.
        let refusal = check_sun_edge_infeasible(&mut client, &snap, [0.0; 3], 15_000.0, Way::Unknown, &ctx)
            .await
            .expect("15 km sunlit leg at 77 m/s must be infeasible");
        assert!(refusal.peak_grace > ghost_world::thermal::SAFE_PEAK_GRACE);

        // 1.5 km remaining in 666 K sun at 77 m/s (~19.5 s) from 80 K -> feasible!
        assert!(
            check_sun_edge_infeasible(&mut client, &snap, [0.0; 3], 1_500.0, Way::Unknown, &ctx)
                .await
                .is_none(),
            "short 1.5 km sunlit leg from 80 K must be feasible"
        );

        // Verify position-scoped last_sunlit_k remembers 666 K within 1,000 km and ignores it
        // across AU-scale casts in the same solar system.
        opts.note_sunlit_temp(1, Some([400.0, 0.0, 0.0]), 666.0);
        assert_eq!(opts.known_sunlit_k(1, [50_000.0, 0.0, 0.0]), Some(666.0));
        assert_eq!(opts.known_sunlit_k(1, [5_000_000.0, 0.0, 0.0]), None);
    }

    #[test]
    fn a_step_of_the_way_is_in_the_sun_when_either_end_of_it_is() {
        let way = [[0.0; 3], [1_000.0, 0.0, 0.0], [1_000.0, 500.0, 0.0]];
        assert_eq!(sunlit_m(&way, |_| true), 0.0);
        assert_eq!(sunlit_m(&way, |_| false), 1_500.0);
        // Shade from 400 to 600 m, and on the second leg nowhere.
        assert_eq!(sunlit_m(&way, |at| (400.0..=600.0).contains(&at[0])), 1_300.0);
        assert_eq!(sunlit_m(&way[..1], |_| false), 0.0);
        // What lies beyond the things that the game lists is not searched, and counts as sunlit.
        let looks = std::cell::Cell::new(0);
        let is_shaded = |_| {
            looks.set(looks.get() + 1);
            true
        };
        assert_eq!(sunlit_m(&[[0.0; 3], [1.0e9, 0.0, 0.0], [2.0e9, 0.0, 0.0]], is_shaded), 2.0e9 - SHADE_WITHIN_M);
        assert!(looks.get() < 500, "{} looks", looks.get());
    }

    const FAR_M: f64 = 1.0e10;

    /// A ship at rest at `FAR_M` along x from the star, in a system of 666 K, beside one solid box.
    fn beside_a_wall(wall: Value) -> (gmind_client::MockClient, RunOptions) {
        let mut client = gmind_client::MockClient::new();
        gmind_testgame::seed_safe_space(&mut client);
        client.set_default("list_cargo", json!({"items": [], "containers": []}));
        client.set_default(
            "list_collision_objects",
            json!({"objects": [{"ball_id": "7", "type_name": "Creche 01", "boxes": 1, "pieces": 1, "gap": 0, "radius": 47_000}]}),
        );
        client.set_default(
            "get_collision_shapes",
            json!({"objects": [{"ball_id": "7", "type_name": "Creche 01", "spheres": [], "boxes": [wall], "faces": []}]}),
        );
        let mut atlas = ghost_world::Atlas::default();
        let system = atlas.system_mut(1);
        system.stars = vec![[0.0; 3]];
        system.frostline_m = Some(FAR_M * (666.0_f64 / 150.0).powi(2));
        (client, RunOptions { atlas: Some(atlas), ..RunOptions::default() })
    }

    fn ship_at_far(speed: f64, max_speed: f64) -> Value {
        json!({"in_space": true, "solar_system_id": 1, "position": [FAR_M, 0.0, 0.0], "speed": speed, "max_speed": max_speed})
    }

    #[tokio::test]
    async fn a_straight_way_through_a_wall_gets_no_shade_from_it() {
        // The wall stands sunward between the ship and a goal in the sun, and the game leads the ship round its edge.
        for (wide_m, internal_k, far_m, min_around_m) in [
            (10_000, 400.0, 5_000.0, 11_000.0),
            (20_000, 80.0, 9_500.0, 21_500.0),
        ] {
            let half = wide_m / 2;
            let (mut client, opts) = beside_a_wall(json!([[-4_000, 0, 0], [50, 0, 0], [0, half, 0], [0, 0, half]]));
            client.set_default("get_ship_state", ship_at_far(0.0, 61.0));
            client.set_default("get_temperature", json!({"external": 3.0, "internal": internal_k, "overheat_at": 500.0}));
            let (here, end) = ([FAR_M, 0.0, 0.0], [FAR_M - far_m, 0.0, 0.0]);
            let mut ctx = ExecContext::new(0.0, &opts);
            ctx.read(&mut client).await.unwrap();
            check_short_sunlit_flight_heat(&mut client, here, end, "through the wall", &mut ctx).await.unwrap_err();
            let straight = sunlit_part_m(&mut client, Way::Straight(here, end), far_m, 1, true, &opts).await;
            assert!(
                straight >= min_around_m,
                "straight way through {wide_m} m wall must count the way round its edge (>= {min_around_m} m), got {straight} m"
            );
            // By the line itself the first 4 km are dark.
            let by_the_line = sunlit_part_m(&mut client, Way::Laid(&[here, end]), far_m, 1, true, &opts).await;
            assert!((far_m - 4_050.0..=far_m - 3_850.0).contains(&by_the_line), "{by_the_line} m");
        }
    }

    #[tokio::test]
    async fn a_short_straight_way_through_a_wide_wall_refuses_while_laid_corners_and_small_rocks_go() {
        // Proof case for #65: 20 km wall, 1 km behind and 3 km before it (4 km straight line),
        // starting at 400 K in 666 K sun. On the 4 km straight distance alone a 400 K ship looks
        // safe, but the way round the nearest edge is ~20.6 km and must be refused.
        let (mut client, opts) = beside_a_wall(json!([[-1_000, 0, 0], [50, 0, 0], [0, 10_000, 0], [0, 0, 10_000]]));
        client.set_default("get_ship_state", ship_at_far(0.0, 61.0));
        client.set_default("get_temperature", json!({"external": 3.0, "internal": 400.0, "overheat_at": 500.0}));
        let (here, end) = ([FAR_M, 0.0, 0.0], [FAR_M - 4_000.0, 0.0, 0.0]);
        let mut ctx = ExecContext::new(0.0, &opts);
        ctx.read(&mut client).await.unwrap();
        let err = check_short_sunlit_flight_heat(&mut client, here, end, "through wide wall", &mut ctx)
            .await
            .expect_err("4 km straight flight across a 20 km wall from 400 K must be refused");
        assert!(err.to_string().contains("too_hot:"), "{err}");
        let straight = sunlit_part_m(&mut client, Way::Straight(here, end), 4_000.0, 1, true, &opts).await;
        assert!(
            (20_400.0..=21_200.0).contains(&straight),
            "expected ~20.6 km round the 20 km wall, got {straight:.1} m"
        );

        // Flights whose corners the detour hook laid stay judged leg-by-leg on their sunlit part:
        // going 10.1 km behind the wall (10 km shaded, 100 m sunlit) and then 4 km past its edge
        // (4 km sunlit) counts ~4.1 km sunlit, which is safe from 400 K unlike the 20.6 km detour.
        let laid = [here, [FAR_M, 10_100.0, 0.0], [FAR_M - 4_000.0, 10_100.0, 0.0]];
        let laid_sunlit = sunlit_part_m(&mut client, Way::Laid(&laid), 14_100.0, 1, true, &opts).await;
        assert!(
            (3_950.0..=4_250.0).contains(&laid_sunlit),
            "laid corners behind the wall must keep shade credit on the shaded leg, got {laid_sunlit:.1} m"
        );
        assert!(
            evaluate_sublight_heat_exposure(laid_sunlit, 400.0, 666.0, 500.0, 0.0, false, false, 61.0, 0).is_none(),
            "4.1 km sunlit laid-corner route must remain feasible from 400 K"
        );

        // A small 200 m rock crossing a 2 km flight adds ~100 m and stays allowed from 400 K.
        let (mut rock_client, rock_opts) = beside_a_wall(json!([[-1_000, 0, 0], [50, 0, 0], [0, 1, 0], [0, 0, 1]]));
        rock_client.set_default(
            "get_collision_shapes",
            json!({"objects": [{"ball_id": "7", "type_name": "Asteroid", "spheres": [[-1_000.0, 0.0, 0.0, 200.0]], "boxes": [], "faces": []}]}),
        );
        rock_client.set_default("get_ship_state", ship_at_far(0.0, 61.0));
        rock_client.set_default("get_temperature", json!({"external": 3.0, "internal": 400.0, "overheat_at": 500.0}));
        let mut rock_ctx = ExecContext::new(0.0, &rock_opts);
        rock_ctx.read(&mut rock_client).await.unwrap();
        check_short_sunlit_flight_heat(
            &mut rock_client,
            here,
            [FAR_M - 2_000.0, 0.0, 0.0],
            "past small rock",
            &mut rock_ctx,
        )
        .await
        .expect("2 km flight past a 200 m rock must remain allowed");
    }

    #[tokio::test]
    async fn short_flights_away_from_close_wall_or_rock_are_not_refused_as_shut() {
        let mut seed = 5_u64;
        let mut next_f64 = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f64) / ((1_u64 << 31) as f64)
        };
        for round in [false, true] {
            for off in [8.0, 10.0] {
                let (mut client, opts) =
                    beside_a_wall(json!([[-50.0 - off, 0, 0], [50, 0, 0], [0, 5_000, 0], [0, 0, 5_000]]));
                if round {
                    client.set_default(
                        "get_collision_shapes",
                        json!({"objects": [{"ball_id": "7", "type_name": "Asteroid", "spheres": [[-300.0 - off, 0.0, 0.0, 300.0]], "boxes": [], "faces": []}]}),
                    );
                }
                client.set_default("get_ship_state", ship_at_far(0.0, 61.0));
                client.set_default(
                    "get_temperature",
                    json!({"external": 3.0, "internal": 100.0, "overheat_at": 500.0}),
                );
                let here = [FAR_M, 0.0, 0.0];
                let mut ctx = ExecContext::new(0.0, &opts);
                ctx.read(&mut client).await.unwrap();

                let mut targets = vec![[146.0, -86.0, -92.0]];
                for _ in 0..40 {
                    let up = 0.1 + 0.9 * next_f64();
                    let turn = std::f64::consts::TAU * next_f64();
                    let far = 100.0 + 900.0 * next_f64();
                    let flat = (1.0 - up * up).sqrt();
                    targets.push([up * far, flat * turn.cos() * far, flat * turn.sin() * far]);
                }
                for rel in targets {
                    let end = [FAR_M + rel[0], rel[1], rel[2]];
                    let far = norm(rel);
                    let sunlit = sunlit_part_m(&mut client, Way::Straight(here, end), far, 1, true, &opts).await;
                    assert!(
                        sunlit <= far + 1.0,
                        "{} at {off} m off: departure {rel:?} must not count as Shut ({sunlit:.0} m vs {far:.0} m)",
                        if round { "rock" } else { "wall" }
                    );
                    check_short_sunlit_flight_heat(&mut client, here, end, "a hop", &mut ctx)
                        .await
                        .unwrap_or_else(|e| {
                            panic!(
                                "{} at {off} m off: cold ship departure {rel:?} was refused: {e}",
                                if round { "rock" } else { "wall" }
                            )
                        });
                }
            }
        }
    }

    #[tokio::test]
    async fn the_shaded_part_of_a_way_heats_no_ship() {
        // A wall 5 km sunward that shades the way from 1.5 to 15.5 km.
        let (mut client, opts) = beside_a_wall(json!([[-5_000, 8_500, 0], [100, 0, 0], [0, 7_000, 0], [0, 0, 3_000]]));
        client.set_default("get_temperature", json!({"external": 666.0, "internal": 80.0, "overheat_at": 500.0}));
        let along = [[FAR_M, 0.0, 0.0], [FAR_M, 15_000.0, 0.0]];
        let away = [[FAR_M, 0.0, 0.0], [FAR_M, -15_000.0, 0.0]];

        // A ship in the sun reads no shapes, not even at rest, and counts the whole way as sunlit.
        for speed in [77.0, 0.0] {
            client.set_default("get_ship_state", ship_at_far(speed, 77.0));
            let mut ctx = ExecContext::new(0.0, &opts);
            let snap = ctx.read(&mut client).await.unwrap();
            let refusal =
                check_sun_edge_infeasible(&mut client, &snap, [0.0; 3], 15_000.0, Way::Laid(&along), &ctx).await.unwrap();
            assert_eq!(refusal.remaining_m, 15_000.0);
        }
        let asked = |client: &gmind_client::MockClient, command: &str| client.history().iter().any(|c| c.command == command);
        assert!(!asked(&client, "list_collision_objects") && !asked(&client, "get_collision_shapes"));

        // At rest in the shade it has the time to.
        client.set_default("get_temperature", json!({"external": 3.0, "internal": 80.0, "overheat_at": 500.0}));
        let mut ctx = ExecContext::new(0.0, &opts);
        ctx.read(&mut client).await.unwrap();
        let [here, end] = along;
        check_short_sunlit_flight_heat(&mut client, here, end, "along the shade", &mut ctx).await.unwrap();
        check_short_sunlit_flight_heat(&mut client, here, away[1], "away from it", &mut ctx).await.unwrap_err();
        // Nobody knows whether a way to an unknown end is the shaded one.
        check_sunlit_flight_heat_over(&mut client, here, None, 15_000.0, "somewhere", false, &mut ctx).await.unwrap_err();
    }

    #[tokio::test(start_paused = true)]
    async fn warm_ship_at_sun_edge_retreats_cools_in_shade_and_completes_feasible_sunlit_leg() {
        struct CoolingCrecheGame {
            inner: CrecheGame,
            saw_sun: bool,
            cooled_in_shade: bool,
            shade_polls_after_sun: usize,
        }
        impl GhostClient for CoolingCrecheGame {
            type Beside = <CrecheGame as GhostClient>::Beside;
            async fn beside(&self) -> Result<Self::Beside> {
                self.inner.beside().await
            }
            fn holds_lease(&self) -> bool {
                self.inner.holds_lease()
            }
            async fn try_claim(&mut self, holder: &str, lease_s: u32) -> Result<Value> {
                self.inner.try_claim(holder, lease_s).await
            }
            async fn release(&mut self) -> Result<()> {
                self.inner.release().await
            }
            async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
                if command == "get_temperature" {
                    let shaded = self.inner.ship.shaded();
                    if !shaded {
                        self.saw_sun = true;
                        let internal = if self.cooled_in_shade { 90.0 } else { 505.0 };
                        return Ok(json!({
                            "external": self.inner.ship.sun_k,
                            "internal": internal,
                            "overheat_at": 500.0,
                        }));
                    }
                    if self.saw_sun {
                        self.shade_polls_after_sun += 1;
                        let internal = (320.0 - 80.0 * self.shade_polls_after_sun as f64).max(60.0);
                        if internal <= 160.0 {
                            self.cooled_in_shade = true;
                        }
                        return Ok(json!({
                            "external": self.inner.ship.shade_k,
                            "internal": internal,
                            "overheat_at": 500.0,
                        }));
                    }
                }
                self.inner.call(command, arguments).await
            }
            async fn wait_event(
                &mut self,
                events: &[&str],
                timeout: Duration,
            ) -> Result<Option<Value>> {
                self.inner.wait_event(events, timeout).await
            }
            fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
                self.inner.kept()
            }
            fn since_landing(&self) -> Option<Duration> {
                self.inner.since_landing()
            }
            fn set_harmless(&self, ids: std::collections::HashSet<String>) {
                self.inner.set_harmless(ids);
            }
            fn is_in_front(&self) -> Option<bool> {
                self.inner.is_in_front()
            }
            fn recent_events(&self, event: &str, within: Duration) -> Option<Vec<Value>> {
                self.inner.recent_events(event, within)
            }
        }

        // 6,500 m total leg (300 m shaded + 6,200 m sunlit at ~60 m/s = ~103 s in 666 K sun):
        // exceeds the 72 s Shell grace budget when starting hot (505 K), feasible after cooling
        // in shade to ~60-90 K (0 injuries).
        let dest = add(START, [0.0, 6_500.0, 0.0]);
        let (opts, _queries) = hook_that_says(vec![way(&[dest])]);
        let mut inner = ship_in_the_hull();
        inner.ship.rock = Some(([START[0] - 500.0, START[1], START[2]], 300.0));
        inner.ship.sun_k = 666.0;
        inner.ship.sunny_k = 505.0;
        inner.ship.shade_k = 2.7;
        inner.ship.ship.internal_k = 490.0;
        let mut game = CoolingCrecheGame {
            inner,
            saw_sun: false,
            cooled_in_shade: false,
            shade_polls_after_sun: 0,
        };
        fly_route(&mut game, dest, 100.0, &mut ExecContext::new(0.0, &opts))
            .await
            .expect("warm ship must retreat, cool in shade, and complete 1.8 km sunlit leg");
        assert!(game.saw_sun && game.cooled_in_shade, "must have retreated and cooled in shade");
        assert!(
            game.inner.ship.flown_from.len() >= 3,
            "expected out, retreat to shade, and cooled retry legs, got {}",
            game.inner.ship.flown_from.len()
        );
        assert!(norm(sub(game.inner.ship.position, dest)) <= 100.0);
    }

    #[tokio::test]
    async fn attach_nearby_obstacle_positions_includes_zero_part_wrecks_and_small_assemblies() {
        let mut client = gmind_client::MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "solar_system_id": 1, "position": [1_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default(
            "list_collision_objects",
            json!({"objects": [
                {"ball_id": "10", "type_name": "Creche 01", "boxes": 360, "pieces": 7889, "triangles": 269548, "radius": 47673.0, "gap": 0.0},
                {"ball_id": "41", "type_name": "Assembly Wreck", "boxes": 0, "pieces": 0, "triangles": 0, "radius": 16.0, "gap": 12.0},
                {"ball_id": "42", "type_name": "Assembly", "boxes": 0, "pieces": 0, "triangles": 0, "radius": 12.0, "gap": 35.0},
            ]}),
        );
        client.push_reply(
            "get_collision_shapes",
            json!({"objects": [{"ball_id": "10", "type_name": "Creche 01", "boxes": [], "spheres": [], "faces": []}]}),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [0.0, 0.0, 1.0], "distance": 12.0, "centre_distance": 28.0, "radius": 16.0}),
        );
        let (_ship, around) = collect_surroundings_readonly(&mut client, 100).await.unwrap();
        let around = around.expect("expected surroundings");
        for id in ["41", "42"] {
            let obj = around
                .objects
                .iter()
                .find(|o| o["ball_id"] == id)
                .expect("small zero-part object present");
            let pos = parse_vec3(&obj["position"]).expect("zero-part wreck/assembly must get world position");
            assert!((pos[2] - 28.0).abs() < 1e-3, "id={id} got {pos:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn saved_site_detour_query_carries_nearby_wrecks_containers_and_ships_as_balls() {
        let (opts, queries) = hook_that_says(vec![way(&[HALL, DOOR, END])]);
        let mut game = ship_in_the_hull();
        let wreck_pos = [START[0], START[1], START[2] + 40.0];
        let can_pos = [START[0] + 15.0, START[1], START[2] + 200.0];
        let ship_pos = [START[0] - 20.0, START[1], START[2] + 300.0];
        game.ship.extra_nearby = vec![
            json!({"ball_id": "wreck-1", "type_name": "Assembly Wreck", "group_name": "Wreck", "distance": 24.0, "position": wreck_pos, "radius": 16.0}),
            json!({"ball_id": "can-1", "type_name": "Cargo Container", "group_name": "Cargo Container", "distance": 195.0, "position": can_pos, "radius": 5.0}),
        ];
        game.ship.mock.set_default(
            "list_ships",
            json!({"ships": [
                {"ball_id": "ship-1", "type_name": "Assembly", "name": "Other", "distance": 288.0, "position": ship_pos, "radius": 12.0}
            ]}),
        );
        fly_route(&mut game, END, 100.0, &mut ExecContext::new(0.0, &opts)).await.unwrap();
        let qs = queries();
        assert_eq!(qs.len(), 1);
        assert!(qs[0].saved_site);
        let ids: Vec<&str> = qs[0]
            .balls
            .iter()
            .filter_map(|b| b.ball_id.as_deref())
            .collect();
        assert!(ids.contains(&"wreck-1"), "saved_site query must include wreck ball: {ids:?}");
        assert!(ids.contains(&"can-1"), "saved_site query must include container ball: {ids:?}");
        assert!(ids.contains(&"ship-1"), "saved_site query must include ship ball: {ids:?}");
        let wreck = qs[0].balls.iter().find(|b| b.ball_id.as_deref() == Some("wreck-1")).unwrap();
        assert_eq!(wreck.center, wreck_pos);
        assert!((wreck.radius_m - 16.0).abs() < 1e-6);
    }

    #[tokio::test(start_paused = true)]
    async fn drifting_obstacle_in_flight_stops_and_replans_with_new_ball() {
        let bypass = [START[0] + 180.0, START[1], START[2] + 450.0];
        let (opts, queries) = hook_that_says(vec![
            way(&[HALL, DOOR, END]),
            way(&[bypass, HALL, DOOR, END]),
        ]);
        let log_dir = tempfile::tempdir().unwrap();
        let log_path = log_dir.path().join("drift.ndjson");
        let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let opts = RunOptions { log: Some(sink.clone()), ..opts };
        struct DriftingWreckGame {
            inner: CrecheGame,
            spawned: bool,
            wreck_pos: Vec3,
        }
        impl GhostClient for DriftingWreckGame {
            type Beside = <CrecheGame as GhostClient>::Beside;
            async fn beside(&self) -> Result<Self::Beside> {
                self.inner.beside().await
            }
            fn holds_lease(&self) -> bool {
                self.inner.holds_lease()
            }
            async fn try_claim(&mut self, holder: &str, lease_s: u32) -> Result<Value> {
                self.inner.try_claim(holder, lease_s).await
            }
            async fn release(&mut self) -> Result<()> {
                self.inner.release().await
            }
            async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
                if !self.spawned && self.inner.ship.position[2] >= START[2] + 150.0 {
                    self.spawned = true;
                    self.inner.ship.extra_nearby = vec![json!({
                        "ball_id": "drift-wreck-9",
                        "type_name": "Assembly Wreck",
                        "group_name": "Wreck",
                        "distance": 180.0,
                        "position": self.wreck_pos,
                        "radius": 18.0
                    })];
                }
                self.inner.call(command, arguments).await
            }
            async fn wait_event(&mut self, events: &[&str], timeout: Duration) -> Result<Option<Value>> {
                self.inner.wait_event(events, timeout).await
            }
            fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
                self.inner.kept()
            }
            fn since_landing(&self) -> Option<Duration> {
                self.inner.since_landing()
            }
            fn set_harmless(&self, ids: std::collections::HashSet<String>) {
                self.inner.set_harmless(ids);
            }
            fn is_in_front(&self) -> Option<bool> {
                self.inner.is_in_front()
            }
            fn recent_events(&self, event: &str, within: Duration) -> Option<Vec<Value>> {
                if event == "object_added" && self.spawned {
                    return Some(vec![json!({"event": "object_added"})]);
                }
                self.inner.recent_events(event, within)
            }
        }
        let inner = ship_in_the_hull();
        let wreck_pos = [START[0], START[1], START[2] + 450.0];
        let mut game = DriftingWreckGame { inner, spawned: false, wreck_pos };
        fly_route(&mut game, END, 100.0, &mut ExecContext::new(0.0, &opts)).await.unwrap();
        let qs = queries();
        assert_eq!(qs.len(), 2, "must replan once new wreck drifts into leg");
        assert!(qs[0].balls.is_empty());
        assert!(
            qs[1].balls.iter().any(|b| b.ball_id.as_deref() == Some("drift-wreck-9")),
            "replan query must carry the newly drifted wreck ball: {:?}",
            qs[1].balls
        );
        sink.flush();
        let lines: Vec<Value> = std::fs::read_to_string(&log_path)
            .unwrap()
            .lines()
            .filter_map(|l| serde_json::from_str(l).ok())
            .collect();
        assert!(
            lines.iter().any(|v| {
                v["kind"] == "decision"
                    && v["name"] == "route_obstacle_replan"
                    && v["payload"]["ball_id"] == "drift-wreck-9"
            }),
            "must log route_obstacle_replan decision: {lines:?}"
        );
        assert!(norm(sub(game.inner.ship.position, END)) <= 100.0);
    }

    #[tokio::test(start_paused = true)]
    async fn clear_or_shut_reply_inside_large_structure_logs_route_plan_fallback_decision() {
        for (reply, expected_kind, expected_action, expect_ok) in [
            (DetourReply::Clear, "clear", "fallback_game_steering", true),
            (
                DetourReply::Shut { reason: Some("unknown enclosing structure".into()) },
                "shut",
                "no_way",
                false,
            ),
        ] {
            let (opts, _queries) = hook_that_says(vec![DetourReply::UnknownSite, reply]);
            let log_dir = tempfile::tempdir().unwrap();
            let log_path = log_dir.path().join("fallback.ndjson");
            let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
            let opts = RunOptions { log: Some(sink.clone()), ..opts };
            let mut game = ship_in_the_hull();
            let res = fly_route(&mut game, END, 100.0, &mut ExecContext::new(0.0, &opts)).await;
            assert_eq!(res.is_ok(), expect_ok, "expected_kind={expected_kind} res={res:?}");
            sink.flush();
            let lines: Vec<Value> = std::fs::read_to_string(&log_path)
                .unwrap()
                .lines()
                .filter_map(|l| serde_json::from_str(l).ok())
                .collect();
            let hit = lines
                .iter()
                .find(|v| v["kind"] == "decision" && v["name"] == "route_plan_fallback")
                .unwrap_or_else(|| panic!("missing route_plan_fallback for {expected_kind}: {lines:?}"));
            assert_eq!(hit["payload"]["reply_kind"], expected_kind);
            assert_eq!(hit["payload"]["action"], expected_action);
            assert_eq!(hit["payload"]["enclosing"], true);
            assert_eq!(hit["payload"]["structure_ball_id"], "hull");
        }
    }

    #[test]
    fn a_clearer_place_lies_away_from_the_nearest_wall_or_there_is_none() {
        let axes = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
        let looks = |free: [f64; 6]| -> Vec<(Vec3, f64)> { axes.into_iter().zip(free).collect() };
        let place = clearer_place(START, &looks([LOOK_M, 40.0, 80.0, 80.0, 80.0, 80.0])).unwrap();
        assert!(norm(sub(place, add(START, [30.0, 0.0, 0.0]))) < 1e-6, "{place:?}");
        assert_eq!(clearer_place(START, &looks([50.0; 6])), None);
        assert_eq!(clearer_place(START, &looks([LOOK_M; 6])), None);
        assert_eq!(clearer_place(START, &[]), None);
    }

    #[test]
    fn a_clearer_place_is_never_behind_a_wall_that_touches_the_hull() {
        // Only +x is open. The slanted wall leaves less room there than there seems to be behind the touching one.
        let looks = [
            ([1.0, 0.0, 0.0], LOOK_M),
            ([-1.0, 0.0, 0.0], 0.0),
            ([0.0, -1.0, 0.0], 0.05),
            ([0.0, 1.0, 0.0], 20.0),
            ([0.6, 0.8, 0.0], 25.0),
            ([0.0, 0.0, 1.0], 40.0),
            ([0.0, 0.0, -1.0], 40.0),
        ];
        let place = clearer_place(START, &looks).unwrap();
        assert!(norm(sub(place, add(START, [30.0, 0.0, 0.0]))) < 1e-6, "{place:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_that_has_grown_in_a_berth_leaves_it_without_a_contact() {
        use ghost_world::shapes::OrientedBox;
        use gmind_testgame::walls::WallWorld;

        const GROWN_M: f64 = 60.0;
        const MARGIN_M: f64 = 12.0;
        let slab = |center: Vec3, half: Vec3| OrientedBox {
            center: add(START, center),
            axes: [[half[0], 0.0, 0.0], [0.0, half[1], 0.0], [0.0, 0.0, half[2]]],
        };
        // The berth is open ahead and above. The back wall is 62 m from the ship, and the sides and the floor 80 m.
        let berth = WallWorld::new(
            "yard",
            "Shipyard",
            vec![
                slab([0.0, 0.0, -72.0], [100.0, 100.0, 10.0]),
                slab([-90.0, 0.0, 40.0], [10.0, 100.0, 122.0]),
                slab([90.0, 0.0, 40.0], [10.0, 100.0, 122.0]),
                slab([0.0, -90.0, 40.0], [100.0, 10.0, 122.0]),
            ],
        );
        let ahead = add(START, [0.0, 0.0, 600.0]);
        let keeper = add(START, [600.0, 0.0, 600.0]);
        let grown = || {
            let mut game = LeapGame::new(START, add(START, [600.0, 0.0, 0.0]), 0.0);
            game.wall_world = Some(berth.clone());
            game.hull_m = GROWN_M;
            game.may_wait_s = f64::INFINITY;
            game.others.push(("keeper", keeper, 30.0));
            game
        };

        // The game's own flight to the next Keeper goes into the side of the berth.
        let mut straight = grown();
        straight.call("fly_to", json!({"ball_id": "keeper", "distance": 150.0, "go_around": true})).await.unwrap();
        straight.wait_event(&[], Duration::from_secs(30)).await.unwrap();
        assert!(straight.wall_hits > 0, "at {:?}", straight.position);

        let walls = berth.clone();
        let hook = WaypointDetourHook::in_process(move |query| {
            if walls.point_clearance_m(query.from) < query.ship_radius_m + MARGIN_M {
                return Ok(DetourReply::Shut { reason: Some(START_SHUT.into()) });
            }
            Ok(way(&[ahead, keeper]))
        });
        let opts = RunOptions { detour_hook: Some(hook), ..RunOptions::default() };
        let mut game = grown();
        fly_near(&mut game, "keeper", 150.0, &mut ExecContext::new(0.0, &opts)).await.unwrap();
        assert_eq!(game.wall_hits, 0, "{:?}", game.wall_hit_locations);
        let left_m = norm(sub(game.position, keeper));
        assert!(left_m <= 190.0, "there at {left_m} m");
        // It went out of the margin first, and set off for the Keeper from there.
        let set_off = game.flown_from[1].1;
        assert!(berth.point_clearance_m(set_off) >= GROWN_M + MARGIN_M, "{set_off:?}");
        assert!(norm(sub(set_off, START)) <= 45.0, "{set_off:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn planned_sunlit_route_is_refused_before_departure_and_retreat_reports_collisions() {
        // 1. Pre-departure heat check refuses an already-sunlit 8 km planned route BEFORE flying.
        let dest = add(START, [0.0, 8_000.0, 0.0]);
        let (opts, _queries) = hook_that_says(vec![way(&[add(START, [0.0, 4_000.0, 0.0]), dest])]);
        let mut game = ship_in_the_hull();
        // Put rock far off-axis so LeapGame reports live 666 K sunlight (rock: None means shaded).
        game.ship.rock = Some(([0.0, 1.0e9, 0.0], 10.0));
        (game.ship.sun_k, game.ship.sunny_k, game.ship.shade_k) = (666.0, 666.0, 2.7);
        game.ship.ship.internal_k = 100.0;
        let err = fly_route(&mut game, dest, 100.0, &mut ExecContext::new(0.0, &opts))
            .await
            .expect_err("already-sunlit 8 km planned route must refuse before departing");
        assert!(err.to_string().contains("too_hot:"), "{err:#}");
        assert!(
            game.ship.flown_from.is_empty(),
            "pre-departure refusal must not fly any leg, flew {}",
            game.ship.flown_from.len()
        );

        // 2. When SunEdgeGuard retreats back to shade and collisions occur along the way back,
        //    the retreat asks the hook for a planned way back and reports the exact collision count.
        let wp1 = add(START, [0.0, 200.0, 0.0]);
        let wp2 = add(START, [0.0, 11_000.0, 0.0]);
        let back_wp = add(START, [50.0, 100.0, 0.0]);
        let (opts2, queries2) = hook_that_says(vec![
            way(&[wp1, wp2]),
            way(&[back_wp, START]),
        ]);
        struct HitOnRetreatGame {
            inner: CrecheGame,
            saw_sun: bool,
        }
        impl GhostClient for HitOnRetreatGame {
            type Beside = <CrecheGame as GhostClient>::Beside;
            async fn beside(&self) -> Result<Self::Beside> {
                self.inner.beside().await
            }
            fn holds_lease(&self) -> bool {
                self.inner.holds_lease()
            }
            async fn try_claim(&mut self, holder: &str, lease_s: u32) -> Result<Value> {
                self.inner.try_claim(holder, lease_s).await
            }
            async fn release(&mut self) -> Result<()> {
                self.inner.release().await
            }
            async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
                let res = self.inner.call(command, arguments).await?;
                if command == "get_temperature" && res["external"].as_f64().is_some_and(|k| k > 100.0) {
                    self.saw_sun = true;
                }
                Ok(res)
            }
            async fn wait_event(&mut self, events: &[&str], timeout: Duration) -> Result<Option<Value>> {
                self.inner.wait_event(events, timeout).await
            }
            fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
                self.inner.kept()
            }
            fn since_landing(&self) -> Option<Duration> {
                self.inner.since_landing()
            }
            fn set_harmless(&self, ids: std::collections::HashSet<String>) {
                self.inner.set_harmless(ids);
            }
            fn is_in_front(&self) -> Option<bool> {
                self.inner.is_in_front()
            }
            fn recent_events(&self, event: &str, within: Duration) -> Option<Vec<Value>> {
                if event == "collision" && self.saw_sun {
                    return Some(vec![
                        json!({"event": "collision"}),
                        json!({"event": "collision"}),
                    ]);
                }
                self.inner.recent_events(event, within)
            }
        }
        let mut inner = ship_in_the_hull();
        inner.ship.rock = Some(([START[0] - 500.0, START[1], START[2]], 300.0));
        (inner.ship.sun_k, inner.ship.sunny_k, inner.ship.shade_k) = (666.0, 200.0, 2.7);
        inner.ship.ship.internal_k = 120.0;
        let mut hit_game = HitOnRetreatGame { inner, saw_sun: false };
        let err2 = fly_route(&mut hit_game, wp2, 100.0, &mut ExecContext::new(0.0, &opts2))
            .await
            .expect_err("infeasible sunlit route after leaving shade must fail too_hot");
        let msg2 = err2.to_string();
        assert!(
            msg2.contains("after 2 collision(s)"),
            "retreat with collisions must report collision count honestly: {msg2}"
        );
        assert!(
            queries2().len() >= 2,
            "retreat back to shade must ask detour hook for planned way back"
        );
    }

    #[tokio::test]
    async fn a_hull_at_rest_keeps_its_place_while_the_ship_flies() {
        let hull = [0.0, 60.0, 5_000.0];
        for flown_m in [0.0, 11.0, 300.0] {
            // The ship was at the origin when it was last looked at, and has flown on until the game answers.
            let ship = [0.0, 0.0, flown_m];
            let line = sub(hull, ship);
            let mut client = gmind_client::MockClient::new();
            client.set_default("get_ship_state", json!({"position": ship}));
            client.set_default("list_ships", json!({"ships": []}));
            client.set_default(
                "list_nearby",
                json!({"objects": [{"ball_id": "7", "type_name": "Assembly", "distance": norm(line) - 50.0}]}),
            );
            let way = json!({"direction": normalize(line), "centre_distance": norm(line), "distance": norm(line) - 50.0});
            client.set_default("get_direction", way);
            let balls =
                collect_nearby_floating_balls(&mut client, [0.0; 3], [0.0, 0.0, 6_000.0], None, None, None).await;
            assert_eq!(balls.len(), 1);
            let off_m = norm(sub(balls[0].center, hull));
            assert!(off_m < 0.01, "after {flown_m} m of flight the hull is told {off_m} m off its place");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn our_own_hull_counts_once_when_a_drifting_object_is_checked_against_the_way() {
        const OUR_RADIUS_M: f64 = 83.57;
        const ITS_RADIUS_M: f64 = 20.0;
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let snap = ctx.read(&mut LeapGame::new(START, HALL, 60.0)).await.unwrap();
        let goal = add(START, [0.0, 0.0, 4_000.0]);
        for (line, is_in_the_way) in [
            ([120.0, 0.0, 2_000.0], false),
            ([100.0, 0.0, 2_000.0], true),
            // Past the goal, where our hull still reaches it from there, or no longer does.
            ([0.0, 0.0, 4_090.0], true),
            ([0.0, 0.0, 4_120.0], false),
        ] {
            // The game tells the distance from hull to hull.
            let gap_m = norm(line) - ITS_RADIUS_M - OUR_RADIUS_M;
            let mut client = gmind_client::MockClient::new();
            client.set_default("get_ship_state", json!({"position": START, "radius": OUR_RADIUS_M}));
            client.set_default("list_ships", json!({"ships": []}));
            client.set_default(
                "list_nearby",
                json!({"objects": [{"ball_id": "7", "type_name": "Assembly", "distance": gap_m}]}),
            );
            client.set_default(
                "get_direction",
                json!({"direction": normalize(line), "centre_distance": norm(line), "distance": gap_m}),
            );
            let balls = collect_nearby_floating_balls(&mut client, START, goal, None, None, None).await;
            assert_eq!(balls.len(), 1);
            assert!((balls[0].radius_m - ITS_RADIUS_M).abs() < 1e-6, "told as {} m", balls[0].radius_m);

            let mut watch = ObstacleWatch {
                planned: HashMap::new(),
                ship_radius_m: OUR_RADIUS_M,
                own_ball_id: None,
                exclude_ball_id: None,
                last_checked_at: None,
                defer_until_brake: false,
            };
            let alert = check_drifting_obstacle(
                &mut client, &snap, Some(START), START, goal, None, 0, 1, 4.0, &mut watch, &ctx,
            )
            .await;
            assert_eq!(alert.is_some(), is_in_the_way, "an object at {line:?} from the ship: {alert:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn planned_wreck_drifting_along_or_away_does_not_replan_and_far_wreck_replans_in_flight() {
        // Proof for #91:
        // 1) A wreck already in the plan beside the way drifts along it and away: no replan, no stop.
        // 2) A planned wreck that drifts closer to the way triggers an in-flight replan without stopping.
        // 3) A new wreck 3 km ahead triggers one more hook query and no stop before reaching the goal.
        // 4) A new wreck within braking distance stops as before.
        // 5) A far wreck whose new plan turns sharply brakes before taking the sharp turn.
        let goal = add(START, [0.0, 0.0, 4_000.0]);

        type TickFn = Box<dyn FnMut(&mut CrecheGame, &str) + Send>;
        type AddedFn = Box<dyn Fn(&CrecheGame) -> bool + Send>;
        struct ScenarioGame {
            inner: CrecheGame,
            nearby_checks: usize,
            on_tick: TickFn,
            emit_added: AddedFn,
        }
        impl GhostClient for ScenarioGame {
            type Beside = <CrecheGame as GhostClient>::Beside;
            async fn beside(&self) -> Result<Self::Beside> {
                self.inner.beside().await
            }
            fn holds_lease(&self) -> bool {
                self.inner.holds_lease()
            }
            async fn try_claim(&mut self, holder: &str, lease_s: u32) -> Result<Value> {
                self.inner.try_claim(holder, lease_s).await
            }
            async fn release(&mut self) -> Result<()> {
                self.inner.release().await
            }
            async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
                if command == "list_nearby" {
                    self.nearby_checks += 1;
                }
                (self.on_tick)(&mut self.inner, command);
                self.inner.call(command, arguments).await
            }
            async fn wait_event(&mut self, events: &[&str], timeout: Duration) -> Result<Option<Value>> {
                self.inner.wait_event(events, timeout).await
            }
            fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
                self.inner.kept()
            }
            fn since_landing(&self) -> Option<Duration> {
                self.inner.since_landing()
            }
            fn set_harmless(&self, ids: std::collections::HashSet<String>) {
                self.inner.set_harmless(ids);
            }
            fn is_in_front(&self) -> Option<bool> {
                self.inner.is_in_front()
            }
            fn recent_events(&self, event: &str, within: Duration) -> Option<Vec<Value>> {
                if event == "object_added" && (self.emit_added)(&self.inner) {
                    return Some(vec![json!({"event": "object_added"})]);
                }
                self.inner.recent_events(event, within)
            }
        }

        let wreck_entry = |id: &str, pos: Vec3, dist: f64| {
            json!({
                "ball_id": id,
                "type_name": "Assembly Wreck",
                "group_name": "Wreck",
                "distance": dist,
                "position": pos,
                "radius": 18.0
            })
        };

        // Case 1: planned wreck beside the way drifts along it (+25 m Z) and away (+15 m X): no replan.
        {
            let (opts, queries) = hook_that_says(vec![way(&[goal])]);
            let mut inner = ship_in_the_hull();
            // 50 m off the line: clear of hull_gap_m (18 + 28.3 = 46.3 m) but inside needed_m
            // (56.3 m), so old code triggered route_obstacle_replan on any >= 5 m parallel drift.
            let initial_pos = [START[0] + 50.0, START[1], START[2] + 2_000.0];
            inner.ship.extra_nearby = vec![wreck_entry("planned-wreck-1", initial_pos, 2_000.0)];
            let mut game = ScenarioGame {
                inner,
                nearby_checks: 0,
                on_tick: Box::new(move |g, _| {
                    let z_prog = g.ship.position[2] - START[2];
                    let pos = if z_prog >= 600.0 {
                        [START[0] + 65.0, START[1], START[2] + 2_040.0]
                    } else if z_prog >= 150.0 {
                        [START[0] + 50.0, START[1], START[2] + 2_025.0]
                    } else {
                        initial_pos
                    };
                    g.ship.extra_nearby = vec![wreck_entry("planned-wreck-1", pos, norm(sub(pos, g.ship.position)))];
                }),
                emit_added: Box::new(|_| false),
            };
            fly_route(&mut game, goal, 100.0, &mut ExecContext::new(0.0, &opts)).await.unwrap();
            let qs = queries();
            assert_eq!(qs.len(), 1, "wreck drifting along and away must not replan");
            assert!(
                qs[0].balls.iter().any(|b| b.ball_id.as_deref() == Some("planned-wreck-1")),
                "initial query must include planned-wreck-1"
            );
            assert!(game.nearby_checks >= 3, "in-flight drift check must run multiple times");
            assert_eq!(times(&game.inner, "stop"), 0, "no stop order expected when wreck drifts along/away");
            assert!(norm(sub(game.inner.ship.position, goal)) <= 100.0);
        }

        // Case 2: planned wreck beside the way drifts 10 m closer to the way (still 2 km ahead):
        // triggers 1 in-flight replan and 0 stops.
        {
            let bypass = [START[0] - 180.0, START[1], START[2] + 2_000.0];
            let (opts, queries) = hook_that_says(vec![way(&[goal]), way(&[bypass, goal])]);
            let mut inner = ship_in_the_hull();
            let initial_pos = [START[0] + 50.0, START[1], START[2] + 2_000.0];
            inner.ship.extra_nearby = vec![wreck_entry("planned-wreck-closer", initial_pos, 2_000.0)];
            let mut game = ScenarioGame {
                inner,
                nearby_checks: 0,
                on_tick: Box::new(move |g, _| {
                    let pos = if g.ship.position[2] >= START[2] + 150.0 {
                        [START[0] + 40.0, START[1], START[2] + 2_000.0]
                    } else {
                        initial_pos
                    };
                    g.ship.extra_nearby = vec![wreck_entry("planned-wreck-closer", pos, norm(sub(pos, g.ship.position)))];
                }),
                emit_added: Box::new(|g| g.ship.position[2] >= START[2] + 150.0),
            };
            fly_route(&mut game, goal, 100.0, &mut ExecContext::new(0.0, &opts)).await.unwrap();
            assert_eq!(queries().len(), 2, "planned wreck drifting closer must trigger 1 replan");
            assert_eq!(times(&game.inner, "stop"), 0, "in-flight replan for 2 km wreck must not stop");
            assert!(norm(sub(game.inner.ship.position, goal)) <= 100.0);
        }

        // Case 3: new wreck on the way 3 km ahead: one more question to the hook, and zero stop
        // orders before arriving at the goal.
        {
            let wreck_pos = [START[0], START[1], START[2] + 3_200.0];
            let bypass = [START[0] + 250.0, START[1], START[2] + 3_200.0];
            let (opts, queries) = hook_that_says(vec![way(&[goal]), way(&[bypass, goal])]);
            let inner = ship_in_the_hull();
            let mut spawned = false;
            let mut game = ScenarioGame {
                inner,
                nearby_checks: 0,
                on_tick: Box::new(move |g, _| {
                    if !spawned && g.ship.position[2] >= START[2] + 150.0 {
                        spawned = true;
                        g.ship.extra_nearby = vec![wreck_entry(
                            "far-wreck-3km",
                            wreck_pos,
                            norm(sub(wreck_pos, g.ship.position)),
                        )];
                    }
                }),
                emit_added: Box::new(|g| !g.ship.extra_nearby.is_empty()),
            };
            fly_route(&mut game, goal, 100.0, &mut ExecContext::new(0.0, &opts)).await.unwrap();
            let qs = queries();
            assert_eq!(qs.len(), 2, "new 3 km wreck must ask hook once more");
            assert!(
                qs[1].balls.iter().any(|b| b.ball_id.as_deref() == Some("far-wreck-3km")),
                "replan query must carry far-wreck-3km: {:?}",
                qs[1].balls
            );
            assert_eq!(
                times(&game.inner, "stop"),
                0,
                "new 3 km wreck must replan in flight with zero stop orders"
            );
            assert!(norm(sub(game.inner.ship.position, goal)) <= 100.0);
        }

        // Case 4: new wreck within braking distance (~230 m ahead): stops immediately as today.
        {
            let wreck_pos = [START[0], START[1], START[2] + 400.0];
            let bypass = [START[0] + 180.0, START[1], START[2] + 400.0];
            let (opts, queries) = hook_that_says(vec![way(&[goal]), way(&[bypass, goal])]);
            let inner = ship_in_the_hull();
            let mut spawned = false;
            let mut game = ScenarioGame {
                inner,
                nearby_checks: 0,
                on_tick: Box::new(move |g, _| {
                    if !spawned && g.ship.position[2] >= START[2] + 150.0 {
                        spawned = true;
                        g.ship.extra_nearby = vec![wreck_entry(
                            "near-wreck-brake",
                            wreck_pos,
                            norm(sub(wreck_pos, g.ship.position)),
                        )];
                    }
                }),
                emit_added: Box::new(|g| !g.ship.extra_nearby.is_empty()),
            };
            fly_route(&mut game, goal, 100.0, &mut ExecContext::new(0.0, &opts)).await.unwrap();
            assert_eq!(queries().len(), 2, "wreck within braking distance must replan");
            assert!(
                times(&game.inner, "stop") >= 1,
                "wreck within braking distance must stop before replanning"
            );
            assert!(norm(sub(game.inner.ship.position, goal)) <= 100.0);
        }

        // Case 5: new wreck 3 km ahead whose new plan turns sharply (> 25 deg): plan_saved brakes
        // before taking the sharp turn.
        {
            let wreck_pos = [START[0], START[1], START[2] + 3_200.0];
            let sharp_bypass = [START[0] + 2_000.0, START[1], START[2] + 400.0];
            let (opts, queries) = hook_that_says(vec![
                way(&[goal]),
                way(&[sharp_bypass, goal]),
                way(&[sharp_bypass, goal]),
            ]);
            let inner = ship_in_the_hull();
            let mut spawned = false;
            let mut game = ScenarioGame {
                inner,
                nearby_checks: 0,
                on_tick: Box::new(move |g, _| {
                    if !spawned && g.ship.position[2] >= START[2] + 150.0 {
                        spawned = true;
                        g.ship.extra_nearby = vec![wreck_entry(
                            "far-wreck-sharp",
                            wreck_pos,
                            norm(sub(wreck_pos, g.ship.position)),
                        )];
                    }
                }),
                emit_added: Box::new(|g| !g.ship.extra_nearby.is_empty()),
            };
            fly_route(&mut game, goal, 100.0, &mut ExecContext::new(0.0, &opts)).await.unwrap();
            assert!(queries().len() >= 2, "far wreck with sharp turn must replan");
            assert!(
                times(&game.inner, "stop") >= 1,
                "sharp turn on in-flight replan must brake first"
            );
            assert!(norm(sub(game.inner.ship.position, goal)) <= 100.0);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn drifting_object_ahead_without_saved_plan_keeps_flying_and_brakes_only_if_still_in_way() {
        let goal = add(START, [0.0, 0.0, 4_000.0]);
        let obj_pos = [START[0], START[1], START[2] + 1_250.0];
        let moved_out_pos = [START[0] + 400.0, START[1], START[2] + 1_250.0];
        let bypass = [START[0] + 220.0, START[1], START[2] + 1_250.0];

        type TickFn = Box<dyn FnMut(&mut CrecheGame, &str) + Send>;
        type AddedFn = Box<dyn Fn(&CrecheGame) -> bool + Send>;
        struct DriftGame {
            inner: CrecheGame,
            on_tick: TickFn,
            emit_added: AddedFn,
        }
        impl GhostClient for DriftGame {
            type Beside = <CrecheGame as GhostClient>::Beside;
            async fn beside(&self) -> Result<Self::Beside> {
                self.inner.beside().await
            }
            fn holds_lease(&self) -> bool {
                self.inner.holds_lease()
            }
            async fn try_claim(&mut self, holder: &str, lease_s: u32) -> Result<Value> {
                self.inner.try_claim(holder, lease_s).await
            }
            async fn release(&mut self) -> Result<()> {
                self.inner.release().await
            }
            async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
                (self.on_tick)(&mut self.inner, command);
                self.inner.call(command, arguments).await
            }
            async fn wait_event(&mut self, events: &[&str], timeout: Duration) -> Result<Option<Value>> {
                self.inner.wait_event(events, timeout).await
            }
            fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
                self.inner.kept()
            }
            fn since_landing(&self) -> Option<Duration> {
                self.inner.since_landing()
            }
            fn set_harmless(&self, ids: std::collections::HashSet<String>) {
                self.inner.set_harmless(ids);
            }
            fn is_in_front(&self) -> Option<bool> {
                self.inner.is_in_front()
            }
            fn recent_events(&self, event: &str, within: Duration) -> Option<Vec<Value>> {
                if event == "object_added" && (self.emit_added)(&self.inner) {
                    return Some(vec![json!({"event": "object_added"})]);
                }
                self.inner.recent_events(event, within)
            }
        }

        let obj_entry = |id: &str, pos: Vec3, dist: f64| {
            json!({
                "ball_id": id,
                "type_name": "Assembly Wreck",
                "group_name": "Wreck",
                "distance": dist,
                "position": pos,
                "radius": 18.0
            })
        };

        // Case 1: object drifts into the way 1,100 m ahead (no saved plan fits) and drifts out
        // before braking distance: zero stop orders and the ship arrives.
        {
            let (opts, queries) = hook_that_says(vec![way(&[goal]), DetourReply::UnknownSite]);
            let inner = ship_in_the_hull();
            let mut game = DriftGame {
                inner,
                on_tick: Box::new(move |g, _| {
                    let z_prog = g.ship.position[2] - START[2];
                    if z_prog >= 600.0 {
                        g.ship.extra_nearby = vec![obj_entry(
                            "drift-obj-clear",
                            moved_out_pos,
                            norm(sub(moved_out_pos, g.ship.position)),
                        )];
                    } else if z_prog >= 150.0 {
                        g.ship.extra_nearby = vec![obj_entry(
                            "drift-obj-clear",
                            obj_pos,
                            norm(sub(obj_pos, g.ship.position)),
                        )];
                    }
                }),
                emit_added: Box::new(|g| !g.ship.extra_nearby.is_empty()),
            };
            fly_route(&mut game, goal, 100.0, &mut ExecContext::new(0.0, &opts)).await.unwrap();
            let qs = queries();
            assert_eq!(qs.len(), 2, "must try saved replan once without stopping: {qs:?}");
            assert!(qs[1].surroundings.is_none(), "must not fall through to full surroundings scan");
            assert_eq!(
                times(&game.inner, "stop"),
                0,
                "object that clears before braking distance must cause zero stops"
            );
            assert!(norm(sub(game.inner.ship.position, goal)) <= 100.0);
        }

        // Case 2: object drifts into the way 1,100 m ahead (no saved plan fits) and stays in the
        // way: ship keeps flying until braking distance, brakes there, replans around it, arrives.
        {
            let (opts, queries) = hook_that_says(vec![
                way(&[goal]),
                DetourReply::UnknownSite,
                DetourReply::UnknownSite,
                way(&[bypass, goal]),
            ]);
            let inner = ship_in_the_hull();
            let stop_zs = std::sync::Arc::new(std::sync::Mutex::new(Vec::<f64>::new()));
            let stop_zs_cb = std::sync::Arc::clone(&stop_zs);
            let mut game = DriftGame {
                inner,
                on_tick: Box::new(move |g, command| {
                    if command == "stop" {
                        stop_zs_cb.lock().unwrap().push(g.ship.position[2]);
                    }
                    if g.ship.position[2] >= START[2] + 150.0 {
                        g.ship.extra_nearby = vec![obj_entry(
                            "drift-obj-stay",
                            obj_pos,
                            norm(sub(obj_pos, g.ship.position)),
                        )];
                    }
                }),
                emit_added: Box::new(|g| !g.ship.extra_nearby.is_empty()),
            };
            fly_route(&mut game, goal, 100.0, &mut ExecContext::new(0.0, &opts)).await.unwrap();
            let stops = stop_zs.lock().unwrap().clone();
            assert!(!stops.is_empty(), "object that stays in the way must brake at braking distance");
            let first_stop_z = stops[0];
            let dist_at_first_stop = (obj_pos[2] - first_stop_z) - 18.0;
            assert!(
                first_stop_z > START[2] + 800.0 && dist_at_first_stop <= 450.0,
                "must brake at braking distance, not 1,100 m out (first_stop_z={}, dist={:.1} m)",
                first_stop_z - START[2],
                dist_at_first_stop
            );
            let qs = queries();
            assert!(
                qs.iter().any(|q| q.surroundings.is_some()),
                "must plan from surroundings once stopped at braking distance"
            );
            assert!(norm(sub(game.inner.ship.position, goal)) <= 100.0);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn warm_in_shade_planned_sunlit_route_cools_before_departing_and_takes_no_injuries() {
        // A warm ship resting in 2.7 K shade (460 K, grace=0, triggered=false) beside a
        // non-enclosing large structure (`gap > 0`, `route_enclosing == false`) whose next step is
        // a planned 8.2 km engine route through 681 K sun must wait in shade until cool enough
        // instead of failing `route_too_hot` pre-departure, then fly the planned route with 0 Shell
        // injuries.
        let shade = [1.5e10, 0.0, 0.0];
        let mid = [1.5e10, 4_100.0, 0.0];
        let dest = [1.5e10, 8_200.0, 0.0];
        let mut sunlight = gmind_testgame::Sunlight::of(681.0, shade, 460.0);
        sunlight.shades = vec![(shade, 700.0)];

        let mut game = LeapGame::new(shade, dest, 0.0);
        let mut atlas = ghost_world::Atlas::default();
        let sys = atlas.system_mut(game.system_id());
        sys.record_stars(&[[0.0; 3]], 1_000);
        sys.frostline_m = Some(sunlight.frostline_m);
        sys.record_verified_shade(
            serde_json::from_value(json!({"point": shade, "external_k": 2.7, "verified_ms": 1_000}))
                .unwrap(),
        );

        // Answer only `surroundings` queries (reject `saved_site:true`) so `plan()` runs with
        // `structure.enclosing == false` and exercises `fly_planned`'s pre-departure heat check.
        let dir = tempfile::tempdir().unwrap();
        let ans_json = serde_json::to_string(&way(&[mid, dest])).unwrap();
        std::fs::write(dir.path().join("answers"), format!("{ans_json}\n")).unwrap();
        let asked = dir.path().join("asked");
        let script = format!(
            r#"cd {} && q=$(cat) && case "$q" in *'"surroundings":{{'*) printf '%s\n' "$q" >> asked && sed -n "$(wc -l < asked | tr -d ' ')p" answers ;; *) exit 1 ;; esac"#,
            dir.path().display()
        );
        let hook = WaypointDetourHook::from_command(
            vec!["sh".into(), "-c".into(), script],
            Duration::from_secs(5),
        );
        let mut opts = RunOptions { detour_hook: Some(hook), ..RunOptions::default() };
        opts.atlas = Some(atlas);
        opts.poll_interval = Duration::from_secs(1);

        game.sunlight = Some(sunlight);
        game.may_wait_s = f64::INFINITY;
        game.mock.set_default(
            "list_collision_objects",
            json!({"objects": [{
                "ball_id": "hull",
                "type_name": "Structure",
                "boxes": 40,
                "pieces": 40,
                "radius": 200.0,
                "gap": 100.0
            }]}),
        );
        game.mock.set_default(
            "get_collision_shapes",
            json!({
                "objects": [{
                    "ball_id": "hull",
                    "type_name": "Structure",
                    "spheres": [],
                    "boxes": [],
                    "faces": []
                }],
                "truncated": false,
                "next_skip_triangles": 0
            }),
        );
        game.mock.set_default("list_nearby", json!({"objects": [], "entries": []}));

        let flown = fly_route(&mut game, dest, 100.0, &mut ExecContext::new(0.0, &opts))
            .await
            .expect("warm-in-shade planned sunlit route must cool in shade first and then fly");
        assert_eq!(
            flown["waypoints"].as_u64(),
            Some(2),
            "expected planned 2-waypoint route to run, got {flown:?}"
        );
        let asked_raw = std::fs::read_to_string(&asked).unwrap_or_default();
        assert!(
            !asked_raw.trim().is_empty(),
            "test must exercise plan() with surroundings (route_enclosing == false)"
        );
        assert!(
            norm(sub(game.position, dest)) <= 120.0,
            "ship must reach route destination, ended at {:?}",
            game.position
        );
        let sun_end = game.sunlight.unwrap();
        assert_eq!(
            sun_end.injuries.floor(),
            0.0,
            "cooled-in-shade planned sunlit route must take 0 Shell injuries (peak {:.1} K)",
            sun_end.peak_k
        );
        assert!(
            game.time_s > 130.0,
            "ship must have waited in shade to cool before flying 8.2 km (elapsed {:.1} s)",
            game.time_s
        );
    }

    #[test]
    fn corner_plan_computes_aim_and_safe_speed_by_room_and_angle() {
        let start = [0.0, 0.0, 0.0];
        let corner = [400.0, 0.0, 0.0];
        let right_turn = [400.0, 0.0, 400.0];
        let gentle_turn = [800.0, 0.0, 230.94]; // 30 deg bend (sin = 0.5)

        // Wide 90-deg corner (120 m room at 45 m/s with 2 s lag): full speed fits inside room_m,
        // so aim_point extends past the corner to prevent premature braking.
        let wide = CornerPlan::new(start, Some(start), corner, right_turn, 120.0, 45.0, 2.0).unwrap();
        assert!((wide.safe_speed_mps - 45.0).abs() < 1e-6);
        assert!(wide.aim_past_m() > 100.0, "wide corner must aim past to avoid braking: {}", wide.aim_past_m());
        assert!(wide.ready_to_turn(corner, Some([281.0, 0.0, 0.0]), 119.0, 45.0, 2.0));
        assert!(!wide.ready_to_turn(corner, Some([275.0, 0.0, 0.0]), 125.0, 45.0, 2.0));

        // Medium 90-deg corner (90 m room at 45 m/s with 2 s lag): slows to ~34 m/s so coast fits
        // inside 90 m, placing aim_point on the checked incoming leg before corner.
        let medium = CornerPlan::new(start, Some(start), corner, right_turn, 90.0, 45.0, 2.0).unwrap();
        assert!(medium.safe_speed_mps > 32.0 && medium.safe_speed_mps < 36.0, "got {}", medium.safe_speed_mps);
        assert!(medium.aim_offset_m < 0.0, "medium corner must brake before switch: {}", medium.aim_offset_m);
        assert!(!medium.ready_to_turn(corner, Some([311.0, 0.0, 0.0]), 89.0, 45.0, 2.0), "must not turn while coast exceeds room");
        assert!(medium.ready_to_turn(corner, Some([311.0, 0.0, 0.0]), 89.0, 34.0, 2.0));

        // Tight 90-deg corner (6 m room): slows to ~2.4 m/s, does not turn at 45 m/s.
        let tight = CornerPlan::new(start, Some(start), corner, right_turn, 6.0, 45.0, 2.0).unwrap();
        assert!(tight.safe_speed_mps <= 2.6, "tight corner safe speed must stay slow: {}", tight.safe_speed_mps);
        assert_eq!(tight.aim_past_m(), 0.0);
        assert!(!tight.ready_to_turn(corner, Some([392.0, 0.0, 0.0]), 8.0, 45.0, 2.0));
        assert!(!tight.ready_to_turn(corner, Some([394.5, 0.0, 0.0]), 5.5, 20.0, 2.0));
        assert!(tight.ready_to_turn(corner, Some([394.5, 0.0, 0.0]), 5.5, 2.0, 2.0));

        // 30-deg bend with 119 m room: full 45 m/s fits within 0.5 m outer stray.
        let gentle = CornerPlan::new(start, Some(start), corner, gentle_turn, 119.0, 45.0, 2.0).unwrap();
        assert!((gentle.safe_speed_mps - 45.0).abs() < 1e-6);
        assert!(gentle.aim_past_m() > 100.0);
    }

    #[tokio::test(start_paused = true)]
    async fn four_corner_walled_way_keeps_speed_on_wide_corners_and_slows_for_tight_corner() {
        use ghost_world::shapes::OrientedBox;
        use gmind_testgame::walls::WallWorld;

        struct CornerTraceGame {
            inner: CrecheGame,
            corners: [Vec3; 4],
            /// Minimum observed speed within 120 m of each corner once the ship has accelerated.
            min_speed_near: [f64; 4],
        }

        impl CornerTraceGame {
            fn sample(&mut self) {
                let pos = self.inner.ship.position;
                let spd = norm(self.inner.ship.velocity);
                for (i, &c) in self.corners.iter().enumerate() {
                    if norm(sub(pos, c)) <= 120.0 && self.inner.ship.time_s > 4.0 {
                        self.min_speed_near[i] = self.min_speed_near[i].min(spd);
                    }
                }
            }
        }

        impl GhostClient for CornerTraceGame {
            type Beside = <CrecheGame as GhostClient>::Beside;
            async fn beside(&self) -> Result<Self::Beside> {
                self.inner.beside().await
            }
            fn holds_lease(&self) -> bool {
                self.inner.holds_lease()
            }
            async fn try_claim(&mut self, holder: &str, lease_s: u32) -> Result<Value> {
                self.inner.try_claim(holder, lease_s).await
            }
            async fn release(&mut self) -> Result<()> {
                self.inner.release().await
            }
            async fn call(&mut self, command: &str, args: Value) -> Result<Value> {
                let reply = self.inner.call(command, args).await;
                self.sample();
                reply
            }
            async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
                // Step in 0.1 s slices so corner speed minimums are captured at full physics cadence.
                let step = Duration::from_millis(100);
                let mut remaining = timeout;
                while remaining > Duration::ZERO {
                    let slice = remaining.min(step);
                    remaining = remaining.saturating_sub(slice);
                    let ev = self.inner.wait_event(names, slice).await?;
                    self.sample();
                    if ev.is_some() {
                        return Ok(ev);
                    }
                }
                Ok(None)
            }
            fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
                self.inner.kept()
            }
            fn since_landing(&self) -> Option<Duration> {
                self.inner.since_landing()
            }
            fn set_harmless(&self, ids: std::collections::HashSet<String>) {
                self.inner.set_harmless(ids);
            }
            fn is_in_front(&self) -> Option<bool> {
                self.inner.is_in_front()
            }
            fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>> {
                self.inner.recent_events(name, within)
            }
        }

        // Four sharp (> 25 deg) corners in the X-Z plane:
        // - c0 (35 deg), c1 (40 deg), c2 (45 deg): wide corners with 90 m clear corner room.
        // - c3 (90 deg): tight girder corner with only 6 m clear corner room.
        let at = |dx: f64, dz: f64| [START[0] + dx, 0.0, dz];
        let start = START;
        let c0 = at(0.0, 450.0);
        let c1 = at(258.1, 818.6);
        let c2 = at(218.9, 1_266.9);
        let c3 = at(508.1, 1_611.6);
        let goal = at(814.6, 1_354.5);
        let corners = [c0, c1, c2, c3];
        let waypoints = vec![c0, c1, c2, c3, goal];

        // Build real 3D walls flanking every corner (LeapGame uses HULL_M = 28.3 m):
        // outer wall placed past each corner along the incoming leg, and inner pillar placed along
        // the corner bisector just clear of the planned turn chord.
        let pillar = |cx: f64, cz: f64, half: f64| OrientedBox {
            center: [START[0] + cx, 0.0, cz],
            axes: [[half, 0.0, 0.0], [0.0, 120.0, 0.0], [0.0, 0.0, half]],
        };
        let walls = WallWorld::new(
            "test-corridor",
            "Test Structure",
            vec![
                // c0 outer (surface at HULL_M + 2.0 m from corner along outward bisector) and inner pillar
                pillar(-34.7, 460.9, 5.0),
                pillar(100.1, 418.4, 8.0),
                // c1 outer (HULL_M + 2.08 m) and inner pillar
                pillar(293.2, 809.2, 5.0),
                pillar(156.7, 845.8, 8.0),
                // c2 outer (HULL_M + 2.0 m) and inner pillar
                pillar(184.2, 1_277.8, 5.0),
                pillar(319.0, 1_235.3, 8.0),
                // c3 tight outer (HULL_M + 2.06 m) and tight inner girder pillar
                pillar(505.0, 1_647.0, 5.0),
                pillar(513.5, 1_549.9, 5.0),
            ],
        );

        let run_case = |radii: Vec<f64>| {
            let waypoints = waypoints.clone();
            let walls = walls.clone();
            async move {
                let mut ship = LeapGame::new(start, goal, 0.0);
                ship.cruise_mps = 45.0;
                ship.mass_kg = 2.0 / 2.1e-6; // exact 2.0 s velocity lag
                ship.wall_world = Some(walls);
                ship.may_wait_s = f64::INFINITY;
                let inner = CrecheGame::new(ship, Vec::new());
                let mut game = CornerTraceGame {
                    inner,
                    corners,
                    min_speed_near: [f64::INFINITY; 4],
                };
                let reply = DetourReply::RockPath {
                    waypoints,
                    turn_radii_m: Some(radii),
                };
                let hook = WaypointDetourHook::in_process(move |_| Ok(reply.clone()));
                let opts = RunOptions { detour_hook: Some(hook), ..RunOptions::default() };
                if let Err(err) = fly_route(&mut game, goal, 40.0, &mut ExecContext::new(0.0, &opts)).await {
                    panic!(
                        "4-corner walled route failed: {err:#} (pos={:?}, wall_hits={}, locs={:?}, turns={:?})",
                        game.inner.ship.position,
                        game.inner.ship.wall_hits,
                        game.inner.ship.wall_hit_locations,
                        game.inner.ship.flown_from
                    );
                }
                let turn_pts: Vec<Vec3> = game.inner.ship.flown_from.iter().map(|leg| leg.1).collect();
                (
                    game.inner.ship.time_s,
                    game.inner.ship.wall_hits,
                    game.min_speed_near,
                    turn_pts,
                    game.inner.ship.position,
                )
            }
        };

        // Run with wide radii (120 m) on the 3 open corners and tight radius (6 m) on corner 4.
        let (fast_s, fast_hits, fast_mins, fast_turns, fast_pos) =
            run_case(vec![120.0, 120.0, 120.0, 6.0, 0.0]).await;
        assert_eq!(fast_hits, 0, "4-corner fast flight must not touch any wall");
        assert!(norm(sub(fast_pos, goal)) <= 45.0, "ended at {fast_pos:?}");
        assert_eq!(fast_turns.len(), 5, "expected 5 legs across 4 corners, got {fast_turns:?}");
        for i in 0..3 {
            assert!(
                fast_mins[i] >= 22.5,
                "wide corner {i} fell below half top speed (45/2 = 22.5 m/s): min={:.2} m/s (all={fast_mins:?})",
                fast_mins[i]
            );
        }
        assert!(
            fast_mins[3] < 12.0,
            "tight corner 3 (6 m radius) must still be taken slowly: min={:.2} m/s",
            fast_mins[3]
        );
        assert!(
            norm(sub(fast_turns[4], c3)) <= 6.0,
            "tight corner 3 must turn within 6 m: turned {:.2} m from c3",
            norm(sub(fast_turns[4], c3))
        );

        // Compare against taking all 4 corners slowly (6 m tight radii everywhere): wide corners must be faster.
        let (slow_s, slow_hits, _, _, _) = run_case(vec![6.0, 6.0, 6.0, 6.0, 0.0]).await;
        assert_eq!(slow_hits, 0, "slow baseline must also touch no wall");
        assert!(
            fast_s + 8.0 < slow_s,
            "rounding 3 wide corners at speed must save > 8 s vs tight braking (fast={fast_s:.1}s slow={slow_s:.1}s)"
        );
    }
}
