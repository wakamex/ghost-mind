//! Ways through the inside of structures, planned by the detour hook and flown point by point.
//!
//! The game steers round what it sees from where the ship is, and wanders inside a structure. So the
//! hook is told what stands around the ship and plans the whole way, and the ship keeps close to it.

use crate::exec::ExecContext;
use crate::exec::flight::{fly_point_guarded, steer_to_object, wait_for_flight_unsuppressed};
use crate::exec::leap::coast_tau_s;
use crate::exec::nav::{
    DetourQuery, DetourReply, Surroundings, WaypointDetourHook, fly_point, order_flight,
};
use crate::exec::pace::{Patience, SOON, arrival_due, coast_due, up_to};
use crate::resolve::{parse_vec3, place_told};
use crate::safety::SafetySnapshot;
use anyhow::{Context, Result, bail};
use ghost_world::safety_filter::point_to_segment_distance;
use ghost_world::shapes::{Hull, Vec3, add, dot, norm, normalize, scale, sub};
use gmind_client::{GhostClient, rate_limit_wait};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::time::Duration;
use tokio::time::Instant;

/// How often to plan a way before giving it up. A ship that missed a point has to plan again.
const ROUTE_TRIES: usize = 6;
/// Turning at a point any earlier cuts the corner, and a planned way keeps only some metres off the walls.
const TURN_M: f64 = 18.0;
/// Earlier waypoint switch on gentle bends (<= 25 deg) so sublight flight stays smooth instead of
/// crawling down to a stop at every straight-corridor waypoint.
const TURN_GENTLE_M: f64 = 60.0;
const GENTLE_TURN_COS: f64 = 0.90;
/// Collinear pruning thresholds for intermediate waypoints on a straight corridor (< 5 deg, <= 8 m).
const COLLINEAR_COS: f64 = 0.996;
const COLLINEAR_OFFSET_M: f64 = 8.0;
const END_M: f64 = 40.0;
/// Farther than this from a point, a wall may stand in front of the next one.
pub(crate) const MISSED_M: f64 = 75.0;
const BACK_OFF_M: f64 = 250.0;
const LOOK_M: f64 = 5_000.0;
/// Clearance beyond an enclosing structure's bounding box when deriving a fallback exit point.
pub(crate) const EXIT_CLEARANCE_M: f64 = 2_000.0;
/// How long and how far cached static structure surroundings remain reusable across legs.
const SURROUNDINGS_CACHE_AGE: Duration = Duration::from_secs(300);
const SURROUNDINGS_CACHE_MOVE_M: f64 = 20_000.0;
/// A hook takes seconds to plan through a large structure.
pub const PLAN_TIME: Duration = Duration::from_secs(60);
const AT_REST_MPS: f64 = 2.0;
/// An object of more parts than this can have an inside.
const LARGE_PARTS: u64 = 20;

/// Cached collision surroundings sampled at `sampled_at`, translated on demand as the ship moves.
#[derive(Clone)]
pub(crate) struct CachedSurroundings {
    pub solar_system_id: u64,
    pub sampled_at: Vec3,
    pub sampled_time: Instant,
    pub surroundings: Surroundings,
    pub enclosing_only: bool,
}

/// Flies to a point near or inside a structure. Goes by the hook's plan when there is a hook and something
/// large around, and leaves the way to the game otherwise. Fails when the hook finds no way.
pub(crate) async fn fly_route(
    client: &mut impl GhostClient,
    point: Vec3,
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    match fly_planned(client, point, gap_m, ctx).await? {
        Flight::Flown(flown) => Ok(flown),
        Flight::Unplanned => fly_point(client, point, gap_m, ctx).await,
        Flight::NoWay(why) => bail!(why),
    }
}

/// Flies straight to the next point of a way that ships have flown before. False when something stands in it.
pub(crate) async fn fly_on(
    client: &mut impl GhostClient,
    point: Vec3,
    ctx: &mut ExecContext<'_>,
) -> Result<bool> {
    wait_for_flight_unsuppressed(client, ctx.options).await;
    Ok(fly_straight(client, point, TURN_M, ctx).await? <= MISSED_M)
}

/// Flies to a point inside a structure like [`fly_route`], but leaves the way to the game also when the hook
/// finds none, and never Leaps, because no Leap gets through the walls.
pub(crate) async fn fly_by(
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
pub(crate) async fn fly_near(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    if let Some(place) = place_of(client, ball_id).await? {
        fly_planned(client, place, gap_m, ctx).await?;
    }
    steer_to_object(client, ball_id, gap_m, ctx.baseline_hull_damage, ctx.options).await?;
    Ok(())
}

/// The centre of an object that does not move.
pub(crate) async fn place_of(client: &mut impl GhostClient, ball_id: &str) -> Result<Option<Vec3>> {
    let ship = client.call("get_ship_state", json!({})).await?;
    let way = client.call("get_direction", json!({"ball_id": ball_id})).await?;
    Ok(parse_vec3(&ship["position"]).and_then(|here| place_told(&way, here)).map(|body| body.center))
}

/// What came of a flight by the hook's plan.
pub(crate) enum Flight {
    Flown(Value),
    /// There is no hook, nothing large stands around, or the hook knows of nothing in the way.
    Unplanned,
    /// Why the ship did not get there.
    NoWay(String),
}

pub(crate) async fn fly_planned(
    client: &mut impl GhostClient,
    point: Vec3,
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Flight> {
    wait_for_flight_unsuppressed(client, ctx.options).await;
    let Some(hook) = ctx.options.detour_hook.as_ref() else {
        return Ok(Flight::Unplanned);
    };
    for plans in 1..=ROUTE_TRIES {
        let waypoints = match plan(client, hook, point, ctx).await? {
            Ok(DetourReply::RockPath { waypoints }) if !waypoints.is_empty() => waypoints,
            Ok(DetourReply::Shut { reason }) => {
                let why = match reason.as_deref().filter(|r| !r.is_empty()) {
                    Some(r) => format!("no way through the structure to {point:?}: {r}"),
                    None => format!("no way through the structure to {point:?}"),
                };
                return Ok(Flight::NoWay(why));
            }
            Ok(_) => return Ok(Flight::Unplanned),
            Err(why) => return Ok(Flight::NoWay(why)),
        };
        if fly_way(client, &waypoints, gap_m, ctx).await? {
            let flown = json!({"point": point, "plans": plans, "waypoints": waypoints.len()});
            return Ok(Flight::Flown(flown));
        }
        back_off(client, ctx).await?;
    }
    Ok(Flight::NoWay(format!("missed the way to the point {ROUTE_TRIES} times")))
}

/// What the hook answers about the way to `point`, or why it does not. `Clear` when nothing large stands
/// around the ship.
async fn plan(
    client: &mut impl GhostClient,
    hook: &WaypointDetourHook,
    point: Vec3,
    ctx: &mut ExecContext<'_>,
) -> Result<std::result::Result<DetourReply, String>> {
    let Some((ship, surroundings)) = surroundings(client, ctx).await? else {
        return Ok(Ok(DetourReply::Clear));
    };
    let query = DetourQuery {
        solar_system_id: ship["solar_system_id"].as_u64().unwrap_or(0),
        from: parse_vec3(&ship["position"]).context("ship position unavailable")?,
        to: point,
        ship_radius_m: ship["radius"].as_f64().unwrap_or(30.0),
        surroundings: Some(surroundings),
    };
    let hook = hook.clone().with_timeout(PLAN_TIME);
    let mut answer = std::pin::pin!(hook.query(&query));
    loop {
        if let Ok(reply) = tokio::time::timeout(Duration::from_secs(1), &mut answer).await {
            return Ok(reply.map_err(|err| format!("planning a way through the structure: {err:#}")));
        }
        ctx.look(client, "planning a way").await?;
    }
}

/// Stops the ship and waits until it rests.
pub(crate) async fn come_to_rest(client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<SafetySnapshot> {
    let snap = ctx.look(client, "coming to rest").await?;
    if snap.speed <= AT_REST_MPS {
        return Ok(snap);
    }
    let _ = client.call("stop", json!({})).await;
    coast_down(client, AT_REST_MPS, ctx).await
}

/// Waits until a ship that coasts has slowed down to `to_mps`.
pub(crate) async fn coast_down(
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
pub(crate) async fn surroundings(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
) -> Result<Option<(Value, Surroundings)>> {
    surroundings_inner(client, ctx, false).await
}

/// Like [`surroundings`], but only fetches `get_collision_shapes` for large structures that enclose
/// the ship (`gap <= 0` or missing), avoiding minutes of rate-limited shape reads on nearby
/// non-enclosing assemblies and docks when identifying a creche hull.
pub(crate) async fn surroundings_enclosing(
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
    let objects = listed["objects"].as_array().cloned().unwrap_or_default();
    let parts = |object: &Value| ["boxes", "pieces"].iter().filter_map(|part| object[part].as_u64()).sum::<u64>();
    let mut samples = Vec::new();
    // Loose rocks are listed as one object, which has no way of being turned.
    for large in objects.iter().filter(|o| {
        parts(o) > LARGE_PARTS
            && o["type_name"] != "Dungeon Decor"
            && (!enclosing_only || !o["gap"].as_f64().is_some_and(|g| g > 0.0))
    }) {
        let args = json!({"ball_id": large["ball_id"], "max_triangles": 100});
        samples.push(read_geometry(client, "get_collision_shapes", args, ctx).await?);
    }
    let ship = client.call("get_ship_state", json!({})).await?;
    if samples.is_empty() {
        return Ok(None);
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
pub(crate) fn derive_exit_point(hulls: &[Hull], ship_pos: Vec3) -> Option<Vec3> {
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
    let objects = listed["objects"].as_array().cloned().unwrap_or_default();
    let parts = |object: &Value| ["boxes", "pieces"].iter().filter_map(|part| object[part].as_u64()).sum::<u64>();
    let mut samples = Vec::new();
    for large in objects.iter().filter(|o| parts(o) > LARGE_PARTS && o["type_name"] != "Dungeon Decor") {
        let args = json!({"ball_id": large["ball_id"], "max_triangles": max_triangles});
        samples.push(read_geometry_readonly(client, "get_collision_shapes", args).await?);
    }
    let ship = client.call("get_ship_state", json!({})).await?;
    let around = (!samples.is_empty()).then_some(Surroundings { objects, samples });
    Ok((ship, around))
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
pub(crate) fn simplify_waypoints(from: Vec3, waypoints: &[Vec3]) -> Vec<Vec3> {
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

/// Flies straight from point to point. False when the ship ended too far from one to go on.
async fn fly_way(
    client: &mut impl GhostClient,
    waypoints: &[Vec3],
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<bool> {
    let start_pos = match ctx.seen.as_ref().and_then(|s| s.position) {
        Some(pos) => Some(pos),
        None => client
            .call("get_ship_state", json!({}))
            .await
            .ok()
            .and_then(|s| parse_vec3(&s["position"])),
    };
    let simplified;
    let chain: &[Vec3] = match start_pos {
        Some(from) => {
            simplified = simplify_waypoints(from, waypoints);
            &simplified
        }
        None => waypoints,
    };
    let mut prev = start_pos;
    for (i, &point) in chain.iter().enumerate() {
        let last = i + 1 == chain.len();
        let near_m = if last {
            gap_m.max(END_M)
        } else if let Some(from) = prev {
            let next = chain[i + 1];
            let leg_m = norm(sub(point, from));
            match (normalize(sub(point, from)), normalize(sub(next, point))) {
                (Some(d1), Some(d2)) if dot(d1, d2) >= GENTLE_TURN_COS => {
                    (leg_m * 0.35).clamp(TURN_M, TURN_GENTLE_M)
                }
                _ => TURN_M,
            }
        } else {
            TURN_M
        };
        if fly_straight(client, point, near_m, ctx).await? > near_m.max(MISSED_M) {
            return Ok(false);
        }
        prev = Some(point);
    }
    Ok(true)
}

/// Flies straight at a point until the ship is within `near_m` of it or its flight ends, and returns how
/// far off it is then.
async fn fly_straight(
    client: &mut impl GhostClient,
    point: Vec3,
    near_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<f64> {
    let [x, y, z] = point;
    let flight = json!({"ball_id": 0, "x": x, "y": y, "z": z, "distance": 1, "go_around": false});
    order_flight(client, flight).await.context("fly_to waypoint failed")?;
    let poll = ctx.options.poll_interval;
    let tau_s = coast_tau_s(client).await;
    let mut patience = Patience::new(ctx.options.max_flight_polls, poll);
    let mut wait = SOON.min(poll);
    loop {
        let goes_on = patience.wait(client, &["came_to_rest", "collision"], wait).await;
        let snap = ctx.look(client, "flying a route").await?;
        let left_m = snap.position.map_or(f64::INFINITY, |here| norm(sub(point, here)));
        if left_m <= near_m {
            return Ok(left_m);
        }
        let flight = client.call("get_flight_input", json!({})).await?;
        if !goes_on || flight["guided"]["flight"].is_null() {
            let _ = client.call("stop", json!({})).await;
            return Ok(left_m);
        }
        wait = arrival_due(left_m, near_m, snap.speed, tau_s, poll);
    }
}

/// Moves a ship that is stuck at a wall to where it has the most room.
async fn back_off(client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<()> {
    ctx.cached_surroundings = None;
    let ship = client.call("get_ship_state", json!({})).await?;
    let here = parse_vec3(&ship["position"]).context("ship position unavailable")?;
    let radius_m = ship["radius"].as_f64().unwrap_or(30.0);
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
    let most = room.into_values().max_by(|a, b| a.1.total_cmp(&b.1));
    let (direction, free_m) = most.context("look_around shows no direction")?;
    let open = add(here, scale(direction, (free_m / 2.0).min(BACK_OFF_M)));
    fly_straight(client, open, END_M, ctx).await.map(drop)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::exec::creche_game::CrecheGame;
    use crate::exec::leap_game::LeapGame;
    use crate::runner::RunOptions;

    const START: Vec3 = [500_000.0, 0.0, 0.0];
    const HALL: Vec3 = [500_000.0, 0.0, 900.0];
    const DOOR: Vec3 = [500_700.0, 0.0, 900.0];
    const END: Vec3 = [500_700.0, 800.0, 900.0];

    /// Options with a hook that writes down what it is asked and gives these answers in turn.
    fn hook_that_says(answers: Vec<DetourReply>) -> (RunOptions, impl Fn() -> Vec<DetourQuery>) {
        let dir = tempfile::tempdir().unwrap();
        let answers: Vec<String> = answers.iter().map(|a| serde_json::to_string(a).unwrap()).collect();
        std::fs::write(dir.path().join("answers"), answers.join("\n") + "\n").unwrap();
        let asked = dir.path().join("asked");
        let script = format!(
            "cd {} && cat >> asked && echo >> asked && sed -n $(wc -l < asked)p answers",
            dir.path().display()
        );
        let command = vec!["sh".into(), "-c".into(), script];
        let hook = WaypointDetourHook { command, timeout: Duration::from_millis(1) };
        let opts = RunOptions { detour_hook: Some(hook), ..RunOptions::default() };
        let queries = move || {
            let _kept = &dir;
            let asked = std::fs::read_to_string(&asked).unwrap_or_default();
            asked.lines().map(|line| serde_json::from_str(line).unwrap()).collect()
        };
        (opts, queries)
    }

    fn way(waypoints: &[Vec3]) -> DetourReply {
        DetourReply::RockPath { waypoints: waypoints.to_vec() }
    }

    fn ship_in_the_hull() -> CrecheGame {
        CrecheGame::new(LeapGame::new(START, HALL, 60.0), Vec::new())
    }

    #[tokio::test(start_paused = true)]
    async fn a_route_goes_from_point_to_point_of_the_way_the_hook_plans() {
        let (opts, queries) = hook_that_says(vec![way(&[HALL, DOOR, END])]);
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
        assert_eq!(queries.len(), 1);
        // The ship was under way, and the hook has to know where it stands.
        assert!(norm(sub(queries[0].from, legs[0])) < 1.0, "{:?} and {:?}", queries[0].from, legs[0]);
        assert_eq!(queries[0].to, END);
        let around = queries[0].surroundings.as_ref().unwrap();
        assert_eq!((around.objects.len(), around.samples.len()), (3, 1));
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
    }

    #[tokio::test(start_paused = true)]
    async fn a_route_fails_when_the_hook_finds_no_way() {
        let (opts, _queries) = hook_that_says(vec![DetourReply::Shut {
            reason: Some("exit shaft sealed".into()),
        }]);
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
        for (inside, asked) in [(false, 0), (true, 1)] {
            let (opts, queries) = hook_that_says(vec![DetourReply::Clear]);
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
}
