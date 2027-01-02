//! Finding and flying the way out of an enclosing structure such as a Creche.

use crate::exec::ExecContext;
use crate::exec::cast::CAST_FROM_M;
use crate::exec::dock::{docked, undock};
use crate::exec::nav::{NoWay, ensure_arrived, travel_point_multihop};
use crate::exec::pace::Patience;
use crate::exec::route::{
    Flight, MISSED_M, derive_exit_point, estimate_sunlit_external_k,
    evaluate_sublight_heat_exposure_with_model, fly_by, fly_near, fly_on, fly_planned, place_of,
    surroundings_enclosing,
};
use crate::overlay::{CrechePlan, HullBox};
use crate::resolve::parse_vec3;
use crate::runner::POINT_GAP_M as DEFAULT_POINT_GAP_M;
use crate::safety::{count_salves_quick, read_ship_thermal_model};
use anyhow::{Context, Result, bail};
use ghost_world::safety_filter::point_to_segment_distance;
use ghost_world::shapes::{
    Hull, Vec3, add, cross, dot, norm, normalize, parse_collision_shapes_world, scale, sub,
};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::time::Duration;

pub const POINT_GAP_M: f64 = DEFAULT_POINT_GAP_M;
const LEAP: &str = "Leap";
/// The distances between the boxes of a hull are the same in every copy, but the game rounds their places
/// to whole metres.
const SAME_HULL_M: f64 = 5.0;
/// No event tells of a module, of cargo or of a marker.
const LOOK: Duration = Duration::from_secs(1);

/// The ways through the creches that ships have flown. One in the overlay goes before it.
pub fn known_way(creche: &str) -> Option<CrechePlan> {
    let (hull, way_in, way_out): (_, &[Vec3], &[Vec3]) = match creche {
        "Creche 01" => (
            [
                (58, [732.636, 469.672, 1_136.161]),
                (120, [-513.364, -1_319.328, 198.161]),
                (356, [-62.364, 370.672, -1_302.839]),
            ],
            // Out of the pocket where a new ship stands, and along the corridor to the bay with the Assemblies.
            &[[-497.0, -534.0, 89.0], [-1_503.0, -252.0, 144.0], [-2_553.0, -20.0, 234.0], [-5_547.0, -46.0, 319.0]],
            // Down from the bay, through the exit shaft, and straight out into the open.
            &[
                [-5_300.0, 80.0, 248.0],
                [-6_020.0, -2_257.0, 241.0],
                [-6_380.0, -2_330.0, 438.0],
                [-7_540.0, -2_271.0, 637.0],
                [-8_950.0, -2_300.0, 990.0],
                [-18_285.0, -2_161.0, 3_072.0],
            ],
        ),
        _ => return None,
    };
    let hull = hull.map(|(number, centre)| HullBox { number, centre });
    Some(CrechePlan { hull, way_in: way_in.to_vec(), way_out: way_out.to_vec() })
}

/// Tells how far the step has come: the log in full, because the loop keeps no result of a step that fails, and whoever
/// watches in a `line`.
pub fn note_step(ctx: &ExecContext<'_>, step: &str, stage: &str, detail: Value, line: &str) {
    ctx.options.log_decision(step, json!({"stage": stage, "detail": detail}));
    ctx.options.say(line);
}

fn note(ctx: &ExecContext<'_>, stage: &str, detail: Value, line: &str) {
    note_step(ctx, "creche_exit", stage, detail, line);
}

fn ball_id(object: &Value) -> Option<String> {
    object["ball_id"].as_str().map(str::to_owned)
}

/// Executes `Step::Flight(FlightTo::Outside { .. })`: powers on / undocks if needed, finds or derives an
/// exit point outside the enclosing structure, and flies out under sublight without outfitting.
pub async fn execute_route_outside(
    client: &mut impl GhostClient,
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    note(
        ctx,
        "route_outside",
        json!({"gap_m": gap_m}),
        "Routing outside the enclosing structure.",
    );
    client.call("set_ship_power", json!({"on": true})).await?;
    if docked(client).await {
        note(ctx, "undock", Value::Null, "Undocking from the berth.");
        undock(client, ctx.options).await?;
    }
    let ways = find_ways(client, ctx).await?;
    if !ways.is_inside() {
        note(
            ctx,
            "out",
            json!({"already_outside": true}),
            "No enclosing structure stands around the ship.",
        );
        return Ok(json!({"already_outside": true}));
    }
    let known = match &ways.unknown {
        Some(why) if ways.derived_out.is_some() => {
            format!("Derived an exit point outside the structure from its collision hull, because {why}.")
        }
        Some(why) => format!("The ship goes by what the tutorial marks, because {why}."),
        None => "The way out of this structure is known.".into(),
    };
    note(
        ctx,
        "start",
        json!({
            "way_out": ways.out,
            "unknown": ways.unknown,
            "derived_exit": ways.derived_out,
        }),
        &known,
    );
    let has_leap = online_leap(client).await;
    leave(client, &ways, gap_m, has_leap, ctx).await?;
    let exit_point = ways.out.last().copied();
    note(
        ctx,
        "out",
        json!({"exit_point": exit_point, "sublight_exit": !has_leap}),
        "The ship is out of the structure.",
    );
    Ok(json!({
        "exit_point": exit_point,
        "derived": ways.derived_out.is_some(),
        "sublight_exit": !has_leap,
    }))
}

async fn online_leap(client: &mut impl GhostClient) -> bool {
    client
        .call("list_modules", json!({}))
        .await
        .ok()
        .and_then(|v| v["modules"].as_array().cloned())
        .is_some_and(|mods| mods.iter().any(|m| m["type_name"] == LEAP && m["online"] == true))
}

/// If the ship is inside an enclosing structure, flies out on engines round the walls (judging heat with
/// the ship's current external temperature instead of assuming sun for the whole way), and ends in the
/// nearest known shade beside the exit when the map has one. Returns `true` when it left a structure,
/// `false` when no enclosing structure surrounds the ship.
pub async fn leave_structure_for_cast(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
) -> Result<bool> {
    let listed = client.call("list_collision_objects", json!({})).await.unwrap_or_default();
    let has_enclosing = listed["objects"].as_array().is_some_and(|objs| {
        objs.iter()
            .any(|o| crate::exec::route::has_inside(o) && !o["gap"].as_f64().is_some_and(|g| g > 0.0))
    });
    if !has_enclosing {
        return Ok(false);
    }
    let ways = find_ways(client, ctx).await?;
    if !ways.is_inside() {
        return Ok(false);
    }
    let known = match &ways.unknown {
        Some(why) if ways.derived_out.is_some() => {
            format!("Leaving structure via hull-derived exit before casting, because {why}.")
        }
        Some(why) => format!("Leaving structure before casting, because {why}."),
        None => "Leaving enclosing structure before casting.".into(),
    };
    note_step(
        ctx,
        "structure_exit",
        "start",
        json!({
            "way_out": ways.out,
            "unknown": ways.unknown,
            "derived_exit": ways.derived_out,
        }),
        &known,
    );
    let has_leap = ctx.options.along.is_empty() && online_leap(client).await;
    leave_inner(client, &ways, POINT_GAP_M, has_leap, true, ctx).await?;
    let exit_point = ways.out.last().copied();
    let mut waited_shade = None;
    if let Some((here, shade_pt)) = nearest_exit_shade(client, &ways, ctx).await {
        note_step(
            ctx,
            "structure_exit",
            "shade",
            json!({"shade_point": shade_pt}),
            "Moving into the nearest known shade beside the exit.",
        );
        if norm(sub(shade_pt, here)) > POINT_GAP_M {
            fly_by(client, shade_pt, POINT_GAP_M, ctx).await?;
        }
        waited_shade = Some(shade_pt);
    }
    note_step(
        ctx,
        "structure_exit",
        "out",
        json!({
            "exit_point": exit_point,
            "shade_point": waited_shade,
            "sublight_exit": !has_leap,
        }),
        "The ship is out of the structure and ready to cast.",
    );
    Ok(true)
}

fn point_in_hulls(pt: Vec3, hulls: &[Hull]) -> bool {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    let mut expand = |p: Vec3| {
        for i in 0..3 {
            min[i] = min[i].min(p[i]);
            max[i] = max[i].max(p[i]);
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
    min[0].is_finite()
        && max[0].is_finite()
        && (0..3).all(|i| pt[i] >= min[i] && pt[i] <= max[i])
}

/// Returns `(current_pos, shade_point)` for the nearest known shade in the atlas beside the exit
/// (outside the enclosing structure's hull, within `CAST_FROM_M`, permitted by `options`, and
/// reachable on sublight engines within the ship's thermal budget).
async fn nearest_exit_shade(
    client: &mut impl GhostClient,
    ways: &Ways,
    ctx: &mut ExecContext<'_>,
) -> Option<(Vec3, Vec3)> {
    let options = ctx.options;
    let atlas = options.atlas.as_ref()?;
    let snap = ctx.read(client).await.ok()?;
    let sys_id = snap.solar_system_id;
    let here = snap.position?;
    let ref_pos = ways.out.last().copied().unwrap_or(here);
    let sys = atlas.system(sys_id)?;
    let mut candidates: Vec<(f64, Vec3)> = sys
        .shades
        .iter()
        .map(|s| s.point)
        .filter(|&pt| {
            !point_in_hulls(pt, &ways.enclosing_hulls)
                && norm(sub(pt, ref_pos)) <= CAST_FROM_M
                && options.check_destination(sys_id, pt).is_ok()
        })
        .map(|pt| (norm(sub(pt, ref_pos)), pt))
        .collect();
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    if candidates.is_empty() {
        return None;
    }
    let cruise_mps = snap.max_speed.unwrap_or(50.0).max(snap.speed).max(25.0);
    let salves = count_salves_quick(client).await;
    for (_, pt) in candidates {
        let dist_m = norm(sub(pt, here));
        if dist_m <= POINT_GAP_M {
            return Some((here, pt));
        }
        let sunlit_k = estimate_sunlit_external_k(&snap, pt, options).unwrap_or(snap.external_k);
        let thermal = read_ship_thermal_model(client, &snap, sunlit_k).await;
        if evaluate_sublight_heat_exposure_with_model(
            dist_m,
            snap.internal_k,
            &thermal,
            snap.overheat_at_k,
            snap.heat_grace,
            snap.heat_triggered,
            snap.heat_immune,
            cruise_mps,
            salves,
        )
        .is_none()
        {
            return Some((here, pt));
        }
    }
    None
}

/// The points of a [`CrechePlan`] in the creche around the ship.
#[derive(Default)]
pub struct Ways {
    pub into: Vec<Vec3>,
    pub out: Vec<Vec3>,
    /// Why a structure stands around the ship and there are no points.
    pub unknown: Option<String>,
    /// Fallback exit point derived from the enclosing hull's bounding geometry.
    pub derived_out: Option<Vec3>,
    /// Parsed world-space hulls of the enclosing structure.
    pub enclosing_hulls: Vec<Hull>,
}

impl Ways {
    pub fn is_inside(&self) -> bool {
        !self.out.is_empty() || self.unknown.is_some()
    }
}

pub async fn find_ways(client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<Ways> {
    let Some((ship, around)) = surroundings_enclosing(client, ctx).await? else {
        return Ok(Ways::default());
    };
    let here = parse_vec3(&ship["position"]).context("ship position unavailable")?;
    let mut names = Vec::new();
    let mut enclosing_hulls = Vec::new();
    for sample in &around.samples {
        let Some(hull) = sample["objects"].get(0) else {
            continue;
        };
        // Ignore nearby large objects (e.g. Salvageable Wreckage in open space) whose bounding
        // sphere does not enclose the ship (`gap > 0`).
        let hull_id = ball_id(hull);
        let outside = hull_id.as_deref().is_some_and(|id| {
            around.objects.iter().any(|o| {
                ball_id(o).as_deref() == Some(id) && o["gap"].as_f64().is_some_and(|g| g > 0.0)
            })
        });
        if outside {
            continue;
        }
        let name = hull["type_name"].as_str().unwrap_or_default();
        // Enclosing Dungeon Decor is sampled for external detour hooks; keep its giant bounding
        // box out of creche plan matching and derived exit bounds.
        if name == "Dungeon Decor" {
            continue;
        }
        if let Ok(parsed) = parse_collision_shapes_world(sample, here) {
            enclosing_hulls.extend(parsed);
        }
        names.push(name);
        let Some(plan) = ctx.options.overlay.creches.get(name).cloned().or_else(|| known_way(name)) else { continue };
        let centre = |number: usize| parse_vec3(&hull["boxes"][number][0]).map(|c| add(here, c));
        return match place(&plan, centre) {
            Some(mut ways) => {
                ways.enclosing_hulls = enclosing_hulls;
                Ok(ways)
            }
            None => {
                let derived = derive_exit_point(&enclosing_hulls, here);
                let mut ways = unknown_ways(
                    client,
                    format!("the hull of {name} is not the one that the known way is for"),
                    derived,
                )
                .await?;
                ways.enclosing_hulls = enclosing_hulls;
                Ok(ways)
            }
        };
    }
    if names.is_empty() {
        return Ok(Ways::default());
    }
    let derived = derive_exit_point(&enclosing_hulls, here);
    let why = format!("no way through {} is known", names.join(", "));
    let mut ways = unknown_ways(client, why, derived).await?;
    ways.enclosing_hulls = enclosing_hulls;
    Ok(ways)
}

/// Without a plan the tutorial's first marker is the best guess at where an Assembly might be in sight,
/// and `derived_out` (when the enclosing hull has collision geometry) gives a concrete point outside.
async fn unknown_ways(
    client: &mut impl GhostClient,
    why: String,
    derived_out: Option<Vec3>,
) -> Result<Ways> {
    let listed = client.call("list_markers", json!({})).await?;
    let marker = listed["markers"].as_array().into_iter().flatten().find_map(ball_id);
    let into = match marker {
        Some(id) => place_of(client, &id).await?.into_iter().collect(),
        None => Vec::new(),
    };
    Ok(Ways {
        into,
        out: derived_out.into_iter().collect(),
        unknown: Some(why),
        derived_out,
        enclosing_hulls: Vec::new(),
    })
}

/// Carries the points of a plan over to a hull whose boxes lie at `centre`. `None` when the boxes of the
/// plan lie another way in it.
fn place(plan: &CrechePlan, centre: impl Fn(usize) -> Option<Vec3>) -> Option<Ways> {
    let [a, b, c] = &plan.hull;
    let planned = [a.centre, b.centre, c.centre];
    let found = [centre(a.number)?, centre(b.number)?, centre(c.number)?];
    for (i, k) in [(0, 1), (0, 2), (1, 2)] {
        let apart = |at: [Vec3; 3]| norm(sub(at[i], at[k]));
        if (apart(planned) - apart(found)).abs() > SAME_HULL_M {
            return None;
        }
    }
    let axes = |[a, b, c]: [Vec3; 3]| {
        let along = normalize(sub(b, a))?;
        let up = normalize(cross(along, sub(c, a)))?;
        Some([along, cross(up, along), up])
    };
    let (from, to) = (axes(planned)?, axes(found)?);
    let carry = |points: &[Vec3]| {
        let carried = points.iter().map(|&point| {
            let off = sub(point, planned[0]);
            (0..3).fold(found[0], |at, i| add(at, scale(to[i], dot(off, from[i]))))
        });
        carried.collect()
    };
    Some(Ways {
        into: carry(&plan.way_in),
        out: carry(&plan.way_out),
        unknown: None,
        derived_out: None,
        enclosing_hulls: Vec::new(),
    })
}

/// The numbers of the points in the order of their distances from a place.
pub fn nearest_first(points: &[Vec3], place: Vec3) -> Vec<usize> {
    let away_m = |&point: &usize| norm(sub(points[point], place));
    let mut order: Vec<usize> = (0..points.len()).collect();
    order.sort_by(|a, b| away_m(a).total_cmp(&away_m(b)));
    order
}

/// A way that the ship goes by, point after point.
pub struct Way<'a> {
    points: &'a [Vec3],
    /// Ships have flown straight from each point to the next. The game does not find its way between walls.
    is_flown: bool,
    gap_m: f64,
    pub next: Option<usize>,
    /// Whether a single direct detour-hook plan to the final point has already been attempted.
    direct_end_tried: bool,
}

impl<'a> Way<'a> {
    pub fn new(points: &'a [Vec3], ways: &Ways) -> Self {
        Self::with_gap(points, ways, POINT_GAP_M)
    }

    fn with_gap(points: &'a [Vec3], ways: &Ways, gap_m: f64) -> Self {
        Self {
            points,
            is_flown: ways.unknown.is_none(),
            gap_m,
            next: None,
            direct_end_tried: false,
        }
    }

    /// Checkpoint-by-checkpoint traversal when the caller already tried planning directly to the end.
    fn by_points(points: &'a [Vec3], ways: &Ways, gap_m: f64) -> Self {
        Self { direct_end_tried: true, ..Self::with_gap(points, ways, gap_m) }
    }

    /// Flies to the next point, and returns false when there is none. When a detour hook is
    /// configured and more than one point remains, plans once directly to the end of the way so
    /// the ship flies through in one continuous planned flight without stopping at intermediate
    /// checkpoints, falling back to the known points only if the planner finds no way. Without a
    /// detour hook, a ship that starts in the middle goes to the end of the leg that it is on, or
    /// tries one known point after another, the nearest first.
    pub async fn go_on(&mut self, client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<bool> {
        let mut tries = match self.next {
            Some(next) => (next..self.points.len()).take(1).collect(),
            None => self.starts(client).await?,
        };
        let Some(mut first) = tries.first().copied() else {
            return Ok(false);
        };
        let end_idx = self.points.len() - 1;
        if ctx.options.detour_hook.is_some() && !self.direct_end_tried && first < end_idx {
            self.direct_end_tried = true;
            match fly_planned(client, self.points[end_idx], self.gap_m, ctx).await? {
                Flight::Flown(_) => {
                    self.next = Some(self.points.len());
                    return Ok(true);
                }
                Flight::NoWay(why) => {
                    // Recompute candidate checkpoints from the ship's current position:
                    // NoWay can occur after the ship has already flown partway along the way.
                    tries = self.starts(client).await?;
                    let Some(&next_first) = tries.first() else {
                        return Ok(false);
                    };
                    first = next_first;
                    ctx.options.log_decision(
                        "way_plan_fallback",
                        json!({
                            "reason": why,
                            "end_index": end_idx,
                            "fallback_index": first,
                        }),
                    );
                }
                Flight::Unplanned => {
                    // Unplanned can also arrive after the ship has already moved partway along the
                    // way (e.g. a missed leg followed by UnknownSite, Clear, LeapVia, or no walls).
                    tries = self.starts(client).await?;
                    let Some(&next_first) = tries.first() else {
                        return Ok(false);
                    };
                    first = next_first;
                }
            }
        }
        let mut reached = None;
        if ctx.options.detour_hook.is_none() {
            for point in tries.into_iter().filter(|_| self.is_flown) {
                if fly_on(client, self.points[point], ctx).await? {
                    reached = Some(point);
                    break;
                }
            }
        }
        if reached.is_none() {
            fly_by(client, self.points[first], self.gap_m, ctx).await?;
        }
        self.next = Some(reached.unwrap_or(first) + 1);
        Ok(true)
    }

    async fn starts(&self, client: &mut impl GhostClient) -> Result<Vec<usize>> {
        let ship = client.call("get_ship_state", json!({})).await?;
        let here = parse_vec3(&ship["position"]).context("ship position unavailable")?;
        let is_on = |leg: &[Vec3]| point_to_segment_distance(here, leg[0], leg[1]) <= MISSED_M;
        let on_leg = self.points.windows(2).rposition(is_on);
        Ok(on_leg.map_or_else(|| nearest_first(self.points, here), |leg| vec![leg + 1]))
    }
}

/// Flies out by the hook's single-shot plan to the final exit point when a detour hook is set,
/// otherwise by the points of the plan, or by tutorial beacons / geometry-derived exit point.
pub async fn leave(
    client: &mut impl GhostClient,
    ways: &Ways,
    gap_m: f64,
    has_leap: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    leave_inner(client, ways, gap_m, has_leap, false, ctx).await
}

async fn leave_inner(
    client: &mut impl GhostClient,
    ways: &Ways,
    gap_m: f64,
    has_leap: bool,
    judge_with_current_temp: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    note(
        ctx,
        "leave",
        json!({
            "waypoints": ways.out.len(),
            "derived_exit": ways.derived_out,
            "sublight_exit": !has_leap,
        }),
        "Flying out.",
    );
    // Before leaving the Creche shade, judge the final sunlit stretch past the exit mouth.
    // With a Leap online, clear the interior to the mouth sublight and Leap across the hot leg;
    // without a Leap (and without enough salves), refuse before leaving shade with an actionable
    // explanation of max safe sunlit distance, salves needed, or fitting a Leap.
    if ways.unknown.is_none()
        && ways.out.len() >= 2
        && !ctx.options.escape_overridden()
        && !ctx.options.is_fleeing
    {
        let mouth = ways.out[ways.out.len() - 2];
        let final_exit = ways.out[ways.out.len() - 1];
        let exit_leg_m = norm(sub(final_exit, mouth));
        if let Ok(snap) = ctx.read(client).await
            && let Some(sunlit_k_env) = if judge_with_current_temp {
                (snap.external_k.is_finite() && snap.external_k > 0.0).then_some(snap.external_k)
            } else {
                estimate_sunlit_external_k(&snap, final_exit, ctx.options)
            }
        {
            let cruise_mps = snap.max_speed.unwrap_or(50.0).max(snap.speed).max(25.0);
            let salves = count_salves_quick(client).await;
            let start_k = if snap.is_shaded(ctx.limits.sunlit_k) {
                snap.internal_k
            } else {
                snap.internal_k.max(2.7)
            };
            let thermal = read_ship_thermal_model(client, &snap, sunlit_k_env).await;
            if let Some(refusal) = evaluate_sublight_heat_exposure_with_model(
                exit_leg_m,
                start_k,
                &thermal,
                snap.overheat_at_k,
                snap.heat_grace,
                snap.heat_triggered,
                snap.heat_immune,
                cruise_mps,
                salves,
            ) {
                if has_leap {
                    let interior = &ways.out[..ways.out.len() - 1];
                    note(
                        ctx,
                        "leave_leap_exit",
                        json!({
                            "interior_waypoints": interior.len(),
                            "exit_leg_m": exit_leg_m.round(),
                            "sunlit_k": sunlit_k_env.round(),
                        }),
                        "Clearing Creche exit mouth sublight, then Leaping across overheating sunlight.",
                    );
                    // One planned route to the mouth, because a fixed point on the way can lie too near to a wall
                    // for a wide ship.
                    let planned = match ctx.options.detour_hook {
                        Some(_) => fly_planned(client, mouth, gap_m, ctx).await?,
                        None => Flight::Unplanned,
                    };
                    let why = match planned {
                        Flight::Flown(_) => None,
                        Flight::Unplanned => Some("no plan".to_owned()),
                        Flight::NoWay(why) => Some(why),
                    };
                    if let Some(why) = why {
                        note(
                            ctx,
                            "leave_plan",
                            json!({"outcome": "no_way", "reason": &why}),
                            &format!("No planned route to the exit mouth ({why}); flying by the known points."),
                        );
                        let mut way = Way::by_points(interior, ways, gap_m);
                        while way.go_on(client, ctx).await? {}
                    }
                    travel_point_multihop(client, final_exit, gap_m, ctx).await?;
                    return Ok(());
                }
                return Err(NoWay(refusal.format_error("creche exit sunlit leg")).into());
            }
        }
    }
    let mut derived_no_way: Option<String> = None;
    if ctx.options.detour_hook.is_some()
        && let Some(&final_exit) = ways.out.last()
    {
        match fly_planned(client, final_exit, gap_m, ctx).await? {
            Flight::Flown(flown) => {
                note(
                    ctx,
                    "leave_plan",
                    json!({"outcome": "flown", "plan": flown}),
                    "Flew out by the detour hook plan.",
                );
                return Ok(());
            }
            Flight::NoWay(why) => {
                note(
                    ctx,
                    "leave_plan",
                    json!({"outcome": "no_way", "reason": &why}),
                    &format!("Detour hook did not complete the exit ({why}); falling back."),
                );
                if ways.derived_out == Some(final_exit) {
                    derived_no_way = Some(why);
                }
            }
            Flight::Unplanned => {
                // The detour hook confirmed a clear path to `final_exit`. If the ship is already
                // at or past `final_exit` along the exit axis (for example after a shade escape
                // carried it outside the structure walls), finish immediately instead of flying
                // backwards toward `way_out`.
                if let Ok(ship) = client.call("get_ship_state", json!({})).await
                    && let Some(here) = parse_vec3(&ship["position"])
                {
                    let past_exit = ways.out.len() >= 2 && {
                        let prev = ways.out[ways.out.len() - 2];
                        let exit_dir = sub(final_exit, prev);
                        dot(sub(here, final_exit), exit_dir) >= 0.0
                    };
                    if past_exit || norm(sub(here, final_exit)) <= gap_m {
                        note(
                            ctx,
                            "leave_plan",
                            json!({"outcome": "already_past_exit"}),
                            "Ship is already clear past the exit point.",
                        );
                        return Ok(());
                    }
                }
                note(
                    ctx,
                    "leave_plan",
                    json!({"outcome": "unplanned"}),
                    "Detour hook reported clear/unplanned; flying directly to exit point.",
                );
                fly_by(client, final_exit, gap_m, ctx).await?;
                return Ok(());
            }
        }
    }
    if ways.unknown.is_none() {
        let mut way = Way::by_points(&ways.out, ways, gap_m);
        while way.go_on(client, ctx).await? {}
        return Ok(());
    }
    let why = ways.unknown.as_deref().unwrap_or_default();
    let poll = ctx.options.poll_interval;
    let mut patience = Patience::new(0, poll);
    let mut reached = Vec::new();
    loop {
        let beacons = marked(client, "Invisible Locator Beacon").await?;
        if let Some(next) = beacons.iter().find(|id| !reached.contains(*id)) {
            fly_near(client, next, gap_m, ctx).await?;
            ensure_arrived(client).await?;
            reached.push(next.clone());
            // Its marker goes out some seconds after the ship has come to it, and then the next one shows.
            patience = Patience::new(5, poll);
        } else if !patience.wait(client, &[], LOOK.min(poll)).await {
            break;
        } else {
            ctx.look(client, "looking for the next marker").await?;
        }
    }
    if !reached.is_empty() {
        return Ok(());
    }
    if let Some(no_way) = derived_no_way {
        bail!("{no_way}");
    }
    if let Some(exit_pt) = ways.derived_out {
        fly_by(client, exit_pt, gap_m, ctx).await?;
        return Ok(());
    }
    bail!("no way out is known: {why}, and no beacon is marked. Fly out by hand");
}

/// Ids of the objects of a type that the tutorial marks and the ship sees.
pub async fn marked(client: &mut impl GhostClient, type_name: &str) -> Result<Vec<String>> {
    let listed = client.call("list_markers", json!({})).await?;
    let markers = listed["markers"].as_array().into_iter().flatten();
    Ok(markers.filter(|marker| marker["type_name"] == type_name).filter_map(ball_id).collect())
}
