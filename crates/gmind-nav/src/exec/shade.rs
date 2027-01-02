//! Where the ship finds shade, and the way there.

use crate::exec::ExecContext;
use crate::exec::gate::check_stop_only;
use crate::exec::nav::{NoWay, TRAVEL_MAX_M, fly_into_shade, fly_point, leg_toward};
use crate::exec::pace::{FIRST_OBJECT, Patience, SOON, up_to};
use crate::resolve::{SHADE_GAP_M, compute_anti_sun_shade_point};
use crate::runner::RunOptions;
use crate::safety::{
    CRAFT_PARKED_SPEED_MPS, CRAFT_VERIFIED_SHADE_K, SHADE_STANDOFF_M, SafetySnapshot,
    build_live_world_state, see_company,
};
use anyhow::Result;
use ghost_world::safety_filter::{LiveOccluder, SafetyCalibration, WorldState, eligible_occluders};
use ghost_world::shapes::{Vec3, norm, sub};
use gmind_client::GhostClient;
use serde_json::{Value, json};

const DOING: &str = "seeking shade";
/// After so many flights the ship gives up.
const MAX_FLIGHTS: usize = 16;

/// A place in shade.
#[derive(Debug)]
pub struct Shade {
    pub point: Vec3,
    /// The body that it is behind, unless only the atlas knows the place.
    pub behind: Option<String>,
}

/// The shade that `ws` knows of within the reach of a flight: the nearest first, but places in a kill zone last.
fn known_shades(ws: &WorldState) -> Vec<Shade> {
    shades(ws, |point, _| point)
}

/// Where the ship gets into each of them, in the same order.
pub fn ways_into_shade(ws: &WorldState) -> Vec<Vec3> {
    shades(ws, |point, body| ws.way_into_shade(point, body)).into_iter().map(|shade| shade.point).collect()
}

/// Exact verified shade points (live occluder shadows + unshifted Atlas shade points), nearest first.
pub fn exact_shade_points(ws: &WorldState) -> Vec<Vec3> {
    known_shades(ws).into_iter().map(|shade| shade.point).collect()
}

/// A shade beyond [`TRAVEL_MAX_M`] is reachable only when the ship has an online Leap and can
/// cover the distance at its Leap speed before running out of capacitor charge or overheating to
/// failure under the existing thermal forecast.
fn far_shade_reachable(ws: &WorldState, distance_m: f64) -> bool {
    if distance_m <= TRAVEL_MAX_M {
        return true;
    }
    if !ws.ship_params.has_online_leap || ws.ship_params.leap_speed_mps <= 0.0 {
        return false;
    }
    let travel_s = distance_m / ws.ship_params.leap_speed_mps;
    let drain_mw = ws.ship_params.leap_cap_drain_mw;
    if drain_mw > 0.0 && ws.cap_mj < drain_mw * travel_s {
        return false;
    }
    if ws.heat_immune {
        return true;
    }
    let cal = SafetyCalibration::default();
    let tau_heat_s = if ws.tau_heat_s > 0.0 { ws.tau_heat_s } else { cal.tau_heat_default_s };
    let leap_offset_k = if ws.leap_offset_k > 0.0 { ws.leap_offset_k } else { cal.leap_heat_offset_k };
    let heat = ghost_world::thermal::forecast_heat_loss(
        ws.internal_k,
        ws.external_k,
        ws.overheat_at_k,
        ws.heat_grace,
        ws.heat_triggered,
        ws.salve_immune_s,
        ws.shell_points,
        ws.shell_points_cap,
        tau_heat_s,
        leap_offset_k,
        0.0,
        0.0,
        false,
        &cal,
    );
    heat.is_none_or(|loss| travel_s < loss.death_s)
}

fn shades(ws: &WorldState, place: impl Fn(Vec3, Option<&LiveOccluder>) -> Vec3) -> Vec<Shade> {
    let bodies = eligible_occluders(ws, &SafetyCalibration::default()).into_iter();
    let bodies = bodies.map(|(body, point, in_zone, _)| {
        (in_zone, Shade { point: place(point, Some(body)), behind: Some(body.ball_id.clone()) })
    });
    // (the atlas gives none that is in one)
    let remembered = ws.atlas_shades.iter().map(|&point| (false, Shade { point: place(point, None), behind: None }));
    let way_m = |shade: &Shade| norm(sub(shade.point, ws.rests()));
    let mut shades: Vec<(bool, Shade)> = bodies.chain(remembered).collect();
    shades.retain(|(_, shade)| far_shade_reachable(ws, way_m(shade)) && !ws.gives_no_shade(shade.point));
    shades.sort_by(|(zone_a, a), (zone_b, b)| zone_a.cmp(zone_b).then(way_m(a).total_cmp(&way_m(b))));
    shades.into_iter().map(|(_, shade)| shade).collect()
}

/// The nearest shade within `radius_m` where the players around the ship leave it safe enough to stay.
pub async fn find_shade(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    radius_m: Option<f64>,
    options: &RunOptions,
) -> Option<Shade> {
    let (here, system) = (snap.position?, snap.solar_system_id);
    let mut ws = Box::pin(build_live_world_state(client, snap, &options.overlay.avoid_zones)).await;
    options.add_known_shade(system, &mut ws);
    let company = Box::pin(see_company(client, snap, &options.limits)).await;
    known_shades(&ws).into_iter().find(|shade| {
        radius_m.is_none_or(|radius_m| norm(sub(shade.point, here)) <= radius_m)
            && options.check_destination(system, shade.point).is_ok()
            && company.as_ref().is_none_or(|company| !company.danger_at(shade.point).must_leave())
    })
}

/// What [`seek_shade`] would do from where the ship is.
pub async fn preview(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    radius_m: Option<f64>,
    options: &RunOptions,
) -> Value {
    if snap.external_k < CRAFT_VERIFIED_SHADE_K {
        return json!({"action": "already_shaded", "external_k": snap.external_k});
    }
    let shade = find_shade(client, snap, radius_m, options).await;
    let way_m = shade.as_ref().zip(snap.position).map(|(shade, here)| norm(sub(shade.point, here)).round());
    let (point, behind) = shade.map(|shade| (shade.point, shade.behind)).unzip();
    json!({"action": "fly_to_shade", "shade_point": point, "behind": behind.flatten(), "flight_distance_m": way_m})
}

/// Whether the ship is already at rest in verified shade (with a known positive external
/// temperature below `CRAFT_VERIFIED_SHADE_K`), so a `shade` step needs no flight.
pub fn is_at_rest_in_shade(snap: &SafetySnapshot) -> bool {
    snap.in_space
        && snap.speed < CRAFT_PARKED_SPEED_MPS
        && snap.external_k > 0.0
        && snap.external_k < CRAFT_VERIFIED_SHADE_K
}

/// Brings the ship into the shade that [`find_shade`] finds, `clearance_m` behind a body. When it finds no way there, or
/// stands in the sun there after all, it goes on to the next.
pub async fn seek_shade(
    client: &mut impl GhostClient,
    radius_m: Option<f64>,
    clearance_m: Option<f64>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let (options, sunlit_k) = (ctx.options, ctx.limits.sunlit_k);
    let clearance_m = clearance_m.unwrap_or(SHADE_STANDOFF_M);
    let rests = |snap: &SafetySnapshot, flights: usize| {
        json!({"external_k": snap.external_k, "shaded": snap.is_shaded(sunlit_k), "flights": flights})
    };
    let mut why = "the ship knows of none that it can go to".to_owned();
    let mut saw_hot_sun = false;
    for flights in 0..MAX_FLIGHTS {
        let snap = if flights == 0 {
            check_stop_only(client, options, DOING).await?;
            let snap = ctx.read(client).await?;
            if is_at_rest_in_shade(&snap) {
                return Ok(rests(&snap, 0));
            }
            ctx.finish_look(client, &snap, DOING).await?;
            snap
        } else {
            ctx.look(client, DOING).await?
        };
        saw_hot_sun |= !snap.is_shaded(sunlit_k);
        let accept_k = if saw_hot_sun { sunlit_k } else { CRAFT_VERIFIED_SHADE_K };
        let mut shade = None;
        if snap.external_k >= accept_k {
            shade = find_shade(client, &snap, radius_m, options).await;
            if shade.is_none() && flights == 0 {
                // Just after a landing the bodies around the ship are not listed yet.
                ctx.watch(client, &["object_added"], up_to(FIRST_OBJECT, options.poll_interval), DOING).await?;
                shade = find_shade(client, &snap, radius_m, options).await;
            }
            // Sunlight too weak to heat the ship does it no harm.
            if shade.is_none() && !snap.is_in_mild_sun(sunlit_k) {
                break;
            }
        }
        let Some(Shade { point, behind }) = shade else { return Ok(rests(&snap, flights)) };
        // Already sitting at the nearest shade point in cooling shade (< sunlit_k, e.g. binary-star
        // shade behind a rock after Escape): stay put instead of leaving and blacklisting it.
        if snap.is_shaded(sunlit_k)
            && snap.position.is_some_and(|here| norm(sub(point, here)) <= SHADE_GAP_M + 150.0)
        {
            return Ok(rests(&snap, flights));
        }
        let flown = if let Some(body) = behind {
            let place = compute_anti_sun_shade_point(client, &body, clearance_m).await?;
            fly_into_shade(client, place, clearance_m, SHADE_GAP_M, ctx).await
        } else {
            let mut here = snap.position.unwrap_or_default();
            loop {
                let (leg, is_final) = leg_toward(here, point);
                let out = fly_point(client, leg, SHADE_GAP_M, ctx).await;
                if is_final {
                    break out;
                }
                let detail = match out {
                    Ok(detail) => detail,
                    Err(err) => break Err(err),
                };
                if detail["stopped_short"].as_bool() == Some(true) {
                    break Ok(detail);
                }
                let next = ctx.read(client).await?.position.unwrap_or(leg);
                if norm(sub(point, next)) >= norm(sub(point, here)) {
                    break Ok(detail);
                }
                here = next;
            }
        };
        why = match flown {
            Ok(ref detail) => {
                if detail["external_k"].as_f64().is_some_and(|k| k >= sunlit_k) {
                    saw_hot_sun = true;
                }
                let settle_k = if saw_hot_sun { sunlit_k } else { CRAFT_VERIFIED_SHADE_K };
                let snap = settle(client, settle_k, ctx).await?;
                if snap.external_k < settle_k {
                    return Ok(rests(&snap, flights + 1));
                }
                format!("it was {:.0} K where it should be", snap.external_k)
            }
            Err(err) if err.is::<NoWay>() => format!("{err:#}"),
            Err(err) => return Err(err),
        };
        options.no_shade.add(client, options.active_goal_id.as_deref(), &snap, point, &why);
    }
    Err(NoWay(format!("found no shade: {why}")).into())
}

/// Waits after a flight until the ship is in shade (`external_k < accept_k`) or at rest. The game
/// calls a flight over while the ship still does up to 27 m/s.
async fn settle(
    client: &mut impl GhostClient,
    accept_k: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<SafetySnapshot> {
    let options = ctx.options;
    let mut patience = Patience::new(options.max_flight_polls, options.poll_interval);
    loop {
        let snap = ctx.look(client, DOING).await?;
        let is_there = snap.external_k < accept_k || snap.speed < 1.0;
        if is_there || !patience.wait(client, &["came_to_rest"], SOON.min(options.poll_interval)).await {
            return Ok(snap);
        }
    }
}

