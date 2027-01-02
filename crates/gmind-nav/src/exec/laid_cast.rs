//! Casts from Torches laid round the ship. They reach from star to star without fuel, but come down far off
//! their aim.
//!
//! Three live casts over 46 light years: three Torches lay at a 49 m surface gap (~78 m from the centre of a
//! 28 m ship, forming an ~82 m field), the cast was over 23 s after the lay, and the ship was in the other
//! system after 38 s. A hull 44 m beside it (far edge ~88 m from the centre), which reached out of the ring,
//! stayed behind, and so did a ship 6.5 km away. Merged to the ship, the same hull came along.

use crate::daemon::LIGHT_SECOND_M;
use crate::exec::ExecContext;
use crate::exec::cast::{
    CAST_FROM_M, emit_cast_completed_decision, ensure_fuel_for_return, fly_instead_of_cast, landing_failure, leave_behind,
    report_cast_fuel_before_leaving, surroundings_listed, watch_cast,
};
use crate::exec::leap::LONGEST_LOOK_M;
use crate::exec::nav::{FLIGHTS_ASIDE, fly_aside};
use crate::exec::pace::{FIRST_OBJECT, Patience, due_in, up_to};
use crate::exec::route::come_to_rest;
use crate::resolve::{count_cargo_qty, object_ball_id, parse_vec3};
use crate::runner::RunOptions;
use crate::safety::{NearbyShipSummary, SafetyLimits, SafetySnapshot, is_flown_by_another, list_ships};
use anyhow::{Context, Result, bail};
use ghost_world::Atlas;
use ghost_world::cast::{
    CastQuote, CastQuoteRefused, CastQuoteVerdict, HOP_MIN_M, LAID_CAST_SURE, LIGHT_YEAR_M,
    evaluate_cast_quote, evaluate_hop_quote, laid_cast_chance, laid_cast_reach_m,
    parse_cast_quote, parse_cast_status,
};
use ghost_world::leap::LeapShipParams;
use ghost_world::shapes::{Vec3, norm, normalize, parse_id_string, scale, sub};
use ghost_world::thermal::{SHADOW_TEMP_K, is_sunlight, star_external_temp_k};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::time::Instant;

const TORCH: &str = "Cast Torch";
/// The game lays up to three. From one Torch, a cast between two stars scatters over the whole way.
const TORCHES: usize = 3;
/// A ship nearer than this might lie in the ring: ten times as far as the Torches lay. A fitted cast took one 38 m away
/// along, and none from 346 m on.
pub const BESIDE_M: f64 = 500.0;
/// Outer reach (m) from the caster's centre of a standard 3-Torch deployed cast field (three 80 m-lobe
/// Torches facing inward around the ship produce an enclosing field reaching ~82 m from the ship's centre;
/// the earlier 49.4 m reading was a surface-to-surface gap from a 28.3 m ship, ~78 m from centre).
/// Any undocked passenger hull extending beyond this straddles the field boundary and is pushed clear instead of carried.
const LAID_RING_REACH_M: f64 = 82.0;
/// Tolerance above own ship mass required to confirm a passenger is counted in a cast quote's `payload_kg`.
const PAYLOAD_SLACK: f64 = 0.02;
/// Charging time (s) allowed for a laid cast status quote to update `payload_kg` before aborting an uncounted carry.
const LAID_WEIGH_WAIT: Duration = Duration::from_secs(4);
/// Error of a cast that would start nearer than [its clearance](SafetyLimits::cast_clearance_m) to somebody whom it does
/// not take along.
pub const TOO_NEAR: &str = "is too near for a cast";
/// Seconds in which a laid cast forms after its charge, before the ship is gone: 7.1 to 7.9 in 17 casts.
pub const FORMS_S: f64 = 7.2;
/// Looks while the Emitters settle, and while the cast is under way.
const LOOKS: usize = 240;
/// Looks for the jump that ends a cast to another system: it began 4 s after the arrival, and the ship was
/// there 11 s later.
const JUMP_LOOKS: usize = 20;
/// Error substring emitted when a laid cast's `charge_need` exceeds the combined capacity of the
/// deployed Cast Torches (fatal without retry and never treated as a ship-capacitor wait).
pub const LAID_CAST_TORCH_REACH_PREFIX: &str = "exceeds deployed Torch capacity";
/// Error of a cast after which a ship that was to come along is missing.
pub const LEFT_BEHIND: &str = "did not come along";
/// How far a system goes on, in sizes: from there on a quote asks for the power of a cast to another star. A ship
/// that comes down beyond the edge of every system is in a place of its own, with a number for a name.
const EDGE_IN_SIZES: f64 = 2.5;
/// Quoted distance (m) below which a system-to-system laid cast is checked against the current
/// system/Caustic radius before laying Torches (~0.1 ly; normal interstellar casts are light-years).
const SHORT_SYSTEM_CAST_CHECK_M: f64 = 1.0e15;
/// Distance (m) beyond which a star's radiative heating is negligible (~333,564 LS / ~0.0106 ly;
/// even a star with a 2e12 m frostline warms a ship to only ~21 K at 1e14 m).
const INTERSTELLAR_STAR_HEAT_BUFFER_M: f64 = 1.0e14;
/// Margin (m) covering `list_known_systems` rounding `distance_ly` to 0.1 ly (2x half-ULP slack)
/// before querying exact distance/direction for stars in the cast-distance shell.
const KNOWN_SYSTEM_DISTANCE_ROUNDING_M: f64 = 0.1 * LIGHT_YEAR_M;
/// Maximum systems returned per `list_known_systems` query (catalog schema cap).
const KNOWN_SYSTEMS_LIMIT: u64 = 25;

/// Where a cast goes.
pub struct Goal {
    pub label: String,
    pub to: Place,
}

pub enum Place {
    /// A point, and how far from its star the system ends that the ship is in.
    Point { at: Vec3, edge_m: f64 },
    /// Another system, with its size when that is known.
    System { id: u64, size_m: Option<f64> },
}

impl Goal {
    fn system_id(&self) -> Option<u64> {
        match self.to {
            Place::Point { .. } => None,
            Place::System { id, .. } => Some(id),
        }
    }
}

/// Casts to another system or to a point from Torches in the hold, and ends when the ship is there. The point
/// may be beyond the edge of the system. Flies aside first when something is in the line of the cast. Refuses
/// before it lays the Torches when `min_chance` is set and the hit chance falls below it, when there is no way
/// back, or when a ship beside this one is not named in `along`, by its name or its pilot's. Without `min_chance`
/// or a spare set of three Torches, it still casts, logs the chance, records it in the step result, and emits an
/// alert when no spare set is aboard. The star map knows the size of the systems the pilot has been to; for the
/// others `size_ls` has to give it. Fails when a ship that is named did not come along.
#[allow(clippy::too_many_arguments)]
pub async fn execute_laid_cast(
    client: &mut impl GhostClient,
    system: Option<&str>,
    point: Option<Vec3>,
    size_ls: Option<f64>,
    along: &[String],
    one_way: bool,
    min_chance: Option<f64>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    if let Some(floor) = min_chance
        && (!floor.is_finite() || floor <= 0.0 || floor > 1.0)
    {
        bail!("laid_cast min_chance must be between 0.0 (exclusive) and 1.0, got {floor}");
    }
    let options = ctx.options;
    let mut from = ctx.look(client, "preparing a laid cast").await?;
    let goal = match (system, point) {
        (Some(system), None) => system_goal(client, system, size_ls, options).await?,
        (None, Some(point)) => {
            options.check_destination(from.solar_system_id, point)?;
            let Some(size_m) = size_here(client).await? else {
                // A place beyond the edge is there only once a ship has come down in it, so no mission can name a
                // point in it. The step has run before, and its cast is over.
                return Ok(json!({"destination": "point", "already_there": true, "legs": 0}));
            };
            let here = from.position.context("ship position unavailable")?;
            let way_m = norm(sub(point, here));
            if way_m < CAST_FROM_M {
                let flight = fly_instead_of_cast(client, point, way_m, ctx.baseline_hull_damage, options);
                return Box::pin(flight).await;
            }
            Goal { label: "point".into(), to: Place::Point { at: point, edge_m: EDGE_IN_SIZES * size_m } }
        }
        _ => bail!("laid_cast requires either system or point"),
    };
    let to_system = goal.system_id();
    if to_system == Some(from.solar_system_id) {
        return Ok(json!({"destination": goal.label, "already_there": true, "legs": 0}));
    }
    // A step that is run again after its client lost the server may find its cast still under way, or over,
    // with the jump to the other system yet to come. The game keeps the record of the last cast, also when the
    // ship has come back since.
    let before = client.call("get_cast_status", json!({})).await?;
    let last = &before["arrival"];
    let looks = match parse_cast_status(&before) {
        Some(cast) if cast.under_way() => LOOKS,
        _ if to_system.is_some_and(|id| last["solar_system_id"] == id) => JUMP_LOOKS,
        _ => 0,
    };
    let (laid_chance, laid_spare_torches) =
        if looks == 0 || !comes_down(client, &goal, &from, last, looks, along, !along.is_empty(), None, ctx).await? {
            if client
                .call("list_abilities", json!({}))
                .await
                .as_ref()
                .is_ok_and(crate::exec::shield::is_up)
            {
                crate::exec::shield::execute_shield(client, false, ctx).await?;
            }
            from = come_to_rest(client, ctx).await?;
            let (laid_from, all_berthed, laid_at, laid_forecast, chance, spare_torches) =
                lay(client, &goal, from, along, one_way, min_chance, ctx).await?;
            from = laid_from;
            let check_payload = !along.is_empty() && !all_berthed;
            if !comes_down(
                client,
                &goal,
                &from,
                last,
                LOOKS,
                along,
                check_payload,
                Some(laid_at),
                ctx,
            )
            .await?
            {
                bail!("laid cast to {} failed: the ship did not get there", goal.label);
            }
            let landed_cool = laid_forecast <= 0.01;
            let (after, cap) = if options.is_flight_shell_managed_by_session() {
                (from.shell_points, from.shell_points_cap)
            } else {
                crate::exec::nav::read_shell_points_quick(client)
                    .await
                    .unwrap_or((from.shell_points, from.shell_points_cap))
            };
            options.record_landed_cast_shell(
                "laid_cast",
                from.shell_points,
                cap,
                laid_forecast,
                after,
                landed_cool,
                from.heat_triggered,
            );
            (Some(chance), Some(spare_torches))
        } else {
            (None, None)
        };
    surroundings_listed(client, options).await;
    let status = client.call("get_cast_status", json!({})).await?;
    let landed = parse_cast_status(&status).context("malformed get_cast_status reply")?;
    let failure = landing_failure(client, &landed).await;
    emit_cast_completed_decision(
        &goal.label,
        from.position,
        Some(from.solar_system_id),
        None,
        to_system,
        landed.arrival_outcome.as_deref().unwrap_or("arrived"),
        options,
    );
    if let Some(reason) = failure {
        bail!("cast landing failed for {}: {reason}", goal.label);
    }
    has_come_along(client, along, &goal.label, options).await?;
    let torches_left = count_cargo_qty(client, TORCH).await?;
    let mut result = json!({"destination": goal.label, "along": along, "torches_left": torches_left, "legs": 1});
    if let Some(chance) = laid_chance {
        result["chance"] = json!(chance);
    }
    if let Some(spare_torches) = laid_spare_torches {
        result["spare_torches"] = json!(spare_torches);
    }
    Ok(result)
}

/// The system that a mission names. Where the star map cannot be read, as it may be beyond a system's edge, the
/// number of the system and the size the mission gives have to do.
async fn system_goal(
    client: &mut impl GhostClient,
    system: &str,
    size_ls: Option<f64>,
    options: &RunOptions,
) -> Result<Goal> {
    let told_m = size_ls.filter(|size| *size > 0.0).map(|size| size * LIGHT_SECOND_M);
    let map = client.call("get_map_info", json!({"system": system})).await;
    if map.is_err()
        && let Some(id) = system
            .parse::<u64>()
            .ok()
            .or_else(|| options.atlas.as_ref().and_then(|at| at.system_id_by_name(system)))
    {
        return Ok(Goal { label: system.to_owned(), to: Place::System { id, size_m: told_m } });
    }
    let map = map?;
    let id = map["system_id"].as_u64().with_context(|| format!("the map has no id for {system}"))?;
    let label = map["title"].as_str().unwrap_or(system).to_owned();
    // The map lists what is in a system once the pilot has been there. Until then it guesses the size.
    let was_visited = map["celestials"].as_array().is_some_and(|listed| !listed.is_empty());
    let size_m = if was_visited {
        Some(system_size_m(&map).with_context(|| format!("the map gives no size for {system}"))?)
    } else {
        told_m
    };
    Ok(Goal { label, to: Place::System { id, size_m } })
}

/// How far a system's outermost Stargate is from its star, which the map shows in light seconds.
fn system_size_m(map: &Value) -> Option<f64> {
    let mut chips = map["header"].as_array()?.iter().filter_map(|chip| chip["text"].as_str());
    let light_seconds = chips.find_map(|text| text.strip_suffix(" LS"))?;
    light_seconds.replace(',', "").parse::<f64>().ok().map(|seconds| seconds * LIGHT_SECOND_M)
}

/// The size of the system the ship is in, or `None` beyond the edge of every system. No Stargate leads anywhere
/// from there, and the star map gives the place no name but a number, no size, or no entry at all.
async fn size_here(client: &mut impl GhostClient) -> Result<Option<f64>> {
    let map = client.call("get_map_info", json!({"system": ""})).await;
    let charted_m = map.as_ref().ok().and_then(|map| {
        let has_name = map["title"].as_str().is_some_and(|name| name.contains(char::is_alphabetic));
        system_size_m(map).filter(|size_m| has_name && *size_m > 0.0)
    });
    if charted_m.is_none() {
        let next_door = by_gates(client, json!({"max_jumps": 1})).await;
        if next_door.unwrap_or_default().is_empty() {
            return Ok(None);
        }
    }
    map?;
    Ok(Some(charted_m.unwrap_or(0.0)))
}

/// Those of the systems the star map lists for `query` that it knows a way to through Stargates.
async fn by_gates(client: &mut impl GhostClient, query: Value) -> Result<Vec<u64>> {
    let known = client.call("list_known_systems", query).await?;
    let systems = known["systems"].as_array().into_iter().flatten();
    let reached = systems.filter(|system| system["stargate_jumps"].as_u64().is_some_and(|jumps| jumps > 0));
    Ok(reached.filter_map(|system| system["id"].as_u64()).collect())
}

/// Estimates arrival external temperature for a `laid_cast` to a point from a starless place beyond
/// every system's edge (such as a Caustic), using the star map (`list_known_systems`):
/// 1. Confirms the current place has no stars/celestials, no Stargates, and cold ambient space.
/// 2. Rules out every known star whose distance shell `|d_star - way_m|` clears landing spread plus
///    [`INTERSTELLAR_STAR_HEAT_BUFFER_M`] (with rounding slack for `list_known_systems`'s 0.1 ly
///    distances, refined via `get_cast_quote` when inside the shell).
/// 3. For any star remaining in the cast-distance shell, settles its direction with a non-aligning
///    `cast_plot` immediately followed by `cast_abort`; stars on another bearing are ruled out,
///    while a landing near a known star is checked against that star's calibrated `Atlas` heat.
/// 4. Returns `Ok(None)` when the current place is not a verified starless Caustic or when the star
///    map gives no distances (preserving the standard unknown-temperature refusal).
///
/// Only stars known to the pilot on the star map are checked; uncharted systems are not listed.
#[allow(clippy::too_many_arguments)]
async fn resolve_interstellar_point_arrival_k(
    client: &mut impl GhostClient,
    from: &SafetySnapshot,
    at: Vec3,
    quoted_m: f64,
    thermal: &crate::exec::gate::SystemStarThermal,
    label: &str,
    atlas: Option<&Atlas>,
    options: &RunOptions,
) -> Result<Option<f64>> {
    if !thermal.stars.is_empty() || !from.external_k.is_finite() || is_sunlight(from.external_k) {
        return Ok(None);
    }
    let Some(here) = from.position else {
        return Ok(None);
    };
    let aim_vec = sub(at, here);
    let way_m = norm(aim_vec);
    if !way_m.is_finite() || way_m <= 0.0 {
        return Ok(None);
    }
    let Ok(map_here) = client.call("get_map_info", json!({"system": ""})).await else {
        return Ok(None);
    };
    if !map_here["celestials"].as_array().is_some_and(Vec::is_empty) {
        return Ok(None);
    }
    let Ok(known) = client
        .call("list_known_systems", json!({"limit": KNOWN_SYSTEMS_LIMIT}))
        .await
    else {
        return Ok(None);
    };
    let Some(raw_systems) = known["systems"].as_array() else {
        return Ok(None);
    };
    if raw_systems
        .iter()
        .any(|s| s["stargate_jumps"].as_u64().is_some_and(|j| j > 0))
    {
        return Ok(None);
    }
    if by_gates(client, json!({"max_jumps": 1}))
        .await
        .is_ok_and(|gates| !gates.is_empty())
    {
        return Ok(None);
    }

    let mut stars: Vec<(u64, String, f64)> = Vec::new();
    for entry in raw_systems {
        let Some(id) = entry["id"]
            .as_u64()
            .or_else(|| entry["solar_system_id"].as_u64())
        else {
            continue;
        };
        if id == from.solar_system_id {
            continue;
        }
        let Some(dist_ly) = entry["distance_ly"]
            .as_f64()
            .filter(|d| d.is_finite() && *d >= 0.0)
        else {
            continue;
        };
        let name = entry["name"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| id.to_string());
        stars.push((id, name, dist_ly));
    }
    if stars.is_empty() {
        return Ok(None);
    }

    let spread_m = quoted_m.max(0.0);
    let exact_margin_m = spread_m + INTERSTELLAR_STAR_HEAT_BUFFER_M;
    let coarse_margin_m = exact_margin_m + KNOWN_SYSTEM_DISTANCE_ROUNDING_M;
    let farthest_listed_m = stars
        .iter()
        .map(|(_, _, ly)| *ly * LIGHT_YEAR_M)
        .fold(0.0_f64, f64::max);
    let total_matching = known["total_matching"]
        .as_u64()
        .or_else(|| known["known_systems"].as_u64());
    if total_matching.is_some_and(|total| (total as usize) > raw_systems.len())
        && farthest_listed_m <= way_m + coarse_margin_m
    {
        bail!(
            "laid cast to {label} refused: arrival external temperature is unknown \
             (star map listed {} of {} known systems out to {:.1} ly, short of {:.1} ly cast reach)",
            raw_systems.len(),
            total_matching.unwrap_or(raw_systems.len() as u64),
            farthest_listed_m / LIGHT_YEAR_M,
            way_m / LIGHT_YEAR_M
        );
    }

    let mut near_lights: Vec<(f64, f64, f64)> = Vec::new();
    let mut near_names: Vec<String> = Vec::new();
    for (id, name, dist_ly) in &stars {
        let d_list_m = *dist_ly * LIGHT_YEAR_M;
        if (d_list_m - way_m).abs() > coarse_margin_m {
            continue;
        }
        let d_exact_m = client
            .call("get_cast_quote", json!({"target_id": *id, "lanterns": TORCHES}))
            .await
            .ok()
            .and_then(|q| q["distance"].as_f64())
            .filter(|d| d.is_finite() && *d > 0.0);
        if let Some(d_exact) = d_exact_m
            && (d_exact - way_m).abs() > exact_margin_m
        {
            continue;
        }
        let plot_res = client
            .call("cast_plot", json!({"target_id": *id, "align": false}))
            .await;
        if plot_res.is_ok() {
            let _ = client.call("cast_abort", json!({})).await;
        }
        let plot_dir = plot_res.as_ref().ok().and_then(|r| {
            parse_vec3(&r["plot"]["direction"])
                .or_else(|| parse_vec3(&r["direction"]))
                .and_then(normalize)
        });
        let Some(star_dir) = plot_dir else {
            bail!(
                "laid cast to {label} refused: arrival external temperature is unknown \
                 (star {name} ({id}) is {dist_ly:.1} ly away, matching the {:.1} ly cast distance, \
                 and could not be plotted to confirm its direction)",
                way_m / LIGHT_YEAR_M
            );
        };
        let d_plot_m = plot_res.as_ref().ok().and_then(|r| {
            r["plot"]["quote"]["distance"]
                .as_f64()
                .or_else(|| r["quote"]["distance"].as_f64())
                .or_else(|| r["distance"].as_f64())
                .filter(|d| d.is_finite() && *d > 0.0)
        });
        let d_star_m = d_plot_m.or(d_exact_m).unwrap_or(d_list_m);
        let radial_unc_m = if d_plot_m.is_some() || d_exact_m.is_some() {
            0.0
        } else {
            KNOWN_SYSTEM_DISTANCE_ROUNDING_M
        };
        let star_rel = scale(star_dir, d_star_m);
        let dist_to_star_m = (norm(sub(aim_vec, star_rel)) - radial_unc_m).max(0.0);
        if dist_to_star_m > exact_margin_m {
            continue;
        }
        if dist_to_star_m <= crate::exec::gate::STAR_CENTRE_REFUSAL_M {
            bail!("laid cast to {label} refused: destination is on star {name} ({id})");
        }
        let star_thermal = crate::exec::gate::SystemStarThermal::from_atlas(atlas, *id);
        if !star_thermal.star_frostlines_m.is_empty() {
            for &(star_pos, fl) in &star_thermal.star_frostlines_m {
                let d = (dist_to_star_m - norm(star_pos) - spread_m).max(1.0);
                near_lights.push((fl, d, f64::INFINITY));
            }
            near_names.push(format!("{name} ({id})"));
        } else if let Some(fl) = star_thermal.frostline_m {
            let d = (dist_to_star_m - spread_m).max(1.0);
            near_lights.push((fl, d, f64::INFINITY));
            near_names.push(format!("{name} ({id})"));
        } else {
            bail!(
                "laid cast to {label} refused: arrival external temperature is unknown \
                 (landing is within {dist_to_star_m:.0} m of known star {name} ({id}), \
                 whose frostline is unknown in atlas)"
            );
        }
    }

    if near_lights.is_empty() {
        options.say(&format!(
            "Interstellar laid cast to {label}: {:.1} ly landing stays clear of all {} known star(s) \
             on the star map (uncharted stars are not listed); treating arrival as cold ({SHADOW_TEMP_K:.1} K).",
            way_m / LIGHT_YEAR_M,
            stars.len()
        ));
        return Ok(Some(SHADOW_TEMP_K));
    }

    let dest_k = star_external_temp_k(&near_lights);
    if dest_k > ghost_world::safety_filter::EXTREME_HEAT_EXTERNAL_K {
        bail!(
            "laid cast to {label} refused: predicted arrival temperature near {} is {dest_k:.0} K \
             (> {:.0} K star heat, spread {spread_m:.0} m)",
            near_names.join(", "),
            ghost_world::safety_filter::EXTREME_HEAT_EXTERNAL_K
        );
    }
    Ok(Some(dest_k))
}

/// Remaining landing duration (s) when `get_cast_status` reports an active `"landing"` phase
/// (`left_s > 0.0`). Steady-state idle after a cast keeps `phase.name == "landing"` with
/// `left_s == 0.0`, which returns `None`.
fn landing_left_s(status: &Value) -> Option<f64> {
    let cast = parse_cast_status(status)?;
    if cast.phase_name.as_deref() == Some("landing") {
        cast.phase_left_s.filter(|&s| s.is_finite() && s > 0.0)
    } else {
        None
    }
}

/// Maximum wall time to wait for a previous cast's active landing phase (`left_s > 0.0`) to
/// finish before calling `deploy_cast`.
const LANDING_WAIT_MAX: Duration = Duration::from_secs(60);

/// Waits while `get_cast_status` still reports an active `"landing"` phase (`left_s > 0.0`) from
/// an earlier cast, so back-to-back `laid_cast` steps do not deploy Torches into a fizzle.
pub async fn wait_for_landing_done(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let started = Instant::now();
    let mut waited = false;
    loop {
        let Ok(status) = client.call("get_cast_status", json!({})).await else {
            return Ok(());
        };
        let Some(left_s) = landing_left_s(&status) else {
            if waited {
                let margin = crate::exec::pace::up_to(Duration::from_millis(500), ctx.options.poll_interval);
                if !margin.is_zero() {
                    let _ = ctx
                        .watch(client, &[], margin, "settling after previous cast landing")
                        .await?;
                }
            }
            return Ok(());
        };
        if !waited {
            waited = true;
            ctx.options.log_decision(
                "laid_cast_waiting_landing",
                json!({"left_s": (left_s * 100.0).round() / 100.0}),
            );
            ctx.options.say(&format!(
                "Waiting {:.1} s for the previous cast landing to finish before laying Torches.",
                left_s
            ));
        }
        if started.elapsed() >= LANDING_WAIT_MAX {
            bail!("previous cast landing did not finish within {} s (left_s={left_s:.1})", LANDING_WAIT_MAX.as_secs());
        }
        let step_wait = if ctx.options.poll_interval.is_zero() {
            Duration::ZERO
        } else {
            Duration::from_secs_f64(left_s.clamp(0.25, 2.0))
                .min(ctx.options.poll_interval.max(Duration::from_millis(250)))
        };
        let _ = ctx
            .watch(client, &[], step_wait, "waiting for previous cast landing to finish")
            .await?;
    }
}

/// Checks recent `game_message` events within `within` for a Cast Torch formation fizzle notice.
fn recent_fizzle_message(client: &impl GhostClient, within: Duration) -> Option<String> {
    let events = client.recent_events("game_message", within)?;
    for ev in events.into_iter().rev() {
        let text = ev["payload"]["text"]
            .as_str()
            .or_else(|| ev["text"].as_str())
            .unwrap_or("")
            .trim();
        if text.to_ascii_lowercase().contains("fizzled") {
            return Some(text.to_owned());
        }
    }
    None
}

/// Lays the Torches round the ship at rest, once all is known that has to be before they are gone. Flies aside
/// first when somebody is too near or something is in the line of the cast. Returns the state of the ship at the place
/// where it laid them, whether all passengers are berthed, and the instant `deploy_cast` was issued.
async fn lay(
    client: &mut impl GhostClient,
    goal: &Goal,
    mut from: SafetySnapshot,
    along: &[String],
    one_way: bool,
    min_chance: Option<f64>,
    ctx: &mut ExecContext<'_>,
) -> Result<(SafetySnapshot, bool, Instant, f64, f64, bool)> {
    let label = &goal.label;
    let mut left: Vec<Vec3> = Vec::new();
    let mut left_structure = false;
    let mut torch_budget: Option<(usize, f64)> = None;
    let (order, all_berthed, forecast, chance, spare_torches) = loop {
        let ready =
            ready_to_lay(client, goal, &from, along, one_way, min_chance, &mut torch_budget, ctx)
                .await;
        if along.is_empty()
            && left.len() < FLIGHTS_ASIDE
            && let Err(refused) = &ready
            && refused.to_string().contains(TOO_NEAR)
        {
            leave_behind(client, &mut left, ctx).await.with_context(|| refused.to_string())?;
            from = come_to_rest(client, ctx).await?;
            continue;
        }
        let (order, is_clear, all_berthed, forecast, chance, spare_torches) = ready?;
        if is_clear {
            break (order, all_berthed, forecast, chance, spare_torches);
        }
        if !left_structure {
            left_structure = true;
            if crate::exec::outside::leave_structure_for_cast(client, ctx).await? {
                from = come_to_rest(client, ctx).await?;
                continue;
            }
        }
        if !along.is_empty() {
            bail!(
                "laid cast to {label} refused: something is in its line, and {} would stay behind when the ship \
                 flies aside",
                along.join(", ")
            );
        }
        if left.len() == FLIGHTS_ASIDE {
            bail!("laid cast to {label} refused: something is in its line, also {LONGEST_LOOK_M:.0} m to two sides");
        }
        let line = match (&goal.to, from.position) {
            (Place::Point { at, .. }, Some(here)) => normalize(sub(*at, here)),
            _ => None,
        };
        fly_aside(client, &from, line, &mut left, ctx).await?;
        from = come_to_rest(client, ctx).await?;
    };
    wait_for_landing_done(client, ctx).await?;
    let laid_at = Instant::now();
    let laid = match client.call("deploy_cast", order).await {
        Ok(reply) => reply,
        Err(err) => {
            let text = format!("{err:#}");
            if text.contains("RefuseReachCistern") {
                bail!(
                    "laid cast to {label} refused (RefuseReachCistern): cast {LAID_CAST_TORCH_REACH_PREFIX}; \
                     do not wait for ship Capacitors or retry the same cast ({text})"
                );
            }
            return Err(err);
        }
    };
    let count = laid["lanterns"].as_array().map_or(0, Vec::len);
    if count < TORCHES {
        let _ = client.call("cast_abort", json!({})).await;
        bail!("laid cast to {label} aborted: the game laid {count} of {TORCHES} Torches");
    }
    Ok((from, all_berthed, laid_at, forecast, chance, spare_torches))
}

/// Parses `(deployable_count, total_capacity_mj)` from a live `charge_torches` response.
/// Sums the largest `deployable` individual Torch capacities reported by the game (filling any
/// unsplit stack shortfall from the game's own reported per-Torch capacity rather than a constant).
fn parse_deployed_torch_capacity(reply: &Value) -> Option<(usize, f64)> {
    let deployable = match reply.get("deployable").and_then(Value::as_u64) {
        Some(0) => return None,
        Some(n) => (n as usize).min(TORCHES),
        None => TORCHES,
    };
    let mut caps: Vec<f64> = reply["torches"]
        .as_array()?
        .iter()
        .filter_map(|t| t["capacity"].as_f64().filter(|c| c.is_finite() && *c > 0.0))
        .collect();
    if caps.is_empty() {
        return None;
    }
    caps.sort_by(|a, b| b.total_cmp(a));
    let mut total: f64 = caps.iter().take(deployable).sum();
    if caps.len() < deployable {
        total += caps[0] * (deployable - caps.len()) as f64;
    }
    Some((deployable, total))
}

fn format_laid_distance(distance_m: f64) -> String {
    if distance_m >= 0.1 * LIGHT_YEAR_M {
        format!("{:.1} ly", distance_m / LIGHT_YEAR_M)
    } else if distance_m >= 1.0e9 {
        format!("{:.1} Gm", distance_m / 1.0e9)
    } else {
        format!("{:.0} km", distance_m / 1.0e3)
    }
}

/// Queries the deployed Torches' energy capacity via `charge_torches` (caching across `fly_aside`
/// retries within one `lay()`) and refuses immediately when `quote.charge_need_mj` exceeds what
/// the deployed Torches hold, reporting single-cast reach and required casts/Torches at this mass.
async fn check_laid_torch_reach(
    client: &mut impl GhostClient,
    label: &str,
    quote: &CastQuote,
    torch_budget: &mut Option<(usize, f64)>,
) -> Result<()> {
    let Some(need_mj) = quote.charge_need_mj.filter(|&v| v.is_finite() && v > 0.0) else {
        return Ok(());
    };
    let budget = match *torch_budget {
        Some(cached) => Some(cached),
        None => match client.call("charge_torches", json!({})).await {
            Ok(reply) => {
                let parsed = parse_deployed_torch_capacity(&reply);
                *torch_budget = parsed;
                parsed
            }
            Err(err) => {
                let is_unsupported = err
                    .downcast_ref::<gmind_client::GameError>()
                    .is_some_and(|ge| ge.code == -32601)
                    || {
                        let low = format!("{err:#}").to_ascii_lowercase();
                        low.contains("no_mock_reply") || low.contains("unknown command")
                    };
                if is_unsupported {
                    return Ok(());
                }
                return Err(err).with_context(|| format!("laid cast to {label} failed while charging Torches"));
            }
        },
    };
    let Some((deployable, cap_mj)) = budget else {
        return Ok(());
    };
    if need_mj <= cap_mj + 1e-6 {
        return Ok(());
    }
    if let Some(reach_m) = laid_cast_reach_m(quote.distance_m, need_mj, cap_mj)
        && reach_m > 0.0
    {
        let casts = (quote.distance_m / reach_m).ceil().max(2.0) as usize;
        let torches = casts * deployable;
        bail!(
            "laid cast to {label} refused: cast needs {need_mj:.1} MJ, which \
             {LAID_CAST_TORCH_REACH_PREFIX} ({cap_mj:.1} MJ across {deployable} Torches); \
             at this mass {deployable} Torches reach ~{}, so {} takes ~{casts} casts ({torches} Torches)",
            format_laid_distance(reach_m),
            format_laid_distance(quote.distance_m),
        );
    }
    bail!(
        "laid cast to {label} refused: cast needs {need_mj:.1} MJ, which \
         {LAID_CAST_TORCH_REACH_PREFIX} ({cap_mj:.1} MJ across {deployable} Torches)"
    );
}

/// Checks what has to be known before the Torches are gone. Returns the order that lays them, whether nothing
/// is in the line of the cast, and whether every passenger in `along` is berthed to this ship.
#[allow(clippy::too_many_arguments)]
async fn ready_to_lay(
    client: &mut impl GhostClient,
    goal: &Goal,
    from: &SafetySnapshot,
    along: &[String],
    one_way: bool,
    min_chance: Option<f64>,
    torch_budget: &mut Option<(usize, f64)>,
    ctx: &mut ExecContext<'_>,
) -> Result<(Value, bool, bool, f64, f64, bool)> {
    let label = &goal.label;
    let torches = count_cargo_qty(client, TORCH).await?;
    if torches < TORCHES as f64 {
        bail!("laid cast to {label} refused: it takes {TORCHES} Cast Torches, and the hold has {torches:.0}");
    }
    let (order, room_m) = match goal.to {
        // Down at least half way nearer to the point.
        Place::Point { at, .. } => {
            let way_m = norm(sub(at, from.position.context("ship position unavailable")?));
            (json!({"target_id": 0, "x": at[0], "y": at[1], "z": at[2], "distance": way_m}), way_m / 2.0)
        }
        Place::System { id, size_m: Some(size_m) } => (json!({"target_id": id}), size_m),
        Place::System { size_m: None, .. } => bail!(
            "laid cast to {label} refused: its size is unknown. The star map only guesses it until the pilot has \
             been there, and two such guesses were 2 and 14 times too large. Give the real size in `size_ls`"
        ),
    };
    let (quote, quoted_m, is_clear, quoted_dest_k) = quoted_scatter(client, &order, label, ctx).await?;
    let predicted_dest_k = match goal.to {
        Place::Point { at, .. } => {
            let thermal = crate::exec::gate::resolve_system_star_thermal(
                client,
                from.solar_system_id,
                ctx.options.atlas.as_ref(),
                from.position,
                from.external_k,
                quoted_dest_k.is_none() && !ctx.options.is_fleeing,
            )
            .await;
            crate::exec::gate::check_destination_star_and_heat(
                &thermal,
                from.position,
                at,
                quoted_m,
                ctx.options.is_fleeing,
                &format!("laid cast to {label}"),
            )?;
            let pred = match quoted_dest_k.or_else(|| thermal.worst_case_sunlit_k(at, quoted_m)) {
                Some(k) => Some(k),
                None if !ctx.options.is_fleeing => {
                    resolve_interstellar_point_arrival_k(
                        client,
                        from,
                        at,
                        quoted_m,
                        &thermal,
                        label,
                        ctx.options.atlas.as_ref(),
                        ctx.options,
                    )
                    .await?
                }
                None => None,
            };
            if pred.is_none() && !ctx.options.is_fleeing {
                bail!(
                    "laid cast to {label} refused: arrival external temperature is unknown (no star frostline in atlas/landmarks or map info)"
                );
            }
            pred
        }
        Place::System { .. } => quoted_dest_k,
    };
    let mut cast_shell_forecast = 0.0_f64;
    if let Some(dest_k) = predicted_dest_k {
        if dest_k > ghost_world::safety_filter::EXTREME_HEAT_EXTERNAL_K {
            bail!(
                "laid cast to {label} refused: predicted arrival temperature is {dest_k:.0} K \
                 (> {:.0} K star heat, spread {quoted_m:.0} m)",
                ghost_world::safety_filter::EXTREME_HEAT_EXTERNAL_K
            );
        }
        if let Place::Point { at, .. } = goal.to {
            let salves = count_cargo_qty(client, "Thermal Salve")
                .await
                .unwrap_or(0.0)
                .max(0.0) as u32;
            let fitted_leap_mps = if dest_k >= from.overheat_at_k {
                crate::safety::resolve_cast_leap_speed_mps(client, from).await
            } else {
                None
            };
            let quote_fuel_kg = quote.fuel_kg.filter(|v| v.is_finite() && *v > 0.0);
            let (dec, forecast) = from.certify_cast_with_budget(
                Some(at),
                quoted_m,
                dest_k,
                true,
                salves,
                ctx.options.effective_avoid_zones(),
                ctx.options.atlas.as_ref(),
                fitted_leap_mps,
                quote_fuel_kg,
                ctx.options.effective_max_shell_injuries(),
            );
            cast_shell_forecast = forecast.new_shell_injuries;
            if forecast.new_shell_injuries > 0.01 {
                ctx.options.log_decision(
                    "flight_plan",
                    json!({
                        "source": "laid_cast",
                        "destination": label,
                        "reachable": matches!(dec, ghost_world::safety_filter::SafetyDecision::Allow { .. }),
                        "peak_internal_k": forecast.peak_internal_k.round(),
                        "peak_grace": (forecast.peak_heat_grace * 100.0).round() / 100.0,
                        "initial_shell_points": (from.shell_points * 10.0).round() / 10.0,
                        "expected_shell_injuries": (forecast.new_shell_injuries * 10.0).round() / 10.0,
                        "max_shell_injuries": ctx.options.max_shell_injuries,
                        "survives": forecast.survives,
                    }),
                );
            }
            crate::safety::ensure_certified("laid_cast", dec)?;
        }
    }
    if let Place::System { id, .. } = goal.to
        && id != from.solar_system_id
    {
        if quote.within_system == Some(true) {
            bail!(
                "laid cast to {label} refused: the game quoted an in-system cast that would stay inside the \
                 current system {} instead of entering {label}",
                from.solar_system_id
            );
        }
        if quote.distance_m > 0.0 && quote.distance_m < SHORT_SYSTEM_CAST_CHECK_M {
            let here_size_m = client
                .call("get_map_info", json!({"system": ""}))
                .await
                .ok()
                .as_ref()
                .and_then(system_size_m)
                .filter(|s| *s > 0.0);
            let furthest_m = from.position.map_or(quote.distance_m, |p| norm(p) + quote.distance_m);
            if let Some(here_m) = here_size_m
                && furthest_m <= EDGE_IN_SIZES * here_m
            {
                bail!(
                    "laid cast to {label} refused: quoted distance {:.2e} m would stay inside the current \
                     system/Caustic {} (edge {:.2e} m) instead of entering {label}; cast to another star or \
                     hop past the edge instead",
                    quote.distance_m,
                    from.solar_system_id,
                    EDGE_IN_SIZES * here_m
                );
            }
            if here_size_m.is_none() && quote.distance_m <= room_m {
                bail!(
                    "laid cast to {label} refused: quoted distance {:.2e} m is within one system radius \
                     ({room_m:.2e} m) and would stay inside the current system/Caustic {} instead of entering \
                     {label}",
                    quote.distance_m,
                    from.solar_system_id
                );
            }
        }
    }
    let chance = laid_cast_chance(room_m, quoted_m);
    if let Some(floor) = min_chance
        && chance < floor
    {
        bail!(
            "laid cast to {label} refused: at a quoted landing spread of {quoted_m:.1e} m, the chance to come \
             down within the {room_m:.1e} m it has is {:.0}% (below min_chance {:.0}%)",
            chance * 100.0,
            floor * 100.0
        );
    }
    let left = torches - TORCHES as f64;
    let spare_torches = left >= TORCHES as f64;
    let stays = match goal.to {
        Place::Point { at, edge_m } => {
            laid_cast_chance((edge_m - norm(at)).max(0.0), quoted_m) >= LAID_CAST_SURE
        }
        Place::System { .. } => false,
    };
    let way_back_torches = if chance < LAID_CAST_SURE {
        (left - TORCHES as f64).max(0.0)
    } else {
        left
    };
    if !stays {
        check_way_back(client, goal, from, quoted_m, way_back_torches, one_way, ctx.options).await?;
    } else if let Some(bay_kg) = from.fuel {
        report_cast_fuel_before_leaving(
            label,
            "laid_cast",
            0.0,
            bay_kg,
            None,
            0,
            ctx.options.effective_fuel_reserve_kg(),
            0.0,
            ctx.options,
        );
    }
    let all_berthed = check_company(client, label, along, &ctx.limits).await?;
    check_laid_torch_reach(client, label, &quote, torch_budget).await?;
    if is_clear {
        if let Some(ref sink) = ctx.options.log {
            let plan = json!({"destination": label, "landing_spread_m": quoted_m, "room_m": room_m,
                "chance": chance, "min_chance": min_chance, "torches_left": left,
                "spare_torches": spare_torches, "along": along});
            sink.write("decision", "laid_cast", plan);
        }
        if !spare_torches {
            let msg = format!(
                "laid_cast to {label}: casting at {:.0}% chance with no spare set of {TORCHES} Cast Torches aboard ({left:.0} left after lay)",
                chance * 100.0
            );
            ctx.options.say(&msg);
            ctx.options.log_decision(
                "laid_cast_alert",
                json!({
                    "destination": label,
                    "chance": chance,
                    "min_chance": min_chance,
                    "torches_left": left,
                    "spare_torches": false,
                    "message": msg,
                }),
            );
        }
    }
    Ok((order, is_clear, all_berthed, cast_shell_forecast, chance, spare_torches))
}

/// The scatter the game quotes for a laid cast, and whether nothing is in its line. Waits until a cast with a clear
/// line can go, which the Emitters take some time for after the last one.
async fn quoted_scatter(
    client: &mut impl GhostClient,
    order: &Value,
    label: &str,
    ctx: &mut ExecContext<'_>,
) -> Result<(CastQuote, f64, bool, Option<f64>)> {
    let mut args = order.clone();
    args["lanterns"] = json!(TORCHES);
    let poll = ctx.options.poll_interval;
    let mut patience = Patience::new(LOOKS, poll);
    loop {
        ctx.look(client, "preparing a laid cast").await?;
        let reply = client.call("get_cast_quote", args.clone()).await?;
        let quote = parse_cast_quote(&reply).context("malformed get_cast_quote reply")?;
        let verdict = match order["distance"].is_null() {
            true => evaluate_cast_quote(&quote, LAID_CAST_SURE),
            false => evaluate_hop_quote(&quote, LAID_CAST_SURE, false),
        };
        let is_clear = match verdict {
            CastQuoteVerdict::Ready => true,
            CastQuoteVerdict::LowArrivalRisk { .. } => false,
            // The ship can fly aside while they settle.
            CastQuoteVerdict::WaitSettle { .. } if quote.arrival < LAID_CAST_SURE => false,
            CastQuoteVerdict::WaitSettle { seconds } | CastQuoteVerdict::WaitCooldown { seconds }
                if patience.wait(client, &[], due_in(seconds, poll)).await => continue,
            other => {
                let msg = format!("cast quote refused for {label}: {other:?}");
                if let Some(detail) = quote.over_capacity_detail() {
                    return Err(anyhow::Error::new(CastQuoteRefused::new(msg, Some(detail))));
                }
                bail!("{msg}");
            }
        };
        let quoted_m = reply["landing_spread"].as_f64().context("the quote gives no landing_spread")?;
        let quoted_dest_k = reply["external_k"]
            .as_f64()
            .or_else(|| reply["destination_external_k"].as_f64())
            .filter(|k| k.is_finite());
        return Ok((quote, quoted_m, is_clear, quoted_dest_k));
    }
}

/// Refuses a cast out of the system when the ship might not get back. From another system that takes a known route
/// of Stargates, or Torches that would reach this system as surely, from beyond the edge Torches for the next
/// cast, and from both the fuel for the way. From a place that no Stargate leads away from, the ship may go to
/// any system: this is the cast that those Torches were kept for.
async fn check_way_back(
    client: &mut impl GhostClient,
    goal: &Goal,
    from: &SafetySnapshot,
    quoted_m: f64,
    torches_left: f64,
    one_way: bool,
    options: &RunOptions,
) -> Result<()> {
    let (label, policy, system_id) = (&goal.label, &options.overlay.fuel, goal.system_id());
    if one_way || options.exempt_from_bingo || (system_id.is_some() && system_id == policy.home_system_id) {
        if let Some(bay_kg) = from.fuel {
            report_cast_fuel_before_leaving(
                label,
                "laid_cast",
                0.0,
                bay_kg,
                None,
                0,
                options.effective_fuel_reserve_kg(),
                0.0,
                options,
            );
        }
        return Ok(());
    }
    let has_torches = torches_left >= TORCHES as f64;
    if let Some(id) = system_id {
        let has_home_gate_route = policy
            .home_system_id
            .and_then(|home_id| options.atlas.as_ref().and_then(|at| at.shortest_gate_route(id, home_id)))
            .is_some();
        if !has_home_gate_route {
            let known = by_gates(client, json!({"query": label})).await;
            if !known.as_ref().is_ok_and(|ids| ids.contains(&id)) {
                let next_door = by_gates(client, json!({"max_jumps": 1})).await;
                let is_cut_off = next_door.is_ok_and(|ids| ids.is_empty());
                let Some(size_m) = size_here(client).await?.filter(|_| !is_cut_off) else {
                    return Ok(());
                };
                known?;
                let chance = laid_cast_chance(size_m, quoted_m);
                if !has_torches || chance < LAID_CAST_SURE {
                    bail!(
                        "laid cast to {label} refused: no way back is known, neither by Stargates nor with the \
                         {torches_left:.0} Torches left, which take {TORCHES} and hit this system with a chance \
                         of {:.0}%",
                        chance * 100.0
                    );
                }
            }
        }
    } else if !has_torches {
        bail!(
            "laid cast to {label} refused: the ship may come down beyond the system's edge, from where only \
             another laid cast leads back. That takes {TORCHES} Torches, and {torches_left:.0} would be left"
        );
    }
    let casts = options.effective_return_casts(system_id, None);
    let per_cast_kg = policy.effective_per_cast_kg();
    if options.overlay.fuel.bingo_enforced() || options.has_fuel_override() {
        ensure_fuel_for_return(client, label, 0.0, per_cast_kg, (system_id, None), from.fuel, options).await
    } else {
        if let Some(bay_kg) = from.fuel {
            report_cast_fuel_before_leaving(
                label,
                "laid_cast",
                0.0,
                bay_kg,
                None,
                casts,
                options.effective_fuel_reserve_kg(),
                0.0,
                options,
            );
        }
        Ok(())
    }
}

/// The ships nearer than `within_m`, the nearest first.
pub async fn ships_near(client: &mut impl GhostClient, within_m: f64) -> Result<Vec<Value>> {
    let listed = list_ships(client).await?;
    let mut ships = listed["ships"].as_array().cloned().unwrap_or_default();
    ships.retain(|ship| distance_m(ship) < within_m);
    ships.sort_by(|a, b| distance_m(a).total_cmp(&distance_m(b)));
    Ok(ships)
}

/// The first of the ships within [its clearance](SafetyLimits::cast_clearance_m) that is [too near](TOO_NEAR) for a cast
/// which takes those in `along`. Neither the payload that the game quotes counts, because it can be late, nor their
/// shield, which holds them in place, because it can drop while the cast charges.
pub fn too_near<'a>(ships: &'a [Value], along: &[String], limits: &SafetyLimits) -> Option<&'a Value> {
    unnamed(ships.iter().filter(|ship| is_flown_by_another(ship, limits.self_character_id)), along)
}

/// Why no cast starts beside a ship that is [too near](too_near).
pub fn keeps_away(ship: &Value, limits: &SafetyLimits) -> String {
    let (name, away_m, clear_m) = (name_of(ship), distance_m(ship), limits.cast_clearance_m);
    let rule = format!("a cast keeps {clear_m:.0} m from everybody it does not take along");
    format!("{name} {TOO_NEAR}: {away_m:.0} m away, and {rule}")
}

/// What to call a ship: by its pilot, or by its own name when nobody flies it.
pub fn name_of(ship: &Value) -> String {
    let name = NearbyShipSummary::read(ship).name;
    if name.is_empty() { "a ship".to_owned() } else { name }
}

pub fn distance_m(ship: &Value) -> f64 {
    ship["distance"].as_f64().unwrap_or(0.0)
}

/// Whether `name` is that of the ship or of its pilot.
pub fn is_called(ship: &Value, name: &str) -> bool {
    ["name", "ship_name", "pilot_name"]
        .iter()
        .any(|key| ship[key].as_str().is_some_and(|told| told.eq_ignore_ascii_case(name)))
}

/// The first of these ships that is not named in `along`.
pub fn unnamed<'a>(ships: impl IntoIterator<Item = &'a Value>, along: &[String]) -> Option<&'a Value> {
    ships.into_iter().find(|ship| !along.iter().any(|name| is_called(ship, name)))
}

/// The first in `along` who is not among these ships.
pub fn missing<'a>(ships: &[Value], along: &'a [String]) -> Option<&'a str> {
    along.iter().map(String::as_str).find(|name| !ships.iter().any(|ship| is_called(ship, name)))
}

/// Fails when somebody in `along` is not beside the ship after its cast. The game may list a ship a moment later than the
/// first of what is there.
pub async fn has_come_along(
    client: &mut impl GhostClient,
    along: &[String],
    label: &str,
    options: &RunOptions,
) -> Result<()> {
    if along.is_empty() {
        return Ok(());
    }
    let wait = up_to(FIRST_OBJECT, options.poll_interval);
    let mut patience = Patience::new(3, wait);
    while let Some(name) = missing(&ships_near(client, BESIDE_M).await?, along) {
        if !patience.wait(client, &["object_added"], wait).await {
            bail!("{name} {LEFT_BEHIND} to {label}");
        }
    }
    Ok(())
}

/// Refuses a cast when not exactly the ships in `along` are beside this one, or somebody else is [too near](too_near).
/// Returns `true` when `along` is non-empty and every named passenger is berthed/docked to this ship.
async fn check_company(
    client: &mut impl GhostClient,
    label: &str,
    along: &[String],
    limits: &SafetyLimits,
) -> Result<bool> {
    let mut beside = ships_near(client, limits.cast_clearance_m).await?;
    if let Some(ship) = too_near(&beside, along, limits) {
        bail!("laid cast to {label} refused: {}", keeps_away(ship, limits));
    }
    beside.retain(|ship| distance_m(ship) < BESIDE_M);
    if let Some(ship) = unnamed(&beside, along) {
        let name = ship["name"].as_str().or_else(|| ship["type_name"].as_str()).unwrap_or("a ship");
        bail!(
            "laid cast to {label} refused: {name} is {:.0} m away and might come along. Name it in \
             `along`, or cast from more than {BESIDE_M:.0} m away",
            distance_m(ship)
        );
    }
    if let Some(name) = missing(&beside, along) {
        bail!("laid cast to {label} refused: {name} is not within {BESIDE_M:.0} m");
    }
    if !along.is_empty() {
        return check_along_fits_ring(client, label, along, &beside).await;
    }
    Ok(false)
}

/// Checks before deploying Torches that every ship named in `along` can fit strictly inside the
/// deployed cast ring (unless berthed/docked to this ship). A free-floating hull whose far edge
/// extends beyond the ring straddles the field boundary and is pushed clear instead of carried.
/// Returns `true` when every ship in `along` is berthed to this ship.
pub async fn check_along_fits_ring(
    client: &mut impl GhostClient,
    label: &str,
    along: &[String],
    beside: &[Value],
) -> Result<bool> {
    let ship_state = client.call("get_ship_state", json!({})).await.unwrap_or_default();
    let own_radius_m = ship_state["radius"].as_f64().unwrap_or(0.0).max(0.0);
    let ring_reach_m = LAID_RING_REACH_M.max(own_radius_m + 2.0);
    let own_ball_id = parse_id_string(&ship_state["ball_id"]);
    let own_item_id = parse_id_string(&ship_state["ship_item_id"]);
    let mut all_berthed = !along.is_empty();

    for name in along {
        let Some(ship) = beside.iter().find(|s| is_called(s, name)) else {
            all_berthed = false;
            continue;
        };
        let berthed_to_us = ship.get("berth_host_id").and_then(parse_id_string).is_some_and(|host| {
            own_item_id.as_deref() == Some(host.as_str())
                || own_ball_id.as_deref() == Some(host.as_str())
        });
        if berthed_to_us {
            continue;
        }
        all_berthed = false;
        let surface_m = distance_m(ship).max(0.0);
        let dir = object_ball_id(ship)
            .map(|id| client.call("get_direction", json!({"ball_id": id})));
        let way = match dir {
            Some(fut) => fut.await.ok(),
            None => None,
        };
        let (centre_m, target_radius_m) = match way.as_ref().and_then(|w| w["centre_distance"].as_f64()) {
            Some(centre) => {
                let raw_dist = way.as_ref().and_then(|w| w["distance"].as_f64()).unwrap_or(surface_m);
                let sum_radii = (centre - raw_dist).max(0.0);
                let r = if own_radius_m > 0.0 {
                    (sum_radii - own_radius_m).max(0.0)
                } else {
                    sum_radii
                };
                (centre, r)
            }
            None => (surface_m + own_radius_m, 0.0),
        };
        let far_edge_m = centre_m + target_radius_m;
        if far_edge_m > ring_reach_m {
            bail!(
                "laid cast to {label} refused before laying Torches: {name} extends to {far_edge_m:.0} m from \
                 this ship's centre (centre {centre_m:.0} m, hull radius {target_radius_m:.0} m), outside the \
                 ~{ring_reach_m:.0} m deployed Torch ring; an undocked passenger must fit wholly inside \
                 the field or be docked/merged to come along"
            );
        }
    }
    Ok(all_berthed)
}

/// Waits until the ship has come down, and returns whether it has within so many `looks`. The step does
/// nothing else for the ship meanwhile: it would miss the cast if it moved, and the cast takes it out of any
/// danger.
#[allow(clippy::too_many_arguments)]
pub async fn comes_down(
    client: &mut impl GhostClient,
    goal: &Goal,
    from: &SafetySnapshot,
    last_arrival: &Value,
    looks: usize,
    along: &[String],
    check_payload: bool,
    laid_at: Option<Instant>,
    ctx: &mut ExecContext<'_>,
) -> Result<bool> {
    let (label, poll) = (&goal.label, ctx.options.poll_interval);
    let mut patience = Patience::new(looks, poll);
    let mut charged = false;
    let mut abort_tried = false;
    let mut charged_since: Option<Instant> = None;
    let own_kg = if check_payload {
        client
            .call("get_ship_stats", json!({}))
            .await
            .ok()
            .and_then(|s| LeapShipParams::from_ship_stats_json(&s, 0.0, false, 0))
            .map(|p| p.mass_kg)
    } else {
        None
    };
    loop {
        if !charged
            && let Some(at) = laid_at
            && let Some(msg) = recent_fizzle_message(client, at.elapsed().max(Duration::from_millis(1)))
        {
            bail!("laid cast to {label} failed: {msg}");
        }
        let ship = client.call("get_ship_state", json!({})).await?;
        let is_down = has_come_down(from, &ship);
        if is_down && goal.system_id().is_none_or(|id| ship["solar_system_id"] == id) {
            return Ok(true);
        }
        // The game refuses this while it loads the next system.
        let status = client.call("get_cast_status", json!({})).await.unwrap_or_default();
        if let Some(cast) = parse_cast_status(&status) {
            if charged && cast.was_stopped() {
                bail!("laid cast to {label} failed: the game stopped the charge");
            }
            if cast.charging {
                charged = true;
                let since = *charged_since.get_or_insert_with(Instant::now);
                if check_payload
                    && !abort_tried
                    && cast.phase_name.as_deref() != Some("formation")
                    && since.elapsed() >= LAID_WEIGH_WAIT
                    && let Some(own) = own_kg
                    && let Some(payload_kg) = status["plot"]["quote"]["payload_kg"]
                        .as_f64()
                        .or_else(|| status["quote"]["payload_kg"].as_f64())
                    && payload_kg > 0.0
                    && payload_kg <= (1.0 + PAYLOAD_SLACK) * own
                {
                    abort_tried = true;
                    if client.call("cast_abort", json!({})).await.is_ok() {
                        bail!(
                            "laid cast to {label} aborted before jump: the game does not count {} in \
                             (payload={payload_kg:.0} kg, own={own:.0} kg)",
                            along.join(" or ")
                        );
                    }
                }
            }
            let _ = watch_cast(client, &format!("the laid cast to {label}"), &cast, FORMS_S, ctx.options).await?;
            if cast.arrival_outcome.as_deref() == Some("broke") && status["arrival"] != *last_arrival {
                let reason = landing_failure(client, &cast).await.unwrap_or_default();
                bail!("cast landing failed for {label}: {reason}");
            }
        }
        if is_down {
            let landed_sys = ship["solar_system_id"].as_u64();
            let stayed_in_system =
                goal.system_id().is_some() && landed_sys == Some(from.solar_system_id);
            ctx.options.log_decision(
                "laid_cast_missed",
                json!({
                    "destination": label,
                    "origin_system_id": from.solar_system_id,
                    "landed_system_id": landed_sys,
                    "landed_position": ship["position"],
                    "stayed_in_system": stayed_in_system,
                }),
            );
            if stayed_in_system {
                bail!(
                    "laid cast to {label} stayed in system {}: the cast moved inside the current system \
                     instead of entering {label} (refusing to repeat)",
                    from.solar_system_id
                );
            }
            bail!("laid cast to {label} missed: the ship came down elsewhere");
        }
        let wait_events: &[&str] = if !charged && laid_at.is_some() {
            &["cast_arrived", "jumped", "game_message"]
        } else {
            &["cast_arrived", "jumped"]
        };
        if !patience.wait(client, wait_events, poll).await {
            return Ok(false);
        }
    }
}

/// Whether the ship is no longer where it was. A ship cast to another system first has that system's id and its
/// old ball id and place, then neither of the two, and then new ones.
fn has_come_down(from: &SafetySnapshot, ship: &Value) -> bool {
    parse_vec3(&ship["position"]).is_some_and(|now| {
        parse_id_string(&ship["ball_id"]) != from.ship_ball_id
            || from.position.is_some_and(|before| norm(sub(now, before)) > HOP_MIN_M)
    })
}

