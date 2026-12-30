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
    emit_cast_completed_decision, ensure_fuel_for_return, fly_instead_of_cast, landing_failure, leave_behind,
    surroundings_listed, watch_cast,
};
use crate::exec::leap::LONGEST_LOOK_M;
use crate::exec::nav::{FLIGHTS_ASIDE, MULTIHOP_LEAP_MIN_M, fly_aside};
use crate::exec::pace::{FIRST_OBJECT, Patience, due_in, up_to};
use crate::exec::route::come_to_rest;
use crate::resolve::{count_cargo_qty, object_ball_id, parse_vec3};
use crate::runner::RunOptions;
use crate::safety::{NearbyShipSummary, SafetyLimits, SafetySnapshot, is_flown_by_another, list_ships};
use anyhow::{Context, Result, bail};
use ghost_world::cast::{
    CastQuote, CastQuoteVerdict, HOP_MIN_M, LAID_CAST_SURE, evaluate_cast_quote, evaluate_hop_quote,
    laid_cast_chance, parse_cast_quote, parse_cast_status,
};
use ghost_world::leap::LeapShipParams;
use ghost_world::shapes::{Vec3, norm, normalize, parse_id_string, sub};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::time::Instant;

const TORCH: &str = "Cast Torch";
/// The game lays up to three. From one Torch, a cast between two stars scatters over the whole way.
const TORCHES: usize = 3;
/// A ship nearer than this might lie in the ring: ten times as far as the Torches lay. A fitted cast took one 38 m away
/// along, and none from 346 m on.
pub(crate) const BESIDE_M: f64 = 500.0;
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
pub(crate) const TOO_NEAR: &str = "is too near for a cast";
/// Seconds in which a laid cast forms after its charge, before the ship is gone: 7.1 to 7.9 in 17 casts.
pub(crate) const FORMS_S: f64 = 7.2;
/// Looks while the Emitters settle, and while the cast is under way.
const LOOKS: usize = 240;
/// Looks for the jump that ends a cast to another system: it began 4 s after the arrival, and the ship was
/// there 11 s later.
const JUMP_LOOKS: usize = 20;
/// Error of a cast after which a ship that was to come along is missing.
pub(crate) const LEFT_BEHIND: &str = "did not come along";
/// How far a system goes on, in sizes: from there on a quote asks for the power of a cast to another star. A ship
/// that comes down beyond the edge of every system is in a place of its own, with a number for a name.
const EDGE_IN_SIZES: f64 = 2.5;
/// Quoted distance (m) below which a system-to-system laid cast is checked against the current
/// system/Caustic radius before laying Torches (~0.1 ly; normal interstellar casts are light-years).
const SHORT_SYSTEM_CAST_CHECK_M: f64 = 1.0e15;

/// Where a cast goes.
struct Goal {
    label: String,
    to: Place,
}

enum Place {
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
/// before it lays the Torches when the cast would scatter too far, when there is no way back, or when a ship
/// beside this one is not named in `along`, by its name or its pilot's. The star map knows the size of the systems the
/// pilot has been to; for the others `size_ls` has to give it. Fails when a ship that is named did not come along.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn execute_laid_cast(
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
            if way_m < MULTIHOP_LEAP_MIN_M {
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
        let (laid_from, all_berthed, laid_at) = lay(client, &goal, from, along, one_way, min_chance, ctx).await?;
        from = laid_from;
        let check_payload = !along.is_empty() && !all_berthed;
        if !comes_down(client, &goal, &from, last, LOOKS, along, check_payload, Some(laid_at), ctx).await? {
            bail!("laid cast to {} failed: the ship did not get there", goal.label);
        }
    }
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
    Ok(json!({"destination": goal.label, "along": along, "torches_left": torches_left, "legs": 1}))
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
async fn wait_for_landing_done(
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
) -> Result<(SafetySnapshot, bool, Instant)> {
    let label = &goal.label;
    let mut left: Vec<Vec3> = Vec::new();
    let (order, all_berthed) = loop {
        let ready = ready_to_lay(client, goal, &from, along, one_way, min_chance, ctx).await;
        if along.is_empty()
            && left.len() < FLIGHTS_ASIDE
            && let Err(refused) = &ready
            && refused.to_string().contains(TOO_NEAR)
        {
            leave_behind(client, &mut left, ctx).await.with_context(|| refused.to_string())?;
            from = come_to_rest(client, ctx).await?;
            continue;
        }
        let (order, is_clear, all_berthed) = ready?;
        if is_clear {
            break (order, all_berthed);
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
    let laid = client.call("deploy_cast", order).await?;
    let count = laid["lanterns"].as_array().map_or(0, Vec::len);
    if count < TORCHES {
        let _ = client.call("cast_abort", json!({})).await;
        bail!("laid cast to {label} aborted: the game laid {count} of {TORCHES} Torches");
    }
    Ok((from, all_berthed, laid_at))
}

/// Checks what has to be known before the Torches are gone. Returns the order that lays them, whether nothing
/// is in the line of the cast, and whether every passenger in `along` is berthed to this ship.
async fn ready_to_lay(
    client: &mut impl GhostClient,
    goal: &Goal,
    from: &SafetySnapshot,
    along: &[String],
    one_way: bool,
    min_chance: Option<f64>,
    ctx: &mut ExecContext<'_>,
) -> Result<(Value, bool, bool)> {
    let label = &goal.label;
    let floor = min_chance.unwrap_or(LAID_CAST_SURE);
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
            let pred = quoted_dest_k.or_else(|| thermal.worst_case_sunlit_k(at, quoted_m));
            if pred.is_none() && !ctx.options.is_fleeing {
                bail!(
                    "laid cast to {label} refused: arrival external temperature is unknown (no star frostline in atlas/landmarks or map info)"
                );
            }
            pred
        }
        Place::System { .. } => quoted_dest_k,
    };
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
            crate::safety::ensure_certified(
                "laid_cast",
                from.certify_cast(
                    Some(at),
                    quoted_m,
                    dest_k,
                    true,
                    salves,
                    &ctx.options.overlay.avoid_zones,
                ),
            )?;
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
    if chance < floor {
        if min_chance.is_some() {
            bail!(
                "laid cast to {label} refused: at a quoted landing spread of {quoted_m:.1e} m, the chance to come \
                 down within the {room_m:.1e} m it has is {:.0}% (below min_chance {:.0}%)",
                chance * 100.0,
                floor * 100.0
            );
        }
        bail!(
            "laid cast to {label} refused: at a quoted landing spread of {quoted_m:.1e} m, the chance to come \
             down within the {room_m:.1e} m it has is {:.0}%",
            chance * 100.0
        );
    }
    let left = torches - TORCHES as f64;
    if chance < LAID_CAST_SURE && left < TORCHES as f64 {
        bail!(
            "laid cast to {label} refused: hit chance is {:.0}% (below default {:.0}%), which requires \
             {TORCHES} spare Cast Torches aboard for a follow-up cast on a miss, and only {left:.0} would be left",
            chance * 100.0,
            LAID_CAST_SURE * 100.0
        );
    }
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
    }
    let all_berthed = check_company(client, label, along, &ctx.limits).await?;
    if is_clear && let Some(ref sink) = ctx.options.log {
        let plan = json!({"destination": label, "landing_spread_m": quoted_m, "room_m": room_m,
            "chance": chance, "min_chance": floor, "torches_left": left, "along": along});
        sink.write("decision", "laid_cast", plan);
    }
    Ok((order, is_clear, all_berthed))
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
            other => bail!("cast quote refused for {label}: {other:?}"),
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
    let casts = policy.estimate_return_casts(system_id.unwrap_or(0), None, system_id.is_none());
    let per_cast_kg = policy.effective_per_cast_kg();
    ensure_fuel_for_return(client, label, 0.0, per_cast_kg, casts, from.fuel, options).await
}

/// The ships nearer than `within_m`, the nearest first.
pub(crate) async fn ships_near(client: &mut impl GhostClient, within_m: f64) -> Result<Vec<Value>> {
    let listed = list_ships(client).await?;
    let mut ships = listed["ships"].as_array().cloned().unwrap_or_default();
    ships.retain(|ship| distance_m(ship) < within_m);
    ships.sort_by(|a, b| distance_m(a).total_cmp(&distance_m(b)));
    Ok(ships)
}

/// The first of the ships within [its clearance](SafetyLimits::cast_clearance_m) that is [too near](TOO_NEAR) for a cast
/// which takes those in `along`. Neither the payload that the game quotes counts, because it can be late, nor their
/// shield, which holds them in place, because it can drop while the cast charges.
pub(crate) fn too_near<'a>(ships: &'a [Value], along: &[String], limits: &SafetyLimits) -> Option<&'a Value> {
    unnamed(ships.iter().filter(|ship| is_flown_by_another(ship, limits.self_character_id)), along)
}

/// Why no cast starts beside a ship that is [too near](too_near).
pub(crate) fn keeps_away(ship: &Value, limits: &SafetyLimits) -> String {
    let (name, away_m, clear_m) = (name_of(ship), distance_m(ship), limits.cast_clearance_m);
    let rule = format!("a cast keeps {clear_m:.0} m from everybody it does not take along");
    format!("{name} {TOO_NEAR}: {away_m:.0} m away, and {rule}")
}

/// What to call a ship: by its pilot, or by its own name when nobody flies it.
pub(crate) fn name_of(ship: &Value) -> String {
    let name = NearbyShipSummary::read(ship).name;
    if name.is_empty() { "a ship".to_owned() } else { name }
}

pub(crate) fn distance_m(ship: &Value) -> f64 {
    ship["distance"].as_f64().unwrap_or(0.0)
}

/// Whether `name` is that of the ship or of its pilot.
pub(crate) fn is_called(ship: &Value, name: &str) -> bool {
    ["name", "ship_name", "pilot_name"]
        .iter()
        .any(|key| ship[key].as_str().is_some_and(|told| told.eq_ignore_ascii_case(name)))
}

/// The first of these ships that is not named in `along`.
pub(crate) fn unnamed<'a>(ships: impl IntoIterator<Item = &'a Value>, along: &[String]) -> Option<&'a Value> {
    ships.into_iter().find(|ship| !along.iter().any(|name| is_called(ship, name)))
}

/// The first in `along` who is not among these ships.
pub(crate) fn missing<'a>(ships: &[Value], along: &'a [String]) -> Option<&'a str> {
    along.iter().map(String::as_str).find(|name| !ships.iter().any(|ship| is_called(ship, name)))
}

/// Fails when somebody in `along` is not beside the ship after its cast. The game may list a ship a moment later than the
/// first of what is there.
pub(crate) async fn has_come_along(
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
async fn check_along_fits_ring(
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
async fn comes_down(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::{BEYOND, LeapGame, SYS_A, SYS_B};
    use crate::overlay::AvoidZone;
    use crate::exec::cast::CAUGHT_BY_OTHERS;
    use crate::runner::run_mission;
    use crate::step::parse_mission_str;
    use ghost_world::shapes::{add, scale};
    use std::sync::Arc;
    use std::time::Duration;

    const HERE: Vec3 = [2.0e12, 0.0, 0.0];
    /// Beyond the edge of SYS-A, which is 6.0e12 m from its star.
    const FAR_OUT: Vec3 = [1.0e14, 0.0, 0.0];

    fn options() -> RunOptions {
        RunOptions { poll_interval: Duration::from_secs(1), ..RunOptions::default() }
    }

    /// A ship at rest with six Torches in the hold.
    fn ship() -> LeapGame {
        let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
        game.laid.torches = 6;
        game
    }

    /// The same ship where a jump leaves it, with the Stargate between it and SYS-B.
    fn beside_a_gate() -> LeapGame {
        let mut game = ship();
        game.gate = Some((add(HERE, [-31_000.0, 0.0, 0.0]), 18_200.0));
        game.laid.star = [-1.0, 0.0, 0.0];
        game
    }

    async fn cast(
        game: &mut LeapGame,
        to: (Option<&str>, Option<Vec3>),
        along: &[&str],
        options: &RunOptions,
    ) -> Result<Value> {
        let along: Vec<String> = along.iter().map(|name| (*name).to_owned()).collect();
        execute_laid_cast(game, to.0, to.1, None, &along, false, None, &mut ExecContext::new(0.0, options)).await
    }

    const NEXT: (Option<&str>, Option<Vec3>) = (Some("SYS-B"), None);

    #[tokio::test(start_paused = true)]
    async fn a_laid_cast_ends_when_the_ship_is_in_the_other_system() {
        let mut game = ship();
        game.laid.settled_s = 40.0;
        // What the cast before this one left behind.
        (game.outcome, game.phase) = (Some("broke"), Some("stopped"));
        let done = cast(&mut game, NEXT, &[], &options()).await.unwrap();
        assert_eq!((&done["destination"], &done["torches_left"]), (&json!("SYS-B"), &json!(3.0)));
        let [(laid_s, _, None)] = game.laid.laid[..] else {
            panic!("laid {:?}", game.laid.laid);
        };
        assert!((40.0..41.5).contains(&laid_s), "laid at {laid_s:.1} s");
        assert_eq!(game.jump_stage(), 4);
        assert!(game.time_s - laid_s < 40.0, "took {:.1} s", game.time_s - laid_s);
        assert_eq!((game.fuel_kg, game.casts.len()), (900.0, 0));

        let again = cast(&mut game, NEXT, &[], &options()).await.unwrap();
        assert_eq!((&again["already_there"], game.laid.laid.len()), (&json!(true), 1));

        // Back through a gate, the ship has to be cast there anew.
        game.jumped_s = None;
        let back_s = game.time_s;
        cast(&mut game, NEXT, &[], &options()).await.unwrap();
        assert_eq!((game.laid.laid.len(), game.jump_stage()), (2, 4));
        let after_s = game.laid.laid[1].0 - back_s;
        assert!(after_s < 40.0, "laid again after {after_s:.1} s");
    }

    #[tokio::test(start_paused = true)]
    async fn a_laid_cast_is_broken_off_when_the_ship_gets_away_from_players_sooner_by_leap() {
        // The lay takes the whole charge. The ship is gone 19.8 s after the start, or some 10 s after it can Leap.
        for (charged_s, lands) in [(60.0, true), (10.0, true), (6.0, false)] {
            let mut game = ship();
            let players = |game: &mut LeapGame| {
                game.players = vec![("Stranger", add(HERE, [0.0, 2_000.0, 0.0]), [0.0; 3]); 4];
            };
            game.later = vec![(5.0, players), (charged_s, |game| game.capacitor_mj = 100.0)];
            let ended = cast(&mut game, NEXT, &[], &options()).await;
            assert_eq!((ended.is_ok(), game.aborts), (lands, usize::from(!lands)), "{ended:?}");
            assert!(lands || (charged_s..charged_s + 2.5).contains(&game.time_s), "after {:.1} s", game.time_s);
            assert!(game.unread_s < 2.5, "{:.1} s without a look", game.unread_s);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_to_a_star_is_refused_before_a_torch_is_gone() {
        type Change = fn(&mut LeapGame, &mut RunOptions);
        let from_home: Change = |_, options| {
            let fuel = &mut Arc::make_mut(&mut options.overlay).fuel;
            (fuel.home_system_id, fuel.per_cast_fuel_kg) = (Some(30_000_001), Some(170.0));
        };
        let refused: [(&str, Change); 8] = [
            ("takes 3 Cast Torches, and the hold has 2", |game, _| game.laid.torches = 2),
            // A size that the quoted scatter alone would hit with a chance of 97%.
            ("is 19%", |game, _| game.laid.sizes[1] = "8,000 LS"),
            ("is 0%", |game, _| game.laid.scatter_m = 4.4e17),
            ("neither by Stargates nor with the 0 Torches left", |game, _| {
                (game.laid.torches, game.laid.by_gates, game.laid.sizes[0]) = (3, false, "50,000 LS");
            }),
            ("nor with the 3 Torches left, which take 3 and hit this system with a chance of 19%", |game, _| {
                game.laid.by_gates = false;
            }),
            ("below bingo floor 880 kg", from_home),
            ("Barge is 44 m away and might come along", |game, _| game.laid.hulls = vec![("Barge", 44.0)]),
            ("cast quote refused", |game, _| game.laid.settled_s = 1.0e6),
        ];
        for (why, change) in refused {
            let (mut game, mut options) = (ship(), options());
            change(&mut game, &mut options);
            if why.starts_with("below") {
                game.fuel_kg = 800.0;
            }
            let torches = game.laid.torches;
            let err = cast(&mut game, NEXT, &[], &options).await.unwrap_err();
            assert!(format!("{err:#}").contains(why), "{why}: {err:#}");
            assert_eq!((game.laid.laid.len(), game.laid.torches), (0, torches), "{why}");
        }

        let allowed: [Change; 4] = [
            |game, _| (game.laid.by_gates, game.laid.sizes[0]) = (false, "50,000 LS"),
            |game, options| {
                Arc::make_mut(&mut options.overlay).fuel.home_system_id = Some(30_000_002);
                (game.laid.torches, game.laid.by_gates, game.fuel_kg) = (3, false, 0.0);
            },
            |game, _| game.laid.hulls = vec![("Barge", 600.0)],
            from_home,
        ];
        for (i, change) in allowed.into_iter().enumerate() {
            let (mut game, mut options) = (ship(), options());
            change(&mut game, &mut options);
            let done = cast(&mut game, NEXT, &[], &options).await;
            assert!(done.is_ok(), "{i}: {done:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_mission_gives_the_size_of_a_system_only_until_the_pilot_has_been_there() {
        for (visited, on_the_map, size_ls, why) in [
            (false, "50,000.5 LS", None, Some("its size is unknown")),
            (false, "50,000.5 LS", Some(-50_000.0), Some("its size is unknown")),
            (false, "50,000.5 LS", Some(8_000.0), Some("is 19%")),
            (false, "8,000 LS", Some(50_000.0), None),
            (true, "8,000 LS", Some(50_000.0), Some("is 19%")),
            (true, "50,000.5 LS", Some(8_000.0), None),
        ] {
            let (mut game, options) = (ship(), options());
            (game.laid.visited, game.laid.sizes[1]) = (visited, on_the_map);
            let mut ctx = ExecContext::new(0.0, &options);
            let done = execute_laid_cast(&mut game, NEXT.0, NEXT.1, size_ls, &[], false, None, &mut ctx).await;
            assert_eq!(game.laid.laid.len(), usize::from(why.is_none()), "{on_the_map} {size_ls:?}: {done:?}");
            if let Some(why) = why {
                assert!(done.unwrap_err().to_string().contains(why));
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_beside_a_gate_flies_across_until_its_line_is_clear() {
        let through = [1.0e12, 0.0, 0.0];
        for (to, settled_s) in [(NEXT, 0.0), (NEXT, 100.0), ((None, Some(through)), 0.0)] {
            let mut game = beside_a_gate();
            (game.laid.settled_s, game.laid.scatter_m) = (settled_s, 104_000.0);
            cast(&mut game, to, &[], &options()).await.unwrap();
            let [(laid_s, speed_mps, _)] = game.laid.laid[..] else {
                panic!("laid {:?}", game.laid.laid);
            };
            assert!(laid_s < settled_s.max(45.0) + 1.5, "laid at {laid_s:.1} s");
            assert!(speed_mps < 2.0, "laid at {speed_mps:.1} m/s");
            let [(_, [x, ..])] = game.released[..] else {
                panic!("leapt {:?}", game.released);
            };
            assert!((x - HERE[0]).abs() < 1_000.0, "flew {:.0} m away from the gate", x - HERE[0]);
        }

        let mut game = beside_a_gate();
        game.laid.star = [1.0, 0.0, 0.0];
        cast(&mut game, NEXT, &[], &options()).await.unwrap();
        assert!(game.flown_from.is_empty(), "the line was clear");
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_flies_aside_twice_before_the_cast_is_refused() {
        // Square to the way the ship takes first, so that this alone does not clear it.
        let star = normalize([1.0, 1.0, 0.0]).unwrap();
        for (radius_m, laid) in [(60_000.0, 1), (80_000.0, 0)] {
            let mut game = ship();
            (game.laid.star, game.cover) = (star, Some((add(HERE, scale(star, 100_000.0)), radius_m)));
            let done = cast(&mut game, NEXT, &[], &options()).await;
            assert_eq!((game.laid.laid.len(), game.engaged.len()), (laid, 2), "{radius_m} m: {done:?}");
            if laid == 0 {
                let err = done.unwrap_err().to_string();
                assert!(err.contains("in its line, also 50000 m to two sides"), "{err}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_line_to_a_point_tells_the_ship_which_way_leads_out_of_it() {
        // The way the ship takes first when it does not know the line.
        let line = normalize([1.0, -1.0, 1.0]).unwrap();
        let mut game = ship();
        game.laid.scatter_m = 104_000.0;
        game.cover = Some((add(HERE, scale(line, 100_000.0)), 40_000.0));
        cast(&mut game, (None, Some(add(HERE, scale(line, 1.0e12)))), &[], &options()).await.unwrap();
        assert_eq!((game.laid.laid.len(), game.engaged.len()), (1, 1));
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_does_not_fly_aside_from_a_hull_that_should_come_along() {
        let mut game = beside_a_gate();
        game.laid.hulls = vec![("Barge", 15.0)];
        let err = cast(&mut game, NEXT, &["Barge"], &options()).await.unwrap_err();
        assert!(err.to_string().contains("Barge would stay behind"), "{err}");
        assert_eq!((game.laid.torches, game.flown_from.len()), (6, 0));
    }

    #[tokio::test(start_paused = true)]
    async fn a_named_hull_has_to_be_there_before_and_after_the_cast() {
        for (distance_m, laid, why) in [
            (15.0, 1, None),
            (44.0, 0, Some("refused before laying Torches: Barge extends to 88 m")),
            (700.0, 0, Some("Barge is not within 500 m")),
        ] {
            let mut game = ship();
            game.laid.hulls = vec![("Barge", distance_m)];
            // The game has told of it before, but does not any more when the step looks who will come along.
            game.later = vec![(0.05, |game| game.untold = Some("Barge"))];
            let done = cast(&mut game, NEXT, &["Barge"], &options()).await;
            assert_eq!(game.laid.laid.len(), laid, "{distance_m} m: {done:?}");
            match why {
                None => assert_eq!(done.unwrap()["along"], json!(["Barge"])),
                Some(why) => {
                    let err = done.unwrap_err().to_string();
                    assert!(err.contains(why), "{distance_m} m: {err}");
                }
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn torches_are_laid_far_from_everybody_whom_the_cast_does_not_take_along() {
        fn stay_beside(game: &mut LeapGame) {
            game.players = vec![("Stranger", add(game.position, [0.0, 1_000.0, 0.0]), [0.0; 3])];
        }
        let mut game = ship();
        stay_beside(&mut game);
        cast(&mut game, NEXT, &[], &options()).await.unwrap();
        assert_eq!((game.laid.laid.len(), game.engaged.len()), (1, 1));
        assert!(game.beside_m[0] > 11_000.0, "laid {:.0} m from the other one", game.beside_m[0]);

        // Nobody is left behind who is to come along, and nobody can be left behind who follows.
        for (along, follows, flights) in [(["Barge"].as_slice(), false, 0), (&[], true, FLIGHTS_ASIDE)] {
            let mut game = ship();
            stay_beside(&mut game);
            game.laid.hulls = along.iter().map(|name| (*name, 15.0)).collect();
            if follows {
                game.later = (0..800).map(|n| (0.5 * f64::from(n), stay_beside as fn(&mut LeapGame))).collect();
            }
            let err = format!("{:#}", cast(&mut game, NEXT, along, &options()).await.unwrap_err());
            assert!(
                err.contains("Stranger is too near for a cast: 1000 m away")
                    || err.contains("Stranger is too near for a cast: 1001 m away"),
                "{err}"
            );
            assert_eq!((game.laid.torches, game.flown_from.len()), (6, flights), "{err}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_laid_cast_that_fails_says_why() {
        for (fails, why, within_s) in [
            (Some("stopped"), "the game stopped the charge", 8.0),
            (Some("broke"), "cast landing failed for SYS-B", 26.0),
            (None, "the game laid 1 of 3 Torches", 3.0),
        ] {
            let mut game = ship();
            game.laid.fails = fails;
            if fails.is_none() {
                game.laid.lays = 1;
            }
            let err = cast(&mut game, NEXT, &[], &options()).await.unwrap_err();
            assert!(format!("{err:#}").contains(why), "{err:#}");
            assert_eq!((game.laid.laid.len(), game.aborts), (1, usize::from(fails.is_none())), "{why}");
            assert!(game.time_s - game.laid.laid[0].0 < within_s, "{why} at {:.1} s", game.time_s);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_laid_cast_within_the_system_takes_neither_fuel_nor_a_way_back() {
        let there = [2.0e12, 0.0, 1.0e12];
        let to = (None, Some(there));
        let mut options = options();
        Arc::make_mut(&mut options.overlay).fuel.home_system_id = Some(30_000_001);
        let mut game = ship();
        (game.laid.scatter_m, game.fuel_kg, game.laid.torches) = (104_000.0, 0.0, 3);
        game.velocity = [0.0, 0.0, 70.0];
        cast(&mut game, to, &[], &options).await.unwrap();
        assert_eq!((game.position, game.laid.torches), (there, 0));
        assert!(game.laid.laid[0].1 < 2.0, "laid at {:.1} m/s", game.laid.laid[0].1);

        // A scatter quoted as a quarter of the way is the whole way in fact.
        let mut game = ship();
        game.laid.scatter_m = 0.25e12;
        let err = cast(&mut game, to, &[], &options).await.unwrap_err();
        assert!(err.to_string().contains("refused"), "{err}");

        let mut game = ship();
        (game.laid.scatter_m, game.locus) = (104_000.0, Some((there, false)));
        let err = cast(&mut game, to, &[], &options).await.unwrap_err();
        assert!(err.to_string().contains(CAUGHT_BY_OTHERS), "{err}");

        let mut game = ship();
        cast(&mut game, (None, Some([2.0e12, 0.0, 9_000.0])), &[], &options).await.unwrap();
        assert_eq!((game.laid.torches, game.flown_from.len()), (6, 1), "near enough to fly");

        let system = Some(30_000_001);
        let trap = AvoidZone { name: "a trap".into(), solar_system_id: system, position: there, radius_m: 1.0e6 };
        Arc::make_mut(&mut options.overlay).avoid_zones.push(trap);
        let mut game = ship();
        game.laid.scatter_m = 104_000.0;
        cast(&mut game, to, &[], &options).await.unwrap_err();
        assert_eq!(game.laid.torches, 6, "laid for a place to stay away from");
    }

    /// What the star map says beyond the edge: SYS-B as from anywhere, and `title` and `size` for the place itself.
    fn map_out_there(args: &Value, title: &str, size: &str) -> Value {
        let is_sys_b = args["system"] == "30000002";
        let (id, title, size) = if is_sys_b { (SYS_B, "SYS-B", "50,000 LS") } else { (BEYOND, title, size) };
        let celestials = if is_sys_b { vec![json!({"kind": "stellar_object"})] } else { Vec::new() };
        json!({"system_id": id, "title": title, "header": [{"text": size}], "celestials": celestials})
    }

    /// Answers the game may give beyond the edge.
    type Answers = fn(&str, &Value) -> Option<Value>;
    const OUT_THERE: [(&str, Answers); 6] = [
        ("nothing at all", |_, _| None),
        ("nothing of the place", |command, args| {
            (command == "get_map_info" && args["system"] == "30000002").then(|| map_out_there(args, "", ""))
        }),
        ("a number and no size", |command, args| match command {
            "get_ship_state" => Some(json!(BEYOND)),
            "get_map_info" => Some(map_out_there(args, "1234567", "PRISTINE")),
            _ => Some(json!({"systems": [{"id": SYS_B, "name": "SYS-B", "stargate_jumps": null}]})),
        }),
        ("a number and a size", |command, args| match command {
            "get_ship_state" => Some(json!(BEYOND)),
            "get_map_info" => Some(map_out_there(args, "1234567", "9,000 LS")),
            _ => Some(json!({"here": {"id": BEYOND}, "systems": [{"id": BEYOND, "stargate_jumps": 0}]})),
        }),
        ("a name and no size", |command, args| match command {
            "get_ship_state" => Some(json!(BEYOND)),
            "get_map_info" => Some(map_out_there(args, "Between the stars", "0 LS")),
            _ => Some(json!({"systems": []})),
        }),
        ("a name and a size", |command, args| match command {
            "get_ship_state" => Some(json!(BEYOND)),
            "get_map_info" => Some(map_out_there(args, "Caustic 1234567", "9,000 LS")),
            _ => Some(json!({"systems": []})),
        }),
    ];

    #[tokio::test(start_paused = true)]
    async fn a_ship_comes_home_from_beyond_the_edge_whatever_the_game_says_there() {
        let out = json!({"do": "laid_cast", "point": FAR_OUT});
        let home = json!({"do": "laid_cast", "system": "30000002", "size_ls": 50_000});
        let steps = parse_mission_str(&format!("[{out}, {home}]")).unwrap();
        for (tag, out_there) in OUT_THERE {
            let mut game = ship();
            (game.laid.out_there, game.laid.scatter_m) = (out_there, 9.9e9);
            let done = run_mission(&mut game, &steps, &options()).await;
            assert!(done.is_ok(), "{tag}: {done:?}");
            let [(out_s, _, Some(FAR_OUT)), (home_s, _, None)] = game.laid.laid[..] else {
                panic!("{tag}: laid {:?}", game.laid.laid);
            };
            assert!(home_s - out_s < 42.0, "{tag}: laid again after {:.1} s", home_s - out_s);
            assert_eq!((game.system_id(), game.laid.torches), (SYS_B, 0), "{tag}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_that_may_leave_the_system_takes_the_torches_for_the_way_back_along() {
        let near_the_edge = [0.0, 0.0, 5.5e12];
        for (point, scatter_m, torches, ends) in [
            (FAR_OUT, 9.9e9, 5, None),
            (FAR_OUT, 9.9e9, 6, Some(BEYOND)),
            (near_the_edge, 104_000.0, 3, Some(SYS_A)),
            (near_the_edge, 0.2e12, 5, None),
            (near_the_edge, 0.2e12, 6, Some(SYS_A)),
        ] {
            let tag = format!("{point:?} with {torches} Torches");
            let mut game = ship();
            (game.laid.scatter_m, game.laid.torches) = (scatter_m, torches);
            let to = (None, Some(point));
            let done = cast(&mut game, to, &[], &options()).await;
            let Some(ends) = ends else {
                let err = done.unwrap_err().to_string();
                assert!(err.contains("beyond the system's edge"), "{tag}: {err}");
                assert_eq!((game.laid.torches, game.system_id()), (torches, SYS_A), "{tag}");
                continue;
            };
            done.unwrap_or_else(|err| panic!("{tag}: {err:#}"));
            assert_eq!((game.laid.torches, game.system_id()), (torches - 3, ends), "{tag}");
        }

        let mut options = options();
        let fuel = &mut Arc::make_mut(&mut options.overlay).fuel;
        (fuel.home_system_id, fuel.per_cast_fuel_kg) = (Some(SYS_A), Some(170.0));
        let mut game = ship();
        (game.laid.scatter_m, game.fuel_kg) = (9.9e9, 800.0);
        let err = cast(&mut game, (None, Some(FAR_OUT)), &[], &options).await.unwrap_err();
        assert!(err.to_string().contains("below bingo floor 880 kg"), "{err}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_map_that_cannot_be_read_for_a_moment_is_no_place_beyond_the_edge() {
        let (map, list) = ("get_map_info", "list_known_systems");
        let (through, by_number) = ((None, Some([1.0e12, 0.0, 0.0])), (Some("30000002"), None));
        for (to, unread, by_gates) in [(through, map, true), (by_number, map, false), (by_number, list, true)] {
            let (mut game, options) = (ship(), options());
            (game.laid.torches, game.laid.scatter_m) = (3, 104_000.0);
            (game.laid.unread, game.laid.by_gates) = (unread, by_gates);
            let size_ls = to.0.map(|_| 50_000.0);
            let mut ctx = ExecContext::new(0.0, &options);
            let done = execute_laid_cast(&mut game, to.0, to.1, size_ls, &[], false, None, &mut ctx).await;
            let err = format!("{:#}", done.unwrap_err());
            assert!(err.contains("has not loaded yet"), "{unread}: {err}");
            assert_eq!(game.laid.torches, 3, "{unread}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_step_that_runs_again_beyond_the_edge_lays_nothing_more() {
        // A place with a name and a size is a system, in which the ship may have been sent to a point.
        for (tag, out_there) in &OUT_THERE[..5] {
            let mut game = ship();
            (game.laid.out_there, game.laid.scatter_m, game.laid.torches) = (*out_there, 9.9e9, 9);
            for already_there in [Value::Null, json!(true)] {
                let done = cast(&mut game, (None, Some(FAR_OUT)), &[], &options()).await.unwrap();
                assert_eq!((&done["already_there"], game.laid.torches), (&already_there, 6), "{tag}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_step_that_runs_again_waits_for_the_cast_it_laid_before() {
        for later_s in [2.0, 24.0] {
            let mut game = ship();
            game.laid.visited = false;
            game.call("deploy_cast", json!({"target_id": 30_000_002})).await.unwrap();
            game.pass(later_s).await;
            cast(&mut game, NEXT, &[], &options()).await.unwrap();
            assert_eq!((game.laid.laid.len(), game.jump_stage()), (1, 4), "after {later_s} s");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_lost_connection_ends_the_step_and_not_the_cast() {
        let mut game = ship();
        game.lost_s = 10.0;
        let err = cast(&mut game, NEXT, &[], &options()).await.unwrap_err();
        assert!(format!("{err:#}").contains("No character is in session"), "{err:#}");
        assert!(game.time_s < 12.0, "after {:.1} s", game.time_s);
        assert_eq!(game.aborts, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn a_laid_cast_lowers_the_shield_when_safe_and_refuses_without_laying_torches_when_a_player_is_outside() {
        // 1. Safe space with Displacement Shield raised: lowers shield, then lays Torches and jumps.
        let mut game = ship();
        game.shield = Some(crate::exec::leap_game::Shield::up());
        cast(&mut game, NEXT, &[], &options()).await.unwrap();
        assert!(!game.is_shielded(), "shield must be lowered before laying torches");
        assert_eq!((game.system_id(), game.laid.torches), (SYS_B, 3));

        // 2. Dangerous group outside while shielded: refuses via execute_shield without lowering the
        // shield or wasting Torches.
        let mut guarded = ship();
        guarded.shield = Some(crate::exec::leap_game::Shield::up());
        let beside = ghost_world::shapes::add(guarded.position, [0.0, 0.0, 5_000.0]);
        guarded.players = vec![("Raider", beside, [0.0; 3])];
        let err = cast(&mut guarded, NEXT, &[], &options()).await.unwrap_err();
        assert!(format!("{err:#}").contains("the shield stays up"), "{err:#}");
        assert!(guarded.is_shielded(), "shield must stay up when a threat is outside");
        assert_eq!(guarded.laid.torches, 6, "no torches may be laid while shielded");
    }

    #[tokio::test(start_paused = true)]
    async fn laid_cast_beside_parked_lowers_shield_past_stationary_ship_and_refuses_moving_or_locking_ship() {
        // 1. Stationary non-attacking player at 5.5 km (> 5 km floor) would normally hold the shield up;
        // with beside_parked=true it lowers the shield and casts cleanly.
        let mut game = ship();
        game.shield = Some(crate::exec::leap_game::Shield::up());
        let parked_pos = ghost_world::shapes::add(game.position, [0.0, 0.0, 5_500.0]);
        game.players = vec![("Parked", parked_pos, [0.0; 3])];
        let mut opts = options();
        opts.limits.beside_parked = true;
        cast(&mut game, NEXT, &[], &opts).await.unwrap();
        assert!(!game.is_shielded(), "shield must drop when beside_parked=true and player is stationary");
        assert_eq!((game.system_id(), game.laid.torches), (SYS_B, 3));

        // 2. Moving player (50 m/s) at 5.5 km STILL refuses even with beside_parked=true.
        let mut moving = ship();
        moving.shield = Some(crate::exec::leap_game::Shield::up());
        let moving_pos = ghost_world::shapes::add(moving.position, [0.0, 0.0, 5_500.0]);
        moving.players = vec![("Mover", moving_pos, [0.0, 0.0, -50.0])];
        let err = cast(&mut moving, NEXT, &[], &opts).await.unwrap_err();
        assert!(format!("{err:#}").contains("the shield stays up"), "{err:#}");
        assert!(moving.is_shielded(), "shield must stay up when player is moving");
        assert_eq!(moving.laid.torches, 6);

        // 3. Locking/attacking player STILL refuses even with beside_parked=true.
        let mut locked = ship();
        locked.shield = Some(crate::exec::leap_game::Shield::up());
        let locked_pos = ghost_world::shapes::add(locked.position, [0.0, 0.0, 15_000.0]);
        locked.players = vec![("Locker", locked_pos, [0.0; 3])];
        locked.attackers = vec!["Locker"];
        let err = cast(&mut locked, NEXT, &[], &opts).await.unwrap_err();
        assert!(locked.is_shielded(), "shield must stay up when player attacks/locks: {err:#}");
        assert_eq!(locked.laid.torches, 6);

        // 4. JSON missions with beside_parked pass lint_single_order (usable over comms fly).
        let text = r#"{"name": "Breakout", "steps": [{"do": "shield", "up": false, "beside_parked": true}, {"do": "laid_cast", "system": "30000002", "beside_parked": true}]}"#;
        let doc = crate::mission::parse_mission_doc_str(text).unwrap();
        let lint = crate::lint::lint_single_order(&doc);
        assert!(!lint.has_errors(), "comms single-order lint must accept beside_parked: {:?}", lint.diagnostics);
    }

    #[tokio::test(start_paused = true)]
    async fn laid_cast_allows_one_way_or_known_gate_route_to_home_without_return_to_origin() {
        // Destination has no Stargate route back to origin and return chance to origin is < 99%.
        let setup = || {
            let mut game = ship();
            game.laid.torches = 8; // 5 left after laying 3
            game.laid.by_gates = false;
            game
        };

        // 1. Default (one_way = false, no home gate route): refused when return chance < 99%.
        let opts0 = options();
        let mut refused = setup();
        let mut ctx = ExecContext::new(0.0, &opts0);
        let err = execute_laid_cast(&mut refused, NEXT.0, NEXT.1, None, &[], false, None, &mut ctx)
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("no way back is known"), "{err:#}");

        // 2. one_way = true: passes cleanly without requiring a way back to origin.
        let mut one_way_game = setup();
        let mut ctx = ExecContext::new(0.0, &opts0);
        execute_laid_cast(&mut one_way_game, NEXT.0, NEXT.1, None, &[], true, None, &mut ctx)
            .await
            .unwrap();
        assert_eq!((one_way_game.system_id(), one_way_game.laid.torches), (SYS_B, 5));

        // 3. Known Stargate route from destination (SYS_B) to home_system_id in Atlas: passes
        // automatically even with one_way = false.
        let mut via_home = setup();
        let mut opts = options();
        let home_id = 30_000_099;
        let mut overlay = (*opts.overlay).clone();
        overlay.fuel.home_system_id = Some(home_id);
        opts.overlay = std::sync::Arc::new(overlay);
        let mut atlas = ghost_world::Atlas::default();
        atlas.record_gate_link(SYS_B, Some("SYS-B"), home_id, Some("HOME"), 1_000);
        opts.atlas = Some(atlas);
        let mut ctx = ExecContext::new(0.0, &opts);
        execute_laid_cast(&mut via_home, NEXT.0, NEXT.1, None, &[], false, None, &mut ctx)
            .await
            .unwrap();
        assert_eq!((via_home.system_id(), via_home.laid.torches), (SYS_B, 5));

        // 4. JSON round-trip + comms single-order lint accept `one_way`.
        let text = r#"{"name": "Onward", "steps": [{"do": "laid_cast", "system": "30000002", "along": ["Partner"], "one_way": true}]}"#;
        let doc = crate::mission::parse_mission_doc_str(text).unwrap();
        let lint = crate::lint::lint_single_order(&doc);
        assert!(!lint.has_errors(), "single-order lint must accept one_way: {:?}", lint.diagnostics);
    }

    #[tokio::test]
    async fn laid_cast_refuses_oversized_touching_passenger_before_laying_torches() {
        // 1. Large passenger at gap=6.9 m (centre=72.7 m, own=27.1 m -> target_r=38.7 m, far_edge=111.4 m)
        //    and touching at full centre separation (centre=65.8 m, far_edge=104.5 m) are both refused before
        //    laying Torches because they extend past the ~82 m standard 3-Torch field.
        for (centre_m, gap_m, expected_edge) in [(65.8, 0.0, "104 m"), (72.7, 6.9, "111 m")] {
            let mut client = gmind_client::MockClient::new();
            client.set_default("get_ship_state", json!({"ball_id": "10", "ship_item_id": 100, "radius": 27.1}));
            client.set_default(
                "get_direction",
                json!({"centre_distance": centre_m, "distance": gap_m, "direction": [1.0, 0.0, 0.0]}),
            );
            let beside = vec![json!({
                "ball_id": "20",
                "name": "WidePassenger",
                "npc": false,
                "distance": gap_m,
            })];
            let err = check_along_fits_ring(&mut client, "SYS-B", &["WidePassenger".into()], &beside)
                .await
                .unwrap_err()
                .to_string();
            assert!(err.contains("refused before laying Torches"), "{err}");
            assert!(err.contains(expected_edge) || err.contains("105 m"), "{err}");
            assert!(!client.history().iter().any(|c| c.command == "deploy_cast"));
        }

        // 2. Same large passenger tucked close at gap=0 (centre=50.9 m, own=27.1 m -> far_edge=74.7 m <= 82 m)
        //    fits inside the ~82 m standard 3-Torch field and must be allowed (not falsely refused).
        let mut carried = gmind_client::MockClient::new();
        carried.set_default("get_ship_state", json!({"ball_id": "10", "ship_item_id": 100, "radius": 27.1}));
        carried.set_default(
            "get_direction",
            json!({"centre_distance": 50.9, "distance": 0.0, "direction": [1.0, 0.0, 0.0]}),
        );
        let close = vec![json!({"ball_id": "20", "name": "WidePassenger", "npc": false, "distance": 0.0})];
        assert!(
            !check_along_fits_ring(&mut carried, "SYS-B", &["WidePassenger".into()], &close)
                .await
                .unwrap()
        );

        // 3. Small 8 m passenger at 43.9 m surface gap from a 28.3 m carrier (centre=80.2 m, far_edge=88.2 m)
        //    extends outside the ~82 m field and is refused before laying Torches.
        let mut edge = gmind_client::MockClient::new();
        edge.set_default("get_ship_state", json!({"ball_id": "10", "ship_item_id": 100, "radius": 28.3}));
        edge.set_default(
            "get_direction",
            json!({"centre_distance": 80.2, "distance": 43.9, "direction": [1.0, 0.0, 0.0]}),
        );
        let barge = vec![json!({"ball_id": "22", "name": "SmallHull", "npc": false, "distance": 43.9})];
        let err_edge = check_along_fits_ring(&mut edge, "SYS-B", &["SmallHull".into()], &barge)
            .await
            .unwrap_err()
            .to_string();
        assert!(err_edge.contains("refused before laying Torches"), "{err_edge}");
        assert!(err_edge.contains("88 m"), "{err_edge}");

        // 4. Berthed passenger bypasses free-floating ring check (including string ship_item_id).
        let mut client = gmind_client::MockClient::new();
        client.set_default("get_ship_state", json!({"ball_id": "10", "ship_item_id": 100, "radius": 27.1}));
        client.set_default(
            "get_direction",
            json!({"centre_distance": 65.8, "distance": 0.0, "direction": [1.0, 0.0, 0.0]}),
        );
        let berthed = vec![json!({
            "ball_id": "20",
            "name": "WidePassenger",
            "npc": false,
            "distance": 0.0,
            "berth_host_id": "100",
        })];
        assert!(
            check_along_fits_ring(&mut client, "SYS-B", &["WidePassenger".into()], &berthed)
                .await
                .unwrap()
        );

        // 5. Small passenger tucked close to a concave carrier (centre=26 m, distance=0, own_radius=28.3 m)
        //    must not have target_radius inflated to 26 m.
        let mut tucked = gmind_client::MockClient::new();
        tucked.set_default("get_ship_state", json!({"ball_id": "10", "ship_item_id": "100", "radius": 28.3}));
        tucked.set_default(
            "get_direction",
            json!({"centre_distance": 26.0, "distance": 0.0, "direction": [1.0, 0.0, 0.0]}),
        );
        let small = vec![json!({"ball_id": "21", "name": "Pod", "npc": false, "distance": 0.0})];
        assert!(
            !check_along_fits_ring(&mut tucked, "SYS-B", &["Pod".into()], &small)
                .await
                .unwrap()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn laid_cast_comes_down_aborts_uncounted_charge_only_when_positive_and_abortable() {
        let goal = Goal { label: "SYS-B".into(), to: Place::System { id: SYS_B, size_m: Some(1.0e12) } };
        let opts = RunOptions { poll_interval: Duration::from_secs(1), ..RunOptions::default() };
        let along = vec!["Partner".to_owned()];

        let make_client = |phase: &str, payload_kg: f64, abort_ok: bool| {
            let mut c = gmind_client::MockClient::new();
            crate::runner::tests::seed_safe_space(&mut c);
            c.set_default(
                "get_ship_stats",
                json!({"sections": [{"stats": [{"label": "Mass", "value": 4_000_000.0}]}]}),
            );
            // 1 initial snapshot poll + enough charging polls (comes_down + watch_cast) to pass LAID_WEIGH_WAIT before landing.
            for _ in 0..16 {
                c.push_reply(
                    "get_ship_state",
                    json!({"ball_id": "10", "solar_system_id": SYS_A, "position": HERE, "speed": 0.0}),
                );
            }
            c.set_default(
                "get_ship_state",
                json!({"ball_id": "99", "solar_system_id": SYS_B, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
            );
            c.set_default(
                "get_cast_status",
                json!({
                    "charging": true,
                    "phase": {"name": phase, "left_s": 5.0},
                    "plot": {"quote": {"payload_kg": payload_kg}}
                }),
            );
            if abort_ok {
                c.set_default("cast_abort", json!({"aborted": true}));
            } else {
                c.push_error(
                    "cast_abort",
                    gmind_client::GameError::new(-32000, "game_error", "too late to abort"),
                );
            }
            c
        };

        // Wrapper client that advances the paused tokio clock on wait_event.
        struct ClockMock(gmind_client::MockClient);
        impl gmind_client::GhostClient for ClockMock {
            type Beside = Self;
            async fn beside(&self) -> Result<Self> {
                bail!("ClockMock has one connection")
            }
            fn holds_lease(&self) -> bool {
                self.0.holds_lease()
            }
            async fn try_claim(&mut self, id: &str, ttl: u32) -> Result<Value> {
                self.0.try_claim(id, ttl).await
            }
            async fn release(&mut self) -> Result<()> {
                self.0.release().await
            }
            fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
                self.0.kept()
            }
            fn since_landing(&self) -> Option<Duration> {
                self.0.since_landing()
            }
            fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>> {
                self.0.recent_events(name, within)
            }
            fn set_harmless(&self, ships: std::collections::HashSet<String>) {
                self.0.set_harmless(ships);
            }
            fn is_in_front(&self) -> Option<bool> {
                self.0.is_in_front()
            }
            async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
                self.0.call(command, arguments).await
            }
            async fn wait_event(&mut self, events: &[&str], timeout: Duration) -> Result<Option<Value>> {
                tokio::time::advance(timeout).await;
                self.0.wait_event(events, timeout).await
            }
        }

        // 1. Positive uncounted payload_kg during "charge" -> aborts cleanly before jump.
        let mut cm1 = ClockMock(make_client("charge", 3_950_000.0, true));
        let from1 = crate::safety::read_safety_snapshot(&mut cm1, &opts.limits).await.unwrap();
        let mut ctx1 = ExecContext::new(0.0, &opts);
        let err1 = comes_down(&mut cm1, &goal, &from1, &Value::Null, 20, &along, true, None, &mut ctx1)
            .await
            .unwrap_err()
            .to_string();
        assert!(err1.contains("aborted before jump") && err1.contains("3950000"), "{err1}");
        assert!(cm1.0.history().iter().any(|c| c.command == "cast_abort"));

        // 2. payload_kg == 0.0 (unpopulated) during "charge" -> must NOT abort, lands cleanly.
        let mut cm2 = ClockMock(make_client("charge", 0.0, true));
        let from2 = crate::safety::read_safety_snapshot(&mut cm2, &opts.limits).await.unwrap();
        let mut ctx2 = ExecContext::new(0.0, &opts);
        assert!(comes_down(&mut cm2, &goal, &from2, &Value::Null, 20, &along, true, None, &mut ctx2).await.unwrap());
        assert!(!cm2.0.history().iter().any(|c| c.command == "cast_abort"));

        // 3. phase == "formation" -> must NOT call cast_abort, lands cleanly.
        let mut cm3 = ClockMock(make_client("formation", 3_950_000.0, true));
        let from3 = crate::safety::read_safety_snapshot(&mut cm3, &opts.limits).await.unwrap();
        let mut ctx3 = ExecContext::new(0.0, &opts);
        assert!(comes_down(&mut cm3, &goal, &from3, &Value::Null, 20, &along, true, None, &mut ctx3).await.unwrap());
        assert!(!cm3.0.history().iter().any(|c| c.command == "cast_abort"));

        // 4. cast_abort fails during "charge" -> does NOT falsely report aborted, finishes tracking jump.
        let mut cm4 = ClockMock(make_client("charge", 3_950_000.0, false));
        let from4 = crate::safety::read_safety_snapshot(&mut cm4, &opts.limits).await.unwrap();
        let mut ctx4 = ExecContext::new(0.0, &opts);
        assert!(comes_down(&mut cm4, &goal, &from4, &Value::Null, 20, &along, true, None, &mut ctx4).await.unwrap());
        assert_eq!(cm4.0.history().iter().filter(|c| c.command == "cast_abort").count(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn laid_cast_min_chance_requires_spare_torches_and_recovers_after_miss_from_beyond() {
        // SYS-B default size in LeapGame is 50,000 LS (~1.499e13 m). Pick scatter giving ~75% chance.
        let size_m = 50_000.0 * LIGHT_SECOND_M;
        let scatter_75 = size_m * 0.212;
        let c = laid_cast_chance(size_m, scatter_75);
        assert!(c > 0.70 && c < 0.80, "expected ~75% chance, got {c:.3}");

        // 1. Default (min_chance = None) still refuses a ~75% throw before laying Torches.
        let opts = options();
        let mut default_game = ship();
        default_game.laid.scatter_m = scatter_75;
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_laid_cast(&mut default_game, NEXT.0, None, None, &[], true, None, &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("quoted landing spread"), "{err}");
        assert_eq!(default_game.laid.torches, 6);

        // 2. Lowered min_chance=0.65 with only 3 Torches (0 spare) refuses before laying Torches.
        let mut no_spare = ship();
        no_spare.laid.torches = 3;
        no_spare.laid.scatter_m = scatter_75;
        let mut ctx = ExecContext::new(0.0, &opts);
        let err_spare = execute_laid_cast(&mut no_spare, NEXT.0, None, None, &[], true, Some(0.65), &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err_spare.contains("3 spare Cast Torches"), "{err_spare}");
        assert_eq!(no_spare.laid.torches, 3);

        // 2b. Non-one_way without a gate route back cannot double-count the 3 miss-recovery Torches
        //     as return Torches (6 total leaves 0 for way back after reserving 3 spare for a miss).
        let mut two_way = ship();
        two_way.laid.torches = 6;
        two_way.laid.by_gates = false;
        two_way.laid.scatter_m = scatter_75;
        let mut ctx = ExecContext::new(0.0, &opts);
        let err_back = execute_laid_cast(&mut two_way, NEXT.0, None, None, &[], false, Some(0.65), &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err_back.contains("no way back is known"), "{err_back}");
        assert_eq!(two_way.laid.torches, 6);

        // 3. Lowered min_chance=0.65 with 6 Torches (3 spare) and one_way lays Torches; when Throw 1
        //    misses into BEYOND (between stars), Throw 2 from BEYOND with the remaining 3 Torches
        //    lands in SYS-B even when get_map_info is unavailable there (atlas resolves the system name).
        let mut opts_with_atlas = options();
        let mut atlas = ghost_world::atlas::Atlas::default();
        atlas.system_mut(SYS_B).system_name = "SYS-B".into();
        opts_with_atlas.atlas = Some(atlas);

        let mut miss_then_hit = ship();
        miss_then_hit.laid.torches = 6;
        miss_then_hit.laid.by_gates = false;
        miss_then_hit.laid.out_there = OUT_THERE[0].1;
        miss_then_hit.laid.scatter_m = scatter_75;
        miss_then_hit.laid.misses = 1;
        let mut ctx = ExecContext::new(0.0, &opts_with_atlas);
        let err_miss = execute_laid_cast(
            &mut miss_then_hit,
            NEXT.0,
            None,
            Some(50_000.0),
            &[],
            true,
            Some(0.65),
            &mut ctx,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err_miss.contains("missed: the ship came down elsewhere"), "{err_miss}");
        assert_eq!(miss_then_hit.system_id(), BEYOND);
        assert_eq!(miss_then_hit.laid.torches, 3);

        // Follow-up short cast from BEYOND (0.001 ly out -> small scatter, ~100% chance) works with
        // the 3 remaining Torches (0 spare left after Throw 2) and lands cleanly in SYS-B.
        miss_then_hit.laid.misses = 0;
        miss_then_hit.laid.scatter_m = 100_000.0;
        let mut ctx2 = ExecContext::new(0.0, &opts_with_atlas);
        let done = execute_laid_cast(
            &mut miss_then_hit,
            NEXT.0,
            None,
            Some(50_000.0),
            &[],
            false,
            Some(0.65),
            &mut ctx2,
        )
        .await
        .expect("follow-up laid_cast from between stars must succeed with the 3 spare Torches");
        assert_eq!(miss_then_hit.system_id(), SYS_B);
        assert_eq!(done["torches_left"], json!(0.0));

        // 4. JSON round-trip + lint accept valid min_chance and reject out-of-range.
        let text = r#"{"name": "Far", "steps": [{"do": "laid_cast", "system": "SYS-B", "size_ls": 50000.0, "one_way": true, "min_chance": 0.65}]}"#;
        let doc = crate::mission::parse_mission_doc_str(text).unwrap();
        let lint = crate::lint::lint_single_order(&doc);
        assert!(!lint.has_errors(), "valid min_chance must pass lint: {:?}", lint.diagnostics);

        let bad_text = r#"{"name": "Bad", "steps": [{"do": "laid_cast", "system": "SYS-B", "min_chance": 0.0}]}"#;
        let bad_doc = crate::mission::parse_mission_doc_str(bad_text).unwrap();
        let bad_lint = crate::lint::lint_single_order(&bad_doc);
        assert!(
            bad_lint.diagnostics.iter().any(|d| d.code == "laid_cast_min_chance"),
            "{:?}",
            bad_lint.diagnostics
        );
    }

    #[tokio::test(start_paused = true)]
    async fn laid_cast_refuses_in_caustic_quote_and_flags_same_system_landing() {
        // 1. After missing into a 50,000 LS (~1.5e13 m) Caustic cell, if the game quotes the
        //    destination system at 1.2e13 m (inside the Caustic's 2.5-size edge), ready_to_lay
        //    must refuse BEFORE laying any Torches so the ship keeps its remaining Torches to leave.
        let mut game = ship();
        game.laid.torches = 15;
        game.laid.by_gates = false;
        game.laid.misses = 1;
        game.laid.scatter_m = 50_000.0 * LIGHT_SECOND_M * 0.212;
        game.laid.out_there = |command, args| match command {
            "get_ship_state" => Some(json!(BEYOND)),
            "get_map_info" if args["system"] == "" => Some(json!({
                "system_id": BEYOND,
                "title": "Caustic 1234567",
                "header": [{"text": "PRISTINE"}, {"text": "50,000 LS"}],
                "celestials": []
            })),
            "get_map_info" if args["system"] == "SYS-B" => Some(json!({
                "system_id": SYS_B,
                "title": "SYS-B",
                "header": [{"text": "PRISTINE"}, {"text": "32,000 LS"}],
                "celestials": []
            })),
            _ => Some(json!({"systems": []})),
        };
        let opts = options();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err1 = execute_laid_cast(&mut game, NEXT.0, None, Some(32_000.0), &[], true, Some(0.70), &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err1.contains("missed: the ship came down elsewhere"), "{err1}");
        assert_eq!(game.system_id(), BEYOND);
        assert_eq!(game.laid.torches, 12);

        // Now in BEYOND at [1.2e12, 5.0e11, 0] (~1.3e12 m from Caustic origin), game quotes
        // SYS-B at 1.2e13 m (within Caustic 50,000 LS cell -> 2.5 * 1.5e13 m edge). Must refuse
        // without spending any of the 12 Torches.
        game.position = [1.2e12, 5.0e11, 0.0];
        game.laid.misses = 0;
        game.laid.scatter_m = 600_000.0;
        game.laid.distance_m = Some(1.2e13);
        let mut ctx2 = ExecContext::new(0.0, &opts);
        let err2 = execute_laid_cast(&mut game, NEXT.0, None, Some(32_000.0), &[], true, Some(0.70), &mut ctx2)
            .await
            .unwrap_err()
            .to_string();
        assert!(err2.contains("would stay inside the current"), "{err2}");
        assert_eq!(game.laid.torches, 12, "must not spend Torches on an in-Caustic quote");

        // Even if get_map_info returns no Caustic size, a quote within one target-system radius
        // (1.1e12 m <= 32,000 LS = 9.6e12 m) is still refused before laying Torches.
        game.laid.out_there = OUT_THERE[0].1;
        game.laid.distance_m = Some(1.1e12);
        let mut opts_atlas = options();
        let mut atlas = ghost_world::atlas::Atlas::default();
        atlas.system_mut(SYS_B).system_name = "SYS-B".into();
        opts_atlas.atlas = Some(atlas);
        let mut ctx3 = ExecContext::new(0.0, &opts_atlas);
        let err3 = execute_laid_cast(&mut game, NEXT.0, None, Some(32_000.0), &[], true, Some(0.70), &mut ctx3)
            .await
            .unwrap_err()
            .to_string();
        assert!(err3.contains("would stay inside the current"), "{err3}");
        assert_eq!(game.laid.torches, 12);

        // 2. If a cast to another system nonetheless lands back in the exact same solar_system_id
        //    (e.g. game server kept transit within_system=true), comes_down reports the fatal
        //    "stayed in system" error instead of generic miss so Session never repeats it.
        let mut mock = gmind_client::MockClient::new();
        crate::runner::tests::seed_safe_space(&mut mock);
        mock.push_reply(
            "get_ship_state",
            json!({
                "in_space": true,
                "solar_system_id": BEYOND,
                "ball_id": "ship-101",
                "position": [1.2e12, 5.0e11, 0.0],
                "velocity": [0.0, 0.0, 0.0],
                "speed": 0.0
            }),
        );
        mock.set_default(
            "get_ship_state",
            json!({
                "in_space": true,
                "solar_system_id": BEYOND,
                "ball_id": "ship-101",
                "position": [-3.0e12, 1.0e13, 4.0e12],
                "velocity": [0.0, 0.0, 0.0],
                "speed": 0.0
            }),
        );
        mock.set_default(
            "get_cast_status",
            json!({
                "plotted": false,
                "charging": false,
                "phase": {"name": "landing", "left_s": 0.0, "within_system": true},
                "arrival": {"outcome": "arrived", "solar_system_id": SYS_B}
            }),
        );
        let from = crate::safety::read_safety_snapshot(&mut mock, &opts.limits).await.unwrap();
        let goal = Goal { label: "SYS-B".into(), to: Place::System { id: SYS_B, size_m: Some(9.6e12) } };
        let mut ctx4 = ExecContext::new(0.0, &opts);
        let err_same = comes_down(&mut mock, &goal, &from, &Value::Null, 5, &[], false, None, &mut ctx4)
            .await
            .unwrap_err()
            .to_string();
        assert!(err_same.contains("stayed in system"), "{err_same}");
    }

    #[tokio::test(start_paused = true)]
    async fn laid_cast_waits_for_active_landing_left_s_and_fails_immediately_on_fizzle() {
        // 1. wait_for_landing_done polls while phase.name == "landing" && phase.left_s > 0.0,
        //    and returns once left_s drops to 0.0 (idle steady state).
        let mut mock = gmind_client::MockClient::new();
        crate::runner::tests::seed_safe_space(&mut mock);
        mock.push_reply(
            "get_cast_status",
            json!({"charging": false, "phase": {"name": "landing", "left_s": 2.8, "within_system": false}}),
        );
        mock.push_reply(
            "get_cast_status",
            json!({"charging": false, "phase": {"name": "landing", "left_s": 0.6, "within_system": false}}),
        );
        mock.set_default(
            "get_cast_status",
            json!({"charging": false, "phase": {"name": "landing", "left_s": 0.0, "within_system": false}}),
        );
        let opts = RunOptions { poll_interval: Duration::from_secs(1), ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        wait_for_landing_done(&mut mock, &mut ctx).await.unwrap();
        let status_polls = mock
            .history()
            .iter()
            .filter(|c| c.command == "get_cast_status")
            .count();
        assert_eq!(status_polls, 3, "must wait until landing left_s hits 0.0, got {status_polls}");

        // 2. When left_s is already 0.0 (idle steady state), wait_for_landing_done returns in 1 poll.
        let mut idle = gmind_client::MockClient::new();
        crate::runner::tests::seed_safe_space(&mut idle);
        idle.set_default(
            "get_cast_status",
            json!({"charging": false, "phase": {"name": "landing", "left_s": 0.0, "within_system": false}}),
        );
        let mut ctx_idle = ExecContext::new(0.0, &opts);
        wait_for_landing_done(&mut idle, &mut ctx_idle).await.unwrap();
        let idle_polls = idle
            .history()
            .iter()
            .filter(|c| c.command == "get_cast_status")
            .count();
        assert_eq!(idle_polls, 1, "steady-state left_s == 0.0 must not block");

        // 3. comes_down fails immediately when a Cast Torch formation fizzle game_message arrives,
        //    instead of polling for minutes on charging=false + phase=landing left_s=0.0.
        struct FizzleMock {
            inner: gmind_client::MockClient,
            fizzle: &'static str,
        }
        impl GhostClient for FizzleMock {
            type Beside = gmind_client::MockClient;
            async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
                self.inner.call(command, arguments).await
            }
            async fn beside(&self) -> Result<Self::Beside> {
                self.inner.beside().await
            }
            fn holds_lease(&self) -> bool { true }
            async fn try_claim(&mut self, id: &str, ttl: u32) -> Result<Value> {
                self.inner.try_claim(id, ttl).await
            }
            async fn release(&mut self) -> Result<()> { self.inner.release().await }
            async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
                self.inner.wait_event(names, timeout).await
            }
            fn recent_events(&self, name: &str, _within: Duration) -> Option<Vec<Value>> {
                if name == "game_message" {
                    Some(vec![json!({"payload": {"kind": "notify", "text": self.fizzle}})])
                } else {
                    Some(Vec::new())
                }
            }
            fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> { None }
            fn since_landing(&self) -> Option<Duration> { None }
            fn set_harmless(&self, _: std::collections::HashSet<String>) {}
            fn is_in_front(&self) -> Option<bool> { None }
        }

        let mut inner = gmind_client::MockClient::new();
        crate::runner::tests::seed_safe_space(&mut inner);
        inner.set_default(
            "get_ship_state",
            json!({
                "in_space": true,
                "solar_system_id": BEYOND,
                "ball_id": "ship-202",
                "position": [1.0e12, 0.0, 0.0],
                "velocity": [0.0, 0.0, 0.0],
                "speed": 0.0
            }),
        );
        inner.set_default(
            "get_cast_status",
            json!({
                "plotted": false,
                "charging": false,
                "phase": {"name": "landing", "left_s": 0.0, "within_system": false},
                "arrival": {"outcome": "arrived", "solar_system_id": SYS_A}
            }),
        );
        let mut fm = FizzleMock {
            inner,
            fizzle: "The Cast Torch formation fizzled: This ship is still landing from its last cast",
        };
        let from = crate::safety::read_safety_snapshot(&mut fm, &opts.limits).await.unwrap();
        let goal = Goal { label: "SYS-B".into(), to: Place::System { id: SYS_B, size_m: Some(9.6e12) } };
        let mut ctx_f = ExecContext::new(0.0, &opts);
        let err = comes_down(&mut fm, &goal, &from, &Value::Null, 200, &[], false, Some(Instant::now()), &mut ctx_f)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("fizzled") && err.contains("still landing"), "{err}");
        let status_calls = fm
            .inner
            .history()
            .iter()
            .filter(|c| c.command == "get_cast_status")
            .count();
        assert_eq!(status_calls, 0, "fizzle must abort before entering get_cast_status wait loop");
    }

    #[tokio::test(start_paused = true)]
    async fn laid_cast_refuses_point_predicted_above_800k_by_atlas_before_laying_torches() {
        let mut atlas = ghost_world::Atlas::default();
        let sys = atlas.system_mut(100);
        sys.record_stars(&[[0.0, 0.0, 0.0]], 1_000);
        sys.frostline_m = Some(1.0e11);

        let mut client = gmind_client::MockClient::new();
        crate::runner::tests::seed_safe_space(&mut client);
        client.set_default(
            "get_ship_state",
            json!({
                "in_space": true,
                "solar_system_id": 100,
                "ball_id": "self",
                "position": [1.0e11, 0.0, 0.0],
                "velocity": [0.0, 0.0, 0.0],
                "speed": 0.0
            }),
        );
        client.set_default("get_temperature", json!({"external": 15.0, "internal": 60.0, "overheat_at": 500.0}));
        client.set_default(
            "get_map_info",
            json!({
                "system_id": 100,
                "title": "TEST-SYS",
                "header": [{"text": "1000 LS"}],
                "celestials": [{"name": "Star"}]
            }),
        );
        client.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 1, "type_name": "Cast Torch", "quantity": 6.0}]}),
        );
        client.set_default(
            "get_cast_status",
            json!({"plotted": false, "charging": false, "arrival": {}}),
        );
        client.set_default(
            "get_cast_quote",
            json!({
                "castable": true,
                "arrival": 1.0,
                "landing_spread": 2.0e8,
                "distance": 9.855e10,
                "temperature_k": 60.0,
                "heat_k": 90.0,
                "heat_limit_k": 800.0
            }),
        );

        let opts = RunOptions {
            atlas: Some(atlas),
            ..RunOptions::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_laid_cast(
            &mut client,
            None,
            Some([1.45e9, 0.0, 0.0]),
            None,
            &[],
            true,
            None,
            &mut ctx,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("extreme star heat"),
            "expected star-heat refusal before laying torches, got: {err}"
        );
        assert!(
            client.history().iter().all(|c| c.command != "deploy_cast"),
            "must never deploy Cast Torches into star heat"
        );
    }
}
