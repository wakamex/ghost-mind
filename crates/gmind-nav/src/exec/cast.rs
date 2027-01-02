//! Casting: the plot and the turn onto its line, the commit, the landing, and the ways round what blocks the line.

use crate::daemon::{LIGHT_SECOND_M, LIGHT_YEAR_M, OnlyWaits};
use crate::exec::ExecContext;
use crate::exec::dock::{FuelWanted, execute_refuel};
use crate::exec::escape::{Interrupted, break_off};
use crate::exec::gate::{
    check_destination_star_and_heat, check_signals, check_step_snapshot, pending_signal,
    resolve_system_star_thermal, verify_snapshot,
};
use crate::exec::laid_cast::{
    BESIDE_M, TOO_NEAR, distance_m, has_come_along, keeps_away, missing, name_of, ships_near, too_near, unnamed,
};
use crate::exec::leap::{COASTED_MPS, LONGEST_LOOK_M, tau_s};
use crate::exec::nav::{
    ASIDE_GAP_M, FLIGHTS_ASIDE, NoWay, fly_aside, fly_away, square_to, travel_point_multihop,
};
use crate::exec::outside::leave_structure_for_cast;
use crate::exec::pace::{FIRST_OBJECT, Patience, SOON, Trend, due_in, up_to, wait_for};
use crate::exec::shell::look_after;
use crate::exec::route::coast_down;
use crate::exec::unseen::{
    SEEN, goes_home, leads_home, leave_hidden_base, lose_others, note_unidentified_signatures,
};
use crate::exec::own_objects;
use gmind_spec::run_options::DEFAULT_CAST_OVER_M;
use crate::fuel::{
    BINGO_FUEL, check_bingo_fuel_for_cast, compute_fuel_headroom, detached_fuel_kg, fuel_by_tank,
};
use crate::group_fire::chance_to_die_by;
use crate::guard::{cast_to_cold_space, evaluate_guard_chain};
use crate::resolve::{add, count_cargo_qty, norm, normalize_gate_name, parse_vec3, resolve_stargate, scale, sub};
use crate::runner::{POINT_GAP_M, RunOptions, on_heap};
use crate::safety::{
    SafetyLimits, SafetySnapshot, count_with, ensure_certified,
    read_safety_snapshot, resolve_cast_leap_speed_mps,
};
use anyhow::{Context, Result, anyhow, bail};
use ghost_world::cast::{
    CastProgress, CastQuote, CastQuoteRefused, CastQuoteVerdict, CastStatus,
    FCU_LEAP_CLEAR_RANGE_M, HOP_MIN_M,
    cast_arrival_failure_reason, evaluate_cast_quote, evaluate_hop_quote, next_cast_action, parse_cast_quote,
    parse_cast_status,
};
use ghost_world::leap::{LeapShipParams, simulate_leap_leg};
use ghost_world::safety_filter::{
    BLIND_ARRIVAL_CAP_SHORTFALL_PREFIX, ChainState, EXTREME_HEAT_EXTERNAL_K, SafetyCalibration,
    SafetyDecision, WorldState, format_blind_arrival_cap_remediation,
};
use ghost_world::shapes::{Vec3, cross, dot, normalize, parse_id_string};
use ghost_world::wire::parse_abilities;
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::time::Instant;

/// To a place nearer than this the ship flies, by Leap or on its engines, as a cast takes the same fuel at any distance.
pub const CAST_FROM_M: f64 = 12_000.0;
/// Hard timeout waiting for `cast_plot` alignment before aborting and failing cleanly.
const CAST_ALIGN_TIMEOUT: Duration = Duration::from_secs(60);

/// Time without angular alignment progress before re-issuing `cast_plot` once.
const CAST_TURN_STALL_TIMEOUT: Duration = Duration::from_secs(12);

/// Polls after which a plot that neither turns the ship nor gets closer is given up.
const STALLED_ALIGN_POLLS: usize = 2;

/// Hard timeout after `cast_commit` for charging/transit to begin (on-chain fuel reads take 5-18 s).
const CAST_CHARGE_START_TIMEOUT: Duration = Duration::from_secs(30);

/// Hard timeout after `cast_commit` for landing to complete.
const CAST_LAND_TIMEOUT: Duration = Duration::from_secs(240);
/// How long before the end of its charge a cast is checked for the last time: its way, and who would come along. The game
/// stops none whose charge is over, and the check takes up to 0.7 s.
const LAST_CHECK_S: f64 = 1.5;

/// From how near to how far ahead a cast looks for something in its way from where the ship will have come to rest.
const LOOKS_AHEAD_M: [f64; 2] = [3_000.0, 300_000.0];
/// In how many looks, all of them in one batch.
const LOOKS_AHEAD: usize = 15;
/// How far beside its line a cast may leave without them, about the radius of a ship.
const LEAVES_BESIDE_M: f64 = 30.0;

/// Seconds in which a cast forms after its charge, before the ship is gone: 18.3 to 19.4 in 64 casts.
pub const FORMS_S: f64 = 18.6;

/// Maximum recursive split depth for outbound in-system point hops with partial miss/break risk
/// (depth 1 => 2 legs).
const MAX_POINT_HOP_SPLIT_DEPTH: u8 = 1;

/// Maximum recursive split depth when returning home (depth 2 => up to 4 legs).
const MAX_HOME_POINT_HOP_SPLIT_DEPTH: u8 = 2;
/// Minimum landing spread (m) above which a blind-arrival capacitor shortfall triggers auto-splitting.
pub const HOT_CAP_SPLIT_MIN_SPREAD_M: f64 = 10_000.0;
/// Maximum split depth used when auto-splitting a high-spread hot cast on blind-arrival cap shortfall.
pub const HOT_CAP_SPLIT_MAX_DEPTH: u8 = 2;
/// Collinear first-hop fractions probed when auto-splitting a high-spread hot cast (largest first
/// fraction is 0.5, so each split leaves at least half the remaining distance for the final hop).
pub const HOT_CAP_SPLIT_FRACTIONS: [f64; 3] = [0.5, 1.0 / 3.0, 0.25];

/// Shortest final-hop fraction of the original cast distance reachable by auto-splitting at
/// [`HOT_CAP_SPLIT_MAX_DEPTH`].
pub fn hot_cap_split_min_final_fraction() -> f64 {
    let max_first_frac = HOT_CAP_SPLIT_FRACTIONS
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    (1.0 - max_first_frac).powi(i32::from(HOT_CAP_SPLIT_MAX_DEPTH))
}

/// Maximum combined fuel (kg) allowed across a 2-leg split hop.
const MAX_SPLIT_TOTAL_FUEL_KG: f64 = 500.0;

/// Minimum fuel (kg) that must remain in the fuel bays after a 2-leg split hop for emergency escape.
const SPLIT_FUEL_RESERVE_KG: f64 = crate::fuel::DEFAULT_ESCAPE_CAST_RESERVE_KG;

/// How far ahead to look for something in the way of a cast. Inside any system.
const NEARER_POINT_M: f64 = 15.0e9;

/// How long the ship turns for a flight aside and for the cast after it.
const ASIDE_TURNS_S: f64 = 15.0;

/// How far beside a point the ship lands when it cannot cast to the point itself. The rest takes a Leap.
pub const LANDS_BESIDE_M: [f64; 2] = [20_000.0, LONGEST_LOOK_M];

/// Error of a cast that something beside the ship would break.
pub const CAST_WAY_BLOCKED: &str = "the way of the cast is blocked";

/// Error of a cast that would break farther on, at the end of its way.
pub const CAST_UNREACHABLE: &str = "cast destination unreachable";

/// Error of a cast that would take along an empty hull beside the ship.
const WOULD_CARRY: &str = "the cast would take along";

/// Error of a cast that would leave somebody behind who is to come along.
pub const STAYS_BEHIND: &str = "too far away to come along";
/// Part of the refusal when a partner in `along` is outside `BESIDE_M` before plotting.
pub const NOT_WITHIN_CARRY: &str = "is not within 500 m to come along";

/// Within this time after a plot the game has weighed anew who comes along. It took 1 to 3.2 s.
const WEIGHED_WITHIN: Duration = Duration::from_secs(6);

/// How much more than the ship the payload of a cast may weigh while nobody comes along. The game works the two out at
/// different times, and they were up to 0.9% apart.
const PAYLOAD_SLACK: f64 = 0.02;

/// Error of a cast that ended at someone else's Locus, which may be a trap.
pub const CAUGHT_BY_OTHERS: &str = "caught by a Locus that is not ours";

/// Casts to the goal. When the ship can only land beside a `point`, it flies the rest. With ships that have to come
/// along it casts straight there or not at all, because a flight would leave them behind.
pub async fn execute_cast(
    client: &mut impl GhostClient,
    gate_to: Option<&str>,
    point: Option<[f64; 3]>,
    target_id: Option<u64>,
    do_refuel: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    let cast = on_heap(|| cast_near(client, gate_to, point, target_id, do_refuel, baseline_hull_damage, options));
    let mut cast = cast.await?;
    let is_off = cast["beside"].is_array() || cast["short_m"].is_number();
    if let Some(to) = point.filter(|_| is_off && options.along.is_empty()) {
        let mut ctx = ExecContext::new(baseline_hull_damage, options);
        cast["flown"] = on_heap(|| travel_point_multihop(client, to, HOP_MIN_M / 2.0, &mut ctx)).await?;
    }
    Ok(cast)
}

/// Casts to the goal, or to a place 20 or 50 km beside a `point` to which the way is blocked. It tells that place as
/// `beside`, and how far short of it a cast came down that broke near its end as `short_m`, and leaves the rest of the
/// way to the caller. Flies aside first when another ship is too near or would come along, and goes home by [an empty
/// place](lose_others) when a stranger could follow it.
pub async fn cast_near(
    client: &mut impl GhostClient,
    gate_to: Option<&str>,
    point: Option<[f64; 3]>,
    target_id: Option<u64>,
    do_refuel: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    let mut ctx = ExecContext::new(baseline_hull_damage, options);
    // The places from which the ship flew aside, and the one in open space to which it cast.
    let mut left = Vec::new();
    let mut left_structure = false;
    let mut via = None;
    let mut outbound_legs = 0u64;
    if !options.goes_straight
        && !options.is_fleeing
        && options.overlay.has_hidden_bases()
        && on_heap(|| leave_hidden_base(client, gate_to, point, target_id, &mut ctx)).await?
    {
        outbound_legs = 1;
    }
    loop {
        let cast = async {
            let home = point.filter(|_| goes_home(point, options));
            if let Some(home) = home
                && !on_heap(|| lose_others(client, home, &mut ctx)).await?
            {
                let straight = RunOptions { goes_straight: true, ..options.clone() };
                let hull_damage = baseline_hull_damage;
                return on_heap(|| cast_near(client, None, point, None, do_refuel, hull_damage, &straight)).await;
            }
            on_heap(|| execute_cast_depth(
                client,
                gate_to,
                point,
                target_id,
                do_refuel,
                baseline_hull_damage,
                options,
                0,
                false,
                None,
            ))
            .await
        };
        let err = match (cast.await, via) {
            (Err(err), _) if err.to_string().contains(SEEN) => continue,
            (Err(err), None) => err,
            (Ok(mut cast), Some(via)) => {
                cast["legs"] = json!(cast["legs"].as_u64().unwrap_or(1) + 1 + outbound_legs);
                cast["via"] = json!(via);
                return Ok(cast);
            }
            // What is in the way from open space as well is not beside the ship.
            (Err(err), Some(_)) if err.to_string().contains(CAST_WAY_BLOCKED) => {
                return Err(err.context(CAST_UNREACHABLE));
            }
            (Ok(mut cast), None) if outbound_legs > 0 => {
                cast["legs"] = json!(cast["legs"].as_u64().unwrap_or(1) + outbound_legs);
                return Ok(cast);
            }
            (done, _) => return done,
        };
        let (what, is_blocked_here) = (err.to_string(), err.to_string().contains(CAST_WAY_BLOCKED));
        if !options.along.is_empty() {
            if is_blocked_here {
                let snap = read_safety_snapshot(client, &options.limits).await?;
                let (world, chain) = evaluate_guard_chain(client, &snap, baseline_hull_damage, None, options).await;
                via = on_heap(|| go_round(client, point, &snap, &world, &chain, &mut left, &mut left_structure, &mut ctx)).await?;
                continue;
            }
            return Err(err);
        }
        if (what.contains(TOO_NEAR) || what.contains(WOULD_CARRY)) && left.len() < FLIGHTS_ASIDE {
            on_heap(|| leave_behind(client, &mut left, &mut ctx)).await.context(what)?;
            continue;
        }
        if !is_blocked_here && !what.contains(CAST_UNREACHABLE) {
            return Err(err);
        }
        let snap = read_safety_snapshot(client, &options.limits).await?;
        let (world, chain) = evaluate_guard_chain(client, &snap, baseline_hull_damage, None, options).await;
        // From here the line to a place beside a far goal is the same one.
        let is_far = |to: &Vec3| snap.position.is_some_and(|here| norm(sub(*to, here)) > NEARER_POINT_M);
        if world.ship_params.has_online_leap
            && let Some(to) = point.filter(|to| !(is_blocked_here && is_far(to)))
            && let Some(place) = place_beside(client, &snap, to, options).await
        {
            options.log_decision("cast_way_blocked", json!({"via": place, "by": "landing"}));
            let (landing, hull_damage, depth) = (Some(place), baseline_hull_damage, MAX_HOME_POINT_HOP_SPLIT_DEPTH);
            let cast = on_heap(|| {
                execute_cast_depth(client, None, landing, None, do_refuel, hull_damage, options, depth, false, None)
            });
            let mut cast = cast.await?;
            cast["beside"] = json!(place);
            return Ok(cast);
        }
        if !is_blocked_here {
            return Err(err);
        }
        via = on_heap(|| go_round(client, point, &snap, &world, &chain, &mut left, &mut left_structure, &mut ctx)).await?;
    }
}

/// A place beside `to` that a cast from here reaches although one to `to` itself would break: what is in the way of
/// that lies on its line, most often close to one of its ends.
async fn place_beside(
    client: &mut impl GhostClient,
    from: &SafetySnapshot,
    to: Vec3,
    options: &RunOptions,
) -> Option<Vec3> {
    let here = from.position?;
    let way = sub(to, here);
    let line = normalize(way)?;
    let up = square_to(line)?;
    let right = cross(line, up);
    for out_m in LANDS_BESIDE_M.into_iter().filter(|out_m| 2.0 * out_m < norm(way)) {
        for side in [up, right, scale(up, -1.0), scale(right, -1.0)] {
            let place = add(to, scale(side, out_m));
            if options.check_destination(from.solar_system_id, place).is_ok()
                && would_break(client, here, place).await == Some(false)
            {
                return Some(place);
            }
        }
    }
    None
}

/// What a cast step returns when the ship is nearer to the target than the shortest hop. A step finds
/// that when it runs again after its cast landed while the client had lost the server.
fn already_there(label: &str, left_m: f64, options: &RunOptions) -> Option<Value> {
    if left_m >= HOP_MIN_M {
        return None;
    }
    let there = json!({"destination": label, "already_there": true, "distance_m": left_m, "legs": 0});
    if let Some(ref sink) = options.log {
        sink.write("decision", "cast_already_there", there.clone());
    }
    Some(there)
}

/// Flies to a point that is too near for a cast, which takes about 160 kg of fuel at any distance.
pub async fn fly_instead_of_cast(
    client: &mut impl GhostClient,
    point: [f64; 3],
    distance_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    if let Some(ref sink) = options.log {
        let why = json!({"distance_m": distance_m.round(), "cast_from_m": CAST_FROM_M});
        sink.write("decision", "cast_too_short", why);
    }
    let mut ctx = ExecContext::new(baseline_hull_damage, options);
    // Near enough that the same step finds itself there when it runs again.
    let flown = travel_point_multihop(client, point, HOP_MIN_M / 2.0, &mut ctx).await?;
    Ok(json!({"destination": "point", "flown": flown, "legs": 0}))
}

/// True when a `cast` to `gate_to` moves the ship closer to its configured home system (either
/// directly into `home_system_name`, or along a strictly shorter Stargate route toward home in
/// `atlas` or `list_known_systems`), so the bingo fuel floor never traps a returning ship.
pub async fn is_homeward_gate_cast(
    client: &mut impl GhostClient,
    cur_sys_id: u64,
    gate_to: &str,
    options: &RunOptions,
) -> bool {
    let policy = &options.overlay.fuel;
    let home_name = policy.home_system_name.as_deref();
    let home_id = policy.home_system_id.or_else(|| {
        home_name
            .zip(options.atlas.as_ref())
            .and_then(|(name, at)| at.system_id_by_name(name))
    });
    if home_id.is_none() && home_name.is_none() {
        return false;
    }
    if home_id == Some(cur_sys_id) {
        return false;
    }
    if home_name.is_some_and(|h| h.eq_ignore_ascii_case(gate_to)) {
        return true;
    }
    if let (Some(at), Some(hid)) = (options.atlas.as_ref(), home_id)
        && let Some(from_here) = at.shortest_gate_route(cur_sys_id, hid)
    {
        if from_here
            .first()
            .is_some_and(|(_, name)| name.eq_ignore_ascii_case(gate_to))
        {
            return true;
        }
        if let Some(gate_id) = at.system_id_by_name(gate_to)
            && let Some(from_gate) = at.shortest_gate_route(gate_id, hid)
            && from_gate.len() < from_here.len()
        {
            return true;
        }
    }
    if let Ok(rep) = client
        .call(
            "list_known_systems",
            json!({"reachable_only": true, "limit": 25}),
        )
        .await
        && let Some(hops) = crate::exec::home::extract_route_names_from_known_systems(
            &rep,
            cur_sys_id,
            home_id,
            home_name,
        )
        && hops.first().is_some_and(|h| h.eq_ignore_ascii_case(gate_to))
    {
        return true;
    }
    false
}

#[allow(clippy::too_many_arguments)]
async fn execute_cast_depth(
    client: &mut impl GhostClient,
    gate_to: Option<&str>,
    point: Option<[f64; 3]>,
    target_id: Option<u64>,
    do_refuel: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
    split_depth: u8,
    force_going_home: bool,
    forced_max_split: Option<u8>,
) -> Result<Value> {
    let snap = read_safety_snapshot(client, &options.limits).await?;
    let here = snap.position.unwrap_or([0.0; 3]);
    let (args, dest_pos, mut resolved_pos, resolved_tid, hop_dist, label) = if let Some(g) = gate_to {
        if crate::resolve::is_current_solar_system(
            client,
            g,
            Some(snap.solar_system_id),
            options.atlas.as_ref(),
        )
        .await
        {
            bail!("gate_to \"{g}\" is the current solar system");
        }
        match resolve_stargate(client, g).await {
            Ok(gate) => {
                let tid = gate
                    .target_id
                    .with_context(|| format!("Stargate to \"{g}\" has no cast target_id"))?;
                (
                    json!({"target_id": tid}),
                    None,
                    gate.position,
                    Some(tid),
                    0.0,
                    format!("gate_to:{g}"),
                )
            }
            Err(live_err) => {
                if let Some(lm) = options
                    .atlas
                    .as_ref()
                    .and_then(|at| at.find_landmark(snap.solar_system_id, g, Some("gate")))
                {
                    let p = lm.position;
                    let dist = norm(sub(p, here));
                    if let Some(there) = already_there(&format!("gate_to:{g}"), dist, options) {
                        return Ok(there);
                    }
                    options.check_destination(snap.solar_system_id, p)?;
                    if dist < CAST_FROM_M && options.along.is_empty() {
                        return on_heap(|| {
                            fly_instead_of_cast(client, p, dist, baseline_hull_damage, options)
                        })
                        .await;
                    }
                    (hop(here, p), Some(p), Some(p), None, dist, format!("gate_to:{g}"))
                } else {
                    return Err(live_err);
                }
            }
        }
    } else if let Some(p) = point {
        let dist = norm(sub(p, here));
        if let Some(there) = already_there("point", dist, options) {
            return Ok(there);
        }
        options.check_destination(snap.solar_system_id, p)?;
        if dist < CAST_FROM_M && options.along.is_empty() {
            return on_heap(|| fly_instead_of_cast(client, p, dist, baseline_hull_damage, options)).await;
        }
        (hop(here, p), Some(p), Some(p), None, dist, "point".to_owned())
    } else if let Some(tid) = target_id {
        if snap.solar_system_id != 0 && tid == snap.solar_system_id {
            bail!("cast target_id {tid} is the current solar system");
        }
        (json!({"target_id": tid}), None, None, Some(tid), 0.0, format!("target_id:{tid}"))
    } else {
        bail!("cast requires gate_to, point, or target_id");
    };
    let mut going_home = force_going_home
        || options.exempt_from_bingo
        || options.overlay.fuel.is_at_home_point(snap.solar_system_id, dest_pos);
    if !going_home
        && options.overlay.fuel.bingo_enforced()
        && let Some(gate) = gate_to
    {
        going_home = is_homeward_gate_cast(client, snap.solar_system_id, gate, options).await;
    }
    let max_split_depth = forced_max_split.unwrap_or(if going_home || gate_to.is_some() {
        MAX_HOME_POINT_HOP_SPLIT_DEPTH
    } else {
        MAX_POINT_HOP_SPLIT_DEPTH
    });

    let mut ctx = ExecContext::new(baseline_hull_damage, options);
    if do_refuel {
        // Most fuel comes aboard after the landings. Here the ship fills up only when its bays do not cover this cast, a
        // second one in case it has to be split, and an escape from where it lands.
        let quote = client.call("get_cast_quote", args.clone()).await?;
        let cast_kg = parse_cast_quote(&quote).and_then(|quote| quote.fuel_kg);
        let floor_kg = cast_kg.map(|kg| {
            if options.has_fuel_override() {
                2.0 * kg + options.effective_fuel_reserve_kg()
            } else {
                2.0 * kg + kg.max(SPLIT_FUEL_RESERVE_KG)
            }
        });
        let soft_cap_kg = (options.reserved_cargo_fuel_kg > 0.0).then_some(floor_kg).flatten();
        let wanted = FuelWanted { floor_kg, soft_cap_kg, ..FuelWanted::default() };
        on_heap(|| execute_refuel(client, wanted, options, Some(&mut ctx))).await?;
    }
    if snap.speed > COASTED_MPS {
        // The game quotes and aims a cast from where the ship is as it plots it, so both wait until it has slowed down. Until
        // then this plot turns the ship. It is dropped again, because it would keep a Leap from starting.
        let _ = client.call("cast_plot", args).await;
        on_heap(|| coast_down(client, COASTED_MPS, &mut ctx)).await?;
        let _ = client.call("cast_abort", json!({})).await;
        let hull_damage = ctx.baseline_hull_damage;
        let slower = on_heap(|| {
            execute_cast_depth(
                client,
                gate_to,
                point,
                target_id,
                do_refuel,
                hull_damage,
                options,
                split_depth,
                going_home,
                Some(max_split_depth),
            )
        });
        return slower.await;
    }

    // The Emitters may still settle while the ship gets away from somebody.
    if let Some(why) = wrong_company(client, &Value::Null, options).await? {
        bail!(why);
    }

    let mut quote = Value::Null;
    let mut parsed_arrival = 1.0_f64;
    let mut parsed_fuel_kg: Option<f64> = None;
    let mut quote_ready = false;
    let mut tried_online_emitters = false;
    for attempt in 0..12 {
        quote = client.call("get_cast_quote", args.clone()).await?;
        let parsed = parse_cast_quote(&quote).context("malformed get_cast_quote reply")?;
        let quoted_m = quote["distance"].as_f64();
        if let Some(there) = quoted_m.and_then(|left_m| already_there(&label, left_m, options)) {
            return Ok(there);
        }
        let distance_m = quoted_m.unwrap_or(hop_dist);
        let breaks_in_reach =
            parsed.castable && parsed.may_break() && parsed.min_reach_m.is_none_or(|reach| distance_m < reach);
        if breaks_in_reach {
            // Something is on this line; check whether it sits right beside the ship first.
            let split_target = match dest_pos {
                Some(p) => Some(p),
                None if gate_to.is_some() => {
                    resolve_target_position(
                        client,
                        snap.solar_system_id,
                        options.atlas.as_ref(),
                        here,
                        gate_to,
                        resolved_tid,
                        &args,
                        quoted_m,
                        true,
                    )
                    .await
                }
                None => None,
            };
            let err = no_way(client, here, split_target, &label, Some(&parsed)).await;
            if !err.to_string().contains(CAST_WAY_BLOCKED)
                && gate_to.is_some()
                && split_depth < max_split_depth
                && let Some(p) = split_target
            {
                match on_heap(|| {
                    execute_split_point_hop(
                        client,
                        here,
                        p,
                        gate_to,
                        target_id,
                        &label,
                        &parsed,
                        &snap,
                        do_refuel,
                        baseline_hull_damage,
                        options,
                        split_depth,
                        going_home,
                        max_split_depth,
                        false,
                    )
                })
                .await
                {
                    Ok(done) => return Ok(done),
                    Err(split_err)
                        if split_err.is::<Interrupted>()
                            || split_err.to_string().contains(CAST_UNREACHABLE) =>
                    {
                        return Err(split_err);
                    }
                    Err(split_err) => {
                        return Err(NoWay(format!("{err:#} ({split_err:#})")).into());
                    }
                }
            }
            return Err(err);
        }
        let verdict = if dest_pos.is_some() {
            evaluate_hop_quote(&parsed, 0.95, false)
        } else {
            evaluate_cast_quote(&parsed, 0.95)
        };
        match verdict {
            CastQuoteVerdict::Ready => {
                parsed_arrival = parsed.arrival;
                parsed_fuel_kg = parsed.fuel_kg;
                quote_ready = true;
                break;
            }
            CastQuoteVerdict::WaitSettle { seconds }
            | CastQuoteVerdict::WaitCooldown { seconds }
                if attempt < 11 =>
            {
                let wait_reason = if matches!(verdict, CastQuoteVerdict::WaitSettle { .. }) {
                    "settle"
                } else {
                    "cooldown"
                };
                options.log_decision(
                    "cast_waiting",
                    json!({
                        "label": label,
                        "reason": wait_reason,
                        "wait_s": seconds.round(),
                        "attempt": attempt + 1,
                    }),
                );
                let wait_total = if options.poll_interval.is_zero() {
                    Duration::ZERO
                } else {
                    Duration::from_secs_f64(seconds.clamp(0.1, 60.0))
                };
                let slice =
                    options
                        .poll_interval
                        .clamp(Duration::from_millis(1), Duration::from_secs(2));
                let _cooldown = options.log.as_ref().map(|log| crate::telemetry::Interval::new(
                    log, crate::telemetry::Wait::Cooldown, json!({"expected_duration_ms":wait_total.as_millis(),"until":"cast_quote_ready"})
                ));
                let mut waited = Duration::ZERO;
                while waited < wait_total {
                    check_signals(client, options, &options.limits, "cast cooldown wait", false).await?;
                    waited += wait_for(client, &[], (wait_total - waited).min(slice)).await;
                    let cur = read_safety_snapshot(client, &options.limits).await?;
                    verify_snapshot(
                        client,
                        &cur,
                        baseline_hull_damage,
                        &options.limits,
                        options,
                        "aborted during cast cooldown wait for safety",
                    )
                    .await?;
                }
            }
            CastQuoteVerdict::LowArrivalRisk { .. }
            | CastQuoteVerdict::MissRisk { caustics: false, .. }
                if split_depth < max_split_depth =>
            {
                let split_target = match dest_pos {
                    Some(p) => Some(p),
                    None => {
                        resolve_target_position(
                            client,
                            snap.solar_system_id,
                            options.atlas.as_ref(),
                            here,
                            gate_to,
                            resolved_tid,
                            &args,
                            quoted_m,
                            true,
                        )
                        .await
                    }
                };
                if let Some(p) = split_target {
                    return on_heap(|| {
                        execute_split_point_hop(
                            client,
                            here,
                            p,
                            gate_to,
                            target_id,
                            &label,
                            &parsed,
                            &snap,
                            do_refuel,
                            baseline_hull_damage,
                            options,
                            split_depth,
                            going_home,
                            max_split_depth,
                            false,
                        )
                    })
                    .await;
                }
                bail!("cast quote refused for {label}: {verdict:?}");
            }
            CastQuoteVerdict::Refused { ref reason }
                if reason.to_ascii_lowercase().contains("does not fit inside its own field") =>
            {
                let (onlined, detail) =
                    try_online_cast_emitters(client, &label, !tried_online_emitters && attempt < 11, options).await;
                if onlined {
                    tried_online_emitters = true;
                    if !options.poll_interval.is_zero() {
                        let _ = wait_for(client, &[], options.poll_interval.min(Duration::from_secs(1))).await;
                    }
                    continue;
                }
                bail!("cast quote refused for {label}: {verdict:?}{detail}");
            }
            other => {
                let msg = format!("cast quote refused for {label}: {other:?}");
                if let Some(detail) = parsed.over_capacity_detail() {
                    return Err(anyhow::Error::new(CastQuoteRefused::new(msg, Some(detail))));
                }
                bail!("{msg}");
            }
        }
    }
    if !quote_ready {
        bail!(
            "cast quote remained unready after cooldown retries for {label}: castable={}, arrival={:.2}",
            quote["castable"],
            quote["arrival"].as_f64().unwrap_or(0.0)
        );
    }
    let arrival = parsed_arrival;
    let mut spread = quote["landing_spread"].as_f64().unwrap_or(0.0);
    // Note: live get_cast_quote `temperature_k` is the ship's own current internal temperature,
    // not the destination external temperature. Read explicit destination external_k when present,
    // otherwise resolve the target's 3D position and predict worst-case arrival external_k from
    // the system star thermal model (atlas / landmarks.json / sunlit reading / get_map_info).
    let quoted_dest_k = quote["external_k"]
        .as_f64()
        .or_else(|| quote["destination_external_k"].as_f64())
        .filter(|k| k.is_finite());
    let thermal = resolve_system_star_thermal(
        client,
        snap.solar_system_id,
        options.atlas.as_ref(),
        snap.position,
        snap.external_k,
        quoted_dest_k.is_none() && !options.is_fleeing,
    )
    .await;
    if let Some(tid) = resolved_tid
        && thermal.is_star_id(&tid.to_string())
    {
        bail!("cast refused for {label}: target_id {tid} is a star");
    }
    if resolved_pos.is_none() {
        resolved_pos = resolve_target_position(
            client,
            snap.solar_system_id,
            options.atlas.as_ref(),
            here,
            gate_to,
            resolved_tid,
            &args,
            quote["distance"].as_f64(),
            false,
        )
        .await;
    }
    let mut arrival_pos = dest_pos.or(resolved_pos);
    if let Some(p) = arrival_pos {
        check_destination_star_and_heat(
            &thermal,
            snap.position,
            p,
            spread,
            options.is_fleeing,
            &format!("cast ({label})"),
        )?;
    }
    let mut predicted_dest_k = quoted_dest_k.or_else(|| {
        arrival_pos.and_then(|p| thermal.worst_case_sunlit_k(p, spread))
    });
    if predicted_dest_k.is_none() && arrival_pos.is_some() && !options.is_fleeing {
        bail!(
            "cast refused for {label}: arrival external temperature is unknown (no star frostline in atlas/landmarks or map info)"
        );
    }
    let mut dest_k = predicted_dest_k.unwrap_or(snap.external_k);
    let mut dest_k_known = predicted_dest_k.is_some();

    // Fuel check & pre-departure report: verify tank coverage (always on non-home casts, even at
    // zero reserve/return casts) and, before committing any non-home outbound cast with bingo
    // enforced or mission fuel overrides set, verify bays + cargo + producible fuel cover this
    // cast plus return casts plus fuel reserve. Never blocks `go_home`, the automatic
    // `bingo-home` mission, or direct casts to home.
    {
        let live_per_cast = parsed_fuel_kg
            .filter(|&k| k > 10.0)
            .unwrap_or_else(|| options.overlay.fuel.effective_per_cast_kg());
        let this_cast_kg = parsed_fuel_kg.unwrap_or(live_per_cast);
        let landing = (
            options.system_after_cast(snap.solar_system_id, gate_to, target_id),
            arrival_pos.or(snap.position).filter(|_| gate_to.is_none()),
        );
        let return_casts = options.effective_return_casts(landing.0, landing.1);
        if (options.overlay.fuel.bingo_enforced() || options.has_fuel_override()) && !going_home {
            let cur_snap = read_safety_snapshot(client, &options.limits).await.unwrap_or_else(|_| snap.clone());
            let held_kg = cur_snap.fuel.or(quote["fuel_held_kg"].as_f64());
            ensure_fuel_for_return(client, &label, this_cast_kg, live_per_cast, landing, held_kg, options)
                .await?;
        } else {
            // Prefer quote["fuel_held_kg"] (fetched after pre-cast refuel) over pre-refuel snap.fuel.
            let held_kg = quote["fuel_held_kg"].as_f64().or(snap.fuel);
            if !going_home
                && let Some(bay_kg) = held_kg
                && parsed_fuel_kg.is_some_and(|k| k > 0.0)
                && bay_kg < this_cast_kg
            {
                bail!(
                    "{BINGO_FUEL} cast to {label} needs {this_cast_kg:.0} kg, but fuel bays only hold {bay_kg:.0} kg"
                );
            }
            if let Some(bay_kg) = held_kg {
                let cast_cost_kg = parsed_fuel_kg.unwrap_or(0.0);
                report_cast_fuel_before_leaving(
                    &label,
                    "cast",
                    cast_cost_kg,
                    bay_kg,
                    None,
                    if going_home { 0 } else { return_casts },
                    options.effective_fuel_reserve_kg(),
                    0.0,
                    options,
                );
            }
        }
    }

    let salves = count_cargo_qty(client, "Thermal Salve")
        .await
        .unwrap_or(0.0)
        .max(0.0) as u32;
    if let Some(landing_k) = predicted_dest_k
        && (!options.is_fleeing || landing_k >= snap.external_k)
    {
        let dest_is_known_shade = arrival_pos.is_some_and(|p| {
            options
                .atlas
                .as_ref()
                .and_then(|a| a.system(snap.solar_system_id))
                .is_some_and(|sys| sys.shades.iter().any(|s| norm(sub(s.point, p)) <= 250.0))
        });
        let overheating_now = (snap.overheat_at_k > 0.0 && snap.external_k >= snap.overheat_at_k)
            || snap.heat_triggered
            || snap.heat_grace > 0.0;
        let cooler_or_shade = landing_k < snap.external_k || dest_is_known_shade;
        let ship_thermal = snap.thermal_model_for(landing_k);
        let th_ship = ghost_world::thermal::TripHeatShip {
            internal_k: snap.internal_k,
            overheat_at_k: snap.overheat_at_k.max(100.0),
            heat_grace: snap.heat_grace,
            heat_triggered: snap.heat_triggered,
            heat_immune: snap.heat_immune,
            salve_immune_s: 0.0,
            thermal: ship_thermal,
            salves,
            salve_duration_s: 30.0,
            shell_points: snap.shell_points,
            shell_points_cap: snap.shell_points_cap.max(1.0),
            shield_drop_s: 0.0,
            cast_settle_s: 20.0,
            cast_charge_s: 18.6,
            has_cast_gear: true,
            cast_heat_margin_k: None,
        };
        let leg = ghost_world::thermal::TripHeatLeg {
            external_k: Some(landing_k),
            seconds: 20.0,
            offset: ghost_world::thermal::HeatOffsetMode::Idle,
            starts_cast: false,
            is_landing: true,
            label: Some(format!("cast ({label})")),
        };
        match ghost_world::thermal::trip_heat(&th_ship, &[leg]) {
            Ok(th) if th.refused.is_some() => {
                let reason = th.refused.as_deref().unwrap_or("");
                let crit_ceiling =
                    ghost_world::safety_filter::SafetyCalibration::default().critical_temp_ceiling_k;
                let safe_escape_to_cooler = overheating_now
                    && cooler_or_shade
                    && th.landings.iter().all(|l| l.can_start_cast)
                    && th.peak_k < crit_ceiling;
                let injury_only_refusal = th.landings.iter().all(|l| l.can_start_cast)
                    && th.peak_k < crit_ceiling
                    && reason.starts_with("trip causes shell heat injury");
                let max_injuries = options.effective_max_shell_injuries();
                let expected_injuries = th.predicted_shell_injuries as f64;
                let survives = th.peak_k < crit_ceiling
                    && snap.shell_points + expected_injuries < snap.shell_points_cap - 1.0;
                let cast_fuel_kg = quote["fuel_kg"]
                    .as_f64()
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(crate::fuel::DEFAULT_PER_CAST_FUEL_KG);
                let can_recover = crate::safety::cast_can_recover_after_injuries(
                    options.atlas.as_ref(),
                    snap.solar_system_id,
                    arrival_pos,
                    landing_k,
                    snap.overheat_at_k,
                    true,
                    snap.fuel,
                    0.0,
                    cast_fuel_kg,
                );
                let accepted_by_budget = injury_only_refusal
                    && can_recover
                    && max_injuries > 0.0
                    && expected_injuries <= max_injuries + 1e-4
                    && survives;
                if !safe_escape_to_cooler {
                    options.log_decision(
                        "flight_plan",
                        json!({
                            "source": "cast_trip_heat",
                            "destination": label,
                            "reachable": accepted_by_budget,
                            "peak_internal_k": th.peak_k.round(),
                            "initial_shell_points": (snap.shell_points * 10.0).round() / 10.0,
                            "expected_shell_injuries": expected_injuries,
                            "max_shell_injuries": options.max_shell_injuries,
                            "survives": survives,
                            "reason": if accepted_by_budget {
                                "cast landing accepted within shell injury budget"
                            } else {
                                reason
                            },
                        }),
                    );
                    if !accepted_by_budget {
                        bail!("cast refused for {label} by trip heat: {reason}");
                    }
                }
            }
            Err(err) if !options.is_fleeing => {
                bail!("cast refused for {label} by trip heat: {err}");
            }
            _ => {}
        }
    }
    let fitted_leap_mps = if dest_k >= snap.overheat_at_k {
        resolve_cast_leap_speed_mps(client, &snap).await
    } else {
        None
    };
    let quote_fuel_kg = quote["fuel_kg"]
        .as_f64()
        .filter(|v| v.is_finite() && *v > 0.0);
    let (cast_dec, cast_forecast) = snap.certify_cast_with_budget(
        arrival_pos,
        spread,
        dest_k,
        dest_k_known,
        salves,
        options.effective_avoid_zones(),
        options.atlas.as_ref(),
        fitted_leap_mps,
        quote_fuel_kg,
        options.effective_max_shell_injuries(),
    );
    if cast_forecast.new_shell_injuries > 0.01 {
        options.log_decision(
            "flight_plan",
            json!({
                "source": "cast_commit",
                "destination": label,
                "reachable": matches!(cast_dec, SafetyDecision::Allow { .. }),
                "peak_internal_k": cast_forecast.peak_internal_k.round(),
                "peak_grace": (cast_forecast.peak_heat_grace * 100.0).round() / 100.0,
                "initial_shell_points": (snap.shell_points * 10.0).round() / 10.0,
                "expected_shell_injuries": (cast_forecast.new_shell_injuries * 10.0).round() / 10.0,
                "max_shell_injuries": options.max_shell_injuries,
                "survives": cast_forecast.survives,
            }),
        );
    }
    if let SafetyDecision::RejectInfeasible { ref reason, .. }
    | SafetyDecision::PreemptForBackup { ref reason, .. } = cast_dec
        && reason.contains(BLIND_ARRIVAL_CAP_SHORTFALL_PREFIX)
    {
        let (zero_spread_dec, _) = snap.certify_cast_with_budget(
            arrival_pos,
            0.0,
            dest_k,
            dest_k_known,
            salves,
            options.effective_avoid_zones(),
            options.atlas.as_ref(),
            fitted_leap_mps,
            quote_fuel_kg,
            options.effective_max_shell_injuries(),
        );
        let zero_spread_shortfall = matches!(
            &zero_spread_dec,
            SafetyDecision::RejectInfeasible { reason, .. }
            | SafetyDecision::PreemptForBackup { reason, .. }
                if reason.contains(BLIND_ARRIVAL_CAP_SHORTFALL_PREFIX)
        );
        let cap_split_max_depth = max_split_depth.max(HOT_CAP_SPLIT_MAX_DEPTH);
        if !zero_spread_shortfall
            && spread > HOT_CAP_SPLIT_MIN_SPREAD_M
            && split_depth < cap_split_max_depth
            && let Some(to) = dest_pos.or(arrival_pos)
        {
            match on_heap(|| {
                execute_split_hot_cap_hop(
                    client,
                    here,
                    to,
                    gate_to,
                    target_id,
                    &label,
                    spread,
                    quote_fuel_kg,
                    quote["fuel_held_kg"].as_f64(),
                    &snap,
                    &thermal,
                    salves,
                    fitted_leap_mps,
                    do_refuel,
                    baseline_hull_damage,
                    options,
                    split_depth,
                    going_home,
                    cap_split_max_depth,
                )
            })
            .await
            {
                Ok(done) => return Ok(done),
                Err(split_err) if split_err.is::<Interrupted>() => return Err(split_err),
                Err(split_err) => {
                    bail!(
                        "cast rejected by ghost-world safety certifier: {} ({split_err:#})",
                        format_blind_arrival_cap_remediation(reason, true)
                    );
                }
            }
        }
        bail!(
            "cast rejected by ghost-world safety certifier: {}",
            format_blind_arrival_cap_remediation(reason, !zero_spread_shortfall)
        );
    }
    ensure_certified("cast", cast_dec)?;

    let plot = match align_cast_plot(
        client,
        &args,
        &label,
        true,
        baseline_hull_damage,
        options,
    )
    .await?
    {
        CastAlignOutcome::Aligned(plot) => plot,
        CastAlignOutcome::Stopped(reason) => {
            let _ = client.call("cast_abort", json!({})).await;
            let _ = client.call("stop", json!({})).await;
            bail!("cast stopped cleanly before commit: {reason}");
        }
        CastAlignOutcome::Preempted { context, reasons } => {
            let _ = client.call("cast_abort", json!({})).await;
            return Err(break_off(client, &context, &reasons).await);
        }
        CastAlignOutcome::Refused(why, plot_quote) if why.is::<NoWay>() => {
            let quoted_m = plot_quote
                .as_deref()
                .map(|q| q.distance_m)
                .filter(|d| d.is_finite() && *d > 0.0);
            let split_target = match dest_pos.or(arrival_pos) {
                Some(p) => Some(p),
                None if split_depth < max_split_depth => {
                    resolve_target_position(
                        client,
                        snap.solar_system_id,
                        options.atlas.as_ref(),
                        here,
                        gate_to,
                        resolved_tid,
                        &args,
                        quoted_m,
                        true,
                    )
                    .await
                }
                None => None,
            };
            let err = no_way(client, here, split_target, &label, plot_quote.as_deref()).await;
            let eff_dist = quoted_m.unwrap_or(hop_dist);
            // If blocked right beside the ship (`CAST_WAY_BLOCKED`), let `cast_near` Leap aside in
            // one cast. Only when the first 15 km..15 Gm is clear and `cast_plot` reports a break
            // past `min_reach_m` (or partial arrival) do we split or dogleg around the middle.
            if !err.to_string().contains(CAST_WAY_BLOCKED)
                && let (Some(p), Some(pq)) = (split_target, plot_quote.as_deref())
                && split_depth < max_split_depth
                && (pq.min_reach_m.is_some_and(|reach| eff_dist >= reach)
                    || (pq.arrival > 0.0 && pq.arrival < 0.95)
                    || gate_to.is_some())
            {
                match on_heap(|| {
                    execute_split_point_hop(
                        client,
                        here,
                        p,
                        gate_to,
                        target_id,
                        &label,
                        pq,
                        &snap,
                        do_refuel,
                        baseline_hull_damage,
                        options,
                        split_depth,
                        going_home,
                        max_split_depth,
                        true,
                    )
                })
                .await
                {
                    Ok(done) => return Ok(done),
                    Err(split_err)
                        if split_err.is::<Interrupted>()
                            || split_err.to_string().contains(CAST_UNREACHABLE) =>
                    {
                        return Err(split_err);
                    }
                    Err(split_err) => {
                        return Err(NoWay(format!("{err:#} ({split_err:#})")).into());
                    }
                }
            }
            return Err(err);
        }
        CastAlignOutcome::Refused(why, _) => return Err(why),
    };

    let pre_commit = read_safety_snapshot(client, &options.limits).await?;
    let pre_here = pre_commit.position.unwrap_or(here);
    if let Some(plot_spread) = plot
        .landing_spread_m
        .filter(|s| s.is_finite() && *s >= 0.0)
    {
        spread = spread.max(plot_spread);
    }
    if arrival_pos.is_none()
        && let Some(dir) = plot.way.and_then(normalize)
        && let Some(dist) = plot
            .distance_m
            .or_else(|| quote["distance"].as_f64())
            .filter(|d| d.is_finite() && *d > 0.0)
    {
        arrival_pos = Some(add(pre_here, scale(dir, dist)));
    }
    if let Some(p) = arrival_pos {
        if let Err(err) = check_destination_star_and_heat(
            &thermal,
            pre_commit.position,
            p,
            spread,
            options.is_fleeing,
            &format!("cast_commit ({label})"),
        ) {
            let _ = client.call("cast_abort", json!({})).await;
            return Err(err);
        }
        if predicted_dest_k.is_none() {
            predicted_dest_k = thermal.worst_case_sunlit_k(p, spread);
        }
    }
    if predicted_dest_k.is_none() && !options.is_fleeing {
        let _ = client.call("cast_abort", json!({})).await;
        bail!(
            "cast_commit refused for {label}: arrival external temperature is unknown (could not resolve landing position or star frostline)"
        );
    }
    dest_k = predicted_dest_k.unwrap_or(pre_commit.external_k);
    dest_k_known = predicted_dest_k.is_some();
    let (commit_dec, commit_forecast) = pre_commit.certify_cast_with_budget(
        arrival_pos,
        spread,
        dest_k,
        dest_k_known,
        salves,
        options.effective_avoid_zones(),
        options.atlas.as_ref(),
        fitted_leap_mps,
        quote_fuel_kg,
        options.effective_max_shell_injuries(),
    );
    if commit_forecast.new_shell_injuries > 0.01 {
        options.log_decision(
            "flight_plan",
            json!({
                "source": "cast_commit",
                "destination": label,
                "reachable": matches!(commit_dec, ghost_world::safety_filter::SafetyDecision::Allow { .. }),
                "peak_internal_k": commit_forecast.peak_internal_k.round(),
                "peak_grace": (commit_forecast.peak_heat_grace * 100.0).round() / 100.0,
                "initial_shell_points": (pre_commit.shell_points * 10.0).round() / 10.0,
                "expected_shell_injuries": (commit_forecast.new_shell_injuries * 10.0).round() / 10.0,
                "max_shell_injuries": options.max_shell_injuries,
                "survives": commit_forecast.survives,
            }),
        );
    }
    if let Err(err) = ensure_certified("cast_commit", commit_dec) {
        let _ = client.call("cast_abort", json!({})).await;
        return Err(err);
    }

    let short_m = on_heap(|| commit_and_land_cast(client, &args, &label, &plot, options)).await?;
    let landed_cool = dest_k + ghost_world::safety_filter::SafetyCalibration::default().idle_heat_offset_k
        < pre_commit.overheat_at_k;
    let (after, cap) = if options.is_flight_shell_managed_by_session() {
        (pre_commit.shell_points, pre_commit.shell_points_cap)
    } else {
        crate::exec::nav::read_shell_points_quick(client)
            .await
            .unwrap_or((pre_commit.shell_points, pre_commit.shell_points_cap))
    };
    options.record_landed_cast_shell(
        "cast",
        pre_commit.shell_points,
        cap,
        commit_forecast.new_shell_injuries,
        after,
        landed_cool,
        pre_commit.heat_triggered,
    );
    if do_refuel && options.reserved_cargo_fuel_kg <= 0.0 {
        // The game holds the ship for some 5 s after a landing, but it takes fuel meanwhile, and a load takes some 3 s.
        let one_load = FuelWanted { amount: Some(0), ..FuelWanted::default() };
        let loaded = on_heap(|| execute_refuel(client, one_load, options, Some(&mut ctx))).await;
        if let Err(err) = loaded
            && err.is::<Interrupted>()
        {
            return Err(err);
        }
    }
    has_come_along(client, &options.along, &label, options).await?;

    Ok(json!({
        "destination": label,
        "arrival": arrival,
        "landing_spread_m": spread,
        "short_m": short_m,
        "legs": 1,
    }))
}

/// Records and announces expected fuel remaining before committing a cast, laid cast, or split cast.
#[allow(clippy::too_many_arguments)]
pub(crate) fn report_cast_fuel_before_leaving(
    label: &str,
    kind: &str,
    cast_kg: f64,
    bay_kg: f64,
    total_kg: Option<f64>,
    return_casts: u32,
    reserve_kg: f64,
    bingo_floor_kg: f64,
    options: &RunOptions,
) {
    let cast_kg = cast_kg.max(0.0);
    let bay_kg = bay_kg.max(0.0);
    let expected_bay_left_kg = (bay_kg - cast_kg).max(0.0);
    let expected_total_left_kg = total_kg.map(|t| (t - cast_kg).max(0.0));
    options.log_decision(
        "cast_fuel_plan",
        json!({
            "destination": label,
            "kind": kind,
            "cast_fuel_kg": cast_kg,
            "bay_fuel_kg": bay_kg,
            "expected_bay_left_kg": expected_bay_left_kg,
            "total_fuel_kg": total_kg,
            "expected_total_left_kg": expected_total_left_kg,
            "return_casts": return_casts,
            "fuel_reserve_kg": reserve_kg,
            "bingo_floor_kg": bingo_floor_kg,
        }),
    );
    let line = match expected_total_left_kg {
        Some(total_left) => format!(
            "Fuel plan before {kind} to {label}: uses {cast_kg:.0} kg, expected fuel left {expected_bay_left_kg:.0} kg in bays ({total_left:.0} kg total, floor {bingo_floor_kg:.0} kg)."
        ),
        None => format!(
            "Fuel plan before {kind} to {label}: uses {cast_kg:.0} kg, expected fuel left {expected_bay_left_kg:.0} kg in bays (reserve {reserve_kg:.0} kg)."
        ),
    };
    options.say(&line);
}

/// Refuses a cast that would leave less fuel aboard than the casts home and the fuel reserve take. `landing` is the system and
/// the place where the cast leaves the ship, as far as they are known.
pub async fn ensure_fuel_for_return(
    client: &mut impl GhostClient,
    label: &str,
    this_cast_kg: f64,
    per_cast_kg: f64,
    landing: (Option<u64>, Option<Vec3>),
    held_kg: Option<f64>,
    options: &RunOptions,
) -> Result<()> {
    if !options.overlay.fuel.bingo_enforced() && !options.has_fuel_override() {
        return Ok(());
    }
    let return_casts = options.effective_return_casts(landing.0, landing.1);
    let cargo = client.call("list_cargo", json!({})).await.ok();
    let reserve_kg = options.effective_fuel_reserve_kg();
    let mut headroom =
        compute_fuel_headroom(held_kg.unwrap_or(0.0), cargo.as_ref(), per_cast_kg, return_casts, reserve_kg);
    let cut_off = options.trip_after_step(landing.0, landing.1).cut_off;
    if !cut_off.is_empty() {
        let vitals = client.call("get_vitals", json!({})).await.unwrap_or_default();
        let modules = client.call("list_modules", json!({})).await.unwrap_or_default();
        headroom.detached_kg = detached_fuel_kg(&cut_off, &fuel_by_tank(&vitals), &modules);
    }
    if let Err(reason) = check_bingo_fuel_for_cast(&headroom, this_cast_kg, label) {
        if let Some(ref sink) = options.log {
            sink.write(
                "decision",
                "bingo_fuel",
                json!({
                    "destination": label,
                    "this_cast_kg": this_cast_kg,
                    "post_cast_total_kg": (headroom.total_fuel_kg - this_cast_kg).max(0.0),
                    "headroom": headroom,
                    "reason": reason,
                }),
            );
        }
        bail!("{reason}");
    }
    report_cast_fuel_before_leaving(
        label,
        if this_cast_kg <= 0.0 { "laid_cast" } else { "cast" },
        this_cast_kg,
        headroom.bay_fuel_kg,
        Some(headroom.total_fuel_kg),
        return_casts,
        reserve_kg,
        headroom.bingo_floor_kg,
        options,
    );
    Ok(())
}

/// Keeps two casts in place of one from draining the bays below the mission or default escape reserve.
fn ensure_fuel_for_two_legs(
    label: &str,
    leg_kg: f64,
    held_kg: Option<f64>,
    options: &RunOptions,
) -> Result<()> {
    let total_kg = leg_kg * 2.0;
    if total_kg > MAX_SPLIT_TOTAL_FUEL_KG {
        bail!(
            "cast split refused for {label}: 2-leg fuel cost {total_kg:.0} kg exceeds {MAX_SPLIT_TOTAL_FUEL_KG:.0} kg split budget"
        );
    }
    let reserve_kg = if options.fuel_reserve_kg.is_some() {
        options.effective_fuel_reserve_kg()
    } else {
        SPLIT_FUEL_RESERVE_KG
    };
    if let Some(held_kg) = held_kg
        && total_kg > 0.0
    {
        if held_kg < total_kg {
            bail!(
                "cast split refused for {label}: 2-leg fuel cost {total_kg:.0} kg exceeds held {held_kg:.0} kg"
            );
        }
        if held_kg - total_kg < reserve_kg {
            bail!(
                "cast split refused for {label}: 2-leg fuel cost {total_kg:.0} kg would leave {:.0} kg (< {reserve_kg:.0} kg escape reserve)",
                (held_kg - total_kg).max(0.0)
            );
        }
        report_cast_fuel_before_leaving(
            label,
            "split_cast",
            total_kg,
            held_kg,
            None,
            options.return_casts.unwrap_or(0),
            reserve_kg,
            reserve_kg,
            options,
        );
    }
    Ok(())
}

/// Quote (and, when `probe_with_plot` is true, plotted break risk) for a candidate point hop.
/// `get_cast_quote` can report `arrival: 1.0` on open-space hops while `cast_plot` reveals
/// passage break probability; probing `cast_plot` when splitting after a plot refusal catches bad
/// waypoints before committing leg 1 without adding extra plots when `get_cast_quote` already
/// reports the risk.
async fn probe_point_hop_quote(
    client: &mut impl GhostClient,
    here: Vec3,
    to: Vec3,
    probe_with_plot: bool,
) -> Result<CastQuote> {
    let args = hop(here, to);
    let quote_val = client.call("get_cast_quote", args.clone()).await?;
    let parsed = parse_cast_quote(&quote_val).context("malformed midpoint get_cast_quote reply")?;
    if !probe_with_plot || parsed.may_break() || !parsed.castable {
        return Ok(parsed);
    }
    if let Ok(plot) = client.call("cast_plot", args).await {
        let _ = client.call("cast_abort", json!({})).await;
        if let Some(plot_parsed) = parse_cast_quote(&plot["plot"]["quote"])
            && (plot_parsed.may_break()
                || !plot_parsed.castable
                || quote_risk(&plot_parsed) > quote_risk(&parsed)
                || plot_parsed
                    .temperature_k
                    .is_some_and(|t| t > EXTREME_HEAT_EXTERNAL_K))
        {
            return Ok(plot_parsed);
        }
    }
    Ok(parsed)
}

fn quote_risk(q: &CastQuote) -> f64 {
    q.break_chance
        .or(q.miss_chance)
        .unwrap_or((1.0 - q.arrival).max(0.0))
}

fn candidate_hop_usable(
    q: &CastQuote,
    orig_risk: f64,
    is_last_split: bool,
) -> bool {
    if q.caustics || q.leaves_system || q.walled || q.over_capacity || q.no_generator || q.fuel_short {
        return false;
    }
    if q.temperature_k.is_some_and(|t| t > EXTREME_HEAT_EXTERNAL_K) {
        return false;
    }
    let risk = quote_risk(q);
    if is_last_split {
        evaluate_hop_quote(q, 0.95, false) == CastQuoteVerdict::Ready && risk < orig_risk - 0.05
    } else {
        risk <= 0.05 || risk < orig_risk - 0.05
    }
}

/// Resolves a 3D world position for a `gate_to` or `target_id` cast so long or mid-way-blocked
/// gate casts can split or dogleg through an intermediate open-space point just like `go_home`.
#[allow(clippy::too_many_arguments)]
async fn resolve_target_position(
    client: &mut impl GhostClient,
    solar_system_id: u64,
    atlas: Option<&ghost_world::Atlas>,
    here: Vec3,
    gate_to: Option<&str>,
    target_id: Option<u64>,
    args: &Value,
    quoted_distance_m: Option<f64>,
    allow_plot_probe: bool,
) -> Option<Vec3> {
    let want_gate = gate_to.map(normalize_gate_name);
    if let Ok(lm) = client.call("list_landmarks", json!({})).await {
        for entry in lm["landmarks"].as_array().into_iter().flatten() {
            let id_match = target_id.is_some()
                && (entry["item_id"]
                    .as_u64()
                    .or_else(|| entry["item_id"].as_str().and_then(|s| s.parse().ok()))
                    == target_id
                    || entry["ball_id"]
                        .as_u64()
                        .or_else(|| entry["ball_id"].as_str().and_then(|s| s.parse().ok()))
                        == target_id);
            let name_match = want_gate.as_deref().is_some_and(|want| {
                entry["kind"]
                    .as_str()
                    .is_some_and(|k| k.eq_ignore_ascii_case("stargate") || k.eq_ignore_ascii_case("gate"))
                    && entry["name"]
                        .as_str()
                        .is_some_and(|n| normalize_gate_name(n) == want)
            });
            if (id_match || name_match)
                && let Some(pos) = parse_vec3(&entry["position"])
            {
                return Some(pos);
            }
        }
    }
    if let (Some(at), Some(g)) = (atlas, gate_to)
        && let Some(lm) = at.find_landmark(solar_system_id, g, Some("gate"))
    {
        return Some(lm.position);
    }
    if allow_plot_probe && let Ok(plot) = client.call("cast_plot", args.clone()).await {
        let _ = client.call("cast_abort", json!({})).await;
        if let Some(dir) = parse_vec3(&plot["plot"]["direction"]).and_then(normalize)
            && let Some(dist) = plot["plot"]["quote"]["distance"]
                .as_f64()
                .or(quoted_distance_m)
                .filter(|d| d.is_finite() && *d >= CAST_FROM_M)
        {
            return Some(add(here, scale(dir, dist)));
        }
    }
    None
}

fn is_cast_emitter_module(module: &Value) -> bool {
    let group = module["group_name"].as_str().unwrap_or("");
    let kind = module["type_name"].as_str().unwrap_or("");
    group.eq_ignore_ascii_case("Cast Torch")
        || group.eq_ignore_ascii_case("Cast Controller")
        || kind.eq_ignore_ascii_case("Cast Torch")
        || kind.eq_ignore_ascii_case("Torchlighter")
}

fn is_torchlighter_module(module: &Value) -> bool {
    let group = module["group_name"].as_str().unwrap_or("");
    let kind = module["type_name"].as_str().unwrap_or("");
    group.eq_ignore_ascii_case("Cast Controller")
        || kind.eq_ignore_ascii_case("Torchlighter")
        || kind.to_ascii_lowercase().contains("torchlighter")
        || kind.to_ascii_lowercase().contains("cast vector controller")
}

fn is_cast_torch_module(module: &Value) -> bool {
    let group = module["group_name"].as_str().unwrap_or("");
    let kind = module["type_name"].as_str().unwrap_or("");
    group.eq_ignore_ascii_case("Cast Torch")
        || kind.eq_ignore_ascii_case("Cast Torch")
        || kind.to_ascii_lowercase().contains("cast torch")
}

/// Checks `list_module_links` when all cast emitters are online and `get_cast_quote` still
/// refuses with ship-outside-field. When a Torchlighter has explicit links to only a subset of
/// online Cast Torches, the game silently ignores all unlinked online Cast Torches. Unlinks the
/// partial links when `can_switch` allows ship changes (letting all online Cast Torches form the
/// field), or reports the exact partial-link mismatch.
async fn diagnose_or_fix_partial_torch_links(
    client: &mut impl GhostClient,
    emitters: &[&Value],
    label: &str,
    can_switch: bool,
    options: &RunOptions,
) -> Option<(bool, String)> {
    let controllers: Vec<u64> = emitters
        .iter()
        .filter(|m| m["online"].as_bool() == Some(true) && is_torchlighter_module(m))
        .filter_map(|m| m["module_id"].as_u64())
        .collect();
    let online_torches: Vec<u64> = emitters
        .iter()
        .filter(|m| m["online"].as_bool() == Some(true) && is_cast_torch_module(m))
        .filter_map(|m| m["module_id"].as_u64())
        .collect();
    if controllers.is_empty() || online_torches.len() < 2 {
        return None;
    }

    let torch_set: std::collections::HashSet<u64> = online_torches.iter().copied().collect();
    for tl_id in controllers {
        let Ok(links_val) = client
            .call("list_module_links", json!({"source_id": tl_id}))
            .await
        else {
            continue;
        };
        let mut linked_torches: Vec<u64> = Vec::new();
        let entries = links_val["modules"]
            .as_array()
            .or_else(|| links_val["links"].as_array())
            .or_else(|| links_val.as_array());
        if let Some(entries) = entries {
            for entry in entries {
                let role_linked = ["role", "link_mode", "state", "status"]
                    .into_iter()
                    .any(|k| entry[k].as_str().is_some_and(|v| v.eq_ignore_ascii_case("linked")));
                if let Some(mid) = entry["module_id"].as_u64()
                    && role_linked
                    && torch_set.contains(&mid)
                    && !linked_torches.contains(&mid)
                {
                    linked_torches.push(mid);
                }
                if entry["module_id"].as_u64() == Some(tl_id)
                    && let Some(ports) = entry["ports"].as_array()
                {
                    for port in ports {
                        for key in ["linked", "modules", "targets"] {
                            for item in port[key].as_array().into_iter().flatten() {
                                let mid = item
                                    .as_u64()
                                    .or_else(|| item["module_id"].as_u64())
                                    .or_else(|| item["target_id"].as_u64());
                                if let Some(mid) = mid
                                    && torch_set.contains(&mid)
                                    && !linked_torches.contains(&mid)
                                {
                                    linked_torches.push(mid);
                                }
                            }
                        }
                    }
                }
                if let (Some(src), Some(dst)) =
                    (entry["source_id"].as_u64(), entry["target_id"].as_u64())
                {
                    let other = if src == tl_id {
                        Some(dst)
                    } else if dst == tl_id {
                        Some(src)
                    } else {
                        None
                    };
                    if let Some(mid) = other
                        && torch_set.contains(&mid)
                        && !linked_torches.contains(&mid)
                    {
                        linked_torches.push(mid);
                    }
                }
            }
        }
        if linked_torches.is_empty() {
            continue;
        }
        let unlinked_torches: Vec<u64> = online_torches
            .iter()
            .copied()
            .filter(|id| !linked_torches.contains(id))
            .collect();
        if unlinked_torches.is_empty() {
            continue;
        }
        if can_switch {
            let mut unlinked_ok = Vec::new();
            let mut unlink_errs = Vec::new();
            for tid in &linked_torches {
                let res = client
                    .call("unlink_modules", json!({"source_id": tl_id, "target_id": tid}))
                    .await;
                let res = match res {
                    Ok(v) => Ok(v),
                    Err(_) => {
                        client
                            .call("unlink_modules", json!({"source_id": tid, "target_id": tl_id}))
                            .await
                    }
                };
                match res {
                    Ok(_) => unlinked_ok.push(*tid),
                    Err(err) => unlink_errs.push(format!("{tid}: {err:#}")),
                }
            }
            if !unlinked_ok.is_empty() && unlink_errs.is_empty() {
                options.log_decision(
                    "cast_emitters_unlinked",
                    json!({
                        "label": label,
                        "controller_id": tl_id,
                        "unlinked_torches": unlinked_ok,
                        "previously_excluded_torches": unlinked_torches,
                    }),
                );
                return Some((true, String::new()));
            }
            return Some((
                false,
                format!(
                    " (Torchlighter {tl_id} has explicit link(s) to Cast Torch {linked_torches:?}, causing the game to ignore unlinked online Cast Torch {unlinked_torches:?}; automatic unlink failed: {})",
                    unlink_errs.join("; ")
                ),
            ));
        }
        return Some((
            false,
            format!(
                " (Torchlighter {tl_id} has explicit link(s) to Cast Torch {linked_torches:?}, causing the game to ignore unlinked online Cast Torch {unlinked_torches:?}; unlink the partial link or link every online Cast Torch)"
            ),
        ));
    }
    None
}

/// Diagnoses `"Your ship does not fit inside its own field"` cast refusals and, when permitted by
/// `allowed_scopes` and spare ship power, brings offline Cast Torch / Cast Controller modules
/// online so the quote can be retried cleanly. Never touches unrelated modules.
pub async fn try_online_cast_emitters(
    client: &mut impl GhostClient,
    label: &str,
    allow_online: bool,
    options: &RunOptions,
) -> (bool, String) {
    let Ok(modules_val) = client.call("list_modules", json!({})).await else {
        return (false, String::new());
    };
    let emitters: Vec<&Value> = modules_val["modules"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|m| is_cast_emitter_module(m))
        .collect();
    if emitters.is_empty() {
        return (
            false,
            " (no Cast Torch or Cast Controller modules found in list_modules)".to_owned(),
        );
    }
    let total = emitters.len();
    let online_count = emitters
        .iter()
        .filter(|m| m["online"].as_bool() == Some(true))
        .count();
    let offline: Vec<&Value> = emitters
        .iter()
        .copied()
        .filter(|m| m["online"].as_bool() != Some(true))
        .collect();
    if offline.is_empty() {
        let can_switch = allow_online
            && (options.allowed_scopes.is_empty()
                || options.allowed_scopes.iter().any(|s| s == "ship"));
        if let Some(res) =
            diagnose_or_fix_partial_torch_links(client, &emitters, label, can_switch, options).await
        {
            return res;
        }
        return (
            false,
            format!(
                " (all {total} fitted cast emitter module(s) are already online; emitters may be bunched on one side of the hull or hull exceeds cast field size: spread Cast Torches across opposite facings)"
            ),
        );
    }
    let can_switch = allow_online
        && (options.allowed_scopes.is_empty()
            || options.allowed_scopes.iter().any(|s| s == "ship"));
    if !can_switch {
        return (
            false,
            format!(
                " ({} of {total} cast emitter module(s) offline; bring offline Cast Torch online via set_module_online)",
                offline.len()
            ),
        );
    }

    let spare_mw = client
        .call("get_vitals", json!({}))
        .await
        .ok()
        .and_then(|v| {
            let out = v["power_output"].as_f64()?;
            let load = v["power_load"].as_f64()?;
            (out.is_finite() && load.is_finite()).then_some((out - load).max(0.0))
        });
    let mut remaining_mw = spare_mw;
    let mut brought_online = Vec::new();
    let mut blocked_reasons = Vec::new();
    for m in &offline {
        let mid = &m["module_id"];
        if mid.is_null() {
            continue;
        }
        let kind = m["type_name"].as_str().unwrap_or("Cast Torch");
        if m["power_switch"].as_bool() == Some(false) {
            blocked_reasons.push(format!("{kind} {mid}: power_switch off"));
            continue;
        }
        if let Some(why) = m["offline_reason"].as_str().filter(|s| !s.trim().is_empty()) {
            blocked_reasons.push(format!("{kind} {mid}: {why}"));
            continue;
        }
        let draw_mw = m["power_draw"].as_f64().filter(|d| d.is_finite() && *d >= 0.0).unwrap_or(0.0);
        if let Some(spare) = remaining_mw
            && draw_mw > spare + 1e-6
        {
            blocked_reasons.push(format!("{kind} {mid}: needs {draw_mw:.2} MW, spare {spare:.2} MW"));
            continue;
        }
        match client
            .call("set_module_online", json!({"module_id": mid, "online": true}))
            .await
        {
            Ok(_) => {
                if let Some(spare) = remaining_mw.as_mut() {
                    *spare = (*spare - draw_mw).max(0.0);
                }
                brought_online.push(json!({"module_id": mid, "type_name": kind}));
            }
            Err(err) => {
                blocked_reasons.push(format!("{kind} {mid}: {err:#}"));
            }
        }
    }
    if !brought_online.is_empty() {
        options.log_decision(
            "cast_online_emitters",
            json!({
                "destination": label,
                "online_before": online_count,
                "total": total,
                "brought_online": brought_online,
            }),
        );
        return (true, String::new());
    }
    let why_suffix = if blocked_reasons.is_empty() {
        String::new()
    } else {
        format!(": {}", blocked_reasons.join("; "))
    };
    (
        false,
        format!(" ({} of {total} cast emitter module(s) offline{why_suffix})", offline.len()),
    )
}

/// Splits a long or mid-way-blocked point or gate hop into two (recursively up to four) clear legs
/// via a straight midpoint, a perpendicular dogleg around a mid-way obstacle, or (when going home
/// or casting to a Stargate) a shorter step fraction toward `to`.
#[allow(clippy::too_many_arguments)]
async fn execute_split_point_hop(
    client: &mut impl GhostClient,
    here: Vec3,
    to: Vec3,
    final_gate_to: Option<&str>,
    final_target_id: Option<u64>,
    label: &str,
    orig_quote: &CastQuote,
    snap: &SafetySnapshot,
    do_refuel: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
    split_depth: u8,
    going_home: bool,
    max_depth: u8,
    probe_with_plot: bool,
) -> Result<Value> {
    let orig_risk = quote_risk(orig_quote);
    let is_last_split = split_depth + 1 >= max_depth;
    let allow_short_steps = going_home || final_gate_to.is_some();
    let way = sub(to, here);
    let dist = norm(way);
    let line = normalize(way).context("cannot split zero-length cast")?;
    let mid = add(here, scale(way, 0.5));

    // 1. Straight midpoint (best total distance and lowest fuel when distance/scatter is the cause).
    let mid_parsed = probe_point_hop_quote(client, here, mid, probe_with_plot).await?;
    let mid_risk = quote_risk(&mid_parsed);
    let mut chosen: Option<(Vec3, CastQuote, bool)> = if options.check_destination(snap.solar_system_id, mid).is_ok()
        && candidate_hop_usable(&mid_parsed, orig_risk, is_last_split)
    {
        Some((mid, mid_parsed.clone(), false))
    } else {
        None
    };

    // 2. Perpendicular doglegs at midpoint (away from the star at the origin first) to route around
    //    a mid-way celestial or gravity well on the straight line.
    let perp = sub(mid, scale(line, dot(mid, line)));
    if chosen.is_none()
        && let Some(u) = (norm(perp) > norm(mid) * 1e-6)
            .then(|| normalize(perp))
            .flatten()
            .or_else(|| square_to(line))
    {
        let v = cross(line, u);
        let offset_m = (dist * 0.35).min(40.0e9);
        if offset_m >= CAST_FROM_M {
            for side in [u, v, scale(v, -1.0), scale(u, -1.0)] {
                let via = add(mid, scale(side, offset_m));
                if options.check_destination(snap.solar_system_id, via).is_err() {
                    continue;
                }
                if let Ok(q) = probe_point_hop_quote(client, here, via, probe_with_plot).await
                    && candidate_hop_usable(&q, orig_risk, is_last_split)
                {
                    chosen = Some((via, q, true));
                    break;
                }
            }
        }
    }

    // 3. When going home or casting to a Stargate, also try shorter step fractions (1/3, 1/4) so a
    //    ship stranded past 2x clear hop reach still walks cleanly in 3-4 clear hops.
    if chosen.is_none() && allow_short_steps {
        for frac in [1.0 / 3.0, 0.25] {
            let step_m = dist * frac;
            if step_m < CAST_FROM_M {
                continue;
            }
            let via = add(here, scale(way, frac));
            if options.check_destination(snap.solar_system_id, via).is_err() {
                continue;
            }
            if let Ok(q) = probe_point_hop_quote(client, here, via, probe_with_plot).await
                && candidate_hop_usable(&q, orig_risk, is_last_split)
            {
                chosen = Some((via, q, false));
                break;
            }
        }
    }

    let Some((via, via_parsed, is_dogleg)) = chosen else {
        bail!(
            "cast split refused for {label}: midpoint did not cleanly lower break/miss risk (full={:.1}%, mid={:.1}%){}",
            orig_risk * 100.0,
            mid_risk * 100.0,
            cast_block_detail(here, Some(to), Some(orig_quote)),
        );
    };

    let leg_fuel_kg = via_parsed.fuel_kg.or(orig_quote.fuel_kg).unwrap_or(0.0);
    let held_fuel_kg = via_parsed.fuel_held_kg.or(orig_quote.fuel_held_kg).or(snap.fuel);
    if !going_home {
        ensure_fuel_for_two_legs(label, leg_fuel_kg, held_fuel_kg, options)?;
        if leg_fuel_kg > 0.0 && (options.overlay.fuel.bingo_enforced() || options.has_fuel_override()) {
            let landing = (
                options.system_after_cast(snap.solar_system_id, final_gate_to, final_target_id),
                final_gate_to.is_none().then_some(to),
            );
            let live_per_cast = if leg_fuel_kg > 10.0 {
                leg_fuel_kg
            } else {
                options.overlay.fuel.effective_per_cast_kg()
            };
            ensure_fuel_for_return(
                client,
                label,
                leg_fuel_kg * 2.0,
                live_per_cast,
                landing,
                held_fuel_kg,
                options,
            )
            .await?;
        }
    } else if let Some(held) = held_fuel_kg
        && leg_fuel_kg > 0.0
        && held < leg_fuel_kg * 2.0
    {
        bail!(
            "cast split refused for {label}: 2-leg fuel cost {:.0} kg exceeds held {:.0} kg",
            leg_fuel_kg * 2.0,
            held
        );
    }

    options.log_decision(
        "cast_split_waypoint",
        json!({
            "via": via,
            "dogleg": is_dogleg,
            "orig_risk": orig_risk,
            "via_risk": quote_risk(&via_parsed),
            "split_depth": split_depth,
        }),
    );

    let leg1 = on_heap(|| {
        execute_cast_depth(
            client,
            None,
            Some(via),
            None,
            false,
            baseline_hull_damage,
            options,
            split_depth + 1,
            going_home,
            Some(max_depth),
        )
    })
    .await?;
    let leg2 = on_heap(|| {
        if final_gate_to.is_some() || final_target_id.is_some() {
            execute_cast_depth(
                client,
                final_gate_to,
                None,
                final_target_id,
                do_refuel,
                baseline_hull_damage,
                options,
                split_depth + 1,
                going_home,
                Some(max_depth),
            )
        } else {
            execute_cast_depth(
                client,
                None,
                Some(to),
                None,
                do_refuel,
                baseline_hull_damage,
                options,
                split_depth + 1,
                going_home,
                Some(max_depth),
            )
        }
    })
    .await
    .map_err(|error| {
        if error.is::<Interrupted>() {
            return error;
        }
        let msg = format!("{CAST_UNREACHABLE} after midpoint split for {label}: {error:#}");
        if error.is::<NoWay>() {
            NoWay(msg).into()
        } else {
            anyhow::anyhow!(msg)
        }
    })?;
    let legs = leg1["legs"].as_u64().unwrap_or(1) + leg2["legs"].as_u64().unwrap_or(1);
    Ok(json!({
        "destination": label,
        "arrival": leg2["arrival"],
        "landing_spread_m": leg2["landing_spread_m"],
        "short_m": leg2["short_m"],
        "split": true,
        "dogleg": is_dogleg,
        "legs": legs,
    }))
}

/// Splits a high-spread hot cast that hit a blind-arrival capacitor shortfall into shorter hops
/// whose smaller landing spread fits the ship's capacitor budget.
#[allow(clippy::too_many_arguments)]
async fn execute_split_hot_cap_hop(
    client: &mut impl GhostClient,
    here: Vec3,
    to: Vec3,
    final_gate_to: Option<&str>,
    final_target_id: Option<u64>,
    label: &str,
    orig_spread_m: f64,
    orig_fuel_kg: Option<f64>,
    orig_held_fuel_kg: Option<f64>,
    snap: &SafetySnapshot,
    thermal: &crate::exec::gate::SystemStarThermal,
    salves: u32,
    fitted_leap_mps: Option<f64>,
    do_refuel: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
    split_depth: u8,
    going_home: bool,
    max_depth: u8,
) -> Result<Value> {
    let way = sub(to, here);
    let dist = norm(way);
    let line = normalize(way).context("cannot split zero-length cast")?;
    let mid = add(here, scale(way, 0.5));

    let mut candidates: Vec<(Vec3, bool)> = Vec::new();
    for frac in HOT_CAP_SPLIT_FRACTIONS {
        candidates.push((add(here, scale(way, frac)), false));
    }
    let perp = sub(mid, scale(line, dot(mid, line)));
    if let Some(u) = (norm(perp) > norm(mid) * 1e-6)
        .then(|| normalize(perp))
        .flatten()
        .or_else(|| square_to(line))
    {
        let v = cross(line, u);
        let offset_m = (dist * 0.35).min(40.0e9);
        if offset_m >= CAST_FROM_M {
            for side in [u, v, scale(v, -1.0), scale(u, -1.0)] {
                candidates.push((add(mid, scale(side, offset_m)), true));
            }
        }
    }

    let mut chosen: Option<(Vec3, CastQuote, bool)> = None;
    for (via, is_dogleg) in candidates {
        let leg1_m = norm(sub(via, here));
        let leg2_m = norm(sub(to, via));
        if leg1_m < HOP_MIN_M || leg2_m >= dist {
            continue;
        }
        if options.check_destination(snap.solar_system_id, via).is_err() {
            continue;
        }
        let Ok(q) = probe_point_hop_quote(client, here, via, false).await else {
            continue;
        };
        if !q.castable || q.arrival < 0.90 || q.landing_spread_m + 1.0 >= orig_spread_m {
            continue;
        }
        let via_dest_k_opt = thermal
            .worst_case_sunlit_k(via, q.landing_spread_m)
            .or(q.temperature_k);
        let (via_dest_k, via_dest_k_known) = match via_dest_k_opt {
            Some(k) => (k, true),
            None => (snap.external_k, false),
        };
        let (via_dec, _) = snap.certify_cast_with_budget(
            Some(via),
            q.landing_spread_m,
            via_dest_k,
            via_dest_k_known,
            salves,
            options.effective_avoid_zones(),
            options.atlas.as_ref(),
            fitted_leap_mps,
            q.fuel_kg.or(orig_fuel_kg),
            options.effective_max_shell_injuries(),
        );
        if matches!(via_dec, SafetyDecision::Allow { .. }) {
            chosen = Some((via, q, is_dogleg));
            break;
        }
    }

    let Some((via, via_parsed, is_dogleg)) = chosen else {
        bail!(
            "no shorter cast hop shrank spread below {:.0} km into capacitor budget",
            orig_spread_m / 1_000.0
        );
    };

    let leg_fuel_kg = via_parsed.fuel_kg.or(orig_fuel_kg).unwrap_or(0.0);
    let held_fuel_kg = via_parsed.fuel_held_kg.or(orig_held_fuel_kg).or(snap.fuel);
    if !going_home {
        ensure_fuel_for_two_legs(label, leg_fuel_kg, held_fuel_kg, options)?;
        if leg_fuel_kg > 0.0 && (options.overlay.fuel.bingo_enforced() || options.has_fuel_override()) {
            let landing = (
                options.system_after_cast(snap.solar_system_id, final_gate_to, final_target_id),
                final_gate_to.is_none().then_some(to),
            );
            let live_per_cast = if leg_fuel_kg > 10.0 {
                leg_fuel_kg
            } else {
                options.overlay.fuel.effective_per_cast_kg()
            };
            ensure_fuel_for_return(
                client,
                label,
                leg_fuel_kg * 2.0,
                live_per_cast,
                landing,
                held_fuel_kg,
                options,
            )
            .await?;
        }
    } else if let Some(held) = held_fuel_kg
        && leg_fuel_kg > 0.0
        && held < leg_fuel_kg * 2.0
    {
        bail!(
            "2-leg fuel cost {:.0} kg exceeds held {:.0} kg",
            leg_fuel_kg * 2.0,
            held
        );
    }

    options.log_decision(
        "cast_split_waypoint",
        json!({
            "reason": "blind_arrival_cap_shortfall",
            "via": via,
            "dogleg": is_dogleg,
            "orig_spread_m": orig_spread_m,
            "via_spread_m": via_parsed.landing_spread_m,
            "split_depth": split_depth,
        }),
    );

    let leg1 = on_heap(|| {
        execute_cast_depth(
            client,
            None,
            Some(via),
            None,
            false,
            baseline_hull_damage,
            options,
            split_depth + 1,
            going_home,
            Some(max_depth),
        )
    })
    .await?;
    let leg2 = on_heap(|| {
        if final_gate_to.is_some() || final_target_id.is_some() {
            execute_cast_depth(
                client,
                final_gate_to,
                None,
                final_target_id,
                do_refuel,
                baseline_hull_damage,
                options,
                split_depth + 1,
                going_home,
                Some(max_depth),
            )
        } else {
            execute_cast_depth(
                client,
                None,
                Some(to),
                None,
                do_refuel,
                baseline_hull_damage,
                options,
                split_depth + 1,
                going_home,
                Some(max_depth),
            )
        }
    })
    .await?;
    let legs = leg1["legs"].as_u64().unwrap_or(1) + leg2["legs"].as_u64().unwrap_or(1);
    Ok(json!({
        "destination": label,
        "arrival": leg2["arrival"],
        "landing_spread_m": leg2["landing_spread_m"],
        "short_m": leg2["short_m"],
        "split": true,
        "dogleg": is_dogleg,
        "legs": legs,
    }))
}

/// Formats diagnostic quote/star-proximity details for an unreachable or blocked cast error.
pub fn cast_block_detail(here: Vec3, to: Option<Vec3>, quote: Option<&CastQuote>) -> String {
    let mut parts = Vec::new();
    if let Some(q) = quote {
        if q.distance_m > 0.0 {
            parts.push(format!("dist {:.1} Gm", q.distance_m / 1.0e9));
        }
        parts.push(format!("arrival {:.0}%", q.arrival.clamp(0.0, 1.0) * 100.0));
        if let Some(bc) = q.break_chance {
            parts.push(format!("break {:.0}%", bc.clamp(0.0, 1.0) * 100.0));
        }
        if q.landing_spread_m >= 1.0e6 {
            parts.push(format!("spread {:.1} Gm", q.landing_spread_m / 1.0e9));
        }
        if let Some(fathom) = q.min_reach_m {
            parts.push(format!("reach {:.2} Gm", fathom / 1.0e9));
        }
        if let Some(ref w) = q.warning {
            parts.push(w.clone());
        }
    }
    if let Some(dest) = to {
        let way = sub(dest, here);
        let len_sq = dot(way, way);
        if len_sq > 1.0 {
            let t = (-dot(here, way) / len_sq).clamp(0.0, 1.0);
            if t > 0.0 && t < 1.0 {
                let closest_m = norm(add(here, scale(way, t)));
                if closest_m < 15.0e9 {
                    parts.push(format!("line passes {:.1} Gm from star", closest_m / 1.0e9));
                }
            }
        }
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!(" ({})", parts.join(", "))
    }
}

/// Why the ship cannot cast `to` a goal when that cast would break. Right beside the ship something may be in the way,
/// such as the rock it hides behind. Then a cast to a nearer point in the same direction would break as well, which it
/// would not when the destination itself is forbidden. Sites and gates (no `to`) never are.
async fn no_way(
    client: &mut impl GhostClient,
    here: Vec3,
    to: Option<Vec3>,
    label: &str,
    quote: Option<&CastQuote>,
) -> anyhow::Error {
    let is_blocked_here = match to {
        None => true,
        Some(to) => {
            let way = sub(to, here);
            let distance = norm(way);
            let nearer_m = (distance * 0.5).min(NEARER_POINT_M);
            would_break(client, here, add(here, scale(way, nearer_m / distance.max(1.0)))).await == Some(true)
        }
    };
    let why = if is_blocked_here { CAST_WAY_BLOCKED } else { CAST_UNREACHABLE };
    let detail = cast_block_detail(here, to, quote);
    NoWay(format!("{why} for {label}{detail}")).into()
}

/// Whether the game says of a quoted cast that it will probably break.
fn breaks(quote: &Value) -> bool {
    parse_cast_quote(quote).is_some_and(|quote| quote.may_break())
}

/// Whether a cast from `here` to `place` would probably break, when the game quotes one. It quotes the way to any place,
/// and with a plot the line on which the cast will fly. Either may be the only one to say that it breaks.
async fn would_break(client: &mut impl GhostClient, here: Vec3, place: Vec3) -> Option<bool> {
    let args = hop(here, place);
    let quote = client.call("get_cast_quote", args.clone()).await.unwrap_or_default();
    if parse_cast_quote(&quote)?.may_break() {
        return Some(true);
    }
    let plot = client.call("cast_plot", args).await.unwrap_or_default();
    let _ = client.call("cast_abort", json!({})).await;
    Some(breaks(&plot["plot"]["quote"]))
}

/// Why a cast to `label` cannot go, when the game says with this `quote` that something is in its way.
fn blocked(quote: &Value, label: &str) -> Option<anyhow::Error> {
    breaks(quote).then(|| NoWay(format!("{CAST_WAY_BLOCKED} for {label}")).into())
}

/// Why the cast that `args` order, plotted in this direction, must not go, when its plot has this `status`. A ship in
/// danger asks nothing more before it commits the cast, but looks once more while that charges.
pub async fn why_not_now(
    client: &mut impl GhostClient,
    args: &Value,
    status: &Value,
    way: Option<Vec3>,
    label: &str,
    options: &RunOptions,
) -> Option<anyhow::Error> {
    let is_charging = status["charging"] == true;
    let as_plotted = blocked(&status["plot"]["quote"], label);
    if as_plotted.is_some() || options.is_fleeing && !is_charging {
        return as_plotted;
    }
    let mut asked = vec![("get_cast_quote", args.clone())];
    if is_charging {
        // They tell where the ship will come to rest. Before the commit that would hold it up, now it costs no time.
        asked.extend(["get_ship_state", "get_ship_stats"].map(|read| (read, json!({}))));
    }
    let mut replies = client.call_batch(&asked).await.unwrap_or_default().into_iter().map(Result::unwrap_or_default);
    let mut reply = || replies.next().unwrap_or_default();
    let (mut quote, ship, stats) = (reply(), reply(), reply());
    // A plotted point hop carries its weighed payload on `status["plot"]["quote"]["payload_kg"]`,
    // whereas an unplotted `get_cast_quote` for `target_id: 0` can omit carried ships.
    if let Some(plot_payload) = status["plot"]["quote"]["payload_kg"].as_f64() {
        let cur_payload = quote["payload_kg"].as_f64().unwrap_or(0.0);
        if plot_payload > cur_payload {
            quote["payload_kg"] = json!(plot_payload);
        }
    }
    let from_here = blocked(&quote, label);
    if from_here.is_some() {
        return from_here;
    }
    if let Some(way) = way
        && is_blocked_from_rest(client, way, &quote, &ship, tau_s(&stats), options).await
    {
        return Some(NoWay(format!("{CAST_WAY_BLOCKED} for {label}")).into());
    }
    match wrong_company(client, &quote, options).await {
        _ if options.is_fleeing => None,
        // Until the commit nobody has started anything, so then the cast waits for what cannot be told.
        Err(unread) => (!is_charging).then_some(unread),
        Ok(company) => company.map(|why| anyhow!(why)),
    }
}

/// Whether something is in the way of the cast of this `quote` from where the ship, in this state, will come to rest. The
/// cast leaves from there, in the direction in which it was plotted, but the game tells only what is in the way from where
/// the ship is now. So this asks for the ways from here to places along the other line, each up to where the next takes
/// over. An escape's cast that left 280 m beside its line ran into a rock 55 km ahead.
async fn is_blocked_from_rest(
    client: &mut impl GhostClient,
    way: Vec3,
    quote: &Value,
    ship: &Value,
    tau_s: f64,
    options: &RunOptions,
) -> bool {
    let drift = scale(parse_vec3(&ship["velocity"]).unwrap_or_default(), tau_s);
    let beside_m = norm(cross(drift, way));
    if beside_m < LEAVES_BESIDE_M {
        return false;
    }
    let [from_m, to_m] = LOOKS_AHEAD_M;
    let apart = (to_m / from_m).powf(1.0 / (LOOKS_AHEAD - 1) as f64);
    let ahead_m = (0..LOOKS_AHEAD).map(|look| from_m * apart.powi(look as i32));
    let ends_m = quote["distance"].as_f64().unwrap_or(f64::INFINITY);
    let ahead_m: Vec<f64> = ahead_m.filter(|ahead_m| *ahead_m < ends_m).collect();
    let here = parse_vec3(&ship["position"]).unwrap_or_default();
    let looks = ahead_m.iter().map(|ahead_m| {
        let line = scale(add(drift, scale(way, *ahead_m)), apart.sqrt());
        let to = add(here, line);
        ("get_cast_quote", json!({"target_id": 0, "x": to[0], "y": to[1], "z": to[2], "distance": norm(line)}))
    });
    let quotes = client.call_batch(&looks.collect::<Vec<_>>()).await.unwrap_or_default();
    let met = quotes.iter().zip(&ahead_m).find(|(quote, _)| quote.as_ref().is_ok_and(breaks));
    if let Some((_, ahead_m)) = met {
        options.log_decision("cast_drifts_behind", json!({"beside_m": beside_m.round(), "ahead_m": ahead_m.round()}));
    }
    met.is_some()
}

/// What is wrong with the ships near this one for a cast: one is [too near](too_near), which does not matter to a ship in
/// danger, or one that is to come along is not beside this one. Once the `quote` is that of a plotted cast, its payload
/// also tells of an empty hull that would come along, or that none of those does who are to: with somebody along it
/// weighs more than this ship alone. The game weighs it anew only a while after a plot.
async fn wrong_company(
    client: &mut impl GhostClient,
    quote: &Value,
    options: &RunOptions,
) -> Result<Option<String>> {
    let (limits, along) = (&options.limits, &options.along);
    let mut beside = ships_near(client, limits.cast_clearance_m).await?;
    if let Some(ship) = too_near(&beside, along, limits).filter(|_| !options.is_fleeing) {
        return Ok(Some(keeps_away(ship, limits)));
    }
    beside.retain(|ship| ship["npc"] != true && distance_m(ship) < BESIDE_M);
    if let Some(name) = missing(&beside, along) {
        return Ok(Some(format!("{name} {NOT_WITHIN_CARRY}")));
    }
    if beside.is_empty() || quote.is_null() {
        return Ok(None);
    }
    let stats = client.call("get_ship_stats", json!({})).await?;
    let ship = LeapShipParams::from_ship_stats_json(&stats, 0.0, false, 0);
    let own_kg = ship.context("get_ship_stats tells no mass")?.mass_kg;
    let Some(payload_kg) = quote["payload_kg"].as_f64().filter(|kg| *kg > (1.0 + PAYLOAD_SLACK) * own_kg) else {
        let is_alone = || {
            let mut details = format!(
                "payload={:.0} kg, own={:.0} kg",
                quote["payload_kg"].as_f64().unwrap_or(0.0),
                own_kg,
            );
            if let Some(cap) = quote["capacity_kg"].as_f64() {
                details.push_str(&format!(", capacity={cap:.0} kg"));
            }
            if let Some(over) = quote["over_capacity"].as_bool() {
                details.push_str(&format!(", over_capacity={over}"));
            }
            if let Some(dist) = quote["distance"].as_f64() {
                details.push_str(&format!(", distance={dist:.0} m"));
            }
            format!(
                "the game does not count {} in, who is {STAYS_BEHIND} ({details}; whole passenger hull must fit inside the cast field, or be docked/merged, or share overlapping online Cast Torches)",
                along.join(" or "),
            )
        };
        return Ok((!along.is_empty()).then(is_alone));
    };
    let Some(ship) = unnamed(&beside, along) else { return Ok(None) };
    let (name, away_m) = (name_of(ship), distance_m(ship));
    let who = json!({"ship": name, "distance_m": away_m.round(), "payload_kg": payload_kg, "own_kg": own_kg,
        "goes": options.is_fleeing});
    options.log_decision("cast_would_carry", who);
    Ok(Some(format!("{WOULD_CARRY} {name}, {away_m:.0} m away")))
}

/// Gets away from the ship near this one that keeps a cast from starting: by Leap when it has one, which takes some 20 s,
/// and otherwise at sublight straight away from the other one, which takes some 40 s over 2.5 km. Refuses when the sun
/// leaves no time for that.
pub async fn leave_behind(
    client: &mut impl GhostClient,
    left: &mut Vec<Vec3>,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let snap = read_safety_snapshot(client, &ctx.limits).await?;
    let here = snap.position.context("ship position unavailable")?;
    left.push(here);
    let clear_m = ctx.limits.cast_clearance_m;
    let near = ships_near(client, clear_m).await?;
    let hull = || near.iter().find(|ship| ship["npc"] != true && distance_m(ship) < BESIDE_M);
    let somebody = too_near(&near, &[], &ctx.limits).map(|ship| (ship, clear_m));
    let Some((other, clear_m)) = somebody.or_else(|| hull().map(|ship| (ship, BESIDE_M))) else {
        return Ok(());
    };
    let away_m = distance_m(other);
    ctx.options.log_decision("cast_too_near", json!({"ship": name_of(other), "distance_m": away_m.round()}));
    let at = json!({"ball_id": other["ball_id"]});
    let asks = [("get_direction", at), ("list_abilities", json!({})), ("get_ship_stats", json!({}))];
    let mut replies = client.call_batch(&asks).await?.into_iter().map(Result::unwrap_or_default);
    let mut next = || replies.next().unwrap_or_default();
    let toward = parse_vec3(&next()["direction"]).context("get_direction missing direction")?;
    // All that counts here is how long the flight takes and how hot the ship gets meanwhile.
    let mut world = snap.to_world_state(&[]);
    ctx.options.add_known_shade(snap.solar_system_id, &mut world);
    world.ship_params.has_online_leap = parse_abilities(&next()).leap_usable;
    count_with(&mut world.ship_params, Some(&next()), None);
    // A flight at sublight may end twice its gap from the place.
    let clear_m = clear_m + 2.0 * POINT_GAP_M;
    let leap_m = clear_m + ASIDE_GAP_M;
    if can_leap_aside(&world, &ctx.limits, leap_m) {
        match fly_away(client, &snap, toward, leap_m, ctx).await {
            Err(err) if err.is::<NoWay>() => {}
            flown => return flown,
        }
    }
    let ship = &world.ship_params;
    if !stands_the_sun(&world, &ctx.limits, (clear_m - away_m) / ship.cruise_speed_mps + ship.tau_s()) {
        bail!("the sun leaves no time to get away from there");
    }
    travel_point_multihop(client, add(here, scale(toward, away_m - clear_m)), POINT_GAP_M, ctx).await?;
    Ok(())
}

/// Goes to where nothing may be in the way of a cast to `to`. Which ways are clear is known only from quotes: the
/// game does not list everything that can block one. The ship flies aside by Leap, or it casts to open space, which
/// takes the fuel of one more cast. Returns where such a cast went.
#[allow(clippy::too_many_arguments)]
async fn go_round(
    client: &mut impl GhostClient,
    to: Option<Vec3>,
    snap: &SafetySnapshot,
    world: &WorldState,
    chain: &ChainState,
    left: &mut Vec<Vec3>,
    left_structure: &mut bool,
    ctx: &mut ExecContext<'_>,
) -> Result<Option<Vec3>> {
    if !*left_structure {
        *left_structure = true;
        if on_heap(|| leave_structure_for_cast(client, ctx)).await? {
            return Ok(None);
        }
    }
    let options = ctx.options;
    if options.along.is_empty()
        && left.len() < FLIGHTS_ASIDE
        && chain.is_closed()
        && can_leap_aside(world, &options.limits, LONGEST_LOOK_M)
    {
        let line = to.zip(snap.position).and_then(|(to, here)| normalize(sub(to, here)));
        return match fly_aside(client, snap, line, left, ctx).await {
            Err(err) if !err.is::<NoWay>() => Err(err),
            _ => Ok(None),
        };
    }
    let going_home =
        options.exempt_from_bingo || options.overlay.fuel.is_at_home_point(snap.solar_system_id, to);
    if !going_home {
        let per_cast_kg = options.overlay.fuel.effective_per_cast_kg();
        ensure_fuel_for_two_legs("a blocked way", per_cast_kg, snap.fuel, options)
            .map_err(|refused| NoWay(format!("{CAST_WAY_BLOCKED}: {refused}")))?;
    }
    let via = cast_to_cold_space(client, world, options)
        .await
        .with_context(|| format!("{CAST_WAY_BLOCKED}, and open space is out of reach"))?;
    has_come_along(client, &options.along, "open space", options).await?;
    if let Some(ref sink) = options.log {
        sink.write("decision", "cast_way_blocked", json!({"via": via, "by": "cast"}));
    }
    Ok(Some(via))
}

/// Whether the ship has a Leap and [stands the sun](stands_the_sun) while it flies this far aside with it.
fn can_leap_aside(world: &WorldState, limits: &SafetyLimits, far_m: f64) -> bool {
    let leap = simulate_leap_leg(&world.ship_params, far_m, 0.0, 0.0, false);
    world.ship_params.has_online_leap && stands_the_sun(world, limits, leap.total_flight_s)
}

/// Whether the ship can fly for this long and then turn for its cast within the Shell grace budget.
fn stands_the_sun(world: &WorldState, _limits: &SafetyLimits, flies_s: f64) -> bool {
    if world.overheat_at_k <= 0.0 {
        return true;
    }
    let cal = SafetyCalibration::default();
    let mut thermal = world.thermal_model();
    thermal.flight_offset_k = cal.leap_heat_offset_k;
    let proj = ghost_world::thermal::predict_shell_heat_exposure(
        &thermal,
        world.internal_k,
        world.heat_grace,
        world.heat_triggered,
        world.overheat_at_k,
        flies_s + ASIDE_TURNS_S,
        0,
        30.0,
        false,
    );
    !proj.triggers_injury
        && proj.peak_grace <= ghost_world::thermal::SAFE_PEAK_GRACE + 1e-4
        && proj.peak_internal_k < cal.critical_temp_ceiling_k
}

/// A plotted cast that the ship is lined up for.
struct LinedUp {
    /// How the last cast before it went.
    prior_arrival: Option<Value>,
    distance_m: Option<f64>,
    landing_spread_m: Option<f64>,
    /// Which way it goes, from wherever the ship is by then.
    way: Option<Vec3>,
}

enum CastAlignOutcome {
    Aligned(LinedUp),
    /// The cast must not go from here, for this reason, with the plotted quote when available.
    Refused(anyhow::Error, Option<Box<CastQuote>>),
    Stopped(String),
    Preempted { context: String, reasons: Vec<String> },
}

/// What a plotted cast that cannot be committed yet waits for.
fn awaited(status: &CastStatus) -> String {
    let left_s = status.phase_left_s.unwrap_or(0.0);
    match (status.off_rad, status.phase_name.as_deref()) {
        (_, phase) if status.under_way() => {
            format!("another cast to end ({}, {left_s:.1} s left)", phase.unwrap_or("charging"))
        }
        (Some(off), _) => format!("the ship to turn ({off:.3} rad off)"),
        (None, _) => "a plot that lines up".into(),
    }
}

/// Why no cast goes from behind a shield.
pub const SHIELDED: &str = "held_still (a Displacement Shield holds the ship, and a `shield down` step lowers it)";

/// Plots a cast and waits for alignment (`plot.aligned == true`) while beating `LeaseHeartbeat`,
/// re-plotting once on turn stall, failing fast on `held_still` (Mass Displacement Shield), and
/// enforcing a hard alignment timeout so a cast never hangs.
async fn align_cast_plot(
    client: &mut impl GhostClient,
    args: &Value,
    label: &str,
    check_inflight: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<CastAlignOutcome> {
    let plot_res = match client.call("cast_plot", args.clone()).await {
        Ok(v) => v,
        Err(err) => {
            let text = format!("{err:#}");
            let low = text.to_ascii_lowercase();
            if low.contains("held_still")
                || low.contains("displacement shield")
                || low.contains("not_held_still")
            {
                bail!("cast_plot refused for {label}: {SHIELDED}: {text}");
            }
            return Err(err);
        }
    };
    if plot_res["shielded"] == true {
        bail!("cast_plot refused for {label}: {SHIELDED}");
    }
    // The answer already tells of something in the way, before the ship turns.
    if let Some(why) = blocked(&plot_res["plot"]["quote"], label) {
        let plot_quote = parse_cast_quote(&plot_res["plot"]["quote"]).map(Box::new);
        let _ = client.call("cast_abort", json!({})).await;
        return Ok(CastAlignOutcome::Refused(why, plot_quote));
    }

    let poll_wait = options.poll_interval.min(Duration::from_secs(2));
    let mut patience = Patience::new(options.max_flight_polls.clamp(1, 60), poll_wait);
    let mut stall = Patience::new(STALLED_ALIGN_POLLS, poll_wait);
    let align_started = Instant::now();
    let mut best_off = f64::INFINITY;
    let mut turn = Trend::default();
    let mut last_turn_progress = Instant::now();
    let mut replotted = false;
    let mut waited_for = "a readable cast status".to_owned();

    loop {
        let mut wait = poll_wait;
        if check_inflight && let Some((is_stop, reason)) = pending_signal(options, &options.limits) {
            if is_stop {
                return Ok(CastAlignOutcome::Stopped(reason));
            }
            return Ok(CastAlignOutcome::Preempted {
                context: "cast aborted before commit by Pipe 1 combat signal".into(),
                reasons: vec![reason],
            });
        }

        let st = client.call("get_cast_status", json!({})).await?;
        let Some(parsed) = parse_cast_status(&st) else {
            if patience.wait(client, &[], wait).await {
                continue;
            }
            break;
        };
        if parsed.shielded {
            let _ = client.call("cast_abort", json!({})).await;
            bail!("cast aborted while aligning for {label}: {SHIELDED}");
        }
        waited_for = awaited(&parsed);
        match next_cast_action(&parsed, false, None) {
            CastProgress::ReadyToCommit => {
                let way = parse_vec3(&st["plot"]["direction"]);
                match why_not_now(client, args, &st, way, label, options).await {
                    Some(why) if why.to_string().contains(STAYS_BEHIND) && align_started.elapsed() < WEIGHED_WITHIN => {
                        wait = up_to(SOON, poll_wait);
                    }
                    Some(why) => {
                        let plot_quote = parse_cast_quote(&st["plot"]["quote"]).map(Box::new);
                        let _ = client.call("cast_abort", json!({})).await;
                        return Ok(CastAlignOutcome::Refused(why, plot_quote));
                    }
                    None => {
                        let prior_arrival = st.get("arrival").filter(|a| !a.is_null()).cloned();
                        let distance_m = st["plot"]["quote"]["distance"].as_f64();
                        let landing_spread_m = st["plot"]["quote"]["landing_spread"].as_f64();
                        return Ok(CastAlignOutcome::Aligned(LinedUp {
                            prior_arrival,
                            distance_m,
                            landing_spread_m,
                            way,
                        }));
                    }
                }
            }
            // (without a plot, `Stopped` is what is left of an earlier cast)
            CastProgress::NeedPlot | CastProgress::Stopped => {
                if !replotted {
                    replotted = true;
                    let _ = client.call("cast_plot", args.clone()).await;
                } else {
                    break;
                }
            }
            _ => {
                if align_started.elapsed() >= CAST_ALIGN_TIMEOUT {
                    break;
                }
                if let (Some(off), Some(circle)) = (parsed.off_rad, parsed.circle_rad) {
                    wait = turn.due(off - circle, poll_wait);
                }
                let mut made_turn_progress = false;
                if let Some(off) = parsed.off_rad {
                    if off < best_off - 0.01 {
                        best_off = off;
                        last_turn_progress = Instant::now();
                        made_turn_progress = true;
                    } else if !replotted && last_turn_progress.elapsed() >= CAST_TURN_STALL_TIMEOUT
                    {
                        replotted = true;
                        last_turn_progress = Instant::now();
                        let _ = client.call("cast_plot", args.clone()).await;
                    }
                }
                // Build 3871971: `aligning` is false both when nothing turns (stalled) and when
                // self-turning Emitters slew on their own (`off_rad` still decreasing). Abort fast
                // only when `aligning == false` AND `off_rad` is not improving.
                if parsed.aligning == Some(false) && !made_turn_progress {
                    let hopeless = !stall.lasts(wait);
                    if !replotted {
                        replotted = true;
                        last_turn_progress = Instant::now();
                        let _ = client.call("cast_plot", args.clone()).await;
                    } else if hopeless {
                        let _ = client.call("cast_abort", json!({})).await;
                        bail!(
                            "cast plot is not aligning for {label} (plot.aligning=false and stalled)"
                        );
                    }
                } else {
                    stall = Patience::new(STALLED_ALIGN_POLLS, poll_wait);
                }
            }
        }

        if !patience.wait(client, &[], wait).await {
            break;
        }

        if check_inflight {
            let cur = read_safety_snapshot(client, &options.limits).await?;
            if let Err(reasons) = check_step_snapshot(
                client,
                &cur,
                baseline_hull_damage,
                &options.limits,
                options,
            ) {
                return Ok(CastAlignOutcome::Preempted {
                    context: "cast aborted before commit for safety".into(),
                    reasons,
                });
            }
        }
    }

    let _ = client.call("cast_abort", json!({})).await;
    bail!(
        "cast not ready to commit after {}s for {label}: waited for {waited_for}",
        align_started.elapsed().as_secs()
    );
}

/// Why a landed cast failed, if it did. A cast that our own Locus caught, or the gate it went to, arrived.
/// The game does not tell whose Locus it was, but it sets the ship down in front of it, so what caught the
/// cast is the nearest ship or gate.
pub async fn landing_failure(client: &mut impl GhostClient, landed: &CastStatus) -> Option<String> {
    let reason = cast_arrival_failure_reason(landed)?;
    if !landed.caught() {
        return Some(reason);
    }
    // Celestials, which gates are, and ships.
    let query = json!({"distance": 300_000.0, "category_ids": [2, 6]});
    let nearby = client.call("list_nearby", query).await.unwrap_or_default();
    let mut objects = nearby["objects"].as_array().into_iter().flatten();
    let catcher = objects.find(|o| o["category_name"] == "Ship" || o["group_name"] == "Stargate");
    let ours = match catcher {
        Some(gate) if gate["group_name"] == "Stargate" => true,
        Some(ship) => {
            let ours = own_objects(client).await.unwrap_or_default();
            parse_id_string(&ship["ball_id"]).is_some_and(|id| ours.contains(&id))
        }
        None => false,
    };
    (!ours).then(|| format!("{CAUGHT_BY_OTHERS}: {reason}"))
}

/// The arguments for the quote and the plot of a cast from `here` to a point.
pub fn hop(here: Vec3, to: Vec3) -> Value {
    json!({"target_id": 0, "x": to[0], "y": to[1], "z": to[2], "distance": norm(sub(to, here))})
}

/// How far short of its goal the cast to `label` over `distance_m` came down, when it broke so near to it that a Leap
/// covers the rest sooner than another cast. `None` when it did not break. Fails when it broke farther off, or when
/// someone else's Locus caught it.
async fn short_of_goal(
    client: &mut impl GhostClient,
    landed: &CastStatus,
    distance_m: Option<f64>,
    label: &str,
) -> Result<Option<f64>> {
    let Some(reason) = landing_failure(client, landed).await else { return Ok(None) };
    let short_m = landed.arrival_short.zip(distance_m).map(|(share, distance_m)| share * distance_m);
    let is_near = short_m.is_some_and(|short_m| short_m <= DEFAULT_CAST_OVER_M);
    if landed.arrival_outcome.as_deref() == Some("broke") && is_near {
        return Ok(short_m);
    }
    bail!("cast landing failed for {label}: {reason}")
}

/// Looks at the ship while `what`, its cast, charges and then forms for `forms_s`, because it stands still that long. Breaks
/// the cast off when there is a reason to [Leap away first](why_leap_first), and otherwise repairs the hull.
pub async fn watch_cast(
    client: &mut impl GhostClient,
    what: &str,
    cast: &CastStatus,
    forms_s: f64,
    options: &RunOptions,
) -> Result<Option<SafetySnapshot>> {
    if !cast.charging {
        return Ok(None);
    }
    let limits = SafetyLimits { stands_raiders: true, ..options.limits.clone() };
    let Ok(mut snap) = read_safety_snapshot(client, &limits).await else { return Ok(None) };
    if snap.all_players.iter().any(|player| !player.speed_known) {
        let mut samples = options.known_ship_speeds();
        if Box::pin(crate::safety::observe_unknown_player_speeds(client, &mut snap, &mut samples, &limits, false)).await {
            crate::safety::rejudge_company(&mut snap, &limits);
        }
        crate::safety::wait_for_speeds(&mut snap, &limits, &samples);
        options.keep_ship_speeds(samples);
    }
    if let Some(why) = why_leap_first(&snap, cast, forms_s, &limits).filter(|_| !options.casts_anyway)
        && client.call("cast_abort", json!({})).await.is_ok()
    {
        return Err(break_off(client, &format!("broke off {what}"), &[why]).await);
    }
    look_after(client, &snap, options).await;
    Ok(Some(snap))
}

/// Why the ship is better off when it breaks off its cast and Leaps away: players could kill it until the cast takes it away,
/// and a Leap gets it away sooner. From raiders only a cast does. The game stops no cast whose charge is over.
fn why_leap_first(snap: &SafetySnapshot, cast: &CastStatus, forms_s: f64, limits: &SafetyLimits) -> Option<String> {
    let is_charged = matches!(cast.phase_name.as_deref(), Some("formation" | "transit"));
    let leap = snap.danger.as_ref().filter(|_| !is_charged)?;
    let is_attacked = snap.hit_by_another || snap.aggressors.iter().any(|who| !who.npc);
    let is_close = snap.all_players.iter().any(|player| player.distance_m <= FCU_LEAP_CLEAR_RANGE_M);
    // A charge that has not begun yet says 0 s.
    let gone_s = cast.phase_left_s.unwrap_or(0.0) + forms_s;
    let chance = chance_to_die_by(gone_s, &snap.all_players, &limits.arms, leap.hull_left);
    let leaps_first = leap.must_leave() || is_attacked && is_close;
    let is_better_off = chance > 0.0 && gone_s > leap.seconds_to_safety;
    (leaps_first && is_better_off).then(|| {
        format!(
            "staying {gone_s:.0} s more until it takes the ship away has a {:.0}% chance of dying; {}{}",
            100.0 * chance,
            if is_attacked { "a player attacks the ship, and " } else { "" },
            leap.reason(),
        )
    })
}

/// Commits the aligned cast that `args` order once (honoring `pending: true` without double-committing) and waits
/// for landing while beating `LeaseHeartbeat` on every poll, failing when something is in its way in the end or somebody
/// would come along, when it did not [get to its goal](short_of_goal), enforcing charge-start and landing timeouts, and
/// recording `decision/cast_completed` with distance in metres, light-seconds, and light-years. Returns how far short of
/// its goal it broke, if it did.
async fn commit_and_land_cast(
    client: &mut impl GhostClient,
    args: &Value,
    label: &str,
    plot: &LinedUp,
    options: &RunOptions,
) -> Result<Option<f64>> {
    let prior_arrival = plot.prior_arrival.as_ref();
    let planned_distance_m = args["distance"].as_f64().filter(|&d| d > 0.0).or(plot.distance_m);
    let target_id = args["target_id"].as_u64().filter(|&id| id > 0);
    let goal = args["x"].is_number().then(|| ["x", "y", "z"].map(|axis| args[axis].as_f64().unwrap_or(f64::NAN)));
    let commit_res = client.call("cast_commit", json!({})).await?;
    let (origin_pos, origin_sys) = options.log.as_ref().map(|log| log.last_position()).unwrap_or_default();

    let commit_pending = commit_res["pending"] == true;
    let poll_wait = options.poll_interval.min(Duration::from_secs(2));
    let commit_started = Instant::now();
    let mut patience = Patience::new(options.max_flight_polls.clamp(1, 150), poll_wait);
    let mut saw_active_charge = false;
    let mut cleared_without_arrival_polls = 0u32;
    let mut wait = poll_wait;
    // Once the cast forms, nothing stops it any more.
    let mut only_waits = None;

    while patience.wait(client, &["cast_arrived"], std::mem::replace(&mut wait, poll_wait)).await {
        let st = client.call("get_cast_status", json!({})).await?;
        let Some(parsed) = parse_cast_status(&st) else {
            continue;
        };
        let arrival_is_fresh = parsed.arrival_present
            && (prior_arrival.is_none() || st.get("arrival") != prior_arrival);
        let has_arrival = arrival_is_fresh || (parsed.arrival_present && saw_active_charge);
        let prior_outcome = prior_arrival
            .and_then(|a| a.get("outcome"))
            .and_then(Value::as_str);

        let progress = next_cast_action(&parsed, commit_pending, prior_outcome);
        if progress == CastProgress::Stopped || saw_active_charge && parsed.was_stopped() {
            bail!("cast charge stopped before landing for {label}");
        }
        let is_told = match progress {
            CastProgress::WaitTransit if parsed.under_way() => {
                saw_active_charge = true;
                cleared_without_arrival_polls = 0;
                if parsed.phase_name.as_deref() == Some("charge") {
                    if let Some(reason) = crate::exec::escape::stop_asked(options)
                        && client.call("cast_abort", json!({})).await.is_ok()
                    {
                        bail!("cast aborted because step was stopped during charge: {reason}");
                    }
                    // The later it is, the better is known where the ship will come to rest, from where the cast leaves.
                    let left_s = parsed.phase_left_s.unwrap_or(0.0) - LAST_CHECK_S;
                    if left_s > 0.0 {
                        wait = due_in(left_s, poll_wait);
                    } else if let Some(why) = why_not_now(client, args, &st, plot.way, label, options).await
                        && client.call("cast_abort", json!({})).await.is_ok()
                    {
                        return Err(why);
                    }
                } else if only_waits.is_none() {
                    only_waits = OnlyWaits::new(options.signals.as_ref());
                }
                let watched =
                    watch_cast(client, &format!("the cast to {label}"), &parsed, FORMS_S, options).await?;
                if parsed.phase_name.as_deref() == Some("charge") && goes_home(goal, options) {
                    if let Some(ref snap) = watched {
                        note_unidentified_signatures(client, snap, options).await;
                    }
                    if leads_home(client, goal, options)
                        && client.call("cast_abort", json!({})).await.is_ok()
                    {
                        bail!(SEEN);
                    }
                }
                continue;
            }
            CastProgress::Landed { .. } => true,
            _ => false,
        };

        // On live Stillness, `plotted == false && charging == false` can appear ~1.5 s before
        // `arrival` and destination grid objects load; when we observed charging, wait for
        // `arrival` (with a 3-poll grace fallback so synthetic mocks never hang).
        let landed_by_clear = if !parsed.plotted && !parsed.charging && !parsed.committed {
            if has_arrival || !saw_active_charge {
                !commit_pending || has_arrival
            } else {
                cleared_without_arrival_polls += 1;
                cleared_without_arrival_polls >= 3
            }
        } else {
            false
        };
        if is_told || landed_by_clear {
            surroundings_listed(client, options).await;
            let short_m = short_of_goal(client, &parsed, planned_distance_m, label).await?;
            emit_cast_completed_decision(
                label,
                origin_pos,
                origin_sys,
                planned_distance_m,
                target_id,
                parsed.arrival_outcome.as_deref().unwrap_or("arrived"),
                options,
            );
            if let Some(mut kept) = client.kept() {
                kept.empty_place = None;
                kept.hidden_stop = None;
            }
            return Ok(short_m);
        }
        if !saw_active_charge
            && !parsed.charging
            && parsed.plotted
            && commit_started.elapsed() >= CAST_CHARGE_START_TIMEOUT
        {
            let _ = client.call("cast_abort", json!({})).await;
            bail!(
                "cast did not start charging within {}s after commit for {label}",
                CAST_CHARGE_START_TIMEOUT.as_secs()
            );
        }
        if commit_started.elapsed() >= CAST_LAND_TIMEOUT {
            bail!(
                "cast did not complete landing within {}s for {label}",
                CAST_LAND_TIMEOUT.as_secs()
            );
        }
    }

    if !saw_active_charge {
        let _ = client.call("cast_abort", json!({})).await;
        bail!("cast never entered charge/transit phase for {label}");
    }
    bail!("cast did not complete landing before timeout for {label}")
}

/// Waits after a landing until the game has listed what is around the ship, which it does in batches
/// up to 0.7 s apart.
pub async fn surroundings_listed(client: &mut impl GhostClient, options: &RunOptions) {
    let mut wait = up_to(FIRST_OBJECT, options.poll_interval);
    while let Ok(Some(event)) = client.wait_event(&["object_added"], wait).await
        && event["event"] == "object_added"
    {
        wait = up_to(Duration::from_millis(700), options.poll_interval);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn emit_cast_completed_decision(
    label: &str,
    origin_pos: Option<[f64; 3]>,
    origin_sys: Option<u64>,
    planned_distance_m: Option<f64>,
    target_id: Option<u64>,
    outcome: &str,
    options: &RunOptions,
) {
    let Some(ref sink) = options.log else {
        return;
    };
    let (dest_pos, dest_sys) = sink.last_position();
    let measured_m = match (origin_pos, dest_pos) {
        (Some(a), Some(b)) if origin_sys.is_none() || origin_sys == dest_sys => {
            let d = norm(sub(b, a));
            (d > 1.0).then_some(d)
        }
        _ => None,
    };
    let distance_m = measured_m.or(planned_distance_m);
    sink.write(
        "decision",
        "cast_completed",
        json!({
            "source": "executor",
            "label": label,
            "outcome": outcome,
            "target_id": target_id,
            "origin_system_id": origin_sys,
            "dest_system_id": dest_sys,
            "distance_m": distance_m,
            "distance_ls": distance_m.map(|d| d / LIGHT_SECOND_M),
            "distance_ly": distance_m.map(|d| d / LIGHT_YEAR_M),
        }),
    );
}

/// Shared non-recursive escape cast helper (`cast_plot` -> align -> `cast_commit` -> land) used
/// by `guard::execute_escape_cast` and the `exec/harvest` rift-extract escape.
pub async fn execute_cast_escape_sequence(
    client: &mut impl GhostClient,
    args: Value,
    label: &str,
    options: &RunOptions,
) -> Result<()> {
    let snap = read_safety_snapshot(client, &options.limits).await.ok();
    let sys_id = snap.as_ref().map_or(0, |s| s.solar_system_id);
    let mut here = snap.as_ref().and_then(|s| s.position);
    let ext_k = snap.as_ref().map_or(0.0, |s| s.external_k);
    let thermal = resolve_system_star_thermal(
        client,
        sys_id,
        options.atlas.as_ref(),
        here,
        ext_k,
        false,
    )
    .await;
    if let Some(tid) = args["target_id"]
        .as_u64()
        .filter(|&id| id != 0)
        .map(|id| id.to_string())
        .or_else(|| args["target_id"].as_str().filter(|s| !s.is_empty() && *s != "0").map(str::to_owned))
    {
        if thermal.is_star_id(&tid) {
            bail!("cast refused for {label}: target_id {tid} is a star");
        }
        if sys_id != 0 && tid.parse::<u64>().ok() == Some(sys_id) {
            bail!("cast refused for {label}: target_id {tid} is the current solar system");
        }
    }
    if let (Some(x), Some(y), Some(z)) = (args["x"].as_f64(), args["y"].as_f64(), args["z"].as_f64())
        && x.is_finite()
        && y.is_finite()
        && z.is_finite()
    {
        check_destination_star_and_heat(
            &thermal,
            here,
            [x, y, z],
            0.0,
            options.is_fleeing,
            &format!("cast ({label})"),
        )?;
    }
    let mut left_structure = false;
    let mut ctx = ExecContext::new(0.0, options);
    loop {
        match align_cast_plot(client, &args, label, false, 0.0, options).await? {
            CastAlignOutcome::Aligned(plot) => {
                if let (Some(h), Some(dir), Some(dist)) = (
                    here,
                    plot.way.and_then(normalize),
                    plot.distance_m.filter(|d| d.is_finite() && *d > 0.0),
                ) {
                    let spread = plot.landing_spread_m.unwrap_or(0.0);
                    let dest = add(h, scale(dir, dist));
                    if let Err(err) = check_destination_star_and_heat(
                        &thermal,
                        here,
                        dest,
                        spread,
                        options.is_fleeing,
                        &format!("cast_commit ({label})"),
                    ) {
                        let _ = client.call("cast_abort", json!({})).await;
                        return Err(err);
                    }
                }
                return commit_and_land_cast(client, &args, label, &plot, options).await.map(drop);
            }
            CastAlignOutcome::Refused(why, _) => {
                if !left_structure && why.to_string().contains(CAST_WAY_BLOCKED) {
                    left_structure = true;
                    if on_heap(|| leave_structure_for_cast(client, &mut ctx)).await? {
                        here = client
                            .call("get_ship_state", json!({}))
                            .await
                            .ok()
                            .and_then(|s| parse_vec3(&s["position"]));
                        continue;
                    }
                }
                return Err(why);
            }
            CastAlignOutcome::Stopped(reason) => bail!("escape cast stopped: {reason}"),
            CastAlignOutcome::Preempted { context, .. } => bail!("{context}"),
        }
    }
}

/// Minimum distance (m) at which `flight` compares a cast against engines/Leap.
pub const AUTO_CAST_MIN_DIST_M: f64 = 12_000.0;

/// Post-cast settle time (s) before the ship can move again after landing.
const AUTO_CAST_SETTLE_S: f64 = 20.0;

/// Outcome of checking whether a same-system `flight` should cast instead of using engines/Leap.
pub enum AutoCastOutcome {
    /// Proceed with normal engines / Leap flight.
    UseEngines,
    /// Cast already ran and landed at (or beside) the target, with any final stretch flown when
    /// `fly_final_leg` was requested.
    Cast(Value),
}

/// Returns a human-readable description of missing online cast gear (`Torchlighter` and/or
/// `Cast Torch`), or `None` when both are fitted and online.
fn missing_cast_gear(modules_val: &Value) -> Option<&'static str> {
    let root = modules_val.get("result").unwrap_or(modules_val);
    let Some(arr) = root.get("modules").and_then(Value::as_array) else {
        return Some("an online Torchlighter and Cast Torch");
    };
    let has_tl = arr
        .iter()
        .any(|m| m["online"].as_bool().unwrap_or(true) && is_torchlighter_module(m));
    let has_torch = arr
        .iter()
        .any(|m| m["online"].as_bool().unwrap_or(true) && is_cast_torch_module(m));
    match (has_tl, has_torch) {
        (true, true) => None,
        (false, true) => Some("an online Torchlighter"),
        (true, false) => Some("an online Cast Torch"),
        (false, false) => Some("an online Torchlighter and Cast Torch"),
    }
}

fn count_salves_in_cargo(cargo: &Value) -> u32 {
    let mut salves = 0u64;
    for item in cargo["items"].as_array().into_iter().flatten() {
        let name = item["type_name"].as_str().unwrap_or("");
        if name.eq_ignore_ascii_case("Thermal Salve") {
            salves = salves.saturating_add(item["quantity"].as_f64().unwrap_or(0.0).max(0.0) as u64);
        }
    }
    u32::try_from(salves).unwrap_or(u32::MAX)
}

/// Decides whether a same-system `flight` to `point` should cast instead of flying on engines or
/// Leap, comparing time, heat, fuel, and cast gear forecasts.
///
/// When `cast_allowed` is `false` (`cast: false`), returns [`AutoCastOutcome::UseEngines`] without
/// issuing extra RPCs. When engines cannot make it (beyond `TRAVEL_MAX_M`, out of fuel, or failing
/// Shell heat), refuses at once naming missing cast gear or fuel (or a cast refusal). When casting
/// is chosen, runs [`execute_cast`] and, if `fly_final_leg` is true, flies any remaining stretch
/// down to `gap_m`.
#[allow(clippy::too_many_arguments)]
pub async fn maybe_cast_for_flight(
    client: &mut impl GhostClient,
    point: Vec3,
    gap_m: f64,
    cast_allowed: bool,
    cast_cost_s: Option<f64>,
    fly_final_leg: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<AutoCastOutcome> {
    if !cast_allowed {
        return Ok(AutoCastOutcome::UseEngines);
    }
    let Ok(ship) = client.call("get_ship_state", json!({})).await else {
        return Ok(AutoCastOutcome::UseEngines);
    };
    let Some(here) = parse_vec3(&ship["position"]) else {
        return Ok(AutoCastOutcome::UseEngines);
    };
    let dist_m = norm(sub(point, here));
    if !dist_m.is_finite() || dist_m < AUTO_CAST_MIN_DIST_M {
        return Ok(AutoCastOutcome::UseEngines);
    }
    let beyond_engines = dist_m > crate::exec::nav::TRAVEL_MAX_M;
    let price_s = cast_cost_s.filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(0.0);

    let modules_val = client.call("list_modules", json!({})).await.ok();
    let fitted = modules_val
        .as_ref()
        .map(ghost_world::wire::parse_fitted_modules)
        .unwrap_or_default();
    let missing_gear = match modules_val.as_ref() {
        Some(val) => missing_cast_gear(val),
        None => Some("an online Torchlighter and Cast Torch"),
    };

    if beyond_engines
        && let Some(what) = missing_gear
    {
        bail!(
            "cannot cast to target ({:.0} km, beyond engine travel limit {:.0} km): missing {what}",
            dist_m / 1_000.0,
            crate::exec::nav::TRAVEL_MAX_M / 1_000.0
        );
    }

    let mut check_ctx = ExecContext::new(baseline_hull_damage, options);
    crate::exec::nav::check_far_point(client, point, &mut check_ctx).await?;
    let snap = match check_ctx.seen.take() {
        Some(s) => s,
        None => read_safety_snapshot(client, &options.limits).await?,
    };
    let mut ship_params = snap
        .to_world_state(options.effective_avoid_zones())
        .ship_params;
    if let Some(max_spd) = ship["max_speed"]
        .as_f64()
        .filter(|v| v.is_finite() && *v > 0.0)
    {
        ship_params.cruise_speed_mps = max_spd;
    }
    if fitted.has_online_leap && fitted.estimated_leap_speed_mps > 0.0 {
        ship_params.has_online_leap = true;
        ship_params.leap_speed_mps = fitted.estimated_leap_speed_mps;
    }

    let (engines_time_s, engines_fuel_kg) = if fitted.has_online_leap {
        let sim = simulate_leap_leg(&ship_params, dist_m, gap_m, 1.0, false);
        (sim.total_flight_s, sim.fuel_used_units)
    } else {
        (dist_m / ship_params.cruise_speed_mps.max(20.0), 0.0)
    };

    let cargo = client.call("list_cargo", json!({})).await.ok();
    let salves = cargo.as_ref().map_or(0u32, count_salves_in_cargo);

    let env_k = if snap.is_shaded(options.limits.sunlit_k) {
        options
            .atlas
            .as_ref()
            .and_then(|at| at.predicted_sunlit_k(snap.solar_system_id, point))
    } else {
        Some(snap.external_k)
    };
    let engines_fuel_unviable =
        fitted.has_online_leap && snap.fuel.is_some_and(|bay| engines_fuel_kg > bay + 1e-6);
    let engines_heat_unviable = if !beyond_engines
        && env_k.is_some()
        && snap.overheat_at_k > 0.0
    {
        let th_legs = ghost_world::thermal::point_flight_heat_legs(
            &ship_params,
            dist_m,
            gap_m,
            env_k,
            fitted.has_online_leap,
            if fitted.has_online_leap {
                ghost_world::thermal::LEAP_INTO_RESIDUAL_TAIL_M
            } else {
                0.0
            },
            None,
        );
        let th_ship = ghost_world::thermal::TripHeatShip {
            internal_k: snap.internal_k,
            overheat_at_k: snap.overheat_at_k.max(100.0),
            heat_grace: snap.heat_grace,
            heat_triggered: snap.heat_triggered,
            heat_immune: snap.heat_immune,
            salve_immune_s: 0.0,
            thermal: ghost_world::thermal::ThermalModel::default(),
            salves,
            salve_duration_s: 30.0,
            shell_points: snap.shell_points,
            shell_points_cap: snap.shell_points_cap.max(1.0),
            shield_drop_s: 0.0,
            cast_settle_s: 20.0,
            cast_charge_s: FORMS_S,
            has_cast_gear: missing_gear.is_none(),
            cast_heat_margin_k: None,
        };
        let crit_ceiling =
            ghost_world::safety_filter::SafetyCalibration::default().critical_temp_ceiling_k;
        ghost_world::thermal::trip_heat(&th_ship, &th_legs)
            .ok()
            .is_some_and(|th| {
                th.peak_k >= crit_ceiling
                    || snap.shell_points + (th.predicted_shell_injuries as f64)
                        >= snap.shell_points_cap - 1.0
            })
    } else {
        false
    };
    let engines_unviable = beyond_engines || engines_fuel_unviable || engines_heat_unviable;

    let unviable_why = || -> String {
        if beyond_engines {
            format!(
                "beyond engine travel limit {:.0} km",
                crate::exec::nav::TRAVEL_MAX_M / 1_000.0
            )
        } else if engines_fuel_unviable {
            "engines would exceed available fuel".to_owned()
        } else {
            "engines would exceed Shell heat limit".to_owned()
        }
    };

    if !engines_unviable && engines_time_s <= FORMS_S + AUTO_CAST_SETTLE_S + price_s {
        return Ok(AutoCastOutcome::UseEngines);
    }
    if let Some(what) = missing_gear {
        if engines_unviable {
            let why = unviable_why();
            bail!(
                "cannot cast to target ({:.0} km, {why}): missing {what}",
                dist_m / 1_000.0
            );
        }
        return Ok(AutoCastOutcome::UseEngines);
    }

    let quote_args = json!({
        "target_id": 0,
        "x": point[0],
        "y": point[1],
        "z": point[2],
        "distance": dist_m,
    });
    let quote_reply = client.call("get_cast_quote", quote_args).await;
    let parsed = quote_reply.as_ref().ok().and_then(parse_cast_quote);
    if let Some(ref q) = parsed
        && !q.castable
        && q.settle_left_s <= 0.0
        && q.cooldown_s <= 0.0
        && !q.fuel_short
    {
        if engines_unviable {
            let reason = if !q.limit.is_empty() {
                q.limit.clone()
            } else if let Some(ref why_not) = q.why_not {
                why_not.clone()
            } else {
                "cast unavailable".to_owned()
            };
            let why = unviable_why();
            bail!(
                "cannot cast to target ({:.0} km, {why}): {reason}",
                dist_m / 1_000.0
            );
        }
        return Ok(AutoCastOutcome::UseEngines);
    }

    let per_cast_kg = options.overlay.fuel.effective_per_cast_kg();
    let cast_fuel_kg = parsed
        .as_ref()
        .and_then(|q| q.fuel_kg)
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(per_cast_kg);
    let fuel_err = if let Some(bay_kg) = snap.fuel.or_else(|| parsed.as_ref().and_then(|q| q.fuel_held_kg)) {
        let headroom = compute_fuel_headroom(
            bay_kg,
            cargo.as_ref(),
            per_cast_kg,
            options.effective_return_casts(Some(snap.solar_system_id), Some(point)),
            options.effective_fuel_reserve_kg(),
        );
        if headroom.ready_fuel_kg + 1e-6 < cast_fuel_kg {
            Some(format!(
                "insufficient fuel for cast: needs {cast_fuel_kg:.0} kg, but only {:.0} kg is ready in bays and cargo",
                headroom.ready_fuel_kg
            ))
        } else {
            let post_cast_total = headroom.total_fuel_kg - cast_fuel_kg - headroom.detached_kg;
            if post_cast_total + 1e-6 < headroom.bingo_floor_kg {
                Some(format!(
                    "{BINGO_FUEL} cast to flight target needs {cast_fuel_kg:.0} kg, leaving {post_cast_total:.0} kg below bingo floor {:.0} kg",
                    headroom.bingo_floor_kg
                ))
            } else {
                None
            }
        }
    } else if parsed.as_ref().is_some_and(|q| q.fuel_short) {
        Some(format!(
            "insufficient fuel for cast: needs {cast_fuel_kg:.0} kg"
        ))
    } else {
        None
    };
    if let Some(ref msg) = fuel_err {
        if engines_unviable {
            let why = unviable_why();
            bail!(
                "cannot cast to target ({:.0} km, {why}): {msg}",
                dist_m / 1_000.0
            );
        }
        return Ok(AutoCastOutcome::UseEngines);
    }

    let cast_time_s = parsed.as_ref().map_or(FORMS_S + AUTO_CAST_SETTLE_S, |q| {
        q.settle_left_s.max(q.cooldown_s).max(0.0)
            + q.charge_s.unwrap_or(0.0).max(0.0)
            + FORMS_S
            + q.transit_s.unwrap_or(0.0).max(0.0)
            + q.wait_after_s.max(AUTO_CAST_SETTLE_S)
    }) + price_s;

    if !engines_unviable {
        if cast_time_s >= engines_time_s {
            return Ok(AutoCastOutcome::UseEngines);
        }
        let (dest_k, dest_k_known) = options
            .atlas
            .as_ref()
            .and_then(|at| at.predicted_sunlit_k(snap.solar_system_id, point))
            .map(|k| (k, true))
            .unwrap_or((snap.external_k, false));
        let fitted_leap_mps = if dest_k >= snap.overheat_at_k {
            (fitted.has_online_leap && fitted.estimated_leap_speed_mps > 0.0)
                .then_some(fitted.estimated_leap_speed_mps)
        } else {
            None
        };
        let (cast_dec, cast_forecast) = snap.certify_cast_with_budget(
            Some(point),
            parsed.as_ref().map_or(0.0, |q| q.landing_spread_m),
            dest_k,
            dest_k_known,
            salves,
            options.effective_avoid_zones(),
            options.atlas.as_ref(),
            fitted_leap_mps,
            Some(cast_fuel_kg),
            options.effective_max_shell_injuries(),
        );
        if !matches!(cast_dec, SafetyDecision::Allow { .. }) || !cast_forecast.survives {
            return Ok(AutoCastOutcome::UseEngines);
        }
    }

    options.log_decision(
        "flight_auto_cast",
        json!({
            "distance_m": dist_m.round(),
            "engines_time_s": engines_time_s.round(),
            "cast_time_s": cast_time_s.round(),
            "cast_cost_s": price_s,
            "cast_fuel_kg": cast_fuel_kg.round(),
            "beyond_engines": beyond_engines,
            "engines_unviable": engines_unviable,
        }),
    );

    let mut cast = on_heap(|| {
        cast_near(
            client,
            None,
            Some(point),
            None,
            true,
            baseline_hull_damage,
            options,
        )
    })
    .await?;

    if fly_final_leg
        && options.along.is_empty()
        && let Ok(post_ship) = client.call("get_ship_state", json!({})).await
        && let Some(post_pos) = parse_vec3(&post_ship["position"])
    {
        let left_m = norm(sub(point, post_pos));
        if left_m > gap_m.max(POINT_GAP_M) {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            cast["final_leg"] =
                on_heap(|| travel_point_multihop(client, point, gap_m, &mut ctx)).await?;
        }
    }
    cast["cast_used"] = json!(true);
    Ok(AutoCastOutcome::Cast(cast))
}

