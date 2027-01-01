//! Keeps the ship from leading strangers home or revealing a hidden base through chain fuel lengths.
//!
//! Whoever sees a ship cast can cast after it, and the fuel bill of every fitted cast is visible on the
//! chain and reveals the hop length. For an ordinary `home_point`, a cast home goes by an empty stop
//! whenever a stranger was in view within the last 10 minutes. For a place marked as a hidden base
//! (`[fuel] hidden_base = true` or `[[hidden_bases]]` in local `overlay.toml`), every normal fitted
//! cast both TO and FROM the hidden base goes by a fresh, nearly-equidistant long empty stop
//! (150 to 300 million km per hop when the system fits), refuses rather than going straight when fuel
//! is short or a ship rides along, and treats unidentified signatures (not matching our own side's
//! ships) as strangers at the stop and during the charge. Emergency escapes (`is_fleeing`) never wait.

use crate::exec::ExecContext;
use crate::exec::cast::{CAST_WAY_BLOCKED, execute_cast_escape_sequence, hop};
use crate::exec::dock::{FuelWanted, execute_refuel};
use crate::exec::nav::{NoWay, cast_out_cold_space};
use crate::exec::pace::{Patience, due_in, up_to};
use crate::friends::Friends;
use crate::fuel::{compute_fuel_headroom, tank_fuel_kg};
use crate::overlay::{PilotThreatTier, avoided};
use crate::resolve::parse_vec3;
use crate::runner::{RunOptions, on_heap};
use crate::safety::{NearbyShipSummary, SafetySnapshot, build_live_world_state, list_ships};
use anyhow::{Context, Result, bail};
use ghost_world::cast::{CastQuoteVerdict, evaluate_hop_quote, parse_cast_quote};
use ghost_world::safety_filter::{
    EXTREME_HEAT_EXTERNAL_K, WorldState, point_in_hazard_zone, point_in_kill_zone,
};
use ghost_world::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use std::time::Duration;
use tokio::time::Instant;

/// So long after a stranger was last in view an ordinary cast home goes by an empty place.
const REMEMBERS: Duration = Duration::from_secs(600);
/// Maximum signature range (m) considered a nearby follower at an empty stop (1,000 km).
const UNIDENTIFIED_SIG_RANGE_M: f64 = 1_000_000.0;
/// Minimum separation (m) from any recent stop so every hidden-base trip picks a fresh point (20 Gm).
const MIN_HIDDEN_STOP_REPEAT_M: f64 = 20.0e9;
/// Minimum star clearance (m) along both legs of a hidden-base dogleg (10 Gm).
const MIN_STAR_CLEARANCE_M: f64 = 10.0e9;
/// Minimum target hop length (m) for hidden-base doglegs in normal systems (150 million km).
const HIDDEN_LONG_HOP_MIN_M: f64 = 150.0e9;
/// Maximum target hop length (m) for hidden-base doglegs in normal systems (300 million km).
const HIDDEN_LONG_HOP_MAX_M: f64 = 300.0e9;
/// Fallback hop rings (m) stepped down when a small system's edge refuses 150-300 Gm.
const HIDDEN_FALLBACK_RINGS_M: &[f64] = &[225.0e9, 165.0e9, 285.0e9, 110.0e9, 60.0e9, 30.0e9];
/// Number of azimuths sampled around the perpendicular bisector circle per ring.
const BISECTOR_AZIMUTHS: usize = 12;

/// Error of a cast home that was given up because of a stranger or unidentified signature who came into view.
pub const SEEN: &str = "a stranger came into view before the cast home";

/// Prefix for fatal hidden-base refusal errors (never go straight when fuel is short or a ship rides along).
pub const HIDDEN_BASE_REFUSED: &str = "hidden base cast refused:";

/// When a stranger was last in view, if that was lately.
pub fn seen_lately(client: &mut impl GhostClient) -> Option<Instant> {
    client.kept()?.stranger.filter(|seen| seen.elapsed() < REMEMBERS)
}

/// By when somebody who cast after the ship would be at the empty place to which it cast. `None` when it has cast to
/// none, or a stranger has been in view since it came there.
fn alone_until(client: &mut impl GhostClient) -> Option<Instant> {
    let kept = client.kept()?;
    let (landed, followed_by) = kept.empty_place?;
    kept.stranger.is_none_or(|seen| seen < landed).then_some(followed_by)
}

/// Active equidistant empty stop flown for an inbound hidden-base cast to `base_pos`.
/// Requires that the ship is still physically at that stop (within 500 km), that the stop was
/// flown for `base_pos`, and that neither a stranger nor an unidentified signature appeared since
/// landing. Never reuses a non-equidistant `cast_away` stop or an earlier trip's stop.
fn hidden_stop_alone_until(
    client: &mut impl GhostClient,
    here: Option<Vec3>,
    base_pos: Vec3,
) -> Option<Instant> {
    let kept = client.kept()?;
    let (stop_pos, dest_base, landed, followed_by) = kept.hidden_stop?;
    if norm(sub(dest_base, base_pos)) > 50_000.0 {
        return None;
    }
    if !here.is_some_and(|p| norm(sub(p, stop_pos)) <= 500_000.0) {
        return None;
    }
    kept.stranger.is_none_or(|seen| seen < landed).then_some(followed_by)
}

/// Whether a hidden-base cast currently charging still has a clean hidden-base stop (no stranger
/// or unidentified signature observed since landing at the stop for `base_pos`).
fn hidden_stop_clean_for_charge(client: &mut impl GhostClient, base_pos: Vec3) -> bool {
    let Some(kept) = client.kept() else {
        return false;
    };
    let Some((_, dest_base, landed, _)) = kept.hidden_stop else {
        return false;
    };
    norm(sub(dest_base, base_pos)) <= 50_000.0 && kept.stranger.is_none_or(|seen| seen < landed)
}

/// Whether a cast to this place goes to home or a hidden base, where nobody should see it go.
/// A ship in danger (`is_fleeing`) or already completing a direct second leg (`goes_straight`) casts all the same.
pub fn goes_home(to: Option<Vec3>, options: &RunOptions) -> bool {
    (options.overlay.fuel.is_at_home_point(0, to) || options.overlay.is_hidden_base_point(0, to))
        && !options.goes_straight
        && !options.is_fleeing
}

/// Whether an escape that casts straight to this place would give away a hidden base, or home to a stranger seen lately.
pub fn gives_home_away(client: &mut impl GhostClient, to: Vec3, options: &RunOptions) -> bool {
    options.overlay.is_hidden_base_point(0, Some(to))
        || options.overlay.fuel.is_at_home_point(0, Some(to)) && seen_lately(client).is_some()
}

/// Whether a cast to this place would lead a stranger home (or to a hidden base without a clean stop).
pub fn leads_home(client: &mut impl GhostClient, to: Option<Vec3>, options: &RunOptions) -> bool {
    if !goes_home(to, options) {
        return false;
    }
    if let Some(base_pos) = options.overlay.hidden_base_at(0, to) {
        return !hidden_stop_clean_for_charge(client, base_pos);
    }
    seen_lately(client).is_some() && alone_until(client).is_none()
}

/// Checks `list_signatures` for unidentified nearby signatures (within 1,000 km) that do not match
/// any friendly ship in `snap.all_players` (or friendly comms peer position). When one is found,
/// marks `kept.stranger = Some(Instant::now())` and returns `true`.
pub async fn note_unidentified_signatures(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    options: &RunOptions,
) -> bool {
    let Ok(reply) = client.call("list_signatures", json!({})).await else {
        return false;
    };
    let Some(sigs) = reply["signatures"].as_array().or_else(|| reply["items"].as_array()) else {
        return false;
    };
    let nearby_sigs: Vec<&Value> = sigs
        .iter()
        .filter(|sig| {
            sig["distance"]
                .as_f64()
                .filter(|d| d.is_finite() && *d >= 0.0)
                .is_none_or(|d| d <= UNIDENTIFIED_SIG_RANGE_M)
        })
        .collect();
    if nearby_sigs.is_empty() {
        return false;
    }

    // Gather ALL friendly ships visible in `list_ships` (not just `snap.friends`, since
    // `set_friends_apart` drops friends beyond `min_player_clearance_m` from `snap.all_players`).
    let mut friend_names: Vec<String> = Vec::new();
    let mut friend_vecs: Vec<(f64, Option<Vec3>)> = Vec::new();
    let friends_list = Friends::of(client, &options.limits);
    let mut friendly_ships: Vec<NearbyShipSummary> = snap.friends.clone();
    if let Ok(listed) = list_ships(client).await
        && let Some(arr) = listed["ships"].as_array()
    {
        for raw in arr {
            if raw["npc"] == true {
                continue;
            }
            let summary = NearbyShipSummary::read(raw);
            if (friends_list.is_friend(&summary) || friends_list.is_known(&summary))
                && !friendly_ships.iter().any(|f| f.ball_id == summary.ball_id)
            {
                friendly_ships.push(summary);
            }
        }
    }
    for p in &friendly_ships {
        if !p.name.is_empty() {
            friend_names.push(p.name.clone());
        }
        let vec = if !p.ball_id.is_empty() {
            client
                .call("get_direction", json!({"ball_id": p.ball_id}))
                .await
                .ok()
                .and_then(|way| {
                    let dir = parse_vec3(&way["direction"])?;
                    let dist = way["centre_distance"]
                        .as_f64()
                        .or_else(|| way["distance"].as_f64())
                        .unwrap_or(p.distance_m);
                    Some(scale(dir, dist))
                })
        } else {
            None
        };
        friend_vecs.push((p.distance_m, vec));
    }

    // Optional fallback: if comms is configured and we have ship position, check Friend peers'
    // reported 3D positions in the same solar system so an off-grid friendly ship 100 km away
    // showing only as a signature also does not count as a stranger.
    let mut comms_friend_vecs: Vec<Vec3> = Vec::new();
    let mut comms_checked = false;

    let mut unmatched = 0usize;
    let mut nearest_m = f64::INFINITY;
    for sig in nearby_sigs {
        let title = sig["title"].as_str().or_else(|| sig["name"].as_str()).unwrap_or("");
        if !title.is_empty()
            && friend_names
                .iter()
                .any(|f| f.eq_ignore_ascii_case(title))
        {
            continue;
        }
        let sig_dist = sig["distance"].as_f64().filter(|d| d.is_finite() && *d >= 0.0);
        let sig_dir = parse_vec3(&sig["direction"]);
        let sig_radius = sig["radius"]
            .as_f64()
            .or_else(|| sig["blur_radius"].as_f64())
            .filter(|r| r.is_finite() && *r > 0.0)
            .unwrap_or(5_000.0);
        let tol = sig_radius.max(5_000.0) + 15_000.0;
        let sig_vec = sig_dist.zip(sig_dir).map(|(d, dir)| scale(dir, d));

        let matches_local_friend = friend_vecs.iter().any(|(f_dist, f_vec)| match (sig_vec, *f_vec) {
            (Some(sv), Some(fv)) => norm(sub(sv, fv)) <= tol,
            _ => sig_dist.is_some_and(|sd| (sd - f_dist).abs() <= tol),
        });
        if matches_local_friend {
            continue;
        }

        if !comms_checked
            && let (Some(messenger), Some(here)) = (&options.messenger, snap.position)
        {
            comms_checked = true;
            for prof in options
                .limits
                .pilot_profiles
                .iter()
                .filter(|p| p.tier == PilotThreatTier::Friend)
            {
                if let Ok(Some(ps)) = messenger.peer_state(&prof.name).await
                    && ps.solar_system_id == Some(snap.solar_system_id)
                    && let Some(pos) = ps.position
                {
                    comms_friend_vecs.push(sub(pos, here));
                }
            }
        }
        let matches_comms_friend = sig_vec.is_some_and(|sv| {
            comms_friend_vecs
                .iter()
                .any(|fv| norm(sub(sv, *fv)) <= tol + 10_000.0)
        });
        if matches_comms_friend {
            continue;
        }

        unmatched += 1;
        if let Some(d) = sig_dist {
            nearest_m = nearest_m.min(d);
        }
    }

    if unmatched > 0 {
        if let Some(mut kept) = client.kept() {
            kept.stranger = Some(Instant::now());
        }
        options.log_decision(
            "unidentified_signature",
            json!({
                "count": unmatched,
                "nearest_km": nearest_m.is_finite().then(|| (nearest_m / 1_000.0).round()),
            }),
        );
        return true;
    }
    false
}

/// Minimum distance (m) from point `p` to line segment `a..b`.
fn point_to_segment_distance_m(p: Vec3, a: Vec3, b: Vec3) -> f64 {
    let ab = sub(b, a);
    let ab_len_sq = dot(ab, ab);
    if ab_len_sq <= 1e-6 {
        return norm(sub(p, a));
    }
    let t = (dot(sub(p, a), ab) / ab_len_sq).clamp(0.0, 1.0);
    norm(sub(p, add(a, scale(ab, t))))
}

/// Generates fresh empty-stop candidates `(ring_idx, point)` on the perpendicular bisector plane of
/// `(from_pos, to_pos)` so both hops have equal length (`|hop1 - hop2| = 0 < 0.1 * span`) and fall
/// in 150 to 300 million km when the system permits (stepping down only for smaller systems).
/// When `to_pos` is `None` (outbound to an unmapped landmark), samples perpendicular to the star radial.
pub fn equidistant_stop_candidates(
    from_pos: Vec3,
    to_pos: Option<Vec3>,
    ws: &WorldState,
    solar_system_id: u64,
    options: &RunOptions,
    recent: &[Vec3],
    seed: u64,
) -> Vec<(usize, Vec3)> {
    // Primary varied hop length in [150, 300] million km so each trip has a distinct length too.
    let varied_hop_m = HIDDEN_LONG_HOP_MIN_M
        + ((seed.wrapping_mul(6364136223846793005).wrapping_add(1) >> 32) % 151) as f64 * 1.0e9;
    let primary_hop_m = varied_hop_m.clamp(HIDDEN_LONG_HOP_MIN_M, HIDDEN_LONG_HOP_MAX_M);
    let mut rings = Vec::with_capacity(1 + HIDDEN_FALLBACK_RINGS_M.len());
    rings.push(primary_hop_m);
    for &r in HIDDEN_FALLBACK_RINGS_M {
        if (r - primary_hop_m).abs() >= 10.0e9 {
            rings.push(r);
        }
    }

    let (mid, span, axis) = match to_pos {
        Some(dest) => {
            let diff = sub(dest, from_pos);
            let span = norm(diff);
            let mid = scale(add(from_pos, dest), 0.5);
            let axis = normalize(diff).unwrap_or([1.0, 0.0, 0.0]);
            (mid, span, axis)
        }
        None => {
            let radial = normalize(from_pos).unwrap_or([1.0, 0.0, 0.0]);
            (from_pos, 0.0, radial)
        }
    };
    let ref_v = if axis[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    let e1 = normalize(cross(axis, ref_v)).unwrap_or([0.0, 1.0, 0.0]);
    let e2 = normalize(cross(axis, e1)).unwrap_or([0.0, 0.0, 1.0]);
    // Golden-angle rotation from seed so consecutive trips never repeat an azimuth.
    let theta0 = ((seed as f64) * 2.399_963_229_728_653) % (2.0 * PI);

    let star_centres = ws.effective_suns();

    let mut out = Vec::new();
    let mut last_effective_hop = f64::INFINITY;
    for (ring_idx, &ring_hop_m) in rings.iter().enumerate() {
        let hop_m = if span > 0.0 {
            ring_hop_m.max(span * 0.55)
        } else {
            ring_hop_m
        };
        if (hop_m - last_effective_hop).abs() < 1.0e6 {
            continue;
        }
        last_effective_hop = hop_m;
        let perp_r = (hop_m * hop_m - (span * 0.5).powi(2)).max(1.0).sqrt();

        for i in 0..BISECTOR_AZIMUTHS {
            let theta = theta0 + (i as f64) * (2.0 * PI / BISECTOR_AZIMUTHS as f64);
            let dir = add(scale(e1, theta.cos()), scale(e2, theta.sin()));
            let pt = add(mid, scale(dir, perp_r));

            if recent.iter().any(|&r| norm(sub(pt, r)) < MIN_HIDDEN_STOP_REPEAT_M) {
                continue;
            }
            if avoided(&options.overlay.avoid_zones, solar_system_id, pt).is_some()
                || point_in_kill_zone(pt, &ws.kill_zones)
                || point_in_hazard_zone(pt, &ws.hazard_zones)
            {
                continue;
            }
            // Reject stops inside or routing through a star's hot inner zone.
            let near_star = star_centres.iter().any(|&star| {
                let clear = norm(sub(pt, star)) < MIN_STAR_CLEARANCE_M;
                let leg1_hot = norm(sub(from_pos, star)) >= MIN_STAR_CLEARANCE_M
                    && point_to_segment_distance_m(star, from_pos, pt) < MIN_STAR_CLEARANCE_M;
                let leg2_hot = to_pos.is_some_and(|dest| {
                    norm(sub(dest, star)) >= MIN_STAR_CLEARANCE_M
                        && point_to_segment_distance_m(star, pt, dest) < MIN_STAR_CLEARANCE_M
                });
                clear || leg1_hot || leg2_hot
            });
            if near_star {
                continue;
            }
            out.push((ring_idx, pt));
        }
    }
    out
}

fn quote_is_clean_stop(quote: &Value) -> bool {
    let temp = quote["external_k"]
        .as_f64()
        .or_else(|| quote["destination_external_k"].as_f64())
        .filter(|t| t.is_finite());
    if temp.is_some_and(|t| t > EXTREME_HEAT_EXTERNAL_K) {
        return false;
    }
    let Some(parsed) = parse_cast_quote(quote) else {
        return false;
    };
    evaluate_hop_quote(&parsed, 0.95, false) == CastQuoteVerdict::Ready
        && parsed.landing_spread_m <= 500_000.0
}

/// Quotes, fuel-checks (for BOTH hops + escape reserve), and flies to a fresh equidistant empty
/// stop between `from_pos` and `to_pos`. Never falls back to casting straight.
/// When `for_hidden_inbound` is `Some(base_pos)`, records `kept.hidden_stop` so the inbound look-around
/// and charge-abort checks track this exact stop; outbound stops to non-hidden destinations leave
/// `kept.empty_place` and `kept.hidden_stop` cleared.
async fn cast_to_equidistant_stop(
    client: &mut impl GhostClient,
    from_pos: Vec3,
    to_pos: Option<Vec3>,
    for_hidden_inbound: Option<Vec3>,
    snap: &SafetySnapshot,
    ctx: &mut ExecContext<'_>,
) -> Result<Vec3> {
    let options = ctx.options;
    let fuel = &options.overlay.fuel;
    let ws = build_live_world_state(client, snap, &options.overlay.avoid_zones).await;
    let recent = options.escape_memory.recent();
    let seed = options.escape_memory.next_seed();
    let candidates = equidistant_stop_candidates(
        from_pos,
        to_pos,
        &ws,
        snap.solar_system_id,
        options,
        &recent,
        seed,
    );

    let mut cooldown = Patience::new(25, up_to(Duration::from_secs(2), options.poll_interval));
    let mut tried_per_ring: HashMap<usize, usize> = HashMap::new();
    let mut skipped_rings: HashSet<usize> = HashSet::new();
    let mut refueled = false;

    for (ring_idx, pt) in candidates {
        if skipped_rings.contains(&ring_idx) {
            continue;
        }
        let count = tried_per_ring.entry(ring_idx).or_insert(0);
        if *count >= 3 {
            continue;
        }
        *count += 1;

        let distance = norm(sub(pt, from_pos));
        let req = json!({
            "target_id": 0,
            "x": pt[0],
            "y": pt[1],
            "z": pt[2],
            "distance": distance,
        });
        let mut quote = client
            .call("get_cast_quote", req.clone())
            .await
            .unwrap_or_default();

        while !quote_is_clean_stop(&quote) {
            if let Some(ref ctrl) = options.control_file
                && crate::daemon::stop_requested(ctrl).is_some()
            {
                break;
            }
            let Some(parsed) = parse_cast_quote(&quote) else {
                break;
            };
            if parsed.shielded {
                bail!("{HIDDEN_BASE_REFUSED} cannot cast while Displacement Shield is active");
            }
            let wait_s = match evaluate_hop_quote(&parsed, 0.95, false) {
                CastQuoteVerdict::WaitCooldown { seconds }
                | CastQuoteVerdict::WaitSettle { seconds } => seconds,
                _ => break,
            };
            let wait = up_to(Duration::from_secs_f64(wait_s.clamp(0.1, 2.0)), options.poll_interval);
            if !cooldown.wait(client, &[], wait).await {
                break;
            }
            quote = client
                .call("get_cast_quote", req.clone())
                .await
                .unwrap_or_default();
        }

        let Some(parsed) = parse_cast_quote(&quote) else {
            continue;
        };
        if parsed.shielded {
            bail!("{HIDDEN_BASE_REFUSED} cannot cast while Displacement Shield is active");
        }
        let verdict = evaluate_hop_quote(&parsed, 0.95, false);
        let needs_refuel = matches!(verdict, CastQuoteVerdict::Refuel { .. });
        if !(quote_is_clean_stop(&quote) || needs_refuel) {
            if matches!(
                verdict,
                CastQuoteVerdict::LeavesSystem { .. } | CastQuoteVerdict::MissRisk { .. }
            ) || (matches!(verdict, CastQuoteVerdict::LowArrivalRisk { .. })
                && parsed.min_reach_m.is_some_and(|reach| distance >= reach))
            {
                skipped_rings.insert(ring_idx);
            }
            continue;
        }

        // Check fuel for BOTH hops + escape reserve BEFORE leaving. Because both hops share the
        // same length (perpendicular bisector), each hop costs `hop_kg`.
        let hop_kg = parsed
            .fuel_kg
            .filter(|k| k.is_finite() && *k > 0.0)
            .unwrap_or_else(|| fuel.effective_per_cast_kg());
        let reserve_kg = options.effective_fuel_reserve_kg();
        let vitals = client.call("get_vitals", json!({})).await.ok();
        let tank_kg = vitals
            .as_ref()
            .and_then(tank_fuel_kg)
            .or(snap.fuel)
            .unwrap_or(0.0);
        let cargo = client.call("list_cargo", json!({})).await.ok();
        let has = compute_fuel_headroom(tank_kg, cargo.as_ref(), hop_kg, 2, reserve_kg);
        let reserved = options.reserved_cargo_fuel_kg.max(0.0);
        let cargo_avail = (has.ready_fuel_kg - tank_kg - reserved).max(0.0);
        let avail_ready_kg = tank_kg + cargo_avail;
        let needs_kg = 2.0 * hop_kg + reserve_kg;
        if avail_ready_kg < needs_kg {
            bail!(
                "{HIDDEN_BASE_REFUSED} two-hop dogleg requires {needs_kg:.0} kg of fuel \
                 (2 x {hop_kg:.0} kg + {reserve_kg:.0} kg reserve), only {avail_ready_kg:.0} kg ready aboard"
            );
        }

        if (needs_refuel || tank_kg < hop_kg) && !refueled {
            refueled = true;
            let soft_cap_kg = (reserved > 0.0).then_some(needs_kg);
            let wanted = FuelWanted { floor_kg: Some(needs_kg), soft_cap_kg, ..FuelWanted::default() };
            let _ = on_heap(|| execute_refuel(client, wanted, options, Some(ctx))).await;
            quote = client
                .call("get_cast_quote", req.clone())
                .await
                .unwrap_or_default();
        }
        if !quote_is_clean_stop(&quote) {
            if let Some(p2) = parse_cast_quote(&quote)
                && matches!(evaluate_hop_quote(&p2, 0.95, false), CastQuoteVerdict::Refuel { .. })
            {
                bail!(
                    "{HIDDEN_BASE_REFUSED} fuel bay still below one hop ({hop_kg:.0} kg) after refuel; \
                     refusing to cast straight"
                );
            }
            continue;
        }

        let begins = Instant::now();
        match execute_cast_escape_sequence(client, req, "hidden_base_stop", options).await {
            Err(err) if err.to_string().contains(CAST_WAY_BLOCKED) => continue,
            cast => cast?,
        }
        options.escape_memory.record(pt);
        if let Some(mut kept) = client.kept() {
            if let Some(base_pos) = for_hidden_inbound {
                // Somebody who sees the ship vanish needs as long for the same cast as it did itself.
                kept.hidden_stop = Some((pt, base_pos, Instant::now(), Instant::now() + begins.elapsed()));
            } else {
                kept.hidden_stop = None;
                kept.empty_place = None;
            }
        }
        let hop2_m = to_pos.map(|dest| norm(sub(pt, dest)));
        options.log_decision(
            "empty_stop",
            json!({
                "hidden_base": true,
                "hop1_km": (distance / 1_000.0).round(),
                "hop2_km": hop2_m.map(|d| (d / 1_000.0).round()),
            }),
        );
        // Top up from cargo at the stop so Hop 2 + escape reserve sit in the bay if cargo holds fuel.
        let post_floor = hop_kg + reserve_kg;
        let post_soft_cap = (reserved > 0.0).then_some(post_floor);
        let wanted = FuelWanted { floor_kg: Some(post_floor), soft_cap_kg: post_soft_cap, ..FuelWanted::default() };
        let _ = on_heap(|| execute_refuel(client, wanted, options, Some(ctx))).await;
        return Ok(pt);
    }

    bail!("{HIDDEN_BASE_REFUSED} no equidistant empty stop quoted clean; refusing to cast straight")
}

/// Resolves an outbound destination position from an explicit point or local atlas landmark so the
/// outbound hidden-base stop can lie equidistant from the base and the destination.
fn resolve_outbound_dest_pos(
    solar_system_id: u64,
    gate_to: Option<&str>,
    point: Option<Vec3>,
    target_id: Option<u64>,
    options: &RunOptions,
) -> Option<Vec3> {
    if let Some(p) = point {
        return Some(p);
    }
    let atlas = options.atlas.as_ref()?;
    if let Some(gate) = gate_to
        && let Some(lm) = atlas
            .find_landmark(solar_system_id, gate, Some("gate"))
            .or_else(|| atlas.find_landmark(solar_system_id, gate, None))
    {
        return Some(lm.position);
    }
    if let Some(id) = target_id
        && let Some(sys) = atlas.system(solar_system_id)
        && let Some(lm) = sys.landmarks.iter().find(|lm| lm.to_system_id == Some(id))
    {
        return Some(lm.position);
    }
    None
}

/// Enforces the outbound two-hop dogleg when departing a hidden base toward any known place
/// (`gate_to`, `target_id`, or `point` outside the base itself). Returns `true` if a dogleg stop
/// was flown first, or `false` if the ship is not at a hidden base.
pub async fn leave_hidden_base(
    client: &mut impl GhostClient,
    gate_to: Option<&str>,
    point: Option<Vec3>,
    target_id: Option<u64>,
    ctx: &mut ExecContext<'_>,
) -> Result<bool> {
    let options = ctx.options;
    if options.goes_straight || options.is_fleeing || !options.overlay.has_hidden_bases() {
        return Ok(false);
    }
    let snap = ctx.look(client, "checking hidden base departure").await?;
    let Some(base_pos) = options.overlay.hidden_base_at(snap.solar_system_id, snap.position) else {
        return Ok(false);
    };
    let Some(here) = snap.position else {
        return Ok(false);
    };
    // Casting to a point still inside the same hidden base does not leave it.
    if point.is_some_and(|p| options.overlay.hidden_base_at(snap.solar_system_id, Some(p)) == Some(base_pos)) {
        return Ok(false);
    }
    if !options.along.is_empty() {
        bail!(
            "{HIDDEN_BASE_REFUSED} cannot carry {} straight away from a hidden base",
            options.along.join(" or ")
        );
    }
    // Try atlas first, then on-grid get_direction if target_id is local.
    let mut dest_pos = resolve_outbound_dest_pos(snap.solar_system_id, gate_to, point, target_id, options);
    if dest_pos.is_none()
        && let Some(tid) = target_id
        && let Ok(way) = client.call("get_direction", json!({"ball_id": tid.to_string()})).await
        && let (Some(dir), Some(dist)) = (
            parse_vec3(&way["direction"]),
            way["centre_distance"].as_f64().or_else(|| way["distance"].as_f64()),
        )
    {
        dest_pos = Some(add(here, scale(dir, dist)));
    }
    // If the outbound destination itself is another hidden base, record the stop for that inbound base;
    // otherwise leave hidden_stop/empty_place cleared so later return trips never reuse this outbound stop.
    let inbound_base = dest_pos
        .and_then(|p| options.overlay.hidden_base_at(snap.solar_system_id, Some(p)))
        .filter(|b| *b != base_pos);
    cast_to_equidistant_stop(client, here, dest_pos, inbound_base, &snap, ctx).await?;
    Ok(true)
}

/// Casts to an empty place before going home or to a hidden base, looks round there for as long as
/// somebody would need to come after it (counting both non-friend ships and unidentified signatures),
/// and goes on to another empty stop when somebody does.
///
/// For a hidden base (`[fuel] hidden_base = true` or `[[hidden_bases]]`), ALWAYS goes via a fresh
/// equidistant empty stop even when no stranger was seen, and refuses with [`HIDDEN_BASE_REFUSED`]
/// rather than going straight when fuel is short, a ship rides along, or no stop quotes clean.
///
/// For an ordinary `home_point`, keeps the existing stranger-triggered behavior and returns `Ok(false)`
/// when going straight is the better fallback.
pub async fn lose_others(
    client: &mut impl GhostClient,
    home: Vec3,
    ctx: &mut ExecContext<'_>,
) -> Result<bool> {
    const DOING: &str = "looking round before the cast home";
    let options = ctx.options;
    let fuel = &options.overlay.fuel;
    let goes_straight = |why: String| {
        options.log_decision("straight_home", json!({"why": why}));
        Ok(false)
    };

    loop {
        let snap = ctx.look(client, DOING).await?;
        let hidden_base = options.overlay.hidden_base_at(snap.solar_system_id, Some(home));
        let is_hidden = hidden_base.is_some();
        let at_dest = if is_hidden {
            options.overlay.hidden_base_at(snap.solar_system_id, snap.position) == hidden_base
        } else {
            fuel.is_at_home_point(snap.solar_system_id, snap.position)
        };
        if at_dest {
            return Ok(false);
        }
        if !is_hidden && seen_lately(client).is_none() {
            return Ok(true);
        }
        let active_stop = if let Some(base_pos) = hidden_base {
            hidden_stop_alone_until(client, snap.position, base_pos)
        } else {
            alone_until(client)
        };
        // When already at an empty stop, check unidentified signatures (excluding our own side)
        // in addition to list_ships strangers.
        if active_stop.is_some() {
            note_unidentified_signatures(client, &snap, options).await;
        }
        let followed_by = if let Some(base_pos) = hidden_base {
            hidden_stop_alone_until(client, snap.position, base_pos)
        } else {
            alone_until(client)
        };
        let Some(followed_by) = followed_by else {
            if !options.along.is_empty() {
                if is_hidden {
                    bail!(
                        "{HIDDEN_BASE_REFUSED} cannot carry {} straight to a hidden base",
                        options.along.join(" or ")
                    );
                }
                return goes_straight(format!("{} could be lost on the way", options.along.join(" or ")));
            }
            if let Some(base_pos) = hidden_base {
                let here = snap.position.context("ship position unavailable")?;
                cast_to_equidistant_stop(client, here, Some(home), Some(base_pos), &snap, ctx).await?;
                continue;
            }
            let cargo = client.call("list_cargo", json!({})).await.ok();
            let (cast_kg, reserve_kg) = (fuel.effective_per_cast_kg(), options.effective_fuel_reserve_kg());
            let has = compute_fuel_headroom(snap.fuel.unwrap_or(0.0), cargo.as_ref(), cast_kg, 1, reserve_kg);
            let (ready_kg, needs_kg) = (has.ready_fuel_kg, cast_kg + has.bingo_floor_kg);
            if ready_kg < needs_kg {
                let why = format!("a cast more takes {needs_kg:.0} kg of fuel, and {ready_kg:.0} kg are aboard");
                return goes_straight(why);
            }
            let place = match on_heap(|| cast_out_cold_space(client, ctx)).await {
                Err(none) if none.is::<NoWay>() => return goes_straight(none.to_string()),
                place => place?,
            };
            options.log_decision("empty_stop", json!({"place": place}));
            let wanted = FuelWanted { floor_kg: Some(has.bingo_floor_kg), ..FuelWanted::default() };
            on_heap(|| execute_refuel(client, wanted, options, Some(ctx))).await?;
            continue;
        };
        // Until the end of its charge the cast home can be broken off.
        let here = snap.position.context("ship position unavailable")?;
        let quote = client.call("get_cast_quote", hop(here, home)).await.unwrap_or_default();
        let charge_s = parse_cast_quote(&quote).and_then(|quote| quote.charge_s).unwrap_or(0.0);
        let left_s = followed_by.saturating_duration_since(Instant::now()).as_secs_f64() - charge_s;
        if left_s <= 0.0 {
            break;
        }
        client.wait_event(&["object_added"], due_in(left_s, ctx.look_due())).await?;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::cast::{FORMS_S, execute_cast};
    use crate::exec::leap_game::{LeapGame, TRANSIT_S};
    use crate::guard::cast_away;
    use crate::overlay::{HiddenBase, LocalOverlay, PilotProfile, PilotThreatTier};
    use crate::runner::EscapePlace;
    use crate::safety::read_safety_snapshot;
    use crate::telemetry::LogSink;
    use ghost_world::safety_filter::WorldState;
    use ghost_world::shapes::{add, norm, sub};
    use serde_json::Value;
    use std::collections::VecDeque;
    use std::sync::Arc;

    const HERE: Vec3 = [500_000.0, 0.0, 0.0];
    const HOME: Vec3 = [500_000.0, 0.0, 5.0e10];

    fn put_beside(game: &mut LeapGame, name: &'static str, km: f64) {
        game.players.push((name, add(HERE, [0.0, 1_000.0 * km, 0.0]), [0.0; 3]));
    }

    /// A stranger in view of a ship with so much fuel, and how long after each of its landings somebody comes after it.
    fn be_seen(game: &mut LeapGame, fuel_kg: f64, followed_after_s: &[f64]) {
        put_beside(game, "Stranger", 40.0);
        (game.fuel_kg, game.followed_after_s) = (fuel_kg, followed_after_s.iter().copied().collect());
    }

    fn options_with_home(home: Vec3) -> RunOptions {
        let mut options = RunOptions::default();
        Arc::make_mut(&mut options.overlay).fuel.home_point = Some(home);
        options
    }

    fn options_with_hidden_base(base: Vec3) -> RunOptions {
        let mut options = RunOptions::default();
        let fuel = &mut Arc::make_mut(&mut options.overlay).fuel;
        fuel.home_point = Some(base);
        fuel.hidden_base = true;
        options
    }

    /// Looks round, casts to this place, after so many seconds without anybody in view if that is given, and returns what
    /// the log tells, with the time of each record.
    async fn cast_to(
        to: Vec3,
        gone_for_s: Option<u64>,
        change: impl FnOnce(&mut LeapGame, &mut RunOptions),
    ) -> (LeapGame, Vec<(f64, Value)>) {
        let mut game = LeapGame::new(HERE, HOME, 0.0);
        let mut options = options_with_home(HOME);
        change(&mut game, &mut options);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("watch.ndjson");
        let sink = LogSink::spawn(&path, "gmind-test").unwrap();
        options.log = Some(sink.clone());
        read_safety_snapshot(&mut game, &options.limits).await.unwrap();
        if let Some(gone_for_s) = gone_for_s {
            game.players.clear();
            tokio::time::sleep(Duration::from_secs(gone_for_s)).await;
        }
        Box::pin(execute_cast(&mut game, None, Some(to), None, false, 0.0, &options)).await.unwrap();
        let left_m = norm(sub(game.position, to));
        assert!(left_m < 1_000.0, "{left_m:.0} m from its goal");
        sink.flush();
        let log = std::fs::read_to_string(&path).unwrap();
        let records = log.lines().map(|line| serde_json::from_str::<Value>(line).unwrap());
        let records = records.filter(|record| record["kind"] == "decision");
        (game, records.map(|record| (record["ts_ms"].as_f64().unwrap() / 1_000.0, record)).collect())
    }

    fn times_s(log: &[(f64, Value)], name: &str) -> Vec<f64> {
        log.iter().filter(|(_, record)| record["name"] == name).map(|(at_s, _)| *at_s).collect()
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_home_goes_by_an_empty_place_when_a_stranger_was_in_view_lately() {
        type Change = fn(&mut LeapGame, &mut RunOptions);
        let nobody: Change = |_, _| ();
        let stranger: Change = |game, _| put_beside(game, "Stranger", 40.0);
        let too_near: Change = |game, _| put_beside(game, "Stranger", 1.0);
        let raider: Change = |game, _| game.raiders = vec![("Caird", add(HERE, [0.0, 90_000.0, 0.0]), [0.0; 3])];
        let friend: Change = |game, options| {
            put_beside(game, "Friend", 40.0);
            let (name, tier) = ("Friend".into(), PilotThreatTier::Friend);
            let (cast_ability, parked_radius_m, hours_played, notes) = Default::default();
            options.limits.pilot_profiles = vec![PilotProfile { name, tier, cast_ability, parked_radius_m, hours_played, notes }];
        };
        let with_a_friend: Change = |game, options| {
            put_beside(game, "Stranger", 40.0);
            put_beside(game, "Friend", 0.02);
            options.along = vec!["Friend".into()];
        };
        // A cast more, the one home and what an escape takes come to 540 kg, and a cast takes 165 kg.
        let too_little_fuel: Change = |game, _| be_seen(game, 530.0, &[]);
        let just_enough: Change = |game, _| be_seen(game, 550.0, &[]);
        let from_the_hold: Change = |game, _| {
            be_seen(game, 300.0, &[]);
            game.hold_kg = 300.0;
        };
        // They come while the ship looks round, while its cast home charges, and when nothing stops that any more.
        let followed: Change = |game, _| be_seen(game, 900.0, &[10.0]);
        let during_the_charge: Change = |game, _| be_seen(game, 900.0, &[36.0]);
        let too_late: Change = |game, _| be_seen(game, 900.0, &[52.0]);
        let followed_on_little_fuel: Change = |game, _| be_seen(game, 700.0, &[10.0]);
        for (what, change, gone_for_s, stops, is_straight) in [
            ("nobody", nobody, None, 0, false),
            ("a stranger", stranger, None, 1, false),
            ("a stranger too near for a cast", too_near, None, 1, false),
            ("a stranger 595 s ago", stranger, Some(595), 1, false),
            ("a stranger 605 s ago", stranger, Some(605), 0, false),
            ("a raider", raider, None, 0, false),
            ("a friend", friend, None, 0, false),
            ("a friend who comes along", with_a_friend, None, 0, true),
            ("too little fuel", too_little_fuel, None, 0, true),
            ("just enough fuel", just_enough, None, 1, false),
            ("more fuel in the hold", from_the_hold, None, 1, false),
            ("a follower", followed, None, 2, false),
            ("a follower during the charge", during_the_charge, None, 2, false),
            ("a follower too late to stop it", too_late, None, 1, false),
            ("a follower, and too little fuel", followed_on_little_fuel, None, 1, true),
        ] {
            let (_, log) = cast_to(HOME, gone_for_s, change).await;
            let landed_s = times_s(&log, "cast_completed");
            let found = (times_s(&log, "empty_stop").len(), !times_s(&log, "straight_home").is_empty());
            assert_eq!(found, (stops, is_straight), "{what}: {landed_s:?}");
            assert_eq!(landed_s.len(), stops + 1, "{what}");
            if what == "a stranger" {
                // The cast there took 40 s from its plot on, and so long after it the one home can still be broken off.
                let charged_s = landed_s[1] - FORMS_S - TRANSIT_S - landed_s[0];
                assert!((38.0..50.0).contains(&charged_s), "charged {charged_s:.1} s after the landing");
            }
        }
        // What does not go home, or is home already, loses nobody. With no empty place in reach it goes straight.
        let (away, near, no_space) = (add(HOME, [0.0, 0.0, 1.0e9]), add(HERE, [0.0, 0.0, 30_000.0]), 5.0e9);
        for (to, home, reach_m, is_straight) in [
            (away, HOME, 1.7e16, false),
            (near, near, 1.7e16, false),
            ([HERE[0], 0.0, no_space], [HERE[0], 0.0, no_space], 1.0e10, true),
        ] {
            let (_, log) = cast_to(to, None, |game, options| {
                put_beside(game, "Stranger", 40.0);
                game.reach_m = reach_m;
                Arc::make_mut(&mut options.overlay).fuel.home_point = Some(home);
            })
            .await;
            let found = ["cast_completed", "empty_stop", "straight_home"].map(|name| times_s(&log, name).len());
            assert_eq!(found, [1, 0, usize::from(is_straight)], "to {to:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn hidden_base_inbound_always_doglegs_equidistant_and_fresh_even_with_nobody_in_view() {
        let known = [2.0e10, 0.0, 0.0];
        let base = [2.0e10, 0.0, 5.0e10]; // 50 million km from known
        let span = norm(sub(base, known));
        let mut options = options_with_hidden_base(base);

        // Run two independent trips with NOBODY in view and verify:
        // 1) Both take 2 casts (1 empty stop + 1 into base).
        // 2) Both hops are long (150-300 million km) and equidistant (|hop1 - hop2| < 0.1 * span).
        // 3) Trip 2 chooses a genuinely fresh stop far from Trip 1's stop.
        let mut stops = Vec::new();
        for trip in 0..2 {
            let mut game = LeapGame::new(known, base, 0.0);
            game.fuel_kg = 1_200.0;
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("watch.ndjson");
            let sink = LogSink::spawn(&path, "gmind-test").unwrap();
            options.log = Some(sink.clone());

            Box::pin(execute_cast(&mut game, None, Some(base), None, false, 0.0, &options))
                .await
                .unwrap();
            assert_eq!(game.casts.len(), 2, "trip {trip}: expected 2 hops via equidistant empty stop");
            let stop = game.casts[0];
            let hop1 = norm(sub(stop, known));
            let hop2 = norm(sub(base, stop));
            assert!(
                (HIDDEN_LONG_HOP_MIN_M - 1.0e6..=HIDDEN_LONG_HOP_MAX_M + 1.0e6).contains(&hop1),
                "trip {trip}: hop1 {:.1} Gm outside 150-300 Gm",
                hop1 / 1.0e9
            );
            assert!(
                (hop1 - hop2).abs() < 0.1 * span,
                "trip {trip}: |hop1 - hop2| = {:.1} Gm must be < 10% of {:.1} Gm span",
                (hop1 - hop2).abs() / 1.0e9,
                span / 1.0e9
            );
            assert!(norm(sub(game.position, base)) < 1_000.0);
            stops.push(stop);
            sink.flush();
        }
        assert!(
            norm(sub(stops[0], stops[1])) >= MIN_HIDDEN_STOP_REPEAT_M,
            "consecutive hidden-base trips must pick a fresh stop each time"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn hidden_base_signature_during_look_or_charge_triggers_new_stop_but_friends_do_not() {
        let known = [2.0e10, 0.0, 0.0];
        let base = [2.0e10, 0.0, 5.0e10];

        // 1. Unidentified signature turns up during look-around at the stop (10 s after landing) -> re-hops!
        let mut game_look = LeapGame::new(known, base, 0.0);
        game_look.fuel_kg = 1_500.0;
        game_look.sig_followed_after_s = VecDeque::from([10.0]);
        let opts = options_with_hidden_base(base);
        Box::pin(execute_cast(&mut game_look, None, Some(base), None, false, 0.0, &opts))
            .await
            .unwrap();
        assert_eq!(game_look.casts.len(), 3, "signature during look-around must force a second empty stop");
        assert!(norm(sub(game_look.position, base)) < 1_000.0);

        // 2. Unidentified signature turns up during the charge into the hidden base (36 s after landing)
        //    -> aborts the charge and casts to a fresh empty stop! (4 commits: stop1, aborted base, stop2, base).
        let mut game_charge = LeapGame::new(known, base, 0.0);
        game_charge.fuel_kg = 1_500.0;
        game_charge.sig_followed_after_s = VecDeque::from([36.0]);
        let opts2 = options_with_hidden_base(base);
        Box::pin(execute_cast(&mut game_charge, None, Some(base), None, false, 0.0, &opts2))
            .await
            .unwrap();
        assert_eq!(
            (game_charge.casts.len(), game_charge.aborts),
            (4, 1),
            "signature during charge must abort (1 abort) and re-hop (3 completed casts + 1 aborted commit)"
        );
        assert!(norm(sub(game_charge.position, base)) < 1_000.0);

        // 3. Our own side's ship (friend) at the stop with a matching signature in list_signatures
        //    must NOT count as a stranger.
        let mut game_friend = LeapGame::new(known, base, 0.0);
        game_friend.fuel_kg = 1_500.0;
        game_friend.later.push((50.0, |game| {
            let friend_pos = add(game.position, [0.0, 40_000.0, 0.0]);
            game.players.push(("Ally", friend_pos, [0.0; 3]));
            game.signatures.push(("ALLY1", friend_pos, 6_000.0));
        }));
        let mut opts_friend = options_with_hidden_base(base);
        opts_friend.limits.pilot_profiles.push(PilotProfile {
            name: "Ally".into(),
            tier: PilotThreatTier::Friend,
            cast_ability: Default::default(),
            parked_radius_m: None,
            hours_played: None,
            notes: String::new(),
        });
        Box::pin(execute_cast(&mut game_friend, None, Some(base), None, false, 0.0, &opts_friend))
            .await
            .unwrap();
        assert_eq!(game_friend.casts.len(), 2, "friendly ship signature must not trigger an extra stop");
    }

    #[tokio::test(start_paused = true)]
    async fn hidden_base_refuses_short_fuel_or_along_never_goes_straight() {
        let known = [2.0e10, 0.0, 0.0];
        let base = [2.0e10, 0.0, 5.0e10];
        let opts = options_with_hidden_base(base);

        // 1. Too little fuel for 2 hops + reserve (needs 2 * 165 + 200 = 530 kg; 400 kg is enough for
        //    1 straight cast, so a hidden base MUST refuse before casting instead of going straight!).
        let mut low_in = LeapGame::new(known, base, 0.0);
        low_in.fuel_kg = 400.0;
        let err_in = Box::pin(execute_cast(&mut low_in, None, Some(base), None, false, 0.0, &opts))
            .await
            .unwrap_err()
            .to_string();
        assert!(err_in.contains(HIDDEN_BASE_REFUSED), "{err_in}");
        assert_eq!(low_in.casts.len(), 0, "must never cast straight on short fuel");

        // 2. Outbound from hidden base with too little fuel for 2 hops also refuses before leaving.
        let mut low_out = LeapGame::new(base, known, 0.0);
        low_out.fuel_kg = 400.0;
        let err_out = Box::pin(execute_cast(&mut low_out, None, Some(known), None, false, 0.0, &opts))
            .await
            .unwrap_err()
            .to_string();
        assert!(err_out.contains(HIDDEN_BASE_REFUSED), "{err_out}");
        assert_eq!(low_out.casts.len(), 0, "must never depart hidden base straight on short fuel");

        // 3. A ship riding along (`along` non-empty) also refuses rather than going straight.
        let mut opts_along = options_with_hidden_base(base);
        opts_along.along = vec!["Buddy".into()];
        let mut with_along = LeapGame::new(known, base, 0.0);
        with_along.fuel_kg = 1_200.0;
        let err_along = Box::pin(execute_cast(&mut with_along, None, Some(base), None, false, 0.0, &opts_along))
            .await
            .unwrap_err()
            .to_string();
        assert!(err_along.contains(HIDDEN_BASE_REFUSED), "{err_along}");
        assert_eq!(with_along.casts.len(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn hidden_base_outbound_doglegs_and_escape_never_waits() {
        let base = [2.0e10, 0.0, 5.0e10];
        let known = [2.0e10, 0.0, 0.0];
        let span = norm(sub(known, base));

        // 1. Outbound cast from a `[[hidden_bases]]` entry goes via a fresh equidistant long stop first.
        let mut opts = RunOptions::default();
        Arc::make_mut(&mut opts.overlay).hidden_bases.push(HiddenBase {
            name: "camp".into(),
            solar_system_id: None,
            position: base,
            radius_m: None,
        });
        let mut out_game = LeapGame::new(base, known, 0.0);
        out_game.fuel_kg = 1_200.0;
        let res = Box::pin(execute_cast(&mut out_game, None, Some(known), None, false, 0.0, &opts))
            .await
            .unwrap();
        assert_eq!(out_game.casts.len(), 2, "outbound cast from hidden base must take 2 hops");
        assert_eq!(res["legs"], json!(2));
        let stop = out_game.casts[0];
        let hop1 = norm(sub(stop, base));
        let hop2 = norm(sub(known, stop));
        assert!(
            (HIDDEN_LONG_HOP_MIN_M - 1.0e6..=HIDDEN_LONG_HOP_MAX_M + 1.0e6).contains(&hop1),
            "outbound hop1 {:.1} Gm outside 150-300 Gm",
            hop1 / 1.0e9
        );
        assert!(
            (hop1 - hop2).abs() < 0.1 * span,
            "outbound |hop1 - hop2| = {:.1} Gm must be < 10% of span",
            (hop1 - hop2).abs() / 1.0e9
        );
        assert!(norm(sub(out_game.position, known)) < 1_000.0);

        // 2. Emergency escape (`cast_away`) from a hidden base NEVER waits for a hidden-base dogleg.
        let mut esc_game = LeapGame::new(base, known, 0.0);
        esc_game.fuel_kg = 400.0; // short for 2 hops, plenty for 1 escape cast!
        let ws = WorldState { pos: base, sunlit_external_k: 100.0, ..Default::default() };
        cast_away(&mut esc_game, &ws, &opts).await.unwrap();
        assert_eq!(esc_game.casts.len(), 1, "emergency escape must leave immediately in 1 cast");

        // 3. Outbound landmark lookup resolves gate positions from Atlas for equidistant hops.
        let mut atlas = ghost_world::atlas::Atlas::default();
        atlas.system_mut(30000001).record_landmark(ghost_world::atlas::AtlasLandmark {
            kind: "gate".into(),
            name: "Stargate (SYS-B)".into(),
            position: known,
            to_system_id: Some(30000002),
            to_system_name: Some("SYS-B".into()),
            radius_m: None,
            frostline_m: None,
            sun_frostline_m: None,
        });
        let mut opts_atlas = opts.clone();
        opts_atlas.atlas = Some(atlas);
        assert_eq!(
            resolve_outbound_dest_pos(30000001, Some("SYS-B"), None, None, &opts_atlas),
            Some(known)
        );

        // 4. Overlay TOML parses both `[fuel] hidden_base = true` and `[[hidden_bases]]`.
        let toml_text = r#"
[fuel]
home_system_id = 30000001
home_point = [10000000000.0, 0.0, 50000000000.0]
hidden_base = true

[[hidden_bases]]
name = "camp"
solar_system_id = 30000002
position = [20000000000.0, 0.0, 40000000000.0]
"#;
        let parsed: LocalOverlay = toml::from_str(toml_text).unwrap();
        assert!(parsed.fuel.hidden_base);
        assert_eq!(parsed.fuel.effective_return_casts_in_home(), 2);
        assert!(parsed.is_hidden_base_point(30000001, Some([10.0e9, 0.0, 50.0e9])));
        assert!(parsed.is_hidden_base_point(30000002, Some([20.0e9, 0.0, 40.0e9])));
        assert!(!parsed.is_hidden_base_point(30000001, Some([20.0e9, 0.0, 40.0e9])));
    }

    #[tokio::test(start_paused = true)]
    async fn hidden_base_round_trip_and_post_escape_return_on_single_client_never_skip_stop() {
        let base = [2.0e10, 0.0, 5.0e10];
        let known = [2.0e10, 0.0, 0.0];
        let span = norm(sub(known, base));
        let opts = options_with_hidden_base(base);

        // Reuse ONE live LeapGame client across:
        //   1) Outbound base -> stop1 -> known
        //   2) Inbound  known -> stop2 -> base
        //   3) Outbound base -> stop3 -> known, then Inbound known -> stop4 -> base
        //   4) Emergency cast_away from known, followed by Inbound -> stop5 -> base
        // Every single hidden-base leg must take 2 hops via a fresh equidistant stop!
        let mut game = LeapGame::new(base, known, 0.0);
        game.fuel_kg = 5_000.0;

        // 1. Outbound base -> stop1 -> known (2 casts).
        Box::pin(execute_cast(&mut game, None, Some(known), None, false, 0.0, &opts))
            .await
            .unwrap();
        assert_eq!(game.casts.len(), 2, "outbound leg must take 2 hops");
        let stop1 = game.casts[0];
        assert!(norm(sub(game.position, known)) < 1_000.0);

        // 2. Inbound known -> stop2 -> base (2 more casts, total 4; must NOT reuse stop1!).
        Box::pin(execute_cast(&mut game, None, Some(base), None, false, 0.0, &opts))
            .await
            .unwrap();
        assert_eq!(game.casts.len(), 4, "return leg on same client must take 2 hops, never 1 straight");
        let stop2 = game.casts[2];
        assert!(norm(sub(stop1, stop2)) >= MIN_HIDDEN_STOP_REPEAT_M);
        assert!((norm(sub(stop2, known)) - norm(sub(base, stop2))).abs() < 0.1 * span);
        assert!(norm(sub(game.position, base)) < 1_000.0);

        // 3. Second round trip: outbound -> known (2 casts -> 6), then inbound -> base (2 casts -> 8).
        Box::pin(execute_cast(&mut game, None, Some(known), None, false, 0.0, &opts))
            .await
            .unwrap();
        assert_eq!(game.casts.len(), 6, "second outbound leg must take 2 hops");
        Box::pin(execute_cast(&mut game, None, Some(base), None, false, 0.0, &opts))
            .await
            .unwrap();
        assert_eq!(game.casts.len(), 8, "second inbound leg on same client must take 2 hops");
        let stop4 = game.casts[6];
        assert!(norm(sub(stop2, stop4)) >= MIN_HIDDEN_STOP_REPEAT_M);

        // 4. Emergency cast_away sets kept.empty_place to a non-equidistant cold-space point;
        //    returning to a hidden base afterwards must STILL fly a fresh equidistant stop (2 hops).
        game.position = known;
        let ws = WorldState { pos: known, sunlit_external_k: 100.0, ..Default::default() };
        cast_away(&mut game, &ws, &opts).await.unwrap();
        assert_eq!(game.casts.len(), 9, "escape itself is 1 immediate cast");
        let esc_pos = game.position;
        Box::pin(execute_cast(&mut game, None, Some(base), None, false, 0.0, &opts))
            .await
            .unwrap();
        assert_eq!(
            game.casts.len(),
            11,
            "hidden-base return after cast_away must not reuse non-equidistant escape stop"
        );
        let stop5 = game.casts[9];
        let post_esc_span = norm(sub(base, esc_pos));
        assert!(
            (norm(sub(stop5, esc_pos)) - norm(sub(base, stop5))).abs() < 0.1 * post_esc_span,
            "post-escape hidden-base stop must be equidistant"
        );
        assert!(norm(sub(game.position, base)) < 1_000.0);
    }

    #[tokio::test(start_paused = true)]
    async fn an_escape_far_away_does_for_such_a_stop() {
        // From raiders in weak sunlight the ship casts only 2,500 km away.
        for (raiders, casts) in [(false, 2), (true, 3)] {
            let mut game = LeapGame::new(HERE, HOME, 0.0);
            put_beside(&mut game, "Stranger", 40.0);
            let options = options_with_home(HOME);
            read_safety_snapshot(&mut game, &options.limits).await.unwrap();
            game.players.clear();
            let mut ws = WorldState { pos: HERE, sunlit_external_k: 100.0, ..Default::default() };
            ws.threats.npc_fire_only = raiders;
            cast_away(&mut game, &ws, &options).await.unwrap();
            Box::pin(execute_cast(&mut game, None, Some(HOME), None, false, 0.0, &options)).await.unwrap();
            let is_home = norm(sub(game.position, HOME)) < 1_000.0;
            assert_eq!((game.casts.len(), is_home), (casts, true), "{:?}", game.casts);
        }
    }

    /// An escape makes no stop on its way, so it goes to a place that this would give away only when the mission accepts that.
    #[tokio::test(start_paused = true)]
    async fn an_escape_goes_where_the_mission_says_unless_that_gives_home_away() {
        let other = [500_000.0, 0.0, -5.0e10];
        for (what, options, at, may_reveal, is_seen, gets_there) in [
            ("home", options_with_home(HOME), HOME, false, false, true),
            ("home, seen", options_with_home(HOME), HOME, false, true, false),
            ("home, seen, accepted", options_with_home(HOME), HOME, true, true, true),
            ("elsewhere, seen", options_with_home(HOME), other, false, true, true),
            ("hidden base", options_with_hidden_base(HOME), HOME, false, false, false),
            ("hidden base, accepted", options_with_hidden_base(HOME), HOME, true, false, true),
        ] {
            let mut game = LeapGame::new(HERE, HOME, 0.0);
            if is_seen {
                put_beside(&mut game, "Stranger", 40.0);
            }
            let options = RunOptions { escape_to: Some(EscapePlace { at, may_reveal }), ..options };
            read_safety_snapshot(&mut game, &options.limits).await.unwrap();
            game.players.clear();
            let mut ws = WorldState { pos: HERE, sunlit_external_k: 100.0, ..Default::default() };
            ws.threats.npc_fire_only = true;
            cast_away(&mut game, &ws, &options).await.unwrap();
            let is_there = norm(sub(game.position, at)) < 1_000.0;
            assert_eq!((game.casts.len(), is_there), (1, gets_there), "{what}: {:?}", game.casts);
        }
    }

    /// Where open space is out of reach, an escape goes to shade that the ship knows.
    #[tokio::test(start_paused = true)]
    async fn an_escape_goes_home_only_when_it_knows_no_other_shade() {
        let (home, other) = ([5.0e9, 0.0, 0.0], [0.0, 4.0e9, 0.0]);
        for (shades, goes_to) in [(vec![home, other], other), (vec![home], home), (vec![other, home], other)] {
            let mut game = LeapGame::new(HERE, home, 0.0);
            game.reach_m = 1.0e10;
            put_beside(&mut game, "Stranger", 40.0);
            let options = options_with_home(home);
            read_safety_snapshot(&mut game, &options.limits).await.unwrap();
            let ws = WorldState { pos: HERE, atlas_shades: shades, ..Default::default() };
            cast_away(&mut game, &ws, &options).await.unwrap();
            assert!(norm(sub(game.position, goes_to)) < 1_000.0, "{:?}", game.position);
        }
    }
}
