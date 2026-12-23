//! Continuous safety-chain guard and emergency escape execution backed by `ghost-world`.
//!
//! Evaluates `ghost_world::safety_filter::chain`, restores ship power (`set_ship_power`) when off,
//! cancels active casts and docking mode, wraps with Thermal Salve / Psyche Inoculation, chooses
//! between 300 Gm cold open-space cast, `cast_away`, and Leap/sublight `Shade` / `AwayThenShade`
//! escapes, and supports cooling in shade until the safety chain closes so recoverable contacts
//! (`Heat`, `StrainAndCorruption`) can auto-resume the interrupted mission step.

use crate::exec::cast::CAST_WAY_BLOCKED;
use crate::exec::flight::wait_for_flight_unsuppressed;
use crate::exec::leap::LeapLeg;
use crate::exec::nav::{NoWay, flight_end, order_flight, safe_unit_toward};
use crate::exec::pace::{Patience, SOON, Trend, up_to};
use crate::group_fire::{Company, all_round};
use crate::resolve::{
    DEFAULT_SHADE_CLEARANCE_M, SHADE_GAP_M, compute_anti_sun_shade_point, find_cargo_item, find_nearest_occluder,
    resolve_ability,
};
use crate::runner::{LeaseKeeper, RunOptions};
use crate::safety::{
    SafetySnapshot, StaggeredPollCache, build_live_world_state, build_live_world_state_cached,
    is_cast_plotted, mark_group_fire, read_safety_snapshot, see_company,
};
use anyhow::{Result, bail};
pub use ghost_world::cast::{
    ESCAPE_LEAP_MIN_CAP_MJ, FCU_LEAP_CLEAR_RANGE_M, LASER_KILL_RANGE_M, MAX_UNPROVEN_HEAT_SHADE_M,
    close_armed_attacker_needs_leap_first, point_within_a_leap, shade_within_a_leap,
    should_cast_for_escape, should_cast_out_of_heat,
};
use ghost_world::leap::simulate_leap_leg;
use ghost_world::safety_filter::{
    BACKUP_LEAP_MIN_DISTANCE_M, BackupPlan, BackupPrimitive, ChainState, PLAYER_HUNTER_CLEAR_M,
    RiskEnvelope, SafetyCalibration, SafetyContact, WorldState, chain, point_in_hazard_zone,
    point_in_kill_zone,
};
use ghost_world::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};
use gmind_client::GhostClient;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Default clearance (m) when flying to a backup point.
const POINT_GAP_M: f64 = 50.0;
/// Minimum distance (m) from any ship before casting straight out without Leaping clear first.
const DIRECT_CAST_CLEAR_M: f64 = 25_000.0;
/// Minimum distance (m) considered safely off-grid for fallback `cast_away` destinations.
const FAR_M: f64 = 1.0e9;
const MIN_OFFGRID_CAST_M: f64 = 100_000_000.0;
/// Primary outward cast distance (m) into cold open space away from every star.
pub const COLD_SPACE_CAST_DIST_M: f64 = 300_000_000_000.0;
/// Shorter cold-space fallback distance (m) if the 300 Gm quote has high spread or low arrival.
const COLD_SPACE_FALLBACK_DIST_M: f64 = 200_000_000_000.0;
/// Inner cold-space rings tried when 300/200 Gm cross a small system's edge (Sigils 0.8.3.0+)
/// or exceed fit accuracy without entering the Caustics.
const COLD_SPACE_RING_DISTANCES_M: [f64; 5] = [
    COLD_SPACE_CAST_DIST_M,
    COLD_SPACE_FALLBACK_DIST_M,
    100_000_000_000.0,
    50_000_000_000.0,
    15_000_000_000.0,
];
/// Hard ceiling (m) on any single escape Leap target to reject stale cross-system coordinates.
pub const MAX_ESCAPE_LEAP_M: f64 = 2_000_000.0;
/// Minimum separation (m) from recent cold-space/atlas escape points so repeated escapes do not
/// revisit predictable coordinates.
pub const MIN_COLD_ESCAPE_REPEAT_M: f64 = 20_000_000_000.0;
/// Minimum separation (m) from recent `AwayThenShade` sublight/Leap escape points.
pub const MIN_AWAY_ESCAPE_REPEAT_M: f64 = 25_000.0;
/// Maximum number of recent escape points remembered in-process for anti-repeat filtering.
const MAX_RECENT_ESCAPE_POINTS: usize = 12;
/// Golden angle (rad) for well-distributed azimuth sampling around an escape cone.
const GOLDEN_ANGLE_RAD: f64 = 2.399_963_229_728_653;

static ESCAPE_RNG_COUNTER: AtomicU64 = AtomicU64::new(1);
static RECENT_ESCAPE_POINTS: OnceLock<Mutex<VecDeque<Vec3>>> = OnceLock::new();

fn recent_escape_store() -> &'static Mutex<VecDeque<Vec3>> {
    RECENT_ESCAPE_POINTS.get_or_init(|| Mutex::new(VecDeque::with_capacity(MAX_RECENT_ESCAPE_POINTS)))
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn u64_unit_f64(x: u64) -> f64 {
    ((x >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Returns a fresh per-escape entropy seed from wall clock, process ID, and monotonic counter.
pub fn next_escape_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let pid = std::process::id() as u64;
    let seq = ESCAPE_RNG_COUNTER.fetch_add(1, Ordering::Relaxed);
    splitmix64(
        nanos
            ^ pid.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ seq.wrapping_mul(0xbf58_476d_1ce4_e5b9),
    )
}

/// Records an escape destination in the process-wide anti-repeat ring buffer.
pub fn record_recent_escape_point(point: Vec3) {
    if !point.iter().all(|c| c.is_finite()) {
        return;
    }
    if let Ok(mut guard) = recent_escape_store().lock() {
        guard.push_back(point);
        while guard.len() > MAX_RECENT_ESCAPE_POINTS {
            guard.pop_front();
        }
    }
}

/// Returns the most recently used escape points (oldest to newest).
pub fn recent_escape_points() -> Vec<Vec3> {
    recent_escape_store()
        .lock()
        .map(|g| g.iter().copied().collect())
        .unwrap_or_default()
}

/// Seeds the process-wide recent-escape ring buffer from persisted state (e.g. `daemon_state.json`).
pub fn seed_recent_escape_points(points: &[Vec3]) {
    if points.is_empty() {
        return;
    }
    if let Ok(mut guard) = recent_escape_store().lock() {
        for &pt in points {
            if !pt.iter().all(|c| c.is_finite()) {
                continue;
            }
            if guard.iter().all(|&existing| norm(sub(existing, pt)) > 1.0) {
                guard.push_back(pt);
            }
        }
        while guard.len() > MAX_RECENT_ESCAPE_POINTS {
            guard.pop_front();
        }
    }
}

/// Error returned inside the runner when a recoverable safety-chain contact (`Heat` or
/// `StrainAndCorruption`, where `contact.drops_mission() == false`) preempted a step and
/// successfully escaped to safety so the outer step loop can cool down and auto-resume.
#[derive(Debug)]
pub(crate) struct RecoverablePreemption {
    pub contact: SafetyContact,
    pub reason: String,
    pub escape: BackupExecution,
}

impl std::fmt::Display for RecoverablePreemption {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "guard preempted on {:?} ({}); executed backup {} (shaded={}, cast={})",
            self.contact,
            self.reason,
            self.escape.action,
            self.escape.reached_shade,
            self.escape.cast_escaped
        )
    }
}

impl std::error::Error for RecoverablePreemption {}

/// True when nobody is within 25 km and the ship is not taking active fire, so a direct cast out
/// is safe without Leaping clear first.
pub fn clear_for_direct_cast(state: &WorldState) -> bool {
    !state.threats.under_active_fire
        && !state.threats.attacking_me
        && !state.threats.hull_damage_rose
        && state
            .threats
            .nearest_player_m
            .is_none_or(|m| m > DIRECT_CAST_CLEAR_M)
        && state
            .threats
            .nearest_raider_m
            .is_none_or(|m| m > DIRECT_CAST_CLEAR_M)
        && state
            .nearby_players
            .iter()
            .all(|p| norm(sub(p.pos, state.pos)) > DIRECT_CAST_CLEAR_M)
}

fn threat_origin(state: &WorldState) -> Option<Vec3> {
    state
        .threats
        .attacker_pos
        .or(state.threats.known_hostile_pos)
        .or_else(|| {
            state
                .nearby_players
                .iter()
                .min_by(|a, b| norm(sub(a.pos, state.pos)).total_cmp(&norm(sub(b.pos, state.pos))))
                .map(|p| p.pos)
        })
        .or(state.threats.hazard_source_pos)
}

/// Computes an open-range emergency Leap destination 60 km away from the closest active threat
/// (or outward anti-sun when no threat position is known) so the ship rapidly clears the 12 km
/// Cutting Laser kill envelope before plotting a Cast.
pub fn open_range_escape_point(state: &WorldState, from: Vec3) -> Vec3 {
    let dir = threat_origin(state)
        .and_then(|t| normalize(sub(from, t)))
        .or_else(|| normalize(sub(from, state.nearest_sun(from))))
        .unwrap_or([1.0, 0.0, 0.0]);
    add(from, scale(dir, PLAYER_HUNTER_CLEAR_M.max(60_000.0)))
}

/// Guards a single escape Leap target against cross-system stale coordinates or capacitor infeasibility.
pub fn ensure_leap_reachable(point: Vec3, from: Vec3, state: &WorldState) -> Result<()> {
    let dist = norm(sub(point, from));
    if !dist.is_finite() || dist > MAX_ESCAPE_LEAP_M {
        bail!(
            "escape target {dist:.0} m away exceeds max Leap reach ({MAX_ESCAPE_LEAP_M:.0} m); replanning"
        );
    }
    if dist >= BACKUP_LEAP_MIN_DISTANCE_M {
        let leg = simulate_leap_leg(&state.ship_params, dist, 1_500.0, 0.8, false);
        let max_cap = state
            .cap_max_mj
            .max(state.cap_mj)
            .max(state.ship_params.cap_max_mj);
        if max_cap > 0.0 && leg.cap_used_mj > max_cap * 1.25 + 1.0 {
            bail!(
                "escape target {dist:.0} m away needs {:.1} MJ (exceeds full capacitor {max_cap:.1} MJ)",
                leg.cap_used_mj
            );
        }
    }
    Ok(())
}

/// Candidate cold open-space cast destinations 300 Gm (and 200 Gm fallback) outward away from
/// every star in the system, maximizing clearance from all stars while avoiding kill/hazard zones.
pub fn cold_space_cast_candidates(state: &WorldState) -> Vec<Vec3> {
    let suns = state.effective_suns();
    let nearest = state.nearest_sun(state.pos);
    let centroid = if suns.is_empty() {
        [0.0; 3]
    } else {
        let inv = 1.0 / (suns.len() as f64);
        let mut c = [0.0; 3];
        for s in &suns {
            c[0] += s[0] * inv;
            c[1] += s[1] * inv;
            c[2] += s[2] * inv;
        }
        c
    };
    let primary = normalize(sub(state.pos, nearest)).unwrap_or([1.0, 0.0, 0.0]);
    let ref_up = if primary[1].abs() < 0.9 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let u = normalize(cross(primary, ref_up)).unwrap_or([0.0, 1.0, 0.0]);
    let v = normalize(cross(primary, u)).unwrap_or([0.0, 0.0, 1.0]);
    let non_threat_goal = if threat_origin(state).is_none()
        && !state.threats.under_active_fire
        && !state.threats.known_hostile_evade
    {
        state.mission_goal
    } else {
        None
    };

    let mut dirs = vec![primary];
    if let Some(goal) = non_threat_goal
        && let Some(to_goal) = normalize(sub(goal, state.pos))
    {
        dirs.push(to_goal);
    }
    if let Some(from_center) = normalize(sub(state.pos, centroid))
        && dot(from_center, primary) < 0.99
    {
        dirs.push(from_center);
    }
    dirs.extend([u, scale(u, -1.0), v, scale(v, -1.0)]);

    let min_star_dist = |pt: Vec3| -> f64 {
        suns.iter()
            .map(|&s| norm(sub(pt, s)))
            .fold(f64::INFINITY, f64::min)
    };
    let mut out = Vec::new();
    for dist_m in COLD_SPACE_RING_DISTANCES_M {
        let mut ring: Vec<(Vec3, f64, bool)> = dirs
            .iter()
            .enumerate()
            .map(|(idx, &d)| {
                let pt = add(state.pos, scale(d, dist_m));
                let msd = min_star_dist(pt);
                let direct_ok = if non_threat_goal.is_some() {
                    msd >= dist_m * 0.8
                } else {
                    idx == 0 && msd >= dist_m * 0.8
                };
                (pt, msd, direct_ok)
            })
            .filter(|(pt, _, _)| {
                !point_in_kill_zone(*pt, &state.kill_zones)
                    && !point_in_hazard_zone(*pt, &state.hazard_zones)
            })
            .collect();
        if let Some(goal) = non_threat_goal {
            ring.sort_by(|a, b| {
                b.2.cmp(&a.2)
                    .then_with(|| norm(sub(a.0, goal)).total_cmp(&norm(sub(b.0, goal))))
                    .then_with(|| b.1.total_cmp(&a.1))
            });
        } else {
            ring.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| b.1.total_cmp(&a.1)));
        }
        let limit = if dist_m >= COLD_SPACE_FALLBACK_DIST_M {
            ring.len()
        } else {
            2
        };
        out.extend(ring.into_iter().take(limit).map(|(pt, _, _)| pt));
    }
    out
}

fn cold_space_cast_candidates_varied_ringed(
    state: &WorldState,
    recent: &[Vec3],
    seed: u64,
) -> Vec<(usize, Vec3)> {
    let suns = state.effective_suns();
    let nearest = state.nearest_sun(state.pos);
    let primary = normalize(sub(state.pos, nearest)).unwrap_or([1.0, 0.0, 0.0]);
    let ref_up = if primary[1].abs() < 0.9 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let u = normalize(cross(primary, ref_up)).unwrap_or([0.0, 1.0, 0.0]);
    let v = normalize(cross(primary, u)).unwrap_or([0.0, 0.0, 1.0]);
    let min_star_dist = |pt: Vec3| -> f64 {
        suns.iter()
            .map(|&s| norm(sub(pt, s)))
            .fold(f64::INFINITY, f64::min)
    };

    let mut rng = splitmix64(seed);
    let mut fresh_out: Vec<(usize, Vec3)> = Vec::new();
    let mut stale_fallback: Vec<(usize, Vec3)> = Vec::new();

    for (ring_idx, &base_dist) in COLD_SPACE_RING_DISTANCES_M.iter().enumerate() {
        rng = splitmix64(rng ^ (ring_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let base_phi = u64_unit_f64(rng) * std::f64::consts::TAU;
        let mut ring_fresh: Vec<Vec3> = Vec::new();
        let mut ring_stale: Vec<Vec3> = Vec::new();

        for k in 0..8usize {
            rng = splitmix64(rng);
            let u_theta = u64_unit_f64(rng);
            rng = splitmix64(rng);
            let u_dist = u64_unit_f64(rng);

            let phi = base_phi + (k as f64) * GOLDEN_ANGLE_RAD;
            // Stay in the outward anti-sun hemisphere (20 to 72 deg off primary) while spreading
            // broadly across 3D bearings so repeated escapes from the same gate/hideout never
            // converge on a predictable straight-line ray.
            let theta = 0.35 + u_theta * 0.90;
            let dist_m = (base_dist * (0.72 + u_dist * 0.46)).max(10_000_000_000.0);

            let lateral = add(scale(u, phi.cos()), scale(v, phi.sin()));
            let dir = normalize(add(
                scale(primary, theta.cos()),
                scale(lateral, theta.sin()),
            ))
            .unwrap_or(primary);
            let pt = add(state.pos, scale(dir, dist_m));

            if min_star_dist(pt) < dist_m * 0.75
                || point_in_kill_zone(pt, &state.kill_zones)
                || point_in_hazard_zone(pt, &state.hazard_zones)
            {
                continue;
            }
            let far_from_recent = recent
                .iter()
                .all(|&r| norm(sub(pt, r)) >= MIN_COLD_ESCAPE_REPEAT_M);
            let far_from_picked = ring_fresh
                .iter()
                .all(|&p| norm(sub(pt, p)) >= MIN_COLD_ESCAPE_REPEAT_M);
            if far_from_recent && far_from_picked {
                ring_fresh.push(pt);
                if ring_fresh.len() >= 2 {
                    break;
                }
            } else if ring_stale.len() < 2 {
                ring_stale.push(pt);
            }
        }

        for pt in ring_fresh {
            fresh_out.push((ring_idx, pt));
        }
        for pt in ring_stale {
            stale_fallback.push((ring_idx, pt));
        }
    }

    fresh_out.extend(stale_fallback);
    // Append deterministic fallback candidates last so escape never fails solely because every
    // varied sample was excluded.
    for pt in cold_space_cast_candidates(state) {
        let d = norm(sub(pt, state.pos));
        let ring_idx = COLD_SPACE_RING_DISTANCES_M
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (d - *a).abs().total_cmp(&(d - *b).abs()))
            .map(|(i, _)| i)
            .unwrap_or(0);
        fresh_out.push((ring_idx, pt));
    }
    fresh_out
}

/// Varies an `AwayThenShade` escape point's bearing (14 to 34 deg off the baseline vector, keeping
/// `dot >= 0.82` so motion remains strictly away from threats) and distance (90% to 120% within
/// Leap reach) while avoiding kill zones, hazard zones, close threat re-entry, and recent escape
/// points within `MIN_AWAY_ESCAPE_REPEAT_M` (25 km). Falls back to `escape_point` unchanged if no
/// varied point passes every safety check.
pub fn vary_away_escape_point(
    escape_point: Vec3,
    from: Vec3,
    state: &WorldState,
    recent: &[Vec3],
    seed: u64,
) -> Vec3 {
    let orig_vec = sub(escape_point, from);
    let orig_dist = norm(orig_vec);
    if !orig_dist.is_finite() || orig_dist < 1_000.0 {
        return escape_point;
    }
    let orig_dir = scale(orig_vec, 1.0 / orig_dist);
    let ref_up = if orig_dir[1].abs() < 0.9 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let u = normalize(cross(orig_dir, ref_up)).unwrap_or([0.0, 1.0, 0.0]);
    let v = normalize(cross(orig_dir, u)).unwrap_or([0.0, 0.0, 1.0]);

    let threat = threat_origin(state);
    let orig_threat_dist = threat.map(|t| norm(sub(escape_point, t)));
    let from_threat_dist = threat.map(|t| norm(sub(from, t)));
    let orig_clears_hunter = orig_threat_dist.is_some_and(|d| d >= PLAYER_HUNTER_CLEAR_M);
    let orig_moves_away = match (orig_threat_dist, from_threat_dist) {
        (Some(od), Some(fd)) => od > fd + 1_000.0,
        _ => false,
    };

    let mut rng = splitmix64(seed);
    let base_phi = u64_unit_f64(rng) * std::f64::consts::TAU;
    let mut fallback_varied: Option<Vec3> = None;

    for k in 0..12usize {
        rng = splitmix64(rng);
        let u_theta = u64_unit_f64(rng);
        rng = splitmix64(rng);
        let u_dist = u64_unit_f64(rng);

        let phi = base_phi + (k as f64) * GOLDEN_ANGLE_RAD;
        let theta = 0.24 + u_theta * 0.35; // ~14 to 34 deg -> cos(theta) >= 0.829
        let dist_m = (orig_dist * (0.90 + u_dist * 0.30)).min(MAX_ESCAPE_LEAP_M);
        let lateral = add(scale(u, phi.cos()), scale(v, phi.sin()));
        let dir = normalize(add(
            scale(orig_dir, theta.cos()),
            scale(lateral, theta.sin()),
        ))
        .unwrap_or(orig_dir);
        let cand = add(from, scale(dir, dist_m));

        if point_in_kill_zone(cand, &state.kill_zones)
            || point_in_hazard_zone(cand, &state.hazard_zones)
            || ensure_leap_reachable(cand, from, state).is_err()
        {
            continue;
        }
        if let Some(t) = threat {
            let cand_td = norm(sub(cand, t));
            if orig_clears_hunter && cand_td < PLAYER_HUNTER_CLEAR_M {
                continue;
            }
            if orig_moves_away
                && let Some(fd) = from_threat_dist
                && cand_td < fd + orig_dist * 0.5
            {
                continue;
            }
        }
        let far_from_recent = recent
            .iter()
            .all(|&r| norm(sub(cand, r)) >= MIN_AWAY_ESCAPE_REPEAT_M);
        if far_from_recent {
            return cand;
        }
        if fallback_varied.is_none() {
            fallback_varied = Some(cand);
        }
    }

    fallback_varied.unwrap_or(escape_point)
}

/// Restores ship power via `set_ship_power {"on": true}` if `list_abilities` reports power is off.
pub async fn ensure_ship_power(client: &mut impl GhostClient, state_powered: bool) -> bool {
    let needs_power = if !state_powered {
        true
    } else {
        client
            .call("list_abilities", json!({}))
            .await
            .ok()
            .and_then(|v| v["ship_powered"].as_bool())
            == Some(false)
    };
    if needs_power {
        return client
            .call("set_ship_power", json!({"on": true}))
            .await
            .is_ok();
    }
    false
}

/// Detects whether the ship can execute a Cast escape via shared `ghost_world::wire` parsing
/// (requires online Torchlighter + Cast Torch on `list_modules`, with legacy `list_abilities`
/// fallback only when `list_modules` is unavailable).
async fn has_casting_gear(client: &mut impl GhostClient) -> bool {
    if let Ok(mods) = client.call("list_modules", json!({})).await {
        return ghost_world::wire::parse_fitted_modules(&mods).has_casting_gear;
    }
    false
}

/// Evaluates `ghost_world::safety_filter::chain` against live telemetry and logs a replayable
/// `psf_snapshot` (`SnapshotKind::Chain`) when `options.log` is configured.
pub async fn evaluate_guard_chain(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    baseline_hull_damage: f64,
    step_index: Option<usize>,
    options: &RunOptions,
) -> (WorldState, ChainState) {
    let mut ws = build_live_world_state(client, snap, &options.avoid_zones).await;
    options.add_known_shade(snap.solar_system_id, &mut ws);
    if snap.hull_damage > baseline_hull_damage + 0.5 {
        ws.threats.hull_damage_rose = true;
    }
    mark_group_fire(&mut ws, snap);
    let env = RiskEnvelope::default();
    let cal = SafetyCalibration::default();
    let state = chain(&ws, &env, &cal);
    if let Some(ref sink) = options.log {
        sink.write_chain_snapshot("guard_chain", step_index, &ws, &env, &state);
    }
    (ws, state)
}

async fn evaluate_guard_chain_cached(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    baseline_hull_damage: f64,
    step_index: Option<usize>,
    options: &RunOptions,
    cache: &mut StaggeredPollCache,
) -> (WorldState, ChainState) {
    let mut ws = build_live_world_state_cached(client, snap, &options.avoid_zones, cache).await;
    options.add_known_shade(snap.solar_system_id, &mut ws);
    if snap.hull_damage > baseline_hull_damage + 0.5 {
        ws.threats.hull_damage_rose = true;
    }
    mark_group_fire(&mut ws, snap);
    let env = RiskEnvelope::default();
    let cal = SafetyCalibration::default();
    let state = chain(&ws, &env, &cal);
    if let Some(ref sink) = options.log {
        sink.write_chain_snapshot("guard_chain", step_index, &ws, &env, &state);
    }
    (ws, state)
}

/// Executes a Cast hop to a concrete 3D point or `target_id` during emergency escape.
async fn execute_escape_cast(
    client: &mut impl GhostClient,
    plot_args: Value,
    options: &RunOptions,
) -> Result<()> {
    Box::pin(crate::exec::cast::execute_cast_escape_sequence(
        client,
        plot_args,
        "escape_cast",
        options,
    ))
    .await
}

/// Checks whether a parsed cast quote is clean and safe to commit (ready verdict under
/// `evaluate_hop_quote` / `evaluate_cast_quote`, no miss/Caustics/system-edge risk, and landing
/// spread <= 500 km).
fn quote_is_clean(quote: &Value, is_point_hop: bool) -> bool {
    let Some(parsed) = ghost_world::cast::parse_cast_quote(quote) else {
        return false;
    };
    let verdict = if is_point_hop {
        ghost_world::cast::evaluate_hop_quote(&parsed, 0.95, false)
    } else {
        ghost_world::cast::evaluate_cast_quote(&parsed, 0.95)
    };
    verdict == ghost_world::cast::CastQuoteVerdict::Ready && parsed.landing_spread_m <= 500_000.0
}

/// Casts 300 Gm (falling back through 200 / 100 / 50 / 15 Gm rings when a smaller system's edge
/// or fit accuracy would otherwise risk the Caustics) outward into cold open space away from every
/// star.
///
/// If a cold open-space quote reports `castable == false` solely because post-cast cooldown or
/// settle is still running (`cooldown_s > 0` / `settle_left_s > 0`), waits out up to 25 s of
/// cooldown and re-quotes before falling back to system sites (preventing fallback onto a sunlit
/// site right as cooldown expires).
pub async fn cast_to_cold_space(
    client: &mut impl GhostClient,
    state: &WorldState,
    options: &RunOptions,
) -> Result<Vec3> {
    let mut refueled = false;
    let mut cooldown = Patience::new(25, up_to(Duration::from_secs(2), options.poll_interval));
    let mut tried_per_ring: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::new();
    let mut skipped_rings: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut total_tried = 0usize;
    let recent = recent_escape_points();
    let seed = next_escape_seed();

    for (ring_idx, pt) in cold_space_cast_candidates_varied_ringed(state, &recent, seed) {
        if total_tried >= 10 {
            break;
        }
        let distance = norm(sub(pt, state.pos));
        if skipped_rings.contains(&ring_idx) {
            continue;
        }
        let count = tried_per_ring.entry(ring_idx).or_insert(0);
        if *count >= 2 {
            continue;
        }
        *count += 1;
        total_tried += 1;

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

        // Wait out brief post-cast cooldown/settle on cold open-space candidates instead of
        // burning through candidates during cooldown and landing on a sunlit fallback site.
        while !quote_is_clean(&quote, true) {
            if let Some(ref ctrl) = options.control_file
                && crate::daemon::stop_requested(ctrl).is_some()
            {
                break;
            }
            let Some(parsed) = ghost_world::cast::parse_cast_quote(&quote) else {
                break;
            };
            if parsed.shielded {
                bail!("cannot cast to cold space while Displacement Shield is active");
            }
            let wait_s = match ghost_world::cast::evaluate_hop_quote(&parsed, 0.95, false) {
                ghost_world::cast::CastQuoteVerdict::WaitCooldown { seconds }
                | ghost_world::cast::CastQuoteVerdict::WaitSettle { seconds } => seconds,
                _ => break,
            };
            if let Some(ref hb) = options.heartbeat {
                hb.beat();
            }
            let wait = up_to(Duration::from_secs_f64(wait_s.clamp(0.1, 2.0)), options.poll_interval);
            if !cooldown.wait(client, &[], wait).await {
                break;
            }
            quote = client
                .call("get_cast_quote", req.clone())
                .await
                .unwrap_or_default();
        }
        if let Some(parsed) = ghost_world::cast::parse_cast_quote(&quote) {
            if parsed.shielded {
                bail!("cannot cast to cold space while Displacement Shield is active");
            }
            if matches!(
                ghost_world::cast::evaluate_hop_quote(&parsed, 0.95, false),
                ghost_world::cast::CastQuoteVerdict::Refuel { .. }
            ) && !refueled
            {
                refueled = true;
                let _ = crate::exec::dock::refuel_bays_from_cargo(
                    client, None, None, None, None, options,
                )
                .await;
                quote = client.call("get_cast_quote", req).await.unwrap_or_default();
            }
        }
        if quote_is_clean(&quote, true) {
            let plot = json!({
                "target_id": 0,
                "x": pt[0],
                "y": pt[1],
                "z": pt[2],
                "distance": distance,
                "align": true,
            });
            match execute_escape_cast(client, plot, options).await {
                Err(err) if err.to_string().contains(CAST_WAY_BLOCKED) => continue,
                cast => cast?,
            }
            record_recent_escape_point(pt);
            return Ok(pt);
        }
        // If this distance ring crosses the system edge or carries miss/Caustics risk, skip the
        // rest of this ring and step down to a closer ring immediately. A cast that breaks within
        // the ship's reach has something in its way, which another direction may not have.
        if let Some(parsed) = ghost_world::cast::parse_cast_quote(&quote)
            && match ghost_world::cast::evaluate_hop_quote(&parsed, 0.95, false) {
                ghost_world::cast::CastQuoteVerdict::LeavesSystem { .. }
                | ghost_world::cast::CastQuoteVerdict::MissRisk { .. } => true,
                ghost_world::cast::CastQuoteVerdict::LowArrivalRisk { .. } => {
                    parsed.min_reach_m.is_some_and(|reach| distance >= reach)
                }
                _ => false,
            }
        {
            skipped_rings.insert(ring_idx);
        }
    }
    bail!(NoWay("no cold open-space cast destination quoted clean".into()))
}

/// Casts away from danger: tries cold open space first (stepping inward from 300 Gm to 15 Gm so
/// small systems stay inside the system edge), then safe remembered `atlas_shades` (> 1 Gm), then
/// `list_cast_targets` preferring non-sites (stargates/celestials) before sites.
pub async fn cast_away(
    client: &mut impl GhostClient,
    state: &WorldState,
    options: &RunOptions,
) -> Result<String> {
    match cast_to_cold_space(client, state, options).await {
        Ok(pt) => {
            return Ok(format!(
                "CastToColdSpace [{:.0}, {:.0}, {:.0}]",
                pt[0], pt[1], pt[2]
            ));
        }
        Err(err)
            if err.to_string().contains("Displacement Shield")
                || err.to_string().contains("held_still") =>
        {
            return Err(err);
        }
        Err(_) => {}
    }

    let mut refueled = false;

    // 2. Remembered safe atlas shades (> 1 Gm), preferring shades not recently used.
    let recent = recent_escape_points();
    let mut fresh_shades: Vec<Vec3> = Vec::new();
    let mut stale_shades: Vec<Vec3> = Vec::new();
    for &pt in &state.atlas_shades {
        if point_in_kill_zone(pt, &state.kill_zones)
            || point_in_hazard_zone(pt, &state.hazard_zones)
            || norm(sub(pt, state.pos)) <= FAR_M
        {
            continue;
        }
        if recent
            .iter()
            .all(|&r| norm(sub(pt, r)) >= MIN_COLD_ESCAPE_REPEAT_M)
        {
            fresh_shades.push(pt);
        } else {
            stale_shades.push(pt);
        }
    }
    // Rotate fresh shades using escape entropy so multiple safe shades are varied instead of
    // always picking the single farthest entry.
    if fresh_shades.len() > 1 {
        let rot = (next_escape_seed() as usize) % fresh_shades.len();
        fresh_shades.rotate_left(rot);
    }
    stale_shades.sort_by(|a, b| norm(sub(*b, state.pos)).total_cmp(&norm(sub(*a, state.pos))));
    fresh_shades.extend(stale_shades);
    for pt in fresh_shades.into_iter().take(10) {
        let distance = norm(sub(pt, state.pos));
        let req = json!({"target_id": 0, "x": pt[0], "y": pt[1], "z": pt[2], "distance": distance});
        let mut quote = client
            .call("get_cast_quote", req.clone())
            .await
            .unwrap_or_default();
        if let Some(parsed) = ghost_world::cast::parse_cast_quote(&quote)
            && parsed.shielded
        {
            bail!("cannot cast away while Displacement Shield is active");
        }
        if quote["fuel_short"] == true && !refueled {
            refueled = true;
            let _ = crate::exec::dock::refuel_bays_from_cargo(client, None, None, None, None, options).await;
            quote = client.call("get_cast_quote", req).await.unwrap_or_default();
        }
        if quote_is_clean(&quote, true) {
            let plot = json!({"target_id": 0, "x": pt[0], "y": pt[1], "z": pt[2], "distance": distance, "align": true});
            execute_escape_cast(client, plot, options).await?;
            record_recent_escape_point(pt);
            return Ok(format!("CastToShade [{:.0}, {:.0}, {:.0}]", pt[0], pt[1], pt[2]));
        }
    }

    // 3. Fallback: list_cast_targets, non-sites before sites.
    let listed = client.call("list_cast_targets", json!({})).await?;
    let mut candidates: Vec<(u8, f64, u64, String)> = listed["targets"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|t| {
            let d = t["distance"].as_f64()?;
            if d < MIN_OFFGRID_CAST_M {
                return None;
            }
            let id = t["target_id"]
                .as_u64()
                .or_else(|| t["target_id"].as_str()?.parse().ok())?;
            let name = t["name"].as_str().unwrap_or("target").to_owned();
            let is_site = t["kind"] == "site";
            let tier = match (is_site, d > FAR_M) {
                (false, true) => 0,
                (false, false) => 1,
                (true, true) => 2,
                (true, false) => 3,
            };
            Some((tier, d, id, name))
        })
        .collect();
    candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
    let mut sunlit_fallback: Option<(u64, String)> = None;
    for (_, _, id, name) in candidates {
        let req = json!({"target_id": id});
        let mut quote = client
            .call("get_cast_quote", req.clone())
            .await
            .unwrap_or_default();
        if let Some(parsed) = ghost_world::cast::parse_cast_quote(&quote)
            && parsed.shielded
        {
            bail!("cannot cast away while Displacement Shield is active");
        }
        if quote["fuel_short"] == true && !refueled {
            refueled = true;
            let _ = crate::exec::dock::refuel_bays_from_cargo(client, None, None, None, None, options).await;
            quote = client.call("get_cast_quote", req).await.unwrap_or_default();
        }
        if quote_is_clean(&quote, false) {
            let dest_temp = quote["external_k"]
                .as_f64()
                .or_else(|| quote["destination_external_k"].as_f64())
                .or_else(|| quote["temperature_k"].as_f64());
            if dest_temp.is_some_and(|t| t >= ghost_world::SHADOW_TEMP_K) {
                if sunlit_fallback.is_none() {
                    sunlit_fallback = Some((id, name));
                }
                continue;
            }
            execute_escape_cast(client, json!({"target_id": id, "align": true}), options).await?;
            return Ok(format!("CastAway to \"{name}\" (target_id {id})"));
        }
    }
    if let Some((id, name)) = sunlit_fallback {
        execute_escape_cast(client, json!({"target_id": id, "align": true}), options).await?;
        return Ok(format!("CastAway to \"{name}\" (target_id {id})"));
    }
    bail!("no safe destination available for cast_away")
}

/// Calls off a plotted cast, which keeps the Leap from engaging.
async fn drop_plotted_cast(client: &mut impl GhostClient) {
    if is_cast_plotted(client).await {
        let _ = client.call("cast_abort", json!({})).await;
    }
}

/// How near to its goal a Leap away comes to rest. It ends 2 to 4 km short, and up to 4 km beside its line because it
/// engages while the ship still turns.
const ENDS_WITHIN_M: f64 = 5_000.0;

/// A place that one Leap from `here` takes the ship to where nobody could hit it before it got away from
/// there as well: `away`, or one in another direction or a few times as far.
pub(crate) fn place_aside(company: &Company, ws: &WorldState, here: Vec3, away: Vec3) -> Option<Vec3> {
    let cap_left_mj =
        |way_m: f64| ws.cap_mj - simulate_leap_leg(&ws.ship_params, way_m, 0.0, 0.8, false).cap_used_mj;
    let away = sub(away, here);
    let far_m = (1..=4).map(|times| f64::from(times) * norm(away));
    let far_m = far_m.take_while(|way_m| cap_left_mj(*way_m) >= ESCAPE_LEAP_MIN_CAP_MJ);
    let ways: Vec<Vec3> = normalize(away).into_iter().chain(all_round()).collect();
    let mut places = far_m.flat_map(|way_m| ways.iter().map(move |way| add(here, scale(*way, way_m))));
    places.find(|place| {
        !point_in_kill_zone(*place, &ws.kill_zones)
            && !point_in_hazard_zone(*place, &ws.hazard_zones)
            && company.is_out_of_reach(*place, ENDS_WITHIN_M)
    })
}

/// Uses one item of this type from the hold. Returns whether it did.
async fn use_one(client: &mut impl GhostClient, type_name: &str) -> bool {
    let Ok(Some(item_id)) = find_cargo_item(client, type_name).await else {
        return false;
    };
    client.call("use_item", json!({"item_id": item_id})).await.is_ok()
}

/// Uses the Thermal Salve that the plan counts on, unless the ship is still immune to heat.
async fn use_salve(client: &mut impl GhostClient, ws: &WorldState, plan: Option<&BackupPlan>) -> bool {
    plan.is_some_and(|plan| plan.use_thermal_salve)
        && !ws.heat_immune
        && use_one(client, "Thermal Salve").await
}

/// Takes the ship by Leap to the [`place_aside`] from the players around it, on a salve if the plan for the
/// way out counts on one, and looks at it there. `None` when there is no such place.
pub(crate) async fn step_aside(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    ws: &WorldState,
    plan: Option<&BackupPlan>,
    options: &RunOptions,
) -> Option<(BackupExecution, SafetySnapshot)> {
    let here = snap.position?;
    let company = see_company(client, snap, &options.limits).await?;
    let away = open_range_escape_point(ws, here);
    let away = vary_away_escape_point(away, here, ws, &recent_escape_points(), next_escape_seed());
    let place = place_aside(&company, ws, here, away)?;
    let thermal_salve_used = use_salve(client, ws, plan).await;
    drop_plotted_cast(client).await;
    let (_, leap_used) = fly_backup_leg(client, place, false, true, options).await;
    record_recent_escape_point(place);
    let _ = client.call("stop", json!({})).await;
    let look = read_safety_snapshot(client, &options.limits).await.ok()?;
    let [x, y, z] = place;
    let escape = BackupExecution {
        action: format!("StepAside to [{x:.0}, {y:.0}, {z:.0}]"),
        thermal_salve_used,
        psyche_inoc_used: false,
        leap_used,
        cast_escaped: false,
        power_restored: false,
        destination: Some(place),
        reached_shade: look.is_shaded(options.limits.sunlit_k),
    };
    Some((escape, look))
}

/// Places in the system of the ship where it was to find shade and stood in the sun, or to which it found no
/// way.
#[derive(Debug, Default)]
pub struct NoShade(Mutex<(u64, Vec<Vec3>)>);

impl NoShade {
    /// The places in this system. Those in any other are forgotten.
    fn known_in(&self, solar_system_id: u64) -> MutexGuard<'_, (u64, Vec<Vec3>)> {
        let mut known = self.0.lock().expect("nothing panics while holding it");
        if known.0 != solar_system_id {
            *known = (solar_system_id, Vec::new());
        }
        known
    }

    /// Has `ws` look for shade elsewhere.
    pub(crate) fn leave_out(&self, solar_system_id: u64, ws: &mut WorldState) {
        let known = self.known_in(solar_system_id);
        ws.no_shade.clone_from(&known.1);
        ws.failed_shades_in_system = known.1.len() as u32;
    }

    fn has(&self, point: Vec3) -> bool {
        self.0.lock().expect("nothing panics while holding it").1.contains(&point)
    }

    /// Adds a place after a flight there is over, which has ended with `end`.
    pub(crate) fn add(
        &self,
        client: &mut impl GhostClient,
        goal_id: Option<&str>,
        snap: &SafetySnapshot,
        point: Vec3,
        end: &str,
    ) {
        self.known_in(snap.solar_system_id).1.push(point);
        let what = json!({
            "goal_id": goal_id, "point": point, "end": end, "external_k": snap.external_k,
            "position": snap.position,
        });
        client.log_change("no_shade", &format!("{point:?}"), what);
    }
}

/// Escapes as [`execute_guard_escape`] does, and goes on for as long as the place where the ship was to find
/// shade turns out to be in the sun.
pub(crate) async fn escape_into_shade(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    ws: &WorldState,
    plan: Option<&BackupPlan>,
    options: &RunOptions,
) -> Result<BackupExecution> {
    let mut done = execute_guard_escape(client, snap, ws, plan, options).await?;
    while done.destination.is_some_and(|point| options.no_shade.has(point)) {
        let look = read_safety_snapshot(client, &options.limits).await?;
        let (ws, state) = evaluate_guard_chain(client, &look, snap.hull_damage, None, options).await;
        let plan = match state {
            ChainState::Open { plan, .. } => plan,
            ChainState::Closed { best_backup, .. } => Some(best_backup),
        };
        let next = execute_guard_escape(client, &look, &ws, plan.as_ref(), options).await?;
        done = BackupExecution {
            thermal_salve_used: done.thermal_salve_used || next.thermal_salve_used,
            psyche_inoc_used: done.psyche_inoc_used || next.psyche_inoc_used,
            leap_used: done.leap_used || next.leap_used,
            power_restored: done.power_restored || next.power_restored,
            ..next
        };
    }
    Ok(done)
}

/// Summary of a `ghost-world` emergency backup executed after an in-flight safety preemption.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BackupExecution {
    pub action: String,
    pub thermal_salve_used: bool,
    pub psyche_inoc_used: bool,
    pub leap_used: bool,
    pub cast_escaped: bool,
    pub power_restored: bool,
    pub destination: Option<[f64; 3]>,
    pub reached_shade: bool,
}

/// Executes a full `ghost-world` guard escape from `(snap, ws, plan)`: restores ship power if off,
/// clears casts/docking, wraps consumables, runs `cast_to_cold_space` / `cast_away` on combat,
/// raider fire, heat, strain, or when no safe shade sits within Leap range, or flies `Shade` /
/// `AwayThenShade` with Leap.
pub async fn execute_guard_escape(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    ws: &WorldState,
    plan: Option<&BackupPlan>,
    options: &RunOptions,
) -> Result<BackupExecution> {
    let power_restored = ensure_ship_power(client, ws.ship_powered).await;

    drop_plotted_cast(client).await;
    if ws.docking_mode {
        let _ = client.call("cancel_docking", json!({})).await;
    }

    let thermal_salve_used = use_salve(client, ws, plan).await;
    let psyche_inoc_used =
        plan.is_some_and(|plan| plan.use_psyche_inoc) && use_one(client, "Psyche Inoculation").await;

    let casts = has_casting_gear(client).await;
    let heat_cast = casts
        && plan.is_some_and(|p| should_cast_out_of_heat(ws, p))
        && clear_for_direct_cast(ws);

    // Extreme heat or unproven far shade with casting gear -> 300 Gm cold open-space cast beats
    // a long sunlit Leap.
    if heat_cast {
        if let Ok(pt) = cast_to_cold_space(client, ws, options).await {
            let _ = client.call("stop", json!({})).await;
            return Ok(BackupExecution {
                action: format!(
                    "CastToColdSpace [{:.0}, {:.0}, {:.0}]",
                    pt[0], pt[1], pt[2]
                ),
                thermal_salve_used,
                psyche_inoc_used,
                leap_used: false,
                cast_escaped: true,
                power_restored,
                destination: Some(pt),
                reached_shade: true,
            });
        }
        if let Ok(label) = cast_away(client, ws, options).await {
            let _ = client.call("stop", json!({})).await;
            return Ok(BackupExecution {
                action: label,
                thermal_salve_used,
                psyche_inoc_used,
                leap_used: false,
                cast_escaped: true,
                power_restored,
                destination: None,
                reached_shade: true,
            });
        }
    }

    let ship_pos = snap.position.unwrap_or(ws.pos);

    // 0.8.3.1 Cutting Laser lethality guard: inside 12 km of an armed non-NPC attacker with online
    // Leap, NEVER sit stationary through a ~12 s Cast align+charge (Eclipsite/Radiantium kills a
    // 2,100 HP hull in 10-12 s). Leap out past 12 km first (~2.2 s on Twin Boosters), then cast.
    if close_armed_attacker_needs_leap_first(ws, !snap.aggressors.is_empty()) {
        if ws.docked {
            let _ = client.call("undock", json!({})).await;
        }
        let base_away = match plan.map(|b| &b.primitive) {
            Some(BackupPrimitive::AwayThenShade { escape_point, .. })
                if norm(sub(*escape_point, ship_pos)) >= 25_000.0 =>
            {
                *escape_point
            }
            _ => open_range_escape_point(ws, ship_pos),
        };
        let varied_away = vary_away_escape_point(
            base_away,
            ship_pos,
            ws,
            &recent_escape_points(),
            next_escape_seed(),
        );
        let _ = ensure_leap_reachable(varied_away, ship_pos, ws);
        // Only as far as clears the attacker: the cast has to start charging as soon as it can.
        let clear_point = add(
            ship_pos,
            scale(safe_unit_toward(ship_pos, varied_away), FCU_LEAP_CLEAR_RANGE_M + 5_000.0),
        );
        let (_, leap_used) = fly_backup_leg(client, clear_point, false, true, options).await;
        record_recent_escape_point(varied_away);
        if casts && let Ok(label) = cast_away(client, ws, options).await {
            let _ = client.call("stop", json!({})).await;
            return Ok(BackupExecution {
                action: format!("LeapClearThenCast ({label})"),
                thermal_salve_used,
                psyche_inoc_used,
                leap_used,
                cast_escaped: true,
                power_restored,
                destination: None,
                reached_shade: true,
            });
        }
        let _ = client.call("stop", json!({})).await;
        return Ok(BackupExecution {
            action: format!(
                "LeapClear to [{:.0}, {:.0}, {:.0}]",
                varied_away[0], varied_away[1], varied_away[2]
            ),
            thermal_salve_used,
            psyche_inoc_used,
            leap_used,
            cast_escaped: false,
            power_restored,
            destination: Some(varied_away),
            reached_shade: false,
        });
    }

    // Under raider/hostile fire, close player company (<= 5 km, e.g. crowded mining rock),
    // strain, Hold, or shade outside Leap range with casting gear -> cast away immediately instead
    // of crawling or hiding beside the crowded rock.
    let close_player_crowd = snap
        .nearby_players
        .iter()
        .any(|p| p.distance_m <= crate::safety::PARKED_OK_CLOSE_FLOOR_M);
    if (should_cast_for_escape(ws, plan, casts, !snap.aggressors.is_empty())
        || (casts && close_player_crowd && ws.internal_k < 800.0))
        && let Ok(label) = cast_away(client, ws, options).await
    {
        let _ = client.call("stop", json!({})).await;
        return Ok(BackupExecution {
            action: label,
            thermal_salve_used,
            psyche_inoc_used,
            leap_used: false,
            cast_escaped: true,
            power_restored,
            destination: None,
            reached_shade: true,
        });
    }

    match plan.map(|b| &b.primitive) {
        Some(BackupPrimitive::Shade {
            point,
            use_leap,
            undock_first,
            ..
        }) => {
            if *undock_first || ws.docked {
                let _ = client.call("undock", json!({})).await;
            }
            let _ = ensure_leap_reachable(*point, ship_pos, ws);
            let want_leap = *use_leap && norm(sub(*point, ship_pos)) >= BACKUP_LEAP_MIN_DISTANCE_M;
            let (shaded, leap_used) =
                fly_backup_leg(client, *point, true, want_leap, options).await;
            let _ = client.call("stop", json!({})).await;
            record_recent_escape_point(*point);
            Ok(BackupExecution {
                action: format!(
                    "Shade to [{:.0}, {:.0}, {:.0}]",
                    point[0], point[1], point[2]
                ),
                thermal_salve_used,
                psyche_inoc_used,
                leap_used,
                cast_escaped: false,
                power_restored,
                destination: Some(*point),
                reached_shade: shaded,
            })
        }
        Some(BackupPrimitive::AwayThenShade {
            escape_point,
            shade_point,
            undock_first,
            ..
        }) => {
            if *undock_first || ws.docked {
                let _ = client.call("undock", json!({})).await;
            }
            let varied_escape = vary_away_escape_point(
                *escape_point,
                ship_pos,
                ws,
                &recent_escape_points(),
                next_escape_seed(),
            );
            let _ = ensure_leap_reachable(varied_escape, ship_pos, ws);
            let want_leap_away =
                norm(sub(varied_escape, ship_pos)) >= BACKUP_LEAP_MIN_DISTANCE_M;
            let (_, leap1) =
                fly_backup_leg(client, varied_escape, false, want_leap_away, options).await;
            record_recent_escape_point(varied_escape);
            let want_leap_shade =
                norm(sub(*shade_point, varied_escape)) >= BACKUP_LEAP_MIN_DISTANCE_M;
            let (shaded, leap2) =
                fly_backup_leg(client, *shade_point, true, want_leap_shade, options).await;
            let _ = client.call("stop", json!({})).await;
            Ok(BackupExecution {
                action: format!(
                    "AwayThenShade via [{:.0}, {:.0}, {:.0}] to [{:.0}, {:.0}, {:.0}]",
                    varied_escape[0],
                    varied_escape[1],
                    varied_escape[2],
                    shade_point[0],
                    shade_point[1],
                    shade_point[2]
                ),
                thermal_salve_used,
                psyche_inoc_used,
                leap_used: leap1 || leap2,
                cast_escaped: false,
                power_restored,
                destination: Some(*shade_point),
                reached_shade: shaded,
            })
        }
        _ => {
            if !snap.is_shaded(options.limits.sunlit_k)
                && let Ok(occ) = find_nearest_occluder(client, 30_000.0).await
                && let Ok(geom) =
                    compute_anti_sun_shade_point(client, &occ.ball_id, DEFAULT_SHADE_CLEARANCE_M)
                        .await
                && !ws.gives_no_shade(geom.shade_point)
            {
                let (shaded, leap_used) =
                    fly_backup_leg(client, geom.shade_point, true, false, options).await;
                let _ = client.call("stop", json!({})).await;
                return Ok(BackupExecution {
                    action: format!(
                        "FallbackShade behind {} to [{:.0}, {:.0}, {:.0}]",
                        occ.ball_id,
                        geom.shade_point[0],
                        geom.shade_point[1],
                        geom.shade_point[2]
                    ),
                    thermal_salve_used,
                    psyche_inoc_used,
                    leap_used,
                    cast_escaped: false,
                    power_restored,
                    destination: Some(geom.shade_point),
                    reached_shade: shaded,
                });
            }
            let _ = client.call("stop", json!({})).await;
            Ok(BackupExecution {
                action: "Hold".into(),
                thermal_salve_used,
                psyche_inoc_used,
                leap_used: false,
                cast_escaped: false,
                power_restored,
                destination: None,
                reached_shade: snap.is_shaded(options.limits.sunlit_k),
            })
        }
    }
}

/// Waits in shade (renewing held writer leases) until `ghost_world::safety_filter::chain` returns
/// `ChainState::Closed`, returning `Err` immediately if a mission-dropping contact (`Hit` or
/// `Company`) opens while cooling.
pub async fn cool_and_wait_for_closed_chain(
    client: &mut impl GhostClient,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<()> {
    let mut lease = LeaseKeeper::for_options(options);
    let mut poll_cache = StaggeredPollCache::new();
    let poll = options.poll_interval;
    let mut patience = Patience::new(options.max_flight_polls.clamp(1, 120), poll);
    let mut cooling = Trend::default();
    loop {
        let snap = read_safety_snapshot(client, &options.limits).await?;
        let heat_limit = (snap.overheat_at_k - options.limits.overheat_margin_k).max(0.0);
        let (_, chain_state) = evaluate_guard_chain_cached(
            client,
            &snap,
            baseline_hull_damage,
            None,
            options,
            &mut poll_cache,
        )
        .await;
        match chain_state {
            ChainState::Closed { .. } => {
                // Also verify internal heat is below our overheat margin before resuming.
                if snap.is_shaded(options.limits.sunlit_k) || snap.internal_k < heat_limit {
                    return Ok(());
                }
            }
            ChainState::Open {
                contact, reason, ..
            } if contact.drops_mission() => {
                bail!("mission-dropping contact {contact:?} opened while cooling: {reason}");
            }
            // The escape has tried all the shade that it knew of.
            ChainState::Open { contact: SafetyContact::Heat | SafetyContact::Cover, reason, .. }
                if !snap.is_shaded(options.limits.sunlit_k) =>
            {
                bail!("no shade to cool down in: {reason}");
            }
            ChainState::Open { .. } => {}
        }
        let too_hot_k = snap.internal_k - heat_limit;
        let wait = if too_hot_k > 0.0 { cooling.due(too_hot_k, poll) } else { poll };
        if !patience.wait(client, &["status_effect_disarmed"], wait).await {
            bail!("safety chain did not close before cooldown timeout");
        }
        lease.tick(client).await;
    }
}

/// Flies one escape leg and returns whether it ended in shade and whether it used the Leap.
///
/// A leg to shade (`to_shade`) stops there. Any other leg only opens range, so its Leap engages as
/// soon as the nose points roughly away, and the leg ends when the Leap is let go or the game
/// refuses it, so that the caller's next move (a cast, or the way to shade) starts at once.
async fn fly_backup_leg(
    client: &mut impl GhostClient,
    point: [f64; 3],
    to_shade: bool,
    use_leap: bool,
    options: &RunOptions,
) -> (bool, bool) {
    let gap_m = if to_shade { SHADE_GAP_M } else { POINT_GAP_M };
    let fly_to = |go_around: bool| {
        json!({
            "ball_id": 0,
            "x": point[0],
            "y": point[1],
            "z": point[2],
            "distance": gap_m,
            "go_around": go_around,
        })
    };
    wait_for_flight_unsuppressed(client, options).await;
    if order_flight(client, fly_to(!use_leap)).await.is_err() {
        return (false, false);
    }

    let mut lease = LeaseKeeper::for_options(options);
    let mut leap_used = false;
    if use_leap
        && let Ok(ability) = resolve_ability(client, "Leap").await
        && let Some(mid) = ability.module_id
    {
        let mut leg = if to_shade {
            LeapLeg::toward(client, mid, point, gap_m, options).await
        } else {
            LeapLeg::away(client, mid, point, options).await
        };
        leap_used = leg.fly(client, &mut lease, !to_shade).await;
        if !to_shade {
            return (false, leap_used);
        }
        // The Leap ended the guided flight a few km short of the shade.
        if order_flight(client, fly_to(true)).await.is_err() {
            return (false, leap_used);
        }
    }

    // Nothing tells when the ship crosses into the shade.
    let poll = options.poll_interval;
    // A way out does not have to be flown to its end.
    let polls = if to_shade { options.max_flight_polls } else { options.max_flight_polls.clamp(1, 60) };
    let mut patience = Patience::new(polls, poll);
    while patience.wait(client, &["came_to_rest"], SOON.min(poll)).await {
        lease.tick(client).await;
        let now = client.call("get_temperature", json!({})).await.unwrap_or_default();
        if to_shade && now["external"].as_f64().is_some_and(|outside_k| outside_k < options.limits.sunlit_k) {
            return (true, leap_used);
        }
        let Some(end) = flight_end(client).await else {
            continue;
        };
        let ends_there = end.starts_with("arrived") || end.starts_with("blocked");
        if to_shade && ends_there {
            // (the game calls a flight over while the ship still does up to 27 m/s)
            let ship = client.call("get_ship_state", json!({})).await.unwrap_or_default();
            if ship["speed"].as_f64().is_some_and(|mps| mps >= 1.0) {
                continue;
            }
        }
        let look = read_safety_snapshot(client, &options.limits).await;
        let Some(look) = look.ok().filter(|_| to_shade) else {
            break;
        };
        if look.is_shaded(options.limits.sunlit_k) {
            return (true, leap_used);
        }
        if ends_there {
            options.no_shade.add(client, options.active_goal_id.as_deref(), &look, point, &end);
        }
        break;
    }
    (false, leap_used)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::LeapGame;
    use ghost_world::safety_filter::RolloutOutcome;
    use gmind_client::MockClient;

    #[tokio::test(start_paused = true)]
    async fn a_way_out_without_a_leap_is_flown_on_through_shade() {
        let mut game = LeapGame::with_small_rock();
        game.position = [500_100.0, 0.0, 2_000.0];
        assert!(game.shaded());
        let out = [500_100.0, 0.0, 5_000.0];
        let flown = fly_backup_leg(&mut game, out, false, false, &RunOptions::default()).await;
        assert_eq!(flown, (false, false));
        assert!(norm(sub(game.position, out)) < 60.0, "{:?}", game.position);
    }

    #[tokio::test(start_paused = true)]
    async fn a_place_without_shade_is_forgotten_once_the_ship_is_in_another_system() {
        let (known, mut game) = (NoShade::default(), LeapGame::with_small_rock());
        let mut snap = read_safety_snapshot(&mut game, &RunOptions::default().limits).await.unwrap();
        for system in [1, 2] {
            snap.solar_system_id = system;
            known.add(&mut game, None, &snap, [1.0; 3], "arrived");
        }
        let left_out = [2, 1, 2].map(|system| {
            let mut ws = WorldState::default();
            known.leave_out(system, &mut ws);
            ws.no_shade.len()
        });
        assert_eq!(left_out, [1, 0, 0]);
    }

    #[tokio::test(start_paused = true)]
    async fn backup_leap_reaches_shade_from_a_nose_pointing_away_from_it() {
        // A 6 km rock 70 km off with its shade side facing across the ship's line to it.
        let start = [500_000.0, 0.0, 0.0];
        let rock = [500_000.0, 0.0, 70_000.0];
        let shade = add(rock, scale(normalize(rock).unwrap(), 7_200.0));
        // With an axis off zero, the game refuses the first order.
        for (pitch, refused) in [(0.0, 0), (0.03, 1)] {
            let mut game = LeapGame::new(start, shade, 102.0);
            (game.rock, game.pitch) = (Some((rock, 6_000.0)), pitch);
            let (shaded, leaped) =
                fly_backup_leg(&mut game, shade, true, true, &RunOptions::default()).await;
            assert!(shaded && leaped, "shaded {shaded}, leaped {leaped}");
            assert_eq!((game.engaged.len(), game.refused_flights), (1, refused));
            assert!(norm(sub(shade, game.position)) < 5_000.0);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn backup_leap_from_an_attacker_never_flies_at_them_and_lets_go_once_clear() {
        for off_deg in [0.0, 90.0, 180.0] {
            let start = [500_000.0, 0.0, 0.0];
            let attacker = [495_000.0, 0.0, 0.0];
            let away = [520_000.0, 0.0, 0.0];
            let mut game = LeapGame::new(start, away, off_deg);
            let flown = fly_backup_leg(&mut game, away, false, true, &RunOptions::default()).await;
            assert_eq!(flown, (false, true), "{off_deg} deg");
            // Waiting for the exact line would take another 1.5 s from behind, and the cast that
            // follows only starts charging when the leg is over.
            let engaged_s = game.engaged[0].0;
            assert!(engaged_s < 4.2, "{off_deg} deg: engaged after {engaged_s:.1} s");
            assert!(game.time_s < 8.0, "{off_deg} deg: took {:.1} s", game.time_s);
            let nose_away = dot(game.nose, [1.0, 0.0, 0.0]);
            assert!(nose_away >= 0.5, "{off_deg} deg: engaged at {nose_away:.2}");
            game.advance(20.0);
            let range = norm(sub(game.position, attacker));
            assert!(range > FCU_LEAP_CLEAR_RANGE_M, "{off_deg} deg: ended {range:.0} m from them");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_step_leaps_away_from_a_group_and_goes_on_there_unless_someone_hits_the_ship() {
        // One hit does no damage.
        for hits in [vec![], vec![(9.0, 26.0)], vec![(9.0, 0.0)]] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
            // Three ships that come from 20 km and pass 3 km beside the ship.
            let theirs = |seconds: f64| [500_000.0, 3_000.0, 20_000.0 - 500.0 * seconds];
            game.players =
                ["First", "Second", "Third"].map(|name| (name, theirs(0.0), [0.0, 0.0, -500.0])).into();
            game.fit_cast_gear();
            let is_hit = !hits.is_empty();
            game.hits = hits;
            let wait = crate::step::parse_mission_str(r#"[{"do": "wait", "seconds": 60}]"#).unwrap();
            let options = RunOptions {
                limits: crate::safety::SafetyLimits {
                    sunlit_k: 600.0,
                    overheat_margin_k: 0.0,
                    ..Default::default()
                },
                signals: Some(std::sync::Arc::clone(&game.signals)),
                ..RunOptions::default()
            };
            let run = crate::runner::run_mission(&mut game, &wait, &options).await;
            let (seconds, place) = game.engaged[0];
            let range = norm(sub(place, theirs(seconds)));
            assert!(range > 12_000.0, "it left {range:.0} m from them, when they could fire already");
            if is_hit {
                let err = format!("{:#}", run.unwrap_err());
                assert!(err.contains("CastToColdSpace"), "{err}");
                assert!(game.released[0].0 > seconds && game.plots.len() == 1, "{err}");
            } else {
                let report = run.unwrap();
                assert!(report.steps[0].detail["guard_resumes"].as_u64() > Some(0), "{report:?}");
                assert!(game.plots.is_empty(), "cast away from ships that did nothing");
                let range = norm(sub(game.position, theirs(game.time_s)));
                assert!(range > 17_000.0, "it waited {range:.0} m from them");
            }
        }
    }

    #[tokio::test]
    async fn a_cast_away_tries_other_directions_where_something_is_in_its_way() {
        for (reach_m, quotes) in [(400.0e9, 10), (10.0e9, 5)] {
            let mut client = gmind_client::MockClient::new();
            client.set_default("get_cast_quote", json!({
                "castable": true, "within_system": true, "arrival": 0.12, "break_chance": 0.88,
                "break_warning": true, "reaches": {"charge": reach_m},
            }));
            let ship = WorldState { pos: [500.0e9, 0.0, 0.0], ..Default::default() };
            cast_to_cold_space(&mut client, &ship, &RunOptions::default()).await.unwrap_err();
            let asked = client.history().iter().filter(|call| call.command == "get_cast_quote").count();
            assert_eq!(asked, quotes, "with a reach of {reach_m:.0} m");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_step_that_a_group_interrupts_leaves_a_hot_ship_in_its_shade_only_if_the_sun_would_kill_it() {
        // One hit does no damage.
        for (injuries, heat_grace, internal_k, salves, hits, stays) in [
            (2.0, 0.95, 490.0, 0, vec![], false),
            (2.0, 0.95, 490.0, 4, vec![], false),
            (97.0, 0.95, 300.0, 0, vec![], true),
            (97.0, 0.0, 300.0, 0, vec![], false),
            (97.0, 0.95, 300.0, 0, vec![(7.0, 0.0)], false),
        ] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
            let coming = ([500_000.0, 3_000.0, 20_000.0], [0.0, 0.0, -500.0]);
            game.players = ["First", "Second", "Third"].map(|name| (name, coming.0, coming.1)).into();
            game.hits = hits;
            game.ship.internal_k = internal_k;
            let shell = |heat| json!({"shell_points": injuries, "shell_points_cap": 100.0, "effects": [{"key": "heat", "grace": heat}]});
            for _ in 0..12 {
                game.mock.push_reply("get_shell_status", shell(heat_grace));
            }
            game.mock.set_default("get_shell_status", shell(0.0));
            let cargo = json!({"items": [{"item_id": 7, "type_name": "Thermal Salve", "quantity": salves}]});
            game.mock.set_default("list_cargo", cargo);
            let wait = crate::step::parse_mission_str(r#"[{"do": "wait", "seconds": 60}]"#).unwrap();
            let options = RunOptions {
                limits: crate::safety::SafetyLimits { max_shell_injuries: 100.0, ..Default::default() },
                signals: Some(std::sync::Arc::clone(&game.signals)),
                ..RunOptions::default()
            };
            let run = crate::runner::run_mission(&mut game, &wait, &options).await;
            assert_eq!(game.flown_from.is_empty(), stays, "{:?}", game.flown_from);
            assert_eq!(run.is_err_and(|err| format!("{err:#}").contains("stays in shade")), stays);
            assert_eq!(game.calls.contains_key("use_item"), salves > 0);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_under_attack_does_not_just_step_aside() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        // They are too near from one moment to the next, when one of them hits the ship.
        let coming = ([500_000.0, 3_000.0, 100_000.0], [0.0, 0.0, -20_000.0]);
        game.players = ["First", "Second", "Third"].map(|name| (name, coming.0, coming.1)).into();
        game.hits = vec![(4.2, 26.0)];
        game.fit_cast_gear();
        let wait = crate::step::parse_mission_str(r#"[{"do": "wait", "seconds": 60}]"#).unwrap();
        let options = RunOptions {
            signals: Some(std::sync::Arc::clone(&game.signals)),
            ..RunOptions::default()
        };
        let err = crate::runner::run_mission(&mut game, &wait, &options).await.unwrap_err();
        assert!(format!("{err:#}").contains("LeapClearThenCast"), "{err:#}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_that_a_group_interrupts_is_made_from_where_they_are_no_danger() {
        let (start, there) = ([500_000.0, 0.0, 0.0], [128.0e9, 0.0, 0.0]);
        let mut game = LeapGame::new(start, there, 72.0);
        let coming = ([500_000.0, 3_000.0, 18_000.0], [0.0, 0.0, -500.0]);
        game.players = ["First", "Second", "Third"].map(|name| (name, coming.0, coming.1)).into();
        game.fit_cast_gear();
        let cast = r#"[{"do": "cast", "point": [128000000000.0, 0.0, 0.0]}]"#;
        let cast = crate::step::parse_mission_str(cast).unwrap();
        let report = crate::runner::run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap();
        assert_eq!(report.steps[0].detail["guard_resumes"], 1, "{report:?}");
        assert_eq!((game.casts, game.plots.len(), game.engaged.len()), (vec![there], 2, 1));
    }

    #[test]
    fn the_ship_steps_aside_to_a_place_out_of_everyones_reach() {
        let players = |players: &[(&str, Vec3)]| -> Company {
            let player = |(name, km): &(&str, Vec3)| crate::safety::NearbyShipSummary {
                name: (*name).into(),
                distance_m: 1_000.0 * norm(*km),
                position: Some(scale(*km, 1_000.0)),
                ..Default::default()
            };
            let players: Vec<_> = players.iter().map(player).collect();
            let arms: crate::group_fire::Arms = serde_json::from_str(
                r#"{"pilots": {"Sniper": {"Long Gun": 1}},
                    "weapons": {"Long Gun": {"range_m": 90000, "speed_mps": null, "damage_by_s": [900]}}}"#,
            )
            .unwrap();
            let danger = crate::group_fire::Exposure::new(&players, &arms, 2_100.0, 4_000.0);
            Company::new([0.0; 3], players, std::sync::Arc::new(arms), &danger)
        };
        let mut ws = WorldState { cap_mj: 250.0, ..Default::default() };
        ws.ship_params.leap_speed_mps = 6_500.0;
        let away = [-60_000.0, 0.0, 0.0];
        let one = players(&[("Someone", [3.0, 0.0, 0.0])]);
        assert_eq!(place_aside(&one, &ws, [0.0; 3], away), Some(away));
        // Someone else is there.
        let two = players(&[("Someone", [3.0, 0.0, 0.0]), ("Someone", [-70.0, 0.0, 0.0])]);
        let place = place_aside(&two, &ws, [0.0; 3], away).unwrap();
        let clear_m = [3_000.0, -70_000.0].map(|x| norm(sub(place, [x, 0.0, 0.0])));
        assert!(clear_m[0].min(clear_m[1]) > 34_000.0 && (norm(place) - 60_000.0).abs() < 1.0, "{place:?}");
        // They have the ship in reach from 34 km, and it can end up 5 km from the place.
        let beside = |km: f64| players(&[("Someone", [3.0, 0.0, 0.0]), ("Someone", [-60.0, 0.0, km])]);
        assert_eq!(place_aside(&beside(39.0), &ws, [0.0; 3], away), Some(away));
        assert_ne!(place_aside(&beside(38.0), &ws, [0.0; 3], away), Some(away));
        // They reach farther.
        let sniper = players(&[("Sniper", [3.0, 0.0, 0.0])]);
        assert_eq!(place_aside(&sniper, &ws, [0.0; 3], away), Some([-120_000.0, 0.0, 0.0]));
        // Not into a place to keep out of.
        ws.hazard_zones = vec![(away, 5_000.0)];
        let place = place_aside(&one, &ws, [0.0; 3], away).unwrap();
        assert!(norm(sub(place, away)) > 5_000.0, "{place:?}");
        // The charge has to last for the Leap back out, too.
        ws.cap_mj = 41.0;
        assert_eq!(place_aside(&one, &ws, [0.0; 3], away), None);
    }

    #[test]
    fn cold_space_candidates_avoid_stars_and_kill_zones() {
        let ws = WorldState {
            pos: [10_000.0, 0.0, 0.0],
            sun_pos: [0.0, 0.0, 0.0],
            suns: vec![[0.0, 0.0, 0.0], [0.0, 50_000_000.0, 0.0]],
            ..WorldState::default()
        };
        let cands = cold_space_cast_candidates(&ws);
        assert!(cands.len() >= 5);
        for pt in cands.iter().take(5) {
            assert!(norm(sub(*pt, ws.pos)) >= COLD_SPACE_FALLBACK_DIST_M - 1.0);
        }
    }

    #[tokio::test]
    async fn guard_restores_ship_power_cancels_docking_and_casts_to_cold_space_in_extreme_heat() {
        let mut client = MockClient::new();
        client.set_default(
            "list_abilities",
            json!({
                "ship_powered": false,
                "modules": []
            }),
        );
        client.set_default(
            "list_modules",
            json!({
                "modules": [
                    {"module_id": 1001, "type_name": "Torchlighter", "online": true},
                    {"module_id": 1002, "type_name": "Cast Torch", "online": true}
                ]
            }),
        );
        client.set_default("set_ship_power", json!({"issued": true, "changed": true}));
        client.set_default("cancel_docking", json!({"ok": true}));
        client.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "landing_spread": 5000.0, "fuel_short": false}),
        );
        client.set_default("cast_plot", json!({"ok": true}));
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": false, "off_rad": 1.0}}),
        );
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.0001}}),
        );
        client.set_default(
            "get_cast_status",
            json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
        );
        client.set_default("cast_commit", json!({"ok": true}));
        client.set_default("stop", json!({"ok": true}));

        let ws = WorldState {
            pos: [10_000.0, 0.0, 0.0],
            sun_pos: [0.0, 0.0, 0.0],
            external_k: 900.0,
            internal_k: 550.0,
            overheat_at_k: 500.0,
            ship_powered: false,
            docking_mode: true,
            ..WorldState::default()
        };
        let snap = SafetySnapshot {
            in_space: true,
            ship_ball_id: Some("self-1".into()),
            ship_name: "Scout".into(),
            ship_type: "Reflex".into(),
            solar_system_id: 1,
            position: Some(ws.pos),
            speed: 0.0,
            max_speed: None,
            external_k: 900.0,
            internal_k: 550.0,
            overheat_at_k: 500.0,
            shell_points: 5.0,
            shell_points_cap: 100.0,
            heat_grace: 0.9,
            heat_triggered: false,
            heat_immune: false,
            strain_grace: 0.0,
            strain_armed: false,
            strain_triggered: false,
            corruption_grace: 0.0,
            corruption_armed: false,
            corruption_triggered: false,
            corruption_immune: false,
            hull_hp: 2000.0,
            hull_damage: 0.0,
            capacitor: 200.0,
            capacitor_capacity: 250.0,
            fuel: Some(400.0),
            danger: None,
            stranded: false,
            nearby_players: Vec::new(),
            all_players: Vec::new(),
            raid: None,
            aggressors: Vec::new(),
        };
        let plan = BackupPlan {
            primitive: BackupPrimitive::Hold,
            use_thermal_salve: false,
            use_psyche_inoc: false,
            recharge_to_mj: None,
            outcome: RolloutOutcome {
                survived_to_safe: false,
                survival_time_s: 0.0,
                new_shell_injuries: 0.0,
                hull_lost_frac: 0.0,
                in_kill_zone: false,
                from_atlas_fallback: false,
                is_hold: true,
                salves_used: 0,
                time_to_safe_s: 0.0,
                peak_heat_grace: 0.9,
                peak_internal_k: 550.0,
                end_cap_mj: 200.0,
                certified: false,
            },
        };
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let exec = execute_guard_escape(&mut client, &snap, &ws, Some(&plan), &opts)
            .await
            .unwrap();
        assert!(exec.power_restored);
        assert!(exec.cast_escaped);
        assert!(exec.action.contains("CastToColdSpace"));
        let cmds: Vec<&str> = client.history().iter().map(|c| c.command.as_str()).collect();
        let pos_power = cmds.iter().position(|&c| c == "set_ship_power").unwrap();
        let pos_dock = cmds.iter().position(|&c| c == "cancel_docking").unwrap();
        let pos_abort = cmds.iter().position(|&c| c == "cast_abort").unwrap();
        let pos_commit = cmds.iter().position(|&c| c == "cast_commit").unwrap();
        assert!(pos_power < pos_dock && pos_dock < pos_commit, "cmds: {cmds:?}");
        assert!(pos_abort < pos_dock, "cmds: {cmds:?}");
    }

    #[test]
    fn cold_space_candidates_varied_differ_across_seeds_and_avoid_recent_points() {
        let ws = WorldState {
            pos: [-8_000_000_000_000.0, 15_000.0, -4_000_000_000_000.0],
            sun_pos: [0.0, 0.0, 0.0],
            suns: vec![[0.0, 0.0, 0.0]],
            ..WorldState::default()
        };
        let mut chosen: Vec<Vec3> = Vec::new();
        for seed in [101u64, 202, 303, 404, 505, 606] {
            let cands = cold_space_cast_candidates_varied_ringed(&ws, &chosen, seed);
            assert!(cands.len() >= 8);
            let (_, first) = cands[0];
            // Distance varies within the 300 Gm ring band (0.72..=1.18 * 300 Gm).
            let dist = norm(sub(first, ws.pos));
            assert!(
                (215_000_000_000.0..=355_000_000_000.0).contains(&dist),
                "unexpected ring distance {dist}"
            );
            // Must stay clear of every previously chosen point by at least 20 Gm.
            for prev in &chosen {
                assert!(
                    norm(sub(first, *prev)) >= MIN_COLD_ESCAPE_REPEAT_M,
                    "repeated escape point too close: {} m",
                    norm(sub(first, *prev))
                );
            }
            // Must stay in the outward anti-sun hemisphere.
            let outward = normalize(sub(ws.pos, ws.sun_pos)).unwrap();
            let dir = normalize(sub(first, ws.pos)).unwrap();
            assert!(dot(dir, outward) > 0.25, "bearing not outward: {}", dot(dir, outward));
            chosen.push(first);
        }
        // Distances and bearings should genuinely vary, not lock onto one fixed radius.
        let dists: Vec<f64> = chosen.iter().map(|&p| norm(sub(p, ws.pos))).collect();
        let min_d = dists.iter().copied().fold(f64::INFINITY, f64::min);
        let max_d = dists.iter().copied().fold(0.0_f64, f64::max);
        assert!(max_d - min_d > 10_000_000_000.0, "distances did not vary: {dists:?}");
    }

    #[tokio::test]
    async fn consecutive_cast_to_cold_space_calls_pick_distinct_destinations() {
        let mut client = MockClient::new();
        client.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "landing_spread": 5000.0, "fuel_short": false}),
        );
        client.set_default("cast_plot", json!({"ok": true}));
        for _ in 0..3 {
            client.push_reply(
                "get_cast_status",
                json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.0001}}),
            );
            client.push_reply(
                "get_cast_status",
                json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
            );
        }
        client.set_default("cast_commit", json!({"ok": true}));

        let ws = WorldState {
            pos: [-8_000_000_000_000.0, 15_000.0, -4_000_000_000_000.0],
            sun_pos: [0.0, 0.0, 0.0],
            ..WorldState::default()
        };
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let p1 = cast_to_cold_space(&mut client, &ws, &opts).await.unwrap();
        let p2 = cast_to_cold_space(&mut client, &ws, &opts).await.unwrap();
        let p3 = cast_to_cold_space(&mut client, &ws, &opts).await.unwrap();
        assert!(norm(sub(p1, p2)) >= MIN_COLD_ESCAPE_REPEAT_M);
        assert!(norm(sub(p2, p3)) >= MIN_COLD_ESCAPE_REPEAT_M);
        assert!(norm(sub(p1, p3)) >= MIN_COLD_ESCAPE_REPEAT_M);
    }

    #[tokio::test]
    async fn an_escape_cast_that_would_break_gives_way_to_the_next_candidate() {
        let mut client = MockClient::new();
        client.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "landing_spread": 5000.0, "fuel_short": false}),
        );
        for command in ["cast_plot", "cast_abort", "cast_commit"] {
            client.set_default(command, json!({"ok": true}));
        }
        for (arrival, break_chance) in [(0.0, 1.0), (1.0, 0.0)] {
            let quote = json!({"castable": true, "arrival": arrival, "break_chance": break_chance});
            client.push_reply(
                "get_cast_status",
                json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.0001, "quote": quote}}),
            );
        }
        client.push_reply(
            "get_cast_status",
            json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
        );
        let ws = WorldState {
            pos: [-8_000_000_000_000.0, 15_000.0, -4_000_000_000_000.0],
            ..WorldState::default()
        };
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let landed = cast_to_cold_space(&mut client, &ws, &opts).await.unwrap();
        let named = |name: &str| {
            client.history().iter().filter(|c| c.command == name).collect::<Vec<_>>()
        };
        let plots = named("cast_plot");
        assert_eq!((plots.len(), named("cast_commit").len()), (2, 1));
        assert_ne!(plots[0].arguments["x"], landed[0]);
        assert_eq!(plots[1].arguments["x"], landed[0]);
    }

    #[test]
    fn vary_away_escape_point_varies_safely_away_from_threat_and_recent_points() {
        let from = [0.0, 0.0, 0.0];
        let attacker = [-5_000.0, 0.0, 0.0];
        let base_escape = [150_000.0, 0.0, 0.0];
        let mut ws = WorldState {
            pos: from,
            ..WorldState::default()
        };
        ws.threats.under_active_fire = true;
        ws.threats.attacker_pos = Some(attacker);

        let mut recent: Vec<Vec3> = Vec::new();
        let orig_dir = normalize(sub(base_escape, from)).unwrap();
        for seed in [11u64, 22, 33, 44, 55] {
            let varied = vary_away_escape_point(base_escape, from, &ws, &recent, seed);
            let dir = normalize(sub(varied, from)).unwrap();
            assert!(
                dot(dir, orig_dir) >= 0.80,
                "varied away escape deflected too far: dot={}",
                dot(dir, orig_dir)
            );
            assert!(
                norm(sub(varied, attacker)) >= PLAYER_HUNTER_CLEAR_M,
                "varied away escape too close to threat"
            );
            assert!(ensure_leap_reachable(varied, from, &ws).is_ok());
            for prev in &recent {
                assert!(
                    norm(sub(varied, *prev)) >= MIN_AWAY_ESCAPE_REPEAT_M,
                    "varied away escape repeated within 25 km: {} m",
                    norm(sub(varied, *prev))
                );
            }
            recent.push(varied);
        }
    }
}
