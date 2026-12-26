//! Pure-Rust Predictive Safety Filter (PSF) for the unified `ghostd` controller.
//!
//! Replaces scattered threshold rules across `ghost-watch` and `skills.rs` with one calibrated
//! 1D forward rollout over a compact 3-primitive backup library (`Hold`, `Shade(k)`,
//! `Away(threat) -> Shade(k)`) plus `SalveWrap` and `Undock` modifiers, ranked purely
//! lexicographically (zero untuned objective weights).
//!
//! Parameters are calibrated directly against live flight telemetry logs
//! (2026-12-17 and 2026-12-18):
//! - Heat grace fill (0 -> 1): ~85-90 s across excess temperature (conservative 85.0 s).
//! - Heat grace drain (1 -> 0): ~50.6 s median (conservative 50.0 s).
//! - Thermal Salve immunity: 26.7 s median live duration (conservative 25.0 s usable).
//! - Shell injury rate while `triggered == true`: scales with excess temperature above
//!   `overheat_at_k` (median 10.0 s/pt near 500 K, 6.16 s/pt at 650-700 K, 5.43 s/pt at 700+ K).
//! - Thermal time constants: heating median 46.0 s, cooling median 55.0 s (conservative 60.0 s).

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

/// Default radius around a destination within which static cover must exist (m).
pub const DEFAULT_COVER_RADIUS_M: f64 = 20_000.0;

/// Default exclusion radius around a recorded player-kill zone (m).
pub const PLAYER_KILL_ZONE_RADIUS_M: f64 = 25_000.0;
use crate::cast::{ESCAPE_LEAP_MIN_CAP_MJ, close_armed_attacker_needs_leap_first};
use crate::leap::{
    DEFAULT_CAP_RECHARGE_MW, DEFAULT_ESCAPE_LEAP_DISTANCE_M, LeapShipParams,
    escape_leap_cap_reserve_mj, simulate_leap_leg,
};
use crate::shapes::{Vec3, add, dot, norm, normalize, scale, sub};
use crate::thermal::{MAX_SAFE_LEAP_INTERNAL_K, SHADOW_TEMP_K, SHIP_CRITICAL_TEMP_K};

/// Angular speed constant per unit of torque over turn radius (rad/s per N*m/m).
pub const MAX_ANGULAR_SPEED_PER_TORQUE_OVER_RADIUS: f64 = 1.3e-5;

/// Computes maximum angular turn speed (rad/s) from total torque and ship turn radius.
pub fn max_angular_speed(torque: f64, turn_radius_m: f64) -> f64 {
    if turn_radius_m <= 0.0 {
        return 0.0;
    }
    torque.max(0.0) * (MAX_ANGULAR_SPEED_PER_TORQUE_OVER_RADIUS / turn_radius_m)
}

#[inline]
fn dist(a: Vec3, b: Vec3) -> f64 {
    norm(sub(a, b))
}

/// Conservative fallback player proximity mask when 3D player positions have not been resolved
/// via `get_direction` (m). When `WorldState::nearby_players` is populated, `check_beam_corridor`
/// replaces this blunt sphere with exact beam-segment and swept-wedge geometry.
pub const BEAM_FIRE_PLAYER_MASK_M: f64 = 5_000.0;

/// Exact beam overshoot past aim point past the aim point (m).
pub const BEAM_PAST_POINT_M: f64 = 50.0;

/// Conservative reaction + `STOP_SETTLE_SECONDS` window for a moving player entering the beam (s).
pub const BEAM_STOP_REACTION_S: f64 = 3.0;

/// Extra static lateral safety clearance ceiling beyond `player.radius_m + speed * BEAM_STOP_REACTION_S` (m).
pub const BEAM_STATIC_CLEARANCE_M: f64 = 250.0;

/// Minimum static lateral safety clearance at short mining range (m).
/// 120 m allows a side-on 300-400 m cut past a parked player 209 m from a rock (52 + 120 = 172 m < 209 m)
/// while still blocking an in-line shot aimed directly through the rock toward them (209 - 50 = 159 m < 172 m).
pub const BEAM_STATIC_CLEARANCE_MIN_M: f64 = 120.0;

/// Distance-proportional angular safety factor (`0.35 * beam_len`, clamped to `[120, 250]` m) so
/// short ~300 m side-on cuts require 120 m static margin while >= 715 m cuts keep the full 250 m.
pub const BEAM_STATIC_CLEARANCE_FRAC: f64 = 0.35;

/// Minimum distance from target to prefer Leap over sublight in backup execution (m). The shortest push of a Leap at
/// 7 km/s carries a ship 2.2 km.
pub const BACKUP_LEAP_MIN_DISTANCE_M: f64 = 2_500.0;

/// Default maximum `get_direction` lookups per tick during normal operation vs arrival emergency.
pub const NORMAL_DIRECTION_LOOKUPS_PER_TICK: usize = 2;
pub const EMERGENCY_DIRECTION_LOOKUPS_PER_TICK: usize = 6;

/// Minimum standoff from an active/moving or recent player contact for an escape destination (m).
/// Observed flight died after escaping 29-40 km between the same Bone and its 40 km deep shadow while
/// A fast pursuer chased at 4+ km/s; 60 km clears visual/overview re-acquisition across the chase.
pub const PLAYER_HUNTER_CLEAR_M: f64 = 60_000.0;
/// Age window (seconds) for `WorldState::recent_contacts` and `recent_escape_occluders` (15 min).
pub const RECENT_ESCAPE_MEMORY_S: f64 = 900.0;
/// Cold open-space standoff distances for off-axis hunter getaways (m).
pub const COLD_SPACE_ESCAPE_DISTANCE_M: f64 = 150_000.0;
pub const COLD_SPACE_ESCAPE_FAR_M: f64 = 250_000.0;
/// Minimum standoff from every Rift / Crude Rift deposit and centre when escaping Strain (m).
pub const RIFT_STRAIN_CLEAR_M: f64 = 100_000.0;
/// External temperature (K) above which the ship faces rapid cast lockout (> 800 K internal).
pub const EXTREME_HEAT_EXTERNAL_K: f64 = 800.0;
/// Internal temperature (K) at which extreme external heat (> 800 K) opens Contact 1 (`Heat`)
/// immediately without waiting for `heat_grace` so the ship casts away before the 800 K cast limit.
pub const EXTREME_HEAT_CAST_INTERNAL_K: f64 = 500.0;

/// NPC raider proximity radius for Contact 3 (`Company`) (m).
pub const RAIDER_COMPANY_RANGE_M: f64 = 40_000.0;
/// Hard proximity floor (m) for strong (non-Frail) NPC raiders that `hull_floor` may NEVER relax
/// (2026-12-20 12:12-12:24 UTC shale455: hull_floor 1800 let a Luthier, a Shambler, and two Cairds
/// close to 0-5 km, dropping hull from 2,100 to 282 HP). `hull_floor` may only relax 15-40 km.
pub const STRONG_RAIDER_HARD_RANGE_M: f64 = 15_000.0;
/// Reduced proximity radius (m) for weak, non-calling, non-transforming raiders (Frail Mycena,
/// ~1.6 DPS) while ship hull HP is above `WEAK_RAIDER_HULL_FLOOR`.
pub const WEAK_RAIDER_COMPANY_RANGE_M: f64 = 15_000.0;
/// Hull HP above which weak non-calling raiders use `WEAK_RAIDER_COMPANY_RANGE_M` (15 km).
pub const WEAK_RAIDER_HULL_FLOOR: f64 = 1_900.0;
/// Player proximity radius for `RiskEnvelope::parked_ok` checks (m).
pub const PLAYER_COMPANY_RANGE_M: f64 = 25_000.0;
/// Speed above which a nearby player counts as moving for Contact 3 (`Company`) (m/s).
pub const PLAYER_MOVING_SPEED_MPS: f64 = 5.0;

/// Returns true for weak, non-calling, non-transforming NPC raiders that do not warrant breaking
/// off a mission at 40 km while hull is above `WEAK_RAIDER_HULL_FLOOR`. Dowsers and Scriveners
/// (reinforcement callers), standard Mycenas (transforming), gunship raiders, and unnamed raiders
/// always return false (fail closed).
pub fn is_weak_raider(name: &str) -> bool {
    name.trim().eq_ignore_ascii_case("Frail Mycena")
}

/// Effective Contact 3 (`Company`) proximity threshold (m) for one NPC raider given current hull HP
/// and whether the step's `hull_floor` relaxes the 15 to 40 km band.
pub fn raider_company_range_m(name: &str, hull_hp: f64) -> f64 {
    raider_company_range_with_floor_m(name, hull_hp, false)
}

/// Effective Contact 3 (`Company`) proximity threshold (m) for one NPC raider:
/// - `hull_floor` (when `above_hull_floor == true`) may ONLY relax the 15 to 40 km band; every
///   strong raider within 15 km (`STRONG_RAIDER_HARD_RANGE_M`) ALWAYS triggers Company.
/// - Weak non-calling raiders (`Frail Mycena`) already use 15 km when `hull_hp > 1,900`.
pub fn raider_company_range_with_floor_m(name: &str, hull_hp: f64, above_hull_floor: bool) -> f64 {
    if above_hull_floor {
        STRONG_RAIDER_HARD_RANGE_M
    } else if hull_hp > WEAK_RAIDER_HULL_FLOOR && is_weak_raider(name) {
        WEAK_RAIDER_COMPANY_RANGE_M
    } else {
        RAIDER_COMPANY_RANGE_M
    }
}

/// Returns the closest NPC raider violating its effective Contact 3 (`Company`) threshold:
/// `(distance_m, effective_range_m, pos, name)`. Falls back to `threats.nearest_raider_m`
/// when `nearby_raiders` is empty (fail closed).
pub fn triggering_company_raider(world: &WorldState) -> Option<(f64, f64, Option<Vec3>, &str)> {
    triggering_company_raider_with_floor(world, false)
}

/// Like `triggering_company_raider`, honoring `above_hull_floor` for the 15 to 40 km band only.
pub fn triggering_company_raider_with_floor(
    world: &WorldState,
    above_hull_floor: bool,
) -> Option<(f64, f64, Option<Vec3>, &str)> {
    triggering_company_raider_filtered(world, above_hull_floor, false)
}

/// Like `triggering_company_raider_with_floor`, optionally ignoring weak passive Frail raiders
/// (used by `kite_drill` with `allow_frail_company` while hull > 1,900 so hunting/looting Frail
/// Mycenas within 15 km does not drop the drill, while any non-Frail raider still triggers).
pub fn triggering_company_raider_filtered(
    world: &WorldState,
    above_hull_floor: bool,
    ignore_weak: bool,
) -> Option<(f64, f64, Option<Vec3>, &str)> {
    let nearest = world.threats.nearest_raider_m?;
    if !world.nearby_raiders.is_empty() {
        return world
            .nearby_raiders
            .iter()
            .filter(|r| !(ignore_weak && is_weak_raider(&r.name)))
            .filter_map(|r| {
                let limit = raider_company_range_with_floor_m(&r.name, world.hull_hp, above_hull_floor);
                (r.distance_m <= limit).then_some((r.distance_m, limit, r.pos, r.name.as_str()))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
    }
    if ignore_weak {
        return None;
    }
    let limit = if above_hull_floor {
        STRONG_RAIDER_HARD_RANGE_M
    } else {
        RAIDER_COMPANY_RANGE_M
    };
    (nearest <= limit).then_some((nearest, limit, None, "NPC raider"))
}

/// Empirical calibration constants fitted from live flight telemetry logs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SafetyCalibration {
    /// Conservative heat grace fill time from 0.0 to 1.0 above `overheat_at_k` (s).
    pub grace_fill_s: f64,
    /// Conservative heat grace drain time from 1.0 to 0.0 below `overheat_at_k` (s).
    pub grace_drain_s: f64,
    /// Conservative usable immunity window per Thermal Salve or Psyche Inoculation (s).
    pub salve_immune_s: f64,
    /// Shell injury interval at `internal_k == overheat_at_k` (s/pt).
    pub base_injury_s_per_pt: f64,
    /// Excess temperature scale (K) that doubles shell injury rate above `overheat_at_k`.
    pub injury_excess_scale_k: f64,
    /// Floor on shell injury interval at extreme internal temperatures (s/pt).
    pub min_injury_s_per_pt: f64,
    /// Safety margin below `heat_grace == 1.0` for zero-injury certification.
    pub grace_margin: f64,
    /// Hard internal temperature ceiling below `SHIP_CRITICAL_TEMP_K` (1,500 K).
    pub critical_temp_ceiling_k: f64,
    /// Default heating thermal time constant if ship stats omit it (s).
    pub tau_heat_default_s: f64,
    /// Conservative cooling thermal time constant if ship stats omit it (s).
    pub tau_cool_default_s: f64,
    /// Steady internal temperature offset above `external_k` while Leap is active (K).
    pub leap_heat_offset_k: f64,
    /// Steady internal temperature offset above `external_k` under sublight thrust (K).
    pub sublight_heat_offset_k: f64,
    /// Steady internal temperature offset above `external_k` at rest (K).
    pub idle_heat_offset_k: f64,
    /// Minimum occluder radius margin over ship radius to reject small debris/tanks (m).
    pub min_occluder_clearance_m: f64,
    /// Analytic anti-sun standoff margin beyond `occluder.radius_m + ship_radius_m` (m).
    pub anti_sun_standoff_m: f64,
    /// Tick + RPC jitter horizon for preemptible steps (s).
    pub commit_jitter_s: f64,
    /// Speed threshold for considering the ship "at rest" in `S_safe` (m/s).
    pub rest_speed_mps: f64,
    /// Default fallback DPS when active fire is observed before 2 combat hits establish rate.
    pub fallback_observed_dps: f64,
    /// Default emergency escape Leap distance when fleeing fire, Strain, or Corruption (m).
    pub away_escape_distance_m: f64,
    /// Time required to undock and clear dock collision before Leap/sublight (s).
    pub undock_clear_s: f64,
    /// Maximum number of top live occluders evaluated in `Shade(k)`.
    pub max_shade_candidates: usize,
    /// Rollout integration step size (s).
    pub dt_s: f64,
}

impl Default for SafetyCalibration {
    fn default() -> Self {
        Self {
            grace_fill_s: 85.0,
            grace_drain_s: 50.0,
            salve_immune_s: 25.0,
            base_injury_s_per_pt: 10.0,
            injury_excess_scale_k: 180.0,
            min_injury_s_per_pt: 3.5,
            grace_margin: 0.10,
            critical_temp_ceiling_k: SHIP_CRITICAL_TEMP_K - 100.0, // 1,400 K
            tau_heat_default_s: 45.0,
            tau_cool_default_s: 60.0,
            leap_heat_offset_k: 50.0,
            sublight_heat_offset_k: 20.0,
            idle_heat_offset_k: 7.0,
            min_occluder_clearance_m: 5.0,
            anti_sun_standoff_m: 60.0,
            commit_jitter_s: 4.0,
            rest_speed_mps: 5.0,
            fallback_observed_dps: 160.0,
            away_escape_distance_m: DEFAULT_ESCAPE_LEAP_DISTANCE_M,
            undock_clear_s: 8.0,
            max_shade_candidates: 6,
            dt_s: 1.0,
        }
    }
}

impl SafetyCalibration {
    /// Calibrated shell injury accumulation rate (points/s) at `internal_k` above `overheat_at_k`.
    pub fn injury_rate_pts_per_s(&self, internal_k: f64, overheat_at_k: f64) -> f64 {
        let excess = (internal_k - overheat_at_k).max(0.0);
        let s_per_pt = (self.base_injury_s_per_pt / (1.0 + excess / self.injury_excess_scale_k))
            .clamp(self.min_injury_s_per_pt, self.base_injury_s_per_pt);
        1.0 / s_per_pt
    }
}

/// A live static occluder discovered from current sensors (`get_collision_shapes` or
/// `list_nearby` / `list_overview` + cached `get_direction`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveOccluder {
    pub ball_id: String,
    pub name: String,
    pub pos: Vec3,
    pub radius_m: f64,
    /// True for wrecks, containers, or the asteroid currently being cut by `harvest`.
    /// Permanent non-harvested asteroids and structures have `despawnable == false`.
    pub despawnable: bool,
    /// True for what gives a ship no shade: `Dungeon Decor`, and what is too thin.
    pub is_decor: bool,
    /// Exact hull-derived shade point when within 5 km; otherwise analytic anti-sun point is used.
    pub exact_shade_point: Option<Vec3>,
}

/// True when spherical occluder `(occluder_pos, occluder_radius_m)` casts shadow over `point`
/// against a star at `sun`, keeping `margin_m` of radial clearance inside the umbra cone.
pub fn sphere_occludes_star(
    occluder_pos: Vec3,
    occluder_radius_m: f64,
    point: Vec3,
    sun: Vec3,
    margin_m: f64,
) -> bool {
    let Some(to_sun) = normalize(sub(sun, point)) else {
        return false;
    };
    let to_occ = sub(occluder_pos, point);
    let proj = dot(to_occ, to_sun);
    if proj <= 0.0 {
        return false;
    }
    let star_dist = norm(sub(sun, point));
    if proj >= star_dist {
        return false;
    }
    let perp = sub(to_occ, scale(to_sun, proj));
    let eff_r = (occluder_radius_m - margin_m.max(0.0)).max(0.0);
    norm(perp) <= eff_r
}

impl LiveOccluder {
    /// Returns the target shade point behind this occluder relative to `sun_pos`.
    pub fn shade_point(&self, sun_pos: Vec3, ship_radius_m: f64, standoff_m: f64) -> Vec3 {
        if let Some(pt) = self.exact_shade_point {
            return pt;
        }
        let dir = normalize(sub(self.pos, sun_pos)).unwrap_or([1.0, 0.0, 0.0]);
        add(self.pos, scale(dir, self.radius_m + ship_radius_m + standoff_m))
    }

    /// Returns a shade point behind this occluder that is occluded from EVERY star in `suns`
    /// (for binary/multi-star systems such as BinarySystem). Returns `None` if no point at
    /// `radius_m + ship_radius_m + standoff_m` blocks all stars simultaneously.
    pub fn shade_point_for_suns(
        &self,
        suns: &[Vec3],
        ship_radius_m: f64,
        standoff_m: f64,
    ) -> Option<Vec3> {
        if suns.is_empty() {
            return Some(self.shade_point([0.0; 3], ship_radius_m, standoff_m));
        }
        if suns.len() == 1 {
            return Some(self.shade_point(suns[0], ship_radius_m, standoff_m));
        }
        let margin = ship_radius_m * 0.5;
        let all_dark = |pt: Vec3| {
            suns.iter()
                .all(|&sun| sphere_occludes_star(self.pos, self.radius_m, pt, sun, margin))
        };
        if let Some(pt) = self.exact_shade_point
            && all_dark(pt)
        {
            return Some(pt);
        }
        let mut sum_away = [0.0; 3];
        for &sun in suns {
            if let Some(u) = normalize(sub(self.pos, sun)) {
                sum_away = add(sum_away, u);
            }
        }
        let nearest_sun = suns
            .iter()
            .copied()
            .min_by(|a, b| dist(self.pos, *a).total_cmp(&dist(self.pos, *b)))
            .unwrap_or(suns[0]);
        let r = self.radius_m + ship_radius_m + standoff_m;
        // Prefer the anti-sun bisector (maximizes angular margin to every star), then nearest star.
        for dir in [normalize(sum_away), normalize(sub(self.pos, nearest_sun))]
            .into_iter()
            .flatten()
        {
            let pt = add(self.pos, scale(dir, r));
            if all_dark(pt) {
                return Some(pt);
            }
        }
        None
    }
}

/// Resolved 3D geometry of a nearby piloted non-self player ship (from `list_ships` + `get_direction`),
/// used for deterministic beam-corridor and swept-wedge collision checks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NearbyPlayer {
    pub ball_id: String,
    pub name: String,
    pub pos: Vec3,
    pub radius_m: f64,
    pub speed_mps: f64,
}

/// Nearby NPC raider reported by `list_ships` (with distance and aggression flags).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NearbyRaider {
    pub ball_id: String,
    pub name: String,
    pub distance_m: f64,
    #[serde(default)]
    pub attacking_me: bool,
    #[serde(default)]
    pub targeting_me: bool,
    /// World position resolved from `get_direction`, when available.
    #[serde(default)]
    pub pos: Option<Vec3>,
}

/// Result of a deterministic geometric Cutting Laser / beam corridor check against nearby players.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeamCorridorVerdict {
    pub clear: bool,
    pub blocking_player: Option<String>,
    pub clearance_m: f64,
    pub required_clearance_m: f64,
    pub reason: String,
}

/// Minimum Euclidean distance from point `p` to finite segment `[a, b]`.
pub fn point_to_segment_distance(p: Vec3, a: Vec3, b: Vec3) -> f64 {
    let ab = sub(b, a);
    let len_sq = dot(ab, ab);
    if len_sq <= 1e-12 {
        return dist(p, a);
    }
    let t = (dot(sub(p, a), ab) / len_sq).clamp(0.0, 1.0);
    dist(p, add(a, scale(ab, t)))
}

/// Exact 3D minimum Euclidean distance from point `p` to triangle `(a, b, c)` (Ericson Voronoi regions),
/// used to test the swept wedge `(ship_pos, prev_aim, new_aim)` when slewing a live beam.
pub fn point_to_triangle_distance(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f64 {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return dist(p, a);
    }

    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return dist(p, b);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return dist(p, add(a, scale(ab, v)));
    }

    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return dist(p, c);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return dist(p, add(a, scale(ac, w)));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return dist(p, add(b, scale(sub(c, b), w)));
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let closest = add(a, add(scale(ab, v), scale(ac, w)));
    dist(p, closest)
}

/// Deterministic geometric check for whether firing (or slewing) a beam from `ship_pos` to `aim_pos`
/// (with `BEAM_PAST_POINT_M = 50 m` overshoot matching beam geometry) can clip any player ship in
/// `players`.
///
/// - When `prev_aim_pos` is `None` (static fire): tests distance to finite segment `[ship_pos, aim_ext]`.
/// - When `prev_aim_pos` is `Some(prev)` (slewing a live beam): tests distance to the swept triangle
///   `(ship_pos, prev_ext, aim_ext)`.
/// - Required clearance per player:
///   `max(radius_m, 25) + max(speed_mps, 0) * 3 s + clamp(0.35 * beam_len, 120, 250) m`,
///   where `beam_len` is `dist(ship_pos, aim_pos)` (or `max` with `dist(ship_pos, prev_aim)` when
///   slewing). At 300 m range the static term is 120 m; from ~715 m upward (including 2.7 km
///   shots) it stays at the full 250 m ceiling.
pub fn check_beam_corridor(
    ship_pos: Vec3,
    aim_pos: Vec3,
    prev_aim_pos: Option<Vec3>,
    players: &[NearbyPlayer],
) -> BeamCorridorVerdict {
    let extend = |target: Vec3| -> Vec3 {
        let dir = normalize(sub(target, ship_pos)).unwrap_or([1.0, 0.0, 0.0]);
        add(target, scale(dir, BEAM_PAST_POINT_M))
    };
    let aim_ext = extend(aim_pos);
    let prev_ext = prev_aim_pos.map(extend);
    let beam_len = match prev_aim_pos {
        Some(prev) => dist(ship_pos, aim_pos).max(dist(ship_pos, prev)),
        None => dist(ship_pos, aim_pos),
    };
    let static_margin_m = (beam_len * BEAM_STATIC_CLEARANCE_FRAC)
        .clamp(BEAM_STATIC_CLEARANCE_MIN_M, BEAM_STATIC_CLEARANCE_M);

    let mut worst_margin = f64::INFINITY;
    let mut best_clear_dist = f64::INFINITY;
    let mut best_req = 0.0;
    let mut blocker: Option<(&NearbyPlayer, f64, f64)> = None;

    for pl in players {
        let clearance = match prev_ext {
            Some(pe) => point_to_triangle_distance(pl.pos, ship_pos, pe, aim_ext),
            None => point_to_segment_distance(pl.pos, ship_pos, aim_ext),
        };
        let req = pl.radius_m.max(25.0)
            + pl.speed_mps.max(0.0) * BEAM_STOP_REACTION_S
            + static_margin_m;
        let margin = clearance - req;
        if margin < worst_margin {
            worst_margin = margin;
            best_clear_dist = clearance;
            best_req = req;
            if margin < 0.0 {
                blocker = Some((pl, clearance, req));
            }
        }
    }

    if let Some((pl, clr, req)) = blocker {
        let mode = if prev_ext.is_some() {
            "swept beam wedge"
        } else {
            "beam corridor"
        };
        BeamCorridorVerdict {
            clear: false,
            blocking_player: Some(pl.name.clone()),
            clearance_m: clr,
            required_clearance_m: req,
            reason: format!(
                "{mode} blocked by player {} ({:.0} m clearance < {:.0} m required at {:.0} m/s)",
                pl.name, clr, req, pl.speed_mps
            ),
        }
    } else {
        BeamCorridorVerdict {
            clear: true,
            blocking_player: None,
            clearance_m: best_clear_dist,
            required_clearance_m: best_req,
            reason: "beam corridor clear of nearby players".to_owned(),
        }
    }
}

/// Deterministic reactive threat snapshot from Pipe 1 events, Pipe 2 polls, and `detect_player_threats`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ThreatSnapshot {
    /// True ONLY on real combat indicators (`attacked_by`, `locked_by`, `hull_low`, incoming
    /// combat `game_message`, or active `feralization`). A passive feral nearby is NOT fire.
    pub under_active_fire: bool,
    /// Rolling DPS measured from incoming combat hits; 0.0 when unmeasured (uses fallback if fired on).
    pub observed_dps: f64,
    /// Position of the primary active attacker, if known.
    pub attacker_pos: Option<Vec3>,
    /// Position of the nearest Strain (Rift) or Corruption source when grace > 0.
    pub hazard_source_pos: Option<Vec3>,
    /// True when `detect_player_threats` reports a known hostile requiring evasion.
    pub known_hostile_evade: bool,
    /// Position of the nearest known hostile requiring evasion.
    pub known_hostile_pos: Option<Vec3>,
    /// True when players who may still be out of reach could kill the ship while it sat still for a cast,
    /// and a Leap gets it away, or when raiders are less likely to kill it if it Leaps away before it casts.
    #[serde(default)]
    pub leap_first: bool,
    /// Distance to the nearest non-self piloted player ship (m), for the 5 km beam-fire mask.
    pub nearest_player_m: Option<f64>,
    /// True if any ship in `list_ships` reports `attacking_me == true`.
    #[serde(default)]
    pub attacking_me: bool,
    /// True if any ship in `list_ships` reports `targeting_me == true`.
    #[serde(default)]
    pub targeting_me: bool,
    /// True if `hull_damage` rose since the previous poll (catches hits even on lagged events).
    #[serde(default)]
    pub hull_damage_rose: bool,
    /// True ONLY when active fire / hits come strictly from NPC ships (never a player).
    /// Fail-closed (`false` by default): `RiskEnvelope::hull_floor` closes Contact 2 only when
    /// this is `true`.
    #[serde(default)]
    pub npc_fire_only: bool,
    /// Distance to the nearest NPC raider in `list_ships` (m).
    #[serde(default)]
    pub nearest_raider_m: Option<f64>,
}

/// Compact world state consumed on every PSF evaluation tick.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldState {
    /// Epoch timestamp (ms) when this telemetry snapshot was captured (`0` = synthetic/unset).
    #[serde(default)]
    pub observed_ms: u64,
    pub pos: Vec3,
    pub vel: Vec3,
    /// Unit nose direction from `get_flight_input.forward`, if known.
    #[serde(default)]
    pub forward: Option<Vec3>,
    pub speed_mps: f64,
    pub docked: bool,
    /// True when the ship's Power switch is on (from `list_abilities`; defaults true).
    #[serde(default = "ship_powered_default")]
    pub ship_powered: bool,
    /// True when `get_dock_status.docking_mode == true` (blocks Leap until `cancel_docking`).
    #[serde(default)]
    pub docking_mode: bool,
    /// True when `get_cast_status.plotted == true` (silently blocks Leap until `cast_abort`).
    #[serde(default)]
    pub cast_plotted: bool,
    pub leaping: bool,
    pub ship_radius_m: f64,
    /// By how much the ship [turns](estimate_align_seconds) slower: the reach of its root Section (m).
    #[serde(default = "root_04")]
    pub turn_radius_m: f64,
    pub hull_hp: f64,
    pub hull_max: f64,
    pub cap_mj: f64,
    pub cap_max_mj: f64,
    /// Elastic capacitor recharge rate in shade when Leap is off (MW = MJ/s).
    pub cap_recharge_mw: f64,
    pub fuel_kg: f64,
    pub ship_params: LeapShipParams,
    /// Thermal state.
    pub internal_k: f64,
    pub external_k: f64,
    /// Ambient sunlit external temperature in the current region (K).
    pub sunlit_external_k: f64,
    pub overheat_at_k: f64,
    pub tau_heat_s: f64,
    pub tau_cool_s: f64,
    /// Low-passed thermal residual absorbing beam heat or thermal weapon hits (K).
    pub thermal_residual_k: f64,
    /// Shell effects and trauma.
    pub heat_grace: f64,
    pub heat_triggered: bool,
    pub heat_immune: bool,
    pub salve_immune_s: f64,
    pub strain_grace: f64,
    #[serde(default)]
    pub strain_armed: bool,
    pub strain_triggered: bool,
    pub corruption_grace: f64,
    #[serde(default)]
    pub corruption_armed: bool,
    pub corruption_triggered: bool,
    #[serde(default)]
    pub corruption_immune: bool,
    pub shell_points: f64,
    pub shell_points_cap: f64,
    pub thermal_salves: u32,
    pub psyche_inoculations: u32,
    /// Environment and memory.
    pub sun_pos: Vec3,
    /// All stars in the current solar system (from `list_landmarks {"kind": "sun"}`).
    /// When empty, `effective_suns()` falls back to `[self.sun_pos]`.
    #[serde(default)]
    pub suns: Vec<Vec3>,
    /// How many places in the current system were to give the ship shade and did not. Counts against
    /// trusting further unverified rock shadows there.
    #[serde(default)]
    pub failed_shades_in_system: u32,
    pub occluders: Vec<LiveOccluder>,
    /// Resolved 3D positions/radii/speeds of nearby piloted player ships (<= 25 km).
    pub nearby_players: Vec<NearbyPlayer>,
    /// Nearby NPC raiders reported by `list_ships` with distance and aggression flags.
    #[serde(default)]
    pub nearby_raiders: Vec<NearbyRaider>,
    pub threats: ThreatSnapshot,
    pub active_harvest_ball_id: Option<String>,
    /// Atlas 25 km player-kill zone centers in the current system.
    pub kill_zones: Vec<Vec3>,
    /// Static area-denial hazards `(center, radius_m)` in the current system (e.g. Watchers at 250 km).
    #[serde(default)]
    pub hazard_zones: Vec<(Vec3, f64)>,
    /// Live positions of nearby `Rift` / `Crude Rift` objects (deposits/faults and rift centres).
    /// Separate from `hazard_zones` so `strain_ok` steps can still mine/cast at a Rift while any
    /// Strain escape guarantees >= 100 km clearance from every Rift object.
    #[serde(default)]
    pub rift_hazards: Vec<Vec3>,
    /// Atlas coordinates recorded as sunlit and empty (no cover within 20 km).
    #[serde(default)]
    pub sunlit_empty_zones: Vec<Vec3>,
    /// Atlas remembered shade points, used ONLY when 0 live occluders exist within 1,000 km.
    pub atlas_shades: Vec<Vec3>,
    /// Points where the ship was to find shade in this system and did not: it stood there in sunlight, or
    /// found no way there.
    #[serde(default)]
    pub no_shade: Vec<Vec3>,
    /// Positions where players were met lately `(pos, age_s)` within the last 15 minutes.
    /// When a player is the danger, backups ending within 60 km of any recent contact are avoided
    /// unless nothing else survives.
    #[serde(default)]
    pub recent_contacts: Vec<(Vec3, f64)>,
    /// Whether the ship is still getting away from one of them, though they are no danger from here. Then
    /// backups that end within 25 km of a contact, or lead past one, are avoided.
    #[serde(default)]
    pub leaves_contacts: bool,
    /// Occluder ball IDs used for an escape lately `(ball_id, age_s)` within the last 15 minutes
    /// (matched by base ball_id, stripping any `:deepXXkm` suffix so neither the rock nor its
    /// deep shadow is reused while clean alternatives exist).
    #[serde(default)]
    pub recent_escape_occluders: Vec<(String, f64)>,
    /// Optional per-step shell-injury ceiling for `salves_carry` (from mission `max_shell`,
    /// clamped to `85.0`; `None` preserves the default `30.0` `SHELL_TO_EXPLORE` limit).
    #[serde(default)]
    pub max_salve_shell: Option<f64>,
    /// Optional per-step minimum effective Thermal Salves for `salves_carry` (from mission
    /// `min_salves`, clamped to `1..=8` ONLY while `shell_points <= 30.0`; `None` or shell > 30
    /// preserves the default `8` salves limit).
    #[serde(default)]
    pub min_salves_explore: Option<u32>,
    /// Next spatial goal of the active mission in this solar system, if any. When an escape is
    /// NOT caused by a player or active hit/hostile threat, safe backups with equal safety are
    /// ranked by time to safety plus remaining travel time to `mission_goal`.
    #[serde(default)]
    pub mission_goal: Option<Vec3>,
}

/// How long a ship that casts away stays in the sun, from the order until it lands: 37 to 52 s in 15 of 16
/// casts.
const CAST_IN_THE_SUN_S: f64 = 47.0;
/// How far apart two points are at most that give the same shade, unless one is farther behind the same thing.
const SAME_SHADE_M: f64 = 10.0;
/// How far from the star side of a shade a Leap into it ends at least, since it may come to rest some 2 km from there.
const LEAP_STANDOFF_M: f64 = 2_000.0;
/// How far before or past its aim, along its line, a Leap may end.
const LEAP_MISSES_M: f64 = 500.0;
/// From so far beside a shade on the ship is in it sooner by a Leap than by sublight.
const LEAP_BESIDE_M: f64 = 600.0;
/// How far behind a body its shade is counted on. The ship has rested in one at 40 km (2026-12-18).
const SHADE_LENGTH_M: f64 = 50_000.0;

/// Grace from which armed Strain is a danger. It grows by 1/30 a second, and Strain begins to harm the
/// Shell at 1. Every change of system arms it too, for up to 8 s and a grace of up to 0.17.
const STRAIN_DANGER_GRACE: f64 = 0.30;

impl WorldState {
    /// True when Strain harms the Shell or is on its way there.
    pub fn strain_active(&self) -> bool {
        self.strain_triggered || self.strain_grace >= STRAIN_DANGER_GRACE
    }

    /// True when Feral Corruption is armed, triggered, or accumulating grace (unless Psyche immune) while raiders attack
    /// the ship. Their hits bring it. Without them it only drains, wherever the ship is, and there is nothing to flee.
    pub fn corruption_active(&self) -> bool {
        !self.corruption_immune
            && !self.nearby_raiders.is_empty()
            && (self.corruption_armed || self.corruption_triggered || self.corruption_grace > 0.01)
    }

    /// All star positions in the current system (`[self.sun_pos]` when `suns` is empty).
    pub fn effective_suns(&self) -> Vec<Vec3> {
        if self.suns.is_empty() {
            vec![self.sun_pos]
        } else {
            self.suns.clone()
        }
    }

    /// Whether the ship has flown to `point`, or to another place in the same shade, and found none.
    pub fn gives_no_shade(&self, point: Vec3) -> bool {
        self.no_shade.iter().any(|&tried| self.beside_shade_m(point, tried) <= SAME_SHADE_M)
    }

    /// How far `place` is beside the shade in which `point` is, however much nearer to the star or farther from it.
    pub fn beside_shade_m(&self, point: Vec3, place: Vec3) -> f64 {
        let level_m = self.level_in_shade(point, place);
        if level_m.abs() > SHADE_LENGTH_M { f64::INFINITY } else { self.off_axis_m(point, place) }
    }

    /// The same without an end of the shade.
    fn off_axis_m(&self, point: Vec3, place: Vec3) -> f64 {
        dist(self.farther_behind(point, self.level_in_shade(point, place)), place)
    }

    /// How much farther from the star `place` is than `point`.
    fn level_in_shade(&self, point: Vec3, place: Vec3) -> f64 {
        normalize(sub(point, self.nearest_sun(point))).map_or(0.0, |away| dot(sub(place, point), away))
    }

    /// The place `by_m` farther from the star than `point`, behind the same thing.
    fn farther_behind(&self, point: Vec3, by_m: f64) -> Vec3 {
        add(point, scale(normalize(sub(point, self.nearest_sun(point))).unwrap_or_default(), by_m))
    }

    /// The place where the ship gets into the shade of which `point` is the star side, behind `body` when that is known.
    /// What lies behind a body is dark however far off it is, so by sublight a ship beside its shade goes straight to it.
    /// A Leap crosses it at an angle: the longer its way, the less a miss along that way takes the ship out of the shade.
    pub fn way_into_shade(&self, point: Vec3, body: Option<&LiveOccluder>) -> Vec3 {
        let from = self.rests();
        let (level_m, beside_m) = (self.level_in_shade(point, from), self.off_axis_m(point, from));
        let nearest = self.farther_behind(point, level_m.clamp(0.0, SHADE_LENGTH_M));
        let ship = &self.ship_params;
        let leaps =
            ship.has_online_leap && self.cap_mj >= ESCAPE_LEAP_MIN_CAP_MJ && dist(from, nearest) >= LEAP_BESIDE_M;
        let (least_m, on_m) = if leaps {
            // For a way of this length the time it takes and the time to fly back after a miss are the least together.
            let square = LEAP_MISSES_M * beside_m * ship.leap_speed_mps / ship.cruise_speed_mps.max(20.0);
            (LEAP_STANDOFF_M, (square - beside_m * beside_m).max(0.0).sqrt())
        } else {
            (0.0, 0.0)
        };
        let behind = |by_m: f64| self.farther_behind(point, by_m.clamp(least_m, SHADE_LENGTH_M));
        // What is dark for two stars comes to an end.
        let is_dark = |place: &Vec3| {
            let covers = |body: &LiveOccluder, sun: &Vec3| {
                sphere_occludes_star(body.pos, body.radius_m, *place, *sun, self.ship_radius_m * 0.5)
            };
            self.suns.len() < 2 || body.is_some_and(|body| self.suns.iter().all(|sun| covers(body, sun)))
        };
        [behind(level_m + on_m), behind(level_m)].into_iter().find(is_dark).unwrap_or(point)
    }

    /// Where the ship would come to rest if it only coasted. A flight takes as long as one from rest there.
    pub fn rests(&self) -> Vec3 {
        add(self.pos, scale(self.vel, self.ship_params.tau_s()))
    }

    /// The star nearest to `point` in the current system.
    pub fn nearest_sun(&self, point: Vec3) -> Vec3 {
        self.suns
            .iter()
            .copied()
            .min_by(|a, b| dist(point, *a).total_cmp(&dist(point, *b)))
            .unwrap_or(self.sun_pos)
    }
}

fn ship_powered_default() -> bool {
    true
}

fn root_04() -> f64 {
    DEFAULT_ROOT_TURN_RADIUS_M
}

impl Default for WorldState {
    fn default() -> Self {
        Self {
            observed_ms: 0,
            pos: [0.0, 0.0, 0.0],
            vel: [0.0, 0.0, 0.0],
            forward: None,
            speed_mps: 0.0,
            docked: false,
            ship_powered: true,
            docking_mode: false,
            cast_plotted: false,
            leaping: false,
            ship_radius_m: 28.0,
            turn_radius_m: DEFAULT_ROOT_TURN_RADIUS_M,
            hull_hp: 2_100.0,
            hull_max: 2_100.0,
            cap_mj: 257.2,
            cap_max_mj: 257.2,
            cap_recharge_mw: DEFAULT_CAP_RECHARGE_MW,
            fuel_kg: 500.0,
            ship_params: LeapShipParams {
                mass_kg: 1_750_000.0,
                agility: 2.1,
                cruise_speed_mps: 77.7,
                leap_speed_mps: 2_078.0,
                cap_mj: 257.2,
                cap_max_mj: 257.2,
                leap_cap_drain_mw: 2.0,
                fuel_units: 500.0,
                leap_fuel_rate_per_s: 0.029,
                brake_decel_mps2: 0.0,
                has_online_leap: true,
                online_boosters: 2,
            },
            internal_k: 45.0,
            external_k: SHADOW_TEMP_K,
            sunlit_external_k: 672.8,
            overheat_at_k: 500.0,
            tau_heat_s: 45.0,
            tau_cool_s: 60.0,
            thermal_residual_k: 0.0,
            heat_grace: 0.0,
            heat_triggered: false,
            heat_immune: false,
            salve_immune_s: 0.0,
            strain_grace: 0.0,
            strain_armed: false,
            strain_triggered: false,
            corruption_grace: 0.0,
            corruption_armed: false,
            corruption_triggered: false,
            corruption_immune: false,
            shell_points: 0.0,
            shell_points_cap: 100.0,
            thermal_salves: 5,
            psyche_inoculations: 0,
            sun_pos: [0.0, 0.0, 0.0],
            suns: Vec::new(),
            failed_shades_in_system: 0,
            occluders: Vec::new(),
            nearby_players: Vec::new(),
            nearby_raiders: Vec::new(),
            threats: ThreatSnapshot::default(),
            active_harvest_ball_id: None,
            kill_zones: Vec::new(),
            hazard_zones: Vec::new(),
            rift_hazards: Vec::new(),
            sunlit_empty_zones: Vec::new(),
            atlas_shades: Vec::new(),
            no_shade: Vec::new(),
            recent_contacts: Vec::new(),
            leaves_contacts: false,
            recent_escape_occluders: Vec::new(),
            max_salve_shell: None,
            min_salves_explore: None,
            mission_goal: None,
        }
    }
}

/// Action proposed by the goal executor (through `Gate`) for PSF certification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ProposedAction {
    /// Preemptible work (sublight flight, waiting, looting, industrial job tick).
    PreemptibleStep {
        /// Optional planned dwell/destination point (checked against hard kill-zone policy).
        target_pos: Option<Vec3>,
    },
    /// Irreversible Leap activation (`activate_module` matching Leap module id).
    EngageLeap {
        target_pos: Vec3,
        target_ball_id: Option<String>,
        /// True when the target point itself is verified shade (or cold space).
        target_in_shade: bool,
    },
    /// Irreversible Cast commit (`cast_commit` / `static_cast`).
    CastCommit {
        target_pos: Option<Vec3>,
        /// Quote `landing_spread` in metres.
        landing_spread_m: f64,
        /// Distance from nominal destination to nearest remembered Atlas cover (m), if any.
        nearest_atlas_cover_m: Option<f64>,
        /// Distance to second remembered Atlas cover (m), used for blind-arrival N-1 safety.
        second_atlas_cover_m: Option<f64>,
        /// Expected sunlit external temperature at destination (K).
        dest_external_k: f64,
    },
    /// Irreversible stargate `jump` (15 s transit).
    Jump,
    /// Beam activation (`start_mining` / Cutting Laser / Extractor).
    StartMining {
        target_ball_id: String,
        target_pos: Option<Vec3>,
    },
    /// Slewing an already-active beam (`aim_mining` from `prev_aim_pos` to `new_aim_pos`).
    AimMining {
        target_ball_id: String,
        prev_aim_pos: Vec3,
        new_aim_pos: Vec3,
    },
}

/// Compact 3-primitive backup library (+ `Undock` prefix when docked and heating).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BackupPrimitive {
    Hold,
    Shade {
        occluder_ball_id: String,
        point: Vec3,
        use_leap: bool,
        from_atlas_fallback: bool,
        in_kill_zone: bool,
        despawnable: bool,
        undock_first: bool,
    },
    AwayThenShade {
        escape_point: Vec3,
        shade_occluder_id: Option<String>,
        shade_point: Vec3,
        in_kill_zone: bool,
        undock_first: bool,
    },
}

/// 1D rollout outcome for one backup plan, implementing pure lexicographic ranking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RolloutOutcome {
    /// True iff the backup reaches `S_safe` without hitting critical hull/shell/temp limits.
    pub survived_to_safe: bool,
    /// Predicted survival time (s). Used to break ties when both candidates fail to survive,
    /// guaranteeing `Away -> Shade` beats `Hold` under heavy incoming fire.
    pub survival_time_s: f64,
    /// Predicted additional shell injury points incurred during the backup.
    pub new_shell_injuries: f64,
    /// Fraction of max hull HP lost during the backup (0.0..=1.0).
    pub hull_lost_frac: f64,
    /// True if the backup destination sits inside a 25 km Atlas player-kill zone.
    pub in_kill_zone: bool,
    /// True if the backup destination comes from Atlas memory rather than a live sensor occluder.
    pub from_atlas_fallback: bool,
    /// True for `Hold` (used only to ensure an active escape breaks death-ties over sitting still).
    pub is_hold: bool,
    /// Number of salves / inoculations consumed by `SalveWrap`.
    pub salves_used: u8,
    /// Seconds required to reach `S_safe`.
    pub time_to_safe_s: f64,
    /// Peak predicted heat grace (0.0..=1.0).
    pub peak_heat_grace: f64,
    /// Peak predicted internal temperature (K).
    pub peak_internal_k: f64,
    /// Remaining capacitor on arrival in shade (MJ).
    pub end_cap_mj: f64,
    /// True if the backup obeys the hard certification invariants (no new injuries unless
    /// already triggered, cap >= 0, internal_k < critical ceiling, shell < 100).
    pub certified: bool,
}

impl RolloutOutcome {
    /// Lexicographic preference: returns `Ordering::Greater` when `self` is BETTER than `other`.
    /// Order:
    /// 1. `survived_to_safe` (true > false)
    /// 2. If `!survived_to_safe`: higher `survival_time_s` wins (never ties under heavy DPS)
    /// 3. Lower `new_shell_injuries`
    /// 4. Lower `hull_lost_frac`
    /// 5. `certified` (true > false)
    /// 6. `!in_kill_zone` (clean cover > kill-zone cover; only after survival & injuries!)
    /// 7. Fewer `salves_used`
    /// 8. Shorter `time_to_safe_s`
    pub fn cmp_better(&self, other: &Self) -> Ordering {
        self.survived_to_safe
            .cmp(&other.survived_to_safe)
            .then_with(|| {
                if !self.survived_to_safe && !other.survived_to_safe {
                    f64_cmp_asc(self.survival_time_s, other.survival_time_s)
                        .then_with(|| (!self.is_hold).cmp(&(!other.is_hold)))
                } else {
                    Ordering::Equal
                }
            })
            .then_with(|| f64_cmp_desc(self.new_shell_injuries, other.new_shell_injuries))
            .then_with(|| f64_cmp_desc(self.hull_lost_frac, other.hull_lost_frac))
            // (a salve is cheaper than heat grace near its limit: on 2026-12-19 a plan without one, at
            // grace 0.9, hid the certified plan with salves and cut a trip halfway)
            .then_with(|| self.certified.cmp(&other.certified))
            .then_with(|| (!self.in_kill_zone).cmp(&(!other.in_kill_zone)))
            .then_with(|| (!self.from_atlas_fallback).cmp(&(!other.from_atlas_fallback)))
            .then_with(|| other.salves_used.cmp(&self.salves_used))
            .then_with(|| f64_cmp_desc(self.time_to_safe_s, other.time_to_safe_s))
    }
}

fn f64_cmp_asc(a: f64, b: f64) -> Ordering {
    // Quantize tiny floating noise so genuinely equivalent paths fall through cleanly.
    let qa = (a * 100.0).round();
    let qb = (b * 100.0).round();
    qa.partial_cmp(&qb).unwrap_or(Ordering::Equal)
}

fn f64_cmp_desc(a: f64, b: f64) -> Ordering {
    f64_cmp_asc(b, a)
}

/// Complete executable backup plan (primitive + optional `SalveWrap` + rollout outcome).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BackupPlan {
    pub primitive: BackupPrimitive,
    pub use_thermal_salve: bool,
    /// Charge (MJ) to wait for, in the sun and on salves, before the Leap.
    #[serde(default)]
    pub recharge_to_mj: Option<f64>,
    pub outcome: RolloutOutcome,
}

/// Output of one PSF evaluation tick or `Gate` certification call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SafetyDecision {
    /// Proposed action is certified; nominal execution may proceed.
    Allow {
        best_backup: BackupPlan,
        reason: String,
    },
    /// Current state or commit window requires executing a backup immediately.
    PreemptForBackup {
        backup: BackupPlan,
        /// True when the proposed action certifies from a rested state (step may retry later).
        can_resume_when_rested: bool,
        reason: String,
    },
    /// Action is infeasible even from a rested state or violates a hard policy (fail step cleanly
    /// so `ghost-fit` replans; execute `best_backup` first if currently unsafe).
    RejectInfeasible {
        best_backup: Option<BackupPlan>,
        reason: String,
    },
}

/// True if `point` lies inside any 25 km Atlas player-kill zone.
pub fn point_in_kill_zone(point: Vec3, kill_zones: &[Vec3]) -> bool {
    kill_zones
        .iter()
        .any(|&kz| dist(point, kz) <= PLAYER_KILL_ZONE_RADIUS_M)
}

/// True if `point` lies inside any static area-denial hazard zone (e.g. Watcher 250 km).
pub fn point_in_hazard_zone(point: Vec3, hazard_zones: &[(Vec3, f64)]) -> bool {
    hazard_zones.iter().any(|&(hz, r)| dist(point, hz) <= r)
}

/// True if `point` lies within 20 km of a recorded sunlit-empty destination.
pub fn point_in_sunlit_empty_zone(point: Vec3, sunlit_empty_zones: &[Vec3]) -> bool {
    sunlit_empty_zones
        .iter()
        .any(|&se| dist(point, se) <= DEFAULT_COVER_RADIUS_M)
}

/// True when an occluder's name identifies a Rift deposit/fault or Rift centre that must never
/// serve as shade (for example `Rough Young Fault`, `TestRift`, `Rough Young Fissure`).
/// Uses case-sensitive matching so `Damaged Drifting Cache` is not matched.
pub fn is_rift_occluder_name(name: &str) -> bool {
    name.contains("Fault") || name.contains("Fissure") || name.contains("Rift")
}

/// True when `point` clears every known Rift / Crude Rift hazard by at least `RIFT_STRAIN_CLEAR_M`
/// (100 km), or sits at least `RIFT_STRAIN_CLEAR_M` from `state.pos` when no Rift coordinates
/// were resolved yet.
pub fn point_clears_rift_strain(point: Vec3, state: &WorldState) -> bool {
    if state.rift_hazards.is_empty() {
        dist(point, state.pos) >= RIFT_STRAIN_CLEAR_M
    } else {
        state
            .rift_hazards
            .iter()
            .all(|&rh| dist(point, rh) >= RIFT_STRAIN_CLEAR_M)
    }
}

/// Computes an escape destination that clears every known `Rift` / `Crude Rift` object by at least
/// `RIFT_STRAIN_CLEAR_M + 5 km` (105 km), minimizing travel distance while avoiding kill/hazard zones.
fn strain_escape_point(state: &WorldState, cal: &SafetyCalibration) -> Vec3 {
    let target_clear = RIFT_STRAIN_CLEAR_M + 5_000.0;
    if state.rift_hazards.is_empty() {
        let dir = state
            .threats
            .hazard_source_pos
            .and_then(|tp| normalize(sub(state.pos, tp)))
            .or_else(|| state.forward.and_then(normalize))
            .unwrap_or([1.0, 0.0, 0.0]);
        return add(state.pos, scale(dir, cal.away_escape_distance_m.max(target_clear)));
    }
    let inv = 1.0 / (state.rift_hazards.len() as f64);
    let mut centroid = [0.0; 3];
    for &rh in &state.rift_hazards {
        centroid[0] += rh[0] * inv;
        centroid[1] += rh[1] * inv;
        centroid[2] += rh[2] * inv;
    }
    let nearest = state
        .rift_hazards
        .iter()
        .copied()
        .min_by(|a, b| dist(state.pos, *a).total_cmp(&dist(state.pos, *b)))
        .unwrap_or(centroid);
    let mut dirs: Vec<Vec3> = Vec::new();
    for cand in [
        normalize(sub(state.pos, centroid)),
        normalize(sub(state.pos, nearest)),
        state.forward.and_then(normalize),
    ]
    .into_iter()
    .flatten()
    {
        dirs.push(cand);
    }
    dirs.extend([
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ]);

    let mut best: Option<(f64, Vec3)> = None;
    for dir in dirs {
        // Exact farthest ray-sphere exit distance `t` needed to clear every Rift sphere of radius `target_clear`.
        let mut req_t = cal.away_escape_distance_m.min(target_clear);
        for &rh in &state.rift_hazards {
            let rel = sub(state.pos, rh);
            let b = dot(rel, dir);
            let c = dot(rel, rel) - target_clear * target_clear;
            let disc = b * b - c;
            if disc > 0.0 {
                let exit_t = -b + disc.sqrt();
                if exit_t > req_t {
                    req_t = exit_t;
                }
            }
        }
        let pt = add(state.pos, scale(dir, req_t));
        if point_in_kill_zone(pt, &state.kill_zones) || point_in_hazard_zone(pt, &state.hazard_zones)
        {
            continue;
        }
        if best.is_none_or(|(bt, _)| req_t < bt) {
            best = Some((req_t, pt));
        }
    }
    best.map(|(_, pt)| pt).unwrap_or_else(|| {
        let dir = normalize(sub(state.pos, centroid)).unwrap_or([1.0, 0.0, 0.0]);
        add(state.pos, scale(dir, target_clear))
    })
}

/// Returns live static occluders that pass physical eligibility (`!is_decor`, not a Rift/Fault,
/// and `radius_m >= ship_radius_m + min_occluder_clearance_m`).
///
/// Notice: does NOT filter out `Debris` or `Salvage` by name so `Salvageable Wreckage` stays
/// eligible as cover while 12 m debris / 14 m tanks are rejected by radius.
/// Returned sorted with clean cover before kill-zone cover, then nearest first.
pub fn eligible_occluders<'a>(
    state: &'a WorldState,
    cal: &SafetyCalibration,
) -> Vec<(&'a LiveOccluder, Vec3, bool, f64)> {
    let min_r = state.ship_radius_m + cal.min_occluder_clearance_m;
    let suns = state.effective_suns();
    let mut out: Vec<(&LiveOccluder, Vec3, bool, f64)> = state
        .occluders
        .iter()
        .filter(|o| !o.is_decor && !is_rift_occluder_name(&o.name) && o.radius_m >= min_r)
        .filter_map(|o| {
            let pt = o.shade_point_for_suns(&suns, state.ship_radius_m, cal.anti_sun_standoff_m)?;
            if state.gives_no_shade(pt) || (state.strain_active() && !point_clears_rift_strain(pt, state)) {
                return None;
            }
            let in_kz = point_in_kill_zone(pt, &state.kill_zones)
                || point_in_kill_zone(o.pos, &state.kill_zones)
                || point_in_hazard_zone(pt, &state.hazard_zones)
                || point_in_hazard_zone(o.pos, &state.hazard_zones);
            let d = dist(state.rests(), state.way_into_shade(pt, Some(o)));
            Some((o, pt, in_kz, d))
        })
        .collect();
    // Clean cover first, then nearest; kill-zone cover remains in the list as ranked fallback.
    out.sort_by(|a, b| {
        a.2.cmp(&b.2)
            .then_with(|| a.3.partial_cmp(&b.3).unwrap_or(Ordering::Equal))
    });
    out
}

/// Single Terminal Safe Predicate (`S_safe`):
/// - At rest (`speed < rest_speed_mps`),
/// - Every grace non-increasing (`external_k + idle_offset < overheat_at_k` in shade or cold space,
///   no active Strain or Corruption accumulation),
/// - Outside active combat fire and outside `detect_player_threats` known-hostile evade envelope.
///
/// Note: intentionally has NO `Docked` special case (verified at Access Dock 568 K that sunlit
/// docks heat ships) and NO separate cold-region clause (both fall out directly from non-heating
/// `external_k`).
pub fn is_in_safe_set(state: &WorldState, cal: &SafetyCalibration) -> bool {
    let thermally_non_heating =
        state.external_k + cal.idle_heat_offset_k + state.thermal_residual_k < state.overheat_at_k;
    let at_rest = state.speed_mps < cal.rest_speed_mps;
    let no_strain = !state.strain_active();
    let no_corruption = !state.corruption_active();
    let no_combat = !state.threats.under_active_fire && !state.threats.known_hostile_evade;
    let not_critical_temp = state.internal_k < cal.critical_temp_ceiling_k;
    at_rest && thermally_non_heating && no_strain && no_corruption && no_combat && not_critical_temp
}

/// Guard for `restart` and `stop` RPCs (R10): ignores `known_hostile_evade` so an idle hostile
/// in the system does not block deploys, while still refusing whenever a goal is running, the
/// ship is under active fire, or the ship is heating in sunlight.
pub fn can_restart_or_stop(
    state: &WorldState,
    cal: &SafetyCalibration,
    has_active_goal: bool,
    dead: bool,
    game_connected: bool,
) -> bool {
    if dead || !game_connected {
        return true;
    }
    if has_active_goal {
        return false;
    }
    let thermally_non_heating =
        state.external_k + cal.idle_heat_offset_k + state.thermal_residual_k < state.overheat_at_k;
    let at_rest = state.speed_mps < cal.rest_speed_mps;
    let no_hazard = !state.strain_active()
        && !state.corruption_active()
        && !state.threats.under_active_fire;
    at_rest && thermally_non_heating && no_hazard
}

/// Rested ship state used by the veto-not-plan re-test (E7): resets ship vitals (`cap_mj`,
/// `heat_grace`, `internal_k`, `thermal_residual_k`) while preserving ship params, cargo salves,
/// destination cover, occluders, and kill zones.
pub fn rested_world_state(state: &WorldState) -> WorldState {
    let mut r = state.clone();
    r.cap_mj = r.cap_max_mj;
    r.ship_params.cap_mj = r.cap_max_mj;
    r.heat_grace = 0.0;
    r.heat_triggered = false;
    r.internal_k = 50.0;
    r.thermal_residual_k = 0.0;
    r.leaping = false;
    r.speed_mps = 0.0;
    r.vel = [0.0, 0.0, 0.0];
    r
}

/// 1D segment simulator advancing thermal, grace, shell injury, hull HP, and capacitor over
/// `(duration_s, external_k, heat_offset_k, cap_delta_mw, dps, fuel_rate_per_s)`.
#[derive(Debug, Clone)]
struct SimState {
    internal_k: f64,
    heat_grace: f64,
    heat_triggered: bool,
    salve_immune_s: f64,
    shell_points: f64,
    shell_points_cap: f64,
    hull_hp: f64,
    hull_max: f64,
    cap_mj: f64,
    cap_max_mj: f64,
    fuel_kg: f64,
    tau_heat_s: f64,
    tau_cool_s: f64,
    overheat_at_k: f64,
    thermal_residual_k: f64,
    peak_heat_grace: f64,
    peak_internal_k: f64,
    min_cap_mj: f64,
    elapsed_s: f64,
    alive: bool,
    death_time_s: f64,
    initial_shell_points: f64,
    initial_hull_hp: f64,
}

impl SimState {
    fn from_world(w: &WorldState, cal: &SafetyCalibration, use_thermal_salve: bool) -> Self {
        let mut imm = w.salve_immune_s.max(0.0);
        if w.heat_immune && imm < 5.0 {
            imm = 5.0;
        }
        if use_thermal_salve {
            imm = imm.max(cal.salve_immune_s);
        }
        Self {
            internal_k: w.internal_k,
            heat_grace: w.heat_grace.clamp(0.0, 1.0),
            heat_triggered: w.heat_triggered,
            salve_immune_s: imm,
            shell_points: w.shell_points,
            shell_points_cap: w.shell_points_cap.max(1.0),
            hull_hp: w.hull_hp.max(0.0),
            hull_max: w.hull_max.max(1.0),
            cap_mj: w.cap_mj.clamp(0.0, w.cap_max_mj.max(1.0)),
            cap_max_mj: w.cap_max_mj.max(1.0),
            fuel_kg: w.fuel_kg.max(0.0),
            tau_heat_s: if w.tau_heat_s > 1.0 {
                w.tau_heat_s
            } else {
                cal.tau_heat_default_s
            },
            tau_cool_s: if w.tau_cool_s > 1.0 {
                w.tau_cool_s
            } else {
                cal.tau_cool_default_s
            },
            overheat_at_k: w.overheat_at_k.max(100.0),
            thermal_residual_k: w.thermal_residual_k.max(0.0),
            peak_heat_grace: w.heat_grace.clamp(0.0, 1.0),
            peak_internal_k: w.internal_k,
            min_cap_mj: w.cap_mj,
            elapsed_s: 0.0,
            alive: w.hull_hp > 0.0 && w.shell_points < w.shell_points_cap.max(1.0),
            death_time_s: f64::INFINITY,
            initial_shell_points: w.shell_points,
            initial_hull_hp: w.hull_hp.max(0.0),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_segment(
        &mut self,
        duration_s: f64,
        external_k: f64,
        heat_offset_k: f64,
        cap_net_mw: f64,
        dps: f64,
        fuel_rate_per_s: f64,
        cal: &SafetyCalibration,
    ) {
        if duration_s <= 0.0 || !self.alive {
            return;
        }
        let step_target = cal.dt_s.max(1.0);
        let n = (duration_s / step_target).ceil().max(1.0) as usize;
        let dt = duration_s / (n as f64);
        let eq_k = external_k + heat_offset_k + self.thermal_residual_k;
        // Hoist exponentials out of the inner integration loop (~20x speedup on long rollouts).
        let decay_heat = (-dt / self.tau_heat_s).exp();
        let decay_cool = (-dt / self.tau_cool_s).exp();
        let inv_fill = dt / cal.grace_fill_s;
        let inv_drain = dt / cal.grace_drain_s;
        let base_dps = dps.max(0.0);
        for _ in 0..n {
            if !self.alive {
                break;
            }
            let prev_elapsed = self.elapsed_s;
            let prev_hull = self.hull_hp;
            let prev_shell = self.shell_points;
            let decay = if eq_k >= self.internal_k {
                decay_heat
            } else {
                decay_cool
            };
            self.internal_k = eq_k + (self.internal_k - eq_k) * decay;
            self.peak_internal_k = self.peak_internal_k.max(self.internal_k);

            // Capacitor and fuel.
            self.cap_mj = (self.cap_mj + cap_net_mw * dt).clamp(-1_000.0, self.cap_max_mj);
            self.min_cap_mj = self.min_cap_mj.min(self.cap_mj);
            self.fuel_kg = (self.fuel_kg - fuel_rate_per_s * dt).max(0.0);

            // Combat + critical thermal hull damage.
            let total_dps = if self.internal_k >= SHIP_CRITICAL_TEMP_K {
                base_dps + 150.0
            } else {
                base_dps
            };
            if total_dps > 0.0 {
                self.hull_hp = (self.hull_hp - total_dps * dt).max(0.0);
            }

            // Heat grace + latched injury accumulation.
            let immune_now = self.salve_immune_s > 0.0;
            if immune_now {
                self.salve_immune_s = (self.salve_immune_s - dt).max(0.0);
            }

            if self.internal_k >= self.overheat_at_k {
                if !immune_now {
                    self.heat_grace = (self.heat_grace + inv_fill).min(1.0);
                    if self.heat_grace >= 1.0 {
                        self.heat_triggered = true;
                    }
                }
            } else {
                self.heat_grace = (self.heat_grace - inv_drain).max(0.0);
                if self.heat_grace <= 0.0 {
                    self.heat_triggered = false;
                }
            }
            self.peak_heat_grace = self.peak_heat_grace.max(self.heat_grace);

            let mut shell_rate = 0.0;
            if self.heat_triggered && !immune_now {
                shell_rate = cal.injury_rate_pts_per_s(self.internal_k, self.overheat_at_k);
                self.shell_points += shell_rate * dt;
            }

            self.elapsed_s += dt;
            if self.hull_hp <= 0.0 || self.shell_points >= self.shell_points_cap {
                self.alive = false;
                let t_hull = if self.hull_hp <= 0.0 && total_dps > 0.0 {
                    prev_elapsed + (prev_hull / total_dps).clamp(0.0, dt)
                } else {
                    f64::INFINITY
                };
                let t_shell = if self.shell_points >= self.shell_points_cap && shell_rate > 0.0 {
                    prev_elapsed
                        + ((self.shell_points_cap - prev_shell).max(0.0) / shell_rate)
                            .clamp(0.0, dt)
                } else {
                    f64::INFINITY
                };
                self.death_time_s = t_hull.min(t_shell).min(self.elapsed_s);
                break;
            }
        }
    }

    /// Simulates cooling down in shade (`SHADOW_TEMP_K`) until `internal_k < overheat_at_k`
    /// and `heat_triggered == false` (capturing cooling-tail injuries!), up to 180 s.
    fn finish_cooling_in_shade(&mut self, shade_ext_k: f64, dps: f64, cal: &SafetyCalibration) {
        let mut cooled_s = 0.0;
        while self.alive
            && cooled_s < 180.0
            && (self.internal_k >= self.overheat_at_k || self.heat_triggered)
        {
            self.step_segment(
                cal.dt_s,
                shade_ext_k,
                cal.idle_heat_offset_k,
                0.0,
                dps,
                0.0,
                cal,
            );
            cooled_s += cal.dt_s;
        }
    }
}

/// Active combat DPS used for rollout evaluation.
fn active_combat_dps(state: &WorldState, cal: &SafetyCalibration) -> f64 {
    if !state.threats.under_active_fire {
        return 0.0;
    }
    if state.threats.observed_dps > 1.0 {
        state.threats.observed_dps
    } else {
        cal.fallback_observed_dps
    }
}

/// Exact Assembly (type 95968) rotational dogma constants from client static data and
/// angular turn dynamics:
/// - `torque` (attr 6251) = `900,000`
/// - `angularAgility` (attr 5203) = `0.5` (multiplies `agility`, which already carries
///   `section_response_time(N)` past 3 sections via `get_ship_stats` "Inertia Modifier")
/// - top turn rate = `torque * 1.3e-5 / radius`, where the radius is how far the farthest corner of the root Section's
///   collision shape lies from that Section's origin ([`crate::wire::parse_root_turn_radius`]). The root is the Section
///   that the ship is steered from, and no other Section counts.
/// - `skills::face` stops once `dot >= 0.996` (`acos(0.996) ~= 0.08945 rad`).
pub const ASSEMBLY_BASE_TORQUE: f64 = 900_000.0;
pub const ASSEMBLY_ANGULAR_AGILITY: f64 = 0.5;
/// That of an Exclave General Root 04, which gives 1.46 rad/s. Such a ship has turned 9% faster still.
pub const DEFAULT_ROOT_TURN_RADIUS_M: f64 = 8.03;
const FACE_ALIGN_TOLERANCE_RAD: f64 = 0.089_45;
const ALIGN_COMMAND_OVERHEAD_S: f64 = 0.5;

/// Solves `omega_max * (t - tau * (1 - exp(-t / tau))) = theta` for first-order angular ramp-and-cap
/// slew time `t` (s). Exact to `< 1e-6 s`.
fn solve_angular_slew_seconds(theta_rad: f64, omega_max: f64, tau_ang: f64) -> f64 {
    if theta_rad <= 0.0 || omega_max <= 0.0 {
        return 0.0;
    }
    let mut lo = 0.0_f64;
    let mut hi = (theta_rad / omega_max) + tau_ang + 1.0;
    for _ in 0..28 {
        let mid = 0.5 * (lo + hi);
        let swept = omega_max * (mid - tau_ang * (1.0 - (-mid / tau_ang).exp()));
        if swept < theta_rad {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Estimates departure align time (seconds) to turn the ship's nose from its current heading
/// (`state.forward`, falling back to velocity direction when moving or a conservative 90 deg turn
/// when unknown) onto `target`, using `max_angular_speed(torque, radius)`
/// cap and `tau_ang = mass * agility * angularAgility * 1e-6` ramp.
///
/// On a Root 04 that is 2.7 s for 90 degrees and 4.0 s for 180 at 1,496 t, and 3.5 s and 5.1 s at 3,294 t.
pub fn estimate_align_seconds(state: &WorldState, target: Vec3) -> f64 {
    let Some(want_dir) = normalize(sub(target, state.pos)) else {
        return ALIGN_COMMAND_OVERHEAD_S;
    };
    let cur_dir = state
        .forward
        .and_then(normalize)
        .or_else(|| (state.speed_mps > 10.0).then(|| normalize(state.vel)).flatten());
    let angle_rad = match cur_dir {
        Some(fwd) => dot(fwd, want_dir).clamp(-1.0, 1.0).acos(),
        None => std::f64::consts::FRAC_PI_2,
    };
    let theta_eff = (angle_rad - FACE_ALIGN_TOLERANCE_RAD).max(0.0);
    if theta_eff <= 0.0 {
        return ALIGN_COMMAND_OVERHEAD_S;
    }
    let omega_max = max_angular_speed(
        ASSEMBLY_BASE_TORQUE,
        state.turn_radius_m,
    )
    .max(0.05);
    let tau_ang = (state.ship_params.mass_kg.max(200_000.0)
        * state.ship_params.agility.max(0.5)
        * ASSEMBLY_ANGULAR_AGILITY
        * 1e-6)
        .max(0.2);
    ALIGN_COMMAND_OVERHEAD_S + solve_angular_slew_seconds(theta_eff, omega_max, tau_ang)
}

/// Whether the ship is out of the sun and cool sooner by a cast from where it is now than by the plan.
pub fn cast_is_sooner(state: &WorldState, plan: &BackupPlan) -> bool {
    let cal = SafetyCalibration::default();
    let mut sim = SimState::from_world(state, &cal, false);
    sim.step_segment(CAST_IN_THE_SUN_S, state.external_k, cal.idle_heat_offset_k, 0.0, 0.0, 0.0, &cal);
    sim.finish_cooling_in_shade(SHADOW_TEMP_K, 0.0, &cal);
    sim.alive && sim.elapsed_s < plan.outcome.time_to_safe_s
}

/// Evaluates one concrete backup primitive with optional `SalveWrap` from `state`.
fn simulate_backup(
    state: &WorldState,
    primitive: BackupPrimitive,
    use_thermal_salve: bool,
    cal: &SafetyCalibration,
) -> BackupPlan {
    let mut sim = SimState::from_world(state, cal, use_thermal_salve);
    let dps = active_combat_dps(state, cal);
    let started_triggered = state.heat_triggered;
    let salves_used = u8::from(use_thermal_salve);

    let in_kill_zone;
    let reached_safe;
    let mut fuel_ok = true;
    let mut cap_ok = true;

    match &primitive {
        BackupPrimitive::Hold => {
            in_kill_zone = point_in_kill_zone(state.pos, &state.kill_zones);
            // Holding under active fire, active Strain/Corruption, or in sunlight is evaluated
            // over a 60 s horizon so its true survival time and injury cost are directly exposed.
            let hold_ext = state.external_k;
            let hold_is_thermally_safe =
                hold_ext + cal.idle_heat_offset_k + state.thermal_residual_k < state.overheat_at_k;
            let hold_has_threat = state.threats.under_active_fire
                || state.threats.known_hostile_evade
                || state.strain_active()
                || state.corruption_active();
            if hold_is_thermally_safe && !hold_has_threat {
                // (a ship that still coasts cools down all the same)
                sim.finish_cooling_in_shade(hold_ext, 0.0, cal);
                reached_safe = sim.alive;
            } else {
                // Simulate staying put up to 900 s (until death) so Hold in open sunlight never
                // wins on survival_time_s against a Shade crawl via a shorter simulation horizon.
                sim.step_segment(900.0, hold_ext, cal.idle_heat_offset_k, 0.0, dps, 0.0, cal);
                reached_safe = false;
            }
        }
        BackupPrimitive::Shade {
            point,
            use_leap,
            in_kill_zone: kz,
            undock_first,
            ..
        } => {
            in_kill_zone = *kz;
            if *undock_first {
                sim.step_segment(
                    cal.undock_clear_s,
                    state.external_k,
                    cal.idle_heat_offset_k,
                    0.0,
                    dps,
                    0.0,
                    cal,
                );
            }
            let d = dist(state.rests(), *point);
            let can_leap = *use_leap
                && state.ship_params.has_online_leap
                && state.ship_params.leap_speed_mps > state.ship_params.cruise_speed_mps * 2.0;

            if can_leap && d >= BACKUP_LEAP_MIN_DISTANCE_M {
                let leg = simulate_leap_leg(&state.ship_params, d, 1_500.0, 0.8, false);
                let align_s = estimate_align_seconds(state, *point);
                sim.step_segment(
                    align_s,
                    state.sunlit_external_k,
                    cal.sublight_heat_offset_k,
                    0.0,
                    dps,
                    0.0,
                    cal,
                );
                // Active fire breaks quickly once Leap clears weapon range (~3 s).
                let leap_dps_s = (3.0_f64).min(leg.hold_s);
                let rest_leap_s = (leg.hold_s - leap_dps_s).max(0.0);
                let cap_net = -state.ship_params.leap_cap_drain_mw;
                let fuel_rate = state.ship_params.leap_fuel_rate_per_s;
                sim.step_segment(
                    leap_dps_s,
                    state.sunlit_external_k,
                    cal.leap_heat_offset_k,
                    cap_net,
                    dps,
                    fuel_rate,
                    cal,
                );
                sim.step_segment(
                    rest_leap_s,
                    state.sunlit_external_k,
                    cal.leap_heat_offset_k,
                    cap_net,
                    0.0,
                    fuel_rate,
                    cal,
                );
                // If cap ran out mid-Leap, ship drops to sublight crawl for the remaining distance!
                if sim.min_cap_mj < 0.0 {
                    cap_ok = false;
                    // Estimate remaining distance crawled at cruise speed.
                    let max_leap_s = (state.cap_mj / state.ship_params.leap_cap_drain_mw.max(0.1))
                        .min(leg.hold_s);
                    let frac_done = (max_leap_s / leg.hold_s.max(1.0)).clamp(0.0, 1.0);
                    let rem_m = d * (1.0 - frac_done);
                    let crawl_s =
                        (rem_m / state.ship_params.cruise_speed_mps.max(20.0)).min(600.0);
                    sim.step_segment(
                        crawl_s,
                        state.sunlit_external_k,
                        cal.sublight_heat_offset_k,
                        0.0,
                        0.0,
                        0.0,
                        cal,
                    );
                } else {
                    // It coasts, and flies back by sublight as far as its miss has taken it out of the shade.
                    let across = (state.off_axis_m(*point, state.rests()) / d).min(1.0);
                    let crawl_s = LEAP_MISSES_M * across / state.ship_params.cruise_speed_mps.max(20.0);
                    sim.step_segment(
                        leg.decel_s + crawl_s,
                        state.sunlit_external_k,
                        cal.sublight_heat_offset_k,
                        0.0,
                        0.0,
                        0.0,
                        cal,
                    );
                }
                if sim.fuel_kg <= 0.0 && leg.fuel_used_units > 0.0 {
                    fuel_ok = false;
                }
            } else {
                // It turns, and falls behind by `tau_s` while it gets up to speed.
                let gets_going_s = estimate_align_seconds(state, *point) + state.ship_params.tau_s();
                let transit_s = (gets_going_s + d / state.ship_params.cruise_speed_mps.max(20.0)).min(600.0);
                // Charge crawl DPS only when the sublight path passes within weapon range (35 km)
                // of `attacker_pos` (or fail closed when `attacker_pos` is unknown).
                let crawl_under_fire = state.threats.under_active_fire
                    && state
                        .threats
                        .attacker_pos
                        .map(|ap| point_to_segment_distance(ap, state.pos, *point) < 35_000.0)
                        .unwrap_or(true);
                let crawl_dps = if crawl_under_fire { dps } else { 0.0 };
                sim.step_segment(
                    transit_s,
                    state.sunlit_external_k,
                    cal.sublight_heat_offset_k,
                    0.0,
                    crawl_dps,
                    0.0,
                    cal,
                );
            }
            // Arrive in shade (2.7 K). If still under fire at close range (< 25 km from attacker),
            // shade alone does NOT break fire!
            let still_under_fire = state
                .nearby_raiders
                .iter()
                .any(|r| r.pos.is_some_and(|p| dist(*point, p) <= RAIDER_COMPANY_RANGE_M))
                || (state.threats.under_active_fire
                    && state
                        .threats
                        .attacker_pos
                        .map(|ap| dist(*point, ap) < 35_000.0)
                        .unwrap_or(d < 25_000.0));
            let shade_dps = if still_under_fire { dps } else { 0.0 };
            sim.finish_cooling_in_shade(SHADOW_TEMP_K, shade_dps, cal);
            if still_under_fire && sim.alive {
                // Sitting in shade while still being shot: simulate continued damage.
                sim.step_segment(60.0, SHADOW_TEMP_K, cal.idle_heat_offset_k, 0.0, dps, 0.0, cal);
            }
            let clears_strain = !state.strain_active() || point_clears_rift_strain(*point, state);
            reached_safe = sim.alive
                && !still_under_fire
                && cap_ok
                && fuel_ok
                && clears_strain
                && !state.corruption_active();
        }
        BackupPrimitive::AwayThenShade {
            escape_point,
            shade_occluder_id,
            shade_point,
            in_kill_zone: kz,
            undock_first,
        } => {
            in_kill_zone = *kz;
            if *undock_first {
                sim.step_segment(
                    cal.undock_clear_s,
                    state.external_k,
                    cal.idle_heat_offset_k,
                    0.0,
                    dps,
                    0.0,
                    cal,
                );
            }
            let d1 = dist(state.pos, *escape_point).max(10_000.0);
            let d2 = dist(*escape_point, *shade_point);
            let total_d = d1 + d2;
            if state.ship_params.has_online_leap {
                let leg = simulate_leap_leg(&state.ship_params, total_d, 1_500.0, 0.8, false);
                // Turn onto escape heading (scaled by nose angle & ship inertia) + first 3 s of
                // Leap take incoming fire before Leap clears weapon range.
                let align_s = estimate_align_seconds(state, *escape_point);
                sim.step_segment(
                    align_s,
                    state.sunlit_external_k,
                    cal.sublight_heat_offset_k,
                    0.0,
                    dps,
                    0.0,
                    cal,
                );
                let cap_net = -state.ship_params.leap_cap_drain_mw;
                let fuel_rate = state.ship_params.leap_fuel_rate_per_s;
                let fire_s = (3.0_f64).min(leg.hold_s);
                sim.step_segment(
                    fire_s,
                    state.sunlit_external_k,
                    cal.leap_heat_offset_k,
                    cap_net,
                    dps,
                    fuel_rate,
                    cal,
                );
                sim.step_segment(
                    (leg.hold_s - fire_s).max(0.0),
                    state.sunlit_external_k,
                    cal.leap_heat_offset_k,
                    cap_net,
                    0.0,
                    fuel_rate,
                    cal,
                );
                if sim.min_cap_mj < 0.0 {
                    cap_ok = false;
                }
                if sim.fuel_kg <= 0.0 && leg.fuel_used_units > 0.0 {
                    fuel_ok = false;
                }
                let crawl_s = 500.0 / state.ship_params.cruise_speed_mps.max(20.0);
                sim.step_segment(
                    leg.decel_s + crawl_s,
                    state.sunlit_external_k,
                    cal.sublight_heat_offset_k,
                    0.0,
                    0.0,
                    0.0,
                    cal,
                );
                // In the open the sun shines on the ship until a cast takes it away, or a way back, which lasts
                // about as long.
                let settle_ext_k = if shade_occluder_id.is_some() {
                    SHADOW_TEMP_K
                } else if state.sunlit_external_k + cal.idle_heat_offset_k < state.overheat_at_k {
                    state.sunlit_external_k
                } else {
                    let (sun_k, at_rest_k) = (state.sunlit_external_k, cal.idle_heat_offset_k);
                    sim.step_segment(CAST_IN_THE_SUN_S, sun_k, at_rest_k, 0.0, 0.0, 0.0, cal);
                    SHADOW_TEMP_K
                };
                sim.finish_cooling_in_shade(settle_ext_k, 0.0, cal);
                let raider_at_shade = state
                    .nearby_raiders
                    .iter()
                    .any(|r| r.pos.is_some_and(|p| dist(*shade_point, p) <= RAIDER_COMPANY_RANGE_M));
                let clears_strain = !state.strain_active()
                    || (point_clears_rift_strain(*escape_point, state)
                        && point_clears_rift_strain(*shade_point, state));
                reached_safe = sim.alive && cap_ok && fuel_ok && !raider_at_shade && clears_strain;
            } else {
                // No Leap online: sublight run away.
                let t = (d1 / state.ship_params.cruise_speed_mps.max(20.0)).min(180.0);
                sim.step_segment(
                    t,
                    state.sunlit_external_k,
                    cal.sublight_heat_offset_k,
                    0.0,
                    dps,
                    0.0,
                    cal,
                );
                reached_safe = false;
            }
        }
    }

    let new_injuries = (sim.shell_points - sim.initial_shell_points).max(0.0);
    let hull_lost_frac =
        ((sim.initial_hull_hp - sim.hull_hp).max(0.0) / sim.hull_max).clamp(0.0, 1.0);
    let grace_ok = started_triggered || sim.peak_heat_grace < 1.0 - cal.grace_margin;
    let temp_ok = sim.peak_internal_k < cal.critical_temp_ceiling_k;
    let certified = reached_safe
        && sim.alive
        && cap_ok
        && fuel_ok
        && grace_ok
        && temp_ok
        && sim.shell_points < sim.shell_points_cap;

    let from_atlas_fallback = matches!(
        primitive,
        BackupPrimitive::Shade {
            from_atlas_fallback: true,
            ..
        }
    );
    let outcome = RolloutOutcome {
        survived_to_safe: reached_safe && sim.alive && cap_ok && fuel_ok && temp_ok,
        survival_time_s: if reached_safe && sim.alive {
            sim.elapsed_s + 1_000.0
        } else if sim.alive {
            sim.elapsed_s
        } else {
            sim.death_time_s
        },
        new_shell_injuries: new_injuries,
        hull_lost_frac,
        in_kill_zone,
        from_atlas_fallback,
        is_hold: matches!(primitive, BackupPrimitive::Hold),
        salves_used,
        time_to_safe_s: sim.elapsed_s,
        peak_heat_grace: sim.peak_heat_grace,
        peak_internal_k: sim.peak_internal_k,
        end_cap_mj: sim.cap_mj.max(0.0),
        certified,
    };

    BackupPlan {
        primitive,
        use_thermal_salve,
        recharge_to_mj: None,
        outcome,
    }
}

/// Sunlit seconds one Thermal Salve is counted on to cover (about 85 s measured on 2026-12-19).
const SALVE_COVERS_S: f64 = 60.0;
/// Salves that must remain after a sunlit recharge.
const SALVES_SPARE: u8 = 2;
/// How fast the StarterStation ship's capacitor fills at rest (MJ/s), measured on 2026-12-19.
const RECHARGE_MW: f64 = 0.36;
/// Charge (MJ) kept beyond what the Leap home uses.
const RECHARGE_MARGIN_MJ: f64 = 10.0;

/// The way home through more sunlight than one salve covers: salve after salve, waiting first for the
/// charge when the shade is farther than it reaches. None when the salves do not last.
fn on_salves(state: &WorldState, primitive: &BackupPrimitive, cal: &SafetyCalibration) -> Option<BackupPlan> {
    let BackupPrimitive::Shade { point, use_leap: true, .. } = primitive else { return None };
    let ship = &state.ship_params;
    let leg = simulate_leap_leg(ship, dist(state.pos, *point), 1_500.0, 0.8, false);
    let needed = leg.cap_used_mj + RECHARGE_MARGIN_MJ;
    if !ship.has_online_leap || (needed > state.cap_mj && needed > ship.cap_max_mj) {
        return None;
    }
    let wait_s = (needed - state.cap_mj).max(0.0) / RECHARGE_MW;
    let salves = ((wait_s + leg.total_flight_s) / SALVE_COVERS_S).ceil() as u8;
    if state.thermal_salves < (salves + SALVES_SPARE).into() {
        return None;
    }
    // (from after the wait: the controller uses a salve whenever heat grace calls for one)
    let mut charged = state.clone();
    charged.cap_mj = state.cap_mj.max(needed);
    charged.salve_immune_s = leg.total_flight_s + 120.0;
    let mut plan = simulate_backup(&charged, primitive.clone(), false, cal);
    plan.recharge_to_mj = (wait_s > 0.0).then_some(needed);
    plan.outcome.salves_used = salves;
    plan.outcome.time_to_safe_s += wait_s;
    Some(plan)
}

/// Shade farther than this is no escape: a full capacitor lasts a Leap of a few hundred km.
const SHADE_SEARCH_M: f64 = 1.0e7;

/// Destination position of a backup plan (`current_pos` for `Hold`).
pub fn backup_end_point(plan: &BackupPlan, current_pos: Vec3) -> Vec3 {
    match &plan.primitive {
        BackupPrimitive::Hold => current_pos,
        BackupPrimitive::Shade { point, .. } => *point,
        BackupPrimitive::AwayThenShade { shade_point, .. } => *shade_point,
    }
}

/// Enumerates all candidate backups from `state` (fresh each tick, zero stale backup cache)
/// and returns them sorted best-first by `RolloutOutcome::cmp_better`.
pub fn enumerate_backups(state: &WorldState, cal: &SafetyCalibration) -> Vec<BackupPlan> {
    let mut primitives = Vec::new();
    primitives.push(BackupPrimitive::Hold);

    let undock_first = state.docked;
    let occluders = eligible_occluders(state, cal);
    let threat_origin = state
        .threats
        .attacker_pos
        .or(state.threats.known_hostile_pos)
        .or(state.threats.hazard_source_pos);
    let player_hazard =
        (state.threats.under_active_fire || state.threats.known_hostile_evade)
            && !state.threats.npc_fire_only;
    let any_hostile_evade = state.threats.under_active_fire || state.threats.known_hostile_evade;
    let mission_goal = if !any_hostile_evade {
        state.mission_goal
    } else {
        None
    };
    let cold_open_space =
        state.sunlit_external_k + cal.idle_heat_offset_k < state.overheat_at_k;
    let hunter_clear_m = if player_hazard {
        PLAYER_HUNTER_CLEAR_M
    } else {
        PLAYER_KILL_ZONE_RADIUS_M
    };
    let near_active_player = |pt: Vec3, radius_m: f64| -> bool {
        if let Some(tp) = threat_origin
            && dist(pt, tp) < radius_m
        {
            return true;
        }
        if player_hazard
            && state
                .nearby_players
                .iter()
                .any(|p| dist(pt, p.pos) < radius_m)
        {
            return true;
        }
        // (the ship may be near one itself, and any way leads past it then)
        let leads_past = |contact: Vec3| {
            let clear_m = radius_m.min(dist(state.pos, contact));
            state.leaves_contacts && point_to_segment_distance(contact, state.pos, pt) < clear_m
        };
        (player_hazard || state.leaves_contacts)
            && state.recent_contacts.iter().any(|&(cpos, age_s)| {
                age_s <= RECENT_ESCAPE_MEMORY_S && (dist(pt, cpos) < radius_m || leads_past(cpos))
            })
    };
    let used_recent_rock = |ball_id: &str| -> bool {
        if !player_hazard {
            return false;
        }
        let base = ball_id.split(':').next().unwrap_or(ball_id);
        state.recent_escape_occluders.iter().any(|(rid, age_s)| {
            let rbase = rid.split(':').next().unwrap_or(rid.as_str());
            *age_s <= RECENT_ESCAPE_MEMORY_S && rbase == base
        })
    };
    let near_raider = |pt: Vec3, range_m: f64| -> bool {
        state
            .nearby_raiders
            .iter()
            .any(|r| r.pos.is_some_and(|p| dist(pt, p) <= range_m))
    };

    // Under player danger, inspect far more occluders so distant reachable shades (100-350 km)
    // are not truncated away by the 6-nearest heat-escape cap.
    let occluder_limit = if player_hazard {
        cal.max_shade_candidates.max(24)
    } else {
        cal.max_shade_candidates
    };
    let suns = state.effective_suns();

    // In cold open space under a player threat, public rock surfaces are exposed landmarks that a
    // hunter can follow on overview, whereas empty cold space 150-250 km off-axis needs no rock shade.
    // After a failed rock shadow in this system, reject far (> 150 km) unverified live rocks so
    // the ship does not burn minutes Leaping 550 km to another broken shadow.
    let eligible_filtered: Vec<&(&LiveOccluder, Vec3, bool, f64)> = occluders
        .iter()
        .filter(|(_, pt, _, _)| {
            state.failed_shades_in_system == 0 || player_hazard || dist(state.pos, *pt) <= 150_000.0
        })
        .collect();
    let mut selected_occs: Vec<&(&LiveOccluder, Vec3, bool, f64)> = eligible_filtered
        .iter()
        .copied()
        .take(occluder_limit)
        .collect();
    // When escaping non-threat hazards during a mission, also consider up to 10 occluders ranked
    // by total path length (pos -> shade -> mission_goal) so on-the-way shades are never hidden
    // behind 6 nearer rocks behind the ship.
    if let Some(goal) = mission_goal {
        let mut by_mission: Vec<&(&LiveOccluder, Vec3, bool, f64)> = eligible_filtered
            .iter()
            .copied()
            .filter(|(occ, _, _, _)| {
                !selected_occs
                    .iter()
                    .any(|(s, _, _, _)| s.ball_id == occ.ball_id)
            })
            .collect();
        by_mission.sort_by(|a, b| {
            let ca = dist(state.pos, a.1) + dist(a.1, goal);
            let cb = dist(state.pos, b.1) + dist(b.1, goal);
            ca.total_cmp(&cb)
        });
        selected_occs.extend(by_mission.into_iter().take(10));
    }
    let mut shade_targets: Vec<(String, Vec3, bool, bool, bool)> = selected_occs
        .into_iter()
        .map(|(occ, pt, in_kz, _)| {
            let is_active_harvest = state
                .active_harvest_ball_id
                .as_deref()
                .is_some_and(|id| id == occ.ball_id);
            let place = state.way_into_shade(*pt, Some(occ));
            let polluted = *in_kz
                || (player_hazard && cold_open_space)
                || used_recent_rock(&occ.ball_id)
                || near_active_player(place, hunter_clear_m)
                || near_raider(place, RAIDER_COMPANY_RANGE_M);
            (
                occ.ball_id.clone(),
                place,
                false,
                polluted,
                occ.despawnable || is_active_harvest,
            )
        })
        .collect();

    // In cold open space (e.g. 10-86 K cold space) under ANY hostile
    // threat (player OR NPC raider Company), add fixed off-axis empty-space getaway points
    // anchored to `threat_origin` (or `state.pos` if unknown) so the ship always has a certified
    // Leap 100-250 km clear instead of falling back to `Hold` beside the raider (2026-12-20
    // round479/round480 regression).
    let mut cold_space_added = false;
    if any_hostile_evade && cold_open_space {
        let tp = threat_origin.unwrap_or(state.pos);
        let sun_axis = normalize(sub(tp, state.sun_pos)).unwrap_or([1.0, 0.0, 0.0]);
        let ref_up = if sun_axis[1].abs() < 0.9 {
            [0.0, 1.0, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let cross = |a: Vec3, b: Vec3| -> Vec3 {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let u = normalize(cross(sun_axis, ref_up)).unwrap_or([0.0, 1.0, 0.0]);
        let v = normalize(cross(sun_axis, u)).unwrap_or([0.0, 0.0, 1.0]);
        let away = normalize(sub(state.pos, tp));
        let mut dirs: Vec<Vec3> = Vec::with_capacity(5);
        if let Some(a) = away {
            dirs.push(a);
        }
        dirs.extend([u, scale(u, -1.0), v, scale(v, -1.0)]);
        let distances: &[f64] = if state.threats.npc_fire_only {
            &[100_000.0, COLD_SPACE_ESCAPE_DISTANCE_M, COLD_SPACE_ESCAPE_FAR_M]
        } else {
            &[COLD_SPACE_ESCAPE_DISTANCE_M, COLD_SPACE_ESCAPE_FAR_M]
        };
        for &dist_m in distances {
            for (idx, &d) in dirs.iter().enumerate() {
                let pt = add(tp, scale(d, dist_m));
                let blocked = point_in_kill_zone(pt, &state.kill_zones)
                    || point_in_hazard_zone(pt, &state.hazard_zones)
                    || near_active_player(pt, hunter_clear_m)
                    || near_raider(pt, RAIDER_COMPANY_RANGE_M);
                if !blocked {
                    shade_targets.push((
                        format!("cold-space:{:.0}km-{idx}", dist_m * 0.001),
                        pt,
                        false,
                        false,
                        false,
                    ));
                    cold_space_added = true;
                }
            }
        }
    }

    // Add deep-shadow standoff points 30-50 km down each permanent large occluder's own anti-sun
    // ray (verified live at 40 km behind DistantRock = 2.7 K on 2026-12-18 20:24) so the ship
    // always has cover clear of players camping right behind a rock. Skipped for rocks already
    // used for a recent escape, skipped when an off-axis cold-space getaway is available, skipped
    // after a failed shade in this system, and strictly verified against EVERY star in `suns` so
    // binary-star systems (e.g. BinarySystem) never emit sunlit `:deep30km` points.
    if !cold_space_added && state.failed_shades_in_system == 0 {
        let standoffs: [f64; 3] = if player_hazard {
            [50_000.0, 40_000.0, 30_000.0]
        } else {
            [30_000.0, 40_000.0, 50_000.0]
        };
        let deep_margin = state.ship_radius_m * 0.5;
        for (occ, pt, _, _) in occluders.iter().take(occluder_limit) {
            if occ.despawnable || occ.radius_m < 100.0 || used_recent_rock(&occ.ball_id) {
                continue;
            }
            let near_sun = state.nearest_sun(occ.pos);
            let Some(anti_sun) = normalize(sub(occ.pos, near_sun)) else {
                continue;
            };
            for standoff_m in standoffs {
                let deep_pt = add(*pt, scale(anti_sun, standoff_m));
                let dark_all_suns = suns
                    .iter()
                    .all(|&s| sphere_occludes_star(occ.pos, occ.radius_m, deep_pt, s, deep_margin));
                if !dark_all_suns {
                    continue;
                }
                let deep_polluted = point_in_kill_zone(deep_pt, &state.kill_zones)
                    || point_in_hazard_zone(deep_pt, &state.hazard_zones)
                    || near_active_player(deep_pt, hunter_clear_m)
                    || near_raider(deep_pt, RAIDER_COMPANY_RANGE_M);
                let clears_active_fire = !state.threats.under_active_fire
                    || state
                        .threats
                        .attacker_pos
                        .is_none_or(|ap| dist(deep_pt, ap) >= hunter_clear_m);
                if !deep_polluted && clears_active_fire {
                    shade_targets.push((
                        format!("{}:deep{:.0}km", occ.ball_id, standoff_m * 0.001),
                        deep_pt,
                        false,
                        false,
                        false,
                    ));
                    break;
                }
            }
        }
    }

    // Always include verified Atlas shades (including long/deep shadows far from players).
    // Previously gating on `clean_permanent_live_count < 2 || mission_goal.is_some()` hid a
    // reachable 129 km Atlas shade when a mission dropped at HotSite with distant 188-205 km live
    // rocks cached, stranding TestShipB in 672.8 K sunlight (2026-12-20 23:01 UTC).
    let clean_permanent_live_count = shade_targets.iter().filter(|t| !t.3 && !t.4).count();
    {
        let mut atlas_sorted: Vec<(Vec3, bool, f64)> = state
            .atlas_shades
            .iter()
            .map(|&pt| {
                let pt = state.way_into_shade(pt, None);
                let polluted = point_in_kill_zone(pt, &state.kill_zones)
                    || point_in_hazard_zone(pt, &state.hazard_zones)
                    || near_active_player(pt, hunter_clear_m)
                    || near_raider(pt, RAIDER_COMPANY_RANGE_M);
                (pt, polluted, dist(state.rests(), pt))
            })
            .collect();
        if player_hazard {
            // Under player danger, keep up to 12 reachable shades (clean first, farthest first
            // within rough capacitor reach, plus nearest clean fallback if cap is low).
            let cap_reach_m = (state.cap_mj / state.ship_params.leap_cap_drain_mw.max(0.5))
                * state.ship_params.leap_speed_mps.max(200.0)
                * 1.25;
            atlas_sorted.sort_by(|a, b| {
                let a_in = a.2 <= cap_reach_m;
                let b_in = b.2 <= cap_reach_m;
                a.1.cmp(&b.1)
                    .then_with(|| b_in.cmp(&a_in))
                    .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(Ordering::Equal))
            });
            for (i, (pt, polluted, _)) in atlas_sorted.into_iter().take(12).enumerate() {
                shade_targets.push((format!("atlas:{i}"), pt, true, polluted, false));
            }
        } else if let Some(goal) = mission_goal {
            atlas_sorted.sort_by(|a, b| {
                let ca = a.2 + dist(a.0, goal);
                let cb = b.2 + dist(b.0, goal);
                a.1.cmp(&b.1)
                    .then_with(|| ca.partial_cmp(&cb).unwrap_or(Ordering::Equal))
            });
            for (i, (pt, polluted, _)) in atlas_sorted.into_iter().take(4).enumerate() {
                if !polluted || clean_permanent_live_count < 2 {
                    shade_targets.push((format!("atlas:{i}"), pt, true, polluted, false));
                }
            }
        } else {
            atlas_sorted.sort_by(|a, b| {
                a.1.cmp(&b.1)
                    .then_with(|| a.2.partial_cmp(&b.2).unwrap_or(Ordering::Equal))
            });
            for (i, (pt, polluted, _)) in atlas_sorted.into_iter().take(4).enumerate() {
                if !polluted || clean_permanent_live_count < 2 {
                    shade_targets.push((format!("atlas:{i}"), pt, true, polluted, false));
                }
            }
        }
    }

    // (after a cast the known shades can be 10^12 m off: the rollout steps through the flight second by
    // second, and on 2026-12-19 that froze the controller at the Stargate until it was killed)
    shade_targets.retain(|target| {
        dist(state.pos, target.1) <= SHADE_SEARCH_M
            && !state.gives_no_shade(target.1)
            && (!state.strain_active() || point_clears_rift_strain(target.1, state))
    });
    for (id, pt, from_atlas, in_kz, despawnable) in &shade_targets {
        let d = dist(state.rests(), *pt);
        primitives.push(BackupPrimitive::Shade {
            occluder_ball_id: id.clone(),
            point: *pt,
            use_leap: d >= BACKUP_LEAP_MIN_DISTANCE_M,
            from_atlas_fallback: *from_atlas,
            in_kill_zone: *in_kz,
            despawnable: *despawnable,
            undock_first,
        });
    }

    // Away(threat) -> Shade(k) whenever active fire, known hostile, Strain, or Corruption exists.
    let need_away = state.threats.under_active_fire
        || state.threats.known_hostile_evade
        || state.strain_active()
        || state.corruption_active();
    // The way out into the open, for when none of those that lead on into shade does.
    let mut open_way = None;
    if need_away {
        // When escaping Strain, push >= 105 km clear of EVERY known Rift / Crude Rift object
        // (deposit and Rift centre). Otherwise escape straight along the away vector or nose.
        let escape_point = if state.strain_active() {
            strain_escape_point(state, cal)
        } else {
            let away_dir = threat_origin
                .and_then(|tp| normalize(sub(state.pos, tp)))
                .or_else(|| state.forward.and_then(normalize))
                .unwrap_or([1.0, 0.0, 0.0]);
            add(state.pos, scale(away_dir, cal.away_escape_distance_m))
        };
        // Pair with up to 3 nearest clean shades far from threat (checking ALL shade targets,
        // including deep-shadow standoffs and Atlas long shadows, not just the 3 nearest rocks).
        let mut paired = 0usize;
        for (id, pt, _, in_kz, _) in &shade_targets {
            if *in_kz {
                continue;
            }
            let far_from_threat = threat_origin
                .map(|tp| dist(*pt, tp) >= 35_000.0)
                .unwrap_or(true);
            let clears_strain = !state.strain_active() || point_clears_rift_strain(*pt, state);
            if far_from_threat && clears_strain {
                primitives.push(BackupPrimitive::AwayThenShade {
                    escape_point,
                    shade_occluder_id: Some(id.clone()),
                    shade_point: *pt,
                    in_kill_zone: false,
                    undock_first,
                });
                paired += 1;
                if paired >= 3 {
                    break;
                }
            }
        }
        let into_the_open = BackupPrimitive::AwayThenShade {
            escape_point,
            shade_occluder_id: None,
            shade_point: escape_point,
            in_kill_zone: point_in_kill_zone(escape_point, &state.kill_zones),
            undock_first,
        };
        if paired == 0 {
            primitives.push(into_the_open);
        } else {
            open_way = Some(into_the_open);
        }
    }

    let can_salve = state.thermal_salves > 0 && state.salve_immune_s < 5.0;

    let ways = |prim: BackupPrimitive| {
        let mut plans = Vec::with_capacity(2);
        let unwrapped = simulate_backup(state, prim.clone(), false, cal);
        if !need_away && !unwrapped.outcome.certified && state.external_k >= state.overheat_at_k {
            plans.extend(on_salves(state, &prim, cal));
        }
        let needs_salve_wrap = can_salve && !unwrapped.outcome.certified;
        plans.push(unwrapped);
        if needs_salve_wrap {
            plans.push(simulate_backup(state, prim, true, cal));
        }
        plans
    };
    let mut plans: Vec<BackupPlan> = primitives.into_iter().flat_map(ways).collect();
    // (a ship that has to leap out of reach first flies none that does not)
    let is_flown = |plan: &BackupPlan| {
        !state.threats.leap_first || matches!(plan.primitive, BackupPrimitive::AwayThenShade { .. })
    };
    if let Some(open_way) = open_way.filter(|_| !plans.iter().any(|p| is_flown(p) && p.outcome.certified)) {
        plans.extend(ways(open_way));
    }

    if player_hazard {
        // Under player danger (Company or Hit by a player), prefer survival, zero injuries, low
        // hull loss, clean separation (>= 60 km from all recent contacts and never reusing a rock
        // from the last 15 min), fewer salves, farthest reachable distance band (25 km bands),
        // and pure departure align time (`depart_s`, NOT arrival `time_to_safe_s`) so we launch
        // along the ship's nose instead of wasting a 10+ s U-turn for a few extra km.
        let origin = threat_origin.unwrap_or(state.pos);
        let escape_dist = |p: &BackupPlan| -> f64 {
            match &p.primitive {
                BackupPrimitive::Hold => 0.0,
                BackupPrimitive::Shade { point, .. } => dist(*point, origin),
                BackupPrimitive::AwayThenShade { shade_point, .. } => dist(*shade_point, origin),
            }
        };
        let dist_band = |p: &BackupPlan| -> i64 { (escape_dist(p) / 25_000.0).floor() as i64 };
        let depart_s = |p: &BackupPlan| -> f64 {
            match &p.primitive {
                BackupPrimitive::Hold => 0.0,
                BackupPrimitive::Shade { point, .. } => estimate_align_seconds(state, *point),
                BackupPrimitive::AwayThenShade { escape_point, .. } => {
                    estimate_align_seconds(state, *escape_point)
                }
            }
        };
        plans.sort_by(|a, b| {
            let oa = &a.outcome;
            let ob = &b.outcome;
            ob.survived_to_safe
                .cmp(&oa.survived_to_safe)
                .then_with(|| {
                    if !oa.survived_to_safe && !ob.survived_to_safe {
                        f64_cmp_asc(ob.survival_time_s, oa.survival_time_s)
                            .then_with(|| (!ob.is_hold).cmp(&(!oa.is_hold)))
                    } else {
                        Ordering::Equal
                    }
                })
                .then_with(|| f64_cmp_desc(ob.new_shell_injuries, oa.new_shell_injuries))
                .then_with(|| f64_cmp_desc(ob.hull_lost_frac, oa.hull_lost_frac))
                .then_with(|| (!ob.in_kill_zone).cmp(&(!oa.in_kill_zone)))
                .then_with(|| oa.salves_used.cmp(&ob.salves_used))
                .then_with(|| dist_band(b).cmp(&dist_band(a)))
                .then_with(|| f64_cmp_desc(depart_s(b), depart_s(a)))
                .then_with(|| f64_cmp_asc(escape_dist(b), escape_dist(a)))
        });
    } else if let Some(goal) = mission_goal {
        // Non-threat escape with an active mission goal: keep every hard safety tier first
        // (survival, zero injuries, hull loss, certification, clean cover outside kill zones,
        // fewer salves), then rank equal-safety targets by time to safety plus remaining travel
        // time to `goal` (taking the on-the-way shade over flying backwards).
        let v_progress = (state
            .ship_params
            .leap_speed_mps
            .max(state.ship_params.cruise_speed_mps)
            * 0.8)
            .max(100.0);
        let mission_cost_s = |p: &BackupPlan| -> f64 {
            let end = backup_end_point(p, state.pos);
            let atlas_bias_s = if p.outcome.from_atlas_fallback {
                10.0
            } else {
                0.0
            };
            p.outcome.time_to_safe_s + dist(end, goal) / v_progress + atlas_bias_s
        };
        plans.sort_by(|a, b| {
            let oa = &a.outcome;
            let ob = &b.outcome;
            ob.survived_to_safe
                .cmp(&oa.survived_to_safe)
                .then_with(|| {
                    if !oa.survived_to_safe && !ob.survived_to_safe {
                        f64_cmp_asc(ob.survival_time_s, oa.survival_time_s)
                            .then_with(|| (!ob.is_hold).cmp(&(!oa.is_hold)))
                    } else {
                        Ordering::Equal
                    }
                })
                .then_with(|| f64_cmp_desc(ob.new_shell_injuries, oa.new_shell_injuries))
                .then_with(|| f64_cmp_desc(ob.hull_lost_frac, oa.hull_lost_frac))
                .then_with(|| ob.certified.cmp(&oa.certified))
                .then_with(|| (!ob.in_kill_zone).cmp(&(!oa.in_kill_zone)))
                .then_with(|| oa.salves_used.cmp(&ob.salves_used))
                .then_with(|| f64_cmp_desc(mission_cost_s(b), mission_cost_s(a)))
                .then_with(|| (!ob.from_atlas_fallback).cmp(&(!oa.from_atlas_fallback)))
                .then_with(|| f64_cmp_desc(ob.time_to_safe_s, oa.time_to_safe_s))
        });
    } else {
        plans.sort_by(|a, b| b.outcome.cmp_better(&a.outcome));
    }
    plans
}

/// Checks the N-1 despawnable occluder rule (N-1 rule):
/// Scoped STRICTLY to proposer certification (never blocking emergency rescue).
/// If `best` relies on a despawnable occluder (wreck, container, or active `harvest` target),
/// requires a second distinct certified backup plan not using that same occluder.
fn passes_n_minus_1_rule(plans: &[BackupPlan]) -> bool {
    let Some(best) = plans.first() else {
        return false;
    };
    if !best.outcome.certified {
        return false;
    }
    let despawn_id = match &best.primitive {
        BackupPrimitive::Shade {
            occluder_ball_id,
            despawnable: true,
            ..
        } => Some(occluder_ball_id.as_str()),
        _ => None,
    };
    let Some(dep_id) = despawn_id else {
        return true;
    };
    plans.iter().skip(1).any(|p| {
        if !p.outcome.certified {
            return false;
        }
        match &p.primitive {
            BackupPrimitive::Shade {
                occluder_ball_id, ..
            } => occluder_ball_id != dep_id,
            BackupPrimitive::AwayThenShade {
                shade_occluder_id, ..
            } => shade_occluder_id.as_deref() != Some(dep_id),
            BackupPrimitive::Hold => false,
        }
    })
}

/// Projects `WorldState` forward across the commit window of `action` so we can verify
/// whether a certified backup still exists afterward.
fn project_after_commit(
    state: &WorldState,
    action: &ProposedAction,
    cal: &SafetyCalibration,
) -> Result<(WorldState, bool), String> {
    let mut next = state.clone();
    let mut sim = SimState::from_world(state, cal, false);
    let dps = active_combat_dps(state, cal);

    match action {
        ProposedAction::PreemptibleStep { target_pos } => {
            if let Some(tp) = target_pos {
                if point_in_kill_zone(*tp, &state.kill_zones) {
                    return Err("goal target sits inside a 25 km player-kill zone".to_owned());
                }
                if point_in_hazard_zone(*tp, &state.hazard_zones) {
                    return Err("goal target sits inside a static hazard zone".to_owned());
                }
                if point_in_sunlit_empty_zone(*tp, &state.sunlit_empty_zones) {
                    return Err("goal target is recorded sunlit-empty with no cover within 20 km".to_owned());
                }
            }
            let (heat_off, cap_net_mw, fuel_rate) = if state.leaping {
                (
                    cal.leap_heat_offset_k,
                    -state.ship_params.leap_cap_drain_mw,
                    state.ship_params.leap_fuel_rate_per_s,
                )
            } else if state.speed_mps > cal.rest_speed_mps {
                (cal.sublight_heat_offset_k, 0.0, 0.0)
            } else {
                (cal.idle_heat_offset_k, 0.0, 0.0)
            };
            sim.step_segment(
                cal.commit_jitter_s,
                state.external_k,
                heat_off,
                cap_net_mw,
                dps,
                fuel_rate,
                cal,
            );
            // It slows down meanwhile, and comes to rest where it would have before.
            let slowed = (-cal.commit_jitter_s / state.ship_params.tau_s()).exp();
            next.vel = scale(state.vel, slowed);
            next.pos = sub(state.rests(), scale(next.vel, state.ship_params.tau_s()));
            if sim.peak_internal_k >= MAX_SAFE_LEAP_INTERNAL_K {
                next.internal_k = sim.internal_k;
                next.heat_grace = sim.heat_grace;
                next.heat_triggered = sim.heat_triggered;
                next.salve_immune_s = sim.salve_immune_s;
                next.shell_points = sim.shell_points;
                next.hull_hp = sim.hull_hp;
                next.cap_mj = sim.cap_mj.max(0.0);
                next.fuel_kg = sim.fuel_kg;
                return Ok((next, false));
            }
        }
        ProposedAction::StartMining {
            target_ball_id,
            target_pos,
        } => {
            if let Some(tp) = target_pos {
                if !state.nearby_players.is_empty() {
                    let v = check_beam_corridor(state.pos, *tp, None, &state.nearby_players);
                    if !v.clear {
                        return Err(v.reason);
                    }
                } else if let Some(d) = state.threats.nearest_player_m
                    && d < BEAM_FIRE_PLAYER_MASK_M
                {
                    return Err(format!(
                        "beam fire blocked: unresolved player ship at {:.0} m (< 5,000 m fallback mask)",
                        d
                    ));
                }
                if point_in_kill_zone(*tp, &state.kill_zones) {
                    return Err("mining target sits inside a 25 km player-kill zone".to_owned());
                }
                if point_in_hazard_zone(*tp, &state.hazard_zones) {
                    return Err("mining target sits inside a static hazard zone".to_owned());
                }
            } else if let Some(d) = state.threats.nearest_player_m
                && d < BEAM_FIRE_PLAYER_MASK_M
            {
                return Err(format!(
                    "beam fire blocked: player ship at {:.0} m (< 5,000 m fallback mask, no aim point)",
                    d
                ));
            }
            next.active_harvest_ball_id = Some(target_ball_id.clone());
            // Beam adds heat over the commit jitter window.
            sim.step_segment(
                cal.commit_jitter_s,
                state.external_k,
                cal.sublight_heat_offset_k + 30.0,
                0.0,
                dps,
                0.0,
                cal,
            );
        }
        ProposedAction::AimMining {
            target_ball_id,
            prev_aim_pos,
            new_aim_pos,
        } => {
            if !state.nearby_players.is_empty() {
                let v = check_beam_corridor(
                    state.pos,
                    *new_aim_pos,
                    Some(*prev_aim_pos),
                    &state.nearby_players,
                );
                if !v.clear {
                    return Err(v.reason);
                }
            } else if let Some(d) = state.threats.nearest_player_m
                && d < BEAM_FIRE_PLAYER_MASK_M
            {
                return Err(format!(
                    "beam slew blocked: unresolved player ship at {:.0} m (< 5,000 m fallback mask)",
                    d
                ));
            }
            next.active_harvest_ball_id = Some(target_ball_id.clone());
            sim.step_segment(
                cal.commit_jitter_s,
                state.external_k,
                cal.sublight_heat_offset_k + 30.0,
                0.0,
                dps,
                0.0,
                cal,
            );
        }
        ProposedAction::EngageLeap {
            target_pos,
            target_in_shade,
            ..
        } => {
            if point_in_kill_zone(*target_pos, &state.kill_zones) {
                return Err("Leap destination sits inside a 25 km player-kill zone".to_owned());
            }
            if point_in_hazard_zone(*target_pos, &state.hazard_zones) {
                return Err("Leap destination sits inside a static hazard zone".to_owned());
            }
            if !*target_in_shade && point_in_sunlit_empty_zone(*target_pos, &state.sunlit_empty_zones)
            {
                return Err(
                    "Leap destination is recorded sunlit-empty with no cover within 20 km"
                        .to_owned(),
                );
            }
            let d = dist(state.pos, *target_pos);
            let leg = simulate_leap_leg(&state.ship_params, d, 1_500.0, 0.8, false);
            // Proposer-only escape capacitor reserve (E4: NEVER applied to emergency backups).
            let escape_reserve = escape_leap_cap_reserve_mj(&state.ship_params);
            let cap_after_leap = state.cap_mj - leg.cap_used_mj;
            if cap_after_leap < escape_reserve {
                return Err(format!(
                    "Leap capacitor shortfall: {:.1} MJ left after {:.0} km leg (< {:.1} MJ escape reserve)",
                    cap_after_leap,
                    d / 1_000.0,
                    escape_reserve
                ));
            }
            if state.fuel_kg < leg.fuel_used_units {
                return Err(format!(
                    "Leap fuel shortfall: {:.1} kg < {:.1} kg required",
                    state.fuel_kg, leg.fuel_used_units
                ));
            }
            // Simulate entire committed Leap + coast + landing crawl, consuming onboard Thermal
            // Salves if needed so zero-salve sunlit legs fail while salved legs (e.g. Observed flight's
            // 268 km Slingshot -> Ingot with 5 salves) pass without double-counting spent salves.
            let crawl_s = 1_500.0 / state.ship_params.cruise_speed_mps.max(20.0);
            let mut salves_left = state.thermal_salves;
            let step_salved = |sim: &mut SimState,
                               salves_left: &mut u32,
                               dur_s: f64,
                               heat_off: f64,
                               cap_net: f64,
                               seg_dps: f64,
                               fuel_rate: f64| {
                if dur_s <= 0.0 {
                    return;
                }
                let chunks = (dur_s / 10.0).ceil().max(1.0) as usize;
                let dt = dur_s / (chunks as f64);
                for _ in 0..chunks {
                    if sim.heat_grace > 0.70 && sim.salve_immune_s < 5.0 && *salves_left > 0 {
                        *salves_left -= 1;
                        sim.salve_immune_s = cal.salve_immune_s;
                    }
                    sim.step_segment(
                        dt,
                        state.sunlit_external_k,
                        heat_off,
                        cap_net,
                        seg_dps,
                        fuel_rate,
                        cal,
                    );
                }
            };
            step_salved(
                &mut sim,
                &mut salves_left,
                leg.hold_s,
                cal.leap_heat_offset_k,
                -state.ship_params.leap_cap_drain_mw,
                dps,
                state.ship_params.leap_fuel_rate_per_s,
            );
            step_salved(
                &mut sim,
                &mut salves_left,
                leg.decel_s + crawl_s,
                cal.sublight_heat_offset_k,
                0.0,
                0.0,
                0.0,
            );
            next.pos = *target_pos;
            next.speed_mps = 0.0;
            next.vel = [0.0, 0.0, 0.0];
            next.leaping = false;
            next.thermal_salves = salves_left;
            next.external_k = if *target_in_shade {
                SHADOW_TEMP_K
            } else {
                state.sunlit_external_k
            };
        }
        ProposedAction::CastCommit {
            target_pos,
            landing_spread_m,
            nearest_atlas_cover_m,
            second_atlas_cover_m,
            dest_external_k,
        } => {
            if let Some(tp) = target_pos {
                if point_in_kill_zone(*tp, &state.kill_zones) {
                    return Err("cast destination sits inside a 25 km player-kill zone".to_owned());
                }
                if point_in_hazard_zone(*tp, &state.hazard_zones) {
                    return Err("cast destination sits inside a static hazard zone".to_owned());
                }
                // (with salves a caster may go there: the way out is the next cast, ready some 20 s later)
                if point_in_sunlit_empty_zone(*tp, &state.sunlit_empty_zones) && !salves_carry(state, cal) {
                    return Err(
                        "cast destination is recorded sunlit-empty with no cover within 20 km"
                            .to_owned(),
                    );
                }
            }
            // Blind-arrival budget: assume nearest remembered occluder is gone (use second cover
            // plus landing_spread_m; if unknown, require a conservative 300 km escape Leap budget).
            let cover_dist_m = second_atlas_cover_m
                .or(*nearest_atlas_cover_m)
                .unwrap_or(200_000.0)
                + landing_spread_m.max(0.0);
            let leg = simulate_leap_leg(&state.ship_params, cover_dist_m, 1_500.0, 0.8, false);
            let escape_reserve = escape_leap_cap_reserve_mj(&state.ship_params);
            let cap_after_escape = state.cap_mj - leg.cap_used_mj;
            if *dest_external_k >= state.overheat_at_k && cap_after_escape < escape_reserve * 0.5 {
                return Err(format!(
                    "blind-arrival cast cap shortfall: {:.0} km worst-case shade Leap (spread {:.0} km) leaves {:.1} MJ",
                    cover_dist_m / 1_000.0,
                    landing_spread_m / 1_000.0,
                    cap_after_escape
                ));
            }
            // Also verify thermal exposure across that blind-arrival escape leg using onboard salves.
            let mut arrival_sim = SimState::from_world(state, cal, false);
            let mut salves_left = state.thermal_salves;
            let crawl_s = 1_500.0 / state.ship_params.cruise_speed_mps.max(20.0);
            let total_s = leg.total_flight_s + crawl_s;
            let chunks = (total_s / 10.0).ceil().max(1.0) as usize;
            let dt = total_s / (chunks as f64);
            for _ in 0..chunks {
                if arrival_sim.heat_grace > 0.70 && arrival_sim.salve_immune_s < 5.0 && salves_left > 0
                {
                    salves_left -= 1;
                    arrival_sim.salve_immune_s = cal.salve_immune_s;
                }
                arrival_sim.step_segment(
                    dt,
                    *dest_external_k,
                    cal.leap_heat_offset_k,
                    -state.ship_params.leap_cap_drain_mw,
                    0.0,
                    state.ship_params.leap_fuel_rate_per_s,
                    cal,
                );
            }
            // (a ship in the sun with no shade to reach only gets hotter by staying: on 2026-12-19 this
            // check held one at an empty place, at a salve a minute)
            let stranded = || {
                state.external_k >= state.overheat_at_k
                    && state.thermal_salves > 0
                    && !enumerate_backups(state, cal).iter().any(|plan| plan.outcome.survived_to_safe)
            };
            if (!arrival_sim.alive
                || (!state.heat_triggered && arrival_sim.peak_heat_grace >= 1.0 - cal.grace_margin)
                || arrival_sim.peak_internal_k >= cal.critical_temp_ceiling_k)
                && !stranded()
            {
                return Err(format!(
                    "blind-arrival cast thermal budget exceeded (peak grace {:.2}, salves {})",
                    arrival_sim.peak_heat_grace, state.thermal_salves
                ));
            }
            // Cast arrival is verified; reflect post-cast state cleanly.
            next.external_k = SHADOW_TEMP_K;
            next.internal_k = arrival_sim.internal_k;
            next.heat_grace = arrival_sim.heat_grace;
            next.heat_triggered = arrival_sim.heat_triggered;
            next.cap_mj = cap_after_escape.max(0.0);
            return Ok((next, true));
        }
        ProposedAction::Jump => {
            sim.step_segment(15.0, state.external_k, cal.idle_heat_offset_k, 0.0, dps, 0.0, cal);
        }
    }

    next.internal_k = sim.internal_k;
    next.heat_grace = sim.heat_grace;
    next.heat_triggered = sim.heat_triggered;
    next.salve_immune_s = sim.salve_immune_s;
    next.shell_points = sim.shell_points;
    next.hull_hp = sim.hull_hp;
    next.cap_mj = sim.cap_mj.max(0.0);
    next.fuel_kg = sim.fuel_kg;
    let commit_ok = sim.alive
        && sim.min_cap_mj >= 0.0
        && sim.peak_internal_k < cal.critical_temp_ceiling_k
        && (state.heat_triggered || sim.peak_heat_grace < 1.0 - cal.grace_margin);
    Ok((next, commit_ok))
}

/// Salves with which the ship may be in sunlight without a certified way to shade: some 11 minutes.
const SALVES_TO_EXPLORE: u32 = 8;
/// Default shell injuries up to which it may (AGENTS.md: heal first above 30).
const SHELL_TO_EXPLORE: f64 = 30.0;
/// Fresh-shell ceiling under which an explicit step `min_salves: 0` is honored (e.g. a cold-start
/// HotSite sortie to fetch the first C-Salt and corpse before any salves exist).
const ZERO_SALVE_MAX_SHELL: f64 = 10.0;
/// Hard cap for step-requested `max_shell` under `salves_carry` when carrying >= 8 salves.
const SALVES_MAX_EXPLORE_SHELL: f64 = 85.0;

/// Whether salves alone keep the ship safe while it looks for shade. After a server restart no shade is
/// known anywhere: on 2026-12-19 every Leap was refused with 25 salves aboard.
fn salves_carry(state: &WorldState, cal: &SafetyCalibration) -> bool {
    let shell_cap = state
        .max_salve_shell
        .map_or(SHELL_TO_EXPLORE, |cap| cap.clamp(SHELL_TO_EXPLORE, SALVES_MAX_EXPLORE_SHELL));
    let min_salves = if state.shell_points < ZERO_SALVE_MAX_SHELL
        && state.min_salves_explore == Some(0)
    {
        0
    } else if state.shell_points <= SHELL_TO_EXPLORE {
        state
            .min_salves_explore
            .map_or(SALVES_TO_EXPLORE, |n| n.clamp(1, SALVES_TO_EXPLORE))
    } else {
        SALVES_TO_EXPLORE
    };
    let effective_salves = state.thermal_salves + u32::from(state.heat_immune || state.salve_immune_s > 0.0);
    effective_salves >= min_salves
        && state.shell_points <= shell_cap
        && !state.heat_triggered
        && state.heat_grace < 1.0 - cal.grace_margin
        && !state.threats.under_active_fire
        && !state.threats.known_hostile_evade
        && !state.strain_active()
        && !state.corruption_active()
}

/// Picks the best non-`Hold` escape plan from `backups` when the ship is already exposed outside
/// shade: prefers certified/survivable clean cover first, then any clean non-`Hold` shade so the
/// guard never stands still in sunlight even when low capacitor requires recharging toward shade.
fn best_non_hold_escape(backups: &[BackupPlan]) -> Option<BackupPlan> {
    backups
        .iter()
        .find(|b| {
            !matches!(b.primitive, BackupPrimitive::Hold)
                && (b.outcome.certified || b.outcome.survived_to_safe)
                && !b.outcome.in_kill_zone
        })
        .or_else(|| {
            backups
                .iter()
                .find(|b| !matches!(b.primitive, BackupPrimitive::Hold) && !b.outcome.in_kill_zone)
        })
        .or_else(|| {
            backups
                .iter()
                .find(|b| !matches!(b.primitive, BackupPrimitive::Hold))
        })
        .cloned()
}

/// Core Predictive Safety Filter entrypoint called on every telemetry tick and `Gate` check.
pub fn evaluate_safety_filter(
    state: &WorldState,
    action: &ProposedAction,
    cal: &SafetyCalibration,
) -> SafetyDecision {
    let current_backups = enumerate_backups(state, cal);
    let best_current = current_backups.first().cloned();

    // Immediate reactive preemption on active fire, Strain, or Corruption.
    let strain_or_corruption = state.strain_active() || state.corruption_active();
    let hard_immediate_threat = state.threats.under_active_fire || strain_or_corruption;
    if hard_immediate_threat
        && let Some(backup) = best_current
    {
        let reason = if strain_or_corruption && !state.threats.under_active_fire {
            "active Strain/Corruption hazard detected: executing best escape backup".to_owned()
        } else {
            "active threat/hazard detected: executing best escape backup".to_owned()
        };
        return SafetyDecision::PreemptForBackup {
            backup,
            can_resume_when_rested: true,
            reason,
        };
    }

    // Someone the ship has to leave does nothing yet. It leaves by a way that does it no harm, when there is
    // one. Players who could kill it before it got away from their first hit it leaves also when the sunlight
    // on the way injures it, since heat kills only when the injuries fill the shell. Otherwise it holds in
    // shade until it is cool or under fire.
    if state.threats.known_hostile_evade {
        let in_shade_now =
            state.external_k + cal.idle_heat_offset_k + state.thermal_residual_k < state.overheat_at_k;
        let could_be_killed = state.threats.leap_first;
        // Every way begins with the Leap out of their reach.
        let leaps_out = could_be_killed && close_armed_attacker_needs_leap_first(state, false);
        let mut ways_out = current_backups.iter().filter(|b| match b.primitive {
            BackupPrimitive::Hold => false,
            BackupPrimitive::Shade { .. } => !leaps_out,
            BackupPrimitive::AwayThenShade { .. } => true,
        });
        let clean_escape = ways_out.clone().find(|b| {
            b.outcome.certified && b.outcome.new_shell_injuries <= 0.01 && !state.heat_triggered
        });
        let survivable = |b: &&BackupPlan| could_be_killed && b.outcome.survived_to_safe;
        if let Some(escape) = clean_escape.or_else(|| ways_out.find(survivable)).cloned() {
            return SafetyDecision::PreemptForBackup {
                backup: escape,
                can_resume_when_rested: true,
                reason: "someone to leave is near: escaping by the way that harms the ship least".to_owned(),
            };
        }
        if in_shade_now
            && let Some(hold) = current_backups
                .iter()
                .find(|b| matches!(b.primitive, BackupPrimitive::Hold))
                .cloned()
        {
            return SafetyDecision::PreemptForBackup {
                backup: hold,
                can_resume_when_rested: true,
                reason: "someone to leave is near: holding in shade, because every way out would harm the ship more"
                    .to_owned(),
            };
        }
        if let Some(backup) = best_current {
            return SafetyDecision::PreemptForBackup {
                backup,
                can_resume_when_rested: true,
                reason: "known hostile nearby in sunlight: executing best shade/escape backup"
                    .to_owned(),
            };
        }
    }

    // Project state across the proposed action's commit window.
    let (post_state, commit_ok) = match project_after_commit(state, action, cal) {
        Ok(res) => res,
        Err(reason) => {
            // Re-test from rested state to distinguish temporary low-cap/heat vs infeasible plan.
            let rested = rested_world_state(state);
            let rested_ok = matches!(project_after_commit(&rested, action, cal), Ok((_, true)));
            if rested_ok
                && let Some(backup) = if is_in_safe_set(state, cal) {
                    best_current.clone()
                } else {
                    best_non_hold_escape(&current_backups).or_else(|| best_current.clone())
                }
            {
                return SafetyDecision::PreemptForBackup {
                    backup,
                    can_resume_when_rested: true,
                    reason: format!("{reason}; resting in backup first"),
                };
            }
            return SafetyDecision::RejectInfeasible {
                best_backup: if is_in_safe_set(state, cal) {
                    None
                } else {
                    best_non_hold_escape(&current_backups).or(best_current)
                },
                reason,
            };
        }
    };

    // For CastCommit, blind-arrival certification already verified escape cover; check post-state.
    if matches!(action, ProposedAction::CastCommit { .. })
        && commit_ok
        && let Some(backup) = best_current
    {
        return SafetyDecision::Allow {
            best_backup: backup,
            reason: "cast blind-arrival budget certified".to_owned(),
        };
    }

    let post_backups = enumerate_backups(&post_state, cal);
    let post_certified = commit_ok
        && post_backups.first().is_some_and(|b| b.outcome.certified)
        && passes_n_minus_1_rule(&post_backups);

    if post_certified {
        return SafetyDecision::Allow {
            best_backup: post_backups[0].clone(),
            reason: "certified: feasible backup exists after commit window".to_owned(),
        };
    }

    // No shade known, but salves to look for some (AGENTS.md: unknown light only with 5 or more).
    // When a step explicitly sets `min_salves` (only honored at shell <= 30), `commit_ok` already
    // proved the ship finishes the committed leg without heat injury using its onboard salves, so
    // check `salves_carry(state, cal)` against the pre-leg salve stock plus clean post-leg state.
    let salves_ok = salves_carry(&post_state, cal)
        || (state.min_salves_explore.is_some()
            && salves_carry(state, cal)
            && !post_state.heat_triggered
            && post_state.heat_grace < 1.0 - cal.grace_margin
            && post_state.shell_points <= SHELL_TO_EXPLORE);
    if commit_ok && salves_ok {
        return SafetyDecision::Allow {
            // (a resting ship flies this one: with Hold here it drifted in the sun on 2026-12-19, spending
            // salves, 27 km from a Pitch)
            best_backup: post_backups
                .iter()
                .find(|b| !matches!(b.primitive, BackupPrimitive::Hold) && b.outcome.survived_to_safe)
                .cloned()
                .unwrap_or_else(|| simulate_backup(&post_state, BackupPrimitive::Hold, false, cal)),
            reason: "no shade certified: carried by salves".to_owned(),
        };
    }

    // Veto-not-plan: re-test the proposed action from a rested state (full cap, zero grace).
    let rested = rested_world_state(state);
    let mut rested_fail_detail: Option<String> = None;
    let rested_certified = match project_after_commit(&rested, action, cal) {
        Ok((r_post, true)) => {
            let r_backups = enumerate_backups(&r_post, cal);
            let best_ok = r_backups.first().is_some_and(|b| b.outcome.certified);
            let n1_ok = passes_n_minus_1_rule(&r_backups);
            if !(best_ok && n1_ok) {
                rested_fail_detail = Some(describe_uncertified_state(
                    &r_post,
                    true,
                    &r_backups,
                    n1_ok,
                    cal,
                ));
            }
            best_ok && n1_ok
        }
        Ok((r_post, false)) => {
            let r_backups = enumerate_backups(&r_post, cal);
            rested_fail_detail = Some(describe_uncertified_state(
                &r_post,
                false,
                &r_backups,
                passes_n_minus_1_rule(&r_backups),
                cal,
            ));
            false
        }
        Err(err) => {
            rested_fail_detail = Some(err);
            false
        }
    };

    if rested_certified
        && let Some(backup) = if is_in_safe_set(state, cal) {
            best_current.clone()
        } else {
            best_non_hold_escape(&current_backups).or_else(|| best_current.clone())
        }
    {
        return SafetyDecision::PreemptForBackup {
            backup,
            can_resume_when_rested: true,
            reason: "post-commit backup uncertified from current vitals; resting in backup"
                .to_owned(),
        };
    }

    let detail = rested_fail_detail.unwrap_or_else(|| {
        describe_uncertified_state(
            &post_state,
            commit_ok,
            &post_backups,
            passes_n_minus_1_rule(&post_backups),
            cal,
        )
    });

    SafetyDecision::RejectInfeasible {
        best_backup: if is_in_safe_set(state, cal) {
            None
        } else {
            best_non_hold_escape(&current_backups).or(best_current)
        },
        reason: format!(
            "proposed action uncertified even from rested state: {detail} (replan required)"
        ),
    }
}

fn describe_uncertified_state(
    post_state: &WorldState,
    commit_ok: bool,
    backups: &[BackupPlan],
    n_minus_1_ok: bool,
    cal: &SafetyCalibration,
) -> String {
    let mut parts = Vec::new();
    if !commit_ok {
        parts.push(format!(
            "commit_ok=false (temp={:.0} K, heat_grace={:.2}, heat_triggered={}, shell={:.1}/{:.1}, hull={:.0})",
            post_state.internal_k,
            post_state.heat_grace,
            post_state.heat_triggered,
            post_state.shell_points,
            post_state.shell_points_cap,
            post_state.hull_hp
        ));
    }
    let min_salves = post_state
        .min_salves_explore
        .unwrap_or(SALVES_TO_EXPLORE);
    parts.push(format!(
        "external={:.0} K, occluders={}, thermal_salves={} (need {} to carry sunlit space), shell={:.1}",
        post_state.external_k,
        post_state.occluders.len(),
        post_state.thermal_salves,
        min_salves,
        post_state.shell_points
    ));
    if let Some(best) = backups.first() {
        let o = &best.outcome;
        parts.push(format!(
            "best_backup={:?}(certified={}, survived={}, in_kill_zone={}, peak_temp={:.0} K, peak_grace={:.2}, new_injuries={:.1}, end_cap={:.0} MJ)",
            best.primitive,
            o.certified,
            o.survived_to_safe,
            o.in_kill_zone,
            o.peak_internal_k,
            o.peak_heat_grace,
            o.new_shell_injuries,
            o.end_cap_mj
        ));
    } else {
        parts.push("no backup candidates".to_owned());
    }
    if !n_minus_1_ok {
        parts.push(format!(
            "n-1 cover rule failed (grace_margin={:.2})",
            cal.grace_margin
        ));
    }
    parts.join("; ")
}

/// Resume predicate (R6): a preempted step resumes as soon as the pending action certifies
/// from the current state (no arbitrary 0.15 heat grace threshold).
pub fn should_resume_pending(
    state: &WorldState,
    pending_action: &ProposedAction,
    cal: &SafetyCalibration,
) -> bool {
    matches!(
        evaluate_safety_filter(state, pending_action, cal),
        SafetyDecision::Allow { .. }
    )
}

/// Per-step risk envelope, read exclusively by `chain`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct RiskEnvelope {
    /// Close Contacts 2 (`Hit`) and 3 (`Company`) for NPC ships ONLY while `world.hull_hp > hull_floor`.
    /// Never absorbs player fire or known hostile players.
    pub hull_floor: Option<f64>,
    /// When true (set for `wreck_round`, which handles the 15 to 40 km passive raider band by
    /// skipping the contested wreck and moving on), the outer safety chain only opens `Company`
    /// for NPC raiders at the 15 km hard floor (`STRONG_RAIDER_HARD_RANGE_M`). Locks, hits, and
    /// strong raiders within 15 km always trigger immediate cast-away.
    #[serde(default)]
    pub raider_15km_guard_only: bool,
    /// When true (set for `kite_drill` targeting Frail raiders), passive Frail Mycena proximity
    /// within 15 km does not open Contact 3 (`Company`) while `world.hull_hp > WEAK_RAIDER_HULL_FLOOR`
    /// (1,900 HP). Any target lock (`targeting_me`), hit, player, non-Frail raider (Dowser,
    /// Scrivener, Caird, etc.), or hull <= 1,900 still triggers immediate escape.
    #[serde(default)]
    pub allow_frail_company: bool,
    /// Maximum number of stationary non-hostile players tolerated within 25 km (`None` = no count
    /// limit; `Some(n)` = open Contact 3 if more than `n` players are within 25 km or any moves).
    pub parked_ok: Option<usize>,
    /// Optional per-step shell-injury ceiling for `salves_carry` (`WorldState::max_salve_shell`).
    pub max_shell: Option<f64>,
    /// Optional per-step minimum effective Thermal Salves for `salves_carry` (honored down to 1
    /// while `shell_points <= 30.0`; `None` preserves default 8).
    #[serde(default)]
    pub min_salves: Option<u32>,
}

/// The five contacts of the flight controller's safety chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SafetyContact {
    Heat,
    Hit,
    Company,
    StrainAndCorruption,
    Cover,
}

impl SafetyContact {
    /// After Contact 2 (`Hit`) or Contact 3 (`Company`) the active mission is dropped rather than
    /// resumed so the ship does not fly back into an attacker or hostile crowd.
    pub fn drops_mission(self) -> bool {
        matches!(self, Self::Hit | Self::Company)
    }
}

/// Result of evaluating the safety chain on one `(WorldState, RiskEnvelope)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ChainState {
    Closed {
        best_backup: BackupPlan,
        reason: String,
    },
    Open {
        contact: SafetyContact,
        /// `None` for Contact 5 (`Cover`, no feasible escape left: stay put and alarm).
        plan: Option<BackupPlan>,
        reason: String,
    },
}

impl ChainState {
    pub fn is_closed(&self) -> bool {
        matches!(self, Self::Closed { .. })
    }
}

impl RiskEnvelope {
    /// Whether the fire or lock the ship is under is absorbed by the step's envelope.
    /// Always false since 2026-12-20 (shale455 + zero-damage kiting rule): any lock
    /// (`targeting_me`), attack (`attacking_me`), combat hit, or hull damage rise ALWAYS breaks
    /// off at once. `allow_frail_company` and `hull_floor` only affect passive Contact 3 (`Company`).
    pub fn absorbs_fire(&self, _world: &WorldState) -> bool {
        false
    }
}

/// Pure safety chain: evaluates all five
/// contacts against `world` and `envelope`, keeping `evaluate_safety_filter` underneath.
///
/// - Contact 1 (`Heat`): filter forecast of grace, internal temp, and shell (docked or not).
/// - Contact 2 (`Hit`): combat `game_message`, `hull_low`, `hull_critical`, `attacked_by`,
///   `locked_by`, `attacking_me`, `targeting_me`, or `hull_damage` rising between polls.
///   Never suppressed by `hull_floor`: any lock or hit ends the step and casts away.
/// - Contact 3 (`Company`): known hostile player, NPC raider within its effective range (15 km
///   hard floor for every strong raider even with `hull_floor`; `hull_floor` relaxes only 15-40 km;
///   Frail Mycena uses 15 km when hull > 1,900), or `parked_ok` player count / moving player <= 25 km.
/// - Contact 4 (`StrainAndCorruption`): Rift Strain or Feral Corruption hazard.
/// - Contact 5 (`Cover`): no feasible escape left -> `plan: None` (stay put and alarm).
pub fn chain(
    world: &WorldState,
    envelope: &RiskEnvelope,
    cal: &SafetyCalibration,
) -> ChainState {
    let above_hull_floor = envelope.raider_15km_guard_only
        || envelope.hull_floor.is_some_and(|floor| world.hull_hp > floor);
    let npc_fire_absorbed = envelope.absorbs_fire(world);

    // Contact 2: Hit (combat event, attacking_me, targeting_me, or hull_damage rise between polls).
    let hit_active = world.threats.under_active_fire
        || world.threats.attacking_me
        || world.threats.targeting_me
        || world.threats.hull_damage_rose;
    if hit_active && !npc_fire_absorbed {
        let mut threat_world = world.clone();
        threat_world.threats.under_active_fire = true;
        let plan = plan_from_decision(evaluate_safety_filter(
            &threat_world,
            &ProposedAction::PreemptibleStep { target_pos: None },
            cal,
        ));
        let reason = if world.threats.hull_damage_rose {
            "it has taken damage".to_owned()
        } else if world.threats.attacking_me {
            "a ship attacks it".to_owned()
        } else if world.threats.targeting_me {
            "a ship has locked on to it".to_owned()
        } else {
            "it is under fire".to_owned()
        };
        return ChainState::Open {
            contact: SafetyContact::Hit,
            plan,
            reason,
        };
    }

    // Contact 3: Company (known hostile player, NPC raider within its effective company range,
    // or player crowd / moving player within 25 km when `parked_ok` is set).
    if world.threats.known_hostile_evade {
        let plan = plan_from_decision(evaluate_safety_filter(
            world,
            &ProposedAction::PreemptibleStep { target_pos: None },
            cal,
        ));
        let who = if world.threats.npc_fire_only { "raider" } else { "player" };
        return ChainState::Open {
            contact: SafetyContact::Company,
            plan,
            reason: format!("a {who} the ship has to leave is near"),
        };
    }
    // For `wreck_round` (`raider_15km_guard_only`), a lone passive weak raider (e.g. one Frail
    // Mycena at 9-10 km) while hull > 1,900 and without any lock/hit must NOT drop the round:
    // `wreck_round` skips the contested wreck and keeps looting (2026-12-20 round479/round480).
    let lone_weak_raider_in_wreck_round = envelope.raider_15km_guard_only
        && world.hull_hp > WEAK_RAIDER_HULL_FLOOR
        && !world.nearby_raiders.is_empty()
        && {
            let within_15: Vec<&NearbyRaider> = world
                .nearby_raiders
                .iter()
                .filter(|r| r.distance_m <= STRONG_RAIDER_HARD_RANGE_M)
                .collect();
            within_15.len() == 1 && is_weak_raider(&within_15[0].name)
        };
    let ignore_weak_for_drill =
        envelope.allow_frail_company && world.hull_hp > WEAK_RAIDER_HULL_FLOOR;
    if !lone_weak_raider_in_wreck_round
        && let Some((raider_d, limit_m, raider_pos, raider_name)) =
            triggering_company_raider_filtered(world, above_hull_floor, ignore_weak_for_drill)
    {
        let mut raider_world = world.clone();
        raider_world.threats.known_hostile_evade = true;
        raider_world.threats.npc_fire_only = true;
        if raider_world.threats.known_hostile_pos.is_none() {
            raider_world.threats.known_hostile_pos = raider_pos.or_else(|| {
                world
                    .nearby_raiders
                    .iter()
                    .min_by(|a, b| a.distance_m.total_cmp(&b.distance_m))
                    .and_then(|r| r.pos)
            });
        }
        let plan = plan_from_decision(evaluate_safety_filter(
            &raider_world,
            &ProposedAction::PreemptibleStep { target_pos: None },
            cal,
        ));
        return ChainState::Open {
            contact: SafetyContact::Company,
            plan,
            reason: format!(
                "{raider_name} at {:.1} km (<= {:.0} km company range)",
                raider_d * 0.001,
                limit_m * 0.001
            ),
        };
    }
    if let Some(limit) = envelope.parked_ok {
        let close_players: Vec<&NearbyPlayer> = world
            .nearby_players
            .iter()
            .filter(|p| dist(p.pos, world.pos) <= PLAYER_COMPANY_RANGE_M)
            .collect();
        let moving = close_players
            .iter()
            .find(|p| p.speed_mps > PLAYER_MOVING_SPEED_MPS);
        if moving.is_some() || close_players.len() > limit {
            let mut crowd_world = world.clone();
            crowd_world.threats.known_hostile_evade = true;
            if crowd_world.threats.known_hostile_pos.is_none() {
                crowd_world.threats.known_hostile_pos = moving
                    .copied()
                    .or_else(|| close_players.first().copied())
                    .map(|p| p.pos);
            }
            let plan = plan_from_decision(evaluate_safety_filter(
                &crowd_world,
                &ProposedAction::PreemptibleStep { target_pos: None },
                cal,
            ));
            let reason = if let Some(m) = moving {
                format!(
                    "player {} moving at {:.1} m/s within 25 km",
                    m.name, m.speed_mps
                )
            } else {
                format!(
                    "{} players within 25 km (exceeds parked_ok={limit})",
                    close_players.len()
                )
            };
            return ChainState::Open {
                contact: SafetyContact::Company,
                plan,
                reason,
            };
        }
    }

    // Extreme external heat (> 800 K) with internal > 500 K: open Heat immediately without
    // waiting for heat_grace so the ship casts away before internal temperature passes the
    // 800 K cast limit (2026-12-20 12:35 UTC: 924 K Stone Cluster hit 753 K inside).
    if world.external_k > EXTREME_HEAT_EXTERNAL_K && world.internal_k > EXTREME_HEAT_CAST_INTERNAL_K {
        let mut hot_world = world.clone();
        hot_world.heat_grace = hot_world.heat_grace.max(0.8);
        let plan = plan_from_decision(evaluate_safety_filter(
            &hot_world,
            &ProposedAction::PreemptibleStep { target_pos: None },
            cal,
        ));
        return ChainState::Open {
            contact: SafetyContact::Heat,
            plan,
            reason: format!(
                "extreme heat ({:.0} K outside > {:.0} K, {:.0} K inside > {:.0} K): cast away before 800 K cast limit",
                world.external_k,
                EXTREME_HEAT_EXTERNAL_K,
                world.internal_k,
                EXTREME_HEAT_CAST_INTERNAL_K
            ),
        };
    }

    // Contacts 1 (Heat), 4 (Strain/Corruption), and 5 (Cover) via `evaluate_safety_filter`.
    let mut eval_world = world.clone();
    eval_world.max_salve_shell = envelope.max_shell;
    eval_world.min_salves_explore = envelope.min_salves;
    if npc_fire_absorbed {
        eval_world.threats.under_active_fire = false;
        eval_world.threats.observed_dps = 0.0;
    }
    match evaluate_safety_filter(
        &eval_world,
        &ProposedAction::PreemptibleStep { target_pos: None },
        cal,
    ) {
        SafetyDecision::Allow {
            best_backup,
            reason,
        } => ChainState::Closed {
            best_backup,
            reason,
        },
        SafetyDecision::PreemptForBackup { backup, reason, .. } => {
            let rl = reason.to_ascii_lowercase();
            let contact = if (world.strain_active() || world.corruption_active())
                && (rl.contains("strain") || rl.contains("corruption") || rl.contains("hazard"))
            {
                SafetyContact::StrainAndCorruption
            } else {
                SafetyContact::Heat
            };
            ChainState::Open {
                contact,
                plan: Some(backup),
                reason,
            }
        }
        SafetyDecision::RejectInfeasible {
            best_backup,
            reason,
        } => {
            // Once the ship is outside shade, ALWAYS fly the best non-Hold shade/escape backup
            // whatever `min_salves` and `max_shell` say (2026-12-20 20:24-20:34 UTC TestShipA
            // sunlit-escape and 23:01 UTC TestShipB HotSite regressions: never stand still in sunlight).
            let escape_plan = if !is_in_safe_set(&eval_world, cal) {
                best_backup
                    .filter(|p| !matches!(p.primitive, BackupPrimitive::Hold))
                    .or_else(|| best_non_hold_escape(&enumerate_backups(&eval_world, cal)))
            } else {
                None
            };
            ChainState::Open {
                contact: SafetyContact::Cover,
                plan: escape_plan,
                reason,
            }
        }
    }
}

fn plan_from_decision(decision: SafetyDecision) -> Option<BackupPlan> {
    match decision {
        SafetyDecision::Allow { best_backup, .. } => Some(best_backup),
        SafetyDecision::PreemptForBackup { backup, .. } => Some(backup),
        SafetyDecision::RejectInfeasible { best_backup, .. } => best_backup,
    }
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
mod tests {
    use super::*;

    fn rock(id: &str, pos: Vec3, radius_m: f64, despawnable: bool) -> LiveOccluder {
        LiveOccluder {
            ball_id: id.to_owned(),
            name: if despawnable {
                "Salvageable Wreckage".to_owned()
            } else {
                "Ingot".to_owned()
            },
            pos,
            radius_m,
            despawnable,
            is_decor: false,
            exact_shade_point: None,
        }
    }

    #[test]
    fn calibrated_injury_rate_matches_live_regimes() {
        let cal = SafetyCalibration::default();
        // Near 500 K: ~10.0 s/pt (live median 9.95 s/pt).
        let r500 = 1.0 / cal.injury_rate_pts_per_s(500.0, 500.0);
        assert!((r500 - 10.0).abs() < 0.1);
        // At 672.8 K sunlight equilibrium: ~5.1 s/pt (live Loss 6 was 5.85 s/pt; conservative!).
        let r673 = 1.0 / cal.injury_rate_pts_per_s(672.8, 500.0);
        assert!((4.5..5.9).contains(&r673), "got {r673}");
        // At 725 K (sunlight + Leap/beam): ~4.4 s/pt (live p50 5.43, p10 3.55).
        let r725 = 1.0 / cal.injury_rate_pts_per_s(725.0, 500.0);
        assert!((3.5..5.4).contains(&r725), "got {r725}");
    }

    #[test]
    fn sunlit_dock_is_not_in_safe_set_and_triggers_undock_to_shade() {
        // Verified at Access Dock (observed telemetry): docked ship in sunlight heated to 568 K.
        let cal = SafetyCalibration::default();
        let mut st = WorldState::default();
        st.docked = true;
        st.external_k = 672.8;
        st.internal_k = 568.0;
        st.heat_grace = 0.75;
        st.thermal_salves = 0;
        st.sun_pos = [0.0, 0.0, -1.0e10];
        st.occluders.push(rock("ingot1", [20_000.0, 0.0, 0.0], 180.0, false));

        assert!(!is_in_safe_set(&st, &cal));
        assert!(!can_restart_or_stop(&st, &cal, false, false, true));

        let dec = evaluate_safety_filter(
            &st,
            &ProposedAction::PreemptibleStep { target_pos: None },
            &cal,
        );
        match dec {
            SafetyDecision::PreemptForBackup { backup, .. } => match backup.primitive {
                BackupPrimitive::Shade { undock_first, .. } => assert!(undock_first),
                other => panic!("expected Shade with undock_first, got {other:?}"),
            },
            other => panic!("expected PreemptForBackup from sunlit dock, got {other:?}"),
        }
    }

    #[test]
    fn kill_zones_rank_emergency_cover_instead_of_burning_in_open_sun() {
        // When every reachable occluder sits inside a kill zone, certain heat death
        // must NOT beat a hypothetical ambush.
        let cal = SafetyCalibration::default();
        let mut st = WorldState::default();
        st.external_k = 672.8;
        st.internal_k = 560.0;
        st.heat_grace = 0.75;
        st.thermal_salves = 0;
        st.sun_pos = [0.0, 0.0, -1.0e10];
        st.occluders.push(rock("spar_kz", [15_000.0, 0.0, 0.0], 120.0, false));
        st.kill_zones.push([15_000.0, 0.0, 0.0]);

        let backups = enumerate_backups(&st, &cal);
        let best = &backups[0];
        assert!(best.outcome.survived_to_safe);
        match &best.primitive {
            BackupPrimitive::Shade {
                occluder_ball_id,
                in_kill_zone,
                ..
            } => {
                assert_eq!(occluder_ball_id, "spar_kz");
                assert!(*in_kill_zone);
            }
            other => panic!("expected kill-zone Shade over open-sun Hold, got {other:?}"),
        }

        // Still hard-rejected as a nominal goal target!
        let nom = evaluate_safety_filter(
            &st,
            &ProposedAction::EngageLeap {
                target_pos: [15_000.0, 0.0, 0.0],
                target_ball_id: Some("spar_kz".to_owned()),
                target_in_shade: true,
            },
            &cal,
        );
        assert!(matches!(nom, SafetyDecision::RejectInfeasible { .. }));
    }

    #[test]
    fn under_heavy_fire_away_then_shade_beats_hold_in_shade() {
        // Under 260 DPS Cutting Laser fire while sitting in shade, survival-time
        // ranking must pick AwayThenShade over Hold instead of tying on death.
        let cal = SafetyCalibration::default();
        let mut st = WorldState::default();
        st.external_k = SHADOW_TEMP_K;
        st.internal_k = 45.0;
        st.sun_pos = [0.0, 0.0, -1.0e10];
        st.occluders.push(rock("near_rock", [500.0, 0.0, 0.0], 150.0, false));
        st.occluders.push(rock("far_rock", [90_000.0, 0.0, 0.0], 200.0, false));
        st.threats = ThreatSnapshot {
            under_active_fire: true,
            observed_dps: 260.0,
            attacker_pos: Some([-1_200.0, 0.0, 0.0]),
            ..Default::default()
        };

        let dec = evaluate_safety_filter(
            &st,
            &ProposedAction::PreemptibleStep { target_pos: None },
            &cal,
        );
        match dec {
            SafetyDecision::PreemptForBackup { backup, .. } => {
                // Must NEVER pick Hold in shade under fire: either direct Leap to far_rock
                // (90 km out of range) or AwayThenShade escapes cleanly.
                assert!(
                    !matches!(backup.primitive, BackupPrimitive::Hold),
                    "must never pick Hold in shade under 260 DPS fire"
                );
                assert!(backup.outcome.survived_to_safe);
            }
            other => panic!("expected PreemptForBackup under fire, got {other:?}"),
        }

        // Now remove far_rock and push DPS to 450 (lethal within 2.7 s if staying put, even
        // challenging an escape): an active Leap escape (AwayThenShade or deep-shadow Leap >= 35 km
        // from attacker) must win, and AwayThenShade must STILL strictly outrank Hold!
        st.occluders.retain(|o| o.ball_id == "near_rock");
        st.hull_hp = 1_200.0;
        st.threats.observed_dps = 450.0;
        let backups = enumerate_backups(&st, &cal);
        let attacker = st.threats.attacker_pos.unwrap();
        let top_is_active_escape = match &backups[0].primitive {
            BackupPrimitive::AwayThenShade { .. } => true,
            BackupPrimitive::Shade {
                point,
                use_leap: true,
                ..
            } => dist(*point, attacker) >= 35_000.0,
            _ => false,
        };
        assert!(
            top_is_active_escape,
            "expected active Leap escape (AwayThenShade or >=35 km deep-shadow Leap) to beat Hold under extreme 450 DPS fire, got {:?}",
            backups[0].primitive
        );
        let away_idx = backups
            .iter()
            .position(|b| matches!(b.primitive, BackupPrimitive::AwayThenShade { .. }))
            .expect("AwayThenShade must be enumerated");
        let hold_idx = backups
            .iter()
            .position(|b| matches!(b.primitive, BackupPrimitive::Hold))
            .expect("Hold must be enumerated");
        assert!(
            away_idx < hold_idx,
            "AwayThenShade (idx {away_idx}) must strictly outrank Hold (idx {hold_idx}) under 450 DPS fire"
        );
    }

    #[test]
    fn salvageable_wreckage_is_eligible_cover_and_small_debris_is_rejected() {
        // Salvageable Wreckage (radius 85 m) must NOT be filtered by name, while
        // 12 m debris / 14 m tank are rejected by `radius_m >= ship_radius_m + 5.0`.
        let cal = SafetyCalibration::default();
        let mut st = WorldState::default();
        st.ship_radius_m = 28.0;
        st.occluders.push(rock("wreck_big", [10_000.0, 0.0, 0.0], 85.0, true));
        st.occluders.push(rock("debris_12m", [2_000.0, 0.0, 0.0], 12.0, true));
        st.occluders.push(rock("tank_14m", [3_000.0, 0.0, 0.0], 14.0, true));

        let elig = eligible_occluders(&st, &cal);
        assert_eq!(elig.len(), 1);
        assert_eq!(elig[0].0.ball_id, "wreck_big");
    }

    #[test]
    fn emergency_backup_ignores_60mj_escape_reserve_when_dying_in_sun() {
        // Neon E4: a ship in sunlight with only 45 MJ must still Leap 30 km to shade even
        // though only ~15 MJ remains on arrival (< 60 MJ proposer escape reserve).
        let cal = SafetyCalibration::default();
        let mut st = WorldState::default();
        st.external_k = 672.8;
        st.internal_k = 520.0;
        st.heat_grace = 0.45;
        st.cap_mj = 45.0;
        st.ship_params.cap_mj = 45.0;
        st.sun_pos = [0.0, 0.0, -1.0e10];
        st.occluders.push(rock("close_shade", [30_000.0, 0.0, 0.0], 150.0, false));

        // Proposer Leap to the same point MUST be rejected/preempted due to escape reserve,
        // while emergency backup Shade MUST certify and succeed with end_cap_mj < 60 MJ.
        let backups = enumerate_backups(&st, &cal);
        assert!(backups[0].outcome.certified, "got {:?}", backups[0]);
        assert!(backups[0].outcome.end_cap_mj < 30.0);
        assert!(matches!(
            backups[0].primitive,
            BackupPrimitive::Shade { use_leap: true, .. }
        ));
    }

    #[test]
    fn beam_fire_mask_blocks_mining_with_player_within_5km() {
        // Fallback when 3D positions are not resolved: 5 km sphere mask still fails safe.
        let cal = SafetyCalibration::default();
        let mut st = WorldState::default();
        st.threats.nearest_player_m = Some(3_200.0);
        st.occluders.push(rock("rock1", [500.0, 0.0, 0.0], 150.0, false));

        let dec = evaluate_safety_filter(
            &st,
            &ProposedAction::StartMining {
                target_ball_id: "rock1".to_owned(),
                target_pos: Some([500.0, 0.0, 0.0]),
            },
            &cal,
        );
        assert!(matches!(dec, SafetyDecision::RejectInfeasible { .. }));
    }

    #[test]
    fn deterministic_beam_corridor_allows_parked_player_behind_and_blocks_in_line_moving_or_swept() {
        let cal = SafetyCalibration::default();
        let mk_player = |name: &str, pos: Vec3, speed: f64| NearbyPlayer {
            ball_id: format!("pl_{name}"),
            name: name.to_owned(),
            pos,
            radius_m: 30.0,
            speed_mps: speed,
        };

        // 1. A player parked 2.5 km BEHIND us while we mine a Pitch rock 800 m ahead -> CLEAR!
        let behind = mk_player("Miner", [-2_500.0, 0.0, 0.0], 0.0);
        let v1 = check_beam_corridor([0.0, 0.0, 0.0], [800.0, 0.0, 0.0], None, std::slice::from_ref(&behind));
        assert!(v1.clear, "parked player behind us must NOT block mining: {v1:?}");

        // 2. A player parked 1.2 km off to the side (> 280 m clearance) -> CLEAR!
        let beside = mk_player("Miner", [400.0, 1_200.0, 0.0], 0.0);
        assert!(check_beam_corridor([0.0, 0.0, 0.0], [800.0, 0.0, 0.0], None, &[beside]).clear);

        // 3. A player parked on the far side of the rock (1,200 m > 800 + 50 + 280 = 1,130 m) -> CLEAR!
        let beyond = mk_player("Miner", [1_200.0, 0.0, 0.0], 0.0);
        assert!(check_beam_corridor([0.0, 0.0, 0.0], [800.0, 0.0, 0.0], None, &[beyond]).clear);

        // 4. Player sitting 150 m lateral to the beam segment (< 280 m required) -> BLOCKED!
        let in_line = mk_player("PilotB", [400.0, 150.0, 0.0], 0.0);
        let v4 = check_beam_corridor([0.0, 0.0, 0.0], [800.0, 0.0, 0.0], None, &[in_line]);
        assert!(!v4.clear);
        assert_eq!(v4.blocking_player.as_deref(), Some("PilotB"));

        // 5. Moving player (100 m/s) 450 m lateral (< 30 + 300 + 250 = 580 m dynamic buffer) -> BLOCKED!
        let moving = mk_player("FastMiner", [400.0, 450.0, 0.0], 100.0);
        assert!(!check_beam_corridor([0.0, 0.0, 0.0], [800.0, 0.0, 0.0], None, &[moving]).clear);

        // 6. Swept wedge (AimMining slewing from +Y to -Y across a player parked at +X 600 m) -> BLOCKED!
        let in_wedge = mk_player("PilotB", [600.0, 0.0, 0.0], 0.0);
        let v6 = check_beam_corridor(
            [0.0, 0.0, 0.0],
            [600.0, -500.0, 0.0],
            Some([600.0, 500.0, 0.0]),
            &[in_wedge],
        );
        assert!(!v6.clear, "slewing live beam across a parked player must be blocked");

        // 8. Short-range distance-scaled margin (Observed flight Spar + PilotA fixture, 2026-12-18 22:10 UTC):
        //    Spar centre at [100000, 0, 0], PilotA (radius 52 m, speed 0)
        //    parked 209 m away at [100168, -124, -19].
        //    Side-on cut from 300 m needs 52 + clamp(0.35*300, 120, 250) = 172 m (< 209 m) -> CLEAR!
        //    In-line cut toward PilotA has 209 - 50 = 159 m (< 172 m) -> BLOCKED!
        //    Moving PilotA (30 m/s) -> 52 + 90 + 120 = 262 m (> 209 m) -> BLOCKED!
        //    Long-range 2.7 km shot retains full 250 m static margin (52 + 250 = 302 m).
        let spar = [100_000.0, 0.0, 0.0];
        let pilot_a_pos = [100_168.0, -124.0, -19.0];
        let pilot_a = NearbyPlayer {
            ball_id: "pilot-a".to_owned(),
            name: "PilotA".to_owned(),
            pos: pilot_a_pos,
            radius_m: 52.0,
            speed_mps: 0.0,
        };
        // Side-on firing spot 300 m orthogonal to spar->pilot_a vector (in +Z).
        let ship_side = [spar[0], spar[1], spar[2] + 300.0];
        let v_side = check_beam_corridor(ship_side, spar, None, std::slice::from_ref(&pilot_a));
        assert!(
            v_side.clear,
            "side-on 300 m cut with parked PilotA 209 m from Spar should clear: {v_side:?}"
        );
        assert!((v_side.required_clearance_m - 172.0).abs() < 1.0);
        // Swept small aim adjustment (25 m on rock) side-on also clears, while sweeping toward PilotA blocks.
        let v_sweep_ok = check_beam_corridor(
            ship_side,
            [spar[0], spar[1], spar[2] - 20.0],
            Some(spar),
            std::slice::from_ref(&pilot_a),
        );
        assert!(v_sweep_ok.clear, "small side-on sweep should clear: {v_sweep_ok:?}");
        // In-line shot (ship on opposite side of Spar from PilotA, shooting straight toward PilotA).
        let to_pilot_a = normalize(sub(pilot_a_pos, spar)).unwrap();
        let ship_inline = sub(spar, scale(to_pilot_a, 300.0));
        let v_inline = check_beam_corridor(ship_inline, spar, None, std::slice::from_ref(&pilot_a));
        assert!(!v_inline.clear, "shooting directly through Spar toward PilotA must block");
        // Moving PilotA (30 m/s) blocks even side-on.
        let mut pilot_a_moving = pilot_a.clone();
        pilot_a_moving.speed_mps = 30.0;
        assert!(
            !check_beam_corridor(ship_side, spar, None, &[pilot_a_moving]).clear,
            "moving PilotA (30 m/s) must block 300 m side-on cut"
        );
        // Long 2.7 km shot retains full 250 m static margin (52 + 250 = 302 m).
        let v_long = check_beam_corridor(
            [0.0, 0.0, 0.0],
            [2_700.0, 0.0, 0.0],
            None,
            &[NearbyPlayer {
                ball_id: "pilot-b".to_owned(),
                name: "PilotB".to_owned(),
                pos: [2_700.0, 290.0, 0.0],
                radius_m: 52.0,
                speed_mps: 0.0,
            }],
        );
        assert!(!v_long.clear && (v_long.required_clearance_m - 302.0).abs() < 1e-6);

        // 7. Full PSF integration: Pitch rock with a player parked 2.5 km behind us -> ALLOW!
        let mut st = WorldState::default();
        st.threats.nearest_player_m = Some(2_500.0);
        st.nearby_players = vec![behind];
        st.occluders.push(rock("pitch1", [800.0, 0.0, 0.0], 150.0, false));
        st.occluders.push(rock("ingot_backup", [50_000.0, 0.0, 0.0], 180.0, false));
        let dec = evaluate_safety_filter(
            &st,
            &ProposedAction::StartMining {
                target_ball_id: "pitch1".to_owned(),
                target_pos: Some([800.0, 0.0, 0.0]),
            },
            &cal,
        );
        assert!(
            matches!(dec, SafetyDecision::Allow { .. }),
            "expected PSF Allow when a player is parked 2.5 km behind us, got {dec:?}"
        );
    }

    #[test]
    fn n_minus_1_rule_requires_second_backup_when_cutting_sole_despawnable_cover() {
        // N-1 backup rule: harvesting the sole occluder in a 1-rock/1-wreck cluster requires
        // a second certified backup (e.g., reachable far Shade Leap).
        let cal = SafetyCalibration::default();
        let mut st = WorldState::default();
        st.external_k = 672.8;
        st.internal_k = 200.0;
        st.sun_pos = [0.0, 0.0, -1.0e10];
        st.occluders.push(rock("only_wreck", [500.0, 0.0, 0.0], 85.0, true));

        // With no second backup anywhere, starting to mine that sole wreck is rejected!
        let dec = evaluate_safety_filter(
            &st,
            &ProposedAction::StartMining {
                target_ball_id: "only_wreck".to_owned(),
                target_pos: Some([500.0, 0.0, 0.0]),
            },
            &cal,
        );
        assert!(matches!(dec, SafetyDecision::RejectInfeasible { .. }));

        // Add a second permanent rock 60 km away (reachable with cap): now N-1 passes!
        st.occluders.push(rock("backup_ingot", [60_000.0, 0.0, 0.0], 180.0, false));
        let dec2 = evaluate_safety_filter(
            &st,
            &ProposedAction::StartMining {
                target_ball_id: "only_wreck".to_owned(),
                target_pos: Some([500.0, 0.0, 0.0]),
            },
            &cal,
        );
        assert!(matches!(dec2, SafetyDecision::Allow { .. }));
    }

    #[test]
    fn restart_gate_ignores_idle_known_hostile() {
        // An idle known hostile in the system must not block deploys/restarts.
        let cal = SafetyCalibration::default();
        let mut st = WorldState::default();
        st.threats.known_hostile_evade = true;
        assert!(!is_in_safe_set(&st, &cal));
        assert!(can_restart_or_stop(&st, &cal, false, false, true));
        // But active fire DOES block restart!
        st.threats.under_active_fire = true;
        assert!(!can_restart_or_stop(&st, &cal, false, false, true));
    }

    #[test]
    fn pitch_four_neutral_miners_trigger_zero_evades_and_allow_step() {
        let cal = SafetyCalibration::default();
        let mut st = WorldState::default();
        st.external_k = SHADOW_TEMP_K;
        st.internal_k = 45.0;
        st.threats.nearest_player_m = Some(12_000.0); // neutral miners parked nearby, > 5 km
        st.occluders.push(rock("pitch_rock", [400.0, 0.0, 0.0], 160.0, false));

        let dec = evaluate_safety_filter(
            &st,
            &ProposedAction::PreemptibleStep { target_pos: None },
            &cal,
        );
        assert!(matches!(dec, SafetyDecision::Allow { .. }));
    }

    #[test]
    fn must_allow_195km_leg_with_5_salves_and_0_salve_75km_wreck_hop() {
        let cal = SafetyCalibration::default();
        let mut st = WorldState::default();
        st.external_k = SHADOW_TEMP_K;
        st.internal_k = 45.0;
        st.sun_pos = [0.0, 0.0, -1.0e10];
        st.occluders.push(rock("origin_rock", [500.0, 0.0, 0.0], 150.0, false));
        st.occluders.push(rock("dest_ingot", [195_900.0, 0.0, 0.0], 180.0, false));

        // 195.9 km leg with 5 salves on starter ship (257.2 MJ cap, ~195 km uses ~195 MJ -> wait:
        // on starter ship, 195.9 km uses ~190 MJ leaving ~67 MJ >= ~55 MJ escape reserve).
        let dec195 = evaluate_safety_filter(
            &st,
            &ProposedAction::EngageLeap {
                target_pos: [195_900.0, 0.0, 0.0],
                target_ball_id: Some("dest_ingot".to_owned()),
                target_in_shade: true,
            },
            &cal,
        );
        assert!(
            matches!(dec195, SafetyDecision::Allow { .. }),
            "expected 195.9 km leg with 5 salves to be allowed, got {dec195:?}"
        );

        // 0-salve 75 km hop to verified Salvageable Wreckage shade (with N-1 permanent rock at origin).
        st.thermal_salves = 0;
        st.occluders.push(rock("wreck_75km", [75_000.0, 0.0, 0.0], 85.0, true));
        let dec75 = evaluate_safety_filter(
            &st,
            &ProposedAction::EngageLeap {
                target_pos: [75_000.0, 0.0, 0.0],
                target_ball_id: Some("wreck_75km".to_owned()),
                target_in_shade: true,
            },
            &cal,
        );
        assert!(
            matches!(dec75, SafetyDecision::Allow { .. }),
            "expected 0-salve 75 km wreck hop to be allowed, got {dec75:?}"
        );
    }

    #[test]
    fn loss_regressions_psf_blocks_462km_cap_drop_and_life8_empty_cap_slingshot() {
        let cal = SafetyCalibration::default();
        let mut st = WorldState::default();
        st.sun_pos = [0.0, 0.0, -1.0e10];
        st.occluders.push(rock("origin", [500.0, 0.0, 0.0], 150.0, false));

        // 462 km Leap on starter cap (257.2 MJ): infeasible even from rested state!
        let dec462 = evaluate_safety_filter(
            &st,
            &ProposedAction::EngageLeap {
                target_pos: [462_000.0, 0.0, 0.0],
                target_ball_id: None,
                target_in_shade: true,
            },
            &cal,
        );
        assert!(matches!(dec462, SafetyDecision::RejectInfeasible { .. }));

        // Observed flight: Slingshot cast with low cap (40 MJ) into sunlit DistantSite where nearest
        // clean shade (Ingot) is 267 km away -> preempts to rest/recharge first!
        st.cap_mj = 40.0;
        st.ship_params.cap_mj = 40.0;
        let dec_sling = evaluate_safety_filter(
            &st,
            &ProposedAction::CastCommit {
                target_pos: None,
                landing_spread_m: 10_000.0,
                nearest_atlas_cover_m: Some(267_000.0),
                second_atlas_cover_m: Some(267_000.0),
                dest_external_k: 672.8,
            },
            &cal,
        );
        assert!(
            !matches!(dec_sling, SafetyDecision::Allow { .. }),
            "must refuse low-cap Slingshot cast into sunlit DistantSite"
        );
    }

    #[test]
    fn safety_chain_contacts_and_risk_envelope_behave_as_specified() {
        let cal = SafetyCalibration::default();
        let mut st = WorldState {
            observed_ms: 10_000,
            pos: [10_600.0, 0.0, 0.0],
            sun_pos: [0.0; 3],
            external_k: SHADOW_TEMP_K,
            internal_k: 45.0,
            hull_hp: 1_980.0,
            hull_max: 2_100.0,
            occluders: vec![rock("rock-1", [10_000.0, 0.0, 0.0], 300.0, false)],
            ..WorldState::default()
        };

        // Nominal in shade: Closed.
        assert!(chain(&st, &RiskEnvelope::default(), &cal).is_closed());

        // Contact 2: Player fire (npc_fire_only == false) NEVER closes even with hull_floor.
        st.threats.hull_damage_rose = true;
        st.threats.npc_fire_only = false;
        let floor_env = RiskEnvelope {
            hull_floor: Some(1_400.0),
            ..RiskEnvelope::default()
        };
        match chain(&st, &floor_env, &cal) {
            ChainState::Open { contact, plan, .. } => {
                assert_eq!(contact, SafetyContact::Hit);
                assert!(contact.drops_mission());
                assert!(plan.is_some());
            }
            other => panic!("player fire must open Hit even above hull_floor, got {other:?}"),
        }

        // Any hit or target lock NEVER closes even with hull_floor and npc_fire_only (2026-12-20 shale455).
        st.threats.npc_fire_only = true;
        st.threats.nearest_raider_m = Some(30_000.0);
        assert!(matches!(
            chain(&st, &floor_env, &cal),
            ChainState::Open { contact: SafetyContact::Hit, .. }
        ));

        // Passive NPC raider in the 15-40 km band IS relaxed by hull_floor when above floor.
        st.threats.hull_damage_rose = false;
        assert!(chain(&st, &floor_env, &cal).is_closed());

        // Passive strong NPC raider <= 15 km NEVER relaxes, even with hull_floor above floor.
        st.threats.nearest_raider_m = Some(14_500.0);
        assert!(matches!(
            chain(&st, &floor_env, &cal),
            ChainState::Open { contact: SafetyContact::Company, .. }
        ));

        // Once hull_hp drops to or below hull_floor, 15-40 km passive raider opens Company.
        st.threats.nearest_raider_m = Some(30_000.0);
        st.hull_hp = 1_350.0;
        assert!(matches!(
            chain(&st, &floor_env, &cal),
            ChainState::Open { contact: SafetyContact::Company, .. }
        ));

        // Contact 3: Company on NPC raider <= 40 km without hull_floor.
        st.hull_hp = 2_000.0;
        st.threats.hull_damage_rose = false;
        st.threats.npc_fire_only = false;
        assert!(matches!(
            chain(&st, &RiskEnvelope::default(), &cal),
            ChainState::Open { contact: SafetyContact::Company, .. }
        ));

        // Told to leave someone, it says whom.
        for (npc_fire_only, who) in [(true, "a raider"), (false, "a player")] {
            let mut told = st.clone();
            (told.threats.known_hostile_evade, told.threats.npc_fire_only) = (true, npc_fire_only);
            let state = chain(&told, &RiskEnvelope::default(), &cal);
            assert!(matches!(&state, ChainState::Open { reason, .. } if reason.starts_with(who)), "{state:?}");
        }

        // Contact 3: Company on parked_ok crowd or moving player within 25 km.
        st.threats.nearest_raider_m = None;
        st.nearby_players = vec![NearbyPlayer {
            ball_id: "p1".into(),
            name: "PilotA".into(),
            pos: [10_900.0, 0.0, 0.0],
            radius_m: 30.0,
            speed_mps: 0.0,
        }];
        let parked_one = RiskEnvelope {
            parked_ok: Some(1),
            ..RiskEnvelope::default()
        };
        assert!(chain(&st, &parked_one, &cal).is_closed());
        st.nearby_players[0].speed_mps = 20.0;
        assert!(matches!(
            chain(&st, &parked_one, &cal),
            ChainState::Open { contact: SafetyContact::Company, .. }
        ));
        st.nearby_players[0].speed_mps = 0.0;
        st.nearby_players.push(NearbyPlayer {
            ball_id: "p2".into(),
            name: "rciq".into(),
            pos: [11_000.0, 0.0, 0.0],
            radius_m: 30.0,
            speed_mps: 0.0,
        });
        assert!(matches!(
            chain(&st, &parked_one, &cal),
            ChainState::Open { contact: SafetyContact::Company, .. }
        ));

        // Injuries above max_shell alone open no contact.
        let shell_env = RiskEnvelope {
            max_shell: Some(30.0),
            ..RiskEnvelope::default()
        };
        st.nearby_players.clear();
        st.shell_points = 35.0;
        assert!(chain(&st, &shell_env, &cal).is_closed());

        // Contact 5: Cover (no feasible escape in sunlight with 0 occluders and 0 salves) -> plan = None.
        let mut doomed = WorldState {
            external_k: 672.8,
            internal_k: 650.0,
            heat_grace: 0.95,
            thermal_salves: 0,
            occluders: Vec::new(),
            atlas_shades: Vec::new(),
            ..WorldState::default()
        };
        doomed.ship_params.has_online_leap = false;
        match chain(&doomed, &RiskEnvelope::default(), &cal) {
            ChainState::Open { contact, plan, .. } => {
                assert_eq!(contact, SafetyContact::Cover);
                assert!(plan.is_none(), "Contact 5 Cover must return plan=None (stay put and alarm)");
            }
            other => panic!("expected Contact 5 Cover with plan=None, got {other:?}"),
        }

        // Regression (2026-12-20 20:24-20:34 UTC TestShipA sunlit-escape): sunlit at 680.9 K with
        // 0 salves and only 1 despawnable occluder fails N-1 Cover certification, so the mission
        // must drop (SafetyContact::Cover), AND the guard must still fly to that occluder's shade
        // instead of standing still in sunlight (plan=None) until the shell expires.
        let exposed_one_wreck = WorldState {
            pos: [0.0, 0.0, 0.0],
            sun_pos: [-1.0e10, 0.0, 0.0],
            external_k: 680.9,
            sunlit_external_k: 680.9,
            internal_k: 250.0,
            heat_grace: 0.0,
            thermal_salves: 0,
            occluders: vec![rock("wreck-1", [10_000.0, 0.0, 0.0], 350.0, true)],
            atlas_shades: Vec::new(),
            ..WorldState::default()
        };
        match chain(&exposed_one_wreck, &RiskEnvelope::default(), &cal) {
            ChainState::Open { contact, plan, .. } => {
                assert_eq!(contact, SafetyContact::Cover);
                let plan = plan.expect("sunlit Cover rejection with reachable shade must fly to shade");
                assert!(
                    matches!(plan.primitive, BackupPrimitive::Shade { ref occluder_ball_id, .. } if occluder_ball_id == "wreck-1"),
                    "expected Shade escape to wreck-1, got {:?}",
                    plan.primitive
                );
            }
            other => panic!("expected Contact 5 Cover with Shade plan, got {other:?}"),
        }

        // Step max_shell honors salves_carry up to 70 when carrying >= 8 salves, while keeping
        // 30 as the default and refusing > 70 or < 8 salves.
        let mut salved_51 = WorldState {
            pos: [0.0, 0.0, 0.0],
            sun_pos: [-1.0e10, 0.0, 0.0],
            external_k: 680.9,
            sunlit_external_k: 680.9,
            internal_k: 120.0,
            heat_grace: 0.0,
            shell_points: 51.0,
            thermal_salves: 10,
            occluders: Vec::new(),
            atlas_shades: Vec::new(),
            ..WorldState::default()
        };
        assert!(
            matches!(chain(&salved_51, &RiskEnvelope::default(), &cal), ChainState::Open { contact: SafetyContact::Cover, .. }),
            "default max_shell (30) must still reject shell 51 in sunlight without shade"
        );
        let env_80 = RiskEnvelope { max_shell: Some(80.0), ..RiskEnvelope::default() };
        assert!(
            chain(&salved_51, &env_80, &cal).is_closed(),
            "step max_shell=80 must allow shell 51 via salves_carry (clamped to 85) with >= 8 salves"
        );
        salved_51.thermal_salves = 7;
        assert!(
            matches!(chain(&salved_51, &env_80, &cal), ChainState::Open { contact: SafetyContact::Cover, .. }),
            "fewer than 8 salves must still reject"
        );
        salved_51.thermal_salves = 10;
        salved_51.shell_points = 73.0;
        assert!(
            chain(&salved_51, &env_80, &cal).is_closed(),
            "shell 73 must pass with max_shell=80 and >= 8 salves"
        );
        salved_51.shell_points = 86.0;
        let env_95 = RiskEnvelope { max_shell: Some(95.0), ..RiskEnvelope::default() };
        assert!(
            matches!(chain(&salved_51, &env_95, &cal), ChainState::Open { contact: SafetyContact::Cover, .. }),
            "shell above 85 hard cap must still reject even with max_shell=95"
        );
    }

    #[test]
    fn sublight_shade_crawl_charges_fire_only_within_weapon_range_of_attacker() {
        let cal = SafetyCalibration::default();
        let without_leap = LeapShipParams { has_online_leap: false, ..WorldState::default().ship_params };
        let far_rock = rock("bone", [0.0, 60_000.0, 0.0], 2_000.0, false);

        // 58 km from attacker_pos ([0,0,0]), crawling last ~4 km into shade at 62 km: zero crawl DPS.
        let far_state = WorldState {
            pos: [0.0, 58_000.0, 0.0],
            external_k: 24.0,
            sun_pos: [0.0, -1.0e10, 0.0],
            ship_params: without_leap.clone(),
            occluders: vec![far_rock],
            threats: ThreatSnapshot {
                under_active_fire: true,
                attacker_pos: Some([0.0; 3]),
                ..ThreatSnapshot::default()
            },
            ..WorldState::default()
        };
        let far_plan = enumerate_backups(&far_state, &cal)
            .into_iter()
            .find(|b| matches!(&b.primitive, BackupPrimitive::Shade { occluder_ball_id, .. } if occluder_ball_id == "bone"))
            .expect("bone shade candidate");
        assert!(far_plan.outcome.survived_to_safe, "58 km crawl away from shooter must survive: {far_plan:?}");
        assert_eq!(far_plan.outcome.hull_lost_frac, 0.0);

        // Crawl starting at 20 km from shooter into shade at 24 km (within 35 km weapon range): takes full DPS.
        let near_rock = rock("near", [0.0, 22_000.0, 0.0], 1_000.0, false);
        let near_state = WorldState {
            pos: [0.0, 20_000.0, 0.0],
            external_k: 24.0,
            sun_pos: [0.0, -1.0e10, 0.0],
            ship_params: without_leap.clone(),
            occluders: vec![near_rock],
            threats: ThreatSnapshot {
                under_active_fire: true,
                attacker_pos: Some([0.0; 3]),
                ..ThreatSnapshot::default()
            },
            ..WorldState::default()
        };
        let near_plan = enumerate_backups(&near_state, &cal)
            .into_iter()
            .find(|b| matches!(&b.primitive, BackupPrimitive::Shade { occluder_ball_id, .. } if occluder_ball_id == "near"))
            .expect("near shade candidate");
        assert!(!near_plan.outcome.survived_to_safe, "crawl inside weapon range must remain unsafe");
        assert!(near_plan.outcome.hull_lost_frac > 0.5);
    }

    #[test]
    fn row3_heat_contact_opens_during_sunlit_leap_and_at_1000k_ceiling() {
        let cal = SafetyCalibration::default();
        let cover = rock("ingot", [0.0, 20_000.0, 0.0], 400.0, false);

        // Sunlit Leap at grace 0.65 (no salves) opens Heat before injuries start.
        let mut leaping_hot = WorldState {
            pos: [0.0, 0.0, 0.0],
            external_k: 672.8,
            internal_k: 650.0,
            heat_grace: 0.65,
            leaping: true,
            speed_mps: 2_078.0,
            thermal_salves: 0,
            sun_pos: [0.0, -1.0e10, 0.0],
            occluders: vec![cover.clone()],
            ..WorldState::default()
        };
        assert!(
            matches!(
                chain(&leaping_hot, &RiskEnvelope::default(), &cal),
                ChainState::Open { contact: SafetyContact::Heat, plan: Some(_), .. }
            ),
            "sunlit Leap at grace 0.65 with 0 salves must open Heat"
        );

        // Even with salves and low grace, internal_k past 1,000 K (hard thermal ceiling) opens Heat.
        leaping_hot.heat_grace = 0.20;
        leaping_hot.internal_k = 1_010.0;
        leaping_hot.thermal_salves = 5;
        assert!(
            matches!(
                chain(&leaping_hot, &RiskEnvelope::default(), &cal),
                ChainState::Open { contact: SafetyContact::Heat, plan: Some(_), .. }
            ),
            "internal_k >= 1,000 K must open Heat even with salves"
        );
    }

    #[test]
    fn row4_strain_and_corruption_open_contact_and_respect_psyche_immune() {
        let cal = SafetyCalibration::default();
        let cover = rock("ingot", [0.0, 20_000.0, 0.0], 400.0, false);
        let base = WorldState {
            pos: [0.0, 0.0, 0.0],
            external_k: 2.7,
            internal_k: 50.0,
            sun_pos: [0.0, -1.0e10, 0.0],
            occluders: vec![cover],
            ..WorldState::default()
        };
        let raider = NearbyRaider {
            ball_id: "raider".into(),
            name: "Armilla".into(),
            distance_m: 50_000.0,
            attacking_me: true,
            targeting_me: true,
            pos: None,
        };
        let beside_it = WorldState { nearby_raiders: vec![raider], ..base.clone() };

        for (label, mutate) in [
            ("strain_grace", Box::new(|w: &mut WorldState| w.strain_grace = 0.3) as Box<dyn Fn(&mut WorldState)>),
            ("strain_triggered", Box::new(|w: &mut WorldState| w.strain_triggered = true)),
            ("corruption_armed", Box::new(|w: &mut WorldState| w.corruption_armed = true)),
            ("corruption_triggered", Box::new(|w: &mut WorldState| w.corruption_triggered = true)),
        ] {
            let mut st = beside_it.clone();
            mutate(&mut st);
            let res = chain(&st, &RiskEnvelope::default(), &cal);
            assert!(
                matches!(res, ChainState::Open { contact: SafetyContact::StrainAndCorruption, plan: Some(_), .. }),
                "{label} must open StrainAndCorruption with escape plan, got {res:?}"
            );
            // Corruption only drains once the raiders are left behind, but Strain comes from the place.
            st.nearby_raiders.clear();
            let is_closed = chain(&st, &RiskEnvelope::default(), &cal).is_closed();
            assert_eq!(is_closed, label.starts_with("corruption"), "{label} with nobody around");
        }

        // A change of system arms Strain as well, and takes it back within 8 s.
        let mut passing = base.clone();
        passing.strain_armed = true;
        passing.strain_grace = 0.17;
        assert!(chain(&passing, &RiskEnvelope::default(), &cal).is_closed());

        // Psyche Inoculation immunity suppresses Corruption without suppressing Strain.
        let mut immune = beside_it;
        immune.corruption_armed = true;
        immune.corruption_grace = 0.4;
        immune.corruption_immune = true;
        assert!(
            chain(&immune, &RiskEnvelope::default(), &cal).is_closed(),
            "Psyche-immune Corruption should keep chain closed"
        );
    }

    #[test]
    fn row9_kill_zone_and_watcher_hazard_refuse_nominal_leap_and_preemptible_fly_to() {
        let cal = SafetyCalibration::default();
        let kz = [100_000.0, 0.0, 0.0];
        let watcher = [0.0, 300_000.0, 0.0];
        let st = WorldState {
            pos: [0.0, 0.0, 0.0],
            external_k: 2.7,
            internal_k: 40.0,
            sun_pos: [-1.0e10, 0.0, 0.0],
            occluders: vec![rock("home", [-500.0, 0.0, 0.0], 400.0, false)],
            kill_zones: vec![kz],
            hazard_zones: vec![(watcher, 250_000.0)],
            ..WorldState::default()
        };

        // Nominal Leap into 25 km kill zone -> RejectInfeasible.
        let leap_kz = evaluate_safety_filter(
            &st,
            &ProposedAction::EngageLeap {
                target_pos: [110_000.0, 0.0, 0.0],
                target_ball_id: None,
                target_in_shade: true,
            },
            &cal,
        );
        assert!(matches!(leap_kz, SafetyDecision::RejectInfeasible { .. }), "got {leap_kz:?}");

        // Sublight fly_to (PreemptibleStep with target_pos) into 25 km kill zone -> RejectInfeasible.
        let fly_kz = evaluate_safety_filter(
            &st,
            &ProposedAction::PreemptibleStep {
                target_pos: Some([105_000.0, 0.0, 0.0]),
            },
            &cal,
        );
        assert!(matches!(fly_kz, SafetyDecision::RejectInfeasible { .. }), "got {fly_kz:?}");

        // Nominal Leap into 250 km Watcher hazard zone -> RejectInfeasible.
        let leap_watcher = evaluate_safety_filter(
            &st,
            &ProposedAction::EngageLeap {
                target_pos: [0.0, 150_000.0, 0.0],
                target_ball_id: None,
                target_in_shade: true,
            },
            &cal,
        );
        assert!(matches!(leap_watcher, SafetyDecision::RejectInfeasible { .. }), "got {leap_watcher:?}");
    }

    #[test]
    fn row10_leap_certification_includes_crawl_and_blocks_zero_salve_while_allowing_five_salve_leg() {
        let cal = SafetyCalibration::default();
        // Starter StarterStation ship (2,078 m/s Leap, 257.2 MJ cap) on a capacitor-feasible 180 km sunlit
        // leg (~87 s Leap + decel + 1.5 km crawl = ~112 s in 672.8 K sunlight):
        // 0 salves exceeds heat grace during the leg+crawl -> rejected; 5 salves -> allowed.
        let dest = [0.0, 180_000.0, 0.0];
        let ingot = rock("ingot", [0.0, 179_500.0, 0.0], 400.0, false);
        let mut st = WorldState {
            pos: [0.0, 0.0, 0.0],
            external_k: 672.8,
            sunlit_external_k: 672.8,
            internal_k: 550.0,
            heat_grace: 0.15,
            thermal_salves: 0,
            sun_pos: [0.0, -1.0e10, 0.0],
            occluders: vec![ingot],
            ..WorldState::default()
        };
        let action = ProposedAction::EngageLeap {
            target_pos: dest,
            target_ball_id: Some("ingot".to_owned()),
            target_in_shade: true,
        };
        // Lives 8 & 9: 0 salves on long sunlit starter Leap + 1.5 km crawl -> refused.
        let zero_salve = evaluate_safety_filter(&st, &action, &cal);
        assert!(
            !matches!(zero_salve, SafetyDecision::Allow { .. }),
            "0-salve 180 km sunlit starter Leap must not be allowed: {zero_salve:?}"
        );

        // Observed flight: 5 Thermal Salves on the same 180 km sunlit starter Leap into shade -> Allowed.
        st.thermal_salves = 5;
        let five_salve = evaluate_safety_filter(&st, &action, &cal);
        assert!(
            matches!(five_salve, SafetyDecision::Allow { .. }),
            "5-salve 180 km sunlit starter Leap into verified shade should be allowed: {five_salve:?}"
        );
    }

    #[test]
    fn row11_sunlit_empty_destination_refused_even_when_return_leap_is_feasible() {
        let cal = SafetyCalibration::default();
        let home_rock = rock("ingot", [0.0, 0.0, 0.0], 400.0, false);
        let stripped_field = [0.0, 96_000.0, 0.0];
        let mut st = WorldState {
            pos: [0.0, 500.0, 0.0],
            external_k: 2.7,
            sunlit_external_k: 672.8,
            internal_k: 45.0,
            sun_pos: [0.0, -1.0e10, 0.0],
            occluders: vec![home_rock],
            sunlit_empty_zones: vec![stripped_field],
            ..WorldState::default()
        };
        // Even with fast Twin Boosters (where a return Leap to Ingot is thermally trivial),
        // leaping to a known sunlit-empty trap must be rejected.
        st.ship_params.leap_speed_mps = 7_055.0;
        let decision = evaluate_safety_filter(
            &st,
            &ProposedAction::EngageLeap {
                target_pos: stripped_field,
                target_ball_id: None,
                target_in_shade: false,
            },
            &cal,
        );
        assert!(
            matches!(decision, SafetyDecision::RejectInfeasible { .. }),
            "sunlit-empty destination must be rejected: {decision:?}"
        );
    }

    #[test]
    fn turn_speed_and_nose_heading_steer_heavy_ship_forward_under_fire() {
        let cal = SafetyCalibration::default();
        // 3,294 t 3-section Exclave ship facing +X, taking 160 DPS Cutting Laser fire at 1,000 HP.
        // Forward rock (+X, 120 km) takes ~0.5 s to align (~600 HP lost -> survives).
        // Rear rock (-X, 200 km) requires a 180 deg U-turn (~5.1 s + 3 s Leap = 8.1 s -> ~1,300 HP lost -> dies!).
        let fwd_rock = rock("rock-ahead", [120_000.0, 0.0, 0.0], 200.0, false);
        let rear_rock = rock("rock-behind", [-200_000.0, 0.0, 0.0], 200.0, false);
        let mut st = WorldState {
            pos: [0.0, 0.0, 0.0],
            forward: Some([1.0, 0.0, 0.0]),
            sun_pos: [0.0, -1.0e10, 0.0],
            external_k: 24.0,
            sunlit_external_k: 672.8,
            internal_k: 45.0,
            hull_hp: 1_000.0,
            hull_max: 2_100.0,
            occluders: vec![fwd_rock, rear_rock],
            threats: ThreatSnapshot {
                under_active_fire: true,
                attacker_pos: Some([0.0, 0.0, 0.0]),
                observed_dps: 160.0,
                ..Default::default()
            },
            ..WorldState::default()
        };
        st.ship_radius_m = 28.83;
        st.ship_params.mass_kg = 3_294_000.0;
        st.ship_params.agility = 2.1;
        st.ship_params.leap_speed_mps = 7_055.0;

        let ahead_s = estimate_align_seconds(&st, [120_000.0, 0.0, 0.0]);
        let right_angle_s = estimate_align_seconds(&st, [0.0, 120_000.0, 0.0]);
        let behind_s = estimate_align_seconds(&st, [-200_000.0, 0.0, 0.0]);
        assert!(ahead_s < 1.0, "aligned escape should take <1 s, got {ahead_s}");
        assert!(
            (3.3..=3.8).contains(&right_angle_s),
            "3,294 t Exclave 90-deg turn should be ~3.5 s, got {right_angle_s}"
        );
        assert!(
            (4.9..=5.3).contains(&behind_s),
            "3,294 t Exclave 180-deg turn should be ~5.1 s, got {behind_s}"
        );
        // A ship steered from a larger Section turns more slowly.
        let on_r02 = WorldState { turn_radius_m: 26.65, ..st.clone() };
        let behind_on_r02_s = estimate_align_seconds(&on_r02, [-200_000.0, 0.0, 0.0]);
        assert!(behind_on_r02_s > 2.0 * behind_s, "{behind_on_r02_s} s on a Section R02");

        let backups = enumerate_backups(&st, &cal);
        let best = &backups[0];
        assert!(best.outcome.survived_to_safe, "forward escape must survive: {best:?}");
        // First movement target (direct Shade point or AwayThenShade's first leg) must launch
        // forward along +X (0.5 s align) instead of making a fatal 5.1 s 180-deg U-turn into -X.
        let first_leg_pt = match &best.primitive {
            BackupPrimitive::Shade { point, .. } => *point,
            BackupPrimitive::AwayThenShade { escape_point, .. } => *escape_point,
            BackupPrimitive::Hold => panic!("must not Hold under 160 DPS fire"),
        };
        assert!(
            estimate_align_seconds(&st, first_leg_pt) < 1.5,
            "under heavy fire, first escape leg must launch along nose (<1.5 s align), got {:?}",
            best.primitive
        );
        // Confirm direct Shade to rock-behind (-X, 180 deg) loses far more hull / dies compared
        // to direct Shade to rock-ahead (+X, 0 deg).
        let shade_ahead = backups
            .iter()
            .find(|b| matches!(&b.primitive, BackupPrimitive::Shade { occluder_ball_id, .. } if occluder_ball_id == "rock-ahead"))
            .expect("shade rock-ahead");
        let shade_behind = backups
            .iter()
            .find(|b| matches!(&b.primitive, BackupPrimitive::Shade { occluder_ball_id, .. } if occluder_ball_id == "rock-behind"))
            .expect("shade rock-behind");
        assert!(
            shade_ahead.outcome.survived_to_safe && !shade_behind.outcome.survived_to_safe,
            "0.5 s forward Shade must survive while 5.1 s U-turn Shade dies at 1,000 HP: ahead={:?} behind={:?}",
            shade_ahead.outcome,
            shade_behind.outcome
        );

        // When shooter is unseen at `state.pos` and nose faces +Y, first escape leg must align
        // with +Y (`state.forward`), not an arbitrary hardcoded +X vector.
        let mut st_y = st.clone();
        st_y.forward = Some([0.0, 1.0, 0.0]);
        let best_y = &enumerate_backups(&st_y, &cal)[0];
        let first_y = match &best_y.primitive {
            BackupPrimitive::Shade { point, .. } => *point,
            BackupPrimitive::AwayThenShade { escape_point, .. } => *escape_point,
            BackupPrimitive::Hold => panic!("must not Hold under fire"),
        };
        assert!(
            estimate_align_seconds(&st_y, first_y) < 1.5,
            "unseen-shooter escape must launch along +Y nose, got {:?}",
            best_y.primitive
        );

        // When NOT under fire (Company), both survive with 0 hull loss, so farthest (-X, 200 km)
        // beats much closer (+X, 120 km); when two rocks are in the same 25 km reach band
        // (180 km behind vs 179 km ahead), pure departure time (`depart_s`) picks the 0.5 s ahead
        // rock over the 11.4 s U-turn!
        st.threats.under_active_fire = false;
        st.threats.known_hostile_evade = true;
        st.threats.known_hostile_pos = Some([0.0, 0.0, 0.0]);
        let company_backups = enumerate_backups(&st, &cal);
        let cid = match &company_backups[0].primitive {
            BackupPrimitive::Shade { occluder_ball_id, .. } => occluder_ball_id.as_str(),
            BackupPrimitive::AwayThenShade { shade_occluder_id, .. } => {
                shade_occluder_id.as_deref().unwrap_or("")
            }
            BackupPrimitive::Hold => panic!("must not Hold for hostile player"),
        };
        assert!(
            cid.starts_with("rock-behind"),
            "when not under fire, much farther clean shade (200 km vs 120 km) should still win, got {cid}"
        );

        let mut close_band = st.clone();
        close_band.occluders = vec![
            rock("rock-ahead-179", [179_000.0, 0.0, 0.0], 200.0, false),
            rock("rock-behind-180", [-180_000.0, 0.0, 0.0], 200.0, false),
        ];
        let band_best = &enumerate_backups(&close_band, &cal)[0];
        let band_first_pt = match &band_best.primitive {
            BackupPrimitive::Shade { point, .. } => *point,
            BackupPrimitive::AwayThenShade { escape_point, .. } => *escape_point,
            BackupPrimitive::Hold => panic!("must not Hold for hostile player"),
        };
        assert!(
            estimate_align_seconds(&close_band, band_first_pt) < 1.5,
            "within the same 25 km reach band, faster departure (0.5 s vs 5.1 s) must beat 1 extra km, got {:?}",
            band_best.primitive
        );
    }

    #[test]
    fn shade_at_the_other_end_of_the_system_is_no_escape_and_costs_no_time() {
        // Cold Stargate landing at 73 K, every known shade 1.38 Tm off.
        let cal = SafetyCalibration::default();
        let mut st = WorldState::default();
        st.ship_params.has_online_leap = true;
        st.pos = [-1.272e12, 0.0, -5.3e11];
        st.atlas_shades = vec![[-1.99e9, 5.6e8, 1.63e10]; 6];
        st.external_k = 73.0;
        st.sunlit_external_k = 73.0;
        st.internal_k = 82.0;
        st.cap_mj = 257.0;
        st.fuel_kg = 1_100.0;
        let started = std::time::Instant::now();
        let decision = evaluate_safety_filter(&st, &ProposedAction::PreemptibleStep { target_pos: None }, &cal);
        assert!(matches!(decision, SafetyDecision::Allow { .. }), "{decision:?}");
        assert!(enumerate_backups(&st, &cal).iter().all(|plan| matches!(plan.primitive, BackupPrimitive::Hold)));
        assert!(started.elapsed().as_secs_f64() < 2.0, "{:?}", started.elapsed());
    }

    /// The places that the backups of a ship in the sun lead to, the best first.
    fn shades_to_go_to(st: &WorldState) -> Vec<Vec3> {
        let plans = enumerate_backups(st, &SafetyCalibration::default());
        let point = |plan: &BackupPlan| match plan.primitive {
            BackupPrimitive::Shade { point, in_kill_zone: false, .. } => Some(point),
            _ => None,
        };
        let mut places: Vec<Vec3> = Vec::new();
        for place in plans.iter().filter_map(point) {
            // Each has a plan with salves and one without.
            if !places.contains(&place) {
                places.push(place);
            }
        }
        places
    }

    #[test]
    fn a_heavy_ship_takes_longer_to_get_going() {
        let mut st = WorldState { pos: [1.0e11 + 300.0, 2_000.0, 0.0], sun_pos: [0.0; 3], ..WorldState::default() };
        st.occluders = vec![rock("rock", [1.0e11, 0.0, 0.0], 90.0, false)];
        let took_s = [1.0e6, 3.0e6].map(|mass_kg| {
            st.ship_params.mass_kg = mass_kg;
            let plans = enumerate_backups(&st, &SafetyCalibration::default());
            let shade = plans.iter().find(|plan| matches!(plan.primitive, BackupPrimitive::Shade { .. }));
            shade.unwrap().outcome.time_to_safe_s
        });
        assert!(took_s[1] - took_s[0] > 4.0, "{took_s:?} s");
    }

    #[test]
    fn a_leap_is_planned_with_the_flight_back_after_a_miss() {
        let mut st = WorldState { sun_pos: [0.0; 3], cap_mj: 250.0, ..WorldState::default() };
        let ship = &mut st.ship_params;
        (ship.has_online_leap, ship.leap_speed_mps, ship.cruise_speed_mps) = (true, 7_000.0, 70.0);
        st.occluders = vec![rock("rock", [1.0e11, 0.0, 0.0], 90.0, false)];
        // Along the shade, across it at an angle, and straight across: 500 m take 7.1 s.
        for (behind_m, beside_m, back_s) in [(-50_000.0, 0.0, 0.0), (0.0, 5_000.0, 2.3), (0.0, 60_000.0, 7.1)] {
            st.pos = [1.0e11 + behind_m, beside_m, 0.0];
            let plans = enumerate_backups(&st, &SafetyCalibration::default());
            let into_shade = |plan: &BackupPlan| match plan.primitive {
                BackupPrimitive::Shade { point, .. } => Some((point, plan.outcome.time_to_safe_s)),
                _ => None,
            };
            let (point, takes_s) = plans.iter().find_map(into_shade).unwrap();
            let leg = simulate_leap_leg(&st.ship_params, dist(st.pos, point), 1_500.0, 0.8, false);
            let flies_back_s = takes_s - estimate_align_seconds(&st, point) - leg.hold_s - leg.decel_s;
            assert!((flies_back_s - back_s).abs() < 0.1, "from {behind_m}, {beside_m}: {flies_back_s:.2} s");
        }
    }

    #[test]
    fn a_ship_enters_a_shade_where_it_gets_there_soonest() {
        let (star, rock_at) = ([0.0; 3], [1.0e11, 0.0, 0.0]);
        let (body, point) = (rock("rock", rock_at, 175.0, false), add(rock_at, [300.0, 0.0, 0.0]));
        let mut st = WorldState { sun_pos: star, cap_mj: 250.0, ..WorldState::default() };
        let ship = &mut st.ship_params;
        (ship.has_online_leap, ship.leap_speed_mps, ship.cruise_speed_mps) = (true, 7_000.0, 70.0);
        // How far behind the rock the ship is and how far beside its shade, and where it goes. The way from 5 km beside
        // it is 15.8 km long.
        for (behind_m, beside_m, goes_m) in [
            (10_000.0, 5_000.0, 25_000.0),
            (300.0, 5_000.0, 15_300.0),
            (300.0, 1_000.0, 7_300.0),
            (300.0, 500.0, 300.0),
            (-50_000.0, 5_000.0, 2_300.0),
            (300.0, 60_000.0, 2_300.0),
            (90_000.0, 5_000.0, 50_300.0),
        ] {
            st.pos = add(rock_at, [behind_m, beside_m, 0.0]);
            let goes = sub(st.way_into_shade(point, Some(&body)), rock_at);
            assert!(dist(goes, [goes_m, 0.0, 0.0]) < 1.0, "from {behind_m}, {beside_m}: {goes:?}");
        }
        // Two stars leave it dark only close by, and whoever does not know the rock does not know how far.
        st.suns = vec![[0.0, 0.0, 1.0e9], [0.0, 0.0, -1.0e9]];
        let known = Some(&body);
        for (behind_m, body, goes_m) in [(5_000.0, known, 5_000.0), (30_000.0, known, 300.0), (5_000.0, None, 300.0)] {
            st.pos = add(rock_at, [behind_m, 5_000.0, 0.0]);
            let goes = sub(st.way_into_shade(point, body), rock_at);
            assert!(dist(goes, [goes_m, 0.0, 0.0]) < 60.0, "from {behind_m}: {goes:?}");
        }
        st.suns.clear();
        // By sublight it goes straight across, and need not stay clear of the rock.
        for (has_online_leap, cap_mj) in [(false, 250.0), (true, 30.0)] {
            (st.ship_params.has_online_leap, st.cap_mj) = (has_online_leap, cap_mj);
            for (behind_m, goes_m) in [(-50_000.0, 300.0), (10_000.0, 10_000.0)] {
                st.pos = add(rock_at, [behind_m, 5_000.0, 0.0]);
                let goes = sub(st.way_into_shade(point, Some(&body)), rock_at);
                assert!(dist(goes, [goes_m, 0.0, 0.0]) < 1.0, "from {behind_m}: {goes:?}");
            }
        }
    }

    #[test]
    fn a_coasting_ship_goes_to_the_shade_nearest_to_where_it_would_come_to_rest() {
        let mut st = WorldState { pos: [1.0e11, 0.0, 0.0], sun_pos: [0.0; 3], ..WorldState::default() };
        st.ship_params.has_online_leap = true;
        let beside = |z: f64| [1.0e11 - 300.0, 0.0, z];
        let (behind, ahead) = (beside(-12_000.0), beside(22_500.0));
        st.occluders = vec![rock("behind", behind, 175.0, false), rock("ahead", ahead, 175.0, false)];
        // At 6 km/s it would come to rest 22 km on, which leaves it 500 m to fly.
        for (mps, goes_to, leaps) in [(0.0, "behind", true), (6_000.0, "ahead", false), (-6_000.0, "behind", true)] {
            st.vel = [0.0, 0.0, mps];
            let ways = enumerate_backups(&st, &SafetyCalibration::default());
            let first = ways.iter().find_map(|way| match &way.primitive {
                BackupPrimitive::Shade { occluder_ball_id: id, use_leap, .. } => Some((id.as_str(), *use_leap)),
                _ => None,
            });
            assert_eq!(first, Some((goes_to, leaps)), "at {mps} m/s");
        }
    }

    #[test]
    fn a_ship_that_coasts_in_shade_stays_there() {
        let mut st = WorldState { pos: [1.0e11, 0.0, 0.0], sun_pos: [0.0; 3], ..WorldState::default() };
        (st.external_k, st.sunlit_external_k) = (2.7, 666.0);
        // It is far down the shadow of one rock and close behind the other.
        let behind = |off_m: f64, z: f64| [1.0e11 - off_m, 0.0, z];
        let (far, near) = (behind(20_000.0, 0.0), behind(300.0, 100.0));
        st.occluders = vec![rock("far", far, 90.0, false), rock("near", near, 90.0, false)];
        for (mps, internal_k) in [(0.0, 560.0), (13.0, 480.0), (60.0, 560.0), (60.0, 300.0)] {
            (st.vel, st.speed_mps, st.internal_k) = ([0.0, 0.0, mps], mps, internal_k);
            let ChainState::Closed { best_backup, .. } =
                chain(&st, &RiskEnvelope::default(), &SafetyCalibration::default())
            else {
                panic!("nothing threatens it");
            };
            assert!(best_backup.outcome.is_hold, "{mps} m/s, {internal_k} K: {best_backup:?}");
        }
    }

    #[test]
    fn a_coasting_ship_leaps_to_a_shade_that_it_would_not_reach() {
        let mut st = WorldState { pos: [1.0e11, 0.0, 0.0], sun_pos: [0.0; 3], ..WorldState::default() };
        (st.external_k, st.sunlit_external_k, st.internal_k) = (666.0, 666.0, 480.0);
        (st.vel, st.speed_mps) = ([0.0, 0.0, 1_200.0], 1_200.0);
        // It comes to rest 4.4 km on, 4.5 km before the one ahead: a minute without the Leap.
        let beside = |z: f64| [1.0e11 - 300.0, 0.0, z];
        st.occluders = vec![rock("ahead", beside(8_900.0), 90.0, false), rock("far", beside(-24_000.0), 90.0, false)];
        let first = |plan: &BackupPlan| match &plan.primitive {
            BackupPrimitive::Shade { occluder_ball_id, use_leap, .. } => (occluder_ball_id.clone(), *use_leap),
            other => panic!("{other:?}"),
        };
        let cal = SafetyCalibration::default();
        let ways = enumerate_backups(&st, &cal);
        assert_eq!(first(&ways[0]), ("ahead".to_owned(), true), "{ways:?}");
        let (ChainState::Closed { best_backup: way, .. } | ChainState::Open { plan: Some(way), .. }) =
            chain(&st, &RiskEnvelope::default(), &cal)
        else {
            panic!("it knows of two ways");
        };
        assert_eq!(first(&way), first(&ways[0]));
    }

    #[test]
    fn a_shade_that_was_none_is_none_farther_behind_the_same_thing() {
        let point = [1.0e11, 0.0, 0.0];
        let mut st = WorldState { sun_pos: [0.0; 3], ..WorldState::default() };
        for (tried, is_none) in [
            ([20_000.0, 0.0, 0.0], true),
            ([-20_000.0, 5.0, 0.0], true),
            ([20_000.0, 15.0, 0.0], false),
            ([60_000.0, 0.0, 0.0], false),
        ] {
            st.no_shade = vec![add(point, tried)];
            assert_eq!(st.gives_no_shade(point), is_none, "{tried:?}");
        }
    }

    #[test]
    fn a_place_that_gave_no_shade_is_left_out_and_so_is_one_near_people_the_ship_leaves() {
        let mut st = WorldState::default();
        // By sublight it goes straight across to each.
        (st.sun_pos, st.ship_params.has_online_leap) = ([-1.0e10, 0.0, 0.0], false);
        (st.external_k, st.sunlit_external_k, st.internal_k) = (673.0, 673.0, 400.0);
        st.occluders = (1..=8).map(|n| rock(&format!("rock-{n}"), [0.0, 1_000.0 * f64::from(n), 0.0], 60.0, false)).collect();
        let remembered = [0.0, -2_000.0, 0.0];
        st.atlas_shades = vec![remembered];
        let all = shades_to_go_to(&st);
        assert!(all.contains(&remembered), "{all:?}");
        // Another one takes the place of the one ruled out, also among the nearest.
        st.no_shade = vec![add(all[0], [0.0, 3.0, 0.0]), remembered];
        let left = shades_to_go_to(&st);
        assert!(!left.contains(&all[0]) && !left.contains(&remembered), "{left:?}");
        assert_eq!(left.len(), all.len() - 1, "{left:?}");
        // All of them are near players it met, which only counts while it gets away from them.
        st.recent_contacts = vec![([0.0; 3], 60.0)];
        assert_eq!(shades_to_go_to(&st), left);
        st.leaves_contacts = true;
        assert_eq!(shades_to_go_to(&st), Vec::<Vec3>::new());
        // Nor does it fly past them.
        st.occluders = vec![rock("far", [0.0, 100_000.0, 0.0], 60.0, false)];
        for (contact, shades) in [
            ([10_000.0, 50_000.0, 0.0], 0),
            ([40_000.0, 50_000.0, 0.0], 1),
            // Right behind it, so that it only gets away from them.
            ([0.0, -5_000.0, 0.0], 1),
        ] {
            st.recent_contacts = vec![(contact, 60.0)];
            assert_eq!(shades_to_go_to(&st).len(), shades, "{contact:?}");
        }
    }

    #[test]
    fn a_far_shade_is_reached_by_recharging_on_salves_first() {
        // The trip to HotSite: 160 km from the nearest shade, 103 of 257 MJ left on arrival.
        let cal = SafetyCalibration::default();
        let mut st = WorldState::default();
        st.ship_params.has_online_leap = true;
        st.ship_params.leap_speed_mps = 2_078.0;
        st.ship_params.cap_max_mj = 257.0;
        st.pos = [0.0; 3];
        st.atlas_shades = vec![[160_000.0, 0.0, 0.0]];
        st.external_k = 673.0;
        st.sunlit_external_k = 673.0;
        st.internal_k = 400.0;
        st.cap_mj = 103.0;
        st.fuel_kg = 850.0;
        st.thermal_salves = 20;
        let judge = |st: &WorldState| evaluate_safety_filter(st, &ProposedAction::PreemptibleStep { target_pos: None }, &cal);
        let SafetyDecision::Allow { best_backup, .. } = judge(&st) else { panic!("{:?}", judge(&st)) };
        let needed = best_backup.recharge_to_mj.expect("a recharge");
        assert!((150.0..190.0).contains(&needed) && best_backup.outcome.salves_used >= 4, "{best_backup:?}");
        // With few salves, or under fire, waiting in the sun is no way home.
        st.thermal_salves = 4;
        assert!(!matches!(judge(&st), SafetyDecision::Allow { .. }));
        st.thermal_salves = 20;
        st.threats.under_active_fire = true;
        assert!(enumerate_backups(&st, &cal).iter().all(|plan| plan.recharge_to_mj.is_none()));
        // With the charge aboard it goes at once.
        st.threats.under_active_fire = false;
        st.cap_mj = 250.0;
        let SafetyDecision::Allow { best_backup, .. } = judge(&st) else { panic!("{:?}", judge(&st)) };
        assert_eq!(best_backup.recharge_to_mj, None);
    }

    #[test]
    fn a_long_trip_on_salves_stays_certified_all_the_way() {
        // Out to HotSite and the look round there, as the ship flew it on 2026-12-19.
        let cal = SafetyCalibration::default();
        let mut st = WorldState::default();
        st.ship_params.has_online_leap = true;
        st.ship_params.leap_speed_mps = 2_078.0;
        st.ship_params.cap_max_mj = 257.0;
        st.atlas_shades = vec![[0.0; 3], [0.0, 61_000.0, 0.0]];
        (st.external_k, st.sunlit_external_k, st.fuel_kg, st.thermal_salves) = (673.0, 673.0, 850.0, 26);
        st.forward = Some([1.0, 0.0, 0.0]);
        for second in 0..=110 {
            let t = second as f64;
            let flying = t < 77.0;
            st.pos = [(t * 2_078.0).min(160_000.0), 0.0, 0.0];
            st.vel = [if flying { 2_078.0 } else { 0.0 }, 0.0, 0.0];
            (st.speed_mps, st.leaping) = (st.vel[0], flying);
            st.cap_mj = 257.0 - 2.0 * t.min(77.0);
            st.internal_k = 690.0 - 680.0 * (-t / 45.0).exp();
            st.heat_grace = ((t - 50.0) / 85.0).clamp(0.0, 0.5);
            let judged = chain(&st, &RiskEnvelope::default(), &cal);
            assert!(judged.is_closed(), "{second} s: {judged:?}");
        }
    }

    #[test]
    fn under_fire_in_the_sun_a_charged_ship_leaves_for_a_far_shade() {
        // HotSite, 2026-12-19 08:31:40: an attacker 20 km off, the nearest shade 160 km away.
        let cal = SafetyCalibration::default();
        let mut st = WorldState::default();
        st.ship_params.has_online_leap = true;
        st.ship_params.leap_speed_mps = 2_078.0;
        st.ship_params.cap_max_mj = 257.0;
        st.atlas_shades = vec![[160_000.0, 0.0, 0.0]];
        (st.external_k, st.sunlit_external_k, st.internal_k) = (673.0, 673.0, 713.0);
        (st.cap_mj, st.fuel_kg, st.thermal_salves) = (209.0, 800.0, 20);
        st.threats.under_active_fire = true;
        st.threats.attacking_me = true;
        st.threats.known_hostile_evade = true;
        st.threats.attacker_pos = Some([-19_900.0, 0.0, 0.0]);
        st.threats.known_hostile_pos = st.threats.attacker_pos;
        let plans = enumerate_backups(&st, &cal);
        assert!(!matches!(plans[0].primitive, BackupPrimitive::Hold), "{:#?}", plans);
    }

    #[test]
    fn with_salves_the_ship_may_leap_where_no_shade_is_known() {
        // The sunlit landing at the DistantSite after a server restart.
        let cal = SafetyCalibration::default();
        let mut st = WorldState::default();
        st.ship_params.has_online_leap = true;
        st.ship_params.leap_speed_mps = 2_078.0;
        st.ship_params.cap_max_mj = 257.0;
        (st.external_k, st.sunlit_external_k, st.internal_k) = (673.0, 673.0, 400.0);
        (st.cap_mj, st.fuel_kg, st.thermal_salves) = (257.0, 800.0, 20);
        let leap = ProposedAction::EngageLeap { target_pos: [190_000.0, 0.0, 0.0], target_ball_id: None, target_in_shade: false };
        let allowed = |st: &WorldState| matches!(evaluate_safety_filter(st, &leap, &cal), SafetyDecision::Allow { .. }) && chain(st, &RiskEnvelope::default(), &cal).is_closed();
        assert!(allowed(&st), "{:?}", evaluate_safety_filter(&st, &leap, &cal));
        let way_out = |st: &WorldState| match evaluate_safety_filter(st, &ProposedAction::PreemptibleStep { target_pos: None }, &cal) {
            SafetyDecision::Allow { best_backup, .. } => best_backup.primitive,
            other => panic!("{other:?}"),
        };
        assert_eq!(way_out(&st), BackupPrimitive::Hold);
        // A wreck 20 km off is shade, though not certified while it is the only one and may vanish.
        let wreck = LiveOccluder { ball_id: "w".into(), name: "Salvageable Wreckage".into(), pos: [20_000.0, 0.0, 0.0], radius_m: 300.0, despawnable: true, is_decor: false, exact_shade_point: None };
        st.occluders.push(wreck);
        assert!(matches!(way_out(&st), BackupPrimitive::Shade { .. }), "{:?}", way_out(&st));
        st.occluders.clear();
        st.thermal_salves = 7;
        assert!(!allowed(&st));
        (st.thermal_salves, st.shell_points) = (20, 45.0);
        assert!(!allowed(&st));
        // Explicit step max_shell up to 85 allows a heal mission at shell 73 with >= 8 salves,
        // while still blocking above 85 (even if step requests 95).
        st.shell_points = 73.0;
        st.max_salve_shell = Some(80.0);
        assert!(matches!(evaluate_safety_filter(&st, &leap, &cal), SafetyDecision::Allow { .. }));
        st.shell_points = 86.0;
        st.max_salve_shell = Some(95.0);
        assert!(!matches!(evaluate_safety_filter(&st, &leap, &cal), SafetyDecision::Allow { .. }));
        st.max_salve_shell = None;
        // Explicit step min_salves=2 allows sunlit legs at fresh shell 0 with 2 salves,
        // rejects 0 salves, and still requires 8 salves once shell > 30.
        st.shell_points = 0.0;
        st.thermal_salves = 2;
        st.min_salves_explore = Some(2);
        assert!(matches!(evaluate_safety_filter(&st, &leap, &cal), SafetyDecision::Allow { .. }));
        st.thermal_salves = 0;
        assert!(!matches!(evaluate_safety_filter(&st, &leap, &cal), SafetyDecision::Allow { .. }));
        // Explicit step min_salves=0 allows a cold-start sunlit sortie (e.g. Pitch shade -> HotSite
        // 181 km at 2,078 m/s) ONLY while shell < 10, and blocks once shell >= 10.
        st.min_salves_explore = Some(0);
        st.shell_points = 6.0;
        st.external_k = 2.7;
        st.internal_k = 25.0;
        st.heat_grace = 0.0;
        st.heat_triggered = false;
        st.sunlit_external_k = 672.8;
        let hot_site_leap = ProposedAction::EngageLeap {
            target_pos: [180_900.0, 0.0, 0.0],
            target_in_shade: false,
            target_ball_id: None,
        };
        assert!(
            matches!(evaluate_safety_filter(&st, &hot_site_leap, &cal), SafetyDecision::Allow { .. }),
            "min_salves=0 at shell 6 from cold shade must allow 181 km HotSite sortie: {:?}",
            evaluate_safety_filter(&st, &hot_site_leap, &cal)
        );
        st.shell_points = 10.0;
        assert!(
            !matches!(evaluate_safety_filter(&st, &hot_site_leap, &cal), SafetyDecision::Allow { .. }),
            "min_salves=0 must reject once shell >= 10"
        );
        st.min_salves_explore = Some(2);
        st.thermal_salves = 2;
        st.shell_points = 35.0;
        st.max_salve_shell = Some(80.0);
        assert!(!matches!(evaluate_safety_filter(&st, &leap, &cal), SafetyDecision::Allow { .. }));
        st.min_salves_explore = None;
        st.max_salve_shell = None;
        (st.shell_points, st.threats.under_active_fire) = (5.0, true);
        assert!(!allowed(&st));
    }

    #[test]
    fn a_shade_near_a_known_raider_is_not_safe_cover() {
        let cal = SafetyCalibration::default();
        let rock = |id: &str, y: f64| LiveOccluder {
            ball_id: id.to_owned(),
            name: "Spar".to_owned(),
            pos: [0.0, y, 0.0],
            radius_m: 1_000.0,
            despawnable: false,
            is_decor: false,
            exact_shade_point: None,
        };
        let mut st = WorldState {
            pos: [0.0, 0.0, 0.0],
            sun_pos: [-1.0e10, 0.0, 0.0],
            external_k: 24.0,
            sunlit_external_k: 24.0,
            occluders: vec![rock("near", 50_000.0), rock("far", -50_000.0)],
            threats: ThreatSnapshot { known_hostile_evade: true, nearest_raider_m: Some(10_000.0), ..Default::default() },
            ..Default::default()
        };
        st.nearby_raiders.push(NearbyRaider {
            ball_id: "r1".into(),
            name: "Frail Mycena".into(),
            distance_m: 10_000.0,
            attacking_me: false,
            targeting_me: false,
            pos: Some([0.0, 50_000.0, 0.0]),
        });
        let plans = enumerate_backups(&st, &cal);
        let best_shade = |id: &str| {
            plans
                .iter()
                .filter(|p| matches!(&p.primitive, BackupPrimitive::Shade { occluder_ball_id, .. } if occluder_ball_id == id))
                .max_by(|a, b| a.outcome.cmp_better(&b.outcome))
                .unwrap()
        };
        assert!(!best_shade("near").outcome.survived_to_safe, "shade near raider must not count as safe");
        assert!(best_shade("far").outcome.survived_to_safe, "clean shade should be safe");
    }

    #[test]
    fn a_ship_in_the_sun_without_shade_may_cast_away_hot() {
        // At the place the lone Bone had left, 2026-12-19 15:07 UTC.
        let cal = SafetyCalibration::default();
        let mut st = WorldState::default();
        st.ship_params.has_online_leap = true;
        st.ship_params.leap_speed_mps = 2_078.0;
        st.ship_params.cap_max_mj = 257.0;
        (st.external_k, st.internal_k, st.heat_grace, st.cap_mj, st.fuel_kg, st.thermal_salves) = (689.5, 680.0, 0.55, 257.0, 1_150.0, 11);
        let cast = ProposedAction::CastCommit { target_pos: Some([-1.6e12, 0.0, 0.0]), landing_spread_m: 10.0, nearest_atlas_cover_m: None, second_atlas_cover_m: None, dest_external_k: 681.0 };
        let allowed = |st: &WorldState| matches!(evaluate_safety_filter(st, &cast, &cal), SafetyDecision::Allow { .. });
        assert!(allowed(&st), "{:?}", evaluate_safety_filter(&st, &cast, &cal));
        // (with a rock's shade in reach it cools there first)
        st.occluders = vec![LiveOccluder { ball_id: "rock".into(), name: "Pitch".into(), pos: [2_000.0, 0.0, 0.0], radius_m: 900.0, despawnable: false, is_decor: false, exact_shade_point: None }];
        st.sun_pos = [-1.0e10, 0.0, 0.0];
        assert!(!allowed(&st));
    }

    #[test]
    fn a_ship_leaves_players_who_could_kill_it_unless_every_way_through_the_sun_would() {
        let here = [16.0e9, 0.0, 0.0];
        let players = ThreatSnapshot { known_hostile_evade: true, leap_first: true, ..Default::default() };
        // Beside the ship, so that its own shade is no place to go.
        let beside = ThreatSnapshot { known_hostile_pos: Some(add(here, [0.0, 3_000.0, 0.0])), ..players.clone() };
        // Someone to leave who could not kill it so fast.
        let others = ThreatSnapshot { leap_first: false, ..beside.clone() };
        // A Leap, which takes 40 MJ, goes 2 km behind the star side of a shade.
        for (threats, shades_km, shell_points, heat_grace, thermal_salves, cap_mj, goes) in [
            (&players, vec![100.0], 2.0, 0.95, 0, 250.0, Some((102.0, false))),
            (&others, vec![100.0], 2.0, 0.95, 0, 250.0, None),
            (&others, vec![0.0, 400.0], 2.0, 0.0, 0, 250.0, Some((0.0, false))),
            (&players, vec![40.0], 80.0, 0.95, 0, 250.0, Some((42.0, false))),
            // The Leap out of their reach comes first, or else the ship would live.
            (&players, vec![40.0], 89.0, 0.95, 0, 250.0, None),
            (&players, vec![20.0], 89.0, 0.95, 0, 30.0, Some((20.0, false))),
            (&players, vec![40.0], 89.0, 0.95, 4, 250.0, Some((42.0, true))),
            (&players, vec![40.0], 97.0, 0.95, 4, 250.0, None),
            (&players, vec![40.0], 97.0, 0.0, 0, 250.0, Some((42.0, false))),
            // Out in the open it still needs a cast to get out of the sun.
            (&players, vec![400.0], 2.0, 0.95, 0, 250.0, Some((60.0, false))),
            (&beside, vec![0.0, 400.0], 84.0, 0.8, 0, 250.0, Some((60.0, false))),
            (&players, vec![400.0], 84.0, 0.95, 0, 250.0, None),
        ] {
            let ship = WorldState {
                pos: here,
                external_k: SHADOW_TEMP_K,
                internal_k: 120.0 + 350.0 * heat_grace,
                heat_grace,
                shell_points,
                thermal_salves,
                cap_mj,
                atlas_shades: shades_km.iter().map(|km| add(here, [km * 1_000.0, 0.0, 0.0])).collect(),
                threats: threats.clone(),
                ..Default::default()
            };
            let plan = chain(&ship, &RiskEnvelope::default(), &SafetyCalibration::default());
            let ChainState::Open { plan: Some(plan), .. } = plan else { panic!("nothing to leave") };
            let way_km = dist(backup_end_point(&plan, here), here) / 1_000.0;
            let flown = (!plan.outcome.is_hold).then_some((way_km, plan.use_thermal_salve));
            assert_eq!(flown, goes, "{shades_km:?} km, {shell_points} injuries, {plan:?}");
        }
    }

    #[test]
    fn a_cast_into_known_sunlight_needs_salves() {
        // To an observed flight's ship at the Stone Cluster, 2026-12-19.
        let cal = SafetyCalibration::default();
        let mut st = WorldState::default();
        st.ship_params.has_online_leap = true;
        st.ship_params.leap_speed_mps = 2_078.0;
        st.ship_params.cap_max_mj = 257.0;
        (st.external_k, st.internal_k, st.cap_mj, st.fuel_kg, st.thermal_salves) = (SHADOW_TEMP_K, 23.0, 257.0, 482.0, 17);
        let there = [-1.2e10, 0.0, 0.0];
        st.sunlit_empty_zones = vec![there];
        let cast = ProposedAction::CastCommit { target_pos: Some(there), landing_spread_m: 10.0, nearest_atlas_cover_m: None, second_atlas_cover_m: None, dest_external_k: 672.8 };
        assert!(matches!(evaluate_safety_filter(&st, &cast, &cal), SafetyDecision::Allow { .. }), "{:?}", evaluate_safety_filter(&st, &cast, &cal));
        st.thermal_salves = 7;
        assert!(!matches!(evaluate_safety_filter(&st, &cast, &cal), SafetyDecision::Allow { .. }));
    }

    #[test]
    fn binary_star_binary_system_rejects_deep30km_and_far_rock_after_failed_shade() {
        // Exact BinarySystem coordinates from flight telemetry (2026-12-20 05:31-05:37 UTC).
        let s1 = [200_000_000_000.0, 0.0, 0.0];
        let s2 = [-300_000_000_000.0, 0.0, 0.0];
        let ship = [-303_200_000_000.0, -210_000_000.0, -1_200_000_000.0];
        let bone_pos = add(ship, [37_439.3, 2_563.7, 13_849.8]);
        let spar_pos = add(ship, [329_647.9, -52_791.2, 432_006.2]);

        let bone = LiveOccluder {
            ball_id: "rock-bin-1".into(),
            name: "Bone".into(),
            pos: bone_pos,
            radius_m: 238.4,
            despawnable: false,
            is_decor: false,
            exact_shade_point: None,
        };
        let spar = LiveOccluder {
            ball_id: "rock-bin-2".into(),
            name: "Spar".into(),
            pos: spar_pos,
            radius_m: 349.0,
            despawnable: false,
            is_decor: false,
            exact_shade_point: None,
        };

        let cal = SafetyCalibration::default();
        let mut st = WorldState {
            pos: ship,
            sun_pos: s2,
            suns: vec![s1, s2],
            external_k: 525.2,
            sunlit_external_k: 525.2,
            internal_k: 489.7,
            occluders: vec![bone.clone(), spar.clone()],
            ..Default::default()
        };

        // 1. Multi-sun shade behind Bone must be occluded from BOTH S1 and S2,
        //    and NO `:deep30km` sunlit shadow may be emitted for either rock.
        let plans = enumerate_backups(&st, &cal);
        let deep_plans: Vec<_> = plans
            .iter()
            .filter(|p| matches!(&p.primitive, BackupPrimitive::Shade { occluder_ball_id, .. } if occluder_ball_id.contains(":deep")))
            .collect();
        assert!(deep_plans.is_empty(), "binary star must reject sunlit :deep30km shades: {deep_plans:?}");
        let bone_plan = plans.iter().find_map(|p| match &p.primitive {
            BackupPrimitive::Shade { occluder_ball_id, point, .. } if occluder_ball_id == "rock-bin-1" => Some(*point),
            _ => None,
        }).expect("close multi-sun shade behind Bone must exist");
        assert!(sphere_occludes_star(bone.pos, bone.radius_m, bone_plan, s1, 14.0));
        assert!(sphere_occludes_star(bone.pos, bone.radius_m, bone_plan, s2, 14.0));

        // 2. After Bone fails (`failed_shades_in_system = 1` and Bone removed), the 551 km Spar
        //    must NOT be proposed as a rock-shade backup.
        st.occluders = vec![spar];
        st.failed_shades_in_system = 1;
        let after_fail = enumerate_backups(&st, &cal);
        assert!(
            after_fail.iter().all(|p| matches!(p.primitive, BackupPrimitive::Hold)),
            "551 km Spar must be skipped after a failed shade in the same system: {after_fail:?}"
        );
    }

    #[test]
    fn strain_escape_never_hides_behind_fault_and_clears_deposit_and_rift_centre_by_100km() {
        // Reproduces 2026-12-20 05:43:10 UTC in BinarySystem: ship landed 25 km from Rough Young
        // Fault and 60 km from TestRift at 32.8 K with Strain armed, here 9 s later.
        let ship = [500_000_000.0, 0.0, 0.0];
        let fault_pos = add(ship, [23_523.0, -6_922.7, -10_598.6]);
        let rift_centre = add(ship, [-45_000.0, 20_000.0, 34_000.0]);

        let st = WorldState {
            pos: ship,
            external_k: 32.8,
            sunlit_external_k: 32.8,
            internal_k: 68.8,
            strain_armed: true,
            strain_grace: 0.3,
            // Even if a Rough Young Fault somehow appeared in occluders, it must be rejected.
            occluders: vec![LiveOccluder {
                ball_id: "fault-1".into(),
                name: "Rough Young Fault".into(),
                pos: fault_pos,
                radius_m: 1_500.0,
                despawnable: false,
                is_decor: false,
                exact_shade_point: None,
            }],
            rift_hazards: vec![fault_pos, rift_centre],
            threats: ThreatSnapshot {
                hazard_source_pos: Some(fault_pos),
                ..Default::default()
            },
            ..Default::default()
        };

        let cal = SafetyCalibration::default();
        assert!(eligible_occluders(&st, &cal).is_empty(), "Fault must never serve as shade");
        let ChainState::Open {
            contact: SafetyContact::StrainAndCorruption,
            plan: Some(best),
            ..
        } = chain(&st, &RiskEnvelope::default(), &cal)
        else {
            panic!("expected StrainAndCorruption Open");
        };
        let BackupPrimitive::AwayThenShade { escape_point, shade_point, shade_occluder_id, .. } = &best.primitive else {
            panic!("expected AwayThenShade away from Rift, got {:?}", best.primitive);
        };
        assert!(shade_occluder_id.is_none());
        assert!(dist(*escape_point, fault_pos) >= RIFT_STRAIN_CLEAR_M, "must clear Fault by >= 100 km");
        assert!(dist(*escape_point, rift_centre) >= RIFT_STRAIN_CLEAR_M, "must clear Rift centre by >= 100 km");
        assert!(dist(*shade_point, fault_pos) >= RIFT_STRAIN_CLEAR_M);
        assert!(dist(*shade_point, rift_centre) >= RIFT_STRAIN_CLEAR_M);
        assert!(best.outcome.survived_to_safe && best.outcome.certified);
    }

    #[test]
    fn weak_raider_uses_15km_above_1900_hull_while_callers_stay_at_40km() {
        let cal = SafetyCalibration::default();
        let make_state = |hull_hp: f64, raiders: Vec<(&str, f64)>| WorldState {
            hull_hp,
            external_k: 87.0,
            sunlit_external_k: 87.0,
            internal_k: 105.0,
            threats: ThreatSnapshot {
                nearest_raider_m: raiders.iter().map(|(_, d)| *d).reduce(f64::min),
                ..Default::default()
            },
            nearby_raiders: raiders
                .into_iter()
                .enumerate()
                .map(|(i, (name, d))| NearbyRaider {
                    ball_id: format!("r{i}"),
                    name: name.to_owned(),
                    distance_m: d,
                    attacking_me: false,
                    targeting_me: false,
                    pos: Some([d, 0.0, 0.0]),
                })
                .collect(),
            ..Default::default()
        };

        // Frail Mycena at 39.8 km with hull 2,820 (> 1,900) must NOT break off a mission.
        let st_far_weak = make_state(2_820.0, vec![("Frail Mycena", 39_800.0)]);
        assert!(
            chain(&st_far_weak, &RiskEnvelope::default(), &cal).is_closed(),
            "Frail Mycena at 39.8 km with hull > 1900 must stay Closed"
        );

        // Frail Mycena at 14.5 km with hull 2,820 DOES trigger Company (<= 15 km).
        let st_close_weak = make_state(2_820.0, vec![("Frail Mycena", 14_500.0)]);
        assert!(matches!(
            chain(&st_close_weak, &RiskEnvelope::default(), &cal),
            ChainState::Open { contact: SafetyContact::Company, .. }
        ));

        // Frail Mycena at 39.8 km with hull 1,850 (<= 1,900) falls back to 40 km and opens Company.
        let st_low_hull = make_state(1_850.0, vec![("Frail Mycena", 39_800.0)]);
        assert!(matches!(
            chain(&st_low_hull, &RiskEnvelope::default(), &cal),
            ChainState::Open { contact: SafetyContact::Company, .. }
        ));

        // Dowsers and Scriveners stay at 40 km even at full hull (they summon reinforcements).
        for caller in ["Dowser", "Scrivener", "Caird", "Mycena"] {
            let st_caller = make_state(2_820.0, vec![(caller, 39_800.0)]);
            assert!(
                matches!(
                    chain(&st_caller, &RiskEnvelope::default(), &cal),
                    ChainState::Open { contact: SafetyContact::Company, .. }
                ),
                "{caller} at 39.8 km must stay at 40 km Company range"
            );
        }

        // Mixed group: Frail Mycena at 20 km + Dowser at 38 km must open Company on the Dowser.
        let st_mixed = make_state(2_820.0, vec![("Frail Mycena", 20_000.0), ("Dowser", 38_000.0)]);
        assert!(matches!(
            chain(&st_mixed, &RiskEnvelope::default(), &cal),
            ChainState::Open { contact: SafetyContact::Company, .. }
        ));

        // shale455 regression (2026-12-20 12:12-12:24 UTC): hull_floor 1800 with hull 2,100
        // relaxes 15-40 km passive raiders, NEVER strong raiders <= 15 km, NEVER any lock or hit.
        let floor_1800 = RiskEnvelope {
            hull_floor: Some(1_800.0),
            ..RiskEnvelope::default()
        };
        let st_band = make_state(2_100.0, vec![("Luthier", 25_000.0), ("Shambler", 32_000.0)]);
        assert!(chain(&st_band, &floor_1800, &cal).is_closed(), "15-40 km passive band relaxed by hull_floor");

        let st_close_strong = make_state(2_100.0, vec![("Shambler", 14_500.0), ("Caird", 18_000.0)]);
        assert!(matches!(
            chain(&st_close_strong, &floor_1800, &cal),
            ChainState::Open { contact: SafetyContact::Company, .. }
        ), "strong raider <= 15 km must open Company even above hull_floor");

        let mut st_locked = make_state(2_100.0, vec![("Shambler", 30_000.0)]);
        st_locked.threats.targeting_me = true;
        st_locked.threats.npc_fire_only = true;
        assert!(matches!(
            chain(&st_locked, &floor_1800, &cal),
            ChainState::Open { contact: SafetyContact::Hit, .. }
        ), "any lock must open Hit even above hull_floor");
    }

    #[test]
    fn extreme_heat_over_800k_outside_opens_heat_at_500k_inside_without_waiting_for_grace() {
        let cal = SafetyCalibration::default();
        // 924 K outside, 505 K inside, heat_grace still 0.0 -> must open Heat immediately!
        let st_hot = WorldState {
            external_k: 924.0,
            sunlit_external_k: 924.0,
            internal_k: 505.0,
            heat_grace: 0.0,
            thermal_salves: 14,
            ..Default::default()
        };
        assert!(
            matches!(
                chain(&st_hot, &RiskEnvelope::default(), &cal),
                ChainState::Open { contact: SafetyContact::Heat, .. }
            ),
            "924 K outside + 505 K inside must open Heat immediately even at grace 0.0"
        );

        // 924 K outside, 480 K inside (below 500 K), grace 0.0 -> stays Closed while still cool.
        let st_cool = WorldState {
            internal_k: 480.0,
            ..st_hot
        };
        assert!(
            chain(&st_cool, &RiskEnvelope::default(), &cal).is_closed(),
            "924 K outside with 480 K inside and grace 0.0 stays Closed until 500 K"
        );
    }

    #[test]
    fn round479_480_frail_mycena_at_rest_leaps_100km_clear_and_wreck_round_continues() {
        let cal = SafetyCalibration::default();
        // Cold-space test state: 86 K cold space, 257 MJ cap, Frail Mycena at 9.3 km.
        let mut st = WorldState {
            pos: [1_000_000.0, 0.0, 0.0],
            sun_pos: [0.0, 0.0, 0.0],
            external_k: 86.4,
            sunlit_external_k: 86.4,
            internal_k: 120.0,
            cap_mj: 257.0,
            hull_hp: 2_821.0,
            hull_max: 2_821.0,
            threats: ThreatSnapshot {
                nearest_raider_m: Some(9_300.0),
                npc_fire_only: true,
                ..Default::default()
            },
            nearby_raiders: vec![NearbyRaider {
                ball_id: "fm1".into(),
                name: "Frail Mycena".into(),
                distance_m: 9_300.0,
                attacking_me: false,
                targeting_me: false,
                pos: Some([1_009_300.0, 0.0, 0.0]),
            }],
            ..Default::default()
        };
        st.ship_params.has_online_leap = true;
        st.ship_params.cap_max_mj = 257.2;

        // (1) At rest (default envelope): Company opens AND MUST provide a certified non-Hold
        // escape Leap >= 100 km away from the Frail Mycena (never Hold or None).
        match chain(&st, &RiskEnvelope::default(), &cal) {
            ChainState::Open { contact: SafetyContact::Company, plan: Some(plan), .. } => {
                assert!(
                    !matches!(plan.primitive, BackupPrimitive::Hold),
                    "at rest Company must Leap clear, not Hold: {plan:?}"
                );
                if let BackupPrimitive::Shade { point, use_leap, .. } = plan.primitive {
                    assert!(use_leap, "cold-space escape should use Leap");
                    assert!(
                        dist(point, st.pos) >= 90_000.0,
                        "escape must clear >= 100 km from raider, got {:.1} km",
                        dist(point, st.pos) * 0.001
                    );
                }
            }
            other => panic!("expected Company with non-Hold Leap backup at rest, got {other:?}"),
        }

        // (2) Inside wreck_round (`raider_15km_guard_only = true`), a LONE passive Frail Mycena
        // above 1,900 HP with no lock must stay Closed so wreck_round skips the wreck and goes on.
        let wr_env = RiskEnvelope { raider_15km_guard_only: true, ..RiskEnvelope::default() };
        assert!(
            chain(&st, &wr_env, &cal).is_closed(),
            "lone Frail Mycena above 1,900 HP without lock must not drop wreck_round"
        );

        // Two Frail Mycenas within 15 km OR one Caird OR a lock OR hull <= 1,900 still opens!
        let mut two_frail = st.clone();
        two_frail.nearby_raiders.push(NearbyRaider {
            ball_id: "fm2".into(),
            name: "Frail Mycena".into(),
            distance_m: 11_000.0,
            attacking_me: false,
            targeting_me: false,
            pos: Some([989_000.0, 0.0, 0.0]),
        });
        assert!(matches!(
            chain(&two_frail, &wr_env, &cal),
            ChainState::Open { contact: SafetyContact::Company, .. }
        ));

        let mut locked = st.clone();
        locked.threats.targeting_me = true;
        assert!(matches!(
            chain(&locked, &wr_env, &cal),
            ChainState::Open { contact: SafetyContact::Hit, .. }
        ));

        let mut low_hp = st.clone();
        low_hp.hull_hp = 1_850.0;
        assert!(matches!(
            chain(&low_hp, &wr_env, &cal),
            ChainState::Open { contact: SafetyContact::Company, .. }
        ));
    }

    #[test]
    fn kite_drill_frail_company_tolerates_frail_mycena_within_15km_but_aborts_on_others_or_low_hull() {
        let cal = SafetyCalibration::default();
        let drill_env = RiskEnvelope {
            allow_frail_company: true,
            hull_floor: Some(1_900.0),
            parked_ok: Some(0),
            max_shell: Some(40.0),
            ..RiskEnvelope::default()
        };
        let mut st = WorldState {
            pos: [2_000_000.0, 0.0, 0.0],
            external_k: 86.0,
            sunlit_external_k: 86.0,
            internal_k: 120.0,
            overheat_at_k: 560.0,
            cap_mj: 257.0,
            fuel_kg: 900.0,
            hull_hp: 2_100.0,
            threats: ThreatSnapshot {
                nearest_raider_m: Some(8_500.0),
                npc_fire_only: true,
                ..Default::default()
            },
            nearby_raiders: vec![
                NearbyRaider {
                    ball_id: "fm1".into(),
                    name: "Frail Mycena".into(),
                    distance_m: 8_500.0,
                    attacking_me: false,
                    targeting_me: false,
                    pos: Some([2_008_500.0, 0.0, 0.0]),
                },
                NearbyRaider {
                    ball_id: "fm2".into(),
                    name: "Frail Mycena".into(),
                    distance_m: 12_000.0,
                    attacking_me: false,
                    targeting_me: false,
                    pos: Some([2_012_000.0, 0.0, 0.0]),
                },
            ],
            ..Default::default()
        };
        st.ship_params.has_online_leap = true;
        st.ship_params.cap_max_mj = 257.2;

        // 1-2 passive Frail Mycenas within 15 km while hull > 1,900: stays Closed.
        assert!(chain(&st, &drill_env, &cal).is_closed());

        // Zero-damage kiting rule: FIRST LOCK (targeting_me) or fire ALWAYS opens Hit immediately!
        let mut locked = st.clone();
        locked.threats.targeting_me = true;
        assert!(matches!(
            chain(&locked, &drill_env, &cal),
            ChainState::Open { contact: SafetyContact::Hit, .. }
        ));

        // Hull <= 1,900 immediately opens Company (and Hit if under fire).
        let mut low = st.clone();
        low.hull_hp = 1_890.0;
        assert!(matches!(
            chain(&low, &drill_env, &cal),
            ChainState::Open { contact: SafetyContact::Company, .. }
        ));

        // Any Dowser/Scrivener/Caird within 15 km immediately opens Company.
        let mut with_dowser = st.clone();
        with_dowser.nearby_raiders.push(NearbyRaider {
            ball_id: "dowser1".into(),
            name: "Dowser".into(),
            distance_m: 14_000.0,
            attacking_me: false,
            targeting_me: false,
            pos: Some([2_014_000.0, 0.0, 0.0]),
        });
        assert!(matches!(
            chain(&with_dowser, &drill_env, &cal),
            ChainState::Open { contact: SafetyContact::Company, .. }
        ));

        // And with a Dowser present, fire is NO LONGER absorbed!
        with_dowser.threats.under_active_fire = true;
        assert!(matches!(
            chain(&with_dowser, &drill_env, &cal),
            ChainState::Open { contact: SafetyContact::Hit, .. }
        ));
    }

    #[test]
    fn non_threat_escape_prefers_on_the_way_shade_and_player_threat_ignores_goal() {
        let cal = SafetyCalibration::default();
        // Ship in sunlight at origin, heading to mission goal at +250 km on +X.
        // Back shade at -20 km, on-the-way shade at +100 km (both safe and certified),
        // and a forward shade at +120 km inside a kill zone.
        let mut ship_params = WorldState::default().ship_params;
        ship_params.has_online_leap = true;
        ship_params.leap_speed_mps = 2_000.0;
        ship_params.cruise_speed_mps = 78.0;
        ship_params.leap_cap_drain_mw = 2.0;
        ship_params.cap_max_mj = 257.0;
        let mut st = WorldState {
            pos: [0.0, 0.0, 0.0],
            sun_pos: [0.0, 0.0, -1.0e10],
            external_k: 680.0,
            sunlit_external_k: 680.0,
            internal_k: 200.0,
            heat_grace: 0.25,
            thermal_salves: 0,
            cap_mj: 257.0,
            cap_max_mj: 257.0,
            fuel_kg: 500.0,
            ship_params,
            mission_goal: Some([250_000.0, 0.0, 0.0]),
            kill_zones: vec![[150_000.0, 0.0, 0.0]],
            occluders: vec![
                LiveOccluder {
                    ball_id: "back_rock".into(),
                    name: "Rock Back".into(),
                    pos: [-20_000.0, 0.0, 0.0],
                    radius_m: 1_200.0,
                    despawnable: false,
                    is_decor: false,
                    exact_shade_point: None,
                },
                LiveOccluder {
                    ball_id: "forward_rock".into(),
                    name: "Rock Forward".into(),
                    pos: [100_000.0, 0.0, 0.0],
                    radius_m: 1_200.0,
                    despawnable: false,
                    is_decor: false,
                    exact_shade_point: None,
                },
                LiveOccluder {
                    ball_id: "kz_rock".into(),
                    name: "Rock KillZone".into(),
                    pos: [150_000.0, 0.0, 0.0],
                    radius_m: 90.0,
                    despawnable: false,
                    is_decor: false,
                    exact_shade_point: None,
                },
            ],
            ..WorldState::default()
        };

        let plans = enumerate_backups(&st, &cal);
        let best = plans.first().expect("must have a backup");
        match &best.primitive {
            BackupPrimitive::Shade { occluder_ball_id, .. } => {
                assert_eq!(
                    occluder_ball_id, "forward_rock",
                    "equal-safety heat escape must pick on-the-way clean shade over nearer back shade and over kill-zone shade"
                );
            }
            other => panic!("expected forward Shade backup, got {other:?}"),
        }

        // Now add a player attacking from +60 km on +X (along the mission direction):
        // mission_goal must be ignored and the ship must flee AWAY from the player (never toward).
        st.threats.under_active_fire = true;
        st.threats.attacker_pos = Some([60_000.0, 0.0, 0.0]);
        st.nearby_players.push(NearbyPlayer {
            ball_id: "p1".into(),
            name: "Hunter".into(),
            pos: [60_000.0, 0.0, 0.0],
            speed_mps: 200.0,
            radius_m: 50.0,
        });
        let threat_plans = enumerate_backups(&st, &cal);
        let threat_best = threat_plans.first().expect("must have threat backup");
        let end = backup_end_point(threat_best, st.pos);
        assert!(
            end[0] < 0.0,
            "under player fire from +X, escape must go away (-X), not toward mission goal (+X); ended at {end:?} via {:?}",
            threat_best.primitive
        );
    }

    #[test]
    fn mission_goal_includes_on_the_way_occluder_beyond_six_nearest_rocks() {
        let cal = SafetyCalibration::default();
        let mut occluders = Vec::new();
        // 8 nearby rocks all behind the ship on -X.
        for i in 1..=8 {
            occluders.push(LiveOccluder {
                ball_id: format!("behind_{i}"),
                name: format!("Behind {i}"),
                pos: [-(i as f64) * 5_000.0, 0.0, 0.0],
                radius_m: 1_200.0,
                despawnable: false,
                is_decor: false,
                exact_shade_point: None,
            });
        }
        // One on-the-way rock at +95 km toward +250 km goal.
        occluders.push(LiveOccluder {
            ball_id: "waystation".into(),
            name: "Waystation".into(),
            pos: [95_000.0, 0.0, 0.0],
            radius_m: 1_500.0,
            despawnable: false,
            is_decor: false,
            exact_shade_point: None,
        });
        let mut ship_params = WorldState::default().ship_params;
        ship_params.has_online_leap = true;
        ship_params.leap_speed_mps = 2_000.0;
        ship_params.cruise_speed_mps = 78.0;
        ship_params.leap_cap_drain_mw = 2.0;
        ship_params.cap_max_mj = 257.0;
        let st = WorldState {
            pos: [0.0, 0.0, 0.0],
            sun_pos: [0.0, 0.0, -1.0e10],
            external_k: 680.0,
            sunlit_external_k: 680.0,
            internal_k: 180.0,
            heat_grace: 0.2,
            thermal_salves: 0,
            cap_mj: 257.0,
            cap_max_mj: 257.0,
            fuel_kg: 500.0,
            ship_params,
            mission_goal: Some([250_000.0, 0.0, 0.0]),
            occluders,
            ..WorldState::default()
        };
        let plans = enumerate_backups(&st, &cal);
        match &plans[0].primitive {
            BackupPrimitive::Shade { occluder_ball_id, .. } => {
                assert_eq!(occluder_ball_id, "waystation");
            }
            other => panic!("expected waystation Shade beyond 6-nearest cap, got {other:?}"),
        }
    }

    #[test]
    fn hot_site_2301_utc_dropped_mission_in_sunlight_must_fly_to_shade_never_stuck() {
        // Exact telemetry from flight telemetry on 2026-12-20 23:01:07.037 UTC (TestShipB at HotSite):
        // Mission dropped on "no Mummified Corpse within 30 km" -> Rest (default envelope,
        // mission_goal = None, min_salves = None, max_shell = None), sunlit 672.8 K outside,
        // internal 646.8 K, heat_grace 0.727, shell 7.0, 0 salves, cap 139.5 MJ.
        // Eight distant DistantSite live occluders (188-205 km away, past 139.5 MJ reach) were
        // cached alongside the verified 129.2 km Atlas deep shadow [10_000_000, 129_200, 0].
        let cal = SafetyCalibration::default();
        let mut ship_params = WorldState::default().ship_params;
        ship_params.has_online_leap = true;
        ship_params.leap_speed_mps = 2_078.0;
        ship_params.cruise_speed_mps = 77.7;
        ship_params.leap_cap_drain_mw = 2.0;
        ship_params.cap_max_mj = 257.16;
        let hot_pos = [10_000_000.0, 0.0, 0.0];
        let atlas_shade_129km = [10_000_000.0, 129_200.0, 0.0];
        let occluders = vec![
            LiveOccluder {
                ball_id: "rock-far-1".into(),
                name: "Pitch".into(),
                pos: [10_000_000.0, 195_000.0, 0.0],
                radius_m: 500.0,
                despawnable: false,
                is_decor: false,
                exact_shade_point: None,
            },
            LiveOccluder {
                ball_id: "rock-far-2".into(),
                name: "Ingot".into(),
                pos: [10_000_000.0, 198_000.0, 10_000.0],
                radius_m: 500.0,
                despawnable: false,
                is_decor: false,
                exact_shade_point: None,
            },
            LiveOccluder {
                ball_id: "rock-far-3".into(),
                name: "Spar".into(),
                pos: [10_000_000.0, 205_000.0, -10_000.0],
                radius_m: 400.0,
                despawnable: false,
                is_decor: false,
                exact_shade_point: None,
            },
        ];
        let st = WorldState {
            pos: hot_pos,
            sun_pos: [0.0, 0.0, 0.0],
            external_k: 672.8,
            sunlit_external_k: 672.8,
            internal_k: 646.8,
            overheat_at_k: 500.0,
            heat_grace: 0.727,
            heat_triggered: false,
            shell_points: 7.0,
            thermal_salves: 0,
            cap_mj: 139.5,
            cap_max_mj: 257.16,
            fuel_kg: 917.0,
            ship_params: ship_params.clone(),
            occluders: occluders.clone(),
            atlas_shades: vec![atlas_shade_129km],
            mission_goal: None,
            ..WorldState::default()
        };

        // Case 1: exact 23:01:07 UTC Rest state (default envelope, 0 salves, distant live rocks + 129 km Atlas shade).
        let res = chain(&st, &RiskEnvelope::default(), &cal);
        match res {
            ChainState::Open { plan: Some(plan), .. } => {
                assert!(
                    !matches!(plan.primitive, BackupPrimitive::Hold),
                    "sunlit ship must fly to shade, not Hold: {plan:?}"
                );
            }
            other => panic!("23:01 UTC HotSite regression: sunlit ship must NEVER be stuck/None, got {other:?}"),
        }

        // Case 2: even with low cap (50 MJ, below single-Leap reach to 129 km) and high shell (55 > max_shell 30),
        // guard outside shade MUST still return a non-Hold shade escape regardless of min_salves/max_shell.
        let mut low_cap = st.clone();
        low_cap.cap_mj = 50.0;
        low_cap.shell_points = 55.0;
        let strict_env = RiskEnvelope {
            min_salves: Some(8),
            max_shell: Some(30.0),
            ..Default::default()
        };
        match chain(&low_cap, &strict_env, &cal) {
            ChainState::Open { plan: Some(plan), .. } => {
                assert!(
                    !matches!(plan.primitive, BackupPrimitive::Hold),
                    "low-cap high-shell sunlit ship must still fly/recharge toward shade, not Hold: {plan:?}"
                );
                assert!(!plan.outcome.in_kill_zone);
            }
            other => panic!("sunlit ship with low cap & high shell must never be stuck/None, got {other:?}"),
        }
    }
}
