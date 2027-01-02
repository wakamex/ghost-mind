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


mod backup;
mod chain;
mod corridor;
mod rollout;
#[cfg(test)]
mod tests;

pub use backup::{
    BLIND_ARRIVAL_CAP_SHORTFALL_PREFIX, CastCommitThermal, backup_end_point,
    blind_arrival_cast_cap_needed_mj, enumerate_backups, evaluate_safety_filter,
    forecast_cast_commit, format_blind_arrival_cap_remediation, should_resume_pending,
};
pub use chain::{ChainState, RiskEnvelope, SafetyContact, chain};
pub use corridor::{
    BeamCorridorVerdict, can_restart_or_stop, check_beam_corridor, eligible_occluders, is_in_safe_set,
    is_rift_occluder_name, point_clears_rift_strain, point_in_hazard_zone, point_in_kill_zone,
    point_in_sunlit_empty_zone, point_to_segment_distance, point_to_triangle_distance, rested_world_state,
    sphere_occludes_star,
};
pub use rollout::{
    ASSEMBLY_ANGULAR_AGILITY, ASSEMBLY_BASE_TORQUE, DEFAULT_ROOT_TURN_RADIUS_M, cast_is_sooner,
    estimate_align_seconds, half_turn_seconds,
};

use backup::*;
use corridor::*;
use rollout::*;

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
/// Minimum distance (m) at which a cool/mild pure-shade escape uses Leap instead of sublight.
/// Hot escapes where sublight would overheat drop down to `BACKUP_LEAP_MIN_DISTANCE_M`.
pub const PURE_SHADE_COOL_LEAP_MIN_M: f64 = 6_000.0;

/// Single source of truth deciding whether an escape leg of `dist_m` to shade uses Leap.
/// Shared by `WorldState::way_into_shade` (aim), `backup.rs` / `rollout.rs` (simulation),
/// and `arbiter.rs` (execution) so aim, forecast, and flight never disagree.
pub fn escape_shade_uses_leap(
    ws: &WorldState,
    dist_m: f64,
    is_pure_shade: bool,
    indoors: bool,
    check_cap_mj: Option<f64>,
) -> bool {
    let min_push_s = ws.leap_min_push_s.max(crate::leap::DEFAULT_LEAP_MIN_PUSH_S);
    let min_leap_m = BACKUP_LEAP_MIN_DISTANCE_M.max(ws.ship_params.leap_speed_mps * min_push_s);
    if indoors
        || !ws.ship_params.has_online_leap
        || check_cap_mj.is_some_and(|c| c < ESCAPE_LEAP_MIN_CAP_MJ)
        || dist_m < min_leap_m
    {
        return false;
    }
    if !is_pure_shade || dist_m >= PURE_SHADE_COOL_LEAP_MIN_M {
        return true;
    }
    // Between 2.5 km and 6 km on a pure non-combat shade hop, Leap whenever sublight flight
    // would actually injure the Shell or reach the critical temperature ceiling (leaving mild
    // or short rock-dodging hops sublight so they do not Leap straight into the rock).
    let cal = SafetyCalibration::default();
    let sunlit_k = if crate::thermal::is_sunlight(ws.external_k) {
        ws.external_k
    } else {
        ws.sunlit_external_k
    };
    let flight_off = ws.effective_sublight_offset_k(&cal);
    let sunlit_eq = sunlit_k + flight_off;
    if ws.overheat_at_k <= 0.0 || sunlit_eq < ws.overheat_at_k {
        return false;
    }
    let cruise = ws.ship_params.cruise_speed_mps.max(20.0);
    let sublight_s = ws.ship_params.tau_s() + dist_m / cruise;
    let tau_heat_s = if ws.tau_heat_s > 0.0 {
        ws.tau_heat_s
    } else {
        cal.tau_heat_default_s
    };
    let tau_cool_s = if ws.tau_cool_s > 0.0 {
        ws.tau_cool_s
    } else {
        cal.tau_cool_default_s
    };
    let thermal = crate::thermal::ThermalModel {
        tau_heat_s: tau_heat_s.max(1.0),
        tau_cool_s: tau_cool_s.max(1.0),
        sunlit_external_k: sunlit_k,
        flight_offset_k: flight_off,
        idle_offset_k: ws.effective_idle_offset_k(&cal),
        leap_offset_k: ws.effective_leap_offset_k(&cal),
        cast_offset_k: if ws.cast_offset_k > 0.0 {
            ws.cast_offset_k
        } else {
            cal.leap_heat_offset_k
        },
        ..crate::thermal::ThermalModel::default()
    };
    let proj = crate::thermal::predict_shell_heat_exposure(
        &thermal,
        ws.internal_k,
        ws.heat_grace,
        ws.heat_triggered,
        ws.overheat_at_k,
        sublight_s,
        0,
        30.0,
        true,
    );
    proj.triggers_injury
        || proj.peak_grace >= crate::thermal::SAFE_PEAK_GRACE
        || proj.peak_internal_k >= cal.critical_temp_ceiling_k
}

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
pub const EXTREME_HEAT_EXTERNAL_K: f64 = crate::thermal::CAST_HEAT_LIMIT_K;
/// External temperature (K) at or above which the ship is in star-level heat and must cast away
/// immediately regardless of current internal temperature before internal heat climbs past the
/// 800 K cast limit during align and charge.
pub const STAR_HEAT_EXTERNAL_K: f64 = 1_000.0;
/// Internal temperature (K) at which extreme external heat (> 800 K) opens Contact 1 (`Heat`)
/// immediately without waiting for `heat_grace` so the ship casts away before the 800 K cast limit.
pub const EXTREME_HEAT_CAST_INTERNAL_K: f64 = 500.0;
/// Time-to-cast-lockout horizon (s) under extreme external heat (> 800 K) below which Contact 1
/// (`Heat`) opens immediately even before `EXTREME_HEAT_CAST_INTERNAL_K`.
pub const EXTREME_HEAT_CAST_HORIZON_S: f64 = 35.0;
/// Default analytic anti-sun standoff margin beyond `occluder.radius_m + ship_radius_m` (m).
pub const DEFAULT_ANTI_SUN_STANDOFF_M: f64 = 60.0;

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
/// Default shell injury ceiling (points) above which sunlit exploration without shade is
/// refused (and `SafetyLimits::default().max_shell_injuries` stops new sorties).
pub const DEFAULT_MAX_SHELL_INJURIES: f64 = 30.0;

/// Speed above which a nearby player counts as moving for Contact 3 (`Company`) (m/s).
pub const PLAYER_MOVING_SPEED_MPS: f64 = crate::ship_log::MOVING_MPS;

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
            min_injury_s_per_pt: 1.25,
            grace_margin: 0.10,
            critical_temp_ceiling_k: SHIP_CRITICAL_TEMP_K - 100.0, // 1,400 K
            tau_heat_default_s: crate::thermal::DEFAULT_TAU_HEAT_S,
            tau_cool_default_s: 60.0,
            leap_heat_offset_k: 50.0,
            sublight_heat_offset_k: crate::thermal::DEFAULT_FLIGHT_HEAT_OFFSET_K,
            idle_heat_offset_k: crate::thermal::DEFAULT_IDLE_HEAT_OFFSET_K,
            min_occluder_clearance_m: 5.0,
            anti_sun_standoff_m: DEFAULT_ANTI_SUN_STANDOFF_M,
            commit_jitter_s: 4.0,
            rest_speed_mps: crate::ship_log::MOVING_MPS,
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
    /// Near 500 to 750 K matches 10.0 to ~4.0 s/pt; accelerates down to ~1.26 s/pt near 1,250 K.
    pub fn injury_rate_pts_per_s(&self, internal_k: f64, overheat_at_k: f64) -> f64 {
        let excess = (internal_k - overheat_at_k).max(0.0);
        let high_excess = (excess - 250.0).max(0.0);
        let denom = 1.0 + excess / self.injury_excess_scale_k + (high_excess / 305.0).powi(2);
        let s_per_pt = (self.base_injury_s_per_pt / denom)
            .clamp(self.min_injury_s_per_pt, self.base_injury_s_per_pt);
        1.0 / s_per_pt
    }

    /// Temperature-dependent heat grace fill rate (`1/s`) at `internal_k` above `overheat_at_k`.
    pub fn grace_fill_rate_per_s(&self, internal_k: f64, overheat_at_k: f64) -> f64 {
        crate::thermal::grace_fill_rate_per_s(internal_k, overheat_at_k, self.grace_fill_s)
    }
}

/// Single rocks and wrecks are up to 700 m in radius, structures that a ship can be inside of 4 km and more.
pub const HOLLOW_FROM_M: f64 = 2_000.0;

/// Whether `place` is inside a hollow structure, going by the ball around it. That ball tells neither where its walls
/// are nor where its shade is. To a ship inside, the game gives 0 m to the surface, so a radius from that is right at it.
pub fn is_inside_hollow(place: Vec3, centre: Vec3, radius_m: f64) -> bool {
    radius_m >= HOLLOW_FROM_M && dist(place, centre) <= radius_m + 1.0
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
    /// True when `known_hostile_evade` was raised solely from a hypothetical damage estimate
    /// (nobody targeting, attacking, or closing in).
    #[serde(default)]
    pub estimate_only: bool,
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
    /// Shortest effective Leap push duration (s), widening above `0.31 s` when a slow release
    /// delay or multiple online Leap modules are observed.
    #[serde(default = "default_leap_min_push_s")]
    pub leap_min_push_s: f64,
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
    /// Ship-specific steady-state engine heat offset above external during sublight flight (K).
    #[serde(default = "default_world_flight_offset_k")]
    pub flight_offset_k: f64,
    /// Ship-specific steady-state engine heat offset above external while idle (K).
    #[serde(default = "default_world_idle_offset_k")]
    pub idle_offset_k: f64,
    /// Ship-specific steady-state engine heat offset above external during Leap thrust (K).
    #[serde(default = "default_world_leap_offset_k")]
    pub leap_offset_k: f64,
    /// Ship-specific steady-state engine heat offset above external while charging a cast (K).
    #[serde(default = "default_world_cast_offset_k")]
    pub cast_offset_k: f64,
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
    /// Maximum new Shell injuries accepted for a cast commit (`0.0` = strict zero-injury check;
    /// positive or `f64::INFINITY` = accept up to this many new injuries while the Shell survives).
    #[serde(default)]
    pub max_shell_injuries: f64,
    /// Whether the ship has enough fuel left after this cast to cast out of overheating sunlight
    /// (`dest_external_k < CAST_SAFE_START_K`). Used alongside known nearby shade and
    /// below-overheat landings to decide whether a cast may accept Shell injuries.
    #[serde(default)]
    pub cast_can_escape_by_cast: bool,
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
    /// Atlas player-kill zones `(center, radius_m)` in the current system (default radius 25 km).
    #[serde(default)]
    pub kill_zones: Vec<(Vec3, f64)>,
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
    /// True when the ship is inside an enclosing structure (such as a Creche) where a Leap cannot
    /// be engaged.
    #[serde(default)]
    pub indoors: bool,
    /// True when a prior look at the current place found a shade escape Leap blocked by an
    /// obstacle, so backup simulations work out the heat of the open sublight way without a Leap.
    #[serde(default)]
    pub shade_leap_blocked: bool,
    /// Remaining planned flight path currently under way, if any. Used by `evaluate_safety_filter`
    /// to compare continuing on the active path against turning back to shade.
    #[serde(default)]
    pub planned_flight: Option<PlannedFlightPath>,
}

/// Summary of the remaining active flight path handed to the safety filter so it judges whether
/// continuing on path survives within budget or whether breaking off to shade is strictly safer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlannedFlightPath {
    pub goal: Vec3,
    pub goal_in_shade: bool,
    pub remaining_s: f64,
    pub peak_internal_k: f64,
    pub peak_grace: f64,
    pub expected_shell_injuries: f64,
    pub survives: bool,
    /// Planned Leap speed (m/s) when this flight uses a Leap (`0.0` for sublight-only flights),
    /// preserved across snapshot-only `gate.rs` checks where `to_world_state` lacks module lists.
    #[serde(default)]
    pub leap_speed_mps: f64,
    /// Maximum new Shell injuries accepted by the mission for this flight (`0.0` = strict zero
    /// injuries; positive or `f64::INFINITY` = accept up to this many new injuries while the Shell
    /// survives).
    #[serde(default)]
    pub max_shell_injuries: f64,
    /// Shell injury points when this flight began, so mid-flight checks count accrued injuries
    /// plus projected remaining injuries against `max_shell_injuries`.
    #[serde(default)]
    pub initial_shell_points: f64,
    /// Capacitor recharge rate (MW) used by `plan_flight` when planning this path (`0.0` falls
    /// back to rollout's conservative `STARTER_CAP_RECHARGE_MW`).
    #[serde(default)]
    pub cap_recharge_mw: f64,
}

/// Live remaining-path forecast from the ship's current position, speed, temperature, and grace
/// to `PlannedFlightPath::goal`, computed with the same `SimState` integrator as `simulate_backup`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiveRemainingForecast {
    pub remaining_s: f64,
    pub peak_internal_k: f64,
    pub peak_grace: f64,
    pub new_shell_injuries: f64,
    pub survives: bool,
    pub within_grace_budget: bool,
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
        let is_pure_shade = !self.threats.under_active_fire
            && !self.threats.known_hostile_evade
            && !self.strain_active()
            && !self.corruption_active();
        let mut diag_opt: Option<(f64, Vec3)> = None;
        let nearest_d = dist(from, nearest);
        if ship.has_online_leap
            && self.cap_mj >= ESCAPE_LEAP_MIN_CAP_MJ
            && nearest_d >= LEAP_BESIDE_M
        {
            // For a way of this length the time it takes and the time to fly back after a miss are the least together.
            let square = LEAP_MISSES_M * beside_m * ship.leap_speed_mps / ship.cruise_speed_mps.max(20.0);
            let on_m = (square - beside_m * beside_m).max(0.0).sqrt();
            let cand = self.farther_behind(point, (level_m + on_m).clamp(LEAP_STANDOFF_M, SHADE_LENGTH_M));
            let diag_d = dist(from, cand);
            let check_d = if diag_d >= PURE_SHADE_COOL_LEAP_MIN_M {
                diag_d
            } else {
                nearest_d
            };
            if escape_shade_uses_leap(self, check_d, is_pure_shade, self.indoors, Some(self.cap_mj)) {
                diag_opt = Some((on_m, cand));
            }
        }
        let (least_m, on_m) = match diag_opt {
            Some((on_m, _)) => (LEAP_STANDOFF_M, on_m),
            None => (0.0, 0.0),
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

    /// Builds a `ThermalModel` carrying this ship's live `tau_heat_s`, `tau_cool_s`, and per-mode
    /// engine heat offsets.
    pub fn thermal_model(&self) -> crate::thermal::ThermalModel {
        crate::thermal::ThermalModel {
            tau_heat_s: if self.tau_heat_s > 1.0 {
                self.tau_heat_s
            } else {
                crate::thermal::DEFAULT_TAU_HEAT_S
            },
            tau_cool_s: if self.tau_cool_s > 1.0 {
                self.tau_cool_s
            } else {
                crate::thermal::DEFAULT_TAU_HEAT_S
            },
            flight_offset_k: self.flight_offset_k.max(0.0),
            idle_offset_k: self.idle_offset_k.max(0.0),
            leap_offset_k: self.leap_offset_k.max(0.0),
            cast_offset_k: self.cast_offset_k.max(0.0),
            sunlit_external_k: self.sunlit_external_k,
            ..crate::thermal::ThermalModel::default()
        }
    }

    pub fn effective_sublight_offset_k(&self, cal: &SafetyCalibration) -> f64 {
        if (self.flight_offset_k - crate::thermal::DEFAULT_FLIGHT_HEAT_OFFSET_K).abs() > 1e-6 {
            self.flight_offset_k.max(0.0)
        } else {
            cal.sublight_heat_offset_k
        }
    }

    pub(crate) fn effective_idle_offset_k(&self, cal: &SafetyCalibration) -> f64 {
        if (self.idle_offset_k - crate::thermal::DEFAULT_IDLE_HEAT_OFFSET_K).abs() > 1e-6 {
            self.idle_offset_k.max(0.0)
        } else {
            cal.idle_heat_offset_k
        }
    }

    pub(crate) fn effective_leap_offset_k(&self, cal: &SafetyCalibration) -> f64 {
        if (self.leap_offset_k - crate::thermal::DEFAULT_LEAP_HEAT_OFFSET_K).abs() > 1e-6 {
            self.leap_offset_k.max(0.0)
        } else {
            cal.leap_heat_offset_k
        }
    }
}

fn default_world_flight_offset_k() -> f64 {
    crate::thermal::DEFAULT_FLIGHT_HEAT_OFFSET_K
}

fn default_world_idle_offset_k() -> f64 {
    crate::thermal::DEFAULT_IDLE_HEAT_OFFSET_K
}

fn default_world_leap_offset_k() -> f64 {
    crate::thermal::DEFAULT_LEAP_HEAT_OFFSET_K
}

fn default_world_cast_offset_k() -> f64 {
    crate::thermal::DEFAULT_CAST_HEAT_OFFSET_K
}

fn ship_powered_default() -> bool {
    true
}

fn root_04() -> f64 {
    DEFAULT_ROOT_TURN_RADIUS_M
}

fn default_leap_min_push_s() -> f64 {
    crate::leap::DEFAULT_LEAP_MIN_PUSH_S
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
            leap_min_push_s: crate::leap::DEFAULT_LEAP_MIN_PUSH_S,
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
            flight_offset_k: crate::thermal::DEFAULT_FLIGHT_HEAT_OFFSET_K,
            idle_offset_k: crate::thermal::DEFAULT_IDLE_HEAT_OFFSET_K,
            leap_offset_k: crate::thermal::DEFAULT_LEAP_HEAT_OFFSET_K,
            cast_offset_k: crate::thermal::DEFAULT_CAST_HEAT_OFFSET_K,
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
            max_shell_injuries: 0.0,
            cast_can_escape_by_cast: false,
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
            indoors: false,
            shade_leap_blocked: false,
            planned_flight: None,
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
        /// Expected external temperature at destination (K) for blind-arrival simulation.
        dest_external_k: f64,
        /// True only when `dest_external_k` came explicitly from `get_cast_quote` rather than a
        /// local origin fallback (so a ship escaping > 800 K heat is never blocked by its own
        /// origin temperature when a quote omits destination temperature).
        dest_external_k_known: bool,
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
    /// Whether the ship gets there alive, also with an empty capacitor and on engines for the rest of the way.
    #[serde(default)]
    pub arrives_alive: bool,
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
    /// How two plans compare that both miss certified safety. The one that brings the ship into shade alive wins, and
    /// between two of those the injuries decide. If neither does, a longer life wins (never ties under heavy DPS).
    pub(crate) fn cmp_unsafe(&self, other: &Self) -> Ordering {
        if self.survived_to_safe || other.survived_to_safe || (self.arrives_alive && other.arrives_alive) {
            return Ordering::Equal;
        }
        self.arrives_alive
            .cmp(&other.arrives_alive)
            .then_with(|| f64_cmp_asc(self.survival_time_s, other.survival_time_s))
            .then_with(|| (!self.is_hold).cmp(&(!other.is_hold)))
    }

    /// Lexicographic preference: returns `Ordering::Greater` when `self` is BETTER than `other`.
    /// Order:
    /// 1. `survived_to_safe` (true > false)
    /// 2. If `!survived_to_safe`: [`Self::cmp_unsafe`]
    /// 3. Lower `new_shell_injuries`
    /// 4. Lower `hull_lost_frac`
    /// 5. `certified` (true > false)
    /// 6. `!in_kill_zone` (clean cover > kill-zone cover; only after survival & injuries!)
    /// 7. Fewer `salves_used`
    /// 8. Shorter `time_to_safe_s`
    pub fn cmp_better(&self, other: &Self) -> Ordering {
        self.survived_to_safe
            .cmp(&other.survived_to_safe)
            .then_with(|| self.cmp_unsafe(other))
            .then_with(|| f64_cmp_desc(self.new_shell_injuries, other.new_shell_injuries))
            .then_with(|| f64_cmp_desc(self.hull_lost_frac, other.hull_lost_frac))
            // (a salve is cheaper than heat grace near its limit: on 2026-12-19 a plan without one, at
            // grace 0.9, hid the certified plan with salves and cut a trip halfway)
            .then_with(|| self.certified.cmp(&other.certified))
            .then_with(|| (!self.in_kill_zone).cmp(&(!other.in_kill_zone)))
            .then_with(|| other.salves_used.cmp(&self.salves_used))
            .then_with(|| {
                let self_eff = self.time_to_safe_s + if self.from_atlas_fallback { 60.0 } else { 0.0 };
                let other_eff = other.time_to_safe_s + if other.from_atlas_fallback { 60.0 } else { 0.0 };
                f64_cmp_desc(self_eff, other_eff)
            })
            .then_with(|| (!self.from_atlas_fallback).cmp(&(!other.from_atlas_fallback)))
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
