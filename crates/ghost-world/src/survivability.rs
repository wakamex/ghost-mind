//! Combined pre-flight survivability check shared by `gmind` and the fleet coordinator.
//!
//! Pure, synchronous, zero-I/O evaluation of a whole order against ship state (`TripHeatShip` and
//! `LeapShipParams`), map (`Atlas`), fuel policy, collision look, enemy intel, and home emergency
//! Shell status. Returns one structured [`PartFinding`] for each of the six survivability checks:
//!
//! 1. [`CheckPart::Heat`] - whole-order thermal projection via [`trip_heat`] and
//!    [`point_flight_heat_legs`] (always counting sunlight between shades).
//! 2. [`CheckPart::Fuel`] - outbound Leap/cast burn plus return casts and reserve.
//! 3. [`CheckPart::Collisions`] - obstacle clearance along the path (blank/missing look is
//!    [`CheckVerdict::Unknown`], never [`CheckVerdict::Fine`]).
//! 4. [`CheckPart::Enemies`] - hostile contacts intersecting route segments or destinations
//!    (unlocated hostile contacts or unlocated route legs are [`CheckVerdict::Unknown`]).
//! 5. [`CheckPart::WayOut`] - survivable reachable safe shade or escape-cast capability from every
//!    point visited along the order if a step fails.
//! 6. [`CheckPart::EmergencyShell`] - advisory-only check for an emergency Shell at home (warns,
//!    never refuses).

use crate::atlas::{Atlas, AtlasShade};
use crate::leap::{LeapShipParams, simulate_leap_leg};
use crate::safety_filter::SafetyCalibration;
use crate::shapes::{Vec3, add, dot, norm, scale, sub};
use crate::thermal::{
    HEAT_GRACE_FILL_S, HeatOffsetMode, LEAP_STOP_SHORT_TAIL_M, SAFE_PEAK_GRACE, SHADOW_TEMP_K,
    TripHeat, TripHeatLeg, TripHeatShip, point_flight_heat_legs, seconds_to_temp, trip_heat,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;
use std::time::Instant;

/// Distance above which point flights normally use Leap when online (12 km).
pub const SURVIVABILITY_LEAP_FROM_M: f64 = 12_000.0;
/// Minimum distance for a hot or `leap: true` Leap (4 km).
pub const SURVIVABILITY_HOT_LEAP_FROM_M: f64 = 4_000.0;
/// Distance within which a point counts as inside a known atlas shade (250 m).
pub const SURVIVABILITY_SHADE_RADIUS_M: f64 = 250.0;
/// Default maximum distance to a known shade that counts as a reachable way out (2,000 km).
pub const DEFAULT_WAY_OUT_SHADE_RADIUS_M: f64 = 2_000_000.0;
/// Default standoff radius around a hostile contact when the caller omits `threat_radius_m` (50 km).
pub const DEFAULT_ENEMY_THREAT_RADIUS_M: f64 = 50_000.0;
/// Minimum obstacle clearance (m) before the collision check emits a warning.
pub const COLLISION_WARN_CLEARANCE_M: f64 = 60.0;
/// Settling horizon in thermal time constants for indefinite stays.
const SETTLED_TAU_MULT: f64 = 10.0;

/// Verdict for one survivability part or for the whole order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckVerdict {
    Fine,
    Warn,
    Refuse,
    Unknown,
}

/// One of the six survivability check dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckPart {
    Heat,
    Fuel,
    Collisions,
    Enemies,
    WayOut,
    EmergencyShell,
}

impl CheckPart {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Heat => "heat",
            Self::Fuel => "fuel",
            Self::Collisions => "collisions",
            Self::Enemies => "enemies",
            Self::WayOut => "way_out",
            Self::EmergencyShell => "emergency_shell",
        }
    }
}

/// Finding returned for one survivability dimension.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartFinding {
    pub part: CheckPart,
    pub verdict: CheckVerdict,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_ts_ms: Option<u64>,
}

/// Complete report returned by [`evaluate_order_survivability`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurvivabilityReport {
    pub overall: CheckVerdict,
    pub findings: Vec<PartFinding>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trip_heat: Option<TripHeat>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_outbound_fuel_kg: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_return_fuel_kg: Option<f64>,
    /// Measured wall-clock duration of this check in microseconds.
    pub elapsed_us: u64,
}

impl SurvivabilityReport {
    /// Looks up the finding for a specific [`CheckPart`].
    pub fn finding(&self, part: CheckPart) -> Option<&PartFinding> {
        self.findings.iter().find(|f| f.part == part)
    }

    /// Returns true when the order may depart (`overall` is `Fine` or `Warn`).
    ///
    /// For normal orders (`is_escaping == false`), any non-advisory `Unknown` finding makes
    /// `overall` equal `Unknown`, holding departure. For escaping orders (`is_escaping == true`),
    /// `Unknown` findings stay `Unknown` in `findings` while `overall` becomes `Warn` unless a
    /// part explicitly returned `Refuse`, so missing destination data never traps an escaping ship.
    pub fn allows_departure(&self) -> bool {
        matches!(self.overall, CheckVerdict::Fine | CheckVerdict::Warn)
    }
}

/// Step representation shared between `gmind` typed steps and coordinator JSON step lists.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OrderStep {
    TravelPoint {
        point: Vec3,
        #[serde(default)]
        system: Option<String>,
        #[serde(default)]
        gap_m: Option<f64>,
        #[serde(default)]
        require_leap: bool,
    },
    RoutePoint {
        point: Vec3,
        #[serde(default)]
        system: Option<String>,
        #[serde(default)]
        gap_m: Option<f64>,
    },
    CastPoint {
        point: Vec3,
        #[serde(default)]
        system: Option<String>,
    },
    CastGate {
        gate_to: String,
    },
    JumpGate {
        gate_to: String,
    },
    Shade {
        #[serde(default)]
        radius_m: Option<f64>,
    },
    GoHome {
        #[serde(default)]
        system_id: Option<u64>,
        #[serde(default)]
        system_name: Option<String>,
        #[serde(default)]
        point: Option<Vec3>,
        #[serde(default = "default_true")]
        shade: bool,
    },
    LaidCast {
        #[serde(default)]
        system: Option<String>,
        #[serde(default)]
        point: Option<Vec3>,
        #[serde(default)]
        size_ls: Option<f64>,
    },
    Harvest {
        #[serde(default)]
        rock_kind: String,
    },
    /// Stationary step that keeps the ship in place (craft, refuel, wait, shield, install, etc.).
    Still {
        label: String,
        #[serde(default)]
        brief: bool,
    },
    /// Step whose target/path requires live space queries (dock, travel to object, wreck_round, etc.).
    LiveOnly {
        label: String,
        #[serde(default)]
        ends_shaded: bool,
    },
}

fn default_true() -> bool {
    true
}

/// Converts raw mission step JSON objects (as used by `fleet-coordinator` or saved mission files)
/// into [`OrderStep`] items for [`evaluate_order_survivability`].
pub fn steps_from_json(steps: &[Value]) -> Vec<OrderStep> {
    const BRIEF_STILL: &[&str] = &[
        "shield",
        "use",
        "refuel",
        "inspect",
        "set_module_online",
        "link_modules",
        "unlink_modules",
        "load_charge",
        "cast_quote",
        "look",
        "rename_ship",
        "set_assembly_power",
        "set_assembly_module_online",
    ];
    const LONGER_STILL: &[&str] = &[
        "wait",
        "wait_peer",
        "craft",
        "finish_orders",
        "recharge",
        "create_crown",
        "crown_shell",
        "install",
        "install_exterior",
        "uninstall",
        "move_module",
        "deliver_section",
        "detach_section",
        "move_cargo",
        "can_put",
        "can_take",
        "scan_around",
        "merge_section",
    ];

    let mut out = Vec::with_capacity(steps.len());
    for step in steps {
        let kind = match step["do"].as_str().unwrap_or("") {
            // Counts as the older step that flies the same way.
            "flight" => match step["to"].as_str().unwrap_or("") {
                "point" | "object" => "travel",
                "outside" => "route",
                "home" => "go_home",
                to @ ("shade" | "dock") => to,
                _ => "flight",
            },
            other => other,
        };
        let point = crate::shapes::parse_vec3(&step["point"]);
        let system = step["system"].as_str().map(str::to_owned);
        let gap_m = step["gap"].as_f64();
        let item = match kind {
            "travel" | "fly_to_point" if point.is_some() => OrderStep::TravelPoint {
                point: point.expect("checked"),
                system,
                gap_m,
                require_leap: step["leap"].as_bool().unwrap_or(false),
            },
            "route" if point.is_some() => OrderStep::RoutePoint {
                point: point.expect("checked"),
                system,
                gap_m,
            },
            "cast" if point.is_some() => OrderStep::CastPoint {
                point: point.expect("checked"),
                system,
            },
            "cast" if step["gate_to"].is_string() => OrderStep::CastGate {
                gate_to: step["gate_to"].as_str().unwrap_or_default().to_owned(),
            },
            "jump" if step["gate_to"].is_string() => OrderStep::JumpGate {
                gate_to: step["gate_to"].as_str().unwrap_or_default().to_owned(),
            },
            "shade" | "fly_to_shade" => OrderStep::Shade {
                radius_m: step["radius"].as_f64(),
            },
            "go_home" | "fly_home" => OrderStep::GoHome {
                system_id: step["system_id"].as_u64(),
                system_name: step["system_name"].as_str().map(str::to_owned),
                point,
                shade: step["shade"].as_bool().unwrap_or(true),
            },
            "laid_cast" => OrderStep::LaidCast {
                system,
                point,
                size_ls: step["size_ls"].as_f64(),
            },
            "harvest" => OrderStep::Harvest {
                rock_kind: step["kind"].as_str().unwrap_or_default().to_owned(),
            },
            k if BRIEF_STILL.contains(&k) => OrderStep::Still {
                label: k.to_owned(),
                brief: true,
            },
            k if LONGER_STILL.contains(&k) => OrderStep::Still {
                label: k.to_owned(),
                brief: false,
            },
            other => OrderStep::LiveOnly {
                label: other.to_owned(),
                ends_shaded: (other == "dock" && step["stay"].as_bool().unwrap_or(false))
                    || other == "wreck_round"
                    || (other == "travel" && step["shade"].as_bool().unwrap_or(false)),
            },
        };
        out.push(item);
    }
    out
}

/// Collision look input supplied to [`evaluate_order_survivability`].
///
/// A missing look or a blank look ("I see nothing" when contact may hide geometry) must report
/// `look_performed: false` or `blank_look: true` or `clear_of_obstacles: None`, which maps to
/// [`CheckVerdict::Unknown`] and never [`CheckVerdict::Fine`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CollisionLookInput {
    pub look_performed: bool,
    /// True when the game returned an empty/blank look around the ship ("I see nothing").
    #[serde(default)]
    pub blank_look: bool,
    #[serde(default)]
    pub clear_of_obstacles: Option<bool>,
    #[serde(default)]
    pub min_clearance_m: Option<f64>,
    #[serde(default)]
    pub obstacle_label: Option<String>,
    #[serde(default)]
    pub data_ts_ms: Option<u64>,
}

/// One known enemy or hostile contact for route-corridor screening.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnemyContactInput {
    pub name: String,
    #[serde(default)]
    pub system_id: Option<u64>,
    #[serde(default)]
    pub position: Option<Vec3>,
    #[serde(default)]
    pub threat_radius_m: f64,
    #[serde(default = "default_true")]
    pub hostile: bool,
    #[serde(default)]
    pub data_ts_ms: Option<u64>,
}

/// Home emergency Shell availability (advisory only: warns when absent, never refuses).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmergencyShellInput {
    #[serde(default)]
    pub has_emergency_shell_at_home: Option<bool>,
    #[serde(default)]
    pub data_ts_ms: Option<u64>,
}

/// Inputs to [`evaluate_order_survivability`].
#[derive(Debug, Clone)]
pub struct SurvivabilityInput<'a> {
    pub steps: &'a [OrderStep],
    pub ship: TripHeatShip,
    pub leap_params: Option<LeapShipParams>,
    pub current_system_id: Option<u64>,
    pub current_position: Option<Vec3>,
    /// Current external temperature (K); `None` when temperature telemetry is unavailable.
    pub current_external_k: Option<f64>,
    pub ship_data_ts_ms: Option<u64>,
    pub fuel_aboard_kg: Option<f64>,
    pub fuel_reserve_kg: f64,
    pub per_cast_fuel_kg: f64,
    pub return_casts: Option<u32>,
    pub atlas: Option<&'a Atlas>,
    pub atlas_ts_ms: Option<u64>,
    pub collision: Option<CollisionLookInput>,
    /// `None` means enemy visibility/intel is unavailable (`Unknown`). `Some(&[])` means intel was
    /// checked and no hostile contacts are known (`Fine` when route geometry is known).
    pub enemies: Option<&'a [EnemyContactInput]>,
    pub enemies_ts_ms: Option<u64>,
    pub emergency_shell: Option<EmergencyShellInput>,
    /// True when the ship is already escaping danger/overheat.
    pub is_escaping: bool,
    /// Maximum search radius (m) for a known atlas shade to count as a reachable way out.
    pub way_out_shade_radius_m: f64,
}

/// Shared Leap-vs-engines decision for a point leg of length `distance_m`.
pub fn should_use_leap_for_leg(
    params: &LeapShipParams,
    distance_m: f64,
    may_leap: bool,
    require_leap: bool,
    hot_on_engines: bool,
) -> bool {
    let has_leap = params.has_online_leap && params.online_boosters > 0;
    if !has_leap {
        return false;
    }
    if require_leap {
        return distance_m >= SURVIVABILITY_HOT_LEAP_FROM_M;
    }
    may_leap
        && (distance_m >= SURVIVABILITY_LEAP_FROM_M
            || (hot_on_engines && distance_m >= SURVIVABILITY_HOT_LEAP_FROM_M))
}

fn resolve_system_id(label: &str, atlas: Option<&Atlas>) -> Option<u64> {
    let trimmed = label.trim();
    if trimmed.is_empty() {
        return None;
    }
    trimmed
        .parse::<u64>()
        .ok()
        .filter(|&id| id != 0)
        .or_else(|| atlas.and_then(|at| at.system_id_by_name(trimmed)))
}

fn is_known_shade(atlas: Option<&Atlas>, sys_id: u64, pt: Vec3) -> Option<&AtlasShade> {
    atlas.and_then(|at| {
        at.system(sys_id)?
            .shades
            .iter()
            .filter(|s| norm(sub(s.point, pt)) <= SURVIVABILITY_SHADE_RADIUS_M)
            .min_by(|a, b| norm(sub(a.point, pt)).total_cmp(&norm(sub(b.point, pt))))
    })
}

fn safe_shades_in_system(atlas: &Atlas, sys_id: u64) -> Vec<Vec3> {
    let Some(sys) = atlas.system(sys_id) else {
        return Vec::new();
    };
    sys.safe_shades()
        .into_iter()
        .filter(|&pt| {
            !sys.kill_zones
                .iter()
                .any(|kz| norm(sub(pt, kz.position)) <= kz.radius_m)
        })
        .collect()
}

fn point_to_segment_distance_m(p: Vec3, a: Vec3, b: Vec3) -> f64 {
    let ab = sub(b, a);
    let len_sq = dot(ab, ab);
    if len_sq <= 1e-6 {
        return norm(sub(p, a));
    }
    let t = (dot(sub(p, a), ab) / len_sq).clamp(0.0, 1.0);
    let closest = add(a, scale(ab, t));
    norm(sub(p, closest))
}

/// Transit sunlight external temperature between `from` and `to`. Even when the ship starts and/or
/// ends in shade, transit crosses sunlit space between the two shades, so take the warmer sunlit
/// external temperature of both endpoints rather than `SHADOW_TEMP_K`.
fn transit_sunlit_k(
    atlas: Option<&Atlas>,
    sys_id: Option<u64>,
    from: Option<Vec3>,
    to: Vec3,
    cursor_ext_k: Option<f64>,
) -> Option<f64> {
    let from_sun = sys_id
        .zip(from)
        .and_then(|(s, p)| atlas?.landing_external_k(s, p, 0.0).ok());
    let to_sun = sys_id.and_then(|s| atlas?.landing_external_k(s, to, 0.0).ok());
    let current_sun = cursor_ext_k.filter(|&k| k > SHADOW_TEMP_K + 0.5);
    [current_sun, from_sun, to_sun]
        .into_iter()
        .flatten()
        .reduce(f64::max)
}

/// Checks an explicit step `system` tag against `cur_sys` and `atlas`.
/// Returns `Err` when the tag names another known system OR cannot be resolved to the current system
/// (matching live `wrong_system` refusal in `resolve.rs`).
fn check_step_system(
    sys_label: &str,
    cur_sys: Option<u64>,
    atlas: Option<&Atlas>,
    label: &str,
    kind: &str,
) -> Result<(), String> {
    let cur = match cur_sys {
        Some(id) => id,
        None => {
            return Err(format!(
                "{label}: wrong_system: {kind} point targets system \"{sys_label}\", but current solar system is unknown"
            ));
        }
    };
    match resolve_system_id(sys_label, atlas) {
        Some(want) if want == cur => Ok(()),
        Some(_) => Err(format!(
            "{label}: wrong_system: {kind} point belongs to system \"{sys_label}\", not current system {cur}"
        )),
        None => Err(format!(
            "{label}: wrong_system: {kind} point targets unknown system \"{sys_label}\" (current system is {cur})"
        )),
    }
}

/// Marks the pre-cast origin / previous leg with `starts_cast = true` so `trip_heat` verifies
/// cast charge heat in sunlight consistently across `CastPoint`, `CastGate`, and `LaidCast`.
fn mark_starts_cast(legs: &mut Vec<TripHeatLeg>, cursor_ext_k: Option<f64>) {
    if legs.is_empty()
        && let Some(cur_k) = cursor_ext_k
    {
        legs.push(TripHeatLeg {
            external_k: Some(cur_k),
            seconds: 0.0,
            offset: HeatOffsetMode::Idle,
            starts_cast: true,
            is_landing: false,
            label: Some("pre-cast origin".to_owned()),
        });
    } else if let Some(prev) = legs.last_mut() {
        prev.starts_cast = true;
    }
}

#[derive(Debug, Clone, Copy)]
enum RouteEvent {
    Segment { sys_id: u64, from: Vec3, to: Vec3 },
    Teleport { sys_id: u64, to: Vec3 },
    LeaveSystem { dest_sys: Option<u64> },
}

/// Evaluates whether a circular threat at `(threat_sys, c_pos, threat_r)` blocks the route or is
/// only behind the ship as it leaves the threat's radius or system.
///
/// Returns:
/// - `None` when the route starts and stays outside `threat_r`
/// - `Some((true, min_d, end_d))` to Refuse (route enters `threat_r`, stays inside `threat_r`,
///   moves closer while still inside `threat_r`, or comes back into `threat_r` after leaving)
/// - `Some((false, start_d, end_d))` to Warn (ship starts inside `threat_r`, exits `threat_r` or
///   leaves `threat_sys` without moving closer while inside, and never re-enters `threat_r`;
///   `end_d` is `f64::INFINITY` when the ship left `threat_sys`)
fn assess_threat_along_route(
    threat_sys: Option<u64>,
    c_pos: Vec3,
    threat_r: f64,
    origin: Option<(u64, Vec3)>,
    route_events: &[RouteEvent],
) -> Option<(bool, f64, f64)> {
    let origin_dist = origin.and_then(|(orig_sys, orig_pos)| {
        threat_sys
            .is_none_or(|s| s == orig_sys)
            .then(|| norm(sub(c_pos, orig_pos)))
    });
    let starts_inside = origin_dist.is_some_and(|d| d <= threat_r);

    if !starts_inside {
        let mut min_after_d = f64::INFINITY;
        let mut last_d = f64::INFINITY;
        for &ev in route_events {
            match ev {
                RouteEvent::Segment { sys_id, from, to }
                    if threat_sys.is_none_or(|s| s == sys_id) =>
                {
                    let d_seg = point_to_segment_distance_m(c_pos, from, to);
                    min_after_d = min_after_d.min(d_seg);
                    last_d = norm(sub(c_pos, to));
                }
                RouteEvent::Teleport { sys_id, to }
                    if threat_sys.is_none_or(|s| s == sys_id) =>
                {
                    let d_pt = norm(sub(c_pos, to));
                    min_after_d = min_after_d.min(d_pt);
                    last_d = d_pt;
                }
                _ => {}
            }
        }
        return (min_after_d <= threat_r).then_some((true, min_after_d, last_d));
    }

    let start_d = origin_dist.expect("checked starts_inside");
    let mut exited_radius = false;
    let mut refused = false;
    let mut min_d = start_d;
    let mut last_d_in_radius = start_d;
    let mut last_d: Option<f64> = None;

    for &ev in route_events {
        match ev {
            RouteEvent::Segment { sys_id, from, to } => {
                if !threat_sys.is_none_or(|s| s == sys_id) {
                    exited_radius = true;
                    last_d = None;
                    continue;
                }
                let d_seg = point_to_segment_distance_m(c_pos, from, to);
                let d_a = norm(sub(c_pos, from));
                let d_b = norm(sub(c_pos, to));
                min_d = min_d.min(d_seg);
                last_d = Some(d_b);
                if exited_radius {
                    if d_seg <= threat_r {
                        refused = true;
                    }
                } else {
                    if d_seg + 1e-3 < d_a || d_b + 1e-3 < d_a || d_seg + 1e-3 < start_d {
                        refused = true;
                    }
                    if d_b > threat_r {
                        exited_radius = true;
                    } else {
                        last_d_in_radius = d_b;
                    }
                }
            }
            RouteEvent::Teleport { sys_id, to } => {
                if !threat_sys.is_none_or(|s| s == sys_id) {
                    exited_radius = true;
                    last_d = None;
                    continue;
                }
                let d_pt = norm(sub(c_pos, to));
                min_d = min_d.min(d_pt);
                last_d = Some(d_pt);
                if exited_radius {
                    if d_pt <= threat_r {
                        refused = true;
                    }
                } else if d_pt > threat_r {
                    exited_radius = true;
                } else {
                    if d_pt + 1e-3 < last_d_in_radius || d_pt + 1e-3 < start_d {
                        refused = true;
                    }
                    last_d_in_radius = d_pt;
                }
            }
            RouteEvent::LeaveSystem { dest_sys } => {
                if let (Some(ts), Some(ds)) = (threat_sys, dest_sys) {
                    exited_radius = ds != ts;
                    last_d = None;
                }
            }
        }
    }

    if !refused && exited_radius {
        Some((false, start_d, last_d.unwrap_or(f64::INFINITY)))
    } else {
        Some((true, min_d, last_d.unwrap_or(start_d)))
    }
}

#[derive(Debug, Clone)]
struct CheckPoint {
    label: String,
    system_id: u64,
    pos: Vec3,
    external_k: Option<f64>,
    outbound_fuel_so_far_kg: f64,
    arrival_ship: TripHeatShip,
}

/// Computes the ship's thermal state upon arriving at a checkpoint after `legs` so WayOut evaluates
/// escape from that checkpoint's real arrival heat rather than the mission's starting temperature.
fn checkpoint_ship_after(
    base_ship: &TripHeatShip,
    legs: &[TripHeatLeg],
    dest_shaded: bool,
) -> TripHeatShip {
    let mut s = *base_ship;
    if !legs.is_empty()
        && let Ok(th) = trip_heat(base_ship, legs)
    {
        s.salves = s.salves.saturating_sub(th.salves_needed_zero_injury);
        if dest_shaded {
            s.internal_k = (SHADOW_TEMP_K + base_ship.thermal.idle_offset_k)
                .min(th.end_internal_k);
            s.heat_grace = 0.0;
            s.heat_triggered = false;
        } else {
            s.internal_k = th.end_internal_k;
            s.heat_grace = th.end_grace;
            s.heat_triggered |= th.triggers_injury;
        }
    }
    s
}

/// Evaluates all six survivability parts for an order in one pure, synchronous pass.
pub fn evaluate_order_survivability(input: &SurvivabilityInput<'_>) -> SurvivabilityReport {
    let started = Instant::now();
    let ship = input.ship;
    let crit_ceiling_k = SafetyCalibration::default().critical_temp_ceiling_k;
    let is_hot_now = input
        .current_external_k
        .is_some_and(|k| k >= ship.overheat_at_k)
        || ship.internal_k >= ship.overheat_at_k
        || ship.heat_triggered
        || ship.heat_grace > 0.0;
    let per_cast_kg = input.per_cast_fuel_kg.max(0.0);

    // Track route events, visited systems, and every checkpoint (for enemies and way-out).
    let mut route_events: Vec<RouteEvent> = Vec::new();
    let mut visited_systems: BTreeSet<u64> = BTreeSet::new();
    let mut way_out_points: Vec<CheckPoint> = Vec::new();
    let mut has_overheating_intermediate_stop = false;
    let origin_sys_pos = input.current_system_id.zip(input.current_position);
    if let Some(sys) = input.current_system_id {
        visited_systems.insert(sys);
        if let Some(pos) = input.current_position {
            way_out_points.push(CheckPoint {
                label: "origin".to_owned(),
                system_id: sys,
                pos,
                external_k: input.current_external_k,
                outbound_fuel_so_far_kg: 0.0,
                arrival_ship: ship,
            });
        }
    }

    let mut cursor_sys = input.current_system_id;
    let mut cursor_pos = input.current_position;
    let mut cursor_ext_k = input.current_external_k;
    let mut at_gate: Option<String> = None;
    let mut legs: Vec<TripHeatLeg> = Vec::new();
    let mut outbound_fuel_kg = 0.0_f64;
    let mut has_moving_step = false;
    let mut has_unlocated_route_leg = false;
    let mut heat_hard_refusal: Option<String> = None;
    let mut heat_unknown_reason: Option<String> = None;
    let mut fuel_unknown_reason: Option<String> = None;
    let mut only_cools = true;

    let settles_s = SETTLED_TAU_MULT * ship.thermal.tau_heat_s.max(ship.thermal.tau_cool_s);

    for (idx, step) in input.steps.iter().enumerate() {
        let label = format!("step {}", idx + 1);
        match step {
            OrderStep::TravelPoint { point, system, gap_m, require_leap } => {
                has_moving_step = true;
                if let Some(sys_label) = system.as_deref()
                    && let Err(msg) =
                        check_step_system(sys_label, cursor_sys, input.atlas, &label, "travel")
                {
                    heat_hard_refusal.get_or_insert(msg);
                    continue;
                }
                let dist_m = cursor_pos.map(|from| norm(sub(*point, from)));
                if let (Some(sys), Some(from)) = (cursor_sys, cursor_pos) {
                    route_events.push(RouteEvent::Segment { sys_id: sys, from, to: *point });
                } else {
                    if let Some(sys) = cursor_sys {
                        route_events.push(RouteEvent::Teleport { sys_id: sys, to: *point });
                    }
                    has_unlocated_route_leg = true;
                }
                let dest_shaded =
                    cursor_sys.is_some_and(|s| is_known_shade(input.atlas, s, *point).is_some());
                let dest_k = if dest_shaded {
                    Some(SHADOW_TEMP_K)
                } else {
                    cursor_sys.and_then(|s| input.atlas?.landing_external_k(s, *point, 0.0).ok())
                };
                // Always evaluate transit across open space using the sunlit temperature between
                // origin and destination, never SHADOW_TEMP_K from an endpoint shade.
                let leg_ext_k =
                    transit_sunlit_k(input.atlas, cursor_sys, cursor_pos, *point, cursor_ext_k);
                let gap = gap_m.unwrap_or(50.0).max(0.0);
                if input.leap_params.is_none() {
                    fuel_unknown_reason.get_or_insert_with(|| {
                        format!("{label}: Leap parameters unavailable for fuel estimate")
                    });
                }
                if let (Some(d), Some(params)) = (dist_m, input.leap_params.as_ref()) {
                    if *require_leap {
                        if !(params.has_online_leap && params.online_boosters > 0) {
                            heat_hard_refusal.get_or_insert_with(|| {
                                format!(
                                    "{label}: leap=true requires an online Leap and online Leap Booster"
                                )
                            });
                        } else if d < SURVIVABILITY_HOT_LEAP_FROM_M {
                            heat_hard_refusal.get_or_insert_with(|| {
                                format!(
                                    "{label}: leap=true target is {d:.0} m away (minimum {SURVIVABILITY_HOT_LEAP_FROM_M:.0} m)"
                                )
                            });
                        }
                    }
                    let hot_on_engines = leg_ext_k.is_some_and(|ext_k| {
                        let slow =
                            point_flight_heat_legs(params, d, gap, Some(ext_k), false, 0.0, None);
                        trip_heat(&ship, &slow)
                            .map(|th| th.peak_k >= ship.overheat_at_k)
                            .unwrap_or(false)
                    });
                    let use_leap =
                        should_use_leap_for_leg(params, d, true, *require_leap, hot_on_engines);
                    if use_leap {
                        let sim = simulate_leap_leg(params, d, LEAP_STOP_SHORT_TAIL_M, 0.8, false);
                        outbound_fuel_kg += sim.fuel_used_units.max(0.0);
                        only_cools = false;
                    }
                    if let Some(ext_k) = leg_ext_k {
                        if ext_k > SHADOW_TEMP_K + 0.5 {
                            only_cools = false;
                        }
                        legs.extend(point_flight_heat_legs(
                            params,
                            d,
                            gap,
                            Some(ext_k),
                            use_leap,
                            LEAP_STOP_SHORT_TAIL_M,
                            Some(format!("{label} travel")),
                        ));
                    } else {
                        heat_unknown_reason.get_or_insert_with(|| {
                            format!("{label}: sunlit external temperature unknown for transit")
                        });
                    }
                } else {
                    heat_unknown_reason.get_or_insert_with(|| {
                        format!("{label}: origin position or Leap parameters unknown")
                    });
                    if dist_m.is_none() {
                        fuel_unknown_reason.get_or_insert_with(|| {
                            format!("{label}: leg distance unknown for fuel estimate")
                        });
                    }
                }
                cursor_pos = Some(*point);
                cursor_ext_k = dest_k.or(leg_ext_k);
                if idx + 1 < input.steps.len()
                    && cursor_ext_k
                        .is_some_and(|k| k + ship.thermal.idle_offset_k >= ship.overheat_at_k)
                {
                    has_overheating_intermediate_stop = true;
                }
                if let Some(sys) = cursor_sys {
                    way_out_points.push(CheckPoint {
                        label: format!("{label} travel"),
                        system_id: sys,
                        pos: *point,
                        external_k: cursor_ext_k,
                        outbound_fuel_so_far_kg: outbound_fuel_kg,
                        arrival_ship: checkpoint_ship_after(&ship, &legs, dest_shaded),
                    });
                }
                at_gate = None;
            }
            OrderStep::RoutePoint { point, system, gap_m } => {
                has_moving_step = true;
                if let Some(sys_label) = system.as_deref()
                    && let Err(msg) =
                        check_step_system(sys_label, cursor_sys, input.atlas, &label, "route")
                {
                    heat_hard_refusal.get_or_insert(msg);
                    continue;
                }
                let dist_m = cursor_pos.map(|from| norm(sub(*point, from)));
                if let (Some(sys), Some(from)) = (cursor_sys, cursor_pos) {
                    route_events.push(RouteEvent::Segment { sys_id: sys, from, to: *point });
                } else {
                    if let Some(sys) = cursor_sys {
                        route_events.push(RouteEvent::Teleport { sys_id: sys, to: *point });
                    }
                    has_unlocated_route_leg = true;
                }
                let dest_shaded =
                    cursor_sys.is_some_and(|s| is_known_shade(input.atlas, s, *point).is_some());
                let dest_k = if dest_shaded {
                    Some(SHADOW_TEMP_K)
                } else {
                    cursor_sys.and_then(|s| input.atlas?.landing_external_k(s, *point, 0.0).ok())
                };
                // Transit between two shades crosses sunlight; never fall back to SHADOW_TEMP_K.
                let leg_ext_k =
                    transit_sunlit_k(input.atlas, cursor_sys, cursor_pos, *point, cursor_ext_k);
                let gap = gap_m.unwrap_or(50.0).max(0.0);
                if let (Some(d), Some(params), Some(ext_k)) =
                    (dist_m, input.leap_params.as_ref(), leg_ext_k)
                {
                    if ext_k > SHADOW_TEMP_K + 0.5 {
                        only_cools = false;
                    }
                    legs.extend(point_flight_heat_legs(
                        params,
                        d,
                        gap,
                        Some(ext_k),
                        false,
                        0.0,
                        Some(format!("{label} route")),
                    ));
                } else {
                    heat_unknown_reason.get_or_insert_with(|| {
                        format!("{label}: route distance, ship speed, or external temperature unknown")
                    });
                }
                cursor_pos = Some(*point);
                cursor_ext_k = dest_k.or(leg_ext_k);
                if idx + 1 < input.steps.len()
                    && cursor_ext_k
                        .is_some_and(|k| k + ship.thermal.idle_offset_k >= ship.overheat_at_k)
                {
                    has_overheating_intermediate_stop = true;
                }
                if let Some(sys) = cursor_sys {
                    way_out_points.push(CheckPoint {
                        label: format!("{label} route"),
                        system_id: sys,
                        pos: *point,
                        external_k: cursor_ext_k,
                        outbound_fuel_so_far_kg: outbound_fuel_kg,
                        arrival_ship: checkpoint_ship_after(&ship, &legs, dest_shaded),
                    });
                }
                at_gate = None;
            }
            OrderStep::CastPoint { point, system } => {
                has_moving_step = true;
                outbound_fuel_kg += per_cast_kg;
                only_cools = false;
                if let Some(sys_label) = system.as_deref()
                    && let Err(msg) =
                        check_step_system(sys_label, cursor_sys, input.atlas, &label, "cast")
                {
                    heat_hard_refusal.get_or_insert(msg);
                    continue;
                }
                if let Some(sys) = cursor_sys {
                    route_events.push(RouteEvent::Teleport { sys_id: sys, to: *point });
                } else {
                    has_unlocated_route_leg = true;
                }
                let dest_shaded =
                    cursor_sys.is_some_and(|s| is_known_shade(input.atlas, s, *point).is_some());
                let dest_k = if dest_shaded {
                    Some(SHADOW_TEMP_K)
                } else {
                    cursor_sys.and_then(|s| input.atlas?.landing_external_k(s, *point, 0.0).ok())
                };
                if let Some(ext_k) = dest_k {
                    mark_starts_cast(&mut legs, cursor_ext_k);
                    legs.push(TripHeatLeg {
                        external_k: Some(ext_k),
                        seconds: ship.cast_settle_s,
                        offset: HeatOffsetMode::Idle,
                        starts_cast: false,
                        is_landing: true,
                        label: Some(format!("{label} cast")),
                    });
                    cursor_ext_k = Some(ext_k);
                } else {
                    heat_unknown_reason.get_or_insert_with(|| {
                        format!("{label}: cast landing temperature unknown")
                    });
                    cursor_ext_k = None;
                }
                cursor_pos = Some(*point);
                if idx + 1 < input.steps.len()
                    && cursor_ext_k
                        .is_some_and(|k| k + ship.thermal.idle_offset_k >= ship.overheat_at_k)
                {
                    has_overheating_intermediate_stop = true;
                }
                if let Some(sys) = cursor_sys {
                    way_out_points.push(CheckPoint {
                        label: format!("{label} cast"),
                        system_id: sys,
                        pos: *point,
                        external_k: cursor_ext_k,
                        outbound_fuel_so_far_kg: outbound_fuel_kg,
                        arrival_ship: checkpoint_ship_after(&ship, &legs, dest_shaded),
                    });
                }
                at_gate = None;
            }
            OrderStep::CastGate { gate_to } => {
                has_moving_step = true;
                outbound_fuel_kg += per_cast_kg;
                only_cools = false;
                if let Some(sys) = cursor_sys
                    && let Some(at) = input.atlas
                {
                    if at.system_id_by_name(gate_to) == Some(sys) {
                        heat_hard_refusal.get_or_insert_with(|| {
                            format!("{label}: gate_to \"{gate_to}\" is the current solar system")
                        });
                        continue;
                    }
                    if let Some(lm) = at.find_landmark(sys, gate_to, Some("gate")) {
                        route_events.push(RouteEvent::Teleport { sys_id: sys, to: lm.position });
                        cursor_pos = Some(lm.position);
                    } else {
                        has_unlocated_route_leg = true;
                    }
                    match at.gate_landing_external_k(sys, gate_to, 0.0) {
                        Ok(ext_k) => {
                            mark_starts_cast(&mut legs, cursor_ext_k);
                            legs.push(TripHeatLeg {
                                external_k: Some(ext_k),
                                seconds: ship.cast_settle_s,
                                offset: HeatOffsetMode::Idle,
                                starts_cast: false,
                                is_landing: true,
                                label: Some(format!("{label} cast gate {gate_to}")),
                            });
                            cursor_ext_k = Some(ext_k);
                        }
                        Err(e) => {
                            heat_unknown_reason.get_or_insert_with(|| format!("{label}: {e}"));
                            cursor_ext_k = None;
                        }
                    }
                    if let Some(pos) = cursor_pos {
                        way_out_points.push(CheckPoint {
                            label: format!("{label} cast gate {gate_to}"),
                            system_id: sys,
                            pos,
                            external_k: cursor_ext_k,
                            outbound_fuel_so_far_kg: outbound_fuel_kg,
                            arrival_ship: checkpoint_ship_after(&ship, &legs, false),
                        });
                    }
                } else {
                    has_unlocated_route_leg = true;
                    heat_unknown_reason.get_or_insert_with(|| {
                        format!("{label}: atlas or system unknown for gate \"{gate_to}\"")
                    });
                    cursor_ext_k = None;
                }
                at_gate = Some(gate_to.clone());
            }
            OrderStep::JumpGate { gate_to } => {
                has_moving_step = true;
                has_unlocated_route_leg = true;
                only_cools = false;
                if at_gate.as_deref() != Some(gate_to.as_str()) {
                    outbound_fuel_kg += per_cast_kg;
                }
                let next_sys = resolve_system_id(gate_to, input.atlas);
                if let (Some(cur), Some(next)) = (cursor_sys, next_sys)
                    && cur == next
                {
                    heat_hard_refusal.get_or_insert_with(|| {
                        format!("{label}: gate_to \"{gate_to}\" is the current solar system")
                    });
                    continue;
                }
                if let Some(next) = next_sys {
                    visited_systems.insert(next);
                }
                route_events.push(RouteEvent::LeaveSystem { dest_sys: next_sys });
                if let (Some(cur), Some(next), Some(at)) = (cursor_sys, next_sys, input.atlas) {
                    let back = at.system(cur).map(|s| s.system_name.as_str()).unwrap_or("");
                    match at.gate_landing_external_k(next, back, 0.0) {
                        Ok(ext_k) => {
                            legs.push(TripHeatLeg {
                                external_k: Some(ext_k),
                                seconds: ship.cast_settle_s,
                                offset: HeatOffsetMode::Idle,
                                starts_cast: false,
                                is_landing: true,
                                label: Some(format!("{label} jump to {gate_to}")),
                            });
                            cursor_ext_k = Some(ext_k);
                        }
                        Err(e) => {
                            heat_unknown_reason.get_or_insert_with(|| format!("{label}: {e}"));
                            cursor_ext_k = None;
                        }
                    }
                } else {
                    heat_unknown_reason.get_or_insert_with(|| {
                        format!("{label}: destination system \"{gate_to}\" not in atlas")
                    });
                    cursor_ext_k = None;
                }
                cursor_sys = next_sys;
                cursor_pos = None;
                at_gate = None;
            }
            OrderStep::Shade { radius_m } => {
                if cursor_ext_k.is_some_and(|k| k <= SHADOW_TEMP_K + 0.5) {
                    continue;
                }
                has_moving_step = true;
                let max_r = radius_m.unwrap_or(DEFAULT_WAY_OUT_SHADE_RADIUS_M);
                let nearest = cursor_sys.zip(cursor_pos).and_then(|(s, from)| {
                    safe_shades_in_system(input.atlas?, s)
                        .into_iter()
                        .map(|pt| (pt, norm(sub(pt, from))))
                        .filter(|&(_, d)| d <= max_r)
                        .min_by(|a, b| a.1.total_cmp(&b.1))
                });
                if input.leap_params.is_none() {
                    fuel_unknown_reason.get_or_insert_with(|| {
                        format!("{label}: Leap parameters unavailable for shade fuel estimate")
                    });
                }
                if let (Some((shade_pt, d)), Some(params)) = (nearest, input.leap_params.as_ref()) {
                    let leg_ext_k = transit_sunlit_k(
                        input.atlas,
                        cursor_sys,
                        cursor_pos,
                        shade_pt,
                        cursor_ext_k,
                    );
                    if let (Some(s), Some(from)) = (cursor_sys, cursor_pos) {
                        route_events.push(RouteEvent::Segment { sys_id: s, from, to: shade_pt });
                    }
                    if let Some(ext_k) = leg_ext_k {
                        let hot_on_engines = ext_k >= ship.overheat_at_k;
                        let use_leap =
                            should_use_leap_for_leg(params, d, true, false, hot_on_engines);
                        if use_leap {
                            let sim =
                                simulate_leap_leg(params, d, LEAP_STOP_SHORT_TAIL_M, 0.8, false);
                            outbound_fuel_kg += sim.fuel_used_units.max(0.0);
                            only_cools = false;
                        }
                        if ext_k > SHADOW_TEMP_K + 0.5 {
                            only_cools = false;
                        }
                        legs.extend(point_flight_heat_legs(
                            params,
                            d,
                            50.0,
                            Some(ext_k),
                            use_leap,
                            LEAP_STOP_SHORT_TAIL_M,
                            Some(format!("{label} shade")),
                        ));
                    } else {
                        heat_unknown_reason.get_or_insert_with(|| {
                            format!("{label}: sunlit external temperature unknown for shade flight")
                        });
                    }
                    cursor_pos = Some(shade_pt);
                    cursor_ext_k = Some(SHADOW_TEMP_K);
                    if let Some(sys) = cursor_sys {
                        way_out_points.push(CheckPoint {
                            label: format!("{label} shade"),
                            system_id: sys,
                            pos: shade_pt,
                            external_k: cursor_ext_k,
                            outbound_fuel_so_far_kg: outbound_fuel_kg,
                            arrival_ship: checkpoint_ship_after(&ship, &legs, true),
                        });
                    }
                } else {
                    has_unlocated_route_leg = true;
                    heat_unknown_reason.get_or_insert_with(|| {
                        format!(
                            "{label}: no known safe atlas shade within {:.0} km",
                            max_r / 1_000.0
                        )
                    });
                }
            }
            OrderStep::GoHome { system_id, system_name, point, shade } => {
                has_moving_step = true;
                has_unlocated_route_leg = true;
                only_cools = false;
                let dest_sys = (*system_id).or_else(|| {
                    system_name
                        .as_deref()
                        .and_then(|n| resolve_system_id(n, input.atlas))
                });
                if let Some(ds) = dest_sys {
                    visited_systems.insert(ds);
                }
                if dest_sys.is_some() && dest_sys != cursor_sys {
                    outbound_fuel_kg += per_cast_kg;
                }
                fuel_unknown_reason.get_or_insert_with(|| {
                    format!("{label}: go_home multi-hop fuel burn requires live route")
                });
                heat_unknown_reason.get_or_insert_with(|| {
                    format!("{label}: go_home multi-hop thermal route requires live system/gate graph")
                });
                if let (Some(sys), Some(pt)) = (dest_sys, *point) {
                    route_events.push(RouteEvent::Teleport { sys_id: sys, to: pt });
                    if *shade || is_known_shade(input.atlas, sys, pt).is_some() {
                        cursor_ext_k = Some(SHADOW_TEMP_K);
                    } else if let Some(k) = input
                        .atlas
                        .and_then(|a| a.landing_external_k(sys, pt, 0.0).ok())
                    {
                        cursor_ext_k = Some(k);
                    } else {
                        heat_unknown_reason.get_or_insert_with(|| {
                            format!("{label}: go_home landing temperature unknown")
                        });
                    }
                } else {
                    route_events.push(RouteEvent::LeaveSystem { dest_sys });
                    heat_unknown_reason.get_or_insert_with(|| {
                        format!("{label}: go_home dynamic route requires live system/gate graph")
                    });
                }
                cursor_sys = dest_sys;
                cursor_pos = *point;
                at_gate = None;
            }
            OrderStep::LaidCast { system, point, size_ls } => {
                has_moving_step = true;
                outbound_fuel_kg += per_cast_kg;
                only_cools = false;
                let dest_sys = match system.as_deref() {
                    Some(sys_label) => {
                        let resolved = resolve_system_id(sys_label, input.atlas);
                        if resolved.is_none() {
                            has_unlocated_route_leg = true;
                            heat_unknown_reason.get_or_insert_with(|| {
                                format!(
                                    "{label}: laid_cast target system \"{sys_label}\" is unknown in atlas"
                                )
                            });
                        }
                        resolved
                    }
                    None => cursor_sys,
                };
                if let Some(ds) = dest_sys {
                    visited_systems.insert(ds);
                }
                let dest_k = if let (Some(sys), Some(pt)) = (dest_sys, *point) {
                    route_events.push(RouteEvent::Teleport { sys_id: sys, to: pt });
                    if is_known_shade(input.atlas, sys, pt).is_some() {
                        Some(SHADOW_TEMP_K)
                    } else {
                        input
                            .atlas
                            .and_then(|a| a.landing_external_k(sys, pt, 0.0).ok())
                    }
                } else if let (Some(sys), Some(ls), Some(at)) = (dest_sys, *size_ls, input.atlas) {
                    route_events.push(RouteEvent::LeaveSystem { dest_sys: Some(sys) });
                    has_unlocated_route_leg = true;
                    at.system(sys)
                        .and_then(|s| s.stars.first().copied())
                        .and_then(|star| {
                            at.landing_external_k(
                                sys,
                                [star[0] + ls * 299_792_458.0, star[1], star[2]],
                                0.0,
                            )
                            .ok()
                        })
                } else {
                    route_events.push(RouteEvent::LeaveSystem { dest_sys });
                    has_unlocated_route_leg = true;
                    None
                };
                // Always verify pre-cast charge heat at origin (matching CastPoint / CastGate).
                mark_starts_cast(&mut legs, cursor_ext_k);
                if let Some(ext_k) = dest_k {
                    legs.push(TripHeatLeg {
                        external_k: Some(ext_k),
                        seconds: ship.cast_settle_s,
                        offset: HeatOffsetMode::Idle,
                        starts_cast: false,
                        is_landing: true,
                        label: Some(format!("{label} laid_cast")),
                    });
                    cursor_ext_k = Some(ext_k);
                } else {
                    heat_unknown_reason.get_or_insert_with(|| {
                        format!("{label}: laid_cast landing temperature unknown")
                    });
                    cursor_ext_k = None;
                }
                let dest_shaded = dest_sys
                    .zip(*point)
                    .is_some_and(|(s, pt)| is_known_shade(input.atlas, s, pt).is_some());
                cursor_sys = dest_sys;
                cursor_pos = *point;
                if idx + 1 < input.steps.len()
                    && cursor_ext_k
                        .is_some_and(|k| k + ship.thermal.idle_offset_k >= ship.overheat_at_k)
                {
                    has_overheating_intermediate_stop = true;
                }
                if let (Some(sys), Some(pt)) = (cursor_sys, cursor_pos) {
                    way_out_points.push(CheckPoint {
                        label: format!("{label} laid_cast"),
                        system_id: sys,
                        pos: pt,
                        external_k: cursor_ext_k,
                        outbound_fuel_so_far_kg: outbound_fuel_kg,
                        arrival_ship: checkpoint_ship_after(&ship, &legs, dest_shaded),
                    });
                }
                at_gate = None;
            }
            OrderStep::Harvest { .. } => {
                has_moving_step = true;
                has_unlocated_route_leg = true;
                only_cools = false;
                fuel_unknown_reason.get_or_insert_with(|| {
                    format!("{label}: harvest Leap/approach fuel burn is unknown offline")
                });
                if let Some(ext_k) = cursor_ext_k {
                    let ends_k = ext_k + ship.thermal.idle_offset_k;
                    if ends_k >= ship.overheat_at_k {
                        let inside_k = trip_heat(&ship, &legs)
                            .map(|th| th.end_internal_k)
                            .unwrap_or(ship.internal_k);
                        let warns_s = seconds_to_temp(
                            inside_k,
                            ends_k,
                            ship.overheat_at_k,
                            ship.thermal.tau_heat_s,
                        );
                        legs.push(TripHeatLeg {
                            external_k: Some(ext_k),
                            seconds: settles_s.min(warns_s).max(1.0),
                            offset: HeatOffsetMode::Idle,
                            starts_cast: false,
                            is_landing: false,
                            label: Some(format!("{label} harvest")),
                        });
                    }
                } else {
                    heat_unknown_reason.get_or_insert_with(|| {
                        format!("{label}: harvest external temperature unknown")
                    });
                }
                heat_unknown_reason.get_or_insert_with(|| {
                    format!("{label}: harvest targets live asteroids")
                });
            }
            OrderStep::Still { brief: true, .. } => {}
            OrderStep::Still { label: st_label, brief: false } => {
                if let Some(ext_k) = cursor_ext_k {
                    let ends_k = ext_k + ship.thermal.idle_offset_k;
                    if ends_k >= ship.overheat_at_k {
                        legs.push(TripHeatLeg {
                            external_k: Some(ext_k),
                            seconds: settles_s,
                            offset: HeatOffsetMode::Idle,
                            starts_cast: false,
                            is_landing: false,
                            label: Some(format!("{label} {st_label}")),
                        });
                    }
                }
            }
            OrderStep::LiveOnly { label: lv_label, ends_shaded } => {
                has_moving_step = true;
                has_unlocated_route_leg = true;
                fuel_unknown_reason.get_or_insert_with(|| {
                    format!("{label}: {lv_label} fuel burn is unknown offline")
                });
                heat_unknown_reason.get_or_insert_with(|| {
                    format!("{label}: {lv_label} target/path requires live space data")
                });
                if *ends_shaded {
                    cursor_ext_k = Some(SHADOW_TEMP_K);
                }
            }
        }
    }

    // Account for resting in hot sunlight at the end of the order (matching fleet-coordinator).
    if let Some(end_k) = cursor_ext_k
        && end_k + ship.thermal.idle_offset_k >= ship.overheat_at_k
        && heat_hard_refusal.is_none()
    {
        legs.push(TripHeatLeg {
            external_k: Some(end_k),
            seconds: settles_s,
            offset: HeatOffsetMode::Idle,
            starts_cast: false,
            is_landing: false,
            label: Some("post-order stay in sunlight".to_owned()),
        });
    }

    // 1. Heat finding (preserve trip_heat Err as Unknown rather than dropping it to Fine).
    let trip_eval: Option<Result<TripHeat, String>> =
        (!legs.is_empty()).then(|| trip_heat(&ship, &legs));
    let heat_ts = input.ship_data_ts_ms.or(input.atlas_ts_ms);
    let heat_finding = if let Some(refusal) = heat_hard_refusal {
        PartFinding {
            part: CheckPart::Heat,
            verdict: CheckVerdict::Refuse,
            reason: refusal,
            data_ts_ms: heat_ts,
        }
    } else if input.current_external_k.is_none() {
        PartFinding {
            part: CheckPart::Heat,
            verdict: CheckVerdict::Unknown,
            reason: "current external temperature is unknown".to_owned(),
            data_ts_ms: heat_ts,
        }
    } else if let Some(Err(err)) = trip_eval.as_ref() {
        PartFinding {
            part: CheckPart::Heat,
            verdict: CheckVerdict::Unknown,
            reason: format!("trip_heat could not evaluate thermal model: {err}"),
            data_ts_ms: heat_ts,
        }
    } else if let Some(Ok(ref th)) = trip_eval {
        let staying_overheats = input
            .current_external_k
            .is_some_and(|cur| cur + ship.thermal.idle_offset_k >= ship.overheat_at_k);
        let ends_strictly_cooler = cursor_ext_k
            .is_some_and(|ek| ek < input.current_external_k.unwrap_or(f64::INFINITY));
        let ends_below_overheat = cursor_ext_k
            .is_some_and(|ek| ek + ship.thermal.idle_offset_k < ship.overheat_at_k);
        let casts_can_start =
            th.can_start_outbound_casts && th.landings.iter().all(|l| l.can_start_cast);
        let shell_survives =
            ship.shell_points + f64::from(th.predicted_shell_injuries) < ship.shell_points_cap;
        let escaping_to_cooler = is_hot_now
            && input.is_escaping
            && ends_strictly_cooler
            && casts_can_start
            && th.peak_k < crit_ceiling_k
            && shell_survives;
        let cooling_from_hot_sun = is_hot_now
            && staying_overheats
            && ends_strictly_cooler
            && ends_below_overheat
            && !has_overheating_intermediate_stop
            && heat_unknown_reason.is_none()
            && casts_can_start
            && th.peak_k < crit_ceiling_k
            && shell_survives;
        let gets_cooler = escaping_to_cooler || cooling_from_hot_sun;
        if let Some(ref why) = th.refused
            && !gets_cooler
        {
            PartFinding {
                part: CheckPart::Heat,
                verdict: CheckVerdict::Refuse,
                reason: why.clone(),
                data_ts_ms: heat_ts,
            }
        } else if !(is_hot_now && only_cools) && th.peak_grace > SAFE_PEAK_GRACE && !gets_cooler {
            PartFinding {
                part: CheckPart::Heat,
                verdict: CheckVerdict::Refuse,
                reason: format!(
                    "peak internal {:.0} K above {:.0} K for {:.0} s (grace {:.2} > {:.2} of {:.0} s)",
                    th.peak_k,
                    ship.overheat_at_k,
                    th.seconds_above_overheat,
                    th.peak_grace,
                    SAFE_PEAK_GRACE,
                    HEAT_GRACE_FILL_S,
                ),
                data_ts_ms: heat_ts,
            }
        } else if let Some(unknown) = heat_unknown_reason.as_ref()
            && !escaping_to_cooler
        {
            PartFinding {
                part: CheckPart::Heat,
                verdict: CheckVerdict::Unknown,
                reason: unknown.clone(),
                data_ts_ms: heat_ts,
            }
        } else if gets_cooler
            && (input.is_escaping || th.refused.is_some() || th.peak_grace > SAFE_PEAK_GRACE)
        {
            PartFinding {
                part: CheckPart::Heat,
                verdict: CheckVerdict::Warn,
                reason: format!(
                    "{} to cooler space (peak {:.0} K, grace {:.2})",
                    if input.is_escaping {
                        "escaping overheat"
                    } else {
                        "leaving hot sunlight"
                    },
                    th.peak_k,
                    th.peak_grace
                ),
                data_ts_ms: heat_ts,
            }
        } else {
            PartFinding {
                part: CheckPart::Heat,
                verdict: CheckVerdict::Fine,
                reason: format!(
                    "within thermal budget (peak {:.0} K / {:.0} K, grace {:.2}, salves needed {})",
                    th.peak_k, ship.overheat_at_k, th.peak_grace, th.salves_needed_zero_injury
                ),
                data_ts_ms: heat_ts,
            }
        }
    } else if let Some(unknown) = heat_unknown_reason {
        PartFinding {
            part: CheckPart::Heat,
            verdict: CheckVerdict::Unknown,
            reason: unknown,
            data_ts_ms: heat_ts,
        }
    } else {
        PartFinding {
            part: CheckPart::Heat,
            verdict: CheckVerdict::Fine,
            reason: "order adds no thermal exposure".to_owned(),
            data_ts_ms: heat_ts,
        }
    };
    let trip_result = trip_eval.and_then(Result::ok);

    // 2. Fuel finding (outbound + return + reserve; refuse known shortfalls even when extra live
    //    burn is unknown, otherwise mark unknown burn / missing Leap params as Unknown).
    //    When escaping, only an outbound burn that exceeds fuel aboard refuses; a shortfall on
    //    return/reserve is a Warn so an escaping ship is never held in lethal sunlight.
    let return_fuel_kg = input.return_casts.map(|n| f64::from(n) * per_cast_kg);
    let fuel_finding = if !has_moving_step && outbound_fuel_kg <= 0.0 {
        PartFinding {
            part: CheckPart::Fuel,
            verdict: CheckVerdict::Fine,
            reason: "order does not move the ship or burn flight fuel".to_owned(),
            data_ts_ms: input.ship_data_ts_ms,
        }
    } else if let Some(aboard) = input.fuel_aboard_kg {
        let ret_kg = return_fuel_kg.unwrap_or(0.0);
        let reserve_kg = input.fuel_reserve_kg.max(0.0);
        let known_needed = outbound_fuel_kg + ret_kg + reserve_kg;
        if aboard + 1e-6 < outbound_fuel_kg {
            PartFinding {
                part: CheckPart::Fuel,
                verdict: CheckVerdict::Refuse,
                reason: format!(
                    "fuel shortfall for outbound leg: need {:.1} kg outbound, have {:.1} kg",
                    outbound_fuel_kg, aboard
                ),
                data_ts_ms: input.ship_data_ts_ms,
            }
        } else if aboard + 1e-6 < known_needed {
            if input.is_escaping {
                PartFinding {
                    part: CheckPart::Fuel,
                    verdict: CheckVerdict::Warn,
                    reason: format!(
                        "escaping ship covers outbound leg ({:.1} kg) but is short of return+reserve (need {:.1} kg: outbound {:.1} + return {:.1} + reserve {:.1}, have {:.1} kg)",
                        outbound_fuel_kg, known_needed, outbound_fuel_kg, ret_kg, reserve_kg, aboard
                    ),
                    data_ts_ms: input.ship_data_ts_ms,
                }
            } else {
                PartFinding {
                    part: CheckPart::Fuel,
                    verdict: CheckVerdict::Refuse,
                    reason: format!(
                        "fuel shortfall: need at least {:.1} kg (outbound {:.1} + return {:.1} + reserve {:.1}), have {:.1} kg",
                        known_needed, outbound_fuel_kg, ret_kg, reserve_kg, aboard
                    ),
                    data_ts_ms: input.ship_data_ts_ms,
                }
            }
        } else if let Some(why) = fuel_unknown_reason {
            PartFinding {
                part: CheckPart::Fuel,
                verdict: CheckVerdict::Unknown,
                reason: why,
                data_ts_ms: input.ship_data_ts_ms,
            }
        } else if has_moving_step && return_fuel_kg.is_none() {
            PartFinding {
                part: CheckPart::Fuel,
                verdict: CheckVerdict::Unknown,
                reason: "return_casts count is unknown; cannot verify return fuel".to_owned(),
                data_ts_ms: input.ship_data_ts_ms,
            }
        } else {
            PartFinding {
                part: CheckPart::Fuel,
                verdict: CheckVerdict::Fine,
                reason: format!(
                    "fuel covers trip and return (need {:.1} kg, have {:.1} kg, margin +{:.1} kg)",
                    known_needed,
                    aboard,
                    aboard - known_needed
                ),
                data_ts_ms: input.ship_data_ts_ms,
            }
        }
    } else {
        PartFinding {
            part: CheckPart::Fuel,
            verdict: CheckVerdict::Unknown,
            reason: "fuel aboard is unknown".to_owned(),
            data_ts_ms: input.ship_data_ts_ms,
        }
    };

    // 3. Collisions finding ("I see nothing" / blank look -> Unknown, never Fine).
    let collision_finding = if !has_moving_step {
        PartFinding {
            part: CheckPart::Collisions,
            verdict: CheckVerdict::Fine,
            reason: "order does not move the ship".to_owned(),
            data_ts_ms: input.collision.as_ref().and_then(|c| c.data_ts_ms),
        }
    } else if let Some(col) = input.collision.as_ref() {
        if !col.look_performed || col.blank_look || col.clear_of_obstacles.is_none() {
            PartFinding {
                part: CheckPart::Collisions,
                verdict: CheckVerdict::Unknown,
                reason: if col.blank_look {
                    "blank collision look ('I see nothing'); path clearance is unknown".to_owned()
                } else {
                    "no collision look performed for this route".to_owned()
                },
                data_ts_ms: col.data_ts_ms,
            }
        } else if col.clear_of_obstacles == Some(false)
            || col.min_clearance_m.is_some_and(|c| c <= 0.0)
        {
            let obs = col.obstacle_label.as_deref().unwrap_or("obstacle");
            let clr = col
                .min_clearance_m
                .map(|c| format!(" (clearance {c:.1} m)"))
                .unwrap_or_default();
            PartFinding {
                part: CheckPart::Collisions,
                verdict: CheckVerdict::Refuse,
                reason: format!("route blocked by {obs}{clr}"),
                data_ts_ms: col.data_ts_ms,
            }
        } else if let Some(c) = col.min_clearance_m
            && c < COLLISION_WARN_CLEARANCE_M
        {
            let obs = col.obstacle_label.as_deref().unwrap_or("obstacle");
            PartFinding {
                part: CheckPart::Collisions,
                verdict: CheckVerdict::Warn,
                reason: format!(
                    "close {obs} within {c:.1} m (< {COLLISION_WARN_CLEARANCE_M:.0} m)"
                ),
                data_ts_ms: col.data_ts_ms,
            }
        } else {
            PartFinding {
                part: CheckPart::Collisions,
                verdict: CheckVerdict::Fine,
                reason: col.min_clearance_m.map_or_else(
                    || "collision look clear".to_owned(),
                    |c| format!("collision look clear (min clearance {c:.0} m)"),
                ),
                data_ts_ms: col.data_ts_ms,
            }
        }
    } else {
        PartFinding {
            part: CheckPart::Collisions,
            verdict: CheckVerdict::Unknown,
            reason: "no collision look data supplied".to_owned(),
            data_ts_ms: None,
        }
    };

    // 4. Enemies finding along route segments and endpoints, covering BOTH live hostile contacts
    //    AND recorded atlas kill/hazard zones.
    //    - Hostile with position None in a route system (or with system_id None) -> Unknown.
    //    - Moving order with unknown ship/route coordinates (e.g. missing origin or post-jump) -> Unknown.
    //    - A route that starts inside a threat/zone radius and moves strictly farther away warns
    //      rather than refusing (so an escaping or departing ship is never trapped beside an enemy).
    let mut zone_refuse: Option<(String, f64, f64, Option<u64>)> = None;
    let mut zone_warn: Option<(String, f64, f64, Option<u64>)> = None;
    if let Some(atlas) = input.atlas {
        for &sys_id in &visited_systems {
            let Some(sys) = atlas.system(sys_id) else {
                continue;
            };
            let kill_iter = sys.kill_zones.iter().map(|z| {
                let r = if z.radius_m > 0.0 {
                    z.radius_m
                } else {
                    crate::PLAYER_KILL_ZONE_RADIUS_M
                };
                ("kill zone", z, r)
            });
            let hazard_iter = sys.hazard_zones.iter().map(|z| {
                let r = if z.radius_m > 0.0 {
                    z.radius_m
                } else {
                    crate::PLAYER_KILL_ZONE_RADIUS_M
                };
                ("hazard zone", z, r)
            });
            for (kind, zone, r) in kill_iter.chain(hazard_iter) {
                if let Some((refuse, dist_m, end_m)) = assess_threat_along_route(
                    Some(sys_id),
                    zone.position,
                    r,
                    origin_sys_pos,
                    &route_events,
                ) {
                    let ts = (zone.recorded_ms > 0)
                        .then_some(zone.recorded_ms)
                        .or(input.atlas_ts_ms);
                    let desc = if zone.label.is_empty() {
                        kind.to_owned()
                    } else {
                        format!("{kind} \"{}\"", zone.label)
                    };
                    if refuse {
                        if zone_refuse.as_ref().is_none_or(|(_, best, _, _)| dist_m < *best) {
                            zone_refuse = Some((desc, dist_m, r, ts));
                        }
                    } else if zone_warn.as_ref().is_none_or(|(_, best, _, _)| dist_m < *best) {
                        zone_warn = Some((desc, dist_m, end_m, ts));
                    }
                }
            }
        }
    }

    let enemies_finding = if let Some((desc, dist_m, r, ts)) = zone_refuse {
        PartFinding {
            part: CheckPart::Enemies,
            verdict: CheckVerdict::Refuse,
            reason: format!(
                "route enters recorded {desc} ({:.1} km from center, radius {:.1} km)",
                dist_m / 1_000.0,
                r / 1_000.0
            ),
            data_ts_ms: ts,
        }
    } else if let Some(contacts) = input.enemies {
        let mut closest_refuse: Option<(&EnemyContactInput, f64, f64)> = None;
        let mut closest_warn: Option<(&EnemyContactInput, f64, f64)> = None;
        let mut unlocated_hostile: Option<&EnemyContactInput> = None;
        for contact in contacts.iter().filter(|c| c.hostile) {
            let in_route_system = contact
                .system_id
                .is_none_or(|s| visited_systems.is_empty() || visited_systems.contains(&s));
            let Some(c_pos) = contact.position else {
                if in_route_system && unlocated_hostile.is_none() {
                    unlocated_hostile = Some(contact);
                }
                continue;
            };
            let threat_r = if contact.threat_radius_m > 0.0 {
                contact.threat_radius_m
            } else {
                DEFAULT_ENEMY_THREAT_RADIUS_M
            };
            if let Some((refuse, dist_m, end_m)) = assess_threat_along_route(
                contact.system_id,
                c_pos,
                threat_r,
                origin_sys_pos,
                &route_events,
            ) {
                if refuse {
                    if closest_refuse.is_none_or(|(_, best, _)| dist_m < best) {
                        closest_refuse = Some((contact, dist_m, threat_r));
                    }
                } else if closest_warn.is_none_or(|(_, best, _)| dist_m < best) {
                    closest_warn = Some((contact, dist_m, end_m));
                }
            }
        }
        if let Some((hit, dist_m, radius)) = closest_refuse {
            PartFinding {
                part: CheckPart::Enemies,
                verdict: CheckVerdict::Refuse,
                reason: format!(
                    "hostile \"{}\" lies {:.1} km from route (threat radius {:.1} km)",
                    hit.name,
                    dist_m / 1_000.0,
                    radius / 1_000.0
                ),
                data_ts_ms: hit.data_ts_ms.or(input.enemies_ts_ms),
            }
        } else if let Some(unloc) = unlocated_hostile {
            PartFinding {
                part: CheckPart::Enemies,
                verdict: CheckVerdict::Unknown,
                reason: format!(
                    "hostile \"{}\" is reported in the route's system without a known position",
                    unloc.name
                ),
                data_ts_ms: unloc.data_ts_ms.or(input.enemies_ts_ms),
            }
        } else if has_moving_step && (has_unlocated_route_leg || input.current_position.is_none()) {
            PartFinding {
                part: CheckPart::Enemies,
                verdict: CheckVerdict::Unknown,
                reason: "route or ship position is unknown for one or more moving legs; cannot verify enemy clearance".to_owned(),
                data_ts_ms: input.enemies_ts_ms,
            }
        } else if let Some((hit, start_d, end_d)) = closest_warn {
            PartFinding {
                part: CheckPart::Enemies,
                verdict: CheckVerdict::Warn,
                reason: if end_d.is_finite() {
                    format!(
                        "departing past hostile \"{}\" {:.1} km from start (route moves away to {:.1} km)",
                        hit.name,
                        start_d / 1_000.0,
                        end_d / 1_000.0
                    )
                } else {
                    format!(
                        "departing system past hostile \"{}\" {:.1} km from start",
                        hit.name,
                        start_d / 1_000.0
                    )
                },
                data_ts_ms: hit.data_ts_ms.or(input.enemies_ts_ms),
            }
        } else if let Some((desc, start_d, end_d, ts)) = zone_warn {
            PartFinding {
                part: CheckPart::Enemies,
                verdict: CheckVerdict::Warn,
                reason: if end_d.is_finite() {
                    format!(
                        "departing recorded {desc} ({:.1} km from center, moving out to {:.1} km)",
                        start_d / 1_000.0,
                        end_d / 1_000.0
                    )
                } else {
                    format!(
                        "departing system from recorded {desc} ({:.1} km from center)",
                        start_d / 1_000.0
                    )
                },
                data_ts_ms: ts,
            }
        } else {
            PartFinding {
                part: CheckPart::Enemies,
                verdict: CheckVerdict::Fine,
                reason: format!(
                    "no known hostiles intersecting route ({} contact(s) checked)",
                    contacts.len()
                ),
                data_ts_ms: input.enemies_ts_ms,
            }
        }
    } else {
        PartFinding {
            part: CheckPart::Enemies,
            verdict: CheckVerdict::Unknown,
            reason: "enemy intel unavailable".to_owned(),
            data_ts_ms: input.enemies_ts_ms,
        }
    };

    // 5. WayOut finding: check EVERY visited point along the order, requiring either a genuinely
    //    survivable flight to a safe atlas shade OR escape-cast capability with known fuel.
    let way_out_radius = if input.way_out_shade_radius_m > 0.0 {
        input.way_out_shade_radius_m
    } else {
        DEFAULT_WAY_OUT_SHADE_RADIUS_M
    };
    let way_out_ts = input.atlas_ts_ms.or(input.ship_data_ts_ms);
    let mut way_out_refusal: Option<String> = None;
    let mut way_out_unknown: Option<String> = None;
    let mut worst_shade_km = 0.0_f64;
    let mut used_escape_cast_fallback = false;

    if way_out_points.is_empty() {
        way_out_unknown = Some("ship position/system unknown; cannot verify a way out".to_owned());
    } else {
        for cp in &way_out_points {
            let can_cast_from_here = ship.has_cast_gear
                && input
                    .fuel_aboard_kg
                    .is_some_and(|f| f + 1e-6 >= cp.outbound_fuel_so_far_kg + per_cast_kg);
            let cast_fuel_unknown = ship.has_cast_gear && input.fuel_aboard_kg.is_none();

            let safe_shades = input
                .atlas
                .map(|at| safe_shades_in_system(at, cp.system_id))
                .unwrap_or_default();
            let nearest_safe = safe_shades
                .into_iter()
                .map(|pt| (pt, norm(sub(pt, cp.pos))))
                .filter(|&(_, d)| d <= way_out_radius)
                .min_by(|a, b| a.1.total_cmp(&b.1));

            let mut shade_survivable = false;
            let mut shade_unknown_here: Option<String> = None;

            if let Some((shade_pt, dist_m)) = nearest_safe {
                if dist_m <= SURVIVABILITY_SHADE_RADIUS_M {
                    shade_survivable = true;
                } else {
                    let transit_k = transit_sunlit_k(
                        input.atlas,
                        Some(cp.system_id),
                        Some(cp.pos),
                        shade_pt,
                        cp.external_k,
                    );
                    if let (Some(params), Some(ext_k)) = (input.leap_params.as_ref(), transit_k) {
                        let hot_on_engines = ext_k >= ship.overheat_at_k;
                        let use_leap =
                            should_use_leap_for_leg(params, dist_m, true, false, hot_on_engines);
                        let esc_legs = point_flight_heat_legs(
                            params,
                            dist_m,
                            50.0,
                            Some(ext_k),
                            use_leap,
                            LEAP_STOP_SHORT_TAIL_M,
                            Some(format!("way_out from {}", cp.label)),
                        );
                        match trip_heat(&cp.arrival_ship, &esc_legs) {
                            Ok(th)
                                if th.refused.is_none()
                                    && th.peak_grace <= SAFE_PEAK_GRACE
                                    && th.peak_k < crit_ceiling_k =>
                            {
                                shade_survivable = true;
                                worst_shade_km = worst_shade_km.max(dist_m / 1_000.0);
                            }
                            Ok(_) => {
                                // Shade exists within radius, but flying there on current propulsion overheats.
                                shade_survivable = false;
                            }
                            Err(e) => {
                                shade_unknown_here = Some(format!(
                                    "{}: cannot verify shade reachability ({e})",
                                    cp.label
                                ));
                            }
                        }
                    } else {
                        shade_unknown_here = Some(format!(
                            "{}: Leap parameters or sunlit temperature unknown to verify reachability to shade {:.1} km away",
                            cp.label,
                            dist_m / 1_000.0
                        ));
                    }
                }
            } else if input.atlas.is_none() {
                shade_unknown_here = Some(format!("{}: atlas shades unavailable", cp.label));
            }

            if shade_survivable {
                continue;
            }
            if can_cast_from_here {
                used_escape_cast_fallback = true;
                continue;
            }
            if cast_fuel_unknown {
                way_out_unknown.get_or_insert_with(|| {
                    format!(
                        "{}: no survivable shade within {:.0} km and fuel is unknown to verify escape cast",
                        cp.label,
                        way_out_radius / 1_000.0
                    )
                });
                continue;
            }
            if let Some(unk) = shade_unknown_here {
                way_out_unknown.get_or_insert(unk);
                continue;
            }
            way_out_refusal.get_or_insert_with(|| {
                format!(
                    "{}: no survivable shade within {:.0} km and no escape cast available (cast_gear={}, fuel={})",
                    cp.label,
                    way_out_radius / 1_000.0,
                    ship.has_cast_gear,
                    input
                        .fuel_aboard_kg
                        .map_or_else(|| "unknown".to_owned(), |f| format!("{f:.1} kg"))
                )
            });
            break;
        }
    }

    let way_out_finding = if let Some(refusal) = way_out_refusal {
        PartFinding {
            part: CheckPart::WayOut,
            verdict: if input.is_escaping {
                CheckVerdict::Warn
            } else {
                CheckVerdict::Refuse
            },
            reason: refusal,
            data_ts_ms: way_out_ts,
        }
    } else if let Some(unk) = way_out_unknown {
        PartFinding {
            part: CheckPart::WayOut,
            verdict: CheckVerdict::Unknown,
            reason: unk,
            data_ts_ms: way_out_ts,
        }
    } else if has_moving_step && has_unlocated_route_leg {
        PartFinding {
            part: CheckPart::WayOut,
            verdict: CheckVerdict::Unknown,
            reason: "one or more moving legs have unknown coordinates; cannot verify a way out along the full order".to_owned(),
            data_ts_ms: way_out_ts,
        }
    } else if used_escape_cast_fallback {
        PartFinding {
            part: CheckPart::WayOut,
            verdict: CheckVerdict::Fine,
            reason: format!(
                "every checkpoint has a survivable shade or escape cast (cast gear online, >= {:.0} kg reserve)",
                per_cast_kg
            ),
            data_ts_ms: way_out_ts,
        }
    } else {
        PartFinding {
            part: CheckPart::WayOut,
            verdict: CheckVerdict::Fine,
            reason: format!(
                "survivable safe atlas shade within {:.1} km at all {} checkpoint(s)",
                worst_shade_km,
                way_out_points.len()
            ),
            data_ts_ms: way_out_ts,
        }
    };

    // 6. EmergencyShell finding (advisory only per debate 7826bc6c: warns, never refuses).
    let shell_finding = match input.emergency_shell.as_ref() {
        Some(EmergencyShellInput { has_emergency_shell_at_home: Some(true), data_ts_ms }) => {
            PartFinding {
                part: CheckPart::EmergencyShell,
                verdict: CheckVerdict::Fine,
                reason: "emergency Shell available at home".to_owned(),
                data_ts_ms: *data_ts_ms,
            }
        }
        Some(EmergencyShellInput { has_emergency_shell_at_home: Some(false), data_ts_ms }) => {
            PartFinding {
                part: CheckPart::EmergencyShell,
                verdict: CheckVerdict::Warn,
                reason: "no emergency Shell at home (advisory warning only)".to_owned(),
                data_ts_ms: *data_ts_ms,
            }
        }
        other => PartFinding {
            part: CheckPart::EmergencyShell,
            verdict: CheckVerdict::Unknown,
            reason: "emergency Shell status at home is unknown (advisory)".to_owned(),
            data_ts_ms: other.and_then(|o| o.data_ts_ms),
        },
    };

    let findings = vec![
        heat_finding,
        fuel_finding,
        collision_finding,
        enemies_finding,
        way_out_finding,
        shell_finding,
    ];

    let overall = if findings.iter().any(|f| f.verdict == CheckVerdict::Refuse) {
        CheckVerdict::Refuse
    } else if !input.is_escaping
        && findings
            .iter()
            .any(|f| f.part != CheckPart::EmergencyShell && f.verdict == CheckVerdict::Unknown)
    {
        CheckVerdict::Unknown
    } else if findings
        .iter()
        .any(|f| f.verdict == CheckVerdict::Warn || f.verdict == CheckVerdict::Unknown)
    {
        CheckVerdict::Warn
    } else {
        CheckVerdict::Fine
    };

    let elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);

    SurvivabilityReport {
        overall,
        findings,
        trip_heat: trip_result,
        estimated_outbound_fuel_kg: Some(outbound_fuel_kg),
        estimated_return_fuel_kg: return_fuel_kg,
        elapsed_us,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atlas::AtlasLandmark;
    use crate::thermal::ThermalModel;
    use serde_json::json;

    fn sample_atlas() -> Atlas {
        let mut atlas = Atlas::default();
        let sys = atlas.system_mut(42);
        sys.system_name = "SYS-TEST".to_owned();
        sys.stars = vec![[0.0, 0.0, 0.0]];
        // At 1.0e10 m -> ~680 K sunlit external temperature.
        sys.frostline_m = Some(1.0e10 * (680.0_f64 / 150.0).powi(2));
        sys.record_verified_shade(AtlasShade {
            point: [1.0e10, 20_000.0, 0.0],
            occluder_ball_id: String::new(),
            occluder_type_name: String::new(),
            external_k: 2.7,
            verified_ms: 1_700_000_000_000,
            notes: "Safe Shade".to_owned(),
        });
        sys.record_landmark(AtlasLandmark {
            name: "SYS-NEXT".to_owned(),
            kind: "gate".to_owned(),
            position: [1.0e10, 500_000.0, 0.0],
            to_system_id: Some(43),
            to_system_name: Some("SYS-NEXT".to_owned()),
            radius_m: None,
            frostline_m: None,
            sun_frostline_m: None,
        });
        atlas
    }

    fn base_ship(internal_k: f64, salves: u32, has_cast_gear: bool) -> TripHeatShip {
        TripHeatShip {
            internal_k,
            overheat_at_k: 500.0,
            heat_grace: 0.0,
            heat_triggered: false,
            heat_immune: false,
            salve_immune_s: 0.0,
            thermal: ThermalModel::default(),
            salves,
            salve_duration_s: 30.0,
            shell_points: 0.0,
            shell_points_cap: 100.0,
            shield_drop_s: 0.0,
            cast_settle_s: 20.0,
            cast_charge_s: 18.6,
            has_cast_gear,
            cast_heat_margin_k: None,
        }
    }

    fn base_leap(has_leap: bool) -> LeapShipParams {
        LeapShipParams {
            cruise_speed_mps: 75.0,
            leap_speed_mps: 4_000.0,
            has_online_leap: has_leap,
            online_boosters: if has_leap { 2 } else { 0 },
            agility: 1.5,
            brake_decel_mps2: 0.0,
            cap_mj: 250.0,
            cap_max_mj: 250.0,
            fuel_units: 400.0,
            leap_cap_drain_mw: 2.0,
            leap_fuel_rate_per_s: 0.029,
            mass_kg: 1_500_000.0,
        }
    }

    fn clear_collision() -> CollisionLookInput {
        CollisionLookInput {
            look_performed: true,
            blank_look: false,
            clear_of_obstacles: Some(true),
            min_clearance_m: Some(500.0),
            obstacle_label: None,
            data_ts_ms: Some(1_700_000_001_000),
        }
    }

    #[test]
    fn a_flight_is_judged_as_the_older_step_that_flies_the_same_way() {
        let point = [1.0e10, 20_000.0, 0.0];
        for (flight, older) in [
            (json!({"to": "point", "point": point, "system": "SYS", "gap": 40.0, "leap": true}), "travel"),
            (json!({"to": "object", "target": {"type": "Rock"}, "shade": true}), "travel"),
            (json!({"to": "shade", "radius": 9_000.0}), "shade"),
            (json!({"to": "dock", "target": "7", "stay": true}), "dock"),
            (json!({"to": "home", "system_id": 4, "shade": false}), "go_home"),
        ] {
            let (mut now, mut before) = (flight.clone(), flight);
            now["do"] = json!("flight");
            before["do"] = json!(older);
            assert_eq!(steps_from_json(&[now.clone()]), steps_from_json(&[before]), "{now}");
        }
    }

    #[test]
    fn survivability_passes_good_shaded_flight_and_runs_under_1ms() {
        let atlas = sample_atlas();
        let steps = steps_from_json(&[json!({"do": "travel", "point": [1.0e10, 20_000.0, 0.0]})]);
        let input = SurvivabilityInput {
            steps: &steps,
            ship: base_ship(60.0, 4, true),
            leap_params: Some(base_leap(true)),
            current_system_id: Some(42),
            current_position: Some([1.0e10, 0.0, 0.0]),
            current_external_k: Some(2.7),
            ship_data_ts_ms: Some(1_700_000_001_000),
            fuel_aboard_kg: Some(400.0),
            fuel_reserve_kg: 50.0,
            per_cast_fuel_kg: 170.0,
            return_casts: Some(1),
            atlas: Some(&atlas),
            atlas_ts_ms: Some(1_700_000_000_000),
            collision: Some(clear_collision()),
            enemies: Some(&[]),
            enemies_ts_ms: Some(1_700_000_001_000),
            emergency_shell: Some(EmergencyShellInput {
                has_emergency_shell_at_home: Some(true),
                data_ts_ms: Some(1_700_000_000_500),
            }),
            is_escaping: false,
            way_out_shade_radius_m: DEFAULT_WAY_OUT_SHADE_RADIUS_M,
        };

        let started = Instant::now();
        let mut last = evaluate_order_survivability(&input);
        for _ in 0..99 {
            last = evaluate_order_survivability(&input);
        }
        let per_call_us = started.elapsed().as_micros() / 100;
        assert!(per_call_us < 1_000, "expected < 1 ms per check, got {per_call_us} us");
        assert!(last.elapsed_us < 1_000, "reported elapsed_us={} >= 1000", last.elapsed_us);
        assert_eq!(last.overall, CheckVerdict::Fine, "{last:?}");
        assert!(last.allows_departure());
        assert_eq!(last.findings.len(), 6);
        assert!(last.findings.iter().all(|f| f.verdict == CheckVerdict::Fine));
    }

    #[test]
    fn survivability_refuses_hot_crawl_fuel_shortfall_blocked_path_enemy_and_no_way_out() {
        let atlas = sample_atlas();
        let hot_route = steps_from_json(&[json!({"do": "route", "point": [1.0e10, 15_000.0, 0.0]})]);
        let hostile = EnemyContactInput {
            name: "Raider Alpha".to_owned(),
            system_id: Some(42),
            position: Some([1.0e10, 7_500.0, 2_000.0]),
            threat_radius_m: 30_000.0,
            hostile: true,
            data_ts_ms: Some(1_700_000_001_500),
        };
        let enemies = [hostile];
        let empty_atlas = Atlas::default();
        let input = SurvivabilityInput {
            steps: &hot_route,
            ship: base_ship(350.0, 0, false),
            leap_params: Some(base_leap(true)),
            current_system_id: Some(42),
            current_position: Some([1.0e10, 0.0, 0.0]),
            current_external_k: Some(680.0),
            ship_data_ts_ms: Some(1_700_000_001_000),
            fuel_aboard_kg: Some(100.0),
            fuel_reserve_kg: 50.0,
            per_cast_fuel_kg: 170.0,
            return_casts: Some(1),
            atlas: Some(&empty_atlas),
            atlas_ts_ms: Some(1_700_000_000_000),
            collision: Some(CollisionLookInput {
                look_performed: true,
                blank_look: false,
                clear_of_obstacles: Some(false),
                min_clearance_m: Some(0.0),
                obstacle_label: Some("Shipyard Small".to_owned()),
                data_ts_ms: Some(1_700_000_001_200),
            }),
            enemies: Some(&enemies),
            enemies_ts_ms: Some(1_700_000_001_500),
            emergency_shell: Some(EmergencyShellInput {
                has_emergency_shell_at_home: Some(false),
                data_ts_ms: Some(1_700_000_000_500),
            }),
            is_escaping: false,
            way_out_shade_radius_m: DEFAULT_WAY_OUT_SHADE_RADIUS_M,
        };
        let rep = evaluate_order_survivability(&input);
        assert_eq!(rep.overall, CheckVerdict::Refuse);
        assert!(!rep.allows_departure());
        assert_eq!(rep.finding(CheckPart::Heat).unwrap().verdict, CheckVerdict::Refuse);
        assert_eq!(rep.finding(CheckPart::Fuel).unwrap().verdict, CheckVerdict::Refuse);
        assert_eq!(rep.finding(CheckPart::Collisions).unwrap().verdict, CheckVerdict::Refuse);
        assert_eq!(rep.finding(CheckPart::Enemies).unwrap().verdict, CheckVerdict::Refuse);
        assert_eq!(rep.finding(CheckPart::WayOut).unwrap().verdict, CheckVerdict::Refuse);
        // EmergencyShell must only WARN, never Refuse (debate 7826bc6c).
        assert_eq!(rep.finding(CheckPart::EmergencyShell).unwrap().verdict, CheckVerdict::Warn);

        // Escaping from overheat into known shade must NOT be trapped by Heat or WayOut.
        let escape_steps = steps_from_json(&[json!({"do": "travel", "point": [1.0e10, 20_000.0, 0.0]})]);
        let escape_input = SurvivabilityInput {
            steps: &escape_steps,
            ship: base_ship(480.0, 0, false),
            leap_params: Some(base_leap(true)),
            current_system_id: Some(42),
            current_position: Some([1.0e10, 0.0, 0.0]),
            current_external_k: Some(680.0),
            ship_data_ts_ms: Some(1_700_000_001_000),
            fuel_aboard_kg: Some(400.0),
            fuel_reserve_kg: 50.0,
            per_cast_fuel_kg: 170.0,
            return_casts: Some(1),
            atlas: Some(&atlas),
            atlas_ts_ms: Some(1_700_000_000_000),
            collision: Some(clear_collision()),
            enemies: Some(&[]),
            enemies_ts_ms: Some(1_700_000_001_500),
            emergency_shell: Some(EmergencyShellInput {
                has_emergency_shell_at_home: Some(false),
                data_ts_ms: Some(1_700_000_000_500),
            }),
            is_escaping: true,
            way_out_shade_radius_m: DEFAULT_WAY_OUT_SHADE_RADIUS_M,
        };
        let esc = evaluate_order_survivability(&escape_input);
        assert!(esc.allows_departure(), "escaping ship to known shade must be allowed: {esc:?}");
        assert_eq!(esc.finding(CheckPart::WayOut).unwrap().verdict, CheckVerdict::Fine);
    }

    #[test]
    fn survivability_treats_blank_look_and_missing_data_as_unknown_never_fine() {
        let steps = steps_from_json(&[json!({"do": "travel", "point": [1.0e10, 20_000.0, 0.0]})]);
        let input = SurvivabilityInput {
            steps: &steps,
            ship: base_ship(60.0, 2, false),
            leap_params: Some(base_leap(true)),
            current_system_id: Some(42),
            current_position: Some([1.0e10, 0.0, 0.0]),
            current_external_k: None,
            ship_data_ts_ms: None,
            fuel_aboard_kg: None,
            fuel_reserve_kg: 50.0,
            per_cast_fuel_kg: 170.0,
            return_casts: None,
            atlas: None,
            atlas_ts_ms: None,
            collision: Some(CollisionLookInput {
                look_performed: true,
                blank_look: true,
                clear_of_obstacles: None,
                min_clearance_m: None,
                obstacle_label: None,
                data_ts_ms: Some(1_700_000_001_000),
            }),
            enemies: None,
            enemies_ts_ms: None,
            emergency_shell: None,
            is_escaping: false,
            way_out_shade_radius_m: DEFAULT_WAY_OUT_SHADE_RADIUS_M,
        };
        let rep = evaluate_order_survivability(&input);
        assert_eq!(rep.overall, CheckVerdict::Unknown, "{rep:?}");
        for part in [
            CheckPart::Heat,
            CheckPart::Fuel,
            CheckPart::Collisions,
            CheckPart::Enemies,
            CheckPart::WayOut,
            CheckPart::EmergencyShell,
        ] {
            assert_eq!(
                rep.finding(part).unwrap().verdict,
                CheckVerdict::Unknown,
                "{part:?} must be Unknown when data is missing/blank: {rep:?}"
            );
        }
    }

    #[test]
    fn survivability_catches_shade_to_shade_sun_unlocated_hostiles_nan_heat_and_unreachable_way_out() {
        // A1: 100 km on engines between two known shades in a 680 K sun must Refuse Heat (never 2.7 K).
        let mut atlas = sample_atlas();
        let far_shade = [1.0e10, 100_000.0, 0.0];
        atlas.system_mut(42).record_verified_shade(AtlasShade {
            point: far_shade,
            occluder_ball_id: String::new(),
            occluder_type_name: String::new(),
            external_k: 2.7,
            verified_ms: 1_700_000_000_000,
            notes: "Far Shade".to_owned(),
        });
        let route_100km = steps_from_json(&[json!({"do": "route", "point": far_shade})]);
        fn base_in<'a>(steps: &'a [OrderStep], atlas: &'a Atlas) -> SurvivabilityInput<'a> {
            SurvivabilityInput {
                steps,
                ship: base_ship(60.0, 0, true),
                leap_params: Some(base_leap(false)),
                current_system_id: Some(42),
                current_position: Some([1.0e10, 0.0, 0.0]),
                current_external_k: Some(2.7),
                ship_data_ts_ms: Some(1_700_000_001_000),
                fuel_aboard_kg: Some(400.0),
                fuel_reserve_kg: 50.0,
                per_cast_fuel_kg: 170.0,
                return_casts: Some(1),
                atlas: Some(atlas),
                atlas_ts_ms: Some(1_700_000_000_000),
                collision: Some(clear_collision()),
                enemies: Some(&[]),
                enemies_ts_ms: Some(1_700_000_001_000),
                emergency_shell: Some(EmergencyShellInput {
                    has_emergency_shell_at_home: Some(true),
                    data_ts_ms: Some(1_700_000_000_500),
                }),
                is_escaping: false,
                way_out_shade_radius_m: DEFAULT_WAY_OUT_SHADE_RADIUS_M,
            }
        }
        let a1 = evaluate_order_survivability(&base_in(&route_100km, &atlas));
        assert_eq!(a1.finding(CheckPart::Heat).unwrap().verdict, CheckVerdict::Refuse, "{a1:?}");
        assert_eq!(a1.overall, CheckVerdict::Refuse, "{a1:?}");

        // A2: Hostile contact with position: None in route's system -> Enemies Unknown (overall Unknown).
        let unloc_hostile = [EnemyContactInput {
            name: "Unseen Raider".to_owned(),
            system_id: Some(42),
            position: None,
            threat_radius_m: 30_000.0,
            hostile: true,
            data_ts_ms: Some(1_700_000_001_500),
        }];
        let short_leap = steps_from_json(&[json!({"do": "travel", "point": [1.0e10, 20_000.0, 0.0]})]);
        let mut a2_in = base_in(&short_leap, &atlas);
        a2_in.leap_params = Some(base_leap(true));
        a2_in.enemies = Some(&unloc_hostile);
        let a2 = evaluate_order_survivability(&a2_in);
        assert_eq!(a2.finding(CheckPart::Enemies).unwrap().verdict, CheckVerdict::Unknown, "{a2:?}");
        assert_eq!(a2.overall, CheckVerdict::Unknown, "{a2:?}");

        // A3: trip_heat Err (NaN internal_k) -> Heat Unknown (never Fine).
        let mut a3_in = base_in(&short_leap, &atlas);
        a3_in.leap_params = Some(base_leap(true));
        a3_in.ship.internal_k = f64::NAN;
        let a3 = evaluate_order_survivability(&a3_in);
        assert_eq!(a3.finding(CheckPart::Heat).unwrap().verdict, CheckVerdict::Unknown, "{a3:?}");
        assert_eq!(a3.overall, CheckVerdict::Unknown, "{a3:?}");

        // B1: Enemies Unknown when ship position is None or after a JumpGate.
        let mut b1_in = base_in(&short_leap, &atlas);
        b1_in.leap_params = Some(base_leap(true));
        b1_in.current_position = None;
        let b1 = evaluate_order_survivability(&b1_in);
        assert_eq!(b1.finding(CheckPart::Enemies).unwrap().verdict, CheckVerdict::Unknown, "{b1:?}");

        let jump_steps = steps_from_json(&[
            json!({"do": "jump", "gate_to": "SYS-NEXT"}),
            json!({"do": "travel", "point": [1.0e10, 20_000.0, 0.0]}),
        ]);
        let mut b1_jump = base_in(&jump_steps, &atlas);
        b1_jump.leap_params = Some(base_leap(true));
        let b1j = evaluate_order_survivability(&b1_jump);
        assert_eq!(b1j.finding(CheckPart::Enemies).unwrap().verdict, CheckVerdict::Unknown, "{b1j:?}");

        // B2: Fuel Unknown without Leap params OR with LiveOnly/Harvest steps even when 221 >= 220.
        let mut b2_noleap = base_in(&short_leap, &atlas);
        b2_noleap.leap_params = None;
        let b2n = evaluate_order_survivability(&b2_noleap);
        assert_eq!(b2n.finding(CheckPart::Fuel).unwrap().verdict, CheckVerdict::Unknown, "{b2n:?}");

        let harvest_steps = steps_from_json(&[json!({"do": "harvest", "kind": "Nickel-iron"})]);
        let mut b2_live = base_in(&harvest_steps, &atlas);
        b2_live.leap_params = Some(base_leap(true));
        b2_live.fuel_aboard_kg = Some(221.0);
        let b2l = evaluate_order_survivability(&b2_live);
        assert_eq!(b2l.finding(CheckPart::Fuel).unwrap().verdict, CheckVerdict::Unknown, "{b2l:?}");

        // B3: WayOut Refuse for no-Leap no-cast ship in 680 K sun with shade 1,900 km away.
        let mut far_only_atlas = Atlas::default();
        let fsys = far_only_atlas.system_mut(42);
        fsys.system_name = "SYS-TEST".to_owned();
        fsys.stars = vec![[0.0, 0.0, 0.0]];
        fsys.frostline_m = Some(1.0e10 * (680.0_f64 / 150.0).powi(2));
        fsys.record_verified_shade(AtlasShade {
            point: [1.0e10, 1_900_000.0, 0.0],
            occluder_ball_id: String::new(),
            occluder_type_name: String::new(),
            external_k: 2.7,
            verified_ms: 1_700_000_000_000,
            notes: "Too Far Shade".to_owned(),
        });
        let short_step = steps_from_json(&[json!({"do": "route", "point": [1.0e10, 100.0, 0.0]})]);
        let mut b3_far = base_in(&short_step, &far_only_atlas);
        b3_far.ship = base_ship(200.0, 0, false);
        b3_far.current_external_k = Some(680.0);
        let b3f = evaluate_order_survivability(&b3_far);
        assert_eq!(b3f.finding(CheckPart::WayOut).unwrap().verdict, CheckVerdict::Refuse, "{b3f:?}");

        // B4: WayOut checks intermediate points too, not just final point.
        let mut mid_atlas = Atlas::default();
        let msys = mid_atlas.system_mut(42);
        msys.system_name = "SYS-TEST".to_owned();
        msys.stars = vec![[0.0, 0.0, 0.0]];
        msys.frostline_m = Some(1.0e10 * (680.0_f64 / 150.0).powi(2));
        msys.record_verified_shade(AtlasShade {
            point: [1.0e10, 0.0, 0.0],
            occluder_ball_id: String::new(),
            occluder_type_name: String::new(),
            external_k: 2.7,
            verified_ms: 1_700_000_000_000,
            notes: "Start Shade".to_owned(),
        });
        // Ship starts at origin shade, casts to an exposed midpoint 5,000 km away with no shade,
        // then casts back to origin shade. No cast gear (simulated mid-trip failure) -> WayOut Refuses!
        let two_hop = steps_from_json(&[
            json!({"do": "cast", "point": [1.0e10, 5_000_000.0, 0.0]}),
            json!({"do": "cast", "point": [1.0e10, 0.0, 0.0]}),
        ]);
        let mut b4_mid = base_in(&two_hop, &mid_atlas);
        b4_mid.ship = base_ship(60.0, 0, false);
        let b4m = evaluate_order_survivability(&b4_mid);
        assert_eq!(b4m.finding(CheckPart::WayOut).unwrap().verdict, CheckVerdict::Refuse, "{b4m:?}");

        // B5: WayOut returns Unknown (NOT Refuse) when cast gear is present and only fuel is unknown.
        let mut b5_fuel = base_in(&short_step, &far_only_atlas);
        b5_fuel.ship = base_ship(200.0, 0, true);
        b5_fuel.current_external_k = Some(680.0);
        b5_fuel.fuel_aboard_kg = None;
        let b5u = evaluate_order_survivability(&b5_fuel);
        assert_eq!(b5u.finding(CheckPart::WayOut).unwrap().verdict, CheckVerdict::Unknown, "{b5u:?}");

        // Review round 2 A: Escaping ship in 680 K sun at 480 K inside, shade 100 km off, 400 kg
        // aboard (short of 541 kg return+reserve, but easily covers 1 kg outbound Leap to shade),
        // is_escaping=true, step shade -> Heat Warn, Fuel Warn, allows_departure == true.
        let mut esc_atlas = Atlas::default();
        let esys = esc_atlas.system_mut(42);
        esys.system_name = "SYS-TEST".to_owned();
        esys.stars = vec![[0.0, 0.0, 0.0]];
        esys.frostline_m = Some(1.0e10 * (680.0_f64 / 150.0).powi(2));
        esys.record_verified_shade(AtlasShade {
            point: [1.0e10, 100_000.0, 0.0],
            occluder_ball_id: String::new(),
            occluder_type_name: String::new(),
            external_k: 2.7,
            verified_ms: 1_700_000_000_000,
            notes: "Escape Shade".to_owned(),
        });
        let shade_step = steps_from_json(&[json!({"do": "shade"})]);
        let mut esc_in = base_in(&shade_step, &esc_atlas);
        esc_in.ship = base_ship(480.0, 0, true);
        esc_in.leap_params = Some(base_leap(true));
        esc_in.current_external_k = Some(680.0);
        esc_in.fuel_aboard_kg = Some(400.0);
        esc_in.fuel_reserve_kg = 200.0;
        esc_in.return_casts = Some(2);
        esc_in.is_escaping = true;
        let esc_rep = evaluate_order_survivability(&esc_in);
        assert_eq!(esc_rep.finding(CheckPart::Heat).unwrap().verdict, CheckVerdict::Warn, "{esc_rep:?}");
        assert_eq!(esc_rep.finding(CheckPart::Fuel).unwrap().verdict, CheckVerdict::Warn, "{esc_rep:?}");
        assert!(esc_rep.allows_departure(), "escaping ship must not be held in lethal sun by return+reserve fuel: {esc_rep:?}");

        // Review round 2 B: Unresolvable system label on TravelPoint, RoutePoint, CastPoint
        // refuses wrong_system (never Fine).
        for step_json in [
            json!({"do": "travel", "system": "SYS-ELSEWHERE", "point": [1.0e10, 20_000.0, 0.0]}),
            json!({"do": "route", "system": "SYS-ELSEWHERE", "point": [1.0e10, 20_000.0, 0.0]}),
            json!({"do": "cast", "system": "SYS-ELSEWHERE", "point": [1.0e10, 20_000.0, 0.0]}),
        ] {
            let steps_elsewhere = steps_from_json(&[step_json]);
            let mut else_in = base_in(&steps_elsewhere, &atlas);
            else_in.leap_params = Some(base_leap(true));
            let else_rep = evaluate_order_survivability(&else_in);
            assert_eq!(else_rep.finding(CheckPart::Heat).unwrap().verdict, CheckVerdict::Refuse, "{else_rep:?}");
            assert!(!else_rep.allows_departure(), "{else_rep:?}");
        }

        // Smaller 1: GoHome with shaded point in atlas still reports Heat Unknown (not Fine).
        let gh_steps = steps_from_json(&[json!({
            "do": "go_home",
            "system_id": 42,
            "point": [1.0e10, 0.0, 0.0],
            "shade": true
        })]);
        let mut gh_in = base_in(&gh_steps, &atlas);
        gh_in.leap_params = Some(base_leap(true));
        let gh_rep = evaluate_order_survivability(&gh_in);
        assert_eq!(gh_rep.finding(CheckPart::Heat).unwrap().verdict, CheckVerdict::Unknown, "{gh_rep:?}");

        // Smaller 2: WayOut evaluates escape from checkpoint arrival temperature (not cold origin).
        let mut hot_stop_atlas = Atlas::default();
        let hsys = hot_stop_atlas.system_mut(42);
        hsys.system_name = "SYS-TEST".to_owned();
        hsys.stars = vec![[0.0, 0.0, 0.0]];
        hsys.frostline_m = Some(1.0e10 * (680.0_f64 / 150.0).powi(2));
        hsys.record_verified_shade(AtlasShade {
            point: [1.0e10, 0.0, 0.0],
            occluder_ball_id: String::new(),
            occluder_type_name: String::new(),
            external_k: 2.7,
            verified_ms: 1_700_000_000_000,
            notes: "Origin Shade".to_owned(),
        });
        // No-Leap, no-cast ship crawls 120 km into 680 K sun (arrives boiling); escaping 120 km
        // back to origin shade from that hot arrival state must refuse WayOut.
        let out_120km = steps_from_json(&[json!({"do": "route", "point": [1.0e10, 120_000.0, 0.0]})]);
        let mut hs_in = base_in(&out_120km, &hot_stop_atlas);
        hs_in.ship = base_ship(60.0, 0, false);
        hs_in.leap_params = Some(base_leap(false));
        let hs_rep = evaluate_order_survivability(&hs_in);
        assert_eq!(hs_rep.finding(CheckPart::WayOut).unwrap().verdict, CheckVerdict::Refuse, "{hs_rep:?}");

        // Review round 3 finding 1: laid_cast to unknown system SYS-ELSEWHERE must NOT fall back
        // to current system 42 (must be Unknown, never Fine), and laid_cast must mark starts_cast
        // on the pre-cast origin so charging in hot sunlight is checked.
        let lc_unknown = steps_from_json(&[json!({
            "do": "laid_cast",
            "system": "SYS-ELSEWHERE",
            "point": [1.0e10, 20_000.0, 0.0]
        })]);
        let mut lc_in = base_in(&lc_unknown, &atlas);
        lc_in.leap_params = Some(base_leap(true));
        lc_in.fuel_aboard_kg = Some(600.0);
        let lc_rep = evaluate_order_survivability(&lc_in);
        assert_eq!(lc_rep.finding(CheckPart::Heat).unwrap().verdict, CheckVerdict::Unknown, "{lc_rep:?}");
        assert!(!lc_rep.allows_departure(), "laid_cast to unknown system must not allow departure: {lc_rep:?}");

        let lc_hot_start = steps_from_json(&[json!({
            "do": "laid_cast",
            "system": "SYS-TEST",
            "point": [1.0e10, 20_000.0, 0.0]
        })]);
        let mut lc_hot_in = base_in(&lc_hot_start, &atlas);
        lc_hot_in.ship = base_ship(796.0, 0, true);
        lc_hot_in.current_external_k = Some(680.0);
        lc_hot_in.leap_params = Some(base_leap(true));
        lc_hot_in.fuel_aboard_kg = Some(600.0);
        let lc_hot_rep = evaluate_order_survivability(&lc_hot_in);
        assert_eq!(lc_hot_rep.finding(CheckPart::Heat).unwrap().verdict, CheckVerdict::Refuse, "{lc_hot_rep:?}");

        // Review round 3 finding 2: OrderStep::Shade from 295 K outside (inside a station) flying
        // 100 km on engines through 680 K sun must evaluate transit_sunlit_k (680 K) and Refuse.
        let mut station_shade_atlas = Atlas::default();
        let ssys = station_shade_atlas.system_mut(42);
        ssys.system_name = "SYS-TEST".to_owned();
        ssys.stars = vec![[0.0, 0.0, 0.0]];
        ssys.frostline_m = Some(1.0e10 * (680.0_f64 / 150.0).powi(2));
        ssys.record_verified_shade(AtlasShade {
            point: [1.0e10, 100_000.0, 0.0],
            occluder_ball_id: String::new(),
            occluder_type_name: String::new(),
            external_k: 2.7,
            verified_ms: 1_700_000_000_000,
            notes: "Far Shade".to_owned(),
        });
        let mut st_in = base_in(&shade_step, &station_shade_atlas);
        st_in.ship = base_ship(295.0, 0, false);
        st_in.leap_params = Some(base_leap(false));
        st_in.current_external_k = Some(295.0);
        let st_rep = evaluate_order_survivability(&st_in);
        assert_eq!(st_rep.finding(CheckPart::Heat).unwrap().verdict, CheckVerdict::Refuse, "{st_rep:?}");

        // Review round 3 finding 3: Escaping ship (or any ship departing) with hostile 10 km
        // behind start and shade 100 km ahead gets Enemies Warn and allows_departure == true.
        let behind_hostile = [EnemyContactInput {
            name: "Pursuer".to_owned(),
            system_id: Some(42),
            position: Some([1.0e10, -10_000.0, 0.0]),
            threat_radius_m: 30_000.0,
            hostile: true,
            data_ts_ms: Some(1_700_000_001_500),
        }];
        let mut esc_enemy_in = base_in(&shade_step, &esc_atlas);
        esc_enemy_in.ship = base_ship(200.0, 0, true);
        esc_enemy_in.leap_params = Some(base_leap(true));
        esc_enemy_in.current_external_k = Some(680.0);
        esc_enemy_in.fuel_aboard_kg = Some(400.0);
        esc_enemy_in.fuel_reserve_kg = 200.0;
        esc_enemy_in.return_casts = Some(2);
        esc_enemy_in.enemies = Some(&behind_hostile);
        esc_enemy_in.is_escaping = true;
        let esc_enemy_rep = evaluate_order_survivability(&esc_enemy_in);
        assert_eq!(esc_enemy_rep.finding(CheckPart::Enemies).unwrap().verdict, CheckVerdict::Warn, "{esc_enemy_rep:?}");
        assert!(esc_enemy_rep.allows_departure(), "escaping away from hostile behind ship must not be refused: {esc_enemy_rep:?}");

        // Review round 3 finding 4: Travel to a point inside a recorded atlas kill zone refuses
        // Enemies even when live contacts list is empty or None.
        let mut kz_atlas = atlas.clone();
        kz_atlas.system_mut(42).record_kill_zone(crate::atlas::AtlasZone {
            label: "Camp".to_owned(),
            position: [1.0e10, 20_000.0, 0.0],
            radius_m: 25_000.0,
            recorded_ms: 1_700_000_000_500,
            notes: String::new(),
        });
        let mut kz_in = base_in(&short_leap, &kz_atlas);
        kz_in.leap_params = Some(base_leap(true));
        kz_in.fuel_aboard_kg = Some(600.0);
        let kz_rep = evaluate_order_survivability(&kz_in);
        assert_eq!(kz_rep.finding(CheckPart::Enemies).unwrap().verdict, CheckVerdict::Refuse, "{kz_rep:?}");
        assert!(!kz_rep.allows_departure(), "{kz_rep:?}");
        // Even with enemies=None, recorded kill zone still refuses!
        kz_in.enemies = None;
        let kz_none_rep = evaluate_order_survivability(&kz_in);
        assert_eq!(kz_none_rep.finding(CheckPart::Enemies).unwrap().verdict, CheckVerdict::Refuse, "{kz_none_rep:?}");
    }

    #[test]
    fn survivability_allows_hot_shade_system_exit_and_outside_radius_turns_while_refusing_reentry() {
        fn probe_in<'a>(steps: &'a [OrderStep], atlas: &'a Atlas) -> SurvivabilityInput<'a> {
            SurvivabilityInput {
                steps,
                ship: base_ship(60.0, 4, true),
                leap_params: Some(base_leap(true)),
                current_system_id: Some(42),
                current_position: Some([1.0e10, 0.0, 0.0]),
                current_external_k: Some(2.7),
                ship_data_ts_ms: Some(1),
                fuel_aboard_kg: Some(800.0),
                fuel_reserve_kg: 50.0,
                per_cast_fuel_kg: 170.0,
                return_casts: Some(1),
                atlas: Some(atlas),
                atlas_ts_ms: Some(1),
                collision: Some(clear_collision()),
                enemies: Some(&[]),
                enemies_ts_ms: Some(1),
                emergency_shell: Some(EmergencyShellInput {
                    has_emergency_shell_at_home: Some(true),
                    data_ts_ms: Some(1),
                }),
                is_escaping: false,
                way_out_shade_radius_m: DEFAULT_WAY_OUT_SHADE_RADIUS_M,
            }
        }

        // Probe 1: hot ship (505 K, grace 0.5, 680 K sun) going to shade 3 km off without and
        // with is_escaping must Warn and allow departure (staying in sun is worse).
        let mut near_shade_atlas = Atlas::default();
        {
            let y = near_shade_atlas.system_mut(42);
            y.system_name = "SYS-TEST".into();
            y.stars = vec![[0.0; 3]];
            y.frostline_m = Some(1.0e10 * (680.0_f64 / 150.0).powi(2));
            y.record_verified_shade(AtlasShade {
                point: [1.0e10, 3_000.0, 0.0],
                occluder_ball_id: String::new(),
                occluder_type_name: String::new(),
                external_k: 2.7,
                verified_ms: 1,
                notes: String::new(),
            });
        }
        let shade = steps_from_json(&[json!({"do": "shade"})]);
        for esc in [false, true] {
            let mut i = probe_in(&shade, &near_shade_atlas);
            i.current_external_k = Some(680.0);
            i.leap_params = Some(base_leap(false));
            i.ship = base_ship(505.0, 0, true);
            i.ship.heat_grace = 0.5;
            i.is_escaping = esc;
            let rep = evaluate_order_survivability(&i);
            assert_eq!(rep.finding(CheckPart::Heat).unwrap().verdict, CheckVerdict::Warn, "esc={esc}: {rep:?}");
            assert_eq!(rep.overall, CheckVerdict::Warn, "esc={esc}: {rep:?}");
            assert!(rep.allows_departure(), "esc={esc}: {rep:?}");
        }

        // Negative for Probe 1: fatal 100 km crawl in 680 K sun to a shade still refuses, and a
        // non-escaping order with a sunlit intermediate stop before shade still refuses.
        let mut far_shade_atlas = Atlas::default();
        {
            let y = far_shade_atlas.system_mut(42);
            y.system_name = "SYS-TEST".into();
            y.stars = vec![[0.0; 3]];
            y.frostline_m = Some(1.0e10 * (680.0_f64 / 150.0).powi(2));
            y.record_verified_shade(AtlasShade {
                point: [1.0e10, 100_000.0, 0.0],
                occluder_ball_id: String::new(),
                occluder_type_name: String::new(),
                external_k: 2.7,
                verified_ms: 1,
                notes: String::new(),
            });
        }
        let mut fatal_crawl = probe_in(&shade, &far_shade_atlas);
        fatal_crawl.current_external_k = Some(680.0);
        fatal_crawl.leap_params = Some(base_leap(false));
        fatal_crawl.ship = base_ship(505.0, 0, true);
        fatal_crawl.ship.heat_grace = 0.5;
        let fatal_rep = evaluate_order_survivability(&fatal_crawl);
        assert_eq!(fatal_rep.finding(CheckPart::Heat).unwrap().verdict, CheckVerdict::Refuse, "{fatal_rep:?}");
        assert!(!fatal_rep.allows_departure(), "{fatal_rep:?}");

        let detour_sun_then_shade = steps_from_json(&[
            json!({"do": "route", "point": [1.0e10, 1_500.0, 1_500.0]}),
            json!({"do": "route", "point": [1.0e10, 3_000.0, 0.0]}),
        ]);
        let mut detour_in = probe_in(&detour_sun_then_shade, &near_shade_atlas);
        detour_in.current_external_k = Some(680.0);
        detour_in.leap_params = Some(base_leap(false));
        detour_in.ship = base_ship(505.0, 0, true);
        detour_in.ship.heat_grace = 0.5;
        let detour_rep = evaluate_order_survivability(&detour_in);
        assert_eq!(detour_rep.finding(CheckPart::Heat).unwrap().verdict, CheckVerdict::Refuse, "{detour_rep:?}");
        assert!(!detour_rep.allows_departure(), "{detour_rep:?}");

        // Probes 2a, 2b, 2c: leaving the hostile's system via laid_cast (size_ls or known point),
        // jump, or cast-to-gate + jump is allowed (Warn) instead of refused on Enemies.
        let foe = [EnemyContactInput {
            name: "Raider".into(),
            system_id: Some(42),
            position: Some([1.0e10, -10_000.0, 0.0]),
            threat_radius_m: 30_000.0,
            hostile: true,
            data_ts_ms: Some(1),
        }];
        let mut two = sample_atlas();
        {
            let n = two.system_mut(43);
            n.system_name = "SYS-NEXT".into();
            n.stars = vec![[0.0; 3]];
            n.frostline_m = Some(1.0e10 * (200.0_f64 / 150.0).powi(2));
            n.record_verified_shade(AtlasShade {
                point: [1.0e10, 20_000.0, 0.0],
                occluder_ball_id: String::new(),
                occluder_type_name: String::new(),
                external_k: 2.7,
                verified_ms: 1,
                notes: "Next Shade".into(),
            });
        }
        for (name, st_json) in [
            ("2a laid_cast size_ls", vec![json!({"do": "laid_cast", "system": "SYS-NEXT", "size_ls": 30.0})]),
            ("2b jump", vec![json!({"do": "jump", "gate_to": "SYS-NEXT"})]),
            (
                "2c cast gate + jump",
                vec![
                    json!({"do": "cast", "gate_to": "SYS-NEXT"}),
                    json!({"do": "jump", "gate_to": "SYS-NEXT"}),
                ],
            ),
        ] {
            let st = steps_from_json(&st_json);
            let mut i = probe_in(&st, &two);
            i.enemies = Some(&foe);
            i.is_escaping = true;
            let rep = evaluate_order_survivability(&i);
            assert_ne!(rep.finding(CheckPart::Enemies).unwrap().verdict, CheckVerdict::Refuse, "{name}: {rep:?}");
            assert_eq!(rep.overall, CheckVerdict::Warn, "{name}: {rep:?}");
            assert!(rep.allows_departure(), "{name}: {rep:?}");
        }

        // Without is_escaping, a located cast to another system beside a hostile warns and departs,
        // while an unlocated size_ls cast is Unknown (not Refuse) and still held when not escaping.
        let located_out = steps_from_json(&[json!({
            "do": "laid_cast",
            "system": "SYS-NEXT",
            "point": [1.0e10, 20_000.0, 0.0]
        })]);
        let mut out_no_esc = probe_in(&located_out, &two);
        out_no_esc.enemies = Some(&foe);
        let out_rep = evaluate_order_survivability(&out_no_esc);
        assert_eq!(out_rep.finding(CheckPart::Enemies).unwrap().verdict, CheckVerdict::Warn, "{out_rep:?}");
        assert_eq!(out_rep.overall, CheckVerdict::Warn, "{out_rep:?}");
        assert!(out_rep.allows_departure(), "{out_rep:?}");

        let size_ls_out = steps_from_json(&[json!({
            "do": "laid_cast",
            "system": "SYS-NEXT",
            "size_ls": 30.0
        })]);
        let mut size_no_esc = probe_in(&size_ls_out, &two);
        size_no_esc.enemies = Some(&foe);
        let size_rep = evaluate_order_survivability(&size_no_esc);
        assert_ne!(size_rep.finding(CheckPart::Enemies).unwrap().verdict, CheckVerdict::Refuse, "{size_rep:?}");
        assert_eq!(size_rep.overall, CheckVerdict::Unknown, "{size_rep:?}");
        assert!(!size_rep.allows_departure(), "{size_rep:?}");

        // Probe 3 & 3b: moving away from a hostile 10 km off to 110 km, then turning to 107 km
        // (well outside 30 km threat radius) must Warn and depart.
        let atlas = sample_atlas();
        let legs2 = steps_from_json(&[
            json!({"do": "travel", "point": [1.0e10, 100_000.0, 0.0]}),
            json!({"do": "travel", "point": [1.0e10, 95_000.0, 20_000.0]}),
        ]);
        let mut c = probe_in(&legs2, &atlas);
        c.enemies = Some(&foe);
        c.ship.salves = 40;
        let rep3 = evaluate_order_survivability(&c);
        assert_eq!(rep3.finding(CheckPart::Enemies).unwrap().verdict, CheckVerdict::Warn, "{rep3:?}");
        assert_eq!(rep3.overall, CheckVerdict::Warn, "{rep3:?}");
        assert!(rep3.allows_departure(), "{rep3:?}");

        let one = steps_from_json(&[json!({"do": "travel", "point": [1.0e10, 100_000.0, 0.0]})]);
        let mut o = probe_in(&one, &atlas);
        o.enemies = Some(&foe);
        o.ship.salves = 40;
        let rep3b = evaluate_order_survivability(&o);
        assert_eq!(rep3b.finding(CheckPart::Enemies).unwrap().verdict, CheckVerdict::Warn, "{rep3b:?}");
        assert!(rep3b.allows_departure(), "{rep3b:?}");

        // Negative enemy cases that must stay refused:
        // (a) staying inside the 30 km threat radius (moving from 10 km to 20 km and stopping)
        let stay_in = steps_from_json(&[json!({"do": "travel", "point": [1.0e10, 10_000.0, 0.0]})]);
        let mut stay_i = probe_in(&stay_in, &atlas);
        stay_i.enemies = Some(&foe);
        stay_i.ship.salves = 40;
        assert_eq!(
            evaluate_order_survivability(&stay_i).finding(CheckPart::Enemies).unwrap().verdict,
            CheckVerdict::Refuse
        );

        // (b) stationary step inside the threat radius
        let still_in = steps_from_json(&[json!({"do": "wait"})]);
        let mut still_i = probe_in(&still_in, &atlas);
        still_i.enemies = Some(&foe);
        assert_eq!(
            evaluate_order_survivability(&still_i).finding(CheckPart::Enemies).unwrap().verdict,
            CheckVerdict::Refuse
        );

        // (c) leaving to 110 km and then coming back into the 30 km radius (to 20 km from hostile)
        let come_back = steps_from_json(&[
            json!({"do": "travel", "point": [1.0e10, 100_000.0, 0.0]}),
            json!({"do": "travel", "point": [1.0e10, 10_000.0, 0.0]}),
        ]);
        let mut back_i = probe_in(&come_back, &atlas);
        back_i.enemies = Some(&foe);
        back_i.ship.salves = 40;
        assert_eq!(
            evaluate_order_survivability(&back_i).finding(CheckPart::Enemies).unwrap().verdict,
            CheckVerdict::Refuse
        );

        // (d) moving closer while still inside the 30 km radius (10 km -> 18 km -> 12 km -> 110 km)
        let dip_closer = steps_from_json(&[
            json!({"do": "travel", "point": [1.0e10, 8_000.0, 0.0]}),
            json!({"do": "travel", "point": [1.0e10, 2_000.0, 0.0]}),
            json!({"do": "travel", "point": [1.0e10, 100_000.0, 0.0]}),
        ]);
        let mut dip_i = probe_in(&dip_closer, &atlas);
        dip_i.enemies = Some(&foe);
        dip_i.ship.salves = 40;
        assert_eq!(
            evaluate_order_survivability(&dip_i).finding(CheckPart::Enemies).unwrap().verdict,
            CheckVerdict::Refuse
        );

        // (e) starting outside the 30 km radius and entering it
        let enter_r = steps_from_json(&[json!({"do": "travel", "point": [1.0e10, 10_000.0, 0.0]})]);
        let mut enter_i = probe_in(&enter_r, &atlas);
        enter_i.current_position = Some([1.0e10, 100_000.0, 0.0]);
        enter_i.enemies = Some(&foe);
        enter_i.ship.salves = 40;
        assert_eq!(
            evaluate_order_survivability(&enter_i).finding(CheckPart::Enemies).unwrap().verdict,
            CheckVerdict::Refuse
        );

        // Brief stationary prep before shade (e.g. shield + shade) still cools cleanly.
        let shield_then_shade = steps_from_json(&[json!({"do": "shield"}), json!({"do": "shade"})]);
        let mut ss_in = probe_in(&shield_then_shade, &near_shade_atlas);
        ss_in.current_external_k = Some(680.0);
        ss_in.leap_params = Some(base_leap(false));
        ss_in.ship = base_ship(505.0, 0, true);
        ss_in.ship.heat_grace = 0.5;
        let ss_rep = evaluate_order_survivability(&ss_in);
        assert_eq!(ss_rep.finding(CheckPart::Heat).unwrap().verdict, CheckVerdict::Warn, "{ss_rep:?}");
        assert!(ss_rep.allows_departure(), "{ss_rep:?}");

        // (f) leaving system 42 and casting back into system 42 inside the 30 km radius
        let leave_and_reenter = steps_from_json(&[
            json!({"do": "laid_cast", "system": "SYS-NEXT", "point": [1.0e10, 20_000.0, 0.0]}),
            json!({"do": "laid_cast", "system": "SYS-TEST", "point": [1.0e10, 10_000.0, 0.0]}),
        ]);
        let mut lr_i = probe_in(&leave_and_reenter, &two);
        lr_i.enemies = Some(&foe);
        lr_i.is_escaping = true;
        assert_eq!(
            evaluate_order_survivability(&lr_i).finding(CheckPart::Enemies).unwrap().verdict,
            CheckVerdict::Refuse
        );

        // (g) leaving system 42 and returning to system 42 via unlocated size_ls refuses
        let leave_and_return_unloc = steps_from_json(&[
            json!({"do": "laid_cast", "system": "SYS-NEXT", "size_ls": 30.0}),
            json!({"do": "laid_cast", "system": "SYS-TEST", "size_ls": 30.0}),
        ]);
        let mut lru_i = probe_in(&leave_and_return_unloc, &two);
        lru_i.enemies = Some(&foe);
        lru_i.is_escaping = true;
        assert_eq!(
            evaluate_order_survivability(&lru_i).finding(CheckPart::Enemies).unwrap().verdict,
            CheckVerdict::Refuse
        );
    }
}
