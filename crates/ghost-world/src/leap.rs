//! Exact Cycle 8 Leap kinematics, braking prediction, capacitor/fuel/thermal preflight,
//! and Atlas multi-hop shade-to-shade Leap chaining.
//!
//! Pure Leap kinematics and thermal leg-cost helpers calibrated against live flight telemetry
//! at both
//! starter-booster speed (2,078 m/s, tau = 3.68 s -> ~7.4 km coasting stop) and Twin-Booster
//! speed (7,116.5 m/s, tau = 4.056 s -> ~31.3 km coasting stop with poll latency).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::shapes::{Vec3, dot, norm, scale, sub};
use crate::thermal::{
    HEAT_GRACE_FILL_S, SAFE_PEAK_GRACE, SHADOW_TEMP_K, ThermalModel, predict_temp_after,
    seconds_to_temp,
};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Ramp duration when engaging Leap (1.0 s smoothstep ramp).
pub const LEAP_RAMP_SECONDS: f64 = 1.0;

/// Base capacitor drain rate of one online Leap module (`capacitorDrainRate = 2.0` MJ/s).
pub const DEFAULT_LEAP_CAP_DRAIN_MW: f64 = 2.0;

/// Conservative elastic spare-power capacitor recharge rate on a starter ship (MJ/s): under 1 MJ/s when empty.
pub const DEFAULT_CAP_RECHARGE_MW: f64 = 0.75;

/// Live-measured elastic capacitor recharge rate on a fresh starter ship (MJ/s).
pub const STARTER_CAP_RECHARGE_MW: f64 = 0.36;

/// Effective hot-sun seconds covered by one Thermal Salve (30 s immunity during which heat grace
/// drains at -1/45 s^-1, buying ~60 s of fresh grace buildup; conservative 85 s matches empirical
/// measured 8-minute / 4-salve sunlit transit).
pub const SALVE_EFFECTIVE_SUN_S: f64 = 85.0;

/// Standard guard escape Leap distance reserved in capacitor preflight (60 km).
pub const DEFAULT_ESCAPE_LEAP_DISTANCE_M: f64 = 60_000.0;

/// Minimum Leap distance below which normal sublight `travel_point` is faster/safer (m).
pub const MIN_LEAP_DISTANCE_M: f64 = 8_000.0;

/// Thermal Salve immunity window in seconds (live-verified `Thermal Salve` 95340).
pub const THERMAL_SALVE_DURATION_S: f64 = 30.0;

/// Travel, capacitor, and sunlit thermal cost estimate for one point-to-point leg.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SunlitLegCost {
    pub distance_m: f64,
    /// True when a cast-capable ship can cover this leg via an in-system hop-cast.
    pub uses_cast: bool,
    /// Active flight time: Leap hold + coast/align, sublight cruise, or cast charge + transit (s).
    pub flight_s: f64,
    /// Mid-leg drift/recharge time required when the leg exceeds one full capacitor charge (s).
    pub cap_recharge_s: f64,
    /// Total elapsed leg travel time (`flight_s + cap_recharge_s`) (s).
    pub total_travel_s: f64,
    /// Seconds exposed to damaging sunlight (`ambient_sunlit_k >= 500 K`) on this leg (s).
    pub sun_time_s: f64,
    /// Estimated Thermal Salves required for zero shell injury on this leg.
    pub salves_needed: u32,
    /// True when a Leap leg exceeds one full capacitor charge without self-casting.
    pub exceeds_single_charge: bool,
    /// Estimated single-charge Leap reach (m) for this ship's speed, capacitor, and recharge rate.
    pub single_charge_range_m: f64,
}

/// Estimates range, capacitor recharge, sun-exposure time, and Thermal Salve cost for a
/// point-to-point leg of `distance_m` under the given ship mobility and local ambient sunlight.
pub fn estimate_leg_cost(
    distance_m: f64,
    leap_speed_mps: f64,
    cap_max_mj: f64,
    cap_recharge_mw: f64,
    ambient_sunlit_k: f64,
    can_cast: bool,
) -> SunlitLegCost {
    let d = distance_m.max(0.0);
    let v = leap_speed_mps.max(77.7);
    let cap = cap_max_mj.max(1.0);
    let rech = cap_recharge_mw.clamp(0.10, DEFAULT_LEAP_CAP_DRAIN_MW - 0.10);
    let net_drain = (DEFAULT_LEAP_CAP_DRAIN_MW - rech).max(0.10);
    let single_charge_range_m = v * (cap / net_drain);

    if d <= 500.0 {
        let flight_s = d / 77.7;
        return SunlitLegCost {
            distance_m: d,
            uses_cast: false,
            flight_s,
            cap_recharge_s: 0.0,
            total_travel_s: flight_s,
            sun_time_s: 0.0,
            salves_needed: 0,
            exceeds_single_charge: false,
            single_charge_range_m,
        };
    }

    if can_cast && d >= 40_000.0 {
        // In-system hop-cast from shade/cold space: ~15 s charge + ~3 s transit + settle.
        return SunlitLegCost {
            distance_m: d,
            uses_cast: true,
            flight_s: 22.0,
            cap_recharge_s: 0.0,
            total_travel_s: 22.0,
            sun_time_s: 0.0,
            salves_needed: 0,
            exceeds_single_charge: false,
            single_charge_range_m,
        };
    }

    let (flight_s, cap_recharge_s, exceeds_single_charge) = if d < MIN_LEAP_DISTANCE_M {
        (d / 77.7, 0.0, false)
    } else {
        let hold_s = d / v + LEAP_RAMP_SECONDS * 0.5;
        let decel_s = 12.0;
        let net_cap_needed = hold_s * net_drain;
        let exceeds = net_cap_needed > cap;
        let recharge_s = if exceeds {
            (net_cap_needed - cap) / rech + 10.0
        } else {
            0.0
        };
        (hold_s + decel_s, recharge_s, exceeds)
    };

    let total_travel_s = flight_s + cap_recharge_s;
    let is_sunlit = ambient_sunlit_k >= 500.0;
    let (sun_time_s, salves_needed) = if is_sunlit {
        let model = ThermalModel {
            sunlit_external_k: ambient_sunlit_k,
            ..ThermalModel::default()
        };
        let t0 = SHADOW_TEMP_K + model.idle_offset_k;
        let sunlit_eq = ambient_sunlit_k + model.flight_offset_k;
        let t_to_overheat = seconds_to_temp(t0, sunlit_eq, 500.0, model.tau_heat_s);
        let peak_k = crate::thermal::predict_temp_after(t0, sunlit_eq, total_travel_s, model.tau_heat_s);
        let hot_flight_s = (total_travel_s - t_to_overheat).max(0.0);
        let post_cool_hot_s = if peak_k > 500.0 {
            seconds_to_temp(peak_k, t0, 500.0, model.tau_cool_s).max(0.0)
        } else {
            0.0
        };
        let hot_s = hot_flight_s + post_cool_hot_s;
        let free_hot_s = SAFE_PEAK_GRACE * HEAT_GRACE_FILL_S;
        let salves = if hot_s <= free_hot_s {
            0
        } else {
            ((hot_s - free_hot_s) / SALVE_EFFECTIVE_SUN_S).ceil() as u32
        };
        (total_travel_s, salves)
    } else {
        (0.0, 0)
    };

    SunlitLegCost {
        distance_m: d,
        uses_cast: false,
        flight_s,
        cap_recharge_s,
        total_travel_s,
        sun_time_s,
        salves_needed,
        exceeds_single_charge,
        single_charge_range_m,
    }
}

/// Capacitor (MJ) to hold in reserve after arriving from a Leap so the guard can still execute a
/// 60 km escape Leap without stalling on an empty capacitor.
pub fn escape_leap_cap_reserve_mj(ship: &LeapShipParams) -> f64 {
    if ship.cap_max_mj <= 0.0 || ship.leap_cap_drain_mw <= 0.0 {
        return 0.0;
    }
    let esc = simulate_leap_leg(ship, DEFAULT_ESCAPE_LEAP_DISTANCE_M, 1_500.0, 0.8, false);
    esc.cap_used_mj
        .clamp(ship.cap_max_mj * 0.10, ship.cap_max_mj * 0.35)
}

/// Seconds in shade required to recharge capacitor from `current_cap_mj` up to `target_cap_mj`
/// (clamped to `cap_max_mj`) at elastic spare power `recharge_mw` (MJ/s).
pub fn cap_recharge_wait_s(
    current_cap_mj: f64,
    target_cap_mj: f64,
    cap_max_mj: f64,
    recharge_mw: f64,
) -> f64 {
    let goal = target_cap_mj.min(cap_max_mj).max(0.0);
    let cur = current_cap_mj.max(0.0);
    if cur >= goal {
        return 0.0;
    }
    let rate = if recharge_mw > 0.0 {
        recharge_mw.max(0.25)
    } else {
        DEFAULT_CAP_RECHARGE_MW
    };
    (goal - cur) / rate
}

/// Quintic smoothstep ramp `leap_ramp(progress)` used during Leap engagement.
pub fn leap_ramp(progress: f64) -> f64 {
    let p = progress.clamp(0.0, 1.0);
    p * p * p * (p * (6.0 * p - 15.0) + 10.0)
}

/// Ship propulsion, inertia, capacitor, and fuel parameters relevant to Leap planning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeapShipParams {
    /// Total ship mass in kg (from `get_ship_stats` "Mass").
    pub mass_kg: f64,
    /// Destiny inertia modifier / agility (from `get_ship_stats` "Inertia Modifier", typically 2.1).
    pub agility: f64,
    /// Sublight maximum cruise speed in m/s (e.g. 77.7 m/s on starter hull).
    pub cruise_speed_mps: f64,
    /// Maximum speed while Leap is engaged in m/s (e.g. 2,078 m/s starter, 7,116 m/s Twin Boosters).
    pub leap_speed_mps: f64,
    /// Current capacitor stored energy in MJ (from `get_ship_stats` "Capacitor").
    pub cap_mj: f64,
    /// Maximum capacitor capacity in MJ.
    pub cap_max_mj: f64,
    /// Net capacitor drain during Leap in MJ/s (`2.0` gross minus generator recharge; default `2.0` conservative).
    pub leap_cap_drain_mw: f64,
    /// Current fuel tank charge in fuel units.
    pub fuel_units: f64,
    /// Fuel burn rate while Leaping in units/s (positive number; live ~0.029 units/s on R10).
    pub leap_fuel_rate_per_s: f64,
    /// Optional active brake deceleration in m/s^2 when `set_flight_input(brake=1.0)` is held.
    /// Zero models `stop()` (which sets `speed_fraction = 0` without engaging `brakeFraction`).
    pub brake_decel_mps2: f64,
    /// Whether an online Leap module is fitted.
    pub has_online_leap: bool,
    /// Number of online aligned Leap Boosters / Leap Twin Boosters (must be >= 1 for Leap to fire).
    pub online_boosters: usize,
}

impl LeapShipParams {
    /// Destiny exponential velocity time constant `tau = mass_kg * agility * 1e-6` in seconds.
    /// Verified to <0.5% error against live acceleration and coasting curves.
    pub fn tau_s(&self) -> f64 {
        (self.mass_kg.max(1.0) * self.agility.max(0.01) * 1e-6).max(0.1)
    }

    /// Exact coasting stopping distance from `speed_mps` to rest under `stop()` (`brake = 0`):
    /// integral of `v0 * exp(-t / tau)` over `[0, inf)` = `v0 * tau`.
    pub fn coasting_stop_distance_m(&self, speed_mps: f64) -> f64 {
        speed_mps.max(0.0) * self.tau_s()
    }

    /// Exact stopping distance under combined Destiny drag (`-v/tau`) and constant braking
    /// deceleration (`-a_brake`), solving `dv/dt = -v/tau - a_brake`:
    /// `d = v0 * tau - a_brake * tau^2 * ln(1 + v0 / (a_brake * tau))`.
    pub fn braked_stop_distance_m(&self, speed_mps: f64, brake_decel_mps2: f64) -> f64 {
        let v0 = speed_mps.max(0.0);
        let tau = self.tau_s();
        if v0 <= 0.0 {
            return 0.0;
        }
        let a = brake_decel_mps2.max(0.0);
        if a <= 1e-6 {
            return v0 * tau;
        }
        let at = a * tau;
        (v0 * tau - a * tau * tau * (1.0 + v0 / at).ln()).max(0.0)
    }

    /// Time in seconds to decelerate from `speed_mps` to `end_speed_mps` (or 0 with braking).
    pub fn stop_time_s(&self, speed_mps: f64, end_speed_mps: f64, use_brake: bool) -> f64 {
        let v0 = speed_mps.max(0.0);
        let ve = end_speed_mps.max(0.0);
        if v0 <= ve {
            return 0.0;
        }
        let tau = self.tau_s();
        let a = if use_brake { self.brake_decel_mps2.max(0.0) } else { 0.0 };
        if a <= 1e-6 {
            let floor = ve.max(1.0);
            tau * (v0 / floor).ln().max(0.0)
        } else {
            let at = a * tau;
            tau * ((v0 + at) / (ve + at)).ln().max(0.0)
        }
    }

    /// Recommended distance from the target point at which to release Leap (`stop()` or
    /// `deactivate_module` + brake), accounting for stopping distance, command/poll reaction
    /// latency (`latency_s`, e.g. `0.8` to `1.0` s for a 500 ms polling loop + pipe roundtrip),
    /// and desired stopping margin `desired_gap_m`.
    pub fn release_distance_m(
        &self,
        current_speed_mps: f64,
        desired_gap_m: f64,
        latency_s: f64,
        use_brake: bool,
    ) -> f64 {
        let v = current_speed_mps.max(0.0);
        let stop_d = if use_brake {
            self.braked_stop_distance_m(v, self.brake_decel_mps2)
        } else {
            self.coasting_stop_distance_m(v)
        };
        let reaction_d = v * latency_s.max(0.0);
        (desired_gap_m.max(0.0) + stop_d + reaction_d).max(1_500.0)
    }

    /// Maximum continuous Leap hold duration (s) before capacitor exhaustion.
    pub fn max_cap_hold_s(&self) -> f64 {
        if self.leap_cap_drain_mw <= 1e-6 {
            return f64::INFINITY;
        }
        (self.cap_mj.max(0.0) / self.leap_cap_drain_mw).max(0.0)
    }

    /// Maximum continuous Leap hold duration (s) before fuel exhaustion.
    pub fn max_fuel_hold_s(&self) -> f64 {
        if self.leap_fuel_rate_per_s <= 1e-9 {
            return f64::INFINITY;
        }
        (self.fuel_units.max(0.0) / self.leap_fuel_rate_per_s).max(0.0)
    }

    /// Maximum single-Leap distance (m) limited strictly by onboard capacitor and fuel
    /// (leaving `cap_reserve_fraction`, e.g. 0.10, to prevent silent mid-flight drops).
    pub fn max_endurance_distance_m(&self, cap_reserve_fraction: f64) -> f64 {
        let usable_cap_s = self.max_cap_hold_s() * (1.0 - cap_reserve_fraction.clamp(0.0, 0.9));
        let usable_fuel_s = self.max_fuel_hold_s() * 0.95;
        let hold_s = usable_cap_s.min(usable_fuel_s);
        if !hold_s.is_finite() {
            return f64::INFINITY;
        }
        let tau = self.tau_s();
        let v_max = self.leap_speed_mps.max(self.cruise_speed_mps);
        let accel_t = (hold_s - LEAP_RAMP_SECONDS * 0.5).max(0.0);
        let v_rel = v_max * (1.0 - (-accel_t / tau).exp());
        let d_accel_cruise = v_max * (accel_t - tau * (1.0 - (-accel_t / tau).exp()));
        let d_brake = self.coasting_stop_distance_m(v_rel);
        (d_accel_cruise + d_brake).max(0.0)
    }

    /// Parses live `get_ship_stats` JSON (plus known `leap_speed_mps`, `has_online_leap`,
    /// and `online_boosters`) into `LeapShipParams`.
    pub fn from_ship_stats_json(
        stats: &Value,
        leap_speed_mps: f64,
        has_online_leap: bool,
        online_boosters: usize,
    ) -> Option<Self> {
        let mut mass_kg = None;
        let mut agility = None;
        let mut max_vel = None;
        let mut fuel_units = 0.0;
        let mut fuel_rate = 0.03;
        let mut cap_mj = 0.0;
        let mut cap_max_mj = 0.0;

        for sec in stats.get("sections")?.as_array()? {
            for item in sec.get("stats").and_then(Value::as_array).into_iter().flatten() {
                let label = item.get("label").and_then(Value::as_str).unwrap_or("");
                let val = item.get("value").and_then(Value::as_f64);
                let max_v = item.get("max").and_then(Value::as_f64);
                match label {
                    "Mass" => mass_kg = val,
                    "Inertia Modifier" => agility = val,
                    "Maximum Velocity" => max_vel = val,
                    "Fuel tank" => {
                        if let Some(v) = val {
                            fuel_units = v;
                        }
                    }
                    "Fuel Rate" => {
                        if let Some(v) = val {
                            fuel_rate = v.abs().max(0.025);
                        }
                    }
                    "Capacitor" => {
                        if let Some(v) = val {
                            cap_mj = v;
                        }
                        if let Some(m) = max_v {
                            cap_max_mj = m;
                        }
                    }
                    _ => {}
                }
            }
        }

        let mass_kg = mass_kg?;
        let agility = agility.unwrap_or(2.1);
        let observed_vel = max_vel.unwrap_or(77.7);
        let cruise_speed_mps = if observed_vel > 500.0 { 77.7 } else { observed_vel };
        // Ignore sublight max_speed (e.g. 77.7 m/s when Leap is off) if passed as leap_speed_mps.
        let eff_leap = if leap_speed_mps > 500.0 {
            leap_speed_mps
        } else if observed_vel > 500.0 {
            observed_vel
        } else {
            2_078.0
        };

        Some(Self {
            mass_kg,
            agility,
            cruise_speed_mps,
            leap_speed_mps: eff_leap,
            cap_mj,
            cap_max_mj: cap_max_mj.max(cap_mj),
            leap_cap_drain_mw: DEFAULT_LEAP_CAP_DRAIN_MW,
            fuel_units,
            leap_fuel_rate_per_s: fuel_rate,
            brake_decel_mps2: 0.0,
            has_online_leap,
            online_boosters,
        })
    }
}

/// Seconds to keep a Leap engaged so that the ship, released then, coasts to rest level with a point
/// `to_target` metres away. Negative when the release is overdue or the nose points away from it.
///
/// Thrust along the nose against drag makes this exact at any speed: a ship released after `t`
/// seconds comes to rest `velocity * tau_s + forward * leap_speed_mps * t` from where it is now.
pub fn leap_hold_left_s(
    to_target: Vec3,
    velocity: Vec3,
    forward: Vec3,
    leap_speed_mps: f64,
    tau_s: f64,
) -> f64 {
    dot(sub(to_target, scale(velocity, tau_s)), forward) / leap_speed_mps.max(1.0)
}

/// Simulated kinematics and resource burn for one straight-line Leap leg.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeapLegKinematics {
    pub distance_m: f64,
    /// Time Leap stays engaged (ramp + accel + cruise) before release (s).
    pub hold_s: f64,
    /// Time spent decelerating after release down to cruise speed (s).
    pub decel_s: f64,
    /// Total elapsed flight time from press to cruise speed near target (s).
    pub total_flight_s: f64,
    /// Speed reached just before releasing Leap (m/s).
    pub peak_speed_mps: f64,
    /// Exact release distance before target point (m).
    pub release_distance_m: f64,
    /// Capacitor energy drained during the hold phase (MJ).
    pub cap_used_mj: f64,
    /// Fuel units consumed during the leg.
    pub fuel_used_units: f64,
}

/// Simulates a straight-line Leap over `distance_m` using exact Destiny exponential
/// acceleration and coasting/braked deceleration.
pub fn simulate_leap_leg(
    ship: &LeapShipParams,
    distance_m: f64,
    desired_gap_m: f64,
    latency_s: f64,
    use_brake: bool,
) -> LeapLegKinematics {
    let d = distance_m.max(0.0);
    let v_max = ship.leap_speed_mps.max(ship.cruise_speed_mps).max(1.0);
    let tau = ship.tau_s();

    // Distance traveled when holding Leap for `t` seconds of exponential accel + coast/brake stop:
    // d_total(t) = v_max * (t - tau * (1 - exp(-t/tau))) + d_stop(v_max * (1 - exp(-t/tau)))
    // Notice that for pure coasting (d_stop = v * tau), the `-v_max * tau * (1 - exp(-t/tau))`
    // and `+v_max * tau * (1 - exp(-t/tau))` CANCEL EXACTLY, yielding the remarkably clean identity:
    //   d_total_coast(t) = v_max * t  !
    // We solve numerically by bisection so it stays exact for both coasting and active braking.
    let travel_distance = |t_accel: f64| -> (f64, f64) {
        let v_rel = v_max * (1.0 - (-t_accel / tau).exp());
        let d_acc = v_max * (t_accel - tau * (1.0 - (-t_accel / tau).exp()));
        let d_stop = if use_brake {
            ship.braked_stop_distance_m(v_rel, ship.brake_decel_mps2)
        } else {
            ship.coasting_stop_distance_m(v_rel)
        };
        (d_acc + d_stop, v_rel)
    };

    let target_d = (d - desired_gap_m.max(0.0)).max(0.0);
    let (t_accel, peak_speed_mps) = if target_d <= 0.0 {
        (0.0, 0.0)
    } else {
        let mut lo = 0.0_f64;
        let mut hi = (target_d / v_max).max(1.0) + 4.0 * tau;
        while travel_distance(hi).0 < target_d {
            hi *= 2.0;
        }
        for _ in 0..50 {
            let mid = 0.5 * (lo + hi);
            if travel_distance(mid).0 < target_d {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let t = 0.5 * (lo + hi);
        (t, travel_distance(t).1)
    };

    // Add half the 1.0 s smoothstep ramp overhead to hold duration.
    let hold_s = if target_d > 0.0 {
        t_accel + LEAP_RAMP_SECONDS * 0.5
    } else {
        0.0
    };
    let decel_s = ship.stop_time_s(peak_speed_mps, ship.cruise_speed_mps.max(50.0), use_brake);
    let total_flight_s = hold_s + decel_s;
    let release_distance_m = ship.release_distance_m(peak_speed_mps, desired_gap_m, latency_s, use_brake);

    LeapLegKinematics {
        distance_m: d,
        hold_s,
        decel_s,
        total_flight_s,
        peak_speed_mps,
        release_distance_m,
        cap_used_mj: hold_s * ship.leap_cap_drain_mw.max(0.0),
        fuel_used_units: total_flight_s * ship.leap_fuel_rate_per_s.max(0.0),
    }
}

/// One leg inside a multi-hop shade-to-shade sunlit transit plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShadedTransitLeg {
    pub from: Vec3,
    pub to: Vec3,
    /// True when `to` is an intermediate cooling shade stop rather than the final destination.
    pub is_cooling_stop: bool,
    pub distance_m: f64,
    pub flight_s: f64,
    pub start_internal_k: f64,
    pub peak_internal_k: f64,
    pub cap_used_mj: f64,
    /// Estimated shade wait (max of thermal cooldown and capacitor recharge) at `to` (s).
    pub cooldown_s: f64,
}

/// Result of planning a sunlit flight with optional intermediate shade cooling stops.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShadedTransitPlan {
    pub reachable: bool,
    pub direct_safe: bool,
    pub legs: Vec<ShadedTransitLeg>,
    pub direct_peak_k: f64,
    pub max_single_leg_m: f64,
    pub reason: String,
}

#[derive(Debug, Clone, Copy)]
struct TransitHeapState {
    cost: f64,
    node: usize,
}

impl PartialEq for TransitHeapState {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits() && self.node == other.node
    }
}

impl Eq for TransitHeapState {}

impl Ord for TransitHeapState {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.node.cmp(&self.node))
    }
}

impl PartialOrd for TransitHeapState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Plans a direct or multi-hop shade-to-shade sunlit flight from `start` to `goal` over
/// `candidate_shades` (live visible occluder shade points plus Atlas remembered shades).
///
/// Every leg keeps Shell heat exposure within the 0-injury grace budget (`SAFE_PEAK_GRACE = 0.80`,
/// ~72 s above overheat) and respects Leap capacitor endurance so a long sunlit flight cools at
/// intermediate shade points instead of taking Shell injuries. When no safe shade chain exists,
/// returns `reachable = false` with an actionable `reason`.
#[allow(clippy::too_many_arguments)]
pub fn plan_shaded_transit(
    start: Vec3,
    goal: Vec3,
    candidate_shades: &[Vec3],
    ship: &LeapShipParams,
    thermal: &ThermalModel,
    initial_internal_k: f64,
    overheat_at_k: f64,
    initial_grace: f64,
    initial_heat_triggered: bool,
    cool_target_k: f64,
    gap_m: f64,
) -> ShadedTransitPlan {
    let sunlit_eq = thermal.sunlit_external_k + thermal.flight_offset_k;
    let shade_eq = SHADOW_TEMP_K + thermal.idle_offset_k;
    let cool_k = cool_target_k.clamp(shade_eq + 10.0, (overheat_at_k - 25.0).max(shade_eq + 10.0));
    let can_leap = ship.has_online_leap && ship.online_boosters > 0 && ship.leap_speed_mps > 200.0;
    let cruise_mps = ship.cruise_speed_mps.max(25.0);
    let crit_ceiling = crate::safety_filter::SafetyCalibration::default().critical_temp_ceiling_k;

    let leg_thermal_and_cap = |start_k: f64, d: f64| -> (f64, f64, f64) {
        let hot_short_leap = d >= crate::safety_filter::BACKUP_LEAP_MIN_DISTANCE_M
            && sunlit_eq >= overheat_at_k
            && predict_temp_after(cool_k, sunlit_eq, d / cruise_mps, thermal.tau_heat_s)
                >= overheat_at_k;
        let use_leap = can_leap && (d >= MIN_LEAP_DISTANCE_M || hot_short_leap);
        crate::thermal::simulate_point_flight_thermal(
            ship,
            thermal,
            start_k,
            d,
            gap_m,
            use_leap,
            crate::thermal::LEAP_INTO_RESIDUAL_TAIL_M,
        )
    };
    let leg_within_grace = |start_k: f64, start_grace: f64, start_trig: bool, flight_s: f64, arrives_in_shade: bool| -> bool {
        if overheat_at_k <= 0.0 {
            return true;
        }
        let proj = crate::thermal::predict_shell_heat_exposure(
            thermal,
            start_k,
            start_grace,
            start_trig,
            overheat_at_k,
            flight_s,
            0,
            30.0,
            arrives_in_shade,
        );
        !proj.triggers_injury
            && proj.peak_grace <= SAFE_PEAK_GRACE + 1e-4
            && proj.peak_internal_k < crit_ceiling
    };

    let cooled_time_to_overheat = seconds_to_temp(cool_k, sunlit_eq, overheat_at_k, thermal.tau_heat_s);
    let max_therm_dist = if cooled_time_to_overheat.is_finite() {
        let cooled_budget_s = cooled_time_to_overheat + SAFE_PEAK_GRACE * HEAT_GRACE_FILL_S;
        let speed = if can_leap { ship.leap_speed_mps.max(cruise_mps) } else { cruise_mps };
        let overhead_s = if can_leap {
            ship.stop_time_s(speed, cruise_mps.max(50.0), false)
                + crate::thermal::LEAP_ALIGN_OVERHEAD_S
                + crate::thermal::LEAP_INTO_RESIDUAL_TAIL_M / cruise_mps
        } else {
            0.0
        };
        (speed * (cooled_budget_s - overhead_s).max(0.0)).max(0.0)
    } else {
        f64::INFINITY
    };
    let max_cap_dist = if can_leap {
        ship.max_endurance_distance_m(0.10)
    } else {
        f64::INFINITY
    };
    let max_single_leg_m = max_therm_dist.min(max_cap_dist);

    let direct_d = norm(sub(goal, start));
    let (direct_flight_s, direct_peak_k, direct_cap_mj) =
        leg_thermal_and_cap(initial_internal_k, direct_d);
    let direct_cap_ok = !can_leap
        || direct_cap_mj <= 0.0
        || ship.cap_max_mj <= 0.0
        || direct_cap_mj <= ship.cap_mj.max(0.0) * 0.90;
    let direct_grace_ok =
        leg_within_grace(initial_internal_k, initial_grace, initial_heat_triggered, direct_flight_s, false);

    if direct_grace_ok && direct_cap_ok {
        return ShadedTransitPlan {
            reachable: true,
            direct_safe: true,
            legs: vec![ShadedTransitLeg {
                from: start,
                to: goal,
                is_cooling_stop: false,
                distance_m: direct_d,
                flight_s: direct_flight_s,
                start_internal_k: initial_internal_k,
                peak_internal_k: direct_peak_k,
                cap_used_mj: direct_cap_mj,
                cooldown_s: 0.0,
            }],
            direct_peak_k,
            max_single_leg_m,
            reason: "direct sunlit leg stays within Shell grace budget".into(),
        };
    }

    // Build graph nodes: 0 = start, 1..k = deduplicated shade waypoints, last = goal.
    let mut nodes: Vec<Vec3> = Vec::with_capacity(candidate_shades.len() + 2);
    nodes.push(start);
    for &sh in candidate_shades {
        if !sh.iter().all(|c| c.is_finite()) {
            continue;
        }
        if norm(sub(sh, start)) < 500.0 || norm(sub(sh, goal)) < 500.0 {
            continue;
        }
        if nodes.iter().skip(1).any(|&prev| norm(sub(prev, sh)) < 500.0) {
            continue;
        }
        nodes.push(sh);
    }
    let goal_idx = nodes.len();
    nodes.push(goal);

    let n = nodes.len();
    let mut best_cost = vec![f64::INFINITY; n];
    let mut parent: Vec<Option<usize>> = vec![None; n];
    let mut best_leg: Vec<Option<ShadedTransitLeg>> = vec![None; n];
    let mut heap = BinaryHeap::new();
    best_cost[0] = 0.0;
    heap.push(TransitHeapState { cost: 0.0, node: 0 });

    let eval_edge = |u: usize, v: usize| -> Option<(f64, ShadedTransitLeg)> {
        let from = nodes[u];
        let to = nodes[v];
        let d = norm(sub(to, from));
        if d < 1.0 {
            return None;
        }
        let (start_k, start_grace, start_trig) = if u == 0 {
            (initial_internal_k, initial_grace, initial_heat_triggered)
        } else {
            (cool_k, 0.0, false)
        };
        let (flight_s, peak_k, cap_used_mj) = leg_thermal_and_cap(start_k, d);
        let cap_budget = if u == 0 {
            ship.cap_mj.max(0.0)
        } else {
            ship.cap_max_mj.max(ship.cap_mj.max(0.0))
        };
        if can_leap && cap_used_mj > 0.0 && ship.cap_max_mj > 0.0 && cap_used_mj > cap_budget * 0.90 {
            return None;
        }
        let is_cooling_stop = v != goal_idx;
        if !leg_within_grace(start_k, start_grace, start_trig, flight_s, is_cooling_stop) {
            return None;
        }
        let cooldown_s = if is_cooling_stop {
            let cool_wait = seconds_to_temp(peak_k, shade_eq, cool_k, thermal.tau_cool_s);
            let cool_wait = if cool_wait.is_finite() { cool_wait.max(0.0) } else { 0.0 };
            let cap_after = (cap_budget - cap_used_mj).max(0.0);
            let cap_wait = cap_recharge_wait_s(
                cap_after,
                ship.cap_max_mj,
                ship.cap_max_mj,
                DEFAULT_CAP_RECHARGE_MW,
            );
            cool_wait.max(cap_wait)
        } else {
            0.0
        };
        let edge_cost = flight_s + 0.25 * cooldown_s + 15.0;
        Some((
            edge_cost,
            ShadedTransitLeg {
                from,
                to,
                is_cooling_stop,
                distance_m: d,
                flight_s,
                start_internal_k: start_k,
                peak_internal_k: peak_k,
                cap_used_mj,
                cooldown_s,
            },
        ))
    };

    while let Some(TransitHeapState { cost, node }) = heap.pop() {
        if cost > best_cost[node] {
            continue;
        }
        if node == goal_idx {
            break;
        }
        for nxt in 1..n {
            if nxt == node {
                continue;
            }
            if let Some((ec, leg)) = eval_edge(node, nxt) {
                let nc = cost + ec;
                if nc < best_cost[nxt] {
                    best_cost[nxt] = nc;
                    parent[nxt] = Some(node);
                    best_leg[nxt] = Some(leg);
                    heap.push(TransitHeapState { cost: nc, node: nxt });
                }
            }
        }
    }

    if !best_cost[goal_idx].is_finite() {
        let shade_count = goal_idx.saturating_sub(1);
        let max_leg_str = if max_single_leg_m.is_finite() {
            format!("{:.1} km", max_single_leg_m * 0.001)
        } else {
            "unbounded".into()
        };
        return ShadedTransitPlan {
            reachable: false,
            direct_safe: false,
            legs: Vec::new(),
            direct_peak_k,
            max_single_leg_m,
            reason: format!(
                "refused sunlit transit ({:.1} km, direct peak {:.0} K exceeds {:.0}% grace budget): no safe shade chain found across {shade_count} candidate shade(s) (max safe leg {max_leg_str})",
                direct_d * 0.001,
                direct_peak_k,
                SAFE_PEAK_GRACE * 100.0,
            ),
        };
    }

    let mut legs = Vec::new();
    let mut walk = goal_idx;
    while walk != 0 {
        if let Some(leg) = best_leg[walk].clone() {
            legs.push(leg);
        }
        walk = parent[walk].unwrap_or(0);
    }
    legs.reverse();
    let stops = legs.iter().filter(|l| l.is_cooling_stop).count();
    ShadedTransitPlan {
        reachable: true,
        direct_safe: false,
        legs,
        direct_peak_k,
        max_single_leg_m,
        reason: format!(
            "planned {stops} shade cooling stop(s) to stay within {:.0}% Shell grace budget (direct would hit {:.0} K)",
            SAFE_PEAK_GRACE * 100.0, direct_peak_k
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_leap_released_when_told_comes_to_rest_level_with_the_point() {
        let (tau_s, forward, velocity) = (3.7, [0.6, 0.0, 0.8], [250.0, -40.0, 10.0]);
        for leap_mps in [2_078.0, 6_996.0] {
            for to_target in [[9_000.0, 0.0, 4_000.0], [100_000.0, 3_000.0, 130_000.0]] {
                let hold_s = leap_hold_left_s(to_target, velocity, forward, leap_mps, tau_s);
                let (mut position, mut v, dt) = ([0.0; 3], velocity, 1e-3);
                for step in 0..200_000 {
                    let push = if f64::from(step) * dt < hold_s { leap_mps } else { 0.0 };
                    for axis in 0..3 {
                        v[axis] += (push * forward[axis] - v[axis]) * dt / tau_s;
                        position[axis] += v[axis] * dt;
                    }
                }
                let off = dot(sub(to_target, position), forward);
                assert!(off.abs() < 20.0, "{leap_mps} m/s: {off:.1} m off after {hold_s:.1} s");
            }
        }
    }

    #[test]
    fn shaded_transit_plans_cooling_stops_across_sunlit_rocks_and_refuses_empty_sun() {
        let ship = LeapShipParams {
            mass_kg: 1_800_000.0,
            agility: 2.1,
            cruise_speed_mps: 77.7,
            leap_speed_mps: 2_000.0,
            cap_mj: 250.0,
            cap_max_mj: 250.0,
            leap_cap_drain_mw: DEFAULT_LEAP_CAP_DRAIN_MW,
            fuel_units: 500.0,
            leap_fuel_rate_per_s: 0.03,
            brake_decel_mps2: 0.0,
            has_online_leap: true,
            online_boosters: 2,
        };
        let thermal = ThermalModel {
            sunlit_external_k: 666.0,
            tau_heat_s: 45.0,
            tau_cool_s: 45.0,
            ..ThermalModel::default()
        };
        let start = [0.0, 0.0, 0.0];
        let goal = [420_000.0, 0.0, 0.0];
        let shades = vec![[140_000.0, 0.0, 0.0], [280_000.0, 0.0, 0.0]];

        // With two rocks along the 420 km sunlit path, direct exceeds grace budget but multi-hop succeeds.
        let plan = plan_shaded_transit(start, goal, &shades, &ship, &thermal, 100.0, 500.0, 0.0, false, 80.0, 100.0);
        assert!(plan.reachable && !plan.direct_safe, "{plan:?}");
        assert!(plan.legs.len() >= 2, "expected cooling stops + final leg: {plan:?}");

        // With no usable shade along the 420 km sunlit path, refuse before leaving.
        let empty = plan_shaded_transit(start, goal, &[], &ship, &thermal, 100.0, 500.0, 0.0, false, 80.0, 100.0);
        assert!(!empty.reachable && !empty.direct_safe, "{empty:?}");
        assert!(empty.reason.contains("no safe shade chain"), "{}", empty.reason);
    }
}
