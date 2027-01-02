//! Exact Cycle 8 Leap kinematics, braking prediction, capacitor/fuel/thermal preflight,
//! and Atlas multi-hop shade-to-shade Leap chaining.
//!
//! Pure Leap kinematics and thermal leg-cost helpers calibrated against live flight telemetry
//! at both
//! starter-booster speed (2,078 m/s, tau = 3.68 s -> ~7.4 km coasting stop) and Twin-Booster
//! speed (7,116.5 m/s, tau = 4.056 s -> ~31.3 km coasting stop with poll latency).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::shapes::{Vec3, dot, scale, sub};
use crate::thermal::{
    HEAT_GRACE_FILL_S, SAFE_PEAK_GRACE, SHADOW_TEMP_K, ThermalModel, seconds_to_temp,
};

/// Ramp duration when engaging Leap (1.0 s smoothstep ramp).
pub const LEAP_RAMP_SECONDS: f64 = 1.0;

/// Base capacitor drain rate of one online Leap module (`capacitorDrainRate = 2.0` MJ/s).
pub const DEFAULT_LEAP_CAP_DRAIN_MW: f64 = 2.0;

/// Baseline release delay (s) for one online Leap module (live: 0.10 to 0.16 s).
pub const DEFAULT_LEAP_RELEASE_DELAY_S: f64 = 0.11;

/// Extra release delay (s) per additional online Leap module beyond the first.
pub const EXTRA_LEAP_RELEASE_S: f64 = 0.16;

/// Shortest effective Leap push duration (s) at baseline release delay (`engaged_s + release_delay_s`).
pub const DEFAULT_LEAP_MIN_PUSH_S: f64 = 0.31;

/// Baseline release delay (s) estimated from how many Leap engines are online.
pub fn estimate_leap_release_delay_s(online_leaps: usize) -> f64 {
    DEFAULT_LEAP_RELEASE_DELAY_S + EXTRA_LEAP_RELEASE_S * online_leaps.saturating_sub(1) as f64
}

/// Shortest effective Leap push duration (s) given `release_delay_s`.
pub fn leap_min_push_s(release_delay_s: f64) -> f64 {
    DEFAULT_LEAP_MIN_PUSH_S + (release_delay_s - DEFAULT_LEAP_RELEASE_DELAY_S).max(0.0)
}

/// Distance (m) that the shortest possible Leap push + coast carries the ship from rest.
pub fn leap_shortest_push_m(leap_mps: f64, release_delay_s: f64) -> f64 {
    leap_mps.max(0.0) * leap_min_push_s(release_delay_s)
}

/// What a Leap takes of the capacitor (MJ/s) on a ship with that many Leaps online, all of which run together.
pub fn leaps_drain_mw(online: usize) -> f64 {
    DEFAULT_LEAP_CAP_DRAIN_MW * online.max(1) as f64
}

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

    /// Extracts an explicit Leap speed (m/s) from `get_ship_stats` JSON when present (`"Leap Speed"`,
    /// `"Maximum Leap Velocity"`, `"Leap Velocity"`, or `"Maximum Velocity"` > 500 m/s while Leaping).
    pub fn leap_speed_from_ship_stats_json(stats: &Value) -> Option<f64> {
        let mut explicit_leap = None;
        let mut max_vel = None;
        for sec in stats.get("sections")?.as_array()? {
            for item in sec.get("stats").and_then(Value::as_array).into_iter().flatten() {
                let label = item.get("label").and_then(Value::as_str).unwrap_or("");
                let val = item.get("value").and_then(Value::as_f64).filter(|v| v.is_finite());
                match label {
                    "Leap Speed" | "Maximum Leap Velocity" | "Leap Velocity" => {
                        if let Some(v) = val.filter(|&v| v > 500.0) {
                            explicit_leap = Some(v);
                        }
                    }
                    "Maximum Velocity" => {
                        if let Some(v) = val.filter(|&v| v > 500.0) {
                            max_vel = Some(v);
                        }
                    }
                    _ => {}
                }
            }
        }
        explicit_leap.or(max_vel)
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
        } else {
            Self::leap_speed_from_ship_stats_json(stats).unwrap_or(2_078.0)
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

/// How much fuel and charge count against time when a step does not say: time counts twice as much as both together,
/// as suits farming.
pub const DEFAULT_FLIGHT_ECONOMY: f64 = 1.0 / 3.0;

/// A stretch to fly, as each of the two ways would fly it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct Stretch {
    /// How far the engines would have to take the ship.
    pub engines_m: f64,
    /// How far a Leap would carry it.
    pub leap_m: f64,
    /// What the engines would have to fly all the same after the Leap.
    pub tail_m: f64,
    /// What they would have to fly before it, past walls through which nothing leaps.
    pub walled_m: f64,
    /// How far a Leap may run on past its end.
    pub spare_m: f64,
    /// The flight is over as soon as the coasting ship has no more than this left to coast.
    pub coasts_in_m: f64,
    /// What the ship has to have charged before it leaps, when that is more than the Leap takes.
    pub start_mj: f64,
}

impl Stretch {
    /// A flight to `gap_m` from a point, by a Leap that comes to rest there as exactly as releases take effect.
    pub fn to_point(distance_m: f64, gap_m: f64) -> Self {
        let gap_m = gap_m.max(0.0);
        let off_m = crate::thermal::LEAP_INTO_RESIDUAL_TAIL_M.max(gap_m);
        Self { spare_m: off_m, ..Self::ends_short(distance_m, gap_m, off_m) }
    }

    /// A flight to `gap_m` from something, by a Leap that ends `stop_m` before it and runs no nearer.
    pub fn ends_short(distance_m: f64, gap_m: f64, stop_m: f64) -> Self {
        let engines_m = (distance_m - gap_m).max(0.0);
        Self {
            engines_m,
            leap_m: (distance_m - stop_m).max(0.0),
            tail_m: (stop_m - gap_m).clamp(0.0, engines_m),
            ..Self::default()
        }
    }
}

/// The heat that a stretch is flown in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StretchHeat {
    /// With the temperature outside as its `sunlit_external_k`.
    pub model: ThermalModel,
    pub internal_k: f64,
    pub overheat_at_k: f64,
}

/// What one way of flying a stretch costs the ship.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct WayCost {
    /// With turning, charging, speeding up and slowing down.
    pub time_s: f64,
    /// The part of it that the ship waits for charge.
    pub charging_s: f64,
    /// The part of it that the engines take after a Leap.
    pub tail_s: f64,
    pub fuel_kg: f64,
    pub charge_mj: f64,
    pub peak_k: Option<f64>,
}

/// Which way a stretch is flown, and what both would cost.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct FlightChoice {
    pub leaps: bool,
    pub reason: &'static str,
    /// The share of fuel and charge that it was made with.
    pub economy: f64,
    pub engines: WayCost,
    /// `None` when the ship cannot leap this stretch.
    pub leap: Option<WayCost>,
}

impl FlightChoice {
    pub fn can_leap(&self) -> bool {
        self.leap.is_some()
    }
}

impl LeapShipParams {
    /// The shortest way that a Leap of this ship takes it, from rest to rest.
    pub fn shortest_leap_m(&self) -> f64 {
        let online = (self.leap_cap_drain_mw / DEFAULT_LEAP_CAP_DRAIN_MW).round().max(1.0) as usize;
        leap_shortest_push_m(self.leap_speed_mps, estimate_leap_release_delay_s(online))
    }
}

/// Chooses between a Leap and the engines by what each costs this ship now. `economy` is the share of fuel and charge in
/// that, from 0, where only time counts, to 1, where time does not. Fuel and charge count as shares of what is aboard, and
/// both time and these are measured against the dearer way, so that no unit weighs more than another. A way that overheats
/// the ship loses against one that does not.
pub fn choose_way(
    ship: &LeapShipParams,
    stretch: &Stretch,
    heat: Option<&StretchHeat>,
    recharge_mw: f64,
    economy: f64,
) -> FlightChoice {
    use crate::thermal::{HeatOffsetMode, LEAP_ALIGN_OVERHEAD_S, predict_temp_after};
    let (cruise_mps, tau_s) = (ship.cruise_speed_mps.max(1.0), ship.tau_s());
    let economy = if economy.is_finite() { economy.clamp(0.0, 1.0) } else { DEFAULT_FLIGHT_ECONOMY };
    let cost = |parts: &[(f64, HeatOffsetMode)], charging_s: f64, tail_s: f64, charge_mj: f64| {
        let time_s: f64 = parts.iter().map(|(s, _)| s).sum();
        let peak_k = heat.map(|heat| {
            let (mut now_k, mut peak_k) = (heat.internal_k, heat.internal_k);
            for (s, mode) in parts {
                let goes_to_k = heat.model.sunlit_external_k + heat.model.offset_for_mode(*mode);
                let fades_s = if goes_to_k >= now_k { heat.model.tau_heat_s } else { heat.model.tau_cool_s };
                now_k = predict_temp_after(now_k, goes_to_k, *s, fades_s);
                peak_k = peak_k.max(now_k);
            }
            peak_k
        });
        // The ship burns about as much in a second on its engines as in a Leap.
        let fuel_kg = (time_s - charging_s) * ship.leap_fuel_rate_per_s.max(0.0);
        WayCost { time_s, charging_s, tail_s, fuel_kg, charge_mj, peak_k }
    };
    let engines_s = LEAP_ALIGN_OVERHEAD_S + stretch.engines_m / cruise_mps + tau_s;
    let engines = cost(&[(engines_s, HeatOffsetMode::Sublight)], 0.0, 0.0, 0.0);
    let stays = |reason| FlightChoice { leaps: false, reason, economy, engines, leap: None };
    if !ship.has_online_leap {
        return stays("no Leap online");
    }
    let leap_m = stretch.leap_m - stretch.walled_m;
    if leap_m <= 0.0 || ship.shortest_leap_m() > leap_m + stretch.spare_m {
        let is_walled = stretch.walled_m > 0.0;
        return stays(if is_walled { "a wall is in the lane" } else { "the shortest Leap would run past the end" });
    }
    let flown = simulate_leap_leg(ship, leap_m, 0.0, 0.0, false);
    let charging_s = if ship.cap_max_mj > 0.0 {
        // (what the capacitor does not hold at once has to come in on the way)
        let on_the_way_s = (flown.cap_used_mj - ship.cap_max_mj).max(0.0) / recharge_mw.max(0.25);
        let needs_mj = flown.cap_used_mj.max(stretch.start_mj);
        on_the_way_s + cap_recharge_wait_s(ship.cap_mj, needs_mj, ship.cap_max_mj, recharge_mw)
    } else {
        0.0
    };
    let coast_s = if stretch.coasts_in_m > 0.0 {
        let left_s = tau_s * (flown.peak_speed_mps * tau_s / stretch.coasts_in_m).max(1.0).ln();
        left_s.min(flown.decel_s)
    } else {
        flown.decel_s
    };
    let tail_s = if stretch.tail_m > 0.0 { stretch.tail_m / cruise_mps + tau_s } else { 0.0 };
    // Charge weighs by what is stored now, so that it is dear to a ship that has little of it.
    let charge_share = if ship.cap_max_mj > 0.0 { flown.cap_used_mj / ship.cap_mj.max(flown.cap_used_mj) } else { 0.0 };
    let parts = [
        (charging_s, HeatOffsetMode::Idle),
        (stretch.walled_m / cruise_mps, HeatOffsetMode::Sublight),
        (LEAP_ALIGN_OVERHEAD_S, HeatOffsetMode::Sublight),
        (flown.hold_s, HeatOffsetMode::Leap),
        (coast_s, HeatOffsetMode::Idle),
        (tail_s, HeatOffsetMode::Sublight),
    ];
    let leap = cost(&parts, charging_s, tail_s, flown.cap_used_mj);

    let overheats = |way: &WayCost| {
        way.peak_k.zip(heat).is_some_and(|(peak_k, heat)| heat.overheat_at_k > 0.0 && peak_k >= heat.overheat_at_k)
    };
    let (leaps, reason) = match (overheats(&leap), overheats(&engines)) {
        (false, true) => (true, "only the Leap keeps the ship cool"),
        (true, false) => (false, "only the engines keep the ship cool"),
        _ => {
            let of = |part: f64, whole: f64| if whole > 0.0 { part / whole } else { 0.0 };
            let leap_takes = of(leap.fuel_kg, ship.fuel_units) + charge_share;
            let engines_take = of(engines.fuel_kg, ship.fuel_units);
            let (most_s, most) = (leap.time_s.max(engines.time_s), leap_takes.max(engines_take));
            let costs = |time_s: f64, takes: f64| (1.0 - economy) * of(time_s, most_s) + economy * of(takes, most);
            if costs(leap.time_s, leap_takes) < costs(engines.time_s, engines_take) {
                (true, "the Leap costs less")
            } else {
                (false, "the engines cost less")
            }
        }
    };
    FlightChoice { leaps, reason, economy, engines, leap: Some(leap) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A heavy freighter with three Leaps in full sun, 16 K inside.
    fn freighter() -> (LeapShipParams, StretchHeat) {
        let ship = LeapShipParams {
            mass_kg: 15_450_000.0,
            agility: 0.42,
            cruise_speed_mps: 45.0,
            leap_speed_mps: 4_000.0,
            cap_mj: 1_414.0,
            cap_max_mj: 1_414.0,
            leap_cap_drain_mw: 6.0,
            fuel_units: 2_000.0,
            leap_fuel_rate_per_s: 0.029,
            brake_decel_mps2: 0.0,
            has_online_leap: true,
            online_boosters: 2,
        };
        let model = ThermalModel { sunlit_external_k: 400.0, ..ThermalModel::default() };
        (ship, StretchHeat { model, internal_k: 16.0, overheat_at_k: 500.0 })
    }

    #[test]
    fn a_short_stretch_goes_by_what_each_way_costs_this_ship() {
        let (ship, heat) = freighter();
        let way = Stretch::to_point(6_600.0, 50.0);
        let choose = |ship: &LeapShipParams, way: &Stretch, economy| {
            choose_way(ship, way, Some(&heat), STARTER_CAP_RECHARGE_MW, economy)
        };
        let usual = choose(&ship, &way, DEFAULT_FLIGHT_ECONOMY);
        let leap = usual.leap.unwrap();
        assert!(usual.leaps, "{usual:?}");
        assert!(leap.time_s < 60.0 && usual.engines.time_s > 140.0, "{usual:?}");
        assert!((8.0..16.0).contains(&leap.charge_mj) && leap.fuel_kg < usual.engines.fuel_kg, "{usual:?}");
        assert!(leap.peak_k.unwrap() < usual.engines.peak_k.unwrap(), "{usual:?}");

        let thrifty = choose(&ship, &way, 1.0);
        assert!(!thrifty.leaps && thrifty.can_leap(), "turned to charge and fuel: {thrifty:?}");

        let fast = LeapShipParams { cruise_speed_mps: 450.0, ..ship.clone() };
        let empty = LeapShipParams { cap_mj: 0.0, ..ship.clone() };
        let bare = LeapShipParams { has_online_leap: false, ..ship.clone() };
        let walled = Stretch { walled_m: 5_500.0, ..way };
        let short = Stretch::to_point(3_500.0, 50.0);
        assert!(choose(&ship, &short, DEFAULT_FLIGHT_ECONOMY).leaps);
        for (what, ship, way) in [
            ("fast cruise", &fast, &way),
            ("little charge", &empty, &short),
            ("no Leap", &bare, &way),
            ("a wall in the lane", &ship, &walled),
            ("nearer than the shortest Leap", &ship, &Stretch::to_point(1_500.0, 50.0)),
        ] {
            let choice = choose(ship, way, DEFAULT_FLIGHT_ECONOMY);
            assert!(!choice.leaps, "{what}: {choice:?}");
        }
    }

    #[test]
    fn a_way_that_overheats_the_ship_loses_against_one_that_does_not() {
        let (ship, mut heat) = freighter();
        heat.model.sunlit_external_k = 666.0;
        let choice = choose_way(&ship, &Stretch::to_point(6_600.0, 50.0), Some(&heat), 0.36, 1.0);
        assert!(choice.leaps && choice.engines.peak_k.unwrap() >= 500.0, "{choice:?}");
    }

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
}
