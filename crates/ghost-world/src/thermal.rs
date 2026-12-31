//! Empirical and game-exact dogma thermal model and Heat Leash safety-envelope calculations.
//!
//! Calibrated against live flight thermal telemetry:
//!
//!   tonnes      = mass_kg * 0.001
//!   capacity    = heat_capacity * tonnes
//!   conductance = heat_conductance * tonnes^(2/3) + (42.0 / 0.625) * quench_heat_rejection
//!   base        = external_k + continuous_heat / conductance
//!   T(t)        = base + (T0 - base) * exp(-dt / tau),  tau = capacity / conductance
//!
//! On the unquenched starter hull in sunlight (`external = 666.4 K`), this evaluates to
//! `tau = 45.0 s`, `flight_offset = +20.0 K`, and `idle_offset = +7.0 K`.

use crate::safety_filter::SafetyCalibration;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Cast temperature ceiling for casting (K).
pub const CAST_HEAT_LIMIT_K: f64 = 800.0;

/// Extra internal temperature margin reserved below `CAST_HEAT_LIMIT_K` for the cast's own heat (K).
pub const CAST_OWN_HEAT_MARGIN_K: f64 = 5.0;

/// Safe internal temperature threshold below `CAST_HEAT_LIMIT_K` where a cast can still start
/// cleanly (5 K margin below the 800 K lockout ceiling).
pub const CAST_SAFE_START_K: f64 = CAST_HEAT_LIMIT_K - CAST_OWN_HEAT_MARGIN_K;

/// Default heating thermal time constant (s) calibrated on an unquenched starter hull.
pub const DEFAULT_TAU_HEAT_S: f64 = 45.0;

/// Default steady-state internal temperature rise above external during active sublight flight (K).
pub const DEFAULT_FLIGHT_HEAT_OFFSET_K: f64 = 20.0;

/// Default steady-state internal temperature rise above external at rest (K).
pub const DEFAULT_IDLE_HEAT_OFFSET_K: f64 = 7.0;

/// Default steady-state internal temperature rise above external during Leap thrust (K).
pub const DEFAULT_LEAP_HEAT_OFFSET_K: f64 = 50.0;

/// Default steady-state internal temperature rise above external while charging a cast (K).
pub const DEFAULT_CAST_HEAT_OFFSET_K: f64 = 50.0;

/// Default external temperature threshold above which a ship is treated as sunlit (K).
pub const DEFAULT_SUNLIT_THRESHOLD_K: f64 = 50.0;

/// Default temperature buffer below `overheat_at` where return-to-shade begins (K).
pub const DEFAULT_THERMAL_SAFETY_MARGIN_K: f64 = 50.0;

/// Maximum safe internal ship temperature for engaging Leap travel (K).
/// Above this ceiling, Leap's added heat plus sunlight can push the ship into the 1,500 K
/// critical band where hull integrity drops rapidly; seek nearby shade at cruise first.
pub const MAX_SAFE_LEAP_INTERNAL_K: f64 = 1000.0;

/// Critical ship internal temperature threshold where thermal hull damage starts (K).
pub const SHIP_CRITICAL_TEMP_K: f64 = 1500.0;

/// Multiplier converting `QuenchHeatRejection` into thermal conductance (`42.0 / 0.625 = 67.2`).
pub const QUENCH_CONDUCTANCE_FACTOR: f64 = 42.0 / 0.625;

/// Reference frostline temperature in the thermal model (K).
pub const FROSTLINE_TEMP_K: f64 = 150.0;

/// Cosmic background / full-umbra external temperature floor (K).
pub const SHADOW_TEMP_K: f64 = 2.7;

/// Seconds required for `get_shell_status` heat `grace` to fill from 0.0 to 1.0 once internal
/// temperature exceeds `overheat_at` (500 K), calibrated from live server ticks
/// (`+1/90` per 1 s tick: `0.011, 0.011, 0.012, ...`).
pub const HEAT_GRACE_FILL_S: f64 = 90.0;

/// Seconds required for `get_shell_status` heat `grace` to drain from 1.0 back to 0.0 once
/// internal temperature drops below `overheat_at`, calibrated from live ticks
/// (`-2/90 = -1/45` per 1 s tick).
pub const HEAT_GRACE_DRAIN_S: f64 = 45.0;

/// Maximum peak heat `grace` targeted by zero-injury flight planning (`0.80` leaves 18 s margin
/// below the `1.0` latched-trigger cliff).
pub const SAFE_PEAK_GRACE: f64 = 0.80;

/// Exponential time scale `tau = temporalDriftCapacity / temporalDriftConductance` for Rift
/// Temporal Drift ("Strain") on Assemblies (`3.0 / 1.0 = 3.0 s`, 15x faster than thermal `tau`).
pub const STRAIN_TAU_S: f64 = 3.0;

/// Seconds required for `get_shell_status` `temporal_drift` ("Strain") `grace` to fill from
/// `0.0` to `1.0` inside a Crude Rift field, calibrated from live Rift telemetry
/// (`+1/30` per 1 s tick, 3x faster than Heat's `90.0 s`).
pub const STRAIN_GRACE_FILL_S: f64 = 30.0;

/// Seconds required for `temporal_drift` `grace` to drain from `1.0` back to `0.0` once outside
/// the Rift field, calibrated from live Rift telemetry (`-2/30 = -1/15` per 1 s tick).
pub const STRAIN_GRACE_DRAIN_S: f64 = 15.0;

/// Mean seconds per `+1` shell injury point while `temporal_drift` is `triggered == true`,
/// calibrated from live Rift telemetry (`17` points across `~188 s`).
pub const STRAIN_INJURY_INTERVAL_S: f64 = 11.1;

/// Strain immunity duration granted by one Phase Reagent (`96035`, `remedyTemporalDriftImmunityDuration`).
pub const PHASE_REAGENT_IMMUNITY_S: f64 = 180.0;

/// Maximum extraction range of the Crude Matter Extractor (`95503`, `maxRange = 35,000 m`).
/// Live Rift telemetry showed Strain already armed at `48.6 km` from Fine Old Fault, so
/// extraction range lies well inside the Rift's Strain field.
pub const CRUDE_EXTRACTOR_MAX_RANGE_M: f64 = 35_000.0;

/// Conversion ratio from thermal weapon damage (HP) to heat energy injected into the target
/// ship .
/// Verified against observed thermal weapon hits (66.7% thermal):
/// `delta_T_K = (thermal_damage_hp * 15_000.0 * heat_multiplier) / (specific_heat * mass_tonnes)`.
pub const THERMAL_DAMAGE_TO_HEAT_RATIO: f64 = 15_000.0;

/// Instant internal temperature rise (K) injected by `thermal_damage_hp` of thermal weapon damage
/// on a ship with `mass_kg` and `specific_heat_mj_per_k_t` (typically `2.5 MJ/(K*t)` on Assemblies).
/// Matches `ShipDogmaItem.add_damage_heat` before clamping to `attributeDamageHeatCeiling`.
pub fn thermal_damage_delta_k(
    thermal_damage_hp: f64,
    mass_kg: f64,
    specific_heat_mj_per_k_t: f64,
    heat_multiplier: f64,
) -> f64 {
    let cap = specific_heat_mj_per_k_t.max(0.0) * (mass_kg * 0.001).max(0.0);
    if cap <= 0.0 || thermal_damage_hp <= 0.0 || heat_multiplier <= 0.0 {
        return 0.0;
    }
    (thermal_damage_hp * THERMAL_DAMAGE_TO_HEAT_RATIO * heat_multiplier) / cap
}

/// Thermal model attributes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DogmaThermalParams {
    pub mass_kg: f64,
    pub heat_capacity: f64,
    pub heat_conductance: f64,
    pub continuous_heat: f64,
    pub quench_heat_rejection: f64,
}

impl DogmaThermalParams {
    /// Total thermal conductance: `HeatConductance * tonnes^(2/3) + 67.2 * QuenchHeatRejection`.
    /// Drops the passive conductance term when `heat_conductance <= 0.0`.
    pub fn conductance(&self) -> f64 {
        let tonnes = (self.mass_kg * 0.001).max(0.0);
        let passive = if self.heat_conductance > 0.0 && tonnes > 0.0 {
            self.heat_conductance * tonnes.powf(2.0 / 3.0)
        } else {
            0.0
        };
        passive + self.quench_heat_rejection.max(0.0) * QUENCH_CONDUCTANCE_FACTOR
    }

    /// Total heat capacity: `HeatCapacity * tonnes`.
    pub fn capacity(&self) -> f64 {
        let tonnes = (self.mass_kg * 0.001).max(0.0);
        self.heat_capacity.max(0.0) * tonnes
    }

    /// Exponential thermal time constant `tau = capacity / conductance` in seconds.
    /// Returns `None` when capacity or conductance is non-positive (temperature stays constant).
    pub fn tau_s(&self) -> Option<f64> {
        let cap = self.capacity();
        let cond = self.conductance();
        if cap > 0.0 && cond > 0.0 {
            Some(cap / cond)
        } else {
            None
        }
    }

    /// Steady-state internal temperature rise above external: `ContinuousHeat / conductance` (K).
    pub fn equilibrium_offset_k(&self) -> f64 {
        let cond = self.conductance();
        if cond > 0.0 {
            self.continuous_heat / cond
        } else {
            0.0
        }
    }
}

/// Per-ship thermal parameters parsed from live `get_ship_stats` JSON.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShipThermalProfile {
    pub mass_kg: f64,
    pub specific_heat_mj_per_k_t: f64,
    /// Total thermal conductance already reported by `get_ship_stats` ("Heat conductance").
    pub heat_conductance: f64,
    /// Percentage fuel thermal inefficiency reported by `get_ship_stats` ("Fuel Thermal Inefficiency").
    pub fuel_thermal_inefficiency_pct: Option<f64>,
}

impl ShipThermalProfile {
    /// Parses thermal parameters from a `get_ship_stats` JSON response.
    /// Returns `None` when mass, specific heat, or heat conductance are missing or non-positive.
    pub fn from_ship_stats_json(stats: &Value) -> Option<Self> {
        let mut mass_kg = None;
        let mut specific_heat = None;
        let mut conductance = None;
        let mut inefficiency_pct = None;

        for sec in stats.get("sections")?.as_array()? {
            for item in sec.get("stats").and_then(Value::as_array).into_iter().flatten() {
                let label = item.get("label").and_then(Value::as_str).unwrap_or("").trim();
                let val = item.get("value").and_then(Value::as_f64).filter(|v| v.is_finite());
                let unit = item.get("unit").and_then(Value::as_str).unwrap_or("").trim();
                if label.eq_ignore_ascii_case("Mass") {
                    mass_kg = val;
                } else if label.eq_ignore_ascii_case("Specific Heat") {
                    specific_heat = val;
                } else if label.eq_ignore_ascii_case("Heat conductance") {
                    conductance = val;
                } else if label.eq_ignore_ascii_case("Fuel Thermal Inefficiency")
                    && let Some(v) = val
                    && v >= 0.0
                {
                    let pct = if unit == "%" || v > 1.0 { v } else { v * 100.0 };
                    inefficiency_pct = Some(pct);
                }
            }
        }

        let mass_kg = mass_kg.filter(|v| *v > 0.0)?;
        let specific_heat_mj_per_k_t = specific_heat.filter(|v| *v > 0.0)?;
        let heat_conductance = conductance.filter(|v| *v > 0.0)?;
        Some(Self {
            mass_kg,
            specific_heat_mj_per_k_t,
            heat_conductance,
            fuel_thermal_inefficiency_pct: inefficiency_pct,
        })
    }

    /// Exponential thermal time constant `tau = specific_heat * tonnes / conductance` (s).
    pub fn tau_s(&self) -> f64 {
        let tonnes = (self.mass_kg * 0.001).max(0.0);
        let tau = (self.specific_heat_mj_per_k_t * tonnes) / self.heat_conductance.max(1e-9);
        tau.clamp(5.0, 600.0)
    }

    /// Steady-state internal temperature rise above `external_k` caused by burning fuel at
    /// `fuel_burn_per_min` kg/min (K).
    pub fn engine_offset_k(&self, fuel_burn_per_min: f64) -> Option<f64> {
        let pct = self.fuel_thermal_inefficiency_pct?;
        if !fuel_burn_per_min.is_finite() || fuel_burn_per_min < 0.0 || self.heat_conductance <= 0.0 {
            return None;
        }
        Some((2_500.0 * (fuel_burn_per_min / 60.0) * pct / self.heat_conductance).max(0.0))
    }
}

/// Observed or estimated per-mode fuel burn rates (kg/min) for computing engine heat offsets.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ShipFuelBurns {
    pub idle_per_min: Option<f64>,
    pub cruise_per_min: Option<f64>,
    pub leap_per_min: Option<f64>,
    pub cast_per_min: Option<f64>,
    pub warp_burn_per_s: Option<f64>,
}

/// Engine heat mode for a thermal segment or trip leg.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum HeatOffsetMode {
    Idle,
    Sublight,
    Leap,
    Cast,
    Custom(f64),
}

/// First-order Newton thermal parameters for a ship in a given solar environment.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ThermalModel {
    /// Heating time constant in seconds (empirically 45.0 s on a starter hull).
    pub tau_heat_s: f64,
    /// Cooling time constant in seconds (empirically 45.0 s on a starter hull).
    pub tau_cool_s: f64,
    /// Steady-state internal temperature offset above external during active sublight flight (K).
    pub flight_offset_k: f64,
    /// Steady-state internal temperature offset above external while idle (K).
    pub idle_offset_k: f64,
    /// Steady-state internal temperature offset above external during Leap thrust (K).
    #[serde(default = "default_leap_offset_k")]
    pub leap_offset_k: f64,
    /// Steady-state internal temperature offset above external while charging a cast (K).
    #[serde(default = "default_cast_offset_k")]
    pub cast_offset_k: f64,
    /// Reference sunlit external temperature used to project excursions while parked in shade (K).
    pub sunlit_external_k: f64,
    /// External temperature threshold above which the ship is treated as sunlit (K).
    pub sunlit_threshold_k: f64,
    /// Temperature buffer below `overheat_at` where return-to-shade should begin (K).
    pub safety_margin_k: f64,
}

fn default_leap_offset_k() -> f64 {
    DEFAULT_LEAP_HEAT_OFFSET_K
}

fn default_cast_offset_k() -> f64 {
    DEFAULT_CAST_HEAT_OFFSET_K
}

impl Default for ThermalModel {
    fn default() -> Self {
        Self {
            tau_heat_s: DEFAULT_TAU_HEAT_S,
            tau_cool_s: 45.0,
            flight_offset_k: DEFAULT_FLIGHT_HEAT_OFFSET_K,
            idle_offset_k: DEFAULT_IDLE_HEAT_OFFSET_K,
            leap_offset_k: DEFAULT_LEAP_HEAT_OFFSET_K,
            cast_offset_k: DEFAULT_CAST_HEAT_OFFSET_K,
            sunlit_external_k: 666.4,
            sunlit_threshold_k: DEFAULT_SUNLIT_THRESHOLD_K,
            safety_margin_k: DEFAULT_THERMAL_SAFETY_MARGIN_K,
        }
    }
}

impl ThermalModel {
    /// Builds a ship-specific `ThermalModel` from `get_ship_stats` thermal attributes and
    /// observed `get_vitals` fuel burn rates, falling back cleanly to starter-hull defaults when
    /// any attribute is absent.
    pub fn for_ship(
        profile: Option<&ShipThermalProfile>,
        burns: &ShipFuelBurns,
        sunlit_external_k: f64,
    ) -> Self {
        let mut model = Self {
            sunlit_external_k,
            ..Self::default()
        };
        let Some(prof) = profile else {
            return model;
        };
        let tau = prof.tau_s();
        model.tau_heat_s = tau;
        model.tau_cool_s = tau;

        if let Some(idle_burn) = burns.idle_per_min.filter(|b| b.is_finite() && *b >= 0.0)
            && let Some(off) = prof.engine_offset_k(idle_burn)
        {
            model.idle_offset_k = off;
        }
        let est_cruise_burn = burns
            .cruise_per_min
            .filter(|b| b.is_finite() && *b >= 0.0)
            .or_else(|| {
                burns
                    .idle_per_min
                    .filter(|b| b.is_finite() && *b > 0.0)
                    .map(|b| (b * 6.0).clamp(2.5, 18.0))
            });
        if let Some(cruise_burn) = est_cruise_burn
            && let Some(off) = prof.engine_offset_k(cruise_burn)
        {
            model.flight_offset_k = off;
        }
        let est_high_burn = burns
            .warp_burn_per_s
            .filter(|w| w.is_finite() && *w > 0.0)
            .map(|w| (w * 30.0).clamp(8.0, 45.0));
        if let Some(leap_burn) = burns
            .leap_per_min
            .filter(|b| b.is_finite() && *b >= 0.0)
            .or(est_high_burn)
            && let Some(off) = prof.engine_offset_k(leap_burn)
        {
            model.leap_offset_k = off;
        }
        if let Some(cast_burn) = burns
            .cast_per_min
            .filter(|b| b.is_finite() && *b >= 0.0)
            .or(burns.leap_per_min.filter(|b| b.is_finite() && *b >= 0.0))
            .or(est_high_burn)
            && let Some(off) = prof.engine_offset_k(cast_burn)
        {
            model.cast_offset_k = off;
        }
        model
    }

    /// Returns the engine heat offset above `external_k` (K) for `mode`.
    pub fn offset_for_mode(&self, mode: HeatOffsetMode) -> f64 {
        match mode {
            HeatOffsetMode::Idle => self.idle_offset_k.max(0.0),
            HeatOffsetMode::Sublight => self.flight_offset_k.max(0.0),
            HeatOffsetMode::Leap => self.leap_offset_k.max(0.0),
            HeatOffsetMode::Cast => self.cast_offset_k.max(0.0),
            HeatOffsetMode::Custom(k) => k.max(0.0),
        }
    }
}

/// Temperature-dependent heat grace fill rate (`1/s`) when `internal_k >= overheat_at_k`.
///
/// Near `overheat_at_k` (500 to 700 K) this stays close to `1 / base_grace_fill_s` (~0.011 to
/// 0.012 /s), accelerating steeply at star-side internal temperatures (~0.015 /s near 785 K,
/// ~0.020 /s near 870 K, ~0.024 /s near 936 K, and ~0.070 /s near 1,253 K).
pub fn grace_fill_rate_per_s(internal_k: f64, overheat_at_k: f64, base_grace_fill_s: f64) -> f64 {
    if !internal_k.is_finite()
        || !overheat_at_k.is_finite()
        || !base_grace_fill_s.is_finite()
        || base_grace_fill_s <= 0.0
        || internal_k < overheat_at_k
    {
        return 0.0;
    }
    let excess = (internal_k - overheat_at_k).max(0.0);
    let high_excess = (excess - 160.0).max(0.0);
    (1.0 / base_grace_fill_s) * (1.0 + (high_excess / 258.0).powi(2))
}

/// Whether the temperature outside a ship is that of sunlight, however weak, and not that of shade.
pub fn is_sunlight(external_k: f64) -> bool {
    external_k > SHADOW_TEMP_K + 0.5
}

/// Returns `true` when `external_k` is the game's uninitialized 295 K ambient reading reported
/// inside stations and immediately after a Stargate jump or Cast landing (before the ship moves
/// or begins another cast). Such readings must never calibrate a system's star frostline.
pub fn is_post_landing_sentinel_temp(external_k: f64) -> bool {
    external_k.is_finite() && (external_k - 295.0).abs() <= 0.5
}

/// Computes combined external temperature (K) from one or more stars `(frostline_m, distance_m, t_max_k)`
/// using the radiative equilibrium formula:
/// `T_i = min(t_max_k, 150 * sqrt(frostline_m / max(1, distance_m)))`,
/// `T_ext = max(2.7, (sum T_i^4)^(1/4))`.
pub fn star_external_temp_k(stars: &[(f64, f64, f64)]) -> f64 {
    let mut sum_pow4 = 0.0;
    for &(frostline_m, distance_m, t_max_k) in stars {
        if frostline_m <= 0.0 || t_max_k <= 0.0 {
            continue;
        }
        let d = distance_m.max(1.0);
        let ti = (FROSTLINE_TEMP_K * (frostline_m / d).sqrt()).min(t_max_k);
        sum_pow4 += ti.powi(4);
    }
    if sum_pow4 <= 0.0 {
        SHADOW_TEMP_K
    } else {
        sum_pow4.powf(0.25).max(SHADOW_TEMP_K)
    }
}

/// Output of `heat_leash`: remaining sunlit time/distance budget and return-to-shade trigger.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeatLeash {
    /// True when the ship's current external temperature indicates direct sunlight.
    pub currently_sunlit: bool,
    /// External temperature assumed for the sunlit budget (live external when sunlit, else model reference).
    pub assumed_external_k: f64,
    /// Internal equilibrium temperature under `assumed_external_k` in active flight (K).
    pub equilibrium_k: f64,
    /// Soft safety ceiling (`overheat_at - safety_margin_k`) targeted by the leash (K).
    pub margin_k: f64,
    /// Seconds until internal temperature reaches `overheat_at` under sunlit flight.
    pub seconds_to_overheat: f64,
    /// Seconds until internal temperature reaches `margin_k` under sunlit flight.
    pub seconds_to_margin: f64,
    /// Seconds required to cover `dist_to_shade_m` at `speed_m_s`.
    pub return_seconds: f64,
    /// Total remaining one-way sunlit distance before reaching `margin_k` (m).
    pub max_one_way_m: f64,
    /// Out-and-back sunlit radius from shade before reaching `margin_k` (m).
    pub max_round_trip_radius_m: f64,
    /// Additional outbound-and-return distance available from the current position (m).
    pub remaining_excursion_m: f64,
    /// True if returning straight to shade now arrives at or below `margin_k`.
    pub can_reach_shade_safely: bool,
    /// True when currently sunlit and return travel time meets or exceeds `seconds_to_margin`.
    pub return_now: bool,
}

/// Predicts internal temperature after `dt_s` seconds under constant equilibrium `equilibrium_k`.
pub fn predict_temp_after(internal_k: f64, equilibrium_k: f64, dt_s: f64, tau_s: f64) -> f64 {
    if dt_s <= 0.0 || tau_s <= 0.0 {
        return internal_k;
    }
    equilibrium_k + (internal_k - equilibrium_k) * (-dt_s / tau_s).exp()
}

/// Computes seconds required for internal temperature to reach `target_k` moving toward `equilibrium_k`.
///
/// Returns `0.0` if `internal_k` is already at or past `target_k` on the `equilibrium_k` side,
/// and `f64::INFINITY` if `equilibrium_k` never reaches `target_k`.
pub fn seconds_to_temp(internal_k: f64, equilibrium_k: f64, target_k: f64, tau_s: f64) -> f64 {
    if tau_s <= 0.0 {
        return 0.0;
    }
    let heating = equilibrium_k > internal_k;
    if heating {
        if internal_k >= target_k {
            return 0.0;
        }
        if equilibrium_k <= target_k {
            return f64::INFINITY;
        }
    } else {
        if internal_k <= target_k {
            return 0.0;
        }
        if equilibrium_k >= target_k {
            return f64::INFINITY;
        }
    }
    let ratio = (equilibrium_k - target_k) / (equilibrium_k - internal_k);
    if ratio <= 0.0 {
        return f64::INFINITY;
    }
    -tau_s * ratio.ln()
}

/// Forecast of remaining time to the last moment an escape can start and to heat loss
/// (shell failure or critical hull temperature), computed directly from Newton heating,
/// the 90 s heat grace, and calibrated shell injury rates.
/// Filters the client bug where a post-heat-death respawn leaves `heat.triggered = true` while
/// `armed = false` and `grace <= 0.001` until a real `grace >= 0.99` trigger cycle clears it.
/// Updates `stale` in place and returns the effective `heat_triggered` boolean.
pub fn filter_stale_heat_triggered(
    stale: &mut bool,
    raw_triggered: bool,
    armed: bool,
    grace: f64,
) -> bool {
    if !raw_triggered {
        *stale = false;
    } else if !armed && grace <= 0.001 {
        *stale = true;
    } else if grace >= 0.99 {
        *stale = false;
    }
    raw_triggered && armed && grace > 0.001 && !*stale
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeatLossForecast {
    /// Seconds until the last moment an escape can start (`0.0` if already past it).
    pub left_s: f64,
    /// Seconds until shell failure or `SHIP_CRITICAL_TEMP_K` if the ship stays exposed.
    pub death_s: f64,
    /// False when post-landing Emitter settling or shield drop finishes after the 800 K cast start ceiling.
    pub cast_possible: bool,
}

/// Computes `(left_s, death_s, cast_possible)` for a ship exposed to `external_k` (measured or
/// predicted from position via `star_external_temp_k`). `shield_drop_s` and `cast_settle_s`
/// overlap in parallel (lowering the shield during post-landing Emitter settling). Returns `None`
/// when the ship will not suffer fatal heat loss before cooling below `overheat_at_k`.
#[allow(clippy::too_many_arguments)]
pub fn forecast_heat_loss(
    internal_k: f64,
    external_k: f64,
    overheat_at_k: f64,
    heat_grace: f64,
    heat_triggered: bool,
    salve_immune_s: f64,
    shell_points: f64,
    shell_points_cap: f64,
    tau_heat_s: f64,
    idle_offset_k: f64,
    shield_drop_s: f64,
    cast_settle_s: f64,
    has_cast_gear: bool,
    cal: &SafetyCalibration,
) -> Option<HeatLossForecast> {
    if !internal_k.is_finite()
        || !external_k.is_finite()
        || !overheat_at_k.is_finite()
        || overheat_at_k <= 0.0
    {
        return None;
    }
    let eq_k = external_k + idle_offset_k.max(0.0);
    if eq_k <= overheat_at_k && internal_k < overheat_at_k {
        return None;
    }
    let tau = tau_heat_s.max(1.0);
    let t_overheat = if internal_k >= overheat_at_k {
        0.0
    } else {
        seconds_to_temp(internal_k, eq_k, overheat_at_k, tau)
    };
    if !t_overheat.is_finite() {
        return None;
    }
    let t_grace = if heat_triggered {
        0.0
    } else {
        let imm = salve_immune_s.max(0.0);
        let mut g = heat_grace.clamp(0.0, 1.0);
        let mut dt_acc = 0.0;
        let t_cool_end = if eq_k <= overheat_at_k {
            seconds_to_temp(internal_k, eq_k, overheat_at_k, tau)
        } else {
            f64::INFINITY
        };
        while g < 1.0 && dt_acc < 3_600.0 {
            let t_mid = t_overheat + imm + dt_acc + 0.5;
            if t_mid >= t_cool_end {
                return None;
            }
            let temp = predict_temp_after(internal_k, eq_k, t_mid, tau);
            let rate = grace_fill_rate_per_s(temp, overheat_at_k, HEAT_GRACE_FILL_S);
            if rate <= 0.0 {
                return None;
            }
            let rem = 1.0 - g;
            if rate >= rem {
                dt_acc += rem / rate;
                break;
            }
            g += rate;
            dt_acc += 1.0;
        }
        imm + dt_acc
    };
    let t_inj_start = t_overheat + t_grace;
    if eq_k <= overheat_at_k {
        let t_cool_below = seconds_to_temp(internal_k, eq_k, overheat_at_k, tau);
        if t_inj_start >= t_cool_below {
            return None;
        }
    }
    let pts_left = (shell_points_cap.max(1.0) - shell_points.max(0.0)).max(0.0);
    let mut pts = 0.0;
    let mut t_shell_death = t_inj_start;
    if pts_left > 0.0 {
        let mut elapsed = 0.0;
        let mut reached_cap = false;
        while pts < pts_left && elapsed < 3_600.0 {
            let temp = predict_temp_after(internal_k, eq_k, t_inj_start + elapsed + 0.5, tau);
            if temp >= SHIP_CRITICAL_TEMP_K {
                reached_cap = true;
                break;
            }
            let rate = cal.injury_rate_pts_per_s(temp, overheat_at_k);
            if temp <= overheat_at_k || rate <= 0.0 {
                if eq_k <= overheat_at_k {
                    return None;
                }
                elapsed = 3_600.0;
                break;
            }
            let rem = pts_left - pts;
            if rate >= rem {
                elapsed += rem / rate;
                reached_cap = true;
                break;
            }
            pts += rate;
            elapsed += 1.0;
        }
        if !reached_cap && eq_k <= overheat_at_k {
            return None;
        }
        t_shell_death = t_inj_start + elapsed;
    }
    let t_crit = if eq_k > SHIP_CRITICAL_TEMP_K || internal_k >= SHIP_CRITICAL_TEMP_K {
        seconds_to_temp(internal_k, eq_k, SHIP_CRITICAL_TEMP_K, tau)
    } else {
        f64::INFINITY
    };
    let death_s = t_shell_death.min(t_crit);

    let drop_s = shield_drop_s.max(0.0);
    let settle_s = cast_settle_s.max(0.0);
    let (left_s, cast_possible) = if has_cast_gear && eq_k >= CAST_SAFE_START_K {
        let t_cast = seconds_to_temp(internal_k, eq_k, CAST_SAFE_START_K, tau);
        let earliest_s = drop_s.max(settle_s);
        if !t_cast.is_finite() || t_cast < earliest_s {
            (0.0, false)
        } else {
            ((t_cast - drop_s).max(0.0), true)
        }
    } else {
        (
            (t_inj_start - drop_s).max(0.0),
            has_cast_gear && internal_k < CAST_SAFE_START_K,
        )
    };

    Some(HeatLossForecast {
        left_s: left_s.min(death_s),
        death_s,
        cast_possible,
    })
}

/// Evaluates the ship's thermal safety envelope ("Heat Leash").
///
/// When currently sunlit (`external_k >= model.sunlit_threshold_k`), uses live `external_k`.
/// When parked in shade, projects the excursion envelope against `model.sunlit_external_k`.
pub fn heat_leash(
    internal_k: f64,
    external_k: f64,
    overheat_at_k: f64,
    speed_m_s: f64,
    dist_to_shade_m: f64,
    model: &ThermalModel,
) -> HeatLeash {
    let currently_sunlit = external_k >= model.sunlit_threshold_k;
    let assumed_external_k = if currently_sunlit {
        external_k
    } else {
        model.sunlit_external_k
    };
    let equilibrium_k = assumed_external_k + model.flight_offset_k;
    let margin_k = (overheat_at_k - model.safety_margin_k).max(0.0);

    let seconds_to_overheat =
        seconds_to_temp(internal_k, equilibrium_k, overheat_at_k, model.tau_heat_s);
    let seconds_to_margin = seconds_to_temp(internal_k, equilibrium_k, margin_k, model.tau_heat_s);

    let dist = dist_to_shade_m.max(0.0);
    let speed = speed_m_s.max(0.0);

    let return_seconds = if dist <= 0.0 {
        0.0
    } else if speed > 0.0 {
        dist / speed
    } else {
        f64::INFINITY
    };

    let max_one_way_m = if speed > 0.0 {
        if seconds_to_margin.is_finite() {
            seconds_to_margin * speed
        } else {
            f64::INFINITY
        }
    } else {
        0.0
    };

    let max_round_trip_radius_m = if max_one_way_m.is_finite() {
        0.5 * max_one_way_m
    } else {
        f64::INFINITY
    };

    let remaining_excursion_m = if max_one_way_m.is_finite() {
        (0.5 * (max_one_way_m - dist)).max(0.0)
    } else {
        f64::INFINITY
    };

    let can_reach_shade_safely = return_seconds <= seconds_to_margin;
    let return_now = currently_sunlit && return_seconds >= seconds_to_margin;

    HeatLeash {
        currently_sunlit,
        assumed_external_k,
        equilibrium_k,
        margin_k,
        seconds_to_overheat,
        seconds_to_margin,
        return_seconds,
        max_one_way_m,
        max_round_trip_radius_m,
        remaining_excursion_m,
        can_reach_shade_safely,
        return_now,
    }
}

/// Estimates the median Newton time constant `tau` (seconds) from consecutive `(ts_s, internal_k, external_k)`
/// telemetry samples under a steady external environment.
pub fn fit_tau_from_samples(samples: &[(f64, f64, f64)], internal_offset_k: f64) -> Option<f64> {
    let mut taus = Vec::new();
    for pair in samples.windows(2) {
        let (t0, i0, e0) = pair[0];
        let (t1, i1, e1) = pair[1];
        let dt = t1 - t0;
        if !(0.5..=60.0).contains(&dt) {
            continue;
        }
        if (e1 - e0).abs() > 5.0 {
            continue;
        }
        if (i1 - i0).abs() < 1.0 {
            continue;
        }
        let t_eq = 0.5 * (e0 + e1) + internal_offset_k;
        let d0 = t_eq - i0;
        let d1 = t_eq - i1;
        if d0 * d1 <= 0.0 || d1.abs() < 5.0 {
            continue;
        }
        let ratio = d1 / d0;
        if ratio > 0.0 && ratio < 1.0 {
            let tau = -dt / ratio.ln();
            if tau.is_finite() && (1.0..=600.0).contains(&tau) {
                taus.push(tau);
            }
        }
    }
    if taus.is_empty() {
        return None;
    }
    taus.sort_by(f64::total_cmp);
    Some(taus[taus.len() / 2])
}

/// Projected shell heat-grace and injury trajectory across a sunlit excursion (plus post-arrival
/// shade cooldown tail), grounded in live tick calibration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShellHeatProjection {
    /// Peak internal ship temperature reached at the end of the sunlit leg (K).
    pub peak_internal_k: f64,
    /// Total seconds spent with `internal_k >= overheat_at_k` during the sunlit leg.
    pub seconds_above_overheat: f64,
    /// Peak `get_shell_status` heat `grace` counter reached (`0.0..=1.0`).
    pub peak_grace: f64,
    /// Whether `grace` reaches `1.0` and latches `triggered = true`.
    pub triggers_injury: bool,
    /// Total seconds with `triggered == true` (including post-shade cooling below 500 K and the
    /// full 45 s grace drain tail when `arrives_in_shade` is true). It latches at `grace >= 1.0`, and injuries
    /// go on until `grace` is back at `0.0`, also in shade.
    pub triggered_seconds: f64,
    /// Predicted shell injury points added by this leg (0 when `triggers_injury == false`), which come the
    /// faster the hotter the ship is ([`SafetyCalibration::injury_rate_pts_per_s`]).
    pub predicted_shell_injuries: u32,
    /// Post-arrival seconds required in shade to cool below 500 K and drain `grace` back to 0.0.
    pub post_shade_drain_s: f64,
    /// Minimum Thermal Salves (each providing `salve_duration_s` of immunity) required to keep
    /// `peak_grace <= SAFE_PEAK_GRACE` (`0.80`) and guarantee zero shell injuries.
    pub salves_needed_zero_injury: u32,
}

/// Projects shell heat `grace`, latched `triggered` state, post-shade drain tail, and predicted
/// shell injuries across a sunlit leg of `sunlit_duration_s` seconds using `thermal`.
///
/// `salves_used` models Thermal Salves consumed once `internal_k` crosses
/// `overheat_at_k`, each pausing `grace` accumulation for `salve_duration_s` (typically 30 s).
/// Note: Psyche Inoculation grants Corruption (`feralization`) immunity only, NOT heat immunity.
#[allow(clippy::too_many_arguments)]
pub fn predict_shell_heat_exposure(
    thermal: &ThermalModel,
    initial_internal_k: f64,
    initial_grace: f64,
    initial_triggered: bool,
    overheat_at_k: f64,
    sunlit_duration_s: f64,
    salves_used: u32,
    salve_duration_s: f64,
    arrives_in_shade: bool,
) -> ShellHeatProjection {
    let dur = sunlit_duration_s.max(0.0);
    let cal = SafetyCalibration::default();
    let sunlit_eq = thermal.sunlit_external_k + thermal.flight_offset_k;
    let shade_eq = SHADOW_TEMP_K + thermal.idle_offset_k;
    let peak_internal_k = predict_temp_after(initial_internal_k, sunlit_eq, dur, thermal.tau_heat_s);

    // The ship is above the line for one stretch of time at most: it crosses the line once in the sun, and once more
    // in shade when it gets there hot.
    let is_hot = |internal_k: f64| internal_k >= overheat_at_k;
    let crosses_after_s = |from_k: f64, to_k: f64, tau_s: f64| {
        if is_hot(from_k) == is_hot(to_k) {
            return f64::INFINITY;
        }
        seconds_to_temp(from_k, to_k, overheat_at_k, tau_s)
    };
    let crosses_s = crosses_after_s(initial_internal_k, sunlit_eq, thermal.tau_heat_s).min(dur);
    let hot_in_sun = if is_hot(initial_internal_k) { 0.0..crosses_s } else { crosses_s..dur };
    let seconds_above_overheat = hot_in_sun.end - hot_in_sun.start;
    let hot_in_shade_s = if arrives_in_shade && is_hot(peak_internal_k) {
        crosses_after_s(peak_internal_k, shade_eq, thermal.tau_cool_s)
    } else {
        0.0
    };
    let hot_s = seconds_above_overheat + hot_in_shade_s;

    let grace = initial_grace.clamp(0.0, 1.0);
    let mut heat = HeatEffect { grace, triggered: initial_triggered || grace >= 1.0, triggered_s: 0.0, injuries: 0.0 };
    let cool_rate = cal.injury_rate_pts_per_s(overheat_at_k, overheat_at_k);
    heat.cool(hot_in_sun.start, cool_rate);

    // Salves pause the effect at first. Then the grace fills (faster at higher internal temperature),
    // and once it is full, or if the ship was triggered before, there are injuries.
    let internal_k_at = |at_s: f64| {
        if at_s <= dur {
            return predict_temp_after(initial_internal_k, sunlit_eq, at_s, thermal.tau_heat_s);
        }
        predict_temp_after(peak_internal_k, shade_eq, at_s - dur, thermal.tau_cool_s)
    };
    let salve_total_s = f64::from(salves_used) * salve_duration_s.max(0.0);
    let unshielded_s = (hot_s - salve_total_s).max(0.0);
    let mut excess_hot_s = 0.0;
    if hot_s > 0.0 {
        let parts = hot_s.ceil().clamp(1.0, 1_200.0);
        let part_s = hot_s / parts;
        // Track zero-salve grace integral for `salves_needed_zero_injury`.
        let mut g_no_salve = heat.grace;
        let mut rem_salve = salve_total_s;
        for part in 0..parts as usize {
            let at_s = hot_in_sun.start + part_s * (part as f64 + 0.5);
            let temp = internal_k_at(at_s);
            let g_rate = grace_fill_rate_per_s(temp, overheat_at_k, HEAT_GRACE_FILL_S);
            if g_no_salve < SAFE_PEAK_GRACE && !heat.triggered {
                let dg = g_rate * part_s;
                if g_no_salve + dg <= SAFE_PEAK_GRACE {
                    g_no_salve += dg;
                } else {
                    let frac_free = (SAFE_PEAK_GRACE - g_no_salve) / dg.max(1e-9);
                    g_no_salve = SAFE_PEAK_GRACE;
                    excess_hot_s += part_s * (1.0 - frac_free).max(0.0);
                }
            } else {
                excess_hot_s += part_s;
            }
            if rem_salve >= part_s {
                rem_salve -= part_s;
                continue;
            }
            let active_s = part_s - rem_salve;
            rem_salve = 0.0;
            if !heat.triggered {
                let dg = g_rate * active_s;
                if heat.grace + dg < 1.0 {
                    heat.grace += dg;
                } else {
                    let fill_part = if dg > 0.0 {
                        ((1.0 - heat.grace) / g_rate).min(active_s)
                    } else {
                        0.0
                    };
                    heat.grace = 1.0;
                    heat.triggered = true;
                    let inj_s = (active_s - fill_part).max(0.0);
                    heat.triggered_s += inj_s;
                    heat.injuries += inj_s * cal.injury_rate_pts_per_s(temp, overheat_at_k);
                }
            } else {
                heat.triggered_s += active_s;
                heat.injuries += active_s * cal.injury_rate_pts_per_s(temp, overheat_at_k);
            }
        }
    }
    let _ = unshielded_s;
    let peak_grace = heat.grace;
    heat.cool(dur - hot_in_sun.end, cool_rate);
    let mut post_shade_drain_s = 0.0;
    if arrives_in_shade {
        post_shade_drain_s = hot_in_shade_s + heat.grace * HEAT_GRACE_DRAIN_S;
        heat.cool(f64::INFINITY, cool_rate);
    }

    let salves_needed_zero_injury = if excess_hot_s > 0.0 && salve_duration_s > 0.0 {
        (excess_hot_s / salve_duration_s).ceil() as u32
    } else {
        0
    };

    ShellHeatProjection {
        peak_internal_k,
        seconds_above_overheat,
        peak_grace,
        triggers_injury: heat.triggered || heat.triggered_s > 0.0,
        triggered_seconds: heat.triggered_s,
        predicted_shell_injuries: heat.injuries.floor() as u32,
        post_shade_drain_s,
        salves_needed_zero_injury,
    }
}

/// The heat effect of a shell: its grace, whether it is triggered, and for how long and with how many injuries it
/// has been.
struct HeatEffect {
    grace: f64,
    triggered: bool,
    triggered_s: f64,
    injuries: f64,
}

impl HeatEffect {
    /// Spends time below the overheating temperature. The grace drains, and until it is gone a triggered ship takes
    /// injuries.
    fn cool(&mut self, time_s: f64, injuries_per_s: f64) {
        let drains_s = (self.grace * HEAT_GRACE_DRAIN_S).min(time_s);
        if self.triggered {
            self.triggered_s += drains_s;
            self.injuries += drains_s * injuries_per_s;
        }
        self.grace -= drains_s / HEAT_GRACE_DRAIN_S;
        if self.grace <= 1e-9 {
            (self.grace, self.triggered) = (0.0, false);
        }
    }
}

/// Ship thermal and shell parameters for shared whole-trip heat simulation (`trip_heat`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TripHeatShip {
    pub internal_k: f64,
    pub overheat_at_k: f64,
    pub heat_grace: f64,
    pub heat_triggered: bool,
    pub heat_immune: bool,
    pub salve_immune_s: f64,
    pub thermal: ThermalModel,
    pub salves: u32,
    pub salve_duration_s: f64,
    pub shell_points: f64,
    pub shell_points_cap: f64,
    pub shield_drop_s: f64,
    pub cast_settle_s: f64,
    pub cast_charge_s: f64,
    pub has_cast_gear: bool,
    /// Extra internal temperature margin reserved below `CAST_HEAT_LIMIT_K` for the cast's own heat.
    /// Defaults to `CAST_OWN_HEAT_MARGIN_K` (5.0 K) when `None`.
    pub cast_heat_margin_k: Option<f64>,
}

impl Default for TripHeatShip {
    fn default() -> Self {
        Self {
            internal_k: 45.0,
            overheat_at_k: 500.0,
            heat_grace: 0.0,
            heat_triggered: false,
            heat_immune: false,
            salve_immune_s: 0.0,
            thermal: ThermalModel::default(),
            salves: 0,
            salve_duration_s: 30.0,
            shell_points: 0.0,
            shell_points_cap: 100.0,
            shield_drop_s: 0.0,
            cast_settle_s: 20.0,
            cast_charge_s: 18.6,
            has_cast_gear: false,
            cast_heat_margin_k: None,
        }
    }
}

/// One ordered leg of a planned trip evaluated by `trip_heat`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TripHeatLeg {
    /// External temperature (K) along this leg. `None` marks unknown heat and causes `trip_heat`
    /// to return `Err(...)`.
    pub external_k: Option<f64>,
    /// Duration of this leg in seconds (transit, wait, or stay).
    pub seconds: f64,
    /// Engine heat offset mode active during this leg.
    pub offset: HeatOffsetMode,
    /// True when a cast charges and departs at the end of this leg (adds `cast_charge_s` at
    /// `HeatOffsetMode::Cast` under this leg's `external_k` and checks the 800 K cast ceiling).
    pub starts_cast: bool,
    /// True when this leg begins right after a cast landing (adds `cast_settle_s` before a next
    /// cast can start and records a `LandingHeatReport`).
    pub is_landing: bool,
    /// Optional human-readable label for refusal diagnostics.
    pub label: Option<String>,
}

/// Post-landing cast readiness and failed-escape-cast survivability report for one cast landing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LandingHeatReport {
    pub leg_index: usize,
    pub label: Option<String>,
    pub external_k: f64,
    /// Internal temperature (K) once the cast drive is ready again after `cast_settle_s` (and
    /// any active `shield_drop_s` overlap).
    pub ready_internal_k: f64,
    /// Peak internal temperature (K) reached while the next cast charges (`cast_charge_s`).
    pub cast_charge_peak_k: f64,
    /// Effective cast lockout ceiling (`CAST_HEAT_LIMIT_K - cast_heat_margin_k`).
    pub cast_limit_k: f64,
    /// True when the ship can still start a cast when ready and throughout its charge without
    /// hitting `cast_limit_k`.
    pub can_start_cast: bool,
    /// True when the ship survives if the first escape cast from this landing fails and a second
    /// escape cast has to charge (below `cast_limit_k` at second start, below critical hull temp,
    /// and without fatal shell loss).
    pub survives_failed_escape_cast: bool,
}

/// Whole-trip thermal forecast produced by `trip_heat`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TripHeat {
    pub peak_k: f64,
    pub peak_at_s: f64,
    pub end_internal_k: f64,
    pub total_s: f64,
    pub seconds_above_overheat: f64,
    pub peak_grace: f64,
    pub end_grace: f64,
    pub triggers_injury: bool,
    pub predicted_shell_injuries: u32,
    pub salves_used: u32,
    pub salves_needed_zero_injury: u32,
    pub landings: Vec<LandingHeatReport>,
    /// First blocking refusal reason, or `None` when the planned trip passes both cast-readiness
    /// and shell-injury checks.
    pub refused: Option<String>,
    /// True when every landing survives a failed first escape cast followed by a second charge.
    pub survives_failed_escape_cast: bool,
}

/// Pure whole-trip thermal forecast shared by `gmind` and the fleet coordinator.
///
/// Checks two invariants across every leg in order:
/// 1. At every cast landing and cast departure, internal temperature when the drive is ready again
///    and while the next cast charges stays below `CAST_HEAT_LIMIT_K` (minus cast own-heat margin).
/// 2. Across the whole trip (including stops and cast charging), internal temperature stays below
///    critical hull damage and causes zero shell injury (accounting for available Thermal Salves).
///
/// Returns `Err(...)` when any required input (such as a leg's `external_k` or ship temperature)
/// is missing or non-finite. Callers must fail closed on `Err` unless already escaping deadly heat
/// to a cooler place.
pub fn trip_heat(ship: &TripHeatShip, legs: &[TripHeatLeg]) -> Result<TripHeat, String> {
    if !ship.internal_k.is_finite() {
        return Err("missing ship internal_k".to_owned());
    }
    if !ship.overheat_at_k.is_finite() || ship.overheat_at_k <= 0.0 {
        return Err("missing ship overheat_at_k".to_owned());
    }
    if !ship.thermal.tau_heat_s.is_finite()
        || ship.thermal.tau_heat_s <= 0.0
        || !ship.thermal.tau_cool_s.is_finite()
        || ship.thermal.tau_cool_s <= 0.0
    {
        return Err("invalid ship thermal time constant".to_owned());
    }
    if !ship.shell_points.is_finite() || !ship.shell_points_cap.is_finite() || ship.shell_points_cap <= 0.0 {
        return Err("invalid ship shell_points".to_owned());
    }
    for (idx, leg) in legs.iter().enumerate() {
        let Some(ext) = leg.external_k else {
            let tag = leg.label.as_deref().unwrap_or("leg");
            return Err(format!("unknown external_k for {tag} (index {idx})"));
        };
        if !ext.is_finite() {
            let tag = leg.label.as_deref().unwrap_or("leg");
            return Err(format!("non-finite external_k for {tag} (index {idx})"));
        }
        if !leg.seconds.is_finite() || leg.seconds < 0.0 {
            let tag = leg.label.as_deref().unwrap_or("leg");
            return Err(format!("invalid duration for {tag} (index {idx})"));
        }
    }

    let cal = SafetyCalibration::default();
    let cast_margin = ship
        .cast_heat_margin_k
        .filter(|m| m.is_finite() && *m >= 0.0)
        .unwrap_or(CAST_OWN_HEAT_MARGIN_K);
    let cast_limit_k = (CAST_HEAT_LIMIT_K - cast_margin).max(100.0);
    let salve_dur = ship.salve_duration_s.max(0.0);
    let crit_limit_k = cal.critical_temp_ceiling_k;

    #[derive(Clone)]
    struct State {
        internal_k: f64,
        grace: f64,
        triggered: bool,
        immune_s: f64,
        salves_left: u32,
        salves_used: u32,
        shell_points: f64,
        injuries: f64,
        elapsed_s: f64,
        peak_k: f64,
        peak_at_s: f64,
        peak_grace: f64,
        hot_s: f64,
        excess_hot_s: f64,
        g_no_salve: f64,
    }

    let mut st = State {
        internal_k: ship.internal_k,
        grace: ship.heat_grace.clamp(0.0, 1.0),
        triggered: ship.heat_triggered || ship.heat_grace >= 1.0,
        immune_s: if ship.heat_immune {
            ship.salve_immune_s.max(3_600.0)
        } else {
            ship.salve_immune_s.max(0.0)
        },
        salves_left: ship.salves,
        salves_used: 0,
        shell_points: ship.shell_points.max(0.0),
        injuries: 0.0,
        elapsed_s: 0.0,
        peak_k: ship.internal_k,
        peak_at_s: 0.0,
        peak_grace: ship.heat_grace.clamp(0.0, 1.0),
        hot_s: 0.0,
        excess_hot_s: 0.0,
        g_no_salve: ship.heat_grace.clamp(0.0, 1.0),
    };

    let step_span = |st: &mut State,
                     duration_s: f64,
                     external_k: f64,
                     offset_k: f64,
                     auto_salve: bool| {
        if duration_s <= 0.0 {
            return;
        }
        let n = duration_s.ceil().clamp(1.0, 3_600.0) as usize;
        let dt = duration_s / (n as f64);
        let eq_k = external_k + offset_k.max(0.0);
        let decay_heat = (-dt / ship.thermal.tau_heat_s).exp();
        let decay_cool = (-dt / ship.thermal.tau_cool_s).exp();
        let drain_step = dt / HEAT_GRACE_DRAIN_S;
        for _ in 0..n {
            let decay = if eq_k >= st.internal_k { decay_heat } else { decay_cool };
            st.internal_k = eq_k + (st.internal_k - eq_k) * decay;
            st.elapsed_s += dt;
            if st.internal_k > st.peak_k {
                st.peak_k = st.internal_k;
                st.peak_at_s = st.elapsed_s;
            }
            if st.internal_k >= ship.overheat_at_k {
                st.hot_s += dt;
                let g_rate = grace_fill_rate_per_s(st.internal_k, ship.overheat_at_k, HEAT_GRACE_FILL_S);
                if st.g_no_salve < SAFE_PEAK_GRACE && !ship.heat_triggered {
                    let dg = g_rate * dt;
                    if st.g_no_salve + dg <= SAFE_PEAK_GRACE {
                        st.g_no_salve += dg;
                    } else {
                        let frac_free = (SAFE_PEAK_GRACE - st.g_no_salve) / dg.max(1e-9);
                        st.g_no_salve = SAFE_PEAK_GRACE;
                        st.excess_hot_s += dt * (1.0 - frac_free).max(0.0);
                    }
                } else {
                    st.excess_hot_s += dt;
                }
                if auto_salve
                    && st.immune_s <= 0.0
                    && salve_dur > 0.0
                    && st.salves_left > 0
                    && (st.triggered || st.grace + g_rate * dt >= SAFE_PEAK_GRACE)
                {
                    st.salves_left -= 1;
                    st.salves_used += 1;
                    st.immune_s = salve_dur;
                }
                if st.immune_s > 0.0 {
                    st.immune_s = (st.immune_s - dt).max(0.0);
                } else if !st.triggered {
                    let dg = g_rate * dt;
                    if st.grace + dg < 1.0 {
                        st.grace += dg;
                    } else {
                        let fill_s = if g_rate > 0.0 {
                            ((1.0 - st.grace) / g_rate).min(dt)
                        } else {
                            0.0
                        };
                        st.grace = 1.0;
                        st.triggered = true;
                        let inj_s = (dt - fill_s).max(0.0);
                        let pts = inj_s * cal.injury_rate_pts_per_s(st.internal_k, ship.overheat_at_k);
                        st.injuries += pts;
                        st.shell_points += pts;
                    }
                } else {
                    let pts = dt * cal.injury_rate_pts_per_s(st.internal_k, ship.overheat_at_k);
                    st.injuries += pts;
                    st.shell_points += pts;
                }
                st.peak_grace = st.peak_grace.max(st.grace);
            } else {
                if st.immune_s > 0.0 {
                    st.immune_s = (st.immune_s - dt).max(0.0);
                }
                let drains = st.grace.min(drain_step);
                if st.triggered && drains > 0.0 && st.immune_s <= 0.0 {
                    let drain_s = drains * HEAT_GRACE_DRAIN_S;
                    let pts = drain_s * cal.injury_rate_pts_per_s(ship.overheat_at_k, ship.overheat_at_k);
                    st.injuries += pts;
                    st.shell_points += pts;
                }
                st.grace = (st.grace - drain_step).max(0.0);
                if st.grace <= 1e-9 {
                    st.grace = 0.0;
                    st.triggered = false;
                }
                st.g_no_salve = (st.g_no_salve - drain_step).max(0.0);
            }
        }
    };

    let mut landings = Vec::new();
    let mut refused: Option<String> = None;
    let mut all_survive_failed_escape = true;
    let mut all_legs_cool = !legs.is_empty();
    let mut shield_drop_pending = ship.shield_drop_s.max(0.0);

    for (idx, leg) in legs.iter().enumerate() {
        let ext_k = leg.external_k.expect("validated above");
        let leg_eq_k = ext_k + ship.thermal.offset_for_mode(leg.offset);
        if leg_eq_k >= ship.overheat_at_k
            || (leg.is_landing && ext_k + ship.thermal.idle_offset_k >= ship.overheat_at_k)
            || (leg.starts_cast && ext_k + ship.thermal.cast_offset_k >= ship.overheat_at_k)
        {
            all_legs_cool = false;
        }
        let label = leg
            .label
            .clone()
            .unwrap_or_else(|| format!("leg {}", idx + 1));

        if leg.is_landing {
            // Post-landing settle overlaps any shield drop in parallel.
            let settle_s = ship.cast_settle_s.max(0.0).max(shield_drop_pending);
            shield_drop_pending = 0.0;
            let mut probe = st.clone();
            step_span(&mut probe, settle_s, ext_k, ship.thermal.idle_offset_k, true);
            let ready_internal_k = probe.internal_k;
            let mut charge_probe = probe.clone();
            // Measure only the post-landing charge window, not pre-landing peaks from earlier legs.
            charge_probe.peak_k = ready_internal_k;
            let charge_s = ship.cast_charge_s.max(0.0);
            step_span(&mut charge_probe, charge_s, ext_k, ship.thermal.cast_offset_k, true);
            let cast_charge_peak_k = charge_probe.peak_k.max(ready_internal_k);
            let can_start_cast = ready_internal_k < cast_limit_k && cast_charge_peak_k < cast_limit_k;

            // Second question: does the ship survive if the first escape cast fails and a second
            // escape cast has to charge?
            let mut retry_probe = charge_probe.clone();
            retry_probe.peak_k = charge_probe.internal_k;
            let second_can_start = retry_probe.internal_k < cast_limit_k;
            step_span(&mut retry_probe, charge_s, ext_k, ship.thermal.cast_offset_k, true);
            let survives_failed_escape_cast = ship.has_cast_gear
                && can_start_cast
                && second_can_start
                && retry_probe.peak_k < crit_limit_k
                && retry_probe.shell_points < ship.shell_points_cap;
            if !survives_failed_escape_cast {
                all_survive_failed_escape = false;
            }
            if refused.is_none() && ship.has_cast_gear && !can_start_cast {
                refused = Some(format!(
                    "{label}: internal heat reaches {ready_internal_k:.0} K when cast drive is ready and {cast_charge_peak_k:.0} K while charging (limit {cast_limit_k:.0} K at {ext_k:.0} K external)"
                ));
            }
            landings.push(LandingHeatReport {
                leg_index: idx,
                label: leg.label.clone(),
                external_k: ext_k,
                ready_internal_k,
                cast_charge_peak_k,
                cast_limit_k,
                can_start_cast,
                survives_failed_escape_cast,
            });
            // Advance actual state through post-landing settle if the leg is shorter than settle.
            let actual_leg_s = leg.seconds.max(settle_s);
            let settle_part = settle_s.min(actual_leg_s);
            step_span(&mut st, settle_part, ext_k, ship.thermal.idle_offset_k, true);
            let rest_s = (actual_leg_s - settle_part).max(0.0);
            step_span(&mut st, rest_s, ext_k, ship.thermal.offset_for_mode(leg.offset), true);
        } else {
            if shield_drop_pending > 0.0 {
                step_span(&mut st, shield_drop_pending, ext_k, ship.thermal.idle_offset_k, true);
                shield_drop_pending = 0.0;
            }
            step_span(&mut st, leg.seconds, ext_k, ship.thermal.offset_for_mode(leg.offset), true);
        }

        if leg.starts_cast {
            let start_k = st.internal_k;
            let charge_s = ship.cast_charge_s.max(0.0);
            step_span(&mut st, charge_s, ext_k, ship.thermal.cast_offset_k, true);
            if refused.is_none() && (start_k >= cast_limit_k || st.internal_k >= cast_limit_k) {
                refused = Some(format!(
                    "{label}: cast cannot start/charge at {start_k:.0}..{:.0} K internal (limit {cast_limit_k:.0} K at {ext_k:.0} K external)",
                    st.internal_k
                ));
            }
        }
    }

    let predicted_shell_injuries = st.injuries.floor() as u32;
    let triggers_injury = st.triggered || st.injuries >= 1.0 || predicted_shell_injuries > 0;
    let salves_needed_zero_injury = if st.excess_hot_s > 0.0 && salve_dur > 0.0 {
        (st.excess_hot_s / salve_dur).ceil() as u32
    } else {
        0
    };

    if refused.is_none() && st.peak_k >= crit_limit_k {
        refused = Some(format!(
            "trip reaches critical internal temperature {:.0} K at {:.0} s (ceiling {crit_limit_k:.0} K)",
            st.peak_k, st.peak_at_s
        ));
    }
    if refused.is_none() && triggers_injury && !all_legs_cool {
        refused = Some(format!(
            "trip causes shell heat injury (peak {:.0} K, {:.0} s above {:.0} K, peak grace {:.2}, projected {} injury point(s), need {} Thermal Salve(s), have {})",
            st.peak_k,
            st.hot_s,
            ship.overheat_at_k,
            st.peak_grace,
            predicted_shell_injuries,
            salves_needed_zero_injury,
            ship.salves
        ));
    }

    Ok(TripHeat {
        peak_k: st.peak_k,
        peak_at_s: st.peak_at_s,
        end_internal_k: st.internal_k,
        total_s: st.elapsed_s,
        seconds_above_overheat: st.hot_s,
        peak_grace: st.peak_grace,
        end_grace: st.grace,
        triggers_injury,
        predicted_shell_injuries,
        salves_used: st.salves_used,
        salves_needed_zero_injury,
        landings,
        refused,
        survives_failed_escape_cast: all_survive_failed_escape,
    })
}

/// Turn-to-align overhead (s) before a Leap engages (live logs show ~1.1 to 2.5 s).
pub const LEAP_ALIGN_OVERHEAD_S: f64 = 2.0;
/// Expected residual sublight engine approach distance (m) after a `LeapLeg::into` point Leap
/// (release latency and coast scatter along the line; capped at 15% of leg distance).
pub const LEAP_INTO_RESIDUAL_TAIL_M: f64 = 400.0;
/// Residual sublight engine approach distance (m) when a Leap stops short of a wall or obstacle.
pub const LEAP_STOP_SHORT_TAIL_M: f64 = 2_000.0;

/// Builds the ordered `TripHeatLeg` sequence for flying `distance_m` through `external_k` as
/// `gmind` actually flies it: either a Leap (turn/align + Leap/coast + residual sublight engine
/// tail at `cruise_speed_mps`), or a pure sublight engine leg.
///
/// Both `gmind` and the fleet coordinator call this helper so pre-departure heat checks count the
/// real Leap plus engine tail rather than Leap time alone.
pub fn point_flight_heat_legs(
    params: &crate::leap::LeapShipParams,
    distance_m: f64,
    gap_m: f64,
    external_k: Option<f64>,
    use_leap: bool,
    residual_tail_m: f64,
    label: Option<String>,
) -> Vec<TripHeatLeg> {
    let dist_m = distance_m.max(0.0);
    let gap = gap_m.max(0.0);
    let cruise_mps = params.cruise_speed_mps.max(25.0);
    if !use_leap || dist_m <= gap {
        let run_m = (dist_m - gap).max(0.0);
        let dur_s = if run_m > 0.0 { run_m / cruise_mps + 2.0 } else { 0.0 };
        return vec![TripHeatLeg {
            external_k,
            seconds: dur_s,
            offset: HeatOffsetMode::Sublight,
            starts_cast: false,
            is_landing: false,
            label,
        }];
    }

    let tail_m = residual_tail_m.max(0.0).min(dist_m * 0.25);
    let leap_d = (dist_m - tail_m).max(0.0);
    let kin = crate::leap::simulate_leap_leg(params, leap_d, 0.0, 0.2, false);
    let base_label = label.unwrap_or_else(|| "flight leg".to_owned());
    let mut legs = Vec::with_capacity(4);
    legs.push(TripHeatLeg {
        external_k,
        seconds: LEAP_ALIGN_OVERHEAD_S,
        offset: HeatOffsetMode::Sublight,
        starts_cast: false,
        is_landing: false,
        label: Some(format!("{base_label} (align)")),
    });
    if kin.hold_s > 0.0 {
        legs.push(TripHeatLeg {
            external_k,
            seconds: kin.hold_s,
            offset: HeatOffsetMode::Leap,
            starts_cast: false,
            is_landing: false,
            label: Some(format!("{base_label} (leap hold)")),
        });
    }
    if kin.decel_s > 0.0 {
        legs.push(TripHeatLeg {
            external_k,
            seconds: kin.decel_s,
            offset: HeatOffsetMode::Idle,
            starts_cast: false,
            is_landing: false,
            label: Some(format!("{base_label} (leap coast)")),
        });
    }
    let tail_run_m = (tail_m - gap).max(0.0);
    if tail_run_m > 0.0 {
        legs.push(TripHeatLeg {
            external_k,
            seconds: tail_run_m / cruise_mps,
            offset: HeatOffsetMode::Sublight,
            starts_cast: false,
            is_landing: false,
            label: Some(format!("{base_label} (engine tail {:.0} m)", tail_run_m)),
        });
    }
    legs
}

/// Simulates total flight time (s), peak internal temperature (K), and capacitor burn (MJ) for one
/// point-to-point leg using [`point_flight_heat_legs`] (align + Leap with `leap_offset_k` +
/// residual sublight engine tail with `flight_offset_k`).
pub fn simulate_point_flight_thermal(
    params: &crate::leap::LeapShipParams,
    thermal: &ThermalModel,
    start_internal_k: f64,
    distance_m: f64,
    gap_m: f64,
    use_leap: bool,
    residual_tail_m: f64,
) -> (f64, f64, f64) {
    let legs = point_flight_heat_legs(
        params,
        distance_m,
        gap_m,
        Some(thermal.sunlit_external_k),
        use_leap,
        residual_tail_m,
        None,
    );
    let mut cur_k = start_internal_k;
    let mut peak_k = start_internal_k;
    let mut total_s = 0.0;
    for leg in &legs {
        let eq = thermal.sunlit_external_k + thermal.offset_for_mode(leg.offset);
        let tau = if eq >= cur_k { thermal.tau_heat_s } else { thermal.tau_cool_s };
        cur_k = predict_temp_after(cur_k, eq, leg.seconds, tau);
        peak_k = peak_k.max(cur_k);
        total_s += leg.seconds;
    }
    let cap_used_mj = if use_leap {
        let tail_m = residual_tail_m.max(0.0).min(distance_m.max(0.0) * 0.25);
        crate::leap::simulate_leap_leg(params, (distance_m - tail_m).max(0.0), 0.0, 0.2, false)
            .cap_used_mj
    } else {
        0.0
    };
    (total_s, peak_k, cap_used_mj)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_flight_heat_legs_counts_leap_and_residual_engine_tail() {
        let params = crate::leap::LeapShipParams {
            mass_kg: 1_750_000.0,
            agility: 2.1,
            cruise_speed_mps: 61.35,
            leap_speed_mps: 2_061.4,
            cap_mj: 257.0,
            cap_max_mj: 257.0,
            leap_cap_drain_mw: 2.0,
            fuel_units: 700.0,
            leap_fuel_rate_per_s: 0.03,
            brake_decel_mps2: 0.0,
            has_online_leap: true,
            online_boosters: 2,
        };
        let thermal = ThermalModel { sunlit_external_k: 666.2, ..ThermalModel::default() };
        let (_, peak_into_k, _) = simulate_point_flight_thermal(
            &params,
            &thermal,
            11.4,
            19_900.0,
            20.0,
            true,
            LEAP_INTO_RESIDUAL_TAIL_M,
        );
        let (_, peak_long_tail_k, _) = simulate_point_flight_thermal(
            &params,
            &thermal,
            11.4,
            19_900.0,
            20.0,
            true,
            2_600.0,
        );
        assert!(
            peak_into_k < 450.0,
            "LeapLeg::into 800 m tail must stay below 450 K warning: {peak_into_k:.1} K"
        );
        assert!(
            peak_long_tail_k > 490.0,
            "2.6 km engine tail must expose overheat risk in pre-flight check: {peak_long_tail_k:.1} K"
        );
        let legs = point_flight_heat_legs(
            &params,
            19_900.0,
            20.0,
            Some(666.2),
            true,
            2_600.0,
            Some("19.9km hop".into()),
        );
        let ship = TripHeatShip { internal_k: 11.4, thermal, ..TripHeatShip::default() };
        let th = trip_heat(&ship, &legs).unwrap();
        assert!(th.peak_k > 490.0, "trip_heat must match tail peak: {th:?}");
    }

    #[test]
    fn empirical_heating_to_overheat_is_58_seconds() {
        let m = ThermalModel::default();
        // Starting from 10 K internal in 666.4 K sunlight (T_eq = 686.4 K), tau = 45.0 s:
        // 45 * ln((686.4 - 10) / (686.4 - 500)) = 58.00 s.
        let leash = heat_leash(10.0, 666.4, 500.0, 78.0, 0.0, &m);
        assert!(leash.currently_sunlit);
        assert!((leash.seconds_to_overheat - 58.0).abs() < 0.2);
        // To 450 K safety margin: 45 * ln((686.4 - 10) / (686.4 - 450)) = 47.3 s.
        assert!((leash.seconds_to_margin - 47.3).abs() < 0.3);
        // At 78 m/s thrust, safe round-trip radius from shade is ~1.84 km.
        assert!((leash.max_round_trip_radius_m - 1845.0).abs() < 40.0);
        assert!(leash.can_reach_shade_safely);
        assert!(!leash.return_now);
    }

    #[test]
    fn leap_speed_covers_46km_wreck_field_within_budget() {
        let m = ThermalModel::default();
        let leash = heat_leash(10.0, 2.7, 500.0, 1302.0, 0.0, &m);
        assert!(!leash.currently_sunlit);
        // One-way sunlit distance at 1,302 m/s before 450 K margin is ~61.6 km (> 46 km wreck field).
        assert!(leash.max_one_way_m > 55_000.0);
        assert!(leash.max_round_trip_radius_m > 28_000.0);
        // After a 30 s Leap in 666.4 K sunlight from 10 K, internal temp reaches ~339 K.
        let t_arrival = predict_temp_after(10.0, 686.4, 30.0, m.tau_heat_s);
        assert!((t_arrival - 339.0).abs() < 3.0);
    }

    #[test]
    fn return_now_triggers_when_shade_distance_exceeds_margin_time() {
        let m = ThermalModel::default();
        // At 350 K internal, seconds to 450 K margin is 45 * ln(336.4 / 236.4) = 15.88 s.
        // At 78 m/s, 1,500 m to shade requires 19.23 s -> must return now.
        let leash = heat_leash(350.0, 666.4, 500.0, 78.0, 1500.0, &m);
        assert!(leash.return_now);
        assert!(!leash.can_reach_shade_safely);
        assert_eq!(leash.remaining_excursion_m, 0.0);

        // At 800 m to shade (10.26 s < 15.88 s), still safe with ~219 m extra excursion.
        let safe = heat_leash(350.0, 666.4, 500.0, 78.0, 800.0, &m);
        assert!(!safe.return_now);
        assert!(safe.can_reach_shade_safely);
        assert!(safe.remaining_excursion_m > 180.0 && safe.remaining_excursion_m < 260.0);
    }

    #[test]
    fn fit_tau_recovers_45s_from_heating_curve() {
        // Observed sunlit heating curve.
        let samples = [
            (0.0, 19.9, 666.4),
            (3.0, 63.1, 666.4),
            (6.0, 103.4, 666.4),
            (9.0, 141.1, 666.4),
            (12.0, 176.4, 666.4),
            (15.0, 209.4, 666.4),
            (18.0, 240.3, 666.4),
        ];
        let tau = fit_tau_from_samples(&samples, 20.0).expect("tau fit");
        assert!((tau - 45.0).abs() < 0.6, "expected ~45.0 s, got {tau:.2}");
    }

    #[test]
    fn cooling_in_shade_converges_toward_idle_equilibrium() {
        let m = ThermalModel::default();
        // Cooling from 102.2 K to 45.5 K in 2.7 K shade (T_eq = 9.7 K) takes ~42.5 s.
        let dt = seconds_to_temp(102.2, 2.7 + m.idle_offset_k, 45.5, m.tau_cool_s);
        assert!((dt - 42.5).abs() < 2.0, "got {dt:.2}");
        let t_after = predict_temp_after(102.2, 2.7 + m.idle_offset_k, dt, m.tau_cool_s);
        assert!((t_after - 45.5).abs() < 0.01);
    }

    #[test]
    fn dogma_thermal_quench_and_star_temperature() {
        // Exact dogma attributes yielding tau = 45 s and +20 K offset on an 8,000 t (8e6 kg) hull:
        // tonnes = 8000, tonnes^(2/3) = 400. With HeatConductance = 1.0, conductance = 400.
        // Capacity = 45 * 400 = 18,000 => HeatCapacity = 2.25. ContinuousHeat = 20 * 400 = 8,000.
        let flight = DogmaThermalParams {
            mass_kg: 8_000_000.0,
            heat_capacity: 2.25,
            heat_conductance: 1.0,
            continuous_heat: 8_000.0,
            quench_heat_rejection: 0.0,
        };
        assert!((flight.tau_s().unwrap() - 45.0).abs() < 1e-9);
        assert!((flight.equilibrium_offset_k() - 20.0).abs() < 1e-9);

        // QuenchHeatRejection adds 67.2 * quench to conductance, lowering both tau and offset.
        let quenched = DogmaThermalParams {
            quench_heat_rejection: 5.0,
            ..flight
        };
        assert!((quenched.conductance() - (400.0 + 336.0)).abs() < 1e-9);
        assert!(quenched.tau_s().unwrap() < 25.0);
        assert!(quenched.equilibrium_offset_k() < 11.5);

        // Single star at its frostline gives 150 K; at 1/16 frostline gives 600 K; empty gives 2.7 K.
        assert!((star_external_temp_k(&[(1e11, 1e11, 5778.0)]) - 150.0).abs() < 1e-6);
        assert!((star_external_temp_k(&[(1.6e11, 1.0e10, 5778.0)]) - 600.0).abs() < 1e-6);
        assert!((star_external_temp_k(&[]) - 2.7).abs() < 1e-9);
    }

    #[test]
    fn shell_heat_exposure_matches_sunlit_leg_and_drain_tail() {
        let m = ThermalModel {
            sunlit_external_k: 672.8,
            ..ThermalModel::default()
        };
        // A live leg of 273 km that began at 241 K, without salves: about 165 s in the sun (129 s of flight,
        // 20 s with the aim blocked, 16 s of turning and coasting), and shade at its end. The ship is over 500 K
        // after 38 s and the grace full 90 s later. From then on it takes injuries: 37 s in the sun at 675 K,
        // 14 s until it is below 500 K, and 45 s until the grace is gone. There were 15, with some more turning.
        let no_salve = predict_shell_heat_exposure(&m, 241.0, 0.0, false, 500.0, 165.0, 0, 30.0, true);
        assert!(no_salve.triggers_injury);
        assert_eq!(no_salve.predicted_shell_injuries, 13, "{no_salve:?}");
        assert!(no_salve.post_shade_drain_s > 55.0);
        assert_eq!(no_salve.salves_needed_zero_injury, 3);

        // Same 165 s leg with 3 Thermal Salves (90 s immunity) stays well below grace 1.0 -> 0 injuries!
        let salved = predict_shell_heat_exposure(&m, 241.0, 0.0, false, 500.0, 165.0, 3, 30.0, true);
        assert!(!salved.triggers_injury);
        assert_eq!(salved.predicted_shell_injuries, 0);
        assert!(salved.peak_grace <= SAFE_PEAK_GRACE + 0.02);

        // Twin-Booster 273 km dash (~55 s total sunlit): crosses 500 K briefly (~17 s),
        // peak_grace ~0.23, ZERO salves needed and ZERO shell injuries.
        let twin = predict_shell_heat_exposure(&m, 241.0, 0.0, false, 500.0, 55.0, 0, 30.0, true);
        assert!(!twin.triggers_injury);
        assert_eq!(twin.predicted_shell_injuries, 0);
        assert_eq!(twin.salves_needed_zero_injury, 0);
        assert!(twin.peak_grace < 0.35);
    }

    #[test]
    fn a_hotter_ship_takes_injuries_faster() {
        for (internal_k, ten_take_s) in [(550.0, 79.0), (650.0, 55.0), (750.0, 42.0)] {
            let m = ThermalModel { sunlit_external_k: internal_k - 20.0, ..ThermalModel::default() };
            let after = |time_s: f64| {
                let stay = predict_shell_heat_exposure(&m, internal_k, 1.0, true, 500.0, time_s, 0, 30.0, false);
                stay.predicted_shell_injuries
            };
            assert_eq!([after(ten_take_s - 2.0), after(ten_take_s)], [9, 10], "{internal_k} K");
        }
    }

    #[test]
    fn a_leg_counts_only_the_time_in_which_the_ship_is_hot() {
        // This light warms the ship to 320 K. From 600 K it cools to 500 K in tau * ln(280 / 180) seconds.
        let m = ThermalModel { sunlit_external_k: 300.0, ..ThermalModel::default() };
        let leg = |internal_k, grace| {
            predict_shell_heat_exposure(&m, internal_k, grace, false, 500.0, 120.0, 0, 30.0, true)
        };
        let hot_s = m.tau_heat_s * (280.0_f64 / 180.0).ln();
        let (cold, hot, full) = (leg(400.0, 0.0), leg(600.0, 0.0), leg(600.0, 1.0));
        assert_eq!((cold.seconds_above_overheat, cold.peak_grace, cold.salves_needed_zero_injury), (0.0, 0.0, 0));
        assert!((hot.seconds_above_overheat - hot_s).abs() < 0.01, "{hot:?}");
        assert!((hot.peak_grace - hot_s / HEAT_GRACE_FILL_S).abs() < 0.001 && !hot.triggers_injury, "{hot:?}");
        // A full grace takes injuries while the ship is hot and for 45 s more, all of which ends before the shade.
        assert!((full.triggered_seconds - hot_s - HEAT_GRACE_DRAIN_S).abs() < 0.01, "{full:?}");
        assert_eq!(full.post_shade_drain_s, 0.0);
        // A triggered ship has no grace to spend on the hot time.
        let triggered = predict_shell_heat_exposure(&m, 600.0, 0.2, true, 500.0, 120.0, 0, 30.0, true);
        assert_eq!((hot.salves_needed_zero_injury, triggered.salves_needed_zero_injury), (0, 1));
        // Half a grace is gone before the sun has made a cool ship hot.
        let sunny = ThermalModel { sunlit_external_k: 672.8, ..ThermalModel::default() };
        let from_cool = |grace| predict_shell_heat_exposure(&sunny, 241.0, grace, false, 500.0, 120.0, 0, 30.0, true);
        assert_eq!(from_cool(0.5), from_cool(0.0));
    }

    #[test]
    fn thermal_damage_heat_matches_observed_hits() {
        // Observed thermal hit: 4.0 thermal + 2.0 kinetic = 2/3 thermal damage.
        // Before Emergency Assembler refit (mass = 2,632,886 kg, specific_heat = 2.5):
        // 30 HP base hit -> 20 HP thermal -> +45.58 K (1.519 K/total HP; live median 1.500 K/HP).
        let pre_refit_k_per_hp = thermal_damage_delta_k(2.0 / 3.0, 2_632_886.0, 2.5, 1.0);
        assert!((pre_refit_k_per_hp - 1.5192).abs() < 0.01);

        // After Emergency Assembler + 2x Twin Boosters (mass = 2,958,361 kg, specific_heat = 2.5):
        // 30 HP base hit -> 20 HP thermal -> +40.56 K (1.352 K/total HP; live median 1.345 K/HP).
        let post_refit_k_per_hp = thermal_damage_delta_k(2.0 / 3.0, 2_958_361.0, 2.5, 1.0);
        assert!((post_refit_k_per_hp - 1.3521).abs() < 0.01);

        // 42 HP Caird Smash -> 28 HP thermal -> +56.79 K (measured live: +55.79 K).
        let smash_k = thermal_damage_delta_k(42.0 * (2.0 / 3.0), 2_958_361.0, 2.5, 1.0);
        assert!((smash_k - 56.79).abs() < 0.2);
    }

    #[test]
    fn heat_loss_forecast_predicts_cast_window_and_shell_loss_from_first_reading() {
        let cal = SafetyCalibration::default();
        // Arriving unshielded at 153 K inside, 1,246 K outside with 20 s post-landing settle:
        // ~39.4 s until 795 K cast start limit (> 20 s settle -> cast_possible = true).
        let unshielded = forecast_heat_loss(
            153.0, 1_246.0, 500.0, 0.0, false, 0.0, 0.0, 100.0, 45.0, 7.0, 0.0, 20.0, true, &cal,
        )
        .unwrap();
        assert!(unshielded.cast_possible, "{unshielded:?}");
        assert!(
            (37.0..=42.0).contains(&unshielded.left_s),
            "expected ~39.4 s cast start window, got {unshielded:?}"
        );
        assert!(unshielded.death_s > unshielded.left_s && unshielded.death_s < 800.0);

        // Shielded at 603.2 K inside, 1,246.6 K outside (11.1 s shield drop, settle already over):
        // only ~4.6 s left to start lowering the shield.
        let shielded = forecast_heat_loss(
            603.2, 1_246.6, 500.0, 0.185, false, 0.0, 0.0, 100.0, 45.0, 7.0, 11.1, 0.0, true, &cal,
        )
        .unwrap();
        assert!(shielded.cast_possible, "{shielded:?}");
        assert!(
            (3.0..=6.5).contains(&shielded.left_s),
            "expected ~4.6 s cast start window behind shield, got {shielded:?}"
        );

        // If 20 s post-landing settle finishes AFTER 795 K (e.g. 603.2 K inside -> 15.7 s to 795 K),
        // no cast can start in time: cast_possible = false, left_s = 0.0.
        let settle_locked = forecast_heat_loss(
            603.2, 1_246.6, 500.0, 0.185, false, 0.0, 0.0, 100.0, 45.0, 7.0, 0.0, 20.0, true, &cal,
        )
        .unwrap();
        assert!(!settle_locked.cast_possible && settle_locked.left_s == 0.0, "{settle_locked:?}");

        // Mild 666 K sun with no cast gear: left_s tracks grace expiry (~90 s + warm-up), death_s ~700 s.
        let starter = forecast_heat_loss(
            462.0, 666.0, 500.0, 0.0, false, 0.0, 0.0, 100.0, 45.0, 7.0, 0.0, 0.0, false, &cal,
        )
        .unwrap();
        assert!(starter.left_s > 90.0 && starter.left_s < 115.0, "{starter:?}");
        assert!(starter.death_s > 500.0 && starter.death_s < 900.0, "{starter:?}");

        // Cold space returns None.
        assert!(
            forecast_heat_loss(150.0, 15.0, 500.0, 0.0, false, 0.0, 0.0, 100.0, 45.0, 7.0, 0.0, 0.0, true, &cal)
                .is_none()
        );

        // Cooling safely in 3 K shade while still above 500 K: returns None when shell survives
        // cooling below 500 K (both triggered and untriggered), and returns Some if shell is nearly
        // at cap and would fail before cooling below 500 K.
        assert!(
            forecast_heat_loss(550.0, 3.0, 500.0, 0.5, false, 0.0, 0.0, 100.0, 45.0, 7.0, 0.0, 0.0, true, &cal)
                .is_none(),
            "untriggered ship cooling in shade must not report heat loss"
        );
        assert!(
            forecast_heat_loss(550.0, 3.0, 500.0, 1.0, true, 0.0, 0.0, 100.0, 45.0, 7.0, 0.0, 0.0, true, &cal)
                .is_none(),
            "healthy triggered ship cooling below 500 K in ~4.4 s must not report heat loss"
        );
        let dying_in_shade = forecast_heat_loss(
            550.0, 3.0, 500.0, 1.0, true, 0.0, 99.8, 100.0, 45.0, 7.0, 0.0, 0.0, true, &cal,
        )
        .expect("nearly dead triggered ship failing before cooling below 500 K must report loss");
        assert!(dying_in_shade.death_s < 5.0, "{dying_in_shade:?}");
    }

    #[test]
    fn ship_thermal_profile_computes_tau_and_engine_offsets_from_stats() {
        let stats = serde_json::json!({
            "sections": [{
                "name": "Ship",
                "stats": [
                    {"label": "Mass", "value": 8_000_000.0},
                    {"label": "Specific Heat", "value": 2.5},
                    {"label": "Heat conductance", "value": 250.0},
                    {"label": "Fuel Thermal Inefficiency", "value": 25.0, "unit": "%"}
                ]
            }]
        });
        let prof = ShipThermalProfile::from_ship_stats_json(&stats).expect("parsed thermal profile");
        // tau = 2.5 * 8000 / 250 = 80.0 s.
        assert!((prof.tau_s() - 80.0).abs() < 1e-6);
        // engine_offset(12/min) = 2500 * (12/60) * 25 / 250 = 50.0 K.
        assert!((prof.engine_offset_k(12.0).unwrap() - 50.0).abs() < 1e-6);
        // engine_offset(30/min) = 2500 * (30/60) * 25 / 250 = 125.0 K.
        assert!((prof.engine_offset_k(30.0).unwrap() - 125.0).abs() < 1e-6);

        let burns = ShipFuelBurns {
            idle_per_min: Some(1.2),
            cruise_per_min: Some(12.0),
            leap_per_min: Some(30.0),
            cast_per_min: Some(30.0),
            warp_burn_per_s: Some(1.0),
        };
        let model = ThermalModel::for_ship(Some(&prof), &burns, 650.0);
        assert!((model.tau_heat_s - 80.0).abs() < 1e-6);
        assert!((model.tau_cool_s - 80.0).abs() < 1e-6);
        assert!((model.idle_offset_k - 5.0).abs() < 1e-6);
        assert!((model.flight_offset_k - 50.0).abs() < 1e-6);
        assert!((model.leap_offset_k - 125.0).abs() < 1e-6);
        assert!((model.cast_offset_k - 125.0).abs() < 1e-6);
    }

    #[test]
    fn high_temperature_grace_and_injury_rate_match_1253k_survival_window() {
        let cal = SafetyCalibration::default();
        // At 1,253 K with grace 0, no salve, full 100 shell points: grace fills in ~14 s and
        // injuries run at ~1.26 s/pt -> ~140 s to live instead of ~440 s.
        let hot = forecast_heat_loss(
            1_253.0, 1_246.0, 500.0, 0.0, false, 0.0, 0.0, 100.0, 45.0, 7.0, 0.0, 0.0, false, &cal,
        )
        .expect("1,253 K must forecast fatal heat loss");
        assert!(
            (130.0..=155.0).contains(&hot.death_s),
            "expected ~140 s to live at 1,253 K, got {hot:?}"
        );
        assert!(
            (12.0..=17.0).contains(&hot.left_s),
            "expected ~14 s grace fill at 1,253 K, got {hot:?}"
        );
        // Monotonic increase across temperature bands while staying flat near 500-660 K.
        let r_600 = grace_fill_rate_per_s(600.0, 500.0, HEAT_GRACE_FILL_S);
        let r_785 = grace_fill_rate_per_s(785.0, 500.0, HEAT_GRACE_FILL_S);
        let r_870 = grace_fill_rate_per_s(870.0, 500.0, HEAT_GRACE_FILL_S);
        let r_1253 = grace_fill_rate_per_s(1_253.0, 500.0, HEAT_GRACE_FILL_S);
        assert!(r_600 < r_785 && r_785 < r_870 && r_870 < r_1253);
        assert!((r_1253 - 0.070).abs() < 0.006, "r_1253={r_1253}");
    }

    #[test]
    fn trip_heat_refuses_star_landings_and_hot_no_cast_landings_and_allows_safe_trips() {
        // 1. Star-adjacent landing (~1,250 K external, starting 150 K internal): cast charge
        //    pushes internal temperature past 800 K ceiling -> refused purely by trip_heat.
        let ship_cast = TripHeatShip {
            internal_k: 150.0,
            has_cast_gear: true,
            ..TripHeatShip::default()
        };
        let star_1250 = trip_heat(
            &ship_cast,
            &[TripHeatLeg {
                external_k: Some(1_250.0),
                seconds: 20.0,
                offset: HeatOffsetMode::Idle,
                starts_cast: false,
                is_landing: true,
                label: Some("near-star landing 1".into()),
            }],
        )
        .unwrap();
        assert!(star_1250.refused.is_some(), "1,250 K landing must be refused: {star_1250:?}");
        assert!(!star_1250.landings[0].can_start_cast);
        assert!(!star_1250.survives_failed_escape_cast);

        // 2. Hotter star-adjacent landing (~1,440 K external): refused.
        let star_1440 = trip_heat(
            &ship_cast,
            &[TripHeatLeg {
                external_k: Some(1_440.0),
                seconds: 20.0,
                offset: HeatOffsetMode::Idle,
                starts_cast: false,
                is_landing: true,
                label: Some("near-star landing 2".into()),
            }],
        )
        .unwrap();
        assert!(star_1440.refused.is_some(), "1,440 K landing must be refused: {star_1440:?}");

        // 3. Moderate-hot star landing that starts charging and peaks ~990 K: refused.
        let star_1100_warm = trip_heat(
            &TripHeatShip {
                internal_k: 350.0,
                has_cast_gear: true,
                ..TripHeatShip::default()
            },
            &[TripHeatLeg {
                external_k: Some(1_100.0),
                seconds: 20.0,
                offset: HeatOffsetMode::Idle,
                starts_cast: true,
                is_landing: true,
                label: Some("near-star landing 3".into()),
            }],
        )
        .unwrap();
        assert!(
            star_1100_warm.refused.is_some(),
            "warm near-star landing peaking past 800 K must be refused: {star_1100_warm:?}"
        );

        // 4. 680 K sunlit stay without cast gear (and 0 salves) long enough to injure Shell -> refused.
        let no_cast_hot = trip_heat(
            &TripHeatShip {
                internal_k: 120.0,
                has_cast_gear: false,
                salves: 0,
                ..TripHeatShip::default()
            },
            &[TripHeatLeg {
                external_k: Some(680.0),
                seconds: 160.0,
                offset: HeatOffsetMode::Sublight,
                starts_cast: false,
                is_landing: false,
                label: Some("sunlit sublight".into()),
            }],
        )
        .unwrap();
        assert!(
            no_cast_hot.refused.is_some() && no_cast_hot.triggers_injury,
            "160 s sunlit flight at 680 K without salves must be refused: {no_cast_hot:?}"
        );

        // 5. Normal 666 K landing with cast gear from cool internal (20 K): ready + charge stay
        //    well below 800 K and zero shell injury -> allowed.
        let normal_666 = trip_heat(
            &TripHeatShip {
                internal_k: 20.0,
                has_cast_gear: true,
                ..TripHeatShip::default()
            },
            &[TripHeatLeg {
                external_k: Some(666.0),
                seconds: 20.0,
                offset: HeatOffsetMode::Idle,
                starts_cast: false,
                is_landing: true,
                label: Some("normal sunlit landing".into()),
            }],
        )
        .unwrap();
        assert!(normal_666.refused.is_none(), "normal 666 K landing must pass: {normal_666:?}");
        assert!(normal_666.landings[0].can_start_cast);
        assert!(normal_666.survives_failed_escape_cast);

        // 6. Unknown external_k fails closed with Err.
        let err = trip_heat(
            &ship_cast,
            &[TripHeatLeg {
                external_k: None,
                seconds: 30.0,
                offset: HeatOffsetMode::Sublight,
                starts_cast: false,
                is_landing: false,
                label: Some("unknown".into()),
            }],
        )
        .expect_err("missing external_k must return Err");
        assert!(err.contains("unknown external_k"), "{err}");

        // 7. Already overheating/triggered ship casting or flying into 2.7 K shade or 300 K gate
        //    must NOT be refused on sunk pre-existing drain-tail injury (would trap ship in sun).
        let triggered_ship = TripHeatShip {
            internal_k: 540.0,
            heat_grace: 1.0,
            heat_triggered: true,
            salves: 0,
            has_cast_gear: true,
            ..TripHeatShip::default()
        };
        for (ext_k, lbl) in [(SHADOW_TEMP_K, "2.7 K shade"), (300.0, "300 K gate")] {
            let cool_escape = trip_heat(
                &triggered_ship,
                &[TripHeatLeg {
                    external_k: Some(ext_k),
                    seconds: 20.0,
                    offset: HeatOffsetMode::Idle,
                    starts_cast: false,
                    is_landing: true,
                    label: Some(lbl.into()),
                }],
            )
            .unwrap();
            assert!(
                cool_escape.refused.is_none(),
                "triggered ship casting to {lbl} must be allowed: {cool_escape:?}"
            );
        }

        // 8. High-grace untriggered ship (580 K, grace 0.96, 0 salves) casting to 2.7 K shade
        //    crosses grace 1.0 while cooling from 580 -> 500 K, yet must still be allowed.
        let near_trigger = TripHeatShip {
            internal_k: 580.0,
            heat_grace: 0.96,
            heat_triggered: false,
            salves: 0,
            has_cast_gear: true,
            ..TripHeatShip::default()
        };
        let shade_rescue = trip_heat(
            &near_trigger,
            &[TripHeatLeg {
                external_k: Some(SHADOW_TEMP_K),
                seconds: 20.0,
                offset: HeatOffsetMode::Idle,
                starts_cast: false,
                is_landing: true,
                label: Some("shade rescue".into()),
            }],
        )
        .unwrap();
        assert!(
            shade_rescue.refused.is_none(),
            "580 K grace=0.96 ship casting to 2.7 K shade must be allowed: {shade_rescue:?}"
        );

        // 9. Same triggered ship casting into 1,250 K star trap is STILL refused (!can_start_cast).
        let star_trap = trip_heat(
            &triggered_ship,
            &[TripHeatLeg {
                external_k: Some(1_250.0),
                seconds: 20.0,
                offset: HeatOffsetMode::Idle,
                starts_cast: false,
                is_landing: true,
                label: Some("star trap".into()),
            }],
        )
        .unwrap();
        assert!(star_trap.refused.is_some(), "triggered ship into 1,250 K star must stay refused");

        // 10. Pre-landing charge peak in hot sunlight (640 K inside, 1,100 K outside -> ~813 K)
        //     must NOT leak into cast_charge_peak_k / can_start_cast at a cool 67 K landing.
        let hot_escape = trip_heat(
            &TripHeatShip {
                internal_k: 640.0,
                has_cast_gear: true,
                thermal: ThermalModel {
                    tau_heat_s: 45.0,
                    tau_cool_s: 45.0,
                    ..ThermalModel::default()
                },
                ..TripHeatShip::default()
            },
            &[
                TripHeatLeg {
                    external_k: Some(1_100.0),
                    seconds: 0.0,
                    offset: HeatOffsetMode::Idle,
                    starts_cast: true,
                    is_landing: false,
                    label: Some("hot departure".into()),
                },
                TripHeatLeg {
                    external_k: Some(67.0),
                    seconds: 20.0,
                    offset: HeatOffsetMode::Idle,
                    starts_cast: false,
                    is_landing: true,
                    label: Some("cool landing".into()),
                },
            ],
        )
        .unwrap();
        assert_eq!(hot_escape.landings.len(), 1);
        let landing = &hot_escape.landings[0];
        assert!(
            landing.ready_internal_k < 600.0,
            "landing ready_internal_k should cool below 600 K, got {}",
            landing.ready_internal_k
        );
        assert!(
            landing.cast_charge_peak_k < 600.0,
            "landing cast_charge_peak_k must measure post-landing charge only, got {}",
            landing.cast_charge_peak_k
        );
        assert!(
            landing.can_start_cast,
            "cool 67 K landing must allow starting next cast despite prior 813 K departure peak: {landing:?}"
        );
        assert!(
            hot_escape.peak_k > 800.0,
            "overall trip peak_k still records the hot departure peak: {}",
            hot_escape.peak_k
        );
    }
}
