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

/// Cast temperature ceiling for casting (K).
pub const CAST_HEAT_LIMIT_K: f64 = 800.0;

/// Safe internal temperature threshold below `CAST_HEAT_LIMIT_K` where a cast can still start
/// cleanly (5 K margin below the 800 K lockout ceiling).
pub const CAST_SAFE_START_K: f64 = CAST_HEAT_LIMIT_K - 5.0;

/// Default heating thermal time constant (s) calibrated on an unquenched starter hull.
pub const DEFAULT_TAU_HEAT_S: f64 = 45.0;

/// Default steady-state internal temperature rise above external during active flight/modules (K).
pub const DEFAULT_FLIGHT_HEAT_OFFSET_K: f64 = 20.0;

/// Default steady-state internal temperature rise above external at rest (K).
pub const DEFAULT_IDLE_HEAT_OFFSET_K: f64 = 7.0;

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

/// First-order Newton thermal parameters for a ship in a given solar environment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalModel {
    /// Heating time constant in seconds (empirically 45.0 s on a starter hull).
    pub tau_heat_s: f64,
    /// Cooling time constant in seconds (empirically 45.0 s on a starter hull).
    pub tau_cool_s: f64,
    /// Steady-state internal temperature offset above external during active flight/modules (K).
    pub flight_offset_k: f64,
    /// Steady-state internal temperature offset above external while idle in shade (K).
    pub idle_offset_k: f64,
    /// Reference sunlit external temperature used to project excursions while parked in shade (K).
    pub sunlit_external_k: f64,
    /// External temperature threshold above which the ship is treated as sunlit (K).
    pub sunlit_threshold_k: f64,
    /// Temperature buffer below `overheat_at` where return-to-shade should begin (K).
    pub safety_margin_k: f64,
}

impl Default for ThermalModel {
    fn default() -> Self {
        Self {
            tau_heat_s: DEFAULT_TAU_HEAT_S,
            tau_cool_s: 45.0,
            flight_offset_k: DEFAULT_FLIGHT_HEAT_OFFSET_K,
            idle_offset_k: DEFAULT_IDLE_HEAT_OFFSET_K,
            sunlit_external_k: 666.4,
            sunlit_threshold_k: DEFAULT_SUNLIT_THRESHOLD_K,
            safety_margin_k: DEFAULT_THERMAL_SAFETY_MARGIN_K,
        }
    }
}

/// Whether the temperature outside a ship is that of sunlight, however weak, and not that of shade.
pub fn is_sunlight(external_k: f64) -> bool {
    external_k > SHADOW_TEMP_K + 0.5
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
        salve_immune_s.max(0.0) + (1.0 - heat_grace.clamp(0.0, 1.0)) * HEAT_GRACE_FILL_S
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

    // Salves pause the effect at first. Then the grace fills, and once it is full, or if the ship was triggered
    // before, there are injuries.
    let free_grace_s = if heat.triggered { 0.0 } else { (SAFE_PEAK_GRACE - heat.grace).max(0.0) * HEAT_GRACE_FILL_S };
    let fills_s = if heat.triggered { 0.0 } else { (1.0 - heat.grace) * HEAT_GRACE_FILL_S };
    let unshielded_s = (hot_s - f64::from(salves_used) * salve_duration_s.max(0.0)).max(0.0);
    heat.grace = (heat.grace + unshielded_s / HEAT_GRACE_FILL_S).min(1.0);
    let peak_grace = heat.grace;
    let injured_s = unshielded_s - fills_s;
    if unshielded_s > 0.0 && injured_s >= 0.0 {
        let internal_k_at = |at_s: f64| {
            if at_s <= dur {
                return predict_temp_after(initial_internal_k, sunlit_eq, at_s, thermal.tau_heat_s);
            }
            predict_temp_after(peak_internal_k, shade_eq, at_s - dur, thermal.tau_cool_s)
        };
        let parts = injured_s.ceil().clamp(1.0, 600.0);
        let part_s = injured_s / parts;
        for part in 0..parts as usize {
            let internal_k = internal_k_at(hot_in_sun.end + hot_in_shade_s - part_s * (part as f64 + 0.5));
            heat.injuries += part_s * cal.injury_rate_pts_per_s(internal_k, overheat_at_k);
        }
        heat.triggered = true;
        heat.triggered_s += injured_s;
    }
    heat.cool(dur - hot_in_sun.end, cool_rate);
    let mut post_shade_drain_s = 0.0;
    if arrives_in_shade {
        post_shade_drain_s = hot_in_shade_s + heat.grace * HEAT_GRACE_DRAIN_S;
        heat.cool(f64::INFINITY, cool_rate);
    }

    let excess_hot_s = (hot_s - free_grace_s).max(0.0);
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
