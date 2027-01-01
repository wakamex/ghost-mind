//! Bingo fuel gating, production headroom accounting, and pre-emptive Emergency Printer fuel
//! synthesis (`r300` Field Fuel -> D-Fuel and `r73` Oxidiser from Electrolysis carriers).
//!
//! All personal home coordinates, system IDs, and return-home mission paths stay in local
//! `overlay.toml` under `[fuel]` so the public crate remains completely generic.

use crate::mission::{Mission, parse_kept_mission_file};
use crate::run_options::casts_to_gate;
use crate::step::{FlightTo, Step};
use anyhow::{Context, Result};
use ghost_world::Atlas;
use ghost_world::shapes::{Vec3, norm, parse_id_string, sub};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

/// Emergency Printer recipe ID for Field Fuel (outputs D-Fuel).
pub const RECIPE_FIELD_FUEL_ID: u64 = 300;
/// Emergency Printer recipe ID for Oxidiser (from any Electrolysis carrier).
pub const RECIPE_OXIDISER_ID: u64 = 73;
/// Module type ID for Emergency Generator (must stay offline when burning C-Fuel with C-Reactor).
pub const TYPE_ID_EMERGENCY_GENERATOR: u64 = 95_318;
/// Module type ID for D-Reactor (burns D-Fuel).
pub const TYPE_ID_D_REACTOR: u64 = 98_996;
/// Module type ID for C-Reactor (burns C-Fuel only).
pub const TYPE_ID_C_REACTOR: u64 = 98_997;
/// Minimum runtime headroom (s) required in a reactor's own bays before switching to it or
/// staying on it when the other reactor has fuel.
pub const MIN_REACTOR_SWITCH_RUN_S: f64 = 180.0;
/// Conservative full-load fuel burn rate (kg/s) used to convert `MIN_REACTOR_SWITCH_RUN_S` to kg
/// (180 s * 1.0 kg/s = 180 kg, giving > 3 min of headroom even with 4 Railguns online).
pub const REACTOR_SWITCH_BURN_KG_PER_S: f64 = 1.0;
/// Minimum fuel (kg) required in a reactor's own bays before switching to it or staying on it.
pub const MIN_REACTOR_SWITCH_FUEL_KG: f64 = MIN_REACTOR_SWITCH_RUN_S * REACTOR_SWITCH_BURN_KG_PER_S;

/// Combustible carrier mass (kg) consumed per `r300` Field Fuel run (single material per input).
pub const FIELD_FUEL_COMBUSTIBLE_KG_PER_RUN: f64 = 100.0;
/// Oxidiser units consumed per `r300` Field Fuel run.
pub const FIELD_FUEL_OXIDISER_PER_RUN: f64 = 9.0;
/// D-Fuel mass (kg) produced per `r300` Field Fuel run.
pub const FIELD_FUEL_OUTPUT_KG_PER_RUN: f64 = 188.58;
/// Maximum runs per `r300` job enforced by the game (`max_runs = 5`).
pub const FIELD_FUEL_MAX_RUNS_PER_JOB: u32 = 5;

/// Electrolysis carrier mass (kg) consumed per `r73` Oxidiser run (single material per input).
pub const OXIDISER_ELECTROLYSIS_KG_PER_RUN: f64 = 1_125.0;
/// Oxidiser units produced per `r73` Oxidiser run.
pub const OXIDISER_OUTPUT_UNITS_PER_RUN: f64 = 100.0;
/// Background cap on runs per `r73` job so pre-emptive prints stay bounded.
pub const OXIDISER_MAX_RUNS_PER_JOB: u32 = 5;

/// Tank fill fraction at or above which the fuel bays count as full (matches `exec::dock::fuel_bays_full`).
pub const TANK_FULL_FRAC: f64 = 0.98;

/// Smallest fuel stack (kg) worth passing to `refuel`. The game loads whole kilograms from the stack
/// it is given, so each load can leave a remainder that never goes in on its own.
pub const MIN_LOADABLE_FUEL_STACK_KG: f64 = 1.0;

/// Default per-cast D-Fuel fallback estimate (kg) when no live cast quote is available.
pub const DEFAULT_PER_CAST_FUEL_KG: f64 = 170.0;
/// Default one-escape-cast reserve (kg) held above the trip-home estimate.
pub const DEFAULT_ESCAPE_CAST_RESERVE_KG: f64 = 200.0;
/// Fuel aboard (kg), with what can be made of the hold, below which `reserve_low` is told by default.
pub const DEFAULT_RESERVE_KG: f64 = 2_000.0;
/// Default return casts to reach home when already in `home_system_id` (1 cast to hideout).
pub const DEFAULT_HOME_RETURN_CASTS_IN_HOME: u32 = 1;
/// Default return casts to reach home from an away solar system when not otherwise known.
pub const DEFAULT_HOME_RETURN_CASTS_AWAY: u32 = 4;
/// Multiplier on trip-home estimate below which pre-emptive D-Fuel/Oxidiser printing starts.
pub const PREEMPTIVE_PRINT_TRIGGER_FACTOR: f64 = 1.5;
/// Distance (m) within `home_point` in `home_system_id` considered already at home (0 return casts).
pub const HOME_ARRIVAL_RADIUS_M: f64 = 50_000.0;
/// Cadence for periodic `decision/fuel_headroom` telemetry records in the daemon.
pub const FUEL_HEADROOM_LOG_INTERVAL: Duration = Duration::from_secs(180);

/// Qualifying Combustible input materials for `r300` Field Fuel (`type_id`, `type_name`).
const COMBUSTIBLE_TYPES: &[(u64, &str)] = &[(96697, "Organics"), (96709, "Light Volatiles")];

/// Materials every stack of which qualifies as `r73` Oxidiser input (`type_id`, `type_name`).
/// Salts are left out: the game accepts some stacks and refuses others depending on the ore they
/// were refined from, which `list_cargo` does not show.
pub const ELECTROLYSIS_TYPES: &[(u64, &str)] = &[
    (96701, "Carbon Dioxide"),
    (96717, "Water"),
    (97997, "Magnetite"),
];

/// Local pilot fuel-safety policy configured in `[fuel]` of `overlay.toml`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FuelPolicy {
    /// Home solar system ID (for distinguishing local vs away return-cast counts).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub home_system_id: Option<u64>,
    /// Optional home solar system name (helps `go_home` / `list_known_systems` route lookup).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub home_system_name: Option<String>,
    /// Optional home coordinate (for example hideout shade point) in `home_system_id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub home_point: Option<Vec3>,
    /// When `true`, `home_point` is treated as a hidden base: every normal fitted cast to or from
    /// it goes via a fresh equidistant empty stop (never straight on short fuel or with `along`),
    /// checking both ships and unidentified signatures at the stop and during charge. Escapes never wait.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hidden_base: bool,
    /// Optional home action queued automatically when bingo fuel refuses an outbound cast:
    /// either `"route"` (built-in route-aware `go_home` from any solar system to `home_system_id`
    /// and `home_point`) or a local mission file path (`.json` / `.gmind`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub home_mission: Option<String>,
    /// Optional local mission file path (`.json` / `.gmind`) queued automatically when Electrolysis
    /// material (Water, Carbon Dioxide, or Magnetite) runs low while ready + producible fuel is
    /// below reserve or a departing mission's trip requirement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub electrolysis_mission: Option<String>,
    /// Optional local mission file path (`.json` / `.gmind`) queued automatically when Combustible
    /// material (Organics or Light Volatiles) runs low while ready + producible fuel is below
    /// reserve or a departing mission's trip requirement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub combustible_mission: Option<String>,
    /// Estimated casts needed to return home from an away solar system from where no way is known (default 4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub return_casts_from_away: Option<u32>,
    /// Estimated casts needed to return home within `home_system_id` (default 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub return_casts_in_home: Option<u32>,
    /// One emergency escape-cast fuel reserve (kg, default 200 kg).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub escape_reserve_kg: Option<f64>,
    /// So much fuel (kg, default 2,000 kg) the ship should have in its tank and its hold, with what can be made of the
    /// hold. `reserve_low` tells once when it has less.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reserve_kg: Option<f64>,
    /// Ready fuel (kg, tanks and hold together) that the daemon prints toward while the Emergency Printer is free and
    /// inputs are aboard, also beside flights. Without it only pre-emptive printing below 1.5x the trip home runs.
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "non_negative_option_f64")]
    pub keep_ready_kg: Option<f64>,
    /// Fallback per-cast fuel estimate (kg, default 170 kg) used when a live quote is absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_cast_fuel_kg: Option<f64>,
    /// Enable background pre-emptive `r300` D-Fuel / `r73` Oxidiser printing on Emergency Printer
    /// when ready fuel falls below 1.5x trip-home estimate (default `true`, or `false` when
    /// `preferred_fuel_type` is `"C-Fuel"` unless explicitly set to `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_print_fuel: Option<bool>,
    /// Preferred fuel family for automatic refueling and headroom accounting (for example
    /// `"C-Fuel"` or `"D-Fuel"`). When set to `"C-Fuel"`, auto-refuel loads C-Fuel (98666),
    /// D-Fuel / r300 is excluded from burnable headroom, and D-Fuel auto-printing defaults off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_fuel_type: Option<String>,
    /// Optional maximum fuel bay fill cap (kg) for automatic refuels and at-home top-ups (for
    /// example `5500.0` on an 18,750 kg C-Fuel bay to limit hull-loss risk and prevent uncapped
    /// cargo dumps).
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "non_negative_option_f64")]
    pub max_bay_fill_kg: Option<f64>,
    /// Enforce bingo fuel refusal before committing outbound casts (defaults to `true` whenever
    /// `home_system_id`, `home_point`, or `home_mission` is configured; `false` otherwise unless
    /// explicitly set to `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bingo_enforce: Option<bool>,
}

/// Rejects negative or non-finite values when parsing an optional mass or threshold.
fn non_negative_option_f64<'de, D>(deserializer: D) -> std::result::Result<Option<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<f64>::deserialize(deserializer)?;
    if let Some(kg) = value
        && (!kg.is_finite() || kg < 0.0)
    {
        return Err(serde::de::Error::custom(format!("expected a finite non-negative number, got {kg}")));
    }
    Ok(value)
}

/// The fuel (kg) in the tanks that feed the engine, by the answer to `get_vitals`. For about a second after some casts
/// the game tells 0 of it, although the tanks that it lists are not empty, or lists none.
pub fn tank_fuel_kg(vitals: &Value) -> Option<f64> {
    let told_kg = vitals["fuel"].as_f64()?;
    let Some(tanks) = vitals["fuel_tanks"].as_array().filter(|_| told_kg <= 0.0) else { return Some(told_kg) };
    let online = tanks.iter().filter(|tank| tank["online"] != false);
    let held_kg = online.filter_map(|tank| tank["fuel"].as_f64()).sum();
    (!tanks.is_empty()).then_some(held_kg)
}

/// Total capacity (kg) of online fuel tanks, by `get_vitals`.
pub fn tank_fuel_capacity_kg(vitals: &Value) -> Option<f64> {
    if let Some(tanks) = vitals["fuel_tanks"].as_array() {
        let cap: f64 = tanks
            .iter()
            .filter(|tank| tank["online"] != false)
            .filter_map(|tank| tank["capacity"].as_f64().filter(|cap| cap.is_finite() && *cap > 0.0))
            .sum();
        if cap > 0.0 {
            return Some(cap);
        }
    }
    vitals["fuel_capacity"]
        .as_f64()
        .or_else(|| vitals["fuel_max"].as_f64())
        .filter(|cap| cap.is_finite() && *cap > 0.0)
}

/// Whether the online fuel tanks are short by at least one whole tank's capacity, by `get_vitals`.
pub fn missing_whole_tank(vitals: &Value) -> bool {
    let Some(held_kg) = tank_fuel_kg(vitals) else { return false };
    if let Some(tanks) = vitals["fuel_tanks"].as_array() {
        let online: Vec<f64> = tanks
            .iter()
            .filter(|tank| tank["online"] != false)
            .filter_map(|tank| tank["capacity"].as_f64().filter(|cap| cap.is_finite() && *cap > 0.0))
            .collect();
        let Some(one_tank_kg) = online.iter().copied().reduce(f64::min) else { return false };
        let cap_kg: f64 = online.iter().sum();
        return cap_kg - held_kg >= one_tank_kg;
    }
    let Some(cap_kg) = vitals["fuel_capacity"].as_f64().filter(|cap| cap.is_finite() && *cap > 0.0) else {
        return false;
    };
    let one_tank_kg = cap_kg.min(500.0);
    cap_kg - held_kg >= one_tank_kg
}

impl FuelPolicy {
    pub fn effective_per_cast_kg(&self) -> f64 {
        self.per_cast_fuel_kg
            .filter(|v| v.is_finite() && *v > 10.0)
            .unwrap_or(DEFAULT_PER_CAST_FUEL_KG)
    }

    pub fn effective_escape_reserve_kg(&self) -> f64 {
        self.escape_reserve_kg
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(DEFAULT_ESCAPE_CAST_RESERVE_KG)
    }

    pub fn effective_reserve_kg(&self) -> f64 {
        self.reserve_kg.unwrap_or(DEFAULT_RESERVE_KG)
    }

    pub fn effective_keep_ready_kg(&self) -> Option<f64> {
        self.keep_ready_kg.filter(|kg| kg.is_finite() && *kg > 0.0)
    }

    pub fn uses_c_fuel(&self) -> bool {
        self.preferred_fuel_type
            .as_deref()
            .is_some_and(|s| s.trim().to_ascii_lowercase().contains("c-fuel"))
    }

    pub fn effective_max_bay_fill_kg(&self) -> Option<f64> {
        self.max_bay_fill_kg.filter(|kg| kg.is_finite() && *kg > 0.0)
    }

    pub fn effective_auto_print(&self) -> bool {
        self.auto_print_fuel.unwrap_or(!self.uses_c_fuel())
    }

    /// True when `home_mission = "route"` is configured to run the built-in route-aware `go_home`.
    pub fn uses_route_home(&self) -> bool {
        self.home_mission
            .as_deref()
            .is_some_and(|s| s.trim().eq_ignore_ascii_case("route"))
    }

    fn load_policy_mission(path: Option<&str>, label: &str) -> Result<Option<Mission>> {
        let Some(path) = path else { return Ok(None) };
        let mission = parse_kept_mission_file(Path::new(path));
        mission.map(Some).with_context(|| format!("the {label} {path}"))
    }

    /// The mission of the file that the policy names for the way home. Fails when nothing may fly it, so whoever takes up
    /// the policy asks for it at once and not only when the fuel runs short.
    pub fn load_home_mission(&self) -> Result<Option<Mission>> {
        let path = self.home_mission.as_deref().filter(|_| !self.uses_route_home());
        Self::load_policy_mission(path, "home mission")
    }

    /// The mission of the file that the policy names for fetching Electrolysis material (Water / Carbon Dioxide / Magnetite).
    pub fn load_electrolysis_mission(&self) -> Result<Option<Mission>> {
        Self::load_policy_mission(self.electrolysis_mission.as_deref(), "electrolysis mission")
    }

    /// The mission of the file that the policy names for fetching Combustible material (Organics / Light Volatiles).
    pub fn load_combustible_mission(&self) -> Result<Option<Mission>> {
        Self::load_policy_mission(self.combustible_mission.as_deref(), "combustible mission")
    }

    /// Validates every local mission file referenced by this fuel policy.
    pub fn validate_missions(&self) -> Result<()> {
        self.load_home_mission()?;
        self.load_electrolysis_mission()?;
        self.load_combustible_mission()?;
        Ok(())
    }

    /// True when bingo-fuel enforcement is active (explicitly enabled, or any home setting is
    /// configured and `bingo_enforce` is not explicitly `false`).
    pub fn bingo_enforced(&self) -> bool {
        match self.bingo_enforce {
            Some(v) => v,
            None => {
                self.home_system_id.is_some()
                    || self.home_point.is_some()
                    || self.home_mission.is_some()
            }
        }
    }

    /// True when `pos` in `solar_system_id` is already within `HOME_ARRIVAL_RADIUS_M` of `home_point`.
    pub fn is_at_home_point(&self, solar_system_id: u64, pos: Option<Vec3>) -> bool {
        let Some(hp) = self.home_point else {
            return false;
        };
        if let Some(hsys) = self.home_system_id
            && solar_system_id != 0
            && solar_system_id != hsys
        {
            return false;
        }
        pos.is_some_and(|p| norm(sub(p, hp)) <= HOME_ARRIVAL_RADIUS_M)
    }

    /// Effective return cast legs within `home_system_id` (2 when `hidden_base` is set and
    /// `return_casts_in_home` is omitted, otherwise `DEFAULT_HOME_RETURN_CASTS_IN_HOME`).
    pub fn effective_return_casts_in_home(&self) -> u32 {
        self.return_casts_in_home.unwrap_or(if self.hidden_base {
            2
        } else {
            DEFAULT_HOME_RETURN_CASTS_IN_HOME
        })
    }

    /// The id of the system called `name`. The atlas may not have the home system yet, which the policy names.
    pub fn system_id_of(&self, name: &str, atlas: Option<&Atlas>) -> Option<u64> {
        let is_home = self.home_system_name.as_deref().is_some_and(|home| home.eq_ignore_ascii_case(name.trim()));
        self.home_system_id.filter(|_| is_home).or_else(|| atlas?.system_id_by_name(name))
    }

    /// The home system, by its id or else by its name.
    pub fn home_id(&self, atlas: Option<&Atlas>) -> Option<u64> {
        self.home_system_id.or_else(|| self.system_id_of(self.home_system_name.as_deref()?, atlas))
    }

    /// Whether `id`, which a cast is aimed at, is that of a system: the home system or one in the atlas.
    pub fn is_system(&self, id: u64, atlas: Option<&Atlas>) -> bool {
        self.home_id(atlas) == Some(id) || atlas.is_some_and(|atlas| atlas.system(id).is_some())
    }

    /// The casts that `go_home` takes within the home system, where it only flies when no place is named there.
    fn casts_to_home_point(&self, home: u64, pos: Option<Vec3>) -> u32 {
        let has_place = self.home_point.is_some() || self.return_casts_in_home.is_some();
        if !has_place || self.is_at_home_point(home, pos) { 0 } else { self.effective_return_casts_in_home() }
    }

    /// The casts home where the way is known: one to each Stargate of the route in the atlas, and those within the home
    /// system.
    fn known_casts_home(&self, atlas: Option<&Atlas>, solar_system_id: u64, pos: Option<Vec3>) -> Option<u32> {
        let home = self.home_id(atlas)?;
        if solar_system_id == home {
            let is_there = self.is_at_home_point(home, pos);
            return Some(if is_there { 0 } else { self.effective_return_casts_in_home() });
        }
        let jumps = atlas?.shortest_gate_route(solar_system_id, home)?.len() as u32;
        Some(jumps + self.casts_to_home_point(home, None))
    }

    fn casts_from_away(&self) -> u32 {
        self.return_casts_from_away.unwrap_or(DEFAULT_HOME_RETURN_CASTS_AWAY)
    }

    /// The casts needed to reach home from `(solar_system_id, pos)`: those of the known way, or else
    /// `return_casts_from_away` from another system.
    pub fn estimate_return_casts(&self, atlas: Option<&Atlas>, solar_system_id: u64, pos: Option<Vec3>) -> u32 {
        if let Some(casts) = self.known_casts_home(atlas, solar_system_id, pos) {
            return casts;
        }
        if self.home_id(atlas).is_some() {
            if solar_system_id != 0 {
                return self.casts_from_away();
            }
        } else if self.is_at_home_point(solar_system_id, pos) {
            return 0;
        }
        self.effective_return_casts_in_home().max(2)
    }

    /// Counts the casts of `steps` from the one at `next` on, and those home from where they end. The ship is at `pos` in
    /// the system `start` before that step, `None` when nobody knows in which system. The steps before `next` only tell
    /// whether the ship is at a Stargate. A laid cast takes no fuel and counts for nothing.
    pub fn trip_casts<'a>(
        &self,
        atlas: Option<&Atlas>,
        steps: &'a [Step],
        next: usize,
        start: Option<u64>,
        pos: Option<Vec3>,
    ) -> TripCasts<'a> {
        let home = self.home_id(atlas);
        // The system that a step takes the ship to, if it takes it to another: `Some(None)` when nobody knows which.
        let leaves_for = |step: &Step| match step {
            Step::Jump { gate_to, .. } => Some(gate_to.as_deref().and_then(|name| self.system_id_of(name, atlas))),
            Step::LaidCast { system: Some(name), .. } => Some(self.system_id_of(name, atlas)),
            Step::Cast { target_id: Some(id), .. } | Step::DuoCast { target_id: Some(id), .. }
                if self.is_system(*id, atlas) =>
            {
                Some(Some(*id))
            }
            // Where a static caster throws the ship is not in the step.
            Step::StaticCast { .. } => Some(None),
            _ => None,
        };
        let known = |system: Option<u64>, at| self.known_casts_home(atlas, system?, at);
        // Where the home system is not known, no system that the mission goes to counts as home.
        let leaves_unknown_home = home.is_none() && steps.iter().any(|step| leaves_for(step).is_some());
        let casts_home = |system: Option<u64>, at: Option<Vec3>| match system {
            Some(id) if !leaves_unknown_home || self.is_at_home_point(id, at) => {
                self.estimate_return_casts(atlas, id, at)
            }
            _ => self.casts_from_away(),
        };
        let mut trip = TripCasts::default();
        let (mut system, mut at, mut is_home) = (start, pos, false);
        // The shortest known way home from the start leaves the mission's own way in one of its systems. On its own way
        // only the casts to leave each system count.
        let (mut shortest, mut to_leave, mut was_home) = (known(start, pos), 0, false);
        let mut cut_off: Vec<&'a Step> = Vec::new();
        for (idx, step) in steps.iter().enumerate().skip(next) {
            if let Step::Flight(FlightTo::Home { system_id, system_name, point, .. }) = step {
                let is_named = system_id.is_some() || system_name.is_some();
                let to = match is_named {
                    true => system_id.or_else(|| self.system_id_of(system_name.as_deref()?, atlas)),
                    false => home,
                };
                let goes_to_known = !is_named || to.is_some() && to == home;
                // A system that the step names is home where the policy tells of none.
                let goes_home = goes_to_known || home.is_none();
                let casts = match (system, to) {
                    (Some(here), Some(to)) if here == to && goes_home => self.casts_to_home_point(to, at),
                    _ if goes_to_known => casts_home(system, at),
                    (Some(here), Some(to)) => atlas
                        .and_then(|atlas| atlas.shortest_gate_route(here, to))
                        .map_or(self.casts_from_away(), |route| route.len() as u32),
                    _ => self.casts_from_away(),
                };
                if casts > 0 {
                    trip.cut_off.append(&mut cut_off);
                }
                trip.way_back += casts;
                if goes_home && !was_home && known(system, at).is_some() {
                    let way = to_leave + casts;
                    shortest = Some(shortest.map_or(way, |least| least.min(way)));
                }
                was_home |= goes_home;
                is_home = goes_home;
                system = to;
                at = point.or(self.home_point.filter(|_| goes_home));
                continue;
            }
            let casts = match step {
                Step::Cast { .. }
                | Step::DuoCast { .. }
                | Step::StaticCast { .. }
                | Step::Backtrack { .. }
                | Step::WreckRound { .. } => 1,
                Step::Jump { gate_to, .. } => {
                    u32::from(casts_to_gate(gate_to.as_deref(), true, steps[..idx].iter()))
                }
                Step::LaidCast { .. } => 0,
                Step::DetachSection { confirm: true, .. } => {
                    cut_off.push(step);
                    continue;
                }
                _ => continue,
            };
            trip.is_outbound = true;
            trip.casts += casts;
            if casts > 0 {
                trip.cut_off.append(&mut cut_off);
            }
            at = match step {
                Step::Cast { point, .. } | Step::LaidCast { point, .. } | Step::DuoCast { point, .. } => *point,
                _ => None,
            };
            is_home = false;
            if let Some(to) = leaves_for(step) {
                let is_laid = matches!(step, Step::LaidCast { .. });
                // A jump takes no cast of its own after one to its gate, which is part of the way all the same.
                let takes_cast = casts > 0 || steps[next..idx].iter().any(Step::goes_far);
                to_leave += u32::from(!is_laid && takes_cast);
                is_home = to.is_some() && to == home;
                let onward = if is_home { Some(0) } else { known(to, None) };
                if let Some(way) = onward.filter(|_| !was_home).map(|casts| to_leave + casts) {
                    shortest = Some(shortest.map_or(way, |least| least.min(way)));
                }
                was_home |= is_home;
                system = to;
            }
        }
        let from_end = if is_home { 0 } else { casts_home(system, at) };
        if from_end > 0 {
            trip.cut_off.append(&mut cut_off);
        }
        trip.way_back += from_end;
        trip.kept = from_end.max(shortest.unwrap_or_else(|| casts_home(start, pos)));
        trip
    }
}

/// What [`FuelPolicy::trip_casts`] counts.
#[derive(Debug, Default, PartialEq)]
pub struct TripCasts<'a> {
    /// The casts of the steps themselves, without those of a `go_home`.
    pub casts: u32,
    /// The casts of each `go_home`, and those home from where the steps end.
    pub way_back: u32,
    /// The casts to keep fuel for where the steps begin: those home from there, by the atlas or as the steps go, and no
    /// fewer than those home from where they end.
    pub kept: u32,
    /// Whether a step casts or jumps.
    pub is_outbound: bool,
    /// The `detach_section` steps after which the ship still has to cast.
    pub cut_off: Vec<&'a Step>,
}

/// The fuel (kg) in each online tank, by its module id, as `get_vitals` lists them.
pub fn fuel_by_tank(vitals: &Value) -> Vec<(String, f64)> {
    let tanks = vitals["fuel_tanks"].as_array().into_iter().flatten().filter(|tank| tank["online"] != false);
    tanks.filter_map(|tank| parse_id_string(&tank["module_id"]).zip(tank["fuel"].as_f64())).collect()
}

/// The fuel (kg) in those `tanks` that `list_modules` shows on the Sections which the `detach_section` steps in `cut_off`
/// name. A tank whose Section is not told counts as staying.
pub fn detached_fuel_kg(cut_off: &[&Step], tanks: &[(String, f64)], modules: &Value) -> f64 {
    let section_with = |module_id: &str| {
        let mut fitted = modules["modules"].as_array().into_iter().flatten();
        let module = fitted.find(|module| parse_id_string(&module["module_id"]).as_deref() == Some(module_id))?;
        parse_id_string(&module["placement"]["section_id"]).or_else(|| parse_id_string(&module["section_id"]))
    };
    let mut gone: Vec<String> = Vec::new();
    for step in cut_off {
        if let Step::DetachSection { section_id, module_id, expected_section_ids, .. } = step {
            gone.extend(expected_section_ids.iter().chain(section_id).map(|id| id.to_string()));
            gone.extend(module_id.and_then(|id| section_with(&id.to_string())));
        }
    }
    let leaves = |module_id: &str| section_with(module_id).is_some_and(|section| gone.contains(&section));
    tanks.iter().filter(|(module_id, _)| leaves(module_id)).map(|(_, kg)| kg.max(0.0)).sum()
}

/// Recommended background Emergency Printer job when ready fuel is below the pre-emptive trigger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum PreemptivePrintAction {
    /// Start `r300` Field Fuel (`runs` capped at 5).
    StartFieldFuel { runs: u32 },
    /// Start `r73` Oxidiser (`runs` capped at 5) because Oxidiser is the limiter for `r300`.
    StartOxidiser { runs: u32 },
}

impl PreemptivePrintAction {
    pub fn recipe_id(self) -> u64 {
        match self {
            Self::StartFieldFuel { .. } => RECIPE_FIELD_FUEL_ID,
            Self::StartOxidiser { .. } => RECIPE_OXIDISER_ID,
        }
    }

    pub fn runs(self) -> u32 {
        match self {
            Self::StartFieldFuel { runs } | Self::StartOxidiser { runs } => runs,
        }
    }
}

/// Which fuel-synthesis input material class is limiting production below a target fuel mass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FuelMaterialKind {
    /// Electrolysis carrier (`Water`, `Carbon Dioxide`, or `Magnetite`) for `r73` Oxidiser.
    Electrolysis,
    /// Combustible carrier (`Organics` or `Light Volatiles`) for `r300` Field Fuel.
    Combustible,
}

impl FuelMaterialKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Electrolysis => "electrolysis",
            Self::Combustible => "combustible",
        }
    }

    pub fn goal_id(self) -> &'static str {
        match self {
            Self::Electrolysis => "fuel-resupply-electrolysis",
            Self::Combustible => "fuel-resupply-combustible",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Electrolysis => "electrolysis material (Water/Carbon Dioxide/Magnetite)",
            Self::Combustible => "combustible material (Organics/Light Volatiles)",
        }
    }
}

/// Full fuel & production headroom accounting computed from live fuel bays and `list_cargo`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FuelHeadroom {
    pub bay_fuel_kg: f64,
    pub cargo_dfuel_kg: f64,
    pub ready_fuel_kg: f64,
    pub oxidiser_units: f64,
    pub combustible_kg: f64,
    pub electrolysis_kg: f64,
    pub combustible_by_type: BTreeMap<String, f64>,
    pub electrolysis_by_type: BTreeMap<String, f64>,
    pub direct_r300_runs: u32,
    pub producible_oxidiser_runs: u32,
    pub combustible_total_runs: u32,
    pub total_oxidiser_runs: u32,
    pub total_r300_runs: u32,
    pub producible_direct_dfuel_kg: f64,
    pub producible_dfuel_kg: f64,
    pub total_fuel_kg: f64,
    pub per_cast_kg: f64,
    pub return_casts: u32,
    pub trip_home_kg: f64,
    pub escape_reserve_kg: f64,
    pub bingo_floor_kg: f64,
    pub preemptive_trigger_kg: f64,
    pub ready_casts: f64,
    pub producible_casts: f64,
    pub total_casts: f64,
    pub casts_above_bingo: f64,
    pub below_bingo: bool,
    pub below_preemptive_threshold: bool,
    pub recommended_print: Option<PreemptivePrintAction>,
    /// So much of the fuel in the bays leaves with a Section that the mission cuts off before the way home.
    #[serde(default)]
    pub detached_kg: f64,
}

impl FuelHeadroom {
    /// Returns which input material class (`Electrolysis` or `Combustible`) is limiting
    /// `total_fuel_kg` below `target_kg`, or `None` when `total_fuel_kg >= target_kg`.
    pub fn material_shortage(&self, target_kg: f64) -> Option<FuelMaterialKind> {
        if !target_kg.is_finite() || self.total_fuel_kg >= target_kg {
            return None;
        }
        let needed_r300 = ((target_kg - self.ready_fuel_kg).max(0.0) / FIELD_FUEL_OUTPUT_KG_PER_RUN)
            .ceil()
            .max(1.0) as u32;
        let short_ox = self.total_oxidiser_runs < needed_r300;
        let short_comb = self.combustible_total_runs < needed_r300;
        match (short_ox, short_comb) {
            (true, true) => {
                if self.total_oxidiser_runs <= self.combustible_total_runs {
                    Some(FuelMaterialKind::Electrolysis)
                } else {
                    Some(FuelMaterialKind::Combustible)
                }
            }
            (true, false) => Some(FuelMaterialKind::Electrolysis),
            (false, true) => Some(FuelMaterialKind::Combustible),
            (false, false) => None,
        }
    }

    /// Recommends the next Emergency Printer job (`r300` Field Fuel, or one `r73` Oxidiser run when
    /// Oxidiser is below one `r300` run) to bring ready fuel up to `target_kg`.
    pub fn print_up_to(&self, target_kg: f64) -> Option<PreemptivePrintAction> {
        if !target_kg.is_finite() || self.ready_fuel_kg >= target_kg {
            return None;
        }
        let combustible_max_job_runs = self
            .combustible_by_type
            .values()
            .map(|qty| (qty / FIELD_FUEL_COMBUSTIBLE_KG_PER_RUN).floor().max(0.0) as u32)
            .max()
            .unwrap_or(0);
        if combustible_max_job_runs == 0 {
            return None;
        }
        let oxidiser_direct_runs = (self.oxidiser_units / FIELD_FUEL_OXIDISER_PER_RUN)
            .floor()
            .max(0.0) as u32;
        let deficit_kg = (target_kg - self.ready_fuel_kg).max(FIELD_FUEL_OUTPUT_KG_PER_RUN);
        let desired_r300 = (deficit_kg / FIELD_FUEL_OUTPUT_KG_PER_RUN)
            .ceil()
            .clamp(1.0, f64::from(FIELD_FUEL_MAX_RUNS_PER_JOB)) as u32;
        if oxidiser_direct_runs >= 1 {
            let runs = desired_r300
                .min(oxidiser_direct_runs)
                .min(combustible_max_job_runs)
                .min(FIELD_FUEL_MAX_RUNS_PER_JOB);
            return Some(PreemptivePrintAction::StartFieldFuel { runs });
        }
        let electrolysis_max_job_runs = self
            .electrolysis_by_type
            .values()
            .map(|qty| (qty / OXIDISER_ELECTROLYSIS_KG_PER_RUN).floor().max(0.0) as u32)
            .max()
            .unwrap_or(0);
        if electrolysis_max_job_runs >= 1 {
            // One r73 run yields 100 Oxidiser (enough for 11 r300 runs) while capping at <= 5 runs.
            let runs = 1u32.min(electrolysis_max_job_runs).min(OXIDISER_MAX_RUNS_PER_JOB);
            return Some(PreemptivePrintAction::StartOxidiser { runs });
        }
        None
    }
}

fn match_named_type(
    item: &Value,
    table: &[(u64, &'static str)],
) -> Option<&'static str> {
    let tid = item["type_id"].as_u64();
    let tname = item["type_name"].as_str().unwrap_or("");
    for &(id, canonical) in table {
        if tid == Some(id) || tname.eq_ignore_ascii_case(canonical) {
            return Some(canonical);
        }
    }
    None
}

fn is_c_fuel_cargo_item(item: &Value) -> bool {
    item["type_id"].as_u64() == Some(98666)
        || item["type_name"]
            .as_str()
            .is_some_and(|n| n.to_ascii_lowercase().contains("c-fuel"))
}

fn is_fuel_cargo_item(item: &Value) -> bool {
    if item["is_fuel"].as_bool() == Some(true) {
        return true;
    }
    if matches!(item["type_id"].as_u64(), Some(98666 | 98667)) {
        return true;
    }
    item["type_name"]
        .as_str()
        .is_some_and(|n| n.to_ascii_lowercase().contains("fuel"))
}

/// Returns the `module_id` of an online Emergency Generator (`95318`) when a `C-Reactor` (`98997`)
/// is fitted or `policy.uses_c_fuel()` is true, because running an Emergency Generator on Rough
/// C-Fuel burns 3.1x faster/hotter with a 5x cast wait penalty.
pub fn emergency_generator_c_fuel_conflict(modules: &Value, policy: &FuelPolicy) -> Option<Value> {
    let list = modules["modules"].as_array()?;
    let has_c_reactor = policy.uses_c_fuel()
        || list.iter().any(|m| {
            m["type_id"].as_u64() == Some(TYPE_ID_C_REACTOR)
                || m["name"]
                    .as_str()
                    .is_some_and(|n| n.to_ascii_lowercase().contains("c-reactor"))
        });
    if !has_c_reactor {
        return None;
    }
    list.iter()
        .find(|m| {
            m["online"] == true
                && (m["type_id"].as_u64() == Some(TYPE_ID_EMERGENCY_GENERATOR)
                    || m["name"]
                        .as_str()
                        .is_some_and(|n| n.eq_ignore_ascii_case("Emergency Generator")))
        })
        .map(|m| m["module_id"].clone())
}

/// One safe single-step reactor transition on a dual-reactor hull. Always brings the target
/// reactor online before taking the previous reactor offline so the ship is never unpowered.
#[derive(Debug, Clone, PartialEq)]
pub enum ReactorFlip {
    BringOnline(Value),
    TakeOffline(Value),
}

/// Returns `true` when `modules` contains a fitted D-Reactor.
pub fn has_d_reactor(modules: &Value) -> bool {
    modules["modules"]
        .as_array()
        .is_some_and(|list| {
            list.iter().any(|m| {
                m["name"]
                    .as_str()
                    .is_some_and(|n| n.to_ascii_lowercase().contains("d-reactor"))
            })
        })
}

/// Returns `(c_fuel_bay_kg, d_fuel_bay_kg)` from `get_vitals["fuel_tanks"]`.
/// Identifies C-Fuel bays by `fuel_type_id == 98666`, `fuel_type` containing `"c-fuel"`, or
/// bay capacity >= 5,000 kg (C-Fuel bays hold 18,750 kg vs 499 kg D-Fuel bays).
pub fn bay_fuel_by_family(vitals: &Value) -> (f64, f64) {
    let mut c_kg = 0.0;
    let mut d_kg = 0.0;
    for tank in vitals["fuel_tanks"].as_array().into_iter().flatten() {
        if tank["online"] == false {
            continue;
        }
        let fuel = tank["fuel"].as_f64().unwrap_or(0.0).max(0.0);
        let is_c = tank["fuel_type_id"].as_u64() == Some(98666)
            || tank["fuel_type"]
                .as_str()
                .is_some_and(|s| s.to_ascii_lowercase().contains("c-fuel"))
            || tank["capacity"].as_f64().is_some_and(|cap| cap >= 5_000.0);
        if is_c {
            c_kg += fuel;
        } else {
            d_kg += fuel;
        }
    }
    (c_kg, d_kg)
}

/// Computes the next safe reactor switch step on a dual-reactor hull (`C-Reactor` + `D-Reactor`).
///
/// - Does nothing when `policy.uses_c_fuel()` is `false` (unset `preferred_fuel_type` keeps
///   existing behavior untouched even if an empty C-Reactor is fitted).
/// - Switches to `D-Reactor` when `guns_online || in_combat || internal_k >= 450.0` AND D-Fuel
///   bays hold at least `MIN_REACTOR_SWITCH_FUEL_KG`.
/// - Switches back to `C-Reactor` once `!guns_online && !in_combat && internal_k < 380.0` AND
///   C-Fuel bays hold at least `MIN_REACTOR_SWITCH_FUEL_KG`.
/// - Always brings the target reactor online BEFORE taking the other offline (never both off).
pub fn dual_reactor_step(
    modules: &Value,
    policy: &FuelPolicy,
    c_bay_kg: f64,
    d_bay_kg: f64,
    internal_k: f64,
    in_combat: bool,
    guns_online: bool,
) -> Option<ReactorFlip> {
    if !policy.uses_c_fuel() {
        return None;
    }
    let list = modules["modules"].as_array()?;
    let c_mod = list.iter().find(|m| {
        m["type_id"].as_u64() == Some(TYPE_ID_C_REACTOR)
            || m["name"]
                .as_str()
                .is_some_and(|n| n.to_ascii_lowercase().contains("c-reactor"))
    })?;
    let d_mod = list.iter().find(|m| {
        m["type_id"].as_u64() == Some(TYPE_ID_D_REACTOR)
            || m["name"]
                .as_str()
                .is_some_and(|n| n.to_ascii_lowercase().contains("d-reactor"))
    })?;
    let c_online = c_mod["online"] == true;
    let d_online = d_mod["online"] == true;
    let c_id = c_mod["module_id"].clone();
    let d_id = d_mod["module_id"].clone();
    let c_has_fuel = c_bay_kg >= MIN_REACTOR_SWITCH_FUEL_KG;
    let d_has_fuel = d_bay_kg >= MIN_REACTOR_SWITCH_FUEL_KG;

    let want_d = guns_online || in_combat || internal_k >= 450.0;
    let want_c = !guns_online && !in_combat && internal_k < 380.0;

    // Fuel-exhaustion failover takes priority over heat/guns so the ship never goes dark:
    // if the running reactor's bay is below the runtime threshold and the other has fuel,
    // bring the fuelled reactor online first, then take the dry reactor offline.
    let target_d = if c_online && !c_has_fuel && d_has_fuel {
        true
    } else if d_online && !d_has_fuel && c_has_fuel {
        false
    } else if want_d && d_has_fuel {
        true
    } else if want_c && c_has_fuel {
        false
    } else {
        return None;
    };

    if target_d {
        if !d_online {
            Some(ReactorFlip::BringOnline(d_id))
        } else if c_online {
            Some(ReactorFlip::TakeOffline(c_id))
        } else {
            None
        }
    } else if !c_online {
        Some(ReactorFlip::BringOnline(c_id))
    } else if d_online {
        Some(ReactorFlip::TakeOffline(d_id))
    } else {
        None
    }
}

fn is_oxidiser_item(item: &Value) -> bool {
    item["type_id"].as_u64() == Some(98215)
        || item["type_name"]
            .as_str()
            .is_some_and(|n| n.eq_ignore_ascii_case("Oxidiser"))
}

/// Computes ready + producible D-Fuel headroom from live fuel bay mass (`bay_fuel_kg`) and
/// `list_cargo` JSON, strictly enforcing single-material-per-input rules for `r300` (100 kg
/// Combustible + 9 Oxidiser -> 188.58 kg D-Fuel) and `r73` (1,125 kg Electrolysis -> 100 Oxidiser).
pub fn compute_fuel_headroom(
    bay_fuel_kg: f64,
    cargo: Option<&Value>,
    per_cast_kg: f64,
    return_casts: u32,
    escape_reserve_kg: f64,
) -> FuelHeadroom {
    compute_fuel_headroom_for_family(
        bay_fuel_kg,
        cargo,
        per_cast_kg,
        return_casts,
        escape_reserve_kg,
        false,
    )
}

/// Like [`compute_fuel_headroom`], but when `c_fuel_only` is `true`, counts only C-Fuel (`98666`)
/// in cargo and excludes unburnable D-Fuel and `r300` producible D-Fuel from `total_fuel_kg`.
pub fn compute_fuel_headroom_for_family(
    bay_fuel_kg: f64,
    cargo: Option<&Value>,
    per_cast_kg: f64,
    return_casts: u32,
    escape_reserve_kg: f64,
    c_fuel_only: bool,
) -> FuelHeadroom {
    let bay_fuel_kg = bay_fuel_kg.max(0.0);
    let per_cast_kg = per_cast_kg.max(10.0);
    let escape_reserve_kg = escape_reserve_kg.max(0.0);

    let mut cargo_dfuel_kg = 0.0;
    let mut oxidiser_units = 0.0;
    let mut combustible_by_type: BTreeMap<String, f64> = BTreeMap::new();
    let mut electrolysis_by_type: BTreeMap<String, f64> = BTreeMap::new();

    if let Some(cargo_val) = cargo {
        for item in cargo_val["items"].as_array().into_iter().flatten() {
            let qty = item["quantity"].as_f64().unwrap_or(0.0).max(0.0);
            if qty <= 0.0 {
                continue;
            }
            let matches_fuel = if c_fuel_only {
                is_c_fuel_cargo_item(item)
            } else {
                is_fuel_cargo_item(item)
            };
            if matches_fuel {
                cargo_dfuel_kg += qty;
            } else if !c_fuel_only && is_oxidiser_item(item) {
                oxidiser_units += qty;
            } else if !c_fuel_only && let Some(cname) = match_named_type(item, COMBUSTIBLE_TYPES) {
                *combustible_by_type.entry(cname.to_owned()).or_insert(0.0) += qty;
            } else if !c_fuel_only && let Some(ename) = match_named_type(item, ELECTROLYSIS_TYPES) {
                *electrolysis_by_type.entry(ename.to_owned()).or_insert(0.0) += qty;
            }
        }
    }

    let combustible_kg: f64 = combustible_by_type.values().sum();
    let electrolysis_kg: f64 = electrolysis_by_type.values().sum();

    // One material per input: sum integer runs available per distinct material type.
    let mut combustible_total_runs = 0u32;
    for &qty in combustible_by_type.values() {
        let runs = (qty / FIELD_FUEL_COMBUSTIBLE_KG_PER_RUN).floor().max(0.0) as u32;
        combustible_total_runs = combustible_total_runs.saturating_add(runs);
    }

    let mut electrolysis_total_runs = 0u32;
    for &qty in electrolysis_by_type.values() {
        let runs = (qty / OXIDISER_ELECTROLYSIS_KG_PER_RUN).floor().max(0.0) as u32;
        electrolysis_total_runs = electrolysis_total_runs.saturating_add(runs);
    }

    let oxidiser_direct_runs = (oxidiser_units / FIELD_FUEL_OXIDISER_PER_RUN)
        .floor()
        .max(0.0) as u32;
    let direct_r300_runs = oxidiser_direct_runs.min(combustible_total_runs);
    let producible_direct_dfuel_kg = f64::from(direct_r300_runs) * FIELD_FUEL_OUTPUT_KG_PER_RUN;

    let producible_ox_units =
        f64::from(electrolysis_total_runs) * OXIDISER_OUTPUT_UNITS_PER_RUN;
    let total_oxidiser_runs = ((oxidiser_units + producible_ox_units)
        / FIELD_FUEL_OXIDISER_PER_RUN)
        .floor()
        .max(0.0) as u32;
    let total_r300_runs = total_oxidiser_runs.min(combustible_total_runs);
    let producible_dfuel_kg = f64::from(total_r300_runs) * FIELD_FUEL_OUTPUT_KG_PER_RUN;

    let ready_fuel_kg = bay_fuel_kg + cargo_dfuel_kg;
    let total_fuel_kg = ready_fuel_kg + producible_dfuel_kg;

    let trip_home_kg = f64::from(return_casts) * per_cast_kg;
    let bingo_floor_kg = trip_home_kg + escape_reserve_kg;
    let preemptive_trigger_kg = (PREEMPTIVE_PRINT_TRIGGER_FACTOR * trip_home_kg)
        .max(bingo_floor_kg);

    let ready_casts = ready_fuel_kg / per_cast_kg;
    let producible_casts = producible_dfuel_kg / per_cast_kg;
    let total_casts = total_fuel_kg / per_cast_kg;
    let casts_above_bingo = ((total_fuel_kg - bingo_floor_kg) / per_cast_kg).max(0.0);
    let below_bingo = total_fuel_kg < bingo_floor_kg;
    let below_preemptive_threshold = ready_fuel_kg < preemptive_trigger_kg;

    let mut headroom = FuelHeadroom {
        bay_fuel_kg,
        cargo_dfuel_kg,
        ready_fuel_kg,
        oxidiser_units,
        combustible_kg,
        electrolysis_kg,
        combustible_by_type,
        electrolysis_by_type,
        direct_r300_runs,
        producible_oxidiser_runs: electrolysis_total_runs,
        combustible_total_runs,
        total_oxidiser_runs,
        total_r300_runs,
        producible_direct_dfuel_kg,
        producible_dfuel_kg,
        total_fuel_kg,
        per_cast_kg,
        return_casts,
        trip_home_kg,
        escape_reserve_kg,
        bingo_floor_kg,
        preemptive_trigger_kg,
        ready_casts,
        producible_casts,
        total_casts,
        casts_above_bingo,
        below_bingo,
        below_preemptive_threshold,
        recommended_print: None,
        detached_kg: 0.0,
    };
    headroom.recommended_print = headroom.print_up_to(preemptive_trigger_kg);
    headroom
}

/// Goal IDs for daemon-managed fuel/return missions that must never be held back by pre-departure
/// fuel gating.
pub fn is_fuel_management_goal(goal_id: &str) -> bool {
    goal_id == "bingo-home"
        || goal_id == FuelMaterialKind::Electrolysis.goal_id()
        || goal_id == FuelMaterialKind::Combustible.goal_id()
}


/// How the reason begins why a cast is refused that would leave too little fuel for the way home.
pub const BINGO_FUEL: &str = "bingo_fuel:";

/// Checks whether committing an outbound cast costing `this_cast_kg` violates tank capacity or bingo fuel.
/// Returns `Ok(())` if safe, or `Err(reason)` that begins with [`BINGO_FUEL`] if the fuel bays
/// cannot cover `this_cast_kg` or if committing the cast would leave `total_fuel_kg - this_cast_kg < bingo_floor_kg`.
pub fn check_bingo_fuel_for_cast(
    headroom: &FuelHeadroom,
    this_cast_kg: f64,
    destination_label: &str,
) -> Result<(), String> {
    let cast_kg = this_cast_kg.max(0.0);
    if cast_kg > 0.0 && headroom.bay_fuel_kg < cast_kg {
        return Err(format!(
            "{BINGO_FUEL} cast to {destination_label} needs {cast_kg:.0} kg, but fuel bays only hold {:.0} kg",
            headroom.bay_fuel_kg,
        ));
    }
    let post_cast_total = headroom.total_fuel_kg - cast_kg - headroom.detached_kg;
    if post_cast_total < headroom.bingo_floor_kg {
        let detached = match headroom.detached_kg {
            kg if kg > 0.0 => format!(" without the {kg:.0} kg in the tanks of the Section to be detached"),
            _ => String::new(),
        };
        return Err(format!(
            "{BINGO_FUEL} cast to {destination_label} needs {cast_kg:.0} kg, leaving {:.0} kg total (bays {:.0} + cargo {:.0} + producible {:.0} kg){detached} below bingo floor {:.0} kg ({} return cast(s) = {:.0} kg + {:.0} kg escape reserve)",
            post_cast_total.max(0.0),
            headroom.bay_fuel_kg,
            headroom.cargo_dfuel_kg,
            headroom.producible_dfuel_kg,
            headroom.bingo_floor_kg,
            headroom.return_casts,
            headroom.trip_home_kg,
            headroom.escape_reserve_kg,
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_tank_that_the_game_does_not_tell_of_is_not_an_empty_one() {
        let tank = |kg: f64, online: bool| json!({"capacity": 499.0, "fuel": kg, "online": online});
        for (vitals, held_kg) in [
            (json!({"fuel": 910.4, "fuel_tanks": [tank(455.0, true), tank(455.0, true)]}), Some(910.4)),
            (json!({"fuel": 0.0, "fuel_tanks": [tank(455.0, true), tank(454.0, true)]}), Some(909.0)),
            (json!({"fuel": 0.0, "fuel_tanks": []}), None),
            (json!({"fuel": null, "fuel_tanks": []}), None),
            // An offline tank does not feed the engine.
            (json!({"fuel": 0.0, "fuel_tanks": [tank(0.0, true), tank(499.0, false)]}), Some(0.0)),
            (json!({"fuel": 0.0}), Some(0.0)),
        ] {
            assert_eq!(tank_fuel_kg(&vitals), held_kg, "{vitals}");
        }
    }

    #[test]
    fn a_home_mission_that_nothing_may_fly_is_refused_when_the_policy_is_taken_up() {
        let path = std::env::temp_dir().join(format!("gmind-home-{}.json", std::process::id()));
        let policy = |way: &str| FuelPolicy { home_mission: Some(way.into()), ..FuelPolicy::default() };
        for no_file in [FuelPolicy::default(), policy("route")] {
            assert_eq!(no_file.load_home_mission().unwrap(), None);
        }
        let legacy = r#"{"allow": {"scopes": ["observe"]}, "steps": [{"do": "flight", "to": "home"}]}"#;
        let valid = r#"[{"do": "flight", "to": "home"}]"#;
        let read = |text: &str| {
            std::fs::write(&path, text).unwrap();
            policy(&path.display().to_string()).load_home_mission()
        };
        let why = format!("{:#}", read(legacy).unwrap_err());
        assert!(why.contains("the home mission") && why.contains("allow"), "{why}");
        assert_eq!(read(valid).unwrap().unwrap().steps.len(), 1);

        // The settings outlive an update, so the ways to fly from before `flight` go on, for each of the three missions.
        std::fs::write(&path, r#"{"steps": [{"do": "route", "outside": true}, {"do": "travel", "point": [1, 2, 3]}, {"do": "go_home"}]}"#).unwrap();
        let file = Some(path.display().to_string());
        let kept = FuelPolicy {
            home_mission: file.clone(),
            electrolysis_mission: file.clone(),
            combustible_mission: file,
            ..FuelPolicy::default()
        };
        let now = r#"[{"do": "flight", "to": "outside"}, {"do": "flight", "to": "point", "point": [1, 2, 3]}, {"do": "flight", "to": "home"}]"#;
        let now = crate::step::parse_mission_str(now).unwrap();
        for mission in [kept.load_home_mission(), kept.load_electrolysis_mission(), kept.load_combustible_mission()] {
            assert_eq!(mission.unwrap().unwrap().steps, now);
        }
        assert!(crate::mission::parse_mission_doc_file(&path).is_err(), "a new order is refused");
        std::fs::remove_file(&path).unwrap();
        assert!(policy(&path.display().to_string()).load_home_mission().is_err(), "there is no file");
    }

    #[test]
    fn headroom_enforces_single_material_per_input_and_plans_r300_and_r73() {
        // Two Combustible stacks below 100 kg each (80 kg Organics + 80 kg Light Volatiles) CANNOT
        // combine into one r300 run (one material per input -> 0 runs!).
        let mixed_small = json!({
            "items": [
                {"type_name": "Oxidiser", "quantity": 50.0},
                {"type_name": "Organics", "quantity": 80.0},
                {"type_name": "Light Volatiles", "quantity": 80.0}
            ]
        });
        let hr0 = compute_fuel_headroom(300.0, Some(&mixed_small), 170.0, 4, 200.0);
        assert_eq!(hr0.direct_r300_runs, 0);
        assert_eq!(hr0.total_r300_runs, 0);
        assert!(hr0.recommended_print.is_none());
        assert!(hr0.below_bingo, "300 kg < 4*170+200=880 kg must be below bingo");

        // With 600 kg Organics + 45 Oxidiser -> 5 runs of r300 = 942.9 kg producible D-Fuel.
        // Ready fuel = 400 kg < 1.5 * 680 = 1020 kg -> recommends StartFieldFuel { runs: 4 } (capped <= 5).
        let direct_cargo = json!({
            "items": [
                {"type_name": "D-Fuel", "quantity": 100.0, "is_fuel": true},
                {"type_name": "Oxidiser", "quantity": 45.0},
                {"type_name": "Organics", "quantity": 600.0}
            ]
        });
        let hr1 = compute_fuel_headroom(300.0, Some(&direct_cargo), 170.0, 4, 200.0);
        assert_eq!(hr1.ready_fuel_kg, 400.0);
        assert_eq!(hr1.direct_r300_runs, 5);
        assert!((hr1.producible_dfuel_kg - 5.0 * FIELD_FUEL_OUTPUT_KG_PER_RUN).abs() < 1e-6);
        assert!(!hr1.below_bingo, "400 + 942.9 = 1342.9 >= 880 kg");
        assert!(hr1.below_preemptive_threshold);
        assert_eq!(
            hr1.recommended_print,
            Some(PreemptivePrintAction::StartFieldFuel { runs: 4 })
        );

        // When Oxidiser is 0 (limiter) but 1,200 kg Water (Electrolysis) + 500 kg Organics are aboard:
        // recommends r73 Oxidiser first, and counts 5 producible r300 runs via Electrolysis -> Oxidiser!
        let ox_limited = json!({
            "items": [
                {"type_name": "Organics", "quantity": 500.0},
                {"type_name": "Water", "quantity": 1200.0},
                {"type_name": "Magnetite", "quantity": 900.0}
            ]
        });
        let hr2 = compute_fuel_headroom(350.0, Some(&ox_limited), 170.0, 4, 200.0);
        assert_eq!(hr2.direct_r300_runs, 0);
        assert_eq!(hr2.producible_oxidiser_runs, 1, "Magnetite 900 < 1125 so only Water yields 1 r73 run");
        assert_eq!(hr2.total_r300_runs, 5);
        assert_eq!(
            hr2.recommended_print,
            Some(PreemptivePrintAction::StartOxidiser { runs: 1 })
        );
    }

    #[test]
    fn salts_never_count_toward_oxidiser_or_producible_fuel() {
        // Enough Salts for two r73 runs by mass, while Water and Carbon Dioxide are each short of
        // one 1,125 kg run.
        let cargo = json!({
            "items": [
                {"type_name": "Organics", "quantity": 5_000.0},
                {"type_name": "Salts", "type_id": 97999, "quantity": 3_000.0},
                {"type_name": "Water", "quantity": 900.0},
                {"type_name": "Carbon Dioxide", "quantity": 900.0}
            ]
        });
        let hr = compute_fuel_headroom(800.0, Some(&cargo), 170.0, 4, 200.0);
        assert_eq!(hr.electrolysis_kg, 1_800.0);
        assert!(!hr.electrolysis_by_type.contains_key("Salts"));
        assert_eq!(hr.producible_oxidiser_runs, 0);
        assert_eq!(hr.producible_dfuel_kg, 0.0);
        assert!(hr.below_bingo, "800 kg ready and nothing producible is under the 880 kg floor");
        assert!(hr.below_preemptive_threshold);
        assert_eq!(hr.recommended_print, None);
    }

    #[test]
    fn bingo_fuel_check_refuses_cast_that_drops_below_trip_home_plus_escape_reserve() {
        let cargo = json!({"items": [{"type_name": "D-Fuel", "quantity": 200.0, "is_fuel": true}]});
        // Ready = 750 kg, trip home = 4 * 170 = 680 kg, escape = 200 kg -> bingo floor = 880 kg.
        let hr = compute_fuel_headroom(550.0, Some(&cargo), 170.0, 4, 200.0);
        let err = check_bingo_fuel_for_cast(&hr, 170.0, "site-12").unwrap_err();
        assert!(err.starts_with(BINGO_FUEL), "{err}");
        assert!(err.contains("880 kg"), "{err}");

        // With 1,200 kg total, a 170 kg cast leaves 1,030 kg >= 880 kg -> allowed!
        let cargo_ok = json!({"items": [{"type_name": "D-Fuel", "quantity": 650.0, "is_fuel": true}]});
        let hr_ok = compute_fuel_headroom(550.0, Some(&cargo_ok), 170.0, 4, 200.0);
        assert!(check_bingo_fuel_for_cast(&hr_ok, 170.0, "site-12").is_ok());

        // Zero reserve + zero return casts: allowed down to exact tank coverage, but a cast the
        // tank cannot cover is still refused even when cargo holds extra fuel.
        let hr_zero_ok = compute_fuel_headroom(170.0, None, 170.0, 0, 0.0);
        assert!(check_bingo_fuel_for_cast(&hr_zero_ok, 170.0, "site-12").is_ok());
        let hr_tank_short = compute_fuel_headroom(120.0, Some(&cargo_ok), 170.0, 0, 0.0);
        let err_tank = check_bingo_fuel_for_cast(&hr_tank_short, 170.0, "site-12").unwrap_err();
        assert!(err_tank.starts_with(BINGO_FUEL) && err_tank.contains("fuel bays only hold 120 kg"), "{err_tank}");
    }

    #[test]
    fn keep_ready_kg_rejects_negative_and_non_finite_values_and_plans_up_to_target() {
        for bad in ["-1.0", "nan", "inf", "-inf"] {
            let parsed: Result<FuelPolicy, _> = toml::from_str(&format!("keep_ready_kg = {bad}\n"));
            assert!(parsed.is_err(), "{bad} should be refused");
        }
        let ok: FuelPolicy = toml::from_str("keep_ready_kg = 3000.0\n").unwrap();
        assert_eq!(ok.effective_keep_ready_kg(), Some(3000.0));
        let off: FuelPolicy = toml::from_str("keep_ready_kg = 0.0\n").unwrap();
        assert_eq!(off.effective_keep_ready_kg(), None);

        let cargo = json!({
            "items": [
                {"type_name": "D-Fuel", "quantity": 1200.0, "is_fuel": true},
                {"type_name": "Oxidiser", "quantity": 45.0},
                {"type_name": "Organics", "quantity": 600.0}
            ]
        });
        let hr = compute_fuel_headroom(500.0, Some(&cargo), 170.0, 1, 200.0);
        // Ready = 1700 kg, above preemptive trigger (370 kg), but short of keep_ready_kg (3000 kg) by 1300 kg -> 5 runs.
        assert_eq!(hr.recommended_print, None);
        assert_eq!(hr.print_up_to(3000.0), Some(PreemptivePrintAction::StartFieldFuel { runs: 5 }));
        // Short by 180 kg -> 1 run; at or above target -> None.
        assert_eq!(hr.print_up_to(1880.0), Some(PreemptivePrintAction::StartFieldFuel { runs: 1 }));
        assert_eq!(hr.print_up_to(1700.0), None);
    }

    #[test]
    fn missing_whole_tank_checks_online_tank_capacities() {
        let tank = |cap: f64, kg: f64, online: bool| json!({"capacity": cap, "fuel": kg, "online": online});
        for (vitals, missing) in [
            (json!({"fuel": 1100.0, "fuel_tanks": [tank(499.5, 499.5, true), tank(499.5, 499.5, true), tank(499.5, 101.0, true)]}), false),
            (json!({"fuel": 990.0, "fuel_tanks": [tank(499.5, 499.5, true), tank(499.5, 490.5, true), tank(499.5, 0.0, true)]}), true),
            (json!({"fuel": 499.5, "fuel_tanks": [tank(499.5, 499.5, true), tank(499.5, 0.0, false)]}), false),
            (json!({"fuel": 0.0, "fuel_tanks": []}), false),
            (json!({"fuel": 950.0, "fuel_capacity": 1498.4}), true),
            (json!({"fuel": 1100.0, "fuel_capacity": 1498.4}), false),
        ] {
            assert_eq!(missing_whole_tank(&vitals), missing, "{vitals}");
        }
    }

    #[test]
    fn fuel_policy_return_casts_distinguishes_home_point_home_system_and_away_system() {
        let pol = FuelPolicy {
            home_system_id: Some(30_000_001),
            home_point: Some([10_000.0, 0.0, 0.0]),
            home_mission: Some("home.json".into()),
            return_casts_from_away: Some(4),
            return_casts_in_home: Some(1),
            ..FuelPolicy::default()
        };
        assert!(pol.bingo_enforced());
        assert_eq!(pol.estimate_return_casts(None, 30_000_001, Some([12_000.0, 0.0, 0.0])), 0);
        assert_eq!(pol.estimate_return_casts(None, 30_000_001, Some([500_000.0, 0.0, 0.0])), 1);
        assert_eq!(pol.estimate_return_casts(None, 30_000_002, Some([0.0, 0.0, 0.0])), 4);
        // Two jumps and the cast to the home point, once the atlas knows the way.
        let mut atlas = Atlas::default();
        atlas.record_gate_link(30_000_002, None, 30_000_003, None, 1_000);
        atlas.record_gate_link(30_000_003, None, 30_000_001, None, 1_000);
        assert_eq!(pol.estimate_return_casts(Some(&atlas), 30_000_002, None), 3);
    }

    #[test]
    fn material_shortage_detects_missing_water_even_with_full_tank() {
        // Full 1,500 kg tank, 600 kg Organics, 0 Water / 0 Oxidiser -> total = 1,500 kg < 2,000 kg reserve.
        let no_water = json!({"items": [{"type_name": "Organics", "quantity": 600.0}]});
        let hr_water = compute_fuel_headroom(1_500.0, Some(&no_water), 170.0, 0, 200.0);
        assert_eq!(hr_water.material_shortage(2_000.0), Some(FuelMaterialKind::Electrolysis));

        // Full 1,500 kg tank, 2,500 kg Water, 0 Organics -> total = 1,500 kg < 2,000 kg reserve.
        let no_org = json!({"items": [{"type_name": "Water", "quantity": 2_500.0}]});
        let hr_org = compute_fuel_headroom(1_500.0, Some(&no_org), 170.0, 0, 200.0);
        assert_eq!(hr_org.material_shortage(2_000.0), Some(FuelMaterialKind::Combustible));

        // Enough of both -> total >= 2,000 kg -> no shortage.
        let plenty = json!({"items": [
            {"type_name": "Organics", "quantity": 600.0},
            {"type_name": "Water", "quantity": 1_200.0},
        ]});
        let hr_ok = compute_fuel_headroom(1_500.0, Some(&plenty), 170.0, 0, 200.0);
        assert_eq!(hr_ok.material_shortage(2_000.0), None);
    }


    #[test]
    fn c_fuel_policy_excludes_dfuel_r300_caps_bay_fill_and_guards_emergency_generator() {
        let pol = FuelPolicy {
            preferred_fuel_type: Some("C-Fuel".into()),
            max_bay_fill_kg: Some(5_500.0),
            ..FuelPolicy::default()
        };
        assert!(pol.uses_c_fuel());
        assert!(!pol.effective_auto_print(), "D-Fuel auto-print must default off on C-Fuel");
        assert_eq!(pol.effective_max_bay_fill_kg(), Some(5_500.0));

        // Cargo has 2,000 kg D-Fuel + Organics/Water (unburnable on C-Reactor) and 4,000 kg C-Fuel.
        let cargo = json!({"items": [
            {"type_id": 98667, "type_name": "D-Fuel", "quantity": 2_000.0, "is_fuel": true},
            {"type_id": 98666, "type_name": "Rough C-Fuel", "quantity": 4_000.0, "is_fuel": true},
            {"type_name": "Organics", "quantity": 500.0},
            {"type_name": "Water", "quantity": 2_000.0},
        ]});
        let hr = compute_fuel_headroom_for_family(1_000.0, Some(&cargo), 170.0, 2, 200.0, true);
        assert_eq!(hr.cargo_dfuel_kg, 4_000.0);
        assert_eq!(hr.producible_dfuel_kg, 0.0);
        assert_eq!(hr.total_fuel_kg, 5_000.0);

        // Emergency Generator online with C-Reactor -> conflict detected.
        let mods = json!({"modules": [
            {"module_id": 10, "type_id": 98997, "name": "C-Reactor", "online": true},
            {"module_id": 20, "type_id": 95318, "name": "Emergency Generator", "online": true},
            {"module_id": 30, "type_id": 98996, "name": "D-Reactor", "online": false},
        ]});
        assert_eq!(emergency_generator_c_fuel_conflict(&mods, &pol), Some(json!(20)));

        // Unset preferred_fuel_type -> NEVER switches to C-Reactor.
        let default_pol = FuelPolicy::default();
        assert_eq!(dual_reactor_step(&mods, &default_pol, 5_000.0, 1_000.0, 300.0, false, false), None);

        // C-Reactor fitted without C-Fuel -> must NEVER offline D-Reactor!
        let d_only = json!({"modules": [
            {"module_id": 10, "type_id": 98997, "name": "C-Reactor", "online": false},
            {"module_id": 30, "type_id": 98996, "name": "D-Reactor", "online": true},
        ]});
        assert_eq!(dual_reactor_step(&d_only, &pol, 0.0, 1_000.0, 300.0, false, false), None);

        // D-Fuel bays dry in a fight -> must NEVER offline C-Reactor!
        assert_eq!(dual_reactor_step(&mods, &pol, 5_000.0, 0.0, 480.0, true, true), None);

        // Safe 2-step flip to D-Reactor when D-Fuel is present and guns go online / hull heats >= 450 K:
        assert_eq!(dual_reactor_step(&mods, &pol, 5_000.0, 1_000.0, 460.0, true, true), Some(ReactorFlip::BringOnline(json!(30))));
        let both_on = json!({"modules": [
            {"module_id": 10, "type_id": 98997, "name": "C-Reactor", "online": true},
            {"module_id": 30, "type_id": 98996, "name": "D-Reactor", "online": true},
        ]});
        assert_eq!(dual_reactor_step(&both_on, &pol, 5_000.0, 1_000.0, 460.0, true, true), Some(ReactorFlip::TakeOffline(json!(10))));
        // Hysteresis: stays on D-Reactor at 410 K, flips back to C-Reactor once cooled < 380 K with C-Fuel:
        assert_eq!(dual_reactor_step(&d_only, &pol, 5_000.0, 1_000.0, 410.0, false, false), None);
        assert_eq!(dual_reactor_step(&d_only, &pol, 5_000.0, 1_000.0, 350.0, false, false), Some(ReactorFlip::BringOnline(json!(10))));
        assert_eq!(dual_reactor_step(&both_on, &pol, 5_000.0, 1_000.0, 350.0, false, false), Some(ReactorFlip::TakeOffline(json!(30))));

        // bay_fuel_by_family separates 18,750 kg C-Fuel bay from 499 kg D-Fuel bays.
        let mixed_vitals = json!({"fuel_tanks": [
            {"capacity": 18750.0, "fuel": 5200.0, "online": true},
            {"capacity": 499.0, "fuel": 499.0, "online": true},
            {"capacity": 499.0, "fuel": 300.0, "online": true},
        ]});
        assert_eq!(bay_fuel_by_family(&mixed_vitals), (5200.0, 799.0));

        // Failover 1: cool ship on C, C bay runs dry (< 180 kg), D has fuel -> brings D online, then offlines C.
        assert_eq!(dual_reactor_step(&mods, &pol, 100.0, 1_000.0, 300.0, false, false), Some(ReactorFlip::BringOnline(json!(30))));
        assert_eq!(dual_reactor_step(&both_on, &pol, 100.0, 1_000.0, 300.0, false, false), Some(ReactorFlip::TakeOffline(json!(10))));

        // Failover 2: fight on D, D bays run dry (< 180 kg), C has fuel -> brings C online, then offlines D.
        assert_eq!(dual_reactor_step(&d_only, &pol, 5_000.0, 100.0, 400.0, true, true), Some(ReactorFlip::BringOnline(json!(10))));
        assert_eq!(dual_reactor_step(&both_on, &pol, 5_000.0, 100.0, 400.0, true, true), Some(ReactorFlip::TakeOffline(json!(30))));

        // Failover 3: >= 450 K on D with dry D bays and C has fuel -> still fails over to C (never goes dark).
        assert_eq!(dual_reactor_step(&d_only, &pol, 5_000.0, 50.0, 480.0, true, true), Some(ReactorFlip::BringOnline(json!(10))));
        assert_eq!(dual_reactor_step(&both_on, &pol, 5_000.0, 50.0, 480.0, true, true), Some(ReactorFlip::TakeOffline(json!(30))));
    }

    #[test]
    fn dual_reactor_full_tank_lifecycle_search_fight_cool_and_c_dry_failover() {
        let pol = FuelPolicy {
            preferred_fuel_type: Some("C-Fuel".into()),
            max_bay_fill_kg: Some(5_500.0),
            ..FuelPolicy::default()
        };
        let mut c_on = true;
        let mut d_on = false;
        let make_mods = |c: bool, d: bool| {
            json!({"modules": [
                {"module_id": 10, "type_id": 98997, "name": "C-Reactor", "online": c},
                {"module_id": 30, "type_id": 98996, "name": "D-Reactor", "online": d},
            ]})
        };
        let tick = |c_on: bool, d_on: bool, c_kg: f64, d_kg: f64, k: f64, combat: bool, guns: bool| -> (bool, bool) {
            let (mut c, mut d) = (c_on, d_on);
            match dual_reactor_step(&make_mods(c, d), &pol, c_kg, d_kg, k, combat, guns) {
                Some(ReactorFlip::BringOnline(id)) if id == json!(10) => c = true,
                Some(ReactorFlip::BringOnline(id)) if id == json!(30) => d = true,
                Some(ReactorFlip::TakeOffline(id)) if id == json!(10) => c = false,
                Some(ReactorFlip::TakeOffline(id)) if id == json!(30) => d = false,
                _ => {}
            }
            assert!(c || d, "both reactors must never be offline simultaneously");
            (c, d)
        };

        // 1. Search on C (300 K, out of combat, both fueled): stays on C.
        (c_on, d_on) = tick(c_on, d_on, 5_000.0, 1_000.0, 300.0, false, false);
        assert_eq!((c_on, d_on), (true, false));

        // 2. Fight + heat curve (480 K, guns on): 2-step handoff C -> D.
        (c_on, d_on) = tick(c_on, d_on, 4_500.0, 1_000.0, 480.0, true, true);
        assert_eq!((c_on, d_on), (true, true));
        (c_on, d_on) = tick(c_on, d_on, 4_500.0, 950.0, 490.0, true, true);
        assert_eq!((c_on, d_on), (false, true));

        // 3. Cooled to 350 K, out of combat: 2-step handoff D -> C.
        (c_on, d_on) = tick(c_on, d_on, 4_500.0, 800.0, 350.0, false, false);
        assert_eq!((c_on, d_on), (true, true));
        (c_on, d_on) = tick(c_on, d_on, 4_500.0, 800.0, 340.0, false, false);
        assert_eq!((c_on, d_on), (true, false));

        // 4. C bay runs dry (100 kg < 180 kg) while cool: 2-step failover C -> D.
        (c_on, d_on) = tick(c_on, d_on, 100.0, 800.0, 310.0, false, false);
        assert_eq!((c_on, d_on), (true, true));
        (c_on, d_on) = tick(c_on, d_on, 90.0, 790.0, 310.0, false, false);
        assert_eq!((c_on, d_on), (false, true));
    }
}
