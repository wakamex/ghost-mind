//! Railgun Slug floor (`[slugs]` in `overlay.toml`) and automatic parked printing on a full
//! `Printer` (`r287` Hypervelocity Projectile / Railgun Slug, fed by `r73` Oxidiser, `r71`
//! Propellant Grain, `r57` Round Charge (Slug), `r69` Structural Plate, and `r72` Projectile).
//!
//! Slugs require a full `Printer` (`r287`, `r57`, and `r72` do not run on an `Emergency Printer`).
//! When total Railgun Slugs aboard (loaded in weapons plus spare in cargo) fall below `min_slugs`,
//! the daemon reports `slugs_low` (decision, hook, operator stderr, and comms news) with whether
//! the ship can print more or why it cannot (for example Emergency Printer only, offline Printer,
//! or missing inputs), and when parked with an online full `Printer` and full-batch inputs aboard
//! it prints the chain automatically until at or above the floor.
//!
//! Mission crafts on the full `Printer` always take precedence (priority `u8::MAX` here), pending
//! mission craft inputs stay untouched, and fuel-critical feedstocks are never consumed for slugs
//! while fuel is below its bingo or pre-emptive threshold.

use crate::arbiter::{ArbiterState, CommandProposal, IndustryJobState, IndustrySlot, ShipCommand};
use crate::fuel::{
    ELECTROLYSIS_TYPES, FuelHeadroom, OXIDISER_ELECTROLYSIS_KG_PER_RUN, OXIDISER_MAX_RUNS_PER_JOB,
    OXIDISER_OUTPUT_UNITS_PER_RUN, RECIPE_OXIDISER_ID,
};
use crate::fuel_print::{
    RecipeCache, cargo_without_mission_inputs, mission_owns_slot, pending_craft_orders,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

/// Goal ID for daemon-owned full-Printer Railgun Slug synthesis orders.
pub(crate) const SLUG_PRINT: &str = "P1:slug_print";

/// Canonical item type ID and name for Railgun Slugs.
pub const RAILGUN_SLUG_TYPE_ID: u64 = 98687;
pub const RAILGUN_SLUG_NAME: &str = "Railgun Slug";

/// Recipe IDs in the Railgun Slug production chain.
pub const RECIPE_RAILGUN_SLUG_ID: u64 = 287;
pub const RECIPE_ROUND_CHARGE_SLUG_ID: u64 = 57;
pub const RECIPE_PROJECTILE_ID: u64 = 72;
pub const RECIPE_PROPELLANT_GRAIN_ID: u64 = 71;
pub const RECIPE_STRUCTURAL_PLATE_ID: u64 = 69;

/// Per-run inputs and outputs for one run of `r287` (50 Railgun Slugs).
pub const SLUGS_PER_R287_RUN: u32 = 50;
const R287_MAX_RUNS_PER_JOB: u32 = 5;
const R287_ROUND_CHARGE_KG_PER_RUN: f64 = 11_167.0;
const R287_PLATES_PER_RUN: f64 = 942.0;
const R287_PROJECTILES_PER_RUN: f64 = 53.0;

/// Per-run inputs and outputs for intermediate slug recipes.
const R57_PROPELLANT_PER_RUN: f64 = 133.0;
const R57_OUTPUT_KG_PER_RUN: f64 = 11_305.0;
const R72_OUTPUT_PER_RUN: f64 = 2.0;
const R72_MAX_RUNS_PER_JOB: u32 = 27;
const R69_OUTPUT_PER_RUN: f64 = 150.0;
const R69_MAX_RUNS_PER_JOB: u32 = 7;
const R71_OXIDISER_PER_RUN: f64 = 77.0;
const R71_OUTPUT_PER_RUN: f64 = 10.0;
const R71_MAX_RUNS_PER_JOB: u32 = 14;

/// Intermediate item type IDs and canonical names.
const ROUND_CHARGE_SLUG_TYPE_ID: u64 = 98202;
const ROUND_CHARGE_SLUG_NAME: &str = "Round Charge (Slug)";
const STRUCTURAL_PLATE_TYPE_ID: u64 = 98214;
const STRUCTURAL_PLATE_NAME: &str = "Structural Plate";
const PROJECTILE_TYPE_ID: u64 = 98218;
const PROJECTILE_NAME: &str = "Projectile";
const PROPELLANT_GRAIN_TYPE_ID: u64 = 98217;
const PROPELLANT_GRAIN_NAME: &str = "Propellant Grain";
const OXIDISER_TYPE_ID: u64 = 98215;
const OXIDISER_NAME: &str = "Oxidiser";

/// Volume-scaled per-run metal requirements `(type_id, name, r69_kg_per_run, r72_kg_per_run)`.
/// Ordered from lowest-value common structural metals to rarest so feasibility checks preserve rare metals last.
const HEAVY_METALS: &[(u64, &str, f64, f64)] = &[
    (96710, "Nickel-iron", 1_367.0, 1_053.0),
    (96703, "Copper", 1_543.0, 1_189.0),
    (96716, "Tetrataenite", 1_427.0, 1_100.0),
    (96705, "Platinoids", 3_670.0, 2_828.0),
];

/// Non-metal reinforcement fillers for `r69` Structural Plate Slot 1 `(type_id, name, kg_per_run)`.
const MINERAL_FILLERS: &[(u64, &str, f64)] = &[
    (96713, "Silica", 151.0),
    (96704, "Feldspar", 151.0),
    (97996, "Pyroxene", 185.0),
    (96711, "Olivine", 210.0),
    (97997, "Magnetite", 210.0),
    (96706, "Ilmenite", 210.0),
    (96702, "Chromite-spinel", 210.0),
    (96712, "Schreibersite", 210.0),
    (96715, "Silicon carbide", 210.0),
];

/// Light-material fuel carriers for `r71` Propellant Grain Slot 0 `(type_id, name, kg_per_run)`.
/// Carbon is listed first so when both Carbon and Organics are aboard, Carbon is preferred to spare Organics for fuel.
const LIGHT_PROPELLANT_MATERIALS: &[(u64, &str, f64)] = &[
    (96700, "Carbon", 530.0),
    (96697, "Organics", 257.0),
];

/// Local pilot Railgun Slug floor policy configured under `[slugs]` in `overlay.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SlugPolicy {
    /// Minimum Railgun Slugs aboard (loaded in weapons plus spare in cargo).
    /// `None` or `Some(0)` disables the floor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_slugs: Option<u32>,
    /// Materials that background slug printing must leave untouched (for example `["Platinoids", "Tetrataenite"]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keep: Vec<String>,
}

impl SlugPolicy {
    pub fn effective_min_slugs(&self) -> Option<u32> {
        self.min_slugs.filter(|&n| n > 0)
    }
}

/// Live Railgun Slug inventory split across loaded weapons and spare cargo.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlugCount {
    pub loaded: u32,
    pub spare: u32,
    pub total: u32,
}

/// Status and optional order produced by [`slug_printing`].
#[derive(Debug, Clone)]
pub(crate) struct SlugDecision {
    pub can_print: bool,
    pub state: &'static str,
    pub reason: String,
    pub missing: Vec<String>,
    pub order: Option<CommandProposal>,
}

pub(crate) fn is_slug_recipe(recipe_id: u64) -> bool {
    matches!(
        recipe_id,
        RECIPE_RAILGUN_SLUG_ID
            | RECIPE_ROUND_CHARGE_SLUG_ID
            | RECIPE_PROJECTILE_ID
            | RECIPE_PROPELLANT_GRAIN_ID
            | RECIPE_STRUCTURAL_PLATE_ID
            | RECIPE_OXIDISER_ID
    )
}

fn is_railgun_slug(entry: &Value) -> bool {
    entry["type_id"].as_u64() == Some(RAILGUN_SLUG_TYPE_ID)
        || entry["type_name"]
            .as_str()
            .is_some_and(|name| name.eq_ignore_ascii_case(RAILGUN_SLUG_NAME))
}

/// Counts Railgun Slugs loaded in fitted weapons (`list_modules`) plus spare in cargo (`list_cargo`).
/// Works whether weapons are online or offline.
pub fn count_slugs_aboard(modules: Option<&Value>, cargo: &Value) -> SlugCount {
    let loaded_f: f64 = modules
        .and_then(|m| m["modules"].as_array())
        .into_iter()
        .flatten()
        .filter_map(|m| m.get("charge"))
        .filter(|charge| is_railgun_slug(charge))
        .filter_map(|charge| charge["quantity"].as_f64())
        .filter(|qty| qty.is_finite() && *qty > 0.0)
        .sum();
    let spare_f: f64 = cargo["items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|item| is_railgun_slug(item))
        .filter_map(|item| item["quantity"].as_f64())
        .filter(|qty| qty.is_finite() && *qty > 0.0)
        .sum();
    let loaded = loaded_f.floor().max(0.0) as u32;
    let spare = spare_f.floor().max(0.0) as u32;
    SlugCount { loaded, spare, total: loaded.saturating_add(spare) }
}

fn own_booked_slug_recipe(
    state: &ArbiterState,
    slots: &HashMap<String, IndustrySlot>,
    machine_key: &str,
    slot: &IndustrySlot,
) -> Option<u64> {
    if mission_owns_slot(state, slots, slot)
        || state.active_job_owners.get(machine_key).is_some_and(|owner| owner != SLUG_PRINT)
    {
        return None;
    }
    let booked = state.active_jobs.get(machine_key).copied().filter(|id| is_slug_recipe(*id))?;
    (slot.recipe_id == Some(booked)).then_some(booked)
}

enum PrinterStatus<'a> {
    Available { machine_key: &'a str, slot: &'a IndustrySlot },
    Offline,
    EmergencyOnly,
    Missing,
}

fn full_printer_status<'a>(
    state: &ArbiterState,
    slots: &'a HashMap<String, IndustrySlot>,
) -> PrinterStatus<'a> {
    let mut by_id: Vec<(&'a str, &'a IndustrySlot)> = slots
        .iter()
        .filter(|(k, _)| k.starts_with("id:"))
        .map(|(k, v)| (k.as_str(), v))
        .collect();
    by_id.sort_by_key(|(k, _)| *k);

    let full_online: Vec<(&str, &IndustrySlot)> = by_id
        .iter()
        .copied()
        .filter(|(_, s)| s.type_name.eq_ignore_ascii_case("Printer") && s.online)
        .collect();
    if !full_online.is_empty() {
        // Prefer a Printer with our own Ready job to collect promptly, then our own Running job, then an Idle one.
        let picked = full_online
            .iter()
            .copied()
            .find(|(k, s)| s.state == IndustryJobState::Ready && own_booked_slug_recipe(state, slots, k, s).is_some())
            .or_else(|| {
                full_online
                    .iter()
                    .copied()
                    .find(|(k, s)| s.state == IndustryJobState::Running && own_booked_slug_recipe(state, slots, k, s).is_some())
            })
            .or_else(|| full_online.iter().copied().find(|(_, s)| s.state == IndustryJobState::Idle))
            .unwrap_or(full_online[0]);
        return PrinterStatus::Available { machine_key: picked.0, slot: picked.1 };
    }
    if by_id.iter().any(|(_, s)| s.type_name.eq_ignore_ascii_case("Printer")) {
        return PrinterStatus::Offline;
    }
    if by_id.iter().any(|(_, s)| s.type_name.eq_ignore_ascii_case("Emergency Printer")) {
        return PrinterStatus::EmergencyOnly;
    }
    PrinterStatus::Missing
}

/// Whether a slug print started by the daemon is still running or ready in a full `Printer`.
pub(crate) fn is_own_slug_print(state: &ArbiterState, slots: &HashMap<String, IndustrySlot>) -> bool {
    slots.iter().any(|(key, slot)| {
        key.starts_with("id:")
            && slot.type_name.eq_ignore_ascii_case("Printer")
            && slot.state != IndustryJobState::Idle
            && own_booked_slug_recipe(state, slots, key, slot).is_some()
    })
}

fn qty_of(cargo: &Value, type_id: u64, name: &str) -> f64 {
    cargo["items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|item| {
            item["type_id"].as_u64() == Some(type_id)
                || item["type_name"].as_str().is_some_and(|n| n.eq_ignore_ascii_case(name))
        })
        .filter_map(|item| item["quantity"].as_f64())
        .filter(|qty| qty.is_finite() && *qty > 0.0)
        .sum()
}

fn is_kept_material(keep: &[String], name: &str) -> bool {
    keep.iter().any(|k| k.trim().eq_ignore_ascii_case(name))
}

/// Evaluates whether a ready own slug job can be collected right now (even if slugs are already at or above floor).
pub(crate) fn collect_own_slug_job(
    state: &ArbiterState,
    slots: &HashMap<String, IndustrySlot>,
) -> Option<CommandProposal> {
    let PrinterStatus::Available { machine_key, slot } = full_printer_status(state, slots) else {
        return None;
    };
    if slot.state != IndustryJobState::Ready {
        return None;
    }
    let recipe_id = own_booked_slug_recipe(state, slots, machine_key, slot)?;
    Some(CommandProposal {
        priority: u8::MAX,
        goal_id: SLUG_PRINT.into(),
        resource: slot.resource(),
        command: ShipCommand::CollectCraft {
            machine_key: machine_key.to_owned(),
            recipe_id,
            fit: false,
            collect_mode: crate::arbiter::CollectMode::Standard,
        },
        reason: format!("collect Railgun Slug chain print (recipe {recipe_id})"),
    })
}

/// Evaluates slug status and proposes the next full-`Printer` collect or start order when slugs are
/// below `min_slugs`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn slug_printing(
    state: &ArbiterState,
    slots: &HashMap<String, IndustrySlot>,
    cargo: &Value,
    count: SlugCount,
    min_slugs: u32,
    policy: &SlugPolicy,
    headroom: Option<&FuelHeadroom>,
    recipes: &RecipeCache,
    parked: bool,
) -> SlugDecision {
    let prefix = format!(
        "{} slugs aboard ({} loaded, {} spare) < floor {min_slugs}",
        count.total, count.loaded, count.spare
    );

    let (machine_key, slot) = match full_printer_status(state, slots) {
        PrinterStatus::Available { machine_key, slot } => (machine_key, slot),
        PrinterStatus::Offline => {
            return SlugDecision {
                can_print: false,
                state: "printer_offline",
                reason: format!("{prefix}; cannot print: full Printer is offline"),
                missing: Vec::new(),
                order: None,
            };
        }
        PrinterStatus::EmergencyOnly => {
            return SlugDecision {
                can_print: false,
                state: "no_full_printer",
                reason: format!(
                    "{prefix}; cannot print: only Emergency Printer fitted (Railgun Slugs r287 require a full Printer)"
                ),
                missing: Vec::new(),
                order: None,
            };
        }
        PrinterStatus::Missing => {
            return SlugDecision {
                can_print: false,
                state: "no_full_printer",
                reason: format!(
                    "{prefix}; cannot print: no full Printer fitted (Railgun Slugs r287 require a full Printer)"
                ),
                missing: Vec::new(),
                order: None,
            };
        }
    };

    // 1. Collect our own finished job promptly (even if we are not parked right now).
    if slot.state == IndustryJobState::Ready {
        if let Some(recipe_id) = own_booked_slug_recipe(state, slots, machine_key, slot) {
            return SlugDecision {
                can_print: true,
                state: "printing",
                reason: format!("{prefix}; collecting Railgun Slug chain job (recipe {recipe_id})"),
                missing: Vec::new(),
                order: Some(CommandProposal {
                    priority: u8::MAX,
                    goal_id: SLUG_PRINT.into(),
                    resource: slot.resource(),
                    command: ShipCommand::CollectCraft {
                        machine_key: machine_key.to_owned(),
                        recipe_id,
                        fit: false,
                        collect_mode: crate::arbiter::CollectMode::Standard,
                    },
                    reason: format!("collect Railgun Slug chain print (recipe {recipe_id})"),
                }),
            };
        }
        return SlugDecision {
            can_print: true,
            state: "printer_busy",
            reason: format!("{prefix}; full Printer has another finished job waiting"),
            missing: Vec::new(),
            order: None,
        };
    }

    if slot.state == IndustryJobState::Running {
        let own = own_booked_slug_recipe(state, slots, machine_key, slot);
        let (state_label, detail) = match own {
            Some(rid) => ("printing", format!("printing Railgun Slug chain on Printer (recipe {rid})")),
            None => ("printer_busy", "full Printer is busy with another job".to_owned()),
        };
        return SlugDecision {
            can_print: true,
            state: state_label,
            reason: format!("{prefix}; {detail}"),
            missing: Vec::new(),
            order: None,
        };
    }

    // 2. Idle full Printer: compute usable cargo (excluding pending mission craft inputs).
    let pending = pending_craft_orders(state);
    let usable_cargo = if pending.is_empty() {
        cargo.clone()
    } else if let Some(trimmed) = cargo_without_mission_inputs(cargo, &pending, slots, recipes) {
        trimmed
    } else {
        return SlugDecision {
            can_print: true,
            state: "printer_busy",
            reason: format!("{prefix}; waiting for pending mission craft recipes before starting slug print"),
            missing: Vec::new(),
            order: None,
        };
    };

    let deficit_slugs = min_slugs.saturating_sub(count.total);
    let wanted_r287 = deficit_slugs.div_ceil(SLUGS_PER_R287_RUN).clamp(1, R287_MAX_RUNS_PER_JOB);

    let round_charge_kg = qty_of(&usable_cargo, ROUND_CHARGE_SLUG_TYPE_ID, ROUND_CHARGE_SLUG_NAME);
    let plates = qty_of(&usable_cargo, STRUCTURAL_PLATE_TYPE_ID, STRUCTURAL_PLATE_NAME);
    let projectiles = qty_of(&usable_cargo, PROJECTILE_TYPE_ID, PROJECTILE_NAME);
    let propellant_grain = qty_of(&usable_cargo, PROPELLANT_GRAIN_TYPE_ID, PROPELLANT_GRAIN_NAME);
    let oxidiser = qty_of(&usable_cargo, OXIDISER_TYPE_ID, OXIDISER_NAME);

    // 3. Direct r287 if all three intermediates are already aboard.
    let direct_r287 = ((round_charge_kg / R287_ROUND_CHARGE_KG_PER_RUN).floor().max(0.0) as u32)
        .min((plates / R287_PLATES_PER_RUN).floor().max(0.0) as u32)
        .min((projectiles / R287_PROJECTILES_PER_RUN).floor().max(0.0) as u32);
    if direct_r287 >= 1 {
        let runs = direct_r287.min(wanted_r287).min(R287_MAX_RUNS_PER_JOB);
        if !parked {
            return SlugDecision {
                can_print: true,
                state: "not_parked",
                reason: format!("{prefix}; ready to print r287 x{runs} once parked"),
                missing: Vec::new(),
                order: None,
            };
        }
        return SlugDecision {
            can_print: true,
            state: "printing",
            reason: format!("{prefix}; printing Railgun Slugs r287 x{runs} on Printer"),
            missing: Vec::new(),
            order: Some(start_order(
                slot,
                machine_key,
                RECIPE_RAILGUN_SLUG_ID,
                runs,
                Vec::new(),
                format!("slug floor print r287 x{runs} ({prefix})"),
            )),
        };
    }

    // 4. Otherwise verify full-batch feasibility for at least 1 run of r287 (50 slugs) before burning raw inputs.
    let need_r57 = u32::from(round_charge_kg < R287_ROUND_CHARGE_KG_PER_RUN);
    let need_r71 = if need_r57 > 0 {
        ((R57_PROPELLANT_PER_RUN - propellant_grain).max(0.0) / R71_OUTPUT_PER_RUN).ceil() as u32
    } else {
        0
    };
    let need_r73 = if need_r71 > 0 {
        ((f64::from(need_r71) * R71_OXIDISER_PER_RUN - oxidiser).max(0.0) / OXIDISER_OUTPUT_UNITS_PER_RUN).ceil()
            as u32
    } else {
        0
    };
    let need_r69 = ((R287_PLATES_PER_RUN - plates).max(0.0) / R69_OUTPUT_PER_RUN).ceil() as u32;
    let need_r72 = ((R287_PROJECTILES_PER_RUN - projectiles).max(0.0) / R72_OUTPUT_PER_RUN).ceil() as u32;

    let mut missing = Vec::new();

    // 4a. Check light propellant material (Carbon / Organics) for r71.
    let mut r71_by_mat: Vec<(&'static str, u32)> = Vec::new();
    if need_r71 > 0 {
        let mut total_r71_light = 0u32;
        for &(tid, name, per_run) in LIGHT_PROPELLANT_MATERIALS {
            if is_kept_material(&policy.keep, name) {
                continue;
            }
            let runs = (qty_of(&usable_cargo, tid, name) / per_run).floor().max(0.0) as u32;
            if runs > 0 {
                r71_by_mat.push((name, runs));
                total_r71_light = total_r71_light.saturating_add(runs);
            }
        }
        if total_r71_light < need_r71 {
            missing.push(format!(
                "Organics or Carbon for r71 Propellant Grain (need {need_r71} runs, have {total_r71_light})"
            ));
        }
    }

    // 4b. Check electrolysis carriers (Water / Carbon Dioxide / Magnetite) for r73.
    let mut max_r73_single = 0u32;
    if need_r73 > 0 {
        let mut total_r73 = 0u32;
        for &(tid, name) in ELECTROLYSIS_TYPES {
            if is_kept_material(&policy.keep, name) {
                continue;
            }
            let runs = (qty_of(&usable_cargo, tid, name) / OXIDISER_ELECTROLYSIS_KG_PER_RUN)
                .floor()
                .max(0.0) as u32;
            max_r73_single = max_r73_single.max(runs);
            total_r73 = total_r73.saturating_add(runs);
        }
        if total_r73 < need_r73 {
            missing.push(format!(
                "Water/Carbon Dioxide/Magnetite for r73 Oxidiser (need {need_r73} runs, have {total_r73})"
            ));
        }
    }

    // 4c. Check shared metal pool for r69 Structural Plate + r72 Projectile, plus Slot-1 filler for r69.
    let mut metal_rem: BTreeMap<&'static str, (f64, f64, f64)> = BTreeMap::new();
    for &(tid, name, r69_kg, r72_kg) in HEAVY_METALS {
        if is_kept_material(&policy.keep, name) {
            continue;
        }
        let qty = qty_of(&usable_cargo, tid, name);
        if qty > 0.0 {
            metal_rem.insert(name, (qty, r69_kg, r72_kg));
        }
    }
    let mut filler_mineral_runs = 0u32;
    let mut max_filler_mineral_single = 0u32;
    if need_r69 > 0 {
        for &(tid, name, kg_per_run) in MINERAL_FILLERS {
            if is_kept_material(&policy.keep, name) {
                continue;
            }
            let runs = (qty_of(&usable_cargo, tid, name) / kg_per_run).floor().max(0.0) as u32;
            max_filler_mineral_single = max_filler_mineral_single.max(runs);
            filler_mineral_runs = filler_mineral_runs.saturating_add(runs);
        }
    }

    let mut max_r69_single = 0u32;
    let mut max_filler_metal_single = 0u32;
    if need_r69 > 0 {
        let mut rem_r69 = need_r69;
        let mut r69_possible = 0u32;
        let mut slot0_runs: BTreeMap<&'static str, u32> = BTreeMap::new();
        for &(_, name, r69_kg, _) in HEAVY_METALS {
            let Some((qty, _, _)) = metal_rem.get_mut(name) else { continue };
            let runs = (*qty / r69_kg).floor().max(0.0) as u32;
            max_r69_single = max_r69_single.max(runs);
            let take = runs.min(rem_r69);
            *qty = (*qty - f64::from(take) * r69_kg).max(0.0);
            rem_r69 -= take;
            r69_possible += runs;
            if take > 0 {
                slot0_runs.insert(name, take);
            }
        }
        if rem_r69 > 0 {
            missing.push(format!(
                "metal (Nickel-iron/Copper) for r69 Structural Plate (need {need_r69} runs, have {r69_possible})"
            ));
        }
        // If non-metal mineral filler does not cover need_r69, check whether other metals cover the rest.
        // A metal cannot fill both Slot 0 and Slot 1 of the same r69 run, so each metal can only supply
        // filler for runs whose Slot 0 came from a different metal.
        if filler_mineral_runs < need_r69 {
            let mut rem = need_r69 - filler_mineral_runs;
            let mut metal_filler_runs = 0u32;
            for (&name, (qty, _, _)) in &mut metal_rem {
                let other_slot0 = need_r69.saturating_sub(slot0_runs.get(name).copied().unwrap_or(0));
                let possible = ((*qty / 210.0).floor().max(0.0) as u32).min(other_slot0);
                max_filler_metal_single = max_filler_metal_single.max(possible);
                let take = possible.min(rem);
                *qty = (*qty - f64::from(take) * 210.0).max(0.0);
                rem -= take;
                metal_filler_runs += possible;
            }
            if filler_mineral_runs + metal_filler_runs < need_r69 {
                missing.push(format!(
                    "filler (Silica/Feldspar/rock) for r69 Structural Plate (need {need_r69} runs, have {})",
                    filler_mineral_runs + metal_filler_runs
                ));
            }
        }
    }

    let mut max_r72_single = 0u32;
    if need_r72 > 0 {
        let mut total_r72 = 0u32;
        for &(qty, _, r72_kg) in metal_rem.values() {
            let runs = (qty / r72_kg).floor().max(0.0) as u32;
            max_r72_single = max_r72_single.max(runs);
            total_r72 = total_r72.saturating_add(runs);
        }
        // Also compute single-job cap from raw unallocated cargo so r72 starts cleanly when r69 is already done.
        if need_r69 == 0 {
            max_r72_single = HEAVY_METALS
                .iter()
                .filter(|(_, name, _, _)| !is_kept_material(&policy.keep, name))
                .map(|&(tid, name, _, r72_kg)| (qty_of(&usable_cargo, tid, name) / r72_kg).floor().max(0.0) as u32)
                .max()
                .unwrap_or(0);
        }
        if total_r72 < need_r72 {
            missing.push(format!(
                "metal (Nickel-iron/Copper) for r72 Projectile (need {need_r72} runs, have {total_r72})"
            ));
        }
    }

    if !missing.is_empty() {
        return SlugDecision {
            can_print: false,
            state: "missing_inputs",
            reason: format!(
                "{prefix}; cannot print 50 slugs (r287): missing {}",
                missing.join("; ")
            ),
            missing,
            order: None,
        };
    }

    // 5. All materials for at least 1 run of r287 (50 slugs) are aboard.
    if !parked {
        return SlugDecision {
            can_print: true,
            state: "not_parked",
            reason: format!("{prefix}; inputs aboard for 50 slugs, will print on Printer once parked"),
            missing: Vec::new(),
            order: None,
        };
    }

    let fuel_short = headroom.is_some_and(|h| h.below_bingo || h.below_preemptive_threshold);

    // Pick the next job to start on the full Printer.
    // Prefer r69 / r72 / r57 if fuel is currently short so we never starve D-Fuel / Oxidiser feedstocks.
    if need_r73 > 0 && !fuel_short {
        let runs = need_r73.min(max_r73_single.max(1)).min(OXIDISER_MAX_RUNS_PER_JOB);
        let mut keep = policy.keep.clone();
        // Exclude Salts whenever present in cargo: some Salts stacks are refused by r73 depending on source ore.
        if qty_of(&usable_cargo, 97999, "Salts") > 0.0 && !is_kept_material(&keep, "Salts") {
            keep.push("Salts".to_owned());
        }
        return SlugDecision {
            can_print: true,
            state: "printing",
            reason: format!("{prefix}; printing r73 Oxidiser x{runs} for Railgun Slugs"),
            missing: Vec::new(),
            order: Some(start_order(
                slot,
                machine_key,
                RECIPE_OXIDISER_ID,
                runs,
                keep,
                format!("slug chain r73 Oxidiser x{runs} ({prefix})"),
            )),
        };
    }

    if need_r71 > 0 && need_r73 == 0 && !fuel_short {
        let ox_cap = (oxidiser / R71_OXIDISER_PER_RUN).floor().max(0.0) as u32;
        if ox_cap >= 1 {
            // Prefer Carbon when both Carbon and Organics are aboard so Organics stays available for D-Fuel.
            let carbon_runs = r71_by_mat.iter().find(|(n, _)| *n == "Carbon").map(|(_, r)| *r).unwrap_or(0);
            let organics_present = qty_of(&usable_cargo, 96697, "Organics") > 0.0;
            let mut keep = policy.keep.clone();
            let chosen_runs = if carbon_runs >= 1 {
                if organics_present && !is_kept_material(&keep, "Organics") {
                    keep.push("Organics".to_owned());
                }
                carbon_runs
            } else {
                r71_by_mat.iter().map(|(_, r)| *r).max().unwrap_or(1)
            };
            let runs = need_r71.min(chosen_runs).min(ox_cap).min(R71_MAX_RUNS_PER_JOB);
            return SlugDecision {
                can_print: true,
                state: "printing",
                reason: format!("{prefix}; printing r71 Propellant Grain x{runs} for Railgun Slugs"),
                missing: Vec::new(),
                order: Some(start_order(
                    slot,
                    machine_key,
                    RECIPE_PROPELLANT_GRAIN_ID,
                    runs,
                    keep,
                    format!("slug chain r71 Propellant Grain x{runs} ({prefix})"),
                )),
            };
        }
    }

    if need_r57 > 0 && need_r71 == 0 {
        let runs = ((propellant_grain / R57_PROPELLANT_PER_RUN).floor().max(0.0) as u32)
            .min(need_r57)
            .max(1);
        let _ = R57_OUTPUT_KG_PER_RUN;
        return SlugDecision {
            can_print: true,
            state: "printing",
            reason: format!("{prefix}; printing r57 Round Charge (Slug) x{runs} for Railgun Slugs"),
            missing: Vec::new(),
            order: Some(start_order(
                slot,
                machine_key,
                RECIPE_ROUND_CHARGE_SLUG_ID,
                runs,
                Vec::new(),
                format!("slug chain r57 Round Charge (Slug) x{runs} ({prefix})"),
            )),
        };
    }

    if need_r69 > 0 {
        let filler_cap = max_filler_mineral_single.max(max_filler_metal_single).max(1);
        let runs = need_r69.min(max_r69_single.max(1)).min(filler_cap).min(R69_MAX_RUNS_PER_JOB);
        return SlugDecision {
            can_print: true,
            state: "printing",
            reason: format!("{prefix}; printing r69 Structural Plate x{runs} for Railgun Slugs"),
            missing: Vec::new(),
            order: Some(start_order(
                slot,
                machine_key,
                RECIPE_STRUCTURAL_PLATE_ID,
                runs,
                policy.keep.clone(),
                format!("slug chain r69 Structural Plate x{runs} ({prefix})"),
            )),
        };
    }

    if need_r72 > 0 {
        let runs = need_r72.min(max_r72_single.max(1)).min(R72_MAX_RUNS_PER_JOB);
        return SlugDecision {
            can_print: true,
            state: "printing",
            reason: format!("{prefix}; printing r72 Projectile x{runs} for Railgun Slugs"),
            missing: Vec::new(),
            order: Some(start_order(
                slot,
                machine_key,
                RECIPE_PROJECTILE_ID,
                runs,
                policy.keep.clone(),
                format!("slug chain r72 Projectile x{runs} ({prefix})"),
            )),
        };
    }

    // Only fuel-dependent steps (r73 / r71) remain and fuel is currently below threshold.
    SlugDecision {
        can_print: true,
        state: "fuel_low_hold",
        reason: format!("{prefix}; holding r71/r73 slug feedstocks while fuel is below threshold"),
        missing: Vec::new(),
        order: None,
    }
}

fn start_order(
    slot: &IndustrySlot,
    machine_key: &str,
    recipe_id: u64,
    runs: u32,
    keep: Vec<String>,
    reason: String,
) -> CommandProposal {
    CommandProposal {
        priority: u8::MAX,
        goal_id: SLUG_PRINT.into(),
        resource: slot.resource(),
        command: ShipCommand::StartCraft {
            machine_key: machine_key.to_owned(),
            recipe_id,
            runs,
            keep,
            exact_runs: false,
        },
        reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arbiter::parse_industry_slots;
    use crate::arbiter::tests::goal_of;
    use crate::fuel::compute_fuel_headroom;
    use crate::fuel_print::cargo_material_set;
    use serde_json::json;

    fn full_printer(job: Value, online: bool) -> HashMap<String, IndustrySlot> {
        parse_industry_slots(&json!({
            "modules": [{"module_id": 44, "name": "Printer", "online": online, "job": job}]
        }))
    }

    fn emergency_only() -> HashMap<String, IndustrySlot> {
        parse_industry_slots(&json!({
            "modules": [{"module_id": 88, "name": "Emergency Printer", "online": true, "job": null}]
        }))
    }

    #[test]
    fn count_slugs_adds_loaded_offline_and_online_guns_plus_spare_cargo() {
        let modules = json!({"modules": [
            {"module_id": 1, "type_name": "Railgun", "online": false, "charge": {"type_id": 98687, "type_name": "Railgun Slug", "quantity": 4}},
            {"module_id": 2, "type_name": "Railgun", "online": true, "charge": {"type_id": 98687, "type_name": "Railgun Slug", "quantity": 12}},
            {"module_id": 3, "type_name": "Cutting Laser", "online": true, "charge": {"type_id": 83463, "type_name": "Recycled M-Lens", "quantity": 1}},
        ]});
        let cargo = json!({"items": [
            {"type_id": 98687, "type_name": "Railgun Slug", "quantity": 16},
            {"type_name": "Railgun Slug", "quantity": 10},
            {"type_name": "D-Fuel", "quantity": 500},
        ]});
        let c = count_slugs_aboard(Some(&modules), &cargo);
        assert_eq!(c, SlugCount { loaded: 16, spare: 26, total: 42 });
    }

    #[test]
    fn emergency_printer_only_or_offline_full_printer_reports_cannot_print_without_ordering() {
        let state = ArbiterState::default();
        let policy = SlugPolicy { min_slugs: Some(50), keep: Vec::new() };
        let recipes = RecipeCache::new();
        let cargo = json!({"items": []});
        let count = SlugCount { loaded: 8, spare: 16, total: 24 };

        let em = slug_printing(&state, &emergency_only(), &cargo, count, 50, &policy, None, &recipes, true);
        assert!(!em.can_print && em.state == "no_full_printer" && em.order.is_none());
        assert!(em.reason.contains("only Emergency Printer fitted"), "{}", em.reason);

        let off = slug_printing(&state, &full_printer(Value::Null, false), &cargo, count, 50, &policy, None, &recipes, true);
        assert!(!off.can_print && off.state == "printer_offline" && off.order.is_none());
        assert!(off.reason.contains("offline"), "{}", off.reason);

        let none = slug_printing(&state, &HashMap::new(), &cargo, count, 50, &policy, None, &recipes, true);
        assert!(!none.can_print && none.state == "no_full_printer" && none.order.is_none());
        assert!(none.reason.contains("no full Printer fitted"), "{}", none.reason);
    }

    #[test]
    fn slug_chain_steps_r73_r71_r57_r69_r72_r287_and_refuses_partial_dead_end_raws() {
        let slots = full_printer(Value::Null, true);
        let state = ArbiterState::default();
        let policy = SlugPolicy { min_slugs: Some(50), keep: Vec::new() };
        let recipes = RecipeCache::new();
        let count = SlugCount { loaded: 8, spare: 16, total: 24 };

        // 1. Only 10 t Nickel-iron (enough for r69, not enough for r69 + r72): refuses to burn partial raws!
        let partial = json!({"items": [
            {"type_name": "Nickel-iron", "quantity": 10_000.0},
            {"type_name": "Silica", "quantity": 2_000.0},
            {"type_name": "Organics", "quantity": 4_000.0},
            {"type_name": "Water", "quantity": 15_000.0},
        ]});
        let blocked = slug_printing(&state, &slots, &partial, count, 50, &policy, None, &recipes, true);
        assert!(!blocked.can_print && blocked.state == "missing_inputs" && blocked.order.is_none(), "{blocked:?}");
        assert!(blocked.missing.iter().any(|m| m.contains("r72")), "{:?}", blocked.missing);

        // 2. Full raw materials for 50 slugs: starts r73 first (capped at 5 runs).
        let full_raw = json!({"items": [
            {"type_name": "Nickel-iron", "quantity": 40_000.0},
            {"type_name": "Silica", "quantity": 2_000.0},
            {"type_name": "Organics", "quantity": 4_000.0},
            {"type_name": "Water", "quantity": 15_000.0},
        ]});
        let step1 = slug_printing(&state, &slots, &full_raw, count, 50, &policy, None, &recipes, true);
        assert!(step1.can_print && step1.state == "printing");
        assert!(matches!(
            step1.order.as_ref().unwrap().command,
            ShipCommand::StartCraft { recipe_id: 73, runs: 5, .. }
        ));

        // While not parked, does not start a job yet.
        let moving = slug_printing(&state, &slots, &full_raw, count, 50, &policy, None, &recipes, false);
        assert!(moving.can_print && moving.state == "not_parked" && moving.order.is_none());

        // 3. With Oxidiser ready + both Carbon and Organics aboard: runs r71 x14 and keeps Organics.
        let with_ox = json!({"items": [
            {"type_name": "Nickel-iron", "quantity": 40_000.0},
            {"type_name": "Silica", "quantity": 2_000.0},
            {"type_name": "Organics", "quantity": 4_000.0},
            {"type_name": "Carbon", "quantity": 8_000.0},
            {"type_name": "Oxidiser", "quantity": 1_100.0},
        ]});
        let step2 = slug_printing(&state, &slots, &with_ox, count, 50, &policy, None, &recipes, true);
        match &step2.order.as_ref().unwrap().command {
            ShipCommand::StartCraft { recipe_id: 71, runs: 14, keep, .. } => {
                assert!(keep.iter().any(|k| k == "Organics"), "must prefer Carbon over Organics: {keep:?}");
            }
            other => panic!("expected r71 x14, got {other:?}"),
        }

        // 4. With 133 Propellant Grain aboard: runs r57 x1.
        let with_pg = json!({"items": [
            {"type_name": "Nickel-iron", "quantity": 40_000.0},
            {"type_name": "Silica", "quantity": 2_000.0},
            {"type_name": "Propellant Grain", "quantity": 140.0},
        ]});
        let step3 = slug_printing(&state, &slots, &with_pg, count, 50, &policy, None, &recipes, true);
        assert!(matches!(step3.order.as_ref().unwrap().command, ShipCommand::StartCraft { recipe_id: 57, runs: 1, .. }));

        // 5. With Round Charge aboard: runs r69 x7.
        let with_rc = json!({"items": [
            {"type_name": "Nickel-iron", "quantity": 40_000.0},
            {"type_name": "Silica", "quantity": 2_000.0},
            {"type_name": "Round Charge (Slug)", "quantity": 11_305.0},
        ]});
        let step4 = slug_printing(&state, &slots, &with_rc, count, 50, &policy, None, &recipes, true);
        assert!(matches!(step4.order.as_ref().unwrap().command, ShipCommand::StartCraft { recipe_id: 69, runs: 7, .. }));

        // 6. With Round Charge + Plates aboard: runs r72 x27.
        let with_plates = json!({"items": [
            {"type_name": "Nickel-iron", "quantity": 30_000.0},
            {"type_name": "Round Charge (Slug)", "quantity": 11_305.0},
            {"type_name": "Structural Plate", "quantity": 1_050.0},
        ]});
        let step5 = slug_printing(&state, &slots, &with_plates, count, 50, &policy, None, &recipes, true);
        assert!(matches!(step5.order.as_ref().unwrap().command, ShipCommand::StartCraft { recipe_id: 72, runs: 27, .. }));

        // 7. With all three intermediates aboard: runs r287 x1 (or x2 when floor deficit needs 2).
        let ready = json!({"items": [
            {"type_name": "Round Charge (Slug)", "quantity": 22_610.0},
            {"type_name": "Structural Plate", "quantity": 2_100.0},
            {"type_name": "Projectile", "quantity": 108.0},
        ]});
        let step6 = slug_printing(&state, &slots, &ready, count, 50, &policy, None, &recipes, true);
        assert!(matches!(step6.order.as_ref().unwrap().command, ShipCommand::StartCraft { recipe_id: 287, runs: 1, .. }));
        let step6_two = slug_printing(&state, &slots, &ready, count, 100, &policy, None, &recipes, true);
        assert!(matches!(step6_two.order.as_ref().unwrap().command, ShipCommand::StartCraft { recipe_id: 287, runs: 2, .. }));
    }

    #[test]
    fn slug_printing_holds_fuel_feedstocks_when_fuel_short_and_protects_mission_inputs_and_foreign_jobs() {
        let slots = full_printer(Value::Null, true);
        let state = ArbiterState::default();
        let policy = SlugPolicy { min_slugs: Some(50), keep: vec!["Platinoids".into()] };
        let recipes = RecipeCache::new();
        let count = SlugCount { loaded: 0, spare: 10, total: 10 };

        // Low fuel holds r73/r71, so with plates/projectiles already done it holds instead of eating Water/Organics.
        let need_charge_only = json!({"items": [
            {"type_name": "Structural Plate", "quantity": 1_000.0},
            {"type_name": "Projectile", "quantity": 55.0},
            {"type_name": "Organics", "quantity": 4_000.0},
            {"type_name": "Water", "quantity": 15_000.0},
        ]});
        let low_hr = compute_fuel_headroom(100.0, Some(&need_charge_only), 170.0, 2, 200.0);
        assert!(low_hr.below_preemptive_threshold);
        let held = slug_printing(&state, &slots, &need_charge_only, count, 50, &policy, Some(&low_hr), &recipes, true);
        assert!(held.state == "fuel_low_hold" && held.order.is_none(), "{held:?}");

        // Foreign ready job on the full Printer is never collected by P1:slug_print.
        let ready_foreign = full_printer(json!({"recipe_id": 287, "state": "ready"}), true);
        assert!(collect_own_slug_job(&state, &ready_foreign).is_none());

        // Own booked job IS collected.
        let mut own = ArbiterState::default();
        own.active_jobs.insert("id:44".into(), 287);
        let collect = collect_own_slug_job(&own, &ready_foreign).unwrap();
        assert!(matches!(collect.command, ShipCommand::CollectCraft { recipe_id: 287, .. }));

        // Pending mission craft reserving Nickel-iron prevents slug print from consuming it.
        let craft_goal = goal_of(r#"[{"do": "craft", "module": "Printer", "recipe_id": 301, "runs": 20}]"#);
        let with_mission = ArbiterState { goals: vec![craft_goal], ..ArbiterState::default() };
        let cargo = json!({"items": [
            {"type_name": "Nickel-iron", "quantity": 30_000.0},
            {"type_name": "Round Charge (Slug)", "quantity": 11_305.0},
            {"type_name": "Structural Plate", "quantity": 1_050.0},
        ]});
        let mut cache = RecipeCache::new();
        cache.insert(
            ("44".into(), 301),
            (
                cargo_material_set(&cargo),
                json!({
                    "recipe_id": 301,
                    "inputs_per_run": [
                        {"name": "Metal", "per_run": 1_360.0, "stacks": [{"type_name": "Nickel-iron", "quantity": 30_000.0}]}
                    ]
                }),
            ),
        );
        // 30,000 - 27,200 = 2,800 kg left -> only 2 runs of r72, short of 27 -> refuses cleanly!
        let reserved = slug_printing(&with_mission, &slots, &cargo, count, 50, &policy, None, &cache, true);
        assert!(!reserved.can_print && reserved.state == "missing_inputs" && reserved.order.is_none(), "{reserved:?}");
    }

    #[test]
    fn r69_metal_filler_excludes_same_metal_r73_excludes_salts_and_ready_printer_wins_over_running() {
        let slots = full_printer(Value::Null, true);
        let state = ArbiterState::default();
        let recipes = RecipeCache::new();
        let count = SlugCount { loaded: 0, spare: 10, total: 10 };

        // 1. 50 t Nickel-iron + 10 kg Copper + 0 Silica: Nickel-iron cannot fill both Slot 0 and Slot 1 of r69,
        //    and 10 kg Copper is < 210 kg -> must report missing r69 filler instead of burning r73/r71/r57.
        let one_metal = json!({"items": [
            {"type_name": "Nickel-iron", "quantity": 50_000.0},
            {"type_name": "Copper", "quantity": 10.0},
            {"type_name": "Organics", "quantity": 4_000.0},
            {"type_name": "Water", "quantity": 15_000.0},
        ]});
        let blocked = slug_printing(
            &state,
            &slots,
            &one_metal,
            count,
            50,
            &SlugPolicy { min_slugs: Some(50), keep: Vec::new() },
            None,
            &recipes,
            true,
        );
        assert!(!blocked.can_print && blocked.state == "missing_inputs" && blocked.order.is_none(), "{blocked:?}");
        assert!(blocked.missing.iter().any(|m| m.contains("filler")), "{:?}", blocked.missing);

        // With 15 t Copper alongside 50 t Nickel-iron (and Round Charge done), Copper covers all 7 Slot-1 runs.
        let two_metals = json!({"items": [
            {"type_name": "Nickel-iron", "quantity": 50_000.0},
            {"type_name": "Copper", "quantity": 15_000.0},
            {"type_name": "Round Charge (Slug)", "quantity": 11_305.0},
        ]});
        let ok = slug_printing(
            &state,
            &slots,
            &two_metals,
            count,
            50,
            &SlugPolicy { min_slugs: Some(50), keep: Vec::new() },
            None,
            &recipes,
            true,
        );
        assert!(matches!(
            ok.order.as_ref().map(|o| &o.command),
            Some(ShipCommand::StartCraft { recipe_id: 69, runs: 7, .. })
        ));

        // 2. When Salts is in cargo alongside Water, r73 adds "Salts" to keep whether policy.keep is empty or not.
        let with_salts = json!({"items": [
            {"type_name": "Nickel-iron", "quantity": 40_000.0},
            {"type_name": "Silica", "quantity": 2_000.0},
            {"type_name": "Organics", "quantity": 4_000.0},
            {"type_name": "Water", "quantity": 15_000.0},
            {"type_name": "Salts", "quantity": 50_000.0},
        ]});
        for base_keep in [vec![], vec!["Platinoids".to_owned()]] {
            let policy = SlugPolicy { min_slugs: Some(50), keep: base_keep };
            let dec = slug_printing(&state, &slots, &with_salts, count, 50, &policy, None, &recipes, true);
            match &dec.order.as_ref().unwrap().command {
                ShipCommand::StartCraft { recipe_id: 73, keep, .. } => {
                    assert!(keep.iter().any(|k| k == "Salts"), "r73 must exclude Salts: {keep:?}");
                }
                other => panic!("expected r73 excluding Salts, got {other:?}"),
            }
        }

        // 3. With two full Printers (one Running our job, one Ready with our job), collect Ready immediately.
        let two_printers = parse_industry_slots(&json!({"modules": [
            {"module_id": 41, "name": "Printer", "online": true, "job": {"recipe_id": 72, "state": "running"}},
            {"module_id": 42, "name": "Printer", "online": true, "job": {"recipe_id": 69, "state": "ready"}},
        ]}));
        let mut own = ArbiterState::default();
        own.active_jobs.insert("id:41".into(), 72);
        own.active_jobs.insert("id:42".into(), 69);
        let collect = collect_own_slug_job(&own, &two_printers).expect("must collect Ready Printer 42 over Running 41");
        assert!(matches!(
            collect.command,
            ShipCommand::CollectCraft { ref machine_key, recipe_id: 69, .. } if machine_key == "id:42"
        ));
    }
}
