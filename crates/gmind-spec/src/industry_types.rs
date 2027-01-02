//! Shared industry machine slot types and lightweight module-ability JSON readers.

use crate::safety::SafetySnapshot;
use crate::step::ModuleTarget;
use gmind_client::GhostClient;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::time::Duration;

pub const FORMS_S: f64 = 18.6;
pub const RUN_S: f64 = 14.0;
pub const RUN_HP: f64 = 297.0;
pub const CHARGED: f64 = 0.9;
pub const CHARGES_MW: f64 = 3.4;
pub const SHOWS_WITHIN: Duration = Duration::from_secs(5);

pub fn shields(modules: &Value) -> impl Iterator<Item = &Value> {
    modules["modules"].as_array().into_iter().flatten().filter(|module| {
        let name = module["type_name"].as_str().or(module["name"].as_str());
        name.is_some_and(|name| name.contains("Displacement Shield"))
    })
}

pub fn shield_is_up(modules: &Value) -> bool {
    shields(modules).any(|shield| shield["active"] == true)
}

pub fn shield_is_cooling(modules: &Value) -> bool {
    shields(modules).any(|shield| shield["cooldown"] == true)
}

pub fn repair_units(modules: &Value) -> impl Iterator<Item = &Value> {
    modules["modules"].as_array().into_iter().flatten().filter(|module| {
        let name = module["type_name"].as_str().or(module["name"].as_str());
        name.is_some_and(|name| name.starts_with("Section Repair Unit"))
    })
}

fn repair_unit_with<'a>(abilities: &'a Value, usable: &str) -> Option<&'a Value> {
    let has_it = |unit: &&Value| {
        let mut abilities = unit["abilities"].as_array().into_iter().flatten();
        abilities.any(|ability| ability["ability"] == usable && ability["usable"] == true)
    };
    repair_units(abilities).find(has_it).map(|unit| &unit["module_id"])
}

pub fn running_repair_unit(abilities: &Value) -> Option<&Value> {
    repair_unit_with(abilities, "deactivate_effect")
}

pub fn repaired_in_s(snap: &SafetySnapshot) -> f64 {
    RUN_S + (CHARGED * snap.capacitor_capacity - snap.capacitor).max(0.0) / CHARGES_MW
}

pub fn just_inoculated(client: &mut impl GhostClient) -> bool {
    let last = client.kept().and_then(|kept| kept.inoculated);
    last.is_some_and(|at| at.elapsed() < SHOWS_WITHIN)
}

pub fn just_salved(client: &mut impl GhostClient) -> bool {
    let last = client.kept().and_then(|kept| kept.salved);
    last.is_some_and(|at| at.elapsed() < SHOWS_WITHIN)
}

/// Exclusive ship-local resource slot arbitrated on each tick.
/// At most one command may claim each slot per tick.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "slot", rename_all = "snake_case")]
pub enum ResourceSlot {
    /// Guided movement, Leap engagement, stopping, docking, undocking.
    HullMotion,
    /// Mining beams and cutting lasers.
    MinerOrWeapon,
    /// Cast drive plotting, committing, and aborting.
    CastSlot,
    /// One onboard printer or refinery, keyed by module ID.
    Printer { key: String },
    /// Cargo loot, take, deposit, or transfer operations.
    CargoTransfer,
    /// Ship power, thermal/psyche consumables, hull rename.
    ShipSystem,
    /// The unit that repairs the hull. An order to it is answered at once, so not even an escape keeps it back.
    RepairUnit,
}

impl ResourceSlot {
    /// Whether an order in this slot can take the ship somewhere. The steps that loot fly to what they take.
    pub fn moves_ship(&self) -> bool {
        matches!(self, Self::HullMotion | Self::CastSlot | Self::CargoTransfer)
    }
}

/// How `CollectCraft` handles a finished industry job on the machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollectMode {
    /// Internal background jobs (refine, slug/fuel print): normal `collect_output`; surface
    /// `CreationError_ConstructionDeliverOnly`.
    #[default]
    Standard,
    /// Bare `craft` or `finish_orders`: normal `collect_output`, and automatically run
    /// `deliver_section` onto a free port on `CreationError_ConstructionDeliverOnly`.
    DeliverSection,
    /// Followed by an explicit `deliver_section` or `jettison_section` step: on
    /// `CreationError_ConstructionDeliverOnly`, leave the finished Section in the builder and advance.
    HandoffSection,
    /// Followed by `install { from_module }` targeting the same machine: skip `collect_output`
    /// completely so direct installation runs from the builder without requiring cargo room.
    LeaveInMachine,
    /// `finish_orders { jettison_uncollectable: true }`: normal collect (with section auto-deliver),
    /// and if `collect_output` fails because the output exceeds every cargo container's capacity,
    /// call `jettison_industry_items` to unblock the printer.
    JettisonUncollectable,
}

/// Observed state of one onboard industry printer/refinery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndustryJobState {
    Idle,
    Running,
    Ready,
}

/// Live observed slot for one fitted printer/refinery.
#[derive(Debug, Clone, PartialEq)]
pub struct IndustrySlot {
    pub module_id: Value,
    pub type_name: String,
    pub state: IndustryJobState,
    /// Recipe of the job in the slot, if it holds one.
    pub recipe_id: Option<u64>,
    /// Whether it is a processor, which makes materials of ore and salvage, and online.
    pub is_refiner: bool,
    /// Whether the module is online (`false` only when the game explicitly reports `"online": false`).
    pub online: bool,
    /// Whether the job in the slot was started by this character (`false` only when the game
    /// explicitly reports `"started_by_you": false`).
    pub started_by_you: bool,
    /// First output product name from `job.makes[0].type_name`, if reported.
    pub job_product: Option<String>,
}

impl IndustrySlot {
    /// Whether this slot holds an active (running or ready) job started by another character.
    pub fn is_other_character_job(&self) -> bool {
        self.state != IndustryJobState::Idle && !self.started_by_you
    }

    /// What an order to this machine takes up, by whichever name it calls the machine.
    pub fn resource(&self) -> ResourceSlot {
        ResourceSlot::Printer { key: self.module_id.to_string() }
    }

    /// Stable canonical machine key (`id:<module_id>`) targeting this exact fitted machine.
    pub fn slot_key(&self) -> String {
        let id = self
            .module_id
            .as_u64()
            .map(|n| n.to_string())
            .or_else(|| self.module_id.as_str().map(str::to_owned))
            .unwrap_or_else(|| self.module_id.to_string());
        format!("id:{id}")
    }
}

/// The slot of a printer or refinery by its key, as [`ArbiterWorld::find_printer`] takes it.
///
/// For type-based keys (`"type:assembler"` or `"assembler"`), prefers exact case-insensitive
/// `type_name` matches before substring fallback (so `"Assembler"` never collides with
/// `"Emergency Assembler"`), and ranks matching slots online before offline, then `Idle` ->
/// own `Ready` -> own `Running` -> other-character `Running` -> other-character `Ready` with a
/// deterministic `module_id` tie-breaker so repeated `leave: true` crafts fan out cleanly across
/// multi-machine hulls and skip offline or blocked machines when another is available.
pub fn find_slot<'a>(slots: &'a HashMap<String, IndustrySlot>, machine_key: &str) -> Option<&'a IndustrySlot> {
    let lower = machine_key.to_ascii_lowercase();
    if !lower.starts_with("type:")
        && let Some(slot) = slots.get(machine_key)
    {
        return Some(slot);
    }
    if let Some(wanted_id) = lower.strip_prefix("id:") {
        return slots.values().find(|s| {
            s.module_id
                .as_u64()
                .map(|n| n.to_string())
                .or_else(|| s.module_id.as_str().map(str::to_owned))
                .is_some_and(|id| id == wanted_id)
        });
    }
    let wanted = lower.strip_prefix("type:").unwrap_or(&lower);
    let pick_best = |mut matches: Vec<&'a IndustrySlot>| -> Option<&'a IndustrySlot> {
        if matches.is_empty() {
            return None;
        }
        matches.sort_by(|a, b| {
            let rank = |s: &IndustrySlot| match s.state {
                IndustryJobState::Idle => 0u8,
                IndustryJobState::Ready if s.started_by_you => 1u8,
                IndustryJobState::Running if s.started_by_you => 2u8,
                IndustryJobState::Running => 3u8,
                IndustryJobState::Ready => 4u8,
            };
            (!a.online)
                .cmp(&(!b.online))
                .then_with(|| rank(a).cmp(&rank(b)))
                .then_with(|| a.slot_key().cmp(&b.slot_key()))
        });
        matches.into_iter().next()
    };
    let exact: Vec<&'a IndustrySlot> = slots
        .values()
        .filter(|s| s.type_name.eq_ignore_ascii_case(wanted))
        .collect();
    if !exact.is_empty() {
        return pick_best(exact);
    }
    let sub: Vec<&'a IndustrySlot> = slots
        .values()
        .filter(|s| s.type_name.to_ascii_lowercase().contains(wanted))
        .collect();
    pick_best(sub)
}

pub fn module_target_machine_key(target: &ModuleTarget) -> String {
    match target {
        ModuleTarget::ByName(name) => format!("type:{}", name.to_ascii_lowercase()),
        ModuleTarget::ByType(by) => format!("type:{}", by.type_name.to_ascii_lowercase()),
        ModuleTarget::ById(id) => format!("id:{id}"),
    }
}

pub fn parse_industry_slots(ind: &Value) -> HashMap<String, IndustrySlot> {
    let mut map = HashMap::new();
    for m in ind["modules"].as_array().into_iter().flatten() {
        let Some(mid) = m.get("module_id").filter(|v| !v.is_null()).cloned() else {
            continue;
        };
        let type_name = m["name"].as_str().unwrap_or("Printer").to_owned();
        let state = match m["job"]["state"].as_str().unwrap_or("idle") {
            "ready" | "complete" | "done" => IndustryJobState::Ready,
            "running" | "active" | "in_progress" => IndustryJobState::Running,
            _ => IndustryJobState::Idle,
        };
        let started_by_you = m["job"]["started_by_you"].as_bool() != Some(false);
        let job_product = m["job"]["makes"]
            .as_array()
            .and_then(|arr| arr.first())
            .and_then(|item| item["type_name"].as_str())
            .map(str::to_owned);
        let slot = IndustrySlot {
            module_id: mid.clone(),
            type_name: type_name.clone(),
            state,
            recipe_id: m["job"]["recipe_id"].as_u64(),
            is_refiner: m["kind"] == "processor" && m["online"] == true,
            online: m["online"] != false,
            started_by_you,
            job_product,
        };
        let type_key = format!("type:{}", type_name.to_ascii_lowercase());
        map.insert(type_key, slot.clone());
        if let Some(id_str) = mid
            .as_u64()
            .map(|n| n.to_string())
            .or_else(|| mid.as_str().map(str::to_owned))
        {
            map.insert(format!("id:{id_str}"), slot);
        }
    }
    map
}

pub const SALVAGE: [(&str, u64, f64); 2] = [("Debris", 158, 10.0), ("Cargo Debris", 157, 5.0)];

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn find_slot_prefers_online_ready_over_offline_idle() {
        let slots = parse_industry_slots(&json!({
            "modules": [
                {"module_id": 401u64, "name": "Emergency Printer", "online": true, "job": {"state": "ready", "recipe_id": 1}},
                {"module_id": 402u64, "name": "Emergency Printer", "online": false, "job": null},
                {"module_id": 403u64, "name": "Emergency Printer", "online": false, "job": {"state": "running", "recipe_id": 2}}
            ]
        }));
        assert_eq!(
            find_slot(&slots, "type:emergency printer").unwrap().module_id,
            json!(401u64)
        );
        assert_eq!(
            find_slot(&slots, "Emergency Printer").unwrap().module_id,
            json!(401u64)
        );

        let offline_only = parse_industry_slots(&json!({
            "modules": [
                {"module_id": 402u64, "name": "Emergency Printer", "online": false, "job": null},
                {"module_id": 403u64, "name": "Emergency Printer", "online": false, "job": {"state": "running", "recipe_id": 2}}
            ]
        }));
        assert_eq!(
            find_slot(&offline_only, "type:emergency printer").unwrap().module_id,
            json!(402u64)
        );
    }

    #[test]
    fn find_slot_skips_other_character_finished_job() {
        let slots = parse_industry_slots(&json!({
            "modules": [
                {
                    "module_id": 501u64,
                    "name": "Printer",
                    "online": true,
                    "job": {
                        "state": "ready",
                        "recipe_id": 10,
                        "started_by_you": false,
                        "makes": [{"type_name": "Widget", "quantity": 1.0}]
                    }
                },
                {
                    "module_id": 502u64,
                    "name": "Printer",
                    "online": true,
                    "job": {
                        "state": "ready",
                        "recipe_id": 11
                    }
                }
            ]
        }));
        // Missing started_by_you counts as ours, so 502 is preferred over 501.
        assert!(slots["id:502"].started_by_you);
        assert!(!slots["id:501"].started_by_you);
        assert_eq!(slots["id:501"].job_product.as_deref(), Some("Widget"));
        assert!(slots["id:501"].is_other_character_job());
        assert_eq!(
            find_slot(&slots, "type:printer").unwrap().module_id,
            json!(502u64)
        );

        let with_idle = parse_industry_slots(&json!({
            "modules": [
                {
                    "module_id": 501u64,
                    "name": "Printer",
                    "online": true,
                    "job": {
                        "state": "ready",
                        "recipe_id": 10,
                        "started_by_you": false,
                        "makes": [{"type_name": "Widget", "quantity": 1.0}]
                    }
                },
                {
                    "module_id": 503u64,
                    "name": "Printer",
                    "online": true,
                    "job": null
                }
            ]
        }));
        assert_eq!(
            find_slot(&with_idle, "type:printer").unwrap().module_id,
            json!(503u64)
        );
    }
}
