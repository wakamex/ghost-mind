//! Background Emergency Printer fuel synthesis (`r300` Field Fuel and `r73` Oxidiser) at rest
//! and beside flying steps when `[fuel].keep_ready_kg` is set.
//!
//! A mission's own prints go before stock top-ups (`keep_ready_kg`), and inputs that pending
//! mission `CraftOrder` steps still need stay untouched.

use crate::arbiter::{
    ArbiterState, CommandProposal, FUEL_PRINTER, GoalKind, IndustryJobState, IndustrySlot, ShipCommand, find_slot,
};
use crate::fuel::{
    FuelHeadroom, FuelPolicy, RECIPE_FIELD_FUEL_ID, RECIPE_OXIDISER_ID, compute_fuel_headroom,
};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Goal ID for daemon-owned Emergency Printer fuel orders.
pub(crate) const FUEL_PRINT: &str = "P1:fuel_print";

/// Cached `list_recipes` entries keyed by `(module_id_string, recipe_id)`.
/// Stores the sorted lowercase cargo material set present when queried so live `input["stacks"]`
/// entries are refreshed whenever the hold's material set changes.
pub(crate) type RecipeCache = HashMap<(String, u64), (Vec<String>, Value)>;

/// One pending `CraftOrder` across the active stack whose unstarted runs still need inputs from the hold.
#[derive(Debug, Clone)]
pub(crate) struct PendingCraft {
    pub machine_key: String,
    pub recipe_id: u64,
    pub runs_left: u32,
    pub keep: Vec<String>,
}

pub(crate) fn is_fuel_recipe(recipe_id: u64) -> bool {
    matches!(recipe_id, RECIPE_FIELD_FUEL_ID | RECIPE_OXIDISER_ID)
}

fn is_emergency_printer(slot: &IndustrySlot) -> bool {
    slot.type_name.eq_ignore_ascii_case("Emergency Printer")
}

fn is_full_printer(slot: &IndustrySlot) -> bool {
    slot.type_name.eq_ignore_ascii_case("Printer")
}

fn module_cache_key(module_id: &Value) -> String {
    match module_id {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// Sorted, deduplicated lowercase material names currently holding positive quantity in `cargo`.
pub(crate) fn cargo_material_set(cargo: &Value) -> Vec<String> {
    let mut names: Vec<String> = cargo["items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|item| item["quantity"].as_f64().is_some_and(|qty| qty > 0.0))
        .filter_map(|item| item["type_name"].as_str())
        .map(|name| name.to_ascii_lowercase())
        .collect();
    names.sort();
    names.dedup();
    names
}

/// Whether any active mission `CraftOrder` currently has a running/ready batch on `slot`.
pub(crate) fn mission_owns_slot(state: &ArbiterState, slots: &HashMap<String, IndustrySlot>, slot: &IndustrySlot) -> bool {
    state.goals.iter().any(|goal| {
        goal.steps().iter().skip(goal.steps_done()).any(|step| {
            matches!(
                step,
                GoalKind::CraftOrder { machine_key, batch_started: true, .. }
                    if find_slot(slots, machine_key).is_some_and(|m| m.module_id == slot.module_id)
            )
        })
    })
}

/// Returns the daemon's own booked fuel recipe and booking key on `slot` (`id:<module_id>`
/// first, or legacy `FUEL_PRINTER` for an `Emergency Printer`), requiring the live job's recipe ID
/// to match `state.active_jobs` and ensuring no mission `CraftOrder` owns the active batch on `slot`.
fn own_booked_recipe(
    state: &ArbiterState,
    slots: &HashMap<String, IndustrySlot>,
    id_key: &str,
    slot: &IndustrySlot,
) -> Option<(String, u64)> {
    if !slot.started_by_you || mission_owns_slot(state, slots, slot) {
        return None;
    }
    let is_owner = |key: &str| state.active_job_owners.get(key).is_none_or(|owner| owner == FUEL_PRINT);
    let booked = state
        .active_jobs
        .get(id_key)
        .copied()
        .filter(|id| is_fuel_recipe(*id) && is_owner(id_key))
        .map(|id| (id_key.to_owned(), id))
        .or_else(|| {
            is_emergency_printer(slot)
                .then(|| {
                    state
                        .active_jobs
                        .get(FUEL_PRINTER)
                        .copied()
                        .filter(|id| is_fuel_recipe(*id) && is_owner(FUEL_PRINTER))
                        .map(|id| (FUEL_PRINTER.to_owned(), id))
                })
                .flatten()
        })?;
    (slot.recipe_id == Some(booked.1)).then_some(booked)
}

/// Picks the online printer for `r300` / `r73` fuel prints by scanning distinct `"id:*"` slots in
/// deterministic key order:
/// 1. Any online Emergency Printer or full Printer holding our own `Ready` fuel job.
/// 2. Any online Emergency Printer or full Printer holding our own `Running` fuel job.
/// 3. An online `Idle` Emergency Printer, then an online `Idle` full Printer.
/// 4. Otherwise the first online Emergency Printer or full Printer.
///
/// New jobs are booked under `"id:<module_id>"` so multi-printer hulls and `find_slot` substring
/// lookups never collide.
fn fuel_printer_slot<'a>(
    state: &ArbiterState,
    slots: &'a HashMap<String, IndustrySlot>,
) -> Option<(String, &'a IndustrySlot)> {
    let mut candidates: Vec<(&str, &IndustrySlot)> = slots
        .iter()
        .filter(|(key, slot)| {
            key.starts_with("id:") && slot.online && (is_emergency_printer(slot) || is_full_printer(slot))
        })
        .map(|(key, slot)| (key.as_str(), slot))
        .collect();
    candidates.sort_by_key(|(key, _)| *key);

    if let Some((key, slot)) = candidates
        .iter()
        .copied()
        .find(|(key, slot)| slot.state == IndustryJobState::Ready && own_booked_recipe(state, slots, key, slot).is_some())
    {
        return Some((key.to_owned(), slot));
    }
    if let Some((key, slot)) = candidates
        .iter()
        .copied()
        .find(|(key, slot)| slot.state == IndustryJobState::Running && own_booked_recipe(state, slots, key, slot).is_some())
    {
        return Some((key.to_owned(), slot));
    }
    if let Some((key, slot)) = candidates
        .iter()
        .copied()
        .find(|(_, slot)| is_emergency_printer(slot) && slot.state == IndustryJobState::Idle)
        .or_else(|| candidates.iter().copied().find(|(_, slot)| is_full_printer(slot) && slot.state == IndustryJobState::Idle))
        .or_else(|| candidates.iter().copied().find(|(_, slot)| is_emergency_printer(slot) && slot.started_by_you))
        .or_else(|| candidates.iter().copied().find(|(_, slot)| is_full_printer(slot) && slot.started_by_you))
        .or_else(|| candidates.iter().copied().find(|(_, slot)| is_emergency_printer(slot)))
        .or_else(|| candidates.iter().copied().find(|(_, slot)| is_full_printer(slot)))
    {
        return Some((key.to_owned(), slot));
    }
    None
}

/// Module ID of the selected fuel printer (whether idle or holding our own active fuel job), so
/// `MachineWork::beside` can reserve it ahead of mission crafts when fuel printing is urgent.
pub(crate) fn fuel_printer_module_id<'a>(
    state: &ArbiterState,
    slots: &'a HashMap<String, IndustrySlot>,
) -> Option<&'a Value> {
    fuel_printer_slot(state, slots).map(|(_, slot)| &slot.module_id)
}

/// Whether a fuel print started by the daemon is still running or ready in a fuel printer.
pub(crate) fn is_own_print(state: &ArbiterState, slots: &HashMap<String, IndustrySlot>) -> bool {
    let Some((machine_key, slot)) = fuel_printer_slot(state, slots) else { return false };
    slot.state != IndustryJobState::Idle && own_booked_recipe(state, slots, &machine_key, slot).is_some()
}

/// Lists all unstarted `CraftOrder` runs across active goals whose inputs must stay in the hold.
pub(crate) fn pending_craft_orders(state: &ArbiterState) -> Vec<PendingCraft> {
    let mut pending = Vec::new();
    for goal in &state.goals {
        for step in goal.steps().iter().skip(goal.steps_done()) {
            let GoalKind::CraftOrder {
                machine_key,
                recipe_id,
                runs,
                keep,
                target_batches,
                completed_batches,
                batch_started,
                rest,
                ..
            } = step
            else {
                continue;
            };
            let batches_left = target_batches.saturating_sub(completed_batches.saturating_add(u32::from(*batch_started)));
            let runs_left = runs.saturating_mul(batches_left).saturating_add(*rest);
            if runs_left > 0 {
                pending.push(PendingCraft {
                    machine_key: machine_key.clone(),
                    recipe_id: *recipe_id,
                    runs_left,
                    keep: keep.clone(),
                });
            }
        }
    }
    pending
}

/// Fetches and caches `list_recipes` for pending mission crafts whenever `(module_id, recipe_id)`
/// is missing or the hold's material set has changed since the last query.
pub(crate) async fn ensure_mission_recipes(
    client: &mut impl GhostClient,
    state: &ArbiterState,
    slots: &HashMap<String, IndustrySlot>,
    cargo: &Value,
    cache: &mut RecipeCache,
) {
    let materials = cargo_material_set(cargo);
    for craft in pending_craft_orders(state) {
        let Some(slot) = find_slot(slots, &craft.machine_key) else { continue };
        let key = (module_cache_key(&slot.module_id), craft.recipe_id);
        if cache.get(&key).is_some_and(|(seen, _)| *seen == materials) {
            continue;
        }
        let args = json!({"module_id": slot.module_id, "recipe_id": craft.recipe_id});
        let Ok(listed) = client.call("list_recipes", args).await else { continue };
        let found = listed["recipes"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|recipe| recipe["recipe_id"].as_u64() == Some(craft.recipe_id));
        if let Some(recipe) = found {
            cache.insert(key, (materials.clone(), recipe.clone()));
        }
    }
}

/// Returns a copy of `cargo` with inputs needed by `pending` mission crafts subtracted.
/// Returns `None` if any pending craft on a currently mounted slot has no fresh recipe entry in
/// `cache` for the current cargo material set, so stock printing conservatively waits rather than
/// consuming a mission's inputs. Crafts targeting unmounted or offline slots are skipped.
pub(crate) fn cargo_without_mission_inputs(
    cargo: &Value,
    pending: &[PendingCraft],
    slots: &HashMap<String, IndustrySlot>,
    cache: &RecipeCache,
) -> Option<Value> {
    if pending.is_empty() {
        return Some(cargo.clone());
    }
    let materials = cargo_material_set(cargo);
    let mut available: BTreeMap<String, f64> = BTreeMap::new();
    for item in cargo["items"].as_array().into_iter().flatten() {
        let Some(name) = item["type_name"].as_str() else { continue };
        let qty = item["quantity"].as_f64().unwrap_or(0.0).max(0.0);
        *available.entry(name.to_ascii_lowercase()).or_insert(0.0) += qty;
    }

    let mut reserved: BTreeMap<String, f64> = BTreeMap::new();
    for craft in pending {
        let Some(slot) = find_slot(slots, &craft.machine_key) else { continue };
        let key = (module_cache_key(&slot.module_id), craft.recipe_id);
        let (seen, recipe) = cache.get(&key)?;
        if *seen != materials {
            return None;
        }
        let mut taken_in_recipe: HashSet<String> = HashSet::new();
        for input in recipe["inputs_per_run"].as_array().into_iter().flatten() {
            let per_run = input["per_run"].as_f64().unwrap_or(0.0);
            if !per_run.is_finite() || per_run <= 0.0 {
                continue;
            }
            let needed = per_run * f64::from(craft.runs_left);
            let is_kept = |name: &str| craft.keep.iter().any(|k| k.trim().eq_ignore_ascii_case(name));
            let mut candidates: Vec<String> = input["stacks"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|stack| stack["type_name"].as_str())
                .filter(|name| !is_kept(name))
                .map(|name| name.to_ascii_lowercase())
                .filter(|name| !taken_in_recipe.contains(name))
                .collect();
            candidates.sort();
            candidates.dedup();
            if candidates.is_empty()
                && let Some(name) = input["type_name"]
                    .as_str()
                    .or_else(|| input["name"].as_str())
                    .filter(|name| !is_kept(name))
            {
                let lower = name.to_ascii_lowercase();
                if available.contains_key(&lower) && !taken_in_recipe.contains(&lower) {
                    candidates.push(lower);
                }
            }
            let chosen = candidates.into_iter().max_by(|a, b| {
                let rem_a = available.get(a).copied().unwrap_or(0.0);
                let rem_b = available.get(b).copied().unwrap_or(0.0);
                rem_a.total_cmp(&rem_b)
            });
            if let Some(material) = chosen {
                if let Some(rem) = available.get_mut(&material) {
                    *rem = (*rem - needed).max(0.0);
                }
                *reserved.entry(material.clone()).or_insert(0.0) += needed;
                taken_in_recipe.insert(material);
            }
        }
    }

    if reserved.is_empty() {
        return Some(cargo.clone());
    }
    let mut trimmed = cargo.clone();
    if let Some(items) = trimmed["items"].as_array_mut() {
        for item in items.iter_mut() {
            let Some(name) = item["type_name"].as_str() else { continue };
            let key = name.to_ascii_lowercase();
            let Some(need) = reserved.get_mut(&key) else { continue };
            if *need <= 0.0 {
                continue;
            }
            let qty = item["quantity"].as_f64().unwrap_or(0.0).max(0.0);
            let take = qty.min(*need);
            *need -= take;
            item["quantity"] = json!((qty - take).max(0.0));
        }
    }
    Some(trimmed)
}

fn has_salts(cargo: &Value) -> bool {
    cargo["items"].as_array().into_iter().flatten().any(|item| {
        (item["type_id"].as_u64() == Some(97999)
            || item["type_name"].as_str().is_some_and(|n| n.eq_ignore_ascii_case("Salts")))
            && item["quantity"].as_f64().is_some_and(|qty| qty.is_finite() && qty > 0.0)
    })
}

/// Proposes the next fuel-printer collect or start order for fuel synthesis.
///
/// Below `headroom.preemptive_trigger_kg`, orders keep priority `1` (ahead of mission crafts).
/// Above that trigger, stock top-up orders (`[fuel].keep_ready_kg` or filling the tank while
/// waiting at `[fuel].home_point`) use priority `u8::MAX` so mission crafts go first, yield when
/// `defer_non_urgent` is true (for example while a Railgun Slug print is active), and respect
/// reserved mission inputs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fuel_printing(
    state: &ArbiterState,
    slots: &HashMap<String, IndustrySlot>,
    bay_fuel_kg: f64,
    cargo: &Value,
    headroom: &FuelHeadroom,
    policy: &FuelPolicy,
    recipes: &RecipeCache,
    beside_step: bool,
    home_tank_target_kg: Option<f64>,
    pre_departure_target_kg: Option<f64>,
    defer_non_urgent: bool,
) -> Option<CommandProposal> {
    if !policy.effective_auto_print() {
        return None;
    }
    let (machine_key, slot) = fuel_printer_slot(state, slots)?;
    let pre_departure_urgent = pre_departure_target_kg.is_some_and(|t| headroom.ready_fuel_kg < t);
    let urgent = headroom.below_preemptive_threshold || pre_departure_urgent;
    let priority = if urgent { 1 } else { u8::MAX };

    match slot.state {
        IndustryJobState::Ready => {
            let (booked_key, recipe_id) = own_booked_recipe(state, slots, &machine_key, slot)?;
            let why = format!("collect pre-emptive fuel print (recipe {recipe_id})");
            Some(CommandProposal {
                priority,
                goal_id: FUEL_PRINT.into(),
                resource: slot.resource(),
                command: ShipCommand::CollectCraft {
                    machine_key: booked_key,
                    recipe_id,
                    fit: false,
                    collect_mode: crate::arbiter::CollectMode::Standard,
                },
                reason: why,
            })
        }
        IndustryJobState::Idle => {
            if !urgent && defer_non_urgent {
                return None;
            }
            let home_target = (!beside_step).then_some(home_tank_target_kg).flatten();
            let stock_target = match (policy.effective_keep_ready_kg(), home_target) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            let base_target = match stock_target {
                Some(keep_kg) => headroom.preemptive_trigger_kg.max(keep_kg),
                None if beside_step && !pre_departure_urgent => return None,
                None => headroom.preemptive_trigger_kg,
            };
            let target_kg = pre_departure_target_kg.map_or(base_target, |t| base_target.max(t));
            if headroom.ready_fuel_kg >= target_kg {
                return None;
            }
            let pending = pending_craft_orders(state);
            let action = if pending.is_empty() {
                headroom.print_up_to(target_kg)?
            } else if let Some(usable_cargo) = cargo_without_mission_inputs(cargo, &pending, slots, recipes) {
                let usable = compute_fuel_headroom(
                    bay_fuel_kg,
                    Some(&usable_cargo),
                    headroom.per_cast_kg,
                    headroom.return_casts,
                    headroom.escape_reserve_kg,
                );
                usable.print_up_to(target_kg)?
            } else if urgent {
                headroom.print_up_to(target_kg)?
            } else {
                return None;
            };
            let (recipe_id, runs) = (action.recipe_id(), action.runs());
            let keep = if recipe_id == RECIPE_OXIDISER_ID && has_salts(cargo) {
                vec!["Salts".to_owned()]
            } else {
                Vec::new()
            };
            let why = if !urgent && home_target.is_some_and(|cap| cap >= policy.effective_keep_ready_kg().unwrap_or(0.0))
            {
                format!(
                    "at-home tank fill print r{recipe_id} x{runs} (ready {:.0} kg < tank {:.0} kg)",
                    headroom.ready_fuel_kg, target_kg
                )
            } else {
                format!(
                    "pre-emptive fuel print r{recipe_id} x{runs} (ready {:.0} kg < target {:.0} kg)",
                    headroom.ready_fuel_kg, target_kg
                )
            };
            Some(CommandProposal {
                priority,
                goal_id: FUEL_PRINT.into(),
                resource: slot.resource(),
                command: ShipCommand::StartCraft {
                    machine_key,
                    recipe_id,
                    runs,
                    keep,
                    exact_runs: false,
                },
                reason: why,
            })
        }
        IndustryJobState::Running => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arbiter::tests::goal_of;
    use crate::arbiter::{arbitrate, book_jobs_gone, parse_industry_slots};
    use crate::runner::RunOptions;
    use gmind_client::MockClient;

    fn printer(job: Value) -> HashMap<String, IndustrySlot> {
        parse_industry_slots(&json!({
            "modules": [{"module_id": 88, "name": "Emergency Printer", "online": true, "job": job}]
        }))
    }

    fn policy_with(keep_ready_kg: Option<f64>) -> FuelPolicy {
        FuelPolicy {
            home_system_id: Some(30_000_001),
            return_casts_in_home: Some(1),
            per_cast_fuel_kg: Some(170.0),
            escape_reserve_kg: Some(200.0),
            keep_ready_kg,
            ..FuelPolicy::default()
        }
    }

    #[test]
    fn keep_ready_prints_oxidiser_then_field_fuel_up_to_target_and_collects_only_own_job() {
        let slots = printer(Value::Null);
        let state = ArbiterState::default();
        let policy = policy_with(Some(3000.0));
        let recipes = RecipeCache::new();

        // Above preemptive trigger (370 kg) but below keep_ready_kg (3000 kg), no Oxidiser -> r73 first.
        let cargo_ox = json!({"items": [
            {"type_name": "D-Fuel", "quantity": 500.0, "is_fuel": true},
            {"type_name": "Organics", "quantity": 600.0},
            {"type_name": "Water", "quantity": 1200.0},
        ]});
        let hr_ox = compute_fuel_headroom(500.0, Some(&cargo_ox), 170.0, 1, 200.0);
        let order = fuel_printing(&state, &slots, 500.0, &cargo_ox, &hr_ox, &policy, &recipes, true, None, None, false).unwrap();
        assert_eq!(order.priority, u8::MAX);
        assert!(matches!(order.command, ShipCommand::StartCraft { recipe_id: 73, runs: 1, .. }));

        // Without keep_ready_kg (or with keep_ready_kg = 0.0), beside a step does nothing above trigger.
        for disabled in [None, Some(0.0)] {
            assert!(
                fuel_printing(&state, &slots, 500.0, &cargo_ox, &hr_ox, &policy_with(disabled), &recipes, true, None, None, false)
                    .is_none()
            );
        }

        // Ready job in the Emergency Printer is collected only when booked as our own fuel recipe with matching live id.
        let ready_300 = printer(json!({"recipe_id": 300, "state": "ready"}));
        assert!(fuel_printing(&state, &ready_300, 500.0, &cargo_ox, &hr_ox, &policy, &recipes, false, None, None, false).is_none());
        let mut own = ArbiterState::default();
        own.active_jobs.insert(FUEL_PRINTER.into(), 300);
        let collect = fuel_printing(&own, &ready_300, 500.0, &cargo_ox, &hr_ox, &policy, &recipes, false, None, None, false).unwrap();
        assert!(matches!(collect.command, ShipCommand::CollectCraft { recipe_id: 300, .. }));

        // Ready job with missing recipe_id or different recipe_id is never collected.
        for foreign in [json!({"state": "ready"}), json!({"recipe_id": 77, "state": "ready"})] {
            assert!(fuel_printing(&own, &printer(foreign), 500.0, &cargo_ox, &hr_ox, &policy, &recipes, false, None, None, false).is_none());
        }

        // A user mission's own r300 batch on the Emergency Printer is never stolen by P1:fuel_print.
        let mut mission_goal = goal_of(r#"[{"do": "craft", "module": "Emergency Printer", "recipe_id": 300, "runs": 2}]"#);
        match &mut mission_goal.goal {
            GoalKind::CraftOrder { batch_started, .. } => *batch_started = true,
            GoalKind::Sequence { steps, .. } => {
                if let GoalKind::CraftOrder { batch_started, .. } = &mut steps[0] {
                    *batch_started = true;
                }
            }
            other => panic!("unexpected goal kind: {other:?}"),
        }
        own.goals.push(mission_goal);
        assert!(fuel_printing(&own, &ready_300, 500.0, &cargo_ox, &hr_ox, &policy, &recipes, false, None, None, false).is_none());

        // book_jobs_gone clears stale daemon active_jobs once the slot returns to Idle.
        let mut stale = ArbiterState::default();
        stale.active_jobs.insert(FUEL_PRINTER.into(), 300);
        book_jobs_gone(&mut stale, &printer(Value::Null), &RunOptions::default());
        assert!(!stale.active_jobs.contains_key(FUEL_PRINTER));
    }

    #[test]
    fn mission_craft_goes_first_and_keeps_its_inputs_including_multi_input_and_unmounted_machines() {
        let slots = printer(Value::Null);
        let craft_goal = goal_of(r#"[{"do": "craft", "module": "Emergency Printer", "recipe_id": 77, "runs": 3}]"#);
        // Also queue a craft on a station/unmounted machine so we verify it does not freeze stock printing.
        let unmounted = goal_of(r#"[{"do": "craft", "module": "Station Assembler", "recipe_id": 99, "runs": 1}]"#);
        let state = ArbiterState { goals: vec![craft_goal, unmounted], ..ArbiterState::default() };
        let policy = policy_with(Some(3000.0));

        // 400 kg Organics + 400 kg Light Volatiles aboard; recipe 77 has TWO inputs both accepting Combustible
        // (3 * 100 kg each): input 1 reserves 300 kg of one material, input 2 must reserve 300 kg of the OTHER!
        let cargo = json!({"items": [
            {"type_name": "D-Fuel", "quantity": 500.0, "is_fuel": true},
            {"type_name": "Oxidiser", "quantity": 45.0},
            {"type_name": "Organics", "quantity": 400.0},
            {"type_name": "Light Volatiles", "quantity": 400.0},
        ]});
        let hr = compute_fuel_headroom(500.0, Some(&cargo), 170.0, 1, 200.0);

        // Before recipe is cached, stock print waits conservatively.
        let mut recipes = RecipeCache::new();
        assert!(fuel_printing(&state, &slots, 500.0, &cargo, &hr, &policy, &recipes, false, None, None, false).is_none());

        let mats = cargo_material_set(&cargo);
        recipes.insert(
            ("88".into(), 77),
            (
                mats,
                json!({
                    "recipe_id": 77,
                    "inputs_per_run": [
                        {"name": "Primary", "per_run": 100.0, "stacks": [
                            {"type_name": "Organics", "quantity": 400.0},
                            {"type_name": "Light Volatiles", "quantity": 400.0},
                        ]},
                        {"name": "Secondary", "per_run": 100.0, "stacks": [
                            {"type_name": "Organics", "quantity": 400.0},
                            {"type_name": "Light Volatiles", "quantity": 400.0},
                        ]}
                    ]
                }),
            ),
        );
        // Each combustible keeps 300 kg reserved, leaving 100 kg of each -> max single-material r300 job is 1 run.
        let fuel_order = fuel_printing(&state, &slots, 500.0, &cargo, &hr, &policy, &recipes, false, None, None, false).unwrap();
        assert_eq!(fuel_order.priority, u8::MAX);
        assert!(matches!(fuel_order.command, ShipCommand::StartCraft { recipe_id: 300, runs: 1, .. }), "{fuel_order:?}");

        // Against the mission's own craft proposal on the same Emergency Printer, the mission wins arbitration.
        let mission_order = CommandProposal { priority: 3, goal_id: "mission-craft".into(), ..fuel_order.clone() };
        let winners = arbitrate(vec![fuel_order, mission_order], &Default::default());
        assert_eq!(winners.iter().map(|w| w.goal_id.as_str()).collect::<Vec<_>>(), ["mission-craft"]);
    }

    #[tokio::test]
    async fn recipe_cache_refreshes_when_hold_materials_change_after_mining() {
        let slots = printer(Value::Null);
        let state = ArbiterState {
            goals: vec![goal_of(r#"[{"do": "craft", "module": "Emergency Printer", "recipe_id": 77, "runs": 3}]"#)],
            ..ArbiterState::default()
        };
        let policy = policy_with(Some(3000.0));
        let mut cache = RecipeCache::new();
        let mut client = MockClient::new();

        // Initially hold has no Organics yet, so list_recipes returns empty stacks.
        let before = json!({"items": [
            {"type_name": "D-Fuel", "quantity": 500.0, "is_fuel": true},
            {"type_name": "Oxidiser", "quantity": 45.0},
        ]});
        client.push_reply(
            "list_recipes",
            json!({"recipes": [{"recipe_id": 77, "inputs_per_run": [{"name": "Combustible", "per_run": 100.0, "stacks": []}]}]}),
        );
        ensure_mission_recipes(&mut client, &state, &slots, &before, &mut cache).await;
        assert_eq!(client.history().len(), 1);

        // After mining 300 kg Organics, the material set changed: stale cache must hold back until refreshed.
        let after = json!({"items": [
            {"type_name": "D-Fuel", "quantity": 500.0, "is_fuel": true},
            {"type_name": "Oxidiser", "quantity": 45.0},
            {"type_name": "Organics", "quantity": 300.0},
        ]});
        let hr = compute_fuel_headroom(500.0, Some(&after), 170.0, 1, 200.0);
        assert!(fuel_printing(&state, &slots, 500.0, &after, &hr, &policy, &cache, false, None, None, false).is_none());

        // Refreshing picks up live stacks showing Organics -> all 300 kg reserved -> 0 surplus runs for stock print.
        client.push_reply(
            "list_recipes",
            json!({"recipes": [{"recipe_id": 77, "inputs_per_run": [{"name": "Combustible", "per_run": 100.0, "stacks": [{"type_name": "Organics", "quantity": 300.0}]}]}]}),
        );
        ensure_mission_recipes(&mut client, &state, &slots, &after, &mut cache).await;
        assert_eq!(client.history().len(), 2);
        assert!(fuel_printing(&state, &slots, 500.0, &after, &hr, &policy, &cache, false, None, None, false).is_none());
    }

    #[test]
    fn home_tank_fill_prints_without_keep_ready_kg_and_yields_to_slugs_when_not_urgent() {
        let slots = printer(Value::Null);
        let state = ArbiterState::default();
        let policy = FuelPolicy::default(); // keep_ready_kg = None, auto_print_fuel = default true
        let recipes = RecipeCache::new();
        let cargo = json!({"items": [
            {"type_name": "Organics", "quantity": 1000.0},
            {"type_name": "Oxidiser", "quantity": 100.0},
        ]});
        // At home (0 return casts -> trigger 200 kg), 900 kg in 1,498.4 kg tank: not urgent.
        let hr = compute_fuel_headroom(900.0, Some(&cargo), 170.0, 0, 200.0);
        assert!(!hr.below_preemptive_threshold);

        // Without home_tank_target_kg, nothing starts.
        assert!(fuel_printing(&state, &slots, 900.0, &cargo, &hr, &policy, &recipes, false, None, None, false).is_none());

        // With home_tank_target_kg = 1,498.4 kg, starts r300 x 4 at priority u8::MAX.
        let order = fuel_printing(&state, &slots, 900.0, &cargo, &hr, &policy, &recipes, false, Some(1498.4), None, false)
            .expect("waiting at home prints fuel up to tank capacity");
        assert_eq!(order.priority, u8::MAX);
        assert!(matches!(order.command, ShipCommand::StartCraft { recipe_id: 300, runs: 4, .. }), "{order:?}");

        // When defer_non_urgent is true (slug prints competing), non-urgent home tank fill yields.
        assert!(fuel_printing(&state, &slots, 900.0, &cargo, &hr, &policy, &recipes, false, Some(1498.4), None, true).is_none());

        // Urgent fuel (< trigger 200 kg) still prints even when defer_non_urgent is true.
        let urgent_hr = compute_fuel_headroom(150.0, Some(&cargo), 170.0, 0, 200.0);
        assert!(urgent_hr.below_preemptive_threshold);
        let urgent_order =
            fuel_printing(&state, &slots, 150.0, &cargo, &urgent_hr, &policy, &recipes, false, Some(1498.4), None, true)
                .expect("urgent fuel must not yield to slug prints");
        assert_eq!(urgent_order.priority, 1);

        // Full Printer fallback books under id:<module_id> when no Emergency Printer is fitted,
        // and picks an online full Printer even when a later full Printer in the list is offline.
        let two_full = parse_industry_slots(&json!({
            "modules": [
                {"module_id": 44, "name": "Printer", "online": true, "job": null},
                {"module_id": 45, "name": "Printer", "online": false, "job": null}
            ]
        }));
        let full_order =
            fuel_printing(&state, &two_full, 900.0, &cargo, &hr, &policy, &recipes, false, Some(1498.4), None, false)
                .expect("online full Printer must be chosen even when another full Printer is offline");
        assert!(matches!(
            full_order.command,
            ShipCommand::StartCraft { ref machine_key, recipe_id: 300, runs: 4, .. } if machine_key == "id:44"
        ));

        // If an Emergency Printer comes back online while our fuel job is Ready in the full Printer,
        // fuel_printing still collects the ready full-Printer job instead of stranding it.
        let mut own_full = ArbiterState::default();
        own_full.active_jobs.insert("id:44".into(), 300);
        let ready_full_with_ep = parse_industry_slots(&json!({
            "modules": [
                {"module_id": 88, "name": "Emergency Printer", "online": true, "job": null},
                {"module_id": 44, "name": "Printer", "online": true, "job": {"recipe_id": 300, "state": "ready"}}
            ]
        }));
        assert!(is_own_print(&own_full, &ready_full_with_ep));
        let collect = fuel_printing(&own_full, &ready_full_with_ep, 900.0, &cargo, &hr, &policy, &recipes, false, Some(1498.4), None, true)
            .expect("ready own fuel job in full Printer must be collected even after Emergency Printer comes online");
        assert!(matches!(
            collect.command,
            ShipCommand::CollectCraft { ref machine_key, recipe_id: 300, fit: false, .. } if machine_key == "id:44"
        ));

        // Removing the full Printer while an Emergency Printer holds a foreign r300 Ready job must
        // not substring-collide with the id:44 booking or steal the Emergency Printer's job.
        let ep_only_foreign = printer(json!({"recipe_id": 300, "state": "ready"}));
        assert!(!is_own_print(&own_full, &ep_only_foreign));
        assert!(
            fuel_printing(&own_full, &ep_only_foreign, 900.0, &cargo, &hr, &policy, &recipes, false, Some(1498.4), None, false)
                .is_none()
        );
        // A job booked by a removed mission or by P1:slug_print (even on r300 or r73) must never
        // be collected by P1:fuel_print.
        let mut mission_orphan = ArbiterState::default();
        mission_orphan.active_jobs.insert("id:44".into(), 300);
        mission_orphan.active_job_owners.insert("id:44".into(), "prints".into());
        assert!(!is_own_print(&mission_orphan, &ready_full_with_ep));
        let ready_full_only = parse_industry_slots(&json!({
            "modules": [{"module_id": 44, "name": "Printer", "online": true, "job": {"recipe_id": 300, "state": "ready"}}]
        }));
        assert!(
            fuel_printing(&mission_orphan, &ready_full_only, 900.0, &cargo, &hr, &policy, &recipes, false, Some(1498.4), None, false)
                .is_none()
        );

        // Once id:44 is seen Idle, book_jobs_gone clears the id:44 booking cleanly.
        book_jobs_gone(&mut own_full, &two_full, &RunOptions::default());
        assert!(!own_full.active_jobs.contains_key("id:44"));
    }
}
