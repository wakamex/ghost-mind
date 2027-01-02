//! Dynamic mineral hunt / starter-ship bootstrap executor (`Step::Acquire`).
//!
//! Queries live `list_recipes` from fitted printers, expands the target item against the live hold
//! using `ghost_world::chemistry::plan_item_bom` and embedded `chemistry.json`, routes mineable
//! shortfalls to matching asteroids via `execute_harvest` and non-mineable shortfalls (such as
//! Brine or C-Salt) to matching wreck fields in `wreck-fields.json` via `execute_wreck_round`,
//! prints each craft step via `start_job`, and replans after every load.

use crate::exec::ExecContext;
use crate::exec::craft::start_job;
use crate::exec::escape::Interrupted;
use crate::exec::harvest::{HarvestParams, execute_harvest};
use crate::exec::wreck::{WreckRoundParams, execute_wreck_round};
use crate::exec::wreck_fields::wreck_table_beside;
use crate::overlay::default_atlas_path;
use crate::step::WreckLookout;
use anyhow::{Result, bail};
use ghost_world::chemistry::{LiveRecipe, chemistry_data, parse_live_recipes, plan_item_bom};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// Default maximum harvest/craft replanning rounds for `Step::Acquire`.
pub const DEFAULT_ACQUIRE_MAX_ROUNDS: u32 = 12;

fn cargo_map(cargo: &Value) -> BTreeMap<String, f64> {
    let mut held = BTreeMap::new();
    for item in cargo["items"].as_array().into_iter().flatten() {
        let Some(name) = item["type_name"].as_str() else { continue };
        let qty = item["quantity"].as_f64().unwrap_or(0.0).max(0.0);
        if qty > 0.0 {
            *held.entry(name.to_owned()).or_insert(0.0) += qty;
        }
    }
    held
}

async fn load_live_recipes(client: &mut impl GhostClient) -> Result<(Vec<LiveRecipe>, Value)> {
    let industry = client.call("list_industry", json!({})).await?;
    let mut recipes = Vec::new();
    for module in industry["modules"].as_array().into_iter().flatten() {
        if module["online"] != true {
            continue;
        }
        let name = module["name"].as_str().unwrap_or("");
        if !name.eq_ignore_ascii_case("Emergency Printer")
            && !name.eq_ignore_ascii_case("Printer")
            && !name.eq_ignore_ascii_case("Emergency Processor")
            && !name.eq_ignore_ascii_case("Processor")
        {
            continue;
        }
        let Ok(listed) = client.call("list_recipes", json!({"module_id": module["module_id"]})).await else {
            continue;
        };
        recipes.extend(parse_live_recipes(&listed, name));
    }
    Ok((recipes, industry))
}

/// Reads optional per-field `"materials": { "<type_name>": <yield> }` entries from
/// `wreck-fields.json` beside `atlas.json` for `solar_system_id`, returning lookouts for fields
/// that yield any material in `wanted`.
fn wreck_lookouts_for_materials(solar_system_id: u64, wanted: &[String]) -> Vec<WreckLookout> {
    if wanted.is_empty() {
        return Vec::new();
    }
    let Ok(atlas_path) = default_atlas_path() else { return Vec::new() };
    let table_path = wreck_table_beside(&atlas_path);
    let Ok(text) = std::fs::read_to_string(&table_path) else { return Vec::new() };
    let Ok(val) = serde_json::from_str::<Value>(&text) else { return Vec::new() };
    let Some(fields) = val
        .get("systems")
        .and_then(|s| s.get(solar_system_id.to_string()))
        .and_then(|s| s.get("wreck_fields"))
        .and_then(|f| f.as_array())
    else {
        return Vec::new();
    };
    let mut scored: Vec<(f64, WreckLookout)> = Vec::new();
    for field in fields {
        let Some(mats) = field.get("materials").and_then(|m| m.as_object()) else { continue };
        let score: f64 = wanted
            .iter()
            .filter_map(|w| {
                mats.iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(w))
                    .and_then(|(_, v)| v.as_f64())
                    .filter(|v| v.is_finite() && *v > 0.0)
            })
            .sum();
        if score <= 0.0 {
            continue;
        }
        let places: Vec<[f64; 3]> = field
            .get("places")
            .and_then(|p| p.as_array())
            .into_iter()
            .flatten()
            .filter_map(|pt| {
                let arr = pt.as_array()?;
                if arr.len() != 3 {
                    return None;
                }
                Some([arr[0].as_f64()?, arr[1].as_f64()?, arr[2].as_f64()?])
            })
            .collect();
        let Some(&point) = places.first() else { continue };
        let name = field.get("name").and_then(|n| n.as_str()).filter(|s| !s.is_empty()).map(str::to_owned);
        scored.push((score, WreckLookout { name, point, beacons: places[1..].to_vec() }));
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    scored.into_iter().map(|(_, lk)| lk).collect()
}

/// Executes `Step::Acquire`: dynamically mines, optionally loots matching wreck fields when
/// `allow_loot` is true (guarded by `Right::Jettison`), prints, and replans until `item` is
/// acquired or reports once what cannot be obtained here.
#[allow(clippy::too_many_arguments)]
pub async fn execute_acquire(
    client: &mut impl GhostClient,
    item: &str,
    count: u32,
    fit: bool,
    allow_loot: bool,
    room: Option<f64>,
    max_rounds: u32,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let target_count = count.max(1);
    let rounds = max_rounds.max(1);
    let mut harvested_rounds = 0u32;
    let mut wreck_rounds = 0u32;
    let mut crafted_steps = 0u32;
    let mut wreck_yielded_nothing = false;
    let (recipes, industry) = load_live_recipes(client).await?;

    for round in 0..rounds {
        let cargo = client.call("list_cargo", json!({})).await?;
        let held = cargo_map(&cargo);
        let current_qty = held
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(item))
            .map_or(0.0, |(_, &v)| v);
        if current_qty >= f64::from(target_count) {
            return Ok(json!({
                "item": item,
                "count": target_count,
                "status": "acquired",
                "harvested_rounds": harvested_rounds,
                "wreck_rounds": wreck_rounds,
                "crafted_steps": crafted_steps,
            }));
        }

        let Some(plan) = plan_item_bom(item, target_count, &recipes, &held) else {
            let reason = format!("cannot acquire \"{item}\": no matching recipe in live list_recipes");
            ctx.options.log_decision("acquire_blocked", json!({"item": item, "reason": &reason}));
            ctx.options.say(&reason);
            bail!("{reason}");
        };

        ctx.options.log_decision(
            "acquire_plan",
            json!({
                "round": round + 1,
                "item": &plan.goal,
                "ready_to_craft": plan.ready_to_craft,
                "missing": &plan.missing_materials,
                "unsolvable": &plan.unsolvable_materials,
                "top_regolith": plan.recommended_rocks.first().map(|r| r.regolith_name.as_str()),
            }),
        );

        if plan.ready_to_craft {
            let Some(step) = plan.craft_chain.first() else {
                break;
            };
            let printer_id = industry["modules"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|m| {
                    m["online"] == true
                        && m["name"]
                            .as_str()
                            .is_some_and(|n| n.eq_ignore_ascii_case(&step.machine) || n.eq_ignore_ascii_case("Printer"))
                })
                .map(|m| m["module_id"].clone());
            let Some(module_id) = printer_id else {
                let reason = format!(
                    "cannot acquire \"{}\": no online {} available for recipe {}",
                    plan.goal, step.machine, step.recipe_id
                );
                ctx.options.log_decision("acquire_blocked", json!({"item": &plan.goal, "reason": &reason}));
                ctx.options.say(&reason);
                bail!("{reason}");
            };
            let _ = fit;
            start_job(client, &module_id, step.recipe_id, Some(u64::from(step.runs)), &[], ctx.options).await?;
            crafted_steps += 1;
            continue;
        }

        // Route non-mineable materials (e.g. Brine, C-Salt) to matching wreck fields when `allow_loot`
        // is granted (`Right::Jettison`). Without that grant, never open a wreck: mine what is
        // mineable first, then report once that looting was not allowed and what was missing.
        if !plan.unsolvable_materials.is_empty() && allow_loot && !wreck_yielded_nothing {
            let sys = client
                .call("get_ship_state", json!({}))
                .await
                .ok()
                .and_then(|s| s["solar_system_id"].as_u64())
                .unwrap_or(0);
            let lookouts = wreck_lookouts_for_materials(sys, &plan.unsolvable_materials);
            let before_unsolvable: f64 = plan
                .unsolvable_materials
                .iter()
                .map(|m| {
                    held.iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case(m))
                        .map_or(0.0, |(_, &v)| v)
                })
                .sum();
            let wreck_params = WreckRoundParams {
                lookouts: (!lookouts.is_empty()).then_some(lookouts.as_slice()),
                return_to: None,
                room,
                standoff_m: None,
                refuel: Some(true),
                fuel_floor_kg: None,
                min_fd_per_min: None,
                cast_over_m: None,
                nearby_m: None,
                scanner_id: None,
                clear: None,
            };
            match Box::pin(execute_wreck_round(client, &wreck_params, ctx)).await {
                Ok(_) => {
                    wreck_rounds += 1;
                    let after_cargo = client.call("list_cargo", json!({})).await.ok();
                    let after_unsolvable: f64 = after_cargo
                        .as_ref()
                        .map(cargo_map)
                        .map(|m| {
                            plan.unsolvable_materials
                                .iter()
                                .map(|name| {
                                    m.iter()
                                        .find(|(k, _)| k.eq_ignore_ascii_case(name))
                                        .map_or(0.0, |(_, &v)| v)
                                })
                                .sum()
                        })
                        .unwrap_or(before_unsolvable);
                    if after_unsolvable <= before_unsolvable + 1e-9 {
                        wreck_yielded_nothing = true;
                    } else {
                        continue;
                    }
                }
                Err(err) if err.is::<Interrupted>() => return Err(err),
                Err(err) => {
                    wreck_yielded_nothing = true;
                    ctx.options.log_decision(
                        "acquire_wreck_error",
                        json!({"item": &plan.goal, "error": format!("{err:#}")}),
                    );
                }
            }
        }
        if !plan.unsolvable_materials.is_empty() && (!allow_loot || wreck_yielded_nothing) && plan.recommended_rocks.is_empty() {
            let reason = if !allow_loot {
                format!(
                    "cannot acquire \"{}\": looting was not allowed and {} cannot be mined from rock",
                    plan.goal,
                    plan.unsolvable_materials.join(", ")
                )
            } else {
                format!(
                    "cannot acquire \"{}\": {} not found in nearby wrecks and have no mineable rock source",
                    plan.goal,
                    plan.unsolvable_materials.join(", ")
                )
            };
            ctx.options.log_decision("acquire_blocked", json!({"item": &plan.goal, "reason": &reason}));
            ctx.options.say(&reason);
            bail!("{reason}");
        }

        let mut mined_any = false;
        let mut tried = Vec::new();
        'rocks: for rock in &plan.recommended_rocks {
            let mut yields = BTreeMap::new();
            if let Some(reg) = chemistry_data()
                .regoliths
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case(&rock.regolith_name))
            {
                for (mat, kg) in &reg.yields {
                    yields.insert(mat.clone(), *kg);
                }
            }
            for asteroid in &rock.asteroids {
                let harvest_params = HarvestParams {
                    kind: asteroid,
                    target: None,
                    stock: Some(rock.units_needed.max(1.0)),
                    yields: &yields,
                    max_cuts: Some(3),
                    cut_s: Some(15),
                    max_rock_s: None,
                    min_pieces_per_min: None,
                    min_fuel_kg: None,
                    search_range_m: Some(150_000.0),
                    require_clear_exit: None,
                    light_early: true,
                    pickup_beat: false,
                    stand_m: None,
                };
                match execute_harvest(client, &harvest_params, ctx).await {
                    Ok(_) => {
                        harvested_rounds += 1;
                        mined_any = true;
                        break 'rocks;
                    }
                    Err(err) if err.is::<Interrupted>() => return Err(err),
                    Err(err) => {
                        tried.push(format!("{asteroid} ({}): {err:#}", rock.regolith_name));
                    }
                }
            }
        }
        if !mined_any {
            let missing_names: Vec<&str> = plan.missing_materials.iter().map(|m| m.material.as_str()).collect();
            let reason = format!(
                "cannot acquire \"{}\": no reachable rock for {} ({})",
                plan.goal,
                missing_names.join(", "),
                tried.join("; ")
            );
            ctx.options.log_decision("acquire_blocked", json!({"item": &plan.goal, "reason": &reason}));
            ctx.options.say(&reason);
            bail!("{reason}");
        }
    }

    bail!("acquire \"{item}\" reached max rounds ({rounds}) before completing")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::RunOptions;
    use gmind_client::MockClient;

    #[tokio::test]
    async fn acquire_without_loot_grant_never_opens_wrecks_and_reports_missing_material() {
        let mut client = MockClient::new();
        client.set_default(
            "list_industry",
            json!({"modules": [{"module_id": 88, "name": "Emergency Printer", "online": true}]}),
        );
        client.set_default(
            "list_recipes",
            json!({
                "recipes": [{
                    "recipe_id": 342,
                    "output_name": "Displacement Shield",
                    "output_qty": 1.0,
                    "inputs_per_run": [
                        {"type_name": "Brine", "per_run": 5.0}
                    ]
                }]
            }),
        );
        client.set_default("list_cargo", json!({"items": []}));

        let options = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &options);
        let err = execute_acquire(&mut client, "Displacement Shield", 1, false, false, None, 3, &mut ctx)
            .await
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("looting was not allowed"), "{msg}");
        assert!(msg.contains("Brine"), "{msg}");
        assert!(
            !client
                .history()
                .iter()
                .any(|c| matches!(c.command.as_str(), "loot" | "open_container" | "take_item" | "jettison")),
            "must never call any loot/jettison RPC without loot grant: {:?}",
            client.history()
        );
    }
}
