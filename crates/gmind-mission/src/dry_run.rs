//! What a dry run tells of each step, without an order to the ship.

use crate::exec::pickup::{lootable_within, matching_loot_targets};
use crate::resolve::{
    DEFAULT_SHADE_CLEARANCE_M, compute_anti_sun_shade_point, find_nearest_occluder, resolve_mining_module,
    resolve_module, resolve_stargate, resolve_target,
};
use crate::runner::{DEFAULT_SHADE_SEARCH_M, OBJECT_GAP_M, POINT_GAP_M, RunOptions, StepOutcome};
use crate::step::{ModuleTarget, Step, Target, TypeTarget};
use anyhow::{Result, bail};
use gmind_client::GhostClient;
use serde_json::json;

pub(crate) async fn plan_step_dry_run(
    client: &mut impl GhostClient,
    idx: usize,
    step: &Step,
    options: &RunOptions,
) -> Result<StepOutcome> {
    let detail = match step {
        Step::Travel {
            target: Some(target),
            gap,
            shade,
            ..
        } => {
            let resolved = resolve_target(client, target).await?;
            if *shade == Some(true) {
                let geom = compute_anti_sun_shade_point(
                    client,
                    &resolved.ball_id,
                    gap.unwrap_or(DEFAULT_SHADE_CLEARANCE_M),
                )
                .await?;
                json!({
                    "action": "fly_to_shade",
                    "target_ball_id": resolved.ball_id,
                    "target_type": resolved.type_name,
                    "target_category": resolved.category_name,
                    "target_distance_m": resolved.distance_m.round(),
                    "shade_point": geom.shade_point,
                    "flight_distance_m": geom.distance_from_ship_m.round(),
                })
            } else {
                json!({
                    "action": "fly_to_object",
                    "target_ball_id": resolved.ball_id,
                    "target_type": resolved.type_name,
                    "distance_m": resolved.distance_m.round(),
                    "gap_m": gap.unwrap_or(OBJECT_GAP_M),
                })
            }
        }
        Step::Travel {
            point: Some(point),
            gap,
            ..
        }
        | Step::Route { point, gap } => json!({
            "action": "fly_to_point",
            "point": point,
            "gap_m": gap.unwrap_or(POINT_GAP_M),
        }),
        Step::Recharge { to } => {
            let vitals = client.call("get_vitals", json!({})).await?;
            let current = vitals["capacitor"].as_f64().unwrap_or(0.0);
            json!({"action": "recharge", "current_mj": current, "target_mj": to})
        }
        Step::TakeNearby {
            object_type,
            count,
            radius,
        } => {
            let r = radius.unwrap_or(30_000.0);
            let limit = count.unwrap_or(1);
            let nearby = client
                .call("list_nearby", json!({"distance": r, "skip_category_ids": [2]}))
                .await?;
            let found: Vec<String> = nearby["objects"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|o| {
                    o["type_name"]
                        .as_str()
                        .is_some_and(|n| n.eq_ignore_ascii_case(object_type))
                })
                .filter_map(|o| {
                    o["ball_id"]
                        .as_str()
                        .map(str::to_owned)
                        .or_else(|| o["ball_id"].as_u64().map(|n| n.to_string()))
                })
                .take(limit)
                .collect();
            json!({"action": "take_nearby", "type": object_type, "matched": found.len(), "targets": found})
        }
        Step::LootNearby {
            object_type,
            radius,
            ..
        } => {
            let lootable = lootable_within(client, radius.unwrap_or(30_000.0)).await?;
            let found = matching_loot_targets(&lootable, object_type.as_deref());
            let found: Vec<String> = found.into_iter().map(|(ball_id, _)| ball_id).collect();
            json!({"action": "loot_nearby", "type": object_type, "matched": found.len(), "targets": found})
        }
        Step::Shade { radius, clearance } => {
            let temp = client.call("get_temperature", json!({})).await?;
            let ext = temp["external"].as_f64().unwrap_or(0.0);
            if ext < options.limits.sunlit_k {
                json!({"action": "already_shaded", "external_k": ext})
            } else {
                let occluder =
                    find_nearest_occluder(client, radius.unwrap_or(DEFAULT_SHADE_SEARCH_M)).await?;
                let geom = compute_anti_sun_shade_point(
                    client,
                    &occluder.ball_id,
                    clearance.unwrap_or(DEFAULT_SHADE_CLEARANCE_M),
                )
                .await?;
                json!({
                    "action": "fly_to_shade",
                    "occluder_ball_id": occluder.ball_id,
                    "occluder_type": occluder.type_name,
                    "shade_point": geom.shade_point,
                    "flight_distance_m": geom.distance_from_ship_m.round(),
                })
            }
        }
        Step::Wait { seconds } => json!({"action": "wait", "seconds": seconds}),
        Step::Use { item_type } => json!({"action": "use_item", "type": item_type}),
        Step::Refuel { amount, fuel_type, .. } => {
            json!({"action": "refuel", "amount": amount, "fuel_type": fuel_type})
        }
        Step::SetModuleOnline { module, online } => {
            let resolved = resolve_module(client, module).await?;
            json!({
                "action": "set_module_online",
                "module_id": resolved.module_id,
                "type_name": resolved.type_name,
                "online": online,
            })
        }
        Step::Dock { target, take, stay } => {
            let resolved = resolve_target(client, target).await?;
            json!({
                "action": "dock",
                "target_ball_id": resolved.ball_id,
                "target_type": resolved.type_name,
                "take": take,
                "stay": stay,
            })
        }
        Step::Undock {} => json!({"action": "undock"}),
        Step::BoardShip { target } => {
            let resolved = resolve_target(client, target).await?;
            json!({
                "action": "board_ship",
                "target_ball_id": resolved.ball_id,
                "target_name": resolved.name,
            })
        }
        Step::SetAssemblyPower { target, on } => {
            let resolved = resolve_target(client, target).await?;
            json!({
                "action": "set_assembly_power",
                "target_ball_id": resolved.ball_id,
                "target_name": resolved.name,
                "on": on,
            })
        }
        Step::SetAssemblyModuleOnline {
            target,
            module,
            online,
        } => {
            let resolved = resolve_target(client, target).await?;
            json!({
                "action": "set_assembly_module_online",
                "target_ball_id": resolved.ball_id,
                "target_name": resolved.name,
                "module": module.describe(),
                "online": online,
            })
        }
        Step::Install { module_type } => json!({"action": "install_module", "type": module_type}),
        Step::InstallExterior {
            module_type,
            facing,
        } => json!({"action": "install_exterior_module", "type": module_type, "facing": facing}),
        Step::Uninstall { module_type } => {
            json!({"action": "uninstall_module", "type": module_type})
        }
        Step::Cast {
            gate_to,
            point,
            target_id,
            refuel,
            ..
        } => {
            let dest = if let Some(g) = gate_to {
                let gate = resolve_stargate(client, g).await?;
                json!({"gate_to": g, "target_id": gate.target_id, "distance_m": gate.distance_m})
            } else if let Some(p) = point {
                json!({"point": p})
            } else {
                json!({"target_id": target_id})
            };
            json!({"action": "cast", "destination": dest, "refuel": refuel})
        }
        Step::LaidCast { system, point, size_ls, along } => {
            json!({"action": "laid_cast", "system": system, "point": point, "size_ls": size_ls, "along": along})
        }
        Step::Jump { gate_to, target } => {
            let dest = if let Some(g) = gate_to {
                let gate = resolve_stargate(client, g).await?;
                json!({"gate_to": g, "ball_id": gate.ball_id})
            } else if let Some(t) = target {
                let resolved = resolve_target(client, t).await?;
                json!({"ball_id": resolved.ball_id, "type": resolved.type_name})
            } else {
                json!(null)
            };
            json!({"action": "jump", "destination": dest})
        }
        Step::Harvest {
            kind,
            target,
            stock,
            max_cuts,
            ..
        } => {
            let miner = resolve_mining_module(client).await?;
            let rock = match target {
                Some(t) => resolve_target(client, t).await?,
                None => {
                    resolve_target(
                        client,
                        &Target::ByType(TypeTarget {
                            type_name: kind.clone(),
                            max_distance: None,
                        }),
                    )
                    .await?
                }
            };
            json!({
                "action": "harvest",
                "module": miner.type_name,
                "rock_ball_id": rock.ball_id,
                "stock": stock,
                "max_cuts": max_cuts,
            })
        }
        Step::Craft {
            module,
            module_id,
            recipe_id,
            runs,
            fit,
            ..
        } => {
            let mtarget = match (module, module_id) {
                (Some(m), _) => m.clone(),
                (None, Some(id)) => ModuleTarget::ById(*id),
                (None, None) => bail!("craft step {idx} requires module or module_id"),
            };
            let resolved = resolve_module(client, &mtarget).await?;
            json!({
                "action": "craft",
                "module": resolved.type_name,
                "module_id": resolved.module_id,
                "recipe_id": recipe_id,
                "runs": runs,
                "fit": fit,
            })
        }
        Step::FinishOrders { among_players } => {
            json!({"action": "finish_orders", "among_players": among_players})
        }
        Step::StaticCast { target } => {
            let resolved = resolve_target(client, target).await?;
            json!({
                "action": "static_cast",
                "target_ball_id": resolved.ball_id,
                "target_name": resolved.type_name,
            })
        }
        Step::ScoutSystem {
            expect_system,
            refuel,
        } => {
            json!({"action": "scout_system", "expect_system": expect_system, "refuel": refuel})
        }
        Step::Backtrack { distance, log_path } => {
            json!({"action": "backtrack", "distance": distance, "log_path": log_path})
        }
        Step::GoHome {
            system_id,
            system_name,
            point,
            refuel,
            shade,
        } => {
            json!({
                "action": "go_home",
                "system_id": system_id.or(options.fuel_policy.home_system_id),
                "system_name": system_name.as_deref().or(options.fuel_policy.home_system_name.as_deref()),
                "point": point.or(options.fuel_policy.home_point),
                "refuel": refuel,
                "shade": shade,
            })
        }
        Step::CrecheExit {} => {
            json!({"action": "creche_exit"})
        }
        Step::Extract {
            want,
            seconds,
            return_to,
            cast_to,
            cast_target_id,
            cast_away,
        } => {
            json!({
                "action": "extract",
                "want": want,
                "seconds": seconds,
                "return_to": return_to,
                "cast_to": cast_to,
                "cast_target_id": cast_target_id,
                "cast_away": cast_away,
            })
        }
        Step::WreckRound {
            lookouts,
            return_to,
            room,
            repeat,
            ..
        } => {
            json!({
                "action": "wreck_round",
                "lookouts": lookouts.len(),
                "return_to": return_to,
                "room": room,
                "repeat": repeat,
            })
        }
        Step::KiteDrill {
            weapon,
            types,
            max_shots,
            offline_after,
            ..
        } => {
            json!({
                "action": "kite_drill",
                "weapon": weapon.as_deref().unwrap_or("Railgun"),
                "types": types,
                "max_shots": max_shots.unwrap_or(5),
                "offline_after": offline_after,
            })
        }
        Step::Travel {
            target: None,
            point: None,
            ..
        } => {
            bail!("travel step {idx} requires either target or point")
        }
        Step::Call {
            command, arguments, ..
        } => {
            json!({"action": "call", "command": command, "arguments": arguments})
        }
    };

    Ok(StepOutcome {
        index: idx,
        step: step.kind().into(),
        status: "dry_run".into(),
        detail,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::run_mission;
    use crate::runner::tests::seed_safe_space;
    use crate::step::parse_mission_str;
    use gmind_client::MockClient;
    use std::time::Duration;

    #[tokio::test]
    async fn dry_run_plans_asteroid_shade_without_mutating() {
        let mut client = MockClient::new();
        client.set_holds_lease(false);
        client.set_strict_lease_check(true);
        seed_safe_space(&mut client);

        let steps = parse_mission_str(
            r#"[
                {"do": "travel", "target": {"category": "Asteroid"}, "shade": true},
                {"do": "wait", "seconds": 10}
            ]"#,
        )
        .unwrap();

        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                dry_run: true,
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();

        assert!(report.dry_run);
        assert_eq!(report.steps.len(), 2);
        assert_eq!(report.steps[0].detail["action"], "fly_to_shade");
        assert_eq!(report.steps[0].detail["target_ball_id"], "ast-1");
        assert!(!client.history().iter().any(|c| c.command == "fly_to"));
    }
}
