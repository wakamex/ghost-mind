//! What a dry run tells of each step, without an order to the ship.

use crate::exec::jump::{Gate, casts_to_gate};
use crate::exec::pickup::{left_at, lootable_within, matching_loot_targets, wants_cargo_container};
use crate::exec::shade;
use crate::resolve::{
    DEFAULT_SHADE_CLEARANCE_M, compute_anti_sun_shade_point, resolve_mining_module, resolve_module,
    resolve_module_for_online, resolve_stargate, resolve_target,
};
use crate::runner::{OBJECT_GAP_M, POINT_GAP_M, RunOptions, StepOutcome};
use crate::safety::read_safety_snapshot;
use crate::stack::MergedStep;
use crate::step::{FlightTo, ModuleTarget, Step, Target, TypeTarget};
use anyhow::{Context, Result, bail};
use gmind_client::GhostClient;
use serde_json::{Value, json};

/// Tells what each step would do. The game shows what is around the ship now, so a step whose target will be somewhere else
/// is told as `unseen`.
pub(crate) async fn preview(
    client: &mut impl GhostClient,
    steps: &[MergedStep],
    options: &RunOptions,
) -> Result<Vec<StepOutcome>> {
    let mut outcomes = Vec::with_capacity(steps.len());
    for (idx, MergedStep { mission_id, step, .. }) in steps.iter().enumerate() {
        let before = || steps[..idx].iter().map(|merged| &merged.step);
        let is_unseen = match step {
            // The game shows the gates of the whole system.
            Step::Cast { gate_to: Some(_), .. } | Step::Jump { gate_to: Some(_), .. } => before().any(Step::leaves_system),
            _ => has_target_nearby(step) && before().any(Step::goes_far),
        };
        let mut detail = match is_unseen {
            true => json!({"action": step.action(), "unseen": true}),
            false => plan_step_dry_run(client, step, options).await?,
        };
        match step {
            Step::Cast { .. } => detail["casts"] = json!(1),
            Step::Jump { gate_to, .. } => {
                let casts = casts_to_gate(gate_to.as_deref(), detail["casts"] == 1, before());
                detail["casts"] = json!(u8::from(casts));
            }
            _ => {}
        }
        let (mission, step, status) = (mission_id.clone(), step.kind().into(), "dry_run".into());
        outcomes.push(StepOutcome { mission, index: idx, step, status, detail });
    }
    Ok(outcomes)
}

/// Whether the target of a step is something that the game shows only near the ship.
fn has_target_nearby(step: &Step) -> bool {
    matches!(
        step,
        Step::Flight(FlightTo::Object { .. })
            | Step::Flight(FlightTo::Shade { .. })
            | Step::Acquire { .. }
            | Step::Harvest { .. }
            | Step::TakeNearby { .. }
            | Step::LootNearby { .. }
            | Step::CanTake { .. }
            | Step::Flight(FlightTo::Dock { .. })
            | Step::BoardShip { .. }
            | Step::SetAssemblyPower { .. }
            | Step::SetAssemblyModuleOnline { .. }
            | Step::StaticCast { .. }
            | Step::Jump { .. }
    )
}

async fn plan_step_dry_run(client: &mut impl GhostClient, step: &Step, options: &RunOptions) -> Result<Value> {
    let detail = match step {
        Step::Flight(FlightTo::Object {
            target,
            gap,
            shade,
            until,
            ..
        }) => {
            let gap = until.map(|end| end.gap_m()).or(*gap);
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
        Step::Flight(FlightTo::Point { point, gap, .. }) => json!({
            "action": "fly_to_point",
            "point": point,
            "gap_m": gap.unwrap_or(POINT_GAP_M),
        }),
        Step::Flight(FlightTo::Outside { gap, .. }) => json!({
            "action": "route_outside",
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
            at,
            ..
        } => {
            let kind = object_type.as_deref();
            let found: Vec<String> = if let Some(at) = at {
                let here = read_safety_snapshot(client, &options.limits).await?.position;
                let here = here.context("ship position unavailable")?;
                let radius_m = radius.unwrap_or(gmind_spec::kills::LEFT_WITHIN_M);
                left_at(client, *at, radius_m, here, kind).await?.into_iter().map(|(ball_id, ..)| ball_id).collect()
            } else {
                let lootable = lootable_within(client, radius.unwrap_or(30_000.0), wants_cargo_container(kind)).await?;
                matching_loot_targets(&lootable, kind).into_iter().map(|(ball_id, _)| ball_id).collect()
            };
            json!({"action": "loot_nearby", "type": object_type, "matched": found.len(), "targets": found})
        }
        Step::CanPut { items, require_friend, clear_m } => json!({
            "action": "can_put",
            "items": items,
            "require_friend": require_friend.unwrap_or(true),
            "clear_m": clear_m.unwrap_or(crate::exec::can::CAN_THREAT_RANGE_M),
        }),
        Step::CanTake { ball_id } => json!({
            "action": "can_take",
            "ball_id": ball_id,
        }),
        Step::Flight(FlightTo::Shade { radius, .. }) => {
            let snap = read_safety_snapshot(client, &options.limits).await?;
            shade::preview(client, &snap, *radius, options).await
        }
        Step::Wait { seconds, reason, until, power_off } => {
            let mut v = json!({"action": "wait", "seconds": seconds});
            if let Some(r) = reason {
                v["reason"] = json!(r);
            }
            if let Some(u) = until {
                v["until"] = json!(u);
            }
            if *power_off {
                v["power_off"] = json!(true);
            }
            v
        }
        Step::Use { item_type } => json!({"action": "use_item", "type": item_type}),
        Step::CreateCrown { memory_ids } => json!({
            "action": "create_crown",
            "memory_ids": memory_ids,
        }),
        Step::CrownShell {
            module,
            item_id,
            crown_id,
        } => json!({
            "action": "crown_shell",
            "module": module.as_ref().map(ModuleTarget::describe),
            "item_id": item_id,
            "crown_id": crown_id,
        }),
        Step::Refuel { amount, fuel_type, .. } => {
            json!({"action": "refuel", "amount": amount, "fuel_type": fuel_type})
        }
        Step::SetModuleOnline { module, online } => {
            let resolved = resolve_module_for_online(client, module, *online).await?;
            json!({
                "action": "set_module_online",
                "module_id": resolved.module_id,
                "type_name": resolved.type_name,
                "online": online,
            })
        }
        Step::LoadCharge { module, charge, charges, only_empty } => {
            json!({
                "action": "load_charge",
                "module": module,
                "charge": charge,
                "charges": charges,
                "only_empty": only_empty,
            })
        }
        Step::Flight(FlightTo::Dock {
            target,
            take,
            stay,
            connect,
            ship_port,
            target_port,
        }) => {
            let resolved = resolve_target(client, target).await?;
            let mut out = json!({
                "action": "dock",
                "target_ball_id": resolved.ball_id,
                "target_type": resolved.type_name,
                "take": take,
                "stay": stay,
                "connect": connect,
            });
            if let Some(sp) = ship_port {
                out["ship_port"] = json!(sp);
            }
            if let Some(tp) = target_port {
                out["target_port"] = json!(tp);
            }
            out
        }
        Step::Undock {} => json!({"action": "undock"}),
        Step::BoardShip { target, allow_no_hatch } => {
            let resolved = resolve_target(client, target).await?;
            let mut out = json!({
                "action": "board_ship",
                "target_ball_id": resolved.ball_id,
                "target_name": resolved.name,
            });
            if *allow_no_hatch {
                out["allow_no_hatch"] = json!(true);
            } else {
                match crate::exec::dock::check_leaving_hull_hatch(client).await {
                    crate::exec::dock::HatchCheck::Linked => {
                        out["hatch_check"] = json!("linked");
                    }
                    crate::exec::dock::HatchCheck::Unknown(note) => {
                        out["hatch_check"] = json!("unknown");
                        out["hatch_note"] = json!(note);
                    }
                    crate::exec::dock::HatchCheck::Missing(why) => {
                        bail!("{why}");
                    }
                }
            }
            out
        }
        Step::CutShip {
            target,
            until,
            weapons,
            least_hull,
            allow_piloted,
            allow_friend,
        } => {
            let resolved = resolve_target(client, target).await?;
            json!({
                "action": "cut_ship",
                "target_ball_id": resolved.ball_id,
                "target_name": resolved.name,
                "until": until,
                "weapons": weapons.as_ref().map(|w| w.iter().map(ModuleTarget::describe).collect::<Vec<_>>()),
                "least_hull": least_hull,
                "allow_piloted": allow_piloted.unwrap_or(false),
                "allow_friend": allow_friend.unwrap_or(false),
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
        Step::RenameShip { name } => json!({"action": "rename_ship", "name": name}),
        Step::Respawn { at, system, modules, cargo, timeout_s } => json!({
            "action": "respawn",
            "at": at,
            "system": system,
            "modules": modules,
            "cargo": cargo,
            "timeout_s": timeout_s,
        }),
        Step::Shield { up, beside_parked } => {
            json!({"action": "shield", "up": up, "beside_parked": beside_parked})
        }
        Step::Install {
            module_type,
            from_module,
            section_id,
            delivered,
            spot,
        } => json!({
            "action": "install_module",
            "type": module_type,
            "from_module": from_module.as_ref().map(ModuleTarget::describe),
            "section_id": section_id,
            "delivered": delivered,
            "spot": spot,
        }),
        Step::InstallExterior {
            module_type,
            facing,
            section_id,
            delivered,
            spot,
        } => json!({
            "action": "install_exterior_module",
            "type": module_type,
            "facing": facing,
            "section_id": section_id,
            "delivered": delivered,
            "spot": spot,
        }),
        Step::MoveModule {
            module,
            section_id,
            spot,
        } => json!({
            "action": "move_module",
            "module": module.describe(),
            "section_id": section_id,
            "spot": spot,
        }),
        Step::DeliverSection {
            module,
            section_id,
            connector_id,
            item_connector,
            rotation,
        } => json!({
            "action": "deliver_section",
            "module": module.describe(),
            "section_id": section_id,
            "connector_id": connector_id,
            "item_connector": item_connector,
            "rotation": rotation,
        }),
        Step::DetachSection {
            section_id,
            module_id,
            connector_id,
            merged,
            confirm,
            expected_sections_leaving,
            expected_section_ids,
            allow_groups_lost,
            allow_links_cut,
        } => json!({
            "action": "detach_section",
            "section_id": section_id,
            "module_id": module_id,
            "connector_id": connector_id,
            "merged": merged,
            "confirm": confirm,
            "expected_sections_leaving": expected_sections_leaving,
            "expected_section_ids": expected_section_ids,
            "allow_groups_lost": allow_groups_lost,
            "allow_links_cut": allow_links_cut,
        }),
        Step::LinkModules {
            source,
            target,
            swap_off,
        } => json!({
            "action": "link_modules",
            "source": source.describe(),
            "target": target.describe(),
            "swap_off": swap_off.as_ref().map(ModuleTarget::describe),
        }),
        Step::UnlinkModules { source, target } => json!({
            "action": "unlink_modules",
            "source": source.describe(),
            "target": target.describe(),
        }),
        Step::MoveCargo {
            item_type,
            item_id,
            container_id,
            container,
            quantity,
            merged,
        } => json!({
            "action": "move_to_container",
            "type": item_type,
            "item_id": item_id,
            "container_id": container_id,
            "container": container,
            "quantity": quantity,
            "merged": merged,
        }),
        Step::MergeSection {
            ball_id,
            max_exterior,
            allow_overloaded,
        } => json!({
            "action": "merge_section",
            "ball_id": ball_id,
            "max_exterior": max_exterior,
            "allow_overloaded": allow_overloaded,
        }),
        Step::Uninstall {
            module_type,
            module_id,
            merged,
        } => {
            json!({"action": "uninstall_module", "type": module_type, "module_id": module_id, "merged": merged})
        }
        Step::Cast {
            gate_to,
            point,
            target_id,
            refuel,
            along,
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
            json!({"action": "cast", "destination": dest, "refuel": refuel, "along": along})
        }
        Step::LaidCast { system, point, size_ls, along, beside_parked, one_way, min_chance } => {
            json!({"action": "laid_cast", "system": system, "point": point, "size_ls": size_ls, "along": along, "beside_parked": beside_parked, "one_way": one_way, "min_chance": min_chance})
        }
        Step::DuoCast { role, partner, gate_to, point, target_id, refuel, gap_m, wait_s } => {
            let dest = if let Some(g) = gate_to {
                let gate = resolve_stargate(client, g).await?;
                json!({"gate_to": g, "target_id": gate.target_id, "distance_m": gate.distance_m})
            } else if let Some(p) = point {
                json!({"point": p})
            } else {
                json!({"target_id": target_id})
            };
            json!({
                "action": "duo_cast",
                "role": role,
                "partner": partner,
                "destination": dest,
                "refuel": refuel,
                "gap_m": gap_m.unwrap_or(crate::exec::duo_cast::DEFAULT_CARRY_GAP_M),
                "wait_s": wait_s.unwrap_or(crate::exec::duo_cast::DEFAULT_WAIT_S),
            })
        }
        Step::WaitPeer {
            peer,
            mission,
            fail_on_peer_error,
            within_m,
            at_rest,
            system,
            timeout_s,
        } => json!({
            "action": "wait_peer",
            "peer": peer,
            "mission": mission,
            "fail_on_peer_error": fail_on_peer_error.unwrap_or(false),
            "within_m": within_m,
            "at_rest": at_rest.unwrap_or(false),
            "system": system,
            "timeout_s": timeout_s.unwrap_or(crate::exec::wait_peer::DEFAULT_WAIT_PEER_TIMEOUT_S),
        }),
        Step::Jump { gate_to, target } => {
            let gate = Gate::find(client, gate_to.as_deref(), target.as_ref()).await?;
            let dest = json!({"gate_to": gate_to, "ball_id": gate.ball_id, "distance_m": gate.distance_m});
            json!({"action": "jump", "destination": dest, "casts": u8::from(gate.takes_cast()?)})
        }
        Step::Acquire { item, count, fit, loot, room, max_rounds } => json!({
            "action": step.action(),
            "item": item,
            "count": count.unwrap_or(1),
            "fit": fit.unwrap_or(false),
            "loot": loot.unwrap_or(false),
            "room": room,
            "max_rounds": max_rounds.unwrap_or(crate::exec::bootstrap::DEFAULT_ACQUIRE_MAX_ROUNDS),
        }),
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
            leave,
            ..
        } => {
            let mtarget = match (module, module_id) {
                (Some(m), _) => m.clone(),
                (None, Some(id)) => ModuleTarget::ById(*id),
                (None, None) => bail!("craft requires module or module_id"),
            };
            let resolved = resolve_module(client, &mtarget).await?;
            json!({
                "action": "craft",
                "module": resolved.type_name,
                "module_id": resolved.module_id,
                "recipe_id": recipe_id,
                "runs": runs,
                "fit": fit,
                "leave": leave,
            })
        }
        Step::FinishOrders {
            among_players,
            jettison_uncollectable,
        } => {
            json!({
                "action": "finish_orders",
                "among_players": among_players,
                "jettison_uncollectable": jettison_uncollectable,
            })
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
        Step::ScanAround {
            scanner_id,
            point,
            direction,
            angle_deg,
        } => {
            json!({
                "action": "scan_around",
                "scanner_id": scanner_id,
                "point": point,
                "direction": direction,
                "angle_deg": angle_deg,
            })
        }
        Step::Look { range_m } => {
            json!({"action": "look", "range_m": range_m.unwrap_or(crate::exec::scan::MAX_LOOK_RANGE_M)})
        }
        Step::Inspect { command, arguments } => {
            json!({"action": "inspect", "command": command, "arguments": arguments})
        }
        Step::CastQuote { system, point, target_id, lanterns } => {
            json!({"action": "cast_quote", "system": system, "point": point, "target_id": target_id, "lanterns": lanterns})
        }
        Step::Backtrack { distance, log_path } => {
            json!({"action": "backtrack", "distance": distance, "log_path": log_path})
        }
        Step::Flight(FlightTo::Home {
            system_id,
            system_name,
            point,
            refuel,
            shade,
        }) => {
            json!({
                "action": "go_home",
                "system_id": system_id.or(options.overlay.fuel.home_system_id),
                "system_name": system_name.as_deref().or(options.overlay.fuel.home_system_name.as_deref()),
                "point": point.or(options.overlay.fuel.home_point),
                "refuel": refuel,
                "shade": shade,
            })
        }
        Step::CrecheExit { outfit, require_leap, take_all, collect, may_drop, refuel } => {
            json!({
                "action": "creche_exit",
                "outfit": outfit.unwrap_or(true),
                "require_leap": require_leap.unwrap_or(false),
                "take_all": take_all.unwrap_or(false),
                "collect": collect,
                "may_drop": may_drop,
                "refuel": refuel.unwrap_or(crate::step::CrecheRefuel::Enabled(true)),
            })
        }
        Step::CrecheBay {} => json!({"action": "creche_bay"}),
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
            clear,
            avoid_zones,
            ..
        } => {
            json!({
                "action": "wreck_round",
                "lookouts": lookouts.as_ref().map(Vec::len),
                "return_to": return_to,
                "room": room,
                "repeat": repeat,
                "clear": clear,
                "avoid_zones": avoid_zones.len(),
            })
        }
        Step::KiteDrill {
            weapon,
            types,
            ship,
            max_shots,
            offline_after,
            follow_lead,
            alternate_follow_lead,
            launch_s,
            alternate_launch_s,
            unarmed,
            max_ship_mps,
            cross_mps,
            moves,
            pilot,
            hunt_players,
            min_hours,
            hunt,
            lookouts,
            pack,
            opportunistic,
            max_death_chance,
            spar,
            ..
        } => {
            json!({
                "action": step.action(),
                "weapon": weapon.as_ref().map_or_else(|| json!("Railgun"), |weapon| json!(weapon)),
                "types": types,
                "ship": ship,
                "max_shots": max_shots.unwrap_or(5),
                "offline_after": offline_after,
                "follow_lead": *follow_lead == Some(true),
                "alternate_follow_lead": *alternate_follow_lead == Some(true),
                "launch_s": launch_s.unwrap_or(crate::exec::combat::LAUNCH_S),
                "alternate_launch_s": alternate_launch_s,
                "unarmed": *unarmed == Some(true),
                "opportunistic": *opportunistic == Some(true),
                // A drill that moves fires at any speed unless the step says otherwise.
                "max_ship_mps": max_ship_mps.or(moves.is_none().then_some(crate::exec::combat::CRUISE_MPS)),
                "cross_mps": cross_mps,
                "moves": moves,
                "pilot": pilot,
                "hunt_players": *hunt_players == Some(true),
                "min_hours": min_hours,
                "hunt": hunt,
                "lookouts": lookouts,
                "pack": pack,
                "max_death_chance": max_death_chance,
                "spar_with": spar.as_ref().map(|spar| &spar.with),
            })
        }
        Step::Weave { spar, weave_deg, .. } => {
            json!({"action": "weave", "spar_with": spar.with, "weave_deg": weave_deg.unwrap_or(30.0)})
        }
        Step::LeapBursts { bursts_s, repeats, throttles, clear_m } => json!({
            "action": "leap_bursts",
            "bursts_s": bursts_s.clone().unwrap_or_else(|| vec![0.25, 0.5, 1.0]),
            "repeats": repeats.unwrap_or(3),
            "throttles": throttles.clone().unwrap_or_else(|| vec![1.0, 0.0]),
            "clear_m": clear_m.unwrap_or(30_000.0),
        }),
        Step::Call {
            command, arguments, ..
        } => {
            json!({"action": "call", "command": command, "arguments": arguments})
        }
    };

    Ok(detail)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::LeapGame;
    use crate::resolve::add;
    use crate::runner::run_mission;
    use crate::runner::tests::seed_safe_space;
    use crate::step::parse_mission_str;
    use gmind_client::MockClient;
    use std::time::Duration;

    #[tokio::test(start_paused = true)]
    async fn a_dry_run_counts_the_casts_on_a_way_through_gates() {
        let gate = [500_000.0, 0.0, 0.0];
        let [to_b, to_c] = ["SYS-B", "SYS-C"].map(|system| json!({"do": "jump", "gate_to": system}));
        let [at_b, at_c] = ["SYS-B", "SYS-C"].map(|system| json!({"do": "cast", "gate_to": system}));
        let by_id = json!({"do": "cast", "target_id": 9});
        let by_ball = json!({"do": "jump", "target": "7001"});
        let to_point = json!({"do": "cast", "point": [9.0e9, 0.0, 0.0]});
        let harvest = json!({"do": "harvest", "kind": "Silicate", "yields": {"Silicate": 1}, "stock": 9});
        const FAR_M: f64 = 2.0e9;
        // The number of casts of each step, and a question mark where it looks for what only shows once the ship is there.
        for (away_m, way, expected) in [
            (400_000.0, vec![&to_b, &to_c, &harvest, &at_b], "0 1? ? 1?"),
            (FAR_M, vec![&to_b, &to_c, &to_point], "1 1? 1"),
            // The cast before a jump has brought the ship to the gate.
            (FAR_M, vec![&at_b, &to_b, &at_c, &to_c, &to_point], "1 0 1? 0? 1"),
            (FAR_M, vec![&by_id, &to_b], "1 0"),
            (FAR_M, vec![&at_b, &by_ball], "1 0?"),
            // It leaves the gate before it jumps.
            (400_000.0, vec![&to_point, &harvest, &to_b], "1 ? 1"),
        ] {
            let mut game = LeapGame::new(add(gate, [0.0, 0.0, away_m]), gate, 0.0);
            game.gate = Some((gate, 18_200.0));
            let steps = parse_mission_str(&json!(way).to_string()).unwrap();
            let options = RunOptions { dry_run: true, ..RunOptions::default() };
            let told = run_mission(&mut game, &steps, &options).await.unwrap().steps;
            let casts = |step: &StepOutcome| step.detail["casts"].as_u64().map(|casts| casts.to_string()).unwrap_or_default();
            let unseen = |step: &StepOutcome| if step.detail["unseen"] == true { "?" } else { "" };
            let told: Vec<_> = told.iter().map(|step| casts(step) + unseen(step)).collect();
            assert_eq!(told.join(" "), expected);
            assert_eq!((game.casts.len(), game.flown_from.len(), game.jump_stage()), (0, 0, 0));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_dry_run_looks_for_no_target_where_the_ship_is_not_yet() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        let harvest = json!({"do": "harvest", "kind": "Silicate", "yields": {"Silicate": 1}, "stock": 9});
        let options = RunOptions { dry_run: true, ..RunOptions::default() };
        let to_point = json!({"do": "cast", "point": [9.0e9, 0.0, 0.0], "along": ["Friend"]});
        for (steps, unseen) in [
            (json!([to_point, harvest, {"do": "wait", "seconds": 5, "reason": "hold_in_shade", "until": "timer_elapsed"}]), Some([false, true, false])),
            // Here is no such rock.
            (json!([harvest]), None),
        ] {
            let steps = parse_mission_str(&steps.to_string()).unwrap();
            let told = run_mission(&mut game, &steps, &options).await;
            match unseen {
                Some(unseen) => {
                    let told: Vec<_> = told.unwrap().steps.into_iter().map(|step| step.detail).collect();
                    assert_eq!(told.iter().map(|step| step["unseen"] == true).collect::<Vec<_>>(), unseen);
                    assert_eq!(told[0]["along"], json!(["Friend"]));
                }
                None => assert!(told.is_err()),
            }
        }
    }

    #[tokio::test]
    async fn dry_run_plans_asteroid_shade_without_mutating() {
        let mut client = MockClient::new();
        client.set_holds_lease(false);
        client.set_strict_lease_check(true);
        seed_safe_space(&mut client);

        let steps = parse_mission_str(
            r#"[
                {"do": "flight", "to": "object", "target": {"category": "Asteroid"}, "shade": true},
                {"do": "wait", "seconds": 10, "reason": "hold_in_shade", "until": "timer_elapsed"},
                {"do": "flight", "to": "shade"}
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
        assert_eq!(report.steps.len(), 3);
        assert_eq!(report.steps[0].detail["action"], "fly_to_shade");
        assert_eq!(report.steps[0].detail["target_ball_id"], "ast-1");
        assert_eq!(report.steps[2].detail["behind"], "ast-1");
        assert!(!client.history().iter().any(|c| c.command == "fly_to"));
    }
}
