//! Multi-lookout guarded `WreckRound` salvage executor.
//!
//! Pre-loots immediately visible Spawn Containers within `nearby_m`, visits each lookout vantage
//! point (checking fuel reserve and refueling when enabled), directional-scans each beacon, locks
//! newly discovered Spawn Container 3D positions via `get_direction`, ranks wrecks by expected
//! salvage yield per minute, skips wrecks guarded by NPC raiders within 40 km, frees cargo room
//! from cheap junk via `make_loot_room`, and returns to `return_to`. Any of these legs that is
//! longer than `cast_over_m` goes by cast, and the ship flies only what is left after landing.

use crate::exec::ExecContext;
use crate::exec::dock::{execute_refuel, loot_with_room};
use crate::exec::nav::{safe_unit_toward, travel_point_multihop};
use crate::resolve::parse_vec3;
use crate::runner::{RunOptions, execute_cast, handle_inflight_abort};
use crate::safety::{SafetyVerdict, evaluate_inflight, read_safety_snapshot};
use crate::step::WreckLookout;
use anyhow::{Context, Result};
use ghost_world::shapes::{Vec3, add, norm, scale, sub};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// Default NPC raider skip radius (m) around a wreck inside `WreckRound`.
pub const WRECK_RAIDER_SKIP_RANGE_M: f64 = 40_000.0;
/// Default fuel reserve floor (kg) maintained before launching out to a lookout.
pub const DEFAULT_FUEL_FLOOR_KG: f64 = 350.0;
/// Default nearby pre-loot sweep radius (m).
pub const DEFAULT_NEARBY_WRECK_SWEEP_M: f64 = 160_000.0;
/// Distance threshold (m) above which a cast leg beats multi-hop Leap.
pub const DEFAULT_CAST_OVER_M: f64 = 370_000.0;

/// Expected salvage score (Feral Data equivalents) by container type name.
pub fn expected_wreck_yield(type_name: &str) -> f64 {
    let low = type_name.to_ascii_lowercase();
    if low.contains("military") || low.contains("expedition") {
        4.0
    } else if low.contains("miner") || low.contains("scout") || low.contains("industrial") {
        2.5
    } else if low.contains("freighter") || low.contains("cargo") {
        1.5
    } else {
        2.0
    }
}

/// Estimates expected salvage per minute for reaching a wreck at `dist_m` away.
pub fn wreck_fd_per_min(type_name: &str, dist_m: f64, cast_over_m: f64) -> f64 {
    let yield_fd = expected_wreck_yield(type_name);
    let travel_s = if dist_m > cast_over_m {
        115.0
    } else {
        (dist_m / 3_500.0).max(15.0) + 15.0
    };
    yield_fd / (travel_s / 60.0)
}

async fn nearby_raider_within(client: &mut impl GhostClient, range_m: f64) -> Option<(String, f64)> {
    let ships = client.call("list_ships", json!({})).await.ok()?;
    ships["ships"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|s| {
            let is_npc = s["npc"].as_bool().unwrap_or(false)
                || s["category_id"].as_i64() == Some(11)
                || s["category_name"].as_str() == Some("Entity");
            let is_player = s["pilot_name"]
                .as_str()
                .is_some_and(|p| !p.trim().is_empty())
                && !s["npc"].as_bool().unwrap_or(false);
            is_npc && !is_player
        })
        .filter_map(|s| {
            let d = s["distance"].as_f64()?;
            if d > 0.0 && d <= range_m {
                let name = s["name"]
                    .as_str()
                    .filter(|n| !n.trim().is_empty())
                    .or_else(|| s["type_name"].as_str().filter(|n| !n.trim().is_empty()))
                    .unwrap_or("NPC raider")
                    .to_owned();
                Some((name, d))
            } else {
                None
            }
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

async fn queue_visible_wrecks(
    client: &mut impl GhostClient,
    range_m: f64,
    ctx: &ExecContext<'_>,
    found: &mut BTreeMap<String, (String, Vec3)>,
) -> usize {
    let Ok(ship) = client.call("get_ship_state", json!({})).await else {
        return 0;
    };
    let Some(here) = parse_vec3(&ship["position"]) else {
        return 0;
    };
    let Ok(nearby) = client
        .call(
            "list_nearby",
            json!({"distance": range_m, "skip_category_ids": [2]}),
        )
        .await
    else {
        return 0;
    };

    let mut added = 0usize;
    for obj in nearby["objects"].as_array().into_iter().flatten() {
        let is_wreck = obj["group_name"] == "Spawn Container"
            || obj["type_name"].as_str().is_some_and(|n| {
                n.contains("Wreck") || n.contains("Container") || n.contains("Cache")
            });
        if !is_wreck {
            continue;
        }
        let Some(bid) = obj["ball_id"]
            .as_str()
            .map(str::to_owned)
            .or_else(|| obj["ball_id"].as_u64().map(|n| n.to_string()))
        else {
            continue;
        };
        if ctx.emptied_containers.contains(&bid) || found.contains_key(&bid) {
            continue;
        }
        let kind = obj["type_name"]
            .as_str()
            .unwrap_or("Spawn Container")
            .to_owned();
        let pos = if let Ok(d) = client.call("get_direction", json!({"ball_id": bid})).await
            && let Some(dir) = parse_vec3(&d["direction"])
        {
            let dist = d["centre_distance"]
                .as_f64()
                .or_else(|| d["distance"].as_f64())
                .or_else(|| obj["distance"].as_f64())
                .unwrap_or(0.0);
            add(here, scale(dir, dist))
        } else {
            here
        };
        found.insert(bid, (kind, pos));
        added += 1;
    }
    added
}

/// Parameters for `execute_wreck_round`.
pub struct WreckRoundParams<'a> {
    pub lookouts: &'a [WreckLookout],
    pub return_to: Option<[f64; 3]>,
    pub room: Option<f64>,
    pub standoff_m: Option<f64>,
    pub refuel: Option<bool>,
    pub fuel_floor_kg: Option<f64>,
    pub min_fd_per_min: Option<f64>,
    pub cast_over_m: Option<f64>,
    pub nearby_m: Option<f64>,
    pub scanner_id: Option<u64>,
    pub skip_ids: &'a [String],
}

/// When and how `go_to` casts instead of flying.
struct CastLegs<'a> {
    over_m: f64,
    refuel: bool,
    options: &'a RunOptions,
}

/// Goes to within `gap_m` of `point`, by cast first when it is farther than `casts.over_m`.
async fn go_to(
    client: &mut impl GhostClient,
    point: Vec3,
    gap_m: f64,
    stop_when_shaded: bool,
    casts: &CastLegs<'_>,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let ship = client.call("get_ship_state", json!({})).await?;
    let here = parse_vec3(&ship["position"]).context("ship position unavailable")?;
    if norm(sub(point, here)) > casts.over_m {
        Box::pin(execute_cast(
            client,
            None,
            Some(point),
            None,
            casts.refuel,
            ctx.baseline_hull_damage,
            casts.options,
        ))
        .await?;
    }
    travel_point_multihop(client, point, gap_m, stop_when_shaded, ctx).await?;
    Ok(())
}

/// Executes `Step::WreckRound`.
pub async fn execute_wreck_round(
    client: &mut impl GhostClient,
    params: &WreckRoundParams<'_>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let room_m3 = params.room.unwrap_or(60.0);
    let standoff_m = params.standoff_m.unwrap_or(1_500.0);
    let refuel_enabled = params.refuel != Some(false);
    let fuel_floor_kg = params.fuel_floor_kg.unwrap_or(DEFAULT_FUEL_FLOOR_KG);
    let min_fd_per_min = params.min_fd_per_min.unwrap_or(0.0);
    let cast_over_m = params.cast_over_m.unwrap_or(DEFAULT_CAST_OVER_M);
    let nearby_m = params.nearby_m.unwrap_or(DEFAULT_NEARBY_WRECK_SWEEP_M);
    let casts = CastLegs { over_m: cast_over_m, refuel: refuel_enabled, options: ctx.options };

    for sid in params.skip_ids {
        ctx.emptied_containers.insert(sid.clone());
    }

    let scanner_id: Option<Value> = if let Some(id) = params.scanner_id {
        Some(json!(id))
    } else {
        client
            .call("list_modules", json!({}))
            .await
            .ok()
            .and_then(|mods| {
                mods["modules"]
                    .as_array()?
                    .iter()
                    .find(|m| {
                        m["type_name"]
                            .as_str()
                            .is_some_and(|n| n.eq_ignore_ascii_case("Directional Scanner"))
                    })
                    .and_then(|m| m.get("module_id").cloned())
            })
    };
    if !params.lookouts.is_empty() && scanner_id.is_none() {
        anyhow::bail!("wreck_round with lookouts requires an installed Directional Scanner");
    }

    if refuel_enabled {
        let _ = execute_refuel(client, None, None, None, None, ctx).await;
    }

    let mut total_looted = 0usize;
    let mut raider_skipped = 0usize;
    let mut low_fuel_abort = false;
    let mut found: BTreeMap<String, (String, Vec3)> = BTreeMap::new();

    if nearby_m > 0.0 {
        queue_visible_wrecks(client, nearby_m, ctx, &mut found).await;
    }

    for lookout in params.lookouts {
        if low_fuel_abort {
            break;
        }
        let snap = read_safety_snapshot(client, &ctx.options.limits).await?;
        if let SafetyVerdict::Refuse(reasons) =
            evaluate_inflight(&snap, ctx.baseline_hull_damage, &ctx.options.limits)
        {
            return Err(handle_inflight_abort(
                client,
                &snap,
                "aborted during wreck_round lookout",
                &reasons,
                ctx.options,
            )
            .await);
        }
        if snap.fuel > 0.0 && snap.fuel < fuel_floor_kg {
            low_fuel_abort = true;
            break;
        }

        go_to(client, lookout.point, 2_000.0, false, &casts, ctx).await?;
        if let Some(ref sid) = scanner_id {
            let here = client
                .call("get_ship_state", json!({}))
                .await
                .ok()
                .and_then(|s| parse_vec3(&s["position"]))
                .unwrap_or(lookout.point);
            for &beacon in &lookout.beacons {
                let aim = safe_unit_toward(here, beacon);
                let _ = client
                    .call(
                        "directional_scan",
                        json!({"module_id": sid, "angle": 45.0, "x": aim[0], "y": aim[1], "z": aim[2]}),
                    )
                    .await;
                let _ = client
                    .wait_event(&["scan_finished", "object_added"], ctx.options.poll_interval)
                    .await;
                queue_visible_wrecks(client, nearby_m.max(300_000.0), ctx, &mut found).await;
            }
        }
    }

    // Drain discovered wrecks in descending expected Feral Data / minute order.
    while !found.is_empty() {
        let snap = read_safety_snapshot(client, &ctx.options.limits).await?;
        let here = snap.position.unwrap_or([0.0; 3]);
        if snap.fuel > 0.0 && snap.fuel < fuel_floor_kg {
            low_fuel_abort = true;
            break;
        }
        let next = found
            .iter()
            .filter(|(id, _)| !ctx.emptied_containers.contains(*id))
            .map(|(id, (kind, pos))| {
                let dist = norm(sub(*pos, here));
                let score = wreck_fd_per_min(kind, dist, cast_over_m);
                (id.clone(), kind.clone(), *pos, score)
            })
            .filter(|(_, _, _, score)| *score >= min_fd_per_min)
            .max_by(|a, b| a.3.total_cmp(&b.3));

        let Some((id, _kind, pos, _score)) = next else {
            break;
        };
        found.remove(&id);

        go_to(client, pos, standoff_m, false, &casts, ctx).await?;

        if nearby_raider_within(client, WRECK_RAIDER_SKIP_RANGE_M)
            .await
            .is_some()
        {
            ctx.emptied_containers.insert(id);
            raider_skipped += 1;
            continue;
        }

        if loot_with_room(client, &id, room_m3, ctx).await? {
            total_looted += 1;
        }
        if nearby_m > 0.0 {
            queue_visible_wrecks(client, nearby_m, ctx, &mut found).await;
        }
    }

    let mut returned = false;
    if let Some(ret) = params.return_to {
        let home_options = RunOptions { exempt_from_bingo: true, ..ctx.options.clone() };
        let casts = CastLegs { options: &home_options, ..casts };
        go_to(client, ret, 500.0, true, &casts, ctx).await?;
        returned = true;
    }

    Ok(json!({
        "lookouts": params.lookouts.len(),
        "total_looted": total_looted,
        "raider_skipped": raider_skipped,
        "low_fuel_abort": low_fuel_abort,
        "returned": returned,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::LeapGame;
    use gmind_client::MockClient;
    use std::time::Duration;

    #[tokio::test]
    async fn wreck_round_casts_to_far_lookouts_and_wrecks_and_home_below_the_fuel_floor() {
        let home = [500_000.0, 0.0, 0.0];
        let garden = [128.0e9, 0.0, 0.0];
        let second = add(garden, [0.0, 0.0, 836_000.0]);
        let wreck = add(garden, [0.0, 0.0, -250_000.0]);
        let mut game = LeapGame::new(home, garden, 72.0);
        game.wreck = Some(wreck);
        // Three casts leave 605 kg, and the floor (530 kg) would stop a fourth unless it goes home.
        game.fuel_kg = 1_100.0;
        let mut opts = RunOptions::default();
        opts.fuel_policy.bingo_enforce = Some(true);
        let mut ctx = ExecContext::new(0.0, &opts);
        let lookouts = [garden, second]
            .map(|point| WreckLookout { point, beacons: vec![add(point, [0.0, 90_000.0, 0.0])] });
        let out = execute_wreck_round(
            &mut game,
            &WreckRoundParams {
                lookouts: &lookouts,
                return_to: Some(home),
                room: None,
                standoff_m: None,
                refuel: None,
                fuel_floor_kg: None,
                min_fd_per_min: None,
                cast_over_m: None,
                nearby_m: None,
                scanner_id: None,
                skip_ids: &[],
            },
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!((&out["total_looted"], &out["returned"]), (&json!(1), &json!(true)), "{out}");
        assert_eq!(game.casts, [garden, second, wreck, home]);
        assert!(game.longest_flight_m <= DEFAULT_CAST_OVER_M, "{} m flown", game.longest_flight_m);
    }

    #[tokio::test]
    async fn wreck_round_scans_lookout_skips_raider_guarded_wreck_loots_safe_wreck_and_returns() {
        let mut client = MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": [0.0, 0.0, 0.0]}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 600.0}),
        );
        client.set_default(
            "list_modules",
            json!({"modules": [{"module_id": 99, "type_name": "Directional Scanner", "online": true}]}),
        );
        client.set_default("directional_scan", json!({"ok": true}));
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("stop", json!({"ok": true}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        client.set_default("list_cargo", json!({"containers": [{"container_id": 1, "capacity": 500.0, "free": 200.0, "dedicated": false}], "items": []}));
        client.set_default("loot", json!({"contents": ["Feral Data"]}));

        // Pre-loot nearby returns empty; after directional_scan returns 2 wrecks (w-high guarded by raider, w-safe clean).
        client.push_reply("list_nearby", json!({"objects": []}));
        client.set_default(
            "list_nearby",
            json!({
                "objects": [
                    {"ball_id": "w-high", "group_name": "Spawn Container", "type_name": "Military Wreck", "distance": 5_000.0},
                    {"ball_id": "w-safe", "group_name": "Spawn Container", "type_name": "Miner Wreck", "distance": 6_000.0}
                ]
            }),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 5_000.0, "distance": 5_000.0}),
        );
        // First wreck check sees an NPC raider at 25 km -> skipped; second wreck check is clean -> looted.
        // We queue enough clean list_ships for preflight/travel polls, then one raider on w-high's nearby_raider_within!
        client.push_reply("list_ships", json!({"ships": []})); // lookout snap
        client.push_reply("list_ships", json!({"ships": []})); // lookout travel
        client.push_reply("list_ships", json!({"ships": []})); // drain loop snap 1
        client.push_reply("list_ships", json!({"ships": []})); // w-high travel snap
        client.push_reply("list_ships", json!({"ships": []})); // w-high travel poll
        client.push_reply("list_ships", json!({"ships": []})); // w-high travel final
        client.push_reply(
            "list_ships",
            json!({"ships": [{"ball_id": "raider-1", "npc": true, "type_name": "Raider", "distance": 25_000.0}]}),
        ); // w-high raider check -> SKIP!
        client.set_default("list_ships", json!({"ships": []}));

        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);
        let lookouts = vec![WreckLookout {
            point: [1_000.0, 0.0, 0.0],
            beacons: vec![[50_000.0, 0.0, 0.0]],
        }];
        let out = execute_wreck_round(
            &mut client,
            &WreckRoundParams {
                lookouts: &lookouts,
                return_to: Some([0.0, 0.0, 0.0]),
                room: Some(60.0),
                standoff_m: Some(1_500.0),
                refuel: Some(false),
                fuel_floor_kg: Some(350.0),
                min_fd_per_min: None,
                cast_over_m: None,
                nearby_m: Some(160_000.0),
                scanner_id: None,
                skip_ids: &[],
            },
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(out["raider_skipped"], json!(1));
        assert_eq!(out["total_looted"], json!(1));
        assert_eq!(out["returned"], json!(true));
        let loot_calls: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "loot")
            .collect();
        assert_eq!(loot_calls.len(), 1);
        assert_eq!(loot_calls[0].arguments["ball_id"], json!("w-safe"));
    }
}
