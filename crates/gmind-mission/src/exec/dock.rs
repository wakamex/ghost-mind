//! Docking, refueling, and safe cargo-room management executors (`Refuel`, `Dock`, `make_loot_room`,
//! `loot_with_room`).

use crate::exec::ExecContext;
use crate::resolve::resolve_target;
use crate::runner::handle_inflight_abort;
use crate::safety::{SafetyVerdict, evaluate_inflight, read_safety_snapshot};
use crate::step::Target;
use anyhow::{Context, Result, bail};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::HashMap;

/// Strict allowlist of bulky, easily-replaced junk that may be jettisoned to free cargo room for
/// valuable salvage (rare loot, lenses, salves, fuel, and modules are never on this list).
/// Returns `(tier, floor_qty)`: lower tier drops first, and total quantity aboard never drops
/// below `floor_qty`.
pub fn loot_junk_rule(type_name: &str) -> Option<(u8, f64)> {
    match type_name {
        "Emergency Container" => Some((0, 0.0)),
        "Iron sulfide" => Some((1, 0.0)),
        "Serpentine" => Some((2, 0.0)),
        "Olivine" => Some((3, 60_000.0)),
        "Carbon" | "Pyroxene" => Some((4, 10_000.0)),
        "Feldspar" | "Silica" => Some((4, 1_000.0)),
        "Nickel-iron" => Some((5, 80_000.0)),
        _ => None,
    }
}

pub fn is_full_hold_error(reason: &str) -> bool {
    reason.contains("0.0 m3 free")
        || reason.contains("NotEnoughCargoSpace")
        || reason.contains("DestinationFull")
        || reason.contains("not enough cargo")
}

pub fn is_emptied_container_error(reason: &str) -> bool {
    let lower = reason.to_ascii_lowercase();
    lower.contains("container is emptied") || lower.contains("nothing left to take")
}

/// Frees at least `min_free_m3` in the largest non-dedicated cargo hold by jettisoning only whole
/// stacks on `loot_junk_rule` that remain above their per-material floor.
pub async fn make_loot_room(
    client: &mut impl GhostClient,
    min_free_m3: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<bool> {
    if min_free_m3 <= 0.0 {
        return Ok(false);
    }
    let cargo = client.call("list_cargo", json!({})).await?;
    let Some((main_cid, free_m3)) = cargo["containers"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|c| c["dedicated"] != true)
        .filter_map(|c| {
            let cap = c["capacity"].as_f64().unwrap_or(0.0);
            let free = c["free"].as_f64()?;
            Some((c["container_id"].clone(), cap, free))
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(cid, _, free)| (cid, free))
    else {
        return Ok(false);
    };
    if free_m3 >= min_free_m3 {
        return Ok(false);
    }
    let need = min_free_m3 - free_m3;

    let mut totals: HashMap<String, f64> = HashMap::new();
    for it in cargo["items"].as_array().into_iter().flatten() {
        if let Some(name) = it["type_name"].as_str() {
            *totals.entry(name.to_owned()).or_insert(0.0) += it["quantity"].as_f64().unwrap_or(0.0);
        }
    }

    let mut cands: Vec<(u8, f64, f64, Value, String, f64)> = cargo["items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|it| {
            it["container_id"].is_null() || main_cid.is_null() || it["container_id"] == main_cid
        })
        .filter_map(|it| {
            let name = it["type_name"].as_str()?;
            let (tier, floor) = loot_junk_rule(name)?;
            let vol = it["volume"].as_f64().unwrap_or(1.0).max(0.01);
            let qty = it["quantity"].as_f64().unwrap_or(0.0);
            let id = it["item_id"].clone();
            Some((tier, floor, vol, id, name.to_owned(), qty))
        })
        .collect();
    cands.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.2.total_cmp(&a.2)));

    let mut freed = 0.0;
    let mut ids = Vec::new();
    for (_, floor, vol, id, name, qty) in cands {
        if freed >= need {
            break;
        }
        let rem = totals.get_mut(&name).expect("counted above");
        if *rem - qty + 1e-6 < floor {
            continue;
        }
        *rem -= qty;
        freed += vol;
        ids.push(id);
    }
    if ids.is_empty() {
        return Ok(false);
    }
    client.call("jettison", json!({"item_ids": ids})).await?;
    let _ = client.wait_event(&[], ctx.options.poll_interval).await;
    Ok(true)
}

/// Loots `target` (ensuring `min_room_m3` free first if requested, retrying once after freeing
/// room on full-hold errors, and skipping already-emptied containers cleanly while recording them
/// in `ctx.emptied_containers`).
pub async fn loot_with_room(
    client: &mut impl GhostClient,
    target: &str,
    min_room_m3: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<bool> {
    if min_room_m3 > 0.0 {
        let _ = make_loot_room(client, min_room_m3, ctx).await;
    }
    match client.call("loot", json!({"ball_id": target})).await {
        Ok(_) => {
            ctx.emptied_containers.insert(target.to_owned());
            Ok(true)
        }
        Err(err) => {
            let reason = err.to_string();
            if is_emptied_container_error(&reason) {
                ctx.emptied_containers.insert(target.to_owned());
                return Ok(false);
            }
            if is_full_hold_error(&reason)
                && make_loot_room(client, min_room_m3.max(80.0), ctx)
                    .await
                    .unwrap_or(false)
            {
                match client.call("loot", json!({"ball_id": target})).await {
                    Ok(_) => {
                        ctx.emptied_containers.insert(target.to_owned());
                        return Ok(true);
                    }
                    Err(retry_err) => {
                        if is_emptied_container_error(&retry_err.to_string()) {
                            ctx.emptied_containers.insert(target.to_owned());
                        }
                        return Ok(false);
                    }
                }
            }
            Ok(false)
        }
    }
}

/// Default Ghost Protocol type ID for D-Fuel (primary fuel).
pub const TYPE_ID_D_FUEL: u64 = 98_667;
/// Default Ghost Protocol type ID for C-Fuel (secondary fallback fuel).
pub const TYPE_ID_C_FUEL: u64 = 98_666;

fn valid_fuel_item_id(it: &Value) -> Option<&Value> {
    it.get("item_id").filter(|v| {
        v.as_u64().is_some_and(|n| n > 0)
            || v.as_str().is_some_and(|s| !s.is_empty() && s != "0")
    })
}

/// Picks the best fuel stack from `list_cargo` and builds valid Ghost Protocol `refuel` arguments
/// (`{"item_id": id}` or `{"type_id": tid}`, never empty `{}`).
///
/// Returns `Ok(None)` when `list_cargo` succeeded and confirmed zero fuel stacks remain in cargo.
async fn pick_cargo_fuel_args(
    client: &mut impl GhostClient,
    fuel_type: Option<&str>,
    amount: Option<u64>,
) -> Option<Value> {
    let mut args = json!({});
    if let Some(a) = amount.filter(|&a| a > 0) {
        args["amount"] = json!(a);
    }

    if let Ok(cargo) = client.call("list_cargo", json!({})).await {
        let items = cargo["items"].as_array().map(Vec::as_slice).unwrap_or(&[]);
        let qty_of = |it: &Value| it["quantity"].as_f64().unwrap_or(1.0);

        let chosen = if let Some(ft) = fuel_type {
            items.iter().find(|it| {
                qty_of(it) > 0.0
                    && it["type_name"]
                        .as_str()
                        .is_some_and(|n| n.eq_ignore_ascii_case(ft))
            })
        } else {
            // Prefer D-Fuel (98667), then any `is_fuel == true` / C-Fuel (98666) / `*Fuel*` stack.
            items
                .iter()
                .find(|it| {
                    qty_of(it) > 0.0
                        && (it["type_id"].as_u64() == Some(TYPE_ID_D_FUEL)
                            || it["type_name"]
                                .as_str()
                                .is_some_and(|n| n.to_ascii_lowercase().contains("d-fuel")))
                })
                .or_else(|| {
                    items.iter().find(|it| {
                        qty_of(it) > 0.0
                            && (it["is_fuel"] == true
                                || it["type_id"].as_u64() == Some(TYPE_ID_C_FUEL)
                                || it["type_name"]
                                    .as_str()
                                    .is_some_and(|n| n.to_ascii_lowercase().contains("fuel")))
                    })
                })
        };

        let stack = chosen?;
        if let Some(id) = valid_fuel_item_id(stack) {
            args["item_id"] = id.clone();
        } else if let Some(tid) = stack["type_id"].as_u64().filter(|&t| t > 0) {
            args["type_id"] = json!(tid);
        } else {
            args["type_id"] = json!(TYPE_ID_D_FUEL);
        }
        return Some(args);
    }

    // Minimal offline mock without `list_cargo`: fall back to D-Fuel `type_id`.
    args["type_id"] = json!(TYPE_ID_D_FUEL);
    Some(args)
}

fn fuel_bays_full(vitals: &Value) -> bool {
    let cur = vitals["fuel"].as_f64().unwrap_or(0.0);
    let cap = vitals["fuel_capacity"]
        .as_f64()
        .or_else(|| vitals["fuel_max"].as_f64())
        .unwrap_or(0.0);
    cap > 0.0 && cur >= cap * 0.98
}

fn is_refuel_full_refusal(err_text: &str) -> bool {
    let lower = err_text.to_ascii_lowercase();
    lower.contains("customnotify")
        || lower.contains("already full")
        || lower.contains("fuel bay is full")
        || lower.contains("no space")
}

/// Shared refuel helper used by pre-cast/scout/escape refuels (`runner.rs`, `exec/nav.rs`,
/// `guard.rs`). Skips immediately if fuel bays are already >= 98% full, picks a D-Fuel (or
/// C-Fuel / `is_fuel`) stack from `list_cargo`, waits briefly for `pending: true` loads to settle,
/// and stops cleanly if a follow-up `refuel` returns `CustomNotify` after loading fuel.
pub async fn refuel_bays_from_cargo(
    client: &mut impl GhostClient,
    fuel_type: Option<&str>,
    amount: Option<u64>,
    floor_kg: Option<f64>,
    to_kg: Option<f64>,
    options: &crate::runner::RunOptions,
) -> Result<Value> {
    let mut initial_fuel = None;
    if let Ok(v) = client.call("get_vitals", json!({})).await {
        let cur = v["fuel"].as_f64().unwrap_or(0.0);
        initial_fuel = Some(cur);
        if let Some(floor) = floor_kg
            && cur >= floor
        {
            return Ok(json!({"skipped": true, "fuel_kg": cur, "floor_kg": floor}));
        }
        if let Some(goal) = to_kg
            && cur >= goal
        {
            return Ok(json!({"skipped": true, "fuel_kg": cur, "to_kg": goal}));
        }
        if fuel_bays_full(&v) {
            return Ok(json!({"skipped": true, "reason": "bays_full", "fuel_kg": cur}));
        }
    }

    let settle_step = options.poll_interval.min(std::time::Duration::from_secs(1));
    let mut loads_total = 0u64;
    let max_rounds = if amount.is_some() { 1 } else { 12 };
    let mut last_res = Value::Null;
    for _ in 0..max_rounds {
        if let Some(ref hb) = options.heartbeat {
            hb.beat();
        }
        let mut before_round_fuel = initial_fuel.unwrap_or(0.0);
        if let Ok(v) = client.call("get_vitals", json!({})).await {
            before_round_fuel = v["fuel"].as_f64().unwrap_or(before_round_fuel);
            if fuel_bays_full(&v) {
                break;
            }
            if let Some(goal) = to_kg
                && before_round_fuel >= goal
            {
                break;
            }
        }
        let Some(args) = pick_cargo_fuel_args(client, fuel_type, amount).await else {
            break;
        };
        let res = match client.call("refuel", args).await {
            Ok(v) => v,
            Err(err) if is_refuel_full_refusal(&format!("{err:#}")) => {
                if loads_total > 0 {
                    break;
                }
                if let Ok(v) = client.call("get_vitals", json!({})).await
                    && (fuel_bays_full(&v)
                        || initial_fuel.is_some_and(|start| {
                            v["fuel"].as_f64().unwrap_or(0.0) > start + 0.5
                        }))
                {
                    break;
                }
                return Err(err);
            }
            Err(err) => return Err(err),
        };
        let loads = res["loads"].as_u64().unwrap_or(0);
        let pending = res["pending"].as_bool().unwrap_or(false);
        loads_total += loads;
        last_res = res;
        if !pending && loads == 0 {
            break;
        }
        if !pending && amount.is_some() {
            break;
        }
        if pending && !settle_step.is_zero() {
            // Wait up to ~4 s for the async fuel transfer to apply before polling the next round.
            for _ in 0..4 {
                let _ = client.wait_event(&["game_message"], settle_step).await;
                if let Some(ref hb) = options.heartbeat {
                    hb.beat();
                }
                if let Ok(v) = client.call("get_vitals", json!({})).await {
                    let cur = v["fuel"].as_f64().unwrap_or(0.0);
                    if fuel_bays_full(&v) || cur > before_round_fuel + 0.5 {
                        break;
                    }
                }
            }
        }
    }

    Ok(json!({
        "loads": loads_total,
        "fuel_type": fuel_type,
        "result": last_res,
    }))
}

/// Executes `Step::Refuel` with `amount`, `fuel_type`, `floor_kg`, and `to_kg` support, looping
/// multi-load refuels cleanly until full or target fuel is reached while checking the guard.
pub async fn execute_refuel(
    client: &mut impl GhostClient,
    amount: Option<u64>,
    fuel_type: Option<&str>,
    floor_kg: Option<f64>,
    to_kg: Option<f64>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    if let Ok(v) = client.call("get_vitals", json!({})).await {
        let cur = v["fuel"].as_f64().unwrap_or(0.0);
        if let Some(floor) = floor_kg
            && cur >= floor
        {
            return Ok(json!({
                "skipped": true,
                "fuel_kg": cur,
                "floor_kg": floor,
            }));
        }
        if fuel_bays_full(&v) {
            return Ok(json!({
                "skipped": true,
                "reason": "bays_full",
                "fuel_kg": cur,
            }));
        }
    }

    let mut loads_total = 0u64;
    let max_rounds = if amount.is_some() { 1 } else { 12 };
    let mut last_res = Value::Null;
    for _ in 0..max_rounds {
        let snap = read_safety_snapshot(client, &ctx.options.limits).await?;
        if let SafetyVerdict::Refuse(reasons) =
            evaluate_inflight(&snap, ctx.baseline_hull_damage, &ctx.options.limits)
        {
            return Err(handle_inflight_abort(
                client,
                &snap,
                "aborted during refuel",
                &reasons,
                ctx.options,
            )
            .await);
        }
        if let Some(goal) = to_kg
            && snap.fuel >= goal
        {
            break;
        }
        if let Ok(v) = client.call("get_vitals", json!({})).await
            && fuel_bays_full(&v)
        {
            break;
        }
        let Some(args) = pick_cargo_fuel_args(client, fuel_type, amount).await else {
            break;
        };
        let res = match client.call("refuel", args).await {
            Ok(v) => v,
            Err(err) if is_refuel_full_refusal(&format!("{err:#}")) && loads_total > 0 => {
                break;
            }
            Err(err) => return Err(err),
        };
        let loads = res["loads"].as_u64().unwrap_or(0);
        let pending = res["pending"].as_bool().unwrap_or(false);
        loads_total += loads;
        last_res = res;
        if !pending && loads == 0 {
            break;
        }
        if !pending && amount.is_some() {
            break;
        }
        let settle_step = ctx.options.poll_interval.min(std::time::Duration::from_secs(1));
        if pending && !settle_step.is_zero() {
            let before_fuel = snap.fuel;
            for _ in 0..4 {
                let _ = client.wait_event(&["game_message"], settle_step).await;
                ctx.lease.tick(client).await;
                if let Ok(v) = client.call("get_vitals", json!({})).await {
                    let cur = v["fuel"].as_f64().unwrap_or(0.0);
                    if fuel_bays_full(&v) || cur > before_fuel + 0.5 {
                        break;
                    }
                }
            }
        } else {
            let _ = client.wait_event(&[], ctx.options.poll_interval).await;
            ctx.lease.tick(client).await;
        }
    }

    Ok(json!({
        "loads": loads_total,
        "fuel_type": fuel_type,
        "result": last_res,
    }))
}

/// Executes `Step::Dock`: approaches target if out of range, docks with guard/cancel_docking
/// cleanup, optionally calls `take_from_dock` when `take == true`, and undocks unless `stay == true`.
pub async fn execute_dock(
    client: &mut impl GhostClient,
    target: &Target,
    take: bool,
    stay: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let resolved = resolve_target(client, target).await?;
    if resolved.distance_m > 2_000.0 {
        client
            .call(
                "fly_to",
                json!({
                    "ball_id": resolved.ball_id,
                    "distance": 500.0,
                    "go_around": true,
                }),
            )
            .await
            .context("approaching dock target")?;
        let _ = client.wait_event(&[], ctx.options.poll_interval).await;
    }

    let snap = read_safety_snapshot(client, &ctx.options.limits).await?;
    if let SafetyVerdict::Refuse(reasons) =
        evaluate_inflight(&snap, ctx.baseline_hull_damage, &ctx.options.limits)
    {
        return Err(handle_inflight_abort(
            client,
            &snap,
            "aborted before dock",
            &reasons,
            ctx.options,
        )
        .await);
    }

    let dock_res = client
        .call("dock", json!({"ball_id": resolved.ball_id}))
        .await;
    if let Err(err) = dock_res {
        let _ = client.call("cancel_docking", json!({})).await;
        return Err(err).context("dock command failed");
    }
    let dock_res = dock_res?;

    let mut taken = Value::Null;
    if take {
        taken = client
            .call("take_from_dock", json!({"item_id": 0}))
            .await?;
    }
    let mut undocked = false;
    if !stay {
        client.call("undock", json!({})).await?;
        undocked = true;
    }
    if !stay && !undocked {
        bail!("dock failed to undock");
    }

    Ok(json!({
        "target_ball_id": resolved.ball_id,
        "dock": dock_res,
        "taken": taken,
        "stay": stay,
        "undocked": undocked,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::RunOptions;
    use gmind_client::MockClient;
    use std::time::Duration;

    fn fast_opts() -> RunOptions {
        RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        }
    }

    fn seed_clean(client: &mut MockClient) {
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
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 200.0, "capacitor_capacity": 250.0, "fuel": 300.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
    }

    #[tokio::test]
    async fn refuel_respects_floor_kg_and_loops_until_full() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);

        // Fuel 300 >= floor 250 -> skipped without calling refuel.
        let skipped = execute_refuel(&mut client, None, None, Some(250.0), None, &mut ctx)
            .await
            .unwrap();
        assert_eq!(skipped["skipped"], json!(true));
        assert!(!client.history().iter().any(|c| c.command == "refuel"));

        // Fuel 300 < floor 500 -> loops until pending=false, loads=0.
        client.push_reply("refuel", json!({"issued": true, "loads": 1, "pending": true}));
        client.set_default("refuel", json!({"issued": true, "loads": 0, "pending": false}));
        let out = execute_refuel(&mut client, None, None, Some(500.0), None, &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["loads"], json!(1));
        assert_eq!(
            client.history().iter().filter(|c| c.command == "refuel").count(),
            2
        );
    }

    #[tokio::test]
    async fn dock_takes_cargo_and_undocks_unless_stay_set() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "dock-1", "type_name": "Access Dock", "distance": 300.0}]}),
        );
        client.set_default("dock", json!({"ok": true}));
        client.set_default("take_from_dock", json!({"items": 2}));
        client.set_default("undock", json!({"ok": true}));

        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let target = Target::ByType(crate::step::TypeTarget {
            type_name: "Access Dock".into(),
            max_distance: None,
        });
        let out = execute_dock(&mut client, &target, true, false, &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["undocked"], json!(true));
        assert!(client.history().iter().any(|c| c.command == "take_from_dock"));
        assert!(client.history().iter().any(|c| c.command == "undock"));
    }

    #[tokio::test]
    async fn make_loot_room_jettisons_only_cheap_junk_above_floor() {
        let mut client = MockClient::new();
        client.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "capacity": 500.0, "free": 10.0, "dedicated": false}],
                "items": [
                    {"item_id": "rare-1", "container_id": 1, "type_name": "Feral Data", "quantity": 5.0, "volume": 50.0},
                    {"item_id": "junk-1", "container_id": 1, "type_name": "Iron sulfide", "quantity": 500.0, "volume": 60.0},
                    {"item_id": "floor-1", "container_id": 1, "type_name": "Carbon", "quantity": 5000.0, "volume": 50.0}
                ]
            }),
        );
        client.set_default("jettison", json!({"ok": true}));

        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let freed = make_loot_room(&mut client, 50.0, &mut ctx).await.unwrap();
        assert!(freed);
        let call = client
            .history()
            .iter()
            .find(|c| c.command == "jettison")
            .unwrap();
        assert_eq!(call.arguments["item_ids"], json!(["junk-1"]));
    }

    #[tokio::test]
    async fn refuel_bays_treats_followup_custom_notify_after_pending_load_as_full() {
        let mut client = MockClient::new();
        client.set_default(
            "get_vitals",
            json!({"fuel": 1468.0, "fuel_capacity": 1498.4}),
        );
        client.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 1000000000001u64, "type_id": 98667, "type_name": "D-Fuel", "quantity": 30.0}]}),
        );
        client.push_reply(
            "refuel",
            json!({"issued": true, "loads": 1, "pending": true, "requested": 30}),
        );
        client.push_error(
            "refuel",
            gmind_client::GameError::new(
                -32000,
                "game_error",
                "The game refused it (CustomNotify); the same call fails again until the situation changes",
            ),
        );

        let opts = fast_opts();
        let out = refuel_bays_from_cargo(&mut client, None, None, None, None, &opts)
            .await
            .expect("follow-up CustomNotify after a successful refuel load must stop cleanly");
        assert_eq!(out["loads"], json!(1));
        assert_eq!(
            client.history().iter().filter(|c| c.command == "refuel").count(),
            2
        );
    }
}
