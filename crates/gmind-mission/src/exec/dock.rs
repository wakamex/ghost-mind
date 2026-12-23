//! Docking, refueling, and safe cargo-room management executors (`Refuel`, `Dock`, `make_loot_room`,
//! `loot_with_room`).

use crate::exec::ExecContext;
use crate::exec::escape::handle_inflight_abort;
use crate::exec::flight::{Destination, fly_object_guarded, monitor_guided_flight, wait_for_flight_unsuppressed};
use crate::exec::nav::order_flight;
use crate::exec::pace::{Patience, SOON};
use crate::fuel::MIN_LOADABLE_FUEL_STACK_KG;
use crate::resolve::{ball_id_json_value, resolve_target};
use crate::runner::RunOptions;
use crate::safety::{SafetyVerdict, evaluate_inflight, read_safety_snapshot};
use crate::step::{ModuleTarget, Target};
use anyhow::{Context, Result, bail};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::time::Duration;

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
        let _ = make_loot_room(client, min_room_m3).await;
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
                && make_loot_room(client, min_room_m3.max(80.0))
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

fn fuel_stack_key(args: &Value) -> String {
    if let Some(id) = args.get("item_id").filter(|v| !v.is_null()) {
        format!("item:{id}")
    } else if let Some(tid) = args.get("type_id").filter(|v| !v.is_null()) {
        format!("type:{tid}")
    } else {
        "default".into()
    }
}

/// Picks the best unskipped fuel stack from `list_cargo` and builds valid Ghost Protocol `refuel`
/// arguments (`{"item_id": id}` or `{"type_id": tid}`, never empty `{}`), alongside its tracking
/// key so stacks that load `0` (for example Field Fuel when bays hold D-Fuel) are skipped on the
/// next iteration instead of looping forever.
///
/// Returns `None` when `list_cargo` confirms zero unskipped fuel stacks remain in cargo.
async fn pick_cargo_fuel_args(
    client: &mut impl GhostClient,
    fuel_type: Option<&str>,
    amount: Option<u64>,
    skipped: &HashSet<String>,
) -> Option<(Value, String)> {
    let mut base_args = json!({});
    if let Some(a) = amount.filter(|&a| a > 0) {
        base_args["amount"] = json!(a);
    }

    let make_args = |stack: &Value| -> (Value, String) {
        let mut args = base_args.clone();
        if let Some(id) = valid_fuel_item_id(stack) {
            args["item_id"] = id.clone();
        } else if let Some(tid) = stack["type_id"].as_u64().filter(|&t| t > 0) {
            args["type_id"] = json!(tid);
        } else {
            args["type_id"] = json!(TYPE_ID_D_FUEL);
        }
        let key = fuel_stack_key(&args);
        (args, key)
    };

    if let Ok(cargo) = client.call("list_cargo", json!({})).await {
        let items = cargo["items"].as_array().map(Vec::as_slice).unwrap_or(&[]);
        let qty_of = |it: &Value| it["quantity"].as_f64().unwrap_or(1.0);
        let usable = |it: &Value| {
            qty_of(it) >= MIN_LOADABLE_FUEL_STACK_KG && !skipped.contains(&make_args(it).1)
        };
        // Prefer higher-impulse refined D-Fuel (21.0) over separately stacked Stellar Array D-Fuel
        // (12.6, Sigils 0.8.3.0+), falling back cleanly across stacks when bays hold Array fuel.
        let impulse_rank = |it: &Value| -> (i64, u8, i64) {
            let imp = it["fuel_impulse"]
                .as_f64()
                .or_else(|| it["impulse"].as_f64())
                .filter(|v| v.is_finite())
                .map(|v| (v * 100.0).round() as i64)
                .unwrap_or(0);
            let name = it["type_name"].as_str().unwrap_or("").to_ascii_lowercase();
            let refined_hint = if name.contains("array") || name.contains("field") {
                0u8
            } else {
                1u8
            };
            let qty = (qty_of(it) * 100.0).round() as i64;
            (imp, refined_hint, qty)
        };

        let chosen = if let Some(ft) = fuel_type {
            items
                .iter()
                .filter(|it| {
                    it["type_name"]
                        .as_str()
                        .is_some_and(|n| n.eq_ignore_ascii_case(ft))
                        && usable(it)
                })
                .max_by_key(|it| impulse_rank(it))
        } else {
            // Prefer D-Fuel (98667, highest impulse first), then C-Fuel (98666), then any
            // remaining `is_fuel` / `*Fuel*` stack.
            items
                .iter()
                .filter(|it| {
                    (it["type_id"].as_u64() == Some(TYPE_ID_D_FUEL)
                        || it["type_name"]
                            .as_str()
                            .is_some_and(|n| n.to_ascii_lowercase().contains("d-fuel")))
                        && usable(it)
                })
                .max_by_key(|it| impulse_rank(it))
                .or_else(|| {
                    items
                        .iter()
                        .filter(|it| {
                            (it["type_id"].as_u64() == Some(TYPE_ID_C_FUEL)
                                || it["type_name"]
                                    .as_str()
                                    .is_some_and(|n| n.to_ascii_lowercase().contains("c-fuel")))
                                && usable(it)
                        })
                        .max_by_key(|it| impulse_rank(it))
                })
                .or_else(|| {
                    items
                        .iter()
                        .filter(|it| {
                            (it["is_fuel"] == true
                                || it["type_name"]
                                    .as_str()
                                    .is_some_and(|n| n.to_ascii_lowercase().contains("fuel")))
                                && usable(it)
                        })
                        .max_by_key(|it| impulse_rank(it))
                })
        };

        let stack = chosen?;
        return Some(make_args(stack));
    }

    // Minimal offline mock without `list_cargo`: fall back to D-Fuel `type_id` once.
    let mut args = base_args;
    args["type_id"] = json!(TYPE_ID_D_FUEL);
    let key = fuel_stack_key(&args);
    if skipped.contains(&key) {
        return None;
    }
    Some((args, key))
}

fn fuel_bays_full(vitals: &Value) -> bool {
    let cur = vitals["fuel"].as_f64().unwrap_or(0.0);
    let cap = vitals["fuel_capacity"]
        .as_f64()
        .or_else(|| vitals["fuel_max"].as_f64())
        .unwrap_or(0.0);
    cap > 0.0 && cur >= cap * 0.98
}

fn is_refuel_other_fuel_error(err_text: &str) -> bool {
    let lower = err_text.to_ascii_lowercase();
    lower.contains("other_fuel") || lower.contains("holds another fuel")
}

fn is_refuel_full_refusal(err_text: &str) -> bool {
    let lower = err_text.to_ascii_lowercase();
    lower.contains("tank_full")
        || lower.contains("customnotify")
        || lower.contains("already full")
        || lower.contains("fuel bay is full")
        || lower.contains("no fuel bay has room")
        || lower.contains("no bay takes it")
        || lower.contains("no space")
}

/// Whether a stack has no more to give: it loaded nothing, or less than was asked for. The cargo list can
/// show more of a stack than the game finds there, and then every further load only replaces what the
/// ship has burnt since the last one.
fn stack_is_spent(reply: &Value) -> bool {
    let kg = |key: &str| reply[key].as_f64();
    let fell_short = kg("amount").zip(kg("requested")).is_some_and(|(got, asked)| got < asked - 1.0);
    reply["pending"] != true && (reply["loads"].as_u64().unwrap_or(0) == 0 || fell_short)
}

/// Waits until a load the game reports as pending shows in the bays, which over 30 loads took 1 s as
/// a rule and 2.4 s at most. Other loads show at once.
async fn wait_for_fuel(
    client: &mut impl GhostClient,
    before_kg: f64,
    options: &crate::runner::RunOptions,
) {
    let poll = options.poll_interval.min(std::time::Duration::from_secs(1));
    if poll.is_zero() {
        return;
    }
    let mut patience = Patience::new(4, poll);
    while patience.wait(client, &[], SOON.min(poll)).await {
        if let Some(ref hb) = options.heartbeat {
            hb.beat();
        }
        if let Ok(v) = client.call("get_vitals", json!({})).await
            && (fuel_bays_full(&v) || v["fuel"].as_f64().is_some_and(|kg| kg > before_kg + 0.5))
        {
            return;
        }
    }
}

/// Shared refuel helper used by pre-cast/scout/escape refuels (`exec/cast.rs`, `exec/nav.rs`,
/// `guard.rs`). Skips immediately if fuel bays are already >= 98% full, tries each compatible
/// fuel stack in `list_cargo` (skipping stacks that return `loads == 0` or incompatible-bay
/// errors so mixed cargo fuels never spin), waits briefly for `pending: true` loads to settle,
/// and either accepts the current bay level (for best-effort top-ups) or fails cleanly when an
/// explicit `to_kg` target could not be met.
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

    let mut loads_total = 0u64;
    let mut tried_stacks = 0usize;
    let mut skipped: HashSet<String> = HashSet::new();
    let max_rounds = 16usize;
    let mut last_res = Value::Null;
    let mut last_fuel = initial_fuel.unwrap_or(0.0);

    for _ in 0..max_rounds {
        if let Some(ref hb) = options.heartbeat {
            hb.beat();
        }
        let mut before_round_fuel = last_fuel;
        if let Ok(v) = client.call("get_vitals", json!({})).await {
            before_round_fuel = v["fuel"].as_f64().unwrap_or(before_round_fuel);
            last_fuel = before_round_fuel;
            if fuel_bays_full(&v) {
                break;
            }
            if let Some(goal) = to_kg
                && before_round_fuel >= goal
            {
                break;
            }
        }
        let Some((args, stack_key)) =
            pick_cargo_fuel_args(client, fuel_type, amount, &skipped).await
        else {
            break;
        };
        tried_stacks += 1;
        let res = match client.call("refuel", args).await {
            Ok(v) => v,
            Err(err) if is_refuel_other_fuel_error(&format!("{err:#}")) => {
                // Build 3871971 `other_fuel`: every bay with room holds another fuel type; skip
                // this stack and try the next cargo fuel stack.
                skipped.insert(stack_key);
                continue;
            }
            Err(err) if is_refuel_full_refusal(&format!("{err:#}")) => {
                if let Ok(v) = client.call("get_vitals", json!({})).await {
                    let cur = v["fuel"].as_f64().unwrap_or(last_fuel);
                    last_fuel = cur;
                    if fuel_bays_full(&v)
                        || (loads_total > 0)
                        || initial_fuel.is_some_and(|start| cur > start + 0.5)
                    {
                        break;
                    }
                }
                skipped.insert(stack_key);
                continue;
            }
            Err(err) => return Err(err),
        };
        let loads = res["loads"].as_u64().unwrap_or(0);
        let pending = res["pending"].as_bool().unwrap_or(false);
        loads_total += loads;
        last_res = res;
        if !pending && loads > 0 && amount.is_some() {
            break;
        }
        if stack_is_spent(&last_res) {
            // Bay rejected this stack/fuel type (e.g. Field Fuel when bays hold D-Fuel): skip it
            // and try the next fuel stack in cargo instead of spinning on the same item_id.
            skipped.insert(stack_key);
            continue;
        }
        if pending {
            wait_for_fuel(client, before_round_fuel, options).await;
        }
    }

    if let Ok(v) = client.call("get_vitals", json!({})).await {
        last_fuel = v["fuel"].as_f64().unwrap_or(last_fuel);
    }
    if loads_total == 0
        && tried_stacks > 0
        && let Some(goal) = to_kg
        && last_fuel < goal
    {
        anyhow::bail!(
            "refuel loaded 0 kg across {tried_stacks} cargo fuel stack(s) (bays at {last_fuel:.0} kg < target {goal:.0} kg; bays full or incompatible fuel type)"
        );
    }

    Ok(json!({
        "loads": loads_total,
        "fuel_type": fuel_type,
        "fuel_kg": last_fuel,
        "accepted_current": loads_total == 0 && tried_stacks > 0,
        "result": last_res,
    }))
}

/// Executes `Step::Refuel` with `amount`, `fuel_type`, `floor_kg`, and `to_kg` support, looping
/// multi-load refuels cleanly until full or target fuel is reached while checking the guard.
/// Skips cargo fuel stacks that return `loads == 0` (incompatible fuel type) and tries remaining
/// stacks instead of spinning.
pub async fn execute_refuel(
    client: &mut impl GhostClient,
    amount: Option<u64>,
    fuel_type: Option<&str>,
    floor_kg: Option<f64>,
    to_kg: Option<f64>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let mut last_fuel = 0.0_f64;
    if let Ok(v) = client.call("get_vitals", json!({})).await {
        let cur = v["fuel"].as_f64().unwrap_or(0.0);
        last_fuel = cur;
        if let Some(floor) = floor_kg
            && cur >= floor
        {
            return Ok(json!({
                "skipped": true,
                "fuel_kg": cur,
                "floor_kg": floor,
            }));
        }
        if let Some(goal) = to_kg
            && cur >= goal
        {
            return Ok(json!({
                "skipped": true,
                "fuel_kg": cur,
                "to_kg": goal,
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
    let mut tried_stacks = 0usize;
    let mut skipped: HashSet<String> = HashSet::new();
    let max_rounds = 16usize;
    let mut last_res = Value::Null;
    for _ in 0..max_rounds {
        ctx.lease.tick(client).await;
        let snap = read_safety_snapshot(client, &ctx.limits).await?;
        last_fuel = snap.fuel.unwrap_or(last_fuel);
        if let SafetyVerdict::Refuse(reasons) =
            evaluate_inflight(&snap, ctx.baseline_hull_damage, &ctx.limits)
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
            && last_fuel >= goal
        {
            break;
        }
        if let Ok(v) = client.call("get_vitals", json!({})).await
            && fuel_bays_full(&v)
        {
            break;
        }
        let Some((args, stack_key)) =
            pick_cargo_fuel_args(client, fuel_type, amount, &skipped).await
        else {
            break;
        };
        tried_stacks += 1;
        let res = match client.call("refuel", args).await {
            Ok(v) => v,
            Err(err) if is_refuel_other_fuel_error(&format!("{err:#}")) => {
                skipped.insert(stack_key);
                continue;
            }
            Err(err) if is_refuel_full_refusal(&format!("{err:#}")) => {
                if loads_total > 0 {
                    break;
                }
                skipped.insert(stack_key);
                continue;
            }
            Err(err) => return Err(err),
        };
        let loads = res["loads"].as_u64().unwrap_or(0);
        let pending = res["pending"].as_bool().unwrap_or(false);
        loads_total += loads;
        last_res = res;
        if !pending && loads > 0 && amount.is_some() {
            break;
        }
        if stack_is_spent(&last_res) {
            skipped.insert(stack_key);
            continue;
        }
        if pending {
            wait_for_fuel(client, last_fuel, ctx.options).await;
        }
    }

    if let Ok(v) = client.call("get_vitals", json!({})).await {
        last_fuel = v["fuel"].as_f64().unwrap_or(last_fuel);
    }
    if loads_total == 0
        && tried_stacks > 0
        && let Some(goal) = to_kg
        && last_fuel < goal
    {
        anyhow::bail!(
            "refuel loaded 0 kg across {tried_stacks} cargo fuel stack(s) (bays at {last_fuel:.0} kg < target {goal:.0} kg; bays full or incompatible fuel type)"
        );
    }

    Ok(json!({
        "loads": loads_total,
        "fuel_type": fuel_type,
        "fuel_kg": last_fuel,
        "accepted_current": loads_total == 0 && tried_stacks > 0,
        "result": last_res,
    }))
}

/// How often to try a docking before giving it up.
const DOCK_TRIES: usize = 4;
/// Refusals that another try can get around, with another pair of ports or from closer by.
const DOCK_AGAIN: [&str; 6] = [
    "PortPairBlocked", "Behind port", "port_not_ready", "unknown_port", "too_far", "Get within",
];
/// The game tells of a docking at a port, but not of one at an Assembly.
const DOCK_LOOK: Duration = Duration::from_secs(1);

/// Nothing when the ship is docked, or why it is not.
pub(crate) type Docking = std::result::Result<(), String>;

/// The pair of ports to ask for when `asked` pairs did not work, or `None` for the game to choose.
///
/// The game may change its own choice while the ship flies in, and has then left it hanging in front
/// of the port. So a pair that is the only one ready is asked for by name, which the game keeps to. Out
/// of several, the game knows best which ones face each other, and the others are tried after its own.
fn ports_to_ask(ports: &Value, asked: usize) -> Option<(Value, Value)> {
    let ready = |lane: &Value, side: &str| -> Vec<Value> {
        let ports = lane[side].as_array().into_iter().flatten();
        ports.filter(|port| port["mark"] == "ready").map(|port| port["port"].clone()).collect()
    };
    let mut lanes: Vec<&Value> = ports["lanes"].as_array().into_iter().flatten().collect();
    lanes.sort_by_key(|lane| ["quay", "dock"].iter().position(|kind| lane["kind"] == *kind).unwrap_or(2));
    let mut pairs = Vec::new();
    for lane in lanes {
        for ship_port in ready(lane, "ship_ports") {
            let target_ports = ready(lane, "target_ports");
            pairs.extend(target_ports.into_iter().map(|port| (ship_port.clone(), port)));
        }
    }
    let nth = if pairs.len() == 1 { asked } else { asked.checked_sub(1)? };
    (nth < pairs.len()).then(|| pairs.swap_remove(nth))
}

/// Flies up to an object, docks with it, and returns once the ship is clamped on or cannot dock.
pub(crate) async fn dock_at(
    client: &mut impl GhostClient,
    ball_id: &str,
    ctx: &mut ExecContext<'_>,
) -> Result<Docking> {
    let again = |refusal: &str| DOCK_AGAIN.iter().any(|reason| refusal.contains(reason));
    let ball = ball_id_json_value(ball_id);
    let (hull_damage, options) = (ctx.baseline_hull_damage, ctx.options);
    let mut asked = 0;
    let mut docking = Err(String::new());
    for _ in 0..DOCK_TRIES {
        // `dock` flies straight at the port, from at most 250 m.
        wait_for_flight_unsuppressed(client, options).await;
        let flight = json!({"ball_id": ball, "distance": 1});
        order_flight(client, flight).await.context("fly_to dock failed")?;
        let to = Destination::Object(ball_id);
        monitor_guided_flight(client, to, 1.0, false, hull_damage, options).await?;

        let ports = match client.call("list_dock_ports", json!({"ball_id": ball})).await {
            Err(err) if again(&err.to_string()) => {
                docking = Err(err.to_string());
                continue;
            }
            ports => ports.unwrap_or_default(),
        };
        let mut order = json!({"ball_id": ball});
        if let Some((ship_port, target_port)) = ports_to_ask(&ports, asked) {
            order["ship_port"] = ship_port;
            order["target_port"] = target_port;
        }
        asked += 1;
        let ended = match client.call("dock", order).await {
            Ok(_) => docking_ended(client, ctx).await,
            Err(err) if again(&err.to_string()) => Ok(Err(err.to_string())),
            Err(err) => return Ok(Err(err.to_string())),
        };
        if let Ok(Ok(())) = ended {
            return ended;
        }
        // The ship stays in docking mode when the way in ends, and cannot fly in it.
        let _ = client.call("cancel_docking", json!({})).await;
        docking = ended?;
    }
    Ok(docking)
}

async fn docking_ended(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
) -> Result<Docking> {
    let poll = ctx.options.poll_interval;
    let mut patience = Patience::new(60, poll);
    while patience.wait(client, &["dock_changed"], DOCK_LOOK.min(poll)).await {
        ctx.look(client, "docking").await?;
        let status = client.call("get_dock_status", json!({})).await?;
        if status["docked"] == true {
            return Ok(Ok(()));
        }
        // The magnet can go on pulling at a ship that hangs in front of a port and never comes closer.
        let approach = &status["approach"];
        let state = approach["state"].as_str().unwrap_or_default();
        if approach["ended"] == true
            && !matches!(state, "captured" | "docked")
            && status["magnet"] != "captured"
        {
            return Ok(Err(format!("the way in to the port ended: {state}")));
        }
    }
    Ok(Err("the ship was still on its way in after two minutes".into()))
}

/// Undocks and returns once the ship is off the port.
pub(crate) async fn undock(client: &mut impl GhostClient, options: &RunOptions) -> Result<Value> {
    let result = client.call("undock", json!({})).await?;
    let mut patience = Patience::new(15, options.poll_interval);
    let look = SOON.min(options.poll_interval);
    while patience.wait(client, &["dock_changed"], look).await && docked(client).await {}
    Ok(result)
}

pub(crate) async fn docked(client: &mut impl GhostClient) -> bool {
    let status = client.call("get_dock_status", json!({})).await;
    status.is_ok_and(|status| status["docked"] == true)
}

/// Takes everything out of the hold of the port the ship is docked to, and returns what was in it and
/// what is left.
async fn take_dock_hold(client: &mut impl GhostClient) -> Result<Value> {
    // This waits for the hold to come up, which takes some seconds after a docking.
    let hold = client.call("list_dock_hold", json!({})).await?;
    if hold["items"].as_array().is_none_or(Vec::is_empty) {
        return Ok(json!({"items": []}));
    }
    client.call("take_from_dock", json!({"item_id": 0})).await?;
    let left = client.call("list_dock_hold", json!({})).await?;
    Ok(json!({"items": hold["items"], "left": left["items"]}))
}

/// Executes `Step::Dock`: flies there, docks, takes what is in the port's hold with `take`, and
/// undocks again unless `stay` is set.
pub async fn execute_dock(
    client: &mut impl GhostClient,
    target: &Target,
    take: bool,
    stay: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let resolved = resolve_target(client, target).await?;
    let id = &resolved.ball_id;
    if resolved.distance_m > 250.0 {
        fly_object_guarded(client, id, 150.0, ctx.baseline_hull_damage, ctx.options)
            .await
            .context("approaching dock target")?;
    }
    if let Err(why) = dock_at(client, id, ctx).await? {
        bail!("could not dock with {}: {why}", resolved.type_name);
    }
    let taken = if take { take_dock_hold(client).await } else { Ok(Value::Null) };
    // The guard cannot move a docked ship, so it goes free also when nothing could be taken.
    if !stay {
        undock(client, ctx.options).await?;
    }
    Ok(json!({
        "target_ball_id": id,
        "taken": taken.context("taking from the dock's hold failed")?,
        "stay": stay,
        "undocked": !stay,
    }))
}

/// Maximum boarding distance (m) before approaching an empty Assembly (`CantBoardTooFar` is 6,550 m).
const BOARD_SHIP_APPROACH_LIMIT_M: f64 = 6_000.0;

/// Executes `Step::BoardShip`: resolves the target Assembly by name / `ship_item_id` / type,
/// approaches within boarding range if needed, checks in-flight safety, and calls `board_ship`.
pub async fn execute_board_ship(
    client: &mut impl GhostClient,
    target: &Target,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let resolved = resolve_target(client, target).await?;
    let bid_val = ball_id_json_value(&resolved.ball_id);
    if resolved.distance_m > BOARD_SHIP_APPROACH_LIMIT_M {
        let id = &resolved.ball_id;
        fly_object_guarded(client, id, 1_500.0, ctx.baseline_hull_damage, ctx.options)
            .await
            .context("approaching assembly to board")?;
    }

    let snap = read_safety_snapshot(client, &ctx.limits).await?;
    if let SafetyVerdict::Refuse(reasons) =
        evaluate_inflight(&snap, ctx.baseline_hull_damage, &ctx.limits)
    {
        return Err(handle_inflight_abort(
            client,
            &snap,
            "aborted before board_ship",
            &reasons,
            ctx.options,
        )
        .await);
    }

    let res = client
        .call("board_ship", json!({"ball_id": bid_val}))
        .await
        .context("board_ship failed")?;

    Ok(json!({
        "target_ball_id": resolved.ball_id,
        "target_name": resolved.name,
        "result": res,
    }))
}

/// Executes `Step::SetAssemblyPower`: resolves the Assembly's live `ball_id`, checks
/// `get_assembly_panel`, and toggles main power via `set_assembly_power` (build 3871971+).
pub async fn execute_set_assembly_power(
    client: &mut impl GhostClient,
    target: &Target,
    on: bool,
    _ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let resolved = resolve_target(client, target).await?;
    let bid_val = ball_id_json_value(&resolved.ball_id);
    if let Ok(panel) = client
        .call("get_assembly_panel", json!({"ball_id": bid_val}))
        .await
        && panel["main_power"].as_bool() == Some(on)
    {
        return Ok(json!({
            "target_ball_id": resolved.ball_id,
            "target_name": resolved.name,
            "on": on,
            "skipped": true,
        }));
    }
    let res = client
        .call("set_assembly_power", json!({"ball_id": bid_val, "on": on}))
        .await
        .context("set_assembly_power failed")?;
    Ok(json!({
        "target_ball_id": resolved.ball_id,
        "target_name": resolved.name,
        "on": on,
        "result": res,
    }))
}

/// Executes `Step::SetAssemblyModuleOnline`: resolves the Assembly's live `ball_id`, queries
/// `get_assembly_panel` to resolve the target module by type/name or ID, and calls
/// `set_assembly_module_online` (build 3871971+).
pub async fn execute_set_assembly_module_online(
    client: &mut impl GhostClient,
    target: &Target,
    module: &ModuleTarget,
    online: bool,
    _ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let resolved = resolve_target(client, target).await?;
    let bid_val = ball_id_json_value(&resolved.ball_id);
    let panel = client
        .call("get_assembly_panel", json!({"ball_id": bid_val}))
        .await
        .context("get_assembly_panel failed")?;
    let tile = panel["modules"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|m| {
            let mid = m.get("module_id").filter(|v| !v.is_null());
            let ty = m["type_name"].as_str().unwrap_or("");
            let grp = m["group_name"].as_str().unwrap_or("");
            let name = m["name"].as_str().unwrap_or("");
            match module {
                ModuleTarget::ById(id) => mid.is_some_and(|v| {
                    v.as_u64() == Some(*id)
                        || v.as_str().and_then(|s| s.parse::<u64>().ok()) == Some(*id)
                }),
                ModuleTarget::ByName(want) => {
                    ty.eq_ignore_ascii_case(want)
                        || grp.eq_ignore_ascii_case(want)
                        || name.eq_ignore_ascii_case(want)
                }
                ModuleTarget::ByType(spec) => {
                    ty.eq_ignore_ascii_case(&spec.type_name)
                        || grp.eq_ignore_ascii_case(&spec.type_name)
                }
            }
        })
        .with_context(|| {
            format!(
                "no module matching {} on assembly \"{}\" panel",
                module.describe(),
                if resolved.name.is_empty() {
                    resolved.ball_id.as_str()
                } else {
                    resolved.name.as_str()
                }
            )
        })?;

    let raw_mid = tile
        .get("module_id")
        .filter(|v| !v.is_null())
        .context("assembly panel tile missing module_id")?;
    let mid_val = if let Some(n) = raw_mid.as_u64() {
        json!(n)
    } else if let Some(s) = raw_mid.as_str() {
        ball_id_json_value(s)
    } else {
        raw_mid.clone()
    };
    let tile_power = tile["power"].as_str().unwrap_or("");
    if (online && tile_power.eq_ignore_ascii_case("online"))
        || (!online && tile_power.eq_ignore_ascii_case("offline"))
    {
        return Ok(json!({
            "target_ball_id": resolved.ball_id,
            "module_id": mid_val,
            "online": online,
            "skipped": true,
        }));
    }

    let res = client
        .call(
            "set_assembly_module_online",
            json!({
                "ball_id": bid_val,
                "module_id": mid_val,
                "online": online,
            }),
        )
        .await
        .context("set_assembly_module_online failed")?;

    Ok(json!({
        "target_ball_id": resolved.ball_id,
        "target_name": resolved.name,
        "module_id": mid_val,
        "online": online,
        "result": res,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::creche_game::{CrecheGame, Dock};
    use crate::exec::leap_game::LeapGame;
    use ghost_world::shapes::{norm, sub};
    use gmind_client::MockClient;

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
    async fn refuel_rounds_that_load_nothing_still_feed_the_watchdog() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        client.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 5000, "type_id": 98667, "type_name": "D-Fuel", "quantity": 40.0}]}),
        );
        client.set_default("refuel", json!({"loads": 0, "pending": false}));
        let heartbeat = crate::daemon::LeaseHeartbeat::new();
        let opts = RunOptions { heartbeat: Some(heartbeat.clone()), ..fast_opts() };
        let mut ctx = ExecContext::new(0.0, &opts);

        std::thread::sleep(Duration::from_millis(300));
        execute_refuel(&mut client, None, None, None, None, &mut ctx).await.unwrap();
        assert!(heartbeat.is_alive(Duration::from_millis(250)));
    }

    #[tokio::test]
    async fn refuel_leaves_stacks_under_one_kilogram_alone() {
        let d_fuel = |id: u64, kg: f64| {
            json!({"item_id": id, "type_id": 98667, "type_name": "D-Fuel", "is_fuel": true, "quantity": kg})
        };
        // The remainders that whole-kilogram loads leave behind, one per earlier load.
        let mut items: Vec<Value> = (0..23).map(|i| d_fuel(5000 + i, 0.9)).collect();
        let mut client = MockClient::new();
        seed_clean(&mut client);
        client.set_default("list_cargo", json!({"items": items}));
        client.set_default(
            "refuel",
            json!({"amount": 0.0, "issued": true, "loads": 0, "pending": false, "requested": 0}),
        );
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let refuels = |client: &MockClient| -> Vec<Value> {
            let calls = client.history().iter().filter(|c| c.command == "refuel");
            calls.map(|c| c.arguments["item_id"].clone()).collect()
        };

        execute_refuel(&mut client, None, None, None, None, &mut ctx).await.unwrap();
        refuel_bays_from_cargo(&mut client, None, None, None, None, &opts).await.unwrap();
        assert_eq!(refuels(&client), Vec::<Value>::new());

        // A stack the game can load is still used, and it is the only one tried.
        items.push(d_fuel(6000, 40.5));
        client.set_default("list_cargo", json!({"items": items}));
        execute_refuel(&mut client, None, Some("D-Fuel"), None, None, &mut ctx).await.unwrap();
        refuel_bays_from_cargo(&mut client, None, None, None, None, &opts).await.unwrap();
        assert_eq!(refuels(&client), vec![json!(6000), json!(6000)]);
    }

    #[tokio::test]
    async fn refuel_goes_on_with_the_next_stack_when_one_gives_less_than_asked() {
        let opts = fast_opts();
        for step in [true, false] {
            let mut client = MockClient::new();
            seed_clean(&mut client);
            client.set_default(
                "list_cargo",
                json!({"items": [
                    {"item_id": 1, "type_id": 98667, "type_name": "D-Fuel", "quantity": 554.9},
                    {"item_id": 2, "type_id": 98667, "type_name": "D-Fuel", "quantity": 147.0}
                ]}),
            );
            client.push_reply(
                "refuel",
                json!({"amount": 66.6, "loads": 2, "pending": false, "requested": 199}),
            );
            client.push_reply(
                "refuel",
                json!({"amount": 133.0, "loads": 1, "pending": false, "requested": 133}),
            );
            client.set_default(
                "refuel",
                json!({"amount": 0.03, "loads": 1, "pending": false, "requested": 1}),
            );
            if step {
                let mut ctx = ExecContext::new(0.0, &opts);
                execute_refuel(&mut client, None, None, None, None, &mut ctx).await.unwrap();
            } else {
                refuel_bays_from_cargo(&mut client, None, None, None, None, &opts).await.unwrap();
            }
            let calls = client.history().iter().filter(|c| c.command == "refuel");
            let stacks: Vec<&Value> = calls.map(|c| &c.arguments["item_id"]).collect();
            assert_eq!(stacks[..2], [&json!(1), &json!(2)]);
            assert!(stacks[2..].iter().all(|&id| id == &json!(2)), "{stacks:?}");
        }
    }

    const PLACE: [f64; 3] = [500_000.0, 0.0, 0.0];

    /// A ship `distance_m` from a dock.
    fn ship_at_a_dock(distance_m: f64, dock: Dock) -> CrecheGame {
        let ship = LeapGame::new([PLACE[0], 0.0, -distance_m], PLACE, 60.0);
        CrecheGame::new(ship, vec![dock])
    }

    #[tokio::test(start_paused = true)]
    async fn a_dock_step_takes_the_hold_once_docked_and_undocks_unless_it_stays() {
        let opts = RunOptions::default();
        let target = Target::ByBallId("dock-1".into());
        for stay in [false, true] {
            // Left to itself, the game does not get the ship docked here.
            let mut game = ship_at_a_dock(1_000.0, Dock {
                id: "dock-1",
                place: PLACE,
                lane: "quay",
                ready: [1, 1],
                closes: |pair| pair.is_some(),
                hold: vec!["Thermal Salve", "Gravity Sensor"],
            });
            let mut ctx = ExecContext::new(0.0, &opts);
            let out = execute_dock(&mut game, &target, true, stay, &mut ctx).await.unwrap();
            assert_eq!(game.taken, ["Thermal Salve", "Gravity Sensor"]);
            assert_eq!(out["taken"]["left"], json!([]));
            assert_eq!((game.asked.len(), game.is_docked()), (1, stay));
            assert!(game.ship.time_s < 60.0, "{} s", game.ship.time_s);

            // The next flight undocks the ship first.
            let away = [PLACE[0] + 2_000.0, 0.0, 0.0];
            crate::exec::nav::travel_point_multihop(&mut game, away, 100.0, &mut ctx).await.unwrap();
            assert!(norm(sub(game.ship.position, away)) < 200.0);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_undock_step_leaves_a_ship_that_is_not_docked_as_it_is() {
        let opts = RunOptions::default();
        let dock = Dock { id: "dock-1", place: PLACE, lane: "quay", ready: [1, 1], closes: |_| true, hold: vec![] };
        let mut game = ship_at_a_dock(1_000.0, dock);
        for docked in [false, true] {
            if docked {
                let mut ctx = ExecContext::new(0.0, &opts);
                execute_dock(&mut game, &Target::ByBallId("dock-1".into()), false, true, &mut ctx).await.unwrap();
            }
            assert_eq!(game.is_docked(), docked);
            let undock = crate::step::Step::Undock {};
            Box::pin(crate::runner::execute_step(&mut game, 0, &undock, 0.0, &opts)).await.unwrap();
            assert!(!game.is_docked());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_docking_tries_other_ports_when_the_ship_hangs_in_front_of_one() {
        let opts = RunOptions::default();
        for (closes, asked) in [
            ((|pair| pair.is_none()) as fn(Option<[u64; 2]>) -> bool, vec![None]),
            (|pair| pair == Some([0, 1]), vec![None, Some([0, 0]), Some([0, 1])]),
            (|_| false, vec![None, Some([0, 0]), Some([0, 1]), Some([1, 0])]),
        ] {
            let mut game = ship_at_a_dock(100.0, Dock {
                id: "assembly-1",
                place: PLACE,
                lane: "connect",
                ready: [2, 2],
                closes,
                hold: vec![],
            });
            let mut ctx = ExecContext::new(0.0, &opts);
            let docking = dock_at(&mut game, "assembly-1", &mut ctx).await.unwrap();
            let pairs: Vec<_> = game.asked.iter().map(|(_, pair)| *pair).collect();
            assert_eq!((pairs, docking.is_ok()), (asked, game.is_docked()));
            // A try that hangs is over as soon as the game says so.
            let tries = game.asked.windows(2).map(|t| t[1].0 - t[0].0);
            assert!(tries.clone().all(|s| s < 26.0), "{:?} s", tries.collect::<Vec<_>>());
        }
    }

    fn quay(closes: fn(Option<[u64; 2]>) -> bool) -> Dock {
        Dock { id: "dock-1", place: PLACE, lane: "quay", ready: [1, 1], closes, hold: vec![] }
    }

    #[tokio::test(start_paused = true)]
    async fn a_docking_flies_in_again_after_a_flight_that_ended_too_far_out() {
        let opts = RunOptions::default();
        for (short_flights, docked) in [(1, true), (9, false)] {
            let mut game = ship_at_a_dock(1_000.0, quay(|_| true));
            game.short_flights = short_flights;
            let mut ctx = ExecContext::new(0.0, &opts);
            let docking = dock_at(&mut game, "dock-1", &mut ctx).await.unwrap();
            assert_eq!((game.is_docked(), docking.is_ok()), (docked, docked));
            assert_eq!(game.asked.len(), usize::from(docked));
            let why = docking.err().unwrap_or_default();
            assert!(docked || why.contains("Get within 250 m"), "{why}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_docking_stops_when_asked_and_leaves_docking_mode() {
        let dir = tempfile::tempdir().unwrap();
        let control = dir.path().join("control.json");
        let opts = RunOptions { control_file: Some(control.clone()), ..RunOptions::default() };
        let mut game = ship_at_a_dock(100.0, quay(|_| false));
        let stop = move || crate::daemon::write_stop_request(&control, "test").map(drop).unwrap();
        game.ship.then = Some((15.0, Box::new(stop)));
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = dock_at(&mut game, "dock-1", &mut ctx).await.unwrap_err();
        assert!(err.to_string().starts_with("docking stopped cleanly"), "{err}");
        assert_eq!(game.call("get_dock_status", json!({})).await.unwrap()["docking_mode"], json!(false));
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

        let freed = make_loot_room(&mut client, 50.0).await.unwrap();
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

    #[tokio::test]
    async fn refuel_skips_zero_load_incompatible_stack_and_never_spins() {
        // Case 1: first stack (Field Fuel) returns loads=0; skips it and loads second stack (D-Fuel).
        let mut client = MockClient::new();
        client.set_default("get_vitals", json!({"fuel": 1082.0, "fuel_capacity": 1400.0}));
        client.set_default(
            "list_cargo",
            json!({
                "items": [
                    {"item_id": 1000000000010u64, "type_id": 99001, "type_name": "Field Fuel", "is_fuel": true, "quantity": 500.0},
                    {"item_id": 1000000000011u64, "type_id": 98667, "type_name": "D-Fuel", "is_fuel": true, "quantity": 400.0}
                ]
            }),
        );
        // Even if D-Fuel is tried first and returns loads=0 (e.g. bay holds Field Fuel),
        // it must try the next stack (Field Fuel) instead of looping on the first stack!
        client.push_reply(
            "refuel",
            json!({"amount": 0.0, "loads": 0, "pending": false, "requested": 0}),
        );
        client.push_reply(
            "refuel",
            json!({"amount": 318.0, "loads": 1, "pending": false, "requested": 318}),
        );
        client.set_default(
            "refuel",
            json!({"amount": 0.0, "loads": 0, "pending": false, "requested": 0}),
        );

        let opts = fast_opts();
        let out = refuel_bays_from_cargo(&mut client, None, None, None, Some(1400.0), &opts)
            .await
            .expect("must skip 0-load stack and load the compatible second stack");
        assert_eq!(out["loads"], json!(1));
        let refuel_ids: Vec<u64> = client
            .history()
            .iter()
            .filter(|c| c.command == "refuel")
            .filter_map(|c| c.arguments["item_id"].as_u64())
            .collect();
        assert!(refuel_ids.contains(&1000000000011));
        assert!(refuel_ids.contains(&1000000000010));

        // Case 2: only incompatible Field Fuel in cargo (loads=0):
        // - Without explicit to_kg: accepts current bay level cleanly after 1 attempt.
        // - With explicit to_kg=1400 while bays are 1082: fails cleanly with reason, never spins.
        let mut incompat = MockClient::new();
        incompat.set_default("get_vitals", json!({"fuel": 1082.0, "fuel_capacity": 1400.0}));
        incompat.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 1000000000020u64, "type_id": 99001, "type_name": "Field Fuel", "is_fuel": true, "quantity": 500.0}]}),
        );
        incompat.set_default(
            "refuel",
            json!({"amount": 0.0, "loads": 0, "pending": false, "requested": 0}),
        );

        let ok_res = refuel_bays_from_cargo(&mut incompat, None, None, None, None, &opts)
            .await
            .expect("best-effort refuel with only incompatible stack must accept current level");
        assert_eq!(ok_res["loads"], json!(0));
        assert_eq!(ok_res["accepted_current"], json!(true));
        assert_eq!(
            incompat.history().iter().filter(|c| c.command == "refuel").count(),
            1,
            "must try incompatible stack at most once, never spinning"
        );

        let err = refuel_bays_from_cargo(&mut incompat, None, None, None, Some(1400.0), &opts)
            .await
            .expect_err("explicit to_kg target must fail cleanly when 0 kg loaded across all stacks");
        assert!(err.to_string().contains("loaded 0 kg across"), "{err:#}");
    }
}
