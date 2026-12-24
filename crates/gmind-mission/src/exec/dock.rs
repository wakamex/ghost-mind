//! Docking, refueling, and safe cargo-room management executors (`Refuel`, `Dock`, `make_loot_room`,
//! `loot_with_room`).

use crate::exec::ExecContext;
use crate::exec::flight::{Destination, fly_object_guarded, monitor_guided_flight, wait_for_flight_unsuppressed};
use crate::exec::nav::order_flight;
use crate::exec::pace::{Patience, SOON, up_to};
use crate::fuel::MIN_LOADABLE_FUEL_STACK_KG;
use crate::resolve::{ball_id_json_value, resolve_target};
use crate::runner::RunOptions;
use crate::step::{ModuleTarget, Target};
use anyhow::{Context, Result, bail};
use ghost_world::shapes::parse_id_string;
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::time::Duration;
use tokio::time::Instant;

/// Looks, one every `SOON`, at a looted wreck that is still listed as lootable, before the ship asks what is left in it.
/// That opens the wreck, which may be in the way of the goods, while the list is only what the game shows anyway.
const LOOKS_PER_QUESTION: usize = 20;
/// Questions until the ship leaves a wreck that nothing has left. The longest it has taken was between 15 and 25 s, with
/// 770 stacks in the hold.
const QUESTIONS: usize = 6;
/// How much room a ship makes at least when a loot needs some, as a multiple of what that loot needs. The loots after it
/// then find room as well: a throw takes 3 s.
const SPARE_ROOM: f64 = 3.0;
/// The game allows this many throws in such a time. It refuses one more, but only after 11 s.
const THROWS: usize = 5;
const THROWS_PER: Duration = Duration::from_secs(300);

/// Strict allowlist of bulky, easily-replaced junk that may be jettisoned to free cargo room for
/// valuable salvage (rare loot, lenses, salves, fuel, and modules are never on this list).
/// Returns `(tier, floor_qty)`: lower tier drops first, each material as a whole, and total quantity
/// aboard never drops below `floor_qty`.
pub fn loot_junk_rule(type_name: &str) -> Option<(u8, f64)> {
    match type_name {
        "Emergency Container" | "Debris" => Some((0, 0.0)),
        "Iron sulfide" => Some((1, 0.0)),
        "Serpentine" => Some((2, 0.0)),
        "Olivine" => Some((3, 60_000.0)),
        "Carbon" | "Pyroxene" => Some((4, 10_000.0)),
        "Feldspar" | "Silica" => Some((4, 1_000.0)),
        "Nickel-iron" => Some((5, 80_000.0)),
        "Organics" => Some((6, 20_000.0)),
        "Water" => Some((6, 15_000.0)),
        _ => None,
    }
}

pub fn is_full_hold_error(reason: &str) -> bool {
    reason.contains(" m3 free")
        || reason.contains("NotEnoughCargoSpace")
        || reason.contains("DestinationFull")
        || reason.contains("not enough cargo")
}

/// Frees at least `to_free_m3` in the largest non-dedicated cargo hold when less than `min_free_m3` are free in it, by
/// jettisoning only whole stacks on `loot_junk_rule` that remain above their per-material floor. Of a material it throws
/// out all that may go, so that the next throw is long in coming. Whether it threw out any: while the game would refuse
/// a throw, it throws out nothing, or it `waits` until the game takes one again.
pub async fn make_loot_room(
    client: &mut impl GhostClient,
    min_free_m3: f64,
    to_free_m3: f64,
    waits: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<bool> {
    if min_free_m3 <= 0.0 {
        return Ok(false);
    }
    let cargo = client.call("list_cargo", json!({})).await.unwrap_or_default();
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
    let need = to_free_m3 - free_m3;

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
    cands.sort_by(|a, b| (a.0, &a.4).cmp(&(b.0, &b.4)).then_with(|| b.2.total_cmp(&a.2)));

    let mut freed = 0.0;
    let mut ids = Vec::new();
    let mut last = String::new();
    for (_, floor, vol, id, name, qty) in cands {
        if freed >= need && name != last {
            break;
        }
        last.clone_from(&name);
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
    if let Some(fifth_last) = ctx.thrown.len().checked_sub(THROWS) {
        let again_in = (ctx.thrown[fifth_last] + THROWS_PER).saturating_duration_since(Instant::now());
        if !again_in.is_zero() && !waits {
            return Ok(false);
        }
        ctx.watch(client, &[], again_in, "waiting to make room in the hold").await?;
    }
    let thrown = ctx.order(client, "jettison", json!({"item_ids": ids}), "making room in the hold").await?;
    ctx.thrown.push(Instant::now());
    Ok(thrown.is_ok())
}

/// Loots `target`, for which `min_room_m3` have to be free. When the loot does not fit, it makes more room and tries once
/// again. Returns the game's answer.
pub async fn loot_with_room(
    client: &mut impl GhostClient,
    target: &str,
    min_room_m3: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Result<Value>> {
    make_loot_room(client, min_room_m3, SPARE_ROOM * min_room_m3, false, ctx).await?;
    let loot = json!({"ball_id": target});
    let mut looted = ctx.order(client, "loot", loot.clone(), "looting").await?;
    let more_m3 = min_room_m3.max(80.0);
    if looted.as_ref().is_err_and(|err| is_full_hold_error(&err.to_string()))
        && make_loot_room(client, more_m3, more_m3, true, ctx).await?
    {
        looted = ctx.order(client, "loot", loot, "looting").await?;
    }
    if let Ok(ref answer) = looted {
        ctx.looted_last = answer["contents"].as_array().map(|held| (target.to_owned(), held.len()));
    }
    Ok(looted)
}

/// Stays until the game has emptied what the ship looted last, and starts on the flight `next` meanwhile, which turns the
/// ship. The goods come aboard some 3 s after the answer to a loot, about as long as a turn takes, or 7 to 10 s when the
/// game is slow, and mostly not once the ship is out of reach. What does not fit into the hold stays behind.
pub(crate) async fn see_emptied(
    client: &mut impl GhostClient,
    mut next: Option<Value>,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let Some((id, held)) = ctx.looted_last.take() else { return Ok(()) };
    let look = up_to(SOON, ctx.options.poll_interval);
    for question in 1..=QUESTIONS {
        let mut patience = Patience::new(LOOKS_PER_QUESTION, look);
        while patience.lasts(look) {
            let left = client.call("list_overview", json!({"lootable_only": true, "limit": 100})).await;
            let left = left.unwrap_or_default();
            let mut left = left["objects"].as_array().into_iter().flatten();
            if !left.any(|object| parse_id_string(&object["ball_id"]).is_some_and(|other| other == id)) {
                return Ok(());
            }
            if let Some(flight) = next.take() {
                order_flight(client, flight).await?;
            }
            ctx.watch(client, &[], look, "looting").await?;
        }
        let rest = client.call("list_container", json!({"ball_id": ball_id_json_value(&id)})).await.unwrap_or_default();
        let stacks = rest["items"].as_array().map(Vec::len);
        if stacks != Some(held) || question == QUESTIONS {
            ctx.options.log_decision("not_emptied", json!({"ball_id": id, "stacks": stacks}));
            break;
        }
    }
    Ok(())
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
        if let Ok(v) = client.call("get_vitals", json!({})).await
            && (fuel_bays_full(&v) || v["fuel"].as_f64().is_some_and(|kg| kg > before_kg + 0.5))
        {
            return;
        }
    }
}

/// What a refuelling is to load. By default it fills the bays with the best fuel in the hold that they take.
#[derive(Debug, Clone, Copy, Default)]
pub struct FuelWanted<'a> {
    /// One load of this much, or with 0 of as much as fits.
    pub amount: Option<u64>,
    pub fuel_type: Option<&'a str>,
    /// Loads nothing when the bays hold this much already.
    pub floor_kg: Option<f64>,
    /// Ends with this much in the bays, and fails when no stack in the hold gives any of it.
    pub to_kg: Option<f64>,
}

/// How many loads a refuelling orders at most.
const MOST_LOADS: usize = 16;

/// Fills the fuel bays from the hold, one load after the other, and leaves out the stacks that the bays do not take. With
/// `ctx` it looks after the ship meanwhile, as a step does. An escape that is short of fuel gives none: it is in danger
/// already.
pub async fn execute_refuel(
    client: &mut impl GhostClient,
    wanted: FuelWanted<'_>,
    options: &RunOptions,
    mut ctx: Option<&mut ExecContext<'_>>,
) -> Result<Value> {
    const DOING: &str = "refuelling";
    let FuelWanted { amount, fuel_type, floor_kg, to_kg } = wanted;
    let vitals = client.call("get_vitals", json!({})).await.unwrap_or_default();
    let mut fuel_kg = vitals["fuel"].as_f64().unwrap_or(0.0);
    if let Some(floor) = floor_kg.filter(|floor| fuel_kg >= *floor) {
        return Ok(json!({"skipped": true, "fuel_kg": fuel_kg, "floor_kg": floor}));
    }
    if let Some(goal) = to_kg.filter(|goal| fuel_kg >= *goal) {
        return Ok(json!({"skipped": true, "fuel_kg": fuel_kg, "to_kg": goal}));
    }
    if fuel_bays_full(&vitals) {
        return Ok(json!({"skipped": true, "reason": "bays_full", "fuel_kg": fuel_kg}));
    }

    let (mut loads, mut tried, mut last) = (0, 0, Value::Null);
    let mut skipped: HashSet<String> = HashSet::new();
    for _ in 0..MOST_LOADS {
        if let Some(ctx) = &mut ctx {
            ctx.look(client, DOING).await?;
        }
        let vitals = client.call("get_vitals", json!({})).await.unwrap_or_default();
        fuel_kg = vitals["fuel"].as_f64().unwrap_or(fuel_kg);
        if fuel_bays_full(&vitals) || to_kg.is_some_and(|goal| fuel_kg >= goal) {
            break;
        }
        let Some((order, stack)) = pick_cargo_fuel_args(client, fuel_type, amount, &skipped).await else {
            break;
        };
        tried += 1;
        let loaded = match &mut ctx {
            Some(ctx) => ctx.order(client, "refuel", order, DOING).await?,
            None => client.call("refuel", order).await,
        };
        let reply = match loaded {
            Ok(reply) => reply,
            Err(err) => {
                let why = format!("{err:#}");
                if !is_refuel_other_fuel_error(&why) {
                    if !is_refuel_full_refusal(&why) {
                        return Err(err);
                    }
                    // It has loaded what there was room for.
                    if loads > 0 {
                        break;
                    }
                }
                skipped.insert(stack);
                continue;
            }
        };
        loads += reply["loads"].as_u64().unwrap_or(0);
        if reply["pending"] == true {
            wait_for_fuel(client, fuel_kg, options).await;
        } else if stack_is_spent(&reply) {
            skipped.insert(stack);
        }
        last = reply;
        if amount.is_some() && loads > 0 {
            break;
        }
    }

    let vitals = client.call("get_vitals", json!({})).await.unwrap_or_default();
    fuel_kg = vitals["fuel"].as_f64().unwrap_or(fuel_kg);
    let is_refused = loads == 0 && tried > 0;
    if let Some(goal) = to_kg.filter(|goal| is_refused && fuel_kg < *goal) {
        anyhow::bail!(
            "refuel loaded 0 kg across {tried} cargo fuel stack(s) (bays at {fuel_kg:.0} kg < target {goal:.0} kg; bays full or incompatible fuel type)"
        );
    }
    Ok(json!({
        "loads": loads,
        "fuel_type": fuel_type,
        "fuel_kg": fuel_kg,
        "accepted_current": is_refused,
        "result": last,
    }))
}

/// How near to fly to what the ship docks with. The game can call a flight to a port over once that is within 250 m, and
/// dockings that began some 160 m away broke off at once. All seven that began after a flight to 65 m closed.
pub(crate) const BESIDE_M: f64 = 70.0;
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
        // `dock` flies straight at the port.
        wait_for_flight_unsuppressed(client, options).await;
        let flight = json!({"ball_id": ball, "distance": 1});
        order_flight(client, flight).await.context("fly_to dock failed")?;
        let to = Destination::Object(ball_id);
        monitor_guided_flight(client, to, 1.0, hull_damage, options).await?;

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
    if resolved.distance_m > BESIDE_M {
        fly_object_guarded(client, id, BESIDE_M, ctx.baseline_hull_damage, ctx.options)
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

    ctx.look(client, "going aboard").await?;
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
    use gmind_client::{GameError, MockClient};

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
        let below = |floor: f64| FuelWanted { floor_kg: Some(floor), ..FuelWanted::default() };

        // Fuel 300 >= floor 250 -> skipped without calling refuel.
        let skipped = execute_refuel(&mut client, below(250.0), &opts, Some(&mut ctx)).await.unwrap();
        assert_eq!(skipped["skipped"], json!(true));
        assert!(!client.history().iter().any(|c| c.command == "refuel"));

        // Fuel 300 < floor 500 -> loops until pending=false, loads=0.
        client.push_reply("refuel", json!({"issued": true, "loads": 1, "pending": true}));
        client.set_default("refuel", json!({"issued": true, "loads": 0, "pending": false}));
        let out = execute_refuel(&mut client, below(500.0), &opts, Some(&mut ctx)).await.unwrap();
        assert_eq!(out["loads"], json!(1));
        assert_eq!(
            client.history().iter().filter(|c| c.command == "refuel").count(),
            2
        );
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

        let all = FuelWanted::default();
        execute_refuel(&mut client, all, &opts, Some(&mut ctx)).await.unwrap();
        execute_refuel(&mut client, all, &opts, None).await.unwrap();
        assert_eq!(refuels(&client), Vec::<Value>::new());

        // A stack the game can load is still used, and it is the only one tried.
        items.push(d_fuel(6000, 40.5));
        client.set_default("list_cargo", json!({"items": items}));
        let d_fuel = FuelWanted { fuel_type: Some("D-Fuel"), ..all };
        execute_refuel(&mut client, d_fuel, &opts, Some(&mut ctx)).await.unwrap();
        execute_refuel(&mut client, all, &opts, None).await.unwrap();
        assert_eq!(refuels(&client), vec![json!(6000), json!(6000)]);
    }

    #[tokio::test]
    async fn an_amount_of_fuel_is_ordered_once() {
        for pending in [false, true] {
            let mut client = MockClient::new();
            seed_clean(&mut client);
            let stack = json!({"item_id": 1, "type_id": 98667, "type_name": "D-Fuel", "quantity": 500.0});
            client.set_default("list_cargo", json!({"items": [stack]}));
            client.set_default("refuel", json!({"issued": true, "loads": 1, "pending": pending}));
            let wanted = FuelWanted { amount: Some(100), ..FuelWanted::default() };
            let out = execute_refuel(&mut client, wanted, &fast_opts(), None).await.unwrap();
            let orders: Vec<_> = client.history().iter().filter(|call| call.command == "refuel").collect();
            assert_eq!((orders.len(), &orders[0].arguments, &out["loads"]), (1, &json!({"item_id": 1, "amount": 100}), &json!(1)));
        }
    }

    #[tokio::test]
    async fn a_refuelling_asks_no_stack_again_that_the_bays_refuse() {
        for why in ["other_fuel: the bay holds another fuel", "tank_full: no bay takes it"] {
            let mut client = MockClient::new();
            seed_clean(&mut client);
            let stack = |id: u64, kind: &str| json!({"item_id": id, "type_name": kind, "quantity": 500.0, "is_fuel": true});
            client.set_default("list_cargo", json!({"items": [stack(1, "D-Fuel"), stack(2, "C-Fuel")]}));
            client.push_error("refuel", GameError::new(-32000, "game_error", why));
            client.set_default("refuel", json!({"amount": 100.0, "loads": 1, "pending": false, "requested": 500}));
            execute_refuel(&mut client, FuelWanted::default(), &fast_opts(), None).await.unwrap();
            let orders = client.history().iter().filter(|call| call.command == "refuel");
            let stacks: Vec<_> = orders.map(|call| &call.arguments["item_id"]).collect();
            assert_eq!(stacks, [&json!(1), &json!(2)], "{why}");
        }
    }

    #[tokio::test]
    async fn a_refuelling_ends_with_as_much_as_was_asked_for() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        let bays = |kg: f64| json!({"hull_hp": 2000.0, "hull_damage": 0.0, "fuel": kg, "fuel_capacity": 1400.0});
        // One look before the first load, and one before the second.
        for kg in [300.0, 300.0] {
            client.push_reply("get_vitals", bays(kg));
        }
        client.set_default("get_vitals", bays(700.0));
        let stack = json!({"item_id": 1, "type_id": TYPE_ID_D_FUEL, "type_name": "D-Fuel", "quantity": 900.0});
        client.set_default("list_cargo", json!({"items": [stack]}));
        client.set_default("refuel", json!({"amount": 400.0, "loads": 1, "pending": false, "requested": 400}));
        let up_to = FuelWanted { to_kg: Some(700.0), ..FuelWanted::default() };
        let out = execute_refuel(&mut client, up_to, &fast_opts(), None).await.unwrap();
        assert_eq!((&out["loads"], &out["fuel_kg"]), (&json!(1), &json!(700.0)));
    }

    #[tokio::test]
    async fn nobody_goes_aboard_another_ship_in_danger() {
        for attacked in [false, true] {
            let mut client = MockClient::new();
            seed_clean(&mut client);
            let hull = json!({"ball_id": "77", "name": "Barge 1", "type_name": "Assembly", "distance": 500.0});
            client.set_default("list_nearby", json!({"objects": [hull]}));
            client.set_default("list_overview", json!({"objects": [hull]}));
            client.set_default("board_ship", json!({"settled": true}));
            let stranger = json!({"ball_id": "9", "type_name": "Reflex", "npc": false, "pilot_id": 5, "distance": 3000.0,
                "targeting_me": attacked, "attacking_me": attacked, "speed": 0.0});
            client.set_default("list_ships", json!({"ships": if attacked { vec![stranger] } else { vec![] }}));
            let opts = fast_opts();
            let mut ctx = ExecContext::new(0.0, &opts);
            let aboard = execute_board_ship(&mut client, &Target::ByBallId("77".into()), &mut ctx).await;
            let ordered = client.history().iter().any(|call| call.command == "board_ship");
            assert_eq!((aboard.is_ok(), ordered), (!attacked, !attacked), "{aboard:?}");
        }
    }

    #[tokio::test]
    async fn loot_that_does_not_fit_is_taken_once_there_is_room() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        let hold = json!({"container_id": 1, "capacity": 500.0, "free": 70.0, "dedicated": false});
        let junk = |id: u8, name| {
            json!({"item_id": id, "container_id": 1, "type_name": name, "quantity": 500.0, "volume": 20.0})
        };
        let junk = [junk(9, "Iron sulfide"), junk(8, "Serpentine")];
        client.set_default("list_cargo", json!({"containers": [hold], "items": junk}));
        let full = "Your cargo has 1.5 m3 free; the smallest unit here needs 10.0 m3";
        client.push_error("loot", GameError::new(-32000, "cargo_full", full));
        client.set_default("loot", json!({"taken": 1}));
        client.set_default("jettison", json!({"issued": true}));
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        loot_with_room(&mut client, "wreck", 60.0, &mut ctx).await.unwrap().unwrap();
        let orders: Vec<_> = client.history().iter().map(|call| &call.command[..]).collect();
        let orders: Vec<_> = orders.into_iter().filter(|name| ["loot", "jettison"].contains(name)).collect();
        assert_eq!(orders, ["loot", "jettison", "loot"]);
        let thrown = client.history().iter().find(|call| call.command == "jettison").unwrap();
        assert_eq!(thrown.arguments["item_ids"], json!([9]), "80 m3 are enough for one that does not fit");
    }

    #[tokio::test(start_paused = true)]
    async fn a_loot_that_may_fit_does_not_wait_for_a_throw_that_the_game_would_refuse() {
        let opts = fast_opts();
        for (throws, orders) in [(4, vec!["jettison", "loot"]), (5, vec!["loot"])] {
            let mut client = MockClient::new();
            seed_clean(&mut client);
            let hold = json!({"container_id": 1, "capacity": 500.0, "free": 10.0, "dedicated": false});
            let junk = json!({"item_id": 9, "container_id": 1, "type_name": "Debris", "quantity": 1.0, "volume": 60.0});
            client.set_default("list_cargo", json!({"containers": [hold], "items": [junk]}));
            client.set_default("jettison", json!({"issued": true}));
            client.set_default("loot", json!({"taken": 1}));
            let mut ctx = ExecContext::new(0.0, &opts);
            ctx.thrown = vec![Instant::now(); throws];
            loot_with_room(&mut client, "wreck", 20.0, &mut ctx).await.unwrap().unwrap();
            let given = client.history().iter().map(|call| &call.command[..]);
            let given: Vec<_> = given.filter(|name| ["loot", "jettison"].contains(name)).collect();
            assert_eq!(given, orders, "after {throws} throws");
        }
    }

    #[tokio::test]
    async fn a_loot_that_lacks_room_gets_three_times_what_it_needs() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        let hold = json!({"container_id": 1, "capacity": 500.0, "free": 10.0, "dedicated": false});
        let goods = [(1, "Debris"), (2, "Emergency Container"), (3, "Iron sulfide"), (4, "Serpentine")];
        let junk = goods.map(|(id, name)| json!({"item_id": id, "type_name": name, "quantity": 1.0, "volume": 20.0}));
        client.set_default("list_cargo", json!({"containers": [hold], "items": junk}));
        client.set_default("jettison", json!({"issued": true}));
        client.set_default("loot", json!({"taken": 1}));
        let opts = fast_opts();
        loot_with_room(&mut client, "wreck", 20.0, &mut ExecContext::new(0.0, &opts)).await.unwrap().unwrap();
        let thrown = client.history().iter().find(|call| call.command == "jettison").unwrap();
        assert_eq!(thrown.arguments["item_ids"], json!([1, 2, 3]));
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
            let mut ctx = ExecContext::new(0.0, &opts);
            let ctx = step.then_some(&mut ctx);
            execute_refuel(&mut client, FuelWanted::default(), &opts, ctx).await.unwrap();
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
            Box::pin(crate::runner::execute_step(&mut game, &undock, 0.0, &opts)).await.unwrap();
            assert!(!game.is_docked());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_docking_begins_near_enough_also_when_the_last_flight_ends_at_once() {
        let opts = RunOptions::default();
        for distance_m in [1_000.0, 200.0, 60.0] {
            let mut game = ship_at_a_dock(distance_m, quay(|_| true));
            game.stops_in_reach = true;
            let mut ctx = ExecContext::new(0.0, &opts);
            execute_dock(&mut game, &Target::ByBallId("dock-1".into()), false, true, &mut ctx).await.unwrap();
            assert_eq!((game.is_docked(), game.asked.len()), (true, 1), "from {distance_m} m");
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
                    {"item_id": "junk-0", "container_id": 1, "type_name": "Debris", "quantity": 360.0, "volume": 54.0},
                    {"item_id": "floor-1", "container_id": 1, "type_name": "Carbon", "quantity": 5000.0, "volume": 50.0}
                ]
            }),
        );
        client.set_default("jettison", json!({"ok": true}));

        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        assert!(!make_loot_room(&mut client, 10.0, 200.0, false, &mut ctx).await.unwrap(), "10 m3 are free");
        let (one, both) = (json!(["junk-0"]), json!(["junk-0", "junk-1"]));
        for (needs_m3, frees_m3, thrown) in [(50.0, 50.0, &one), (50.0, 75.0, &both), (200.0, 200.0, &both)] {
            assert!(make_loot_room(&mut client, needs_m3, frees_m3, false, &mut ctx).await.unwrap());
            let call = client.history().iter().rfind(|c| c.command == "jettison").unwrap();
            assert_eq!(&call.arguments["item_ids"], thrown, "{frees_m3} m3 for one that needs {needs_m3}");
        }
    }

    #[tokio::test]
    async fn a_throw_takes_all_of_a_good_but_what_the_ship_keeps() {
        let stack = |id: &str, name: &str, kg: f64, m3: f64| {
            json!({"item_id": id, "container_id": 1, "type_name": name, "quantity": kg, "volume": m3})
        };
        let items = [
            stack("water-20", "Water", 20_000.0, 20.0),
            stack("water-12", "Water", 12_000.0, 12.0),
            stack("water-4", "Water", 4_000.0, 4.0),
            stack("organics-30", "Organics", 30_000.0, 27.0),
            stack("organics-15", "Organics", 15_000.0, 13.5),
            stack("organics-1", "Organics", 1_000.0, 0.9),
            stack("iron-70", "Nickel-iron", 70_000.0, 9.0),
            stack("iron-30", "Nickel-iron", 30_000.0, 4.0),
            stack("iron-10", "Nickel-iron", 10_000.0, 1.3),
        ];
        let mut client = MockClient::new();
        let holds = json!([{"container_id": 1, "capacity": 500.0, "free": 0.0, "dedicated": false}]);
        client.set_default("list_cargo", json!({"containers": holds, "items": items}));
        client.set_default("jettison", json!({"ok": true}));
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        // Of each good that it throws out goes all that may, though one stack would do.
        for (m3, last) in [(5.0, 3), (400.0, 4)] {
            assert!(make_loot_room(&mut client, m3, m3, false, &mut ctx).await.unwrap());
            let thrown = client.history().iter().rfind(|c| c.command == "jettison").unwrap();
            let goes = ["iron-30", "organics-15", "organics-1", "water-20"];
            assert_eq!(thrown.arguments["item_ids"], json!(goes[..last]), "{m3} m3");
        }
    }

    #[tokio::test]
    async fn refuel_treats_followup_custom_notify_after_pending_load_as_full() {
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
        let out = execute_refuel(&mut client, FuelWanted::default(), &opts, None)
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
        let up_to = FuelWanted { to_kg: Some(1400.0), ..FuelWanted::default() };
        let out = execute_refuel(&mut client, up_to, &opts, None)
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

        let ok_res = execute_refuel(&mut incompat, FuelWanted::default(), &opts, None)
            .await
            .expect("best-effort refuel with only incompatible stack must accept current level");
        assert_eq!(ok_res["loads"], json!(0));
        assert_eq!(ok_res["accepted_current"], json!(true));
        assert_eq!(
            incompat.history().iter().filter(|c| c.command == "refuel").count(),
            1,
            "must try incompatible stack at most once, never spinning"
        );

        let err = execute_refuel(&mut incompat, up_to, &opts, None)
            .await
            .expect_err("explicit to_kg target must fail cleanly when 0 kg loaded across all stacks");
        assert!(err.to_string().contains("loaded 0 kg across"), "{err:#}");
    }
}
