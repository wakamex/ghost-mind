//! Docking, refueling, and safe cargo-room management executors (`Refuel`, `Dock`, `make_loot_room`,
//! `loot_with_room`).

use crate::exec::ExecContext;
use crate::exec::flight::{
    Destination, break_cloak, ensure_uncloaked, fly_object_guarded, is_cloak_refusal,
    monitor_guided_flight, wait_for_flight_unsuppressed,
};
use crate::exec::nav::order_flight;
use crate::exec::pace::{Patience, SOON, up_to};
use crate::fuel::{MIN_LOADABLE_FUEL_STACK_KG, tank_fuel_kg};
use crate::resolve::{ball_id_json_value, object_ball_id, parse_vec3, resolve_target_settling};
use crate::runner::RunOptions;
use crate::step::{ModuleTarget, Target};
use anyhow::{Context, Result, bail};
use ghost_world::shapes::{Vec3, add, dot, parse_id_string, scale};
use gmind_client::{GhostClient, HullSince};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
pub use gmind_spec::dock_types::{DropGoods, JUNK, Keep, METAL, goods};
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
/// How much room metal makes, as a multiple of what the next loot needs. Much less than [`SPARE_ROOM`], because metal is
/// worth more than the throws that it takes.
const METAL_ROOM: f64 = 1.5;
/// The game allows this many throws in such a time. It refuses one more, but only after 11 s.
pub const THROWS: usize = 5;
pub const THROWS_PER: Duration = Duration::from_secs(300);
use crate::exec::can::MAX_JETTISON_ITEMS;











/// Goods in `drop` that are not explicitly protected by `keep`.
pub fn effective_drop(drop: &DropGoods, keep: &Keep) -> DropGoods {
    DropGoods(
        drop.0
            .iter()
            .filter(|name| !keep.contains(name))
            .cloned()
            .collect(),
    )
}

pub fn is_full_hold_error(reason: &str) -> bool {
    reason.contains(" m3 free")
        || reason.contains("NotEnoughCargoSpace")
        || reason.contains("DestinationFull")
        || reason.contains("not enough cargo")
}

/// The most room free in any cargo hold that takes general goods, by the answer to `list_cargo`.
pub fn free_room_m3(cargo: &Value) -> Option<f64> {
    cargo["containers"]
        .as_array()?
        .iter()
        .filter(|hold| hold["dedicated"] != true)
        .filter_map(|hold| hold["free"].as_f64())
        .reduce(f64::max)
}

/// How many m3 of room in the hold a full-hold refusal says the order needed, if it names that.
pub fn room_needed_m3(reason: &str) -> Option<f64> {
    if !is_full_hold_error(reason) {
        return None;
    }
    let low = reason.to_ascii_lowercase();
    let leading = |tail: &str| {
        let num = tail.trim_start_matches([' ', ':', '=']);
        let end = num.find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(num.len());
        num[..end].parse::<f64>().ok().filter(|n| n.is_finite() && *n > 0.0)
    };
    for tag in ["required", "requires", "needs", "need"] {
        for (at, _) in low.match_indices(tag) {
            if let Some(m3) = leading(&low[at + tag.len()..]) {
                return Some(m3);
            }
        }
    }
    for tag in [" cargo units", " m3 would be required", " m3 required", " m3 needed"] {
        if let Some((head, _)) = low.split_once(tag)
            && let Some(word) = head.split_whitespace().next_back()
            && let Some(m3) = leading(word)
        {
            return Some(m3);
        }
    }
    None
}

/// The stacks in a hold that go to free `to_free_m3` more in it, beyond what stays of each good and what `keep` names.
/// Goods in `drop` (not explicitly protected in `keep`) go first with floor 0. Of [`JUNK`] go all stacks that may, so
/// that the next throw is long in coming. [`METAL`] goes a stack at a time, and only until `metal_frees_m3` are freed.
fn stacks_to_throw_out(
    cargo: &Value,
    hold: &Value,
    to_free_m3: f64,
    metal_frees_m3: f64,
    keep: &Keep,
    drop: &DropGoods,
) -> Vec<Value> {
    let items = || cargo["items"].as_array().into_iter().flatten();
    let mut totals: HashMap<String, f64> = HashMap::new();
    for it in items() {
        if let Some(name) = it["type_name"].as_str() {
            *totals.entry(name.to_owned()).or_insert(0.0) += it["quantity"].as_f64().unwrap_or(0.0);
        }
    }

    let mut cands: Vec<(usize, f64, f64, Value, String, f64)> = items()
        .filter(|it| it["container_id"].is_null() || hold.is_null() || it["container_id"] == *hold)
        .filter_map(|it| {
            let name = it["type_name"].as_str()?;
            let (place, floor) = if drop.contains(name) && !keep.contains(name) {
                (0, 0.0)
            } else {
                let (p, f) = keep.rule(name)?;
                (p + 1, f)
            };
            let vol = it["volume"].as_f64().unwrap_or(1.0).max(0.01);
            let qty = it["quantity"].as_f64().unwrap_or(0.0);
            let id = it["item_id"].clone();
            Some((place, floor, vol, id, name.to_owned(), qty))
        })
        .collect();
    cands.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.2.total_cmp(&a.2)));

    let mut freed = 0.0;
    let mut ids = Vec::new();
    let mut last = String::new();
    for (place, floor, vol, id, name, qty) in cands {
        if ids.len() >= MAX_JETTISON_ITEMS {
            break;
        }
        let is_drop = place == 0;
        let is_metal = place > JUNK.len();
        let is_enough = freed >= if is_metal { metal_frees_m3 } else { to_free_m3 };
        if !is_drop && is_enough && (is_metal || name != last) {
            break;
        }
        last.clone_from(&name);
        let rem = totals.get_mut(&name).expect("counted above");
        if floor > 0.0 && *rem - qty + 1e-6 < floor {
            continue;
        }
        *rem -= qty;
        freed += vol;
        ids.push(id);
    }
    ids
}

/// Stacks across non-dedicated holds whose `type_name` is in `drop` and not explicitly protected by
/// `keep` (up to [`MAX_JETTISON_ITEMS`] per batch).
pub fn drop_stacks(cargo: &Value, drop: &DropGoods, keep: &Keep) -> (Vec<Value>, Vec<String>) {
    drop_stacks_excluding(cargo, drop, keep, &std::collections::HashSet::new())
}

fn drop_stacks_excluding(
    cargo: &Value,
    drop: &DropGoods,
    keep: &Keep,
    skip_ids: &std::collections::HashSet<String>,
) -> (Vec<Value>, Vec<String>) {
    if drop.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let dedicated: Vec<&Value> = cargo["containers"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|hold| hold["dedicated"] == true)
        .map(|hold| &hold["container_id"])
        .collect();
    let mut ids = Vec::new();
    let mut names = BTreeSet::new();
    for it in cargo["items"].as_array().into_iter().flatten() {
        if ids.len() >= MAX_JETTISON_ITEMS {
            break;
        }
        let in_dedicated = !it["container_id"].is_null() && dedicated.iter().any(|id| **id == it["container_id"]);
        if in_dedicated {
            continue;
        }
        let Some(name) = it["type_name"].as_str() else { continue };
        if drop.contains(name)
            && !keep.contains(name)
            && !it["item_id"].is_null()
            && !skip_ids.contains(&it["item_id"].to_string())
        {
            ids.push(it["item_id"].clone());
            names.insert(name.to_owned());
        }
    }
    (ids, names.into_iter().collect())
}

/// Parses the server's `GenericStopSpamming` or `not_jettisoned` (`retry_after_s`) rate-limit
/// refusal into a safe wait duration before retrying `jettison`.
pub fn parse_stop_spamming_wait(err_text: &str) -> Option<Duration> {
    let lower = err_text.to_ascii_lowercase();
    if lower.contains("genericstopspamming") {
        let ticks = lower.find("remainingtime").and_then(|idx| {
            let rest = &err_text[idx + "remainingtime".len()..];
            let digits: String = rest
                .chars()
                .skip_while(|c| !c.is_ascii_digit())
                .take_while(char::is_ascii_digit)
                .collect();
            digits.parse::<u64>().ok()
        });
        let secs = match ticks {
            Some(t) => (t as f64 / 10_000_000.0 + 0.5).clamp(1.0, 360.0),
            None => 15.0,
        };
        return Some(Duration::from_secs_f64(secs));
    }
    if lower.contains("not_jettisoned") || lower.contains("retry_after_s") {
        let retry_s = lower.find("retry_after_s").and_then(|idx| {
            let rest = &err_text[idx + "retry_after_s".len()..];
            let num: String = rest
                .chars()
                .skip_while(|c| !c.is_ascii_digit())
                .take_while(|c| c.is_ascii_digit() || *c == '.')
                .collect();
            num.parse::<f64>().ok()
        });
        let secs = retry_s.map_or(30.0, |s| (s + 1.0).clamp(1.0, 420.0));
        return Some(Duration::from_secs_f64(secs));
    }
    None
}

/// Proactively jettisons all stacks of goods listed in `ctx.drop` (excluding any explicitly protected
/// in `ctx.keep`), even when the cargo hold still has free space. Respects the game's 5-throws-in-5-min
/// limit; when throttled and `waits` is false, skips cleanly without failing the step.
pub async fn drop_unwanted(
    client: &mut impl GhostClient,
    waits: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<usize> {
    if ctx.drop.is_empty() {
        return Ok(0);
    }
    let mut dropped = 0usize;
    let mut sent = std::collections::HashSet::new();
    loop {
        let cargo = client.call("list_cargo", json!({})).await.unwrap_or_default();
        let (ids, goods) = drop_stacks_excluding(&cargo, &ctx.drop, &ctx.keep, &sent);
        if ids.is_empty() {
            break;
        }
        if let Some(fifth_last) = ctx.thrown.len().checked_sub(THROWS) {
            let again_in = (ctx.thrown[fifth_last] + THROWS_PER).saturating_duration_since(Instant::now());
            if !again_in.is_zero() {
                if !waits {
                    break;
                }
                ctx.watch(client, &[], again_in, "waiting to leave spare goods behind").await?;
            }
        }
        let count = ids.len();
        let sent_keys: Vec<String> = ids.iter().map(Value::to_string).collect();
        let mut thrown = ctx
            .order(client, "jettison", json!({"item_ids": ids}), "leaving spare goods behind")
            .await?;
        if let Err(ref err) = thrown
            && waits
            && let Some(wait) = parse_stop_spamming_wait(&format!("{err:#}"))
        {
            ctx.watch(client, &[], wait, "waiting out jettison rate limit").await?;
            thrown = ctx
                .order(client, "jettison", json!({"item_ids": ids}), "leaving spare goods behind")
                .await?;
        }
        if thrown.is_err() {
            break;
        }
        sent.extend(sent_keys);
        ctx.thrown.push(Instant::now());
        crate::exec::can::record_jettison(ctx.options);
        dropped += count;
        ctx.options.log_decision("dropped_goods", json!({"stacks": count, "goods": goods}));
        if count < MAX_JETTISON_ITEMS {
            break;
        }
    }
    Ok(dropped)
}

/// Frees `to_free_m3` in a cargo hold when no hold has `min_free_m3` free, by [throwing out](stacks_to_throw_out) goods
/// from the largest one, and of equal ones from that with the most room. When nothing in it may go, the next one has its
/// turn. Metal goes only until [`METAL_ROOM`] times `min_free_m3` are free. Whether it threw out any: while the game
/// would refuse a throw, it throws out nothing, or it `waits` until the game takes one again.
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
    let holds = cargo["containers"].as_array().into_iter().flatten().filter(|hold| hold["dedicated"] != true);
    let room = |hold: &Value| Some((hold["capacity"].as_f64().unwrap_or(0.0), hold["free"].as_f64()?));
    let mut holds: Vec<_> = holds.filter_map(|hold| Some((&hold["container_id"], room(hold)?))).collect();
    if holds.iter().any(|(_, (_, free_m3))| *free_m3 >= min_free_m3) {
        return Ok(false);
    }
    holds.sort_by(|(_, a), (_, b)| b.0.total_cmp(&a.0).then(b.1.total_cmp(&a.1)));
    let metal_to_m3 = to_free_m3.min(METAL_ROOM * min_free_m3);
    let mut thrown = holds.into_iter().map(|(hold, (_, free_m3))| {
        stacks_to_throw_out(&cargo, hold, to_free_m3 - free_m3, metal_to_m3 - free_m3, &ctx.keep, &ctx.drop)
    });
    let Some(ids) = thrown.find(|ids| !ids.is_empty()) else {
        return Ok(false);
    };
    let mut dropped_names = BTreeSet::new();
    let mut dropped_quantities: BTreeMap<String, f64> = BTreeMap::new();
    for item in cargo["items"].as_array().into_iter().flatten() {
        if ids.contains(&item["item_id"])
            && let Some(name) = item["type_name"].as_str()
        {
            dropped_names.insert(name.to_owned());
            *dropped_quantities.entry(name.to_owned()).or_insert(0.0) +=
                item["quantity"].as_f64().unwrap_or(0.0);
        }
    }
    if let Some(fifth_last) = ctx.thrown.len().checked_sub(THROWS) {
        let again_in = (ctx.thrown[fifth_last] + THROWS_PER).saturating_duration_since(Instant::now());
        if !again_in.is_zero() && !waits {
            return Ok(false);
        }
        ctx.watch(client, &[], again_in, "waiting to make room in the hold").await?;
    }
    let stack_count = ids.len();
    let mut thrown = ctx.order(client, "jettison", json!({"item_ids": ids}), "making room in the hold").await?;
    if let Err(ref err) = thrown
        && waits
        && let Some(wait) = parse_stop_spamming_wait(&format!("{err:#}"))
    {
        ctx.watch(client, &[], wait, "waiting out jettison rate limit").await?;
        thrown = ctx.order(client, "jettison", json!({"item_ids": ids}), "making room in the hold").await?;
    }
    ctx.thrown.push(Instant::now());
    if thrown.is_ok() {
        crate::exec::can::record_jettison(ctx.options);
        ctx.options.log_decision(
            "dropped_goods",
            json!({
                "reason": "make_loot_room",
                "stacks": stack_count,
                "goods": dropped_names.into_iter().collect::<Vec<_>>(),
                "quantities": dropped_quantities,
            }),
        );
    }
    Ok(thrown.is_ok())
}

#[derive(Debug, Clone)]
pub struct ShipHold {
    pub name: String,
    pub dedicated: bool,
    pub free_m3: f64,
    pub raw: Value,
}

pub fn ship_holds(cargo: &Value) -> Option<Vec<ShipHold>> {
    let arr = cargo["containers"].as_array()?;
    if arr.is_empty() {
        return None;
    }
    let holds: Vec<ShipHold> = arr
        .iter()
        .filter_map(|c| {
            let free = c["free"].as_f64().filter(|f| f.is_finite())?;
            let name = c["name"]
                .as_str()
                .or_else(|| c["type_name"].as_str())
                .unwrap_or("Hold")
                .to_owned();
            Some(ShipHold {
                name,
                dedicated: c["dedicated"] == true,
                free_m3: free,
                raw: c.clone(),
            })
        })
        .collect();
    (!holds.is_empty()).then_some(holds)
}

/// Returns true only when one accepting hold has enough free room for the entire container,
/// making a single `loot` call safe against opening the game's quantity prompt or failing on a
/// multi-hold split.
pub fn container_fits_in_single_accepting_hold(
    container: &Value,
    holds: &[ShipHold],
) -> bool {
    let Some(items) = container["items"].as_array() else {
        return true;
    };
    if items.is_empty() {
        return true;
    }
    let Some(total_m3) = container_total_m3(container) else {
        return true;
    };
    holds.iter().any(|h| {
        h.free_m3 >= total_m3
            && items.iter().all(|it| {
                it["type_name"]
                    .as_str()
                    .is_none_or(|ty| crate::exec::can::container_accepts_item(&h.raw, ty))
            })
    })
}

fn fit_qty_in_hold(free_m3: f64, rem_qty: f64, unit_vol: f64, is_continuous: bool) -> f64 {
    if free_m3 <= 1e-4 || rem_qty <= 1e-4 || unit_vol <= 0.0 {
        return 0.0;
    }
    let rem_vol = rem_qty * unit_vol;
    if rem_vol <= free_m3 + 1e-6 {
        return rem_qty;
    }
    if !is_continuous {
        let fit = (free_m3 / unit_vol).floor();
        if fit < 1.0 { 0.0 } else { fit.min(rem_qty) }
    } else {
        let fit = ((free_m3 / unit_vol) * 0.999).min(rem_qty);
        if fit * unit_vol >= 0.01 && fit > 1e-4 {
            fit
        } else {
            0.0
        }
    }
}

fn pick_accepting_hold_excluding(
    holds: &[ShipHold],
    skipped: &BTreeSet<usize>,
    type_name: &str,
    rem_qty: f64,
    unit_vol: f64,
    is_continuous: bool,
) -> Option<(usize, f64)> {
    holds
        .iter()
        .enumerate()
        .filter(|(idx, h)| {
            !skipped.contains(idx)
                && (type_name.is_empty()
                    || crate::exec::can::container_accepts_item(&h.raw, type_name))
        })
        .filter_map(|(idx, h)| {
            let chunk = fit_qty_in_hold(h.free_m3, rem_qty, unit_vol, is_continuous);
            (chunk > 0.0).then_some((idx, h.dedicated, h.free_m3, chunk))
        })
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.total_cmp(&b.2)))
        .map(|(idx, _, _, chunk)| (idx, chunk))
}

fn cargo_totals_by_type(cargo: &Value) -> BTreeMap<String, f64> {
    let mut totals: BTreeMap<String, f64> = BTreeMap::new();
    for it in cargo["items"].as_array().into_iter().flatten() {
        let Some(ty) = it["type_name"].as_str().filter(|s| !s.is_empty()) else {
            continue;
        };
        let Some(q) = it["quantity"].as_f64().filter(|q| q.is_finite() && *q > 0.0) else {
            continue;
        };
        *totals.entry(ty.to_owned()).or_default() += q;
    }
    totals
}

fn is_stack_take_refusal(err: &anyhow::Error) -> bool {
    let low = format!("{err:#}").to_ascii_lowercase();
    low.contains("quantity prompt")
        || low.contains("unknown_item")
        || low.contains("item not found")
        || low.contains("bad_quantity")
        || low.contains("not_lootable")
}

enum ContainerStackState {
    Present { item_id: u64, quantity: f64 },
    Empty,
    Unknown,
}

fn find_container_stack(
    fresh_items: &[Value],
    cur_item_id: u64,
    type_name: &str,
    orig_ids: &BTreeSet<u64>,
) -> ContainerStackState {
    let find_id = |it: &Value| {
        it["item_id"]
            .as_u64()
            .or_else(|| it["item_id"].as_str()?.parse().ok())
    };
    if let Some(same) = fresh_items.iter().find(|it| find_id(it) == Some(cur_item_id)) {
        if let Some(q) = same["quantity"].as_f64().filter(|q| q.is_finite() && *q > 0.0) {
            return ContainerStackState::Present { item_id: cur_item_id, quantity: q };
        }
    } else if let Some(renamed) = fresh_items.iter().find(|it| {
        it["type_name"]
            .as_str()
            .is_some_and(|n| n.eq_ignore_ascii_case(type_name))
            && find_id(it).is_some_and(|id| !orig_ids.contains(&id))
    }) && let Some(new_id) = find_id(renamed)
        && let Some(q) = renamed["quantity"].as_f64().filter(|q| q.is_finite() && *q > 0.0)
    {
        return ContainerStackState::Present { item_id: new_id, quantity: q };
    } else if !type_name.is_empty()
        && !fresh_items.iter().any(|it| {
            it["type_name"]
                .as_str()
                .is_some_and(|n| n.eq_ignore_ascii_case(type_name))
        })
    {
        return ContainerStackState::Empty;
    }
    ContainerStackState::Unknown
}

/// Whether a stack is of raw or refined matter, which the game measures in kg, and not of made things.
fn is_bulk(item: &Value) -> bool {
    let name = item["type_name"].as_str().unwrap_or_default();
    item["unit"] == "kg"
        || item["quantity"].as_f64().is_some_and(|quantity| quantity.fract().abs() > 1e-6)
        || crate::exec::can::is_ore_hold_item(name)
        || goods().any(|(good, _)| good == name)
}

fn any_container_item_fits(
    container: &Value,
    holds: &[ShipHold],
    refused_items: &BTreeSet<u64>,
) -> bool {
    let empty_skip = BTreeSet::new();
    for item in container["items"].as_array().into_iter().flatten() {
        let Some(item_id) = item["item_id"]
            .as_u64()
            .or_else(|| item["item_id"].as_str()?.parse().ok())
        else {
            continue;
        };
        if refused_items.contains(&item_id) {
            continue;
        }
        let type_name = item["type_name"].as_str().unwrap_or("");
        let qty = item["quantity"].as_f64().unwrap_or(0.0);
        let vol = item["volume"]
            .as_f64()
            .or_else(|| item["volume_m3"].as_f64())
            .unwrap_or(0.0);
        if qty <= 0.0 || vol <= 0.0 {
            continue;
        }
        let unit_vol = vol / qty;
        let is_continuous = item["unit"].as_str() == Some("kg") || qty.fract().abs() > 1e-6;
        if pick_accepting_hold_excluding(holds, &empty_skip, type_name, qty, unit_vol, is_continuous)
            .is_some()
        {
            return true;
        }
    }
    false
}

pub fn format_accepting_hold_summary(holds: &[ShipHold], item_names: &[&str]) -> String {
    let mut accepting: Vec<&ShipHold> = Vec::new();
    let mut ignored: Vec<&ShipHold> = Vec::new();
    for h in holds {
        let accepts = item_names.is_empty()
            || item_names
                .iter()
                .any(|ty| crate::exec::can::container_accepts_item(&h.raw, ty));
        if accepts {
            accepting.push(h);
        } else {
            ignored.push(h);
        }
    }
    let fmt_list = |list: &[&ShipHold]| -> String {
        list.iter()
            .map(|h| format!("{} {:.2} m3", h.name, h.free_m3))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut parts = Vec::new();
    if let Some(best) = accepting.iter().max_by(|a, b| a.free_m3.total_cmp(&b.free_m3)) {
        parts.push(format!("largest accepting hold: {} {:.2} m3", best.name, best.free_m3));
    }
    if !accepting.is_empty() {
        parts.push(format!("accepting holds: {}", fmt_list(&accepting)));
    }
    if !ignored.is_empty() {
        parts.push(format!("non-accepting holds: {}", fmt_list(&ignored)));
    }
    parts.join("; ")
}

pub fn container_total_m3(container: &Value) -> Option<f64> {
    let items = container["items"].as_array()?;
    if items.is_empty() {
        return None;
    }
    let mut sum = 0.0;
    let mut saw_vol = false;
    for item in items {
        if let Some(v) = item["volume"].as_f64().or_else(|| item["volume_m3"].as_f64()) {
            sum += v.max(0.0);
            saw_vol = true;
        }
    }
    saw_vol.then_some(sum)
}

/// Takes what fits from `container` across all accepting holds in `cargo` via `take_from_container`
/// (splitting stacks across multiple holds as needed, dedicated holds first for matching types),
/// without jettisoning any cargo or opening the game's quantity prompt. Logs
/// `loot_skipped_oversize` when nothing fits.
pub async fn take_what_fits_from_container(
    client: &mut impl GhostClient,
    target: &str,
    container: &Value,
    need_m3: f64,
    cargo: &Value,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    const MAX_PASSES: usize = 32;
    const PENDING_SETTLE_STEP: Duration = Duration::from_secs(1);
    // Exceeds the ~28 s inventory delivery lag noted in can.rs so genuinely late arrivals finish
    // before concluding a short move or starting a follow-up pass.
    const PENDING_SETTLE_LAG: Duration = Duration::from_secs(32);
    const PENDING_SETTLE_QUIET: Duration = Duration::from_secs(6);
    const PENDING_SETTLE_MAX: Duration = Duration::from_secs(60);
    const PENDING_SETTLE_MAX_POLLS: usize = 64;

    let initial_aboard = cargo_totals_by_type(cargo);
    let mut cur_cargo = cargo.clone();
    let mut cur_container = container.clone();
    let mut holds = ship_holds(&cur_cargo).unwrap_or_default();
    let orig_ids: BTreeSet<u64> = container["items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|it| {
            it["item_id"]
                .as_u64()
                .or_else(|| it["item_id"].as_str()?.parse().ok())
        })
        .collect();
    let item_names: Vec<&str> = container["items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|it| it["type_name"].as_str())
        .collect();
    let mut taken: Vec<Value> = Vec::new();
    let mut ever_server_feedback = false;
    let mut ever_ordered_types: BTreeSet<String> = BTreeSet::new();
    let mut refused_items: BTreeSet<u64> = BTreeSet::new();
    let settle_poll = up_to(PENDING_SETTLE_STEP, ctx.options.poll_interval);

    for _pass in 0..MAX_PASSES {
        let pass_start_aboard = cargo_totals_by_type(&cur_cargo);
        let mut pass_ordered: BTreeMap<String, f64> = BTreeMap::new();
        let mut pass_optimistic: Vec<Value> = Vec::new();
        let mut pass_any_pending = false;
        let mut pass_any_feedback = false;
        let mut last_order_at = tokio::time::Instant::now();

        // Modules, packed parts and other made things first, since a cut brings bulk goods any time.
        let mut pass_items = cur_container["items"].as_array().cloned().unwrap_or_default();
        pass_items.sort_by_key(is_bulk);
        for item in &pass_items {
            let Some(item_id) = item["item_id"]
                .as_u64()
                .or_else(|| item["item_id"].as_str()?.parse().ok())
            else {
                continue;
            };
            if refused_items.contains(&item_id) {
                continue;
            }
            let type_name = item["type_name"].as_str().unwrap_or("");
            let qty = item["quantity"].as_f64().unwrap_or(0.0);
            let vol = item["volume"]
                .as_f64()
                .or_else(|| item["volume_m3"].as_f64())
                .unwrap_or(0.0);
            if qty <= 0.0 || vol <= 0.0 {
                continue;
            }
            let unit_vol = vol / qty;
            let is_continuous = item["unit"].as_str() == Some("kg") || qty.fract().abs() > 1e-6;
            let mut cur_item_id = item_id;
            let mut rem_qty = qty;
            let mut guard = 0usize;
            let mut skipped_holds: BTreeSet<usize> = BTreeSet::new();
            let max_chunks = holds.len().saturating_mul(2).max(2);
            while rem_qty > 1e-4 && guard < max_chunks {
                guard += 1;
                let Some((hi, chunk_qty)) = pick_accepting_hold_excluding(
                    &holds,
                    &skipped_holds,
                    type_name,
                    rem_qty,
                    unit_vol,
                    is_continuous,
                ) else {
                    break;
                };
                let args = json!({
                    "ball_id": ball_id_json_value(target),
                    "item_id": cur_item_id,
                    "quantity": chunk_qty,
                });
                match ctx.order(client, "take_from_container", args, "looting").await? {
                    Ok(reply) => {
                        last_order_at = tokio::time::Instant::now();
                        if reply["pending"] == true {
                            pass_any_pending = true;
                            pass_any_feedback = true;
                        } else if reply.get("taken").is_some() {
                            pass_any_feedback = true;
                        }
                        let used = chunk_qty * unit_vol;
                        holds[hi].free_m3 = (holds[hi].free_m3 - used).max(0.0);
                        rem_qty = (rem_qty - chunk_qty).max(0.0);
                        if !type_name.is_empty() {
                            *pass_ordered.entry(type_name.to_owned()).or_default() += chunk_qty;
                        }
                        pass_optimistic.push(json!({
                            "item_id": cur_item_id,
                            "type_name": type_name,
                            "quantity": chunk_qty,
                        }));
                        let another_chunk_fits = rem_qty > 1e-4
                            && pick_accepting_hold_excluding(
                                &holds,
                                &skipped_holds,
                                type_name,
                                rem_qty,
                                unit_vol,
                                is_continuous,
                            )
                            .is_some();
                        if another_chunk_fits
                            && let Ok(fresh_can) = client
                                .call(
                                    "list_container",
                                    json!({"ball_id": ball_id_json_value(target)}),
                                )
                                .await
                            && let Some(fresh_items) = fresh_can["items"].as_array()
                        {
                            match find_container_stack(
                                fresh_items,
                                cur_item_id,
                                type_name,
                                &orig_ids,
                            ) {
                                ContainerStackState::Present { item_id: next_id, quantity: live_q } => {
                                    cur_item_id = next_id;
                                    if live_q < qty - 1e-4 {
                                        rem_qty = live_q.min(rem_qty);
                                    }
                                }
                                ContainerStackState::Empty => break,
                                ContainerStackState::Unknown => {}
                            }
                        }
                    }
                    Err(err) => {
                        if is_stack_take_refusal(&err) {
                            // Stack-level refusal (e.g. Quantity prompt refused, unknown_item):
                            // skip this stack without burning other holds or zeroing free_m3.
                            refused_items.insert(cur_item_id);
                            break;
                        }
                        // Hold-room refusal (e.g. does_not_fit / cargo_full): skip this hold for
                        // the rest of this stack without corrupting live free_m3.
                        skipped_holds.insert(hi);
                    }
                }
            }
        }

        if pass_optimistic.is_empty() {
            break;
        }
        if !pass_any_feedback {
            taken = pass_optimistic;
            break;
        }

        ever_server_feedback = true;
        ever_ordered_types.extend(pass_ordered.keys().cloned());

        let all_ordered_arrived = |aboard: &BTreeMap<String, f64>| -> bool {
            !pass_ordered.is_empty()
                && pass_ordered.iter().all(|(ty, &ord)| {
                    let base = pass_start_aboard.get(ty).copied().unwrap_or(0.0);
                    let now_q = aboard.get(ty).copied().unwrap_or(0.0);
                    (now_q - base) >= 0.99 * ord - 1e-4
                })
        };
        let arrived_sum = |aboard: &BTreeMap<String, f64>| -> f64 {
            pass_ordered
                .keys()
                .map(|ty| {
                    let base = pass_start_aboard.get(ty).copied().unwrap_or(0.0);
                    let now_q = aboard.get(ty).copied().unwrap_or(0.0);
                    (now_q - base).max(0.0)
                })
                .sum()
        };

        if !pass_any_pending {
            if let Ok(fresh_cargo) = client.call("list_cargo", json!({})).await {
                if let Some(fh) = ship_holds(&fresh_cargo) {
                    holds = fh;
                }
                cur_cargo = fresh_cargo;
            }
        } else {
            let mut last_arrived_total = 0.0_f64;
            let mut last_free_total: f64 = holds.iter().map(|h| h.free_m3.max(0.0)).sum();
            let mut last_change_at = tokio::time::Instant::now();
            let mut quiet_polls = 0usize;
            for poll in 0..PENDING_SETTLE_MAX_POLLS {
                if poll > 0 {
                    ctx.watch(client, &[], settle_poll, "waiting for taken cargo to arrive")
                        .await?;
                }
                if let Ok(fresh_cargo) = client.call("list_cargo", json!({})).await {
                    let aboard = cargo_totals_by_type(&fresh_cargo);
                    let now_arrived = arrived_sum(&aboard);
                    let fresh_holds = ship_holds(&fresh_cargo);
                    let now_free = fresh_holds
                        .as_ref()
                        .map(|fh| fh.iter().map(|h| h.free_m3.max(0.0)).sum::<f64>())
                        .unwrap_or(last_free_total);
                    if let Some(fh) = fresh_holds {
                        holds = fh;
                    }
                    cur_cargo = fresh_cargo;
                    let now = tokio::time::Instant::now();
                    if now_arrived > last_arrived_total + 1e-4
                        || (last_free_total - now_free).abs() > 1e-3
                    {
                        last_arrived_total = now_arrived;
                        last_free_total = now_free;
                        last_change_at = now;
                        quiet_polls = 0;
                    } else {
                        quiet_polls += 1;
                    }
                    if all_ordered_arrived(&aboard) {
                        break;
                    }
                    if settle_poll.is_zero() {
                        if quiet_polls >= 6 {
                            break;
                        }
                    } else if (now.duration_since(last_order_at) >= PENDING_SETTLE_LAG
                        && now.duration_since(last_change_at) >= PENDING_SETTLE_QUIET)
                        || now.duration_since(last_order_at) >= PENDING_SETTLE_MAX
                    {
                        break;
                    }
                }
            }
        }

        let pass_end_aboard = cargo_totals_by_type(&cur_cargo);
        let pass_arrived_total = arrived_sum(&pass_end_aboard);
        if pass_arrived_total <= 1e-4 {
            break;
        }
        match client
            .call("list_container", json!({"ball_id": ball_id_json_value(target)}))
            .await
        {
            Ok(fresh_can) => {
                cur_container = fresh_can;
                if !any_container_item_fits(&cur_container, &holds, &refused_items) {
                    break;
                }
            }
            Err(_) => break,
        }
    }

    if ever_server_feedback {
        let final_aboard = cargo_totals_by_type(&cur_cargo);
        taken = ever_ordered_types
            .into_iter()
            .filter_map(|ty| {
                let before_q = initial_aboard.get(&ty).copied().unwrap_or(0.0);
                let after_q = final_aboard.get(&ty).copied().unwrap_or(0.0);
                let moved = (after_q - before_q).max(0.0);
                (moved > 1e-4).then(|| {
                    json!({
                        "type_name": ty,
                        "quantity": moved,
                    })
                })
            })
            .collect();
    }
    let accepting_holds: Vec<&ShipHold> = holds
        .iter()
        .filter(|h| {
            item_names.is_empty()
                || item_names
                    .iter()
                    .any(|ty| crate::exec::can::container_accepts_item(&h.raw, ty))
        })
        .collect();
    let max_free_m3 = accepting_holds
        .iter()
        .map(|h| h.free_m3.max(0.0))
        .reduce(f64::max)
        .unwrap_or(0.0);
    let total_free_m3: f64 = accepting_holds.iter().map(|h| h.free_m3.max(0.0)).sum();
    let hold_summary = format_accepting_hold_summary(&holds, &item_names);
    if taken.is_empty() {
        ctx.options.log_decision(
            "loot_skipped_oversize",
            json!({
                "ball_id": target,
                "container_m3": need_m3,
                "free_m3": max_free_m3,
                "total_accepting_free_m3": total_free_m3,
                "hold_summary": hold_summary,
            }),
        );
    }
    Ok(json!({
        "ball_id": target,
        "partial": true,
        "taken": taken,
        "free_m3": max_free_m3,
        "total_accepting_free_m3": total_free_m3,
        "hold_summary": hold_summary,
    }))
}

/// Loots `target`, for which `min_room_m3` have to be free. Ends any post-gate-jump cloak first
/// (and retries once if the server refuses due to cloaking). Before calling `loot`, checks
/// whether the container fits in one accepting hold so the game never opens a quantity prompt;
/// when a stack does not fit in a single hold even after `make_loot_room`, takes what fits across
/// all accepting holds via `take_from_container` (or skips and logs `loot_skipped_oversize` if
/// nothing fits).
pub async fn loot_with_room(
    client: &mut impl GhostClient,
    target: &str,
    min_room_m3: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Result<Value>> {
    ensure_uncloaked(client, ctx, "looting").await?;
    make_loot_room(client, min_room_m3, SPARE_ROOM * min_room_m3, false, ctx).await?;

    // Guard against opening the game's quantity prompt when a container does not fit in one hold.
    if let Ok(container) = client
        .call("list_container", json!({"ball_id": ball_id_json_value(target)}))
        .await
        && let Some(need_m3) = container_total_m3(&container)
        && let Ok(mut cargo) = client.call("list_cargo", json!({})).await
        && let Some(mut holds) = ship_holds(&cargo)
        && !container_fits_in_single_accepting_hold(&container, &holds)
    {
        if make_loot_room(client, need_m3, SPARE_ROOM * need_m3, false, ctx).await?
            && let Ok(cargo2) = client.call("list_cargo", json!({})).await
            && let Some(h2) = ship_holds(&cargo2)
        {
            cargo = cargo2;
            holds = h2;
        }
        if !container_fits_in_single_accepting_hold(&container, &holds) {
            return Ok(Ok(take_what_fits_from_container(
                client, target, &container, need_m3, &cargo, ctx,
            )
            .await?));
        }
    }

    let loot = json!({"ball_id": target});
    let loot_started = Instant::now();
    let mut looted = ctx.order(client, "loot", loot.clone(), "looting").await?;
    if let Err(ref err) = looted
        && is_cloak_refusal(
            client,
            Some(&format!("{err:#}")),
            loot_started.elapsed().min(Duration::from_secs(12)),
        )
        .is_some()
        && break_cloak(client, ctx, "loot refused while cloaked").await?
    {
        looted = ctx.order(client, "loot", loot.clone(), "looting").await?;
    }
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
pub async fn see_emptied(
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
                            crate::safety::StaggeredPollCache::is_cargo_fuel_item(it) && usable(it)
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
    let cur = tank_fuel_kg(vitals).unwrap_or(0.0);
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
    poll_interval: Duration,
) {
    let poll = poll_interval.min(Duration::from_secs(1));
    if poll.is_zero() {
        return;
    }
    let mut patience = Patience::new(4, poll);
    while patience.wait(client, &[], SOON.min(poll)).await {
        if let Ok(v) = client.call("get_vitals", json!({})).await
            && (fuel_bays_full(&v) || tank_fuel_kg(&v).is_some_and(|kg| kg > before_kg + 0.5))
        {
            return;
        }
    }
}

/// Calls `refuel_at_dock` repeatedly (since the game fills one Fuel Bay per call) until `to_kg`
/// (or full capacity when `to_kg` is `None`) is reached, or nothing more goes in.
pub async fn refuel_at_dock_until(
    client: &mut impl GhostClient,
    mut vitals: Value,
    to_kg: Option<f64>,
    soft_cap_kg: Option<f64>,
    poll_interval: Duration,
    mut ctx: Option<&mut ExecContext<'_>>,
) -> Result<std::result::Result<(u64, Value, Value), String>> {
    const DOING: &str = "refuelling";
    let mut fuel_kg = tank_fuel_kg(&vitals).unwrap_or(0.0);
    let mut loads = 0u64;
    let mut last = Value::Null;
    for _ in 0..MOST_LOADS {
        if fuel_bays_full(&vitals)
            || to_kg.is_some_and(|goal| fuel_kg >= goal)
            || soft_cap_kg.is_some_and(|cap| fuel_kg >= cap)
        {
            break;
        }
        let before_kg = fuel_kg;
        let mut dock_try = match &mut ctx {
            Some(ctx) => ctx.order(client, "refuel_at_dock", json!({}), DOING).await?,
            None => client.call("refuel_at_dock", json!({})).await,
        };
        if dock_try.as_ref().is_err_and(|why| why.to_string().contains("not_settled")) {
            dock_try = match &mut ctx {
                Some(ctx) => ctx.order(client, "refuel_at_dock", json!({}), DOING).await?,
                None => client.call("refuel_at_dock", json!({})).await,
            };
        }
        match dock_try {
            Ok(reply) => {
                loads += reply["loads"].as_u64().unwrap_or(1).max(1);
                if reply["pending"] == true {
                    wait_for_fuel(client, before_kg, poll_interval).await;
                }
                last = reply;
                vitals = client.call("get_vitals", json!({})).await.unwrap_or_default();
                let after_kg = tank_fuel_kg(&vitals)
                    .or_else(|| last["fuel"].as_f64())
                    .unwrap_or(before_kg);
                fuel_kg = after_kg;
                // Stop when nothing more went into the tank.
                if after_kg <= before_kg + 0.5 {
                    break;
                }
                if let Some(cap) = last["fuel_capacity"].as_f64()
                    && cap > 0.0
                    && fuel_kg >= cap * 0.98
                {
                    break;
                }
            }
            Err(err) => {
                if loads > 0 {
                    break;
                }
                return Ok(Err(format!("{err:#}")));
            }
        }
    }
    Ok(Ok((loads, last, vitals)))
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
    /// Soft cap (kg) on how much to fill the bays up to without failing when no matching cargo
    /// fuel is available. When set and `amount` is `None`, each load requests only the remaining
    /// deficit `(cap - fuel_kg).ceil()` so a single load does not drain a larger delivery stack.
    pub soft_cap_kg: Option<f64>,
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
    let FuelWanted { amount, fuel_type, floor_kg, to_kg, soft_cap_kg } = wanted;
    let vitals = client.call("get_vitals", json!({})).await.unwrap_or_default();
    let mut fuel_kg = tank_fuel_kg(&vitals).unwrap_or(0.0);
    if let Some(floor) = floor_kg.filter(|floor| fuel_kg >= *floor) {
        return Ok(json!({"skipped": true, "fuel_kg": fuel_kg, "floor_kg": floor}));
    }
    if let Some(goal) = to_kg.filter(|goal| fuel_kg >= *goal) {
        return Ok(json!({"skipped": true, "fuel_kg": fuel_kg, "to_kg": goal}));
    }
    if let Some(cap) = soft_cap_kg.filter(|cap| fuel_kg >= *cap) {
        return Ok(json!({"skipped": true, "fuel_kg": fuel_kg, "soft_cap_kg": cap}));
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
        fuel_kg = tank_fuel_kg(&vitals).unwrap_or(fuel_kg);
        if fuel_bays_full(&vitals)
            || to_kg.is_some_and(|goal| fuel_kg >= goal)
            || soft_cap_kg.is_some_and(|cap| fuel_kg >= cap)
        {
            break;
        }
        let load_amount = amount
            .or_else(|| soft_cap_kg.map(|cap| ((cap - fuel_kg).ceil().max(1.0)) as u64));
        let Some((order, stack)) = pick_cargo_fuel_args(client, fuel_type, load_amount, &skipped).await else {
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
            wait_for_fuel(client, fuel_kg, options.poll_interval).await;
        } else if stack_is_spent(&reply) {
            skipped.insert(stack);
        }
        last = reply;
        if amount.is_some() && loads > 0 {
            break;
        }
    }

    let vitals = client.call("get_vitals", json!({})).await.unwrap_or_default();
    fuel_kg = tank_fuel_kg(&vitals).unwrap_or(fuel_kg);
    let mut dock_refusal: Option<String> = None;
    let is_docked = vitals.get("docked_point_id").is_some_and(|v| !v.is_null());
    if is_docked
        && !(amount.is_some() && loads > 0)
        && to_kg.is_none_or(|goal| fuel_kg < goal)
        && soft_cap_kg.is_none_or(|cap| fuel_kg < cap)
        && !fuel_bays_full(&vitals)
    {
        match refuel_at_dock_until(client, vitals, to_kg, soft_cap_kg, options.poll_interval, ctx).await? {
            Ok((dock_loads, reply, fresh_vitals)) => {
                loads += dock_loads;
                last = reply;
                fuel_kg = tank_fuel_kg(&fresh_vitals).unwrap_or(fuel_kg);
            }
            Err(why) => {
                dock_refusal = Some(why);
            }
        }
    }

    let is_refused = loads == 0 && tried > 0;
    if let Some(goal) = to_kg.filter(|goal| loads == 0 && fuel_kg < *goal) {
        if tried > 0 {
            anyhow::bail!(
                "refuel loaded 0 kg across {tried} cargo fuel stack(s) (bays at {fuel_kg:.0} kg < target {goal:.0} kg; bays full or incompatible fuel type)"
            );
        } else if let Some(why) = dock_refusal {
            anyhow::bail!(
                "refuel loaded 0 kg: no matching fuel stack in cargo and dock refuel was refused ({why}) (bays at {fuel_kg:.0} kg < target {goal:.0} kg)"
            );
        } else {
            anyhow::bail!(
                "refuel loaded 0 kg: no matching fuel stack in cargo (bays at {fuel_kg:.0} kg < target {goal:.0} kg)"
            );
        }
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
pub const BESIDE_M: f64 = 70.0;
/// How far from [`BESIDE_M`] a docking at named ports may begin: a flight there does not end to the metre.
const CLEAR_SLACK_M: f64 = 10.0;
/// A way in that has ended, on which no magnet pulls, has failed when the gap has not shrunk for this long.
const STUCK_FOR: Duration = Duration::from_secs(10);
/// How much less a gap has to be to count as shrunk, in metres.
const SHRUNK_M: f64 = 0.5;
/// How often to try a docking before giving it up.
const DOCK_TRIES: usize = 4;
/// Maximum immediate connector pair refusals (PortPairBlocked, Behind port, etc.) probed without
/// re-flying on a single approach when `connect` is true.
const MAX_IMMEDIATE_PAIR_PROBES: usize = 32;
/// Refusals that another try can get around, with another pair of ports or from closer by.
const DOCK_AGAIN: [&str; 6] = [
    "PortPairBlocked", "Behind port", "port_not_ready", "unknown_port", "too_far", "Get within",
];
/// The game tells of a docking at a port, but not of one at an Assembly.
const DOCK_LOOK: Duration = Duration::from_secs(1);

/// Why a docking for a merge failed when the game marks every connector of the ship as blocked: at none of them is
/// there room for the other's shape. Another of the same shape does not fit either. It
/// begins like the refusal of any other docking without a free connector, since scripts go by those words.
pub const NO_CONNECTOR_FITS: &str = "no connector is free on both sides: the ship has no room at any of its own";

/// Nothing when the ship is docked, or why it is not.
pub type Docking = std::result::Result<(), String>;

/// Whether a lane joins two connectors. Only sections that are docked there can be merged.
fn joins_connectors(lane: &Value) -> bool {
    lane["kind"] == "connect"
}

/// Whether the ship has connectors and the game marks all of them as blocked.
fn are_connectors_blocked(ports: &Value) -> bool {
    let lanes = ports["lanes"].as_array().into_iter().flatten().filter(|lane| joins_connectors(lane));
    let mut connectors = lanes.flat_map(|lane| lane["ship_ports"].as_array().into_iter().flatten()).peekable();
    connectors.peek().is_some() && connectors.all(|port| port["mark"] == "blocked")
}

fn place_of_port(port: &Value) -> Vec3 {
    [0, 1, 2].map(|axis| port["position"][axis].as_f64().unwrap_or(0.0))
}

fn middle_of(ports: &[&Value]) -> Vec3 {
    let sum = ports.iter().fold([0.0; 3], |sum, port| add(sum, place_of_port(port)));
    scale(sum, 1.0 / ports.len().max(1) as f64)
}

fn facing_axis(facing: Option<&str>) -> Option<(usize, f64)> {
    match facing {
        Some("x+") => Some((0, 1.0)),
        Some("x-") => Some((0, -1.0)),
        Some("up") => Some((1, 1.0)),
        Some("down") => Some((1, -1.0)),
        Some("y+") => Some((2, 1.0)),
        Some("y-") => Some((2, -1.0)),
        _ => None,
    }
}

fn port_pos(port: &Value) -> Option<Vec3> {
    let arr = port["position"].as_array()?;
    if arr.len() < 3 {
        return None;
    }
    Some([arr[0].as_f64()?, arr[1].as_f64()?, arr[2].as_f64()?])
}

fn all_ship_ports(ports: &Value) -> Vec<&Value> {
    ports["lanes"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|lane| lane["ship_ports"].as_array().into_iter().flatten())
        .collect()
}

/// How far other hull reaches past `port`'s tip along its facing direction, in metres (clamped at 0).
/// Uses positions of all ship ports from `list_dock_ports` (across every lane and mark) and any
/// section positions or boxes present in `sections`. Returns `None` when `port` lacks a position
/// or facing.
pub fn hull_overhang(port: &Value, ship_ports: &[&Value], sections: &[Value]) -> Option<f64> {
    let (axis, sign) = facing_axis(port["facing"].as_str())?;
    let tip = port_pos(port)?;
    let mut max_past = 0.0_f64;
    for other in ship_ports {
        if let Some(pos) = port_pos(other) {
            max_past = max_past.max(sign * (pos[axis] - tip[axis]));
        }
    }
    for section in sections {
        if let Some(pos) = port_pos(section) {
            let ext = section["radius"].as_f64().unwrap_or(0.0).max(0.0);
            max_past = max_past.max(sign * (pos[axis] - tip[axis]) + ext);
        }
        for b in section["boxes"].as_array().into_iter().flatten() {
            if let Some(arr) = b.as_array()
                && arr.len() >= 4
                && let (Some(c), Some(a0), Some(a1), Some(a2)) = (
                    arr[0].as_array(),
                    arr[1].as_array(),
                    arr[2].as_array(),
                    arr[3].as_array(),
                )
                && let (Some(ca), Some(e0), Some(e1), Some(e2)) = (
                    c.get(axis).and_then(Value::as_f64),
                    a0.get(axis).and_then(Value::as_f64),
                    a1.get(axis).and_then(Value::as_f64),
                    a2.get(axis).and_then(Value::as_f64),
                )
            {
                let ext = e0.abs() + e1.abs() + e2.abs();
                max_past = max_past.max(sign * (ca - tip[axis]) + ext);
            }
        }
    }
    Some(if max_past <= 0.0 { 0.0 } else { max_past })
}

/// How far a port lies from the middle of the ship's ports in the direction that it faces, in metres. What is merged
/// at a port that faces away from the ship leaves the other connectors free; between other Sections it walls them in.
fn outwardness(port: &Value, middle: Vec3) -> f64 {
    let Some((axis, sign)) = facing_axis(port["facing"].as_str()) else { return 0.0 };
    sign * (place_of_port(port)[axis] - middle[axis])
}

/// What can still be merged at a joint of each of the ship's Sections, in tonnes. Empty when the game does not say.
/// That is at most 1.6 times the Section's limit, and no more than the Section and every one between it and the root
/// can still take, each up to twice its limit.
///
/// After a merge the last list lacks the Sections that came, which are then tried last, and the load that they added.
async fn section_rooms(client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<HashMap<u64, f64>> {
    // After a change of the hull the game takes long to list them. Then the last list has to do, in which the limits still
    // hold. The preview of the merge tells whether a joint is overloaded.
    let kept = client.kept().filter(|kept| kept.hull != HullSince::Listed).map(|kept| kept.sections.clone());
    let listed = match kept.filter(|sections| !sections.is_empty()) {
        Some(sections) => sections,
        None => ctx.list_sections(client, "waiting for the list of Sections", |_| true).await?.unwrap_or_default(),
    };
    let sections: HashMap<u64, &Value> =
        listed.iter().filter_map(|section| Some((parse_u64_id(&section["section_id"])?, section))).collect();
    let is_root = |id: u64| sections.get(&id).is_some_and(|section| section["root"] == true);
    let mut parents: HashMap<u64, u64> = HashMap::new();
    let mut next: Vec<u64> = sections.keys().copied().filter(|&id| is_root(id)).collect();
    while let Some(id) = next.pop() {
        for joint in sections.get(&id).and_then(|section| section["joints"].as_array()).into_iter().flatten() {
            if let Some(child) = parse_u64_id(&joint["section_id"])
                && !is_root(child)
                && !parents.contains_key(&child)
            {
                parents.insert(child, id);
                next.push(child);
            }
        }
    }
    let spare = |id: u64| {
        let section = sections.get(&id)?;
        Some(2.0 * section["limit_t"].as_f64()? - section["load_t"].as_f64().unwrap_or(0.0))
    };
    let room = |(&id, section): (&u64, &&Value)| {
        let child_cap = 1.6 * section["limit_t"].as_f64()?;
        let path = std::iter::successors(Some(id), |at| parents.get(at).copied());
        Some((id, path.filter_map(spare).fold(child_cap, f64::min)))
    };
    Ok(sections.iter().filter_map(room).collect())
}

fn parse_u64_id(value: &Value) -> Option<u64> {
    value.as_u64().or_else(|| value.as_str().and_then(|s| s.parse().ok()))
}

fn parse_port_pair(value: &Value) -> Option<[u64; 2]> {
    let arr = value.as_array()?;
    if arr.len() != 2 {
        return None;
    }
    Some([parse_u64_id(&arr[0])?, parse_u64_id(&arr[1])?])
}

fn format_port_entry(port: &Value) -> String {
    let key = &port["port"];
    let label = match parse_port_pair(key) {
        Some([sec, conn]) => format!("[{sec}, {conn}]"),
        None => key.to_string(),
    };
    match port["facing"].as_str().filter(|f| !f.is_empty()) {
        Some(facing) => format!("{label} ({facing})"),
        None => label,
    }
}

/// Formats ready ship and target ports per lane from a `list_dock_ports` reply so a refused
/// pinned dock names every ready port available.
pub fn format_ready_ports(ports: &Value, connect: bool) -> String {
    let mut lanes: Vec<&Value> = ports["lanes"].as_array().into_iter().flatten().collect();
    if connect {
        lanes.sort_by_key(|lane| usize::from(!joins_connectors(lane)));
    }
    if lanes.is_empty() {
        return "none".into();
    }
    let parts: Vec<String> = lanes
        .into_iter()
        .map(|lane| {
            let kind = lane["kind"].as_str().unwrap_or("unknown");
            let ready_side = |side: &str| -> String {
                let items: Vec<String> = lane[side]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter(|p| p["mark"] == "ready")
                    .map(format_port_entry)
                    .collect();
                if items.is_empty() {
                    "none".into()
                } else {
                    items.join(", ")
                }
            };
            format!(
                "{kind}: ship=[{}], target=[{}]",
                ready_side("ship_ports"),
                ready_side("target_ports"),
            )
        })
        .collect();
    parts.join("; ")
}

/// Verifies that `(want_ship, want_target)` appears in one eligible lane of `list_dock_ports`
/// with both sides marked `"ready"`. On failure returns the reason and the formatted list of
/// ready ports.
pub fn check_pinned_port_pair(
    ports: &Value,
    connect: bool,
    want_ship: [u64; 2],
    want_target: [u64; 2],
) -> std::result::Result<(), String> {
    let lanes: Vec<&Value> = ports["lanes"].as_array().into_iter().flatten().collect();
    let eligible: Vec<&Value> = lanes
        .iter()
        .copied()
        .filter(|lane| !connect || joins_connectors(lane))
        .collect();
    fn find_port<'a>(lane: &'a Value, side: &str, want: [u64; 2]) -> Option<&'a Value> {
        lane[side]
            .as_array()
            .into_iter()
            .flatten()
            .find(|p| parse_port_pair(&p["port"]) == Some(want))
    }

    let mut unready_match: Option<(&str, &str)> = None;
    for lane in &eligible {
        if let (Some(ship_row), Some(target_row)) = (
            find_port(lane, "ship_ports", want_ship),
            find_port(lane, "target_ports", want_target),
        ) {
            let ship_mark = ship_row["mark"].as_str().unwrap_or("unknown");
            let target_mark = target_row["mark"].as_str().unwrap_or("unknown");
            if ship_mark == "ready" && target_mark == "ready" {
                return Ok(());
            }
            if unready_match.is_none() {
                unready_match = Some((ship_mark, target_mark));
            }
        }
    }

    if let Some((ship_mark, target_mark)) = unready_match {
        let mut bad = Vec::new();
        if ship_mark != "ready" {
            bad.push(format!("ship_port {want_ship:?} is {ship_mark}"));
        }
        if target_mark != "ready" {
            bad.push(format!("target_port {want_target:?} is {target_mark}"));
        }
        return Err(format!(
            "requested port pair ship_port={want_ship:?} target_port={want_target:?} is not ready ({}); ready ports: {}",
            bad.join(", "),
            format_ready_ports(ports, connect),
        ));
    }

    if connect
        && lanes.iter().any(|lane| {
            !joins_connectors(lane)
                && find_port(lane, "ship_ports", want_ship).is_some()
                && find_port(lane, "target_ports", want_target).is_some()
        })
    {
        return Err(format!(
            "requested port pair ship_port={want_ship:?} target_port={want_target:?} is not in a connect lane; ready ports: {}",
            format_ready_ports(ports, connect),
        ));
    }

    let scope = if connect { " in any connect lane" } else { " in one lane" };
    Err(format!(
        "requested port pair ship_port={want_ship:?} target_port={want_target:?} was not found{scope}; ready ports: {}",
        format_ready_ports(ports, connect),
    ))
}

/// The pairs of ports that are ready, those of a quay or a Docking Module first, or only connectors, the
/// ship's most outward ones first.
pub fn ready_pairs(ports: &Value, connect: bool) -> Vec<(Value, Value)> {
    roomiest_pairs(ports, connect, &HashMap::new())
}

/// [`ready_pairs`], for a merge with the joints that can take the most first. `rooms` is by Section, as
/// [`section_rooms`].
fn roomiest_pairs(ports: &Value, connect: bool, rooms: &HashMap<u64, f64>) -> Vec<(Value, Value)> {
    ranked_pairs_inner(ports, connect, rooms, &[], false).0
}

/// Like [`ready_pairs`], ranking connect lanes by `rooms` and outwardness, and non-connect lanes
/// by ascending [`hull_overhang`]. Returns `(pairs, prefer_named)` where `prefer_named` is true
/// when ready ship ports have differing measured overhang so the clearest port should be requested
/// by name rather than letting the game choose.
fn ranked_pairs(
    ports: &Value,
    connect: bool,
    rooms: &HashMap<u64, f64>,
    sections: &[Value],
) -> (Vec<(Value, Value)>, bool) {
    ranked_pairs_inner(ports, connect, rooms, sections, !connect)
}

fn ranked_pairs_inner(
    ports: &Value,
    connect: bool,
    rooms: &HashMap<u64, f64>,
    sections: &[Value],
    rank_overhang: bool,
) -> (Vec<(Value, Value)>, bool) {
    // A port names its Section first. One of an unknown Section comes after even an overloaded one.
    let room = |port: &Value| parse_u64_id(&port[0]).and_then(|id| rooms.get(&id)).copied().unwrap_or(f64::NEG_INFINITY);
    let every_ship_port = if rank_overhang { all_ship_ports(ports) } else { Vec::new() };
    let mut prefer_named = false;
    let ready = |lane: &Value, side: &str, prefer_named: &mut bool| -> Vec<Value> {
        let mut ports: Vec<&Value> = lane[side].as_array().into_iter().flatten().collect();
        if connect && side == "ship_ports" {
            let middle = middle_of(&ports);
            ports.sort_by(|a, b| {
                let roomier = room(&b["port"]).total_cmp(&room(&a["port"]));
                roomier.then_with(|| outwardness(b, middle).total_cmp(&outwardness(a, middle)))
            });
        } else if rank_overhang && side == "ship_ports" {
            let ready_only: Vec<&Value> = ports.into_iter().filter(|port| port["mark"] == "ready").collect();
            let overhangs: Vec<Option<f64>> = ready_only
                .iter()
                .map(|port| hull_overhang(port, &every_ship_port, sections))
                .collect();
            let mut min_oh = f64::INFINITY;
            let mut max_oh = f64::NEG_INFINITY;
            for oh in overhangs.iter().flatten() {
                min_oh = min_oh.min(*oh);
                max_oh = max_oh.max(*oh);
            }
            if min_oh.is_finite() && max_oh - min_oh > 1e-6 {
                *prefer_named = true;
            }
            let mut indexed: Vec<(usize, &Value, Option<f64>)> = ready_only
                .into_iter()
                .zip(overhangs)
                .enumerate()
                .map(|(i, (p, oh))| (i, p, oh))
                .collect();
            indexed.sort_by(|a, b| {
                a.2.unwrap_or(f64::INFINITY)
                    .total_cmp(&b.2.unwrap_or(f64::INFINITY))
                    .then_with(|| a.0.cmp(&b.0))
            });
            return indexed.into_iter().map(|(_, port, _)| port["port"].clone()).collect();
        }
        ports.into_iter().filter(|port| port["mark"] == "ready").map(|port| port["port"].clone()).collect()
    };
    let mut lanes: Vec<&Value> = ports["lanes"].as_array().into_iter().flatten().collect();
    lanes.retain(|lane| !connect || joins_connectors(lane));
    lanes.sort_by_key(|lane| ["quay", "dock"].iter().position(|kind| lane["kind"] == *kind).unwrap_or(2));
    let mut pairs = Vec::new();
    for lane in lanes {
        let ship_ports = ready(lane, "ship_ports", &mut prefer_named);
        let target_ports = ready(lane, "target_ports", &mut prefer_named);
        if ship_ports.is_empty() || target_ports.is_empty() {
            continue;
        }
        if connect || rank_overhang {
            // Interleave across ship and target ports so consecutive tries switch ship ports
            // rather than exhausting every target port on the first ship port.
            let t_len = target_ports.len();
            for t_offset in 0..t_len {
                for (s_idx, ship_port) in ship_ports.iter().enumerate() {
                    let target_port = &target_ports[(s_idx + t_offset) % t_len];
                    pairs.push((ship_port.clone(), target_port.clone()));
                }
            }
        } else {
            for ship_port in ship_ports {
                pairs.extend(target_ports.iter().map(|port| (ship_port.clone(), port.clone())));
            }
        }
    }
    if connect && pairs.iter().any(|(ship_port, _)| room(ship_port).is_finite()) {
        // Across lanes too: each ship connector once, roomiest first, before any of them again.
        let mut seen: Vec<(Value, usize)> = Vec::new();
        let mut ranked: Vec<(usize, (Value, Value))> = pairs
            .into_iter()
            .map(|pair| match seen.iter_mut().find(|(port, _)| *port == pair.0) {
                Some((_, times)) => {
                    *times += 1;
                    (*times, pair)
                }
                None => {
                    seen.push((pair.0.clone(), 0));
                    (0, pair)
                }
            })
            .collect();
        ranked.sort_by(|(a_round, a), (b_round, b)| a_round.cmp(b_round).then_with(|| room(&b.0).total_cmp(&room(&a.0))));
        pairs = ranked.into_iter().map(|(_, pair)| pair).collect();
    }
    (pairs, prefer_named)
}

/// The pair of ports to ask for when `asked` pairs did not work, or `None` for the game to choose.
/// A single ready pair is asked for by name (so the game does not switch choice mid-way), and out
/// of several the game chooses first before the remaining pairs are tried by name.
pub fn ports_to_ask(mut pairs: Vec<(Value, Value)>, asked: usize) -> Option<(Value, Value)> {
    let nth = if pairs.len() == 1 { asked } else { asked.checked_sub(1)? };
    (nth < pairs.len()).then(|| pairs.swap_remove(nth))
}

/// Whether the game chose a port where nothing can be merged.
pub fn is_docking_module(ports: &Value, chosen: &Value) -> bool {
    let holds = |lane: &Value| {
        lane["target_ports"].as_array().into_iter().flatten().any(|port| port["port"] == chosen["target_port"])
    };
    ports["lanes"].as_array().into_iter().flatten().any(|lane| !joins_connectors(lane) && holds(lane))
}

/// Which way the target's port faces. The game names that side in the target's own grid and does not tell how the
/// target is turned, so only `up` and `down` are known, for a target that lies level.
fn way_of_target_port(ports: &Value, want: [u64; 2]) -> Option<Vec3> {
    let lanes = ports["lanes"].as_array().into_iter().flatten();
    let mut rows = lanes.flat_map(|lane| lane["target_ports"].as_array().into_iter().flatten());
    match rows.find(|row| parse_port_pair(&row["port"]) == Some(want))?["facing"].as_str()? {
        "up" => Some([0.0, 1.0, 0.0]),
        "down" => Some([0.0, -1.0, 0.0]),
        _ => None,
    }
}

/// Brings the ship to the clear distance from its target, for a docking at named ports: a large ship that is flown right
/// up to another one presses the hulls together before it has turned its port. From nearer it moves out the way the
/// target's port faces, or straight away from the target when that way is not known or leads towards the target.
async fn stand_clear(
    client: &mut impl GhostClient,
    ball_id: &str,
    want_target: [u64; 2],
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let told = client.call("get_direction", json!({"ball_id": ball_id})).await.unwrap_or_default();
    let Some(distance_m) = told["distance"].as_f64() else { return Ok(()) };
    let (hull_damage, options) = (ctx.baseline_hull_damage, ctx.options);
    if distance_m > BESIDE_M + CLEAR_SLACK_M {
        let flight = json!({"ball_id": ball_id_json_value(ball_id), "distance": BESIDE_M});
        order_flight(client, flight).await.context("fly_to dock failed")?;
        monitor_guided_flight(client, Destination::Object(ball_id), BESIDE_M, hull_damage, options).await?;
    } else if distance_m < BESIDE_M - CLEAR_SLACK_M {
        let ports = client.call("list_dock_ports", json!({"ball_id": ball_id_json_value(ball_id)})).await;
        let state = client.call("get_ship_state", json!({})).await?;
        let here = parse_vec3(&state["position"]).context("no own position to move clear from")?;
        let towards = parse_vec3(&told["direction"]).context("no direction to the dock target")?;
        let way = way_of_target_port(&ports.unwrap_or_default(), want_target)
            .filter(|way| dot(*way, towards) <= 0.0)
            .unwrap_or_else(|| scale(towards, -1.0));
        let clear = add(here, scale(way, BESIDE_M));
        let [x, y, z] = clear;
        // Straight, because a flight round obstacles can stall against a hull that is this close.
        let flight = json!({"ball_id": 0, "x": x, "y": y, "z": z, "distance": 5.0, "go_around": false});
        order_flight(client, flight).await.context("moving clear of the dock target failed")?;
        monitor_guided_flight(client, Destination::Point(clear), 5.0, hull_damage, options).await?;
    }
    Ok(())
}

/// Flies up to an object, docks with it, only at a connector with `connect`, and returns once the ship is
/// clamped on or cannot dock.
pub async fn dock_at(
    client: &mut impl GhostClient,
    ball_id: &str,
    connect: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<Docking> {
    dock_at_ports(client, ball_id, connect, None, ctx).await
}

/// Like [`dock_at`], optionally pinning one named `(ship_port, target_port)` pair
/// (`[section_id, connector_id]` from `list_dock_ports`). When `pinned` is `Some`, docks only
/// with that pair, from [`BESIDE_M`] away, and refuses with the list of ready ports if it is not ready or rejected.
pub async fn dock_at_ports(
    client: &mut impl GhostClient,
    ball_id: &str,
    connect: bool,
    pinned: Option<([u64; 2], [u64; 2])>,
    ctx: &mut ExecContext<'_>,
) -> Result<Docking> {
    let again = |refusal: &str| DOCK_AGAIN.iter().any(|reason| refusal.contains(reason));
    let distance_retry = |refusal: &str| refusal.contains("too_far") || refusal.contains("Get within");
    let ball = ball_id_json_value(ball_id);
    let (hull_damage, options) = (ctx.baseline_hull_damage, ctx.options);
    let mut asked = 0;
    let mut tried_pairs: Vec<(Value, Value)> = Vec::new();
    let mut pair_refusals: Vec<String> = Vec::new();
    let mut docking = Err(String::new());
    let rooms = if connect && pinned.is_none() { section_rooms(client, ctx).await? } else { HashMap::new() };
    let kept_sections = if !connect && pinned.is_none() {
        client.kept().map(|kept| kept.sections.clone()).unwrap_or_default()
    } else {
        Vec::new()
    };
    for _ in 0..DOCK_TRIES {
        wait_for_flight_unsuppressed(client, options).await;
        if let Some((_, want_target)) = pinned {
            stand_clear(client, ball_id, want_target, ctx).await?;
        } else {
            // `dock` flies straight at the port.
            let flight = json!({"ball_id": ball, "distance": 1});
            order_flight(client, flight).await.context("fly_to dock failed")?;
            let to = Destination::Object(ball_id);
            monitor_guided_flight(client, to, 1.0, hull_damage, options).await?;
        }

        let ports = match client.call("list_dock_ports", json!({"ball_id": ball})).await {
            Err(err) if again(&err.to_string()) => {
                docking = Err(err.to_string());
                continue;
            }
            Err(err) if pinned.is_some() => {
                return Ok(Err(format!("could not list dock ports: {err}")));
            }
            ports => ports.unwrap_or_default(),
        };
        if let Some((want_ship, want_target)) = pinned {
            if let Err(why) = check_pinned_port_pair(&ports, connect, want_ship, want_target) {
                ctx.options.log_decision(
                    "dock_pair_refused",
                    json!({
                        "ball_id": ball_id,
                        "ship_port": want_ship,
                        "target_port": want_target,
                        "reason": why,
                        "lanes": ports["lanes"],
                    }),
                );
                return Ok(Err(why));
            }
            let pair_order = json!({
                "ball_id": ball,
                "ship_port": want_ship,
                "target_port": want_target,
            });
            match client.call("dock", pair_order.clone()).await {
                Ok(chosen) => {
                    let ended = if connect && is_docking_module(&ports, &chosen) {
                        Ok(Err(format!(
                            "the game chose a Docking Module for pinned pair ship_port={want_ship:?} target_port={want_target:?}; ready ports: {}",
                            format_ready_ports(&ports, connect),
                        )))
                    } else {
                        docking_ended(client, pair_order, ctx).await
                    };
                    if let Ok(Ok(())) = ended {
                        return ended;
                    }
                    let _ = client.call("cancel_docking", json!({})).await;
                    let why = ended?.unwrap_err();
                    ctx.options.log_decision(
                        "dock_pair_refused",
                        json!({
                            "ball_id": ball_id,
                            "ship_port": want_ship,
                            "target_port": want_target,
                            "reason": why,
                            "lanes": ports["lanes"],
                        }),
                    );
                    docking = Err(format!(
                        "{why}; ready ports: {}",
                        format_ready_ports(&ports, connect),
                    ));
                    continue;
                }
                Err(err) => {
                    let why = err.to_string();
                    ctx.options.log_decision(
                        "dock_pair_refused",
                        json!({
                            "ball_id": ball_id,
                            "ship_port": want_ship,
                            "target_port": want_target,
                            "reason": why,
                            "lanes": ports["lanes"],
                        }),
                    );
                    if distance_retry(&why) {
                        docking = Err(why);
                        continue;
                    }
                    return Ok(Err(format!(
                        "pinned port pair ship_port={want_ship:?} target_port={want_target:?} refused: {why}; ready ports: {}",
                        format_ready_ports(&ports, connect),
                    )));
                }
            }
        }
        let (pairs, prefer_named) = ranked_pairs(&ports, connect, &rooms, &kept_sections);
        let mut order = json!({"ball_id": ball});
        if connect && ports["lanes"].is_array() {
            let remaining_pairs: Vec<(Value, Value)> = pairs
                .into_iter()
                .filter(|pair| !tried_pairs.contains(pair))
                .collect();
            let mut remaining = remaining_pairs.into_iter().peekable();
            if remaining.peek().is_none() {
                if pair_refusals.is_empty() {
                    let is_blocked = are_connectors_blocked(&ports);
                    let why = if is_blocked { NO_CONNECTOR_FITS } else { "no connector is free on both sides" };
                    return Ok(Err(why.into()));
                }
                return Ok(Err(pair_refusals.join("; ")));
            }
            // Immediate pair refusals (PortPairBlocked, Behind port, port_not_ready, unknown_port)
            // return from the `dock` RPC before the ship moves, so advance to the next untried
            // connector pair right away without re-flying or consuming a `DOCK_TRIES` slot.
            let mut immediate_probes = 0usize;
            let mut need_closer = false;
            for (ship_port, target_port) in remaining.by_ref() {
                let pair_order = json!({
                    "ball_id": ball,
                    "ship_port": ship_port,
                    "target_port": target_port,
                });
                asked += 1;
                match client.call("dock", pair_order.clone()).await {
                    Ok(chosen) => {
                        let ended = if is_docking_module(&ports, &chosen) {
                            Ok(Err("the game chose a Docking Module, where nothing can be merged".into()))
                        } else {
                            docking_ended(client, pair_order, ctx).await
                        };
                        if let Ok(Ok(())) = ended {
                            return ended;
                        }
                        let _ = client.call("cancel_docking", json!({})).await;
                        let why = ended?.unwrap_err();
                        ctx.options.log_decision(
                            "dock_pair_refused",
                            json!({
                                "ball_id": ball_id,
                                "ship_port": ship_port,
                                "target_port": target_port,
                                "reason": why,
                            }),
                        );
                        tried_pairs.push((ship_port, target_port));
                        pair_refusals.push(why);
                        docking = Err(pair_refusals.join("; "));
                        break;
                    }
                    Err(err) => {
                        let why = err.to_string();
                        ctx.options.log_decision(
                            "dock_pair_refused",
                            json!({
                                "ball_id": ball_id,
                                "ship_port": ship_port,
                                "target_port": target_port,
                                "reason": why,
                            }),
                        );
                        if distance_retry(&why) {
                            docking = Err(why);
                            need_closer = true;
                            break;
                        }
                        tried_pairs.push((ship_port, target_port));
                        pair_refusals.push(why.clone());
                        docking = Err(pair_refusals.join("; "));
                        if !again(&why) {
                            return Ok(docking);
                        }
                        immediate_probes += 1;
                        if immediate_probes >= MAX_IMMEDIATE_PAIR_PROBES {
                            break;
                        }
                    }
                }
            }
            if !need_closer && remaining.peek().is_none() {
                break;
            }
            continue;
        }
        let chosen_pair = if prefer_named {
            pairs.get(asked).cloned()
        } else {
            ports_to_ask(pairs, asked)
        };
        if let Some((ship_port, target_port)) = chosen_pair {
            order["ship_port"] = ship_port;
            order["target_port"] = target_port;
        }
        let ended = match client.call("dock", order.clone()).await {
            Ok(chosen) if connect && is_docking_module(&ports, &chosen) => {
                asked += 1;
                Ok(Err("the game chose a Docking Module, where nothing can be merged".into()))
            }
            Ok(_) => {
                asked += 1;
                docking_ended(client, order, ctx).await
            }
            Err(err) if distance_retry(&err.to_string()) => Ok(Err(err.to_string())),
            Err(err) if again(&err.to_string()) => {
                asked += 1;
                Ok(Err(err.to_string()))
            }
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

enum WayInOutcome {
    Docked,
    MagnetLost,
    Failed(String),
}

/// Waits until the docking that `order` began has ended. The flight up to the port can still be on when the ship
/// begins to dock, and as it ends it cancels the docking. The ports are not at fault then, so the same order goes out
/// once more. When the magnet catches and loses the ship, stops the ship and retries the same order from there
/// without flying away for a new run-in.
async fn docking_ended(client: &mut impl GhostClient, order: Value, ctx: &mut ExecContext<'_>) -> Result<Docking> {
    let mut cancel_retried = false;
    let mut lost_retried = false;
    loop {
        match way_in_ended(client, ctx).await? {
            WayInOutcome::Docked => return Ok(Ok(())),
            WayInOutcome::Failed(why) if !cancel_retried && why.ends_with(": cancelled") => {
                cancel_retried = true;
                let _ = client.call("cancel_docking", json!({})).await;
                if let Err(err) = client.call("dock", order.clone()).await {
                    return Ok(Err(err.to_string()));
                }
            }
            WayInOutcome::MagnetLost if !lost_retried => {
                lost_retried = true;
                let _ = client.call("cancel_docking", json!({})).await;
                crate::exec::route::come_to_rest(client, ctx).await?;
                if let Err(err) = client.call("dock", order.clone()).await {
                    return Ok(Err(err.to_string()));
                }
            }
            WayInOutcome::MagnetLost => {
                return Ok(Err("the way in to the port ended: captured".into()));
            }
            WayInOutcome::Failed(why) => return Ok(Err(why)),
        }
    }
}

async fn way_in_ended(client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<WayInOutcome> {
    let poll = ctx.options.poll_interval;
    let mut patience = Patience::new(60, poll);
    // The least gap since the way in ended with no magnet pulling, and when it was seen.
    let mut least: Option<(f64, Instant)> = None;
    while patience.wait(client, &["dock_changed"], DOCK_LOOK.min(poll)).await {
        ctx.look(client, "docking").await?;
        let status = client.call("get_dock_status", json!({})).await?;
        if status["docked"] == true {
            return Ok(WayInOutcome::Docked);
        }
        // The magnet can go on pulling at a ship that hangs in front of a port and never comes closer.
        let approach = &status["approach"];
        let state = approach["state"].as_str().unwrap_or_default();
        // It can also let go of a ship it had, which then drifts off while the way in still counts as captured.
        let is_wider = status["gap"].as_f64().zip(approach["gap"].as_f64()).is_some_and(|(now_m, then_m)| now_m > then_m);
        let has_let_go = state == "captured" && status["magnet"].is_null() && is_wider;
        let is_shut = !matches!(state, "captured" | "docked") && status["magnet"] != "captured";
        if approach["ended"] == true && has_let_go {
            return Ok(WayInOutcome::MagnetLost);
        }
        if approach["ended"] == true && is_shut {
            return Ok(WayInOutcome::Failed(format!("the way in to the port ended: {state}")));
        }
        // Hulls that touch hold the ship off its port, and the gap then stays as it is.
        if approach["ended"] == true && status["magnet"].is_null() {
            let gap_m = status["gap"].as_f64().unwrap_or(f64::INFINITY);
            match least {
                Some((least_m, since)) if gap_m > least_m - SHRUNK_M => {
                    if since.elapsed() >= STUCK_FOR {
                        return Ok(WayInOutcome::Failed(format!("the way in to the port ended short of it with no magnet pulling: {state}")));
                    }
                }
                _ => least = Some((gap_m, Instant::now())),
            }
        } else {
            least = None;
        }
    }
    Ok(WayInOutcome::Failed("the ship was still on its way in after two minutes".into()))
}

/// Undocks and returns once the ship is off the port.
pub async fn undock(client: &mut impl GhostClient, options: &RunOptions) -> Result<Value> {
    let result = client.call("undock", json!({})).await?;
    let mut patience = Patience::new(15, options.poll_interval);
    let look = SOON.min(options.poll_interval);
    while patience.wait(client, &["dock_changed"], look).await && docked(client).await {}
    Ok(result)
}

pub async fn docked(client: &mut impl GhostClient) -> bool {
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

/// Options for [`execute_dock`].
#[derive(Debug, Clone, Copy, Default)]
pub struct DockOptions {
    pub take: bool,
    pub stay: bool,
    pub connect: bool,
    pub ship_port: Option<[u64; 2]>,
    pub target_port: Option<[u64; 2]>,
}

/// Executes a flight `to` a `dock`: flies there, docks, takes what is in the port's hold with `take`, and
/// undocks again unless `stay` is set.
pub async fn execute_dock(
    client: &mut impl GhostClient,
    target: &Target,
    opts: DockOptions,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let pinned = match (opts.ship_port, opts.target_port) {
        (Some(sp), Some(tp)) => Some((sp, tp)),
        (None, None) => None,
        _ => bail!(
            "flight to dock requires both ship_port and target_port ([section_id, connector_id]), or neither"
        ),
    };
    let resolved = resolve_target_settling(client, target, ctx).await?;
    let id = &resolved.ball_id;
    // A `dock` call of a script or a pilot that failed leaves the ship in docking mode, in which it cannot fly.
    let status = client.call("get_dock_status", json!({})).await?;
    if status["docking_mode"] == true && status["docked"] != true {
        client.call("cancel_docking", json!({})).await?;
    }
    if resolved.distance_m > BESIDE_M {
        fly_object_guarded(client, id, BESIDE_M, ctx.baseline_hull_damage, ctx.options)
            .await
            .context("approaching dock target")?;
    }
    if let Err(why) = dock_at_ports(client, id, opts.connect, pinned, ctx).await? {
        bail!("could not dock with {}: {why}", resolved.type_name);
    }
    let taken = if opts.take { take_dock_hold(client).await } else { Ok(Value::Null) };
    // The guard cannot move a docked ship, so it goes free also when nothing could be taken.
    if !opts.stay {
        undock(client, ctx.options).await?;
    }
    let mut out = json!({
        "target_ball_id": id,
        "taken": taken.context("taking from the dock's hold failed")?,
        "stay": opts.stay,
        "undocked": !opts.stay,
    });
    if let Some((sp, tp)) = pinned {
        out["ship_port"] = json!(sp);
        out["target_port"] = json!(tp);
    }
    Ok(out)
}

/// Beyond this distance (m) from an empty Assembly the ship first flies closer: the game boards
/// within 2,500 m (6,550 m before patch 0.8.1.0).
const BOARD_SHIP_APPROACH_LIMIT_M: f64 = 2_400.0;

/// Returns `(ball_id, ship_name)` if the pilot is already aboard the target Assembly/ship.
async fn already_aboard_target(
    client: &mut impl GhostClient,
    target: &Target,
) -> Option<(String, String)> {
    let state = client.call("get_ship_state", json!({})).await.ok()?;
    let cur_ball = object_ball_id(&state).unwrap_or_default();
    let cur_name = state["ship_name"]
        .as_str()
        .or_else(|| state["name"].as_str())
        .unwrap_or("")
        .trim();
    let cur_item_id = state["ship_item_id"]
        .as_u64()
        .or_else(|| state["ship_item_id"].as_str().and_then(|s| s.parse::<u64>().ok()));
    let matches = match target {
        Target::ByAssembly(a) => match (a.ship_item_id, cur_item_id) {
            (Some(want), Some(cur)) => cur == want,
            (_, _) => !cur_name.is_empty() && cur_name.eq_ignore_ascii_case(a.assembly.trim()),
        },
        Target::ByShipItemId(s) => cur_item_id == Some(s.ship_item_id),
        Target::ByBallId(id) => !cur_ball.is_empty() && cur_ball == id.trim(),
        Target::ByType(_) | Target::ByCategory(_) => false,
    };
    matches.then(|| (cur_ball, cur_name.to_owned()))
}

/// Result of checking whether the ship being left has a Hatch linked to a command module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HatchCheck {
    /// A Hatch is linked to a command module on the current ship.
    Linked,
    /// The current ship is missing a Hatch or its Hatch is not linked to a command module.
    Missing(String),
    /// The module or link data does not say whether a Hatch is linked to a command module.
    Unknown(String),
}

/// How the error begins with which a ship that nobody could board again is not left. Another try ends the same way.
pub const REFUSED_TO_LEAVE: &str = "refused to leave current ship:";
/// What the game says of a ship that nobody can board, as no Hatch is linked to its command module.
pub const CANT_BOARD_NO_HATCH: &str = "CantBoardNoHatch";

const HATCH_CURE: &str = "install_exterior Hatch, link_modules Hatch to the Command Pod";

fn module_label(m: &Value) -> &str {
    m["type_name"]
        .as_str()
        .or_else(|| m["name"].as_str())
        .or_else(|| m["group_name"].as_str())
        .unwrap_or("")
}

fn is_hatch_module(m: &Value) -> bool {
    module_label(m).to_ascii_lowercase().contains("hatch")
}

fn is_command_module(m: &Value) -> bool {
    let label = module_label(m).to_ascii_lowercase();
    label.contains("command pod") || label.contains("command module")
}

/// Checks whether the ship being left has a Hatch linked to a command module using
/// `list_modules` and `list_module_links`.
pub async fn check_leaving_hull_hatch(client: &mut impl GhostClient) -> HatchCheck {
    let Ok(mods_val) = client.call("list_modules", json!({})).await else {
        return HatchCheck::Unknown(
            "list_modules did not answer; cannot tell whether the ship being left has a linked Hatch".into(),
        );
    };
    let Some(mods) = mods_val["modules"].as_array() else {
        return HatchCheck::Unknown(
            "list_modules did not return a modules list; cannot tell whether the ship being left has a linked Hatch".into(),
        );
    };
    if mods.is_empty() {
        return HatchCheck::Unknown(
            "list_modules returned no modules; cannot tell whether the ship being left has a linked Hatch".into(),
        );
    }

    let hatch_mods: Vec<&Value> = mods.iter().filter(|m| is_hatch_module(m)).collect();
    if hatch_mods.is_empty() {
        return HatchCheck::Missing(format!(
            "{REFUSED_TO_LEAVE} no Hatch is fitted, so nobody can board it again ({HATCH_CURE}; or set allow_no_hatch: true to give it up)"
        ));
    }
    let hatches: Vec<u64> = hatch_mods
        .iter()
        .filter_map(|m| m["module_id"].as_u64())
        .collect();
    if hatches.is_empty() {
        return HatchCheck::Unknown(
            "Hatch in list_modules has no module_id; cannot tell whether it is linked to a Command Pod".into(),
        );
    }

    let command_modules: HashSet<u64> = mods
        .iter()
        .filter(|m| is_command_module(m))
        .filter_map(|m| m["module_id"].as_u64())
        .collect();
    if command_modules.is_empty() {
        return HatchCheck::Unknown(
            "no Command Pod or command module found in list_modules; cannot tell whether the Hatch is linked".into(),
        );
    }

    let mut saw_unknown = false;
    for hatch_id in hatches {
        let Ok(links_val) = client
            .call("list_module_links", json!({"source_id": hatch_id}))
            .await
        else {
            saw_unknown = true;
            continue;
        };
        let has_entries = links_val["modules"].is_array()
            || links_val["links"].is_array()
            || links_val.is_array();
        if !has_entries {
            saw_unknown = true;
            continue;
        }
        let linked = crate::exec::leap::linked_target_ids(&links_val, hatch_id);
        if linked.iter().any(|id| command_modules.contains(id)) {
            return HatchCheck::Linked;
        }
    }

    if saw_unknown {
        HatchCheck::Unknown(
            "list_module_links did not report link state; cannot tell whether the Hatch is linked to a Command Pod".into(),
        )
    } else {
        HatchCheck::Missing(format!(
            "{REFUSED_TO_LEAVE} Hatch is not linked to a Command Pod, so nobody can board it again ({HATCH_CURE}; or set allow_no_hatch: true to give it up)"
        ))
    }
}

/// Executes `Step::BoardShip`: checks that the ship being left has a Hatch linked to a command
/// module (unless `allow_no_hatch` is true), resolves the target Assembly by name / `ship_item_id`
/// / type, approaches within boarding range if needed, checks in-flight safety, and calls
/// `board_ship`. Succeeds immediately as a no-op when the pilot is already aboard the requested ship.
pub async fn execute_board_ship(
    client: &mut impl GhostClient,
    target: &Target,
    allow_no_hatch: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    if let Some((ball_id, name)) = already_aboard_target(client, target).await {
        return Ok(json!({
            "target_ball_id": ball_id,
            "target_name": name,
            "already_aboard": true,
            "skipped": true,
        }));
    }

    let hatch_note = if allow_no_hatch {
        None
    } else {
        match check_leaving_hull_hatch(client).await {
            HatchCheck::Linked => None,
            HatchCheck::Unknown(note) => Some(note),
            HatchCheck::Missing(why) => bail!("{why}"),
        }
    };

    let resolved = resolve_target_settling(client, target, ctx).await?;
    let bid_val = ball_id_json_value(&resolved.ball_id);
    if resolved.distance_m > BOARD_SHIP_APPROACH_LIMIT_M {
        let id = &resolved.ball_id;
        fly_object_guarded(client, id, 1_500.0, ctx.baseline_hull_damage, ctx.options)
            .await
            .context("approaching assembly to board")?;
    }

    ctx.look(client, "going aboard").await?;
    let res = match client.call("board_ship", json!({"ball_id": bid_val})).await {
        Ok(val) => val,
        Err(err) => {
            let text = format!("{err:#}");
            if text.contains(CANT_BOARD_NO_HATCH) {
                bail!(
                    "target {} ({}) refused board_ship with {CANT_BOARD_NO_HATCH}: no Hatch is linked to its command module ({HATCH_CURE}): {text}",
                    resolved.name,
                    resolved.ball_id,
                );
            }
            return Err(err).context("board_ship failed");
        }
    };
    if let Some(mut kept) = client.kept() {
        kept.note_other_ship();
    }

    let mut out = json!({
        "target_ball_id": resolved.ball_id,
        "target_name": resolved.name,
        "result": res,
    });
    if let Some(note) = hatch_note {
        out["hatch_note"] = json!(note);
    }
    Ok(out)
}

/// Executes `Step::SetAssemblyPower`: resolves the Assembly's live `ball_id`, checks
/// `get_assembly_panel`, and toggles main power via `set_assembly_power` (build 3871971+).
pub async fn execute_set_assembly_power(
    client: &mut impl GhostClient,
    target: &Target,
    on: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let resolved = resolve_target_settling(client, target, ctx).await?;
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
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let resolved = resolve_target_settling(client, target, ctx).await?;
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
    use gmind_client::MockClient;

    #[tokio::test]
    async fn a_merge_tries_the_joints_that_can_take_the_most_first() {
        let port = |section: u64| json!({"port": [section, 0], "mark": "ready"});
        let lane = |sections: &[u64]| {
            let ship_ports: Vec<Value> = sections.iter().map(|&section| port(section)).collect();
            json!({"kind": "connect", "ship_ports": ship_ports, "target_ports": [port(8), port(9)]})
        };
        let section = |id: u64, limit_t: u64, load_t: u64, joined: &[u64]| {
            let joints: Vec<Value> = joined.iter().map(|&other| json!({"section_id": other})).collect();
            json!({"section_id": id, "root": id == 4, "limit_t": limit_t, "load_t": load_t, "joints": joints})
        };
        let answering = |sections: Vec<Value>| {
            let mut client = MockClient::new();
            client.set_default("list_sections", json!({"sections": sections}));
            client
        };
        let answers = answering(vec![
            section(1, 1_211, 0, &[4]),
            section(2, 8_848, 0, &[4]),
            section(3, 5_663, 0, &[4]),
            section(4, 20_000, 0, &[1, 2, 3]),
        ]);
        for (mut client, first) in [(answers, [2, 3, 1]), (MockClient::new(), [1, 2, 3])] {
            let rooms = section_rooms(&mut client, &mut ExecContext::new(0.0, &RunOptions::default())).await.unwrap();
            // In one lane, and spread over two.
            for lanes in [vec![lane(&[1, 2, 3])], vec![lane(&[1, 2]), lane(&[3])]] {
                let is_one_lane = lanes.len() == 1;
                let pairs = roomiest_pairs(&json!({"lanes": lanes}), true, &rooms);
                let ship: Vec<u64> = pairs.iter().map(|(ship_port, _)| ship_port[0].as_u64().unwrap()).collect();
                if is_one_lane {
                    assert_eq!(ship[..3], first);
                    // The target's joints keep their order.
                    assert_eq!((&pairs[0].1[0], &pairs[3].1[0]), (&json!(8), &json!(9)));
                } else if !rooms.is_empty() {
                    assert_eq!(ship[..3], first);
                }
                assert_eq!(pairs.len(), 6);
            }
        }

        // Section 2 has the higher limit, but Section 1 before it is nearly full. A Section of which the game says
        // nothing comes last, also after an overloaded one.
        let mut client = answering(vec![
            section(4, 8_000, 10_200, &[1, 3]),
            section(1, 5_776, 9_579, &[4, 2]),
            section(2, 4_620, 0, &[1]),
            section(3, 3_624, 0, &[4]),
            section(5, 1_000, 3_000, &[]),
        ]);
        let rooms = section_rooms(&mut client, &mut ExecContext::new(0.0, &RunOptions::default())).await.unwrap();
        assert_eq!((rooms[&2], rooms[&5]), (1_973.0, -1_000.0));
        let pairs = roomiest_pairs(&json!({"lanes": [lane(&[6, 5, 2, 3])]}), true, &rooms);
        let ship: Vec<u64> = pairs.iter().map(|(ship_port, _)| ship_port[0].as_u64().unwrap()).collect();
        assert_eq!(ship[..4], [3, 2, 5, 6]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_merge_has_the_sections_listed_where_none_are_kept() {
        let mut game = crate::exec::leap_game::LeapGame::new([0.0; 3], [1.0e6, 0.0, 0.0], 0.0);
        let listed = json!({"sections": [{"section_id": 4, "root": true, "limit_t": 1_000, "load_t": 0, "joints": []}]});
        game.mock.set_default("list_sections", listed);
        game.share(async |mut link| {
            // A raw order leaves none, and its own list may take a while.
            link.kept().unwrap().note_raw_order("set_root_section", &json!({"section_id": 4}));
            let rooms = section_rooms(&mut link, &mut ExecContext::new(0.0, &RunOptions::default())).await.unwrap();
            assert_eq!(rooms.keys().collect::<Vec<_>>(), [&4]);
        })
        .await;
    }

    #[test]
    fn check_pinned_port_pair_validates_readiness_lane_and_lists_ready_ports() {
        let ports = json!({
            "lanes": [
                {
                    "kind": "connect",
                    "ship_ports": [
                        {"port": [1001, 2], "mark": "ready", "facing": "x+"},
                        {"port": [1001, 3], "mark": "blocked", "facing": "x-"}
                    ],
                    "target_ports": [
                        {"port": [2001, 0], "mark": "ready", "facing": "up"},
                        {"port": [2001, 1], "mark": "offline", "facing": "down"}
                    ]
                },
                {
                    "kind": "dock",
                    "ship_ports": [
                        {"port": [1001, 0], "mark": "ready", "facing": "down"}
                    ],
                    "target_ports": [
                        {"port": [2001, 9], "mark": "ready", "facing": "up"}
                    ]
                }
            ]
        });

        assert!(check_pinned_port_pair(&ports, true, [1001, 2], [2001, 0]).is_ok());

        let blocked = check_pinned_port_pair(&ports, true, [1001, 3], [2001, 0]).unwrap_err();
        assert!(
            blocked.contains("ship_port [1001, 3] is blocked")
                && blocked.contains("[1001, 2] (x+)")
                && blocked.contains("[2001, 0] (up)"),
            "{blocked}"
        );

        let offline = check_pinned_port_pair(&ports, true, [1001, 2], [2001, 1]).unwrap_err();
        assert!(
            offline.contains("target_port [2001, 1] is offline")
                && offline.contains("[2001, 0] (up)"),
            "{offline}"
        );

        // Ready in the dock lane, but connect=true requires the connect lane.
        let wrong_lane = check_pinned_port_pair(&ports, true, [1001, 0], [2001, 9]).unwrap_err();
        assert!(
            wrong_lane.contains("not in a connect lane")
                && wrong_lane.contains("[1001, 2] (x+)")
                && wrong_lane.contains("[2001, 0] (up)"),
            "{wrong_lane}"
        );
        // Without connect=true, the dock lane pair is allowed.
        assert!(check_pinned_port_pair(&ports, false, [1001, 0], [2001, 9]).is_ok());

        // Sentinel/missing pair lists all ready ports cleanly.
        let missing = check_pinned_port_pair(&ports, true, [0, 0], [0, 0]).unwrap_err();
        assert!(
            missing.contains("was not found in any connect lane")
                && missing.contains("connect: ship=[[1001, 2] (x+)], target=[[2001, 0] (up)]"),
            "{missing}"
        );

        assert_eq!(format_ready_ports(&json!({"lanes": []}), true), "none");
    }

    #[tokio::test]
    async fn execute_dock_rejects_half_specified_port_pair_without_rpc() {
        let mut client = MockClient::new();
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        for (ship_port, target_port) in [(Some([1001, 2]), None), (None, Some([2001, 0]))] {
            let err = execute_dock(
                &mut client,
                &Target::ByBallId("2001".into()),
                DockOptions {
                    connect: true,
                    stay: true,
                    ship_port,
                    target_port,
                    ..DockOptions::default()
                },
                &mut ctx,
            )
            .await
            .unwrap_err()
            .to_string();
            assert!(err.contains("both ship_port and target_port"), "{err}");
        }
        assert!(client.history().is_empty(), "must fail before issuing any RPC");
    }
}

