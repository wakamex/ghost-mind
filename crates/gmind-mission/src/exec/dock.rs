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
use crate::mission::format_amounts;
use crate::resolve::{ball_id_json_value, object_ball_id, resolve_target_settling};
use crate::runner::RunOptions;
use crate::step::{ModuleTarget, Target};
use anyhow::{Context, Result, bail};
use ghost_world::shapes::parse_id_string;
use gmind_client::GhostClient;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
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
pub(crate) const THROWS: usize = 5;
pub(crate) const THROWS_PER: Duration = Duration::from_secs(300);
/// Maximum number of stacks accepted by a single `jettison` RPC call (`item_ids` schema limit).
const MAX_JETTISON_ITEMS: usize = 200;

/// The goods that a ship may throw out to make room for salvage, the first to go first, and how much of each stays
/// aboard. They are bulky and easy to get again.
const JUNK: [(&str, f64); 10] = [
    ("Emergency Container", 0.0),
    ("Iron sulfide", 0.0),
    ("Silica", 1_000.0),
    ("Serpentine", 0.0),
    ("Olivine", 60_000.0),
    ("Pyroxene", 10_000.0),
    ("Feldspar", 1_000.0),
    ("Carbon", 10_000.0),
    ("Organics", 20_000.0),
    ("Water", 15_000.0),
];
/// What goes after all of these, and only as much of it as the next loot needs room: metal, and Debris, of which ten
/// pieces refine into a tonne of metal and more. Whatever is not named in either list stays, such as rare loot, lenses,
/// salves, fuel and modules.
const METAL: [(&str, f64); 4] =
    [("Nickel-iron", 80_000.0), ("Copper", 80_000.0), ("Debris", 0.0), ("Cargo Debris", 0.0)];

/// All goods that a ship may throw out, in the order in which they go.
fn goods() -> impl Iterator<Item = (&'static str, f64)> {
    JUNK.into_iter().chain(METAL)
}

/// How much of these goods a ship keeps at least when it throws some out, by their names. It keeps no less than it does
/// anyway.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(try_from = "BTreeMap<String, f64>")]
pub struct Keep(BTreeMap<String, f64>);

impl TryFrom<BTreeMap<String, f64>> for Keep {
    type Error = anyhow::Error;

    /// Refuses a name that would keep nothing, such as one with a slip in it.
    fn try_from(amounts: BTreeMap<String, f64>) -> Result<Self> {
        for (name, amount) in &amounts {
            if !goods().any(|(good, _)| good == name) {
                let goods = goods().map(|(good, _)| good).collect::<Vec<_>>().join(", ");
                bail!("`keep` names {name:?}, which no ship throws out. It takes these goods: {goods}");
            }
            if amount.is_nan() || *amount < 0.0 {
                bail!("`keep` says {amount} of {name:?}: give an amount, such as 5000");
            }
        }
        Ok(Self(amounts))
    }
}

impl fmt::Display for Keep {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&format_amounts(&self.0))
    }
}

impl Keep {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether `type_name` is explicitly protected in this keep table.
    pub fn contains(&self, type_name: &str) -> bool {
        self.0.contains_key(type_name)
    }

    /// Iterates `(good_name, min_amount)` entries in this keep table.
    pub fn iter(&self) -> impl Iterator<Item = (&str, f64)> {
        self.0.iter().map(|(name, &amount)| (name.as_str(), amount))
    }

    /// Keeps what `other` keeps as well.
    pub(crate) fn add(&mut self, other: &Self) {
        for (name, amount) in &other.0 {
            let kept = self.0.entry(name.clone()).or_default();
            *kept = kept.max(*amount);
        }
    }

    /// The place of a good among those that may go, the lowest first, and how much of it stays. `None` when none may go.
    fn rule(&self, type_name: &str) -> Option<(usize, f64)> {
        let (place, (_, stays)) = goods().enumerate().find(|(_, (good, _))| *good == type_name)?;
        let kept = self.0.get(type_name).copied().unwrap_or_default();
        Some((place, kept.max(stays)))
    }
}

/// Bulk goods from the jettisonable list that a round or overlay wants left behind (jettisoned even
/// when the hold still has free space, and with floor 0 when making room unless explicitly protected
/// by an owner's `[keep]` entry).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(try_from = "Vec<String>")]
pub struct DropGoods(BTreeSet<String>);

impl TryFrom<Vec<String>> for DropGoods {
    type Error = anyhow::Error;

    /// Refuses unknown goods or non-bulk items so typos and precious cargo can never be dropped.
    fn try_from(names: Vec<String>) -> Result<Self> {
        let mut set = BTreeSet::new();
        for raw in names {
            let name = raw.trim();
            if name.is_empty() {
                bail!("`drop` contains an empty good name");
            }
            if !goods().any(|(good, _)| good == name) {
                let allowed = goods().map(|(good, _)| good).collect::<Vec<_>>().join(", ");
                bail!("`drop` names {name:?}, which no ship throws out. It takes these goods: {allowed}");
            }
            set.insert(name.to_owned());
        }
        Ok(Self(set))
    }
}

impl fmt::Display for DropGoods {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let list: Vec<&str> = self.0.iter().map(String::as_str).collect();
        f.write_str(&list.join(","))
    }
}

impl DropGoods {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn contains(&self, type_name: &str) -> bool {
        self.0.contains(type_name)
    }

    pub fn iter(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(String::as_str)
    }

    pub fn add(&mut self, other: &Self) {
        self.0.extend(other.0.iter().cloned());
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }
}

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
pub(crate) fn free_room_m3(cargo: &Value) -> Option<f64> {
    cargo["containers"]
        .as_array()?
        .iter()
        .filter(|hold| hold["dedicated"] != true)
        .filter_map(|hold| hold["free"].as_f64())
        .reduce(f64::max)
}

/// How many m3 of room in the hold a full-hold refusal says the order needed, if it names that.
pub(crate) fn room_needed_m3(reason: &str) -> Option<f64> {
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
pub(crate) fn drop_stacks(cargo: &Value, drop: &DropGoods, keep: &Keep) -> (Vec<Value>, Vec<String>) {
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
pub(crate) fn parse_stop_spamming_wait(err_text: &str) -> Option<Duration> {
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
pub(crate) struct ShipHold {
    pub(crate) name: String,
    pub(crate) dedicated: bool,
    pub(crate) free_m3: f64,
    pub(crate) raw: Value,
}

pub(crate) fn ship_holds(cargo: &Value) -> Option<Vec<ShipHold>> {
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
pub(crate) fn container_fits_in_single_accepting_hold(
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

fn pick_accepting_hold(
    holds: &[ShipHold],
    type_name: &str,
    rem_qty: f64,
    unit_vol: f64,
    is_continuous: bool,
) -> Option<(usize, f64)> {
    holds
        .iter()
        .enumerate()
        .filter(|(_, h)| {
            type_name.is_empty() || crate::exec::can::container_accepts_item(&h.raw, type_name)
        })
        .filter_map(|(idx, h)| {
            let chunk = fit_qty_in_hold(h.free_m3, rem_qty, unit_vol, is_continuous);
            (chunk > 0.0).then_some((idx, h.dedicated, h.free_m3, chunk))
        })
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.total_cmp(&b.2)))
        .map(|(idx, _, _, chunk)| (idx, chunk))
}

pub(crate) fn format_accepting_hold_summary(holds: &[ShipHold], item_names: &[&str]) -> String {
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

pub(crate) fn container_total_m3(container: &Value) -> Option<f64> {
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
pub(crate) async fn take_what_fits_from_container(
    client: &mut impl GhostClient,
    target: &str,
    container: &Value,
    need_m3: f64,
    cargo: &Value,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let mut holds = ship_holds(cargo).unwrap_or_default();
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
    let settle_poll = up_to(Duration::from_millis(500), ctx.options.poll_interval);
    for item in container["items"].as_array().into_iter().flatten() {
        let Some(item_id) = item["item_id"]
            .as_u64()
            .or_else(|| item["item_id"].as_str()?.parse().ok())
        else {
            continue;
        };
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
        let max_chunks = holds.len().saturating_mul(2).max(2);
        while rem_qty > 1e-4 && guard < max_chunks {
            guard += 1;
            let Some((hi, chunk_qty)) =
                pick_accepting_hold(&holds, type_name, rem_qty, unit_vol, is_continuous)
            else {
                break;
            };
            let args = json!({
                "ball_id": ball_id_json_value(target),
                "item_id": cur_item_id,
                "quantity": chunk_qty,
            });
            match ctx.order(client, "take_from_container", args, "looting").await? {
                Ok(reply) => {
                    let used = chunk_qty * unit_vol;
                    let total_free_before: f64 = holds.iter().map(|h| h.free_m3.max(0.0)).sum();
                    holds[hi].free_m3 = (holds[hi].free_m3 - used).max(0.0);
                    rem_qty = (rem_qty - chunk_qty).max(0.0);
                    taken.push(json!({
                        "item_id": cur_item_id,
                        "type_name": type_name,
                        "quantity": chunk_qty,
                    }));
                    let another_chunk_fits = rem_qty > 1e-4
                        && pick_accepting_hold(&holds, type_name, rem_qty, unit_vol, is_continuous)
                            .is_some();
                    if another_chunk_fits {
                        // When splitting a single stack across multiple holds, wait briefly for a
                        // pending server move to commit into the first hold and refresh the
                        // container stack ID in case the remainder received a new item_id.
                        if reply["pending"] == true {
                            for _ in 0..8 {
                                ctx.watch(
                                    client,
                                    &[],
                                    settle_poll,
                                    "waiting for partial take to settle before filling next hold",
                                )
                                .await?;
                                if let Ok(fresh_cargo) = client.call("list_cargo", json!({})).await
                                    && let Some(fresh_holds) = ship_holds(&fresh_cargo)
                                {
                                    let now_free: f64 =
                                        fresh_holds.iter().map(|h| h.free_m3.max(0.0)).sum();
                                    if now_free <= total_free_before - (used * 0.5).max(0.05) {
                                        holds = fresh_holds;
                                        break;
                                    }
                                }
                            }
                        }
                        if let Ok(fresh_can) = client
                            .call("list_container", json!({"ball_id": ball_id_json_value(target)}))
                            .await
                            && let Some(fresh_items) = fresh_can["items"].as_array()
                        {
                            let find_id = |it: &Value| {
                                it["item_id"]
                                    .as_u64()
                                    .or_else(|| it["item_id"].as_str()?.parse().ok())
                            };
                            if let Some(same) = fresh_items.iter().find(|it| find_id(it) == Some(cur_item_id)) {
                                if let Some(live_q) = same["quantity"].as_f64().filter(|q| *q > 0.0 && *q < qty - 1e-4) {
                                    rem_qty = live_q.min(rem_qty);
                                }
                            } else if let Some(renamed) = fresh_items.iter().find(|it| {
                                it["type_name"].as_str() == Some(type_name)
                                    && find_id(it).is_some_and(|id| !orig_ids.contains(&id))
                            }) && let Some(new_id) = find_id(renamed)
                            {
                                cur_item_id = new_id;
                                if let Some(live_q) = renamed["quantity"].as_f64().filter(|q| *q > 0.0) {
                                    rem_qty = live_q.min(rem_qty);
                                }
                            } else if !type_name.is_empty()
                                && !fresh_items.iter().any(|it| it["type_name"].as_str() == Some(type_name))
                            {
                                break;
                            }
                        }
                    }
                }
                Err(_) => {
                    // Hold rejected the chunk (e.g. stale free space or does_not_fit); mark it
                    // exhausted for this pass and try the next accepting hold.
                    holds[hi].free_m3 = 0.0;
                }
            }
        }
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
        .call("list_container", json!({"ball_id": target}))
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
    options: &crate::runner::RunOptions,
) {
    let poll = options.poll_interval.min(std::time::Duration::from_secs(1));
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
            wait_for_fuel(client, fuel_kg, options).await;
        } else if stack_is_spent(&reply) {
            skipped.insert(stack);
        }
        last = reply;
        if amount.is_some() && loads > 0 {
            break;
        }
    }

    let mut vitals = client.call("get_vitals", json!({})).await.unwrap_or_default();
    fuel_kg = tank_fuel_kg(&vitals).unwrap_or(fuel_kg);
    let mut dock_refusal: Option<String> = None;
    let is_docked = vitals.get("docked_point_id").is_some_and(|v| !v.is_null());
    if loads == 0 && is_docked && to_kg.is_none_or(|goal| fuel_kg < goal) && !fuel_bays_full(&vitals) {
        let dock_try = match &mut ctx {
            Some(ctx) => ctx.order(client, "refuel_at_dock", json!({}), DOING).await?,
            None => client.call("refuel_at_dock", json!({})).await,
        };
        match dock_try {
            Ok(reply) => {
                loads += reply["loads"].as_u64().unwrap_or(1).max(1);
                if reply["pending"] == true {
                    wait_for_fuel(client, fuel_kg, options).await;
                }
                last = reply;
                vitals = client.call("get_vitals", json!({})).await.unwrap_or(vitals);
                fuel_kg = tank_fuel_kg(&vitals).unwrap_or(fuel_kg);
            }
            Err(err) => {
                dock_refusal = Some(format!("{err:#}"));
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

/// Whether a lane joins two connectors. Only sections that are docked there can be merged.
fn joins_connectors(lane: &Value) -> bool {
    lane["kind"] == "connect"
}

/// The pairs of ports that are ready, those of a quay or a Docking Module first, or only connectors.
fn ready_pairs(ports: &Value, connect: bool) -> Vec<(Value, Value)> {
    let ready = |lane: &Value, side: &str| -> Vec<Value> {
        let ports = lane[side].as_array().into_iter().flatten();
        ports.filter(|port| port["mark"] == "ready").map(|port| port["port"].clone()).collect()
    };
    let mut lanes: Vec<&Value> = ports["lanes"].as_array().into_iter().flatten().collect();
    lanes.retain(|lane| !connect || joins_connectors(lane));
    lanes.sort_by_key(|lane| ["quay", "dock"].iter().position(|kind| lane["kind"] == *kind).unwrap_or(2));
    let mut pairs = Vec::new();
    for lane in lanes {
        for ship_port in ready(lane, "ship_ports") {
            let target_ports = ready(lane, "target_ports");
            pairs.extend(target_ports.into_iter().map(|port| (ship_port.clone(), port)));
        }
    }
    pairs
}

/// The pair of ports to ask for when `asked` pairs did not work, or `None` for the game to choose.
///
/// The game may change its own choice while the ship flies in, and has then left it hanging in front
/// of the port. So a pair that is the only one ready is asked for by name, which the game keeps to. Out
/// of several, the game knows best which ones face each other, and the others are tried after its own.
fn ports_to_ask(mut pairs: Vec<(Value, Value)>, asked: usize) -> Option<(Value, Value)> {
    let nth = if pairs.len() == 1 { asked } else { asked.checked_sub(1)? };
    (nth < pairs.len()).then(|| pairs.swap_remove(nth))
}

/// Whether the game chose a port where nothing can be merged.
fn is_docking_module(ports: &Value, chosen: &Value) -> bool {
    let holds = |lane: &Value| {
        lane["target_ports"].as_array().into_iter().flatten().any(|port| port["port"] == chosen["target_port"])
    };
    ports["lanes"].as_array().into_iter().flatten().any(|lane| !joins_connectors(lane) && holds(lane))
}

/// Flies up to an object, docks with it, only at a connector with `connect`, and returns once the ship is
/// clamped on or cannot dock.
pub(crate) async fn dock_at(
    client: &mut impl GhostClient,
    ball_id: &str,
    connect: bool,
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
        let pairs = ready_pairs(&ports, connect);
        if connect && pairs.is_empty() && ports["lanes"].is_array() {
            return Ok(Err("no connector is free on both sides".into()));
        }
        let mut order = json!({"ball_id": ball});
        if let Some((ship_port, target_port)) = ports_to_ask(pairs, asked) {
            order["ship_port"] = ship_port;
            order["target_port"] = target_port;
        }
        asked += 1;
        let ended = match client.call("dock", order).await {
            Ok(chosen) if connect && is_docking_module(&ports, &chosen) => {
                Ok(Err("the game chose a Docking Module, where nothing can be merged".into()))
            }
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
    connect: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let resolved = resolve_target_settling(client, target, ctx).await?;
    let id = &resolved.ball_id;
    if resolved.distance_m > BESIDE_M {
        fly_object_guarded(client, id, BESIDE_M, ctx.baseline_hull_damage, ctx.options)
            .await
            .context("approaching dock target")?;
    }
    if let Err(why) = dock_at(client, id, connect, ctx).await? {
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

/// Executes `Step::BoardShip`: resolves the target Assembly by name / `ship_item_id` / type,
/// approaches within boarding range if needed, checks in-flight safety, and calls `board_ship`.
/// Succeeds immediately as a no-op when the pilot is already aboard the requested ship.
pub async fn execute_board_ship(
    client: &mut impl GhostClient,
    target: &Target,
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

    let resolved = resolve_target_settling(client, target, ctx).await?;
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
    async fn a_hull_beyond_boarding_range_is_approached_first() {
        for (distance, near) in [(2_300.0, true), (4_000.0, false)] {
            let mut client = MockClient::new();
            seed_clean(&mut client);
            let hull = json!({"ball_id": "77", "name": "Barge 1", "type_name": "Assembly", "distance": distance});
            client.set_default("list_nearby", json!({"objects": [hull]}));
            client.set_default("list_overview", json!({"objects": [hull]}));
            client.set_default("list_ships", json!({"ships": []}));
            client.set_default("board_ship", json!({"settled": true}));
            let opts = fast_opts();
            let mut ctx = ExecContext::new(0.0, &opts);
            let target = Target::ByBallId("77".into());
            let aboard = execute_board_ship(&mut client, &target, &mut ctx);
            // The mock's hull never comes closer, so an approach does not end by itself.
            let _ = tokio::time::timeout(std::time::Duration::from_millis(500), aboard).await;
            let ordered = client.history().iter().any(|call| call.command == "board_ship");
            assert_eq!(ordered, near, "{distance} m: {:?}", client.history());
        }
    }

    #[tokio::test]
    async fn board_ship_succeeds_as_noop_when_already_aboard_target_assembly() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        client.set_default(
            "get_ship_state",
            json!({
                "ball_id": "42",
                "ship_name": "Hauler 5",
                "ship_item_id": 5005,
                "position": [0.0, 0.0, 0.0],
                "speed": 0.0,
            }),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default("list_overview", json!({"objects": []}));

        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let by_name = Target::ByAssembly(crate::step::AssemblyTarget {
            assembly: "Hauler 5".into(),
            ship_item_id: None,
            max_distance: None,
        });
        let out = execute_board_ship(&mut client, &by_name, &mut ctx).await.unwrap();
        assert_eq!(out["already_aboard"], true);
        assert_eq!(out["skipped"], true);
        assert_eq!(out["target_name"], "Hauler 5");
        assert!(!client.history().iter().any(|c| c.command == "board_ship"));

        // Mismatched ship_item_id with the same name must not falsely match.
        let wrong_id = Target::ByAssembly(crate::step::AssemblyTarget {
            assembly: "Hauler 5".into(),
            ship_item_id: Some(9999),
            max_distance: None,
        });
        assert!(execute_board_ship(&mut client, &wrong_id, &mut ctx).await.is_err());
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
        let goods = [(1, "Serpentine"), (2, "Emergency Container"), (3, "Iron sulfide"), (4, "Debris")];
        let junk = goods.map(|(id, name)| json!({"item_id": id, "type_name": name, "quantity": 1.0, "volume": 20.0}));
        client.set_default("list_cargo", json!({"containers": [hold], "items": junk}));
        client.set_default("jettison", json!({"issued": true}));
        client.set_default("loot", json!({"taken": 1}));
        let opts = fast_opts();
        loot_with_room(&mut client, "wreck", 20.0, &mut ExecContext::new(0.0, &opts)).await.unwrap().unwrap();
        let thrown = client.history().iter().find(|call| call.command == "jettison").unwrap();
        assert_eq!(thrown.arguments["item_ids"], json!([2, 3, 1]));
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
            let out = execute_dock(&mut game, &target, true, stay, false, &mut ctx).await.unwrap();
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
                execute_dock(&mut game, &Target::ByBallId("dock-1".into()), false, true, false, &mut ctx).await.unwrap();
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
            execute_dock(&mut game, &Target::ByBallId("dock-1".into()), false, true, false, &mut ctx).await.unwrap();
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
            let docking = dock_at(&mut game, "assembly-1", false, &mut ctx).await.unwrap();
            let pairs: Vec<_> = game.asked.iter().map(|(_, pair)| *pair).collect();
            assert_eq!((pairs, docking.is_ok()), (asked, game.is_docked()));
            // A try that hangs is over as soon as the game says so.
            let tries = game.asked.windows(2).map(|t| t[1].0 - t[0].0);
            assert!(tries.clone().all(|s| s < 26.0), "{:?} s", tries.collect::<Vec<_>>());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_docking_for_a_merge_takes_only_connectors() {
        let port = |section: u64, n: u64, mark: &str| json!({"port": [section, n], "mark": mark});
        let ports = json!({"lanes": [
            {"kind": "connect", "ship_ports": [port(1, 2, "ready"), port(1, 3, "blocked")],
             "target_ports": [port(8, 1, "ready"), port(8, 2, "ready")]},
            {"kind": "dock", "ship_ports": [port(2, 0, "ready")], "target_ports": [port(9, 0, "ready")]},
        ]});
        let ask = |connect: bool, asked: usize| {
            ports_to_ask(ready_pairs(&ports, connect), asked).map(|(_, target)| target)
        };
        assert_eq!((0..4).map(|n| ask(true, n)).collect::<Vec<_>>(), [None, Some(json!([8, 1])), Some(json!([8, 2])), None]);
        assert_eq!(ask(false, 1), Some(json!([9, 0])));
        assert!(is_docking_module(&ports, &json!({"target_port": [9, 0]})));
        assert!(!is_docking_module(&ports, &json!({"target_port": [8, 2]})) && !is_docking_module(&ports, &json!({})));

        let opts = RunOptions::default();
        for (lane, asked) in [("connect", 1), ("dock", 0)] {
            let dock = Dock { id: "assembly-1", place: PLACE, lane, ready: [1, 1], closes: |_| true, hold: vec![] };
            let mut game = ship_at_a_dock(100.0, dock);
            let mut ctx = ExecContext::new(0.0, &opts);
            let docking = dock_at(&mut game, "assembly-1", true, &mut ctx).await.unwrap();
            assert_eq!((docking.is_ok(), game.is_docked(), game.asked.len()), (asked == 1, asked == 1, asked), "{lane}");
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
            let docking = dock_at(&mut game, "dock-1", false, &mut ctx).await.unwrap();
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
        let err = dock_at(&mut game, "dock-1", false, &mut ctx).await.unwrap_err();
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
                    {"item_id": "junk-1", "container_id": 1, "type_name": "Serpentine", "quantity": 5e2, "volume": 60.0},
                    {"item_id": "junk-0", "container_id": 1, "type_name": "Iron sulfide", "quantity": 3e2, "volume": 54.0},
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
        for (m3, last) in [(5.0, 2), (400.0, 4)] {
            assert!(make_loot_room(&mut client, m3, m3, false, &mut ctx).await.unwrap());
            let thrown = client.history().iter().rfind(|c| c.command == "jettison").unwrap();
            let goes = ["organics-15", "organics-1", "water-20", "iron-30"];
            assert_eq!(thrown.arguments["item_ids"], json!(goes[..last]), "{m3} m3");
        }
    }

    /// The names of what a ship with these goods throws out when it needs all the room that it can get, each good in two
    /// stacks of `kg`, a small one and a larger one.
    async fn thrown_out(goods: &[&str], kg: f64, overlay: Value, step: Value) -> Vec<String> {
        let mut client = MockClient::new();
        let stack = |id: usize, share: f64| {
            json!({"item_id": id, "container_id": 1, "type_name": goods[id / 2], "quantity": share * kg, "volume": share})
        };
        let items: Vec<_> = (0..2 * goods.len()).map(|id| stack(id, [0.25, 0.75][id % 2])).collect();
        let holds = json!([{"container_id": 1, "capacity": 500.0, "free": 0.0, "dedicated": false}]);
        client.set_default("list_cargo", json!({"containers": holds, "items": items}));
        client.set_default("jettison", json!({"ok": true}));
        let mut opts = fast_opts();
        std::sync::Arc::make_mut(&mut opts.overlay).keep = serde_json::from_value(overlay).unwrap();
        let mut ctx = ExecContext::new(0.0, &opts);
        ctx.keep.add(&serde_json::from_value(step).unwrap());
        make_loot_room(&mut client, 400.0, 400.0, false, &mut ctx).await.unwrap();
        let thrown = client.history().iter().rfind(|call| call.command == "jettison");
        let ids = thrown.and_then(|call| call.arguments["item_ids"].as_array()).into_iter().flatten();
        let ids = ids.map(|id| id.as_u64().unwrap() as usize);
        ids.map(|id| format!("{}{}", goods[id / 2], ["/4", ""][id % 2])).collect()
    }

    #[tokio::test]
    async fn metal_and_the_debris_that_gives_it_are_the_last_to_go() {
        let goods = [
            "Debris", "Copper", "Water", "Feldspar", "Olivine", "Silica", "Emergency Container", "Cargo Debris",
            "Nickel-iron", "Organics", "Carbon", "Pyroxene", "Serpentine", "Iron sulfide", "Feral Data", "D-Fuel",
        ];
        let order = [
            "Emergency Container", "Iron sulfide", "Silica", "Serpentine", "Olivine", "Pyroxene", "Feldspar", "Carbon",
            "Organics", "Water", "Nickel-iron", "Copper", "Debris", "Cargo Debris",
        ];
        let thrown = thrown_out(&goods, 1.0e9, json!({}), json!({})).await;
        // The larger stack of each goes first, and the smaller one as well where nothing has to stay.
        let kinds: Vec<_> = thrown.iter().filter(|name| !name.ends_with("/4")).cloned().collect();
        assert_eq!(kinds, order);
        let whole: Vec<_> = thrown.iter().filter_map(|name| name.strip_suffix("/4")).collect();
        assert_eq!(whole, ["Emergency Container", "Iron sulfide", "Serpentine", "Debris", "Cargo Debris"]);
    }

    #[tokio::test]
    async fn metal_makes_no_more_room_than_the_next_loots_need() {
        // One stack of the iron has to stay.
        let iron = ["iron", "iron too", "iron that stays"].map(|id| (id, "Nickel-iron", 6.0));
        // So many m3 are free. A loot needs 20, for which metal makes 30, and other goods as many as the ship would like.
        for (free_m3, to_free_m3, junk_m3, thrown) in [
            (19.0, 60.0, 0.0, &["iron", "iron too"][..]),
            (14.0, 60.0, 0.0, &["iron", "iron too", "debris"]),
            (14.0, 60.0, 5.0, &["junk", "iron", "iron too"]),
            (14.0, 60.0, 11.0, &["junk", "iron"]),
            (14.0, 60.0, 16.0, &["junk"]),
            (14.0, 60.0, 80.0, &["junk"]),
            (14.0, 20.0, 0.0, &["iron"]),
        ] {
            let junk = (junk_m3 > 0.0).then_some(("junk", "Iron sulfide", junk_m3));
            let stack = |(id, name, m3): (&str, &str, f64)| {
                json!({"item_id": id, "container_id": 1, "type_name": name, "quantity": 1.0e5, "volume": m3})
            };
            let items: Vec<_> = iron.into_iter().chain([("debris", "Debris", 6.0)]).chain(junk).map(stack).collect();
            let holds = json!([{"container_id": 1, "capacity": 200.0, "free": free_m3, "dedicated": false}]);
            let mut client = MockClient::new();
            client.set_default("list_cargo", json!({"containers": holds, "items": items}));
            client.set_default("jettison", json!({"ok": true}));
            let opts = fast_opts();
            let mut ctx = ExecContext::new(0.0, &opts);
            assert!(make_loot_room(&mut client, 20.0, to_free_m3, false, &mut ctx).await.unwrap());
            let order = client.history().iter().rfind(|call| call.command == "jettison").unwrap();
            assert_eq!(order.arguments["item_ids"], json!(thrown), "{free_m3} m3 free, {junk_m3} m3 of junk");
        }
    }

    #[tokio::test]
    async fn a_ship_throws_out_nothing_while_one_of_its_holds_has_room() {
        // The capacity of each container and how much of it is used. The last one takes only ore.
        let ore = (900.0, 0.0);
        for (holds, thrown) in [
            ([(349.8, 349.76), (12.3, 12.29), (12.3, 12.25), (349.8, 28.48), ore], None),
            ([(349.8, 28.48), (12.3, 12.29), (12.3, 12.25), (349.8, 349.76), ore], None),
            // From the one with more room, wherever it stands in the list.
            ([(349.8, 349.76), (12.3, 0.0), (12.3, 12.25), (349.8, 345.0), ore], Some(3)),
            ([(349.8, 345.0), (12.3, 0.0), (12.3, 12.25), (349.8, 349.76), ore], Some(0)),
        ] {
            let containers: Vec<_> = holds.iter().enumerate().map(|(id, (capacity, used))| {
                json!({"container_id": id, "capacity": capacity, "used": used, "free": capacity - used,
                    "dedicated": *capacity == ore.0})
            }).collect();
            // Each of them holds a stack that may go, or only the full one of the two large ones does.
            let full = holds.iter().position(|(_, used)| *used == 349.76).unwrap();
            for (all, thrown) in [(true, thrown), (false, thrown.map(|_| full))] {
                let stacks = (0..holds.len()).filter(|id| all || *id == full);
                let iron = |id| {
                    let kind = "Iron sulfide";
                    json!({"item_id": id, "container_id": id, "type_name": kind, "quantity": 1e3, "volume": 9.0})
                };
                let items: Vec<_> = stacks.map(iron).collect();
                let mut client = MockClient::new();
                client.set_default("list_cargo", json!({"containers": containers, "items": items}));
                client.set_default("jettison", json!({"ok": true}));
                let opts = fast_opts();
                let mut ctx = ExecContext::new(0.0, &opts);
                let has_thrown = make_loot_room(&mut client, 20.0, 60.0, false, &mut ctx).await.unwrap();
                let order = client.history().iter().rfind(|call| call.command == "jettison");
                let ids = order.map(|call| call.arguments["item_ids"].clone());
                assert_eq!((has_thrown, ids), (thrown.is_some(), thrown.map(|id| json!([id]))), "{holds:?}, all: {all}");
            }
        }
    }

    #[tokio::test]
    async fn a_ship_keeps_what_its_overlay_and_its_step_name() {
        let goods = ["Iron sulfide", "Olivine", "Nickel-iron", "Debris"];
        for (overlay, step, kg, thrown) in [
            // Of 100 t only the smaller stack of Olivine, and none of 80 t of metal, may go.
            (json!({}), json!({}), 1.0e5, vec!["Iron sulfide", "Iron sulfide/4", "Olivine/4", "Debris", "Debris/4"]),
            (json!({"Iron sulfide": 3e4}), json!({}), 1.0e5, vec!["Iron sulfide/4", "Olivine/4", "Debris", "Debris/4"]),
            (json!({}), json!({"Iron sulfide": 3e4}), 1.0e5, vec!["Iron sulfide/4", "Olivine/4", "Debris", "Debris/4"]),
            // The larger amount of the two holds, and never less than any ship keeps.
            (json!({"Iron sulfide": 3e4}), json!({"Iron sulfide": 9e4}), 1.0e5, vec!["Olivine/4", "Debris", "Debris/4"]),
            (json!({"Iron sulfide": 9e4}), json!({"Iron sulfide": 3e4}), 1.0e5, vec!["Olivine/4", "Debris", "Debris/4"]),
            (json!({"Olivine": 1.0}), json!({"Debris": 1e9}), 1.0e5, vec!["Iron sulfide", "Iron sulfide/4", "Olivine/4"]),
            (json!({"Iron sulfide": 1e9, "Olivine": 1e9}), json!({"Nickel-iron": 1e9, "Debris": 1e9}), 1.0e8, vec![]),
        ] {
            let told = format!("{overlay} and {step}");
            assert_eq!(thrown_out(&goods, kg, overlay, step).await, thrown, "{told}");
        }
    }

    #[test]
    fn only_goods_that_a_ship_throws_out_can_be_kept() {
        for (keep, why) in [
            (json!({"Nickel iron": 9e4}), "names \"Nickel iron\", which no ship throws out. It takes these goods: "),
            (json!({"Feral Data": 1}), "which no ship throws out"),
            (json!({"Debris": -1}), "`keep` says -1 of \"Debris\": give an amount, such as 5000"),
        ] {
            let error = serde_json::from_value::<Keep>(keep).unwrap_err().to_string();
            assert!(error.contains(why), "{error}");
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

        // With 0 fuel stacks in cargo and to_kg set while docked at a Fueling Dock, falls back to
        // refuel_at_dock and succeeds.
        let mut fuel_dock = MockClient::new();
        seed_clean(&mut fuel_dock);
        fuel_dock.push_reply("get_vitals", json!({"hull_hp": 2000.0, "hull_damage": 0.0, "fuel": 180.0, "fuel_capacity": 1500.0, "docked_point_id": 42}));
        fuel_dock.push_reply("get_vitals", json!({"hull_hp": 2000.0, "hull_damage": 0.0, "fuel": 180.0, "fuel_capacity": 1500.0, "docked_point_id": 42}));
        fuel_dock.push_reply("get_vitals", json!({"hull_hp": 2000.0, "hull_damage": 0.0, "fuel": 180.0, "fuel_capacity": 1500.0, "docked_point_id": 42}));
        fuel_dock.set_default("get_vitals", json!({"hull_hp": 2000.0, "hull_damage": 0.0, "fuel": 1500.0, "fuel_capacity": 1500.0, "docked_point_id": 42}));
        fuel_dock.set_default("list_cargo", json!({"items": []}));
        fuel_dock.set_default("refuel_at_dock", json!({"ok": true}));
        let out = execute_refuel(&mut fuel_dock, FuelWanted { to_kg: Some(1400.0), ..FuelWanted::default() }, &opts, None).await.unwrap();
        assert_eq!((out["loads"].as_u64(), out["fuel_kg"].as_f64()), (Some(1), Some(1500.0)));

        // Docked at a non-fueling Supply Dock with 0 cargo fuel and to_kg set -> fails with dock refusal.
        let mut supply_dock = MockClient::new();
        seed_clean(&mut supply_dock);
        supply_dock.set_default("get_vitals", json!({"hull_hp": 2000.0, "hull_damage": 0.0, "fuel": 180.0, "fuel_capacity": 1500.0, "docked_point_id": 99}));
        supply_dock.set_default("list_cargo", json!({"items": []}));
        supply_dock.push_error("refuel_at_dock", GameError::new(-32000, "refused", "not a fueling dock"));
        let err_dock = execute_refuel(&mut supply_dock, FuelWanted { to_kg: Some(1400.0), ..FuelWanted::default() }, &opts, None)
            .await
            .unwrap_err()
            .to_string();
        assert!(err_dock.contains("no matching fuel stack in cargo") && err_dock.contains("not a fueling dock"), "{err_dock}");

        // Undocked with 0 cargo fuel and to_kg set -> fails instead of silently succeeding.
        let mut empty_space = MockClient::new();
        seed_clean(&mut empty_space);
        empty_space.set_default("get_vitals", json!({"hull_hp": 2000.0, "hull_damage": 0.0, "fuel": 180.0, "fuel_capacity": 1500.0}));
        empty_space.set_default("list_cargo", json!({"items": []}));
        let err_space = execute_refuel(&mut empty_space, FuelWanted { to_kg: Some(1400.0), ..FuelWanted::default() }, &opts, None)
            .await
            .unwrap_err()
            .to_string();
        assert!(err_space.contains("no matching fuel stack in cargo"), "{err_space}");
    }

    #[test]
    fn room_needed_and_free_room_read_full_hold_refusals_and_containers() {
        for (reason, expected) in [
            ("DestinationFull: free 2, required 14.3", Some(14.3)),
            ("DestinationFull: free 2.0 m3, required: 14.3 m3", Some(14.3)),
            ("message:NotEnoughCargoSpace: 21.00 cargo units would be required to complete this operation.", Some(21.0)),
            ("Your cargo has 2.0 m3 free; the smallest unit here needs 24.0 m3", Some(24.0)),
            ("DestinationFull", None),
            ("The facility is busy: required 10", None),
        ] {
            assert_eq!(room_needed_m3(reason), expected, "{reason}");
        }
        let cargo = json!({"containers": [
            {"container_id": 1, "free": 2.0, "dedicated": false},
            {"container_id": 2, "free": 500.0, "dedicated": true},
            {"container_id": 3, "free": 18.5},
        ]});
        assert_eq!(free_room_m3(&cargo), Some(18.5));
        assert_eq!(free_room_m3(&json!({"items": []})), None);
    }

    #[tokio::test]
    async fn drop_goods_validates_overrides_builtin_floors_respects_overlay_keep_and_jettisons_proactively() {
        // Validation accepts known bulk goods and rejects typos or precious items.
        let valid = DropGoods::try_from(vec!["Feldspar".into(), "Carbon".into(), "Silica".into()]).unwrap();
        assert_eq!(valid.to_string(), "Carbon,Feldspar,Silica");
        assert!(DropGoods::try_from(vec!["Feral Data".into()]).is_err());
        assert!(DropGoods::try_from(vec!["D-Fuel".into()]).is_err());
        assert!(DropGoods::try_from(vec!["Feldsapr".into()]).is_err());

        // Proactive drop_unwanted jettisons Feldspar, Carbon, Silica even when hold has plenty of free space,
        // ignores hardcoded floors (Silica 1_000, Feldspar 1_000, Carbon 10_000), leaves Feral Data and
        // Nickel-iron untouched, and respects explicit overlay/step keep protection (here: Carbon kept).
        let mut client = MockClient::new();
        client.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "capacity": 500.0, "free": 300.0, "dedicated": false}],
                "items": [
                    {"item_id": 10, "container_id": 1, "type_name": "Feldspar", "quantity": 500.0, "volume": 5.0},
                    {"item_id": 11, "container_id": 1, "type_name": "Silica", "quantity": 400.0, "volume": 4.0},
                    {"item_id": 12, "container_id": 1, "type_name": "Carbon", "quantity": 2_000.0, "volume": 8.0},
                    {"item_id": 13, "container_id": 1, "type_name": "Nickel-iron", "quantity": 10_000.0, "volume": 10.0},
                    {"item_id": 14, "container_id": 1, "type_name": "Feral Data", "quantity": 3.0, "volume": 0.3}
                ]
            }),
        );
        client.set_default("jettison", json!({"issued": true}));

        let overlay = crate::overlay::LocalOverlay {
            keep: Keep::try_from(BTreeMap::from([("Carbon".into(), 1.0e9)])).unwrap(),
            ..Default::default()
        };
        let opts = RunOptions { overlay: std::sync::Arc::new(overlay), ..fast_opts() };
        let mut ctx = ExecContext::new(0.0, &opts);
        ctx.drop.add(&valid);

        let dropped = drop_unwanted(&mut client, false, &mut ctx).await.unwrap();
        assert_eq!(dropped, 2);
        let call = client.history().iter().find(|c| c.command == "jettison").unwrap();
        assert_eq!(call.arguments["item_ids"], json!([10, 11]), "Carbon explicitly kept; Feldspar & Silica dropped");

        // In make_loot_room (full hold), dropped goods go BEFORE normal junk with floor 0.
        let mut room_client = MockClient::new();
        room_client.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "capacity": 500.0, "free": 10.0, "dedicated": false}],
                "items": [
                    {"item_id": 20, "container_id": 1, "type_name": "Iron sulfide", "quantity": 1_000.0, "volume": 40.0},
                    {"item_id": 21, "container_id": 1, "type_name": "Feldspar", "quantity": 500.0, "volume": 50.0},
                    {"item_id": 22, "container_id": 1, "type_name": "Carbon", "quantity": 5_000.0, "volume": 50.0}
                ]
            }),
        );
        room_client.set_default("jettison", json!({"issued": true}));
        let plain_opts = fast_opts();
        let mut room_ctx = ExecContext::new(0.0, &plain_opts);
        room_ctx.drop = DropGoods::try_from(vec!["Feldspar".into(), "Carbon".into()]).unwrap();
        assert!(make_loot_room(&mut room_client, 20.0, 40.0, false, &mut room_ctx).await.unwrap());
        let call = room_client.history().iter().find(|c| c.command == "jettison").unwrap();
        // Feldspar & Carbon (both below built-in floors 1_000 & 10_000) are thrown first without touching Iron sulfide.
        assert_eq!(call.arguments["item_ids"], json!([21, 22]));
    }

    #[tokio::test(start_paused = true)]
    async fn drop_unwanted_dedups_sent_item_ids_across_multi_batch_jettisons() {
        let items: Vec<Value> = (1..=250)
            .map(|id| json!({"item_id": id, "container_id": 1, "type_name": "Feldspar", "quantity": 10.0, "volume": 0.1}))
            .collect();
        let mut client = MockClient::new();
        // Persistent mock that simulates live 1-3 s server lag where list_cargo still lists sent stacks.
        client.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "capacity": 500.0, "free": 300.0, "dedicated": false}],
                "items": items
            }),
        );
        client.set_default("jettison", json!({"issued": true}));
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        ctx.drop = DropGoods::try_from(vec!["Feldspar".into()]).unwrap();

        let dropped = drop_unwanted(&mut client, false, &mut ctx).await.unwrap();
        assert_eq!(dropped, 250);
        let calls: Vec<_> = client.history().iter().filter(|c| c.command == "jettison").collect();
        assert_eq!(calls.len(), 2, "expected 2 batches (200 + 50), got {}", calls.len());
        let batch1: std::collections::HashSet<u64> = calls[0].arguments["item_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        let batch2: std::collections::HashSet<u64> = calls[1].arguments["item_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(batch1.len(), 200);
        assert_eq!(batch2.len(), 50);
        assert!(batch1.is_disjoint(&batch2), "batch 2 must not re-send already-jettisoned item_ids");
    }

    #[tokio::test(start_paused = true)]
    async fn loot_breaks_cloak_and_loot_nearby_never_drops_refused_loot_silently() {
        use crate::runner::tests::seed_safe_space;
        use crate::step::parse_mission_str;

        // 1. Reactive cloak break on loot_with_room retries loot and succeeds.
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.push_reply("get_ship_state", json!({"in_space": true, "speed": 0.0, "mode_name": "stop"}));
        client.set_default("get_ship_state", json!({"in_space": true, "speed": 4.0, "mode_name": "manual"}));
        client.set_default("get_flight_input", json!({"suppressed": false}));
        client.set_default("set_throttle", json!({"issued": true}));
        client.set_default("stop", json!({"issued": true}));
        client.push_error(
            "loot",
            GameError::new(
                -32000,
                "refused",
                "Interference from the cloaking you are doing is preventing your systems from functioning at this time.",
            ),
        );
        client.set_default("loot", json!({"taken": [{"type_name": "Feral Data", "quantity": 1}]}));
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let res = loot_with_room(&mut client, "cache-1", 0.0, &mut ctx).await.unwrap();
        assert!(res.is_ok(), "expected loot retry after breaking cloak to succeed: {res:?}");
        assert!(
            client
                .history()
                .iter()
                .any(|c| c.command == "set_throttle" && c.arguments["fraction"].as_f64().unwrap_or(0.0) > 0.0),
            "expected throttle pulse to end cloak before retrying loot"
        );

        // 2. Stale cloak notify from an earlier event must NOT trigger another break_cloak or false
        // cloak abort on a subsequent unrelated loot error (No object) after break_cloak cleared it.
        let mut game = crate::exec::leap_game::LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.signals.ingest(
            &json!({
                "event": "game_message",
                "payload": {
                    "kind": "notify",
                    "text": "Interference from the cloaking you are doing is preventing your systems from functioning at this time."
                }
            }),
            None,
        );
        let leap_opts = RunOptions { signals: Some(std::sync::Arc::clone(&game.signals)), ..RunOptions::default() };
        let mut leap_ctx = ExecContext::new(0.0, &leap_opts);
        assert!(crate::exec::flight::break_cloak(&mut game, &mut leap_ctx, "test").await.unwrap());
        tokio::time::sleep(Duration::from_secs(1)).await;
        let throttles_before = game.calls.get("set_throttle").copied().unwrap_or(0);
        // Simulate a subsequent unrelated error (No object) within 12 s of the old cloak notify.
        game.mock.push_error("loot", GameError::new(-32000, "game_error", "No object"));
        let res = loot_with_room(&mut game, "gone-cache", 0.0, &mut leap_ctx).await.unwrap();
        assert!(res.is_err());
        assert_eq!(
            game.calls.get("set_throttle").copied().unwrap_or(0),
            throttles_before,
            "stale cloak notify must not trigger a spurious break_cloak on an unrelated No object error"
        );
        assert!(
            is_cloak_refusal(&game, Some("No object"), Duration::from_millis(50)).is_none(),
            "call-scoped cloak check must ignore stale pre-call cloak notify"
        );

        // 3. Step::LootNearby never silently drops a refused cache: returns Err if loot fails and uncloak cannot fix it.
        let mut stuck = MockClient::new();
        seed_safe_space(&mut stuck);
        stuck.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "cache-2", "group_name": "Spawn Container", "type_name": "Damaged Drifting Cache", "distance": 500.0}]}),
        );
        stuck.set_default("get_direction", json!({"distance": 500.0}));
        stuck.set_default("set_throttle", json!({"issued": true}));
        stuck.set_default("stop", json!({"issued": true}));
        stuck.set_default(
            "loot",
            json!({}),
        );
        stuck.push_error(
            "loot",
            GameError::new(
                -32000,
                "refused",
                "Interference from the cloaking you are doing is preventing your systems from functioning at this time.",
            ),
        );
        stuck.push_error(
            "loot",
            GameError::new(
                -32000,
                "refused",
                "Interference from the cloaking you are doing is preventing your systems from functioning at this time.",
            ),
        );
        let steps = parse_mission_str(r#"[{"do": "loot_nearby"}]"#).unwrap();
        let err = crate::runner::run_steps(&mut stuck, &steps, &fast_opts())
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("cloaking"), "expected cloak refusal error, got: {err:#}");
    }

    #[tokio::test]
    async fn loot_with_room_never_calls_loot_when_stack_exceeds_free_space() {
        let mut client = MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "capacity": 712.0, "free": 26.0, "dedicated": false}],
                "items": []
            }),
        );
        client.set_default(
            "list_container",
            json!({
                "items": [{"item_id": 501, "type_name": "Silica", "quantity": 100.0, "volume": 100.0}]
            }),
        );
        client.set_default("take_from_container", json!({"ok": true}));

        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let res = loot_with_room(&mut client, "9001", 10.0, &mut ctx)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(res["partial"], true);
        assert_eq!(res["taken"][0]["quantity"], 26.0);
        assert!(
            !client.history().iter().any(|c| c.command == "loot"),
            "must never call loot when container exceeds free cargo space"
        );
        let takes: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "take_from_container")
            .collect();
        assert_eq!(takes.len(), 1);
        assert_eq!(takes[0].arguments["quantity"], 26.0);
    }

    #[tokio::test]
    async fn make_loot_room_logs_dropped_goods_with_reason_and_quantities() {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("watch.ndjson");
        let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let mut opts = fast_opts();
        opts.log = Some(sink.clone());

        let mut client = MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "capacity": 100.0, "free": 5.0, "dedicated": false}],
                "items": [
                    {"item_id": 701, "container_id": 1, "type_name": "Organics", "quantity": 54222.0, "volume": 50.0},
                    {"item_id": 702, "container_id": 1, "type_name": "Organics", "quantity": 20499.0, "volume": 19.0}
                ]
            }),
        );
        client.set_default("jettison", json!({"issued": true}));

        let mut ctx = ExecContext::new(0.0, &opts);
        assert!(make_loot_room(&mut client, 20.0, 40.0, false, &mut ctx).await.unwrap());
        drop(ctx);
        sink.flush();
        drop(opts);
        drop(sink);

        let lines = std::fs::read_to_string(&log_path).unwrap();
        let rec: Value = lines
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .find(|v| v["kind"] == "decision" && v["name"] == "dropped_goods")
            .expect("make_loot_room must log decision/dropped_goods");
        assert_eq!(rec["payload"]["reason"], "make_loot_room");
        assert_eq!(rec["payload"]["stacks"], 1);
        assert_eq!(rec["payload"]["goods"], json!(["Organics"]));
        assert_eq!(rec["payload"]["quantities"]["Organics"], json!(54222.0));
    }
}
