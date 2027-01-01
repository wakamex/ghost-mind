//! Hand-over of cargo between ships by a jettisoned Cargo Container ("can").
//!
//! `can_put` verifies the ship is in space and at rest with zero non-friend player ships in view
//! (and at least one friendly piloted ship within 2.5 km unless `require_friend` is false), splits
//! exact quantities with `split_stack`, jettisons them into one can, waits for the new Cargo
//! Container `ball_id` in `list_nearby`, and logs a `can_put` decision with that `ball_id`.
//!
//! `can_take` inspects the named container via `list_container`, loots it, and waits up to 90 s for
//! all goods to appear in `list_cargo` (the game can take ~28 s to reflect looted stacks).

use crate::exec::ExecContext;
use crate::exec::flight::recent_cloak_message;
use crate::exec::pace::up_to;
use crate::friends::{Friends, know_tribe_now};
use crate::safety::{CRAFT_PARKED_SPEED_MPS, NearbyShipSummary, is_empty_hull, list_ships};
use crate::step::{CanAmount, resolve_hold_amount};
use anyhow::{Context, Result, bail, ensure};
use ghost_world::shapes::parse_id_string;
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

/// Maximum distance (m) from which a ship can loot a jettisoned can.
const CAN_REACH_M: f64 = 2_500.0;
/// Maximum distance (m) at which a non-friend ship could reach a jettisoned can before our nearby
/// friendly ship loots it (100 km, matching the standard grid weapon/lock horizon).
pub const CAN_THREAT_RANGE_M: f64 = 100_000.0;

/// Fail-closed check for whether a ship's distance falls within [`CAN_THREAT_RANGE_M`] (treating
/// omitted / non-finite distances such as `f64::INFINITY` as within range).
pub fn within_can_threat_range(distance_m: f64) -> bool {
    within_can_threat_range_with(distance_m, None)
}

/// Fail-closed check for whether a ship's distance falls within `clear_m` (defaulting to
/// [`CAN_THREAT_RANGE_M`]). Passing `Some(0.0)` disables the stranger-clearance check explicitly.
pub fn within_can_threat_range_with(distance_m: f64, clear_m: Option<f64>) -> bool {
    let limit = clear_m.unwrap_or(CAN_THREAT_RANGE_M);
    if limit <= 0.0 {
        return false;
    }
    !distance_m.is_finite() || distance_m <= limit
}
/// Maximum number of 1 s polls while waiting for a new can or for looted stacks to reach the hold.
const CAN_LOOKS: usize = 90;
/// Maximum number of consecutive stagnant 1 s polls after a new can appears (with no drop in
/// remaining cargo) before concluding jettisoned items did not leave cargo.
const CAN_PUT_VERIFY_LOOKS: usize = 8;
/// Interval between polls while waiting for a can or looted cargo.
const CAN_LOOK_EVERY: Duration = Duration::from_secs(1);
/// Rolling window for the game's 5-jettisons-in-5-minutes rate limit (+5 s safety margin).
const JETTISON_WINDOW: Duration = Duration::from_secs(305);
/// Maximum jettisons allowed within [`JETTISON_WINDOW`] before pacing.
const JETTISON_BURST: usize = 5;
/// Maximum number of stacks accepted by a single `jettison` RPC call (`item_ids` schema limit).
pub const MAX_JETTISON_ITEMS: usize = 200;
/// Floating-point sum tolerance below which a remainder is rounding noise rather than cargo.
const ROUNDING: f64 = 1e-3;

/// Records a completed jettison in the shared rolling window on `options`.
pub fn record_jettison(options: &crate::runner::RunOptions) {
    let now = tokio::time::Instant::now();
    if let Ok(mut times) = options.jettison_times.lock() {
        while times
            .front()
            .is_some_and(|&at| now.saturating_duration_since(at) >= JETTISON_WINDOW)
        {
            times.pop_front();
        }
        times.push_back(now);
    }
}

/// Returns how long to wait before the next `jettison` so the session stays under the game's
/// 5-in-5-minutes limit without triggering `GenericStopSpamming`.
pub fn jettison_pace_wait(options: &crate::runner::RunOptions) -> Option<Duration> {
    let now = tokio::time::Instant::now();
    let mut times = options.jettison_times.lock().ok()?;
    while times
        .front()
        .is_some_and(|&at| now.saturating_duration_since(at) >= JETTISON_WINDOW)
    {
        times.pop_front();
    }
    if times.len() < JETTISON_BURST {
        return None;
    }
    let oldest = *times.front()?;
    let wait = JETTISON_WINDOW.saturating_sub(now.saturating_duration_since(oldest));
    (!wait.is_zero()).then_some(wait)
}

struct CargoStack {
    id: u64,
    type_name: String,
    quantity: f64,
    container_id: Option<u64>,
    volume_m3: f64,
}

fn parse_container_free(answer: &Value) -> BTreeMap<u64, f64> {
    let mut free = BTreeMap::new();
    for c in answer["containers"].as_array().into_iter().flatten() {
        let cid = c["container_id"]
            .as_u64()
            .or_else(|| c["container_id"].as_str().and_then(|s| s.parse().ok()));
        if let (Some(cid), Some(f)) = (cid, c["free"].as_f64().filter(|v| v.is_finite())) {
            free.insert(cid, f);
        }
    }
    free
}

fn parse_stacks(answer: &Value) -> Result<Vec<CargoStack>> {
    let items = answer["items"]
        .as_array()
        .context("the game answer lists no items")?;
    let parse_one = |item: &Value| {
        let id = item["item_id"]
            .as_u64()
            .or_else(|| item["item_id"].as_str()?.parse().ok())?;
        let type_name = item["type_name"].as_str()?.to_owned();
        let quantity = item["quantity"].as_f64().filter(|q| q.is_finite())?;
        let container_id = item["container_id"]
            .as_u64()
            .or_else(|| item["container_id"].as_str().and_then(|s| s.parse().ok()));
        let volume_m3 = item["volume"]
            .as_f64()
            .or_else(|| item["volume_m3"].as_f64())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.0);
        Some(CargoStack {
            id,
            type_name,
            quantity,
            container_id,
            volume_m3,
        })
    };
    items
        .iter()
        .map(|item| {
            parse_one(item)
                .with_context(|| format!("a cargo stack without item_id, type_name or quantity: {item}"))
        })
        .collect()
}

fn totals(answer: &Value) -> Result<BTreeMap<String, f64>> {
    let mut all = BTreeMap::new();
    for stack in parse_stacks(answer)? {
        *all.entry(stack.type_name).or_insert(0.0) += stack.quantity;
    }
    Ok(all)
}

async fn nearby_cans(client: &mut impl GhostClient) -> Result<Vec<(String, f64)>> {
    let nearby = client.call("list_nearby", json!({})).await?;
    let objects = nearby["objects"]
        .as_array()
        .context("list_nearby lists no objects")?;
    Ok(objects
        .iter()
        .filter(|o| o["group_name"] == "Cargo Container")
        .filter_map(|o| {
            let id = parse_id_string(&o["ball_id"])?;
            let dist = match o.get("distance") {
                Some(v) => v.as_f64().filter(|d| d.is_finite())?,
                None => 0.0,
            };
            (dist <= CAN_REACH_M).then_some((id, dist))
        })
        .collect())
}

struct SelectedStack {
    id: u64,
    type_name: String,
    quantity: f64,
}

/// Whole stacks (largest first) plus at most one `(item_id, quantity)` split to match `quantity`.
/// When a split is needed across multiple candidate stacks, prefers a stack in a container with
/// free room so `split_stack` does not fail on an over-capacity hold.
fn pick_stacks(
    mut stacks: Vec<CargoStack>,
    quantity: f64,
    container_free: &BTreeMap<u64, f64>,
) -> (Vec<SelectedStack>, Option<(u64, String, f64)>) {
    stacks.sort_by(|a, b| b.quantity.total_cmp(&a.quantity));
    let (mut whole, mut split_candidates, mut left) = (Vec::new(), Vec::new(), quantity);
    for stack in stacks {
        if stack.quantity <= left + ROUNDING {
            left -= stack.quantity;
            whole.push(SelectedStack {
                id: stack.id,
                type_name: stack.type_name,
                quantity: stack.quantity,
            });
        } else {
            split_candidates.push(stack);
        }
    }
    let split = (left > ROUNDING).then(|| {
        split_candidates.sort_by(|a, b| {
            let fa = a.container_id.and_then(|c| container_free.get(&c)).copied().unwrap_or(0.0);
            let fb = b.container_id.and_then(|c| container_free.get(&c)).copied().unwrap_or(0.0);
            let a_ok = fa >= -ROUNDING;
            let b_ok = fb >= -ROUNDING;
            b_ok.cmp(&a_ok)
                .then_with(|| fb.total_cmp(&fa))
                .then_with(|| a.quantity.total_cmp(&b.quantity))
        });
        split_candidates
            .first()
            .map(|s| (s.id, s.type_name.clone(), left))
    }).flatten();
    (whole, split)
}

pub fn is_split_space_error(err: &anyhow::Error) -> bool {
    let low = format!("{err:#}").to_ascii_lowercase();
    low.contains("notenoughcargospace")
        || low.contains("not enough cargo")
        || low.contains("cargo space")
        || low.contains("available -")
}

/// Returns candidate destination container IDs with enough free room to receive `item_id`
/// (excluding Fuel Bays and the item's current container; general holds before dedicated holds).
pub fn roomy_holds_for_item(cargo: &Value, item_id: u64) -> Result<Vec<u64>> {
    let stacks = parse_stacks(cargo)?;
    let Some(target) = stacks.into_iter().find(|s| s.id == item_id) else {
        return Ok(Vec::new());
    };
    let need_m3 = target.volume_m3.max(0.1);
    let mut dests: Vec<(bool, u64, f64)> = cargo["containers"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|c| {
            let cid = c["container_id"]
                .as_u64()
                .or_else(|| c["container_id"].as_str()?.parse().ok())?;
            let free = c["free"].as_f64().filter(|f| f.is_finite())?;
            let dedicated = c["dedicated"].as_bool().unwrap_or(false);
            let label = c["name"]
                .as_str()
                .or_else(|| c["type_name"].as_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if label.contains("fuel") {
                return None;
            }
            (Some(cid) != target.container_id && cid != 0 && free >= need_m3)
                .then_some((dedicated, cid, free))
        })
        .collect();
    // Prefer general (non-dedicated) holds before dedicated holds (e.g. Ore Hold).
    dests.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.2.total_cmp(&a.2)));
    Ok(dests.into_iter().map(|(_, cid, _)| cid).collect())
}

/// Moves `item_id` into another cargo container with enough free space so `split_stack` can split
/// it out of an over-capacity hold. Returns `true` if a move succeeded.
async fn move_stack_to_roomy_hold(
    client: &mut impl GhostClient,
    item_id: u64,
    ctx: &mut ExecContext<'_>,
) -> Result<bool> {
    let cargo = client.call("list_cargo", json!({})).await?;
    let dests = roomy_holds_for_item(&cargo, item_id)?;
    let poll = up_to(Duration::from_millis(250), ctx.options.poll_interval);
    for dest_cid in dests {
        let Ok(moved) = client
            .call("move_to_container", json!({"item_id": item_id, "container_id": dest_cid}))
            .await
        else {
            continue;
        };
        if moved["pending"] == true {
            for _ in 0..6 {
                ctx.watch(client, &[], poll, "waiting for stack move before split").await?;
                if let Ok(fresh) = client.call("list_cargo", json!({})).await
                    && let Ok(fresh_stacks) = parse_stacks(&fresh)
                    && fresh_stacks.iter().any(|s| s.id == item_id && s.container_id == Some(dest_cid))
                {
                    break;
                }
            }
        }
        return Ok(true);
    }
    Ok(false)
}

/// Whether `item_name` is raw asteroid ore/regolith accepted by a dedicated Ore Hold (known
/// regoliths from `chemistry.json` or explicit `... Ore` loose pieces, never salvage debris or
/// manufactured items).
pub fn is_ore_hold_item(item_name: &str) -> bool {
    let trimmed = item_name.trim();
    if trimmed.is_empty() || crate::exec::pickup::is_debris_harvest_kind(trimmed) {
        return false;
    }
    if ghost_world::chemistry::is_known_regolith(trimmed) {
        return true;
    }
    trimmed
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|word| word.eq_ignore_ascii_case("ore"))
}

/// Whether `container` from `list_cargo["containers"]` can hold `item_name`.
/// Non-dedicated (general) cargo containers accept all items; dedicated Fuel Bays accept cargo
/// fuel only; dedicated Ore Holds accept raw asteroid ores/regoliths only (never debris or
/// manufactured goods).
pub fn container_accepts_item(container: &Value, item_name: &str) -> bool {
    if container["dedicated"] != true {
        return true;
    }
    let name = container["name"]
        .as_str()
        .or_else(|| container["type_name"].as_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name.contains("fuel") {
        crate::safety::StaggeredPollCache::is_cargo_fuel_item(&json!({"type_name": item_name}))
    } else if name.contains("ore") || name.contains("mining") || name.contains("mineral") {
        is_ore_hold_item(item_name)
    } else {
        false
    }
}

/// Returns item names for which no container in `containers` can accept them.
/// Returns empty when `containers` is empty so mocks that omit containers are not blocked.
pub fn find_unaccepted_items<'a>(
    containers: &[Value],
    items: impl IntoIterator<Item = &'a str>,
) -> Vec<String> {
    if containers.is_empty() {
        return Vec::new();
    }
    items
        .into_iter()
        .filter(|item| !containers.iter().any(|c| container_accepts_item(c, item)))
        .map(str::to_owned)
        .collect()
}

pub fn format_container_summary(containers: &[Value]) -> String {
    containers
        .iter()
        .map(|c| {
            let name = c["name"]
                .as_str()
                .or_else(|| c["type_name"].as_str())
                .unwrap_or("Container");
            let kind = if c["dedicated"] == true { "dedicated" } else { "general" };
            format!("{name} ({kind})")
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn format_goods(goods: &BTreeMap<String, f64>) -> String {
    goods
        .iter()
        .map(|(what, qty)| format!("{qty} {what}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Executes `Step::CanPut`: puts exact requested amounts into a single jettison can at rest.
pub async fn execute_can_put(
    client: &mut impl GhostClient,
    items: &BTreeMap<String, CanAmount>,
    require_friend: bool,
    clear_m: Option<f64>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    ensure!(!items.is_empty(), "can_put requires at least one item");
    if let Some(m) = clear_m {
        ensure!(m.is_finite() && m >= 0.0, "can_put clear_m must be finite and >= 0");
    }
    for (name, amount) in items {
        ensure!(!name.trim().is_empty(), "can_put item name must not be empty");
        if let CanAmount::Quantity(q) = amount {
            ensure!(
                q.is_finite() && *q > 0.0,
                "can_put quantity for \"{name}\" must be finite and above 0"
            );
        }
    }

    know_tribe_now(client, ctx.limits.self_character_id).await?;
    let mut snap = ctx.look(client, "checking safety before can_put").await?;
    ensure!(snap.in_space, "can_put requires the ship to be in space");
    if snap.speed >= CRAFT_PARKED_SPEED_MPS {
        let _ = crate::exec::route::come_to_rest(client, ctx).await;
        snap = ctx.look(client, "checking safety before can_put").await?;
    }
    ensure!(
        snap.speed < CRAFT_PARKED_SPEED_MPS,
        "can_put requires the ship to be at rest (speed {:.1} m/s)",
        snap.speed
    );

    let ships = list_ships(client).await?;
    let friends = Friends::of(client, &ctx.limits);
    let mut strangers: Vec<String> = Vec::new();
    let mut has_taker = false;
    let mut nearby_friends: Vec<String> = Vec::new();
    for entry in ships["ships"].as_array().into_iter().flatten() {
        if entry["npc"] == true || is_empty_hull(entry) {
            continue;
        }
        let summary = NearbyShipSummary::read(entry);
        let is_self = snap
            .ship_ball_id
            .as_deref()
            .is_some_and(|id| id == summary.ball_id)
            || ctx
                .limits
                .self_character_id
                .is_some_and(|me| summary.pilot_id == Some(me));
        if is_self {
            continue;
        }
        if friends.is_friend(&summary) {
            if summary.distance_m <= CAN_REACH_M {
                has_taker = true;
                let peer_label = entry["pilot_name"]
                    .as_str()
                    .or_else(|| entry["name"].as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .unwrap_or_else(|| summary.label().to_owned());
                nearby_friends.push(peer_label);
            }
        } else if within_can_threat_range_with(summary.distance_m, clear_m) {
            let label = if !summary.name.is_empty() {
                summary.name
            } else if !summary.ship_name.is_empty() {
                summary.ship_name
            } else {
                "an unknown ship".to_owned()
            };
            strangers.push(label);
        }
    }
    if strangers.is_empty() && !snap.all_players.is_empty() {
        for p in &snap.all_players {
            if within_can_threat_range_with(p.distance_m, clear_m) {
                strangers.push(p.label().to_owned());
            }
        }
    }
    ensure!(
        strangers.is_empty(),
        "nothing jettisoned: anyone can take from a can, and non-friend ship(s) are in view: {}",
        strangers.join(", ")
    );
    ensure!(
        !require_friend || has_taker,
        "nothing jettisoned: no friendly ship within {CAN_REACH_M:.0} m to take the can"
    );
    if !nearby_friends.is_empty()
        && let Some(messenger) = &ctx.options.messenger
    {
        let mut all_known = true;
        let mut any_accepts = false;
        let mut refused_details: Vec<String> = Vec::new();
        for peer in &nearby_friends {
            match messenger.peer_state(peer).await {
                Ok(Some(ps)) if !ps.cargo_containers.is_empty() => {
                    let missing = find_unaccepted_items(
                        &ps.cargo_containers,
                        items.keys().map(String::as_str),
                    );
                    if missing.is_empty() {
                        any_accepts = true;
                        break;
                    }
                    refused_details.push(format!(
                        "{peer} cannot take {} (containers: {})",
                        missing.join(", "),
                        format_container_summary(&ps.cargo_containers)
                    ));
                }
                _ => {
                    all_known = false;
                    break;
                }
            }
        }
        if all_known && !any_accepts && !refused_details.is_empty() {
            bail!(
                "nothing jettisoned: nearby receiver has no cargo container that accepts requested item(s): {}",
                refused_details.join("; ")
            );
        }
    }

    let mut cargo_reply = client.call("list_cargo", json!({})).await?;
    let mut hold = parse_stacks(&cargo_reply)?;
    let has_split_requested = items.keys().any(|want| {
        hold.iter().filter(|s| s.type_name == *want).count() > 1
    });
    if has_split_requested && client.call("stack_all", json!({})).await.is_ok() {
        let look = up_to(CAN_LOOK_EVERY, ctx.options.poll_interval);
        let mut prev_count = hold.len();
        for _ in 0..6 {
            ctx.watch(client, &[], look, "waiting for stack_all to settle").await?;
            let reply = client.call("list_cargo", json!({})).await?;
            let next = parse_stacks(&reply)?;
            let next_count = next.len();
            cargo_reply = reply;
            hold = next;
            if next_count == prev_count {
                break;
            }
            prev_count = next_count;
        }
    }
    let container_free = parse_container_free(&cargo_reply);
    let mut by_type: BTreeMap<String, Vec<CargoStack>> = BTreeMap::new();
    for stack in hold {
        by_type.entry(stack.type_name.clone()).or_default().push(stack);
    }

    let mut progress: CanPutProgress = ctx.options.progress.get();

    // Validate all requested items before splitting any stack. If cargo is missing or short
    // on a repeated can_put that already started jettisoning, check nearby Cargo Containers
    // created since before its first jettison before failing.
    let cargo_totals: BTreeMap<String, f64> = by_type
        .iter()
        .map(|(k, v)| (k.clone(), v.iter().map(|s| s.quantity).sum()))
        .collect();
    let mut plan = Vec::with_capacity(items.len());
    let mut placed = BTreeMap::new();
    let mut before_totals = BTreeMap::new();
    let mut cargo_shortage: Option<anyhow::Error> = None;
    for (item, amount) in items {
        let Some(have) = by_type.remove(item) else {
            cargo_shortage = Some(anyhow::anyhow!("no \"{item}\" in cargo"));
            break;
        };
        let total: f64 = have.iter().map(|s| s.quantity).sum();
        let qty = match amount {
            CanAmount::All(_) => {
                if total <= ROUNDING {
                    cargo_shortage = Some(anyhow::anyhow!("no \"{item}\" in cargo"));
                    break;
                }
                total
            }
            CanAmount::Quantity(q) => match resolve_hold_amount(*q, total) {
                Some(resolved) => resolved,
                None => {
                    let msg = if total <= ROUNDING {
                        format!("no \"{item}\" in cargo")
                    } else {
                        format!("only {total:.3} \"{item}\" in cargo, not {q:.3}")
                    };
                    cargo_shortage = Some(anyhow::anyhow!("{msg}"));
                    break;
                }
            },
        };
        before_totals.insert(item.clone(), total);
        placed.insert(item.clone(), qty);
        plan.push(pick_stacks(have, qty, &container_free));
    }
    if let Some(shortage) = cargo_shortage {
        if let Some(already) =
            find_goods_already_in_nearby_cans(client, items, &cargo_totals, &progress, ctx).await
        {
            return Ok(already);
        }
        return Err(shortage);
    }

    let mut selected: Vec<SelectedStack> = Vec::new();
    for (whole, split) in plan {
        selected.extend(whole);
        if let Some((item_id, type_name, quantity)) = split {
            let answer = match client
                .call("split_stack", json!({"item_id": item_id, "quantity": quantity}))
                .await
            {
                Ok(ans) => ans,
                Err(err) if is_split_space_error(&err) => {
                    if move_stack_to_roomy_hold(client, item_id, ctx).await? {
                        client
                            .call("split_stack", json!({"item_id": item_id, "quantity": quantity}))
                            .await?
                    } else {
                        return Err(err);
                    }
                }
                Err(err) => return Err(err),
            };
            let new_id = answer["new_item_id"]
                .as_u64()
                .or_else(|| answer["new_item_id"].as_str()?.parse().ok())
                .with_context(|| format!("split_stack named no new_item_id: {answer}"))?;
            selected.push(SelectedStack {
                id: new_id,
                type_name,
                quantity,
            });
        }
    }
    ensure!(!selected.is_empty(), "can_put selected no stacks to jettison");

    let mut can_records: Vec<(String, BTreeMap<String, f64>)> = Vec::new();
    let mut batch_before_totals = before_totals;
    for (batch_idx, batch) in selected.chunks(MAX_JETTISON_ITEMS).enumerate() {
        if batch_idx > 0 {
            let fresh_cargo = client.call("list_cargo", json!({})).await?;
            batch_before_totals = totals(&fresh_cargo)?;
        }
        let batch_ids: Vec<u64> = batch.iter().map(|s| s.id).collect();
        let mut batch_placed: BTreeMap<String, f64> = BTreeMap::new();
        for s in batch {
            *batch_placed.entry(s.type_name.clone()).or_default() += s.quantity;
        }
        let prior_cans: Vec<String> = can_records.iter().map(|(id, _)| id.clone()).collect();
        let batch_cans = jettison_can_batch(
            client,
            &batch_ids,
            &batch_before_totals,
            &batch_placed,
            &prior_cans,
            &mut progress,
            ctx,
        )
        .await?;
        let mut progress_dirty = false;
        for ball_id in &batch_cans {
            if !progress.created_cans.contains(ball_id) {
                progress.created_cans.push(ball_id.clone());
                progress_dirty = true;
            }
        }
        if progress_dirty {
            ctx.options.progress.set(&progress);
        }
        if batch_cans.len() == 1 {
            let ball_id = batch_cans.into_iter().next().unwrap();
            if let Some((_, existing_items)) =
                can_records.iter_mut().find(|(id, _)| id == &ball_id)
            {
                for (k, v) in batch_placed {
                    *existing_items.entry(k).or_default() += v;
                }
            } else {
                if let Ok(mut guard) = ctx.options.last_can_ball_id.lock() {
                    *guard = Some(ball_id.clone());
                }
                can_records.push((ball_id, batch_placed));
            }
        } else {
            for ball_id in batch_cans {
                if !can_records.iter().any(|(id, _)| id == &ball_id) {
                    can_records.push((ball_id, BTreeMap::new()));
                }
            }
            for (ball_id, rec_items) in &mut can_records {
                if rec_items.is_empty()
                    && let Ok(bid_u64) = ball_id.parse::<u64>()
                    && bid_u64 > 0
                    && let Ok(listed) = client
                        .call("list_container", json!({"ball_id": bid_u64}))
                        .await
                    && let Ok(t) = totals(&listed)
                {
                    *rec_items = t;
                }
            }
        }
    }

    if can_records.len() == 1 {
        let (ball_id, _) = can_records.remove(0);
        if let Ok(mut guard) = ctx.options.last_can_ball_id.lock() {
            *guard = Some(ball_id.clone());
        }
        let detail = json!({"ball_id": ball_id, "items": placed});
        ctx.options.log_decision("can_put", detail.clone());
        return Ok(detail);
    }

    let ball_ids: Vec<String> = can_records.iter().map(|(id, _)| id.clone()).collect();
    let cans_json: Vec<Value> = can_records
        .iter()
        .map(|(id, items)| json!({"ball_id": id, "items": items}))
        .collect();
    if let Ok(mut guard) = ctx.options.last_can_ball_id.lock() {
        *guard = ball_ids.first().cloned();
    }
    for (id, items) in &can_records {
        ctx.options.log_decision("can_put", json!({"ball_id": id, "items": items}));
    }
    Ok(json!({
        "ball_id": ball_ids[0],
        "ball_ids": ball_ids,
        "cans": cans_json,
        "items": placed,
    }))
}

/// Whether a `jettison` RPC error could have arrived late after the server already executed the
/// jettison (timeout or transport drop, rather than an explicit pre-execution game refusal).
fn is_ambiguous_jettison_error(err: &anyhow::Error) -> bool {
    let low = format!("{err:#}").to_ascii_lowercase();
    if low.contains("invalid_params")
        || low.contains("invalid argument")
        || low.contains("not_in_space")
        || low.contains("docked")
        || low.contains("unknown_item")
        || low.contains("not_jettisoned")
        || low.contains("refused")
        || low.contains("scope_denied")
        || low.contains("genericstopspamming")
    {
        return false;
    }
    low.contains("timed out")
        || low.contains("timeout")
        || low.contains("deadline")
        || low.contains("no reply")
        || low.contains("channel closed")
        || low.contains("connection")
}

/// Persisted per-step progress for `execute_can_put` so a repeated `can_put` only treats nearby
/// containers created after its first `jettison` as its own output and never mistakes unrelated
/// pre-existing cans at a staging spot for a fresh step's cargo.
#[derive(Default, serde::Serialize, serde::Deserialize)]
struct CanPutProgress {
    #[serde(default)]
    started: bool,
    #[serde(default)]
    before_cans: BTreeSet<String>,
    #[serde(default)]
    created_cans: Vec<String>,
}

/// Returns the subset of `ids` still present in `cargo` with quantity above [`ROUNDING`].
fn ids_still_in_cargo(cargo: &Value, ids: &[u64]) -> Result<Vec<u64>> {
    let present: BTreeSet<u64> = parse_stacks(cargo)?
        .into_iter()
        .filter(|s| s.quantity > ROUNDING)
        .map(|s| s.id)
        .collect();
    Ok(ids.iter().copied().filter(|id| present.contains(id)).collect())
}

/// Returns newly appeared Cargo Container `ball_id`s (sorted nearest first) not present in
/// `before`, or the last `prior_cans` entry if still nearby (when the game reuses the same can).
fn new_or_reused_cans(
    now: &[(String, f64)],
    before: &BTreeSet<String>,
    prior_cans: &[String],
) -> Vec<String> {
    let mut created: Vec<(&String, f64)> = now
        .iter()
        .filter(|(id, _)| !before.contains(id))
        .map(|(id, d)| (id, *d))
        .collect();
    created.sort_by(|a, b| a.1.total_cmp(&b.1));
    if !created.is_empty() {
        return created.into_iter().map(|(id, _)| id.clone()).collect();
    }
    prior_cans
        .last()
        .filter(|last| now.iter().any(|(id, _)| id == *last))
        .cloned()
        .into_iter()
        .collect()
}

/// Jettisons one batch of at most [`MAX_JETTISON_ITEMS`] stacks, pacing under the 5-in-5-min
/// limit, recovering from late/timed-out or late-settling `not_jettisoned` answers if the items
/// already left cargo into a can, and returning the `ball_id`(s) of Cargo Container(s) holding
/// the batch.
async fn jettison_can_batch(
    client: &mut impl GhostClient,
    ids: &[u64],
    before_totals: &BTreeMap<String, f64>,
    placed: &BTreeMap<String, f64>,
    prior_cans: &[String],
    progress: &mut CanPutProgress,
    ctx: &mut ExecContext<'_>,
) -> Result<Vec<String>> {
    if let Some(wait) = jettison_pace_wait(ctx.options) {
        ctx.options.log_decision(
            "can_put_waiting",
            json!({
                "reason": "jettison_rate_limit",
                "wait_s": (wait.as_secs_f64() * 10.0).round() / 10.0,
            }),
        );
        ctx.watch(client, &[], wait, "pacing jettison under 5-in-5-min limit").await?;
    }

    let before: BTreeSet<String> = nearby_cans(client).await?.into_iter().map(|(id, _)| id).collect();
    if !progress.started {
        progress.started = true;
        progress.before_cans = before.clone();
        ctx.options.progress.set(progress);
    }
    let jettisoned_ids: BTreeSet<u64> = ids.iter().copied().collect();
    let look = up_to(CAN_LOOK_EVERY, ctx.options.poll_interval);
    let mut remaining_ids: Vec<u64> = ids.to_vec();
    let mut jettison_started = tokio::time::Instant::now();
    let mut jettison_reply = Value::Null;
    let mut late_error: Option<anyhow::Error> = None;
    for attempt in 0..3 {
        match client.call("jettison", json!({"item_ids": remaining_ids})).await {
            Ok(reply) => {
                record_jettison(ctx.options);
                jettison_reply = reply;
                break;
            }
            Err(err) => {
                if let Some(wait) = crate::exec::dock::parse_stop_spamming_wait(&format!("{err:#}"))
                {
                    // A large single-item jettison can take >10 s on the server and return
                    // `not_jettisoned (retry_after_s)` even while the server finishes moving the
                    // stacks into a new can. Check cargo and nearby cans against the original
                    // `before` set before sleeping or retrying.
                    let cargo_now = client.call("list_cargo", json!({})).await?;
                    let mut rem =
                        remaining_in_cargo(&cargo_now, &jettisoned_ids, before_totals, placed)?;
                    let mut still = ids_still_in_cargo(&cargo_now, &remaining_ids)?;
                    if !rem.descriptions.is_empty() && still.len() < remaining_ids.len() {
                        // Stacks are actively draining out of cargo; watch briefly before giving up.
                        let mut prev_excess = rem.excess_qty;
                        for _ in 0..CAN_PUT_VERIFY_LOOKS {
                            ctx.watch(client, &[], look, "checking whether jettison finished").await?;
                            let fresh = client.call("list_cargo", json!({})).await?;
                            rem = remaining_in_cargo(&fresh, &jettisoned_ids, before_totals, placed)?;
                            still = ids_still_in_cargo(&fresh, &remaining_ids)?;
                            if rem.descriptions.is_empty() || rem.excess_qty + ROUNDING >= prev_excess {
                                break;
                            }
                            prev_excess = rem.excess_qty;
                        }
                    }
                    if rem.descriptions.is_empty() {
                        let now = nearby_cans(client).await?;
                        let cans = new_or_reused_cans(&now, &before, prior_cans);
                        if !cans.is_empty() {
                            record_jettison(ctx.options);
                            return Ok(cans);
                        }
                        late_error = Some(err);
                        break;
                    }
                    remaining_ids = still;
                    if remaining_ids.is_empty() {
                        late_error = Some(err);
                        break;
                    }
                    if attempt + 1 >= 3 {
                        return Err(err);
                    }
                    ctx.options.log_decision(
                        "can_put_waiting",
                        json!({
                            "reason": "rate_limited",
                            "wait_s": (wait.as_secs_f64() * 10.0).round() / 10.0,
                        }),
                    );
                    ctx.watch(client, &[], wait, "waiting out jettison rate limit").await?;
                    // Re-check after waiting (keeping `before` intact) in case the slow server
                    // completed the jettison during the backoff window.
                    let after_wait = client.call("list_cargo", json!({})).await?;
                    let rem_after =
                        remaining_in_cargo(&after_wait, &jettisoned_ids, before_totals, placed)?;
                    if rem_after.descriptions.is_empty() {
                        let now = nearby_cans(client).await?;
                        let cans = new_or_reused_cans(&now, &before, prior_cans);
                        if !cans.is_empty() {
                            record_jettison(ctx.options);
                            return Ok(cans);
                        }
                        late_error = Some(err);
                        break;
                    }
                    remaining_ids = ids_still_in_cargo(&after_wait, &remaining_ids)?;
                    if remaining_ids.is_empty() {
                        late_error = Some(err);
                        break;
                    }
                    jettison_started = tokio::time::Instant::now();
                    continue;
                }
                if is_ambiguous_jettison_error(&err) {
                    late_error = Some(err);
                    break;
                }
                return Err(err);
            }
        }
    }
    if late_error.is_none() {
        if let Some(refusal) = jettison_reply_refusal(&jettison_reply) {
            bail!("can_put failed: jettison refused: {refusal}");
        }
        let within = jettison_started.elapsed().min(Duration::from_secs(12));
        if let Some(cloak_msg) = recent_cloak_message(client, within) {
            bail!("jettison refused while cloaked: {cloak_msg}");
        }
    }

    let mut seen_can: Option<String> = None;
    let mut stagnant_looks = 0usize;
    let mut lowest_remaining: f64 = placed.values().sum();
    let mut last_remaining: Vec<String> = Vec::new();
    let mut container_vanished = false;
    for attempt in 0..CAN_LOOKS {
        let now = nearby_cans(client).await?;
        let candidate = if let Some(prev_id) = seen_can.as_deref() {
            if now.iter().any(|(id, _)| id == prev_id) {
                Some(prev_id.to_owned())
            } else {
                // Container appeared briefly and then despawned; check if items stayed in cargo.
                None
            }
        } else {
            now.iter()
                .filter(|(id, _)| !before.contains(id))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(id, _)| id.clone())
        };
        if let Some(ball_id) = candidate {
            seen_can = Some(ball_id.clone());
            let cargo_now = client.call("list_cargo", json!({})).await?;
            let rem = remaining_in_cargo(&cargo_now, &jettisoned_ids, before_totals, placed)?;
            if rem.descriptions.is_empty() {
                if late_error.is_some() {
                    record_jettison(ctx.options);
                }
                let cans = new_or_reused_cans(&now, &before, prior_cans);
                return Ok(if cans.is_empty() { vec![ball_id] } else { cans });
            }
            if rem.excess_qty + ROUNDING < lowest_remaining {
                lowest_remaining = rem.excess_qty;
                stagnant_looks = 0;
            } else {
                stagnant_looks += 1;
            }
            last_remaining = rem.descriptions;
            if stagnant_looks >= CAN_PUT_VERIFY_LOOKS {
                break;
            }
        } else if seen_can.is_some() {
            let cargo_now = client.call("list_cargo", json!({})).await?;
            let rem = remaining_in_cargo(&cargo_now, &jettisoned_ids, before_totals, placed)?;
            last_remaining = rem.descriptions;
            container_vanished = true;
            break;
        } else if attempt >= 1
            && let Some(reused_id) = prior_cans.last()
            && now.iter().any(|(id, _)| id == reused_id)
        {
            // When the game appends a follow-up batch into the same can, no new ball_id appears
            // but all batch items have already left cargo.
            let cargo_now = client.call("list_cargo", json!({})).await?;
            let rem = remaining_in_cargo(&cargo_now, &jettisoned_ids, before_totals, placed)?;
            if rem.descriptions.is_empty() {
                if late_error.is_some() {
                    record_jettison(ctx.options);
                }
                return Ok(vec![reused_id.clone()]);
            }
        } else if late_error.is_some() && attempt >= CAN_PUT_VERIFY_LOOKS {
            let cargo_now = client.call("list_cargo", json!({})).await?;
            let rem = remaining_in_cargo(&cargo_now, &jettisoned_ids, before_totals, placed)?;
            if !rem.descriptions.is_empty() {
                last_remaining = rem.descriptions;
                break;
            }
        }
        if attempt + 1 < CAN_LOOKS {
            ctx.watch(client, &[], look, "waiting for jettisoned can").await?;
        }
    }
    let prior_note = if prior_cans.is_empty() {
        String::new()
    } else {
        format!(" (earlier batch(es) already in can(s): {})", prior_cans.join(", "))
    };
    let game_msg = recent_jettison_game_message(client, jettison_started.elapsed() + Duration::from_secs(2)).await;
    if !last_remaining.is_empty() {
        let held = last_remaining.join(", ");
        let can_note = match (seen_can.as_deref(), container_vanished) {
            (Some(id), true) => format!("cargo container {id} disappeared and "),
            (Some(id), false) => format!("cargo container {id} appeared but "),
            (None, _) => String::new(),
        };
        if let Some(err) = late_error {
            bail!("can_put failed: {can_note}items stayed in cargo ({held}) after jettison error ({err:#}){prior_note}");
        }
        match game_msg {
            Some(msg) => bail!("can_put failed: {can_note}items stayed in cargo ({held}): {msg}{prior_note}"),
            None => bail!(
                "can_put failed: {can_note}items stayed in cargo ({held}) (the stack may exceed a single Cargo Container's capacity){prior_note}"
            ),
        }
    }
    if let Some(err) = late_error {
        bail!("can_put failed: no new Cargo Container appeared after jettison error ({err:#}){prior_note}");
    }
    match game_msg {
        Some(msg) => bail!("can_put failed: no new Cargo Container appeared after {CAN_LOOKS} looks: {msg}{prior_note}"),
        None => bail!("can_put failed: jettisoned goods, but no new Cargo Container appeared in list_nearby after {CAN_LOOKS} looks{prior_note}"),
    }
}

/// Checks whether a repeated `can_put` that already started jettisoning (recorded in `progress`)
/// is already satisfied by nearby Cargo Container(s) within [`CAN_REACH_M`] that appeared after
/// its first `jettison` (never matching unrelated pre-existing cans from before this step).
async fn find_goods_already_in_nearby_cans(
    client: &mut impl GhostClient,
    items: &BTreeMap<String, CanAmount>,
    cargo_totals: &BTreeMap<String, f64>,
    progress: &CanPutProgress,
    ctx: &mut ExecContext<'_>,
) -> Option<Value> {
    if !progress.started && progress.created_cans.is_empty() {
        return None;
    }
    let mut cans: Vec<(String, f64)> = nearby_cans(client)
        .await
        .ok()?
        .into_iter()
        .filter(|(id, _)| {
            progress.created_cans.iter().any(|c| c == id) || !progress.before_cans.contains(id)
        })
        .collect();
    if cans.is_empty() {
        return None;
    }
    let last_id = ctx.options.last_can_ball_id.lock().ok().and_then(|g| g.clone());
    cans.sort_by(|a, b| {
        let a_created = progress.created_cans.iter().any(|c| c == &a.0);
        let b_created = progress.created_cans.iter().any(|c| c == &b.0);
        let a_last = last_id.as_deref() == Some(a.0.as_str());
        let b_last = last_id.as_deref() == Some(b.0.as_str());
        b_created
            .cmp(&a_created)
            .then_with(|| b_last.cmp(&a_last))
            .then_with(|| a.1.total_cmp(&b.1))
    });

    let mut inspected: Vec<(String, BTreeMap<String, f64>)> = Vec::new();
    for (can_id, _) in cans {
        let Ok(ball_id_u64) = can_id.parse::<u64>() else {
            continue;
        };
        if ball_id_u64 == 0 {
            continue;
        }
        let Ok(listed) = client
            .call("list_container", json!({"ball_id": ball_id_u64}))
            .await
        else {
            continue;
        };
        let Ok(can_totals) = totals(&listed) else {
            continue;
        };
        inspected.push((can_id, can_totals));
    }
    if inspected.is_empty() {
        return None;
    }

    let satisfies = |combined: &BTreeMap<String, f64>| -> Option<BTreeMap<String, f64>> {
        let mut matched = BTreeMap::new();
        for (item, amount) in items {
            let in_can = combined.get(item).copied().unwrap_or(0.0);
            let in_cargo = cargo_totals.get(item).copied().unwrap_or(0.0);
            match amount {
                CanAmount::All(_) => {
                    if in_cargo > ROUNDING || in_can <= ROUNDING {
                        return None;
                    }
                    matched.insert(item.clone(), in_can);
                }
                CanAmount::Quantity(q) => {
                    let resolved = resolve_hold_amount(*q, in_can)?;
                    matched.insert(item.clone(), resolved);
                }
            }
        }
        Some(matched)
    };

    // 1. Prefer a single nearby can that holds all requested goods.
    for (can_id, can_totals) in &inspected {
        if let Some(matched) = satisfies(can_totals) {
            if let Ok(mut guard) = ctx.options.last_can_ball_id.lock() {
                *guard = Some(can_id.clone());
            }
            let detail = json!({"ball_id": can_id, "items": matched});
            ctx.options.log_decision("can_put", detail.clone());
            return Some(detail);
        }
    }

    // 2. Fall back to combining multiple nearby cans that contribute requested goods (e.g. a
    //    repeated multi-can can_put of >200 single items).
    let mut combined: BTreeMap<String, f64> = BTreeMap::new();
    let mut used_cans: Vec<(String, BTreeMap<String, f64>)> = Vec::new();
    for (can_id, can_totals) in &inspected {
        let mut contrib = BTreeMap::new();
        for item in items.keys() {
            if let Some(&q) = can_totals.get(item)
                && q > ROUNDING
            {
                contrib.insert(item.clone(), q);
                *combined.entry(item.clone()).or_default() += q;
            }
        }
        if !contrib.is_empty() {
            used_cans.push((can_id.clone(), contrib));
            if let Some(matched) = satisfies(&combined) {
                let ball_ids: Vec<String> = used_cans.iter().map(|(id, _)| id.clone()).collect();
                let cans_json: Vec<Value> = used_cans
                    .iter()
                    .map(|(id, citems)| json!({"ball_id": id, "items": citems}))
                    .collect();
                if let Ok(mut guard) = ctx.options.last_can_ball_id.lock() {
                    *guard = ball_ids.first().cloned();
                }
                for (id, citems) in &used_cans {
                    ctx.options.log_decision("can_put", json!({"ball_id": id, "items": citems}));
                }
                return Some(json!({
                    "ball_id": ball_ids[0],
                    "ball_ids": ball_ids,
                    "cans": cans_json,
                    "items": matched,
                }));
            }
        }
    }
    None
}

/// Checks an `Ok` `jettison` RPC reply for explicit refusal fields such as `not_jettisoned` or
/// `issued: false`.
fn jettison_reply_refusal(reply: &Value) -> Option<String> {
    if let Some(arr) = reply["not_jettisoned"].as_array()
        && !arr.is_empty()
    {
        return Some(format!("not_jettisoned: {}", Value::Array(arr.clone())));
    }
    if reply["issued"] == false {
        for key in ["message", "reason", "error"] {
            if let Some(s) = reply[key].as_str().filter(|s| !s.trim().is_empty()) {
                return Some(s.trim().to_owned());
            }
        }
        return Some(reply.to_string());
    }
    None
}

struct CargoRemaining {
    descriptions: Vec<String>,
    excess_qty: f64,
}

/// Returns human-readable descriptions and total remaining excess quantity of any jettisoned
/// stacks or quantities that are still in `list_cargo` after `jettison`. Empty `descriptions`
/// means all requested items left the hold.
fn remaining_in_cargo(
    cargo: &Value,
    jettisoned_ids: &BTreeSet<u64>,
    before_totals: &BTreeMap<String, f64>,
    placed: &BTreeMap<String, f64>,
) -> Result<CargoRemaining> {
    let stacks = parse_stacks(cargo)?;
    let mut now_totals: BTreeMap<String, f64> = BTreeMap::new();
    let mut still_ids: Vec<(u64, String, f64)> = Vec::new();
    for s in stacks {
        if jettisoned_ids.contains(&s.id) && s.quantity > ROUNDING {
            still_ids.push((s.id, s.type_name.clone(), s.quantity));
        }
        *now_totals.entry(s.type_name).or_default() += s.quantity;
    }
    let mut descriptions = Vec::new();
    let mut excess_qty = 0.0;
    let mut reported_types: BTreeSet<String> = BTreeSet::new();
    for (item, &qty) in placed {
        let before_q = before_totals.get(item).copied().unwrap_or(0.0);
        let expected_max = (before_q - qty).max(0.0);
        let now_q = now_totals.get(item).copied().unwrap_or(0.0);
        if now_q > expected_max + ROUNDING {
            reported_types.insert(item.clone());
            excess_qty += now_q - expected_max;
            descriptions.push(format!("{item} (still {now_q:.3} in hold; expected <= {expected_max:.3})"));
        }
    }
    for (id, ty, qty) in still_ids {
        if !reported_types.contains(&ty) {
            excess_qty += qty;
            descriptions.push(format!("{ty} stack {id} ({qty:.3}) still in hold"));
        }
    }
    Ok(CargoRemaining { descriptions, excess_qty })
}

/// Collects the most recent non-combat game message from Pipe 1 or `list_game_messages` when
/// `can_put` detects that jettisoned items did not leave cargo.
async fn recent_jettison_game_message(
    client: &mut impl GhostClient,
    within: Duration,
) -> Option<String> {
    let recent = client.recent_events("game_message", within);
    if let Some(msg) = recent
        .iter()
        .flatten()
        .rev()
        .filter(|e| e["payload"]["kind"].as_str() != Some("combat"))
        .filter_map(|e| e["payload"]["text"].as_str())
        .map(str::trim)
        .find(|s| !s.is_empty())
    {
        return Some(msg.to_owned());
    }
    let Ok(listed) = client.call("list_game_messages", json!({"limit": 10})).await else {
        return None;
    };
    let msgs = listed["messages"].as_array()?;
    let max_t = msgs.iter().filter_map(|m| m["time"].as_f64()).reduce(f64::max);
    let cutoff = max_t.map(|t| t - within.as_secs_f64().max(10.0));
    msgs.iter()
        .rev()
        .filter(|m| m["kind"].as_str() != Some("combat"))
        .filter(|m| match (m["time"].as_f64(), cutoff) {
            (Some(t), Some(min_t)) => t >= min_t,
            _ => true,
        })
        .filter_map(|m| m["text"].as_str())
        .map(str::trim)
        .find(|s| !s.is_empty())
        .map(str::to_owned)
}

/// Executes `Step::CanTake`: loots a named container (or the last can put out by `can_put` in
/// this mission when `ball_id` is omitted) and waits for all its items to arrive in cargo.
pub async fn execute_can_take(
    client: &mut impl GhostClient,
    ball_id: Option<&str>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let resolved_id: String = match ball_id.map(str::trim).filter(|s| !s.is_empty()) {
        Some(id) => id.to_owned(),
        None => ctx
            .options
            .last_can_ball_id
            .lock()
            .ok()
            .and_then(|g| g.clone())
            .context("can_take without ball_id requires a preceding can_put in this mission")?,
    };
    let can_id: u64 = resolved_id
        .parse()
        .context("can_take ball_id must be a positive integer")?;
    ensure!(can_id > 0, "can_take ball_id must be positive");

    let snap = ctx.look(client, "checking safety before can_take").await?;
    ensure!(snap.in_space, "can_take requires the ship to be in space");

    let container = client
        .call("list_container", json!({"ball_id": can_id}))
        .await?;
    let container_stacks = parse_stacks(&container)?;
    let mut remaining = BTreeMap::new();
    let mut can_ids_by_type: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    for stack in &container_stacks {
        *remaining.entry(stack.type_name.clone()).or_insert(0.0) += stack.quantity;
        can_ids_by_type
            .entry(stack.type_name.clone())
            .or_default()
            .insert(stack.id);
    }
    ensure!(!remaining.is_empty(), "container {can_id} is empty");
    let total_in_can = remaining.clone();

    let before_cargo = client.call("list_cargo", json!({})).await?;
    if let Some(containers) = before_cargo["containers"].as_array()
        && !containers.is_empty()
    {
        let rejected = find_unaccepted_items(containers, total_in_can.keys().map(String::as_str));
        if !rejected.is_empty() {
            bail!(
                "no cargo container aboard accepts {} (containers: {})",
                rejected.join(", "),
                format_container_summary(containers)
            );
        }
    }
    let before = totals(&before_cargo)?;
    let mut partial_taken = false;
    let mut partial_free_m3: Option<Value> = None;
    let cargo_full = if let (Some(need_m3), Some(holds)) = (
        crate::exec::dock::container_total_m3(&container),
        crate::exec::dock::ship_holds(&before_cargo),
    ) && !crate::exec::dock::container_fits_in_single_accepting_hold(&container, &holds)
    {
        crate::exec::flight::ensure_uncloaked(client, ctx, "can_take").await?;
        let res = crate::exec::dock::take_what_fits_from_container(
            client,
            &can_id.to_string(),
            &container,
            need_m3,
            &before_cargo,
            ctx,
        )
        .await?;
        partial_free_m3 = res.get("free_m3").cloned();
        let taken_arr = res["taken"].as_array().cloned().unwrap_or_default();
        if taken_arr.is_empty() {
            let hold_info = res["hold_summary"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| {
                    format!(
                        "free_m3={:.2}",
                        partial_free_m3.as_ref().and_then(Value::as_f64).unwrap_or(0.0)
                    )
                });
            bail!(
                "the hold is full; nothing fit from can {can_id} ({hold_info}): {} ({need_m3:.1} m3)",
                format_goods(&total_in_can)
            );
        }
        // Wait for the requested `take_from_container` stacks (including multi-hold splits) to
        // arrive in cargo.
        let mut expected: BTreeMap<String, f64> = BTreeMap::new();
        let mut expected_ids: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
        let mut split_types: BTreeSet<String> = BTreeSet::new();
        for entry in &taken_arr {
            let want_id = entry["item_id"].as_u64();
            let qty = entry["quantity"].as_f64().unwrap_or(0.0);
            if qty <= 0.0 {
                continue;
            }
            if let Some(orig) = container_stacks.iter().find(|s| Some(s.id) == want_id) {
                *expected.entry(orig.type_name.clone()).or_default() += qty;
                if qty + ROUNDING >= orig.quantity {
                    expected_ids
                        .entry(orig.type_name.clone())
                        .or_default()
                        .insert(orig.id);
                } else {
                    // Partial-stack take creates a new item_id in cargo, so fall back to totals.
                    split_types.insert(orig.type_name.clone());
                }
            } else if let Some(ty) = entry["type_name"].as_str().filter(|s| !s.is_empty()) {
                *expected.entry(ty.to_owned()).or_default() += qty;
                split_types.insert(ty.to_owned());
            }
        }
        for split_ty in split_types {
            expected_ids.remove(&split_ty);
        }
        let all_taken = total_in_can
            .iter()
            .all(|(ty, &want)| expected.get(ty).copied().unwrap_or(0.0) + ROUNDING >= want);
        partial_taken = !all_taken;
        if !expected.is_empty() {
            remaining = expected;
            can_ids_by_type = expected_ids;
        }
        false
    } else {
        let loot_started = tokio::time::Instant::now();
        let loot_reply = client.call("loot", json!({"ball_id": can_id})).await?;
        let within = loot_started.elapsed().min(Duration::from_secs(12));
        if let Some(cloak_msg) = recent_cloak_message(client, within) {
            bail!("loot refused while cloaked: {cloak_msg}");
        }
        loot_reply["cargo_full"] == true
    };

    // Wait past the game's ~28 s inventory delivery lag before trusting an emptied/vanished can.
    const CAN_EMPTY_SETTLE_LOOKS: usize = 35;
    let mut taken = BTreeMap::new();
    let mut min_seen = before.clone();
    let mut seen_can_ids: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    let mut can_emptied_at: Option<usize> = None;
    let look = up_to(CAN_LOOK_EVERY, ctx.options.poll_interval);
    for attempt in 0..CAN_LOOKS {
        let cargo_reply = client.call("list_cargo", json!({})).await?;
        let cargo_stacks = parse_stacks(&cargo_reply)?;
        let mut aboard: BTreeMap<String, f64> = BTreeMap::new();
        let mut aboard_ids: BTreeSet<u64> = BTreeSet::new();
        for stack in cargo_stacks {
            *aboard.entry(stack.type_name).or_insert(0.0) += stack.quantity;
            aboard_ids.insert(stack.id);
        }
        for (what, want_ids) in &can_ids_by_type {
            let entry = seen_can_ids.entry(what.clone()).or_default();
            for &id in want_ids {
                if aboard_ids.contains(&id) {
                    entry.insert(id);
                }
            }
        }
        remaining.retain(|what, quantity| {
            let have = aboard.get(what).copied().unwrap_or(0.0);
            let floor = min_seen
                .entry(what.clone())
                .and_modify(|m| *m = m.min(have))
                .or_insert(0.0);
            let target = *floor + 0.99 * *quantity;
            let all_ids_seen = can_ids_by_type
                .get(what)
                .is_some_and(|want| !want.is_empty() && seen_can_ids.get(what).is_some_and(|s| s.len() >= want.len()));
            if all_ids_seen || have >= target {
                taken.insert(what.clone(), *quantity);
                false
            } else {
                true
            }
        });
        if remaining.is_empty() {
            let detail = if partial_taken {
                let left_behind: BTreeMap<String, f64> = total_in_can
                    .iter()
                    .filter_map(|(ty, &want)| {
                        let got = taken.get(ty).copied().unwrap_or(0.0);
                        let rem = (want - got).max(0.0);
                        (rem > ROUNDING).then(|| (ty.clone(), rem))
                    })
                    .collect();
                let live_free_m3 = crate::exec::dock::ship_holds(&cargo_reply).map(|live_holds| {
                    let names: Vec<&str> = if left_behind.is_empty() {
                        total_in_can.keys().map(String::as_str).collect()
                    } else {
                        left_behind.keys().map(String::as_str).collect()
                    };
                    live_holds
                        .iter()
                        .filter(|h| {
                            names.is_empty()
                                || names.iter().any(|ty| container_accepts_item(&h.raw, ty))
                        })
                        .map(|h| h.free_m3.max(0.0))
                        .reduce(f64::max)
                        .unwrap_or(0.0)
                });
                let reported_free_m3 = live_free_m3.map(|v| json!(v)).or(partial_free_m3);
                json!({
                    "ball_id": can_id.to_string(),
                    "partial": true,
                    "taken": taken,
                    "left_behind": left_behind,
                    "in_can": total_in_can,
                    "free_m3": reported_free_m3,
                })
            } else {
                json!({"ball_id": can_id.to_string(), "taken": taken})
            };
            ctx.options.log_decision("can_take", detail.clone());
            return Ok(detail);
        }
        ensure!(
            !cargo_full,
            "the hold is full; not or not all aboard from can {can_id}: {}",
            format_goods(&remaining)
        );
        if !partial_taken {
            if can_emptied_at.is_none() && attempt >= 4 && (attempt - 4) % 3 == 0 {
                match client.call("list_container", json!({"ball_id": can_id})).await {
                    Ok(resp) => {
                        if parse_stacks(&resp).is_ok_and(|s| s.is_empty()) {
                            can_emptied_at = Some(attempt);
                        }
                    }
                    Err(e) => {
                        let low = e.to_string().to_ascii_lowercase();
                        if low.contains("no object")
                            || low.contains("not found")
                            || low.contains("does not exist")
                            || low.contains("no container")
                        {
                            can_emptied_at = Some(attempt);
                        }
                    }
                }
            }
            if let Some(emptied_at) = can_emptied_at
                && attempt >= emptied_at + CAN_EMPTY_SETTLE_LOOKS
            {
                for (what, qty) in std::mem::take(&mut remaining) {
                    taken.insert(what, qty);
                }
                let detail = json!({
                    "ball_id": can_id.to_string(),
                    "taken": taken,
                    "can_emptied": true,
                });
                ctx.options.log_decision("can_take", detail.clone());
                return Ok(detail);
            }
        }
        if attempt + 1 < CAN_LOOKS {
            ctx.watch(client, &[], look, "waiting for looted cargo").await?;
        }
    }
    bail!(
        "cargo from can {can_id} not aboard after {CAN_LOOKS} looks: {}",
        format_goods(&remaining)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::RunOptions;
    use crate::step::CanAll;
    use crate::telemetry::LogSink;
    use gmind_client::{Kept, KeptGuard};
    use std::collections::HashSet;
    use std::sync::Mutex;

    const TRIBE_SELF: u64 = 10_001;
    const TRIBE_FRIEND: u64 = 10_002;
    const STRANGER: u64 = 99_999;

    type TestStack = (u64, String, f64);

    struct CanGame {
        hold: Vec<TestStack>,
        can: Vec<TestStack>,
        ships: Value,
        speed: f64,
        docked: bool,
        thrown: bool,
        extra_cans: Vec<(String, f64)>,
        delay_looks: usize,
        pending: Option<(usize, Vec<TestStack>)>,
        room_stacks: Option<usize>,
        next_split_id: u64,
        jettison_error: Option<String>,
        calls: Vec<(String, Value)>,
        kept: Mutex<Kept>,
    }

    impl Default for CanGame {
        fn default() -> Self {
            Self {
                hold: Vec::new(),
                can: Vec::new(),
                ships: json!({"ships": [
                    {"ball_id": "200", "npc": false, "pilot_id": TRIBE_FRIEND, "pilot_name": "Mate", "name": "Barge", "type_name": "Barge", "distance": 1_800.0, "speed": 0.0}
                ]}),
                speed: 0.0,
                docked: false,
                thrown: false,
                extra_cans: Vec::new(),
                delay_looks: 0,
                pending: None,
                room_stacks: None,
                next_split_id: 1_000,
                jettison_error: None,
                calls: Vec::new(),
                kept: Mutex::new(Kept::default()),
            }
        }
    }

    fn list_json(items: &[(u64, String, f64)]) -> Value {
        json!({"items": items.iter().map(|(id, name, qty)| {
            json!({"item_id": id, "type_name": name, "quantity": qty})
        }).collect::<Vec<_>>()})
    }

    impl GhostClient for CanGame {
        type Beside = Self;

        async fn beside(&self) -> Result<Self> {
            bail!("CanGame has one connection")
        }

        fn kept(&mut self) -> Option<KeptGuard<'_>> {
            Some(KeptGuard::Locked(self.kept.lock().unwrap()))
        }

        fn since_landing(&self) -> Option<Duration> {
            None
        }

        fn recent_events(&self, _name: &str, _within: Duration) -> Option<Vec<Value>> {
            None
        }

        fn set_harmless(&self, _ships: HashSet<String>) {}

        fn is_in_front(&self) -> Option<bool> {
            None
        }

        fn holds_lease(&self) -> bool {
            true
        }

        async fn try_claim(&mut self, _controller_id: &str, _ttl_seconds: u32) -> Result<Value> {
            Ok(json!({"claimed": true}))
        }

        async fn release(&mut self) -> Result<()> {
            Ok(())
        }

        async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
            self.calls.push((command.to_owned(), arguments.clone()));
            match command {
                "list_tribe_members" => Ok(json!({"members": [
                    {"character_id": TRIBE_SELF},
                    {"character_id": TRIBE_FRIEND}
                ]})),
                "get_ship_state" => Ok(json!({
                    "solar_system_id": 30_000_001,
                    "position": [1.0e9, 0.0, 0.0],
                    "velocity": [self.speed, 0.0, 0.0],
                    "speed": self.speed,
                    "max_speed": 200.0,
                    "docked": self.docked,
                    "in_space": !self.docked,
                })),
                "get_temperature" => Ok(json!({"external": 20.0, "hull": 20.0, "sunlit": false})),
                "get_vitals" => Ok(json!({"hull_hp": 5000.0, "hull_max": 5000.0, "hull_damage": 0.0, "capacitor": 500.0, "capacitor_max": 500.0})),
                "get_shell_status" => Ok(json!({"injuries": [], "total_points": 0, "corruption": 0.0})),
                "list_modules" | "list_abilities" => Ok(json!({"modules": []})),
                "get_flight_input" => Ok(json!({"throttle": 0.0})),
                "list_ships" => Ok(self.ships.clone()),
                "list_cargo" => Ok(list_json(&self.hold)),
                "list_container" => Ok(list_json(&self.can)),
                "list_nearby" => {
                    let mut objs: Vec<Value> = Vec::new();
                    if self.thrown {
                        for (id, dist) in &self.extra_cans {
                            objs.push(json!({"group_name": "Cargo Container", "ball_id": id, "distance": dist}));
                        }
                        objs.push(json!({"group_name": "Cargo Container", "ball_id": "777001", "distance": 250.0}));
                    }
                    Ok(json!({"objects": objs}))
                }
                "split_stack" => {
                    let item_id = arguments["item_id"].as_u64().unwrap();
                    let qty = arguments["quantity"].as_f64().unwrap();
                    let stack = self.hold.iter_mut().find(|s| s.0 == item_id).unwrap();
                    stack.2 -= qty;
                    let name = stack.1.clone();
                    self.next_split_id += 1;
                    let new_id = self.next_split_id;
                    self.hold.push((new_id, name, qty));
                    Ok(json!({"new_item_id": new_id}))
                }
                "jettison" => {
                    if let Some(msg) = self.jettison_error.take() {
                        return Err(anyhow::anyhow!(gmind_client::GameError::new(
                            -32000,
                            "game_error",
                            msg,
                        )));
                    }
                    let ids: Vec<u64> = arguments["item_ids"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_u64().unwrap())
                        .collect();
                    let (out, keep): (Vec<_>, Vec<_>) =
                        self.hold.drain(..).partition(|s| ids.contains(&s.0));
                    self.can = out;
                    self.hold = keep;
                    self.thrown = true;
                    Ok(json!({}))
                }
                "loot" => {
                    let take_n = self.room_stacks.unwrap_or(self.can.len()).min(self.can.len());
                    let taken: Vec<_> = self.can.drain(..take_n).collect();
                    self.pending = Some((self.delay_looks, taken));
                    Ok(json!({"pending": true, "cargo_full": !self.can.is_empty()}))
                }
                other => bail!("unexpected command in CanGame: {other}"),
            }
        }

        async fn wait_event(&mut self, _event_types: &[&str], timeout: Duration) -> Result<Option<Value>> {
            tokio::time::advance(timeout).await;
            if let Some((left, stacks)) = self.pending.take() {
                if left == 0 {
                    self.hold.extend(stacks);
                } else {
                    self.pending = Some((left - 1, stacks));
                }
            }
            Ok(None)
        }
    }

    fn test_options(log: Option<LogSink>) -> RunOptions {
        let mut opts = RunOptions::default();
        opts.limits.self_character_id = Some(TRIBE_SELF);
        opts.poll_interval = Duration::from_secs(1);
        opts.log = log;
        opts
    }

    #[tokio::test(start_paused = true)]
    async fn can_put_splits_exact_amounts_jettisons_and_logs_ball_id() {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("watch.ndjson");
        let sink = LogSink::spawn(&log_path, "test").unwrap();
        let opts = test_options(Some(sink));
        let mut ctx = ExecContext::new(0.0, &opts);
        let mut game = CanGame {
            hold: vec![
                (1, "Water".into(), 100.0),
                (2, "Water".into(), 60.0),
                (3, "Carbon".into(), 62.0),
                (4, "Silica".into(), 5.0),
            ],
            ..CanGame::default()
        };
        let items = BTreeMap::from([
            ("Water".into(), CanAmount::Quantity(130.0)),
            ("Carbon".into(), CanAmount::All(CanAll::All)),
        ]);
        let res = execute_can_put(&mut game, &items, true, None, &mut ctx).await.unwrap();
        drop(ctx);
        if let Some(sink) = opts.log.as_ref() {
            sink.flush();
        }
        drop(opts);
        assert_eq!(res["ball_id"], "777001");
        let sum = |stacks: &[(u64, String, f64)], name: &str| {
            stacks.iter().filter(|s| s.1 == name).map(|s| s.2).sum::<f64>()
        };
        assert!((sum(&game.can, "Water") - 130.0).abs() < 1e-6);
        assert!((sum(&game.can, "Carbon") - 62.0).abs() < 1e-6);
        assert!((sum(&game.hold, "Water") - 30.0).abs() < 1e-6);
        assert!((sum(&game.hold, "Silica") - 5.0).abs() < 1e-6);
        let logged = std::fs::read_to_string(&log_path).unwrap();
        assert!(logged.contains("\"name\":\"can_put\"") && logged.contains("777001"), "{logged}");
    }

    #[tokio::test(start_paused = true)]
    async fn can_put_refuses_stranger_alone_moving_or_short_cargo_without_splitting() {
        let opts = test_options(None);
        let items = BTreeMap::from([("Water".into(), CanAmount::Quantity(50.0))]);

        // 1. Stranger in view.
        let mut game = CanGame {
            hold: vec![(1, "Water".into(), 100.0)],
            ships: json!({"ships": [
                {"ball_id": "200", "npc": false, "pilot_id": TRIBE_FRIEND, "pilot_name": "Mate", "name": "Barge", "type_name": "Barge", "distance": 1_800.0, "speed": 0.0},
                {"ball_id": "300", "npc": false, "pilot_id": STRANGER, "pilot_name": "Scout", "name": "Scout", "type_name": "Scout", "distance": 80_000.0, "speed": 0.0},
            ]}),
            ..CanGame::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_can_put(&mut game, &items, true, None, &mut ctx).await.unwrap_err().to_string();
        assert!(err.contains("non-friend") && err.contains("Scout"), "{err}");
        assert!(!game.thrown);

        // 2. No friendly ship within 2.5 km when require_friend is true.
        let mut game = CanGame {
            hold: vec![(1, "Water".into(), 100.0)],
            ships: json!({"ships": [
                {"ball_id": "200", "npc": false, "pilot_id": TRIBE_FRIEND, "pilot_name": "Mate", "name": "Barge", "type_name": "Barge", "distance": 5_000.0, "speed": 0.0}
            ]}),
            ..CanGame::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_can_put(&mut game, &items, true, None, &mut ctx).await.unwrap_err().to_string();
        assert!(err.contains("no friendly ship within 2500 m"), "{err}");

        // 3. Ship moving (not at rest).
        let mut game = CanGame {
            hold: vec![(1, "Water".into(), 100.0)],
            speed: 12.0,
            ..CanGame::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_can_put(&mut game, &items, true, None, &mut ctx).await.unwrap_err().to_string();
        assert!(err.contains("at rest"), "{err}");

        // 4. Second item missing -> first item is NOT split!
        let two = BTreeMap::from([
            ("Water".into(), CanAmount::Quantity(50.0)),
            ("Carbon".into(), CanAmount::Quantity(10.0)),
        ]);
        let mut game = CanGame {
            hold: vec![(1, "Water".into(), 100.0)],
            ..CanGame::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);
        assert!(execute_can_put(&mut game, &two, true, None, &mut ctx).await.is_err());
        assert!(!game.calls.iter().any(|(c, _)| c == "split_stack" || c == "jettison"));

        // 5. Own ship in list_ships at 0 m must NOT satisfy require_friend.
        let mut game = CanGame {
            hold: vec![(1, "Water".into(), 100.0)],
            ships: json!({"ships": [
                {"ball_id": "100", "npc": false, "pilot_id": TRIBE_SELF, "pilot_name": "Self", "name": "Mine", "type_name": "Barge", "distance": 0.0, "speed": 0.0}
            ]}),
            ..CanGame::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_can_put(&mut game, &items, true, None, &mut ctx).await.unwrap_err().to_string();
        assert!(err.contains("no friendly ship within 2500 m"), "{err}");

        // 6. Distant unresolved/unpiloted ships beyond 100 km (e.g. 122 km and 189 km) cannot
        // reach a jettisoned can before our ship takes it, so they must NOT block can_put.
        let mut game = CanGame {
            hold: vec![(1, "Water".into(), 100.0)],
            ships: json!({"ships": [
                {"ball_id": "200", "npc": false, "pilot_id": TRIBE_FRIEND, "pilot_name": "Mate", "name": "Barge", "type_name": "Barge", "distance": 56.0, "speed": 0.0},
                {"ball_id": "301", "npc": false, "resolved": false, "pilot_id": null, "owner_id": null, "name": "", "type_name": "Assembly", "distance": 122_000.0, "speed": 0.0},
                {"ball_id": "302", "npc": false, "resolved": false, "pilot_id": null, "owner_id": null, "name": "", "type_name": "Assembly", "distance": 189_000.0, "speed": 0.0},
            ]}),
            ..CanGame::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);
        let res = execute_can_put(&mut game, &items, false, None, &mut ctx).await.unwrap();
        assert_eq!(res["ball_id"], "777001");

        // 7. New distant (>2.5 km) and farther in-range cans with smaller ball_ids are skipped in favor of nearest <=2.5 km.
        let mut game = CanGame {
            hold: vec![(1, "Water".into(), 100.0)],
            extra_cans: vec![("100001".into(), 15_000.0), ("100002".into(), 2_200.0)],
            ..CanGame::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);
        let res = execute_can_put(&mut game, &items, true, None, &mut ctx).await.unwrap();
        assert_eq!(res["ball_id"], "777001");
    }

    #[tokio::test(start_paused = true)]
    async fn can_take_waits_for_delayed_cargo_and_reports_cargo_full() {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("watch.ndjson");
        let opts = test_options(Some(LogSink::spawn(&log_path, "test").unwrap()));

        // 1. Delayed arrival (25 s): succeeds once stacks show in list_cargo.
        let mut game = CanGame {
            hold: vec![(1, "Water".into(), 20.0)],
            can: vec![(2, "Water".into(), 130.0), (3, "Carbon".into(), 62.0)],
            delay_looks: 25,
            ..CanGame::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);
        let res = execute_can_take(&mut game, Some("777001"), &mut ctx).await.unwrap();
        drop(ctx);
        if let Some(sink) = opts.log.as_ref() {
            sink.flush();
        }
        drop(opts);
        assert_eq!(res["ball_id"], "777001");
        assert_eq!(res["taken"]["Water"], 130.0);
        assert_eq!(res["taken"]["Carbon"], 62.0);
        let logged = std::fs::read_to_string(&log_path).unwrap();
        assert!(logged.contains("\"name\":\"can_take\"") && logged.contains("777001"), "{logged}");

        // 2. Cargo full: fails naming missing goods.
        let opts2 = test_options(None);
        let mut game = CanGame {
            can: vec![(2, "Water".into(), 130.0), (3, "Carbon".into(), 62.0)],
            room_stacks: Some(1),
            ..CanGame::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts2);
        let err = execute_can_take(&mut game, Some("777001"), &mut ctx).await.unwrap_err().to_string();
        assert!(err.contains("hold is full"), "{err}");
    }

    #[tokio::test(start_paused = true)]
    async fn can_take_takes_what_fits_or_fails_without_ever_jettisoning_cargo() {
        let seed_base = |client: &mut gmind_client::MockClient| {
            client.set_default("list_abilities", json!({"modules": []}));
            client.set_default("get_ship_state", json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0], "speed": 0.0}));
            client.set_default("get_temperature", json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}));
            client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
            client.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}));
            client.set_default("list_ships", json!({"ships": []}));
        };

        // 1. Single-unit item larger than free space with Organics in hold: must fail cleanly and
        //    never call jettison to make room.
        let mut too_big = gmind_client::MockClient::new();
        seed_base(&mut too_big);
        too_big.set_default(
            "list_container",
            json!({"items": [{"item_id": 501, "type_name": "Torch Ejector", "quantity": 1.0, "volume": 20.0}]}),
        );
        too_big.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "capacity": 100.0, "free": 10.0, "dedicated": false}],
                "items": [{"item_id": 701, "container_id": 1, "type_name": "Organics", "quantity": 54222.0, "volume": 50.0}]
            }),
        );
        let opts = test_options(None);
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_can_take(&mut too_big, Some("777001"), &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("nothing fit"), "expected hold full error, got: {err}");
        assert!(
            too_big.history().iter().all(|c| c.command != "jettison" && c.command != "loot"),
            "can_take must never jettison cargo or call full loot when container exceeds free space"
        );

        // 2. Divisible stack larger than free space with Organics in hold: must take only what
        //    fits via take_from_container, wait for arrival, and never jettison.
        let mut partial = gmind_client::MockClient::new();
        seed_base(&mut partial);
        partial.set_default(
            "list_container",
            json!({"items": [{"item_id": 502, "type_name": "Girder", "quantity": 20.0, "volume": 20.0}]}),
        );
        partial.push_reply(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "capacity": 100.0, "free": 10.0, "dedicated": false}],
                "items": [{"item_id": 701, "container_id": 1, "type_name": "Organics", "quantity": 54222.0, "volume": 50.0}]
            }),
        );
        partial.push_reply(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "capacity": 100.0, "free": 10.0, "dedicated": false}],
                "items": [{"item_id": 701, "container_id": 1, "type_name": "Organics", "quantity": 54222.0, "volume": 50.0}]
            }),
        );
        partial.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "capacity": 100.0, "free": 0.0, "dedicated": false}],
                "items": [
                    {"item_id": 701, "container_id": 1, "type_name": "Organics", "quantity": 54222.0, "volume": 50.0},
                    {"item_id": 902, "container_id": 1, "type_name": "Girder", "quantity": 10.0, "volume": 10.0}
                ]
            }),
        );
        partial.set_default("take_from_container", json!({"ok": true}));

        let opts2 = test_options(None);
        let mut ctx2 = ExecContext::new(0.0, &opts2);
        let res = execute_can_take(&mut partial, Some("777001"), &mut ctx2).await.unwrap();
        assert_eq!(res["ball_id"], "777001");
        assert_eq!(res["partial"], true);
        assert_eq!(res["taken"]["Girder"], 10.0);
        assert_eq!(res["left_behind"]["Girder"], 10.0);
        assert!(
            partial.history().iter().all(|c| c.command != "jettison" && c.command != "loot"),
            "can_take partial pickup must never jettison cargo"
        );
        let take_call = partial
            .history()
            .iter()
            .find(|c| c.command == "take_from_container")
            .expect("expected take_from_container");
        assert_eq!(take_call.arguments["quantity"], 10.0);
    }

    #[tokio::test(start_paused = true)]
    async fn can_take_splits_across_multiple_holds_and_names_accepting_holds_on_refusal() {
        let seed_base = |client: &mut gmind_client::MockClient| {
            client.set_default("list_abilities", json!({"modules": []}));
            client.set_default("get_ship_state", json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0], "speed": 0.0}));
            client.set_default("get_temperature", json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}));
            client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
            client.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}));
            client.set_default("list_ships", json!({"ships": []}));
        };

        // 1. Single stack of 4 x 40 m3 Ion Tubes split across two general holds (82.72 m3 + 85.0 m3):
        //    takes 2 + 2 = all 4 across both holds without calling loot or jettison.
        let mut split_full = gmind_client::MockClient::new();
        seed_base(&mut split_full);
        split_full.push_reply(
            "list_container",
            json!({"items": [{"item_id": 601, "type_name": "Ion Tube", "quantity": 4.0, "volume": 160.0}]}),
        );
        split_full.set_default(
            "list_container",
            json!({"items": [{"item_id": 601, "type_name": "Ion Tube", "quantity": 2.0, "volume": 80.0}]}),
        );
        split_full.push_reply(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 1, "name": "Cargo Hold #A", "capacity": 349.8, "free": 82.72, "dedicated": false},
                    {"container_id": 2, "name": "Cargo Hold #B", "capacity": 349.8, "free": 85.0, "dedicated": false}
                ],
                "items": []
            }),
        );
        split_full.set_default(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 1, "name": "Cargo Hold #A", "capacity": 349.8, "free": 2.72, "dedicated": false},
                    {"container_id": 2, "name": "Cargo Hold #B", "capacity": 349.8, "free": 5.0, "dedicated": false}
                ],
                "items": [
                    {"item_id": 801, "container_id": 1, "type_name": "Ion Tube", "quantity": 2.0, "volume": 80.0},
                    {"item_id": 802, "container_id": 2, "type_name": "Ion Tube", "quantity": 2.0, "volume": 80.0}
                ]
            }),
        );
        split_full.set_default("take_from_container", json!({"ok": true}));

        let opts = test_options(None);
        let mut ctx = ExecContext::new(0.0, &opts);
        let res = execute_can_take(&mut split_full, Some("777002"), &mut ctx).await.unwrap();
        assert_eq!(res["taken"]["Ion Tube"], 4.0);
        assert!(res.get("partial").is_none(), "full multi-hold take must not be flagged partial: {res}");
        let takes: Vec<f64> = split_full
            .history()
            .iter()
            .filter(|c| c.command == "take_from_container")
            .map(|c| c.arguments["quantity"].as_f64().unwrap())
            .collect();
        assert_eq!(takes, vec![2.0, 2.0]);
        assert!(split_full.history().iter().all(|c| c.command != "loot" && c.command != "jettison"));

        // 2. Partial multi-hold take: 3 of 4 Ion Tubes fit (2 in Hold #A 82.72 m3 + 1 in Hold #B 45 m3).
        let mut split_part = gmind_client::MockClient::new();
        seed_base(&mut split_part);
        split_part.push_reply(
            "list_container",
            json!({"items": [{"item_id": 602, "type_name": "Ion Tube", "quantity": 4.0, "volume": 160.0}]}),
        );
        split_part.set_default(
            "list_container",
            json!({"items": [{"item_id": 699, "type_name": "Ion Tube", "quantity": 2.0, "volume": 80.0}]}),
        );
        split_part.push_reply(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 1, "name": "Cargo Hold #A", "capacity": 349.8, "free": 82.72, "dedicated": false},
                    {"container_id": 2, "name": "Cargo Hold #B", "capacity": 349.8, "free": 45.0, "dedicated": false},
                    {"container_id": 3, "name": "Ore Hold #1", "capacity": 352.9, "free": 200.0, "dedicated": true}
                ],
                "items": []
            }),
        );
        split_part.set_default(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 1, "name": "Cargo Hold #A", "capacity": 349.8, "free": 2.72, "dedicated": false},
                    {"container_id": 2, "name": "Cargo Hold #B", "capacity": 349.8, "free": 5.0, "dedicated": false},
                    {"container_id": 3, "name": "Ore Hold #1", "capacity": 352.9, "free": 200.0, "dedicated": true}
                ],
                "items": [
                    {"item_id": 811, "container_id": 1, "type_name": "Ion Tube", "quantity": 2.0, "volume": 80.0},
                    {"item_id": 812, "container_id": 2, "type_name": "Ion Tube", "quantity": 1.0, "volume": 40.0}
                ]
            }),
        );
        split_part.set_default("take_from_container", json!({"ok": true}));

        let opts2 = test_options(None);
        let mut ctx2 = ExecContext::new(0.0, &opts2);
        let res2 = execute_can_take(&mut split_part, Some("777003"), &mut ctx2).await.unwrap();
        assert_eq!(res2["partial"], true);
        assert_eq!(res2["taken"]["Ion Tube"], 3.0);
        let takes2: Vec<(u64, f64)> = split_part
            .history()
            .iter()
            .filter(|c| c.command == "take_from_container")
            .map(|c| (c.arguments["item_id"].as_u64().unwrap(), c.arguments["quantity"].as_f64().unwrap()))
            .collect();
        assert_eq!(takes2, vec![(602, 2.0), (699, 1.0)], "second chunk should pick up renamed remainder item_id");

        // 3. Dedicated Ore Holds have 358.7 m3 free, but general holds only have 27.42 + 8.90 m3:
        //    0 Ion Tubes (40 m3 each) fit; error must name both accepting and non-accepting holds.
        let mut no_fit = gmind_client::MockClient::new();
        seed_base(&mut no_fit);
        no_fit.set_default(
            "list_container",
            json!({"items": [{"item_id": 603, "type_name": "Ion Tube", "quantity": 4.0, "volume": 160.0}]}),
        );
        no_fit.set_default(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 1, "name": "Cargo Hold #A", "capacity": 349.8, "free": 27.42, "dedicated": false},
                    {"container_id": 2, "name": "Cargo Hold #B", "capacity": 349.8, "free": 8.90, "dedicated": false},
                    {"container_id": 3, "name": "Ore Hold #1", "capacity": 352.9, "free": 182.90, "dedicated": true}
                ],
                "items": []
            }),
        );
        let opts3 = test_options(None);
        let mut ctx3 = ExecContext::new(0.0, &opts3);
        let err = execute_can_take(&mut no_fit, Some("777004"), &mut ctx3)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("Cargo Hold #A 27.42 m3"), "{err}");
        assert!(err.contains("Cargo Hold #B 8.90 m3"), "{err}");
        assert!(err.contains("non-accepting holds: Ore Hold #1 182.90 m3"), "{err}");

        // 4. Dedicated Ore Hold accepts Pyroxenite even when general hold is tiny (10 m3).
        let mut ore_take = gmind_client::MockClient::new();
        seed_base(&mut ore_take);
        ore_take.set_default(
            "list_container",
            json!({"items": [{"item_id": 604, "type_name": "Pyroxenite", "quantity": 150.0, "volume": 150.0, "unit": "kg"}]}),
        );
        ore_take.push_reply(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 1, "name": "Cargo Hold #A", "capacity": 349.8, "free": 10.0, "dedicated": false},
                    {"container_id": 2, "name": "Ore Hold #1", "capacity": 352.9, "free": 200.0, "dedicated": true}
                ],
                "items": []
            }),
        );
        ore_take.set_default(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 1, "name": "Cargo Hold #A", "capacity": 349.8, "free": 10.0, "dedicated": false},
                    {"container_id": 2, "name": "Ore Hold #1", "capacity": 352.9, "free": 50.0, "dedicated": true}
                ],
                "items": [{"item_id": 604, "container_id": 2, "type_name": "Pyroxenite", "quantity": 150.0, "volume": 150.0}]
            }),
        );
        ore_take.set_default("loot", json!({"cargo_full": false}));
        let opts4 = test_options(None);
        let mut ctx4 = ExecContext::new(0.0, &opts4);
        let res4 = execute_can_take(&mut ore_take, Some("777005"), &mut ctx4).await.unwrap();
        assert_eq!(res4["taken"]["Pyroxenite"], 150.0);
        assert!(ore_take.history().iter().any(|c| c.command == "loot"));
    }

    #[tokio::test(start_paused = true)]
    async fn can_put_waits_out_generic_stop_spamming_and_retries_jettison() {
        assert_eq!(
            crate::exec::dock::parse_stop_spamming_wait(
                "game_error (-32000): GenericStopSpamming: remainingTime 545112524"
            )
            .map(|d| d.as_secs_f64().round()),
            Some(55.0)
        );
        assert_eq!(crate::exec::dock::parse_stop_spamming_wait("cargo_full"), None);

        let mut game = CanGame {
            hold: vec![(42, "Water".into(), 10.0)],
            jettison_error: Some("GenericStopSpamming: remainingTime 545112524".into()),
            ..CanGame::default()
        };
        let opts = test_options(None);
        let mut ctx = ExecContext::new(0.0, &opts);
        let items = BTreeMap::from([("Water".to_owned(), CanAmount::All(crate::step::CanAll::All))]);
        let start = tokio::time::Instant::now();
        let res = execute_can_put(&mut game, &items, false, None, &mut ctx).await.unwrap();
        let elapsed_s = start.elapsed().as_secs_f64();
        assert_eq!(res["ball_id"], "777001");
        assert!((54.5..65.0).contains(&elapsed_s), "expected ~55 s rate-limit wait, got {elapsed_s:.1} s");
        let jettisons = game.calls.iter().filter(|(c, _)| c == "jettison").count();
        assert_eq!(jettisons, 2, "expected 1 refused + 1 retried jettison");
    }

    #[tokio::test(start_paused = true)]
    async fn can_put_prefers_roomy_hold_and_moves_over_capacity_stack_before_split_stack() {
        // 1. When two stacks exist, pick_stacks prefers splitting from the container with free space.
        let free = BTreeMap::from([(1u64, -0.42), (2u64, 220.0)]);
        let stacks = vec![
            CargoStack { id: 10, type_name: "Pyroxenite".into(), quantity: 25.0, container_id: Some(1), volume_m3: 25.0 },
            CargoStack { id: 11, type_name: "Pyroxenite".into(), quantity: 30.0, container_id: Some(2), volume_m3: 30.0 },
        ];
        let (whole, split) = pick_stacks(stacks, 18.0, &free);
        assert!(whole.is_empty());
        assert_eq!(split, Some((11, "Pyroxenite".into(), 18.0)));

        // 2. When the only stack sits in an over-capacity hold and split_stack fails with
        //    NotEnoughCargoSpace, can_put moves it to the roomy ore hold and retries split_stack.
        let mut client = gmind_client::MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default("get_ship_state", json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0], "speed": 0.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}));
        client.set_default("list_ships", json!({"ships": []}));
        let before_cargo = json!({
            "containers": [
                {"container_id": 1, "capacity": 100.0, "free": -0.416, "dedicated": false},
                {"container_id": 2, "capacity": 300.0, "free": 220.0, "dedicated": true}
            ],
            "items": [
                {"item_id": 901, "type_name": "Pyroxenite", "quantity": 25.0, "container_id": 1, "volume": 25.0}
            ]
        });
        client.push_reply("list_cargo", before_cargo.clone());
        client.push_reply("list_cargo", before_cargo);
        client.set_default(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 1, "capacity": 100.0, "free": 17.584, "dedicated": false},
                    {"container_id": 2, "capacity": 300.0, "free": 220.0, "dedicated": true}
                ],
                "items": [
                    {"item_id": 901, "type_name": "Pyroxenite", "quantity": 7.0, "container_id": 2, "volume": 7.0}
                ]
            }),
        );
        client.push_error(
            "split_stack",
            gmind_client::GameError::new(-32000, "game_error", "NotEnoughCargoSpace available -0.416"),
        );
        client.set_default("move_to_container", json!({"ok": true}));
        client.set_default("split_stack", json!({"new_item_id": 902}));
        client.set_default("jettison", json!({"issued": true}));
        client.push_reply("list_nearby", json!({"objects": []}));
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "888001", "group_name": "Cargo Container", "distance": 50.0}]}),
        );

        let opts = test_options(None);
        let mut ctx = ExecContext::new(0.0, &opts);
        let items = BTreeMap::from([("Pyroxenite".to_owned(), CanAmount::Quantity(18.0))]);
        let res = execute_can_put(&mut client, &items, false, None, &mut ctx).await.unwrap();
        assert_eq!(res["ball_id"], "888001");
        assert!(
            client.history().iter().any(|c| c.command == "move_to_container" && c.arguments["container_id"] == json!(2)),
            "expected move_to_container into roomy hold 2"
        );
        assert_eq!(client.history().iter().filter(|c| c.command == "split_stack").count(), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn can_put_paces_sixth_jettison_under_five_in_five_min_limit_and_can_take_fails_on_zero_partial() {
        let opts = test_options(None);
        for _ in 0..4 {
            record_jettison(&opts);
            assert!(jettison_pace_wait(&opts).is_none());
        }
        record_jettison(&opts);
        let wait = jettison_pace_wait(&opts).expect("6th jettison within 5 min must pace");
        assert!(wait > Duration::from_secs(300) && wait <= JETTISON_WINDOW, "{wait:?}");

        tokio::time::advance(JETTISON_WINDOW).await;
        assert!(jettison_pace_wait(&opts).is_none(), "window must clear after 305 s");

        let retry = crate::exec::dock::parse_stop_spamming_wait(
            "game_error (-32000): not_jettisoned (retry_after_s: 42.5)",
        )
        .expect("parse retry_after_s");
        assert!(retry >= Duration::from_secs(43) && retry <= Duration::from_secs(45), "{retry:?}");

        // can_take with partial=true and 0 items taken must fail instead of returning Ok.
        let mut client = gmind_client::MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default("get_ship_state", json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0], "speed": 0.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}));
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default(
            "list_container",
            json!({"items": [{"item_id": 501, "type_name": "Pyroxenite", "quantity": 20.0, "volume": 20.0}]}),
        );
        client.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "capacity": 100.0, "free": 0.2, "dedicated": false}],
                "items": []
            }),
        );
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_can_take(&mut client, Some("777002"), &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("nothing fit"), "{err}");
    }

    #[tokio::test(start_paused = true)]
    async fn can_take_completes_under_concurrent_craft_consumption_and_can_empty_settle() {
        let opts = test_options(None);

        // 1. Concurrent craft consumption case: hold starts with 205,154 kg Nickel-iron; can holds two stacks
        //    totaling 26,322 kg (item_ids 601, 602). While looting, a concurrent print job consumes
        //    19,722 kg of Nickel-iron, so total Nickel-iron only rises +6,600 kg (< 0.99 * 26,322),
        //    yet both looted item_ids 601 and 602 arrive in list_cargo on look 2.
        let mut client = gmind_client::MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default("get_ship_state", json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0], "speed": 0.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}));
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default(
            "list_container",
            json!({
                "items": [
                    {"item_id": 601, "type_name": "Nickel-iron", "quantity": 16_000.0, "volume": 2.0},
                    {"item_id": 602, "type_name": "Nickel-iron", "quantity": 10_322.0, "volume": 1.3},
                ]
            }),
        );
        // Before loot: 205,154 kg existing Nickel-iron.
        client.push_reply(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "capacity": 100.0, "free": 50.0, "dedicated": false}],
                "items": [{"item_id": 100, "type_name": "Nickel-iron", "quantity": 205_154.0, "volume": 25.0}]
            }),
        );
        client.set_default("loot", json!({"pending": true, "cargo_full": false}));
        // Poll 0: stacks not yet aboard.
        client.push_reply(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "capacity": 100.0, "free": 50.0, "dedicated": false}],
                "items": [{"item_id": 100, "type_name": "Nickel-iron", "quantity": 205_154.0, "volume": 25.0}]
            }),
        );
        // Poll 1: both can stacks (601, 602) arrived while print job reduced stack 100 by 19,722 kg.
        client.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "capacity": 100.0, "free": 49.0, "dedicated": false}],
                "items": [
                    {"item_id": 100, "type_name": "Nickel-iron", "quantity": 185_432.0, "volume": 23.0},
                    {"item_id": 601, "type_name": "Nickel-iron", "quantity": 16_000.0, "volume": 2.0},
                    {"item_id": 602, "type_name": "Nickel-iron", "quantity": 10_322.0, "volume": 1.3},
                ]
            }),
        );
        let mut ctx = ExecContext::new(0.0, &opts);
        let res = execute_can_take(&mut client, Some("777010"), &mut ctx).await.unwrap();
        assert_eq!(res["taken"]["Nickel-iron"], 26_322.0);
        assert!(res.get("can_emptied").is_none());
        let cargo_polls = client.history().iter().filter(|c| c.command == "list_cargo").count();
        assert_eq!(cargo_polls, 3, "before + 2 polls (exact item_id arrival)");

        // 2. Extreme concurrent-consumption case: server merges/consumes the incoming stack before
        //    any poll sees the item_id or net gain, and list_container reports the can is gone.
        let mut vanished = gmind_client::MockClient::new();
        vanished.set_default("list_abilities", json!({"modules": []}));
        vanished.set_default("get_ship_state", json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0], "speed": 0.0}));
        vanished.set_default("get_temperature", json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}));
        vanished.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        vanished.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}));
        vanished.set_default("list_ships", json!({"ships": []}));
        vanished.push_reply(
            "list_container",
            json!({"items": [{"item_id": 701, "type_name": "Nickel-iron", "quantity": 5_000.0, "volume": 0.6}]}),
        );
        vanished.set_default("list_container", json!({"items": []}));
        vanished.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "capacity": 100.0, "free": 50.0, "dedicated": false}],
                "items": [{"item_id": 100, "type_name": "Nickel-iron", "quantity": 200_000.0, "volume": 25.0}]
            }),
        );
        vanished.set_default("loot", json!({"pending": true, "cargo_full": false}));
        let mut ctx2 = ExecContext::new(0.0, &opts);
        let res2 = execute_can_take(&mut vanished, Some("777011"), &mut ctx2).await.unwrap();
        assert_eq!(res2["can_emptied"], true);
        assert_eq!(res2["taken"]["Nickel-iron"], 5_000.0);

        // 3. When the can STILL holds the items (loot silently dropped), can_take still fails after
        //    90 looks so the mission retries loot instead of claiming success.
        let mut stuck = gmind_client::MockClient::new();
        stuck.set_default("list_abilities", json!({"modules": []}));
        stuck.set_default("get_ship_state", json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0], "speed": 0.0}));
        stuck.set_default("get_temperature", json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}));
        stuck.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        stuck.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}));
        stuck.set_default("list_ships", json!({"ships": []}));
        stuck.set_default(
            "list_container",
            json!({"items": [{"item_id": 801, "type_name": "Nickel-iron", "quantity": 5_000.0, "volume": 0.6}]}),
        );
        stuck.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "capacity": 100.0, "free": 50.0, "dedicated": false}],
                "items": []
            }),
        );
        stuck.set_default("loot", json!({"pending": true, "cargo_full": false}));
        let mut ctx3 = ExecContext::new(0.0, &opts);
        let err3 = execute_can_take(&mut stuck, Some("777012"), &mut ctx3)
            .await
            .unwrap_err()
            .to_string();
        assert!(err3.contains("not aboard after"), "{err3}");
    }

    #[tokio::test]
    async fn can_take_and_can_put_refuse_when_only_dedicated_containers_reject_item() {
        // 1. can_take refuses before calling loot when aboard a hull with only a Fuel Bay and can holds a Crown.
        let mut take_client = gmind_client::MockClient::new();
        take_client.set_default("list_abilities", json!({"modules": []}));
        take_client.set_default("get_ship_state", json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0], "speed": 0.0}));
        take_client.set_default("get_temperature", json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}));
        take_client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        take_client.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}));
        take_client.set_default("list_ships", json!({"ships": []}));
        take_client.set_default(
            "list_container",
            json!({"items": [{"item_id": 901, "type_name": "Crown", "quantity": 1.0, "volume": 1.0}]}),
        );
        take_client.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "name": "Fuel Bay", "capacity": 200.0, "free": 180.0, "dedicated": true}],
                "items": []
            }),
        );
        let opts = crate::runner::RunOptions {
            poll_interval: Duration::ZERO,
            ..crate::runner::RunOptions::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_can_take(&mut take_client, Some("777020"), &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("no cargo container aboard accepts Crown"), "{err}");
        assert!(take_client.history().iter().all(|c| c.command != "loot"));

        // 2. can_put refuses BEFORE jettisoning when the sole nearby friendly peer only has a Fuel Bay in comms telemetry.
        struct PeerFuelBayOnly;
        impl crate::spar::Messenger for PeerFuelBayOnly {
            fn send<'a>(&'a self, _: &'a str, _: &'a str) -> crate::spar::Answer<'a, ()> {
                Box::pin(async { Ok(()) })
            }
            fn received<'a>(&'a self, _: &'a str, _: u64) -> crate::spar::Answer<'a, Vec<crate::spar::Received>> {
                Box::pin(async { Ok(Vec::new()) })
            }
            fn now_s(&self) -> f64 { 1_000.0 }
            fn peer_state<'a>(&'a self, peer: &'a str) -> crate::spar::Answer<'a, Option<crate::spar::PeerState>> {
                let matched = peer.eq_ignore_ascii_case("Wingmate");
                Box::pin(async move {
                    Ok(matched.then(|| crate::spar::PeerState {
                        cargo_containers: vec![json!({"container_id": 2, "name": "Fuel Bay", "dedicated": true, "free": 100.0})],
                        ..Default::default()
                    }))
                })
            }
        }
        let mut put_client = CanGame {
            hold: vec![(1, "Crown".into(), 1.0)],
            ships: json!({"ships": [{
                "ball_id": "wing-1",
                "name": "Wingmate",
                "pilot_name": "Wingmate",
                "pilot_id": TRIBE_FRIEND,
                "distance": 50.0,
                "npc": false,
                "iff": "tribe"
            }]}),
            ..CanGame::default()
        };
        let mut put_opts = test_options(None);
        put_opts.poll_interval = Duration::ZERO;
        put_opts.messenger = Some(std::sync::Arc::new(PeerFuelBayOnly));
        let mut put_ctx = ExecContext::new(0.0, &put_opts);
        let mut items = BTreeMap::new();
        items.insert("Crown".to_owned(), CanAmount::Quantity(1.0));
        let err_put = execute_can_put(&mut put_client, &items, true, None, &mut put_ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err_put.contains("has no cargo container that accepts"), "{err_put}");
        assert!(err_put.contains("Crown"), "{err_put}");
        assert!(put_client.calls.iter().all(|(cmd, _)| cmd != "jettison"));
    }

    #[tokio::test(start_paused = true)]
    async fn can_put_clear_m_overrides_stranger_distance_threshold() {
        let opts = test_options(None);
        let items = BTreeMap::from([("Hydrocarbons".into(), CanAmount::Quantity(100.0))]);

        // Parked non-friend hulls 50 km away with our friendly ship 2.2 km away:
        // default clear_m (100 km) refuses; explicit clear_m = 10 km succeeds.
        let make_game = |stranger_dist_m: f64| CanGame {
            hold: vec![(1, "Hydrocarbons".into(), 200.0)],
            ships: json!({"ships": [
                {"ball_id": "200", "npc": false, "pilot_id": TRIBE_FRIEND, "pilot_name": "Mate", "name": "Hauler", "type_name": "Assembly", "distance": 2_200.0, "speed": 0.0},
                {"ball_id": "300", "npc": false, "pilot_id": STRANGER, "pilot_name": "ParkedOne", "name": "ParkedOne", "type_name": "Assembly", "distance": stranger_dist_m, "speed": null},
            ]}),
            ..CanGame::default()
        };

        let mut g1 = make_game(50_000.0);
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_can_put(&mut g1, &items, true, None, &mut ctx).await.unwrap_err().to_string();
        assert!(err.contains("non-friend") && err.contains("ParkedOne"), "{err}");

        let mut g2 = make_game(50_000.0);
        let mut ctx = ExecContext::new(0.0, &opts);
        let ok = execute_can_put(&mut g2, &items, true, Some(10_000.0), &mut ctx).await.unwrap();
        assert_eq!(ok["ball_id"], "777001");

        // Stranger at 28 km (outside default 25 km survival clearance) is refused under
        // clear_m = 30 km, and allowed under clear_m = 0.
        let mut g3 = make_game(28_000.0);
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_can_put(&mut g3, &items, true, Some(30_000.0), &mut ctx).await.unwrap_err().to_string();
        assert!(err.contains("non-friend") && err.contains("ParkedOne"), "{err}");

        let mut g4 = make_game(28_000.0);
        let mut ctx = ExecContext::new(0.0, &opts);
        let ok = execute_can_put(&mut g4, &items, true, Some(0.0), &mut ctx).await.unwrap();
        assert_eq!(ok["ball_id"], "777001");

        // Negative clear_m fails validation.
        let bad = crate::step::Step::CanPut {
            items: items.clone(),
            require_friend: Some(true),
            clear_m: Some(-1.0),
        };
        assert!(bad.validate_can().is_err());
    }

    #[tokio::test(start_paused = true)]
    async fn can_put_verifies_items_left_cargo_and_reports_game_message_on_phantom_can() {
        use gmind_client::MockClient;

        let opts = test_options(None);
        let setup_common = |c: &mut MockClient| {
            c.set_default("get_ship_state", json!({"solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0, "max_speed": 100.0, "in_space": true, "docked": false}));
            c.set_default("get_temperature", json!({"external": 20.0, "internal": 40.0, "overheat_at": 500.0}));
            c.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 500.0, "capacitor_capacity": 500.0}));
            c.set_default("get_shell_status", json!({"injuries": [], "total_points": 0, "corruption": 0.0}));
            c.set_default("list_modules", json!({"modules": []}));
            c.set_default("list_abilities", json!({"modules": []}));
            c.set_default("get_flight_input", json!({"throttle": 0.0}));
            c.set_default("list_ships", json!({"ships": []}));
        };

        // 1. Phantom can: split_stack succeeds, jettison returns pending:true, a Cargo Container
        //    appears briefly on look 1 while the split stack remains in cargo, then the container
        //    vanishes on look 2 -> can_put fails with the game's message and never records ball_id.
        let mut phantom = MockClient::new();
        setup_common(&mut phantom);
        phantom.push_reply(
            "list_cargo",
            json!({"containers": [{"container_id": 1, "free": 5.0, "dedicated": false}], "items": [
                {"item_id": 101, "container_id": 1, "type_name": "Nickel-iron", "quantity": 541_206.0, "volume": 68.16}
            ]}),
        );
        phantom.set_default("split_stack", json!({"new_item_id": 102, "pending": true, "split": true}));
        phantom.set_default("jettison", json!({"issued": true, "item_id": 102, "pending": true}));
        phantom.push_reply("list_nearby", json!({"objects": []})); // before jettison
        phantom.push_reply(
            "list_nearby",
            json!({"objects": [{"group_name": "Cargo Container", "ball_id": "888001", "distance": 20.0}]}),
        );
        phantom.set_default("list_nearby", json!({"objects": []})); // container despawned
        // Stack 102 stays in cargo on every subsequent list_cargo call.
        phantom.set_default(
            "list_cargo",
            json!({"containers": [{"container_id": 1, "free": 5.0, "dedicated": false}], "items": [
                {"item_id": 101, "container_id": 1, "type_name": "Nickel-iron", "quantity": 291_206.0, "volume": 36.67},
                {"item_id": 102, "container_id": 1, "type_name": "Nickel-iron", "quantity": 250_000.0, "volume": 31.49},
            ]}),
        );
        phantom.set_default(
            "list_game_messages",
            json!({"messages": [{"time": 100.0, "kind": "notify", "text": "Not enough space in Cargo Container (27.5 m3 available, 31.5 m3 required)"}]}),
        );
        let items = BTreeMap::from([("Nickel-iron".into(), CanAmount::Quantity(250_000.0))]);
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_can_put(&mut phantom, &items, false, None, &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("can_put failed:"), "{err}");
        assert!(err.contains("888001") && err.contains("disappeared"), "{err}");
        assert!(err.contains("Nickel-iron"), "{err}");
        assert!(err.contains("Not enough space in Cargo Container"), "{err}");
        assert!(opts.last_can_ball_id.lock().unwrap().is_none());

        // 2. jettison Ok reply with non-empty not_jettisoned fails immediately.
        let mut refused = MockClient::new();
        setup_common(&mut refused);
        refused.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 201, "type_name": "Nickel-iron", "quantity": 1_000.0}]}),
        );
        refused.set_default("list_nearby", json!({"objects": []}));
        refused.set_default(
            "jettison",
            json!({"not_jettisoned": [{"item_id": 201, "reason": "too_large"}]}),
        );
        let items2 = BTreeMap::from([("Nickel-iron".into(), CanAmount::Quantity(1_000.0))]);
        let mut ctx2 = ExecContext::new(0.0, &opts);
        let err2 = execute_can_put(&mut refused, &items2, false, None, &mut ctx2)
            .await
            .unwrap_err()
            .to_string();
        assert!(err2.contains("can_put failed:") && err2.contains("not_jettisoned"), "{err2}");

        // 3. Delayed async jettison: stack is still in cargo on look 1, gone on look 2 while can
        //    remains -> succeeds cleanly once departure is confirmed.
        let mut delayed = MockClient::new();
        setup_common(&mut delayed);
        delayed.push_reply(
            "list_cargo",
            json!({"items": [{"item_id": 301, "type_name": "Structural Plate", "quantity": 14_000.0}]}),
        );
        delayed.push_reply("list_nearby", json!({"objects": []})); // before
        delayed.set_default("jettison", json!({"issued": true, "item_id": 301, "pending": true}));
        delayed.set_default(
            "list_nearby",
            json!({"objects": [{"group_name": "Cargo Container", "ball_id": "888002", "distance": 20.0}]}),
        );
        // Look 1: still in cargo; Look 2: gone.
        delayed.push_reply(
            "list_cargo",
            json!({"items": [{"item_id": 301, "type_name": "Structural Plate", "quantity": 14_000.0}]}),
        );
        delayed.set_default("list_cargo", json!({"items": []}));
        let items3 = BTreeMap::from([("Structural Plate".into(), CanAmount::Quantity(14_000.0))]);
        let mut ctx3 = ExecContext::new(0.0, &opts);
        let ok = execute_can_put(&mut delayed, &items3, false, None, &mut ctx3)
            .await
            .unwrap();
        assert_eq!(ok["ball_id"], json!("888002"));
    }

    #[tokio::test(start_paused = true)]
    async fn can_put_takes_all_when_within_one_unit_and_refuses_when_short_by_one_or_more() {
        // Shared comparison boundary checks.
        assert_eq!(resolve_hold_amount(12_142.0, 12_141.899), Some(12_141.899));
        assert_eq!(resolve_hold_amount(513.0, 512.0), None);
        assert_eq!(resolve_hold_amount(10.1, 9.1), None);
        assert_eq!(resolve_hold_amount(50.0, 100.0), Some(50.0));
        assert_eq!(resolve_hold_amount(1.0, 0.0), None);
        assert_eq!(resolve_hold_amount(1.0, 0.5), Some(0.5));
        assert_eq!(resolve_hold_amount(2.0, 1.0), None);

        let opts = test_options(None);

        // 1. 12,142 asked with 12,141.899 aboard puts 12,141.899 without splitting a stack.
        let mut game = CanGame {
            hold: vec![(1, "Tetrataenite".into(), 12_141.899)],
            ..CanGame::default()
        };
        let items = BTreeMap::from([("Tetrataenite".into(), CanAmount::Quantity(12_142.0))]);
        let mut ctx = ExecContext::new(0.0, &opts);
        let detail = execute_can_put(&mut game, &items, true, None, &mut ctx)
            .await
            .unwrap();
        assert_eq!(detail["ball_id"], json!("777001"));
        assert_eq!(detail["items"]["Tetrataenite"], json!(12_141.899));
        assert!(game.thrown);
        assert!(
            !game.calls.iter().any(|(c, _)| c == "split_stack"),
            "rounded-up full-hold can_put must not split a stack: {:?}",
            game.calls
        );
        assert!(game.hold.is_empty(), "all 12,141.899 should have left cargo");

        // 2. Multi-stack rounded-up total (6,000.0 + 6,141.899 = 12,141.899) puts all without split.
        let mut multi = CanGame {
            hold: vec![
                (1, "Tetrataenite".into(), 6_000.0),
                (2, "Tetrataenite".into(), 6_141.899),
            ],
            ..CanGame::default()
        };
        let mut ctx_m = ExecContext::new(0.0, &opts);
        let detail_m = execute_can_put(&mut multi, &items, true, None, &mut ctx_m)
            .await
            .unwrap();
        let placed_m = detail_m["items"]["Tetrataenite"].as_f64().unwrap();
        assert!((placed_m - 12_141.899).abs() < 1e-6, "placed_m={placed_m}");
        assert!(!multi.calls.iter().any(|(c, _)| c == "split_stack"));
        assert!(multi.hold.is_empty());

        // 3. 513 asked with 512 aboard is refused and nothing is split or thrown.
        let mut short = CanGame {
            hold: vec![(1, "Tetrataenite".into(), 512.0)],
            ..CanGame::default()
        };
        let short_items = BTreeMap::from([("Tetrataenite".into(), CanAmount::Quantity(513.0))]);
        let mut ctx_s = ExecContext::new(0.0, &opts);
        let err = execute_can_put(&mut short, &short_items, true, None, &mut ctx_s)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("only 512.000") && err.contains("not 513.000"), "{err}");
        assert!(!short.thrown);
        assert!(!short.calls.iter().any(|(c, _)| c == "split_stack" || c == "jettison"));
    }

    #[tokio::test(start_paused = true)]
    async fn can_put_waits_while_hold_keeps_draining_and_fails_once_stalled() {
        use gmind_client::MockClient;

        let opts = test_options(None);
        let setup_common = |c: &mut MockClient| {
            c.set_default("get_ship_state", json!({"solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0, "max_speed": 100.0, "in_space": true, "docked": false}));
            c.set_default("get_temperature", json!({"external": 20.0, "internal": 40.0, "overheat_at": 500.0}));
            c.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 500.0, "capacitor_capacity": 500.0}));
            c.set_default("get_shell_status", json!({"injuries": [], "total_points": 0, "corruption": 0.0}));
            c.set_default("list_modules", json!({"modules": []}));
            c.set_default("list_abilities", json!({"modules": []}));
            c.set_default("get_flight_input", json!({"throttle": 0.0}));
            c.set_default("list_ships", json!({"ships": []}));
            c.set_default("list_game_messages", json!({"messages": []}));
            c.set_default("jettison", json!({"issued": true, "pending": true}));
        };

        // 1. Hold takes 15 looks to empty with some goods leaving on each look -> ends as done.
        let mut draining = MockClient::new();
        setup_common(&mut draining);
        draining.push_reply(
            "list_cargo",
            json!({"items": [{"item_id": 401, "type_name": "Nickel-iron", "quantity": 15_000.0}]}),
        );
        draining.push_reply("list_nearby", json!({"objects": []})); // before jettison
        draining.set_default(
            "list_nearby",
            json!({"objects": [{"group_name": "Cargo Container", "ball_id": "888015", "distance": 20.0}]}),
        );
        for look in 1..15 {
            let left = 15_000.0 - (look as f64) * 1_000.0;
            draining.push_reply(
                "list_cargo",
                json!({"items": [{"item_id": 401, "type_name": "Nickel-iron", "quantity": left}]}),
            );
        }
        // Look 15: hold is empty.
        draining.set_default("list_cargo", json!({"items": []}));
        let items = BTreeMap::from([("Nickel-iron".into(), CanAmount::Quantity(15_000.0))]);
        let mut ctx = ExecContext::new(0.0, &opts);
        let ok = execute_can_put(&mut draining, &items, false, None, &mut ctx)
            .await
            .unwrap();
        assert_eq!(ok["ball_id"], json!("888015"));
        assert_eq!(ok["items"]["Nickel-iron"], json!(15_000.0));
        assert_eq!(opts.last_can_ball_id.lock().unwrap().as_deref(), Some("888015"));

        // 2. Partial drain then nothing moves anymore -> fails after stagnant looks and names what stayed.
        let opts_stall = test_options(None);
        let mut stalled = MockClient::new();
        setup_common(&mut stalled);
        stalled.push_reply(
            "list_cargo",
            json!({"items": [{"item_id": 402, "type_name": "Tetrataenite", "quantity": 10_000.0}]}),
        );
        stalled.push_reply("list_nearby", json!({"objects": []})); // before jettison
        stalled.set_default(
            "list_nearby",
            json!({"objects": [{"group_name": "Cargo Container", "ball_id": "888016", "distance": 20.0}]}),
        );
        // Drain on looks 1..=3, then stall permanently at 4,000.
        stalled.push_reply(
            "list_cargo",
            json!({"items": [{"item_id": 402, "type_name": "Tetrataenite", "quantity": 8_000.0}]}),
        );
        stalled.push_reply(
            "list_cargo",
            json!({"items": [{"item_id": 402, "type_name": "Tetrataenite", "quantity": 6_000.0}]}),
        );
        stalled.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 402, "type_name": "Tetrataenite", "quantity": 4_000.0}]}),
        );
        let items_stall = BTreeMap::from([("Tetrataenite".into(), CanAmount::Quantity(10_000.0))]);
        let mut ctx_s = ExecContext::new(0.0, &opts_stall);
        let err = execute_can_put(&mut stalled, &items_stall, false, None, &mut ctx_s)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("can_put failed:"), "{err}");
        assert!(err.contains("888016"), "{err}");
        assert!(err.contains("Tetrataenite") && err.contains("4000.000"), "{err}");
        assert!(opts_stall.last_can_ball_id.lock().unwrap().is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn can_take_continues_when_server_moves_less_than_requested_and_reports_live_free_m3() {
        use gmind_client::MockClient;

        let seed_base = |c: &mut MockClient| {
            c.set_default("list_abilities", json!({"modules": []}));
            c.set_default("get_ship_state", json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0], "speed": 0.0}));
            c.set_default("get_temperature", json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}));
            c.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
            c.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}));
            c.set_default("list_ships", json!({"ships": []}));
        };

        // 1. Hold has 5.25 m3 free, can holds 120,000 kg (12.0 m3) Nickel-iron (0.0001 m3/kg).
        //    Each take_from_container asks for the remaining free space (~5.25, ~4.25, ...), but
        //    the game only moves 10,000 kg (1.0 m3) per call until 0.25 m3 stays free (2,497.5 kg
        //    fits on call 6 -> 0.00025 m3 free). can_take must keep taking until the hold is
        //    genuinely full and report free_m3 matching list_cargo.
        let mut short_fill = MockClient::new();
        seed_base(&mut short_fill);
        // Initial list_container + 5 intermediate + final post-6th-call list_container.
        let mut can_kg = 120_000.0_f64;
        let mut hold_free = 5.25_f64;
        let mut aboard_kg = 0.0_f64;
        short_fill.push_reply(
            "list_container",
            json!({"items": [{"item_id": 701, "type_name": "Nickel-iron", "quantity": can_kg, "volume": can_kg * 0.0001, "unit": "kg"}]}),
        );
        short_fill.push_reply(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "name": "Cargo Hold #1", "capacity": 100.0, "free": hold_free, "dedicated": false}],
                "items": []
            }),
        );
        for step in 0..6 {
            let moved = if step < 5 { 10_000.0 } else { 2_490.0 };
            can_kg -= moved;
            aboard_kg += moved;
            hold_free = (5.25 - aboard_kg * 0.0001).max(0.0);
            short_fill.push_reply(
                "take_from_container",
                json!({"taken": [{"item_id": 800 + step, "type_name": "Nickel-iron", "quantity": moved}]}),
            );
            short_fill.push_reply(
                "list_cargo",
                json!({
                    "containers": [{"container_id": 1, "name": "Cargo Hold #1", "capacity": 100.0, "free": hold_free, "dedicated": false}],
                    "items": [{"item_id": 900, "container_id": 1, "type_name": "Nickel-iron", "quantity": aboard_kg, "volume": aboard_kg * 0.0001}]
                }),
            );
            short_fill.push_reply(
                "list_container",
                json!({"items": [{"item_id": 701, "type_name": "Nickel-iron", "quantity": can_kg, "volume": can_kg * 0.0001, "unit": "kg"}]}),
            );
        }
        // Final list_cargo read by execute_can_take's arrival verification loop.
        short_fill.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "name": "Cargo Hold #1", "capacity": 100.0, "free": hold_free, "dedicated": false}],
                "items": [{"item_id": 900, "container_id": 1, "type_name": "Nickel-iron", "quantity": aboard_kg, "volume": aboard_kg * 0.0001}]
            }),
        );
        let opts = test_options(None);
        let mut ctx = ExecContext::new(0.0, &opts);
        let res = execute_can_take(&mut short_fill, Some("777020"), &mut ctx).await.unwrap();
        let take_calls = short_fill
            .history()
            .iter()
            .filter(|c| c.command == "take_from_container")
            .count();
        assert_eq!(take_calls, 6, "must keep taking until hold is full, not stop after 1 short move");
        assert_eq!(res["partial"], true);
        assert!((res["taken"]["Nickel-iron"].as_f64().unwrap() - 52_490.0).abs() < 1e-3, "{res}");
        assert!((res["left_behind"]["Nickel-iron"].as_f64().unwrap() - 67_510.0).abs() < 1e-3, "{res}");
        assert!(
            (res["free_m3"].as_f64().unwrap() - hold_free).abs() < 1e-6,
            "free_m3 must match list_cargo ({hold_free}): {res}"
        );

        // 2. Delayed async pending takes (13 s delivery lag, taken=[] or delayed prior arrivals,
        //    both can-updates-immediately and can-updates-on-arrival):
        //    (a) multi-stack can with a small stack refused via Quantity prompt in between -> must
        //        skip only the refused stack without zeroing holds or retrying every hold, fill
        //        remaining room, and report accurate taken and live free_m3;
        //    (b) one 12 m3 stack split across two holds (5 m3 + 3 m3) -> takes 80,000 kg cleanly;
        //    (c) three 4 m3 stacks into one 9 m3 hold capped at 1 m3 per server move -> keeps
        //        going across passes until the hold is full (90,000 kg) with live free_m3 = 0.0.
        struct DelayedCanWorld {
            base: MockClient,
            can: Vec<(u64, String, f64, f64, String)>,
            holds: Vec<f64>,
            aboard: BTreeMap<String, f64>,
            pending: Vec<(tokio::time::Instant, usize, String, f64, f64, u64, String)>,
            lag: Duration,
            can_first: bool,
            refuse: Option<u64>,
            max_move_m3: f64,
            calls: usize,
            refused: usize,
            ordered: f64,
        }
        impl DelayedCanWorld {
            fn settle(&mut self) {
                let now = tokio::time::Instant::now();
                let (due, later): (Vec<_>, Vec<_>) =
                    std::mem::take(&mut self.pending).into_iter().partition(|p| p.0 <= now);
                self.pending = later;
                for (_, _, ty, q, _, _, _) in due {
                    *self.aboard.entry(ty).or_default() += q;
                }
            }
            fn cargo(&self) -> Value {
                let mut free = self.holds.clone();
                for p in &self.pending {
                    free[p.1] += p.4;
                }
                let containers: Vec<Value> = free
                    .iter()
                    .enumerate()
                    .map(|(i, &f)| {
                        json!({
                            "container_id": i + 1,
                            "name": format!("Cargo Hold #{}", i + 1),
                            "capacity": 100.0,
                            "free": f,
                            "dedicated": false,
                        })
                    })
                    .collect();
                let items: Vec<Value> = self
                    .aboard
                    .iter()
                    .enumerate()
                    .map(|(i, (ty, &q))| {
                        json!({
                            "item_id": 9000 + i as u64,
                            "container_id": 1,
                            "type_name": ty,
                            "quantity": q,
                            "volume": q * 0.0001,
                        })
                    })
                    .collect();
                json!({"containers": containers, "items": items})
            }
        }
        impl GhostClient for DelayedCanWorld {
            type Beside = MockClient;
            async fn call(&mut self, command: &str, args: Value) -> Result<Value> {
                tokio::time::sleep(Duration::from_millis(100)).await;
                self.settle();
                match command {
                    "list_cargo" => Ok(self.cargo()),
                    "list_container" => {
                        let mut shown = self.can.clone();
                        if !self.can_first {
                            for p in &self.pending {
                                if let Some(s) = shown.iter_mut().find(|s| s.0 == p.5) {
                                    s.2 += p.3;
                                    s.3 += p.4;
                                } else {
                                    shown.push((p.5, p.2.clone(), p.3, p.4, p.6.clone()));
                                }
                            }
                        }
                        let items: Vec<Value> = shown
                            .iter()
                            .map(|(id, ty, q, v, unit)| {
                                json!({"item_id": id, "type_name": ty, "quantity": q, "volume": v, "unit": unit})
                            })
                            .collect();
                        Ok(json!({"items": items}))
                    }
                    "take_from_container" => {
                        self.calls += 1;
                        let id = args["item_id"].as_u64().unwrap();
                        let want = args["quantity"].as_f64().unwrap();
                        if self.refuse == Some(id) {
                            self.refused += 1;
                            return Err(anyhow::anyhow!(
                                "game_error (-32000): The game refused it (CustomInfo): the game showed Quantity prompt refused for Ghost Protocol command (max 8.0); specify a quantity that fits."
                            ));
                        }
                        let Some(at) = self.can.iter().position(|s| s.0 == id) else {
                            self.refused += 1;
                            return Err(anyhow::anyhow!("item not found"));
                        };
                        let unit_vol = self.can[at].3 / self.can[at].2;
                        let q = want.min(self.can[at].2).min(self.max_move_m3 / unit_vol);
                        let Some(hold) = (0..self.holds.len())
                            .find(|&i| self.holds[i] + 1e-9 >= q * unit_vol)
                        else {
                            self.refused += 1;
                            return Err(anyhow::anyhow!("does_not_fit"));
                        };
                        self.holds[hold] -= q * unit_vol;
                        self.ordered += q;
                        let (ty, vol, unit) =
                            (self.can[at].1.clone(), q * unit_vol, self.can[at].4.clone());
                        if q + 1e-6 >= self.can[at].2 {
                            self.can.remove(at);
                        } else {
                            self.can[at].2 -= q;
                            self.can[at].3 -= vol;
                        }
                        self.pending.push((
                            tokio::time::Instant::now() + self.lag,
                            hold,
                            ty,
                            q,
                            vol,
                            id,
                            unit,
                        ));
                        let before = self.aboard.clone();
                        let mut shown = Vec::new();
                        for _ in 0..16 {
                            tokio::time::sleep(Duration::from_millis(250)).await;
                            self.settle();
                            shown = self
                                .aboard
                                .iter()
                                .filter_map(|(t, &qv)| {
                                    let d = qv - before.get(t).copied().unwrap_or(0.0);
                                    (d > 1e-9).then(|| json!({"type_name": t, "quantity": d}))
                                })
                                .collect();
                            if !shown.is_empty() {
                                break;
                            }
                        }
                        Ok(json!({"issued": true, "pending": true, "taken": shown}))
                    }
                    other => self.base.call(other, args).await,
                }
            }
            async fn beside(&self) -> Result<Self::Beside> {
                Err(anyhow::anyhow!("one connection"))
            }
            fn holds_lease(&self) -> bool {
                true
            }
            async fn try_claim(&mut self, _: &str, _: u32) -> Result<Value> {
                Ok(json!({"ok": true}))
            }
            async fn release(&mut self) -> Result<()> {
                Ok(())
            }
            async fn wait_event(&mut self, _: &[&str], timeout: Duration) -> Result<Option<Value>> {
                tokio::time::sleep(timeout).await;
                Ok(None)
            }
            fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
                None
            }
            fn since_landing(&self) -> Option<Duration> {
                None
            }
            fn recent_events(&self, _: &str, _: Duration) -> Option<Vec<Value>> {
                None
            }
            fn set_harmless(&self, _: std::collections::HashSet<String>) {}
            fn is_in_front(&self) -> Option<bool> {
                None
            }
        }

        for can_first in [true, false] {
            // (a) 13 s lag + refused small stack in between + multiple holds.
            let mut base_a = MockClient::new();
            seed_base(&mut base_a);
            let mut world_a = DelayedCanWorld {
                base: base_a,
                can: vec![
                    (710, "Nickel-iron".into(), 10_000.0, 1.0, "kg".into()),
                    (711, "Platinoids".into(), 8.0, 0.0005, "kg".into()),
                    (712, "Tetrataenite".into(), 20_000.0, 2.0, "kg".into()),
                    (713, "Nickel-iron".into(), 100_000.0, 10.0, "kg".into()),
                ],
                holds: vec![0.5, 6.0],
                aboard: BTreeMap::new(),
                pending: Vec::new(),
                lag: Duration::from_secs(13),
                can_first,
                refuse: Some(711),
                max_move_m3: f64::MAX,
                calls: 0,
                refused: 0,
                ordered: 0.0,
            };
            let opts_a = test_options(None);
            let mut ctx_a = ExecContext::new(0.0, &opts_a);
            let res_a = execute_can_take(&mut world_a, Some("777021"), &mut ctx_a).await.unwrap();
            assert_eq!(
                world_a.refused, 1,
                "Quantity prompt refusal must skip only the stack, not retry every hold (can_first={can_first})"
            );
            let taken_a: f64 = res_a["taken"]
                .as_object()
                .unwrap()
                .values()
                .filter_map(Value::as_f64)
                .sum();
            assert!(
                (taken_a - world_a.ordered).abs() < 1.0 && taken_a > 64_000.0,
                "can_first={can_first}: taken={taken_a} ordered={} res={res_a}",
                world_a.ordered
            );
            let max_left_a = world_a.holds.iter().copied().fold(0.0_f64, f64::max);
            assert!(
                (res_a["free_m3"].as_f64().unwrap() - max_left_a).abs() < 1e-3 && max_left_a < 0.02,
                "can_first={can_first}: free_m3 must match list_cargo ({max_left_a}): {res_a}"
            );

            // (b) One 12 m3 stack split across two holds (5 m3 + 3 m3) at 13 s lag.
            let mut base_b = MockClient::new();
            seed_base(&mut base_b);
            let mut world_b = DelayedCanWorld {
                base: base_b,
                can: vec![(720, "Nickel-iron".into(), 120_000.0, 12.0, "kg".into())],
                holds: vec![5.0, 3.0],
                aboard: BTreeMap::new(),
                pending: Vec::new(),
                lag: Duration::from_secs(13),
                can_first,
                refuse: None,
                max_move_m3: f64::MAX,
                calls: 0,
                refused: 0,
                ordered: 0.0,
            };
            let opts_b = test_options(None);
            let mut ctx_b = ExecContext::new(0.0, &opts_b);
            let res_b = execute_can_take(&mut world_b, Some("777022"), &mut ctx_b).await.unwrap();
            let taken_b = res_b["taken"]["Nickel-iron"].as_f64().unwrap();
            assert!(
                (taken_b - world_b.ordered).abs() < 1.0 && taken_b > 79_800.0,
                "can_first={can_first}: taken={taken_b} ordered={} res={res_b}",
                world_b.ordered
            );
            let max_left_b = world_b.holds.iter().copied().fold(0.0_f64, f64::max);
            assert!(
                (res_b["free_m3"].as_f64().unwrap() - max_left_b).abs() < 1e-3 && max_left_b < 0.02,
                "can_first={can_first}: free_m3 must match list_cargo ({max_left_b}): {res_b}"
            );

            // (c) Three 4 m3 stacks into one 9 m3 hold, capped at 1 m3 per move, 13 s lag.
            let mut base_c = MockClient::new();
            seed_base(&mut base_c);
            let mut world_c = DelayedCanWorld {
                base: base_c,
                can: vec![
                    (730, "Nickel-iron".into(), 40_000.0, 4.0, "kg".into()),
                    (731, "Copper".into(), 40_000.0, 4.0, "kg".into()),
                    (732, "Tetrataenite".into(), 40_000.0, 4.0, "kg".into()),
                ],
                holds: vec![9.0],
                aboard: BTreeMap::new(),
                pending: Vec::new(),
                lag: Duration::from_secs(13),
                can_first,
                refuse: None,
                max_move_m3: 1.0,
                calls: 0,
                refused: 0,
                ordered: 0.0,
            };
            let opts_c = test_options(None);
            let mut ctx_c = ExecContext::new(0.0, &opts_c);
            let res_c = execute_can_take(&mut world_c, Some("777023"), &mut ctx_c).await.unwrap();
            let taken_c: f64 = res_c["taken"]
                .as_object()
                .unwrap()
                .values()
                .filter_map(Value::as_f64)
                .sum();
            assert!(
                (taken_c - world_c.ordered).abs() < 1.0 && taken_c > 89_800.0,
                "can_first={can_first}: taken={taken_c} ordered={} res={res_c}",
                world_c.ordered
            );
            assert!(
                res_c["free_m3"].as_f64().unwrap() < 0.02,
                "can_first={can_first}: hold must fill to <0.02 m3 free: {res_c}"
            );

            // (d) Short moves (1 m3 per call) emptying an entire 3 m3 can across two 2.5 m3 holds.
            let mut base_d = MockClient::new();
            seed_base(&mut base_d);
            let mut world_d = DelayedCanWorld {
                base: base_d,
                can: vec![(740, "Nickel-iron".into(), 30_000.0, 3.0, "kg".into())],
                holds: vec![2.5, 2.5],
                aboard: BTreeMap::new(),
                pending: Vec::new(),
                lag: Duration::from_secs(13),
                can_first,
                refuse: None,
                max_move_m3: 1.0,
                calls: 0,
                refused: 0,
                ordered: 0.0,
            };
            let opts_d = test_options(None);
            let mut ctx_d = ExecContext::new(0.0, &opts_d);
            let res_d = execute_can_take(&mut world_d, Some("777024"), &mut ctx_d).await.unwrap();
            assert!(
                res_d.get("partial").is_none(),
                "can_first={can_first}: emptied can must not be flagged partial: {res_d}"
            );
            assert!(
                (res_d["taken"]["Nickel-iron"].as_f64().unwrap() - 30_000.0).abs() < 1.0,
                "can_first={can_first}: expected all 30,000 kg taken: {res_d}"
            );
        }

        // 3. Discrete items (5.0 m3 each) with 12.51 m3 free where server moves 1 per call even
        //    when asked for 2: takes 2 across 2 calls and reports free_m3 = 2.51 (from list_cargo),
        //    not 0.0.
        let mut discrete = MockClient::new();
        seed_base(&mut discrete);
        discrete.push_reply(
            "list_container",
            json!({"items": [{"item_id": 703, "type_name": "Girder", "quantity": 10.0, "volume": 50.0}]}),
        );
        discrete.push_reply(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "name": "Cargo Hold #A", "capacity": 100.0, "free": 12.51, "dedicated": false}],
                "items": []
            }),
        );
        discrete.push_reply(
            "take_from_container",
            json!({"taken": [{"item_id": 910, "type_name": "Girder", "quantity": 1.0}]}),
        );
        discrete.push_reply(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "name": "Cargo Hold #A", "capacity": 100.0, "free": 7.51, "dedicated": false}],
                "items": [{"item_id": 910, "container_id": 1, "type_name": "Girder", "quantity": 1.0, "volume": 5.0}]
            }),
        );
        discrete.push_reply(
            "list_container",
            json!({"items": [{"item_id": 703, "type_name": "Girder", "quantity": 9.0, "volume": 45.0}]}),
        );
        discrete.push_reply(
            "take_from_container",
            json!({"taken": [{"item_id": 911, "type_name": "Girder", "quantity": 1.0}]}),
        );
        discrete.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "name": "Cargo Hold #A", "capacity": 100.0, "free": 2.51, "dedicated": false}],
                "items": [{"item_id": 910, "container_id": 1, "type_name": "Girder", "quantity": 2.0, "volume": 10.0}]
            }),
        );
        discrete.set_default(
            "list_container",
            json!({"items": [{"item_id": 703, "type_name": "Girder", "quantity": 8.0, "volume": 40.0}]}),
        );
        let opts3 = test_options(None);
        let mut ctx3 = ExecContext::new(0.0, &opts3);
        let res3 = execute_can_take(&mut discrete, Some("777022"), &mut ctx3).await.unwrap();
        let take_calls3 = discrete
            .history()
            .iter()
            .filter(|c| c.command == "take_from_container")
            .count();
        assert_eq!(take_calls3, 2);
        assert_eq!(res3["partial"], true);
        assert_eq!(res3["taken"]["Girder"], 2.0);
        assert_eq!(res3["left_behind"]["Girder"], 8.0);
        assert!(
            (res3["free_m3"].as_f64().unwrap() - 2.51).abs() < 1e-6,
            "free_m3 must match list_cargo (2.51): {res3}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn can_put_batches_many_single_items_and_handles_late_or_repeated_orders() {
        struct BatchCanGame {
            hold: Vec<(u64, u64, String, f64)>, // (item_id, container_id, type_name, qty)
            cans: Vec<(String, Vec<TestStack>)>,
            reuse_same_can: bool,
            late_timeout_once: bool,
            not_jettisoned_once: bool,
            partial_move_once: Option<usize>,
            next_can_num: u64,
            calls: Vec<(String, Value)>,
            kept: Mutex<Kept>,
        }

        impl BatchCanGame {
            fn with_287_items(reuse_same_can: bool) -> Self {
                let mut hold = Vec::with_capacity(287);
                let mut next_id = 10_000u64;
                for (name, count) in [
                    ("Docking Clamp", 63usize),
                    ("Thruster", 134),
                    ("Leap Booster", 70),
                    ("Leap", 20),
                ] {
                    for i in 0..count {
                        let cid = 1 + (i as u64 % 5);
                        hold.push((next_id, cid, name.to_owned(), 1.0));
                        next_id += 1;
                    }
                }
                Self {
                    hold,
                    cans: Vec::new(),
                    reuse_same_can,
                    late_timeout_once: false,
                    not_jettisoned_once: false,
                    partial_move_once: None,
                    next_can_num: 900_001,
                    calls: Vec::new(),
                    kept: Mutex::new(Kept::default()),
                }
            }
        }

        impl GhostClient for BatchCanGame {
            type Beside = Self;
            async fn beside(&self) -> Result<Self> {
                bail!("BatchCanGame has one connection")
            }
            fn kept(&mut self) -> Option<KeptGuard<'_>> {
                Some(KeptGuard::Locked(self.kept.lock().unwrap()))
            }
            fn since_landing(&self) -> Option<Duration> {
                None
            }
            fn recent_events(&self, _name: &str, _within: Duration) -> Option<Vec<Value>> {
                None
            }
            fn set_harmless(&self, _ships: HashSet<String>) {}
            fn is_in_front(&self) -> Option<bool> {
                None
            }
            fn holds_lease(&self) -> bool {
                true
            }
            async fn try_claim(&mut self, _controller_id: &str, _ttl_seconds: u32) -> Result<Value> {
                Ok(json!({"claimed": true}))
            }
            async fn release(&mut self) -> Result<()> {
                Ok(())
            }
            async fn wait_event(&mut self, _names: &[&str], timeout: Duration) -> Result<Option<Value>> {
                tokio::time::advance(timeout).await;
                Ok(None)
            }
            async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
                self.calls.push((command.to_owned(), arguments.clone()));
                match command {
                    "list_tribe_members" => Ok(json!({"members": [
                        {"character_id": TRIBE_SELF},
                        {"character_id": TRIBE_FRIEND}
                    ]})),
                    "get_ship_state" => Ok(json!({
                        "solar_system_id": 30_000_001,
                        "position": [1.0e9, 0.0, 0.0],
                        "velocity": [0.0, 0.0, 0.0],
                        "speed": 0.0,
                        "max_speed": 200.0,
                        "docked": false,
                        "in_space": true,
                    })),
                    "get_temperature" => Ok(json!({"external": 20.0, "internal": 40.0, "overheat_at": 500.0})),
                    "get_vitals" => Ok(json!({"hull_hp": 5000.0, "hull_damage": 0.0, "capacitor": 500.0, "capacitor_capacity": 500.0})),
                    "get_shell_status" => Ok(json!({"injuries": [], "total_points": 0, "corruption": 0.0})),
                    "list_modules" | "list_abilities" => Ok(json!({"modules": []})),
                    "get_flight_input" => Ok(json!({"throttle": 0.0})),
                    "list_ships" => Ok(json!({"ships": [
                        {"ball_id": "200", "npc": false, "pilot_id": TRIBE_FRIEND, "pilot_name": "Mate", "name": "Barge", "type_name": "Barge", "distance": 1_800.0, "speed": 0.0}
                    ]})),
                    "stack_all" => Ok(json!({"stacked": false})),
                    "list_cargo" => Ok(json!({"items": self.hold.iter().map(|(id, cid, name, qty)| {
                        json!({"item_id": id, "container_id": cid, "type_name": name, "quantity": qty})
                    }).collect::<Vec<_>>()})),
                    "list_nearby" => Ok(json!({"objects": self.cans.iter().enumerate().map(|(idx, (id, _))| {
                        json!({"group_name": "Cargo Container", "ball_id": id, "distance": 150.0 + idx as f64 * 10.0})
                    }).collect::<Vec<_>>()})),
                    "list_container" => {
                        let Some(bid_num) = arguments["ball_id"].as_u64() else {
                            return Err(anyhow::anyhow!(gmind_client::GameError::new(
                                -32602,
                                "invalid_params",
                                "Invalid argument 'ball_id': expected integer",
                            )));
                        };
                        let bid = bid_num.to_string();
                        let items = self
                            .cans
                            .iter()
                            .find(|(id, _)| *id == bid)
                            .map(|(_, s)| s.as_slice())
                            .unwrap_or(&[]);
                        Ok(list_json(items))
                    }
                    "jettison" => {
                        let ids: Vec<u64> = arguments["item_ids"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|v| v.as_u64().unwrap())
                            .collect();
                        if ids.len() > MAX_JETTISON_ITEMS {
                            return Err(anyhow::anyhow!(gmind_client::GameError::new(
                                -32602,
                                "invalid_params",
                                "Invalid argument 'item_ids': max_items",
                            )));
                        }
                        if ids.iter().any(|id| !self.hold.iter().any(|s| s.0 == *id)) {
                            return Err(anyhow::anyhow!(gmind_client::GameError::new(
                                -32000,
                                "unknown_item",
                                "Not in your cargo",
                            )));
                        }
                        let move_ids: HashSet<u64> = match self.partial_move_once.take() {
                            Some(n) => ids.iter().copied().take(n).collect(),
                            None => ids.iter().copied().collect(),
                        };
                        let (out, keep): (Vec<_>, Vec<_>) =
                            self.hold.drain(..).partition(|s| move_ids.contains(&s.0));
                        self.hold = keep;
                        let moved: Vec<(u64, String, f64)> =
                            out.into_iter().map(|(id, _, name, qty)| (id, name, qty)).collect();
                        if !moved.is_empty() {
                            if self.reuse_same_can && let Some((_, existing)) = self.cans.last_mut() {
                                existing.extend(moved);
                            } else {
                                let id = self.next_can_num.to_string();
                                self.next_can_num += 1;
                                self.cans.push((id, moved));
                            }
                        }
                        if self.not_jettisoned_once {
                            self.not_jettisoned_once = false;
                            return Err(anyhow::anyhow!(gmind_client::GameError::new(
                                -32000,
                                "not_jettisoned",
                                "not_jettisoned (retry_after_s: 60)",
                            )));
                        }
                        if self.late_timeout_once {
                            self.late_timeout_once = false;
                            bail!("request timed out waiting for jettison reply");
                        }
                        Ok(json!({"issued": true}))
                    }
                    "list_game_messages" => Ok(json!({"messages": []})),
                    other => bail!("unexpected command in BatchCanGame: {other}"),
                }
            }
        }

        let four_items = BTreeMap::from([
            ("Docking Clamp".into(), CanAmount::Quantity(63.0)),
            ("Thruster".into(), CanAmount::Quantity(134.0)),
            ("Leap Booster".into(), CanAmount::Quantity(70.0)),
            ("Leap".into(), CanAmount::Quantity(20.0)),
        ]);

        // 1. 287 single items of 4 types spread across 5 holds go out in 2 valid jettison calls
        //    (<= 200 each) into 2 cans whose ball_ids are both named and logged.
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("watch.ndjson");
        let opts = test_options(Some(LogSink::spawn(&log_path, "test").unwrap()));
        let mut game = BatchCanGame::with_287_items(false);
        let mut ctx = ExecContext::new(0.0, &opts);
        let res = execute_can_put(&mut game, &four_items, true, None, &mut ctx)
            .await
            .expect("287 single items must batch cleanly");
        drop(ctx);
        if let Some(sink) = opts.log.as_ref() {
            sink.flush();
        }
        assert!(game.hold.is_empty(), "all 287 items must leave cargo");
        let jettison_calls: Vec<usize> = game
            .calls
            .iter()
            .filter(|(c, _)| c == "jettison")
            .map(|(_, a)| a["item_ids"].as_array().unwrap().len())
            .collect();
        assert_eq!(jettison_calls, vec![200, 87]);
        assert_eq!(res["ball_id"], json!("900001"));
        assert_eq!(res["ball_ids"], json!(["900001", "900002"]));
        assert_eq!(res["items"]["Docking Clamp"], json!(63.0));
        assert_eq!(res["items"]["Thruster"], json!(134.0));
        assert_eq!(res["items"]["Leap Booster"], json!(70.0));
        assert_eq!(res["items"]["Leap"], json!(20.0));
        let logged = std::fs::read_to_string(&log_path).unwrap();
        assert!(logged.contains("900001") && logged.contains("900002"), "{logged}");

        // 1b. Repeating the same 287-item can_put when all goods are already in those 2 cans
        //     and none are left aboard ends done with both ball_ids without another jettison.
        let calls_before = game.calls.iter().filter(|(c, _)| c == "jettison").count();
        let mut ctx_rep = ExecContext::new(0.0, &opts);
        let rep = execute_can_put(&mut game, &four_items, true, None, &mut ctx_rep)
            .await
            .expect("repeated 287-item can_put must succeed from nearby cans");
        assert_eq!(rep["ball_ids"], json!(["900001", "900002"]));
        assert_eq!(
            game.calls.iter().filter(|(c, _)| c == "jettison").count(),
            calls_before,
            "repeated can_put must not issue another jettison"
        );

        // 2. When the game allows subsequent batches into the same can, all 287 items end in
        //    that single ball_id.
        let opts_same = test_options(None);
        let mut same_can = BatchCanGame::with_287_items(true);
        let mut ctx_same = ExecContext::new(0.0, &opts_same);
        let res_same = execute_can_put(&mut same_can, &four_items, true, None, &mut ctx_same)
            .await
            .expect("same-can multi-batch must succeed");
        assert_eq!(res_same["ball_id"], json!("900001"));
        assert!(res_same.get("ball_ids").is_none());
        assert!(same_can.hold.is_empty());

        // 3. 70 Leap Boosters whose jettison answer times out (late answer) after the game
        //    already put them into a can ends done with the ball_id (no retry jettison).
        let opts_late = test_options(None);
        let mut late_game = BatchCanGame {
            hold: (1..=70)
                .map(|i| (20_000 + i, 1 + (i % 4), "Leap Booster".to_owned(), 1.0))
                .collect(),
            cans: Vec::new(),
            reuse_same_can: false,
            late_timeout_once: true,
            not_jettisoned_once: false,
            partial_move_once: None,
            next_can_num: 910_001,
            calls: Vec::new(),
            kept: Mutex::new(Kept::default()),
        };
        let boosters_70 = BTreeMap::from([("Leap Booster".into(), CanAmount::Quantity(70.0))]);
        let mut ctx_late = ExecContext::new(0.0, &opts_late);
        let res_late = execute_can_put(&mut late_game, &boosters_70, true, None, &mut ctx_late)
            .await
            .expect("late jettison answer whose goods reached the can must end done");
        assert_eq!(res_late["ball_id"], json!("910001"));
        assert_eq!(res_late["items"]["Leap Booster"], json!(70.0));
        assert_eq!(
            late_game.calls.iter().filter(|(c, _)| c == "jettison").count(),
            1
        );

        // 4. Repeated can_put (both Quantity(70) and All) when all 70 Leap Boosters are already
        //    in can 910001 and none are left aboard ends done with ball_id 910001.
        let mut ctx_rep_qty = ExecContext::new(0.0, &opts_late);
        let rep_qty = execute_can_put(&mut late_game, &boosters_70, true, None, &mut ctx_rep_qty)
            .await
            .expect("repeated quantity can_put must end done with ball_id");
        assert_eq!(rep_qty["ball_id"], json!("910001"));
        let boosters_all = BTreeMap::from([("Leap Booster".into(), CanAmount::All(CanAll::All))]);
        let mut ctx_rep_all = ExecContext::new(0.0, &opts_late);
        let rep_all = execute_can_put(&mut late_game, &boosters_all, true, None, &mut ctx_rep_all)
            .await
            .expect("repeated all can_put must end done with ball_id");
        assert_eq!(rep_all["ball_id"], json!("910001"));
        assert_eq!(rep_all["items"]["Leap Booster"], json!(70.0));
        assert_eq!(
            late_game.calls.iter().filter(|(c, _)| c == "jettison").count(),
            1,
            "neither repeat may jettison again"
        );

        // 5. Missing cargo when nearby can holds different/insufficient goods still fails with
        //    the normal missing-cargo error.
        let wrong_item = BTreeMap::from([("Thruster".into(), CanAmount::Quantity(10.0))]);
        let mut ctx_wrong = ExecContext::new(0.0, &opts_late);
        let err_wrong = execute_can_put(&mut late_game, &wrong_item, true, None, &mut ctx_wrong)
            .await
            .unwrap_err()
            .to_string();
        assert!(err_wrong.contains("no \"Thruster\" in cargo"), "{err_wrong}");

        // 6. Late-settling `not_jettisoned (retry_after_s: 60)` on 70 Leap Boosters where the
        //    server already finished moving the items into a new can ends done immediately
        //    without sleeping 60 s or retrying jettison (which would hit `unknown_item`).
        let opts_nj = test_options(None);
        let mut nj_game = BatchCanGame {
            hold: (1..=70)
                .map(|i| (30_000 + i, 1 + (i % 4), "Leap Booster".to_owned(), 1.0))
                .collect(),
            cans: vec![("880001".into(), vec![(1, "Old Scrap".into(), 1.0)])],
            reuse_same_can: false,
            late_timeout_once: false,
            not_jettisoned_once: true,
            partial_move_once: None,
            next_can_num: 920_001,
            calls: Vec::new(),
            kept: Mutex::new(Kept::default()),
        };
        let t_nj = tokio::time::Instant::now();
        let mut ctx_nj = ExecContext::new(0.0, &opts_nj);
        let res_nj = execute_can_put(&mut nj_game, &boosters_70, true, None, &mut ctx_nj)
            .await
            .expect("late-settling not_jettisoned must finish with the new can");
        assert_eq!(res_nj["ball_id"], json!("920001"));
        assert_eq!(res_nj["items"]["Leap Booster"], json!(70.0));
        assert_eq!(
            nj_game.calls.iter().filter(|(c, _)| c == "jettison").count(),
            1,
            "must not re-jettison already-moved items"
        );
        assert!(
            t_nj.elapsed() < Duration::from_secs(10),
            "must not sleep 60 s when items already left cargo: {:?}",
            t_nj.elapsed()
        );

        // 6b. Partial-drain `not_jettisoned (retry_after_s: 60)`: 40 of 70 leave cargo into a
        //     new can while 30 remain -> waits out retry_after_s, keeps `before` intact, and
        //     retries ONLY the 30 item_ids still in cargo (avoiding `unknown_item`), naming both
        //     created cans.
        let opts_part = test_options(None);
        let mut part_game = BatchCanGame {
            hold: (1..=70)
                .map(|i| (40_000 + i, 1 + (i % 4), "Leap Booster".to_owned(), 1.0))
                .collect(),
            cans: vec![("880002".into(), vec![(2, "Old Scrap".into(), 1.0)])],
            reuse_same_can: false,
            late_timeout_once: false,
            not_jettisoned_once: true,
            partial_move_once: Some(40),
            next_can_num: 930_001,
            calls: Vec::new(),
            kept: Mutex::new(Kept::default()),
        };
        let mut ctx_part = ExecContext::new(0.0, &opts_part);
        let res_part = execute_can_put(&mut part_game, &boosters_70, true, None, &mut ctx_part)
            .await
            .expect("partial-drain not_jettisoned must retry only remaining ids");
        assert!(part_game.hold.is_empty(), "all 70 items must leave cargo");
        let part_lens: Vec<usize> = part_game
            .calls
            .iter()
            .filter(|(c, _)| c == "jettison")
            .map(|(_, a)| a["item_ids"].as_array().unwrap().len())
            .collect();
        assert_eq!(part_lens, vec![70, 30]);
        assert_eq!(res_part["ball_id"], json!("930001"));
        assert_eq!(res_part["ball_ids"], json!(["930001", "930002"]));

        // 7. A fresh can_put (no prior jettison in progress) parked next to a pre-existing Cargo
        //    Container holding 70 Leap Boosters must NOT match that unrelated old can when cargo
        //    is missing or short, and must leave `last_can_ball_id` unset.
        let pre_existing = || {
            vec![(
                "890001".to_owned(),
                (1..=70)
                    .map(|i| (50_000 + i, "Leap Booster".to_owned(), 1.0))
                    .collect(),
            )]
        };
        let opts_fresh_missing = test_options(None);
        let mut fresh_missing = BatchCanGame {
            hold: Vec::new(),
            cans: pre_existing(),
            reuse_same_can: false,
            late_timeout_once: false,
            not_jettisoned_once: false,
            partial_move_once: None,
            next_can_num: 940_001,
            calls: Vec::new(),
            kept: Mutex::new(Kept::default()),
        };
        let mut ctx_fm = ExecContext::new(0.0, &opts_fresh_missing);
        let err_fm = execute_can_put(&mut fresh_missing, &boosters_70, true, None, &mut ctx_fm)
            .await
            .unwrap_err()
            .to_string();
        assert!(err_fm.contains("no \"Leap Booster\" in cargo"), "{err_fm}");
        assert!(
            opts_fresh_missing.last_can_ball_id.lock().unwrap().is_none(),
            "fresh missing-cargo refusal must not set last_can_ball_id"
        );

        let opts_fresh_short = test_options(None);
        let mut fresh_short = BatchCanGame {
            hold: (1..=10)
                .map(|i| (60_000 + i, 1, "Leap Booster".to_owned(), 1.0))
                .collect(),
            cans: pre_existing(),
            reuse_same_can: false,
            late_timeout_once: false,
            not_jettisoned_once: false,
            partial_move_once: None,
            next_can_num: 950_001,
            calls: Vec::new(),
            kept: Mutex::new(Kept::default()),
        };
        let mut ctx_fs = ExecContext::new(0.0, &opts_fresh_short);
        let err_fs = execute_can_put(&mut fresh_short, &boosters_70, true, None, &mut ctx_fs)
            .await
            .unwrap_err()
            .to_string();
        assert!(err_fs.contains("only 10.000 \"Leap Booster\" in cargo, not 70.000"), "{err_fs}");
        assert!(
            opts_fresh_short.last_can_ball_id.lock().unwrap().is_none(),
            "fresh short-cargo refusal must not set last_can_ball_id"
        );
    }
}
