//! Fits modules from the hold onto the ship, and none that the generator cannot feed.
//!
//! A module that draws more than the generator has left trips the main breaker as it comes online, and then
//! everything is down, the Leap included. A hot hull lowers what the generator gives.

use crate::exec::ExecContext;
use crate::exec::flight::{break_cloak, ensure_uncloaked, is_cloak_refusal};
use crate::exec::pace::{Patience, Trend, up_to};
use crate::resolve::{find_cargo_item, resolve_module, resolve_module_for_online};
use crate::step::{ExteriorSpot, InteriorSpot, ModuleTarget};
use anyhow::{Context, Result, bail};
use gmind_client::{GameError, GhostClient, HullSince};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::time::Duration;

/// How many looks in a row may find no more power than before until a wait for it is over.
const LOOKS_WITHOUT_GAIN: usize = 10;
/// Maximum retries when a fit RPC returns `"busy: A change is already waiting"`.
const FIT_BUSY_RETRIES: usize = 6;
/// Maximum `list_modules` confirmation polls after a fit change before timing out.
const FIT_CONFIRM_POLLS: usize = 8;
/// Confirmation polls after `uninstall_module` (at up to 1 s per poll, matching `creche::take_off`'s
/// 15 s window for server commit latency).
const UNINSTALL_CONFIRM_POLLS: usize = 15;

// Bounded short retries (<=500ms) while waiting for the server to commit module fit/online changes.
#[allow(clippy::disallowed_methods)]
async fn fit_delay(delay: Duration) {
    tokio::time::sleep(delay).await;
}

fn is_fit_busy(err: &anyhow::Error) -> bool {
    let msg = format!("{err:#}").to_ascii_lowercase();
    msg.contains("change is already waiting") || msg.contains("already waiting")
}

/// Waits until the modules are as `check` wants them, and returns whether they came to be.
async fn wait_for_module_change(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
    check: impl Fn(&[Value]) -> bool,
) -> bool {
    let delay = ctx.options.poll_interval.min(Duration::from_millis(250));
    for _ in 0..FIT_CONFIRM_POLLS {
        let Ok(mods) = modules(client).await else { return false };
        if check(&mods) {
            return true;
        }
        fit_delay(delay).await;
    }
    false
}

/// Waits up to `UNINSTALL_CONFIRM_POLLS` polls (at up to 1 s each) for `check` to hold on
/// `list_modules`, tolerating transient `list_modules` errors within the window.
async fn wait_for_uninstall_confirm(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
    check: impl Fn(&[Value]) -> bool,
) -> bool {
    let delay = ctx.options.poll_interval.min(Duration::from_secs(1));
    for attempt in 0..UNINSTALL_CONFIRM_POLLS {
        if let Ok(mods) = modules(client).await
            && check(&mods)
        {
            return true;
        }
        if attempt + 1 < UNINSTALL_CONFIRM_POLLS && !delay.is_zero() {
            fit_delay(delay).await;
        }
    }
    false
}

/// The ship's Sections. After a detach these are the ones last listed, less those that left: the game takes long over a
/// new list then. The outer error ends the step, and the inner one is the answer of the game.
async fn sections(client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<Result<Vec<Value>>> {
    let kept = client.kept().filter(|kept| kept.hull == HullSince::Cut).map(|kept| kept.sections.clone());
    if let Some(sections) = kept.filter(|sections| !sections.is_empty()) {
        return Ok(Ok(sections));
    }
    ctx.list_sections(client, "waiting for the list of Sections", |_| true).await
}

fn section_ids(sections: &[Value]) -> Vec<u64> {
    sections.iter().filter_map(|section| parse_u64_id(&section["section_id"])).collect()
}

/// The ids of the Sections that came to the ship with the order just given, or why they are not known. They are the ones
/// that are not among those from `before` it.
async fn sections_that_came(
    client: &mut impl GhostClient,
    before: Result<Vec<Value>>,
    ctx: &mut ExecContext<'_>,
) -> Result<(Vec<u64>, Option<String>)> {
    let unknown = |why: String| Ok((Vec::new(), Some(why)));
    let before = match before {
        Ok(listed) => section_ids(&listed),
        Err(err) => return unknown(format!("the Sections from before are not known: {err:#}")),
    };
    if before.is_empty() {
        return unknown("the Sections from before are not known: list_sections told of none".to_owned());
    }
    let new = |listed: &[Value]| {
        let mut ids = section_ids(listed);
        ids.retain(|id| !before.contains(id));
        ids.sort_unstable();
        ids
    };
    match ctx.list_sections(client, "waiting for the new Sections", |listed| !new(listed).is_empty()).await? {
        Ok(listed) => Ok((new(&listed), None)),
        Err(err) => unknown(format!("{err:#}")),
    }
}

/// Calls a fitting or section RPC with busy-change retries and one cloak-break retry.
async fn call_with_fit_retry(
    client: &mut impl GhostClient,
    command: &str,
    order: Value,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let started = tokio::time::Instant::now();
    let delay = ctx.options.poll_interval.min(Duration::from_millis(500));
    for attempt in 0..=FIT_BUSY_RETRIES {
        match client.call(command, order.clone()).await {
            Ok(res) => return Ok(res),
            Err(err) if is_fit_busy(&err) && attempt < FIT_BUSY_RETRIES => {
                fit_delay(delay).await;
            }
            Err(err)
                if is_cloak_refusal(
                    client,
                    Some(&format!("{err:#}")),
                    started.elapsed().min(Duration::from_secs(12)),
                )
                .is_some()
                    && break_cloak(client, ctx, &format!("{command} refused while cloaked")).await? =>
            {
                return client.call(command, order).await;
            }
            Err(err) => return Err(err),
        }
    }
    unreachable!("fit retry loop always returns")
}

fn count_fitted_type(mods: &[Value], module_type: &str) -> usize {
    mods.iter()
        .filter(|m| {
            m["type_name"]
                .as_str()
                .or_else(|| m["name"].as_str())
                .is_some_and(|n| n.eq_ignore_ascii_case(module_type))
        })
        .count()
}

/// The modules on the ship.
pub async fn modules(client: &mut impl GhostClient) -> Result<Vec<Value>> {
    let listed = client.call("list_modules", json!({})).await?;
    Ok(listed["modules"].as_array().cloned().unwrap_or_default())
}

/// How many MW the generator lacks to feed an item of the hold or a module of the ship as well, with the words
/// for it, or `None` when it has enough. The load that the game reports is no measure for this, because it
/// counts the charging of the capacitor, which takes only what is left over.
pub async fn missing_power(client: &mut impl GhostClient, item_id: &Value) -> Result<Option<(f64, String)>> {
    let asks = [("show_info", json!({"item_id": item_id})), ("get_vitals", json!({})), ("list_modules", json!({}))];
    let mut replies = client.call_batch(&asks).await?.into_iter();
    let mut reply = || replies.next().context("missing power reading")?;
    let (info, vitals, fitted) = (reply()?, reply()?, reply()?);

    let mut rows = info["attributes"].as_array().into_iter().flatten();
    let usage = rows.find(|row| row["name"] == "Powergrid Usage");
    let (Some(usage), Some(output)) = (usage, vitals["power_output"].as_f64()) else {
        return Ok(None);
    };
    // For an item the game gives no number, only the text.
    let needs = usage["value"].as_str().and_then(|text| text.strip_suffix(" MW")?.parse::<f64>().ok());
    let needs = needs.with_context(|| format!("no MW in {usage}"))?;
    let online = fitted["modules"].as_array().into_iter().flatten().filter(|module| module["online"] == true);
    let used: f64 = online.filter_map(|module| module["power_draw"].as_f64()).sum();
    let missing = used + needs - output;
    // Without power there is nothing to trip.
    if output <= 0.0 || missing <= 0.0 {
        return Ok(None);
    }
    let name = info["title"].as_str().unwrap_or("the module");
    let why = format!("\"{name}\" needs {needs:.2} MW, and {used:.2} of the generator's {output:.2} MW are in use");
    Ok(Some((missing, why)))
}

async fn check_power(client: &mut impl GhostClient, item_id: &Value) -> Result<()> {
    match Box::pin(missing_power(client, item_id)).await? {
        Some((_, why)) => bail!(why),
        None => Ok(()),
    }
}

/// Waits until the generator can feed an item of the hold or a module of the ship as well, for as long as it
/// gives more and more because the hull cools down. Otherwise fails with the numbers.
async fn wait_for_power(
    client: &mut impl GhostClient,
    item_id: &Value,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let poll = ctx.options.poll_interval;
    let (mut least, mut patience, mut trend) = (f64::INFINITY, Patience::new(0, poll), Trend::default());
    while let Some((missing, why)) = Box::pin(missing_power(client, item_id)).await? {
        if least.is_infinite()
            && let Some(sink) = &ctx.options.log
        {
            sink.write("decision", "waits_for_power", json!({"reason": why}));
        }
        if missing < least {
            (least, patience) = (missing, Patience::new(LOOKS_WITHOUT_GAIN, poll));
        }
        let look = trend.due(missing, poll);
        if !patience.lasts(look) {
            bail!(why);
        }
        Box::pin(ctx.watch(client, &[], look, "waiting for the generator to give more")).await?;
    }
    Ok(())
}

/// Executes `Step::LoadCharge`: loads a charge (e.g. `"M-Lens"` or `"Synthetic Mining Lens"`)
/// into every fitted module matching `module` that currently has no charge (or all matching
/// modules when `only_empty` is `false`).
pub async fn execute_load_charge(
    client: &mut impl GhostClient,
    module: &str,
    charge: Option<&str>,
    charges: &[String],
    only_empty: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let want_mod = module.trim();
    if want_mod.is_empty() {
        bail!("load_charge requires a non-empty module type name");
    }
    let mut wanted: Vec<String> = Vec::new();
    if let Some(c) = charge.map(str::trim).filter(|s| !s.is_empty()) {
        wanted.push(c.to_owned());
    }
    for c in charges {
        let trimmed = c.trim();
        if !trimmed.is_empty() && !wanted.iter().any(|w| w.eq_ignore_ascii_case(trimmed)) {
            wanted.push(trimmed.to_owned());
        }
    }

    let mods_val = client.call("list_modules", json!({})).await?;
    let needle = want_mod.to_ascii_lowercase();
    let matching: Vec<(String, String)> = mods_val["modules"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| {
            let tname = m["type_name"].as_str()?;
            let id = m["module_id"]
                .as_str()
                .map(str::to_owned)
                .or_else(|| m["module_id"].as_u64().map(|n| n.to_string()))
                .or_else(|| m["id"].as_str().map(str::to_owned))
                .or_else(|| m["id"].as_u64().map(|n| n.to_string()))?;
            let tl = tname.to_ascii_lowercase();
            if tl == needle || tl.contains(&needle) {
                Some((id, tname.to_owned()))
            } else {
                None
            }
        })
        .collect();
    if matching.is_empty() {
        bail!("load_charge: no fitted module matching \"{want_mod}\"");
    }

    let delay = ctx.options.poll_interval.min(Duration::from_millis(500));
    let mut loaded_list: Vec<Value> = Vec::new();
    let mut skipped_list: Vec<Value> = Vec::new();
    for (module_id, type_name) in matching {
        let listed = client.call("list_charges", json!({"module_id": &module_id})).await?;
        let current = listed.get("loaded").filter(|v| !v.is_null());
        if only_empty && current.is_some() {
            skipped_list.push(json!({
                "module_id": module_id,
                "module": type_name,
                "loaded": current.and_then(|c| c["type_name"].as_str()).unwrap_or("loaded"),
            }));
            continue;
        }
        let available = listed["available"].as_array().cloned().unwrap_or_default();
        let chosen = if wanted.is_empty() {
            available.first().cloned()
        } else {
            wanted.iter().find_map(|w| {
                let wl = w.to_ascii_lowercase();
                available.iter().find(|a| {
                    a["type_name"]
                        .as_str()
                        .is_some_and(|n| {
                            let nl = n.to_ascii_lowercase();
                            nl == wl || nl.contains(&wl)
                        })
                }).cloned()
            })
        };
        let Some(chosen) = chosen else {
            let want_desc = if wanted.is_empty() {
                "any compatible charge".to_owned()
            } else {
                wanted.join(" or ")
            };
            bail!("load_charge: no {want_desc} available in cargo for {type_name} ({module_id})");
        };
        let Some(type_id) = chosen["type_id"].as_u64() else {
            bail!("load_charge: available charge missing numeric type_id: {chosen}");
        };
        let charge_name = chosen["type_name"].as_str().unwrap_or("charge").to_owned();
        let order = json!({"module_id": &module_id, "type_id": type_id});
        for attempt in 0..=FIT_BUSY_RETRIES {
            match client.call("load_charge", order.clone()).await {
                Ok(_) => break,
                Err(err) if is_fit_busy(&err) && attempt < FIT_BUSY_RETRIES => {
                    fit_delay(delay).await;
                }
                Err(err) => return Err(err),
            }
        }
        loaded_list.push(json!({
            "module_id": module_id,
            "module": type_name,
            "charge": charge_name,
            "type_id": type_id,
        }));
    }
    Ok(json!({
        "module": want_mod,
        "loaded": loaded_list,
        "skipped": skipped_list,
    }))
}

/// Executes `Step::SetModuleOnline`.
pub async fn execute_set_module_online(
    client: &mut impl GhostClient,
    module: &ModuleTarget,
    online: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    ensure_uncloaked(client, ctx, "set_module_online").await?;
    let resolved = resolve_module_for_online(client, module, online).await?;
    if online && !resolved.online {
        wait_for_power(client, &resolved.module_id, ctx).await?;
    }
    let order = json!({"module_id": resolved.module_id, "online": online});
    let started = tokio::time::Instant::now();
    let delay = ctx.options.poll_interval.min(Duration::from_millis(500));
    let mut result = Value::Null;
    for attempt in 0..=FIT_BUSY_RETRIES {
        match client.call("set_module_online", order.clone()).await {
            Ok(res) => {
                result = res;
                break;
            }
            Err(err) if is_fit_busy(&err) && attempt < FIT_BUSY_RETRIES => {
                fit_delay(delay).await;
            }
            Err(err)
                if is_cloak_refusal(
                    client,
                    Some(&format!("{err:#}")),
                    started.elapsed().min(Duration::from_secs(12)),
                )
                .is_some()
                    && break_cloak(client, ctx, "set_module_online refused while cloaked").await? =>
            {
                result = client.call("set_module_online", order.clone()).await?;
                break;
            }
            Err(err) => return Err(err),
        }
    }
    if resolved.online != online {
        wait_for_module_change(client, ctx, |mods| {
            mods.iter()
                .find(|m| m["module_id"] == resolved.module_id)
                .is_some_and(|m| m["online"] == online)
        })
        .await;
    }
    if online {
        ctx.options.gun_power.note_manual_online();
    } else {
        ctx.options.gun_power.note(std::slice::from_ref(&resolved.module_id), false);
    }
    Ok(json!({"module": resolved.type_name, "online": online, "result": result}))
}

/// Executes `Step::RenameShip`. A ship that has the name already is left alone.
pub async fn execute_rename_ship(client: &mut impl GhostClient, name: &str) -> Result<Value> {
    let ship = client.call("get_ship_state", json!({})).await?;
    if ship["ship_name"].as_str() != Some(name) {
        client.call("rename_ship", json!({"name": name})).await?;
    }
    Ok(json!({"name": name}))
}

/// Executes `Step::Install` from cargo or directly from a finished printer/assembler job via negative `module_id`.
pub async fn execute_install(
    client: &mut impl GhostClient,
    module_type: Option<&str>,
    from_module: Option<&ModuleTarget>,
    section_id: Option<u64>,
    want_spot: Option<&InteriorSpot>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    ensure_uncloaked(client, ctx, "install").await?;
    let direct = from_module.is_some();
    let item_id = match from_module {
        Some(builder) => {
            let resolved = resolve_module(client, builder).await?;
            let builder_id = resolved
                .module_id
                .as_i64()
                .context("builder module_id must be an integer for direct install")?;
            json!(-builder_id)
        }
        None => {
            let wanted = module_type
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .context("install step requires type or from_module")?;
            let id = in_the_hold(client, wanted).await?;
            wait_for_power(client, &id, ctx).await?;
            id
        }
    };
    let label = module_type
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .unwrap_or("finished job output");
    let target_section = want_spot.map(|s| s.section_id).or(section_id);
    let before_count = modules(client)
        .await
        .ok()
        .map(|m| (m.len(), module_type.map(|t| count_fitted_type(&m, t))));
    let started = tokio::time::Instant::now();
    let delay = ctx.options.poll_interval.min(Duration::from_millis(500));
    let mut fitted = None;
    for attempt in 0..=FIT_BUSY_RETRIES {
        match fit_inside_at(client, &item_id, target_section, want_spot, !direct).await {
            Ok(res) => {
                fitted = res;
                break;
            }
            Err(err) if is_fit_busy(&err) && attempt < FIT_BUSY_RETRIES => {
                fit_delay(delay).await;
            }
            Err(err)
                if is_cloak_refusal(
                    client,
                    Some(&format!("{err:#}")),
                    started.elapsed().min(Duration::from_secs(12)),
                )
                .is_some()
                    && break_cloak(client, ctx, "install refused while cloaked").await? =>
            {
                fitted = fit_inside_at(client, &item_id, target_section, want_spot, !direct).await?;
                break;
            }
            Err(err) => return Err(err),
        }
    }
    let (spot, result) = fitted.with_context(|| match want_spot {
        Some(want) => format!(
            "requested interior fit spot (section_id={}, level={}, x={}, y={}, rotation={:?}) is not among the game's listed fit spots for \"{label}\"",
            want.section_id, want.level, want.x, want.y, want.rotation
        ),
        None => format!("no interior fit spot available for \"{label}\""),
    })?;
    if let Some((before_total, before_typed)) = before_count {
        wait_for_module_change(client, ctx, |mods| {
            mods.len() > before_total
                || before_typed.is_some_and(|n| module_type.is_some_and(|t| count_fitted_type(mods, t) > n))
                || (!direct && mods.iter().any(|m| m["module_id"] == item_id))
        })
        .await;
    }
    Ok(json!({"type": module_type, "item_id": item_id, "spot": spot, "result": result}))
}

/// Canonical exterior Leap booster type names.
pub const LEAP_BOOSTER: &str = "Leap Booster";
pub const LEAP_TWIN_BOOSTER: &str = "Leap Twin Booster";
/// Maximum `(section_id, facing)` attempts when searching for an aft-aligned exterior spot.
const MAX_AFT_ATTEMPTS: usize = 24;
/// Canonical facing sweep order used as a deterministic tie-breaker when searching aft spots.
const AFT_SWEEP_ORDER: [&str; 6] = ["up", "down", "x-", "x+", "y-", "y+"];

/// Section-scoped facing key (`(section_id, lowercase facing)`).
///
/// Exterior facing labels (`"y-"`, `"x+"`, etc.) are section-local, so two sections merged at
/// different orientations do not share the same ship-aft direction under the same label.
pub type SectionFacing = (Option<u64>, String);

/// True when `name` is an exterior propulsion module whose exhaust must face ship-aft.
pub fn is_aft_constrained_name(name: &str) -> bool {
    name.eq_ignore_ascii_case(LEAP_BOOSTER)
        || name.eq_ignore_ascii_case(LEAP_TWIN_BOOSTER)
        || name.eq_ignore_ascii_case("Thruster")
        || name.eq_ignore_ascii_case("External Thruster 1x2")
}

/// True when a module's `offline_reason` reports the aft-facing hold.
pub fn is_aft_facing_refusal(reason: &str) -> bool {
    let low = reason.to_ascii_lowercase();
    low.contains("must face backward")
        || low.contains("not_facing_aft")
        || low.contains("not facing aft")
        || low.contains("misaligned")
}

/// True when a fitted exterior module is held offline because it does not face ship-aft.
pub fn is_held_back_aft(module: &Value) -> bool {
    module["online"] != true
        && module["offline_reason"]
            .as_str()
            .is_some_and(is_aft_facing_refusal)
}

/// True when an error text reports the 15-module exterior ceiling.
pub fn is_exterior_ceiling_error(why: &str) -> bool {
    let low = why.to_ascii_lowercase();
    low.contains("mergeexteriorceiling")
        || (low.contains("exterior") && low.contains("limit"))
        || (low.contains("exterior modules") && low.contains("most it can"))
}

fn aft_sweep_rank(facing: &str) -> usize {
    AFT_SWEEP_ORDER
        .iter()
        .position(|candidate| candidate.eq_ignore_ascii_case(facing))
        .unwrap_or(AFT_SWEEP_ORDER.len())
}

fn is_cast_emitter_name(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    low.contains("cast torch") || low.contains("cast emitter") || low.contains("lantern")
}

fn opposite_facing(face: &str) -> Option<&'static str> {
    match face.trim().to_ascii_lowercase().as_str() {
        "x+" => Some("x-"),
        "x-" => Some("x+"),
        "y+" => Some("y-"),
        "y-" => Some("y+"),
        "z+" => Some("z-"),
        "z-" => Some("z+"),
        _ => None,
    }
}

pub(crate) fn is_transient_online_wait(reason: &str) -> bool {
    let low = reason.to_ascii_lowercase();
    low.contains("waiting to come online")
        || low.contains("coming online")
        || low.contains("spinning up")
}

/// Polls `list_modules` until `check` holds or the bounded timeout elapses.
/// Uses `ctx.watch` when `poll_interval > 0` so virtual clocks and safety checks advance.
async fn wait_for_exterior_module_change(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
    why: &str,
    check: impl Fn(&[Value]) -> bool,
) -> Result<Option<Vec<Value>>> {
    let poll = up_to(Duration::from_millis(500), ctx.options.poll_interval);
    let max_polls = if poll.is_zero() { FIT_CONFIRM_POLLS } else { 30 };
    for _ in 0..max_polls {
        if let Ok(mods) = modules(client).await
            && check(&mods)
        {
            return Ok(Some(mods));
        }
        if !poll.is_zero() {
            ctx.watch(client, &[], poll, why).await?;
        }
    }
    Ok(None)
}

/// Uninstalls a newly installed exterior module that the game refused to bring online, waiting
/// briefly for it to disappear from `list_modules` so broken modules never stay bolted on.
async fn rollback_exterior_module(
    client: &mut impl GhostClient,
    module_id: &Value,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let _ = call_with_fit_retry(client, "uninstall_module", json!({"module_id": module_id}), ctx).await;
    let _ = wait_for_exterior_module_change(
        client,
        ctx,
        "waiting for rolled-back exterior module to uninstall",
        |mods| !mods.iter().any(|m| m["module_id"] == *module_id),
    )
    .await?;
    Ok(())
}

/// Waits briefly for a rolled-back exterior module to reappear in cargo before retrying.
async fn wait_for_cargo_item(
    client: &mut impl GhostClient,
    module_type: &str,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let poll = up_to(Duration::from_millis(500), ctx.options.poll_interval);
    let max_polls = if poll.is_zero() { 2 } else { 12 };
    for attempt in 0..max_polls {
        match in_the_hold(client, module_type).await {
            Ok(id) => return Ok(id),
            Err(err) if attempt + 1 >= max_polls => return Err(err),
            Err(_) => {
                if !poll.is_zero() {
                    ctx.watch(client, &[], poll, "waiting for uninstalled module to return to cargo")
                        .await?;
                }
            }
        }
    }
    in_the_hold(client, module_type).await
}

/// Polls `list_modules` while a newly fitted exterior module settles into online or a permanent
/// `offline_reason` (handles both explicit `"Waiting to come online"` and short blank-reason
/// activation delays on aft-constrained propulsion modules).
async fn settle_exterior_module(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
    initial: Value,
    aft_constrained: bool,
) -> Result<Value> {
    let target_id = ghost_world::shapes::parse_id_string(&initial["module_id"]);
    let Some(target_id) = target_id else {
        return Ok(initial);
    };
    let poll = up_to(Duration::from_millis(500), ctx.options.poll_interval);
    let max_polls = if poll.is_zero() { 6 } else { 30 };
    let mut current = initial;
    let mut nudged_online = false;
    for _ in 0..max_polls {
        if current["online"] == true {
            return Ok(current);
        }
        let reason = current["offline_reason"].as_str().unwrap_or("").trim();
        let transient_wait = is_transient_online_wait(reason);
        let blank_aft_wait = aft_constrained && reason.is_empty() && !poll.is_zero();
        if !transient_wait && !blank_aft_wait {
            return Ok(current);
        }
        if blank_aft_wait && !nudged_online {
            nudged_online = true;
            let _ = client
                .call("set_module_online", json!({"module_id": &current["module_id"], "online": true}))
                .await;
        }
        if !poll.is_zero() {
            ctx.watch(client, &[], poll, "waiting for installed exterior module to come online")
                .await?;
        }
        if let Ok(fresh) = modules(client).await
            && let Some(updated) = fresh
                .into_iter()
                .find(|m| ghost_world::shapes::parse_id_string(&m["module_id"]).as_deref() == Some(target_id.as_str()))
        {
            current = updated;
        }
    }
    Ok(current)
}

/// Executes `Step::InstallExterior`.
pub async fn execute_install_exterior(
    client: &mut impl GhostClient,
    module_type: &str,
    facing: Option<&str>,
    section_id: Option<u64>,
    want_spot: Option<&ExteriorSpot>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let mut excluded = Vec::new();
    install_exterior_aligned(client, module_type, facing, section_id, want_spot, &mut excluded, ctx).await
}

/// Installs an exterior module from cargo, automatically preferring already-online `(section_id, facing)`
/// pairs, auto-linking when a free online port exists, and rolling back (`uninstall_module`) whenever the
/// game holds the newly fitted module offline. For aft-constrained modules without a pinned `(section_id, facing)`
/// or exact `want_spot`, records rejected `(section_id, facing)` pairs in `excluded` and retries remaining spots.
pub async fn install_exterior_aligned(
    client: &mut impl GhostClient,
    module_type: &str,
    facing: Option<&str>,
    section_id: Option<u64>,
    want_spot: Option<&ExteriorSpot>,
    excluded: &mut Vec<SectionFacing>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    ensure_uncloaked(client, ctx, "install_exterior").await?;
    let aft_constrained = is_aft_constrained_name(module_type);
    let can_retry_aft = want_spot.is_none() && !(section_id.is_some() && facing.is_some());
    let mut tried_aft: Vec<String> = Vec::new();
    // An attempt that is taken back leaves the same spots free.
    let mut known = SpotLists::new();

    for attempt_idx in 0..MAX_AFT_ATTEMPTS {
        let item_id = if attempt_idx == 0 {
            match in_the_hold(client, module_type).await {
                Ok(id) => id,
                Err(hold_err) => {
                    // If a prior attempt already fitted this module onto the hull and it is still waiting
                    // to come online, wait for it instead of failing with "not found in cargo".
                    if let Ok(fitted) = modules(client).await
                        && let Some(pending) = fitted.into_iter().find(|m| {
                            m["online"] != true
                                && m["type_name"]
                                    .as_str()
                                    .is_some_and(|t| t.eq_ignore_ascii_case(module_type))
                                && m["offline_reason"]
                                    .as_str()
                                    .is_some_and(is_transient_online_wait)
                        })
                    {
                        let settled = settle_exterior_module(client, ctx, pending, false).await?;
                        let reason = settled["offline_reason"].as_str().unwrap_or("").trim();
                        if settled["online"] != true && !reason.is_empty() && !is_transient_online_wait(reason) {
                            let mod_id = ghost_world::shapes::parse_id_string(&settled["module_id"]).unwrap_or_default();
                            bail!(
                                "module \"{module_type}\" (module_id={mod_id}) is already fitted but the game holds it offline: {reason}"
                            );
                        }
                        return Ok(json!({
                            "type": module_type,
                            "module_id": settled["module_id"],
                            "already_fitted": true,
                            "online": settled["online"] == true,
                        }));
                    }
                    return Err(hold_err);
                }
            }
        } else {
            wait_for_cargo_item(client, module_type, ctx).await?
        };

        wait_for_power(client, &item_id, ctx).await?;
        let before_mods = modules(client).await.ok();
        let before_ids: std::collections::HashSet<String> = before_mods
            .as_deref()
            .unwrap_or(&[])
            .iter()
            .filter_map(|m| ghost_world::shapes::parse_id_string(&m["module_id"]))
            .collect();
        let before_count = before_mods
            .as_deref()
            .map(|m| (m.len(), count_fitted_type(m, module_type)));
        let started = tokio::time::Instant::now();
        let delay = ctx.options.poll_interval.min(Duration::from_millis(500));
        let mut outcome = ExteriorFitOutcome::NoSpot {
            total_listed: 0,
            facings: Vec::new(),
            sections: Vec::new(),
        };
        for attempt in 0..=FIT_BUSY_RETRIES {
            match fit_outside_named_excluding(
                client,
                &item_id,
                Some(module_type),
                facing,
                section_id,
                want_spot,
                excluded,
                &mut known,
            )
            .await
            {
                Ok(res) => {
                    outcome = res;
                    break;
                }
                Err(err) if is_fit_busy(&err) && attempt < FIT_BUSY_RETRIES => {
                    fit_delay(delay).await;
                }
                Err(err)
                    if is_cloak_refusal(
                        client,
                        Some(&format!("{err:#}")),
                        started.elapsed().min(Duration::from_secs(12)),
                    )
                    .is_some()
                        && break_cloak(client, ctx, "install_exterior refused while cloaked").await? =>
                {
                    outcome = fit_outside_named_excluding(
                        client,
                        &item_id,
                        Some(module_type),
                        facing,
                        section_id,
                        want_spot,
                        excluded,
                        &mut known,
                    )
                    .await?;
                    break;
                }
                Err(err) => return Err(err),
            }
        }
        let (spot, result) = match outcome {
            ExteriorFitOutcome::Fitted(spot, result) => (spot, result),
            ExteriorFitOutcome::NoSpot {
                total_listed,
                facings,
                sections,
            } => {
                if !tried_aft.is_empty() {
                    bail!(
                        "could not align \"{module_type}\" aft (tried {} and uninstalled back to cargo): must face backward",
                        tried_aft.join(", ")
                    );
                }
                match want_spot {
                    Some(want) => bail!(
                        "requested exterior fit spot (section_id={}, level={}, x={}, y={}, rotation={:?}) is not among the game's listed fit spots for \"{module_type}\" ({total_listed} listed)",
                        want.section_id,
                        want.level,
                        want.x,
                        want.y,
                        want.rotation
                    ),
                    None => {
                        let shown = if facings.is_empty() {
                            "none".to_owned()
                        } else {
                            facings.join(", ")
                        };
                        match (section_id, facing) {
                            (Some(sid), Some(f)) => bail!(
                                "no exterior fit spot available for \"{module_type}\" on section {sid} with facing \"{f}\" ({total_listed} spot(s) listed across sections {:?}, facings: {shown})",
                                sections
                            ),
                            (Some(sid), None) => bail!(
                                "no exterior fit spot available for \"{module_type}\" on section {sid} ({total_listed} spot(s) listed across sections {:?}, facings: {shown})",
                                sections
                            ),
                            (None, Some(f)) => bail!(
                                "no exterior fit spot available for \"{module_type}\" with facing \"{f}\" ({total_listed} spot(s) listed across facings: {shown})"
                            ),
                            (None, None) => bail!(
                                "no exterior fit spot available for \"{module_type}\" ({total_listed} spot(s) listed across facings: {shown})"
                            ),
                        }
                    }
                }
            }
        };
        if let Some((before_total, before)) = before_count {
            wait_for_exterior_module_change(
                client,
                ctx,
                "waiting for installed exterior module to appear",
                |mods| {
                    mods.len() > before_total
                        || count_fitted_type(mods, module_type) > before
                        || mods.iter().any(|m| m["module_id"] == item_id)
                },
            )
            .await?;
        }

        // Verify the newly installed module actually comes online. If it needs a link and a free
        // online port exists, link it automatically. If the game holds it offline, uninstall it
        // immediately so no inert module stays bolted onto the 15-slot exterior; for aft-facing
        // holds without a pinned spot, exclude this (section_id, facing) and retry the next one.
        let mut linked_to: Option<Value> = None;
        if let Ok(mut after) = modules(client).await {
            let find_new = |mods: &[Value]| -> Option<Value> {
                mods.iter()
                    .find(|m| {
                        m["module_id"] == item_id
                            || ghost_world::shapes::parse_id_string(&m["module_id"])
                                .is_some_and(|id| !before_ids.contains(&id))
                    })
                    .cloned()
            };
            if let Some(mut fitted_mod) = find_new(&after) {
                let reason = fitted_mod["offline_reason"].as_str().unwrap_or("").trim().to_owned();
                if fitted_mod["online"] != true
                    && (reason.to_ascii_lowercase().contains("link")
                        || (aft_constrained && reason.is_empty() && !ctx.options.poll_interval.is_zero()))
                    && let Some(target_id) = parse_u64_id(&fitted_mod["module_id"])
                    && let Some(src_id) = auto_link_exterior(client, target_id, &after).await
                {
                    linked_to = Some(json!(src_id));
                    if let Ok(refreshed) = modules(client).await {
                        after = refreshed;
                        if let Some(updated) = find_new(&after) {
                            fitted_mod = updated;
                        }
                    }
                }
                if fitted_mod["online"] != true {
                    let cur_reason = fitted_mod["offline_reason"].as_str().unwrap_or("").trim();
                    if is_transient_online_wait(cur_reason)
                        || (aft_constrained && cur_reason.is_empty() && !ctx.options.poll_interval.is_zero())
                    {
                        fitted_mod = settle_exterior_module(client, ctx, fitted_mod, aft_constrained).await?;
                    }
                }
                let final_reason = fitted_mod["offline_reason"].as_str().unwrap_or("").trim().to_owned();
                let stayed_offline_aft = aft_constrained
                    && fitted_mod["online"] != true
                    && final_reason.is_empty()
                    && !ctx.options.poll_interval.is_zero();
                let held_offline = fitted_mod["online"] != true
                    && !final_reason.is_empty()
                    && !is_transient_online_wait(&final_reason);
                if held_offline || stayed_offline_aft {
                    let face = spot["facing"].as_str().unwrap_or("unknown");
                    let spot_sec = parse_u64_id(&spot["section_id"]);
                    let mod_id = ghost_world::shapes::parse_id_string(&fitted_mod["module_id"]).unwrap_or_default();
                    rollback_exterior_module(client, &fitted_mod["module_id"], ctx).await?;
                    if held_offline && is_aft_facing_refusal(&final_reason) && can_retry_aft {
                        let key = (spot_sec, face.to_ascii_lowercase());
                        if !excluded.contains(&key) {
                            excluded.push(key);
                        }
                        tried_aft.push(match spot_sec {
                            Some(sid) => format!("section {sid}:{face}"),
                            None => face.to_owned(),
                        });
                        continue;
                    }
                    let why = if stayed_offline_aft {
                        "no free link port or power"
                    } else {
                        final_reason.as_str()
                    };
                    bail!(
                        "installed \"{module_type}\" (module_id={mod_id}, facing={face}) but the game holds it offline (uninstalled back to cargo): {why}"
                    );
                }
            }
        }

        let mut out = json!({"type": module_type, "spot": spot, "result": result});
        if let Some(src) = linked_to {
            out["linked_to"] = src;
        }
        return Ok(out);
    }

    bail!(
        "could not align \"{module_type}\" aft after {MAX_AFT_ATTEMPTS} attempts (tried {}): must face backward",
        tried_aft.join(", ")
    )
}

/// Attempts to link a newly fitted exterior module (`target_id`) to a free online source module
/// reported by `list_module_links {"source_id": target_id}`. Returns the linked source `module_id`
/// on success, or `None` when no free online port is available.
pub async fn auto_link_exterior(
    client: &mut impl GhostClient,
    target_id: u64,
    fitted_mods: &[Value],
) -> Option<u64> {
    let links = client
        .call("list_module_links", json!({"source_id": target_id}))
        .await
        .ok()?;
    let online_ids: std::collections::HashSet<u64> = fitted_mods
        .iter()
        .filter(|m| m["online"] == true)
        .filter_map(|m| m["module_id"].as_u64())
        .collect();
    let entries = links["modules"]
        .as_array()
        .or_else(|| links["links"].as_array())
        .or_else(|| links.as_array())?;
    for entry in entries {
        let Some(cand_id) = entry["module_id"].as_u64() else {
            continue;
        };
        if cand_id == target_id || !online_ids.contains(&cand_id) {
            continue;
        }
        let is_free = ["role", "link_mode", "state", "status"]
            .into_iter()
            .any(|k| entry[k].as_str().is_some_and(|v| v.eq_ignore_ascii_case("free")));
        if !is_free {
            continue;
        }
        if client
            .call("link_modules", json!({"source_id": cand_id, "target_id": target_id}))
            .await
            .is_ok()
            || client
                .call("link_modules", json!({"source_id": target_id, "target_id": cand_id}))
                .await
                .is_ok()
        {
            return Some(cand_id);
        }
    }
    None
}

/// Cast probe distance (m) for verifying that fitted Cast Torches have a clear way out.
const CAST_WAY_OUT_PROBE_M: f64 = 2_500_000.0;

fn is_cast_controller_module(module: &Value) -> bool {
    let matches = |s: &str| {
        s.eq_ignore_ascii_case("Torchlighter")
            || s.eq_ignore_ascii_case("Cast Vector Controller")
            || s.eq_ignore_ascii_case("Cast Controller")
    };
    module["type_name"].as_str().is_some_and(matches)
        || module["group_name"].as_str().is_some_and(matches)
}

fn is_cast_emitter_module(module: &Value) -> bool {
    module["type_name"].as_str().is_some_and(is_cast_emitter_name)
        || module["group_name"].as_str().is_some_and(is_cast_emitter_name)
}

#[derive(Debug, Clone)]
struct SavedExteriorPlacement {
    facing: Option<String>,
    section_id: Option<u64>,
    spot: Option<ExteriorSpot>,
}

fn saved_exterior_placement(module: &Value) -> SavedExteriorPlacement {
    let placement = &module["placement"];
    let facing = placement["facing"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let section_id = parse_u64_id(&placement["section_id"]);
    let spot = section_id
        .zip(placement["level"].as_i64())
        .zip(placement["x"].as_i64())
        .zip(placement["y"].as_i64())
        .map(|(((section_id, level), x), y)| ExteriorSpot {
            section_id,
            level,
            x,
            y,
            rotation: placement["quarter_turns"]
                .as_i64()
                .or_else(|| placement["rotation"].as_i64()),
        });
    SavedExteriorPlacement {
        facing,
        section_id,
        spot,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CastWayOutProbe {
    /// `cast_plot` succeeded and was immediately aborted via `cast_abort`.
    Clear,
    /// `cast_plot` refused because fitted Cast Torches or cast geometry cannot cast.
    Blocked(String),
    /// Cannot probe right now (shield up, docked, cloaked, cooldown, or unconfigured mock).
    Unavailable,
}

fn is_cast_probe_transient_unavailable(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    low.contains("held_still")
        || low.contains("displacement shield")
        || low.contains("not_held_still")
        || low.contains("cloak")
        || low.contains("docked")
        || low.contains("berthed")
        || low.contains("no mock reply")
        || low.contains("unknown method")
        || low.contains("unknown command")
        || low.contains("not implemented")
        || low.contains("busy")
        || low.contains("cooldown")
        || low.contains("cooling")
        || low.contains("settl")
        || low.contains("fuel")
        || low.contains("capacitor")
        || low.contains("in transit")
        || low.contains("already")
        || low.contains("charging")
        || low.contains("moving")
        || low.contains("timeout")
        || low.contains("timed out")
        || low.contains("connection")
        || low.contains("disconnected")
        || low.contains("broken pipe")
}

/// Dry-probes casting geometry via `cast_plot` (`align: false`) followed immediately by `cast_abort`
/// on success. Live `get_cast_quote` still returns `castable: true` on `RefuseCastNoWayOut`, so
/// `cast_plot` is the only reliable check that remaining Cast Torches have a clear way out.
async fn probe_cast_way_out(
    client: &mut impl GhostClient,
    ctx: &ExecContext<'_>,
) -> CastWayOutProbe {
    let here = match client.call("get_ship_state", json!({})).await {
        Ok(ship) => {
            if ship["in_space"] == false || ship["docked"] == true {
                return CastWayOutProbe::Unavailable;
            }
            ghost_world::shapes::parse_vec3(&ship["position"]).unwrap_or([0.0, 0.0, 0.0])
        }
        Err(_) => [0.0, 0.0, 0.0],
    };
    let target = [here[0], here[1], here[2] + CAST_WAY_OUT_PROBE_M];
    let Some(args) = ghost_world::cast::hop_cast_plot_args(here, target, false) else {
        return CastWayOutProbe::Unavailable;
    };
    let delay = ctx.options.poll_interval.min(Duration::from_millis(500));
    for attempt in 0..=FIT_BUSY_RETRIES {
        match client.call("cast_plot", args.clone()).await {
            Ok(reply) => {
                if reply["shielded"] == true {
                    return CastWayOutProbe::Unavailable;
                }
                let _ = client.call("cast_abort", json!({})).await;
                let quote = &reply["plot"]["quote"];
                if quote["castable"] == false && quote["over_capacity"] == true {
                    let limit = quote["limit"].as_str().unwrap_or("over_capacity");
                    let why = match (quote["payload_kg"].as_f64(), quote["capacity_kg"].as_f64()) {
                        (Some(p), Some(c)) => format!(
                            "cast quote {limit} (over_capacity: payload {p:.0} kg exceeds capacity {c:.0} kg)"
                        ),
                        _ => format!("cast quote {limit} (over_capacity)"),
                    };
                    return CastWayOutProbe::Blocked(why);
                }
                return CastWayOutProbe::Clear;
            }
            Err(err) if is_fit_busy(&err) && attempt < FIT_BUSY_RETRIES => {
                fit_delay(delay).await;
            }
            Err(err) => {
                let text = format!("{err:#}");
                if is_cast_probe_transient_unavailable(&text) {
                    return CastWayOutProbe::Unavailable;
                }
                return CastWayOutProbe::Blocked(text);
            }
        }
    }
    CastWayOutProbe::Unavailable
}

/// Error returned when an uninstall RPC was accepted by the client but `list_modules` still
/// shows the module afterwards. Callers must stop immediately and not send another fitting
/// change on top of it.
#[derive(Debug)]
pub(crate) struct UnconfirmedUninstall(String);

impl std::fmt::Display for UnconfirmedUninstall {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for UnconfirmedUninstall {}

pub(crate) fn is_unconfirmed_uninstall(err: &anyhow::Error) -> bool {
    err.is::<UnconfirmedUninstall>()
}

pub(crate) fn unconfirmed_uninstall_err(type_name: &str, module_id: &Value) -> anyhow::Error {
    let label = if type_name.trim().is_empty() {
        format!("module_id {module_id}")
    } else {
        format!("\"{type_name}\" (module_id {module_id})")
    };
    UnconfirmedUninstall(format!(
        "uninstall of {label} was not confirmed by list_modules; the change may still sit in the ship's fitting draft and hold back every later fitting change"
    ))
    .into()
}

async fn uninstall_one_module(
    client: &mut impl GhostClient,
    module_id: &Value,
    type_name: &str,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let order = json!({"module_id": module_id});
    let started = tokio::time::Instant::now();
    let delay = ctx.options.poll_interval.min(Duration::from_millis(500));
    let mut result = Value::Null;
    for attempt in 0..=FIT_BUSY_RETRIES {
        match client.call("uninstall_module", order.clone()).await {
            Ok(res) => {
                result = res;
                break;
            }
            Err(err) if is_fit_busy(&err) && attempt < FIT_BUSY_RETRIES => {
                fit_delay(delay).await;
            }
            Err(err)
                if is_cloak_refusal(
                    client,
                    Some(&format!("{err:#}")),
                    started.elapsed().min(Duration::from_secs(12)),
                )
                .is_some()
                    && break_cloak(client, ctx, "uninstall refused while cloaked").await? =>
            {
                result = client.call("uninstall_module", order.clone()).await?;
                break;
            }
            Err(err) => return Err(err),
        }
    }
    if !wait_for_uninstall_confirm(client, ctx, |mods| {
        !mods.iter().any(|m| m["module_id"] == *module_id)
    })
    .await
    {
        return Err(unconfirmed_uninstall_err(type_name, module_id));
    }
    Ok(result)
}

async fn restore_cast_torch(
    client: &mut impl GhostClient,
    module_type: &str,
    was_online: bool,
    placement: &SavedExteriorPlacement,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let _ = wait_for_cargo_item(client, module_type, ctx).await?;
    let mut excluded = Vec::new();
    let restored = if let Some(ref exact) = placement.spot {
        match install_exterior_aligned(
            client,
            module_type,
            placement.facing.as_deref(),
            placement.section_id,
            Some(exact),
            &mut excluded,
            ctx,
        )
        .await
        {
            Ok(res) => res,
            Err(_) if exact.rotation.is_some() => {
                let relaxed = ExteriorSpot {
                    rotation: None,
                    ..exact.clone()
                };
                match install_exterior_aligned(
                    client,
                    module_type,
                    placement.facing.as_deref(),
                    placement.section_id,
                    Some(&relaxed),
                    &mut excluded,
                    ctx,
                )
                .await
                {
                    Ok(res) => res,
                    Err(_) => {
                        install_exterior_aligned(
                            client,
                            module_type,
                            placement.facing.as_deref(),
                            placement.section_id,
                            None,
                            &mut excluded,
                            ctx,
                        )
                        .await?
                    }
                }
            }
            Err(_) => {
                install_exterior_aligned(
                    client,
                    module_type,
                    placement.facing.as_deref(),
                    placement.section_id,
                    None,
                    &mut excluded,
                    ctx,
                )
                .await?
            }
        }
    } else {
        install_exterior_aligned(
            client,
            module_type,
            placement.facing.as_deref(),
            placement.section_id,
            None,
            &mut excluded,
            ctx,
        )
        .await?
    };

    if was_online
        && let Ok(mods) = modules(client).await
        && let Some(offline_torch) = mods.iter().find(|m| {
            is_cast_emitter_module(m)
                && m["online"] != true
                && m["offline_reason"].as_str().unwrap_or("").trim().is_empty()
                && placement.spot.as_ref().is_none_or(|s| {
                    parse_u64_id(&m["placement"]["section_id"]) == Some(s.section_id)
                        && m["placement"]["level"].as_i64() == Some(s.level)
                        && m["placement"]["x"].as_i64() == Some(s.x)
                        && m["placement"]["y"].as_i64() == Some(s.y)
                })
        })
    {
        let mod_id = offline_torch["module_id"].clone();
        let _ = call_with_fit_retry(
            client,
            "set_module_online",
            json!({"module_id": &mod_id, "online": true}),
            ctx,
        )
        .await;
        wait_for_module_change(client, ctx, |after| {
            after
                .iter()
                .find(|m| m["module_id"] == mod_id)
                .is_some_and(|m| m["online"] == true)
        })
        .await;
    }

    Ok(restored)
}

#[derive(Debug, Clone)]
struct UninstallCandidate {
    module_id: Value,
    type_name: String,
    group_name: String,
    online: bool,
    is_cast_emitter: bool,
    placement: SavedExteriorPlacement,
    list_index: usize,
}

const NO_MERGED_SECTIONS: &str = "merged: true, but no earlier merge_section step of this mission told which Sections it \
                                  brought: name the section_id and connector_id, or the module_id";

struct HoldSlot {
    id: u64,
    free: Option<f64>,
    raw: Value,
}

fn module_section_id(mods: &[Value], module_id: u64) -> Option<u64> {
    mods.iter()
        .find(|m| parse_u64_id(&m["module_id"]) == Some(module_id))
        .and_then(|m| {
            parse_u64_id(&m["placement"]["section_id"]).or_else(|| parse_u64_id(&m["section_id"]))
        })
}

fn partition_merged_holds(
    cargo: &Value,
    mods: &[Value],
    merged: &[u64],
) -> (HashSet<u64>, Vec<HoldSlot>) {
    let mut merged_holds = HashSet::new();
    let mut own_holds = Vec::new();
    for c in cargo["containers"].as_array().into_iter().flatten() {
        let Some(id) = parse_u64_id(&c["container_id"]).or_else(|| parse_u64_id(&c["item_id"]))
        else {
            continue;
        };
        let section_id = parse_u64_id(&c["section_id"]).or_else(|| module_section_id(mods, id));
        if section_id.is_some_and(|sid| merged.contains(&sid)) {
            merged_holds.insert(id);
        } else {
            let free = c["free"].as_f64().filter(|f| f.is_finite());
            own_holds.push(HoldSlot {
                id,
                free,
                raw: c.clone(),
            });
        }
    }
    (merged_holds, own_holds)
}

fn item_volume_m3(item: &Value) -> Option<f64> {
    item["volume"]
        .as_f64()
        .or_else(|| item["volume_m3"].as_f64())
        .filter(|v| v.is_finite() && *v >= 0.0)
}

fn fmt_m3(val: f64) -> String {
    if (val - val.round()).abs() < 0.05 {
        format!("{:.0}", val.round())
    } else {
        let s = format!("{val:.1}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

fn hold_name(c: &Value, id: u64) -> String {
    c["name"]
        .as_str()
        .or_else(|| c["type_name"].as_str())
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("container {id}"))
}

fn hold_free_m3(c: &Value) -> Option<f64> {
    c["free"]
        .as_f64()
        .or_else(|| {
            let cap = c["capacity"].as_f64()?;
            let used = c["used"].as_f64()?;
            Some(cap - used)
        })
        .filter(|f| f.is_finite())
}

fn show_info_volume_m3(info: &Value) -> Option<f64> {
    if let Some(v) = item_volume_m3(info) {
        return Some(v);
    }
    let row = info["attributes"].as_array()?.iter().find(|r| {
        r["name"]
            .as_str()
            .is_some_and(|n| n.eq_ignore_ascii_case("volume"))
    })?;
    if let Some(v) = row["value"].as_f64() {
        return (v.is_finite() && v >= 0.0).then_some(v);
    }
    let text = row["value"].as_str()?;
    let trimmed = text.trim();
    let num = trimmed
        .strip_suffix("m3")
        .or_else(|| trimmed.strip_suffix("m³"))
        .unwrap_or(trimmed)
        .trim()
        .replace(',', "");
    num.parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.0)
}

fn cargo_unit_volume_m3(cargo: &Value, type_name: &str, type_id: Option<u64>) -> Option<f64> {
    cargo["items"].as_array()?.iter().find_map(|item| {
        let matches_name = !type_name.is_empty()
            && item["type_name"]
                .as_str()
                .is_some_and(|n| n.eq_ignore_ascii_case(type_name));
        let matches_id = type_id.is_some_and(|tid| parse_u64_id(&item["type_id"]) == Some(tid));
        if !matches_name && !matches_id {
            return None;
        }
        let qty = item["quantity"].as_f64().filter(|q| q.is_finite() && *q > 0.0)?;
        item_volume_m3(item).map(|v| v / qty)
    })
}

async fn module_unit_volume_m3(
    client: &mut impl GhostClient,
    module: &Value,
    cargo: &Value,
) -> Option<f64> {
    if let Some(v) = item_volume_m3(module) {
        return Some(v);
    }
    let type_name = module["type_name"].as_str().unwrap_or("");
    let type_id = parse_u64_id(&module["type_id"]);
    if let Some(v) = cargo_unit_volume_m3(cargo, type_name, type_id) {
        return Some(v);
    }
    let item_id = module.get("module_id").filter(|v| !v.is_null())?;
    let info = client.call("show_info", json!({"item_id": item_id})).await.ok()?;
    show_info_volume_m3(&info)
}

/// Checks that `cargo["containers"]` has room for every module in `to_remove`, counting them
/// together in the hold each one will use. Unknown container lists, unknown free room on an
/// accepting hold, or unknown module volume all pass so the order goes on as before.
pub(crate) async fn ensure_uninstall_room(
    client: &mut impl GhostClient,
    cargo: &Value,
    to_remove: &[&Value],
) -> Result<()> {
    let containers = cargo["containers"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    if containers.is_empty() || to_remove.is_empty() {
        return Ok(());
    }
    let mut holds: Vec<HoldSlot> = containers
        .iter()
        .filter_map(|c| {
            let id = parse_u64_id(&c["container_id"]).or_else(|| parse_u64_id(&c["item_id"]))?;
            Some(HoldSlot {
                id,
                free: hold_free_m3(c),
                raw: c.clone(),
            })
        })
        .collect();
    if holds.is_empty() {
        return Ok(());
    }
    let mut planned: Vec<(&Value, Option<f64>)> = Vec::with_capacity(to_remove.len());
    for module in to_remove {
        let vol = module_unit_volume_m3(client, module, cargo).await;
        planned.push((*module, vol));
    }
    // Place larger modules first so two modules that only fit one by one into two holds pack.
    planned.sort_by(|a, b| b.1.unwrap_or(0.0).total_cmp(&a.1.unwrap_or(0.0)));
    for (module, vol_opt) in planned {
        let Some(vol) = vol_opt.filter(|v| *v > 0.0) else {
            continue;
        };
        let type_name = module["type_name"].as_str().unwrap_or("module");
        let accepting: Vec<usize> = (0..holds.len())
            .filter(|&i| crate::exec::can::container_accepts_item(&holds[i].raw, type_name))
            .collect();
        if accepting.is_empty() {
            bail!("no hold accepts a {type_name} ({} m3)", fmt_m3(vol));
        }
        // If any accepting hold omits free room, do not refuse on partial knowledge.
        if accepting.iter().any(|&i| holds[i].free.is_none()) {
            continue;
        }
        let best = accepting
            .iter()
            .copied()
            .max_by(|&a, &b| {
                let gen_a = holds[a].raw["dedicated"] != true;
                let gen_b = holds[b].raw["dedicated"] != true;
                gen_a
                    .cmp(&gen_b)
                    .then_with(|| holds[a].free.unwrap_or(0.0).total_cmp(&holds[b].free.unwrap_or(0.0)))
            })
            .expect("non-empty accepting");
        let best_free = holds[best].free.unwrap_or(0.0);
        if best_free + 1e-6 < vol {
            let name = hold_name(&holds[best].raw, holds[best].id);
            bail!(
                "no hold has {} m3 free for a {type_name} (most: {} m3 in {name})",
                fmt_m3(vol),
                fmt_m3(best_free)
            );
        }
        holds[best].free = Some((best_free - vol).max(0.0));
    }
    Ok(())
}

fn is_cargo_space_error(err: &anyhow::Error) -> bool {
    let msg = format!("{err:#}").to_ascii_lowercase();
    msg.contains("does_not_fit")
        || msg.contains("does not fit")
        || msg.contains("notenoughcargospace")
        || msg.contains("not enough cargo")
        || msg.contains("cargo space")
        || msg.contains("cargo full")
        || msg.contains("insufficient space")
        || msg.contains("no room")
}

async fn wait_for_cargo_move(
    client: &mut impl GhostClient,
    src_id: u64,
    dest_id: u64,
    split_qty: Option<f64>,
    src_qty_before: f64,
    ctx: &mut ExecContext<'_>,
) {
    let delay = ctx.options.poll_interval.min(Duration::from_millis(250));
    for _ in 0..FIT_CONFIRM_POLLS {
        if let Ok(now) = client.call("list_cargo", json!({})).await {
            let items = now["items"].as_array().map(Vec::as_slice).unwrap_or(&[]);
            let src_now = items.iter().find(|i| parse_u64_id(&i["item_id"]) == Some(src_id));
            let moved = match (split_qty, src_now) {
                (Some(q), Some(it)) if q < src_qty_before - 1e-6 => {
                    it["quantity"].as_f64().is_some_and(|now_q| now_q < src_qty_before - 1e-6)
                }
                (_, Some(it)) => parse_u64_id(&it["container_id"]) == Some(dest_id),
                (_, None) => true,
            };
            if moved {
                break;
            }
        }
        fit_delay(delay).await;
    }
}

#[allow(clippy::too_many_arguments)]
async fn move_stack_to_own_holds(
    client: &mut impl GhostClient,
    src_id: u64,
    type_name: &str,
    stack_qty: f64,
    want_qty: f64,
    unit_vol: Option<f64>,
    own_holds: &mut [HoldSlot],
    ctx: &mut ExecContext<'_>,
) -> Result<(f64, usize)> {
    let mut order_idx: Vec<usize> = (0..own_holds.len())
        .filter(|&i| crate::exec::can::container_accepts_item(&own_holds[i].raw, type_name))
        .collect();
    // Prefer general (non-dedicated) holds before dedicated holds, then highest known free room.
    order_idx.sort_by(|&a, &b| {
        let ded_a = own_holds[a].raw["dedicated"] == true;
        let ded_b = own_holds[b].raw["dedicated"] == true;
        ded_a.cmp(&ded_b).then_with(|| match (own_holds[a].free, own_holds[b].free) {
            (Some(fa), Some(fb)) => fb.total_cmp(&fa),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => std::cmp::Ordering::Equal,
        })
    });

    let mut moved = 0.0;
    let mut moves = 0usize;
    let mut stack_left = stack_qty;
    let mut rem_want = want_qty.min(stack_qty);
    let is_whole = (stack_qty - stack_qty.round()).abs() < 1e-6
        && (rem_want - rem_want.round()).abs() < 1e-6;

    for idx in order_idx {
        if rem_want <= 1e-6 || stack_left <= 1e-6 {
            break;
        }
        let max_fit = match (own_holds[idx].free, unit_vol) {
            (Some(free), Some(uv)) if uv > 1e-9 => {
                let raw = (free + 1e-6) / uv;
                if is_whole { raw.floor() } else { raw }
            }
            (Some(free), _) if free <= 1e-6 => 0.0,
            _ => rem_want,
        };
        let take = rem_want.min(stack_left).min(max_fit);
        if take <= 1e-6 {
            continue;
        }
        let dest_id = own_holds[idx].id;
        let mut order = json!({
            "item_id": src_id,
            "container_id": dest_id,
        });
        let split_qty = if take < stack_left - 1e-6 {
            order["quantity"] = json!(take);
            Some(take)
        } else {
            None
        };
        match call_with_fit_retry(client, "move_to_container", order, ctx).await {
            Ok(res) => {
                if res["pending"] == true {
                    wait_for_cargo_move(client, src_id, dest_id, split_qty, stack_left, ctx).await;
                }
                if let (Some(free), Some(uv)) = (own_holds[idx].free.as_mut(), unit_vol) {
                    *free = (*free - take * uv).max(0.0);
                }
                moved += take;
                stack_left -= take;
                rem_want -= take;
                moves += 1;
            }
            Err(err) if is_cargo_space_error(&err) => {
                own_holds[idx].free = Some(0.0);
            }
            Err(err) => return Err(err),
        }
    }
    Ok((moved, moves))
}

/// Executes `Step::Uninstall` with `merged: true`: takes one matching module off the `merged`
/// Sections, and none from anywhere else. If the game places it into a hold on the merged
/// Sections, moves it into one of the ship's own holds before returning.
pub async fn execute_uninstall_merged(
    client: &mut impl GhostClient,
    module_type: Option<&str>,
    module_id: Option<u64>,
    merged: &[u64],
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let module_type = module_type.map(str::trim).filter(|want| !want.is_empty());
    if module_id.is_none() && module_type.is_none() {
        bail!("uninstall step requires type or module_id");
    }
    if merged.is_empty() {
        bail!(NO_MERGED_SECTIONS);
    }
    ensure_uncloaked(client, ctx, "uninstall").await?;
    let all_mods = modules(client).await?;
    let mut candidates: Vec<&Value> = all_mods
        .iter()
        .filter(|m| {
            let section_id = parse_u64_id(&m["placement"]["section_id"]).or_else(|| parse_u64_id(&m["section_id"]));
            let is_named = |want: &str| {
                ["type_name", "group_name", "name"]
                    .iter()
                    .any(|key| m[*key].as_str().is_some_and(|name| name.eq_ignore_ascii_case(want)))
            };
            section_id.is_some_and(|id| merged.contains(&id))
                && module_id.is_none_or(|id| parse_u64_id(&m["module_id"]) == Some(id))
                && module_type.is_none_or(is_named)
        })
        .collect();
    // Online ones first, as without `merged`.
    candidates.sort_by_key(|m| m["online"] != true);
    let Some(chosen) = candidates.first().copied() else {
        let want = module_type.map_or_else(|| format!("module_id {module_id:?}"), |want| format!("\"{want}\""));
        bail!("no fitted module matching {want} on the merged Sections {merged:?}");
    };
    let chosen_id_val = chosen["module_id"].clone();
    let chosen_id_u64 = parse_u64_id(&chosen_id_val);
    let chosen_type = chosen["type_name"].as_str().unwrap_or("").to_owned();
    let cargo_before = client.call("list_cargo", json!({})).await?;
    ensure_uninstall_room(client, &cargo_before, &[chosen]).await?;
    let has_merged_holds = !partition_merged_holds(&cargo_before, &all_mods, merged).0.is_empty();

    // The game may still be saving the merge.
    crate::exec::creche::take_off(client, &chosen_id_val, &chosen_type, ctx).await?;

    let mut moved_from_merged_hold: Option<u64> = None;
    if has_merged_holds {
        let before_items = cargo_before["items"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let before_qty = |id: u64| -> f64 {
            before_items
                .iter()
                .find(|i| parse_u64_id(&i["item_id"]) == Some(id))
                .and_then(|i| i["quantity"].as_f64())
                .unwrap_or(0.0)
        };
        let delay = ctx.options.poll_interval.min(Duration::from_millis(250));
        let mut landed: Option<(Value, Value)> = None;
        for attempt in 0..FIT_CONFIRM_POLLS {
            if let Ok(after) = client.call("list_cargo", json!({})).await {
                let items = after["items"].as_array().map(Vec::as_slice).unwrap_or(&[]);
                let found = chosen_id_u64
                    .and_then(|cid| items.iter().find(|i| parse_u64_id(&i["item_id"]) == Some(cid)))
                    .or_else(|| {
                        if chosen_type.is_empty() {
                            return None;
                        }
                        let (merged_holds, _) = partition_merged_holds(&after, &all_mods, merged);
                        items.iter().find(|i| {
                            let Some(id) = parse_u64_id(&i["item_id"]) else {
                                return false;
                            };
                            let Some(cid) = parse_u64_id(&i["container_id"]) else {
                                return false;
                            };
                            merged_holds.contains(&cid)
                                && i["type_name"]
                                    .as_str()
                                    .is_some_and(|n| n.eq_ignore_ascii_case(&chosen_type))
                                && i["quantity"].as_f64().unwrap_or(0.0) >= before_qty(id) + 1.0 - 1e-6
                        })
                    })
                    .cloned();
                if let Some(item) = found {
                    landed = Some((after, item));
                    break;
                }
            }
            if attempt + 1 < FIT_CONFIRM_POLLS {
                fit_delay(delay).await;
            }
        }
        if let Some((after, item)) = landed {
            let (merged_holds, mut own_holds) = partition_merged_holds(&after, &all_mods, merged);
            if let (Some(src_id), Some(src_cid)) = (
                parse_u64_id(&item["item_id"]),
                parse_u64_id(&item["container_id"]),
            ) && merged_holds.contains(&src_cid)
            {
                let stack_qty = item["quantity"].as_f64().unwrap_or(1.0).max(1.0);
                let unit_vol = item_volume_m3(&item).map(|v| v / stack_qty);
                let item_name = item["type_name"].as_str().unwrap_or(&chosen_type);
                let (moved, _) = move_stack_to_own_holds(
                    client,
                    src_id,
                    item_name,
                    stack_qty,
                    1.0,
                    unit_vol,
                    &mut own_holds,
                    ctx,
                )
                .await?;
                if moved < 1.0 - 1e-6 {
                    bail!(
                        "uninstalled \"{chosen_type}\" (module_id {chosen_id_val}) landed in merged hold {src_cid} and could not move it into the ship's own holds (not enough room)"
                    );
                }
                moved_from_merged_hold = Some(src_cid);
            }
        }
    }

    let mut reply = json!({"type": chosen_type, "module_id": chosen_id_val});
    if let Some(cid) = moved_from_merged_hold {
        reply["moved_from_merged_hold"] = json!(cid);
    }
    Ok(reply)
}

/// The Section and connector at which the `merged` Sections hang on the rest of the ship.
pub async fn merged_joint(
    client: &mut impl GhostClient,
    merged: &[u64],
    ctx: &mut ExecContext<'_>,
) -> Result<(u64, u64)> {
    if merged.is_empty() {
        bail!(NO_MERGED_SECTIONS);
    }
    let listed = sections(client, ctx).await??;
    let mut joints = Vec::new();
    for section in &listed {
        let Some(id) = parse_u64_id(&section["section_id"]).filter(|id| merged.contains(id)) else {
            continue;
        };
        for joint in section["joints"].as_array().into_iter().flatten() {
            if parse_u64_id(&joint["section_id"]).is_some_and(|other| !merged.contains(&other)) {
                let connector = parse_u64_id(&joint["connector"])
                    .or_else(|| parse_u64_id(&joint["connector_id"]))
                    .with_context(|| format!("detach_section: joint on section {id} has no connector id"))?;
                joints.push((id, connector));
            }
        }
    }
    match joints[..] {
        [joint] => Ok(joint),
        _ => bail!(
            "detach_section: the merged Sections {merged:?} hang on the rest of the ship by {} joints, not by one",
            joints.len()
        ),
    }
}

/// Executes `Step::Uninstall`.
pub async fn execute_uninstall(
    client: &mut impl GhostClient,
    module_type: Option<&str>,
    module_id: Option<u64>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    if let Some(want) = module_type
        && want.trim().is_empty()
    {
        bail!("uninstall step type must not be empty");
    }
    ensure_uncloaked(client, ctx, "uninstall").await?;
    let module_type = module_type.map(str::trim);
    if module_id.is_none() && module_type.is_none() {
        bail!("uninstall step requires type or module_id");
    }

    let before_mods = modules(client).await?;
    let mut candidates: Vec<UninstallCandidate> = before_mods
        .iter()
        .enumerate()
        .filter_map(|(list_index, m)| {
            let mod_id = m.get("module_id").filter(|v| !v.is_null())?.clone();
            let type_name = m["type_name"].as_str().unwrap_or("").to_owned();
            let group_name = m["group_name"].as_str().unwrap_or("").to_owned();
            let name = m["name"].as_str().unwrap_or("");
            let matched = match (module_id, module_type) {
                (Some(id), _) => parse_u64_id(&mod_id) == Some(id),
                (None, Some(want)) => {
                    type_name.eq_ignore_ascii_case(want)
                        || group_name.eq_ignore_ascii_case(want)
                        || name.eq_ignore_ascii_case(want)
                }
                (None, None) => false,
            };
            if !matched {
                return None;
            }
            Some(UninstallCandidate {
                module_id: mod_id,
                type_name,
                group_name,
                online: m["online"].as_bool().unwrap_or(false),
                is_cast_emitter: is_cast_emitter_module(m),
                placement: saved_exterior_placement(m),
                list_index,
            })
        })
        .collect();

    if candidates.is_empty() {
        let target = match (module_id, module_type) {
            (Some(id), _) => ModuleTarget::ById(id),
            (None, Some(want)) => ModuleTarget::ByName(want.to_owned()),
            (None, None) => unreachable!(),
        };
        bail!("no fitted module matching {}", target.describe());
    }

    if let (Some(id), Some(want)) = (module_id, module_type) {
        let first = &candidates[0];
        if !first.type_name.eq_ignore_ascii_case(want)
            && !first.group_name.eq_ignore_ascii_case(want)
        {
            bail!("fitted module {id} is \"{}\", not \"{want}\"", first.type_name);
        }
    }

    let cargo = client.call("list_cargo", json!({})).await.ok();
    let is_cast_torch = candidates.iter().any(|c| c.is_cast_emitter);
    if !is_cast_torch {
        candidates.sort_by_key(|c| !c.online);
        let chosen = &candidates[0];
        if let Some(cargo) = cargo.as_ref()
            && let Some(m) = before_mods.iter().find(|m| m["module_id"] == chosen.module_id)
        {
            ensure_uninstall_room(client, cargo, &[m]).await?;
        }
        let result = uninstall_one_module(client, &chosen.module_id, &chosen.type_name, ctx).await?;
        return Ok(json!({"type": chosen.type_name, "module_id": chosen.module_id, "result": result}));
    }

    // For by-type Cast Torch uninstalls, try offline Torches first, then newest (highest module_id)
    // first so older proven clear Torches stay fitted.
    if module_id.is_none() {
        candidates.sort_by(|a, b| {
            a.online
                .cmp(&b.online)
                .then_with(|| parse_u64_id(&b.module_id).cmp(&parse_u64_id(&a.module_id)))
                .then_with(|| b.list_index.cmp(&a.list_index))
        });
    }

    let has_cast_controller = before_mods
        .iter()
        .any(|m| is_cast_controller_module(m) && m["online"] != false);
    let guard_cast = has_cast_controller
        && matches!(probe_cast_way_out(client, ctx).await, CastWayOutProbe::Clear);
    if !guard_cast {
        let chosen = &candidates[0];
        if let Some(cargo) = cargo.as_ref()
            && let Some(m) = before_mods.iter().find(|m| m["module_id"] == chosen.module_id)
        {
            ensure_uninstall_room(client, cargo, &[m]).await?;
        }
        let result = uninstall_one_module(client, &chosen.module_id, &chosen.type_name, ctx).await?;
        return Ok(json!({"type": chosen.type_name, "module_id": chosen.module_id, "result": result}));
    }

    let mut rolled_back: Vec<Value> = Vec::new();
    let mut last_why = String::new();
    for cand in &candidates {
        if let Some(cargo) = cargo.as_ref()
            && let Some(m) = before_mods.iter().find(|m| m["module_id"] == cand.module_id)
        {
            ensure_uninstall_room(client, cargo, &[m]).await?;
        }
        let result = uninstall_one_module(client, &cand.module_id, &cand.type_name, ctx).await?;
        match probe_cast_way_out(client, ctx).await {
            CastWayOutProbe::Clear | CastWayOutProbe::Unavailable => {
                let mut out = json!({
                    "type": cand.type_name,
                    "module_id": cand.module_id,
                    "result": result,
                });
                if !rolled_back.is_empty() {
                    out["rolled_back"] = json!(rolled_back);
                }
                return Ok(out);
            }
            CastWayOutProbe::Blocked(why) => {
                if let Err(restore_err) = restore_cast_torch(
                    client,
                    &cand.type_name,
                    cand.online,
                    &cand.placement,
                    ctx,
                )
                .await
                {
                    bail!(
                        "uninstalling \"{}\" (module_id={}) left the ship unable to cast ({why}), and restoring it to its original spot failed: {restore_err:#}",
                        cand.type_name,
                        cand.module_id
                    );
                }
                if let Some(sink) = &ctx.options.log {
                    sink.write(
                        "decision",
                        "uninstall_cast_rollback",
                        json!({
                            "module_id": cand.module_id,
                            "type": cand.type_name,
                            "facing": cand.placement.facing,
                            "reason": why,
                        }),
                    );
                }
                rolled_back.push(json!({
                    "module_id": cand.module_id,
                    "reason": why,
                }));
                last_why = why;
            }
        }
    }

    if module_id.is_some() {
        let cand = &candidates[0];
        bail!(
            "refused to uninstall \"{}\" (module_id={}): removing it leaves the ship unable to cast ({last_why}); restored it to its original spot",
            cand.type_name,
            cand.module_id
        );
    }
    let want_label = module_type.unwrap_or(&candidates[0].type_name);
    bail!(
        "refused to uninstall \"{want_label}\": removing any of the {} fitted module(s) leaves the ship unable to cast ({last_why}); original fit restored",
        candidates.len()
    )
}

/// Executes `Step::MoveModule`: moves a fitted interior module to another section or exact listed spot.
pub async fn execute_move_module(
    client: &mut impl GhostClient,
    module: &ModuleTarget,
    section_id: Option<u64>,
    want_spot: Option<&InteriorSpot>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    ensure_uncloaked(client, ctx, "move_module").await?;
    let target_section = want_spot
        .map(|s| s.section_id)
        .or(section_id)
        .context("move_module requires section_id or spot")?;
    let resolved = resolve_module(client, module).await?;
    let spot = find_interior_spot(client, &resolved.module_id, Some(target_section), want_spot)
        .await?
        .with_context(|| match want_spot {
            Some(want) => format!(
                "requested interior spot (section_id={}, level={}, x={}, y={}, rotation={:?}) is not among listed fit spots for \"{}\"",
                want.section_id, want.level, want.x, want.y, want.rotation, resolved.type_name
            ),
            None => format!(
                "no interior fit spot available on section {target_section} for \"{}\"",
                resolved.type_name
            ),
        })?;
    let mut order = json!({
        "module_id": resolved.module_id,
        "section_id": spot["section_id"],
        "level": spot["level"],
        "rotation": spot["rotation"],
        "x": spot["x"],
        "y": spot["y"],
    });
    if let Some(tx) = spot["tip_x"].as_i64().filter(|&v| v != 0) {
        order["tip_x"] = json!(tx);
    }
    if let Some(ty) = spot["tip_y"].as_i64().filter(|&v| v != 0) {
        order["tip_y"] = json!(ty);
    }
    let result = call_with_fit_retry(client, "move_module", order, ctx).await?;
    wait_for_module_change(client, ctx, |mods| {
        mods.iter().any(|m| {
            m["module_id"] == resolved.module_id
                && m["placement"]["section_id"] == spot["section_id"]
                && m["placement"]["level"] == spot["level"]
                && m["placement"]["x"] == spot["x"]
                && m["placement"]["y"] == spot["y"]
        })
    })
    .await;
    Ok(json!({
        "module_id": resolved.module_id,
        "type": resolved.type_name,
        "spot": spot,
        "result": result,
    }))
}

/// Executes `Step::DeliverSection`: lists free delivery ports on the builder, picks a valid pose, delivers, and waits for `list_sections`.
pub async fn execute_deliver_section(
    client: &mut impl GhostClient,
    builder: &ModuleTarget,
    section_id: Option<u64>,
    connector_id: Option<u64>,
    item_connector: Option<i64>,
    rotation: Option<i64>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    ensure_uncloaked(client, ctx, "deliver_section").await?;
    let resolved = resolve_module(client, builder).await?;
    let before = sections(client, ctx).await?;
    let root = before.iter().flatten().find(|section| section["root"] == true);
    let root_id = root.and_then(|root| parse_u64_id(&root["section_id"]));

    let listed = client
        .call("list_deliver_ports", json!({"module_id": resolved.module_id}))
        .await
        .context("list_deliver_ports failed")?;
    let ports = listed["ports"].as_array().cloned().unwrap_or_default();
    if ports.is_empty() {
        bail!("list_deliver_ports returned no free delivery ports for {}", builder.describe());
    }

    let port_sec = |p: &Value| p["port"][0].as_u64();
    let port_conn = |p: &Value| p["port"][1].as_u64();
    let matching_pose = |p: &Value| -> Option<Value> {
        p["fits"]
            .as_array()?
            .iter()
            .find(|pose| {
                item_connector.is_none_or(|ic| pose["item_connector"].as_i64() == Some(ic))
                    && rotation.is_none_or(|r| pose["rotation"].as_i64() == Some(r))
            })
            .cloned()
    };

    let mut candidates: Vec<&Value> = ports
        .iter()
        .filter(|p| section_id.is_none_or(|sid| port_sec(p) == Some(sid)))
        .filter(|p| connector_id.is_none_or(|cid| port_conn(p) == Some(cid)))
        .collect();
    if section_id.is_none()
        && let Some(root) = root_id
    {
        let on_root: Vec<&Value> = candidates.iter().copied().filter(|p| port_sec(p) == Some(root)).collect();
        if !on_root.is_empty() {
            candidates = on_root;
        }
    }

    let (chosen_port, chosen_pose) = candidates
        .into_iter()
        .find_map(|p| matching_pose(p).map(|pose| (p, pose)))
        .with_context(|| {
            format!(
                "no listed delivery port/pose matches section_id={section_id:?}, connector_id={connector_id:?}, item_connector={item_connector:?}, rotation={rotation:?}"
            )
        })?;

    let port_pair = chosen_port["port"].clone();
    let ic = chosen_pose["item_connector"].clone();
    let rot = chosen_pose["rotation"].clone();
    let order = json!({
        "module_id": resolved.module_id,
        "port": port_pair,
        "item_connector": ic,
        "rotation": rot,
    });
    let result = call_with_fit_retry(client, "deliver_section", order, ctx).await?;
    if let Some(mut kept) = client.kept() {
        kept.note_grown();
    }
    let (new_ids, unknown) = sections_that_came(client, before, ctx).await?;
    let new_section_id = new_ids.first().copied();
    if let Ok(mut guard) = ctx.options.delivered_section_id.lock() {
        *guard = new_section_id;
    }

    Ok(json!({
        "builder_id": resolved.module_id,
        "port": port_pair,
        "item_connector": ic,
        "rotation": rot,
        "new_section_id": new_section_id,
        "reason": unknown,
        "result": result,
    }))
}

fn extract_section_ids(items: &[Value]) -> Vec<u64> {
    items
        .iter()
        .filter_map(|v| {
            parse_u64_id(v)
                .or_else(|| parse_u64_id(&v["section_id"]))
                .or_else(|| parse_u64_id(&v["item_id"]))
                .or_else(|| parse_u64_id(&v["id"]))
        })
        .collect()
}

/// Extracts the dry-run preview object and human message from a Ghost Protocol `detach_section`
/// `confirm_needed` error (`code: -32000`, `data: {"code": "game_error", "detail": {"reason":
/// "confirm_needed", "sections_leaving": [...], ...}}`), rejecting real refusals such as
/// `detail.reason == "refused"` or `"unknown_joint"`.
fn extract_detach_preview(err: &anyhow::Error) -> Option<(Value, Option<String>)> {
    err.chain().find_map(|cause| {
        let ge = cause.downcast_ref::<GameError>()?;
        let msg = (!ge.message.trim().is_empty()).then(|| ge.message.clone());
        let candidates = [&ge.data["detail"], &ge.data, &ge.data["details"]];
        for candidate in candidates {
            if !candidate.is_object() {
                continue;
            }
            let reason = candidate["reason"].as_str();
            let reason_ok = reason.is_none() || reason == Some("confirm_needed");
            if reason_ok && candidate.get("sections_leaving").and_then(Value::as_array).is_some() {
                return Some((candidate.clone(), msg));
            }
        }
        let is_confirm_needed = ge.reason == "confirm_needed"
            || ge.data["detail"]["reason"].as_str() == Some("confirm_needed")
            || ge.data["reason"].as_str() == Some("confirm_needed")
            || ge.data["details"]["reason"].as_str() == Some("confirm_needed")
            || (ge.reason == "game_error" && ge.message.contains("pass confirm true to detach"));
        if is_confirm_needed {
            let obj = if ge.data["detail"].is_object() {
                ge.data["detail"].clone()
            } else if ge.data.is_object() {
                ge.data.clone()
            } else {
                json!({})
            };
            return Some((obj, msg));
        }
        None
    })
}

/// Parameters for [`execute_detach_section`].
pub struct DetachSectionParams<'a> {
    pub section_id: Option<u64>,
    pub module_id: Option<u64>,
    pub connector_id: Option<u64>,
    pub confirm: bool,
    pub expected_sections_leaving: Option<usize>,
    pub expected_section_ids: &'a [u64],
    pub allow_groups_lost: bool,
    pub allow_links_cut: bool,
}

fn parse_u64_id(val: &Value) -> Option<u64> {
    val.as_u64()
        .or_else(|| val.as_str().and_then(|s| s.parse::<u64>().ok()))
}

fn collect_nearby_assembly_ids(nearby: &Value, ships: &Value) -> HashSet<String> {
    let mut ids = HashSet::new();
    for obj in nearby["objects"].as_array().into_iter().flatten() {
        if let Some(bid) = ghost_world::shapes::parse_id_string(&obj["ball_id"]) {
            ids.insert(bid);
        }
    }
    for ship in ships["ships"].as_array().into_iter().flatten() {
        if let Some(bid) = ghost_world::shapes::parse_id_string(&ship["ball_id"]) {
            ids.insert(bid);
        }
    }
    ids
}

fn find_new_detached_ship(
    result: &Value,
    nearby: &Value,
    ships: &Value,
    before_ids: &HashSet<String>,
    self_ball_id: Option<&str>,
) -> Option<Value> {
    let mut item_id = parse_u64_id(&result["new_ship_id"])
        .or_else(|| parse_u64_id(&result["creation_id"]))
        .or_else(|| parse_u64_id(&result["assembly_id"]))
        .or_else(|| parse_u64_id(&result["ship_item_id"]))
        .or_else(|| parse_u64_id(&result["item_id"]));
    let mut ball_id = ghost_world::shapes::parse_id_string(&result["ball_id"])
        .or_else(|| ghost_world::shapes::parse_id_string(&result["new_ball_id"]));
    let mut name = result["name"]
        .as_str()
        .or_else(|| result["ship_name"].as_str())
        .or_else(|| result["assembly_name"].as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let mut distance_m: Option<f64> = None;

    // Prefer a newly appeared ship/Assembly in list_ships (carries name and item_id/ball_id).
    let mut best_ship: Option<(&Value, bool)> = None;
    for ship in ships["ships"].as_array().into_iter().flatten() {
        let Some(bid) = ghost_world::shapes::parse_id_string(&ship["ball_id"]) else {
            continue;
        };
        if self_ball_id.is_some_and(|s| s == bid) {
            continue;
        }
        let matches_result = ball_id.as_deref() == Some(bid.as_str())
            || item_id.is_some_and(|want| {
                parse_u64_id(&ship["ship_item_id"]) == Some(want)
                    || parse_u64_id(&ship["item_id"]) == Some(want)
            });
        if !matches_result && (before_ids.contains(&bid) || ship["npc"] == true) {
            continue;
        }
        let d = ship["distance"].as_f64().unwrap_or(f64::INFINITY);
        let better = match best_ship {
            None => true,
            Some((_, true)) if !matches_result => false,
            Some((_, false)) if matches_result => true,
            Some((prev, _)) => d < prev["distance"].as_f64().unwrap_or(f64::INFINITY),
        };
        if better {
            best_ship = Some((ship, matches_result));
        }
    }
    if let Some((ship, _)) = best_ship {
        ball_id = ghost_world::shapes::parse_id_string(&ship["ball_id"]).or(ball_id);
        item_id = parse_u64_id(&ship["ship_item_id"])
            .or_else(|| parse_u64_id(&ship["item_id"]))
            .or(item_id);
        name = ship["name"]
            .as_str()
            .or_else(|| ship["ship_name"].as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or(name);
        distance_m = ship["distance"].as_f64().filter(|d| d.is_finite());
    }

    // Fall back to / enrich from list_nearby (covers unpiloted Assemblies not listed in list_ships).
    let mut best_obj: Option<(&Value, bool)> = None;
    for obj in nearby["objects"].as_array().into_iter().flatten() {
        let Some(bid) = ghost_world::shapes::parse_id_string(&obj["ball_id"]) else {
            continue;
        };
        if self_ball_id.is_some_and(|s| s == bid) {
            continue;
        }
        let is_assembly = obj["group_name"]
            .as_str()
            .is_some_and(|g| g.eq_ignore_ascii_case("Assembly"))
            || obj["category_name"]
                .as_str()
                .is_some_and(|c| c.eq_ignore_ascii_case("Assembly"))
            || obj["type_name"]
                .as_str()
                .is_some_and(|t| t.to_ascii_lowercase().contains("assembly"));
        let matches_result = ball_id.as_deref() == Some(bid.as_str())
            || item_id.is_some_and(|want| parse_u64_id(&obj["item_id"]) == Some(want));
        if !matches_result && (!is_assembly || before_ids.contains(&bid)) {
            continue;
        }
        let d = obj["distance"].as_f64().unwrap_or(f64::INFINITY);
        let better = match best_obj {
            None => true,
            Some((_, true)) if !matches_result => false,
            Some((_, false)) if matches_result => true,
            Some((prev, _)) => d < prev["distance"].as_f64().unwrap_or(f64::INFINITY),
        };
        if better {
            best_obj = Some((obj, matches_result));
        }
    }
    if let Some((obj, _)) = best_obj {
        ball_id = ball_id.or_else(|| ghost_world::shapes::parse_id_string(&obj["ball_id"]));
        item_id = item_id.or_else(|| parse_u64_id(&obj["item_id"]));
        name = name.or_else(|| {
            obj["name"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        });
        distance_m = distance_m.or_else(|| obj["distance"].as_f64().filter(|d| d.is_finite()));
    }

    if ball_id.is_none() && item_id.is_none() && name.is_none() {
        return None;
    }
    Some(json!({
        "ball_id": ball_id,
        "item_id": item_id,
        "name": name,
        "distance_m": distance_m.map(f64::round),
    }))
}

/// Executes `Step::DetachSection`: resolves `section_id` (from `section_id` or `module_id`) and
/// `connector_id` (explicit or single joint from `list_sections`), ALWAYS runs `confirm: false`
/// dry run first, logs the shared `detach_section` decision, and only commits `confirm: true`
/// when `params.confirm` is true and every dry-run guard passes (logging the new ship's `item_id`,
/// `ball_id`, and `name`).
pub async fn execute_detach_section(
    client: &mut impl GhostClient,
    params: &DetachSectionParams<'_>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    ensure_uncloaked(client, ctx, "detach_section").await?;
    if params.section_id.is_none() && params.module_id.is_none() {
        bail!("detach_section requires section_id or module_id");
    }
    if params.confirm
        && params.expected_sections_leaving.is_none()
        && params.expected_section_ids.is_empty()
    {
        bail!("detach_section with confirm: true requires expected_sections_leaving or expected_section_ids");
    }
    if params.expected_sections_leaving == Some(0) {
        bail!("detach_section expected_sections_leaving must be at least 1");
    }

    let section_id = match (params.section_id, params.module_id) {
        (Some(sid), None) => sid,
        (explicit_sid, Some(mid)) => {
            let modules = client.call("list_modules", json!({})).await?;
            let found = modules["modules"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|m| parse_u64_id(&m["module_id"]) == Some(mid))
                .with_context(|| format!("detach_section: module_id {mid} not found in list_modules"))?;
            let mod_sid = parse_u64_id(&found["placement"]["section_id"])
                .or_else(|| parse_u64_id(&found["section_id"]))
                .with_context(|| format!("detach_section: module_id {mid} has no placement.section_id"))?;
            if let Some(sid) = explicit_sid
                && sid != mod_sid
            {
                bail!("detach_section: module_id {mid} is on section {mod_sid}, not {sid}");
            }
            mod_sid
        }
        (None, None) => unreachable!(),
    };

    let connector_id = match params.connector_id {
        Some(cid) => cid,
        None => {
            let current_sections = sections(client, ctx).await??;
            let sec = current_sections
                .iter()
                .find(|s| parse_u64_id(&s["section_id"]) == Some(section_id))
                .with_context(|| {
                    format!("detach_section: section {section_id} not found in list_sections")
                })?;
            let joints = sec["joints"]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            if joints.is_empty() {
                bail!("detach_section: section {section_id} has no joints in list_sections");
            }
            if joints.len() > 1 {
                let choices: Vec<String> = joints
                    .iter()
                    .map(|j| {
                        format!(
                            "connector={} -> section {}",
                            parse_u64_id(&j["connector"])
                                .or_else(|| parse_u64_id(&j["connector_id"]))
                                .unwrap_or(0),
                            parse_u64_id(&j["section_id"]).unwrap_or(0),
                        )
                    })
                    .collect();
                bail!(
                    "detach_section: section {section_id} has {} joints ({}); pass connector_id explicitly",
                    joints.len(),
                    choices.join(", ")
                );
            }
            parse_u64_id(&joints[0]["connector"])
                .or_else(|| parse_u64_id(&joints[0]["connector_id"]))
                .with_context(|| {
                    format!("detach_section: joint on section {section_id} has no connector id")
                })?
        }
    };

    let dry_args = json!({
        "section_id": section_id,
        "connector_id": connector_id,
        "confirm": false,
    });
    let (preview, preview_message) = match client.call("detach_section", dry_args).await {
        Ok(val) if val.get("sections_leaving").and_then(Value::as_array).is_some() => (val, None),
        Ok(val) => bail!("detach_section dry run returned unexpected payload without sections_leaving: {val}"),
        Err(err) => match extract_detach_preview(&err) {
            Some(parsed) => parsed,
            None => return Err(err.context("detach_section dry run failed")),
        },
    };

    if !params.confirm {
        let leaving_raw = preview["sections_leaving"].as_array().cloned().unwrap_or_default();
        let modules_leaving = preview["modules_leaving"].as_array().cloned().unwrap_or_default();
        let groups_lost = preview["groups_lost"].as_array().cloned().unwrap_or_default();
        let links_cut = preview["links_cut"].as_array().cloned().unwrap_or_default();
        let detail = json!({
            "confirmed": false,
            "section_id": section_id,
            "connector_id": connector_id,
            "message": preview_message,
            "sections_leaving": leaving_raw,
            "modules_leaving": modules_leaving,
            "groups_lost": groups_lost,
            "links_cut": links_cut,
            "preview": preview,
        });
        ctx.options.log_decision("detach_section", detail.clone());
        return Ok(detail);
    }

    let leaving_raw = preview["sections_leaving"]
        .as_array()
        .context("detach_section dry run missing sections_leaving array")?;
    let leaving_ids = extract_section_ids(leaving_raw);
    let modules_leaving = preview["modules_leaving"].as_array().cloned().unwrap_or_default();
    let groups_lost = preview["groups_lost"].as_array().cloned().unwrap_or_default();
    let links_cut = preview["links_cut"].as_array().cloned().unwrap_or_default();

    if let Some(want_n) = params.expected_sections_leaving
        && leaving_raw.len() != want_n
    {
        bail!(
            "detach_section dry run aborted: expected {want_n} section(s) leaving, got {} ({leaving_ids:?})",
            leaving_raw.len()
        );
    }
    if !params.expected_section_ids.is_empty() {
        let want_set: HashSet<u64> = params.expected_section_ids.iter().copied().collect();
        let got_set: HashSet<u64> = leaving_ids.iter().copied().collect();
        if got_set != want_set {
            bail!(
                "detach_section dry run aborted: expected section IDs {:?}, got {leaving_ids:?}",
                params.expected_section_ids
            );
        }
    }
    if !params.allow_groups_lost && !groups_lost.is_empty() {
        bail!("detach_section dry run aborted: groups_lost is non-empty ({groups_lost:?})");
    }
    if !params.allow_links_cut && !links_cut.is_empty() {
        bail!("detach_section dry run aborted: links_cut is non-empty ({links_cut:?})");
    }

    let self_ball_id = client
        .call("get_ship_state", json!({}))
        .await
        .ok()
        .and_then(|s| ghost_world::shapes::parse_id_string(&s["ball_id"]));
    let before_nearby = client
        .call("list_nearby", json!({"distance": 50_000.0}))
        .await
        .unwrap_or_default();
    let before_ships = client.call("list_ships", json!({})).await.unwrap_or_default();
    let before_ids = collect_nearby_assembly_ids(&before_nearby, &before_ships);

    let confirm_args = json!({
        "section_id": section_id,
        "connector_id": connector_id,
        "confirm": true,
    });
    let result = call_with_fit_retry(client, "detach_section", confirm_args, ctx).await?;
    // The hull may be another one from now on. Which Sections are gone is noted once that is seen.
    if let Some(mut kept) = client.kept() {
        kept.note_cut_ordered();
    }
    // Confirmed by the modules, not by the Sections: right after the hull changed, the game takes long to list those.
    let leaving: HashSet<u64> = modules_leaving
        .iter()
        .filter_map(|m| parse_u64_id(&m["module_id"]).or_else(|| parse_u64_id(m)))
        .collect();
    let are_gone =
        |mods: &[Value]| !mods.iter().filter_map(|m| parse_u64_id(&m["module_id"])).any(|id| leaving.contains(&id));
    let has_left = !leaving.is_empty() && wait_for_module_change(client, ctx, are_gone).await;

    let poll = up_to(Duration::from_secs(1), ctx.options.poll_interval);
    let mut new_ship = None;
    for attempt in 0..6 {
        let after_nearby = client
            .call("list_nearby", json!({"distance": 50_000.0}))
            .await
            .unwrap_or_default();
        let after_ships = client.call("list_ships", json!({})).await.unwrap_or_default();
        new_ship = find_new_detached_ship(
            &result,
            &after_nearby,
            &after_ships,
            &before_ids,
            self_ball_id.as_deref(),
        );
        if new_ship
            .as_ref()
            .is_some_and(|s| s["name"].as_str().is_some() && s["ball_id"].as_str().is_some())
        {
            break;
        }
        if attempt + 1 < 6 && !poll.is_zero() {
            let _ = ctx
                .watch(client, &["object_added"], poll, "finding detached assembly")
                .await;
        } else {
            break;
        }
    }

    let not_seen = if has_left {
        None
    } else {
        // The game may have taken its time, or refused the detach after its answer.
        let last = if leaving.is_empty() { None } else { modules(client).await.ok() };
        // Only what is listed around the ship has a distance. The rest comes from the answer to the order.
        let is_listed = new_ship.as_ref().is_some_and(|ship| !ship["distance_m"].is_null());
        match last.map(|mods| are_gone(&mods)) {
            Some(true) => None,
            Some(false) => Some(format!(
                "list_modules still shows modules of section {section_id} ({leaving_ids:?}); the change may still sit in the ship's fitting draft and hold back every later fitting change"
            )),
            None if is_listed => None,
            None => Some(format!(
                "neither list_modules nor list_ships shows that section {section_id} ({leaving_ids:?}) has left; the change may still sit in the ship's fitting draft and hold back every later fitting change"
            )),
        }
    };
    if not_seen.is_none()
        && let Some(mut kept) = client.kept()
    {
        kept.note_cut(&leaving_ids);
    }

    let detail = json!({
        "confirmed": not_seen.is_none(),
        "reason": not_seen,
        "section_id": section_id,
        "connector_id": connector_id,
        "sections_leaving": leaving_raw,
        "modules_leaving": modules_leaving,
        "groups_lost": groups_lost,
        "links_cut": links_cut,
        "new_ship": new_ship,
        "result": result,
    });
    ctx.options.log_decision("detach_section", detail.clone());
    Ok(detail)
}

/// Executes `Step::LinkModules`.
pub async fn execute_link_modules(
    client: &mut impl GhostClient,
    source: &ModuleTarget,
    target: &ModuleTarget,
    swap_off: Option<&ModuleTarget>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    ensure_uncloaked(client, ctx, "link_modules").await?;
    let src = resolve_module(client, source).await?;
    let dst = resolve_module(client, target).await?;
    let mut order = json!({
        "source_id": src.module_id,
        "target_id": dst.module_id,
    });
    if let Some(old) = swap_off {
        let resolved_old = resolve_module(client, old).await?;
        order["swap_off"] = resolved_old.module_id;
    }
    let result = match call_with_fit_retry(client, "link_modules", order, ctx).await {
        Ok(res) => res,
        Err(err) => {
            let msg = format!("{err:#}").to_ascii_lowercase();
            if msg.contains("linked already") || msg.contains("already linked") {
                return Ok(json!({
                    "source_id": src.module_id,
                    "target_id": dst.module_id,
                    "already_linked": true,
                }));
            }
            return Err(err);
        }
    };
    Ok(json!({
        "source_id": src.module_id,
        "target_id": dst.module_id,
        "result": result,
    }))
}

/// Executes `Step::UnlinkModules`.
pub async fn execute_unlink_modules(
    client: &mut impl GhostClient,
    source: &ModuleTarget,
    target: &ModuleTarget,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    ensure_uncloaked(client, ctx, "unlink_modules").await?;
    let src = resolve_module(client, source).await?;
    let dst = resolve_module(client, target).await?;
    let order = json!({
        "source_id": src.module_id,
        "target_id": dst.module_id,
    });
    let result = call_with_fit_retry(client, "unlink_modules", order, ctx).await?;
    Ok(json!({
        "source_id": src.module_id,
        "target_id": dst.module_id,
        "result": result,
    }))
}

/// Executes `Step::MoveCargo` with `merged: true`: moves goods of one type (or a specific
/// `item_id`), up to `quantity`, out of the holds on the `merged` Sections into the ship's own
/// holds. Goods already in the ship's own holds are left where they are.
pub async fn execute_move_cargo_merged(
    client: &mut impl GhostClient,
    item_type: Option<&str>,
    item_id: Option<u64>,
    quantity: Option<f64>,
    merged: &[u64],
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    if let Some(q) = quantity
        && (!q.is_finite() || q <= 0.0)
    {
        bail!("move_cargo quantity must be finite and above 0");
    }
    let item_type = item_type.map(str::trim).filter(|s| !s.is_empty());
    if item_id.is_none() && item_type.is_none() {
        bail!("move_cargo requires type or item_id");
    }
    if merged.is_empty() {
        bail!(NO_MERGED_SECTIONS);
    }
    ensure_uncloaked(client, ctx, "move_cargo").await?;
    let all_mods = modules(client).await?;
    let cargo = client.call("list_cargo", json!({})).await?;
    let (merged_holds, mut own_holds) = partition_merged_holds(&cargo, &all_mods, merged);

    let mut sources: Vec<(u64, u64, String, f64, Option<f64>)> = cargo["items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|i| {
            let cid = parse_u64_id(&i["container_id"])?;
            if !merged_holds.contains(&cid) {
                return None;
            }
            let id = parse_u64_id(&i["item_id"])?;
            let qty = i["quantity"].as_f64().filter(|q| q.is_finite() && *q > 1e-6)?;
            let name = i["type_name"].as_str().unwrap_or("").to_owned();
            let matched = match (item_id, item_type) {
                (Some(want_id), _) => id == want_id,
                (None, Some(want_ty)) => name.eq_ignore_ascii_case(want_ty),
                (None, None) => false,
            };
            if !matched {
                return None;
            }
            let unit_vol = item_volume_m3(i).map(|v| v / qty);
            Some((cid, id, name, qty, unit_vol))
        })
        .collect();
    sources.sort_by_key(|(cid, id, _, _, _)| (*cid, *id));

    if sources.is_empty() {
        return Ok(json!({
            "type": item_type,
            "item_id": item_id,
            "merged_section_ids": merged,
            "moved": 0.0,
            "stayed": 0.0,
            "remaining_in_merged": 0.0,
            "moves": 0,
            "moved_all": true,
            "already_there": true,
        }));
    }

    let total_in_merged: f64 = sources.iter().map(|(_, _, _, qty, _)| *qty).sum();
    let target_total = quantity.map_or(total_in_merged, |q| q.min(total_in_merged));
    let mut rem_want = target_total;
    let mut total_moved = 0.0;
    let mut total_moves = 0usize;

    for (_, src_id, name, stack_qty, unit_vol) in sources {
        if rem_want <= 1e-6 {
            break;
        }
        let want_from_stack = rem_want.min(stack_qty);
        let (moved, moves) = move_stack_to_own_holds(
            client,
            src_id,
            &name,
            stack_qty,
            want_from_stack,
            unit_vol,
            &mut own_holds,
            ctx,
        )
        .await?;
        total_moved += moved;
        total_moves += moves;
        rem_want -= moved;
        if moved < want_from_stack - 1e-6 {
            break;
        }
    }

    let stayed = (target_total - total_moved).max(0.0);
    let remaining_in_merged = (total_in_merged - total_moved).max(0.0);
    let mut out = json!({
        "type": item_type,
        "item_id": item_id,
        "merged_section_ids": merged,
        "moved": total_moved,
        "stayed": stayed,
        "remaining_in_merged": remaining_in_merged,
        "moves": total_moves,
        "moved_all": stayed <= 1e-6,
    });
    if stayed > 1e-6 {
        out["message"] = json!(format!(
            "moved {total_moved} of {target_total}, {stayed} stayed in the merged Sections' holds"
        ));
    }
    Ok(out)
}

/// Executes `Step::MoveCargo`: moves a stack (or partial quantity) into a target ship container via `move_to_container`.
pub async fn execute_move_cargo(
    client: &mut impl GhostClient,
    item_type: Option<&str>,
    item_id: Option<u64>,
    container_id: Option<u64>,
    container_name: Option<&str>,
    quantity: Option<f64>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    ensure_uncloaked(client, ctx, "move_cargo").await?;
    if let Some(q) = quantity
        && (!q.is_finite() || q <= 0.0)
    {
        bail!("move_cargo quantity must be finite and above 0");
    }
    let cargo = client.call("list_cargo", json!({})).await?;
    let containers = cargo["containers"].as_array().cloned().unwrap_or_default();
    let dest_id = match (container_id, container_name.map(str::trim).filter(|s| !s.is_empty())) {
        (Some(id), _) => id,
        (None, Some(name)) => {
            let exact = containers.iter().find(|c| {
                c["name"]
                    .as_str()
                    .is_some_and(|n| n.eq_ignore_ascii_case(name))
            });
            let found = exact.or_else(|| {
                let needle = name.to_ascii_lowercase();
                containers.iter().find(|c| {
                    c["name"]
                        .as_str()
                        .is_some_and(|n| n.to_ascii_lowercase().contains(&needle))
                })
            });
            found
                .and_then(|c| c["container_id"].as_u64().or_else(|| c["item_id"].as_u64()))
                .with_context(|| format!("no ship container matching \"{name}\" in list_cargo"))?
        }
        (None, None) => bail!("move_cargo requires container_id or container"),
    };

    let items = cargo["items"].as_array().cloned().unwrap_or_default();
    let (src_id, src_qty, src_label): (u64, Option<f64>, String) =
        match (item_id, item_type.map(str::trim).filter(|s| !s.is_empty())) {
            (Some(id), _) => {
                let found = items.iter().find(|i| i["item_id"].as_u64() == Some(id));
                if let Some(it) = found
                    && it["container_id"].as_u64() == Some(dest_id)
                {
                    return Ok(json!({"item_id": id, "container_id": dest_id, "moved": false, "already_there": true}));
                }
                let qty = found.and_then(|it| it["quantity"].as_f64());
                let label = found
                    .and_then(|it| it["type_name"].as_str())
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("item {id}"));
                (id, qty, label)
            }
            (None, Some(ty)) => {
                let matching: Vec<&Value> = items
                    .iter()
                    .filter(|i| {
                        i["type_name"]
                            .as_str()
                            .is_some_and(|n| n.eq_ignore_ascii_case(ty))
                    })
                    .collect();
                if matching.is_empty() {
                    bail!("no \"{ty}\" found in cargo");
                }
                let outside: Vec<&Value> = matching
                    .into_iter()
                    .filter(|i| i["container_id"].as_u64() != Some(dest_id))
                    .collect();
                if outside.is_empty() {
                    return Ok(json!({"type": ty, "container_id": dest_id, "moved": false, "already_there": true}));
                }
                let picked = if let Some(need) = quantity {
                    outside
                        .iter()
                        .copied()
                        .find(|i| i["quantity"].as_f64().unwrap_or(0.0) >= need)
                        .or_else(|| {
                            outside.iter().copied().find(|i| {
                                i["quantity"]
                                    .as_f64()
                                    .is_some_and(|q| gmind_spec::step::resolve_hold_amount(need, q).is_some())
                            })
                        })
                        .or_else(|| {
                            outside.iter().copied().max_by(|a, b| {
                                a["quantity"]
                                    .as_f64()
                                    .unwrap_or(0.0)
                                    .total_cmp(&b["quantity"].as_f64().unwrap_or(0.0))
                            })
                        })
                } else {
                    outside.iter().copied().max_by(|a, b| {
                        a["quantity"]
                            .as_f64()
                            .unwrap_or(0.0)
                            .total_cmp(&b["quantity"].as_f64().unwrap_or(0.0))
                    })
                };
                let stack = picked.with_context(|| format!("no \"{ty}\" found in cargo"))?;
                let id = stack["item_id"]
                    .as_u64()
                    .with_context(|| format!("matched cargo stack for \"{ty}\" has no integer item_id"))?;
                (id, stack["quantity"].as_f64(), ty.to_owned())
            }
            (None, None) => bail!("move_cargo requires type or item_id"),
        };

    let mut order = json!({
        "item_id": src_id,
        "container_id": dest_id,
    });
    if let Some(q) = quantity {
        if let Some(have) = src_qty {
            let resolved = gmind_spec::step::resolve_hold_amount(q, have)
                .with_context(|| format!("only {have:.3} \"{src_label}\" in cargo, not {q:.3}"))?;
            // Only pass an explicit split quantity when moving strictly less than the stack;
            // when a rounded-up request clamps to the full stack (`have < q`), move the stack whole.
            if q <= have {
                order["quantity"] = json!(resolved);
            }
        } else {
            order["quantity"] = json!(q);
        }
    }
    let result = call_with_fit_retry(client, "move_to_container", order, ctx).await?;
    if result["pending"] == true {
        let delay = ctx.options.poll_interval.min(Duration::from_millis(250));
        for _ in 0..FIT_CONFIRM_POLLS {
            if let Ok(now) = client.call("list_cargo", json!({})).await {
                let moved = now["items"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|i| i["item_id"].as_u64() == Some(src_id) && i["container_id"].as_u64() == Some(dest_id))
                    || !now["items"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .any(|i| i["item_id"].as_u64() == Some(src_id));
                if moved {
                    break;
                }
            }
            fit_delay(delay).await;
        }
    }
    Ok(json!({
        "item_id": src_id,
        "container_id": dest_id,
        "moved": true,
        "result": result,
    }))
}

/// Executes `Step::MergeSection`: ALWAYS inspects `get_merge_preview` for exterior ceiling and load safety before calling `merge_section`.
pub async fn execute_merge_section(
    client: &mut impl GhostClient,
    ball_id: Option<&str>,
    max_exterior: Option<u64>,
    allow_overloaded: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    ensure_uncloaked(client, ctx, "merge_section").await?;
    let before = sections(client, ctx).await?;
    let mut args = json!({});
    if let Some(bid) = ball_id.map(str::trim).filter(|s| !s.is_empty()) {
        args["ball_id"] = crate::resolve::ball_id_json_value(bid);
    }

    let preview = client
        .call("get_merge_preview", args.clone())
        .await
        .context("get_merge_preview failed")?;

    if preview["mergeable"] == false {
        let why = preview["refusal_text"]
            .as_str()
            .or_else(|| preview["refusal"].as_str())
            .unwrap_or("merge preview marked not mergeable");
        if preview["refusal"] == "CreationError_MergeNotSectionPorts" {
            bail!("merge_section aborted by get_merge_preview: {why} (dock at a connector instead, with connect: true)");
        }
        bail!("merge_section aborted by get_merge_preview: {why}");
    }
    if let Some(refusal) = preview["refusal"].as_str().filter(|s| !s.is_empty()) {
        let text = preview["refusal_text"].as_str().unwrap_or(refusal);
        bail!("merge_section aborted by get_merge_preview: {refusal} ({text})");
    }
    if preview["blockers"]
        .as_array()
        .is_some_and(|b| !b.is_empty())
    {
        bail!("merge_section aborted by get_merge_preview blockers: {}", preview["blockers"]);
    }

    let ext_obj = if preview["exterior_modules"].is_object() {
        &preview["exterior_modules"]
    } else {
        &preview["exterior"]
    };
    let ext_after = ext_obj["after"].as_u64();
    let ext_limit = ext_obj["limit"].as_u64();
    let cap = max_exterior
        .unwrap_or(15)
        .min(ext_limit.unwrap_or(u64::MAX));
    if let Some(after) = ext_after
        && after > cap
    {
        bail!("merge_section aborted: exterior modules after merge ({after}) exceed limit ({cap})");
    }

    let mut load_marks: Vec<&str> = Vec::new();
    if let Some(mark) = preview["load_mark"].as_str().filter(|s| !s.is_empty()) {
        load_marks.push(mark);
    }
    for sec in preview["sections"].as_array().into_iter().flatten() {
        if let Some(mark) = sec["load_mark"].as_str().filter(|s| !s.is_empty()) {
            load_marks.push(mark);
        }
    }
    for mark in load_marks {
        let lower = mark.to_ascii_lowercase();
        if lower.contains("critical") {
            bail!("merge_section aborted: merge preview reports critical load ({mark})");
        }
        if !allow_overloaded && lower.contains("overloaded") {
            bail!("merge_section aborted: merge preview reports overloaded load ({mark})");
        }
    }

    let result = call_with_fit_retry(client, "merge_section", args, ctx).await?;
    if let Some(mut kept) = client.kept() {
        kept.note_grown();
    }
    // Sections keep their ids through a merge, so the ids that are new are the ones it brought.
    let (new_ids, unknown) = sections_that_came(client, before, ctx).await?;

    Ok(json!({
        "preview": preview,
        "result": result,
        "new_section_ids": new_ids,
        "reason": unknown,
    }))
}

async fn in_the_hold(client: &mut impl GhostClient, module_type: &str) -> Result<Value> {
    let item_id = find_cargo_item(client, module_type).await?;
    item_id.with_context(|| format!("no \"{module_type}\" found in cargo"))
}

fn hint_install_side_error(err: anyhow::Error, exterior_step: bool) -> anyhow::Error {
    let text = format!("{err:#}");
    let low = text.to_ascii_lowercase();
    if !exterior_step && low.contains("not an interior module") {
        err.context("use install_exterior instead of install for exterior modules")
    } else if exterior_step && low.contains("not an exterior module") {
        err.context("use install instead of install_exterior for interior modules")
    } else {
        err
    }
}

/// Finds a matching interior placement spot via `list_fit_spots`, paging when looking for an exact spot.
async fn find_interior_spot(
    client: &mut impl GhostClient,
    item_id: &Value,
    section_id: Option<u64>,
    want_spot: Option<&InteriorSpot>,
) -> Result<Option<Value>> {
    let tipped = want_spot.is_some_and(|w| {
        w.tip_x.unwrap_or(0) != 0 || w.tip_y.unwrap_or(0) != 0
    });
    let matches_want = |spot: &Value, want: &InteriorSpot| {
        spot["section_id"].as_u64() == Some(want.section_id)
            && spot["level"].as_i64() == Some(want.level)
            && spot["x"].as_i64() == Some(want.x)
            && spot["y"].as_i64() == Some(want.y)
            && want.rotation.is_none_or(|r| spot["rotation"].as_i64() == Some(r))
            && spot["tip_x"].as_i64().unwrap_or(0) == want.tip_x.unwrap_or(0)
            && spot["tip_y"].as_i64().unwrap_or(0) == want.tip_y.unwrap_or(0)
    };

    let mut offset: usize = 0;
    while offset < 6_000 {
        let mut order = json!({"item_id": item_id});
        if let Some(sid) = section_id {
            order["section_id"] = json!(sid);
        }
        if let Some(want) = want_spot {
            order["level"] = json!(want.level);
        }
        if tipped {
            order["tipped"] = json!(true);
        }
        if offset > 0 {
            order["offset"] = json!(offset);
        }
        let page = client
            .call("list_fit_spots", order)
            .await
            .map_err(|err| hint_install_side_error(err, false))?;
        let listed = page["spots"].as_array().cloned().unwrap_or_default();
        let count = listed.len();
        let truncated = page["truncated"].as_bool();
        match want_spot {
            Some(want) => {
                if let Some(found) = listed.into_iter().find(|spot| matches_want(spot, want)) {
                    return Ok(Some(found));
                }
            }
            None => {
                if let Some(found) = listed
                    .into_iter()
                    .find(|spot| section_id.is_none_or(|sid| parse_u64_id(&spot["section_id"]) == Some(sid)))
                {
                    return Ok(Some(found));
                }
            }
        }
        if count == 0 || truncated == Some(false) || (truncated.is_none() && count < 60) {
            break;
        }
        offset = offset.saturating_add(count);
    }
    Ok(None)
}

/// Fits an interior item (cargo stack or negative builder `module_id`) onto an optional section/spot.
pub async fn fit_inside_at(
    client: &mut impl GhostClient,
    item_id: &Value,
    section_id: Option<u64>,
    want_spot: Option<&InteriorSpot>,
    verify_power: bool,
) -> Result<Option<(Value, Value)>> {
    if verify_power {
        check_power(client, item_id).await?;
    }
    let Some(spot) = find_interior_spot(client, item_id, section_id, want_spot).await? else {
        return Ok(None);
    };
    let mut order = json!({
        "item_id": item_id,
        "section_id": spot["section_id"],
        "level": spot["level"],
        "rotation": spot["rotation"],
        "x": spot["x"],
        "y": spot["y"],
    });
    if let Some(tx) = spot["tip_x"].as_i64().filter(|&v| v != 0) {
        order["tip_x"] = json!(tx);
    }
    if let Some(ty) = spot["tip_y"].as_i64().filter(|&v| v != 0) {
        order["tip_y"] = json!(ty);
    }
    let reply = client
        .call("install_module", order)
        .await
        .map_err(|err| hint_install_side_error(err, false))?;
    Ok(Some((spot, reply)))
}

/// Fits an item of the hold into the first place for it inside the ship. `None` when there is none.
pub async fn fit_inside(client: &mut impl GhostClient, item_id: &Value) -> Result<Option<Value>> {
    Ok(fit_inside_at(client, item_id, None, None, true).await?.map(|(_, reply)| reply))
}

/// Attempts to fit a finished interior module straight from a printer/assembler onto the ship
/// using negative `module_id` (`-builder_id`), matching `install { from_module }`.
///
/// Returns:
/// - `Ok(Some((spot, reply)))` when installed directly from the machine (no `collect_output` needed),
/// - `Ok(None)` when `module_id` is not a positive integer or `list_fit_spots` reported no spot on the hull,
/// - `Err(err)` when direct-from-machine fitting failed or is unsupported for this output/client.
pub async fn fit_from_machine(
    client: &mut impl GhostClient,
    module_id: &Value,
    poll_interval: Duration,
) -> Result<Option<(Value, Value)>> {
    let Some(builder_id) = module_id
        .as_i64()
        .or_else(|| module_id.as_str().and_then(|s| s.parse::<i64>().ok()))
        .filter(|&id| id > 0)
    else {
        return Ok(None);
    };
    let item_id = json!(-builder_id);
    let delay = poll_interval.min(Duration::from_millis(500));
    for attempt in 0..=FIT_BUSY_RETRIES {
        match fit_inside_at(client, &item_id, None, None, false).await {
            Ok(res) => return Ok(res),
            Err(err) if is_fit_busy(&err) && attempt < FIT_BUSY_RETRIES => {
                fit_delay(delay).await;
            }
            Err(err) => return Err(err),
        }
    }
    Ok(None)
}

/// Result of [`fit_outside_named`], carrying diagnostic spot counts, seen sections, and seen
/// facings when no spot matches so callers can explain why placement failed.
pub enum ExteriorFitOutcome {
    Fitted(Value, Value),
    NoSpot {
        total_listed: usize,
        facings: Vec<String>,
        sections: Vec<u64>,
    },
}

/// Fits an item of the hold onto the outside of the ship, at `want_spot` when one is given (must
/// match one of the spots returned by `list_exterior_spots`), or else as near to a module that is
/// online as it goes, and on a side that faces `facing` when one is given. Returns the place and
/// the game's reply, or `None` when there is no such place.
#[doc(hidden)]
pub async fn fit_outside(
    client: &mut impl GhostClient,
    item_id: &Value,
    facing: Option<&str>,
    want_spot: Option<&ExteriorSpot>,
) -> Result<Option<(Value, Value)>> {
    match fit_outside_named_excluding(client, item_id, None, facing, None, want_spot, &[], &mut SpotLists::new()).await? {
        ExteriorFitOutcome::Fitted(spot, reply) => Ok(Some((spot, reply))),
        ExteriorFitOutcome::NoSpot { .. } => Ok(None),
    }
}

/// The free spots on the outside for one module, by the Section that the game was asked for, or `None` for all of them.
pub type SpotLists = std::collections::BTreeMap<Option<u64>, Vec<Value>>;

/// Lists the spots of one Section, or of the whole ship, unless `known` has them. The game works out every spot of
/// the ship anew for each page, half a second on a ship of nine Sections, so one Section costs a fraction of them all.
/// Stops at a spot that is `wanted`.
async fn list_spots(
    client: &mut impl GhostClient,
    item_id: &Value,
    section_id: Option<u64>,
    wanted: impl Fn(&Value) -> bool,
    known: &mut SpotLists,
) -> Result<()> {
    if known.contains_key(&section_id) || known.contains_key(&None) {
        return Ok(());
    }
    let mut spots: Vec<Value> = Vec::new();
    while spots.len() < 6_000 {
        let mut order = json!({"item_id": item_id, "offset": spots.len()});
        if let Some(id) = section_id {
            order["section_id"] = json!(id);
        }
        let page = client
            .call("list_exterior_spots", order)
            .await
            .map_err(|err| hint_install_side_error(err, true))?;
        let listed = page["spots"].as_array().cloned().unwrap_or_default();
        let (count, truncated) = (listed.len(), page["truncated"].as_bool());
        let is_found = listed.iter().any(&wanted);
        spots.extend(listed);
        if is_found || count == 0 || truncated == Some(false) || (truncated.is_none() && count < 60) {
            break;
        }
    }
    known.insert(section_id, spots);
    Ok(())
}

/// Same as [`fit_outside`], additionally filtering to `section_id` when given, preferring the
/// `(section_id, facing)` of already-online same-type (or aft-constrained) modules, excluding
/// previously rejected `(section_id, facing)` pairs, and returning spot/section/facing diagnostics.
/// `known` keeps the listed spots for another attempt with the same type of module on the same ship.
#[allow(clippy::too_many_arguments)]
pub async fn fit_outside_named_excluding(
    client: &mut impl GhostClient,
    item_id: &Value,
    module_type: Option<&str>,
    facing: Option<&str>,
    section_id: Option<u64>,
    want_spot: Option<&ExteriorSpot>,
    excluded: &[SectionFacing],
    known: &mut SpotLists,
) -> Result<ExteriorFitOutcome> {
    check_power(client, item_id).await?;
    let place = |at: &Value| {
        Some((at["section_id"].as_u64()?, at["level"].as_i64()?, at["x"].as_i64()?, at["y"].as_i64()?))
    };
    // The game finds the spots of the whole hull before it says that the ship carries no more, so it is not asked then.
    let listed = client.call("list_modules", json!({})).await.unwrap_or_default();
    if let (Some(count), Some(most)) = (listed["exterior_count"].as_u64(), listed["exterior_ceiling"].as_u64())
        && count >= most
    {
        bail!("The ship carries {count} exterior modules, the most it can ({most})");
    }
    let fitted = if want_spot.is_none() { listed["modules"].as_array().cloned().unwrap_or_default() } else { Vec::new() };
    let online: Vec<_> = fitted
        .iter()
        .filter(|m| m["online"] == true)
        .filter_map(|m| place(&m["placement"]))
        .collect();
    struct FittedEmitter {
        facing: Option<String>,
        pos: Option<(u64, i64, i64, i64)>,
    }
    let spread_emitters = facing.is_none() && module_type.is_some_and(is_cast_emitter_name);
    let aft_constrained = module_type.is_some_and(is_aft_constrained_name);
    let existing_emitters: Vec<FittedEmitter> = if spread_emitters {
        fitted
            .iter()
            .filter(|m| m["type_name"].as_str().is_some_and(is_cast_emitter_name))
            .map(|m| FittedEmitter {
                facing: m["placement"]["facing"].as_str().map(|s| s.to_ascii_lowercase()),
                pos: place(&m["placement"]),
            })
            .collect()
    } else {
        Vec::new()
    };
    let preferred_section_facings: Vec<SectionFacing> = match module_type {
        Some(want_type) if !spread_emitters && (facing.is_none() || (aft_constrained && section_id.is_none())) => {
            fitted
                .iter()
                .filter(|m| {
                    m["online"] == true
                        && m["type_name"].as_str().is_some_and(|t| {
                            t.eq_ignore_ascii_case(want_type)
                                || (aft_constrained && is_aft_constrained_name(t))
                        })
                })
                .filter_map(|m| {
                    let face = m["placement"]["facing"].as_str()?.to_ascii_lowercase();
                    let sec = parse_u64_id(&m["placement"]["section_id"]);
                    let key = (sec, face);
                    (!excluded.contains(&key)).then_some(key)
                })
                .collect()
        }
        _ => Vec::new(),
    };

    let spot_rotation = |spot: &Value| spot["quarter_turns"].as_i64().or_else(|| spot["rotation"].as_i64());
    let matches_want = |spot: &Value, want: &ExteriorSpot| {
        place(spot) == Some((want.section_id, want.level, want.x, want.y))
            && want.rotation.is_none_or(|rot| spot_rotation(spot) == Some(rot))
    };

    let section_facing =
        |spot: &Value| (parse_u64_id(&spot["section_id"]), spot["facing"].as_str().unwrap_or("").to_ascii_lowercase());
    let want_section = want_spot.map(|s| s.section_id).or(section_id);
    let is_wanted = |spot: &Value| want_spot.is_some_and(|want| matches_want(spot, want));
    let is_open = |spot: &Value| {
        let at = section_facing(spot);
        want_section.is_none_or(|sid| at.0 == Some(sid))
            && facing.is_none_or(|f| at.1.eq_ignore_ascii_case(f))
            && if want_spot.is_some() { is_wanted(spot) } else { !excluded.contains(&at) }
    };
    // A spot beside a module that already works there wins over all others, so its Section is enough when it has one.
    let is_best = |spot: &Value| want_section.is_some() || preferred_section_facings.contains(&section_facing(spot));
    let mut near: Vec<Option<u64>> = match want_section {
        Some(_) => vec![want_section],
        None => preferred_section_facings.iter().map(|at| at.0).filter(Option::is_some).collect(),
    };
    near.sort_unstable();
    near.dedup();
    let mut spots: Vec<Value> = Vec::new();
    for asked in [near, vec![None]] {
        for section in &asked {
            list_spots(client, item_id, *section, is_wanted, known).await?;
        }
        let all = if known.contains_key(&None) { vec![None] } else { asked };
        let listed = all.iter().filter_map(|section| known.get(section)).flatten();
        spots = listed.filter(|spot| is_open(spot)).cloned().collect();
        if spots.iter().any(is_best) {
            break;
        }
    }
    let chosen = match want_spot {
        Some(_) => spots.into_iter().next(),
        None => {
            let way_to_power = |spot: &Value| {
                let (section, level, x, y) = place(spot)?;
                let near = online.iter().filter(|at| at.0 == section);
                near.map(|at| (at.1 - level).abs() * 100 + (at.2 - x).abs() + (at.3 - y).abs()).min()
            };
            if spread_emitters && !existing_emitters.is_empty() {
                spots.into_iter().min_by_key(|spot| {
                    let face = spot["facing"].as_str().unwrap_or("").to_ascii_lowercase();
                    let same_face = existing_emitters
                        .iter()
                        .filter(|e| e.facing.as_deref() == Some(face.as_str()))
                        .count();
                    let is_opposite = same_face == 0
                        && existing_emitters
                            .iter()
                            .filter_map(|e| e.facing.as_deref().and_then(opposite_facing))
                            .any(|opp| opp == face);
                    let opposite_rank: u8 = if is_opposite { 0 } else { 1 };
                    let min_dist = place(spot)
                        .and_then(|(sec, lvl, x, y)| {
                            existing_emitters
                                .iter()
                                .filter_map(|e| e.pos)
                                .map(|(es, el, ex, ey)| {
                                    if es != sec {
                                        10_000
                                    } else {
                                        (el - lvl).abs() * 100 + (ex - x).abs() + (ey - y).abs()
                                    }
                                })
                                .min()
                        })
                        .unwrap_or(0);
                    (same_face, opposite_rank, -min_dist, way_to_power(spot).unwrap_or(i64::MAX))
                })
            } else {
                let facing_rank = |spot: &Value| -> u8 {
                    if preferred_section_facings.is_empty() {
                        return 0;
                    }
                    let at = section_facing(spot);
                    if preferred_section_facings.contains(&at) {
                        0
                    } else if preferred_section_facings.iter().any(|(_, pf)| *pf == at.1) {
                        1
                    } else {
                        2
                    }
                };
                if aft_constrained {
                    spots.into_iter().min_by_key(|spot| {
                        let face = spot["facing"].as_str().unwrap_or("");
                        (
                            facing_rank(spot),
                            aft_sweep_rank(face),
                            way_to_power(spot).unwrap_or(i64::MAX),
                        )
                    })
                } else {
                    spots
                        .into_iter()
                        .min_by_key(|spot| (facing_rank(spot), way_to_power(spot).unwrap_or(i64::MAX)))
                }
            }
        }
    };
    let Some(spot) = chosen else {
        let listed = known.get(&None).map(Vec::as_slice).unwrap_or_default();
        let facings: std::collections::BTreeSet<_> = listed.iter().filter_map(|s| s["facing"].as_str()).collect();
        let sections: std::collections::BTreeSet<_> = listed.iter().filter_map(|s| parse_u64_id(&s["section_id"])).collect();
        return Ok(ExteriorFitOutcome::NoSpot {
            total_listed: listed.len(),
            facings: facings.into_iter().map(str::to_owned).collect(),
            sections: sections.into_iter().collect(),
        });
    };
    let quarter_turns = spot_rotation(&spot)
        .map(Value::from)
        .unwrap_or_else(|| spot["quarter_turns"].clone());
    let order = json!({
        "item_id": item_id,
        "section_id": spot["section_id"],
        "facing": spot["facing"],
        "level": spot["level"],
        "quarter_turns": quarter_turns,
        "x": spot["x"],
        "y": spot["y"],
    });
    let reply = client
        .call("install_exterior_module", order)
        .await
        .map_err(|err| hint_install_side_error(err, true))?;
    Ok(ExteriorFitOutcome::Fitted(spot, reply))
}

/// Fits the first thing that a collected job made. What does not fit stays in the hold.
pub async fn fit_collected(client: &mut impl GhostClient, collected: &Value) {
    if let Some(made) = collected["items"][0]["type_name"].as_str()
        && let Ok(Some(item_id)) = find_cargo_item(client, made).await
    {
        let _ = fit_inside(client, &item_id).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::RunOptions;
    use anyhow::anyhow;

    #[derive(Clone)]
    struct TorchSpot {
        module_id: u64,
        section_id: u64,
        facing: &'static str,
        level: i64,
        x: i64,
        y: i64,
        quarter_turns: i64,
        online: bool,
    }

    impl TorchSpot {
        fn is_clear(&self) -> bool {
            self.facing == "x-" || self.facing == "x+"
        }

        fn to_module_json(&self) -> Value {
            json!({
                "module_id": self.module_id,
                "type_name": "Cast Torch",
                "group_name": "Cast Torch",
                "online": self.online,
                "power_draw": 0.01,
                "placement": {
                    "section_id": self.section_id,
                    "facing": self.facing,
                    "level": self.level,
                    "x": self.x,
                    "y": self.y,
                    "quarter_turns": self.quarter_turns,
                }
            })
        }

        fn to_spot_json(&self) -> Value {
            json!({
                "section_id": self.section_id,
                "facing": self.facing,
                "level": self.level,
                "x": self.x,
                "y": self.y,
                "quarter_turns": self.quarter_turns,
            })
        }
    }

    #[derive(Clone, Copy)]
    enum CastFailMode {
        NoWayOut,
        ShipOutsideField,
        OverCapacityQuote,
        FuelShortQuote,
    }

    struct CastTorchFitClient {
        mock: gmind_client::MockClient,
        has_controller: bool,
        shield_up: bool,
        fail_mode: CastFailMode,
        fitted: Vec<TorchSpot>,
        all_spots: Vec<TorchSpot>,
        cargo_torches: Vec<u64>,
        next_id: u64,
        cast_plots: usize,
        cast_aborts: usize,
        uninstall_log: Vec<u64>,
        install_log: Vec<Value>,
    }

    impl CastTorchFitClient {
        fn new(torches: Vec<TorchSpot>) -> Self {
            Self {
                mock: gmind_client::MockClient::new(),
                has_controller: true,
                shield_up: false,
                fail_mode: CastFailMode::NoWayOut,
                all_spots: torches.clone(),
                fitted: torches,
                cargo_torches: Vec::new(),
                next_id: 9_000,
                cast_plots: 0,
                cast_aborts: 0,
                uninstall_log: Vec::new(),
                install_log: Vec::new(),
            }
        }

        fn clear_online_count(&self) -> usize {
            self.fitted.iter().filter(|t| t.online && t.is_clear()).count()
        }
    }

    impl GhostClient for CastTorchFitClient {
        type Beside = gmind_client::MockClient;

        async fn beside(&self) -> Result<Self::Beside> {
            self.mock.beside().await
        }

        fn holds_lease(&self) -> bool {
            self.mock.holds_lease()
        }

        async fn try_claim(&mut self, controller_id: &str, ttl_s: u32) -> Result<Value> {
            self.mock.try_claim(controller_id, ttl_s).await
        }

        async fn release(&mut self) -> Result<()> {
            self.mock.release().await
        }

        async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
            self.mock.wait_event(names, timeout).await
        }

        fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
            self.mock.kept()
        }

        fn since_landing(&self) -> Option<Duration> {
            self.mock.since_landing()
        }

        fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>> {
            self.mock.recent_events(name, within)
        }

        fn set_harmless(&self, ships: HashSet<String>) {
            self.mock.set_harmless(ships);
        }

        fn is_in_front(&self) -> Option<bool> {
            self.mock.is_in_front()
        }

        async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
            match command {
                "get_ship_state" => Ok(json!({
                    "in_space": true,
                    "position": [1000.0, 2000.0, 3000.0],
                    "speed": 0.0,
                })),
                "get_vitals" => Ok(json!({"power_output": 50.0, "power_load": 5.0})),
                "show_info" => Ok(json!({
                    "title": "Cast Torch",
                    "attributes": [{"name": "Powergrid Usage", "value": "0.01 MW"}],
                })),
                "list_modules" => {
                    let mut mods: Vec<Value> = Vec::new();
                    if self.has_controller {
                        mods.push(json!({
                            "module_id": 10,
                            "type_name": "Torchlighter",
                            "group_name": "Cast Controller",
                            "online": true,
                            "power_draw": 1.0,
                        }));
                    }
                    mods.extend(self.fitted.iter().map(TorchSpot::to_module_json));
                    Ok(json!({
                        "modules": mods,
                        "exterior_count": self.fitted.len(),
                        "exterior_ceiling": 15,
                    }))
                }
                "list_cargo" => {
                    let items: Vec<Value> = self
                        .cargo_torches
                        .iter()
                        .map(|id| json!({"item_id": id, "type_name": "Cast Torch", "quantity": 1}))
                        .collect();
                    Ok(json!({"items": items}))
                }
                "list_exterior_spots" => {
                    let want_sec = arguments["section_id"].as_u64();
                    let spots: Vec<Value> = self
                        .all_spots
                        .iter()
                        .filter(|s| want_sec.is_none_or(|sid| sid == s.section_id))
                        .filter(|s| {
                            !self.fitted.iter().any(|f| {
                                f.section_id == s.section_id
                                    && f.facing == s.facing
                                    && f.level == s.level
                                    && f.x == s.x
                                    && f.y == s.y
                            })
                        })
                        .map(TorchSpot::to_spot_json)
                        .collect();
                    Ok(json!({"spots": spots, "truncated": false}))
                }
                "uninstall_module" => {
                    let id = arguments["module_id"].as_u64().context("missing module_id")?;
                    self.uninstall_log.push(id);
                    let pos = self
                        .fitted
                        .iter()
                        .position(|t| t.module_id == id)
                        .context("module not fitted")?;
                    let removed = self.fitted.remove(pos);
                    self.cargo_torches.push(removed.module_id);
                    Ok(json!({"ok": true}))
                }
                "install_exterior_module" => {
                    self.install_log.push(arguments.clone());
                    let item_id = arguments["item_id"].as_u64().context("missing item_id")?;
                    let pos = self
                        .cargo_torches
                        .iter()
                        .position(|&id| id == item_id)
                        .context("item not in cargo")?;
                    self.cargo_torches.remove(pos);
                    let sec = arguments["section_id"].as_u64().context("missing section_id")?;
                    let facing = arguments["facing"].as_str().context("missing facing")?;
                    let level = arguments["level"].as_i64().context("missing level")?;
                    let x = arguments["x"].as_i64().context("missing x")?;
                    let y = arguments["y"].as_i64().context("missing y")?;
                    let qt = arguments["quarter_turns"].as_i64().unwrap_or(0);
                    let template = self
                        .all_spots
                        .iter()
                        .find(|s| {
                            s.section_id == sec
                                && s.facing == facing
                                && s.level == level
                                && s.x == x
                                && s.y == y
                        })
                        .cloned()
                        .context("requested exterior spot unknown")?;
                    self.next_id += 1;
                    self.fitted.push(TorchSpot {
                        module_id: self.next_id,
                        quarter_turns: qt,
                        online: true,
                        ..template
                    });
                    Ok(json!({"ok": true}))
                }
                "get_cast_quote" => Ok(json!({"castable": true, "arrival": 1.0})),
                "cast_plot" => {
                    self.cast_plots += 1;
                    assert_eq!(arguments["target_id"], 0);
                    assert_eq!(arguments["align"], false);
                    assert!(arguments["distance"].as_f64().unwrap_or(0.0) >= 1_000.0);
                    if self.shield_up {
                        return Err(anyhow!(GameError::new(
                            -32000,
                            "refused",
                            "held_still: Displacement Shield is active",
                        )));
                    }
                    if !self.has_controller {
                        return Err(anyhow!(GameError::new(
                            -32000,
                            "refused",
                            "Your ship has no online Cast Vector Controller",
                        )));
                    }
                    if self.clear_online_count() < 2 {
                        return match self.fail_mode {
                            CastFailMode::NoWayOut => Err(anyhow!(GameError::new(
                                -32000,
                                "refused",
                                "The game refused it (RefuseCastNoWayOut): No way out: every way the Cast Torch Modules cast runs into the structure; the same call fails again until the situation changes",
                            ))),
                            CastFailMode::ShipOutsideField => Err(anyhow!(GameError::new(
                                -32000,
                                "refused",
                                "The game refused it (RefuseShipOutsideField): Your ship does not fit inside its own field; the same call fails again until the situation changes",
                            ))),
                            CastFailMode::OverCapacityQuote => Ok(json!({
                                "plot": {
                                    "quote": {
                                        "castable": false,
                                        "over_capacity": true,
                                        "payload_kg": 7_500_000.0,
                                        "capacity_kg": 5_000_000.0,
                                        "fuel_short": false,
                                        "walled": false,
                                        "limit": "over_capacity"
                                    }
                                }
                            })),
                            CastFailMode::FuelShortQuote => Ok(json!({
                                "plot": {
                                    "quote": {
                                        "castable": false,
                                        "over_capacity": false,
                                        "payload_kg": 4_000_000.0,
                                        "capacity_kg": 5_000_000.0,
                                        "fuel_short": true,
                                        "walled": false,
                                        "limit": "fuel_short"
                                    }
                                }
                            })),
                        };
                    }
                    Ok(json!({"plot": {"quote": {"castable": true, "arrival": 1.0}}}))
                }
                "cast_abort" => {
                    self.cast_aborts += 1;
                    Ok(json!({"aborted": true}))
                }
                other => bail!("unexpected command in CastTorchFitClient: {other}"),
            }
        }
    }

    fn torch(id: u64, section_id: u64, facing: &'static str, level: i64, x: i64, y: i64) -> TorchSpot {
        TorchSpot {
            module_id: id,
            section_id,
            facing,
            level,
            x,
            y,
            quarter_turns: 0,
            online: true,
        }
    }

    #[test]
    fn cast_probe_error_classifier_distinguishes_geometry_blocks_from_transient_holds() {
        assert!(!is_cast_probe_transient_unavailable(
            "game_error (-32000): The game refused it (RefuseCastNoWayOut): No way out: every way the Cast Torch Modules cast runs into the structure; the same call fails again until the situation changes"
        ));
        assert!(!is_cast_probe_transient_unavailable(
            "game_error (-32000): The game refused it (RefuseShipOutsideField): Your ship does not fit inside its own field; the same call fails again until the situation changes"
        ));
        assert!(!is_cast_probe_transient_unavailable(
            "The game refused it (RefuseNoCastingVector)"
        ));
        assert!(is_cast_probe_transient_unavailable(
            "held_still: Displacement Shield is active"
        ));
        assert!(is_cast_probe_transient_unavailable("no mock reply for cast_plot"));
        assert!(is_cast_probe_transient_unavailable("ship is docked"));
        assert!(is_cast_probe_transient_unavailable("cast drive still cooling down"));
        assert!(is_cast_probe_transient_unavailable("ship is settling after landing"));
        assert!(is_cast_probe_transient_unavailable("not enough fuel to cast"));
    }

    #[tokio::test]
    async fn uninstall_cast_torch_prefers_newest_and_keeps_clear_torches_castable() {
        // 2 older clear Torches (101 x-, 102 x+) + 2 newer hull-blocked Torches (201 y-, 202 y+).
        let mut client = CastTorchFitClient::new(vec![
            torch(101, 10, "x-", 3, -7, -3),
            torch(102, 10, "x+", 3, 6, 0),
            torch(201, 20, "y-", 0, -2, -3),
            torch(202, 30, "y+", 0, -2, 1),
        ]);
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);

        let first = execute_uninstall(&mut client, Some("Cast Torch"), None, &mut ctx)
            .await
            .unwrap();
        let second = execute_uninstall(&mut client, Some("Cast Torch"), None, &mut ctx)
            .await
            .unwrap();
        assert_eq!(first["module_id"], 202);
        assert_eq!(second["module_id"], 201);
        assert!(client.install_log.is_empty(), "no rollback needed when blocked Torches are removed first");
        assert_eq!(client.clear_online_count(), 2);
        assert_eq!(client.cast_plots, client.cast_aborts, "every successful cast_plot probe must call cast_abort");
        assert_eq!(probe_cast_way_out(&mut client, &ctx).await, CastWayOutProbe::Clear);
    }

    #[tokio::test]
    async fn uninstall_cast_torch_rolls_back_clear_torch_on_refuse_cast_no_way_out_and_removes_blocked() {
        // Reverse ID ordering: hull-blocked Torches have LOWER IDs (101, 102) while clear Torches
        // have HIGHER IDs (201, 202), so descending order tries clear Torches first and must roll
        // them back onto their exact spots before removing a blocked Torch instead.
        let mut client = CastTorchFitClient::new(vec![
            torch(101, 20, "y-", 0, -2, -3),
            torch(102, 30, "y+", 0, -2, 1),
            torch(201, 10, "x-", 3, -7, -3),
            torch(202, 10, "x+", 3, 6, 0),
        ]);
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);

        let out = execute_uninstall(&mut client, Some("Cast Torch"), None, &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["module_id"], 102, "must skip both clear Torches and remove blocked 102");
        assert_eq!(client.uninstall_log, vec![202, 201, 102]);
        assert_eq!(client.install_log.len(), 2, "must reinstall both rolled-back clear Torches");
        assert_eq!(client.install_log[0]["section_id"], 10);
        assert_eq!(client.install_log[0]["facing"], "x+");
        assert_eq!(client.install_log[0]["x"], 6);
        assert_eq!(client.install_log[0]["y"], 0);
        assert_eq!(client.install_log[1]["section_id"], 10);
        assert_eq!(client.install_log[1]["facing"], "x-");
        assert_eq!(client.install_log[1]["x"], -7);
        assert_eq!(client.install_log[1]["y"], -3);
        assert_eq!(out["rolled_back"].as_array().map(Vec::len), Some(2));
        assert_eq!(client.clear_online_count(), 2);
        assert_eq!(probe_cast_way_out(&mut client, &ctx).await, CastWayOutProbe::Clear);
    }

    #[tokio::test]
    async fn uninstall_cast_torch_refuses_and_restores_when_no_removable_torch_remains_or_by_id() {
        let mut client = CastTorchFitClient::new(vec![
            torch(101, 10, "x-", 3, -7, -3),
            torch(102, 10, "x+", 3, 6, 0),
        ]);
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);

        // 1. By type name with only 2 clear Torches: restores both and fails.
        let err = execute_uninstall(&mut client, Some("Cast Torch"), None, &mut ctx)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("leaves the ship unable to cast")
                && err.to_string().contains("original fit restored"),
            "{err}"
        );
        assert_eq!(client.clear_online_count(), 2);
        assert!(client.cargo_torches.is_empty());
        assert_eq!(probe_cast_way_out(&mut client, &ctx).await, CastWayOutProbe::Clear);

        // 2. Explicit module_id removal of a load-bearing clear Torch: restores it on its exact spot and fails.
        let target_id = client.fitted[0].module_id;
        let orig_facing = client.fitted[0].facing;
        let orig_x = client.fitted[0].x;
        let installs_before = client.install_log.len();
        let err_id = execute_uninstall(&mut client, Some("Cast Torch"), Some(target_id), &mut ctx)
            .await
            .unwrap_err();
        assert!(
            err_id.to_string().contains("leaves the ship unable to cast")
                && err_id.to_string().contains("restored it to its original spot"),
            "{err_id}"
        );
        assert_eq!(client.install_log.len(), installs_before + 1);
        assert_eq!(client.install_log.last().unwrap()["facing"], orig_facing);
        assert_eq!(client.install_log.last().unwrap()["x"], orig_x);
        assert_eq!(client.clear_online_count(), 2);
        assert_eq!(probe_cast_way_out(&mut client, &ctx).await, CastWayOutProbe::Clear);
    }

    #[tokio::test]
    async fn uninstall_cast_torch_allows_unsticking_already_blocked_ship_and_shield_up_or_no_controller() {
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);

        // 1. Ship already unable to cast (only 2 blocked Torches): must allow removing one to recover.
        let mut blocked = CastTorchFitClient::new(vec![
            torch(101, 20, "y-", 0, -2, -3),
            torch(102, 30, "y+", 0, -2, 1),
        ]);
        let removed = execute_uninstall(&mut blocked, Some("Cast Torch"), None, &mut ctx)
            .await
            .unwrap();
        assert_eq!(removed["module_id"], 102);

        // 2. Shield up (probe Unavailable): does not false-fail, still prefers newest Torch first.
        let mut shielded = CastTorchFitClient::new(vec![
            torch(101, 10, "x-", 3, -7, -3),
            torch(202, 30, "y+", 0, -2, 1),
        ]);
        shielded.shield_up = true;
        let removed_s = execute_uninstall(&mut shielded, Some("Cast Torch"), None, &mut ctx)
            .await
            .unwrap();
        assert_eq!(removed_s["module_id"], 202);

        // 3. No Torchlighter fitted: skips cast_plot entirely.
        let mut no_ctrl = CastTorchFitClient::new(vec![torch(101, 10, "x-", 3, -7, -3)]);
        no_ctrl.has_controller = false;
        let removed_nc = execute_uninstall(&mut no_ctrl, Some("Cast Torch"), None, &mut ctx)
            .await
            .unwrap();
        assert_eq!(removed_nc["module_id"], 101);
        assert_eq!(no_ctrl.cast_plots, 0);
    }

    #[tokio::test]
    async fn uninstall_cast_torch_refuses_and_restores_on_ship_outside_field_and_over_capacity_quote() {
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);

        for (mode, expected_substr) in [
            (CastFailMode::ShipOutsideField, "RefuseShipOutsideField"),
            (CastFailMode::OverCapacityQuote, "over_capacity"),
        ] {
            let mut client = CastTorchFitClient::new(vec![
                torch(101, 10, "x-", 3, -7, -3),
                torch(102, 10, "x+", 3, 6, 0),
            ]);
            client.fail_mode = mode;

            // By type: both Torches break casting -> restored on original spots and refused.
            let err_type = execute_uninstall(&mut client, Some("Cast Torch"), None, &mut ctx)
                .await
                .unwrap_err();
            assert!(
                err_type.to_string().contains(expected_substr)
                    && err_type.to_string().contains("original fit restored"),
                "{err_type}"
            );
            assert_eq!(client.clear_online_count(), 2);
            assert!(client.cargo_torches.is_empty());
            assert_eq!(probe_cast_way_out(&mut client, &ctx).await, CastWayOutProbe::Clear);

            // By explicit module_id: restored on exact original spot and refused.
            let target_id = client.fitted[0].module_id;
            let orig_facing = client.fitted[0].facing;
            let orig_x = client.fitted[0].x;
            let err_id = execute_uninstall(&mut client, Some("Cast Torch"), Some(target_id), &mut ctx)
                .await
                .unwrap_err();
            assert!(
                err_id.to_string().contains(expected_substr)
                    && err_id.to_string().contains("restored it to its original spot"),
                "{err_id}"
            );
            assert_eq!(client.install_log.last().unwrap()["facing"], orig_facing);
            assert_eq!(client.install_log.last().unwrap()["x"], orig_x);
            assert_eq!(client.clear_online_count(), 2);
            assert!(client.cargo_torches.is_empty());
            assert_eq!(probe_cast_way_out(&mut client, &ctx).await, CastWayOutProbe::Clear);
        }

        // Harmless castable=false quote (fuel_short without over_capacity) does not block uninstall.
        let mut fuel_short = CastTorchFitClient::new(vec![
            torch(101, 10, "x-", 3, -7, -3),
            torch(102, 10, "x+", 3, 6, 0),
        ]);
        fuel_short.fail_mode = CastFailMode::FuelShortQuote;
        let removed = execute_uninstall(&mut fuel_short, Some("Cast Torch"), None, &mut ctx)
            .await
            .unwrap();
        assert_eq!(removed["module_id"], 102);
        assert!(fuel_short.install_log.is_empty());
    }

    #[tokio::test]
    async fn uninstall_with_no_room_sends_no_order_and_names_missing_room() {
        let mut client = gmind_client::MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "cloaked": false, "speed": 0.0}),
        );
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 901, "type_name": "Pulse Blaster", "group_name": "Weapon", "online": false}
            ]}),
        );
        client.set_default(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 101, "name": "Bay Alpha", "free": 5.0, "dedicated": false},
                    {"container_id": 102, "name": "Bay Beta", "free": 11.0, "dedicated": false}
                ],
                "items": [
                    {"item_id": 801, "type_name": "Pulse Blaster", "quantity": 1.0, "volume": 32.0}
                ]
            }),
        );
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);

        let err = execute_uninstall(&mut client, Some("Pulse Blaster"), None, &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("no hold has 32 m3 free for a Pulse Blaster (most: 11 m3 in Bay Beta)"),
            "{err}"
        );
        assert!(
            !client.history().iter().any(|c| c.command == "uninstall_module"),
            "no uninstall order should be sent when no hold has room"
        );
    }

    #[tokio::test]
    async fn uninstall_batch_room_check_fits_two_modules_one_per_hold() {
        let mut client = gmind_client::MockClient::new();
        let mod_a = json!({"module_id": 901, "type_name": "Pulse Blaster", "group_name": "Weapon"});
        let mod_b = json!({"module_id": 902, "type_name": "Pulse Blaster", "group_name": "Weapon"});
        let mod_c = json!({"module_id": 903, "type_name": "Pulse Blaster", "group_name": "Weapon"});
        let cargo = json!({
            "containers": [
                {"container_id": 101, "name": "Bay Alpha", "free": 25.0, "dedicated": false},
                {"container_id": 102, "name": "Bay Beta", "free": 22.0, "dedicated": false}
            ],
            "items": [
                {"item_id": 801, "type_name": "Pulse Blaster", "quantity": 1.0, "volume": 20.0}
            ]
        });

        ensure_uninstall_room(&mut client, &cargo, &[&mod_a, &mod_b])
            .await
            .expect("two 20 m3 modules fit one each into 25 m3 and 22 m3 holds");

        let err = ensure_uninstall_room(&mut client, &cargo, &[&mod_a, &mod_b, &mod_c])
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("no hold has 20 m3 free for a Pulse Blaster"), "{err}");
    }

    #[tokio::test]
    async fn unconfirmed_uninstall_errors_with_draft_warning_and_sends_no_second_change() {
        let mut client = gmind_client::MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "cloaked": false, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default("cast_plot", json!({"plot": {"quote": {"castable": true}}}));
        client.set_default("cast_abort", json!({"ok": true}));
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 10, "type_name": "Torchlighter", "group_name": "Cast Controller", "online": true},
                {"module_id": 901, "type_name": "Cast Torch", "group_name": "Cast Emitter", "online": false},
                {"module_id": 902, "type_name": "Cast Torch", "group_name": "Cast Emitter", "online": false}
            ]}),
        );
        client.set_default(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 101, "name": "Bay Alpha", "free": 100.0, "dedicated": false}
                ],
                "items": []
            }),
        );
        client.set_default(
            "show_info",
            json!({"title": "Cast Torch", "attributes": [{"name": "Volume", "value": "8 m3"}]}),
        );
        client.set_default("uninstall_module", json!({"issued": true}));
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);

        let err = execute_uninstall(&mut client, Some("Cast Torch"), None, &mut ctx)
            .await
            .unwrap_err();
        assert!(is_unconfirmed_uninstall(&err), "{err}");
        let text = err.to_string();
        assert!(
            text.contains("Cast Torch") && text.contains("902") && text.contains("draft") && text.contains("hold back"),
            "{text}"
        );
        assert!(
            client.history().iter().any(|c| c.command == "cast_plot"),
            "expected guarded Cast Torch multi-candidate loop to be entered"
        );
        let uninstalls = client
            .history()
            .iter()
            .filter(|c| c.command == "uninstall_module")
            .count();
        assert_eq!(uninstalls, 1, "must not send a second change on top of an unconfirmed one");

        // Multi-uninstall helper in creche.rs also stops after the first unconfirmed uninstall.
        let mut creche_client = gmind_client::MockClient::new();
        creche_client.set_default(
            "get_ship_state",
            json!({"in_space": true, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
        );
        creche_client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}),
        );
        creche_client.set_default(
            "get_shell_status",
            json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
        );
        creche_client.set_default(
            "get_vitals",
            json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}),
        );
        creche_client.set_default("list_ships", json!({"ships": []}));
        creche_client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 911, "type_name": "Headlight", "group_name": "Utility", "online": false, "placement": {"section_id": 1, "facing": "x+"}},
                {"module_id": 912, "type_name": "Headlight", "group_name": "Utility", "online": false, "placement": {"section_id": 1, "facing": "x-"}}
            ]}),
        );
        creche_client.set_default(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 101, "name": "Bay Alpha", "free": 100.0, "dedicated": false}
                ],
                "items": [
                    {"item_id": 801, "type_name": "Headlight", "quantity": 1.0, "volume": 4.0}
                ]
            }),
        );
        creche_client.set_default("uninstall_module", json!({"issued": true}));

        let creche_err = crate::exec::creche::free_exterior_modules_for_merge(&mut creche_client, 2, &mut ctx)
            .await
            .unwrap_err();
        assert!(is_unconfirmed_uninstall(&creche_err), "{creche_err}");
        let creche_uninstalls = creche_client
            .history()
            .iter()
            .filter(|c| c.command == "uninstall_module")
            .count();
        assert_eq!(
            creche_uninstalls, 1,
            "creche trim must not send a second uninstall on top of an unconfirmed one"
        );
    }

    #[tokio::test]
    async fn uninstall_with_room_succeeds_as_before() {
        let mut client = gmind_client::MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "cloaked": false, "speed": 0.0}),
        );
        client.push_reply(
            "list_modules",
            json!({"modules": [
                {"module_id": 901, "type_name": "Pulse Blaster", "group_name": "Weapon", "online": false}
            ]}),
        );
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 101, "name": "Bay Alpha", "free": 50.0, "dedicated": false}
                ],
                "items": [
                    {"item_id": 801, "type_name": "Pulse Blaster", "quantity": 1.0, "volume": 32.0}
                ]
            }),
        );
        client.set_default("uninstall_module", json!({"ok": true}));
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);

        let out = execute_uninstall(&mut client, Some("Pulse Blaster"), None, &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["module_id"], 901);
        assert_eq!(
            client.history().iter().filter(|c| c.command == "uninstall_module").count(),
            1
        );
    }
}

