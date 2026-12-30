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
use gmind_client::{GameError, GhostClient};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::time::Duration;

/// How many looks in a row may find no more power than before until a wait for it is over.
const LOOKS_WITHOUT_GAIN: usize = 10;
/// Maximum retries when a fit RPC returns `"busy: A change is already waiting"`.
const FIT_BUSY_RETRIES: usize = 6;
/// Maximum `list_modules` confirmation polls after a fit change before timing out.
const FIT_CONFIRM_POLLS: usize = 8;

// Bounded short retries (<=500ms) while waiting for the server to commit module fit/online changes.
#[allow(clippy::disallowed_methods)]
async fn fit_delay(delay: Duration) {
    tokio::time::sleep(delay).await;
}

fn is_fit_busy(err: &anyhow::Error) -> bool {
    let msg = format!("{err:#}").to_ascii_lowercase();
    msg.contains("change is already waiting") || msg.contains("already waiting")
}

async fn wait_for_module_change(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
    check: impl Fn(&[Value]) -> bool,
) {
    let delay = ctx.options.poll_interval.min(Duration::from_millis(250));
    for _ in 0..FIT_CONFIRM_POLLS {
        let Ok(mods) = modules(client).await else { return };
        if check(&mods) {
            return;
        }
        fit_delay(delay).await;
    }
}

async fn sections(client: &mut impl GhostClient) -> Result<Vec<Value>> {
    let listed = client.call("list_sections", json!({})).await?;
    Ok(listed["sections"].as_array().cloned().unwrap_or_default())
}

async fn wait_for_section_change(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
    check: impl Fn(&[Value]) -> bool,
) -> Vec<Value> {
    let delay = ctx.options.poll_interval.min(Duration::from_millis(250));
    let mut last = Vec::new();
    for _ in 0..FIT_CONFIRM_POLLS {
        let Ok(secs) = sections(client).await else { return last };
        if check(&secs) {
            return secs;
        }
        last = secs;
        fit_delay(delay).await;
    }
    last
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
pub(crate) async fn modules(client: &mut impl GhostClient) -> Result<Vec<Value>> {
    let listed = client.call("list_modules", json!({})).await?;
    Ok(listed["modules"].as_array().cloned().unwrap_or_default())
}

/// How many MW the generator lacks to feed an item of the hold or a module of the ship as well, with the words
/// for it, or `None` when it has enough. The load that the game reports is no measure for this, because it
/// counts the charging of the capacitor, which takes only what is left over.
async fn missing_power(client: &mut impl GhostClient, item_id: &Value) -> Result<Option<(f64, String)>> {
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
pub(crate) async fn execute_load_charge(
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
pub(crate) async fn execute_set_module_online(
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
pub(crate) async fn execute_rename_ship(client: &mut impl GhostClient, name: &str) -> Result<Value> {
    let ship = client.call("get_ship_state", json!({})).await?;
    if ship["ship_name"].as_str() != Some(name) {
        client.call("rename_ship", json!({"name": name})).await?;
    }
    Ok(json!({"name": name}))
}

/// Executes `Step::Install` from cargo or directly from a finished printer/assembler job via negative `module_id`.
pub(crate) async fn execute_install(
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
pub(crate) const LEAP_BOOSTER: &str = "Leap Booster";
pub(crate) const LEAP_TWIN_BOOSTER: &str = "Leap Twin Booster";
/// Maximum `(section_id, facing)` attempts when searching for an aft-aligned exterior spot.
const MAX_AFT_ATTEMPTS: usize = 24;
/// Canonical facing sweep order used as a deterministic tie-breaker when searching aft spots.
const AFT_SWEEP_ORDER: [&str; 6] = ["up", "down", "x-", "x+", "y-", "y+"];

/// Section-scoped facing key (`(section_id, lowercase facing)`).
///
/// Exterior facing labels (`"y-"`, `"x+"`, etc.) are section-local, so two sections merged at
/// different orientations do not share the same ship-aft direction under the same label.
pub(crate) type SectionFacing = (Option<u64>, String);

/// True when `name` is an exterior propulsion module whose exhaust must face ship-aft.
pub(crate) fn is_aft_constrained_name(name: &str) -> bool {
    name.eq_ignore_ascii_case(LEAP_BOOSTER)
        || name.eq_ignore_ascii_case(LEAP_TWIN_BOOSTER)
        || name.eq_ignore_ascii_case("Thruster")
        || name.eq_ignore_ascii_case("External Thruster 1x2")
}

/// True when a module's `offline_reason` reports the aft-facing hold.
pub(crate) fn is_aft_facing_refusal(reason: &str) -> bool {
    let low = reason.to_ascii_lowercase();
    low.contains("must face backward")
        || low.contains("not_facing_aft")
        || low.contains("not facing aft")
        || low.contains("misaligned")
}

/// True when a fitted exterior module is held offline because it does not face ship-aft.
pub(crate) fn is_held_back_aft(module: &Value) -> bool {
    module["online"] != true
        && module["offline_reason"]
            .as_str()
            .is_some_and(is_aft_facing_refusal)
}

/// True when an error text reports the 15-module exterior ceiling.
pub(crate) fn is_exterior_ceiling_error(why: &str) -> bool {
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

fn is_transient_online_wait(reason: &str) -> bool {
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
pub(crate) async fn execute_install_exterior(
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
pub(crate) async fn install_exterior_aligned(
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
pub(crate) async fn auto_link_exterior(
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

/// Executes `Step::Uninstall`.
pub(crate) async fn execute_uninstall(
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
    let resolved = match (module_id, module_type) {
        (Some(id), want_type) => {
            let resolved = resolve_module(client, &ModuleTarget::ById(id)).await?;
            if let Some(want) = want_type
                && !resolved.type_name.eq_ignore_ascii_case(want)
                && !resolved.group_name.eq_ignore_ascii_case(want)
            {
                bail!("fitted module {id} is \"{}\", not \"{want}\"", resolved.type_name);
            }
            resolved
        }
        (None, Some(want)) => resolve_module(client, &ModuleTarget::ByName(want.to_owned())).await?,
        (None, None) => bail!("uninstall step requires type or module_id"),
    };
    let order = json!({"module_id": resolved.module_id});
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
    wait_for_module_change(client, ctx, |mods| {
        !mods.iter().any(|m| m["module_id"] == resolved.module_id)
    })
    .await;
    Ok(json!({"type": resolved.type_name, "module_id": resolved.module_id, "result": result}))
}

/// Executes `Step::MoveModule`: moves a fitted interior module to another section or exact listed spot.
pub(crate) async fn execute_move_module(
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
pub(crate) async fn execute_deliver_section(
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
    let before_secs = sections(client).await.unwrap_or_default();
    let before_ids: HashSet<u64> = before_secs
        .iter()
        .filter_map(|s| s["section_id"].as_u64())
        .collect();
    let root_id = before_secs
        .iter()
        .find(|s| s["root"] == true)
        .and_then(|s| s["section_id"].as_u64());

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
    let after_secs = wait_for_section_change(client, ctx, |secs| {
        secs.iter()
            .filter_map(|s| s["section_id"].as_u64())
            .any(|id| !before_ids.contains(&id))
    })
    .await;
    let new_section_id = after_secs
        .iter()
        .filter_map(|s| s["section_id"].as_u64())
        .find(|id| !before_ids.contains(id));

    Ok(json!({
        "builder_id": resolved.module_id,
        "port": port_pair,
        "item_connector": ic,
        "rotation": rot,
        "new_section_id": new_section_id,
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
pub(crate) struct DetachSectionParams<'a> {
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
pub(crate) async fn execute_detach_section(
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

    let current_sections = sections(client).await.unwrap_or_default();
    let before_count = current_sections.len();
    let connector_id = match params.connector_id {
        Some(cid) => cid,
        None => {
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
    if before_count > 0 {
        let leaving_set: HashSet<u64> = leaving_ids.iter().copied().collect();
        wait_for_section_change(client, ctx, |secs| {
            secs.len() < before_count
                || (!leaving_set.is_empty()
                    && secs
                        .iter()
                        .filter_map(|s| parse_u64_id(&s["section_id"]))
                        .all(|id| !leaving_set.contains(&id)))
        })
        .await;
    }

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

    let detail = json!({
        "confirmed": true,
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
pub(crate) async fn execute_link_modules(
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
pub(crate) async fn execute_unlink_modules(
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

/// Executes `Step::MoveCargo`: moves a stack (or partial quantity) into a target ship container via `move_to_container`.
pub(crate) async fn execute_move_cargo(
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
    let src_id = match (item_id, item_type.map(str::trim).filter(|s| !s.is_empty())) {
        (Some(id), _) => {
            if let Some(it) = items.iter().find(|i| i["item_id"].as_u64() == Some(id))
                && it["container_id"].as_u64() == Some(dest_id)
            {
                return Ok(json!({"item_id": id, "container_id": dest_id, "moved": false, "already_there": true}));
            }
            id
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
                        outside
                            .iter()
                            .copied()
                            .max_by(|a, b| {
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
            picked
                .and_then(|i| i["item_id"].as_u64())
                .with_context(|| format!("matched cargo stack for \"{ty}\" has no integer item_id"))?
        }
        (None, None) => bail!("move_cargo requires type or item_id"),
    };

    let mut order = json!({
        "item_id": src_id,
        "container_id": dest_id,
    });
    if let Some(q) = quantity {
        order["quantity"] = json!(q);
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
pub(crate) async fn execute_merge_section(
    client: &mut impl GhostClient,
    ball_id: Option<&str>,
    max_exterior: Option<u64>,
    allow_overloaded: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    ensure_uncloaked(client, ctx, "merge_section").await?;
    let before_count = sections(client).await.map(|s| s.len()).unwrap_or(0);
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
    if before_count > 0 {
        wait_for_section_change(client, ctx, |secs| secs.len() > before_count).await;
    }

    Ok(json!({
        "preview": preview,
        "result": result,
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
                return Ok(listed.into_iter().next());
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
pub(crate) async fn fit_inside_at(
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
pub(crate) async fn fit_inside(client: &mut impl GhostClient, item_id: &Value) -> Result<Option<Value>> {
    Ok(fit_inside_at(client, item_id, None, None, true).await?.map(|(_, reply)| reply))
}

/// Result of [`fit_outside_named`], carrying diagnostic spot counts, seen sections, and seen
/// facings when no spot matches so callers can explain why placement failed.
pub(crate) enum ExteriorFitOutcome {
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
#[cfg(test)]
pub(crate) async fn fit_outside(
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
pub(crate) type SpotLists = std::collections::BTreeMap<Option<u64>, Vec<Value>>;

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
pub(crate) async fn fit_outside_named_excluding(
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
    let fitted = if want_spot.is_none() { modules(client).await.unwrap_or_default() } else { Vec::new() };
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
pub(crate) async fn fit_collected(client: &mut impl GhostClient, collected: &Value) {
    if let Some(made) = collected["items"][0]["type_name"].as_str()
        && let Ok(Some(item_id)) = find_cargo_item(client, made).await
    {
        let _ = fit_inside(client, &item_id).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::creche_game::{CrecheGame, Outfit};
    use crate::exec::leap_game::LeapGame;
    use crate::runner::{RunOptions, run_mission, run_steps};
    use crate::step::parse_mission_str;
    use gmind_client::MockClient;

    type Generator = fn(f64) -> f64;

    /// A ship on which 0.36 MW are in use, with a Railgun that needs 2.61 MW in the hold or aboard and off.
    fn ship(is_aboard: bool, generator: Generator) -> CrecheGame {
        let mut outfit = Outfit::new(Vec::new());
        outfit.generator = generator;
        outfit.fit("Extractor", "", 0.0, 0.0);
        outfit.fit("Leap", "", 0.0, 0.0);
        if is_aboard {
            outfit.fit("Railgun", "up", 0.0, f64::INFINITY);
        } else {
            outfit.stow("Railgun", 1, 0.0);
        }
        let ship = LeapGame::new([2.0e12, 0.0, 0.0], [0.0; 3], 0.0);
        CrecheGame::new(ship, Vec::new()).with_outfit(outfit)
    }

    /// Whether the Railgun works when some more time has gone by, in which the breaker can trip.
    async fn fires(game: &mut CrecheGame) -> bool {
        game.ship.pass(10.0).await;
        game.call("list_modules", json!({})).await.unwrap();
        game.outfit.as_ref().unwrap().working(game.ship.time_s).iter().any(|module| module.0 == "Railgun")
    }

    #[tokio::test(start_paused = true)]
    async fn a_module_comes_online_when_the_generator_can_feed_it() {
        const SHORT: &str = "\"Railgun\" needs 2.61 MW, and 0.36 of the generator's";
        let steps = [
            (false, json!([{"do": "install_exterior", "type": "Railgun"}])),
            (false, json!([{"do": "install", "type": "Railgun"}])),
            (true, json!([{"do": "set_module_online", "module": "Railgun", "online": true}])),
        ];
        // 2.97 MW are there at once, after 48.5 s of cooling, never, not for long enough, or need not be there.
        let cases: [(Generator, [f64; 2], Option<&str>); 5] = [
            (|_| 2.98, [0.0, 3.0], None),
            (|s| 2.0 + 0.02 * s, [48.5, 51.5], None),
            (|_| 1.85, [18.0, 23.0], Some("1.85 MW are in use")),
            (|s| (2.0 + 0.02 * s).min(2.5), [43.0, 48.0], Some("2.50 MW are in use")),
            (|_| 0.0, [0.0, 3.0], None),
        ];
        for (is_aboard, step) in &steps {
            let step = parse_mission_str(&step.to_string()).unwrap();
            for (generator, [from_s, to_s], refused) in cases {
                let mut game = ship(*is_aboard, generator);
                let done = run_steps(&mut game, &step, &RunOptions::default()).await;
                let took_s = game.ship.time_s;
                assert!((from_s..to_s).contains(&took_s), "{step:?} took {took_s} s, not {from_s} to {to_s}");
                assert_eq!(fires(&mut game).await, refused.is_none(), "{step:?} after {took_s} s");
                if let Some(numbers) = refused {
                    let err = format!("{:#}", done.unwrap_err());
                    assert!(err.contains(&format!("{SHORT} {numbers}")), "{err}");
                } else {
                    done.unwrap();
                }
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_module_that_works_or_is_switched_off_needs_no_more_power() {
        for online in [true, false] {
            let mut game = ship(false, |_| 0.4);
            let step = json!([{"do": "set_module_online", "module": "Extractor", "online": online}]).to_string();
            run_mission(&mut game, &parse_mission_str(&step).unwrap(), &RunOptions::default()).await.unwrap();
            assert!(game.ship.time_s < 3.0, "{} s", game.ship.time_s);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_module_stays_in_the_hold_when_the_generator_cannot_feed_it() {
        for (generator, fits) in [((|_| 1.85) as Generator, false), (|_| 16.6, true)] {
            for is_outside in [true, false] {
                let mut game = ship(false, generator);
                let item = find_cargo_item(&mut game, "Railgun").await.unwrap().unwrap();
                if is_outside {
                    assert_eq!(fit_outside(&mut game, &item, None, None).await.is_ok(), fits);
                } else {
                    fit_collected(&mut game, &json!({"items": [{"type_name": "Railgun"}]})).await;
                }
                assert_eq!(fires(&mut game).await, fits);
                assert_eq!(find_cargo_item(&mut game, "Railgun").await.unwrap().is_some(), !fits);
            }
        }
    }

    #[tokio::test]
    async fn a_need_that_cannot_be_read_is_an_error() {
        let mut client = MockClient::new();
        client.set_default("show_info", json!({"attributes": [{"name": "Powergrid Usage", "value": "much"}]}));
        client.set_default("get_vitals", json!({"power_output": 1.85}));
        client.set_default("list_modules", json!({"modules": []}));
        let err = missing_power(&mut client, &json!(1)).await.unwrap_err().to_string();
        assert!(err.starts_with("no MW in "), "{err}");
    }

    #[tokio::test]
    async fn install_exterior_exact_spot_and_uninstall_by_module_id_pass_strict_lint() {
        use crate::lint::{LintOptions, Severity, lint_mission};
        use crate::mission::parse_mission_doc_str;

        let raw = r#"{
            "format": 1,
            "name": "pair-swap",
            "steps": [
                { "do": "uninstall", "module_id": 42, "type": "Railgun" },
                { "do": "uninstall", "module_id": 43 },
                {
                    "do": "install_exterior",
                    "type": "Railgun",
                    "spot": { "section_id": 2, "level": 1, "x": 6, "y": 5, "rotation": 2 }
                }
            ]
        }"#;
        let doc = parse_mission_doc_str(raw).unwrap();
        let report = lint_mission(&doc, LintOptions { strict: true });
        assert!(
            report.diagnostics.iter().all(|d| d.severity != Severity::Error),
            "strict lint failed: {:?}",
            report.diagnostics
        );

        let mut client = MockClient::new();
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 42, "type_name": "Railgun", "group_name": "Weapon", "online": false, "power_draw": 0.0},
                {"module_id": 43, "type_name": "Leap Twin Booster", "group_name": "Booster", "online": false, "power_draw": 0.0}
            ]}),
        );
        client.set_default("uninstall_module", json!({"ok": true}));
        client.set_default("list_cargo", json!({"items": [{"item_id": 99, "type_name": "Railgun", "quantity": 1}]}));
        client.set_default("show_info", json!({"title": "Railgun", "attributes": [{"name": "Powergrid Usage", "value": "2.0 MW"}]}));
        client.set_default("get_vitals", json!({"power_output": 10.0}));
        client.set_default(
            "list_exterior_spots",
            json!({"spots": [
                {"section_id": 2, "facing": "port", "level": 1, "quarter_turns": 0, "x": 6, "y": 5},
                {"section_id": 2, "facing": "port", "level": 1, "quarter_turns": 2, "x": 6, "y": 5}
            ]}),
        );
        client.set_default("install_exterior_module", json!({"ok": true}));

        // Uninstall by module_id succeeds and rejects a mismatched type.
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_uninstall(&mut client, Some("Railgun"), Some(42), &mut ctx).await.unwrap();
        assert_eq!(out["module_id"], 42);
        let mismatch = execute_uninstall(&mut client, Some("Railgun"), Some(43), &mut ctx).await.unwrap_err();
        assert!(mismatch.to_string().contains("not \"Railgun\""), "{mismatch}");

        // SetModuleOnline breaks gate cloak and retries when refused for cloaking interference.
        client.push_reply("get_ship_state", json!({"in_space": true, "speed": 0.0, "mode_name": "stop"}));
        client.set_default("get_ship_state", json!({"in_space": true, "speed": 4.0, "mode_name": "manual"}));
        client.set_default("get_flight_input", json!({"suppressed": false}));
        client.set_default("set_throttle", json!({"issued": true}));
        client.set_default("stop", json!({"issued": true}));
        client.push_error(
            "set_module_online",
            gmind_client::GameError::new(
                -32000,
                "refused",
                "Interference from the cloaking you are doing is preventing your systems from functioning at this time.",
            ),
        );
        client.set_default("set_module_online", json!({"online": true}));
        let mod_out = execute_set_module_online(&mut client, &ModuleTarget::ByName("Railgun".into()), true, &mut ctx)
            .await
            .unwrap();
        assert_eq!(mod_out["online"], true);
        assert!(
            client
                .history()
                .iter()
                .any(|c| c.command == "set_throttle" && c.arguments["fraction"].as_f64().unwrap_or(0.0) > 0.0),
            "expected cloak-breaking throttle pulse before retrying set_module_online"
        );

        // InstallExterior with exact listed spot stops paging on page 0 even when truncated=true,
        // and picks quarter_turns=2.
        client.set_default(
            "list_exterior_spots",
            json!({
                "truncated": true,
                "spots": [
                    {"section_id": 2, "facing": "port", "level": 1, "quarter_turns": 0, "x": 6, "y": 5},
                    {"section_id": 2, "facing": "port", "level": 1, "quarter_turns": 2, "x": 6, "y": 5}
                ]
            }),
        );
        let list_calls_before = client.history().iter().filter(|c| c.command == "list_exterior_spots").count();
        let want = ExteriorSpot { section_id: 2, level: 1, x: 6, y: 5, rotation: Some(2) };
        let fitted = execute_install_exterior(&mut client, "Railgun", None, None, Some(&want), &mut ctx).await.unwrap();
        assert_eq!(fitted["spot"]["quarter_turns"], 2);
        let list_calls_after = client.history().iter().filter(|c| c.command == "list_exterior_spots").count();
        assert_eq!(list_calls_after - list_calls_before, 1, "should stop paging as soon as want_spot matches");
        let install_call = client.history().iter().rfind(|c| c.command == "install_exterior_module").unwrap();
        assert_eq!(install_call.arguments["quarter_turns"], 2);
        assert_eq!(install_call.arguments["section_id"], 2);

        // Rotation fallback: a spot carrying `rotation` instead of `quarter_turns` forwards it as `quarter_turns`.
        client.set_default(
            "list_exterior_spots",
            json!({
                "truncated": false,
                "spots": [
                    {"section_id": 2, "facing": "port", "level": 1, "rotation": 3, "x": 7, "y": 5}
                ]
            }),
        );
        let rot_want = ExteriorSpot { section_id: 2, level: 1, x: 7, y: 5, rotation: Some(3) };
        execute_install_exterior(&mut client, "Railgun", None, None, Some(&rot_want), &mut ctx).await.unwrap();
        let install_call = client.history().iter().rfind(|c| c.command == "install_exterior_module").unwrap();
        assert_eq!(install_call.arguments["quarter_turns"], 3);

        // Unlisted spot is refused without calling install_exterior_module.
        let calls_before = client.history().iter().filter(|c| c.command == "install_exterior_module").count();
        let unlisted = ExteriorSpot { section_id: 2, level: 1, x: 9, y: 9, rotation: Some(0) };
        let err = execute_install_exterior(&mut client, "Railgun", None, None, Some(&unlisted), &mut ctx).await.unwrap_err();
        assert!(err.to_string().contains("not among the game's listed fit spots"), "{err}");
        let calls_after = client.history().iter().filter(|c| c.command == "install_exterior_module").count();
        assert_eq!(calls_after, calls_before);

        // Empty uninstall type is refused by both lint and execution.
        let empty_doc = parse_mission_doc_str(
            r#"{"format": 1, "name": "bad", "steps": [{"do": "uninstall", "type": ""}]}"#,
        )
        .unwrap();
        let empty_report = lint_mission(&empty_doc, LintOptions { strict: true });
        assert!(empty_report.diagnostics.iter().any(|d| d.code == "uninstall_missing_target"));
        let empty_err = execute_uninstall(&mut client, Some("  "), None, &mut ctx).await.unwrap_err();
        assert!(empty_err.to_string().contains("must not be empty"), "{empty_err}");
    }

    #[tokio::test]
    async fn set_module_online_prefers_copy_whose_state_differs_from_requested() {
        let mut client = MockClient::new();
        client.set_default("show_info", json!({"title": "Cast Torch", "attributes": [{"name": "Powergrid Usage", "value": "0.01 MW"}]}));
        client.set_default("get_vitals", json!({"power_output": 20.0, "power_load": 2.0}));
        client.set_default("set_module_online", json!({"ok": true}));
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);

        // One Cast Torch online (#10), one offline (#11): requesting online=true picks #11.
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 10, "type_name": "Cast Torch", "group_name": "Cast Torch", "online": true, "power_draw": 0.01},
                {"module_id": 11, "type_name": "Cast Torch", "group_name": "Cast Torch", "online": false, "power_draw": 0.01}
            ]}),
        );
        execute_set_module_online(&mut client, &ModuleTarget::ByName("Cast Torch".into()), true, &mut ctx)
            .await
            .unwrap();
        let last = client.history().iter().rfind(|c| c.command == "set_module_online").unwrap();
        assert_eq!(last.arguments, json!({"module_id": 11, "online": true}));

        // One Railgun offline (#20), one online (#21): requesting online=false picks #21.
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 20, "type_name": "Railgun", "group_name": "Weapon", "online": false, "power_draw": 2.61},
                {"module_id": 21, "type_name": "Railgun", "group_name": "Weapon", "online": true, "power_draw": 2.61}
            ]}),
        );
        execute_set_module_online(&mut client, &ModuleTarget::ByName("Railgun".into()), false, &mut ctx)
            .await
            .unwrap();
        let last = client.history().iter().rfind(|c| c.command == "set_module_online").unwrap();
        assert_eq!(last.arguments, json!({"module_id": 21, "online": false}));

        // Both Cast Torches already online: requesting online=true still resolves cleanly without error.
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 10, "type_name": "Cast Torch", "group_name": "Cast Torch", "online": true, "power_draw": 0.01},
                {"module_id": 11, "type_name": "Cast Torch", "group_name": "Cast Torch", "online": true, "power_draw": 0.01}
            ]}),
        );
        execute_set_module_online(&mut client, &ModuleTarget::ByName("Cast Torch".into()), true, &mut ctx)
            .await
            .unwrap();
        let last = client.history().iter().rfind(|c| c.command == "set_module_online").unwrap();
        assert_eq!(last.arguments, json!({"module_id": 10, "online": true}));
    }

    #[tokio::test]
    async fn install_direct_from_builder_and_exact_interior_spot() {
        let mut client = MockClient::new();
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 501, "type_name": "Assembler", "group_name": "Industry", "online": true, "power_draw": 0.05}
            ]}),
        );
        client.set_default(
            "list_fit_spots",
            json!({"spots": [
                {"section_id": 302, "level": 0, "x": -2, "y": -5, "rotation": 0}
            ]}),
        );
        client.push_error(
            "install_module",
            GameError::new(-32000, "busy", "busy: A change is already waiting"),
        );
        client.push_reply("install_module", json!({"fitted": false, "pending": true}));
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);

        let spot = InteriorSpot {
            section_id: 302,
            level: 0,
            x: -2,
            y: -5,
            rotation: Some(0),
            tip_x: None,
            tip_y: None,
        };
        let out = execute_install(
            &mut client,
            Some("Ore Hold"),
            Some(&ModuleTarget::ByName("Assembler".into())),
            None,
            Some(&spot),
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(out["item_id"], json!(-501));
        assert!(!client.history().iter().any(|c| c.command == "show_info"));
        let install_calls: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "install_module")
            .collect();
        assert_eq!(install_calls.len(), 2, "expected one busy retry");
        assert_eq!(install_calls[1].arguments["item_id"], -501);
        assert_eq!(install_calls[1].arguments["section_id"], 302);
        assert_eq!(install_calls[1].arguments["x"], -2);
        assert_eq!(install_calls[1].arguments["y"], -5);

        // Unlisted interior spot is refused without calling install_module.
        let before = client.history().iter().filter(|c| c.command == "install_module").count();
        let bad = InteriorSpot {
            section_id: 302,
            level: 0,
            x: 9,
            y: 9,
            rotation: Some(0),
            tip_x: None,
            tip_y: None,
        };
        let err = execute_install(
            &mut client,
            Some("Ore Hold"),
            Some(&ModuleTarget::ByName("Assembler".into())),
            None,
            Some(&bad),
            &mut ctx,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("not among the game's listed fit spots"), "{err}");
        assert_eq!(
            client.history().iter().filter(|c| c.command == "install_module").count(),
            before
        );
    }

    #[tokio::test]
    async fn move_module_retries_busy_and_confirms_placement() {
        let mut client = MockClient::new();
        client.push_reply(
            "list_modules",
            json!({"modules": [
                {"module_id": 601, "type_name": "Fuel Bay", "group_name": "Fuel", "online": true, "placement": {"section_id": 101, "level": 3, "x": 3, "y": 0}}
            ]}),
        );
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 601, "type_name": "Fuel Bay", "group_name": "Fuel", "online": true, "placement": {"section_id": 202, "level": 0, "x": -2, "y": -2}}
            ]}),
        );
        client.set_default(
            "list_fit_spots",
            json!({"spots": [
                {"section_id": 202, "level": 0, "x": -2, "y": -2, "rotation": 0}
            ]}),
        );
        client.push_error(
            "move_module",
            GameError::new(-32000, "busy", "busy: A change is already waiting"),
        );
        client.push_reply("move_module", json!({"pending": true}));
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);

        let spot = InteriorSpot {
            section_id: 202,
            level: 0,
            x: -2,
            y: -2,
            rotation: Some(0),
            tip_x: None,
            tip_y: None,
        };
        let out = execute_move_module(&mut client, &ModuleTarget::ById(601), None, Some(&spot), &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["module_id"], 601);
        let calls: Vec<_> = client.history().iter().filter(|c| c.command == "move_module").collect();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1].arguments["section_id"], 202);
        assert_eq!(calls[1].arguments["x"], -2);
    }

    #[tokio::test]
    async fn deliver_section_prefers_root_and_returns_new_section_id() {
        let mut client = MockClient::new();
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 502, "type_name": "Assembler", "group_name": "Industry", "online": true}
            ]}),
        );
        client.push_reply(
            "list_sections",
            json!({"sections": [
                {"section_id": 100, "root": false, "free_connectors": [4]},
                {"section_id": 200, "root": true, "free_connectors": [2]}
            ]}),
        );
        client.set_default(
            "list_sections",
            json!({"sections": [
                {"section_id": 100, "root": false, "free_connectors": [4]},
                {"section_id": 200, "root": true, "free_connectors": []},
                {"section_id": 300, "root": false, "free_connectors": [5, 6]}
            ]}),
        );
        client.set_default(
            "list_deliver_ports",
            json!({"ports": [
                {"port": [100, 4], "fits": [{"item_connector": 1, "rotation": 0}]},
                {"port": [200, 2], "fits": [{"item_connector": 1, "rotation": 90}]}
            ]}),
        );
        client.set_default("deliver_section", json!({"ok": true}));
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);

        let out = execute_deliver_section(
            &mut client,
            &ModuleTarget::ByName("Assembler".into()),
            None,
            None,
            None,
            None,
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(out["port"], json!([200, 2]));
        assert_eq!(out["rotation"], 90);
        assert_eq!(out["new_section_id"], 300);
    }

    #[tokio::test]
    async fn detach_section_enforces_dry_run_guards_before_confirm() {
        // Real Ghost Protocol wire format: code -32000, data.code "game_error",
        // data.detail.reason "confirm_needed" with sections_leaving / modules_leaving / etc.
        let confirm_err = |mut detail: Value| {
            if let Some(obj) = detail.as_object_mut() {
                obj.insert("reason".into(), json!("confirm_needed"));
            }
            GameError::from_rpc_error(&json!({
                "code": -32000,
                "message": "Detaching takes 1 Section and 16 modules off your ship: pass confirm true to detach",
                "data": {
                    "code": "game_error",
                    "detail": detail,
                }
            }))
        };
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);

        // 0. Dry-run-only (confirm: false) resolves section_id from module_id, auto-resolves
        //    connector_id from list_sections joints, parses live data.detail preview, and never
        //    sends confirm: true.
        let mut dry = MockClient::new();
        dry.set_default(
            "list_modules",
            json!({"modules": [{"module_id": 8801, "type_name": "Command Pod", "placement": {"section_id": 300}}]}),
        );
        dry.set_default(
            "list_sections",
            json!({"sections": [
                {"section_id": 200, "root": true, "joints": [{"connector": 5, "section_id": 300, "their_connector": 2}]},
                {"section_id": 300, "root": false, "joints": [{"connector": 2, "section_id": 200, "their_connector": 5}]}
            ]}),
        );
        dry.push_error(
            "detach_section",
            confirm_err(json!({
                "sections_leaving": [{"section_id": 300, "name": "Section #1"}],
                "modules_leaving": [{"module_id": 8801, "type_name": "Command Pod"}],
                "groups_lost": [],
                "links_cut": []
            })),
        );
        let preview_out = execute_detach_section(
            &mut dry,
            &DetachSectionParams {
                section_id: None,
                module_id: Some(8801),
                connector_id: None,
                confirm: false,
                expected_sections_leaving: None,
                expected_section_ids: &[],
                allow_groups_lost: false,
                allow_links_cut: false,
            },
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(preview_out["confirmed"], false);
        assert_eq!(preview_out["section_id"], 300);
        assert_eq!(preview_out["connector_id"], 2);
        assert_eq!(preview_out["sections_leaving"][0]["section_id"], 300);
        assert_eq!(preview_out["modules_leaving"][0]["module_id"], 8801);
        assert!(
            preview_out["message"]
                .as_str()
                .is_some_and(|m| m.contains("pass confirm true to detach")),
            "{preview_out}"
        );
        assert_eq!(dry.history().iter().filter(|c| c.command == "detach_section").count(), 1);

        // 0b. Real refusal (detail.reason == "refused") still fails the dry run.
        let mut refused = MockClient::new();
        refused.set_default("list_sections", json!({"sections": [{"section_id": 200}]}));
        refused.push_error(
            "detach_section",
            GameError::from_rpc_error(&json!({
                "code": -32000,
                "message": "Cannot detach root section",
                "data": {"code": "game_error", "detail": {"reason": "refused"}}
            })),
        );
        let err = execute_detach_section(
            &mut refused,
            &DetachSectionParams {
                section_id: Some(200),
                module_id: None,
                connector_id: Some(2),
                confirm: false,
                expected_sections_leaving: None,
                expected_section_ids: &[],
                allow_groups_lost: false,
                allow_links_cut: false,
            },
            &mut ctx,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("detach_section dry run failed"), "{err}");

        // 0c. A confirm_needed error without sections_leaving still succeeds for preview-only
        //     (logging message), while confirm: true refuses so dry-run guards cannot be bypassed.
        let msg_only_err = || {
            GameError::from_rpc_error(&json!({
                "code": -32000,
                "message": "Detaching takes 1 Section and 16 modules off your ship: pass confirm true to detach",
                "data": {"code": "game_error", "detail": {"reason": "confirm_needed"}}
            }))
        };
        let mut msg_only_dry = MockClient::new();
        msg_only_dry.set_default("list_sections", json!({"sections": [{"section_id": 200}, {"section_id": 300}]}));
        msg_only_dry.push_error("detach_section", msg_only_err());
        let msg_out = execute_detach_section(
            &mut msg_only_dry,
            &DetachSectionParams {
                section_id: Some(300),
                module_id: None,
                connector_id: Some(2),
                confirm: false,
                expected_sections_leaving: None,
                expected_section_ids: &[],
                allow_groups_lost: false,
                allow_links_cut: false,
            },
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(msg_out["confirmed"], false);
        assert!(
            msg_out["message"]
                .as_str()
                .is_some_and(|m| m.contains("16 modules")),
            "{msg_out}"
        );

        let mut msg_only_live = MockClient::new();
        msg_only_live.set_default("list_sections", json!({"sections": [{"section_id": 200}, {"section_id": 300}]}));
        msg_only_live.push_error("detach_section", msg_only_err());
        let err = execute_detach_section(
            &mut msg_only_live,
            &DetachSectionParams {
                section_id: Some(300),
                module_id: None,
                connector_id: Some(2),
                confirm: true,
                expected_sections_leaving: Some(1),
                expected_section_ids: &[],
                allow_groups_lost: false,
                allow_links_cut: false,
            },
            &mut ctx,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("missing sections_leaving"), "{err}");
        assert_eq!(msg_only_live.history().iter().filter(|c| c.command == "detach_section").count(), 1);

        // 1. Mismatched section count aborts without confirm:true.
        let mut client = MockClient::new();
        client.set_default("list_sections", json!({"sections": [{"section_id": 200}, {"section_id": 300}, {"section_id": 301}]}));
        client.push_error(
            "detach_section",
            confirm_err(json!({"sections_leaving": [300, 301], "groups_lost": [], "links_cut": []})),
        );
        let err = execute_detach_section(
            &mut client,
            &DetachSectionParams {
                section_id: Some(200),
                module_id: None,
                connector_id: Some(2),
                confirm: true,
                expected_sections_leaving: Some(1),
                expected_section_ids: &[],
                allow_groups_lost: false,
                allow_links_cut: false,
            },
            &mut ctx,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("expected 1 section(s) leaving, got 2"), "{err}");
        assert!(
            !client
                .history()
                .iter()
                .any(|c| c.command == "detach_section" && c.arguments["confirm"] == true)
        );

        // 2. Non-empty groups_lost aborts when allow_groups_lost is false.
        let mut client = MockClient::new();
        client.set_default("list_sections", json!({"sections": [{"section_id": 200}, {"section_id": 300}]}));
        client.push_error(
            "detach_section",
            confirm_err(json!({"sections_leaving": [300], "groups_lost": ["Fuel"], "links_cut": []})),
        );
        let err = execute_detach_section(
            &mut client,
            &DetachSectionParams {
                section_id: Some(200),
                module_id: None,
                connector_id: Some(2),
                confirm: true,
                expected_sections_leaving: Some(1),
                expected_section_ids: &[300],
                allow_groups_lost: false,
                allow_links_cut: false,
            },
            &mut ctx,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("groups_lost is non-empty"), "{err}");
        assert_eq!(client.history().iter().filter(|c| c.command == "detach_section").count(), 1);

        // 3. Non-empty links_cut aborts when allow_links_cut is false.
        let mut client = MockClient::new();
        client.set_default("list_sections", json!({"sections": [{"section_id": 200}, {"section_id": 300}]}));
        client.push_error(
            "detach_section",
            confirm_err(json!({"sections_leaving": [300], "groups_lost": [], "links_cut": [{"source": 1, "target": 2}]})),
        );
        let err = execute_detach_section(
            &mut client,
            &DetachSectionParams {
                section_id: Some(200),
                module_id: None,
                connector_id: Some(2),
                confirm: true,
                expected_sections_leaving: Some(1),
                expected_section_ids: &[300],
                allow_groups_lost: false,
                allow_links_cut: false,
            },
            &mut ctx,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("links_cut is non-empty"), "{err}");
        assert_eq!(client.history().iter().filter(|c| c.command == "detach_section").count(), 1);

        // 4. Clean dry run proceeds to confirm:true, waits for section count drop, and reports new_ship.
        let mut client = MockClient::new();
        client.set_default("get_ship_state", json!({"ball_id": "100"}));
        client.push_reply("list_sections", json!({"sections": [{"section_id": 200}, {"section_id": 300}, {"section_id": 301}]}));
        client.set_default("list_sections", json!({"sections": [{"section_id": 200}]}));
        client.push_reply("list_nearby", json!({"objects": []}));
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "900501", "item_id": 777001, "group_name": "Assembly", "name": "Assembly #NEW-1", "distance": 42.0}]}),
        );
        client.push_reply("list_ships", json!({"ships": []}));
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "900501", "ship_item_id": 777001, "name": "Assembly #NEW-1", "distance": 42.0}]}),
        );
        client.push_error(
            "detach_section",
            confirm_err(json!({"sections_leaving": [300, 301], "groups_lost": [], "links_cut": []})),
        );
        client.push_reply("detach_section", json!({"detached": true, "creation_id": 777001}));
        let out = execute_detach_section(
            &mut client,
            &DetachSectionParams {
                section_id: Some(200),
                module_id: None,
                connector_id: Some(2),
                confirm: true,
                expected_sections_leaving: Some(2),
                expected_section_ids: &[300, 301],
                allow_groups_lost: false,
                allow_links_cut: false,
            },
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(out["confirmed"], true);
        assert_eq!(out["sections_leaving"], json!([300, 301]));
        assert_eq!(out["new_ship"]["item_id"], 777001);
        assert_eq!(out["new_ship"]["ball_id"], "900501");
        assert_eq!(out["new_ship"]["name"], "Assembly #NEW-1");
        let calls: Vec<_> = client.history().iter().filter(|c| c.command == "detach_section").collect();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].arguments["confirm"], false);
        assert_eq!(calls[1].arguments["confirm"], true);
    }

    #[tokio::test]
    async fn link_unlink_and_move_cargo_work() {
        let mut client = MockClient::new();
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 701, "type_name": "Handling Room", "group_name": "Weapon", "online": true},
                {"module_id": 702, "type_name": "Cutting Laser", "group_name": "Weapon", "online": true},
                {"module_id": 703, "type_name": "Railgun", "group_name": "Weapon", "online": false}
            ]}),
        );
        client.set_default("link_modules", json!({"linked": true}));
        client.set_default("unlink_modules", json!({"unlinked": true}));
        client.set_default(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 801, "name": "Cargo Hold #A"},
                    {"container_id": 802, "name": "Cargo Hold #B"}
                ],
                "items": [
                    {"item_id": 901, "type_name": "Thruster", "quantity": 2.0, "container_id": 801},
                    {"item_id": 902, "type_name": "M-Lens", "quantity": 1.0, "container_id": 802}
                ]
            }),
        );
        client.set_default("move_to_container", json!({"moved": 1.0, "container_id": 802}));
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);

        execute_link_modules(
            &mut client,
            &ModuleTarget::ByName("Handling Room".into()),
            &ModuleTarget::ByName("Cutting Laser".into()),
            Some(&ModuleTarget::ById(703)),
            &mut ctx,
        )
        .await
        .unwrap();
        let link_call = client.history().iter().rfind(|c| c.command == "link_modules").unwrap();
        assert_eq!(link_call.arguments, json!({"source_id": 701, "target_id": 702, "swap_off": 703}));

        execute_unlink_modules(
            &mut client,
            &ModuleTarget::ById(701),
            &ModuleTarget::ById(702),
            &mut ctx,
        )
        .await
        .unwrap();
        let unlink_call = client.history().iter().rfind(|c| c.command == "unlink_modules").unwrap();
        assert_eq!(unlink_call.arguments, json!({"source_id": 701, "target_id": 702}));

        let moved = execute_move_cargo(
            &mut client,
            Some("Thruster"),
            None,
            None,
            Some("Cargo Hold #B"),
            Some(1.0),
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(moved["moved"], true);
        let mc = client.history().iter().rfind(|c| c.command == "move_to_container").unwrap();
        assert_eq!(mc.arguments, json!({"item_id": 901, "container_id": 802, "quantity": 1.0}));

        // Already in target container is a no-op without calling move_to_container again.
        let before = client.history().iter().filter(|c| c.command == "move_to_container").count();
        let same = execute_move_cargo(
            &mut client,
            Some("M-Lens"),
            None,
            Some(802),
            None,
            None,
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(same["already_there"], true);
        assert_eq!(client.history().iter().filter(|c| c.command == "move_to_container").count(), before);
    }

    #[tokio::test]
    async fn merge_section_enforces_preview_exterior_and_load_guards() {
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);

        // 1. Exterior count > 15 aborts without calling merge_section.
        let mut client = MockClient::new();
        client.set_default("list_sections", json!({"sections": [{"section_id": 100}]}));
        client.set_default(
            "get_merge_preview",
            json!({"mergeable": true, "exterior_modules": {"now": 10, "after": 16, "limit": 15}, "sections": []}),
        );
        let err = execute_merge_section(&mut client, None, None, false, &mut ctx)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("exceed limit (15)"), "{err}");
        assert!(!client.history().iter().any(|c| c.command == "merge_section"));

        // 2. Critical load aborts even with allow_overloaded=true.
        let mut client = MockClient::new();
        client.set_default("list_sections", json!({"sections": [{"section_id": 100}]}));
        client.set_default(
            "get_merge_preview",
            json!({"mergeable": true, "exterior_modules": {"now": 8, "after": 10, "limit": 15}, "sections": [{"section_id": 100, "load_mark": "Critical"}]}),
        );
        let err = execute_merge_section(&mut client, None, None, true, &mut ctx)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("critical load"), "{err}");
        assert!(!client.history().iter().any(|c| c.command == "merge_section"));

        // 3. Clean preview proceeds to merge_section.
        let mut client = MockClient::new();
        client.push_reply("list_sections", json!({"sections": [{"section_id": 100}]}));
        client.set_default("list_sections", json!({"sections": [{"section_id": 100}, {"section_id": 200}]}));
        client.set_default(
            "get_merge_preview",
            json!({"mergeable": true, "exterior_modules": {"now": 8, "after": 10, "limit": 15}, "sections": [{"section_id": 100, "load_mark": ""}]}),
        );
        client.set_default("merge_section", json!({"merged": true}));
        let out = execute_merge_section(&mut client, None, None, false, &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["result"]["merged"], true);
        assert!(client.history().iter().any(|c| c.command == "merge_section"));
    }

    #[test]
    fn shipbuilding_steps_lint_validation() {
        use crate::lint::{LintOptions, Severity, lint_mission};
        use crate::mission::parse_mission_doc_str;

        let valid = r#"{
            "format": 1,
            "name": "section-assembly",
            "steps": [
                { "do": "deliver_section", "module": "Assembler", "section_id": 200 },
                { "do": "install", "type": "Cargo Hold", "from_module": "Assembler", "spot": { "section_id": 300, "level": 0, "x": -2, "y": -5, "rotation": 0 } },
                { "do": "move_module", "module": "Fuel Bay", "spot": { "section_id": 300, "level": 0, "x": 2, "y": -5, "rotation": 90 } },
                { "do": "move_cargo", "type": "Thruster", "container_id": 802 },
                { "do": "link_modules", "source": "Handling Room", "target": "Cutting Laser" },
                { "do": "unlink_modules", "source": "Handling Room", "target": "Cutting Laser" },
                { "do": "detach_section", "section_id": 200, "connector_id": 2, "expected_sections_leaving": 1 },
                { "do": "merge_section", "max_exterior": 15 }
            ]
        }"#;
        let doc = parse_mission_doc_str(valid).unwrap();
        let report = lint_mission(&doc, LintOptions { strict: true });
        assert!(
            report.diagnostics.iter().all(|d| d.severity != Severity::Error),
            "unexpected strict lint errors: {:?}",
            report.diagnostics
        );

        let missing_expect = parse_mission_doc_str(
            r#"{"format": 1, "name": "bad-detach", "steps": [{"do": "detach_section", "section_id": 200, "connector_id": 2, "confirm": true}]}"#,
        )
        .unwrap();
        let r = lint_mission(&missing_expect, LintOptions { strict: true });
        assert!(r.diagnostics.iter().any(|d| d.code == "detach_missing_expectation"));

        // Dry-run detach_section named by module_id alone (confirm omitted -> false) passes strict lint.
        let dry_by_mod = parse_mission_doc_str(
            r#"{"format": 1, "name": "dry-detach", "steps": [{"do": "detach_section", "module_id": 8801}]}"#,
        )
        .unwrap();
        let r_dry = lint_mission(&dry_by_mod, LintOptions { strict: true });
        assert!(
            r_dry.diagnostics.iter().all(|d| d.severity != Severity::Error),
            "{:?}",
            r_dry.diagnostics
        );

        let bad_rot = parse_mission_doc_str(
            r#"{"format": 1, "name": "bad-rot", "steps": [{"do": "move_module", "module": "Fuel Bay", "spot": {"section_id": 300, "level": 0, "x": 0, "y": 0, "rotation": 45}}]}"#,
        )
        .unwrap();
        let r = lint_mission(&bad_rot, LintOptions { strict: true });
        assert!(r.diagnostics.iter().any(|d| d.code == "invalid_spot_rotation"));
    }

    #[tokio::test]
    async fn load_charge_loads_empty_cutting_lasers_only_and_skips_loaded() {
        let mut client = MockClient::new();
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": "laser-1", "type_name": "Cutting Laser", "online": true},
                {"module_id": "laser-2", "type_name": "Cutting Laser", "online": true}
            ]}),
        );
        // laser-1 already has M-Lens loaded; laser-2 has no lens loaded and M-Lens + Synthetic Mining Lens available.
        client.push_reply(
            "list_charges",
            json!({"loaded": {"type_id": 91001, "type_name": "M-Lens"}, "available": []}),
        );
        client.push_reply(
            "list_charges",
            json!({"loaded": null, "available": [
                {"type_id": 91002, "type_name": "Synthetic Mining Lens"},
                {"type_id": 91001, "type_name": "M-Lens"}
            ]}),
        );
        client.set_default("load_charge", json!({"ok": true}));

        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_load_charge(
            &mut client,
            "Cutting Laser",
            Some("M-Lens"),
            &["Synthetic Mining Lens".to_owned()],
            true,
            &mut ctx,
        )
        .await
        .expect("load_charge should load empty laser-2 with M-Lens");
        assert_eq!(out["loaded"].as_array().map(Vec::len), Some(1));
        assert_eq!(out["skipped"].as_array().map(Vec::len), Some(1));
        assert_eq!(out["loaded"][0]["module_id"], "laser-2");
        assert_eq!(out["loaded"][0]["charge"], "M-Lens");
        let calls: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "load_charge")
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, json!({"module_id": "laser-2", "type_id": 91001}));
    }

    #[tokio::test]
    async fn link_modules_is_idempotent_when_already_linked() {
        let mut client = MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": "room-1", "type_name": "Handling Room", "online": true},
                {"module_id": "laser-1", "type_name": "Cutting Laser", "online": true}
            ]}),
        );
        client.push_error(
            "link_modules",
            GameError::new(-32000, "already_linked", "They are linked already: unlink_modules drops the link"),
        );
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_link_modules(
            &mut client,
            &ModuleTarget::ByName("Handling Room".into()),
            &ModuleTarget::ByName("Cutting Laser".into()),
            None,
            &mut ctx,
        )
        .await
        .expect("link_modules must treat 'linked already' as idempotent success");
        assert_eq!(out["already_linked"], true);
    }

    #[tokio::test]
    async fn install_exterior_prefers_existing_type_facing_reports_spots_and_checks_offline_reason() {
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };

        // 1. With no facing given, prefers the y- facing of an already-fitted online Leap Booster
        //    over a closer x+ spot, and auto-links if the newly fitted module needs a link.
        let mut client = MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        client.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 502, "type_name": "Leap Booster", "quantity": 1}]}),
        );
        client.set_default("show_info", json!({"title": "Leap Booster", "attributes": []}));
        client.set_default(
            "list_exterior_spots",
            json!({"spots": [
                {"section_id": 10, "level": 0, "x": 1, "y": 0, "facing": "x+", "quarter_turns": 0},
                {"section_id": 10, "level": 0, "x": 4, "y": 4, "facing": "y-", "quarter_turns": 3},
            ], "truncated": false}),
        );
        client.set_default("install_exterior_module", json!({"ok": true}));
        client.set_default(
            "list_module_links",
            json!({"modules": [{"module_id": 100, "role": "free"}]}),
        );
        client.set_default("link_modules", json!({"linked": true}));
        // Initial list_modules before install, during wait_for_module_change, after install
        // (held for link), and after auto-link (online).
        let before = json!({"modules": [
            {"module_id": 100, "type_name": "Leap", "online": true, "placement": {"section_id": 10, "level": 0, "x": 0, "y": 0}},
            {"module_id": 501, "type_name": "Leap Booster", "online": true, "placement": {"section_id": 10, "level": 0, "x": 3, "y": 4, "facing": "y-", "quarter_turns": 3}},
        ]});
        let held = json!({"modules": [
            {"module_id": 100, "type_name": "Leap", "online": true, "placement": {"section_id": 10, "level": 0, "x": 0, "y": 0}},
            {"module_id": 501, "type_name": "Leap Booster", "online": true, "placement": {"section_id": 10, "level": 0, "x": 3, "y": 4, "facing": "y-", "quarter_turns": 3}},
            {"module_id": 502, "type_name": "Leap Booster", "online": false, "offline_reason": "Held back: it needs a link from an online Module", "placement": {"section_id": 10, "level": 0, "x": 4, "y": 4, "facing": "y-", "quarter_turns": 3}},
        ]});
        let online = json!({"modules": [
            {"module_id": 100, "type_name": "Leap", "online": true, "placement": {"section_id": 10, "level": 0, "x": 0, "y": 0}},
            {"module_id": 501, "type_name": "Leap Booster", "online": true, "placement": {"section_id": 10, "level": 0, "x": 3, "y": 4, "facing": "y-", "quarter_turns": 3}},
            {"module_id": 502, "type_name": "Leap Booster", "online": true, "offline_reason": null, "placement": {"section_id": 10, "level": 0, "x": 4, "y": 4, "facing": "y-", "quarter_turns": 3}},
        ]});
        client.push_reply("list_modules", before.clone());
        client.push_reply("list_modules", before.clone());
        client.push_reply("list_modules", before.clone());
        client.push_reply("list_modules", before);
        client.push_reply("list_modules", held.clone());
        client.push_reply("list_modules", held);
        client.set_default("list_modules", online);
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_install_exterior(&mut client, "Leap Booster", None, None, None, &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["spot"]["facing"], "y-");
        assert_eq!(out["linked_to"], 100);

        // 2. When requested facing is absent, error reports listed spot count and seen facings.
        let mut no_face = MockClient::new();
        no_face.set_default("list_abilities", json!({"modules": []}));
        no_face.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        no_face.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        no_face.set_default("list_modules", json!({"modules": []}));
        no_face.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 503, "type_name": "Leap Booster", "quantity": 1}]}),
        );
        no_face.set_default("show_info", json!({"title": "Leap Booster", "attributes": []}));
        no_face.set_default(
            "list_exterior_spots",
            json!({"spots": [
                {"section_id": 10, "level": 0, "x": 1, "y": 0, "facing": "x+", "quarter_turns": 0},
                {"section_id": 10, "level": 0, "x": -1, "y": 0, "facing": "x-", "quarter_turns": 0},
            ], "truncated": false}),
        );
        let mut ctx2 = ExecContext::new(0.0, &opts);
        let err = execute_install_exterior(&mut no_face, "Leap Booster", Some("y-"), None, None, &mut ctx2)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("facing \"y-\"") && err.contains("2 spot(s) listed") && err.contains("x+, x-"),
            "{err}"
        );

        // 3. When the installed module is held offline for facing, rollback uninstalls it and
        //    bails with the facing reason if no alternative spot remains.
        let mut bad_face = MockClient::new();
        bad_face.set_default("list_abilities", json!({"modules": []}));
        bad_face.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        bad_face.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        bad_face.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 504, "type_name": "Leap Booster", "quantity": 1}]}),
        );
        bad_face.set_default("show_info", json!({"title": "Leap Booster", "attributes": []}));
        bad_face.set_default(
            "list_exterior_spots",
            json!({"spots": [
                {"section_id": 10, "level": 0, "x": 1, "y": 0, "facing": "x+", "quarter_turns": 0},
            ], "truncated": false}),
        );
        bad_face.set_default("install_exterior_module", json!({"ok": true}));
        bad_face.set_default("uninstall_module", json!({"ok": true}));
        bad_face.push_reply("list_modules", json!({"modules": []}));
        bad_face.push_reply("list_modules", json!({"modules": []}));
        bad_face.push_reply("list_modules", json!({"modules": []}));
        bad_face.push_reply("list_modules", json!({"modules": []}));
        bad_face.push_reply(
            "list_modules",
            json!({"modules": [
                {"module_id": 504, "type_name": "Leap Booster", "online": false, "offline_reason": "must face backward"}
            ]}),
        );
        bad_face.push_reply(
            "list_modules",
            json!({"modules": [
                {"module_id": 504, "type_name": "Leap Booster", "online": false, "offline_reason": "must face backward"}
            ]}),
        );
        bad_face.set_default("list_modules", json!({"modules": []}));
        let mut ctx3 = ExecContext::new(0.0, &opts);
        let err3 = execute_install_exterior(&mut bad_face, "Leap Booster", None, None, None, &mut ctx3)
            .await
            .unwrap_err()
            .to_string();
        assert!(err3.contains("must face backward"), "{err3}");
        assert!(
            bad_face
                .history()
                .iter()
                .any(|c| c.command == "uninstall_module" && c.arguments["module_id"] == 504),
            "must roll back misaligned module instead of leaving it bolted on"
        );
    }

    /// A ship of nine Sections with 190 spots each, of which the game lists 60 at a time, for one Section when asked.
    struct ManySpots {
        client: MockClient,
        fitted: Vec<Value>,
        pages: Vec<Option<u64>>,
        works_at: (u64, &'static str),
    }

    impl GhostClient for ManySpots {
        type Beside = MockClient;

        async fn beside(&self) -> Result<Self::Beside> {
            self.client.beside().await
        }

        fn holds_lease(&self) -> bool {
            self.client.holds_lease()
        }

        async fn try_claim(&mut self, controller_id: &str, ttl_s: u32) -> Result<Value> {
            self.client.try_claim(controller_id, ttl_s).await
        }

        async fn release(&mut self) -> Result<()> {
            self.client.release().await
        }

        async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
            self.client.wait_event(names, timeout).await
        }

        fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
            self.client.kept()
        }

        fn since_landing(&self) -> Option<Duration> {
            self.client.since_landing()
        }

        fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>> {
            self.client.recent_events(name, within)
        }

        fn set_harmless(&self, ships: HashSet<String>) {
            self.client.set_harmless(ships);
        }

        fn is_in_front(&self) -> Option<bool> {
            self.client.is_in_front()
        }

        async fn call(&mut self, command: &str, args: Value) -> Result<Value> {
            match command {
                "list_exterior_spots" => {
                    let only = args["section_id"].as_u64();
                    self.pages.push(only);
                    let all: Vec<_> = (1..=9_u64)
                        .filter(|section| only.is_none_or(|id| id == *section))
                        .flat_map(|section| (0..190).map(move |x| {
                            let side = ["up", "down", "x-", "x+", "y-"][x % 5];
                            json!({"section_id": section, "level": 3, "x": x, "y": 1, "quarter_turns": 0, "facing": side})
                        }))
                        .filter(|spot| !self.fitted.iter().any(|m| m["placement"]["section_id"] == spot["section_id"]
                            && m["placement"]["x"] == spot["x"]))
                        .collect();
                    let first = args["offset"].as_u64().unwrap() as usize;
                    let page: Vec<_> = all.iter().skip(first).take(60).cloned().collect();
                    Ok(json!({"count": all.len(), "spots": page}))
                }
                "install_exterior_module" => {
                    let is_good = (args["section_id"].as_u64().unwrap(), args["facing"].as_str().unwrap()) == self.works_at;
                    self.fitted.push(json!({
                        "module_id": 700 + self.fitted.len(), "type_name": "Leap Booster", "online": is_good,
                        "offline_reason": if is_good { Value::Null } else { json!("must face backward") },
                        "placement": args,
                    }));
                    Ok(json!({"fitted": true}))
                }
                "uninstall_module" => {
                    self.fitted.retain(|m| m["module_id"] != args["module_id"]);
                    Ok(json!({"ok": true}))
                }
                "list_modules" => Ok(json!({"modules": self.fitted})),
                _ => self.client.call(command, args).await,
            }
        }
    }

    #[tokio::test]
    async fn boosters_on_a_large_ship_list_its_spots_once_and_then_only_the_section_that_works() {
        let mut client = MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        client.set_default("list_cargo", json!({"items": [{"item_id": 502, "type_name": "Leap Booster", "quantity": 6}]}));
        client.set_default("show_info", json!({"title": "Leap Booster", "attributes": []}));
        let mut ship = ManySpots { client, fitted: Vec::new(), pages: Vec::new(), works_at: (3, "x-") };
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);

        // Several places are refused before the one that works, and the spots are listed once for all of them.
        let first = execute_install_exterior(&mut ship, "Leap Booster", None, None, None, &mut ctx).await.unwrap();
        assert_eq!((&first["spot"]["section_id"], &first["spot"]["facing"]), (&json!(3), &json!("x-")));
        assert_eq!(ship.pages, vec![None; 29]);

        // The next one goes beside it, and the game is asked for that Section alone.
        ship.pages.clear();
        let second = execute_install_exterior(&mut ship, "Leap Booster", None, None, None, &mut ctx).await.unwrap();
        assert_eq!((&second["spot"]["section_id"], &second["spot"]["facing"]), (&json!(3), &json!("x-")));
        assert_eq!(ship.pages, vec![Some(3); 4]);

        // A Section without the wanted side still says what the whole ship has.
        let none = execute_install_exterior(&mut ship, "Leap Booster", Some("y+"), Some(3), None, &mut ctx).await;
        let none = none.unwrap_err().to_string();
        assert!(none.contains("1708 spot(s) listed across sections [1, 2, 3, 4, 5, 6, 7, 8, 9]"), "{none}");
    }

    #[tokio::test]
    async fn install_exterior_spreads_cast_torches_across_opposite_and_distinct_facings() {
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };

        // 1. Existing Cast Torch on y+: next Cast Torch must pick opposite facing y- (not bunch on y+).
        let mut client = MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        client.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 601, "type_name": "Cast Torch", "quantity": 1}]}),
        );
        client.set_default("show_info", json!({"title": "Cast Torch", "attributes": []}));
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 600, "type_name": "Cast Torch", "online": true,
                 "placement": {"section_id": 10, "level": 0, "x": -2, "y": 4, "facing": "y+"}}
            ]}),
        );
        client.set_default(
            "list_exterior_spots",
            json!({"spots": [
                {"section_id": 10, "level": 0, "x": -3, "y": 4, "facing": "y+", "quarter_turns": 0},
                {"section_id": 10, "level": 0, "x": 4, "y": 0, "facing": "x+", "quarter_turns": 0},
                {"section_id": 10, "level": 0, "x": 0, "y": -4, "facing": "y-", "quarter_turns": 0},
            ], "truncated": false}),
        );
        client.set_default("install_exterior_module", json!({"ok": true}));
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_install_exterior(&mut client, "Cast Torch", None, None, None, &mut ctx).await.unwrap();
        assert_eq!(out["spot"]["facing"], "y-", "2nd Cast Torch must prefer opposite face y-: {out}");

        // 2. Existing Cast Torches on y+ and y-: 3rd Cast Torch must pick unused facing x+.
        let mut third = MockClient::new();
        third.set_default("list_abilities", json!({"modules": []}));
        third.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        third.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        third.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 602, "type_name": "Cast Torch", "quantity": 1}]}),
        );
        third.set_default("show_info", json!({"title": "Cast Torch", "attributes": []}));
        third.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 600, "type_name": "Cast Torch", "online": true,
                 "placement": {"section_id": 10, "level": 0, "x": -2, "y": 4, "facing": "y+"}},
                {"module_id": 601, "type_name": "Cast Torch", "online": true,
                 "placement": {"section_id": 10, "level": 0, "x": 0, "y": -4, "facing": "y-"}}
            ]}),
        );
        third.set_default(
            "list_exterior_spots",
            json!({"spots": [
                {"section_id": 10, "level": 0, "x": -3, "y": 4, "facing": "y+", "quarter_turns": 0},
                {"section_id": 10, "level": 0, "x": 1, "y": -4, "facing": "y-", "quarter_turns": 0},
                {"section_id": 10, "level": 0, "x": 4, "y": 0, "facing": "x+", "quarter_turns": 0},
            ], "truncated": false}),
        );
        third.set_default("install_exterior_module", json!({"ok": true}));
        let mut ctx2 = ExecContext::new(0.0, &opts);
        let out2 = execute_install_exterior(&mut third, "Cast Torch", None, None, None, &mut ctx2).await.unwrap();
        assert_eq!(out2["spot"]["facing"], "x+", "3rd Cast Torch must pick unused face x+: {out2}");
    }

    #[tokio::test]
    async fn install_exterior_waits_for_transient_coming_online_and_recovers_on_retry() {
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };

        // 1. Newly fitted Cast Torch initially reports "Waiting to come online", then comes online.
        let mut wait_on = MockClient::new();
        wait_on.set_default("list_abilities", json!({"modules": []}));
        wait_on.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        wait_on.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        wait_on.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 701, "type_name": "Cast Torch", "quantity": 1}]}),
        );
        wait_on.set_default("show_info", json!({"title": "Cast Torch", "attributes": []}));
        wait_on.set_default(
            "list_exterior_spots",
            json!({"spots": [{"section_id": 10, "level": 0, "x": 4, "y": 0, "facing": "x+", "quarter_turns": 0}], "truncated": false}),
        );
        wait_on.set_default("install_exterior_module", json!({"ok": true}));
        wait_on.push_reply("list_modules", json!({"modules": []}));
        wait_on.push_reply("list_modules", json!({"modules": []}));
        wait_on.push_reply(
            "list_modules",
            json!({"modules": [{"module_id": 701, "type_name": "Cast Torch", "online": false, "offline_reason": "Waiting to come online"}]}),
        );
        wait_on.push_reply(
            "list_modules",
            json!({"modules": [{"module_id": 701, "type_name": "Cast Torch", "online": false, "offline_reason": "Waiting to come online"}]}),
        );
        wait_on.set_default(
            "list_modules",
            json!({"modules": [{"module_id": 701, "type_name": "Cast Torch", "online": true}]}),
        );
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_install_exterior(&mut wait_on, "Cast Torch", None, None, None, &mut ctx).await.unwrap();
        assert_eq!(out["type"], "Cast Torch");

        // 2. Retry when cargo is empty because the torch is already fitted and waiting to come online.
        let mut retry = MockClient::new();
        retry.set_default("list_abilities", json!({"modules": []}));
        retry.set_default("list_cargo", json!({"items": []}));
        retry.push_reply(
            "list_modules",
            json!({"modules": [{"module_id": 701, "type_name": "Cast Torch", "online": false, "offline_reason": "Waiting to come online"}]}),
        );
        retry.set_default(
            "list_modules",
            json!({"modules": [{"module_id": 701, "type_name": "Cast Torch", "online": true}]}),
        );
        let mut ctx2 = ExecContext::new(0.0, &opts);
        let out2 = execute_install_exterior(&mut retry, "Cast Torch", None, None, None, &mut ctx2).await.unwrap();
        assert_eq!(out2["already_fitted"], true);
        assert_eq!(out2["online"], true);
    }

    #[tokio::test]
    async fn install_exterior_with_section_id_picks_anchor_only_on_requested_section() {
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let mut client = MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default("show_info", json!({"attributes": []}));
        client.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        client.set_default("list_cargo", json!({"items": [{"item_id": 910, "type_name": "Hatch"}]}));
        client.set_default("get_ship_stats", json!({"power_available": 100.0, "power_used": 10.0}));
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 101, "type_name": "Command Module", "online": true, "placement": {"section_id": 100, "level": 0, "x": 0, "y": 0}}
            ]}),
        );
        client.set_default(
            "list_exterior_spots",
            json!({
                "truncated": false,
                "spots": [
                    {"section_id": 100, "level": 0, "x": 1, "y": 0, "facing": "x+", "quarter_turns": 0},
                    {"section_id": 200, "level": 1, "x": 2, "y": -1, "facing": "y+", "quarter_turns": 1}
                ]
            }),
        );
        client.set_default("install_exterior_module", json!({"installed": true}));
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_install_exterior(&mut client, "Hatch", None, Some(200), None, &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["spot"]["section_id"], 200);
        let call = client
            .history()
            .iter()
            .find(|c| c.command == "install_exterior_module")
            .unwrap();
        assert_eq!(call.arguments["section_id"], 200);
        assert_eq!(call.arguments["x"], 2);

        // Requesting a section_id with no listed spots fails cleanly and names the sections that DO have spots.
        let mut missing = MockClient::new();
        missing.set_default("list_abilities", json!({"modules": []}));
        missing.set_default("show_info", json!({"attributes": []}));
        missing.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        missing.set_default("list_cargo", json!({"items": [{"item_id": 910, "type_name": "Hatch"}]}));
        missing.set_default("get_ship_stats", json!({"power_available": 100.0, "power_used": 10.0}));
        missing.set_default("list_modules", json!({"modules": []}));
        missing.set_default(
            "list_exterior_spots",
            json!({
                "truncated": false,
                "spots": [{"section_id": 100, "level": 0, "x": 1, "y": 0, "facing": "x+", "quarter_turns": 0}]
            }),
        );
        let mut ctx2 = ExecContext::new(0.0, &opts);
        let err = execute_install_exterior(&mut missing, "Hatch", None, Some(300), None, &mut ctx2)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("on section 300") && err.contains("100"), "{err}");
    }

    #[tokio::test]
    async fn install_exterior_rolls_back_rotated_section_and_finds_working_aft_face() {
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        // Multi-section hull: section 10 has an online Leap Booster on y- (no free spots left on
        // section 10), while rotated section 20 has spots on y- (held back: must face backward)
        // and x+ (aligned aft, comes online).
        let mut client = MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        client.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 801, "type_name": "Leap Booster", "quantity": 1}]}),
        );
        client.set_default("show_info", json!({"title": "Leap Booster", "attributes": []}));
        client.set_default(
            "list_exterior_spots",
            json!({"spots": [
                {"section_id": 20, "level": 0, "x": 1, "y": 0, "facing": "y-", "quarter_turns": 0},
                {"section_id": 20, "level": 0, "x": 2, "y": 0, "facing": "x+", "quarter_turns": 1},
            ], "truncated": false}),
        );
        client.set_default("install_exterior_module", json!({"ok": true}));
        client.set_default("uninstall_module", json!({"ok": true}));

        let base = json!({"modules": [
            {"module_id": 100, "type_name": "Leap", "online": true, "placement": {"section_id": 10, "level": 0, "x": 0, "y": 0}},
            {"module_id": 501, "type_name": "Leap Booster", "online": true, "placement": {"section_id": 10, "level": 0, "x": 3, "y": 4, "facing": "y-"}},
        ]});
        let bad_attempt = json!({"modules": [
            {"module_id": 100, "type_name": "Leap", "online": true, "placement": {"section_id": 10, "level": 0, "x": 0, "y": 0}},
            {"module_id": 501, "type_name": "Leap Booster", "online": true, "placement": {"section_id": 10, "level": 0, "x": 3, "y": 4, "facing": "y-"}},
            {"module_id": 801, "type_name": "Leap Booster", "online": false, "offline_reason": "Held back: must face backward", "placement": {"section_id": 20, "level": 0, "x": 1, "y": 0, "facing": "y-"}},
        ]});
        let good_attempt = json!({"modules": [
            {"module_id": 100, "type_name": "Leap", "online": true, "placement": {"section_id": 10, "level": 0, "x": 0, "y": 0}},
            {"module_id": 501, "type_name": "Leap Booster", "online": true, "placement": {"section_id": 10, "level": 0, "x": 3, "y": 4, "facing": "y-"}},
            {"module_id": 801, "type_name": "Leap Booster", "online": true, "offline_reason": null, "placement": {"section_id": 20, "level": 0, "x": 2, "y": 0, "facing": "x+"}},
        ]});
        // Attempt 1: 4 pre-install checks -> installed on (20, y-) -> held back -> rolled back -> gone.
        for _ in 0..4 {
            client.push_reply("list_modules", base.clone());
        }
        client.push_reply("list_modules", bad_attempt.clone());
        client.push_reply("list_modules", bad_attempt);
        client.push_reply("list_modules", base.clone());
        // Attempt 2: 4 pre-install checks -> installed on (20, x+) -> online.
        for _ in 0..4 {
            client.push_reply("list_modules", base.clone());
        }
        client.set_default("list_modules", good_attempt);

        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_install_exterior(&mut client, "Leap Booster", None, None, None, &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["spot"]["section_id"], 20);
        assert_eq!(out["spot"]["facing"], "x+");
        let installs: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "install_exterior_module")
            .map(|c| (c.arguments["section_id"].as_u64(), c.arguments["facing"].as_str().unwrap().to_owned()))
            .collect();
        assert_eq!(installs, vec![(Some(20), "y-".into()), (Some(20), "x+".into())]);
        let uninstalls: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "uninstall_module")
            .map(|c| c.arguments["module_id"].clone())
            .collect();
        assert_eq!(uninstalls, vec![json!(801)], "misaligned first attempt must be uninstalled before retrying");
    }

    #[tokio::test]
    async fn install_exterior_prefers_aligned_section_when_facing_given_without_section_id() {
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let mut client = MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        client.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 802, "type_name": "Leap Twin Booster", "quantity": 1}]}),
        );
        client.set_default("show_info", json!({"title": "Leap Twin Booster", "attributes": []}));
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 10, "type_name": "Thruster", "online": true, "placement": {"section_id": 10, "level": 0, "x": 5, "y": 5, "facing": "y-"}},
                {"module_id": 20, "type_name": "Cargo Hold", "online": true, "placement": {"section_id": 20, "level": 0, "x": 0, "y": 0}},
            ]}),
        );
        // Section 20 has a closer y- spot (distance 1 to online Cargo Hold), but section 10 already
        // proved y- faces aft via its online Thruster, so section 10 must be chosen first.
        client.set_default(
            "list_exterior_spots",
            json!({"spots": [
                {"section_id": 20, "level": 0, "x": 1, "y": 0, "facing": "y-", "quarter_turns": 0},
                {"section_id": 10, "level": 0, "x": 0, "y": 0, "facing": "y-", "quarter_turns": 3},
            ], "truncated": false}),
        );
        client.set_default("install_exterior_module", json!({"ok": true}));

        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_install_exterior(&mut client, "Leap Twin Booster", Some("y-"), None, None, &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["spot"]["section_id"], 10);
        assert_eq!(out["spot"]["facing"], "y-");
    }
}
