//! Fits modules from the hold onto the ship, and none that the generator cannot feed.
//!
//! A module that draws more than the generator has left trips the main breaker as it comes online, and then
//! everything is down, the Leap included. A hot hull lowers what the generator gives.

use crate::exec::ExecContext;
use crate::exec::flight::{break_cloak, ensure_uncloaked, is_cloak_refusal};
use crate::exec::pace::{Patience, Trend};
use crate::resolve::{find_cargo_item, resolve_module, resolve_module_for_online};
use crate::step::{ExteriorSpot, ModuleTarget};
use anyhow::{Context, Result, bail};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::time::Duration;

/// How many looks in a row may find no more power than before until a wait for it is over.
const LOOKS_WITHOUT_GAIN: usize = 10;
/// Maximum retries when a fit RPC returns `"busy: A change is already waiting"`.
const FIT_BUSY_RETRIES: usize = 6;
/// Maximum `list_modules` confirmation polls after a fit change before timing out.
const FIT_CONFIRM_POLLS: usize = 8;

fn is_fit_busy(err: &anyhow::Error) -> bool {
    let msg = format!("{err:#}").to_ascii_lowercase();
    msg.contains("busy") || msg.contains("change is already waiting") || msg.contains("already waiting")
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
        tokio::time::sleep(delay).await;
    }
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
                tokio::time::sleep(delay).await;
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

/// Executes `Step::Install`.
pub(crate) async fn execute_install(
    client: &mut impl GhostClient,
    module_type: &str,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    ensure_uncloaked(client, ctx, "install").await?;
    let item_id = in_the_hold(client, module_type).await?;
    wait_for_power(client, &item_id, ctx).await?;
    let before_count = modules(client)
        .await
        .ok()
        .map(|m| (m.len(), count_fitted_type(&m, module_type)));
    let started = tokio::time::Instant::now();
    let delay = ctx.options.poll_interval.min(Duration::from_millis(500));
    let mut fitted = None;
    for attempt in 0..=FIT_BUSY_RETRIES {
        match fit_inside(client, &item_id).await {
            Ok(res) => {
                fitted = res;
                break;
            }
            Err(err) if is_fit_busy(&err) && attempt < FIT_BUSY_RETRIES => {
                tokio::time::sleep(delay).await;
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
                fitted = fit_inside(client, &item_id).await?;
                break;
            }
            Err(err) => return Err(err),
        }
    }
    let result = fitted
        .with_context(|| format!("no interior fit spot available for \"{module_type}\""))?;
    if let Some((before_total, before)) = before_count {
        wait_for_module_change(client, ctx, |mods| {
            mods.len() > before_total
                || count_fitted_type(mods, module_type) > before
                || mods.iter().any(|m| m["module_id"] == item_id)
        })
        .await;
    }
    Ok(json!({"type": module_type, "result": result}))
}

/// Executes `Step::InstallExterior`.
pub(crate) async fn execute_install_exterior(
    client: &mut impl GhostClient,
    module_type: &str,
    facing: Option<&str>,
    want_spot: Option<&ExteriorSpot>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    ensure_uncloaked(client, ctx, "install_exterior").await?;
    let item_id = in_the_hold(client, module_type).await?;
    wait_for_power(client, &item_id, ctx).await?;
    let before_count = modules(client)
        .await
        .ok()
        .map(|m| (m.len(), count_fitted_type(&m, module_type)));
    let started = tokio::time::Instant::now();
    let delay = ctx.options.poll_interval.min(Duration::from_millis(500));
    let mut fitted = None;
    for attempt in 0..=FIT_BUSY_RETRIES {
        match fit_outside(client, &item_id, facing, want_spot).await {
            Ok(res) => {
                fitted = res;
                break;
            }
            Err(err) if is_fit_busy(&err) && attempt < FIT_BUSY_RETRIES => {
                tokio::time::sleep(delay).await;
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
                fitted = fit_outside(client, &item_id, facing, want_spot).await?;
                break;
            }
            Err(err) => return Err(err),
        }
    }
    let (spot, result) = fitted
        .with_context(|| match want_spot {
            Some(want) => format!(
                "requested exterior fit spot (section_id={}, level={}, x={}, y={}, rotation={:?}) is not among the game's listed fit spots for \"{module_type}\"",
                want.section_id, want.level, want.x, want.y, want.rotation
            ),
            None => format!("no exterior fit spot available for \"{module_type}\""),
        })?;
    if let Some((before_total, before)) = before_count {
        wait_for_module_change(client, ctx, |mods| {
            mods.len() > before_total
                || count_fitted_type(mods, module_type) > before
                || mods.iter().any(|m| m["module_id"] == item_id)
        })
        .await;
    }
    Ok(json!({"type": module_type, "spot": spot, "result": result}))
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
                tokio::time::sleep(delay).await;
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

async fn in_the_hold(client: &mut impl GhostClient, module_type: &str) -> Result<Value> {
    let item_id = find_cargo_item(client, module_type).await?;
    item_id.with_context(|| format!("no \"{module_type}\" found in cargo"))
}

/// Fits an item of the hold into the first place for it inside the ship. `None` when there is none.
pub(crate) async fn fit_inside(client: &mut impl GhostClient, item_id: &Value) -> Result<Option<Value>> {
    check_power(client, item_id).await?;
    let spots = client.call("list_fit_spots", json!({"item_id": item_id})).await?;
    let Some(spot) = spots["spots"].get(0) else {
        return Ok(None);
    };
    let order = json!({
        "item_id": item_id,
        "section_id": spot["section_id"],
        "level": spot["level"],
        "rotation": spot["rotation"],
        "x": spot["x"],
        "y": spot["y"],
    });
    client.call("install_module", order).await.map(Some)
}

/// Fits an item of the hold onto the outside of the ship, at `want_spot` when one is given (must
/// match one of the spots returned by `list_exterior_spots`), or else as near to a module that is
/// online as it goes, and on a side that faces `facing` when one is given. Returns the place and
/// the game's reply, or `None` when there is no such place.
pub(crate) async fn fit_outside(
    client: &mut impl GhostClient,
    item_id: &Value,
    facing: Option<&str>,
    want_spot: Option<&ExteriorSpot>,
) -> Result<Option<(Value, Value)>> {
    check_power(client, item_id).await?;
    let place = |at: &Value| {
        Some((at["section_id"].as_u64()?, at["level"].as_i64()?, at["x"].as_i64()?, at["y"].as_i64()?))
    };
    let fitted = if want_spot.is_none() { modules(client).await.unwrap_or_default() } else { Vec::new() };
    let online = fitted.iter().filter(|m| m["online"] == true);
    let online: Vec<_> = online.filter_map(|m| place(&m["placement"])).collect();

    let spot_rotation = |spot: &Value| spot["quarter_turns"].as_i64().or_else(|| spot["rotation"].as_i64());
    let matches_want = |spot: &Value, want: &ExteriorSpot| {
        place(spot) == Some((want.section_id, want.level, want.x, want.y))
            && want.rotation.is_none_or(|rot| spot_rotation(spot) == Some(rot))
    };

    let mut spots: Vec<Value> = Vec::new();
    let mut matched: Option<Value> = None;
    let mut offset: usize = 0;
    while offset < 6_000 {
        let order = json!({"item_id": item_id, "offset": offset});
        let page = client.call("list_exterior_spots", order).await?;
        let listed = page["spots"].as_array().cloned().unwrap_or_default();
        let count = listed.len();
        let truncated = page["truncated"].as_bool();
        let filtered = listed.into_iter().filter(|s| facing.is_none_or(|f| s["facing"] == f));
        if let Some(want) = want_spot {
            if let Some(found) = filtered.into_iter().find(|spot| matches_want(spot, want)) {
                matched = Some(found);
                break;
            }
        } else {
            spots.extend(filtered);
        }
        if count == 0 || truncated == Some(false) || (truncated.is_none() && count < 60) {
            break;
        }
        offset = offset.saturating_add(count);
    }
    let chosen = match want_spot {
        Some(_) => matched,
        None => {
            let way_to_power = |spot: &Value| {
                let (section, level, x, y) = place(spot)?;
                let near = online.iter().filter(|at| at.0 == section);
                near.map(|at| (at.1 - level).abs() * 100 + (at.2 - x).abs() + (at.3 - y).abs()).min()
            };
            spots.into_iter().min_by_key(|spot| way_to_power(spot).unwrap_or(i64::MAX))
        }
    };
    let Some(spot) = chosen else {
        return Ok(None);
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
    let reply = client.call("install_exterior_module", order).await?;
    Ok(Some((spot, reply)))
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
            "allow": { "scopes": ["observe", "ship"] },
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
        let fitted = execute_install_exterior(&mut client, "Railgun", None, Some(&want), &mut ctx).await.unwrap();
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
        execute_install_exterior(&mut client, "Railgun", None, Some(&rot_want), &mut ctx).await.unwrap();
        let install_call = client.history().iter().rfind(|c| c.command == "install_exterior_module").unwrap();
        assert_eq!(install_call.arguments["quarter_turns"], 3);

        // Unlisted spot is refused without calling install_exterior_module.
        let calls_before = client.history().iter().filter(|c| c.command == "install_exterior_module").count();
        let unlisted = ExteriorSpot { section_id: 2, level: 1, x: 9, y: 9, rotation: Some(0) };
        let err = execute_install_exterior(&mut client, "Railgun", None, Some(&unlisted), &mut ctx).await.unwrap_err();
        assert!(err.to_string().contains("not among the game's listed fit spots"), "{err}");
        let calls_after = client.history().iter().filter(|c| c.command == "install_exterior_module").count();
        assert_eq!(calls_after, calls_before);

        // Empty uninstall type is refused by both lint and execution.
        let empty_doc = parse_mission_doc_str(
            r#"{"format": 1, "name": "bad", "allow": {"scopes": ["observe", "ship"]}, "steps": [{"do": "uninstall", "type": ""}]}"#,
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
}
