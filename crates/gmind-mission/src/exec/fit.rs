//! Fits modules from the hold onto the ship, and none that the generator cannot feed.
//!
//! A module that draws more than the generator has left trips the main breaker as it comes online, and then
//! everything is down, the Leap included. A hot hull lowers what the generator gives.

use crate::exec::ExecContext;
use crate::exec::pace::{Patience, Trend};
use crate::resolve::{find_cargo_item, resolve_module};
use crate::step::ModuleTarget;
use anyhow::{Context, Result, bail};
use gmind_client::GhostClient;
use serde_json::{Value, json};

/// How many looks in a row may find no more power than before until a wait for it is over.
const LOOKS_WITHOUT_GAIN: usize = 10;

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
    let resolved = resolve_module(client, module).await?;
    if online && !resolved.online {
        wait_for_power(client, &resolved.module_id, ctx).await?;
    }
    let order = json!({"module_id": resolved.module_id, "online": online});
    let result = client.call("set_module_online", order).await?;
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
    let item_id = in_the_hold(client, module_type).await?;
    wait_for_power(client, &item_id, ctx).await?;
    let result = fit_inside(client, &item_id)
        .await?
        .with_context(|| format!("no interior fit spot available for \"{module_type}\""))?;
    Ok(json!({"type": module_type, "result": result}))
}

/// Executes `Step::InstallExterior`.
pub(crate) async fn execute_install_exterior(
    client: &mut impl GhostClient,
    module_type: &str,
    facing: Option<&str>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let item_id = in_the_hold(client, module_type).await?;
    wait_for_power(client, &item_id, ctx).await?;
    let (spot, result) = fit_outside(client, &item_id, facing)
        .await?
        .with_context(|| format!("no exterior fit spot available for \"{module_type}\""))?;
    Ok(json!({"type": module_type, "spot": spot, "result": result}))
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

/// Fits an item of the hold onto the outside of the ship, as near to a module that is online as it goes,
/// and on a side that faces `facing` when one is given. Returns the place and the game's reply, or `None`
/// when there is no such place.
pub(crate) async fn fit_outside(
    client: &mut impl GhostClient,
    item_id: &Value,
    facing: Option<&str>,
) -> Result<Option<(Value, Value)>> {
    check_power(client, item_id).await?;
    let place = |at: &Value| {
        Some((at["section_id"].as_u64()?, at["level"].as_i64()?, at["x"].as_i64()?, at["y"].as_i64()?))
    };
    let fitted = modules(client).await.unwrap_or_default();
    let online = fitted.iter().filter(|m| m["online"] == true);
    let online: Vec<_> = online.filter_map(|m| place(&m["placement"])).collect();

    let mut spots: Vec<Value> = Vec::new();
    for offset in (0..600).step_by(60) {
        let order = json!({"item_id": item_id, "offset": offset});
        let page = client.call("list_exterior_spots", order).await?;
        let listed = page["spots"].as_array().cloned().unwrap_or_default();
        let last = listed.len() < 60;
        spots.extend(listed.into_iter().filter(|s| facing.is_none_or(|f| s["facing"] == f)));
        if last {
            break;
        }
    }
    let way_to_power = |spot: &Value| {
        let (section, level, x, y) = place(spot)?;
        let near = online.iter().filter(|at| at.0 == section);
        near.map(|at| (at.1 - level).abs() * 100 + (at.2 - x).abs() + (at.3 - y).abs()).min()
    };
    let nearest = spots.into_iter().min_by_key(|spot| way_to_power(spot).unwrap_or(i64::MAX));
    let Some(spot) = nearest else {
        return Ok(None);
    };
    let order = json!({
        "item_id": item_id,
        "section_id": spot["section_id"],
        "facing": spot["facing"],
        "level": spot["level"],
        "quarter_turns": spot["quarter_turns"],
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
            (|s| 2.0 + 0.02 * s, [48.5, 49.3], None),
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
                    assert_eq!(fit_outside(&mut game, &item, None).await.is_ok(), fits);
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
}
