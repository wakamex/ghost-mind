//! Short Leaps flown to measure them: how soon after the orders the push starts and ends, what speed a burst gives, and
//! what the nose does meanwhile.

use crate::exec::ExecContext;
use crate::exec::escape::check_stop_or_combat_signal;
use crate::exec::route::come_to_rest;
use crate::friends::Friends;
use crate::resolve::{parse_vec3, resolve_ability};
use crate::safety::{NearbyShipSummary, list_ships};
use anyhow::{Context, Result, bail};
use ghost_world::shapes::{Vec3, cross, dot, norm, normalize, scale, sub};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::time::{Instant, sleep_until};

/// The game answers some 20 reads a second on one connection.
const READ_EVERY: Duration = Duration::from_millis(50);
/// The Leap engages once the nose has turned this far, 20 degrees, so that it still turns during the burst, or this long
/// after the yaw key went down where it turns no farther.
const TURNED_RAD: f64 = 0.35;
const TURNS_FOR: Duration = Duration::from_secs(3);
/// Which way the yaw key turns the nose in the game's axes shows once it has turned this far, 2 degrees.
const SEEN_RAD: f64 = 0.035;
/// The reads go on this long after the game answered the release, past the end of the push.
const READ_AFTER: Duration = Duration::from_secs(3);
/// The step ends after so many Leaps in a row that the game refuses.
const REFUSALS: usize = 3;

pub(crate) struct BurstParams {
    pub bursts_s: Vec<f64>,
    pub repeats: u32,
    pub throttles: Vec<f64>,
    pub clear_m: f64,
}

/// Flies `repeats` bursts of each length of `bursts_s` at each of `throttles`, in that order, each from rest, and logs
/// each as a `leap_burst` decision. It flies none while a ship other than a friend's stands within `clear_m`.
pub(crate) async fn execute_leap_bursts(
    client: &mut impl GhostClient,
    params: &BurstParams,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let leap = resolve_ability(client, "Leap").await.context("leap_bursts needs a Leap")?;
    let module_id = leap.module_id.context("the Leap has no module id")?;
    let home = parse_vec3(&client.call("get_ship_state", json!({})).await?["position"]).context("the ship's place is not known")?;
    let (mut flown, mut refused) = (0, 0);
    for &throttle in &params.throttles {
        for &burst_s in &params.bursts_s {
            for _ in 0..params.repeats {
                if let Some((true, reason)) = check_stop_or_combat_signal(ctx.options, &ctx.limits) {
                    let _ = client.call("stop", json!({})).await;
                    bail!("leap_bursts stopped cleanly: {reason}");
                }
                if let Some(why) = company(client, ctx, params.clear_m).await? {
                    return Ok(json!({"bursts": flown, "ended": why}));
                }
                come_to_rest(client, ctx).await?;
                let burst = fly(client, &module_id, burst_s, throttle, home).await?;
                let engaged = burst["orders"].as_array().into_iter().flatten().any(|order| {
                    order["command"] == "activate_module" && order["error"].is_null()
                });
                ctx.options.log_decision("leap_burst", burst);
                (flown, refused) = if engaged { (flown + 1, 0) } else { (flown, refused + 1) };
                if refused >= REFUSALS {
                    let _ = client.call("stop", json!({})).await;
                    return Ok(json!({"bursts": flown, "ended": format!("the game refused {REFUSALS} Leaps in a row")}));
                }
            }
        }
    }
    let _ = client.call("stop", json!({})).await;
    Ok(json!({"bursts": flown, "ended": "all bursts flown"}))
}

/// What ship other than a friend's stands within `clear_m`, if any.
async fn company(client: &mut impl GhostClient, ctx: &ExecContext<'_>, clear_m: f64) -> Result<Option<String>> {
    let ships = list_ships(client).await?;
    let friends = Friends::of(client, &ctx.options.limits);
    let mut ships = ships["ships"].as_array().into_iter().flatten();
    let near = ships.find(|ship| {
        ship["distance"].as_f64().is_some_and(|m| m <= clear_m) && !friends.is_friend(&NearbyShipSummary::read(ship))
    });
    let label = |ship: &Value| ship["type_name"].as_str().filter(|kind| !kind.is_empty()).unwrap_or("a ship").to_owned();
    Ok(near.map(|ship| format!("{} within {:.0} km", label(ship), clear_m / 1000.0)))
}

/// Where the burst stands.
enum Phase {
    Turning(Instant),
    /// The Leap is held from when the game answered the order.
    Holding(Instant),
    /// The game answered the release then.
    Coasting(Instant),
}

/// Sets the throttle to `throttle`, holds the yaw key to turn the nose toward the side of `home`, engages the Leap while
/// the nose turns, lets go `burst_s` after the game answered that, and reads the ship's flight input as often as the game
/// allows until `READ_AFTER` past the release. The key stays down until then, so the readings show whether the nose
/// turns on during the burst. A guided flight would not do: setting the throttle ends it, and so does the Leap. Times
/// are in milliseconds from the start of the burst: each order's, and of each reading when it was asked for and
/// answered, with the velocity, the nose and the throttle that it told.
async fn fly<C: GhostClient>(client: &mut C, module_id: &Value, burst_s: f64, throttle: f64, home: Vec3) -> Result<Value> {
    let start = Instant::now();
    let ms = |at: Instant| ((at - start).as_secs_f64() * 1e4).round() / 10.0;
    let state = client.call("get_ship_state", json!({})).await?;
    let input = client.call("get_flight_input", json!({})).await?;
    let (Some(here), Some(nose), Some(up)) =
        (parse_vec3(&state["position"]), parse_vec3(&input["forward"]), parse_vec3(&input["up"]))
    else {
        bail!("where the ship is and how it is turned are not known");
    };
    // The yaw key turns the nose about the ship's up, to one side of it or the other: to home's.
    let side = normalize(cross(up, nose)).context("the nose points nowhere")?;
    let way = if dot(side, sub(home, here)) >= 0.0 { side } else { scale(side, -1.0) };
    let assisted = input["assisted_flight"] == true;
    let mut orders = Vec::new();
    let mut order = async |client: &mut C, command: &str, args: Value| {
        let sent = Instant::now();
        let reply = client.call(command, args).await;
        let answered = Instant::now();
        let error = reply.as_ref().err().map(|err| format!("{err:#}"));
        orders.push(json!({"command": command, "sent_ms": ms(sent), "answered_ms": ms(answered), "error": error}));
        (answered, reply.is_ok())
    };
    let keys = |yaw: f64| json!({"pitch": 0, "yaw": yaw, "roll": 0, "horizontal_strafe": 0, "vertical_strafe": 0, "brake": 0});
    // Under Assisted Flight the yaw key does nothing.
    if assisted {
        order(client, "set_flight_mode", json!({"assisted": false})).await;
    }
    order(client, "set_throttle", json!({"fraction": throttle})).await;
    let mut yaw = 1.0;
    let (turned, _) = order(client, "set_flight_input", keys(yaw)).await;
    let (mut phase, mut readings, mut next) = (Phase::Turning(turned), Vec::new(), Instant::now());
    loop {
        let release = match phase {
            Phase::Holding(engaged) => Some(engaged + Duration::from_secs_f64(burst_s)),
            _ => None,
        };
        sleep_until(release.map_or(next, |release| release.min(next))).await;
        if release.is_some_and(|release| Instant::now() >= release) {
            let (released, _) = order(client, "deactivate_module", json!({"module_id": module_id})).await;
            phase = Phase::Coasting(released);
            continue;
        }
        next += READ_EVERY;
        let asked = Instant::now();
        let input = client.call("get_flight_input", json!({})).await.unwrap_or_default();
        let (velocity, forward) = (parse_vec3(&input["velocity"]), parse_vec3(&input["forward"]));
        readings.push(json!([ms(asked), ms(Instant::now()), velocity, forward, input["throttle"]]));
        match phase {
            Phase::Turning(turned) => {
                let moved = forward.map(|forward| sub(forward, nose));
                if yaw > 0.0 && moved.is_some_and(|moved| norm(moved) > SEEN_RAD && dot(moved, way) < 0.0) {
                    yaw = -1.0;
                    order(client, "set_flight_input", keys(yaw)).await;
                }
                let has_turned = moved.is_some_and(|moved| dot(moved, way) > 0.0)
                    && forward.is_some_and(|forward| dot(forward, nose) < TURNED_RAD.cos());
                if has_turned || asked >= turned + TURNS_FOR {
                    let (engaged, took) = order(client, "activate_module", json!({"module_id": module_id})).await;
                    phase = if took { Phase::Holding(engaged) } else { Phase::Coasting(engaged) };
                }
            }
            Phase::Holding(_) => {}
            Phase::Coasting(released) if asked >= released + READ_AFTER => break,
            Phase::Coasting(_) => {}
        }
    }
    order(client, "set_flight_input", keys(0.0)).await;
    let _ = client.call("stop", json!({})).await;
    if assisted {
        order(client, "set_flight_mode", json!({"assisted": true})).await;
    }
    Ok(json!({
        "burst_s": burst_s,
        "throttle": throttle,
        "nose": nose,
        "turns_to": way,
        "yaw": yaw,
        "orders": orders,
        "readings": readings,
        "reading": ["asked_ms", "answered_ms", "velocity", "forward", "throttle"],
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::LeapGame;
    use crate::runner::{RunOptions, execute_step};
    use crate::telemetry::LogSink;

    /// Takes the step with these fields in `game`. Returns how it ended and the bursts that it logged.
    async fn bursts(game: &mut LeapGame, fields: Value) -> (Result<Value>, Vec<Value>) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("watch.ndjson");
        let sink = LogSink::spawn(&path, "gmind-test").unwrap();
        let mut step = json!({"do": "leap_bursts"});
        step.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
        let step = serde_json::from_value(step).unwrap();
        let options = RunOptions { log: Some(sink.clone()), ..RunOptions::default() };
        let out = execute_step(game, &step, 0.0, &options).await;
        sink.flush();
        let log = std::fs::read_to_string(&path).unwrap();
        let lines = log.lines().map(|line| serde_json::from_str::<Value>(line).unwrap());
        (out, lines.filter(|line| line["name"] == "leap_burst").map(|line| line["payload"].clone()).collect())
    }

    /// When the order `command` of `burst` was sent and answered.
    fn order(burst: &Value, command: &str) -> (f64, f64) {
        let mut orders = burst["orders"].as_array().unwrap().iter();
        let order = orders.find(|order| order["command"] == command).unwrap();
        (order["sent_ms"].as_f64().unwrap(), order["answered_ms"].as_f64().unwrap())
    }

    /// The highest speed that the readings of `burst` show.
    fn top_speed(burst: &Value) -> f64 {
        let readings = burst["readings"].as_array().unwrap().iter();
        readings.filter_map(|reading| parse_vec3(&reading[2])).map(norm).fold(0.0, f64::max)
    }

    #[tokio::test(start_paused = true)]
    async fn the_step_flies_each_burst_at_each_throttle_from_rest_and_logs_the_orders_and_readings() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        let fields = json!({"bursts_s": [0.25, 1.0], "repeats": 1, "throttles": [1.0, 0.0]});
        let (out, logged) = bursts(&mut game, fields).await;
        assert_eq!(out.unwrap()["ended"], "all bursts flown");
        let kinds: Vec<_> = logged.iter().map(|burst| (burst["throttle"].as_f64(), burst["burst_s"].as_f64())).collect();
        let flown = [(1.0, 0.25), (1.0, 1.0), (0.0, 0.25), (0.0, 1.0)].map(|(throttle, burst_s)| (Some(throttle), Some(burst_s)));
        assert_eq!(kinds, flown);
        assert_eq!(game.engaged.len(), 4);
        for burst in &logged {
            let (engaged, released) = (order(burst, "activate_module").1, order(burst, "deactivate_module").0);
            let held_s = (released - engaged) / 1_000.0;
            assert!((held_s - burst["burst_s"].as_f64().unwrap()).abs() < 0.02, "held {held_s} s: {burst}");
            // The readings come as often as the game allows, but for the orders between them, from the turn to well past
            // the release.
            let orders = burst["orders"].as_array().unwrap().iter();
            let slowest_ms = orders.map(|order| order["answered_ms"].as_f64().unwrap() - order["sent_ms"].as_f64().unwrap());
            let slowest_ms = slowest_ms.fold(0.0, f64::max);
            let readings = burst["readings"].as_array().unwrap();
            let times: Vec<f64> = readings.iter().map(|reading| reading[0].as_f64().unwrap()).collect();
            assert!(times.windows(2).all(|pair| pair[1] - pair[0] <= 51.0 + slowest_ms), "{times:?}");
            assert!(times[0] < engaged && *times.last().unwrap() > released + 2_900.0, "{times:?}");
            // The nose has turned toward home's side, and still turns, when the Leap engages.
            let (nose, way) = (parse_vec3(&burst["nose"]).unwrap(), parse_vec3(&burst["turns_to"]).unwrap());
            let noses = readings.iter().filter(|reading| reading[0].as_f64().unwrap() < engaged);
            let noses: Vec<Vec3> = noses.filter_map(|reading| parse_vec3(&reading[3])).collect();
            let [.., before, last] = noses[..] else { panic!("{noses:?}") };
            assert!(dot(sub(last, nose), way) > 0.0 && dot(last, nose) < TURNED_RAD.cos(), "{noses:?}");
            assert!(norm(sub(last, before)) > 0.01, "{noses:?}");
        }
        // The yaw key turns the nose to the left in the test game's axes, so the step finds the other way where home is
        // to the right.
        let yaws: Vec<_> = logged.iter().map(|burst| burst["yaw"].as_f64().unwrap()).collect();
        assert!(yaws.contains(&1.0) && yaws.contains(&-1.0), "{yaws:?}");
        assert_eq!(game.yaw, 0.0, "the step leaves the yaw key up");
        assert!(top_speed(&logged[1]) > top_speed(&logged[0]), "{} {}", top_speed(&logged[1]), top_speed(&logged[0]));
        // Each burst turns the nose to the side that points home, so that the ship stays near where it started.
        assert!(norm(sub(game.position, [500_000.0, 0.0, 0.0])) < 30_000.0, "{:?}", game.position);
    }

    #[tokio::test(start_paused = true)]
    async fn the_step_flies_no_burst_while_a_stranger_is_near() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.players = vec![("Stranger", [500_000.0, 0.0, 20_000.0], [0.0; 3])];
        let (out, logged) = bursts(&mut game, json!({})).await;
        let out = out.unwrap();
        assert!(out["ended"].as_str().unwrap().ends_with("within 30 km"), "{out}");
        assert!(logged.is_empty() && game.engaged.is_empty());
    }
}
