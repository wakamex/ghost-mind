//! Flights that the game guides, watched until they end or something comes up.

use crate::exec::ExecContext;
use crate::exec::dock::{docked, undock};
use crate::exec::gate::{check_signals, verify_snapshot};
use crate::exec::leap::coast_tau_s;
use crate::exec::nav::{NoWay, ensure_arrived, order_flight, travel_near, travel_near_for_drill};
use crate::exec::pace::{Patience, SOON, arrival_due, up_to};
use crate::exec::shell::look_after;
use crate::resolve::{add, norm, object_ball_id, parse_vec3, scale, sub};
use crate::runner::RunOptions;
use crate::safety::{SafetySnapshot, read_safety_snapshot};
use anyhow::{Context, Result};
use gmind_client::GhostClient;
use serde_json::json;
use std::time::Duration;

/// Fraction of max speed commanded briefly to end a post-gate-jump cloak.
const CLOAK_BREAK_THROTTLE: f64 = 0.1;
/// Maximum time to wait for a small throttle pulse to register motion and break gate cloak.
const CLOAK_BREAK_WAIT: Duration = Duration::from_secs(2);
/// Fallback guided nudge distance (m) if `set_throttle` alone leaves the ship in `stop` mode.
const CLOAK_BREAK_FALLBACK_M: f64 = 200.0;

/// Whether a game message or error string says our own ship's cloak is blocking an action
/// (excluding target-cloaked lock refusals such as `DeniedTargetingTargetCloaked`).
pub(crate) fn is_self_cloak_error(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    if low.contains("targetcloaked")
        || low.contains("target_cloaked")
        || low.contains("target is cloaked")
    {
        return false;
    }
    low.contains("cloaking")
        || low.contains("whilecloaked")
        || low.contains("while_cloaked")
        || low.contains("while cloaked")
        || low.contains("deniedtargetingcloaked")
}

/// Returns the most recent notify `game_message` within `within` that reports our own cloak
/// interfering with ship systems, if any.
pub(crate) fn recent_cloak_message(client: &impl GhostClient, within: Duration) -> Option<String> {
    let messages = client.recent_events("game_message", within)?;
    messages.iter().rev().find_map(|msg| {
        let payload = &msg["payload"];
        let text = payload["text"].as_str()?;
        (payload["kind"] == "notify" && is_self_cloak_error(text)).then(|| text.to_owned())
    })
}

/// Checks both an optional error text and recent `game_message` notify events for a refusal
/// caused by our own ship being cloaked.
pub(crate) fn is_cloak_refusal(
    client: &impl GhostClient,
    err_text: Option<&str>,
    within: Duration,
) -> Option<String> {
    if let Some(text) = err_text.filter(|t| is_self_cloak_error(t)) {
        return Some(text.to_owned());
    }
    recent_cloak_message(client, within)
}

/// If the ship is known to be under a post-gate-jump cloak, ends the cloak with a short low-throttle
/// pulse before a scan, loot, take, or module action. No-op (zero extra RPCs) when not cloaked.
pub(crate) async fn ensure_uncloaked(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
    why: &str,
) -> Result<bool> {
    if !ctx.options.signals.as_ref().is_some_and(|s| s.is_cloaked()) {
        return Ok(false);
    }
    break_cloak(client, ctx, why).await
}

/// Ends an active gate cloak by briefly applying non-zero throttle (`set_throttle(0.1)`) and
/// stopping again. Returns `Ok(true)` if the ship moved (or was already moving/uncloaked), and
/// `Ok(false)` if movement was unavailable (docked, berthed, held still, or `set_throttle` /
/// `fly_to` failed to move the ship).
pub(crate) async fn break_cloak(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
    why: &str,
) -> Result<bool> {
    let clear = |ctx: &ExecContext<'_>| {
        if let Some(signals) = &ctx.options.signals {
            signals.clear_cloak();
            signals.feed.forget("game_message", |ev| {
                ev["payload"]["kind"] == "notify"
                    && ev["payload"]["text"].as_str().is_some_and(is_self_cloak_error)
            });
        }
    };
    if let Ok(state) = client.call("get_ship_state", json!({})).await {
        if state["in_space"] == false || state["berthed"] == true {
            clear(ctx);
            return Ok(false);
        }
        if state["max_speed"].as_f64() == Some(0.0) {
            ctx.options.log_decision(
                "cloak_break_failed",
                json!({"reason": why, "error": "ship cannot move (max_speed is 0)"}),
            );
            return Ok(false);
        }
        let speed = state["speed"].as_f64().unwrap_or(0.0);
        let frac = state["speed_fraction"].as_f64().unwrap_or(0.0);
        if speed >= 0.5 || frac.abs() >= 0.01 {
            clear(ctx);
            return Ok(true);
        }
    }

    wait_for_flight_unsuppressed(client, ctx.options).await;
    if let Err(err) = client
        .call("set_throttle", json!({"fraction": CLOAK_BREAK_THROTTLE}))
        .await
    {
        if let Some(signals) = &ctx.options.signals {
            signals.note_cloaked();
        }
        ctx.options.log_decision(
            "cloak_break_failed",
            json!({"reason": why, "error": format!("{err:#}")}),
        );
        return Ok(false);
    }

    let poll = up_to(Duration::from_millis(250), ctx.options.poll_interval);
    let min_wait = up_to(Duration::from_millis(500), ctx.options.poll_interval);
    let max_wait = up_to(CLOAK_BREAK_WAIT, ctx.options.poll_interval);
    let started = tokio::time::Instant::now();
    let mut moved = false;
    loop {
        if !poll.is_zero()
            && let Err(err) = ctx.watch(client, &[], poll, "ending gate cloak").await
        {
            let _ = client.call("set_throttle", json!({"fraction": 0.0})).await;
            let _ = client.call("stop", json!({})).await;
            return Err(err);
        }
        if let Ok(state) = client.call("get_ship_state", json!({})).await {
            let speed = state["speed"].as_f64().unwrap_or(0.0);
            let mode = state["mode_name"].as_str().unwrap_or("");
            if speed >= 0.25 || (!mode.is_empty() && mode != "stop") {
                moved = true;
            }
        }
        let elapsed = started.elapsed();
        if (moved && elapsed >= min_wait) || elapsed >= max_wait {
            break;
        }
    }

    let mut method = "set_throttle";
    let mut fly_to_succeeded = false;
    if !moved
        && let Ok(state) = client.call("get_ship_state", json!({})).await
        && let Some(pos) = parse_vec3(&state["position"])
    {
        let fwd = client
            .call("get_flight_input", json!({}))
            .await
            .ok()
            .and_then(|fi| parse_vec3(&fi["forward"]))
            .filter(|&v| norm(v) > 0.5)
            .unwrap_or([1.0, 0.0, 0.0]);
        let target = add(pos, scale(fwd, CLOAK_BREAK_FALLBACK_M));
        let flight = json!({
            "ball_id": 0,
            "x": target[0],
            "y": target[1],
            "z": target[2],
            "distance": 50.0,
            "go_around": false,
        });
        if client.call("fly_to", flight).await.is_ok() {
            method = "fly_to";
            fly_to_succeeded = true;
            let nudge = up_to(Duration::from_secs(1), ctx.options.poll_interval);
            if !nudge.is_zero()
                && let Err(err) = ctx.watch(client, &[], nudge, "ending gate cloak").await
            {
                let _ = client.call("set_throttle", json!({"fraction": 0.0})).await;
                let _ = client.call("stop", json!({})).await;
                return Err(err);
            }
        }
    }

    let _ = client.call("set_throttle", json!({"fraction": 0.0})).await;
    let _ = client.call("stop", json!({})).await;
    if !(moved || fly_to_succeeded) {
        ctx.options.log_decision(
            "cloak_break_failed",
            json!({"reason": why, "error": "ship did not move after throttle pulse"}),
        );
        return Ok(false);
    }
    let settle = up_to(Duration::from_millis(500), ctx.options.poll_interval);
    if !settle.is_zero() {
        ctx.watch(client, &[], settle, "settling after ending gate cloak").await?;
    }
    clear(ctx);
    ctx.options.log_decision("cloak_broken", json!({"reason": why, "method": method}));
    Ok(true)
}

pub(crate) async fn fly_point_guarded(
    client: &mut impl GhostClient,
    point: [f64; 3],
    gap_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    wait_for_flight_unsuppressed(client, options).await;
    let flight = json!({
        "ball_id": 0,
        "x": point[0],
        "y": point[1],
        "z": point[2],
        "distance": gap_m,
        "go_around": true,
    });
    order_flight(client, flight).await.context("fly_to point failed")?;
    let to = Destination::Point(point);
    monitor_guided_flight(client, to, gap_m, baseline_hull_damage, options).await
}

/// Waits until the game gives the ship back (`suppressed`), which it does 6 s after a landing. Until
/// then it takes `fly_to` but ends the flight at once, and it refuses scans. Undocks a docked ship.
pub(crate) async fn wait_for_flight_unsuppressed(
    client: &mut impl GhostClient,
    options: &RunOptions,
) {
    let mut patience = Patience::new(15, options.poll_interval);
    let look = SOON.min(options.poll_interval);
    let mut first = true;
    while let Ok(flight) = client.call("get_flight_input", json!({})).await
        && flight["suppressed"].as_bool() == Some(true)
    {
        if std::mem::take(&mut first) && docked(client).await {
            let _ = undock(client, options).await;
        } else if !patience.wait(client, &[], look).await {
            break;
        }
    }
}

/// Flies to `gap_m` from an object, most of a long way by Leap, and returns once the ship is there.
pub(crate) async fn fly_object_guarded(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    let mut ctx = ExecContext::new(baseline_hull_damage, options);
    Box::pin(travel_near(client, ball_id, gap_m, &mut ctx)).await?;
    steer_to_object(client, ball_id, gap_m, baseline_hull_damage, options).await
}

/// How far inside the reach of a drill a travel before it ends on the engines, so that a feral that moves off at 40 m/s, as
/// a Frail Mycena did, stays in reach for 12 s while the drill takes its first looks.
const INSIDE_REACH_M: f64 = 500.0;

/// Flies to `gap_m` from an object as [`fly_object_guarded`] does, before a `kite_drill` whose targets may be `reach_m`
/// away and whose preferred hold distance is `standoff_m`. Where the object is a ship that the game lists, the Leap
/// ends at `standoff_m` (or well inside `reach_m` when `gap` was omitted rather than landing on top of the ship), and
/// the flight ends once no Leap drives our ship and the target is within `reach_m`.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn fly_into_drill_reach(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    explicit_gap: bool,
    reach_m: f64,
    standoff_m: Option<f64>,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    let mut ctx = ExecContext::new(baseline_hull_damage, options);
    let in_m = (reach_m - INSIDE_REACH_M).max(gap_m);
    let listed_before = listed_distance_m(client, ball_id).await;
    if let Some(distance_m) = listed_before.filter(|distance_m| *distance_m <= in_m) {
        let record = json!({"target_ball_id": ball_id, "distance_m": distance_m.round(), "reach_m": reach_m});
        options.log_decision("travel_in_drill_reach", record);
        return read_safety_snapshot(client, &options.limits).await;
    }
    if listed_before.is_some() {
        let leap_gap_m = match standoff_m {
            Some(hold_m) => hold_m.clamp(gap_m, in_m),
            None if !explicit_gap => (reach_m - 4_000.0).max(reach_m * 0.75).clamp(gap_m, in_m),
            None => gap_m,
        };
        Box::pin(travel_near_for_drill(client, ball_id, leap_gap_m, in_m, &mut ctx)).await?;
    } else {
        Box::pin(travel_near(client, ball_id, gap_m, &mut ctx)).await?;
    }
    let listed_m = listed_distance_m(client, ball_id).await;
    if listed_before.is_some() && listed_m.is_none() {
        let _ = client.call("stop", json!({})).await;
        anyhow::bail!("target ship {ball_id} is no longer in list_ships");
    }
    if let Some(distance_m) = listed_m.filter(|distance_m| *distance_m <= in_m) {
        let record = json!({"target_ball_id": ball_id, "distance_m": distance_m.round(), "reach_m": reach_m});
        options.log_decision("travel_in_drill_reach", record);
        return read_safety_snapshot(client, &options.limits).await;
    }
    let to_m = if listed_m.is_some() { in_m } else { gap_m };
    let arrival = steer_to_object(client, ball_id, to_m, baseline_hull_damage, options).await?;
    ensure_arrived(client).await?;
    Ok(arrival)
}

/// How far away the game lists the ship `ball_id`, where it lists such a ship.
async fn listed_distance_m(client: &mut impl GhostClient, ball_id: &str) -> Option<f64> {
    let ships = client.call("list_ships", json!({})).await.ok()?;
    let ship = ships["ships"].as_array()?.iter().find(|ship| object_ball_id(ship).as_deref() == Some(ball_id))?;
    ship["distance"].as_f64()
}

/// Lets the game steer the ship to `gap_m` from an object, and returns once its flight is over.
pub(crate) async fn steer_to_object(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    wait_for_flight_unsuppressed(client, options).await;
    for attempt in 0..3 {
        let flight = json!({"ball_id": ball_id, "distance": gap_m, "go_around": true});
        order_flight(client, flight).await.context("fly_to target failed")?;
        let to = Destination::Object(ball_id);
        let snap = monitor_guided_flight(client, to, gap_m, baseline_hull_damage, options).await?;
        let suppressed_abort = client
            .call("get_flight_input", json!({}))
            .await
            .ok()
            .is_some_and(|f| {
                f["suppressed"].as_bool() == Some(true)
                    || f["guided"]["last_end"]
                        .as_str()
                        .is_some_and(|s| s.contains("the game took the ship"))
            });
        if !suppressed_abort || attempt == 2 {
            return Ok(snap);
        }
        wait_for_flight_unsuppressed(client, options).await;
    }
    unreachable!("the third attempt returns")
}

#[derive(Clone, Copy)]
pub(crate) enum Destination<'a> {
    Point([f64; 3]),
    Object(&'a str),
}

/// A guided flight this close to its end is over. The last metres take the game several seconds more.
const ARRIVED_M: f64 = 5.0;

pub(crate) async fn monitor_guided_flight(
    client: &mut impl GhostClient,
    to: Destination<'_>,
    gap_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    let poll = options.poll_interval;
    let mut patience = Patience::new(options.max_flight_polls, poll);
    let tau_s = coast_tau_s(client).await;
    let mut wait = SOON.min(poll);
    loop {
        check_signals(client, options, &options.limits, "guided flight", true).await?;
        if !patience.wait(client, &["came_to_rest", "collision"], wait).await {
            let _ = client.call("stop", json!({})).await;
            return Err(NoWay("guided flight did not finish before safety poll timeout".into()).into());
        }
        let snap = read_safety_snapshot(client, &options.limits).await?;
        verify_snapshot(client, &snap, baseline_hull_damage, &options.limits, options, "aborted flight for safety").await?;
        look_after(client, &snap, options).await;
        let flight = client.call("get_flight_input", json!({})).await?;
        if flight["guided"]["flight"].is_null() {
            return Ok(snap);
        }
        let distance_m = match to {
            Destination::Point(point) => snap.position.map(|pos| norm(sub(point, pos))),
            Destination::Object(ball_id) => client
                .call("get_direction", json!({"ball_id": ball_id}))
                .await
                .ok()
                .and_then(|direction| direction["distance"].as_f64()),
        };
        wait = match distance_m {
            Some(distance_m) if distance_m <= gap_m + ARRIVED_M => return Ok(snap),
            Some(distance_m) => {
                arrival_due(distance_m - gap_m, ARRIVED_M, snap.speed, tau_s, poll)
            }
            None => poll,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::{run_mission, run_steps};
    use crate::runner::tests::seed_safe_space;
    use crate::step::parse_mission_str;
    use gmind_client::MockClient;
    use std::time::Duration;

    #[tokio::test]
    async fn refuses_flight_when_player_is_within_25km() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "other-1", "npc": false, "pilot_name": "NearbyPilot", "distance": 12_000.0}]}),
        );

        let steps = parse_mission_str(r#"[{"do": "shade"}]"#).unwrap();
        let err = run_mission(&mut client, &steps, &RunOptions::default())
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("NearbyPilot"));
        assert!(!client.history().iter().any(|c| c.command == "fly_to"));
    }

    #[tokio::test]
    async fn aborts_and_stops_when_ship_is_targeted_mid_flight() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        // The looks before the flight are clear; the first one in flight reports an attacker.
        client.push_reply("list_ships", json!({"ships": []}));
        client.push_reply("list_ships", json!({"ships": []}));
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "att-1", "npc": true, "type_name": "Raider", "distance": 18_000.0, "targeting_me": true}]}),
        );

        let steps = parse_mission_str(r#"[{"do": "travel", "point": [5000.0, 0.0, 0.0]}]"#).unwrap();
        let err = run_steps(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap_err();
        assert!(format!("{err:#}").contains("aborted flight for safety"));
        assert!(client.history().iter().any(|c| c.command == "stop"));
    }

    #[tokio::test(start_paused = true)]
    async fn gate_cloak_tracking_and_uncloak_pulse_work_cleanly() {
        use crate::daemon::EventSignals;
        use std::sync::Arc;

        // 1. Self-cloak error classifier distinguishes self cloak from target cloak and normal messages.
        assert!(is_self_cloak_error(
            "Interference from the cloaking you are doing is preventing your systems from functioning at this time."
        ));
        assert!(is_self_cloak_error("CantDockWhileCloaked"));
        assert!(is_self_cloak_error("CantJumpWhileCloaked"));
        assert!(is_self_cloak_error("DeniedTargetingCloaked"));
        assert!(!is_self_cloak_error("DeniedTargetingTargetCloaked"));
        assert!(!is_self_cloak_error("Ship stopping"));

        // 2. EventSignals marks gate jumps (not cross-system casts) as cloaked for 65 s, and clears on cast/dock.
        let signals = EventSignals::new();
        assert!(!signals.is_cloaked());
        signals.ingest(
            &json!({"event": "jumped", "payload": {"from_solar_system_id": 1, "to_solar_system_id": 2}}),
            None,
        );
        assert!(signals.is_cloaked());
        signals.ingest(&json!({"event": "dock_changed", "payload": {"docked": true}}), None);
        assert!(!signals.is_cloaked());

        // Cross-system cast emits cast_arrived then jumped to same system -> not gate-cloaked.
        signals.ingest(
            &json!({"event": "cast_arrived", "payload": {"outcome": "arrived", "solar_system_id": 3}}),
            None,
        );
        signals.ingest(
            &json!({"event": "jumped", "payload": {"from_solar_system_id": 2, "to_solar_system_id": 3}}),
            None,
        );
        assert!(!signals.is_cloaked());

        // Notify game_message about cloaking interference marks cloaked and expires after 65 s.
        signals.ingest(
            &json!({"event": "game_message", "payload": {"kind": "notify", "text": "Interference from the cloaking you are doing is preventing your systems from functioning at this time."}}),
            None,
        );
        assert!(signals.is_cloaked());
        tokio::time::sleep(Duration::from_secs(66)).await;
        assert!(!signals.is_cloaked());

        // 3. ensure_uncloaked is zero-RPC when not cloaked, and pulses set_throttle(0.1) -> 0.0 -> stop when cloaked.
        let mut client = MockClient::new();
        client.push_reply("get_ship_state", json!({"in_space": true, "speed": 0.0, "mode_name": "stop"}));
        client.set_default("get_ship_state", json!({"in_space": true, "speed": 4.0, "mode_name": "manual"}));
        client.set_default("get_flight_input", json!({"suppressed": false}));
        client.set_default("set_throttle", json!({"issued": true}));
        client.set_default("stop", json!({"issued": true}));
        let opts = RunOptions {
            signals: Some(Arc::clone(&signals)),
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);
        assert!(!ensure_uncloaked(&mut client, &mut ctx, "test").await.unwrap());
        assert!(client.history().is_empty(), "must issue zero RPCs when not cloaked");

        signals.note_cloaked();
        assert!(ensure_uncloaked(&mut client, &mut ctx, "test").await.unwrap());
        assert!(!signals.is_cloaked(), "cloak flag must clear after uncloak pulse");
        let throttles: Vec<f64> = client
            .history()
            .iter()
            .filter(|c| c.command == "set_throttle")
            .filter_map(|c| c.arguments["fraction"].as_f64())
            .collect();
        assert_eq!(throttles, vec![CLOAK_BREAK_THROTTLE, 0.0]);
        assert!(client.history().iter().any(|c| c.command == "stop"));

        // 4. break_cloak returns Ok(false) and keeps cloak flag set when neither set_throttle nor fly_to moves the ship.
        let mut stuck = MockClient::new();
        stuck.set_default("get_ship_state", json!({"in_space": true, "speed": 0.0, "mode_name": "stop"}));
        stuck.set_default("get_flight_input", json!({"suppressed": false}));
        stuck.set_default("set_throttle", json!({"issued": true}));
        stuck.set_default("stop", json!({"issued": true}));
        signals.note_cloaked();
        assert!(!break_cloak(&mut stuck, &mut ctx, "immobile").await.unwrap());
        assert!(signals.is_cloaked(), "cloak flag must stay set when the ship never moved");
        assert!(stuck.history().iter().any(|c| c.command == "stop"));
    }
}
