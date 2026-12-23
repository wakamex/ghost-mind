//! Flights that the game guides, watched until they end or something comes up.

use crate::exec::ExecContext;
use crate::exec::dock::{docked, undock};
use crate::exec::escape::{check_stop_or_combat_signal, handle_inflight_abort};
use crate::exec::leap::coast_tau_s;
use crate::exec::nav::{NoWay, order_flight, travel_near};
use crate::exec::pace::{Patience, SOON, arrival_due};
use crate::resolve::{norm, sub};
use crate::runner::{LeaseKeeper, RunOptions};
use crate::safety::{SafetySnapshot, SafetyVerdict, evaluate_inflight, read_safety_snapshot};
use anyhow::{Context, Result, bail};
use gmind_client::GhostClient;
use serde_json::json;

pub(crate) async fn fly_point_guarded(
    client: &mut impl GhostClient,
    point: [f64; 3],
    gap_m: f64,
    stop_when_shaded: bool,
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
    monitor_guided_flight(client, to, gap_m, stop_when_shaded, baseline_hull_damage, options).await
}

/// Waits until the game gives the ship back (`suppressed`), which it does 6 s after a landing. Until
/// then it takes `fly_to` but ends the flight at once, and it refuses scans. Undocks a docked ship.
pub(crate) async fn wait_for_flight_unsuppressed(
    client: &mut impl GhostClient,
    options: &RunOptions,
) {
    let mut lease = LeaseKeeper::for_options(options);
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
        lease.tick(client).await;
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
        let snap =
            monitor_guided_flight(client, to, gap_m, false, baseline_hull_damage, options).await?;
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
    stop_when_shaded: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    let mut lease = LeaseKeeper::for_options(options);
    let poll = options.poll_interval;
    let mut patience = Patience::new(options.max_flight_polls, poll);
    let tau_s = coast_tau_s(client).await;
    let mut wait = SOON.min(poll);
    loop {
        if let Some((is_stop, reason)) = check_stop_or_combat_signal(options) {
            let _ = client.call("stop", json!({})).await;
            if is_stop {
                bail!("guided flight stopped cleanly: {reason}");
            }
            let snap = read_safety_snapshot(client, &options.limits).await?;
            return Err(handle_inflight_abort(
                client,
                &snap,
                "aborted flight for combat signal",
                &[reason],
                options,
            )
            .await);
        }
        if !patience.wait(client, &["came_to_rest", "collision"], wait).await {
            let _ = client.call("stop", json!({})).await;
            return Err(NoWay("guided flight did not finish before safety poll timeout".into()).into());
        }
        lease.tick(client).await;
        let snap = read_safety_snapshot(client, &options.limits).await?;
        if let SafetyVerdict::Refuse(reasons) =
            evaluate_inflight(&snap, baseline_hull_damage, &options.limits)
        {
            return Err(
                handle_inflight_abort(client, &snap, "aborted flight for safety", &reasons, options)
                    .await,
            );
        }
        if stop_when_shaded && snap.is_shaded(options.limits.sunlit_k) {
            let _ = client.call("stop", json!({})).await;
            return Ok(snap);
        }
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
    use crate::runner::run_mission;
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
        // Preflight is clear; first inflight poll reports an attacker.
        client.push_reply("list_ships", json!({"ships": []}));
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "att-1", "npc": true, "type_name": "Raider", "distance": 18_000.0, "targeting_me": true}]}),
        );

        let steps = parse_mission_str(r#"[{"do": "shade"}]"#).unwrap();
        let err = run_mission(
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
}
