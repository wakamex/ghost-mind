//! Jumping through a gate: the way to it, and the jump as soon as the ship is near enough.

use crate::daemon::extract_system_security;
use crate::exec::ExecContext;
use crate::exec::flight::{fly_object_guarded, wait_for_flight_unsuppressed};
use crate::exec::nav::{MULTIHOP_LEAP_MIN_M, travel_to_gate};
use crate::exec::pace::{Patience, SOON};
use crate::resolve::{place_told, resolve_stargate, resolve_target};
use crate::runner::{LeaseKeeper, RunOptions};
use crate::safety::{certify_jump_live, ensure_certified, read_safety_snapshot};
use crate::step::Target;
use anyhow::{Context, Result, bail};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::time::Instant;

/// Maximum Stargate surface distance (m) accepted by `jump`.
const JUMP_RANGE_M: f64 = 2_500.0;

/// Target distance (m) we close to before calling `jump` (50 m margin inside 2,500 m).
const JUMP_APPROACH_TARGET_M: f64 = 2_450.0;

/// Guided `fly_to` gap (m) used during normal Stargate approach.
const JUMP_APPROACH_GAP_M: f64 = 1_500.0;

/// Tighter guided `fly_to` gap (m) used if `jump` still reports out-of-range.
const JUMP_RETRY_APPROACH_GAP_M: f64 = 1_000.0;

/// How long to wait for the system behind a gate to load. The game's reference says to try again in a minute.
const SYSTEM_LOADS: Duration = Duration::from_secs(180);

/// Upper bound (m) on how far `execute_jump` will approach on grid without casting closer first.
const JUMP_MAX_APPROACH_DIST_M: f64 = 500_000.0;

/// Maximum sublight approach cycles when `fly_to` terminates early while still closing.
const MAX_JUMP_APPROACH_ATTEMPTS: usize = 12;

fn is_jump_out_of_range_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("within 2500")
        || lower.contains("get within")
        || lower.contains("too_far")
        || lower.contains("out_of_range")
        || lower.contains("out of range")
}

/// Orders a jump, and orders it again while the server still loads the system on the other side. The game holds
/// such an order for 5 to 8 s before it refuses it, in which nothing is read, so the ship and what is around it are
/// looked at before the next one.
async fn order_jump(client: &mut impl GhostClient, ball_id: &str, ctx: &mut ExecContext<'_>) -> Result<Value> {
    const DOING: &str = "waiting for the system behind the gate to load";
    let gives_up = Instant::now() + SYSTEM_LOADS;
    loop {
        let ordered = Instant::now();
        let reply = client.call("jump", json!({"ball_id": ball_id})).await;
        let is_loading = reply.as_ref().is_err_and(|err| err.to_string().contains("JumpFailed_Loading"));
        if !is_loading || Instant::now() >= gives_up {
            return reply;
        }
        let pause = ctx.options.poll_interval.saturating_sub(ordered.elapsed());
        ctx.watch(client, &[], pause, DOING).await?;
        ctx.look(client, DOING).await?;
    }
}

pub(crate) async fn execute_jump(
    client: &mut impl GhostClient,
    gate_to: Option<&str>,
    target: Option<&Target>,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    let snap = read_safety_snapshot(client, &options.limits).await?;
    ensure_certified(
        "jump",
        certify_jump_live(client, &snap, &options.avoid_zones).await,
    )?;
    let start_system = snap.solar_system_id;

    let (ball_id, label, resolved_dist_m) = if let Some(g) = gate_to {
        let gate = resolve_stargate(client, g).await?;
        let bid = gate
            .ball_id
            .with_context(|| format!("Stargate to \"{g}\" not visible on local overview"))?;
        (
            bid,
            format!("gate_to:{g}"),
            gate.distance_m.is_finite().then_some(gate.distance_m),
        )
    } else if let Some(t) = target {
        let resolved = resolve_target(client, t).await?;
        (
            resolved.ball_id,
            t.describe(),
            resolved
                .distance_m
                .is_finite()
                .then_some(resolved.distance_m),
        )
    } else {
        bail!("jump requires gate_to or target");
    };

    let dir_reply = client
        .call("get_direction", json!({"ball_id": ball_id}))
        .await
        .ok();
    let mut dist = dir_reply
        .as_ref()
        .and_then(|d| d["distance"].as_f64())
        .or(resolved_dist_m)
        .unwrap_or(0.0);

    if dist > JUMP_MAX_APPROACH_DIST_M {
        bail!(
            "Stargate {label} is {:.1} km away (> {:.0} km max jump approach; cast closer first)",
            dist / 1_000.0,
            JUMP_MAX_APPROACH_DIST_M / 1_000.0
        );
    }

    // Long Stargate approaches (e.g. landing 12-500 km off-gate after a site cast) go by Leap first, instead of
    // crawling sublight for minutes and timing out `max_flight_polls`.
    if dist >= MULTIHOP_LEAP_MIN_M
        && let Some(ball) = snap.position.zip(dir_reply.as_ref()).and_then(|(here, way)| place_told(way, here))
    {
        wait_for_flight_unsuppressed(client, options).await;
        let mut exec_ctx = ExecContext::new(baseline_hull_damage, options);
        travel_to_gate(client, &ball, JUMP_APPROACH_TARGET_M - 50.0, &mut exec_ctx).await?;
        dist = client
            .call("get_direction", json!({"ball_id": ball_id}))
            .await
            .ok()
            .and_then(|d| d["distance"].as_f64())
            .unwrap_or(0.0);
    }

    // Close within JUMP_APPROACH_TARGET_M (2,450 m) with a progress-checked loop so transient
    // early `fly_to` terminations (such as post-cast suppression or "pilot took control" while
    // the ship is still closing) continue approaching instead of firing an out-of-range `jump`.
    if dist > JUMP_APPROACH_TARGET_M {
        let mut no_progress_streak = 0u32;
        for _ in 0..MAX_JUMP_APPROACH_ATTEMPTS {
            fly_object_guarded(
                client,
                &ball_id,
                JUMP_APPROACH_GAP_M,
                baseline_hull_damage,
                options,
            )
            .await?;
            let Some(new_dist) = client
                .call("get_direction", json!({"ball_id": ball_id}))
                .await
                .ok()
                .and_then(|d| d["distance"].as_f64())
            else {
                dist = 0.0;
                break;
            };
            if new_dist <= JUMP_APPROACH_TARGET_M {
                dist = new_dist;
                break;
            }
            if new_dist < dist - 10.0 {
                no_progress_streak = 0;
            } else {
                no_progress_streak += 1;
            }
            dist = new_dist;
            if no_progress_streak >= 2 {
                break;
            }
        }
        if dist > JUMP_RANGE_M {
            bail!(
                "could not close within {:.0} m jump range of {label} (stopped at {dist:.0} m)",
                JUMP_RANGE_M
            );
        }
    }

    let pre = read_safety_snapshot(client, &options.limits).await?;
    ensure_certified(
        "jump",
        certify_jump_live(client, &pre, &options.avoid_zones).await,
    )?;
    let mut ctx = ExecContext::new(baseline_hull_damage, options);
    let jump_reply = match Box::pin(order_jump(client, &ball_id, &mut ctx)).await {
        Ok(rep) => rep,
        Err(err) if is_jump_out_of_range_error(&err.to_string()) => {
            fly_object_guarded(
                client,
                &ball_id,
                JUMP_RETRY_APPROACH_GAP_M,
                baseline_hull_damage,
                options,
            )
            .await?;
            let retry_pre = read_safety_snapshot(client, &options.limits).await?;
            ensure_certified(
                "jump",
                certify_jump_live(client, &retry_pre, &options.avoid_zones).await,
            )?;
            Box::pin(order_jump(client, &ball_id, &mut ctx)).await?
        }
        Err(err) => return Err(err),
    };
    let gate_type = jump_reply["gate"].as_str().map(str::to_owned);

    let mut lease = LeaseKeeper::for_options(options);
    let poll = options.poll_interval;
    let mut patience = Patience::new(options.max_flight_polls.min(30), poll);
    while patience.wait(client, &["jumped"], poll).await {
        lease.tick(client).await;
        if let Ok(mut state) = client.call("get_ship_state", json!({})).await {
            let new_sys = state["solar_system_id"].as_u64().unwrap_or(start_system);
            if new_sys != 0 && new_sys != start_system {
                // The game names the new system first, while the ship still has its old id and place.
                // Then it gives neither, and then the ship is there, with a new id.
                let mut loading = Patience::new(6, poll);
                while (state["position"].is_null() || state["ball_id"].as_str() == snap.ship_ball_id.as_deref())
                    && loading.wait(client, &[], SOON.min(poll)).await
                {
                    lease.tick(client).await;
                    if let Ok(now) = client.call("get_ship_state", json!({})).await {
                        state = now;
                    }
                }
                let map_info = if options.log.is_some() {
                    client
                        .call("get_map_info", json!({"system": ""}))
                        .await
                        .ok()
                } else {
                    None
                };
                let (dest_name, dest_security, dest_status) = map_info
                    .as_ref()
                    .map(extract_system_security)
                    .unwrap_or((None, None, None));
                if let Some(ref sink) = options.log {
                    sink.write(
                        "decision",
                        "gate_jump",
                        json!({
                            "source": "executor",
                            "gate": label,
                            "gate_type": gate_type,
                            "origin_system_id": start_system,
                            "dest_system_id": new_sys,
                            "dest_system_name": dest_name,
                            "dest_security": dest_security,
                            "dest_status": dest_status,
                        }),
                    );
                }
                return Ok(json!({
                    "gate": label,
                    "gate_type": gate_type,
                    "from_system": start_system,
                    "to_system": new_sys,
                    "dest_security": dest_security,
                    "dest_status": dest_status,
                }));
            }
        }
    }
    Ok(json!({"gate": label, "gate_type": gate_type, "jumped": true}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::LeapGame;
    use crate::resolve::add;
    use crate::runner::run_mission;
    use crate::step::parse_mission_str;
    #[cfg(unix)]
    use crate::{exec::nav::WaypointDetourHook, overlay::AvoidZone, resolve::{norm, sub}};
    use gmind_client::MockClient;

    #[tokio::test(start_paused = true)]
    async fn a_jump_takes_one_flight_after_the_leap_and_ends_with_the_ship_in_the_next_system() {
        let gate = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new([500_000.0, 0.0, 76_200.0], gate, 140.0);
        game.gate = Some((gate, 18_200.0));
        let jump = parse_mission_str(r#"[{"do": "jump", "gate_to": "SYS-B"}]"#).unwrap();
        run_mission(&mut game, &jump, &RunOptions::default()).await.unwrap();
        assert_eq!((game.engaged.len(), game.flown_from.len()), (1, 2), "one Leap, one flight more");
        assert_eq!(game.jump_stage(), 3, "ended {:.1} s after the order", game.time_s - game.jumped_s.unwrap());
    }

    #[cfg(unix)]
    const CLEAR: &str = r#"echo {"kind":"clear"}"#;

    /// Jumps through a gate whose ball has this radius and is so far away, with a detour hook that runs `hook`.
    #[cfg(unix)]
    async fn jump_with(
        hook: &str,
        radius_m: f64,
        away_m: f64,
        set: impl FnOnce(&mut LeapGame, &mut RunOptions),
    ) -> LeapGame {
        let gate = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new(add(gate, [0.0, 0.0, radius_m + away_m]), gate, 140.0);
        game.gate = Some((gate, radius_m));
        let detour_hook = Some(WaypointDetourHook::parse_spec(hook).unwrap());
        let mut options = RunOptions { detour_hook, ..RunOptions::default() };
        set(&mut game, &mut options);
        let jump = parse_mission_str(r#"[{"do": "jump", "gate_to": "SYS-B"}]"#).unwrap();
        run_mission(&mut game, &jump, &options).await.unwrap();
        assert_eq!((game.engaged.len(), game.jump_stage()), (1, 3), "{away_m} m from a ball of {radius_m} m");
        game
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_leap_to_a_gate_passes_beside_its_ball_and_the_ship_jumps_while_it_coasts() {
        for radius_m in [18_200.0, 6_000.0] {
            for away_m in [14_000.0, 76_000.0, 330_000.0] {
                let game = jump_with(CLEAR, radius_m, away_m, |_, _| ()).await;
                let case = format!("{away_m} m from a ball of {radius_m} m");
                assert_eq!(game.flown_from.len(), 1, "{case}: only the flight that turns the ship");
                let after_s = game.jumped_s.unwrap() - game.released[0].0;
                assert!(after_s < 12.0, "{case}: jumped {after_s:.1} s after the Leap");
                assert!((1_900.0..2_450.0).contains(&game.closest_m), "{case}: passed at {:.0} m", game.closest_m);
            }
        }
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_leap_that_runs_far_past_the_gate_never_comes_nearer_and_the_ship_flies_back() {
        // (after the latest one the guided flight back ends 1.5 km from the ball)
        for (order_s, nearest_m) in [(0.5, 1_900.0), (1.2, 1_900.0), (2.5, 1_490.0)] {
            let game = jump_with(CLEAR, 18_200.0, 76_000.0, |game, _| game.order_s = order_s).await;
            assert!(game.closest_m > nearest_m, "let go after {order_s} s: passed at {:.0} m", game.closest_m);
        }
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_leap_ends_short_of_a_gate_when_the_ship_cannot_go_or_stay_beside_it() {
        let gate = [500_000.0, 0.0, 0.0];
        let dir = tempfile::tempdir().unwrap();
        // The way beside the gate leads to a place some 20 km aside, the straight one does not.
        let hook = dir.path().join("hook.sh");
        let script = r#"case "$(cat)" in *'"to":[51'*) echo '{"kind":"shut"}';; *) echo '{"kind":"clear"}';; esac"#;
        std::fs::write(&hook, script).unwrap();
        let only_straight = format!("sh {}", hook.display());
        let beside = add(gate, [20_200.0, 0.0, 4_000.0]);
        let zone = AvoidZone { name: "Den".into(), solar_system_id: None, position: beside, radius_m: 9_000.0 };
        let still = |name, out_m| (name, add(beside, [out_m, 0.0, 0.0]), [0.0; 3]);
        let players = vec![still("First", 4_500.0), still("Second", 5_000.0)];
        for (case, hook, zones, players) in [
            ("the way is not clear", only_straight.as_str(), vec![], vec![]),
            ("the hook does not answer", "false", vec![], vec![]),
            ("the place is one to avoid", CLEAR, vec![zone], vec![]),
            ("players are beside the place", CLEAR, vec![], players),
        ] {
            let game = jump_with(hook, 18_200.0, 76_000.0, |game, options| {
                (game.players, options.avoid_zones) = (players, zones);
            })
            .await;
            assert_eq!(game.flown_from.len(), 2, "{case}: one flight more after the Leap");
            let (rest_at, from) = game.flown_from[1];
            let short_m = norm(sub(from, gate)) - 18_200.0;
            assert!((3_000.0..6_000.0).contains(&short_m), "{case}: the Leap ended {short_m:.0} m from the gate");
            let rest_s = game.jumped_s.unwrap() - rest_at;
            assert!(rest_s < 32.0, "{case}: {rest_s:.0} s for the rest of the way");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_jump_waits_for_the_system_behind_the_gate_and_steps_aside_for_a_group() {
        let (here, gate) = ([500_000.0, 0.0, 20_200.0], [500_000.0, 0.0, 0.0]);
        let jump = parse_mission_str(r#"[{"do": "jump", "gate_to": "SYS-B"}]"#).unwrap();
        // Three ships, which are too near only when the second order has been refused, after 16 s.
        let come = [("First", 334_000.0), ("Second", 334_500.0), ("Third", 335_000.0)]
            .map(|(name, away_m)| (name, add(here, [away_m, 0.0, 0.0]), [-20_000.0, 0.0, 0.0]));
        // How long each order is held until it is refused, who comes, how many orders there are, and how it ends.
        for (holds_s, players, orders, ends) in [
            (vec![8.0, 6.6, 0.1], vec![], 4, None),
            (vec![8.0; 2], come.to_vec(), 3, None),
            (vec![8.0; 40], vec![], 23, Some("SystemCheck_JumpFailed_Loading")),
        ] {
            let mut game = LeapGame::new(here, gate, 0.0);
            game.gate = Some((gate, 18_200.0));
            (game.gate_loads_s, game.players) = (holds_s.into(), players);
            let done = run_mission(&mut game, &jump, &RunOptions::default()).await;
            // It leaves for the group before the last order.
            let left_s = game.engaged.first().map(|leap| leap.0);
            assert_eq!(left_s.is_none(), game.players.is_empty());
            assert!(left_s.is_none_or(|s| s > 16.0 && s < game.jumped_s.unwrap()), "{left_s:?}");
            assert_eq!(game.calls["jump"], orders, "{ends:?} at {:.1} s", game.time_s);
            assert_eq!(game.jump_stage(), if ends.is_none() { 3 } else { 0 });
            match ends {
                // The last order comes 2 s after the one that was refused at once.
                None => assert!(done.is_ok() && game.jumped_s.unwrap() > 16.6, "{:?}", game.jumped_s),
                Some(why) => {
                    let err = format!("{:#}", done.unwrap_err());
                    assert!(err.contains(why), "{err}");
                }
            }
        }
    }

    #[tokio::test]
    async fn execute_jump_keeps_approaching_across_early_fly_to_ends_until_within_2500m() {
        let mut client = MockClient::new();
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 257.0, "fuel": 650.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default(
            "list_overview",
            json!({"objects": [{
                "ball_id": "gate-1",
                "type_name": "Stargate",
                "name": "Stargate (SYS-HOME)",
                "distance": 5409.5
            }]}),
        );
        client.set_default(
            "get_flight_input",
            json!({"suppressed": false, "guided": {"flight": null, "last_end": "pilot took control"}}),
        );
        client.set_default("fly_to", json!({"issued": true}));
        client.set_default("jump", json!({"issued": true, "gate": "npc"}));
        // Simulate 3 partial fly_to closes before entering 2,300 m range. The distance is read before and
        // after each flight.
        for distance in [5409.5, 5409.5, 4877.5, 4877.5, 3400.0, 3400.0] {
            client.push_reply("get_direction", json!({"direction": [1.0, 0.0, 0.0], "distance": distance}));
        }
        client.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0], "distance": 1950.0}));

        let sys_origin = json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_002, "position": [0.0, 0.0, 0.0], "speed": 77.7});
        let sys_dest = json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_001, "position": [0.0, 0.0, 0.0], "speed": 0.0});
        for _ in 0..5 {
            client.push_reply("get_ship_state", sys_origin.clone());
        }
        client.set_default("get_ship_state", sys_dest);

        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let out = execute_jump(&mut client, Some("SYS-HOME"), None, 0.0, &opts)
            .await
            .expect("execute_jump must keep approaching until within 2,500 m");
        assert_eq!(out["to_system"], json!(30_000_001));
        assert_eq!(
            client.history().iter().filter(|c| c.command == "fly_to").count(),
            3
        );
        assert_eq!(
            client.history().iter().filter(|c| c.command == "jump").count(),
            1
        );
    }

    #[tokio::test]
    async fn execute_jump_recovers_from_within_2500m_error_by_closing_and_retrying_jump() {
        let mut client = MockClient::new();
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 257.0, "fuel": 650.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default(
            "list_overview",
            json!({"objects": [{
                "ball_id": "gate-1",
                "type_name": "Stargate",
                "name": "Stargate (SYS-HOME)",
                "distance": 2250.0
            }]}),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "distance": 2250.0}),
        );
        client.set_default(
            "get_flight_input",
            json!({"suppressed": false, "guided": {"flight": null, "last_end": "arrived"}}),
        );
        client.set_default("fly_to", json!({"issued": true}));
        client.push_error(
            "jump",
            gmind_client::GameError::new(
                -32000,
                "TooFar",
                "Get within 2500 m of the gate first (cast_plot to a site near it, then fly_to)",
            ),
        );
        client.set_default("jump", json!({"issued": true, "gate": "npc"}));

        let sys_origin = json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_002, "position": [0.0, 0.0, 0.0], "speed": 5.0});
        let sys_dest = json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_001, "position": [0.0, 0.0, 0.0], "speed": 0.0});
        for _ in 0..4 {
            client.push_reply("get_ship_state", sys_origin.clone());
        }
        client.set_default("get_ship_state", sys_dest);

        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let out = execute_jump(&mut client, Some("SYS-HOME"), None, 0.0, &opts)
            .await
            .expect("execute_jump must recover from out-of-range jump error by flying closer");
        assert_eq!(out["to_system"], json!(30_000_001));
        let fly_calls: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "fly_to")
            .collect();
        assert_eq!(fly_calls.len(), 1);
        assert_eq!(fly_calls[0].arguments["distance"], json!(1000.0));
        assert_eq!(
            client.history().iter().filter(|c| c.command == "jump").count(),
            2
        );
    }
}
