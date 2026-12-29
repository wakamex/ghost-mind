//! The way home: from gate to gate, then a cast to the place that the overlay names.

use crate::daemon::extract_system_security;
use crate::exec::ExecContext;
use crate::exec::cast::execute_cast;
use crate::exec::jump::execute_jump;
use crate::exec::nav::{MULTIHOP_LEAP_MIN_M, travel_point_fast, travel_point_multihop};
use crate::exec::shade::seek_shade;
use crate::resolve::{norm, resolve_stargate, sub};
use crate::runner::RunOptions;
use crate::safety::read_safety_snapshot;
use anyhow::{Context, Result, bail};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::time::Duration;

/// Maximum Stargate hops a single `Step::GoHome` execution will traverse.
const MAX_GO_HOME_HOPS: usize = 16;

fn extract_route_names_from_known_systems(
    reply: &Value,
    cur_sys_id: u64,
    home_sys_id: Option<u64>,
    home_sys_name: Option<&str>,
) -> Option<Vec<String>> {
    let here_name = reply["here"]["name"].as_str().unwrap_or("");
    let entry = reply["systems"].as_array()?.iter().find(|s| {
        let id_match = home_sys_id.is_some_and(|want| {
            s["id"]
                .as_u64()
                .or_else(|| s["solar_system_id"].as_u64())
                == Some(want)
        });
        let name_match = home_sys_name.is_some_and(|want| {
            s["name"]
                .as_str()
                .is_some_and(|n| n.eq_ignore_ascii_case(want))
        });
        id_match || name_match
    })?;
    let dest_id = entry["id"]
        .as_u64()
        .or_else(|| entry["solar_system_id"].as_u64())
        .unwrap_or(0);
    if dest_id != 0 && dest_id == cur_sys_id {
        return Some(Vec::new());
    }
    let jumps = entry["stargate_jumps"]
        .as_u64()
        .or_else(|| entry["jumps"].as_u64());
    if jumps.is_none() && entry["via"].as_array().is_none_or(Vec::is_empty) {
        return None;
    }
    let mut hops: Vec<String> = Vec::new();
    for v in entry["via"].as_array().into_iter().flatten() {
        let label = v
            .as_str()
            .or_else(|| v["name"].as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(name) = label
            && !name.eq_ignore_ascii_case(here_name)
            && !hops.iter().any(|h| h.eq_ignore_ascii_case(name))
        {
            hops.push(name.to_owned());
        }
    }
    if let Some(dest_name) = entry["name"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        && !dest_name.eq_ignore_ascii_case(here_name)
        && !hops.iter().any(|h| h.eq_ignore_ascii_case(dest_name))
    {
        hops.push(dest_name.to_owned());
    }
    (!hops.is_empty()).then_some(hops)
}

fn extract_route_names_from_get_route(reply: &Value, cur_sys_id: u64) -> Option<Vec<String>> {
    let arr = reply["jumps"]
        .as_array()
        .or_else(|| reply["route"].as_array())
        .or_else(|| reply["systems"].as_array())
        .or_else(|| reply["waypoints"].as_array())?;
    let mut hops = Vec::new();
    for item in arr {
        let id = item["id"]
            .as_u64()
            .or_else(|| item["solar_system_id"].as_u64());
        if id == Some(cur_sys_id) {
            continue;
        }
        let label = item
            .as_str()
            .or_else(|| item["name"].as_str())
            .or_else(|| item["solar_system_name"].as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(name) = label
            && !hops.iter().any(|h: &String| h.eq_ignore_ascii_case(name))
        {
            hops.push(name.to_owned());
        }
    }
    (!hops.is_empty()).then_some(hops)
}

/// Plans ordered Stargate hop system names from `cur_sys_id` to `(home_sys_id, home_sys_name)`
/// using read-only `list_known_systems`, non-autopilot `add_waypoint`+`get_route`+`clear_route`,
/// local `atlas.json` BFS over observed gates, or a direct visible stargate in `list_cast_targets`.
async fn plan_home_route_hops(
    client: &mut impl GhostClient,
    cur_sys_id: u64,
    home_sys_id: Option<u64>,
    home_sys_name: Option<&str>,
    atlas: Option<&ghost_world::Atlas>,
    poll_interval: Duration,
) -> Result<Vec<String>> {
    if home_sys_id.is_some_and(|h| h == cur_sys_id) {
        return Ok(Vec::new());
    }

    // 1. Read-only star map query (`list_known_systems`).
    if let Ok(rep) = client
        .call(
            "list_known_systems",
            json!({"reachable_only": true, "limit": 25}),
        )
        .await
        && let Some(hops) =
            extract_route_names_from_known_systems(&rep, cur_sys_id, home_sys_id, home_sys_name)
    {
        return Ok(hops);
    }
    if let Some(qname) = home_sys_name
        && let Ok(rep) = client
            .call(
                "list_known_systems",
                json!({"query": qname, "reachable_only": true, "limit": 25}),
            )
            .await
        && let Some(hops) =
            extract_route_names_from_known_systems(&rep, cur_sys_id, home_sys_id, Some(qname))
    {
        return Ok(hops);
    }

    // 2. Non-autopilot star map waypoint query (`add_waypoint` does not turn autopilot on).
    let sys_arg = home_sys_name
        .map(str::to_owned)
        .or_else(|| home_sys_id.map(|id| id.to_string()));
    if let Some(target_sys) = sys_arg {
        let _ = client.call("clear_route", json!({})).await;
        let wp_rep = client
            .call("add_waypoint", json!({"system": target_sys}))
            .await;
        let mut route_hops = None;
        if let Ok(wp) = wp_rep {
            let pending = wp["pending"].as_bool().unwrap_or(false);
            let attempts = if pending { 3 } else { 2 };
            for attempt in 0..attempts {
                if attempt > 0 && !poll_interval.is_zero() {
                    // Bounded 250ms retry pause while waiting for get_route to populate after system load.
                    #[allow(clippy::disallowed_methods)]
                    tokio::time::sleep(poll_interval.min(Duration::from_millis(250))).await;
                }
                if let Ok(r) = client.call("get_route", json!({})).await
                    && let Some(hops) = extract_route_names_from_get_route(&r, cur_sys_id)
                {
                    route_hops = Some(hops);
                    break;
                }
            }
        }
        let _ = client.call("clear_route", json!({})).await;
        if let Some(hops) = route_hops {
            return Ok(hops);
        }
    }

    // 3. Local `atlas.json` (plus merged `landmarks.json`) BFS over Stargate links.
    if let Some(at) = atlas {
        let target_id = home_sys_id.or_else(|| home_sys_name.and_then(|n| at.system_id_by_name(n)));
        if let Some(target_id) = target_id
            && let Some(hops) = at.shortest_gate_route(cur_sys_id, target_id)
        {
            return Ok(hops.into_iter().map(|(_, name)| name).collect());
        }
    }

    // 4. Direct local Stargate fallback.
    if let Some(name) = home_sys_name
        && resolve_stargate(client, name).await.is_ok()
    {
        return Ok(vec![name.to_owned()]);
    }

    bail!(
        "go_home could not find a Stargate route from system {cur_sys_id} to home (id={home_sys_id:?}, name={home_sys_name:?})"
    )
}

/// Loose arrival radius (m) for `go_home` point legs during attack transit or when `shade = false`.
const GO_HOME_TRANSIT_GAP_M: f64 = MULTIHOP_LEAP_MIN_M;

fn pilot_listed(snap: &crate::safety::SafetySnapshot, pilot_id: u64) -> bool {
    snap.all_players
        .iter()
        .chain(&snap.friends)
        .chain(&snap.aggressors)
        .any(|ship| ship.pilot_id == Some(pilot_id))
}

/// Returns an error string when `step` is `Step::GoHome` with no destination in either
/// the step itself or `overlay.fuel`.
pub(crate) fn go_home_missing_destination(
    step: &crate::step::Step,
    fuel: &crate::fuel::FuelPolicy,
) -> Option<&'static str> {
    let crate::step::Step::GoHome { system_id, system_name, point, .. } = step else {
        return None;
    };
    if system_id.is_none()
        && system_name.is_none()
        && point.is_none()
        && fuel.home_system_id.is_none()
        && fuel.home_system_name.is_none()
        && fuel.home_point.is_none()
    {
        Some("go_home requires home_system_id, home_system_name, or home_point (in step or [fuel] overlay)")
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn execute_go_home(
    client: &mut impl GhostClient,
    system_id: Option<u64>,
    system_name: Option<&str>,
    point: Option<[f64; 3]>,
    refuel: bool,
    shade: bool,
    if_below_kg: Option<f64>,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    if let Some(floor_kg) = if_below_kg
        && (!floor_kg.is_finite() || floor_kg <= 0.0)
    {
        bail!("go_home if_below_kg must be a finite positive number, got {floor_kg}");
    }
    let target_sys_id = system_id.or(options.overlay.fuel.home_system_id);
    let target_sys_name = system_name
        .map(str::to_owned)
        .or_else(|| options.overlay.fuel.home_system_name.clone());
    let target_point = point.or(options.overlay.fuel.home_point);
    if target_sys_id.is_none() && target_sys_name.is_none() && target_point.is_none() {
        bail!(
            "go_home requires home_system_id, home_system_name, or home_point (in step or [fuel] overlay)"
        );
    }

    let mut ready_fuel_checked: Option<f64> = None;
    if let Some(floor_kg) = if_below_kg {
        let ready_kg = read_ready_fuel_kg(client, options.poll_interval).await?;
        ready_fuel_checked = Some(ready_kg);
        if ready_kg >= floor_kg {
            let summary = json!({
                "action": "go_home",
                "skipped": true,
                "went_home": false,
                "stop_mission": false,
                "ready_fuel_kg": (ready_kg * 10.0).round() / 10.0,
                "if_below_kg": floor_kg,
            });
            if let Some(ref sink) = options.log {
                sink.write("decision", "go_home_skipped", summary.clone());
            }
            return Ok(summary);
        }
        if let Some(ref sink) = options.log {
            sink.write(
                "decision",
                "go_home_fuel_floor",
                json!({
                    "ready_fuel_kg": (ready_kg * 10.0).round() / 10.0,
                    "if_below_kg": floor_kg,
                }),
            );
        }
    }

    let mut home_opts = options.clone();
    home_opts.exempt_from_bingo = true;

    let mut route_taken: Vec<String> = Vec::new();
    let mut snap = read_safety_snapshot(client, &home_opts.limits).await?;

    for _ in 0..MAX_GO_HOME_HOPS {
        let cur_sys = snap.solar_system_id;
        let already_in_home_sys = match (target_sys_id, target_sys_name.as_deref()) {
            (Some(want_id), _) => cur_sys == want_id,
            (None, Some(want_name)) => client
                .call("get_map_info", json!({"system": ""}))
                .await
                .ok()
                .and_then(|m| extract_system_security(&m).0)
                .is_some_and(|cur_name| cur_name.eq_ignore_ascii_case(want_name)),
            (None, None) => true,
        };
        if already_in_home_sys {
            break;
        }
        let hops = plan_home_route_hops(
            client,
            cur_sys,
            target_sys_id,
            target_sys_name.as_deref(),
            home_opts.atlas.as_ref(),
            home_opts.poll_interval,
        )
        .await?;
        let Some(next_hop) = hops.first().cloned() else {
            break;
        };

        let _ = execute_cast(
            client,
            Some(&next_hop),
            None,
            None,
            refuel,
            baseline_hull_damage,
            &home_opts,
        )
        .await
        .with_context(|| format!("go_home cast to Stargate ({next_hop}) failed"))?;
        let _ = execute_jump(
            client,
            Some(&next_hop),
            None,
            baseline_hull_damage,
            &home_opts,
        )
        .await
        .with_context(|| format!("go_home jump through Stargate ({next_hop}) failed"))?;
        route_taken.push(next_hop);
        snap = read_safety_snapshot(client, &home_opts.limits).await?;
    }

    if let Some(want_id) = target_sys_id
        && snap.solar_system_id != want_id
    {
        bail!(
            "go_home stopped in system {} after {} hop(s) without reaching home system {want_id}",
            snap.solar_system_id,
            route_taken.len()
        );
    }

    // Cast to home_point if far away, then settle into the coordinate (loosely and stopping early
    // on target sight when this `go_home` is an attack transit or `shade = false`).
    let loose_transit = !shade || home_opts.has_following_drill;
    let mut target_in_view = home_opts
        .next_drill_pilot
        .is_some_and(|pid| pilot_listed(&snap, pid));
    if let Some(hp) = target_point
        && !target_in_view
    {
        let dist = snap
            .position
            .map(|p| norm(sub(hp, p)))
            .unwrap_or(f64::INFINITY);
        if dist > crate::fuel::HOME_ARRIVAL_RADIUS_M {
            let _ = execute_cast(
                client,
                None,
                Some(hp),
                None,
                refuel,
                baseline_hull_damage,
                &home_opts,
            )
            .await
            .context("go_home cast to home_point failed")?;
            snap = read_safety_snapshot(client, &home_opts.limits).await?;
            target_in_view = home_opts
                .next_drill_pilot
                .is_some_and(|pid| pilot_listed(&snap, pid));
        }
        let post_dist = snap
            .position
            .map(|p| norm(sub(hp, p)))
            .unwrap_or(0.0);
        if !target_in_view && loose_transit {
            if post_dist > GO_HOME_TRANSIT_GAP_M {
                let mut ctx = ExecContext::new(baseline_hull_damage, &home_opts);
                ctx.stop_on_pilot = home_opts.next_drill_pilot;
                let _ = travel_point_fast(client, hp, GO_HOME_TRANSIT_GAP_M, &mut ctx).await?;
                snap = read_safety_snapshot(client, &home_opts.limits).await?;
                target_in_view = home_opts
                    .next_drill_pilot
                    .is_some_and(|pid| pilot_listed(&snap, pid));
            }
        } else if !target_in_view && post_dist > 500.0 {
            let mut ctx = ExecContext::new(baseline_hull_damage, &home_opts);
            let _ = travel_point_multihop(client, hp, 50.0, &mut ctx).await?;
            snap = read_safety_snapshot(client, &home_opts.limits).await?;
        }
    }

    // Guarantee we end in verified shade when `shade = true` and still sunlit (unless an upcoming
    // attack target is already in view).
    if shade && !target_in_view && !snap.is_shaded(home_opts.limits.sunlit_k) {
        let mut ctx = ExecContext::new(baseline_hull_damage, &home_opts);
        Box::pin(seek_shade(client, None, None, &mut ctx)).await?;
        snap = read_safety_snapshot(client, &home_opts.limits).await?;
    }

    let shaded = snap.is_shaded(home_opts.limits.sunlit_k);
    let mut summary = json!({
        "action": "go_home",
        "skipped": false,
        "went_home": true,
        "hops_jumped": route_taken.len(),
        "route_taken": route_taken,
        "final_system_id": snap.solar_system_id,
        "shaded": shaded,
    });
    if let Some(floor_kg) = if_below_kg {
        summary["if_below_kg"] = json!(floor_kg);
        summary["stop_mission"] = json!(true);
        if let Some(ready_kg) = ready_fuel_checked {
            summary["ready_fuel_kg"] = json!((ready_kg * 10.0).round() / 10.0);
        }
    }
    if let Some(ref sink) = home_opts.log {
        sink.write("decision", "go_home_completed", summary.clone());
    }
    Ok(summary)
}

/// Reads current ready fuel (kg, tanks plus D-Fuel in the cargo hold), retrying once after a
/// brief pause if `get_vitals` reports the transient post-cast empty-tank reading.
async fn read_ready_fuel_kg(client: &mut impl GhostClient, poll_interval: Duration) -> Result<f64> {
    let mut bay_fuel_kg = None;
    let mut cargo = Value::Null;
    for attempt in 0..2 {
        if attempt > 0 && !poll_interval.is_zero() {
            // Bounded 1s retry pause for transient get_vitals/list_cargo batch failure at home.
            #[allow(clippy::disallowed_methods)]
            tokio::time::sleep(Duration::from_secs(1).min(poll_interval)).await;
        }
        let asks = [("get_vitals", json!({})), ("list_cargo", json!({}))];
        let mut replies = client.call_batch(&asks).await?.into_iter();
        let vitals = replies.next().context("missing get_vitals")??;
        cargo = replies.next().context("missing list_cargo")??;
        bay_fuel_kg = crate::fuel::tank_fuel_kg(&vitals);
        if bay_fuel_kg.is_some() {
            break;
        }
    }
    let bay_kg = bay_fuel_kg.context("go_home could not read tank fuel from get_vitals")?;
    let headroom = crate::fuel::compute_fuel_headroom(
        bay_kg,
        Some(&cargo),
        crate::fuel::DEFAULT_PER_CAST_FUEL_KG,
        0,
        0.0,
    );
    Ok(headroom.ready_fuel_kg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::LeapGame;
    use crate::overlay::{AvoidZone, LocalOverlay};
    use crate::resolve::add;
    use crate::runner::run_mission;
    use crate::step::parse_mission_str;
    use gmind_client::MockClient;

    #[tokio::test(start_paused = true)]
    async fn no_step_goes_into_an_avoid_zone_of_this_system_but_the_way_home_does() {
        let den = [900_000.0, 0.0, 0.0];
        let to_den = r#""point": [900000.0, 0.0, 0.0]"#;
        for (step, from_m, more) in [
            ("travel", 400_000.0, to_den.to_owned()),
            ("travel", 8_000.0, to_den.to_owned()),
            ("route", 8_000.0, to_den.to_owned()),
            ("cast", 400_000.0, format!(r#"{to_den}, "refuel": false"#)),
            ("wreck_round", 90_000.0, format!(r#""lookouts": [{{{to_den}, "beacons": []}}]"#)),
        ] {
            let here = [900_000.0 - from_m, 0.0, 0.0];
            for (system, home, goes) in
                [(30_000_001, false, false), (30_000_001, true, true), (30_000_002, false, true)]
            {
                let zone = AvoidZone {
                    name: "Den".into(),
                    solar_system_id: Some(system),
                    position: add(den, [0.0, 30_000.0, 0.0]),
                    radius_m: 35_000.0,
                };
                let options = RunOptions { exempt_from_bingo: home, ..RunOptions::out_of(vec![zone]) };
                let steps = parse_mission_str(&format!(r#"[{{"do": "{step}", {more}}}]"#)).unwrap();
                let mut game = LeapGame::new(here, den, 40.0);
                let ended = Box::pin(run_mission(&mut game, &steps, &options)).await;
                if goes {
                    ended.unwrap();
                    let left_m = norm(sub(den, game.position));
                    assert!(left_m < 2_100.0, "{step} ended {left_m:.0} m from its destination");
                } else {
                    let why = format!("{:#}", ended.unwrap_err());
                    assert!(why.contains("30.0 km from local avoid zone \"Den\""), "{step}: {why}");
                    assert_eq!((game.position, game.casts.len()), (here, 0), "{step}");
                }
            }
        }
    }

    /// Scripted trip home for `go_home`: two Stargate hops, then a cast to `home_point`.
    fn two_hop_trip_home() -> (MockClient, RunOptions) {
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
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        client.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0], "distance": 500.0, "centre_distance": 500.0}));
        client.set_default("get_cast_quote", json!({"castable": true, "arrival": 1.0, "fuel_kg": 170.0, "landing_spread": 40.0, "external_k": 2.7}));
        client.set_default("cast_plot", json!({"ok": true}));
        client.set_default("cast_commit", json!({"ok": true}));
        client.set_default("jump", json!({"ok": true}));
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("stop", json!({"ok": true}));
        client.set_default(
            "list_cast_targets",
            json!({"targets": [
                {"kind": "site", "name": "SYS-MID", "target_id": 60000010, "distance": 1.0e11},
                {"kind": "site", "name": "SYS-HOME", "target_id": 60000020, "distance": 1.0e11}
            ]}),
        );
        client.set_default(
            "list_overview",
            json!({"objects": [
                {"ball_id": "gate-mid", "type_name": "Stargate", "name": "Stargate (SYS-MID)", "distance": 500.0},
                {"ball_id": "gate-home", "type_name": "Stargate", "name": "Stargate (SYS-HOME)", "distance": 500.0}
            ]}),
        );
        client.set_default(
            "list_nearby",
            json!({"objects": [
                {"ball_id": "gate-mid", "type_name": "Stargate", "name": "Stargate (SYS-MID)", "distance": 500.0},
                {"ball_id": "gate-home", "type_name": "Stargate", "name": "Stargate (SYS-HOME)", "distance": 500.0}
            ]}),
        );
        for _ in 0..3 {
            client.push_reply(
                "get_cast_status",
                json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.0001}}),
            );
            client.push_reply(
                "get_cast_status",
                json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
            );
        }
        client.set_default(
            "get_cast_status",
            json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
        );
        client.push_reply(
            "list_known_systems",
            json!({
                "here": {"id": 30_000_003, "name": "SYS-FAR"},
                "systems": [{"id": 30_000_001, "name": "SYS-HOME", "stargate_jumps": 2, "via": ["SYS-MID"]}]
            }),
        );
        client.set_default(
            "list_known_systems",
            json!({
                "here": {"id": 30_000_002, "name": "SYS-MID"},
                "systems": [{"id": 30_000_001, "name": "SYS-HOME", "stargate_jumps": 1, "via": []}]
            }),
        );

        let sys3 = json!({"in_space": true, "ball_id": "self-3", "solar_system_id": 30_000_003, "position": [0.0, 0.0, 0.0], "speed": 0.0});
        let sys2 = json!({"in_space": true, "ball_id": "self-2", "solar_system_id": 30_000_002, "position": [0.0, 0.0, 0.0], "speed": 0.0});
        let sys1_far = json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_001, "position": [500_000.0, 0.0, 0.0], "speed": 0.0});
        let sys1_home = json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_001, "position": [10_000.0, 0.0, 0.0], "speed": 0.0});
        // Ship reads per leg: each jump moves the ship one system on, and the last cast takes it home.
        for (state, reads) in [(sys3, 5), (sys2, 6), (sys1_far, 4)] {
            for _ in 0..reads {
                client.push_reply("get_ship_state", state.clone());
            }
        }
        client.set_default("get_ship_state", sys1_home);

        let mut overlay = LocalOverlay::default();
        overlay.fuel.home_system_id = Some(30_000_001);
        overlay.fuel.home_system_name = Some("SYS-HOME".into());
        overlay.fuel.home_point = Some([10_000.0, 0.0, 0.0]);
        overlay.fuel.bingo_enforce = Some(true);
        (client, RunOptions { poll_interval: Duration::ZERO, ..RunOptions::by(overlay) })
    }

    #[tokio::test]
    async fn go_home_routes_two_gate_hops_via_list_known_systems_and_casts_to_home_point() {
        let (mut client, opts) = two_hop_trip_home();

        let out = execute_go_home(&mut client, None, None, None, false, true, None, 0.0, &opts)
            .await
            .expect("go_home must plan 2 gate hops and cast to home_point without self-blocking on bingo");
        assert_eq!(out["hops_jumped"], json!(2));
        assert_eq!(out["route_taken"], json!(["SYS-MID", "SYS-HOME"]));
        assert_eq!(out["final_system_id"], json!(30_000_001));
        assert_eq!(out["shaded"], json!(true));
        let jumps: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "jump")
            .map(|c| c.arguments["ball_id"].as_str().unwrap_or(""))
            .collect();
        assert_eq!(jumps, vec!["gate-mid", "gate-home"]);
        let last_plot = client.history().iter().rfind(|c| c.command == "cast_plot").unwrap();
        assert_eq!(last_plot.arguments["x"], json!(10_000.0), "the last cast must aim at home_point");
    }

    #[tokio::test]
    async fn go_home_in_a_stack_mission_casts_home_while_listed_and_stops_once_removed() {
        let dir = tempfile::tempdir().unwrap();
        let stack_path = dir.path().join("stack.toml");
        let list_only = |id: &str| {
            crate::stack::save_stack_file(
                &stack_path,
                &crate::stack::StackFile {
                    format: 1,
                    missions: vec![crate::stack::StackFileEntry {
                        assignment_id: None,
                        id: id.into(),
                        priority: 1,
                        path: "trip.json".into(),
                        params: std::collections::BTreeMap::new(),
                    }],
                },
            )
            .unwrap();
        };
        let calls = |client: &MockClient, command: &str| {
            client.history().iter().filter(|c| c.command == command).count()
        };

        // The manifest lists the mission that is running go_home: every cast must go through.
        list_only("home-run");
        let (mut client, mut opts) = two_hop_trip_home();
        opts.stack_file = Some(stack_path.clone());
        opts.active_goal_id = Some("home-run".into());
        let out = execute_go_home(&mut client, None, None, None, false, true, None, 0.0, &opts)
            .await
            .expect("go_home must finish while its mission is in the manifest");
        assert_eq!(out["final_system_id"], json!(30_000_001));
        assert_eq!(calls(&client, "cast_commit"), 3, "two gate casts and one to home_point");
        assert_eq!(calls(&client, "cast_abort"), 0);

        // Once that mission leaves the manifest, the first cast is dropped before it commits.
        list_only("another-mission");
        let (mut client, mut opts) = two_hop_trip_home();
        opts.stack_file = Some(stack_path.clone());
        opts.active_goal_id = Some("home-run".into());
        let err = execute_go_home(&mut client, None, None, None, false, true, None, 0.0, &opts)
            .await
            .expect_err("removing the running mission must interrupt go_home");
        assert!(
            format!("{err:#}").contains("mission \"home-run\" removed from stack manifest"),
            "{err:#}"
        );
        assert_eq!(calls(&client, "cast_commit"), 0);
        assert_eq!(calls(&client, "cast_abort"), 1);
        assert_eq!(calls(&client, "stop"), 1);
    }

    #[tokio::test]
    async fn plan_home_route_hops_falls_back_to_waypoint_route_and_atlas_bfs() {
        // Tier 2: list_known_systems omits home, add_waypoint + get_route resolves it and clears route.
        let mut client = MockClient::new();
        client.set_default("list_known_systems", json!({"here": {"id": 30_000_003}, "systems": []}));
        client.set_default("clear_route", json!({"ok": true}));
        client.set_default("add_waypoint", json!({"pending": true}));
        client.push_reply("get_route", json!({"jumps": []}));
        client.push_reply(
            "get_route",
            json!({"jumps": [
                {"id": 30_000_002, "name": "SYS-MID"},
                {"id": 30_000_001, "name": "SYS-HOME"}
            ]}),
        );
        let hops = plan_home_route_hops(
            &mut client,
            30_000_003,
            Some(30_000_001),
            None,
            None,
            Duration::ZERO,
        )
        .await
        .expect("tier 2 waypoint route must resolve home_system_id");
        assert_eq!(hops, vec!["SYS-MID", "SYS-HOME"]);
        assert_eq!(
            client
                .history()
                .iter()
                .filter(|c| c.command == "clear_route")
                .count(),
            2
        );

        // Tier 3: both star-map queries fail/empty -> local Atlas BFS provides the route.
        let mut offline_client = MockClient::new();
        offline_client.set_default("list_known_systems", json!({"systems": []}));
        offline_client.set_default("clear_route", json!({"ok": true}));
        offline_client.set_default("add_waypoint", json!({"pending": false}));
        offline_client.set_default("get_route", json!({"jumps": []}));
        let mut atlas = ghost_world::Atlas::default();
        atlas.record_gate_link(30_000_003, Some("SYS-FAR"), 30_000_002, Some("SYS-MID"), 1000);
        atlas.record_gate_link(30_000_002, Some("SYS-MID"), 30_000_001, Some("SYS-HOME"), 2000);
        let hops = plan_home_route_hops(
            &mut offline_client,
            30_000_003,
            Some(30_000_001),
            None,
            Some(&atlas),
            Duration::ZERO,
        )
        .await
        .expect("tier 3 atlas BFS must resolve multi-hop route");
        assert_eq!(hops, vec!["SYS-MID", "SYS-HOME"]);
    }

    #[tokio::test(start_paused = true)]
    async fn go_home_if_below_kg_skips_above_floor_and_stops_mission_below_floor() {
        const HERE: [f64; 3] = [500_000.0, 0.0, 0.0];
        const HOME: [f64; 3] = [500_000.0, 0.0, 5.0e10];
        const FIELD2: [f64; 3] = [500_000.0, 5.0e10, 0.0];
        let mission_json = json!([
            {"do": "go_home", "if_below_kg": 800.0, "point": HOME, "shade": false},
            {"do": "cast", "point": FIELD2}
        ])
        .to_string();
        let steps = parse_mission_str(&mission_json).unwrap();

        // 1. Tank fuel (400 kg) + cargo D-Fuel (500 kg) = 900 kg >= 800 kg -> skips go_home and flies leg 2.
        let mut high = LeapGame::new(HERE, HOME, 0.0);
        high.fuel_kg = 400.0;
        high.hold_kg = 500.0;
        let report = run_mission(&mut high, &steps, &RunOptions::default()).await.unwrap();
        assert_eq!(report.steps.len(), 2, "{:?}", report.steps);
        assert_eq!(report.steps[0].detail["skipped"], true);
        assert_eq!(report.steps[0].detail["went_home"], false);
        assert_eq!(high.casts.len(), 1, "expected second-leg cast to run when above floor");
        assert!(norm(sub(high.position, FIELD2)) < 10_000.0);

        // 2. Tank fuel (300 kg) + cargo D-Fuel (200 kg) = 500 kg < 800 kg -> goes home and skips leg 2.
        let mut low = LeapGame::new(HERE, HOME, 0.0);
        low.fuel_kg = 300.0;
        low.hold_kg = 200.0;
        let report = run_mission(&mut low, &steps, &RunOptions::default()).await.unwrap();
        assert_eq!(report.steps.len(), 1, "remaining outbound legs must not run after early go_home: {:?}", report.steps);
        assert_eq!(report.steps[0].detail["skipped"], false);
        assert_eq!(report.steps[0].detail["went_home"], true);
        assert_eq!(report.steps[0].detail["stop_mission"], true);
        assert_eq!(low.casts.len(), 1, "expected only the cast home, not leg 2");
        assert!(norm(sub(low.position, HOME)) < 10_000.0);
    }
}
