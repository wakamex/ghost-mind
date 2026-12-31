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

/// Maximum Stargate hops a single flight home will traverse.
const MAX_GO_HOME_HOPS: usize = 16;

pub fn extract_route_names_from_known_systems(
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
pub async fn plan_home_route_hops(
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
    let direct_name = home_sys_name.map(str::to_owned).or_else(|| {
        atlas.zip(home_sys_id).and_then(|(at, id)| {
            at.systems
                .get(&id)
                .map(|s| s.system_name.trim())
                .filter(|n| !n.is_empty())
                .map(str::to_owned)
        })
    });
    if let Some(ref name) = direct_name
        && resolve_stargate(client, name).await.is_ok()
    {
        return Ok(vec![name.clone()]);
    }

    let cur_name = atlas
        .and_then(|at| at.systems.get(&cur_sys_id))
        .map(|s| s.system_name.trim())
        .filter(|n| !n.is_empty());
    let cur_desc = match cur_name {
        Some(name) => format!("{cur_sys_id} ({name})"),
        None => cur_sys_id.to_string(),
    };
    let target_desc = match (home_sys_id, direct_name.as_deref()) {
        (Some(id), Some(name)) => format!("id={id}, name={name}"),
        (Some(id), None) => format!("id={id}"),
        (None, Some(name)) => format!("name={name}"),
        (None, None) => "unspecified".to_owned(),
    };

    bail!(
        "go_home could not find a Stargate route from system {cur_desc} to target ({target_desc}); no connected Stargate path exists between these systems (an unbridged gap may require laid_cast)"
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

/// Returns an error string when `step` is a flight home with no destination in either
/// the step itself or `overlay.fuel`.
pub fn go_home_missing_destination(
    step: &crate::step::Step,
    fuel: &crate::fuel::FuelPolicy,
) -> Option<&'static str> {
    let crate::step::Step::Flight(crate::step::FlightTo::Home { system_id, system_name, point, .. }) = step else {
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
pub async fn execute_go_home(
    client: &mut impl GhostClient,
    system_id: Option<u64>,
    system_name: Option<&str>,
    point: Option<[f64; 3]>,
    refuel: bool,
    shade: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    let explicit_system = system_id.is_some() || system_name.is_some();
    let matches_overlay_home = !explicit_system
        || ((options.overlay.fuel.home_system_id.is_some()
            || options.overlay.fuel.home_system_name.is_some())
            && system_id.is_none_or(|id| options.overlay.fuel.home_system_id == Some(id))
            && system_name.is_none_or(|name| {
                options
                    .overlay
                    .fuel
                    .home_system_name
                    .as_deref()
                    .is_some_and(|home| home.eq_ignore_ascii_case(name))
            }));
    let target_sys_id = if explicit_system {
        system_id.or_else(|| {
            matches_overlay_home
                .then_some(options.overlay.fuel.home_system_id)
                .flatten()
        })
    } else {
        options.overlay.fuel.home_system_id
    };
    let target_sys_name = if explicit_system {
        system_name.map(str::to_owned).or_else(|| {
            matches_overlay_home
                .then(|| options.overlay.fuel.home_system_name.clone())
                .flatten()
        })
    } else {
        options.overlay.fuel.home_system_name.clone()
    };
    let target_point = point.or_else(|| {
        matches_overlay_home
            .then_some(options.overlay.fuel.home_point)
            .flatten()
    });
    if target_sys_id.is_none() && target_sys_name.is_none() && target_point.is_none() {
        bail!(
            "go_home requires home_system_id, home_system_name, or home_point (in step or [fuel] overlay)"
        );
    }

    let mut home_opts = options.clone();
    home_opts.exempt_from_bingo = true;

    let mut route_taken: Vec<String> = Vec::new();
    let mut snap = read_safety_snapshot(client, &home_opts.limits).await?;

    // Short-circuit immediately when already at home (in the home system, within
    // HOME_ARRIVAL_RADIUS_M of target_point when configured, and shaded when shade = true).
    // Never count go_home as done while a cast is charging/forming/in transit that is about to
    // carry the ship away from home: wait for it to finish, then re-read the post-cast location.
    let at_home_radius_m = if home_opts.has_following_drill {
        GO_HOME_TRANSIT_GAP_M
    } else {
        crate::fuel::HOME_ARRIVAL_RADIUS_M
    };
    let is_at_home = |snap: &crate::safety::SafetySnapshot, in_home_sys: bool| -> bool {
        let near_home = match target_point {
            Some(hp) => snap
                .position
                .is_some_and(|p| norm(sub(hp, p)) <= at_home_radius_m),
            None => true,
        };
        let shaded_ok = !shade || snap.is_shaded(home_opts.limits.sunlit_k);
        in_home_sys && near_home && shaded_ok
    };
    let initially_in_home_sys = match (target_sys_id, target_sys_name.as_deref()) {
        (Some(want_id), _) => snap.solar_system_id == want_id,
        (None, Some(want_name)) => client
            .call("get_map_info", json!({"system": ""}))
            .await
            .ok()
            .and_then(|m| extract_system_security(&m).0)
            .is_some_and(|cur_name| cur_name.eq_ignore_ascii_case(want_name)),
        (None, None) => true,
    };
    if is_at_home(&snap, initially_in_home_sys) {
        let mut waited_for_cast = false;
        let wait_deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(60);
        while crate::safety::cast_activity(client).await.1 {
            waited_for_cast = true;
            if let Some(reason) = crate::exec::escape::stop_asked(&home_opts) {
                bail!("go_home stopped while waiting for charging cast: {reason}");
            }
            if tokio::time::Instant::now() >= wait_deadline {
                bail!("go_home timed out waiting for an active cast to finish before verifying location");
            }
            crate::exec::pace::wait_out(
                client,
                crate::exec::pace::up_to(std::time::Duration::from_secs(1), home_opts.poll_interval),
            )
            .await;
        }
        let still_home = if waited_for_cast {
            snap = read_safety_snapshot(client, &home_opts.limits).await?;
            let in_sys_now = match (target_sys_id, target_sys_name.as_deref()) {
                (Some(want_id), _) => snap.solar_system_id == want_id,
                (None, Some(want_name)) => client
                    .call("get_map_info", json!({"system": ""}))
                    .await
                    .ok()
                    .and_then(|m| extract_system_security(&m).0)
                    .is_some_and(|cur_name| cur_name.eq_ignore_ascii_case(want_name)),
                (None, None) => true,
            };
            is_at_home(&snap, in_sys_now)
        } else {
            true
        };
        if still_home {
            let summary = json!({
                "action": "go_home",
                "skipped": false,
                "went_home": true,
                "already_home": true,
                "hops_jumped": 0,
                "route_taken": [],
                "final_system_id": snap.solar_system_id,
                "shaded": snap.is_shaded(home_opts.limits.sunlit_k),
            });
            if let Some(ref sink) = home_opts.log {
                sink.write("decision", "go_home_completed", summary.clone());
            }
            return Ok(summary);
        }
    }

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
    let summary = json!({
        "action": "go_home",
        "skipped": false,
        "went_home": true,
        "hops_jumped": route_taken.len(),
        "route_taken": route_taken,
        "final_system_id": snap.solar_system_id,
        "shaded": shaded,
    });
    if let Some(ref sink) = home_opts.log {
        sink.write("decision", "go_home_completed", summary.clone());
    }
    Ok(summary)
}

