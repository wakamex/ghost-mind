//! Multi-rock stock/yield mining (`Harvest`) and Crude Rift extraction (`Extract`) executors.
//!
//! Certifies beam corridors via `ghost_world::safety_filter`, checks laser lens availability
//! before mining, tracks cargo yield progress across cuts, and runs guarded polling with
//! automatic lease renewal.

use crate::exec::ExecContext;
use crate::exec::nav::cast_out_cold_space;
use crate::resolve::{parse_vec3, resolve_mining_module, resolve_target};
use crate::runner::handle_inflight_abort;
use crate::safety::{
    SafetyVerdict, certify_start_mining_live, ensure_certified, evaluate_inflight,
    read_safety_snapshot, verify_unknown_player_speeds,
};
use crate::step::Target;
use anyhow::{Context, Result, bail};
use ghost_world::shapes::{add, scale};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::time::{Duration, Instant};

/// Default cuts per round before checking cargo/stock.
const ROUND_CUTS: usize = 3;
/// Default beam duration (s) per cut.
const DEFAULT_CUT_S: u64 = 20;
/// Default Crude Matter Extractor range (m).
const EXTRACTOR_RANGE_M: f64 = 15_000.0;

/// Whether a harvest round should take another cut.
pub fn another_cut_with_cap(
    cuts: usize,
    brought: f64,
    by_products: bool,
    max_cuts: Option<usize>,
) -> bool {
    match max_cuts {
        Some(cap) => cuts < cap,
        None => cuts < ROUND_CUTS || (brought <= 0.0 && by_products && cuts < 3 * ROUND_CUTS),
    }
}

async fn cargo_item_totals(client: &mut impl GhostClient) -> BTreeMap<String, (f64, f64, String)> {
    let mut out: BTreeMap<String, (f64, f64, String)> = BTreeMap::new();
    let Ok(cargo) = client.call("list_cargo", json!({})).await else {
        return out;
    };
    for item in cargo["items"].as_array().into_iter().flatten() {
        let Some(name) = item["type_name"].as_str() else {
            continue;
        };
        let qty = item["quantity"].as_f64().unwrap_or(0.0);
        let vol = item["volume"]
            .as_f64()
            .or_else(|| item["volume_m3"].as_f64())
            .unwrap_or(0.0);
        let unit = item["unit"].as_str().unwrap_or("units").to_owned();
        let entry = out
            .entry(name.to_owned())
            .or_insert_with(|| (0.0, 0.0, unit.clone()));
        entry.0 += qty;
        entry.1 += vol;
        if entry.2 == "units" && unit != "units" {
            entry.2 = unit;
        }
    }
    out
}

async fn read_mining_fit_info(
    client: &mut impl GhostClient,
    primary_laser_id: &Value,
    primary_laser_name: &str,
) -> (usize, Vec<String>, Option<String>, Option<f64>) {
    let mut laser_types: Vec<String> = Vec::new();
    if let Ok(mods) = client.call("list_modules", json!({})).await {
        for m in mods["modules"].as_array().into_iter().flatten() {
            let name = m["type_name"].as_str().unwrap_or("");
            let low = name.to_ascii_lowercase();
            if (low == "cutting laser"
                || low.contains("mining laser")
                || low.contains("crude matter extractor"))
                && m["online"] != false
            {
                laser_types.push(name.to_owned());
            }
        }
    }
    if laser_types.is_empty() {
        laser_types.push(primary_laser_name.to_owned());
    }
    let laser_count = laser_types.len();

    let (lens, lens_health) = match client
        .call("list_charges", json!({"module_id": primary_laser_id}))
        .await
    {
        Ok(ch) => {
            let loaded = ch.get("loaded").or_else(|| ch.get("charge"));
            let lens_name = loaded
                .and_then(|l| l["type_name"].as_str().or_else(|| l["name"].as_str()))
                .map(str::to_owned);
            let health = loaded.and_then(|l| l["health"].as_f64());
            (lens_name, health)
        }
        Err(_) => (None, None),
    };
    (laser_count, laser_types, lens, lens_health)
}

/// Checks that the fitted Cutting Laser holds a loaded lens or has a spare available in cargo.
/// Silently succeeds when the client does not expose `list_charges` (empty/unsupported mock).
pub async fn require_lens(client: &mut impl GhostClient, laser_module_id: &Value) -> Result<()> {
    let Ok(charges) = client
        .call("list_charges", json!({"module_id": laser_module_id}))
        .await
    else {
        return Ok(());
    };
    if charges.as_object().is_none_or(|m| m.is_empty()) {
        return Ok(());
    }
    let spare = charges["available"]
        .as_array()
        .is_some_and(|a| !a.is_empty());
    let loaded = !charges["loaded"].is_null();
    if !spare && !loaded {
        bail!("Cutting Laser has no loaded lens and no spare lens in cargo");
    }
    Ok(())
}

async fn cargo_yield_worth(
    client: &mut impl GhostClient,
    yields: &BTreeMap<String, f64>,
) -> Result<f64> {
    let cargo = client.call("list_cargo", json!({})).await?;
    let mut total = 0.0;
    for item in cargo["items"].as_array().into_iter().flatten() {
        if let Some(name) = item["type_name"].as_str() {
            let qty = item["quantity"].as_f64().unwrap_or(0.0);
            if let Some(&worth) = yields.get(name) {
                total += qty * worth;
            }
        }
    }
    Ok(total)
}

fn find_harvest_target(
    listing: &Value,
    kind: &str,
    explicit_ball_id: Option<&str>,
    spent: &HashSet<String>,
) -> Option<Value> {
    let fresh = || {
        [&listing["objects"], &listing["entries"]]
            .into_iter()
            .filter_map(Value::as_array)
            .flatten()
            .filter(|o| {
                let bid = o["ball_id"]
                    .as_str()
                    .map(str::to_owned)
                    .or_else(|| o["ball_id"].as_u64().map(|n| n.to_string()))
                    .unwrap_or_default();
                !bid.is_empty()
                    && !spent.contains(&bid)
                    && (o["type_name"].as_str() == Some(kind)
                        || o["group_name"].as_str() == Some(kind)
                        || o["category_name"].as_str() == Some(kind))
                    && o["distance"].as_f64().is_none_or(|d| d <= 300_000.0)
            })
    };
    if let Some(id) = explicit_ball_id
        && let Some(hit) = fresh().find(|o| {
            o["ball_id"].as_str() == Some(id)
                || o["ball_id"].as_u64().map(|n| n.to_string()).as_deref() == Some(id)
        })
    {
        return Some(hit.clone());
    }
    fresh()
        .min_by(|a, b| {
            a["distance"]
                .as_f64()
                .unwrap_or(f64::MAX)
                .total_cmp(&b["distance"].as_f64().unwrap_or(f64::MAX))
        })
        .cloned()
}

/// Checks optional `require_clear_exit` candidates via live `get_cast_quote` before mining.
async fn verify_clear_exit(client: &mut impl GhostClient, candidates: &[Value]) -> Result<bool> {
    if candidates.is_empty() {
        return Ok(true);
    }
    for cand in candidates {
        let min_arrival = cand["min_arrival"].as_f64().unwrap_or(0.99);
        let max_spread = cand["max_spread_m"].as_f64().unwrap_or(500_000.0);
        let target_id = cand["target_id"]
            .as_u64()
            .or_else(|| cand["target_id"].as_str().and_then(|s| s.parse().ok()));
        let (req, is_hop) = if let Some(id) = target_id {
            (json!({"target_id": id}), false)
        } else if let Some(pt) = parse_vec3(&cand["point"]) {
            let mut obj = json!({"target_id": 0, "x": pt[0], "y": pt[1], "z": pt[2]});
            if let Some(d) = cand["distance"].as_f64().filter(|d| *d > 0.0) {
                obj["distance"] = json!(d);
            }
            (obj, true)
        } else {
            continue;
        };
        if let Ok(q) = client.call("get_cast_quote", req).await
            && let Some(parsed) = ghost_world::cast::parse_cast_quote(&q)
        {
            let verdict = if is_hop {
                ghost_world::cast::evaluate_hop_quote(&parsed, min_arrival, false)
            } else {
                ghost_world::cast::evaluate_cast_quote(&parsed, min_arrival)
            };
            if verdict == ghost_world::cast::CastQuoteVerdict::Ready
                && parsed.landing_spread_m <= max_spread
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Parameters for a multi-rock stock/yield harvest step.
pub struct HarvestParams<'a> {
    pub kind: &'a str,
    pub target: Option<&'a Target>,
    pub stock: f64,
    pub yields: &'a BTreeMap<String, f64>,
    pub max_cuts: Option<usize>,
    pub cut_s: Option<u64>,
    pub max_rock_s: Option<u64>,
    pub only_wanted: bool,
    pub require_clear_exit: Option<&'a [Value]>,
}

/// Flies toward `ball_id` and waits until the ship is within `arrive_range_m` (or comes to rest),
/// checking in-flight safety and renewing the lease on every poll so `start_mining` and `take`
/// never fire prematurely from out of range.
async fn approach_object_for_harvest(
    client: &mut impl GhostClient,
    ball_id: &str,
    fly_gap_m: f64,
    arrive_range_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    client
        .call(
            "fly_to",
            json!({"ball_id": ball_id, "distance": fly_gap_m, "go_around": true}),
        )
        .await
        .context("fly_to harvest object failed")?;

    let max_polls = ctx.options.max_flight_polls.max(1);
    for _ in 0..max_polls {
        if let Some((is_stop, reason)) = crate::runner::check_stop_or_combat_signal(ctx.options) {
            let _ = client.call("stop", json!({})).await;
            if is_stop {
                bail!("harvest approach stopped cleanly: {reason}");
            }
            let snap = read_safety_snapshot(client, &ctx.options.limits).await?;
            return Err(handle_inflight_abort(
                client,
                &snap,
                "aborted while approaching harvest target",
                &[reason],
                ctx.options,
            )
            .await);
        }
        let _ = client.wait_event(&["came_to_rest"], ctx.options.poll_interval).await;
        ctx.lease.tick(client).await;

        let mut snap = read_safety_snapshot(client, &ctx.options.limits).await?;
        if ctx.options.limits.parked_ok
            && snap.nearby_players.iter().any(|p| !p.speed_known)
        {
            let sample_wait = if ctx.options.poll_interval.is_zero() {
                Duration::ZERO
            } else {
                Duration::from_secs(2)
            };
            verify_unknown_player_speeds(
                client,
                &mut snap,
                &mut ctx.observed_ship_samples,
                sample_wait,
            )
            .await;
            ctx.lease.tick(client).await;
        }
        if let SafetyVerdict::Refuse(reasons) =
            evaluate_inflight(&snap, ctx.baseline_hull_damage, &ctx.options.limits)
        {
            return Err(handle_inflight_abort(
                client,
                &snap,
                "aborted while approaching harvest target",
                &reasons,
                ctx.options,
            )
            .await);
        }

        if let Ok(dir) = client.call("get_direction", json!({"ball_id": ball_id})).await
            && let Some(cur_dist) = dir["distance"]
                .as_f64()
                .or_else(|| dir["centre_distance"].as_f64())
            && cur_dist <= arrive_range_m
        {
            return Ok(());
        }

        let guided_done = client
            .call("get_flight_input", json!({}))
            .await
            .ok()
            .is_some_and(|fi| fi["guided"]["flight"].is_null());
        if guided_done && snap.speed <= 2.0 {
            return Ok(());
        }
    }
    Ok(())
}

/// Waits for tractor-pulled `take` pieces to disappear from `list_nearby` (enter cargo) so
/// `cargo_yield_worth` reads the real haul and the ship never casts away mid-pull.
async fn wait_for_taken_pieces(
    client: &mut impl GhostClient,
    taken_ids: &[String],
    max_wait_s: u64,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let wait_step = ctx.options.poll_interval.min(std::time::Duration::from_secs(2));
    let max_polls = ((max_wait_s / 2).max(1) as usize).min(ctx.options.max_flight_polls.max(1));
    let started = std::time::Instant::now();
    let deadline = std::time::Duration::from_secs(max_wait_s.max(1));

    for _ in 0..max_polls {
        if let Some((is_stop, reason)) = crate::runner::check_stop_or_combat_signal(ctx.options) {
            if is_stop {
                bail!("harvest take wait stopped cleanly: {reason}");
            }
            let snap = read_safety_snapshot(client, &ctx.options.limits).await?;
            return Err(handle_inflight_abort(
                client,
                &snap,
                "aborted while collecting tractor-pulled pieces",
                &[reason],
                ctx.options,
            )
            .await);
        }
        ctx.lease.tick(client).await;

        let still_in_space = client
            .call(
                "list_nearby",
                json!({"distance": 4_000.0, "skip_category_ids": [2]}),
            )
            .await
            .ok()
            .is_some_and(|nearby| {
                nearby["objects"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|o| {
                        o["ball_id"]
                            .as_str()
                            .map(str::to_owned)
                            .or_else(|| o["ball_id"].as_u64().map(|n| n.to_string()))
                    })
                    .any(|id| taken_ids.iter().any(|wanted| wanted == &id))
            });
        if !still_in_space || started.elapsed() >= deadline {
            break;
        }

        let _ = client.wait_event(&["object_removed"], wait_step).await;
        ctx.lease.tick(client).await;

        let snap = read_safety_snapshot(client, &ctx.options.limits).await?;
        if let SafetyVerdict::Refuse(reasons) =
            evaluate_inflight(&snap, ctx.baseline_hull_damage, &ctx.options.limits)
        {
            return Err(handle_inflight_abort(
                client,
                &snap,
                "aborted while collecting tractor-pulled pieces",
                &reasons,
                ctx.options,
            )
            .await);
        }
    }
    Ok(())
}

/// Executes `Step::Harvest`: checks lens & optional clear exit, approaches rocks into laser range,
/// certifies beam corridor through `ghost_world::safety_filter`, cuts rocks across up to
/// `max_cuts` / `ROUND_CUTS` until `stock` is reached or `max_rock_s` expires, and approaches/takes
/// dropped ore pieces.
pub async fn execute_harvest(
    client: &mut impl GhostClient,
    params: &HarvestParams<'_>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    if let Some(cands) = params.require_clear_exit
        && !verify_clear_exit(client, cands).await?
    {
        return Ok(json!({
            "kind": params.kind,
            "aborted_no_clear_exit": true,
            "cuts": 0,
            "gained_stock": 0.0,
        }));
    }

    let laser = resolve_mining_module(client).await?;
    require_lens(client, &laser.module_id).await?;
    let (laser_count, laser_module_types, lens_name, lens_health) =
        read_mining_fit_info(client, &laser.module_id, &laser.type_name).await;

    let explicit_ball_id = if let Some(t) = params.target {
        Some(resolve_target(client, t).await?.ball_id)
    } else {
        None
    };

    let started = Instant::now();
    let before = cargo_yield_worth(client, params.yields).await.unwrap_or(0.0);
    let mut gained = 0.0;
    let mut cuts = 0usize;
    let mut pieces_taken = 0usize;
    let mut by_products = false;
    let mut spent: HashSet<String> = HashSet::new();
    let mut last_ball_id = String::new();
    let cut_duration = params.cut_s.unwrap_or(DEFAULT_CUT_S).max(1);

    let mut empty_nearby_retries = 0u32;
    while another_cut_with_cap(cuts, gained, by_products, params.max_cuts) {
        if let Some(limit_s) = params.max_rock_s
            && started.elapsed() >= Duration::from_secs(limit_s)
        {
            break;
        }
        let nearby = client
            .call(
                "list_nearby",
                json!({"distance": 300_000.0, "skip_category_ids": [2]}),
            )
            .await?;
        let mut pick = find_harvest_target(&nearby, params.kind, explicit_ball_id.as_deref(), &spent);
        if pick.is_none()
            && let Ok(overview) = client.call("list_overview", json!({})).await
        {
            pick = find_harvest_target(&overview, params.kind, explicit_ball_id.as_deref(), &spent);
        }
        let Some(target_obj) = pick else {
            // Immediately after landing from a cast, grid objects can take a few seconds to load.
            if cuts == 0 && empty_nearby_retries < 3 {
                empty_nearby_retries += 1;
                if let Some((is_stop, reason)) =
                    crate::runner::check_stop_or_combat_signal(ctx.options)
                {
                    if is_stop {
                        bail!("harvest stopped cleanly: {reason}");
                    }
                    let snap = read_safety_snapshot(client, &ctx.options.limits).await?;
                    return Err(handle_inflight_abort(
                        client,
                        &snap,
                        "aborted while waiting for harvest grid",
                        &[reason],
                        ctx.options,
                    )
                    .await);
                }
                let _ = client
                    .wait_event(&["object_added"], ctx.options.poll_interval)
                    .await;
                ctx.lease.tick(client).await;
                continue;
            }
            break;
        };
        let ball_id = target_obj["ball_id"]
            .as_str()
            .map(str::to_owned)
            .or_else(|| target_obj["ball_id"].as_u64().map(|n| n.to_string()))
            .context("harvest target missing ball_id")?;
        last_ball_id = ball_id.clone();

        let dist = target_obj["distance"].as_f64().unwrap_or(0.0);
        let is_debris = target_obj["group_name"] == "Cuttable Container Debris";
        let arrive_range = if is_debris { 250.0 } else { 2_500.0 };
        let fly_gap = if is_debris { 180.0 } else { 1_500.0 };
        if dist > arrive_range {
            approach_object_for_harvest(client, &ball_id, fly_gap, arrive_range, ctx).await?;
        }

        let mut snap = read_safety_snapshot(client, &ctx.options.limits).await?;
        if ctx.options.limits.parked_ok
            && snap.nearby_players.iter().any(|p| !p.speed_known)
        {
            let sample_wait = if ctx.options.poll_interval.is_zero() {
                Duration::ZERO
            } else {
                Duration::from_secs(2)
            };
            verify_unknown_player_speeds(
                client,
                &mut snap,
                &mut ctx.observed_ship_samples,
                sample_wait,
            )
            .await;
            ctx.lease.tick(client).await;
        }
        if let SafetyVerdict::Refuse(reasons) =
            evaluate_inflight(&snap, ctx.baseline_hull_damage, &ctx.options.limits)
        {
            return Err(handle_inflight_abort(
                client,
                &snap,
                "aborted before harvest cut",
                &reasons,
                ctx.options,
            )
            .await);
        }
        let target_pos = if let (Some(ship_pos), Ok(dir)) = (
            snap.position,
            client
                .call("get_direction", json!({"ball_id": ball_id}))
                .await,
        ) {
            parse_vec3(&dir["direction"]).map(|d| {
                add(
                    ship_pos,
                    scale(d, dir["centre_distance"].as_f64().unwrap_or(dist)),
                )
            })
        } else {
            None
        };
        ensure_certified(
            "harvest",
            certify_start_mining_live(
                client,
                &snap,
                &ball_id,
                target_pos,
                &ctx.options.avoid_zones,
            )
            .await,
        )?;

        let rock_type = target_obj["type_name"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(params.kind)
            .to_owned();
        let cargo_before_cut = if ctx.options.log.is_some() {
            Some(cargo_item_totals(client).await)
        } else {
            None
        };
        let beam_started = Instant::now();
        let mut started_cut = false;
        let mut last_mine_err: Option<anyhow::Error> = None;
        for attempt in 0..4 {
            match client
                .call(
                    "start_mining",
                    json!({"module_id": laser.module_id, "ball_id": ball_id}),
                )
                .await
            {
                Ok(_) => {
                    started_cut = true;
                    break;
                }
                Err(err) => {
                    let msg = format!("{err:#}").to_ascii_lowercase();
                    let retryable = msg.contains("cooldown")
                        || msg.contains("active")
                        || msg.contains("cannot activate")
                        || msg.contains("cannotactivate");
                    if retryable && attempt < 3 {
                        if msg.contains("active") {
                            let _ = client
                                .call("stop_mining", json!({"module_id": laser.module_id}))
                                .await;
                        }
                        if let Some((is_stop, reason)) =
                            crate::runner::check_stop_or_combat_signal(ctx.options)
                        {
                            if is_stop {
                                bail!("harvest stopped cleanly: {reason}");
                            }
                            let poll_snap =
                                read_safety_snapshot(client, &ctx.options.limits).await?;
                            return Err(handle_inflight_abort(
                                client,
                                &poll_snap,
                                "aborted while waiting for mining module cooldown",
                                &[reason],
                                ctx.options,
                            )
                            .await);
                        }
                        let wait = ctx
                            .options
                            .poll_interval
                            .min(Duration::from_secs(3));
                        let _ = client.wait_event(&[], wait).await;
                        ctx.lease.tick(client).await;
                        last_mine_err = Some(err);
                        continue;
                    }
                    return Err(err).context("start_mining failed");
                }
            }
        }
        if !started_cut {
            return Err(last_mine_err.unwrap_or_else(|| anyhow::anyhow!("start_mining failed")))
                .context("start_mining failed");
        }
        cuts += 1;

        let ticks = (cut_duration / 2).clamp(1, ctx.options.max_flight_polls.max(1) as u64);
        for _ in 0..ticks {
            if let Some((is_stop, reason)) = crate::runner::check_stop_or_combat_signal(ctx.options)
            {
                let _ = client
                    .call("stop_mining", json!({"module_id": laser.module_id}))
                    .await;
                if is_stop {
                    bail!("harvest stopped cleanly: {reason}");
                }
                let poll_snap = read_safety_snapshot(client, &ctx.options.limits).await?;
                return Err(handle_inflight_abort(
                    client,
                    &poll_snap,
                    "aborted during harvest by Pipe 1 combat signal",
                    &[reason],
                    ctx.options,
                )
                .await);
            }
            let _ = client.wait_event(&[], ctx.options.poll_interval).await;
            ctx.lease.tick(client).await;
            let mut poll_snap = read_safety_snapshot(client, &ctx.options.limits).await?;
            if ctx.options.limits.parked_ok
                && poll_snap.nearby_players.iter().any(|p| !p.speed_known)
            {
                let sample_wait = if ctx.options.poll_interval.is_zero() {
                    Duration::ZERO
                } else {
                    Duration::from_secs(2)
                };
                verify_unknown_player_speeds(
                    client,
                    &mut poll_snap,
                    &mut ctx.observed_ship_samples,
                    sample_wait,
                )
                .await;
                ctx.lease.tick(client).await;
            }
            if let SafetyVerdict::Refuse(reasons) =
                evaluate_inflight(&poll_snap, ctx.baseline_hull_damage, &ctx.options.limits)
            {
                let _ = client
                    .call("stop_mining", json!({"module_id": laser.module_id}))
                    .await;
                return Err(handle_inflight_abort(
                    client,
                    &poll_snap,
                    "aborted during harvest",
                    &reasons,
                    ctx.options,
                )
                .await);
            }
        }
        let _ = client
            .call("stop_mining", json!({"module_id": laser.module_id}))
            .await;
        let beam_seconds = beam_started.elapsed().as_secs_f64();

        // Collect dropped pieces around the rock.
        let mut taken_ids: Vec<String> = Vec::new();
        if let Ok(after_nearby) = client
            .call(
                "list_nearby",
                json!({"distance": 4_000.0, "skip_category_ids": [2]}),
            )
            .await
        {
            for obj in after_nearby["objects"].as_array().into_iter().flatten() {
                let ty = obj["type_name"].as_str().unwrap_or("");
                let grp = obj["group_name"].as_str().unwrap_or("");
                let wanted = params.yields.contains_key(ty);
                let is_piece = wanted
                    || (!params.only_wanted
                        && (grp.contains("Ore")
                            || grp.contains("Piece")
                            || grp.contains("Mineral")));
                if !is_piece {
                    continue;
                }
                let Some(pid) = obj["ball_id"]
                    .as_str()
                    .map(str::to_owned)
                    .or_else(|| obj["ball_id"].as_u64().map(|n| n.to_string()))
                else {
                    continue;
                };
                if pid == ball_id {
                    continue;
                }
                let piece_dist = obj["distance"].as_f64().unwrap_or(0.0);
                if piece_dist > 2_400.0 {
                    approach_object_for_harvest(client, &pid, 1_800.0, 2_400.0, ctx).await?;
                }
                if client.call("take", json!({"ball_id": pid})).await.is_ok() {
                    pieces_taken += 1;
                    taken_ids.push(pid);
                }
            }
        }
        let cut_pieces = taken_ids.len();
        if !taken_ids.is_empty() {
            let max_take_wait_s = params.max_rock_s.unwrap_or(25).min(25);
            wait_for_taken_pieces(client, &taken_ids, max_take_wait_s, ctx).await?;
        }
        if let (Some(sink), Some(before_map)) = (&ctx.options.log, cargo_before_cut) {
            let after_map = cargo_item_totals(client).await;
            let mut ore_extracted: Vec<Value> = Vec::new();
            let mut ore_names: Vec<String> = Vec::new();
            let mut total_vol_m3 = 0.0;
            let mut total_kg = 0.0;
            let mut total_units = 0.0;
            for (name, (after_qty, after_vol, unit)) in &after_map {
                let (before_qty, before_vol) = before_map
                    .get(name)
                    .map(|(q, v, _)| (*q, *v))
                    .unwrap_or((0.0, 0.0));
                let d_qty = (after_qty - before_qty).max(0.0);
                let d_vol = (after_vol - before_vol).max(0.0);
                if d_qty > 1e-6 || d_vol > 1e-6 {
                    let is_kg = unit.eq_ignore_ascii_case("kg");
                    if is_kg {
                        total_kg += d_qty;
                    } else {
                        total_units += d_qty;
                    }
                    total_vol_m3 += d_vol;
                    ore_names.push(name.clone());
                    ore_extracted.push(json!({
                        "ore_type": name,
                        "kg": if is_kg { d_qty } else { 0.0 },
                        "units": if is_kg { 0.0 } else { d_qty },
                        "volume_m3": d_vol,
                        "unit": unit,
                    }));
                }
            }
            sink.write(
                "decision",
                "mining_cycle",
                json!({
                    "cut_index": cuts,
                    "rock_type": rock_type,
                    "rock_ball_id": ball_id,
                    "ore_type": if ore_names.is_empty() { None } else { Some(ore_names.join(",")) },
                    "ore_extracted": ore_extracted,
                    "total_volume_m3": total_vol_m3,
                    "total_kg": total_kg,
                    "total_units": total_units,
                    "laser_count": laser_count,
                    "laser_module_types": laser_module_types,
                    "lens": lens_name,
                    "lens_health": lens_health,
                    "beam_seconds": beam_seconds,
                    "pieces_taken": cut_pieces,
                }),
            );
        }
        by_products |= cut_pieces > 0;
        let now_worth = cargo_yield_worth(client, params.yields)
            .await
            .unwrap_or(before);
        gained = (now_worth - before).max(0.0);
        if gained >= params.stock {
            break;
        }
        if is_debris || cut_pieces == 0 {
            spent.insert(ball_id);
        }
    }

    if cuts == 0 && gained == 0.0 {
        bail!(
            "no harvestable \"{}\" targets found nearby (0 cuts, 0 stock gained)",
            params.kind
        );
    }
    if params.stock > 0.0 && !params.yields.is_empty() && gained <= 0.0 {
        bail!(
            "harvest of \"{}\" yielded 0 wanted stock after {cuts} cut(s) (target {:.1})",
            params.kind,
            params.stock
        );
    }

    Ok(json!({
        "kind": params.kind,
        "target_ball_id": last_ball_id,
        "laser_module_id": laser.module_id,
        "cuts": cuts,
        "pieces_taken": pieces_taken,
        "gained_stock": gained,
        "target_stock": params.stock,
    }))
}

async fn count_crude_matter(client: &mut impl GhostClient) -> Result<f64> {
    let cargo = client.call("list_cargo", json!({})).await?;
    let total: f64 = cargo["items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|i| {
            i["type_name"]
                .as_str()
                .is_some_and(|n| n.eq_ignore_ascii_case("Crude Matter"))
        })
        .map(|i| i["quantity"].as_f64().unwrap_or(0.0))
        .sum();
    Ok(total)
}

fn is_cannot_activate(reason: &str) -> bool {
    reason.contains("CannotActivate") || reason.contains("cannot activate")
}

fn is_too_hot(reason: &str) -> bool {
    reason.contains("TooHot") || reason.contains("too hot") || reason.contains("overheat")
}

fn beam_is_firing(beam: &Value) -> bool {
    beam["firing"].as_bool() == Some(true)
        || beam["active"].as_bool() == Some(true)
        || beam["state"].as_str() == Some("firing")
}

/// Executes `Step::Extract`: runs the fitted Crude Matter Extractor against the nearest Fault
/// (preferring Fault before Crude Rift within extractor range), retrying `CannotActivate` and
/// `TooHot` cooldowns until `want` Crude Matter is collected or `seconds` elapse, then casts
/// away (`return_to` / `cast_to` / `cast_target_id` or 300 Gm cold open space) unless
/// `cast_away == Some(false)`.
#[allow(clippy::too_many_arguments)]
pub async fn execute_extract(
    client: &mut impl GhostClient,
    want: Option<f64>,
    seconds: Option<u64>,
    return_to: Option<[f64; 3]>,
    cast_to: Option<[f64; 3]>,
    cast_target_id: Option<u64>,
    cast_away: Option<bool>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let modules = client.call("list_modules", json!({})).await?;
    let extractor = modules["modules"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|m| m["type_name"] == "Crude Matter Extractor")
        .and_then(|m| m.get("module_id").cloned())
        .context("extract requires a fitted Crude Matter Extractor")?;

    let initial_beam = client
        .call("get_beam_state", json!({"module_id": extractor}))
        .await
        .unwrap_or_default();
    let range_m = initial_beam["range"]
        .as_f64()
        .filter(|r| *r > 1_000.0)
        .unwrap_or(EXTRACTOR_RANGE_M);

    let nearby = client
        .call("list_nearby", json!({"distance": 2.0 * range_m}))
        .await?;
    let objects = || nearby["objects"].as_array().into_iter().flatten();
    let target = objects()
        .find(|o| {
            o["type_name"]
                .as_str()
                .is_some_and(|n| n.contains("Fault"))
                && o["distance"].as_f64().is_some_and(|m| m < range_m)
        })
        .or_else(|| {
            objects().find(|o| {
                o["group_name"] == "Crude Rift"
                    && o["distance"].as_f64().is_some_and(|m| m < range_m)
            })
        })
        .and_then(|o| o.get("ball_id").cloned())
        .context("no Fault or Crude Rift within extractor range")?;

    let _ = client.call("get_direction", json!({"ball_id": target})).await;

    let max_polls = ctx.options.max_flight_polls.clamp(1, 120);
    let max_s = seconds.unwrap_or(if want.is_some() { 600 } else { 60 });
    let deadline = Instant::now() + Duration::from_secs(max_s.max(1));
    let mut crude = count_crude_matter(client).await.unwrap_or(0.0);
    let mut bursts = 0u32;
    let mut retries = 0u32;

    for _ in 0..max_polls {
        if Instant::now() >= deadline || want.is_some_and(|w| crude >= w) {
            break;
        }
        let snap = read_safety_snapshot(client, &ctx.options.limits).await?;
        if let SafetyVerdict::Refuse(reasons) =
            evaluate_inflight(&snap, ctx.baseline_hull_damage, &ctx.options.limits)
        {
            let _ = client
                .call("stop_mining", json!({"module_id": extractor}))
                .await;
            return Err(handle_inflight_abort(
                client,
                &snap,
                "aborted during extract",
                &reasons,
                ctx.options,
            )
            .await);
        }

        match client
            .call(
                "start_mining",
                json!({"module_id": extractor, "ball_id": target}),
            )
            .await
        {
            Ok(_) => {
                bursts += 1;
                let _ = client
                    .wait_event(&["beam_failed", "beam_hit_changed"], ctx.options.poll_interval)
                    .await;
                ctx.lease.tick(client).await;
                let beam = client
                    .call("get_beam_state", json!({"module_id": extractor}))
                    .await
                    .unwrap_or_default();
                crude = count_crude_matter(client).await.unwrap_or(crude);
                if want.is_some_and(|w| crude >= w) {
                    if beam_is_firing(&beam) {
                        let _ = client
                            .call("stop_mining", json!({"module_id": extractor}))
                            .await;
                    }
                    break;
                }
                if !beam_is_firing(&beam) && want.is_none() {
                    break;
                }
            }
            Err(err) => {
                let text = format!("{err:#}");
                if (is_cannot_activate(&text) || is_too_hot(&text)) && retries < 24 {
                    retries += 1;
                    let _ = client.wait_event(&[], ctx.options.poll_interval).await;
                    ctx.lease.tick(client).await;
                    crude = count_crude_matter(client).await.unwrap_or(crude);
                    continue;
                }
                return Err(err);
            }
        }
    }

    let mut cast_escaped = false;
    if cast_away != Some(false) {
        if let Some(tid) = cast_target_id {
            crate::runner::execute_cast_escape_sequence(
                client,
                json!({"target_id": tid, "align": true}),
                &format!("rift_extract:target_id:{tid}"),
                ctx.options,
            )
            .await?;
            cast_escaped = true;
        } else if let Some(pt) = return_to.or(cast_to) {
            let here = read_safety_snapshot(client, &ctx.options.limits)
                .await
                .ok()
                .and_then(|s| s.position)
                .unwrap_or([0.0; 3]);
            let dist = ghost_world::shapes::norm(ghost_world::shapes::sub(pt, here));
            crate::runner::execute_cast_escape_sequence(
                client,
                json!({"target_id": 0, "x": pt[0], "y": pt[1], "z": pt[2], "distance": dist, "align": true}),
                "rift_extract:point",
                ctx.options,
            )
            .await?;
            cast_escaped = true;
        } else if cast_out_cold_space(client, ctx).await.is_ok() {
            cast_escaped = true;
        }
    }

    Ok(json!({
        "target_ball_id": target,
        "bursts": bursts,
        "retries": retries,
        "crude_matter": crude,
        "cast_escaped": cast_escaped,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::RunOptions;
    use gmind_client::MockClient;

    fn fast_opts() -> RunOptions {
        RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        }
    }

    fn seed_clean(client: &mut MockClient) {
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": [0.0, 0.0, 0.0]}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 200.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
    }

    #[tokio::test]
    async fn harvest_multi_cut_reaches_stock_and_checks_lens() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        client.set_default(
            "list_modules",
            json!({"modules": [{"module_id": "laser-1", "type_name": "Cutting Laser", "online": true}]}),
        );
        client.set_default(
            "list_charges",
            json!({"loaded": {"type_name": "M-Lens"}, "available": []}),
        );
        client.set_default(
            "list_nearby",
            json!({
                "objects": [
                    {"ball_id": "rock-1", "type_name": "Pitch", "category_name": "Asteroid", "distance": 500.0},
                    {"ball_id": "piece-1", "type_name": "Inkstone", "group_name": "Ore", "distance": 100.0}
                ]
            }),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 600.0, "distance": 500.0}),
        );
        client.set_default("start_mining", json!({"ok": true}));
        client.set_default("stop_mining", json!({"ok": true}));
        client.set_default("take", json!({"ok": true}));
        client.push_reply("list_cargo", json!({"items": []}));
        client.set_default(
            "list_cargo",
            json!({"items": [{"type_name": "Inkstone", "quantity": 10.0}]}),
        );

        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let mut yields = BTreeMap::new();
        yields.insert("Inkstone".into(), 10.0);
        let out = execute_harvest(
            &mut client,
            &HarvestParams {
                kind: "Pitch",
                target: None,
                stock: 50.0,
                yields: &yields,
                max_cuts: Some(2),
                cut_s: Some(2),
                max_rock_s: None,
                only_wanted: true,
                require_clear_exit: None,
            },
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(out["cuts"], json!(1));
        assert_eq!(out["gained_stock"], json!(100.0));
        assert!(client.history().iter().any(|c| c.command == "list_charges"));
    }

    #[tokio::test]
    async fn harvest_waits_for_rock_approach_and_approaches_distant_ore_before_take() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        client.set_default(
            "list_modules",
            json!({"modules": [{"module_id": 7, "type_name": "Cutting Laser", "online": true}]}),
        );
        client.set_default(
            "list_charges",
            json!({"loaded": {"type_name": "M-Lens"}, "available": []}),
        );
        client.set_default("get_flight_input", json!({"guided": {"flight": {"state": "flying"}}}));
        client.push_reply(
            "list_nearby",
            json!({
                "objects": [
                    {"ball_id": "rock-far", "type_name": "Grist", "category_name": "Asteroid", "distance": 12_000.0}
                ]
            }),
        );
        client.set_default(
            "list_nearby",
            json!({
                "objects": [
                    {"ball_id": "rock-far", "type_name": "Grist", "category_name": "Asteroid", "distance": 1_800.0},
                    {"ball_id": "ore-far", "type_name": "Grist Ore", "group_name": "Ore", "distance": 3_200.0}
                ]
            }),
        );
        // Poll 1: still 8 km out -> must keep waiting; Poll 2: 2.1 km -> in laser range!
        client.push_reply(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 8_200.0, "distance": 8_000.0}),
        );
        client.push_reply(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 2_300.0, "distance": 2_100.0}),
        );
        // Pre-mining certification get_direction + ore approach get_direction (1.7 km).
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1_900.0, "distance": 1_700.0}),
        );
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("start_mining", json!({"ok": true}));
        client.set_default("stop_mining", json!({"ok": true}));
        client.set_default("take", json!({"ok": true}));
        client.push_reply("list_cargo", json!({"items": []}));
        client.set_default(
            "list_cargo",
            json!({"items": [{"type_name": "Grist Ore", "quantity": 5.0}]}),
        );

        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let mut yields = BTreeMap::new();
        yields.insert("Grist Ore".into(), 10.0);
        let out = execute_harvest(
            &mut client,
            &HarvestParams {
                kind: "Grist",
                target: None,
                stock: 50.0,
                yields: &yields,
                max_cuts: Some(1),
                cut_s: Some(2),
                max_rock_s: None,
                only_wanted: true,
                require_clear_exit: None,
            },
            &mut ctx,
        )
        .await
        .unwrap();

        assert_eq!(out["cuts"], json!(1));
        assert_eq!(out["pieces_taken"], json!(1));
        let fly_calls: Vec<_> = client.history().iter().filter(|c| c.command == "fly_to").collect();
        assert_eq!(fly_calls.len(), 2, "must fly_to distant rock AND distant dropped ore piece");
        assert_eq!(fly_calls[0].arguments["ball_id"], json!("rock-far"));
        assert_eq!(fly_calls[1].arguments["ball_id"], json!("ore-far"));
        let pos_fly_rock = client
            .history()
            .iter()
            .position(|c| c.command == "fly_to" && c.arguments["ball_id"] == "rock-far")
            .unwrap();
        let pos_mine = client.history().iter().position(|c| c.command == "start_mining").unwrap();
        let pos_fly_ore = client
            .history()
            .iter()
            .position(|c| c.command == "fly_to" && c.arguments["ball_id"] == "ore-far")
            .unwrap();
        let pos_take = client.history().iter().position(|c| c.command == "take").unwrap();
        assert!(pos_fly_rock < pos_mine, "must approach rock before start_mining");
        assert!(pos_fly_ore < pos_take, "must approach distant ore before take");
    }

    #[tokio::test]
    async fn extract_retries_cannot_activate_and_toohot_stops_at_want_and_casts_away() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        client.set_default(
            "list_modules",
            json!({"modules": [{"module_id": "ext-1", "type_name": "Crude Matter Extractor", "online": true}]}),
        );
        client.set_default("get_beam_state", json!({"range": 15_000.0, "firing": false}));
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "fault-1", "type_name": "Rift Fault", "group_name": "Crude Rift", "distance": 5_000.0}]}),
        );
        client.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0], "distance": 5_000.0}));
        client.push_error(
            "start_mining",
            gmind_client::GameError::new(-32000, "CannotActivate", "settling"),
        );
        client.push_error(
            "start_mining",
            gmind_client::GameError::new(-32000, "TooHot", "cooling down"),
        );
        client.set_default("start_mining", json!({"ok": true}));
        client.set_default("stop_mining", json!({"ok": true}));
        client.push_reply("list_cargo", json!({"items": []}));
        client.push_reply("list_cargo", json!({"items": []}));
        client.push_reply("list_cargo", json!({"items": []}));
        client.set_default(
            "list_cargo",
            json!({"items": [{"type_name": "Crude Matter", "quantity": 30.0}]}),
        );
        client.set_default("cast_plot", json!({"ok": true}));
        client.set_default("cast_commit", json!({"ok": true}));
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.001}}),
        );
        client.set_default(
            "get_cast_status",
            json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
        );

        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_extract(
            &mut client,
            Some(30.0),
            Some(600),
            Some([100_000.0, 0.0, 0.0]),
            None,
            None,
            Some(true),
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(out["retries"], json!(2));
        assert_eq!(out["bursts"], json!(1));
        assert_eq!(out["crude_matter"], json!(30.0));
        assert_eq!(out["cast_escaped"], json!(true));
        assert!(client.history().iter().any(|c| c.command == "cast_commit"));
    }

    #[tokio::test]
    async fn harvest_waits_for_tractor_pulled_pieces_to_leave_space_before_counting_cargo() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        client.set_default(
            "list_modules",
            json!({"modules": [{"module_id": "laser-1", "type_name": "Cutting Laser", "online": true}]}),
        );
        client.set_default("list_charges", json!({"loaded": {"type_name": "Lens"}, "available": []}));
        client.set_default("start_mining", json!({"ok": true}));
        client.set_default("stop_mining", json!({"ok": true}));
        client.set_default("take", json!({"ok": true}));

        // 1. Initial rock search -> rock at 1,500 m (already in laser range).
        client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "rock-1", "type_name": "Grist", "group_name": "Asteroid", "distance": 1_500.0}]}),
        );
        // 2. Post-cut nearby -> dropped piece ore-1 at 900 m.
        client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "ore-1", "type_name": "Grist Ore", "group_name": "Ore", "distance": 900.0}]}),
        );
        // 3. First tractor-pull poll -> ore-1 still being pulled in space.
        client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "ore-1", "type_name": "Grist Ore", "group_name": "Ore", "distance": 300.0}]}),
        );
        // 4. Second tractor-pull poll -> ore-1 entered cargo (gone from space).
        client.set_default("list_nearby", json!({"objects": []}));

        client.push_reply("list_cargo", json!({"items": []}));
        client.set_default(
            "list_cargo",
            json!({"items": [{"type_name": "Grist Ore", "quantity": 12.0}]}),
        );

        let mut yields = BTreeMap::new();
        yields.insert("Grist Ore".into(), 10.0);
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_harvest(
            &mut client,
            &HarvestParams {
                target: None,
                kind: "Grist",
                stock: 100.0,
                yields: &yields,
                max_cuts: Some(2),
                cut_s: Some(2),
                max_rock_s: Some(20),
                only_wanted: true,
                require_clear_exit: None,
            },
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(out["pieces_taken"], json!(1));
        assert_eq!(out["gained_stock"], json!(120.0));
        let nearby_calls_after_take = client
            .history()
            .iter()
            .skip_while(|c| c.command != "take")
            .filter(|c| c.command == "list_nearby")
            .count();
        assert_eq!(
            nearby_calls_after_take, 2,
            "must poll list_nearby until tractor-pulled piece disappears from space"
        );
    }

    #[tokio::test]
    async fn harvest_bails_on_zero_rocks_and_retries_start_mining_cooldown() {
        // Case 1: 0 matching rocks -> must bail instead of returning silent Ok(cuts=0).
        let mut empty_client = MockClient::new();
        seed_clean(&mut empty_client);
        empty_client.set_default(
            "list_modules",
            json!({"modules": [{"module_id": "laser-1", "type_name": "Cutting Laser", "online": true}]}),
        );
        empty_client.set_default("list_charges", json!({"loaded": {"type_name": "Lens"}, "available": []}));
        empty_client.set_default("list_nearby", json!({"objects": []}));
        empty_client.set_default("list_overview", json!({"objects": []}));
        empty_client.set_default("list_cargo", json!({"items": []}));
        let mut yields = BTreeMap::new();
        yields.insert("Grist Ore".into(), 10.0);
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_harvest(
            &mut empty_client,
            &HarvestParams {
                target: None,
                kind: "Grist",
                stock: 100.0,
                yields: &yields,
                max_cuts: Some(2),
                cut_s: Some(2),
                max_rock_s: Some(20),
                only_wanted: true,
                require_clear_exit: None,
            },
            &mut ctx,
        )
        .await
        .expect_err("harvest with 0 matching rocks must fail instead of silent Ok");
        assert!(err.to_string().contains("no harvestable"), "{err:#}");

        // Case 2: start_mining hits module cooldown once, retries, and completes cut.
        let mut cd_client = MockClient::new();
        seed_clean(&mut cd_client);
        cd_client.set_default(
            "list_modules",
            json!({"modules": [{"module_id": "laser-1", "type_name": "Cutting Laser", "online": true}]}),
        );
        cd_client.set_default("list_charges", json!({"loaded": {"type_name": "Lens"}, "available": []}));
        cd_client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "rock-1", "type_name": "Grist", "group_name": "Asteroid", "distance": 1_200.0}]}),
        );
        cd_client.set_default("list_nearby", json!({"objects": []}));
        cd_client.push_error(
            "start_mining",
            gmind_client::GameError::new(
                -32000,
                "game_error",
                "No fitted module can mine right now: module 123 cooldown",
            ),
        );
        cd_client.set_default("start_mining", json!({"ok": true}));
        cd_client.set_default("stop_mining", json!({"ok": true}));
        cd_client.push_reply("list_cargo", json!({"items": []}));
        cd_client.set_default(
            "list_cargo",
            json!({"items": [{"type_name": "Grist Ore", "quantity": 15.0}]}),
        );
        let mut ctx2 = ExecContext::new(0.0, &opts);
        let out = execute_harvest(
            &mut cd_client,
            &HarvestParams {
                target: None,
                kind: "Grist",
                stock: 100.0,
                yields: &yields,
                max_cuts: Some(2),
                cut_s: Some(2),
                max_rock_s: Some(20),
                only_wanted: true,
                require_clear_exit: None,
            },
            &mut ctx2,
        )
        .await
        .expect("start_mining cooldown must retry cleanly");
        assert_eq!(out["cuts"], json!(1));
        assert_eq!(
            cd_client
                .history()
                .iter()
                .filter(|c| c.command == "start_mining")
                .count(),
            2
        );
    }

    #[tokio::test]
    async fn harvest_bails_when_cuts_yield_zero_wanted_stock() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        client.set_default(
            "list_modules",
            json!({"modules": [{"module_id": "laser-1", "type_name": "Cutting Laser", "online": true}]}),
        );
        client.set_default("list_charges", json!({"loaded": {"type_name": "Lens"}, "available": []}));
        client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "spar-1", "type_name": "Spar", "group_name": "Asteroid", "distance": 1_200.0}]}),
        );
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "piece-junk", "type_name": "Silicate Dust", "group_name": "Ore", "distance": 900.0}]}),
        );
        client.set_default("list_overview", json!({"objects": []}));
        client.set_default("start_mining", json!({"ok": true}));
        client.set_default("stop_mining", json!({"ok": true}));
        client.set_default("list_cargo", json!({"items": []}));

        let mut yields = BTreeMap::new();
        yields.insert("Clinker".into(), 1.0);
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_harvest(
            &mut client,
            &HarvestParams {
                target: None,
                kind: "Spar",
                stock: 2.0,
                yields: &yields,
                max_cuts: Some(1),
                cut_s: Some(2),
                max_rock_s: Some(20),
                only_wanted: true,
                require_clear_exit: None,
            },
            &mut ctx,
        )
        .await
        .expect_err("harvest with stock > 0 and 0 wanted stock gained must fail");
        assert!(err.to_string().contains("yielded 0 wanted stock"), "{err:#}");
    }
}
