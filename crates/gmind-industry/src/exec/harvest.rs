//! Multi-rock stock/yield mining (`Harvest`) and Crude Rift extraction (`Extract`) executors.
//!
//! Certifies beam corridors via `ghost_world::safety_filter`, checks laser lens availability
//! before mining, tracks cargo yield progress across cuts, and looks out for danger all the while.



pub use gmind_nav::exec::pickup::{
    approach_object_for_harvest, hold_accepts_harvest, is_debris_harvest_kind,
    tell_parked_from_moving,
};

pub use gmind_nav::exec::scan::{check_scan_within, start_scan};
pub use gmind_spec::run_options::RocksSeen;

use crate::exec::{EarlyBeams, ExecContext};
use crate::exec::beam::{LivePickup, Rock, RockCutState, cut_many_with_pickup};
use crate::exec::cast::execute_cast;
use crate::exec::dock::is_full_hold_error;
use crate::exec::escape::{Interrupted, break_off};
use crate::exec::gate::{check_signals, check_step_snapshot, verify_snapshot};
use crate::exec::flight::{break_cloak, is_cloak_refusal};
use crate::exec::nav::{
    NoWay, cast_out_cold_space, check_work_place, fly_into_shade, go_beside,
    travel_point_multihop,
};
use crate::exec::pace::{FIRST_OBJECT, Patience, SOON, up_to, wait_out};
use crate::exec::pickup::{BeatPickup, REACH_M as PICKUP_REACH_M, pick_up_with_beat};
use crate::fuel::tank_fuel_kg;
use crate::guard::HOP_M;
use crate::resolve::{
    ResolvedModule, compute_anti_sun_shade_point, parse_vec3, resolve_mining_modules, resolve_target,
};
use crate::runner::{POINT_GAP_M, RunOptions, on_heap};
use crate::safety::read_safety_snapshot;
use crate::step::{FlightTo, Step, Target};
use anyhow::{Context, Result, bail};
use ghost_world::shapes::{Vec3, add, norm, normalize, parse_id_string, scale, sub};
use gmind_client::GhostClient;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::time::Duration;
use tokio::time::Instant;

/// Default cuts per round before checking cargo/stock.
const ROUND_CUTS: usize = 3;
/// Default beam duration (s) per cut.
const DEFAULT_CUT_S: u64 = 20;
/// Default Crude Matter Extractor range (m).
const EXTRACTOR_RANGE_M: f64 = 15_000.0;
/// Default maximum search/scan range (m) for belt rocks in `Step::Harvest` (500 km; covers
/// real asteroid belt rings whose unresolved signature clusters sit 216-391 km from site landing).
pub const DEFAULT_HARVEST_SEARCH_RANGE_M: f64 = 500_000.0;
/// Maximum `directional_scan` invocations per harvest belt search to bound capacitor/time cost.
const MAX_BELT_SCANS: usize = 8;
/// Maximum `directional_scan` cone angle accepted by Ghost Protocol (degrees).
const MAX_DSCAN_ANGLE_DEG: f64 = ghost_world::MAX_DSCAN_HALF_ANGLE_DEG;

/// How far behind a rock the ship cuts it from.
const ROCK_CLEARANCE_M: f64 = 1_200.0;
/// Longest wait for a scan to end.
const SCAN_LONGEST: Duration = Duration::from_secs(10);
/// How long a laser that the game cannot activate is tried again. For some seconds after a landing it
/// refuses; cuts that began 16 s after one worked.
const CAST_SETTLES: Duration = Duration::from_secs(30);
/// Pause before the next try.
const SETTLE_LOOK: Duration = Duration::from_secs(1);
/// How many of the last seconds of cutting on a rock tell whether it is worth more of them.
const MIN_YIELD_SAMPLE_S: f64 = 60.0;
/// How long a ship that has left its work for raiders waits for them to go, how far from there they have to be then, and
/// how often it sets out for its work at most, unless its mission says otherwise.
pub const RAIDERS_LEAVE_WITHIN_S: f64 = 600.0;
pub const CLEAR_OF_RAIDERS_M: f64 = 100_000.0;
pub const MAX_RETURNS: u32 = 3;
/// How often it looks meanwhile.
const RAIDERS_LOOK: Duration = Duration::from_secs(15);
/// From this far away it relies on seeing raiders who are still there. They were still listed 2,500 km away.
const SEES_RAIDERS_WITHIN_M: f64 = 1.2 * HOP_M;
/// Up to this far it flies back, as after an escape by Leap, because a cast takes about 170 kg of fuel at any distance.
const FLIES_BACK_WITHIN_M: f64 = 100_000.0;
/// Error of a harvest or an extract that does not come back to where it works because of raiders.
pub const RAIDERS_STAY: &str = "raiders keep the ship from its work";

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

fn cargo_item_totals(cargo: &Value) -> BTreeMap<String, (f64, f64, String)> {
    let mut out: BTreeMap<String, (f64, f64, String)> = BTreeMap::new();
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

struct MiningFitInfo {
    laser_count: usize,
    laser_module_types: Vec<String>,
    lens_name: Option<String>,
    lens_health: Option<f64>,
}

async fn read_mining_fit_info(
    client: &mut impl GhostClient,
    primary_laser_id: &Value,
    primary_laser_name: &str,
) -> MiningFitInfo {
    let mut laser_types: Vec<String> = Vec::new();
    if let Ok(mods) = client.call("list_modules", json!({})).await {
        for m in mods["modules"].as_array().into_iter().flatten() {
            let name = m["type_name"].as_str().unwrap_or("");
            let low = name.to_ascii_lowercase();
            let online = m["online"] != false;
            if (low == "cutting laser"
                || low.contains("mining laser")
                || low.contains("crude matter extractor"))
                && online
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
    MiningFitInfo {
        laser_count,
        laser_module_types: laser_types,
        lens_name: lens,
        lens_health,
    }
}

/// Minimum loaded lens health (0..1) before swapping in a spare lens from cargo.
pub const LENS_SWAP_HEALTH: f64 = 0.10;
/// Wait after `load_charge` before believing `list_charges` (Cutting Laser reloadTime is 1,000 ms;
/// querying earlier can see `loaded: null`, a pending load with `health: null`, or the old slot).
const LENS_RELOAD_SETTLE: Duration = Duration::from_millis(1_500);
/// Maximum wall time after settle to poll `list_charges` for a numeric loaded lens health.
const LENS_RELOAD_WAIT: Duration = Duration::from_secs(4);
const LENS_RELOAD_POLL: Duration = Duration::from_millis(250);
const LENS_RELOAD_MAX_POLLS: usize = 20;
/// Maximum distance (m) for reeling already-loose ore within `take` reach (2.5 km limit minus drift margin).
const LOOSE_ORE_REACH_M: f64 = 2_400.0;

fn pick_spare_charge(charges: &Value, preferred_name: Option<&str>) -> Option<(u64, String)> {
    let available = charges["available"].as_array()?;
    let parse_item = |entry: &Value| -> Option<(u64, String)> {
        let qty = entry["quantity"].as_u64().or_else(|| entry["count"].as_u64());
        if qty.is_some_and(|c| c == 0) {
            return None;
        }
        // Cargo charges normally report health: null; skip only if an explicit worn health is present.
        if entry["health"]
            .as_f64()
            .is_some_and(|h| h.is_finite() && h < LENS_SWAP_HEALTH)
        {
            return None;
        }
        let type_id = entry["type_id"]
            .as_u64()
            .or_else(|| entry["type_id"].as_str()?.parse().ok())
            .filter(|&id| id > 0)?;
        let name = entry["type_name"]
            .as_str()
            .or_else(|| entry["name"].as_str())
            .unwrap_or("Lens")
            .to_owned();
        Some((type_id, name))
    };
    if let Some(want) = preferred_name
        && let Some(found) = available
            .iter()
            .filter_map(parse_item)
            .find(|(_, name)| name.eq_ignore_ascii_case(want))
    {
        return Some(found);
    }
    available.iter().find_map(parse_item)
}

/// Swaps a worn (`health < LENS_SWAP_HEALTH`) or empty mining laser's charge with a spare from
/// cargo via `load_charge`, then re-reads `list_charges` (waiting briefly while a `pending: true`
/// reload finishes) to report the real loaded lens health. When the newly loaded lens is also below
/// `LENS_SWAP_HEALTH`, keeps it, logs `harvest_lens_low`, and records the laser in `no_spare_swap`
/// so two worn lenses are never swapped back and forth in the same harvest.
async fn maybe_swap_worn_lens(
    client: &mut impl GhostClient,
    module_id: &Value,
    charges: &Value,
    no_spare_swap: &mut HashSet<String>,
    low_lens_warned: &mut HashSet<String>,
    options: Option<&crate::runner::RunOptions>,
) -> Option<(Option<String>, Option<f64>)> {
    let loaded = has_loaded_lens(charges).then(|| &charges["loaded"]);
    let loaded_name = loaded
        .and_then(|l| l["type_name"].as_str().or_else(|| l["name"].as_str()))
        .map(str::to_owned);
    let loaded_health = loaded.and_then(|l| l["health"].as_f64()).filter(|h| h.is_finite());
    let module_key = module_id.to_string();
    let needs_swap = if loaded.is_none() {
        true
    } else if loaded_health.is_some_and(|h| h < LENS_SWAP_HEALTH) {
        !no_spare_swap.contains(&module_key)
    } else {
        false
    };
    if !needs_swap {
        return None;
    }
    let (type_id, spare_name) = pick_spare_charge(charges, loaded_name.as_deref())?;
    let _load_reply = match client
        .call("load_charge", json!({"module_id": module_id, "type_id": type_id}))
        .await
    {
        Ok(reply) => reply,
        Err(err) => {
            if let Some(opts) = options {
                opts.log_decision(
                    "harvest_lens_swap_failed",
                    json!({
                        "module_id": module_id,
                        "previous_lens": loaded_name,
                        "previous_health": loaded_health,
                        "charge_type": spare_name,
                        "type_id": type_id,
                        "error": format!("{err:#}"),
                    }),
                );
            }
            return None;
        }
    };

    let poll = options.map_or(LENS_RELOAD_POLL, |o| o.poll_interval);
    let settle_wait = up_to(LENS_RELOAD_SETTLE, poll);
    let step_wait = up_to(LENS_RELOAD_POLL, poll);
    if !settle_wait.is_zero() {
        tokio::time::sleep(settle_wait).await;
    }
    let deadline = Instant::now() + LENS_RELOAD_WAIT;
    let mut observed: Option<(Option<String>, Option<f64>)> = None;
    let mut last_loaded_name: Option<String> = None;
    let mut saw_loaded_obj = false;
    let mut saw_list_charges = false;
    let mut worn_confirmations = 0usize;
    let need_worn_confirmations = if loaded_health.is_some_and(|h| h < LENS_SWAP_HEALTH) {
        2
    } else {
        1
    };
    for _ in 0..LENS_RELOAD_MAX_POLLS {
        match client
            .call("list_charges", json!({"module_id": module_id}))
            .await
        {
            Ok(after) if after.as_object().is_some_and(|m| !m.is_empty()) => {
                saw_list_charges = true;
                if let Some(obj) = has_loaded_lens(&after).then(|| &after["loaded"]) {
                    saw_loaded_obj = true;
                    let name = obj["type_name"]
                        .as_str()
                        .or_else(|| obj["name"].as_str())
                        .map(str::to_owned);
                    last_loaded_name = name.clone().or(last_loaded_name);
                    if let Some(health) = obj["health"].as_f64().filter(|h| h.is_finite()) {
                        if health < LENS_SWAP_HEALTH {
                            worn_confirmations += 1;
                            if worn_confirmations >= need_worn_confirmations {
                                observed = Some((name, Some(health)));
                                break;
                            }
                        } else {
                            observed = Some((name, Some(health)));
                            break;
                        }
                    }
                }
            }
            _ => break,
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        if !step_wait.is_zero() {
            tokio::time::sleep(step_wait.min(left)).await;
        }
    }

    if observed.is_none() && saw_loaded_obj {
        // Reloaded slot reported a lens whose health stayed null until timeout: keep it and bar
        // further swaps in this harvest so unknown health never causes a swap loop.
        observed = Some((last_loaded_name, None));
        no_spare_swap.insert(module_key.clone());
    }

    if observed.is_none() && saw_list_charges {
        if let Some(opts) = options {
            opts.log_decision(
                "harvest_lens_swap_failed",
                json!({
                    "module_id": module_id,
                    "previous_lens": loaded_name,
                    "previous_health": loaded_health,
                    "charge_type": spare_name,
                    "type_id": type_id,
                    "error": "reload did not finish before timeout",
                }),
            );
        }
        return None;
    }

    let (new_name, new_health) = match observed {
        Some((name, health)) => (name.or(Some(spare_name.clone())), health),
        None => {
            no_spare_swap.insert(module_key.clone());
            (Some(spare_name.clone()), None)
        }
    };
    if let Some(opts) = options {
        opts.log_decision(
            "harvest_lens_swapped",
            json!({
                "module_id": module_id,
                "previous_lens": loaded_name,
                "previous_health": loaded_health,
                "charge_type": spare_name,
                "type_id": type_id,
                "new_lens": new_name,
                "new_health": new_health,
            }),
        );
    }
    if let Some(h) = new_health
        && h < LENS_SWAP_HEALTH
    {
        no_spare_swap.insert(module_key.clone());
        if low_lens_warned.insert(module_key)
            && let Some(opts) = options
        {
            opts.log_decision(
                "harvest_lens_low",
                json!({
                    "module_id": module_id,
                    "lens": new_name,
                    "health": h,
                }),
            );
        }
    }
    Some((new_name, new_health))
}

/// Re-checks `list_charges` across active lasers between cuts: swaps worn (`< 10%`) or burned-out
/// lenses when spares exist in cargo, drops depleted lasers with no spare left, logs a one-time
/// low-lens warning when worn without a fresh spare, and refreshes `(lens_name, lens_health)`.
async fn refresh_harvest_lenses(
    client: &mut impl GhostClient,
    laser_ids: &mut Vec<Value>,
    lens_name: &mut Option<String>,
    lens_health: &mut Option<f64>,
    no_spare_swap: &mut HashSet<String>,
    low_lens_warned: &mut HashSet<String>,
    options: &crate::runner::RunOptions,
) -> Result<()> {
    let mut kept = Vec::with_capacity(laser_ids.len());
    let mut primary_info: Option<(Option<String>, Option<f64>)> = None;
    for module_id in laser_ids.iter() {
        match client
            .call("list_charges", json!({"module_id": module_id}))
            .await
        {
            Ok(charges) if charges.as_object().is_some_and(|m| !m.is_empty()) => {
                if let Some(swapped) = maybe_swap_worn_lens(
                    client,
                    module_id,
                    &charges,
                    no_spare_swap,
                    low_lens_warned,
                    Some(options),
                )
                .await
                {
                    if primary_info.is_none() {
                        primary_info = Some(swapped);
                    }
                    kept.push(module_id.clone());
                    continue;
                }
                let loaded = has_loaded_lens(&charges).then(|| &charges["loaded"]);
                if let Some(loaded_obj) = loaded {
                    let name = loaded_obj["type_name"]
                        .as_str()
                        .or_else(|| loaded_obj["name"].as_str())
                        .map(str::to_owned);
                    let health = loaded_obj["health"].as_f64().filter(|h| h.is_finite());
                    if let Some(h) = health
                        && h < LENS_SWAP_HEALTH
                        && low_lens_warned.insert(module_id.to_string())
                    {
                        options.log_decision(
                            "harvest_lens_low",
                            json!({
                                "module_id": module_id,
                                "lens": name,
                                "health": h,
                            }),
                        );
                    }
                    if primary_info.is_none() {
                        primary_info = Some((name, health));
                    }
                    kept.push(module_id.clone());
                } else {
                    options.log_decision(
                        "harvest_laser_depleted",
                        json!({"module_id": module_id}),
                    );
                }
            }
            _ => kept.push(module_id.clone()),
        }
    }
    if kept.is_empty() {
        bail!("Cutting Laser has no loaded lens and no spare lens in cargo");
    }
    *laser_ids = kept;
    if let Some((name, health)) = primary_info {
        *lens_name = name;
        *lens_health = health;
    }
    Ok(())
}

/// Reels in already-floating wanted loose ore within `LOOSE_ORE_REACH_M` (2.4 km) one chunk at a
/// time without moving the ship. Makes zero extra RPC calls when `initial_nearby` has no matching
/// loose pieces in reach.
async fn sweep_nearby_loose_ore(
    client: &mut impl GhostClient,
    initial_nearby: &Value,
    yields: &BTreeMap<String, f64>,
    missed: &mut BTreeMap<String, String>,
    ctx: &mut ExecContext<'_>,
) -> Result<crate::exec::pickup::Pickup> {
    let mut picked = crate::exec::pickup::Pickup::default();
    if yields.is_empty() {
        return Ok(picked);
    }
    let find_best = |listing: &Value, missed: &BTreeMap<String, String>| -> Option<(String, String)> {
        let mut best: Option<(f64, f64, String, String)> = None;
        for object in listing["objects"].as_array().into_iter().flatten() {
            let Some(id) = parse_id_string(&object["ball_id"]) else {
                continue;
            };
            if missed.contains_key(&id) {
                continue;
            }
            let dist = object["distance"].as_f64().unwrap_or(f64::INFINITY);
            if dist > LOOSE_ORE_REACH_M {
                continue;
            }
            let Some(name) = object["type_name"].as_str() else {
                continue;
            };
            let Some(&worth) = yields.get(name) else {
                continue;
            };
            let better = best
                .as_ref()
                .is_none_or(|cur| worth > cur.0 || (worth == cur.0 && dist < cur.1));
            if better {
                best = Some((worth, dist, id, name.to_owned()));
            }
        }
        best.map(|(_, _, id, name)| (id, name))
    };

    let Some(mut next_piece) = find_best(initial_nearby, missed) else {
        return Ok(picked);
    };
    loop {
        let (piece_id, type_name) = next_piece;
        let reeled = crate::exec::pickup::reel_in(client, &piece_id, &type_name, ctx).await?;
        picked.pieces += usize::from(reeled.units > 0.0);
        if let Some(why) = reeled.left {
            if is_full_hold_error(&why) {
                picked.hold_full = Some(why);
                return Ok(picked);
            }
            missed.insert(piece_id, why);
        }
        let Ok(fresh) = client
            .call(
                "list_nearby",
                json!({"distance": LOOSE_ORE_REACH_M + 50.0, "skip_category_ids": [2]}),
            )
            .await
        else {
            return Ok(picked);
        };
        match find_best(&fresh, missed) {
            Some(piece) => next_piece = piece,
            None => return Ok(picked),
        }
    }
}

fn has_loaded_lens(charges: &Value) -> bool {
    charges
        .get("loaded")
        .and_then(Value::as_object)
        .is_some_and(|obj| obj.values().any(|v| !v.is_null()))
}

/// Selects every online Cutting Laser / mining module that has a loaded lens (ordered by highest
/// lens health first). When a loaded lens is worn below [`LENS_SWAP_HEALTH`] (10%) and a spare is
/// in cargo, swaps it via `load_charge` before cutting. When no laser has a loaded lens, falls
/// back to lasers with a spare lens in cargo (loading them) or mock/unsupported `list_charges`
/// replies. Online lasers without a loaded lens are skipped with `harvest_laser_skipped` as long
/// as at least one usable laser remains.
pub async fn select_mining_modules_with_lens(
    client: &mut impl GhostClient,
    options: Option<&crate::runner::RunOptions>,
) -> Result<Vec<ResolvedModule>> {
    let mut no_spare_swap = HashSet::new();
    let mut low_lens_warned = HashSet::new();
    select_mining_modules_with_lens_tracked(
        client,
        options,
        &mut no_spare_swap,
        &mut low_lens_warned,
    )
    .await
}

async fn select_mining_modules_with_lens_tracked(
    client: &mut impl GhostClient,
    options: Option<&crate::runner::RunOptions>,
    no_spare_swap: &mut HashSet<String>,
    low_lens_warned: &mut HashSet<String>,
) -> Result<Vec<ResolvedModule>> {
    let all = resolve_mining_modules(client).await?;
    let has_online = all.iter().any(|m| m.online);
    let candidates: Vec<ResolvedModule> = if has_online {
        all.into_iter().filter(|m| m.online).collect()
    } else {
        all
    };

    struct UsableLaser {
        rank: u8,
        health: f64,
        lens_name: Option<String>,
        charges: Option<Value>,
        module: ResolvedModule,
    }

    // Rank: 0 = loaded lens (prefer higher health), 1 = spare lens available, 2 = mock/unsupported.
    let mut usable: Vec<UsableLaser> = Vec::new();
    let mut skipped: Vec<Value> = Vec::new();

    for laser in candidates {
        match client
            .call("list_charges", json!({"module_id": laser.module_id}))
            .await
        {
            Ok(charges) if charges.as_object().is_some_and(|m| !m.is_empty()) => {
                let loaded = has_loaded_lens(&charges);
                let spare = charges["available"]
                    .as_array()
                    .is_some_and(|a| !a.is_empty());
                if loaded {
                    let mut lens_name = charges["loaded"]["type_name"]
                        .as_str()
                        .or_else(|| charges["loaded"]["name"].as_str())
                        .map(str::to_owned);
                    let mut health = charges["loaded"]["health"].as_f64().unwrap_or(0.0);
                    if spare
                        && charges["loaded"]["health"]
                            .as_f64()
                            .is_some_and(|h| h.is_finite() && h < LENS_SWAP_HEALTH)
                        && let Some((new_name, new_health)) = maybe_swap_worn_lens(
                            client,
                            &laser.module_id,
                            &charges,
                            no_spare_swap,
                            low_lens_warned,
                            options,
                        )
                        .await
                    {
                        lens_name = new_name;
                        health = new_health.unwrap_or(0.0);
                    }
                    usable.push(UsableLaser {
                        rank: 0,
                        health,
                        lens_name,
                        charges: None,
                        module: laser,
                    });
                } else if spare {
                    usable.push(UsableLaser {
                        rank: 1,
                        health: 0.0,
                        lens_name: None,
                        charges: Some(charges),
                        module: laser,
                    });
                } else {
                    skipped.push(laser.module_id);
                }
            }
            _ => usable.push(UsableLaser {
                rank: 2,
                health: 0.0,
                lens_name: None,
                charges: None,
                module: laser,
            }),
        }
    }

    // If at least one laser already has a loaded lens, skip unloaded lasers instead of trying to
    // fire an empty laser alongside lensed ones.
    if usable.iter().any(|u| u.rank == 0) {
        let mut kept = Vec::with_capacity(usable.len());
        for item in usable {
            if item.rank != 0 {
                skipped.push(item.module.module_id);
            } else {
                kept.push(item);
            }
        }
        usable = kept;
    } else {
        for item in &mut usable {
            if item.rank == 1
                && let Some(charges) = item.charges.take()
                && let Some((new_name, new_health)) = maybe_swap_worn_lens(
                    client,
                    &item.module.module_id,
                    &charges,
                    no_spare_swap,
                    low_lens_warned,
                    options,
                )
                .await
            {
                item.lens_name = new_name;
                item.health = new_health.unwrap_or(0.0);
            }
        }
    }

    if usable.is_empty() {
        bail!("Cutting Laser has no loaded lens and no spare lens in cargo");
    }

    usable.sort_by(|a, b| a.rank.cmp(&b.rank).then_with(|| b.health.total_cmp(&a.health)));
    let primary_rank = usable[0].rank;
    let primary_health = usable[0].health;
    let primary_lens = usable[0].lens_name.clone();
    let chosen: Vec<ResolvedModule> = usable.into_iter().map(|u| u.module).collect();
    if !skipped.is_empty()
        && let Some(opts) = options
    {
        let selected_ids: Vec<&Value> = chosen.iter().map(|m| &m.module_id).collect();
        opts.log_decision(
            "harvest_laser_skipped",
            json!({
                "skipped_module_ids": skipped,
                "selected_module_id": chosen[0].module_id,
                "selected_module_ids": selected_ids,
                "selected_lens": primary_lens,
                "selected_lens_health": if primary_rank == 0 { Some(primary_health) } else { None },
            }),
        );
        if chosen.len() == 1 {
            opts.say(&format!(
                "harvest: {} online Cutting Laser(s) have no lens; mining with module {}",
                skipped.len(),
                chosen[0].module_id
            ));
        } else {
            opts.say(&format!(
                "harvest: {} online Cutting Laser(s) have no lens; mining with {} laser(s)",
                skipped.len(),
                chosen.len()
            ));
        }
    }
    Ok(chosen)
}

/// Selects the highest-priority online Cutting Laser / mining module that has a loaded lens (or a
/// spare lens in cargo). See [`select_mining_modules_with_lens`] to select all ready lasers.
pub async fn select_mining_module_with_lens(
    client: &mut impl GhostClient,
    options: Option<&crate::runner::RunOptions>,
) -> Result<ResolvedModule> {
    let mut usable = select_mining_modules_with_lens(client, options).await?;
    Ok(usable.remove(0))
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
    let loaded = has_loaded_lens(&charges);
    if !spare && !loaded {
        bail!("Cutting Laser has no loaded lens and no spare lens in cargo");
    }
    Ok(())
}

fn cargo_yield_worth(cargo: &Value, yields: &BTreeMap<String, f64>) -> f64 {
    let mut total = 0.0;
    for item in cargo["items"].as_array().into_iter().flatten() {
        if let Some(name) = item["type_name"].as_str() {
            let qty = item["quantity"].as_f64().unwrap_or(0.0);
            if let Some(&worth) = yields.get(name) {
                total += qty * worth;
            }
        }
    }
    total
}

/// Whether a mission step between transit and `Step::Harvest` can legitimately free cargo room,
/// rearrange containers, or switch to another hull before mining begins.
pub fn step_may_change_hold_room(step: &Step) -> bool {
    matches!(
        step,
        Step::BoardShip { .. }
            | Step::CanPut { .. }
            | Step::Flight(FlightTo::Dock { .. })
            | Step::Craft { .. }
            | Step::FinishOrders { .. }
            | Step::Install { .. }
            | Step::InstallExterior { .. }
            | Step::DeliverSection { .. }
            | Step::DetachSection { .. }
            | Step::MergeSection { .. }
            | Step::MoveCargo { .. }
            | Step::Refuel { .. }
            | Step::LoadCharge { .. }
            | Step::Use { .. }
            | Step::Call { .. }
    )
}

fn hold_label(hold: &Value) -> String {
    if let Some(name) = hold["name"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return name.to_owned();
    }
    let prefix = if hold["dedicated"] == true {
        "dedicated container"
    } else {
        "container"
    };
    match hold["container_id"].as_u64() {
        Some(id) => format!("{prefix} {id}"),
        None => prefix.to_owned(),
    }
}

/// Minimum free hold volume (m3) kept after a harvest cut so follow-up prints such as Thermal
/// Salves are never blocked by an overfilled hold.
pub const HARVEST_HOLD_RESERVE_M3: f64 = 1.0;

/// Returns total free volume (m3) across all holds that accept `kind`'s harvest yield, or `None`
/// when `list_cargo` omits container free volumes.
fn total_accepting_free_m3(cargo: &Value, kind: &str) -> Option<f64> {
    let holds = cargo["containers"].as_array()?;
    let mut sum = 0.0;
    let mut saw_any = false;
    for hold in holds {
        if hold_accepts_harvest(hold, kind)
            && let Some(f) = hold["free"].as_f64().filter(|v| v.is_finite())
        {
            sum += f.max(0.0);
            saw_any = true;
        }
    }
    saw_any.then_some(sum)
}

/// Returns `None` when at least one hold that accepts `kind`'s harvest yield has room for
/// one unit (`>= 1.0 m3` free), or when `list_cargo` reports no `containers` array.
/// Otherwise returns a diagnostic naming every full accepting bay and any non-accepting
/// dedicated bay whose free space cannot take the yield.
pub fn harvest_hold_room_error(cargo: &Value, kind: &str) -> Option<String> {
    harvest_hold_room_error_with_reserve(cargo, kind, HARVEST_HOLD_RESERVE_M3)
}

/// Same as [`harvest_hold_room_error`], requiring at least `min_free_m3` free in an accepting
/// hold (used inside the cutting loop so the next cut never overfills past the ~1 m3 reserve).
pub fn harvest_hold_room_error_with_reserve(
    cargo: &Value,
    kind: &str,
    min_free_m3: f64,
) -> Option<String> {
    let holds = cargo["containers"].as_array()?;
    if holds.is_empty() {
        return None;
    }
    let required_m3 = min_free_m3.max(HARVEST_HOLD_RESERVE_M3);
    let debris = is_debris_harvest_kind(kind);
    let yield_label = if debris { "Debris" } else { "ore" };
    let mut full_accepting = Vec::new();
    let mut unusable_free = Vec::new();
    for hold in holds {
        let free = hold["free"].as_f64();
        if hold_accepts_harvest(hold, kind) {
            if free.is_none_or(|f| f >= required_m3) {
                return None;
            }
            full_accepting.push(format!("{} {:.1} m3 free", hold_label(hold), free.unwrap_or(0.0)));
        } else if let Some(f) = free
            && f >= HARVEST_HOLD_RESERVE_M3
        {
            unusable_free.push(format!("{} {:.1} m3 free", hold_label(hold), f));
        }
    }
    let mut parts = Vec::new();
    if required_m3 > HARVEST_HOLD_RESERVE_M3 + 1e-6 {
        parts.push(format!(
            "need {required_m3:.1} m3 free to keep {HARVEST_HOLD_RESERVE_M3:.1} m3 reserve"
        ));
    }
    if !full_accepting.is_empty() {
        let bay_kind = if debris { "general" } else { "ore-accepting" };
        parts.push(format!("full {bay_kind} holds: {}", full_accepting.join(", ")));
    }
    if !unusable_free.is_empty() {
        parts.push(format!(
            "free space cannot take {yield_label}: {}",
            unusable_free.join(", ")
        ));
    }
    let suffix = if parts.is_empty() {
        String::new()
    } else {
        format!(" ({})", parts.join("; "))
    };
    Some(format!("no hold has room for another unit of {yield_label}{suffix}"))
}





fn find_harvest_target(
    listing: &Value,
    kind: &str,
    explicit_ball_id: Option<&str>,
    spent: &BTreeSet<String>,
    max_range_m: f64,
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
                    && o["distance"].as_f64().is_none_or(|d| d <= max_range_m)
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

/// Counts unique resolved rocks/objects visible across `list_nearby` and `list_overview` within
/// `max_range_m`, grouped by `type_name` (or `group_name`) so `decision/harvest_search` makes
/// empty sites cleanly distinguishable from unscanned ones.
fn collect_rocks_by_type(
    nearby: &Value,
    overview: Option<&Value>,
    max_range_m: f64,
) -> (usize, BTreeMap<String, usize>) {
    let mut seen_ids: HashSet<String> = HashSet::new();
    let mut by_type: BTreeMap<String, usize> = BTreeMap::new();
    let mut inspect = |listing: &Value| {
        for o in [&listing["objects"], &listing["entries"]]
            .into_iter()
            .filter_map(Value::as_array)
            .flatten()
        {
            let bid = o["ball_id"]
                .as_str()
                .map(str::to_owned)
                .or_else(|| o["ball_id"].as_u64().map(|n| n.to_string()))
                .unwrap_or_default();
            if bid.is_empty() || !seen_ids.insert(bid) {
                continue;
            }
            if o["distance"].as_f64().is_some_and(|d| d > max_range_m) {
                continue;
            }
            let label = o["type_name"]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| o["group_name"].as_str().filter(|s| !s.trim().is_empty()))
                .unwrap_or("unknown");
            *by_type.entry(label.to_owned()).or_insert(0) += 1;
        }
    };
    inspect(nearby);
    if let Some(ov) = overview {
        inspect(ov);
    }
    (seen_ids.len(), by_type)
}

async fn resolve_scanner_module(client: &mut impl GhostClient) -> Option<Value> {
    let mods = client.call("list_modules", json!({})).await.ok()?;
    let arr = mods["modules"].as_array()?;
    arr.iter()
        .find(|m| {
            m["online"] != false
                && m["type_name"]
                    .as_str()
                    .is_some_and(|n| n.to_ascii_lowercase().contains("directional scanner"))
        })
        .or_else(|| {
            arr.iter().find(|m| {
                m["online"] != false
                    && m["type_name"].as_str().is_some_and(|n| {
                        let low = n.to_ascii_lowercase();
                        low.contains("scanner") && !low.contains("cargo") && !low.contains("ship")
                    })
            })
        })
        .and_then(|m| m.get("module_id").cloned())
}

#[derive(Debug, Default)]
struct BeltScanSummary {
    scanner_used: bool,
    no_scanner: bool,
    scans_run: usize,
    signatures_seen: usize,
    signatures_within_range: usize,
    nearest_signature_m: Option<f64>,
}

fn zero_gain_cut_reason(
    other_dropped: &[String],
    effective_yields: &BTreeMap<String, f64>,
    used_up: bool,
    rock_state: Option<RockCutState>,
    missed_count: usize,
    cut_seconds: f64,
) -> String {
    if !other_dropped.is_empty() {
        format!(
            "dropped other ore: {} (not in yields {})",
            other_dropped.join(", "),
            effective_yields.keys().cloned().collect::<Vec<_>>().join("/")
        )
    } else if used_up && rock_state == Some(RockCutState::AlreadyEmpty) {
        "rock already_empty (0 solid)".to_owned()
    } else if used_up && rock_state == Some(RockCutState::NeverHit) {
        "rock never_hit by beam".to_owned()
    } else if used_up {
        "rock cut_empty (depleted)".to_owned()
    } else if missed_count > 0 {
        format!("missed {missed_count} piece(s)")
    } else if cut_seconds < 1.0 {
        format!("laser ran {cut_seconds:.1}s (nothing cut)")
    } else if rock_state == Some(RockCutState::NeverHit) {
        format!("rock never_hit by beam in {cut_seconds:.1}s")
    } else {
        format!(
            "no matching regolith dropped in {cut_seconds:.1}s cut (rock may not yield {})",
            effective_yields.keys().cloned().collect::<Vec<_>>().join("/")
        )
    }
}

fn format_used_up_breakdown(
    already_empty: usize,
    never_hit: usize,
    cut_empty: usize,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if already_empty > 0 {
        parts.push(format!("{already_empty} already_empty"));
    }
    if never_hit > 0 {
        parts.push(format!("{never_hit} never_hit"));
    }
    if cut_empty > 0 {
        parts.push(format!("{cut_empty} cut_empty"));
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!(" ({})", parts.join(", "))
    }
}

/// Chooses directional scan cone angle (degrees) based on signature distance: wider sweeps up close
/// resolve whole belt clusters in one scan, while narrower cones reach further with less capacitor.
fn belt_scan_angle_deg(distance_m: f64) -> f64 {
    if distance_m <= 60_000.0 {
        MAX_DSCAN_ANGLE_DEG
    } else if distance_m <= 100_000.0 {
        30.0
    } else {
        15.0
    }
}

/// Builds a structured `decision/harvest_search` payload from a read-only snapshot of
/// `list_nearby`, `list_overview`, and `list_signatures`. Used both by `execute_harvest` and by
/// the daemon arbiter when a P0 heat escape preempts a queued `Step::Harvest` on a sunlit site.
pub fn summarize_harvest_site_snapshot(
    wanted_kind: &str,
    search_range_m: f64,
    nearby: &Value,
    overview: Option<&Value>,
    signatures: Option<&Value>,
    displaced_by_escape: Option<&str>,
) -> Value {
    let (total_res, rocks_by_type) = collect_rocks_by_type(nearby, overview, search_range_m);
    let sig_entries = signatures
        .and_then(|s| s["signatures"].as_array().or_else(|| s["items"].as_array()))
        .cloned()
        .unwrap_or_default();
    let signatures_seen = sig_entries.len();
    let nearest_signature_m = sig_entries
        .iter()
        .filter_map(|s| s["distance"].as_f64().filter(|d| d.is_finite() && *d >= 0.0))
        .min_by(f64::total_cmp);
    let signatures_within_range = sig_entries
        .iter()
        .filter(|s| s["resolved"] != true && s["distance"].as_f64().unwrap_or(f64::INFINITY) <= search_range_m)
        .count();
    let found = find_harvest_target(nearby, wanted_kind, None, &BTreeSet::new(), search_range_m)
        .or_else(|| {
            overview.and_then(|ov| {
                find_harvest_target(ov, wanted_kind, None, &BTreeSet::new(), search_range_m)
            })
        })
        .is_some();
    json!({
        "wanted_kind": wanted_kind,
        "search_range_m": search_range_m,
        "found": found,
        "total_resolved_objects": total_res,
        "rocks_by_type": rocks_by_type,
        "signatures_seen": signatures_seen,
        "signatures_within_range": signatures_within_range,
        "nearest_signature_m": nearest_signature_m,
        "scanner_used": false,
        "scans_run": 0,
        "displaced_by_escape": displaced_by_escape,
    })
}

/// Scans unresolved asteroid signature blobs within `search_range_m` via `list_signatures` and
/// `directional_scan` until a rock of `wanted_kind` resolves or `MAX_BELT_SCANS` is exhausted.
async fn scan_harvest_belt_signatures(
    client: &mut impl GhostClient,
    wanted_kind: &str,
    explicit_ball_id: Option<&str>,
    spent: &BTreeSet<String>,
    search_range_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<(BeltScanSummary, Option<Value>, Value, Option<Value>)> {
    let mut summary = BeltScanSummary::default();
    let mut last_nearby = json!({"objects": []});
    let mut last_overview: Option<Value> = None;
    let mut scan_attempts_id: BTreeMap<i64, u8> = BTreeMap::new();
    let mut scan_attempts_dir: BTreeMap<[i32; 3], u8> = BTreeMap::new();
    let mut scanner_id_cache: Option<Option<Value>> = None;

    for pass in 0..MAX_BELT_SCANS {
        let sigs_reply = client
            .call("list_signatures", json!({}))
            .await
            .unwrap_or_default();
        let sig_entries = sigs_reply["signatures"]
            .as_array()
            .or_else(|| sigs_reply["items"].as_array())
            .cloned()
            .unwrap_or_default();
        if pass == 0 {
            summary.signatures_seen = sig_entries.len();
            summary.nearest_signature_m = sig_entries
                .iter()
                .filter_map(|s| s["distance"].as_f64().filter(|d| d.is_finite() && *d >= 0.0))
                .min_by(f64::total_cmp);
        }

        struct BeltScanCandidate {
            prior_attempts: u8,
            distance_m: f64,
            scan_id: Option<i64>,
            direction: Option<[f64; 3]>,
        }
        let mut targets_to_scan: Vec<BeltScanCandidate> = sig_entries
            .iter()
            .filter_map(|s| {
                let d = s["distance"].as_f64().unwrap_or(0.0);
                if d > search_range_m {
                    return None;
                }
                if s["resolved"] == true {
                    return None;
                }
                // Live Stillness returns signed 64-bit `scan_id` values as JSON strings (often
                // negative, e.g. `"-1000000000000000042"`). Parse as `i64` with `id != 0`.
                let scan_id = s["scan_id"]
                    .as_i64()
                    .or_else(|| s["id"].as_i64())
                    .or_else(|| s["scan_id"].as_str().and_then(|v| v.parse::<i64>().ok()))
                    .or_else(|| s["id"].as_str().and_then(|v| v.parse::<i64>().ok()))
                    .filter(|&id| id != 0);
                let dir = parse_vec3(&s["direction"]).or_else(|| parse_vec3(&s["world_direction"]));
                if scan_id.is_none() && dir.is_none() {
                    return None;
                }
                let prior = if let Some(sid) = scan_id {
                    *scan_attempts_id.get(&sid).unwrap_or(&0)
                } else if let Some(v) = dir {
                    let key = [
                        (v[0] * 100.0).round() as i32,
                        (v[1] * 100.0).round() as i32,
                        (v[2] * 100.0).round() as i32,
                    ];
                    *scan_attempts_dir.get(&key).unwrap_or(&0)
                } else {
                    0
                };
                if prior >= 2 {
                    return None;
                }
                Some(BeltScanCandidate {
                    prior_attempts: prior,
                    distance_m: d,
                    scan_id,
                    direction: dir,
                })
            })
            .collect();
        if pass == 0 {
            summary.signatures_within_range = targets_to_scan.len();
        }
        if targets_to_scan.is_empty() {
            if summary.signatures_within_range > 0
                && !summary.scanner_used
                && scanner_id_cache.is_none()
                && resolve_scanner_module(client).await.is_none()
            {
                summary.no_scanner = true;
            }
            break;
        }
        // Prefer untouched signatures first, then nearest first.
        targets_to_scan.sort_by(|a, b| {
            a.prior_attempts
                .cmp(&b.prior_attempts)
                .then_with(|| a.distance_m.total_cmp(&b.distance_m))
        });

        let scanner_id = match &scanner_id_cache {
            Some(cached) => cached.clone(),
            None => {
                let resolved = resolve_scanner_module(client).await;
                scanner_id_cache = Some(resolved.clone());
                resolved
            }
        };
        let Some(scanner_id) = scanner_id else {
            summary.no_scanner = true;
            break;
        };
        summary.scanner_used = true;

        check_signals(client, ctx.options, &ctx.limits, "harvest belt scan", false).await?;
        let snap = read_safety_snapshot(client, &ctx.limits).await?;
        verify_snapshot(client, &snap, ctx.baseline_hull_damage, &ctx.limits, ctx.options, "aborted during harvest belt scan").await?;

        let chosen = &targets_to_scan[0];
        let angle = belt_scan_angle_deg(chosen.distance_m);
        let req = if let Some(sid) = chosen.scan_id {
            *scan_attempts_id.entry(sid).or_insert(0) += 1;
            json!({
                "module_id": scanner_id,
                "angle": angle,
                "scan_id": sid,
            })
        } else if let Some(d) = chosen.direction {
            let key = [
                (d[0] * 100.0).round() as i32,
                (d[1] * 100.0).round() as i32,
                (d[2] * 100.0).round() as i32,
            ];
            *scan_attempts_dir.entry(key).or_insert(0) += 1;
            json!({
                "module_id": scanner_id,
                "angle": angle,
                "x": d[0],
                "y": d[1],
                "z": d[2],
            })
        } else {
            break;
        };

        let mut scan_ok = run_scan(client, req, ctx).await?;
        if !scan_ok
            && chosen.scan_id.is_some()
            && let Some(d) = chosen.direction
        {
            // Fallback to world-direction vector if a negative or stale `scan_id` was rejected.
            let dir_req = json!({
                "module_id": scanner_id,
                "angle": angle,
                "x": d[0],
                "y": d[1],
                "z": d[2],
            });
            scan_ok = run_scan(client, dir_req, ctx).await?;
        }
        if scan_ok {
            summary.scans_run += 1;
            if let Ok(nb) = client
                .call(
                    "list_nearby",
                    json!({"distance": search_range_m, "skip_category_ids": [2]}),
                )
                .await
            {
                last_nearby = nb;
            }
            last_overview = client
                .call("list_overview", json!({"limit": 200}))
                .await
                .ok();
            let found = find_harvest_target(
                &last_nearby,
                wanted_kind,
                explicit_ball_id,
                spent,
                search_range_m,
            )
            .or_else(|| {
                last_overview.as_ref().and_then(|ov| {
                    find_harvest_target(ov, wanted_kind, explicit_ball_id, spent, search_range_m)
                })
            });
            if found.is_some() {
                return Ok((summary, found, last_nearby, last_overview));
            }
        }
    }

    Ok((summary, None, last_nearby, last_overview))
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
    /// Optional target stock in `yields` units; when `None`, cuts until the hold is full (or rocks
    /// run out / fuel floor / threat).
    pub stock: Option<f64>,
    pub yields: &'a BTreeMap<String, f64>,
    pub max_cuts: Option<usize>,
    pub cut_s: Option<u64>,
    pub max_rock_s: Option<u64>,
    /// Optional minimum pieces-per-minute yield of the last minute of cutting required to stay on a rock.
    /// When `None`, harvest never leaves a rock for low yield rate.
    pub min_pieces_per_min: Option<f64>,
    /// With less fuel (kg) in the tanks the ship flies to no other rock, and the harvest ends with what it has.
    pub min_fuel_kg: Option<f64>,
    pub search_range_m: Option<f64>,
    pub require_clear_exit: Option<&'a [Value]>,
    /// Whether the lasers are lit on the way to a rock, see [`EarlyBeams`].
    pub light_early: bool,
    /// Whether loose pieces are ordered on an adaptive beat chosen by observed hold gain
    /// for comparison against the default event-driven nearest-first pickup.
    pub pickup_beat: bool,
    /// Target distance (m) from the rock's surface to stand while cutting (default 900 m).
    pub stand_m: Option<f64>,
}

/// Runs a directional scan and returns once it has ended, which takes the game 7.2 s and after which
/// what it found is listed. False when the game does not take it.
pub async fn run_scan(client: &mut impl GhostClient, args: Value, ctx: &mut ExecContext<'_>) -> Result<bool> {
    let mut broke_cloak = false;
    loop {
        let started = Instant::now();
        let longest = match start_scan(client, args.clone(), ctx).await {
            Ok(longest) => longest,
            Err(err) => {
                let err_text = format!("{err:#}");
                let within = started.elapsed().min(SCAN_LONGEST);
                if is_cloak_refusal(client, Some(&err_text), within).is_some() {
                    if !broke_cloak && break_cloak(client, ctx, "harvest scan refused while cloaked").await? {
                        broke_cloak = true;
                        continue;
                    }
                    return Err(err);
                }
                return Ok(false);
            }
        };
        let ended = ctx.watch(client, &["scan_finished"], longest, "scanning").await?;
        let ended = ended.unwrap_or_default();
        let within = started.elapsed().min(SCAN_LONGEST);
        if let Err(err) = check_scan_within(client, &ended, within) {
            let err_text = format!("{err:#}");
            if !broke_cloak
                && is_cloak_refusal(client, Some(&err_text), within).is_some()
                && break_cloak(client, ctx, "harvest scan refused while cloaked").await?
            {
                broke_cloak = true;
                continue;
            }
            return Err(err);
        }
        return Ok(true);
    }
}

/// Fails when a scan `ended` without having looked, with what the game says of it, such as that the ship's own shield is
/// up. Not when only the charge was short, because the next scan may have enough.
#[doc(hidden)]
pub fn check_scan(client: &impl GhostClient, ended: &Value) -> Result<()> {
    check_scan_within(client, ended, SCAN_LONGEST)
}





/// Whether `object` is a piece of a container that was cut open.
fn is_debris(object: &Value) -> bool {
    object["group_name"] == "Cuttable Container Debris"
}

/// How near to a rock's surface the ship cuts it, so that it can also take what breaks off.
pub const CUT_REACH_M: f64 = 2_500.0;
/// Default surface gap (m) to stand from a rock while cutting so freed pieces lie within about
/// 1 km and need no pull before reeling in.
pub const STAND_GAP_M: f64 = 900.0;
/// How near it comes to a piece of a container.
const DEBRIS_REACH_M: f64 = 250.0;

/// From how far the ship cuts `object` without a flight.
fn reach_m(object: &Value) -> f64 {
    if is_debris(object) { DEBRIS_REACH_M } else { CUT_REACH_M }
}

/// The rock that the ship goes to when the one it cuts has nothing more to give. It is chosen while the lasers cut.
pub struct NextRock<'a> {
    pub kind: &'a str,
    pub range_m: f64,
    /// The rock that is being cut, and those that are not worth a flight.
    pub skip: BTreeSet<String>,
    pub chosen: &'a mut Option<String>,
    /// Whether this cut still has to choose.
    pub is_due: bool,
}

impl NextRock<'_> {
    /// Chooses once in a cut, and logs a choice that differs from the last.
    pub async fn choose(&mut self, client: &mut impl GhostClient, options: &RunOptions) {
        if !std::mem::take(&mut self.is_due) {
            return;
        }
        let near = json!({"distance": self.range_m, "skip_category_ids": [2]});
        let mut found = None;
        for (command, args) in [("list_nearby", near), ("list_overview", json!({"limit": 200}))] {
            let Ok(listing) = client.call(command, args).await else { continue };
            found = find_harvest_target(&listing, self.kind, None, &self.skip, self.range_m);
            if found.is_some() {
                break;
            }
        }
        let ball_id = found.as_ref().and_then(|rock| parse_id_string(&rock["ball_id"]));
        if let (Some(rock), Some(id)) = (&found, &ball_id)
            && self.chosen.as_ref() != Some(id)
        {
            options.log_decision("next_rock", json!({"ball_id": id, "distance_m": rock["distance"]}));
        }
        *self.chosen = ball_id;
    }
}

/// Brings the ship to where it can cut `rock` and take what the cut breaks off, or fails with [`NoWay`].
/// Returns whether it went for the shaded side (the sun was not known to be mild).
async fn get_into_reach(
    client: &mut impl GhostClient,
    rock: &Value,
    ball_id: &str,
    lasers: &[Value],
    stand_m: Option<f64>,
    ctx: &mut ExecContext<'_>,
) -> Result<bool> {
    let is_debris = is_debris(rock);
    let (max_reach_m, arrive_range_m, fly_gap_m) = if is_debris {
        (DEBRIS_REACH_M, DEBRIS_REACH_M, 180.0)
    } else {
        let gap = stand_m.unwrap_or(STAND_GAP_M).clamp(350.0, CUT_REACH_M);
        (CUT_REACH_M, (gap + 150.0).min(CUT_REACH_M), gap)
    };
    let mut left_m = rock["distance"].as_f64().unwrap_or(0.0);
    if left_m <= arrive_range_m {
        return Ok(false);
    }
    let sunlit_k = ctx.limits.sunlit_k;
    let snap = ctx.look(client, "choosing a side of the rock").await?;
    // Where the sun is hot, the shaded side first, so that the ship arrives in cover.
    let shade = if is_debris || left_m <= max_reach_m || snap.is_in_mild_sun(sunlit_k) {
        None
    } else {
        compute_anti_sun_shade_point(client, ball_id, ROCK_CLEARANCE_M).await.ok()
    };
    let went_for_shade = shade.is_some();
    let mut early_beams = if !lasers.is_empty() && !is_debris {
        Rock::see(client, ball_id, &snap).await.map(|rock| EarlyBeams {
            lasers: lasers.to_vec(),
            ball_id: ball_id.to_owned(),
            centre: rock.centre,
            radius_m: rock.radius_m,
            aim: ctx.options.faces.of(&rock),
            is_last_flight: false,
            lit: Vec::new(),
            tried: false,
        })
    } else {
        None
    };
    let mut is_straight = true;
    if let Some(place) = shade.filter(|place| place.distance_from_ship_m > 300.0) {
        is_straight = false;
        let point = place.shade_point;
        if !go_beside(client, ball_id, |_, _| point, max_reach_m, ctx).await? {
            // A ship in some other shadow cannot tell how hot the sun is here. When it turns out to be mild, it
            // is enough to have the rock in reach.
            let behind_m = norm(sub(point, place.target_centre)) - place.target_radius_m;
            let in_reach_m = max_reach_m - behind_m - 2.0 * POINT_GAP_M;
            ctx.early_beams = early_beams.take();
            ctx.stop_in_mild_sun_m = snap.is_shaded(sunlit_k).then_some(in_reach_m);
            let res = fly_into_shade(client, place, ROCK_CLEARANCE_M, 150.0, ctx).await;
            ctx.stop_in_mild_sun_m = None;
            res?;
        }
        let way = client.call("get_direction", json!({"ball_id": ball_id})).await;
        left_m = way.ok().and_then(|way| way["distance"].as_f64()).unwrap_or(left_m);
    }
    let target_arrive_m = if is_straight { arrive_range_m } else { max_reach_m };
    if left_m > target_arrive_m {
        if ctx.early_beams.is_none() {
            ctx.early_beams = early_beams;
        }
        if let Err(err) =
            on_heap(|| approach_object_for_harvest(client, ball_id, fly_gap_m, target_arrive_m, ctx))
                .await
        {
            if is_straight && !err.is::<Interrupted>() {
                let way = client.call("get_direction", json!({"ball_id": ball_id})).await.ok();
                let in_reach = way
                    .and_then(|w| w["distance"].as_f64())
                    .unwrap_or(left_m)
                    <= max_reach_m;
                if in_reach {
                    return Ok(went_for_shade);
                }
            }
            return Err(err);
        }
    }
    Ok(went_for_shade)
}

/// How far a harvest has come. An extract only keeps what its way back needs.
#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Haul {
    /// What the hold was worth when it began.
    pub before: Option<f64>,
    pub cuts: usize,
    pub pieces_taken: usize,
    pub seconds: f64,
    /// Cumulative seconds spent actively cutting rock (used for `max_rock_s`, excluding travel/scan).
    pub cut_seconds: f64,
    /// Rocks that are not worth another cut. Uses `BTreeSet` so progress JSON serialization is
    /// deterministic across retries and does not falsely reset consecutive failure counts.
    pub spent: BTreeSet<String>,
    /// How many of them had not run out, but gave fewer pieces than the mission wants in a minute.
    pub slow_rocks: usize,
    /// Where the ship has to come back to, because its mission goes on after an escape from raiders.
    pub back_to: Option<BackTo>,
    /// How often it has set out for there, in all, also from nearby.
    pub set_out_back: u32,
}

/// The place that a harvest or an extract has left for raiders, and how it comes back to it.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BackTo {
    pub system: u64,
    pub place: Vec3,
    /// How long it waits for the raiders to leave.
    pub wait_s: f64,
    /// Within which distance of the place there must be none with a gun.
    pub clear_m: f64,
    /// How often it sets out for the place at most.
    pub max_returns: u32,
}

/// Waits while raiders are [still at](check_work_place) the place that the ship [had to leave](Haul::back_to), also those
/// whom it could get away from again, and then goes back there when it cannot work from `reach_m` away. Where it is too far
/// away to see the raiders, it first casts to where it does.
/// Fails with [`RAIDERS_STAY`] when they do not leave in time, or when it has set out often enough.
async fn go_back(client: &mut impl GhostClient, reach_m: f64, ctx: &mut ExecContext<'_>) -> Result<()> {
    const DOING: &str = "going back to its work";
    let (options, hull_damage) = (ctx.options, ctx.baseline_hull_damage);
    let mut haul: Haul = options.progress.get();
    let Some(BackTo { system, place, wait_s, clear_m, max_returns }) = haul.back_to else { return Ok(()) };
    let snap = ctx.look(client, DOING).await?;
    if snap.solar_system_id == system
        && let Some(way) = snap.position.map(|here| sub(here, place))
    {
        if haul.set_out_back >= max_returns {
            bail!("{RAIDERS_STAY}: it has set out for them {} times", haul.set_out_back);
        }
        haul.set_out_back += 1;
        options.progress.set(&haul);
        if norm(way) > SEES_RAIDERS_WITHIN_M
            && let Some(out) = normalize(way)
        {
            let before = Some(add(place, scale(out, HOP_M)));
            on_heap(|| execute_cast(client, None, before, None, false, hull_damage, options)).await?;
            ctx.look(client, DOING).await?;
        }
        let gives_up = Instant::now() + Duration::from_secs_f64(wait_s);
        while let Err(err) = check_work_place(client, place, clear_m, ctx).await {
            if !err.is::<NoWay>() {
                return Err(err);
            }
            let left = gives_up.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(err.context(RAIDERS_STAY));
            }
            ctx.watch(client, &[], left.min(RAIDERS_LOOK), "waiting for raiders to leave its work").await?;
        }
        if norm(way) > reach_m.min(SEES_RAIDERS_WITHIN_M) {
            if norm(way) > FLIES_BACK_WITHIN_M {
                on_heap(|| execute_cast(client, None, Some(place), None, false, hull_damage, options)).await?;
            } else {
                on_heap(|| travel_point_multihop(client, place, POINT_GAP_M, ctx)).await?;
            }
        }
    }
    haul.back_to = None;
    options.progress.set(&haul);
    Ok(())
}

/// Executes `Step::Harvest`: checks lens & optional clear exit, approaches rocks into laser range,
/// certifies beam corridor through `ghost_world::safety_filter`, cuts rocks across up to
/// `max_cuts` / `ROUND_CUTS` until `stock` is reached or `max_rock_s` expires, and approaches/takes
/// dropped ore pieces. Until it begins to cut, it casts away from raiders who could kill the ship, and then only
/// from one that attacks.
pub async fn execute_harvest(
    client: &mut impl GhostClient,
    params: &HarvestParams<'_>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    ctx.limits.flee_raiders = true;
    ctx.look(client, "starting a harvest").await?;
    let search_range_m = params
        .search_range_m
        .unwrap_or(DEFAULT_HARVEST_SEARCH_RANGE_M)
        .max(2_500.0);
    go_back(client, search_range_m, ctx).await?;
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

    let mut no_spare_swap: HashSet<String> = HashSet::new();
    let mut low_lens_warned: HashSet<String> = HashSet::new();
    let lasers = select_mining_modules_with_lens_tracked(
        client,
        Some(ctx.options),
        &mut no_spare_swap,
        &mut low_lens_warned,
    )
    .await?;
    let laser = &lasers[0];
    let mut laser_ids: Vec<Value> = lasers.iter().map(|m| m.module_id.clone()).collect();
    let MiningFitInfo {
        laser_count,
        laser_module_types,
        mut lens_name,
        mut lens_health,
    } = read_mining_fit_info(client, &laser.module_id, &laser.type_name).await;

    let explicit_ball_id = if let Some(t) = params.target {
        Some(resolve_target(client, t).await?.ball_id)
    } else {
        None
    };

    let effective_yields: BTreeMap<String, f64> = if !params.yields.is_empty() {
        params.yields.clone()
    } else {
        ghost_world::chemistry::regoliths_for_asteroid(params.kind)
            .into_iter()
            .map(|name| (name, 1.0))
            .collect()
    };

    let started = Instant::now();
    let mut haul: Haul = ctx.options.progress.get();
    let now = client
        .call("list_cargo", json!({}))
        .await
        .map(|c| cargo_yield_worth(&c, &effective_yields))
        .unwrap_or(0.0);
    // Some of what was in the hold then can have been used since.
    let before = haul.before.map_or(now, |before| before.min(now));
    if haul.before != Some(before) {
        haul.before = Some(before);
        ctx.options.progress.set(&haul);
    }
    let (mut gained, earlier) = (now - before, Duration::from_secs_f64(haul.seconds));
    let mut missed: BTreeMap<String, String> = BTreeMap::new();
    let mut beat_state: Option<BeatPickup> = params.pickup_beat.then(BeatPickup::new);
    let mut hold_full: Option<String> = None;
    let mut used_up: Vec<Rock> = Vec::new();
    let mut rocks_cut_before: HashSet<String> = HashSet::new();
    let mut used_up_counted: HashSet<String> = HashSet::new();
    let mut already_empty_rocks: usize = 0;
    let mut never_hit_rocks: usize = 0;
    let mut cut_empty_rocks: usize = 0;
    let mut left_out: Vec<String> = Vec::new();
    let mut skipped_unreachable: BTreeSet<String> = BTreeSet::new();
    let rocks_seen = &ctx.options.rocks_seen;
    let mut last_cut_why: Option<String> = None;
    let mut dropped_other_ore: Vec<String> = Vec::new();
    let mut last_ball_id = String::new();
    let mut shaded_rock_id: Option<String> = None;
    let cut_duration = params.cut_s.unwrap_or(DEFAULT_CUT_S).max(1);
    let mut belt_scanned = false;
    let mut last_scan_summary = BeltScanSummary::default();
    let mut last_rocks_by_type: BTreeMap<String, usize> = BTreeMap::new();
    let mut search_logged = false;
    let mut no_targets_left = false;
    // The pieces and seconds of the last cuts on each rock.
    let mut rock_yield: BTreeMap<String, VecDeque<(usize, f64)>> = BTreeMap::new();
    let mut next_rock: Option<String> = None;
    let mut is_low_on_fuel = false;
    let mut heat_zero_cuts: BTreeMap<String, usize> = BTreeMap::new();
    let mut cuts_this_run: usize = 0;

    let poll = ctx.options.poll_interval;
    let mut empty_nearby_retries = 0u32;
    let mut max_cut_vol_m3 = 0.0_f64;
    let mut gives_up_on_laser: Option<Instant> = None;
    let want_stock = params.stock.filter(|&s| s.is_finite() && s > 0.0);
    while want_stock.is_none_or(|target| gained <= 0.0 || gained < target)
        && ((want_stock.is_none() && params.max_cuts.is_none())
            || another_cut_with_cap(haul.cuts, gained, haul.pieces_taken > 0, params.max_cuts))
    {
        if let Some(limit_s) = params.max_rock_s
            && haul.cut_seconds >= limit_s as f64
        {
            break;
        }
        let mut before_cut = client.call("list_cargo", json!({})).await?;
        let required_free_m3 = HARVEST_HOLD_RESERVE_M3 + max_cut_vol_m3;
        if let Some(why) =
            harvest_hold_room_error_with_reserve(&before_cut, params.kind, required_free_m3)
        {
            hold_full = Some(why);
            break;
        }
        let mut nearby = client
            .call(
                "list_nearby",
                json!({"distance": search_range_m, "skip_category_ids": [2]}),
            )
            .await?;
        let ship = client.call("get_ship_state", json!({})).await?;
        let place = ship["solar_system_id"].as_u64().zip(parse_vec3(&ship["position"]));
        if let Some((system, here)) = place {
            rocks_seen.keep(system, here, &nearby, &haul.spent);
        }
        let mut skip_now = haul.spent.clone();
        skip_now.extend(skipped_unreachable.iter().cloned());
        let mut overview: Option<Value> = None;
        // Done with the last rock, the ship goes to the one chosen during its cuts, if that is still there.
        let chosen = next_rock.clone().filter(|_| skip_now.contains(&last_ball_id));
        let wanted_id = explicit_ball_id.clone().filter(|id| !skip_now.contains(id)).or(chosen);
        let mut pick = find_harvest_target(
            &nearby,
            params.kind,
            wanted_id.as_deref(),
            &skip_now,
            search_range_m,
        );
        if pick.is_none()
            && let Ok(ov) = client.call("list_overview", json!({"limit": 200})).await
        {
            pick = find_harvest_target(
                &ov,
                params.kind,
                wanted_id.as_deref(),
                &skip_now,
                search_range_m,
            );
            overview = Some(ov);
        }
        // When no rock is already within cutting/take reach (so we are about to fly away, scan, or
        // stop), sweep any already-loose wanted ore within 2.4 km one chunk at a time first.
        let rock_in_cut_reach = pick
            .as_ref()
            .is_some_and(|t| t["distance"].as_f64().is_some_and(|d| d <= LOOSE_ORE_REACH_M));
        if !is_debris_harvest_kind(params.kind)
            && !rock_in_cut_reach
            && !(pick.is_none() && haul.cuts == 0 && !left_out.is_empty())
        {
            let swept = sweep_nearby_loose_ore(
                client,
                &nearby,
                &effective_yields,
                &mut missed,
                ctx,
            )
            .await?;
            if swept.pieces > 0 || swept.hold_full.is_some() {
                haul.pieces_taken += swept.pieces;
                if let Ok(cargo_after_sweep) = client.call("list_cargo", json!({})).await {
                    let now_worth = cargo_yield_worth(&cargo_after_sweep, &effective_yields);
                    gained = (now_worth - before).max(0.0);
                    before_cut = cargo_after_sweep;
                }
                haul.seconds = (earlier + started.elapsed()).as_secs_f64();
                ctx.options.progress.set(&haul);
                if let Some(why) = swept.hold_full {
                    hold_full = Some(why);
                    break;
                }
                if want_stock.is_some_and(|target| gained >= target) {
                    break;
                }
            }
        }
        if let Some(min_kg) = params.min_fuel_kg
            && !pick.as_ref().is_some_and(|rock| {
                parse_id_string(&rock["ball_id"]).as_deref() == Some(last_ball_id.as_str())
                    || rock["distance"].as_f64().is_some_and(|away_m| away_m <= reach_m(rock))
            })
            && let Ok(vitals) = client.call("get_vitals", json!({})).await
            && let Some(fuel_kg) = tank_fuel_kg(&vitals)
            && fuel_kg < min_kg
        {
            ctx.options.log_decision("harvest_low_fuel", json!({"fuel_kg": fuel_kg, "min_fuel_kg": min_kg}));
            is_low_on_fuel = true;
            break;
        }
        if pick.is_none()
            && let Some((system, here)) = place
            && let known = rocks_seen.listing(system, here)
            && let Some(rock) =
                find_harvest_target(&known, params.kind, wanted_id.as_deref(), &skip_now, search_range_m)
            && let Some(ball_id) = parse_id_string(&rock["ball_id"])
            && let Some(from) = rocks_seen.forget(&ball_id)
        {
            if let Some(ref sink) = ctx.options.log {
                sink.write("decision", "rock_out_of_sight", json!({"ball_id": ball_id, "seen_from": from}));
            }
            if let Err(err) = on_heap(|| travel_point_multihop(client, from, POINT_GAP_M, ctx)).await {
                left_out.push(err.downcast::<NoWay>()?.to_string());
            }
            continue;
        }
        if pick.is_none() && !belt_scanned {
            belt_scanned = true;
            match scan_harvest_belt_signatures(
                client,
                params.kind,
                explicit_ball_id.as_deref(),
                &skip_now,
                search_range_m,
                ctx,
            )
            .await
            {
                Ok((scan_sum, scanned_pick, scanned_nb, scanned_ov)) => {
                    last_scan_summary = scan_sum;
                    if scanned_nb["objects"]
                        .as_array()
                        .is_some_and(|a| !a.is_empty())
                    {
                        nearby = scanned_nb;
                    }
                    if scanned_ov.is_some() {
                        overview = scanned_ov;
                    }
                    pick = scanned_pick;
                }
                Err(err) => {
                    if !search_logged
                        && let Some(ref sink) = ctx.options.log
                    {
                        let sigs = client.call("list_signatures", json!({})).await.ok();
                        let mut payload = summarize_harvest_site_snapshot(
                            params.kind,
                            search_range_m,
                            &nearby,
                            overview.as_ref(),
                            sigs.as_ref(),
                            Some("harvest_scan_aborted"),
                        );
                        payload["error"] = json!(format!("{err:#}"));
                        sink.write("decision", "harvest_search", payload);
                    }
                    return Err(err);
                }
            }
        }
        let (total_res, by_ty) = collect_rocks_by_type(&nearby, overview.as_ref(), search_range_m);
        last_rocks_by_type = by_ty;

        let Some(target_obj) = pick else {
            // Look again when something came into view since the listing, or does so just after a
            // landing.
            if haul.cuts == 0 && empty_nearby_retries < 3 {
                empty_nearby_retries += 1;
                let landing = last_scan_summary.scans_run == 0;
                let wait = if landing { up_to(FIRST_OBJECT, poll) } else { Duration::ZERO };
                let news = client.wait_event(&["object_added"], wait).await.ok().flatten();
                check_signals(client, ctx.options, &ctx.limits, "waiting for harvest grid", false).await?;
                if news.is_some() {
                    continue;
                }
            }
            if !search_logged
                && let Some(ref sink) = ctx.options.log
            {
                sink.write(
                    "decision",
                    "harvest_search",
                    json!({
                        "wanted_kind": params.kind,
                        "search_range_m": search_range_m,
                        "found": false,
                        "total_resolved_objects": total_res,
                        "rocks_by_type": last_rocks_by_type,
                        "signatures_seen": last_scan_summary.signatures_seen,
                        "signatures_within_range": last_scan_summary.signatures_within_range,
                        "nearest_signature_m": last_scan_summary.nearest_signature_m,
                        "scanner_used": last_scan_summary.scanner_used,
                        "no_scanner": last_scan_summary.no_scanner,
                        "scans_run": last_scan_summary.scans_run,
                    }),
                );
            }
            no_targets_left = true;
            break;
        };
        let ball_id = target_obj["ball_id"]
            .as_str()
            .map(str::to_owned)
            .or_else(|| target_obj["ball_id"].as_u64().map(|n| n.to_string()))
            .context("harvest target missing ball_id")?;
        let dist = target_obj["distance"].as_f64().unwrap_or(0.0);
        if cuts_this_run > 0 && ball_id != last_ball_id && next_rock.as_ref() != Some(&ball_id) {
            ctx.options.log_decision(
                "next_rock",
                json!({"ball_id": ball_id, "distance_m": dist, "instead_of": next_rock}),
            );
            next_rock = Some(ball_id.clone());
        }
        last_ball_id = ball_id.clone();

        if !search_logged
            && let Some(ref sink) = ctx.options.log
        {
            search_logged = true;
            sink.write(
                "decision",
                "harvest_search",
                json!({
                    "wanted_kind": params.kind,
                    "search_range_m": search_range_m,
                    "found": true,
                    "selected_ball_id": ball_id,
                    "selected_distance_m": dist,
                    "total_resolved_objects": total_res,
                    "rocks_by_type": last_rocks_by_type,
                    "signatures_seen": last_scan_summary.signatures_seen,
                    "signatures_within_range": last_scan_summary.signatures_within_range,
                    "nearest_signature_m": last_scan_summary.nearest_signature_m,
                    "scanner_used": last_scan_summary.scanner_used,
                    "no_scanner": last_scan_summary.no_scanner,
                    "scans_run": last_scan_summary.scans_run,
                }),
            );
        }

        // Before the flight, on which the lasers are lit already.
        if cuts_this_run > 0 {
            refresh_harvest_lenses(
                client,
                &mut laser_ids,
                &mut lens_name,
                &mut lens_health,
                &mut no_spare_swap,
                &mut low_lens_warned,
                ctx.options,
            )
            .await?;
        }
        if shaded_rock_id.as_deref() != Some(ball_id.as_str()) {
            shaded_rock_id = None;
        }
        let early_lasers: &[Value] = if params.light_early { &laser_ids } else { &[] };
        match on_heap(|| get_into_reach(client, &target_obj, &ball_id, early_lasers, params.stand_m, ctx))
            .await
        {
            Ok(true) => shaded_rock_id = Some(ball_id.clone()),
            Ok(false) => {}
            Err(err) => {
                ctx.drop_early_beams(client, err.is::<Interrupted>()).await;
                let Some(why) = err.downcast_ref::<NoWay>().map(NoWay::to_string) else {
                    return Err(err);
                };
                if let Some(ref sink) = ctx.options.log {
                    sink.write("decision", "rock_left_out", json!({"ball_id": ball_id, "why": why}));
                }
                left_out.push(why);
                skipped_unreachable.insert(ball_id);
                continue;
            }
        }
        let went_for_shade = shaded_rock_id.as_deref() == Some(ball_id.as_str());

        let mut snap = match read_safety_snapshot(client, &ctx.limits).await {
            Ok(snap) => snap,
            Err(err) => {
                ctx.drop_early_beams(client, false).await;
                return Err(err);
            }
        };
        tell_parked_from_moving(client, &mut snap, ctx).await;
        let label = "aborted before harvest cut";
        if let Err(err) =
            verify_snapshot(client, &snap, ctx.baseline_hull_damage, &ctx.limits, ctx.options, label).await
        {
            ctx.drop_early_beams(client, err.is::<Interrupted>()).await;
            return Err(err);
        }
        let rock = Rock::see(client, &ball_id, &snap).await;
        if rock.is_some_and(|rock| used_up.iter().any(|other| other.is_at(&rock))) {
            ctx.drop_early_beams(client, false).await;
            rocks_seen.forget(&ball_id);
            haul.spent.insert(ball_id);
            continue;
        }

        let rock_type = target_obj["type_name"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(params.kind)
            .to_owned();
        let cargo_before_cut = if ctx.options.log.is_some() {
            Some(cargo_item_totals(&before_cut))
        } else {
            None
        };
        let missed_before: HashSet<String> = missed.keys().cloned().collect();
        if let Some(beat) = beat_state.as_mut() {
            beat.reset_cut_counts();
        }
        let length = Duration::from_secs(cut_duration);
        let fled_raiders = ctx.limits.flee_raiders;
        ctx.limits.flee_raiders = ctx.options.limits.flee_raiders;
        let mut live_pickup = LivePickup {
            yields: &effective_yields,
            missed: &mut missed,
            next_rock: NextRock {
                kind: params.kind,
                range_m: search_range_m,
                skip: skip_now.into_iter().chain([ball_id.clone()]).collect(),
                chosen: &mut next_rock,
                is_due: true,
            },
            beat: beat_state.as_mut(),
        };
        let cut = on_heap(|| {
            cut_many_with_pickup(
                client,
                &laser_ids,
                &ball_id,
                rock,
                length,
                &snap,
                Some(&mut live_pickup),
                ctx,
            )
        })
        .await;
        let cut = match cut {
            Ok(cut) => cut,
            // The rock stays on the list, so the next round picks it again.
            Err(err) if is_cannot_activate(&format!("{err:#}")) => {
                let until = *gives_up_on_laser.get_or_insert_with(|| Instant::now() + CAST_SETTLES);
                if Instant::now() >= until {
                    return Err(err);
                }
                ctx.limits.flee_raiders = fled_raiders;
                wait_out(client, up_to(SETTLE_LOOK, poll)).await;
                continue;
            }
            Err(err) => return Err(err),
        };
        gives_up_on_laser = None;
        if cut.used_up {
            rocks_seen.forget(&ball_id);
            used_up.extend(rock);
        }
        if let Some(why) = &cut.blocked_by {
            ctx.options.log_decision("rock_left_out", json!({"ball_id": ball_id, "why": why}));
            left_out.push(why.clone());
        }
        if cut.hit || !cut.used_up && cut.blocked_by.is_none() {
            haul.cuts += 1;
        }
        cuts_this_run += 1;
        haul.cut_seconds += cut.seconds.max(0.0);

        let stay_in_shade = went_for_shade
            && snap.is_shaded(ctx.limits.sunlit_k)
            && !snap.is_in_mild_sun(ctx.limits.sunlit_k);
        let in_shade_reach = |object: &Value| {
            !stay_in_shade || object["distance"].as_f64().is_some_and(|d| d <= PICKUP_REACH_M)
        };
        let is_ore_piece = |object: &Value| {
            parse_id_string(&object["ball_id"]).as_deref() != Some(ball_id.as_str())
                && object["type_name"].as_str().is_some_and(|name| {
                    effective_yields.contains_key(name)
                        || ghost_world::chemistry::is_known_regolith(name)
                })
        };
        let is_wanted_piece = |object: &Value| {
            parse_id_string(&object["ball_id"]).as_deref() != Some(ball_id.as_str())
                && in_shade_reach(object)
                && object["type_name"]
                    .as_str()
                    .is_some_and(|name| effective_yields.contains_key(name))
        };
        let is_other_ore_piece = |object: &Value| {
            parse_id_string(&object["ball_id"]).as_deref() != Some(ball_id.as_str())
                && in_shade_reach(object)
                && object["type_name"].as_str().is_some_and(|name| {
                    !effective_yields.contains_key(name)
                        && ghost_world::chemistry::is_known_regolith(name)
                })
        };
        let mut post_pieces = 0usize;
        let mut post_orders = 0usize;
        let mut post_timings = Vec::new();
        if let Some(why) = cut.hold_full {
            hold_full = Some(why);
        } else {
            if stay_in_shade
                && let Ok(nearby) = client
                    .call("list_nearby", json!({"distance": 4_000.0, "skip_category_ids": [2]}))
                    .await
            {
                for object in nearby["objects"].as_array().into_iter().flatten() {
                    if !is_ore_piece(object) || in_shade_reach(object) {
                        continue;
                    }
                    if let Some(id) = parse_id_string(&object["ball_id"]) {
                        let dist_m = object["distance"].as_f64().unwrap_or(0.0);
                        missed.entry(id).or_insert_with(|| {
                            format!(
                                "out of reach from shade ({dist_m:.0} m > {PICKUP_REACH_M:.0} m)"
                            )
                        });
                    }
                }
            }
            let mut picked = if !effective_yields.is_empty() {
                pick_up_with_beat(client, is_wanted_piece, &mut missed, beat_state.as_mut(), ctx).await?
            } else {
                pick_up_with_beat(client, is_other_ore_piece, &mut missed, beat_state.as_mut(), ctx).await?
            };
            if !effective_yields.is_empty() && picked.hold_full.is_none() {
                let extra =
                    pick_up_with_beat(client, is_other_ore_piece, &mut missed, beat_state.as_mut(), ctx)
                        .await?;
                picked.pieces += extra.pieces;
                picked.orders += extra.orders;
                picked.piece_timings.extend(extra.piece_timings);
                picked.hold_full = extra.hold_full;
            }
            post_pieces = picked.pieces;
            post_orders = picked.orders;
            post_timings = picked.piece_timings;
            hold_full = picked.hold_full;
        }
        let cut_pieces = cut.pieces_taken + post_pieces;
        let cut_orders = cut.take_orders + post_orders;
        let pickup_pieces: Vec<Value> = cut
            .piece_timings
            .into_iter()
            .chain(
                beat_state
                    .as_mut()
                    .map(|b| std::mem::take(&mut b.piece_timings))
                    .unwrap_or_default(),
            )
            .chain(post_timings)
            .map(|p| {
                json!({
                    "ball_id": p.ball_id,
                    "distance_m": (p.distance_m * 10.0).round() / 10.0,
                    "gone_s": (p.gone_s * 100.0).round() / 100.0,
                })
            })
            .collect();
        let pickup_mode = if params.pickup_beat { "beat" } else { "one_at_a_time" };
        let pickup_beat_s = beat_state.as_ref().and_then(BeatPickup::current_beat_s);
        let had_prior_cut = rocks_cut_before.contains(&ball_id);
        let effective_rock_state = match cut.rock_state {
            Some(RockCutState::AlreadyEmpty | RockCutState::NeverHit) if had_prior_cut => {
                Some(RockCutState::CutEmpty)
            }
            other => other,
        };
        if cut.hit || matches!(cut.rock_state, Some(RockCutState::Active | RockCutState::CutEmpty)) {
            rocks_cut_before.insert(ball_id.clone());
        }
        if cut.used_up && used_up_counted.insert(ball_id.clone()) {
            match effective_rock_state {
                Some(RockCutState::AlreadyEmpty) => already_empty_rocks += 1,
                Some(RockCutState::NeverHit) => never_hit_rocks += 1,
                Some(RockCutState::CutEmpty | RockCutState::Active) | None => cut_empty_rocks += 1,
            }
        }
        haul.pieces_taken += cut_pieces;
        let after_cut = client.call("list_cargo", json!({})).await.ok();
        if let Some(cargo) = &after_cut {
            let mut cut_vol_m3 = 0.0_f64;
            if let (Some(free_before), Some(free_after)) = (
                total_accepting_free_m3(&before_cut, params.kind),
                total_accepting_free_m3(cargo, params.kind),
            ) {
                cut_vol_m3 = cut_vol_m3.max((free_before - free_after).max(0.0));
            }
            if cut_vol_m3 <= 1e-6 {
                let before_map = cargo_item_totals(&before_cut);
                let after_map = cargo_item_totals(cargo);
                let item_vol: f64 = after_map
                    .iter()
                    .map(|(name, (_, after_vol, _))| {
                        let before_vol = before_map.get(name).map(|(_, v, _)| *v).unwrap_or(0.0);
                        (after_vol - before_vol).max(0.0)
                    })
                    .sum();
                cut_vol_m3 = cut_vol_m3.max(item_vol);
            }
            if cut_vol_m3 > 1e-6 {
                max_cut_vol_m3 = max_cut_vol_m3.max(cut_vol_m3);
            }
        }
        if let (Some(sink), Some(before_map), Some(cargo)) = (&ctx.options.log, cargo_before_cut, &after_cut) {
            let after_map = cargo_item_totals(cargo);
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
            let cut_missed: BTreeMap<&String, &String> = missed
                .iter()
                .filter(|(id, _)| !missed_before.contains(*id))
                .collect();
            sink.write(
                "decision",
                "mining_cycle",
                json!({
                    "cut_index": haul.cuts,
                    "rock_type": rock_type,
                    "rock_ball_id": ball_id,
                    "ore_type": if ore_names.is_empty() { None } else { Some(ore_names.join(",")) },
                    "ore_extracted": ore_extracted,
                    "total_volume_m3": total_vol_m3,
                    "total_kg": total_kg,
                    "total_units": total_units,
                    "laser_count": laser_count,
                    "lasers_ready": laser_ids.len(),
                    "lasers_fired": cut.lasers_fired,
                    "laser_module_ids": &laser_ids,
                    "laser_module_types": laser_module_types,
                    "lens": lens_name,
                    "lens_health": lens_health,
                    "beam_seconds": cut.seconds,
                    "beam_moves": cut.moves,
                    "beam_hit": cut.hit,
                    "waited_s": cut.waited_s,
                    "used_up": cut.used_up,
                    "coolant_dry": cut.coolant_dry,
                    "heat_rests": cut.heat_rests,
                    "rock_state": effective_rock_state.map(RockCutState::as_str),
                    "initial_solid": cut.initial_solid,
                    "final_solid": cut.final_solid,
                    "pieces_taken": cut_pieces,
                    "pieces_taken_while_cutting": cut.pieces_taken,
                    "pickup_mode": pickup_mode,
                    "pickup_beat_s": pickup_beat_s,
                    "pickup_orders": cut_orders,
                    "pickup_pieces": pickup_pieces,
                    "pieces_missed": cut_missed,
                    "hold_full": hold_full,
                }),
            );
        }
        let now_worth = if !effective_yields.is_empty() {
            after_cut
                .as_ref()
                .map(|cargo| cargo_yield_worth(cargo, &effective_yields))
                .unwrap_or(before)
        } else {
            before + cut_pieces as f64
        };
        gained = (now_worth - before).max(0.0);
        if is_debris(&target_obj) || cut_pieces == 0 {
            if !is_debris(&target_obj) && cut.heat_rests > 0 && !cut.used_up {
                let count = heat_zero_cuts.entry(ball_id.clone()).or_insert(0);
                *count += 1;
                if *count >= 2 {
                    haul.spent.insert(ball_id.clone());
                }
            } else {
                haul.spent.insert(ball_id.clone());
                if params.min_pieces_per_min.is_some() && cut.hit && !cut.used_up && !is_debris(&target_obj) {
                    haul.slow_rocks += 1;
                }
            }
        } else if let Some(min_rate) = params
            .min_pieces_per_min
            .filter(|rate| rate.is_finite() && *rate > 0.0)
            && hold_full.is_none()
            && !cut.used_up
        {
            let last_cuts = rock_yield.entry(ball_id.clone()).or_default();
            last_cuts.push_back((cut_pieces, cut.seconds.max(0.0)));
            let mut cut_s: f64 = last_cuts.iter().map(|(_, seconds)| seconds).sum();
            while let Some((_, oldest_s)) = last_cuts.front()
                && cut_s - oldest_s >= MIN_YIELD_SAMPLE_S
            {
                cut_s -= oldest_s;
                last_cuts.pop_front();
            }
            if cut_s >= MIN_YIELD_SAMPLE_S {
                let pieces: usize = last_cuts.iter().map(|(pieces, _)| pieces).sum();
                let rate_per_min = (pieces as f64) * 60.0 / cut_s;
                if rate_per_min < min_rate {
                    haul.spent.insert(ball_id.clone());
                    haul.slow_rocks += 1;
                    let why = format!(
                        "slow rock: {rate_per_min:.1} pieces/min < {min_rate:.1} ({pieces} piece(s) in the last {cut_s:.0} s)"
                    );
                    ctx.options.log_decision(
                        "rock_left_slow",
                        json!({
                            "ball_id": ball_id,
                            "pieces": pieces,
                            "cut_seconds": cut_s,
                            "pieces_per_min": rate_per_min,
                            "min_pieces_per_min": min_rate,
                        }),
                    );
                    left_out.push(why);
                }
            }
        }
        if gained <= 0.0 {
            let mut other_dropped: Vec<String> = Vec::new();
            if !effective_yields.is_empty() {
                if let Some(cargo) = &after_cut {
                    let after_map = cargo_item_totals(cargo);
                    for name in after_map.keys() {
                        if !effective_yields.contains_key(name)
                            && ghost_world::chemistry::is_known_regolith(name)
                            && !other_dropped.iter().any(|existing| existing == name)
                        {
                            other_dropped.push(name.clone());
                        }
                    }
                }
                if let Ok(nearby) = client
                    .call("list_nearby", json!({"distance": search_range_m}))
                    .await
                    && let Some(objs) = nearby["objects"].as_array()
                {
                    for obj in objs {
                        if parse_id_string(&obj["ball_id"]).as_deref() == Some(ball_id.as_str()) {
                            continue;
                        }
                        if let Some(name) = obj["type_name"].as_str()
                            && !effective_yields.contains_key(name)
                            && ghost_world::chemistry::is_known_regolith(name)
                            && !other_dropped.iter().any(|existing| existing == name)
                        {
                            other_dropped.push(name.to_owned());
                        }
                    }
                }
            }
            for name in &other_dropped {
                if !dropped_other_ore.iter().any(|existing| existing == name) {
                    dropped_other_ore.push(name.clone());
                }
            }
            if cut_pieces == 0 || !other_dropped.is_empty() {
                last_cut_why = Some(zero_gain_cut_reason(
                    &other_dropped,
                    &effective_yields,
                    cut.used_up,
                    effective_rock_state,
                    missed.len(),
                    cut.seconds,
                ));
            }
        }
        haul.seconds = (earlier + started.elapsed()).as_secs_f64();
        ctx.options.progress.set(&haul);
        if want_stock.is_some_and(|target| gained >= target) || hold_full.is_some() {
            break;
        }
    }
    let Haul { cuts, pieces_taken, slow_rocks, .. } = haul;

    if gained <= 0.0
        && let Some(full) = &hold_full
    {
        bail!("harvest of \"{}\" brought nothing aboard in {cuts} cut(s): {full}", params.kind);
    }
    if cuts == 0 && (gained == 0.0 || !left_out.is_empty()) && !is_low_on_fuel {
        let seen_summary = if last_rocks_by_type.is_empty() {
            "none".to_owned()
        } else {
            last_rocks_by_type
                .iter()
                .map(|(k, v)| format!("{k}:{v}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let nearest_sig_note = last_scan_summary
            .nearest_signature_m
            .map(|d| format!(", nearest_sig={:.1} km", d / 1_000.0))
            .unwrap_or_default();
        let scanner_note = if last_scan_summary.no_scanner
            && last_scan_summary.signatures_within_range > 0
        {
            ", no_scanner"
        } else {
            ""
        };
        let used_up_count = used_up
            .len()
            .max(already_empty_rocks + never_hit_rocks + cut_empty_rocks);
        let used_up_note = match used_up_count {
            0 => String::new(),
            n => format!(
                "; {n} place(s) with nothing left to cut{}",
                format_used_up_breakdown(already_empty_rocks, never_hit_rocks, cut_empty_rocks)
            ),
        };
        let left_out_note = left_out.last().map_or_else(String::new, |why| {
            format!("; {} left out, the last because {why}", left_out.len())
        });
        let all_approach_blocked = used_up_count == 0
            && !left_out.is_empty()
            && left_out.iter().all(|why| {
                why.contains("blocked")
                    || why.contains("something is in the way")
                    || why.contains("no_way_round")
                    || why.contains("flight ended short")
                    || why.contains("travel ended")
                    || why.contains("did not end in time")
            });
        if all_approach_blocked {
            bail!(
                "harvest of \"{}\" blocked within {:.0} km (saw {}{left_out_note}; scans={}, unresolved_sigs={}/{}{nearest_sig_note}{scanner_note})",
                params.kind,
                search_range_m / 1_000.0,
                seen_summary,
                last_scan_summary.scans_run,
                last_scan_summary.signatures_within_range,
                last_scan_summary.signatures_seen,
            );
        }
        bail!(
            "no harvestable \"{}\" targets found within {:.0} km (saw {}{used_up_note}{left_out_note}; scans={}, unresolved_sigs={}/{}{nearest_sig_note}{scanner_note})",
            params.kind,
            search_range_m / 1_000.0,
            seen_summary,
            last_scan_summary.scans_run,
            last_scan_summary.signatures_within_range,
            last_scan_summary.signatures_seen,
        );
    }
    if gained <= 0.0 && !is_low_on_fuel {
        let why_note = last_cut_why
            .as_deref()
            .map_or_else(String::new, |w| format!(": {w}"));
        if let Some(target) = want_stock {
            bail!(
                "harvest of \"{}\" yielded 0 wanted stock after {cuts} cut(s) (target {:.1}){why_note}",
                params.kind,
                target
            );
        }
        bail!(
            "harvest of \"{}\" yielded nothing aboard after {cuts} cut(s){why_note}",
            params.kind
        );
    }
    if let Some(target) = want_stock
        && gained < target
        && hold_full.is_none()
        && no_targets_left
        && slow_rocks == 0
    {
        let used_up_count = used_up
            .len()
            .max(already_empty_rocks + never_hit_rocks + cut_empty_rocks);
        let used_up_note = match used_up_count {
            0 => String::new(),
            n => format!(
                " ({n} place(s) with nothing left to cut{})",
                format_used_up_breakdown(already_empty_rocks, never_hit_rocks, cut_empty_rocks)
            ),
        };
        let scanner_note = if last_scan_summary.no_scanner
            && last_scan_summary.signatures_within_range > 0
        {
            "; no_scanner"
        } else {
            ""
        };
        let left_out_note = left_out.last().map_or_else(String::new, |why| {
            format!("; {} left out, the last because {why}", left_out.len())
        });
        bail!(
            "harvest of \"{}\" ended short of stock ({gained:.1} / {target:.1} after {cuts} cut(s), {pieces_taken} piece(s)): nothing left to cut within {:.1} km{used_up_note}{scanner_note}{left_out_note}",
            params.kind,
            search_range_m / 1_000.0,
        );
    }

    let reason = if is_low_on_fuel {
        Some("low_fuel")
    } else if no_targets_left && slow_rocks > 0 {
        Some("only_slow_rocks_left")
    } else {
        None
    };
    let summary = json!({
        "kind": params.kind,
        "reason": reason,
        "target_ball_id": last_ball_id,
        "laser_module_id": laser.module_id,
        "laser_module_ids": &laser_ids,
        "lasers_ready": laser_ids.len(),
        "cuts": cuts,
        "pieces_taken": pieces_taken,
        "gained_stock": gained,
        "target_stock": params.stock,
        "hold_full": hold_full,
        "dropped_other_ore": dropped_other_ore,
        "last_cut_why": last_cut_why,
    });
    ctx.options.log_decision("harvest_done", summary.clone());
    Ok(summary)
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

pub(crate) fn is_cannot_activate(reason: &str) -> bool {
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
    ctx.limits.flee_raiders = true;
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
    // All the way, because the rift may have been at the very end of that range from there.
    go_back(client, 1_000.0, ctx).await?;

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
    let poll = ctx.options.poll_interval;
    let mut patience = Patience::new(max_polls, poll);
    let mut ready = Patience::new(24, poll);

    loop {
        if Instant::now() >= deadline || want.is_some_and(|w| crude >= w) {
            break;
        }
        let snap = read_safety_snapshot(client, &ctx.limits).await?;
        if let Err(reasons) = check_step_snapshot(
            client,
            &snap,
            ctx.baseline_hull_damage,
            &ctx.limits,
            ctx.options,
        ) {
            let _ = client
                .call("stop_mining", json!({"module_id": extractor}))
                .await;
            return Err(break_off(client, "aborted during extract", &reasons).await);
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
                if !patience.wait(client, &["beam_failed"], poll).await {
                    break;
                }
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
                if is_cannot_activate(&text) || is_too_hot(&text) {
                    let beam = client
                        .call("get_beam_state", json!({"module_id": extractor}))
                        .await
                        .unwrap_or_default();
                    let cooled_s = beam["heat"]["release_in_s"].as_f64().unwrap_or(0.0);
                    let wait = Duration::try_from_secs_f64(cooled_s).unwrap_or(poll).max(SOON);
                    let _cooling = ctx.options.log.as_ref().map(|log| crate::telemetry::Interval::new(
                        log, crate::telemetry::Wait::ThermalRecovery, json!({"expected_duration_ms":wait.as_millis(),"until":"beam_ready"})
                    ));
                    if ready.wait(client, &[], wait.min(poll)).await {
                        retries += 1;
                        crude = count_crude_matter(client).await.unwrap_or(crude);
                        continue;
                    }
                }
                return Err(err);
            }
        }
    }

    let mut cast_escaped = false;
    if cast_away != Some(false) {
        if let Some(tid) = cast_target_id {
            crate::exec::cast::execute_cast_escape_sequence(
                client,
                json!({"target_id": tid}),
                &format!("rift_extract:target_id:{tid}"),
                ctx.options,
            )
            .await?;
            cast_escaped = true;
        } else if let Some(pt) = return_to.or(cast_to) {
            let here = read_safety_snapshot(client, &ctx.limits)
                .await
                .ok()
                .and_then(|s| s.position)
                .unwrap_or([0.0; 3]);
            let dist = ghost_world::shapes::norm(ghost_world::shapes::sub(pt, here));
            crate::exec::cast::execute_cast_escape_sequence(
                client,
                json!({"target_id": 0, "x": pt[0], "y": pt[1], "z": pt[2], "distance": dist}),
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

    #[test]
    fn format_used_up_breakdown_lists_only_nonzero_categories() {
        assert_eq!(format_used_up_breakdown(0, 0, 0), "");
        assert_eq!(format_used_up_breakdown(1, 0, 0), " (1 already_empty)");
        assert_eq!(format_used_up_breakdown(0, 2, 0), " (2 never_hit)");
        assert_eq!(format_used_up_breakdown(0, 0, 1), " (1 cut_empty)");
        assert_eq!(
            format_used_up_breakdown(1, 1, 2),
            " (1 already_empty, 1 never_hit, 2 cut_empty)"
        );
    }

    #[test]
    fn zero_gain_cut_reason_preserves_short_cut_and_missed_pieces_when_not_used_up() {
        let mut yields = BTreeMap::new();
        yields.insert("Pyroxenite".to_owned(), 1.0);
        // Short aborted cut (0.46 s, beam_hit=false, used_up=false): keeps "laser ran 0.5s (nothing cut)".
        assert_eq!(
            zero_gain_cut_reason(&[], &yields, false, Some(RockCutState::NeverHit), 0, 0.46),
            "laser ran 0.5s (nothing cut)"
        );
        // Missed pieces when not used_up: keeps "missed 2 piece(s)".
        assert_eq!(
            zero_gain_cut_reason(&[], &yields, false, Some(RockCutState::NeverHit), 2, 20.0),
            "missed 2 piece(s)"
        );
        // Full-duration cut that never hit without running out reports never_hit.
        assert_eq!(
            zero_gain_cut_reason(&[], &yields, false, Some(RockCutState::NeverHit), 0, 20.0),
            "rock never_hit by beam in 20.0s"
        );
        // Used-up outcomes distinguish already_empty, never_hit, and cut_empty.
        assert_eq!(
            zero_gain_cut_reason(&[], &yields, true, Some(RockCutState::AlreadyEmpty), 0, 5.0),
            "rock already_empty (0 solid)"
        );
        assert_eq!(
            zero_gain_cut_reason(&[], &yields, true, Some(RockCutState::NeverHit), 0, 5.0),
            "rock never_hit by beam"
        );
        assert_eq!(
            zero_gain_cut_reason(&[], &yields, true, Some(RockCutState::CutEmpty), 0, 5.0),
            "rock cut_empty (depleted)"
        );
    }
}

