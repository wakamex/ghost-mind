//! Multi-rock stock/yield mining (`Harvest`) and Crude Rift extraction (`Extract`) executors.
//!
//! Certifies beam corridors via `ghost_world::safety_filter`, checks laser lens availability
//! before mining, tracks cargo yield progress across cuts, and looks out for danger all the while.

use crate::exec::ExecContext;
use crate::exec::beam::{Rock, cut};
use crate::exec::escape::break_off;
use crate::exec::gate::{check_signals, check_step_snapshot, verify_snapshot};
use crate::exec::flight::{break_cloak, ensure_uncloaked, is_cloak_refusal, wait_for_flight_unsuppressed};
use crate::exec::leap::coast_tau_s;
use crate::exec::nav::{
    NoWay, cast_out_cold_space, fly_into_shade, go_beside, order_flight, safe_unit_toward, travel_near,
    travel_point_multihop,
};
use crate::exec::pace::{FIRST_OBJECT, Patience, SOON, arrival_due, up_to};
use crate::exec::pickup::pick_up;
use crate::resolve::{
    ResolvedModule, compute_anti_sun_shade_point, parse_vec3, resolve_mining_modules, resolve_target,
};
use crate::runner::{POINT_GAP_M, on_heap};
use crate::safety::{
    SafetySnapshot, read_safety_snapshot,
    verify_unknown_player_speeds,
};
use crate::step::{Step, Target};
use anyhow::{Context, Result, bail};
use ghost_world::shapes::{Sphere, Vec3, add, norm, parse_id_string, scale, sub};
use gmind_client::GhostClient;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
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

/// Selects an online Cutting Laser / mining module that has a loaded lens (preferring highest
/// lens health) or a spare lens in cargo. When some online lasers are empty and another has a lens,
/// logs `harvest_laser_skipped` and returns the lensed laser instead of failing the mission.
/// Silently accepts a laser when `list_charges` is unsupported (empty/mock client).
pub(crate) async fn select_mining_module_with_lens(
    client: &mut impl GhostClient,
    options: Option<&crate::runner::RunOptions>,
) -> Result<ResolvedModule> {
    let all = resolve_mining_modules(client).await?;
    let has_online = all.iter().any(|m| m.online);
    let candidates: Vec<ResolvedModule> = if has_online {
        all.into_iter().filter(|m| m.online).collect()
    } else {
        all
    };

    // Rank: 0 = loaded lens (prefer higher health), 1 = spare lens available, 2 = mock/unsupported.
    let mut usable: Vec<(u8, f64, Option<String>, ResolvedModule)> = Vec::new();
    let mut skipped: Vec<Value> = Vec::new();

    for laser in candidates {
        match client
            .call("list_charges", json!({"module_id": laser.module_id}))
            .await
        {
            Ok(charges) if charges.as_object().is_some_and(|m| !m.is_empty()) => {
                let loaded = !charges["loaded"].is_null();
                let spare = charges["available"]
                    .as_array()
                    .is_some_and(|a| !a.is_empty());
                if loaded {
                    let lens_name = charges["loaded"]["type_name"]
                        .as_str()
                        .or_else(|| charges["loaded"]["name"].as_str())
                        .map(str::to_owned);
                    let health = charges["loaded"]["health"].as_f64().unwrap_or(0.0);
                    usable.push((0, health, lens_name, laser));
                } else if spare {
                    usable.push((1, 0.0, None, laser));
                } else {
                    skipped.push(laser.module_id);
                }
            }
            _ => usable.push((2, 0.0, None, laser)),
        }
    }

    if usable.is_empty() {
        bail!("Cutting Laser has no loaded lens and no spare lens in cargo");
    }

    usable.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
    let (rank, health, lens_name, chosen) = usable.remove(0);
    if !skipped.is_empty()
        && let Some(opts) = options
    {
        opts.log_decision(
            "harvest_laser_skipped",
            json!({
                "skipped_module_ids": skipped,
                "selected_module_id": chosen.module_id,
                "selected_lens": lens_name,
                "selected_lens_health": if rank == 0 { Some(health) } else { None },
            }),
        );
        opts.say(&format!(
            "harvest: {} online Cutting Laser(s) have no lens; mining with module {}",
            skipped.len(),
            chosen.module_id
        ));
    }
    Ok(chosen)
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

/// Whether `kind` harvests non-ore salvage debris rather than asteroid ore/regoliths.
pub(crate) fn is_debris_harvest_kind(kind: &str) -> bool {
    kind.to_ascii_lowercase().contains("debris")
}

/// Whether a cargo container from `list_cargo` can accept the yield of harvesting `kind`.
///
/// General (`dedicated != true`) holds accept everything. Dedicated `Ore Hold`s accept
/// asteroid ore (and fill first with it), while non-ore salvage debris requires a general hold
/// and other dedicated holds (such as Crude Matter Hold or Fuel Bay) cannot take asteroid ore.
pub(crate) fn hold_accepts_harvest(hold: &Value, kind: &str) -> bool {
    if hold["dedicated"] != true {
        return true;
    }
    if is_debris_harvest_kind(kind) {
        return false;
    }
    hold["name"]
        .as_str()
        .is_some_and(|n| n.to_ascii_lowercase().contains("ore hold"))
}

/// Whether a mission step between transit and `Step::Harvest` can legitimately free cargo room,
/// rearrange containers, or switch to another hull before mining begins.
pub(crate) fn step_may_change_hold_room(step: &Step) -> bool {
    matches!(
        step,
        Step::BoardShip { .. }
            | Step::CanPut { .. }
            | Step::Dock { .. }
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
const HARVEST_HOLD_RESERVE_M3: f64 = 1.0;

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
pub(crate) fn harvest_hold_room_error(cargo: &Value, kind: &str) -> Option<String> {
    harvest_hold_room_error_with_reserve(cargo, kind, HARVEST_HOLD_RESERVE_M3)
}

/// Same as [`harvest_hold_room_error`], requiring at least `min_free_m3` free in an accepting
/// hold (used inside the cutting loop so the next cut never overfills past the ~1 m3 reserve).
pub(crate) fn harvest_hold_room_error_with_reserve(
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

/// Where the ship last saw each rock from. The game lists only what the ship has a clear line to. Neither rocks
/// nor what hides them move, so a rock that is not listed from the same place again is gone.
#[derive(Debug, Default)]
pub struct RocksSeen(Mutex<HashMap<String, RockSeen>>);

#[derive(Debug)]
struct RockSeen {
    system: u64,
    from: Vec3,
    at: SystemTime,
    /// The rock as the game listed it.
    listed: Value,
}

impl RocksSeen {
    /// Keeps the rocks in a `listing`, except those that the harvest is done with.
    fn keep(&self, system: u64, from: Vec3, listing: &Value, spent: &BTreeSet<String>) {
        let mut seen = self.0.lock().expect("nothing panics while holding it");
        let objects = listing["objects"].as_array().into_iter().flatten();
        for rock in objects.filter(|object| object["category_name"] == "Asteroid") {
            if let Some(id) = parse_id_string(&rock["ball_id"]).filter(|id| !spent.contains(id)) {
                seen.insert(id, RockSeen { system, from, at: SystemTime::now(), listed: rock.clone() });
            }
        }
    }

    /// The rocks of this system, with the distance by way of the place that each was seen from.
    fn listing(&self, system: u64, here: Vec3) -> Value {
        let seen = self.0.lock().expect("nothing panics while holding it");
        let today = server_day(SystemTime::now());
        let known = seen.values().filter(|rock| rock.system == system && server_day(rock.at) == today);
        let known = known.map(|rock| {
            let mut listed = rock.listed.clone();
            let from_there_m = listed["distance"].as_f64().unwrap_or(0.0);
            listed["distance"] = json!(norm(sub(rock.from, here)) + from_there_m);
            listed
        });
        json!({"objects": known.collect::<Vec<_>>()})
    }

    fn forget(&self, ball_id: &str) -> Option<Vec3> {
        let mut seen = self.0.lock().expect("nothing panics while holding it");
        seen.remove(ball_id).map(|rock| rock.from)
    }
}

/// Counts the days from one restart of the server to the next, at 11:00 UTC. All rocks are other ones after it.
fn server_day(time: SystemTime) -> u64 {
    let since = time.duration_since(UNIX_EPOCH).unwrap_or_default();
    since.saturating_sub(Duration::from_secs(11 * 3_600)).as_secs() / 86_400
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
    scans_run: usize,
    signatures_seen: usize,
    signatures_within_range: usize,
    nearest_signature_m: Option<f64>,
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
    pub search_range_m: Option<f64>,
    pub require_clear_exit: Option<&'a [Value]>,
}

/// Runs a directional scan and returns once it has ended, which takes the game 7.2 s and after which
/// what it found is listed. False when the game does not take it.
async fn run_scan(client: &mut impl GhostClient, args: Value, ctx: &mut ExecContext<'_>) -> Result<bool> {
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
#[cfg(test)]
pub(crate) fn check_scan(client: &impl GhostClient, ended: &Value) -> Result<()> {
    check_scan_within(client, ended, SCAN_LONGEST)
}

/// Same as [`check_scan`], restricting notify `game_message` lookup to `within` (call-scoped) so a
/// stale notification from an earlier scan or cloak refusal cannot attach to a later unrelated error.
pub(crate) fn check_scan_within(client: &impl GhostClient, ended: &Value, within: Duration) -> Result<()> {
    let (outcome, reason) = (&ended["payload"]["outcome"], &ended["payload"]["reason"]);
    if outcome != "failed" || reason == "NOT_ENOUGH_ENERGY" {
        return Ok(());
    }
    let told = client.recent_events("game_message", within).unwrap_or_default();
    let note = told.iter().rev().map(|message| &message["payload"]).find(|told| told["kind"] == "notify");
    let texts = [Some(reason), note.map(|told| &told["text"])].into_iter().flatten().filter_map(Value::as_str);
    bail!("the scan failed: {}", texts.collect::<Vec<_>>().join(": "))
}

/// Starts a directional scan as soon as the game lets the ship (ending any post-gate-jump cloak
/// first), and returns how long to wait for its end at most.
pub(crate) async fn start_scan(
    client: &mut impl GhostClient,
    args: Value,
    ctx: &mut ExecContext<'_>,
) -> Result<Duration> {
    ensure_uncloaked(client, ctx, "directional scan").await?;
    wait_for_flight_unsuppressed(client, ctx.options).await;
    // Forgets a scan that ended before this one.
    let _ = client.wait_event(&[], Duration::ZERO).await;
    client.call("directional_scan", args).await?;
    Ok(up_to(SCAN_LONGEST, ctx.options.poll_interval))
}

/// Tells parked players from moving ones, which takes two looks at ships whose speed the game does not
/// give. That matters only where their distance and speed decide.
pub(super) async fn tell_parked_from_moving(
    client: &mut impl GhostClient,
    snap: &mut SafetySnapshot,
    ctx: &mut ExecContext<'_>,
) {
    if ctx.limits.parked_ok
        && snap.nearby_players.iter().any(|p| !p.speed_known)
        && snap.danger.is_none()
    {
        let sample_wait = up_to(Duration::from_secs(2), ctx.options.poll_interval);
        verify_unknown_player_speeds(client, snap, &mut ctx.observed_ship_samples, sample_wait).await;
    }
}

/// Flies toward `ball_id`, most of a long way by Leap, and waits until the ship is within `arrive_range_m`
/// (or comes to rest), checking in-flight safety on every poll, so `start_mining` and
/// `take` never fire prematurely from out of range. Goes to its safest side when players make the near one
/// dangerous.
pub(crate) async fn approach_object_for_harvest(
    client: &mut impl GhostClient,
    ball_id: &str,
    fly_gap_m: f64,
    arrive_range_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let near_side = |body: &Sphere, here: Vec3| {
        add(body.center, scale(safe_unit_toward(body.center, here), body.radius + fly_gap_m))
    };
    if on_heap(|| go_beside(client, ball_id, near_side, arrive_range_m, ctx)).await? {
        return Ok(());
    }
    travel_near(client, ball_id, fly_gap_m, ctx).await?;
    wait_for_flight_unsuppressed(client, ctx.options).await;
    let flight = json!({"ball_id": ball_id, "distance": fly_gap_m, "go_around": true});
    order_flight(client, flight).await.context("fly_to harvest object failed")?;

    let tau_s = coast_tau_s(client).await;
    let poll = ctx.options.poll_interval;
    let mut patience = Patience::new(ctx.options.max_flight_polls.max(1), poll);
    let mut wait = SOON.min(poll);
    loop {
        check_signals(client, ctx.options, &ctx.limits, "harvest approach", true).await?;
        if !patience.wait(client, &["came_to_rest", "collision"], wait).await {
            let _ = client.call("stop", json!({})).await;
            return Err(NoWay("the approach did not end in time".into()).into());
        }

        let mut snap = read_safety_snapshot(client, &ctx.limits).await?;
        tell_parked_from_moving(client, &mut snap, ctx).await;
        verify_snapshot(
            client,
            &snap,
            ctx.baseline_hull_damage,
            &ctx.limits,
            ctx.options,
            "aborted while approaching harvest target",
        )
        .await?;

        wait = poll;
        if let Ok(dir) = client.call("get_direction", json!({"ball_id": ball_id})).await
            && let Some(cur_dist) = dir["distance"]
                .as_f64()
                .or_else(|| dir["centre_distance"].as_f64())
        {
            if cur_dist <= arrive_range_m {
                return Ok(());
            }
            let (left_m, within_m) = (cur_dist - fly_gap_m, arrive_range_m - fly_gap_m);
            wait = arrival_due(left_m, within_m, snap.speed, tau_s, poll);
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
}

/// Whether `object` is a piece of a container that was cut open.
fn is_debris(object: &Value) -> bool {
    object["group_name"] == "Cuttable Container Debris"
}

/// How near to a rock's surface the ship cuts it, so that it can also take what breaks off.
pub(crate) const CUT_REACH_M: f64 = 2_500.0;

/// Brings the ship to where it can cut `rock` and take what the cut breaks off, or fails with [`NoWay`].
async fn get_into_reach(
    client: &mut impl GhostClient,
    rock: &Value,
    ball_id: &str,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let is_debris = is_debris(rock);
    let (arrive_range_m, fly_gap_m) = if is_debris { (250.0, 180.0) } else { (CUT_REACH_M, 1_500.0) };
    let mut left_m = rock["distance"].as_f64().unwrap_or(0.0);
    if left_m <= arrive_range_m {
        return Ok(());
    }
    let sunlit_k = ctx.limits.sunlit_k;
    let snap = ctx.look(client, "choosing a side of the rock").await?;
    // Where the sun is hot, the shaded side first, so that the ship arrives in cover.
    let shade = if is_debris || snap.is_in_mild_sun(sunlit_k) {
        None
    } else {
        compute_anti_sun_shade_point(client, ball_id, ROCK_CLEARANCE_M).await.ok()
    };
    if let Some(place) = shade.filter(|place| place.distance_from_ship_m > 300.0) {
        let point = place.shade_point;
        if !go_beside(client, ball_id, |_, _| point, arrive_range_m, ctx).await? {
            // A ship in some other shadow cannot tell how hot the sun is here. When it turns out to be mild, it
            // is enough to have the rock in reach.
            let behind_m = norm(sub(point, place.target_centre)) - place.target_radius_m;
            let in_reach_m = arrive_range_m - behind_m - 2.0 * POINT_GAP_M;
            let gaps_m = [in_reach_m, 150.0].into_iter().skip(usize::from(!snap.is_shaded(sunlit_k)));
            for gap_m in gaps_m {
                let flown = fly_into_shade(client, place.clone(), ROCK_CLEARANCE_M, gap_m, ctx).await?;
                if flown["shaded"] == true {
                    break;
                }
            }
        }
        let way = client.call("get_direction", json!({"ball_id": ball_id})).await;
        left_m = way.ok().and_then(|way| way["distance"].as_f64()).unwrap_or(left_m);
    }
    if left_m > arrive_range_m {
        on_heap(|| approach_object_for_harvest(client, ball_id, fly_gap_m, arrive_range_m, ctx)).await?;
    }
    Ok(())
}

/// How far a harvest has come.
#[derive(Default, Serialize, Deserialize)]
struct Haul {
    /// What the hold was worth when it began.
    before: Option<f64>,
    cuts: usize,
    pieces_taken: usize,
    seconds: f64,
    /// Cumulative seconds spent actively cutting rock (used for `max_rock_s`, excluding travel/scan).
    #[serde(default)]
    cut_seconds: f64,
    /// Rocks that are not worth another cut. Uses `BTreeSet` so progress JSON serialization is
    /// deterministic across retries and does not falsely reset consecutive failure counts.
    spent: BTreeSet<String>,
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

    let laser = select_mining_module_with_lens(client, Some(ctx.options)).await?;
    let MiningFitInfo {
        laser_count,
        laser_module_types,
        lens_name,
        lens_health,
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
    let mut hold_full: Option<String> = None;
    let mut used_up: Vec<Rock> = Vec::new();
    let mut left_out: Vec<String> = Vec::new();
    let rocks_seen = &ctx.options.rocks_seen;
    let mut last_cut_why: Option<String> = None;
    let mut dropped_other_ore: Vec<String> = Vec::new();
    let mut last_ball_id = String::new();
    let cut_duration = params.cut_s.unwrap_or(DEFAULT_CUT_S).max(1);
    let search_range_m = params
        .search_range_m
        .unwrap_or(DEFAULT_HARVEST_SEARCH_RANGE_M)
        .max(2_500.0);
    let mut belt_scanned = false;
    let mut last_scan_summary = BeltScanSummary::default();
    let mut last_rocks_by_type: BTreeMap<String, usize> = BTreeMap::new();
    let mut search_logged = false;

    let poll = ctx.options.poll_interval;
    let mut empty_nearby_retries = 0u32;
    let mut max_cut_vol_m3 = 0.0_f64;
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
        let before_cut = client.call("list_cargo", json!({})).await?;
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
        let mut overview: Option<Value> = None;
        let mut pick = find_harvest_target(
            &nearby,
            params.kind,
            explicit_ball_id.as_deref(),
            &haul.spent,
            search_range_m,
        );
        if pick.is_none()
            && let Ok(ov) = client.call("list_overview", json!({"limit": 200})).await
        {
            pick = find_harvest_target(
                &ov,
                params.kind,
                explicit_ball_id.as_deref(),
                &haul.spent,
                search_range_m,
            );
            overview = Some(ov);
        }
        if pick.is_none()
            && let Some((system, here)) = place
            && let known = rocks_seen.listing(system, here)
            && let Some(rock) =
                find_harvest_target(&known, params.kind, explicit_ball_id.as_deref(), &haul.spent, search_range_m)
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
                &haul.spent,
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
                        "scans_run": last_scan_summary.scans_run,
                    }),
                );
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
                    "scans_run": last_scan_summary.scans_run,
                }),
            );
        }

        if let Err(err) = on_heap(|| get_into_reach(client, &target_obj, &ball_id, ctx)).await {
            let Some(why) = err.downcast_ref::<NoWay>().map(NoWay::to_string) else {
                return Err(err);
            };
            if let Some(ref sink) = ctx.options.log {
                sink.write("decision", "rock_left_out", json!({"ball_id": ball_id, "why": why}));
            }
            left_out.push(why);
            haul.spent.insert(ball_id);
            continue;
        }

        let mut snap = read_safety_snapshot(client, &ctx.limits).await?;
        tell_parked_from_moving(client, &mut snap, ctx).await;
        verify_snapshot(client, &snap, ctx.baseline_hull_damage, &ctx.limits, ctx.options, "aborted before harvest cut").await?;
        let rock = Rock::see(client, &ball_id, &snap).await;
        if rock.is_some_and(|rock| used_up.iter().any(|other| other.is_at(&rock))) {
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
        let length = Duration::from_secs(cut_duration);
        ctx.limits.flee_raiders = ctx.options.limits.flee_raiders;
        let cut = on_heap(|| cut(client, &laser.module_id, &ball_id, rock, length, &snap, ctx)).await?;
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
        haul.cut_seconds += cut.seconds.max(0.0);

        let is_wanted_piece = |object: &Value| {
            parse_id_string(&object["ball_id"]).as_deref() != Some(ball_id.as_str())
                && object["type_name"]
                    .as_str()
                    .is_some_and(|name| effective_yields.contains_key(name))
        };
        let is_other_ore_piece = |object: &Value| {
            parse_id_string(&object["ball_id"]).as_deref() != Some(ball_id.as_str())
                && object["type_name"].as_str().is_some_and(|name| {
                    !effective_yields.contains_key(name)
                        && ghost_world::chemistry::is_known_regolith(name)
                })
        };
        let missed_before: HashSet<String> = missed.keys().cloned().collect();
        let mut picked = if !effective_yields.is_empty() {
            pick_up(client, is_wanted_piece, &mut missed, ctx).await?
        } else {
            pick_up(client, is_other_ore_piece, &mut missed, ctx).await?
        };
        if !effective_yields.is_empty() && picked.hold_full.is_none() {
            let extra = pick_up(client, is_other_ore_piece, &mut missed, ctx).await?;
            picked.pieces += extra.pieces;
            picked.hold_full = extra.hold_full;
        }
        haul.pieces_taken += picked.pieces;
        hold_full = picked.hold_full;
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
                    "laser_module_types": laser_module_types,
                    "lens": lens_name,
                    "lens_health": lens_health,
                    "beam_seconds": cut.seconds,
                    "beam_moves": cut.moves,
                    "beam_hit": cut.hit,
                    "waited_s": cut.waited_s,
                    "used_up": cut.used_up,
                    "pieces_taken": picked.pieces,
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
            before + picked.pieces as f64
        };
        gained = (now_worth - before).max(0.0);
        if is_debris(&target_obj) || picked.pieces == 0 {
            haul.spent.insert(ball_id.clone());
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
            if picked.pieces == 0 || !other_dropped.is_empty() {
                last_cut_why = Some(if !other_dropped.is_empty() {
                    format!(
                        "dropped other ore: {} (not in yields {})",
                        other_dropped.join(", "),
                        effective_yields.keys().cloned().collect::<Vec<_>>().join("/")
                    )
                } else if cut.used_up {
                    "rock depleted".to_owned()
                } else if !missed.is_empty() {
                    format!("missed {} piece(s)", missed.len())
                } else if cut.seconds < 1.0 {
                    format!("laser ran {:.1}s (nothing cut)", cut.seconds)
                } else {
                    format!(
                        "no matching regolith dropped in {:.1}s cut (rock may not yield {})",
                        cut.seconds,
                        effective_yields.keys().cloned().collect::<Vec<_>>().join("/")
                    )
                });
            }
        }
        haul.seconds = (earlier + started.elapsed()).as_secs_f64();
        ctx.options.progress.set(&haul);
        if want_stock.is_some_and(|target| gained >= target) || hold_full.is_some() {
            break;
        }
    }
    let Haul { cuts, pieces_taken, .. } = haul;

    if gained <= 0.0
        && let Some(full) = &hold_full
    {
        bail!("harvest of \"{}\" brought nothing aboard in {cuts} cut(s): {full}", params.kind);
    }
    if cuts == 0 && gained == 0.0 {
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
        let used_up_note = match used_up.len() {
            0 => String::new(),
            n => format!("; {n} place(s) with nothing left to cut"),
        };
        let left_out_note = left_out.last().map_or_else(String::new, |why| {
            format!("; {} left out, the last because {why}", left_out.len())
        });
        bail!(
            "no harvestable \"{}\" targets found within {:.0} km (saw {}{used_up_note}{left_out_note}; scans={}, unresolved_sigs={}/{}{nearest_sig_note})",
            params.kind,
            search_range_m / 1_000.0,
            seen_summary,
            last_scan_summary.scans_run,
            last_scan_summary.signatures_within_range,
            last_scan_summary.signatures_seen,
        );
    }
    if gained <= 0.0 {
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

    let summary = json!({
        "kind": params.kind,
        "target_ball_id": last_ball_id,
        "laser_module_id": laser.module_id,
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
    use crate::exec::Progress;
    use crate::exec::leap_game::{LeapGame, SCANNER_ID};
    use crate::runner::RunOptions;
    use crate::safety::SafetyLimits;
    use ghost_world::shapes::{Vec3, norm, sub};
    use gmind_client::MockClient;
    use std::sync::Arc;

    fn fast_opts() -> RunOptions {
        RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_scan_does_not_hide_who_comes_by() {
        let here = [500_000.0, 0.0, 0.0];
        for (company, hit) in [(false, false), (true, false), (false, true)] {
            let mut game = LeapGame::new(here, [0.0; 3], 0.0);
            let signals = Some(std::sync::Arc::clone(&game.signals));
            let options = RunOptions { signals, ..RunOptions::default() };
            if hit {
                game.hits = vec![(4.5, 16.0)];
            }
            if company {
                // Far off at the first look, and beside the ship at the second, 4 s into the scan.
                let place = |km: f64| [here[0], 0.0, 1_000.0 * (km - 4.0 * 50.0)];
                game.players = [("First", 3.0), ("Second", 4.0), ("Third", 5.0)]
                    .map(|(name, km)| (name, place(km), [0.0, 0.0, 50_000.0]))
                    .into();
            }
            let mut ctx = ExecContext::new(0.0, &options);
            let scanned = run_scan(&mut game, json!({"module_id": SCANNER_ID, "angle": 45.0}), &mut ctx).await;
            if !company && !hit {
                assert!(scanned.unwrap());
                assert!((7.0..8.0).contains(&game.time_s), "scanned until {:.1} s", game.time_s);
                continue;
            }
            let left = format!("{:#}", scanned.unwrap_err());
            assert!(left.contains("aborted while scanning"), "{left}");
            assert_eq!(left.contains("combat event"), hit, "{left}");
            assert!((4.0..6.0).contains(&game.time_s), "scanned until {:.1} s", game.time_s);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_scan_that_the_game_refuses_fails_with_what_it_says() {
        const SAYS: &str = "Not possible while the Mass Displacement Shield is active.";
        let options = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &options);
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        let scan = json!({"module_id": SCANNER_ID, "angle": 45.0});
        // Without enough charge the search goes on, because the next scan may have it.
        game.scans_fail_from_s = 0.0;
        assert!(run_scan(&mut game, scan.clone(), &mut ctx).await.unwrap());
        let tells = |game: &LeapGame, kind, text| {
            let told = json!({"event": "game_message", "payload": {"kind": kind, "text": text}});
            game.signals.ingest(&told, None);
        };
        tells(&game, "notify", "Your cargo is full.");
        game.scans_refused = Some(SAYS);
        let why = run_scan(&mut game, scan, &mut ctx).await.unwrap_err().to_string();
        assert_eq!(why, format!("the scan failed: REFUSED: {SAYS}"));
        // The game tells of shots by messages too, and an old one is not about this scan.
        tells(&game, "combat", "Caird misses you completely");
        let ended = |reason| json!({"event": "scan_finished", "payload": {"outcome": "failed", "reason": reason}});
        assert_eq!(check_scan(&game, &ended("REFUSED")).unwrap_err().to_string(), why);
        game.pass(11.0).await;
        let why = check_scan(&game, &ended("NO_SENSOR_LINK")).unwrap_err().to_string();
        assert_eq!(why, "the scan failed: NO_SENSOR_LINK");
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
    async fn an_extraction_does_not_begin_beside_raiders_who_could_destroy_the_ship() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        let extractor = json!({"module_id": "ext-1", "type_name": "Crude Matter Extractor", "online": true});
        client.set_default("list_modules", json!({"modules": [extractor]}));
        client.set_default("get_beam_state", json!({"range": 15_000.0, "firing": false}));
        let fault = json!({"ball_id": "fault-1", "type_name": "Rift Fault", "distance": 5_000.0});
        client.set_default("list_nearby", json!({"objects": [fault]}));
        client.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0], "distance": 5_000.0}));
        let raider = json!({"ball_id": "raider-1", "type_name": "Shambler", "npc": true, "distance": 5_000.0});
        client.set_default("list_ships", json!({"ships": vec![raider; 5]}));
        client.set_default("start_mining", json!({"ok": true})).set_default("stop_mining", json!({"ok": true}));
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_extract(&mut client, None, Some(1), None, None, None, Some(false), &mut ctx).await;
        let err = out.unwrap_err().to_string();
        assert!(err.starts_with("aborted during extract: estimate only (no hit): if every raider attacked now"), "{err}");
        assert!(client.history().iter().all(|call| call.command != "start_mining"));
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
                stock: Some(100.0),
                yields: &yields,
                max_cuts: Some(2),
                cut_s: Some(2),
                max_rock_s: Some(20),
                search_range_m: None,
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
                stock: Some(100.0),
                yields: &yields,
                max_cuts: Some(2),
                cut_s: Some(2),
                max_rock_s: Some(20),
                search_range_m: None,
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

    /// One cut of 37 s into a rock beside the ship, with up to 12 parked players around.
    async fn cut_once(game: &mut LeapGame) -> Result<Value> {
        cut_for(game, 0.0, 1).await
    }

    async fn cut_for(game: &mut LeapGame, stock: f64, max_cuts: usize) -> Result<Value> {
        let opts = RunOptions {
            limits: SafetyLimits {
                sunlit_k: 600.0,
                overheat_margin_k: 0.0,
                parked_ok: true,
                parked_ok_limit: Some(12),
                ..SafetyLimits::default()
            },
            ..RunOptions::default()
        };
        let yields = BTreeMap::from([("Silicate Ore".to_owned(), 1.0)]);
        let params = HarvestParams {
            target: None,
            kind: "Silicate",
            stock: Some(stock),
            yields: &yields,
            max_cuts: Some(max_cuts),
            cut_s: Some(37),
            max_rock_s: None,
            search_range_m: None,
            require_clear_exit: None,
        };
        game.rock = Some(([502_000.0, 0.0, 0.0], 500.0));
        execute_harvest(game, &params, &mut ExecContext::new(0.0, &opts)).await
    }

    #[tokio::test(start_paused = true)]
    async fn a_harvest_cuts_until_the_hold_has_the_stock_or_is_full() {
        for (stock, room, cuts, aboard, full) in [
            // A cut breaks off four or five pieces.
            (6.0, f64::INFINITY, 2, 9.0, None),
            (50.0, 3.0, 1, 3.0, Some("message:NotEnoughCargoSpace: 21.00 cargo units would be required")),
            (50.0, 4.0, 1, 4.0, Some("no hold has room for another unit of ore")),
        ] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [502_000.0, 0.0, 0.0], 0.0);
            game.ore_room = room;
            let out = cut_for(&mut game, stock, 5).await.unwrap();
            assert_eq!((game.cuts_s.len(), game.aboard), (cuts, aboard), "{out}");
            assert_eq!((&out["cuts"], &out["gained_stock"]), (&json!(cuts), &json!(aboard)));
            assert_eq!(out["pieces_taken"], json!(aboard as usize));
            match full {
                Some(why) => assert!(out["hold_full"].as_str().is_some_and(|full| full.contains(why)), "{out}"),
                None => assert_eq!(out["hold_full"], Value::Null),
            }
        }

        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [502_000.0, 0.0, 0.0], 0.0);
        game.ore_room = 0.6;
        let err = cut_for(&mut game, 50.0, 5).await.unwrap_err();
        assert!(err.to_string().contains("in 0 cut(s): no hold has room"), "{err}");
        assert!(game.cuts_s.is_empty(), "cut for nothing");

        game.ore_room = f64::INFINITY;
        game.mock.set_default("list_charges", json!({"loaded": null, "available": []}));
        let err = cut_for(&mut game, 50.0, 5).await.unwrap_err();
        assert!(err.to_string().contains("no loaded lens"), "{err}");
        assert!(game.cuts_s.is_empty(), "cut without a lens");
    }

    #[tokio::test(start_paused = true)]
    async fn a_harvest_tried_again_goes_on_with_what_it_has_done() {
        let has = |cuts, seconds, spent: &[&str]| Haul {
            before: Some(0.0),
            cuts,
            pieces_taken: 2,
            seconds,
            cut_seconds: seconds,
            spent: spent.iter().map(|&id| id.to_owned()).collect(),
        };
        let yields = BTreeMap::from([("Silicate Ore".to_owned(), 1.0)]);
        for (so_far, stock, cut_at) in [
            (has(0, 0.0, &[]), 50.0, &["rock-1", "rock-1"][..]),
            (has(1, 0.0, &[]), 50.0, &["rock-1"]),
            (has(0, 90.0, &[]), 50.0, &[]),
            (has(0, 0.0, &["rock-1"]), 50.0, &["rock-2", "rock-2"]),
            (has(0, 0.0, &[]), 2.0, &[]),
        ] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [502_000.0, 0.0, 0.0], 0.0);
            (game.rock, game.parts) = (Some(([502_000.0, 0.0, 0.0], 500.0)), vec![("rock-2", 400.0)]);
            (game.sunny_k, game.aboard) = (200.0, 2.0);
            let params = HarvestParams {
                target: None,
                kind: "Silicate",
                stock: Some(stock),
                yields: &yields,
                max_cuts: Some(2),
                cut_s: Some(20),
                max_rock_s: Some(90),
                search_range_m: None,
                require_clear_exit: None,
            };
            let opts = RunOptions { progress: Arc::new(Progress::from(json!(so_far))), ..RunOptions::default() };
            let out = execute_harvest(&mut game, &params, &mut ExecContext::new(0.0, &opts)).await.unwrap();
            let cut: Vec<&str> = game.cut_at.iter().map(|(rock, _)| rock.as_str()).collect();
            assert_eq!((&cut[..], &out["gained_stock"]), (cut_at, &json!(game.aboard)), "{out}");
            let kept: Haul = opts.progress.get();
            assert_eq!(kept.cuts, so_far.cuts + cut.len());
            assert!(kept.seconds >= so_far.seconds + 20.0 * cut.len() as f64, "{} s kept", kept.seconds);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_far_rock_is_cut_from_its_shaded_side_where_the_sun_is_hot() {
        let (rock, place) = ([500_000.0, 0.0, 0.0], [501_700.0, 0.0, 0.0]);
        for (here, leaps) in [
            ([440_000.0, 0.0, 0.0], 1),
            ([500_000.0, 0.0, 60_000.0], 1),
            ([492_000.0, 0.0, 0.0], 0),
            // In the shadow of something else within a safe sublight sunlit leg, where the ship
            // cannot tell how hot the sun is before stepping out.
            ([498_000.0, 3_024.0, 0.0], 0),
        ] {
            for sun_k in [560.0, 22.7] {
                let mut game = LeapGame::new(here, rock, 60.0);
                game.others.push(("hulk", [496_000.0, 3_000.0, 0.0], 500.0));
                (game.rock, game.sunny_k, game.sun_k) = (Some((rock, 500.0)), 200.0, sun_k);
                cut_one(&mut game).await.unwrap();
                let from = format!("from {here:?} in the sun of {sun_k} K");
                let (off_m, left_m) = (norm(sub(place, game.position)), norm(sub(rock, game.position)) - 500.0);
                assert!(left_m < 2_500.0, "{from}: cut {left_m:.0} m from the rock");
                assert_eq!(off_m < 210.0, sun_k == 560.0, "{from}: cut {off_m:.0} m from the place in the shade");
                assert_eq!((game.engaged.len(), game.cuts_s.len()), (leaps, 1), "{from}");
            }
        }
    }

    /// One cut of 10 s into the nearest rock.
    async fn cut_one(game: &mut LeapGame) -> Result<Value> {
        cut_with(game, &RunOptions::default()).await
    }

    /// The same as a mission of its own, whose ship gets away from danger. Returns why it ends early.
    async fn cut_until_danger(game: &mut LeapGame) -> String {
        let cut = json!([{"do": "harvest", "kind": "Silicate", "yields": {"Silicate Ore": 1.0}, "stock": 1, "max_cuts": 1, "cut_s": 10}]);
        let steps = crate::step::parse_mission_str(&cut.to_string()).unwrap();
        let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let run = Box::pin(crate::runner::run_mission(game, &steps, &options));
        let ended = tokio::time::timeout(Duration::from_secs(600), run).await.expect("the ship never gets away");
        format!("{:#}", ended.unwrap_err())
    }

    async fn cut_with(game: &mut LeapGame, opts: &RunOptions) -> Result<Value> {
        let yields = BTreeMap::from([("Silicate Ore".to_owned(), 1.0)]);
        let params = HarvestParams {
            target: None,
            kind: "Silicate",
            stock: Some(0.0),
            yields: &yields,
            max_cuts: Some(1),
            cut_s: Some(10),
            max_rock_s: None,
            search_range_m: None,
            require_clear_exit: None,
        };
        // Each is a step of its own.
        let opts = RunOptions { progress: Arc::default(), ..opts.clone() };
        execute_harvest(game, &params, &mut ExecContext::new(0.0, &opts)).await
    }

    #[tokio::test(start_paused = true)]
    async fn a_rock_out_of_sight_is_looked_for_from_where_the_ship_saw_it() {
        let (rock, near, behind) = ([500_000.0, 0.0, 0.0], [480_000.0, 0.0, 0.0], [530_000.0, 0.0, 0.0]);
        let opts = RunOptions::default();
        let mut game = LeapGame::new(near, rock, 60.0);
        (game.rock, game.sunny_k, game.sun_k) = (Some((rock, 500.0)), 200.0, 22.7);
        game.hides = |ship, rock| ship[0] > rock[0] + 1_000.0;
        cut_with(&mut game, &opts).await.unwrap();
        // It counts with the way by where it was seen.
        let known = opts.rocks_seen.listing(game.ship.solar_system_id, behind);
        assert_eq!(known["objects"][0]["distance"], 50_000.0 + 19_500.0);
        game.position = behind;
        cut_with(&mut game, &opts).await.unwrap();
        assert_eq!(game.cuts_s.len(), 2);
        // The way there may be blocked.
        (game.position, game.blocked) = (add(near, [0.0, 0.0, 8_000.0]), 1);
        game.hides = |_, _| true;
        let err = cut_with(&mut game, &opts).await.unwrap_err().to_string();
        assert!(err.contains("1 left out, the last because travel ended"), "{err}");
        game.hides = |ship, rock| ship[0] > rock[0] + 1_000.0;
        game.position = near;
        cut_with(&mut game, &opts).await.unwrap();
        // It is gone for the ship when it does not see it from there either.
        (game.rock, game.position) = (None, behind);
        let err = cut_with(&mut game, &opts).await.unwrap_err().to_string();
        assert!(err.contains("no harvestable"), "{err}");
        assert!(norm(sub(game.position, near)) < 200.0, "it looked from {:?}", game.position);
        game.position = behind;
        let flights = game.flown_from.len();
        cut_with(&mut game, &opts).await.unwrap_err();
        assert_eq!(game.flown_from.len(), flights, "it looked for it again");
        // Nor does it look for one in another system, or from before a restart of the server, which brings others.
        let other = json!({"ball_id": "other", "category_name": "Asteroid", "type_name": "Silicate", "distance": 19_500.0});
        for (system, age_s) in [(1, 0), (game.ship.solar_system_id, 86_400)] {
            opts.rocks_seen.keep(system, near, &json!({"objects": [other]}), &BTreeSet::new());
            opts.rocks_seen.0.lock().unwrap().get_mut("other").unwrap().at -= Duration::from_secs(age_s);
            cut_with(&mut game, &opts).await.unwrap_err();
            assert_eq!(game.flown_from.len(), flights, "it looked for a rock in system {system}, {age_s} s old");
        }
        let day = |hour: u64, minute: u64| {
            server_day(UNIX_EPOCH + Duration::from_secs(86_400 + 3_600 * hour + 60 * minute))
        };
        assert_eq!([day(10, 59), day(11, 0), day(34, 59), day(35, 0)], [0, 1, 1, 2]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_rock_that_the_ship_finds_no_way_to_is_left_out() {
        let rock = [500_000.0, 0.0, 0.0];
        let wandering = |from_x: f64, sun_k: f64, wall: fn(Vec3, Vec3) -> bool| {
            let mut game = LeapGame::new([from_x, 0.0, 0.0], rock, 60.0);
            (game.rock, game.sunny_k, game.sun_k) = (Some((rock, 500.0)), 200.0, sun_k);
            (game.wall, game.wanders) = (wall, true);
            game
        };
        let behind_it: fn(Vec3, Vec3) -> bool = |_, to| to[0] > 500_600.0;
        let before_it: fn(Vec3, Vec3) -> bool = |_, to| to[0] > 494_000.0;
        // Something stands behind the rock. Only in a hot sun the ship has to go there.
        let mut unhindered = wandering(440_000.0, 22.7, |_, _| false);
        cut_one(&mut unhindered).await.unwrap();
        let mut game = wandering(440_000.0, 22.7, behind_it);
        cut_one(&mut game).await.unwrap();
        assert_eq!((game.time_s, game.cuts_s.len()), (unhindered.time_s, 1));
        for (from_x, sun_k, wall, why, within_s) in [
            (440_000.0, 560.0, behind_it, "travel ended 1.3 km short", 300.0),
            (440_000.0, 22.7, before_it, "travel ended 4.0 km short", 300.0),
            (491_000.0, 22.7, before_it, "the approach did not end in time", 400.0),
        ] {
            let mut game = wandering(from_x, sun_k, wall);
            let err = cut_one(&mut game).await.unwrap_err().to_string();
            assert!(err.contains(&format!("1 left out, the last because {why}")), "{err}");
            assert!(game.stops > 0 && game.time_s < within_s, "{why}: gave up after {:.0} s", game.time_s);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_rock_beside_players_is_cut_from_its_safe_side() {
        let rock = [500_000.0, 0.0, 0.0];
        // Two strangers are too much danger within some 15 km. In the shade the ship would be 11 km from them.
        let players = |km: f64| vec![
            ("First", [500_000.0 + 1_000.0 * km, 0.0, 0.0], [0.0; 3]),
            ("Second", [500_500.0 + 1_000.0 * km, 0.0, 0.0], [0.0; 3]),
        ];
        for (km, place) in [(40.0, [501_700.0, 0.0, 0.0]), (13.0, [497_100.0, 0.0, 0.0])] {
            let mut game = LeapGame::new([480_000.0, 0.0, 0.0], rock, 60.0);
            (game.rock, game.sunny_k) = (Some((rock, 500.0)), 200.0);
            game.players = players(km);
            cut_one(&mut game).await.unwrap();
            let off_m = norm(sub(place, game.position));
            let least_m = if km > 20.0 { 210.0 } else { 100.0 };
            assert!(off_m < least_m, "players {km} km off: cut {off_m:.0} m from the place for it");
            assert_eq!(game.cuts_s.len(), 1);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_rock_without_a_safe_side_is_left_for_another() {
        let here = [500_000.0, 0.0, 0.0];
        let crowded = [500_000.0, 0.0, 18_000.0];
        for others in [vec![("rock-2", [500_000.0, 0.0, -25_000.0], 500.0)], vec![]] {
            let mut game = LeapGame::new(here, crowded, 60.0);
            (game.rock, game.sunny_k) = (Some((crowded, 500.0)), 200.0);
            game.players = vec![
                ("First", [500_000.0, 1_500.0, 18_000.0], [0.0; 3]),
                ("Second", [500_000.0, -1_500.0, 18_000.0], [0.0; 3]),
            ];
            let is_only_one = others.is_empty();
            game.others = others;
            let cut = cut_one(&mut game).await;
            if is_only_one {
                let err = format!("{:#}", cut.unwrap_err());
                assert!(err.contains("; 1 left out, the last because other players are too close to it"), "{err}");
                assert!(err.contains("chance of dying"), "{err}");
                assert_eq!(game.position, here, "it moved for nothing");
            } else {
                cut.unwrap();
                assert!(game.cut_at.iter().all(|(id, _)| id == "rock-2"), "{:?}", game.cut_at);
                assert!(game.flown_from.iter().all(|(_, from)| norm(sub(*from, crowded)) > 17_000.0));
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_harvest_casts_away_from_raiders_who_could_kill_the_ship_until_it_begins_to_cut() {
        let (here, rock) = ([440_000.0, 0.0, 0.0], [500_000.0, 0.0, 0.0]);
        let beside = |kinds: &[&'static str], place, velocity| {
            let mut game = LeapGame::new(here, rock, 60.0);
            (game.rock, game.sunny_k, game.sun_k) = (Some((rock, 500.0)), 200.0, 22.7);
            game.fit_cast_gear();
            game.raiders = kinds.iter().map(|kind| (*kind, place, velocity)).collect();
            game
        };
        // They could kill a ship with 2,100 hull points from some 32 km, and it gets away best by a cast at once.
        let pack = ["Wright"; 8];
        // The second time they come that near while the ship is in the Leap to the rock.
        for (place, velocity, flights) in [
            ([440_000.0, 10_000.0, 0.0], [0.0; 3], 0),
            ([465_000.0, 50_000.0, 0.0], [0.0, -3_000.0, 0.0], 1),
        ] {
            let err = cut_one(&mut beside(&pack, place, velocity)).await.unwrap_err().to_string();
            assert!(err.contains("estimate only (no hit): if every raider attacked now (\""), "{err}");
            assert!(err.ends_with("% estimated chance of dying)"), "{err}");
            let mut game = beside(&pack, place, velocity);
            let err = cut_until_danger(&mut game).await;
            assert_eq!(err, "step 1 of 1 (harvest): displaced by escape Company");
            assert_eq!((game.flown_from.len(), game.released.len()), (flights, flights), "{err}");
            assert_eq!((game.casts.len(), game.cuts_s.len()), (1, 0), "{err}");
            assert!(game.released.iter().all(|(_, place)| norm(sub(*place, rock)) > 20_000.0), "{err}");
        }
        // Nor does the ship stay beside them when there is nothing to cut, to cool down, or to hide in the shade nearby.
        // In shade and in a hot sun five are enough so close, because it casts farther from there.
        for (rock, sun_k, heat_grace) in [(None, 22.7, 0.0), (None, 22.7, 0.95), (Some((rock, 500.0)), 700.0, 0.0)] {
            let mut game = beside(&pack[..5], [440_000.0, 2_000.0, 0.0], [0.0; 3]);
            (game.rock, game.sun_k) = (rock, sun_k);
            let heat = json!([{"key": "heat", "grace": heat_grace}]);
            let shell = json!({"shell_points": 2.0, "shell_points_cap": 100.0, "effects": heat});
            game.mock.set_default("get_shell_status", shell);
            // It is cold where the cast ends.
            game.later = vec![(10.0, |game| {
                let shell = json!({"shell_points": 2.0, "shell_points_cap": 100.0});
                game.mock.set_default("get_shell_status", shell);
                game.sun_k = 22.7;
            })];
            let err = cut_until_danger(&mut game).await;
            assert_eq!((game.casts.len(), game.flown_from.len()), (1, 0), "{err}");
        }

        // One that the ship would survive is no reason to give up the ore, however near.
        for (kind, near) in [("Frail Mycena", [440_000.0, 37_200.0, 0.0]), ("Caird", [500_000.0, 3_000.0, 0.0])] {
            let mut game = beside(&[kind], near, [0.0; 3]);
            cut_one(&mut game).await.unwrap();
            assert_eq!((game.casts.len(), game.cuts_s.len()), (0, 1), "{kind}");
        }

        // Some that come near during the first of two cuts.
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [502_000.0, 0.0, 0.0], 0.0);
        game.fit_cast_gear();
        game.raiders = pack.map(|kind| (kind, [495_000.0, 70_000.0, 0.0], [0.0, -1_000.0, 0.0])).to_vec();
        cut_for(&mut game, 6.0, 5).await.unwrap();
        assert!(game.time_s > 60.0, "it was not near before the harvest ended after {:.0} s", game.time_s);
        assert_eq!((game.casts.len(), game.cuts_s.len()), (0, 2));
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_drifting_by_ends_a_cut_only_while_the_leap_is_not_ready() {
        let drifter = ("Drifter", [500_000.0, 22_900.0, 0.0], [0.0, -14.2, 0.0]);
        let mut alone_s = 0.0;
        for (players, usable) in [(vec![], true), (vec![drifter], true), (vec![drifter], false)] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [502_000.0, 0.0, 0.0], 0.0);
            let company = !players.is_empty();
            game.players = players;
            if !usable {
                let offline = json!({"ship_powered": true, "modules": [
                    {"module_id": 102, "name": "Leap", "online": false, "abilities": [
                        {"ability": "activate_effect", "usable": false, "reason": "offline"}
                    ]}
                ]});
                game.mock.set_default("list_abilities", offline);
            }
            let out = cut_once(&mut game).await;
            match (company, usable) {
                (false, _) => alone_s = game.time_s,
                (true, true) => {
                    assert_eq!(game.cuts_s.len(), 1, "{out:?}");
                    assert!((37.0..37.3).contains(&game.cuts_s[0]), "cut of {:.1} s", game.cuts_s[0]);
                    let longer_s = game.time_s - alone_s;
                    assert!(longer_s < 1.0, "waited {longer_s:.1} s to see how fast they are");
                }
                (true, false) => {
                    let err = format!("{:#}", out.unwrap_err());
                    assert!(err.contains("22.9 km away (clearance 25 km)"), "{err}");
                    assert!(game.cuts_s.is_empty(), "{:?}", game.cuts_s);
                }
            }
        }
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
                stock: Some(2.0),
                yields: &yields,
                max_cuts: Some(1),
                cut_s: Some(2),
                max_rock_s: Some(20),
                search_range_m: None,
                require_clear_exit: None,
            },
            &mut ctx,
        )
        .await
        .expect_err("harvest with stock > 0 and 0 wanted stock gained must fail");
        assert!(err.to_string().contains("yielded 0 wanted stock"), "{err:#}");
        assert!(!client.history().iter().any(|c| c.command == "take"), "took a piece that nobody asked for");
    }

    #[tokio::test]
    async fn harvest_scans_belt_signatures_with_directional_scanner_and_logs_search_and_mining_cycle() {
        let dir = std::env::temp_dir().join(format!(
            "gmind_harvest_belt_scan_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let log_path = dir.join("watch.ndjson");
        let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-test").unwrap();

        let mut client = MockClient::new();
        seed_clean(&mut client);
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 1001, "type_name": "Cutting Laser", "online": true},
                {"module_id": 9001, "type_name": "Directional Scanner", "online": true},
                {"module_id": 2001, "type_name": "Leap", "online": true}
            ]}),
        );
        client.set_default(
            "list_charges",
            json!({"loaded": {"type_name": "Eclipsite Mining Lens", "health": 0.92}, "available": []}),
        );
        // Initial nearby has only 1 Grist rock (0 Ingots); after directional_scan on a signed
        // negative 64-bit string scan_id at 320 km (within default 500 km search_range_m), an Ingot resolves.
        client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "grist-1", "type_name": "Grist", "group_name": "Asteroid", "distance": 5_000.0}]}),
        );
        client.set_default("list_overview", json!({"objects": []}));
        client.set_default(
            "list_signatures",
            json!({"signatures": [{"scan_id": "-1000000000000000042", "title": "Belt Blob", "distance": 320_000.0, "direction": [1.0, 0.0, 0.0]}]}),
        );
        client.set_default("directional_scan", json!({"ok": true}));
        client.push_reply(
            "list_nearby",
            json!({"objects": [
                {"ball_id": "grist-1", "type_name": "Grist", "group_name": "Asteroid", "distance": 5_000.0},
                {"ball_id": "ingot-65k", "type_name": "Ingot", "group_name": "Asteroid", "distance": 65_000.0}
            ]}),
        );
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "piece-tetra", "type_name": "Tetrataenite", "group_name": "Ore", "distance": 900.0}]}),
        );
        client.set_default(
            "get_direction",
            json!({"ball_id": "ingot-65k", "direction": [1.0, 0.0, 0.0], "distance": 1_200.0, "centre_distance": 1_200.0}),
        );
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("stop", json!({"ok": true}));
        client.set_default("activate_module", json!({"ok": true}));
        client.set_default("deactivate_module", json!({"ok": true}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        client.set_default("start_mining", json!({"ok": true}));
        client.set_default("stop_mining", json!({"ok": true}));
        client.set_default("take", json!({"ok": true}));
        // Empty cargo for: initial cargo_yield_worth, travel_point_multihop's list_cargo check,
        // and cargo_before_cut; then post-cut Tetrataenite in cargo for after_map & yield update.
        for _ in 0..3 {
            client.push_reply("list_cargo", json!({"items": []}));
        }
        client.set_default(
            "list_cargo",
            json!({"items": [{"type_name": "Tetrataenite", "quantity": 120.0, "unit": "kg", "volume": 45.0}]}),
        );

        let mut yields = BTreeMap::new();
        yields.insert("Tetrataenite".into(), 1.0);
        let mut opts = fast_opts();
        opts.log = Some(sink.clone());
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_harvest(
            &mut client,
            &HarvestParams {
                target: None,
                kind: "Ingot",
                stock: Some(100.0),
                yields: &yields,
                max_cuts: Some(1),
                cut_s: Some(2),
                max_rock_s: Some(20),
                search_range_m: None,
                require_clear_exit: None,
            },
            &mut ctx,
        )
        .await
        .expect("belt scan must resolve distant Ingot and harvest it");
        assert_eq!(out["cuts"], json!(1));
        assert!(
            client.history().iter().any(|c| c.command == "directional_scan"
                && c.arguments["module_id"] == json!(9001)
                && c.arguments["scan_id"] == json!(-1000000000000000042_i64)
                && c.arguments["angle"].as_f64().is_some_and(|a| a <= 45.0)),
            "expected directional_scan with scanner module_id 9001, signed i64 scan_id, and angle <= 45"
        );
        sink.flush();
        let log_body = std::fs::read_to_string(&log_path).unwrap();
        assert!(log_body.contains("\"name\":\"harvest_search\""), "{log_body}");
        assert!(log_body.contains("\"found\":true"), "{log_body}");
        assert!(log_body.contains("\"scans_run\":1"), "{log_body}");
        assert!(log_body.contains("\"name\":\"mining_cycle\""), "{log_body}");
        assert!(log_body.contains("\"lens\":\"Eclipsite Mining Lens\""), "{log_body}");
        assert!(log_body.contains("\"total_volume_m3\":45.0"), "{log_body}");
        assert!(log_body.contains("\"name\":\"harvest_done\""), "{log_body}");
        assert!(log_body.contains("\"gained_stock\":120.0"), "{log_body}");

        drop(sink);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn harvest_empty_belt_after_scan_logs_rocks_by_type_and_fails_clearly() {
        let dir = std::env::temp_dir().join(format!(
            "gmind_harvest_belt_empty_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let log_path = dir.join("watch.ndjson");
        let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-test").unwrap();

        let mut client = MockClient::new();
        seed_clean(&mut client);
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 1001, "type_name": "Cutting Laser", "online": true},
                {"module_id": 9001, "type_name": "Directional Scanner", "online": true}
            ]}),
        );
        client.set_default("list_charges", json!({"loaded": {"type_name": "M-Lens"}, "available": []}));
        client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "grist-1", "type_name": "Grist", "group_name": "Asteroid", "distance": 5_000.0}]}),
        );
        client.set_default(
            "list_nearby",
            json!({"objects": [
                {"ball_id": "grist-1", "type_name": "Grist", "group_name": "Asteroid", "distance": 5_000.0},
                {"ball_id": "spar-2", "type_name": "Spar", "group_name": "Asteroid", "distance": 45_000.0}
            ]}),
        );
        client.set_default("list_overview", json!({"objects": []}));
        client.push_reply(
            "list_signatures",
            json!({"signatures": [{"scan_id": 77, "title": "Rock Blob", "distance": 45_000.0}]}),
        );
        client.set_default("list_signatures", json!({"signatures": []}));
        client.set_default("directional_scan", json!({"ok": true}));
        client.set_default("list_cargo", json!({"items": []}));

        let mut yields = BTreeMap::new();
        yields.insert("Tetrataenite".into(), 1.0);
        let mut opts = fast_opts();
        opts.log = Some(sink.clone());
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_harvest(
            &mut client,
            &HarvestParams {
                target: None,
                kind: "Ingot",
                stock: Some(100.0),
                yields: &yields,
                max_cuts: Some(1),
                cut_s: Some(2),
                max_rock_s: Some(20),
                search_range_m: Some(150_000.0),
                require_clear_exit: None,
            },
            &mut ctx,
        )
        .await
        .expect_err("site with only Grist and Spar must fail Ingot harvest");
        let msg = format!("{err:#}");
        assert!(msg.contains("Grist:1, Spar:1"), "{msg}");
        assert!(msg.contains("scans=1"), "{msg}");

        sink.flush();
        let log_body = std::fs::read_to_string(&log_path).unwrap();
        assert!(log_body.contains("\"name\":\"harvest_search\""), "{log_body}");
        assert!(log_body.contains("\"found\":false"), "{log_body}");
        assert!(log_body.contains("\"Grist\":1"), "{log_body}");
        assert!(log_body.contains("\"Spar\":1"), "{log_body}");

        drop(sink);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn harvest_infers_yields_from_rock_kind_and_reports_other_dropped_ore() {
        // 1. Empty yields on Ingot automatically infers Bloom from chemistry.json and picks it up.
        let mut client = gmind_client::MockClient::new();
        seed_clean(&mut client);
        client.set_default(
            "list_modules",
            json!({"modules": [{"module_id": "laser-1", "type_name": "Cutting Laser", "online": true}]}),
        );
        client.set_default("list_charges", json!({"loaded": {"type_name": "M-Lens"}, "available": []}));
        client.set_default("list_overview", json!({"objects": []}));
        client.set_default("start_mining", json!({"ok": true}));
        client.set_default("stop_mining", json!({"ok": true}));
        client.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0]}));
        client.set_default("stop", json!({"ok": true}));
        client.set_default("take", json!({"ok": true}));
        client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "100", "type_name": "Ingot", "group_name": "Asteroid", "distance": 1_200.0}]}),
        );
        client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "101", "type_name": "Bloom", "group_name": "Ore", "distance": 100.0}]}),
        );
        client.set_default("list_nearby", json!({"objects": []}));
        client.push_reply("list_cargo", json!({"items": []}));
        client.push_reply("list_cargo", json!({"items": []}));
        client.set_default(
            "list_cargo",
            json!({"items": [{"type_name": "Bloom", "quantity": 1.0, "volume_m3": 10.0, "unit": "units"}]}),
        );
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let empty_yields = BTreeMap::new();
        let out = execute_harvest(
            &mut client,
            &HarvestParams {
                target: None,
                kind: "Ingot",
                stock: Some(1.0),
                yields: &empty_yields,
                max_cuts: Some(1),
                cut_s: Some(1),
                max_rock_s: Some(10),
                search_range_m: None,
                require_clear_exit: None,
            },
            &mut ctx,
        )
        .await
        .expect("empty yields on Ingot should infer Bloom and succeed");
        assert!(out["gained_stock"].as_f64().unwrap_or(0.0) >= 1.0, "{out}");

        // 2. Real case: Ingot with yields Basalt/Clinker when Bloom drops -> takes Bloom (does not
        //    leave main ore lying in space), and reports Bloom in the 0-wanted-stock error.
        let mut client2 = gmind_client::MockClient::new();
        seed_clean(&mut client2);
        client2.set_default(
            "list_modules",
            json!({"modules": [{"module_id": "laser-1", "type_name": "Cutting Laser", "online": true}]}),
        );
        client2.set_default("list_charges", json!({"loaded": {"type_name": "M-Lens"}, "available": []}));
        client2.set_default("list_overview", json!({"objects": []}));
        client2.set_default("start_mining", json!({"ok": true}));
        client2.set_default("stop_mining", json!({"ok": true}));
        client2.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0]}));
        client2.set_default("stop", json!({"ok": true}));
        client2.set_default("take", json!({"ok": true}));
        client2.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "100", "type_name": "Ingot", "group_name": "Asteroid", "distance": 1_200.0}]}),
        );
        client2.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "101", "type_name": "Bloom", "group_name": "Ore", "distance": 100.0}]}),
        );
        client2.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "101", "type_name": "Bloom", "group_name": "Ore", "distance": 100.0}]}),
        );
        client2.set_default("list_nearby", json!({"objects": []}));
        client2.push_reply("list_cargo", json!({"items": []}));
        client2.push_reply("list_cargo", json!({"items": []}));
        client2.set_default(
            "list_cargo",
            json!({"items": [{"type_name": "Bloom", "quantity": 1.0, "volume_m3": 10.0, "unit": "units"}]}),
        );
        let opts2 = fast_opts();
        let mut ctx2 = ExecContext::new(0.0, &opts2);
        let lesser_yields = BTreeMap::from([("Basalt".to_owned(), 1.0), ("Clinker".to_owned(), 1.0)]);
        let err = execute_harvest(
            &mut client2,
            &HarvestParams {
                target: None,
                kind: "Ingot",
                stock: Some(1.0),
                yields: &lesser_yields,
                max_cuts: Some(1),
                cut_s: Some(1),
                max_rock_s: Some(10),
                search_range_m: None,
                require_clear_exit: None,
            },
            &mut ctx2,
        )
        .await
        .expect_err("0 wanted stock of Basalt/Clinker must still report shortfall");
        let msg = format!("{err:#}");
        assert!(msg.contains("dropped other ore: Bloom"), "{msg}");
        assert!(
            client2.history().iter().any(|c| c.command == "take"),
            "must take Bloom instead of leaving main ore lying in space"
        );
    }

    #[tokio::test]
    async fn harvest_selects_lensed_laser_when_first_is_empty_and_skips_vanished_rock() {
        let mut client = MockClient::new();
        crate::runner::tests::seed_safe_space(&mut client);
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 1001, "type_name": "Cutting Laser", "group_name": "Mining", "online": true},
                {"module_id": 1002, "type_name": "Cutting Laser", "group_name": "Mining", "online": true}
            ]}),
        );
        // First laser (1001) has no lens; second laser (1002) has M-Lens at 27%.
        client.push_reply("list_charges", json!({"loaded": null, "available": []}));
        client.push_reply(
            "list_charges",
            json!({"loaded": {"type_name": "M-Lens", "health": 0.27}, "available": []}),
        );
        client.set_default(
            "list_charges",
            json!({"loaded": {"type_name": "M-Lens", "health": 0.27}, "available": []}),
        );

        let chosen = select_mining_module_with_lens(&mut client, None).await.unwrap();
        assert_eq!(chosen.module_id, json!(1002), "must pick the online laser that has a loaded lens");

        // Vanished rock on start_mining returns cut.used_up = true instead of aborting the step.
        let mut vanished = MockClient::new();
        crate::runner::tests::seed_safe_space(&mut vanished);
        vanished.set_default("list_abilities", json!({"modules": []}));
        vanished.set_default("list_ships", json!({"ships": []}));
        vanished.push_error(
            "start_mining",
            gmind_client::GameError::new(-32000, "game_error", "No object 9001 near your ship"),
        );
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let snap = read_safety_snapshot(&mut vanished, &opts.limits).await.unwrap();
        let res = cut(&mut vanished, &json!(1002), "9001", None, Duration::from_secs(5), &snap, &mut ctx)
            .await
            .unwrap();
        assert!(res.used_up && !res.hit, "vanished rock must finish as used_up without hit: {res:?}");
    }

    #[test]
    fn harvest_hold_room_accepts_ore_hold_and_explains_full_and_unusable_bays() {
        // 1. Dedicated Ore Hold with 177.9 m3 free accepts Spar ore even when both general holds are full.
        let cargo_with_ore_hold = json!({
            "containers": [
                {"container_id": 1, "name": "Cargo Hold #A", "dedicated": false, "free": -4.37},
                {"container_id": 2, "name": "Cargo Hold #B", "dedicated": false, "free": 0.8},
                {"container_id": 3, "name": "Ore Hold #C", "dedicated": true, "free": 177.9},
                {"container_id": 4, "name": "Ore Hold #D", "dedicated": true, "free": 0.9}
            ]
        });
        assert_eq!(harvest_hold_room_error(&cargo_with_ore_hold, "Spar"), None);

        // 2. Salvageable Debris cannot go into an Ore Hold: names full general holds and unusable Ore Hold.
        let debris_err = harvest_hold_room_error(&cargo_with_ore_hold, "Salvageable Debris").unwrap();
        assert!(debris_err.contains("Cargo Hold #A -4.4 m3 free"), "{debris_err}");
        assert!(debris_err.contains("Cargo Hold #B 0.8 m3 free"), "{debris_err}");
        assert!(debris_err.contains("free space cannot take Debris: Ore Hold #C 177.9 m3 free"), "{debris_err}");

        // 3. When all general and Ore Holds are full and only a Crude Matter Hold has free space,
        //    Spar harvest is refused with both the full bays and the unusable bay named.
        let cargo_only_crude_free = json!({
            "containers": [
                {"container_id": 1, "name": "Cargo Hold #A", "dedicated": false, "free": -4.37},
                {"container_id": 2, "name": "Cargo Hold #B", "dedicated": false, "free": 0.8},
                {"container_id": 3, "name": "Ore Hold #C", "dedicated": true, "free": 0.9},
                {"container_id": 4, "name": "Crude Matter Hold #D", "dedicated": true, "free": 177.9}
            ]
        });
        let spar_err = harvest_hold_room_error(&cargo_only_crude_free, "Spar").unwrap();
        assert!(spar_err.contains("no hold has room for another unit of ore"), "{spar_err}");
        assert!(spar_err.contains("Cargo Hold #A -4.4 m3 free"), "{spar_err}");
        assert!(spar_err.contains("Ore Hold #C 0.9 m3 free"), "{spar_err}");
        assert!(spar_err.contains("free space cannot take ore: Crude Matter Hold #D 177.9 m3 free"), "{spar_err}");
    }

    #[test]
    fn harvest_hold_room_with_reserve_stops_before_overfilling_14_88_m3_hold() {
        // Replay of a hold starting with 14.88 m3 free and cuts yielding 2.25 m3 each:
        // after 6 cuts, 1.38 m3 remains free; a 7th cut needs 1.0 + 2.25 = 3.25 m3, so the loop
        // stops cleanly with 1.38 m3 free (>= 1.0 m3) instead of overfilling to -3.12 m3.
        let mut free_m3 = 14.88_f64;
        let cut_vol_m3 = 2.25_f64;
        let mut max_cut_vol_m3 = 0.0_f64;
        let mut cuts = 0usize;
        for _ in 0..10 {
            let cargo = json!({
                "containers": [
                    {"container_id": 1, "name": "Cargo Hold", "dedicated": false, "free": free_m3}
                ]
            });
            if harvest_hold_room_error_with_reserve(&cargo, "Bone", HARVEST_HOLD_RESERVE_M3 + max_cut_vol_m3).is_some() {
                break;
            }
            free_m3 -= cut_vol_m3;
            max_cut_vol_m3 = max_cut_vol_m3.max(cut_vol_m3);
            cuts += 1;
        }
        assert_eq!(cuts, 6, "expected stop after 6 cuts, got {cuts} with {free_m3:.2} m3 free");
        assert!(free_m3 >= 1.0, "hold must keep >= 1.0 m3 free, got {free_m3:.2}");
    }
}
