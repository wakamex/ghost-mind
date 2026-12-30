//! All-around directional scan executor (`Step::ScanAround`).
//!
//! Sweeps 10 overlapping 45-degree half-angle cones from the ship's current stop to cover the full
//! 3D sphere (every direction lies within 42.4 degrees of at least one cone). Because far player
//! ships discovered by a scan may stay listed for only 1 to 10 seconds, the executor holds
//! `NeedsAnswers`, watches `object_added` and `scan_finished`, and immediately calls `list_ships`
//! plus batched `get_direction` to capture every player ship's name, owner, distance, and unit
//! direction before it drops out of view.

use crate::daemon::NeedsAnswers;
use crate::exec::ExecContext;
use crate::exec::flight::{break_cloak, ensure_uncloaked, is_cloak_refusal, wait_for_flight_unsuppressed};
use crate::exec::harvest::check_scan_within;
use crate::exec::pace::up_to;
use crate::mission::Requirements;
use crate::plan::{UNMET, what_is_lacking};
use crate::resolve::parse_vec3;
use crate::safety::{character_id, is_empty_hull, list_ships};
use anyhow::{Result, bail};
use ghost_world::shapes::{Vec3, parse_id_string};
use gmind_client::{GhostClient, MAX_BATCH_CALLS};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::f64::consts::FRAC_1_SQRT_2;
use std::time::Duration;
use tokio::time::Instant;

const SCANNER: &str = "Directional Scanner";
const SENSOR: &str = "Gravity Sensor";
/// Maximum `directional_scan` half-angle accepted by Ghost Protocol (degrees).
pub(crate) const CONE_ANGLE_DEG: f64 = ghost_world::MAX_DSCAN_HALF_ANGLE_DEG;
/// Longest wait for one directional scan to finish.
pub(crate) const SCAN_LONGEST: Duration = Duration::from_secs(10);
/// Maximum distance (m) at which signatures or Atlas landmarks/wrecks count as local scan hints.
/// Farther landmarks (such as AU-scale planets or gates) are outside directional-scan reach and
/// must not skew local cone priority.
pub(crate) const SCAN_HINT_REACH_M: f64 = 1_000_000.0;
/// Minimum distance (m) for an Atlas landmark/wreck hint so points right on top of the ship
/// (where direction is ill-defined) are ignored.
const MIN_HINT_DISTANCE_M: f64 = 100.0;
/// Minimum interval between `list_ships` captures during an `object_added` burst so asteroid belts
/// or wreck fields emitting dozens of `object_added` events do not saturate the 20 req/s wire limit.
const BURST_CAPTURE_INTERVAL: Duration = Duration::from_millis(350);
/// Wait before retrying a cone that failed with `NOT_ENOUGH_ENERGY`.
const ENERGY_RETRY_WAIT: Duration = Duration::from_secs(4);
/// Maximum retries per cone on `NOT_ENOUGH_ENERGY`.
const MAX_ENERGY_RETRIES: usize = 2;
/// Wait before retrying a cone when the scanner reports it is busy with an in-flight scan.
const BUSY_RETRY_WAIT: Duration = Duration::from_secs(3);
/// Maximum retries per cone when the scanner reports it is busy.
const MAX_BUSY_RETRIES: usize = 4;

fn is_scanner_busy_error(msg: &str) -> bool {
    msg.to_ascii_lowercase().contains("busy")
}

/// One player ship captured during `Step::ScanAround`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ScannedShip {
    pub ball_id: String,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub type_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pilot_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pilot_id: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub owner_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub owner_id: Option<u64>,
    pub empty_hull: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub distance_m: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub direction: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub off_plane_deg: Option<f64>,
}

/// Angle in degrees between `dir` and the system X-Z plane (`0.0` = in-plane, `90.0` = straight
/// up or down along +/-Y), rounded to 0.1 degrees.
pub(crate) fn off_plane_deg(dir: Vec3) -> Option<f64> {
    let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    if !len.is_finite() || len <= 1e-9 {
        return None;
    }
    let deg = (dir[1] / len).abs().clamp(0.0, 1.0).asin().to_degrees();
    Some((deg * 10.0).round() / 10.0)
}

/// Ten unit aim vectors covering the entire 3D sphere within 42.4 degrees (< 45.0 degrees).
///
/// The system plane is X-Z and Y is up, so indices `0..8` are the two 4-point rings at +/-25
/// degrees latitude around the X-Z plane (offset by 45 degrees in azimuth), and indices `8` (+Y
/// up) and `9` (-Y down) are the two polar cones placed last by default.
pub(crate) fn all_around_directions() -> [Vec3; 10] {
    let lat = 25.0_f64.to_radians();
    let (s, c) = lat.sin_cos();
    let d = c * FRAC_1_SQRT_2;
    [
        [c, s, 0.0],
        [0.0, s, c],
        [-c, s, 0.0],
        [0.0, s, -c],
        [d, -s, d],
        [-d, -s, d],
        [-d, -s, -d],
        [d, -s, -d],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
    ]
}

/// Whether `cone_idx` is one of the two Y-axis polar cones (`+Y` up or `-Y` down).
pub(crate) fn is_polar_cone(cone_idx: usize) -> bool {
    cone_idx >= 8
}

/// Ranks all 10 scan cones (`0..10`) by usefulness before a full-sky scan:
/// 1. Cones covering a recent contact or callout (`contact_dirs`), ordered by hit count then best
///    alignment.
/// 2. Cones covering an unresolved signature or in-reach landmark/wreck (`hint_dirs`), ordered by
///    hit count then best alignment.
/// 3. Remaining ecliptic-plane cones (`0..8`).
/// 4. Remaining polar cones (`8` = +Y up, `9` = -Y down), always last unless hinted.
pub(crate) fn rank_scan_cones(contact_dirs: &[Vec3], hint_dirs: &[Vec3]) -> [usize; 10] {
    let dirs = all_around_directions();
    let mut contact_hits = [0usize; 10];
    let mut contact_best = [f64::NEG_INFINITY; 10];
    let mut hint_hits = [0usize; 10];
    let mut hint_best = [f64::NEG_INFINITY; 10];

    let unit_of = |v: Vec3| -> Option<Vec3> {
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if !len.is_finite() || len <= 1e-9 {
            return None;
        }
        Some([v[0] / len, v[1] / len, v[2] / len])
    };

    for &raw in contact_dirs {
        let Some(u) = unit_of(raw) else {
            continue;
        };
        let idx = nearest_cone_index(u);
        let d = dirs[idx][0] * u[0] + dirs[idx][1] * u[1] + dirs[idx][2] * u[2];
        contact_hits[idx] += 1;
        if d > contact_best[idx] {
            contact_best[idx] = d;
        }
    }
    for &raw in hint_dirs {
        let Some(u) = unit_of(raw) else {
            continue;
        };
        let idx = nearest_cone_index(u);
        let d = dirs[idx][0] * u[0] + dirs[idx][1] * u[1] + dirs[idx][2] * u[2];
        hint_hits[idx] += 1;
        if d > hint_best[idx] {
            hint_best[idx] = d;
        }
    }

    let tier = |idx: usize| -> u8 {
        if contact_hits[idx] > 0 {
            0
        } else if hint_hits[idx] > 0 {
            1
        } else if !is_polar_cone(idx) {
            2
        } else {
            3
        }
    };

    let mut order = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    order.sort_by(|&a, &b| {
        let ta = tier(a);
        let tb = tier(b);
        ta.cmp(&tb)
            .then_with(|| match ta {
                0 => contact_hits[b]
                    .cmp(&contact_hits[a])
                    .then_with(|| contact_best[b].total_cmp(&contact_best[a]))
                    .then_with(|| is_polar_cone(a).cmp(&is_polar_cone(b))),
                1 => hint_hits[b]
                    .cmp(&hint_hits[a])
                    .then_with(|| hint_best[b].total_cmp(&hint_best[a]))
                    .then_with(|| is_polar_cone(a).cmp(&is_polar_cone(b))),
                _ => std::cmp::Ordering::Equal,
            })
            .then_with(|| a.cmp(&b))
    });
    order
}

/// Collects local scan hints (`list_signatures` and in-reach Atlas landmarks, wreck fields, and
/// kill zones within [`SCAN_HINT_REACH_M`]) and returns the ranked 10-cone sweep order.
pub(crate) async fn gather_scan_cone_ranking(
    client: &mut impl GhostClient,
    ctx: &ExecContext<'_>,
    solar_system_id: Option<u64>,
    my_pos: Option<Vec3>,
    contact_dirs: &[Vec3],
) -> [usize; 10] {
    let mut hint_dirs: Vec<Vec3> = Vec::new();
    let mut sys_id = solar_system_id;
    let mut pos = my_pos;

    if let Ok(reply) = client.call("list_signatures", json!({})).await {
        let entries = reply["signatures"]
            .as_array()
            .or_else(|| reply["items"].as_array());
        for entry in entries.into_iter().flatten() {
            if entry["resolved"] == true {
                continue;
            }
            if let Some(d) = entry["distance"].as_f64().filter(|d| d.is_finite())
                && d > SCAN_HINT_REACH_M
            {
                continue;
            }
            if let Some(dir) = parse_vec3(&entry["direction"])
                .or_else(|| parse_vec3(&entry["world_direction"]))
            {
                hint_dirs.push(dir);
            } else if let Some(pt) = parse_vec3(&entry["position"]) {
                if pos.is_none()
                    && let Ok(ship) = client.call("get_ship_state", json!({})).await
                {
                    if sys_id.is_none() {
                        sys_id = ship["solar_system_id"].as_u64();
                    }
                    pos = parse_vec3(&ship["position"]);
                }
                if let Some(here) = pos {
                    let delta = [pt[0] - here[0], pt[1] - here[1], pt[2] - here[2]];
                    let dist = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                    if dist.is_finite() && (MIN_HINT_DISTANCE_M..=SCAN_HINT_REACH_M).contains(&dist) {
                        hint_dirs.push(delta);
                    }
                }
            }
        }
    }

    if let Some(atlas) = ctx.options.atlas.as_ref() {
        if (sys_id.is_none() || pos.is_none())
            && let Ok(ship) = client.call("get_ship_state", json!({})).await
        {
            if sys_id.is_none() {
                sys_id = ship["solar_system_id"].as_u64();
            }
            if pos.is_none() {
                pos = parse_vec3(&ship["position"]);
            }
        }
        if let (Some(sid), Some(here)) = (sys_id, pos)
            && let Some(sys) = atlas.system(sid)
        {
            let mut push_in_reach = |pt: Vec3| {
                let delta = [pt[0] - here[0], pt[1] - here[1], pt[2] - here[2]];
                let dist = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                if dist.is_finite() && (MIN_HINT_DISTANCE_M..=SCAN_HINT_REACH_M).contains(&dist) {
                    hint_dirs.push(delta);
                }
            };
            for lm in &sys.landmarks {
                push_in_reach(lm.position);
            }
            for wf in &sys.wreck_fields {
                for &pt in &wf.places {
                    push_in_reach(pt);
                }
            }
            for kz in &sys.kill_zones {
                push_in_reach(kz.position);
            }
        }
    }

    rank_scan_cones(contact_dirs, &hint_dirs)
}

/// Index in `0..10` of [`all_around_directions`] closest in angle to `dir`.
pub(crate) fn nearest_cone_index(dir: Vec3) -> usize {
    let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    if !len.is_finite() || len <= 1e-9 {
        return 0;
    }
    let u = [dir[0] / len, dir[1] / len, dir[2] / len];
    all_around_directions()
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            let da = a[0] * u[0] + a[1] * u[1] + a[2] * u[2];
            let db = b[0] * u[0] + b[1] * u[1] + b[2] * u[2];
            da.total_cmp(&db)
        })
        .map_or(0, |(idx, _)| idx)
}

fn non_empty_str(val: &Value) -> Option<String> {
    val.as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// Reads `list_ships` (with `recall`) and immediately batches `get_direction` for every non-NPC
/// ship currently listed that still lacks a unit direction vector.
async fn capture_player_ships(
    client: &mut impl GhostClient,
    seen: &mut BTreeMap<String, ScannedShip>,
    known_npcs: &mut HashSet<String>,
) {
    let Ok(ships) = list_ships(client).await else {
        return;
    };
    let mut need_dir: Vec<String> = Vec::new();
    for entry in ships["ships"].as_array().into_iter().flatten() {
        let Some(ball_id) = parse_id_string(&entry["ball_id"]) else {
            continue;
        };
        if entry["npc"] == true {
            known_npcs.insert(ball_id.clone());
            seen.remove(&ball_id);
            continue;
        }
        if known_npcs.contains(&ball_id) {
            continue;
        }
        let name = non_empty_str(&entry["name"]);
        let type_name = non_empty_str(&entry["type_name"]);
        let pilot_name = non_empty_str(&entry["pilot_name"]);
        let pilot_id = character_id(&entry["pilot_id"]);
        let owner_name = non_empty_str(&entry["owner_name"]);
        let owner_id = character_id(&entry["owner_id"]);
        let empty_hull = is_empty_hull(entry);
        let distance_m = entry["distance"].as_f64().filter(|d| d.is_finite());

        let record = seen.entry(ball_id.clone()).or_insert_with(|| ScannedShip {
            ball_id: ball_id.clone(),
            name: String::new(),
            type_name: None,
            pilot_name: None,
            pilot_id: None,
            owner_name: None,
            owner_id: None,
            empty_hull,
            distance_m,
            direction: None,
            off_plane_deg: None,
        });
        if let Some(n) = name {
            record.name = n;
        }
        if let Some(t) = type_name {
            record.type_name = Some(t);
        }
        if let Some(p) = pilot_name {
            record.pilot_name = Some(p);
        }
        if let Some(id) = pilot_id {
            record.pilot_id = Some(id);
        }
        if let Some(o) = owner_name {
            record.owner_name = Some(o);
        }
        if let Some(id) = owner_id {
            record.owner_id = Some(id);
        }
        if empty_hull {
            record.empty_hull = true;
        } else if record.pilot_id.is_some() || record.pilot_name.is_some() {
            record.empty_hull = false;
        }
        if let Some(d) = distance_m {
            record.distance_m = Some(d);
        }
        if record.direction.is_none() {
            need_dir.push(ball_id);
        }
    }

    for chunk in need_dir.chunks(MAX_BATCH_CALLS) {
        let batch: Vec<(&str, Value)> = chunk
            .iter()
            .map(|id| ("get_direction", json!({"ball_id": id})))
            .collect();
        let Ok(replies) = client.call_batch(&batch).await else {
            break;
        };
        for (id, reply) in chunk.iter().zip(replies) {
            let Ok(reply) = reply else {
                continue;
            };
            let Some(record) = seen.get_mut(id) else {
                continue;
            };
            if let Some(dir) = parse_vec3(&reply["direction"]) {
                record.direction = Some(dir);
                record.off_plane_deg = off_plane_deg(dir);
            }
            if let Some(dist) = reply["centre_distance"]
                .as_f64()
                .or_else(|| reply["distance"].as_f64())
                .filter(|d| d.is_finite())
            {
                record.distance_m = Some(dist);
            }
        }
    }
}

fn build_report(
    solar_system_id: Option<u64>,
    position: Option<Vec3>,
    cones: usize,
    scans_completed: usize,
    scans_failed: usize,
    interrupted: bool,
    seen: &BTreeMap<String, ScannedShip>,
) -> Value {
    let mut ships: Vec<&ScannedShip> = seen.values().collect();
    ships.sort_by(|a, b| {
        a.distance_m
            .unwrap_or(f64::INFINITY)
            .total_cmp(&b.distance_m.unwrap_or(f64::INFINITY))
            .then_with(|| a.ball_id.cmp(&b.ball_id))
    });
    json!({
        "solar_system_id": solar_system_id,
        "position": position,
        "cones": cones,
        "scans_completed": scans_completed,
        "scans_failed": scans_failed,
        "interrupted": interrupted,
        "ships": ships,
    })
}

/// Finds an online Directional Scanner module when an online Gravity Sensor is also fitted.
pub(crate) fn online_scanner_id(modules: &Value) -> Option<Value> {
    let module_list = modules["modules"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let has_sensor = module_list.iter().any(|m| {
        m["online"] != false
            && m["type_name"]
                .as_str()
                .is_some_and(|n| n.eq_ignore_ascii_case(SENSOR))
    });
    if !has_sensor {
        return None;
    }
    module_list
        .iter()
        .find(|m| {
            m["online"] != false
                && m["type_name"]
                    .as_str()
                    .is_some_and(|n| n.eq_ignore_ascii_case(SCANNER))
        })
        .map(|m| m["module_id"].clone())
}

/// Outcome of scanning a single directional-scan cone for a target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ConeScanOutcome {
    /// A matching target appeared in `list_ships`.
    Found,
    /// The cone completed (or timed out within `max_wait`) without matching.
    Clear,
    /// No online Directional Scanner + Gravity Sensor fitted, or the game refused the scan.
    Unavailable,
}

/// Captures unit direction, off-plane angle, and identity for every non-NPC ship listed in `ships`
/// so real directional-scan hits record where player ships actually sit relative to the X-Z plane.
async fn capture_hit_ship_directions(
    client: &mut impl GhostClient,
    ships: &Value,
) -> Vec<Value> {
    let entries: Vec<&Value> = ships["ships"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|entry| entry["npc"] != true && parse_id_string(&entry["ball_id"]).is_some())
        .collect();
    if entries.is_empty() {
        return Vec::new();
    }
    let ball_ids: Vec<String> = entries
        .iter()
        .filter_map(|entry| parse_id_string(&entry["ball_id"]))
        .collect();
    let mut dirs_by_id: BTreeMap<String, (Option<Vec3>, Option<f64>)> = BTreeMap::new();
    for chunk in ball_ids.chunks(MAX_BATCH_CALLS) {
        let batch: Vec<(&str, Value)> = chunk
            .iter()
            .map(|id| ("get_direction", json!({"ball_id": id})))
            .collect();
        let Ok(replies) = client.call_batch(&batch).await else {
            break;
        };
        for (id, reply) in chunk.iter().zip(replies) {
            let Ok(reply) = reply else {
                continue;
            };
            let dir = parse_vec3(&reply["direction"]);
            let dist = reply["centre_distance"]
                .as_f64()
                .or_else(|| reply["distance"].as_f64())
                .filter(|d| d.is_finite());
            dirs_by_id.insert(id.clone(), (dir, dist));
        }
    }
    entries
        .into_iter()
        .filter_map(|entry| {
            let ball_id = parse_id_string(&entry["ball_id"])?;
            let (dir, dir_dist) = dirs_by_id.get(&ball_id).copied().unwrap_or((None, None));
            let distance_m = dir_dist
                .or_else(|| entry["distance"].as_f64().filter(|d| d.is_finite()));
            let mut rec = serde_json::Map::new();
            rec.insert("ball_id".into(), json!(ball_id));
            if let Some(name) = non_empty_str(&entry["name"]) {
                rec.insert("name".into(), json!(name));
            }
            if let Some(pid) = character_id(&entry["pilot_id"]) {
                rec.insert("pilot_id".into(), json!(pid));
            }
            if let Some(pname) = non_empty_str(&entry["pilot_name"]) {
                rec.insert("pilot_name".into(), json!(pname));
            }
            if let Some(dist) = distance_m {
                rec.insert("distance_m".into(), json!(dist.round()));
            }
            if let Some(d) = dir {
                rec.insert("direction".into(), json!(d));
                if let Some(deg) = off_plane_deg(d) {
                    rec.insert("off_plane_deg".into(), json!(deg));
                }
            }
            Some(Value::Object(rec))
        })
        .collect()
}

/// Scans one cone (`cone_idx` in `0..10`) from `all_around_directions()`, bounded by `max_wait`.
/// Propagates safety aborts from `ctx.watch` as `Err`.
pub(crate) async fn scan_one_cone<F>(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
    cone_idx: usize,
    max_wait: Duration,
    why: &str,
    mut matches_ships: F,
) -> Result<ConeScanOutcome>
where
    F: FnMut(&Value) -> bool,
{
    let dirs = all_around_directions();
    let Some(&[x, y, z]) = dirs.get(cone_idx) else {
        return Ok(ConeScanOutcome::Clear);
    };
    let Ok(modules) = client.call("list_modules", json!({})).await else {
        return Ok(ConeScanOutcome::Unavailable);
    };
    let Some(scanner) = online_scanner_id(&modules) else {
        return Ok(ConeScanOutcome::Unavailable);
    };

    ensure_uncloaked(client, ctx, why).await?;

    let _looks = NeedsAnswers::new(ctx.options.signals.as_ref());
    let mut retries = 0usize;
    let mut busy_retries = 0usize;
    let mut broke_cloak = false;
    let mut overall_end = Instant::now() + max_wait;
    loop {
        wait_for_flight_unsuppressed(client, ctx.options).await;
        let _ = client.wait_event(&[], Duration::ZERO).await;
        let cone = json!({
            "module_id": scanner,
            "angle": CONE_ANGLE_DEG,
            "x": x,
            "y": y,
            "z": z,
        });
        let scan_started = Instant::now();
        if let Err(err) = client.call("directional_scan", cone).await {
            let err_text = format!("{err:#}");
            let within = scan_started.elapsed().min(SCAN_LONGEST);
            if is_scanner_busy_error(&err_text) && busy_retries < MAX_BUSY_RETRIES {
                busy_retries += 1;
                let wait = up_to(BUSY_RETRY_WAIT, ctx.options.poll_interval);
                let _ = ctx
                    .watch(
                        client,
                        &["scan_finished", "object_added"],
                        wait,
                        "waiting for busy scanner",
                    )
                    .await?;
                if let Ok(ships) = client.call("list_ships", json!({})).await
                    && matches_ships(&ships)
                {
                    let found_ships = capture_hit_ship_directions(client, &ships).await;
                    ctx.options.log_decision(
                        "drill_scan",
                        json!({
                            "why": why,
                            "cone": cone_idx + 1,
                            "cone_aim": [x, y, z],
                            "found": true,
                            "ships": found_ships,
                        }),
                    );
                    return Ok(ConeScanOutcome::Found);
                }
                overall_end = Instant::now() + max_wait;
                continue;
            }
            if !broke_cloak
                && is_cloak_refusal(client, Some(&err_text), within).is_some()
                && break_cloak(client, ctx, why).await?
            {
                broke_cloak = true;
                continue;
            }
            ctx.options.log_decision(
                "drill_scan",
                json!({
                    "why": why,
                    "cone": cone_idx + 1,
                    "cone_aim": [x, y, z],
                    "found": false,
                    "refused": err_text,
                }),
            );
            return Ok(ConeScanOutcome::Unavailable);
        }

        let longest = up_to(SCAN_LONGEST, ctx.options.poll_interval).min(overall_end.saturating_duration_since(Instant::now()));
        let ends = Instant::now() + longest;
        let mut last_burst_check: Option<Instant> = None;
        let mut found_ships_snapshot: Option<Value> = None;
        let outcome = loop {
            let remaining = ends.saturating_duration_since(Instant::now());
            let event = ctx
                .watch(
                    client,
                    &["scan_finished", "object_added"],
                    remaining,
                    "scanning for target",
                )
                .await?
                .unwrap_or_default();
            if event["event"] == "object_added" {
                let now = Instant::now();
                if last_burst_check
                    .is_none_or(|at| now.saturating_duration_since(at) >= BURST_CAPTURE_INTERVAL)
                {
                    last_burst_check = Some(now);
                    if let Ok(ships) = client.call("list_ships", json!({})).await
                        && matches_ships(&ships)
                    {
                        found_ships_snapshot = Some(ships);
                        break event;
                    }
                }
                if now >= ends {
                    if let Ok(ships) = client.call("list_ships", json!({})).await
                        && matches_ships(&ships)
                    {
                        found_ships_snapshot = Some(ships);
                    }
                    break event;
                }
                continue;
            }
            if let Ok(ships) = client.call("list_ships", json!({})).await
                && matches_ships(&ships)
            {
                found_ships_snapshot = Some(ships);
            }
            break event;
        };

        if let Some(ships) = found_ships_snapshot {
            let found_ships = capture_hit_ship_directions(client, &ships).await;
            ctx.options.log_decision(
                "drill_scan",
                json!({
                    "why": why,
                    "cone": cone_idx + 1,
                    "cone_aim": [x, y, z],
                    "found": true,
                    "ships": found_ships,
                }),
            );
            return Ok(ConeScanOutcome::Found);
        }

        let is_energy = outcome["payload"]["outcome"] == "failed"
            && outcome["payload"]["reason"] == "NOT_ENOUGH_ENERGY";
        if is_energy {
            let left = overall_end.saturating_duration_since(Instant::now());
            if retries < MAX_ENERGY_RETRIES && !left.is_zero() {
                retries += 1;
                let wait = up_to(ENERGY_RETRY_WAIT, ctx.options.poll_interval).min(left);
                ctx.watch(client, &[], wait, "recharging for next scan").await?;
                continue;
            }
            return Ok(ConeScanOutcome::Clear);
        }
        let within = scan_started.elapsed().min(SCAN_LONGEST);
        if let Err(err) = check_scan_within(client, &outcome, within) {
            let err_text = format!("{err:#}");
            if !broke_cloak
                && is_cloak_refusal(client, Some(&err_text), within).is_some()
                && break_cloak(client, ctx, why).await?
            {
                broke_cloak = true;
                continue;
            }
            ctx.options.log_decision(
                "drill_scan",
                json!({"why": why, "cone": cone_idx + 1, "found": false, "refused": err_text}),
            );
            return Ok(ConeScanOutcome::Unavailable);
        }
        return Ok(ConeScanOutcome::Clear);
    }
}

/// Sweeps overlapping 45-degree directional scan cones covering the full 3D sphere in usefulness
/// order (in-reach signatures/landmarks first, then the X-Z plane, then +Y/-Y poles last),
/// stopping early on the first cone where `matches_ships` sees a target in `list_ships`.
pub(crate) async fn scan_until_target<F>(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
    why: &str,
    mut matches_ships: F,
) -> Result<bool>
where
    F: FnMut(&Value) -> bool,
{
    let order = gather_scan_cone_ranking(client, ctx, None, None, &[]).await;
    let mut cones_scanned = 0usize;
    for cone_idx in order {
        match scan_one_cone(client, ctx, cone_idx, SCAN_LONGEST, why, &mut matches_ships).await? {
            ConeScanOutcome::Found => return Ok(true),
            ConeScanOutcome::Unavailable => return Ok(false),
            ConeScanOutcome::Clear => cones_scanned += 1,
        }
    }
    ctx.options.log_decision(
        "drill_scan",
        json!({"why": why, "cones_scanned": cones_scanned, "found": false}),
    );
    Ok(false)
}

/// Maximum range (m) for `Step::Look` (`list_nearby`).
pub const MAX_LOOK_RANGE_M: f64 = 500_000.0;

/// Executes `Step::CastQuote`: read-only `get_cast_quote` check without casting or laying a torch.
/// Logs a shared `cast_quote` decision with either the quote or the game's refusal.
pub async fn execute_cast_quote(
    client: &mut impl GhostClient,
    system: Option<u64>,
    point: Option<[f64; 3]>,
    target_id: Option<u64>,
    lanterns: Option<u32>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let mut args = serde_json::Map::new();
    if let Some([x, y, z]) = point {
        let ship = client.call("get_ship_state", json!({})).await?;
        let here = crate::resolve::parse_vec3(&ship["position"])
            .ok_or_else(|| anyhow::anyhow!("ship position unavailable for cast_quote point distance"))?;
        let dist = ghost_world::shapes::norm(ghost_world::shapes::sub([x, y, z], here));
        args.insert("target_id".into(), json!(target_id.unwrap_or(0)));
        args.insert("x".into(), json!(x));
        args.insert("y".into(), json!(y));
        args.insert("z".into(), json!(z));
        args.insert("distance".into(), json!(dist));
    } else if let Some(tid) = target_id {
        args.insert("target_id".into(), json!(tid));
    } else if let Some(sys) = system {
        args.insert("target_id".into(), json!(sys));
    }
    if let Some(l) = lanterns {
        args.insert("lanterns".into(), json!(l));
    }
    let detail = match client.call("get_cast_quote", Value::Object(args.clone())).await {
        Ok(quote) => json!({
            "ok": true,
            "args": args,
            "quote": quote,
        }),
        Err(err) => json!({
            "ok": false,
            "args": args,
            "error": format!("{err:#}"),
        }),
    };
    ctx.options.log_decision("cast_quote", detail.clone());
    Ok(detail)
}

/// Whether `command` is a strictly read-only Ghost Protocol `observe`-scope query safe to run via
/// `Step::Inspect` (including in strict/co-pilot missions). Excludes `observe`-scope commands that
/// dismiss UI state, answer prompts, or build transactions.
pub fn is_read_only_observe_command(command: &str) -> bool {
    let cmd = command.trim();
    if gmind_client::catalog::scope_of(cmd) != Some("observe") {
        return false;
    }
    if matches!(
        cmd,
        "answer_prompt"
            | "build_move_call"
            | "dismiss_keeper_message"
            | "get_chain_account"
            | "get_wallet"
            | "get_wallet_overview"
            | "list_contacts"
            | "list_keys"
            | "list_notifications"
            | "list_wallet_transactions"
            | "read_dapp_page"
            | "restart_tutorial"
            | "skip_objective"
            | "skip_tutorial"
    ) {
        return false;
    }
    cmd.starts_with("get_")
        || cmd.starts_with("list_")
        || matches!(
            cmd,
            "available_commands"
                | "audit_tribe_member"
                | "check_placement"
                | "find_character"
                | "find_services"
                | "look_around"
                | "preview_recipe"
                | "show_info"
        )
}

/// Maximum serialized byte size of an `inspect` result embedded verbatim in a comms `NEWS` record.
const MAX_INSPECT_LOG_BYTES: usize = 24_000;

fn cap_inspect_result_for_log(result: &Value) -> Value {
    let raw = result.to_string();
    if raw.len() <= MAX_INSPECT_LOG_BYTES {
        return result.clone();
    }
    let mut end = 20_000.min(raw.len());
    while end > 0 && !raw.is_char_boundary(end) {
        end -= 1;
    }
    json!({
        "truncated": true,
        "bytes": raw.len(),
        "preview": &raw[..end],
    })
}

/// Executes `Step::Inspect`: runs a strictly read-only `observe` command (such as
/// `list_exterior_spots` or `get_merge_preview`) without moving or mutating state, and logs the
/// exact result or refusal in a shared `inspect` decision record forwarded over comms `NEWS`.
pub async fn execute_inspect(
    client: &mut impl GhostClient,
    command: &str,
    arguments: &Value,
    options: &crate::runner::RunOptions,
) -> Result<Value> {
    let cmd = command.trim();
    anyhow::ensure!(
        is_read_only_observe_command(cmd),
        "inspect only allows read-only observe commands, not \"{cmd}\""
    );
    anyhow::ensure!(
        arguments.is_object(),
        "inspect arguments must be a JSON object"
    );
    match client.call(cmd, arguments.clone()).await {
        Ok(result) => {
            options.log_decision(
                "inspect",
                json!({
                    "ok": true,
                    "command": cmd,
                    "arguments": arguments,
                    "result": cap_inspect_result_for_log(&result),
                }),
            );
            Ok(json!({
                "ok": true,
                "command": cmd,
                "arguments": arguments,
                "result": result,
            }))
        }
        Err(err) => {
            let detail = json!({
                "ok": false,
                "command": cmd,
                "arguments": arguments,
                "error": format!("{err:#}"),
            });
            options.log_decision("inspect", detail.clone());
            Ok(detail)
        }
    }
}

/// Executes `Step::Look`: queries `list_nearby` up to `range_m` (default and max 500 km) without
/// moving the ship, sorts objects by distance, logs a shared `look_around` decision, and returns
/// the list.
pub async fn execute_look(
    client: &mut impl GhostClient,
    range_m: Option<f64>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let range = range_m
        .filter(|r| r.is_finite() && *r > 0.0)
        .unwrap_or(MAX_LOOK_RANGE_M)
        .min(MAX_LOOK_RANGE_M);
    let nearby = client
        .call("list_nearby", json!({"distance": range}))
        .await?;
    let mut objects: Vec<Value> = nearby["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|obj| {
            let dist = obj["distance"]
                .as_f64()
                .or_else(|| obj["distance_m"].as_f64())
                .unwrap_or(0.0);
            json!({
                "ball_id": obj["ball_id"],
                "type_name": obj["type_name"],
                "name": obj["name"],
                "group_name": obj["group_name"],
                "distance_m": dist.round(),
            })
        })
        .collect();
    objects.sort_by(|a, b| {
        let da = a["distance_m"].as_f64().unwrap_or(f64::INFINITY);
        let db = b["distance_m"].as_f64().unwrap_or(f64::INFINITY);
        da.total_cmp(&db)
    });
    let detail = json!({
        "range_m": range,
        "count": objects.len(),
        "objects": objects,
    });
    ctx.options.log_decision("look_around", detail.clone());
    Ok(detail)
}

/// Executes `Step::ScanAround`: verifies scanner + gravity sensor, sweeps either 10 overlapping
/// 45-degree cones covering the full 3D sphere or 1 aimed cone when `point` or `direction` is
/// supplied, and keeps every player ship seen with name, owner, distance, and unit direction.
pub async fn execute_scan_around(
    client: &mut impl GhostClient,
    scanner_id: Option<u64>,
    point: Option<Vec3>,
    direction: Option<Vec3>,
    angle_deg: Option<f64>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    if point.is_some() && direction.is_some() {
        bail!("scan_around accepts either point or direction, not both");
    }
    let scan_angle = match angle_deg {
        Some(a)
            if a.is_finite()
                && (ghost_world::MIN_DSCAN_HALF_ANGLE_DEG..=ghost_world::MAX_DSCAN_HALF_ANGLE_DEG)
                    .contains(&a) =>
        {
            a
        }
        Some(a) => bail!(
            "scan_around angle_deg ({a}) must be between {} and {} degrees",
            ghost_world::MIN_DSCAN_HALF_ANGLE_DEG,
            ghost_world::MAX_DSCAN_HALF_ANGLE_DEG
        ),
        None => CONE_ANGLE_DEG,
    };
    let modules = client.call("list_modules", json!({})).await?;
    let requires = Requirements {
        modules: vec![SCANNER.to_owned(), SENSOR.to_owned()],
        ..Requirements::default()
    };
    if let Some(what) = what_is_lacking(&requires, &modules, &Value::Null, 0.0) {
        bail!("{UNMET}: {what}, without which scan_around cannot scan");
    }
    let module_list = modules["modules"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let has_online = |wanted: &str| {
        module_list.iter().any(|m| {
            m["online"] != false
                && m["type_name"]
                    .as_str()
                    .is_some_and(|n| n.eq_ignore_ascii_case(wanted))
        })
    };
    if !has_online(SENSOR) {
        bail!("{UNMET}: module \"{SENSOR}\" is offline, without which scan_around cannot scan");
    }
    let scanner = match scanner_id {
        Some(id) => Value::from(id),
        None => module_list
            .iter()
            .find(|m| {
                m["online"] != false
                    && m["type_name"]
                        .as_str()
                        .is_some_and(|n| n.eq_ignore_ascii_case(SCANNER))
            })
            .map(|m| m["module_id"].clone())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "{UNMET}: module \"{SCANNER}\" is offline, without which scan_around cannot scan"
                )
            })?,
    };

    let ship = client.call("get_ship_state", json!({})).await.ok();
    let solar_system_id = ship.as_ref().and_then(|s| s["solar_system_id"].as_u64());
    let position = ship.as_ref().and_then(|s| parse_vec3(&s["position"]));

    ensure_uncloaked(client, ctx, "scan_around").await?;

    let mut seen: BTreeMap<String, ScannedShip> = BTreeMap::new();
    let mut known_npcs: HashSet<String> = HashSet::new();
    capture_player_ships(client, &mut seen, &mut known_npcs).await;

    let sweep_dirs: Vec<Vec3> = if let Some(target_point) = point {
        let origin = position.ok_or_else(|| {
            anyhow::anyhow!("scan_around with point requires ship position from get_ship_state")
        })?;
        let aim = ghost_world::shapes::normalize(ghost_world::shapes::sub(target_point, origin))
            .ok_or_else(|| {
                anyhow::anyhow!("scan_around point coincides with current ship position")
            })?;
        vec![aim]
    } else if let Some(raw_dir) = direction {
        let aim = ghost_world::shapes::normalize(raw_dir)
            .ok_or_else(|| anyhow::anyhow!("scan_around direction must be a non-zero vector"))?;
        vec![aim]
    } else {
        let contact_dirs: Vec<Vec3> = seen
            .values()
            .filter(|s| !s.empty_hull)
            .filter_map(|s| s.direction)
            .collect();
        let order =
            gather_scan_cone_ranking(client, ctx, solar_system_id, position, &contact_dirs).await;
        let all = all_around_directions();
        order.into_iter().map(|i| all[i]).collect()
    };
    let planned_cones = sweep_dirs.len();
    let mut scans_completed = 0usize;
    let mut scans_failed = 0usize;
    let mut broke_cloak = false;

    // Hold NeedsAnswers so background machine orders never delay looks during the 1 to 10 s window.
    let _looks = NeedsAnswers::new(ctx.options.signals.as_ref());

    let log_partial = |ctx: &ExecContext<'_>, completed: usize, failed: usize, seen: &BTreeMap<String, ScannedShip>| {
        let partial = build_report(
            solar_system_id,
            position,
            planned_cones,
            completed,
            failed,
            true,
            seen,
        );
        ctx.options.log_decision("scan_around", partial);
    };

    for [x, y, z] in sweep_dirs {
        let mut retries = 0usize;
        let mut busy_retries = 0usize;
        loop {
            wait_for_flight_unsuppressed(client, ctx.options).await;
            let _ = client.wait_event(&[], Duration::ZERO).await;
            let cone = json!({
                "module_id": scanner,
                "angle": scan_angle,
                "x": x,
                "y": y,
                "z": z,
            });
            let scan_started = Instant::now();
            if let Err(err) = client.call("directional_scan", cone).await {
                let err_text = format!("{err:#}");
                let within = scan_started.elapsed().min(SCAN_LONGEST);
                if is_scanner_busy_error(&err_text) && busy_retries < MAX_BUSY_RETRIES {
                    busy_retries += 1;
                    let wait = up_to(BUSY_RETRY_WAIT, ctx.options.poll_interval);
                    if let Err(wait_err) = ctx
                        .watch(
                            client,
                            &["scan_finished", "object_added"],
                            wait,
                            "waiting for busy scanner",
                        )
                        .await
                    {
                        log_partial(ctx, scans_completed, scans_failed, &seen);
                        return Err(wait_err);
                    }
                    capture_player_ships(client, &mut seen, &mut known_npcs).await;
                    continue;
                }
                if !broke_cloak
                    && is_cloak_refusal(client, Some(&err_text), within).is_some()
                {
                    broke_cloak = true;
                    if break_cloak(client, ctx, "scan_around refused while cloaked").await? {
                        continue;
                    }
                }
                log_partial(ctx, scans_completed, scans_failed, &seen);
                return Err(err);
            }

            let longest = up_to(SCAN_LONGEST, ctx.options.poll_interval);
            let ends = Instant::now() + longest;
            let mut last_burst_capture: Option<Instant> = None;
            let outcome = loop {
                let remaining = ends.saturating_duration_since(Instant::now());
                let event = match ctx
                    .watch(
                        client,
                        &["scan_finished", "object_added"],
                        remaining,
                        "scanning all around",
                    )
                    .await
                {
                    Ok(ev) => ev.unwrap_or_default(),
                    Err(err) => {
                        log_partial(ctx, scans_completed, scans_failed, &seen);
                        return Err(err);
                    }
                };
                if event["event"] == "object_added" {
                    let now = Instant::now();
                    if last_burst_capture.is_none_or(|at| now.saturating_duration_since(at) >= BURST_CAPTURE_INTERVAL) {
                        capture_player_ships(client, &mut seen, &mut known_npcs).await;
                        last_burst_capture = Some(now);
                    }
                    continue;
                }
                capture_player_ships(client, &mut seen, &mut known_npcs).await;
                break event;
            };

            let is_energy = outcome["payload"]["outcome"] == "failed"
                && outcome["payload"]["reason"] == "NOT_ENOUGH_ENERGY";
            if is_energy {
                if retries < MAX_ENERGY_RETRIES {
                    retries += 1;
                    let wait = up_to(ENERGY_RETRY_WAIT, ctx.options.poll_interval);
                    if let Err(err) = ctx
                        .watch(client, &[], wait, "recharging for next scan")
                        .await
                    {
                        log_partial(ctx, scans_completed, scans_failed, &seen);
                        return Err(err);
                    }
                    continue;
                }
                scans_failed += 1;
                break;
            }

            let within = scan_started.elapsed().min(SCAN_LONGEST);
            if let Err(err) = check_scan_within(client, &outcome, within) {
                let err_text = format!("{err:#}");
                if !broke_cloak
                    && is_cloak_refusal(client, Some(&err_text), within).is_some()
                {
                    broke_cloak = true;
                    if break_cloak(client, ctx, "scan_around refused while cloaked").await? {
                        continue;
                    }
                }
                log_partial(ctx, scans_completed, scans_failed, &seen);
                return Err(err);
            }
            if outcome["event"] == "scan_finished" {
                scans_completed += 1;
            } else {
                scans_failed += 1;
            }
            break;
        }
    }

    let report = build_report(
        solar_system_id,
        position,
        planned_cones,
        scans_completed,
        scans_failed,
        scans_completed == 0 && scans_failed > 0,
        &seen,
    );
    ctx.options.log_decision("scan_around", report.clone());
    if scans_completed == 0 && scans_failed > 0 {
        bail!(
            "scan_around completed 0 of {planned_cones} cones ({scans_failed} failed without finishing)"
        );
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::{LeapGame, SCANNER_ID};
    use crate::runner::{RunOptions, run_mission};
    use crate::step::parse_mission_str;
    use ghost_world::shapes::{dot, norm};
    use std::collections::VecDeque;
    use std::sync::Arc;

    #[test]
    fn all_around_directions_cover_full_sphere_within_45_deg() {
        let dirs = all_around_directions();
        assert_eq!(dirs.len(), 10);
        for d in &dirs {
            assert!((norm(*d) - 1.0).abs() < 1e-9, "not unit length: {d:?}");
        }
        // Y is up: cones 8 (+Y) and 9 (-Y) are the two polar cones, placed last by default.
        assert_eq!(dirs[8], [0.0, 1.0, 0.0]);
        assert_eq!(dirs[9], [0.0, -1.0, 0.0]);
        for (idx, d) in dirs[..8].iter().enumerate() {
            assert!(
                d[1].abs() < 0.5,
                "plane cone {idx} should sit near X-Z plane (25 deg), got {d:?}"
            );
        }
        // Every direction on the X-Z system plane is covered within 34 deg (< 45 deg) by cones
        // 0..8 alone (worst azimuth midpoint is acos(cos(25)*cos(22.5)) = 33.1 deg).
        for k in 0..360 {
            let a = f64::from(k).to_radians();
            let p = [a.cos(), 0.0, a.sin()];
            let best_plane = dirs[..8].iter().map(|d| dot(p, *d)).fold(-1.0_f64, f64::max);
            let deg = best_plane.clamp(-1.0, 1.0).acos().to_degrees();
            assert!(deg < 34.0, "X-Z plane angle {k} deg uncovered by plane cones ({deg:.2} deg)");
        }
        let n = 20_000usize;
        let phi = (1.0 + 5.0_f64.sqrt()) / 2.0;
        let mut worst_cos = 1.0_f64;
        for i in 0..n {
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let theta = std::f64::consts::TAU * i as f64 / phi;
            let p = [r * theta.cos(), r * theta.sin(), z];
            let best = dirs.iter().map(|d| dot(p, *d)).fold(-1.0_f64, f64::max);
            worst_cos = worst_cos.min(best);
        }
        let worst_deg = worst_cos.clamp(-1.0, 1.0).acos().to_degrees();
        assert!(worst_deg < 43.0, "worst uncovered angle {worst_deg:.2} deg exceeds 43 deg");
    }

    #[test]
    fn rank_scan_cones_puts_contacts_then_hints_then_plane_then_y_poles_last() {
        let dirs = all_around_directions();

        // With nothing known, all 8 X-Z plane cones come first and +Y/-Y poles (8, 9) are last.
        assert_eq!(rank_scan_cones(&[], &[]), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);

        // Recent contact beats hints, multiple hints beat single hint, unhinted plane cones come
        // before unhinted Y poles.
        let order = rank_scan_cones(
            &[dirs[3]],
            &[dirs[6], dirs[6], dirs[1]],
        );
        assert_eq!(order[0], 3, "contact cone must rank first: {order:?}");
        assert_eq!(order[1], 6, "multi-hint cone must rank second: {order:?}");
        assert_eq!(order[2], 1, "single-hint cone must rank third: {order:?}");
        assert_eq!(&order[8..], &[8, 9], "unhinted Y poles must remain last: {order:?}");

        // A real hint straight up (+Y) does promote cone 8 while leaving -Y (9) last.
        let up_order = rank_scan_cones(&[], &[[0.0, 1.0, 0.0]]);
        assert_eq!(up_order[0], 8, "hinted +Y cone must move to front: {up_order:?}");
        assert_eq!(up_order[9], 9, "unhinted -Y cone must remain last: {up_order:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn gather_scan_cone_ranking_uses_in_reach_hints_and_ignores_far_landmarks() {
        let dirs = all_around_directions();
        let mut mock = gmind_client::MockClient::new();
        // Unresolved signature within reach in cone 5; resolved signature in cone 2 (ignored);
        // far signature beyond SCAN_HINT_REACH_M in cone 9 (-Y, ignored).
        mock.set_default(
            "list_signatures",
            json!({
                "signatures": [
                    {"scan_id": "1", "distance": 250_000.0, "direction": dirs[5], "resolved": false},
                    {"scan_id": "2", "distance": 150_000.0, "direction": dirs[2], "resolved": true},
                    {"scan_id": "3", "distance": 2_500_000.0, "direction": dirs[9], "resolved": false}
                ]
            }),
        );
        // Atlas has an in-reach landmark in cone 7 (180 km) and a far landmark in cone 8 (+Y, 5,000 km).
        let mut atlas = ghost_world::atlas::Atlas::default();
        let sys = atlas.system_mut(30_000_001);
        sys.landmarks.push(ghost_world::atlas::AtlasLandmark {
            kind: "gate".into(),
            name: "Near Gate".into(),
            position: [dirs[7][0] * 180_000.0, dirs[7][1] * 180_000.0, dirs[7][2] * 180_000.0],
            to_system_id: None,
            to_system_name: None,
            radius_m: None,
            frostline_m: None,
            sun_frostline_m: None,
        });
        sys.landmarks.push(ghost_world::atlas::AtlasLandmark {
            kind: "planet".into(),
            name: "Far Planet".into(),
            position: [0.0, 5_000_000.0, 0.0],
            to_system_id: None,
            to_system_name: None,
            radius_m: None,
            frostline_m: None,
            sun_frostline_m: None,
        });

        let opts = RunOptions {
            atlas: Some(atlas),
            ..RunOptions::default()
        };
        let ctx = ExecContext::new(0.0, &opts);
        let order = gather_scan_cone_ranking(&mut mock, &ctx, Some(30_000_001), Some([0.0; 3]), &[]).await;
        assert!(
            order[..2].contains(&5) && order[..2].contains(&7),
            "expected in-reach signature (5) and landmark (7) in top 2, got {order:?}"
        );
        assert_eq!(
            &order[8..],
            &[8, 9],
            "far landmark (+Y, 5000 km) and far signature (-Y, 2500 km) must not promote poles: {order:?}"
        );
    }

    /// Minimal client simulating a far player ship that only appears briefly on `object_added`
    /// during cone #4 and drops back out of `list_ships` before `scan_finished`.
    struct ScanMock {
        scans: Vec<[f64; 3]>,
        pending_events: VecDeque<Value>,
        transient_visible: bool,
        energy_fail_once: bool,
        burst_count_on_cone_1: usize,
        timeout_cone_1: bool,
        timeout_all: bool,
        cloaked: bool,
        throttle_calls: Vec<f64>,
        list_ships_calls: usize,
        refuse_reason: Option<(&'static str, &'static str)>,
        modules: Vec<Value>,
    }

    impl ScanMock {
        fn new() -> Self {
            Self {
                scans: Vec::new(),
                pending_events: VecDeque::new(),
                transient_visible: false,
                energy_fail_once: false,
                burst_count_on_cone_1: 0,
                timeout_cone_1: false,
                timeout_all: false,
                cloaked: false,
                throttle_calls: Vec::new(),
                list_ships_calls: 0,
                refuse_reason: None,
                modules: vec![
                    json!({"module_id": SCANNER_ID, "type_name": "Directional Scanner", "online": true}),
                    json!({"module_id": 106, "type_name": "Gravity Sensor", "online": true}),
                ],
            }
        }
    }

    impl GhostClient for ScanMock {
        type Beside = gmind_client::MockClient;

        async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
            match command {
                "list_modules" => Ok(json!({"modules": self.modules})),
                "get_ship_state" => {
                    let moving = self.throttle_calls.last().copied().unwrap_or(0.0).abs() > 0.01;
                    Ok(json!({
                        "in_space": true,
                        "solar_system_id": 30000001,
                        "position": [0.0, 0.0, 0.0],
                        "speed": if moving { 5.0 } else { 0.0 },
                        "mode_name": if moving { "manual" } else { "stop" },
                        "velocity": [0.0, 0.0, 0.0],
                        "hull_damage": 0.0,
                        "hull_hp": 2100.0,
                    }))
                }
                "get_vitals" => Ok(json!({
                    "in_space": true,
                    "capacitor": 500.0,
                    "max_capacitor": 600.0,
                    "hull_damage": 0.0,
                    "hull_hp": 2100.0,
                })),
                "get_temperature" => Ok(json!({"external_k": 20.0, "internal_k": 290.0, "overheat_at": 600.0})),
                "get_shell_status" => Ok(json!({"injuries": 0.0, "strain": 0.0, "corruption": 0.0})),
                "list_ships" => {
                    self.list_ships_calls += 1;
                    let mut ships = vec![
                        json!({
                            "ball_id": "2001",
                            "name": "Manned Hull",
                            "type_name": "Skiff",
                            "npc": false,
                            "pilot_name": "Alice",
                            "pilot_id": 1001,
                            "owner_name": "Alice",
                            "owner_id": 1001,
                            "distance": 180000.0,
                        }),
                        json!({
                            "ball_id": "2002",
                            "name": "Parked Mule",
                            "type_name": "Barge",
                            "npc": false,
                            "pilot_id": null,
                            "owner_name": "Bob",
                            "owner_id": 1002,
                            "distance": 420000.0,
                        }),
                        json!({
                            "ball_id": "3001",
                            "name": "Frail Mycena",
                            "type_name": "Frail Mycena",
                            "npc": true,
                            "distance": 90000.0,
                        }),
                    ];
                    if self.transient_visible {
                        ships.push(json!({
                            "ball_id": "2003",
                            "name": "Far Scout",
                            "type_name": "Needle",
                            "npc": false,
                            "pilot_name": "Cara",
                            "pilot_id": 1003,
                            "owner_name": "Cara",
                            "owner_id": 1003,
                            "distance": 1250000.0,
                        }));
                    }
                    Ok(json!({"ships": ships}))
                }
                "get_direction" => match arguments["ball_id"].as_str() {
                    Some("2001") => Ok(json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 180000.0})),
                    Some("2002") => Ok(json!({"direction": [0.0, 1.0, 0.0], "centre_distance": 420000.0})),
                    Some("2003") if self.transient_visible => {
                        Ok(json!({"direction": [0.0, 0.0, -1.0], "centre_distance": 1250000.0}))
                    }
                    _ => bail!("No object"),
                },
                "set_throttle" => {
                    let frac = arguments["fraction"].as_f64().unwrap_or(0.0);
                    self.throttle_calls.push(frac);
                    if frac.abs() > 0.01 {
                        self.cloaked = false;
                        self.refuse_reason = None;
                    }
                    Ok(json!({"issued": true, "requested_fraction": frac}))
                }
                "stop" => Ok(json!({"issued": true})),
                "directional_scan" => {
                    assert_eq!(arguments["module_id"], json!(SCANNER_ID));
                    assert_eq!(arguments["angle"], json!(45.0));
                    let aim = [
                        arguments["x"].as_f64().unwrap(),
                        arguments["y"].as_f64().unwrap(),
                        arguments["z"].as_f64().unwrap(),
                    ];
                    self.scans.push(aim);
                    if self.cloaked {
                        self.refuse_reason = Some((
                            "REFUSED",
                            "Interference from the cloaking you are doing is preventing your systems from functioning at this time.",
                        ));
                        self.pending_events.push_back(json!({
                            "event": "scan_finished",
                            "payload": {"outcome": "failed", "reason": "REFUSED"},
                        }));
                    } else if let Some((reason, _)) = self.refuse_reason {
                        self.pending_events.push_back(json!({
                            "event": "scan_finished",
                            "payload": {"outcome": "failed", "reason": reason},
                        }));
                    } else if self.energy_fail_once && self.scans.len() == 2 {
                        self.energy_fail_once = false;
                        self.pending_events.push_back(json!({
                            "event": "scan_finished",
                            "payload": {"outcome": "failed", "reason": "NOT_ENOUGH_ENERGY"},
                        }));
                    } else if self.timeout_all || (self.timeout_cone_1 && self.scans.len() == 1) {
                        // Emit nothing so the cone times out without scan_finished.
                    } else {
                        if self.scans.len() == 1 {
                            for _ in 0..self.burst_count_on_cone_1 {
                                self.pending_events.push_back(json!({"event": "object_added"}));
                            }
                        }
                        if self.scans.len() == 4 {
                            self.pending_events.push_back(json!({"event": "object_added"}));
                        }
                        self.pending_events.push_back(json!({
                            "event": "scan_finished",
                            "payload": {"outcome": "finished"},
                        }));
                    }
                    Ok(json!({"issued": true}))
                }
                _ => Ok(json!({})),
            }
        }

        async fn beside(&self) -> Result<Self::Beside> {
            bail!("not needed in ScanMock")
        }

        fn holds_lease(&self) -> bool {
            true
        }

        async fn try_claim(&mut self, _: &str, _: u32) -> Result<Value> {
            Ok(json!({"granted": true}))
        }

        async fn release(&mut self) -> Result<()> {
            Ok(())
        }

        async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
            if !names.is_empty()
                && let Some(ev) = self.pending_events.pop_front()
            {
                self.transient_visible = ev["event"] == "object_added";
                return Ok(Some(ev));
            }
            if !timeout.is_zero() {
                tokio::time::sleep(timeout).await;
            }
            Ok(None)
        }

        fn recent_events(&self, name: &str, _: Duration) -> Option<Vec<Value>> {
            if name == "game_message"
                && let Some((_, text)) = self.refuse_reason
            {
                return Some(vec![json!({"payload": {"kind": "notify", "text": text}})]);
            }
            Some(Vec::new())
        }

        fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
            None
        }

        fn since_landing(&self) -> Option<Duration> {
            None
        }

        fn set_harmless(&self, _: HashSet<String>) {}

        fn is_in_front(&self) -> Option<bool> {
            None
        }
    }

    #[tokio::test(start_paused = true)]
    async fn scan_around_captures_transient_far_player_ships_with_name_owner_distance_and_direction() {
        let mut mock = ScanMock::new();
        mock.energy_fail_once = true;
        let opts = RunOptions {
            allowed_scopes: vec!["observe".into(), "ship".into()],
            ..RunOptions::default()
        };
        let steps = parse_mission_str(r#"[{"do": "scan_around"}]"#).unwrap();
        let report = run_mission(&mut mock, &steps, &opts).await.unwrap();
        let out = &report.steps[0].detail;

        // 10 cones + 1 retry after NOT_ENOUGH_ENERGY.
        assert_eq!(mock.scans.len(), 11);
        assert_eq!(out["cones"], 10);
        assert_eq!(out["scans_completed"], 10);
        assert_eq!(out["scans_failed"], 0);
        assert_eq!(out["interrupted"], false);

        let ships = out["ships"].as_array().unwrap();
        // NPC 3001 excluded; manned 2001, empty player hull 2002, and transient far ship 2003 kept.
        assert_eq!(ships.len(), 3, "{ships:?}");
        assert_eq!(ships[0]["ball_id"], "2001");
        assert_eq!(ships[0]["name"], "Manned Hull");
        assert_eq!(ships[0]["owner_name"], "Alice");
        assert_eq!(ships[0]["distance_m"], 180000.0);
        assert_eq!(ships[0]["direction"], json!([1.0, 0.0, 0.0]));
        assert_eq!(ships[0]["off_plane_deg"], json!(0.0));

        assert_eq!(ships[1]["ball_id"], "2002");
        assert_eq!(ships[1]["name"], "Parked Mule");
        assert_eq!(ships[1]["owner_name"], "Bob");
        assert_eq!(ships[1]["empty_hull"], true);
        assert_eq!(ships[1]["direction"], json!([0.0, 1.0, 0.0]));
        assert_eq!(ships[1]["off_plane_deg"], json!(90.0));

        assert_eq!(ships[2]["ball_id"], "2003");
        assert_eq!(ships[2]["name"], "Far Scout");
        assert_eq!(ships[2]["pilot_name"], "Cara");
        assert_eq!(ships[2]["owner_name"], "Cara");
        assert_eq!(ships[2]["distance_m"], 1250000.0);
        assert_eq!(ships[2]["direction"], json!([0.0, 0.0, -1.0]));
        assert_eq!(ships[2]["off_plane_deg"], json!(0.0));

        // Up (+Y) and down (-Y) poles must be the last two cones scanned when nothing points there.
        let last_two = &mock.scans[mock.scans.len() - 2..];
        assert_eq!(last_two[0], [0.0, 1.0, 0.0]);
        assert_eq!(last_two[1], [0.0, -1.0, 0.0]);
    }

    #[tokio::test(start_paused = true)]
    async fn scan_around_requires_scanner_and_sensor_and_fails_on_shield_refusal() {
        let mut missing_sensor = ScanMock::new();
        missing_sensor.modules.retain(|m| m["type_name"] != "Gravity Sensor");
        let opts = RunOptions::default();
        let steps = parse_mission_str(r#"[{"do": "scan_around"}]"#).unwrap();
        let err = run_mission(&mut missing_sensor, &steps, &opts).await.unwrap_err();
        assert!(err.to_string().contains("Gravity Sensor"), "{err:#}");
        assert!(missing_sensor.scans.is_empty());

        let mut shielded = ScanMock::new();
        shielded.refuse_reason = Some(("REFUSED", "Not possible while the Mass Displacement Shield is active."));
        let err = run_mission(&mut shielded, &steps, &opts).await.unwrap_err();
        assert!(err.to_string().contains("Mass Displacement Shield"), "{err:#}");

        // Works through LeapGame with real scanner module and signal hooks.
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        let opts = RunOptions {
            signals: Some(Arc::clone(&game.signals)),
            allowed_scopes: vec!["observe".into(), "ship".into()],
            ..RunOptions::default()
        };
        let report = run_mission(&mut game, &steps, &opts).await.unwrap();
        assert_eq!(game.scans.len(), 10);
        assert_eq!(report.steps[0].detail["scans_completed"], 10);

        // Strict lint rejects numeric scanner_id.
        let strict = crate::lint::lint_steps(
            parse_mission_str(r#"[{"do": "scan_around", "scanner_id": 105}]"#).unwrap(),
            crate::lint::LintOptions { strict: true },
        );
        assert!(strict.has_errors(), "strict lint must reject numeric scanner_id");
    }

    #[tokio::test(start_paused = true)]
    async fn scan_around_throttles_object_added_bursts_counts_timeouts_and_rejects_offline_modules() {
        let steps = parse_mission_str(r#"[{"do": "scan_around"}]"#).unwrap();
        let opts = RunOptions {
            allowed_scopes: vec!["observe".into(), "ship".into()],
            ..RunOptions::default()
        };

        // 1. A burst of 20 immediate object_added events on cone 1 is throttled to 1 burst capture
        // instead of 20 back-to-back list_ships calls.
        let mut burst = ScanMock::new();
        burst.burst_count_on_cone_1 = 20;
        let report = run_mission(&mut burst, &steps, &opts).await.unwrap();
        assert_eq!(report.steps[0].detail["scans_completed"], 10);
        // Preflight + initial capture + 10 cones (each scan_finished + at most 2 burst captures).
        assert!(
            burst.list_ships_calls < 20,
            "expected burst throttling to keep list_ships calls bounded, got {}",
            burst.list_ships_calls
        );

        // 2. A timed-out cone (no scan_finished event) increments scans_failed, not scans_completed.
        let mut timed_out = ScanMock::new();
        timed_out.timeout_cone_1 = true;
        let report = run_mission(&mut timed_out, &steps, &opts).await.unwrap();
        assert_eq!(report.steps[0].detail["scans_completed"], 9);
        assert_eq!(report.steps[0].detail["scans_failed"], 1);

        // 3. Offline Gravity Sensor or offline Directional Scanner fails cleanly before scanning.
        let mut offline_sensor = ScanMock::new();
        offline_sensor.modules[1]["online"] = json!(false);
        let err = run_mission(&mut offline_sensor, &steps, &opts).await.unwrap_err();
        assert!(err.to_string().contains("Gravity Sensor") && err.to_string().contains("offline"), "{err:#}");
        assert!(offline_sensor.scans.is_empty());

        let mut offline_scanner = ScanMock::new();
        offline_scanner.modules[0]["online"] = json!(false);
        let err = run_mission(&mut offline_scanner, &steps, &opts).await.unwrap_err();
        assert!(err.to_string().contains("Directional Scanner") && err.to_string().contains("offline"), "{err:#}");
        assert!(offline_scanner.scans.is_empty());

        // 4. Unknown distance_m is omitted from JSON rather than serializing as null, and sorts last.
        let mut seen = BTreeMap::new();
        seen.insert(
            "a".to_owned(),
            ScannedShip {
                ball_id: "a".to_owned(),
                name: "UnknownDist".to_owned(),
                type_name: None,
                pilot_name: None,
                pilot_id: None,
                owner_name: None,
                owner_id: None,
                empty_hull: false,
                distance_m: None,
                direction: None,
                off_plane_deg: None,
            },
        );
        seen.insert(
            "b".to_owned(),
            ScannedShip {
                ball_id: "b".to_owned(),
                name: "Near".to_owned(),
                type_name: None,
                pilot_name: None,
                pilot_id: None,
                owner_name: None,
                owner_id: None,
                empty_hull: false,
                distance_m: Some(50_000.0),
                direction: None,
                off_plane_deg: None,
            },
        );
        let rep = build_report(None, None, 10, 10, 0, false, &seen);
        let ships = rep["ships"].as_array().unwrap();
        assert_eq!(ships[0]["ball_id"], "b");
        assert_eq!(ships[1]["ball_id"], "a");
        assert!(ships[1].get("distance_m").is_none());

        // 5. Cloaked refusal on cone 1 breaks gate cloak via set_throttle and retries cone 1 cleanly.
        let mut cloaked = ScanMock::new();
        cloaked.cloaked = true;
        let report = run_mission(&mut cloaked, &steps, &RunOptions::default()).await.unwrap();
        assert!(!cloaked.cloaked, "scan_around must break cloak when refused for cloaking interference");
        assert!(
            cloaked.throttle_calls.iter().any(|&f| f > 0.0),
            "expected non-zero throttle pulse to end cloak: {:?}",
            cloaked.throttle_calls
        );
        assert_eq!(report.steps[0].detail["scans_completed"], 10);
        assert_eq!(report.steps[0].detail["scans_failed"], 0);

        // 6. All cones failing without completing must fail loudly instead of returning an empty scan.
        let mut all_failed = ScanMock::new();
        all_failed.timeout_all = true;
        let err = run_mission(&mut all_failed, &steps, &opts).await.unwrap_err();
        assert!(err.to_string().contains("completed 0 of 10 cones"), "{err:#}");

        // 7. Ship-only (observe, ship) scan_around mission after a gate jump uncloaks under daemon authority.
        let mut jumped_game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        jumped_game.signals.note_cloaked();
        let ship_only_opts = RunOptions {
            signals: Some(Arc::clone(&jumped_game.signals)),
            allowed_scopes: vec!["observe".into(), "ship".into()],
            ..RunOptions::default()
        };
        let report = run_mission(&mut jumped_game, &steps, &ship_only_opts).await.unwrap();
        assert!(!jumped_game.signals.is_cloaked(), "daemon must uncloak before ship-only scan_around");
        assert_eq!(report.steps[0].detail["scans_completed"], 10);
    }

    #[tokio::test]
    async fn cast_quote_sends_target_id_for_system_and_distance_for_point() {
        let mut mock = gmind_client::MockClient::new();
        mock.set_default("get_ship_state", json!({"position": [1_000.0, 0.0, 0.0]}));
        mock.set_default(
            "get_cast_quote",
            json!({"arrival": 0.99, "landing_spread": 1200.0}),
        );
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);

        let sys_detail = execute_cast_quote(&mut mock, Some(30_000_002), None, None, Some(3), &mut ctx)
            .await
            .unwrap();
        assert_eq!(sys_detail["ok"], true);
        assert_eq!(sys_detail["args"], json!({"target_id": 30_000_002, "lanterns": 3}));

        let pt_detail = execute_cast_quote(
            &mut mock,
            None,
            Some([1_000.0, 3_000.0, 4_000.0]),
            None,
            Some(3),
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(pt_detail["ok"], true);
        assert_eq!(pt_detail["args"]["target_id"], 0);
        assert_eq!(pt_detail["args"]["x"], 1_000.0);
        assert_eq!(pt_detail["args"]["y"], 3_000.0);
        assert_eq!(pt_detail["args"]["z"], 4_000.0);
        assert_eq!(pt_detail["args"]["distance"], 5_000.0);
        assert_eq!(pt_detail["args"]["lanterns"], 3);
    }

    #[tokio::test(start_paused = true)]
    async fn scan_one_cone_and_scan_around_wait_and_retry_when_scanner_is_busy() {
        let mut mock = gmind_client::MockClient::new();
        crate::runner::tests::seed_safe_space(&mut mock);
        mock.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 5001, "type_name": "Gravity Sensor", "online": true},
                {"module_id": 5002, "type_name": "Directional Scanner", "online": true}
            ]}),
        );
        mock.set_default("get_flight_input", json!({"suppressed": false, "guided": {"flight": null}}));
        // First two directional_scan calls fail busy; third succeeds and target appears in list_ships.
        mock.push_error(
            "directional_scan",
            gmind_client::GameError::new(-32000, "game_error", "No fitted module can scan right now: module 5002 busy"),
        );
        mock.push_error(
            "directional_scan",
            gmind_client::GameError::new(-32000, "game_error", "No fitted module can scan right now: module 5002 busy"),
        );
        mock.set_default("directional_scan", json!({"ok": true}));
        // list_ships is empty during busy waits, then reveals pilot 77777 on the retried scan.
        mock.push_reply("list_ships", json!({"ships": []}));
        mock.push_reply("list_ships", json!({"ships": []}));
        mock.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "9001", "name": "Target", "pilot_id": 77777, "npc": false, "distance": 25000.0}]}),
        );

        let mut opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        opts.limits.player_clearance_m = 0.0;
        let mut ctx = ExecContext::new(0.0, &opts);
        let found = scan_until_target(&mut mock, &mut ctx, "pilot_preflight", |listed| {
            listed["ships"]
                .as_array()
                .into_iter()
                .flatten()
                .any(|s| s["pilot_id"].as_u64() == Some(77777))
        })
        .await
        .unwrap();
        assert!(found, "scan_until_target must wait and retry when scanner is busy");
        let scans = mock.history().iter().filter(|c| c.command == "directional_scan").count();
        assert_eq!(scans, 3, "expected 2 busy retries + 1 successful scan, got {scans}");

        // Also verify execute_scan_around retries a busy scanner instead of aborting.
        let mut mock2 = gmind_client::MockClient::new();
        crate::runner::tests::seed_safe_space(&mut mock2);
        mock2.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 5001, "type_name": "Gravity Sensor", "online": true},
                {"module_id": 5002, "type_name": "Directional Scanner", "online": true}
            ]}),
        );
        mock2.set_default("get_flight_input", json!({"suppressed": false, "guided": {"flight": null}}));
        mock2.push_error(
            "directional_scan",
            gmind_client::GameError::new(-32000, "game_error", "No fitted module can scan right now: module 5002 busy"),
        );
        mock2.set_default("directional_scan", json!({"ok": true}));
        mock2.set_default("list_ships", json!({"ships": []}));
        for _ in 0..11 {
            mock2.push_wait("scan_finished", true);
        }
        let mut ctx2 = ExecContext::new(0.0, &opts);
        let rep = execute_scan_around(&mut mock2, None, None, None, None, &mut ctx2)
            .await
            .unwrap();
        assert_eq!(rep["scans_completed"], 10);
        assert_eq!(rep["scans_failed"], 0);
    }

    #[tokio::test]
    async fn inspect_runs_read_only_observe_commands_and_refuses_mutations() {
        for ok_cmd in ["list_exterior_spots", "get_merge_preview", "list_fit_spots", "list_nest", "get_character_sheet", "preview_recipe", "check_placement"] {
            assert!(is_read_only_observe_command(ok_cmd), "{ok_cmd} must be allowed");
        }
        for bad_cmd in [
            "answer_prompt",
            "dismiss_keeper_message",
            "skip_tutorial",
            "build_move_call",
            "read_dapp_page",
            "get_wallet",
            "get_wallet_overview",
            "list_wallet_transactions",
            "get_chain_account",
            "list_keys",
            "list_contacts",
            "list_notifications",
            "detach_section",
            "jettison",
            "self_destruct",
            "sign_dapp_transaction",
            "unknown_rpc",
        ] {
            assert!(!is_read_only_observe_command(bad_cmd), "{bad_cmd} must be refused");
        }

        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("watch.ndjson");
        let opts = crate::runner::RunOptions {
            log: Some(crate::telemetry::LogSink::spawn(&log_path, "test").unwrap()),
            ..crate::runner::RunOptions::default()
        };
        let mut client = gmind_client::MockClient::new();
        client.set_default(
            "list_exterior_spots",
            json!({"spots": [{"section_id": 200, "x": 1, "y": 2, "facing": "y+"}]}),
        );
        let out = execute_inspect(&mut client, "list_exterior_spots", &json!({"item_id": 910}), &opts)
            .await
            .unwrap();
        assert_eq!(out["ok"], true);
        assert_eq!(out["result"]["spots"][0]["section_id"], 200);

        let err = execute_inspect(&mut client, "detach_section", &json!({}), &opts)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("only allows read-only observe commands"), "{err}");

        if let Some(sink) = opts.log.as_ref() {
            sink.flush();
        }
        drop(opts);
        let logged = std::fs::read_to_string(&log_path).unwrap();
        assert!(logged.contains("\"name\":\"inspect\"") && logged.contains("list_exterior_spots"), "{logged}");

        // Strict lint accepts inspect with read-only commands and rejects mutating commands.
        let good_steps = crate::step::parse_mission_str(
            r#"[{"do": "inspect", "command": "get_merge_preview", "arguments": {}}]"#,
        )
        .unwrap();
        let good = crate::lint::lint_steps(good_steps, crate::lint::LintOptions { strict: true });
        assert!(!good.has_errors(), "{:?}", good.diagnostics);
        let bad_steps = crate::step::parse_mission_str(
            r#"[{"do": "inspect", "command": "answer_prompt", "arguments": {}}]"#,
        )
        .unwrap();
        let bad = crate::lint::lint_steps(bad_steps, crate::lint::LintOptions { strict: true });
        assert!(bad.diagnostics.iter().any(|d| d.code == "inspect_not_read_only"));
    }

    #[tokio::test(start_paused = true)]
    async fn scan_around_with_point_fires_single_aimed_cone_at_requested_angle() {
        let mut mock = gmind_client::MockClient::new();
        crate::runner::tests::seed_safe_space(&mut mock);
        mock.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 105, "type_name": "Directional Scanner", "online": true},
                {"module_id": 106, "type_name": "Gravity Sensor", "online": true},
            ]}),
        );
        mock.set_default("get_flight_input", json!({"suppressed": false, "guided": {"flight": null}}));
        mock.set_default(
            "get_ship_state",
            json!({"in_space": true, "solar_system_id": 1, "position": [0.0, 2_000_000.0, 0.0], "speed": 0.0}),
        );
        mock.set_default("list_ships", json!({"ships": []}));
        mock.set_default("directional_scan", json!({"ok": true}));
        mock.push_wait("scan_finished", true);
        let opts = crate::runner::RunOptions {
            poll_interval: Duration::ZERO,
            ..crate::runner::RunOptions::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);
        let rep = execute_scan_around(
            &mut mock,
            None,
            Some([0.0, 0.0, 0.0]),
            None,
            Some(30.0),
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(rep["cones"], 1);
        assert_eq!(rep["scans_completed"], 1);
        let scans: Vec<_> = mock
            .history()
            .iter()
            .filter(|c| c.command == "directional_scan")
            .collect();
        assert_eq!(scans.len(), 1, "aimed scan must fire exactly 1 cone, not 10");
        assert_eq!(scans[0].arguments["angle"], json!(30.0));
        assert!((scans[0].arguments["y"].as_f64().unwrap() - (-1.0)).abs() < 1e-6);
    }
}
