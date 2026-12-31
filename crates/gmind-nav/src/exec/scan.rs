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
pub use gmind_spec::run_options::is_read_only_observe_command;
use crate::exec::pace::up_to;
use crate::mission::Requirements;
use crate::exec::{UNMET, what_is_lacking};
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
pub const CONE_ANGLE_DEG: f64 = ghost_world::MAX_DSCAN_HALF_ANGLE_DEG;
/// Longest wait for one directional scan to finish.
pub const SCAN_LONGEST: Duration = Duration::from_secs(10);
/// Maximum distance (m) at which signatures or Atlas landmarks/wrecks count as local scan hints.
/// Farther landmarks (such as AU-scale planets or gates) are outside directional-scan reach and
/// must not skew local cone priority.
pub const SCAN_HINT_REACH_M: f64 = 1_000_000.0;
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
pub fn off_plane_deg(dir: Vec3) -> Option<f64> {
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
pub fn all_around_directions() -> [Vec3; 10] {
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
pub fn is_polar_cone(cone_idx: usize) -> bool {
    cone_idx >= 8
}

/// Ranks all 10 scan cones (`0..10`) by usefulness before a full-sky scan:
/// 1. Cones covering a recent contact or callout (`contact_dirs`), ordered by hit count then best
///    alignment.
/// 2. Cones covering an unresolved signature or in-reach landmark/wreck (`hint_dirs`), ordered by
///    hit count then best alignment.
/// 3. Remaining ecliptic-plane cones (`0..8`).
/// 4. Remaining polar cones (`8` = +Y up, `9` = -Y down), always last unless hinted.
pub fn rank_scan_cones(contact_dirs: &[Vec3], hint_dirs: &[Vec3]) -> [usize; 10] {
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
pub async fn gather_scan_cone_ranking(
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
pub fn nearest_cone_index(dir: Vec3) -> usize {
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

pub fn build_report(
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
pub fn online_scanner_id(modules: &Value) -> Option<Value> {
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
pub enum ConeScanOutcome {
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
pub async fn scan_one_cone<F>(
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
pub async fn scan_until_target<F>(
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


/// Same as [`check_scan`], restricting notify `game_message` lookup to `within` (call-scoped) so a
/// stale notification from an earlier scan or cloak refusal cannot attach to a later unrelated error.
pub fn check_scan_within(client: &impl GhostClient, ended: &Value, within: Duration) -> Result<()> {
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
pub async fn start_scan(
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
