//! Live resolution of spatial targets, ship modules, abilities, what is in the hold, and anti-sun shade geometry.

use crate::step::{ModuleTarget, Target};
use anyhow::{Context, Result, bail};
use ghost_world::shadow::{ShadowCandidate, ShadowOptions, shadow_candidates_multi_sun};
use ghost_world::shapes::{Sphere, Vec3};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::time::Duration;

/// Where a `get_direction` reply puts an object for a ship at `here`, and how large it is.
pub(crate) fn place_told(way: &Value, here: Vec3) -> Option<Sphere> {
    let (line, centre_m) = parse_vec3(&way["direction"]).zip(way["centre_distance"].as_f64())?;
    let radius = centre_m - way["distance"].as_f64().unwrap_or(centre_m);
    Some(Sphere { center: add(here, scale(line, centre_m)), radius })
}

/// Default search radius (300 km) for resolving spatial targets by type or category.
pub const DEFAULT_TARGET_SEARCH_M: f64 = 300_000.0;

/// Default clearance behind an occluder's surface when computing an anti-sun shade point.
pub const DEFAULT_SHADE_CLEARANCE_M: f64 = 300.0;

/// A spatial object resolved from live `list_nearby` or `list_overview` telemetry.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedTarget {
    pub ball_id: String,
    pub name: String,
    pub type_name: String,
    pub category_name: String,
    pub distance_m: f64,
}

/// A fitted ship module resolved from live `list_modules` telemetry.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedModule {
    pub module_id: Value,
    pub type_name: String,
    pub group_name: String,
    pub online: bool,
}

/// A ship ability resolved by name (for example `"Leap"`).
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedAbility {
    pub name: String,
    pub module_id: Option<Value>,
    pub available: bool,
}

/// Computed anti-sun shadow point behind a target object (exact mesh-hull umbra via
/// `ghost_world::shadow` when `get_collision_shapes` is available, else analytic sphere fallback).
#[derive(Debug, Clone, PartialEq)]
pub struct ShadeGeometry {
    pub target_ball_id: String,
    pub target_centre: [f64; 3],
    pub target_radius_m: f64,
    pub shade_point: [f64; 3],
    pub distance_from_ship_m: f64,
    /// True when `shade_point` came from exact collision-hull umbra geometry (`get_collision_shapes`
    /// + `ghost_world::shadow::shadow_candidates_multi_sun`); false for analytic sphere fallback.
    pub exact_hull: bool,
}

/// A live Assembly / ship resolved from `list_ships` (or `list_nearby` fallback) by stable ship
/// name or persistent `ship_item_id`, yielding the current session's live `ball_id` safely across
/// server restarts (which rotate space `ball_id`s).
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedAssembly {
    pub ball_id: String,
    pub name: String,
    pub type_name: String,
    pub ship_item_id: Option<u64>,
    pub distance_m: f64,
    pub piloted: bool,
}

/// Converts a canonical `ball_id` string into a JSON integer when parseable as `u64` (matching
/// strict Ghost Protocol `int` parameters like `dock`, `board_ship`, `get_assembly_panel`),
/// falling back to a JSON string for symbolic test IDs.
pub fn ball_id_json_value(ball_id: &str) -> Value {
    if let Ok(n) = ball_id.trim().parse::<u64>() {
        json!(n)
    } else {
        json!(ball_id)
    }
}

/// Resolves an Assembly / ship by stable ship `name` and/or persistent `ship_item_id` using live
/// `list_ships` (with `list_nearby` fallback for non-ship Creations/structures), handling both
/// string and integer `ball_id` / `ship_item_id` values and preferring the nearest match.
pub async fn resolve_assembly(
    client: &mut impl GhostClient,
    name: Option<&str>,
    ship_item_id: Option<u64>,
    max_distance_m: Option<f64>,
) -> Result<ResolvedAssembly> {
    let want_name = name.map(str::trim).filter(|s| !s.is_empty());
    if want_name.is_none() && ship_item_id.is_none() {
        bail!("resolve_assembly requires an assembly name or ship_item_id");
    }

    let self_ball = client
        .call("get_ship_state", json!({}))
        .await
        .ok()
        .and_then(|s| object_ball_id(&s));

    let extract_item_id = |entry: &Value| -> Option<u64> {
        entry["ship_item_id"]
            .as_u64()
            .or_else(|| entry["ship_item_id"].as_str().and_then(|s| s.parse().ok()))
            .or_else(|| entry["item_id"].as_u64())
            .or_else(|| entry["item_id"].as_str().and_then(|s| s.parse().ok()))
    };
    let matches_entry = |entry: &Value| -> Option<ResolvedAssembly> {
        if is_star_object(entry) {
            return None;
        }
        let ball_id = object_ball_id(entry)?;
        if ball_id.is_empty() || Some(ball_id.as_str()) == self_ball.as_deref() {
            return None;
        }
        let distance_m = entry["distance"].as_f64().unwrap_or(0.0);
        if let Some(limit) = max_distance_m
            && distance_m > limit
        {
            return None;
        }
        let entry_name = entry["ship_name"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| entry["name"].as_str().filter(|s| !s.trim().is_empty()))
            .unwrap_or("");
        let entry_item_id = extract_item_id(entry);
        if let Some(want_id) = ship_item_id
            && entry_item_id != Some(want_id)
        {
            return None;
        }
        if let Some(wn) = want_name
            && !entry_name.trim().eq_ignore_ascii_case(wn)
        {
            return None;
        }
        let piloted = entry
            .get("pilot_id")
            .is_some_and(|v| !v.is_null() && v.as_u64() != Some(0));
        Some(ResolvedAssembly {
            ball_id,
            name: entry_name.to_owned(),
            type_name: entry["type_name"].as_str().unwrap_or("").to_owned(),
            ship_item_id: entry_item_id,
            distance_m,
            piloted,
        })
    };

    let list_args = match max_distance_m {
        Some(d) => json!({"distance": d}),
        None => json!({}),
    };
    let mut candidates: Vec<ResolvedAssembly> = Vec::new();
    if let Ok(ships) = client.call("list_ships", list_args).await {
        for entry in ships["ships"].as_array().into_iter().flatten() {
            if let Some(hit) = matches_entry(entry) {
                candidates.push(hit);
            }
        }
    }

    if candidates.is_empty() {
        let nearby_dist = max_distance_m.unwrap_or(DEFAULT_TARGET_SEARCH_M);
        if let Ok(nearby) = client
            .call(
                "list_nearby",
                json!({"distance": nearby_dist, "skip_category_ids": [2]}),
            )
            .await
        {
            for entry in nearby["objects"].as_array().into_iter().flatten() {
                if let Some(hit) = matches_entry(entry) {
                    candidates.push(hit);
                }
            }
        }
    }

    candidates.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    candidates.into_iter().next().with_context(|| {
        let label = match (want_name, ship_item_id) {
            (Some(n), Some(id)) => format!("assembly \"{n}\" (ship_item_id {id})"),
            (Some(n), None) => format!("assembly \"{n}\""),
            (None, Some(id)) => format!("ship_item_id {id}"),
            (None, None) => "assembly".into(),
        };
        format!("no {label} in view. The game lists a ship only from near, so first travel to a point beside it")
    })
}

/// Resolves a named static landmark from loaded `atlas` / `landmarks.json` as a fallback when
/// live `list_nearby` / `list_overview` cannot see the target yet.
pub(crate) fn resolve_landmark_fallback(
    atlas: Option<&ghost_world::Atlas>,
    solar_system_id: u64,
    target: &Target,
) -> Option<ghost_world::AtlasLandmark> {
    let atlas = atlas?;
    match target {
        Target::ByType(spec) => atlas
            .find_landmark(solar_system_id, &spec.type_name, None)
            .filter(|lm| {
                !matches!(
                    lm.kind.trim().to_ascii_lowercase().as_str(),
                    "sun" | "star" | "stellar_object"
                )
            })
            .cloned(),
        _ => None,
    }
}

/// Computes an anti-sun shade coordinate behind a static landmark using `atlas` star positions.
pub(crate) fn landmark_anti_sun_point(
    atlas: Option<&ghost_world::Atlas>,
    solar_system_id: u64,
    landmark: &ghost_world::AtlasLandmark,
    clearance_m: f64,
) -> Option<Vec3> {
    let stars = &atlas?.system(solar_system_id)?.stars;
    let nearest_sun = stars
        .iter()
        .copied()
        .min_by(|a, b| norm(sub(*a, landmark.position)).total_cmp(&norm(sub(*b, landmark.position))))?;
    let radius_m = landmark.radius_m.unwrap_or(500.0).max(0.0);
    anti_sun_point(landmark.position, radius_m, nearest_sun, clearance_m)
}

/// How long to wait for a newly arrived grid to populate an Assembly/ship target in `list_ships`
/// (live cast/jump arrivals can leave `list_ships` empty or unresolved for several seconds).
const ASSEMBLY_GRID_SETTLE_WAIT: Duration = Duration::from_secs(8);
const ASSEMBLY_GRID_SETTLE_TIMEOUTS: usize = 8;
const ASSEMBLY_GRID_SETTLE_MAX_CHECKS: usize = 64;

/// Resolves `target` against live space objects, waiting briefly for the grid to populate when
/// targeting a named Assembly or `ship_item_id` that is not yet listed (for example right after
/// a cast or gate jump). Combat and stop signals abort the wait immediately via `ctx.watch`.
pub async fn resolve_target_settling(
    client: &mut impl GhostClient,
    target: &Target,
    ctx: &mut crate::exec::ExecContext<'_>,
) -> Result<ResolvedTarget> {
    let first = resolve_target(client, target).await;
    if first.is_ok()
        || !matches!(target, Target::ByAssembly(_) | Target::ByShipItemId(_))
        || ctx.options.poll_interval.is_zero()
    {
        return first;
    }
    let deadline = tokio::time::Instant::now() + ASSEMBLY_GRID_SETTLE_WAIT;
    let slice = crate::exec::pace::up_to(Duration::from_secs(1), ctx.options.poll_interval);
    let mut last_err = first.unwrap_err();
    let mut timeouts = 0usize;
    for _ in 0..ASSEMBLY_GRID_SETTLE_MAX_CHECKS {
        let now = tokio::time::Instant::now();
        if now >= deadline || timeouts >= ASSEMBLY_GRID_SETTLE_TIMEOUTS {
            return Err(last_err);
        }
        let wait = slice.min(deadline - now);
        let event = ctx
            .watch(client, &["object_added"], wait, "waiting for assembly on grid")
            .await?;
        if event.is_none() {
            timeouts += 1;
        }
        match resolve_target(client, target).await {
            Ok(found) => return Ok(found),
            Err(err) => last_err = err,
        }
    }
    Err(last_err)
}

/// Resolves `target` against live space objects, preferring the nearest match.
pub async fn resolve_target(client: &mut impl GhostClient, target: &Target) -> Result<ResolvedTarget> {
    match target {
        Target::ByBallId(ball_id) => resolve_by_ball_id(client, ball_id).await,
        Target::ByAssembly(spec) => {
            let asm = resolve_assembly(
                client,
                Some(&spec.assembly),
                spec.ship_item_id,
                spec.max_distance,
            )
            .await?;
            Ok(ResolvedTarget {
                ball_id: asm.ball_id,
                name: asm.name,
                type_name: asm.type_name,
                category_name: "Ship".into(),
                distance_m: asm.distance_m,
            })
        }
        Target::ByShipItemId(spec) => {
            let asm =
                resolve_assembly(client, None, Some(spec.ship_item_id), spec.max_distance).await?;
            Ok(ResolvedTarget {
                ball_id: asm.ball_id,
                name: asm.name,
                type_name: asm.type_name,
                category_name: "Ship".into(),
                distance_m: asm.distance_m,
            })
        }
        Target::ByType(spec) => {
            let max_dist = spec.max_distance.unwrap_or(DEFAULT_TARGET_SEARCH_M);
            resolve_by_type_or_unique_name(client, max_dist, &spec.type_name).await
        }
        Target::ByCategory(spec) => {
            let max_dist = spec.max_distance.unwrap_or(DEFAULT_TARGET_SEARCH_M);
            resolve_by_predicate(
                client,
                max_dist,
                None,
                |obj| {
                    obj["category_name"]
                        .as_str()
                        .is_some_and(|c| c.eq_ignore_ascii_case(&spec.category))
                },
                &format!("category \"{}\"", spec.category),
            )
            .await
        }
    }
}

/// Resolves a fitted module by type name (such as `"Emergency Printer"` or `"Leap Booster"`) or
/// numeric `module_id` from `list_modules`, an online one where several are fitted.
pub async fn resolve_module(
    client: &mut impl GhostClient,
    target: &ModuleTarget,
) -> Result<ResolvedModule> {
    Ok(resolve_modules(client, target).await?.remove(0))
}

/// Resolves a fitted module for `set_module_online`: prefers a matching module whose current
/// `online` state differs from `want_online` (in `list_modules` order), falling back to the first
/// matching module when every copy is already in `want_online`.
pub async fn resolve_module_for_online(
    client: &mut impl GhostClient,
    target: &ModuleTarget,
    want_online: bool,
) -> Result<ResolvedModule> {
    let mut matches = resolve_modules(client, target).await?;
    if let Some(idx) = matches.iter().position(|m| m.online != want_online) {
        Ok(matches.swap_remove(idx))
    } else {
        Ok(matches.remove(0))
    }
}

/// Resolves every fitted module that `target` matches, the online ones first, each in the order of `list_modules`.
pub async fn resolve_modules(
    client: &mut impl GhostClient,
    target: &ModuleTarget,
) -> Result<Vec<ResolvedModule>> {
    let response = client.call("list_modules", json!({})).await?;
    let modules = response["modules"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let mut matches: Vec<ResolvedModule> = modules
        .iter()
        .filter_map(|m| {
            let module_id = m.get("module_id").filter(|v| !v.is_null())?.clone();
            let type_name = m["type_name"].as_str().unwrap_or("").to_owned();
            let group_name = m["group_name"].as_str().unwrap_or("").to_owned();
            let name = m["name"].as_str().unwrap_or("");
            let online = m["online"].as_bool().unwrap_or(false);

            let matched = match target {
                ModuleTarget::ById(id) => {
                    module_id.as_u64() == Some(*id)
                        || module_id.as_str().and_then(|s| s.parse::<u64>().ok()) == Some(*id)
                }
                ModuleTarget::ByName(want) => {
                    type_name.eq_ignore_ascii_case(want)
                        || group_name.eq_ignore_ascii_case(want)
                        || name.eq_ignore_ascii_case(want)
                }
                ModuleTarget::ByType(spec) => {
                    type_name.eq_ignore_ascii_case(&spec.type_name)
                        || group_name.eq_ignore_ascii_case(&spec.type_name)
                }
            };

            if matched {
                Some(ResolvedModule {
                    module_id,
                    type_name,
                    group_name,
                    online,
                })
            } else {
                None
            }
        })
        .collect();

    if matches.is_empty() {
        bail!("no fitted module matching {}", target.describe());
    }
    matches.sort_by_key(|m| !m.online);
    Ok(matches)
}

/// Resolves a ship ability by name (such as `"Leap"`), checking `list_abilities` and falling back
/// to fitted modules whose type or group name contains the ability name.
pub async fn resolve_ability(
    client: &mut impl GhostClient,
    name: &str,
) -> Result<ResolvedAbility> {
    if let Ok(abilities) = client.call("list_abilities", json!({})).await {
        let items = abilities["modules"]
            .as_array()
            .or_else(|| abilities["abilities"].as_array());
        for item in items.into_iter().flatten() {
            let label = item["name"]
                .as_str()
                .or_else(|| item["type_name"].as_str())
                .unwrap_or("");
            if label.eq_ignore_ascii_case(name) {
                return Ok(ResolvedAbility {
                    name: label.to_owned(),
                    module_id: item.get("module_id").filter(|v| !v.is_null()).cloned(),
                    available: item["online"]
                        .as_bool()
                        .or_else(|| item["available"].as_bool())
                        .unwrap_or(true),
                });
            }
        }
    }

    let modules = client.call("list_modules", json!({})).await?;
    let needle = name.to_ascii_lowercase();
    for m in modules["modules"].as_array().into_iter().flatten() {
        let ty = m["type_name"].as_str().unwrap_or("");
        let grp = m["group_name"].as_str().unwrap_or("");
        if ty.to_ascii_lowercase().contains(&needle) || grp.to_ascii_lowercase().contains(&needle) {
            return Ok(ResolvedAbility {
                name: ty.to_owned(),
                module_id: m.get("module_id").filter(|v| !v.is_null()).cloned(),
                available: m["online"].as_bool().unwrap_or(false),
            });
        }
    }

    bail!("no ship ability or fitted module matching \"{name}\"")
}

/// A resolved Stargate from live `list_landmarks`, `list_overview`, and/or `list_cast_targets`.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedGate {
    pub ball_id: Option<String>,
    pub target_id: Option<u64>,
    pub name: String,
    pub distance_m: f64,
    pub position: Option<[f64; 3]>,
}

/// Returns `true` when `dest_system` names the solar system the ship is currently in.
///
/// Checked via atlas (when available) and live `get_map_info({"system": ""})` so `gate_to`
/// never matches the current system's Star in `list_overview` or `list_cast_targets`.
pub(crate) async fn is_current_solar_system(
    client: &mut impl GhostClient,
    dest_system: &str,
    current_system_id: Option<u64>,
    atlas: Option<&ghost_world::atlas::Atlas>,
) -> bool {
    let want = normalize_gate_name(dest_system);
    if want.is_empty() {
        return false;
    }
    if let (Some(at), Some(cur_id)) = (atlas, current_system_id)
        && cur_id != 0
        && at.system_id_by_name(&want) == Some(cur_id)
    {
        return true;
    }
    if let Ok(info) = client.call("get_map_info", json!({"system": ""})).await {
        let cur_name = info["title"]
            .as_str()
            .or_else(|| info["name"].as_str())
            .or_else(|| info["system"]["name"].as_str())
            .or_else(|| info["solar_system_name"].as_str())
            .unwrap_or("");
        if !cur_name.is_empty() && normalize_gate_name(cur_name) == want {
            return true;
        }
    }
    if let Ok(lm) = client.call("list_landmarks", json!({"kind": "sun"})).await {
        let cur_name = lm["solar_system_name"]
            .as_str()
            .or_else(|| lm["system_name"].as_str())
            .unwrap_or("");
        if !cur_name.is_empty() && normalize_gate_name(cur_name) == want {
            return true;
        }
    }
    false
}

/// Returns `true` when an object payload represents a star/sun celestial that must never be
/// selected as a movement destination.
pub(crate) fn is_star_object(obj: &Value) -> bool {
    for field in ["kind", "type_name", "group_name", "category_name"] {
        if let Some(raw) = obj[field].as_str() {
            let low = raw.trim().to_ascii_lowercase();
            if matches!(low.as_str(), "star" | "sun" | "stellar_object")
                || low.starts_with("star ")
                || low.starts_with("sun ")
                || low.ends_with(" star")
                || low.ends_with(" sun")
            {
                return true;
            }
        }
    }
    false
}

/// Returns `true` when an overview or cast-target object is explicitly a celestial body
/// (star/planet/moon) or system route entry rather than a Stargate.
fn is_non_gate_celestial(obj: &Value) -> bool {
    if is_star_object(obj) {
        return true;
    }
    for field in ["kind", "type_name", "group_name"] {
        if let Some(raw) = obj[field].as_str() {
            let low = raw.trim().to_ascii_lowercase();
            if matches!(low.as_str(), "system" | "celestial" | "planet" | "moon") {
                return true;
            }
        }
    }
    false
}

/// Returns `true` when an object carries positive Stargate identification (group/kind/type or
/// `"Stargate (...)"` name prefix) rather than merely escaping a negative exclusion list.
fn is_positive_stargate(obj: &Value) -> bool {
    if is_non_gate_celestial(obj) {
        return false;
    }
    for field in ["kind", "group_name", "type_name"] {
        if let Some(raw) = obj[field].as_str() {
            let low = raw.trim().to_ascii_lowercase();
            if low == "gate" || low.contains("stargate") || low.contains("jump gate") {
                return true;
            }
        }
    }
    obj["name"]
        .as_str()
        .is_some_and(|n| n.trim().to_ascii_lowercase().starts_with("stargate ("))
}

/// Resolves a Stargate leading to `dest_system` (case-insensitive, matching either `"SYS"` or
/// `"Stargate (SYS)"`). Prefers `list_landmarks({"kind": "stargate"})` (positive game-group
/// identification with 3D position), falling back to positively identified Stargates in
/// `list_overview` and `list_cast_targets`. Never returns a star or non-gate celestial.
pub async fn resolve_stargate(
    client: &mut impl GhostClient,
    dest_system: &str,
) -> Result<ResolvedGate> {
    if is_current_solar_system(client, dest_system, None, None).await {
        bail!("gate_to \"{dest_system}\" is the current solar system");
    }
    let want = normalize_gate_name(dest_system);
    let mut ball_id: Option<String> = None;
    let mut target_id: Option<u64> = None;
    let mut name = String::new();
    let mut distance_m = f64::INFINITY;
    let mut position: Option<[f64; 3]> = None;
    let mut confirmed_gate = false;

    // 1. Primary: positive Stargate lookup via list_landmarks({"kind": "stargate"}).
    //    Live list_landmarks supplies positive gate identity, ball_id, distance, and 3D position,
    //    but omits the cast target_id (item_id). Never substitute ball_id for target_id; keep
    //    going to list_overview / list_cast_targets to fetch the real item_id / target_id.
    if let Ok(lm) = client
        .call("list_landmarks", json!({"kind": "stargate"}))
        .await
    {
        let stargates: Vec<&Value> = lm["landmarks"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|entry| {
                !is_non_gate_celestial(entry)
                    && entry["kind"].as_str().is_some_and(|k| {
                        let low = k.trim().to_ascii_lowercase();
                        low == "stargate" || low == "gate"
                    })
            })
            .collect();
        if let Some(hit) = stargates.into_iter().find(|entry| {
            entry["name"]
                .as_str()
                .is_some_and(|n| normalize_gate_name(n) == want)
        }) {
            confirmed_gate = true;
            ball_id = object_ball_id(hit);
            target_id = hit["item_id"]
                .as_u64()
                .or_else(|| hit["item_id"].as_str().and_then(|s| s.parse().ok()));
            name = hit["name"].as_str().unwrap_or(dest_system).to_owned();
            distance_m = hit["distance"].as_f64().unwrap_or(f64::INFINITY);
            position = parse_vec3(&hit["position"]);
        }
    }

    // 2. Fetch target_id (item_id) and/or fallback gate metadata from positively identified
    //    Stargates in list_overview.
    for query in ["Stargate", dest_system] {
        if ball_id.is_some() && target_id.is_some() {
            break;
        }
        if let Ok(overview) = client
            .call("list_overview", json!({"query": query, "limit": 100}))
            .await
        {
            let objects: Vec<&Value> = overview["objects"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|obj| {
                    is_positive_stargate(obj)
                        && obj["name"]
                            .as_str()
                            .is_some_and(|n| normalize_gate_name(n) == want)
                })
                .collect();
            let hit = ball_id
                .as_deref()
                .and_then(|bid| {
                    objects
                        .iter()
                        .copied()
                        .find(|obj| object_ball_id(obj).as_deref() == Some(bid))
                })
                .or_else(|| objects.first().copied());
            if let Some(obj) = hit {
                confirmed_gate = true;
                if ball_id.is_none() {
                    ball_id = object_ball_id(obj);
                }
                if target_id.is_none() {
                    target_id = obj["item_id"]
                        .as_u64()
                        .or_else(|| obj["item_id"].as_str().and_then(|s| s.parse().ok()));
                }
                if name.is_empty() {
                    name = obj["name"].as_str().unwrap_or("").to_owned();
                }
                if !distance_m.is_finite() {
                    distance_m = obj["distance"].as_f64().unwrap_or(f64::INFINITY);
                }
                if position.is_none() {
                    position = parse_vec3(&obj["position"]);
                }
                break;
            }
        }
    }

    // 3. Fetch target_id from list_cast_targets, accepting only entries positively identified as
    //    Stargates (explicit Stargate metadata/prefix, or matching a gate already confirmed by
    //    list_landmarks or list_overview).
    if target_id.is_none() {
        let mut offset = 0usize;
        for _page in 0..10 {
            let Ok(targets) = client
                .call("list_cast_targets", json!({"offset": offset}))
                .await
            else {
                break;
            };
            let Some(arr) = targets["targets"].as_array() else {
                break;
            };
            for t in arr {
                if is_non_gate_celestial(t) {
                    continue;
                }
                if !confirmed_gate && !is_positive_stargate(t) {
                    continue;
                }
                let t_name = t["name"].as_str().unwrap_or("");
                if normalize_gate_name(t_name) == want {
                    target_id = t["target_id"]
                        .as_u64()
                        .or_else(|| t["target_id"].as_str().and_then(|s| s.parse().ok()));
                    if name.is_empty() {
                        name = t_name.to_owned();
                    }
                    break;
                }
            }
            if target_id.is_some()
                || !targets["truncated"].as_bool().unwrap_or(false)
                || arr.is_empty()
            {
                break;
            }
            offset += arr.len();
        }
    }

    if ball_id.is_none() && target_id.is_none() {
        bail!("no Stargate found for destination \"{dest_system}\"");
    }

    Ok(ResolvedGate {
        ball_id,
        target_id,
        name,
        distance_m,
        position,
    })
}

pub(crate) fn normalize_gate_name(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix("stargate (")
        && let Some(inner) = rest.strip_suffix(')')
    {
        return inner.trim().to_owned();
    }
    lower
}

/// Resolves all fitted mining beam modules (online modules first) without hardcoded module IDs.
pub async fn resolve_mining_modules(client: &mut impl GhostClient) -> Result<Vec<ResolvedModule>> {
    let response = client.call("list_modules", json!({})).await?;
    let mut matches: Vec<ResolvedModule> = response["modules"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| {
            let module_id = m.get("module_id").filter(|v| !v.is_null())?.clone();
            let type_name = m["type_name"].as_str().unwrap_or("").to_owned();
            let group_name = m["group_name"].as_str().unwrap_or("").to_owned();
            let online = m["online"].as_bool().unwrap_or(false);
            let ty_low = type_name.to_ascii_lowercase();
            let grp_low = group_name.to_ascii_lowercase();
            let is_miner = ty_low.contains("mining")
                || ty_low.contains("cutting laser")
                || grp_low.contains("mining")
                || grp_low.contains("cutter");
            if is_miner {
                Some(ResolvedModule {
                    module_id,
                    type_name,
                    group_name,
                    online,
                })
            } else {
                None
            }
        })
        .collect();
    if matches.is_empty() {
        bail!("no fitted mining laser or cutter module found in list_modules");
    }
    matches.sort_by_key(|m| !m.online);
    Ok(matches)
}

/// Resolves a fitted mining beam module (preferring online modules) without hardcoded module IDs.
pub async fn resolve_mining_module(client: &mut impl GhostClient) -> Result<ResolvedModule> {
    let mut matches = resolve_mining_modules(client).await?;
    Ok(matches.remove(0))
}

pub(crate) async fn count_cargo_qty(client: &mut impl GhostClient, type_name: &str) -> Result<f64> {
    Ok(cargo_qty(&client.call("list_cargo", json!({})).await?, type_name))
}

/// How much of an item a reply to `list_cargo` holds.
pub(crate) fn cargo_qty(cargo: &Value, type_name: &str) -> f64 {
    cargo["items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|i| {
            i["type_name"]
                .as_str()
                .is_some_and(|n| n.eq_ignore_ascii_case(type_name))
        })
        .map(|i| i["quantity"].as_f64().unwrap_or(0.0))
        .fold(0.0, |sum, quantity| sum + quantity) // `sum` makes -0 of nothing
}

pub(crate) async fn find_cargo_item(
    client: &mut impl GhostClient,
    type_name: &str,
) -> Result<Option<Value>> {
    let cargo = client.call("list_cargo", json!({})).await?;
    Ok(cargo["items"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|i| {
            i["type_name"]
                .as_str()
                .is_some_and(|n| n.eq_ignore_ascii_case(type_name))
        })
        .and_then(|i| i.get("item_id").cloned()))
}

/// Computes the anti-sun shade point behind `target_ball_id` from live ship position, direction,
/// and nearest star landmark.
pub async fn compute_anti_sun_shade_point(
    client: &mut impl GhostClient,
    target_ball_id: &str,
    clearance_m: f64,
) -> Result<ShadeGeometry> {
    let ship = client.call("get_ship_state", json!({})).await?;
    let here = parse_vec3(&ship["position"]).context("get_ship_state missing ship position")?;

    let landmarks = client.call("list_landmarks", json!({})).await?;
    let suns: Vec<[f64; 3]> = landmarks["landmarks"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|l| {
            l["kind"]
                .as_str()
                .is_some_and(|k| k.eq_ignore_ascii_case("sun") || k.eq_ignore_ascii_case("star"))
        })
        .filter_map(|l| parse_vec3(&l["position"]))
        .collect();
    let nearest_sun = suns
        .iter()
        .copied()
        .min_by(|a, b| norm(sub(*a, here)).total_cmp(&norm(sub(*b, here))))
        .context("no Sun landmark returned by list_landmarks")?;

    let direction = client
        .call("get_direction", json!({"ball_id": target_ball_id}))
        .await?;
    let dir = parse_vec3(&direction["direction"]).context("get_direction missing direction")?;
    let centre_distance = direction["centre_distance"]
        .as_f64()
        .context("get_direction missing centre_distance")?;
    let surface_distance = direction["distance"].as_f64().unwrap_or(centre_distance);
    let target_radius_m = (centre_distance - surface_distance).max(0.0);
    let target_centre = add(here, scale(dir, centre_distance));

    // Prefer the real outline where the game has one.
    let shades = shades_behind(client, target_ball_id, target_radius_m, here, &suns, clearance_m).await;
    if let Some(shade) = shades.unwrap_or_default().first() {
        let shade_point = add(target_centre, shade.point);
        return Ok(ShadeGeometry {
            target_ball_id: target_ball_id.to_owned(),
            target_centre,
            target_radius_m,
            shade_point,
            distance_from_ship_m: norm(sub(shade_point, here)),
            exact_hull: true,
        });
    }

    let shade_point = anti_sun_point(target_centre, target_radius_m, nearest_sun, clearance_m)
        .context("target sits directly on the star position")?;
    let distance_from_ship_m = norm(sub(shade_point, here));

    Ok(ShadeGeometry {
        target_ball_id: target_ball_id.to_owned(),
        target_centre,
        target_radius_m,
        shade_point,
        distance_from_ship_m,
        exact_hull: false,
    })
}

/// How far a flight into shade may end from the point it goes to. A ship comes to rest within 3 m of it.
pub(crate) const SHADE_GAP_M: f64 = 1.0;
/// How far the shade reaches at least around a point in its deep umbra: past where the flight ends and what a
/// place read in flight is off.
const SHADE_MARGIN_M: f64 = 10.0;

/// The shades of a body by its real outline, each `point` from its centre and `clearance_m` behind it, the one
/// nearest to the body first. `None` when the game has no outline of it. The ship is at `here`, slow or at rest.
pub(crate) async fn shades_behind(
    client: &mut impl GhostClient,
    ball_id: &str,
    radius_m: f64,
    here: Vec3,
    suns: &[Vec3],
    clearance_m: f64,
) -> Option<Vec<ShadowCandidate>> {
    let args = json!({"ball_id": ball_id, "reach": 5_000.0});
    let raw = client.call("get_collision_shapes", args).await.ok()?;
    let hulls = ghost_world::shapes::parse_collision_shapes_world(&raw, here).ok()?;
    if hulls.is_empty() {
        return None;
    }
    // The outline came as seen from the ship, so the centre has to be read as soon after it as can be.
    let way = client.call("get_direction", json!({"ball_id": ball_id})).await.ok()?;
    let centre = place_told(&way, here)?.center;
    let sun = suns.iter().copied().min_by(|a, b| norm(sub(*a, centre)).total_cmp(&norm(sub(*b, centre))))?;
    // Seen from the sunny side, the nearest shade is the one right behind the body.
    let before = add(centre, scale(normalize(sub(sun, centre))?, radius_m + 10_000.0));
    let options = ShadowOptions {
        ship_radius_m: SHADE_MARGIN_M,
        measured_sunlit: true,
        ..ShadowOptions::new(clearance_m)
    };
    let shades = shadow_candidates_multi_sun(suns, before, &hulls, &options).into_iter();
    Some(shades.map(|shade| ShadowCandidate { point: sub(shade.point, centre), ..shade }).collect())
}

/// Pure geometry helper: returns the point `target_radius_m + clearance_m` behind `target_centre`
/// directly away from `sun`.
pub fn anti_sun_point(
    target_centre: [f64; 3],
    target_radius_m: f64,
    sun: [f64; 3],
    clearance_m: f64,
) -> Option<[f64; 3]> {
    let away = normalize(sub(target_centre, sun))?;
    Some(add(
        target_centre,
        scale(away, target_radius_m.max(0.0) + clearance_m.max(0.0)),
    ))
}

async fn resolve_by_ball_id(
    client: &mut impl GhostClient,
    ball_id: &str,
) -> Result<ResolvedTarget> {
    if let Ok(lm) = client.call("list_landmarks", json!({"kind": "sun"})).await {
        for entry in lm["landmarks"].as_array().into_iter().flatten() {
            if !is_star_object(entry) {
                continue;
            }
            let bid_match = object_ball_id(entry).as_deref() == Some(ball_id);
            let iid_match = entry["item_id"]
                .as_u64()
                .map(|n| n.to_string())
                .or_else(|| entry["item_id"].as_str().map(str::to_owned))
                .as_deref()
                == Some(ball_id);
            if bid_match || iid_match {
                bail!("refused star target: ball_id \"{ball_id}\" is a star");
            }
        }
    }
    let nearby = client
        .call(
            "list_nearby",
            json!({"distance": DEFAULT_TARGET_SEARCH_M, "skip_category_ids": [2]}),
        )
        .await
        .unwrap_or_default();
    if let Some(obj) = nearby["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|o| object_ball_id(o).as_deref() == Some(ball_id))
    {
        if is_star_object(obj) {
            bail!("refused star target: ball_id \"{ball_id}\" is a star");
        }
        return Ok(target_from_value(obj));
    }

    let dir = client
        .call("get_direction", json!({"ball_id": ball_id}))
        .await
        .with_context(|| format!("could not locate ball_id \"{ball_id}\""))?;
    Ok(ResolvedTarget {
        ball_id: ball_id.to_owned(),
        name: String::new(),
        type_name: String::new(),
        category_name: String::new(),
        distance_m: dir["distance"].as_f64().unwrap_or(0.0),
    })
}

async fn resolve_by_type_or_unique_name(
    client: &mut impl GhostClient,
    max_distance_m: f64,
    want: &str,
) -> Result<ResolvedTarget> {
    let self_ball = client
        .call("get_ship_state", json!({}))
        .await
        .ok()
        .and_then(|s| object_ball_id(&s));

    let nearby = client
        .call(
            "list_nearby",
            json!({"distance": max_distance_m, "skip_category_ids": [2]}),
        )
        .await?;

    let split_matches = |objects: &[Value]| -> (Vec<ResolvedTarget>, Vec<ResolvedTarget>) {
        let mut by_type = Vec::new();
        let mut by_name = Vec::new();
        for o in objects {
            if object_ball_id(o) == self_ball || is_star_object(o) {
                continue;
            }
            if o["distance"].as_f64().unwrap_or(0.0) > max_distance_m {
                continue;
            }
            let type_hit = o["type_name"]
                .as_str()
                .is_some_and(|n| n.eq_ignore_ascii_case(want));
            let name_hit = o["name"]
                .as_str()
                .is_some_and(|n| n.eq_ignore_ascii_case(want));
            if !type_hit && !name_hit {
                continue;
            }
            let resolved = target_from_value(o);
            if resolved.ball_id.is_empty() {
                continue;
            }
            if type_hit {
                by_type.push(resolved);
            } else {
                by_name.push(resolved);
            }
        }
        (by_type, by_name)
    };

    let (mut by_type, mut by_name) =
        split_matches(nearby["objects"].as_array().map(Vec::as_slice).unwrap_or(&[]));

    if by_type.is_empty()
        && by_name.is_empty()
        && let Ok(overview) = client
            .call("list_overview", json!({"query": want, "limit": 100}))
            .await
    {
        (by_type, by_name) =
            split_matches(overview["objects"].as_array().map(Vec::as_slice).unwrap_or(&[]));
    }

    if !by_type.is_empty() {
        by_type.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
        return Ok(by_type.remove(0));
    }

    by_name.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    by_name.dedup_by(|a, b| a.ball_id == b.ball_id);
    match by_name.len() {
        0 => bail!(
            "no object matching type \"{want}\" within {:.0} km",
            max_distance_m / 1000.0
        ),
        1 => Ok(by_name.remove(0)),
        _ => {
            let listed: Vec<String> = by_name
                .iter()
                .map(|m| {
                    let kind = if !m.type_name.is_empty() {
                        m.type_name.as_str()
                    } else if !m.category_name.is_empty() {
                        m.category_name.as_str()
                    } else {
                        "unknown"
                    };
                    format!("{} (ball_id {}, {}, {:.0} m)", m.name, m.ball_id, kind, m.distance_m)
                })
                .collect();
            bail!(
                "ambiguous target \"{want}\": matched {} objects by name without matching type_name: {}; specify ball_id or exact type_name",
                by_name.len(),
                listed.join(", ")
            )
        }
    }
}

async fn resolve_by_predicate<F>(
    client: &mut impl GhostClient,
    max_distance_m: f64,
    overview_query: Option<&str>,
    matches: F,
    label: &str,
) -> Result<ResolvedTarget>
where
    F: Fn(&Value) -> bool,
{
    let self_ball = client
        .call("get_ship_state", json!({}))
        .await
        .ok()
        .and_then(|s| object_ball_id(&s));

    let nearby = client
        .call(
            "list_nearby",
            json!({"distance": max_distance_m, "skip_category_ids": [2]}),
        )
        .await?;

    let mut candidates: Vec<ResolvedTarget> = nearby["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|o| object_ball_id(o) != self_ball && !is_star_object(o))
        .filter(|o| matches(o))
        .filter(|o| o["distance"].as_f64().unwrap_or(0.0) <= max_distance_m)
        .map(target_from_value)
        .filter(|t| !t.ball_id.is_empty())
        .collect();

    if candidates.is_empty()
        && let Some(query) = overview_query
        && let Ok(overview) = client
            .call("list_overview", json!({"query": query, "limit": 100}))
            .await
    {
        candidates = overview["objects"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|o| object_ball_id(o) != self_ball && !is_star_object(o))
            .filter(|o| matches(o))
            .filter(|o| o["distance"].as_f64().unwrap_or(0.0) <= max_distance_m)
            .map(target_from_value)
            .filter(|t| !t.ball_id.is_empty())
            .collect();
    }

    candidates.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    candidates
        .into_iter()
        .next()
        .with_context(|| format!("no object matching {label} within {:.0} km", max_distance_m / 1000.0))
}

pub(crate) fn object_ball_id(value: &Value) -> Option<String> {
    value["ball_id"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| value["ball_id"].as_u64().map(|n| n.to_string()))
}

fn target_from_value(obj: &Value) -> ResolvedTarget {
    ResolvedTarget {
        ball_id: object_ball_id(obj).unwrap_or_default(),
        name: obj["name"].as_str().unwrap_or("").to_owned(),
        type_name: obj["type_name"].as_str().unwrap_or("").to_owned(),
        category_name: obj["category_name"].as_str().unwrap_or("").to_owned(),
        distance_m: obj["distance"].as_f64().unwrap_or(f64::INFINITY),
    }
}

pub fn parse_vec3(value: &Value) -> Option<[f64; 3]> {
    let arr = value.as_array()?;
    if arr.len() != 3 {
        return None;
    }
    let x = arr[0].as_f64()?;
    let y = arr[1].as_f64()?;
    let z = arr[2].as_f64()?;
    if x.is_finite() && y.is_finite() && z.is_finite() {
        Some([x, y, z])
    } else {
        None
    }
}

pub fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn scale(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

pub fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

pub fn normalize(v: [f64; 3]) -> Option<[f64; 3]> {
    let n = norm(v);
    if n <= 1e-9 || !n.is_finite() {
        return None;
    }
    Some([v[0] / n, v[1] / n, v[2] / n])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::step::CategoryTarget;
    use gmind_client::MockClient;

    #[test]
    fn anti_sun_point_sits_behind_asteroid_away_from_sun() {
        let sun = [0.0, 0.0, 0.0];
        let asteroid = [10_000.0, 0.0, 0.0];
        let pt = anti_sun_point(asteroid, 400.0, sun, 300.0).unwrap();
        assert!((pt[0] - 10_700.0).abs() < 1e-6);
        assert!(pt[1].abs() < 1e-6);
        assert!(pt[2].abs() < 1e-6);
    }

    #[tokio::test]
    async fn resolves_nearest_asteroid_and_module_by_type() {
        let mut client = MockClient::new();
        client.set_default("get_ship_state", json!({"ball_id": "self-1", "position": [0.0, 0.0, 0.0]}));
        client.set_default(
            "list_nearby",
            json!({
                "objects": [
                    {"ball_id": "far-rock", "category_name": "Asteroid", "type_name": "Carbonaceous", "distance": 12_000.0},
                    {"ball_id": "near-rock", "category_name": "Asteroid", "type_name": "Silicate", "distance": 2_400.0}
                ]
            }),
        );
        client.set_default(
            "list_modules",
            json!({
                "modules": [
                    {"module_id": 7, "type_name": "Emergency Printer", "group_name": "Printer", "online": true},
                    {"module_id": 9, "type_name": "Leap Booster", "group_name": "Propulsion", "online": true}
                ]
            }),
        );

        let target = resolve_target(
            &mut client,
            &Target::ByCategory(CategoryTarget {
                category: "Asteroid".into(),
                max_distance: None,
            }),
        )
        .await
        .unwrap();
        assert_eq!(target.ball_id, "near-rock");
        assert_eq!(target.distance_m, 2_400.0);

        let printer = resolve_module(&mut client, &ModuleTarget::ByName("Emergency Printer".into()))
            .await
            .unwrap();
        assert_eq!(printer.module_id, json!(7));

        let leap = resolve_ability(&mut client, "Leap").await.unwrap();
        assert_eq!(leap.name, "Leap Booster");
        assert!(leap.available);
    }

    #[tokio::test]
    async fn resolve_stargate_pages_truncated_cast_targets() {
        let mut client = MockClient::new();
        client.set_default("list_overview", json!({"objects": []}));
        client.push_reply(
            "list_cast_targets",
            json!({
                "truncated": true,
                "targets": [
                    {"target_id": 1001, "name": "Site Alpha"},
                    {"target_id": 1002, "name": "Site Beta"}
                ]
            }),
        );
        client.push_reply(
            "list_cast_targets",
            json!({
                "truncated": false,
                "targets": [
                    {"target_id": 2099, "name": "Stargate (SYS-FAR)"}
                ]
            }),
        );

        let gate = resolve_stargate(&mut client, "SYS-FAR").await.unwrap();
        assert_eq!(gate.target_id, Some(2099));
        let offsets: Vec<u64> = client
            .history()
            .iter()
            .filter(|c| c.command == "list_cast_targets")
            .filter_map(|c| c.arguments["offset"].as_u64())
            .collect();
        assert_eq!(offsets, vec![0, 2]);
    }

    #[tokio::test]
    async fn resolve_stargate_matches_bare_gate_name_skips_system_kind_and_parses_string_ids() {
        let mut client = MockClient::new();
        // First list_overview("Stargate") misses bare-named gate; second list_overview("SYS-NEXT") finds it
        // with positive Stargate group metadata.
        client.push_reply("list_overview", json!({"objects": []}));
        client.push_reply(
            "list_overview",
            json!({"objects": [{"ball_id": "9000000000000000501", "name": "SYS-NEXT", "group_name": "Stargate", "distance": 420_000.0}]}),
        );
        client.push_reply(
            "list_cast_targets",
            json!({
                "truncated": false,
                "targets": [
                    {"kind": "system", "target_id": 30000099, "name": "SYS-NEXT"},
                    {"kind": "site", "target_id": "9000000000000000502", "name": "SYS-NEXT"}
                ]
            }),
        );

        let gate = resolve_stargate(&mut client, "SYS-NEXT").await.unwrap();
        assert_eq!(gate.ball_id.as_deref(), Some("9000000000000000501"));
        assert_eq!(gate.target_id, Some(9_000_000_000_000_000_502u64));
    }

    #[tokio::test]
    async fn resolve_stargate_uses_positive_landmarks_and_rejects_untyped_site_stars() {
        // 1. list_landmarks({"kind": "stargate"}) positively identifies the gate and supplies its position.
        let mut client = MockClient::new();
        client.set_default(
            "list_landmarks",
            json!({
                "landmarks": [
                    {"kind": "stargate", "ball_id": "700010", "item_id": 600010, "name": "SYS-FAR", "distance": 5.0e11, "position": [5.0e11, 0.0, 0.0]}
                ]
            }),
        );
        let gate = resolve_stargate(&mut client, "SYS-FAR").await.unwrap();
        assert_eq!(gate.ball_id.as_deref(), Some("700010"));
        assert_eq!(gate.target_id, Some(600010));
        assert_eq!(gate.position, Some([5.0e11, 0.0, 0.0]));

        // 2. When list_landmarks returns stargates that do NOT include the requested system,
        //    a Star listed as kind "site" in list_cast_targets with the same name must be refused.
        let mut star_site = MockClient::new();
        star_site.set_default(
            "list_landmarks",
            json!({
                "landmarks": [
                    {"kind": "stargate", "ball_id": "700011", "item_id": 600011, "name": "SYS-OTHER", "distance": 5.0e11, "position": [5.0e11, 0.0, 0.0]}
                ]
            }),
        );
        star_site.set_default(
            "list_cast_targets",
            json!({
                "truncated": false,
                "targets": [
                    {"kind": "site", "target_id": 40000999, "name": "SYS-STAR"}
                ]
            }),
        );
        let err = resolve_stargate(&mut star_site, "SYS-STAR")
            .await
            .expect_err("unconfirmed site matching a star name must not resolve as a Stargate")
            .to_string();
        assert!(err.contains("no Stargate found"), "{err}");

        // 3. Even if list_landmarks is empty, a bare kind:"site" in list_cast_targets without
        //    positive Stargate metadata or prefix must be refused.
        let mut bare_site = MockClient::new();
        bare_site.set_default("list_landmarks", json!({"landmarks": []}));
        bare_site.set_default("list_overview", json!({"objects": []}));
        bare_site.set_default(
            "list_cast_targets",
            json!({
                "truncated": false,
                "targets": [
                    {"kind": "site", "target_id": 40000999, "name": "SYS-STAR"}
                ]
            }),
        );
        let err2 = resolve_stargate(&mut bare_site, "SYS-STAR")
            .await
            .expect_err("bare kind:site without positive gate identity must be refused")
            .to_string();
        assert!(err2.contains("no Stargate found"), "{err2}");

        // 4. Real wire shape of get_map_info uses "title" + "system_id" (no "name"), and
        //    list_landmarks({"kind":"sun"}) carries "solar_system_name". Both must recognize the
        //    current solar system with or without an Atlas entry.
        let mut title_only = MockClient::new();
        title_only.set_default("get_map_info", json!({"system_id": 30000001, "title": "SYS-HOME"}));
        title_only.set_default("list_landmarks", json!({"landmarks": []}));
        assert!(
            is_current_solar_system(&mut title_only, "SYS-HOME", Some(30000001), None).await,
            "get_map_info title must match current solar system without atlas"
        );
        let mut lm_only = MockClient::new();
        lm_only.set_default("get_map_info", json!({}));
        lm_only.set_default(
            "list_landmarks",
            json!({
                "solar_system_id": 30000001,
                "solar_system_name": "SYS-HOME",
                "landmarks": [{"kind": "sun", "ball_id": "40000100", "name": "SYS-HOME", "position": [0.0, 0.0, 0.0]}]
            }),
        );
        assert!(
            is_current_solar_system(&mut lm_only, "SYS-HOME", Some(30000001), None).await,
            "list_landmarks solar_system_name must match current solar system without atlas"
        );
        let mut with_atlas = ghost_world::Atlas::default();
        with_atlas.system_mut(30000001).system_name = "SYS-HOME".into();
        let mut empty_client = MockClient::new();
        assert!(
            is_current_solar_system(&mut empty_client, "SYS-HOME", Some(30000001), Some(&with_atlas)).await,
            "atlas system_name must match current solar system"
        );
    }

    #[tokio::test]
    async fn resolve_stargate_and_cast_plot_never_use_landmark_ball_id_as_target_id() {
        // Real live shape: list_landmarks({"kind":"stargate"}) has ball_id, distance, kind, name,
        // position, and NO item_id. target_id must come from list_overview item_id or
        // list_cast_targets target_id (never the 19-digit ball_id).
        let lm_reply = json!({
            "solar_system_id": 30000100,
            "solar_system_name": "SYS-HOME",
            "landmarks": [
                {
                    "ball_id": "9000000000000001304",
                    "distance": 1.0e12,
                    "kind": "Stargate",
                    "name": "Stargate (SYS-DEST)",
                    "position": [-8.0e11, 0.0, -6.0e11]
                }
            ]
        });

        // Case 1: target_id comes from list_overview item_id, position from list_landmarks.
        let mut ov_client = MockClient::new();
        ov_client.set_default("list_landmarks", lm_reply.clone());
        ov_client.set_default(
            "list_overview",
            json!({
                "objects": [{
                    "ball_id": "9000000000000001304",
                    "group_name": "Stargate",
                    "item_id": 60000288,
                    "name": "Stargate (SYS-DEST)",
                    "distance": 1.0e12
                }]
            }),
        );
        ov_client.set_default("list_cast_targets", json!({"truncated": false, "targets": []}));
        let gate_ov = resolve_stargate(&mut ov_client, "SYS-DEST").await.unwrap();
        assert_eq!(gate_ov.ball_id.as_deref(), Some("9000000000000001304"));
        assert_eq!(gate_ov.target_id, Some(60000288));
        assert_eq!(gate_ov.position, Some([-8.0e11, 0.0, -6.0e11]));

        // Case 2: list_overview is empty, target_id comes from list_cast_targets, and execute_cast
        // sends cast_plot with target_id 60000288 (never the landmark ball_id).
        let mut cast_client = MockClient::new();
        crate::runner::tests::seed_safe_space(&mut cast_client);
        cast_client.set_default(
            "get_ship_state",
            json!({
                "in_space": true,
                "solar_system_id": 30000100,
                "ball_id": "self",
                "position": [1.0e11, 0.0, 0.0],
                "velocity": [0.0, 0.0, 0.0],
                "speed": 0.0
            }),
        );
        cast_client.set_default(
            "get_temperature",
            json!({"external": 80.0, "internal": 60.0, "overheat_at": 500.0}),
        );
        cast_client.set_default("list_landmarks", lm_reply.clone());
        cast_client.set_default("list_overview", json!({"objects": []}));
        cast_client.set_default(
            "list_cast_targets",
            json!({
                "truncated": false,
                "targets": [
                    {"kind": "site", "target_id": 40000100, "name": "SYS-HOME", "distance": 1.0e11},
                    {"kind": "site", "target_id": 60000288, "name": "SYS-DEST", "distance": 1.0e12}
                ]
            }),
        );
        cast_client.set_default(
            "get_cast_quote",
            json!({
                "castable": true,
                "arrival": 1.0,
                "landing_spread": 2_000.0,
                "temperature_k": 60.0,
                "heat_k": 40.0,
                "heat_limit_k": 800.0,
                "fuel_kg": 150.0
            }),
        );
        cast_client.set_default(
            "cast_plot",
            json!({"plot": {"aligned": true, "direction": [-1.0, 0.0, 0.0], "quote": {"castable": true, "arrival": 1.0, "distance": 1.0e12}}}),
        );
        cast_client.set_default("cast_commit", json!({"ok": true}));
        cast_client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "aligning": true, "off_rad": 0.0001}}),
        );
        cast_client.set_default(
            "get_cast_status",
            json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
        );
        cast_client.set_default("list_cargo", json!({"items": []}));

        let opts = crate::runner::RunOptions {
            poll_interval: Duration::ZERO,
            ..Default::default()
        };
        crate::exec::cast::execute_cast(&mut cast_client, Some("SYS-DEST"), None, None, false, 0.0, &opts)
            .await
            .expect("gate cast with landmark position + list_cast_targets target_id must succeed");
        let plot_call = cast_client
            .history()
            .iter()
            .find(|c| c.command == "cast_plot")
            .expect("cast_plot must be called");
        assert_eq!(
            plot_call.arguments["target_id"],
            json!(60000288),
            "cast_plot must use 8-digit target_id from list_cast_targets, never landmark ball_id"
        );

        // Case 3: if list_landmarks has no item_id and neither list_overview nor list_cast_targets
        // supplies target_id, target_id stays None (never falls back to ball_id).
        let mut no_tid = MockClient::new();
        no_tid.set_default("list_landmarks", lm_reply);
        no_tid.set_default("list_overview", json!({"objects": []}));
        no_tid.set_default("list_cast_targets", json!({"truncated": false, "targets": []}));
        let gate_no_tid = resolve_stargate(&mut no_tid, "SYS-DEST").await.unwrap();
        assert_eq!(gate_no_tid.ball_id.as_deref(), Some("9000000000000001304"));
        assert_eq!(gate_no_tid.target_id, None, "must never fall back to ball_id for target_id");
    }

    /// The replies as the game gives them (build 3862672 and later): the star is a `site` with
    /// the bare name of its system, just like a gate, and `get_map_info` has the system's name
    /// as `title`.
    fn beside_a_star(client: &mut MockClient) {
        client.set_default(
            "get_map_info",
            json!({"system_id": 30000100, "title": "TEST-ALPHA", "type_name": "", "item_id": null}),
        );
        client.set_default("list_overview", json!({"objects": [], "total": 0, "truncated": false}));
        client.set_default(
            "list_cast_targets",
            json!({"truncated": false, "targets": [
                {"kind": "site", "target_id": 40000100, "name": "TEST-ALPHA", "distance": 1.6e10},
                {"kind": "site", "target_id": 60000100, "name": "TEST-BETA", "distance": 1.4e12}
            ]}),
        );
    }

    #[tokio::test(start_paused = true)]
    async fn the_star_as_the_game_lists_it_is_no_gate() {
        let mut client = MockClient::new();
        beside_a_star(&mut client);
        let found = resolve_stargate(&mut client, "TEST-ALPHA").await;
        assert!(found.is_err(), "took the star for a gate: {:?}", found.map(|g| g.target_id));
    }

    async fn sent_beside_a_star(
        atlas: Option<ghost_world::Atlas>,
    ) -> Vec<(&'static str, Vec<String>, String)> {
        let mut out = Vec::new();
        for how in ["cast", "jump"] {
            let mut client = MockClient::new();
            crate::runner::tests::seed_safe_space(&mut client);
            beside_a_star(&mut client);
            client.set_default(
                "get_ship_state",
                json!({"in_space": true, "solar_system_id": 100, "ball_id": "self", "position": [1.0e12, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0], "speed": 0.0}),
            );
            client.set_default(
                "get_temperature",
                json!({"external": 2.7, "internal": 60.0, "overheat_at": 500.0}),
            );
            client.set_default("list_cargo", json!({"items": []}));
            client.set_default(
                "get_cast_quote",
                json!({"castable": true, "arrival": 1.0, "landing_spread": 2.0e3, "temperature_k": 60.0, "heat_k": 40.0, "heat_limit_k": 800.0, "fuel_kg": 150.0}),
            );
            let opts = crate::runner::RunOptions {
                atlas: atlas.clone(),
                ..Default::default()
            };
            let ended = if how == "cast" {
                crate::exec::cast::execute_cast(
                    &mut client,
                    Some("TEST-ALPHA"),
                    None,
                    None,
                    false,
                    0.0,
                    &opts,
                )
                .await
            } else {
                crate::exec::jump::execute_jump(
                    &mut client,
                    Some("TEST-ALPHA"),
                    None,
                    0.0,
                    &opts,
                )
                .await
            };
            let sent = client
                .history()
                .iter()
                .filter(|c| c.command.starts_with("cast_"))
                .map(|c| format!("{} {:?}", c.command, c.arguments))
                .collect();
            out.push((how, sent, ended.map_or_else(|e| e.to_string(), |v| v.to_string())));
        }
        out
    }

    #[tokio::test(start_paused = true)]
    async fn no_cast_goes_to_the_star_of_the_system_the_ship_is_in_without_atlas() {
        for (how, sent, ended) in sent_beside_a_star(None).await {
            assert!(sent.is_empty(), "{how} sent {sent:?} and ended with: {ended}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn no_cast_goes_to_the_star_of_the_system_the_ship_is_in_with_atlas() {
        let mut atlas = ghost_world::Atlas::default();
        let system = atlas.system_mut(100);
        system.system_name = "TEST-ALPHA".to_owned();
        system.record_stars(&[[0.0, 0.0, 0.0]], 1_000);
        system.frostline_m = Some(1.0e11);
        for (how, sent, ended) in sent_beside_a_star(Some(atlas)).await {
            assert!(sent.is_empty(), "{how} sent {sent:?} and ended with: {ended}");
        }
    }

    /// The heat where the cast arrives has to stop it also when nothing knows the name of the system.
    #[tokio::test(start_paused = true)]
    async fn the_heat_beside_the_star_stops_the_cast_by_itself() {
        let mut atlas = ghost_world::Atlas::default();
        let system = atlas.system_mut(100);
        system.record_stars(&[[0.0, 0.0, 0.0]], 1_000);
        system.frostline_m = Some(1.0e11);
        for (how, sent, ended) in sent_beside_a_star(Some(atlas)).await {
            assert!(sent.is_empty(), "{how} sent {sent:?} and ended with: {ended}");
        }
    }

    #[tokio::test]
    async fn resolve_target_skips_stars_and_refuses_ambiguous_name_only_matches() {
        // 1. Star and Structure sharing one name: star is skipped, structure is chosen.
        let mut client = MockClient::new();
        client.set_default("get_ship_state", json!({"ball_id": "self-1"}));
        client.set_default(
            "list_nearby",
            json!({
                "objects": [
                    {"ball_id": "star-1", "name": "SHARED-X", "type_name": "Star G2", "category_name": "Celestial", "distance": 500.0},
                    {"ball_id": "gate-1", "name": "SHARED-X", "type_name": "Stargate", "category_name": "Celestial", "distance": 5_000.0}
                ]
            }),
        );
        let hit = resolve_target(
            &mut client,
            &Target::ByType(crate::step::TypeTarget {
                type_name: "SHARED-X".into(),
                max_distance: None,
            }),
        )
        .await
        .unwrap();
        assert_eq!(hit.ball_id, "gate-1", "must skip closer star and choose the non-star match");

        // 2. Two non-star objects sharing the same name (neither matching type_name): refused with list.
        let mut amb = MockClient::new();
        amb.set_default("get_ship_state", json!({"ball_id": "self-1"}));
        amb.set_default(
            "list_nearby",
            json!({
                "objects": [
                    {"ball_id": "st-1", "name": "OUTPOST", "type_name": "Supply Station", "distance": 2_000.0},
                    {"ball_id": "st-2", "name": "OUTPOST", "type_name": "Access Dock", "distance": 4_000.0}
                ]
            }),
        );
        let err = resolve_target(
            &mut amb,
            &Target::ByType(crate::step::TypeTarget {
                type_name: "OUTPOST".into(),
                max_distance: None,
            }),
        )
        .await
        .expect_err("two objects matching only by name must be refused")
        .to_string();
        assert!(
            err.contains("ambiguous target") && err.contains("st-1") && err.contains("st-2"),
            "{err}"
        );

        // 3. Multiple objects matching type_name (e.g. mining rocks): still picks nearest.
        let mut rocks = MockClient::new();
        rocks.set_default("get_ship_state", json!({"ball_id": "self-1"}));
        rocks.set_default(
            "list_nearby",
            json!({
                "objects": [
                    {"ball_id": "rock-far", "name": "Ingot", "type_name": "Ingot", "distance": 9_000.0},
                    {"ball_id": "rock-near", "name": "Ingot", "type_name": "Ingot", "distance": 1_200.0}
                ]
            }),
        );
        let nearest = resolve_target(
            &mut rocks,
            &Target::ByType(crate::step::TypeTarget {
                type_name: "Ingot".into(),
                max_distance: None,
            }),
        )
        .await
        .unwrap();
        assert_eq!(nearest.ball_id, "rock-near");

        // 4. Direct ByBallId pointing at a star landmark is refused.
        let mut star_id = MockClient::new();
        star_id.set_default(
            "list_landmarks",
            json!({
                "landmarks": [
                    {"kind": "Sun", "ball_id": "40000100", "item_id": 40000100, "name": "SYS-A", "position": [0.0, 0.0, 0.0]}
                ]
            }),
        );
        let err3 = resolve_target(&mut star_id, &Target::ByBallId("40000100".into()))
            .await
            .expect_err("direct ball_id of a star must be refused")
            .to_string();
        assert!(err3.contains("star"), "{err3}");
    }

    #[tokio::test(start_paused = true)]
    async fn resolve_target_settling_waits_for_post_cast_grid_population() {
        let mut client = MockClient::new();
        client.set_default("get_ship_state", json!({"ball_id": "self-1"}));
        client.set_default("list_nearby", json!({"objects": []}));
        // Simulate 4 s post-cast grid load where list_ships is initially empty/unresolved,
        // then populates the target assembly on poll 5.
        for _ in 0..4 {
            client.push_reply("list_ships", json!({"ships": []}));
        }
        client.set_default(
            "list_ships",
            json!({"ships": [{
                "ball_id": "9000000000000000777",
                "name": "Assembly #PEER-1",
                "type_name": "Assembly",
                "distance": 90_591.2,
                "pilot_id": 1002
            }]}),
        );

        let target = Target::ByAssembly(crate::step::AssemblyTarget {
            assembly: "Assembly #PEER-1".into(),
            ship_item_id: None,
            max_distance: None,
        });
        let opts = crate::runner::RunOptions {
            poll_interval: Duration::from_secs(1),
            ..crate::runner::RunOptions::default()
        };
        let mut ctx = crate::exec::ExecContext::new(0.0, &opts);
        let found = resolve_target_settling(&mut client, &target, &mut ctx)
            .await
            .unwrap();
        assert_eq!(found.ball_id, "9000000000000000777");
        assert_eq!(found.name, "Assembly #PEER-1");

        // When the assembly never appears within 8 s, returns the normal missing-assembly error.
        let mut absent = MockClient::new();
        absent.set_default("get_ship_state", json!({"ball_id": "self-1"}));
        absent.set_default("list_ships", json!({"ships": []}));
        absent.set_default("list_nearby", json!({"objects": []}));
        let err = resolve_target_settling(&mut absent, &target, &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("no assembly \"Assembly #PEER-1\" in view."), "{err}");
    }

    #[tokio::test]
    async fn gate_to_current_solar_system_and_star_targets_are_refused_before_casting() {
        let mut client = MockClient::new();
        client.set_default("get_map_info", json!({"name": "TEST-ALPHA"}));
        client.set_default(
            "list_overview",
            json!({
                "objects": [
                    {"ball_id": "9000000000000000100", "item_id": 40000100, "name": "TEST-ALPHA", "type_name": "Star G2"}
                ]
            }),
        );
        client.set_default(
            "list_cast_targets",
            json!({
                "truncated": false,
                "targets": [
                    {"kind": "star", "target_id": 40000100, "name": "TEST-ALPHA"}
                ]
            }),
        );

        let err = resolve_stargate(&mut client, "TEST-ALPHA")
            .await
            .expect_err("gate_to matching current solar system must be refused")
            .to_string();
        assert!(err.contains("is the current solar system"), "{err}");

        // Even if get_map_info is absent, a star/celestial sharing the target name must never
        // resolve as a Stargate.
        let mut star_only = MockClient::new();
        star_only.set_default(
            "list_overview",
            json!({
                "objects": [
                    {"ball_id": "9000000000000000100", "item_id": 40000100, "name": "TEST-BETA", "type_name": "Star K5"}
                ]
            }),
        );
        star_only.set_default(
            "list_cast_targets",
            json!({
                "truncated": false,
                "targets": [
                    {"kind": "star", "target_id": 40000100, "name": "TEST-BETA"},
                    {"kind": "celestial", "target_id": 40000101, "name": "TEST-BETA"}
                ]
            }),
        );
        let err2 = resolve_stargate(&mut star_only, "TEST-BETA")
            .await
            .expect_err("star/celestial must never match as a Stargate")
            .to_string();
        assert!(err2.contains("no Stargate found"), "{err2}");

        // execute_cast and execute_jump must also refuse gate_to == current solar system before
        // plotting or charging any cast.
        let mut cast_client = MockClient::new();
        crate::runner::tests::seed_safe_space(&mut cast_client);
        cast_client.set_default("get_map_info", json!({"name": "TEST-ALPHA"}));
        let opts = crate::runner::RunOptions::default();
        let cast_err = crate::exec::cast::execute_cast(
            &mut cast_client,
            Some("TEST-ALPHA"),
            None,
            None,
            false,
            0.0,
            &opts,
        )
        .await
        .expect_err("cast gate_to current system must fail before plotting")
        .to_string();
        assert!(cast_err.contains("is the current solar system"), "{cast_err}");
        assert!(
            cast_client
                .history()
                .iter()
                .all(|c| c.command != "cast_plot" && c.command != "cast_commit"),
            "must never plot or commit cast to current system"
        );

        let jump_err = crate::exec::jump::execute_jump(
            &mut cast_client,
            Some("TEST-ALPHA"),
            None,
            0.0,
            &opts,
        )
        .await
        .expect_err("jump gate_to current system must fail before casting")
        .to_string();
        assert!(jump_err.contains("is the current solar system"), "{jump_err}");
    }
}
