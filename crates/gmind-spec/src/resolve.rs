//! Live resolution of spatial targets, ship modules, abilities, what is in the hold, and anti-sun shade geometry.

use crate::solids::{Shape, shape};
use crate::step::{ModuleTarget, Target};
use anyhow::{Context, Result, bail};
use ghost_world::safety_filter::{HOLLOW_FROM_M, is_inside_hollow};
use ghost_world::shadow::{ShadowCandidate, ShadowOptions, ShadowScene, shadow_candidates_multi_sun};
use ghost_world::shapes::{Sphere, Vec3};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::time::Duration;

/// Where a `get_direction` reply puts the centre of an object for a ship at `here`.
pub fn centre_told(way: &Value, here: Vec3) -> Option<Vec3> {
    let (line, centre_m) = parse_vec3(&way["direction"]).zip(way["centre_distance"].as_f64())?;
    Some(add(here, scale(line, centre_m)))
}

/// How near to an object the centre of our ship at `here` comes before the hulls touch, by a `get_direction` reply. The
/// game's `distance` is from hull to hull, so this radius is the object's and our own together.
pub fn reach_told(way: &Value, here: Vec3) -> Option<Sphere> {
    let centre_m = way["centre_distance"].as_f64()?;
    let radius = centre_m - way["distance"].as_f64().unwrap_or(centre_m);
    Some(Sphere { center: centre_told(way, here)?, radius })
}

/// Where a `get_direction` reply puts an object for a ship of `ship_radius_m` at `here`, and how large the object itself
/// is. That comes out too small, even below 0, when the hulls overlap, which the game tells as 0 m apart.
pub fn place_told(way: &Value, here: Vec3, ship_radius_m: f64) -> Option<Sphere> {
    let reach = reach_told(way, here)?;
    Some(Sphere { radius: reach.radius - ship_radius_m, ..reach })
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
pub fn resolve_landmark_fallback(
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
pub fn landmark_anti_sun_point(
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
pub const ASSEMBLY_GRID_SETTLE_WAIT: Duration = Duration::from_secs(8);
pub const ASSEMBLY_GRID_SETTLE_TIMEOUTS: usize = 8;
pub const ASSEMBLY_GRID_SETTLE_MAX_CHECKS: usize = 64;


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
        let named = items.into_iter().flatten().filter_map(|item| {
            let label = item["name"].as_str().or_else(|| item["type_name"].as_str())?;
            let no_booster = item["abilities"].as_array().into_iter().flatten().any(|a| {
                a["ability"] == "activate_effect"
                    && a["usable"] == false
                    && a["reason"] == "no_booster"
            });
            let online = item["online"]
                .as_bool()
                .or_else(|| item["available"].as_bool())
                .unwrap_or(true);
            label.eq_ignore_ascii_case(name).then(|| ResolvedAbility {
                name: label.to_owned(),
                module_id: item.get("module_id").filter(|v| !v.is_null()).cloned(),
                available: online && !no_booster,
            })
        });
        // A ship merged from several has more than one, and the first can be offline.
        if let Some(ability) = named.min_by_key(|ability| !ability.available) {
            return Ok(ability);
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

/// Records a lasting Leap activation refusal against a freshly read `list_modules` snapshot so
/// the stored fit reflects the real post-refusal fit (not a stale pre-flight cache).
pub async fn record_permanent_leap_refusal(
    client: &mut impl GhostClient,
    ship_ball_id: Option<&str>,
) {
    let fresh_fit = client
        .call("list_modules", json!({}))
        .await
        .ok()
        .and_then(|mods| {
            let root = mods.get("result").unwrap_or(&mods);
            root.get("modules").and_then(Value::as_array)?;
            let fitted = ghost_world::wire::parse_fitted_modules(&mods);
            let mut online_leaps = fitted.online_leap_ids;
            online_leaps.sort_unstable();
            let mut online_boosters = fitted.online_booster_ids;
            online_boosters.sort_unstable();
            Some(gmind_client::LeapFitSig {
                online_leaps,
                online_boosters,
            })
        });
    if let Some(mut kept) = client.kept() {
        kept.note_permanent_leap_refusal(ship_ball_id, fresh_fit);
    }
}

/// Resolves an online, Booster-backed Leap module ID that has not been permanently refused under
/// the ship's current fit.
///
/// Returns `None` when:
/// - `list_abilities` reports `reason: "no_booster"` or no online Leap,
/// - `list_modules` shows no online Leap engine or no online Leap Booster, or
/// - `Kept::is_leap_permanently_refused` is set for this ship and neither its `(online_leap_ids,
///   online_booster_ids)` fit signature nor a fresh `list_abilities` `usable: true` reading has
///   cleared the refusal.
pub async fn resolve_usable_leap_id(
    client: &mut impl GhostClient,
    ship_ball_id: Option<&str>,
) -> Option<Value> {
    let calls = [("list_abilities", json!({})), ("list_modules", json!({}))];
    let mut replies = client
        .call_batch(&calls)
        .await
        .unwrap_or_default()
        .into_iter()
        .map(Result::ok);
    let abilities_val = replies.next().flatten();
    let modules_val = replies.next().flatten();

    let ab = abilities_val
        .as_ref()
        .map(ghost_world::wire::parse_abilities);
    if let Some(ref ab) = ab {
        if ab.leap_no_booster || ab.has_online_leap == Some(false) {
            return None;
        }
        if ab.leap_usable
            && let Some(mut kept) = client.kept()
        {
            kept.note_leap_usable(ship_ball_id);
        }
    }

    if let Some(ref mods) = modules_val {
        let root = mods.get("result").unwrap_or(mods);
        if root.get("modules").and_then(Value::as_array).is_some() {
            let fitted = ghost_world::wire::parse_fitted_modules(mods);
            if let Some(mut kept) = client.kept() {
                kept.note_leap_fit(
                    ship_ball_id,
                    &fitted.online_leap_ids,
                    &fitted.online_booster_ids,
                );
            }
            if client
                .kept()
                .is_some_and(|k| k.is_leap_permanently_refused(ship_ball_id))
            {
                return None;
            }
            if !fitted.has_online_leap {
                return None;
            }
            return ab
                .and_then(|a| a.leap_module_id)
                .filter(|id| {
                    id.as_u64()
                        .is_none_or(|n| fitted.online_leap_ids.contains(&n))
                })
                .or(fitted.leap_module_id);
        }
    }

    if client
        .kept()
        .is_some_and(|k| k.is_leap_permanently_refused(ship_ball_id))
    {
        return None;
    }
    ab.and_then(|a| a.leap_module_id)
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

/// Returns `true` when `dest_system` names the solar system the ship is currently in
/// (by system name or numeric `solar_system_id`).
///
/// Checked via numeric ID, atlas (when available), and live `get_map_info({"system": ""})` /
/// `list_landmarks({"kind": "sun"})` so `gate_to` never matches the current system's Star and
/// system-tagged point steps refuse before moving when the ship is in another solar system.
pub async fn is_current_solar_system(
    client: &mut impl GhostClient,
    dest_system: &str,
    current_system_id: Option<u64>,
    atlas: Option<&ghost_world::atlas::Atlas>,
) -> bool {
    let trimmed = dest_system.trim();
    let want = normalize_gate_name(trimmed);
    if want.is_empty() {
        return false;
    }
    let want_id = trimmed.parse::<u64>().ok().filter(|&id| id != 0);
    let cur_id = current_system_id.filter(|&id| id != 0);
    if let (Some(wid), Some(cid)) = (want_id, cur_id) {
        return wid == cid;
    }
    if let (Some(at), Some(cid)) = (atlas, cur_id)
        && let Some(mapped) = at.system_id_by_name(&want)
    {
        return mapped == cid;
    }
    if let Ok(info) = client.call("get_map_info", json!({"system": ""})).await {
        if let Some(wid) = want_id {
            let info_id = info["solar_system_id"]
                .as_u64()
                .or_else(|| info["system"]["id"].as_u64())
                .or_else(|| info["id"].as_u64())
                .filter(|&id| id != 0);
            if let Some(cid) = info_id {
                return wid == cid;
            }
        }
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
        if let Some(wid) = want_id {
            let lm_id = lm["solar_system_id"].as_u64().filter(|&id| id != 0);
            if let Some(cid) = lm_id {
                return wid == cid;
            }
        }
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

/// Returns `true` when two solar-system labels (names or numeric IDs) refer to the same system,
/// using case-insensitive normalized names and optional atlas ID lookup.
pub fn systems_match_statically(
    a: &str,
    b: &str,
    atlas: Option<&ghost_world::atlas::Atlas>,
) -> bool {
    let a_trim = a.trim();
    let b_trim = b.trim();
    if a_trim.is_empty() || b_trim.is_empty() {
        return false;
    }
    if normalize_gate_name(a_trim) == normalize_gate_name(b_trim) {
        return true;
    }
    let resolve_id = |label: &str| {
        label
            .parse::<u64>()
            .ok()
            .filter(|&id| id != 0)
            .or_else(|| atlas.and_then(|at| at.system_id_by_name(&normalize_gate_name(label))))
    };
    matches!((resolve_id(a_trim), resolve_id(b_trim)), (Some(x), Some(y)) if x == y)
}

/// Refuses before planning or moving when `expected_system` (system name or numeric
/// `solar_system_id`) does not match the solar system the ship is currently in.
pub async fn ensure_point_in_current_system(
    client: &mut impl GhostClient,
    expected_system: &str,
    current_system_id: Option<u64>,
    atlas: Option<&ghost_world::atlas::Atlas>,
    step_label: &str,
) -> Result<()> {
    let want = expected_system.trim();
    if want.is_empty() {
        bail!("wrong_system: {step_label} specifies an empty solar system");
    }
    if is_current_solar_system(client, want, current_system_id, atlas).await {
        return Ok(());
    }
    let cur_desc = match current_system_id.filter(|&id| id != 0) {
        Some(id) => match atlas
            .and_then(|at| at.system(id))
            .map(|s| s.system_name.as_str())
            .filter(|s| !s.is_empty())
        {
            Some(name) => format!("\"{name}\" ({id})"),
            None => format!("system {id}"),
        },
        None => "another solar system".to_owned(),
    };
    bail!("wrong_system: {step_label} belongs to system \"{want}\", but ship is in {cur_desc}")
}

/// Returns `true` when an object payload represents a star/sun celestial that must never be
/// selected as a movement destination.
pub fn is_star_object(obj: &Value) -> bool {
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

pub fn normalize_gate_name(raw: &str) -> String {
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

pub async fn count_cargo_qty(client: &mut impl GhostClient, type_name: &str) -> Result<f64> {
    Ok(cargo_qty(&client.call("list_cargo", json!({})).await?, type_name))
}

/// How much of an item a reply to `list_cargo` holds.
pub fn cargo_qty(cargo: &Value, type_name: &str) -> f64 {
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

pub async fn find_cargo_item(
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
pub const SHADE_GAP_M: f64 = 1.0;
/// How far the shade reaches at least around a point in its deep umbra: past where the flight ends and what a
/// place read in flight is off.
const SHADE_MARGIN_M: f64 = 10.0;
/// How far around the ship a hollow body is searched for shade.
const HOLLOW_SEARCH_M: f64 = 30_000.0;

/// The shades of a body by its real outline, each `point` from its centre and `clearance_m` behind it, the one
/// nearest to the body first. `None` when the game has no outline of it, or not all of it was read and what was has none. The ship is at `here`, slow or at rest.
pub async fn shades_behind(
    client: &mut impl GhostClient,
    ball_id: &str,
    radius_m: f64,
    here: Vec3,
    suns: &[Vec3],
    clearance_m: f64,
) -> Option<Vec<ShadowCandidate>> {
    let (hulls, known_m) = if radius_m < HOLLOW_FROM_M {
        let args = json!({"ball_id": ball_id, "reach": 5_000.0});
        let raw = client.call("get_collision_shapes", args).await.ok()?;
        (ghost_world::shapes::parse_collision_shapes_world(&raw, here).ok()?, f64::INFINITY)
    } else {
        // One page at a time, so that who watches over the ship does not wait for all of a large structure.
        match shape(client, ball_id, radius_m, &mut 1).await.ok()? {
            Shape::Whole(hull) => (vec![(*hull).clone()], f64::INFINITY),
            Shape::Near { hull, known_m } => (vec![hull], known_m),
        }
    };
    if hulls.is_empty() {
        return None;
    }
    // The outline came as seen from the ship, so the centre has to be read as soon after it as can be.
    let way = client.call("get_direction", json!({"ball_id": ball_id})).await.ok()?;
    let centre = centre_told(&way, here)?;
    let sun = suns.iter().copied().min_by(|a, b| norm(sub(*a, centre)).total_cmp(&norm(sub(*b, centre))))?;
    if is_inside_hollow(here, centre, radius_m) {
        // The shade nearest to the ship is between the walls.
        let suns: Vec<_> = suns.iter().map(|&sun| (sun, 1.0)).collect();
        let scene = ShadowScene::build(here, &suns, &hulls);
        let within_m = HOLLOW_SEARCH_M.min(known_m - clearance_m);
        let shade = scene.nearest_shade(here, SHADE_MARGIN_M, clearance_m, within_m);
        if shade.is_none() && known_m.is_finite() {
            return None;
        }
        let shade = shade.map(|point| ShadowCandidate {
            ball_id: ball_id.to_owned(),
            type_name: hulls[0].type_name.clone(),
            point: sub(point, centre),
            distance_m: norm(sub(point, here)),
            clearance_m,
            deep_umbra: true,
        });
        return Some(shade.into_iter().collect());
    }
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

pub fn object_ball_id(value: &Value) -> Option<String> {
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

