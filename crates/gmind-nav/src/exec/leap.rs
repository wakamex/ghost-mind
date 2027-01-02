//! One Leap leg: turn onto the line, hold the Leap, let go in time to coast the rest.
//!
//! A Leap pushes along the nose, and engaging it ends the guided flight that was steering the ship.
//! So the nose has to rest on the line before the Leap starts, and the Leap has to be released a
//! coasting distance before the point. Neither the guided flight ending nor a repeated `fly_to`
//! (which the game refuses while a Leap runs) says anything about arrival.
//!
//! From full speed a ship coasts for some 12 s until it is slow enough. A leg that passes a place, such as a wreck, gets
//! there some 5 s sooner by braking: it holds the Leap for about 1 s longer, turns the ship round when it has let go, and
//! Leaps back for as long.

use crate::daemon::NeedsAnswers;
use crate::exec::nav::order_flight;
use crate::exec::pace::{Patience, SOON, Trend, coast_due, due_in, wait_out};
use crate::resolve::parse_vec3;
use crate::runner::RunOptions;
use crate::telemetry::LogSink;
use anyhow::{Context, Result, anyhow};
use ghost_world::leap::{LeapShipParams, leap_hold_left_s};
use ghost_world::shapes::{Sphere, Vec3, add, cross, dot, norm, normalize, parse_id_string, scale, sub};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::time::Duration;
use tokio::time::Instant;

/// Nose error allowed when flying to a point: 1 degree, which misses by 3 km over 170 km.
const ON_LINE_RAD: f64 = 0.0175;
/// A nose that still turns when the Leap engages swings on by its turn in 0.5 s, or up to 1.7 s when it turns
/// fast. After that the ship turns back to its line, but at only 6 degrees a second.
const SWING_S: f64 = 1.0;
/// How far off the point is to which a flight leads that only turns the ship, so that its nose keeps to the line however
/// fast it coasts. The game flies more than 10,000 km.
const FAR_OFF_M: f64 = 2.0e6;
/// How many times as strong the drag of a ship is across its nose as along it. A ship that turns at speed so leaves its
/// line toward the side by which its nose goes round, as 30 turns showed within a few dozen metres (2026-12-24).
pub const ACROSS_THE_NOSE: f64 = 1.5;
/// How near to its target a coasting ship may come to rest without a Leap. Even the shortest one would take it some 3 km
/// on.
const COASTS_THERE_M: f64 = 1_500.0;
/// How near to its line the nose of a ship that only opens range may swing: 10 degrees. In full turn it does so
/// from 70 degrees off.
const AWAY_RAD: f64 = 0.175;
/// Looks to give the turn before giving up, counted anew whenever the nose has come nearer to its line. A turn from 150
/// degrees off takes about 4 s, and a ship of many Sections takes several times as long.
const TURN_LOOKS: usize = 12;
const TURN_LOOK: Duration = Duration::from_millis(500);
/// Looks, one every `SOON`, to give the game until it lets go of the ship. After a landing it has held a
/// ship for up to 19 s.
const HELD_LOOKS: usize = 120;
/// Half the width of the lane that has to be free before a Leap starts. The ship is 28 m wide to each side and
/// keeps to its line within 30 m.
pub const LANE_M: f64 = 60.0;
/// The game looks no farther.
pub const LONGEST_LOOK_M: f64 = 50_000.0;
/// How far a ship that turns round after a Leap leaves its line for each m/s at which it let go, until it is at rest: the
/// drag is 1.5 times as strong across its nose as along it. In 22 turns of the live ship it was 0.091 to 0.103 s by the
/// time it had turned, and some 0.02 s more are to come.
const TURNS_ASIDE_S: f64 = 0.125;
/// A leg ends at least this far before what stands in its way.
const SHORTEST_STOP_M: f64 = 2_000.0;
/// Extra distance looked past a `LeapLeg::into` target (`stop_short_m == 0`) so a wall or rock
/// standing directly behind the target forces a safe stop instead of an overshoot collision.
const OVERSHOOT_GUARD_M: f64 = 1_000.0;
/// Of the directions the ship looks in, only the one straight ahead is this near to its nose.
const STRAIGHT_AHEAD_RAD: f64 = 0.2;
/// Something big that reaches into a line, or into where the nose swings onto it, shows in a direction this near.
const NEAR_WAY_RAD: f64 = 1.05;
/// Time between looks from engaging the Leap until the ship reports the Leap's speed limit.
const FIRST_LOOK: Duration = Duration::from_millis(200);
const COAST_LOOK: Duration = Duration::from_secs(1);
/// Longest time between looks while the Leap is held.
const HOLD_LOOK_S: f64 = 2.0;
/// A release due within this time is waited for in place, because a late look at 7 km/s overshoots.
const RELEASE_HORIZON_S: f64 = 2.5;
/// Time for a release to take effect: 0.10 to 0.16 s over six Leaps of the live ship with one
/// online Leap module.
pub const RELEASE_DELAY_S: f64 = ghost_world::leap::DEFAULT_LEAP_RELEASE_DELAY_S;
/// Extra release delay (s) per additional online Leap module beyond the first (merged multi-section
/// ships step through each online Leap sequentially on release).
pub const EXTRA_LEAP_RELEASE_S: f64 = ghost_world::leap::EXTRA_LEAP_RELEASE_S;
/// A Leap that still runs so long after its release should have taken effect is let go of again: the order was lost. The
/// slowest release so far took 2.5 s.
const RELEASE_LOST_S: f64 = 3.0;
/// A push shorter than this is timed from that answer. For up to a second the ship still reports its sublight limit, so
/// looks would end it too late.
const SHORT_PUSH_S: f64 = 1.5;
/// How far a Leap leads aside of something in its way at the least, so that the next one has the way free.
const LEAST_ASIDE_M: f64 = 12_000.0;
/// Allowed on top where a late release must not bring the ship closer than planned.
pub(crate) const RELEASE_SPARE_S: f64 = 0.19;
/// From letting go of a Leap until the one back starts, at the least. The turn takes nearly all of it, and turns from 160
/// degrees on took 4.5 to 5.4 s.
const TURN_BACK_S: f64 = 4.5;
/// The ship brakes only when that saves this much, because some turns take 1 s longer.
const BRAKE_PAYS_S: f64 = 2.0;
/// How many other lines past its target a leg tries when something stands in its way.
const OTHER_LINES: u32 = 3;
/// How far beside the last one such a line has to pass what stands there. The pieces of a rock field are some 300 m wide
/// to each side.
const LINES_APART_M: f64 = 300.0;
/// A ship whose speed or speed limit is lower than this after `STALLED_LOOKS` is not leaping.
pub const LEAPING_MPS: f64 = gmind_spec::helm::LEAPING_MPS;
const STALLED_LOOKS: u32 = 10;
/// Slow enough for guided flight to take over, or for a cast to be plotted. At 7 km/s the coast down takes about 13 s.
pub const COASTED_MPS: f64 = 200.0;
pub const AT_REST_MPS: f64 = 20.0;
const COAST_LOOKS: usize = 40;
/// Coasting time constant used when the ship's mass cannot be read. High is early, which is safe.
const FALLBACK_TAU_S: f64 = 4.0;

/// A second Leap, back against the motion.
#[derive(Debug, Clone, Copy)]
struct Brake {
    /// Where the ship would come to rest without it, which is past the target.
    rest: Vec3,
    leap_mps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Turn,
    Hold,
    Coast,
}

/// Baseline release delay (s) estimated from how many Leap engines are online.
pub fn estimate_release_delay_s(online_leaps: usize) -> f64 {
    ghost_world::leap::estimate_leap_release_delay_s(online_leaps)
}

/// Effective release delay (s) for the current ship: uses the measured delay from the ship's
/// `Kept` record when available, otherwise estimates from the number of online Leap modules.
pub fn leap_release_delay_s(client: &mut impl GhostClient, ship_ball_id: Option<&str>) -> f64 {
    let Some(kept) = client.kept() else {
        return RELEASE_DELAY_S;
    };
    let matches_ship = |id: &str| ship_ball_id.is_none_or(|want| want == id);
    if let Some((ref id, measured)) = kept.leap_release_s
        && matches_ship(id)
        && measured.is_finite()
        && measured > 0.0
    {
        drop(kept);
        return measured.clamp(RELEASE_DELAY_S, release_lost_s(client, ship_ball_id));
    }
    drop(kept);
    expected_release_s(client, ship_ball_id)
}

/// The release delay (s) to expect from how many Leap modules the ship has online, without what was measured.
fn expected_release_s(client: &mut impl GhostClient, ship_ball_id: Option<&str>) -> f64 {
    let online_leaps = client.kept().and_then(|kept| {
        let (id, ids) = kept.online_leaps.as_ref()?;
        ship_ball_id.is_none_or(|want| want == id).then_some(ids.len())
    });
    estimate_release_delay_s(online_leaps.unwrap_or(1))
}

/// The time (s) after which a release that shows no effect counts as lost. No delay or answer is stored as longer than that,
/// so one that goes wrong does not make the next Leaps longer or forbid the short ones.
fn release_lost_s(client: &mut impl GhostClient, ship_ball_id: Option<&str>) -> f64 {
    expected_release_s(client, ship_ball_id) + RELEASE_LOST_S
}

/// How long the game took to answer the ship's last release of a Leap, and at least the usual delay. A Leap may push on for
/// that long.
pub fn leap_reply_delay_s(client: &mut impl GhostClient, ship_ball_id: Option<&str>) -> f64 {
    let most_s = release_lost_s(client, ship_ball_id);
    client
        .kept()
        .and_then(|kept| kept.leap_reply_s.clone())
        .filter(|(id, reply_s)| ship_ball_id.is_none_or(|want| want == id) && reply_s.is_finite() && *reply_s > 0.0)
        .map_or(RELEASE_DELAY_S, |(_, reply_s)| reply_s.clamp(RELEASE_DELAY_S, most_s))
}

/// Shortest effective Leap push duration (s) given `release_delay_s`.
pub fn leap_min_push_s(release_delay_s: f64) -> f64 {
    ghost_world::leap::leap_min_push_s(release_delay_s)
}

/// Distance (m) that the shortest possible Leap push + coast carries the ship from rest.
/// Because exponential coasting cancels `tau_s`, push + full coast equals `leap_mps * min_push_s`.
pub fn leap_shortest_push_m(leap_mps: f64, release_delay_s: f64) -> f64 {
    ghost_world::leap::leap_shortest_push_m(leap_mps, release_delay_s)
}

/// Extracts module IDs explicitly linked to `source_id` from a `list_module_links` reply.
pub(crate) fn linked_target_ids(links_val: &Value, source_id: u64) -> Vec<u64> {
    let mut linked = Vec::new();
    let entries = links_val["modules"]
        .as_array()
        .or_else(|| links_val["links"].as_array())
        .or_else(|| links_val.as_array());
    for entry in entries.into_iter().flatten() {
        let role_linked = ["role", "link_mode", "state", "status"]
            .into_iter()
            .any(|k| entry[k].as_str().is_some_and(|v| v.eq_ignore_ascii_case("linked")));
        if let Some(mid) = entry["module_id"].as_u64()
            && role_linked
            && mid != source_id
            && !linked.contains(&mid)
        {
            linked.push(mid);
        }
        if entry["module_id"].as_u64() == Some(source_id)
            && let Some(ports) = entry["ports"].as_array()
        {
            for port in ports {
                for key in ["linked", "modules", "targets"] {
                    for item in port[key].as_array().into_iter().flatten() {
                        let mid = item
                            .as_u64()
                            .or_else(|| item["module_id"].as_u64())
                            .or_else(|| item["target_id"].as_u64());
                        if let Some(mid) = mid
                            && mid != source_id
                            && !linked.contains(&mid)
                        {
                            linked.push(mid);
                        }
                    }
                }
            }
        }
        if let (Some(src), Some(dst)) = (entry["source_id"].as_u64(), entry["target_id"].as_u64()) {
            let other = if src == source_id {
                Some(dst)
            } else if dst == source_id {
                Some(src)
            } else {
                None
            };
            if let Some(mid) = other
                && mid != source_id
                && !linked.contains(&mid)
            {
                linked.push(mid);
            }
        }
    }
    linked
}

/// Result of [`trim_extra_online_leaps`].
#[derive(Debug, Clone, PartialEq)]
pub struct TrimmedLeaps {
    /// Resulting count of online Leap engines after trimming.
    pub remaining: usize,
    /// Online Leap module ID to activate when trimming identified a preferred/linked Leap.
    pub leap_id: Option<Value>,
    /// Number of spare online Leap engines switched offline in this call.
    pub offlined: usize,
}

/// Picks an online Leap module ID for immediate use (escapes and combat drills) with zero RPCs,
/// consulting `Kept::online_leaps` and `Kept::leaps_trimmed`:
/// - When `Kept::online_leaps` is known and non-empty for this ship:
///   1. Returns `Kept::leaps_trimmed`'s preferred ID if it is still among `online_leaps`.
///   2. Otherwise returns `fallback` if its numeric ID is among `online_leaps`.
///   3. Otherwise returns the first ID in `online_leaps` (so a stale cached `fallback` switched
///      off by an earlier trim is never chosen).
/// - When `Kept::online_leaps` is unknown or empty for this ship, returns `fallback` unchanged.
pub fn kept_online_leap_id<C: GhostClient>(
    client: &mut C,
    ship_ball_id: Option<&str>,
    fallback: Option<Value>,
) -> Option<Value> {
    let Some(kept) = client.kept() else {
        return fallback;
    };
    let matches_ship = |id: &str| ship_ball_id.is_none_or(|want| want == id);
    let Some((ship_id, online_ids)) = kept
        .online_leaps
        .as_ref()
        .filter(|(id, ids)| matches_ship(id) && !ids.is_empty())
    else {
        return fallback;
    };
    if let Some((_, _, Some(pref), _)) = kept
        .leaps_trimmed
        .as_ref()
        .filter(|(id, _, _, _)| id == ship_id)
        && online_ids.contains(pref)
    {
        return Some(Value::from(*pref));
    }
    if let Some(ref fb) = fallback
        && fb.as_u64().is_some_and(|id| online_ids.contains(&id))
    {
        return fallback;
    }
    Some(Value::from(online_ids[0]))
}

/// Before choosing which Leap module to activate on a merged multi-section ship with multiple online
/// Leap engines, leaves online only the Leaps explicitly linked to an online Leap Booster (or the
/// first online Leap when no boosters are online) and switches unlinked spare Leaps offline (when
/// `"ship"` scope is permitted).
///
/// Does nothing (zero extra RPCs) when `<= 1` Leap is online or when this `(ship, online_leaps)`
/// set was already checked, and fails safe (leaves all Leaps online and logs the reason) if
/// boosters are online but no explicit links are reported. Returns [`TrimmedLeaps`] including the
/// online Leap ID to activate so callers never activate a module that was just switched offline.
pub async fn trim_extra_online_leaps<C: GhostClient>(
    client: &mut C,
    ship_ball_id: Option<&str>,
    options: &RunOptions,
) -> TrimmedLeaps {
    let matches_ship = |id: &str| ship_ball_id.is_none_or(|want| want == id);
    let (cached_ship_id, cached_ids, cached_trim) = match client.kept() {
        Some(kept) => {
            let online = kept
                .online_leaps
                .as_ref()
                .filter(|(id, _)| matches_ship(id))
                .cloned();
            let trimmed = kept
                .leaps_trimmed
                .as_ref()
                .filter(|(id, _, _, _)| matches_ship(id))
                .cloned();
            (
                online.as_ref().map(|(id, _)| id.clone()),
                online.map(|(_, ids)| ids),
                trimmed,
            )
        }
        None => (None, None, None),
    };
    let want_keep = options.max_online_leaps.unwrap_or(1).max(1);
    let cached_count = cached_ids.as_ref().map(Vec::len);
    if let Some(ref ids) = cached_ids {
        if ids.len() <= want_keep {
            return TrimmedLeaps {
                remaining: ids.len(),
                leap_id: ids.first().copied().map(Value::from),
                offlined: 0,
            };
        }
        if let Some((_, ref trimmed_ids, keep_id, trimmed_want)) = cached_trim
            && trimmed_ids == ids
            && trimmed_want <= want_keep
        {
            return TrimmedLeaps {
                remaining: ids.len(),
                leap_id: keep_id.filter(|k| ids.contains(k)).map(Value::from),
                offlined: 0,
            };
        }
    }
    let can_switch = options.allowed_scopes.is_empty()
        || options.allowed_scopes.iter().any(|s| s == "ship");
    if !can_switch {
        return TrimmedLeaps {
            remaining: cached_count.unwrap_or(1),
            leap_id: None,
            offlined: 0,
        };
    }
    let Ok(modules_val) = client.call("list_modules", json!({})).await else {
        return TrimmedLeaps {
            remaining: cached_count.unwrap_or(1),
            leap_id: None,
            offlined: 0,
        };
    };
    let root = modules_val.get("result").unwrap_or(&modules_val);
    let Some(arr) = root.get("modules").and_then(Value::as_array) else {
        return TrimmedLeaps {
            remaining: cached_count.unwrap_or(1),
            leap_id: None,
            offlined: 0,
        };
    };
    let mut online_leaps: Vec<u64> = Vec::new();
    let mut online_boosters: HashSet<u64> = HashSet::new();
    for m in arr {
        if m["online"].as_bool() != Some(true) {
            continue;
        }
        let ty = m["type_name"].as_str().or_else(|| m["name"].as_str()).unwrap_or("");
        let Some(mid) = m["module_id"].as_u64() else {
            continue;
        };
        if ghost_world::wire::is_leap_engine_name(ty) {
            online_leaps.push(mid);
        } else if ghost_world::wire::is_leap_booster_name(ty) {
            online_boosters.insert(mid);
        }
    }
    let effective_ship_id = ship_ball_id.map(str::to_owned).or(cached_ship_id);
    let online_booster_ids: Vec<u64> = online_boosters.iter().copied().collect();
    if let Some(mut kept) = client.kept() {
        kept.note_leap_fit(
            effective_ship_id.as_deref(),
            &online_leaps,
            &online_booster_ids,
        );
    }
    let record_trim = |client: &mut C, remaining_ids: Vec<u64>, keep_id: Option<u64>, cleared_release: bool| {
        if let Some(mut kept) = client.kept() {
            if let Some(ref id) = effective_ship_id {
                kept.online_leaps = Some((id.clone(), remaining_ids.clone()));
                kept.leaps_trimmed = Some((id.clone(), remaining_ids, keep_id, want_keep));
            }
            if cleared_release {
                kept.leap_release_s = None;
            }
        }
    };
    if online_leaps.len() <= want_keep {
        let keep_id = online_leaps.first().copied();
        let remaining = online_leaps.len();
        record_trim(client, online_leaps, keep_id, false);
        return TrimmedLeaps { remaining, leap_id: keep_id.map(Value::from), offlined: 0 };
    }
    let mut keep_leaps: Vec<u64> = Vec::new();
    if online_boosters.is_empty() {
        // Without any online Leap Boosters, every online Leap is equivalent; keep only the first
        // `want_keep` so spare Leaps do not add release delay or extra capacitor drain.
        keep_leaps.extend(online_leaps.iter().copied().take(want_keep));
    } else {
        for &leap_id in &online_leaps {
            if let Ok(links_val) = client
                .call("list_module_links", json!({"source_id": leap_id}))
                .await
                && linked_target_ids(&links_val, leap_id)
                    .iter()
                    .any(|tid| online_boosters.contains(tid))
            {
                keep_leaps.push(leap_id);
            }
        }
        if keep_leaps.is_empty() {
            let remaining = online_leaps.len();
            record_trim(client, online_leaps, None, false);
            options.log_decision(
                "trim_extra_leaps",
                json!({
                    "before": remaining,
                    "after": remaining,
                    "reason": "no_booster_links_reported",
                }),
            );
            return TrimmedLeaps {
                remaining,
                leap_id: None,
                offlined: 0,
            };
        }
        if keep_leaps.len() < want_keep {
            for &leap_id in &online_leaps {
                if keep_leaps.len() >= want_keep {
                    break;
                }
                if !keep_leaps.contains(&leap_id) {
                    keep_leaps.push(leap_id);
                }
            }
        }
    }
    let mut offlined: Vec<u64> = Vec::new();
    let mut failed: Vec<u64> = Vec::new();
    for &leap_id in &online_leaps {
        if !keep_leaps.contains(&leap_id) {
            if client
                .call("set_module_online", json!({"module_id": leap_id, "online": false}))
                .await
                .is_ok()
            {
                offlined.push(leap_id);
            } else {
                failed.push(leap_id);
            }
        }
    }
    let remaining_ids: Vec<u64> = online_leaps
        .iter()
        .copied()
        .filter(|id| !offlined.contains(id))
        .collect();
    let remaining = remaining_ids.len();
    let preferred_id = keep_leaps.first().copied();
    record_trim(client, remaining_ids, preferred_id, !offlined.is_empty());
    if !offlined.is_empty() || !failed.is_empty() {
        options.log_decision(
            "trim_extra_leaps",
            json!({
                "before": online_leaps.len(),
                "after": remaining,
                "kept": keep_leaps,
                "offlined": offlined,
                "failed": failed,
            }),
        );
    }
    TrimmedLeaps {
        remaining,
        leap_id: preferred_id.map(Value::from),
        offlined: offlined.len(),
    }
}

/// How slowly the ship loses speed when it coasts, in seconds.
pub async fn coast_tau_s(client: &mut impl GhostClient) -> f64 {
    tau_s(&client.call("get_ship_stats", json!({})).await.unwrap_or_default())
}

/// The same from an answer to `get_ship_stats`.
pub fn tau_s(stats: &Value) -> f64 {
    LeapShipParams::from_ship_stats_json(stats, 0.0, true, 1).map_or(FALLBACK_TAU_S, |ship| ship.tau_s())
}

/// Which of the 26 directions around the ship are free, and what the game shows in the others.
pub struct Around {
    pub free: Vec<Vec3>,
    pub blocked: Vec<(Vec3, Value)>,
}

/// Looks for what stands within `distance_m` of the ship at the default `LANE_M` width.
pub async fn look_around(client: &mut impl GhostClient, distance_m: f64) -> Result<Around> {
    look_around_width(client, distance_m, LANE_M).await
}

/// Extracts `Around` from a `look_around` reply JSON.
fn parse_around(around: &Value) -> Around {
    let looks = around["looks"].as_array().into_iter().flatten();
    let looks = looks.filter_map(|look| Some((parse_vec3(&look["direction"])?, look.clone())));
    let (free, blocked): (Vec<_>, Vec<_>) = looks.partition(|(_, look)| look["distance"].is_null());
    Around { free: free.into_iter().map(|(way, _)| way).collect(), blocked }
}

/// Looks for what stands within `distance_m` of the ship using corridor half-width `width_m`.
pub async fn look_around_width(
    client: &mut impl GhostClient,
    distance_m: f64,
    width_m: f64,
) -> Result<Around> {
    let reach = distance_m.clamp(100.0, LONGEST_LOOK_M);
    let args = json!({"directions": "all", "reach": reach, "width": width_m});
    let around = client.call("look_around", args).await?;
    Ok(parse_around(&around))
}

/// Extracts the label of a collision object within `max_gap_m` of the ship (including `gap <= 0`,
/// touching or inside a structure) from a `list_collision_objects` reply, along with whether every
/// such nearby object is a giant hollow bounding sphere (`radius >= HOLLOW_FROM_M`) where
/// `gap <= 0` can occur kilometres outside the actual walls.
fn parse_nearby_collision_object(listed: &Value, max_gap_m: f64) -> Option<(String, bool)> {
    let mut giant_hollow: Option<String> = None;
    for obj in listed["objects"].as_array().into_iter().flatten() {
        let gap = obj["gap"].as_f64();
        if gap.is_some_and(|g| g.is_finite() && g <= max_gap_m) {
            let name = obj["type_name"]
                .as_str()
                .or_else(|| obj["name"].as_str())
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("structure")
                .to_owned();
            let is_giant_hollow = obj["radius"]
                .as_f64()
                .is_some_and(|r| r.is_finite() && r >= ghost_world::safety_filter::HOLLOW_FROM_M);
            if !is_giant_hollow {
                return Some((name, false));
            }
            giant_hollow.get_or_insert(name);
        }
    }
    giant_hollow.map(|name| (name, true))
}

/// Queries `list_collision_objects` within 500 m when `look_around` returns 0 hits so blank looks
/// while touching or beside a structure are detected without adding RPCs when obstacles are seen.
async fn nearby_collision_object_within(
    client: &mut impl GhostClient,
    max_gap_m: f64,
) -> Option<(String, bool)> {
    let listed = client
        .call("list_collision_objects", json!({"reach": 500.0}))
        .await
        .ok()?;
    parse_nearby_collision_object(&listed, max_gap_m)
}

/// The most looks that go into one batch.
pub const LOOKS_AT_ONCE: usize = 8;

/// Which of these objects, up to `LOOKS_AT_ONCE`, the ship cannot fly straight to, as far as the game looks and tells.
/// An object blocked only by `ignore` (such as a wreck just looted that is about to vanish) is not counted as shut off.
pub async fn shut_off(
    client: &mut impl GhostClient,
    ids: Vec<String>,
    ignore: Option<&str>,
) -> HashSet<String> {
    if ids.is_empty() {
        return HashSet::new();
    }
    let look = |id: &String| ("look_around", json!({"reach": LONGEST_LOOK_M, "width": LANE_M, "ball_id": id}));
    let looks: Vec<_> = ids.iter().map(look).collect();
    let told = client.call_batch(&looks).await.unwrap_or_default();
    let is_shut = |around: Result<Value>| {
        let around = around.unwrap_or_default();
        let mut looks = around["looks"].as_array().into_iter().flatten();
        looks.any(|look| {
            look["name"] == "toward"
                && look["clear"] == false
                && ignore.is_none_or(|skip| parse_id_string(&look["ball_id"]).as_deref() != Some(skip))
        })
    };
    ids.into_iter().zip(told).filter_map(|(id, around)| is_shut(around).then_some(id)).collect()
}

/// How far along its `way` a ship at `from` comes into `reach`, when that way also ends in there. It is infinite when the
/// way ends outside, and not above zero when the ship is there already.
fn way_into(reach: &Sphere, from: Vec3, way: Vec3) -> f64 {
    let there = sub(reach.center, from);
    if norm(sub(there, way)) > reach.radius {
        return f64::INFINITY;
    }
    let level_m = normalize(way).map_or(0.0, |line| dot(there, line));
    let aside_2 = dot(there, there) - level_m.powi(2);
    level_m - (reach.radius.powi(2) - aside_2).max(0.0).sqrt()
}

/// Where a leg stands after a look.
#[derive(Debug)]
pub enum LegState {
    /// Turning or leaping. Look again after this long.
    Flying(Duration),
    /// Released and slowing down. Look again after this long.
    Coasting(Duration),
    /// On its line, with the way free, and [held](LeapLeg::is_held) there.
    Ready,
    /// Coasted down, or the nose never came onto the line.
    Over,
    /// The game did not engage the Leap. The guided flight is still under way.
    Refused(anyhow::Error),
}

/// Where to aim from `here` for the next line past `center` after the one to `aim`: first past the opposite side,
/// then past one between the two, and then opposite to that. `None` when `tried` others have been all of them.
fn next_line(here: Vec3, center: Vec3, aim: Vec3, tried: u32) -> Option<Vec3> {
    let line = normalize(sub(center, here))?;
    let level = scale(line, dot(sub(aim, center), line));
    let beside = sub(sub(aim, center), level);
    let other = if tried == 1 { cross(line, beside) } else { scale(beside, -1.0) };
    (tried < OTHER_LINES).then(|| add(center, add(level, other)))
}

/// A Leap toward a point the caller has just sent the ship to with `fly_to`, advanced one look at a
/// time so that the caller's own checks run in between.
#[derive(Debug)]
pub struct LeapLeg {
    module_id: Value,
    target: Vec3,
    gap_m: f64,
    stop_short_m: f64,
    /// In here the leg is over once the Leap is let go, however fast the ship still coasts, provided that it also comes
    /// to rest in here.
    reach: Option<Sphere>,
    /// The object beside which the leg goes.
    beside: Option<String>,
    spare_s: f64,
    /// The leg only opens range.
    is_away: bool,
    /// It engages while the nose still turns onto the line.
    swings_in: bool,
    /// It does not engage before the caller takes this back, but turns onto its line until then.
    pub is_held: bool,
    /// How many other lines past its target it has turned to.
    lines_tried: u32,
    /// Where a ship that still coasted when the leg began would come to rest. A Leap moves that place along the nose,
    /// wherever the ship is, so the line to `target` begins there.
    rests: Option<Vec3>,
    /// How fast the ship leaps, where that is known before.
    leap_mps: Option<f64>,
    /// Set from when the ship lets go of its first Leap to brake with another.
    brake: Option<Brake>,
    /// What stood in the way when the leg had to end elsewhere, and whether it flies aside of that.
    pub met: Option<String>,
    pub flies_aside: bool,
    /// Whether `look_around` / `look_ahead` also guard `OVERSHOOT_GUARD_M` past `target` so a
    /// `LeapLeg::into` point Leap stops short before a wall directly behind the target.
    guard_rear_wall: bool,
    /// The way was seen to be free up to this far from `target`, or beyond it when this is negative.
    unseen_m: f64,
    /// How far beyond `target` the next thing stands that a ship could run into while it turns round to brake.
    behind_m: f64,
    pub tau_s: f64,
    /// How many times the ship's inertia the stats gave.
    inertia_times: f64,
    /// When the Leap was ordered, where, and at what speed.
    start: Option<(Instant, Vec3, f64)>,
    /// When the ship let go of the first Leap.
    let_go: Option<Instant>,
    /// Expected release delay (s) from calling `release()` until `max_speed` drops below leaping.
    release_delay_s: f64,
    /// Sublight `max_speed` (m/s) observed in `Phase::Turn` before engaging the Leap so fast
    /// sublight hulls (e.g. > 500 m/s) are not mistaken for still-leaping in `Phase::Coast`.
    sublight_max_mps: f64,
    /// When `release()` was called for this leg, and the last elapsed time (s) `max_speed` was still
    /// at leaping speed so `Phase::Coast` can measure the real release delay.
    release_ordered_at: Option<Instant>,
    /// When the Leap was last told to end, whether or not that is being measured.
    last_release: Option<Instant>,
    /// True after `Phase::Coast` has observed `max_speed` drop below Leap speed since the last release.
    release_saw_low: bool,
    /// True once a release was resent immediately because `max_speed` rose back to Leap speed after dipping low.
    release_resent_after_low: bool,
    release_last_leaping_s: Option<f64>,
    /// Elapsed time (s) of the `deactivate_module` RPC itself inside `release()`.
    release_reply_s: Option<f64>,
    /// True once `leap_mps` has been directly observed from `max_speed` (or `Kept::leap`), rather
    /// than estimated from fitted booster count.
    leap_mps_measured: bool,
    /// Snapshot captured when `push_for` begins `(activate_started, start_rest_pos, start_forward)`.
    push_start: Option<(Instant, Vec3, Vec3)>,
    /// `(total_push_s, release_reply_s)` captured when `push_for`'s `deactivate_module` completes.
    push_reply_s: Option<(f64, f64)>,
    phase: Phase,
    looks: u32,
    held: Patience,
    patience: Patience,
    turn: Trend,
    /// How near to its line the nose has come, when the turn was last given more time for it.
    nearest_rad: f64,
    /// The heading at the last look.
    nose: Option<(Instant, Vec3)>,
    /// The flight that turns the ship was ordered a second time.
    sent_again: bool,
    /// When the first Leap engaged.
    engaged: Option<Instant>,
    /// When the coasting ship was seen to have come to the end of the leg, and how fast it still was.
    pub ended: Option<(Instant, f64)>,
    /// From the start of the turn until the ship has coasted down.
    _under_way: Option<NeedsAnswers>,
    log: Option<LogSink>,
}

impl LeapLeg {
    /// A leg that ends `gap_m` plus 1.5 km (and at least 2 km) short of `target`.
    pub async fn toward(
        client: &mut impl GhostClient,
        module_id: Value,
        target: Vec3,
        gap_m: f64,
        options: &RunOptions,
    ) -> Self {
        let tau_s = coast_tau_s(client).await;
        Self {
            module_id,
            target,
            gap_m,
            stop_short_m: Self::stops_short_m(gap_m),
            reach: None,
            beside: None,
            spare_s: RELEASE_SPARE_S,
            is_away: false,
            swings_in: false,
            is_held: false,
            lines_tried: 0,
            rests: None,
            leap_mps: None,
            brake: None,
            met: None,
            flies_aside: false,
            guard_rear_wall: false,
            unseen_m: 0.0,
            behind_m: f64::INFINITY,
            tau_s,
            inertia_times: 1.0,
            start: None,
            let_go: None,
            release_delay_s: RELEASE_DELAY_S,
            sublight_max_mps: 0.0,
            release_ordered_at: None,
            last_release: None,
            release_saw_low: false,
            release_resent_after_low: false,
            release_last_leaping_s: None,
            release_reply_s: None,
            leap_mps_measured: false,
            push_start: None,
            push_reply_s: None,
            phase: Phase::Turn,
            looks: 0,
            held: Patience::new(HELD_LOOKS, SOON),
            patience: Patience::new(TURN_LOOKS, TURN_LOOK),
            turn: Trend::default(),
            nearest_rad: f64::INFINITY,
            nose: None,
            sent_again: false,
            engaged: None,
            ended: None,
            _under_way: NeedsAnswers::new(options.signals.as_ref()),
            log: options.log.clone(),
        }
    }

    /// A leg of a ship that leaps at `leap_mps`, to come to rest at `target` as exactly as releases take effect: mostly
    /// within 1 km along its line. The ship still coasts when it is over, and a guided flight does the rest.
    pub async fn into(
        client: &mut impl GhostClient,
        module_id: Value,
        target: Vec3,
        leap_mps: f64,
        options: &RunOptions,
    ) -> Self {
        let leg = Self::toward(client, module_id, target, 0.0, options).await;
        Self { stop_short_m: 0.0, spare_s: 0.0, leap_mps: Some(leap_mps), ..leg }
    }

    /// Enables the `OVERSHOOT_GUARD_M` rear-wall stop check for point Leaps (`LeapLeg::into`).
    pub fn with_rear_wall_guard(mut self) -> Self {
        self.guard_rear_wall = true;
        self
    }

    /// Sets the ship's known Leap speed (m/s) so short holds can release immediately via `push_for`.
    pub fn with_leap_speed(mut self, leap_mps: f64) -> Self {
        if leap_mps.is_finite() && leap_mps >= LEAPING_MPS {
            self.leap_mps = Some(leap_mps);
        }
        self
    }

    fn push_beside_s(&self) -> f64 {
        leap_min_push_s(self.release_delay_s)
    }

    /// Ends the leg as soon as the coasting ship comes into `reach` and will rest inside it.
    pub fn with_reach(mut self, reach: Sphere) -> Self {
        self.reach = Some(reach);
        self
    }

    /// A leg that comes to rest at `target`, as exactly as releases take effect. A late one runs on along the
    /// line, so the line has to pass beside whatever is there. The leg is over before that when the coasting ship
    /// comes into `reach`. A ship brakes only `beside` an object, which has to show in its looks.
    pub async fn resting(
        client: &mut impl GhostClient,
        module_id: Value,
        target: Vec3,
        reach: Sphere,
        beside: Option<String>,
        options: &RunOptions,
    ) -> Self {
        Self {
            stop_short_m: 0.0,
            reach: Some(reach),
            beside,
            spare_s: 0.0,
            ..Self::toward(client, module_id, target, 0.0, options).await
        }
    }

    /// A leg that opens range: it engages while the nose still turns toward `target`, and flies as far as that is.
    pub async fn away(
        client: &mut impl GhostClient,
        module_id: Value,
        target: Vec3,
        options: &RunOptions,
    ) -> Self {
        Self {
            is_away: true,
            swings_in: true,
            ..Self::toward(client, module_id, target, 0.0, options).await
        }
    }

    /// Whether the Leap engaged at any time during this leg.
    pub fn engaged(&self) -> bool {
        self.engaged.is_some()
    }

    /// When the Leap of this leg first engaged.
    pub fn engaged_at(&self) -> Option<Instant> {
        self.engaged
    }

    /// How far before its target a leg [toward](Self::toward) it ends.
    pub fn stops_short_m(gap_m: f64) -> f64 {
        (gap_m + 1_500.0).max(SHORTEST_STOP_M)
    }

    /// Whether the Leap ended early because an obstacle stood in its path (`leap_ends_elsewhere`).
    pub fn blocked(&self) -> bool {
        self.met.is_some()
    }

    /// Where the ship was when this Leap was ordered, if started.
    pub fn start_pos(&self) -> Option<Vec3> {
        self.start.map(|(_, pos, _)| pos)
    }

    /// The destination this Leap leg aims at.
    pub fn target_pos(&self) -> Vec3 {
        self.target
    }

    /// Whether a leg that was to end at its target ends short of it, because something stands close behind that.
    pub fn stops_before_rear_wall(&self) -> bool {
        self.guard_rear_wall && self.stop_short_m > 0.0 && self.stop_short_m <= SHORTEST_STOP_M
    }

    /// Whether the leg goes to where it was meant to pass.
    pub fn passes(&self) -> bool {
        self.reach.is_some()
    }

    /// The leg ends `left_m` from where it was meant to, because of what it `met` or because the game ended it. From there
    /// the next one goes on, so the ship need not come to rest first.
    fn ends_elsewhere(&mut self, reason: &str, left_m: f64, met: &Value) {
        (self.reach, self.spare_s) = (None, RELEASE_SPARE_S);
        let (what, after_m) = (&met["type_name"], met["distance"].as_f64().map(f64::round));
        // The game has no name for some of what it draws.
        let name = what.as_str().filter(|name| !name.is_empty()).unwrap_or("something");
        self.met = after_m.map(|_| name.to_owned());
        if let Some(ref sink) = self.log {
            let why = json!({"reason": reason, "left_m": left_m.round(), "met": what, "met_after_m": after_m});
            sink.write("decision", "leap_ends_elsewhere", why);
        }
    }

    /// Records how the ship comes by the place that the leg was meant to pass. When a Leap back has not brought it into
    /// reach, the next leg passes there again.
    fn ends_beside(&mut self, position: Vec3, speed: f64) {
        let Some(ref reach) = self.reach else { return };
        let (from_m, brakes) = (norm(sub(reach.center, position)), self.brake.is_some());
        if from_m > reach.radius {
            if brakes {
                self.ends_elsewhere("the Leap back did not bring the ship into reach", from_m, &Value::Null);
            }
        } else if let Some(ref sink) = self.log {
            let after_s = self.let_go.map(|let_go| let_go.elapsed().as_secs_f64());
            let (from_m, speed_mps) = (from_m.round(), speed.round());
            let how = json!({"from_m": from_m, "speed_mps": speed_mps, "after_s": after_s, "brakes": brakes});
            sink.write("decision", "leap_comes_into_reach", how);
        }
    }

    /// Reads the ship once and does what is due: engage, release, or nothing. Looks come as close as 0.1 s, so each
    /// asks only for what it needs, and for that the game counts a batch as one request more than it has calls.
    pub async fn look(&mut self, client: &mut impl GhostClient) -> Result<LegState> {
        let read_at = Instant::now();
        let (ship, input) = match self.phase {
            Phase::Turn => {
                let input = client.call("get_flight_input", json!({})).await?;
                // The game takes no order while it holds the ship, as it does for some seconds after a
                // landing, and nothing tells when it lets go.
                if input["suppressed"] == true {
                    return Ok(if self.held.lasts(SOON) { LegState::Flying(SOON) } else { LegState::Over });
                }
                (client.call("get_ship_state", json!({})).await?, input)
            }
            Phase::Hold => {
                let both = [("get_ship_state", json!({})), ("get_flight_input", json!({}))];
                let mut replies = client.call_batch(&both).await?.into_iter();
                let mut reply = || replies.next().context("missing flight reading")?;
                (reply()?, reply()?)
            }
            Phase::Coast => (client.call("get_ship_state", json!({})).await?, Value::Null),
        };
        let position = parse_vec3(&ship["position"]).context("ship position unavailable")?;
        let heading = || parse_vec3(&input["forward"]).context("ship heading unavailable");
        let speed = ship["speed"].as_f64().unwrap_or(0.0);
        let to_target = sub(self.target, position);
        let way_m = norm(to_target);
        self.looks += 1;

        match self.phase {
            Phase::Turn => {
                let forward = heading()?;
                let starts_at_speed =
                    self.looks == 1 && speed > COASTED_MPS && self.brake.is_none() && !self.is_away;
                if starts_at_speed || self.rests.is_some() {
                    let velocity = parse_vec3(&ship["velocity"]).unwrap_or_default();
                    let left_m = norm(sub(to_target, scale(velocity, self.tau_s))) - self.stop_short_m;
                    if starts_at_speed && left_m < COASTS_THERE_M {
                        self.enter(Phase::Coast);
                        return Ok(LegState::Coasting(coast_due(speed, COASTED_MPS, self.tau_s, COAST_LOOK)));
                    }
                    // Its nose has to point from where the ship would come to rest to the target.
                    let rests = self.rests_facing_target(position, velocity);
                    let line = |from: Vec3| normalize(sub(self.target, from)).unwrap_or(forward);
                    let moved = |from: Vec3| dot(line(from), line(rests)).clamp(-1.0, 1.0).acos();
                    if self.rests.is_none_or(|before| moved(before) > ON_LINE_RAD / 2.0) {
                        self.rests = Some(rests);
                        self.order_turn(client, false).await?;
                    }
                }
                let from = self.rests.unwrap_or(position);
                let to_target =
                    if self.brake.is_some() { sub(self.turns_to(), position) } else { sub(self.target, from) };
                let line = normalize(to_target).unwrap_or(scale(forward, -1.0));
                let off_line = |way: Vec3| dot(line, way).clamp(-1.0, 1.0).acos();
                let off = off_line(forward);
                let last_look = self.nose.replace((read_at, forward));
                // How far off the line the nose would swing if the Leap engaged now.
                let swing = last_look.map(|(at, before)| {
                    scale(sub(forward, before), SWING_S / (read_at - at).as_secs_f64().max(0.01))
                });
                let swings_off = swing.and_then(|swing| normalize(add(forward, swing))).map_or(off, off_line);
                let (is_ready, near_rad) = if self.swings_in {
                    (swings_off <= AWAY_RAD, NEAR_WAY_RAD)
                } else {
                    (swing.is_some() && off.max(swings_off) <= ON_LINE_RAD, STRAIGHT_AHEAD_RAD)
                };
                // Whoever only opens range does not even turn to a line with something near it. A Leap back only slows
                // the ship down, so what stands on its line is not in the way.
                let guard_rear_wall = self.stop_short_m == 0.0 && self.guard_rear_wall;
                let turn_look_reach_m = if guard_rear_wall {
                    way_m + OVERSHOOT_GUARD_M
                } else {
                    way_m - self.stop_short_m
                };
                if (is_ready || (self.swings_in && last_look.is_none()))
                    && self.brake.is_none()
                    && let Ok(mut around) = look_around(client, turn_look_reach_m).await
                {
                    // A wide look that touches geometry from the start can return 0/26 hits (a
                    // blank look). When a collision object is within `LANE_M` (including `gap <= 0`),
                    // re-probe with a thin ray (`width: 0.0`). If still blank, never treat the way
                    // as free; if thin rays reveal walls, only straight-ahead hits block the Leap.
                    if around.blocked.is_empty()
                        && let Some((near_obj, is_giant_hollow)) =
                            nearby_collision_object_within(client, LANE_M).await
                    {
                        match look_around_width(client, turn_look_reach_m, 0.0).await {
                            Ok(thin) if !thin.blocked.is_empty() => around = thin,
                            Ok(thin) if is_giant_hollow && !thin.free.is_empty() => around = thin,
                            _ => {
                                self.order_turn(client, true).await?;
                                return Ok(LegState::Refused(anyhow!(
                                    "blank look_around while beside or touching {near_obj}; Leap way is not clear"
                                )));
                            }
                        }
                    }
                    if let Some((_, met)) = around.blocked.iter().find(|(way, _)| off_line(*way) <= near_rad)
                    {
                        let gain_m = |way: &Vec3| dot(to_target, *way);
                        let goal_m = norm(to_target);
                        let met_m = met["distance"].as_f64().unwrap_or(goal_m);
                        // For `LeapLeg::into` without an explicit `reach` (point Leaps), an
                        // obstacle standing directly behind `target` (within `OVERSHOOT_GUARD_M`)
                        // does not block the approach lane: switch to a conservative stop-short
                        // before the rear wall instead of flying aside or overshooting into it.
                        if guard_rear_wall && met_m >= goal_m {
                            self.stop_short_m =
                                (goal_m - met_m + SHORTEST_STOP_M).max(500.0);
                            self.spare_s = RELEASE_SPARE_S;
                            self.reach = None;
                        } else if let Some(target) = self.other_line(from, met_m) {
                            self.target = target;
                            self.lines_tried += 1;
                        } else {
                            let aside = around.free.into_iter().max_by(|a, b| gain_m(a).total_cmp(&gain_m(b)));
                            let Some(aside) = aside else {
                                self.order_turn(client, true).await?;
                                return Ok(LegState::Refused(anyhow!("something is in the way of the Leap")));
                            };
                            let aside_m = if self.is_away {
                                goal_m
                            } else {
                                // Until what it met stands square to its way, and at least far enough to clear it. When no
                                // free way leads nearer, it goes that far along the one that loses least, to come out from
                                // beside what shuts the others.
                                let gain_m = gain_m(&aside);
                                let abeam_m = if gain_m > self.stop_short_m { met_m * goal_m / gain_m } else { 0.0 };
                                (abeam_m.max(LEAST_ASIDE_M) + self.stop_short_m).min(goal_m)
                            };
                            self.target = add(from, scale(aside, aside_m));
                            let left_m = norm(sub(to_target, scale(aside, aside_m)));
                            self.ends_elsewhere("flies aside of what is in the way", left_m, met);
                            (self.flies_aside, self.swings_in) = (true, false);
                        }
                        (self.patience, self.nearest_rad) = (Patience::new(TURN_LOOKS, TURN_LOOK), f64::INFINITY);
                        self.order_turn(client, false).await?;
                        return Ok(if self.patience.lasts(SOON) { LegState::Flying(SOON) } else { LegState::Over });
                    }
                }
                if !is_ready {
                    // The game ended a flight that was ordered while it held the ship.
                    if input["guided"]["flight"].is_null() && !self.sent_again {
                        self.order_turn(client, false).await?;
                        self.sent_again = true;
                    }
                    if self.brake.is_none() && off < self.nearest_rad - ON_LINE_RAD {
                        (self.patience, self.nearest_rad) = (Patience::new(TURN_LOOKS, TURN_LOOK), off);
                    }
                    let wait = if self.swings_in {
                        self.turn.due(swings_off - AWAY_RAD, TURN_LOOK)
                    } else if off <= ON_LINE_RAD {
                        due_in(0.0, TURN_LOOK)
                    } else {
                        // The game brakes a turn evenly, so the root of the angle runs out at an even pace.
                        self.turn.due(off.sqrt(), TURN_LOOK)
                    };
                    return Ok(if self.patience.lasts(wait) {
                        LegState::Flying(wait)
                    } else if self.brake.is_some() {
                        self.coast_past(client, "the ship does not turn round to brake").await
                    } else {
                        self.fly_there(client).await?;
                        LegState::Over
                    });
                }
                if self.is_held {
                    return Ok(LegState::Ready);
                }
                if self.brake.is_none()
                    && self.sublight_max_mps == 0.0
                    && let Some(ms) = ship["max_speed"]
                        .as_f64()
                        .filter(|v| v.is_finite() && *v > 0.0 && *v < 1_500.0)
                {
                    self.sublight_max_mps = ms;
                }
                let base_delay_s = leap_release_delay_s(client, ship["ball_id"].as_str());
                self.release_delay_s = if self.reach.is_none() {
                    base_delay_s.max(leap_reply_delay_s(client, ship["ball_id"].as_str()))
                } else {
                    base_delay_s
                };
                if let Some(id) = ship["ball_id"].as_str()
                    && let Some((_, kept_mps)) = client
                        .kept()
                        .and_then(|kept| kept.leap.clone())
                        .filter(|(kept_id, mps)| kept_id == id && mps.is_finite() && *mps >= LEAPING_MPS)
                {
                    self.leap_mps = Some(kept_mps);
                    self.leap_mps_measured = true;
                }
                let velocity = parse_vec3(&ship["velocity"]).unwrap_or_default();
                let way = sub(self.target, position);
                let hold_s = |leap_mps| leap_hold_left_s(way, velocity, forward, leap_mps, self.tau_s);
                if let Some(Brake { leap_mps, .. }) = self.brake {
                    let hold_s = hold_s(leap_mps);
                    return Ok(match self.push_for(client, hold_s, position, velocity, forward).await {
                        Ok(state) => state,
                        Err(err) => self.coast_past(client, &format!("the Leap back was refused: {err:#}")).await,
                    });
                }
                let way_short = sub(way, scale(forward, self.stop_short_m));
                let short_hold_s = |leap_mps| leap_hold_left_s(way_short, velocity, forward, leap_mps, self.tau_s);
                let short_cutoff_s = SHORT_PUSH_S.max(self.push_beside_s() + self.spare_s);
                if let Some(hold_s) = self.leap_mps.map(short_hold_s).filter(|hold_s| *hold_s < short_cutoff_s) {
                    return match self.push_for(client, hold_s, position, velocity, forward).await {
                        Ok(state) => Ok(state),
                        Err(err) => {
                            self.fly_there(client).await?;
                            Ok(LegState::Refused(err))
                        }
                    };
                }
                self.unseen_m = (way_m - LONGEST_LOOK_M).max(self.stop_short_m);
                self.start = Some((Instant::now(), position, speed));
                if let Err(err) = client
                    .call("activate_module", json!({"module_id": self.module_id}))
                    .await
                {
                    self.fly_there(client).await?;
                    return Ok(LegState::Refused(err));
                }
                self.engaged.get_or_insert_with(Instant::now);
                self.enter(Phase::Hold);
                Ok(LegState::Flying(FIRST_LOOK))
            }
            Phase::Hold => {
                let forward = heading()?;
                let leap_mps = ship["max_speed"].as_f64().unwrap_or(0.0);
                let starting = self.looks < STALLED_LOOKS;
                // For up to a second after engaging, the ship still reports its sublight limit.
                if leap_mps < LEAPING_MPS && starting {
                    return Ok(LegState::Flying(FIRST_LOOK));
                }
                if leap_mps >= LEAPING_MPS && let (Some(mut kept), Some(id)) = (client.kept(), ship["ball_id"].as_str()) {
                    kept.leap = Some((id.to_owned(), leap_mps));
                    self.leap_mps = Some(leap_mps);
                    self.leap_mps_measured = true;
                }
                let pushing = leap_mps >= LEAPING_MPS && (speed >= LEAPING_MPS || starting);
                let velocity = parse_vec3(&ship["velocity"]).unwrap_or(scale(forward, speed));
                self.check_tau(position, speed, leap_mps);
                let left_s = |leg: &Self, stop_short_m: f64| {
                    let way = sub(to_target, scale(forward, stop_short_m));
                    let hold_s = leap_hold_left_s(way, velocity, forward, leap_mps, leg.tau_s);
                    hold_s - leg.release_delay_s - leg.spare_s - read_at.elapsed().as_secs_f64()
                };
                let brake_s = |leg: &Self| {
                    let left_s = left_s(leg, leg.stop_short_m);
                    leg.brake_s(position, speed, leap_mps, left_s).filter(|_| pushing)
                };
                // A ship that brakes would come to rest beyond its target if it could not Leap back.
                let is_unseen = |leg: &Self| {
                    leg.unseen_m > brake_s(leg).map_or(leg.stop_short_m, |brake_s| -leap_mps * brake_s)
                };
                // What stands beyond the last look around has to show while the ship can still stop before it.
                if is_unseen(self) && left_s(self, self.unseen_m + SHORTEST_STOP_M) < RELEASE_HORIZON_S {
                    let after_s = left_s(self, self.stop_short_m) + brake_s(self).unwrap_or(0.0);
                    let lets_go_mps = self.lets_go_mps(speed, leap_mps, after_s);
                    self.look_ahead(client, norm(to_target), lets_go_mps).await;
                }
                let seen_s = left_s(self, self.unseen_m + SHORTEST_STOP_M);
                let is_unseen = is_unseen(self);
                let near_s = if is_unseen { 2.0 * SOON.as_secs_f64() } else { RELEASE_HORIZON_S };
                let brake_s = brake_s(self).filter(|_| !is_unseen || seen_s > near_s);
                let left_s = left_s(self, self.stop_short_m) + brake_s.unwrap_or(0.0);
                if pushing && left_s > near_s {
                    let due_s = if is_unseen { left_s.min(seen_s.max(near_s)) } else { left_s };
                    return Ok(LegState::Flying(Duration::from_secs_f64((due_s / 2.0).min(HOLD_LOOK_S))));
                }
                if pushing && left_s > 0.0 {
                    wait_out(client, Duration::from_secs_f64(left_s)).await;
                }
                if !pushing {
                    let left = sub(to_target, scale(velocity, self.tau_s));
                    self.ends_elsewhere("the Leap gives no thrust", norm(left), &Value::Null);
                }
                if let Some(brake_s) = brake_s {
                    // The ship would come to rest level with this point, beside it by what it has drifted off its line.
                    let past = add(self.target, scale(forward, leap_mps * brake_s));
                    let rests = add(position, scale(velocity, self.tau_s));
                    let rest = add(rests, scale(forward, dot(sub(past, rests), forward)));
                    return Ok(self.turn_back(client, Brake { rest, leap_mps }).await);
                }
                self.release(client).await;
                if !pushing {
                    // The Leap stopped pushing before our release order (for example, capacitor ran
                    // empty), so Coast cannot measure release delay on this leg.
                    self.release_ordered_at = None;
                }
                Ok(LegState::Coasting(coast_due(speed, COASTED_MPS, self.tau_s, COAST_LOOK)))
            }
            Phase::Coast => {
                let leaping_threshold_mps = (self.sublight_max_mps * 1.5).max(LEAPING_MPS);
                let max_speed = ship["max_speed"].as_f64().unwrap_or(0.0);
                let ordered_s = self.release_ordered_at.map(|at| at.elapsed().as_secs_f64());
                // The leg goes on until the Leap has ended, wherever the ship is or how slow it still moves:
                // one that runs on takes the ship along, and the game takes no flight while it does.
                if max_speed >= leaping_threshold_mps {
                    if let (Some(mut kept), Some(id)) = (client.kept(), ship["ball_id"].as_str()) {
                        kept.leap = Some((id.to_owned(), max_speed));
                        self.leap_mps = Some(max_speed);
                        self.leap_mps_measured = true;
                    }
                    let rose_back = self.release_saw_low && !self.release_resent_after_low;
                    let lost_s = release_lost_s(client, ship["ball_id"].as_str());
                    if rose_back || self.last_release.is_none_or(|at| at.elapsed().as_secs_f64() >= lost_s) {
                        // (how long this one took tells nothing of how long a release takes)
                        (self.release_ordered_at, self.release_reply_s) = (None, None);
                        self.order_release(client).await;
                        if rose_back {
                            self.release_resent_after_low = true;
                        }
                    }
                    self.release_last_leaping_s = self.release_ordered_at.and(ordered_s);
                    return Ok(LegState::Coasting(FIRST_LOOK));
                }
                self.release_saw_low = true;
                if let Some(elapsed_s) = ordered_s {
                    self.release_ordered_at = None;
                    let reply_s = self.release_reply_s.take();
                    if let Some(id) = ship["ball_id"].as_str()
                        && let Some(r) = reply_s.filter(|&r| r.is_finite() && r > 0.0)
                        && let most_s = release_lost_s(client, Some(id))
                        && let Some(mut kept) = client.kept()
                    {
                        if r > RELEASE_DELAY_S + 0.03 {
                            kept.leap_reply_s =
                                Some((id.to_owned(), r.clamp(RELEASE_DELAY_S, most_s)));
                        } else if kept
                            .leap_reply_s
                            .as_ref()
                            .is_some_and(|(kept_id, _)| kept_id == id)
                        {
                            kept.leap_reply_s = None;
                        }
                    }
                    if let Some(last_leaping_s) = self.release_last_leaping_s.take() {
                        let most_s = release_lost_s(client, ship["ball_id"].as_str());
                        let measured_s = ((last_leaping_s + elapsed_s) / 2.0).clamp(RELEASE_DELAY_S, most_s);
                        self.release_delay_s = measured_s;
                        if let (Some(mut kept), Some(id)) = (client.kept(), ship["ball_id"].as_str()) {
                            kept.leap_release_s = Some((id.to_owned(), measured_s));
                        }
                    } else if let Some(id) = ship["ball_id"].as_str() {
                        let cleared = if let Some(mut kept) = client.kept()
                            && kept
                                .leap_release_s
                                .as_ref()
                                .is_some_and(|(kept_id, prev)| kept_id == id && *prev > elapsed_s)
                        {
                            kept.leap_release_s = None;
                            true
                        } else {
                            false
                        };
                        if cleared {
                            self.release_delay_s = leap_release_delay_s(client, Some(id));
                        }
                    }
                    // When a short `push_for` finished before `max_speed` could be read while
                    // leaping, infer the true Leap speed from the observed rest-point displacement
                    // (`dot(rest_now - start_rest, forward) / actual_push_s`) so subsequent Leaps
                    // never repeat an unmeasured fast-Leap overshoot.
                    if !self.leap_mps_measured
                        && let (Some((_, start_rest, start_fwd)), Some((push_s, rep_s))) =
                            (self.push_start.take(), self.push_reply_s.take())
                        && let Some(id) = ship["ball_id"].as_str()
                    {
                        let vel = parse_vec3(&ship["velocity"]).unwrap_or_default();
                        let rest_now = add(position, scale(vel, self.tau_s));
                        let pushed_m = dot(sub(rest_now, start_rest), start_fwd);
                        let extra_post_reply_s = (self.release_delay_s - rep_s).max(0.0);
                        let actual_push_s = push_s + extra_post_reply_s;
                        if pushed_m > 500.0 && actual_push_s >= 0.15 {
                            let implied_mps = pushed_m / actual_push_s;
                            if implied_mps.is_finite() && implied_mps >= LEAPING_MPS {
                                if let Some(mut kept) = client.kept() {
                                    kept.leap = Some((id.to_owned(), implied_mps));
                                }
                                self.leap_mps = Some(implied_mps);
                                self.leap_mps_measured = true;
                            }
                        }
                    } else {
                        self.push_start = None;
                        self.push_reply_s = None;
                    }
                }
                // Below this speed the ship may come within reach at any moment.
                let wait = if speed < COASTED_MPS {
                    SOON
                } else {
                    coast_due(speed, COASTED_MPS, self.tau_s, COAST_LOOK)
                };
                // On its way a coasting ship loses that way over `tau_s` of its speed.
                let way = scale(parse_vec3(&ship["velocity"]).unwrap_or_default(), self.tau_s);
                let left_m = self.reach.as_ref().map_or(f64::INFINITY, |reach| way_into(reach, position, way));
                let then_mps = (speed - left_m / self.tau_s).max(1.0);
                let wait = wait.min(coast_due(speed, then_mps, self.tau_s, COAST_LOOK));
                // A ship that will rest within reach needs no guided flight to get there.
                let slow_mps = if left_m.is_finite() { AT_REST_MPS } else { COASTED_MPS };
                if left_m > 0.0 && speed >= slow_mps && self.patience.lasts(wait) {
                    return Ok(LegState::Coasting(wait));
                }
                self.ends_beside(position, speed);
                self.ended = Some((read_at, speed));
                Ok(LegState::Over)
            }
        }
    }

    /// How long a Leap back has to push to leave the ship as slow as one that coasts into reach, provided that the ship
    /// gets there sooner that way. The first Leap, due to end in `left_s`, has to be held for that much longer, because
    /// both move the place where the ship would come to rest at the same pace.
    fn brake_s(&self, position: Vec3, speed: f64, leap_mps: f64, left_s: f64) -> Option<f64> {
        self.beside.as_ref()?;
        let reach = self.reach.as_ref()?;
        let way = sub(self.target, position);
        let slow_mps = (norm(way) - way_into(reach, position, way)) / self.tau_s;
        let fades = |after_s: f64| (-after_s / self.tau_s).exp();
        let lets_go_mps = |later_s: f64| self.lets_go_mps(speed, leap_mps, left_s.max(0.0) + later_s);
        let mut brake_s = 0.0;
        for _ in 0..3 {
            let turned_mps = lets_go_mps(brake_s) * fades(TURN_BACK_S);
            brake_s = self.tau_s * ((turned_mps + leap_mps) / (slow_mps + leap_mps)).ln();
        }
        let coast_s = self.tau_s * (lets_go_mps(0.0) / slow_mps).ln();
        let is_free = leap_mps * brake_s + SHORTEST_STOP_M < self.behind_m;
        (is_free && coast_s - TURN_BACK_S - 2.0 * brake_s > BRAKE_PAYS_S).then_some(brake_s)
    }

    /// Where to aim when something stands `met_m` along this line past the place that the ship is to reach. `None`
    /// when all other lines have been tried, and where the next one would pass close by the same thing.
    fn other_line(&self, position: Vec3, met_m: f64) -> Option<Vec3> {
        let other = next_line(position, self.reach.as_ref()?.center, self.target, self.lines_tried)?;
        let apart_m = norm(sub(other, self.target)) * met_m / norm(sub(self.target, position));
        (apart_m > LINES_APART_M).then_some(other)
    }

    /// Where a coasting ship comes to rest once its nose points from there to the target.
    fn rests_facing_target(&self, position: Vec3, velocity: Vec3) -> Vec3 {
        let mut rests = position;
        for _ in 0..3 {
            let nose = normalize(sub(self.target, rests)).unwrap_or_default();
            let ahead = scale(nose, dot(velocity, nose));
            let across = scale(sub(velocity, ahead), 1.0 / ACROSS_THE_NOSE);
            rests = add(position, scale(add(ahead, across), self.tau_s));
        }
        rests
    }

    /// Where the nose has to point: at the target, or from where the ship would come to rest along the line to there.
    fn turns_to(&self) -> Vec3 {
        let rests = self.brake.map(|brake| brake.rest).or(self.rests);
        rests.map_or(self.target, |rests| {
            add(rests, scale(normalize(sub(self.target, rests)).unwrap_or_default(), FAR_OFF_M))
        })
    }

    /// Lets go of the Leap and turns the ship round for one back.
    async fn turn_back(&mut self, client: &mut impl GhostClient, brake: Brake) -> LegState {
        self.release(client).await;
        self.brake = Some(brake);
        // A refused order goes out again after the next look.
        let _ = self.order_turn(client, false).await;
        self.enter(Phase::Turn);
        (self.patience, self.sent_again) = (Patience::new(TURN_LOOKS, TURN_LOOK), false);
        LegState::Flying(TURN_LOOK)
    }

    /// Leaps for `hold_s`, after which the ship will come to rest at the target. That time is known before, because the
    /// place where a coasting ship will come to rest does not change.
    async fn push_for(
        &mut self,
        client: &mut impl GhostClient,
        hold_s: f64,
        position: Vec3,
        velocity: Vec3,
        forward: Vec3,
    ) -> Result<LegState> {
        let start_rest = add(position, scale(velocity, self.tau_s));
        let push_started = Instant::now();
        self.push_start = Some((push_started, start_rest, forward));
        self.push_reply_s = None;
        client.call("activate_module", json!({"module_id": self.module_id})).await?;
        self.engaged.get_or_insert_with(Instant::now);
        self.enter(Phase::Hold);
        let mut wait_s = (hold_s - self.push_beside_s() - self.spare_s).max(0.0);
        // On a ship whose true Leap speed has not yet been observed (e.g. a 14 km/s multi-booster
        // fit estimated at 6.5 km/s from `list_modules`), read `get_ship_state` once right after
        // activation when `wait_s` is non-trivial so we cut the hold immediately instead of
        // overshooting by 2x+ on the first short Leap. Even while `max_speed` still shows the
        // sublight limit (`limit_shown_s`), `rest_now - start_rest` already reveals `leap_mps`.
        if !self.leap_mps_measured && self.brake.is_none() && wait_s > 0.05 {
            let probe_at = Instant::now();
            if let Ok(now_ship) = client.call("get_ship_state", json!({})).await {
                let probe_reply_s = probe_at.elapsed().as_secs_f64();
                let mut extra_release_s = 0.0;
                if probe_reply_s.is_finite() && probe_reply_s > RELEASE_DELAY_S + 0.03 {
                    let most_s = release_lost_s(client, now_ship["ball_id"].as_str());
                    let seeded_s = probe_reply_s.clamp(RELEASE_DELAY_S, most_s);
                    if let (Some(mut kept), Some(id)) = (client.kept(), now_ship["ball_id"].as_str()) {
                        let prev = kept
                            .leap_reply_s
                            .as_ref()
                            .filter(|(kept_id, _)| kept_id == id)
                            .map_or(0.0, |(_, r)| *r);
                        kept.leap_reply_s = Some((id.to_owned(), prev.max(seeded_s)));
                    }
                    if self.reach.is_none() && seeded_s > self.release_delay_s {
                        extra_release_s = seeded_s - self.release_delay_s;
                        self.release_delay_s = seeded_s;
                    }
                }
                let live_mps = now_ship["max_speed"].as_f64().unwrap_or(0.0);
                let pos_now = parse_vec3(&now_ship["position"]);
                let vel_now = parse_vec3(&now_ship["velocity"]).unwrap_or(velocity);
                let observed_mps = if live_mps >= LEAPING_MPS {
                    Some(live_mps)
                } else if let Some(pos) = pos_now {
                    let rest_now = add(pos, scale(vel_now, self.tau_s));
                    let pushed_m = dot(sub(rest_now, start_rest), forward);
                    let elapsed_s = push_started.elapsed().as_secs_f64();
                    (pushed_m > 200.0 && elapsed_s >= 0.08)
                        .then(|| pushed_m / elapsed_s)
                        .filter(|v| v.is_finite() && *v >= LEAPING_MPS)
                } else {
                    None
                };
                if let Some(real_mps) = observed_mps {
                    if let (Some(mut kept), Some(id)) = (client.kept(), now_ship["ball_id"].as_str()) {
                        kept.leap = Some((id.to_owned(), real_mps));
                    }
                    self.leap_mps = Some(real_mps);
                    self.leap_mps_measured = true;
                    if let Some(pos) = pos_now {
                        let way_short = sub(sub(self.target, pos), scale(forward, self.stop_short_m));
                        let real_hold_s = leap_hold_left_s(way_short, vel_now, forward, real_mps, self.tau_s);
                        wait_s = (real_hold_s - self.release_delay_s - self.spare_s).max(0.0);
                    } else {
                        wait_s = (wait_s - probe_reply_s - extra_release_s).max(0.0);
                    }
                } else {
                    wait_s = (wait_s - probe_reply_s - extra_release_s).max(0.0);
                }
            } else {
                wait_s = (wait_s - probe_at.elapsed().as_secs_f64()).max(0.0);
            }
        }
        wait_out(client, Duration::from_secs_f64(wait_s)).await;
        self.release(client).await;
        Ok(LegState::Coasting(Duration::ZERO))
    }

    /// Has a ship that cannot brake coast to rest past its target.
    async fn coast_past(&mut self, client: &mut impl GhostClient, why: &str) -> LegState {
        let past_m = self.brake.map_or(0.0, |brake| norm(sub(self.target, brake.rest)));
        self.ends_elsewhere(why, past_m, &Value::Null);
        let _ = client.call("stop", json!({})).await;
        self.enter(Phase::Coast);
        LegState::Coasting(SOON)
    }

    /// Looks along the nose, `left_m` from the target, and has the leg end before what stands in its way. A ship that is
    /// to brake after letting go at `lets_go_mps` leaves this line while it turns, so for that a second look has to find
    /// nothing as far beside it.
    async fn look_ahead(&mut self, client: &mut impl GhostClient, left_m: f64, lets_go_mps: f64) {
        let mut looks = vec![("look_around", json!({"reach": LONGEST_LOOK_M, "width": LANE_M}))];
        if let Some(ref id) = self.beside {
            let width = LANE_M + TURNS_ASIDE_S * lets_go_mps;
            looks.push(("look_around", json!({"reach": LONGEST_LOOK_M, "width": width, "ball_id": id})));
        }
        let Ok(seen) = client.call_batch(&looks).await else { return };
        let mut seen = seen.into_iter().map(Result::ok);
        let first = |around: &Value, name: &str| {
            let mut looks = around["looks"].as_array().into_iter().flatten();
            looks.find(|look| look["name"] == name).cloned().unwrap_or_default()
        };
        let Some(Some(lane)) = seen.next() else { return };
        let ahead = first(&lane, "ahead");
        let overshoot_m = if self.stop_short_m == 0.0 && self.guard_rear_wall {
            (lets_go_mps * 0.45).clamp(500.0, SHORTEST_STOP_M)
        } else {
            0.0
        };
        if let Some(after_m) = ahead["distance"]
            .as_f64()
            .filter(|m| *m < left_m - self.stop_short_m + overshoot_m)
        {
            self.stop_short_m = (left_m - after_m + SHORTEST_STOP_M).max(self.stop_short_m);
            self.ends_elsewhere("stops before what is in the way", self.stop_short_m, &ahead);
        }
        // A look that is so wide that it touches something from the start shows nothing at all, not even the object.
        let beside = seen.next().flatten().filter(|around| !first(around, "toward")["distance"].is_null());
        self.behind_m = beside.map_or(f64::NEG_INFINITY, |around| {
            first(&around, "ahead")["distance"].as_f64().map_or(f64::INFINITY, |after_m| after_m - left_m)
        });
        self.unseen_m = left_m - LONGEST_LOOK_M;
    }

    /// How fast a ship that does `speed` lets go of its Leap `after_s` from now.
    fn lets_go_mps(&self, speed: f64, leap_mps: f64, after_s: f64) -> f64 {
        leap_mps - (leap_mps - speed) * (-after_s.max(0.0) / self.tau_s).exp()
    }

    /// Corrects the coasting constant where the ship's stats give twice or three times its inertia. The way the
    /// ship has made shows it: it falls behind the speed of the Leap by the constant times the speed it gained.
    /// The clock runs from before the order until after the reading, so slow replies make the ship seem more
    /// sluggish, never less: a correction that is not due would let the Leap go too late.
    fn check_tau(&mut self, position: Vec3, speed: f64, leap_mps: f64) {
        if let Some((ordered, from, slower)) = self.start {
            let behind_m = leap_mps * ordered.elapsed().as_secs_f64() - norm(sub(position, from));
            let times = (self.inertia_times * self.tau_s * (speed - slower) / behind_m).round();
            if times > self.inertia_times && times <= 3.0 {
                self.tau_s *= self.inertia_times / times;
                self.inertia_times = times;
            }
        }
    }

    /// Sends the ship toward the target with a guided flight, which turns it.
    async fn order_turn(&self, client: &mut impl GhostClient, go_around: bool) -> Result<()> {
        let ([x, y, z], gap_m) = (if go_around { self.target } else { self.turns_to() }, self.gap_m.max(50.0));
        let flight = json!({"ball_id": 0, "x": x, "y": y, "z": z, "distance": gap_m, "go_around": go_around});
        order_flight(client, flight).await.map(drop)
    }

    /// Has a ship that gets no Leap fly to its target without one. The flight that turned it may lead far beyond that.
    async fn fly_there(&self, client: &mut impl GhostClient) -> Result<()> {
        if self.rests.is_some() {
            self.order_turn(client, true).await?;
        }
        Ok(())
    }

    /// Lets go of a held Leap. `deactivate_module` alone can leave it engaged, so `stop` follows.
    /// Returns whether it did, since the game accepts one `stop` per second.
    pub async fn release(&mut self, client: &mut impl GhostClient) -> bool {
        let held = self.phase == Phase::Hold;
        if held {
            let ordered_at = Instant::now();
            self.let_go.get_or_insert(ordered_at);
            self.release_ordered_at = Some(ordered_at);
            self.release_last_leaping_s = None;
            let reply_s = self.order_release(client).await;
            self.release_reply_s = Some(reply_s);
            self.enter(Phase::Coast);
        }
        held
    }

    /// Tells the game to end the Leap, and returns how long the answer to `deactivate_module` took.
    async fn order_release(&mut self, client: &mut impl GhostClient) -> f64 {
        let ordered_at = Instant::now();
        self.last_release = Some(ordered_at);
        self.release_saw_low = false;
        self.release_resent_after_low = false;
        let reply_s = gmind_spec::helm::send_leap_release(client, &self.module_id).await;
        if let Some((push_started, _, _)) = self.push_start {
            self.push_reply_s = Some((push_started.elapsed().as_secs_f64(), reply_s));
        }
        reply_s
    }

    /// Flies the leg with nothing else to watch, until it is over or, with `until_released`, until
    /// the Leap is let go. Returns whether the Leap engaged.
    pub async fn fly(&mut self, client: &mut impl GhostClient, until_released: bool) -> bool {
        loop {
            let wait = match self.look(client).await {
                Ok(LegState::Flying(wait)) => wait,
                Ok(LegState::Coasting(wait)) if !until_released => wait,
                _ => break,
            };
            wait_out(client, wait).await;
        }
        self.release(client).await;
        self.engaged()
    }

    fn enter(&mut self, phase: Phase) {
        self.phase = phase;
        self.looks = 0;
        self.patience = Patience::new(COAST_LOOKS, COAST_LOOK);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::{LEAP_ID, LeapGame};
    use crate::runner::RunOptions;
    use crate::safety::{SafetyLimits, build_live_world_state, read_safety_snapshot};

    #[tokio::test(start_paused = true)]
    async fn an_object_is_shut_off_when_something_else_stands_before_it() {
        let here = [500_000.0, 0.0, 0.0];
        let ahead = |km: f64| add(here, [0.0, 1_000.0 * km, 0.0]);
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        game.wrecks = vec![
            ("behind", "Spawn Container", ahead(20.0)),
            ("before", "Spawn Container", ahead(5.0)),
            ("away", "Spawn Container", ahead(-20.0)),
            ("too far", "Spawn Container", add(here, [0.0, 0.0, 80_000.0])),
        ];
        game.rubble = vec![(ahead(10.0), 500.0)];
        let ask = ["behind", "before", "away", "too far", "unknown"].map(str::to_owned).to_vec();
        assert_eq!(shut_off(&mut game, ask, None).await, HashSet::from(["behind".to_owned()]));
        assert!(shut_off(&mut game, Vec::new(), None).await.is_empty());
    }

    /// Flies one leg to `target` past a rock at `centre`, which the model does not let a Leap touch, with the
    /// nose turned `off_deg` away from the target. Returns the game and whether the Leap engaged.
    async fn leap_past(centre: Vec3, radius: f64, target: Vec3, off_deg: f64, away: bool) -> (LeapGame, bool) {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], target, off_deg);
        game.rock = Some((centre, radius));
        let leaped = fly_leg(&mut game, target, away).await;
        (game, leaped)
    }

    fn around(center: Vec3, radius: f64) -> Sphere {
        Sphere { center, radius }
    }

    async fn fly_leg(game: &mut LeapGame, target: Vec3, away: bool) -> bool {
        let [x, y, z] = target;
        let flight = json!({"ball_id": 0, "x": x, "y": y, "z": z, "distance": 50.0, "go_around": false});
        order_flight(game, flight).await.unwrap();
        let mut leg = if away {
            LeapLeg::away(game, json!(LEAP_ID), target, &RunOptions::default()).await
        } else {
            LeapLeg::toward(game, json!(LEAP_ID), target, 50.0, &RunOptions::default()).await
        };
        leg.fly(game, false).await
    }

    #[tokio::test(start_paused = true)]
    async fn no_leap_starts_into_what_is_in_the_way() {
        let start = [500_000.0, 0.0, 0.0];
        // A rock being cut, and a stargate the ship waits at.
        for (centre_m, radius) in [(1_500.0, 500.0), (20_500.0, 18_000.0)] {
            let centre = add(start, [centre_m, 0.0, 0.0]);
            for line_deg in [0.0_f64, 30.0, 60.0, 90.0, 180.0] {
                let (sin, cos) = line_deg.to_radians().sin_cos();
                let line = [cos, 0.0, sin];
                // (from 22 and 113 degrees off, no look goes along the line, and the rock shows only after a turn)
                for off_deg in [0.0, 22.0, 50.0, 113.0, 180.0] {
                    let case = format!("{radius} m, {line_deg} degrees beside it, nose {off_deg} degrees off");
                    // Away from someone 5 km behind.
                    let (game, leaped) = leap_past(centre, radius, add(start, scale(line, 17_000.0)), off_deg, true).await;
                    let range = norm(sub(game.position, add(start, scale(line, -5_000.0))));
                    assert!(leaped && range > 12_000.0, "{case}: {range:.0} m from them");
                    let (engaged_s, turns) = (game.engaged[0].0, game.flown_from.len());
                    assert!(engaged_s < 6.5 && turns <= 2, "{case}: {turns} turns, engaged after {engaged_s:.1} s");
                }
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_leap_ends_before_what_stands_farther_off_than_the_game_looks() {
        let start = [500_000.0, 0.0, 0.0];
        // A heavy ship needs longer to stop, and late answers tell of the rock when it is nearer.
        let flights = [(1.69e6, 0.0, false), (2.6e6, 0.0, false), (1.69e6, 0.5, false), (1.69e6, 0.0, true)];
        let short = [5.1e4, 5.4e4, 6.6e4].map(|rock_m| (7e4, rock_m));
        let long = [5.8e4, 1.2e5, 2.5e5, 2.94e5].map(|rock_m| (3e5, rock_m));
        for (way_m, rock_m) in short.into_iter().chain(long) {
            for (mass_kg, late_s, away) in flights {
                let target = add(start, [way_m, 0.0, 0.0]);
                let mut game = LeapGame::new(start, target, 40.0);
                (game.mass_kg, game.late_reply_s) = (mass_kg, late_s);
                game.rock = Some((add(start, [rock_m + 3_000.0, 0.0, 0.0]), 3_000.0));
                let leaped = fly_leg(&mut game, target, away).await;
                let left_m = rock_m - norm(sub(game.position, start));
                let case = format!("rock after {rock_m} of {way_m} m, {mass_kg} kg, {late_s} s late, away: {away}");
                assert!(leaped && (2_500.0..4_800.0).contains(&left_m), "{case}: {left_m:.0} m left");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_log_tells_why_a_leap_ends_elsewhere() {
        let (start, target) = ([500_000.0, 0.0, 0.0], [570_000.0, 0.0, 0.0]);
        for (rock_m, capacitor_mj, reason, met_after_m) in [
            (None, 250.0, None, None),
            (Some(5_000.0), 250.0, Some("flies aside of what is in the way"), Some(4_440.0)),
            // The ship sees this one in flight.
            (Some(60_000.0), 250.0, Some("stops before what is in the way"), Some(46_000.0)),
            (None, 10.0, Some("the Leap gives no thrust"), None),
        ] {
            let mut game = LeapGame::new(start, target, 40.0);
            game.capacitor_mj = capacitor_mj;
            game.rock = rock_m.map(|m| (add(start, [m, 0.0, 0.0]), 500.0));
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("watch.ndjson");
            let log = LogSink::spawn(&path, "gmind-test").unwrap();
            let options = RunOptions { log: Some(log.clone()), ..RunOptions::default() };
            let [x, y, z] = target;
            let flight = json!({"ball_id": 0, "x": x, "y": y, "z": z, "distance": 50.0, "go_around": false});
            order_flight(&mut game, flight).await.unwrap();
            let reach = around(target, 2_400.0);
            let mut leg = LeapLeg::resting(&mut game, json!(LEAP_ID), target, reach, None, &options).await;
            assert!(leg.fly(&mut game, false).await);
            assert_eq!(leg.passes(), reason.is_none(), "{reason:?}");
            log.flush();
            let lines = std::fs::read_to_string(&path).unwrap();
            let lines = lines.lines().map(|line| serde_json::from_str::<Value>(line).unwrap());
            let told: Vec<Value> = lines.filter(|line| line["name"] == "leap_ends_elsewhere").collect();
            let Some(reason) = reason else {
                assert!(told.is_empty(), "{told:?}");
                continue;
            };
            assert_eq!(told.len(), 1, "{told:?}");
            let why = &told[0]["payload"];
            game.pass(60.0).await;
            let left_m = norm(sub(target, game.position));
            assert_eq!(why["reason"], reason);
            assert!((why["left_m"].as_f64().unwrap() - left_m).abs() < 2_000.0, "{why}, rests {left_m:.0} m away");
            assert_eq!(why["met"], met_after_m.map_or(Value::Null, |_| json!("Rock")));
            let after_m = met_after_m.map(|m| (m, why["met_after_m"].as_f64().unwrap()));
            assert!(after_m.is_none_or(|(expected, m)| (expected - m).abs() < 1_500.0), "{why}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_leap_looks_ahead_until_it_has_seen_the_whole_way() {
        let start = [500_000.0, 0.0, 0.0];
        for (way_m, most) in [(50_000.0, 1), (60_000.0, 2), (300_000.0, 26)] {
            let target = add(start, [way_m, 0.0, 0.0]);
            let mut game = LeapGame::new(start, target, 40.0);
            // This stands beside the way where the ship looks for the second time.
            game.rock = Some((add(start, [14_000.0, 0.0, 12_000.0]), 5_000.0));
            assert!(fly_leg(&mut game, target, false).await);
            let (looks, left_m) = (game.calls["look_around"], norm(sub(target, game.position)));
            assert!(looks <= most && left_m < 5_000.0, "{way_m} m: {looks} looks, {left_m:.0} m left");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_leap_keeps_to_its_line_from_any_heading_and_one_away_flies_its_whole_way() {
        let (start, nowhere) = ([500_000.0, 0.0, 0.0], [0.0, 0.0, 9.0e9]);
        let way = scale([0.6, 0.0, 0.8], 60_000.0);
        // (from 1 degree off, the first look finds the nose near enough to the line, but turning)
        for off_deg in [0.0, 1.0, 28.0, 57.0, 90.0, 150.0, 180.0] {
            for (away, aside_m, shortest_m) in [(false, 150.0, 55_000.0), (true, 5_000.0, 55_000.0)] {
                let (game, leaped) = leap_past(nowhere, 1.0, add(start, way), off_deg, away).await;
                let flown = sub(game.position, start);
                let along_m = dot(flown, way) / norm(way);
                let off_m = (dot(flown, flown) - along_m * along_m).max(0.0).sqrt();
                let case = format!("nose {off_deg} degrees off, away: {away}, {along_m:.0} m and {off_m:.0} m aside");
                assert!(leaped && off_m < aside_m && (shortest_m..60_000.0).contains(&along_m), "{case}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_leap_waits_for_a_ship_that_turns_slowly() {
        let (start, target) = ([500_000.0, 0.0, 0.0], [500_000.0, 70_000.0, 0.0]);
        let mut game = LeapGame::new(start, target, 180.0);
        game.turn_share = 0.25;
        assert!(fly_leg(&mut game, target, false).await, "the ship still turned when the leg gave up");
        let (engaged_s, left_m) = (game.engaged[0].0, norm(sub(target, game.position)));
        assert!(engaged_s > 8.0, "engaged after {engaged_s:.1} s, before the nose was round");
        assert!(game.engaged.len() == 1 && left_m < 5_000.0, "{} Leaps, {left_m:.0} m left", game.engaged.len());
    }

    #[tokio::test(start_paused = true)]
    async fn a_leap_whose_release_was_lost_is_let_go_of_again_once_it_leads_away_from_its_target() {
        let (start, target) = ([500_000.0, 0.0, 0.0], [500_000.0, 12_800.0, 0.0]);
        let mut game = LeapGame::new(start, target, 0.0);
        // Both orders of the first release.
        game.lost_releases = 2;
        let flight = json!({"ball_id": 0, "x": target[0], "y": target[1], "z": target[2], "distance": 50.0, "go_around": false});
        order_flight(&mut game, flight).await.unwrap();
        assert!(into(&mut game, target).await.fly(&mut game, false).await);
        assert_eq!(game.released.len(), 1, "the Leap goes on for good");
        let past_m = game.released[0].1[1] - target[1];
        assert!((0.0..14_000.0).contains(&past_m), "released {past_m:.0} m past the target");
        let kept_s = game.kept().unwrap().leap_release_s.as_ref().map(|(_, s)| *s);
        assert_eq!(kept_s, None, "a release that had to be repeated tells no delay");
    }

    #[tokio::test(start_paused = true)]
    async fn a_lost_release_is_repeated_on_the_way_to_the_target_too() {
        let (start, target) = ([500_000.0, 0.0, 0.0], [500_000.0, 200_000.0, 0.0]);
        let mut game = LeapGame::new(start, target, 0.0);
        game.lost_releases = 2;
        let flight = json!({"ball_id": 0, "x": target[0], "y": target[1], "z": target[2], "distance": 50.0, "go_around": false});
        order_flight(&mut game, flight).await.unwrap();
        // Let go by the caller, far before the target.
        let mut leg = into(&mut game, target).await;
        while leg.phase != Phase::Hold {
            let Ok(LegState::Flying(wait) | LegState::Coasting(wait)) = leg.look(&mut game).await else { panic!("no Leap") };
            wait_out(&mut game, wait).await;
        }
        assert!(leg.release(&mut game).await);
        while let Ok(LegState::Flying(wait) | LegState::Coasting(wait)) = leg.look(&mut game).await {
            wait_out(&mut game, wait).await;
        }
        assert_eq!(game.released.len(), 1, "the leg ended and its Leap runs on");
        assert!(game.released[0].1[1] < target[1] / 2.0, "released only at {:?}", game.released[0].1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_leg_is_over_the_moment_the_coasting_ship_comes_within_reach() {
        let start = [500_000.0, 0.0, 0.0];
        for away_m in [40_000.0, 71_000.0, 102_000.0, 133_000.0, 164_000.0] {
            let target = add(start, [away_m, 0.0, 0.0]);
            let mut game = LeapGame::new(start, target, 60.0);
            let flight = json!({"ball_id": 0, "x": target[0], "y": 0.0, "z": 0.0, "distance": 50.0, "go_around": false});
            order_flight(&mut game, flight).await.unwrap();
            let options = RunOptions::default();
            let reach = around(target, 4_000.0);
            let mut leg = LeapLeg::resting(&mut game, json!(LEAP_ID), target, reach, None, &options).await;
            assert!(leg.fly(&mut game, false).await);
            let left_m = norm(sub(target, game.position));
            assert!((3_600.0..=4_000.0).contains(&left_m), "{away_m} m: over {left_m:.0} m before the target");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn plans_count_with_the_ships_own_mass_and_the_speed_of_its_last_leap() {
        let target = [100_000.0, 0.0, 0.0];
        let mut game = LeapGame::new([0.0; 3], target, 0.0);
        (game.mass_kg, game.leap_mps) = (2.5e6, 5_000.0);
        // The last look is from another ship.
        for (leaps, id, leap_mps) in [(0, "self-1", 6_500.0), (1, "self-1", 5_000.0), (2, "self-2", 6_500.0)] {
            assert_eq!(game.engaged.len(), leaps);
            game.ship.id = id;
            let snap = read_safety_snapshot(&mut game, &SafetyLimits::default()).await.unwrap();
            let ship = build_live_world_state(&mut game, &snap, &[]).await.ship_params;
            assert!((ship.tau_s() - 5.25).abs() < 1e-6, "{ship:?}");
            assert_eq!(ship.leap_speed_mps, leap_mps, "after {leaps} Leaps");
            fly_leg(&mut game, target, false).await;
        }
    }

    /// A ship with the figures of the live one that does `velocity` and has been sent to `target`.
    async fn sent_at_speed(velocity: Vec3, target: Vec3) -> LeapGame {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], target, 60.0);
        (game.mass_kg, game.leap_mps, game.order_s) = (2.5e6, 6_996.0, 0.12);
        (game.across_drag, game.velocity) = (ACROSS_THE_NOSE, velocity);
        let [x, y, z] = target;
        let flight = json!({"ball_id": 0, "x": x, "y": y, "z": z, "distance": 1.0, "go_around": true});
        order_flight(&mut game, flight).await.unwrap();
        game
    }

    async fn into(game: &mut LeapGame, target: Vec3) -> LeapLeg {
        LeapLeg::into(game, json!(LEAP_ID), target, game.leap_mps, &RunOptions::default()).await
    }

    #[tokio::test(start_paused = true)]
    async fn a_leg_over_a_few_km_ends_as_exactly_as_one_that_looks_can_end() {
        for way_m in [2_300.0, 3_000.0, 4_500.0, 7_000.0, 12_000.0] {
            for velocity in [[0.0; 3], [0.0, 0.0, 300.0], [-1_000.0, 500.0, 0.0]] {
                // So far from where the ship would come to rest.
                let target = add([500_000.0, 0.0, 0.0], add(scale(velocity, 5.25), [way_m * 0.6, 0.0, way_m * 0.8]));
                let mut game = sent_at_speed(velocity, target).await;
                assert!(into(&mut game, target).await.fly(&mut game, false).await);
                game.pass(60.0).await;
                let off_m = norm(sub(target, game.position));
                assert!(off_m < 400.0, "{way_m} m at {velocity:?}: rests {off_m:.0} m off");
            }
        }
        // Default LeapGame::new (without overriding order_s) uses the live 0.12 s release delay,
        // so a short 2.7 km Leap into shade does not suffer a ~1 km artificial overshoot.
        let start = [500_000.0, 0.0, 0.0];
        let target = [500_000.0, 2_700.0, 0.0];
        let mut game = LeapGame::new(start, target, 0.0);
        let flight = json!({"ball_id": 0, "x": target[0], "y": target[1], "z": target[2], "distance": 1.0, "go_around": false});
        order_flight(&mut game, flight).await.unwrap();
        assert!(into(&mut game, target).await.fly(&mut game, false).await);
        game.pass(60.0).await;
        let off_m = norm(sub(target, game.position));
        assert!(off_m < 300.0, "default LeapGame short Leap must land within 300 m, ended {off_m:.0} m off");
    }

    #[tokio::test(start_paused = true)]
    async fn a_leg_into_shade_comes_to_rest_there_from_any_speed() {
        let targets = [[530_000.0, 0.0, 0.0], [500_000.0, 30_000.0, 30_000.0], [440_000.0, 0.0, 30_000.0]];
        for velocity in [[0.0; 3], [1_500.0, 0.0, 0.0], [0.0, 0.0, -4_000.0], [-3_000.0, 5_000.0, 0.0]] {
            for target in targets {
                let mut game = sent_at_speed(velocity, target).await;
                let mut leg = into(&mut game, target).await;
                assert!(leg.fly(&mut game, false).await);
                assert!(norm(game.velocity) > 100.0, "the flight on from there need not wait until the ship stands");
                game.pass(60.0).await;
                let (off_m, engaged_s) = (norm(sub(target, game.position)), game.engaged[0].0);
                let case = format!("to {target:?} at {velocity:?}");
                assert!(off_m < 900.0 && engaged_s < 6.0, "{case}: {off_m:.0} m off, engaged after {engaged_s:.1} s");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_that_comes_to_rest_at_its_target_anyway_coasts_there_without_a_leap() {
        // It would rest 31.4 km on, but for what it loses while it turns.
        for (aside_m, on_m, leaps) in [(0.0, 31_000.0, 0), (1_000.0, 31_000.0, 0), (0.0, 35_000.0, 1)] {
            let target = [500_000.0 + aside_m, 0.0, on_m];
            let mut game = sent_at_speed([0.0, 0.0, 6_000.0], target).await;
            let mut leg = into(&mut game, target).await;
            assert_eq!(leg.fly(&mut game, false).await, leaps > 0, "{target:?}");
            let (mps, turns) = (norm(game.velocity), game.flown_from.len());
            let case = format!("{target:?}: {mps:.0} m/s, {turns} flights");
            assert!((100.0..210.0).contains(&mps) && (leaps > 0 || turns == 1), "{case}");
            game.pass(60.0).await;
            let off_m = norm(sub(target, game.position));
            assert!(off_m < 60.0 || leaps > 0 && off_m < 3_000.0, "{target:?}: {off_m:.0} m off");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_coasting_ship_that_gets_no_leap_flies_to_its_target_without() {
        let (far, near) = ([505_000.0, 0.0, 8_000.0], [503_000.0, 0.0, 0.0]);
        // The game refuses the Leap, or the ship is turned back for longer than the leg waits for a nose that comes no
        // nearer to its line.
        for (target, most_leaps, turned_back) in [(far, 0, 0), (near, 0, 0), (far, 1, 3 * TURN_LOOKS as i32)] {
            let mut game = sent_at_speed([0.0, 0.0, -1_000.0], target).await;
            game.most_leaps = most_leaps;
            let turn_back: crate::exec::leap_game::Change = |game| game.nose = [-1.0, 0.0, 0.0];
            game.later = (1..=turned_back).map(|n| (game.time_s + 0.5 * f64::from(n), turn_back)).collect();
            let mut leg = into(&mut game, target).await;
            let case = format!("{target:?}, {most_leaps} Leaps");
            assert!(!leg.fly(&mut game, false).await, "{case}");
            game.pass(300.0).await;
            let off_m = norm(sub(target, game.position));
            assert!(off_m < 60.0, "{case}: {off_m:.0} m off");
        }
    }

    /// Flies a leg to a target from which the ship reaches 3.3 km far.
    async fn fly_to_pass(game: &mut LeapGame, target: Vec3) -> LeapLeg {
        fly_to_pass_with(game, target, &RunOptions::default()).await
    }

    async fn fly_to_pass_with(game: &mut LeapGame, target: Vec3, options: &RunOptions) -> LeapLeg {
        let [x, y, z] = target;
        let flight = json!({"ball_id": 0, "x": x, "y": y, "z": z, "distance": 50.0, "go_around": false});
        order_flight(game, flight).await.unwrap();
        game.wrecks = vec![("wreck-1", "Spawn Container", add(target, [0.0, 0.0, 1_000.0]))];
        let (reach, beside) = (around(target, 3_300.0), Some("wreck-1".into()));
        let mut leg = LeapLeg::resting(game, json!(LEAP_ID), target, reach, beside, options).await;
        assert!(leg.fly(game, false).await);
        leg
    }

    #[tokio::test(start_paused = true)]
    async fn the_log_tells_how_a_ship_comes_into_reach_or_that_its_leap_back_did_not_push() {
        let start = [500_000.0, 0.0, 0.0];
        for (way_m, brakes, pushes) in [(16e3, false, true), (45e3, true, true), (45e3, true, false)] {
            let target = add(start, [way_m, 0.0, 0.0]);
            let mut game = LeapGame::new(start, target, 60.0);
            (game.mass_kg, game.leap_mps, game.order_s) = (2.5e6, 6_996.0, 0.12);
            if !pushes {
                game.starve_the_second_leap();
            }
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("watch.ndjson");
            let log = LogSink::spawn(&path, "gmind-test").unwrap();
            let options = RunOptions { log: Some(log.clone()), ..RunOptions::default() };
            let leg = fly_to_pass_with(&mut game, target, &options).await;
            log.flush();
            let lines = std::fs::read_to_string(&path).unwrap();
            let mut lines = lines.lines().map(|line| serde_json::from_str::<Value>(line).unwrap());
            let told = lines.find(|line| line["name"].as_str().unwrap().starts_with("leap_")).unwrap();
            let (told, name) = (&told["payload"], told["name"].as_str().unwrap());
            let case = format!("{way_m} m, brakes: {brakes}, pushes: {pushes}: {name} {told}");
            assert_eq!((game.engaged.len(), leg.passes()), (1 + usize::from(brakes), pushes), "{case}");
            let (from_m, speed_mps) = (norm(sub(target, game.position)), norm(game.velocity));
            let near = |told: &Value, is: f64, by: f64| (told.as_f64().unwrap() - is).abs() < by;
            if pushes {
                assert_eq!((name, &told["brakes"]), ("leap_comes_into_reach", &json!(brakes)), "{case}");
                assert!(near(&told["from_m"], from_m, 60.0) && near(&told["speed_mps"], speed_mps, 30.0), "{case}");
                assert!(near(&told["after_s"], game.time_s - game.released[0].0, 0.3) && from_m < 3_300.0, "{case}");
            } else {
                assert_eq!(told["reason"], "the Leap back did not bring the ship into reach", "{case}");
                assert!(near(&told["left_m"], from_m, 60.0) && (3_300.0..9_000.0).contains(&from_m), "{case}");
                assert!((100.0..COASTED_MPS).contains(&speed_mps), "{case}: at {speed_mps:.0} m/s");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_brakes_with_a_leap_back_where_that_brings_it_into_reach_sooner() {
        let start = [500_000.0, 0.0, 0.0];
        // Without that, 20 km take 10.9 s, 45 km 17.2 s and 240 km 46.9 s. Something stands behind the start, where the
        // ship sees it when it has turned round, or behind where it would come to rest if it could not Leap back.
        for (way_m, most_s, leaps) in [(16e3, 9.5, 1), (20e3, 9.7, 2), (45e3, 14.5, 2), (240e3, 43.6, 2)] {
            for (rock_m, drifts_mps) in [(-4_000.0, 0.0), (way_m + 17_000.0, 0.0), (way_m + 17_000.0, 100.0)] {
                let target = add(start, [way_m, 0.0, 0.0]);
                let mut game = LeapGame::new(start, target, 60.0);
                (game.mass_kg, game.leap_mps, game.order_s) = (2.5e6, 6_996.0, 0.12);
                (game.across_drag, game.velocity) = (ACROSS_THE_NOSE, [0.0, drifts_mps, 0.0]);
                game.rock = Some((add(start, [rock_m, 0.0, 0.0]), 2_500.0));
                let leg = fly_to_pass(&mut game, target).await;
                let took_s = game.time_s - game.engaged[0].0;
                let left_m = norm(sub(target, game.position));
                let case = format!("{way_m} m, a rock after {rock_m} m, drifts at {drifts_mps} m/s");
                assert!(leg.passes() && left_m <= 3_300.0 && took_s < most_s, "{case}: {took_s:.1} s, {left_m:.0} m");
                assert_eq!((game.engaged.len(), game.flown_from.len()), (leaps, leaps), "{case}");
                game.pass(60.0).await;
                let off_m = norm(sub(target, game.position));
                assert!(off_m < if leaps == 1 { 700.0 } else { 450.0 }, "{case}: rests {off_m:.0} m off");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_leg_goes_on_until_a_slow_ship_has_come_into_reach() {
        let (start, target) = ([500_000.0, 0.0, 0.0], [530_000.0, 0.0, 0.0]);
        let mut game = LeapGame::new(start, target, 60.0);
        (game.mass_kg, game.leap_mps, game.order_s) = (2.5e6, 6_996.0, 0.12);
        // It comes to rest some 500 m within reach, and is still outside at 200 m/s.
        let reach = around(add(target, [2_800.0, 0.0, 0.0]), 3_300.0);
        order_flight(&mut game, json!({"x": target[0], "y": 0.0, "z": 0.0, "distance": 50.0})).await.unwrap();
        let options = RunOptions::default();
        let mut leg = LeapLeg::resting(&mut game, json!(LEAP_ID), target, reach.clone(), None, &options).await;
        assert!(leg.fly(&mut game, false).await);
        let (from_m, speed_mps) = (norm(sub(reach.center, game.position)), norm(game.velocity));
        assert!(from_m <= reach.radius && speed_mps < 150.0, "{from_m:.0} m off at {speed_mps:.0} m/s");
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_that_cannot_brake_comes_to_rest_past_its_target() {
        let (start, target) = ([500_000.0, 0.0, 0.0], [545_000.0, 0.0, 0.0]);
        // The game refuses the second Leap. Or it ends flights that turn the ship, which go out again once in each turn.
        let cases = [(1, vec![], false), (2, vec![1.0, 11.6], true), (2, vec![11.6, 12.6], false)];
        for (most_leaps, ends_s, brakes) in cases {
            let mut game = LeapGame::new(start, target, 60.0);
            (game.mass_kg, game.leap_mps, game.order_s) = (2.5e6, 6_996.0, 0.12);
            game.most_leaps = most_leaps;
            let end = |at_s: f64| -> (f64, crate::exec::leap_game::Change) {
                (at_s, |game| _ = game.reply("stop", &json!({})).unwrap())
            };
            game.later = ends_s.iter().copied().map(end).collect();
            let leg = fly_to_pass(&mut game, target).await;
            let past_m = game.position[0] - target[0];
            let case = format!("{most_leaps} Leaps, flights end at {ends_s:?}: {past_m:.0} m past it");
            assert_eq!((leg.passes(), game.engaged.len()), (brakes, 1 + usize::from(brakes)), "{case}");
            assert_eq!(game.stops, 2 + ends_s.len(), "{case}");
            assert!(brakes || (3_000.0..9_000.0).contains(&past_m), "{case}");
            assert!(brakes || (norm(game.velocity) < COASTED_MPS && game.time_s < 40.0), "{case}, {:.1} s", game.time_s);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_brakes_only_when_the_way_behind_its_target_is_seen_to_be_free() {
        let start = [500_000.0, 0.0, 0.0];
        // How far behind the target something stands, and how long the way takes without the second Leap.
        for (way_m, behind_m, leaps, coasts_s) in [
            (20e3, 4e3, 1, 11.2),
            (20e3, 8e3, 2, 11.2),
            (38e3, 8e3, 1, 16.2),
            (38e3, 11e3, 2, 16.2),
            (60e3, 8e3, 1, 20.5),
            (60e3, 11e3, 2, 20.5),
            (240e3, 11e3, 1, 47.3),
            (240e3, 13.5e3, 2, 47.3),
        ] {
            // The game takes the second Leap or refuses it.
            for most_leaps in [2, 1] {
                let target = add(start, [way_m, 0.0, 0.0]);
                let mut game = LeapGame::new(start, target, 60.0);
                (game.mass_kg, game.leap_mps, game.order_s) = (2.5e6, 6_996.0, 0.12);
                (game.most_leaps, game.sunny_k, game.across_drag) = (most_leaps, 200.0, ACROSS_THE_NOSE);
                game.rock = Some((add(target, [behind_m + 3_000.0, 0.0, 0.0]), 3_000.0));
                let leg = fly_to_pass(&mut game, target).await;
                let took_s = game.time_s - game.engaged[0].0;
                let case = format!("{way_m} m, a rock {behind_m} m behind that, at most {most_leaps} Leaps");
                assert_eq!((game.engaged.len(), leg.passes()), (leaps.min(most_leaps), leaps <= most_leaps), "{case}");
                assert!(took_s < coasts_s || leaps > most_leaps, "{case}: {took_s:.1} s");
                // The game does not let it run into the rock.
                game.pass(60.0).await;
            }
        }
        // This ship coasts 51 km from full speed, farther than it sees.
        let target = add(start, [240e3, 0.0, 0.0]);
        let mut game = LeapGame::new(start, target, 60.0);
        (game.mass_kg, game.leap_mps, game.sunny_k) = (3.5e6, 6_996.0, 200.0);
        let leg = fly_to_pass(&mut game, target).await;
        assert_eq!((game.engaged.len(), leg.passes()), (1, true));
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_that_would_leave_its_line_toward_something_does_not_brake() {
        let start = [500_000.0, 0.0, 0.0];
        // A rock of 300 m, by how far behind the start its middle lies and how far beside the line, and whether the ship
        // still brakes. What a look touches from the start hides everything else from it.
        for (way_m, rock_m, beside_m, brakes) in [
            (45e3, 43.5e3, 500.0, false),
            (45e3, 38e3, 400.0, false),
            (45e3, 48e3, 600.0, false),
            (45e3, 43.5e3, 1_300.0, true),
            (20e3, 18.5e3, 500.0, false),
            (20e3, 18.5e3, 1_100.0, true),
            (20e3, 0.0, 600.0, false),
            (20e3, 0.0, 900.0, true),
        ] {
            for side in [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]] {
                let target = add(start, [way_m, 0.0, 0.0]);
                let mut game = LeapGame::new(start, target, 60.0);
                (game.mass_kg, game.leap_mps, game.order_s, game.sunny_k) = (2.5e6, 6_996.0, 0.12, 200.0);
                game.across_drag = ACROSS_THE_NOSE;
                game.rock = Some((add(add(start, [rock_m, 0.0, 0.0]), scale(side, beside_m)), 300.0));
                let leg = fly_to_pass(&mut game, target).await;
                let case = format!("{way_m} m, a rock after {rock_m} m and {beside_m} m beside, {side:?}");
                assert_eq!((leg.passes(), game.engaged.len()), (true, 1 + usize::from(brakes)), "{case}");
                // The game does not let it run into the rock.
                game.pass(60.0).await;
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_leap_to_a_point_behind_something_ends_beside_it() {
        let (start, target) = ([500_000.0, 0.0, 0.0], [530_000.0, 0.0, 0.0]);
        // It flies on until the rock stands square to its way, for at least 12 km and at most as far as the target was. To
        // open range it flies that far at once.
        // (for the fourth one the ship turns by 180 degrees and then by 55)
        for (centre_m, radius, off_deg, away, flown_m) in [
            (1_500.0, 500.0, 0.0, false, 12_000.0),
            (1_500.0, 500.0, 60.0, false, 12_000.0),
            (1_500.0, 500.0, 180.0, false, 12_000.0),
            (3_000.0, 2_300.0, 180.0, false, 12_000.0),
            (15_000.0, 500.0, 0.0, false, 20_500.0),
            (27_000.0, 500.0, 0.0, false, 28_000.0),
            (1_500.0, 500.0, 0.0, true, 28_000.0),
        ] {
            let rock = add(start, [centre_m, 0.0, 0.0]);
            let (game, leaped) = leap_past(rock, radius, target, off_deg, away).await;
            let flown = norm(sub(game.position, start));
            let case = format!("{radius} m after {centre_m} m, nose {off_deg} degrees off, away: {away}");
            assert!(leaped && (flown - flown_m).abs() < 2_100.0, "{case}: {flown:.0} m flown");
            assert_eq!((game.engaged.len(), game.flown_from.len()), (1, 2), "{case}");
        }
        // What stands behind the point is not in the way.
        for (way_m, behind_m) in [(30_000.0, 500.0), (60_000.0, 5_000.0)] {
            let target = [500_000.0 + way_m, 0.0, 0.0];
            let centre = add(target, [behind_m + 3_000.0, 0.0, 0.0]);
            let (game, leaped) = leap_past(centre, 3_000.0, target, 60.0, false).await;
            let left = target[0] - game.position[0];
            assert!(leaped && (2_000.0..5_000.0).contains(&left), "{way_m} m: {left:.0} m left");
            assert_eq!(game.flown_from.len(), 1);
        }
        // Close to a wall every way on is blocked, and the ship leaps back from it.
        let (game, leaped) = leap_past([600_100.0, 0.0, 0.0], 100_000.0, target, 0.0, false).await;
        let flown = norm(sub(game.position, start));
        assert!(leaped && (flown - 12_000.0).abs() < 2_100.0, "{flown:.0} m flown");
    }

    #[tokio::test(start_paused = true)]
    async fn a_leg_past_a_place_tries_the_lines_past_its_other_sides_before_it_flies_aside() {
        let (start, place) = ([500_000.0, 0.0, 0.0], [530_000.0, 0.0, 0.0]);
        let aim = add(place, [700.0, 1_000.0, 0.0]);
        // The rock stands after 25 km, where the four lines run 0.8 km to each side: on the first one, on three, or on
        // all. Near the start all of them run close by it.
        for (rock, radius, turns, passes, most_s) in [
            ([25_000.0, 800.0, 0.0], 300.0, 2, true, 5.0),
            ([25_000.0, 0.0, -700.0], 1_100.0, 4, true, 8.0),
            ([25_000.0, 0.0, 0.0], 1_000.0, 5, false, 11.0),
            ([2_500.0, 80.0, 0.0], 300.0, 2, false, 6.0),
        ] {
            let mut game = LeapGame::new(start, aim, 60.0);
            (game.mass_kg, game.leap_mps, game.order_s) = (2.5e6, 6_996.0, 0.12);
            game.rock = Some((add(start, rock), radius));
            let [x, y, z] = aim;
            let flight = json!({"ball_id": 0, "x": x, "y": y, "z": z, "distance": 50.0, "go_around": false});
            order_flight(&mut game, flight).await.unwrap();
            let reach = around(place, 2_400.0);
            let mut leg = LeapLeg::resting(&mut game, json!(LEAP_ID), aim, reach, None, &RunOptions::default()).await;
            assert!(leg.fly(&mut game, false).await);
            let (left_m, engaged_s) = (norm(sub(place, game.position)), game.engaged[0].0);
            let case = format!("rock of {radius} m at {rock:?}, engaged after {engaged_s:.1} s");
            let turned = game.flown_from.iter().filter(|(at_s, _)| *at_s < engaged_s).count();
            assert_eq!((turned, leg.passes()), (turns, passes), "{case}, {left_m:.0} m left");
            assert!(engaged_s < most_s && (!passes || left_m <= 2_400.0), "{case}, {left_m:.0} m left");
            game.pass(60.0).await;
            // Past any side the ship comes to rest as far along the line as it was to.
            let on_m = game.position[0] - place[0];
            assert!(!passes || (on_m - 700.0).abs() < 300.0, "{case}: rests {on_m:.0} m along the line");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_leg_ends_where_it_should_though_stats_give_a_multiple_of_the_inertia_or_replies_are_slow() {
        for distance_m in [30_000.0, 58_000.0, 168_000.0] {
            for mass_kg in [1_690_000.0, 2_338_000.0] {
                let start = [500_000.0, 0.0, 0.0];
                let target = add(start, scale([0.6, 0.0, 0.8], distance_m));
                // On a short way the first look at the pushing Leap is also the last, and shows it less exactly.
                let longest_m = if distance_m > 40_000.0 { 700.0 } else { 4_000.0 };
                let mut as_usual_m = None;
                for (times, late_s) in [(1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (1.0, 0.5), (1.0, 1.0), (1.0, 2.0)] {
                    let mut game = LeapGame::new(start, target, 53.0);
                    (game.leap_mps, game.mass_kg) = (6_996.0, mass_kg);
                    (game.inertia_times, game.late_reply_s) = (times, late_s);
                    let [x, y, z] = target;
                    let flight = json!({"ball_id": 0, "x": x, "y": y, "z": z, "distance": 50.0});
                    game.call("fly_to", flight).await.unwrap();
                    let options = RunOptions::default();
                    let mut leg = LeapLeg::toward(&mut game, json!(LEAP_ID), target, 50.0, &options).await;
                    assert!(leg.fly(&mut game, false).await);
                    let left_m = norm(sub(target, game.position));
                    let short_m = left_m - *as_usual_m.get_or_insert(left_m);
                    let case = format!("{distance_m} m, {mass_kg} kg, {times} x, {late_s} s late");
                    assert!((-700.0..longest_m).contains(&short_m), "{case}: {short_m:.0} m short");
                }
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_leg_ends_just_short_of_its_point_from_any_heading_distance_and_mass() {
        for leap_mps in [2_078.0, 6_996.0] {
            for mass_kg in [1_690_000.0, 2_338_000.0] {
                for distance_m in [12_500.0, 30_000.0, 64_000.0, 168_000.0] {
                    for off_deg in [0.0, 53.0, 102.0, 147.0] {
                        let start = [500_000.0, 0.0, 0.0];
                        let target = add(start, scale([0.6, 0.0, 0.8], distance_m));
                        let mut game = LeapGame::new(start, target, off_deg);
                        (game.leap_mps, game.mass_kg) = (leap_mps, mass_kg);
                        let args = json!({"ball_id": 0, "x": target[0], "y": target[1], "z": target[2], "distance": 1_500.0});
                        game.call("fly_to", args).await.unwrap();

                        let options = RunOptions::default();
                        let mut leg = LeapLeg::toward(&mut game, json!(LEAP_ID), target, 1_500.0, &options).await;
                        assert!(leg.fly(&mut game, false).await);

                        let case = format!("{leap_mps} m/s, {mass_kg} kg, {distance_m} m, {off_deg} deg");
                        let left = norm(sub(target, game.position));
                        assert!((1_500.0..5_500.0).contains(&left), "{case}: ended {left:.0} m away");
                        assert!(norm(game.velocity) < COASTED_MPS, "{case}");
                        assert_eq!((game.engaged.len(), game.stops), (1, 1), "{case}");
                    }
                }
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn blank_look_around_while_touching_structure_refuses_leap_while_side_walls_clear_ahead_leaps() {
        let start = [100_000.0, 0.0, 0.0];
        let target = [130_000.0, 0.0, 0.0];
        let options = RunOptions::default();

        // 1. Blank 26/26 look_around while list_collision_objects reports gap 0 (touching/inside
        //    structure): thin probe also returns blank -> must refuse Leap without activate_module.
        let mut blank = gmind_client::MockClient::new();
        blank.set_default("get_ship_stats", json!({"sections": []}));
        blank.set_default(
            "get_ship_state",
            json!({
                "in_space": true, "ball_id": "self-1", "position": start,
                "velocity": [0.0, 0.0, 0.0], "forward": [1.0, 0.0, 0.0],
                "speed": 0.0, "max_speed": 60.0
            }),
        );
        blank.set_default(
            "get_flight_input",
            json!({"forward": [1.0, 0.0, 0.0], "guided": {"flight": "fly_to"}}),
        );
        blank.set_default("fly_to", json!({"ok": true}));
        blank.set_default("activate_module", json!({"ok": true}));
        blank.set_default(
            "list_collision_objects",
            json!({"objects": [{"ball_id": "9001", "type_name": "Structure Hull", "gap": 0.0}]}),
        );
        blank.set_default(
            "look_around",
            json!({"looks": [
                {"name": "ahead", "direction": [1.0, 0.0, 0.0], "distance": null},
                {"name": "left", "direction": [0.0, 0.0, 1.0], "distance": null},
                {"name": "up", "direction": [0.0, 1.0, 0.0], "distance": null}
            ]}),
        );
        let mut leg1 = LeapLeg::toward(&mut blank, json!(LEAP_ID), target, 50.0, &options).await;
        // First look initializes nose; second look is ready and checks look_around.
        let _ = leg1.look(&mut blank).await.unwrap();
        let state = leg1.look(&mut blank).await.unwrap();
        assert!(
            matches!(state, LegState::Refused(ref e) if e.to_string().contains("blank look_around")),
            "blank look_around while touching structure must refuse Leap, got {state:?}"
        );
        assert!(
            blank.history().iter().all(|c| c.command != "activate_module"),
            "must not activate Leap on blank look_around while touching structure"
        );

        // 2. Side walls close by (12 m left, 24 m ahead-left, 61 m ahead-left-up), straight ahead
        //    free -> straight ahead decides, so Leap engages cleanly.
        let mut clear_ahead = gmind_client::MockClient::new();
        clear_ahead.set_default("get_ship_stats", json!({"sections": []}));
        clear_ahead.set_default(
            "get_ship_state",
            json!({
                "in_space": true, "ball_id": "self-1", "position": start,
                "velocity": [0.0, 0.0, 0.0], "forward": [1.0, 0.0, 0.0],
                "speed": 0.0, "max_speed": 60.0
            }),
        );
        clear_ahead.set_default(
            "get_flight_input",
            json!({"forward": [1.0, 0.0, 0.0], "guided": {"flight": "fly_to"}}),
        );
        clear_ahead.set_default("fly_to", json!({"ok": true}));
        clear_ahead.set_default("activate_module", json!({"ok": true}));
        clear_ahead.set_default(
            "look_around",
            json!({"looks": [
                {"name": "ahead", "direction": [1.0, 0.0, 0.0], "distance": null},
                {"name": "left", "direction": [0.0, 0.0, 1.0], "distance": 12.0},
                {"name": "ahead-left", "direction": [0.707, 0.0, 0.707], "distance": 24.0},
                {"name": "ahead-left-up", "direction": [0.577, 0.577, 0.577], "distance": 61.0}
            ]}),
        );
        let mut leg2 = LeapLeg::toward(&mut clear_ahead, json!(LEAP_ID), target, 50.0, &options).await;
        let _ = leg2.look(&mut clear_ahead).await.unwrap();
        let state2 = leg2.look(&mut clear_ahead).await.unwrap();
        assert!(
            matches!(state2, LegState::Flying(_)),
            "clear straight-ahead ray with close side walls must engage Leap, got {state2:?}"
        );
        assert!(
            clear_ahead.history().iter().any(|c| c.command == "activate_module"),
            "expected activate_module when straight ahead is free"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn leap_into_stops_short_of_wall_directly_behind_target() {
        let start = [0.0, 0.0, 0.0];
        let target = [20_000.0, 0.0, 0.0];
        let options = RunOptions::default();

        let mut mock = gmind_client::MockClient::new();
        mock.set_default("get_ship_stats", json!({"sections": []}));
        mock.set_default(
            "get_ship_state",
            json!({
                "in_space": true, "ball_id": "self-1", "position": start,
                "velocity": [0.0, 0.0, 0.0], "forward": [1.0, 0.0, 0.0],
                "speed": 0.0, "max_speed": 61.4
            }),
        );
        mock.set_default(
            "get_flight_input",
            json!({"forward": [1.0, 0.0, 0.0], "guided": {"flight": "fly_to"}}),
        );
        mock.set_default("list_collision_objects", json!({"objects": []}));
        mock.set_default("fly_to", json!({"ok": true}));
        mock.set_default("activate_module", json!({"ok": true}));
        // Wall stands 200 m BEHIND target (at 20,200 m, within OVERSHOOT_GUARD_M = 1,000 m).
        mock.set_default(
            "look_around",
            json!({"looks": [
                {"name": "ahead", "direction": [1.0, 0.0, 0.0], "distance": 20_200.0, "type_name": "Structure Hull"},
                {"name": "left", "direction": [0.0, 0.0, 1.0], "distance": null}
            ]}),
        );

        let mut leg = LeapLeg::into(&mut mock, json!(LEAP_ID), target, 2_061.4, &options)
            .await
            .with_rear_wall_guard();
        assert_eq!(leg.stop_short_m, 0.0);
        let _ = leg.look(&mut mock).await.unwrap();
        let state = leg.look(&mut mock).await.unwrap();
        assert!(
            matches!(state, LegState::Flying(_)),
            "expected Leap to engage with shortened stop margin before rear wall, got {state:?}"
        );
        assert!(
            (leg.stop_short_m - 1_800.0).abs() < 1.0,
            "wall 200 m behind target must set stop_short_m to 1,800 m (2 km before wall), got {}",
            leg.stop_short_m
        );
        assert!(leg.reach.is_none(), "reach must clear when stopping short of rear wall");
        assert!(leg.stops_before_rear_wall(), "the rest of the way must not count on a Leap that ends at the target");
    }

    #[tokio::test(start_paused = true)]
    async fn trim_extra_online_leaps_keeps_linked_and_scales_release_estimate() {
        assert!((estimate_release_delay_s(1) - RELEASE_DELAY_S).abs() < 1e-9);
        assert!((estimate_release_delay_s(4) - (RELEASE_DELAY_S + 3.0 * EXTRA_LEAP_RELEASE_S)).abs() < 1e-9);

        let mut mock = gmind_client::MockClient::new();
        mock.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 10, "type_name": "Leap", "online": true},
                {"module_id": 11, "type_name": "Leap", "online": true},
                {"module_id": 12, "type_name": "Leap", "online": true},
                {"module_id": 13, "type_name": "Leap", "online": true},
                {"module_id": 20, "type_name": "Leap Booster", "online": true},
                {"module_id": 21, "type_name": "Leap Twin Booster", "online": true},
            ]}),
        );
        // Modules 10 and 12 are linked to boosters 20 and 21; 11 and 13 are unlinked extras.
        mock.push_reply("list_module_links", json!({"modules": [{"module_id": 20, "role": "linked"}]}));
        mock.push_reply("list_module_links", json!({"modules": []}));
        mock.push_reply("list_module_links", json!({"modules": [{"module_id": 21, "role": "linked"}]}));
        mock.push_reply("list_module_links", json!({"modules": []}));
        mock.set_default("set_module_online", json!({"ok": true}));

        let opts = RunOptions::default();
        let trimmed = trim_extra_online_leaps(&mut mock, Some("ship-1"), &opts).await;
        assert_eq!(trimmed.remaining, 2, "must leave only the 2 booster-linked Leaps online");
        assert_eq!(trimmed.leap_id, Some(json!(10)), "must return a kept booster-linked Leap ID");
        assert_eq!(trimmed.offlined, 2);
        let offlined: Vec<u64> = mock
            .history()
            .iter()
            .filter(|c| c.command == "set_module_online" && c.arguments["online"] == false)
            .filter_map(|c| c.arguments["module_id"].as_u64())
            .collect();
        assert_eq!(offlined, vec![11, 13], "must offline only unlinked extra Leaps");
        assert!(
            (estimate_release_delay_s(trimmed.remaining) - (RELEASE_DELAY_S + EXTRA_LEAP_RELEASE_S))
                .abs()
                < 1e-9,
            "release estimate must reflect remaining 2 online Leaps"
        );

        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [500_000.0, 0.0, 5_000.0], 0.0);
        game.kept().unwrap().online_leaps = Some(("self-1".to_owned(), vec![10, 12]));
        assert!(
            (leap_release_delay_s(&mut game, Some("self-1"))
                - (RELEASE_DELAY_S + EXTRA_LEAP_RELEASE_S))
                .abs()
                < 1e-9,
            "leap_release_delay_s must scale with kept.online_leaps before a measured release"
        );
        game.kept().unwrap().leap_release_s = Some(("self-1".to_owned(), 2.6));
        assert!(
            (leap_release_delay_s(&mut game, Some("self-1")) - 2.6).abs() < 1e-9,
            "measured kept.leap_release_s must take precedence over online_leaps count"
        );

        // Without any online boosters, keep only the first online Leap and offline all spares.
        let mut unboosted = gmind_client::MockClient::new();
        unboosted.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 30, "type_name": "Leap", "online": true},
                {"module_id": 31, "type_name": "Leap", "online": true},
                {"module_id": 32, "type_name": "Leap", "online": true},
            ]}),
        );
        unboosted.set_default("set_module_online", json!({"ok": true}));
        let unboosted_trim = trim_extra_online_leaps(&mut unboosted, Some("ship-2"), &opts).await;
        assert_eq!(unboosted_trim.remaining, 1, "unboosted ship must keep only 1 online Leap");
        assert_eq!(unboosted_trim.leap_id, Some(json!(30)));
        let unboosted_off: Vec<u64> = unboosted
            .history()
            .iter()
            .filter(|c| c.command == "set_module_online" && c.arguments["online"] == false)
            .filter_map(|c| c.arguments["module_id"].as_u64())
            .collect();
        assert_eq!(unboosted_off, vec![31, 32]);

        // Linked Leap (12) is NOT the one parse_fitted_modules names (10, the first online Leap):
        // trim offlines 10 and 11, returns 12, and LeapLeg activates 12 (still online, never 10).
        let modules_3 = json!({"modules": [
            {"module_id": 10, "type_name": "Leap", "online": true},
            {"module_id": 11, "type_name": "Leap", "online": true},
            {"module_id": 12, "type_name": "Leap", "online": true},
            {"module_id": 20, "type_name": "Leap Booster", "online": true},
        ]});
        let parsed = ghost_world::wire::parse_fitted_modules(&modules_3);
        assert_eq!(parsed.leap_module_id, Some(json!(10)), "fixture expects parse_fitted_modules to pick first Leap");
        let mut linked_last = gmind_client::MockClient::new();
        linked_last.set_default("list_modules", modules_3);
        linked_last.push_reply("list_module_links", json!({"modules": []}));
        linked_last.push_reply("list_module_links", json!({"modules": []}));
        linked_last.push_reply("list_module_links", json!({"modules": [{"module_id": 20, "role": "linked"}]}));
        linked_last.set_default("set_module_online", json!({"ok": true}));
        linked_last.set_default("get_ship_stats", json!({"sections": []}));
        linked_last.set_default(
            "get_ship_state",
            json!({
                "in_space": true, "ball_id": "self-1", "position": [0.0, 0.0, 0.0],
                "velocity": [0.0, 0.0, 0.0], "forward": [1.0, 0.0, 0.0],
                "speed": 0.0, "max_speed": 60.0
            }),
        );
        linked_last.set_default(
            "get_flight_input",
            json!({"forward": [1.0, 0.0, 0.0], "guided": {"flight": "fly_to"}}),
        );
        linked_last.set_default("look_around", json!({"looks": [{"name": "ahead", "direction": [1.0, 0.0, 0.0], "distance": null}]}));
        linked_last.set_default("fly_to", json!({"ok": true}));
        linked_last.set_default("activate_module", json!({"ok": true}));
        let trim_3 = trim_extra_online_leaps(&mut linked_last, Some("self-1"), &opts).await;
        let chosen = trim_3.leap_id.or(parsed.leap_module_id).unwrap();
        assert_eq!(chosen, json!(12), "must choose the still-online linked Leap 12, not offlined 10");
        let mut leg = LeapLeg::toward(&mut linked_last, chosen, [20_000.0, 0.0, 0.0], 50.0, &opts).await;
        let _ = leg.look(&mut linked_last).await.unwrap();
        let _ = leg.look(&mut linked_last).await.unwrap();
        let offlined_3: Vec<u64> = linked_last
            .history()
            .iter()
            .filter(|c| c.command == "set_module_online" && c.arguments["online"] == false)
            .filter_map(|c| c.arguments["module_id"].as_u64())
            .collect();
        assert_eq!(offlined_3, vec![10, 11]);
        let activated: Vec<u64> = linked_last
            .history()
            .iter()
            .filter(|c| c.command == "activate_module")
            .filter_map(|c| c.arguments["module_id"].as_u64())
            .collect();
        assert_eq!(activated, vec![12], "activated module must be the still-online linked Leap 12");

        // When no booster links are reported, trim caches the result in Kept and does not re-query
        // list_modules / list_module_links on subsequent legs until online_leaps changes.
        let mut cached_game = LeapGame::new([500_000.0, 0.0, 0.0], [500_000.0, 0.0, 20_000.0], 0.0);
        cached_game.mock.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 10, "type_name": "Leap", "online": true},
                {"module_id": 11, "type_name": "Leap", "online": true},
                {"module_id": 20, "type_name": "Leap Booster", "online": true},
            ]}),
        );
        cached_game.mock.set_default("list_module_links", json!({"modules": []}));
        cached_game.kept().unwrap().online_leaps = Some(("self-1".to_owned(), vec![10, 11]));
        let first_try = trim_extra_online_leaps(&mut cached_game, Some("self-1"), &opts).await;
        assert_eq!(first_try.remaining, 2);
        let calls_after_first = cached_game.mock.history().len();
        let second_try = trim_extra_online_leaps(&mut cached_game, Some("self-1"), &opts).await;
        assert_eq!(second_try.remaining, 2);
        assert_eq!(
            cached_game.mock.history().len(),
            calls_after_first,
            "second trim call with unchanged online_leaps must make zero extra RPCs"
        );

        // kept_online_leap_id picks the remembered preferred ID only when it is still in
        // online_leaps, ignores stale offlined fallbacks, and falls back to an online ID when
        // a detached section removed the remembered Leap.
        assert_eq!(
            kept_online_leap_id(&mut cached_game, Some("self-1"), Some(json!(11))),
            Some(json!(11))
        );
        cached_game.kept().unwrap().leaps_trimmed =
            Some(("self-1".to_owned(), vec![10, 11], Some(10), 1));
        assert_eq!(
            kept_online_leap_id(&mut cached_game, Some("self-1"), Some(json!(11))),
            Some(json!(10))
        );
        // Stale fallback (99, offlined earlier) is replaced by still-online 10.
        cached_game.kept().unwrap().online_leaps = Some(("self-1".to_owned(), vec![10]));
        assert_eq!(
            kept_online_leap_id(&mut cached_game, Some("self-1"), Some(json!(99))),
            Some(json!(10))
        );
        // Detached section replaced 10 with 202: stale leaps_trimmed (10) is ignored for online 202.
        cached_game.kept().unwrap().online_leaps = Some(("self-1".to_owned(), vec![202]));
        assert_eq!(
            kept_online_leap_id(&mut cached_game, Some("self-1"), Some(json!(202))),
            Some(json!(202))
        );
        assert_eq!(
            cached_game.mock.history().len(),
            calls_after_first,
            "kept_online_leap_id must never make RPCs"
        );

        // When a Leap loses thrust before the release order (e.g. capacitor runs dry), Phase::Hold
        // does not arm release measurement, preserving a previously measured slow release delay.
        let mut dry_game = LeapGame::new([500_000.0, 0.0, 0.0], [500_000.0, 0.0, 40_000.0], 0.0);
        dry_game.kept().unwrap().online_leaps =
            Some(("self-1".to_owned(), vec![1, 2, 3, 4, 5, 6, 7, 8, 9]));
        dry_game.kept().unwrap().leap_release_s = Some(("self-1".to_owned(), 2.4));
        let mut dry_leg =
            LeapLeg::toward(&mut dry_game, json!(LEAP_ID), [500_000.0, 0.0, 40_000.0], 50.0, &opts)
                .await;
        dry_leg.enter(Phase::Hold);
        dry_leg.looks = STALLED_LOOKS;
        let _ = dry_leg.look(&mut dry_game).await.unwrap();
        assert_eq!(
            dry_leg.release_ordered_at, None,
            "Leap ending before release order must not arm release delay measurement"
        );
        let _ = dry_leg.look(&mut dry_game).await.unwrap();
        assert_eq!(
            dry_game.kept().unwrap().leap_release_s.as_ref().map(|(_, s)| *s),
            Some(2.4),
            "Leap ending before release order must preserve existing measured leap_release_s"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn point_leap_applies_and_clears_kept_leap_reply_s() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [500_000.0, 12_000.0, 0.0], 0.0);
        game.set_leap_speed(14_000.0);
        game.release_reply_s = Some(0.25);

        // First 12 km point Leap measures slow 0.25 s deactivate_module reply latency.
        let opts = RunOptions::default();
        let mut leg1 = LeapLeg::into(&mut game, json!(LEAP_ID), [500_000.0, 12_000.0, 0.0], 6_500.0, &opts).await;
        while let LegState::Flying(wait) | LegState::Coasting(wait) = leg1.look(&mut game).await.unwrap() {
            tokio::time::advance(wait).await;
        }
        let recorded = game.kept().unwrap().leap_reply_s.as_ref().map(|(_, s)| *s).unwrap_or(0.0);
        assert!(
            (recorded - 0.25).abs() < 0.02,
            "slow 0.25 s deactivate_module reply must be recorded in Kept::leap_reply_s, got {recorded:.3}"
        );

        // Second 12 km point Leap (reach = None) applies Kept::leap_reply_s (0.25 s) to release
        // timing so a 14 km/s ship lands within 800 m of target instead of overshooting by ~2 km.
        let target2 = add(game.position, [0.0, 12_000.0, 0.0]);
        let mut leg2 = LeapLeg::into(&mut game, json!(LEAP_ID), target2, 14_000.0, &opts).await;
        while let LegState::Flying(wait) | LegState::Coasting(wait) = leg2.look(&mut game).await.unwrap() {
            tokio::time::advance(wait).await;
        }
        assert!(
            (leg2.release_delay_s - 0.25).abs() < 0.02,
            "point Leap must adopt Kept::leap_reply_s, got {:.3}",
            leg2.release_delay_s
        );
        let rest2 = add(game.position, scale(game.velocity, leg2.tau_s));
        let err2 = norm(sub(rest2, target2));
        assert!(
            err2 < 800.0,
            "14 km/s point Leap with 0.25 s reply timing must rest within 800 m of target, got {err2:.0} m"
        );

        // Third point Leap with fast 0.12 s reply clears stale Kept::leap_reply_s.
        game.release_reply_s = Some(0.12);
        let target3 = add(game.position, [0.0, 12_000.0, 0.0]);
        let mut leg3 = LeapLeg::into(&mut game, json!(LEAP_ID), target3, 14_000.0, &opts).await;
        while let LegState::Flying(wait) | LegState::Coasting(wait) = leg3.look(&mut game).await.unwrap() {
            tokio::time::advance(wait).await;
        }
        assert!(
            game.kept().unwrap().leap_reply_s.is_none(),
            "fast 0.12 s deactivate_module reply must clear stale Kept::leap_reply_s, got {:?}",
            game.kept().unwrap().leap_reply_s
        );
    }

    #[tokio::test(start_paused = true)]
    async fn push_for_probe_seeds_kept_leap_reply_s_on_slow_server_before_leap_1_ends() {
        struct SlowReadGame {
            game: LeapGame,
            extra_read_s: f64,
        }

        impl GhostClient for SlowReadGame {
            type Beside = <LeapGame as GhostClient>::Beside;

            async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
                if command == "get_ship_state" && self.extra_read_s > 0.0 {
                    tokio::time::advance(Duration::from_secs_f64(self.extra_read_s)).await;
                }
                self.game.call(command, arguments).await
            }

            async fn beside(&self) -> Result<Self::Beside> {
                self.game.beside().await
            }

            async fn call_batch(&mut self, calls: &[(&str, Value)]) -> Result<Vec<Result<Value>>> {
                self.game.call_batch(calls).await
            }

            async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
                self.game.wait_event(names, timeout).await
            }

            async fn try_claim(&mut self, controller_id: &str, ttl_s: u32) -> Result<Value> {
                self.game.try_claim(controller_id, ttl_s).await
            }

            async fn release(&mut self) -> Result<()> {
                self.game.release().await
            }

            fn holds_lease(&self) -> bool {
                self.game.holds_lease()
            }

            fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
                self.game.kept()
            }

            fn since_landing(&self) -> Option<Duration> {
                self.game.since_landing()
            }

            fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>> {
                self.game.recent_events(name, within)
            }

            fn set_harmless(&self, ships: std::collections::HashSet<String>) {
                self.game.set_harmless(ships);
            }

            fn is_in_front(&self) -> Option<bool> {
                self.game.is_in_front()
            }
        }

        // Distance 9.5 km (< 1.5 s at the 6.5 km/s estimate) enters push_for on Leap 1.
        let target = [500_000.0, 9_500.0, 0.0];
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], target, 0.0);
        game.set_leap_speed(14_000.0);
        game.release_reply_s = Some(0.25);
        // Simulate a slow-reply server where `get_ship_state` takes ~0.25 s (READ_S 0.015 + 0.235).
        let mut slow = SlowReadGame {
            game,
            extra_read_s: 0.235,
        };
        let opts = RunOptions::default();
        let mut leg1 = LeapLeg::into(&mut slow, json!(LEAP_ID), target, 6_500.0, &opts).await;
        while let LegState::Flying(wait) | LegState::Coasting(wait) = leg1.look(&mut slow).await.unwrap() {
            tokio::time::advance(wait).await;
        }
        assert!(
            (leg1.release_delay_s - 0.25).abs() < 0.03,
            "Leap 1 push_for probe must raise release_delay_s to ~0.25 s before release, got {:.3}",
            leg1.release_delay_s
        );
        let kept_reply = slow
            .game
            .kept()
            .unwrap()
            .leap_reply_s
            .as_ref()
            .map(|(_, s)| *s)
            .unwrap_or(0.0);
        assert!(
            (kept_reply - 0.25).abs() < 0.03,
            "Leap 1 push_for probe must seed Kept::leap_reply_s to ~0.25 s, got {kept_reply:.3}"
        );
        let rest1 = add(slow.game.position, scale(slow.game.velocity, leg1.tau_s));
        let err1 = norm(sub(rest1, target));
        assert!(
            err1 < 800.0,
            "Leap 1 on a 14 km/s ship with 0.25 s server reply must land within 800 m (not overshoot by ~2 km), got {err1:.0} m"
        );
    }

    struct ScriptedCoastGame {
        states: std::collections::VecDeque<(f64, f64)>,
        deactivates: usize,
        stops: usize,
    }

    impl GhostClient for ScriptedCoastGame {
        type Beside = Self;
        async fn call(&mut self, command: &str, _arguments: Value) -> Result<Value> {
            match command {
                "get_ship_state" => {
                    let (max_speed, speed) = self.states.pop_front().unwrap_or((76.0, 0.0));
                    Ok(json!({
                        "ball_id": "self-1",
                        "position": [0.0, 0.0, 0.0],
                        "velocity": [speed, 0.0, 0.0],
                        "speed": speed,
                        "max_speed": max_speed,
                    }))
                }
                "deactivate_module" => {
                    self.deactivates += 1;
                    Ok(json!({"issued": true}))
                }
                "stop" => {
                    self.stops += 1;
                    Ok(json!({"issued": true}))
                }
                _ => Ok(json!({})),
            }
        }
        async fn beside(&self) -> Result<Self::Beside> {
            anyhow::bail!("unused")
        }
        async fn wait_event(&mut self, _names: &[&str], timeout: Duration) -> Result<Option<Value>> {
            tokio::time::advance(timeout).await;
            Ok(None)
        }
        async fn try_claim(&mut self, _controller_id: &str, _ttl_s: u32) -> Result<Value> {
            Ok(json!({}))
        }
        async fn release(&mut self) -> Result<()> {
            Ok(())
        }
        fn holds_lease(&self) -> bool {
            true
        }
        fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
            None
        }
        fn since_landing(&self) -> Option<Duration> {
            None
        }
        fn recent_events(&self, _name: &str, _within: Duration) -> Option<Vec<Value>> {
            None
        }
        fn set_harmless(&self, _ships: std::collections::HashSet<String>) {}
        fn is_in_front(&self) -> Option<bool> {
            None
        }
    }

    #[tokio::test(start_paused = true)]
    async fn coast_resends_at_once_when_limit_dips_low_then_rises_back() {
        let mut game = ScriptedCoastGame {
            states: std::collections::VecDeque::from([
                (76.0, 250.0),
                (7_200.0, 250.0),
                (7_200.0, 250.0),
                (76.0, 10.0),
            ]),
            deactivates: 0,
            stops: 0,
        };
        let opts = RunOptions::default();
        let mut leg = LeapLeg::into(&mut game, json!(LEAP_ID), [50_000.0, 0.0, 0.0], 7_200.0, &opts).await;
        leg.phase = Phase::Coast;
        leg.last_release = Some(Instant::now());
        leg.release_ordered_at = Some(Instant::now());
        leg.release_saw_low = false;
        leg.release_resent_after_low = false;

        // Dip below Leap speed marks release_saw_low without resending.
        let s1 = leg.look(&mut game).await.unwrap();
        assert!(matches!(s1, LegState::Coasting(_)), "{s1:?}");
        assert!(leg.release_saw_low);
        assert_eq!((game.deactivates, game.stops), (0, 0));

        // Rising back to Leap speed immediately resends deactivate_module + stop once.
        let s2 = leg.look(&mut game).await.unwrap();
        assert!(matches!(s2, LegState::Coasting(_)), "{s2:?}");
        assert!(leg.release_resent_after_low);
        assert_eq!((game.deactivates, game.stops), (1, 1));

        // Staying high on the next look does not resend again on every look.
        let s3 = leg.look(&mut game).await.unwrap();
        assert!(matches!(s3, LegState::Coasting(_)), "{s3:?}");
        assert_eq!((game.deactivates, game.stops), (1, 1));

        // Dropping low below AT_REST_MPS finishes the leg.
        let s4 = leg.look(&mut game).await.unwrap();
        assert!(matches!(s4, LegState::Over), "{s4:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn coast_does_not_end_while_limit_is_leaping_even_below_at_rest() {
        let mut game = ScriptedCoastGame {
            states: std::collections::VecDeque::from([(7_200.0, 12.0)]),
            deactivates: 0,
            stops: 0,
        };
        let opts = RunOptions::default();
        let mut leg = LeapLeg::into(&mut game, json!(LEAP_ID), [50_000.0, 0.0, 0.0], 7_200.0, &opts).await;
        leg.phase = Phase::Coast;
        leg.last_release = Some(Instant::now());
        leg.release_ordered_at = Some(Instant::now());

        let state = leg.look(&mut game).await.unwrap();
        assert!(
            matches!(state, LegState::Coasting(_)),
            "limit at Leap speed below AT_REST_MPS must keep coasting, got {state:?}"
        );
    }

    #[tokio::test]
    async fn trim_extra_online_leaps_keeps_multiple_requested_leaps() {
        let ten_leaps = json!({"modules": (100..110).map(|id| json!({
            "module_id": id,
            "type_name": "Leap",
            "online": true,
        })).collect::<Vec<_>>()});
        let mut mock = gmind_client::MockClient::new();
        mock.set_default("list_modules", ten_leaps);
        mock.set_default("set_module_online", json!({"ok": true}));

        let opts = RunOptions {
            max_online_leaps: Some(3),
            ..RunOptions::default()
        };
        let trimmed = trim_extra_online_leaps(&mut mock, Some("ship-heavy"), &opts).await;
        assert_eq!(trimmed.remaining, 3, "heavy ship requesting 3 Leaps must keep 3 online");
        assert_eq!(trimmed.offlined, 7, "must switch off the 7 spare Leaps");
        let offlined: Vec<u64> = mock
            .history()
            .iter()
            .filter(|c| c.command == "set_module_online" && c.arguments["online"] == false)
            .filter_map(|c| c.arguments["module_id"].as_u64())
            .collect();
        assert_eq!(offlined, (103..110).collect::<Vec<_>>());

        // With an online booster linked only to Leap 105, keep 105 plus 2 more to satisfy 3.
        let mut boosted = gmind_client::MockClient::new();
        let mut mods: Vec<Value> = (100..110)
            .map(|id| json!({"module_id": id, "type_name": "Leap", "online": true}))
            .collect();
        mods.push(json!({"module_id": 200, "type_name": "Leap Booster", "online": true}));
        boosted.set_default("list_modules", json!({"modules": mods}));
        for id in 100..110 {
            let reply = if id == 105 {
                json!({"modules": [{"module_id": 200, "role": "linked"}]})
            } else {
                json!({"modules": []})
            };
            boosted.push_reply("list_module_links", reply);
        }
        boosted.set_default("set_module_online", json!({"ok": true}));

        let trimmed_b = trim_extra_online_leaps(&mut boosted, Some("ship-heavy-b"), &opts).await;
        assert_eq!(trimmed_b.remaining, 3);
        assert_eq!(trimmed_b.leap_id, Some(json!(105)), "preferred Leap must be the linked one");
        assert_eq!(trimmed_b.offlined, 7);
        let offlined_b: Vec<u64> = boosted
            .history()
            .iter()
            .filter(|c| c.command == "set_module_online" && c.arguments["online"] == false)
            .filter_map(|c| c.arguments["module_id"].as_u64())
            .collect();
        assert!(
            !offlined_b.contains(&105) && !offlined_b.contains(&100) && !offlined_b.contains(&101),
            "must keep linked Leap 105 and top up with 100 and 101: offlined={offlined_b:?}"
        );

        // When 2 booster-linked Leaps exceed want_keep (default 1), a second trim call with
        // unchanged online_leaps must hit the Kept::leaps_trimmed cache and make zero RPCs.
        let mut two_linked = LeapGame::new([500_000.0, 0.0, 0.0], [500_000.0, 0.0, 20_000.0], 0.0);
        two_linked.mock.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 10, "type_name": "Leap", "online": true},
                {"module_id": 11, "type_name": "Leap", "online": true},
                {"module_id": 20, "type_name": "Leap Booster", "online": true},
            ]}),
        );
        two_linked
            .mock
            .set_default("list_module_links", json!({"modules": [{"module_id": 20, "role": "linked"}]}));
        let default_opts = RunOptions::default();
        let first = trim_extra_online_leaps(&mut two_linked, Some("self-1"), &default_opts).await;
        assert_eq!(first.remaining, 2);
        let calls_after_first = two_linked.mock.history().len();
        let second = trim_extra_online_leaps(&mut two_linked, Some("self-1"), &default_opts).await;
        assert_eq!(second.remaining, 2);
        assert_eq!(
            two_linked.mock.history().len(),
            calls_after_first,
            "booster-linked Leaps exceeding want_keep must not re-query RPCs on subsequent ticks"
        );
    }
}
