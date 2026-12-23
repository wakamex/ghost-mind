//! Multi-lookout guarded `WreckRound` salvage executor.
//!
//! Loots the wrecks in view within `nearby_m`, then goes from lookout to lookout: at each it scans
//! every beacon and loots what it has found, nearest first, before moving on. One list holds the
//! wrecks of the whole round, and each is visited once, whatever comes of it. Wrecks guarded by NPC
//! raiders within 40 km are skipped, dead raiders are looted when they lie close by, cheap junk
//! makes room via `make_loot_room` and stays where it was thrown out, and the round ends at
//! `return_to`. A leg longer than `cast_over_m` goes by cast, and the ship flies only what is left after
//! landing.
//!
//! A scan shows wrecks at any distance about 1.1 s after it starts, and may stop showing them 3.3 s
//! later, long before it ends. So the round looks whenever something comes into view during a scan, and
//! goes by the place it saw. A cast takes about the same fuel at any distance, so a wreck that takes one
//! waits until the last lookout has been scanned: then it may be within Leap reach, the lookouts have had
//! their fuel, and the best of the far ones goes first. That can be 10 minutes after the round saw it, and the
//! game may have put out other wrecks since. So the round scans toward it once more before it casts there.
//!
//! A lookout or wreck that no cast or flight reaches is left out. A round that repeats outlives every other error
//! and every escape: the daemon keeps what it has found, brings the ship home and flies the next one when it is due.

use crate::daemon::NeedsAnswers;
use crate::exec::ExecContext;
use crate::exec::cast::execute_cast;
use crate::exec::dock::{execute_refuel, loot_with_room};
use crate::exec::escape::handle_inflight_abort;
use crate::exec::harvest::start_scan;
use crate::exec::nav::{
    NoWay, rest_in_reach_m, safe_unit_toward, travel_into_reach, travel_point_multihop,
};
use crate::resolve::parse_vec3;
use crate::runner::RunOptions;
use crate::safety::{SafetyVerdict, evaluate_inflight, read_safety_snapshot};
use crate::step::WreckLookout;
use anyhow::{Context, Result};
use ghost_world::shapes::{Vec3, add, norm, parse_id_string, scale, sub};
use gmind_client::GhostClient;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::sync::{Mutex, MutexGuard};
use tokio::time::Instant;

/// Default NPC raider skip radius (m) around a wreck inside `WreckRound`.
pub const WRECK_RAIDER_SKIP_RANGE_M: f64 = 40_000.0;
/// Default fuel reserve floor (kg) maintained before launching out to a lookout.
pub const DEFAULT_FUEL_FLOOR_KG: f64 = 350.0;
/// Default nearby pre-loot sweep radius (m).
pub const DEFAULT_NEARBY_WRECK_SWEEP_M: f64 = 160_000.0;
/// Distance threshold (m) above which a cast leg beats multi-hop Leap.
pub const DEFAULT_CAST_OVER_M: f64 = 370_000.0;
/// How close the ship goes to a wreck. `loot` reaches 2.5 km, measured between surfaces.
pub const DEFAULT_LOOT_STANDOFF_M: f64 = 2_400.0;
/// Farthest a dead raider may lie to be looted, and how much nearer than a wreck of a known type it
/// has to be to go first.
const DEAD_RAIDER_DETOUR_M: f64 = 40_000.0;
/// Farther than anything the game lists around the ship.
const EVERYWHERE_M: f64 = 1.0e9;
/// The shortest time from one exchange of a system's wrecks to the next. The game puts out new ones everywhere in the
/// system at once, 63 to 71 minutes after the last time, and nothing tells of it from afar. The time stays about the
/// same until the server restarts. Rounds that come more often than the exchanges find nothing new once in a while.
/// Those that come less often fall back until one after another runs into an exchange and misses some of the wrecks.
const EXCHANGE_MS: u64 = 63 * 60_000;
/// Time after the start of a round that met no new wrecks until the next, because it came too early. That puts the
/// ones after it between two exchanges, with time to wait for the ship before the next. No round comes any sooner.
const SOONEST_MS: u64 = 40 * 60_000;

/// Expected salvage score (Feral Data equivalents) by container type name.
pub fn expected_wreck_yield(type_name: &str) -> f64 {
    let low = type_name.to_ascii_lowercase();
    if low == "spilled cargo" {
        // What a dead raider leaves. Its worth is unknown, so it ranks below the rest.
        0.5
    } else if low.contains("military") || low.contains("expedition") {
        4.0
    } else if low.contains("miner") || low.contains("scout") || low.contains("industrial") {
        2.5
    } else if low.contains("freighter") || low.contains("cargo") {
        1.5
    } else {
        2.0
    }
}

/// Estimates expected salvage per minute for reaching a wreck at `dist_m` away.
pub fn wreck_fd_per_min(type_name: &str, dist_m: f64, cast_over_m: f64) -> f64 {
    let yield_fd = expected_wreck_yield(type_name);
    let travel_s = if dist_m > cast_over_m {
        115.0
    } else {
        (dist_m / 3_500.0).max(15.0) + 15.0
    };
    yield_fd / (travel_s / 60.0)
}

async fn nearby_raider_within(client: &mut impl GhostClient, range_m: f64) -> Option<(String, f64)> {
    let ships = client.call("list_ships", json!({})).await.ok()?;
    ships["ships"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|s| {
            let is_npc = s["npc"].as_bool().unwrap_or(false)
                || s["category_id"].as_i64() == Some(11)
                || s["category_name"].as_str() == Some("Entity");
            let is_player = s["pilot_name"]
                .as_str()
                .is_some_and(|p| !p.trim().is_empty())
                && !s["npc"].as_bool().unwrap_or(false);
            is_npc && !is_player
        })
        .filter_map(|s| {
            let d = s["distance"].as_f64()?;
            if d > 0.0 && d <= range_m {
                let name = s["name"]
                    .as_str()
                    .filter(|n| !n.trim().is_empty())
                    .or_else(|| s["type_name"].as_str().filter(|n| !n.trim().is_empty()))
                    .unwrap_or("NPC raider")
                    .to_owned();
                Some((name, d))
            } else {
                None
            }
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

/// Ids of everything around the ship that is ours, or `None` when the game does not say.
pub(crate) async fn own_objects(client: &mut impl GhostClient) -> Option<HashSet<String>> {
    let query = json!({"mine": true, "distance": EVERYWHERE_M});
    let ours = client.call("list_nearby", query).await.ok()?;
    Some(ours["objects"].as_array()?.iter().filter_map(|obj| parse_id_string(&obj["ball_id"])).collect())
}

/// Parameters for `execute_wreck_round`.
pub struct WreckRoundParams<'a> {
    pub lookouts: &'a [WreckLookout],
    pub return_to: Option<[f64; 3]>,
    pub room: Option<f64>,
    pub standoff_m: Option<f64>,
    pub refuel: Option<bool>,
    pub fuel_floor_kg: Option<f64>,
    pub min_fd_per_min: Option<f64>,
    pub cast_over_m: Option<f64>,
    pub nearby_m: Option<f64>,
    pub scanner_id: Option<u64>,
}

/// What a round has found.
#[derive(Debug, Default, Serialize)]
struct Finds {
    #[serde(skip)]
    goal_id: Option<String>,
    visited: Vec<String>,
    new_wrecks: usize,
    total_looted: usize,
    raider_skipped: usize,
    /// Why each place was left out that the ship did not get to.
    left_out: Vec<String>,
}

/// What the round under way has found so far. An escape or an error can end its step, and the next try leaves out
/// the wrecks that this one has been to.
#[derive(Debug, Default)]
pub struct RoundSoFar(Mutex<Finds>);

impl RoundSoFar {
    /// The finds of the round that a goal flies. Those for any other are forgotten.
    fn of(&self, goal_id: Option<&str>) -> MutexGuard<'_, Finds> {
        let mut finds = self.0.lock().expect("nothing panics while holding it");
        if finds.goal_id.as_deref() != goal_id {
            *finds = Finds { goal_id: goal_id.map(str::to_owned), ..Finds::default() };
        }
        finds
    }

    /// Ends the round of a goal, and returns what it has found.
    pub(crate) fn end(&self, goal_id: Option<&str>) -> Value {
        json!(std::mem::take(&mut *self.of(goal_id)))
    }
}

/// When a round that repeats flies again.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct NextRound {
    /// The time (Unix ms) by which the system should have new wrecks.
    pub due_ms: u64,
    pub solar_system_id: u64,
    /// The wrecks that the rounds have been to since the last new ones came, for the next to leave out.
    pub known: Vec<String>,
    /// What the last round had found when it had to end early, until the ship has come home from it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended_early: Option<Value>,
}

impl NextRound {
    /// The round after one that began at `started_ms`, was the `last` one planned and found this.
    pub(crate) fn after(found: &Value, started_ms: u64, solar_system_id: u64, last: Option<Self>) -> Self {
        let mut known: Vec<String> = serde_json::from_value(found["visited"].clone()).unwrap_or_default();
        let (mut due_ms, seen) = last.map_or((started_ms, Vec::new()), |last| (last.due_ms, last.known));
        let soonest_ms = started_ms + SOONEST_MS;
        if found["new_wrecks"] == 0 {
            due_ms = soonest_ms;
            known.extend(seen);
        }
        // The pace goes by when each round was due, because one that had to wait for the ship tells nothing of when
        // the wrecks came.
        while due_ms < soonest_ms {
            due_ms += EXCHANGE_MS;
        }
        Self { due_ms, solar_system_id, known, ended_early: None }
    }

    /// Whether the round, or the way home from the last one, can go now, which it cannot from another system.
    pub(crate) fn is_due(&self, now_ms: u64, solar_system_id: u64) -> bool {
        (now_ms >= self.due_ms || self.ended_early.is_some()) && solar_system_id == self.solar_system_id
    }
}

/// Casts to `short_m` short of `point` when it is farther than `over_m`.
async fn cast_if_far(
    client: &mut impl GhostClient,
    point: Vec3,
    short_m: f64,
    over_m: f64,
    refuel: bool,
    options: &RunOptions,
    ctx: &ExecContext<'_>,
) -> Result<()> {
    let ship = client.call("get_ship_state", json!({})).await?;
    let here = parse_vec3(&ship["position"]).context("ship position unavailable")?;
    if norm(sub(point, here)) > over_m {
        let landing = add(point, scale(safe_unit_toward(point, here), short_m));
        let baseline = ctx.baseline_hull_damage;
        Box::pin(execute_cast(client, None, Some(landing), None, refuel, baseline, options)).await?;
    }
    Ok(())
}

/// A wreck still to visit.
struct Wreck {
    kind: String,
    position: Vec3,
    dead_raider: bool,
    /// Whether the game has put it out, and will put out others in its place.
    spawned: bool,
}

/// A round under way: how to fly it, the wrecks seen and not yet visited, and the score so far.
struct Round {
    room_m3: f64,
    standoff_m: f64,
    refuel: bool,
    fuel_floor_kg: f64,
    min_fd_per_min: f64,
    cast_over_m: f64,
    nearby_m: f64,
    scanner: Option<Value>,
    found: BTreeMap<String, Wreck>,
    /// The farthest that a wreck of each kind has shown.
    shown_m: BTreeMap<String, f64>,
    low_fuel: bool,
}

/// Notes a place that the ship could not get to. Any other error ends the round.
fn leave_out(err: anyhow::Error, ctx: &ExecContext<'_>) -> Result<()> {
    if !err.is::<NoWay>() {
        return Err(err);
    }
    so_far(ctx).left_out.push(format!("{err:#}"));
    Ok(())
}

fn so_far<'a>(ctx: &ExecContext<'a>) -> MutexGuard<'a, Finds> {
    ctx.options.round_so_far.of(ctx.options.active_goal_id.as_deref())
}

impl Round {
    /// Adds what can be looted within `range_m` to the wrecks to visit. The game leaves emptied
    /// wrecks out of this list. Returns the ids of all that is in view, if the game tells.
    async fn look_around(
        &mut self,
        client: &mut impl GhostClient,
        range_m: f64,
        ctx: &ExecContext<'_>,
    ) -> Option<HashSet<String>> {
        let ship = client.call("get_ship_state", json!({})).await.ok()?;
        let here = parse_vec3(&ship["position"])?;
        let overview = client.call("list_overview", json!({"lootable_only": true, "limit": 100})).await.ok()?;
        let objects = overview["objects"].as_array()?;
        // A can may be one that we threw out ourselves to make room, and the overview does not tell.
        let is_can = |obj: &Value| obj["group_name"] == "Cargo Container";
        let ours = if objects.iter().any(is_can) { own_objects(client).await } else { None };
        for obj in objects {
            let kind = obj["type_name"].as_str().unwrap_or("Spawn Container");
            let dead_raider = obj["group_name"] == "Wreck";
            let spawned = obj["group_name"] == "Spawn Container";
            let is_wreck = dead_raider
                || spawned
                || ["Wreck", "Container", "Cache"].iter().any(|word| kind.contains(word));
            if !is_wreck {
                continue;
            }
            let Some(dist_m) = obj["distance"].as_f64() else {
                continue;
            };
            let shown_m = self.shown_m.entry(kind.to_owned()).or_default();
            *shown_m = shown_m.max(dist_m);
            if dist_m > range_m {
                continue;
            }
            let Some(id) = parse_id_string(&obj["ball_id"]) else {
                continue;
            };
            if ctx.emptied_containers.contains(&id) || self.found.contains_key(&id) {
                continue;
            }
            if is_can(obj) && ours.as_ref().is_none_or(|ours| ours.contains(&id)) {
                continue;
            }
            let position = if let Ok(d) = client.call("get_direction", json!({"ball_id": id})).await
                && let Some(dir) = parse_vec3(&d["direction"])
            {
                let dist = d["centre_distance"]
                    .as_f64()
                    .or_else(|| d["distance"].as_f64())
                    .or_else(|| obj["distance"].as_f64())
                    .unwrap_or(0.0);
                add(here, scale(dir, dist))
            } else {
                here
            };
            let system = ship["solar_system_id"].as_u64().unwrap_or(0);
            if ctx.options.check_destination(system, position).is_ok() {
                self.found.insert(id, Wreck { kind: kind.to_owned(), position, dead_raider, spawned });
            }
        }
        Some(objects.iter().filter_map(|obj| parse_id_string(&obj["ball_id"])).collect())
    }

    /// Scans from `here` toward `place` and looks whenever something comes into view, until the wreck `wanted` does.
    /// Returns whether the scan ran to its end without it.
    async fn scan_toward(
        &mut self,
        client: &mut impl GhostClient,
        here: Vec3,
        place: Vec3,
        wanted: Option<&str>,
        ctx: &mut ExecContext<'_>,
    ) -> Result<bool> {
        // What a scan shows may drop out of view a second later, and a look that is answered after that misses it.
        let _looks = NeedsAnswers::new(ctx.options.signals.as_ref());
        let aim = safe_unit_toward(here, place);
        let cone = json!({"module_id": self.scanner, "angle": 45.0, "x": aim[0], "y": aim[1], "z": aim[2]});
        let longest = start_scan(client, cone, ctx).await.unwrap_or_default();
        let ends = Instant::now() + longest;
        loop {
            let news = ["scan_finished", "object_added"];
            let event = ctx.watch(client, &news, ends - Instant::now(), "scanning").await?.unwrap_or_default();
            let in_view = self.look_around(client, f64::INFINITY, ctx).await.unwrap_or_default();
            if wanted.is_some_and(|id| in_view.contains(id)) {
                return Ok(false);
            }
            if event["event"] != "object_added" {
                return Ok(event["payload"]["outcome"] == "finished");
            }
        }
    }

    /// Whether a wreck seen before is no longer there. That it is out of view says nothing, because all that a scan
    /// shows drops out of view some seconds later. But a scan toward it shows it again, unless it is farther than
    /// its kind shows: small wrecks do not show from as far as others.
    async fn has_gone(
        &mut self,
        client: &mut impl GhostClient,
        here: Vec3,
        id: &str,
        ctx: &mut ExecContext<'_>,
    ) -> Result<bool> {
        let Wreck { ref kind, position, .. } = self.found[id];
        let shows_from_here = self.shown_m.get(kind).is_some_and(|far_m| norm(sub(position, here)) <= *far_m);
        Ok(self.scanner.is_some()
            && shows_from_here
            && self.scan_toward(client, here, position, Some(id), ctx).await?)
    }

    /// The wreck to visit next from `here`: the nearest, with dead raiders only from close by. Those that
    /// take a cast come last, the best first, and not while there are `lookouts_ahead`.
    fn next(
        &self,
        here: Vec3,
        lookouts_ahead: bool,
        ctx: &ExecContext<'_>,
    ) -> Option<(String, Vec3)> {
        self.found
            .iter()
            .filter(|(id, _)| !ctx.emptied_containers.contains(*id))
            .filter_map(|(id, wreck)| {
                let dist = norm(sub(wreck.position, here));
                let worth = wreck_fd_per_min(&wreck.kind, dist, self.cast_over_m);
                let behind = if wreck.dead_raider { DEAD_RAIDER_DETOUR_M } else { 0.0 };
                let by_cast = dist > self.cast_over_m;
                let wanted = worth >= self.min_fd_per_min
                    && (!wreck.dead_raider || dist <= DEAD_RAIDER_DETOUR_M)
                    && !(by_cast && lookouts_ahead);
                let value = if by_cast { expected_wreck_yield(&wreck.kind) } else { f64::INFINITY };
                wanted.then(|| (value, dist + behind, id.clone(), wreck.position))
            })
            .min_by(|a, b| b.0.total_cmp(&a.0).then(a.1.total_cmp(&b.1)))
            .map(|(_, _, id, position)| (id, position))
    }

    /// Visits and loots the wrecks found so far and those that come into view on the way.
    async fn loot_found(
        &mut self,
        client: &mut impl GhostClient,
        lookouts_ahead: bool,
        ctx: &mut ExecContext<'_>,
    ) -> Result<()> {
        while !self.found.is_empty() {
            let snap = read_safety_snapshot(client, &ctx.limits).await?;
            let here = snap.position.unwrap_or([0.0; 3]);
            let Some((id, position)) = self.next(here, lookouts_ahead, ctx) else {
                break;
            };
            if snap.fuel.is_some_and(|kg| kg < self.fuel_floor_kg) {
                self.low_fuel = true;
                break;
            }
            let by_cast = norm(sub(position, here)) > self.cast_over_m;
            if by_cast && self.has_gone(client, here, &id, ctx).await? {
                let wreck = self.found.remove(&id).expect("chosen from there");
                so_far(ctx).left_out.push(format!("a scan no longer shows the {}", wreck.kind));
                continue;
            }
            if self.found.remove(&id).is_some_and(|wreck| wreck.spawned) {
                so_far(ctx).new_wrecks += 1;
            }
            // Never found again, because a wreck that cannot be looted stays in view.
            ctx.emptied_containers.insert(id.clone());
            so_far(ctx).visited.push(id.clone());

            let beside_m = rest_in_reach_m(self.standoff_m);
            let options = ctx.options;
            let mut there =
                cast_if_far(client, position, beside_m, self.cast_over_m, self.refuel, options, ctx).await;
            if there.is_ok() {
                there = travel_into_reach(client, position, self.standoff_m, ctx).await.map(drop);
            }
            if let Err(err) = there {
                leave_out(err, ctx)?;
                continue;
            }

            if nearby_raider_within(client, WRECK_RAIDER_SKIP_RANGE_M).await.is_some() {
                so_far(ctx).raider_skipped += 1;
                continue;
            }
            if loot_with_room(client, &id, self.room_m3, ctx).await? {
                so_far(ctx).total_looted += 1;
            }
            if self.nearby_m > 0.0 {
                self.look_around(client, self.nearby_m, ctx).await;
            }
        }
        Ok(())
    }
}

/// Executes `Step::WreckRound`.
pub async fn execute_wreck_round(
    client: &mut impl GhostClient,
    params: &WreckRoundParams<'_>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let mut round = Round {
        room_m3: params.room.unwrap_or(60.0),
        standoff_m: params.standoff_m.unwrap_or(DEFAULT_LOOT_STANDOFF_M),
        refuel: params.refuel != Some(false),
        fuel_floor_kg: params.fuel_floor_kg.unwrap_or(DEFAULT_FUEL_FLOOR_KG),
        min_fd_per_min: params.min_fd_per_min.unwrap_or(0.0),
        cast_over_m: params.cast_over_m.unwrap_or(DEFAULT_CAST_OVER_M),
        nearby_m: params.nearby_m.unwrap_or(DEFAULT_NEARBY_WRECK_SWEEP_M),
        scanner: None,
        found: BTreeMap::new(),
        shown_m: BTreeMap::new(),
        low_fuel: false,
    };
    ctx.emptied_containers.extend(ctx.options.known_wrecks.iter().cloned());
    ctx.emptied_containers.extend(so_far(ctx).visited.iter().cloned());

    round.scanner = if let Some(id) = params.scanner_id {
        Some(json!(id))
    } else {
        client
            .call("list_modules", json!({}))
            .await
            .ok()
            .and_then(|mods| {
                mods["modules"]
                    .as_array()?
                    .iter()
                    .find(|m| {
                        m["type_name"]
                            .as_str()
                            .is_some_and(|n| n.eq_ignore_ascii_case("Directional Scanner"))
                    })
                    .and_then(|m| m.get("module_id").cloned())
            })
    };
    if !params.lookouts.is_empty() && round.scanner.is_none() {
        anyhow::bail!("wreck_round with lookouts requires an installed Directional Scanner");
    }

    if round.refuel {
        let _ = execute_refuel(client, None, None, None, None, ctx).await;
    }

    if round.nearby_m > 0.0 {
        round.look_around(client, round.nearby_m, ctx).await;
        round.loot_found(client, !params.lookouts.is_empty(), ctx).await?;
    }

    for (i, lookout) in params.lookouts.iter().enumerate() {
        if round.low_fuel {
            break;
        }
        let snap = read_safety_snapshot(client, &ctx.limits).await?;
        if let SafetyVerdict::Refuse(reasons) =
            evaluate_inflight(&snap, ctx.baseline_hull_damage, &ctx.limits)
        {
            return Err(handle_inflight_abort(
                client,
                &snap,
                "aborted during wreck_round lookout",
                &reasons,
                ctx.options,
            )
            .await);
        }
        if snap.fuel.is_some_and(|kg| kg < round.fuel_floor_kg) {
            round.low_fuel = true;
            break;
        }

        let options = ctx.options;
        let mut there =
            cast_if_far(client, lookout.point, 0.0, round.cast_over_m, round.refuel, options, ctx).await;
        if there.is_ok() {
            there = travel_point_multihop(client, lookout.point, 2_000.0, ctx).await.map(drop);
        }
        if let Err(err) = there {
            leave_out(err, ctx)?;
        } else {
            let here = client
                .call("get_ship_state", json!({}))
                .await
                .ok()
                .and_then(|s| parse_vec3(&s["position"]))
                .unwrap_or(lookout.point);
            for &beacon in &lookout.beacons {
                round.scan_toward(client, here, beacon, None, ctx).await?;
            }
        }
        round.loot_found(client, i + 1 < params.lookouts.len(), ctx).await?;
    }

    let mut returned = false;
    if let Some(home) = params.return_to {
        let options = RunOptions { exempt_from_bingo: true, ..ctx.options.clone() };
        cast_if_far(client, home, 0.0, round.cast_over_m, round.refuel, &options, ctx).await?;
        let mut ctx = ExecContext::new(ctx.baseline_hull_damage, &options);
        travel_point_multihop(client, home, 500.0, &mut ctx).await?;
        returned = true;
    }

    let mut found = ctx.options.round_so_far.end(ctx.options.active_goal_id.as_deref());
    found["lookouts"] = json!(params.lookouts.len());
    found["low_fuel_abort"] = json!(round.low_fuel);
    found["returned"] = json!(returned);
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::{CAST_S, LeapGame, SCAN_S};
    use gmind_client::MockClient;
    use std::sync::Arc;
    use std::time::Duration;

    async fn round(game: &mut LeapGame, lookouts: &[Vec3], home: Vec3) -> Value {
        round_with(game, lookouts, home, RunOptions::default()).await
    }

    async fn round_with(
        game: &mut LeapGame,
        lookouts: &[Vec3],
        home: Vec3,
        mut opts: RunOptions,
    ) -> Value {
        opts.fuel_policy.bingo_enforce = Some(true);
        try_round(game, lookouts, home, &opts).await.unwrap()
    }

    async fn try_round(
        game: &mut LeapGame,
        lookouts: &[Vec3],
        home: Vec3,
        opts: &RunOptions,
    ) -> Result<Value> {
        let hull_damage = game.hits.iter().filter(|(at_s, _)| *at_s < game.time_s).map(|hit| hit.1).sum();
        let mut ctx = ExecContext::new(hull_damage, opts);
        let beacons = |point| [90_000.0, -90_000.0].map(|y| add(point, [0.0, y, 0.0])).to_vec();
        let lookouts: Vec<_> =
            lookouts.iter().map(|&point| WreckLookout { point, beacons: beacons(point) }).collect();
        let params = WreckRoundParams {
            lookouts: &lookouts,
            return_to: Some(home),
            room: None,
            standoff_m: None,
            refuel: None,
            fuel_floor_kg: None,
            min_fd_per_min: None,
            cast_over_m: None,
            nearby_m: None,
            scanner_id: None,
        };
        execute_wreck_round(game, &params, &mut ctx).await
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_casts_to_far_lookouts_and_wrecks_and_home_below_the_fuel_floor() {
        let home = [500_000.0, 0.0, 0.0];
        let garden = [128.0e9, 0.0, 0.0];
        let second = add(garden, [0.0, 0.0, 836_000.0]);
        let mut game = LeapGame::new(home, garden, 72.0);
        game.wrecks = vec![
            ("near", "Spawn Container", add(garden, [0.0, 0.0, 200_000.0])),
            ("far", "Spawn Container", add(garden, [0.0, 0.0, -250_000.0])),
        ];
        // Three casts leave 605 kg, and the floor (530 kg) would stop a fourth unless it goes home.
        game.fuel_kg = 1_100.0;
        let out = round(&mut game, &[garden, second], home).await;
        assert_eq!((&out["total_looted"], &out["returned"]), (&json!(2), &json!(true)), "{out}");
        assert_eq!(game.casts.len(), 4, "{:?}", game.casts);
        assert_eq!([game.casts[0], game.casts[1], game.casts[3]], [garden, second, home]);
        let beside_m = norm(sub(game.casts[2], game.wrecks[1].2));
        assert!((beside_m - 1_680.0).abs() < 1.0, "cast to {beside_m:.0} m from the wreck");
        assert!(game.longest_flight_m <= DEFAULT_CAST_OVER_M, "{} m flown", game.longest_flight_m);
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_loots_what_each_lookout_shows_before_going_on() {
        let home = [500_000.0, 0.0, 0.0];
        let first = [128.0e9, 0.0, 0.0];
        let second = add(first, [0.0, 0.0, 400_000.0]);
        let mut game = LeapGame::new(home, first, 72.0);
        game.fuel_kg = 5_000.0;
        let south = add(first, [0.0, 0.0, -100_000.0]);
        game.wrecks = vec![
            ("beyond", "Spawn Container", add(second, [0.0, 0.0, 100_000.0])),
            ("between", "Spawn Container", add(first, [0.0, 0.0, 200_000.0])),
            ("raider aside", "Wreck", add(first, [100_000.0, 0.0, 0.0])),
            ("raider close", "Wreck", add(south, [0.0, 8_000.0, 0.0])),
            ("south", "Spawn Container", south),
        ];
        // Only a scan shows these from afar.
        game.hidden = vec!["south", "raider close", "beyond"];
        let out = round(&mut game, &[first, second], home).await;
        assert_eq!(game.looted, ["south", "raider close", "between", "beyond"], "{out}");
        assert_eq!((&out["total_looted"], &out["visited"]), (&json!(4), &json!(game.looted)));
        assert_eq!(out["new_wrecks"], 3, "a dead raider does not tell of new wrecks");
        assert_eq!(game.too_early, 0, "orders while the game still had the ship");
        let late_s = game.commit_delays_s.iter().copied().fold(0.0, f64::max);
        assert!(late_s < 0.6, "cast {late_s:.1} s after it was lined up");
        assert!((1.0..2.1).contains(&game.unread_s), "scanned {:.1} s without a look", game.unread_s);
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_visits_what_a_scan_shows_for_a_moment_and_at_any_distance() {
        let home = [500_000.0, 0.0, 0.0];
        let first = [128.0e9, 0.0, 0.0];
        let second = add(first, [0.0, 0.0, 836_000.0]);
        let mut game = LeapGame::new(home, first, 72.0);
        game.fuel_kg = 5_000.0;
        // Seen from the first lookout, of which only the first is within Leap reach. The second lookout
        // is 339 km from the next.
        game.wrecks = vec![
            ("gone before the scan ends", "Spawn Container", add(first, [0.0, 0.0, -286_000.0])),
            ("near the second", "Spawn Container", add(second, [339_000.0, 0.0, 0.0])),
            ("far from both", "Spawn Container", add(first, [0.0, -900_000.0, 0.0])),
        ];
        game.hidden = game.wrecks.iter().map(|wreck| wreck.0).collect();
        game.fleeting = game.hidden.clone();
        let out = round(&mut game, &[first, second], home).await;
        assert_eq!(game.looted, game.hidden, "{out}");
        // Both lookouts, the wreck far from both, and home.
        assert_eq!(game.casts.len(), 4, "{:?}", game.casts);
        assert_eq!((game.casts[0], game.casts[1], game.casts[3]), (first, second, home));
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_looks_again_before_it_casts_to_a_wreck() {
        let garden = [128.0e9, 0.0, 0.0];
        let wreck = |id, km: f64| (id, "Spawn Container", add(garden, [0.0, 0.0, 1_000.0 * km]));
        // When the round scans at the lookout, and when it is on its way to the near wreck.
        const SCANNING_S: f64 = 34.0;
        const LATER_S: f64 = 60.0;
        const NEVER_S: f64 = f64::INFINITY;
        for (what, near_km, exchanges, scans_fail_from_s, looks, looted, left_out) in [
            ("it is still there", 200.0, vec![], NEVER_S, 1, ["near", "far"], json!([])),
            (
                "another has taken its place",
                200.0,
                vec![(LATER_S, vec![wreck("near", 200.0), wreck("new", 880.0)])],
                NEVER_S,
                2,
                ["near", "new"],
                json!(["a scan no longer shows the Miner Wreck"]),
            ),
            ("the scan fails", 200.0, vec![], LATER_S, 1, ["near", "far"], json!([])),
            ("it is too far away for a scan to tell", -200.0, vec![], NEVER_S, 0, ["near", "far"], json!([])),
        ] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], garden, 72.0);
            game.fuel_kg = 5_000.0;
            game.wrecks = vec![wreck("near", near_km), wreck("far", 900.0)];
            (game.exchanges, game.scans_fail_from_s) = (exchanges, scans_fail_from_s);
            game.hidden = vec!["far", "new"];
            game.fleeting = game.hidden.clone();
            game.scan_reach_m = 950_000.0;
            // An order to a printer could keep the answers back until the wreck is out of view again.
            let signals = Arc::clone(&game.signals);
            game.then = Some((SCANNING_S, Box::new(move || assert!(signals.needs_answers()))));
            let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
            // Home is so near the far wreck that the last cast goes to that.
            let home = add(garden, [0.0, 0.0, 930_000.0]);
            let out = round_with(&mut game, &[garden], home, options).await;
            assert_eq!((&game.looted[..], &out["left_out"]), (&looted[..], &left_out), "{what}: {out}");
            let toward_it: Vec<_> = game.scans.iter().filter(|(_, aim)| aim[2] > 0.99).collect();
            assert_eq!((toward_it.len(), game.casts.len()), (looks, 2), "{what}: {:?}", game.scans);
            assert_eq!(game.calls["directional_scan"], game.scans.len(), "{what}: ordered while another scan ran");
            if let Some((since_s, _)) = toward_it.last() {
                let set_out_s = game.landed_s - CAST_S - since_s;
                assert!(set_out_s < SCAN_S, "{what}: set out {set_out_s:.1} s after the scan began");
            }
            assert!(!game.signals.needs_answers(), "{what}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_visits_each_wreck_once_and_none_of_the_cans_it_threw_out() {
        let here = [500_000.0, 0.0, 0.0];
        let beside = |km: f64| add(here, [0.0, 1_000.0 * km, 0.0]);
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        game.wrecks = vec![
            ("first", "Spawn Container", beside(0.3)),
            ("sealed", "Spawn Container", beside(0.6)),
            ("someone's can", "Cargo Container", beside(0.9)),
            ("third", "Spawn Container", beside(12.0)),
            ("fourth", "Spawn Container", beside(24.0)),
        ];
        game.sealed = vec!["sealed"];
        // Each one looted takes up the room that the next one needs.
        game.room_m3 = Some(70.0);
        let out = round(&mut game, &[], here).await;
        assert_eq!(game.looted, ["first", "someone's can", "third", "fourth"], "{out}");
        assert_eq!((&out["total_looted"], game.cans.len()), (&json!(4), 3), "{:?}", game.cans);
        // Shade on the way is no reason to end the way home.
        let left_m = norm(sub(here, game.position));
        assert!(left_m < 600.0, "ended {left_m:.0} m from home");
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_leaves_out_what_a_round_before_it_has_been_to() {
        let here = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        let beside = |id, m: f64| (id, "Spawn Container", add(here, [0.0, m, 0.0]));
        game.wrecks = vec![beside("known", 300.0), beside("new", 600.0)];
        let options = RunOptions { known_wrecks: vec!["known".into()], ..RunOptions::default() };
        let out = round_with(&mut game, &[], here, options).await;
        assert_eq!((&game.looted[..], &out["visited"]), (&["new"][..], &json!(["new"])));
    }

    #[test]
    fn the_next_round_comes_when_the_system_should_have_new_wrecks() {
        const MIN: u64 = 60_000;
        for (what, last_due, started, new_wrecks, due, known) in [
            ("the first one", None, 10, 2, 73, vec!["a"]),
            ("on time", Some(73), 73, 2, 136, vec!["a"]),
            ("held up by another mission", Some(73), 95, 2, 136, vec!["a"]),
            ("held up for so long that the next would come too soon", Some(73), 97, 2, 199, vec!["a"]),
            ("held up for hours", Some(73), 300, 2, 388, vec!["a"]),
            ("too early", Some(73), 75, 0, 115, vec!["a", "old"]),
            ("too early, the first one", None, 10, 0, 50, vec!["a"]),
        ] {
            let last = last_due.map(|due| NextRound {
                due_ms: due * MIN,
                solar_system_id: 7,
                known: vec!["old".into()],
                ..NextRound::default()
            });
            let found = json!({"new_wrecks": new_wrecks, "visited": ["a"]});
            let next = NextRound::after(&found, started * MIN, 7, last);
            assert_eq!((next.due_ms / MIN, next.known.iter().map(String::as_str).collect()), (due, known), "{what}");
            assert!(next.is_due(due * MIN, 7) && !next.is_due(due * MIN - 1, 7) && !next.is_due(due * MIN, 8));
        }
    }

    #[test]
    fn rounds_that_repeat_miss_few_of_the_new_wrecks() {
        // The times between two exchanges on four days. Each brings 8 wrecks, and a round visits one a minute.
        for (apart_s, late_s, percent) in
            [3_789, 3_831, 3_972, 4_242].into_iter().flat_map(|apart_s| [(apart_s, 0, 100), (apart_s, 1_200, 93)])
        {
            let (mut next_s, mut out, mut left, mut looted, mut last) = (0, 0, 0, 0, None);
            for round in 0..1_000 {
                let due_s = last.as_ref().map_or(0, |next: &NextRound| next.due_ms / 1_000);
                // Every fifth round has to wait for the ship.
                let started_s = due_s + round % 5 / 4 * late_s;
                let mut new_wrecks = 0;
                for minute in 0..8 {
                    while next_s <= started_s + 60 * minute {
                        (next_s, out, left) = (next_s + apart_s, out + 8, 8);
                    }
                    let found = 1.min(left);
                    (left, new_wrecks) = (left - found, new_wrecks + found);
                }
                looted += new_wrecks;
                let found = json!({"new_wrecks": new_wrecks, "visited": []});
                last = Some(NextRound::after(&found, started_s * 1_000, 7, last));
            }
            assert!(looted * 100 >= out * percent, "{looted} of {out} when {apart_s} s apart and {late_s} s late");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_goes_on_after_a_wreck_it_does_not_get_to() {
        let here = [500_000.0, 0.0, 0.0];
        let beside = |km: f64| add(here, [0.0, 1_000.0 * km, 0.0]);
        let players = vec![("First", beside(31.0), [0.0; 3]), ("Second", beside(32.0), [0.0; 3])];
        for (km, players, blocked, why) in [
            (30.0, players, 0, "other players are too close to it"),
            (5.0, vec![], 1, "travel ended 5.0 km short after 1 legs: blocked"),
        ] {
            let mut game = LeapGame::new(here, [0.0; 3], 0.0);
            game.wrecks = vec![("first", "Spawn Container", beside(km)), ("free", "Spawn Container", beside(-35.0))];
            (game.players, game.blocked) = (players, blocked);
            let out = round(&mut game, &[], here).await;
            assert_eq!(game.looted, ["free"], "{out}");
            let left_out = out["left_out"].as_array().unwrap();
            assert!(left_out.len() == 1 && left_out[0].as_str().unwrap().starts_with(why), "{out}");
            assert_eq!(out["returned"], true);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_tried_again_goes_on_with_what_the_first_try_has_found() {
        let here = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        let beside = |km: f64| add(here, [0.0, 1_000.0 * km, 0.0]);
        game.wrecks = vec![("first", "Spawn Container", here), ("second", "Spawn Container", beside(30.0))];
        // It cannot be looted, so it stays in view.
        game.sealed = vec!["first"];
        game.hits = vec![(8.0, 300.0)];
        let options = RunOptions { active_goal_id: Some("flight".into()), ..RunOptions::default() };
        try_round(&mut game, &[], here, &options).await.unwrap_err();
        assert_eq!(options.round_so_far.of(Some("flight")).visited, ["first", "second"]);
        game.pass(60.0).await;
        let out = try_round(&mut game, &[], here, &options).await.unwrap();
        assert_eq!((&out["visited"], &out["new_wrecks"]), (&json!(["first", "second"]), &json!(2)), "{out}");
        // What it found is told once, and is nothing to a round of another goal.
        options.round_so_far.of(Some("flight")).total_looted = 1;
        for (goal_id, looted) in [("flight", 1), ("flight", 0)] {
            assert_eq!(options.round_so_far.end(Some(goal_id))["total_looted"], looted);
        }
        options.round_so_far.of(Some("flight")).total_looted = 1;
        assert_eq!(options.round_so_far.end(Some("another"))["total_looted"], 0);
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_leaves_out_the_places_that_no_cast_reaches() {
        let home = [500_000.0, 0.0, 0.0];
        let garden = [128.0e9, 0.0, 0.0];
        let shut = add(garden, [0.0, 0.0, 900_000.0]);
        let mut game = LeapGame::new(home, garden, 72.0);
        (game.fuel_kg, game.cover) = (5_000.0, Some((shut, 100_000.0)));
        game.wrecks = vec![
            ("shut in", "Spawn Container", add(shut, [0.0, 10_000.0, 0.0])),
            ("far", "Spawn Container", add(garden, [0.0, -500_000.0, 0.0])),
            ("near", "Spawn Container", add(garden, [0.0, 0.0, -100_000.0])),
        ];
        game.hidden = vec!["shut in", "far"];
        let out = round(&mut game, &[garden, shut], home).await;
        assert_eq!((&game.looted[..], &out["returned"]), (&["near", "far"][..], &json!(true)), "{out}");
        let left_out: Vec<_> = out["left_out"].as_array().unwrap().iter().map(|why| why.as_str().unwrap()).collect();
        assert_eq!(left_out.len(), 2, "the second lookout and the wreck beside it: {out}");
        assert!(left_out.iter().all(|why| why.contains("unreachable")), "{out}");
        assert_eq!((game.casts.len(), game.casts[0], game.casts[2]), (3, garden, home), "{:?}", game.casts);
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_leaves_out_the_wrecks_in_an_avoid_zone_but_goes_home_into_one() {
        let here = [500_000.0, 0.0, 0.0];
        let den = add(here, [0.0, 90_000.0, 0.0]);
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        game.wrecks = vec![
            ("in the den", "Spawn Container", add(den, [0.0, 0.0, 9_000.0])),
            ("beside it", "Spawn Container", add(den, [0.0, 0.0, 11_000.0])),
        ];
        let zone = crate::overlay::AvoidZone {
            name: "Den".into(),
            solar_system_id: Some(30_000_001),
            position: den,
            radius_m: 10_000.0,
        };
        let options = RunOptions { avoid_zones: vec![zone], ..RunOptions::default() };
        let out = round_with(&mut game, &[], den, options).await;
        assert_eq!((&game.looted[..], &out["returned"]), (&["beside it"][..], &json!(true)));
        let left_m = norm(sub(den, game.position));
        assert!(left_m < 600.0, "{left_m:.0} m from home");
    }

    #[test]
    fn of_the_wrecks_that_take_a_cast_the_best_goes_first_after_the_last_lookout() {
        let wreck = |kind: &str, km: f64| Wreck {
            kind: kind.into(),
            position: [km * 1_000.0, 0.0, 0.0],
            dead_raider: false,
            spawned: true,
        };
        let options = RunOptions::default();
        let ctx = ExecContext::new(0.0, &options);
        let mut round = Round {
            room_m3: 60.0,
            standoff_m: DEFAULT_LOOT_STANDOFF_M,
            refuel: true,
            fuel_floor_kg: DEFAULT_FUEL_FLOOR_KG,
            min_fd_per_min: 0.0,
            cast_over_m: DEFAULT_CAST_OVER_M,
            nearby_m: DEFAULT_NEARBY_WRECK_SWEEP_M,
            scanner: None,
            shown_m: BTreeMap::new(),
            found: BTreeMap::from([
                ("freighter".into(), wreck("Freighter Wreck", 400.0)),
                ("military".into(), wreck("Military Wreck", 1_100.0)),
                ("farther military".into(), wreck("Military Wreck", 1_200.0)),
                ("within reach".into(), wreck("Freighter Wreck", 339.0)),
            ]),
            low_fuel: false,
        };
        let mut order = Vec::new();
        for lookouts_ahead in [true, false] {
            while let Some((id, _)) = round.next([0.0; 3], lookouts_ahead, &ctx) {
                round.found.remove(&id);
                order.push((lookouts_ahead, id));
            }
        }
        let order: Vec<_> = order.iter().map(|(ahead, id)| (*ahead, id.as_str())).collect();
        let expected =
            [(true, "within reach"), (false, "military"), (false, "farther military"), (false, "freighter")];
        assert_eq!(order, expected);
    }

    #[tokio::test]
    async fn wreck_round_scans_lookout_skips_raider_guarded_wreck_loots_safe_wreck_and_returns() {
        let mut client = MockClient::new();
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
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 600.0}),
        );
        client.set_default(
            "list_modules",
            json!({"modules": [{"module_id": 99, "type_name": "Directional Scanner", "online": true}]}),
        );
        client.set_default("directional_scan", json!({"ok": true}));
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("stop", json!({"ok": true}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        client.set_default("list_cargo", json!({"containers": [{"container_id": 1, "capacity": 500.0, "free": 200.0, "dedicated": false}], "items": []}));
        client.set_default("loot", json!({"contents": ["Feral Data"]}));

        // Pre-loot nearby returns empty; after directional_scan returns 2 wrecks (w-high guarded by raider, w-safe clean).
        client.push_reply("list_overview", json!({"objects": []}));
        client.set_default(
            "list_overview",
            json!({
                "objects": [
                    {"ball_id": "w-high", "group_name": "Spawn Container", "type_name": "Military Wreck", "distance": 2_000.0},
                    {"ball_id": "w-safe", "group_name": "Spawn Container", "type_name": "Miner Wreck", "distance": 2_000.0}
                ]
            }),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 2_000.0, "distance": 2_000.0}),
        );
        // First wreck check sees an NPC raider at 25 km -> skipped; second wreck check is clean -> looted.
        // We queue enough clean list_ships for preflight/travel polls, then one raider on w-high's nearby_raider_within!
        client.push_reply("list_ships", json!({"ships": []})); // lookout snap
        client.push_reply("list_ships", json!({"ships": []})); // lookout travel
        client.push_reply("list_ships", json!({"ships": []})); // drain loop snap 1
        client.push_reply("list_ships", json!({"ships": []})); // w-high travel snap
        client.push_reply(
            "list_ships",
            json!({"ships": [{"ball_id": "raider-1", "npc": true, "type_name": "Raider", "distance": 25_000.0}]}),
        ); // w-high raider check -> SKIP!
        client.set_default("list_ships", json!({"ships": []}));

        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);
        let lookouts = vec![WreckLookout {
            point: [1_000.0, 0.0, 0.0],
            beacons: vec![[50_000.0, 0.0, 0.0]],
        }];
        let out = execute_wreck_round(
            &mut client,
            &WreckRoundParams {
                lookouts: &lookouts,
                return_to: Some([0.0, 0.0, 0.0]),
                room: Some(60.0),
                standoff_m: None,
                refuel: Some(false),
                fuel_floor_kg: Some(350.0),
                min_fd_per_min: None,
                cast_over_m: None,
                nearby_m: Some(160_000.0),
                scanner_id: None,
            },
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(out["raider_skipped"], json!(1));
        assert_eq!(out["total_looted"], json!(1));
        assert_eq!(out["returned"], json!(true));
        let loot_calls: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "loot")
            .collect();
        assert_eq!(loot_calls.len(), 1);
        assert_eq!(loot_calls[0].arguments["ball_id"], json!("w-safe"));
    }
}
