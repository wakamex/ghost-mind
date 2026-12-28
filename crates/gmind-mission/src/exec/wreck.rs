//! Multi-lookout guarded `WreckRound` salvage executor.
//!
//! Loots the wrecks in view within `nearby_m`, then goes from lookout to lookout: at each it scans toward
//! every beacon and loots what it has found, nearest first, before moving on. One list holds the
//! wrecks of the whole round, and each is visited once, whatever comes of it. Dead raiders are looted when they lie
//! close by, cheap junk makes room via `make_loot_room` and stays where it was thrown out, and the round ends at
//! `return_to`. A leg longer than `cast_over_m` goes by cast, and the ship flies only what is left after
//! landing. Near a lookout it scans from where it lands, also when that is 20 or 50 km beside it.
//!
//! The ship loots beside raiders as long as they could not kill it, by what [`Raid`] works out, even while they shoot. A
//! wreck where they could is put off until the others within reach of the Leap are looted, and given up when they still
//! can by then.
//!
//! A scan shows wrecks at any distance about 1.1 s after it starts, and may stop showing them 3.3 s
//! later, long before it ends. So the round looks whenever something comes into view during a scan, and
//! goes by the place it saw.
//!
//! The lookouts can lie in any number of wreck fields. A cast takes about the same fuel at any distance, so the ship
//! goes from field to field and comes home after the last one that the fuel covers. A wreck that takes a cast waits
//! while a lookout ahead is nearer to it, because it may be within Leap reach from there, and until the fuel covers the
//! lookouts ahead as well.
//!
//! A mission that names no lookouts leaves it to the round to [choose the next field](fields_ahead) each time it is done
//! with one, by what the atlas and the table beside it know. The atlas learns from every round. A field that has been
//! emptied waits for the next exchange. There may be more fields than the ship gets to until then, so such a round is
//! over after about as long as that takes.
//!
//! About once an hour the game exchanges all wrecks of a system, also in the middle of a round. So before the ship sets
//! out for one that is out of view, the round scans toward it once more. And some 20 of 340 wrecks never came into view
//! without a scan, although the ship was beside them, so it scans there too.
//!
//! The game empties a wreck some 3 s after it has answered the loot, and not at all when the ship is out of reach by then.
//! So the ship turns toward its next goal meanwhile, and leaves once that has happened.
//!
//! A lookout or wreck that no cast or flight reaches is left out. After any other error or an escape, a round goes on
//! with the lookouts and the wrecks that it still had ahead. When the daemon would end it, after an attack or an error
//! that does not go away, it only gives up the lookout where that was and the wrecks around it. At the last lookout a
//! round that repeats does end: the daemon keeps what it has found, brings the ship home and flies the next one when it is
//! due.

use crate::arbiter::{IndustryJobState, parse_industry_slots};
use crate::daemon::{NeedsAnswers, OnlyWaits, now_ms};
use crate::exec::cast::{LANDS_BESIDE_M, cast_near};
use crate::exec::combat::{
    CRUISE_MPS, DEFAULT_SLUG_SPEED_MPS, DRILL_MAX_RANGE_M, KiteDrillParams, LAUNCH_S, execute_kite_drill,
};
use crate::exec::dock::{FuelWanted, drop_unwanted, effective_drop, execute_refuel, loot_with_room, see_emptied};
use crate::exec::escape::Interrupted;
use crate::exec::flight::{break_cloak, is_cloak_refusal};
use crate::exec::harvest::{check_scan_within, start_scan};
use crate::exec::leap::{LONGEST_LOOK_M, LOOKS_AT_ONCE, shut_off};
use crate::exec::nav::{
    NoWay, PASS_FROM_M, listed_raiders_at, order_flight, safe_unit_toward, travel_into_reach, travel_point_multihop,
};
use crate::exec::route::come_to_rest;
use crate::exec::wreck_clock::{WreckClock, chance_of_exchange};
use crate::exec::wreck_fields::{
    Ahead, LEG_S_PER_M, LOOT_S, SHUT_S, fields_ahead, known_fields, leg_s, wrecks_per_min,
};
use crate::exec::{ExecContext, Lookout};
use crate::fuel::{BINGO_FUEL, compute_fuel_headroom};
use crate::mission::Requirements;
use crate::plan::{UNMET, what_is_lacking};
use crate::raid::{FeralFightInput, FeralProfile, Raid};
use crate::resolve::{ResolvedModule, parse_vec3, resolve_modules};
use crate::runner::{RunOptions, on_heap};
use crate::safety::{NearbyShipSummary, SafetySnapshot, list_ships, npcs_in};
use crate::slug_print::count_slugs_aboard;
use crate::step::{ClearFerals, ModuleTarget, WreckLookout};
use anyhow::{Context, Result};
use ghost_world::atlas::{Atlas, FIELD_M, WreckVisit};
use ghost_world::shapes::{Vec3, add, dot, norm, normalize, parse_id_string, scale, sub};
use gmind_client::GhostClient;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::time::Duration;
use tokio::time::Instant;

/// Default fuel reserve floor (kg) maintained before launching out to a lookout.
pub const DEFAULT_FUEL_FLOOR_KG: f64 = 350.0;
/// Default room for a loot. Of some 500 loots the biggest brought 15 m3, apart from an Emergency Container, which takes
/// 100. A hold full of goods to keep has little to throw out, so asking for more than a loot needs costs a throw at each.
const DEFAULT_ROOM_M3: f64 = 20.0;
/// Default nearby pre-loot sweep radius (m).
pub const DEFAULT_NEARBY_WRECK_SWEEP_M: f64 = 160_000.0;
/// Distance threshold (m) above which a cast leg beats multi-hop Leap.
pub const DEFAULT_CAST_OVER_M: f64 = 370_000.0;
/// What the ship scans with.
const SCANNER: &str = "Directional Scanner";
/// How close the ship goes to a wreck. `loot` reaches 2.5 km, measured between surfaces.
pub const DEFAULT_LOOT_STANDOFF_M: f64 = 2_400.0;
/// Default clearing standoff distance (m) when `wreck_round.clear` clears a survivable feral pack.
pub const DEFAULT_CLEAR_STANDOFF_M: f64 = 25_000.0;
/// Default shot budget per feral clearing engagement.
pub const DEFAULT_CLEAR_MAX_SHOTS: usize = 40;
/// Farthest a dead raider may lie to be looted, and how much nearer than a wreck of a known type it
/// has to be to go first.
const DEAD_RAIDER_DETOUR_M: f64 = 40_000.0;
/// How much nearer than another a wreck has to be to go first though something stands before it. In the time that it
/// takes to go around that, the Leap brings the ship this much farther.
const SHUT_DETOUR_M: f64 = SHUT_S / LEG_S_PER_M;
/// How far from the aim of a scan another beacon may lie to share it: 30 degrees, as a cosine. A scan shows every wreck
/// within 45 degrees of its aim, and as seen from the lookouts 9 of 10 lie within 21 degrees of their beacon.
const SHARES_SCAN_COS: f64 = 0.866;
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

/// The Feral Data in a wreck, as the mean of 991. By kind, field and place they differed no more than by chance.
const FD_PER_WRECK: f64 = 1.4;
/// What a dead raider brings is unknown, so it ranks below the wrecks.
const FD_PER_RAIDER: f64 = 0.5;

/// Ids of everything around the ship that is ours, or `None` when the game does not say.
pub(crate) async fn own_objects(client: &mut impl GhostClient) -> Option<HashSet<String>> {
    let query = json!({"mine": true, "distance": EVERYWHERE_M});
    let ours = client.call("list_nearby", query).await.ok()?;
    Some(ours["objects"].as_array()?.iter().filter_map(|obj| parse_id_string(&obj["ball_id"])).collect())
}

/// Parameters for `execute_wreck_round`.
pub struct WreckRoundParams<'a> {
    /// Without any, the round chooses where to go.
    pub lookouts: Option<&'a [WreckLookout]>,
    pub return_to: Option<[f64; 3]>,
    pub room: Option<f64>,
    pub standoff_m: Option<f64>,
    pub refuel: Option<bool>,
    pub fuel_floor_kg: Option<f64>,
    pub min_fd_per_min: Option<f64>,
    pub cast_over_m: Option<f64>,
    pub nearby_m: Option<f64>,
    pub scanner_id: Option<u64>,
    pub clear: Option<&'a ClearFerals>,
}

fn is_zero(v: &usize) -> bool {
    *v == 0
}

/// What a round has found.
#[derive(Debug, Default, Serialize, Deserialize)]
struct Finds {
    visited: Vec<String>,
    new_wrecks: usize,
    total_looted: usize,
    /// How much Feral Data was in them.
    #[serde(default)]
    feral_data: u64,
    /// The wrecks given up because of raiders.
    raider_skipped: usize,
    /// Ferals destroyed by clearing drills during this round.
    #[serde(default, skip_serializing_if = "is_zero")]
    ferals_cleared: usize,
    /// Why each place was left out that the ship did not get to.
    left_out: Vec<String>,
}

/// How far a round has come with a lookout.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Stage {
    /// It is done with it, or has not set out for one yet.
    #[default]
    Left,
    /// It is on its way there, or scanning.
    SetOut,
    /// It has scanned from this time on (Unix ms), and loots what it has found.
    Scanned(u64),
}

/// How far a round has come. An escape or an error can end its step, and the next try goes on from here.
#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct SoFar {
    finds: Finds,
    /// When it began (Unix ms).
    began_ms: u64,
    /// The lookouts that it has set out for, and how far it is with the last of them.
    set_out_for: Vec<WreckLookout>,
    stage: Stage,
    /// Where the wrecks stand that it has found since it left a lookout, but for those given up.
    seen: Vec<Vec3>,
    visits: Vec<WreckVisit>,
    /// The wrecks seen and not yet visited.
    to_visit: BTreeMap<String, Wreck>,
    /// The wrecks given up with a lookout or because of raiders.
    given_up: Vec<String>,
    /// The farthest that a wreck of each kind has shown.
    shown_m: BTreeMap<String, f64>,
}

impl SoFar {
    fn set_out(&mut self, lookout: WreckLookout) {
        self.set_out_for.push(lookout);
        self.stage = Stage::SetOut;
    }

    /// Is done with the lookout that it has set out for last, whether it has got there or not.
    fn leave(&mut self) {
        let stage = std::mem::take(&mut self.stage);
        let Some(at) = self.set_out_for.last().map(|lookout| lookout.point) else { return };
        let (at_ms, wrecks) = match stage {
            Stage::Left => return,
            Stage::SetOut => (now_ms(), None),
            Stage::Scanned(at_ms) => {
                // It may have looted some in another field before it set out.
                let is_there = |&wreck: &Vec3| norm(sub(wreck, at)) <= FIELD_M;
                let (there, elsewhere) = std::mem::take(&mut self.seen).into_iter().partition(is_there);
                self.seen = elsewhere;
                (at_ms, Some(there))
            }
        };
        self.visits.push(WreckVisit { at, at_ms, wrecks });
    }

    /// Never goes to a wreck, and does not count it as one to loot there.
    fn give_up(&mut self, id: String) {
        if let Some(wreck) = self.to_visit.remove(&id) {
            self.seen.retain(|&at| at != wreck.position);
        }
        self.given_up.push(id);
    }
}

/// What a round had found that came this far.
pub(crate) fn found_by_then(progress: Value) -> Value {
    json!(serde_json::from_value::<SoFar>(progress).unwrap_or_default().finds)
}

/// The visits to wreck fields of a round that has come this far.
pub(crate) fn visits_by_then(progress: &Value) -> Vec<WreckVisit> {
    serde_json::from_value(progress["visits"].clone()).unwrap_or_default()
}

/// Gives up the lookout that a round has come to and the wrecks nearest to it, because of `why`. The round goes on with
/// the next that its mission has `named`, or chooses one. Returns the name of the lookout, or `None` for a round that is
/// at none or at its last.
pub(crate) fn leave_lookout(progress: &mut Value, named: Option<&[WreckLookout]>, why: &str) -> Option<String> {
    let mut so_far: SoFar = serde_json::from_value(progress.clone()).unwrap_or_default();
    let number = so_far.set_out_for.len().checked_sub(1)?;
    let next = match named {
        Some(named) => Some(named.get(number + 1)?.clone()),
        None if so_far.stage == Stage::Left => return None,
        None => None,
    };
    let name = name_of(&so_far.set_out_for, number);
    so_far.finds.left_out.push(format!("{name}: {why}"));
    let lookouts = named.unwrap_or(&so_far.set_out_for);
    let is_nearest = |wreck: &Wreck| {
        let off_m = |lookout: &WreckLookout| norm(sub(lookout.point, wreck.position));
        lookouts.iter().all(|other| off_m(other) >= off_m(&lookouts[number]))
    };
    let there: Vec<_> = so_far.to_visit.iter().filter(|(_, wreck)| is_nearest(wreck)).map(|(id, _)| id.clone()).collect();
    there.into_iter().for_each(|id| so_far.give_up(id));
    so_far.leave();
    if let Some(next) = next {
        so_far.set_out(next);
    }
    *progress = json!(so_far);
    Some(name)
}

fn name_of(lookouts: &[WreckLookout], number: usize) -> String {
    lookouts[number].name.clone().unwrap_or_else(|| format!("lookout {}", number + 1))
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
    /// The round after one that began at `started_ms`, was the `last` one planned and found this. It is due when the
    /// wrecks are exchanged [by the clock](crate::exec::wreck_clock::WreckClock), if that is known.
    pub(crate) fn after(
        found: &Value,
        started_ms: u64,
        solar_system_id: u64,
        last: Option<Self>,
        by_clock: Option<u64>,
    ) -> Self {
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
        Self { due_ms: by_clock.unwrap_or(due_ms), solar_system_id, known, ended_early: None }
    }

    /// Whether the round, or the way home from the last one, can go now, which it cannot from another system.
    pub(crate) fn is_due(&self, now_ms: u64, solar_system_id: u64) -> bool {
        (now_ms >= self.due_ms || self.ended_early.is_some()) && solar_system_id == self.solar_system_id
    }
}

/// Casts to `short_m` short of `point`, or [near](cast_near) that, when it is farther than `over_m`. Returns how far
/// short of its goal the cast broke, 0 when it did not break, or `None` when the ship did not cast.
async fn cast_if_far(
    client: &mut impl GhostClient,
    point: Vec3,
    short_m: f64,
    over_m: f64,
    refuel: bool,
    options: &RunOptions,
    ctx: &mut ExecContext<'_>,
) -> Result<Option<f64>> {
    let ship = client.call("get_ship_state", json!({})).await?;
    let here = parse_vec3(&ship["position"]).context("ship position unavailable")?;
    if norm(sub(point, here)) <= over_m {
        return Ok(None);
    }
    // An order to load fuel can hold up the goods of a loot until the game refuses it, which takes 10 s. The ship
    // turns for the cast meanwhile. That flight ends before the plot, because the game aims a cast from there.
    let ahead = add(here, scale(safe_unit_toward(here, point), LONGEST_LOOK_M));
    see_emptied(client, Some(toward(ahead)), ctx).await?;
    let _ = client.call("stop", json!({})).await;
    let landing = add(point, scale(safe_unit_toward(point, here), short_m));
    let baseline = ctx.baseline_hull_damage;
    let cast = Box::pin(cast_near(client, None, Some(landing), None, refuel, baseline, options)).await?;
    Ok(Some(cast["short_m"].as_f64().unwrap_or(0.0)))
}

/// A flight that turns the ship toward `place`.
fn toward([x, y, z]: Vec3) -> Value {
    json!({"ball_id": 0, "x": x, "y": y, "z": z})
}

/// Where to aim from `here` to scan toward all `beacons`. Those near each other share a scan, aimed between them.
pub(crate) fn scan_aims(here: Vec3, beacons: &[Vec3]) -> Vec<Vec3> {
    let mut sums: Vec<Vec3> = Vec::new();
    for &beacon in beacons {
        let way = safe_unit_toward(here, beacon);
        match sums.iter_mut().find(|sum| dot(**sum, way) >= SHARES_SCAN_COS * norm(**sum)) {
            Some(sum) => *sum = add(*sum, way),
            None => sums.push(way),
        }
    }
    sums.into_iter().filter_map(normalize).collect()
}

/// Merges the stacks in the hold, as the button of its window does, and returns how many are left. Whatever is looted
/// comes as stacks of its own, and the more there are, the longer the game takes for an order on the hold. It answers
/// when it has merged only the first of them, so this looks until none goes any more.
async fn merge_stacks(client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<Option<usize>> {
    const DOING: &str = "merging the stacks in the hold";
    if ctx.order(client, "stack_all", json!({}), DOING).await?.is_err() {
        return Ok(None);
    }
    let mut before = usize::MAX;
    loop {
        let cargo = client.call("list_cargo", json!({})).await?;
        let stacks = cargo["items"].as_array().map_or(0, Vec::len);
        if stacks >= before {
            return Ok(Some(stacks));
        }
        before = stacks;
        ctx.watch(client, &[], ctx.options.poll_interval, DOING).await?;
    }
}

/// A wreck still to visit.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Wreck {
    kind: String,
    position: Vec3,
    dead_raider: bool,
    /// Whether the game has put it out, and will put out others in its place.
    spawned: bool,
    /// Whether raiders could have killed the ship there, so that it comes after the others.
    #[serde(default)]
    put_off: bool,
    /// Why the ship did not get there. It goes there again once it sees that the way is free.
    #[serde(default)]
    shut: Option<String>,
}

/// A round under way: how to fly it, and how far it has come.
struct Round {
    room_m3: f64,
    standoff_m: f64,
    refuel: bool,
    fuel_floor_kg: f64,
    min_fd_per_min: f64,
    cast_over_m: f64,
    nearby_m: f64,
    clear: Option<ClearFerals>,
    scanner: Option<Value>,
    /// The ids of all that was in view at the last look that the game answered.
    in_view: HashSet<String>,
    so_far: SoFar,
    /// What the fuel does not cover, and why.
    low_fuel: Option<(String, String)>,
}

/// Error marker when a `wreck_round` without `combat` scope pauses cleanly so the daemon's
/// autonomous `P0:feral_fight` defense can clear an approved feral pack before resuming the round.
pub(crate) const YIELD_FERAL_FIGHT: &str = "yielding to autonomous feral defense";

/// Outcome of judging (and optionally clearing) ferals listed at a wreck-round stop.
enum FeralStop {
    Clear,
    Skip(String),
    YieldToDaemon(String),
}

/// Outcome of flying to a lookout or wreck while watching `list_ships` for newly revealed feral packs.
enum GoOutcome {
    Arrived,
    TurnedAway(String),
    YieldToDaemon(String),
}

fn feral_yield_err(summary: &str) -> anyhow::Error {
    Interrupted::new(format!("{YIELD_FERAL_FIGHT}: {summary}")).into()
}

/// Checks whether the fitted clearing weapons carry at least `needed` charges aboard when they
/// expend countable ammo. Returns `Ok(())` for charge-less weapons or lenses without a `quantity`
/// field, and `Err(reason)` if countable charges are fewer than `needed`.
async fn check_clear_charges(
    client: &mut impl GhostClient,
    weapons: &[ResolvedModule],
    needed: usize,
) -> std::result::Result<(), String> {
    let mut countable = false;
    let mut loaded_total = 0.0_f64;
    let mut spare_max = 0.0_f64;
    for weapon in weapons {
        let Ok(reply) = client.call("list_charges", json!({"module_id": weapon.module_id})).await else {
            continue;
        };
        let loaded = &reply["loaded"];
        if loaded.is_object() && loaded.get("quantity").is_none() {
            return Ok(());
        }
        if loaded.is_null() || loaded["quantity"].is_number() || reply["available"].is_array() {
            countable = true;
            loaded_total += loaded["quantity"].as_f64().unwrap_or(0.0).max(0.0);
            let spare: f64 = reply["available"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|stack| stack["quantity"].as_f64())
                .filter(|qty| qty.is_finite() && *qty > 0.0)
                .sum();
            spare_max = spare_max.max(spare);
        }
    }
    if countable {
        let total = (loaded_total + spare_max).floor() as usize;
        if total < needed {
            return Err(format!("only {total} charge(s) aboard for {needed} feral(s)"));
        }
    }
    Ok(())
}

/// Compact summary of listed ferals for skip reasons.
fn summarize_ferals(ferals: &[NearbyShipSummary]) -> String {
    let preview: Vec<String> = ferals
        .iter()
        .take(5)
        .map(|f| format!("\"{}\" {:.1} km", f.label(), f.distance_m / 1_000.0))
        .collect();
    if ferals.len() > 5 {
        format!("{} (+{} more)", preview.join("; "), ferals.len() - 5)
    } else {
        preview.join("; ")
    }
}

impl Round {
    /// Notes something that the round is done with, so that no try does it again.
    fn note(&mut self, ctx: &ExecContext<'_>, change: impl FnOnce(&mut SoFar)) {
        change(&mut self.so_far);
        ctx.options.progress.set(&self.so_far);
    }

    /// Notes `what` the ship could not get to, or why its fuel does not let it. Any other error ends the round.
    fn leave_out(&mut self, what: &str, err: anyhow::Error, ctx: &ExecContext<'_>) -> Result<()> {
        let why = format!("{err:#}");
        if why.contains(BINGO_FUEL) {
            self.low_fuel = Some((what.to_owned(), why));
        } else if err.is::<NoWay>() {
            self.note(ctx, |so_far| so_far.finds.left_out.push(format!("{what}: {why}")));
        } else {
            return Err(err);
        }
        Ok(())
    }

    /// Why the fuel does not cover this many casts and the reserve, if it does not. A cast refuels from the hold first.
    async fn lacks_fuel(
        &self,
        client: &mut impl GhostClient,
        snap: &SafetySnapshot,
        casts: usize,
        ctx: &ExecContext<'_>,
    ) -> Option<String> {
        let mut aboard_kg = snap.fuel?;
        let per_cast_kg = ctx.options.overlay.fuel.effective_per_cast_kg();
        let needed_kg = self.fuel_floor_kg + casts as f64 * per_cast_kg;
        if casts > 0 && self.refuel && aboard_kg < needed_kg {
            let cargo = client.call("list_cargo", json!({})).await.ok();
            aboard_kg = compute_fuel_headroom(aboard_kg, cargo.as_ref(), per_cast_kg, 0, 0.0).ready_fuel_kg;
        }
        (aboard_kg < needed_kg)
            .then(|| format!("the fuel does not cover it: {aboard_kg:.0} kg aboard, {needed_kg:.0} kg needed"))
    }

    /// Sees what is in view, and adds what can be looted within `range_m` to the wrecks to visit. The game leaves
    /// emptied wrecks out of this list.
    async fn look_around(&mut self, client: &mut impl GhostClient, range_m: f64, ctx: &ExecContext<'_>) -> Option<()> {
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
            let shown_m = self.so_far.shown_m.entry(kind.to_owned()).or_default();
            *shown_m = shown_m.max(dist_m);
            if dist_m > range_m {
                continue;
            }
            let Some(id) = parse_id_string(&obj["ball_id"]) else {
                continue;
            };
            if ctx.emptied_containers.contains(&id) || self.so_far.to_visit.contains_key(&id) {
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
                let kind = kind.to_owned();
                let wreck = Wreck { kind, position, dead_raider, spawned, put_off: false, shut: None };
                self.so_far.to_visit.insert(id, wreck);
                self.so_far.seen.extend(spawned.then_some(position));
            }
        }
        self.in_view = objects.iter().filter_map(|obj| parse_id_string(&obj["ball_id"])).collect();
        Some(())
    }

    /// Scans in a direction and looks whenever something comes into view, until the wreck `wanted` does. Returns whether
    /// the scan ran to its end without it.
    async fn scan(
        &mut self,
        client: &mut impl GhostClient,
        [x, y, z]: Vec3,
        wanted: Option<&str>,
        ctx: &mut ExecContext<'_>,
    ) -> Result<bool> {
        if self.scanner.is_none() {
            return Ok(false);
        }
        // What a scan shows may drop out of view a second later, and a look that is answered after that misses it.
        let _looks = NeedsAnswers::new(ctx.options.signals.as_ref());
        let cone = json!({"module_id": self.scanner, "angle": 45.0, "x": x, "y": y, "z": z});
        let mut broke_cloak = false;
        loop {
            let scan_started = Instant::now();
            let longest = match start_scan(client, cone.clone(), ctx).await {
                Ok(longest) => longest,
                Err(err) => {
                    let err_text = format!("{err:#}");
                    let within = scan_started.elapsed().min(Duration::from_secs(12));
                    if is_cloak_refusal(client, Some(&err_text), within).is_some() {
                        if !broke_cloak && break_cloak(client, ctx, "wreck scan refused while cloaked").await? {
                            broke_cloak = true;
                            continue;
                        }
                        return Err(err);
                    }
                    return Ok(false);
                }
            };
            let ends = Instant::now() + longest;
            let retry_after_cloak = loop {
                let news = ["scan_finished", "object_added"];
                let event = ctx.watch(client, &news, ends - Instant::now(), "scanning").await?.unwrap_or_default();
                self.look_around(client, f64::INFINITY, ctx).await;
                if wanted.is_some_and(|id| self.in_view.contains(id)) {
                    return Ok(false);
                }
                if event["event"] != "object_added" {
                    let within = scan_started.elapsed().min(Duration::from_secs(12));
                    if let Err(err) = check_scan_within(client, &event, within) {
                        let err_text = format!("{err:#}");
                        if !broke_cloak
                            && is_cloak_refusal(client, Some(&err_text), within).is_some()
                            && break_cloak(client, ctx, "wreck scan refused while cloaked").await?
                        {
                            break true;
                        }
                        return Err(err);
                    }
                    return Ok(event["payload"]["outcome"] == "finished");
                }
            };
            if retry_after_cloak {
                broke_cloak = true;
                continue;
            }
        }
    }

    /// Whether a wreck seen before is no longer there, which leaves it out. That it is out of view says nothing, because
    /// all that a scan shows drops out of view some seconds later. But a scan toward it shows it again, unless it is
    /// farther than its kind shows: small wrecks do not show from as far as others.
    async fn has_gone(
        &mut self,
        client: &mut impl GhostClient,
        here: Vec3,
        id: &str,
        wreck: &Wreck,
        ctx: &mut ExecContext<'_>,
    ) -> Result<bool> {
        let far_m = self.so_far.shown_m.get(&wreck.kind).copied().unwrap_or_default();
        let is_gone = self.scanner.is_some()
            && norm(sub(wreck.position, here)) <= far_m
            && self.scan(client, safe_unit_toward(here, wreck.position), Some(id), ctx).await?;
        if is_gone {
            let why = format!("a scan no longer shows the {}", wreck.kind);
            self.note(ctx, |so_far| {
                so_far.to_visit.remove(id);
                so_far.finds.left_out.push(why);
            });
        }
        Ok(is_gone)
    }

    /// Goes from `here` to `place`, by cast when that is far: to a lookout, or near enough to loot the wreck there. That
    /// comes with its id and how long another would take, to which the ship rather goes when this one stays shut off.
    async fn go(
        &self,
        client: &mut impl GhostClient,
        [here, place]: [Vec3; 2],
        wreck: Option<(&str, f64)>,
        ctx: &mut ExecContext<'_>,
    ) -> Result<()> {
        // Near enough to loot from, and clear of the wreck.
        let (short_m, gap_m) =
            if wreck.is_some() { (0.7 * self.standoff_m, self.standoff_m) } else { (0.0, 2_000.0) };
        let broke_m = cast_if_far(client, place, short_m, self.cast_over_m, self.refuel, ctx.options, ctx).await?;
        if wreck.is_none() && broke_m.is_some_and(|broke_m| broke_m <= LANDS_BESIDE_M[1]) {
            // Scans reach hundreds of km, so they show as much from beside a lookout.
            return Ok(());
        }
        if ctx.looted_last.is_some() && norm(sub(place, here)) > gap_m {
            // It turns while the goods come aboard, and the Leap waits for them.
            order_flight(client, toward(place)).await?;
        }
        let (id, other_s) = wreck.map_or((None, f64::INFINITY), |(id, other_s)| (Some(id), other_s));
        travel_into_reach(client, place, id, gap_m, other_s, ctx).await.map(drop)
    }

    /// Loots `wreck` beside the ship, and tries once again when the game refuses it. Some wrecks show only while a scan
    /// runs, even from here, and drop out of view a second or more later. So when the game does not list this one, the
    /// ship scans toward it first. Otherwise it tries again from rest, because it may have run out of reach, and the
    /// fastest loot seen to work was one at 524 m/s.
    async fn loot(
        &mut self,
        client: &mut impl GhostClient,
        id: &str,
        wreck: &Wreck,
        ctx: &mut ExecContext<'_>,
    ) -> Result<()> {
        // An order to a printer could hold the loot back until the wreck is out of view again.
        let _looks = NeedsAnswers::new(ctx.options.signals.as_ref());
        let mut loot_started = Instant::now();
        let mut looted = loot_with_room(client, id, self.room_m3, ctx).await?;
        if let Err(ref refusal) = looted {
            if refusal.to_string().contains("No object") {
                let here = ctx.look(client, "looting wrecks").await?.position.unwrap_or(wreck.position);
                if self.has_gone(client, here, id, wreck, ctx).await? {
                    return Ok(());
                }
            } else {
                come_to_rest(client, ctx).await?;
                travel_into_reach(client, wreck.position, Some(id), self.standoff_m, f64::INFINITY, ctx).await?;
            }
            loot_started = Instant::now();
            looted = loot_with_room(client, id, self.room_m3, ctx).await?;
        }
        match looted {
            Ok(answer) => {
                let stacks = answer["contents"].as_array().into_iter().flatten();
                let feral_data = stacks.filter(|stack| stack["type_name"] == "Feral Data");
                let feral_data: f64 = feral_data.filter_map(|stack| stack["quantity"].as_f64()).sum();
                self.note(ctx, |so_far| {
                    so_far.finds.total_looted += 1;
                    so_far.finds.feral_data += feral_data as u64;
                });
                // Others may see this, so it names no place.
                let Finds { total_looted, feral_data, .. } = self.so_far.finds;
                let opened = json!({"goal_id": ctx.options.active_goal_id, "wrecks": total_looted, "feral_data": feral_data});
                ctx.options.log_decision("wrecks_opened", opened);
                if let Some(system) = ctx.seen.as_ref().map(|s| s.solar_system_id).filter(|&s| s != 0) {
                    // Local-only record with wreck coordinates (not in ship::NEWS); callers filter private zones.
                    ctx.options.log_decision("emptied_wreck", json!({
                        "system": system,
                        "x": wreck.position[0],
                        "y": wreck.position[1],
                        "z": wreck.position[2],
                        "count": 1,
                    }));
                }
            }
            Err(refusal) => {
                let why = format!("{refusal:#}");
                ctx.options.log_decision(
                    "loot_refused",
                    json!({"ball_id": id, "kind": wreck.kind, "reason": why}),
                );
                let within = loot_started.elapsed().min(Duration::from_secs(12));
                if is_cloak_refusal(client, Some(&why), within).is_some() {
                    return Err(refusal);
                }
                self.note(ctx, |so_far| {
                    so_far.finds.left_out.push(format!("{}: {why}", wreck.kind));
                });
            }
        }
        Ok(())
    }

    /// Takes back that the ship has been to a wreck, because it has turned away from it.
    fn turn_away(&mut self, id: &str, wreck: Wreck, ctx: &mut ExecContext<'_>) {
        ctx.emptied_containers.remove(id);
        self.note(ctx, |so_far| {
            so_far.finds.new_wrecks -= usize::from(wreck.spawned);
            so_far.finds.visited.pop();
            so_far.to_visit.insert(id.to_owned(), wreck);
        });
    }

    /// Puts a wreck off, because raiders could kill the ship there or because it did not get there. One that was put off
    /// before, or the only wreck left when put off for raiders, is given up.
    fn put_off(&mut self, id: String, why: &str, for_raiders: bool, ctx: &mut ExecContext<'_>) {
        let Wreck { ref kind, put_off, ref shut, .. } = self.so_far.to_visit[&id];
        let (why, gives_up) = (
            format!("{kind}: {why}"),
            put_off || shut.is_some() || (for_raiders && self.so_far.to_visit.len() <= 1),
        );
        ctx.options.log_decision("wreck_put_off", json!({"wreck": id, "gives_up": gives_up, "reason": why}));
        if gives_up {
            self.so_far.finds.raider_skipped += usize::from(for_raiders);
            return self.give_up(id, why, ctx);
        }
        ctx.emptied_containers.remove(&id);
        self.note(ctx, |so_far| {
            let wreck = so_far.to_visit.get_mut(&id).expect("looked up above");
            if for_raiders { wreck.put_off = true } else { wreck.shut = Some(why) }
        });
    }

    /// Never goes to a wreck, because of `why`.
    fn give_up(&mut self, id: String, why: String, ctx: &mut ExecContext<'_>) {
        ctx.emptied_containers.insert(id.clone());
        self.note(ctx, |so_far| {
            so_far.give_up(id);
            so_far.finds.left_out.push(why);
        });
    }

    /// The lookouts ahead: the rest of those that the mission has `named`, or else the fields that are full, the best
    /// first, as many as the ship gets to in time.
    async fn ahead(
        &self,
        client: &mut impl GhostClient,
        named: Option<&[WreckLookout]>,
        ctx: &mut ExecContext<'_>,
    ) -> Result<Vec<Ahead>> {
        if let Some(named) = named {
            let rest = named.iter().skip(self.so_far.set_out_for.len()).cloned();
            return Ok(rest.map(|lookout| Ahead { lookout, wrecks: 0.0, per_min: 0.0 }).collect());
        }
        let snap = ctx.look(client, "choosing the next wreck field").await?;
        let here = snap.position.context("ship position unavailable")?;
        let (system, options) = (snap.solar_system_id, ctx.options);
        let mut clock = options.wreck_clock.clone().filter(|clock| clock.solar_system_id == system);
        if let Some(exchange) = options.signals.as_ref().and_then(|signals| signals.last_exchange()) {
            clock = Some(WreckClock::set(clock, system, exchange));
        }
        let own = options.atlas.as_ref().and_then(|atlas| atlas.system(system));
        let own = own.map_or(&[][..], |system| &system.wreck_fields);
        let table = options.wreck_table.as_deref().map(Atlas::load).transpose()?.unwrap_or_default();
        let table = table.system(system).map_or(&[][..], |system| &system.wreck_fields);
        let mut fields = known_fields(own, table, &self.so_far.visits, here);
        // The one that the round is at is not ahead.
        let is_at = self.so_far.set_out_for.last().filter(|_| self.so_far.stage != Stage::Left);
        fields.retain(|field| is_at.is_none_or(|lookout| !field.is_at(lookout.point)));
        for field in &mut fields {
            field.places.retain(|&place| options.check_destination(system, place).is_ok());
        }
        fields.retain(|field| !field.places.is_empty());
        let now = now_ms();
        let renewed = |emptied_ms| {
            let chance = chance_of_exchange(clock.as_ref(), emptied_ms, now);
            // A small chance is not worth the cast, and the round goes to no field twice for a mere chance.
            let is_worth_it = if emptied_ms < self.so_far.began_ms { chance >= 0.5 } else { chance == 1.0 };
            if is_worth_it { chance } else { 0.0 }
        };
        let mut ahead = fields_ahead(&fields, here, renewed, self.cast_over_m);
        ahead.retain(|field| {
            field.per_min * FD_PER_WRECK >= self.min_fd_per_min
                && options.check_destination(system, field.lookout.point).is_ok()
        });
        let mut left_min = self.left_min();
        ahead.retain(|field| {
            let is_in_time = left_min > 0.0;
            left_min -= field.wrecks / field.per_min;
            is_in_time
        });
        Ok(ahead)
    }

    /// How much time the round has left, in minutes.
    fn left_min(&self) -> f64 {
        (self.so_far.began_ms + EXCHANGE_MS).saturating_sub(now_ms()) as f64 / 60e3
    }

    /// The wrecks found and not yet visited.
    fn left<'a>(&'a self, ctx: &'a ExecContext<'_>) -> impl Iterator<Item = (&'a String, &'a Wreck)> {
        self.so_far.to_visit.iter().filter(|(id, _)| !ctx.emptied_containers.contains(*id))
    }

    /// Which of the wrecks in view that are nearest to `here` were checked by `look_around` and which of them have
    /// something standing before them. Returning both sets lets `next` retry a previously shut wreck only when
    /// `look_around` actually checked it and saw the way free.
    async fn shut_off(
        &self,
        client: &mut impl GhostClient,
        here: Vec3,
        ctx: &ExecContext<'_>,
    ) -> (HashSet<String>, HashSet<String>) {
        let has_choice = self.left(ctx).nth(1).is_some();
        let far_m = |wreck: &Wreck| norm(sub(wreck.position, here));
        let by_leap = PASS_FROM_M..=self.cast_over_m;
        let matters = |wreck: &Wreck| wreck.shut.is_some() || has_choice && by_leap.contains(&far_m(wreck));
        let near = self.left(ctx).filter(|(id, wreck)| self.in_view.contains(*id) && matters(wreck));
        let mut near: Vec<_> = near.map(|(id, wreck)| (wreck.shut.is_none(), far_m(wreck), id.clone())).collect();
        near.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let ids: Vec<String> = near.into_iter().take(LOOKS_AT_ONCE).map(|(_, _, id)| id).collect();
        let checked: HashSet<String> = ids.iter().cloned().collect();
        let just_looted = ctx.looted_last.as_ref().map(|(id, _)| id.as_str());
        let shut = shut_off(client, ids, just_looted).await;
        (checked, shut)
    }

    /// How long the ship would take to something else than the wreck `id` at `place`: to another one near that, or to the
    /// next in a field `ahead` when there is no time for all of them.
    fn other_s(
        &self,
        id: &str,
        place: Vec3,
        ahead: &[Ahead],
        shut: &HashSet<String>,
        ctx: &ExecContext<'_>,
    ) -> f64 {
        let is_other = |(other, wreck): &(&String, &Wreck)| {
            *other != id && !wreck.put_off && wreck.shut.is_none() && !wreck.dead_raider
        };
        let here_s = self.left(ctx).filter(is_other).filter_map(|(other, wreck)| {
            let far_m = norm(sub(wreck.position, place));
            let shut_s = if shut.contains(other) { SHUT_S } else { 0.0 };
            (far_m <= self.cast_over_m).then(|| leg_s(far_m, self.cast_over_m) + shut_s)
        });
        let timed = || ahead.iter().filter(|field| field.per_min > 0.0);
        let ahead_min: f64 = timed().map(|field| field.wrecks / field.per_min).sum();
        let last = timed().next_back().filter(|_| ahead_min > self.left_min());
        here_s.chain(last.map(|field| 60.0 / field.per_min - LOOT_S)).fold(f64::INFINITY, f64::min)
    }

    /// The wreck to visit next from `here`: the nearest, with dead raiders and those that are `shut` off only from much
    /// closer by, and then those where raiders were. One that the ship did not get to waits until `look_around` checks it
    /// and sees its way free. Those that take a cast come last, the one first from which the ship loots the most in the
    /// same time. They wait while a lookout `ahead` is nearer to them or should bring more.
    fn next(
        &self,
        here: Vec3,
        ahead: &[Ahead],
        checked: &HashSet<String>,
        shut: &HashSet<String>,
        ctx: &ExecContext<'_>,
    ) -> Option<(String, Vec3)> {
        let best_ahead = ahead.first().map_or(0.0, |best| best.per_min);
        let wrecks = self.left(ctx).filter(|(_, wreck)| !wreck.dead_raider);
        let places: Vec<_> = wrecks.map(|(_, wreck)| wreck.position).collect();
        self.left(ctx)
            .filter_map(|(id, wreck)| {
                let dist = norm(sub(wreck.position, here));
                let per_min = wrecks_per_min(wreck.position, dist, &places, self.cast_over_m);
                let worth = per_min * if wreck.dead_raider { FD_PER_RAIDER } else { FD_PER_WRECK };
                let behind = if wreck.dead_raider { DEAD_RAIDER_DETOUR_M } else { 0.0 }
                    + if shut.contains(id) { SHUT_DETOUR_M } else { 0.0 };
                let by_cast = dist > self.cast_over_m;
                let nears = ahead.iter().any(|ahead| norm(sub(wreck.position, ahead.lookout.point)) < dist);
                let wanted = worth >= self.min_fd_per_min
                    && (wreck.shut.is_none() || !by_cast && checked.contains(id) && !shut.contains(id))
                    && (!wreck.dead_raider || dist <= DEAD_RAIDER_DETOUR_M)
                    && !(by_cast && (nears || per_min < best_ahead));
                let value = match (by_cast, wreck.put_off || wreck.shut.is_some()) {
                    (true, _) => per_min,
                    (false, true) => f64::MAX,
                    (false, false) => f64::INFINITY,
                };
                wanted.then(|| (value, dist + behind, id.clone(), wreck.position))
            })
            .min_by(|a, b| b.0.total_cmp(&a.0).then(a.1.total_cmp(&b.1)))
            .map(|(_, _, id, position)| (id, position))
    }

    /// Judges ferals listed around `position`:
    /// - If none guard `position` and `raid` is not to be avoided, returns `FeralStop::Clear`.
    /// - Without `self.clear`, checks `Raid::decide_ferals` using live hull, shell, heat, capacitor,
    ///   slugs, and generator power headroom for fitted weapons; approved packs are cleared inline
    ///   when `combat` scope is allowed, or yielded cleanly to the daemon's autonomous `P0:feral_fight`
    ///   when supervised without `combat` scope. Unapproved packs or bad odds skip the stop.
    /// - With `self.clear`, checks weapon, generator power headroom, ammo, `max_shots`, and
    ///   `Raid::assess_clear_of` survivability from standoff; if survivable, moves to standoff, clears
    ///   via `execute_kite_drill`, and verifies `position` is clear afterwards before returning `FeralStop::Clear`.
    async fn handle_ferals_at(
        &mut self,
        client: &mut impl GhostClient,
        label: &str,
        position: Vec3,
        snap: &SafetySnapshot,
        ctx: &mut ExecContext<'_>,
    ) -> Result<FeralStop> {
        let here = snap.position.unwrap_or(position);
        let (raid, guarding, raiders_at) = listed_raiders_at(client, snap, here, position, ctx).await;
        if guarding.is_empty() && !raid.is_to_be_avoided() {
            return Ok(FeralStop::Clear);
        }
        let modules = client.call("list_modules", json!({})).await.unwrap_or_default();
        let mut auto_decision: Option<crate::raid::FeralDecision> = None;
        let plan = match self.clear.clone() {
            Some(plan) => plan,
            None => {
                let player_threat = !snap.all_players.is_empty()
                    || snap.aggressors.iter().any(|a| !a.npc)
                    || !snap.stronger.is_empty()
                    || snap.danger.as_ref().is_some_and(|d| d.must_leave());
                let cloaked = ctx.options.signals.as_ref().is_some_and(|s| s.is_cloaked());
                if guarding.is_empty() || player_threat || cloaked {
                    let reason = if raid.is_to_be_avoided() {
                        raid.reason()
                    } else {
                        format!(
                            "{} feral(s) listed at stop ({}) with no clearing drill configured",
                            guarding.len(),
                            summarize_ferals(&guarding)
                        )
                    };
                    ctx.options.log_decision(
                        "wreck_feral_skip",
                        json!({"label": label, "guarding": guarding.len(), "reason": reason}),
                    );
                    return Ok(FeralStop::Skip(reason));
                }
                let primary = crate::exec::gun_power::primary_weapon_kind_guns(&modules);
                let (weapon_name, kind_weapons) = match primary {
                    Some((name, guns)) => (Some(name), guns),
                    None => (None, Vec::new()),
                };
                let powerable_guns = crate::exec::gun_power::powerable_gun_count(
                    &modules,
                    snap.power_output,
                    snap.power_load,
                    &kind_weapons,
                );
                let power_blocked = !kind_weapons.is_empty() && powerable_guns == 0;
                let uses_slugs = kind_weapons.iter().any(|w| {
                    w["type_name"]
                        .as_str()
                        .is_some_and(|t| t.to_ascii_lowercase().contains("railgun"))
                        || w["charge"]["type_name"]
                            .as_str()
                            .is_some_and(|t| t.to_ascii_lowercase().contains("slug"))
                });
                let slugs_aboard = if uses_slugs {
                    let cargo = client.call("list_cargo", json!({})).await.unwrap_or_default();
                    Some(count_slugs_aboard(Some(&modules), &cargo).total as usize)
                } else {
                    None
                };
                let pref_m = guarding
                    .iter()
                    .map(|r| FeralProfile::of(&r.type_name).preferred_range_m)
                    .fold(0.0_f64, f64::max)
                    .clamp(5_000.0, DRILL_MAX_RANGE_M - 2_000.0);
                let anchor = guarding
                    .iter()
                    .filter_map(|r| r.position)
                    .min_by(|a, b| norm(sub(*a, here)).total_cmp(&norm(sub(*b, here))))
                    .unwrap_or(position);
                let anchor_dist = norm(sub(anchor, here));
                let stop_point = if anchor_dist > DRILL_MAX_RANGE_M - 2_000.0 {
                    add(anchor, scale(safe_unit_toward(anchor, here), pref_m))
                } else {
                    here
                };
                let span_m = norm(sub(stop_point, here));
                let guarding_at_stop: Vec<NearbyShipSummary> = guarding
                    .iter()
                    .map(|r| {
                        let least_m = (r.distance_m - span_m).abs();
                        let distance_m = raiders_at
                            .get(&r.ball_id)
                            .map_or(least_m, |at| norm(sub(*at, stop_point)));
                        NearbyShipSummary { distance_m, ..r.clone() }
                    })
                    .collect();
                let target = crate::raid::Target { leap_out_mps: None, ..snap.as_target(&ctx.limits) };
                let input = FeralFightInput {
                    target,
                    shell_points: snap.shell_points,
                    internal_k: snap.internal_k,
                    overheat_at_k: snap.overheat_at_k,
                    cap_mj: snap.capacitor,
                    guns: powerable_guns,
                    power_blocked,
                    slugs_aboard,
                    in_fight: false,
                    hull_drop_since_start: 0.0,
                    ferals_killed_since_start: 0,
                };
                let decision = match Raid::decide_ferals(&guarding_at_stop, input) {
                    Some(decision) if decision.fight => decision,
                    other => {
                        let reason = other.map(|d| d.reason).unwrap_or_else(|| {
                            if raid.is_to_be_avoided() {
                                raid.reason()
                            } else {
                                format!(
                                    "{} feral(s) listed at stop ({}) with no clearing drill configured",
                                    guarding.len(),
                                    summarize_ferals(&guarding)
                                )
                            }
                        });
                        ctx.options.log_decision(
                            "wreck_feral_skip",
                            json!({"label": label, "guarding": guarding.len(), "reason": reason}),
                        );
                        return Ok(FeralStop::Skip(reason));
                    }
                };
                let combat_allowed = ctx.options.allowed_scopes.is_empty()
                    || ctx.options.allowed_scopes.iter().any(|s| s == "combat");
                if !combat_allowed {
                    if ctx.options.signals.is_none() {
                        let reason = format!(
                            "{} feral(s) listed ({}) and mission lacks combat scope",
                            guarding.len(),
                            summarize_ferals(&guarding)
                        );
                        ctx.options.log_decision(
                            "wreck_feral_skip",
                            json!({"label": label, "guarding": guarding.len(), "reason": reason}),
                        );
                        return Ok(FeralStop::Skip(reason));
                    }
                    let weapon_reach_m = weapon_name
                        .as_deref()
                        .and_then(ghost_world::wire::combat_weapon_range_m)
                        .unwrap_or(DRILL_MAX_RANGE_M);
                    let engage_m = decision
                        .preferred_range_m
                        .max(weapon_reach_m)
                        .min(weapon_reach_m);
                    let any_in_reach = guarding
                        .iter()
                        .any(|r| r.distance_m.is_finite() && r.distance_m <= engage_m);
                    if !any_in_reach {
                        if let Err(why) = ctx.options.check_destination(snap.solar_system_id, stop_point) {
                            return Ok(FeralStop::Skip(format!("clearing standoff blocked: {why:#}")));
                        }
                        let casts = usize::from(span_m > self.cast_over_m);
                        if casts > 0
                            && let Some(why) = self.lacks_fuel(client, snap, casts, ctx).await
                        {
                            self.low_fuel = Some((label.to_owned(), why.clone()));
                            return Ok(FeralStop::Skip(why));
                        }
                        if span_m > 2_000.0 {
                            let listed: HashSet<String> = snap
                                .npcs
                                .iter()
                                .chain(&snap.all_players)
                                .map(|s| s.ball_id.clone())
                                .collect();
                            let expected: Vec<String> = guarding.iter().map(|r| r.type_name.clone()).collect();
                            ctx.lookout = Some(Lookout { listed, expected });
                            let moved = on_heap(|| self.go(client, [here, stop_point], None, ctx)).await;
                            ctx.lookout = None;
                            if let Err(err) = moved {
                                let why = format!("{err:#}");
                                if why.contains(BINGO_FUEL) {
                                    self.low_fuel = Some((label.to_owned(), why.clone()));
                                    return Ok(FeralStop::Skip(why));
                                }
                                if err.is::<NoWay>() {
                                    return Ok(FeralStop::Skip(format!("cannot reach clearing standoff: {why}")));
                                }
                                return Err(err);
                            }
                            ctx.raiders_at = None;
                            let arrived = ctx.look(client, "verifying ferals from standoff").await?;
                            let arrived_mods = client.call("list_modules", json!({})).await.unwrap_or_default();
                            let arrived_guns = crate::exec::gun_power::primary_weapon_kind_guns(&arrived_mods)
                                .map(|(_, g)| g)
                                .unwrap_or_default();
                            let arrived_powerable = crate::exec::gun_power::powerable_gun_count(
                                &arrived_mods,
                                arrived.power_output,
                                arrived.power_load,
                                &arrived_guns,
                            );
                            let arrived_in_reach: Vec<NearbyShipSummary> = arrived
                                .npcs
                                .iter()
                                .filter(|r| {
                                    !crate::raid::is_peaceful(r)
                                        && crate::raid::is_armed(r)
                                        && r.distance_m.is_finite()
                                        && r.distance_m <= engage_m
                                })
                                .cloned()
                                .collect();
                            let recheck = Raid::decide_ferals(
                                &arrived_in_reach,
                                FeralFightInput {
                                    target: crate::raid::Target { leap_out_mps: None, ..arrived.as_target(&ctx.limits) },
                                    shell_points: arrived.shell_points,
                                    internal_k: arrived.internal_k,
                                    overheat_at_k: arrived.overheat_at_k,
                                    cap_mj: arrived.capacitor,
                                    guns: arrived_powerable,
                                    power_blocked: !arrived_guns.is_empty() && arrived_powerable == 0,
                                    slugs_aboard,
                                    in_fight: false,
                                    hull_drop_since_start: 0.0,
                                    ferals_killed_since_start: 0,
                                },
                            );
                            if !recheck.as_ref().is_some_and(|d| d.fight) {
                                let why = recheck
                                    .map(|d| d.reason)
                                    .unwrap_or_else(|| "no fightable ferals in reach at standoff".into());
                                return Ok(FeralStop::Skip(why));
                            }
                        }
                    }
                    let _ = client.call("stop", json!({})).await;
                    ctx.options.log_decision(
                        "wreck_feral_yield",
                        json!({
                            "label": label,
                            "raiders": guarding.len(),
                            "guns": powerable_guns,
                            "summary": decision.summary,
                        }),
                    );
                    return Ok(FeralStop::YieldToDaemon(decision.summary));
                }
                let standoff_m = DEFAULT_CLEAR_STANDOFF_M
                    .min(decision.preferred_range_m)
                    .clamp(5_000.0, DRILL_MAX_RANGE_M - 2_000.0);
                auto_decision = Some(decision);
                ClearFerals {
                    weapon: weapon_name.map(ModuleTarget::ByName),
                    moves: None,
                    max_range_m: Some(DRILL_MAX_RANGE_M),
                    min_range_m: Some(standoff_m),
                    max_shots: Some(DEFAULT_CLEAR_MAX_SHOTS),
                }
            }
        };
        if guarding.is_empty() {
            return Ok(FeralStop::Skip(raid.reason()));
        }
        if guarding.iter().any(|r| r.type_name.trim().is_empty()) {
            return Ok(FeralStop::Skip(
                "listed feral has unknown type; cannot target with clearing drill".into(),
            ));
        }
        let mut types: Vec<String> = guarding.iter().map(|r| r.type_name.clone()).collect();
        types.sort();
        types.dedup();
        let max_shots = plan.max_shots.unwrap_or(DEFAULT_CLEAR_MAX_SHOTS);
        if max_shots < guarding.len() {
            return Ok(FeralStop::Skip(format!(
                "{} feral(s) listed exceed clear max_shots ({max_shots})",
                guarding.len()
            )));
        }
        let weapon_target = plan.weapon.clone().unwrap_or_else(|| ModuleTarget::ByName("Railgun".into()));
        let weapons = match resolve_modules(client, &weapon_target).await {
            Ok(w) if !w.is_empty() => w,
            _ => {
                return Ok(FeralStop::Skip(format!(
                    "no clearing weapon fitted ({})",
                    weapon_target.describe()
                )));
            }
        };
        let root_mods = modules.get("result").unwrap_or(&modules);
        let matched_mods: Vec<&Value> = root_mods["modules"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|m| weapons.iter().any(|w| w.module_id == m["module_id"]))
            .collect();
        let powerable_guns = if matched_mods.is_empty() {
            weapons.len()
        } else {
            crate::exec::gun_power::powerable_gun_count(
                &modules,
                snap.power_output,
                snap.power_load,
                &matched_mods,
            )
        };
        if powerable_guns == 0 {
            let reason = format!(
                "clearing weapon(s) ({}) lack generator power headroom",
                weapon_target.describe()
            );
            ctx.options.log_decision(
                "wreck_clear_skip",
                json!({"label": label, "reason": reason}),
            );
            return Ok(FeralStop::Skip(reason));
        }
        if let Err(why) = check_clear_charges(client, &weapons, guarding.len()).await {
            return Ok(FeralStop::Skip(why));
        }
        let max_range_m = plan.max_range_m.unwrap_or(DRILL_MAX_RANGE_M);
        let standoff_m = plan
            .min_range_m
            .unwrap_or_else(|| DEFAULT_CLEAR_STANDOFF_M.min((max_range_m - 5_000.0).max(5_000.0)));
        let anchor = guarding
            .iter()
            .filter_map(|r| r.position)
            .min_by(|a, b| norm(sub(*a, here)).total_cmp(&norm(sub(*b, here))))
            .unwrap_or(position);
        let anchor_dist = norm(sub(anchor, here));
        let stop_point = if anchor_dist > max_range_m - 2_000.0 {
            add(anchor, scale(safe_unit_toward(anchor, here), standoff_m))
        } else {
            here
        };
        if let Err(why) = ctx.options.check_destination(snap.solar_system_id, stop_point) {
            return Ok(FeralStop::Skip(format!("clearing standoff blocked: {why:#}")));
        }
        let span_m = norm(sub(stop_point, here));
        let raiders_at_stop: Vec<NearbyShipSummary> = snap
            .npcs
            .iter()
            .map(|r| {
                let least_m = (r.distance_m - span_m).abs();
                let distance_m = raiders_at.get(&r.ball_id).map_or(least_m, |at| norm(sub(*at, stop_point)));
                NearbyShipSummary { distance_m, ..r.clone() }
            })
            .collect();
        let target = crate::raid::Target { leap_out_mps: None, corruption: None, ..snap.as_target(&ctx.limits) };
        let assessment = Raid::assess_clear_of(raiders_at_stop, target, powerable_guns);
        if !assessment.survivable {
            ctx.options.log_decision(
                "wreck_clear_skip",
                json!({"label": label, "assessment": assessment}),
            );
            return Ok(FeralStop::Skip(assessment.reason));
        }
        let casts = usize::from(span_m > self.cast_over_m);
        if casts > 0
            && let Some(why) = self.lacks_fuel(client, snap, casts, ctx).await
        {
            self.low_fuel = Some((label.to_owned(), why.clone()));
            return Ok(FeralStop::Skip(why));
        }
        if let Some(decision) = &auto_decision {
            ctx.options.log_decision(
                "fight_or_leave",
                json!({
                    "kind": "feral",
                    "choice": "fight",
                    "source": "wreck_round",
                    "who": decision.who,
                    "count": decision.count,
                    "reason": decision.reason,
                    "summary": decision.summary,
                    "expected_damage_if_fought": decision.expected_damage_if_fought.round(),
                    "expected_clear_s": decision.expected_clear_s.round(),
                }),
            );
            ctx.options.say(&decision.summary);
        }
        ctx.options.log_decision(
            "wreck_clear_start",
            json!({
                "label": label,
                "raiders": guarding.len(),
                "guns": powerable_guns,
                "types": types,
                "stop_point": stop_point,
                "assessment": assessment,
            }),
        );
        if span_m > 2_000.0 {
            let listed: HashSet<String> = snap
                .npcs
                .iter()
                .chain(&snap.all_players)
                .map(|s| s.ball_id.clone())
                .collect();
            ctx.lookout = Some(Lookout { listed, expected: types.clone() });
            let moved = on_heap(|| self.go(client, [here, stop_point], None, ctx)).await;
            ctx.lookout = None;
            if let Err(err) = moved {
                let why = format!("{err:#}");
                if why.contains(BINGO_FUEL) {
                    self.low_fuel = Some((label.to_owned(), why.clone()));
                    return Ok(FeralStop::Skip(why));
                }
                if err.is::<NoWay>() {
                    return Ok(FeralStop::Skip(format!("cannot reach clearing standoff: {why}")));
                }
                return Err(err);
            }
            ctx.raiders_at = None;
            let arrived = ctx.look(client, "verifying ferals from clearing standoff").await?;
            let recheck_target =
                crate::raid::Target { leap_out_mps: None, corruption: None, ..arrived.as_target(&ctx.limits) };
            let recheck = Raid::assess_clear_of(arrived.npcs.clone(), recheck_target, powerable_guns);
            if !recheck.survivable {
                ctx.options.log_decision(
                    "wreck_clear_abort",
                    json!({"label": label, "assessment": recheck}),
                );
                return Ok(FeralStop::Skip(recheck.reason));
            }
            let mut armed_in_range = 0usize;
            for npc in &arrived.npcs {
                if !crate::raid::is_peaceful(npc) && crate::raid::is_armed(npc) && npc.distance_m <= max_range_m {
                    armed_in_range += 1;
                    if npc.type_name.trim().is_empty() {
                        return Ok(FeralStop::Skip(
                            "unknown feral appeared at clearing standoff; aborting clear".into(),
                        ));
                    }
                    if !types.iter().any(|t| t.eq_ignore_ascii_case(&npc.type_name)) {
                        types.push(npc.type_name.clone());
                    }
                }
            }
            if max_shots < armed_in_range {
                return Ok(FeralStop::Skip(format!(
                    "{armed_in_range} feral(s) in range at standoff exceed clear max_shots ({max_shots})"
                )));
            }
            if armed_in_range > guarding.len()
                && let Err(why) = check_clear_charges(client, &weapons, armed_in_range).await
            {
                return Ok(FeralStop::Skip(why));
            }
        }
        let moves = match &plan.moves {
            Some(lines) => Some(crate::exec::combat::helm::drill_strategy(lines)?),
            None => None,
        };
        let empty_kills = BTreeMap::new();
        let drill_params = KiteDrillParams {
            weapon: weapon_target,
            allowed_types: &types,
            ship: None,
            target_ball_id: None,
            max_shots,
            max_kills: None,
            kills_wanted: &empty_kills,
            loot_kills: false,
            room_m3: self.room_m3,
            min_range_m: if moves.is_some() { None } else { Some(standoff_m) },
            max_range_m,
            move_up_m: max_range_m * 1.5,
            watch: Duration::from_secs(5),
            slug_speed_mps: DEFAULT_SLUG_SPEED_MPS,
            abort_other_m: None,
            break_on_lock: false,
            follow_lead: false,
            alternate_follow_lead: false,
            launch_s: LAUNCH_S,
            alternate_launch_s: None,
            unarmed: false,
            max_ship_mps: if moves.is_some() { f64::INFINITY } else { CRUISE_MPS },
            cross_mps: None,
            moves,
            offline_after: false,
            pilot: None,
            hunt_players: false,
            min_hours: None,
            hunt: None,
            lookouts: None,
            repeat: false,
            between_wrecks: false,
            opportunistic: false,
            spar: None,
        };
        let _ = crate::exec::gun_power::arm_drill_weapons(
            client,
            &weapons,
            ctx.options,
            "clearing ferals at wreck stop",
        )
        .await;
        let drill_res = on_heap(|| execute_kite_drill(client, &drill_params, ctx)).await;
        ctx.drills = false;
        match drill_res {
            Ok(summary) => {
                let kills = summary["kills"].as_u64().unwrap_or(0) as usize;
                if kills > 0 {
                    self.note(ctx, |so_far| so_far.finds.ferals_cleared += kills);
                }
                ctx.options.log_decision(
                    "wreck_clear_done",
                    json!({"label": label, "kills": kills, "shots": summary["shots_fired"]}),
                );
            }
            Err(err) => {
                let control_interrupt = ctx.options.control_file.as_deref().is_some_and(|ctrl| {
                    crate::daemon::stop_requested(ctrl).is_some() || crate::daemon::park_requested(ctrl).is_some()
                });
                if err.is::<Interrupted>() || control_interrupt {
                    return Err(err);
                }
                let why = format!("{err:#}");
                if why.contains(BINGO_FUEL) {
                    self.low_fuel = Some((label.to_owned(), why.clone()));
                    return Ok(FeralStop::Skip(why));
                }
                if err.is::<NoWay>() || why.starts_with("kite_drill fired 0 shots:") {
                    ctx.options.log_decision(
                        "wreck_clear_done",
                        json!({"label": label, "error": why}),
                    );
                } else {
                    return Err(err);
                }
            }
        }
        ctx.raiders_at = None;
        let after_snap = ctx.look(client, "verifying ferals cleared").await?;
        let after_here = after_snap.position.unwrap_or(position);
        let (after_raid, after_guarding, _) = listed_raiders_at(client, &after_snap, after_here, position, ctx).await;
        if after_guarding.is_empty() && !after_raid.is_to_be_avoided() {
            Ok(FeralStop::Clear)
        } else {
            let rem = after_guarding.len().max(after_raid.raiders.len());
            Ok(FeralStop::Skip(format!("{rem} feral(s) remained after clearing drill")))
        }
    }

    /// Flies from `here` to `place` while watching `list_ships` for newly revealed feral packs.
    /// If a pack is revealed after a cast or mid-approach with no survivable clearing drill, stops
    /// short and turns away before entering its reach.
    #[allow(clippy::too_many_arguments)]
    async fn go_watching_ferals(
        &mut self,
        client: &mut impl GhostClient,
        mut here: Vec3,
        place: Vec3,
        wreck: Option<(&str, f64)>,
        label: &str,
        snap: &SafetySnapshot,
        ctx: &mut ExecContext<'_>,
    ) -> Result<GoOutcome> {
        let (short_m, gap_m) =
            if wreck.is_some() { (0.7 * self.standoff_m, self.standoff_m) } else { (0.0, 2_000.0) };
        let broke_m = cast_if_far(client, place, short_m, self.cast_over_m, self.refuel, ctx.options, ctx).await?;
        if broke_m.is_some() {
            ctx.raiders_at = None;
            let landed = ctx.look(client, "checking ferals after cast").await?;
            match self.handle_ferals_at(client, label, place, &landed, ctx).await? {
                FeralStop::Clear => {}
                FeralStop::Skip(why) => {
                    ctx.options.log_decision(
                        "wreck_turn_away",
                        json!({"label": label, "place": place, "stage": "post_cast", "reason": why}),
                    );
                    return Ok(GoOutcome::TurnedAway(why));
                }
                FeralStop::YieldToDaemon(why) => return Ok(GoOutcome::YieldToDaemon(why)),
            }
            here = ctx.seen.as_ref().and_then(|s| s.position).unwrap_or(here);
        }
        if wreck.is_none() && broke_m.is_some_and(|broke_m| broke_m <= LANDS_BESIDE_M[1]) {
            return Ok(GoOutcome::Arrived);
        }
        if ctx.looted_last.is_some() && norm(sub(place, here)) > gap_m {
            order_flight(client, toward(place)).await?;
        }
        let (id, other_s) = wreck.map_or((None, f64::INFINITY), |(id, other_s)| (Some(id), other_s));
        let mut listed: HashSet<String> = snap
            .npcs
            .iter()
            .chain(&snap.all_players)
            .map(|s| s.ball_id.clone())
            .collect();
        if let Some(seen) = &ctx.seen {
            listed.extend(seen.npcs.iter().chain(&seen.all_players).map(|s| s.ball_id.clone()));
        }
        for _ in 0..5 {
            ctx.lookout = Some(Lookout { listed: listed.clone(), expected: Vec::new() });
            let travelled = travel_into_reach(client, place, id, gap_m, other_s, ctx).await;
            ctx.lookout = None;
            let out = travelled?;
            if out["stopped_short"] != true {
                return Ok(GoOutcome::Arrived);
            }
            ctx.raiders_at = None;
            let fresh = ctx.look(client, "checking newly listed ships on approach").await?;
            listed.extend(fresh.npcs.iter().chain(&fresh.all_players).map(|s| s.ball_id.clone()));
            match self.handle_ferals_at(client, label, place, &fresh, ctx).await? {
                FeralStop::Clear => {}
                FeralStop::Skip(why) => {
                    ctx.options.log_decision(
                        "wreck_turn_away",
                        json!({"label": label, "place": place, "stage": "approach", "reason": why}),
                    );
                    return Ok(GoOutcome::TurnedAway(why));
                }
                FeralStop::YieldToDaemon(why) => return Ok(GoOutcome::YieldToDaemon(why)),
            }
        }
        let why = "approach repeatedly stopped by newly listed ships".to_owned();
        ctx.options.log_decision(
            "wreck_turn_away",
            json!({"label": label, "place": place, "stage": "approach", "reason": why}),
        );
        Ok(GoOutcome::TurnedAway(why))
    }

    /// Goes to a lookout and scans from there, unless the ship cannot get to it or listed ferals
    /// block it without a survivable clearing drill.
    async fn scan_from(
        &mut self,
        client: &mut impl GhostClient,
        lookout: &WreckLookout,
        name: &str,
        ctx: &mut ExecContext<'_>,
    ) -> Result<()> {
        let snap = ctx.look(client, "on a wreck round").await?;
        match self.handle_ferals_at(client, name, lookout.point, &snap, ctx).await? {
            FeralStop::Clear => {}
            FeralStop::Skip(why) => {
                if self.low_fuel.is_none() {
                    self.note(ctx, |so_far| {
                        so_far.finds.left_out.push(format!("{name}: {why}"));
                        so_far.leave();
                    });
                }
                return Ok(());
            }
            FeralStop::YieldToDaemon(why) => return Err(feral_yield_err(&why)),
        }
        let snap = ctx.seen.clone().unwrap_or(snap);
        let here = snap.position.unwrap_or(lookout.point);
        let casts = usize::from(norm(sub(lookout.point, here)) > self.cast_over_m);
        if let Some(why) = self.lacks_fuel(client, &snap, casts, ctx).await {
            self.low_fuel = Some((name.to_owned(), why));
            return Ok(());
        }
        match self.go_watching_ferals(client, here, lookout.point, None, name, &snap, ctx).await {
            Ok(GoOutcome::Arrived) => {}
            Ok(GoOutcome::TurnedAway(why)) => {
                if self.low_fuel.is_none() {
                    self.note(ctx, |so_far| {
                        so_far.finds.left_out.push(format!("{name}: {why}"));
                        so_far.leave();
                    });
                }
                return Ok(());
            }
            Ok(GoOutcome::YieldToDaemon(why)) => return Err(feral_yield_err(&why)),
            Err(err) => {
                self.leave_out(name, err, ctx)?;
                if self.low_fuel.is_none() {
                    self.note(ctx, SoFar::leave);
                }
                return Ok(());
            }
        }
        let landed = ctx.look(client, "on a wreck round").await?;
        let here = landed.position.unwrap_or(lookout.point);
        match self.handle_ferals_at(client, name, here, &landed, ctx).await? {
            FeralStop::Clear => {}
            FeralStop::Skip(why) => {
                if self.low_fuel.is_none() {
                    self.note(ctx, |so_far| {
                        so_far.finds.left_out.push(format!("{name}: {why}"));
                        so_far.leave();
                    });
                }
                return Ok(());
            }
            FeralStop::YieldToDaemon(why) => return Err(feral_yield_err(&why)),
        }
        let here = ctx.seen.as_ref().and_then(|s| s.position).unwrap_or(here);
        let at_ms = now_ms();
        for aim in scan_aims(here, &lookout.beacons) {
            self.scan(client, aim, None, ctx).await?;
        }
        self.note(ctx, |so_far| so_far.stage = Stage::Scanned(at_ms));
        Ok(())
    }

    /// Visits and loots the wrecks found so far and those that come into view on the way. The lookouts `ahead` have
    /// their fuel before a wreck that takes a cast.
    async fn loot_found(
        &mut self,
        client: &mut impl GhostClient,
        ahead: &[Ahead],
        ctx: &mut ExecContext<'_>,
    ) -> Result<()> {
        while self.low_fuel.is_none() && !self.so_far.to_visit.is_empty() {
            let mut snap = ctx.look(client, "looting wrecks").await?;
            let here = snap.position.unwrap_or([0.0; 3]);
            let (checked, shut) = self.shut_off(client, here, ctx).await;
            let Some((id, position)) = self.next(here, ahead, &checked, &shut, ctx) else {
                break;
            };
            let wreck_kind = self.so_far.to_visit[&id].kind.clone();
            match self.handle_ferals_at(client, &wreck_kind, position, &snap, ctx).await? {
                FeralStop::Clear => {}
                FeralStop::Skip(why) => {
                    if self.low_fuel.is_none() {
                        self.put_off(id, &why, true, ctx);
                    }
                    continue;
                }
                FeralStop::YieldToDaemon(why) => return Err(feral_yield_err(&why)),
            }
            snap = ctx.seen.clone().unwrap_or(snap);
            let here = snap.position.unwrap_or(here);
            let by_cast = norm(sub(position, here)) > self.cast_over_m;
            let casts = if by_cast { 1 + ahead.len() } else { 0 };
            if let Some(why) = self.lacks_fuel(client, &snap, casts, ctx).await {
                if casts <= 1 {
                    self.low_fuel = Some((self.so_far.to_visit[&id].kind.clone(), why));
                }
                break;
            }
            let wreck = self.so_far.to_visit[&id].clone();
            if !self.in_view.contains(&id) && self.has_gone(client, here, &id, &wreck, ctx).await? {
                continue;
            }
            // Never found again, because a wreck that cannot be looted stays in view.
            ctx.emptied_containers.insert(id.clone());
            self.note(ctx, |so_far| {
                so_far.to_visit.remove(&id);
                so_far.finds.new_wrecks += usize::from(wreck.spawned);
                so_far.finds.visited.push(id.clone());
            });

            let other_s = self.other_s(&id, position, ahead, &shut, ctx);
            match on_heap(|| self.go_watching_ferals(client, here, position, Some((&id, other_s)), &wreck.kind, &snap, ctx)).await {
                Ok(GoOutcome::Arrived) => {}
                Ok(GoOutcome::TurnedAway(why)) => {
                    self.turn_away(&id, wreck, ctx);
                    if self.low_fuel.is_none() {
                        self.put_off(id, &why, true, ctx);
                    }
                    continue;
                }
                Ok(GoOutcome::YieldToDaemon(why)) => {
                    self.turn_away(&id, wreck, ctx);
                    return Err(feral_yield_err(&why));
                }
                Err(err) => {
                    if err.is::<NoWay>() {
                        self.turn_away(&id, wreck, ctx);
                        self.put_off(id, &format!("{err:#}"), false, ctx);
                    } else {
                        self.leave_out(&wreck.kind, err, ctx)?;
                    }
                    continue;
                }
            }

            if npcs_in(&list_ships(client).await.unwrap_or_default()).next().is_some() {
                ctx.raiders_at = None;
                let arrived = ctx.look(client, "checking ferals at wreck").await?;
                match self.handle_ferals_at(client, &wreck.kind, position, &arrived, ctx).await? {
                    FeralStop::Clear => {}
                    FeralStop::Skip(why) => {
                        self.turn_away(&id, wreck, ctx);
                        if self.low_fuel.is_none() {
                            self.put_off(id, &why, true, ctx);
                        }
                        continue;
                    }
                    FeralStop::YieldToDaemon(why) => {
                        self.turn_away(&id, wreck, ctx);
                        return Err(feral_yield_err(&why));
                    }
                }
            }
            self.loot(client, &id, &wreck, ctx).await?;
            self.look_around(client, self.nearby_m, ctx).await;
        }
        let shut = self.so_far.to_visit.iter().filter_map(|(id, wreck)| Some((id.clone(), wreck.shut.clone()?)));
        for (id, why) in shut.collect::<Vec<_>>() {
            self.give_up(id, why, ctx);
        }
        Ok(())
    }
}

/// Maximum time to wait at the end of a wreck round for an already-running Debris refine job to
/// complete and be collected by `MachineWork` so its unwanted outputs can be left behind in the field.
const REFINE_SETTLE_WAIT: Duration = Duration::from_secs(15);

/// When `ctx.drop` (after `ctx.keep`) is non-empty and the area is calm, waits briefly while
/// holding [`OnlyWaits`] for any in-flight salvage refine job (Debris / Cargo Debris) to finish
/// and be collected by `MachineWork` so its unwanted refine outputs are dropped before leaving.
async fn settle_salvage_refine(client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<()> {
    if ctx.options.signals.is_none() || effective_drop(&ctx.drop, &ctx.keep).is_empty() {
        return Ok(());
    }
    let snap = ctx.look(client, "checking salvage refine before leaving").await?;
    if !snap.aggressors.is_empty() || snap.raiders_are_dangerous || !snap.nearby_players.is_empty() {
        return Ok(());
    }
    let salvage_state = |ind: &Value| {
        let slots = parse_industry_slots(ind);
        let mut any_active = false;
        let mut any_ready = false;
        for (key, slot) in &slots {
            if !key.starts_with("id:")
                || !slot.is_refiner
                || slot.state == IndustryJobState::Idle
                || !slot
                    .recipe_id
                    .is_some_and(|rid| crate::refine::SALVAGE.iter().any(|(_, id, _)| *id == rid))
            {
                continue;
            }
            any_active = true;
            if slot.state == IndustryJobState::Ready {
                any_ready = true;
            }
        }
        (any_active, any_ready)
    };
    let ind = client.call("list_industry", json!({})).await.unwrap_or_default();
    let (any_active, mut saw_ready) = salvage_state(&ind);
    if !any_active {
        return Ok(());
    }
    let _only_waits = OnlyWaits::new(ctx.options.signals.as_ref());
    let deadline = Instant::now() + REFINE_SETTLE_WAIT;
    while Instant::now() < deadline {
        let left = deadline.saturating_duration_since(Instant::now());
        let step_wait = left.min(Duration::from_secs(2));
        let ev = ctx
            .watch(client, &["industry_job_ready"], step_wait, "waiting for salvage refine")
            .await?;
        if ev.is_some() {
            saw_ready = true;
            // Brief yield while still holding OnlyWaits so MachineWork collects the finished job.
            let _ = ctx
                .watch(client, &[], Duration::from_millis(1_500), "collecting salvage refine")
                .await?;
        }
        let ind = client.call("list_industry", json!({})).await.unwrap_or_default();
        let (any_active, any_ready) = salvage_state(&ind);
        if !any_active {
            break;
        }
        if any_ready {
            saw_ready = true;
        } else if saw_ready {
            // The initial job has already been collected and MachineWork started another batch.
            break;
        }
    }
    Ok(())
}

/// Executes `Step::WreckRound`.
pub async fn execute_wreck_round(
    client: &mut impl GhostClient,
    params: &WreckRoundParams<'_>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let mut round = Round {
        room_m3: params.room.unwrap_or(DEFAULT_ROOM_M3),
        standoff_m: params.standoff_m.unwrap_or(DEFAULT_LOOT_STANDOFF_M),
        refuel: params.refuel != Some(false),
        fuel_floor_kg: params.fuel_floor_kg.unwrap_or(DEFAULT_FUEL_FLOOR_KG),
        min_fd_per_min: params.min_fd_per_min.unwrap_or(0.0),
        cast_over_m: params.cast_over_m.unwrap_or(DEFAULT_CAST_OVER_M),
        nearby_m: params.nearby_m.unwrap_or(DEFAULT_NEARBY_WRECK_SWEEP_M),
        clear: params.clear.cloned(),
        scanner: None,
        in_view: HashSet::new(),
        so_far: ctx.options.progress.get(),
        low_fuel: None,
    };
    ctx.emptied_containers.extend(ctx.options.known_wrecks.iter().cloned());
    ctx.emptied_containers.extend(round.so_far.finds.visited.iter().cloned());
    ctx.emptied_containers.extend(round.so_far.given_up.iter().cloned());

    let modules = client.call("list_modules", json!({})).await?;
    // Without a sensor the game takes the order for a scan, and then the scan fails.
    let scans_with = [SCANNER, "Gravity Sensor"].map(str::to_owned).to_vec();
    let requires = Requirements { modules: scans_with, ..Requirements::default() };
    if params.lookouts.is_none_or(|named| !named.is_empty())
        && let Some(what) = what_is_lacking(&requires, &modules, &Value::Null, 0.0)
    {
        anyhow::bail!("{UNMET}: {what}, without which a wreck_round finds no wrecks");
    }
    if round.so_far.began_ms == 0 {
        round.so_far.began_ms = now_ms();
    }
    round.scanner = params.scanner_id.map(Value::from).or_else(|| {
        let mut modules = modules["modules"].as_array()?.iter();
        let is_scanner = |module: &&Value| module["type_name"].as_str().is_some_and(|n| n.eq_ignore_ascii_case(SCANNER));
        Some(modules.find(is_scanner)?["module_id"].clone())
    });

    if round.refuel
        && let Err(err) = execute_refuel(client, FuelWanted::default(), ctx.options, Some(ctx)).await
        && err.is::<Interrupted>()
    {
        return Err(err);
    }

    if round.nearby_m > 0.0 && round.so_far.stage != Stage::SetOut {
        round.look_around(client, round.nearby_m, ctx).await;
    }
    let mut ahead = round.ahead(client, params.lookouts, ctx).await?;
    loop {
        if round.so_far.stage == Stage::SetOut
            && let Some(number) = round.so_far.set_out_for.len().checked_sub(1)
        {
            let (lookout, name) = (round.so_far.set_out_for[number].clone(), name_of(&round.so_far.set_out_for, number));
            on_heap(|| round.scan_from(client, &lookout, &name, ctx)).await?;
        }
        on_heap(|| round.loot_found(client, &ahead, ctx)).await?;
        if round.low_fuel.is_some() {
            break;
        }
        round.note(ctx, SoFar::leave);
        ahead = round.ahead(client, params.lookouts, ctx).await?;
        if ahead.is_empty() {
            break;
        }
        let Ahead { lookout, wrecks, per_min } = ahead.remove(0);
        if params.lookouts.is_none() {
            let more = ahead.iter().map(|field| json!([field.lookout.name, field.per_min])).collect::<Vec<_>>();
            ctx.options.log_decision("wreck_field", json!({
                "name": lookout.name, "point": lookout.point, "wrecks": wrecks, "per_min": per_min, "others": more,
            }));
        }
        round.note(ctx, |so_far| so_far.set_out(lookout));
    }

    let mut dropped = 0usize;
    if !ctx.drop.is_empty() {
        see_emptied(client, None, ctx).await?;
        settle_salvage_refine(client, ctx).await?;
        dropped += drop_unwanted(client, false, ctx).await?;
    }

    let mut returned = false;
    if let Some(home) = params.return_to {
        let options = RunOptions { exempt_from_bingo: true, ..ctx.options.clone() };
        if cast_if_far(client, home, 0.0, round.cast_over_m, round.refuel, &options, ctx).await?.is_none() {
            see_emptied(client, Some(toward(home)), ctx).await?;
        }
        let mut return_ctx = ExecContext::new(ctx.baseline_hull_damage, &options);
        travel_point_multihop(client, home, 500.0, &mut return_ctx).await?;
        returned = true;
    }
    see_emptied(client, None, ctx).await?;
    if returned && !ctx.drop.is_empty() {
        dropped += drop_unwanted(client, false, ctx).await?;
    }
    let stacks = if round.so_far.finds.total_looted > 0 { merge_stacks(client, ctx).await? } else { None };

    let Round { so_far: SoFar { mut finds, set_out_for, .. }, low_fuel, .. } = round;
    let named = params.lookouts.unwrap_or(&set_out_for);
    if let Some((what, why)) = &low_fuel {
        let ahead = (set_out_for.len()..named.len()).map(|number| name_of(named, number));
        finds.left_out.extend(std::iter::once(what.clone()).chain(ahead).map(|what| format!("{what}: {why}")));
    }
    let mut found = json!(finds);
    found["lookouts"] = json!(named.len());
    found["low_fuel_abort"] = json!(low_fuel.is_some());
    found["returned"] = json!(returned);
    if dropped > 0 {
        found["dropped"] = json!(dropped);
    }
    if let Some(stacks) = stacks {
        found["stacks"] = json!(stacks);
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::{Change, LeapGame, MERGES_PER_S, SCANNER_ID, SCAN_S, SYS_A, SYS_B};
    use crate::exec::nav::raid_at;
    use crate::exec::wreck_clock::WreckClock;
    use crate::overlay::AvoidZone;
    use crate::runner::run_mission;
    use crate::step::parse_mission_str;
    use ghost_world::atlas::WreckField;
    use std::sync::Arc;

    async fn round(game: &mut LeapGame, lookouts: &[Vec3], home: Vec3) -> Value {
        round_with(game, lookouts, home, RunOptions::default()).await
    }

    #[tokio::test(start_paused = true)]
    async fn a_raider_near_a_wreck_counts_when_the_game_no_longer_tells_what_it_is() {
        let here = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        for (kind, npc) in [("Frail Mycena", true), ("", false)] {
            let ship = json!({"ball_id": "1", "type_name": kind, "npc": npc, "pilot_id": null, "distance": 3_000.0});
            game.mock.set_default("list_ships", json!({"ships": [ship]}));
            let options = RunOptions::default();
            let mut ctx = ExecContext::new(0.0, &options);
            let snap = ctx.look(&mut game, "looking").await.unwrap();
            assert_eq!(raid_at(&mut game, &snap, here, here, &mut ctx).await.raiders.len(), 1, "{kind:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_without_clear_skips_stops_with_listed_ferals_and_loots_free_ones() {
        let beside = |km: f64| add(HERE, [0.0, 1_000.0 * km, 0.0]);
        const ALL: [&str; 3] = ["guarded", "beside it", "free"];
        // Without a clearing drill, any armed non-peaceful feral pack guarding a wreck skips both "guarded" (0 km)
        // and "beside it" (3 km), while "free" (61 km away on the other side) is still looted.
        for (shamblers, hit) in [(3, 0.0), (5, 0.0), (2, 1_000.0), (2, 1_200.0)] {
            let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
            let places = ALL.into_iter().zip([30.0, 33.0, -31.0]);
            game.wrecks = places.map(|(id, km)| (id, "Spawn Container", beside(km))).collect();
            game.raiders = vec![("Shambler", beside(30.0), [0.0; 3]); shamblers];
            game.hits = vec![(0.0, hit)];
            game.pass(1.0).await;
            let out = round(&mut game, &[], HERE).await;
            assert_eq!((&game.looted[..], &out["raider_skipped"]), (&ALL[2..], &json!(2)), "{shamblers}, {hit}: {out}");
            assert_eq!((&out["visited"], &out["new_wrecks"]), (&json!(["free"]), &json!(1)), "{out}");
            let left_out = out["left_out"].as_array().unwrap();
            assert_eq!(left_out.len(), 2, "{out}");
            let was_there = game.flown_from.iter().any(|(_, at)| norm(sub(*at, beside(30.0))) < 5_000.0);
            assert!(!was_there, "must not fly into un-cleared ferals: {shamblers}, {hit}");
        }
    }

    /// Flies a round past two wrecks: one 30 km from the ship, beside which raiders are or come to, and one 100 km away
    /// on the other side. When the ship is hit, the round is interrupted, and then goes on.
    async fn round_past_raiders(
        raiders: &[(&'static str, Vec3, Vec3)],
        later: &[(f64, Change)],
        lookouts: &[Vec3],
        hit_s: Option<f64>,
    ) -> Value {
        let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
        game.wrecks = [("guarded", 30.0), ("free", -100.0)]
            .map(|(id, km)| (id, "Spawn Container", add(HERE, [0.0, 1_000.0 * km, 0.0])))
            .into();
        (game.raiders, game.later) = (raiders.into(), later.into());
        game.hits = hit_s.map(|at_s| (at_s, 26.0)).into_iter().collect();
        let options = RunOptions::default();
        let mut out = try_round(&mut game, lookouts, HERE, &options).await;
        assert_eq!(out.is_err(), hit_s.is_some(), "{out:?}");
        if out.is_err() {
            out = try_round(&mut game, lookouts, HERE, &options).await;
        }
        let out = out.unwrap();
        assert_eq!(out["visited"].as_array().unwrap().len(), out["new_wrecks"], "{out}");
        json!([game.looted, out["visited"], out["raider_skipped"]])
    }

    const HERE: Vec3 = [500_000.0, 0.0, 0.0];
    const PACK: [(&str, Vec3, Vec3); 5] = [("Shambler", [500_000.0, 30_000.0, 0.0], [0.0; 3]); 5];

    #[tokio::test(start_paused = true)]
    async fn a_wreck_left_to_raiders_is_looted_once_they_have_moved_on() {
        // While the ship is on its way to the free one.
        let gone: (f64, Change) = (20.0, |game| game.raiders.clear());
        let both = json!([["free", "guarded"], ["free", "guarded"], 0]);
        assert_eq!(round_past_raiders(&PACK, &[gone], &[], None).await, both);
        // While it is on its way to the guarded one, which it turns away from early on approach, then loots once clear.
        let come: (f64, Change) = (4.0, |game| game.raiders = PACK.into());
        assert_eq!(round_past_raiders(&[], &[come, (45.0, gone.1)], &[], None).await, both);
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_skips_45_cairds_without_clear_and_with_clear_when_unsurvivable() {
        let field = add(HERE, [0.0, 288_000.0, 0.0]);
        let safe_wreck = add(HERE, [0.0, -40_000.0, 0.0]);
        for with_clear in [false, true] {
            let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
            if with_clear {
                game.gun = Some(crate::exec::gun_game::Gun {
                    online_s: 0.0,
                    ..crate::exec::gun_game::Gun::default()
                });
            }
            game.wrecks = vec![
                ("caird-wreck", "Spawn Container", field),
                ("safe-wreck", "Spawn Container", safe_wreck),
            ];
            game.raiders = vec![("Caird", field, [0.0; 3]); 45];
            let opts = RunOptions::default();
            let mut ctx = ExecContext::new(0.0, &opts);
            let clear = with_clear.then(ClearFerals::default);
            let params = WreckRoundParams {
                lookouts: Some(&[]),
                return_to: Some(HERE),
                room: None,
                standoff_m: None,
                refuel: Some(false),
                fuel_floor_kg: None,
                min_fd_per_min: None,
                cast_over_m: None,
                nearby_m: Some(300_000.0),
                scanner_id: None,
                clear: clear.as_ref(),
            };
            let out = execute_wreck_round(&mut game, &params, &mut ctx).await.unwrap();
            assert_eq!(game.looted, vec!["safe-wreck"], "with_clear={with_clear}: {out}");
            assert_eq!(out["raider_skipped"], json!(1), "with_clear={with_clear}: {out}");
            let approached_field = game.flown_from.iter().any(|(_, at)| norm(sub(*at, field)) < 100_000.0);
            assert!(!approached_field, "must never fly into 45 Cairds (with_clear={with_clear})");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_turns_away_mid_approach_when_feral_pack_appears_without_clear() {
        let pack_wreck = add(HERE, [0.0, 120_000.0, 0.0]);
        let safe_wreck = add(HERE, [0.0, -150_000.0, 0.0]);
        let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
        game.wrecks = vec![
            ("guarded", "Spawn Container", pack_wreck),
            ("safe", "Spawn Container", safe_wreck),
        ];
        // Pack is not listed at t=0; it appears mid-approach at t=3 s while the ship is still > 70 km out.
        game.later = vec![(3.0, |game| {
            let at = add(HERE, [0.0, 120_000.0, 0.0]);
            game.raiders = vec![("Caird", at, [0.0; 3]); 10];
        })];
        let out = round(&mut game, &[], HERE).await;
        assert_eq!(game.looted, vec!["safe"], "{out}");
        assert_eq!(out["raider_skipped"], json!(1), "{out}");
        // Ship must have turned away well before entering the 50 km guard radius of pack_wreck.
        let closest_m = game
            .flown_from
            .iter()
            .map(|(_, at)| norm(sub(*at, pack_wreck)))
            .fold(f64::INFINITY, f64::min);
        assert!(closest_m > 50_000.0, "ship approached to {closest_m:.0} m instead of turning away early");
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_with_clear_clears_survivable_feral_pack_then_loots() {
        let wreck_at = add(HERE, [0.0, 30_000.0, 0.0]);
        let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
        game.gun = Some(crate::exec::gun_game::Gun {
            online_s: 0.0,
            damage: 1_500.0,
            ..crate::exec::gun_game::Gun::default()
        });
        game.wrecks = vec![("guarded", "Spawn Container", wreck_at)];
        let mut n1 = crate::exec::gun_game::Npc::new("caird-1", "Caird", add(wreck_at, [-1_000.0, 0.0, 0.0]));
        let mut n2 = crate::exec::gun_game::Npc::new("caird-2", "Caird", add(wreck_at, [1_000.0, 0.0, 0.0]));
        n1.seen_s = Some(0.0);
        n2.seen_s = Some(0.0);
        game.npcs = vec![n1, n2];
        game.pass(5.0).await;

        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("clear.ndjson");
        let opts = RunOptions {
            log: Some(crate::telemetry::LogSink::spawn(&log_path, "test").unwrap()),
            ..RunOptions::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);
        let clear = ClearFerals::default();
        let params = WreckRoundParams {
            lookouts: Some(&[]),
            return_to: Some(HERE),
            room: None,
            standoff_m: None,
            refuel: Some(false),
            fuel_floor_kg: None,
            min_fd_per_min: None,
            cast_over_m: None,
            nearby_m: Some(160_000.0),
            scanner_id: None,
            clear: Some(&clear),
        };
        let out = execute_wreck_round(&mut game, &params, &mut ctx).await.unwrap();
        let drills_after = ctx.drills;
        drop(ctx);
        drop(opts);
        let log = std::fs::read_to_string(&log_path).unwrap_or_default();
        assert_eq!(out["ferals_cleared"], json!(2), "expected both Cairds cleared: {out}\n{log}");
        assert_eq!(out["raider_skipped"], json!(0), "{out}");
        assert!(game.looted.contains(&"guarded"), "wreck must be looted after clearing: {out}");
        assert!(!drills_after, "ctx.drills must be reset after clearing drill ends");
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_without_clear_auto_clears_frail_mycena_and_skips_when_power_or_slugs_fail() {
        let wreck_at = add(HERE, [0.0, 20_000.0, 0.0]);
        let free_at = add(HERE, [0.0, -35_000.0, 0.0]);

        // 1. Default wreck_round (clear: None) with offline Railgun, adequate power, and enough slugs
        //    auto-clears 3 Frail Mycenas and loots the wreck instead of running away.
        let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
        game.gun = Some(crate::exec::gun_game::Gun {
            online_s: f64::INFINITY,
            damage: 1_500.0,
            loaded: 4,
            spare: 36,
            ..crate::exec::gun_game::Gun::default()
        });
        game.mock.set_default("list_cargo", json!({"items": [{"type_name": "Railgun Slug", "quantity": 36}]}));
        game.wrecks = vec![("guarded", "Spawn Container", wreck_at)];
        let offsets = [[-1_000.0, 0.0, 0.0], [1_000.0, 0.0, 0.0], [0.0, 0.0, 1_000.0]];
        game.npcs = ["fm-1", "fm-2", "fm-3"]
            .into_iter()
            .zip(offsets)
            .map(|(id, off)| {
                let mut npc = crate::exec::gun_game::Npc::new(id, "Frail Mycena", add(wreck_at, off));
                npc.seen_s = Some(0.0);
                npc
            })
            .collect();
        game.pass(5.0).await;
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let params = WreckRoundParams {
            lookouts: Some(&[]),
            return_to: Some(HERE),
            room: None,
            standoff_m: None,
            refuel: Some(false),
            fuel_floor_kg: None,
            min_fd_per_min: None,
            cast_over_m: None,
            nearby_m: Some(160_000.0),
            scanner_id: None,
            clear: None,
        };
        let out = execute_wreck_round(&mut game, &params, &mut ctx).await.unwrap();
        assert_eq!(out["ferals_cleared"], json!(3), "expected all 3 Frail Mycenas cleared: {out}");
        assert_eq!(out["raider_skipped"], json!(0), "{out}");
        assert!(game.looted.contains(&"guarded"), "wreck must be looted after auto-clearing: {out}");

        // 2. Insufficient generator power (< 2.61 MW for offline Railgun) or too few slugs skips guarded
        //    wreck and loots the free wreck (for both clear: None and explicit clear: Some).
        for (case, with_clear, generator_mw, loaded, spare) in [
            ("auto_no_power", false, 1.0, 4, 36),
            ("auto_low_slugs", false, 16.6, 2, 4),
            ("explicit_no_power", true, 1.0, 4, 36),
        ] {
            let mut g = LeapGame::new(HERE, [0.0; 3], 0.0);
            g.generator_mw = generator_mw;
            g.gun = Some(crate::exec::gun_game::Gun {
                online_s: f64::INFINITY,
                damage: 1_500.0,
                loaded,
                spare,
                ..crate::exec::gun_game::Gun::default()
            });
            g.mock.set_default("list_cargo", json!({"items": [{"type_name": "Railgun Slug", "quantity": spare}]}));
            g.wrecks = vec![
                ("guarded", "Spawn Container", wreck_at),
                ("free", "Spawn Container", free_at),
            ];
            g.raiders = vec![("Frail Mycena", wreck_at, [0.0; 3]); 3];
            let opts = RunOptions::default();
            let mut ctx = ExecContext::new(0.0, &opts);
            let clear = with_clear.then(ClearFerals::default);
            let params = WreckRoundParams {
                lookouts: Some(&[]),
                return_to: Some(HERE),
                room: None,
                standoff_m: None,
                refuel: Some(false),
                fuel_floor_kg: None,
                min_fd_per_min: None,
                cast_over_m: None,
                nearby_m: Some(160_000.0),
                scanner_id: None,
                clear: clear.as_ref(),
            };
            let out = execute_wreck_round(&mut g, &params, &mut ctx).await.unwrap();
            assert_eq!(g.looted, vec!["free"], "{case}: {out}");
            assert_eq!(out["raider_skipped"], json!(1), "{case}: {out}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_with_clear_skips_when_unarmed_or_out_of_ammo() {
        let wreck_at = add(HERE, [0.0, 30_000.0, 0.0]);
        let free_at = add(HERE, [0.0, -35_000.0, 0.0]);
        for (case, has_gun, loaded, spare) in [("unarmed", false, 0, 0), ("low_ammo", true, 1, 0)] {
            let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
            if has_gun {
                game.gun = Some(crate::exec::gun_game::Gun {
                    online_s: 0.0,
                    loaded,
                    spare,
                    ..crate::exec::gun_game::Gun::default()
                });
            }
            game.wrecks = vec![
                ("guarded", "Spawn Container", wreck_at),
                ("free", "Spawn Container", free_at),
            ];
            game.raiders = vec![("Caird", wreck_at, [0.0; 3]); 3];
            let opts = RunOptions::default();
            let mut ctx = ExecContext::new(0.0, &opts);
            let clear = ClearFerals::default();
            let params = WreckRoundParams {
                lookouts: Some(&[]),
                return_to: Some(HERE),
                room: None,
                standoff_m: None,
                refuel: Some(false),
                fuel_floor_kg: None,
                min_fd_per_min: None,
                cast_over_m: None,
                nearby_m: Some(160_000.0),
                scanner_id: None,
                clear: Some(&clear),
            };
            let out = execute_wreck_round(&mut game, &params, &mut ctx).await.unwrap();
            assert_eq!(game.looted, vec!["free"], "{case}: {out}");
            assert_eq!(out["raider_skipped"], json!(1), "{case}: {out}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_and_mission_avoid_zones_exclude_self_picked_fields() {
        let bad_field = [128.0e9, 0.0, 0.0];
        let good_field = [40.0e9, 0.0, 0.0];
        let mut atlas = Atlas::default();
        let mut sys = ghost_world::atlas::SystemAtlas::default();
        sys.solar_system_id = SYS_A;
        sys.wreck_fields = vec![
            WreckField {
                name: "Bad Field".into(),
                places: vec![bad_field],
                wrecks: 20.0,
                exchanges: 1.0,
                emptied_ms: 0,
            },
            WreckField {
                name: "Good Field".into(),
                places: vec![good_field],
                wrecks: 5.0,
                exchanges: 1.0,
                emptied_ms: 0,
            },
        ];
        atlas.systems.insert(SYS_A, sys);
        let zone = json!({
            "name": "Bad Field",
            "solar_system_id": SYS_A,
            "position": bad_field,
            "radius_m": 500_000.0
        });
        // Test both step-level avoid_zones and mission-level avoid_zones.
        let step_mission = json!({
            "format": 1,
            "name": "Step Avoid Bad Field",
            "allow": {"scopes": ["observe", "nav", "cargo", "ship"], "actions": ["wreck_round"]},
            "steps": [{"do": "wreck_round", "refuel": false, "return_to": HERE, "avoid_zones": [zone]}]
        })
        .to_string();
        let header_mission = json!({
            "format": 1,
            "name": "Avoid Bad Field",
            "allow": {"scopes": ["observe", "nav", "cargo", "ship"], "actions": ["wreck_round"]},
            "avoid_zones": [zone],
            "steps": [{"do": "wreck_round", "refuel": false, "return_to": HERE}]
        })
        .to_string();

        for (tag, raw) in [("step", step_mission), ("mission", header_mission)] {
            let mut game = LeapGame::new(HERE, good_field, 72.0);
            game.fuel_kg = 5_000.0;
            game.wrecks = vec![
                ("bad-w", "Spawn Container", bad_field),
                ("good-w", "Spawn Container", good_field),
            ];
            let opts = RunOptions { atlas: Some(atlas.clone()), ..RunOptions::default() };
            let m = crate::mission::parse_mission_doc_str(&raw).unwrap();
            let sm = crate::stack::StackedMission { assignment_id: None, id: tag.into(), priority: 1, source: None, mission: m };
            let report = crate::runner::run_missions(&mut game, &[sm], None, &opts).await.unwrap();
            assert!(report.failed.is_empty(), "{tag}: {:?}", report.failed);
            assert_eq!(game.looted, vec!["good-w"], "{tag}: must skip avoided field and loot good field");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_wreck_is_given_up_when_raiders_who_could_kill_the_ship_stay() {
        // From there a scan shows it again. The ship is hit on its way.
        let lookout = add(HERE, [0.0, -220_000.0, 0.0]);
        // The ship would survive an Armilla, but its first hit would end the round there with Corruption. It is not that
        // close to where the round ends.
        let armilla = [("Armilla", add(HERE, [0.0, 36_000.0, 0.0]), [0.0; 3])];
        for (raiders, lookouts, hit_s) in [
            (&PACK[..], &[][..], None),
            (&PACK, &[lookout], None),
            (&PACK, &[lookout], Some(90.0)),
            (&armilla, &[], None),
        ] {
            let out = round_past_raiders(raiders, &[], lookouts, hit_s).await;
            assert_eq!(out, json!([["free"], ["free"], 1]), "{raiders:?}, {lookouts:?}, {hit_s:?}");
        }
    }

    async fn round_with(
        game: &mut LeapGame,
        lookouts: &[Vec3],
        home: Vec3,
        mut opts: RunOptions,
    ) -> Value {
        Arc::make_mut(&mut opts.overlay).fuel.bingo_enforce = Some(true);
        try_round(game, lookouts, home, &opts).await.unwrap()
    }

    async fn try_round(
        game: &mut LeapGame,
        lookouts: &[Vec3],
        home: Vec3,
        opts: &RunOptions,
    ) -> Result<Value> {
        try_round_with(game, lookouts, home, opts, None).await
    }

    async fn try_round_with(
        game: &mut LeapGame,
        lookouts: &[Vec3],
        home: Vec3,
        opts: &RunOptions,
        refuel: Option<bool>,
    ) -> Result<Value> {
        // The last one shares the scan toward the first.
        let beacons = |point| [[0.0, 9e4, 0.0], [0.0, -9e4, 0.0], [2e4, 9e4, 0.0]].map(|to| add(point, to)).to_vec();
        let lookouts: Vec<_> =
            lookouts.iter().map(|&point| WreckLookout { name: None, point, beacons: beacons(point) }).collect();
        fly_round(game, Some(&lookouts), home, opts, refuel).await
    }

    async fn fly_round(
        game: &mut LeapGame,
        lookouts: Option<&[WreckLookout]>,
        home: Vec3,
        opts: &RunOptions,
        refuel: Option<bool>,
    ) -> Result<Value> {
        let hull_damage = game.hits.iter().filter(|(at_s, _)| *at_s < game.time_s).map(|hit| hit.1).sum();
        let mut ctx = ExecContext::new(hull_damage, opts);
        let params = WreckRoundParams {
            lookouts,
            return_to: Some(home),
            room: None,
            standoff_m: None,
            refuel,
            fuel_floor_kg: None,
            min_fd_per_min: None,
            cast_over_m: None,
            nearby_m: None,
            scanner_id: None,
            clear: None,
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
        (game.fuel_kg, game.tank_kg, game.hold_kg) = (900.0, 999.0, 200.0);
        let out = round(&mut game, &[garden, second], home).await;
        assert_eq!((&out["total_looted"], &out["returned"]), (&json!(2), &json!(true)), "{out}");
        assert_eq!(game.casts.len(), 4, "{:?}", game.casts);
        assert_eq!([game.casts[0], game.casts[2], game.casts[3]], [garden, second, home]);
        let beside_m = norm(sub(game.casts[1], game.wrecks[1].2));
        assert!((beside_m - 1_680.0).abs() < 1.0, "cast to {beside_m:.0} m from the wreck");
        assert!(game.longest_flight_m <= DEFAULT_CAST_OVER_M, "{} m flown", game.longest_flight_m);
        assert_eq!(game.calls["refuel"], 2, "once as it sets out and once after the first cast");
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_flies_from_field_to_field_and_names_those_that_the_fuel_does_not_cover() {
        let home = [500_000.0, 0.0, 0.0];
        let fields = [128.0e9, 160.0e9, 200.0e9].map(|x| [x, 0.0, 0.0]);
        let names = ["first", "second", "third"];
        // A cast takes 165 kg.
        for (fuel_kg, hold_kg, refuel, flown, missed_kg) in [
            (900.0, 0.0, None, 3, None),
            (849.0, 0.0, None, 2, Some(519)),
            (600.0, 0.0, None, 1, Some(435)),
            (510.0, 0.0, None, 0, Some(510)),
            // What the hold has counts if the ship refuels before each cast.
            (600.0, 300.0, None, 3, None),
            (600.0, 300.0, Some(false), 1, Some(435)),
        ] {
            let options = RunOptions::default();
            let mut game = LeapGame::new(home, fields[0], 72.0);
            (game.fuel_kg, game.tank_kg, game.hold_kg) = (fuel_kg, fuel_kg, hold_kg);
            game.wrecks = names.into_iter().zip(fields).map(|(id, at)| (id, "Spawn Container", at)).collect();
            let out = try_round_with(&mut game, &fields, home, &options, refuel).await.unwrap();
            assert_eq!(game.looted, names[..flown], "{fuel_kg} kg: {out}");
            let missed = (flown + 1..=3).map(|number| {
                let aboard_kg = missed_kg.unwrap();
                format!("lookout {number}: the fuel does not cover it: {aboard_kg} kg aboard, 520 kg needed")
            });
            assert_eq!(out["left_out"], json!(missed.collect::<Vec<_>>()), "{fuel_kg} kg");
            assert_eq!((&out["low_fuel_abort"], &out["returned"]), (&json!(flown < 3), &json!(true)));
            // Home only after the last field.
            let casts = if flown > 0 { flown + 1 } else { 0 };
            assert_eq!(game.casts.len(), casts, "{fuel_kg} kg: {:?}", game.casts);
        }
    }

    #[test]
    fn beacons_near_each_other_share_a_scan_that_is_aimed_between_them() {
        const HERE: Vec3 = [5.0e11, 0.0, 0.0];
        for (beacons, aims) in [
            (vec![], vec![]),
            (vec![10], vec![10.0]),
            (vec![0, 180], vec![0.0, 180.0]),
            (vec![0, 29], vec![14.5]),
            (vec![0, 31], vec![0.0, 31.0]),
            (vec![0, 47, 45, 4, 61], vec![2.0, 51.0]),
        ] {
            let at = |deg: &i32| {
                let (sin, cos) = f64::from(*deg).to_radians().sin_cos();
                add(HERE, scale([cos, sin, 0.0], 2.0e5))
            };
            let aimed = scan_aims(HERE, &beacons.iter().map(at).collect::<Vec<_>>());
            assert!(aimed.iter().all(|aim| (norm(*aim) - 1.0).abs() < 1e-9), "{aimed:?}");
            let aimed: Vec<f64> = aimed.iter().map(|aim| aim[1].atan2(aim[0]).to_degrees()).collect();
            let is_right = aimed.len() == aims.len() && aimed.iter().zip(&aims).all(|(a, b)| (a - b).abs() < 0.2);
            assert!(is_right, "toward {beacons:?}: {aimed:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_lookout_that_the_leap_reaches_needs_no_fuel_for_a_cast() {
        let (home, first) = ([500_000.0, 0.0, 0.0], [128.0e9, 0.0, 0.0]);
        let mut game = LeapGame::new(home, first, 72.0);
        game.fuel_kg = 600.0;
        let out = try_round(&mut game, &[first, add(first, [0.0, 0.0, 300_000.0])], home, &RunOptions::default()).await;
        let out = out.unwrap();
        assert_eq!((&out["left_out"], game.scans.len(), game.casts.len()), (&json!([]), 4, 2), "{out}");
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_leap_to_a_lookout_ends_there_and_one_to_a_wreck_brakes_beside_it() {
        let (home, first) = ([500_000.0, 0.0, 0.0], [128.0e9, 0.0, 0.0]);
        let clear = r#"echo {"kind":"clear"}"#;
        let detour_hook = Some(crate::exec::nav::WaypointDetourHook::parse_spec(clear).unwrap());
        let mut game = LeapGame::new(home, first, 72.0);
        let options = RunOptions { detour_hook, ..RunOptions::default() };
        let out = round_with(&mut game, &[first, add(first, [0.0, 0.0, 300_000.0])], home, options.clone()).await;
        let (scans, flights, leaps) = (game.scans.len(), game.flown_from.len(), game.engaged.len());
        assert_eq!((scans, flights, leaps), (4, 1, 1), "flew the rest at sublight speed: {out}");
        let mut game = LeapGame::new(home, [0.0; 3], 0.0);
        game.wrecks = vec![("far", "Spawn Container", add(home, [0.0, 150_000.0, 0.0]))];
        let out = round_with(&mut game, &[], home, options).await;
        assert_eq!((&game.looted[..], game.engaged.len()), (&["far"][..], 3), "one there, one back and one home: {out}");
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_round_loots_while_the_ship_coasts_in_and_tries_again_when_the_game_refuses() {
        let home = [500_000.0, 0.0, 0.0];
        let wreck = |id, km: f64| (id, "Spawn Container", add(home, [0.0, 1_000.0 * km, 0.0]));
        // The game takes loots at any speed, or only slow ones. Or it takes 0.9 s for an order, and the ship runs past both
        // wrecks so fast that it would be out of reach again before the game had emptied them.
        let any = f64::INFINITY;
        for (loot_mps, order_s, first_km, orders, is_fast) in
            [(any, 0.11, 50.0, 2, true), (200.0, 0.11, 50.0, 4, false), (any, 0.9, 4.1, 2, false)]
        {
            let clear = r#"echo {"kind":"clear"}"#;
            let detour_hook = Some(crate::exec::nav::WaypointDetourHook::parse_spec(clear).unwrap());
            let mut game = LeapGame::new(home, [0.0; 3], 0.0);
            game.wrecks = vec![wreck("first", first_km), wreck("second", 60.0)];
            (game.loot_mps, game.order_s) = (loot_mps, order_s);
            let options = RunOptions { detour_hook, ..RunOptions::default() };
            let out = round_with(&mut game, &[], home, options).await;
            let case = format!("up to {loot_mps} m/s, {order_s} s: looted at {:?} m/s", game.looted_mps);
            assert_eq!((&game.looted[..], game.calls["loot"]), (&["first", "second"][..], orders), "{case}: {out}");
            assert!(game.looted_mps.iter().all(|mps| (*mps > 300.0) == is_fast), "{case}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_leaves_a_wreck_only_when_the_game_has_emptied_it() {
        let home = [500_000.0, 0.0, 0.0];
        let wreck = |id, km: f64| (id, "Spawn Container", add(home, [0.0, 1_000.0 * km, 0.0]));
        let mut whole_s = Vec::new();
        // The game takes this long, or forever. Something in two of the wrecks may not fit into the hold.
        let bulky = vec!["in reach too", "far"];
        for (emptied_s, bulky) in [(0.0, vec![]), (3.0, vec![]), (3.0, bulky), (7.0, vec![]), (f64::INFINITY, vec![])] {
            let mut game = LeapGame::new(home, [0.0; 3], 0.0);
            game.wrecks = vec![wreck("beside", 1.0), wreck("in reach too", 2.0), wreck("far", 60.0)];
            (game.emptied_s, game.bulky) = (emptied_s, bulky);
            let out = round_with(&mut game, &[], home, RunOptions::default()).await;
            let looted = if emptied_s.is_infinite() { &[][..] } else { &["beside", "in reach too", "far"] };
            assert_eq!((&game.looted[..], &out["total_looted"]), (looted, &json!(3)), "{emptied_s} s: {out}");
            whole_s.push(game.time_s);
        }
        let longer_s: Vec<f64> = whole_s.iter().map(|s| s - whole_s[0]).collect();
        // It leaves the reach of one twice, and each time it takes 3 s to turn. It gives up after 30 s or when it is out
        // of reach.
        let most_s = [0.1, 0.1, 8.0, 8.0, 40.0];
        assert!(longer_s.iter().zip(most_s).all(|(longer_s, most_s)| *longer_s < most_s), "{longer_s:?} s longer");
    }

    #[tokio::test(start_paused = true)]
    async fn the_ship_is_ready_to_leap_when_the_goods_are_aboard() {
        let home = [500_000.0, 0.0, 0.0];
        let wreck = |id, km: f64| (id, "Spawn Container", add(home, [0.0, 1_000.0 * km, 0.0]));
        // The game answers the loot after 3.8 s, or 5 s when it takes longer for each look. The turn takes 3 s.
        for (emptied_s, gap_s, most_s) in [(3.0, 0.0, 7.2), (3.0, 0.1, 8.2), (7.0, 0.0, 11.0)] {
            let mut game = LeapGame::new(home, [0.0; 3], 0.0);
            // The first one does not stand in the way to the second.
            let beside = ("beside", "Spawn Container", add(home, [0.0, 0.0, 1_000.0]));
            game.wrecks = vec![beside, wreck("far", 60.0)];
            (game.emptied_s, game.reply_gap_s) = (emptied_s, gap_s);
            let out = round_with(&mut game, &[], home, RunOptions::default()).await;
            assert_eq!(game.looted, ["beside", "far"], "{emptied_s} s: {out}");
            let leaped_s = game.engaged[0].0;
            assert!(leaped_s < most_s, "goods after {emptied_s} s, answers {gap_s} s apart: on after {leaped_s:.2} s");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_ship_has_turned_for_a_cast_when_the_goods_are_aboard() {
        let (here, field) = ([500_000.0, 0.0, 0.0], [128.0e9, 0.0, 0.0]);
        let home = add(field, [0.0, 0.0, 100_000.0]);
        let mut game = LeapGame::new(here, field, 72.0);
        game.wrecks = vec![("beside", "Spawn Container", add(here, [0.0, 1_000.0, 0.0]))];
        let out = round_with(&mut game, &[field], home, RunOptions::default()).await;
        assert_eq!((&game.looted[..], &game.casts[..]), (&["beside"][..], &[field][..]), "{out}");
        // The game answers the loot after 3.8 s and empties the wreck 3 s later. The turn takes 3 s.
        assert!(game.set_out_s < 8.0, "set out after {:.2} s", game.set_out_s);
        let (_, landed) = game.flown_from.iter().find(|(at_s, _)| *at_s > game.landed_s).unwrap();
        let off_m = norm(sub(*landed, field));
        assert!(off_m < 100.0, "landed {off_m:.0} m off");
        let far_m = game.longest_flight_m;
        assert!(far_m < 200_000.0, "a flight to a point {far_m:.0} m away, which the game may not take");
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_goes_home_when_a_cast_would_leave_too_little_fuel_for_the_way_home() {
        let home = [500_000.0, 0.0, 0.0];
        let fields = [128.0e9, 160.0e9].map(|x| [x, 0.0, 0.0]);
        // The policy keeps 530 kg after each cast, and the round only 350 kg.
        for (fields, missed) in [(&fields[..], "lookout 2"), (&fields[..1], "Miner Wreck")] {
            let mut game = LeapGame::new(home, fields[0], 72.0);
            game.fuel_kg = 850.0;
            let far = add(fields[0], [0.0, 900_000.0, 0.0]);
            game.wrecks = vec![("first", "Spawn Container", fields[0]), ("far", "Miner Wreck", far)];
            game.hidden = vec!["far"];
            let out = round(&mut game, fields, home).await;
            assert_eq!((&game.looted[..], &out["returned"]), (&["first"][..], &json!(true)), "{missed}: {out}");
            let left_out = out["left_out"].as_array().unwrap();
            let is_told = left_out.len() == 1 && left_out[0].as_str().unwrap().starts_with(&format!("{missed}: {BINGO_FUEL}"));
            assert!(is_told && out["low_fuel_abort"] == true, "{missed}: {out}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_interrupted_way_home_does_not_forget_the_lookout_that_the_fuel_did_not_cover() {
        let home = [500_000.0, 0.0, 0.0];
        let fields = [128.0e9, 160.0e9].map(|x| [x, 0.0, 0.0]);
        // The round's own floor refuses the second lookout, or the fuel policy.
        for (fuel_kg, bingo_enforce, why) in [(650.0, None, "the fuel does not"), (850.0, Some(true), BINGO_FUEL)] {
            let mut landed_s = None;
            for tries in [1, 2] {
                let mut game = LeapGame::new(home, fields[0], 72.0);
                game.fuel_kg = fuel_kg;
                game.hits = landed_s.map(|at_s| (at_s - 1.0, 26.0)).into_iter().collect();
                let mut options = RunOptions::default();
                Arc::make_mut(&mut options.overlay).fuel.bingo_enforce = bingo_enforce;
                let mut outs = Vec::new();
                while outs.last().is_none_or(Result::is_err) {
                    outs.push(try_round(&mut game, &fields, home, &options).await);
                }
                landed_s = Some(game.time_s);
                let out = outs.last().unwrap().as_ref().unwrap();
                let left_out = out["left_out"].as_array().unwrap();
                let is_named = left_out[0].as_str().unwrap().starts_with(&format!("lookout 2: {why}"));
                assert_eq!((outs.len(), left_out.len(), is_named), (tries, 1, true), "{out}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_far_wreck_goes_before_the_next_field_only_if_the_fuel_covers_both() {
        let home = [500_000.0, 0.0, 0.0];
        let fields = [128.0e9, 160.0e9].map(|x| [x, 0.0, 0.0]);
        let missed = "Miner Wreck: the fuel does not cover it: 470 kg aboard, 520 kg needed";
        for (fuel_kg, looted, left_out) in [
            (900.0, &["near", "far", "next"][..], &[][..]),
            (850.0, &["near", "next", "far"], &[]),
            (800.0, &["near", "next"], &[missed]),
        ] {
            let mut game = LeapGame::new(home, fields[0], 72.0);
            game.fuel_kg = fuel_kg;
            game.wrecks = vec![
                ("near", "Spawn Container", fields[0]),
                ("far", "Spawn Container", add(fields[0], [0.0, 900_000.0, 0.0])),
                ("next", "Spawn Container", fields[1]),
            ];
            game.hidden = vec!["far"];
            let out = try_round(&mut game, &fields, home, &RunOptions::default()).await.unwrap();
            assert_eq!((&game.looted[..], &out["left_out"]), (looted, &json!(left_out)), "{fuel_kg} kg: {out}");
            assert_eq!(out["low_fuel_abort"], !left_out.is_empty(), "{fuel_kg} kg: {out}");
            assert_eq!(game.casts.len(), looted.len() + 1, "{:?}", game.casts);
        }
    }

    fn new_wreck(kind: &str, position: Vec3) -> Wreck {
        Wreck { kind: kind.into(), position, dead_raider: false, spawned: true, put_off: false, shut: None }
    }

    #[test]
    fn a_round_that_leaves_a_lookout_gives_up_the_wrecks_nearest_to_it() {
        let place = |km: f64| [1_000.0 * km, 0.0, 0.0];
        let lookout = |name: Option<&str>, km| {
            WreckLookout { name: name.map(str::to_owned), point: place(km), beacons: Vec::new() }
        };
        let lookouts = [lookout(Some("North"), 0.0), lookout(None, 800.0), lookout(Some("South"), 9e6)];
        let set_out_for = vec![lookouts[0].clone()];
        let mut so_far = SoFar { set_out_for, stage: Stage::Scanned(7), ..SoFar::default() };
        so_far.seen = vec![place(300.0), place(500.0), place(20.0)];
        so_far.finds.visited = vec!["first".into()];
        for (id, km) in [("west", -900.0), ("between", 300.0), ("east", 500.0)] {
            so_far.to_visit.insert(id.into(), new_wreck("Miner Wreck", place(km)));
        }
        let (mut progress, mut chosen) = (json!(so_far), json!(so_far));
        assert_eq!(leave_lookout(&mut progress, Some(&lookouts), "attacked").as_deref(), Some("North"));
        let after: SoFar = serde_json::from_value(progress.clone()).unwrap();
        assert_eq!((&after.set_out_for[..], after.stage), (&lookouts[..2], Stage::SetOut));
        assert_eq!(after.finds.visited, ["first"]);
        assert_eq!(json!([after.given_up, after.to_visit.keys().collect::<Vec<_>>()]), json!([["between", "west"], ["east"]]));
        assert_eq!(leave_lookout(&mut progress, Some(&lookouts), "no way").as_deref(), Some("lookout 2"));
        // There is nothing after the last one, and nothing to leave before the first.
        let last = progress.clone();
        assert_eq!(leave_lookout(&mut progress, Some(&lookouts), "attacked"), None);
        assert_eq!(progress, last);
        assert_eq!(found_by_then(progress.clone())["left_out"], json!(["North: attacked", "lookout 2: no way"]));
        assert_eq!(leave_lookout(&mut Value::Null, Some(&lookouts), "attacked"), None);
        // The atlas learns where the wrecks stood at the first but for those given up, and has nothing from the second,
        // where the ship has not looked.
        let visits = visits_by_then(&progress);
        assert_eq!(visits[0], WreckVisit { at: place(0.0), at_ms: 7, wrecks: Some(vec![place(500.0), place(20.0)]) });
        assert_eq!((visits.len(), visits[1].at, &visits[1].wrecks), (2, place(800.0), &None));
        assert!(visits[1].at_ms > 1_700_000_000_000 && visits_by_then(&Value::Null).is_empty());

        // A round that chooses its lookouts leaves each once, and looks for the next when it goes on.
        assert_eq!(leave_lookout(&mut chosen, None, "attacked").as_deref(), Some("North"));
        let after: SoFar = serde_json::from_value(chosen.clone()).unwrap();
        assert_eq!((after.set_out_for.len(), after.stage, after.to_visit.len()), (1, Stage::Left, 0));
        assert_eq!(leave_lookout(&mut chosen, None, "attacked"), None);
        assert_eq!(leave_lookout(&mut Value::Null, None, "attacked"), None);
    }

    /// A field that is `x_gm` from the star, with places 20 km from each other and a wreck at each of them. The names of
    /// the wrecks begin with the letter of their field.
    fn field(x_gm: f64, names: &[&'static str]) -> (WreckField, Vec<(&'static str, &'static str, Vec3)>) {
        let place = |n: usize| [x_gm * 1e9, 0.0, 20_000.0 * n as f64];
        let wrecks: Vec<_> = names.iter().enumerate().map(|(n, &name)| (name, "Spawn Container", place(n))).collect();
        let places = wrecks.iter().map(|wreck| wreck.2).collect();
        (WreckField { places, wrecks: names.len() as f64, exchanges: 1.0, ..WreckField::default() }, wrecks)
    }

    /// Lets a round choose from these fields of the atlas, and tells which wrecks of which field it has looted in turn,
    /// and how often it has cast.
    async fn round_through(
        game: &mut LeapGame,
        fields: &[WreckField],
        mut options: RunOptions,
    ) -> (String, usize, Value) {
        let mut atlas = Atlas::default();
        atlas.system_mut(SYS_A).wreck_fields = fields.to_vec();
        options.atlas = Some(atlas);
        (game.fuel_kg, game.sunny_k) = (9_000.0, 200.0);
        let out = fly_round(game, None, HERE, &options, Some(false)).await.unwrap();
        (game.looted.iter().map(|name| &name[..1]).collect(), game.casts.len(), out)
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_without_lookouts_goes_through_the_known_fields_the_best_first() {
        let (few, some) = field(128.0, &["f1", "f2"]);
        let (many, others) = field(40.0, &["m1", "m2", "m3", "m4"]);
        let begin = || {
            let mut game = LeapGame::new(HERE, [128e9, 0.0, 0.0], 72.0);
            game.wrecks = [&some[..], &others].concat();
            game
        };
        let mut game = begin();
        let (looted, casts, out) = round_through(&mut game, &[few.clone(), many.clone()], RunOptions::default()).await;
        assert_eq!((&looted[..], casts, &out["returned"], &out["lookouts"]), ("mmmmff", 3, &json!(true), &json!(2)));
        let landed_m = many.places.iter().map(|&place| norm(sub(game.casts[0], place))).fold(f64::MAX, f64::min);
        assert!((landed_m - 1_680.0).abs() < 1.0, "{landed_m} m from the nearest wreck");

        // One that a ship has emptied waits for new wrecks, which come within 73 minutes, or when the clock tells.
        let ago = |min: u64| now_ms() - min * 60_000;
        for (what, emptied_min, clock, expected) in [
            ("the wrecks are probably the same", 25, None, "ff"),
            ("half of them have others", 36, None, "ffmmmm"),
            ("others have probably come", 60, None, "mmmmff"),
            ("others have just come", 25, Some((SYS_A, 24, None)), "mmmmff"),
            ("others came before", 25, Some((SYS_A, 26, None)), "ff"),
            ("others must have come", 25, Some((SYS_A, 90, Some(66))), "mmmmff"),
            ("others have come in another system", 25, Some((SYS_B, 24, None)), "ff"),
        ] {
            let emptied = WreckField { emptied_ms: ago(emptied_min), ..many.clone() };
            let wreck_clock = clock.map(|(solar_system_id, last_min, every_min): (_, _, Option<u64>)| {
                let every_ms = every_min.map(|min| min * 60_000);
                WreckClock { solar_system_id, server_run: 5, last_ms: ago(last_min), every_ms }
            });
            let options = RunOptions { wreck_clock, ..RunOptions::default() };
            let (looted, ..) = round_through(&mut begin(), &[few.clone(), emptied], options).await;
            assert_eq!(looted, expected, "{what}");
        }

        // The events may tell of an exchange that the loop has not looked at yet.
        let mut game = begin();
        let mut number = 5_000_000_010_u64;
        for (event, ids, then_s) in [
            ("object_added", ["x1", "x2"], 1.0),
            ("object_removed", ["x1", "x2"], 5.0),
            ("object_added", ["y1", "y2"], 30.0),
        ] {
            for id in ids {
                number += 1;
                let what = json!({"ball_id": id, "item_id": number, "group_name": "Spawn Container"});
                game.signals.ingest(&json!({"event": event, "payload": what}), None);
            }
            game.pass(then_s).await;
        }
        let emptied = WreckField { emptied_ms: ago(25), ..many };
        let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        assert_eq!(round_through(&mut game, &[few, emptied], options).await.0, "mmmmff");
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_without_lookouts_chooses_no_field_twice_and_ends_in_time() {
        let (near, some) = field(40.0, &["n1", "n2"]);
        let (far, others) = field(128.0, &["far"]);
        let begin = || {
            let mut game = LeapGame::new(HERE, [128e9, 0.0, 0.0], 72.0);
            game.wrecks = [&some[..], &others].concat();
            game
        };
        let fields = [near.clone(), far.clone()];
        let after_min = |min: u64| {
            let options = RunOptions::default();
            options.progress.set(&SoFar { began_ms: now_ms() - min * 60_000, ..SoFar::default() });
            options
        };
        // It sets out for the last one shortly before the hour is over.
        for (min, expected) in [(0, "nnf"), (62, "nn"), (64, "")] {
            let (looted, _, out) = round_through(&mut begin(), &fields, after_min(min)).await;
            assert_eq!((&looted[..], &out["returned"]), (expected, &json!(true)), "after {min} minutes");
        }
        // Fields that nobody has seen a wreck at, that are to be avoided, or that bring too little.
        let nothing = field(40.0, &[]).0;
        assert_eq!(round_through(&mut begin(), &[nothing, far.clone()], RunOptions::default()).await.0, "f");
        let mut options = RunOptions::default();
        let (position, radius_m) = (near.places[0], 5e6);
        let zone = AvoidZone { name: "camp".into(), solar_system_id: Some(SYS_A), position, radius_m };
        Arc::make_mut(&mut options.overlay).avoid_zones.push(zone);
        assert_eq!(round_through(&mut begin(), &fields, options).await.0, "f");

        // When there is no way to a field, the round goes on to the next.
        let mut game = begin();
        game.reach_m = 100e9;
        game.cover = Some(([90e9, 0.0, 0.0], 20e9));
        let (looted, _, out) = round_through(&mut game, &fields, RunOptions::default()).await;
        assert_eq!((&looted[..], out["left_out"].as_array().unwrap().len()), ("nn", 1), "{out}");
    }

    #[tokio::test(start_paused = true)]
    async fn the_fields_ahead_are_those_worth_it_that_the_round_gets_to_in_time() {
        let field = |name: &str, x_gm: f64, wrecks| {
            let places = vec![add(HERE, [x_gm * 1e9, 0.0, 0.0])];
            WreckField { name: name.into(), places, wrecks, exchanges: 1.0, emptied_ms: 0 }
        };
        let mut atlas = Atlas::default();
        // Each takes a cast and six scans, 106 s in all, and 6 s for each wreck.
        atlas.system_mut(SYS_A).wreck_fields =
            vec![field("one", 1.0, 1.0), field("two", 2.0, 2.0), field("ten", 3.0, 10.0), field("camp", 4.0, 30.0)];
        let mut options = RunOptions { atlas: Some(atlas), ..RunOptions::default() };
        let (position, radius_m) = ([4e9, 0.0, 0.0], 5e6);
        let camp = AvoidZone { name: "camp".into(), solar_system_id: Some(SYS_A), position, radius_m };
        Arc::make_mut(&mut options.overlay).avoid_zones.push(camp);
        let names = |ahead: &[Ahead]| {
            let names: Vec<_> = ahead.iter().map(|ahead| ahead.lookout.name.as_deref().unwrap()).collect();
            names.join(" ")
        };
        // Where the ship is, how long the round has been under way, the least Feral Data a minute, and the fields.
        let far = [9e9, 0.0, 0.0];
        for (place, stage, after_min, min_fd_per_min, expected) in [
            (far, Stage::Left, 0.0, 0.0, "ten two one"),
            // A minute brings 1.4 times 0.54, 1.02 and 3.6 wrecks.
            (far, Stage::Left, 0.0, 1.2, "ten two"),
            (far, Stage::Left, 0.0, 2.0, "ten"),
            // The best takes 2.8 minutes, and the next 2.0.
            (far, Stage::Left, 58.0, 0.0, "ten two one"),
            (far, Stage::Left, 59.0, 0.0, "ten two"),
            (far, Stage::Left, 62.0, 0.0, "ten"),
            (far, Stage::Left, 63.0, 0.0, ""),
            // The one that the round is at is not ahead of it, whether it has scanned there or not.
            ([2e9, 0.0, 0.0], Stage::Left, 0.0, 0.0, "ten two one"),
            ([2e9, 0.0, 0.0], Stage::SetOut, 0.0, 0.0, "ten one"),
            ([2e9, 0.0, 0.0], Stage::Scanned(7), 0.0, 0.0, "ten one"),
        ] {
            let place = add(HERE, place);
            let mut game = LeapGame::new(place, HERE, 72.0);
            let set_out_for = vec![WreckLookout { name: None, point: place, beacons: Vec::new() }];
            let began_ms = now_ms() - (after_min * 60e3) as u64;
            let mut round = begun(SoFar { began_ms, set_out_for, stage, ..SoFar::default() });
            round.min_fd_per_min = min_fd_per_min;
            let mut ctx = ExecContext::new(0.0, &options);
            let ahead = round.ahead(&mut game, None, &mut ctx).await.unwrap();
            let what = format!("{stage:?} at {place:?} after {after_min} min, {min_fd_per_min} a minute");
            assert_eq!(names(&ahead), expected, "{what}");
        }

        // What the round has emptied itself, 45 minutes ago, waits until others have come for sure.
        let ago = |min: u64| now_ms() - min * 60_000;
        for (exchange_min, expected) in [(None, "two one"), (Some(46), "two one"), (Some(40), "ten two one")] {
            let mut game = LeapGame::new(HERE, [9e9, 0.0, 0.0], 72.0);
            let visit = WreckVisit { at: add(HERE, [3e9, 0.0, 0.0]), at_ms: ago(45), wrecks: Some(Vec::new()) };
            let round = begun(SoFar { began_ms: ago(50), visits: vec![visit], ..SoFar::default() });
            options.wreck_clock = exchange_min.map(|min| {
                WreckClock { solar_system_id: SYS_A, server_run: 5, last_ms: ago(min), every_ms: None }
            });
            let ahead = round.ahead(&mut game, None, &mut ExecContext::new(0.0, &options)).await.unwrap();
            assert_eq!(names(&ahead), expected, "others came {exchange_min:?} min ago");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_that_knows_no_field_looks_around_where_it_is_and_learns_what_it_finds() {
        let at = |km: f64| add(HERE, [0.0, 0.0, 1_000.0 * km]);
        for (wrecks, looted) in [(vec![("a", 200.0), ("b", 230.0), ("c", 700.0)], "rabc"), (vec![], "r")] {
            let mut game = LeapGame::new(HERE, at(1.0), 72.0);
            game.wrecks = wrecks.iter().map(|&(id, km)| (id, "Spawn Container", at(km))).collect();
            game.wrecks.push(("raider", "Wreck", at(30.0)));
            game.hidden = vec!["a", "b", "c"];
            let (options, start_ms) = (RunOptions::default(), now_ms());
            let found = round_through(&mut game, &[], options.clone()).await;
            let first_scan_ms = start_ms + (1_000.0 * game.scans[0].0) as u64;
            let (told, scans) = (&found.2["lookouts"], game.scans.len().min(6));
            assert_eq!((&found.0[..], scans, told), (looted, 6, &json!(1)), "{}", found.2);
            let visits = visits_by_then(&options.progress.value());
            // It looks around beside the dead raider. The scans take 44 s, and the wrecks may be exchanged meanwhile.
            assert!(visits.len() == 1 && norm(sub(visits[0].at, at(30.0))) < 2_500.0, "{visits:?}");
            assert!((0..500).contains(&(first_scan_ms - visits[0].at_ms)), "{visits:?}, first scan at {first_scan_ms}");
            assert_eq!(visits[0].wrecks.as_ref().map(Vec::len), Some(wrecks.len()), "the dead raider is none of them");
        }
        // Without a scanner it finds nothing, and says so.
        let mut game = LeapGame::new(HERE, at(1.0), 72.0);
        game.strip();
        let refused = fly_round(&mut game, None, HERE, &RunOptions::default(), None).await.unwrap_err();
        assert!(refused.to_string().contains("Directional Scanner"), "{refused}");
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
        assert_eq!(out["feral_data"], 4, "one in each");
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
            ("far from both", "Spawn Container", add(first, [0.0, -900_000.0, 0.0])),
            ("near the second", "Spawn Container", add(second, [339_000.0, 0.0, 0.0])),
        ];
        game.hidden = game.wrecks.iter().map(|wreck| wreck.0).collect();
        game.fleeting = game.hidden.clone();
        let out = round(&mut game, &[first, second], home).await;
        assert_eq!(game.looted, game.hidden, "{out}");
        // Both lookouts, the wreck far from both, and home.
        assert_eq!(game.casts.len(), 4, "{:?}", game.casts);
        assert_eq!((game.casts[0], game.casts[2], game.casts[3]), (first, second, home));
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_goes_on_from_where_a_cast_broke_near_its_goal() {
        let garden = [128.0e9, 0.0, 0.0];
        // How far short of the lookout and of home the casts break, and how often the ship Leaps before its first scan.
        for (breaks_short_m, leaps) in [([282_000.0, 0.0], 1), ([40_000.0, 0.0], 0), ([0.0, 282_000.0], 0)] {
            let mut game = LeapGame::new(HERE, garden, 72.0);
            (game.fuel_kg, game.breaks_short_m) = (5_000.0, breaks_short_m.into());
            game.wrecks = vec![("only", "Spawn Container", add(garden, [0.0, 30_000.0, 0.0]))];
            let out = round(&mut game, &[garden], HERE).await;
            assert_eq!((&game.looted[..], &out["returned"]), (&["only"][..], &json!(true)), "{breaks_short_m:?}: {out}");
            let (first_scan_s, _) = game.scans[0];
            let before = game.engaged.iter().filter(|(at_s, _)| *at_s < first_scan_s).count();
            assert_eq!((before, game.casts.len()), (leaps, 2), "{breaks_short_m:?}");
            let home_m = norm(sub(game.position, HERE));
            assert!(home_m < 700.0, "{breaks_short_m:?}: {home_m:.0} m from home");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_whose_ship_cannot_scan_says_why() {
        const SHIELD: &str = "Not possible while the Mass Displacement Shield is active.";
        let garden = [128.0e9, 0.0, 0.0];
        for (lacks, refused, casts, why) in [
            ("Directional Scanner", None, 0, "mission requirement not met: missing module \"Directional Scanner\", "),
            ("Gravity Sensor", None, 0, "mission requirement not met: missing module \"Gravity Sensor\", "),
            ("nothing", Some(SHIELD), 1, "the scan failed: REFUSED: Not possible while the Mass Displacement Shield"),
        ] {
            let mut game = LeapGame::new(HERE, garden, 72.0);
            (game.fuel_kg, game.scans_refused) = (5_000.0, refused);
            game.wrecks = vec![("near", "Spawn Container", add(HERE, [0.0, 300.0, 0.0]))];
            let mut modules = game.fitted();
            modules.retain(|module| module["type_name"] != lacks);
            game.mock.set_default("list_modules", json!({"modules": modules}));
            let told = try_round(&mut game, &[garden], HERE, &RunOptions::default()).await.unwrap_err();
            assert!(told.to_string().starts_with(why), "{told:#}");
            assert_eq!((game.casts.len(), game.looted.len()), (casts, casts), "{lacks}");
            // What is in view takes no scan.
            game.looted.clear();
            let _ = round(&mut game, &[], HERE).await;
            assert_eq!(game.looted.len(), 1 - casts, "{lacks}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_scans_with_the_scanner_that_its_mission_names() {
        // Only a scan shows the wreck from the lookout.
        let garden = [128.0e9, 0.0, 0.0];
        let there = add(garden, [0.0, 90_000.0, 0.0]);
        for (named, looted) in [(None, 0), (Some(SCANNER_ID), 1)] {
            let mut game = LeapGame::new(HERE, garden, 72.0);
            (game.fuel_kg, game.hidden) = (5_000.0, vec!["only"]);
            game.wrecks = vec![("only", "Spawn Container", there)];
            // The game refuses the first one.
            let mut modules = game.fitted();
            modules.insert(0, json!({"module_id": 7, "type_name": "Directional Scanner"}));
            game.mock.set_default("list_modules", json!({"modules": modules}));
            let lookout = json!({"point": garden, "beacons": [there]});
            let steps = json!([{"do": "wreck_round", "lookouts": [lookout], "scanner_id": named}]);
            let steps = parse_mission_str(&steps.to_string()).unwrap();
            run_mission(&mut game, &steps, &RunOptions::default()).await.unwrap();
            assert_eq!(game.looted.len(), looted, "{named:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_looks_again_before_it_casts_to_a_wreck() {
        let garden = [128.0e9, 0.0, 0.0];
        let wreck = |id, km: f64| (id, "Spawn Container", add(garden, [0.0, 0.0, 1_000.0 * km]));
        // When the round scans at the lookout, and when it is on its way to the near wreck.
        const SCANNING_S: f64 = 49.0;
        const LATER_S: f64 = 75.0;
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
                let set_out_s = game.set_out_s - since_s;
                assert!(set_out_s < SCAN_S, "{what}: set out {set_out_s:.1} s after the scan began");
            }
            assert!(!game.signals.needs_answers(), "{what}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_wreck_that_only_a_scan_shows_is_looted_while_it_does() {
        let garden = [128.0e9, 0.0, 0.0];
        // Two scans at the lookout, one before the ship sets out for it, and one beside it when it is out of view again.
        for (what, beside_m, room_m3, scans, loots, cans) in [
            ("beside one that is always in view", 120.0, None, 3, 2, 0),
            ("beside one whose loot has filled the hold", 120.0, Some(40.0), 4, 3, 1),
            ("far from any other", -150_000.0, None, 4, 3, 0),
        ] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], garden, 72.0);
            let wreck = |id, m: f64| (id, "Spawn Container", add(garden, [m, 0.0, 200_000.0]));
            game.wrecks = vec![wreck("listed", 0.0), wreck("veiled", beside_m)];
            // The goods are aboard with the answer, so that the hold is full when the next loot is due.
            (game.veiled, game.room_m3, game.emptied_s) = (vec!["veiled"], room_m3, 0.0);
            // An order to a printer could hold the loot back until the wreck is out of view again.
            let signals = Arc::clone(&game.signals);
            game.on_loot = Some(Box::new(move || assert!(signals.needs_answers())));
            let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
            let out = round_with(&mut game, &[garden], garden, options).await;
            assert_eq!((&game.looted[..], &out["left_out"]), (&["listed", "veiled"][..], &json!([])), "{what}: {out}");
            assert_eq!((game.scans.len(), game.calls["loot"], game.cans.len()), (scans, loots, cans), "{what}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_sets_out_for_no_wreck_that_has_been_exchanged() {
        let garden = [128.0e9, 0.0, 0.0];
        let wreck = |id, km: f64| (id, "Spawn Container", add(garden, [0.0, 0.0, 1_000.0 * km]));
        for (what, was_in_view, exchanged_s, visited) in [
            ("on the way to the first", false, 60.0, &["first"][..]),
            ("on the way to the first, while the second was in view", true, 60.0, &["first"]),
            ("on the way to the second", false, 135.0, &["first", "second"]),
        ] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], garden, 72.0);
            game.wrecks = vec![wreck("first", 100.0), wreck("second", 250.0)];
            game.exchanges = vec![(exchanged_s, vec![wreck("first", 100.0)])];
            game.hidden = vec!["second"];
            game.fleeting = if was_in_view { vec![] } else { vec!["second"] };
            let out = round(&mut game, &[garden], garden).await;
            assert_eq!((&game.looted[..], &out["visited"]), (&["first"][..], &json!(visited)), "{what}: {out}");
            assert_eq!(out["left_out"], json!(["a scan no longer shows the Miner Wreck"]), "{what}");
            // Two scans at the lookout, one before the ship sets out for the second, and one where that has been.
            assert_eq!((game.scans.len(), game.calls["loot"]), (2 + visited.len(), visited.len()), "{what}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_also_loots_what_comes_into_view_only_beside_another_wreck() {
        let garden = [128.0e9, 0.0, 0.0];
        let wreck = |id, km: f64| (id, "Spawn Container", add(garden, [0.0, 0.0, 1_000.0 * km]));
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], garden, 72.0);
        game.wrecks = vec![wreck("first", 200.0), wreck("too far for a scan", 250.0)];
        (game.hidden, game.scan_reach_m) = (vec!["too far for a scan"], 220_000.0);
        let out = round(&mut game, &[garden], garden).await;
        assert_eq!(game.looted, ["first", "too far for a scan"], "{out}");
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_visits_each_wreck_once_and_none_of_the_cans_it_threw_out() {
        let here = [500_000.0, 0.0, 0.0];
        let beside = |km: f64| add(here, [0.0, 1_000.0 * km, 0.0]);
        // Each one looted takes up 24 m3. The hold has room for one of them, for two, or for three, but is full of junk.
        for (room_m3, junk, cans) in [(40.0, 0, 3), (66.0, 0, 1), (82.0, 3, 2)] {
            let mut game = LeapGame::new(here, [0.0; 3], 0.0);
            game.wrecks = vec![
                ("first", "Spawn Container", beside(0.3)),
                ("sealed", "Spawn Container", beside(0.6)),
                ("someone's can", "Cargo Container", beside(0.9)),
                ("third", "Spawn Container", beside(12.0)),
                ("fourth", "Spawn Container", beside(24.0)),
            ];
            game.sealed = vec!["sealed"];
            (game.room_m3, game.junk) = (Some(room_m3), (1_000..1_000 + junk).collect());
            let out = round(&mut game, &[], here).await;
            assert_eq!(game.looted, ["first", "someone's can", "third", "fourth"], "{out}");
            assert_eq!((&out["total_looted"], game.cans.len()), (&json!(4), cans), "{:?}", game.cans);
            // Shade on the way is no reason to end the way home.
            let left_m = norm(sub(here, game.position));
            assert!(left_m < 600.0, "ended {left_m:.0} m from home");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_waits_to_throw_something_out_until_the_game_takes_it() {
        let here = [500_000.0, 0.0, 0.0];
        let ids = ["1", "2", "3", "4", "5", "6", "7", "8"];
        let beside = |(n, id): (u8, &'static str)| (id, "Spawn Container", add(here, [0.0, 300.0 * f64::from(n), 0.0]));
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        game.wrecks = (1..).zip(ids).map(beside).collect();
        // There is room for the junk of one, so the ship has to throw it out again and again.
        game.room_m3 = Some(40.0);
        let out = round(&mut game, &[], here).await;
        assert_eq!((&game.looted[..], game.cans.len()), (&ids[..], 6), "{out}");
        assert_eq!(game.calls["jettison"], 6, "the game refused some");
        assert!((300.0..350.0).contains(&game.time_s), "it takes five in 5 minutes: {:.0} s", game.time_s);
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_that_brings_loot_ends_when_the_stacks_in_the_hold_have_merged() {
        let (home, field) = ([500_000.0, 0.0, 0.0], [500_000.0, 0.0, 30_000.0]);
        for (looted, aboard) in [(0, 300), (1, 0), (1, 300), (2, 300)] {
            let mut game = LeapGame::new(home, [0.0; 3], 0.0);
            let beside = |id, m: f64| (id, "Spawn Container", add(field, [0.0, m, 0.0]));
            game.wrecks = [beside("first", 300.0), beside("second", 600.0)][..looted].to_vec();
            (game.room_m3, game.junk) = (Some(1.0e6), (1_000..1_000 + aboard).collect());
            let out = round(&mut game, &[], home).await;
            assert_eq!(game.looted.len(), looted);
            let stacks = (looted > 0).then_some(1);
            assert_eq!((&out["stacks"], game.merges.len()), (&json!(stacks), stacks.unwrap_or(0)), "{out}");
            if let Some((since_s, at, before)) = game.merges.pop() {
                assert_eq!(before, aboard as usize + looted);
                assert!(norm(sub(home, at)) < 600.0, "merged on the way, at {at:?}");
                let late_s = game.time_s - since_s - before as f64 / MERGES_PER_S;
                assert!((0.0..4.5).contains(&late_s), "ended {late_s:.1} s after the last merge");
            }
        }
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
            let next = NextRound::after(&found, started * MIN, 7, last.clone(), None);
            assert_eq!((next.due_ms / MIN, next.known.iter().map(String::as_str).collect()), (due, known), "{what}");
            assert!(next.is_due(due * MIN, 7) && !next.is_due(due * MIN - 1, 7) && !next.is_due(due * MIN, 8));
            let by_clock = NextRound::after(&found, started * MIN, 7, last, Some(9));
            assert_eq!(by_clock, NextRound { due_ms: 9, ..next }, "{what}");
        }
    }

    #[test]
    fn rounds_that_repeat_miss_few_of_the_new_wrecks() {
        // The times between two exchanges on four days. Each brings 8 wrecks, and a round visits one a minute.
        for (apart_s, late_s, by_clock, percent) in [3_789, 3_831, 3_972, 4_242].into_iter().flat_map(|apart_s| {
            [(apart_s, 0, false, 100), (apart_s, 1_200, false, 93), (apart_s, 1_200, true, 100)]
        }) {
            let clock = WreckClock { solar_system_id: 7, server_run: 5, last_ms: 0, every_ms: Some(apart_s * 1_000) };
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
                let due_ms = clock.next_for(started_s * 1_000, (started_s + 480) * 1_000).filter(|_| by_clock);
                last = Some(NextRound::after(&found, started_s * 1_000, 7, last, due_ms));
            }
            assert!(
                looted * 100 >= out * percent,
                "{looted} of {out} when {apart_s} s apart and {late_s} s late, by the clock: {by_clock}"
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_goes_on_after_a_wreck_it_does_not_get_to() {
        let here = [500_000.0, 0.0, 0.0];
        let beside = |km: f64| add(here, [0.0, 1_000.0 * km, 0.0]);
        let players = vec![("First", beside(31.0), [0.0; 3]), ("Second", beside(32.0), [0.0; 3])];
        // It goes back to the first once it sees the way there free. How many of its first flights end where they began.
        for (km, players, blocked, looted, why) in [
            (30.0, players, 0, &["free"][..], Some("Miner Wreck: other players are too close to it")),
            (5.0, vec![], 1, &["free", "first"], None),
        ] {
            let mut game = LeapGame::new(here, [0.0; 3], 0.0);
            game.wrecks = vec![("first", "Spawn Container", beside(km)), ("free", "Spawn Container", beside(-35.0))];
            (game.players, game.blocked) = (players, blocked);
            let out = round(&mut game, &[], here).await;
            assert_eq!((&game.looted[..], &out["visited"], &out["returned"]), (looted, &json!(looted), &json!(true)));
            let left_out: Vec<&str> = out["left_out"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
            assert_eq!(left_out.len(), usize::from(why.is_some()), "{out}");
            assert!(left_out.iter().all(|told| told.starts_with(why.unwrap())), "{out}");
        }
    }

    /// Rocks all round this place, so that nothing gets nearer to it than 16.5 km.
    fn rocks_round(place: Vec3) -> Vec<(Vec3, f64)> {
        let golden = (1.0 + 5_f64.sqrt()) / 2.0;
        let sides = [-1.0, 1.0].into_iter().flat_map(|a| [-golden, golden].map(|b| (a, b)));
        let ways = sides.flat_map(|(a, b)| [[0.0, a, b], [a, b, 0.0], [b, 0.0, a]]);
        ways.map(|way| (add(place, scale(normalize(way).unwrap(), 10_000.0)), 6_500.0)).collect()
    }

    /// Two places of a live round, where rocks lay all round a wreck. It flew aside of them for 3 and 7 minutes before
    /// it went on to the next one.
    #[tokio::test(start_paused = true)]
    async fn a_round_turns_to_another_wreck_when_the_way_to_this_one_stays_shut() {
        // How far away the wreck among the rocks is, and how far from it the other one.
        for (far_km, other_km) in [(76.7, 21.6), (112.0, 21.1)] {
            let shut_in = add(HERE, [0.0, 1_000.0 * far_km, 0.0]);
            let other = ("other", "Spawn Container", add(shut_in, [1_000.0 * other_km, 0.0, 0.0]));
            let fly = async |wrecks, clears_s: Option<f64>| {
                let mut game = LeapGame::new(HERE, shut_in, 40.0);
                (game.sunny_k, game.rubble, game.wrecks) = (200.0, rocks_round(shut_in), wrecks);
                game.later = clears_s.map(|at_s| (at_s, (|game| game.rubble.clear()) as Change)).into_iter().collect();
                let out = round(&mut game, &[], HERE).await;
                (game, out)
            };
            let both = vec![("shut in", "Spawn Container", shut_in), other];
            let (free, _) = fly(vec![other], None).await;
            let (game, out) = fly(both.clone(), None).await;
            assert_eq!((&game.looted[..], &out["new_wrecks"]), (&["other"][..], &json!(1)), "{out}");
            let lost_s = game.time_s - free.time_s;
            assert!(lost_s < 90.0, "{far_km} km: {lost_s:.0} s for a wreck that it does not get to");
            let left_out = out["left_out"].as_array().unwrap();
            let why = left_out[0].as_str().unwrap();
            assert!(why.starts_with("Miner Wreck: travel ended ") && why.ends_with(": Rock is in the way"), "{out}");
            assert_eq!(left_out.len(), 1, "{out}");

            // It goes back there when the way is free by then.
            let (game, out) = fly(both, Some(game.time_s / 2.0)).await;
            assert_eq!((&game.looted[..], &out["new_wrecks"]), (&["other", "shut in"][..], &json!(2)), "{out}");
            assert_eq!(out["left_out"], json!([]));
        }
    }

    #[test]
    fn what_a_round_of_an_older_version_has_found_still_counts() {
        let finds = json!({"visited": ["a"], "new_wrecks": 1, "total_looted": 1, "raider_skipped": 0, "left_out": []});
        assert_eq!(found_by_then(json!({"finds": finds}))["total_looted"], 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_does_not_turn_away_from_a_wreck_while_there_is_nothing_else() {
        let shut_in = add(HERE, [0.0, 60_000.0, 0.0]);
        let mut game = LeapGame::new(HERE, shut_in, 40.0);
        (game.sunny_k, game.rubble) = (200.0, rocks_round(shut_in));
        game.wrecks = vec![("shut in", "Spawn Container", shut_in)];
        let out = round(&mut game, &[], HERE).await;
        assert!(game.flown_from.len() > 8 && game.looted.is_empty(), "{:?}", game.flown_from);
        let why = out["left_out"][0].as_str().unwrap();
        assert!(why.contains(" km short after 8 legs: Rock is in the way"), "{out}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_wreck_with_something_in_the_way_waits_for_free_ones_up_to_235_km_farther_off() {
        let beside = |km: f64| add(HERE, [0.0, 1_000.0 * km, 0.0]);
        for (free_km, order) in [(-40.0, ["free", "behind it"]), (-265.0, ["behind it", "free"])] {
            let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
            game.wrecks =
                vec![("behind it", "Spawn Container", beside(20.0)), ("free", "Spawn Container", beside(free_km))];
            (game.sunny_k, game.rubble) = (200.0, vec![(beside(10.0), 500.0)]);
            let opts = RunOptions::default();
            let mut ctx = ExecContext::new(0.0, &opts);
            let params = WreckRoundParams {
                lookouts: Some(&[]),
                return_to: Some(HERE),
                room: None,
                standoff_m: None,
                refuel: Some(false),
                fuel_floor_kg: None,
                min_fd_per_min: None,
                cast_over_m: None,
                nearby_m: Some(300_000.0),
                scanner_id: None,
                clear: None,
            };
            let out = execute_wreck_round(&mut game, &params, &mut ctx).await.unwrap();
            assert_eq!((&game.looted[..], &out["left_out"]), (&order[..], &json!([])), "{free_km} km: {out}");
        }
    }

    #[test]
    fn another_wreck_costs_what_the_leg_there_takes_or_the_next_in_a_field_without_time_for_all() {
        let place = |km: f64| add(HERE, [0.0, 1_000.0 * km, 0.0]);
        let wrecks = [("this", 0.0), ("near", 30.0), ("far", 100.0), ("off", 900.0)];
        let field = |wrecks: f64, per_min: f64| {
            let lookout = WreckLookout { name: None, point: place(9e6), beacons: Vec::new() };
            Ahead { lookout, wrecks, per_min }
        };
        let options = RunOptions::default();
        let other_s = |shut: &[&str], without: &[&str], ahead: &[Ahead]| {
            let left = wrecks.iter().filter(|(id, _)| !without.contains(id));
            let to_visit = left.map(|(id, km)| (id.to_string(), new_wreck("Miner Wreck", place(*km)))).collect();
            // Half an hour is left.
            let began_ms = now_ms() - EXCHANGE_MS + 30 * 60_000;
            let round = begun(SoFar { to_visit, began_ms, ..SoFar::default() });
            let shut: HashSet<String> = shut.iter().map(|id| id.to_string()).collect();
            round.other_s("this", place(0.0), ahead, &shut, &ExecContext::new(0.0, &options)).round()
        };
        assert_eq!(other_s(&[], &[], &[]), 29.0, "30 km");
        assert_eq!(other_s(&["near"], &[], &[]), 41.0, "100 km, or 30 km past something");
        assert_eq!(other_s(&["near", "far"], &[], &[]), 69.0);
        assert_eq!(other_s(&[], &["near", "far"], &[]), f64::INFINITY, "a cast away");
        // 20 minutes for the first field, and 40 for both.
        let ahead = [field(20.0, 1.0), field(16.0, 0.8)];
        assert_eq!(other_s(&[], &["near", "far"], &ahead[..1]), f64::INFINITY, "there is time for all");
        assert_eq!(other_s(&[], &["near", "far"], &ahead), 69.0, "75 s a wreck, of which its loot takes 6");
        assert_eq!(other_s(&[], &[], &ahead), 29.0);
        // Named lookouts (wrecks = 0, per_min = 0) never produce NaN or division by zero.
        let named = [field(0.0, 0.0)];
        assert_eq!(other_s(&[], &["near", "far"], &named), f64::INFINITY);

        // A shut wreck is retried only when look_around actually checked it and saw the way free.
        let mut shut_wreck = new_wreck("Miner Wreck", place(30.0));
        shut_wreck.shut = Some("Rock is in the way".to_owned());
        let round = begun(SoFar {
            to_visit: BTreeMap::from([("shut".to_owned(), shut_wreck)]),
            ..SoFar::default()
        });
        let ctx = ExecContext::new(0.0, &options);
        let empty = HashSet::new();
        let checked = HashSet::from(["shut".to_owned()]);
        assert_eq!(round.next(place(0.0), &[], &empty, &empty, &ctx), None, "unchecked shut wreck stays skipped");
        assert_eq!(round.next(place(0.0), &[], &checked, &checked, &ctx), None, "still shut wreck stays skipped");
        assert!(round.next(place(0.0), &[], &checked, &empty, &ctx).is_some(), "checked-clear shut wreck retries");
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
        let options = RunOptions::default();
        try_round(&mut game, &[], here, &options).await.unwrap_err();
        assert_eq!(found_by_then(options.progress.value())["visited"], json!(["first", "second"]));
        game.pass(60.0).await;
        let out = try_round(&mut game, &[], here, &options).await.unwrap();
        assert_eq!((&out["visited"], &out["new_wrecks"]), (&json!(["first", "second"]), &json!(2)), "{out}");
        assert_eq!(found_by_then(Value::Null)["new_wrecks"], 0, "one that found nothing yet");
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_that_has_left_a_lookout_loots_nothing_more_around_it() {
        let field = [128.0e9, 0.0, 0.0];
        // The ship got away from the first lookout, and the second is still in sight of it.
        let (here, second) = (add(field, [0.0, 60_000.0, 0.0]), add(field, [0.0, 400_000.0, 0.0]));
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        game.fuel_kg = 5_000.0;
        let wreck = |id, km: f64| (id, "Spawn Container", add(field, [0.0, 1_000.0 * km, 0.0]));
        game.wrecks = vec![wreck("given up", 200.0), wreck("where it was", 20.0), wreck("new", 420.0)];
        let options = RunOptions::default();
        let given_up = vec!["given up".to_owned()];
        let lookout = |point| WreckLookout { name: None, point, beacons: vec![add(field, [0.0, 800_000.0, 0.0])] };
        let set_out_for = [field, second].map(lookout).to_vec();
        options.progress.set(&SoFar { set_out_for, stage: Stage::SetOut, given_up, ..SoFar::default() });
        let out = try_round(&mut game, &[field, second], second, &options).await.unwrap();
        assert_eq!(game.looted, ["new"], "{out}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_in_danger_from_the_start_comes_no_farther() {
        let here = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new(here, [0.0; 3], 90.0);
        game.wrecks = vec![("near", "Spawn Container", add(here, [0.0, 0.0, 20_000.0]))];
        game.danger = Some((0, false));
        let options = RunOptions { auto_escape: false, ..RunOptions::default() };
        for _ in 0..2 {
            try_round(&mut game, &[], here, &options).await.unwrap_err();
            assert_eq!(options.progress.value(), Value::Null);
        }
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
        assert!(left_out.iter().all(|why| why.contains("unreachable")), "{out}");
        let left_out: Vec<_> = left_out.iter().map(|why| why.split(':').next().unwrap()).collect();
        assert_eq!(left_out, ["lookout 2", "Miner Wreck"], "{out}");
        assert_eq!((game.casts.len(), game.casts[0], game.casts[2]), (3, garden, home), "{:?}", game.casts);
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_round_scans_from_where_a_blocked_cast_lands_and_leaps_from_there_to_a_wreck() {
        let (home, garden) = ([500_000.0, 0.0, 0.0], [128.0e9, 0.0, 0.0]);
        let far = add(garden, [0.0, 0.0, 900_000.0]);
        let mut took_s = Vec::new();
        // Something stands 10 km before the lookout or the wreck, and the ship lands 20 km beside it.
        for (place, landed_m) in [
            (None, [0.0, 1_680.0]),
            (Some(add(garden, [-10_000.0, 0.0, 0.0])), [20_000.0, 1_680.0]),
            (Some(add(far, [0.0, 0.0, -10_000.0])), [0.0, 20_070.0]),
        ] {
            let clear = r#"echo {"kind":"clear"}"#;
            let detour_hook = Some(crate::exec::nav::WaypointDetourHook::parse_spec(clear).unwrap());
            let options = RunOptions { detour_hook, ..RunOptions::default() };
            let mut game = LeapGame::new(home, garden, 72.0);
            (game.fuel_kg, game.cover) = (5_000.0, place.map(|place| (place, 5_000.0)));
            (game.wrecks, game.hidden) = (vec![("far", "Spawn Container", far)], vec!["far"]);
            game.scan_reach_m = 950_000.0;
            let out = round_with(&mut game, &[garden], home, options).await;
            let done = (&game.looted[..], game.casts.len(), game.calls["loot"]);
            assert_eq!(done, (&["far"][..], 3, 1), "{place:?}: {out}");
            for ((cast, goal), beside_m) in game.casts.iter().zip([garden, far]).zip(landed_m) {
                assert!((norm(sub(*cast, goal)) - beside_m).abs() < 5.0, "{place:?}: cast to {:?}", game.casts);
            }
            took_s.push(game.time_s);
        }
        let longer_s: Vec<f64> = took_s.iter().map(|s| s - took_s[0]).collect();
        assert!(longer_s[1] < 2.0 && longer_s[2] < 29.0, "{longer_s:?} s longer");

        // Before the first scan it looks who is where it has landed.
        let mut game = LeapGame::new(home, garden, 72.0);
        game.fuel_kg = 5_000.0;
        game.players = (0..4).map(|_| ("Stranger", add(garden, [0.0, 2_000.0, 0.0]), [0.0; 3])).collect();
        try_round(&mut game, &[garden], home, &RunOptions::default()).await.unwrap_err();
        assert_eq!((game.casts.len(), game.scans.len()), (1, 0));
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
        let out = round_with(&mut game, &[], den, RunOptions::out_of(vec![zone])).await;
        assert_eq!((&game.looted[..], &out["returned"]), (&["beside it"][..], &json!(true)));
        let left_m = norm(sub(den, game.position));
        assert!(left_m < 600.0, "{left_m:.0} m from home");
    }

    fn begun(so_far: SoFar) -> Round {
        Round {
            room_m3: 60.0,
            standoff_m: DEFAULT_LOOT_STANDOFF_M,
            refuel: true,
            fuel_floor_kg: DEFAULT_FUEL_FLOOR_KG,
            min_fd_per_min: 0.0,
            cast_over_m: DEFAULT_CAST_OVER_M,
            nearby_m: DEFAULT_NEARBY_WRECK_SWEEP_M,
            clear: None,
            scanner: None,
            in_view: HashSet::new(),
            so_far,
            low_fuel: None,
        }
    }

    #[test]
    fn each_wreck_counts_once_and_in_its_own_field() {
        let lookouts = [HERE, [9e9, 0.0, 0.0]];
        let beside = |n: usize, km: f64| add(lookouts[n], [0.0, 1_000.0 * km, 0.0]);
        let mut so_far = SoFar { seen: vec![beside(0, 5.0), beside(1, 900.0), beside(1, 7.0)], ..SoFar::default() };
        for (field, at_ms) in [(1, 10), (0, 20), (1, 30)] {
            so_far.set_out_for.push(WreckLookout { name: None, point: lookouts[field], beacons: Vec::new() });
            so_far.stage = Stage::Scanned(at_ms);
            so_far.leave();
        }
        let told = |visit: WreckVisit| (visit.at, visit.at_ms, visit.wrecks.unwrap());
        assert_eq!(so_far.visits.into_iter().map(told).collect::<Vec<_>>(), [
            (lookouts[1], 10, vec![beside(1, 900.0), beside(1, 7.0)]),
            (lookouts[0], 20, vec![beside(0, 5.0)]),
            (lookouts[1], 30, vec![]),
        ]);
    }

    #[test]
    fn a_wreck_that_takes_a_cast_waits_for_the_lookouts_nearer_to_it_and_for_a_better_field() {
        let wreck = |km: f64| new_wreck("Miner Wreck", [km * 1_000.0, 0.0, 0.0]);
        let options = RunOptions::default();
        let ctx = ExecContext::new(0.0, &options);
        let to_visit = BTreeMap::from([
            ("alone".into(), wreck(400.0)),
            ("one of two".into(), wreck(1_100.0)),
            ("the other".into(), wreck(1_200.0)),
            ("within reach".into(), wreck(339.0)),
            ("put off".into(), Wreck { put_off: true, ..wreck(100.0) }),
        ]);
        let mut round = begun(SoFar { to_visit, ..SoFar::default() });
        let lookout = |km: f64, per_min: f64| {
            let lookout = WreckLookout { name: None, point: [km * 1_000.0, 0.0, 0.0], beacons: Vec::new() };
            Ahead { lookout, wrecks: 0.0, per_min }
        };
        let mut order = Vec::new();
        // The first of these lookouts is nearer to the two than the ship is, and the others are not. A cast to one wreck
        // brings 0.88 a minute, and one to two of them 1.04.
        let far = 9_000_000.0;
        for ahead in [&[lookout(1_500.0, 0.0), lookout(far, 0.0), lookout(far, 0.0)][..],
            &[lookout(far, 0.99), lookout(far, 0.0)], &[lookout(far, 0.9)], &[]] {
            while let Some((id, _)) = round.next([0.0; 3], ahead, &HashSet::new(), &HashSet::new(), &ctx) {
                round.so_far.to_visit.remove(&id);
                order.push((ahead.len(), id));
            }
        }
        let order: Vec<_> = order.iter().map(|(ahead, id)| (*ahead, id.as_str())).collect();
        assert_eq!(order, [(3, "within reach"), (3, "put off"), (3, "alone"), (2, "one of two"), (0, "the other")]);
    }
}
