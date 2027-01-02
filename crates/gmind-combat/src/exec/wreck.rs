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


pub use gmind_nav::exec::own_objects;

use crate::arbiter::{IndustryJobState, parse_industry_slots};
use crate::daemon::{NeedsAnswers, OnlyWaits, now_ms};
use crate::exec::cast::{LANDS_BESIDE_M, cast_near};
use crate::exec::combat::{
    CRUISE_MPS, DEFAULT_SLUG_SPEED_MPS, DRILL_MAX_RANGE_M, KiteDrillParams, LAUNCH_S, execute_kite_drill,
};
use crate::exec::dock::{FuelWanted, drop_unwanted, effective_drop, execute_refuel, loot_with_room, see_emptied};
use crate::exec::escape::Interrupted;
use crate::exec::flight::{break_cloak, is_cloak_refusal};
use gmind_nav::exec::scan::{check_scan_within, start_scan};
use crate::exec::leap::{LONGEST_LOOK_M, LOOKS_AT_ONCE, shut_off};
use crate::exec::nav::{
    NoWay, listed_raiders_at, order_flight, safe_unit_toward, travel_into_reach, travel_point_multihop,
};
use crate::exec::route::come_to_rest;
use crate::exec::wreck_clock::{WreckClock, chance_of_exchange};
use crate::exec::wreck_fields::{
    Ahead, LEG_S_PER_M, LOOT_S, SHUT_S, fields_ahead, known_fields, leg_s, wrecks_per_min,
};
use crate::exec::{ExecContext, Lookout};
use crate::fuel::{BINGO_FUEL, compute_fuel_headroom};
use crate::mission::Requirements;
use gmind_nav::exec::{UNMET, what_is_lacking};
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
/// The shortest time from one exchange of a system's wrecks to the next. The game puts out new ones everywhere in the
/// system at once, 63 to 71 minutes after the last time, and nothing tells of it from afar. The time stays about the
/// same until the server restarts. Rounds that come more often than the exchanges find nothing new once in a while.
/// Those that come less often fall back until one after another runs into an exchange and misses some of the wrecks.
pub const EXCHANGE_MS: u64 = 63 * 60_000;
/// Time after the start of a round that met no new wrecks until the next, because it came too early. That puts the
/// ones after it between two exchanges, with time to wait for the ship before the next. No round comes any sooner.
const SOONEST_MS: u64 = 40 * 60_000;

/// The Feral Data in a wreck, as the mean of 991. By kind, field and place they differed no more than by chance.
const FD_PER_WRECK: f64 = 1.4;
/// What a dead raider brings is unknown, so it ranks below the wrecks.
const FD_PER_RAIDER: f64 = 0.5;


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
pub struct Finds {
    pub visited: Vec<String>,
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
pub enum Stage {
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
pub struct SoFar {
    pub finds: Finds,
    /// When it began (Unix ms).
    pub began_ms: u64,
    /// The lookouts that it has set out for, and how far it is with the last of them.
    pub set_out_for: Vec<WreckLookout>,
    pub stage: Stage,
    /// Where the wrecks stand that it has found since it left a lookout, but for those given up.
    pub seen: Vec<Vec3>,
    pub visits: Vec<WreckVisit>,
    /// The wrecks seen and not yet visited.
    pub to_visit: BTreeMap<String, Wreck>,
    /// The wrecks given up with a lookout or because of raiders.
    pub given_up: Vec<String>,
    /// The farthest that a wreck of each kind has shown.
    pub shown_m: BTreeMap<String, f64>,
}

impl SoFar {
    fn set_out(&mut self, lookout: WreckLookout) {
        self.set_out_for.push(lookout);
        self.stage = Stage::SetOut;
    }

    /// Is done with the lookout that it has set out for last, whether it has got there or not.
    pub fn leave(&mut self) {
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
pub fn found_by_then(progress: Value) -> Value {
    json!(serde_json::from_value::<SoFar>(progress).unwrap_or_default().finds)
}

/// The visits to wreck fields of a round that has come this far.
pub fn visits_by_then(progress: &Value) -> Vec<WreckVisit> {
    serde_json::from_value(progress["visits"].clone()).unwrap_or_default()
}

/// Gives up the lookout that a round has come to and the wrecks nearest to it, because of `why`. The round goes on with
/// the next that its mission has `named`, or chooses one. Returns the name of the lookout, or `None` for a round that is
/// at none or at its last.
pub fn leave_lookout(progress: &mut Value, named: Option<&[WreckLookout]>, why: &str) -> Option<String> {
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
    pub fn after(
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
    pub fn is_due(&self, now_ms: u64, solar_system_id: u64) -> bool {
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
pub fn scan_aims(here: Vec3, beacons: &[Vec3]) -> Vec<Vec3> {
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
pub struct Wreck {
    pub kind: String,
    pub position: Vec3,
    pub dead_raider: bool,
    /// Whether the game has put it out, and will put out others in its place.
    pub spawned: bool,
    /// Whether raiders could have killed the ship there, so that it comes after the others.
    #[serde(default)]
    pub put_off: bool,
    /// Why the ship did not get there. It goes there again once it sees that the way is free.
    #[serde(default)]
    pub shut: Option<String>,
}

/// A round under way: how to fly it, and how far it has come.
pub struct Round {
    pub room_m3: f64,
    pub standoff_m: f64,
    pub refuel: bool,
    pub fuel_floor_kg: f64,
    pub min_fd_per_min: f64,
    pub cast_over_m: f64,
    pub nearby_m: f64,
    pub clear: Option<ClearFerals>,
    pub scanner: Option<Value>,
    /// The ids of all that was in view at the last look that the game answered.
    pub in_view: HashSet<String>,
    pub so_far: SoFar,
    /// What the fuel does not cover, and why.
    pub low_fuel: Option<(String, String)>,
}

/// Error marker when a `wreck_round` without `combat` scope pauses cleanly so the daemon's
/// autonomous `P0:feral_fight` defense can clear an approved feral pack before resuming the round.
pub const YIELD_FERAL_FIGHT: &str = "yielding to autonomous feral defense";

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
    pub async fn ahead(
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
        let by_leap = self.standoff_m..=self.cast_over_m;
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
    pub fn other_s(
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
    pub fn next(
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
            loot_limits: None,
            leaves_kills: false,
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
            pack: None,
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
                || !slot.started_by_you
                || !slot
                    .recipe_id
                    .is_some_and(|rid| gmind_spec::industry_types::SALVAGE.iter().any(|(_, id, _)| *id == rid))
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

