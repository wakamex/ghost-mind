//! The way out of a creche, where a pilot wakes up after a death in a ship that has little more than power.
//!
//! An Assembly of the Keeper brings a Thruster and fuel bays, and with it or in containers around come a
//! Leap and its boosters. The ship merges with it, fits them, takes on fuel and flies out. The step skips
//! what is done already, so that it can run again after a failure.

use crate::exec::ExecContext;
use crate::exec::dock::{Docking, dock_at, docked, undock};
use crate::exec::fit::{fit_inside, fit_outside, modules};
use crate::exec::nav::ensure_arrived;
use crate::exec::pace::Patience;
use crate::exec::route::{MISSED_M, fly_by, fly_near, fly_on, place_of, surroundings};
use crate::overlay::CrechePlan;
use crate::resolve::parse_vec3;
use crate::runner::find_cargo_item;
use anyhow::{Context, Result, bail};
use ghost_world::safety_filter::point_to_segment_distance;
use ghost_world::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::{HashSet, VecDeque};
use std::time::Duration;

const LEAP: &str = "Leap";
const BOOSTER: &str = "Leap Booster";
/// One is enough for the Leap to work, and two take it to its usual speed.
const BOOSTERS: usize = 2;
/// How many of the Keeper's Assemblies to try. One brought no Leap where the next one brought two.
const ASSEMBLIES: usize = 3;
const SIGHT_M: f64 = 30_000.0;
/// How near to fly to what the ship docks with.
const BESIDE_M: f64 = 150.0;
const LOOT_REACH_M: f64 = 2_300.0;
const POINT_GAP_M: f64 = 100.0;
/// The distances between the boxes of a hull are the same in every copy, but the game rounds their places
/// to whole metres.
const SAME_HULL_M: f64 = 5.0;
/// No event tells of a module, of cargo or of a marker.
const LOOK: Duration = Duration::from_secs(1);

/// Executes `Step::CrecheExit`.
pub async fn execute_creche_exit(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    client.call("set_ship_power", json!({"on": true})).await?;
    if docked(client).await {
        undock(client, ctx.options).await?;
    }
    let ways = find_ways(client, ctx).await?;
    note(ctx, "start", json!({"way_in": ways.into, "way_out": ways.out, "unknown": ways.unknown}));
    outfit(client, &ways, ctx).await?;
    fit_leap(client, ctx).await?;
    let boosters = fit_boosters(client, ctx).await?;
    note(ctx, "fitted", json!({"boosters": boosters}));
    let fuel = refuel(client, &ways, ctx).await?;
    note(ctx, "fuel", fuel.clone());
    leave(client, &ways, ctx).await?;
    note(ctx, "out", Value::Null);
    Ok(json!({"boosters": boosters, "fuel": fuel}))
}

/// The arbiter keeps no result of a step, so the log has to tell how far it came.
fn note(ctx: &ExecContext<'_>, stage: &str, detail: Value) {
    if let Some(sink) = &ctx.options.log {
        sink.write("decision", "creche_exit", json!({"stage": stage, "detail": detail}));
    }
}

/// The points of a [`CrechePlan`] in the creche around the ship.
#[derive(Default)]
struct Ways {
    into: Vec<Vec3>,
    out: Vec<Vec3>,
    /// Why a structure stands around the ship and there are no points.
    unknown: Option<String>,
}

async fn find_ways(client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<Ways> {
    let Some((ship, around)) = surroundings(client, ctx).await? else {
        return Ok(Ways::default());
    };
    let here = parse_vec3(&ship["position"]).context("ship position unavailable")?;
    let mut names = Vec::new();
    for hull in around.samples.iter().filter_map(|sample| sample["objects"].get(0)) {
        let name = hull["type_name"].as_str().unwrap_or_default();
        names.push(name);
        let Some(plan) = ctx.options.creches.get(name) else { continue };
        let centre = |number: usize| parse_vec3(&hull["boxes"][number][0]).map(|c| add(here, c));
        return match place(plan, centre) {
            Some(ways) => Ok(ways),
            None => unknown_ways(client, format!("the hull of {name} is not the one in the overlay")).await,
        };
    }
    let why = format!("the overlay has no way through {}", names.join(", "));
    unknown_ways(client, why).await
}

/// Without a plan the tutorial's first marker is the best guess at where an Assembly might be in sight.
async fn unknown_ways(client: &mut impl GhostClient, why: String) -> Result<Ways> {
    let listed = client.call("list_markers", json!({})).await?;
    let marker = listed["markers"].as_array().into_iter().flatten().find_map(ball_id);
    let into = match marker {
        Some(id) => place_of(client, &id).await?.into_iter().collect(),
        None => Vec::new(),
    };
    Ok(Ways { into, out: Vec::new(), unknown: Some(why) })
}

/// Carries the points of a plan over to a hull whose boxes lie at `centre`. `None` when the boxes of the
/// plan lie another way in it.
fn place(plan: &CrechePlan, centre: impl Fn(usize) -> Option<Vec3>) -> Option<Ways> {
    let [a, b, c] = &plan.hull;
    let planned = [a.centre, b.centre, c.centre];
    let found = [centre(a.number)?, centre(b.number)?, centre(c.number)?];
    for (i, k) in [(0, 1), (0, 2), (1, 2)] {
        let apart = |at: [Vec3; 3]| norm(sub(at[i], at[k]));
        if (apart(planned) - apart(found)).abs() > SAME_HULL_M {
            return None;
        }
    }
    let axes = |[a, b, c]: [Vec3; 3]| {
        let along = normalize(sub(b, a))?;
        let up = normalize(cross(along, sub(c, a)))?;
        Some([along, cross(up, along), up])
    };
    let (from, to) = (axes(planned)?, axes(found)?);
    let carry = |points: &[Vec3]| {
        let carried = points.iter().map(|&point| {
            let off = sub(point, planned[0]);
            (0..3).fold(found[0], |at, i| add(at, scale(to[i], dot(off, from[i]))))
        });
        carried.collect()
    };
    Some(Ways { into: carry(&plan.way_in), out: carry(&plan.way_out), unknown: None })
}

/// The numbers of the points in the order of their distances from a place.
fn nearest_first(points: &[Vec3], place: Vec3) -> Vec<usize> {
    let away_m = |&point: &usize| norm(sub(points[point], place));
    let mut order: Vec<usize> = (0..points.len()).collect();
    order.sort_by(|a, b| away_m(a).total_cmp(&away_m(b)));
    order
}

/// A way that the ship goes by, point after point.
struct Way<'a> {
    points: &'a [Vec3],
    /// Ships have flown straight from each point to the next. The game does not find its way between walls.
    is_flown: bool,
    next: Option<usize>,
}

impl<'a> Way<'a> {
    fn new(points: &'a [Vec3], ways: &Ways) -> Self {
        Self { points, is_flown: ways.unknown.is_none(), next: None }
    }

    /// Flies to the next point, and returns false when there is none. A ship that starts in the middle goes
    /// to the end of the leg that it is on. When it is on none, it tries one point after the other, the
    /// nearest first, because a deck can stand in between.
    async fn go_on(&mut self, client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<bool> {
        let tries = match self.next {
            Some(next) => (next..self.points.len()).take(1).collect(),
            None => self.starts(client).await?,
        };
        let Some(&first) = tries.first() else {
            return Ok(false);
        };
        let mut reached = None;
        for point in tries.into_iter().filter(|_| self.is_flown) {
            if fly_on(client, self.points[point], ctx).await? {
                reached = Some(point);
                break;
            }
        }
        if reached.is_none() {
            fly_by(client, self.points[first], POINT_GAP_M, ctx).await?;
        }
        self.next = Some(reached.unwrap_or(first) + 1);
        Ok(true)
    }

    async fn starts(&self, client: &mut impl GhostClient) -> Result<Vec<usize>> {
        let ship = client.call("get_ship_state", json!({})).await?;
        let here = parse_vec3(&ship["position"]).context("ship position unavailable")?;
        let is_on = |leg: &[Vec3]| point_to_segment_distance(here, leg[0], leg[1]) <= MISSED_M;
        let on_leg = self.points.windows(2).rposition(is_on);
        Ok(on_leg.map_or_else(|| nearest_first(self.points, here), |leg| vec![leg + 1]))
    }
}

/// What the ship has, fitted or in its hold, of what it takes to fly on.
struct Kit {
    thruster: bool,
    leap: bool,
    boosters: usize,
}

impl Kit {
    async fn of(client: &mut impl GhostClient) -> Result<Self> {
        let fitted = modules(client).await?;
        let hold = client.call("list_cargo", json!({})).await?;
        let count = |name: &str| {
            let held = hold["items"].as_array().into_iter().flatten().filter(|item| item["type_name"] == name);
            let held: u64 = held.map(|item| item["quantity"].as_u64().unwrap_or(1)).sum();
            fitted.iter().filter(|module| module["type_name"] == name).count() + held as usize
        };
        let thruster = fitted.iter().any(|module| module["type_name"] == "Thruster");
        Ok(Self { thruster, leap: count(LEAP) > 0, boosters: count(BOOSTER) })
    }

    fn is_full(&self) -> bool {
        self.lacks().is_none() && self.boosters >= BOOSTERS
    }

    fn lacks(&self) -> Option<&'static str> {
        let has = [(self.thruster, "Thruster"), (self.leap, LEAP), (self.boosters > 0, BOOSTER)];
        has.into_iter().find(|(has, _)| !has).map(|(_, name)| name)
    }
}

/// Merges with Assemblies of the Keeper and empties containers until the ship has what it needs.
async fn outfit(client: &mut impl GhostClient, ways: &Ways, ctx: &mut ExecContext<'_>) -> Result<()> {
    let poll = ctx.options.poll_interval;
    let mut way_in = Way::new(&ways.into, ways);
    let mut tried = HashSet::new();
    let mut refused = String::new();
    loop {
        let mut kit = Kit::of(client).await?;
        if kit.thruster && !kit.is_full() {
            empty_containers(client, ctx).await?;
            // New cargo shows some seconds late.
            let mut patience = Patience::new(5, poll);
            while !kit.is_full() && patience.wait(client, &[], LOOK.min(poll)).await {
                ctx.look(client, "waiting for new cargo").await?;
                kit = Kit::of(client).await?;
            }
        }
        let Some(lacking) = kit.lacks() else {
            return Ok(());
        };
        let assembly = match tried.len() {
            ASSEMBLIES => None,
            _ => next_assembly(client, &mut way_in, &tried, ctx).await?,
        };
        let Some(assembly) = assembly else {
            let unknown = ways.unknown.iter().map(|why| format!("; {why}"));
            bail!(
                "no {lacking} for the way out: tried {} of the Keeper's Assemblies{refused}{}",
                tried.len(),
                unknown.collect::<String>()
            );
        };
        let merged = merge(client, &assembly, ctx).await?;
        note(ctx, "merge", json!({"assembly": assembly, "refused": merged.as_ref().err()}));
        if let Err(why) = merged {
            refused = format!("; {why}");
        }
        tried.insert(assembly);
    }
}

/// The nearest of the Keeper's Assemblies that has not been tried. Decks hide them, so the ship flies on
/// by the points of the way in until it sees one.
async fn next_assembly(
    client: &mut impl GhostClient,
    way_in: &mut Way<'_>,
    tried: &HashSet<String>,
    ctx: &mut ExecContext<'_>,
) -> Result<Option<String>> {
    loop {
        let assemblies = nearby(client, "Assembly", SIGHT_M).await?;
        let of_keeper = assemblies.iter().filter(|object| object["owner_name"] == "Keeper");
        if let Some(next) = of_keeper.filter_map(ball_id).find(|id| !tried.contains(id)) {
            return Ok(Some(next));
        }
        if !way_in.go_on(client, ctx).await? {
            return Ok(None);
        }
    }
}

/// Merges the ship with an Assembly, and returns once its modules work or why it cannot be.
async fn merge(
    client: &mut impl GhostClient,
    assembly: &str,
    ctx: &mut ExecContext<'_>,
) -> Result<Docking> {
    fly_near(client, assembly, BESIDE_M, ctx).await?;
    if let Err(why) = dock_at(client, assembly, ctx).await? {
        return Ok(Err(why));
    }
    let preview = client.call("get_merge_preview", json!({})).await?;
    if preview["mergeable"] != true {
        undock(client, ctx.options).await?;
        return Ok(Err(preview["refusal_text"].as_str().unwrap_or("the game does not merge them").into()));
    }
    let merged = client.call("merge_section", json!({})).await?;
    // They came online within 72 s, but one that is off for good stays off.
    let count = merged["modules"].as_u64().unwrap_or(0) as usize;
    let work = |all: &[Value]| {
        all.len() >= count && all.iter().any(|m| m["type_name"] == "Thruster" && m["online"] == true)
    };
    modules_when(client, 60, work, ctx).await?.context("the merged modules did not come online")?;
    Ok(Ok(()))
}

/// Takes what is in the containers in sight, except in those it went to before.
async fn empty_containers(client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<()> {
    for container in nearby(client, "Cargo Container", SIGHT_M).await? {
        let Some(id) = ball_id(&container).filter(|id| ctx.emptied_containers.insert(id.clone())) else {
            continue;
        };
        if container["distance"].as_f64().is_some_and(|away_m| away_m > LOOT_REACH_M) {
            fly_near(client, &id, 1_000.0, ctx).await?;
        }
        let looted = client.call("loot", json!({"ball_id": id})).await;
        note(ctx, "loot", looted.unwrap_or_else(|err| json!(err.to_string())));
    }
    Ok(())
}

async fn fit_leap(client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<()> {
    let fitted = |all: &[Value]| all.iter().any(|module| module["type_name"] == LEAP);
    if fitted(&modules(client).await?) {
        return Ok(());
    }
    let item = find_cargo_item(client, LEAP).await?.context("the Leap is gone from the hold")?;
    fit_inside(client, &item).await?.context("there is no place for a Leap inside the ship")?;
    modules_when(client, 15, fitted, ctx).await?.context("the Leap does not show as fitted")?;
    Ok(())
}

/// Fits boosters until there are enough, and returns how many work. The game keeps those off that do not
/// push the way the Thrusters do, and which side of the ship that is depends on its first section.
async fn fit_boosters(client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<usize> {
    for module in modules(client).await? {
        if module["type_name"] == BOOSTER && is_misaligned(&module) {
            take_off(client, &module["module_id"], ctx).await?;
        }
    }
    let fitted = modules(client).await?;
    let mut working = fitted.iter().filter(|m| m["type_name"] == BOOSTER && m["online"] == true).count();
    let thruster = fitted.iter().find(|module| module["type_name"] == "Thruster");
    let mut sides: VecDeque<&str> = ["up", "down", "x-", "x+", "y-", "y+"].into();
    if let Some(side) = thruster.and_then(|module| module["placement"]["facing"].as_str()) {
        sides.retain(|other| *other != side);
        sides.push_front(side);
    }
    while working < BOOSTERS
        && let Some(side) = sides.front()
        && let Some(item) = find_cargo_item(client, BOOSTER).await?
    {
        if fit_booster(client, &item, side, ctx).await? {
            working += 1;
        } else {
            sides.pop_front();
        }
    }
    if working == 0 {
        bail!("no Leap Booster works on any side of the ship");
    }
    Ok(working)
}

/// Fits a booster on a side of the ship. False when it does not work there, and is in the hold again.
async fn fit_booster(
    client: &mut impl GhostClient,
    item: &Value,
    side: &str,
    ctx: &mut ExecContext<'_>,
) -> Result<bool> {
    let before = modules(client).await?;
    if fit_outside(client, item, Some(side)).await?.is_none() {
        return Ok(false);
    }
    // One from a stack gets an id of its own.
    let is_new = |id: &Value| before.iter().all(|module| module["module_id"] != *id);
    let new = |all: &[Value]| all.iter().map(|module| module["module_id"].clone()).find(is_new);
    let fitted = modules_when(client, 15, |all| new(all).is_some(), ctx).await?;
    let id = fitted.and_then(|all| new(&all)).context("the Leap Booster does not show as fitted")?;

    let is_it = |module: &&Value| module["module_id"] == id;
    let decided = |all: &[Value]| {
        all.iter().find(is_it).is_some_and(|module| module["online"] == true || is_misaligned(module))
    };
    // It comes online by itself, and this helps one that does not.
    let _ = client.call("set_module_online", json!({"module_id": id, "online": true})).await;
    let works = modules_when(client, 8, decided, ctx).await?;
    if works.is_some_and(|all| all.iter().find(is_it).is_some_and(|module| module["online"] == true)) {
        return Ok(true);
    }
    note(ctx, "booster_off", json!({"side": side}));
    take_off(client, &id, ctx).await?;
    Ok(false)
}

fn is_misaligned(module: &Value) -> bool {
    let reason = module["offline_reason"].as_str().unwrap_or_default();
    module["online"] != true && reason.to_ascii_lowercase().contains("misaligned")
}

async fn take_off(client: &mut impl GhostClient, id: &Value, ctx: &mut ExecContext<'_>) -> Result<()> {
    client.call("uninstall_module", json!({"module_id": id})).await?;
    let gone = |all: &[Value]| all.iter().all(|module| module["module_id"] != *id);
    modules_when(client, 15, gone, ctx).await?.context("a module did not come off the ship")?;
    Ok(())
}

/// The modules of the ship once they are as `wanted`, or `None` when they are not after `polls` pauses.
async fn modules_when(
    client: &mut impl GhostClient,
    polls: usize,
    wanted: impl Fn(&[Value]) -> bool,
    ctx: &mut ExecContext<'_>,
) -> Result<Option<Vec<Value>>> {
    let poll = ctx.options.poll_interval;
    let mut patience = Patience::new(polls, poll);
    loop {
        ctx.look(client, "waiting for a module").await?;
        let all = modules(client).await?;
        if wanted(&all) {
            return Ok(Some(all));
        }
        if !patience.wait(client, &[], LOOK.min(poll)).await {
            return Ok(None);
        }
    }
}

/// Fills up at a Fueling Dock when more than half of the fuel is missing. Decks stand between the docks and
/// the Assemblies, so the ship goes by the way out as far as its point nearest to the dock. A structure can
/// block the way in to one, so the ship tries all that are marked, or all in sight when none is.
async fn refuel(client: &mut impl GhostClient, ways: &Ways, ctx: &mut ExecContext<'_>) -> Result<Value> {
    let vitals = client.call("get_vitals", json!({})).await?;
    let (fuel, room) = (vitals["fuel"].as_f64(), vitals["fuel_capacity"].as_f64());
    if fuel.zip(room).is_some_and(|(fuel, room)| fuel > room / 2.0) {
        return Ok(json!({"fuel": fuel, "fuel_capacity": room}));
    }
    let mut docks = marked(client, "Fueling Dock").await?;
    if docks.is_empty() {
        docks.extend(nearby(client, "Fueling Dock", SIGHT_M).await?.iter().filter_map(ball_id));
    }
    let mut refused = json!("no Fueling Dock in sight");
    for dock in docks {
        let order = place_of(client, &dock).await?.map(|place| nearest_first(&ways.out, place));
        if let Some(&beside) = order.unwrap_or_default().first() {
            let mut way = Way::new(&ways.out[..=beside], ways);
            while way.go_on(client, ctx).await? {}
        }
        fly_near(client, &dock, BESIDE_M, ctx).await?;
        if let Err(why) = dock_at(client, &dock, ctx).await? {
            refused = json!(why);
            continue;
        }
        // This waits up to 25 s for the ship to settle in the berth.
        let mut filled = client.call("refuel_at_dock", json!({})).await;
        if filled.as_ref().is_err_and(|why| why.to_string().contains("not_settled")) {
            filled = client.call("refuel_at_dock", json!({})).await;
        }
        undock(client, ctx.options).await?;
        match filled {
            Ok(fuel) => return Ok(fuel),
            Err(why) => refused = json!(why.to_string()),
        }
    }
    Ok(json!({"fuel": fuel, "fuel_capacity": room, "refused": refused}))
}

/// Flies out by the points of the plan, or by the beacons that the tutorial marks one after another.
async fn leave(client: &mut impl GhostClient, ways: &Ways, ctx: &mut ExecContext<'_>) -> Result<()> {
    let mut way = Way::new(&ways.out, ways);
    while way.go_on(client, ctx).await? {}
    let Some(why) = &ways.unknown else {
        return Ok(());
    };
    let poll = ctx.options.poll_interval;
    let mut patience = Patience::new(0, poll);
    let mut reached = Vec::new();
    loop {
        let beacons = marked(client, "Invisible Locator Beacon").await?;
        if let Some(next) = beacons.iter().find(|id| !reached.contains(*id)) {
            fly_near(client, next, POINT_GAP_M, ctx).await?;
            ensure_arrived(client).await?;
            reached.push(next.clone());
            // Its marker goes out some seconds after the ship has come to it, and then the next one shows.
            patience = Patience::new(5, poll);
        } else if !patience.wait(client, &[], LOOK.min(poll)).await {
            break;
        } else {
            ctx.look(client, "looking for the next marker").await?;
        }
    }
    if reached.is_empty() {
        bail!("no way out is known: {why}, and no beacon is marked");
    }
    Ok(())
}

fn ball_id(object: &Value) -> Option<String> {
    object["ball_id"].as_str().map(str::to_owned)
}

/// The objects of a type around the ship, nearest first.
async fn nearby(client: &mut impl GhostClient, type_name: &str, reach_m: f64) -> Result<Vec<Value>> {
    // The pipes and decks of a creche would fill the list.
    let around = json!({"distance": reach_m, "skip_category_ids": [2]});
    let listed = client.call("list_nearby", around).await?;
    let objects = listed["objects"].as_array().into_iter().flatten();
    let mut found: Vec<Value> = objects.filter(|object| object["type_name"] == type_name).cloned().collect();
    let away_m = |object: &Value| object["distance"].as_f64().unwrap_or(f64::MAX);
    found.sort_by(|a, b| away_m(a).total_cmp(&away_m(b)));
    Ok(found)
}

/// Ids of the objects of a type that the tutorial marks and the ship sees.
async fn marked(client: &mut impl GhostClient, type_name: &str) -> Result<Vec<String>> {
    let listed = client.call("list_markers", json!({})).await?;
    let markers = listed["markers"].as_array().into_iter().flatten();
    Ok(markers.filter(|marker| marker["type_name"] == type_name).filter_map(ball_id).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::creche_game::{CrecheGame, Dock, Find, Outfit};
    use crate::exec::leap_game::LeapGame;
    use crate::overlay::HullBox;
    use crate::runner::{RunOptions, execute_step_with_guard_resume};
    use crate::step::Step;
    use std::collections::BTreeMap;

    const WAY_IN: [Vec3; 2] = [[0.0, 0.0, 800.0], [2_500.0, 0.0, 800.0]];
    const WAY_OUT: [Vec3; 3] = [[2_500.0, -300.0, 800.0], [2_500.0, -1_200.0, 800.0], [15_000.0, -1_200.0, 800.0]];
    const HULL: [(usize, Vec3); 3] =
        [(2, [0.0, 0.0, 0.0]), (5, [1_200.0, 0.0, 0.0]), (9, [300.0, 900.0, 200.0])];
    const BAY: Vec3 = [3_500.0, 0.0, 800.0];

    /// A place of the plan in the creche around the ship, which is turned and stands elsewhere.
    fn there([x, y, z]: Vec3) -> Vec3 {
        [500_000.0 + z, x, y]
    }

    /// The deck between the bay and the Fueling Docks, which only a shaft of the way out goes through.
    fn deck([_, _, from_y]: Vec3, [_, x, y]: Vec3) -> bool {
        (from_y > -500.0) != (y > -500.0) && (x - 2_500.0).abs() > 200.0
    }

    fn options() -> RunOptions {
        let plan = CrechePlan {
            hull: HULL.map(|(number, centre)| HullBox { number, centre }),
            way_in: WAY_IN.to_vec(),
            way_out: WAY_OUT.to_vec(),
        };
        RunOptions { creches: BTreeMap::from([("Old Hull".into(), plan)]), ..RunOptions::default() }
    }

    fn assembly(id: &'static str, owner: &'static str, at: Vec3, cargo: Vec<(&'static str, u64)>) -> Find {
        let outside = vec![("Thruster", "y-"), ("Thruster", "y-"), ("Capacitor", "up")];
        Find { id, owner, place: there(at), cargo, outside }
    }

    /// A new ship at the start of the way in, with fuel for the way to an Assembly.
    fn wakes_up(finds: Vec<Find>) -> CrecheGame {
        let dock = |id, place, lane, closes| Dock { id, place, lane, ready: [1, 1], closes, hold: Vec::new() };
        let mut docks: Vec<Dock> = finds.iter().map(|f| dock(f.id, f.place, "connect", |_| true)).collect();
        docks.push(dock("fuel-1", there([2_400.0, -1_000.0, 800.0]), "quay", |_| false));
        docks.push(dock("fuel-2", there([2_900.0, -1_000.0, 800.0]), "quay", |_| true));
        let mut ship = LeapGame::new(there([0.0; 3]), there(WAY_IN[0]), 0.0);
        (ship.fuel_kg, ship.wall) = (491.0, deck);
        for command in [
            "set_ship_power", "merge_section", "get_merge_preview", "list_markers", "list_fit_spots",
            "install_module", "list_exterior_spots", "install_exterior_module", "uninstall_module",
            "set_module_online", "refuel_at_dock",
        ] {
            ship.mock.set_default(command, Value::Null);
        }
        let mut game = CrecheGame::new(ship, docks);
        let mut outfit = Outfit::new(finds);
        outfit.hull = (0..12).map(|n| there([40.0 * f64::from(n), 70.0, 10.0])).collect();
        for (number, place) in HULL {
            outfit.hull[number] = there(place);
        }
        outfit.fuel_docks = vec!["fuel-1", "fuel-2"];
        game.outfit = Some(outfit);
        game
    }

    async fn exit(game: &mut CrecheGame, options: &RunOptions) -> Result<Value> {
        execute_creche_exit(game, &mut ExecContext::new(0.0, options)).await
    }

    /// Whether the ship has come to the end, where a beacon of 16 m can stand.
    fn is_out(game: &CrecheGame) -> bool {
        norm(sub(game.ship.position, there(WAY_OUT[2]))) <= 125.0
    }

    /// How many Thrusters, Leaps and boosters work.
    fn working(game: &CrecheGame) -> (usize, usize, usize) {
        let works = game.outfit.as_ref().unwrap().working(game.ship.time_s);
        let count = |kind: &str| works.iter().filter(|module| module.0 == kind).count();
        (count("Thruster"), count(LEAP), count(BOOSTER))
    }

    #[tokio::test(start_paused = true)]
    async fn a_new_ship_finds_an_assembly_and_leaves_with_a_leap_and_fuel() {
        let mut game = wakes_up(vec![
            assembly("somebody", "Unknown", [2_600.0, 0.0, 800.0], vec![]),
            assembly("keeper", "Keeper", BAY, vec![("Leap Booster", 2), ("Leap", 1)]),
        ]);
        let out = exit(&mut game, &options()).await.unwrap();
        assert_eq!(out, json!({"boosters": 2, "fuel": {"fuel": 982.0, "fuel_capacity": 1_498.0}}));
        assert!(is_out(&game), "ended {:?}", game.ship.position);

        let flown: Vec<Vec3> = game.ship.flown_from.iter().map(|leg| leg.1).collect();
        for point in WAY_IN.iter().chain(&WAY_OUT[..2]) {
            let off_m = flown.iter().map(|at| norm(sub(*at, there(*point)))).fold(f64::MAX, f64::min);
            assert!(off_m <= 18.0, "turned {off_m} m from {point:?}");
        }
        assert_eq!(flown.len(), 16, "{flown:.0?}");
        assert_eq!(working(&game), (2, 1, 2));
        let outfit = game.outfit.unwrap();
        assert_eq!((outfit.merged, outfit.sides_tried.join(" ")), (vec!["keeper"], "y- y-".into()));
    }

    #[tokio::test(start_paused = true)]
    async fn a_second_run_undocks_and_flies_the_rest_of_the_way() {
        let mut game = wakes_up(vec![assembly("keeper", "Keeper", BAY, vec![])]);
        let outfit = game.outfit.as_mut().unwrap();
        for (kind, side) in [("Thruster", "y-"), (LEAP, ""), (BOOSTER, "y-"), (BOOSTER, "y-")] {
            outfit.fit(kind, side, 0.0, 0.0);
        }
        (game.ship.position, game.ship.fuel_kg) = (there([2_900.0, -900.0, 800.0]), 982.0);
        game.call("dock", json!({"ball_id": "fuel-2"})).await.unwrap();
        game.ship.pass(25.0).await;
        assert_eq!(game.call("get_dock_status", json!({})).await.unwrap()["docked"], true);
        exit(&mut game, &options()).await.unwrap();
        assert!(is_out(&game) && !game.is_docked());
        // By the foot of the shaft, which is nearest.
        assert_eq!((game.ship.flown_from.len(), game.asked.len()), (2, 1));
        assert!(game.outfit.unwrap().merged.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_joins_the_way_where_it_can() {
        let options = options();
        let ways = Ways { out: WAY_OUT.map(there).to_vec(), ..Ways::default() };
        for (from, flights) in [
            // In the bay, above the end of the way, which is the nearest point but below the deck.
            ([14_000.0, 0.0, 800.0], 4),
            ([3_000.0, 0.0, 800.0], 3),
            // On its way down the shaft, and out of it.
            ([2_540.0, -400.0, 800.0], 2),
            (WAY_OUT[1], 1),
            ([4_000.0, -1_200.0, 840.0], 1),
        ] {
            let mut game = wakes_up(Vec::new());
            game.ship.position = there(from);
            let mut way = Way::new(&ways.out, &ways);
            while way.go_on(&mut game, &mut ExecContext::new(0.0, &options)).await.unwrap() {}
            assert!(is_out(&game) && !game.ship.goes_around, "from {from:?}");
            assert_eq!(game.ship.flown_from.len(), flights, "from {from:?}");
        }
        // Between walls on all sides it tries every point, and then lets the game steer.
        let mut game = wakes_up(Vec::new());
        game.ship.wall = |from, to| from != to;
        let mut ctx = ExecContext::new(0.0, &options);
        let failed = Way::new(&ways.out, &ways).go_on(&mut game, &mut ctx).await.unwrap_err();
        assert_eq!(failed.to_string(), "the flight ended short: blocked: something is in the way");
        assert_eq!((game.ship.flown_from.len(), game.ship.goes_around), (4, true));
    }

    #[tokio::test(start_paused = true)]
    async fn what_the_first_assembly_lacks_comes_from_containers_and_the_next_one() {
        let container = |id, at, cargo| Find { id, owner: "Unknown", place: there(at), cargo, outside: vec![] };
        for (in_container, merged) in [(vec![(LEAP, 1), (BOOSTER, 3)], 1), (vec![("Docking Clamp", 1)], 2)] {
            let mut game = wakes_up(vec![
                assembly("first", "Keeper", BAY, vec![]),
                assembly("second", "Keeper", [4_500.0, 0.0, 800.0], vec![(LEAP, 2), (BOOSTER, 1)]),
                container("box", [1_000.0, 300.0, 800.0], in_container),
            ]);
            exit(&mut game, &options()).await.unwrap();
            assert!(is_out(&game));
            assert_eq!(working(&game), (2 * merged, 1, 3 - merged));
            let outfit = game.outfit.unwrap();
            assert_eq!((outfit.merged.len(), outfit.looted), (merged, vec!["box"]));
        }
        let mut game = wakes_up(vec![assembly("first", "Keeper", BAY, vec![])]);
        let err = exit(&mut game, &options()).await.unwrap_err().to_string();
        assert_eq!(err, "no Leap for the way out: tried 1 of the Keeper's Assemblies");
    }

    #[tokio::test(start_paused = true)]
    async fn a_booster_goes_to_a_side_where_it_works() {
        for (aft, tried) in [("y-", "y- y-"), ("x+", "y- up down x- x+ x+")] {
            let mut keeper = assembly("keeper", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 1)]);
            keeper.outside.push((BOOSTER, "up"));
            let mut game = wakes_up(vec![keeper]);
            game.outfit.as_mut().unwrap().aft = aft;
            exit(&mut game, &options()).await.unwrap();
            assert_eq!(working(&game), (2, 1, 2), "aft is {aft}");
            assert_eq!(game.outfit.unwrap().sides_tried.join(" "), tried);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn without_a_plan_the_ship_goes_by_what_the_tutorial_marks() {
        let mut other_hull = options();
        other_hull.creches.get_mut("Old Hull").unwrap().hull[1].centre[0] += 20.0;
        let blocked = "the flight ended short: blocked: something is in the way";
        let unknown = |why| format!("no way out is known: {why}, and no beacon is marked");
        let (no_way, other) = ("the overlay has no way through Old Hull", "the hull of Old Hull is not the one in the overlay");
        for (options, marked, fails) in [
            (RunOptions::default(), &WAY_OUT[..], None),
            (RunOptions::default(), &WAY_OUT[2..], Some(blocked.into())),
            (RunOptions::default(), &[], Some(unknown(no_way))),
            (other_hull, &[], Some(unknown(other))),
        ] {
            let mut game = wakes_up(vec![assembly("keeper", "Keeper", BAY, vec![(BOOSTER, 2), (LEAP, 1)])]);
            let mut beacons = vec![there(WAY_IN[1])];
            beacons.extend(marked.iter().copied().map(there));
            let ids = ["beacon-1", "beacon-2", "beacon-3", "beacon-4"][..beacons.len()].iter().rev();
            game.ship.others.extend(ids.zip(&beacons).map(|(id, place)| (*id, *place, 16.0)));
            game.outfit.as_mut().unwrap().beacons = beacons;
            let out = exit(&mut game, &options).await;
            assert_eq!(working(&game), (2, 1, 2));
            assert_eq!(is_out(&game), fails.is_none(), "{out:?}");
            assert_eq!(out.map_err(|err| err.to_string()).err(), fails);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn other_ships_in_the_creche_do_not_hold_up_a_ship_that_has_its_leap() {
        let mut game = wakes_up(vec![assembly("keeper", "Keeper", BAY, vec![(BOOSTER, 2), (LEAP, 1)])]);
        game.ship.players = vec![("Newcomer", there([3_000.0, -700.0, 800.0]), [0.0; 3])];
        let (options, mut hull_damage) = (options(), 0.0);
        let step = Step::CrecheExit {};
        let run = execute_step_with_guard_resume(&mut game, 0, &step, &mut hull_damage, &options);
        Box::pin(run).await.unwrap();
        assert!(is_out(&game));
    }
}
