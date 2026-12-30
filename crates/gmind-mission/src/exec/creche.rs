//! The way out of a creche, where a pilot wakes up after a death in a ship that has little more than power.
//!
//! An Assembly of the Keeper brings a Thruster and fuel bays, and with it or in containers around come a
//! Leap and its boosters. The ship merges with it, fits them, takes on fuel and flies out. The step skips
//! what is done already, so that it can run again after a failure.

use crate::exec::ExecContext;
use crate::exec::dock::{BESIDE_M, Docking, dock_at, docked, undock};
use crate::exec::fit::{
    LEAP_BOOSTER as BOOSTER, LEAP_TWIN_BOOSTER as TWIN_BOOSTER, SectionFacing, fit_inside,
    install_exterior_aligned, is_aft_facing_refusal, is_exterior_ceiling_error, is_held_back_aft,
    modules,
};
use crate::exec::nav::ensure_arrived;
use crate::exec::pace::Patience;
use crate::exec::route::{
    Flight, MISSED_M, derive_exit_point, fly_by, fly_near, fly_on, fly_planned, place_of,
    surroundings_enclosing,
};
use crate::fuel::tank_fuel_kg;
use crate::overlay::{CrechePlan, HullBox};
use crate::resolve::{find_cargo_item, parse_vec3};
use anyhow::{Context, Result, bail};
use ghost_world::safety_filter::point_to_segment_distance;
use ghost_world::shapes::{
    Vec3, add, cross, dot, norm, normalize, parse_collision_shapes_world, scale, sub,
};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::time::Duration;
use tokio::time::Instant;

const LEAP: &str = "Leap";
/// One is enough for the Leap to work, and two take it to its usual speed.
const BOOSTERS: usize = 2;
/// How many of the Keeper's Assemblies to try. One brought no Leap where the next one brought two.
const ASSEMBLIES: usize = 3;
/// Time budget for outfitting before leaving under sublight (default vs `take_all`).
const OUTFIT_TIMEOUT: Duration = Duration::from_secs(300);
const OUTFIT_TIMEOUT_TAKE_ALL: Duration = Duration::from_secs(600);
const SIGHT_M: f64 = 30_000.0;
const LOOT_REACH_M: f64 = 2_300.0;
const POINT_GAP_M: f64 = 100.0;
/// The distances between the boxes of a hull are the same in every copy, but the game rounds their places
/// to whole metres.
const SAME_HULL_M: f64 = 5.0;
/// No event tells of a module, of cargo or of a marker.
const LOOK: Duration = Duration::from_secs(1);

/// What to do about something that the ship did not find.
const BY_HAND: &str = "Get it by hand, from a merge with another Assembly or out of a Cargo Container, and fly this step \
    again: it goes on from there";

/// The ways through the creches that ships have flown. One in the overlay goes before it.
fn known_way(creche: &str) -> Option<CrechePlan> {
    let (hull, way_in, way_out): (_, &[Vec3], &[Vec3]) = match creche {
        "Creche 01" => (
            [
                (58, [732.636, 469.672, 1_136.161]),
                (120, [-513.364, -1_319.328, 198.161]),
                (356, [-62.364, 370.672, -1_302.839]),
            ],
            // Out of the pocket where a new ship stands, and along the corridor to the bay with the Assemblies.
            &[[-497.0, -534.0, 89.0], [-1_503.0, -252.0, 144.0], [-2_553.0, -20.0, 234.0], [-5_547.0, -46.0, 319.0]],
            // Down from the bay, through the exit shaft, and straight out into the open.
            &[
                [-5_300.0, 80.0, 248.0],
                [-6_020.0, -2_257.0, 241.0],
                [-6_380.0, -2_330.0, 438.0],
                [-7_540.0, -2_271.0, 637.0],
                [-8_950.0, -2_300.0, 990.0],
                [-18_285.0, -2_161.0, 3_072.0],
            ],
        ),
        _ => return None,
    };
    let hull = hull.map(|(number, centre)| HullBox { number, centre });
    Some(CrechePlan { hull, way_in: way_in.to_vec(), way_out: way_out.to_vec() })
}

#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
struct CrecheProgress {
    #[serde(default)]
    outfitted: bool,
    #[serde(default)]
    has_leap: bool,
    #[serde(default)]
    leaps_fitted: usize,
    #[serde(default)]
    leaps_in_cargo: usize,
    #[serde(default)]
    boosters: usize,
    #[serde(default)]
    boosters_in_cargo: usize,
    #[serde(default)]
    fuel: Value,
    #[serde(default)]
    outfit_note: Option<String>,
}

/// Executes `Step::CrecheExit`.
pub async fn execute_creche_exit(
    client: &mut impl GhostClient,
    outfit_enabled: bool,
    require_leap: bool,
    take_all: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    note(
        ctx,
        "enter",
        json!({"outfit": outfit_enabled, "require_leap": require_leap, "take_all": take_all}),
        "Starting creche exit.",
    );
    ensure_ship_powered(client, ctx).await?;
    if docked(client).await {
        note(ctx, "undock", Value::Null, "Undocking from the berth.");
        undock(client, ctx.options).await?;
    }
    let ways = find_ways(client, ctx).await?;
    let known = match &ways.unknown {
        Some(why) if ways.derived_out.is_some() => {
            format!("Derived an exit point outside the structure from its collision hull, because {why}.")
        }
        Some(why) => format!("The ship goes by what the tutorial marks, because {why}."),
        None if ways.out.is_empty() => "No creche stands around the ship, so it goes by what is in sight.".into(),
        None => "The way through this creche is known.".into(),
    };
    note(
        ctx,
        "start",
        json!({
            "way_in": ways.into,
            "way_out": ways.out,
            "unknown": ways.unknown,
            "derived_exit": ways.derived_out,
        }),
        &known,
    );
    if !outfit_enabled {
        leave(client, &ways, POINT_GAP_M, false, ctx).await?;
        note(ctx, "out", json!({"sublight_exit": true, "outfit": false}), "The ship is out of the creche.");
        return Ok(json!({"boosters": 0, "fuel": Value::Null, "sublight_exit": true, "outfit": false}));
    }

    let saved: CrecheProgress = ctx.options.progress.get();
    let (has_leap, leaps_fitted, leaps_in_cargo, boosters, boosters_in_cargo, fuel, outfit_note) = if saved.outfitted {
        note(
            ctx,
            "resume_leave",
            json!({
                "has_leap": saved.has_leap,
                "leaps": saved.leaps_fitted,
                "boosters": saved.boosters,
            }),
            "Outfitting already completed; resuming exit flight.",
        );
        (
            saved.has_leap,
            saved.leaps_fitted,
            saved.leaps_in_cargo,
            saved.boosters,
            saved.boosters_in_cargo,
            saved.fuel,
            saved.outfit_note,
        )
    } else {
        let mut outfit_note = None;
        if let OutfitOutcome::Incomplete { lacking, reason } = outfit(client, &ways, take_all, ctx).await? {
            if require_leap {
                bail!("{reason}. {BY_HAND}");
            }
            note(
                ctx,
                "outfit_incomplete",
                json!({"lacking": lacking, "reason": reason}),
                &format!("Leaving under sublight without {lacking}: {reason}."),
            );
            outfit_note = Some(reason);
        }

        let kit_before_fit = Kit::of(client).await?;
        let leaps_fitted = if kit_before_fit.leap {
            fit_leaps(client, take_all, ctx).await?
        } else {
            0
        };
        let has_leap = leaps_fitted > 0;
        let boosters = if kit_before_fit.boosters > 0 || kit_before_fit.twin_boosters > 0 {
            fit_boosters(client, require_leap, take_all, ctx).await?
        } else {
            let mut excluded: Vec<SectionFacing> = Vec::new();
            let _ = ensure_aft_thrusters(client, take_all, &mut excluded, ctx).await?;
            if require_leap {
                bail!("no Leap Booster works on any side of the ship");
            }
            0
        };
        let kit_after = Kit::of(client).await?;
        if take_all {
            note(
                ctx,
                "fitted",
                json!({
                    "leaps": leaps_fitted,
                    "leaps_in_cargo": kit_after.leaps_in_cargo,
                    "boosters": boosters,
                    "boosters_in_cargo": kit_after.boosters_in_cargo,
                }),
                &format!(
                    "Fitted {leaps_fitted} Leap(s) and {boosters} booster(s) (carrying {} Leap(s) and {} booster(s) in cargo).",
                    kit_after.leaps_in_cargo, kit_after.boosters_in_cargo
                ),
            );
        } else if has_leap {
            note(
                ctx,
                "fitted",
                json!({"boosters": boosters}),
                &format!("The Leap and {boosters} of its boosters are fitted."),
            );
        } else if boosters > 0 {
            note(
                ctx,
                "fitted",
                json!({"boosters": boosters, "has_leap": false}),
                &format!("Fitted {boosters} of its boosters (no Leap aboard)."),
            );
        }

        let fuel = if has_leap {
            let fuel = refuel(client, &ways, ctx).await?;
            let [held_kg, room_kg] = ["fuel", "fuel_capacity"].map(|part| fuel[part].as_f64().unwrap_or_default());
            note(ctx, "fuel", fuel.clone(), &format!("The tank holds {held_kg:.0} of {room_kg:.0} kg."));
            fuel
        } else {
            Value::Null
        };
        ctx.options.progress.set(&CrecheProgress {
            outfitted: true,
            has_leap,
            leaps_fitted,
            leaps_in_cargo: kit_after.leaps_in_cargo,
            boosters,
            boosters_in_cargo: kit_after.boosters_in_cargo,
            fuel: fuel.clone(),
            outfit_note: outfit_note.clone(),
        });
        (
            has_leap,
            leaps_fitted,
            kit_after.leaps_in_cargo,
            boosters,
            kit_after.boosters_in_cargo,
            fuel,
            outfit_note,
        )
    };
    leave(client, &ways, POINT_GAP_M, has_leap, ctx).await?;
    note(ctx, "out", json!({"sublight_exit": !has_leap}), "The ship is out of the creche.");
    if take_all {
        Ok(json!({
            "leaps": leaps_fitted,
            "leaps_in_cargo": leaps_in_cargo,
            "boosters": boosters,
            "boosters_in_cargo": boosters_in_cargo,
            "fuel": fuel,
            "sublight_exit": !has_leap,
            "outfit_note": outfit_note,
        }))
    } else if !has_leap || outfit_note.is_some() {
        Ok(json!({
            "boosters": boosters,
            "fuel": fuel,
            "has_leap": has_leap,
            "sublight_exit": !has_leap,
            "outfit_note": outfit_note,
        }))
    } else {
        Ok(json!({"boosters": boosters, "fuel": fuel}))
    }
}

/// Powers on a freshly respawned hull and verifies that capacitor capacity comes up above 0 MJ
/// (retrying `set_ship_power` and bringing offline generator/command modules online if needed).
async fn ensure_ship_powered(client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<()> {
    const MAX_ATTEMPTS: usize = 5;
    let pause = ctx.options.poll_interval.min(Duration::from_secs(2));
    let mut last_cap: Option<f64> = None;
    for attempt in 0..MAX_ATTEMPTS {
        if attempt > 0 && !pause.is_zero() {
            #[allow(clippy::disallowed_methods)]
            tokio::time::sleep(pause).await;
        }
        let res = client.call("set_ship_power", json!({"on": true})).await;
        if let Err(err) = res {
            if attempt + 1 >= MAX_ATTEMPTS {
                return Err(err);
            }
            continue;
        }
        let vitals = client.call("get_vitals", json!({})).await.ok();
        let cap_max = vitals.as_ref().and_then(|v| {
            v["capacitor_capacity"]
                .as_f64()
                .or_else(|| v["capacitor_max"].as_f64())
                .or_else(|| v["capacitor"]["max"].as_f64())
        });
        last_cap = cap_max;
        if cap_max.is_none_or(|cap| cap > 0.0) {
            return Ok(());
        }
        if let Ok(mods) = client.call("list_modules", json!({})).await {
            for m in mods["modules"].as_array().into_iter().flatten() {
                let online = m["online"].as_bool().unwrap_or(true);
                let ty = m["type_name"]
                    .as_str()
                    .or_else(|| m["name"].as_str())
                    .unwrap_or("");
                let is_core = ty.contains("Generator")
                    || ty.contains("Reactor")
                    || ty.contains("Command Pod")
                    || ty.contains("Capacitor");
                if !online
                    && is_core
                    && let Some(mid) = m.get("module_id").filter(|v| !v.is_null())
                {
                    let _ = client
                        .call("set_module_online", json!({"module_id": mid, "online": true}))
                        .await;
                }
            }
        }
        note(
            ctx,
            "power_retry",
            json!({"attempt": attempt + 1, "capacitor_capacity": cap_max}),
            &format!(
                "Ship capacitor capacity still 0.0 MJ after set_ship_power (attempt {}/{MAX_ATTEMPTS}); retrying.",
                attempt + 1
            ),
        );
    }
    bail!(
        "ship remained unpowered after {MAX_ATTEMPTS} set_ship_power attempts (capacitor_capacity={:.1} MJ)",
        last_cap.unwrap_or(0.0)
    )
}

/// Executes `Step::Route { outside: true, .. }`: powers on / undocks if needed, finds or derives an
/// exit point outside the enclosing structure, and flies out under sublight without outfitting.
pub async fn execute_route_outside(
    client: &mut impl GhostClient,
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    note(
        ctx,
        "route_outside",
        json!({"gap_m": gap_m}),
        "Routing outside the enclosing structure.",
    );
    client.call("set_ship_power", json!({"on": true})).await?;
    if docked(client).await {
        note(ctx, "undock", Value::Null, "Undocking from the berth.");
        undock(client, ctx.options).await?;
    }
    let ways = find_ways(client, ctx).await?;
    if ways.out.is_empty() && ways.unknown.is_none() {
        note(
            ctx,
            "out",
            json!({"already_outside": true}),
            "No enclosing structure stands around the ship.",
        );
        return Ok(json!({"already_outside": true}));
    }
    let known = match &ways.unknown {
        Some(why) if ways.derived_out.is_some() => {
            format!("Derived an exit point outside the structure from its collision hull, because {why}.")
        }
        Some(why) => format!("The ship goes by what the tutorial marks, because {why}."),
        None => "The way out of this structure is known.".into(),
    };
    note(
        ctx,
        "start",
        json!({
            "way_out": ways.out,
            "unknown": ways.unknown,
            "derived_exit": ways.derived_out,
        }),
        &known,
    );
    let has_leap = modules(client)
        .await
        .is_ok_and(|mods| mods.iter().any(|m| m["type_name"] == LEAP && m["online"] == true));
    leave(client, &ways, gap_m, has_leap, ctx).await?;
    let exit_point = ways.out.last().copied();
    note(
        ctx,
        "out",
        json!({"exit_point": exit_point, "sublight_exit": !has_leap}),
        "The ship is out of the structure.",
    );
    Ok(json!({
        "exit_point": exit_point,
        "derived": ways.derived_out.is_some(),
        "sublight_exit": !has_leap,
    }))
}

/// Tells how far the step has come: the log in full, because the loop keeps no result of a step that fails, and whoever
/// watches in a `line`.
fn note(ctx: &ExecContext<'_>, stage: &str, detail: Value, line: &str) {
    ctx.options.log_decision("creche_exit", json!({"stage": stage, "detail": detail}));
    ctx.options.say(line);
}

/// The points of a [`CrechePlan`] in the creche around the ship.
#[derive(Default)]
struct Ways {
    into: Vec<Vec3>,
    out: Vec<Vec3>,
    /// Why a structure stands around the ship and there are no points.
    unknown: Option<String>,
    /// Fallback exit point derived from the enclosing hull's bounding geometry.
    derived_out: Option<Vec3>,
}

async fn find_ways(client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<Ways> {
    let Some((ship, around)) = surroundings_enclosing(client, ctx).await? else {
        return Ok(Ways::default());
    };
    let here = parse_vec3(&ship["position"]).context("ship position unavailable")?;
    let mut names = Vec::new();
    let mut enclosing_hulls = Vec::new();
    for sample in &around.samples {
        let Some(hull) = sample["objects"].get(0) else {
            continue;
        };
        // Ignore nearby large objects (e.g. Salvageable Wreckage in open space) whose bounding
        // sphere does not enclose the ship (`gap > 0`).
        let hull_id = ball_id(hull);
        let outside = hull_id.as_deref().is_some_and(|id| {
            around.objects.iter().any(|o| {
                ball_id(o).as_deref() == Some(id) && o["gap"].as_f64().is_some_and(|g| g > 0.0)
            })
        });
        if outside {
            continue;
        }
        let name = hull["type_name"].as_str().unwrap_or_default();
        // Enclosing Dungeon Decor is sampled for external detour hooks; keep its giant bounding
        // box out of creche plan matching and derived exit bounds.
        if name == "Dungeon Decor" {
            continue;
        }
        if let Ok(parsed) = parse_collision_shapes_world(sample, here) {
            enclosing_hulls.extend(parsed);
        }
        names.push(name);
        let Some(plan) = ctx.options.overlay.creches.get(name).cloned().or_else(|| known_way(name)) else { continue };
        let centre = |number: usize| parse_vec3(&hull["boxes"][number][0]).map(|c| add(here, c));
        return match place(&plan, centre) {
            Some(ways) => Ok(ways),
            None => {
                let derived = derive_exit_point(&enclosing_hulls, here);
                unknown_ways(
                    client,
                    format!("the hull of {name} is not the one that the known way is for"),
                    derived,
                )
                .await
            }
        };
    }
    if names.is_empty() {
        return Ok(Ways::default());
    }
    let derived = derive_exit_point(&enclosing_hulls, here);
    let why = format!("no way through {} is known", names.join(", "));
    unknown_ways(client, why, derived).await
}

/// Without a plan the tutorial's first marker is the best guess at where an Assembly might be in sight,
/// and `derived_out` (when the enclosing hull has collision geometry) gives a concrete point outside.
async fn unknown_ways(
    client: &mut impl GhostClient,
    why: String,
    derived_out: Option<Vec3>,
) -> Result<Ways> {
    let listed = client.call("list_markers", json!({})).await?;
    let marker = listed["markers"].as_array().into_iter().flatten().find_map(ball_id);
    let into = match marker {
        Some(id) => place_of(client, &id).await?.into_iter().collect(),
        None => Vec::new(),
    };
    Ok(Ways {
        into,
        out: derived_out.into_iter().collect(),
        unknown: Some(why),
        derived_out,
    })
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
    Some(Ways {
        into: carry(&plan.way_in),
        out: carry(&plan.way_out),
        unknown: None,
        derived_out: None,
    })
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
    gap_m: f64,
    next: Option<usize>,
}

impl<'a> Way<'a> {
    fn new(points: &'a [Vec3], ways: &Ways) -> Self {
        Self::with_gap(points, ways, POINT_GAP_M)
    }

    fn with_gap(points: &'a [Vec3], ways: &Ways, gap_m: f64) -> Self {
        Self { points, is_flown: ways.unknown.is_none(), gap_m, next: None }
    }

    /// Flies to the next point, and returns false when there is none. A ship that starts in the middle goes
    /// to the end of the leg that it is on. When it is on none, it tries one point after the other, the
    /// nearest first, because a deck can stand in between. When a detour hook is configured, it plans
    /// through `fly_by` first instead of flying straight with `fly_on` into walls or pipes.
    async fn go_on(&mut self, client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<bool> {
        let tries = match self.next {
            Some(next) => (next..self.points.len()).take(1).collect(),
            None => self.starts(client).await?,
        };
        let Some(&first) = tries.first() else {
            return Ok(false);
        };
        let mut reached = None;
        if ctx.options.detour_hook.is_none() {
            for point in tries.into_iter().filter(|_| self.is_flown) {
                if fly_on(client, self.points[point], ctx).await? {
                    reached = Some(point);
                    break;
                }
            }
        }
        if reached.is_none() {
            fly_by(client, self.points[first], self.gap_m, ctx).await?;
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
    twin_boosters: usize,
    leaps_in_cargo: usize,
    boosters_in_cargo: usize,
}

impl Kit {
    async fn of(client: &mut impl GhostClient) -> Result<Self> {
        let fitted = modules(client).await?;
        let hold = client.call("list_cargo", json!({})).await?;
        let held_count = |name: &str| -> usize {
            let held = hold["items"].as_array().into_iter().flatten().filter(|item| item["type_name"] == name);
            held.map(|item| item["quantity"].as_u64().unwrap_or(1)).sum::<u64>() as usize
        };
        let fitted_count = |name: &str| -> usize {
            fitted.iter().filter(|module| module["type_name"] == name).count()
        };
        let thruster = fitted_count("Thruster") > 0;
        let leaps_in_cargo = held_count(LEAP);
        let boosters_in_cargo = held_count(BOOSTER) + held_count(TWIN_BOOSTER);
        let boosters = fitted_count(BOOSTER) + held_count(BOOSTER);
        let twin_boosters = fitted_count(TWIN_BOOSTER) + held_count(TWIN_BOOSTER);
        Ok(Self {
            thruster,
            leap: fitted_count(LEAP) + leaps_in_cargo > 0,
            boosters,
            twin_boosters,
            leaps_in_cargo,
            boosters_in_cargo,
        })
    }

    fn is_full(&self) -> bool {
        self.lacks().is_none() && (self.boosters + self.twin_boosters) >= BOOSTERS
    }

    fn lacks(&self) -> Option<&'static str> {
        let has = [
            (self.thruster, "Thruster"),
            (self.leap, LEAP),
            (self.boosters + self.twin_boosters > 0, BOOSTER),
        ];
        has.into_iter().find(|(has, _)| !has).map(|(_, name)| name)
    }
}

enum OutfitOutcome {
    Complete,
    Incomplete { lacking: &'static str, reason: String },
}

/// Merges with Assemblies of the Keeper and empties containers until the ship has what it needs
/// (or until all reachable Assemblies and containers are collected when `take_all` is true).
async fn outfit(
    client: &mut impl GhostClient,
    ways: &Ways,
    take_all: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<OutfitOutcome> {
    let poll = ctx.options.poll_interval;
    let started = Instant::now();
    let deadline = if take_all { OUTFIT_TIMEOUT_TAKE_ALL } else { OUTFIT_TIMEOUT };
    let mut way_in = Way::new(&ways.into, ways);
    let mut tried = HashSet::new();
    let mut attempts = 0usize;
    let mut refused = String::new();
    let initial = Kit::of(client).await?;
    let outfit_line = if take_all {
        "Outfitting from all reachable Keeper Assemblies and Cargo Containers."
    } else if initial.is_full() {
        "The ship already has its drive kit."
    } else {
        "Checking Keeper Assemblies and Cargo Containers for a drive kit."
    };
    note(
        ctx,
        "outfit",
        json!({
            "thruster": initial.thruster,
            "leap": initial.leap,
            "boosters": initial.boosters + initial.twin_boosters,
            "take_all": take_all,
        }),
        outfit_line,
    );
    loop {
        let mut kit = Kit::of(client).await?;
        if (kit.thruster || take_all) && (take_all || !kit.is_full()) {
            let before_cargo = kit.leaps_in_cargo + kit.boosters_in_cargo;
            let looted_any = empty_containers(client, ctx).await?;
            // New cargo shows some seconds late.
            if looted_any || !take_all {
                let mut patience = Patience::new(5, poll);
                let mut settle_polls = 0usize;
                while ((!take_all && !kit.is_full()) || (take_all && looted_any && settle_polls < 3))
                    && patience.wait(client, &[], LOOK.min(poll)).await
                {
                    ctx.look(client, "waiting for new cargo").await?;
                    kit = Kit::of(client).await?;
                    settle_polls += 1;
                    if take_all && kit.leaps_in_cargo + kit.boosters_in_cargo > before_cargo {
                        break;
                    }
                }
            }
        }
        if take_all && kit.leap && kit.leaps_in_cargo > 0 {
            let fitted_now = modules(client).await.unwrap_or_default();
            let already_fitted = fitted_now.iter().any(|m| m["type_name"] == LEAP);
            if !already_fitted {
                let _ = fit_leaps(client, false, ctx).await;
                if kit.boosters > 0 || kit.twin_boosters > 0 {
                    let _ = fit_boosters(client, false, false, ctx).await;
                }
                kit = Kit::of(client).await?;
            }
        }
        let lacking = kit.lacks();
        if !take_all && lacking.is_none() {
            return Ok(OutfitOutcome::Complete);
        }
        let timed_out = started.elapsed() >= deadline;
        let assembly = if attempts >= ASSEMBLIES || tried.len() >= ASSEMBLIES * 4 || timed_out {
            None
        } else {
            let attempt = attempts + 1;
            let line = match lacking {
                Some(missing) => format!(
                    "The ship has no {missing} yet, so it looks for Keeper Assembly {attempt} of {ASSEMBLIES}."
                ),
                None => format!(
                    "Looking for Keeper Assembly {attempt} of {ASSEMBLIES} to collect more drives."
                ),
            };
            note(
                ctx,
                "assembly",
                json!({
                    "attempt": attempt,
                    "max_attempts": ASSEMBLIES,
                    "lacking": lacking,
                    "elapsed_s": started.elapsed().as_secs(),
                    "take_all": take_all,
                }),
                &line,
            );
            next_assembly(client, &mut way_in, &tried, started, deadline, ctx).await?
        };
        let Some(assembly) = assembly else {
            if let Some(missing) = lacking {
                let unknown: String = ways.unknown.iter().map(|why| format!("; {why}")).collect();
                let timeout_note = if timed_out {
                    format!("; outfit budget ({} s) elapsed", deadline.as_secs())
                } else {
                    String::new()
                };
                let reason = format!(
                    "no {missing} for the way out: tried {attempts} of the Keeper's Assemblies{refused}{unknown}{timeout_note}",
                );
                return Ok(OutfitOutcome::Incomplete { lacking: missing, reason });
            }
            return Ok(OutfitOutcome::Complete);
        };
        ctx.options.log_decision(
            "creche_exit",
            json!({
                "stage": "assembly_found",
                "detail": {
                    "attempt": attempts + 1,
                    "max_attempts": ASSEMBLIES,
                    "assembly": assembly,
                }
            }),
        );
        let merged = merge(client, &assembly, ctx).await?;
        let after = if merged.is_ok() { Kit::of(client).await.ok() } else { None };
        let non_countable = merged.as_ref().err().is_some_and(|why| {
            why.to_ascii_lowercase().contains("docking module") || is_exterior_ceiling_error(why)
        });
        let line = match (&merged, &after) {
            (Ok(()), Some(k)) if !k.leap => "The new modules are online (no Leap aboard yet).".into(),
            (Ok(()), _) => "The new modules are online.".into(),
            (Err(why), _) => format!("The ship did not merge with it: {why}."),
        };
        note(
            ctx,
            "merge",
            json!({
                "assembly": assembly,
                "refused": merged.as_ref().err(),
                "counted_attempt": !non_countable,
                "has_thruster": after.as_ref().map(|k| k.thruster),
                "has_leap": after.as_ref().map(|k| k.leap),
                "boosters": after.as_ref().map(|k| k.boosters + k.twin_boosters),
            }),
            &line,
        );
        if let Err(why) = merged {
            refused = format!("; {why}");
        }
        if !non_countable {
            attempts += 1;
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
    started: Instant,
    deadline: Duration,
    ctx: &mut ExecContext<'_>,
) -> Result<Option<String>> {
    loop {
        let assemblies = nearby(client, "Assembly", SIGHT_M).await?;
        let of_keeper = assemblies.iter().filter(|object| object["owner_name"] == "Keeper");
        if let Some(next) = of_keeper.filter_map(ball_id).find(|id| !tried.contains(id)) {
            return Ok(Some(next));
        }
        if started.elapsed() >= deadline {
            return Ok(None);
        }
        ctx.options.log_decision(
            "creche_exit",
            json!({"stage": "way_in", "detail": {"next_waypoint": way_in.next.unwrap_or(0)}}),
        );
        if !way_in.go_on(client, ctx).await? {
            return Ok(None);
        }
    }
}

fn is_exterior_ceiling_preview(preview: &Value) -> bool {
    preview["refusal_code"]
        .as_str()
        .is_some_and(|c| c.contains("MergeExteriorCeiling"))
        || preview["refusal_text"].as_str().is_some_and(|t| {
            let low = t.to_ascii_lowercase();
            low.contains("exterior") && low.contains("limit")
        })
}

/// Uninstalls up to `needed` offline exterior modules to make room below the exterior ceiling:
/// 1. Permanently misaligned `"must face backward"` modules first,
/// 2. Other offline non-propulsion exterior modules (spare clamps, headlights, etc.),
/// 3. Other offline propulsion exterior modules last (never touching online or interior modules).
async fn free_exterior_modules_for_merge(
    client: &mut impl GhostClient,
    needed: usize,
    ctx: &mut ExecContext<'_>,
) -> Result<usize> {
    if needed == 0 {
        return Ok(0);
    }
    let all = modules(client).await?;
    let mut candidates: Vec<(u8, Value)> = all
        .into_iter()
        .filter(|m| m["placement"]["facing"].as_str().is_some() && m["online"] != true)
        .map(|m| {
            let rank = if is_held_back_aft(&m) {
                0
            } else if matches!(
                m["type_name"].as_str(),
                Some("Thruster" | LEAP | BOOSTER | TWIN_BOOSTER)
            ) {
                2
            } else {
                1
            };
            (rank, m["module_id"].clone())
        })
        .collect();
    candidates.sort_by_key(|(rank, _)| *rank);

    let mut removed = 0usize;
    for (_, id) in candidates.into_iter().take(needed) {
        match take_off(client, &id, ctx).await {
            Ok(()) => removed += 1,
            Err(err)
                if err.is::<crate::exec::escape::Interrupted>()
                    || crate::exec::escape::stop_asked(ctx.options).is_some() =>
            {
                return Err(err);
            }
            Err(_) => break,
        }
    }
    Ok(removed)
}

/// Merges the ship with an Assembly, and returns once its modules work or why it cannot be.
async fn merge(
    client: &mut impl GhostClient,
    assembly: &str,
    ctx: &mut ExecContext<'_>,
) -> Result<Docking> {
    ctx.options.say("Flying to one of them.");
    if let Err(err) = fly_near(client, assembly, BESIDE_M, ctx).await {
        let why = format!("{err:#}");
        if err.is::<crate::exec::escape::Interrupted>()
            || why.contains("aborted while")
            || crate::exec::escape::stop_asked(ctx.options).is_some()
        {
            return Err(err);
        }
        return Ok(Err(format!("could not reach assembly: {why}")));
    }
    ctx.options.say("Docking with it.");
    if let Err(why) = dock_at(client, assembly, true, ctx).await? {
        return Ok(Err(why));
    }
    ctx.options.say("Docked with it.");
    let mut preview = client.call("get_merge_preview", json!({})).await?;
    let mut ceiling_excess = 0usize;
    if preview["mergeable"] != true && is_exterior_ceiling_preview(&preview) {
        ceiling_excess = preview["exterior_modules"]["after"]
            .as_u64()
            .zip(preview["exterior_modules"]["limit"].as_u64())
            .map(|(after, limit)| after.saturating_sub(limit) as usize)
            .unwrap_or(0);
        if ceiling_excess > 0 {
            let removed = free_exterior_modules_for_merge(client, ceiling_excess, ctx).await?;
            if removed > 0 {
                note(
                    ctx,
                    "trim_exterior",
                    json!({"assembly": assembly, "excess": ceiling_excess, "removed": removed}),
                    &format!("Uninstalled {removed} offline exterior module(s) to clear the merge exterior limit."),
                );
                ceiling_excess = ceiling_excess.saturating_sub(removed);
                preview = client.call("get_merge_preview", json!({})).await?;
            }
        }
    }
    if preview["mergeable"] != true {
        undock(client, ctx.options).await?;
        if ceiling_excess > 0 {
            let removed = free_exterior_modules_for_merge(client, ceiling_excess, ctx).await?;
            if removed > 0 {
                note(
                    ctx,
                    "trim_exterior",
                    json!({"assembly": assembly, "excess": ceiling_excess, "removed": removed, "after_undock": true}),
                    &format!("Uninstalled {removed} offline exterior module(s) after undocking for the next merge."),
                );
            }
        }
        let text = preview["refusal_text"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| preview["refusal_code"].as_str().filter(|s| !s.trim().is_empty()))
            .unwrap_or("the game does not merge them");
        let reason = match preview["refusal_code"].as_str().filter(|s| !s.trim().is_empty()) {
            Some(code) if is_exterior_ceiling_preview(&preview) && !is_exterior_ceiling_error(text) => {
                format!("{text} ({code})")
            }
            _ => text.to_owned(),
        };
        return Ok(Err(reason));
    }
    let merged = client.call("merge_section", json!({})).await?;
    let [sections, modules_count] = ["section_count", "module_count"].map(|count| &preview[count]);
    ctx.options.say(&format!(
        "Merged: the ship has {sections} Sections and {modules_count} modules now. They need a minute or so to come online."
    ));
    // Wait until all merged modules appear and either at least one Thruster comes online or every
    // Thruster on the hull has settled into an aft-facing hold ("must face backward"). A rotated
    // merge whose Thrusters all face non-aft would otherwise hang 60 s and restart creche_exit.
    let count = merged["modules"].as_u64().unwrap_or(0) as usize;
    let work = |all: &[Value]| {
        if all.len() < count {
            return false;
        }
        let thrusters: Vec<&Value> = all
            .iter()
            .filter(|m| m["type_name"] == "Thruster")
            .collect();
        thrusters.iter().any(|m| m["online"] == true)
            || (!thrusters.is_empty() && thrusters.iter().all(|m| is_held_back_aft(m)))
    };
    if modules_when(client, 60, work, ctx).await?.is_none() {
        let all = modules(client).await?;
        if all.len() < count {
            bail!("the merged modules did not come online");
        }
        note(
            ctx,
            "merge_online_timeout",
            json!({"assembly": assembly, "modules": all.len(), "expected": count}),
            "Merged modules are present on the hull; continuing without an online Thruster yet.",
        );
    }
    Ok(Ok(()))
}

/// Takes what is in the containers in sight, except in those it went to before.
/// Returns `true` if at least one container was looted.
async fn empty_containers(client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<bool> {
    let mut looted_any = false;
    for container in nearby(client, "Cargo Container", SIGHT_M).await? {
        let Some(id) = ball_id(&container).filter(|id| ctx.emptied_containers.insert(id.clone())) else {
            continue;
        };
        if container["distance"].as_f64().is_some_and(|away_m| away_m > LOOT_REACH_M) {
            fly_near(client, &id, 1_000.0, ctx).await?;
        }
        let looted = ctx.order(client, "loot", json!({"ball_id": id}), "emptying a container").await?;
        let line = match &looted {
            Ok(looted) => {
                looted_any = true;
                let found = looted["contents"].as_array().into_iter().flatten();
                let found: Vec<_> = found.map(|item| item["type_name"].as_str().unwrap_or("something")).collect();
                format!("Looted a Cargo Container: {}.", if found.is_empty() { "empty".into() } else { found.join(", ") })
            }
            Err(why) => format!("Could not loot a Cargo Container: {why}."),
        };
        note(ctx, "loot", looted.unwrap_or_else(|err| json!(err.to_string())), &line);
    }
    Ok(looted_any)
}

async fn fit_leaps(
    client: &mut impl GhostClient,
    take_all: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<usize> {
    let count_leaps = |all: &[Value]| all.iter().filter(|module| module["type_name"] == LEAP).count();
    let mut fitted_count = count_leaps(&modules(client).await?);
    while take_all || fitted_count == 0 {
        let Some(item) = find_cargo_item(client, LEAP).await? else {
            if fitted_count == 0 {
                bail!("the Leap is gone from the hold");
            }
            break;
        };
        let before = modules(client).await?;
        if fit_inside(client, &item).await?.is_none() {
            if fitted_count == 0 {
                bail!("there is no place for a Leap inside the ship");
            }
            break;
        }
        let target = fitted_count + 1;
        let after = modules_when(client, 15, |all| count_leaps(all) >= target, ctx)
            .await?
            .context("the Leap does not show as fitted")?;
        if take_all
            && let Some(new_leap) = after
                .iter()
                .find(|m| m["type_name"] == LEAP && before.iter().all(|b| b["module_id"] != m["module_id"]))
            && new_leap["online"] != true
        {
            let _ = client
                .call("set_module_online", json!({"module_id": &new_leap["module_id"], "online": true}))
                .await;
        }
        fitted_count = count_leaps(&after);
    }
    Ok(fitted_count)
}

fn is_booster_type(type_name: &Value) -> bool {
    *type_name == BOOSTER || *type_name == TWIN_BOOSTER
}

/// Strips aft-held exterior junk left behind by rotated merged sections, switches valid-facing
/// offline Thrusters online, and reinstalls up to `want` working Thrusters from cargo on valid
/// aft faces so a rotated merge does not leave the hull crawling at 45 m/s base thrust.
async fn ensure_aft_thrusters(
    client: &mut impl GhostClient,
    take_all: bool,
    excluded: &mut Vec<SectionFacing>,
    ctx: &mut ExecContext<'_>,
) -> Result<usize> {
    for module in modules(client).await? {
        if is_held_back_aft(&module) {
            if let Err(err) = take_off(client, &module["module_id"], ctx).await
                && (err.is::<crate::exec::escape::Interrupted>()
                    || crate::exec::escape::stop_asked(ctx.options).is_some())
            {
                return Err(err);
            }
        } else if module["type_name"] == "Thruster"
            && module["online"] != true
            && module["offline_reason"].as_str().is_none_or(|r| r.trim().is_empty())
        {
            let _ = client
                .call("set_module_online", json!({"module_id": &module["module_id"], "online": true}))
                .await;
        }
    }
    let mut online_thrusters = modules(client)
        .await?
        .iter()
        .filter(|m| m["type_name"] == "Thruster" && m["online"] == true)
        .count();
    let want_thrusters = if take_all { 2 } else { 1 };
    while online_thrusters < want_thrusters
        && find_cargo_item(client, "Thruster").await?.is_some()
    {
        match install_exterior_aligned(client, "Thruster", None, None, None, excluded, ctx).await {
            Ok(_) => online_thrusters += 1,
            Err(err) => {
                if err.is::<crate::exec::escape::Interrupted>()
                    || crate::exec::escape::stop_asked(ctx.options).is_some()
                {
                    return Err(err);
                }
                let msg = format!("{err:#}");
                if is_exterior_ceiling_error(&msg) {
                    let freed = free_exterior_modules_for_merge(client, 1, ctx).await?;
                    if freed > 0 {
                        continue;
                    }
                }
                break;
            }
        }
    }
    Ok(online_thrusters)
}

/// Fits boosters using the shared section-aware exterior fitter until there are enough (or until
/// no more exterior spots / Leap link ports remain when `take_all` is true), cleaning up any
/// aft-held exterior junk left behind by merged sections and restoring working aft Thrusters first.
async fn fit_boosters(
    client: &mut impl GhostClient,
    require_leap: bool,
    take_all: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<usize> {
    let mut excluded: Vec<SectionFacing> = Vec::new();
    let _ = ensure_aft_thrusters(client, take_all, &mut excluded, ctx).await?;
    let fitted = modules(client).await?;
    let mut working = fitted
        .iter()
        .filter(|m| is_booster_type(&m["type_name"]) && m["online"] == true)
        .count();
    let target = if take_all { usize::MAX } else { BOOSTERS };
    while working < target {
        let booster_type = if find_cargo_item(client, TWIN_BOOSTER).await?.is_some() {
            TWIN_BOOSTER
        } else if find_cargo_item(client, BOOSTER).await?.is_some() {
            BOOSTER
        } else {
            break;
        };
        match install_exterior_aligned(client, booster_type, None, None, None, &mut excluded, ctx).await {
            Ok(_) => working += 1,
            Err(err) => {
                if err.is::<crate::exec::escape::Interrupted>()
                    || crate::exec::escape::stop_asked(ctx.options).is_some()
                {
                    return Err(err);
                }
                let msg = format!("{err:#}");
                if is_exterior_ceiling_error(&msg) {
                    let freed = free_exterior_modules_for_merge(client, 1, ctx).await?;
                    if freed > 0 {
                        continue;
                    }
                }
                if take_all && !is_aft_facing_refusal(&msg) {
                    let line = "No free Leap port, exterior slot, or power remains for another booster, so it stays in cargo.";
                    note(ctx, "booster_cargo", json!({"type": booster_type, "reason": msg}), line);
                }
                break;
            }
        }
    }
    if working == 0 && require_leap {
        bail!("no Leap Booster works on any side of the ship");
    }
    Ok(working)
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
    let (fuel, room) = (tank_fuel_kg(&vitals), vitals["fuel_capacity"].as_f64());
    if fuel.zip(room).is_some_and(|(fuel, room)| room <= 0.0 || fuel > room / 2.0) {
        return Ok(json!({"fuel": fuel, "fuel_capacity": room}));
    }
    let mut docks = marked(client, "Fueling Dock").await?;
    if docks.is_empty() {
        docks.extend(nearby(client, "Fueling Dock", SIGHT_M).await?.iter().filter_map(ball_id));
    }
    let mut refused = String::from("no Fueling Dock in sight");
    if docks.is_empty() {
        ctx.options.say("No Fueling Dock is in sight.");
    }
    for dock in docks {
        ctx.options.say("Flying to a Fueling Dock.");
        if ways.unknown.is_none() {
            let order = place_of(client, &dock).await?.map(|place| nearest_first(&ways.out, place));
            if let Some(&beside) = order.unwrap_or_default().first() {
                let mut way = Way::new(&ways.out[..=beside], ways);
                while way.go_on(client, ctx).await? {}
            }
        }
        fly_near(client, &dock, BESIDE_M, ctx).await?;
        refused = match dock_at(client, &dock, false, ctx).await? {
            Ok(()) => {
                // This waits up to 25 s for the ship to settle in the berth.
                let mut filled = client.call("refuel_at_dock", json!({})).await;
                if filled.as_ref().is_err_and(|why| why.to_string().contains("not_settled")) {
                    filled = client.call("refuel_at_dock", json!({})).await;
                }
                undock(client, ctx.options).await?;
                match filled {
                    Ok(fuel) => return Ok(fuel),
                    Err(why) => why.to_string(),
                }
            }
            Err(why) => why,
        };
        ctx.options.say(&format!("The ship got no fuel there: {refused}."));
    }
    Ok(json!({"fuel": fuel, "fuel_capacity": room, "refused": refused}))
}

/// Flies out by the hook's single-shot plan to the final exit point when a detour hook is set,
/// otherwise by the points of the plan, or by tutorial beacons / geometry-derived exit point.
async fn leave(
    client: &mut impl GhostClient,
    ways: &Ways,
    gap_m: f64,
    has_leap: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    note(
        ctx,
        "leave",
        json!({
            "waypoints": ways.out.len(),
            "derived_exit": ways.derived_out,
            "sublight_exit": !has_leap,
        }),
        "Flying out.",
    );
    // Before leaving the Creche shade, judge the final sunlit stretch past the exit mouth.
    // With a Leap online, clear the interior to the mouth sublight and Leap across the hot leg;
    // without a Leap (and without enough salves), refuse before leaving shade with an actionable
    // explanation of max safe sunlit distance, salves needed, or fitting a Leap.
    if ways.unknown.is_none()
        && ways.out.len() >= 2
        && !ctx.options.override_escape
        && !ctx.options.is_fleeing
    {
        let mouth = ways.out[ways.out.len() - 2];
        let final_exit = ways.out[ways.out.len() - 1];
        let exit_leg_m = norm(sub(final_exit, mouth));
        if let Ok(snap) = ctx.read(client).await
            && let Some(sunlit_k_env) =
                crate::exec::route::estimate_sunlit_external_k(&snap, final_exit, ctx.options)
        {
            let cruise_mps = snap.max_speed.unwrap_or(50.0).max(snap.speed).max(25.0);
            let salves = crate::safety::count_salves_quick(client).await;
            let start_k = if snap.is_shaded(ctx.limits.sunlit_k) {
                snap.internal_k
            } else {
                snap.internal_k.max(2.7)
            };
            let thermal = crate::safety::read_ship_thermal_model(client, &snap, sunlit_k_env).await;
            if let Some(refusal) = crate::exec::route::evaluate_sublight_heat_exposure_with_model(
                exit_leg_m,
                start_k,
                &thermal,
                snap.overheat_at_k,
                snap.heat_grace,
                snap.heat_triggered,
                snap.heat_immune,
                cruise_mps,
                ctx.limits.overheat_margin_k,
                salves,
            ) {
                if has_leap {
                    let interior = &ways.out[..ways.out.len() - 1];
                    note(
                        ctx,
                        "leave_leap_exit",
                        json!({
                            "interior_waypoints": interior.len(),
                            "exit_leg_m": exit_leg_m.round(),
                            "sunlit_k": sunlit_k_env.round(),
                        }),
                        "Clearing Creche exit mouth sublight, then Leaping across overheating sunlight.",
                    );
                    let mut way = Way::with_gap(interior, ways, gap_m);
                    while way.go_on(client, ctx).await? {}
                    crate::exec::nav::travel_point_multihop(client, final_exit, gap_m, ctx).await?;
                    return Ok(());
                }
                return Err(crate::exec::nav::NoWay(
                    refusal.format_error("creche exit sunlit leg"),
                )
                .into());
            }
        }
    }
    let mut derived_no_way: Option<String> = None;
    if ctx.options.detour_hook.is_some()
        && let Some(&final_exit) = ways.out.last()
    {
        match fly_planned(client, final_exit, gap_m, ctx).await? {
            Flight::Flown(flown) => {
                note(
                    ctx,
                    "leave_plan",
                    json!({"outcome": "flown", "plan": flown}),
                    "Flew out by the detour hook plan.",
                );
                return Ok(());
            }
            Flight::NoWay(why) => {
                note(
                    ctx,
                    "leave_plan",
                    json!({"outcome": "no_way", "reason": &why}),
                    &format!("Detour hook did not complete the exit ({why}); falling back."),
                );
                if ways.derived_out == Some(final_exit) {
                    derived_no_way = Some(why);
                }
            }
            Flight::Unplanned => {
                // The detour hook confirmed a clear path to `final_exit`. If the ship is already
                // at or past `final_exit` along the exit axis (for example after a shade escape
                // carried it outside the structure walls), finish immediately instead of flying
                // backwards toward `way_out`.
                if let Ok(ship) = client.call("get_ship_state", json!({})).await
                    && let Some(here) = parse_vec3(&ship["position"])
                {
                    let past_exit = ways.out.len() >= 2 && {
                        let prev = ways.out[ways.out.len() - 2];
                        let exit_dir = sub(final_exit, prev);
                        dot(sub(here, final_exit), exit_dir) >= 0.0
                    };
                    if past_exit || norm(sub(here, final_exit)) <= gap_m {
                        note(
                            ctx,
                            "leave_plan",
                            json!({"outcome": "already_past_exit"}),
                            "Ship is already clear past the exit point.",
                        );
                        return Ok(());
                    }
                }
                note(
                    ctx,
                    "leave_plan",
                    json!({"outcome": "unplanned"}),
                    "Detour hook reported clear/unplanned; flying directly to exit point.",
                );
                fly_by(client, final_exit, gap_m, ctx).await?;
                return Ok(());
            }
        }
    }
    if ways.unknown.is_none() {
        let mut way = Way::with_gap(&ways.out, ways, gap_m);
        while way.go_on(client, ctx).await? {}
        return Ok(());
    }
    let why = ways.unknown.as_deref().unwrap_or_default();
    let poll = ctx.options.poll_interval;
    let mut patience = Patience::new(0, poll);
    let mut reached = Vec::new();
    loop {
        let beacons = marked(client, "Invisible Locator Beacon").await?;
        if let Some(next) = beacons.iter().find(|id| !reached.contains(*id)) {
            fly_near(client, next, gap_m, ctx).await?;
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
    if !reached.is_empty() {
        return Ok(());
    }
    if let Some(no_way) = derived_no_way {
        bail!("{no_way}");
    }
    if let Some(exit_pt) = ways.derived_out {
        fly_by(client, exit_pt, gap_m, ctx).await?;
        return Ok(());
    }
    bail!("no way out is known: {why}, and no beacon is marked. Fly out by hand");
}

fn ball_id(object: &Value) -> Option<String> {
    object["ball_id"].as_str().map(str::to_owned)
}

/// The objects of a type around the ship, nearest first. When `list_nearby` hits its 100-object
/// cap (`truncated: true`) or returns no matches, retries with scenery categories skipped
/// (`[2, 25, 54]` - celestials, asteroids, lights; plus `category_ids: [6]` for `Assembly`) before
/// falling back to `list_overview` filtered by `query`.
async fn nearby(client: &mut impl GhostClient, type_name: &str, reach_m: f64) -> Result<Vec<Value>> {
    // The pipes and decks of a creche would fill the list.
    let listed = client
        .call("list_nearby", json!({"distance": reach_m, "skip_category_ids": [2]}))
        .await?;
    let mut seen: HashSet<String> = HashSet::new();
    let mut found: Vec<Value> = Vec::new();
    let collect = |reply: &Value, seen: &mut HashSet<String>, found: &mut Vec<Value>| {
        for object in [&reply["objects"], &reply["entries"]]
            .into_iter()
            .filter_map(Value::as_array)
            .flatten()
        {
            let within = object["distance"].as_f64().is_none_or(|d| d <= reach_m);
            if within
                && object["type_name"] == type_name
                && ball_id(object).is_none_or(|id| seen.insert(id))
            {
                found.push(object.clone());
            }
        }
    };
    collect(&listed, &mut seen, &mut found);
    let mut truncated = listed["truncated"] == true;
    if truncated
        && let Ok(narrowed) = client
            .call(
                "list_nearby",
                json!({"distance": reach_m, "skip_category_ids": [2, 25, 54]}),
            )
            .await
    {
        collect(&narrowed, &mut seen, &mut found);
        truncated = narrowed["truncated"] == true;
    }
    if truncated
        && type_name == "Assembly"
        && let Ok(ships) = client
            .call("list_nearby", json!({"distance": reach_m, "category_ids": [6]}))
            .await
    {
        collect(&ships, &mut seen, &mut found);
        truncated = ships["truncated"] == true;
    }
    if (found.is_empty() || truncated)
        && let Ok(ov) = client
            .call("list_overview", json!({"query": type_name, "limit": 200}))
            .await
    {
        collect(&ov, &mut seen, &mut found);
    }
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
    use crate::exec::leap_game::{LeapGame, heard, listen};
    use crate::overlay::LocalOverlay;
    use crate::runner::{RunOptions, run_mission};
    use crate::step::parse_mission_str;
    use crate::telemetry::LogSink;
    use std::collections::BTreeMap;
    use std::sync::Arc;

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
        let creches = BTreeMap::from([("Old Hull".into(), plan)]);
        RunOptions::by(LocalOverlay { creches, ..LocalOverlay::default() })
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
        let mut outfit = Outfit::new(finds);
        outfit.hull = (0..12).map(|n| there([40.0 * f64::from(n), 70.0, 10.0])).collect();
        for (number, place) in HULL {
            outfit.hull[number] = there(place);
        }
        outfit.fuel_docks = vec!["fuel-1", "fuel-2"];
        let mut game = CrecheGame::new(ship, docks).with_outfit(outfit);
        game.stops_in_reach = true;
        game
    }

    async fn exit(game: &mut CrecheGame, options: &RunOptions) -> Result<Value> {
        execute_creche_exit(game, true, false, false, &mut ExecContext::new(0.0, options)).await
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
        // Default creche_exit leaves under sublight when no Assembly brings a Leap.
        let mut game = wakes_up(vec![assembly("first", "Keeper", BAY, vec![])]);
        let sublight = exit(&mut game, &options()).await.unwrap();
        assert!(is_out(&game), "expected sublight exit, ended {:?}", game.ship.position);
        assert_eq!(sublight["sublight_exit"], json!(true));
        assert_eq!(sublight["has_leap"], json!(false));
        assert!(
            sublight["outfit_note"]
                .as_str()
                .is_some_and(|s| s.contains("no Leap for the way out: tried 1 of the Keeper's Assemblies")),
            "{sublight}"
        );
        // With require_leap: true, it still refuses and instructs by hand.
        let mut strict_game = wakes_up(vec![assembly("first", "Keeper", BAY, vec![])]);
        let opts = options();
        let err = execute_creche_exit(&mut strict_game, true, true, false, &mut ExecContext::new(0.0, &opts))
            .await
            .unwrap_err()
            .to_string();
        assert_eq!(err, format!("no Leap for the way out: tried 1 of the Keeper's Assemblies. {BY_HAND}"));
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
        let creches = &mut Arc::make_mut(&mut other_hull.overlay).creches;
        creches.get_mut("Old Hull").unwrap().hull[1].centre[0] += 20.0;
        let blocked = "the flight ended short: blocked: something is in the way";
        let unknown = |why| format!("no way out is known: {why}, and no beacon is marked. Fly out by hand");
        let no_way = "no way through Old Hull is known";
        let other = "the hull of Old Hull is not the one that the known way is for";
        for (options, marked, clear_hull, fails) in [
            (RunOptions::default(), &WAY_OUT[..], false, None),
            (RunOptions::default(), &WAY_OUT[2..], false, Some(blocked.into())),
            // When no beacons are marked and hull boxes exist, derives an exit point outside the hull.
            (RunOptions::default(), &[], false, None),
            // When no beacons AND no hull boxes exist, falls back to the manual-exit refusal.
            (RunOptions::default(), &[], true, Some(unknown(no_way))),
            (other_hull, &[], true, Some(unknown(other))),
        ] {
            let mut game = wakes_up(vec![assembly("keeper", "Keeper", BAY, vec![(BOOSTER, 2), (LEAP, 1)])]);
            if clear_hull {
                game.outfit.as_mut().unwrap().hull.clear();
            }
            let mut beacons = vec![there(WAY_IN[1])];
            beacons.extend(marked.iter().copied().map(there));
            let ids = ["beacon-1", "beacon-2", "beacon-3", "beacon-4"][..beacons.len()].iter().rev();
            game.ship.others.extend(ids.zip(&beacons).map(|(id, place)| (*id, *place, 16.0)));
            game.outfit.as_mut().unwrap().beacons = beacons;
            let out = exit(&mut game, &options).await;
            assert_eq!(working(&game), (2, 1, 2));
            if !marked.is_empty() {
                assert_eq!(is_out(&game), fails.is_none(), "{out:?}");
            } else if fails.is_none() {
                // Derived exit point lies at least EXIT_CLEARANCE_M (2,000 m) outside the hull boxes.
                let dist_from_start = norm(sub(game.ship.position, there([0.0; 3])));
                assert!(dist_from_start >= 1_800.0, "expected outside hull, ended {:?}", game.ship.position);
            }
            assert_eq!(out.map_err(|err| err.to_string()).err(), fails);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_way_through_a_creche_that_ships_have_flown_needs_no_overlay() {
        let plan = known_way("Creche 01").unwrap();
        let (bay, open) = (*plan.way_in.last().unwrap(), *plan.way_out.last().unwrap());
        for (creches, assembly_at, end) in [
            (BTreeMap::new(), add(bay, [-400.0, 0.0, 0.0]), open),
            // The pilot's own way goes before it.
            (BTreeMap::from([("Creche 01".into(), Arc::unwrap_or_clone(options().overlay).creches.remove("Old Hull").unwrap())]), BAY, WAY_OUT[2]),
        ] {
            let mut game = wakes_up(vec![assembly("keeper", "Keeper", assembly_at, vec![(BOOSTER, 2), (LEAP, 1)])]);
            game.hull_type = "Creche 01";
            game.ship.fuel_kg = 982.0;
            let is_known = creches.is_empty();
            if is_known {
                game.ship.wall = |_, _| false;
                game.outfit.as_mut().unwrap().hull = vec![there([0.0; 3]); 360];
                for HullBox { number, centre } in &plan.hull {
                    game.outfit.as_mut().unwrap().hull[*number] = there(*centre);
                }
            }
            exit(&mut game, &RunOptions::by(LocalOverlay { creches, ..LocalOverlay::default() })).await.unwrap();
            let off_m = |point: Vec3, at: Vec3| norm(sub(at, there(point)));
            assert!(off_m(end, game.ship.position) <= 125.0, "ended {:?}", game.ship.position);
            let flown: Vec<Vec3> = game.ship.flown_from.iter().map(|leg| leg.1).collect();
            for point in plan.way_in.iter().chain(&plan.way_out[1..5]).filter(|_| is_known) {
                let nearest_m = flown.iter().map(|at| off_m(*point, *at)).fold(f64::MAX, f64::min);
                assert!(nearest_m <= 18.0, "turned {nearest_m} m from {point:?}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn whoever_watches_hears_how_far_the_ship_has_come() {
        heard();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("watch.ndjson");
        let log = LogSink::spawn(&path, "gmind-test").unwrap();
        let options = RunOptions { tell: Some(listen), log: Some(log.clone()), ..options() };
        let steps = parse_mission_str(r#"[{"do": "creche_exit"}]"#).unwrap();
        let finds = |cargo| vec![
            assembly("keeper", "Keeper", BAY, vec![]),
            Find { id: "box", owner: "Unknown", place: there([3_000.0, 200.0, 800.0]), cargo, outside: vec![] },
        ];
        let mut game = wakes_up(finds(vec![(LEAP, 1), (BOOSTER, 2)]));
        Box::pin(run_mission(&mut game, &steps, &options)).await.unwrap();
        assert_eq!(
            heard(),
            [
                "Starting creche exit.",
                "The way through this creche is known.",
                "Checking Keeper Assemblies and Cargo Containers for a drive kit.",
                "The ship has no Thruster yet, so it looks for Keeper Assembly 1 of 3.",
                "Flying to one of them.",
                "Docking with it.",
                "Docked with it.",
                "Merged: the ship has 3 Sections and 5 modules now. They need a minute or so to come online.",
                "The new modules are online (no Leap aboard yet).",
                "Looted a Cargo Container: Leap, Leap Booster.",
                "The Leap and 2 of its boosters are fitted.",
                "Flying to a Fueling Dock.",
                "The ship got no fuel there: the way in to the port ended: blocked.",
                "Flying to a Fueling Dock.",
                "The tank holds 982 of 1498 kg.",
                "Flying out.",
                "The ship is out of the creche.",
                "run: creche_exit is done.",
            ]
        );
        let logged = || {
            log.flush();
            let lines = std::fs::read_to_string(&path).unwrap();
            let lines = lines.lines().map(|line| serde_json::from_str::<Value>(line).unwrap());
            let of_step = lines.filter(|record| record["name"] == "creche_exit");
            of_step.map(|record| record["payload"].clone()).collect::<Vec<_>>()
        };
        let stages: Vec<_> = logged().iter().map(|record| record["stage"].clone()).collect();
        assert_eq!(
            stages,
            [
                "enter",
                "start",
                "outfit",
                "assembly",
                "way_in",
                "way_in",
                "assembly_found",
                "merge",
                "loot",
                "fitted",
                "fuel",
                "leave",
                "out",
            ]
        );

        let mut game = wakes_up(vec![assembly("keeper", "Keeper", BAY, vec![(BOOSTER, 2), (LEAP, 1)])]);
        game.outfit.as_mut().unwrap().fuel_docks.clear();
        Box::pin(run_mission(&mut game, &steps, &options)).await.unwrap();
        assert!(heard().ends_with(&[
            "No Fueling Dock is in sight.",
            "The tank holds 491 of 1498 kg.",
            "Flying out.",
            "The ship is out of the creche.",
            "run: creche_exit is done.",
        ].map(String::from)));
        let fuel = logged().into_iter().rfind(|record| record["stage"] == "fuel").unwrap();
        assert_eq!(fuel["detail"], json!({"fuel": 491.0, "fuel_capacity": 1_498.0, "refused": "no Fueling Dock in sight"}));

        let strict_steps = parse_mission_str(r#"[{"do": "creche_exit", "require_leap": true}]"#).unwrap();
        let mut game = wakes_up(finds(vec![]));
        game.outfit.as_mut().unwrap().refusal = Some("These ports do not fit");
        let refused = Box::pin(run_mission(&mut game, &strict_steps, &options)).await.unwrap_err();
        let why = "no Thruster for the way out: tried 1 of the Keeper's Assemblies; These ports do not fit";
        assert!(refused.to_string().ends_with(&format!("{why}. {BY_HAND}")), "{refused}");
        let heard = heard();
        assert!(heard.contains(&"The ship did not merge with it: These ports do not fit.".into()), "{heard:#?}");
        let again = format!("run: this did not work and is tried again: {why}. {BY_HAND}");
        assert!(heard.contains(&again), "{heard:#?}");
    }

    #[tokio::test(start_paused = true)]
    async fn other_ships_in_the_creche_do_not_hold_up_a_ship_that_has_its_leap() {
        for is_fitted in [false, true] {
            let mut game = wakes_up(vec![assembly("keeper", "Keeper", BAY, vec![(BOOSTER, 2), (LEAP, 1)])]);
            for (kind, side) in [("Thruster", "y-"), (LEAP, ""), (BOOSTER, "y-"), (BOOSTER, "y-")] {
                if is_fitted {
                    game.outfit.as_mut().unwrap().fit(kind, side, 0.0, 0.0);
                }
            }
            let near = if is_fitted { [500.0, 0.0, 0.0] } else { [3_000.0, -700.0, 800.0] };
            game.ship.players = vec![("Newcomer", there(near), [0.0; 3])];
            let steps = parse_mission_str(r#"[{"do": "creche_exit"}]"#).unwrap();
            Box::pin(run_mission(&mut game, &steps, &options())).await.unwrap();
            assert!(is_out(&game), "{is_fitted}");
        }
    }

    #[tokio::test]
    async fn find_ways_treats_outside_wreckage_as_already_out_of_creche() {
        let mut client = gmind_client::MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}));
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default(
            "list_collision_objects",
            json!({
                "objects": [
                    {"ball_id": "10", "type_name": "Dungeon Decor", "boxes": 0, "pieces": 2128, "gap": 0.0},
                    {"ball_id": "20", "type_name": "Salvageable Wreckage", "boxes": 9, "pieces": 253, "gap": 848.0}
                ]
            }),
        );
        client.set_default(
            "get_collision_shapes",
            json!({"objects": [{"ball_id": "20", "type_name": "Salvageable Wreckage", "boxes": []}]}),
        );
        let opts = options();
        let mut ctx = ExecContext::new(0.0, &opts);
        let ways = find_ways(&mut client, &mut ctx).await.unwrap();
        assert!(ways.unknown.is_none(), "outside wreckage should not set unknown: {:?}", ways.unknown);
        assert!(ways.out.is_empty());
        leave(&mut client, &ways, POINT_GAP_M, false, &mut ctx).await.unwrap();
    }

    #[tokio::test]
    async fn nearby_retries_list_nearby_with_scenery_skipped_and_overview_when_truncated() {
        let mut client = gmind_client::MockClient::new();
        // Call 1 (skip [2]): crowded by lights/asteroids -> truncated=true, no match.
        client.push_reply(
            "list_nearby",
            json!({
                "objects": [{"ball_id": "1", "type_name": "Creche Light", "distance": 120.0}],
                "truncated": true
            }),
        );
        // Call 2 (skip [2, 25, 54]): finds non-HUD object cleanly with truncated=false.
        client.push_reply(
            "list_nearby",
            json!({
                "objects": [{"ball_id": "9001", "type_name": "Mummified Corpse", "distance": 492_000.0}],
                "truncated": false
            }),
        );
        let found = nearby(&mut client, "Mummified Corpse", 600_000.0).await.unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0]["ball_id"], "9001");
        assert_eq!(
            client.history()[1].arguments["skip_category_ids"],
            json!([2, 25, 54])
        );

        // Also falls back to category_ids=[6] / list_overview for Assembly when still truncated.
        let mut client2 = gmind_client::MockClient::new();
        client2.push_reply("list_nearby", json!({"objects": [], "truncated": true}));
        client2.push_reply("list_nearby", json!({"objects": [], "truncated": true}));
        client2.push_reply(
            "list_nearby",
            json!({
                "objects": [{"ball_id": "9002", "type_name": "Assembly", "owner_name": "Keeper", "distance": 1_500.0}],
                "truncated": false
            }),
        );
        let found2 = nearby(&mut client2, "Assembly", 30_000.0).await.unwrap();
        assert_eq!(found2.len(), 1);
        assert_eq!(found2[0]["ball_id"], "9002");
        assert_eq!(client2.history()[2].arguments["category_ids"], json!([6]));
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn creche_exit_queries_detour_hook_before_flying_on_known_way() {
        let mut game = wakes_up(vec![assembly("keeper", "Keeper", BAY, vec![(BOOSTER, 2), (LEAP, 1)])]);
        game.ship.wall = |_, _| false;
        let first_way_in = there(WAY_IN[0]);
        let detour_wp = add(first_way_in, [0.0, 200.0, 0.0]);
        let dir = tempfile::tempdir().unwrap();
        let asked = dir.path().join("asked");
        let reply = serde_json::to_string(&crate::DetourReply::RockPath {
            waypoints: vec![detour_wp, first_way_in],
            turn_radii_m: None,
        })
        .unwrap();
        // Echo the first reply on query 1, then Clear on subsequent queries.
        let clear = serde_json::to_string(&crate::DetourReply::Clear).unwrap();
        let script = format!(
            "cd {} && cat >> asked && echo >> asked && if [ $(wc -l < asked) -eq 1 ]; then printf '%s\\n' '{}'; else printf '%s\\n' '{}'; fi",
            dir.path().display(),
            reply,
            clear
        );
        let hook = crate::WaypointDetourHook {
            command: vec!["sh".into(), "-c".into(), script],
            timeout: Duration::from_secs(5),
        };
        let opts = RunOptions {
            detour_hook: Some(hook),
            ..options()
        };
        let mut ctx = ExecContext::new(0.0, &opts);
        let ways = find_ways(&mut game, &mut ctx).await.unwrap();
        assert!(ways.unknown.is_none(), "expected known creche way");
        let mut way = Way::new(&ways.into, &ways);
        assert!(way.go_on(&mut game, &mut ctx).await.unwrap());
        let queries = std::fs::read_to_string(&asked).unwrap_or_default();
        assert!(
            !queries.trim().is_empty(),
            "detour hook must be queried before flying on a known creche way"
        );
        assert_eq!(
            game.ship.flown_from.len(),
            2,
            "expected exactly the 2 hook-planned legs (no prior blind fly_on leg), got {:?}",
            game.ship.flown_from
        );
        // Leg 0 flew to the hook's detour waypoint (so leg 1 starts there), and the ship ended at way_in[0].
        assert!(
            norm(sub(game.ship.flown_from[1].1, detour_wp)) <= 40.0,
            "leg 1 started at {:?} instead of detour waypoint {:?}",
            game.ship.flown_from[1].1,
            detour_wp
        );
        assert!(
            norm(sub(game.ship.position, first_way_in)) <= 125.0,
            "ship ended at {:?} instead of {:?}",
            game.ship.position,
            first_way_in
        );
    }

    #[tokio::test(start_paused = true)]
    async fn take_all_merges_every_reachable_assembly_loots_all_containers_and_fits_extra_drives() {
        let container = |id, at, cargo| Find { id, owner: "Unknown", place: there(at), cargo, outside: vec![] };
        let mut game = wakes_up(vec![
            assembly("keeper-1", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 2)]),
            assembly("keeper-2", "Keeper", [4_200.0, 0.0, 800.0], vec![(LEAP, 1), (BOOSTER, 2)]),
            assembly("keeper-3", "Keeper", [4_800.0, 0.0, 800.0], vec![(LEAP, 1), (BOOSTER, 1)]),
            container("box-1", [3_200.0, 200.0, 800.0], vec![(LEAP, 1), (BOOSTER, 2)]),
        ]);
        let opts = options();
        let steps = parse_mission_str(r#"[{"do": "creche_exit", "take_all": true}]"#).unwrap();
        let out = Box::pin(run_mission(&mut game, &steps, &opts)).await.unwrap();
        assert!(is_out(&game), "ended {:?}", game.ship.position);
        let (thrusters, leaps, boosters) = working(&game);
        assert_eq!(thrusters, 6, "all 3 Keeper Assemblies must be merged");
        assert!(leaps >= 2, "expected multiple fitted Leaps, got {leaps}");
        assert!(boosters >= 4, "expected >2 fitted boosters, got {boosters}");
        let outfit = game.outfit.unwrap();
        assert_eq!(outfit.merged, vec!["keeper-1", "keeper-2", "keeper-3"]);
        assert_eq!(outfit.looted, vec!["box-1"]);
        assert_eq!(out.steps[0].detail["leaps"].as_u64(), Some(leaps as u64));
        assert_eq!(out.steps[0].detail["boosters"].as_u64(), Some(boosters as u64));
    }

    #[tokio::test(start_paused = true)]
    async fn route_outside_exits_creche_under_sublight_without_outfitting() {
        let mut game = wakes_up(vec![assembly("keeper", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 2)])]);
        let opts = options();
        let steps = parse_mission_str(r#"[{"do": "route", "outside": true}]"#).unwrap();
        let out = Box::pin(run_mission(&mut game, &steps, &opts)).await.unwrap();
        assert!(is_out(&game), "expected sublight route outside, ended {:?}", game.ship.position);
        assert_eq!(out.steps[0].detail["sublight_exit"], json!(true));
        assert!(game.outfit.unwrap().merged.is_empty(), "route outside must not merge or outfit");
    }

    #[tokio::test]
    async fn find_ways_skips_non_enclosing_collision_objects() {
        let mut client = gmind_client::MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self", "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}));
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("list_markers", json!({"markers": []}));
        client.set_default(
            "list_collision_objects",
            json!({
                "objects": [
                    {"ball_id": "10", "type_name": "Creche 02", "boxes": 10, "pieces": 500, "gap": 0.0},
                    {"ball_id": "20", "type_name": "Assembly", "boxes": 12, "pieces": 40, "gap": 600.0},
                    {"ball_id": "21", "type_name": "Assembly", "boxes": 12, "pieces": 40, "gap": 900.0},
                    {"ball_id": "22", "type_name": "Fueling Dock", "boxes": 8, "pieces": 120, "gap": 1200.0}
                ]
            }),
        );
        client.set_default(
            "get_collision_shapes",
            json!({
                "objects": [{
                    "ball_id": "10",
                    "type_name": "Creche 02",
                    "boxes": [[[0.0, 0.0, 0.0], [1000.0, 0.0, 0.0], [0.0, 500.0, 0.0], [0.0, 0.0, 1000.0]]]
                }]
            }),
        );
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let ways = find_ways(&mut client, &mut ctx).await.unwrap();
        let shape_calls: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "get_collision_shapes")
            .collect();
        assert_eq!(shape_calls.len(), 1, "must query only the enclosing hull, not nearby gap>0 objects");
        assert_eq!(shape_calls[0].arguments["ball_id"], json!("10"));
        assert_eq!(ways.derived_out, Some([0.0, -2_500.0, 0.0]));
        assert_eq!(ways.out, vec![[0.0, -2_500.0, 0.0]]);
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn leave_with_detour_hook_queries_hook_once_for_entire_way_out() {
        let mut game = wakes_up(vec![]);
        game.ship.wall = |_, _| false;
        let final_out = there(WAY_OUT[2]);
        let mid = there(WAY_OUT[1]);
        let dir = tempfile::tempdir().unwrap();
        let asked = dir.path().join("asked");
        let reply = serde_json::to_string(&crate::DetourReply::RockPath {
            waypoints: vec![mid, final_out],
            turn_radii_m: None,
        })
        .unwrap();
        let script = format!(
            "cd {} && cat >> asked && echo >> asked && printf '%s\\n' '{}'",
            dir.path().display(),
            reply,
        );
        let hook = crate::WaypointDetourHook {
            command: vec!["sh".into(), "-c".into(), script],
            timeout: Duration::from_secs(5),
        };
        let opts = RunOptions { detour_hook: Some(hook), ..options() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let ways = find_ways(&mut game, &mut ctx).await.unwrap();
        assert_eq!(ways.out.len(), 3);
        leave(&mut game, &ways, POINT_GAP_M, false, &mut ctx).await.unwrap();
        let queries: Vec<crate::DetourQuery> = std::fs::read_to_string(&asked)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(queries.len(), 1, "expected 1 hook query for the full exit, got {}", queries.len());
        assert!(
            norm(sub(queries[0].to, final_out)) < 1e-6,
            "hook must plan directly to the final exit point: got {:?}, want {:?}",
            queries[0].to,
            final_out
        );
        assert!(is_out(&game), "ended {:?}", game.ship.position);
    }

    #[tokio::test(start_paused = true)]
    async fn default_creche_exit_fits_twin_leap_booster_without_take_all() {
        let mut game = wakes_up(vec![assembly(
            "keeper",
            "Keeper",
            BAY,
            vec![(LEAP, 1), (TWIN_BOOSTER, 2)],
        )]);
        let out = exit(&mut game, &options()).await.unwrap();
        assert!(is_out(&game), "ended {:?}", game.ship.position);
        assert_eq!(out["boosters"], json!(2));
        let twin_online = game
            .outfit
            .as_ref()
            .unwrap()
            .working(game.ship.time_s)
            .iter()
            .filter(|(kind, _)| *kind == TWIN_BOOSTER)
            .count();
        assert_eq!(twin_online, 2, "default creche_exit must fit Twin Leap Boosters");
    }

    #[tokio::test(start_paused = true)]
    async fn ensure_ship_powered_retries_zero_capacitor_and_enables_offline_generator() {
        let mut client = gmind_client::MockClient::new();
        client.set_default("set_ship_power", json!({"on": true}));
        client.push_reply("get_vitals", json!({"capacitor": 0.0, "capacitor_capacity": 0.0}));
        client.push_reply("get_vitals", json!({"capacitor": 10.3, "capacitor_capacity": 128.6}));
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 101, "type_name": "Emergency Generator", "online": false},
                {"module_id": 102, "type_name": "Command Pod", "online": false},
                {"module_id": 103, "type_name": "Cargo Blister", "online": true}
            ]}),
        );
        client.set_default("set_module_online", json!({"ok": true}));

        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        ensure_ship_powered(&mut client, &mut ctx).await.unwrap();

        let power_calls = client
            .history()
            .iter()
            .filter(|c| c.command == "set_ship_power")
            .count();
        assert_eq!(power_calls, 2, "must retry set_ship_power when capacitor starts at 0.0 MJ");
        let online_ids: Vec<u64> = client
            .history()
            .iter()
            .filter(|c| c.command == "set_module_online")
            .filter_map(|c| c.arguments["module_id"].as_u64())
            .collect();
        assert_eq!(online_ids, vec![101, 102], "must bring offline Generator and Command Pod online");
    }

    #[tokio::test(start_paused = true)]
    async fn docking_module_merge_refusal_does_not_consume_assembly_attempts() {
        let mut game = wakes_up(vec![
            assembly("dock-1", "Keeper", [3_100.0, 0.0, 800.0], vec![]),
            assembly("dock-2", "Keeper", [3_200.0, 0.0, 800.0], vec![]),
            assembly("dock-3", "Keeper", [3_300.0, 0.0, 800.0], vec![]),
            assembly("real-keeper", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 2)]),
        ]);
        for bad in ["dock-1", "dock-2", "dock-3"] {
            game.outfit
                .as_mut()
                .unwrap()
                .refusal_by_id
                .insert(bad, "Docking Modules do not merge.");
        }
        let out = exit(&mut game, &options()).await.unwrap();
        assert!(is_out(&game), "ended {:?}", game.ship.position);
        assert_eq!(out["boosters"], json!(2));
        assert_eq!(working(&game), (2, 1, 2));
    }

    #[tokio::test(start_paused = true)]
    async fn exterior_ceiling_refusal_does_not_consume_attempts_and_trims_offline_exterior_modules() {
        // 1. Exterior ceiling refusal with no removable offline modules does not consume attempts.
        let mut game = wakes_up(vec![
            assembly("full-1", "Keeper", [3_100.0, 0.0, 800.0], vec![]),
            assembly("full-2", "Keeper", [3_200.0, 0.0, 800.0], vec![]),
            assembly("full-3", "Keeper", [3_300.0, 0.0, 800.0], vec![]),
            assembly("real-keeper", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 2)]),
        ]);
        for bad in ["full-1", "full-2", "full-3"] {
            game.outfit
                .as_mut()
                .unwrap()
                .refusal_by_id
                .insert(bad, "18 exterior Modules, limit 15");
        }
        let out = exit(&mut game, &options()).await.unwrap();
        assert!(is_out(&game), "ended {:?}", game.ship.position);
        assert_eq!(out["boosters"], json!(2));
        assert_eq!(working(&game), (2, 1, 2));

        // 2. free_exterior_modules_for_merge removes only offline exterior modules (preferring
        //    non-propulsion over offline thrusters) and never touches online or interior modules.
        let mut client = gmind_client::MockClient::new();
        client.set_default("get_ship_state", json!({"in_space": true, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}));
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("uninstall_module", json!({"ok": true}));
        let initial_mods = json!({"modules": [
            {"module_id": 1, "type_name": "Thruster", "online": true, "placement": {"facing": "z-"}},
            {"module_id": 2, "type_name": "Emergency Generator", "online": false, "placement": {"section_id": 1, "level": 0, "x": 1, "y": 1}},
            {"module_id": 3, "type_name": "Thruster", "online": false, "placement": {"facing": "z-"}},
            {"module_id": 4, "type_name": "Searchlight", "online": false, "placement": {"facing": "y+"}},
            {"module_id": 5, "type_name": "Mining Laser", "online": false, "placement": {"facing": "x+"}}
        ]});
        let after_4 = json!({"modules": [
            {"module_id": 1, "type_name": "Thruster", "online": true, "placement": {"facing": "z-"}},
            {"module_id": 2, "type_name": "Emergency Generator", "online": false, "placement": {"section_id": 1, "level": 0, "x": 1, "y": 1}},
            {"module_id": 3, "type_name": "Thruster", "online": false, "placement": {"facing": "z-"}},
            {"module_id": 5, "type_name": "Mining Laser", "online": false, "placement": {"facing": "x+"}}
        ]});
        let after_5 = json!({"modules": [
            {"module_id": 1, "type_name": "Thruster", "online": true, "placement": {"facing": "z-"}},
            {"module_id": 2, "type_name": "Emergency Generator", "online": false, "placement": {"section_id": 1, "level": 0, "x": 1, "y": 1}},
            {"module_id": 3, "type_name": "Thruster", "online": false, "placement": {"facing": "z-"}}
        ]});
        client.push_reply("list_modules", initial_mods);
        client.push_reply("list_modules", after_4);
        client.set_default("list_modules", after_5);

        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let removed = free_exterior_modules_for_merge(&mut client, 2, &mut ctx).await.unwrap();
        assert_eq!(removed, 2);
        let uninstalled: Vec<u64> = client
            .history()
            .iter()
            .filter(|c| c.command == "uninstall_module")
            .filter_map(|c| c.arguments["module_id"].as_u64())
            .collect();
        assert_eq!(
            uninstalled,
            vec![4, 5],
            "must uninstall offline non-propulsion exterior modules first and leave online/interior untouched"
        );
    }

    #[tokio::test]
    async fn trim_and_fit_boosters_strip_aft_held_thrusters_first_and_online_valid_thrusters() {
        // 1. free_exterior_modules_for_merge removes "must face backward" dead modules BEFORE
        //    offline non-propulsion modules and BEFORE valid-facing offline Thrusters.
        let mut client = gmind_client::MockClient::new();
        client.set_default("get_ship_state", json!({"in_space": true, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}));
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("uninstall_module", json!({"ok": true}));
        client.set_default("set_module_online", json!({"ok": true}));
        client.set_default("list_cargo", json!({"items": []}));

        let initial = json!({"modules": [
            {"module_id": 1, "type_name": "Thruster", "online": false, "offline_reason": null, "placement": {"section_id": 10, "facing": "y-"}},
            {"module_id": 2, "type_name": "Headlight", "online": false, "offline_reason": null, "placement": {"section_id": 10, "facing": "x+"}},
            {"module_id": 3, "type_name": "Thruster", "online": false, "offline_reason": "Held back: must face backward", "placement": {"section_id": 20, "facing": "x-"}},
        ]});
        let after_3 = json!({"modules": [
            {"module_id": 1, "type_name": "Thruster", "online": false, "offline_reason": null, "placement": {"section_id": 10, "facing": "y-"}},
            {"module_id": 2, "type_name": "Headlight", "online": false, "offline_reason": null, "placement": {"section_id": 10, "facing": "x+"}},
        ]});
        client.push_reply("list_modules", initial);
        client.set_default("list_modules", after_3);

        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let removed = free_exterior_modules_for_merge(&mut client, 1, &mut ctx).await.unwrap();
        assert_eq!(removed, 1);
        let uninstalled: Vec<u64> = client
            .history()
            .iter()
            .filter(|c| c.command == "uninstall_module")
            .filter_map(|c| c.arguments["module_id"].as_u64())
            .collect();
        assert_eq!(uninstalled, vec![3], "aft-held dead Thruster must be uninstalled before Headlight");

        // 2. fit_boosters strips remaining aft-held Thrusters and switches valid-facing offline
        //    Thrusters online, and recognizes the canonical "Leap Twin Booster" type name.
        assert_eq!(TWIN_BOOSTER, "Leap Twin Booster");
        let mut client2 = gmind_client::MockClient::new();
        client2.set_default("get_ship_state", json!({"in_space": true, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0}));
        client2.set_default("get_temperature", json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}));
        client2.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client2.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}));
        client2.set_default("list_ships", json!({"ships": []}));
        client2.set_default("uninstall_module", json!({"ok": true}));
        client2.set_default("set_module_online", json!({"ok": true}));
        client2.set_default("list_cargo", json!({"items": []}));
        client2.push_reply(
            "list_modules",
            json!({"modules": [
                {"module_id": 10, "type_name": "Thruster", "online": false, "offline_reason": "Held back: must face backward", "placement": {"section_id": 20, "facing": "x-"}},
                {"module_id": 11, "type_name": "Thruster", "online": false, "offline_reason": null, "placement": {"section_id": 10, "facing": "y-"}},
                {"module_id": 12, "type_name": "Leap Twin Booster", "online": true, "placement": {"section_id": 10, "facing": "y-"}},
                {"module_id": 13, "type_name": "Leap Twin Booster", "online": true, "placement": {"section_id": 10, "facing": "y-"}},
            ]}),
        );
        client2.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 11, "type_name": "Thruster", "online": true, "offline_reason": null, "placement": {"section_id": 10, "facing": "y-"}},
                {"module_id": 12, "type_name": "Leap Twin Booster", "online": true, "placement": {"section_id": 10, "facing": "y-"}},
                {"module_id": 13, "type_name": "Leap Twin Booster", "online": true, "placement": {"section_id": 10, "facing": "y-"}},
            ]}),
        );
        let mut ctx2 = ExecContext::new(0.0, &opts);
        let working = fit_boosters(&mut client2, false, false, &mut ctx2).await.unwrap();
        assert_eq!(working, 2);
        assert!(
            client2
                .history()
                .iter()
                .any(|c| c.command == "uninstall_module" && c.arguments["module_id"] == 10),
            "must strip aft-held dead Thruster before fitting boosters"
        );
        assert!(
            client2
                .history()
                .iter()
                .any(|c| c.command == "set_module_online" && c.arguments["module_id"] == 11 && c.arguments["online"] == true),
            "must switch valid-facing offline Thruster online"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn rotated_merge_with_only_aft_held_thrusters_completes_and_reinstalls_thruster_facing_aft() {
        // 1. merge() does not hang 60 s or bail "the merged modules did not come online" when all
        //    merged Thrusters settle into "Held back: must face backward".
        let mut client = gmind_client::MockClient::new();
        crate::runner::tests::seed_safe_space(&mut client);
        client.set_default("get_dock_status", json!({"docked": true, "target_id": "asm-1"}));
        client.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0], "distance": 100.0, "centre_distance": 150.0, "radius": 50.0}));
        client.set_default("list_collision_objects", json!({"objects": []}));
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("get_flight_input", json!({"suppressed": false, "guided": {"flight": null}}));
        client.set_default("dock", json!({"ok": true}));
        client.set_default(
            "get_merge_preview",
            json!({"mergeable": true, "section_count": 3, "module_count": 3}),
        );
        client.set_default("merge_section", json!({"merged": "asm-1", "modules": 3, "sections": 3}));
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 1, "type_name": "Leap", "online": true},
                {"module_id": 2, "type_name": "Thruster", "online": false, "offline_reason": "Held back: must face backward", "placement": {"section_id": 20, "facing": "y-"}},
                {"module_id": 3, "type_name": "Thruster", "online": false, "offline_reason": "Held back: must face backward", "placement": {"section_id": 20, "facing": "y-"}},
            ]}),
        );
        let opts = RunOptions { poll_interval: Duration::from_secs(1), ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let res = merge(&mut client, "asm-1", &mut ctx).await.unwrap();
        assert!(res.is_ok(), "rotated merge with aft-held Thrusters must succeed cleanly: {res:?}");
        let mod_polls = client
            .history()
            .iter()
            .filter(|c| c.command == "list_modules")
            .count();
        assert!(mod_polls <= 3, "must settle immediately instead of polling 60 times, polled {mod_polls}");

        // 2. ensure_aft_thrusters strips aft-held dead Thrusters and reinstalls a working Thruster
        //    from cargo onto a valid aft face instead of leaving the hull at 45 m/s base thrust.
        let mut client2 = gmind_client::MockClient::new();
        crate::runner::tests::seed_safe_space(&mut client2);
        client2.set_default("list_abilities", json!({"modules": []}));
        client2.set_default(
            "get_vitals",
            json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0, "engine_output": 100.0, "engine_output_max": 100.0}),
        );
        client2.set_default("show_info", json!({"title": "Thruster", "attributes": []}));
        client2.set_default("uninstall_module", json!({"ok": true}));
        client2.set_default("install_exterior_module", json!({"installed": true}));
        client2.set_default("set_module_online", json!({"ok": true}));
        client2.set_default(
            "list_exterior_spots",
            json!({"spots": [{"section_id": 10, "level": 0, "facing": "y-", "x": 0, "y": 0, "quarter_turns": 0}], "truncated": false}),
        );
        // Initial modules: 1 aft-held Thruster on rotated section 20 (0 online) + 1 online Leap Booster on (10, y-).
        client2.push_reply(
            "list_modules",
            json!({"modules": [
                {"module_id": 50, "type_name": "Thruster", "online": false, "offline_reason": "Held back: must face backward", "placement": {"section_id": 20, "facing": "x-"}},
                {"module_id": 51, "type_name": "Leap Booster", "online": true, "placement": {"section_id": 10, "facing": "y-"}},
            ]}),
        );
        // After uninstall of 50 (take_off + online count + 4 pre-install checks inside install_exterior_aligned).
        let base_after_strip = json!({"modules": [
            {"module_id": 51, "type_name": "Leap Booster", "online": true, "placement": {"section_id": 10, "facing": "y-"}},
        ]});
        for _ in 0..6 {
            client2.push_reply("list_modules", base_after_strip.clone());
        }
        client2.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 900, "type_name": "Thruster", "quantity": 1}]}),
        );
        // After install_exterior_module: Thruster 52 is fitted and online on (10, y-).
        client2.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 51, "type_name": "Leap Booster", "online": true, "placement": {"section_id": 10, "facing": "y-"}},
                {"module_id": 52, "type_name": "Thruster", "online": true, "placement": {"section_id": 10, "facing": "y-"}},
            ]}),
        );
        let opts_fast = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx2 = ExecContext::new(0.0, &opts_fast);
        let mut excluded = Vec::new();
        let online = ensure_aft_thrusters(&mut client2, false, &mut excluded, &mut ctx2)
            .await
            .unwrap();
        assert_eq!(online, 1, "must reinstall a working Thruster facing aft");
        assert!(
            client2
                .history()
                .iter()
                .any(|c| c.command == "install_exterior_module" && c.arguments["facing"] == "y-"),
            "must install Thruster onto the validated aft face y-"
        );
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn creche_exit_resumes_past_outfitting_and_finishes_when_already_past_exit() {
        // 1. Saved CrecheProgress { outfitted: true } skips outfit/fit/refuel and flies straight out.
        let mut game = wakes_up(vec![assembly("keeper", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 2)])]);
        game.ship.wall = |_, _| false;
        let opts = options();
        opts.progress.set(&CrecheProgress {
            outfitted: true,
            has_leap: true,
            leaps_fitted: 1,
            leaps_in_cargo: 0,
            boosters: 1,
            boosters_in_cargo: 0,
            fuel: json!({"fuel": 900.0, "fuel_capacity": 1500.0}),
            outfit_note: None,
        });
        let out = execute_creche_exit(&mut game, true, false, false, &mut ExecContext::new(0.0, &opts))
            .await
            .unwrap();
        assert!(is_out(&game), "resumed creche_exit must reach outside, ended {:?}", game.ship.position);
        assert!(
            game.outfit.as_ref().unwrap().merged.is_empty(),
            "resumed creche_exit must skip assembly merges"
        );
        assert_eq!(out["boosters"], json!(1));

        // 2. When the ship is already past way_out.last() along the exit direction and the detour
        //    hook confirms a clear path (Clear -> Flight::Unplanned), leave() returns immediately
        //    instead of flying backwards into the creche.
        let mut past_game = wakes_up(vec![]);
        let exit_pt = there(WAY_OUT[2]);
        let prev_pt = there(WAY_OUT[1]);
        let exit_dir = normalize(sub(exit_pt, prev_pt)).unwrap();
        let past_pos = add(exit_pt, scale(exit_dir, 5_000.0));
        past_game.ship.position = past_pos;
        let reply = serde_json::to_string(&crate::DetourReply::Clear).unwrap();
        let hook = crate::WaypointDetourHook {
            command: vec!["sh".into(), "-c".into(), format!("printf '%s\\n' '{reply}'")],
            timeout: Duration::from_secs(5),
        };
        let opts2 = RunOptions { detour_hook: Some(hook), ..options() };
        let mut ctx2 = ExecContext::new(0.0, &opts2);
        let ways = find_ways(&mut past_game, &mut ctx2).await.unwrap();
        leave(&mut past_game, &ways, POINT_GAP_M, true, &mut ctx2).await.unwrap();
        assert!(
            norm(sub(past_game.ship.position, past_pos)) < 1.0,
            "ship already past exit must not fly backwards: moved to {:?}",
            past_game.ship.position
        );
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn creche_exit_without_leap_retreats_to_shade_and_fails_too_hot_without_falling_back() {
        // Sublight ship (no Leap) inside a shaded creche whose exit point sits 15 km out in 666 K
        // sunlight. When the planned exit route enters continuous 666 K sunlight and sees the
        // remaining leg will overheat, leave() must retreat into shade and propagate too_hot
        // immediately rather than falling back to Way::go_on into sunlight.
        let mut game = wakes_up(vec![]);
        let start = game.ship.position;
        let far_exit = add(start, [0.0, 15_000.0, 0.0]);
        game.ship.rock = Some(([start[0] - 500.0, start[1], start[2]], 300.0));
        game.ship.sun_k = 666.0;
        game.ship.sunny_k = 120.0;
        game.ship.shade_k = 2.7;
        game.ship.ship.internal_k = 40.0;
        let reply = serde_json::to_string(&crate::DetourReply::RockPath {
            waypoints: vec![far_exit],
            turn_radii_m: None,
        })
        .unwrap();
        let hook = crate::WaypointDetourHook {
            command: vec!["sh".into(), "-c".into(), format!("printf '%s\\n' '{reply}'")],
            timeout: Duration::from_secs(5),
        };
        let opts = RunOptions { detour_hook: Some(hook), ..options() };
        let ways = Ways { out: vec![start, far_exit], ..Ways::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = leave(&mut game, &ways, POINT_GAP_M, false, &mut ctx)
            .await
            .expect_err("sublight creche_exit into infeasible 666 K sun must fail too_hot");
        let msg = format!("{err:#}");
        assert!(msg.contains("too_hot:"), "{msg}");
        assert!(
            game.ship.shaded(),
            "ship must be back in shade when creche_exit fails too_hot: pos {:?}",
            game.ship.position
        );
        assert!(
            norm(sub(game.ship.position, start)) < 1_500.0,
            "must not fall back into open sunlight: dist {:.0} m",
            norm(sub(game.ship.position, start))
        );
    }
}
