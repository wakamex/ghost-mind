//! The way out of a creche, where a pilot wakes up after a death in a ship that has little more than power.
//!
//! An Assembly of the Keeper brings a Thruster and fuel bays, and with it or in containers around come a
//! Leap and its boosters. The ship merges with it, fits them, takes on fuel and flies out. The step skips
//! what is done already, so that it can run again after a failure.

use crate::exec::ExecContext;
use crate::exec::dock::{
    BESIDE_M, Docking, NO_CONNECTOR_FITS, dock_at, docked, refuel_at_dock_until, undock,
};
use crate::exec::fit::{
    LEAP_BOOSTER as BOOSTER, LEAP_TWIN_BOOSTER as TWIN_BOOSTER, SectionFacing, fit_inside,
    install_exterior_aligned, is_aft_facing_refusal, is_exterior_ceiling_error, is_held_back_aft,
    is_transient_online_wait, modules,
};
use crate::exec::outside::{marked, nearest_first, note_step};
pub use crate::exec::outside::{
    POINT_GAP_M, Way, Ways, execute_route_outside, find_ways, known_way, leave,
};
use crate::exec::pace::{Patience, wait_out};
use crate::exec::route::{fly_near, place_of};
use crate::fuel::tank_fuel_kg;
use crate::resolve::find_cargo_item;
use crate::step::{CollectTarget, CrecheRefuel};
use anyhow::{Context, Result, bail};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::time::Duration;
use tokio::time::Instant;

pub const LEAP: &str = "Leap";
/// One is enough for the Leap to work, and two take it to its usual speed.
const BOOSTERS: usize = 2;
/// Maximum exterior modules a ship may carry in Cycle 8 when the API omits `exterior_ceiling` / `exterior_limit`.
const DEFAULT_EXTERIOR_MODULE_LIMIT: usize = 15;
/// Default section ceiling when the API omits an explicit limit.
const DEFAULT_SECTION_LIMIT: usize = 32;
/// Default total module ceiling when the API omits an explicit limit.
const DEFAULT_TOTAL_MODULE_LIMIT: usize = 200;
/// Free exterior slots to keep open before docking with another Keeper Assembly by proactively
/// trimming exterior junk (aft-held dead modules, offline non-propulsion modules and spare clamps).
const PRE_MERGE_EXTERIOR_HEADROOM: usize = 5;
/// How many of the Keeper's Assemblies to try for a drive kit. One brought no Leap where the next one brought
/// two. With `take_all` the ship goes on until none is left or it has no room for another.
const ASSEMBLIES: usize = 3;
/// Why no further merge can work: the ship would get too big or too heavy for its joints, or its own Sections stand
/// in front of all its connectors. The next Assembly gets the same answer.
const SHIP_IS_FULL: [&str; 4] =
    ["MergeModuleCeiling", "MergeOverSizeCeiling", "MergePastCritical", NO_CONNECTOR_FITS];
/// Time budget for outfitting before leaving under sublight (default vs `take_all`).
const OUTFIT_TIMEOUT: Duration = Duration::from_secs(300);
const OUTFIT_TIMEOUT_TAKE_ALL: Duration = Duration::from_secs(1_800);
const SIGHT_M: f64 = 30_000.0;
const LOOT_REACH_M: f64 = 2_300.0;
/// No event tells of a module, of cargo or of a marker.
const LOOK: Duration = Duration::from_secs(1);
/// How long a module takes to come online once it is switched on.
const SWITCHES_ON_IN: Duration = Duration::from_secs(10);
/// The game took 16 s to save a merge of a large ship.
const MERGE_SAVED_IN: Duration = Duration::from_secs(30);
/// How often a module that the server refused is tried again in place.
const INSTALL_RETRIES: usize = 2;

/// What to do about something that the ship did not find.
pub const BY_HAND: &str = "Get it by hand, from a merge with another Assembly or out of a Cargo Container, and fly this step \
    again: it goes on from there";

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct CrecheProgress {
    #[serde(default)]
    pub outfitted: bool,
    #[serde(default)]
    pub has_leap: bool,
    #[serde(default)]
    pub leaps_fitted: usize,
    #[serde(default)]
    pub leaps_in_cargo: usize,
    #[serde(default)]
    pub boosters: usize,
    #[serde(default)]
    pub boosters_in_cargo: usize,
    #[serde(default)]
    pub fuel: Value,
    #[serde(default)]
    pub outfit_note: Option<String>,
    /// Module IDs that were already offline without a reason on our own ship before any merge in
    /// this exit and must stay offline through subsequent merges, post-outfit switch-on, and restarts.
    #[serde(default)]
    pub leave_off: Option<Vec<String>>,
    /// Report produced by `collect` mode so resumed exits still return what came aboard and what was left.
    #[serde(default)]
    pub collect_report: Option<Value>,
}

/// Executes `Step::CrecheExit`.
pub async fn execute_creche_exit(
    client: &mut impl GhostClient,
    outfit_enabled: bool,
    require_leap: bool,
    take_all: bool,
    fills_up: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    execute_creche_exit_with_refuel(
        client,
        outfit_enabled,
        require_leap,
        take_all,
        CrecheRefuel::Enabled(fills_up),
        ctx,
    )
    .await
}

/// Executes `Step::CrecheExit` with an explicit [`CrecheRefuel`] setting (`Enabled(true)` fills
/// the tank to full, `Enabled(false)` skips refueling, `ToKg(kg)` fills up to `kg`).
pub async fn execute_creche_exit_with_refuel(
    client: &mut impl GhostClient,
    outfit_enabled: bool,
    require_leap: bool,
    take_all: bool,
    refuel_mode: CrecheRefuel,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    execute_creche_exit_with_collect(
        client,
        outfit_enabled,
        require_leap,
        take_all,
        None,
        None,
        refuel_mode,
        ctx,
    )
    .await
}

/// Executes `Step::CrecheExit` with optional `collect` targets and `may_drop` allowlist.
#[allow(clippy::too_many_arguments)]
pub async fn execute_creche_exit_with_collect(
    client: &mut impl GhostClient,
    outfit_enabled: bool,
    require_leap: bool,
    take_all: bool,
    collect: Option<&BTreeMap<String, CollectTarget>>,
    may_drop: Option<&[String]>,
    refuel_mode: CrecheRefuel,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let effective_take_all = take_all || collect.is_some();
    let allowed_drop: Option<&[String]> = collect.map(|_| may_drop.unwrap_or(&[]));
    note(
        ctx,
        "enter",
        json!({
            "outfit": outfit_enabled,
            "require_leap": require_leap,
            "take_all": take_all,
            "collect": collect,
            "may_drop": may_drop,
            "refuel": refuel_mode,
        }),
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
    let mut leave_off: Option<HashSet<String>> = saved.leave_off.as_ref().map(|ids| ids.iter().cloned().collect());
    let (has_leap, leaps_fitted, leaps_in_cargo, boosters, boosters_in_cargo, fuel, outfit_note, collect_report) = if saved.outfitted {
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
            saved.collect_report,
        )
    } else {
        let mut outfit_note = None;
        let (outcome, collect_report) =
            outfit(client, &ways, take_all, collect, allowed_drop, &mut leave_off, &saved, ctx).await?;
        if let OutfitOutcome::Incomplete { lacking, reason } = outcome {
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
            fit_leaps(client, effective_take_all, ctx).await?
        } else {
            0
        };
        let has_leap = leaps_fitted > 0;
        let boosters = if kit_before_fit.boosters > 0 || kit_before_fit.twin_boosters > 0 {
            fit_boosters_with_drop(client, require_leap, effective_take_all, allowed_drop, ctx).await?
        } else {
            let mut excluded: Vec<SectionFacing> = Vec::new();
            let _ = ensure_aft_thrusters_with_drop(client, effective_take_all, allowed_drop, &mut excluded, ctx).await?;
            if require_leap {
                bail!("no Leap Booster works on any side of the ship");
            }
            0
        };
        let kit_after = Kit::of(client).await?;
        if effective_take_all {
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

        let fuel = if has_leap && refuel_mode.enabled() {
            let fuel = refuel(client, &ways, refuel_mode.target_kg(), ctx).await?;
            let [held_kg, room_kg] = ["fuel", "fuel_capacity"].map(|part| fuel[part].as_f64().unwrap_or_default());
            note(ctx, "fuel", fuel.clone(), &format!("The tank holds {held_kg:.0} of {room_kg:.0} kg."));
            fuel
        } else {
            Value::Null
        };
        let mut persisted_leave_off: Vec<String> = leave_off.iter().flatten().cloned().collect();
        persisted_leave_off.sort();
        ctx.options.progress.set(&CrecheProgress {
            outfitted: true,
            has_leap,
            leaps_fitted,
            leaps_in_cargo: kit_after.leaps_in_cargo,
            boosters,
            boosters_in_cargo: kit_after.boosters_in_cargo,
            fuel: fuel.clone(),
            outfit_note: outfit_note.clone(),
            leave_off: Some(persisted_leave_off),
            collect_report: collect_report.clone(),
        });
        (
            has_leap,
            leaps_fitted,
            kit_after.leaps_in_cargo,
            boosters,
            kit_after.boosters_in_cargo,
            fuel,
            outfit_note,
            collect_report,
        )
    };
    let leave_off = leave_off.unwrap_or_default();
    // A merge does not wait for its Section when a Thruster works already, so what that Section still lacks comes on here.
    let mut patience = Patience::new(SWITCHES_ON_IN.as_secs() as usize, LOOK);
    loop {
        let all = modules(client).await?;
        if switch_on(client, &all, &leave_off).await || !patience.wait(client, &[], LOOK).await {
            break;
        }
    }
    leave(client, &ways, POINT_GAP_M, has_leap, ctx).await?;
    let ship_ball_id = client
        .call("get_ship_state", json!({}))
        .await
        .ok()
        .and_then(|s| s["ball_id"].as_str().map(str::to_owned));
    let _ = gmind_nav::exec::leap::trim_extra_online_leaps(
        client,
        ship_ball_id.as_deref(),
        ctx.options,
    )
    .await;
    note(ctx, "out", json!({"sublight_exit": !has_leap}), "The ship is out of the creche.");
    if let Some(report) = collect_report {
        let mut out = json!({
            "leaps": leaps_fitted,
            "leaps_in_cargo": leaps_in_cargo,
            "boosters": boosters,
            "boosters_in_cargo": boosters_in_cargo,
            "fuel": fuel,
            "sublight_exit": !has_leap,
            "outfit_note": outfit_note,
        });
        if let (Some(dst), Some(src)) = (out.as_object_mut(), report.as_object()) {
            for (k, v) in src {
                dst.insert(k.clone(), v.clone());
            }
        }
        Ok(out)
    } else if take_all {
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

/// Executes `Step::CrecheBay`: powers on, undocks if docked, and flies from the creche respawn
/// pocket along the known `way_in` until at least one Keeper Assembly is in sight, then stops
/// there without docking, merging, looting, or leaving.
pub async fn execute_creche_bay(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    note_step(ctx, "creche_bay", "enter", Value::Null, "Starting creche bay approach.");
    ensure_ship_powered(client, ctx).await?;
    if docked(client).await {
        note_step(ctx, "creche_bay", "undock", Value::Null, "Undocking from the berth.");
        undock(client, ctx.options).await?;
    }
    let visible = keeper_assemblies_in_sight(client).await?;
    if let Some(first) = visible.first().cloned() {
        note_step(
            ctx,
            "creche_bay",
            "arrived",
            json!({
                "assembly": &first,
                "assemblies": &visible,
                "already_in_sight": true,
                "waypoints_flown": 0,
            }),
            "A Keeper Assembly is already in sight.",
        );
        return Ok(json!({
            "assembly": first,
            "assemblies": visible,
            "already_in_sight": true,
            "waypoints_flown": 0,
        }));
    }
    let ways = find_ways(client, ctx).await?;
    let known = match &ways.unknown {
        Some(why) => format!("The ship goes by what the tutorial marks, because {why}."),
        None if ways.into.is_empty() => "No creche stands around the ship.".into(),
        None => "The way in to the bay of this creche is known.".into(),
    };
    note_step(
        ctx,
        "creche_bay",
        "start",
        json!({
            "way_in": ways.into,
            "unknown": ways.unknown,
        }),
        &known,
    );
    if ways.into.is_empty() {
        if let Some(why) = &ways.unknown {
            bail!("no Keeper Assembly in sight and no way in is known: {why}");
        }
        bail!("no Keeper Assembly in sight and no enclosing creche stands around the ship");
    }
    let mut way_in = Way::new(&ways.into, &ways);
    let started = Instant::now();
    let mut waypoints_flown = 0usize;
    loop {
        if started.elapsed() >= OUTFIT_TIMEOUT {
            bail!(
                "timed out after {} s flying way_in with no Keeper Assembly in sight",
                started.elapsed().as_secs()
            );
        }
        ctx.options.log_decision(
            "creche_bay",
            json!({
                "stage": "way_in",
                "detail": {
                    "next_waypoint": way_in.next.unwrap_or(0),
                    "waypoints_flown": waypoints_flown,
                }
            }),
        );
        if !way_in.go_on(client, ctx).await? {
            break;
        }
        waypoints_flown += 1;
        let visible = keeper_assemblies_in_sight(client).await?;
        if let Some(first) = visible.first().cloned() {
            note_step(
                ctx,
                "creche_bay",
                "arrived",
                json!({
                    "assembly": &first,
                    "assemblies": &visible,
                    "already_in_sight": false,
                    "waypoints_flown": waypoints_flown,
                    "unknown": &ways.unknown,
                }),
                "Reached the bay with a Keeper Assembly in sight.",
            );
            return Ok(json!({
                "assembly": first,
                "assemblies": visible,
                "already_in_sight": false,
                "waypoints_flown": waypoints_flown,
                "unknown": ways.unknown,
            }));
        }
    }
    let unknown: String = ways.unknown.iter().map(|why| format!("; {why}")).collect();
    bail!(
        "no Keeper Assembly in sight after flying {waypoints_flown} way_in waypoint(s){unknown}"
    )
}

/// Powers on a freshly respawned hull and verifies that capacitor capacity comes up above 0 MJ
/// (retrying `set_ship_power` and bringing offline generator/command modules online if needed).
pub async fn ensure_ship_powered(client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<()> {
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

fn note(ctx: &ExecContext<'_>, stage: &str, detail: Value, line: &str) {
    note_step(ctx, "creche_exit", stage, detail, line);
}

/// What the ship has, fitted or in its hold, of what it takes to fly on.
struct Kit {
    thruster: bool,
    leap: bool,
    pub boosters: usize,
    twin_boosters: usize,
    pub leaps_in_cargo: usize,
    pub boosters_in_cargo: usize,
    exterior: ExteriorBudget,
    off_without_reason: HashSet<String>,
}

impl Kit {
    async fn of(client: &mut impl GhostClient) -> Result<Self> {
        let listed = client.call("list_modules", json!({})).await?;
        let fitted = listed["modules"].as_array().map(Vec::as_slice).unwrap_or(&[]);
        let exterior = exterior_budget_from_modules(&listed);
        let off_without_reason = off_without_reason_ids(fitted);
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
            exterior,
            off_without_reason,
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

async fn count_aboard(
    client: &mut impl GhostClient,
    targets: &BTreeMap<String, CollectTarget>,
) -> Result<BTreeMap<String, usize>> {
    let listed = client.call("list_modules", json!({})).await?;
    let fitted = listed["modules"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let hold = client.call("list_cargo", json!({})).await?;
    let items = hold["items"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let mut counts = BTreeMap::new();
    for name in targets.keys() {
        let on_ship = fitted.iter().filter(|m| m["type_name"] == name.as_str()).count();
        let in_hold: usize = items
            .iter()
            .filter(|item| item["type_name"] == name.as_str())
            .map(|item| item["quantity"].as_u64().unwrap_or(1) as usize)
            .sum();
        counts.insert(name.clone(), on_ship + in_hold);
    }
    Ok(counts)
}

fn collect_satisfied(
    targets: &BTreeMap<String, CollectTarget>,
    aboard: &BTreeMap<String, usize>,
) -> bool {
    targets
        .iter()
        .all(|(name, target)| target.satisfied(aboard.get(name).copied().unwrap_or(0)))
}

async fn ship_limit_reached(client: &mut impl GhostClient) -> Result<Option<(&'static str, String)>> {
    if let Ok(listed) = client.call("list_sections", json!({})).await {
        let sections_now = listed["sections"].as_array().map(Vec::len).unwrap_or(0);
        let section_limit = listed["section_ceiling"]
            .as_u64()
            .or_else(|| listed["section_limit"].as_u64())
            .map(|n| n as usize)
            .unwrap_or(DEFAULT_SECTION_LIMIT);
        if sections_now >= section_limit {
            return Ok(Some((
                "section_limit",
                format!("section_limit ({sections_now}/{section_limit})"),
            )));
        }
    }
    let listed = client.call("list_modules", json!({})).await?;
    let modules_now = listed["modules"].as_array().map(Vec::len).unwrap_or(0);
    let module_limit = listed["module_ceiling"]
        .as_u64()
        .or_else(|| listed["module_limit"].as_u64())
        .map(|n| n as usize)
        .unwrap_or(DEFAULT_TOTAL_MODULE_LIMIT);
    if modules_now >= module_limit {
        return Ok(Some((
            "module_limit",
            format!("module_limit ({modules_now}/{module_limit})"),
        )));
    }
    Ok(None)
}

fn limit_kind_for_refusal(why: &str) -> &'static str {
    if is_exterior_ceiling_error(why) {
        "exterior_limit"
    } else if why.contains("MergeModuleCeiling") {
        "module_limit"
    } else if why.contains("MergeOverSizeCeiling") {
        "section_limit"
    } else {
        "merge_refused"
    }
}

#[allow(clippy::too_many_arguments)]
async fn build_collect_report(
    client: &mut impl GhostClient,
    targets: &BTreeMap<String, CollectTarget>,
    initial_aboard: &BTreeMap<String, usize>,
    merged_ids: &HashSet<String>,
    refused_by_id: &BTreeMap<String, String>,
    stop_reason: Option<&str>,
    limit_kind: Option<&str>,
    would_drop: &[Value],
) -> Result<Value> {
    let final_aboard = count_aboard(client, targets).await?;
    let mut collected = serde_json::Map::new();
    let mut aboard = serde_json::Map::new();
    for (name, after) in &final_aboard {
        let before = initial_aboard.get(name).copied().unwrap_or(0);
        collected.insert(name.clone(), json!(after.saturating_sub(before)));
        aboard.insert(name.clone(), json!(*after));
    }
    let mut left: Vec<Value> = Vec::new();
    for id in keeper_assemblies_in_sight(client).await? {
        if merged_ids.contains(&id) {
            continue;
        }
        let reason = refused_by_id
            .get(&id)
            .map(String::as_str)
            .or(stop_reason)
            .unwrap_or("not_reached");
        left.push(json!({"id": id, "kind": "Assembly", "reason": reason}));
    }
    for (id, reason) in refused_by_id {
        if !merged_ids.contains(id) && !left.iter().any(|entry| entry["id"] == *id) {
            left.push(json!({"id": id, "kind": "Assembly", "reason": reason}));
        }
    }
    Ok(json!({
        "collected": collected,
        "aboard": aboard,
        "left": left,
        "would_drop": would_drop,
        "limit_reached": limit_kind,
    }))
}

/// Merges with Assemblies of the Keeper and empties containers until the ship has what it needs
/// (or until all reachable Assemblies and containers are collected when `take_all` is true, or
/// until `collect` targets are met or a game limit is reached).
#[allow(clippy::too_many_arguments)]
async fn outfit(
    client: &mut impl GhostClient,
    ways: &Ways,
    take_all: bool,
    collect: Option<&BTreeMap<String, CollectTarget>>,
    allowed_drop: Option<&[String]>,
    leave_off: &mut Option<HashSet<String>>,
    saved: &CrecheProgress,
    ctx: &mut ExecContext<'_>,
) -> Result<(OutfitOutcome, Option<Value>)> {
    let effective_take_all = take_all || collect.is_some();
    let poll = ctx.options.poll_interval;
    let started = Instant::now();
    let deadline = if effective_take_all { OUTFIT_TIMEOUT_TAKE_ALL } else { OUTFIT_TIMEOUT };
    let mut way_in = Way::new(&ways.into, ways);
    let mut tried = HashSet::new();
    let mut attempts = 0usize;
    let most = if effective_take_all { usize::MAX } else { ASSEMBLIES };
    let of_most = if effective_take_all { String::new() } else { format!(" of {ASSEMBLIES}") };
    let mut refused = String::new();
    let mut is_full = false;
    let mut merged_ids: HashSet<String> = HashSet::new();
    let mut refused_by_id: BTreeMap<String, String> = BTreeMap::new();
    let mut stop_reason: Option<String> = None;
    let mut limit_kind: Option<String> = None;
    let mut would_drop: Vec<Value> = Vec::new();
    let initial_aboard = if let Some(targets) = collect {
        count_aboard(client, targets).await?
    } else {
        BTreeMap::new()
    };
    let initial = Kit::of(client).await?;
    let leave_off: &HashSet<String> = leave_off.get_or_insert_with(|| {
        let mut persisted: Vec<String> = initial.off_without_reason.iter().cloned().collect();
        persisted.sort();
        ctx.options.progress.set(&CrecheProgress {
            leave_off: Some(persisted),
            ..saved.clone()
        });
        initial.off_without_reason.clone()
    });
    let outfit_line = if collect.is_some() {
        "Collecting requested modules from Keeper Assemblies and Cargo Containers."
    } else if take_all {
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
            "collect": collect,
            "may_drop": allowed_drop,
        }),
        outfit_line,
    );
    loop {
        let mut kit = Kit::of(client).await?;
        if (kit.thruster || effective_take_all) && (effective_take_all || !kit.is_full()) {
            let before_cargo = kit.leaps_in_cargo + kit.boosters_in_cargo;
            let looted_any = empty_containers(client, ctx).await?;
            // New cargo shows some seconds late.
            if looted_any || !effective_take_all {
                let mut patience = Patience::new(5, poll);
                let mut settle_polls = 0usize;
                while ((!effective_take_all && !kit.is_full())
                    || (effective_take_all && looted_any && settle_polls < 3))
                    && patience.wait(client, &[], LOOK.min(poll)).await
                {
                    ctx.look(client, "waiting for new cargo").await?;
                    kit = Kit::of(client).await?;
                    settle_polls += 1;
                    if effective_take_all && kit.leaps_in_cargo + kit.boosters_in_cargo > before_cargo {
                        break;
                    }
                }
            }
        }
        if effective_take_all && kit.leap && kit.leaps_in_cargo > 0 {
            let fitted_now = modules(client).await.unwrap_or_default();
            let already_fitted = fitted_now.iter().any(|m| m["type_name"] == LEAP);
            if !already_fitted {
                let _ = fit_leaps(client, false, ctx).await;
                if kit.boosters > 0 || kit.twin_boosters > 0 {
                    let _ = fit_boosters_with_drop(client, false, false, allowed_drop, ctx).await;
                }
                kit = Kit::of(client).await?;
            }
        }
        let lacking = kit.lacks();
        if let Some(targets) = collect {
            let aboard = count_aboard(client, targets).await?;
            if collect_satisfied(targets, &aboard) {
                stop_reason = Some("target_met".into());
                limit_kind = Some("target_met".into());
                let report = build_collect_report(
                    client,
                    targets,
                    &initial_aboard,
                    &merged_ids,
                    &refused_by_id,
                    stop_reason.as_deref(),
                    limit_kind.as_deref(),
                    &would_drop,
                )
                .await?;
                note(ctx, "collect", report.clone(), "Collected all requested modules.");
                return Ok((OutfitOutcome::Complete, Some(report)));
            }
            if let Some((kind, reason)) = ship_limit_reached(client).await? {
                if kind == "module_limit" {
                    if let Some(allowed) = allowed_drop.filter(|a| !a.is_empty()) {
                        let removed = free_any_modules_for_merge(client, 1, allowed, ctx).await?;
                        if removed > 0 {
                            continue;
                        }
                    }
                    let all_now = modules(client).await?;
                    would_drop = would_have_to_go_any(&all_now, 1);
                }
                stop_reason = Some(reason.clone());
                limit_kind = Some(kind.into());
                let report = build_collect_report(
                    client,
                    targets,
                    &initial_aboard,
                    &merged_ids,
                    &refused_by_id,
                    stop_reason.as_deref(),
                    limit_kind.as_deref(),
                    &would_drop,
                )
                .await?;
                note(ctx, "collect", report.clone(), &format!("Stopped collecting at {reason}."));
                return Ok((OutfitOutcome::Complete, Some(report)));
            }
        } else if !take_all && lacking.is_none() {
            return Ok((OutfitOutcome::Complete, None));
        }
        let mut budget = kit.exterior;
        let can_pre_trim = match allowed_drop {
            None => budget.max_free_after_trim() > 0,
            Some(allowed) => {
                !allowed.is_empty() && !droppable_exterior(&modules(client).await?, allowed).is_empty()
            }
        };
        if can_pre_trim && budget.free_now() < PRE_MERGE_EXTERIOR_HEADROOM {
            let allow_propulsion = budget.free_now() == 0;
            let wanted = PRE_MERGE_EXTERIOR_HEADROOM.saturating_sub(budget.free_now());
            let removed =
                free_exterior_modules_for_merge_opts(client, wanted, allow_propulsion, allowed_drop, ctx).await?;
            if removed > 0 {
                note(
                    ctx,
                    "trim_exterior",
                    json!({
                        "pre_dock": true,
                        "wanted": wanted,
                        "removed": removed,
                        "before": budget.current,
                        "limit": budget.limit,
                    }),
                    &format!(
                        "Uninstalled {removed} spare exterior module(s) before docking to keep room below the {}-module exterior limit.",
                        budget.limit
                    ),
                );
                budget = exterior_budget(client).await?;
            }
        }
        if collect.is_none() && take_all && lacking.is_none() && budget.free_now() < PRE_MERGE_EXTERIOR_HEADROOM {
            let removed = stow_spares(client, PRE_MERGE_EXTERIOR_HEADROOM - budget.free_now(), ctx).await?;
            if removed > 0 {
                note(
                    ctx,
                    "stow_spares",
                    json!({"removed": removed, "before": budget.current, "limit": budget.limit}),
                    &format!("Took {removed} Leap Boosters and Headlights into the hold to make room for another merge."),
                );
                budget = exterior_budget(client).await?;
            }
        }
        let at_exterior_limit = budget.free_now() == 0;
        if at_exterior_limit {
            if collect.is_some() {
                let all_now = modules(client).await?;
                would_drop = would_have_to_go(&all_now, 1);
                stop_reason = Some(format!("exterior_limit ({}/{})", budget.current, budget.limit));
                limit_kind = Some("exterior_limit".into());
            }
            note(
                ctx,
                "exterior_limit",
                json!({
                    "exterior": budget.current,
                    "limit": budget.limit,
                    "trimmable": budget.trimmable,
                    "would_drop": (!would_drop.is_empty()).then_some(&would_drop),
                }),
                &format!(
                    "The ship is at its exterior module limit ({}/{}), so it skips further Keeper Assemblies and flies on.",
                    budget.current, budget.limit
                ),
            );
        }
        let timed_out = started.elapsed() >= deadline;
        let assembly =
            if at_exterior_limit || is_full || attempts >= most || tried.len() >= most.saturating_mul(4) || timed_out {
                None
            } else {
                let attempt = attempts + 1;
                let line = match lacking {
                    Some(missing) => format!(
                        "The ship has no {missing} yet, so it looks for Keeper Assembly {attempt}{of_most}."
                    ),
                    None => format!(
                        "Looking for Keeper Assembly {attempt}{of_most} to collect more drives."
                    ),
                };
                note(
                    ctx,
                    "assembly",
                    json!({
                        "attempt": attempt,
                        "max_attempts": (!effective_take_all).then_some(ASSEMBLIES),
                        "lacking": lacking,
                        "elapsed_s": started.elapsed().as_secs(),
                        "take_all": take_all,
                        "collect": collect.is_some(),
                    }),
                    &line,
                );
                next_assembly(client, &mut way_in, &tried, started, deadline, ctx).await?
            };
        let Some(assembly) = assembly else {
            if let Some(targets) = collect {
                if stop_reason.is_none() && timed_out {
                    stop_reason = Some(format!("outfit_timeout ({} s)", deadline.as_secs()));
                    limit_kind = Some("timeout".into());
                }
                let report = build_collect_report(
                    client,
                    targets,
                    &initial_aboard,
                    &merged_ids,
                    &refused_by_id,
                    stop_reason.as_deref(),
                    limit_kind.as_deref(),
                    &would_drop,
                )
                .await?;
                note(ctx, "collect", report.clone(), "Finished collecting from Creche.");
                return Ok((OutfitOutcome::Complete, Some(report)));
            }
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
                return Ok((OutfitOutcome::Incomplete { lacking: missing, reason }, None));
            }
            return Ok((OutfitOutcome::Complete, None));
        };
        ctx.options.log_decision(
            "creche_exit",
            json!({
                "stage": "assembly_found",
                "detail": {
                    "attempt": attempts + 1,
                    "max_attempts": (!effective_take_all).then_some(ASSEMBLIES),
                    "assembly": assembly,
                }
            }),
        );
        let mut merge_excess: Option<(bool, usize)> = None;
        let merged = merge_with_leave_off(
            client,
            &assembly,
            Some(leave_off),
            allowed_drop,
            Some(&mut merge_excess),
            ctx,
        )
        .await?;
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
        let ceiling_refused = merged.as_ref().err().is_some_and(|why| is_exterior_ceiling_error(why));
        match &merged {
            Ok(()) => {
                merged_ids.insert(assembly.clone());
            }
            Err(why) => {
                refused_by_id.insert(assembly.clone(), why.clone());
                is_full = effective_take_all && SHIP_IS_FULL.iter().any(|code| why.contains(code));
                if collect.is_some() && is_full {
                    let kind = limit_kind_for_refusal(why);
                    limit_kind = Some(kind.into());
                    stop_reason = Some(why.clone());
                    if kind == "module_limit" {
                        let needed = merge_excess.map(|(_, n)| n).unwrap_or(1).max(1);
                        let all_now = modules(client).await?;
                        would_drop = would_have_to_go_any(&all_now, needed);
                    }
                }
                refused = format!("; {why}");
            }
        }
        if !non_countable {
            attempts += 1;
        }
        tried.insert(assembly);
        if ceiling_refused {
            let after_budget = exterior_budget(client).await?;
            let allowed_trimmable = match allowed_drop {
                None => after_budget.trimmable,
                Some(allowed) => {
                    let all_now = modules(client).await?;
                    droppable_exterior(&all_now, allowed).len()
                }
            };
            let blocked_by_drop_policy = allowed_drop.is_some()
                && allowed_trimmable == 0
                && after_budget.free_now() < PRE_MERGE_EXTERIOR_HEADROOM;
            if after_budget.max_free_after_trim() == 0
                || blocked_by_drop_policy
                || (lacking.is_none()
                    && after_budget.trimmable == 0
                    && after_budget.free_now() < PRE_MERGE_EXTERIOR_HEADROOM)
            {
                if collect.is_some() {
                    let needed = merge_excess.map(|(_, n)| n).unwrap_or(1).max(1);
                    let all_now = modules(client).await?;
                    would_drop = would_have_to_go(&all_now, needed);
                    limit_kind = Some("exterior_limit".into());
                    stop_reason = Some(format!(
                        "exterior_limit ({}/{})",
                        after_budget.current, after_budget.limit
                    ));
                }
                note(
                    ctx,
                    "exterior_limit",
                    json!({
                        "exterior": after_budget.current,
                        "limit": after_budget.limit,
                        "trimmable": after_budget.trimmable,
                        "after_refusal": true,
                        "would_drop": (!would_drop.is_empty()).then_some(&would_drop),
                    }),
                    &format!(
                        "No exterior slots remain to trim ({}/{} exterior modules), so skipping further Keeper Assemblies.",
                        after_budget.current, after_budget.limit
                    ),
                );
                if let Some(targets) = collect {
                    let report = build_collect_report(
                        client,
                        targets,
                        &initial_aboard,
                        &merged_ids,
                        &refused_by_id,
                        stop_reason.as_deref(),
                        limit_kind.as_deref(),
                        &would_drop,
                    )
                    .await?;
                    note(ctx, "collect", report.clone(), "Stopped collecting at exterior module limit.");
                    return Ok((OutfitOutcome::Complete, Some(report)));
                }
                if let Some(missing) = lacking {
                    let unknown: String = ways.unknown.iter().map(|why| format!("; {why}")).collect();
                    let reason = format!(
                        "no {missing} for the way out: tried {attempts} of the Keeper's Assemblies{refused}{unknown}",
                    );
                    return Ok((OutfitOutcome::Incomplete { lacking: missing, reason }, None));
                }
                return Ok((OutfitOutcome::Complete, None));
            }
        }
    }
}

async fn keeper_assemblies_in_sight(client: &mut impl GhostClient) -> Result<Vec<String>> {
    let assemblies = nearby(client, "Assembly", SIGHT_M).await?;
    Ok(assemblies
        .iter()
        .filter(|object| object["owner_name"] == "Keeper")
        .filter_map(ball_id)
        .collect())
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
        if let Some(next) = keeper_assemblies_in_sight(client)
            .await?
            .into_iter()
            .find(|id| !tried.contains(id))
        {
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

fn is_exterior_module(m: &Value) -> bool {
    match m["side"].as_str() {
        Some(side) => side.eq_ignore_ascii_case("exterior"),
        None => m["placement"]["facing"].as_str().is_some_and(|s| !s.is_empty()),
    }
}

#[derive(Debug, Clone, Copy)]
struct ExteriorBudget {
    current: usize,
    limit: usize,
    trimmable: usize,
}

impl ExteriorBudget {
    fn free_now(&self) -> usize {
        self.limit.saturating_sub(self.current)
    }

    fn max_free_after_trim(&self) -> usize {
        self.limit.saturating_sub(self.current.saturating_sub(self.trimmable))
    }
}

fn exterior_budget_from_modules(listed: &Value) -> ExteriorBudget {
    let mods = listed["modules"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let counted_exterior = mods.iter().filter(|m| is_exterior_module(m)).count();
    let current = listed["exterior_count"]
        .as_u64()
        .map(|n| n as usize)
        .unwrap_or(counted_exterior);
    let trimmable = trimmable(mods).len();
    let limit = listed["exterior_ceiling"]
        .as_u64()
        .map(|n| n as usize)
        .unwrap_or(DEFAULT_EXTERIOR_MODULE_LIMIT);
    ExteriorBudget { current, limit, trimmable }
}

async fn exterior_budget(client: &mut impl GhostClient) -> Result<ExteriorBudget> {
    let listed = client.call("list_modules", json!({})).await?;
    Ok(exterior_budget_from_modules(&listed))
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

fn is_module_ceiling_preview(preview: &Value) -> bool {
    preview["refusal_code"]
        .as_str()
        .is_some_and(|c| c.contains("MergeModuleCeiling"))
        || preview["refusal_text"].as_str().is_some_and(|t| {
            let low = t.to_ascii_lowercase();
            low.contains("module") && low.contains("limit") && !low.contains("exterior")
        })
}

/// The exterior modules that may make way for others: those that are offline, and all online Docking Clamps but one,
/// since every Assembly that the ship merges with brings one.
fn trimmable(modules: &[Value]) -> Vec<&Value> {
    let mut clamps = 0;
    let mut is_spare_clamp = |m: &Value| {
        clamps += usize::from(m["type_name"] == "Docking Clamp");
        m["type_name"] == "Docking Clamp" && clamps > 1
    };
    let exterior = modules.iter().filter(|m| is_exterior_module(m));
    exterior.filter(|m| m["online"] != true || is_spare_clamp(m)).collect()
}

fn module_type_allowed(module: &Value, allowed: &[String]) -> bool {
    module["type_name"]
        .as_str()
        .is_some_and(|name| allowed.iter().any(|entry| entry == name))
}

fn droppable_exterior<'a>(modules: &'a [Value], allowed: &[String]) -> Vec<&'a Value> {
    let mut clamps = 0;
    modules
        .iter()
        .filter(|m| is_exterior_module(m))
        .filter(|m| {
            if m["type_name"] == "Docking Clamp" {
                clamps += 1;
                if clamps == 1 {
                    return false;
                }
            }
            module_type_allowed(m, allowed)
        })
        .collect()
}

fn droppable_any<'a>(modules: &'a [Value], allowed: &[String]) -> Vec<&'a Value> {
    let mut clamps = 0;
    modules
        .iter()
        .filter(|m| {
            if m["type_name"] == "Docking Clamp" {
                clamps += 1;
                if clamps == 1 {
                    return false;
                }
            }
            module_type_allowed(m, allowed)
        })
        .collect()
}

fn drop_rank(m: &Value) -> u8 {
    if is_held_back_aft(m) {
        0
    } else if m["online"] != true
        && !matches!(
            m["type_name"].as_str(),
            Some("Thruster" | LEAP | BOOSTER | TWIN_BOOSTER)
        )
    {
        1
    } else if m["online"] != true {
        2
    } else if m["type_name"] == "Docking Clamp" {
        3
    } else {
        4
    }
}

fn would_have_to_go_from(pool: &[&Value], needed: usize) -> Vec<Value> {
    if needed == 0 {
        return Vec::new();
    }
    let mut candidates: Vec<(u8, &Value)> = pool.iter().map(|m| (drop_rank(m), *m)).collect();
    let mut seen = HashSet::new();
    candidates.sort_by_key(|(rank, _)| *rank);
    candidates
        .into_iter()
        .filter(|(_, m)| module_id_key(m).is_none_or(|id| seen.insert(id)))
        .take(needed)
        .map(|(_, m)| {
            json!({
                "module_id": &m["module_id"],
                "type_name": &m["type_name"],
                "online": m["online"] == true,
            })
        })
        .collect()
}

fn would_have_to_go(all: &[Value], needed: usize) -> Vec<Value> {
    let pool: Vec<&Value> = trimmable(all)
        .into_iter()
        .chain(
            all.iter()
                .filter(|m| is_exterior_module(m))
                .filter(|m| m["online"] == true && m["type_name"] != "Docking Clamp"),
        )
        .collect();
    would_have_to_go_from(&pool, needed)
}

fn would_have_to_go_any(all: &[Value], needed: usize) -> Vec<Value> {
    let mut clamps = 0;
    let pool: Vec<&Value> = all
        .iter()
        .filter(|m| {
            if m["type_name"] == "Docking Clamp" {
                clamps += 1;
                if clamps == 1 {
                    return false;
                }
            }
            true
        })
        .collect();
    would_have_to_go_from(&pool, needed)
}

async fn free_any_modules_for_merge(
    client: &mut impl GhostClient,
    needed: usize,
    allowed: &[String],
    ctx: &mut ExecContext<'_>,
) -> Result<usize> {
    if needed == 0 || allowed.is_empty() {
        return Ok(0);
    }
    let all = modules(client).await?;
    let mut candidates: Vec<(u8, &Value)> = droppable_any(&all, allowed)
        .into_iter()
        .map(|m| (drop_rank(m), m))
        .collect();
    candidates.sort_by_key(|(rank, _)| *rank);
    let planned: Vec<&Value> = candidates.into_iter().take(needed).map(|(_, m)| m).collect();
    if let Ok(cargo) = client.call("list_cargo", json!({})).await {
        crate::exec::fit::ensure_uninstall_room(client, &cargo, &planned).await?;
    }
    let mut removed = 0usize;
    for module in planned {
        let type_name = module["type_name"].as_str().unwrap_or("");
        match take_off(client, &module["module_id"], type_name, ctx).await {
            Ok(()) => removed += 1,
            Err(err)
                if crate::exec::fit::is_unconfirmed_uninstall(&err)
                    || err.is::<crate::exec::escape::Interrupted>()
                    || crate::exec::escape::stop_asked(ctx.options).is_some() =>
            {
                return Err(err);
            }
            Err(_) => break,
        }
    }
    Ok(removed)
}

/// Uninstalls up to `needed` of the [`trimmable`] exterior modules to make room below the exterior ceiling:
/// 1. Permanently misaligned `"must face backward"` modules first,
/// 2. Other non-propulsion modules (spare clamps, headlights, etc.),
/// 3. Other offline propulsion modules last.
pub async fn free_exterior_modules_for_merge(
    client: &mut impl GhostClient,
    needed: usize,
    ctx: &mut ExecContext<'_>,
) -> Result<usize> {
    free_exterior_modules_for_merge_opts(client, needed, true, None, ctx).await
}

async fn free_exterior_modules_for_merge_opts(
    client: &mut impl GhostClient,
    needed: usize,
    include_offline_propulsion: bool,
    allowed_drop: Option<&[String]>,
    ctx: &mut ExecContext<'_>,
) -> Result<usize> {
    if needed == 0 || allowed_drop.is_some_and(|allowed| allowed.is_empty()) {
        return Ok(0);
    }
    let all = modules(client).await?;
    let mut candidates: Vec<(u8, &Value)> = match allowed_drop {
        Some(allowed) => droppable_exterior(&all, allowed)
            .into_iter()
            .map(|m| (drop_rank(m), m))
            .collect(),
        None => trimmable(&all)
            .into_iter()
            .filter_map(|m| {
                let rank = if is_held_back_aft(m) {
                    0
                } else if matches!(
                    m["type_name"].as_str(),
                    Some("Thruster" | LEAP | BOOSTER | TWIN_BOOSTER)
                ) {
                    if !include_offline_propulsion {
                        return None;
                    }
                    2
                } else {
                    1
                };
                Some((rank, m))
            })
            .collect(),
    };
    candidates.sort_by_key(|(rank, _)| *rank);

    let planned: Vec<&Value> = candidates.into_iter().take(needed).map(|(_, m)| m).collect();
    if let Ok(cargo) = client.call("list_cargo", json!({})).await {
        crate::exec::fit::ensure_uninstall_room(client, &cargo, &planned).await?;
    }
    let mut removed = 0usize;
    for module in planned {
        let type_name = module["type_name"].as_str().unwrap_or("");
        match take_off(client, &module["module_id"], type_name, ctx).await {
            Ok(()) => removed += 1,
            Err(err)
                if crate::exec::fit::is_unconfirmed_uninstall(&err)
                    || err.is::<crate::exec::escape::Interrupted>()
                    || crate::exec::escape::stop_asked(ctx.options).is_some() =>
            {
                return Err(err);
            }
            Err(_) => break,
        }
    }
    Ok(removed)
}

/// Takes boosters and Headlights off the ship into its hold until `wanted` exterior places are free or the hold
/// is full, or none when there are too few of them for that. [`fit_boosters`] puts the boosters back after the
/// last merge.
async fn stow_spares(client: &mut impl GhostClient, wanted: usize, ctx: &mut ExecContext<'_>) -> Result<usize> {
    let mut spares = modules(client).await?;
    spares.retain(|m| is_exterior_module(m) && (m["type_name"] == "Headlight" || is_booster_type(&m["type_name"])));
    if spares.len() < wanted {
        return Ok(0);
    }
    spares.sort_by_key(|module| is_booster_type(&module["type_name"]));
    let planned: Vec<&Value> = spares[..wanted].iter().collect();
    if let Ok(cargo) = client.call("list_cargo", json!({})).await {
        crate::exec::fit::ensure_uninstall_room(client, &cargo, &planned).await?;
    }
    for (removed, spare) in planned.into_iter().enumerate() {
        let type_name = spare["type_name"].as_str().unwrap_or("");
        match take_off(client, &spare["module_id"], type_name, ctx).await {
            Err(err)
                if crate::exec::fit::is_unconfirmed_uninstall(&err)
                    || err.is::<crate::exec::escape::Interrupted>()
                    || crate::exec::escape::stop_asked(ctx.options).is_some() =>
            {
                return Err(err);
            }
            Err(_) => return Ok(removed),
            Ok(()) => {}
        }
    }
    Ok(wanted)
}

/// Merges the ship with an Assembly, and returns once its modules work or why it cannot be.
pub async fn merge(
    client: &mut impl GhostClient,
    assembly: &str,
    ctx: &mut ExecContext<'_>,
) -> Result<Docking> {
    merge_with_leave_off(client, assembly, None, None, None, ctx).await
}

async fn merge_with_leave_off(
    client: &mut impl GhostClient,
    assembly: &str,
    pre_exit_leave_off: Option<&HashSet<String>>,
    allowed_drop: Option<&[String]>,
    excess_out: Option<&mut Option<(bool, usize)>>,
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
    let mut module_excess = 0usize;
    if preview["mergeable"] != true && is_exterior_ceiling_preview(&preview) {
        ceiling_excess = preview["exterior_modules"]["after"]
            .as_u64()
            .zip(preview["exterior_modules"]["limit"].as_u64())
            .map(|(after, limit)| after.saturating_sub(limit) as usize)
            .unwrap_or(0);
        if ceiling_excess > 0 {
            let removed =
                free_exterior_modules_for_merge_opts(client, ceiling_excess, true, allowed_drop, ctx).await?;
            if removed > 0 {
                note(
                    ctx,
                    "trim_exterior",
                    json!({"assembly": assembly, "excess": ceiling_excess, "removed": removed}),
                    &format!("Uninstalled {removed} spare exterior module(s) to clear the merge exterior limit."),
                );
                ceiling_excess = ceiling_excess.saturating_sub(removed);
                preview = client.call("get_merge_preview", json!({})).await?;
            }
        }
    } else if preview["mergeable"] != true && is_module_ceiling_preview(&preview) {
        module_excess = preview["module_count"]
            .as_u64()
            .map(|after| after.saturating_sub(DEFAULT_TOTAL_MODULE_LIMIT as u64) as usize)
            .unwrap_or(1)
            .max(1);
        if let Some(allowed) = allowed_drop.filter(|a| !a.is_empty()) {
            let removed = free_any_modules_for_merge(client, module_excess, allowed, ctx).await?;
            if removed > 0 {
                note(
                    ctx,
                    "trim_modules",
                    json!({"assembly": assembly, "excess": module_excess, "removed": removed}),
                    &format!("Uninstalled {removed} module(s) to clear the merge module limit."),
                );
                module_excess = module_excess.saturating_sub(removed);
                preview = client.call("get_merge_preview", json!({})).await?;
            }
        }
    }
    if preview["mergeable"] != true {
        undock(client, ctx.options).await?;
        if ceiling_excess > 0 {
            let removed =
                free_exterior_modules_for_merge_opts(client, ceiling_excess, true, allowed_drop, ctx).await?;
            if removed > 0 {
                note(
                    ctx,
                    "trim_exterior",
                    json!({"assembly": assembly, "excess": ceiling_excess, "removed": removed, "after_undock": true}),
                    &format!("Uninstalled {removed} spare exterior module(s) after undocking for the next merge."),
                );
                ceiling_excess = ceiling_excess.saturating_sub(removed);
            }
        }
        if let Some(out) = excess_out {
            if is_exterior_ceiling_preview(&preview) {
                *out = Some((true, ceiling_excess.max(1)));
            } else if is_module_ceiling_preview(&preview) {
                *out = Some((false, module_excess.max(1)));
            }
        }
        let text = preview["refusal_text"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| preview["refusal_code"].as_str().filter(|s| !s.trim().is_empty()))
            .unwrap_or("the game does not merge them");
        let reason = match preview["refusal_code"].as_str().filter(|s| !s.trim().is_empty()) {
            Some(code)
                if (is_exterior_ceiling_preview(&preview) && !is_exterior_ceiling_error(text))
                    || (text != code && SHIP_IS_FULL.iter().any(|full| code.contains(full))) =>
            {
                format!("{text} ({code})")
            }
            _ => text.to_owned(),
        };
        return Ok(Err(reason));
    }
    let owned_leave_off;
    let leave_off = match pre_exit_leave_off {
        Some(ids) => ids,
        None => {
            owned_leave_off = off_without_reason_ids(&modules(client).await?);
            &owned_leave_off
        }
    };
    let merged = client.call("merge_section", json!({})).await?;
    if let Some(mut kept) = client.kept() {
        kept.note_grown();
    }
    let [sections, modules_count] = ["section_count", "module_count"].map(|count| &preview[count]);
    ctx.options.say(&format!(
        "Merged: the ship has {sections} Sections and {modules_count} modules now. They need a minute or so to come online."
    ));
    let count = merged["modules"].as_u64().unwrap_or(0) as usize;
    if !merged_modules_work(client, count, leave_off, ctx).await? {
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

/// Waits until the ship shows `count` modules after a merge and a Thruster of it works, or until none of them will.
/// Returns whether it came to that. A merged Section can stay offline without a reason for good, so the modules of it
/// are switched on, while modules in `leave_off` (already off without a reason on our own ship before the merge) stay
/// offline and are not waited on.
async fn merged_modules_work(
    client: &mut impl GhostClient,
    count: usize,
    leave_off: &HashSet<String>,
    ctx: &mut ExecContext<'_>,
) -> Result<bool> {
    let poll = ctx.options.poll_interval;
    let mut patience = Patience::new(60, poll);
    let mut asked: Option<Instant> = None;
    loop {
        ctx.look(client, "waiting for a module").await?;
        let all = modules(client).await?;
        if all.len() >= count {
            let has_thrust = all.iter().any(|m| m["type_name"] == "Thruster" && m["online"] == true);
            if asked.is_none_or(|at| at.elapsed() >= SWITCHES_ON_IN) {
                let is_waiting = |m: &Value| {
                    !should_leave_off(m, leave_off)
                        && m["offline_reason"].as_str().is_some_and(is_transient_online_wait)
                };
                if !all.iter().any(|m| is_off_without_reason(m, leave_off) || is_waiting(m)) {
                    return Ok(true);
                }
                asked = Some(Instant::now());
                switch_on(client, &all, leave_off).await;
            }
            if has_thrust {
                return Ok(true);
            }
        }
        if !patience.wait(client, &[], LOOK.min(poll)).await {
            return Ok(false);
        }
    }
}

/// Switches on every module that is off without a reason, leaving modules in `leave_off` as they are.
/// Returns whether the game took every order: it refuses one for a module that is still coming online.
async fn switch_on(client: &mut impl GhostClient, all: &[Value], leave_off: &HashSet<String>) -> bool {
    let mut took_all = true;
    for module in all.iter().filter(|m| is_off_without_reason(m, leave_off)) {
        let order = json!({"module_id": &module["module_id"], "online": true});
        took_all &= client.call("set_module_online", order).await.is_ok();
    }
    took_all
}

fn module_id_key(module: &Value) -> Option<String> {
    let id = module.get("module_id")?;
    if let Some(n) = id.as_u64() {
        Some(n.to_string())
    } else {
        id.as_str().filter(|s| !s.trim().is_empty()).map(str::to_owned)
    }
}

fn should_leave_off(module: &Value, leave_off: &HashSet<String>) -> bool {
    module_id_key(module).is_some_and(|id| leave_off.contains(&id))
}

fn is_off_without_reason_raw(module: &Value) -> bool {
    module["online"] != true
        && module["power_switch"] != false
        && module["offline_reason"].as_str().is_none_or(|reason| reason.trim().is_empty())
}

fn off_without_reason_ids(all: &[Value]) -> HashSet<String> {
    all.iter()
        .filter(|m| is_off_without_reason_raw(m))
        .filter_map(module_id_key)
        .collect()
}

fn is_off_without_reason(module: &Value, leave_off: &HashSet<String>) -> bool {
    !should_leave_off(module, leave_off) && is_off_without_reason_raw(module)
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
    let mut refused = 0;
    while take_all || fitted_count == 0 {
        let Some(item) = find_cargo_item(client, LEAP).await? else {
            if fitted_count == 0 {
                bail!("the Leap is gone from the hold");
            }
            break;
        };
        let before = modules(client).await?;
        match fit_inside(client, &item).await {
            Ok(Some(_)) => refused = 0,
            Ok(None) if fitted_count == 0 => bail!("there is no place for a Leap inside the ship"),
            Ok(None) => break,
            // The server can refuse an install that it takes a moment later.
            Err(_) if refused < INSTALL_RETRIES => {
                refused += 1;
                ctx.look(client, "waiting to fit a Leap again").await?;
                wait_out(client, LOOK).await;
                continue;
            }
            Err(err) if fitted_count == 0 => return Err(err),
            Err(err) => {
                let line = "Another Leap does not go in, so it stays in cargo.";
                note(ctx, "leap_cargo", json!({"reason": format!("{err:#}")}), line);
                break;
            }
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
pub async fn ensure_aft_thrusters(
    client: &mut impl GhostClient,
    take_all: bool,
    excluded: &mut Vec<SectionFacing>,
    ctx: &mut ExecContext<'_>,
) -> Result<usize> {
    ensure_aft_thrusters_with_drop(client, take_all, None, excluded, ctx).await
}

async fn ensure_aft_thrusters_with_drop(
    client: &mut impl GhostClient,
    take_all: bool,
    allowed_drop: Option<&[String]>,
    excluded: &mut Vec<SectionFacing>,
    ctx: &mut ExecContext<'_>,
) -> Result<usize> {
    for module in modules(client).await? {
        if is_held_back_aft(&module) {
            if allowed_drop.is_some_and(|allowed| !module_type_allowed(&module, allowed)) {
                continue;
            }
            if let Ok(cargo) = client.call("list_cargo", json!({})).await {
                crate::exec::fit::ensure_uninstall_room(client, &cargo, &[&module]).await?;
            }
            let type_name = module["type_name"].as_str().unwrap_or("");
            if let Err(err) = take_off(client, &module["module_id"], type_name, ctx).await
                && (crate::exec::fit::is_unconfirmed_uninstall(&err)
                    || err.is::<crate::exec::escape::Interrupted>()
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
                    let freed =
                        free_exterior_modules_for_merge_opts(client, 1, true, allowed_drop, ctx).await?;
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
pub async fn fit_boosters(
    client: &mut impl GhostClient,
    require_leap: bool,
    take_all: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<usize> {
    fit_boosters_with_drop(client, require_leap, take_all, None, ctx).await
}

async fn fit_boosters_with_drop(
    client: &mut impl GhostClient,
    require_leap: bool,
    take_all: bool,
    allowed_drop: Option<&[String]>,
    ctx: &mut ExecContext<'_>,
) -> Result<usize> {
    let mut excluded: Vec<SectionFacing> = Vec::new();
    let _ = ensure_aft_thrusters_with_drop(client, take_all, allowed_drop, &mut excluded, ctx).await?;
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
                    let freed =
                        free_exterior_modules_for_merge_opts(client, 1, true, allowed_drop, ctx).await?;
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

/// Takes a module off the ship into its hold. Right after a merge the game refuses that until it has saved the merge.
pub(crate) async fn take_off(
    client: &mut impl GhostClient,
    id: &Value,
    type_name: &str,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let mut patience = Patience::new(MERGE_SAVED_IN.as_secs() as usize, LOOK);
    while let Err(err) = client.call("uninstall_module", json!({"module_id": id})).await {
        if !err.to_string().contains("Still syncing the last split or merge") || !patience.wait(client, &[], LOOK).await {
            return Err(err);
        }
        ctx.look(client, "waiting for the game to save the last merge").await?;
    }
    let gone = |all: &[Value]| all.iter().all(|module| module["module_id"] != *id);
    if modules_when(client, 15, gone, ctx).await?.is_none() {
        return Err(crate::exec::fit::unconfirmed_uninstall_err(type_name, id));
    }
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

/// Fills up at a Fueling Dock when more than half of the fuel is missing (or below `to_kg` when
/// given). Decks stand between the docks and the Assemblies, so the ship goes by the way out as far
/// as its point nearest to the dock. A structure can block the way in to one, so the ship tries all
/// that are marked, or all in sight when none is. When one has the ship in its berth and gives
/// nothing, the others are not tried: they refuse for the same reason.
async fn refuel(
    client: &mut impl GhostClient,
    ways: &Ways,
    to_kg: Option<f64>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let vitals = client.call("get_vitals", json!({})).await?;
    let (fuel, room) = (tank_fuel_kg(&vitals), vitals["fuel_capacity"].as_f64());
    let already_enough = match (fuel, room, to_kg) {
        (Some(fuel), _, Some(goal)) => fuel >= goal,
        (Some(fuel), Some(room), None) => room <= 0.0 || fuel > room / 2.0,
        _ => false,
    };
    if already_enough {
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
        let is_docked;
        (is_docked, refused) = match dock_at(client, &dock, false, ctx).await? {
            Ok(()) => {
                let poll = ctx.options.poll_interval;
                let vitals = client.call("get_vitals", json!({})).await.unwrap_or_default();
                let filled = refuel_at_dock_until(client, vitals, to_kg, None, poll, Some(ctx)).await?;
                undock(client, ctx.options).await?;
                match filled {
                    Ok((_, fuel, fresh)) => {
                        if fuel.is_null() {
                            return Ok(json!({
                                "fuel": tank_fuel_kg(&fresh),
                                "fuel_capacity": fresh["fuel_capacity"],
                            }));
                        }
                        return Ok(fuel);
                    }
                    Err(why) => (true, why),
                }
            }
            Err(why) => (false, why),
        };
        ctx.options.say(&format!("The ship got no fuel there: {refused}."));
        if is_docked {
            break;
        }
    }
    Ok(json!({"fuel": fuel, "fuel_capacity": room, "refused": refused}))
}

fn ball_id(object: &Value) -> Option<String> {
    object["ball_id"].as_str().map(str::to_owned)
}

/// The objects of a type around the ship, nearest first. When `list_nearby` hits its 100-object
/// cap (`truncated: true`) or returns no matches, retries with scenery categories skipped
/// (`[2, 25, 54]` - celestials, asteroids, lights; plus `category_ids: [6]` for `Assembly`) before
/// falling back to `list_overview` filtered by `query`.
pub async fn nearby(client: &mut impl GhostClient, type_name: &str, reach_m: f64) -> Result<Vec<Value>> {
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

